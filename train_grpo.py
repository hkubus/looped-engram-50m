"""Stage 4 GRPO (Group Relative Policy Optimization) RL trainer with verifiable rewards.

Features:
  - Fast batched rollout generation using `LoopedKVCache` (supports variable `num_loops`,
    `max_new_tokens` up to 1024, temperature/top-p sampling, stop on `<|im_end|>`).
  - Programmatic verifiable reward suite via `reasoning_tasks.py` (arithmetic, word math,
    boolean logic, 2D navigation, 3-object tracking, plus optional contamination-filtered
    verifiable JSONL prompts):
      * Exact-answer correctness reward (`+1.0`)
      * Clean format reward (`<think>...</think>` + expected answer format)
      * Adaptive-length shaping (light penalty on correct answers over soft budget so easy
        problems stay concise ~100-250 tok while hard problems keep up to 1024 tok)
      * Anti-loop / anti-truncation guard (negative reward on repetitive n-gram looping or
        unclosed/truncated `<think>` blocks)
  - Group-relative advantage normalization with zero-variance group skipping.
  - Clipped GRPO/PPO surrogate objective + optional unbiased k3 KL penalty to a frozen
    reference policy (memory-efficient: shares frozen Engram table and keeps zero ref
    optimizer states; chunked per-token log-prob projection over the 248k vocabulary).
  - `--engram-lr-mult 0.0` (freezes Engram), gradient checkpointing (`loop`/`full`/`every2`/
    `mlp`), microbatching, `--resume auto`, and periodic verifiable eval logging.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    get_preset_config,
)
from eval_reasoning import (
    _format_chatml_prompt,
    extract_numeric_answer,
    format_task_prompt,
    normalize_number,
)
from model import (
    build_model,
    count_parameters,
    resolve_loop_range,
)
from optim import build_optimizer, load_optimizer_state_compat
from reasoning_tasks import (
    ContaminationFilter,
    RewardBreakdown,
    SYNTHETIC_TASK_FAMILIES,
    TIER_FAMILIES,
    VerifiableExample,
    analyze_think_format,
    curriculum_tier_weights,
    generate_verifiable_example,
    score_grpo_response,
)
from tokenizer_utils import load_qwen_tokenizer
from train import (
    backup_checkpoint,
    find_resume_checkpoint,
    get_lr_multiplier,
    link_or_copy_checkpoint,
    rotate_step_checkpoints,
    save_checkpoint,
    set_seed,
    unwrap_model,
)


# ---------------------------------------------------------------------------
# Prompt pool (programmatic synthetic + optional verifiable JSONL)
# ---------------------------------------------------------------------------


@dataclass
class GRPOPrompt:
    """One verifiable prompt for GRPO rollout generation and scoring."""

    family: str
    eval_task: str
    prompt: str
    target: str
    options: dict[str, str] = field(default_factory=dict)
    difficulty: str = "medium"
    tier: int = 2


class VerifiablePromptPool:
    """Streams contamination-free verifiable prompts for Stage 4 GRPO."""

    def __init__(
        self,
        *,
        families: tuple[str, ...] = SYNTHETIC_TASK_FAMILIES,
        family_weights: Optional[dict[str, float]] = None,
        prompt_jsonl: str = "",
        jsonl_prob: float = 0.4,
        contamination_filter: Optional[ContaminationFilter] = None,
        use_curriculum: bool = True,
        seed: int = 42,
    ) -> None:
        self.families = tuple(families) if families else SYNTHETIC_TASK_FAMILIES
        self.family_weight_map = {
            f: float((family_weights or {}).get(f, 1.0)) for f in self.families
        }
        self.family_weights = [self.family_weight_map[f] for f in self.families]
        self.contamination_filter = contamination_filter
        self.use_curriculum = bool(use_curriculum)
        self.rng = random.Random(seed)
        self.jsonl_prob = float(jsonl_prob)
        self.jsonl_prompts: list[GRPOPrompt] = []

        if prompt_jsonl:
            self._load_prompt_jsonl(Path(prompt_jsonl))

    def _load_prompt_jsonl(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = str(rec.get("question", rec.get("prompt", ""))).strip()
                if not q:
                    continue
                if self.contamination_filter is not None and self.contamination_filter.is_contaminated(q):
                    continue
                eval_task = str(rec.get("eval_task", rec.get("task", "gsm8k"))).strip()
                raw_target = str(rec.get("target", rec.get("answer", ""))).strip()
                if eval_task in ("gsm8k", "svamp"):
                    norm = normalize_number(raw_target) or extract_numeric_answer(raw_target)
                    if norm is None:
                        continue
                    target = norm
                else:
                    if not raw_target:
                        continue
                    target = raw_target
                prompt_text = (
                    str(rec["formatted_prompt"])
                    if rec.get("formatted_prompt")
                    else format_task_prompt(eval_task, q)
                )
                opts = rec.get("options") if isinstance(rec.get("options"), dict) else {}
                default_tier = 2 if eval_task == "svamp" else 3
                self.jsonl_prompts.append(
                    GRPOPrompt(
                        family=str(rec.get("source", eval_task)),
                        eval_task=eval_task,
                        prompt=prompt_text,
                        target=target,
                        options={str(k): str(v) for k, v in opts.items()},
                        difficulty=str(rec.get("difficulty", "medium")),
                        tier=int(rec.get("tier", default_tier)),
                    )
                )

    def sample(self, n: int, step_frac: Optional[float] = None) -> list[GRPOPrompt]:
        out: list[GRPOPrompt] = []
        tier_weights = (
            curriculum_tier_weights(step_frac)
            if (self.use_curriculum and step_frac is not None)
            else None
        )
        for _ in range(n):
            if self.jsonl_prompts and self.rng.random() < self.jsonl_prob:
                if tier_weights is not None:
                    picked_tier = self.rng.choices([1, 2, 3], weights=tier_weights, k=1)[0]
                    tier_cands = [p for p in self.jsonl_prompts if p.tier <= picked_tier]
                    if tier_cands:
                        out.append(self.rng.choice(tier_cands))
                        continue
                else:
                    out.append(self.rng.choice(self.jsonl_prompts))
                    continue

            if tier_weights is not None:
                tier = self.rng.choices([1, 2, 3], weights=tier_weights, k=1)[0]
                allowed = [f for f in self.families if f in TIER_FAMILIES[tier]]
                if not allowed:
                    allowed = list(self.families)
                w = [self.family_weight_map[f] for f in allowed]
                fam = self.rng.choices(allowed, weights=w, k=1)[0]
                ex: VerifiableExample = generate_verifiable_example(
                    self.rng,
                    family=fam,
                    tier=tier,
                    contamination_filter=self.contamination_filter,
                )
            else:
                fam = self.rng.choices(self.families, weights=self.family_weights, k=1)[0]
                ex = generate_verifiable_example(
                    self.rng,
                    family=fam,
                    contamination_filter=self.contamination_filter,
                )
            out.append(
                GRPOPrompt(
                    family=ex.family,
                    eval_task=ex.eval_task,
                    prompt=ex.prompt,
                    target=ex.target,
                    options=dict(ex.options),
                    difficulty=ex.difficulty,
                    tier=ex.tier,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Sampling helpers & fast batched LoopedKVCache rollout generation
# ---------------------------------------------------------------------------


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample next token IDs `(B,)` from `(B, V)` logits with temperature + nucleus top-p."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token above threshold so at least 1 token is always kept.
        remove_mask = (cum_probs - sorted_probs) > float(top_p)
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        picked_sorted = torch.multinomial(probs, num_samples=1, generator=generator)
        return sorted_idx.gather(-1, picked_sorted).squeeze(-1)

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _resolve_stop_ids(tokenizer) -> tuple[set[int], int]:
    stop_ids: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0:
        stop_ids.add(int(eos_id))
    for tok_str, fallback in (
        ("<|im_end|>", QWEN_IM_END_TOKEN_ID),
        ("<|endoftext|>", QWEN_EOT_TOKEN_ID),
    ):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(int(tid))
        elif fallback is not None and fallback < getattr(tokenizer, "vocab_size", fallback + 1):
            stop_ids.add(int(fallback))
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = QWEN_EOT_TOKEN_ID if QWEN_EOT_TOKEN_ID in stop_ids else (next(iter(stop_ids), 0))
    return stop_ids, int(pad_id)


@torch.no_grad()
def generate_rollouts_batch(
    model: nn.Module,
    tokenizer,
    prompt_ids_list: list[list[int]],
    *,
    max_new_tokens: int = 512,
    max_seq_len: int = 2048,
    num_loops: Optional[int] = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    generator: Optional[torch.Generator] = None,
) -> list[list[int]]:
    """Fast batched rollout generation using `LoopedKVCache` for equal-length prompts.

    All entries in `prompt_ids_list` must have identical length (e.g., `G` copies of the
    same prompt or length-bucketed prompts) because `model.py` has no `attention_mask`.
    Stops each row on `<|im_end|>` / `<|endoftext|>` / `eos_token_id` and terminates the
    batch as soon as all rows finish.
    """
    if not prompt_ids_list:
        return []
    prompt_len = len(prompt_ids_list[0])
    if any(len(p) != prompt_len for p in prompt_ids_list):
        raise ValueError("All prompts in generate_rollouts_batch must share exact token length")

    bsz = len(prompt_ids_list)
    stop_ids, pad_id = _resolve_stop_ids(tokenizer)
    steps = min(int(max_new_tokens), max(1, int(max_seq_len) - prompt_len))

    raw_model = unwrap_model(model)
    fwd_params = inspect.signature(raw_model.forward).parameters
    supports_kv_cache = ("use_cache" in fwd_params) and ("past_key_values" in fwd_params)
    supports_loops = "num_loops" in fwd_params
    supports_final_h = ("return_final_hidden" in fwd_params) and hasattr(
        raw_model, "_project_logits_from_emb"
    )

    was_training = model.training
    model.eval()
    try:
        seq = torch.tensor(prompt_ids_list, dtype=torch.long, device=device)
        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        past_kv = None

        for step_idx in range(steps):
            with autocast_ctx():
                if supports_kv_cache:
                    model_in = seq if step_idx == 0 else next_inp
                    if step_idx == 0 and supports_final_h:
                        # Prefill optimization: project only the final prompt token hidden state
                        # instead of materializing (B, T_prompt, vocab_size) logits.
                        kw: dict[str, Any] = {
                            "past_key_values": past_kv,
                            "use_cache": True,
                            "return_logits": False,
                            "return_final_hidden": True,
                        }
                        if supports_loops and num_loops is not None:
                            kw["num_loops"] = num_loops
                        out = model(model_in, **kw)
                        past_kv = out.past_key_values
                        last_logits = raw_model._project_logits_from_emb(out.final_hidden[:, -1, :])
                    else:
                        kw = {
                            "past_key_values": past_kv,
                            "use_cache": True,
                            "return_logits": True,
                        }
                        if supports_loops and num_loops is not None:
                            kw["num_loops"] = num_loops
                        out = model(model_in, **kw)
                        past_kv = out.past_key_values
                        last_logits = out.logits[:, -1, :]
                else:
                    kw = {"num_loops": num_loops} if (supports_loops and num_loops is not None) else {}
                    out = model(seq, **kw)
                    last_logits = out.logits[:, -1, :]

            sampled = _sample_next_token(
                last_logits, temperature=temperature, top_p=top_p, generator=generator
            )
            sampled_list = sampled.tolist()

            next_tokens: list[int] = []
            for i in range(bsz):
                if finished[i]:
                    next_tokens.append(pad_id)
                    continue
                tok_id = int(sampled_list[i])
                generated[i].append(tok_id)
                if tok_id in stop_ids:
                    finished[i] = True
                next_tokens.append(tok_id)

            if all(finished):
                break

            next_inp = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)
            if not supports_kv_cache:
                seq = torch.cat([seq, next_inp], dim=1)
        return generated
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def generate_grouped_rollouts(
    model: nn.Module,
    tokenizer,
    prompts: list[GRPOPrompt],
    *,
    group_size: int = 4,
    rollout_batch_size: int = 8,
    max_new_tokens: int = 512,
    max_seq_len: int = 2048,
    num_loops: Optional[int] = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    generator: Optional[torch.Generator] = None,
) -> tuple[list[list[int]], list[list[list[int]]]]:
    """Generate `group_size` rollouts per prompt using exact-length batching + `LoopedKVCache`.

    Returns:
      (prompt_id_list, grouped_completion_ids)
      where `grouped_completion_ids[p_idx]` has `group_size` completion token-id lists.
    """
    max_prompt_len = max(1, int(max_seq_len) - min(int(max_new_tokens), max(1, int(max_seq_len) // 2)))
    prompt_id_list: list[list[int]] = []
    for pr in prompts:
        ids = _format_chatml_prompt(tokenizer, pr.prompt)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        prompt_id_list.append(ids)

    # Expand each prompt `group_size` times and bucket by exact prompt length.
    buckets: dict[int, list[tuple[int, int, list[int]]]] = {}
    for p_idx, p_ids in enumerate(prompt_id_list):
        for g_idx in range(group_size):
            buckets.setdefault(len(p_ids), []).append((p_idx, g_idx, p_ids))

    grouped: list[list[list[int]]] = [[[] for _ in range(group_size)] for _ in prompts]
    bs = max(1, int(rollout_batch_size))

    for _, items in buckets.items():
        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            batch_prompts = [c[2] for c in chunk]
            comps = generate_rollouts_batch(
                model,
                tokenizer,
                batch_prompts,
                max_new_tokens=max_new_tokens,
                max_seq_len=max_seq_len,
                num_loops=num_loops,
                temperature=temperature,
                top_p=top_p,
                device=device,
                autocast_ctx=autocast_ctx,
                generator=generator,
            )
            for (p_idx, g_idx, _), comp_ids in zip(chunk, comps):
                grouped[p_idx][g_idx] = comp_ids

    return prompt_id_list, grouped


# ---------------------------------------------------------------------------
# Chunked per-token log-probabilities & GRPO/PPO clipped surrogate loss
# ---------------------------------------------------------------------------


def compute_completion_logprobs(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    num_loops: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    logprob_chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact per-token log P(comp_t | prompt, comp_{<t}) in chunks over vocab.

    Uses `return_final_hidden=True` and chunks the `(T_comp, d_emb) -> (T_comp, vocab_size)`
    projection so peak VRAM stays tiny even with the 248k Qwen vocabulary.
    """
    if not completion_ids:
        return torch.zeros((0,), dtype=torch.float32, device=device)

    full_ids = prompt_ids + completion_ids
    p_len = len(prompt_ids)
    c_len = len(completion_ids)
    x = torch.tensor(full_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y_comp = torch.tensor(completion_ids, dtype=torch.long, device=device)

    raw_model = unwrap_model(model)
    fwd_params = inspect.signature(raw_model.forward).parameters
    supports_loops = "num_loops" in fwd_params
    supports_final_h = "return_final_hidden" in fwd_params

    with autocast_ctx():
        if supports_final_h and hasattr(raw_model, "_project_logits_from_emb"):
            kw: dict[str, Any] = {
                "return_logits": False,
                "return_final_hidden": True,
            }
            if supports_loops and num_loops is not None:
                kw["num_loops"] = num_loops
            out = model(x, **kw)
            h_comp = out.final_hidden[0, p_len - 1 : p_len - 1 + c_len, :]  # (C, d_emb)
            cs = max(1, int(logprob_chunk_size))
            chunks: list[torch.Tensor] = []

            def _chunk_logp(h_slice: torch.Tensor, tgt_slice: torch.Tensor) -> torch.Tensor:
                logits_c = raw_model._project_logits_from_emb(h_slice).float()
                tgt_logits = logits_c.gather(-1, tgt_slice.unsqueeze(-1)).squeeze(-1)
                lse = torch.logsumexp(logits_c, dim=-1)
                return tgt_logits - lse

            use_ckpt = torch.is_grad_enabled()
            for start in range(0, c_len, cs):
                end = min(start + cs, c_len)
                h_slice = h_comp[start:end]
                tgt_slice = y_comp[start:end]
                if use_ckpt:
                    lp_c = torch.utils.checkpoint.checkpoint(
                        _chunk_logp,
                        h_slice,
                        tgt_slice,
                        use_reentrant=False,
                    )
                else:
                    lp_c = _chunk_logp(h_slice, tgt_slice)
                chunks.append(lp_c)
            return torch.cat(chunks, dim=0)
        else:
            kw = {"num_loops": num_loops} if (supports_loops and num_loops is not None) else {}
            out = model(x, **kw)
            logits_comp = out.logits[0, p_len - 1 : p_len - 1 + c_len, :].float()
            tgt_logits = logits_comp.gather(-1, y_comp.unsqueeze(-1)).squeeze(-1)
            lse = torch.logsumexp(logits_comp, dim=-1)
            return tgt_logits - lse


def is_zero_variance_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Return True if a group has <= 1 rollout or identical rewards (`max(r) - min(r) < tol`)."""
    if len(rewards) <= 1:
        return True
    return (max(rewards) - min(rewards)) < float(tol)


def compute_group_advantages(
    rewards: list[float],
    *,
    adv_norm: Optional[str] = None,
    norm_by_std: Optional[bool] = None,
    eps: float = 1e-6,
    adv_clip: float = 5.0,
) -> list[float]:
    """Compute group-relative advantages for one prompt's `G` rollouts.

    Supports:
      - `adv_norm="dr_grpo"` (default): `A_i = r_i - mean(r)` (no `/ std(r)` explosion).
      - `adv_norm="std"` (or legacy `norm_by_std=True`): `A_i = (r_i - mean(r)) / (std(r) + eps)`.

    Returns all zeros when reward spread is negligible (`max(r) - min(r) < eps`).
    """
    n = len(rewards)
    if is_zero_variance_group(rewards, tol=eps):
        return [0.0] * n
    if adv_norm is not None:
        if adv_norm == "dr_grpo":
            use_std = False
        elif adv_norm == "std":
            use_std = True
        else:
            raise ValueError(f"Unsupported adv_norm: {adv_norm!r} (expected 'dr_grpo' or 'std')")
    elif norm_by_std is not None:
        use_std = bool(norm_by_std)
    else:
        use_std = False

    mean_r = sum(rewards) / float(n)
    if use_std:
        var_r = sum((r - mean_r) ** 2 for r in rewards) / float(n)
        std_r = math.sqrt(var_r)
        if std_r < eps:
            return [0.0] * n
        denom = std_r + eps
    else:
        denom = 1.0

    out: list[float] = []
    for r in rewards:
        adv = (r - mean_r) / denom
        if adv_clip > 0.0:
            adv = max(-adv_clip, min(adv_clip, adv))
        out.append(float(adv))
    return out


def compute_grpo_token_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: float | torch.Tensor,
    *,
    ref_logp: Optional[torch.Tensor] = None,
    clip_eps: float = 0.2,
    clip_low: Optional[float] = None,
    clip_high: Optional[float] = None,
    kl_coef: float = 0.02,
    loss_norm: str = "token_mean",
    max_new_tokens: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute DAPO Clip-Higher / Dr. GRPO surrogate loss + unbiased k3 KL penalty.

    Args:
      clip_low / clip_high: Asymmetric DAPO Clip-Higher bounds (`[1 - clip_low, 1 + clip_high]`).
        Defaults to `clip_eps` when unset for backward compatibility.
      loss_norm:
        - `"token_mean"`: divide per-token loss sum by completion length `|o_i|`.
        - `"const_max_len"`: Dr. GRPO fixed-constant normalization (`sum / max_new_tokens`),
          which when averaged over `G` rollouts per group equals `sum / (G * max_new_tokens)`
          and removes length bias between short and long wrong answers.

    Returns:
      (loss, mean_kl, clip_frac)
    """
    if new_logp.numel() == 0:
        z = torch.zeros((), dtype=torch.float32, device=new_logp.device)
        return z, z, z

    if loss_norm not in ("token_mean", "const_max_len"):
        raise ValueError(f"Unsupported loss_norm: {loss_norm!r}")
    if loss_norm == "const_max_len" and (max_new_tokens is None or int(max_new_tokens) <= 0):
        raise ValueError("max_new_tokens must be a positive int when loss_norm='const_max_len'")

    eff_low = float(clip_eps if clip_low is None else clip_low)
    eff_high = float(clip_eps if clip_high is None else clip_high)
    low_bound = 1.0 - eff_low
    high_bound = 1.0 + eff_high

    adv = (
        advantage.to(device=new_logp.device, dtype=torch.float32)
        if isinstance(advantage, torch.Tensor)
        else torch.tensor(float(advantage), dtype=torch.float32, device=new_logp.device)
    )
    log_ratio = (new_logp.float() - old_logp.detach().float()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, low_bound, high_bound)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -torch.minimum(surr1, surr2)

    # Advantage-sign-aware clip fraction: only count tokens where the clipped branch is active.
    clipped = (((adv > 0.0) & (ratio > high_bound)) | ((adv < 0.0) & (ratio < low_bound))).float()
    clip_frac = clipped.mean()

    if ref_logp is not None and kl_coef > 0.0:
        # Unbiased, non-negative Schulman k3 KL estimator: exp(r) - r - 1 where r = log(p_ref / p_new)
        ref_diff = (ref_logp.detach().float() - new_logp.float()).clamp(min=-20.0, max=20.0)
        kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0
        mean_kl = kl_per_tok.mean()
        per_tok_total = pg_loss + float(kl_coef) * kl_per_tok
    else:
        mean_kl = torch.zeros((), dtype=torch.float32, device=new_logp.device)
        per_tok_total = pg_loss

    if loss_norm == "const_max_len":
        total_loss = per_tok_total.sum() / float(max_new_tokens)
    else:
        total_loss = per_tok_total.mean()

    return total_loss, mean_kl, clip_frac


def collect_dynamic_rollout_groups(
    pool: VerifiablePromptPool,
    *,
    n_slots: int,
    max_resample_attempts: int = 4,
    step_frac: Optional[float] = None,
    generate_fn,
    score_fn,
    zero_var_tol: float = 1e-6,
) -> dict[str, Any]:
    """DAPO dynamic sampling: resample prompts for zero-variance groups up to `max_resample_attempts`.

    Each of the `n_slots` prompt slots gets 1 initial attempt plus up to `max_resample_attempts`
    resamples whenever `max(r) - min(r) < zero_var_tol`. Slots that remain zero-variance after
    all attempts are skipped so they never inject zero-gradient waste or NaNs.
    """
    effective_groups: list[tuple[GRPOPrompt, list[int], list[list[int]], list[RewardBreakdown], list[float]]] = []
    all_rewards: list[float] = []
    zero_var_skipped = 0
    total_comp_tokens = 0
    n_correct = 0
    n_fmt = 0
    n_loop = 0
    n_unclosed = 0

    pending = max(0, int(n_slots))
    total_rounds = 1 + max(0, int(max_resample_attempts))
    for _ in range(total_rounds):
        if pending <= 0:
            break
        prompts = pool.sample(pending, step_frac=step_frac)
        prompt_id_list, grouped_comps = generate_fn(prompts)
        next_pending = 0
        for pr, p_ids, comps in zip(prompts, prompt_id_list, grouped_comps):
            group_rbs: list[RewardBreakdown] = []
            group_rewards: list[float] = []
            for comp_ids in comps:
                total_comp_tokens += len(comp_ids)
                rb = score_fn(pr, comp_ids)
                group_rbs.append(rb)
                group_rewards.append(rb.total)
                all_rewards.append(rb.total)
                n_correct += int(rb.correct)
                n_fmt += int(rb.format_ok)
                n_loop += int(rb.loop_detected)
                n_unclosed += int(rb.unclosed_think)

            if is_zero_variance_group(group_rewards, tol=zero_var_tol):
                zero_var_skipped += 1
                next_pending += 1
            else:
                effective_groups.append((pr, p_ids, comps, group_rbs, group_rewards))
        pending = next_pending

    return {
        "effective_groups": effective_groups,
        "zero_var_skipped": zero_var_skipped,
        "all_rewards": all_rewards,
        "total_comp_tokens": total_comp_tokens,
        "n_correct": n_correct,
        "n_fmt": n_fmt,
        "n_loop": n_loop,
        "n_unclosed": n_unclosed,
    }


def accumulate_grpo_microbatch_grads(
    model: nn.Module,
    cached_rollouts: list[tuple[list[int], list[int], float, torch.Tensor, Optional[torch.Tensor]]],
    *,
    denom: float,
    rollout_micro_batch: int = 1,
    num_loops: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    logprob_chunk_size: int = 128,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_coef: float = 0.02,
    loss_norm: str = "const_max_len",
    max_new_tokens: int = 512,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> tuple[float, float, float]:
    """Microbatched logprob forward + immediate per-item backward gradient accumulation.

    Calls `.backward()` immediately on each rollout item so at most 1 autograd graph is live
    at any time (preventing OOM on 10 GiB VRAM even for `G=8` and any `rollout_micro_batch`),
    while producing mathematically identical accumulated gradients.
    """
    if not cached_rollouts or denom <= 0.0:
        return 0.0, 0.0, 0.0

    _ = max(1, int(rollout_micro_batch))
    ep_loss = 0.0
    ep_kl = 0.0
    ep_clip = 0.0
    n_items = float(len(cached_rollouts))
    use_scaler = scaler is not None and scaler.is_enabled()

    for p_ids, comp_ids, adv, old_lp, ref_lp in cached_rollouts:
        new_lp = compute_completion_logprobs(
            model,
            p_ids,
            comp_ids,
            num_loops=num_loops,
            device=device,
            autocast_ctx=autocast_ctx,
            logprob_chunk_size=logprob_chunk_size,
        )
        item_loss, item_kl, item_clip = compute_grpo_token_loss(
            new_lp,
            old_lp,
            adv,
            ref_logp=ref_lp,
            clip_low=clip_low,
            clip_high=clip_high,
            kl_coef=kl_coef,
            loss_norm=loss_norm,
            max_new_tokens=max_new_tokens,
        )
        scaled = item_loss / denom
        if use_scaler:
            assert scaler is not None
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        ep_loss += float(item_loss.detach().item()) / denom
        ep_kl += float(item_kl.detach().item()) / n_items
        ep_clip += float(item_clip.detach().item()) / n_items

    return ep_loss, ep_kl, ep_clip


# ---------------------------------------------------------------------------
# Memory-efficient frozen reference policy
# ---------------------------------------------------------------------------


def build_frozen_ref_model(
    policy_model: nn.Module,
    cfg: ModelConfig,
    *,
    device: torch.device,
    ref_dtype: torch.dtype,
    share_engram: bool = True,
) -> nn.Module:
    """Create a frozen inference-only reference copy without extra optimizer states.

    When `share_engram=True` (valid whenever `engram_lr_mult == 0.0`), the reference model
    shares the policy's frozen `engram_table` module so zero duplicate Engram memory is used.
    """
    raw_policy = unwrap_model(policy_model)
    ref_cfg = copy.deepcopy(cfg)
    ref_cfg.engram_dropout = 0.0
    ref_model = build_model(ref_cfg, load_canon_from_tokenizer=False)
    ref_model.load_state_dict(raw_policy.state_dict(), strict=True)

    if share_engram and getattr(raw_policy, "engram_table", None) is not None:
        ref_model.engram_table = raw_policy.engram_table

    ref_model.set_grad_checkpointing("none")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Move non-shared parameters to target device/dtype
    if share_engram and getattr(ref_model, "engram_table", None) is not None:
        engram_mod = ref_model.engram_table
        ref_model.engram_table = None
        ref_model.to(device=device, dtype=ref_dtype)
        ref_model.engram_table = engram_mod
    else:
        ref_model.to(device=device, dtype=ref_dtype)
    return ref_model


# ---------------------------------------------------------------------------
# Periodic verifiable evaluation
# ---------------------------------------------------------------------------


def _count_think_bpe_tokens(tokenizer, text: str) -> int:
    """Count exact BPE tokens inside `<think>...</think>` using the policy tokenizer."""
    _, _, think_inner = analyze_think_format("gsm8k", text)
    if not think_inner:
        return 0
    return len(tokenizer.encode(think_inner, add_special_tokens=False))


@torch.no_grad()
def evaluate_grpo_policy(
    model: nn.Module,
    tokenizer,
    eval_prompts: list[GRPOPrompt],
    *,
    max_new_tokens: int = 512,
    max_seq_len: int = 2048,
    num_loops: Optional[int] = None,
    rollout_batch_size: int = 8,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    soft_think_tokens: int = 200,
    max_think_tokens: int = 1024,
) -> dict[str, Any]:
    """Run greedy evaluation on a fixed held-out synthetic verifiable eval set."""
    if not eval_prompts:
        return {}
    _, grouped = generate_grouped_rollouts(
        model,
        tokenizer,
        eval_prompts,
        group_size=1,
        rollout_batch_size=rollout_batch_size,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        num_loops=num_loops,
        temperature=0.0,
        top_p=1.0,
        device=device,
        autocast_ctx=autocast_ctx,
    )
    n = len(eval_prompts)
    n_correct = 0
    n_fmt = 0
    n_loop = 0
    n_unclosed = 0
    think_toks_sum = 0
    reward_sum = 0.0
    per_fam: dict[str, list[int]] = {}

    for pr, comps in zip(eval_prompts, grouped):
        comp_ids = comps[0]
        text = tokenizer.decode(comp_ids, skip_special_tokens=False)
        think_toks = _count_think_bpe_tokens(tokenizer, text)
        rb = score_grpo_response(
            pr.eval_task,
            text,
            pr.target,
            options=pr.options,
            response_token_count=len(comp_ids),
            think_token_count=think_toks,
            soft_think_tokens=soft_think_tokens,
            max_think_tokens=max_think_tokens,
        )
        n_correct += int(rb.correct)
        n_fmt += int(rb.format_ok)
        n_loop += int(rb.loop_detected)
        n_unclosed += int(rb.unclosed_think)
        think_toks_sum += rb.think_tokens
        reward_sum += rb.total
        per_fam.setdefault(pr.family, []).append(int(rb.correct))

    return {
        "n": n,
        "acc": round(n_correct / max(1, n), 4),
        "format_rate": round(n_fmt / max(1, n), 4),
        "loop_rate": round(n_loop / max(1, n), 4),
        "unclosed_rate": round(n_unclosed / max(1, n), 4),
        "mean_think_tokens": round(think_toks_sum / max(1, n), 1),
        "mean_reward": round(reward_sum / max(1, n), 4),
        "per_family_acc": {
            fam: round(sum(v) / max(1, len(v)), 4) for fam, v in sorted(per_fam.items())
        },
    }


# ---------------------------------------------------------------------------
# CLI & main GRPO training loop
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4 GRPO RL trainer with verifiable rewards")
    p.add_argument("--ckpt", type=str, default="", help="Starting SFT checkpoint .pt")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=[
            "plain_50m",
            "looped_50m",
            "looped_engram_50m",
            "looped_engram_50m_v15",
            "looped_engram_100m_v2b",
            "looped_engram_100m_v2c",
        ],
    )
    p.add_argument("--out-dir", type=str, default="runs/grpo")
    p.add_argument("--seed", type=int, default=42)

    # Rollout & prompt settings
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8, help="Number of rollouts G per prompt (default: 8)")
    p.add_argument("--rollout-batch-size", type=int, default=8)
    p.add_argument(
        "--rollout-micro-batch",
        type=int,
        default=1,
        help="Rollouts per microbatched backward pass for logprob accumulation (default: 1)",
    )
    p.add_argument(
        "--max-resample-attempts",
        type=int,
        default=4,
        help="DAPO dynamic sampling: max prompt resamples per zero-variance slot (default: 4)",
    )
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--task-families",
        type=str,
        default=",".join(SYNTHETIC_TASK_FAMILIES),
        help="Comma-separated synthetic verifiable task families",
    )
    p.add_argument(
        "--curriculum",
        type=str,
        default="tiered",
        choices=["tiered", "off"],
        help="Easy-to-hard math curriculum schedule (default: tiered)",
    )
    p.add_argument(
        "--prompt-jsonl",
        type=str,
        default="",
        help="Optional verifiable prompt JSONL (e.g. GSM8K/SVAMP train) to mix with synthetic tasks",
    )
    p.add_argument("--jsonl-prob", type=float, default=0.4)
    p.add_argument(
        "--eval-cache-dir",
        type=str,
        default="",
        help="Optional eval_reasoning.py cache dir for strict zero-contamination filtering",
    )

    # Reward shaping
    p.add_argument("--format-bonus", type=float, default=0.15)
    p.add_argument("--soft-think-tokens", type=int, default=200)
    p.add_argument("--max-think-tokens", type=int, default=1024)
    p.add_argument("--max-length-penalty", type=float, default=0.05)
    p.add_argument("--loop-penalty", type=float, default=-0.6)
    p.add_argument(
        "--max-partial-credit",
        type=float,
        default=0.0,
        help="Optional hardened intermediate-step partial credit cap for tier>=2 math (default: 0.0)",
    )

    # DAPO / Dr. GRPO optimization
    p.add_argument(
        "--grpo-epochs",
        type=int,
        default=2,
        help="PPO/DAPO policy epochs per rollout batch (default: 2 so Clip-Higher is active)",
    )
    p.add_argument(
        "--clip-low",
        type=float,
        default=None,
        help="DAPO Clip-Higher lower clip epsilon (default: 0.2)",
    )
    p.add_argument(
        "--clip-high",
        type=float,
        default=None,
        help="DAPO Clip-Higher upper clip epsilon (default: 0.28)",
    )
    p.add_argument(
        "--clip-eps",
        type=float,
        default=None,
        help="Legacy symmetric clip epsilon (overrides unset --clip-low/--clip-high)",
    )
    p.add_argument("--kl-coef", type=float, default=0.02)
    p.add_argument("--adv-clip", type=float, default=5.0)
    p.add_argument(
        "--adv-norm",
        type=str,
        default="dr_grpo",
        choices=["dr_grpo", "std"],
        help="Advantage normalization: 'dr_grpo' (r - mean(r)) or 'std' ((r - mean(r)) / std(r))",
    )
    p.add_argument(
        "--loss-norm",
        type=str,
        default="const_max_len",
        choices=["token_mean", "const_max_len"],
        help="Token loss normalization: Dr. GRPO 'const_max_len' (G * max_new_tokens) or 'token_mean'",
    )
    p.add_argument(
        "--norm-adv-by-std",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy alias for --adv-norm std / dr_grpo",
    )
    p.add_argument("--logprob-chunk-size", type=int, default=128)
    p.add_argument("--ref-on-cpu", action="store_true", help="Keep frozen reference model on CPU")
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--muon-lr", type=float, default=5e-5)
    p.add_argument("--muon-wd", type=float, default=0.0)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["wsd", "cosine"])
    p.add_argument("--wsd-decay-shape", type=str, default="linear", choices=["linear", "cosine"])
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.20)
    p.add_argument(
        "--engram-lr-mult",
        type=float,
        default=0.0,
        help="Engram table LR multiplier during GRPO (default: 0.0 freezes Engram)",
    )
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-dropout", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Loops & runtime
    p.add_argument("--min-loops", type=int, default=0)
    p.add_argument("--max-loops", type=int, default=0)
    p.add_argument("--eval-loops", type=int, default=0, help="Loops for periodic eval (0 = max_loops)")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--grad-checkpoint-mode",
        type=str,
        default="none",
        choices=["none", "mlp", "every2", "full", "loop"],
    )
    p.add_argument(
        "--sdpa-backend",
        type=str,
        default="auto",
        choices=["auto", "cudnn", "flash", "efficient", "math"],
    )
    p.add_argument("--no-fused-ops", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-samples", type=int, default=25)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--keep-last-ckpts", type=int, default=3)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--backup-dir", type=str, default="")
    p.add_argument("--backup-url", type=str, default="")
    p.add_argument("--small-engram-for-test", action="store_true")
    args = p.parse_args(argv)
    if args.clip_low is None:
        args.clip_low = float(args.clip_eps) if args.clip_eps is not None else 0.2
    if args.clip_high is None:
        args.clip_high = float(args.clip_eps) if args.clip_eps is not None else 0.28
    if args.clip_eps is None:
        args.clip_eps = float(args.clip_low)
    if args.norm_adv_by_std is not None:
        args.adv_norm = "std" if args.norm_adv_by_std else "dr_grpo"
    else:
        args.norm_adv_by_std = args.adv_norm == "std"
    return args


def train_grpo(
    args: argparse.Namespace,
    tokenizer=None,
    model_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if use_cuda and args.dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif use_cuda and args.dtype == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32

    use_amp = use_cuda and amp_dtype in (torch.bfloat16, torch.float16)
    autocast_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=amp_dtype))
        if use_amp
        else nullcontext
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = find_resume_checkpoint(out_dir, args.resume)
    resume_payload = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path is not None
        else None
    )

    engram_dropout = float(getattr(args, "engram_dropout", 0.0))
    if engram_dropout > 0.0:
        print(
            f"[grpo-warn] engram_dropout={engram_dropout} breaks old_logp/new_logp parity "
            f"across eval/train modes; forcing engram_dropout=0.0 during GRPO.",
            flush=True,
        )
        engram_dropout = 0.0
    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.load_state_dict(dict(resume_payload["model_state_dict"]), strict=True)
    elif args.ckpt:
        ckpt_payload = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.load_state_dict(dict(ckpt_payload["model_state_dict"]), strict=True)
        print(f"[grpo] loaded starting policy weights from {args.ckpt}", flush=True)
    else:
        ov: dict[str, Any] = {
            "sdpa_backend": args.sdpa_backend,
            "use_fused_ops": not args.no_fused_ops,
            "engram_dropout": engram_dropout,
        }
        if args.small_engram_for_test:
            ov["engram_2gram_primes"] = (1009, 1013, 1019, 1021)
            ov["engram_3gram_primes"] = (2003, 2011, 2017, 2027)
        if model_overrides:
            ov.update(model_overrides)
        cfg = get_preset_config(args.variant, **ov)
        model = build_model(cfg, load_canon_from_tokenizer=False)

    if getattr(model, "engram_table", None) is not None:
        model.engram_table.dropout.p = engram_dropout

    ckpt_mode = args.grad_checkpoint_mode
    if args.grad_checkpoint and ckpt_mode == "none":
        ckpt_mode = "loop" if cfg.is_looped else "full"

    req_min_loops = args.min_loops
    req_max_loops = args.max_loops
    if (
        resume_payload is not None
        and req_min_loops == 0
        and req_max_loops == 0
        and "loop_range" in resume_payload
    ):
        lr_saved = resume_payload["loop_range"]
        req_min_loops = int(lr_saved.get("min", 0))
        req_max_loops = int(lr_saved.get("max", 0))
    loop_min, loop_max = resolve_loop_range(cfg, req_min_loops, req_max_loops)
    eval_loops = args.eval_loops if args.eval_loops > 0 else loop_max

    model.set_grad_checkpointing(ckpt_mode)
    model.set_sdpa_backend(args.sdpa_backend)
    model.set_fused_ops(not args.no_fused_ops)
    model.to(device)
    param_counts = count_parameters(model)

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)

    # Build frozen reference policy when KL penalty is active.
    ref_model: Optional[nn.Module] = None
    ref_device = torch.device("cpu") if args.ref_on_cpu else device
    ref_dtype = torch.float32 if ref_device.type == "cpu" else amp_dtype
    if args.kl_coef > 0.0:
        # If resuming, prefer initial --ckpt weights as reference if provided; else current weights.
        if resume_payload is not None and args.ckpt:
            init_payload = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
            ref_cfg = ModelConfig.from_dict(init_payload["config"])
            ref_cfg.sdpa_backend = args.sdpa_backend
            ref_cfg.use_fused_ops = not args.no_fused_ops
            ref_cfg.engram_dropout = 0.0
            ref_model = build_model(ref_cfg, load_canon_from_tokenizer=False)
            ref_model.load_state_dict(dict(init_payload["model_state_dict"]), strict=True)
            share_engram_resume = (
                args.engram_lr_mult == 0.0
                and ref_device == device
                and getattr(model, "engram_table", None) is not None
            )
            if share_engram_resume:
                ref_model.engram_table = model.engram_table
            ref_model.set_grad_checkpointing("none")
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            if share_engram_resume:
                em = ref_model.engram_table
                ref_model.engram_table = None
                ref_model.to(device=ref_device, dtype=ref_dtype)
                ref_model.engram_table = em
            else:
                ref_model.to(device=ref_device, dtype=ref_dtype)
        else:
            ref_model = build_frozen_ref_model(
                model,
                cfg,
                device=ref_device,
                ref_dtype=ref_dtype,
                share_engram=(args.engram_lr_mult == 0.0 and ref_device == device),
            )

    if args.engram_lr_mult == 0.0:
        engram_mod = getattr(model, "engram_table", None)
        if engram_mod is not None:
            for p in engram_mod.parameters():
                p.requires_grad_(False)

    optimizer = build_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_weight_decay=args.muon_wd,
        engram_lr_mult=args.engram_lr_mult,
        engram_weight_decay=args.engram_wd,
        muon_momentum=args.muon_momentum,
        use_fused_adamw=use_cuda,
    )

    start_step = 0
    tokens_seen = 0
    if resume_payload is not None:
        opt_status = load_optimizer_state_compat(
            optimizer,
            resume_payload["optimizer_state_dict"],
            unwrap_model(model),
            saved_model_sd=resume_payload.get("model_state_dict"),
        )
        if scaler.is_enabled() and "scaler_state_dict" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler_state_dict"])
        start_step = int(resume_payload.get("step", 0))
        tokens_seen = int(resume_payload.get("tokens_seen", 0))
        rng_state = resume_payload.get("rng_state")
        if rng_state is not None:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if use_cuda and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        print(
            f"[grpo-resume] loaded {resume_path} at step={start_step} opt_state={opt_status}",
            flush=True,
        )

    contamination_filter: Optional[ContaminationFilter] = None
    if args.eval_cache_dir:
        contamination_filter = ContaminationFilter()
        loaded = contamination_filter.load_eval_cache_dir(args.eval_cache_dir)
        print(f"[grpo] loaded {loaded:,d} eval prompts for zero-contamination guard", flush=True)

    families = tuple(f.strip() for f in args.task_families.split(",") if f.strip())
    use_curriculum = getattr(args, "curriculum", "tiered") == "tiered"
    pool = VerifiablePromptPool(
        families=families,
        prompt_jsonl=args.prompt_jsonl,
        jsonl_prob=args.jsonl_prob,
        contamination_filter=contamination_filter,
        use_curriculum=use_curriculum,
        seed=args.seed + start_step,
    )

    # Fixed held-out synthetic eval set (distinct seed so it never overlaps train prompts)
    eval_pool = VerifiablePromptPool(
        families=families,
        contamination_filter=contamination_filter,
        use_curriculum=False,
        seed=args.seed + 999_999,
    )
    eval_prompts = eval_pool.sample(args.eval_samples) if args.eval_every > 0 and args.eval_samples > 0 else []

    total_steps = max(1, int(args.max_steps))
    warmup_steps = int(total_steps * args.warmup_frac)
    decay_steps = int(total_steps * args.decay_frac)
    metrics_path = out_dir / "metrics_grpo.jsonl"

    eff_max_seq_len = min(int(args.max_seq_len), int(cfg.max_seq_len))
    adv_norm = str(getattr(args, "adv_norm", "dr_grpo"))
    loss_norm = str(getattr(args, "loss_norm", "const_max_len"))
    clip_low = float(getattr(args, "clip_low", getattr(args, "clip_eps", 0.2)))
    clip_high = float(getattr(args, "clip_high", getattr(args, "clip_eps", 0.28)))
    max_resample_attempts = int(getattr(args, "max_resample_attempts", 4))
    rollout_micro_batch = max(1, int(getattr(args, "rollout_micro_batch", 1)))
    max_partial_credit = float(getattr(args, "max_partial_credit", 0.0))
    opt_step = int(resume_payload.get("opt_step", start_step)) if resume_payload is not None else start_step

    print(
        f"[grpo] variant={cfg.variant} steps={start_step}->{total_steps} "
        f"prompts={args.prompts_per_step}xG={args.group_size} max_new={args.max_new_tokens} "
        f"loops={loop_min}..{loop_max} adv={adv_norm} loss={loss_norm} "
        f"clip=[{clip_low:.2f},{clip_high:.2f}] epochs={args.grpo_epochs} "
        f"resample={max_resample_attempts} kl_coef={args.kl_coef} ckpt={ckpt_mode} device={device}",
        flush=True,
    )

    rollout_gen = torch.Generator(device=device)
    rollout_gen.manual_seed(args.seed + 10_000 + start_step)

    reward_history: list[float] = []
    loss_history: list[float] = []
    eval_history: list[dict[str, Any]] = []
    zero_var_skipped_history: list[int] = []
    effective_groups_history: list[int] = []
    t_log = time.perf_counter()

    for step in range(start_step + 1, total_steps + 1):
        # Drive LR schedule and curriculum strictly from `opt_step` so skipped zero-var steps
        # do not advance LR decay or curriculum progression.
        lr_mult = get_lr_multiplier(
            args.lr_schedule,
            opt_step,
            total_steps,
            warmup_steps,
            decay_steps,
            args.min_lr_ratio,
            wsd_decay_shape=args.wsd_decay_shape,
        )
        for group in optimizer.param_groups:
            group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult

        step_num_loops: Optional[int] = (
            (random.randint(loop_min, loop_max) if loop_max > loop_min else loop_min)
            if cfg.is_looped
            else None
        )
        step_frac = (
            (min(1.0, opt_step / float(max(1, total_steps - 1))) if total_steps > 1 else 0.0)
            if use_curriculum
            else None
        )

        # 1-2. DAPO dynamic sampling: sample prompts, generate G rollouts, score & filter zero-var groups
        def _gen_fn(batch_prompts: list[GRPOPrompt]) -> tuple[list[list[int]], list[list[list[int]]]]:
            return generate_grouped_rollouts(
                model,
                tokenizer,
                batch_prompts,
                group_size=args.group_size,
                rollout_batch_size=args.rollout_batch_size,
                max_new_tokens=args.max_new_tokens,
                max_seq_len=eff_max_seq_len,
                num_loops=step_num_loops,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
                autocast_ctx=autocast_ctx,
                generator=rollout_gen,
            )

        def _score_fn(pr: GRPOPrompt, comp_ids: list[int]) -> RewardBreakdown:
            text = tokenizer.decode(comp_ids, skip_special_tokens=False)
            think_toks = _count_think_bpe_tokens(tokenizer, text)
            return score_grpo_response(
                pr.eval_task,
                text,
                pr.target,
                options=pr.options,
                prompt=pr.prompt,
                tier=pr.tier,
                response_token_count=len(comp_ids),
                think_token_count=think_toks,
                format_bonus=args.format_bonus,
                soft_think_tokens=args.soft_think_tokens,
                max_think_tokens=args.max_think_tokens,
                max_length_penalty=args.max_length_penalty,
                loop_penalty_value=args.loop_penalty,
                max_partial_credit=max_partial_credit,
            )

        dyn = collect_dynamic_rollout_groups(
            pool,
            n_slots=args.prompts_per_step,
            max_resample_attempts=max_resample_attempts,
            step_frac=step_frac,
            generate_fn=_gen_fn,
            score_fn=_score_fn,
        )
        effective_groups_list = dyn["effective_groups"]
        zero_var_skipped = int(dyn["zero_var_skipped"])
        n_effective_groups = len(effective_groups_list)
        all_rewards = dyn["all_rewards"]
        n_correct = int(dyn["n_correct"])
        n_fmt = int(dyn["n_fmt"])
        n_loop = int(dyn["n_loop"])
        n_unclosed = int(dyn["n_unclosed"])
        step_comp_tokens = int(dyn["total_comp_tokens"])

        rollout_items: list[tuple[list[int], list[int], float, RewardBreakdown]] = []
        for _, p_ids, comps, group_rbs, group_rewards in effective_groups_list:
            advs = compute_group_advantages(
                group_rewards,
                adv_norm=adv_norm,
                adv_clip=args.adv_clip,
            )
            for comp_ids, adv, rb in zip(comps, advs, group_rbs):
                if comp_ids:
                    rollout_items.append((p_ids, comp_ids, adv, rb))

        tokens_seen += step_comp_tokens
        mean_reward = sum(all_rewards) / max(1, len(all_rewards))
        reward_history.append(mean_reward)
        zero_var_skipped_history.append(zero_var_skipped)
        effective_groups_history.append(n_effective_groups)

        # 3. Precompute old_logprobs & ref_logprobs (no_grad) before PPO/GRPO update epochs
        model.eval()
        cached_rollouts: list[tuple[list[int], list[int], float, torch.Tensor, Optional[torch.Tensor]]] = []
        with torch.no_grad():
            for p_ids, comp_ids, adv, _ in rollout_items:
                old_lp = compute_completion_logprobs(
                    model,
                    p_ids,
                    comp_ids,
                    num_loops=step_num_loops,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    logprob_chunk_size=args.logprob_chunk_size,
                ).detach()
                ref_lp: Optional[torch.Tensor] = None
                if ref_model is not None and args.kl_coef > 0.0:
                    ref_ac = (
                        (lambda: torch.amp.autocast(device_type="cuda", dtype=ref_dtype))
                        if (ref_device.type == "cuda" and ref_dtype in (torch.bfloat16, torch.float16))
                        else nullcontext
                    )
                    ref_lp = compute_completion_logprobs(
                        ref_model,
                        p_ids,
                        comp_ids,
                        num_loops=step_num_loops,
                        device=ref_device,
                        autocast_ctx=ref_ac,
                        logprob_chunk_size=args.logprob_chunk_size,
                    ).to(device=device).detach()
                cached_rollouts.append((p_ids, comp_ids, adv, old_lp, ref_lp))

        # 4. Clipped DAPO / Dr. GRPO policy updates (microbatched logprob accumulation)
        model.train()
        step_loss_val = 0.0
        step_kl_val = 0.0
        step_clip_val = 0.0
        n_updates = 0
        step_did_opt = False

        if cached_rollouts and n_effective_groups > 0:
            denom = (
                float(n_effective_groups * args.group_size)
                if loss_norm == "const_max_len"
                else float(len(cached_rollouts))
            )
            for _ in range(max(1, int(args.grpo_epochs))):
                optimizer.zero_grad(set_to_none=True)
                ep_loss, ep_kl, ep_clip = accumulate_grpo_microbatch_grads(
                    model,
                    cached_rollouts,
                    denom=denom,
                    rollout_micro_batch=rollout_micro_batch,
                    num_loops=step_num_loops,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    logprob_chunk_size=args.logprob_chunk_size,
                    clip_low=clip_low,
                    clip_high=clip_high,
                    kl_coef=args.kl_coef,
                    loss_norm=loss_norm,
                    max_new_tokens=args.max_new_tokens,
                    scaler=scaler,
                )

                step_ok = True
                if args.grad_clip > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if not scaler.is_enabled() and not bool(torch.isfinite(total_norm).item()):
                        step_ok = False
                        print(
                            f"[grpo-warn] step={step} non-finite grad_norm={total_norm}; skipping",
                            flush=True,
                        )
                if step_ok:
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    step_did_opt = True
                else:
                    optimizer.zero_grad(set_to_none=True)

                step_loss_val += ep_loss
                step_kl_val += ep_kl
                step_clip_val += ep_clip
                n_updates += 1

        if step_did_opt:
            opt_step += 1

        if n_updates > 0:
            step_loss_val /= n_updates
            step_kl_val /= n_updates
            step_clip_val /= n_updates
        loss_history.append(step_loss_val)

        # 5. Logging
        if step % args.log_every == 0 or step == start_step + 1 or step == total_steps:
            dt = max(1e-6, time.perf_counter() - t_log)
            n_tot = max(1, len(all_rewards))
            cur_lr = optimizer.param_groups[0]["lr"]
            rec = {
                "step": step,
                "opt_step": opt_step,
                "tokens_seen": tokens_seen,
                "grpo_loss": round(step_loss_val, 5),
                "mean_reward": round(mean_reward, 4),
                "acc": round(n_correct / n_tot, 4),
                "format_rate": round(n_fmt / n_tot, 4),
                "loop_rate": round(n_loop / n_tot, 4),
                "unclosed_rate": round(n_unclosed / n_tot, 4),
                "kl": round(step_kl_val, 5),
                "clip_frac": round(step_clip_val, 4),
                "active_rollouts": len(cached_rollouts),
                "effective_groups": n_effective_groups,
                "zero_var_skipped": zero_var_skipped,
                "num_loops": step_num_loops if step_num_loops is not None else 1,
                "lr": cur_lr,
                "sec": round(dt, 2),
            }
            print(
                f"[grpo] step {step:5d}/{total_steps} | rew {mean_reward:+.3f} | "
                f"acc {rec['acc']*100:5.1f}% | fmt {rec['format_rate']*100:5.1f}% | "
                f"loop {rec['loop_rate']*100:4.1f}% | eff_g {n_effective_groups}/{args.prompts_per_step} "
                f"(skip {zero_var_skipped}) | kl {step_kl_val:.4f} | "
                f"loss {step_loss_val:+.4f} | lr {cur_lr:.2e}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            t_log = time.perf_counter()

        # 6. Periodic held-out verifiable eval
        if eval_prompts and args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
            ev = evaluate_grpo_policy(
                model,
                tokenizer,
                eval_prompts,
                max_new_tokens=args.max_new_tokens,
                max_seq_len=eff_max_seq_len,
                num_loops=eval_loops if cfg.is_looped else None,
                rollout_batch_size=args.rollout_batch_size,
                device=device,
                autocast_ctx=autocast_ctx,
                soft_think_tokens=args.soft_think_tokens,
                max_think_tokens=args.max_think_tokens,
            )
            ev["step"] = step
            eval_history.append(ev)
            print(
                f"[grpo-eval] step {step:5d} | acc {ev['acc']*100:5.1f}% | "
                f"fmt {ev['format_rate']*100:5.1f}% | loop {ev['loop_rate']*100:4.1f}% | "
                f"think_tok {ev['mean_think_tokens']:.1f} | rew {ev['mean_reward']:+.3f}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"eval": ev}) + "\n")

        # 7. Checkpointing
        if args.save_every > 0 and step % args.save_every == 0:
            step_ckpt = out_dir / f"ckpt_step_{step}.pt"
            latest_ckpt = out_dir / "ckpt_latest.pt"
            save_checkpoint(
                step_ckpt,
                model,
                optimizer,
                cfg,
                step,
                tokens_seen,
                None,
                param_counts,
                scaler=scaler,
                extra_meta={"loop_range": {"min": loop_min, "max": loop_max}, "stage": "grpo", "opt_step": opt_step},
            )
            link_or_copy_checkpoint(step_ckpt, latest_ckpt)
            if args.backup_dir or args.backup_url:
                backup_checkpoint(latest_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url)
            rotate_step_checkpoints(out_dir, args.keep_last_ckpts)

    final_ckpt = out_dir / "ckpt_final.pt"
    if total_steps > start_step or not final_ckpt.exists():
        save_checkpoint(
            final_ckpt,
            model,
            optimizer,
            cfg,
            total_steps,
            tokens_seen,
            None,
            param_counts,
            scaler=scaler,
            backup_dir=args.backup_dir,
            backup_url=args.backup_url,
            extra_meta={"loop_range": {"min": loop_min, "max": loop_max}, "stage": "grpo", "opt_step": opt_step},
        )
        link_or_copy_checkpoint(final_ckpt, out_dir / "ckpt_latest.pt")

    return {
        "final_checkpoint": str(final_ckpt),
        "steps": total_steps,
        "opt_steps": opt_step,
        "tokens_seen": tokens_seen,
        "reward_history": reward_history,
        "loss_history": loss_history,
        "eval_history": eval_history,
        "zero_var_skipped_history": zero_var_skipped_history,
        "effective_groups_history": effective_groups_history,
    }


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    train_grpo(args)


if __name__ == "__main__":
    main()
