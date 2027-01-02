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
import hashlib
import inspect
import json
import math
import pickle
import random
import time
import warnings
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    get_preset_config,
)
from eval_reasoning import (
    _format_and_truncate_chatml_prompt,
    _format_chatml_prompt,
    extract_answer,
    extract_numeric_answer,
    format_task_prompt,
)
from model import (
    CUDAGraphDecodeRunner,
    LoopedKVCache,
    ModelOutput,
    build_model,
    count_parameters,
    resolve_loop_range,
)
import chat as chat_mod  # acyclic: chat.py imports config/model/tokenizer_utils only
from optim import build_optimizer, load_optimizer_state_compat, resolve_fp8_ce_flag
from fp8_utils import apply_fp8_training, recommend_fp8_recipe, refresh_fp8_weights
from losses import fused_linear_logprob, has_triton_ce
from reasoning_tasks import (
    ContaminationFilter,
    RewardBreakdown,
    SYNTHETIC_TASK_FAMILIES,
    TIER_FAMILIES,
    FAMILY_TO_EVAL_TASK,
    VerifiableExample,
    analyze_think_format,
    curriculum_tier_weights,
    generate_verifiable_example,
    has_dangerous_numerics,
    is_safe_numeric_input,
    raw_answer_candidate,
    safe_normalize_number,
    score_grpo_response,
    strip_task_prompt_wrapper,
    tail_has_huge_plain_number,
)
from tokenizer_utils import load_qwen_tokenizer
from train import (
    backup_checkpoint,
    find_resume_checkpoint,
    get_lr_multiplier,
    link_or_copy_checkpoint,
    resolve_fp8_dw_mode,
    rotate_step_checkpoints,
    save_checkpoint,
    set_seed,
    unwrap_model,
)


# ---------------------------------------------------------------------------
# Prompt pool (programmatic synthetic + optional verifiable JSONL)
# ---------------------------------------------------------------------------

# eval_task values the verifiable reward can actually score (extract_answer dispatch).
# JSONL rows with any other task (e.g. "mc") are dropped at load instead of being
# accepted and scored as format-only noise.
SUPPORTED_VERIFIABLE_EVAL_TASKS = frozenset(
    {
        "gsm8k",
        "svamp",
        "bbh_bool",
        "bbh_nav",
        "bbh_track3",
        "math500",
        "mmlu_pro",
        "if_bullets",
        "if_json",
        "if_concise",
        "if_antirepeat",
    }
)
_EVAL_TASK_ALIASES: dict[str, str] = {
    "arithmetic": "gsm8k",
}

# Sources whose gold targets are heuristic/self-extracted from the same row text
# (circular GT). They can be corrupted (e.g. orca_math last-number fallback,
# metamath non-scalar boxed answers) and must not silently poison GRPO rewards.
# Rows carrying an explicit `"gold_verified": true` flag are still accepted, and
# callers can override via `exclude_jsonl_sources` / `include_circular_gt_sources`.
_CIRCULAR_GT_SOURCES = frozenset({"metamath", "orca_math"})


def _apply_task_wrapper_to_messages(
    messages: list[dict[str, str]], eval_task: str
) -> list[dict[str, str]]:
    """Return a copy of `messages` whose final user turn carries the task wrapper.

    `VerifiablePromptPool` stores the formatted task prompt (with the eval suffix
    such as "Respond with only the correct option letter..." or the gsm8k
    `#### <number>` instruction) in `GRPOPrompt.prompt`. When generation uses the
    structured ChatML `messages` field instead, the last user turn must carry the
    same suffix or the policy is trained on prompt text that differs from eval.
    The transform is idempotent (`strip_task_prompt_wrapper` first).
    """
    if not messages or not eval_task:
        return [dict(m) for m in messages]
    out = [dict(m) for m in messages]
    for msg in reversed(out):
        if str(msg.get("role", "")).strip().lower() != "user":
            continue
        content = str(msg.get("content", "") or "")
        cleaned = strip_task_prompt_wrapper(content)
        try:
            formatted = format_task_prompt(eval_task, cleaned)
        except ValueError:
            return out
        if formatted:
            msg["content"] = formatted
        break
    return out


def _first_present_str(rec: dict[str, Any], keys: tuple[str, ...]) -> str:
    """First present, non-empty string value among `keys` (preserves numeric 0)."""
    for k in keys:
        v = rec.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""


@dataclass
class GRPOPrompt:
    """One verifiable prompt for GRPO rollout generation and scoring."""

    family: str
    eval_task: str
    prompt: str
    target: str
    options: dict[str, Any] = field(default_factory=dict)
    difficulty: str = "medium"
    tier: int = 2
    # Full ChatML message context for messages-format JSONL rows (system /
    # multi-turn history preserved by `_normalize_messages_row`).
    messages: list[dict[str, str]] = field(default_factory=list)
    # Bandit curriculum key components: kind in {"synth", "jsonl"}, source = row source.
    kind: str = "synth"
    source: str = ""
    # True when a JSONL messages row already carried an explicit formatted_prompt;
    # generation then preserves its messages verbatim instead of re-applying wrappers.
    messages_preformatted: bool = False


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
        holdout_frac: float = 0.0,
        exclude_jsonl_sources: Optional[tuple[str, ...] | set[str] | list[str]] = None,
        include_circular_gt_sources: bool = False,
    ) -> None:
        self.families = tuple(families) if families else SYNTHETIC_TASK_FAMILIES
        # Preserve ALL explicit --family-weights keys, including JSONL source
        # names (gsm8k, svamp, metamath, orca_math, arithmetic_tier1, ...) that
        # are not synthetic families. `sample()` looks JSONL prompt weights up
        # by `pr.family`, so dropping them silently reverted them to 1.0.
        fw_in = family_weights or {}
        self.family_weight_map: dict[str, float] = {
            f: float(fw_in.get(f, 1.0)) for f in self.families
        }
        for k, v in fw_in.items():
            self.family_weight_map[str(k)] = float(v)
        self.family_weights = [self.family_weight_map[f] for f in self.families]
        self.exclude_jsonl_sources = frozenset(
            str(s).strip()
            for s in (exclude_jsonl_sources or ())
            if str(s).strip()
        )
        self.include_circular_gt_sources = bool(include_circular_gt_sources)
        self._excluded_gt_sources: set[str] = set(self.exclude_jsonl_sources)
        if not self.include_circular_gt_sources:
            self._excluded_gt_sources |= set(_CIRCULAR_GT_SOURCES)
        self.contamination_filter = contamination_filter
        self.use_curriculum = bool(use_curriculum)
        self.rng = random.Random(seed)
        self.jsonl_prob = float(jsonl_prob)
        if not math.isfinite(self.jsonl_prob) or not (0.0 <= self.jsonl_prob <= 1.0):
            raise ValueError(
                f"jsonl_prob must be finite and in [0, 1], got {jsonl_prob!r}"
            )
        self.jsonl_prompts: list[GRPOPrompt] = []
        # RL-7: deterministic train/holdout split of the JSONL prompt pool. The
        # holdout slice is never sampled during training and feeds the
        # train-vs-holdout reward-gap monitor.
        self.holdout_prompts: list[GRPOPrompt] = []
        self.holdout_frac = float(holdout_frac)
        if not (0.0 <= self.holdout_frac < 1.0):
            raise ValueError(
                f"holdout_frac must be in [0, 1), got {self.holdout_frac} "
                "(1.0 would hold out the entire prompt pool)"
            )

        if prompt_jsonl:
            self._load_prompt_jsonl(Path(prompt_jsonl))
        if self.holdout_frac > 0.0 and self.jsonl_prompts:
            self._split_holdout()

    def _split_holdout(self) -> None:
        """Deterministically hold out a fixed slice of the JSONL prompts (RL-7).

        The split keys on a stable sha256 of the prompt text (not the row index or
        the RNG), so the same prompts land in the holdout slice regardless of file
        row order or seed, and `sample()` can never draw them during training.
        The train split always keeps at least one prompt: a 1-row JSONL stays
        entirely in train, and if the hash split would empty the train split, the
        first holdout row (file order) moves back deterministically.
        """
        if len(self.jsonl_prompts) <= 1:
            self.holdout_prompts = []
            return
        threshold = int(round(self.holdout_frac * 10_000))
        train: list[GRPOPrompt] = []
        holdout: list[GRPOPrompt] = []
        for pr in self.jsonl_prompts:
            digest = hashlib.sha256(pr.prompt.encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % 10_000
            (holdout if bucket < threshold else train).append(pr)
        if not train and holdout:
            # Never let the holdout slice empty the training pool.
            train.append(holdout.pop(0))
        self.jsonl_prompts = train
        self.holdout_prompts = holdout
        if self.holdout_prompts:
            print(
                f"[grpo] holdout split: {len(self.holdout_prompts)} held-out / "
                f"{len(self.jsonl_prompts)} train JSONL prompts "
                f"(holdout_frac={self.holdout_frac})",
                flush=True,
            )

    @staticmethod
    def deterministic_subsample(
        prompts: list[GRPOPrompt], k: int, seed: int
    ) -> list[GRPOPrompt]:
        """Deterministic seeded subsample of `prompts` (size <= k), stable across
        resume: same seed + same pool -> same slice, independent of row order
        effects from RNG state. Used for the holdout / train-slice eval sets."""
        if k <= 0 or not prompts:
            return []
        if len(prompts) <= k:
            return list(prompts)
        return random.Random(seed).sample(list(prompts), k)

    def _load_prompt_jsonl(self, path: Path) -> None:
        n_kept = 0
        n_dropped_no_question = 0
        n_dropped_contaminated = 0
        n_dropped_no_target = 0
        n_dropped_no_task = 0
        n_dropped_task = 0
        n_dropped_target = 0
        n_dropped_source = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                messages = rec.get("messages")
                raw_task = rec.get("eval_task", rec.get("task"))
                eval_task = str(raw_task).strip() if raw_task is not None else ""
                eval_task = _EVAL_TASK_ALIASES.get(eval_task, eval_task)
                target_from_prose = False
                prompt_messages: list[dict[str, str]] = []
                prompt_text = ""
                if isinstance(messages, list) and messages:
                    # P1-12 / v3.1: accept ChatML `messages`-format rows and preserve
                    # the full system/multi-turn context in both prompt_text and the
                    # structured `messages` field used for generation.
                    norm = self._normalize_messages_row(
                        rec,
                        messages,
                        allow_missing_target=eval_task in (
                            "if_bullets", "if_json", "if_concise", "if_antirepeat"
                        ),
                    )
                    if norm is None:
                        n_dropped_no_target += 1
                        continue
                    q, raw_target, prompt_text, target_from_prose = norm
                    turns = [
                        (str(m.get("role", "")).strip().lower(), str(m.get("content", "")))
                        for m in messages
                        if isinstance(m, dict)
                    ]
                    target_assistant_idx = None
                    if target_from_prose:
                        for idx in range(len(turns) - 1, -1, -1):
                            role, content = turns[idx]
                            if role == "assistant" and content.strip():
                                target_assistant_idx = idx
                                break
                    for idx, (role, content) in enumerate(turns):
                        if idx == target_assistant_idx:
                            continue
                        if not role or not content.strip():
                            continue
                        if role == "assistant":
                            content = chat_mod.strip_think_for_history(content)
                            if not content.strip():
                                continue
                        prompt_messages.append({"role": role, "content": content})
                else:
                    q = str(rec.get("question", rec.get("prompt", ""))).strip()
                    raw_target = _first_present_str(rec, ("target", "answer"))
                    prompt_text = (
                        str(rec["formatted_prompt"]) if rec.get("formatted_prompt") else ""
                    )
                if not q:
                    n_dropped_no_question += 1
                    continue
                if self.contamination_filter is not None and self.contamination_filter.is_contaminated(q):
                    n_dropped_contaminated += 1
                    continue
                # Strict eval_task contract: a row without an EXPLICIT supported
                # eval_task is dropped, never silently defaulted to "gsm8k".
                if not eval_task:
                    n_dropped_no_task += 1
                    continue
                if eval_task not in SUPPORTED_VERIFIABLE_EVAL_TASKS:
                    # Unsupported task (e.g. "mc"): drop instead of accepting and
                    # scoring format-only noise.
                    n_dropped_task += 1
                    continue
                raw_source = rec.get("source")
                source = (
                    str(raw_source).strip()
                    if raw_source is not None and str(raw_source).strip()
                    else eval_task
                )
                if (
                    source in self._excluded_gt_sources
                    and rec.get("gold_verified") is not True
                ):
                    n_dropped_source += 1
                    continue
                opts_raw = rec.get("options") if isinstance(rec.get("options"), dict) else {}
                opts: dict[str, Any] = {}
                for k, v in opts_raw.items():
                    if isinstance(v, (dict, list)):
                        opts[str(k)] = copy.deepcopy(v)
                    else:
                        opts[str(k)] = str(v)
                is_if_task = eval_task in (
                    "if_bullets", "if_json", "if_concise", "if_antirepeat"
                )
                if target_from_prose:
                    if is_if_task:
                        try:
                            extracted = extract_answer(eval_task, raw_target, opts)
                        except Exception:
                            extracted = None
                        raw_target = str(extracted).strip() if extracted is not None else ""
                    else:
                        # P1 (round 2): reduce a prose assistant-turn target to the clean
                        # task-specific answer BEFORE storage, so raw
                        # `<think>...</think>\n\\boxed{...}` prose never becomes
                        # GRPOPrompt.target. Guard the raw candidate FIRST: a
                        # `#### 1e999999` tail would otherwise be split into the
                        # harmless-looking target '999999' by extract_numeric_answer.
                        raw_cand = raw_answer_candidate(eval_task, raw_target)
                        if has_dangerous_numerics(raw_cand) or tail_has_huge_plain_number(
                            raw_target
                        ):
                            n_dropped_target += 1
                            continue
                        try:
                            extracted = extract_answer(eval_task, raw_target, opts)
                        except Exception:
                            extracted = None
                        if extracted is None or not str(extracted).strip():
                            n_dropped_target += 1
                            continue
                        raw_target = str(extracted).strip()
                if eval_task in ("gsm8k", "svamp"):
                    # P1 reward-DoS: reject degenerate numeric targets (e.g. '1e999999')
                    # cleanly instead of crashing in normalize_number at load time.
                    if not is_safe_numeric_input(raw_target):
                        n_dropped_target += 1
                        continue
                    norm_target = safe_normalize_number(raw_target)
                    if norm_target is None:
                        # P1-17f: never rewrite an explicit target with the last-number
                        # heuristic ("1/2" -> "2", "3 + 4" -> "4"); drop it instead.
                        # Prose-derived targets were already reduced via extract_answer.
                        n_dropped_target += 1
                        continue
                    target = norm_target
                elif is_if_task:
                    target = str(raw_target).strip() if raw_target is not None else ""
                else:
                    if not raw_target or has_dangerous_numerics(raw_target):
                        # Empty or sympy-DoS target (e.g. '10**50000' for math500).
                        n_dropped_target += 1
                        continue
                    target = raw_target
                # Single-suffix stage3b -> GRPO loader fix: honor an explicit
                # formatted_prompt; otherwise strip any already-attached task
                # wrapper before calling format_task_prompt exactly once.
                if rec.get("formatted_prompt"):
                    prompt_text = str(rec["formatted_prompt"])
                else:
                    if not prompt_text:
                        prompt_text = q
                    prompt_clean = strip_task_prompt_wrapper(prompt_text)
                    try:
                        prompt_text = format_task_prompt(eval_task, prompt_clean)
                    except ValueError:
                        prompt_text = prompt_clean
                if not prompt_text:
                    try:
                        prompt_text = format_task_prompt(eval_task, q)
                    except ValueError:
                        prompt_text = q
                default_tier = 2 if eval_task == "svamp" else 3
                if prompt_messages and not rec.get("formatted_prompt"):
                    prompt_messages = _apply_task_wrapper_to_messages(
                        prompt_messages, eval_task
                    )
                self.jsonl_prompts.append(
                    GRPOPrompt(
                        family=source,
                        eval_task=eval_task,
                        prompt=prompt_text,
                        target=target,
                        options=opts,
                        difficulty=str(rec.get("difficulty", "medium")),
                        tier=int(rec.get("tier", default_tier)),
                        messages=prompt_messages,
                        kind="jsonl",
                        source=source,
                        messages_preformatted=bool(
                            prompt_messages and rec.get("formatted_prompt")
                        ),
                    )
                )
                n_kept += 1
        print(
            f"[grpo] prompt-jsonl {path}: kept {n_kept} row(s); dropped by reason: "
            f"no_eval_task={n_dropped_no_task} unsupported_task={n_dropped_task} "
            f"degenerate_target={n_dropped_target} no_verifiable_target={n_dropped_no_target} "
            f"no_question={n_dropped_no_question} contaminated={n_dropped_contaminated} "
            f"excluded_source={n_dropped_source}",
            flush=True,
        )

    @staticmethod
    def _normalize_messages_row(
        rec: dict[str, Any],
        messages: list[Any],
        *,
        allow_missing_target: bool = False,
    ) -> Optional[tuple[str, str, str, bool]]:
        """Normalize a ChatML `messages` row to `(question, raw_target, prompt_text, from_prose)`.

        Preserves the FULL system + multi-turn message context: every non-target
        turn is retained in `prompt_text` (and the loader also stores structured
        `messages` on GRPOPrompt for exact ChatML encoding).
        """
        turns = [
            (str(m.get("role", "")).strip().lower(), str(m.get("content", "")))
            for m in messages
            if isinstance(m, dict)
        ]
        user_turns = [c for r, c in turns if r == "user" and c.strip()]
        if not user_turns:
            return None
        q = user_turns[-1].strip()
        raw_target = _first_present_str(rec, ("target", "answer", "gold"))
        from_prose = False
        target_idx: Optional[int] = None
        if not raw_target:
            # Only treat the final assistant turn as the target; a multi-turn
            # conversation ending on a user turn keeps earlier assistant turns as
            # history context (no prose target derived from stale history).
            for idx in range(len(turns) - 1, -1, -1):
                role, content = turns[idx]
                if not content.strip():
                    continue
                if role == "assistant":
                    raw_target = content.strip()
                    from_prose = True
                    target_idx = idx
                break
        _rec_task = str(rec.get("eval_task", rec.get("task", "")) or "").strip()
        _allow_missing = allow_missing_target or _rec_task in (
            "if_bullets",
            "if_json",
            "if_concise",
            "if_antirepeat",
        )
        if not raw_target and not _allow_missing:
            return None
        prompt_text = str(rec["formatted_prompt"]) if rec.get("formatted_prompt") else ""
        if not prompt_text:
            kept: list[tuple[str, str]] = []
            for idx, (role, content) in enumerate(turns):
                if idx == target_idx:
                    continue
                if not role or not content.strip():
                    continue
                if role == "assistant":
                    content = chat_mod.strip_think_for_history(content)
                    if not content.strip():
                        continue
                kept.append((role, content.strip()))
            last_user_pos = None
            for idx in range(len(kept) - 1, -1, -1):
                if kept[idx][0] == "user":
                    last_user_pos = idx
                    break
            if len(kept) == 1:
                prompt_text = kept[0][1]
            elif kept:
                anchor = last_user_pos if last_user_pos is not None else len(kept) - 1
                prior = [
                    f"{role}: {content}"
                    for j, (role, content) in enumerate(kept)
                    if j != anchor
                ]
                latest_clean = strip_task_prompt_wrapper(kept[anchor][1])
                prompt_text = (
                    latest_clean + "\n\nConversation context:\n" + "\n".join(prior)
                    if prior
                    else latest_clean
                )
        return q, str(raw_target), prompt_text, from_prose

    def sample(
        self,
        n: int,
        step_frac: Optional[float] = None,
        tier_weight_mod: Optional[Callable[[tuple[float, float, float]], tuple[float, float, float]]] = None,
        prompt_weight_fn: Optional[Callable[..., float]] = None,
        key_weight_fn: Optional[Callable[..., float]] = None,
        avoid_keys: Optional[set[Any]] = None,
    ) -> list[GRPOPrompt]:
        out: list[GRPOPrompt] = []
        weight_fn = key_weight_fn or prompt_weight_fn
        tier_weights = (
            curriculum_tier_weights(step_frac)
            if (self.use_curriculum and step_frac is not None)
            else None
        )
        if tier_weight_mod is not None:
            base_weights = (
                tier_weights
                if tier_weights is not None
                else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            )
            tier_weights = tier_weight_mod(base_weights)

        def _call_weight(pr: Optional[GRPOPrompt] = None, **kw) -> float:
            if weight_fn is None:
                return 1.0
            attempts: list[Callable[[], float]] = []
            if pr is not None:
                attempts.append(lambda: weight_fn(pr))
            if kw:
                attempts.append(lambda: weight_fn(**kw))
                attempts.append(
                    lambda: weight_fn(
                        kw.get("kind", ""),
                        kw.get("family", ""),
                        kw.get("tier", 0),
                        kw.get("source", ""),
                    )
                )
                attempts.append(
                    lambda: weight_fn(kw.get("family", ""), kw.get("tier", 0))
                )
            for fn in attempts:
                try:
                    val = float(fn())
                    if math.isfinite(val) and val >= 0.0:
                        return val
                except (TypeError, ValueError):
                    continue
            return 1.0

        for _ in range(n):
            if self.jsonl_prompts and self.rng.random() < self.jsonl_prob:
                if weight_fn is not None:
                    cands: list[GRPOPrompt] = []
                    weights: list[float] = []
                    for pr in self.jsonl_prompts:
                        aw = float(self.family_weight_map.get(pr.family, 1.0))
                        if tier_weights is not None:
                            ti = min(3, max(1, int(pr.tier))) - 1
                            aw *= float(tier_weights[ti])
                        aw *= _call_weight(
                            pr,
                            kind="jsonl",
                            family=pr.family,
                            tier=int(pr.tier),
                            source=pr.source or pr.family,
                            eval_task=pr.eval_task,
                        )
                        if aw > 0.0:
                            cands.append(pr)
                            weights.append(aw)
                    if cands and sum(weights) > 0.0:
                        out.append(self.rng.choices(cands, weights=weights, k=1)[0])
                        continue
                    # Weighted selection exhausted all probability: fall back uniform.
                    if self.jsonl_prompts:
                        out.append(self.rng.choice(self.jsonl_prompts))
                        continue
                elif tier_weights is not None:
                    picked_tier = self.rng.choices([1, 2, 3], weights=tier_weights, k=1)[0]
                    tier_cands = [p for p in self.jsonl_prompts if int(p.tier) == int(picked_tier)]
                    if not tier_cands:
                        populated = sorted({int(p.tier) for p in self.jsonl_prompts})
                        if populated:
                            nearest = min(
                                populated, key=lambda t: (abs(t - int(picked_tier)), t)
                            )
                            tier_cands = [
                                p for p in self.jsonl_prompts if int(p.tier) == int(nearest)
                            ]
                    if tier_cands:
                        fw = [float(self.family_weight_map.get(p.family, 1.0)) for p in tier_cands]
                        if sum(fw) <= 0.0:
                            out.append(self.rng.choice(tier_cands))
                        else:
                            out.append(self.rng.choices(tier_cands, weights=fw, k=1)[0])
                        continue
                else:
                    fw = [float(self.family_weight_map.get(p.family, 1.0)) for p in self.jsonl_prompts]
                    if sum(fw) <= 0.0:
                        out.append(self.rng.choice(self.jsonl_prompts))
                    else:
                        out.append(self.rng.choices(self.jsonl_prompts, weights=fw, k=1)[0])
                    continue

            if tier_weights is not None:
                tier = self.rng.choices([1, 2, 3], weights=tier_weights, k=1)[0]
                allowed = [f for f in self.families if f in TIER_FAMILIES[tier]]
                if not allowed:
                    allowed = list(self.families)
                w = []
                for f in allowed:
                    fw = float(self.family_weight_map[f])
                    if weight_fn is not None:
                        fw *= _call_weight(
                            kind="synth",
                            family=f,
                            tier=int(tier),
                            source=f,
                            eval_task=FAMILY_TO_EVAL_TASK.get(f, f),
                        )
                    w.append(fw)
                if sum(w) <= 0.0:
                    w = [1.0 for _ in allowed]
                fam = self.rng.choices(allowed, weights=w, k=1)[0]
                ex: VerifiableExample = generate_verifiable_example(
                    self.rng,
                    family=fam,
                    tier=tier,
                    contamination_filter=self.contamination_filter,
                )
            elif weight_fn is not None:
                tier = self.rng.choice([1, 2, 3])
                allowed = [f for f in self.families if f in TIER_FAMILIES[tier]] or list(self.families)
                w = [
                    float(self.family_weight_map[f])
                    * _call_weight(
                        kind="synth",
                        family=f,
                        tier=int(tier),
                        source=f,
                        eval_task=FAMILY_TO_EVAL_TASK.get(f, f),
                    )
                    for f in allowed
                ]
                if sum(w) <= 0.0:
                    w = [1.0 for _ in allowed]
                fam = self.rng.choices(allowed, weights=w, k=1)[0]
                ex = generate_verifiable_example(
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
                    kind="synth",
                    source=ex.family,
                )
            )
        return out

# ---------------------------------------------------------------------------
# EMA band-pass difficulty curriculum (RL-6)
# ---------------------------------------------------------------------------


class EMACurriculum:
    """Hierarchical per-key difficulty bandit (v3.1) + legacy EMA tier curriculum.

    Legacy API (`update`, `modulate_tier_weights`, `stats`, `counts`) is preserved
    for compatibility, while the v3.1 sampling path uses a hierarchical Beta
    bandit keyed by `(kind, family, tier[, source])`:
      - raw correctness counts aggregated ONE observation per prompt slot across
        DAPO resample attempts;
      - Beta posterior p_hat = a/(a+b) with prior Beta(1,1);
      - band-pass utility around target_pass with exploration floor;
      - chance-floor utility for chance-guessable BBH families (bool/nav 0.5,
        track3 1/3) until p_hat exceeds chance + 2 binomial SE;
      - rejection-cost factor (acceptance probability of the correctness-spread
        DAPO filter) so near-zero-pass keys are not resampled into the ground.
    """

    BAND_SIGMA = 0.25
    BANDIT_SIGMA = 0.18
    CHANCE_FLOOR = 0.05
    EXPLORATION_FLOOR = 0.05
    CHANCE_WEIGHT_FLOOR = 0.05
    BAND_FLOOR = 0.02
    _CHANCE_GUESS = {
        "bool_logic": 0.5,
        "navigation": 0.5,
        "object_tracking": 1.0 / 3.0,
        "bbh_bool": 0.5,
        "bbh_nav": 0.5,
        "bbh_track3": 1.0 / 3.0,
    }

    def __init__(
        self,
        alpha: float = 0.1,
        target_pass: float = 0.5,
        *,
        beta_prior: float = 1.0,
        band_sigma: float = 0.18,
        chance_floor: float = 0.05,
        exploration_floor: float = 0.05,
    ) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"ema_curriculum_alpha must be in (0, 1], got {alpha}")
        if not (0.0 <= float(target_pass) <= 1.0):
            raise ValueError(f"ema_target_pass must be in [0, 1], got {target_pass}")
        self.alpha = float(alpha)
        self.target_pass = float(target_pass)
        self.beta_prior = float(beta_prior)
        self.band_sigma = float(band_sigma)
        self.chance_floor = float(chance_floor)
        self.exploration_floor = float(exploration_floor)
        self.stats: dict[tuple[str, int], float] = {}
        self.counts: dict[tuple[str, int], int] = {}
        # Hierarchical bandit: key = (kind, family, tier, source)
        self.beta: dict[tuple[str, str, int, str], tuple[float, float]] = {}
        self.key_counts: dict[tuple[str, str, int, str], int] = {}
        self.key_guess: dict[tuple[str, str, int, str], float] = {}

    # ---- legacy EMA API ----
    def update(self, family: str, tier: int, observation: float) -> None:
        """One EMA observation in [0, 1] for a (family, tier) key."""
        key = (str(family), int(tier))
        obs = min(1.0, max(0.0, float(observation)))
        prev = self.stats.get(key)
        self.stats[key] = obs if prev is None else (1.0 - self.alpha) * prev + self.alpha * obs
        self.counts[key] = self.counts.get(key, 0) + 1

    def update_group(
        self,
        family: str,
        tier: int,
        group_pass_rate: float,
        *,
        kind: str = "synth",
        source: str = "",
        n_correct: Optional[float] = None,
        n_total: Optional[float] = None,
        eval_task: str = "",
    ) -> None:
        """Gate P2-5: update from ONE prompt group's aggregate pass rate."""
        self.update(family, tier, group_pass_rate)
        if source or kind != "synth" or n_total is not None:
            total = float(n_total) if n_total is not None else 1.0
            correct = (
                float(n_correct)
                if n_correct is not None
                else float(group_pass_rate) * total
            )
            self.update_key(kind, family, int(tier), source, correct, total, eval_task=eval_task)

    def update_many_groups(self, records: list[Any]) -> None:
        for rec in records:
            if isinstance(rec, dict):
                # One slot record from collect_dynamic_rollout_groups.
                n_total = float(rec.get("n_total", 1) or 1)
                n_correct = float(rec.get("n_correct", 0.0))
                rate = float(rec.get("pass_rate", n_correct / max(1.0, n_total)))
                self.update(
                    str(rec.get("family", "")), int(rec.get("tier", 2) or 2), rate
                )
                self.update_key(
                    str(rec.get("kind", "synth")),
                    str(rec.get("family", "")),
                    int(rec.get("tier", 2) or 2),
                    str(rec.get("source", "")),
                    n_correct,
                    n_total,
                    eval_task=str(rec.get("eval_task", "")),
                )
            elif len(rec) >= 6:
                # (kind, family, tier, source, n_correct, n_total[, eval_task])
                kind, family, tier, source, n_correct, n_total = rec[:6]
                eval_task = str(rec[6]) if len(rec) > 6 else ""
                total = float(n_total)
                correct = float(n_correct)
                self.update(str(family), int(tier), correct / max(1.0, total))
                self.update_key(kind, family, int(tier), source, correct, total, eval_task=eval_task)
            elif len(rec) == 5:
                kind, family, tier, source, pass_rate = rec
                self.update(str(family), int(tier), float(pass_rate))
                self.update_key(kind, family, int(tier), source, float(pass_rate), 1.0)
            else:
                family, tier, pass_rate = rec[:3]
                self.update_group(str(family), int(tier), float(pass_rate))

    # ---- hierarchical bandit API ----
    @staticmethod
    def canonical_key(
        kind: str, family: str, tier: int, source: str = ""
    ) -> tuple[str, str, int, str]:
        return (str(kind), str(family), int(tier), str(source))

    @classmethod
    def chance_guess_for(cls, family: str, eval_task: str = "") -> float:
        fam = str(family or "").strip().lower()
        task = str(eval_task or "").strip().lower()
        if fam in cls._CHANCE_GUESS:
            return float(cls._CHANCE_GUESS[fam])
        if task in cls._CHANCE_GUESS:
            return float(cls._CHANCE_GUESS[task])
        if "bool" in fam or "bool" in task or "nav" in fam or "nav" in task:
            return 0.5
        if "track3" in fam or "track3" in task or "object_tracking" in fam:
            return 1.0 / 3.0
        return 0.0

    def update_key(
        self,
        kind: str,
        family: str,
        tier: int,
        source: str,
        n_correct: float,
        n_total: float,
        *,
        eval_task: str = "",
    ) -> None:
        if not math.isfinite(float(n_total)) or float(n_total) <= 0.0:
            return
        total = max(0.0, float(n_total))
        correct = min(total, max(0.0, float(n_correct)))
        key = self.canonical_key(kind, family, tier, source)
        a, b = self.beta.get(key, (self.beta_prior, self.beta_prior))
        self.beta[key] = (a + correct, b + (total - correct))
        self.key_counts[key] = self.key_counts.get(key, 0) + int(round(total))
        guess = self.chance_guess_for(family, eval_task)
        if guess > 0.0:
            self.key_guess[key] = max(self.key_guess.get(key, 0.0), guess)
        else:
            self.key_guess.setdefault(key, 0.0)

    def update_many_slots(self, records: list[dict[str, Any] | tuple]) -> None:
        """One aggregated observation per prompt slot across resample attempts."""
        for rec in records:
            if isinstance(rec, dict):
                self.update_key(
                    str(rec.get("kind", "synth")),
                    str(rec.get("family", "")),
                    int(rec.get("tier", 2) or 2),
                    str(rec.get("source", "")),
                    float(rec.get("n_correct", 0)),
                    float(rec.get("n_total", 0)),
                    eval_task=str(rec.get("eval_task", "")),
                )
                if rec.get("family") is not None:
                    n_total = float(rec.get("n_total", 0) or 0)
                    rate = float(rec.get("pass_rate", 0.0))
                    self.update(str(rec["family"]), int(rec.get("tier", 2) or 2), rate)
            elif len(rec) >= 6:
                self.update_key(rec[0], rec[1], int(rec[2]), rec[3], rec[4], rec[5])

    def key_pass_rate(self, kind: str, family: str, tier: int, source: str = "") -> float:
        key = self.canonical_key(kind, family, tier, source)
        if key not in self.beta:
            return float("nan")
        a, b = self.beta[key]
        return a / max(1e-9, a + b)

    def key_weight(
        self,
        kind: str,
        family: str,
        tier: int,
        source: str = "",
        *,
        eval_task: str = "",
        base_weight: float = 1.0,
        G: int = 8,
    ) -> float:
        """Bandit sampling multiplier for one hierarchical key."""
        base = max(0.0, float(base_weight))
        key = self.canonical_key(kind, family, tier, source)
        if key not in self.beta or base <= 0.0:
            return base
        a, b = self.beta[key]
        p = a / max(1e-9, a + b)
        n = max(1, int(self.key_counts.get(key, max(1.0, a + b))))
        band = max(
            self.BAND_FLOOR,
            math.exp(-0.5 * ((p - self.target_pass) / max(1e-6, self.band_sigma)) ** 2),
        )
        guess = self.key_guess.get(key, self.chance_guess_for(family, eval_task))
        if guess > 0.0:
            se = math.sqrt(max(guess * (1.0 - guess), 1e-9) / float(n))
            if p <= guess + 2.0 * se:
                # Not significantly above chance yet: chance-floor exploration penalty.
                util = self.chance_floor
            else:
                p_excess = max(0.0, (p - guess) / max(1e-9, 1.0 - guess))
                util = max(
                    self.chance_floor,
                    math.exp(
                        -0.5 * ((p_excess - self.target_pass) / max(1e-6, self.band_sigma)) ** 2
                    ),
                )
        else:
            util = 1.0
        # DAPO correctness-spread acceptance probability A(p): rejection-cost factor
        # (hard keys with near-zero acceptance are downweighted, not farmed).
        g = max(2, int(G))
        accept = 1.0 - (p ** g) - ((1.0 - p) ** g)
        cost_factor = max(0.02, float(accept))
        w = base * band * util * cost_factor
        floor = self.exploration_floor * base
        return max(w, floor)

    # Common aliases for direct bandit users/tests.
    sample_weight = key_weight
    bandit_weight = key_weight
    weight_for = key_weight

    def prompt_weight(self, prompt: Any, *, G: int = 8) -> float:
        """Weight callback for VerifiablePromptPool (routes synth + JSONL alike)."""
        kind = str(getattr(prompt, "kind", "synth") or "synth")
        family = str(getattr(prompt, "family", "") or "")
        tier = int(getattr(prompt, "tier", 2) or 2)
        source = str(
            getattr(prompt, "source", "") or (family if kind == "jsonl" else "")
        )
        eval_task = str(getattr(prompt, "eval_task", "") or "")
        return self.key_weight(
            kind, family, tier, source, eval_task=eval_task, base_weight=1.0, G=G
        )

    def bandit_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, (a, b) in self.beta.items():
            label = json.dumps(list(key))
            p = a / max(1e-9, a + b)
            out[label] = {
                "alpha": round(a, 4),
                "beta": round(b, 4),
                "p_hat": round(p, 4),
                "n": int(self.key_counts.get(key, 0)),
                "weight": round(
                    self.key_weight(
                        key[0], key[1], key[2], key[3],
                        G=8,
                    ),
                    5,
                ),
            }
        return out

    def prune_inactive_families(self, active_families: set[str]) -> int:
        """Drop EMA state for families no longer active."""
        active = {str(f) for f in active_families}
        stale = [k for k in self.stats if k[0] not in active]
        for k in stale:
            del self.stats[k]
            self.counts.pop(k, None)
        stale_beta = [k for k in self.beta if k[1] not in active]
        for k in stale_beta:
            del self.beta[k]
            self.key_counts.pop(k, None)
            self.key_guess.pop(k, None)
        return len(stale) + len(stale_beta)

    def tier_pass_rates(self) -> dict[int, float]:
        """Count-weighted mean EMA pass rate per tier (only tiers with stats)."""
        num: dict[int, float] = {}
        den: dict[int, int] = {}
        for key, value in self.stats.items():
            tier = key[1]
            w = self.counts.get(key, 1)
            num[tier] = num.get(tier, 0.0) + value * w
            den[tier] = den.get(tier, 0) + w
        return {t: num[t] / max(1, den[t]) for t in num}

    def modulate_tier_weights(
        self, base: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Legacy band-pass reweighting of base tier weights (kept for compatibility)."""
        rates = self.tier_pass_rates()
        if not rates:
            return base
        out: list[float] = []
        for idx, w in enumerate(base, start=1):
            p = rates.get(idx)
            if p is None:
                out.append(float(w))
                continue
            z = (p - self.target_pass) / self.BAND_SIGMA
            out.append(float(w) * math.exp(-0.5 * z * z))
        if sum(out) <= 0.0:
            return base
        return (out[0], out[1], out[2])

    def state_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target_pass": self.target_pass,
            "stats": {json.dumps([k[0], k[1]]): v for k, v in self.stats.items()},
            "counts": {json.dumps([k[0], k[1]]): c for k, c in self.counts.items()},
            "beta": {json.dumps(list(k)): list(v) for k, v in self.beta.items()},
            "key_counts": {
                json.dumps(list(k)): int(v) for k, v in self.key_counts.items()
            },
            "key_guess": {
                json.dumps(list(k)): float(v) for k, v in self.key_guess.items()
            },
        }

    def load_state_dict(self, sd: dict[str, Any], *, restore_hparams: bool = False) -> None:
        """Restore EMA/bandit state from a checkpoint."""
        if restore_hparams:
            self.alpha = float(sd.get("alpha", self.alpha))
            self.target_pass = float(sd.get("target_pass", self.target_pass))
        self.stats = {
            (str(json.loads(k)[0]), int(json.loads(k)[1])): float(v)
            for k, v in (sd.get("stats") or {}).items()
        }
        self.counts = {
            (str(json.loads(k)[0]), int(json.loads(k)[1])): int(v)
            for k, v in (sd.get("counts") or {}).items()
        }
        self.beta = {}
        for k, v in (sd.get("beta") or {}).items():
            parts = json.loads(k)
            if len(parts) >= 4:
                self.beta[(str(parts[0]), str(parts[1]), int(parts[2]), str(parts[3]))] = (
                    float(v[0]),
                    float(v[1]),
                )
        self.key_counts = {}
        for k, v in (sd.get("key_counts") or {}).items():
            parts = json.loads(k)
            if len(parts) >= 4:
                self.key_counts[(str(parts[0]), str(parts[1]), int(parts[2]), str(parts[3]))] = int(v)
        self.key_guess = {}
        for k, v in (sd.get("key_guess") or {}).items():
            parts = json.loads(k)
            if len(parts) >= 4:
                self.key_guess[(str(parts[0]), str(parts[1]), int(parts[2]), str(parts[3]))] = float(v)


# Alias for callers/tests that refer to the hierarchical bandit directly.
DifficultyBandit = EMACurriculum

# ---------------------------------------------------------------------------
# Sampling helpers & fast batched LoopedKVCache rollout generation
# ---------------------------------------------------------------------------


def validate_loop_cost_coef(
    loop_cost_coef: float,
    max_r: int,
    *,
    format_bonus: float = 0.15,
    max_length_penalty: float = 0.05,
    max_partial_credit: float = 0.0,
) -> None:
    """Reject loop-cost shaping that can rank a correct rollout below a wrong one.

    Conservative v3.1 bound includes the full partial-credit cap: a wrong rollout
    can collect `format_bonus + max_partial_credit` while a correct one can lose
    up to `max_length_penalty` plus the loop cost, so require
    `coef * max_r < 1.0 - format_bonus - max_length_penalty - max_partial_credit`.
    """
    coef = float(loop_cost_coef)
    if coef <= 0.0:
        return
    threshold = (
        1.0
        - float(format_bonus)
        - float(max_length_penalty)
        - max(0.0, float(max_partial_credit))
    )
    if threshold <= 0.0 or coef * float(max_r) >= threshold:
        raise ValueError(
            f"--loop-cost-coef {coef} inverts correctness ordering at max_r={max_r}: "
            f"coef*max_r={coef * max_r:.4f} >= 1 - format_bonus - max_length_penalty "
            f"- max_partial_credit = {threshold:.4f}. Lower --loop-cost-coef below "
            f"{max(0.0, threshold) / max(1, max_r):.4f} or raise the reward margin."
        )


def _parse_family_weights(spec: Optional[str]) -> Optional[dict[str, float]]:
    """Parse `--family-weights` as `name:w,name2:w2` or a JSON object string."""
    text = str(spec or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise ValueError(f"--family-weights JSON is invalid: {err}") from err
        if not isinstance(data, dict):
            raise ValueError("--family-weights JSON must be an object of name->weight")
        out = {str(k): float(v) for k, v in data.items()}
    else:
        out = {}
        for part in text.split(","):
            if not part.strip():
                continue
            if ":" not in part:
                raise ValueError(
                    f"--family-weights entry {part!r} must be name:weight"
                )
            k, v = part.split(":", 1)
            out[k.strip()] = float(v.strip())
    for k, v in out.items():
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"--family-weights {k!r} must be finite and >= 0, got {v}")
    return out


def _parse_eval_loops(
    spec: Any,
    *,
    default_loop: Optional[int],
    mixed_r_values: Optional[list[int]] = None,
) -> list[int]:
    """Parse `--eval-loops` int or comma list; '0'/'' uses mixed-r max or loop_max."""
    if isinstance(spec, (list, tuple)):
        vals = [int(x) for x in spec]
    else:
        text = str(spec if spec is not None else "0").strip()
        if text == "" or text == "0":
            if mixed_r_values:
                return [int(max(mixed_r_values))]
            return [int(default_loop)] if default_loop is not None else []
        vals = []
        for part in text.split(","):
            if part.strip():
                vals.append(int(part.strip()))
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"--eval-loops must contain positive integers, got {spec!r}")
    # preserve order, dedupe
    seen: list[int] = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    return seen


def _clamp_logprob_chunk_size(value: Any) -> int:
    cs = max(1, int(value))
    return min(cs, 512)


def _resolve_use_fused_logprob(
    mode: str,
    sample: Optional[torch.Tensor] = None,
    *,
    use_fused_ops: bool = True,
) -> bool:
    """Resolve `--use-fused-logprob` (auto|on|off) to a bool for one logprob call.

    - `off`: always the legacy per-chunk `_project_logits_from_emb` path.
    - `on`: always `losses.fused_linear_logprob`, including its exact CPU chunked
      fallback (backend='auto' inside the op picks Triton only on CUDA), so the
      fused path can be exercised directly on CPU.
    - `auto` (default): fused only when the tensors live on CUDA, Triton is
      available (not disabled via NO_FUSED_OPS=1), and `use_fused_ops` is enabled;
      chunked fallback otherwise.
    """
    m = str(mode).lower()
    if m not in ("auto", "on", "off"):
        raise ValueError(f"unknown use_fused_logprob mode {mode!r}; expected auto|on|off")
    if m == "off":
        return False
    if m == "on":
        return True
    if not use_fused_ops:
        return False
    return bool(sample is not None and sample.is_cuda and has_triton_ce())


def _project_logits_supports_normed_h(raw_model: nn.Module) -> bool:
    """True when `raw_model._project_logits_from_emb` accepts a `normed_h` kwarg."""
    fn = getattr(raw_model, "_project_logits_from_emb", None)
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if "normed_h" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _project_logits_compat(
    raw_model: nn.Module,
    h_emb: torch.Tensor,
    q_emb: Optional[torch.Tensor] = None,
    *,
    normed_h: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Call `raw_model._project_logits_from_emb` without passing `normed_h=None` (P0-03).

    Models and test mocks that do not declare a `normed_h` parameter never raise
    `TypeError` when `normed_h is None` (or when `head_shortlist` is inactive).
    """
    if normed_h is not None and (
        getattr(raw_model, "head_shortlist", None) is not None
        or _project_logits_supports_normed_h(raw_model)
    ):
        return raw_model._project_logits_from_emb(h_emb, q_emb, normed_h=normed_h)
    return raw_model._project_logits_from_emb(h_emb, q_emb)


def _load_model_state_dict_v5_compat(
    model: nn.Module, state_dict: dict[str, Any]
) -> None:
    """Strict state_dict load that strips `loop_mtp_proj.weight` when disabled (P2 / P0-01)."""
    sd = dict(state_dict)
    raw = unwrap_model(model)
    loop_mtp_w = float(getattr(getattr(raw, "cfg", None), "loop_mtp_weight", 0.0) or 0.0)
    if getattr(raw, "loop_mtp_proj", None) is None and loop_mtp_w == 0.0:
        sd.pop("loop_mtp_proj.weight", None)
        sd.pop("_orig_mod.loop_mtp_proj.weight", None)
    model.load_state_dict(sd, strict=True)


def _configure_grad_checkpointing(
    model: nn.Module,
    cfg: ModelConfig,
    ckpt_mode: str,
    *,
    ckpt_trigger_r: int = 4,
    ckpt_from_loop: int = 3,
) -> tuple[str, int, int]:
    """Configure grad checkpointing with Wave-4 `tail_loop` + B-6 LC-MoA guard (P0-05).

    Inspects `model.set_grad_checkpointing` and `VALID_CKPT_MODES` so it runs cleanly
    on `HEAD 69565ad` before Wave 4 merges AND activates `trigger_r`/`from_loop` once
    supported by `model.py`.
    """
    eff_mode = str(ckpt_mode).lower()
    eff_trigger_r = max(1, int(ckpt_trigger_r))
    eff_from_loop = max(0, int(ckpt_from_loop))
    raw = unwrap_model(model)
    uses_lc_moa = bool(getattr(cfg, "use_lc_moa", False)) or any(
        bool(getattr(m, "use_lc_moa", False)) for m in raw.modules()
    )
    if eff_mode == "tail_loop" and uses_lc_moa and eff_from_loop > 3:
        warnings.warn(
            f"B-6 LC-MoA guard: tail_loop from_loop={eff_from_loop} > 3 risks OOM on "
            "LC-MoA models; falling back to from_loop=2.",
            RuntimeWarning,
            stacklevel=2,
        )
        eff_from_loop = 2
    valid_modes = getattr(raw, "VALID_CKPT_MODES", None)
    if eff_mode == "tail_loop" and valid_modes is not None and "tail_loop" not in valid_modes:
        fallback_mode = "loop" if bool(getattr(cfg, "is_looped", False)) else "full"
        warnings.warn(
            f"grad_checkpoint_mode='tail_loop' is not supported by "
            f"{type(raw).__name__}.VALID_CKPT_MODES={valid_modes}; "
            f"falling back to {fallback_mode!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        eff_mode = fallback_mode
    gc_kw: dict[str, Any] = {}
    if eff_mode == "tail_loop":
        try:
            gc_params = inspect.signature(model.set_grad_checkpointing).parameters
        except (TypeError, ValueError):
            gc_params = {}
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in gc_params.values()
        )
        if "trigger_r" in gc_params or has_var_kw:
            gc_kw["trigger_r"] = eff_trigger_r
        if "from_loop" in gc_params or has_var_kw:
            gc_kw["from_loop"] = eff_from_loop
    model.set_grad_checkpointing(eff_mode, **gc_kw)
    return eff_mode, eff_trigger_r, eff_from_loop


def _resolve_engram_uni_lr_mult(
    engram_lr_mult: float,
    engram_uni_lr_mult: Optional[float],
) -> float:
    """Resolve effective LR multiplier for `engram_table.engram_uni.weight` (P0-14)."""
    if engram_uni_lr_mult is not None:
        val = float(engram_uni_lr_mult)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"--engram-uni-lr-mult must be finite and >= 0, got {engram_uni_lr_mult}"
            )
        return val
    e_mult = float(engram_lr_mult)
    if e_mult <= 0.0:
        return 0.0
    if e_mult < 1.0:
        return min(1.0, e_mult)
    return 1.0


def _apply_engram_table_freeze(
    model: nn.Module,
    engram_lr_mult: float,
    engram_uni_lr_mult: Optional[float],
) -> float:
    """Freeze Engram hash / unigram tables independently per effective LR multipliers."""
    eff_uni_mult = _resolve_engram_uni_lr_mult(engram_lr_mult, engram_uni_lr_mult)
    engram_mod = getattr(unwrap_model(model), "engram_table", None)
    if engram_mod is not None:
        freeze_hash = float(engram_lr_mult) == 0.0
        freeze_uni = eff_uni_mult == 0.0
        for p_name, p in engram_mod.named_parameters():
            is_uni = p_name == "engram_uni.weight" or p_name.endswith(".engram_uni.weight")
            if is_uni:
                if freeze_uni:
                    p.requires_grad_(False)
            else:
                if freeze_hash:
                    p.requires_grad_(False)
    return eff_uni_mult


def _clamp_max_think_tokens(args: argparse.Namespace, think_mode: str) -> None:
    """Clamp/raise max_think_tokens <= max_new_tokens across all think modes."""
    max_new = int(getattr(args, "max_new_tokens", 0))
    max_think = int(getattr(args, "max_think_tokens", 0))
    if max_new >= max_think:
        return
    if str(think_mode) == "required":
        raise ValueError(
            f"--think-mode required needs --max-new-tokens ({max_new}) >= "
            f"--max-think-tokens ({max_think}), otherwise rollouts are truncated before "
            "the think budget and the length penalty never fires."
        )
    warnings.warn(
        f"--max-new-tokens {max_new} < --max-think-tokens {max_think}; clamping "
        f"--max-think-tokens to {max_new} (think_mode={think_mode}) so the length "
        "penalty can still fire.",
        RuntimeWarning,
        stacklevel=2,
    )
    args.max_think_tokens = max_new


def _resolve_grpo_lr_steps(
    total_steps: int, warmup_frac: float, decay_frac: float
) -> tuple[int, int]:
    total = max(1, int(total_steps))
    wf = float(warmup_frac)
    df = float(decay_frac)
    if not (0.0 <= wf <= 1.0):
        raise ValueError(f"warmup_frac must be in [0, 1], got {warmup_frac}")
    if not (0.0 <= df <= 1.0):
        raise ValueError(f"decay_frac must be in [0, 1], got {decay_frac}")
    if wf + df > 1.0 + 1e-9:
        raise ValueError(
            f"warmup_frac + decay_frac must be <= 1.0, got {wf} + {df} = {wf + df}"
        )
    warmup_steps = max(1, int(round(total * wf))) if (wf > 0.0 and total > 1) else 0
    decay_steps = max(1, int(round(total * df))) if (df > 0.0 and total > 1) else 0
    warmup_steps = min(warmup_steps, max(0, total - 1))
    decay_steps = min(decay_steps, max(0, total - 1))
    return warmup_steps, decay_steps


def _init_ema_shadow_grpo(model: nn.Module) -> dict[str, torch.Tensor]:
    raw = unwrap_model(model)
    return {
        n: p.detach().to(dtype=torch.float32).clone()
        for n, p in raw.named_parameters()
        if p.requires_grad
    }


@torch.no_grad()
def _update_ema_shadow_grpo(
    shadow: dict[str, torch.Tensor], model: nn.Module, decay: float
) -> None:
    d = float(decay)
    raw = unwrap_model(model)
    for n, p in raw.named_parameters():
        s = shadow.get(n)
        if s is None or not p.requires_grad:
            continue
        s.mul_(d).add_(p.detach().to(device=s.device, dtype=torch.float32), alpha=1.0 - d)


def _save_ema_shadow_grpo(
    shadow: Optional[dict[str, torch.Tensor]]
) -> Optional[dict[str, torch.Tensor]]:
    if shadow is None:
        return None
    return {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in shadow.items()}


_FWD_PARAM_CACHE: "weakref.WeakKeyDictionary[nn.Module, tuple[int, frozenset[str]]]" = (
    weakref.WeakKeyDictionary()
)


def _forward_param_names(model: nn.Module) -> frozenset[str]:
    """Cached `inspect.signature(model.forward)` parameter names per model instance.

    `inspect.signature` costs tens of microseconds and was called once per rollout
    chunk / logprob micro-batch (30-100x per step). The cache is keyed on the model
    instance (weak, so nothing leaks) and validates the underlying function id so a
    monkeypatched `forward` is re-inspected instead of serving stale names.
    """
    func_id = id(model.forward.__func__) if hasattr(model.forward, "__func__") else id(model.forward)
    cached = _FWD_PARAM_CACHE.get(model)
    if cached is not None and cached[0] == func_id:
        return cached[1]
    try:
        names = frozenset(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        names = frozenset()
    _FWD_PARAM_CACHE[model] = (func_id, names)
    return names


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
    top_k_prefilter: int = 256,
    return_logprob: bool = False,
    avoid_host_sync: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Sample next token IDs `(B,)` from `(B, V)` logits with temperature + nucleus top-p.

    Returns `(sampled, tok_lp)`. When `return_logprob=True`, `tok_lp` is the exact
    per-token logprob of the sampled ID under the full (untruncated) softmax of the
    temperature-scaled logits (matching `compute_completion_logprobs(...,
    temperature=...)`), reusing the logsumexp already computed for nucleus sampling.

    A5/C3: `avoid_host_sync=True` removes the per-token host D2H sync in the
    decode hot loop. Rows whose top-k mass is below
    `top_p` take a device-side full-softmax fallback selected with `torch.where`
    (no full-vocab sort and no host branch); the default `avoid_host_sync=False`
    keeps the exact legacy full-sort fallback for direct callers/tests.
    """
    if temperature <= 0.0:
        sampled = torch.argmax(logits, dim=-1)
        if not return_logprob:
            return sampled, None
        logits_f = logits if logits.dtype == torch.float32 else logits.float()
        lse = torch.logsumexp(logits_f, dim=-1)
        tok_lp = logits_f.gather(-1, sampled.unsqueeze(-1)).squeeze(-1) - lse
        return sampled, tok_lp

    if logits.dtype == torch.float32 and float(temperature) == 1.0:
        scaled = logits
    else:
        scaled = logits.float() / float(temperature)
    if not (0.0 < float(top_p) < 1.0):
        # top_p >= 1.0 (or <= 0): no nucleus sort needed; single-pass LSE + probs.
        if return_logprob:
            lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
            probs = torch.exp(scaled - lse)
            sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            tok_lp = scaled.gather(-1, sampled.unsqueeze(-1)).squeeze(-1) - lse.squeeze(-1)
            return sampled, tok_lp
        probs = torch.softmax(scaled, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return sampled, None

    vocab_size = scaled.shape[-1]
    k = min(int(top_k_prefilter), vocab_size) if int(top_k_prefilter) > 0 else vocab_size
    if k < vocab_size:
        full_lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
        sorted_logits, sorted_idx = torch.topk(
            scaled, k=k, dim=-1, largest=True, sorted=True
        )
        sorted_probs = torch.exp(sorted_logits - full_lse)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        if avoid_host_sync:
            # Device-side fallback decision: no host-side all() sync and no full-vocab
            # sort. Covered rows sample from the truncated top-k nucleus; rows whose
            # top-k mass is below top_p sample from the full-softmax distribution
            # (selected on-device via torch.where).
            need_fallback = cum_probs[:, -1] < float(top_p)
            remove_mask = (cum_probs - sorted_probs) > float(top_p)
            masked_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            probs = torch.softmax(masked_logits, dim=-1)
            picked_sorted = torch.multinomial(probs, num_samples=1, generator=generator)
            sampled = sorted_idx.gather(-1, picked_sorted).squeeze(-1)
            full_probs = torch.exp(scaled - full_lse)
            fb_sample = torch.multinomial(
                full_probs, num_samples=1, generator=generator
            ).squeeze(-1)
            sampled = torch.where(need_fallback, fb_sample, sampled)
            if not return_logprob:
                return sampled, None
            tok_lp = (
                scaled.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                - full_lse.squeeze(-1)
            )
            return sampled, tok_lp
        # Exact full-vocab sort path for direct callers (default avoid_host_sync=False).
        # No host branch: the exact caller always sorts the full vocabulary.
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.exp(sorted_logits - full_lse)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
    else:
        full_lse = torch.logsumexp(scaled, dim=-1, keepdim=True) if return_logprob else None
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = (
            torch.exp(sorted_logits - full_lse)
            if full_lse is not None
            else torch.softmax(sorted_logits, dim=-1)
        )
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = (cum_probs - sorted_probs) > float(top_p)
    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
    probs = torch.softmax(sorted_logits, dim=-1)
    picked_sorted = torch.multinomial(probs, num_samples=1, generator=generator)
    sampled = sorted_idx.gather(-1, picked_sorted).squeeze(-1)
    if not return_logprob:
        return sampled, None
    assert full_lse is not None
    tok_lp = scaled.gather(-1, sampled.unsqueeze(-1)).squeeze(-1) - full_lse.squeeze(-1)
    return sampled, tok_lp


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
    return_logprobs: bool = False,
    allow_left_pad: bool = False,
    cudagraph_decode: bool = True,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
    compute_dtype: Optional[torch.dtype] = None,
    finish_check_every: int = 4,
    prefix_share_prefill: bool = False,
    decode_max_kv_bytes: Optional[int] = None,
    decode_max_entries: Optional[int] = None,
) -> list[list[int]] | tuple[list[list[int]], list[torch.Tensor]]:
    """Fast batched rollout generation using pre-allocated `LoopedKVCache` for equal-length prompts.

    All entries in `prompt_ids_list` must have identical length (e.g., `G` copies of the
    same prompt or length-bucketed prompts) unless the model's `forward` accepts
    `attention_mask`.
    When `allow_left_pad=True` AND the model's `forward` signature accepts
    `attention_mask` (inspect-verified), mixed-length prompts are instead left-padded to
    the longest prompt and the mask is threaded through every forward; left padding keeps
    every row's last real token at position -1 so next-token logits stay uniform.
    Otherwise mixed lengths raise (clean fallback to exact-length bucketing upstream).
    Keeps `finished` flags and sampled token/logprob buffers on-device (checking all-finished
    every `finish_check_every` steps, default 4; finished rows are already masked to
    pad/zero-logprob, so the cadence only trades a rare host sync against a few extra
    masked decode steps) so there are zero per-token D2H syncs. `prefix_share_prefill`
    prefills an identical prompt once at B=1 and broadcasts the KV cache across the group. When `return_logprobs=True`, also
    captures exact per-token float32 policy logprobs under the temperature-scaled softmax
    `log_softmax(logits / temperature)` (matching `compute_completion_logprobs(..., temperature=...)`
    and TRL/verl GRPO/DAPO; note nucleus top-p truncation is not baked into policy logprobs),
    eliminating the redundant full-sequence `old_logprobs` re-forward pass.
    """
    if not prompt_ids_list:
        return ([], []) if return_logprobs else []

    raw_model = unwrap_model(model)
    fwd_params = _forward_param_names(raw_model)
    supports_kv_cache = ("use_cache" in fwd_params) and ("past_key_values" in fwd_params)
    supports_loops = "num_loops" in fwd_params
    has_shortlist = getattr(raw_model, "head_shortlist", None) is not None
    _supports_normed_h = (
        "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
        and _project_logits_supports_normed_h(raw_model)
    )
    supports_final_h = (
        ("return_final_hidden" in fwd_params)
        and hasattr(raw_model, "_project_logits_from_emb")
        and ((not has_shortlist) or _supports_normed_h)
    )
    supports_attn_mask = "attention_mask" in fwd_params

    prompt_len = max(len(p) for p in prompt_ids_list)
    left_pad = any(len(p) != prompt_len for p in prompt_ids_list)
    if left_pad and not (allow_left_pad and supports_attn_mask):
        raise ValueError(
            "All prompts in generate_rollouts_batch must share exact token length "
            "(mixed lengths require allow_left_pad=True AND a model forward that "
            "accepts attention_mask)"
        )

    bsz = len(prompt_ids_list)
    stop_ids, pad_id = _resolve_stop_ids(tokenizer)
    steps = min(int(max_new_tokens), max(0, int(max_seq_len) - prompt_len))
    if steps <= 0:
        empty_toks: list[list[int]] = [[] for _ in range(bsz)]
        if return_logprobs:
            empty_lps = [torch.zeros((0,), dtype=torch.float32, device=device) for _ in range(bsz)]
            return empty_toks, empty_lps
        return empty_toks

    was_training = model.training
    model.eval()
    try:
        if left_pad:
            seq = torch.tensor(
                [[pad_id] * (prompt_len - len(p)) + list(p) for p in prompt_ids_list],
                dtype=torch.long,
                device=device,
            )
            attn_mask: Optional[torch.Tensor] = torch.tensor(
                [[0] * (prompt_len - len(p)) + [1] * len(p) for p in prompt_ids_list],
                dtype=torch.long,
                device=device,
            )
        else:
            seq = torch.tensor(prompt_ids_list, dtype=torch.long, device=device)
            attn_mask = None
        token_buf = torch.full((bsz, steps), pad_id, dtype=torch.long, device=device)
        logprob_buf: Optional[torch.Tensor] = (
            torch.zeros((bsz, steps), dtype=torch.float32, device=device)
            if return_logprobs
            else None
        )
        finished = torch.zeros((bsz,), dtype=torch.bool, device=device)
        gen_lens = torch.zeros((bsz,), dtype=torch.long, device=device)
        pad_tensor = torch.full((bsz,), pad_id, dtype=torch.long, device=device)
        zero_lp = torch.zeros((bsz,), dtype=torch.float32, device=device)
        stop_ids_t = (
            torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)
            if stop_ids
            else torch.empty((0,), dtype=torch.long, device=device)
        )
        active_runner: Optional[CUDAGraphDecodeRunner] = None
        if supports_kv_cache and supports_final_h:
            if decode_runner is not None and decode_runner.compatible:
                active_runner = decode_runner
            elif (
                decode_runner is None
                and cudagraph_decode
                and device.type == "cuda"
                and CUDAGraphDecodeRunner.is_model_compatible(raw_model)
            ):
                active_runner = CUDAGraphDecodeRunner(
                    raw_model,
                    enabled=True,
                    dtype=compute_dtype,
                    device=device,
                    max_seq_len=max_seq_len,
                    max_kv_bytes=decode_max_kv_bytes,
                    max_entries=(32 if decode_max_entries is None else int(decode_max_entries)),
                )

        past_kv: Optional[LoopedKVCache] = (
            LoopedKVCache(max_seq_len=prompt_len + steps)
            if (supports_kv_cache and active_runner is None)
            else None
        )
        # C3 prefix sharing: identical prompt repeated G times -> prefill once at B=1
        # and broadcast the KV/conv/Engram state across the G rows.
        prefix_prefetched_logits: Optional[torch.Tensor] = None
        if (
            prefix_share_prefill
            and bsz > 1
            and (not left_pad)
            and supports_kv_cache
            and supports_final_h
            and all(p == prompt_ids_list[0] for p in prompt_ids_list)
        ):
            if active_runner is not None:
                pref_out = active_runner.prefill_prefix_shared(
                    seq[:1],
                    group_size=bsz,
                    max_new_tokens=steps,
                    num_loops=(num_loops if supports_loops else None),
                    dtype=compute_dtype,
                )
                prefix_prefetched_logits = pref_out.logits
            else:
                with autocast_ctx():
                    pw_kw: dict[str, Any] = {
                        "past_key_values": past_kv,
                        "use_cache": True,
                        "return_logits": False,
                        "return_final_hidden": True,
                    }
                    if supports_loops and num_loops is not None:
                        pw_kw["num_loops"] = num_loops
                    pw_out = model(seq[:1], **pw_kw)
                    past_kv = pw_out.past_key_values
                    assert past_kv is not None
                    q_last_1 = getattr(pw_out, "final_quad_hidden", None)
                    n_last_1 = (
                        getattr(pw_out, "final_normed_hidden", None)
                        if has_shortlist
                        else None
                    )
                    if has_shortlist and n_last_1 is None:
                        raise RuntimeError(
                            "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                        )
                    last_logits_1 = _project_logits_compat(
                        raw_model,
                        pw_out.final_hidden[:, -1, :],
                        q_last_1[:, -1, :] if q_last_1 is not None else None,
                        normed_h=n_last_1[:, -1, :] if n_last_1 is not None else None,
                    )
                past_kv = past_kv.expand_batch(bsz)
                prefix_prefetched_logits = last_logits_1.expand(bsz, -1)
        steps_run = 0
        step_valid_mask: Optional[torch.Tensor] = None

        # When active_runner is used, it manages its own cache_enabled=False autocast
        # inside capture/replay so cached weight casts never conflict with CUDA graphs.
        # Otherwise enter autocast ONCE around the whole eager decode loop.
        loop_ctx = nullcontext() if active_runner is not None else autocast_ctx()
        with loop_ctx:
            for step_idx in range(steps):
                if step_idx == 0 and prefix_prefetched_logits is not None:
                    last_logits = prefix_prefetched_logits
                elif active_runner is not None:
                    if step_idx == 0:
                        step_out = active_runner.prefill(
                            seq,
                            max_new_tokens=steps,
                            num_loops=(num_loops if supports_loops else None),
                            attention_mask=attn_mask,
                            dtype=compute_dtype,
                        )
                    else:
                        step_out = active_runner.decode_step(
                            next_inp,
                            valid_mask=(step_valid_mask if left_pad else None),
                        )
                    last_logits = step_out.logits
                elif supports_kv_cache:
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
                        if attn_mask is not None:
                            kw["attention_mask"] = attn_mask
                        out = model(model_in, **kw)
                        past_kv = out.past_key_values
                        # P0-1: Quad-RBF models must also project the quad hidden state
                        # (q_emb); otherwise token-0 logits miss the c_det * <q, w^2> term
                        # and cached old_logp diverges from teacher-forced new_logp.
                        q_last = getattr(out, "final_quad_hidden", None)
                        n_last = (
                            getattr(out, "final_normed_hidden", None)
                            if has_shortlist
                            else None
                        )
                        if has_shortlist and n_last is None:
                            raise RuntimeError(
                                "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                            )
                        last_logits = _project_logits_compat(
                            raw_model,
                            out.final_hidden[:, -1, :],
                            q_last[:, -1, :] if q_last is not None else None,
                            normed_h=n_last[:, -1, :] if n_last is not None else None,
                        )
                    else:
                        kw = {
                            "past_key_values": past_kv,
                            "use_cache": True,
                            "return_logits": True,
                        }
                        if supports_loops and num_loops is not None:
                            kw["num_loops"] = num_loops
                        if attn_mask is not None:
                            kw["attention_mask"] = attn_mask
                        out = model(model_in, **kw)
                        past_kv = out.past_key_values
                        last_logits = out.logits[:, -1, :]
                else:
                    kw = {"num_loops": num_loops} if (supports_loops and num_loops is not None) else {}
                    if attn_mask is not None:
                        kw["attention_mask"] = attn_mask
                    out = model(seq, **kw)
                    last_logits = out.logits[:, -1, :]

                sampled, tok_lp = _sample_next_token(
                    last_logits,
                    temperature=temperature,
                    top_p=top_p,
                    generator=generator,
                    return_logprob=logprob_buf is not None,
                    avoid_host_sync=True,
                )

                active = ~finished
                tok_out = torch.where(finished, pad_tensor, sampled)
                token_buf[:, step_idx] = tok_out
                if logprob_buf is not None:
                    # tok_lp comes straight from the sampler (it already ran the one
                    # full-vocab LSE pass nucleus sampling needed); no duplicate pass.
                    assert tok_lp is not None
                    logprob_buf[:, step_idx] = torch.where(finished, zero_lp, tok_lp)

                gen_lens.add_(active.to(dtype=torch.long))
                if stop_ids_t.numel() > 0:
                    is_stop = (sampled.unsqueeze(-1) == stop_ids_t.unsqueeze(0)).any(dim=-1)
                    finished = finished | is_stop

                steps_run = step_idx + 1
                _finish_every = max(1, int(finish_check_every))
                if (steps_run % _finish_every == 0) and (steps_run < steps):
                    if bool(finished.all().item()):
                        break

                next_inp = tok_out.unsqueeze(1)
                if active_runner is not None:
                    if left_pad:
                        step_valid_mask = active.unsqueeze(1)
                elif attn_mask is not None:
                    # Grow the mask with one column for the token just fed: 1 for rows
                    # that were active, 0 for finished rows (their input is pad_id).
                    attn_mask = torch.cat(
                        [attn_mask, active.to(dtype=torch.long).unsqueeze(1)], dim=1
                    )
                if not supports_kv_cache:
                    seq = torch.cat([seq, next_inp], dim=1)

        # Single D2H transfer after decode finishes
        tokens_cpu = token_buf[:, :steps_run].tolist()
        lens_cpu = gen_lens.tolist()
        generated = [tokens_cpu[i][: int(lens_cpu[i])] for i in range(bsz)]
        if return_logprobs:
            assert logprob_buf is not None
            lp_slices = [logprob_buf[i, : int(lens_cpu[i])].detach() for i in range(bsz)]
            return generated, lp_slices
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
    num_loops_per_rollout: Optional[list[Optional[int]]] = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    generator: Optional[torch.Generator] = None,
    return_logprobs: bool = False,
    cudagraph_decode: bool = True,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
    compute_dtype: Optional[torch.dtype] = None,
    finish_check_every: int = 4,
    prefix_share_prefill: bool = False,
    return_step_caps: bool = False,
    decode_max_kv_bytes: Optional[int] = None,
    decode_max_entries: Optional[int] = None,
) -> (
    tuple[list[list[int]], list[list[list[int]]]]
    | tuple[list[list[int]], list[list[list[int]]], list[list[torch.Tensor]]]
):
    """Generate `group_size` rollouts per prompt using exact-length batching + `LoopedKVCache`.

    Returns:
      (prompt_id_list, grouped_completion_ids) when `return_logprobs=False`, or
      (prompt_id_list, grouped_completion_ids, grouped_logprobs) when `return_logprobs=True`.

    RL-4 (mixed-r groups): when `num_loops_per_rollout` is given (flat list of length
    `len(prompts) * group_size`, indexed `p_idx * group_size + g_idx`), each rollout
    is generated at its OWN loop depth `r_i` instead of the shared `num_loops`.
    Rollouts are bucketed by `(prompt_length, r_i)` so every batched forward still
    runs a single consistent `num_loops`; the cached old_logprobs therefore match a
    teacher-forced re-forward at the same `r_i` exactly (Quad-RBF q_emb parity
    included). When unset, behavior is identical to the shared-`num_loops` path.
    """
    if num_loops_per_rollout is not None and len(num_loops_per_rollout) != len(prompts) * group_size:
        raise ValueError(
            "num_loops_per_rollout must have len(prompts) * group_size entries "
            f"({len(prompts) * group_size}), got {len(num_loops_per_rollout)}"
        )
    max_prompt_len = max(1, int(max_seq_len) - min(int(max_new_tokens), max(1, int(max_seq_len) // 2)))
    prompt_id_list: list[list[int]] = []
    for pr in prompts:
        msgs = getattr(pr, "messages", None)
        if isinstance(msgs, list) and msgs:
            # Full ChatML system/multi-turn context preserved from JSONL rows.
            # Apply the task wrapper suffix to the final user turn so generation
            # sees the exact same prompt text as `pr.prompt` / eval.
            if not getattr(pr, "messages_preformatted", False):
                msgs = _apply_task_wrapper_to_messages(
                    msgs, str(getattr(pr, "eval_task", "") or "")
                )
            ids = chat_mod.format_chat_prompt_ids(
                tokenizer,
                msgs,
                raw=False,
                system_prompt=None,
                max_prompt_len=max_prompt_len,
            )
        else:
            ids = _format_and_truncate_chatml_prompt(
                tokenizer, pr.prompt, max_prompt_len, warn_prefix="[grpo]"
            )
        prompt_id_list.append(ids)

    # Expand each prompt `group_size` times and bucket by exact prompt length (and
    # per-rollout loop depth when mixed-r is active). When the model forward accepts
    # `attention_mask` (inspect-verified), lengths are NOT bucketed: mixed-length
    # batches are left-padded inside generate_rollouts_batch instead. The merged
    # model.py accepts attention_mask, so mixed-length batches take the left-pad path.
    raw_model = unwrap_model(model)
    grouped_fwd_params = _forward_param_names(raw_model)
    supports_attn_mask = "attention_mask" in grouped_fwd_params
    buckets: dict[tuple[int, Optional[int]], list[tuple[int, int, list[int]]]] = {}
    for p_idx, p_ids in enumerate(prompt_id_list):
        for g_idx in range(group_size):
            r_item = (
                num_loops_per_rollout[p_idx * group_size + g_idx]
                if num_loops_per_rollout is not None
                else num_loops
            )
            length_key = 0 if supports_attn_mask else len(p_ids)
            buckets.setdefault((length_key, r_item), []).append((p_idx, g_idx, p_ids))

    grouped: list[list[list[int]]] = [[[] for _ in range(group_size)] for _ in prompts]
    grouped_caps: list[list[int]] = [[0 for _ in range(group_size)] for _ in prompts]
    grouped_lps: Optional[list[list[torch.Tensor]]] = (
        [
            [torch.zeros((0,), dtype=torch.float32, device=device) for _ in range(group_size)]
            for _ in prompts
        ]
        if return_logprobs
        else None
    )
    bs = max(1, int(rollout_batch_size))
    shared_runner = decode_runner
    if (
        shared_runner is None
        and cudagraph_decode
        and device.type == "cuda"
        and CUDAGraphDecodeRunner.is_model_compatible(raw_model)
    ):
        shared_runner = CUDAGraphDecodeRunner(
            raw_model,
            enabled=True,
            dtype=compute_dtype,
            device=device,
            max_seq_len=max_seq_len,
            max_kv_bytes=decode_max_kv_bytes,
            max_entries=(32 if decode_max_entries is None else int(decode_max_entries)),
        )

    for (_plen, r_bucket), items in buckets.items():
        # Sort mixed-length prompts by length before chunking to minimize left-padding waste.
        ordered_items = sorted(items, key=lambda c: len(c[2])) if supports_attn_mask else items
        for start in range(0, len(ordered_items), bs):
            chunk = ordered_items[start : start + bs]
            batch_prompts = [c[2] for c in chunk]
            chunk_max_prompt = max(len(p) for p in batch_prompts)
            chunk_step_cap = min(
                int(max_new_tokens), max(0, int(max_seq_len) - chunk_max_prompt)
            )
            res = generate_rollouts_batch(
                model,
                tokenizer,
                batch_prompts,
                max_new_tokens=max_new_tokens,
                max_seq_len=max_seq_len,
                num_loops=r_bucket,
                temperature=temperature,
                top_p=top_p,
                device=device,
                autocast_ctx=autocast_ctx,
                generator=generator,
                return_logprobs=return_logprobs,
                allow_left_pad=supports_attn_mask,
                cudagraph_decode=cudagraph_decode,
                decode_runner=shared_runner,
                compute_dtype=compute_dtype,
                finish_check_every=finish_check_every,
                prefix_share_prefill=prefix_share_prefill,
                decode_max_kv_bytes=decode_max_kv_bytes,
                decode_max_entries=decode_max_entries,
            )
            if return_logprobs:
                assert grouped_lps is not None
                comps, comp_lps = res  # type: ignore[misc]
                for (p_idx, g_idx, _), comp_ids, lp in zip(chunk, comps, comp_lps):
                    grouped[p_idx][g_idx] = comp_ids
                    grouped_lps[p_idx][g_idx] = lp
                    grouped_caps[p_idx][g_idx] = int(chunk_step_cap)
            else:
                comps = res  # type: ignore[assignment]
                for (p_idx, g_idx, _), comp_ids in zip(chunk, comps):
                    grouped[p_idx][g_idx] = comp_ids
                    grouped_caps[p_idx][g_idx] = int(chunk_step_cap)

    if return_step_caps:
        if return_logprobs:
            assert grouped_lps is not None
            return prompt_id_list, grouped, grouped_lps, grouped_caps
        return prompt_id_list, grouped, grouped_caps
    if return_logprobs:
        assert grouped_lps is not None
        return prompt_id_list, grouped, grouped_lps
    return prompt_id_list, grouped


# ---------------------------------------------------------------------------
# Chunked per-token log-probabilities & GRPO/PPO clipped surrogate loss
# ---------------------------------------------------------------------------


def _hoisted_quad_weight_h2(raw_model: nn.Module, q_ref: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """One `[V, D]` Hermite-2 quad weight per logprob call instead of per chunk.

    Under grad the model's internal `_quad_weight_h2` cache is (correctly) bypassed,
    so every logprob chunk used to rebuild the full `[V, D]` `w_h2` in both the
    checkpointed forward and its backward recompute. The computation is deterministic
    in `(weight, dtype)`, so hoisting a single build per call is bit-identical while
    removing (chunks - 1) full-vocab rebuilds per call. Returns None when the quad
    term is inactive for this call (mirrors `_project_logits_from_emb`'s guard).
    """
    if q_ref is None:
        return None
    if not bool(getattr(raw_model, "use_quad_rbf_head", False)):
        return None
    if getattr(raw_model, "quad_c_det", None) is None:
        return None
    if not hasattr(raw_model, "_quad_weight_h2"):
        return None
    return raw_model._quad_weight_h2(q_ref.dtype)


def _fused_logprob_inputs(
    raw_model: nn.Module,
    h_flat: torch.Tensor,
    q_flat: Optional[torch.Tensor],
) -> Optional[dict[str, Any]]:
    """Collect the `fused_linear_logprob` kwargs for one completion-logprob call.

    Returns None when the model exposes no tied `tok_emb.weight` projection (the
    caller then keeps the legacy chunked path). `weight` is the tied embedding
    matrix, `bias` the optional vocab bias, and `c_det` the soft-bounded Quad-RBF
    coefficient. The `quad_hidden` key is present (as a marker) only when the quad
    head is active for this call, mirroring `_project_logits_from_emb`'s guard
    exactly; the per-chunk q slice is substituted by the caller's closure.
    """
    if getattr(raw_model, "head_shortlist", None) is not None:
        # P0-11: fused_linear_logprob does not support TieredQuadHead's head_shortlist
        # residual; fall back to chunked _project_logits_from_emb with normed_h.
        return None
    weight = getattr(getattr(raw_model, "tok_emb", None), "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return None
    if weight.shape[1] != h_flat.shape[-1]:
        return None
    use_quad = (
        q_flat is not None
        and bool(getattr(raw_model, "use_quad_rbf_head", False))
        and getattr(raw_model, "quad_c_det", None) is not None
    )
    kwargs: dict[str, Any] = {"weight": weight, "bias": getattr(raw_model, "vocab_bias", None)}
    if use_quad:
        kwargs["quad_hidden"] = True  # marker: thread the per-chunk q slice
        kwargs["c_det"] = raw_model._bounded_c_det(h_flat.dtype)
    return kwargs


def _make_chunk_logp_fn(
    raw_model: nn.Module,
    w_h2_shared: Optional[torch.Tensor],
    scale_temp: bool,
    temp_f: float,
    fused_kwargs: Optional[dict[str, Any]] = None,
    fused_chunk_size: int = 1024,
    return_entropy: bool = False,
) -> Callable[[torch.Tensor, Optional[torch.Tensor], torch.Tensor], Any]:
    """Build the per-chunk logprob closure with an optionally hoisted quad weight.

    When `w_h2_shared` is set, the quad term reuses it and the linear part comes from
    `_project_logits_from_emb(h, None)`; the sum `linear + c_det * (q @ w_h2)` is the
    exact same expression (same dtypes, same order) the model computes internally per
    chunk, so results are bit-identical.

    When `fused_kwargs` is set (built by `_fused_logprob_inputs`), each chunk instead
    dispatches to `losses.fused_linear_logprob`, which streams the vocab in tiles and
    never materializes the full `[chunk, V]` fp32 logits; on CUDA+Triton it uses the
    fused kernels, otherwise its exact chunked reference fallback. `temperature` is
    passed through (T=1.0 whenever `scale_temp` is False, matching the legacy path).
    """
    fused_weight = fused_kwargs.get("weight") if fused_kwargs else None
    fused_bias = fused_kwargs.get("bias") if fused_kwargs else None
    fused_c_det = fused_kwargs.get("c_det") if fused_kwargs else None
    fused_has_quad = bool(fused_kwargs and "quad_hidden" in fused_kwargs)

    def _chunk_logp(
        h_slice: torch.Tensor,
        q_slice: Optional[torch.Tensor],
        tgt_slice: torch.Tensor,
        n_slice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if fused_weight is not None:
            return fused_linear_logprob(
                h_slice,
                fused_weight,
                tgt_slice,
                bias=fused_bias,
                quad_hidden=q_slice if fused_has_quad else None,
                c_det=fused_c_det,
                temperature=temp_f if scale_temp else 1.0,
                ignore_index=-100,
                return_entropy=bool(return_entropy),
                backend="auto",
                chunk_size=fused_chunk_size,
            )
        if w_h2_shared is not None and q_slice is not None:
            logits_c = _project_logits_compat(
                raw_model, h_slice, None, normed_h=n_slice
            )
            c_det = raw_model._bounded_c_det(logits_c.dtype)
            logits_c = logits_c + c_det * F.linear(q_slice, w_h2_shared)
        else:
            logits_c = _project_logits_compat(
                raw_model, h_slice, q_slice, normed_h=n_slice
            )
        logits_c = logits_c.float()
        if scale_temp:
            logits_c = logits_c / temp_f
        tgt_logits = logits_c.gather(-1, tgt_slice.unsqueeze(-1)).squeeze(-1)
        lse = torch.logsumexp(logits_c, dim=-1)
        logp = tgt_logits - lse
        if not return_entropy:
            return logp
        log_probs = logits_c - lse.unsqueeze(-1)
        ent = -(torch.exp(log_probs) * log_probs).sum(dim=-1)
        return logp, ent

    return _chunk_logp


def compute_completion_logprobs(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    num_loops: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    logprob_chunk_size: int = 128,
    temperature: float = 1.0,
    use_fused_logprob: str = "auto",
    return_entropy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-token log P_T(comp_t | prompt, comp_{<t}) in chunks over vocab.

    Uses `return_final_hidden=True` and chunks the `(T_comp, d_emb) -> (T_comp, vocab_size)`
    projection so peak VRAM stays tiny even with the 248k Qwen vocabulary. When
    `temperature > 0` and `!= 1.0`, divides logits by `temperature` (matching TRL/verl).
    `use_fused_logprob` (`auto|on|off`, see `_resolve_use_fused_logprob`) routes the
    full completion sequence in a SINGLE call to `losses.fused_linear_logprob` instead of
    materializing `[cs, V]` fp32 logits; `auto` only does so on CUDA with Triton available.
    """
    if not completion_ids:
        empty = torch.zeros((0,), dtype=torch.float32, device=device)
        return (empty, empty.clone()) if return_entropy else empty

    full_ids = prompt_ids + completion_ids
    p_len = len(prompt_ids)
    c_len = len(completion_ids)
    x = torch.tensor(full_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y_comp = torch.tensor(completion_ids, dtype=torch.long, device=device)
    scale_temp = temperature > 0.0 and temperature != 1.0
    temp_f = float(temperature) if scale_temp else 1.0

    raw_model = unwrap_model(model)
    fwd_params = _forward_param_names(raw_model)
    supports_loops = "num_loops" in fwd_params
    has_shortlist = getattr(raw_model, "head_shortlist", None) is not None
    _supports_normed_h = (
        "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
        and _project_logits_supports_normed_h(raw_model)
    )
    supports_final_h = ("return_final_hidden" in fwd_params) and (
        (not has_shortlist) or _supports_normed_h
    )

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
            # P0-1: thread the Quad-RBF q hidden through the chunked projection so
            # teacher-forced logprobs include the same quad term as sampling logits.
            q_full = getattr(out, "final_quad_hidden", None)
            q_comp = (
                q_full[0, p_len - 1 : p_len - 1 + c_len, :] if q_full is not None else None
            )
            # P1-03: gate normed_h extraction strictly on has_shortlist so v5 models
            # without TieredQuadHead never slice/retain unused [C, dim] tensors.
            n_comp: Optional[torch.Tensor] = None
            if has_shortlist:
                n_full = getattr(out, "final_normed_hidden", None)
                if n_full is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                n_comp = n_full[0, p_len - 1 : p_len - 1 + c_len, :]
            cs = _clamp_logprob_chunk_size(logprob_chunk_size)
            use_fused = _resolve_use_fused_logprob(
                use_fused_logprob,
                h_comp,
                use_fused_ops=bool(getattr(getattr(raw_model, "cfg", None), "use_fused_ops", True)),
            )
            fused_kwargs = (
                _fused_logprob_inputs(raw_model, h_comp, q_comp) if use_fused else None
            )
            if fused_kwargs is not None:
                # P1-14: call fused_linear_logprob ONCE over all c_len tokens (Triton
                # tiles N/V in one launch; CPU chunked fallback still bounds memory by cs).
                return fused_linear_logprob(
                    h_comp,
                    fused_kwargs["weight"],
                    y_comp,
                    bias=fused_kwargs.get("bias"),
                    quad_hidden=q_comp if "quad_hidden" in fused_kwargs else None,
                    c_det=fused_kwargs.get("c_det"),
                    temperature=temp_f if scale_temp else 1.0,
                    ignore_index=-100,
                    return_entropy=bool(return_entropy),
                    backend="auto",
                    chunk_size=cs,
                )
            chunks: list[torch.Tensor] = []
            w_h2_shared = _hoisted_quad_weight_h2(raw_model, q_comp)
            _chunk_logp = _make_chunk_logp_fn(
                raw_model, w_h2_shared, scale_temp, temp_f,
                fused_kwargs=None, fused_chunk_size=cs,
                return_entropy=bool(return_entropy),
            )
            use_ckpt = torch.is_grad_enabled()
            ent_chunks: list[torch.Tensor] = []
            for start in range(0, c_len, cs):
                end = min(start + cs, c_len)
                h_slice = h_comp[start:end]
                q_slice = q_comp[start:end] if q_comp is not None else None
                n_slice = n_comp[start:end] if n_comp is not None else None
                tgt_slice = y_comp[start:end]
                if use_ckpt:
                    out_c = torch.utils.checkpoint.checkpoint(
                        _chunk_logp,
                        h_slice,
                        q_slice,
                        tgt_slice,
                        n_slice,
                        use_reentrant=False,
                    )
                else:
                    out_c = _chunk_logp(h_slice, q_slice, tgt_slice, n_slice)
                if return_entropy:
                    lp_c, ent_c = out_c
                    chunks.append(lp_c)
                    ent_chunks.append(ent_c)
                else:
                    chunks.append(out_c)
            lp_all = torch.cat(chunks, dim=0)
            if return_entropy:
                return lp_all, torch.cat(ent_chunks, dim=0)
            return lp_all
        else:
            kw = {"num_loops": num_loops} if (supports_loops and num_loops is not None) else {}
            out = model(x, **kw)
            logits_comp = out.logits[0, p_len - 1 : p_len - 1 + c_len, :].float()
            if scale_temp:
                logits_comp = logits_comp / temp_f
            tgt_logits = logits_comp.gather(-1, y_comp.unsqueeze(-1)).squeeze(-1)
            lse = torch.logsumexp(logits_comp, dim=-1)
            lp_out = tgt_logits - lse
            if return_entropy:
                log_probs = logits_comp - lse.unsqueeze(-1)
                return lp_out, -(torch.exp(log_probs) * log_probs).sum(dim=-1)
            return lp_out


def compute_completion_logprobs_batch(
    model: nn.Module,
    prompt_ids_batch: list[list[int]],
    completion_ids_batch: list[list[int]],
    *,
    num_loops: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    logprob_chunk_size: int = 128,
    pad_id: int = 0,
    temperature: float = 1.0,
    use_fused_logprob: str = "auto",
    return_entropy: bool = False,
) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute exact per-token completion logprobs for a right-padded micro-batch in ONE forward.

    Right-padding with `pad_id` (default 0) is strictly causally invariant for Plain, Looped,
    and Engram models (causal SDPA, causal Conv1D, and causal n-gram hashing). Only actual
    completion hidden states are projected through the 248k-vocab LM head in chunks. When
    `temperature > 0` and `!= 1.0`, divides logits by `temperature` (matching TRL/verl).
    `use_fused_logprob` (`auto|on|off`) routes the full `total_c` batch in ONE call to
    `losses.fused_linear_logprob` (see `compute_completion_logprobs`).
    """
    n_items = len(prompt_ids_batch)
    if n_items != len(completion_ids_batch):
        raise ValueError("prompt_ids_batch and completion_ids_batch must have identical length")
    if n_items == 0:
        return ([], []) if return_entropy else []

    results: list[Optional[torch.Tensor]] = [None] * n_items
    ent_results: list[Optional[torch.Tensor]] = [None] * n_items
    active_indices: list[int] = []
    inp_seqs: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    comp_targets: list[list[int]] = []

    for idx, (p_ids, comp_ids) in enumerate(zip(prompt_ids_batch, completion_ids_batch)):
        if not comp_ids:
            results[idx] = torch.zeros((0,), dtype=torch.float32, device=device)
            ent_results[idx] = torch.zeros((0,), dtype=torch.float32, device=device)
            continue
        full_ids = p_ids + comp_ids
        inp = full_ids[:-1]
        active_indices.append(idx)
        inp_seqs.append(inp)
        spans.append((len(p_ids), len(comp_ids)))
        comp_targets.append(comp_ids)

    if not active_indices:
        if return_entropy:
            return (
                [r for r in results if r is not None],
                [r for r in ent_results if r is not None],
            )
        return [r for r in results if r is not None]

    max_len = max(len(s) for s in inp_seqs)
    padded_rows = [
        s + [pad_id] * (max_len - len(s)) if len(s) < max_len else s for s in inp_seqs
    ]
    x_batch = torch.tensor(padded_rows, dtype=torch.long, device=device)
    scale_temp = temperature > 0.0 and temperature != 1.0
    temp_f = float(temperature) if scale_temp else 1.0

    raw_model = unwrap_model(model)
    fwd_params = _forward_param_names(raw_model)
    supports_loops = "num_loops" in fwd_params
    has_shortlist = getattr(raw_model, "head_shortlist", None) is not None
    _supports_normed_h = (
        "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
        and _project_logits_supports_normed_h(raw_model)
    )
    supports_final_h = ("return_final_hidden" in fwd_params) and (
        (not has_shortlist) or _supports_normed_h
    )

    comp_lens = [c_len for _, c_len in spans]
    y_flat = torch.tensor(
        [tok for c_ids in comp_targets for tok in c_ids], dtype=torch.long, device=device
    )

    with autocast_ctx():
        if supports_final_h and hasattr(raw_model, "_project_logits_from_emb"):
            kw: dict[str, Any] = {
                "return_logits": False,
                "return_final_hidden": True,
            }
            if supports_loops and num_loops is not None:
                kw["num_loops"] = num_loops
            out = model(x_batch, **kw)
            h_slices = [
                out.final_hidden[b, p_len - 1 : p_len - 1 + c_len, :]
                for b, (p_len, c_len) in enumerate(spans)
            ]
            h_flat = torch.cat(h_slices, dim=0)
            # P0-1: thread the Quad-RBF q hidden through the chunked projection so
            # teacher-forced logprobs include the same quad term as sampling logits.
            q_full = getattr(out, "final_quad_hidden", None)
            q_flat = (
                torch.cat(
                    [
                        q_full[b, p_len - 1 : p_len - 1 + c_len, :]
                        for b, (p_len, c_len) in enumerate(spans)
                    ],
                    dim=0,
                )
                if q_full is not None
                else None
            )
            # P1-03: gate n_flat allocation strictly on has_shortlist so v5 models
            # without TieredQuadHead never cat/retain unused [total_c, dim] tensors.
            n_flat: Optional[torch.Tensor] = None
            if has_shortlist:
                n_full = getattr(out, "final_normed_hidden", None)
                if n_full is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                n_flat = torch.cat(
                    [
                        n_full[b, p_len - 1 : p_len - 1 + c_len, :]
                        for b, (p_len, c_len) in enumerate(spans)
                    ],
                    dim=0,
                )
            total_c = h_flat.shape[0]
            cs = _clamp_logprob_chunk_size(logprob_chunk_size)
            use_fused = _resolve_use_fused_logprob(
                use_fused_logprob,
                h_flat,
                use_fused_ops=bool(getattr(getattr(raw_model, "cfg", None), "use_fused_ops", True)),
            )
            fused_kwargs = (
                _fused_logprob_inputs(raw_model, h_flat, q_flat) if use_fused else None
            )
            if fused_kwargs is not None:
                # P1-14: single fused_linear_logprob call on full total_c (avoids
                # 16x cs=128 micro-calls and 16x W reads on CUDA).
                out_f = fused_linear_logprob(
                    h_flat,
                    fused_kwargs["weight"],
                    y_flat,
                    bias=fused_kwargs.get("bias"),
                    quad_hidden=q_flat if "quad_hidden" in fused_kwargs else None,
                    c_det=fused_kwargs.get("c_det"),
                    temperature=temp_f if scale_temp else 1.0,
                    ignore_index=-100,
                    return_entropy=bool(return_entropy),
                    backend="auto",
                    chunk_size=cs,
                )
                if return_entropy:
                    lp_flat, ent_flat = out_f
                    split_lps = list(torch.split(lp_flat, comp_lens))
                    split_ents = list(torch.split(ent_flat, comp_lens))
                else:
                    split_lps = list(torch.split(out_f, comp_lens))
                    split_ents = None
            else:
                chunks: list[torch.Tensor] = []
                w_h2_shared = _hoisted_quad_weight_h2(raw_model, q_flat)
                _chunk_logp = _make_chunk_logp_fn(
                    raw_model, w_h2_shared, scale_temp, temp_f,
                    fused_kwargs=None, fused_chunk_size=cs,
                    return_entropy=bool(return_entropy),
                )
                use_ckpt = torch.is_grad_enabled()
                ent_chunks: list[torch.Tensor] = []
                for start in range(0, total_c, cs):
                    end = min(start + cs, total_c)
                    h_slice = h_flat[start:end]
                    q_slice = q_flat[start:end] if q_flat is not None else None
                    n_slice = n_flat[start:end] if n_flat is not None else None
                    tgt_slice = y_flat[start:end]
                    if use_ckpt:
                        out_c = torch.utils.checkpoint.checkpoint(
                            _chunk_logp,
                            h_slice,
                            q_slice,
                            tgt_slice,
                            n_slice,
                            use_reentrant=False,
                        )
                    else:
                        out_c = _chunk_logp(h_slice, q_slice, tgt_slice, n_slice)
                    if return_entropy:
                        lp_c, ent_c = out_c
                        chunks.append(lp_c)
                        ent_chunks.append(ent_c)
                    else:
                        chunks.append(out_c)
                lp_flat = torch.cat(chunks, dim=0)
                split_lps = list(torch.split(lp_flat, comp_lens))
                split_ents = (
                    list(torch.split(torch.cat(ent_chunks, dim=0), comp_lens))
                    if return_entropy
                    else None
                )
        else:
            kw = {"num_loops": num_loops} if (supports_loops and num_loops is not None) else {}
            out = model(x_batch, **kw)
            split_lps = []
            split_ents = [] if return_entropy else None
            offset = 0
            for b, (p_len, c_len) in enumerate(spans):
                logits_comp = out.logits[b, p_len - 1 : p_len - 1 + c_len, :].float()
                if scale_temp:
                    logits_comp = logits_comp / temp_f
                y_c = y_flat[offset : offset + c_len]
                offset += c_len
                tgt_logits = logits_comp.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
                lse = torch.logsumexp(logits_comp, dim=-1)
                split_lps.append(tgt_logits - lse)
                if return_entropy:
                    log_probs = logits_comp - lse.unsqueeze(-1)
                    split_ents.append(-(torch.exp(log_probs) * log_probs).sum(dim=-1))

    for idx, lp in zip(active_indices, split_lps):
        results[idx] = lp
    out_lps = [r for r in results if r is not None]
    if return_entropy:
        assert split_ents is not None
        for idx, ent in zip(active_indices, split_ents):
            ent_results[idx] = ent
        return out_lps, [r for r in ent_results if r is not None]
    return out_lps


def compute_loop_cost_adjustments(
    correct_flags: list[bool],
    r_values: Optional[list[Optional[int]]],
    loop_cost_coef: float,
    *,
    correct_rewards: Optional[list[float]] = None,
) -> list[float]:
    """Zero-mean loop-cost adjustments among CORRECT (correct_reward > 0) rollouts.

    Applied AFTER raw-reward group advantages are computed: subtracting
    `coef * (r_i - mean_r_correct)` from correct rollouts keeps the overall
    correct-vs-wrong margin intact while assigning within-group loop-depth credit;
    fixed-r groups get exact zeros. Gated on `correct_reward > 0` when provided.
    """
    n = len(correct_flags)
    adj = [0.0] * n
    coef = float(loop_cost_coef)
    if coef == 0.0 or not r_values or len(r_values) != n:
        return adj
    eligible: list[int] = []
    for i in range(n):
        if correct_rewards is not None:
            if float(correct_rewards[i]) <= 0.0:
                continue
        elif not correct_flags[i]:
            continue
        r_i = r_values[i] if i < len(r_values) else None
        if r_i is not None:
            eligible.append(i)
    if len(eligible) < 2:
        return adj
    mean_r = sum(float(r_values[i]) for i in eligible) / float(len(eligible))
    for i in eligible:
        adj[i] = -coef * (float(r_values[i]) - mean_r)
    return adj


def is_zero_variance_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Return True if a group has <= 1 rollout or identical rewards (`max(r) - min(r) < tol`).

    P2-10: a non-finite reward makes the max-min comparison false and would let NaN
    propagate through advantages; treat any NaN/Inf group as zero-variance (skipped).
    """
    if len(rewards) <= 1:
        return True
    if any((not math.isfinite(float(r))) for r in rewards):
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
      - `adv_norm="rloo"` (RL-5): leave-one-out baseline `A_i = r_i - mean_{j!=i} r_j`,
        equal to `n/(n-1) * dr_grpo` (same direction; it scales the group-centered
        advantage by G/(G-1) rather than adding independent variance reduction).

    Returns all zeros when reward spread is negligible (`max(r) - min(r) < eps`)
    or any reward is non-finite (NaN/Inf guard).
    """
    n = len(rewards)
    if any((not math.isfinite(float(r))) for r in rewards):
        return [0.0] * n
    if is_zero_variance_group(rewards, tol=eps):
        return [0.0] * n
    use_loo = False
    if adv_norm is not None:
        if adv_norm == "dr_grpo":
            use_std = False
        elif adv_norm == "std":
            use_std = True
        elif adv_norm == "rloo":
            use_std = False
            use_loo = True
        else:
            raise ValueError(
                f"Unsupported adv_norm: {adv_norm!r} (expected 'dr_grpo', 'std' or 'rloo')"
            )
    elif norm_by_std is not None:
        use_std = bool(norm_by_std)
    else:
        use_std = False

    if use_loo:
        total_r = sum(rewards)
        out: list[float] = []
        for r in rewards:
            # Leave-one-out baseline: mean of all OTHER rollouts in the group.
            base = (total_r - r) / float(n - 1) if n > 1 else r
            adv = r - base
            if adv_clip > 0.0:
                adv = max(-adv_clip, min(adv_clip, adv))
            out.append(float(adv))
        return out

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
    ratio_mode: str = "token",
    cispo_clip_low: Optional[float] = None,
    log_ratio_clamp: float = 5.0,
    dual_clip: Optional[float] = 3.0,
    kl_clamp_low: float = -4.0,
    kl_clamp_high: float = 2.0,
    token_denom: Optional[float] = None,
    entropy: Optional[torch.Tensor] = None,
    entropy_coef: float = 0.0,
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
      ratio_mode (RL-5):
        - `"token"` (default): existing per-token clipped PPO/DAPO objective (unchanged).
        - `"seq"` (GSPO, arXiv:2507.18071): sequence-level length-normalized log-ratio
          `mean_t(new_logp - old_logp)`, exponentiated and clipped ONCE per sequence with
          `clip_low`/`clip_high`, then broadcast to every token so the existing
          surrogate/loss_norm machinery applies unchanged. Requires `top_p == 1.0`
          (enforced by the caller): nucleus-mass bias compounds multiplicatively over
          `L` tokens inside a sequence-level ratio.
        - `"cispo"` (arXiv:2506.13585): detached clipped importance weight
          `clamp(ratio, cispo_low_bound, 1+clip_high).detach() * new_logp * adv`, so the
          gradient stays active outside the trust region without exploding (the clip
          only scales the per-token logp gradient instead of zeroing it).
      cispo_clip_low (gate P1-3): lower IS clip for `ratio_mode="cispo"`, as a
        clip-epsilon like `clip_low` (`cispo_low_bound = 1 - cispo_clip_low`).
        DEFAULT None -> 1.0 -> `cispo_low_bound = 0.0`, i.e. UPPER-ONLY clipping
        (MiniMax-M1 CISPO): the detached weight follows the ratio down to 0 as
        `pi_theta -> 0` instead of being floored at `1 - clip_low = 0.8`, which
        would amplify negative-advantage gradients ~16x at `r = 0.05`. Pass e.g.
        0.2 to restore the old symmetric `[0.8, 1+clip_high]` behavior.

    Returns:
      (loss, mean_kl, clip_frac)
    """
    if new_logp.numel() == 0:
        z = torch.zeros((), dtype=torch.float32, device=new_logp.device)
        return z, z, z

    if loss_norm not in ("token_mean", "const_max_len", "token_level"):
        raise ValueError(f"Unsupported loss_norm: {loss_norm!r}")
    if loss_norm == "const_max_len" and (max_new_tokens is None or int(max_new_tokens) <= 0):
        raise ValueError("max_new_tokens must be a positive int when loss_norm='const_max_len'")
    if ratio_mode not in ("token", "seq", "cispo"):
        raise ValueError(f"Unsupported ratio_mode: {ratio_mode!r} (expected 'token', 'seq' or 'cispo')")
    if float(log_ratio_clamp) <= 0.0:
        raise ValueError(f"log_ratio_clamp must be > 0, got {log_ratio_clamp}")
    if float(kl_clamp_low) > float(kl_clamp_high):
        raise ValueError(
            f"kl_clamp_low ({kl_clamp_low}) must be <= kl_clamp_high ({kl_clamp_high})"
        )

    eff_low = float(clip_eps if clip_low is None else clip_low)
    eff_high = float(clip_eps if clip_high is None else clip_high)
    low_bound = 1.0 - eff_low
    high_bound = 1.0 + eff_high

    adv = (
        advantage.to(device=new_logp.device, dtype=torch.float32)
        if isinstance(advantage, torch.Tensor)
        else torch.tensor(float(advantage), dtype=torch.float32, device=new_logp.device)
    )
    raw_log_ratio = new_logp.float() - old_logp.detach().float()
    log_ratio = raw_log_ratio.clamp(min=-float(log_ratio_clamp), max=float(log_ratio_clamp))

    if ratio_mode == "cispo":
        # CISPO: the clipped importance weight is DETACHED and multiplies the token
        # logp directly, so gradients keep flowing (scaled by the clamped weight)
        # even for tokens far outside the trust region. Gate P1-3: the lower bound
        # defaults to 0.0 (UPPER-ONLY clipping, MiniMax-M1 style) so the weight
        # follows the ratio down to 0 as pi_theta -> 0 instead of being floored at
        # 1 - clip_low = 0.8 (which amplified negative-advantage gradients ~16x at
        # r = 0.05). cispo_clip_low=0.2 restores the old symmetric [0.8, ...] floor.
        cispo_low_bound = 1.0 - float(1.0 if cispo_clip_low is None else cispo_clip_low)
        ratio = torch.exp(log_ratio)
        weight = torch.clamp(ratio, min=cispo_low_bound, max=high_bound).detach()
        pg_loss = -(weight * new_logp.float() * adv)
        clip_frac = ((ratio > high_bound) | (ratio < cispo_low_bound)).float().mean()
    else:
        if ratio_mode == "seq":
            # GSPO: average the UNCLAMPED per-token log-ratio first, then clamp the
            # sequence mean to [-log_ratio_clamp, +log_ratio_clamp] so a single
            # outlier token cannot drag the sequence ratio. Sequence-specific clip
            # bounds scale token epsilons by 1/sqrt(mean_L) (variance of a sequence
            # mean log-ratio shrinks with L); same clip range is applied once per seq.
            seq_log_ratio = raw_log_ratio.mean().clamp(
                min=-float(log_ratio_clamp), max=float(log_ratio_clamp)
            )
            seq_scale = 1.0 / math.sqrt(float(max(1, new_logp.numel())))
            seq_low_bound = 1.0 - eff_low * seq_scale
            seq_high_bound = 1.0 + eff_high * seq_scale
            log_ratio = seq_log_ratio.expand_as(raw_log_ratio)
            ratio = torch.exp(log_ratio)
            low_bound, high_bound = seq_low_bound, seq_high_bound
            clipped_ratio = torch.clamp(ratio, low_bound, high_bound)
        else:
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, low_bound, high_bound)

        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        surr = torch.minimum(surr1, surr2)
        # Dual-clip PPO: for negative advantages cap the (otherwise unbounded)
        # ratio*adv penalty at dual_clip * adv (c in ~3..5).
        if dual_clip is not None and float(dual_clip) > 0.0:
            surr = torch.where(
                adv < 0.0,
                torch.maximum(surr, float(dual_clip) * adv),
                surr,
            )
        pg_loss = -surr

        # Advantage-sign-aware clip fraction: only count tokens where the clipped branch is active.
        clipped = (((adv > 0.0) & (ratio > high_bound)) | ((adv < 0.0) & (ratio < low_bound))).float()
        clip_frac = clipped.mean()

    if ref_logp is not None and kl_coef > 0.0:
        # Unbiased, non-negative Schulman k3 KL estimator with bounded symmetric
        # clamp (default [-4, 2]): prevents one outlier token from dominating loss.
        ref_diff = (ref_logp.detach().float() - new_logp.float()).clamp(
            min=float(kl_clamp_low), max=float(kl_clamp_high)
        )
        kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0
        mean_kl = kl_per_tok.mean()
        per_tok_total = pg_loss + float(kl_coef) * kl_per_tok
    else:
        mean_kl = torch.zeros((), dtype=torch.float32, device=new_logp.device)
        per_tok_total = pg_loss

    if entropy_coef != 0.0 and entropy is not None:
        ent_t = entropy.to(device=new_logp.device, dtype=torch.float32)
        if ent_t.shape != new_logp.shape:
            ent_t = ent_t.reshape_as(new_logp)
        # Optional entropy bonus: maximize H by subtracting beta * H from the loss.
        per_tok_total = per_tok_total - float(entropy_coef) * ent_t

    if loss_norm == "const_max_len":
        total_loss = per_tok_total.sum() / float(max_new_tokens)
    elif loss_norm == "token_level":
        denom_tok = (
            float(token_denom)
            if (token_denom is not None and float(token_denom) > 0.0)
            else float(max(1, new_logp.numel()))
        )
        total_loss = per_tok_total.sum() / denom_tok
    else:
        total_loss = per_tok_total.mean()

    return total_loss, mean_kl, clip_frac


def _penalty_reward_breakdown(penalty: Optional[float]) -> RewardBreakdown:
    """Safe RewardBreakdown for a rollout whose scoring raised an exception.

    Uses the loop-penalty value (default -0.6) so a degenerate rollout is penalized
    instead of crashing the run; flagged loop_detected so it stays visible in stats
    without triggering overlong masking exclusion.
    """
    total = float(penalty) if penalty is not None else -0.6
    return RewardBreakdown(
        total=total,
        correct=False,
        correct_reward=0.0,
        format_ok=False,
        format_reward=0.0,
        length_penalty=0.0,
        loop_detected=True,
        unclosed_think=False,
        loop_penalty=total,
        pred=None,
        think_tokens=0,
        total_tokens=0,
    )


def is_overlong_rollout(
    comp_ids: list[int],
    rb: RewardBreakdown,
    *,
    max_new_tokens: Optional[int] = None,
    stop_ids: Optional[set[int]] = None,
    mask_unclosed_think: bool = True,
) -> bool:
    """Return True for truncated rollouts that overlong masking excludes.

    A rollout counts as overlong when it hit the `max_new_tokens` cap without
    emitting a stop token (truncated mid-generation). Such rollouts are excluded
    from the GRPO loss and group statistics (DAPO overlong masking,
    arXiv:2503.14476).

    `mask_unclosed_think` (legacy default True) additionally treats an unclosed
    `<think>` block as overlong. The GRPO training path passes False: an unclosed
    `<think>` carries an explicit loop penalty reward that MUST stay in the
    gradient, otherwise skipping/ truncating the think block escapes punishment
    (the penalty would be masked out before advantages are computed).
    """
    # A loop_detected rollout carries an explicit negative loop penalty (-0.6)
    # that MUST stay in the gradient even when it also hit the token cap;
    # never classify it as overlong/truncated.
    if rb.loop_detected:
        return False
    if rb.unclosed_think:
        if mask_unclosed_think:
            return True
        # Training path (mask_unclosed_think=False): an unclosed <think> keeps
        # its penalty even if it also reached max_new_tokens.
        return False
    if (
        max_new_tokens is not None
        and int(max_new_tokens) > 0
        and len(comp_ids) >= int(max_new_tokens)
    ):
        # Hit the generation cap: only a confirmed stop token proves a clean finish.
        if stop_ids and comp_ids and comp_ids[-1] in stop_ids:
            return False
        return True
    return False


def collect_dynamic_rollout_groups(
    pool: VerifiablePromptPool,
    *,
    n_slots: int,
    max_resample_attempts: int = 4,
    step_frac: Optional[float] = None,
    generate_fn,
    score_fn,
    zero_var_tol: float = 1e-6,
    mask_overlong: bool = False,
    mask_unclosed_think: bool = True,
    max_new_tokens: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    stop_ids: Optional[set[int]] = None,
    score_error_penalty: Optional[float] = None,
    loop_cost_coef: float = 0.0,
    tier_weight_mod: Optional[Callable[[tuple[float, float, float]], tuple[float, float, float]]] = None,
    key_weight_fn: Optional[Callable[..., float]] = None,
    prompt_weight_fn: Optional[Callable[..., float]] = None,
) -> dict[str, Any]:
    """DAPO dynamic sampling with a CORRECTNESS-SPREAD group filter (v3.1).

    A group is accepted iff it has genuine correctness spread:
    `0 < n_correct < G` (or >= 2 distinct correctness outcomes). Shaped-reward
    variance (format-only all-wrong groups, loop-vs-format spread, loop-cost shifts)
    is NOT used for filtering, so BBH chance groups and all-wrong format groups are
    not farmed. Overlong rollouts are excluded from group stats/loss when
    `mask_overlong` is true; `mask_unclosed_think` follows the same legacy contract.

    Loop-cost (RL-4): rewards stored in `effective_groups` are RAW `rb.total` values
    used for the DAPO filter and raw-reward advantages. Zero-mean loop-cost shaping
    among rollouts with `correct_reward > 0` is returned separately in
    `effective_group_loop_adjustments` and added AFTER raw advantages are computed,
    so a fixed-r constant shift cancels exactly and correctness margin is preserved.

    Curriculum: bandit observations are keyed by the ACTUAL prompt metadata
    `(kind, family, tier, source, eval_task)` of each attempt (aggregated per
    key across resamples), never locked to resample round 0's slot metadata, so
    a resampled prompt of another family/tier cannot be misattributed.
    `key_weight_fn` is forwarded to the prompt pool (JSONL and synthetic prompts
    route through the same weights).
    """
    effective_groups: list[
        tuple[GRPOPrompt, list[int], list[list[int]], list[RewardBreakdown], list[float]]
    ] = []
    effective_group_old_logprobs: list[Optional[list[Optional[torch.Tensor]]]] = []
    effective_group_num_loops: list[Optional[list[Optional[int]]]] = []
    effective_group_loop_adjustments: list[list[float]] = []
    all_rewards: list[float] = []
    generated_reward_sum = 0.0
    zero_var_skipped = 0
    discarded_groups = 0
    total_resample_attempts = 0
    discarded_comp_tokens = 0
    discarded_correct = 0
    discarded_rollouts = 0
    total_comp_tokens = 0
    n_correct = 0
    n_fmt = 0
    n_loop = 0
    n_unclosed = 0
    n_generated = 0
    n_generated_correct = 0
    n_generated_unclosed = 0
    overlong_excluded_rollouts = 0
    overlong_excluded_groups = 0
    zero_truncated_rollouts = 0
    zero_truncated_groups = 0
    accepted_family_hist: dict[str, int] = {}
    discarded_prompts: list[GRPOPrompt] = []

    n_slot_ids = max(0, int(n_slots))
    pending_slot_ids = list(range(n_slot_ids))
    # Observed pass counts keyed on the actual prompt's metadata per attempt.
    obs_correct: dict[tuple[str, str, int, str, str], float] = {}
    obs_total: dict[tuple[str, str, int, str, str], float] = {}
    obs_first_slot: dict[tuple[str, str, int, str, str], int] = {}
    obs_order: list[tuple[str, str, int, str, str]] = []
    prompt_weight = key_weight_fn or prompt_weight_fn

    def _sample_prompts(pending: int) -> list[GRPOPrompt]:
        kw: dict[str, Any] = {"step_frac": step_frac}
        try:
            params = inspect.signature(pool.sample).parameters
            has_var = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            params = {}
            has_var = False
        if tier_weight_mod is not None and (has_var or "tier_weight_mod" in params):
            kw["tier_weight_mod"] = tier_weight_mod
        if prompt_weight is not None and (has_var or "key_weight_fn" in params):
            kw["key_weight_fn"] = prompt_weight
        return pool.sample(pending, **kw)

    pending = len(pending_slot_ids)
    total_rounds = 1 + max(0, int(max_resample_attempts))
    for round_idx in range(total_rounds):
        if pending <= 0:
            break
        if round_idx > 0:
            total_resample_attempts += pending
        prompts = _sample_prompts(pending)
        gen_out = generate_fn(prompts)
        grouped_caps = None
        if len(gen_out) == 5:
            (
                prompt_id_list,
                grouped_comps,
                grouped_old_lps,
                grouped_rs,
                grouped_caps,
            ) = gen_out
        elif len(gen_out) == 4:
            prompt_id_list, grouped_comps, grouped_old_lps, grouped_rs = gen_out
        elif len(gen_out) == 3:
            prompt_id_list, grouped_comps, grouped_old_lps = gen_out
            grouped_rs = None
        else:
            prompt_id_list, grouped_comps = gen_out
            grouped_old_lps = None
            grouped_rs = None

        next_slot_ids: list[int] = []
        for local_idx, (pr, p_ids, comps) in enumerate(zip(prompts, prompt_id_list, grouped_comps)):
            slot_id = pending_slot_ids[local_idx] if local_idx < len(pending_slot_ids) else local_idx
            # Score ALL generated rollouts first so unfiltered accuracy covers every
            # rollout (accepted + discarded + overlong-excluded).
            scored_rbs: list[RewardBreakdown] = []
            for comp_ids in comps:
                try:
                    rb = score_fn(pr, comp_ids)
                except Exception as exc:
                    warnings.warn(
                        f"[grpo] score_fn raised {type(exc).__name__} ({exc}); "
                        f"assigning penalty reward {score_error_penalty}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    rb = _penalty_reward_breakdown(score_error_penalty)
                scored_rbs.append(rb)
                n_generated += 1
                n_generated_correct += int(rb.correct)
                n_generated_unclosed += int(rb.unclosed_think)
                generated_reward_sum += float(rb.total)

            # Record bandit observations under the ACTUAL prompt metadata of this
            # attempt (fixes cross-family/tier misattribution when a slot is
            # resampled with a different prompt under DAPO).
            obs_key = (
                str(getattr(pr, "kind", "synth") or "synth"),
                str(getattr(pr, "family", "") or ""),
                int(getattr(pr, "tier", 2) or 2),
                str(getattr(pr, "source", "") or ""),
                str(getattr(pr, "eval_task", "") or ""),
            )
            if obs_key not in obs_correct:
                obs_order.append(obs_key)
                obs_correct[obs_key] = 0.0
                obs_total[obs_key] = 0.0
                obs_first_slot[obs_key] = int(slot_id)
            obs_correct[obs_key] += sum(int(rb.correct) for rb in scored_rbs)
            obs_total[obs_key] += float(len(scored_rbs))

            g_old_lps = grouped_old_lps[local_idx] if grouped_old_lps is not None else None
            g_rs = grouped_rs[local_idx] if grouped_rs is not None else None
            g_caps = (
                grouped_caps[local_idx]
                if (grouped_caps is not None and local_idx < len(grouped_caps))
                else None
            )
            kept_comps: list[list[int]] = []
            kept_rbs: list[RewardBreakdown] = []
            kept_rewards: list[float] = []
            kept_old_lps: list[Optional[torch.Tensor]] = []
            kept_rs: list[Optional[int]] = []
            n_group_overlong = 0
            eff_max_new = max_new_tokens
            seq_truncated_to_zero = False
            if max_new_tokens is not None and max_seq_len is not None and int(max_seq_len) > 0:
                eff_max_new = min(int(max_new_tokens), max(0, int(max_seq_len) - len(p_ids)))
                seq_truncated_to_zero = int(max_new_tokens) > 0 and eff_max_new == 0
            for c_i, (comp_ids, rb) in enumerate(zip(comps, scored_rbs)):
                if g_caps is not None and c_i < len(g_caps):
                    row_cap: Optional[int] = int(g_caps[c_i])
                elif eff_max_new is not None:
                    row_cap = int(eff_max_new)
                else:
                    row_cap = None
                if row_cap is not None and max_new_tokens is not None and max_seq_len is not None:
                    row_cap = min(
                        int(row_cap), max(0, int(max_seq_len) - len(p_ids))
                    )
                row_truncated_zero = (
                    row_cap is not None
                    and row_cap <= 0
                    and max_new_tokens is not None
                    and int(max_new_tokens) > 0
                )
                if row_truncated_zero:
                    zero_truncated_rollouts += 1
                if (
                    mask_overlong
                    and not rb.loop_detected
                    and not (rb.unclosed_think and not mask_unclosed_think)
                    and (
                    seq_truncated_to_zero
                    or row_truncated_zero
                    or is_overlong_rollout(
                        comp_ids,
                        rb,
                        max_new_tokens=row_cap,
                        stop_ids=stop_ids,
                        mask_unclosed_think=mask_unclosed_think,
                    )
                    )
                ):
                    n_group_overlong += 1
                    continue
                r_i = g_rs[c_i] if (g_rs is not None and c_i < len(g_rs)) else None
                kept_comps.append(comp_ids)
                kept_rbs.append(rb)
                # RAW rewards only: filtering and raw advantages use these.
                kept_rewards.append(float(rb.total))
                kept_old_lps.append(
                    g_old_lps[c_i] if (g_old_lps is not None and c_i < len(g_old_lps)) else None
                )
                kept_rs.append(r_i)
            overlong_excluded_rollouts += n_group_overlong

            group_comp_tokens = sum(len(c) for c in kept_comps)
            group_correct = sum(int(rb.correct) for rb in kept_rbs)
            group_fmt = sum(int(rb.format_ok) for rb in kept_rbs)
            group_loop = sum(int(rb.loop_detected) for rb in kept_rbs)
            group_unclosed = sum(int(rb.unclosed_think) for rb in kept_rbs)

            discarded = False
            if not kept_rbs:
                overlong_excluded_groups += 1
                if seq_truncated_to_zero:
                    zero_truncated_groups += 1
                zero_var_skipped += 1
                discarded = True
            else:
                n_kept = len(kept_rbs)
                # Reward-spread DAPO filter: accept only groups whose raw rewards
                # have non-zero spread. This rejects zero-variance looping groups
                # (e.g. [loop_correct, loop_wrong] -> rewards [-0.6, -0.6]) and
                # accepts clean-vs-looping groups ([clean_correct, loop_correct]
                # -> rewards [1.1, -0.6]) and shaped-reward groups.
                has_spread = not is_zero_variance_group(
                    kept_rewards, tol=zero_var_tol
                )
                if not has_spread:
                    zero_var_skipped += 1
                    discarded = True
            if discarded:
                discarded_groups += 1
                discarded_comp_tokens += sum(len(c) for c in comps)
                discarded_correct += sum(int(rb.correct) for rb in scored_rbs)
                discarded_rollouts += len(comps)
                next_slot_ids.append(slot_id)
                discarded_prompts.append(pr)
            else:
                total_comp_tokens += group_comp_tokens
                all_rewards.extend(kept_rewards)
                n_correct += group_correct
                n_fmt += group_fmt
                n_loop += group_loop
                n_unclosed += group_unclosed
                effective_groups.append((pr, p_ids, kept_comps, kept_rbs, kept_rewards))
                accepted_family_hist[str(pr.family)] = (
                    accepted_family_hist.get(str(pr.family), 0) + 1
                )
                effective_group_old_logprobs.append(
                    kept_old_lps if grouped_old_lps is not None else None
                )
                effective_group_num_loops.append(
                    kept_rs if grouped_rs is not None else None
                )
                effective_group_loop_adjustments.append(
                    compute_loop_cost_adjustments(
                        [bool(rb.correct) for rb in kept_rbs],
                        kept_rs if grouped_rs is not None else None,
                        loop_cost_coef,
                        correct_rewards=[float(rb.correct_reward) for rb in kept_rbs],
                    )
                )
        pending_slot_ids = next_slot_ids
        pending = len(pending_slot_ids)

    group_pass_records: list[tuple[str, int, float]] = []
    bandit_records: list[dict[str, Any]] = []
    for obs_key in obs_order:
        total = obs_total.get(obs_key, 0.0)
        if total <= 0.0:
            continue
        correct = obs_correct.get(obs_key, 0.0)
        rate = correct / total
        kind, family, tier, source, eval_task = obs_key
        group_pass_records.append((family, tier, rate))
        bandit_records.append(
            {
                "slot": int(obs_first_slot.get(obs_key, -1)),
                "kind": kind,
                "family": family,
                "tier": int(tier),
                "source": source,
                "eval_task": eval_task,
                "n_correct": float(correct),
                "n_total": float(total),
                "pass_rate": float(rate),
            }
        )

    return {
        "effective_groups": effective_groups,
        "effective_group_old_logprobs": effective_group_old_logprobs,
        "effective_group_num_loops": effective_group_num_loops,
        "effective_group_loop_adjustments": effective_group_loop_adjustments,
        "group_pass_records": group_pass_records,
        "bandit_records": bandit_records,
        "discarded_prompts": discarded_prompts,
        "generated_reward_sum": generated_reward_sum,
        "zero_var_skipped": zero_var_skipped,
        "discarded_groups": discarded_groups,
        "total_resample_attempts": total_resample_attempts,
        "discarded_comp_tokens": discarded_comp_tokens,
        "discarded_correct": discarded_correct,
        "discarded_rollouts": discarded_rollouts,
        "all_rewards": all_rewards,
        "total_comp_tokens": total_comp_tokens,
        "n_correct": n_correct,
        "n_fmt": n_fmt,
        "n_loop": n_loop,
        "n_unclosed": n_unclosed,
        "n_generated": n_generated,
        "n_generated_correct": n_generated_correct,
        "n_generated_unclosed": n_generated_unclosed,
        "overlong_excluded_rollouts": overlong_excluded_rollouts,
        "overlong_excluded_groups": overlong_excluded_groups,
        "zero_truncated_rollouts": zero_truncated_rollouts,
        "zero_truncated_groups": zero_truncated_groups,
        "accepted_family_hist": accepted_family_hist,
    }


def accumulate_grpo_microbatch_grads(
    model: nn.Module,
    cached_rollouts: list[tuple],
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
    temperature: float = 1.0,
    ratio_mode: str = "token",
    cispo_clip_low: Optional[float] = None,
    use_fused_logprob: str = "auto",
    log_ratio_clamp: float = 5.0,
    dual_clip: Optional[float] = 3.0,
    kl_clamp_low: float = -4.0,
    kl_clamp_high: float = 2.0,
    entropy_coef: float = 0.0,
    return_entropy: bool = False,
) -> tuple[float, ...]:
    """Microbatched logprob forward + backward gradient accumulation honoring `rollout_micro_batch`.

    Sorts rollouts by total sequence length ascending to minimize right-padding, runs ONE
    batched forward per micro-batch of size `rollout_micro_batch`, and calls `.backward()`
    immediately per micro-batch so peak VRAM scales with `rollout_micro_batch` while
    producing mathematically identical accumulated gradients across any micro-batch size.

    RL-4 (mixed-r groups): items may be 5-tuples `(p_ids, comp_ids, adv, old_lp, ref_lp)`
    (legacy; every rollout uses the shared `num_loops`) or 6-tuples with a per-rollout
    loop depth appended `(..., r_i)`. Each rollout's `new_logp` forward runs at its own
    `r_i` (falling back to `num_loops` when `r_i` is None), preserving exact old/new
    logp parity per rollout; micro-batches are grouped by effective loop depth because
    one batched forward takes a single `num_loops`. Gradient accumulation remains
    order-independent (per-item losses scaled by `1/denom` and summed).
    """
    if not cached_rollouts or denom <= 0.0:
        return (0.0, 0.0, 0.0, 0.0) if return_entropy else (0.0, 0.0, 0.0)

    mb_size = max(1, int(rollout_micro_batch))
    # Stats accumulate on-device in float64 (fp32 -> fp64 widening is exact and the
    # sequential fp64 adds/divs match Python float accumulation bit-for-bit) and sync
    # to host once at return, instead of one blocking .item() per item per micro-batch.
    ep_loss_t: Optional[torch.Tensor] = None
    ep_kl_t: Optional[torch.Tensor] = None
    ep_clip_t: Optional[torch.Tensor] = None
    ent_sum_t: Optional[torch.Tensor] = None
    ent_count = 0.0
    n_items = float(len(cached_rollouts))
    use_scaler = scaler is not None and scaler.is_enabled()
    want_entropy = bool(return_entropy or entropy_coef != 0.0)

    # Normalize legacy 5-tuples to 6-tuples with r_i = None (shared num_loops).
    normalized: list[tuple] = [
        tuple(item) + (None,) if len(item) == 5 else tuple(item) for item in cached_rollouts
    ]
    total_active_tokens = float(
        sum(len(item[1]) for item in normalized if len(item) > 1)
    )

    def _eff_r(item: tuple) -> Optional[int]:
        r_i = item[5] if len(item) > 5 else None
        return r_i if r_i is not None else num_loops

    # Order by total sequence length so right-padding inside each micro-batch is minimal.
    ordered = (
        sorted(normalized, key=lambda item: len(item[0]) + len(item[1]))
        if mb_size > 1 and len(normalized) > 1
        else normalized
    )
    # Group by effective loop depth (stable: preserves the length ordering above);
    # a single batched forward can only run one `num_loops`.
    by_loops: dict[Optional[int], list[tuple]] = {}
    for item in ordered:
        by_loops.setdefault(_eff_r(item), []).append(item)

    for r_group, group_items in by_loops.items():
        for start in range(0, len(group_items), mb_size):
            chunk = group_items[start : start + mb_size]
            if len(chunk) == 1:
                p_ids, comp_ids, adv, old_lp, ref_lp = chunk[0][:5]
                if want_entropy:
                    lp0, ent0 = compute_completion_logprobs(
                        model,
                        p_ids,
                        comp_ids,
                        num_loops=r_group,
                        device=device,
                        autocast_ctx=autocast_ctx,
                        logprob_chunk_size=logprob_chunk_size,
                        temperature=temperature,
                        use_fused_logprob=use_fused_logprob,
                        return_entropy=True,
                    )
                    new_lps = [lp0]
                    new_ents: Optional[list[torch.Tensor]] = [ent0]
                else:
                    new_lps = [
                        compute_completion_logprobs(
                            model,
                            p_ids,
                            comp_ids,
                            num_loops=r_group,
                            device=device,
                            autocast_ctx=autocast_ctx,
                            logprob_chunk_size=logprob_chunk_size,
                            temperature=temperature,
                            use_fused_logprob=use_fused_logprob,
                        )
                    ]
                    new_ents = None
            else:
                if want_entropy:
                    new_lps, new_ents = compute_completion_logprobs_batch(
                        model,
                        [c[0] for c in chunk],
                        [c[1] for c in chunk],
                        num_loops=r_group,
                        device=device,
                        autocast_ctx=autocast_ctx,
                        logprob_chunk_size=logprob_chunk_size,
                        temperature=temperature,
                        use_fused_logprob=use_fused_logprob,
                        return_entropy=True,
                    )
                else:
                    new_lps = compute_completion_logprobs_batch(
                        model,
                        [c[0] for c in chunk],
                        [c[1] for c in chunk],
                        num_loops=r_group,
                        device=device,
                        autocast_ctx=autocast_ctx,
                        logprob_chunk_size=logprob_chunk_size,
                        temperature=temperature,
                        use_fused_logprob=use_fused_logprob,
                    )
                    new_ents = None

            mb_loss: Optional[torch.Tensor] = None
            for item_i, (item, new_lp) in enumerate(zip(chunk, new_lps)):
                _, _, adv, old_lp, ref_lp = item[:5]
                ent_i = (
                    new_ents[item_i]
                    if (new_ents is not None and item_i < len(new_ents))
                    else None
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
                    ratio_mode=ratio_mode,
                    cispo_clip_low=cispo_clip_low,
                    log_ratio_clamp=log_ratio_clamp,
                    dual_clip=dual_clip,
                    kl_clamp_low=kl_clamp_low,
                    kl_clamp_high=kl_clamp_high,
                    token_denom=total_active_tokens if loss_norm == "token_level" else None,
                    entropy=ent_i if entropy_coef != 0.0 else None,
                    entropy_coef=entropy_coef,
                )
                if loss_norm == "token_level":
                    scaled = item_loss
                    loss_term = item_loss.detach().to(torch.float64)
                else:
                    scaled = item_loss / denom
                    loss_term = item_loss.detach().to(torch.float64) / denom
                mb_loss = scaled if mb_loss is None else (mb_loss + scaled)
                kl_term = item_kl.detach().to(torch.float64) / n_items
                clip_term = item_clip.detach().to(torch.float64) / n_items
                ep_loss_t = loss_term if ep_loss_t is None else (ep_loss_t + loss_term)
                ep_kl_t = kl_term if ep_kl_t is None else (ep_kl_t + kl_term)
                ep_clip_t = clip_term if ep_clip_t is None else (ep_clip_t + clip_term)
                if ent_i is not None:
                    ent_sum_t = (
                        ent_i.detach().to(torch.float64).sum()
                        if ent_sum_t is None
                        else (ent_sum_t + ent_i.detach().to(torch.float64).sum())
                    )
                    ent_count += float(ent_i.numel())

            if mb_loss is not None:
                if use_scaler:
                    assert scaler is not None
                    scaler.scale(mb_loss).backward()
                else:
                    mb_loss.backward()

    # Single host sync for all accumulated stats (A5/P2-11).
    if ep_loss_t is None and ep_kl_t is None and ep_clip_t is None:
        return (0.0, 0.0, 0.0, 0.0) if return_entropy else (0.0, 0.0, 0.0)
    z = torch.zeros((), dtype=torch.float64, device=device)
    ep_loss, ep_kl, ep_clip, ent_sum = torch.stack(
        (
            ep_loss_t if ep_loss_t is not None else z,
            ep_kl_t if ep_kl_t is not None else z,
            ep_clip_t if ep_clip_t is not None else z,
            ent_sum_t if ent_sum_t is not None else z,
        )
    ).tolist()
    mean_entropy = float(ent_sum) / ent_count if ent_count > 0 else 0.0
    if return_entropy:
        return float(ep_loss), float(ep_kl), float(ep_clip), mean_entropy
    return float(ep_loss), float(ep_kl), float(ep_clip)


# ---------------------------------------------------------------------------
# Memory-efficient frozen reference policy
# ---------------------------------------------------------------------------


def _extend_loop_slots_on_model(
    model: nn.Module, cfg_obj: ModelConfig, prev_max_trained: int, target_max: int
) -> None:
    """Copy the last trained loop slot into new slots up to `target_max`."""
    if not getattr(cfg_obj, "is_looped", False):
        return
    if prev_max_trained < 1 or target_max <= prev_max_trained:
        cfg_obj.max_trained_loops = max(
            getattr(cfg_obj, "max_trained_loops", 0), min(target_max, int(cfg_obj.max_loops))
        )
        return
    loop_step_emb = getattr(model, "loop_step_emb", None)
    loop_attn_scales = getattr(model, "loop_attn_scales", None)
    loop_ffn_scales = getattr(model, "loop_ffn_scales", None)
    v_res_lambdas = getattr(model, "v_res_lambdas", None)
    engram_core_gate = getattr(model, "engram_core_gate", None)
    loop_gate_bias = (
        getattr(engram_core_gate, "loop_gate_bias", None)
        if engram_core_gate is not None
        else None
    )
    loop_gate_temp = (
        getattr(engram_core_gate, "loop_gate_temp", None)
        if engram_core_gate is not None
        else None
    )
    with torch.no_grad():
        src_idx = prev_max_trained - 1
        for slot in range(prev_max_trained, min(target_max, int(cfg_obj.max_loops))):
            for tensor in (
                loop_step_emb.weight if loop_step_emb is not None else None,
                loop_attn_scales,
                loop_ffn_scales,
                v_res_lambdas,
                loop_gate_bias,
                loop_gate_temp,
            ):
                if (
                    tensor is not None
                    and src_idx < tensor.shape[0]
                    and slot < tensor.shape[0]
                ):
                    tensor[slot].copy_(tensor[src_idx])
    cfg_obj.max_trained_loops = max(
        getattr(cfg_obj, "max_trained_loops", 0), min(target_max, int(cfg_obj.max_loops))
    )
    if hasattr(model, "cfg") and getattr(model, "cfg", None) is not None:
        model.cfg.max_trained_loops = cfg_obj.max_trained_loops


def build_frozen_ref_model(
    policy_model: nn.Module,
    cfg: ModelConfig,
    *,
    device: torch.device,
    ref_dtype: torch.dtype = torch.float32,
    share_engram: bool = False,
) -> nn.Module:
    """Create a frozen FP32 inference-only reference copy without extra optimizer states.

    Weights are kept in FP32 (so autocast handles mixed-precision matmuls without permanently
    quantizing reference weights/norms to BF16/FP16). Never aliases `policy_model.engram_table`
    onto `ref_model` so mutable module state (`training`, dropout, EMA buffers) remains strictly
    isolated from policy training (P0-14).
    """
    _ = (ref_dtype, share_engram)  # kept for backward-compatible signature; never alias mutable engram_table
    raw_policy = unwrap_model(policy_model)
    ref_cfg = copy.deepcopy(cfg)
    ref_cfg.engram_dropout = 0.0
    ref_model = build_model(ref_cfg, load_canon_from_tokenizer=False)
    _load_model_state_dict_v5_compat(ref_model, raw_policy.state_dict())

    ref_model.set_grad_checkpointing("none")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_eng = getattr(ref_model, "engram_table", None)
    if ref_eng is not None and hasattr(ref_eng, "set_ema_update_active"):
        ref_eng.set_ema_update_active(False)

    ref_model.to(device=device, dtype=torch.float32)
    return ref_model


# ---------------------------------------------------------------------------
# Chat anchor (anti mode-collapse mixing)
# ---------------------------------------------------------------------------


def load_chat_anchor_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load general-chat anchor rows from JSONL.

    Accepts ChatML `messages` rows (the final assistant turn is the completion,
    everything before it is the prompt) and rows with explicit `prompt` plus
    `completion`/`response`/`answer` fields. Rows with no derivable
    prompt/completion pair are skipped.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            messages = rec.get("messages")
            if isinstance(messages, list) and messages:
                turns = [
                    (str(m.get("role", "")), str(m.get("content", "")))
                    for m in messages
                    if isinstance(m, dict)
                ]
                asst_idx = [
                    i for i, (r, c) in enumerate(turns) if r == "assistant" and c.strip()
                ]
                if not asst_idx:
                    continue
                last = asst_idx[-1]
                prompt_msgs = [
                    {"role": r, "content": c} for r, c in turns[:last] if r and c.strip()
                ]
                completion = turns[last][1].strip()
                if not prompt_msgs or not completion:
                    continue
                rows.append({"messages": prompt_msgs, "completion": completion})
                continue
            # Stage 3a/3b replay rows: MC replay stores raw_prompt/raw_completion,
            # raw-text replay stores raw_text (no ChatML wrappers). Both are valid
            # anti-mode-collapse anchors and must not be silently dropped.
            raw_prompt = rec.get("raw_prompt")
            raw_completion = rec.get("raw_completion")
            if raw_prompt is not None and raw_completion is not None:
                rp = str(raw_prompt)
                rc = str(raw_completion).strip()
                if rc:
                    rows.append({"prompt": rp, "completion": rc})
                continue
            raw_text = rec.get("raw_text")
            if raw_text is None and "text" in rec and not rec.get("messages"):
                raw_text = rec.get("text")
            if raw_text is not None:
                rt = str(raw_text)
                if rt.strip():
                    rows.append({"raw_text": rt, "completion": rt.strip()})
                continue
            prompt_text = str(rec.get("prompt", "") or "").strip()
            completion = str(
                rec.get("completion", rec.get("response", rec.get("answer", ""))) or ""
            ).strip()
            if prompt_text and completion:
                rows.append({"prompt": prompt_text, "completion": completion})
    return rows


def tokenize_chat_anchor_rows(
    rows: list[dict[str, Any]],
    tokenizer,
    *,
    max_prompt_len: int,
    max_completion_len: int = 512,
) -> list[tuple[list[int], list[int]]]:
    """Tokenize anchor rows into `(prompt_ids, completion_ids)` pairs.

    ChatML `messages` rows are formatted with `chat.format_chat_prompt_ids` so the
    anchor distribution exactly matches chat.py / train_sft.py formatting; the
    completion is the assistant content followed by `<|im_end|>`. Plain
    `prompt`/`completion` rows are encoded directly (prompt tail-kept on overflow).
    """
    im_end = chat_mod.resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    eot_id = chat_mod.resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID)
    out: list[tuple[list[int], list[int]]] = []
    for row in rows:
        completion = str(row.get("completion", ""))
        raw_text_val = row.get("raw_text")
        if not completion.strip() and not (
            raw_text_val is not None and str(raw_text_val).strip()
        ):
            continue
        if raw_text_val is not None and str(raw_text_val).strip():
            # Unconditional raw-text replay anchor: condition on the EOT/BOS token
            # and supervise the raw text tokens (including a trailing EOT if present).
            raw_text = str(raw_text_val)
            prompt_ids = [int(eot_id)]
            comp_ids = tokenizer.encode(raw_text, add_special_tokens=False)
            if not comp_ids and completion.strip():
                comp_ids = tokenizer.encode(completion, add_special_tokens=False)
        elif isinstance(row.get("messages"), list):
            prompt_ids = chat_mod.format_chat_prompt_ids(
                tokenizer,
                row["messages"],
                raw=False,
                system_prompt=None,
                max_prompt_len=max_prompt_len,
            )
            comp_ids = tokenizer.encode(completion, add_special_tokens=False) + [im_end]
        else:
            prompt_ids = tokenizer.encode(str(row.get("prompt", "")), add_special_tokens=False)
            if len(prompt_ids) > max_prompt_len:
                prompt_ids = prompt_ids[-max_prompt_len:]
            comp_ids = tokenizer.encode(completion, add_special_tokens=False)
        if max_completion_len > 0 and len(comp_ids) > max_completion_len:
            # P2-10: preserve the closing <|im_end|> when truncating at the cap so
            # the anchor target actually teaches termination.
            tail_stop = comp_ids[-1] if comp_ids[-1] in (im_end, eot_id) else None
            comp_ids = comp_ids[:max_completion_len]
            if tail_stop is not None and comp_ids:
                comp_ids[-1] = tail_stop
        if prompt_ids and comp_ids:
            out.append((prompt_ids, comp_ids))
    return out


def sample_chat_anchor_batch(
    items: list[tuple[list[int], list[int]]], n: int, rng: random.Random
) -> list[tuple[list[int], list[int]]]:
    """Draw up to `n` anchor rows (with replacement when the pool is smaller)."""
    if not items or n <= 0:
        return []
    if len(items) >= n:
        return rng.sample(items, n)
    return [items[rng.randrange(len(items))] for _ in range(n)]


def chat_anchor_token_loss(
    policy_logp: torch.Tensor, ref_logp: Optional[torch.Tensor], mode: str
) -> torch.Tensor:
    """Per-token chat-anchor loss.

    mode "sft": teacher-forced NLL `-policy_logp` (chat replay).
    mode "kl": genuine forward KL `KL(p_ref || p_pol)` on full-vocab logits
        (`policy_logp`/`ref_logp` of shape `(N, V)`), or a bounded one-sided
        token-level penalty for legacy 1-D observed-token logprob inputs.
        Off-policy Schulman k3 is NOT valid on fixed anchor tokens: its gradient
        wrt `log pi(y)` is `1 - pi_ref/pi_pol`, which is positive whenever the
        policy already assigns more mass than the reference to a gold chat token
        (anti-SFT push) and explodes as `exp(ref - pol)`. Forward KL has bounded
        logit gradients (`q - p`, in [-1, 1]) and no exponential spike.
    """
    if mode == "sft":
        return -policy_logp.float()
    if mode == "kl":
        if ref_logp is None:
            raise ValueError("chat-anchor mode 'kl' requires ref_logp")
        if policy_logp.ndim >= 2 and ref_logp.ndim >= 2:
            if policy_logp.shape != ref_logp.shape:
                raise ValueError(
                    "chat-anchor forward KL requires matching logits shapes, got "
                    f"{tuple(policy_logp.shape)} vs {tuple(ref_logp.shape)}"
                )
            pol_logp = F.log_softmax(policy_logp.float(), dim=-1)
            ref_logp_f = F.log_softmax(ref_logp.detach().float(), dim=-1)
            return (ref_logp_f.exp() * (ref_logp_f - pol_logp)).sum(dim=-1)
        # Legacy 1-D observed-token logprob compatibility (e.g. unit tests that pass
        # scalar token logprobs): bounded one-sided penalty. It is zero whenever
        # policy >= ref (never pushes an already-higher gold token down) and grows
        # at most linearly instead of exp(ref - pol).
        diff = ref_logp.detach().float() - policy_logp.float()
        return torch.clamp(diff, min=0.0)
    raise ValueError(f"Unknown chat-anchor mode {mode!r} (expected 'kl' or 'sft')")


def _supports_chat_anchor_forward_kl(model: nn.Module, ref_model: Optional[nn.Module]) -> bool:
    """True when both models expose the final-hidden + projection path for KL."""
    if ref_model is None:
        return False
    _supports_normed_h = "final_normed_hidden" in getattr(
        ModelOutput, "__dataclass_fields__", {}
    )
    for m in (model, ref_model):
        try:
            raw = unwrap_model(m)
        except Exception:
            return False
        if not isinstance(raw, nn.Module):
            return False
        if not callable(getattr(raw, "_project_logits_from_emb", None)):
            return False
        if "return_final_hidden" not in _forward_param_names(raw):
            return False
        if getattr(raw, "head_shortlist", None) is not None and not (
            _supports_normed_h and _project_logits_supports_normed_h(raw)
        ):
            return False
    return True


def _project_chat_anchor_logits(
    raw_model: nn.Module,
    w_h2_shared: Optional[torch.Tensor],
    h_slice: torch.Tensor,
    q_slice: Optional[torch.Tensor],
    n_slice: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project hidden states to float32 full-vocab logits (Quad-RBF + TieredQuadHead aware)."""
    if w_h2_shared is not None and q_slice is not None:
        logits = _project_logits_compat(raw_model, h_slice, None, normed_h=n_slice)
        c_det = raw_model._bounded_c_det(logits.dtype)
        logits = logits + c_det * F.linear(q_slice, w_h2_shared)
    else:
        logits = _project_logits_compat(raw_model, h_slice, q_slice, normed_h=n_slice)
    return logits.float()


def _compute_chat_anchor_forward_kl_items(
    model: nn.Module,
    ref_model: nn.Module,
    items: list[tuple[list[int], list[int]]],
    *,
    num_loops: Optional[int],
    device: torch.device,
    ref_device: torch.device,
    autocast_ctx,
    ref_autocast_ctx,
    logprob_chunk_size: int,
    temperature: float,
) -> list[Optional[torch.Tensor]]:
    """Per-item per-token full-vocab forward KL `KL(p_ref || p_pol)`.

    Hidden states are forwarded once per model; vocab projection is chunked over
    completion positions (memory bounded) and wrapped in non-reentrant activation
    checkpointing so the `[chunk, V]` logits are recomputed during backward instead
    of retained for the whole completion.
    """
    pol_raw = unwrap_model(model)
    ref_raw = unwrap_model(ref_model)
    pol_supports_loops = "num_loops" in _forward_param_names(pol_raw)
    ref_supports_loops = "num_loops" in _forward_param_names(ref_raw)
    pol_has_shortlist = getattr(pol_raw, "head_shortlist", None) is not None
    ref_has_shortlist = getattr(ref_raw, "head_shortlist", None) is not None
    scale_temp = temperature > 0.0 and temperature != 1.0
    temp_f = float(temperature) if scale_temp else 1.0
    kl_chunk = max(1, min(int(logprob_chunk_size), 16))
    out: list[Optional[torch.Tensor]] = []

    for p_ids, c_ids in items:
        if not c_ids:
            out.append(None)
            continue
        full_ids = list(p_ids) + list(c_ids)
        p_len = len(p_ids)
        c_len = len(c_ids)

        x_pol = torch.tensor(full_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
        kw_pol: dict[str, Any] = {
            "return_logits": False,
            "return_final_hidden": True,
        }
        if pol_supports_loops and num_loops is not None:
            kw_pol["num_loops"] = num_loops
        with autocast_ctx():
            out_pol = model(x_pol, **kw_pol)
        h_pol = out_pol.final_hidden[0, p_len - 1 : p_len - 1 + c_len, :]
        q_full_pol = getattr(out_pol, "final_quad_hidden", None)
        q_pol = (
            q_full_pol[0, p_len - 1 : p_len - 1 + c_len, :]
            if q_full_pol is not None
            else None
        )
        # P1-03: gate n_pol/n_ref strictly on has_shortlist (no unused alloc or H2D copy).
        n_pol: Optional[torch.Tensor] = None
        if pol_has_shortlist:
            n_full_pol = getattr(out_pol, "final_normed_hidden", None)
            if n_full_pol is None:
                raise RuntimeError(
                    "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                )
            n_pol = n_full_pol[0, p_len - 1 : p_len - 1 + c_len, :]

        x_ref = torch.tensor(full_ids[:-1], dtype=torch.long, device=ref_device).unsqueeze(0)
        kw_ref: dict[str, Any] = {
            "return_logits": False,
            "return_final_hidden": True,
        }
        if ref_supports_loops and num_loops is not None:
            kw_ref["num_loops"] = num_loops
        with torch.no_grad():
            with ref_autocast_ctx():
                out_ref = ref_model(x_ref, **kw_ref)
            h_ref = out_ref.final_hidden[0, p_len - 1 : p_len - 1 + c_len, :]
            q_full_ref = getattr(out_ref, "final_quad_hidden", None)
            q_ref = (
                q_full_ref[0, p_len - 1 : p_len - 1 + c_len, :]
                if q_full_ref is not None
                else None
            )
            n_ref: Optional[torch.Tensor] = None
            if ref_has_shortlist:
                n_full_ref = getattr(out_ref, "final_normed_hidden", None)
                if n_full_ref is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                n_ref = n_full_ref[0, p_len - 1 : p_len - 1 + c_len, :]
            w_h2_ref = _hoisted_quad_weight_h2(ref_raw, q_ref)
        w_h2_pol = _hoisted_quad_weight_h2(pol_raw, q_pol)

        def _chunk_kl(
            hp: torch.Tensor,
            qp: Optional[torch.Tensor],
            np_: Optional[torch.Tensor],
            hr: torch.Tensor,
            qr: Optional[torch.Tensor],
            nr: Optional[torch.Tensor],
        ) -> torch.Tensor:
            with autocast_ctx():
                pol_logits = _project_chat_anchor_logits(
                    pol_raw, w_h2_pol, hp, qp, np_
                )
            if scale_temp:
                pol_logits = pol_logits / temp_f
            with torch.no_grad():
                hr_dev = hr.to(ref_device) if hr.device != ref_device else hr
                qr_dev = (
                    qr.to(ref_device)
                    if (qr is not None and qr.device != ref_device)
                    else qr
                )
                nr_dev = (
                    nr.to(ref_device)
                    if (nr is not None and nr.device != ref_device)
                    else nr
                )
                with ref_autocast_ctx():
                    ref_logits = _project_chat_anchor_logits(
                        ref_raw, w_h2_ref, hr_dev, qr_dev, nr_dev
                    )
                ref_logits = ref_logits.to(
                    device=pol_logits.device, dtype=torch.float32
                )
                if scale_temp:
                    ref_logits = ref_logits / temp_f
                ref_logp = F.log_softmax(ref_logits, dim=-1)
            pol_logp = F.log_softmax(pol_logits, dim=-1)
            return (ref_logp.exp() * (ref_logp - pol_logp)).sum(dim=-1)

        chunks: list[torch.Tensor] = []
        for start in range(0, c_len, kl_chunk):
            end = min(start + kl_chunk, c_len)
            hp = h_pol[start:end]
            qp = q_pol[start:end] if q_pol is not None else None
            np_ = n_pol[start:end] if n_pol is not None else None
            hr = h_ref[start:end]
            qr = q_ref[start:end] if q_ref is not None else None
            nr = n_ref[start:end] if n_ref is not None else None
            needs_grad = bool(
                torch.is_grad_enabled()
                and (
                    hp.requires_grad
                    or (qp is not None and qp.requires_grad)
                    or (np_ is not None and np_.requires_grad)
                )
            )
            if needs_grad:
                kl_c = torch.utils.checkpoint.checkpoint(
                    _chunk_kl, hp, qp, np_, hr, qr, nr, use_reentrant=False
                )
            else:
                kl_c = _chunk_kl(hp, qp, np_, hr, qr, nr)
            chunks.append(kl_c)
        out.append(torch.cat(chunks, dim=0))
    return out


def accumulate_chat_anchor_grads(
    model: nn.Module,
    ref_model: Optional[nn.Module],
    anchor_items: list[tuple[list[int], list[int]]],
    *,
    mode: str = "kl",
    weight: float = 0.25,
    num_loops: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    ref_device: Optional[torch.device] = None,
    autocast_ctx=nullcontext,
    logprob_chunk_size: int = 128,
    temperature: float = 1.0,
    scaler: Optional[torch.amp.GradScaler] = None,
    ref_logprob_cache: Optional[dict[tuple, torch.Tensor]] = None,
    max_new_tokens: Optional[int] = None,
    use_fused_logprob: str = "auto",
) -> tuple[float, float]:
    """Backward the weighted chat-anchor loss on one micro-batch.

    Gradients accumulate into the same `.grad` buffers as the GRPO micro-batches
    (call after `optimizer.zero_grad` and before `optimizer.step`). Returns
    `(mean_token_loss, mean_kl)` as floats for logging.

    For real models `mode="kl"` uses genuine full-vocab forward KL
    `KL(p_ref || p_pol)` computed from both models' final hidden states with
    chunked + checkpointed vocab projection. The legacy logprob path (and its
    `ref_logprob_cache`, keyed on `(prompt_ids, completion_ids, num_loops,
    temperature)`) is preserved for `mode="sft"` and lightweight mock models
    that do not expose `_project_logits_from_emb` / `return_final_hidden`.
    """
    items = [(p, c) for p, c in anchor_items if p and c]
    if not items or weight <= 0.0:
        return 0.0, 0.0
    if mode == "kl" and ref_model is None:
        raise ValueError("chat-anchor mode 'kl' requires a frozen reference model")
    prompt_ids_batch = [p for p, _ in items]
    comp_ids_batch = [c for _, c in items]
    use_forward_kl = mode == "kl" and _supports_chat_anchor_forward_kl(
        model, ref_model
    )
    tok_losses: list[Optional[torch.Tensor]]
    if use_forward_kl:
        assert ref_model is not None
        ref_dev = ref_device if ref_device is not None else device
        ref_ac = autocast_ctx if ref_dev.type == "cuda" else nullcontext
        tok_losses = _compute_chat_anchor_forward_kl_items(
            model,
            ref_model,
            items,
            num_loops=num_loops,
            device=device,
            ref_device=ref_dev,
            autocast_ctx=autocast_ctx,
            ref_autocast_ctx=ref_ac,
            logprob_chunk_size=logprob_chunk_size,
            temperature=temperature,
        )
    else:
        policy_lps = compute_completion_logprobs_batch(
            model,
            prompt_ids_batch,
            comp_ids_batch,
            num_loops=num_loops,
            device=device,
            autocast_ctx=autocast_ctx,
            logprob_chunk_size=logprob_chunk_size,
            temperature=temperature,
            use_fused_logprob=use_fused_logprob,
        )
        ref_lps: list[Optional[torch.Tensor]] = [None] * len(items)
        if mode == "kl":
            ref_dev = ref_device if ref_device is not None else device
            ref_ac = autocast_ctx if ref_dev.type == "cuda" else nullcontext
            if ref_logprob_cache is not None:
                keys = [(tuple(p), tuple(c), num_loops, float(temperature)) for p, c in items]
                missing_keys = list(dict.fromkeys(k for k in keys if k not in ref_logprob_cache))
                if missing_keys and len(ref_logprob_cache) < 8192:
                    with torch.no_grad():
                        missing_lps = compute_completion_logprobs_batch(
                            ref_model,
                            [list(k[0]) for k in missing_keys],
                            [list(k[1]) for k in missing_keys],
                            num_loops=num_loops,
                            device=ref_dev,
                            autocast_ctx=ref_ac,
                            logprob_chunk_size=logprob_chunk_size,
                            temperature=temperature,
                            use_fused_logprob=use_fused_logprob,
                        )
                    for k, lp in zip(missing_keys, missing_lps):
                        ref_logprob_cache[k] = lp.detach()
                ref_lps = [ref_logprob_cache.get(k) for k in keys]
                # Cache misses beyond the cap (or an uncacheable entry) fall back to a
                # fresh forward for exactly those rows so scoring never silently drops.
                miss_idx = [i for i, lp in enumerate(ref_lps) if lp is None]
                if miss_idx:
                    with torch.no_grad():
                        fresh = compute_completion_logprobs_batch(
                            ref_model,
                            [items[i][0] for i in miss_idx],
                            [items[i][1] for i in miss_idx],
                            num_loops=num_loops,
                            device=ref_dev,
                            autocast_ctx=ref_ac,
                            logprob_chunk_size=logprob_chunk_size,
                            temperature=temperature,
                            use_fused_logprob=use_fused_logprob,
                        )
                    for i, lp in zip(miss_idx, fresh):
                        ref_lps[i] = lp
            else:
                with torch.no_grad():
                    ref_lps = compute_completion_logprobs_batch(
                        ref_model,
                        prompt_ids_batch,
                        comp_ids_batch,
                        num_loops=num_loops,
                        device=ref_dev,
                        autocast_ctx=ref_ac,
                        logprob_chunk_size=logprob_chunk_size,
                        temperature=temperature,
                        use_fused_logprob=use_fused_logprob,
                    )
        tok_losses = []
        for pol_lp, ref_lp in zip(policy_lps, ref_lps):
            if pol_lp is None or pol_lp.numel() == 0:
                tok_losses.append(None)
                continue
            if ref_lp is not None and ref_lp.device != pol_lp.device:
                ref_lp = ref_lp.to(pol_lp.device)
            tok_losses.append(chat_anchor_token_loss(pol_lp, ref_lp, mode))
    use_scaler = scaler is not None and scaler.is_enabled()
    total_loss: Optional[torch.Tensor] = None
    n_items = 0
    # Logging stats accumulate on-device in float64 (exact widening + sequential fp64
    # adds match the old per-item .item() accumulation bit-for-bit) and sync once.
    loss_val_t: Optional[torch.Tensor] = None
    kl_val_t: Optional[torch.Tensor] = None
    norm_by_max_new = max_new_tokens is not None and int(max_new_tokens) > 0
    for tok_loss in tok_losses:
        if tok_loss is None or tok_loss.numel() == 0:
            continue
        # P1-21: normalize anchor items by max_new_tokens (same const_max_len scale
        # as the GRPO loss), instead of mean-over-completion-length which inflated
        # anchor weight by ~max_new_tokens/mean_len.
        if norm_by_max_new:
            item_loss = tok_loss.sum() / float(int(max_new_tokens))
        else:
            item_loss = tok_loss.mean()
        total_loss = item_loss if total_loss is None else (total_loss + item_loss)
        loss_term = item_loss.detach().to(torch.float64)
        loss_val_t = loss_term if loss_val_t is None else (loss_val_t + loss_term)
        if mode == "kl":
            kl_term = tok_loss.detach().mean().to(torch.float64)
            kl_val_t = kl_term if kl_val_t is None else (kl_val_t + kl_term)
        n_items += 1
    if total_loss is None or n_items == 0:
        return 0.0, 0.0
    scaled = total_loss / float(n_items) * float(weight)
    if use_scaler:
        assert scaler is not None
        scaler.scale(scaled).backward()
    else:
        scaled.backward()
    z = torch.zeros((), dtype=torch.float64, device=device)
    loss_val, kl_val = torch.stack(
        (
            loss_val_t if loss_val_t is not None else z,
            kl_val_t if kl_val_t is not None else z,
        )
    ).tolist()
    mean_kl = (float(kl_val) / float(n_items)) if mode == "kl" else 0.0
    return float(loss_val) / float(n_items), mean_kl


# ---------------------------------------------------------------------------
# Periodic verifiable evaluation
# ---------------------------------------------------------------------------


def _count_think_bpe_tokens(tokenizer, text: str) -> int:
    """Count exact BPE tokens inside `<think>...</think>` using the policy tokenizer."""
    _, _, think_inner = analyze_think_format("gsm8k", text)
    if not think_inner:
        return 0
    return len(tokenizer.encode(think_inner, add_special_tokens=False))


def _reduce_eval_kwargs_to_single_loop(eval_kw: dict[str, Any]) -> dict[str, Any]:
    """Keep only the first R in an eval_kwargs `num_loops` list.

    Holdout / train-slice monitors read only the top-level (first-R) metrics from
    `evaluate_grpo_policy`, so evaluating every R there wastes 2/3 of the time
    when `eval_loops` has multiple entries (e.g. [4, 6, 8]).
    """
    out = dict(eval_kw)
    loops = out.get("num_loops")
    if isinstance(loops, (list, tuple)) and loops:
        out["num_loops"] = loops[0]
    return out


def _should_rotate_step_checkpoints(
    keep_decay_ckpts: bool, opt_step: int, decay_start_step: int
) -> bool:
    """Rotation gate using optimizer step count (not outer step index).

    `decay_start_step` is defined in optimizer-step units (`total_opt_steps`,
    `warmup_steps`), so comparing the outer `step` breaks when `--grpo-epochs > 1`
    or zero-variance steps are skipped.
    """
    return not (bool(keep_decay_ckpts) and int(opt_step) >= int(decay_start_step))


@torch.no_grad()
def evaluate_grpo_policy(
    model: nn.Module,
    tokenizer,
    eval_prompts: list[GRPOPrompt],
    *,
    max_new_tokens: int = 512,
    max_seq_len: int = 2048,
    num_loops: Optional[int | list[int] | tuple[int, ...]] = None,
    rollout_batch_size: int = 8,
    device: torch.device = torch.device("cpu"),
    autocast_ctx=nullcontext,
    soft_think_tokens: int = 200,
    max_think_tokens: int = 1024,
    format_bonus: float = 0.15,
    max_length_penalty: float = 0.15,
    loop_penalty_value: float = -0.5,
    max_partial_credit: float = 0.0,
    think_mode: str = "optional",
    cudagraph_decode: bool = True,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
    compute_dtype: Optional[torch.dtype] = None,
) -> dict[str, Any]:
    """Run greedy evaluation on a fixed held-out synthetic verifiable eval set.

    When `num_loops` is a list/tuple, evaluate each R and return per-R metrics
    under `per_loop` (top-level fields mirror the first R for compatibility).
    """
    if not eval_prompts:
        return {}
    if isinstance(num_loops, (list, tuple)):
        loops = [int(r) for r in num_loops]
        if not loops:
            return {}
        per_loop: dict[str, Any] = {}
        for r in loops:
            per_loop[str(r)] = evaluate_grpo_policy(
                model,
                tokenizer,
                eval_prompts,
                max_new_tokens=max_new_tokens,
                max_seq_len=max_seq_len,
                num_loops=r,
                rollout_batch_size=rollout_batch_size,
                device=device,
                autocast_ctx=autocast_ctx,
                soft_think_tokens=soft_think_tokens,
                max_think_tokens=max_think_tokens,
                format_bonus=format_bonus,
                max_length_penalty=max_length_penalty,
                loop_penalty_value=loop_penalty_value,
                max_partial_credit=max_partial_credit,
                think_mode=think_mode,
                cudagraph_decode=cudagraph_decode,
                decode_runner=decode_runner,
                compute_dtype=compute_dtype,
            )
        base = dict(per_loop[str(loops[0])])
        base["per_loop"] = per_loop
        return base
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
        cudagraph_decode=cudagraph_decode,
        decode_runner=decode_runner,
        compute_dtype=compute_dtype,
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
        try:
            rb = score_grpo_response(
                pr.eval_task,
                text,
                pr.target,
                options=pr.options,
                prompt=pr.prompt,
                tier=pr.tier,
                response_token_count=len(comp_ids),
                think_token_count=think_toks,
                format_bonus=format_bonus,
                soft_think_tokens=soft_think_tokens,
                max_think_tokens=max_think_tokens,
                max_length_penalty=max_length_penalty,
                loop_penalty_value=loop_penalty_value,
                max_partial_credit=max_partial_credit,
                think_mode=think_mode,
            )
        except Exception as exc:
            # P1 reward-DoS: degenerate eval rollouts must not crash the run either.
            warnings.warn(
                f"[grpo-eval] scoring raised {type(exc).__name__} ({exc}); "
                f"assigning penalty reward {loop_penalty_value}",
                RuntimeWarning,
                stacklevel=2,
            )
            rb = _penalty_reward_breakdown(loop_penalty_value)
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
            "looped_engram_50m_v4",
            "looped_engram_100m_v4",
            "looped_engram_50m_v5",
            "looped_engram_50m_v5_iso576",
            "looped_engram_50m_v5_maxcap_49k",
            "looped_engram_50m_v5_maxcap_32k",
            "looped_engram_100m_v5",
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
        default=4,
        help="Rollouts per microbatched backward pass for logprob accumulation (default: 4)",
    )
    p.add_argument(
        "--mask-overlong",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude truncated (overlong) rollouts from the GRPO loss and group "
        "stats, recomputing denominators over included rollouts (default: True; "
        "--no-mask-overlong disables)",
    )
    p.add_argument(
        "--mask-unclosed-think",
        action="store_true",
        default=False,
        help="Also treat an unclosed <think> block as overlong and mask it out of the "
        "gradient (default: False). Keep False: the unclosed-think loop penalty must "
        "reach the advantages, otherwise truncating the think block escapes punishment.",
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
    p.add_argument("--top-p", type=float, default=1.0)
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
        "--family-weights",
        type=str,
        default="",
        help="Per-family sampling weights, e.g. 'arithmetic:2,gsm8k:0.5' or JSON object "
             "(default: uniform 1.0)",
    )
    p.add_argument(
        "--exclude-jsonl-sources",
        type=str,
        default="",
        help="Comma-separated JSONL `source` values to drop from the GRPO prompt pool "
             "(default: none; circular-GT sources metamath/orca_math are always excluded "
             "unless --include-circular-gt-sources is set or the row has gold_verified=true)",
    )
    p.add_argument(
        "--include-circular-gt-sources",
        action="store_true",
        default=False,
        help="Explicitly opt back into circular-GT JSONL sources (metamath, orca_math). "
             "Use only when the source rows are independently gold-verified.",
    )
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
        "--think-mode",
        type=str,
        default="none",
        choices=["none", "optional", "required"],
        help="Answer-format contract for the verifiable reward. 'none' (default): unified "
        "plain `steps -> #### N` format; absence of <think> is not penalized and a "
        "spurious unclosed <think> is. 'optional': format bonus requires a closed "
        "<think>...</think> but a bare correct answer still earns +1.00. 'required': "
        "the +1.00 correctness reward is gated on a valid closed <think>...</think>.",
    )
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
        default=1,
        help="PPO/DAPO policy epochs per rollout batch (default: 1 = one optimizer step per rollout batch)",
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
    p.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="KL penalty coefficient against frozen reference policy (default: 0.0 for exact DAPO/Dr. GRPO)",
    )
    p.add_argument(
        "--dual-clip",
        type=float,
        default=3.0,
        help="Dual-clip PPO cap c (3..5) for negative advantages; 0 disables (default: 3.0)",
    )
    p.add_argument(
        "--log-ratio-clamp",
        type=float,
        default=5.0,
        help="Clamp per-token (or sequence-mean for GSPO) log-ratio to +-value (default: 5.0)",
    )
    p.add_argument(
        "--kl-clamp-low",
        type=float,
        default=-4.0,
        help="Lower bound for the k3 KL log-ratio clamp (default: -4.0)",
    )
    p.add_argument(
        "--kl-clamp-high",
        type=float,
        default=2.0,
        help="Upper bound for the k3 KL log-ratio clamp (default: 2.0)",
    )
    p.add_argument(
        "--entropy-coef",
        type=float,
        default=0.0,
        help="Optional entropy bonus coefficient (loss subtracts coef * mean token entropy; default 0.0)",
    )
    p.add_argument("--adv-clip", type=float, default=5.0)
    p.add_argument(
        "--adv-norm",
        type=str,
        default="dr_grpo",
        choices=["dr_grpo", "std", "rloo"],
        help="Advantage normalization: 'dr_grpo' (r - mean(r)), 'std' ((r - mean(r)) / std(r)) "
        "or 'rloo' (leave-one-out baseline r_i - mean_{j!=i} r_j)",
    )
    p.add_argument(
        "--loss-norm",
        type=str,
        default=None,
        choices=["token_mean", "const_max_len", "token_level"],
        help="Token loss normalization: Dr. GRPO 'const_max_len' (G * max_new_tokens, default for "
        "token/cispo), 'token_mean' (default for --ratio-mode seq / GSPO), or DAPO "
        "'token_level' (sum of per-token losses / total active completion tokens)",
    )
    p.add_argument(
        "--norm-adv-by-std",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy alias for --adv-norm std / dr_grpo",
    )
    # RL top upgrades; all opt-in, safe defaults.
    p.add_argument(
        "--ratio-mode",
        type=str,
        default="token",
        choices=["token", "seq", "cispo"],
        help="Importance-ratio objective: 'token' (default, per-token clipped PPO/DAPO), "
        "'seq' (GSPO 2507.18071 sequence-level length-normalized ratio, requires "
        "--top-p 1.0), 'cispo' (2506.13585 detached clipped weight * logp * adv)",
    )
    p.add_argument(
        "--mixed-r-groups",
        action="store_true",
        help="Sample a per-rollout loop depth r_i within each group (mixed-r GRPO groups) "
        "instead of one shared step_num_loops; old/ref/new logp forwards run at each "
        "rollout's exact r_i",
    )
    p.add_argument(
        "--mixed-r-values",
        type=str,
        default="4,6,8",
        help="Comma-separated loop depths sampled per rollout when --mixed-r-groups is on",
    )
    p.add_argument(
        "--loop-cost-coef",
        type=float,
        default=0.0,
        help="Per-loop-depth reward cost subtracted as loop_cost_coef * r_i from CORRECT "
        "rollouts only (gate P1-2: wrong rollouts are never shaped, so all-wrong groups "
        "stay zero-variance and DAPO-filtered). Only bites with --mixed-r-groups; at "
        "fixed r it cancels exactly in group-centered advantages",
    )
    p.add_argument(
        "--ema-curriculum",
        action="store_true",
        help="EMA band-pass difficulty curriculum: track per-(family, tier) EMA pass "
        "rates from ALL scored rollouts and reweight tier sampling toward the target band",
    )
    p.add_argument(
        "--ema-curriculum-alpha",
        type=float,
        default=None,
        help="EMA update rate in (0, 1]. Default: 0.1, or the checkpoint value on resume; "
        "an explicit value here always wins over the checkpoint (gate P2-5)",
    )
    p.add_argument(
        "--ema-target-pass",
        type=float,
        default=None,
        help="Target pass rate in [0, 1] for the EMA band-pass. Default: 0.5, or the "
        "checkpoint value on resume; an explicit value here always wins (gate P2-5)",
    )
    p.add_argument(
        "--cispo-clip-low",
        type=float,
        default=1.0,
        help="Lower IS clip epsilon for --ratio-mode cispo (cispo_low_bound = 1 - value). "
        "Default 1.0 -> lower bound 0.0 = UPPER-ONLY clipping (MiniMax-M1 CISPO, gate "
        "P1-3); pass 0.2 for the old symmetric [0.8, 1+clip_high] floor",
    )
    p.add_argument(
        "--allow-cispo-lower-clip",
        action="store_true",
        default=False,
        help="Explicitly allow a CISPO lower clip floor (--cispo-clip-low < 1.0). Without "
        "this override a lower floor only triggers a loud warning: flooring the "
        "detached IS weight amplifies negative-advantage gradients (~16x at ratio "
        "0.05 with a 0.8 floor).",
    )
    p.add_argument(
        "--holdout-frac",
        type=float,
        default=0.0,
        help="Fraction of --prompt-jsonl prompts deterministically held out (never "
        "sampled during training) for the train-vs-holdout reward-gap monitor "
        "(default: 0.0 = off)",
    )
    p.add_argument("--logprob-chunk-size", type=int, default=128)
    p.add_argument(
        "--use-fused-logprob",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Completion-logprob projection backend: 'auto' (default) uses single-call "
        "losses.fused_linear_logprob on CUDA+Triton (and falls back cleanly on CPU); "
        "'on' always uses fused_linear_logprob (including its exact CPU chunked fallback); "
        "'off' uses the legacy per-chunk _project_logits_from_emb path.",
    )
    p.add_argument("--ref-on-cpu", action="store_true", help="Keep frozen reference model on CPU")
    p.add_argument(
        "--ref-ckpt",
        type=str,
        default="",
        help="Optional separate checkpoint .pt for the frozen KL reference policy "
        "(default: the starting --ckpt). Anchor KL to a clean post-SFT or WiSE-FT "
        "checkpoint instead of the policy initialization.",
    )
    p.add_argument(
        "--chat-anchor-jsonl",
        type=str,
        default="",
        help="Optional JSONL of general-chat rows (ChatML `messages` or "
        "`prompt`/`completion` fields) mixed into every step as an anti-mode-collapse "
        "anchor alongside the verifiable math/BBH prompts.",
    )
    p.add_argument(
        "--chat-anchor-weight",
        type=float,
        default=0.25,
        help="Loss weight of the chat-anchor micro-batch relative to the GRPO loss "
        "(default: 0.25, i.e. ~20-30%% anchor mixing).",
    )
    p.add_argument(
        "--chat-anchor-mode",
        type=str,
        default="kl",
        choices=["kl", "sft"],
        help="Chat-anchor objective: 'kl' pulls the policy toward the frozen reference "
        "on chat tokens via full-vocab forward KL KL(p_ref||p_pol); 'sft' replays "
        "chat completions with a "
        "teacher-forced NLL loss (default: kl).",
    )
    p.add_argument(
        "--chat-anchor-batch-size",
        type=int,
        default=4,
        help="Chat-anchor rows per training step (default: 4).",
    )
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
    p.add_argument(
        "--engram-uni-lr-mult",
        type=float,
        default=None,
        help="Optional LR multiplier for Engram v4/v5 unigram table (default None: "
        "0.0 when engram-lr-mult==0.0, min(1.0, engram-lr-mult) when 0<mult<1, else 1.0)",
    )
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-dropout", type=float, default=0.0)
    p.add_argument(
        "--embed-lr-mult",
        type=float,
        default=0.15,
        help="Embedding LR multiplier (parity with SFT damping; default 0.15; 1.0 disables group)",
    )
    p.add_argument(
        "--engram-ple-lr-mult",
        type=float,
        default=0.1,
        help="Engram v4 PLE gate-site LR multiplier (default 0.1; 1.0 disables group)",
    )
    p.add_argument(
        "--loop-ctrl-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for loop-control params (step_cond.*, delta_gate_*, delta_loop_scale)",
    )
    p.add_argument(
        "--engram-sparse-adamw",
        action="store_true",
        help="Use row-sparse AdamW for trainable Engram tables",
    )
    p.add_argument(
        "--engram-lazy-lion",
        action="store_true",
        default=False,
        help="Use Lazy-Lion optimizer for trainable Engram hash tables",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Online EMA shadow decay on active params (0.0 disables; e.g. 0.999)",
    )
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Loops & runtime
    p.add_argument("--min-loops", type=int, default=0)
    p.add_argument("--max-loops", type=int, default=0)
    p.add_argument(
        "--eval-loops",
        type=str,
        default="0",
        help="Loops for periodic eval: int, comma list (e.g. 4,6,8 per-R), or 0 = max_loops",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--grad-checkpoint-mode",
        dest="grad_checkpoint_mode",
        type=str,
        default="none",
        choices=["none", "mlp", "every2", "full", "loop", "powlu", "tail_loop"],
    )
    p.add_argument(
        "--ckpt-mode",
        dest="grad_checkpoint_mode",
        type=str,
        default="none",
        choices=["none", "mlp", "every2", "full", "loop", "powlu", "tail_loop"],
        help="Alias for --grad-checkpoint-mode (powlu and tail_loop supported)",
    )
    p.add_argument(
        "--ckpt-trigger-r",
        type=int,
        default=4,
        help="Minimum loop depth R that triggers tail_loop checkpointing (default 4)",
    )
    p.add_argument(
        "--ckpt-from-loop",
        type=int,
        default=3,
        help="Loop index from which tail_loop checkpoints core passes (default 3; LC-MoA <= 3)",
    )
    p.add_argument(
        "--sdpa-backend",
        type=str,
        default="auto",
        choices=["auto", "cudnn", "flash", "efficient", "math"],
    )
    p.add_argument("--no-fused-ops", action="store_true")
    p.add_argument(
        "--cudagraph-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable static-capacity KV cache + torch.cuda.CUDAGraph T=1 decode capture on CUDA "
            "(default: on; --no-cudagraph-decode forces eager decode)."
        ),
    )
    p.add_argument(
        "--fp8-ce",
        action="store_true",
        default=False,
        help="Enable FP8 tensor-core Triton CE path (e4m3 fwd, e5m2 bwd). "
        "WARNING: e5m2 backward grad quantization caused val_loss/gn sawtooth "
        "instability on RTX 5090 (#347). Default is OFF.",
    )
    p.add_argument(
        "--no-fp8-ce",
        action="store_true",
        help="Force-disable FP8 CE path even if the loaded checkpoint config has fp8_ce=True.",
    )
    p.add_argument(
        "--allow-fp8-ce-with-muon",
        action="store_true",
        default=False,
        help=(
            "Explicitly allow --fp8-ce on Muon runs. Default: fp8-ce is force-disabled "
            "on Muon runs because its FP8 e4m3 backward grad quantization caused the "
            "val_loss/grad-norm sawtooth instability on RTX 5090 (#347)."
        ),
    )
    p.add_argument(
        "--fp8",
        action="store_true",
        default=False,
        help="Enable FP8 linear training (P0-2 wiring; new in GRPO).",
    )
    p.add_argument(
        "--no-fp8",
        dest="fp8",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Explicitly disable FP8 linear training (overrides --fp8).",
    )
    p.add_argument(
        "--fp8-recipe",
        type=str,
        default="auto",
        choices=["auto", "tensorwise", "rowwise"],
        help="FP8 recipe: 'auto' resolves via fp8_utils.recommend_fp8_recipe.",
    )
    p.add_argument(
        "--fp8-backend",
        type=str,
        default="torchao",
        choices=["torchao", "native", "mxfp8"],
        help="FP8 linear backend when --fp8 is enabled: torchao (default), native "
        "(cached-W + refresh_fp8_weights post-step), mxfp8 (1x32 e8m0).",
    )
    p.add_argument(
        "--fp8-dw-mode",
        type=str,
        default="bf16",
        choices=["bf16", "fp8_sr", "fp8_rne", "fp8"],
        help="dW mode for native/mxfp8 backends: bf16 (default, Stage A), fp8_sr "
        "(Stage B, stochastic rounding), fp8_rne (Stage B, round-to-nearest), "
        "or the legacy alias fp8 (resolved to fp8_sr).",
    )
    p.add_argument(
        "--finish-check-every",
        type=int,
        default=4,
        help="Check all-finished rollout rows every N decode steps (default 4; legacy 32)",
    )
    p.add_argument(
        "--prefix-share-prefill",
        action="store_true",
        default=False,
        help="Prefill an identical prompt once at B=1 and broadcast the KV cache across the group",
    )
    p.add_argument(
        "--decode-max-kv-bytes",
        type=int,
        default=None,
        help="CUDAGraphDecodeRunner KV cache byte cap (default: runner's 2 GiB on CUDA)",
    )
    p.add_argument(
        "--decode-max-entries",
        type=int,
        default=32,
        help="CUDAGraphDecodeRunner max cached graph entries (default 32)",
    )
    p.add_argument(
        "--conformal-decay-floor",
        type=float,
        default=None,
        help="Override cfg.conformal_decay_floor for v4 conformal_g2 models",
    )
    p.add_argument(
        "--engram-pre-coda-loop-decay",
        type=float,
        default=None,
        help="Override cfg.engram_pre_coda_loop_decay",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-samples", type=int, default=25)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--keep-last-ckpts", type=int, default=3)
    p.add_argument(
        "--keep-decay-ckpts",
        action="store_true",
        help="Preserve checkpoints saved during WSD decay phase (for WiSE-FT / model souping)",
    )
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
    if args.loss_norm is None:
        args.loss_norm = "token_mean" if args.ratio_mode == "seq" else "const_max_len"
    elif args.ratio_mode == "seq" and args.loss_norm == "const_max_len":
        warnings.warn(
            "--ratio-mode seq (GSPO) with --loss-norm const_max_len weights sequences "
            "proportionally to L / max_new_tokens rather than equal-per-sequence; "
            "prefer --loss-norm token_mean.",
            RuntimeWarning,
            stacklevel=2,
        )
    if args.ratio_mode == "seq" and float(args.top_p) < 1.0:
        # RL-5 hard gate: nucleus top-p truncation renormalizes the sampled token
        # distribution, and the missing nucleus mass compounds multiplicatively over
        # the L tokens inside a sequence-level ratio, biasing GSPO ratios.
        raise ValueError(
            f"--ratio-mode seq requires --top-p 1.0 (got top_p={args.top_p}): nucleus-mass "
            "bias compounds multiplicatively over L tokens inside the sequence-level "
            "log-ratio. Pass --top-p 1.0 or use --ratio-mode token/cispo."
        )
    if not (0.0 <= float(args.holdout_frac) < 1.0):
        raise ValueError(f"--holdout-frac must be in [0, 1), got {args.holdout_frac}")
    if not math.isfinite(float(args.jsonl_prob)) or not (0.0 <= float(args.jsonl_prob) <= 1.0):
        raise ValueError(f"--jsonl-prob must be finite and in [0, 1]; got {args.jsonl_prob}")
    _tfams = [f.strip() for f in str(args.task_families).split(",") if f.strip()]
    if not _tfams:
        raise ValueError("--task-families must list at least one synthetic family")
    _unknown_tfams = sorted(set(_tfams) - set(SYNTHETIC_TASK_FAMILIES))
    if _unknown_tfams:
        raise ValueError(
            f"--task-families contains unknown family/families {_unknown_tfams}; "
            f"expected subset of {list(SYNTHETIC_TASK_FAMILIES)}"
        )
    if not math.isfinite(float(args.kl_coef)) or float(args.kl_coef) < 0.0:
        raise ValueError(f"--kl-coef must be finite and >= 0, got {args.kl_coef}")
    if not math.isfinite(float(args.entropy_coef)) or float(args.entropy_coef) < 0.0:
        raise ValueError(f"--entropy-coef must be finite and >= 0, got {args.entropy_coef}")
    if not math.isfinite(float(args.log_ratio_clamp)) or float(args.log_ratio_clamp) <= 0.0:
        raise ValueError(f"--log-ratio-clamp must be finite and > 0, got {args.log_ratio_clamp}")
    if float(args.kl_clamp_low) > float(args.kl_clamp_high):
        raise ValueError(
            f"--kl-clamp-low ({args.kl_clamp_low}) must be <= --kl-clamp-high ({args.kl_clamp_high})"
        )
    if args.dual_clip is not None and float(args.dual_clip) < 0.0:
        raise ValueError(f"--dual-clip must be >= 0, got {args.dual_clip}")
    if int(args.grpo_epochs) < 1:
        raise ValueError(f"--grpo-epochs must be >= 1, got {args.grpo_epochs}")
    if not (0.0 <= float(args.cispo_clip_low) <= 1.0):
        raise ValueError(
            f"--cispo-clip-low must be in [0, 1], got {args.cispo_clip_low} "
            "(cispo_low_bound = 1 - cispo_clip_low; 1.0 = upper-only clipping)"
        )
    if args.ema_curriculum_alpha is not None and not (0.0 < float(args.ema_curriculum_alpha) <= 1.0):
        raise ValueError(
            f"--ema-curriculum-alpha must be in (0, 1], got {args.ema_curriculum_alpha}"
        )
    if args.ema_target_pass is not None and not (0.0 <= float(args.ema_target_pass) <= 1.0):
        raise ValueError(f"--ema-target-pass must be in [0, 1], got {args.ema_target_pass}")
    if float(args.cispo_clip_low) < 1.0 and not bool(args.allow_cispo_lower_clip):
        warnings.warn(
            f"--cispo-clip-low {args.cispo_clip_low} sets a CISPO lower clip floor of "
            f"{1.0 - float(args.cispo_clip_low):.2f}; flooring the detached importance "
            "weight amplifies negative-advantage gradients (~16x at ratio 0.05 with a "
            "0.8 floor). The safe default is 1.0 (lower bound 0.0, upper-only "
            "clipping). Pass --allow-cispo-lower-clip to silence this warning.",
            RuntimeWarning,
            stacklevel=2,
        )
    if not (float(args.chat_anchor_weight) >= 0.0):
        raise ValueError(f"--chat-anchor-weight must be >= 0, got {args.chat_anchor_weight}")
    if int(args.chat_anchor_batch_size) < 1:
        raise ValueError(f"--chat-anchor-batch-size must be >= 1, got {args.chat_anchor_batch_size}")
    # Think-token budget gate: clamp max_think_tokens <= max_new_tokens in ALL
    # modes (required raises; none/optional warn+v clamp).
    _clamp_max_think_tokens(args, str(args.think_mode))
    # P2-4: validate warmup/decay fractions.
    if not (0.0 <= float(args.warmup_frac) <= 1.0):
        p.error(f"--warmup-frac must be within [0.0, 1.0]; got {args.warmup_frac}")
    if not (0.0 <= float(args.decay_frac) <= 1.0):
        p.error(f"--decay-frac must be within [0.0, 1.0]; got {args.decay_frac}")
    if float(args.warmup_frac) + float(args.decay_frac) > 1.0 + 1e-9:
        p.error(
            f"--warmup-frac + --decay-frac must be <= 1.0; got "
            f"{args.warmup_frac} + {args.decay_frac}"
        )
    # P2-11: clamp/warn logprob chunk size (unbounded chunks blow VRAM).
    if int(args.logprob_chunk_size) < 1:
        warnings.warn("--logprob-chunk-size < 1 clamped to 1", RuntimeWarning, stacklevel=2)
        args.logprob_chunk_size = 1
    elif int(args.logprob_chunk_size) > 512:
        warnings.warn(
            f"--logprob-chunk-size {args.logprob_chunk_size} exceeds 512; clamping to 512 "
            "to bound full-vocab chunk memory",
            RuntimeWarning,
            stacklevel=2,
        )
        args.logprob_chunk_size = 512
    if not (0.0 <= float(args.ema_decay) < 1.0):
        p.error(f"--ema-decay must be in [0, 1); got {args.ema_decay}")
    if int(args.finish_check_every) < 1:
        p.error(f"--finish-check-every must be >= 1; got {args.finish_check_every}")
    if args.decode_max_kv_bytes is not None and int(args.decode_max_kv_bytes) < 1:
        p.error("--decode-max-kv-bytes must be >= 1")
    if int(args.decode_max_entries) < 1:
        p.error("--decode-max-entries must be >= 1")
    if int(args.ckpt_trigger_r) < 1:
        p.error(f"--ckpt-trigger-r must be >= 1; got {args.ckpt_trigger_r}")
    if int(args.ckpt_from_loop) < 0:
        p.error(f"--ckpt-from-loop must be >= 0; got {args.ckpt_from_loop}")
    if args.engram_uni_lr_mult is not None:
        _uni_m = float(args.engram_uni_lr_mult)
        if not math.isfinite(_uni_m) or _uni_m < 0.0:
            raise ValueError(
                f"--engram-uni-lr-mult must be finite and >= 0, got {args.engram_uni_lr_mult}"
            )
    if getattr(args, "family_weights", ""):
        _parse_family_weights(args.family_weights)
    # P1-18: loop-cost correctness inversion guard when mixed-r values are known.
    if bool(args.mixed_r_groups) and float(args.loop_cost_coef) > 0.0:
        try:
            parsed_rs = [int(v.strip()) for v in str(args.mixed_r_values).split(",") if v.strip()]
        except ValueError:
            parsed_rs = []
        if parsed_rs:
            validate_loop_cost_coef(
                float(args.loop_cost_coef),
                max(parsed_rs),
                format_bonus=float(args.format_bonus),
                max_length_penalty=float(args.max_length_penalty),
                max_partial_credit=float(args.max_partial_credit),
            )
    if bool(args.fp8_ce):
        warnings.warn(
            "--fp8-ce is a no-op in train_grpo: GRPO rollouts / policy / ref logprobs do "
            "not run the model CE path (targets are never passed), so the FP8 CE kernel is "
            "never consumed. The flag will not change numerics or speed.",
            RuntimeWarning,
            stacklevel=2,
        )
    return args


def _safe_torch_load(path: Path | str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        warnings.warn(
            f"weights_only=True torch.load failed for {path} ({exc}); "
            "falling back to weights_only=False for legacy checkpoint compatibility.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _file_sha256(path: Any) -> str:
    """Streaming sha256 content hash for checkpoint provenance ('' if unavailable)."""
    if not path:
        return ""
    try:
        p = Path(str(path))
        if not p.is_file():
            return ""
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _same_path(a: str, b: str) -> bool:
    """Compare two checkpoint paths by resolved absolute path (missing files OK)."""
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except OSError:
        return a == b


def _resolve_fp8_ce(cfg: Any, args: Any) -> None:
    """Resolve the fp8_ce flag for KD/SFT/GRPO training scripts.

    Unlike train.py (which defaults to inheriting fp8_ce from checkpoint metadata),
    KD/SFT/GRPO default to fp8_ce=False because the e5m2 backward grad quantization
    caused val_loss/gn sawtooth instability on RTX 5090 (#347). The flag must be
    explicitly opted into via --fp8-ce. --no-fp8-ce force-disables it even when
    the loaded checkpoint config has fp8_ce=True.

    P1-4 (r2): delegates to the centralized `optim.resolve_fp8_ce_flag` so GRPO
    applies the same muon guard, backend/eligibility check and quad-RBF
    effectiveness requirement as pretrain/KD/SFT.
    """
    resolve_fp8_ce_flag(
        cfg,
        args,
        stage="grpo",
        inherit_checkpoint=False,
        quad_rbf_effective=bool(getattr(cfg, "use_quad_rbf_head", False)),
    )


def train_grpo(
    args: argparse.Namespace,
    tokenizer=None,
    model_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    set_seed(args.seed)

    # RL-5: ratio-mode validation up front (fails fast before any model build;
    # parse_args enforces the same gate for CLI users).
    ratio_mode = str(getattr(args, "ratio_mode", "token"))
    if ratio_mode not in ("token", "seq", "cispo"):
        raise ValueError(
            f"Unsupported ratio_mode: {ratio_mode!r} (expected 'token', 'seq' or 'cispo')"
        )
    if ratio_mode == "seq" and float(getattr(args, "top_p", 1.0)) < 1.0:
        raise ValueError(
            f"--ratio-mode seq requires --top-p 1.0 (got top_p={getattr(args, 'top_p', None)}): "
            "nucleus-mass bias compounds multiplicatively over L tokens inside the "
            "sequence-level log-ratio."
        )
    if ratio_mode == "seq" and str(getattr(args, "loss_norm", "const_max_len")) == "const_max_len":
        warnings.warn(
            "ratio_mode='seq' with loss_norm='const_max_len' weights sequences by "
            "L / max_new_tokens instead of equal-per-sequence GSPO; prefer loss_norm='token_mean'.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Gate P1-3: CISPO lower IS clip epsilon (default 1.0 -> lower bound 0.0 =
    # upper-only clipping). None means "use the default" for direct callers.
    cispo_clip_low_raw = getattr(args, "cispo_clip_low", None)
    cispo_clip_low = (
        float(cispo_clip_low_raw) if cispo_clip_low_raw is not None else None
    )
    if cispo_clip_low is not None and not (0.0 <= cispo_clip_low <= 1.0):
        raise ValueError(f"cispo_clip_low must be in [0, 1], got {cispo_clip_low}")
    if (
        cispo_clip_low is not None
        and cispo_clip_low < 1.0
        and not bool(getattr(args, "allow_cispo_lower_clip", False))
    ):
        warnings.warn(
            f"cispo_clip_low {cispo_clip_low} sets a CISPO lower clip floor of "
            f"{1.0 - cispo_clip_low:.2f}; flooring the detached importance weight "
            "amplifies negative-advantage gradients. The safe default is 1.0 "
            "(lower bound 0.0, upper-only clipping).",
            RuntimeWarning,
            stacklevel=2,
        )

    # Direct-caller validation (CLI parse_args validates the same fields).
    if not math.isfinite(float(getattr(args, "kl_coef", 0.0))) or float(getattr(args, "kl_coef", 0.0)) < 0.0:
        raise ValueError(f"--kl-coef must be finite and >= 0, got {getattr(args, 'kl_coef', None)}")
    if not math.isfinite(float(getattr(args, "entropy_coef", 0.0))) or float(getattr(args, "entropy_coef", 0.0)) < 0.0:
        raise ValueError(
            f"--entropy-coef must be finite and >= 0, got {getattr(args, 'entropy_coef', None)}"
        )
    if not math.isfinite(float(getattr(args, "log_ratio_clamp", 5.0))) or float(getattr(args, "log_ratio_clamp", 5.0)) <= 0.0:
        raise ValueError(
            f"--log-ratio-clamp must be finite and > 0, got {getattr(args, 'log_ratio_clamp', None)}"
        )
    _kl_low = float(getattr(args, "kl_clamp_low", -4.0))
    _kl_high = float(getattr(args, "kl_clamp_high", 2.0))
    if _kl_low > _kl_high:
        raise ValueError(f"--kl-clamp-low ({_kl_low}) must be <= --kl-clamp-high ({_kl_high})")
    _jsonl_prob = float(getattr(args, "jsonl_prob", 0.4))
    if not math.isfinite(_jsonl_prob) or not (0.0 <= _jsonl_prob <= 1.0):
        raise ValueError(f"--jsonl-prob must be finite and in [0, 1], got {_jsonl_prob}")
    _tfams = tuple(
        f.strip() for f in str(getattr(args, "task_families", ",".join(SYNTHETIC_TASK_FAMILIES))).split(",") if f.strip()
    )
    if not _tfams:
        raise ValueError("--task-families must list at least one synthetic family")
    _unknown_tfams = sorted(set(_tfams) - set(SYNTHETIC_TASK_FAMILIES))
    if _unknown_tfams:
        raise ValueError(
            f"--task-families contains unknown family/families {_unknown_tfams}; "
            f"expected subset of {list(SYNTHETIC_TASK_FAMILIES)}"
        )
    if int(getattr(args, "grpo_epochs", 1)) < 1:
        raise ValueError(f"--grpo-epochs must be >= 1, got {getattr(args, 'grpo_epochs', None)}")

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
        _safe_torch_load(resume_path, map_location="cpu")
        if resume_path is not None
        else None
    )
    if resume_path is not None and resume_payload is not None:
        saved_source_ckpt = str(resume_payload.get("source_ckpt_path") or "")
        saved_ref_ckpt = str(resume_payload.get("ref_ckpt_path") or "")
        if args.ckpt:
            recorded_init_ckpt = saved_source_ckpt or saved_ref_ckpt
            if not recorded_init_ckpt:
                raise ValueError(
                    f"--ckpt {args.ckpt} was passed together with --resume {args.resume!r} "
                    f"resolving to {resume_path}, but that checkpoint records no source "
                    f"checkpoint (missing source_ckpt_path/ref_ckpt_path; legacy checkpoint). "
                    f"A resume would silently ignore --ckpt for the policy weights and adopt it "
                    f"as the KL reference anchor. Consistent options: (a) crash-resume WITHOUT "
                    f"--ckpt and with --kl-coef 0 (no KL anchor can be restored from this "
                    f"checkpoint's metadata), or (b) start a FRESH --out-dir with "
                    f"--ckpt <initial_sft_ckpt> so the new run records its source/reference "
                    f"anchor."
                )
            if not _same_path(recorded_init_ckpt, args.ckpt):
                raise ValueError(
                    f"--ckpt {args.ckpt} conflicts with --resume {args.resume!r} resolving to "
                    f"{resume_path}: this run originally started from {recorded_init_ckpt} "
                    f"(saved source_ckpt_path/ref_ckpt_path). A resume silently ignores --ckpt "
                    f"for the policy weights and, with kl_coef > 0, would silently switch the "
                    f"KL reference anchor. For a stage handoff pass --ckpt with a FRESH "
                    f"--out-dir (or --resume ''); to crash-resume, re-pass the SAME --ckpt or "
                    f"omit --ckpt entirely (the reference anchor is restored from checkpoint "
                    f"metadata)."
                )
        ref_ckpt_cli = str(getattr(args, "ref_ckpt", "") or "")
        if ref_ckpt_cli:
            recorded_ref_ckpt = saved_ref_ckpt or saved_source_ckpt
            if not recorded_ref_ckpt:
                raise ValueError(
                    f"--ref-ckpt {ref_ckpt_cli} was passed together with --resume {args.resume!r} "
                    f"resolving to {resume_path}, but that checkpoint records no reference "
                    f"checkpoint (missing ref_ckpt_path/source_ckpt_path). Start a fresh "
                    f"--out-dir or resume without overriding --ref-ckpt."
                )
            if not _same_path(recorded_ref_ckpt, ref_ckpt_cli):
                raise ValueError(
                    f"--ref-ckpt {ref_ckpt_cli} conflicts with --resume {args.resume!r} "
                    f"resolving to {resume_path}: this run originally anchored KL to "
                    f"{recorded_ref_ckpt}. Switching --ref-ckpt mid-run changes the KL "
                    f"reference distribution; start a fresh --out-dir or re-pass the same "
                    f"--ref-ckpt."
                )

    engram_dropout = float(getattr(args, "engram_dropout", 0.0))
    if engram_dropout > 0.0:
        print(
            f"[grpo-warn] engram_dropout={engram_dropout} breaks old_logp/new_logp parity "
            f"across eval/train modes; forcing engram_dropout=0.0 during GRPO.",
            flush=True,
        )
        engram_dropout = 0.0
    def _apply_grpo_cfg_overrides(cfg_obj: ModelConfig) -> None:
        cdf = getattr(args, "conformal_decay_floor", None)
        if cdf is not None:
            cdf_v = float(cdf)
            if not math.isfinite(cdf_v) or not (0.0 <= cdf_v <= 1.0):
                raise ValueError(f"--conformal-decay-floor must be in [0, 1], got {cdf}")
            cfg_obj.conformal_decay_floor = cdf_v
        pcld = getattr(args, "engram_pre_coda_loop_decay", None)
        if pcld is not None:
            pcld_v = float(pcld)
            if not math.isfinite(pcld_v) or pcld_v < 0.0:
                raise ValueError(
                    f"--engram-pre-coda-loop-decay must be finite and >= 0, got {pcld}"
                )
            cfg_obj.engram_pre_coda_loop_decay = pcld_v
        # Stage 1/2 pretraining LoopMTP aux head is unused in GRPO (targets are never
        # passed); disable it so dead aux weights do not enter optimizer/ref state.
        if hasattr(cfg_obj, "loop_mtp_weight"):
            cfg_obj.loop_mtp_weight = 0.0

    if resume_payload is not None:
        cfg = ModelConfig.from_dict(resume_payload["config"])
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        _apply_grpo_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        _load_model_state_dict_v5_compat(model, resume_payload["model_state_dict"])
    elif args.ckpt:
        ckpt_payload = _safe_torch_load(Path(args.ckpt), map_location="cpu")
        cfg = ModelConfig.from_dict(ckpt_payload["config"])
        cfg.sdpa_backend = args.sdpa_backend
        cfg.use_fused_ops = not args.no_fused_ops
        cfg.engram_dropout = engram_dropout
        _apply_grpo_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        _load_model_state_dict_v5_compat(model, ckpt_payload["model_state_dict"])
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
        _apply_grpo_cfg_overrides(cfg)
        _resolve_fp8_ce(cfg, args)
        model = build_model(cfg, load_canon_from_tokenizer=False)
    if bool(getattr(cfg, "fp8_ce", False)) or bool(getattr(args, "fp8_ce", False)):
        warnings.warn(
            "--fp8-ce is a no-op in train_grpo: rollouts and policy/ref logprobs project "
            "final hidden states directly (targets are never passed to model CE), so the "
            "FP8 CE kernel is never consumed. Disabling cfg.fp8_ce.",
            RuntimeWarning,
            stacklevel=2,
        )
        cfg.fp8_ce = False

    if getattr(model, "engram_table", None) is not None:
        model.engram_table.dropout.p = engram_dropout

    ckpt_mode = args.grad_checkpoint_mode
    if args.grad_checkpoint and ckpt_mode == "none":
        ckpt_mode = "loop" if cfg.is_looped else "full"

    # RL-4: mixed-r GRPO groups (opt-in). Each rollout samples its own loop depth
    # r_i from --mixed-r-values; old/ref/new logp forwards then run at that exact
    # r_i. When no explicit --min-loops/--max-loops (or resumed range) is given,
    # the loop range expands to cover the mixed-r values.
    mixed_r_groups = bool(getattr(args, "mixed_r_groups", False))
    mixed_r_values: list[int] = []
    if mixed_r_groups:
        raw_mixed = str(getattr(args, "mixed_r_values", "4,6,8"))
        try:
            mixed_r_values = sorted({int(v.strip()) for v in raw_mixed.split(",") if v.strip()})
        except ValueError:
            raise ValueError(
                f"--mixed-r-values must be comma-separated ints, got {raw_mixed!r}"
            ) from None
        if not mixed_r_values or any(v < 1 for v in mixed_r_values):
            raise ValueError(f"--mixed-r-values must be positive ints, got {raw_mixed!r}")
        if not cfg.is_looped:
            raise ValueError("--mixed-r-groups requires a looped model (cfg.is_looped=False)")
    loop_cost_coef = float(getattr(args, "loop_cost_coef", 0.0))
    if loop_cost_coef != 0.0 and not mixed_r_groups:
        print(
            f"[grpo-warn] --loop-cost-coef {loop_cost_coef} cancels exactly in group-centered "
            "advantages at fixed r (no-op); pass --mixed-r-groups for it to take effect.",
            flush=True,
        )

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
    if mixed_r_groups and req_min_loops == 0 and req_max_loops == 0:
        req_min_loops = min(mixed_r_values)
        req_max_loops = max(mixed_r_values)
    loop_min, loop_max = resolve_loop_range(cfg, req_min_loops, req_max_loops)
    if mixed_r_groups:
        # Gate P2-7: RAISE on any out-of-range value instead of silently dropping
        # it -- a silently dropped value would quietly shrink the mixed-r candidate
        # set and bias loop-depth sampling.
        out_of_range = [v for v in mixed_r_values if not (loop_min <= v <= loop_max)]
        if out_of_range:
            raise ValueError(
                f"--mixed-r-values {out_of_range} outside the resolved loop range "
                f"[{loop_min}, {loop_max}] (requested {mixed_r_values}); adjust "
                "--min-loops/--max-loops or --mixed-r-values"
            )
    # P1-18: reject loop-cost shaping that can invert correct vs wrong reward order.
    if loop_cost_coef != 0.0:
        max_r_for_cost = max(mixed_r_values) if mixed_r_groups else loop_max
        validate_loop_cost_coef(
            loop_cost_coef,
            max_r_for_cost,
            format_bonus=float(args.format_bonus),
            max_length_penalty=float(args.max_length_penalty),
            max_partial_credit=float(getattr(args, "max_partial_credit", 0.0) or 0.0),
        )
    if cfg.is_looped:
        prev_max_trained = (
            cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops
        )
        if loop_max > prev_max_trained:
            loop_step_emb = getattr(model, "loop_step_emb", None)
            loop_attn_scales = getattr(model, "loop_attn_scales", None)
            loop_ffn_scales = getattr(model, "loop_ffn_scales", None)
            v_res_lambdas = getattr(model, "v_res_lambdas", None)
            engram_core_gate = getattr(model, "engram_core_gate", None)
            loop_gate_bias = (
                getattr(engram_core_gate, "loop_gate_bias", None)
                if engram_core_gate is not None
                else None
            )
            loop_gate_temp = (
                getattr(engram_core_gate, "loop_gate_temp", None)
                if engram_core_gate is not None
                else None
            )
            if prev_max_trained >= 1:
                with torch.no_grad():
                    src_idx = prev_max_trained - 1
                    for slot in range(prev_max_trained, min(loop_max, cfg.max_loops)):
                        if (
                            loop_step_emb is not None
                            and src_idx < loop_step_emb.weight.shape[0]
                            and slot < loop_step_emb.weight.shape[0]
                        ):
                            loop_step_emb.weight[slot].copy_(loop_step_emb.weight[src_idx])
                        if (
                            loop_attn_scales is not None
                            and src_idx < loop_attn_scales.shape[0]
                            and slot < loop_attn_scales.shape[0]
                        ):
                            loop_attn_scales[slot].copy_(loop_attn_scales[src_idx])
                        if (
                            loop_ffn_scales is not None
                            and src_idx < loop_ffn_scales.shape[0]
                            and slot < loop_ffn_scales.shape[0]
                        ):
                            loop_ffn_scales[slot].copy_(loop_ffn_scales[src_idx])
                        if (
                            v_res_lambdas is not None
                            and src_idx < v_res_lambdas.shape[0]
                            and slot < v_res_lambdas.shape[0]
                        ):
                            v_res_lambdas[slot].copy_(v_res_lambdas[src_idx])
                        if (
                            loop_gate_bias is not None
                            and src_idx < loop_gate_bias.shape[0]
                            and slot < loop_gate_bias.shape[0]
                        ):
                            loop_gate_bias[slot].copy_(loop_gate_bias[src_idx])
                        if (
                            loop_gate_temp is not None
                            and src_idx < loop_gate_temp.shape[0]
                            and slot < loop_gate_temp.shape[0]
                        ):
                            loop_gate_temp[slot].copy_(loop_gate_temp[src_idx])
            cfg.max_trained_loops = max(
                cfg.max_trained_loops, min(loop_max, int(cfg.max_loops))
            )
            model.cfg.max_trained_loops = cfg.max_trained_loops
    eval_loops_list = _parse_eval_loops(
        getattr(args, "eval_loops", 0),
        default_loop=loop_max,
        mixed_r_values=mixed_r_values if mixed_r_groups else None,
    )
    eval_loops = eval_loops_list[0] if eval_loops_list else loop_max

    ckpt_mode, _eff_ckpt_trigger_r, _eff_ckpt_from_loop = _configure_grad_checkpointing(
        model,
        cfg,
        ckpt_mode,
        ckpt_trigger_r=int(getattr(args, "ckpt_trigger_r", 4)),
        ckpt_from_loop=int(getattr(args, "ckpt_from_loop", 3)),
    )
    model.set_sdpa_backend(args.sdpa_backend)
    model.set_fused_ops(not args.no_fused_ops)
    model.to(device)

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)

    # Chat anchor (anti mode-collapse): general-chat micro-batches mixed into every
    # optimizer step alongside the verifiable math/BBH prompts.
    eff_max_seq_len = min(int(args.max_seq_len), int(cfg.max_seq_len))
    chat_anchor_mode = str(getattr(args, "chat_anchor_mode", "kl"))
    chat_anchor_weight = float(getattr(args, "chat_anchor_weight", 0.25))
    chat_anchor_jsonl = str(getattr(args, "chat_anchor_jsonl", "") or "")
    chat_anchor_items: list[tuple[list[int], list[int]]] = []
    if chat_anchor_jsonl:
        anchor_rows = load_chat_anchor_rows(chat_anchor_jsonl)
        # Cap prompt + completion at eff_max_seq_len (<= 2048) instead of using
        # cfg.max_seq_len - max_new_tokens with a fixed 512 completion cap.
        anchor_max_completion = max(1, min(512, eff_max_seq_len - 1))
        anchor_max_prompt = max(1, eff_max_seq_len - anchor_max_completion)
        chat_anchor_items = tokenize_chat_anchor_rows(
            anchor_rows,
            tokenizer,
            max_prompt_len=anchor_max_prompt,
            max_completion_len=anchor_max_completion,
        )
        print(
            f"[grpo] chat-anchor: loaded {len(chat_anchor_items)}/{len(anchor_rows)} row(s) "
            f"from {chat_anchor_jsonl} (mode={chat_anchor_mode}, weight={chat_anchor_weight}, "
            f"max_prompt={anchor_max_prompt}, max_completion={anchor_max_completion})",
            flush=True,
        )
        if not chat_anchor_items:
            raise ValueError(
                f"--chat-anchor-jsonl {chat_anchor_jsonl} produced 0 usable anchor rows"
            )
    chat_anchor_enabled = bool(chat_anchor_items) and chat_anchor_weight > 0.0
    anchor_rng = random.Random(int(args.seed) + 777)
    if resume_payload is not None and resume_payload.get("anchor_rng_state") is not None:
        try:
            anchor_rng.setstate(resume_payload["anchor_rng_state"])
        except Exception as exc:
            warnings.warn(
                f"[grpo-warn] could not restore anchor_rng_state ({exc}); using fresh seed",
                RuntimeWarning,
                stacklevel=2,
            )
    # Frozen chat-anchor ref logprobs keyed on (prompt, completion, effective
    # num_loops, temperature); persists across steps and epochs so anchor rows
    # redrawn from the finite pool never re-forward the frozen ref model.
    anchor_ref_logprob_cache: dict[tuple, torch.Tensor] = {}

    # Track reference + source checkpoint paths for deterministic KL resume and
    # stale-resume validation (source_ckpt_path is recorded even when kl_coef == 0).
    saved_ref_ckpt_path = (
        str(resume_payload.get("ref_ckpt_path") or "") if resume_payload is not None else ""
    )
    saved_source_ckpt_path = (
        str(resume_payload.get("source_ckpt_path") or "") if resume_payload is not None else ""
    )
    ref_ckpt_arg = str(getattr(args, "ref_ckpt", "") or "")
    if resume_payload is not None:
        # P1-10: on resume prefer the saved ref checkpoint over args.ckpt (which is
        # the policy source). Passing --ckpt without --ref-ckpt previously silently
        # switched the KL reference to the source checkpoint.
        if ref_ckpt_arg:
            ref_ckpt_path = ref_ckpt_arg
        elif saved_ref_ckpt_path:
            ref_ckpt_path = saved_ref_ckpt_path
            if (
                args.ckpt
                and saved_source_ckpt_path
                and not _same_path(saved_ref_ckpt_path, saved_source_ckpt_path)
            ):
                warnings.warn(
                    f"resume passed --ckpt {args.ckpt} without --ref-ckpt, but this run "
                    f"originally anchored KL to {saved_ref_ckpt_path} (source "
                    f"{saved_source_ckpt_path}); keeping the saved reference instead of "
                    "switching to the source checkpoint.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            ref_ckpt_path = saved_source_ckpt_path or (
                str(args.ckpt) if args.ckpt else ""
            )
        source_ckpt_path = (
            str(args.ckpt)
            if args.ckpt
            else (saved_source_ckpt_path or saved_ref_ckpt_path)
        )
    else:
        ref_ckpt_path = ref_ckpt_arg or (str(args.ckpt) if args.ckpt else "")
        source_ckpt_path = str(args.ckpt) if args.ckpt else ""

    # Content-hash provenance (v3.1): store source/ref checkpoint hashes in every
    # checkpoint and fail closed on resume if either file's content changed.
    source_ckpt_sha256 = _file_sha256(source_ckpt_path)
    ref_ckpt_sha256 = _file_sha256(ref_ckpt_path)
    if resume_payload is not None:
        saved_source_sha = str(resume_payload.get("source_ckpt_sha256") or "")
        saved_ref_sha = str(resume_payload.get("ref_ckpt_sha256") or "")
        if saved_source_sha and source_ckpt_path and source_ckpt_sha256 != saved_source_sha:
            raise ValueError(
                f"GRPO resume source checkpoint content hash mismatch: checkpoint "
                f"{resume_path} was created from {source_ckpt_path!r} with sha256 "
                f"{saved_source_sha}, but the current file has sha256 "
                f"{source_ckpt_sha256 or '<missing>'}. The source weights changed; "
                "use a fresh --out-dir or restore the original checkpoint."
            )
        if saved_ref_sha and ref_ckpt_path and ref_ckpt_sha256 != saved_ref_sha:
            raise ValueError(
                f"GRPO resume reference checkpoint content hash mismatch: checkpoint "
                f"{resume_path} anchored KL to {ref_ckpt_path!r} with sha256 "
                f"{saved_ref_sha}, but the current file has sha256 "
                f"{ref_ckpt_sha256 or '<missing>'}. Switching/modifying the KL reference "
                "mid-run is unsafe; use a fresh --out-dir or restore the original checkpoint."
            )

    def _engram_tables_identical(pol_mod: nn.Module, ref_mod: nn.Module) -> bool:
        pol_e = getattr(pol_mod, "engram_table", None)
        ref_e = getattr(ref_mod, "engram_table", None)
        if pol_e is None or ref_e is None:
            return False
        pol_sd = pol_e.state_dict()
        ref_sd = ref_e.state_dict()
        if pol_sd.keys() != ref_sd.keys():
            return False
        for k, t_pol in pol_sd.items():
            t_ref = ref_sd[k]
            if t_pol.shape != t_ref.shape or t_pol.dtype != t_ref.dtype:
                return False
            if not torch.equal(t_pol.detach().cpu(), t_ref.detach().cpu()):
                return False
        return True

    # Build frozen FP32 reference policy when the KL penalty or a KL chat anchor is active.
    ref_model: Optional[nn.Module] = None
    ref_device = torch.device("cpu") if args.ref_on_cpu else device
    need_ref_model = float(args.kl_coef) > 0.0 or (chat_anchor_enabled and chat_anchor_mode == "kl")
    if need_ref_model:
        if resume_payload is not None:
            if not ref_ckpt_path:
                raise ValueError(
                    "Cannot resume GRPO with kl_coef > 0 without a reference checkpoint: "
                    "this checkpoint records neither 'ref_ckpt_path' nor 'source_ckpt_path' "
                    "(legacy checkpoint). Resume from a checkpoint that records one of them, "
                    "or start a FRESH --out-dir with --ckpt <initial_sft_ckpt> (passing "
                    "--ckpt together with --resume is rejected by the stale-resume guard)."
                )
            ref_ckpt_p = Path(ref_ckpt_path)
            if not ref_ckpt_p.is_file():
                raise FileNotFoundError(
                    f"Reference checkpoint {ref_ckpt_path!r} required for kl_coef={args.kl_coef} "
                    f"does not exist."
                )
            init_payload = _safe_torch_load(ref_ckpt_p, map_location="cpu")
            ref_cfg = ModelConfig.from_dict(init_payload["config"])
            ref_cfg.sdpa_backend = args.sdpa_backend
            ref_cfg.use_fused_ops = not args.no_fused_ops
            ref_cfg.engram_dropout = 0.0
            # Ref cfg parity: mirror policy CLI overrides and loop-slot extension.
            _apply_grpo_cfg_overrides(ref_cfg)
            ref_model = build_model(ref_cfg, load_canon_from_tokenizer=False)
            _load_model_state_dict_v5_compat(ref_model, init_payload["model_state_dict"])
            ref_prev_max = (
                int(ref_cfg.max_trained_loops)
                if int(getattr(ref_cfg, "max_trained_loops", 0) or 0) > 0
                else int(getattr(ref_cfg, "default_num_loops", 1))
            )
            if cfg.is_looped and int(loop_max) > ref_prev_max:
                _extend_loop_slots_on_model(ref_model, ref_cfg, ref_prev_max, int(loop_max))
            # P0-14: never alias model.engram_table onto ref_model (mutable training
            # state / dropout / EMA buffers must stay strictly isolated on ref_model).
            ref_model.set_grad_checkpointing("none")
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            ref_model.to(device=ref_device, dtype=torch.float32)
        elif ref_ckpt_arg:
            # Fresh run with an explicit --ref-ckpt: anchor the KL reference to that
            # checkpoint (e.g. a clean post-SFT or WiSE-FT merge) instead of copying
            # the policy initialization.
            ref_ckpt_p = Path(ref_ckpt_arg)
            if not ref_ckpt_p.is_file():
                raise FileNotFoundError(
                    f"--ref-ckpt {ref_ckpt_arg!r} does not exist"
                )
            ref_payload = _safe_torch_load(ref_ckpt_p, map_location="cpu")
            ref_cfg = ModelConfig.from_dict(ref_payload["config"])
            ref_cfg.sdpa_backend = args.sdpa_backend
            ref_cfg.use_fused_ops = not args.no_fused_ops
            ref_cfg.engram_dropout = 0.0
            _apply_grpo_cfg_overrides(ref_cfg)
            ref_model = build_model(ref_cfg, load_canon_from_tokenizer=False)
            _load_model_state_dict_v5_compat(ref_model, ref_payload["model_state_dict"])
            ref_prev_max = (
                int(ref_cfg.max_trained_loops)
                if int(getattr(ref_cfg, "max_trained_loops", 0) or 0) > 0
                else int(getattr(ref_cfg, "default_num_loops", 1))
            )
            if cfg.is_looped and int(loop_max) > ref_prev_max:
                _extend_loop_slots_on_model(ref_model, ref_cfg, ref_prev_max, int(loop_max))
            # P0-14: keep ref_model.engram_table isolated from policy mutable state.
            ref_model.set_grad_checkpointing("none")
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            ref_model.to(device=ref_device, dtype=torch.float32)
            print(
                f"[grpo] KL reference anchored to --ref-ckpt {ref_ckpt_arg} "
                "(shared_engram=False)",
                flush=True,
            )
        else:
            ref_model = build_frozen_ref_model(
                model,
                cfg,
                device=ref_device,
                ref_dtype=torch.float32,
                share_engram=False,
            )

    # P1-15: apply FP8 linear training AFTER build_frozen_ref_model so the frozen
    # reference model never receives FP8-wrapped modules/buffers, and BEFORE
    # build_optimizer so optimizer param groups bind the converted weights.
    if bool(getattr(args, "fp8", False)):
        grpo_fp8_backend = str(getattr(args, "fp8_backend", "torchao"))
        grpo_fp8_recipe = str(getattr(args, "fp8_recipe", "auto"))
        if grpo_fp8_recipe == "auto":
            grpo_fp8_recipe = recommend_fp8_recipe(
                bool(getattr(cfg, "is_looped", False)),
                int(getattr(cfg, "default_num_loops", 1)),
            )
        fp8_stats = apply_fp8_training(
            model,
            recipe=grpo_fp8_recipe,
            fp8_backend=grpo_fp8_backend,
            dw_mode=resolve_fp8_dw_mode(getattr(args, "fp8_dw_mode", "bf16")),
        )
        print(
            f"[grpo-fp8] backend={grpo_fp8_backend} recipe={grpo_fp8_recipe} "
            f"converted={fp8_stats['converted']} skipped={fp8_stats['skipped']}",
            flush=True,
        )
        refresh_fp8_weights(model)
    param_counts = count_parameters(model)

    # P0-14: freeze Engram EMA zero-mean statistics on both policy and reference so
    # rollout old_logp == teacher-forced new_logp and ref_model stays strictly stationary.
    for _m_ema in (model, ref_model):
        _eng_ema = getattr(unwrap_model(_m_ema), "engram_table", None) if _m_ema is not None else None
        if _eng_ema is not None and hasattr(_eng_ema, "set_ema_update_active"):
            _eng_ema.set_ema_update_active(False)

    eff_engram_uni_lr_mult = _apply_engram_table_freeze(
        model,
        float(args.engram_lr_mult),
        getattr(args, "engram_uni_lr_mult", None),
    )

    _opt_extra_kw: dict[str, Any] = {}
    try:
        _opt_sig_params = inspect.signature(build_optimizer).parameters
    except (TypeError, ValueError):
        _opt_sig_params = {}
    _opt_has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in _opt_sig_params.values()
    )
    if "engram_uni_lr_mult" in _opt_sig_params or _opt_has_var_kw:
        _opt_extra_kw["engram_uni_lr_mult"] = eff_engram_uni_lr_mult
    if "engram_lazy_lion" in _opt_sig_params or _opt_has_var_kw:
        _opt_extra_kw["engram_lazy_lion"] = bool(getattr(args, "engram_lazy_lion", False))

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
        embed_lr_mult=float(getattr(args, "embed_lr_mult", 0.15)),
        engram_ple_lr_mult=float(getattr(args, "engram_ple_lr_mult", 0.1)),
        loop_ctrl_lr_mult=float(getattr(args, "loop_ctrl_lr_mult", 1.0)),
        engram_sparse_adamw=bool(getattr(args, "engram_sparse_adamw", False)),
        **_opt_extra_kw,
    )
    # Device-side non-finite skip: optimizers whose step() accepts found_inf
    # (MuonAdamW) no-op a non-finite step exactly, with zero host syncs, so the
    # per-step `.item()` grad-norm reads below are unnecessary on that path.
    _step_takes_found_inf = "found_inf" in inspect.signature(optimizer.step).parameters
    _raw_grpo_init = unwrap_model(model)
    _oec_fn = getattr(_raw_grpo_init, "center_output_embeddings_", None)
    _oec_takes_skip = callable(_oec_fn) and ("skip" in inspect.signature(_oec_fn).parameters)
    _quad_proj_fn = getattr(_raw_grpo_init, "project_quad_c_det_", None)
    _quad_proj_takes_skip = callable(_quad_proj_fn) and (
        "skip" in inspect.signature(_quad_proj_fn).parameters
    )

    start_step = 0
    tokens_seen = 0
    if resume_payload is not None:
        # P0-13: fail closed on weights-only checkpoints or missing/invalid optimizer
        # state instead of silently falling back to a cold optimizer.
        if bool(resume_payload.get("weights_only_checkpoint")):
            raise ValueError(
                f"Cannot --resume from weights-only checkpoint {resume_path} "
                "(weights_only_checkpoint=True; optimizer state was omitted). "
                "Start a fresh run with --ckpt instead."
            )
        saved_opt_sd = resume_payload.get("optimizer_state_dict")
        if not isinstance(saved_opt_sd, dict):
            raise ValueError(
                f"Cannot --resume from checkpoint {resume_path}: missing or invalid "
                f"'optimizer_state_dict' (got {type(saved_opt_sd).__name__}). "
                "Start a fresh run with --ckpt instead of resetting optimizer state."
            )
        opt_status = load_optimizer_state_compat(
            optimizer,
            saved_opt_sd,
            unwrap_model(model),
            saved_model_sd=resume_payload.get("model_state_dict"),
        )
        if scaler.is_enabled() and resume_payload.get("scaler_state_dict") is not None:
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

    ema_decay = float(getattr(args, "ema_decay", 0.0))
    ema_shadow: Optional[dict[str, torch.Tensor]] = None
    if ema_decay > 0.0:
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"--ema-decay must be in (0, 1), got {ema_decay}")
        saved_ema = resume_payload.get("ema_state_dict") if resume_payload is not None else None
        if isinstance(saved_ema, dict) and saved_ema:
            ema_shadow = {}
            for n, p in unwrap_model(model).named_parameters():
                if not p.requires_grad:
                    continue
                sv = saved_ema.get(n)
                if sv is None or tuple(sv.shape) != tuple(p.shape):
                    sv = p.detach().to(dtype=torch.float32).clone()
                else:
                    sv = sv.detach().to(device=p.device, dtype=torch.float32).clone()
                ema_shadow[n] = sv
        else:
            ema_shadow = _init_ema_shadow_grpo(model)
        print(
            f"[grpo] EMA shadow active: decay={ema_decay} params={len(ema_shadow)}",
            flush=True,
        )

    contamination_filter: Optional[ContaminationFilter] = None
    if args.eval_cache_dir:
        # P1-6: fail closed. An explicitly requested decontam index that loads zero eval
        # items must abort instead of silently disabling contamination filtering.
        contamination_filter = ContaminationFilter(fail_closed=True)
        loaded = contamination_filter.load_eval_cache_dir(args.eval_cache_dir)
        if loaded <= 0:
            raise ValueError(
                f"--eval-cache-dir {args.eval_cache_dir!r} loaded 0 eval prompts; the "
                f"contamination guard would be silently INACTIVE. Pass a directory with "
                f"eval_reasoning.py JSON caches, or omit --eval-cache-dir to explicitly "
                f"disable decontamination."
            )
        print(f"[grpo] loaded {loaded:,d} eval prompts for zero-contamination guard", flush=True)

    families = tuple(f.strip() for f in args.task_families.split(",") if f.strip())
    use_curriculum = getattr(args, "curriculum", "tiered") == "tiered"
    # RL-7: deterministic holdout slice of the JSONL prompt pool (never sampled in
    # training) for the train-vs-holdout reward-gap monitor.
    holdout_frac = float(getattr(args, "holdout_frac", 0.0))
    if holdout_frac > 0.0 and not args.prompt_jsonl:
        print(
            "[grpo-warn] --holdout-frac requires --prompt-jsonl; no JSONL prompts to "
            "hold out, disabling the holdout reward-gap monitor.",
            flush=True,
        )
        holdout_frac = 0.0
    family_weights = _parse_family_weights(getattr(args, "family_weights", ""))
    if family_weights:
        unknown_fams = sorted(set(family_weights) - set(families))
        if unknown_fams:
            warnings.warn(
                f"--family-weights entries not in --task-families: {unknown_fams}",
                RuntimeWarning,
                stacklevel=2,
            )
    pool_seed = (
        int(resume_payload.get("pool_seed", args.seed))
        if resume_payload is not None
        else int(args.seed)
    )
    exclude_jsonl_sources = tuple(
        s.strip()
        for s in str(getattr(args, "exclude_jsonl_sources", "") or "").split(",")
        if s.strip()
    )
    pool = VerifiablePromptPool(
        families=families,
        family_weights=family_weights,
        prompt_jsonl=args.prompt_jsonl,
        jsonl_prob=args.jsonl_prob,
        contamination_filter=contamination_filter,
        use_curriculum=use_curriculum,
        seed=pool_seed,
        holdout_frac=holdout_frac,
        exclude_jsonl_sources=exclude_jsonl_sources,
        include_circular_gt_sources=bool(
            getattr(args, "include_circular_gt_sources", False)
        ),
    )
    if resume_payload is not None and resume_payload.get("pool_rng_state") is not None:
        try:
            pool.rng.setstate(resume_payload["pool_rng_state"])
        except Exception as exc:
            warnings.warn(
                f"[grpo-warn] could not restore pool_rng_state ({exc}); using pool_seed={pool_seed}",
                RuntimeWarning,
                stacklevel=2,
            )

    # RL-6: EMA band-pass difficulty curriculum (opt-in), restored exactly on resume.
    # Gate P2-5: explicit CLI --ema-curriculum-alpha / --ema-target-pass win over
    # checkpoint values; otherwise the checkpoint values are kept, else defaults.
    ema_curriculum: Optional[EMACurriculum] = None
    if bool(getattr(args, "ema_curriculum", False)):
        saved_ema_state = (
            resume_payload.get("ema_curriculum_state")
            if resume_payload is not None
            else None
        )
        cli_alpha = getattr(args, "ema_curriculum_alpha", None)
        cli_target = getattr(args, "ema_target_pass", None)
        ema_alpha = (
            float(cli_alpha)
            if cli_alpha is not None
            else float((saved_ema_state or {}).get("alpha", 0.1))
        )
        ema_target = (
            float(cli_target)
            if cli_target is not None
            else float((saved_ema_state or {}).get("target_pass", 0.5))
        )
        ema_curriculum = EMACurriculum(alpha=ema_alpha, target_pass=ema_target)
        if saved_ema_state is not None:
            # Stats/counts only: hparams were resolved above (CLI > ckpt > default).
            ema_curriculum.load_state_dict(saved_ema_state)
            # Gate P2-5: drop stale state for families no longer active (e.g. removed
            # from --task-families between runs); JSONL source families stay active.
            active_families = set(families) | {p.family for p in pool.jsonl_prompts} | {
                p.family for p in pool.holdout_prompts
            }
            n_pruned = ema_curriculum.prune_inactive_families(active_families)
            print(
                f"[grpo-resume] restored EMA curriculum state "
                f"({len(ema_curriculum.stats)} (family, tier) keys, alpha={ema_curriculum.alpha}, "
                f"target_pass={ema_curriculum.target_pass}, pruned {n_pruned} stale keys)",
                flush=True,
            )
    # Gate P1-4b/P2-6: periodic holdout monitor eval sets. BOTH the holdout slice
    # and a fixed deterministic train-JSONL slice are evaluated under the exact same
    # greedy/eval_loops protocol (apples-to-apples gap), capped at --eval-samples and
    # drawn as deterministic seeded subsamples (stable across resume, not raw row
    # order). --eval-samples 0 cleanly disables the monitor.
    holdout_eval_prompts: list[GRPOPrompt] = []
    train_slice_eval_prompts: list[GRPOPrompt] = []
    eval_samples_cap = int(getattr(args, "eval_samples", 0))
    if holdout_frac > 0.0 and pool.holdout_prompts:
        if eval_samples_cap > 0:
            cap = max(1, eval_samples_cap)
            holdout_eval_prompts = VerifiablePromptPool.deterministic_subsample(
                pool.holdout_prompts, cap, seed=args.seed + 777_777
            )
            train_slice_eval_prompts = VerifiablePromptPool.deterministic_subsample(
                pool.jsonl_prompts, cap, seed=args.seed + 888_888
            )
        else:
            print(
                "[grpo-warn] --holdout-frac set but --eval-samples 0; disabling the "
                "holdout reward-gap monitor (pass --eval-samples > 0 to enable it).",
                flush=True,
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
    grpo_epochs = max(1, int(getattr(args, "grpo_epochs", 1)))
    total_opt_steps = total_steps * grpo_epochs
    warmup_steps, decay_steps = _resolve_grpo_lr_steps(
        total_opt_steps, float(args.warmup_frac), float(args.decay_frac)
    )
    metrics_path = out_dir / "metrics_grpo.jsonl"

    rollout_stop_ids, _rollout_pad_id = _resolve_stop_ids(tokenizer)
    mask_overlong = bool(getattr(args, "mask_overlong", True))
    # Never mask an unclosed <think> out of the gradient on the training path:
    # its loop penalty must reach the advantages (CLI default False).
    mask_unclosed_think = bool(getattr(args, "mask_unclosed_think", False))
    think_mode = str(getattr(args, "think_mode", "none"))
    if think_mode not in ("none", "optional", "required"):
        raise ValueError(f"Unsupported think_mode {think_mode!r} (expected none|optional|required)")
    _clamp_max_think_tokens(args, think_mode)
    adv_norm = str(getattr(args, "adv_norm", "dr_grpo"))
    loss_norm = str(getattr(args, "loss_norm", "const_max_len"))
    clip_low = float(getattr(args, "clip_low", getattr(args, "clip_eps", 0.2)))
    clip_high = float(getattr(args, "clip_high", getattr(args, "clip_eps", 0.28)))
    max_resample_attempts = int(getattr(args, "max_resample_attempts", 4))
    rollout_micro_batch = max(1, int(getattr(args, "rollout_micro_batch", 1)))
    max_partial_credit = float(getattr(args, "max_partial_credit", 0.0))
    entropy_coef = float(getattr(args, "entropy_coef", 0.0) or 0.0)
    dual_clip_val = getattr(args, "dual_clip", 3.0)
    dual_clip = None if dual_clip_val is None else float(dual_clip_val)
    log_ratio_clamp = float(getattr(args, "log_ratio_clamp", 5.0))
    kl_clamp_low = float(getattr(args, "kl_clamp_low", -4.0))
    kl_clamp_high = float(getattr(args, "kl_clamp_high", 2.0))
    opt_step = int(resume_payload.get("opt_step", start_step)) if resume_payload is not None else start_step

    # Config snapshot provenance: persisted in every checkpoint and compared on
    # resume so changing KL/anchor/sampling/loss settings mid-run fails closed.
    grpo_config_snapshot: dict[str, Any] = {
        "variant": str(cfg.variant),
        "kl_coef": float(args.kl_coef),
        "chat_anchor_mode": str(chat_anchor_mode),
        "chat_anchor_weight": float(chat_anchor_weight),
        "chat_anchor_jsonl": str(chat_anchor_jsonl),
        "ratio_mode": str(ratio_mode),
        "loss_norm": str(loss_norm),
        "adv_norm": str(adv_norm),
        "clip_low": float(clip_low),
        "clip_high": float(clip_high),
        "dual_clip": float(dual_clip) if dual_clip is not None else 0.0,
        "log_ratio_clamp": float(log_ratio_clamp),
        "kl_clamp_low": float(kl_clamp_low),
        "kl_clamp_high": float(kl_clamp_high),
        "entropy_coef": float(entropy_coef),
        "grpo_epochs": int(grpo_epochs),
        "max_new_tokens": int(args.max_new_tokens),
        "max_seq_len": int(args.max_seq_len),
        "max_think_tokens": int(args.max_think_tokens),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "think_mode": str(think_mode),
        "format_bonus": float(args.format_bonus),
        "soft_think_tokens": int(args.soft_think_tokens),
        "max_length_penalty": float(args.max_length_penalty),
        "loop_penalty": float(args.loop_penalty),
        "max_partial_credit": float(max_partial_credit),
        "loop_cost_coef": float(loop_cost_coef),
        "mixed_r_groups": bool(mixed_r_groups),
        "mixed_r_values": [int(v) for v in mixed_r_values],
        "loop_min": int(loop_min),
        "loop_max": int(loop_max),
        "engram_lr_mult": float(args.engram_lr_mult),
        "engram_uni_lr_mult": (
            float(args.engram_uni_lr_mult)
            if getattr(args, "engram_uni_lr_mult", None) is not None
            else None
        ),
        "embed_lr_mult": float(getattr(args, "embed_lr_mult", 0.15)),
        "engram_ple_lr_mult": float(getattr(args, "engram_ple_lr_mult", 0.1)),
        "loop_ctrl_lr_mult": float(getattr(args, "loop_ctrl_lr_mult", 1.0)),
        "lr": float(args.lr),
        "optimizer": str(args.optimizer),
        "lr_schedule": str(args.lr_schedule),
        "warmup_frac": float(args.warmup_frac),
        "decay_frac": float(args.decay_frac),
        "min_lr_ratio": float(args.min_lr_ratio),
        "task_families": list(families),
        "jsonl_prob": float(args.jsonl_prob),
        "curriculum": str(getattr(args, "curriculum", "tiered")),
        "holdout_frac": float(holdout_frac),
        "use_fused_logprob": str(getattr(args, "use_fused_logprob", "auto")),
        "ema_curriculum": bool(ema_curriculum is not None),
        "conformal_decay_floor": getattr(cfg, "conformal_decay_floor", None),
        "engram_pre_coda_loop_decay": getattr(cfg, "engram_pre_coda_loop_decay", None),
    }
    if resume_payload is not None:
        saved_snapshot = resume_payload.get("grpo_config_snapshot") or resume_payload.get(
            "config_snapshot"
        )
        if isinstance(saved_snapshot, dict):
            diffs = sorted(
                k
                for k in set(saved_snapshot) | set(grpo_config_snapshot)
                if saved_snapshot.get(k) != grpo_config_snapshot.get(k)
            )
            if diffs:
                raise ValueError(
                    f"GRPO resume config snapshot mismatch for checkpoint {resume_path}: "
                    f"changed key(s) {diffs}. Changing KL/anchor/sampling/loss/curriculum "
                    "settings on resume is rejected fail-closed; start a fresh --out-dir "
                    "for intentional recipe changes."
                )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "grpo_provenance.json").write_text(
            json.dumps(grpo_config_snapshot, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    print(
        f"[grpo] variant={cfg.variant} steps={start_step}->{total_steps} "
        f"prompts={args.prompts_per_step}xG={args.group_size} max_new={args.max_new_tokens} "
        f"loops={loop_min}..{loop_max} adv={adv_norm} loss={loss_norm} "
        f"clip=[{clip_low:.2f},{clip_high:.2f}] epochs={args.grpo_epochs} "
        f"resample={max_resample_attempts} kl_coef={args.kl_coef} ckpt={ckpt_mode} device={device} "
        f"ratio_mode={ratio_mode} mixed_r={mixed_r_groups}{mixed_r_values if mixed_r_groups else ''} "
        f"ema_curriculum={ema_curriculum is not None} holdout_frac={holdout_frac}",
        flush=True,
    )

    rollout_gen = torch.Generator(device=device)
    rollout_gen.manual_seed(args.seed + 10_000 + start_step)
    use_cudagraph_decode = bool(getattr(args, "cudagraph_decode", True))
    rollout_compute_dtype = amp_dtype if use_amp else torch.float32
    rollout_decode_runner: Optional[CUDAGraphDecodeRunner] = (
        CUDAGraphDecodeRunner(
            model,
            enabled=use_cudagraph_decode,
            dtype=rollout_compute_dtype,
            device=device,
            max_seq_len=eff_max_seq_len,
            max_kv_bytes=getattr(args, "decode_max_kv_bytes", None),
            max_entries=int(getattr(args, "decode_max_entries", 32)),
        )
        if (use_cudagraph_decode and device.type == "cuda" and CUDAGraphDecodeRunner.is_model_compatible(model))
        else None
    )
    if resume_payload is not None:
        saved_rg_state = resume_payload.get("rollout_gen_state")
        if isinstance(saved_rg_state, torch.Tensor):
            saved_rg_state = saved_rg_state.to(device="cpu", dtype=torch.uint8)
            if saved_rg_state.numel() == rollout_gen.get_state().numel():
                rollout_gen.set_state(saved_rg_state)
            else:
                warnings.warn(
                    "[grpo-warn] saved rollout_gen_state numel mismatch; leaving the rollout "
                    "generator freshly seeded (sample stream differs from pre-crash)",
                    RuntimeWarning,
                    stacklevel=2,
                )

    keep_decay_ckpts = bool(getattr(args, "keep_decay_ckpts", False))
    decay_start_step = (
        max(warmup_steps, total_opt_steps - decay_steps)
        if args.lr_schedule == "wsd"
        else total_opt_steps + 1
    )

    reward_history: list[float] = []
    loss_history: list[float] = []
    eval_history: list[dict[str, Any]] = []
    zero_var_skipped_history: list[int] = []
    effective_groups_history: list[int] = []
    consecutive_empty_steps = 0
    t_log = time.perf_counter()

    def _grpo_extra_ckpt_meta() -> dict[str, Any]:
        meta: dict[str, Any] = {
            "loop_range": {"min": loop_min, "max": loop_max},
            "stage": "grpo",
            "opt_step": opt_step,
            "ref_ckpt_path": ref_ckpt_path,
            "source_ckpt_path": source_ckpt_path,
            "source_ckpt_sha256": source_ckpt_sha256,
            "ref_ckpt_sha256": ref_ckpt_sha256,
            "grpo_config_snapshot": grpo_config_snapshot,
            "config_snapshot": grpo_config_snapshot,
            "rollout_gen_state": rollout_gen.get_state().cpu(),
            "pool_rng_state": pool.rng.getstate(),
            "pool_seed": int(pool_seed),
            "anchor_rng_state": anchor_rng.getstate(),
            "ema_curriculum_state": (
                ema_curriculum.state_dict() if ema_curriculum is not None else None
            ),
        }
        if ema_shadow is not None:
            meta["ema_decay"] = ema_decay
            meta["ema_state_dict"] = _save_ema_shadow_grpo(ema_shadow)
        return meta

    for step in range(start_step + 1, total_steps + 1):
        # Drive LR schedule and curriculum strictly from `opt_step` so skipped zero-var steps
        # do not advance LR decay or curriculum progression.
        lr_mult = get_lr_multiplier(
            args.lr_schedule,
            opt_step,
            total_opt_steps,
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
            (min(1.0, opt_step / float(max(1, total_opt_steps - 1))) if total_opt_steps > 1 else 0.0)
            if use_curriculum
            else None
        )

        # 1-2. DAPO dynamic sampling: sample prompts, generate G rollouts (+ exact old_logprobs),
        #      score & filter zero-var / all-0 / all-1 groups.
        def _gen_fn(batch_prompts: list[GRPOPrompt]):
            if mixed_r_groups:
                # RL-4: sample each rollout's own loop depth r_i. Python `random`
                # (checkpointed via rng_state) keeps resume deterministic.
                g_size = int(args.group_size)
                rs_flat = [
                    random.choice(mixed_r_values)
                    for _ in range(len(batch_prompts) * g_size)
                ]
                (
                    prompt_id_list,
                    grouped_comps,
                    grouped_lps,
                    grouped_caps,
                ) = generate_grouped_rollouts(
                    model,
                    tokenizer,
                    batch_prompts,
                    group_size=g_size,
                    rollout_batch_size=args.rollout_batch_size,
                    max_new_tokens=args.max_new_tokens,
                    max_seq_len=eff_max_seq_len,
                    num_loops=None,
                    num_loops_per_rollout=rs_flat,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    generator=rollout_gen,
                    return_logprobs=True,
                    cudagraph_decode=use_cudagraph_decode,
                    decode_runner=rollout_decode_runner,
                    compute_dtype=rollout_compute_dtype,
                    finish_check_every=int(getattr(args, "finish_check_every", 4)),
                    prefix_share_prefill=bool(getattr(args, "prefix_share_prefill", False)),
                    return_step_caps=True,
                    decode_max_kv_bytes=getattr(args, "decode_max_kv_bytes", None),
                    decode_max_entries=int(getattr(args, "decode_max_entries", 32)),
                )
                grouped_rs = [
                    [rs_flat[p * g_size + gi] for gi in range(g_size)]
                    for p in range(len(batch_prompts))
                ]
                return prompt_id_list, grouped_comps, grouped_lps, grouped_rs, grouped_caps
            (
                prompt_id_list,
                grouped_comps,
                grouped_lps,
                grouped_caps,
            ) = generate_grouped_rollouts(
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
                return_logprobs=True,
                cudagraph_decode=use_cudagraph_decode,
                decode_runner=rollout_decode_runner,
                compute_dtype=rollout_compute_dtype,
                finish_check_every=int(getattr(args, "finish_check_every", 4)),
                prefix_share_prefill=bool(getattr(args, "prefix_share_prefill", False)),
                return_step_caps=True,
                decode_max_kv_bytes=getattr(args, "decode_max_kv_bytes", None),
                decode_max_entries=int(getattr(args, "decode_max_entries", 32)),
            )  # type: ignore[assignment]
            return prompt_id_list, grouped_comps, grouped_lps, None, grouped_caps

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
                think_mode=think_mode,
            )

        dyn = collect_dynamic_rollout_groups(
            pool,
            n_slots=args.prompts_per_step,
            max_resample_attempts=max_resample_attempts,
            step_frac=step_frac,
            generate_fn=_gen_fn,
            score_fn=_score_fn,
            mask_overlong=mask_overlong,
            mask_unclosed_think=mask_unclosed_think,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=eff_max_seq_len,
            stop_ids=rollout_stop_ids,
            score_error_penalty=args.loop_penalty,
            loop_cost_coef=loop_cost_coef,
            key_weight_fn=(
                (
                    lambda pr: ema_curriculum.prompt_weight(
                        pr, G=int(args.group_size)
                    )
                )
                if ema_curriculum is not None
                else None
            ),
        )
        if ema_curriculum is not None:
            # Hierarchical per-key bandit: ONE aggregated observation per slot
            # across resample attempts (also updates legacy EMA stats/counts).
            bandit_records = dyn.get("bandit_records") or []
            if bandit_records:
                ema_curriculum.update_many_slots(bandit_records)
            else:
                ema_curriculum.update_many_groups(dyn.get("group_pass_records") or [])
        effective_groups_list = dyn["effective_groups"]
        effective_old_lps = dyn.get("effective_group_old_logprobs")
        effective_rs = dyn.get("effective_group_num_loops")
        zero_var_skipped = int(dyn["zero_var_skipped"])
        discarded_groups = int(dyn.get("discarded_groups", zero_var_skipped))
        total_resample_attempts = int(dyn.get("total_resample_attempts", 0))
        n_effective_groups = len(effective_groups_list)
        all_rewards = dyn["all_rewards"]
        n_correct = int(dyn["n_correct"])
        n_fmt = int(dyn["n_fmt"])
        n_loop = int(dyn["n_loop"])
        n_unclosed = int(dyn["n_unclosed"])
        step_comp_tokens = int(dyn["total_comp_tokens"])
        n_generated = int(dyn.get("n_generated", 0))
        n_generated_correct = int(dyn.get("n_generated_correct", 0))
        n_generated_unclosed = int(dyn.get("n_generated_unclosed", 0))
        overlong_excluded_rollouts = int(dyn.get("overlong_excluded_rollouts", 0))
        zero_truncated_rollouts = int(dyn.get("zero_truncated_rollouts", 0))
        zero_truncated_groups = int(dyn.get("zero_truncated_groups", 0))
        accepted_family_hist = dict(dyn.get("accepted_family_hist") or {})

        # P1-10: consecutive-skip warning so a low-solve-rate deadlock cannot stay silent.
        if n_effective_groups == 0:
            consecutive_empty_steps += 1
            if consecutive_empty_steps >= 3:
                print(
                    f"[grpo-warn] step={step} {consecutive_empty_steps} consecutive steps with "
                    f"0 effective groups (low solve rate / all rollouts overlong); opt_step "
                    f"frozen at {opt_step} so lr/curriculum do not advance",
                    flush=True,
                )
        else:
            consecutive_empty_steps = 0

        # RL-4: each rollout item stores its own num_loops=r_i (None = shared
        # step_num_loops) so every old/ref/new forward can run at the matching depth.
        rollout_items: list[tuple] = []
        loop_adjustments_all = dyn.get("effective_group_loop_adjustments") or []
        for g_i, (_, p_ids, comps, group_rbs, group_rewards) in enumerate(effective_groups_list):
            # Raw-reward advantages first (DAPO/Dr.GRPO), THEN zero-mean loop-cost
            # shaping among correct (correct_reward > 0) rollouts only.
            advs = compute_group_advantages(
                group_rewards,
                adv_norm=adv_norm,
                adv_clip=args.adv_clip,
            )
            g_rs = (
                effective_rs[g_i]
                if (effective_rs is not None and g_i < len(effective_rs))
                else None
            )
            loop_adj = (
                list(loop_adjustments_all[g_i])
                if g_i < len(loop_adjustments_all)
                else None
            )
            if loop_adj is None:
                loop_adj = compute_loop_cost_adjustments(
                    [bool(rb.correct) for rb in group_rbs],
                    g_rs,
                    loop_cost_coef,
                    correct_rewards=[float(rb.correct_reward) for rb in group_rbs],
                )
            if loop_cost_coef != 0.0 and any(v != 0.0 for v in loop_adj):
                advs = [float(a) + float(d) for a, d in zip(advs, loop_adj)]
            g_old_lps = (
                effective_old_lps[g_i]
                if (effective_old_lps is not None and g_i < len(effective_old_lps))
                else None
            )
            for c_i, (comp_ids, adv, rb) in enumerate(zip(comps, advs, group_rbs)):
                # Zero-advantage rollouts must not enter cached_rollouts / the
                # loss denominator (they would dilute gradients and apply pure
                # KL to uncontributed rollouts).
                if comp_ids and abs(float(adv)) > 1e-12:
                    pre_old_lp = (
                        g_old_lps[c_i]
                        if (g_old_lps is not None and c_i < len(g_old_lps))
                        else None
                    )
                    r_i = g_rs[c_i] if (g_rs is not None and c_i < len(g_rs)) else None
                    rollout_items.append((p_ids, comp_ids, adv, rb, pre_old_lp, r_i))

        tokens_seen += step_comp_tokens
        mean_reward = sum(all_rewards) / max(1, len(all_rewards))
        reward_history.append(mean_reward)
        zero_var_skipped_history.append(zero_var_skipped)
        effective_groups_history.append(n_effective_groups)

        # 3. Reuse sampling-captured old_logprobs (with batched fallback if absent) &
        #    compute batched ref_logprobs when KL penalty is active. RL-4: every
        #    forward runs at each rollout's own r_i (grouped by effective loop depth
        #    because one batched forward takes a single num_loops).
        eff_temp = float(args.temperature) if args.temperature > 0.0 else 1.0

        def _logps_grouped_by_r(model_obj, items, dev, ac):
            """Completion logprobs for `(p_ids, comp_ids, r_i)` items, grouped by r."""
            results: list[Optional[torch.Tensor]] = [None] * len(items)
            by_r: dict[Optional[int], list[int]] = {}
            for i, it in enumerate(items):
                r_i = it[2]
                by_r.setdefault(r_i if r_i is not None else step_num_loops, []).append(i)
            for eff_r, idxs in by_r.items():
                # Sort each r-group by total length before chunking: right-padding
                # inside compute_completion_logprobs_batch is causally invariant, so
                # length-homogeneous micro-batches cut pad compute with zero numeric
                # change (results are written back by original index).
                idxs.sort(key=lambda i: len(items[i][0]) + len(items[i][1]))
                for start in range(0, len(idxs), rollout_micro_batch):
                    chunk_idxs = idxs[start : start + rollout_micro_batch]
                    batch_lps = compute_completion_logprobs_batch(
                        model_obj,
                        [items[i][0] for i in chunk_idxs],
                        [items[i][1] for i in chunk_idxs],
                        num_loops=eff_r,
                        device=dev,
                        autocast_ctx=ac,
                        logprob_chunk_size=args.logprob_chunk_size,
                        temperature=eff_temp,
                        use_fused_logprob=args.use_fused_logprob,
                    )
                    for i, lp in zip(chunk_idxs, batch_lps):
                        results[i] = lp
            return results

        model.eval()
        cached_rollouts: list[tuple] = []
        with torch.no_grad():
            old_lp_list: list[Optional[torch.Tensor]] = [
                (
                    it[4].to(device=device, dtype=torch.float32).detach()
                    if (it[4] is not None and it[4].numel() == len(it[1]))
                    else None
                )
                for it in rollout_items
            ]
            missing_old_idx = [i for i, lp in enumerate(old_lp_list) if lp is None]
            if missing_old_idx:
                missing_items = [
                    (rollout_items[i][0], rollout_items[i][1], rollout_items[i][5])
                    for i in missing_old_idx
                ]
                filled_old = _logps_grouped_by_r(model, missing_items, device, autocast_ctx)
                for i, lp in zip(missing_old_idx, filled_old):
                    old_lp_list[i] = lp.detach() if lp is not None else None

            ref_lp_list: list[Optional[torch.Tensor]] = [None] * len(rollout_items)
            if ref_model is not None and args.kl_coef > 0.0 and rollout_items:
                ref_ac = (
                    (lambda: torch.amp.autocast(device_type="cuda", dtype=amp_dtype))
                    if (ref_device.type == "cuda" and use_amp)
                    else nullcontext
                )
                ref_items = [(it[0], it[1], it[5]) for it in rollout_items]
                filled_ref = _logps_grouped_by_r(ref_model, ref_items, ref_device, ref_ac)
                for i, rlp in enumerate(filled_ref):
                    ref_lp_list[i] = rlp.to(device=device).detach() if rlp is not None else None

            for it, old_lp, ref_lp in zip(rollout_items, old_lp_list, ref_lp_list):
                assert old_lp is not None
                # RL-4: cache the per-rollout loop depth alongside the logprobs.
                cached_rollouts.append((it[0], it[1], it[2], old_lp, ref_lp, it[5]))

        # 4. Clipped DAPO / Dr. GRPO policy updates (microbatched logprob accumulation)
        model.train()
        step_loss_val = 0.0
        step_kl_val = 0.0
        step_clip_val = 0.0
        step_anchor_loss_val = 0.0
        step_anchor_kl_val = 0.0
        step_anchor_tok_sum = 0
        step_anchor_item_count = 0
        step_entropy_val = 0.0
        step_entropy_count = 0
        n_updates = 0
        step_did_opt = False
        # P1-8: on-device accumulator of REAL (non-found_inf-skipped) optimizer
        # steps this outer step; read host-side once below so a fully-skipped
        # step never projects quad_c_det / refreshes FP8 / syncs decode weights /
        # advances opt_step (which drives the LR schedule and curriculum).
        real_steps_t = torch.zeros((), dtype=torch.float32, device=device)

        if cached_rollouts and n_effective_groups > 0:
            # P1-10: denominator recomputed over the rollouts actually included in the
            # loss (after overlong masking) so excluded rollouts never dilute gradients;
            # zero-advantage rollouts are excluded from the denominator too.
            denom = float(
                sum(1 for it in cached_rollouts if abs(float(it[2])) > 1e-12)
            )
            denom = max(1.0, denom)
            for epoch_idx in range(grpo_epochs):
                # Advance LR per optimizer update (grpo_epochs=1 => one update per
                # outer step; epochs>1 still counts each epoch update on-schedule).
                lr_mult_ep = get_lr_multiplier(
                    args.lr_schedule,
                    opt_step + epoch_idx,
                    total_opt_steps,
                    warmup_steps,
                    decay_steps,
                    args.min_lr_ratio,
                    wsd_decay_shape=args.wsd_decay_shape,
                )
                for group in optimizer.param_groups:
                    group["lr"] = float(group.get("base_lr", args.lr)) * lr_mult_ep
                optimizer.zero_grad(set_to_none=True)
                ep_out = accumulate_grpo_microbatch_grads(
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
                    temperature=eff_temp,
                    ratio_mode=ratio_mode,
                    cispo_clip_low=cispo_clip_low,
                    use_fused_logprob=args.use_fused_logprob,
                    log_ratio_clamp=log_ratio_clamp,
                    dual_clip=dual_clip,
                    kl_clamp_low=kl_clamp_low,
                    kl_clamp_high=kl_clamp_high,
                    entropy_coef=entropy_coef,
                    return_entropy=bool(entropy_coef > 0.0),
                )
                if entropy_coef > 0.0:
                    ep_loss, ep_kl, ep_clip, ep_ent = ep_out
                else:
                    ep_loss, ep_kl, ep_clip = ep_out
                    ep_ent = 0.0
                step_entropy_val += float(ep_ent)
                step_entropy_count += 1

                if chat_anchor_enabled:
                    # Anti mode-collapse anchor: mix general-chat micro-batches into
                    # the same zero_grad -> backward -> step cycle as the GRPO loss.
                    anchor_batch = sample_chat_anchor_batch(
                        chat_anchor_items, int(args.chat_anchor_batch_size), anchor_rng
                    )
                    a_loss, a_kl = accumulate_chat_anchor_grads(
                        model,
                        ref_model,
                        anchor_batch,
                        mode=chat_anchor_mode,
                        weight=chat_anchor_weight,
                        num_loops=step_num_loops,
                        device=device,
                        ref_device=ref_device,
                        autocast_ctx=autocast_ctx,
                        logprob_chunk_size=args.logprob_chunk_size,
                        # P1-21: anchor is evaluated at T=1.0 and normalized by
                        # max_new_tokens to match the GRPO loss scale.
                        temperature=1.0,
                        scaler=scaler,
                        ref_logprob_cache=anchor_ref_logprob_cache,
                        max_new_tokens=args.max_new_tokens,
                        use_fused_logprob=args.use_fused_logprob,
                    )
                    step_anchor_loss_val += a_loss
                    step_anchor_kl_val += a_kl
                    step_anchor_tok_sum += sum(len(c) for _, c in anchor_batch)
                    step_anchor_item_count += len(anchor_batch)

                step_ok = True
                step_nonfinite: Optional[torch.Tensor] = None
                if args.grad_clip > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if not scaler.is_enabled():
                        # Device-side flag: found_inf-capable optimizers no-op the step
                        # exactly with zero host syncs, so the .item() read is only needed
                        # for legacy optimizers without found_inf support.
                        step_nonfinite = ~torch.isfinite(total_norm.detach().float().reshape(()))
                        if not _step_takes_found_inf and not bool(torch.isfinite(total_norm).item()):
                            step_ok = False
                            print(
                                f"[grpo-warn] step={step} non-finite grad_norm={total_norm}; skipping",
                                flush=True,
                            )
                elif not scaler.is_enabled():
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    if grads:
                        total_norm = torch.linalg.vector_norm(
                            torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
                        )
                        step_nonfinite = ~torch.isfinite(total_norm.detach().float().reshape(()))
                        if not _step_takes_found_inf and not bool(torch.isfinite(total_norm).item()):
                            step_ok = False
                            print(
                                f"[grpo-warn] step={step} non-finite grad_norm={total_norm}; skipping",
                                flush=True,
                            )
                if step_ok:
                    raw_ep_model = unwrap_model(model)
                    use_oec_grpo = bool(getattr(cfg, "use_oec", False)) and hasattr(
                        raw_ep_model, "center_output_embeddings_"
                    )
                    ep_took_step = False
                    ep_skip_tensor: Optional[torch.Tensor] = None
                    if scaler.is_enabled():
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= scale_before:
                            step_did_opt = True
                            ep_took_step = True
                            real_steps_t.add_(1.0)
                            if use_oec_grpo:
                                if _oec_takes_skip:
                                    raw_ep_model.center_output_embeddings_(skip=None)
                                else:
                                    raw_ep_model.center_output_embeddings_()
                    else:
                        if _step_takes_found_inf:
                            optimizer.step(found_inf=step_nonfinite)
                            step_did_opt = True
                            ep_took_step = True
                            ep_skip_tensor = step_nonfinite
                            if use_oec_grpo:
                                if _oec_takes_skip:
                                    raw_ep_model.center_output_embeddings_(skip=step_nonfinite)
                                else:
                                    raw_ep_model.center_output_embeddings_()
                            # P1-8: accumulate REAL steps on-device (zero host
                            # sync per epoch); a found_inf no-op adds 0.
                            if step_nonfinite is not None:
                                real_steps_t.add_(
                                    1.0 - step_nonfinite.detach().reshape(()).to(torch.float32)
                                )
                            else:
                                real_steps_t.add_(1.0)
                        else:
                            optimizer.step()
                            step_did_opt = True
                            ep_took_step = True
                            real_steps_t.add_(1.0)
                            if use_oec_grpo:
                                if _oec_takes_skip:
                                    raw_ep_model.center_output_embeddings_(skip=None)
                                else:
                                    raw_ep_model.center_output_embeddings_()
                    # P1-15: refresh cached FP8 weights and project quad_c_det_
                    # BETWEEN GRPO epochs on non-skipped steps so epoch_idx >= 1
                    # never runs against stale FP8 caches or unprojected quad_c_det.
                    if ep_took_step and (epoch_idx + 1 < grpo_epochs):
                        ep_is_real = True
                        if ep_skip_tensor is not None:
                            if bool(getattr(args, "fp8", False)) or (
                                getattr(raw_ep_model, "quad_c_det", None) is not None
                                and not _quad_proj_takes_skip
                            ):
                                ep_is_real = not bool(ep_skip_tensor.item())
                        if getattr(raw_ep_model, "quad_c_det", None) is not None:
                            if ep_skip_tensor is not None and _quad_proj_takes_skip:
                                raw_ep_model.project_quad_c_det_(skip=ep_skip_tensor)
                            elif ep_is_real:
                                raw_ep_model.project_quad_c_det_()
                        if bool(getattr(args, "fp8", False)) and ep_is_real:
                            refresh_fp8_weights(model)
                else:
                    optimizer.zero_grad(set_to_none=True)

                step_loss_val += ep_loss
                step_kl_val += ep_kl
                step_clip_val += ep_clip
                n_updates += 1

        if step_did_opt:
            # P1-8: gate every post-step action on at least one REAL optimizer
            # step. A device-side found_inf no-op leaves the weights untouched,
            # so projecting quad_c_det / refreshing FP8 caches / syncing decode
            # weights / advancing opt_step (which drives the LR schedule and
            # curriculum) would all be wrong on a fully-skipped step. One host
            # read of the on-device accumulator per outer step.
            n_real_steps = int(round(float(real_steps_t.item())))
            any_real_step = n_real_steps > 0
            raw_model = unwrap_model(model)
            if any_real_step:
                # Quad-RBF guardrail: project the raw quad_c_det parameter back
                # into the gradient-live open interval after the optimizer
                # step(s) (matches train.py; skipped steps must not move the raw
                # value). Device-side, no host sync.
                if getattr(raw_model, "quad_c_det", None) is not None:
                    raw_model.project_quad_c_det_()
                # P0-2: refresh cached FP8/MXFP8 weights after every non-skipped
                # optimizer step.
                if bool(getattr(args, "fp8", False)):
                    refresh_fp8_weights(model)
                if rollout_decode_runner is not None:
                    rollout_decode_runner.sync_weights()
                if ema_shadow is not None:
                    _update_ema_shadow_grpo(ema_shadow, model, ema_decay)
                # Count each REAL optimizer update (grpo_epochs=1 => one per step).
                opt_step += max(1, n_real_steps)
            elif getattr(raw_model, "quad_c_det", None) is not None and step_nonfinite is not None:
                # Every epoch step was a device-side found_inf no-op: preserve
                # the raw value bit-exact via the skip flag (P1-8).
                raw_model.project_quad_c_det_(skip=step_nonfinite)
        elif n_effective_groups == 0:
            print(
                f"[grpo-skip] step={step} 0/{args.prompts_per_step} effective groups after "
                f"{total_resample_attempts} resample(s) ({discarded_groups} discarded); "
                f"skipping optimizer step (zero advantage)",
                flush=True,
            )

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
                "acc_unfiltered": round(n_generated_correct / max(1, n_generated), 4),
                # Honest unfiltered accuracy over ALL generated rollouts
                # (accepted + discarded + overlong-excluded).
                "acc_all": round(n_generated_correct / max(1, n_generated), 4),
                "step_comp_tokens": int(step_comp_tokens),
                "format_rate": round(n_fmt / n_tot, 4),
                "loop_rate": round(n_loop / n_tot, 4),
                # True unclosed rate over ALL generated rollouts (even when
                # --mask-overlong excludes them from the accepted-group stats).
                "unclosed_rate": round(n_generated_unclosed / max(1, n_generated), 4),
                "unclosed_rate_accepted": round(n_unclosed / n_tot, 4),
                "kl": round(step_kl_val, 5),
                "mean_entropy": round(
                    step_entropy_val / max(1, step_entropy_count), 5
                ),
                "entropy_coef": float(entropy_coef),
                "grpo_epochs": int(grpo_epochs),
                "chat_anchor_loss": round(step_anchor_loss_val / max(1, n_updates), 5),
                "chat_anchor_kl": round(step_anchor_kl_val / max(1, n_updates), 5),
                "clip_frac": round(step_clip_val, 4),
                "active_rollouts": len(cached_rollouts),
                "effective_groups": n_effective_groups,
                "zero_var_skipped": zero_var_skipped,
                "discarded_groups": discarded_groups,
                "total_resample_attempts": total_resample_attempts,
                "overlong_excluded_rollouts": overlong_excluded_rollouts,
                "zero_truncated_rollouts": zero_truncated_rollouts,
                "zero_truncated_groups": zero_truncated_groups,
                "accepted_family_hist": accepted_family_hist,
                # Gate P2-7: under mixed-r groups the per-step step_num_loops is NOT
                # what rollouts used (each rollout ran its own r_i), so log null here
                # and point at rollout_loops instead of a misleading scalar.
                "num_loops": (
                    None
                    if mixed_r_groups
                    else (step_num_loops if step_num_loops is not None else 1)
                ),
                "ratio_mode": ratio_mode,
                "lr": cur_lr,
                "sec": round(dt, 2),
            }
            if mixed_r_groups:
                rec["mixed_r_values"] = list(mixed_r_values)
                rec["rollout_loops"] = sorted(
                    {int(it[5]) for it in rollout_items if it[5] is not None}
                )
            if ema_curriculum is not None:
                rec["ema_tier_pass"] = {
                    str(t): round(p, 4)
                    for t, p in sorted(ema_curriculum.tier_pass_rates().items())
                }
            if chat_anchor_enabled and step_anchor_item_count > 0:
                mean_comp_len = step_anchor_tok_sum / float(step_anchor_item_count)
                rec["chat_anchor_effective_ratio"] = round(
                    float(chat_anchor_weight)
                    * float(mean_comp_len)
                    / float(max(1, int(args.max_new_tokens))),
                    4,
                )
            anchor_txt = (
                f"| anchor {rec['chat_anchor_loss']:+.4f} (kl {rec['chat_anchor_kl']:.4f}) "
                if chat_anchor_enabled
                else ""
            )
            print(
                f"[grpo] step {step:5d}/{total_steps} | rew {mean_reward:+.3f} | "
                f"acc {rec['acc']*100:5.1f}% | acc_all {rec['acc_all']*100:5.1f}% | "
                f"fmt {rec['format_rate']*100:5.1f}% | "
                f"unclosed {rec['unclosed_rate']*100:4.1f}% | toks {rec['step_comp_tokens']} | "
                f"loop {rec['loop_rate']*100:4.1f}% | eff_g {n_effective_groups}/{args.prompts_per_step} "
                f"(skip {zero_var_skipped}, overlong {overlong_excluded_rollouts}) | kl {step_kl_val:.4f} | "
                f"{anchor_txt}"
                f"loss {step_loss_val:+.4f} | lr {cur_lr:.2e}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            t_log = time.perf_counter()

        # 6. Periodic held-out verifiable eval (+ RL-7 train-vs-holdout reward gap)
        eval_due = args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps)
        if eval_due and (eval_prompts or holdout_eval_prompts or train_slice_eval_prompts):
            eval_kw = dict(
                max_new_tokens=args.max_new_tokens,
                max_seq_len=eff_max_seq_len,
                num_loops=(
                    (eval_loops_list if len(eval_loops_list) > 1 else (eval_loops_list[0] if eval_loops_list else eval_loops))
                    if cfg.is_looped
                    else None
                ),
                rollout_batch_size=args.rollout_batch_size,
                device=device,
                autocast_ctx=autocast_ctx,
                soft_think_tokens=args.soft_think_tokens,
                max_think_tokens=args.max_think_tokens,
                format_bonus=args.format_bonus,
                max_length_penalty=args.max_length_penalty,
                loop_penalty_value=args.loop_penalty,
                max_partial_credit=max_partial_credit,
                think_mode=think_mode,
                cudagraph_decode=use_cudagraph_decode,
                decode_runner=rollout_decode_runner,
                compute_dtype=rollout_compute_dtype,
            )
            ev: dict[str, Any] = {}
            if eval_prompts:
                ev = evaluate_grpo_policy(model, tokenizer, eval_prompts, **eval_kw)
            if holdout_eval_prompts and train_slice_eval_prompts:
                # RL-7 / gate P1-4b: APPLES-TO-APPLES gap. Both the fixed holdout
                # slice and a fixed deterministic train-JSONL slice are evaluated
                # under the EXACT same greedy / eval_loops protocol (same eval_kw),
                # so train_minus_holdout_reward_gap compares like with like and
                # prompt-pool memorization shows up immediately as a positive gap.
                # Holdout/train-slice only read the top-level (first-R) mean_reward,
                # so evaluate a single R instead of all eval_loops (saves 2/3 of
                # holdout eval time for R=4,6,8).
                eval_kw_holdout = _reduce_eval_kwargs_to_single_loop(eval_kw)
                hv = evaluate_grpo_policy(model, tokenizer, holdout_eval_prompts, **eval_kw_holdout)
                tv = evaluate_grpo_policy(model, tokenizer, train_slice_eval_prompts, **eval_kw_holdout)
                holdout_reward = float(hv.get("mean_reward", 0.0))
                train_slice_reward = float(tv.get("mean_reward", 0.0))
                gap = train_slice_reward - holdout_reward
                ev["holdout_n"] = int(hv.get("n", 0))
                ev["holdout_acc"] = hv.get("acc")
                ev["holdout_eval_reward"] = round(holdout_reward, 4)
                ev["train_slice_n"] = int(tv.get("n", 0))
                ev["train_slice_acc"] = tv.get("acc")
                ev["train_slice_eval_reward"] = round(train_slice_reward, 4)
                ev["train_minus_holdout_reward_gap"] = round(gap, 4)
                print(
                    f"[grpo-holdout] step {step:5d} | train_slice_rew {train_slice_reward:+.3f} | "
                    f"holdout_rew {holdout_reward:+.3f} | gap {gap:+.3f} "
                    f"(n={ev['train_slice_n']}/{ev['holdout_n']})",
                    flush=True,
                )
            ev["step"] = step
            if eval_prompts:
                eval_history.append(ev)
                per_loop_ev = ev.get("per_loop")
                if isinstance(per_loop_ev, dict) and len(per_loop_ev) > 1:
                    for r_key, r_ev in per_loop_ev.items():
                        print(
                            f"[grpo-eval] step {step:5d} | R={r_key} | "
                            f"acc {r_ev['acc']*100:5.1f}% | "
                            f"fmt {r_ev['format_rate']*100:5.1f}% | "
                            f"rew {r_ev['mean_reward']:+.3f}",
                            flush=True,
                        )
                else:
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
                extra_meta=_grpo_extra_ckpt_meta(),
            )
            link_or_copy_checkpoint(step_ckpt, latest_ckpt)
            if args.backup_dir or args.backup_url:
                backup_checkpoint(latest_ckpt, backup_dir=args.backup_dir, backup_url=args.backup_url)
            # Compare the optimizer step count (which respects grpo_epochs and
            # skips zero-variance steps) against the opt-step-scaled decay start.
            if _should_rotate_step_checkpoints(
                keep_decay_ckpts, opt_step, decay_start_step
            ):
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
            extra_meta=_grpo_extra_ckpt_meta(),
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
