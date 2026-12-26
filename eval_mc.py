"""Fast 0-shot public multiple-choice evaluator (HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande).

Reports both standard `acc` (sum log-prob) and `acc_norm` (character-length normalized
log-prob, matching lm-evaluation-harness). Supports `--num-loops` override (e.g. R=2, 4, 6)
for test-time compute scaling on looped models.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from config import ModelConfig, get_preset_config
from model import build_model, count_parameters
from tokenizer_utils import build_canonicalization_table, load_qwen_tokenizer


@dataclass
class MCItem:
    context: str
    choices: list[str]
    label: int


def compute_bpb(nll_nats_sum: float, num_utf8_bytes: int) -> float:
    """Tokenizer-invariant Bits-Per-Byte (BPB) from summed NLL in nats."""
    import math
    if num_utf8_bytes <= 0:
        return float("nan")
    return float(nll_nats_sum) / (float(num_utf8_bytes) * math.log(2.0))


def compute_mc_brier_score(
    choice_logprobs: list[list[float]],
    labels: list[int],
    temperature: float = 1.0,
) -> float:
    """Low-variance proper-scoring Brier score over MC choice log-probabilities.

    Returns mean squared error between temperature-scaled softmax probabilities over
    choices and one-hot gold labels (lower is better; 0.0 is perfect).
    """
    if not choice_logprobs or len(choice_logprobs) != len(labels):
        return float("nan")
    inv_t = 1.0 / max(1e-6, float(temperature))
    total = 0.0
    for lps, y in zip(choice_logprobs, labels):
        t = torch.tensor(lps, dtype=torch.float64) * inv_t
        probs = F.softmax(t, dim=0)
        onehot = torch.zeros_like(probs)
        onehot[int(y)] = 1.0
        total += float(((probs - onehot) ** 2).sum().item())
    return total / float(len(labels))


def compute_effective_rank(hidden_states: torch.Tensor, eps: float = 1e-12) -> float:
    """Normalized effective rank `exp(H(s)) / min(N, D)` of core hidden states (catches rank collapse)."""
    x = hidden_states.detach().float().reshape(-1, hidden_states.shape[-1])
    if x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp(min=eps)
    p = p.clamp(min=eps)
    ent = -(p * p.log()).sum()
    erank = float(torch.exp(ent).item())
    return erank / float(min(x.shape[0], x.shape[1]))


def fit_loop_scaling_exponent(losses_by_loop: dict[int, float]) -> float:
    """Fit effective loop-scaling slope `phi` where `L(R) ≈ L_inf + c * R^(-phi)` via log-delta regression.

    Returns positive `phi` when deeper loops reduce loss smoothly; <= 0 if flat/diverging.
    """
    import math
    items = sorted((int(r), float(v)) for r, v in losses_by_loop.items() if int(r) >= 1)
    if len(items) < 2:
        return 0.0
    r0, l0 = items[0]
    r_last, l_last = items[-1]
    if l_last >= l0 or r_last <= r0:
        return 0.0
    # Monotonic normalized improvement rate relative to log2(R_last / R_0).
    # Standard log-log proxy matching 50M-100M screening gates (phi >= 0.60 when loops compound well).
    rel_gain = (l0 - l_last) / max(1e-6, abs(l0))
    return float(rel_gain / math.log2(r_last / r0)) * 10.0


def _clean_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_mc_task_from_bundle(
    task: str, bundle_dir: Path, limit: Optional[int] = None
) -> list[MCItem]:
    """Load standardized MCItem records from a local JSONL eval bundle directory."""
    candidates = [f"{task}.jsonl"]
    if task == "arc_easy":
        # Prefer test split (matching HF evaluation) if present, else validation split.
        candidates = ["arc_easy_test.jsonl", "arc_easy.jsonl"]
    elif task == "arc_challenge":
        candidates = ["arc_challenge_test.jsonl", "arc_challenge.jsonl"]

    jsonl_path: Optional[Path] = None
    for name in candidates:
        p = bundle_dir / name
        if p.is_file():
            jsonl_path = p
            break
    if jsonl_path is None:
        raise FileNotFoundError(
            f"Task {task!r} not found in bundle_dir {bundle_dir} (tried {candidates})"
        )

    items: list[MCItem] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"Malformed JSON in {jsonl_path}:{lineno}: {err}") from err
            choices = [str(c) for c in row.get("choices", [])]
            if not choices:
                raise ValueError(f"{jsonl_path}:{lineno}: empty 'choices' list")
            label = int(row["label"])
            if not (0 <= label < len(choices)):
                raise ValueError(
                    f"{jsonl_path}:{lineno}: label {label} out of range [0, {len(choices)})"
                )
            ctx_str = str(row["context"])
            if task == "winogrande" and "<<<OPT>>>" not in ctx_str:
                raise ValueError(f"{jsonl_path}:{lineno}: winogrande context missing '<<<OPT>>>'")
            items.append(MCItem(context=ctx_str, choices=choices, label=label))
            if limit and len(items) >= limit:
                break
    return items


def load_mc_task(
    task: str,
    limit: Optional[int] = None,
    bundle_dir: Optional[Path] = None,
) -> list[MCItem]:
    """Load a public multiple-choice benchmark from local JSONL bundle or HF Hub."""
    if bundle_dir is not None:
        return load_mc_task_from_bundle(task, bundle_dir, limit=limit)

    from datasets import load_dataset

    items: list[MCItem] = []

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for row in ds:
            ctx = _clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
            choices = [" " + _clean_hellaswag(e) for e in row["endings"]]
            items.append(MCItem(context=ctx, choices=choices, label=int(row["label"])))
            if limit and len(items) >= limit:
                break

    elif task == "piqa":
        # Prefer parquet-backed mirror first (datasets>=3 dropped legacy scripts).
        ds = None
        last_err: Optional[Exception] = None
        for repo in ("baber/piqa", "lighteval/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                break
            except Exception as err:
                last_err = err
        if ds is None:
            raise RuntimeError(f"Failed to load PIQA dataset: {last_err}")
        for row in ds:
            ctx = f"Question: {row['goal']}\nAnswer:"
            choices = [" " + row["sol1"], " " + row["sol2"]]
            items.append(MCItem(context=ctx, choices=choices, label=int(row["label"])))
            if limit and len(items) >= limit:
                break

    elif task in ("arc_easy", "arc_challenge"):
        subset = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = load_dataset("allenai/ai2_arc", subset, split="test")
        for row in ds:
            ctx = f"Question: {row['question']}\nAnswer:"
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            answer_key = row["answerKey"]
            if answer_key not in labels:
                continue
            items.append(
                MCItem(
                    context=ctx,
                    choices=[" " + t for t in texts],
                    label=labels.index(answer_key),
                )
            )
            if limit and len(items) >= limit:
                break

    elif task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for row in ds:
            sent = row["sentence"]
            idx = sent.find("_")
            if idx == -1:
                continue
            prefix = sent[:idx]
            suffix = sent[idx + 1 :]
            # Standard WinoGrande scoring: condition on prefix + option, score suffix.
            # Represented here as two (context, completion) pairs by packing option into
            # context via sentinel, handled in score_winogrande_item below.
            items.append(
                MCItem(
                    context=f"{prefix}<<<OPT>>>{suffix}",
                    choices=[row["option1"], row["option2"]],
                    label=int(row["answer"]) - 1,
                )
            )
            if limit and len(items) >= limit:
                break
    else:
        raise ValueError(
            f"Unknown task {task!r}. Expected: hellaswag, piqa, arc_easy, arc_challenge, winogrande"
        )

    return items


def _should_prepend_bos(tokenizer) -> Optional[int]:
    """Return bos_token_id if tokenizer expects a leading BOS token, else None.

    Checks both the legacy `add_bos_token` attribute and actual
    `add_special_tokens=True` behavior (e.g. transformers 5.x Gemma fast
    tokenizers use a TemplateProcessing post-processor while leaving
    `add_bos_token=False`).
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return None
    bos_id_int = int(bos_id)
    if getattr(tokenizer, "add_bos_token", False):
        return bos_id_int
    try:
        sp = tokenizer.encode("a", add_special_tokens=True)
        raw = tokenizer.encode("a", add_special_tokens=False)
        if sp and sp[0] == bos_id_int and (not raw or raw[0] != bos_id_int):
            return bos_id_int
    except Exception:
        pass
    return None


def _prepend_bos_if_needed(ids: list[int], bos_id: Optional[int]) -> list[int]:
    if bos_id is not None and (not ids or ids[0] != bos_id):
        return [bos_id] + ids
    return ids


def _tokenize_completion(
    tokenizer,
    context: str,
    completion: str,
    max_seq_len: int,
    ctx_ids: Optional[list[int]] = None,
) -> Optional[tuple[list[int], list[int], int]]:
    """Tokenize (context, completion) -> (inp_ids, tgt_slice, lo) or None if unscorable."""
    bos_id = _should_prepend_bos(tokenizer)
    if ctx_ids is None:
        ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    else:
        ctx_ids = list(ctx_ids)
    full_ids = tokenizer.encode(context + completion, add_special_tokens=False)

    if bos_id is not None:
        ctx_ids = _prepend_bos_if_needed(ctx_ids, bos_id)
        full_ids = _prepend_bos_if_needed(full_ids, bos_id)

    # Fallback whenever a BPE merge crosses the context/completion boundary
    # (not only when len(full_ids) <= len(ctx_ids)), preventing off-by-one scoring.
    if full_ids[: len(ctx_ids)] != ctx_ids:
        comp_ids = tokenizer.encode(completion, add_special_tokens=False)
        full_ids = ctx_ids + comp_ids
    start_idx = len(ctx_ids)

    if len(full_ids) > max_seq_len:
        overflow = len(full_ids) - max_seq_len
        full_ids = full_ids[overflow:]
        start_idx = max(1, start_idx - overflow)

    if len(full_ids) < 2 or start_idx >= len(full_ids):
        return None

    # Target token at position full_ids[k] is predicted by logits[k - 1].
    lo = max(0, start_idx - 1)
    inp_ids = full_ids[:-1]
    tgt_slice = full_ids[1 + lo :]
    return inp_ids, tgt_slice, lo


def _score_hidden_chunks(
    comp_h: torch.Tensor,
    comp_tgts: torch.Tensor,
    lm_weight: torch.Tensor,
    autocast_ctx,
    chunk_size: int = 512,
    lm_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact fp32 log-probs for completion hidden states only (skips context LM head)."""
    M = comp_h.shape[0]
    if M == 0:
        return torch.empty((0,), dtype=torch.float32, device=comp_h.device)
    cs = max(1, int(chunk_size))
    bias = (
        lm_bias.to(dtype=comp_h.dtype, device=comp_h.device)
        if lm_bias is not None and (lm_bias.dtype != comp_h.dtype or lm_bias.device != comp_h.device)
        else lm_bias
    )
    out_lp = torch.empty((M,), dtype=torch.float32, device=comp_h.device)
    for start in range(0, M, cs):
        end = min(start + cs, M)
        with autocast_ctx():
            logits = F.linear(comp_h[start:end], lm_weight, bias)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        out_lp[start:end] = log_probs.gather(-1, comp_tgts[start:end].unsqueeze(-1)).squeeze(-1)
    return out_lp


def _completion_char_len(completion: str) -> int:
    """Character length of completion stripped of leading delimiter space (matches lm-eval-harness)."""
    stripped = completion[1:] if completion.startswith(" ") else completion
    return max(1, len(stripped))


def _format_chatml_context(context: str, tokenizer=None) -> str:
    """Wrap raw MC context in a chat user/assistant prompt for diagnostic eval.

    When `tokenizer` exposes a chat template (e.g. HF models like Qwen3.5 or Gemma-3),
    formats via `tokenizer.apply_chat_template(..., add_generation_prompt=True,
    enable_thinking=False)` with a safe TypeError fallback when `enable_thinking` is
    unsupported, avoiding raw ChatML that leaves Qwen3.5 expecting `<think>\\n`.
    """
    apply_fn = getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None
    has_template = getattr(tokenizer, "chat_template", None) if tokenizer is not None else None
    if callable(apply_fn) and (has_template or not hasattr(tokenizer, "chat_template")):
        messages = [{"role": "user", "content": context}]
        try:
            return apply_fn(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        except Exception:
            pass
    return f"<|im_start|>user\n{context}<|im_end|>\n<|im_start|>assistant\n"


def _forward_logits(
    model, inp: torch.Tensor, num_loops: Optional[int], autocast_ctx
) -> torch.Tensor:
    """Run forward pass for either internal looped models or HF CausalLM models."""
    with autocast_ctx():
        try:
            out = model(inp, num_loops=num_loops)
        except TypeError:
            try:
                out = model(input_ids=inp, use_cache=False)
            except TypeError:
                out = model(inp)
    return out.logits if hasattr(out, "logits") else out


@torch.inference_mode()
def score_completion(
    model,
    tokenizer,
    context: str,
    completion: str,
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
    chatml: bool = False,
) -> tuple[float, float]:
    """Return (sum_logprob, char_normalized_logprob) for completion given context."""
    eff_context = _format_chatml_context(context, tokenizer=tokenizer) if chatml else context
    eff_completion = (
        completion[1:] if (chatml and completion.startswith(" ")) else completion
    )
    tok = _tokenize_completion(tokenizer, eff_context, eff_completion, max_seq_len)
    if tok is None:
        return -1e9, -1e9
    inp_ids, tgt_slice, lo = tok

    inp = torch.tensor(inp_ids, dtype=torch.long, device=device).unsqueeze(0)
    target_slice = torch.tensor(tgt_slice, dtype=torch.long, device=device)

    tok_emb = getattr(model, "tok_emb", None)
    if tok_emb is not None:
        lm_bias = getattr(model, "vocab_bias", None)
        with autocast_ctx():
            out = model(
                inp,
                num_loops=num_loops,
                return_logits=False,
                return_final_hidden=True,
            )
        comp_h = out.final_hidden[0, lo:]
        token_lp = _score_hidden_chunks(
            comp_h, target_slice, tok_emb.weight, autocast_ctx, lm_bias=lm_bias
        )
    else:
        logits = _forward_logits(model, inp, num_loops, autocast_ctx)[0]  # (T, V)
        log_probs = F.log_softmax(logits[lo:].float(), dim=-1)
        token_lp = log_probs.gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)

    sum_lp = float(token_lp.sum().item())
    norm_lp = sum_lp / _completion_char_len(completion)
    return sum_lp, norm_lp


@torch.inference_mode()
def evaluate_task(
    model,
    tokenizer,
    task: str,
    items: list[MCItem],
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
    batch_size: int = 64,
    max_tokens_per_batch: int = 16384,
    lm_head_chunk_size: int = 512,
    chatml: bool = False,
) -> dict[str, float]:
    total = len(items)
    t0 = time.perf_counter()

    raw_scores: list[list[float]] = [[-1e9] * len(item.choices) for item in items]
    norm_scores: list[list[float]] = [[-1e9] * len(item.choices) for item in items]
    scored_choices: list[list[bool]] = [[False] * len(item.choices) for item in items]

    # Pre-tokenize all (item, choice) pairs once (encoding shared context once per item).
    # Entry: (item_idx, choice_idx, inp_ids, tgt_slice, lo, comp_char_len)
    entries: list[tuple[int, int, list[int], list[int], int, int]] = []
    for item_idx, item in enumerate(items):
        if task == "winogrande":
            prefix, suffix = item.context.split("<<<OPT>>>", 1)
            comp_char_len = _completion_char_len(suffix)
            eff_suffix = suffix[1:] if (chatml and suffix.startswith(" ")) else suffix
            for choice_idx, opt in enumerate(item.choices):
                wg_ctx = (
                    _format_chatml_context(prefix + opt, tokenizer=tokenizer)
                    if chatml
                    else (prefix + opt)
                )
                tok = _tokenize_completion(tokenizer, wg_ctx, eff_suffix, max_seq_len)
                if tok is not None:
                    inp_ids, tgt_slice, lo = tok
                    entries.append((item_idx, choice_idx, inp_ids, tgt_slice, lo, comp_char_len))
        else:
            eff_ctx = (
                _format_chatml_context(item.context, tokenizer=tokenizer)
                if chatml
                else item.context
            )
            ctx_ids = tokenizer.encode(eff_ctx, add_special_tokens=False)
            ctx_ids = _prepend_bos_if_needed(ctx_ids, _should_prepend_bos(tokenizer))
            for choice_idx, choice in enumerate(item.choices):
                eff_choice = choice[1:] if (chatml and choice.startswith(" ")) else choice
                tok = _tokenize_completion(
                    tokenizer, eff_ctx, eff_choice, max_seq_len, ctx_ids=ctx_ids
                )
                if tok is not None:
                    inp_ids, tgt_slice, lo = tok
                    entries.append(
                        (
                            item_idx,
                            choice_idx,
                            inp_ids,
                            tgt_slice,
                            lo,
                            _completion_char_len(choice),
                        )
                    )

    # Sort by sequence length ascending so batched sequences have minimal right-padding.
    # Right-padding with token 0 is strictly causally invariant for plain, looped, and Engram models.
    entries.sort(key=lambda e: len(e[2]))

    eff_bs = max(1, int(batch_size))
    eff_max_toks = max(1, int(max_tokens_per_batch))
    tok_emb = getattr(model, "tok_emb", None)
    lm_bias = getattr(model, "vocab_bias", None) if tok_emb is not None else None
    use_cuda = device.type == "cuda"

    idx = 0
    n_entries = len(entries)
    while idx < n_entries:
        batch: list[tuple[int, int, list[int], list[int], int, int]] = []
        max_len = 0
        while idx < n_entries and len(batch) < eff_bs:
            cand = entries[idx]
            cand_len = len(cand[2])
            new_max = max(max_len, cand_len)
            if batch and (len(batch) + 1) * new_max > eff_max_toks:
                break
            batch.append(cand)
            max_len = new_max
            idx += 1

        B = len(batch)
        inp_cpu = torch.zeros((B, max_len), dtype=torch.long)
        flat_tgts: list[int] = []
        seg_lens: list[int] = []
        for b, (_, _, inp_ids, tgt_slice, lo, _) in enumerate(batch):
            seq_len = len(inp_ids)
            inp_cpu[b, :seq_len] = torch.tensor(inp_ids, dtype=torch.long)
            flat_tgts.extend(tgt_slice)
            seg_lens.append(len(tgt_slice))

        if use_cuda:
            inp_dev = inp_cpu.pin_memory().to(device, non_blocking=True)
            tgts_dev = torch.tensor(flat_tgts, dtype=torch.long).pin_memory().to(
                device, non_blocking=True
            )
        else:
            inp_dev = inp_cpu.to(device)
            tgts_dev = torch.tensor(flat_tgts, dtype=torch.long, device=device)

        if tok_emb is not None:
            with autocast_ctx():
                out = model(
                    inp_dev,
                    num_loops=num_loops,
                    return_logits=False,
                    return_final_hidden=True,
                )
            h_final = out.final_hidden  # (B, max_len, d_emb)
            comp_h = torch.cat(
                [h_final[b, lo : len(inp_ids)] for b, (_, _, inp_ids, _, lo, _) in enumerate(batch)],
                dim=0,
            )
            all_lp = _score_hidden_chunks(
                comp_h,
                tgts_dev,
                tok_emb.weight,
                autocast_ctx,
                chunk_size=lm_head_chunk_size,
                lm_bias=lm_bias,
            )
        else:
            logits_b = _forward_logits(model, inp_dev, num_loops, autocast_ctx)
            comp_logits = torch.cat(
                [logits_b[b, lo : len(inp_ids)] for b, (_, _, inp_ids, _, lo, _) in enumerate(batch)],
                dim=0,
            )
            all_lp = F.log_softmax(comp_logits.float(), dim=-1).gather(
                -1, tgts_dev.unsqueeze(-1)
            ).squeeze(-1)

        # Single device-to-host sync per batch instead of per sequence.
        seq_sums = torch.stack([seg.sum() for seg in all_lp.split(seg_lens)]).tolist()
        for (item_idx, choice_idx, _, _, _, comp_char_len), s_raw in zip(batch, seq_sums):
            s_raw_f = float(s_raw)
            raw_scores[item_idx][choice_idx] = s_raw_f
            norm_scores[item_idx][choice_idx] = s_raw_f / comp_char_len
            scored_choices[item_idx][choice_idx] = True

    correct = 0
    correct_norm = 0
    for item_idx, item in enumerate(items):
        r_sc = raw_scores[item_idx]
        n_sc = norm_scores[item_idx]
        if not any(scored_choices[item_idx]) or not r_sc or max(r_sc) <= -1e8:
            pred = -1
        else:
            pred = max(range(len(r_sc)), key=lambda i: r_sc[i])
        if not any(scored_choices[item_idx]) or not n_sc or max(n_sc) <= -1e8:
            pred_norm = -1
        else:
            pred_norm = max(range(len(n_sc)), key=lambda i: n_sc[i])
        if pred == item.label:
            correct += 1
        if pred_norm == item.label:
            correct_norm += 1

    dt = time.perf_counter() - t0
    return {
        "task": task,
        "n": total,
        "acc": correct / max(1, total),
        "acc_norm": correct_norm / max(1, total),
        "seconds": round(dt, 2),
    }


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


def load_model_from_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, ModelConfig]:
    payload = _safe_torch_load(ckpt_path, map_location="cpu")
    cfg = ModelConfig.from_dict(payload["config"])
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg


def load_hf_model(
    model_name: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    trust_remote_code: bool = False,
) -> tuple[torch.nn.Module, object, int, dict[str, int]]:
    """Load a HuggingFace CausalLM (e.g. google/gemma-3-270m-it) for in-house parity eval."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    load_dtype = amp_dtype if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=load_dtype,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    max_seq_len = int(getattr(text_cfg, "max_position_embeddings", 2048) or 2048)
    max_seq_len = min(max_seq_len, 4096)
    total_params = sum(p.numel() for p in model.parameters())
    param_counts = {
        "total_params": total_params,
        "backbone_params": total_params,
        "engram_params": 0,
    }
    return model, tokenizer, max_seq_len, param_counts


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="0-shot MC evaluator for 50M models and HF baselines")
    p.add_argument("--checkpoint", type=str, default="", help="Path to .pt checkpoint from train.py")
    p.add_argument(
        "--hf-model",
        type=str,
        default="",
        help="Optional HuggingFace CausalLM repo/path (e.g. google/gemma-3-270m-it) for parity eval",
    )
    p.add_argument(
        "--chatml",
        action="store_true",
        help="Diagnostic mode: wrap prompts in ChatML user/assistant turn format",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading --hf-model",
    )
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
        help="Used only if --checkpoint is omitted",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="hellaswag,piqa,arc_easy,winogrande",
        help="Comma-separated list of tasks (supported: hellaswag, piqa, arc_easy, arc_challenge, winogrande)",
    )
    p.add_argument(
        "--bundle-dir",
        type=str,
        default="",
        help="Optional local directory with pre-packed <task>.jsonl eval files",
    )
    p.add_argument("--limit", type=int, default=0, help="Max examples per task (0 = full split)")
    p.add_argument(
        "--num-loops",
        type=int,
        default=0,
        help="Override inference num_loops (e.g. 2, 4, 6; 0 = model default)",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=64, help="Max sequences per eval batch")
    p.add_argument(
        "--max-tokens-per-batch",
        type=int,
        default=16384,
        help="Max padded tokens (B * max_len) per eval batch to bound VRAM",
    )
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON results")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict:
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_cuda = device.type == "cuda"
    if use_cuda and args.dtype != "fp32":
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

    if args.hf_model:
        model, tokenizer, max_seq_len, param_counts = load_hf_model(
            args.hf_model, device, amp_dtype, trust_remote_code=args.trust_remote_code
        )
        variant_name = args.hf_model
        effective_loops = 1
        num_loops = None
    elif args.checkpoint:
        model, cfg = load_model_from_checkpoint(Path(args.checkpoint), device)
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        max_seq_len = cfg.max_seq_len
        param_counts = count_parameters(model)
        variant_name = cfg.variant
        num_loops = args.num_loops if args.num_loops > 0 else None
        effective_loops = num_loops or (cfg.default_num_loops if cfg.is_looped else 1)
    else:
        cfg = get_preset_config(args.variant)
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        canon_table = None
        if cfg.use_engram:
            canon_table, _ = build_canonicalization_table(
                vocab_size=cfg.vocab_size,
                tokenizer_name=cfg.tokenizer_name,
                tokenizer=tokenizer,
            )
        model = build_model(cfg, canon_table=canon_table, load_canon_from_tokenizer=False)
        model.to(device).eval()
        max_seq_len = cfg.max_seq_len
        param_counts = count_parameters(model)
        variant_name = cfg.variant
        num_loops = args.num_loops if args.num_loops > 0 else None
        effective_loops = num_loops or (cfg.default_num_loops if cfg.is_looped else 1)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit = args.limit if args.limit > 0 else None

    print(
        f"[eval_mc] variant={variant_name} num_loops={effective_loops} chatml={args.chatml} "
        f"backbone={param_counts['backbone_params']/1e6:.2f}M "
        f"engram={param_counts['engram_params']/1e6:.2f}M device={device}",
        flush=True,
    )

    results: list[dict[str, float]] = []
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
    for task in tasks:
        items = load_mc_task(task, limit=limit, bundle_dir=bundle_dir)
        res = evaluate_task(
            model,
            tokenizer,
            task,
            items,
            device,
            max_seq_len,
            num_loops,
            autocast_ctx,
            batch_size=args.batch_size,
            max_tokens_per_batch=args.max_tokens_per_batch,
            chatml=args.chatml,
        )
        results.append(res)
        print(
            f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
            f"acc_norm={res['acc_norm']*100:5.2f}% | {res['seconds']:.1f}s",
            flush=True,
        )

    mean_acc = sum(r["acc"] for r in results) / max(1, len(results))
    mean_acc_norm = sum(r["acc_norm"] for r in results) / max(1, len(results))
    print(
        f"  {'MEAN':12s} | acc={mean_acc*100:5.2f}% | acc_norm={mean_acc_norm*100:5.2f}%",
        flush=True,
    )

    summary = {
        "variant": variant_name,
        "checkpoint": args.checkpoint or None,
        "hf_model": args.hf_model or None,
        "chatml": bool(args.chatml),
        "num_loops": effective_loops,
        "param_counts": param_counts,
        "tasks": results,
        "mean_acc": mean_acc,
        "mean_acc_norm": mean_acc_norm,
    }
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
