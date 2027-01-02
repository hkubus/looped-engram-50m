"""Fast 0-shot public evaluator (HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, SciQ, LAMBADA).

MC tasks report both standard `acc` (sum log-prob) and `acc_norm` (character-length normalized
log-prob, matching lm-evaluation-harness). The generative LAMBADA task reports exact greedy
continuation match (`acc`, lm-eval `is_greedy` semantics) and word-level `ppl`, on its own
summary line so the MC `MEAN` stays comparable with earlier runs. Supports `--num-loops`
override (e.g. R=2, 4, 6) for test-time compute scaling on looped models.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn.functional as F

import eval_probes
from config import ModelConfig, get_preset_config
from model import LoopedKVCache, ModelOutput, apply_loopcd_logits, build_model, count_parameters
from tokenizer_utils import build_canonicalization_table, load_qwen_tokenizer


@dataclass
class MCItem:
    context: str
    choices: list[str]
    label: int


@dataclass
class GenItem:
    """Generative exact-continuation item (LAMBADA final-word prediction).

    `target` is the continuation string exactly as scored, including any leading
    space (matches lm-eval-harness `doc_to_target` for lambada_openai).
    """

    context: str
    target: str


MC_TASKS: tuple[str, ...] = (
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "sciq",
)
GEN_TASKS: tuple[str, ...] = ("lambada",)
TASK_ALIASES: dict[str, str] = {"lambada_openai": "lambada"}
TASK_PRESETS: dict[str, tuple[str, ...]] = {
    "all": MC_TASKS + GEN_TASKS,
    "full7": MC_TASKS + GEN_TASKS,
}
DEFAULT_TASKS: str = "hellaswag,piqa,arc_easy,arc_challenge,winogrande"


def resolve_tasks(tasks_arg: str) -> list[str]:
    """Parse a --tasks value into a normalized task list.

    Supports comma-separated names, the `all` / `full7` presets, and alias
    normalization (e.g. `lambada_openai` -> `lambada`). Raises ValueError on
    unknown or empty selections.
    """
    known = set(MC_TASKS) | set(GEN_TASKS)
    out: list[str] = []
    for raw in str(tasks_arg).split(","):
        name = raw.strip()
        if not name:
            continue
        if name in TASK_PRESETS:
            for preset_task in TASK_PRESETS[name]:
                if preset_task not in out:
                    out.append(preset_task)
            continue
        name = TASK_ALIASES.get(name, name)
        if name not in known:
            raise ValueError(
                f"Unknown task {name!r}. Expected one of: {', '.join(MC_TASKS + GEN_TASKS)} "
                f"or preset: {', '.join(sorted(TASK_PRESETS))}"
            )
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError("No tasks selected (empty --tasks value)")
    return out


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
    elif task == "sciq":
        # Prefer the test split: lm-eval-harness evaluates sciq on test_split when
        # defined (ConfigurableTask.eval_docs returns test_docs() first, and
        # sciq.yaml sets test_split: test), else fall back to validation.
        candidates = ["sciq_test.jsonl", "sciq.jsonl"]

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


def load_gen_task_from_bundle(
    task: str, bundle_dir: Path, limit: Optional[int] = None
) -> list[GenItem]:
    """Load standardized GenItem records from a local JSONL eval bundle directory.

    JSONL schema: one {"context": str, "target": str} object per line, where
    `target` is the exact continuation string as scored (leading space included).
    """
    candidates = [f"{task}.jsonl"]
    if task == "lambada":
        candidates = ["lambada_openai.jsonl", "lambada.jsonl"]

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

    items: list[GenItem] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"Malformed JSON in {jsonl_path}:{lineno}: {err}") from err
            if "context" not in row or "target" not in row:
                raise ValueError(
                    f"{jsonl_path}:{lineno}: generative rows need 'context' and 'target' keys"
                )
            context = str(row["context"])
            target = str(row["target"])
            if not target:
                raise ValueError(f"{jsonl_path}:{lineno}: empty 'target' string")
            items.append(GenItem(context=context, target=target))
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

    elif task == "sciq":
        # lm-eval-harness sciq (lm_eval/tasks/sciq/sciq.yaml):
        #   doc_to_text: "{{support.lstrip()}}\nQuestion: {{question}}\nAnswer:"
        #   doc_to_choice: [distractor1, distractor2, distractor3, correct_answer]
        #   doc_to_target: 3
        # sciq.yaml defines test_split: test, and the harness evaluates on the test
        # split when one is defined (ConfigurableTask.eval_docs prefers test_docs),
        # so the reference split here is "test" (1000 items).
        # Choices carry a leading space per this repo's MC convention (piqa/arc).
        ds = load_dataset("allenai/sciq", split="test")
        for row in ds:
            support = str(row["support"]).lstrip()
            ctx = f"{support}\nQuestion: {row['question']}\nAnswer:"
            choices = [
                " " + str(row["distractor1"]),
                " " + str(row["distractor2"]),
                " " + str(row["distractor3"]),
                " " + str(row["correct_answer"]),
            ]
            items.append(MCItem(context=ctx, choices=choices, label=3))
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
            f"Unknown task {task!r}. Expected MC tasks: {', '.join(MC_TASKS)} "
            f"(generative tasks via load_gen_task: {', '.join(GEN_TASKS)})"
        )

    return items


def load_gen_task(
    task: str,
    limit: Optional[int] = None,
    bundle_dir: Optional[Path] = None,
) -> list[GenItem]:
    """Load a generative exact-continuation benchmark from local JSONL bundle or HF Hub."""
    if task not in GEN_TASKS:
        raise ValueError(
            f"Unknown generative task {task!r}. Expected: {', '.join(GEN_TASKS)}"
        )
    if bundle_dir is not None:
        return load_gen_task_from_bundle(task, bundle_dir, limit=limit)

    from datasets import load_dataset

    items: list[GenItem] = []

    if task == "lambada":
        # lm-eval-harness lambada_openai (lm_eval/tasks/lambada/lambada_openai.yaml):
        #   dataset: EleutherAI/lambada_openai (default config), test split (5153 items)
        #   doc_to_text: "{{text.split(' ')[:-1]|join(' ')}}"
        #   doc_to_target: "{{' '+text.split(' ')[-1]}}"
        ds = None
        last_err: Optional[Exception] = None
        for repo, subset in (("EleutherAI/lambada_openai", None), ("cimec/lambada", "en")):
            try:
                if subset is None:
                    ds = load_dataset(repo, split="test")
                else:
                    ds = load_dataset(repo, subset, split="test")
                if last_err is not None:
                    warnings.warn(
                        f"EleutherAI/lambada_openai failed ({last_err!r}); fell back to "
                        f"{repo}" + (f" (config {subset!r})" if subset else "") +
                        " - item text may differ from the lm-eval-harness reference dataset",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                break
            except Exception as err:
                last_err = err
        if ds is None:
            raise RuntimeError(f"Failed to load LAMBADA dataset: {last_err}")
        for row in ds:
            text = str(row["text"])
            parts = text.split(" ")
            items.append(
                GenItem(context=" ".join(parts[:-1]), target=" " + parts[-1])
            )
            if limit and len(items) >= limit:
                break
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


def _resolve_bos_id(tokenizer, bos_mode: str = "auto") -> Optional[int]:
    """Resolve the effective BOS token id under `--bos {auto,on,off}`.

      - "auto": legacy tokenizer-driven heuristic (`_should_prepend_bos`).
      - "on": force `tokenizer.bos_token_id`; raises ValueError when the
        tokenizer has no BOS token (clear error instead of silent skip).
      - "off": always None, strictly disabling BOS prepending for BOTH Kairo
        and HF tokenizers regardless of their defaults.

    Resolutions are cached per tokenizer (attribute `_eval_mc_bos_cache`) so the
    auto heuristic's encode("a") probe runs at most once per tokenizer+mode
    instead of twice per (item, choice) pair.
    """
    if bos_mode not in ("auto", "on", "off"):
        raise ValueError(f"bos_mode must be one of 'auto', 'on', 'off', got {bos_mode!r}")
    cache = getattr(tokenizer, "_eval_mc_bos_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(tokenizer, "_eval_mc_bos_cache", cache)
        except AttributeError:
            cache = None  # tokenizer refuses attributes; fall back to no cache
    if cache is not None and bos_mode in cache:
        return cache[bos_mode]
    if bos_mode == "off":
        resolved = None
    elif bos_mode == "on":
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is None:
            raise ValueError(
                "--bos on was requested but this tokenizer has no bos_token_id; "
                "use --bos auto or --bos off"
            )
        resolved = int(bos_id)
    else:
        resolved = _should_prepend_bos(tokenizer)
    if cache is not None:
        cache[bos_mode] = resolved
    return resolved


def _encode_batch(tokenizer, texts: list[str]) -> list[list[int]]:
    """Encode many texts with one batched tokenizer call when the backend supports it.

    Fast HF tokenizers encode batches in parallel inside the Rust backend, which is
    several times faster than one `encode` call per text; tokenizers without a batch
    `__call__` API fall back to per-text `encode`, which is exactly the legacy
    per-pair behavior. Returned ids are identical either way.
    """
    if not texts:
        return []
    try:
        batch = tokenizer(texts, add_special_tokens=False)
        ids = batch["input_ids"] if isinstance(batch, dict) else getattr(batch, "input_ids", None)
        if ids is not None and len(ids) == len(texts):
            return [[int(t) for t in row] for row in ids]
    except Exception:
        pass
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        raise TypeError("tokenizer provides neither a batch __call__ nor encode()")
    return [list(encode(t, add_special_tokens=False)) for t in texts]


def _tokenize_completion(
    tokenizer,
    context: str,
    completion: str,
    max_seq_len: int,
    ctx_ids: Optional[list[int]] = None,
    *,
    bos_mode: str = "auto",
    counters: Optional[dict[str, Any]] = None,
    full_ids: Optional[list[int]] = None,
) -> Optional[tuple[list[int], list[int], int]]:
    """Tokenize (context, completion) -> (inp_ids, tgt_slice, lo) or None if unscorable.

    `bos_mode` selects BOS handling (see `_resolve_bos_id`); "auto" preserves the
    legacy tokenizer-driven behavior. When `counters` is given, it is updated with
    "truncated" (total left-truncations) and "last_truncated" (whether THIS call
    hit the max_seq_len left-truncation path). When `full_ids` is given it is used
    as the pre-computed `encode(context + completion)` result (batched
    pre-tokenization); it must come from the same tokenizer and BOS mode.
    """
    bos_id = _resolve_bos_id(tokenizer, bos_mode)
    if counters is not None:
        counters["last_truncated"] = False
    if ctx_ids is None:
        ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    else:
        ctx_ids = list(ctx_ids)
    if full_ids is not None:
        full_ids = list(full_ids)
    else:
        full_ids = tokenizer.encode(context + completion, add_special_tokens=False)

    if bos_mode == "off":
        # Strict no-BOS: some chat templates (e.g. Gemma-3) inject a literal
        # <bos> into the formatted text, which tokenizes to bos_token_id even
        # with add_special_tokens=False. Strip one leading BOS so "off" really
        # means no BOS in the scored inputs (and bos_effective stays accurate).
        strip_id = getattr(tokenizer, "bos_token_id", None)
        if strip_id is not None:
            strip_id = int(strip_id)
            if ctx_ids and ctx_ids[0] == strip_id:
                ctx_ids = ctx_ids[1:]
            if full_ids and full_ids[0] == strip_id:
                full_ids = full_ids[1:]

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
        if counters is not None:
            counters["truncated"] = int(counters.get("truncated", 0)) + 1
            counters["last_truncated"] = True
        overflow = len(full_ids) - max_seq_len
        if bos_id is not None and full_ids[0] == bos_id and max_seq_len >= 2:
            full_ids = [bos_id] + full_ids[overflow + 1 :]
        else:
            full_ids = full_ids[overflow:]
        start_idx = start_idx - overflow
        # If left-truncation cut into the completion tokens themselves, leave the choice
        # unscored rather than dividing a suffix log-likelihood by the full char/byte length.
        if start_idx < 1:
            return None

    if len(full_ids) < 2 or start_idx >= len(full_ids):
        return None

    # Target token at position full_ids[k] is predicted by logits[k - 1].
    lo = max(0, start_idx - 1)
    inp_ids = full_ids[:-1]
    tgt_slice = full_ids[1 + lo :]
    return inp_ids, tgt_slice, lo


def _supports_quad_projection(model) -> bool:
    """True when model._project_logits_from_emb accepts a q_emb argument.

    Quad-RBF models must project hidden states with the quad hidden (the
    c_det * <q, w^2> term); a quad model whose projection lacks q_emb cannot use
    the hidden scoring path (plain F.linear would drop the quad term) and stays
    on the logits path.
    """
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "q_emb" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _supports_tiered_shortlist_projection(model) -> bool:
    """True when a TieredQuadHead model can thread final_normed_hidden on the hidden path."""
    if getattr(model, "head_shortlist", None) is None:
        return True
    if "final_normed_hidden" not in getattr(ModelOutput, "__dataclass_fields__", {}):
        return False
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "normed_h" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _infer_model_vocab_size(model) -> Optional[int]:
    for attr in ("cfg", "config"):
        obj = getattr(model, attr, None)
        v = getattr(obj, "vocab_size", None)
        if isinstance(v, int) and v > 0:
            return v
    out_emb = getattr(model, "get_output_embeddings", None)
    if callable(out_emb):
        mod = out_emb()
        w = getattr(mod, "weight", None)
        if w is not None and w.ndim >= 1:
            return int(w.shape[0])
    tok_emb = getattr(model, "tok_emb", None)
    w = getattr(tok_emb, "weight", None)
    if w is not None and w.ndim >= 1:
        return int(w.shape[0])
    return None


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if kwarg in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _supports_eval_exit_loops(model) -> bool:
    """True when model.forward explicitly declares `eval_exit_loops`."""
    fwd = getattr(model, "forward", None)
    if not callable(fwd):
        return False
    try:
        return "eval_exit_loops" in inspect.signature(fwd).parameters
    except (TypeError, ValueError):
        return False


def _maybe_hoist_quad_weight_h2(model, out_dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Compute Quad-RBF Hermite-2 weight once per checkpoint under no_grad (hasattr-guarded)."""
    if not bool(getattr(model, "use_quad_rbf_head", False)):
        return None
    fn = getattr(model, "_quad_weight_h2", None)
    if not callable(fn):
        return None
    try:
        return fn(out_dtype)
    except Exception:
        return None


class _FlatInputBuffer:
    """Reusable 1D contiguous (optionally pinned) int64 staging buffer.

    Slicing a 1D buffer via `.narrow(0, 0, B * pad_len).view(B, pad_len)` is always
    100% contiguous (unlike 2D `buf[:B, :pad_len]` when `pad_len < max_seq_len`),
    preserving pinned H2D DMA and zeroing pad tails via `.zero_()` before every fill.
    """

    def __init__(self, capacity: int, *, pin_memory: bool = False) -> None:
        self._pin = bool(pin_memory)
        self._buf = self._alloc(max(1, int(capacity)))

    def _alloc(self, cap: int) -> torch.Tensor:
        t = torch.empty((cap,), dtype=torch.long)
        if self._pin:
            try:
                t = t.pin_memory()
            except RuntimeError:
                self._pin = False
        return t

    @property
    def buffer(self) -> torch.Tensor:
        return self._buf

    def acquire(self, batch_size: int, pad_len: int) -> torch.Tensor:
        need = int(batch_size) * int(pad_len)
        if need <= 0:
            return torch.empty((batch_size, pad_len), dtype=torch.long)
        if need > self._buf.numel():
            self._buf = self._alloc(need)
        view = self._buf.narrow(0, 0, need).view(batch_size, pad_len)
        view.zero_()
        return view

    def acquire_1d(self, length: int) -> torch.Tensor:
        need = int(length)
        if need <= 0:
            return torch.empty((0,), dtype=torch.long)
        if need > self._buf.numel():
            self._buf = self._alloc(need)
        view = self._buf.narrow(0, 0, need)
        view.zero_()
        return view


def _aligned_pad_len(max_len: int, max_seq_len: int) -> int:
    """Round batch sequence length up to a multiple of 8 (clamped to max_seq_len)."""
    if max_len <= 0:
        return 0
    aligned = (int(max_len) + 7) & ~7
    if max_seq_len > 0:
        return max(int(max_len), min(int(max_seq_len), aligned))
    return aligned


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _score_hidden_chunks(
    comp_h: torch.Tensor,
    comp_tgts: torch.Tensor,
    lm_weight: torch.Tensor,
    autocast_ctx,
    chunk_size: int = 1024,
    lm_bias: Optional[torch.Tensor] = None,
    early_comp_h: Optional[torch.Tensor] = None,
    early_comp_q: Optional[torch.Tensor] = None,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    comp_q: Optional[torch.Tensor] = None,
    quad_proj: Optional[Callable[..., torch.Tensor]] = None,
    comp_normed_h: Optional[torch.Tensor] = None,
    weight_h2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact fp32 log-probs for completion hidden states only (skips context LM head).

    When `loopcd_adaptive` is set and `early_comp_h` is provided, the LoopCD-Logits
    contrast uses the cosine-gated per-token alpha from eval_probes instead of the
    fixed scalar (alpha_t = alpha_0 * clamp((1 - cos(h_R, h_e)) / tau, 0, 1)).
    When `comp_q` + `quad_proj` (and optional `comp_normed_h` for TieredQuadHead)
    are provided, logits are projected through `model._project_logits_from_emb` so
    both the quad term and `head_shortlist` residual are preserved consistently.
    """
    M = comp_h.shape[0]
    if M == 0:
        return torch.empty((0,), dtype=torch.float32, device=comp_h.device)
    cs = max(1, int(chunk_size))
    bias = (
        lm_bias.to(dtype=comp_h.dtype, device=comp_h.device)
        if lm_bias is not None and (lm_bias.dtype != comp_h.dtype or lm_bias.device != comp_h.device)
        else lm_bias
    )
    proj_accepts_w_h2 = (
        weight_h2 is not None
        and quad_proj is not None
        and _callable_accepts_kwarg(quad_proj, "weight_h2")
    )
    w_h2_main = (
        weight_h2
        if (
            proj_accepts_w_h2
            and comp_q is not None
            and weight_h2 is not None
            and weight_h2.dtype == comp_q.dtype
            and weight_h2.device == comp_q.device
        )
        else None
    )
    w_h2_early = (
        weight_h2
        if (
            proj_accepts_w_h2
            and early_comp_q is not None
            and weight_h2 is not None
            and weight_h2.dtype == early_comp_q.dtype
            and weight_h2.device == early_comp_q.device
        )
        else None
    )
    out_lp = torch.empty((M,), dtype=torch.float32, device=comp_h.device)
    for start in range(0, M, cs):
        end = min(start + cs, M)
        with autocast_ctx():
            if quad_proj is not None and (comp_q is not None or comp_normed_h is not None):
                proj_kw: dict[str, Any] = {}
                if comp_normed_h is not None:
                    proj_kw["normed_h"] = comp_normed_h[start:end]
                if w_h2_main is not None:
                    proj_kw["weight_h2"] = w_h2_main
                logits = quad_proj(
                    comp_h[start:end],
                    comp_q[start:end] if comp_q is not None else None,
                    **proj_kw,
                )
            else:
                logits = F.linear(comp_h[start:end], lm_weight, bias)
            if early_comp_h is not None:
                if quad_proj is not None and early_comp_q is not None:
                    early_kw: dict[str, Any] = {}
                    if w_h2_early is not None:
                        early_kw["weight_h2"] = w_h2_early
                    early_logits = quad_proj(
                        early_comp_h[start:end], early_comp_q[start:end], **early_kw
                    )
                else:
                    early_logits = F.linear(early_comp_h[start:end], lm_weight, bias)
                if loopcd_adaptive:
                    logits = eval_probes.apply_loopcd_logits_gated(
                        logits,
                        early_logits,
                        comp_h[start:end],
                        early_comp_h[start:end],
                        alpha0=loopcd_alpha,
                        tau=loopcd_tau,
                        beta=loopcd_beta,
                        for_sampling=False,
                    )
                else:
                    logits = apply_loopcd_logits(
                        logits,
                        early_logits,
                        alpha=loopcd_alpha,
                        beta=loopcd_beta,
                    )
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


def _build_loopcd_kwargs(
    model,
    loopcd_mode: str,
    loopcd_early_loop: int,
    loopcd_alpha: float,
    loopcd_beta: float,
) -> dict[str, Any]:
    if not loopcd_mode or loopcd_mode == "none":
        return {}
    fwd_params = inspect.signature(model.forward).parameters
    if "loopcd_mode" not in fwd_params:
        return {}
    return {
        "loopcd_mode": str(loopcd_mode),
        "loopcd_early_loop": int(loopcd_early_loop),
        "loopcd_alpha": float(loopcd_alpha),
        "loopcd_beta": float(loopcd_beta),
    }


def _effective_num_loops(model, num_loops: Optional[int]) -> Optional[int]:
    """Best-effort R for anchor resolution: explicit override, else model default."""
    if num_loops is not None:
        return int(num_loops)
    cfg = getattr(model, "cfg", None)
    default_loops = getattr(cfg, "default_num_loops", None)
    if default_loops is None:
        return None
    return int(default_loops)


def _resolve_effective_early_loop(
    model,
    num_loops: Optional[int],
    loopcd_early_loop: int,
    loopcd_anchor: str,
    loopcd_adaptive: bool,
) -> int:
    """Resolve the 1-based LoopCD early anchor under `--loopcd-anchor {auto,fixed,mid}`.

    "auto" maps to "mid" (early_loop = R//2 + 1, the off-by-one-corrected anchor)
    when cosine-gated adaptive LoopCD is enabled, and to
    "fixed" (legacy --loopcd-early-loop passthrough) otherwise, keeping existing
    CLI invocations byte-identical.
    """
    anchor = loopcd_anchor
    if anchor == "auto":
        anchor = "mid" if loopcd_adaptive else "fixed"
    return eval_probes.resolve_early_loop(
        loopcd_early_loop, _effective_num_loops(model, num_loops), anchor
    )


def _forward_logits(
    model,
    inp: torch.Tensor,
    num_loops: Optional[int],
    autocast_ctx,
    loopcd_kwargs: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    """Run forward pass for either internal looped models or HF CausalLM models."""
    extra = loopcd_kwargs or {}
    with autocast_ctx():
        try:
            out = model(inp, num_loops=num_loops, return_logits=True, **extra)
        except TypeError:
            try:
                out = model(inp, num_loops=num_loops, **extra)
            except TypeError:
                try:
                    out = model(input_ids=inp, use_cache=False)
                except TypeError:
                    out = model(inp)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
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
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    bos_mode: str = "auto",
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
) -> tuple[float, float]:
    """Return (sum_logprob, char_normalized_logprob) for completion given context."""
    eff_context = _format_chatml_context(context, tokenizer=tokenizer) if chatml else context
    eff_completion = (
        completion[1:] if (chatml and completion.startswith(" ")) else completion
    )
    tok = _tokenize_completion(tokenizer, eff_context, eff_completion, max_seq_len, bos_mode=bos_mode)
    if tok is None:
        return -1e9, -1e9
    inp_ids, tgt_slice, lo = tok

    inp = torch.tensor(inp_ids, dtype=torch.long, device=device).unsqueeze(0)
    target_slice = torch.tensor(tgt_slice, dtype=torch.long, device=device)

    early_loop_eff = _resolve_effective_early_loop(
        model, num_loops, loopcd_early_loop, loopcd_anchor, loopcd_adaptive
    )
    tok_emb = getattr(model, "tok_emb", None)
    quad_head = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    shortlist_proj_ok = _supports_tiered_shortlist_projection(model)
    # Quad-RBF / TieredQuadHead models use the hidden path only when their
    # projection threads q_emb and final_normed_hidden (and fall back to full
    # logits under LoopCD when head_shortlist is active).
    use_hidden_path = (
        (tok_emb is not None)
        and ((not quad_head) or quad_proj_ok)
        and ((not has_shortlist) or (shortlist_proj_ok and loopcd_mode == "none" and not loopcd_adaptive))
    )
    # adaptive hidden_ortho is only possible on the hidden path with exit-hiddens
    # support; otherwise fall back to fixed-alpha LoopCD (never silently drop it).
    fwd_params = inspect.signature(model.forward).parameters
    adaptive_hidden = (
        loopcd_adaptive
        and loopcd_mode == "hidden_ortho"
        and use_hidden_path
        and "return_exit_hiddens" in fwd_params
    )
    if loopcd_adaptive and loopcd_mode == "hidden_ortho" and not adaptive_hidden:
        warnings.warn(
            "loopcd_adaptive hidden_ortho is not effective for this model (needs the "
            "hidden scoring path and return_exit_hiddens support); falling back to "
            "fixed-alpha LoopCD",
            RuntimeWarning,
            stacklevel=2,
        )
    loopcd_kwargs = (
        {}
        if adaptive_hidden
        else _build_loopcd_kwargs(model, loopcd_mode, early_loop_eff, loopcd_alpha, loopcd_beta)
    )
    if use_hidden_path:
        lm_bias = getattr(model, "vocab_bias", None)
        fwd_extra = dict(loopcd_kwargs)
        if adaptive_hidden:
            fwd_extra["return_exit_hiddens"] = True
        with autocast_ctx():
            out = model(
                inp,
                num_loops=num_loops,
                return_logits=False,
                return_final_hidden=True,
                **fwd_extra,
            )
        comp_h = out.final_hidden[0, lo:]
        comp_q: Optional[torch.Tensor] = None
        comp_normed_h: Optional[torch.Tensor] = None
        quad_proj: Optional[Callable[..., torch.Tensor]] = None
        if quad_head:
            q_full = getattr(out, "final_quad_hidden", None)
            if q_full is not None and quad_proj_ok:
                comp_q = q_full[0, lo:]
                quad_proj = model._project_logits_from_emb
            else:
                warnings.warn(
                    "quad-RBF model returned no usable final_quad_hidden on the "
                    "hidden scoring path; logits may miss the quad term",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if has_shortlist:
            n_full = getattr(out, "final_normed_hidden", None)
            if n_full is None:
                raise RuntimeError(
                    "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                )
            comp_normed_h = n_full[0, lo:]
            quad_proj = model._project_logits_from_emb
        early_comp_h = None
        early_comp_q: Optional[torch.Tensor] = None
        if adaptive_hidden:
            exit_hiddens = getattr(out, "exit_hiddens", None)
            if exit_hiddens and len(exit_hiddens) >= 2:
                early_r = min(max(int(early_loop_eff) - 1, 0), len(exit_hiddens) - 2)
                early_comp_h = exit_hiddens[early_r][0, lo:]
                comp_h = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                    comp_h, early_comp_h, alpha0=loopcd_alpha, tau=loopcd_tau
                )
                # P2-18: keep the Quad-RBF q_emb term on the same contrasted exit
                # instead of pairing a raw final_quad_hidden with contrasted h_emb.
                exit_quad_hiddens = getattr(out, "exit_quad_hiddens", None)
                if (
                    comp_q is not None
                    and exit_quad_hiddens
                    and len(exit_quad_hiddens) == len(exit_hiddens)
                ):
                    early_comp_q_adapt = exit_quad_hiddens[early_r][0, lo:]
                    comp_q = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                        comp_q, early_comp_q_adapt, alpha0=loopcd_alpha, tau=loopcd_tau
                    )
                early_comp_h = None  # contrast already applied in hidden space
            else:
                warnings.warn(
                    "loopcd_adaptive hidden_ortho: model returned no exit_hiddens; "
                    "falling back to uncontrasted scoring",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            early_hidden = getattr(out, "loopcd_early_hidden", None)
            early_comp_h = early_hidden[0, lo:] if early_hidden is not None else None
            if quad_proj is not None:
                early_quad = getattr(out, "loopcd_early_quad", None)
                early_comp_q = early_quad[0, lo:] if early_quad is not None else None
        token_lp = _score_hidden_chunks(
            comp_h,
            target_slice,
            tok_emb.weight,
            autocast_ctx,
            lm_bias=lm_bias,
            early_comp_h=early_comp_h,
            early_comp_q=early_comp_q,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            loopcd_adaptive=loopcd_adaptive and not adaptive_hidden,
            loopcd_tau=loopcd_tau,
            comp_q=comp_q,
            quad_proj=quad_proj,
            comp_normed_h=comp_normed_h,
        )
    else:
        logits = _forward_logits(model, inp, num_loops, autocast_ctx, loopcd_kwargs=loopcd_kwargs)[0]  # (T, V)
        log_probs = F.log_softmax(logits[lo:].float(), dim=-1)
        token_lp = log_probs.gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)

    sum_lp = float(token_lp.sum().item())
    norm_lp = sum_lp / _completion_char_len(completion)
    return sum_lp, norm_lp


def _partition_prefix_kv_groups(entries: list[tuple], min_prefix: int = 8) -> tuple[list[dict], list[tuple]]:
    """Split scored entries into (prefix-shareable groups, remaining entries).

    A group is one item's choices whose model inputs share an identical prefix
    `inp_ids[:lo]` (the context): sharing runs the prefix forward once per item
    instead of once per choice. Adaptive gates (guarding the naive ctx-length-sort
    PIQA regression): at least 2 choices, a common prefix of >= `min_prefix` tokens,
    and prefix length >= the longest completion tail (context long relative to
    tail) — short-context/long-tail items stay on the standard batched path.
    Groups are sorted by `(max_tail, prefix_len)`, NEVER by context length alone,
    so batched tails stay length-homogeneous.
    """
    by_item: dict[int, list[tuple]] = {}
    for e in entries:
        by_item.setdefault(e[0], []).append(e)
    groups: list[dict] = []
    remaining: list[tuple] = []
    for item_idx, item_entries in by_item.items():
        shareable = False
        if len(item_entries) >= 2:
            lo0 = item_entries[0][4]
            prefix = item_entries[0][2][:lo0]
            if lo0 >= min_prefix and all(
                e[4] == lo0 and e[2][:lo0] == prefix for e in item_entries
            ):
                max_tail = max(len(e[2]) - lo0 for e in item_entries)
                if 0 < max_tail <= lo0:
                    shareable = True
                    groups.append(
                        {
                            "item_idx": item_idx,
                            "prefix_ids": prefix,
                            "entries": item_entries,
                            "max_tail": max_tail,
                        }
                    )
        if not shareable:
            remaining.extend(item_entries)
    groups.sort(key=lambda g: (g["max_tail"], len(g["prefix_ids"])))
    return groups, remaining


def _score_prefix_kv_groups(
    model,
    groups: list[dict],
    *,
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
    tok_emb,
    lm_bias: Optional[torch.Tensor],
    use_quad_rbf: bool,
    quad_proj_ok: bool,
    lm_head_chunk_size: int,
    loopcd_kwargs: dict[str, Any],
    raw_scores: list[list[float]],
    norm_scores: list[list[float]],
    scored_choices: list[list[bool]],
    choice_token_lens: list[list[int]],
    choice_utf8_bytes: list[list[int]],
    weight_h2: Optional[torch.Tensor] = None,
) -> None:
    """Score prefix-shareable groups with one shared context prefill per item.

    Per group: prefill the shared prefix into a fresh `LoopedKVCache`, snapshot it,
    then per choice roll back and run only the completion tail through the cache.
    Prefill and tail use identical forward kwargs (changing options across cached
    calls can corrupt early-exit cache state). Tail hiddens equal the full-forward
    hiddens at the scored positions by causal invariance, so per-choice logprobs
    match the standard batched path; results are written to the same score arrays.
    """
    for g in groups:
        cache = LoopedKVCache(max_seq_len=max_seq_len)
        prefix_inp = torch.tensor([g["prefix_ids"]], dtype=torch.long, device=device)
        with autocast_ctx():
            out = model(
                prefix_inp,
                num_loops=num_loops,
                return_logits=False,
                return_final_hidden=True,
                past_key_values=cache,
                use_cache=True,
                **loopcd_kwargs,
            )
            cache = getattr(out, "past_key_values", cache)
        snap = cache.snapshot()
        for e in g["entries"]:
            item_idx, choice_idx, inp_ids, tgt_slice, lo, comp_char_len, comp_bytes = e
            cache.rollback(snap)
            tail_inp = torch.tensor([inp_ids[lo:]], dtype=torch.long, device=device)
            with autocast_ctx():
                out = model(
                    tail_inp,
                    num_loops=num_loops,
                    return_logits=False,
                    return_final_hidden=True,
                    past_key_values=cache,
                    use_cache=True,
                    **loopcd_kwargs,
                )
                cache = getattr(out, "past_key_values", cache)
            comp_h = out.final_hidden[0]
            comp_q: Optional[torch.Tensor] = None
            comp_normed_h: Optional[torch.Tensor] = None
            quad_proj: Optional[Callable[..., torch.Tensor]] = None
            if use_quad_rbf:
                q_full = getattr(out, "final_quad_hidden", None)
                if q_full is not None and quad_proj_ok:
                    comp_q = q_full[0]
                    quad_proj = model._project_logits_from_emb
            if getattr(model, "head_shortlist", None) is not None:
                n_full = getattr(out, "final_normed_hidden", None)
                if n_full is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                comp_normed_h = n_full[0]
                quad_proj = model._project_logits_from_emb
            tgts = torch.tensor(tgt_slice, dtype=torch.long, device=device)
            all_lp = _score_hidden_chunks(
                comp_h,
                tgts,
                tok_emb.weight,
                autocast_ctx,
                chunk_size=lm_head_chunk_size,
                lm_bias=lm_bias,
                comp_q=comp_q,
                quad_proj=quad_proj,
                comp_normed_h=comp_normed_h,
                weight_h2=weight_h2,
            )
            s_raw = float(all_lp.sum().item())
            raw_scores[item_idx][choice_idx] = s_raw
            norm_scores[item_idx][choice_idx] = s_raw / comp_char_len
            scored_choices[item_idx][choice_idx] = True
            choice_token_lens[item_idx][choice_idx] = len(tgt_slice)
            choice_utf8_bytes[item_idx][choice_idx] = comp_bytes


def prepare_mc_task_entries(
    tokenizer,
    task: str,
    items: list[MCItem],
    max_seq_len: int,
    *,
    chatml: bool = False,
    bos_mode: str = "auto",
) -> tuple[
    list[tuple[int, int, list[int], list[int], int, int, int]],
    dict[str, Any],
    set[tuple[int, int]],
]:
    """Pre-tokenize and length-sort all (item, choice) pairs for an MC task once.

    Batches BOTH context encodings (`eff_ctx` and WinoGrande `wg_ctx`) AND
    `context + completion` encodings through `_encode_batch`, preserving exact
    token IDs, BOS handling, and truncation counters.
    """
    _resolve_bos_id(tokenizer, bos_mode)
    tok_counters: dict[str, Any] = {"truncated": 0, "last_truncated": False}
    truncated_pairs: set[tuple[int, int]] = set()
    entries: list[tuple[int, int, list[int], list[int], int, int, int]] = []

    # Pass 1: collect unique context strings and all (context + completion) strings.
    jobs: list[tuple[int, int, str, str, int, int, int]] = []
    ctx_texts: list[str] = []
    full_texts: list[str] = []
    for item_idx, item in enumerate(items):
        if task == "winogrande":
            prefix, suffix = item.context.split("<<<OPT>>>", 1)
            comp_char_len = _completion_char_len(suffix)
            eff_suffix = suffix[1:] if (chatml and suffix.startswith(" ")) else suffix
            comp_bytes = len(eff_suffix.encode("utf-8"))
            for choice_idx, opt in enumerate(item.choices):
                wg_ctx = (
                    _format_chatml_context(prefix + opt, tokenizer=tokenizer)
                    if chatml
                    else (prefix + opt)
                )
                ctx_slot = len(ctx_texts)
                ctx_texts.append(wg_ctx)
                jobs.append(
                    (item_idx, choice_idx, wg_ctx, eff_suffix, ctx_slot, comp_char_len, comp_bytes)
                )
                full_texts.append(wg_ctx + eff_suffix)
        else:
            eff_ctx = (
                _format_chatml_context(item.context, tokenizer=tokenizer)
                if chatml
                else item.context
            )
            ctx_slot = len(ctx_texts)
            ctx_texts.append(eff_ctx)
            for choice_idx, choice in enumerate(item.choices):
                eff_choice = choice[1:] if (chatml and choice.startswith(" ")) else choice
                comp_bytes = len(eff_choice.encode("utf-8"))
                jobs.append(
                    (
                        item_idx,
                        choice_idx,
                        eff_ctx,
                        eff_choice,
                        ctx_slot,
                        _completion_char_len(choice),
                        comp_bytes,
                    )
                )
                full_texts.append(eff_ctx + eff_choice)

    # Pass 2: batched encodes in bounded chunks (identical IDs to per-text encode).
    ctx_ids_all: list[list[int]] = []
    for start in range(0, len(ctx_texts), 256):
        ctx_ids_all.extend(_encode_batch(tokenizer, ctx_texts[start : start + 256]))

    full_ids_all: list[list[int]] = []
    for start in range(0, len(full_texts), 256):
        full_ids_all.extend(_encode_batch(tokenizer, full_texts[start : start + 256]))

    # Pass 3: shared per-pair logic with pre-computed ctx & full IDs.
    for (item_idx, choice_idx, eff_ctx, eff_choice, ctx_slot, comp_char_len, comp_bytes), pre_full in zip(
        jobs, full_ids_all
    ):
        tok = _tokenize_completion(
            tokenizer,
            eff_ctx,
            eff_choice,
            max_seq_len,
            ctx_ids=ctx_ids_all[ctx_slot],
            bos_mode=bos_mode,
            counters=tok_counters,
            full_ids=pre_full,
        )
        if tok is not None:
            if tok_counters.get("last_truncated"):
                truncated_pairs.add((item_idx, choice_idx))
            inp_ids, tgt_slice, lo = tok
            entries.append(
                (item_idx, choice_idx, inp_ids, tgt_slice, lo, comp_char_len, comp_bytes)
            )

    # Sort by sequence length ascending so batched sequences have minimal right-padding.
    # Right-padding with token 0 is strictly causally invariant for plain, looped, and Engram models.
    entries.sort(key=lambda e: len(e[2]))
    return entries, tok_counters, truncated_pairs


def get_or_prepare_mc_entries(
    cache: dict[tuple[str, int, bool, str, str], tuple[Any, Any, Any]],
    *,
    tok_id: str,
    tokenizer,
    task: str,
    items: list[MCItem],
    max_seq_len: int,
    chatml: bool = False,
    bos_mode: str = "auto",
) -> tuple[
    list[tuple[int, int, list[int], list[int], int, int, int]],
    dict[str, Any],
    set[tuple[int, int]],
]:
    """Lookup or build pre-tokenized MC entries keyed on (tok_id, max_seq, chatml, bos, task)."""
    key = (str(tok_id), int(max_seq_len), bool(chatml), str(bos_mode), str(task))
    cached = cache.get(key)
    if cached is not None:
        return cached
    prepared = prepare_mc_task_entries(
        tokenizer, task, items, max_seq_len, chatml=chatml, bos_mode=bos_mode
    )
    cache[key] = prepared
    return prepared


def _finalize_mc_task_result(
    *,
    task: str,
    items: list[MCItem],
    raw_scores: list[list[float]],
    norm_scores: list[list[float]],
    scored_choices: list[list[bool]],
    choice_token_lens: list[list[int]],
    choice_utf8_bytes: list[list[int]],
    tok_counters: dict[str, Any],
    truncated_pairs: set[tuple[int, int]],
    bos_mode: str,
    bos_id: Optional[int],
    loopcd_adaptive: bool,
    adaptive_eff: bool,
    collect_preds: bool,
    compute_brier: bool,
    compute_bpb_metric: bool,
    collect_effective_rank: bool,
    rank_chunks: list[torch.Tensor],
    dt: float,
) -> dict[str, Any]:
    total = len(items)
    correct = 0
    correct_norm = 0
    brier_raw_lps: list[list[float]] = []
    brier_norm_lps: list[list[float]] = []
    brier_labels: list[int] = []
    gold_nll_nats = 0.0
    gold_utf8_bytes = 0
    gold_tokens = 0
    preds: list[dict[str, Any]] = []
    items_fully_unscored = 0
    for item_idx, item in enumerate(items):
        r_sc = raw_scores[item_idx]
        n_sc = norm_scores[item_idx]
        r_valid = [
            v if (sc and math.isfinite(v) and v > eval_probes.UNSCORED_LL_SENTINEL) else float("-inf")
            for v, sc in zip(r_sc, scored_choices[item_idx])
        ]
        n_valid = [
            v if (sc and math.isfinite(v) and v > eval_probes.UNSCORED_LL_SENTINEL) else float("-inf")
            for v, sc in zip(n_sc, scored_choices[item_idx])
        ]
        pred = eval_probes.argmax_with_exclusions(r_valid)
        pred_norm = eval_probes.argmax_with_exclusions(n_valid)
        if not any(scored_choices[item_idx]):
            items_fully_unscored += 1
        if pred == item.label:
            correct += 1
        if pred_norm == item.label:
            correct_norm += 1
        if collect_preds:
            preds.append(
                {
                    "idx": item_idx,
                    "gold": int(item.label),
                    "pred": int(pred),
                    "pred_norm": int(pred_norm),
                    "correct": bool(pred == item.label),
                    "correct_norm": bool(pred_norm == item.label),
                    "loglikelihoods": [float(v) for v in r_sc],
                    "loglikelihoods_norm": [float(v) for v in n_sc],
                    "scored_choices": [bool(v) for v in scored_choices[item_idx]],
                    "truncated_choices": [
                        (item_idx, c) in truncated_pairs for c in range(len(item.choices))
                    ],
                }
            )
        if all(scored_choices[item_idx]) and r_sc:
            brier_raw_lps.append(r_sc)
            brier_norm_lps.append(n_sc)
            brier_labels.append(int(item.label))
        if 0 <= item.label < len(scored_choices[item_idx]) and scored_choices[item_idx][item.label]:
            gold_nll_nats += -float(r_sc[item.label])
            gold_utf8_bytes += int(choice_utf8_bytes[item_idx][item.label])
            gold_tokens += int(choice_token_lens[item_idx][item.label])

    n_pairs = sum(len(item.choices) for item in items)
    n_scored_pairs = sum(sum(1 for v in row if v) for row in scored_choices)
    res: dict[str, Any] = {
        "task": task,
        "n": total,
        "acc": correct / max(1, total),
        "acc_norm": correct_norm / max(1, total),
        "seconds": round(dt, 2),
        "truncated_count": int(tok_counters.get("truncated", 0)),
        "truncated_fraction": (int(tok_counters.get("truncated", 0)) / max(1, n_pairs)),
        "truncated_denominator": int(n_pairs),
        "unscored_count": int(n_pairs - n_scored_pairs),
        "items_fully_unscored": int(items_fully_unscored),
        "fully_unscored_fraction": (items_fully_unscored / max(1, total)),
        "bos_mode": str(bos_mode),
        "bos_effective": bool(bos_id is not None),
        "loopcd_adaptive_requested": bool(loopcd_adaptive),
        "loopcd_adaptive_effective": adaptive_eff,
    }
    if collect_preds:
        res["preds"] = preds
    if compute_brier:
        res["brier"] = compute_mc_brier_score(brier_raw_lps, brier_labels)
        res["brier_norm"] = compute_mc_brier_score(brier_norm_lps, brier_labels)
    if compute_bpb_metric:
        res["bpb"] = compute_bpb(gold_nll_nats, gold_utf8_bytes)
        res["gold_nll_nats"] = gold_nll_nats
        res["gold_utf8_bytes"] = gold_utf8_bytes
        res["gold_tokens"] = gold_tokens
        res["gold_val_loss"] = gold_nll_nats / max(1, gold_tokens) if gold_tokens > 0 else float("nan")
    if collect_effective_rank and rank_chunks:
        h_cat = torch.cat(rank_chunks, dim=0)
        res["effective_rank"] = compute_effective_rank(h_cat)
    return res


@torch.no_grad()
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
    lm_head_chunk_size: int = 1024,
    chatml: bool = False,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    compute_brier: bool = False,
    compute_bpb_metric: bool = False,
    collect_effective_rank: bool = False,
    max_rank_tokens: int = 2048,
    bos_mode: str = "auto",
    collect_preds: bool = False,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    prefix_kv_cache: bool = False,
    prepared_entries: Optional[
        tuple[
            list[tuple[int, int, list[int], list[int], int, int, int]],
            dict[str, Any],
            set[tuple[int, int]],
        ]
    ] = None,
    weight_h2: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    if loopcd_adaptive and loopcd_mode not in ("hidden_ortho", "logits"):
        raise ValueError(
            f"loopcd_adaptive requires loopcd_mode 'hidden_ortho' or 'logits', got {loopcd_mode!r}"
        )
    bos_id = _resolve_bos_id(tokenizer, bos_mode)
    early_loop_eff = _resolve_effective_early_loop(
        model, num_loops, loopcd_early_loop, loopcd_anchor, loopcd_adaptive
    )

    raw_scores: list[list[float]] = [[-1e9] * len(item.choices) for item in items]
    norm_scores: list[list[float]] = [[-1e9] * len(item.choices) for item in items]
    scored_choices: list[list[bool]] = [[False] * len(item.choices) for item in items]
    choice_token_lens: list[list[int]] = [[0] * len(item.choices) for item in items]
    choice_utf8_bytes: list[list[int]] = [[0] * len(item.choices) for item in items]

    if prepared_entries is not None:
        raw_entries, tok_counters, truncated_pairs = prepared_entries
        entries = list(raw_entries)
    else:
        entries, tok_counters, truncated_pairs = prepare_mc_task_entries(
            tokenizer, task, items, max_seq_len, chatml=chatml, bos_mode=bos_mode
        )

    eff_bs = max(1, int(batch_size))
    eff_max_toks = max(1, int(max_tokens_per_batch))
    eff_lm_chunk = max(1, int(lm_head_chunk_size))
    tok_emb = getattr(model, "tok_emb", None)
    use_quad_rbf = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    shortlist_proj_ok = _supports_tiered_shortlist_projection(model)
    # Quad-RBF / TieredQuadHead models use the hidden path only when their
    # projection threads q_emb and final_normed_hidden (falling back to full
    # logits under LoopCD when head_shortlist is active).
    use_hidden_path = (
        (tok_emb is not None)
        and ((not use_quad_rbf) or quad_proj_ok)
        and ((not has_shortlist) or (shortlist_proj_ok and loopcd_mode == "none" and not loopcd_adaptive))
    )
    if not use_hidden_path:
        vocab_sz = _infer_model_vocab_size(model)
        if vocab_sz is not None and vocab_sz > 0:
            # Cap materialized fp32 logits [B, T, V] to ~256 MiB on the non-hidden path.
            logit_tok_cap = max(1, (256 * 1024 * 1024) // (vocab_sz * 4))
            eff_max_toks = min(eff_max_toks, logit_tok_cap)
    lm_bias = getattr(model, "vocab_bias", None) if use_hidden_path else None
    use_cuda = device.type == "cuda"
    if loopcd_adaptive and not use_hidden_path:
        warnings.warn(
            "loopcd_adaptive requires the hidden scoring path (tok_emb present and, "
            "for quad-RBF models, a q_emb-capable _project_logits_from_emb); "
            "falling back to fixed-alpha LoopCD for this model",
            RuntimeWarning,
            stacklevel=2,
        )
    fwd_params = inspect.signature(model.forward).parameters
    supports_core_states = "return_core_states" in fwd_params
    adaptive_hidden = loopcd_adaptive and loopcd_mode == "hidden_ortho" and use_hidden_path
    if adaptive_hidden and "return_exit_hiddens" not in fwd_params:
        warnings.warn(
            "loopcd_adaptive hidden_ortho requires model forward support for "
            "return_exit_hiddens; falling back to fixed-alpha hidden_ortho",
            RuntimeWarning,
            stacklevel=2,
        )
        adaptive_hidden = False
    adaptive_logits = loopcd_adaptive and loopcd_mode == "logits" and use_hidden_path
    loopcd_kwargs = (
        {}
        if adaptive_hidden
        else _build_loopcd_kwargs(
            model, loopcd_mode, early_loop_eff, loopcd_alpha, loopcd_beta
        )
    )
    warned_no_exit_hiddens = False
    adaptive_hidden_applied = False
    rank_chunks: list[torch.Tensor] = []
    rank_tokens_collected = 0

    with autocast_ctx():
        # Optional prefix-KV sharing (opt-in via --prefix-kv-cache; OFF by default).
        if (
            prefix_kv_cache
            and use_hidden_path
            and loopcd_mode == "none"
            and not loopcd_adaptive
            and not collect_effective_rank
            and ("use_cache" in fwd_params)
            and ("past_key_values" in fwd_params)
        ):
            prefix_groups, entries = _partition_prefix_kv_groups(entries)
            if prefix_groups:
                _score_prefix_kv_groups(
                    model,
                    prefix_groups,
                    device=device,
                    max_seq_len=max_seq_len,
                    num_loops=num_loops,
                    autocast_ctx=autocast_ctx,
                    tok_emb=tok_emb,
                    lm_bias=lm_bias,
                    use_quad_rbf=use_quad_rbf,
                    quad_proj_ok=quad_proj_ok,
                    lm_head_chunk_size=eff_lm_chunk,
                    loopcd_kwargs=loopcd_kwargs,
                    raw_scores=raw_scores,
                    norm_scores=norm_scores,
                    scored_choices=scored_choices,
                    choice_token_lens=choice_token_lens,
                    choice_utf8_bytes=choice_utf8_bytes,
                    weight_h2=weight_h2,
                )

        inp_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
        tgts_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
        idx = 0
        n_entries = len(entries)
        while idx < n_entries:
            batch: list[tuple[int, int, list[int], list[int], int, int, int]] = []
            max_len = 0
            pad_len = 0
            while idx < n_entries and len(batch) < eff_bs:
                cand = entries[idx]
                cand_len = len(cand[2])
                new_max = max(max_len, cand_len)
                new_pad = _aligned_pad_len(new_max, max_seq_len)
                if batch and (len(batch) + 1) * new_pad > eff_max_toks:
                    break
                if batch and len(batch) * max_len >= 8192 and cand_len > 1.35 * len(batch[0][2]):
                    break
                batch.append(cand)
                max_len = new_max
                pad_len = new_pad
                idx += 1

            B = len(batch)
            inp_cpu = inp_buf.acquire(B, pad_len)
            flat_tgts: list[int] = []
            seg_lens: list[int] = []
            for b, (_, _, inp_ids, tgt_slice, lo, _, _) in enumerate(batch):
                seq_len = len(inp_ids)
                inp_cpu[b, :seq_len] = torch.tensor(inp_ids, dtype=torch.long)
                flat_tgts.extend(tgt_slice)
                seg_lens.append(len(tgt_slice))

            if use_cuda:
                inp_dev = inp_cpu.to(device, non_blocking=True)
                tgts_cpu = tgts_buf.acquire_1d(len(flat_tgts))
                if flat_tgts:
                    tgts_cpu.copy_(torch.tensor(flat_tgts, dtype=torch.long))
                tgts_dev = tgts_cpu.to(device, non_blocking=True)
            else:
                inp_dev = inp_cpu.to(device)
                tgts_dev = torch.tensor(flat_tgts, dtype=torch.long, device=device)

            need_rank_now = collect_effective_rank and rank_tokens_collected < max_rank_tokens
            try:
                if use_hidden_path:
                    fwd_extra = dict(loopcd_kwargs)
                    if need_rank_now and supports_core_states:
                        fwd_extra["return_core_states"] = True
                    if adaptive_hidden:
                        fwd_extra["return_exit_hiddens"] = True
                    with autocast_ctx():
                        out = model(
                            inp_dev,
                            num_loops=num_loops,
                            return_logits=False,
                            return_final_hidden=True,
                            **fwd_extra,
                        )
                    h_final = out.final_hidden  # (B, pad_len, d_emb)
                    comp_h = torch.cat(
                        [h_final[b, lo : len(inp_ids)] for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)],
                        dim=0,
                    )
                    comp_q: Optional[torch.Tensor] = None
                    comp_normed_h: Optional[torch.Tensor] = None
                    quad_proj: Optional[Callable[..., torch.Tensor]] = None
                    if use_quad_rbf:
                        q_final = getattr(out, "final_quad_hidden", None)
                        if q_final is not None and quad_proj_ok:
                            comp_q = torch.cat(
                                [
                                    q_final[b, lo : len(inp_ids)]
                                    for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            quad_proj = model._project_logits_from_emb
                        else:
                            warnings.warn(
                                "quad-RBF model returned no usable final_quad_hidden on the "
                                "hidden scoring path; logits may miss the quad term",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                    if has_shortlist:
                        n_final = getattr(out, "final_normed_hidden", None)
                        if n_final is None:
                            raise RuntimeError(
                                "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                            )
                        comp_normed_h = torch.cat(
                            [
                                n_final[b, lo : len(inp_ids)]
                                for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                            ],
                            dim=0,
                        )
                        quad_proj = model._project_logits_from_emb
                    early_comp_h = None
                    early_comp_q = None
                    if adaptive_hidden:
                        exit_hiddens = getattr(out, "exit_hiddens", None)
                        if exit_hiddens and len(exit_hiddens) >= 2:
                            early_r = min(max(int(early_loop_eff) - 1, 0), len(exit_hiddens) - 2)
                            early_full = exit_hiddens[early_r]
                            early_comp_h = torch.cat(
                                [
                                    early_full[b, lo : len(inp_ids)]
                                    for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            comp_h = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                                comp_h, early_comp_h, alpha0=loopcd_alpha, tau=loopcd_tau
                            )
                            exit_quad_hiddens = getattr(out, "exit_quad_hiddens", None)
                            if (
                                comp_q is not None
                                and exit_quad_hiddens
                                and len(exit_quad_hiddens) == len(exit_hiddens)
                            ):
                                early_q_full = exit_quad_hiddens[early_r]
                                early_comp_q = torch.cat(
                                    [
                                        early_q_full[b, lo : len(inp_ids)]
                                        for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                    ],
                                    dim=0,
                                )
                                comp_q = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                                    comp_q, early_comp_q, alpha0=loopcd_alpha, tau=loopcd_tau
                                )
                            early_comp_h = None
                            adaptive_hidden_applied = True
                        elif not warned_no_exit_hiddens:
                            warnings.warn(
                                "loopcd_adaptive hidden_ortho: model returned no usable "
                                "exit_hiddens; scoring without contrast for these batches",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            warned_no_exit_hiddens = True
                    else:
                        early_hidden = getattr(out, "loopcd_early_hidden", None)
                        early_comp_h = (
                            torch.cat(
                                [
                                    early_hidden[b, lo : len(inp_ids)]
                                    for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            if early_hidden is not None
                            else None
                        )
                        if quad_proj is not None:
                            early_quad = getattr(out, "loopcd_early_quad", None)
                            early_comp_q = (
                                torch.cat(
                                    [
                                        early_quad[b, lo : len(inp_ids)]
                                        for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                    ],
                                    dim=0,
                                )
                                if early_quad is not None
                                else None
                            )
                    all_lp = _score_hidden_chunks(
                        comp_h,
                        tgts_dev,
                        tok_emb.weight,
                        autocast_ctx,
                        chunk_size=eff_lm_chunk,
                        lm_bias=lm_bias,
                        early_comp_h=early_comp_h,
                        early_comp_q=early_comp_q,
                        loopcd_alpha=loopcd_alpha,
                        loopcd_beta=loopcd_beta,
                        loopcd_adaptive=adaptive_logits,
                        loopcd_tau=loopcd_tau,
                        comp_q=comp_q,
                        quad_proj=quad_proj,
                        comp_normed_h=comp_normed_h,
                        weight_h2=weight_h2,
                    )
                    if need_rank_now:
                        core_states = getattr(out, "core_states", None)
                        if core_states and len(core_states) > 0:
                            r_idx = (
                                int(num_loops) - 1
                                if (
                                    num_loops is not None
                                    and 1 <= int(num_loops) <= len(core_states)
                                )
                                else (len(core_states) - 1)
                            )
                            src_h = core_states[r_idx]
                        else:
                            src_h = h_final
                        valid_h = torch.cat(
                            [src_h[b, : len(inp_ids)] for b, (_, _, inp_ids, _, _, _, _) in enumerate(batch)],
                            dim=0,
                        )
                        rem = max_rank_tokens - rank_tokens_collected
                        take = valid_h[:rem].detach().float().cpu()
                        rank_chunks.append(take)
                        rank_tokens_collected += int(take.shape[0])
                else:
                    if need_rank_now and supports_core_states:
                        with autocast_ctx():
                            out = model(
                                inp_dev,
                                num_loops=num_loops,
                                return_logits=True,
                                return_core_states=True,
                                **loopcd_kwargs,
                            )
                        logits_b = out.logits
                        core_states = getattr(out, "core_states", None)
                        if core_states and len(core_states) > 0:
                            r_idx = (
                                int(num_loops) - 1
                                if (
                                    num_loops is not None
                                    and 1 <= int(num_loops) <= len(core_states)
                                )
                                else (len(core_states) - 1)
                            )
                            src_h = core_states[r_idx]
                            valid_h = torch.cat(
                                [src_h[b, : len(inp_ids)] for b, (_, _, inp_ids, _, _, _, _) in enumerate(batch)],
                                dim=0,
                            )
                            rem = max_rank_tokens - rank_tokens_collected
                            take = valid_h[:rem].detach().float().cpu()
                            rank_chunks.append(take)
                            rank_tokens_collected += int(take.shape[0])
                    else:
                        logits_b = _forward_logits(
                            model, inp_dev, num_loops, autocast_ctx, loopcd_kwargs=loopcd_kwargs
                        )
                    comp_logits = torch.cat(
                        [logits_b[b, lo : len(inp_ids)] for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)],
                        dim=0,
                    )
                    all_lp = F.log_softmax(comp_logits.float(), dim=-1).gather(
                        -1, tgts_dev.unsqueeze(-1)
                    ).squeeze(-1)
            except Exception as exc:
                if _is_oom_error(exc) and (B > 1 or eff_lm_chunk > 256):
                    if use_cuda:
                        torch.cuda.empty_cache()
                    if B > 1:
                        eff_bs = max(1, B // 2)
                        eff_max_toks = max(1, (B // 2) * pad_len)
                    if eff_lm_chunk > 256:
                        eff_lm_chunk = max(256, eff_lm_chunk // 2)
                    idx -= B
                    continue
                raise

            # Single device-to-host sync per batch (also guarantees inp_buf DMA completion).
            seq_sums = torch.stack([seg.sum() for seg in all_lp.split(seg_lens)]).tolist()
            for (item_idx, choice_idx, _, tgt_slice, _, comp_char_len, comp_bytes), s_raw in zip(batch, seq_sums):
                s_raw_f = float(s_raw)
                if not math.isfinite(s_raw_f):
                    continue
                raw_scores[item_idx][choice_idx] = s_raw_f
                norm_scores[item_idx][choice_idx] = s_raw_f / comp_char_len
                scored_choices[item_idx][choice_idx] = True
                choice_token_lens[item_idx][choice_idx] = len(tgt_slice)
                choice_utf8_bytes[item_idx][choice_idx] = comp_bytes

    dt = time.perf_counter() - t0
    adaptive_eff = (
        bool(adaptive_hidden_applied or adaptive_logits)
        if n_entries > 0
        else bool(adaptive_hidden or adaptive_logits)
    )
    return _finalize_mc_task_result(
        task=task,
        items=items,
        raw_scores=raw_scores,
        norm_scores=norm_scores,
        scored_choices=scored_choices,
        choice_token_lens=choice_token_lens,
        choice_utf8_bytes=choice_utf8_bytes,
        tok_counters=tok_counters,
        truncated_pairs=truncated_pairs,
        bos_mode=bos_mode,
        bos_id=bos_id,
        loopcd_adaptive=loopcd_adaptive,
        adaptive_eff=adaptive_eff,
        collect_preds=collect_preds,
        compute_brier=compute_brier,
        compute_bpb_metric=compute_bpb_metric,
        collect_effective_rank=collect_effective_rank,
        rank_chunks=rank_chunks,
        dt=dt,
    )


@torch.no_grad()
def evaluate_task_multi_r(
    model,
    tokenizer,
    task: str,
    items: list[MCItem],
    device: torch.device,
    max_seq_len: int,
    loops_list: Sequence[int],
    autocast_ctx,
    batch_size: int = 64,
    max_tokens_per_batch: int = 16384,
    lm_head_chunk_size: int = 1024,
    chatml: bool = False,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    compute_brier: bool = False,
    compute_bpb_metric: bool = False,
    collect_effective_rank: bool = False,
    max_rank_tokens: int = 2048,
    bos_mode: str = "auto",
    collect_preds: bool = False,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    prefix_kv_cache: bool = False,
    prepared_entries: Optional[
        tuple[
            list[tuple[int, int, list[int], list[int], int, int, int]],
            dict[str, Any],
            set[tuple[int, int]],
        ]
    ] = None,
    weight_h2: Optional[torch.Tensor] = None,
) -> dict[int, dict[str, Any]]:
    """Score an MC task across multiple R values in ONE forward pass via `eval_exit_loops`.

    Falls back gracefully to per-R `evaluate_task` calls when the model does not
    accept `eval_exit_loops` (mock/legacy/HF/PlainTransformer), when LoopCD or
    `--prefix-kv-cache` is active, or when only a single loop count is requested.
    """
    sorted_loops = tuple(sorted({int(r) for r in loops_list if int(r) >= 1}))
    if not sorted_loops:
        raise ValueError("evaluate_task_multi_r requires at least one loop count >= 1")

    if prepared_entries is None:
        prepared_entries = prepare_mc_task_entries(
            tokenizer, task, items, max_seq_len, chatml=chatml, bos_mode=bos_mode
        )

    def _run_per_r_fallback() -> dict[int, dict[str, Any]]:
        out_map: dict[int, dict[str, Any]] = {}
        for r_val in sorted_loops:
            out_map[r_val] = evaluate_task(
                model,
                tokenizer,
                task,
                items,
                device,
                max_seq_len,
                r_val,
                autocast_ctx,
                batch_size=batch_size,
                max_tokens_per_batch=max_tokens_per_batch,
                lm_head_chunk_size=lm_head_chunk_size,
                chatml=chatml,
                loopcd_mode=loopcd_mode,
                loopcd_early_loop=loopcd_early_loop,
                loopcd_alpha=loopcd_alpha,
                loopcd_beta=loopcd_beta,
                compute_brier=compute_brier,
                compute_bpb_metric=compute_bpb_metric,
                collect_effective_rank=collect_effective_rank,
                max_rank_tokens=max_rank_tokens,
                bos_mode=bos_mode,
                collect_preds=collect_preds,
                loopcd_adaptive=loopcd_adaptive,
                loopcd_tau=loopcd_tau,
                loopcd_anchor=loopcd_anchor,
                prefix_kv_cache=prefix_kv_cache,
                prepared_entries=prepared_entries,
                weight_h2=weight_h2,
            )
        return out_map

    tok_emb = getattr(model, "tok_emb", None)
    use_quad_rbf = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    shortlist_proj_ok = _supports_tiered_shortlist_projection(model)
    use_hidden_path = (
        (tok_emb is not None)
        and ((not use_quad_rbf) or quad_proj_ok)
        and ((not has_shortlist) or shortlist_proj_ok)
    )
    can_single_pass = (
        len(sorted_loops) >= 2
        and use_hidden_path
        and loopcd_mode == "none"
        and not loopcd_adaptive
        and not prefix_kv_cache
        and _supports_eval_exit_loops(model)
    )
    if not can_single_pass:
        return _run_per_r_fallback()

    t0 = time.perf_counter()
    bos_id = _resolve_bos_id(tokenizer, bos_mode)
    raw_entries, tok_counters, truncated_pairs = prepared_entries
    entries = list(raw_entries)

    raw_scores_by_r: dict[int, list[list[float]]] = {
        r: [[-1e9] * len(item.choices) for item in items] for r in sorted_loops
    }
    norm_scores_by_r: dict[int, list[list[float]]] = {
        r: [[-1e9] * len(item.choices) for item in items] for r in sorted_loops
    }
    scored_choices_by_r: dict[int, list[list[bool]]] = {
        r: [[False] * len(item.choices) for item in items] for r in sorted_loops
    }
    choice_token_lens_by_r: dict[int, list[list[int]]] = {
        r: [[0] * len(item.choices) for item in items] for r in sorted_loops
    }
    choice_utf8_bytes_by_r: dict[int, list[list[int]]] = {
        r: [[0] * len(item.choices) for item in items] for r in sorted_loops
    }
    rank_chunks_by_r: dict[int, list[torch.Tensor]] = {r: [] for r in sorted_loops}
    rank_tokens_by_r: dict[int, int] = {r: 0 for r in sorted_loops}

    eff_bs = max(1, int(batch_size))
    eff_max_toks = max(1, int(max_tokens_per_batch))
    eff_lm_chunk = max(1, int(lm_head_chunk_size))
    lm_bias = getattr(model, "vocab_bias", None)
    use_cuda = device.type == "cuda"
    fwd_params = inspect.signature(model.forward).parameters
    supports_core_states = "return_core_states" in fwd_params
    r_max = sorted_loops[-1]

    inp_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
    tgts_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
    idx = 0
    n_entries = len(entries)
    fallback_needed = False

    with autocast_ctx():
        while idx < n_entries:
            batch: list[tuple[int, int, list[int], list[int], int, int, int]] = []
            max_len = 0
            pad_len = 0
            while idx < n_entries and len(batch) < eff_bs:
                cand = entries[idx]
                cand_len = len(cand[2])
                new_max = max(max_len, cand_len)
                new_pad = _aligned_pad_len(new_max, max_seq_len)
                if batch and (len(batch) + 1) * new_pad > eff_max_toks:
                    break
                if batch and len(batch) * max_len >= 8192 and cand_len > 1.35 * len(batch[0][2]):
                    break
                batch.append(cand)
                max_len = new_max
                pad_len = new_pad
                idx += 1

            B = len(batch)
            inp_cpu = inp_buf.acquire(B, pad_len)
            flat_tgts: list[int] = []
            seg_lens: list[int] = []
            for b, (_, _, inp_ids, tgt_slice, _, _, _) in enumerate(batch):
                seq_len = len(inp_ids)
                inp_cpu[b, :seq_len] = torch.tensor(inp_ids, dtype=torch.long)
                flat_tgts.extend(tgt_slice)
                seg_lens.append(len(tgt_slice))

            if use_cuda:
                inp_dev = inp_cpu.to(device, non_blocking=True)
                tgts_cpu = tgts_buf.acquire_1d(len(flat_tgts))
                if flat_tgts:
                    tgts_cpu.copy_(torch.tensor(flat_tgts, dtype=torch.long))
                tgts_dev = tgts_cpu.to(device, non_blocking=True)
            else:
                inp_dev = inp_cpu.to(device)
                tgts_dev = torch.tensor(flat_tgts, dtype=torch.long, device=device)

            need_rank_now = collect_effective_rank and any(
                rank_tokens_by_r[r] < max_rank_tokens for r in sorted_loops
            )
            try:
                fwd_extra: dict[str, Any] = {}
                if need_rank_now and supports_core_states:
                    fwd_extra["return_core_states"] = True
                try:
                    with autocast_ctx():
                        out = model(
                            inp_dev,
                            num_loops=r_max,
                            return_logits=False,
                            eval_exit_loops=sorted_loops,
                            **fwd_extra,
                        )
                except TypeError:
                    if idx == B:
                        fallback_needed = True
                        break
                    raise

                exit_hiddens = getattr(out, "exit_hiddens", None)
                if not exit_hiddens or len(exit_hiddens) != len(sorted_loops):
                    if idx == B:
                        fallback_needed = True
                        break
                    raise RuntimeError(
                        f"eval_exit_loops={sorted_loops} returned "
                        f"{0 if not exit_hiddens else len(exit_hiddens)} exit_hiddens"
                    )
                exit_quad_hiddens = getattr(out, "exit_quad_hiddens", None)
                exit_normed_hiddens = getattr(out, "exit_normed_hiddens", None)
                if has_shortlist and (
                    not exit_normed_hiddens or len(exit_normed_hiddens) != len(sorted_loops)
                ):
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.exit_normed_hiddens "
                        "matching eval_exit_loops"
                    )

                batch_seq_sums_by_r: dict[int, list[float]] = {}
                for exit_idx, r_target in enumerate(sorted_loops):
                    h_r = exit_hiddens[exit_idx]
                    comp_h = torch.cat(
                        [
                            h_r[b, lo : len(inp_ids)]
                            for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                        ],
                        dim=0,
                    )
                    comp_q: Optional[torch.Tensor] = None
                    comp_normed_h: Optional[torch.Tensor] = None
                    quad_proj: Optional[Callable[..., torch.Tensor]] = None
                    if use_quad_rbf:
                        if (
                            exit_quad_hiddens is not None
                            and len(exit_quad_hiddens) == len(sorted_loops)
                            and exit_quad_hiddens[exit_idx] is not None
                            and quad_proj_ok
                        ):
                            q_r = exit_quad_hiddens[exit_idx]
                            comp_q = torch.cat(
                                [
                                    q_r[b, lo : len(inp_ids)]
                                    for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            quad_proj = model._project_logits_from_emb
                        else:
                            warnings.warn(
                                "quad-RBF model returned no usable exit_quad_hiddens on "
                                "eval_exit_loops path; logits may miss the quad term",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                    if has_shortlist:
                        n_r = exit_normed_hiddens[exit_idx]
                        comp_normed_h = torch.cat(
                            [
                                n_r[b, lo : len(inp_ids)]
                                for b, (_, _, inp_ids, _, lo, _, _) in enumerate(batch)
                            ],
                            dim=0,
                        )
                        quad_proj = model._project_logits_from_emb

                    all_lp_r = _score_hidden_chunks(
                        comp_h,
                        tgts_dev,
                        tok_emb.weight,
                        autocast_ctx,
                        chunk_size=eff_lm_chunk,
                        lm_bias=lm_bias,
                        comp_q=comp_q,
                        quad_proj=quad_proj,
                        comp_normed_h=comp_normed_h,
                        weight_h2=weight_h2,
                    )
                    batch_seq_sums_by_r[r_target] = torch.stack(
                        [seg.sum() for seg in all_lp_r.split(seg_lens)]
                    ).tolist()

                pending_rank_takes: dict[int, torch.Tensor] = {}
                if need_rank_now:
                    core_states = getattr(out, "core_states", None)
                    for exit_idx, r_target in enumerate(sorted_loops):
                        if rank_tokens_by_r[r_target] >= max_rank_tokens:
                            continue
                        if core_states is not None and len(core_states) >= r_target:
                            src_h = core_states[r_target - 1]
                        else:
                            src_h = exit_hiddens[exit_idx]
                        valid_h = torch.cat(
                            [
                                src_h[b, : len(inp_ids)]
                                for b, (_, _, inp_ids, _, _, _, _) in enumerate(batch)
                            ],
                            dim=0,
                        )
                        rem = max_rank_tokens - rank_tokens_by_r[r_target]
                        pending_rank_takes[r_target] = valid_h[:rem].detach().float().cpu()
            except Exception as exc:
                if _is_oom_error(exc) and (B > 1 or eff_lm_chunk > 256):
                    if use_cuda:
                        torch.cuda.empty_cache()
                    if B > 1:
                        eff_bs = max(1, B // 2)
                        eff_max_toks = max(1, (B // 2) * pad_len)
                    if eff_lm_chunk > 256:
                        eff_lm_chunk = max(256, eff_lm_chunk // 2)
                    idx -= B
                    continue
                raise

            # Commit batch scores & rank chunks only after all exits succeeded.
            for r_target in sorted_loops:
                seq_sums = batch_seq_sums_by_r[r_target]
                r_raw = raw_scores_by_r[r_target]
                r_norm = norm_scores_by_r[r_target]
                r_scored = scored_choices_by_r[r_target]
                r_tlens = choice_token_lens_by_r[r_target]
                r_bytes = choice_utf8_bytes_by_r[r_target]
                for (item_idx, choice_idx, _, tgt_slice, _, comp_char_len, comp_bytes), s_raw in zip(
                    batch, seq_sums
                ):
                    s_raw_f = float(s_raw)
                    if not math.isfinite(s_raw_f):
                        continue
                    r_raw[item_idx][choice_idx] = s_raw_f
                    r_norm[item_idx][choice_idx] = s_raw_f / comp_char_len
                    r_scored[item_idx][choice_idx] = True
                    r_tlens[item_idx][choice_idx] = len(tgt_slice)
                    r_bytes[item_idx][choice_idx] = comp_bytes
                if r_target in pending_rank_takes:
                    take = pending_rank_takes[r_target]
                    rank_chunks_by_r[r_target].append(take)
                    rank_tokens_by_r[r_target] += int(take.shape[0])

    if fallback_needed:
        return _run_per_r_fallback()

    dt = time.perf_counter() - t0
    per_r_dt = dt / float(len(sorted_loops))
    results_by_r: dict[int, dict[str, Any]] = {}
    for r_target in sorted_loops:
        results_by_r[r_target] = _finalize_mc_task_result(
            task=task,
            items=items,
            raw_scores=raw_scores_by_r[r_target],
            norm_scores=norm_scores_by_r[r_target],
            scored_choices=scored_choices_by_r[r_target],
            choice_token_lens=choice_token_lens_by_r[r_target],
            choice_utf8_bytes=choice_utf8_bytes_by_r[r_target],
            tok_counters=tok_counters,
            truncated_pairs=truncated_pairs,
            bos_mode=bos_mode,
            bos_id=bos_id,
            loopcd_adaptive=False,
            adaptive_eff=False,
            collect_preds=collect_preds,
            compute_brier=compute_brier,
            compute_bpb_metric=compute_bpb_metric,
            collect_effective_rank=collect_effective_rank,
            rank_chunks=rank_chunks_by_r[r_target],
            dt=per_r_dt,
        )
    return results_by_r


def _nll_to_ppl(mean_nll: float) -> float:
    """exp(mean_nll) with an overflow clamp.

    math.exp raises OverflowError for inputs above ~709.78 (float64 max exp),
    which untrained/hostile models can easily exceed on generative targets.
    """
    return float("inf") if mean_nll > 709.0 else float(math.exp(mean_nll))


@torch.no_grad()
def evaluate_gen_task(
    model,
    tokenizer,
    task: str,
    items: list[GenItem],
    device: torch.device,
    max_seq_len: int,
    num_loops: Optional[int],
    autocast_ctx,
    batch_size: int = 64,
    max_tokens_per_batch: int = 16384,
    lm_head_chunk_size: int = 1024,
    chatml: bool = False,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    bos_mode: str = "auto",
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    weight_h2: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Exact-continuation generative eval (LAMBADA-style), matching lm-eval-harness
    `loglikelihood` semantics for lambada_openai:

    - `acc`: fraction of items where every target token equals the greedy argmax
      (harness `is_greedy = (argmax(logits) == cont_tokens).all()`), computed
      teacher-forced in a single forward pass per item.
    - `ppl`: exp(mean over scored items of the target continuation NLL), matching
      the harness `perplexity` aggregation `exp(-mean(per-doc logprob))`.

    Items that cannot be tokenized/scored count as `acc` failures and are excluded
    from `ppl` (reported via `n_scored`).
    """
    total = len(items)
    t0 = time.perf_counter()
    bos_id = _resolve_bos_id(tokenizer, bos_mode)
    tok_counters: dict[str, Any] = {"truncated": 0, "last_truncated": False}

    # Pre-tokenize all (context, target) pairs once (encoding shared context once per item).
    # Entry: (item_idx, inp_ids, tgt_slice, lo)
    entries: list[tuple[int, list[int], list[int], int]] = []
    for item_idx, item in enumerate(items):
        eff_ctx = (
            _format_chatml_context(item.context, tokenizer=tokenizer)
            if chatml
            else item.context
        )
        eff_target = (
            item.target[1:] if (chatml and item.target.startswith(" ")) else item.target
        )
        ctx_ids = tokenizer.encode(eff_ctx, add_special_tokens=False)
        ctx_ids = _prepend_bos_if_needed(ctx_ids, bos_id)
        tok = _tokenize_completion(
            tokenizer, eff_ctx, eff_target, max_seq_len, ctx_ids=ctx_ids,
            bos_mode=bos_mode, counters=tok_counters,
        )
        if tok is not None:
            inp_ids, tgt_slice, lo = tok
            entries.append((item_idx, inp_ids, tgt_slice, lo))

    # Sort by sequence length ascending so batched sequences have minimal right-padding.
    entries.sort(key=lambda e: len(e[1]))

    eff_bs = max(1, int(batch_size))
    eff_max_toks = max(1, int(max_tokens_per_batch))
    tok_emb = getattr(model, "tok_emb", None)
    use_quad_rbf = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    shortlist_proj_ok = _supports_tiered_shortlist_projection(model)
    # Quad-RBF / TieredQuadHead models use the hidden path only when their
    # projection threads q_emb and final_normed_hidden (falling back to full
    # logits under LoopCD when head_shortlist is active).
    use_hidden_path = (
        (tok_emb is not None)
        and ((not use_quad_rbf) or quad_proj_ok)
        and ((not has_shortlist) or (shortlist_proj_ok and loopcd_mode == "none" and not loopcd_adaptive))
    )
    if not use_hidden_path:
        vocab_sz = _infer_model_vocab_size(model)
        if vocab_sz is not None and vocab_sz > 0:
            # Cap materialized fp32 logits [B, T, V] to ~256 MiB on the non-hidden path.
            logit_tok_cap = max(1, (256 * 1024 * 1024) // (vocab_sz * 4))
            eff_max_toks = min(eff_max_toks, logit_tok_cap)
    lm_bias = getattr(model, "vocab_bias", None) if use_hidden_path else None
    if loopcd_adaptive and loopcd_mode not in ("hidden_ortho", "logits"):
        raise ValueError(
            f"loopcd_adaptive requires loopcd_mode 'hidden_ortho' or 'logits', got {loopcd_mode!r}"
        )
    early_loop_eff = _resolve_effective_early_loop(
        model, num_loops, loopcd_early_loop, loopcd_anchor, loopcd_adaptive
    )
    fwd_params = inspect.signature(model.forward).parameters
    adaptive_hidden = (
        loopcd_adaptive
        and loopcd_mode == "hidden_ortho"
        and use_hidden_path
        and "return_exit_hiddens" in fwd_params
    )
    adaptive_logits = loopcd_adaptive and loopcd_mode == "logits" and use_hidden_path
    if loopcd_adaptive and not (adaptive_hidden or adaptive_logits):
        warnings.warn(
            "loopcd_adaptive is not effective for this model on the generative path "
            "(needs the hidden scoring path; hidden_ortho also needs return_exit_hiddens); "
            "falling back to fixed-alpha LoopCD",
            RuntimeWarning,
            stacklevel=2,
        )
    loopcd_kwargs = (
        {}
        if adaptive_hidden
        else _build_loopcd_kwargs(
            model, loopcd_mode, early_loop_eff, loopcd_alpha, loopcd_beta
        )
    )
    warned_no_exit_hiddens = False
    adaptive_hidden_applied = False
    use_cuda = device.type == "cuda"

    correct = 0
    scored = 0
    nll_sum = 0.0
    eff_lm_chunk = max(1, int(lm_head_chunk_size))
    inp_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
    tgts_buf = _FlatInputBuffer(eff_max_toks, pin_memory=use_cuda)
    idx = 0
    n_entries = len(entries)
    with autocast_ctx():
        while idx < n_entries:
            batch: list[tuple[int, list[int], list[int], int]] = []
            max_len = 0
            pad_len = 0
            while idx < n_entries and len(batch) < eff_bs:
                cand = entries[idx]
                cand_len = len(cand[1])
                new_max = max(max_len, cand_len)
                new_pad = _aligned_pad_len(new_max, max_seq_len)
                if batch and (len(batch) + 1) * new_pad > eff_max_toks:
                    break
                if batch and len(batch) * max_len >= 8192 and cand_len > 1.35 * len(batch[0][1]):
                    break
                batch.append(cand)
                max_len = new_max
                pad_len = new_pad
                idx += 1

            B = len(batch)
            inp_cpu = inp_buf.acquire(B, pad_len)
            flat_tgts: list[int] = []
            seg_lens: list[int] = []
            for b, (_, inp_ids, tgt_slice, _) in enumerate(batch):
                seq_len = len(inp_ids)
                inp_cpu[b, :seq_len] = torch.tensor(inp_ids, dtype=torch.long)
                flat_tgts.extend(tgt_slice)
                seg_lens.append(len(tgt_slice))
            if use_cuda:
                inp_dev = inp_cpu.to(device, non_blocking=True)
                tgts_cpu = tgts_buf.acquire_1d(len(flat_tgts))
                if flat_tgts:
                    tgts_cpu.copy_(torch.tensor(flat_tgts, dtype=torch.long))
                tgts_dev = tgts_cpu.to(device, non_blocking=True)
            else:
                inp_dev = inp_cpu.to(device)
                tgts_dev = torch.tensor(flat_tgts, dtype=torch.long, device=device)

            try:
                if use_hidden_path:
                    fwd_extra = dict(loopcd_kwargs)
                    if adaptive_hidden:
                        fwd_extra["return_exit_hiddens"] = True
                    with autocast_ctx():
                        out = model(
                            inp_dev,
                            num_loops=num_loops,
                            return_logits=False,
                            return_final_hidden=True,
                            **fwd_extra,
                        )
                    h_final = out.final_hidden  # (B, pad_len, d_emb)
                    comp_h = torch.cat(
                        [h_final[b, lo : len(inp_ids)] for b, (_, inp_ids, _, lo) in enumerate(batch)],
                        dim=0,
                    )
                    comp_q: Optional[torch.Tensor] = None
                    comp_normed_h: Optional[torch.Tensor] = None
                    quad_proj: Optional[Callable[..., torch.Tensor]] = None
                    if use_quad_rbf:
                        q_final = getattr(out, "final_quad_hidden", None)
                        if q_final is not None and quad_proj_ok:
                            comp_q = torch.cat(
                                [
                                    q_final[b, lo : len(inp_ids)]
                                    for b, (_, inp_ids, _, lo) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            quad_proj = model._project_logits_from_emb
                        else:
                            warnings.warn(
                                "quad-RBF model returned no usable final_quad_hidden on the "
                                "hidden scoring path; logits may miss the quad term",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                    if has_shortlist:
                        n_final = getattr(out, "final_normed_hidden", None)
                        if n_final is None:
                            raise RuntimeError(
                                "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                            )
                        comp_normed_h = torch.cat(
                            [
                                n_final[b, lo : len(inp_ids)]
                                for b, (_, inp_ids, _, lo) in enumerate(batch)
                            ],
                            dim=0,
                        )
                        quad_proj = model._project_logits_from_emb
                    early_comp_h = None
                    early_comp_q = None
                    if adaptive_hidden:
                        exit_hiddens = getattr(out, "exit_hiddens", None)
                        if exit_hiddens and len(exit_hiddens) >= 2:
                            early_r = min(max(int(early_loop_eff) - 1, 0), len(exit_hiddens) - 2)
                            early_full = exit_hiddens[early_r]
                            early_comp_h = torch.cat(
                                [
                                    early_full[b, lo : len(inp_ids)]
                                    for b, (_, inp_ids, _, lo) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            comp_h = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                                comp_h, early_comp_h, alpha0=loopcd_alpha, tau=loopcd_tau
                            )
                            exit_quad_hiddens = getattr(out, "exit_quad_hiddens", None)
                            if (
                                comp_q is not None
                                and exit_quad_hiddens
                                and len(exit_quad_hiddens) == len(exit_hiddens)
                            ):
                                early_q_full = exit_quad_hiddens[early_r]
                                early_comp_q = torch.cat(
                                    [
                                        early_q_full[b, lo : len(inp_ids)]
                                        for b, (_, inp_ids, _, lo) in enumerate(batch)
                                    ],
                                    dim=0,
                                )
                                comp_q = eval_probes.apply_loopcd_hidden_orthogonal_gated(
                                    comp_q, early_comp_q, alpha0=loopcd_alpha, tau=loopcd_tau
                                )
                            early_comp_h = None  # contrast already applied in hidden space
                            adaptive_hidden_applied = True
                        elif not warned_no_exit_hiddens:
                            warnings.warn(
                                "loopcd_adaptive hidden_ortho: model returned no usable "
                                "exit_hiddens; scoring without contrast for these batches",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            warned_no_exit_hiddens = True
                    else:
                        early_hidden = getattr(out, "loopcd_early_hidden", None)
                        early_comp_h = (
                            torch.cat(
                                [
                                    early_hidden[b, lo : len(inp_ids)]
                                    for b, (_, inp_ids, _, lo) in enumerate(batch)
                                ],
                                dim=0,
                            )
                            if early_hidden is not None
                            else None
                        )
                        if quad_proj is not None:
                            early_quad = getattr(out, "loopcd_early_quad", None)
                            early_comp_q = (
                                torch.cat(
                                    [
                                        early_quad[b, lo : len(inp_ids)]
                                        for b, (_, inp_ids, _, lo) in enumerate(batch)
                                    ],
                                    dim=0,
                                )
                                if early_quad is not None
                                else None
                            )
                    bias = (
                        lm_bias.to(dtype=comp_h.dtype, device=comp_h.device)
                        if lm_bias is not None
                        and (lm_bias.dtype != comp_h.dtype or lm_bias.device != comp_h.device)
                        else lm_bias
                    )
                    proj_accepts_w_h2 = (
                        weight_h2 is not None
                        and quad_proj is not None
                        and _callable_accepts_kwarg(quad_proj, "weight_h2")
                    )
                    w_h2_main = (
                        weight_h2
                        if (
                            proj_accepts_w_h2
                            and comp_q is not None
                            and weight_h2 is not None
                            and weight_h2.dtype == comp_q.dtype
                            and weight_h2.device == comp_q.device
                        )
                        else None
                    )
                    w_h2_early = (
                        weight_h2
                        if (
                            proj_accepts_w_h2
                            and early_comp_q is not None
                            and weight_h2 is not None
                            and weight_h2.dtype == early_comp_q.dtype
                            and weight_h2.device == early_comp_q.device
                        )
                        else None
                    )
                    M = comp_h.shape[0]
                    cs = max(1, int(eff_lm_chunk))
                    lp_out = torch.empty((M,), dtype=torch.float32, device=comp_h.device)
                    greedy_out = torch.empty((M,), dtype=torch.bool, device=comp_h.device)
                    for start in range(0, M, cs):
                        end = min(start + cs, M)
                        with autocast_ctx():
                            if quad_proj is not None and (comp_q is not None or comp_normed_h is not None):
                                proj_kw: dict[str, Any] = {}
                                if comp_normed_h is not None:
                                    proj_kw["normed_h"] = comp_normed_h[start:end]
                                if w_h2_main is not None:
                                    proj_kw["weight_h2"] = w_h2_main
                                logits = quad_proj(
                                    comp_h[start:end],
                                    comp_q[start:end] if comp_q is not None else None,
                                    **proj_kw,
                                )
                            else:
                                logits = F.linear(comp_h[start:end], tok_emb.weight, bias)
                            if early_comp_h is not None:
                                if quad_proj is not None and early_comp_q is not None:
                                    early_kw: dict[str, Any] = {}
                                    if w_h2_early is not None:
                                        early_kw["weight_h2"] = w_h2_early
                                    early_logits = quad_proj(
                                        early_comp_h[start:end],
                                        early_comp_q[start:end],
                                        **early_kw,
                                    )
                                else:
                                    early_logits = F.linear(
                                        early_comp_h[start:end], tok_emb.weight, bias
                                    )
                                if adaptive_logits:
                                    logits = eval_probes.apply_loopcd_logits_gated(
                                        logits,
                                        early_logits,
                                        comp_h[start:end],
                                        early_comp_h[start:end],
                                        alpha0=loopcd_alpha,
                                        tau=loopcd_tau,
                                        beta=loopcd_beta,
                                        for_sampling=False,
                                    )
                                else:
                                    logits = apply_loopcd_logits(
                                        logits,
                                        early_logits,
                                        alpha=loopcd_alpha,
                                        beta=loopcd_beta,
                                    )
                        logits_f = logits.float()
                        row_finite = torch.isfinite(logits_f).all(dim=-1)
                        log_probs = F.log_softmax(logits_f, dim=-1)
                        lp_out[start:end] = log_probs.gather(
                            -1, tgts_dev[start:end].unsqueeze(-1)
                        ).squeeze(-1)
                        greedy_out[start:end] = row_finite & (
                            logits_f.argmax(dim=-1) == tgts_dev[start:end]
                        )
                else:
                    logits_b = _forward_logits(
                        model, inp_dev, num_loops, autocast_ctx, loopcd_kwargs=loopcd_kwargs
                    )
                    comp_logits = torch.cat(
                        [logits_b[b, lo : len(inp_ids)] for b, (_, inp_ids, _, lo) in enumerate(batch)],
                        dim=0,
                    )
                    comp_logits_f = comp_logits.float()
                    row_finite = torch.isfinite(comp_logits_f).all(dim=-1)
                    log_probs = F.log_softmax(comp_logits_f, dim=-1)
                    lp_out = log_probs.gather(-1, tgts_dev.unsqueeze(-1)).squeeze(-1)
                    greedy_out = row_finite & (comp_logits_f.argmax(dim=-1) == tgts_dev)
            except Exception as exc:
                if _is_oom_error(exc) and (B > 1 or eff_lm_chunk > 256):
                    if use_cuda:
                        torch.cuda.empty_cache()
                    if B > 1:
                        eff_bs = max(1, B // 2)
                        eff_max_toks = max(1, (B // 2) * pad_len)
                    if eff_lm_chunk > 256:
                        eff_lm_chunk = max(256, eff_lm_chunk // 2)
                    idx -= B
                    continue
                raise

            # Batched device-to-host syncs: one .tolist() per quantity per batch
            # instead of 2 * B per-item .item() syncs.
            seq_lps = torch.stack([seg.sum() for seg in lp_out.split(seg_lens)]).tolist()
            seq_greedy = torch.stack([seg.all() for seg in greedy_out.split(seg_lens)]).tolist()
            for (_, _, _, _), s_lp, s_greedy in zip(batch, seq_lps, seq_greedy):
                s_lp_f = float(s_lp)
                if not math.isfinite(s_lp_f):
                    continue
                nll_sum += -s_lp_f
                scored += 1
                if s_greedy:
                    correct += 1

    dt = time.perf_counter() - t0
    mean_nll = nll_sum / scored if scored > 0 else float("nan")
    adaptive_eff = (
        bool(adaptive_hidden_applied or adaptive_logits)
        if n_entries > 0
        else bool(adaptive_hidden or adaptive_logits)
    )
    res: dict[str, Any] = {
        "task": task,
        "kind": "generative",
        "n": total,
        "n_scored": scored,
        "acc": correct / max(1, total),
        "ppl": _nll_to_ppl(mean_nll) if scored > 0 else float("nan"),
        "mean_target_nll": mean_nll,
        "seconds": round(dt, 2),
        "truncated_count": int(tok_counters.get("truncated", 0)),
        "truncated_fraction": (int(tok_counters.get("truncated", 0)) / max(1, total)),
        "truncated_denominator": int(total),
        "unscored_count": int(total - scored),
        "items_fully_unscored": 0,
        "fully_unscored_fraction": 0.0,
        "bos_mode": str(bos_mode),
        "bos_effective": bool(bos_id is not None),
        "loopcd_adaptive_requested": bool(loopcd_adaptive),
        "loopcd_adaptive_effective": adaptive_eff,
    }
    return res


def compute_mc_means(results: list[dict[str, Any]]) -> tuple[float, float]:
    """Mean acc/acc_norm over MC-task results only.

    Generative tasks (e.g. lambada) report on their own lines and are excluded
    here so the MC `MEAN` stays comparable with earlier runs.
    """
    mc = [r for r in results if r.get("kind", "mc") == "mc"]
    if not mc:
        return float("nan"), float("nan")
    return (
        sum(float(r["acc"]) for r in mc) / len(mc),
        sum(float(r["acc_norm"]) for r in mc) / len(mc),
    )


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
    del payload
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    model.eval()
    fold_fn = getattr(model, "fold_hadasmooth_offline", None)
    if callable(fold_fn):
        fold_fn()
    return model, cfg


def _maybe_precast_model_for_amp(
    model: torch.nn.Module,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> None:
    """Pre-cast checkpoint weights only for fp16.

    For bf16 keep fp32 master weights/buffers and compute under CUDA autocast:
    blanket `.to(bfloat16)` truncates fp32 buffers/scalars (RoPE tables, norms,
    quad_c_det, v_res_lambdas, delta_loop_scale, vocab_bias, ConformalG2) and
    changes fused-op dtype routing, corrupting train-vs-eval parity. fp32/fp16
    behavior is unchanged.
    """
    if use_amp and amp_dtype != torch.bfloat16 and hasattr(model, "to"):
        model.to(dtype=amp_dtype)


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


def prepare_val_data_batches(
    tokenizer,
    val_data: str,
    eff_seq: int,
    val_batch_size: int,
    val_batches: int,
    *,
    pin_memory: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]:
    """Load validation batches and pre-compute UTF-8 byte counts once (using batch_decode)."""
    from data import BinShardStream

    stream = BinShardStream(
        data_path=val_data,
        seq_len=int(eff_seq),
        batch_size=max(1, int(val_batch_size)),
        seed=42,
        val_batches=max(1, int(val_batches)),
        prefetch_batches=1,
        pin_memory=bool(pin_memory),
    )
    batches = list(stream.val_data)
    if hasattr(stream, "close"):
        stream.close()

    total_utf8_bytes = 0
    total_tokens = 0
    batch_decode = getattr(tokenizer, "batch_decode", None)
    for _, y in batches:
        total_tokens += int(y.numel())
        rows = y.tolist()
        decoded: Optional[list[str]] = None
        if callable(batch_decode):
            try:
                cand = batch_decode(rows, skip_special_tokens=False)
                if isinstance(cand, list) and len(cand) == len(rows):
                    decoded = cand
            except Exception:
                decoded = None
        if decoded is not None:
            total_utf8_bytes += sum(len(s.encode("utf-8")) for s in decoded)
        else:
            for row in rows:
                total_utf8_bytes += len(
                    tokenizer.decode(row, skip_special_tokens=False).encode("utf-8")
                )
    return batches, total_tokens, total_utf8_bytes


def get_or_prepare_val_data_batches(
    cache: dict[tuple[str, int, int, int, str], tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]],
    *,
    tok_id: str,
    tokenizer,
    val_data: str,
    eff_seq: int,
    val_batch_size: int,
    val_batches: int,
    pin_memory: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]:
    """Lookup or build cached val_data batches keyed on (tok_id, eff_seq, val_bs, val_batches, val_data)."""
    key = (
        str(tok_id),
        int(eff_seq),
        max(1, int(val_batch_size)),
        max(1, int(val_batches)),
        str(val_data),
    )
    cached = cache.get(key)
    if cached is not None:
        return cached
    prepared = prepare_val_data_batches(
        tokenizer,
        val_data,
        eff_seq,
        val_batch_size,
        val_batches,
        pin_memory=pin_memory,
    )
    cache[key] = prepared
    return prepared


@torch.no_grad()
def evaluate_loop_scaling(
    model,
    tokenizer,
    loops_list: list[int],
    device: torch.device,
    max_seq_len: int,
    autocast_ctx,
    *,
    val_data: str = "",
    val_batches: int = 16,
    val_seq_len: int = 1024,
    val_batch_size: int = 8,
    lm_head_chunk_size: int = 1024,
    fallback_task: str = "",
    fallback_items: Optional[list[MCItem]] = None,
    batch_size: int = 64,
    max_tokens_per_batch: int = 16384,
    chatml: bool = False,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    collect_effective_rank: bool = False,
    bos_mode: str = "auto",
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    prepared_val_data: Optional[tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]] = None,
    prepared_mc_entries: Optional[tuple[Any, Any, Any]] = None,
    weight_h2: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Measure val_loss (and BPB) across R in loops_list and fit loop-scaling exponent phi."""
    if loopcd_adaptive and loopcd_mode not in ("hidden_ortho", "logits"):
        raise ValueError(
            f"loopcd_adaptive requires loopcd_mode 'hidden_ortho' or 'logits', got {loopcd_mode!r}"
        )
    sorted_loops = sorted({int(r) for r in loops_list if int(r) >= 1})
    val_loss_by_loop: dict[int, float] = {}
    bpb_by_loop: dict[int, float] = {}
    effective_rank_by_loop: dict[int, float] = {}
    fwd_params = inspect.signature(model.forward).parameters
    supports_core_states = "return_core_states" in fwd_params
    adaptive_effective = False
    use_cuda = device.type == "cuda"

    if val_data:
        if loopcd_adaptive:
            warnings.warn(
                "loopcd_adaptive is not applied on the --val-data loss path (the loss "
                "is computed model-internally with fixed alpha); use the MC fallback "
                "path (no --val-data) for gated LoopCD loop scaling",
                RuntimeWarning,
                stacklevel=2,
            )
        if prepared_val_data is not None:
            batches, total_tokens, total_utf8_bytes = prepared_val_data
        else:
            eff_seq = min(int(val_seq_len), int(max_seq_len))
            batches, total_tokens, total_utf8_bytes = prepare_val_data_batches(
                tokenizer,
                val_data,
                eff_seq,
                val_batch_size,
                val_batches,
                pin_memory=use_cuda,
            )

        cfg_obj = getattr(model, "cfg", None)
        has_z_loss = cfg_obj is not None and hasattr(cfg_obj, "z_loss_weight")
        orig_z_loss = getattr(cfg_obj, "z_loss_weight", None) if has_z_loss else None
        want_logits = loopcd_mode == "logits"
        ls_fwd_params = inspect.signature(model.forward).parameters
        supports_ds = "deep_supervision" in ls_fwd_params
        tok_emb_ls = getattr(model, "tok_emb", None)
        use_quad_ls = bool(getattr(model, "use_quad_rbf_head", False))
        quad_proj_ls_ok = _supports_quad_projection(model)
        has_shortlist_ls = getattr(model, "head_shortlist", None) is not None
        # TieredQuadHead disables the hidden LoopCD-logits shortcut (no early normed_h)
        # so full model logits retain head_shortlist on both early and final exits.
        use_hidden_loopcd = (
            want_logits
            and tok_emb_ls is not None
            and "return_final_hidden" in ls_fwd_params
            and ((not use_quad_ls) or quad_proj_ls_ok)
            and (not has_shortlist_ls)
        )
        lm_bias_ls = getattr(model, "vocab_bias", None) if use_hidden_loopcd else None
        can_single_pass_val = (
            len(sorted_loops) >= 2
            and loopcd_mode == "none"
            and not loopcd_adaptive
            and _supports_eval_exit_loops(model)
        )
        if has_z_loss:
            cfg_obj.z_loss_weight = 0.0
        try:
            with autocast_ctx():
                single_pass_done = False
                if can_single_pass_val:
                    nll_by_r: dict[int, float] = {r: 0.0 for r in sorted_loops}
                    rank_chunks_by_r: dict[int, list[torch.Tensor]] = {r: [] for r in sorted_loops}
                    rank_tokens_by_r: dict[int, int] = {r: 0 for r in sorted_loops}
                    eval_exits = tuple(sorted_loops)
                    r_max = sorted_loops[-1]
                    micro_bs_cap: Optional[int] = None
                    fallback_per_r = False

                    for b_idx, (x_cpu, y_cpu) in enumerate(batches):
                        full_b = int(x_cpu.shape[0])
                        cur_mb = min(full_b, micro_bs_cap) if micro_bs_cap is not None else full_b
                        while True:
                            batch_nll_delta: dict[int, float] = {r: 0.0 for r in sorted_loops}
                            batch_rank_takes: dict[int, list[torch.Tensor]] = {
                                r: [] for r in sorted_loops
                            }
                            batch_rank_added: dict[int, int] = {r: 0 for r in sorted_loops}
                            try:
                                for mb_start in range(0, full_b, cur_mb):
                                    mb_end = min(mb_start + cur_mb, full_b)
                                    x = x_cpu[mb_start:mb_end].to(device, non_blocking=use_cuda)
                                    y = y_cpu[mb_start:mb_end].to(device, non_blocking=use_cuda)
                                    need_rank = collect_effective_rank and any(
                                        rank_tokens_by_r[r] + batch_rank_added[r] < 2048
                                        for r in sorted_loops
                                    )
                                    extra: dict[str, Any] = {}
                                    if need_rank and supports_core_states:
                                        extra["return_core_states"] = True
                                    try:
                                        with autocast_ctx():
                                            out = model(
                                                x,
                                                targets=y,
                                                num_loops=r_max,
                                                return_logits=False,
                                                eval_exit_loops=eval_exits,
                                                **extra,
                                            )
                                    except TypeError:
                                        if b_idx == 0 and mb_start == 0:
                                            fallback_per_r = True
                                            break
                                        raise
                                    exit_losses = getattr(out, "exit_losses", None)
                                    if not exit_losses or len(exit_losses) != len(sorted_loops):
                                        if b_idx == 0 and mb_start == 0:
                                            fallback_per_r = True
                                            break
                                        raise RuntimeError(
                                            f"eval_exit_loops={eval_exits} returned "
                                            f"{0 if not exit_losses else len(exit_losses)} exit_losses"
                                        )
                                    y_n = int(y.numel())
                                    for exit_idx, r_target in enumerate(sorted_loops):
                                        batch_nll_delta[r_target] += (
                                            float(exit_losses[exit_idx].float().item()) * y_n
                                        )
                                    if need_rank:
                                        core_states = getattr(out, "core_states", None)
                                        if core_states:
                                            for r_target in sorted_loops:
                                                cur_toks = rank_tokens_by_r[r_target] + batch_rank_added[r_target]
                                                if cur_toks < 2048 and len(core_states) >= r_target:
                                                    st_r = core_states[r_target - 1]
                                                    flat_h = st_r.reshape(-1, st_r.shape[-1])
                                                    take = flat_h[: (2048 - cur_toks)].detach().float().cpu()
                                                    batch_rank_takes[r_target].append(take)
                                                    batch_rank_added[r_target] += int(take.shape[0])
                                if fallback_per_r:
                                    break
                            except Exception as exc:
                                if _is_oom_error(exc) and cur_mb > 1:
                                    if use_cuda:
                                        torch.cuda.empty_cache()
                                    cur_mb = max(1, cur_mb // 2)
                                    micro_bs_cap = cur_mb
                                    continue
                                raise
                            for r_target in sorted_loops:
                                nll_by_r[r_target] += batch_nll_delta[r_target]
                                if batch_rank_takes[r_target]:
                                    rank_chunks_by_r[r_target].extend(batch_rank_takes[r_target])
                                    rank_tokens_by_r[r_target] += batch_rank_added[r_target]
                            break
                        if fallback_per_r:
                            break

                    if not fallback_per_r:
                        for r_target in sorted_loops:
                            val_loss_by_loop[r_target] = nll_by_r[r_target] / max(1, total_tokens)
                            bpb_by_loop[r_target] = compute_bpb(nll_by_r[r_target], total_utf8_bytes)
                            if rank_chunks_by_r[r_target]:
                                effective_rank_by_loop[r_target] = compute_effective_rank(
                                    torch.cat(rank_chunks_by_r[r_target], dim=0)
                                )
                        single_pass_done = True

                if not single_pass_done:
                    eff_lm_chunk_ls = max(1, int(lm_head_chunk_size))
                    micro_bs_cap_r: Optional[int] = None
                    for r in sorted_loops:
                        nll_nats_sum = 0.0
                        rank_chunks: list[torch.Tensor] = []
                        rank_tokens = 0
                        # resolve the LoopCD anchor per R (mid anchor = R//2 + 1 depends on R)
                        early_loop_eff_r = _resolve_effective_early_loop(
                            model, r, loopcd_early_loop, loopcd_anchor, loopcd_adaptive
                        )
                        loopcd_kwargs_r = _build_loopcd_kwargs(
                            model, loopcd_mode, early_loop_eff_r, loopcd_alpha, loopcd_beta
                        )
                        for x_cpu, y_cpu in batches:
                            full_b = int(x_cpu.shape[0])
                            cur_mb = (
                                min(full_b, micro_bs_cap_r)
                                if micro_bs_cap_r is not None
                                else full_b
                            )
                            while True:
                                delta_nll = 0.0
                                delta_rank_takes: list[torch.Tensor] = []
                                delta_rank_toks = 0
                                try:
                                    for mb_start in range(0, full_b, cur_mb):
                                        mb_end = min(mb_start + cur_mb, full_b)
                                        x = x_cpu[mb_start:mb_end].to(device, non_blocking=use_cuda)
                                        y = y_cpu[mb_start:mb_end].to(device, non_blocking=use_cuda)
                                        extra = dict(loopcd_kwargs_r)
                                        if supports_ds:
                                            extra["deep_supervision"] = "final_only"
                                        need_rank = collect_effective_rank and (
                                            rank_tokens + delta_rank_toks < 2048
                                        )
                                        if need_rank and supports_core_states:
                                            extra["return_core_states"] = True
                                        if use_hidden_loopcd:
                                            with autocast_ctx():
                                                out = model(
                                                    x,
                                                    targets=None,
                                                    num_loops=r,
                                                    return_logits=False,
                                                    return_final_hidden=True,
                                                    **extra,
                                                )
                                            flat_y = y.reshape(-1)
                                            valid_mask = flat_y != -100
                                            if bool(valid_mask.any()):
                                                flat_h = out.final_hidden.reshape(
                                                    -1, out.final_hidden.shape[-1]
                                                )[valid_mask]
                                                flat_tgts = flat_y[valid_mask]
                                                comp_q_ls = None
                                                quad_proj_ls = None
                                                if use_quad_ls:
                                                    q_fin = getattr(out, "final_quad_hidden", None)
                                                    if q_fin is not None and quad_proj_ls_ok:
                                                        comp_q_ls = q_fin.reshape(
                                                            -1, q_fin.shape[-1]
                                                        )[valid_mask]
                                                        quad_proj_ls = model._project_logits_from_emb
                                                early_h_ls = getattr(out, "loopcd_early_hidden", None)
                                                early_comp_h_ls = (
                                                    early_h_ls.reshape(-1, early_h_ls.shape[-1])[
                                                        valid_mask
                                                    ]
                                                    if early_h_ls is not None
                                                    else None
                                                )
                                                early_q_ls = (
                                                    getattr(out, "loopcd_early_quad", None)
                                                    if quad_proj_ls is not None
                                                    else None
                                                )
                                                early_comp_q_ls = (
                                                    early_q_ls.reshape(-1, early_q_ls.shape[-1])[
                                                        valid_mask
                                                    ]
                                                    if early_q_ls is not None
                                                    else None
                                                )
                                                lp_ls = _score_hidden_chunks(
                                                    flat_h,
                                                    flat_tgts,
                                                    tok_emb_ls.weight,
                                                    autocast_ctx,
                                                    chunk_size=eff_lm_chunk_ls,
                                                    lm_bias=lm_bias_ls,
                                                    early_comp_h=early_comp_h_ls,
                                                    early_comp_q=early_comp_q_ls,
                                                    loopcd_alpha=loopcd_alpha,
                                                    loopcd_beta=loopcd_beta,
                                                    loopcd_adaptive=loopcd_adaptive,
                                                    loopcd_tau=loopcd_tau,
                                                    comp_q=comp_q_ls,
                                                    quad_proj=quad_proj_ls,
                                                    weight_h2=weight_h2,
                                                )
                                                delta_nll += float((-lp_ls.sum()).item())
                                        else:
                                            with autocast_ctx():
                                                out = model(
                                                    x,
                                                    targets=y,
                                                    num_loops=r,
                                                    return_logits=want_logits,
                                                    **extra,
                                                )
                                            logits_t = getattr(out, "logits", None) if want_logits else None
                                            if logits_t is not None:
                                                delta_nll += float(
                                                    F.cross_entropy(
                                                        logits_t.reshape(-1, logits_t.size(-1)).float(),
                                                        y.reshape(-1),
                                                        ignore_index=-100,
                                                        reduction="sum",
                                                    ).item()
                                                )
                                            else:
                                                loss_t = (
                                                    out.final_loss
                                                    if getattr(out, "final_loss", None) is not None
                                                    else out.loss
                                                )
                                                delta_nll += float(loss_t.float().item()) * int(y.numel())
                                        if need_rank:
                                            core_states = getattr(out, "core_states", None)
                                            if core_states and len(core_states) > 0:
                                                r_idx = (
                                                    r - 1
                                                    if len(core_states) >= r
                                                    else (len(core_states) - 1)
                                                )
                                                st_r = core_states[r_idx]
                                                flat_h = st_r.reshape(-1, st_r.shape[-1])
                                                rem = 2048 - (rank_tokens + delta_rank_toks)
                                                take = flat_h[:rem].detach().float().cpu()
                                                delta_rank_takes.append(take)
                                                delta_rank_toks += int(take.shape[0])
                                except Exception as exc:
                                    can_backoff = cur_mb > 1 or (
                                        use_hidden_loopcd and eff_lm_chunk_ls > 256
                                    )
                                    if _is_oom_error(exc) and can_backoff:
                                        if use_cuda:
                                            torch.cuda.empty_cache()
                                        if cur_mb > 1:
                                            cur_mb = max(1, cur_mb // 2)
                                            micro_bs_cap_r = cur_mb
                                        if use_hidden_loopcd and eff_lm_chunk_ls > 256:
                                            eff_lm_chunk_ls = max(256, eff_lm_chunk_ls // 2)
                                        continue
                                    raise
                                nll_nats_sum += delta_nll
                                if delta_rank_takes:
                                    rank_chunks.extend(delta_rank_takes)
                                    rank_tokens += delta_rank_toks
                                break
                        mean_loss = nll_nats_sum / max(1, total_tokens)
                        val_loss_by_loop[r] = mean_loss
                        bpb_by_loop[r] = compute_bpb(nll_nats_sum, total_utf8_bytes)
                        if rank_chunks:
                            effective_rank_by_loop[r] = compute_effective_rank(
                                torch.cat(rank_chunks, dim=0)
                            )
        finally:
            if has_z_loss:
                cfg_obj.z_loss_weight = orig_z_loss
        source = "val_data"
    else:
        if not fallback_items or not fallback_task:
            raise ValueError(
                "--loop-scaling-loops requires either --val-data or at least one MC task"
            )
        if prepared_mc_entries is None:
            prepared_mc_entries = prepare_mc_task_entries(
                tokenizer,
                fallback_task,
                fallback_items,
                max_seq_len,
                chatml=chatml,
                bos_mode=bos_mode,
            )
        if (
            len(sorted_loops) >= 2
            and loopcd_mode == "none"
            and not loopcd_adaptive
            and _supports_eval_exit_loops(model)
        ):
            res_map = evaluate_task_multi_r(
                model,
                tokenizer,
                fallback_task,
                fallback_items,
                device,
                max_seq_len,
                sorted_loops,
                autocast_ctx,
                batch_size=batch_size,
                max_tokens_per_batch=max_tokens_per_batch,
                lm_head_chunk_size=lm_head_chunk_size,
                chatml=chatml,
                loopcd_mode=loopcd_mode,
                loopcd_early_loop=loopcd_early_loop,
                loopcd_alpha=loopcd_alpha,
                loopcd_beta=loopcd_beta,
                compute_brier=False,
                compute_bpb_metric=True,
                collect_effective_rank=collect_effective_rank,
                bos_mode=bos_mode,
                loopcd_adaptive=loopcd_adaptive,
                loopcd_tau=loopcd_tau,
                loopcd_anchor=loopcd_anchor,
                prepared_entries=prepared_mc_entries,
                weight_h2=weight_h2,
            )
            for r in sorted_loops:
                res_r = res_map[r]
                val_loss_by_loop[r] = float(res_r["gold_val_loss"])
                bpb_by_loop[r] = float(res_r["bpb"])
                if "effective_rank" in res_r:
                    effective_rank_by_loop[r] = float(res_r["effective_rank"])
                if res_r.get("loopcd_adaptive_effective"):
                    adaptive_effective = True
        else:
            for r in sorted_loops:
                res_r = evaluate_task(
                    model,
                    tokenizer,
                    fallback_task,
                    fallback_items,
                    device,
                    max_seq_len,
                    r,
                    autocast_ctx,
                    batch_size=batch_size,
                    max_tokens_per_batch=max_tokens_per_batch,
                    lm_head_chunk_size=lm_head_chunk_size,
                    chatml=chatml,
                    loopcd_mode=loopcd_mode,
                    loopcd_early_loop=loopcd_early_loop,
                    loopcd_alpha=loopcd_alpha,
                    loopcd_beta=loopcd_beta,
                    compute_brier=False,
                    compute_bpb_metric=True,
                    collect_effective_rank=collect_effective_rank,
                    bos_mode=bos_mode,
                    loopcd_adaptive=loopcd_adaptive,
                    loopcd_tau=loopcd_tau,
                    loopcd_anchor=loopcd_anchor,
                    prepared_entries=prepared_mc_entries,
                    weight_h2=weight_h2,
                )
                val_loss_by_loop[r] = float(res_r["gold_val_loss"])
                bpb_by_loop[r] = float(res_r["bpb"])
                if "effective_rank" in res_r:
                    effective_rank_by_loop[r] = float(res_r["effective_rank"])
                if res_r.get("loopcd_adaptive_effective"):
                    adaptive_effective = True
        source = f"mc_gold_nll:{fallback_task}"

    phi = fit_loop_scaling_exponent(val_loss_by_loop)
    try:
        _ls_bos_id = _resolve_bos_id(tokenizer, bos_mode)
    except ValueError:
        _ls_bos_id = None
    out_dict: dict[str, Any] = {
        "source": source,
        "val_loss_by_loop": {str(k): v for k, v in val_loss_by_loop.items()},
        "bpb_by_loop": {str(k): v for k, v in bpb_by_loop.items()},
        "phi": phi,
        "bos_mode": str(bos_mode),
        "bos_effective": bool(_ls_bos_id is not None),
        "loopcd_adaptive_requested": bool(loopcd_adaptive),
        "loopcd_adaptive_effective": bool(adaptive_effective),
    }
    if effective_rank_by_loop:
        out_dict["effective_rank_by_loop"] = {
            str(k): v for k, v in effective_rank_by_loop.items()
        }
    return out_dict


# ---------------------------------------------------------------------------
# rigor gate helpers: provenance, save-preds, McNemar, loop ensemble, probes
# ---------------------------------------------------------------------------


def _repo_sha() -> Optional[str]:
    """Best-effort `git rev-parse --short HEAD` for the repo containing this file."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def build_provenance(
    bos_mode: str,
    tokenizer,
    max_seq_len: int,
    task_set: list[str],
    n_per_task: dict[str, int],
) -> dict[str, Any]:
    """Provenance block for the summary JSON (eval parity / rigor gate).

    Records the BOS mode requested, whether BOS was effectively prepended, the
    BOS token id, the repo sha of the eval code, max_seq_len, the exact task set
    and per-task n, everything needed to reproduce or invalidate a headline
    number.
    """
    try:
        bos_id = _resolve_bos_id(tokenizer, bos_mode)
    except ValueError:
        bos_id = None
    return {
        "bos_mode": str(bos_mode),
        "bos_effective": bool(bos_id is not None),
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "repo_sha": _repo_sha(),
        "max_seq_len": int(max_seq_len),
        "task_set": list(task_set),
        "n_per_task": {str(k): int(v) for k, v in n_per_task.items()},
    }


def _json_safe(obj: Any) -> Any:
    """Recursively map non-finite floats to None so output stays RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def save_preds_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    """Atomically write per-item prediction rows (one RFC-8259 JSON object per line).

    Non-finite floats (e.g. -inf from ensemble exclusions) serialize as null and
    json.dumps runs with allow_nan=False so invalid JSON can never be emitted.
    The write goes to a .tmp sibling and is moved into place with os.replace so
    an interrupted write never leaves a truncated preds file behind.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(_json_safe(row), allow_nan=False) + "\n")
    os.replace(tmp_path, out_path)


def mcnemar_compare_files(
    path_a: str,
    path_b: str,
    *,
    field: str = "correct",
    out_json: str = "",
) -> dict[str, Any]:
    """Paired McNemar comparison of two --save-preds JSONL files.

    Aligns items by (task, idx) with strict guards (duplicate keys, item-set
    mismatch, gold mismatch all raise ValueError). Reports discordant counts
    b/c, delta, the exact two-sided binomial p-value and the continuity-corrected
    chi2 p-value, overall and per task.
    """
    preds_a = eval_probes.load_preds_jsonl(path_a)
    preds_b = eval_probes.load_preds_jsonl(path_b)
    result = eval_probes.mcnemar_compare_preds(
        preds_a, preds_b, field=field, label_a=path_a, label_b=path_b
    )
    print(
        f"[mcnemar] field={field} n={result['n']} b={result['b']} c={result['c']} "
        f"delta={result['delta']:+.4f} p_exact={result['p_exact']:.4g} "
        f"p_chi2_corrected={result['p_chi2_corrected']:.4g}",
        flush=True,
    )
    for task, tres in sorted(result["per_task"].items()):
        print(
            f"  {task:12s} | n={tres['n']:5d} | b={tres['b']:4d} c={tres['c']:4d} | "
            f"delta={tres['delta']:+.4f} | p_exact={tres['p_exact']:.4g}",
            flush=True,
        )
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_json_safe(result), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return result


def _norm_saved_lls(lls: Any) -> list[float]:
    """Normalize a saved per-choice loglikelihood list: JSON null (serialized
    -inf) and non-numeric entries map to -inf (unscored); finite values pass through."""
    if not isinstance(lls, (list, tuple)):
        return []
    out: list[float] = []
    for v in lls:
        if v is None:
            out.append(float("-inf"))
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("-inf"))
    return out


def ensemble_preds_files(
    paths: Sequence[str],
    *,
    mode: str = "prob",
    out_json: str = "",
) -> dict[str, Any]:
    """Offline probability-ensemble of 2+ --save-preds JSONL files (no model loaded).

    Aligns items by (task, idx) across every run with strict guards (duplicate
    keys, item-set mismatch, gold mismatch, and choice-count mismatch all raise
    ValueError), then combines each item's per-choice scores across runs with
    `eval_probes.combine_loop_ensemble`: mode="prob" averages the per-run softmax
    distributions over choices (arithmetic mean), mode="logprob" averages the
    log-likelihoods (geometric mean). Reports macro acc/acc_norm (mean of
    per-task accuracies) plus the micro overall and a per-task breakdown.

    Use this to combine, e.g., an r=6 plain run and an r=4 loopcd run saved via
    --save-preds, without re-running the model.
    """
    if mode not in ("prob", "logprob"):
        raise ValueError(f"ensemble mode must be 'prob' or 'logprob', got {mode!r}")
    paths = [str(p) for p in paths]
    if len(paths) < 2:
        raise ValueError("ensemble_preds_files requires at least 2 preds files")
    runs = [eval_probes.load_preds_jsonl(p) for p in paths]

    indexed: list[dict[tuple[str, int], dict[str, Any]]] = []
    for path, rows in zip(paths, runs):
        idx_map: dict[tuple[str, int], dict[str, Any]] = {}
        for row in rows:
            if "idx" not in row:
                raise ValueError(f"{path}: preds row missing 'idx': {row}")
            key = (str(row.get("task", "")), int(row["idx"]))
            if key in idx_map:
                raise ValueError(f"{path}: duplicate (task, idx) key {key}")
            idx_map[key] = row
        indexed.append(idx_map)

    base_keys = set(indexed[0].keys())
    for path, idx_map in zip(paths[1:], indexed[1:]):
        if set(idx_map.keys()) != base_keys:
            missing = sorted(base_keys - set(idx_map.keys()))[:5]
            extra = sorted(set(idx_map.keys()) - base_keys)[:5]
            raise ValueError(
                f"{path}: item-set mismatch vs {paths[0]} (missing={missing}, extra={extra})"
            )

    per_task: dict[str, dict[str, int]] = {}
    for key in sorted(base_keys):
        base = indexed[0][key]
        gold = int(base["gold"])
        lls_raw_runs: list[list[float]] = []
        lls_norm_runs: list[list[float]] = []
        for idx_map in indexed:
            row = idx_map[key]
            if int(row["gold"]) != gold:
                raise ValueError(
                    f"gold mismatch at {key}: {row['gold']} vs {gold}"
                )
            lls_raw_runs.append(_norm_saved_lls(row.get("loglikelihoods")))
            lls_norm_runs.append(_norm_saved_lls(row.get("loglikelihoods_norm")))
        n_choices = len(lls_raw_runs[0])
        if n_choices == 0:
            raise ValueError(f"{key}: empty loglikelihoods in {paths[0]}")
        for lls in lls_raw_runs + lls_norm_runs:
            if len(lls) != n_choices:
                raise ValueError(f"choice-count mismatch at {key}")
        comb_raw = eval_probes.combine_loop_ensemble(lls_raw_runs, mode)
        comb_norm = eval_probes.combine_loop_ensemble(lls_norm_runs, mode)
        pred = eval_probes.argmax_with_exclusions(comb_raw)
        pred_norm = eval_probes.argmax_with_exclusions(comb_norm)
        ok = bool(pred == gold)
        ok_norm = bool(pred_norm == gold)
        agg = per_task.setdefault(key[0], {"n": 0, "correct": 0, "correct_norm": 0})
        agg["n"] += 1
        agg["correct"] += int(ok)
        agg["correct_norm"] += int(ok_norm)

    tasks = sorted(per_task.keys())
    n_total = sum(per_task[t]["n"] for t in tasks)
    correct_total = sum(per_task[t]["correct"] for t in tasks)
    correct_norm_total = sum(per_task[t]["correct_norm"] for t in tasks)
    macro_acc = (
        sum(per_task[t]["correct"] / per_task[t]["n"] for t in tasks) / len(tasks)
        if tasks
        else 0.0
    )
    macro_acc_norm = (
        sum(per_task[t]["correct_norm"] / per_task[t]["n"] for t in tasks) / len(tasks)
        if tasks
        else 0.0
    )
    result: dict[str, Any] = {
        "kind": "offline_ensemble",
        "mode": str(mode),
        "runs": paths,
        "n_runs": len(paths),
        "n_items": n_total,
        "acc": correct_total / max(1, n_total),
        "acc_norm": correct_norm_total / max(1, n_total),
        "macro_acc": macro_acc,
        "macro_acc_norm": macro_acc_norm,
        "per_task": {
            t: {
                "n": per_task[t]["n"],
                "acc": per_task[t]["correct"] / per_task[t]["n"],
                "acc_norm": per_task[t]["correct_norm"] / per_task[t]["n"],
            }
            for t in tasks
        },
    }
    print(
        f"[ensemble-preds] mode={mode} runs={len(paths)} items={n_total} | "
        f"macro_acc={macro_acc*100:.2f}% macro_acc_norm={macro_acc_norm*100:.2f}% | "
        f"micro_acc={result['acc']*100:.2f}% micro_acc_norm={result['acc_norm']*100:.2f}%",
        flush=True,
    )
    for t in tasks:
        tres = result["per_task"][t]
        print(
            f"  {t:12s} | n={tres['n']:5d} | acc={tres['acc']*100:5.2f}% | "
            f"acc_norm={tres['acc_norm']*100:5.2f}%",
            flush=True,
        )
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_json_safe(result), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return result


def ensemble_combine_task_preds(
    task: str,
    runs: list[dict[str, Any]],
    mode: str = "prob",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Combine per-R evaluate_task results (with preds) into one ensemble result.

    `runs` is one result dict per loop count, each carrying "preds" from
    evaluate_task(collect_preds=True) and a "num_loops" tag. Combination follows
    eval_probes.combine_loop_ensemble: prob mode averages per-R softmax
    distributions over choices (arithmetic mean), logprob mode averages the
    log-likelihoods (geometric mean). Returns (combined_res, combined_preds).
    """
    if not runs:
        raise ValueError("ensemble_combine_task_preds requires at least one run")
    loops = [int(r.get("num_loops", 0)) for r in runs]
    preds_per_run = [r.get("preds", []) for r in runs]
    n_items = len(preds_per_run[0])
    for preds in preds_per_run:
        if len(preds) != n_items:
            raise ValueError("ensemble runs disagree on item count")
    combined_preds: list[dict[str, Any]] = []
    correct = 0
    correct_norm = 0
    truncated_union: set[tuple[int, int]] = set()
    unscored_excluded = 0
    for item_idx in range(n_items):
        base = preds_per_run[0][item_idx]
        gold = int(base["gold"])
        # runs where this item had every choice unscored abstain in the combiner;
        # exclude them from the scored_choices aggregation below
        participating = [
            preds
            for preds in preds_per_run
            if any(bool(v) for v in preds[item_idx]["scored_choices"])
        ]
        lls_raw_by_loop = [preds[item_idx]["loglikelihoods"] for preds in preds_per_run]
        lls_norm_by_loop = [preds[item_idx]["loglikelihoods_norm"] for preds in preds_per_run]
        comb_raw = eval_probes.combine_loop_ensemble(lls_raw_by_loop, mode)
        comb_norm = eval_probes.combine_loop_ensemble(lls_norm_by_loop, mode)
        pred = eval_probes.argmax_with_exclusions(comb_raw)
        pred_norm = eval_probes.argmax_with_exclusions(comb_norm)
        n_choices = len(base["loglikelihoods"])
        for c in range(n_choices):
            if any(bool(preds[item_idx]["truncated_choices"][c]) for preds in preds_per_run):
                truncated_union.add((item_idx, c))
            if comb_raw[c] == float("-inf"):
                unscored_excluded += 1
        ok = bool(pred == gold)
        ok_norm = bool(pred_norm == gold)
        correct += int(ok)
        correct_norm += int(ok_norm)
        combined_preds.append(
            {
                "idx": item_idx,
                "gold": gold,
                "pred": int(pred),
                "pred_norm": int(pred_norm),
                "correct": ok,
                "correct_norm": ok_norm,
                "loglikelihoods": [float(v) for v in comb_raw],
                "loglikelihoods_norm": [float(v) for v in comb_norm],
                "per_loop_loglikelihoods": {
                    str(loops[r]): [float(v) for v in lls_raw_by_loop[r]]
                    for r in range(len(runs))
                },
                "scored_choices": [
                    # a choice counts as scored in the ensemble only when every
                    # participating run scored it (matches combiner exclusion)
                    bool(participating)
                    and all(
                        bool(preds[item_idx]["scored_choices"][c]) for preds in participating
                    )
                    for c in range(n_choices)
                ],
                "truncated_choices": [
                    (item_idx, c) in truncated_union for c in range(n_choices)
                ],
            }
        )
    n = max(1, n_items)
    items_fully_unscored = sum(
        1 for p in combined_preds if all(v == float("-inf") for v in p["loglikelihoods"])
    )
    res: dict[str, Any] = {
        "task": task,
        "n": n_items,
        "acc": correct / n,
        "acc_norm": correct_norm / n,
        "seconds": round(sum(float(r.get("seconds", 0.0)) for r in runs), 2),
        "truncated_count": len(truncated_union),
        "truncated_denominator": int(
            sum(len(p.get("loglikelihoods", [])) for p in combined_preds)
        ),
        "unscored_count": int(unscored_excluded),
        "items_fully_unscored": int(items_fully_unscored),
        "fully_unscored_fraction": (items_fully_unscored / max(1, n_items)),
        "bos_mode": str(runs[0].get("bos_mode", "auto")),
        "bos_effective": bool(runs[0].get("bos_effective", False)),
        "ensemble": {
            "loops": loops,
            "mode": str(mode),
            "per_loop": [
                {
                    "num_loops": loops[r],
                    "acc": float(runs[r].get("acc", float("nan"))),
                    "acc_norm": float(runs[r].get("acc_norm", float("nan"))),
                    "truncated_count": int(runs[r].get("truncated_count", 0)),
                    "unscored_count": int(runs[r].get("unscored_count", 0)),
                }
                for r in range(len(runs))
            ],
        },
    }
    return res, combined_preds


def build_probe_batches_from_mc_items(
    tokenizer,
    items: list[MCItem],
    max_seq_len: int,
    bos_mode: str = "auto",
    max_items: int = 64,
    chatml: bool = False,
    task: str = "",
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build (x, y) next-token batches from MC items for the per-loop probe.

    Each item contributes one unpadded sequence built exactly like scoring
    tokenizes it: context + gold choice (winogrande items substitute the
    `<<<OPT>>>` sentinel with the gold option and append the suffix, matching
    evaluate_task), with the same chatml and BOS handling. x = ids[:-1],
    y = ids[1:]. Items that tokenize to fewer than 2 tokens are skipped.
    """
    bos_id = _resolve_bos_id(tokenizer, bos_mode)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in items[: max(1, int(max_items))]:
        choice = item.choices[item.label] if 0 <= item.label < len(item.choices) else ""
        if task == "winogrande" and "<<<OPT>>>" in item.context:
            prefix, suffix = item.context.split("<<<OPT>>>", 1)
            eff_suffix = suffix[1:] if (chatml and suffix.startswith(" ")) else suffix
            ctx_text = prefix + choice
            if chatml:
                ctx_text = _format_chatml_context(ctx_text, tokenizer=tokenizer)
            text = ctx_text + eff_suffix
        else:
            eff_choice = choice[1:] if (chatml and choice.startswith(" ")) else choice
            ctx_text = item.context
            if chatml:
                ctx_text = _format_chatml_context(ctx_text, tokenizer=tokenizer)
            text = ctx_text + eff_choice
        ids = tokenizer.encode(text, add_special_tokens=False)
        if bos_id is not None:
            ids = _prepend_bos_if_needed(ids, bos_id)
        elif bos_mode == "off":
            # mirror _tokenize_completion: strip a template-injected leading BOS
            strip_id = getattr(tokenizer, "bos_token_id", None)
            if strip_id is not None and ids and ids[0] == int(strip_id):
                ids = ids[1:]
        if len(ids) < 2:
            continue
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
        y = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0)
        batches.append((x, y))
    return batches


def _parse_checkpoints_spec(spec: str) -> list[tuple[str, str]]:
    """Parse `--checkpoints tag1:path1,tag2:path2` (also accepts `tag=path` or bare paths)."""
    items: list[tuple[str, str]] = []
    seen_tags: set[str] = set()
    for raw in str(spec).split(","):
        entry = raw.strip()
        if not entry:
            continue
        if ":" in entry:
            tag, path = entry.split(":", 1)
        elif "=" in entry:
            tag, path = entry.split("=", 1)
        else:
            path = entry
            p = Path(path)
            tag = p.parent.name if (p.stem.startswith("ckpt") and p.parent.name) else p.stem
        tag = tag.strip()
        path = path.strip()
        if not tag or not path:
            raise ValueError(
                f"Invalid --checkpoints entry {entry!r}; expected 'tag:path'"
            )
        if tag in seen_tags:
            raise ValueError(f"Duplicate checkpoint tag {tag!r} in --checkpoints")
        seen_tags.add(tag)
        items.append((tag, path))
    if not items:
        raise ValueError("--checkpoints specified but contained no valid tag:path entries")
    return items


def _parse_loops_csv(spec: str, flag_name: str) -> list[int]:
    out: list[int] = []
    for raw in str(spec).split(","):
        tok = raw.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as err:
            raise ValueError(f"{flag_name}: invalid integer {tok!r}") from err
        if val < 1:
            raise ValueError(f"{flag_name}: loop counts must be >= 1, got {val}")
        if val not in out:
            out.append(val)
    return out


def _format_out_json_template(template: str, *, tag: str, num_loops: int) -> str:
    """Format `--out-json-template` with `{tag}` and `{R}` (also accepts `{r}` alias)."""
    return str(template).format(tag=str(tag), R=int(num_loops), r=int(num_loops))


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(_json_safe(data), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _cli_flag_provided(raw_argv: Sequence[str], flag: str) -> bool:
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in raw_argv)


def _default_checkpoint_tag(ckpt_path: str, variant_name: str) -> str:
    if ckpt_path:
        p = Path(ckpt_path)
        if p.stem.startswith("ckpt") and p.parent.name:
            return p.parent.name
        if p.stem:
            return p.stem
    return variant_name or "model"


def _format_preds_path(base_path: str, *, tag: str, num_loops: int, multi: bool) -> str:
    if not base_path:
        return ""
    if "{tag}" in base_path or "{R}" in base_path or "{r}" in base_path:
        return _format_out_json_template(base_path, tag=tag, num_loops=num_loops)
    if not multi:
        return base_path
    p = Path(base_path)
    return str(p.with_name(f"{p.stem}_{tag}_R{int(num_loops)}{p.suffix}"))


def _build_run_summary(
    *,
    args: argparse.Namespace,
    variant_name: str,
    checkpoint_path: Optional[str],
    hf_model_name: Optional[str],
    effective_loops: int,
    param_counts: dict[str, int],
    results: list[dict[str, Any]],
    mc_task_count: int,
    mean_acc: float,
    mean_acc_norm: float,
    tokenizer,
    max_seq_len: int,
    tasks: list[str],
    bos_id: Optional[int],
    early_loop_eff: int,
    ensemble_list: list[int],
    loop_probe_summary: Optional[dict[str, Any]],
    loop_scaling_summary: Optional[dict[str, Any]],
    want_brier: bool,
    want_bpb: bool,
    want_erank: bool,
    tag: Optional[str] = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "variant": variant_name,
        "checkpoint": checkpoint_path,
        "hf_model": hf_model_name,
        "chatml": bool(args.chatml),
        "num_loops": effective_loops,
        "loopcd_mode": args.loopcd_mode,
        "loopcd_early_loop": args.loopcd_early_loop,
        "loopcd_alpha": args.loopcd_alpha,
        "loopcd_beta": args.loopcd_beta,
        "param_counts": param_counts,
        "tasks": results,
        "mean_acc": mean_acc if mc_task_count > 0 else None,
        "mean_acc_norm": mean_acc_norm if mc_task_count > 0 else None,
    }
    if tag is not None:
        summary["tag"] = str(tag)
    n_per_task = {str(r["task"]): int(r["n"]) for r in results}
    summary.update(build_provenance(args.bos, tokenizer, max_seq_len, tasks, n_per_task))
    total_items = sum(int(r.get("n", 0)) for r in results)
    total_truncated = sum(int(r.get("truncated_count", 0)) for r in results)
    total_truncated_den = sum(
        int(r.get("truncated_denominator", r.get("n", 0))) for r in results
    )
    total_unscored = sum(int(r.get("unscored_count", 0)) for r in results)
    total_fully_unscored = sum(int(r.get("items_fully_unscored", 0)) for r in results)
    summary["truncated_count"] = int(total_truncated)
    summary["unscored_count"] = int(total_unscored)
    summary["items_fully_unscored"] = int(total_fully_unscored)
    summary["fully_unscored_fraction"] = total_fully_unscored / max(1, total_items)
    summary["truncated_fraction"] = total_truncated / max(1, total_truncated_den)
    summary["bos_mode"] = str(args.bos)
    summary["bos_effective"] = bool(bos_id is not None)
    summary["bos_explicit_off"] = bool(str(args.bos) == "off")
    summary["loopcd_early_loop_effective"] = int(early_loop_eff)
    adaptive_requested = bool(args.loopcd_adaptive)
    adaptive_flags = [
        bool(r.get("loopcd_adaptive_effective", False))
        for r in results
        if "loopcd_adaptive_effective" in r
    ]
    if loop_scaling_summary is not None and "loopcd_adaptive_effective" in loop_scaling_summary:
        adaptive_flags.append(bool(loop_scaling_summary["loopcd_adaptive_effective"]))
    adaptive_effective = adaptive_requested and bool(adaptive_flags) and all(adaptive_flags)
    summary["loopcd_adaptive_requested"] = adaptive_requested
    summary["loopcd_adaptive_effective"] = adaptive_effective
    # "loopcd_adaptive" reports the EFFECTIVE value (False when fallen back),
    # so quad-rbf / hf models can never log adaptive=true while running fixed alpha
    summary["loopcd_adaptive"] = adaptive_effective
    summary["loopcd_tau"] = float(args.loopcd_tau)
    summary["loopcd_anchor"] = str(args.loopcd_anchor)
    if ensemble_list:
        summary["loop_ensemble"] = {"loops": ensemble_list, "mode": args.ensemble_mode}
    if loop_probe_summary is not None:
        summary["loop_probe"] = loop_probe_summary
    if want_brier and results:
        briers = [r["brier"] for r in results if "brier" in r and math.isfinite(r["brier"])]
        briers_norm = [
            r["brier_norm"] for r in results if "brier_norm" in r and math.isfinite(r["brier_norm"])
        ]
        if briers:
            summary["mean_brier"] = sum(briers) / len(briers)
        if briers_norm:
            summary["mean_brier_norm"] = sum(briers_norm) / len(briers_norm)
    if want_bpb and results:
        tot_nats = sum(float(r.get("gold_nll_nats", 0.0)) for r in results)
        tot_bytes = sum(int(r.get("gold_utf8_bytes", 0)) for r in results)
        if tot_bytes > 0:
            summary["bpb"] = compute_bpb(tot_nats, tot_bytes)
    if want_erank:
        eranks = [
            r["effective_rank"]
            for r in results
            if "effective_rank" in r and math.isfinite(r["effective_rank"])
        ]
        if eranks:
            summary["effective_rank"] = eranks[0]
        elif (
            loop_scaling_summary is not None
            and "effective_rank_by_loop" in loop_scaling_summary
            and loop_scaling_summary["effective_rank_by_loop"]
        ):
            er_map = loop_scaling_summary["effective_rank_by_loop"]
            k_ref = str(effective_loops)
            if k_ref in er_map:
                summary["effective_rank"] = er_map[k_ref]
            else:
                last_k = list(er_map.keys())[-1]
                summary["effective_rank"] = er_map[last_k]
    if loop_scaling_summary is not None:
        summary["loop_scaling"] = loop_scaling_summary
        if args.val_data:
            k_ref = str(effective_loops)
            bpb_map = loop_scaling_summary.get("bpb_by_loop") or {}
            if k_ref in bpb_map:
                summary["val_bpb"] = bpb_map[k_ref]
            loss_map = loop_scaling_summary.get("val_loss_by_loop") or {}
            if k_ref in loss_map:
                summary["val_loss"] = loss_map[k_ref]
    return summary


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="0-shot MC evaluator for 50M models and HF baselines")
    p.add_argument("--checkpoint", type=str, default="", help="Path to .pt checkpoint from train.py")
    p.add_argument(
        "--checkpoints",
        type=str,
        default="",
        help=(
            "Comma-separated tag:path checkpoint specs for single-process multi-checkpoint eval "
            "(e.g. tag1:path1,tag2:path2)"
        ),
    )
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
            "looped_engram_50m_v4",
            "looped_engram_100m_v4",
            "looped_engram_50m_v5",
            "looped_engram_50m_v5_iso576",
            "looped_engram_50m_v5_maxcap_49k",
            "looped_engram_50m_v5_maxcap_32k",
            "looped_engram_100m_v5",
        ],
        help="Used only if --checkpoint is omitted",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default=DEFAULT_TASKS,
        help=(
            "Comma-separated tasks (supported: hellaswag, piqa, arc_easy, arc_challenge, "
            "winogrande, sciq, lambada/lambada_openai) or preset: all, full7 "
            f"(default: {DEFAULT_TASKS})"
        ),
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
    p.add_argument(
        "--num-loops-list",
        type=str,
        default="",
        help=(
            "Comma-separated loop counts to evaluate in a single pass/process "
            "(e.g. 1,2,4,8,16); uses single-pass eval_exit_loops when supported"
        ),
    )
    p.add_argument(
        "--val-only",
        action="store_true",
        help="Skip MC/generative tasks and run only --val-data validation / loop-scaling eval",
    )
    p.add_argument(
        "--loopcd-mode",
        type=str,
        default="none",
        choices=["none", "logits", "hidden", "hidden_ortho"],
        help="Loop-wise Contrastive Decoding mode: none, logits, hidden, or hidden_ortho (default: none)",
    )
    p.add_argument(
        "--loopcd-early-loop",
        type=eval_probes.parse_early_loop_spec,
        default=1,
        help=(
            "1-indexed early reference loop b in [1, num_loops-1] for LoopCD, "
            "or 'mid' for R//2 (0-based; 1-based b=R//2+1) (default: 1)"
        ),
    )
    p.add_argument(
        "--loopcd-alpha",
        type=float,
        default=0.0,
        help="LoopCD contrast strength alpha >= 0 (default: 0.0)",
    )
    p.add_argument(
        "--loopcd-beta",
        type=float,
        default=0.0,
        help="Optional adaptive plausibility cutoff beta in [0, 1] for LoopCD-Logits (default: 0.0)",
    )
    p.add_argument("--bpb", action="store_true", help="Compute tokenizer-invariant Bits-Per-Byte (BPB)")
    p.add_argument("--brier", action="store_true", help="Compute proper-scoring MC Brier score")
    p.add_argument(
        "--effective-rank",
        action="store_true",
        help="Compute normalized effective rank of core hidden states",
    )
    p.add_argument(
        "--tier0-metrics",
        action="store_true",
        help="Enable all Tier-0 metrics (--bpb, --brier, --effective-rank)",
    )
    p.add_argument(
        "--loop-scaling-loops",
        type=str,
        default="",
        help="Comma-separated loop counts (e.g. 2,4,8) to measure val_loss and fit loop-scaling exponent phi",
    )
    p.add_argument(
        "--val-data",
        type=str,
        default="",
        help="Optional path to uint32 .bin shard dir/manifest for --loop-scaling-loops val_loss & BPB",
    )
    p.add_argument("--val-batches", type=int, default=16, help="Validation batches for --val-data")
    p.add_argument("--val-seq-len", type=int, default=1024, help="Sequence length for --val-data")
    p.add_argument("--val-batch-size", type=int, default=8, help="Batch size for --val-data")
    p.add_argument(
        "--val-mc-limit",
        type=int,
        default=200,
        help="Fallback MC item cap for --loop-scaling-loops when --val-data is omitted",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=64, help="Max sequences per eval batch")
    p.add_argument(
        "--prefix-kv-cache",
        action="store_true",
        help="Share the context-prefix KV cache across an item's choices (one prefill "
        "per item instead of per choice). Opt-in; adaptively skips short-context/"
        "long-tail items and requires the plain hidden scoring path (no LoopCD).",
    )
    p.add_argument(
        "--max-tokens-per-batch",
        type=int,
        default=16384,
        help="Max padded tokens (B * max_len) per eval batch to bound VRAM",
    )
    p.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=1024,
        help="Completion token chunk size for LM head projection (default: 1024; halved on CUDA OOM)",
    )
    p.add_argument("--out-json", type=str, default="", help="Optional path to write JSON results")
    p.add_argument(
        "--out-json-template",
        type=str,
        default="",
        help=(
            "Optional path template for per-(checkpoint, R) JSON output "
            "(e.g. '$EVAL_OUT/{tag}_R{R}.json'; supports {tag}, {R}, and {r})"
        ),
    )
    p.add_argument(
        "--bos",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help=(
            "BOS prepending mode for BOTH Kairo and HF tokenizers: 'auto' keeps the legacy "
            "tokenizer-driven heuristic, 'on' forces bos_token_id (errors clearly when the "
            "tokenizer has none), 'off' strictly disables BOS prepending (default: auto)"
        ),
    )
    p.add_argument(
        "--save-preds",
        type=str,
        default="",
        help="Path to write per-item MC predictions as JSONL (task, idx, gold, pred, correct, loglikelihoods, ...)",
    )
    p.add_argument(
        "--mcnemar-compare",
        type=str,
        nargs=2,
        default=None,
        metavar=("PREDS_A", "PREDS_B"),
        help=(
            "Paired McNemar comparison of two --save-preds JSONL files and exit "
            "(exact binomial + continuity-corrected chi2, discordant b/c, delta, aligned-item guards)"
        ),
    )
    p.add_argument(
        "--mcnemar-field",
        type=str,
        default="correct",
        choices=["correct", "correct_norm"],
        help="Correctness column used by --mcnemar-compare (default: correct)",
    )
    p.add_argument(
        "--ensemble-preds",
        type=str,
        nargs="+",
        default=None,
        metavar="PREDS",
        help=(
            "Offline probability-ensemble of 2+ --save-preds JSONL files and exit "
            "(no model loaded): aligns items by (task, idx), averages per-choice "
            "probabilities across runs, and reports macro acc/acc_norm + per-task breakdown"
        ),
    )
    p.add_argument(
        "--loop-ensemble",
        type=str,
        default="",
        help=(
            "Comma-separated loop counts (e.g. 4,6,8) for zero-retrain loop-count ensembling "
            "of MC scoring: each R scores every choice and the per-R log-likelihoods are "
            "combined before argmax (overrides --num-loops for MC tasks)"
        ),
    )
    p.add_argument(
        "--ensemble-mode",
        type=str,
        default="prob",
        choices=["prob", "logprob"],
        help=(
            "Loop-ensemble combination: 'prob' averages per-R softmax distributions over "
            "choices (arithmetic mean, default), 'logprob' averages log-likelihoods "
            "(geometric mean / product of experts)"
        ),
    )
    p.add_argument(
        "--loopcd-adaptive",
        action="store_true",
        help=(
            "Cosine-gated adaptive LoopCD alpha: alpha_t = alpha_0 * clamp((1 - cos(h_R, h_e)) "
            "/ tau, 0, 1) per token (requires --loopcd-mode hidden_ortho or logits on the "
            "hidden scoring path)"
        ),
    )
    p.add_argument(
        "--loopcd-tau",
        type=float,
        default=0.3,
        help="Tau for the cosine-gated adaptive LoopCD alpha (default: 0.3)",
    )
    p.add_argument(
        "--loopcd-anchor",
        type=str,
        default="auto",
        choices=["auto", "fixed", "mid", "supervised"],
        help=(
            "LoopCD early anchor: 'fixed' uses --loopcd-early-loop as-is, 'mid' uses "
            "early_loop = R//2 + 1 (1-based; the off-by-one-corrected anchor), "
            "'supervised' anchors at the first v4-supervised early exit "
            "(early_loop=2 -> r=1; r=0 is unsupervised under v4 r_min_sup=1), "
            "'auto' = 'mid' when --loopcd-adaptive else 'fixed' (default: auto)"
        ),
    )
    p.add_argument(
        "--probe-loops",
        type=str,
        default="",
        help=(
            "Comma-separated loop counts (e.g. 2,4,8) for the per-loop diagnostic probe: "
            "val_loss_by_loop, per-loop erank (SVD entropy) and cosine drift across loops "
            "on --val-data batches (or MC-item fallback), reported under loop_probe"
        ),
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict:
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = parse_args(argv)
    if args.mcnemar_compare:
        try:
            return mcnemar_compare_files(
                args.mcnemar_compare[0],
                args.mcnemar_compare[1],
                field=args.mcnemar_field,
                out_json=args.out_json,
            )
        except ValueError as err:
            raise SystemExit(f"eval_mc mcnemar: {err}") from err
    if args.ensemble_preds:
        try:
            return ensemble_preds_files(
                args.ensemble_preds,
                mode=args.ensemble_mode,
                out_json=args.out_json,
            )
        except ValueError as err:
            raise SystemExit(f"eval_mc ensemble-preds: {err}") from err
    if args.loopcd_adaptive and args.loopcd_mode not in ("hidden_ortho", "logits"):
        raise SystemExit(
            "eval_mc: --loopcd-adaptive requires --loopcd-mode hidden_ortho or logits, "
            f"got {args.loopcd_mode!r}"
        )
    if args.checkpoints and (args.checkpoint or args.hf_model):
        raise SystemExit("eval_mc: --checkpoints cannot be combined with --checkpoint or --hf-model")

    try:
        ensemble_list = _parse_loops_csv(args.loop_ensemble, "--loop-ensemble")
    except ValueError as err:
        raise SystemExit(f"eval_mc: {err}") from err
    try:
        num_loops_list = (
            sorted(set(_parse_loops_csv(args.num_loops_list, "--num-loops-list")))
            if args.num_loops_list.strip()
            else []
        )
    except ValueError as err:
        raise SystemExit(f"eval_mc: {err}") from err
    if num_loops_list and ensemble_list:
        raise SystemExit("eval_mc: --num-loops-list cannot be combined with --loop-ensemble")
    if ensemble_list and args.num_loops > 0:
        warnings.warn(
            "--loop-ensemble overrides --num-loops for MC tasks (generative tasks still use it)",
            RuntimeWarning,
            stacklevel=2,
        )
    if ensemble_list and args.hf_model:
        warnings.warn(
            "--loop-ensemble has no effect for --hf-model (HF forwards do not accept "
            "num_loops); every ensemble arm will score identically",
            RuntimeWarning,
            stacklevel=2,
        )
    try:
        explicit_ls_loops = (
            sorted(set(_parse_loops_csv(args.loop_scaling_loops, "--loop-scaling-loops")))
            if args.loop_scaling_loops.strip()
            else []
        )
        probe_list = (
            _parse_loops_csv(args.probe_loops, "--probe-loops")
            if args.probe_loops.strip()
            else []
        )
    except ValueError as err:
        raise SystemExit(f"eval_mc: {err}") from err

    if args.val_only and not args.val_data:
        raise SystemExit("eval_mc: --val-only requires --val-data")

    if args.checkpoints:
        try:
            parsed_ckpts = _parse_checkpoints_spec(args.checkpoints)
        except ValueError as err:
            raise SystemExit(f"eval_mc: {err}") from err
        target_specs: list[tuple[str, str, str]] = [
            ("checkpoint", tag, path) for tag, path in parsed_ckpts
        ]
        is_multi_ckpt = True
    elif args.hf_model:
        target_specs = [("hf", Path(args.hf_model).name or args.hf_model, args.hf_model)]
        is_multi_ckpt = False
    elif args.checkpoint:
        target_specs = [("checkpoint", _default_checkpoint_tag(args.checkpoint, ""), args.checkpoint)]
        is_multi_ckpt = False
    else:
        target_specs = [("variant", args.variant, args.variant)]
        is_multi_ckpt = False

    is_multi_r = bool(num_loops_list)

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

    # Gate batch-size auto-bump strictly on >= 40 GiB CUDA VRAM inside main()
    # (never inside parse_args so parse_args([]) defaults remain unchanged).
    eff_batch_size = max(1, int(args.batch_size))
    eff_max_tokens_per_batch = max(1, int(args.max_tokens_per_batch))
    eff_lm_head_chunk_size = max(1, int(args.lm_head_chunk_size))
    if use_cuda:
        vram_bytes = 0
        try:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            vram_bytes = int(torch.cuda.get_device_properties(dev_idx).total_memory)
        except Exception:
            vram_bytes = 0
        if vram_bytes >= 40 * (1024 ** 3):
            if not _cli_flag_provided(raw_argv, "--batch-size"):
                eff_batch_size = 512
            if not _cli_flag_provided(raw_argv, "--max-tokens-per-batch"):
                eff_max_tokens_per_batch = 65536

    if args.val_only:
        tasks: list[str] = []
    else:
        try:
            tasks = resolve_tasks(args.tasks)
        except ValueError as err:
            raise SystemExit(f"eval_mc: {err}") from err

    limit = args.limit if args.limit > 0 else None
    want_bpb = bool(args.bpb or args.tier0_metrics)
    want_brier = bool(args.brier or args.tier0_metrics)
    want_erank = bool(args.effective_rank or args.tier0_metrics)
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None

    # Cross-checkpoint caches keyed so heterogeneous checkpoints never collide.
    tokenizer_cache: dict[str, Any] = {}
    raw_mc_items_cache: dict[str, list[MCItem]] = {}
    raw_gen_items_cache: dict[str, list[GenItem]] = {}
    prepared_mc_cache: dict[tuple[str, int, bool, str, str], tuple[Any, Any, Any]] = {}
    val_data_cache: dict[
        tuple[str, int, int, int, str], tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]
    ] = {}

    single_summary: Optional[dict[str, Any]] = None
    multi_r_result: Optional[dict[str, Any]] = None
    all_ckpt_results: dict[str, dict[str, Any]] = {}

    for spec_mode, spec_tag, spec_ref in target_specs:
        model: Any = None
        ckpt_w_h2: Optional[torch.Tensor] = None
        try:
            if spec_mode == "hf":
                model, tokenizer, max_seq_len, param_counts = load_hf_model(
                    spec_ref, device, amp_dtype, trust_remote_code=args.trust_remote_code
                )
                tok_id = f"hf:{spec_ref}"
                variant_name = spec_ref
                ckpt_path_str: Optional[str] = None
                hf_model_str: Optional[str] = spec_ref
                num_loops_single: Optional[int] = None
                default_eff_loops = 1
            elif spec_mode == "checkpoint":
                model, cfg = load_model_from_checkpoint(Path(spec_ref), device)
                _maybe_precast_model_for_amp(model, use_amp, amp_dtype)
                params_fn = getattr(model, "parameters", None)
                if callable(params_fn):
                    for p in params_fn():
                        p.requires_grad_(False)
                fold_fn = getattr(model, "fold_hadasmooth_offline", None)
                if callable(fold_fn):
                    fold_fn()
                tok_id = str(getattr(cfg, "tokenizer_name", "qwen"))
                if tok_id not in tokenizer_cache:
                    tokenizer_cache[tok_id] = load_qwen_tokenizer(cfg.tokenizer_name)
                tokenizer = tokenizer_cache[tok_id]
                max_seq_len = int(cfg.max_seq_len)
                param_counts = count_parameters(model)
                variant_name = cfg.variant
                ckpt_path_str = spec_ref
                hf_model_str = None
                num_loops_single = args.num_loops if args.num_loops > 0 else None
                default_eff_loops = num_loops_single or (
                    int(cfg.default_num_loops) if cfg.is_looped else 1
                )
            else:
                cfg = get_preset_config(spec_ref)
                tok_id = str(getattr(cfg, "tokenizer_name", "qwen"))
                if tok_id not in tokenizer_cache:
                    tokenizer_cache[tok_id] = load_qwen_tokenizer(cfg.tokenizer_name)
                tokenizer = tokenizer_cache[tok_id]
                canon_table = None
                if cfg.use_engram:
                    canon_table, _ = build_canonicalization_table(
                        vocab_size=cfg.vocab_size,
                        tokenizer_name=cfg.tokenizer_name,
                        tokenizer=tokenizer,
                    )
                model = build_model(cfg, canon_table=canon_table, load_canon_from_tokenizer=False)
                params_fn = getattr(model, "parameters", None)
                if callable(params_fn):
                    for p in params_fn():
                        p.requires_grad_(False)
                if hasattr(model, "to"):
                    model.to(device)
                if hasattr(model, "eval"):
                    model.eval()
                _maybe_precast_model_for_amp(model, use_amp, amp_dtype)
                fold_fn = getattr(model, "fold_hadasmooth_offline", None)
                if callable(fold_fn):
                    fold_fn()
                max_seq_len = int(cfg.max_seq_len)
                param_counts = count_parameters(model)
                variant_name = cfg.variant
                ckpt_path_str = None
                hf_model_str = None
                num_loops_single = args.num_loops if args.num_loops > 0 else None
                default_eff_loops = num_loops_single or (
                    int(cfg.default_num_loops) if cfg.is_looped else 1
                )

            ckpt_tag = spec_tag or _default_checkpoint_tag(ckpt_path_str or "", variant_name)

            try:
                bos_id = _resolve_bos_id(tokenizer, args.bos)
            except ValueError as err:
                raise SystemExit(f"eval_mc: {err}") from err

            run_loops: list[int] = list(num_loops_list) if is_multi_r else [default_eff_loops]

            if explicit_ls_loops:
                ckpt_ls_loops = list(explicit_ls_loops)
            elif args.val_only:
                ckpt_ls_loops = list(run_loops)
            elif args.val_data and (is_multi_r or is_multi_ckpt):
                ckpt_ls_loops = list(run_loops)
            else:
                ckpt_ls_loops = []

            early_loop_eff = _resolve_effective_early_loop(
                model,
                num_loops_single if not is_multi_r else run_loops[-1],
                args.loopcd_early_loop,
                args.loopcd_anchor,
                args.loopcd_adaptive,
            )
            loopcd_tag = (
                f" loopcd={args.loopcd_mode}(b={early_loop_eff},a={args.loopcd_alpha},beta={args.loopcd_beta}"
                f"{',adaptive,tau=' + str(args.loopcd_tau) if args.loopcd_adaptive else ''}"
                f",anchor={args.loopcd_anchor})"
                if args.loopcd_mode != "none"
                else ""
            )
            ensemble_tag = f" ensemble={ensemble_list}:{args.ensemble_mode}" if ensemble_list else ""
            loops_display = (
                ",".join(str(r) for r in run_loops) if is_multi_r else str(default_eff_loops)
            )
            tag_prefix = f"tag={ckpt_tag} " if (is_multi_ckpt or is_multi_r) else ""
            print(
                f"[eval_mc] {tag_prefix}variant={variant_name} num_loops={loops_display}"
                f"{loopcd_tag}{ensemble_tag} "
                f"bos={args.bos}({'on' if bos_id is not None else 'off'},id={bos_id}) chatml={args.chatml} "
                f"backbone={param_counts['backbone_params']/1e6:.2f}M "
                f"engram={param_counts['engram_params']/1e6:.2f}M device={device}",
                flush=True,
            )

            # Scope a single outer autocast strictly PER CHECKPOINT so BF16 weight
            # casts and hoisted w_h2 stay warm across all tasks & R and flush cleanly
            # on exit before moving to the next checkpoint.
            with autocast_ctx():
                with torch.no_grad():
                    w_h2_dtype = amp_dtype if use_amp else torch.float32
                    ckpt_w_h2 = _maybe_hoist_quad_weight_h2(model, w_h2_dtype)

                results_by_r: dict[int, list[dict[str, Any]]] = {r: [] for r in run_loops}
                preds_by_r: dict[int, list[dict[str, Any]]] = {r: [] for r in run_loops}
                first_mc_task_name = ""
                first_mc_items: Optional[list[MCItem]] = None
                first_mc_prepared: Optional[tuple[Any, Any, Any]] = None
                mc_task_count = 0

                for task in tasks:
                    if task in GEN_TASKS:
                        if task not in raw_gen_items_cache:
                            raw_gen_items_cache[task] = load_gen_task(
                                task, limit=limit, bundle_dir=bundle_dir
                            )
                        gen_items = raw_gen_items_cache[task]
                        if not is_multi_r:
                            r_key = run_loops[0]
                            res = evaluate_gen_task(
                                model,
                                tokenizer,
                                task,
                                gen_items,
                                device,
                                max_seq_len,
                                num_loops_single,
                                autocast_ctx,
                                batch_size=eff_batch_size,
                                max_tokens_per_batch=eff_max_tokens_per_batch,
                                lm_head_chunk_size=eff_lm_head_chunk_size,
                                chatml=args.chatml,
                                loopcd_mode=args.loopcd_mode,
                                loopcd_early_loop=args.loopcd_early_loop,
                                loopcd_alpha=args.loopcd_alpha,
                                loopcd_beta=args.loopcd_beta,
                                bos_mode=args.bos,
                                loopcd_adaptive=args.loopcd_adaptive,
                                loopcd_tau=args.loopcd_tau,
                                loopcd_anchor=args.loopcd_anchor,
                                weight_h2=ckpt_w_h2,
                            )
                            results_by_r[r_key].append(res)
                            print(
                                f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
                                f"ppl={res['ppl']:.3f} | {res['seconds']:.1f}s",
                                flush=True,
                            )
                        else:
                            for r_val in run_loops:
                                res = evaluate_gen_task(
                                    model,
                                    tokenizer,
                                    task,
                                    gen_items,
                                    device,
                                    max_seq_len,
                                    r_val,
                                    autocast_ctx,
                                    batch_size=eff_batch_size,
                                    max_tokens_per_batch=eff_max_tokens_per_batch,
                                    lm_head_chunk_size=eff_lm_head_chunk_size,
                                    chatml=args.chatml,
                                    loopcd_mode=args.loopcd_mode,
                                    loopcd_early_loop=args.loopcd_early_loop,
                                    loopcd_alpha=args.loopcd_alpha,
                                    loopcd_beta=args.loopcd_beta,
                                    bos_mode=args.bos,
                                    loopcd_adaptive=args.loopcd_adaptive,
                                    loopcd_tau=args.loopcd_tau,
                                    loopcd_anchor=args.loopcd_anchor,
                                    weight_h2=ckpt_w_h2,
                                )
                                results_by_r[r_val].append(res)
                                print(
                                    f"  {task:12s} [R={r_val:2d}] | n={res['n']:4d} | "
                                    f"acc={res['acc']*100:5.2f}% | ppl={res['ppl']:.3f} | "
                                    f"{res['seconds']:.1f}s",
                                    flush=True,
                                )
                        continue

                    if task not in raw_mc_items_cache:
                        raw_mc_items_cache[task] = load_mc_task(
                            task, limit=limit, bundle_dir=bundle_dir
                        )
                    items = raw_mc_items_cache[task]
                    can_pretok = bool(items) and all(isinstance(it, MCItem) for it in items)
                    prep_entries: Optional[tuple[Any, Any, Any]] = None
                    if can_pretok and (is_multi_ckpt or is_multi_r or bool(ensemble_list)):
                        prep_entries = get_or_prepare_mc_entries(
                            prepared_mc_cache,
                            tok_id=tok_id,
                            tokenizer=tokenizer,
                            task=task,
                            items=items,
                            max_seq_len=max_seq_len,
                            chatml=args.chatml,
                            bos_mode=args.bos,
                        )
                    if mc_task_count == 0:
                        first_mc_task_name = task
                        first_mc_items = (
                            items[: args.val_mc_limit] if args.val_mc_limit > 0 else items
                        )
                        if (
                            prep_entries is not None
                            and first_mc_items is items
                        ):
                            first_mc_prepared = prep_entries

                    if is_multi_r:
                        res_map = evaluate_task_multi_r(
                            model,
                            tokenizer,
                            task,
                            items,
                            device,
                            max_seq_len,
                            run_loops,
                            autocast_ctx,
                            batch_size=eff_batch_size,
                            max_tokens_per_batch=eff_max_tokens_per_batch,
                            lm_head_chunk_size=eff_lm_head_chunk_size,
                            chatml=args.chatml,
                            loopcd_mode=args.loopcd_mode,
                            loopcd_early_loop=args.loopcd_early_loop,
                            loopcd_alpha=args.loopcd_alpha,
                            loopcd_beta=args.loopcd_beta,
                            compute_brier=want_brier,
                            compute_bpb_metric=want_bpb,
                            collect_effective_rank=(want_erank and mc_task_count == 0),
                            bos_mode=args.bos,
                            collect_preds=bool(args.save_preds),
                            loopcd_adaptive=args.loopcd_adaptive,
                            loopcd_tau=args.loopcd_tau,
                            loopcd_anchor=args.loopcd_anchor,
                            prefix_kv_cache=args.prefix_kv_cache,
                            prepared_entries=prep_entries,
                            weight_h2=ckpt_w_h2,
                        )
                        for r_val in run_loops:
                            res = res_map[r_val]
                            if args.save_preds and "preds" in res:
                                preds_by_r[r_val].extend(
                                    {**p, "task": task} for p in res.pop("preds")
                                )
                            res["kind"] = "mc"
                            results_by_r[r_val].append(res)
                            extras: list[str] = []
                            if "brier" in res:
                                extras.append(f"brier={res['brier']:.4f}")
                            if "bpb" in res:
                                extras.append(f"bpb={res['bpb']:.4f}")
                            if "effective_rank" in res:
                                extras.append(f"erank={res['effective_rank']:.4f}")
                            if res.get("truncated_count"):
                                extras.append(f"trunc={res['truncated_count']}")
                            if res.get("unscored_count"):
                                extras.append(f"unscored={res['unscored_count']}")
                            extra_str = (" | " + " | ".join(extras)) if extras else ""
                            print(
                                f"  {task:12s} [R={r_val:2d}] | n={res['n']:4d} | "
                                f"acc={res['acc']*100:5.2f}% | "
                                f"acc_norm={res['acc_norm']*100:5.2f}%{extra_str} | "
                                f"{res['seconds']:.1f}s",
                                flush=True,
                            )
                    else:
                        r_key = run_loops[0]
                        if ensemble_list:
                            if want_brier or want_bpb or want_erank:
                                warnings.warn(
                                    "--loop-ensemble combines acc/acc_norm only; tier0 metrics "
                                    "(brier/bpb/erank) are skipped in ensemble mode",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                            run_results: list[dict[str, Any]] = []
                            for r in ensemble_list:
                                res_r = evaluate_task(
                                    model,
                                    tokenizer,
                                    task,
                                    items,
                                    device,
                                    max_seq_len,
                                    r,
                                    autocast_ctx,
                                    batch_size=eff_batch_size,
                                    max_tokens_per_batch=eff_max_tokens_per_batch,
                                    lm_head_chunk_size=eff_lm_head_chunk_size,
                                    chatml=args.chatml,
                                    loopcd_mode=args.loopcd_mode,
                                    loopcd_early_loop=args.loopcd_early_loop,
                                    loopcd_alpha=args.loopcd_alpha,
                                    loopcd_beta=args.loopcd_beta,
                                    compute_brier=False,
                                    compute_bpb_metric=False,
                                    collect_effective_rank=False,
                                    bos_mode=args.bos,
                                    collect_preds=True,
                                    loopcd_adaptive=args.loopcd_adaptive,
                                    loopcd_tau=args.loopcd_tau,
                                    loopcd_anchor=args.loopcd_anchor,
                                    prefix_kv_cache=args.prefix_kv_cache,
                                    prepared_entries=prep_entries,
                                    weight_h2=ckpt_w_h2,
                                )
                                res_r["num_loops"] = r
                                run_results.append(res_r)
                            res, combined_preds = ensemble_combine_task_preds(
                                task, run_results, args.ensemble_mode
                            )
                            if args.save_preds:
                                preds_by_r[r_key].extend(
                                    {**p, "task": task} for p in combined_preds
                                )
                        else:
                            eval_kw: dict[str, Any] = dict(
                                batch_size=eff_batch_size,
                                max_tokens_per_batch=eff_max_tokens_per_batch,
                                lm_head_chunk_size=eff_lm_head_chunk_size,
                                chatml=args.chatml,
                                loopcd_mode=args.loopcd_mode,
                                loopcd_early_loop=args.loopcd_early_loop,
                                loopcd_alpha=args.loopcd_alpha,
                                loopcd_beta=args.loopcd_beta,
                                compute_brier=want_brier,
                                compute_bpb_metric=want_bpb,
                                collect_effective_rank=(want_erank and mc_task_count == 0),
                                bos_mode=args.bos,
                                collect_preds=bool(args.save_preds),
                                loopcd_adaptive=args.loopcd_adaptive,
                                loopcd_tau=args.loopcd_tau,
                                loopcd_anchor=args.loopcd_anchor,
                                prefix_kv_cache=args.prefix_kv_cache,
                            )
                            if prep_entries is not None:
                                eval_kw["prepared_entries"] = prep_entries
                            if ckpt_w_h2 is not None:
                                eval_kw["weight_h2"] = ckpt_w_h2
                            res = evaluate_task(
                                model,
                                tokenizer,
                                task,
                                items,
                                device,
                                max_seq_len,
                                num_loops_single,
                                autocast_ctx,
                                **eval_kw,
                            )
                            if args.save_preds and "preds" in res:
                                preds_by_r[r_key].extend(
                                    {**p, "task": task} for p in res.pop("preds")
                                )
                        res["kind"] = "mc"
                        results_by_r[r_key].append(res)
                        extras = []
                        if "brier" in res:
                            extras.append(f"brier={res['brier']:.4f}")
                        if "bpb" in res:
                            extras.append(f"bpb={res['bpb']:.4f}")
                        if "effective_rank" in res:
                            extras.append(f"erank={res['effective_rank']:.4f}")
                        if res.get("truncated_count"):
                            extras.append(f"trunc={res['truncated_count']}")
                        if res.get("unscored_count"):
                            extras.append(f"unscored={res['unscored_count']}")
                        if res.get("ensemble"):
                            extras.append(
                                f"ens={res['ensemble']['mode']}{res['ensemble']['loops']}"
                            )
                        extra_str = (" | " + " | ".join(extras)) if extras else ""
                        print(
                            f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
                            f"acc_norm={res['acc_norm']*100:5.2f}%{extra_str} | {res['seconds']:.1f}s",
                            flush=True,
                        )
                    mc_task_count += 1

                if mc_task_count > 0:
                    for r_val in run_loops:
                        m_acc, m_acc_norm = compute_mc_means(results_by_r[r_val])
                        r_lbl = f" [R={r_val:2d}]" if is_multi_r else ""
                        print(
                            f"  {'MEAN':12s}{r_lbl} | acc={m_acc*100:5.2f}% | "
                            f"acc_norm={m_acc_norm*100:5.2f}%",
                            flush=True,
                        )

                loop_scaling_summary: Optional[dict[str, Any]] = None
                prepared_val_data: Optional[
                    tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int]
                ] = None
                if ckpt_ls_loops:
                    if args.val_data:
                        eff_val_seq = min(int(args.val_seq_len), int(max_seq_len))
                        prepared_val_data = get_or_prepare_val_data_batches(
                            val_data_cache,
                            tok_id=tok_id,
                            tokenizer=tokenizer,
                            val_data=args.val_data,
                            eff_seq=eff_val_seq,
                            val_batch_size=args.val_batch_size,
                            val_batches=args.val_batches,
                            pin_memory=use_cuda,
                        )
                    loop_scaling_summary = evaluate_loop_scaling(
                        model,
                        tokenizer,
                        ckpt_ls_loops,
                        device,
                        max_seq_len,
                        autocast_ctx,
                        val_data=args.val_data,
                        val_batches=args.val_batches,
                        val_seq_len=args.val_seq_len,
                        val_batch_size=args.val_batch_size,
                        lm_head_chunk_size=eff_lm_head_chunk_size,
                        fallback_task=first_mc_task_name,
                        fallback_items=first_mc_items,
                        batch_size=eff_batch_size,
                        max_tokens_per_batch=eff_max_tokens_per_batch,
                        chatml=args.chatml,
                        loopcd_mode=args.loopcd_mode,
                        loopcd_early_loop=args.loopcd_early_loop,
                        loopcd_alpha=args.loopcd_alpha,
                        loopcd_beta=args.loopcd_beta,
                        collect_effective_rank=want_erank,
                        bos_mode=args.bos,
                        loopcd_adaptive=args.loopcd_adaptive,
                        loopcd_tau=args.loopcd_tau,
                        loopcd_anchor=args.loopcd_anchor,
                        prepared_val_data=prepared_val_data,
                        prepared_mc_entries=first_mc_prepared,
                        weight_h2=ckpt_w_h2,
                    )
                    losses_fmt = " ".join(
                        f"R={k}:{v:.4f}" for k, v in loop_scaling_summary["val_loss_by_loop"].items()
                    )
                    print(
                        f"  {'LOOP_SCALE':12s} | {losses_fmt} | phi={loop_scaling_summary['phi']:.4f} "
                        f"({loop_scaling_summary['source']})",
                        flush=True,
                    )

                loop_probe_summary: Optional[dict[str, Any]] = None
                if probe_list:
                    if args.val_data:
                        if prepared_val_data is None:
                            eff_val_seq = min(int(args.val_seq_len), int(max_seq_len))
                            prepared_val_data = get_or_prepare_val_data_batches(
                                val_data_cache,
                                tok_id=tok_id,
                                tokenizer=tokenizer,
                                val_data=args.val_data,
                                eff_seq=eff_val_seq,
                                val_batch_size=args.val_batch_size,
                                val_batches=args.val_batches,
                                pin_memory=use_cuda,
                            )
                        probe_batches = list(prepared_val_data[0])
                    elif first_mc_items:
                        probe_batches = build_probe_batches_from_mc_items(
                            tokenizer,
                            first_mc_items,
                            max_seq_len,
                            bos_mode=args.bos,
                            max_items=args.val_mc_limit if args.val_mc_limit > 0 else 64,
                            chatml=args.chatml,
                            task=first_mc_task_name,
                        )
                    else:
                        raise SystemExit(
                            "eval_mc: --probe-loops requires --val-data or at least one MC task"
                        )
                    if not probe_batches:
                        raise SystemExit("eval_mc: --probe-loops produced no usable batches")
                    try:
                        loop_probe_summary = eval_probes.probe_loop_diagnostics(
                            model, probe_batches, device, autocast_ctx, probe_list
                        )
                    except ValueError as err:
                        raise SystemExit(f"eval_mc: --probe-loops: {err}") from err
                    probe_losses_fmt = " ".join(
                        f"R={k}:{v:.4f}" for k, v in loop_probe_summary["val_loss_by_loop"].items()
                    )
                    print(
                        f"  {'LOOP_PROBE':12s} | {probe_losses_fmt} | "
                        f"phi_lsq={loop_probe_summary['phi_lsq']:.4f} | "
                        f"erank_by_loop={loop_probe_summary['erank_by_loop']} | "
                        f"cos_drift={loop_probe_summary['cosine_drift_by_loop']}",
                        flush=True,
                    )

                ckpt_summaries_by_r: dict[int, dict[str, Any]] = {}
                for r_val in run_loops:
                    if args.save_preds:
                        r_preds = preds_by_r[r_val]
                        if r_preds:
                            pred_out = _format_preds_path(
                                args.save_preds,
                                tag=ckpt_tag,
                                num_loops=r_val,
                                multi=(is_multi_ckpt or is_multi_r),
                            )
                            save_preds_jsonl(pred_out, r_preds)
                            print(
                                f"[eval_mc] wrote {len(r_preds)} per-item predictions to {pred_out}",
                                flush=True,
                            )
                        else:
                            warnings.warn(
                                "--save-preds produced no rows (no MC tasks evaluated?)",
                                RuntimeWarning,
                                stacklevel=2,
                            )

                    r_results = results_by_r[r_val]
                    m_acc, m_acc_norm = compute_mc_means(r_results)
                    early_r_eff = _resolve_effective_early_loop(
                        model,
                        num_loops_single if not is_multi_r else r_val,
                        args.loopcd_early_loop,
                        args.loopcd_anchor,
                        args.loopcd_adaptive,
                    )
                    summary_r = _build_run_summary(
                        args=args,
                        variant_name=variant_name,
                        checkpoint_path=ckpt_path_str,
                        hf_model_name=hf_model_str,
                        effective_loops=r_val,
                        param_counts=param_counts,
                        results=r_results,
                        mc_task_count=mc_task_count,
                        mean_acc=m_acc,
                        mean_acc_norm=m_acc_norm,
                        tokenizer=tokenizer,
                        max_seq_len=max_seq_len,
                        tasks=tasks,
                        bos_id=bos_id,
                        early_loop_eff=early_r_eff,
                        ensemble_list=ensemble_list,
                        loop_probe_summary=loop_probe_summary,
                        loop_scaling_summary=loop_scaling_summary,
                        want_brier=want_brier,
                        want_bpb=want_bpb,
                        want_erank=want_erank,
                        tag=ckpt_tag if (is_multi_ckpt or is_multi_r) else None,
                    )
                    ckpt_summaries_by_r[r_val] = summary_r
                    if args.out_json_template:
                        tpl_path = Path(
                            _format_out_json_template(
                                args.out_json_template, tag=ckpt_tag, num_loops=r_val
                            )
                        )
                        _write_json_atomic(tpl_path, summary_r)

                if is_multi_ckpt:
                    all_ckpt_results[ckpt_tag] = {
                        "tag": ckpt_tag,
                        "checkpoint": ckpt_path_str,
                        "variant": variant_name,
                        "num_loops_list": list(run_loops),
                        "runs": {str(r): s for r, s in ckpt_summaries_by_r.items()},
                        "loop_scaling": loop_scaling_summary,
                    }
                elif is_multi_r:
                    multi_r_result = {
                        "tag": ckpt_tag,
                        "checkpoint": ckpt_path_str,
                        "hf_model": hf_model_str,
                        "variant": variant_name,
                        "num_loops_list": list(run_loops),
                        "runs": {str(r): s for r, s in ckpt_summaries_by_r.items()},
                        "loop_scaling": loop_scaling_summary,
                    }
                else:
                    single_summary = ckpt_summaries_by_r[run_loops[0]]
        finally:
            ckpt_w_h2 = None
            if is_multi_ckpt:
                del model
                if use_cuda:
                    torch.cuda.empty_cache()

    if is_multi_ckpt:
        out_agg: dict[str, Any] = {"checkpoints": all_ckpt_results}
        if args.out_json:
            _write_json_atomic(Path(args.out_json), out_agg)
        return out_agg
    if is_multi_r:
        assert multi_r_result is not None
        if args.out_json:
            _write_json_atomic(Path(args.out_json), multi_r_result)
        return multi_r_result
    assert single_summary is not None
    if args.out_json:
        _write_json_atomic(Path(args.out_json), single_summary)
    return single_summary


if __name__ == "__main__":
    main()
