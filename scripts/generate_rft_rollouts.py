#!/usr/bin/env python3
"""Stage 3c on-policy Rejection-sampling RFT rollout generator.

Pipeline: Stage 3b checkpoint -> N sampled rollouts per verifiable prompt ->
two-stage filter (trajectory hygiene, then outcome verification against the
oracle answer) -> `stage3c_rft.jsonl` (+ optional Stage 3a replay slice) ->
low-LR SFT from the Stage 3b checkpoint.

Design notes:
  - Prompts come from JSONL files with ground-truth answers (`--prompts`), from a
    built `stage3b.jsonl` (`--from-stage3b DIR`; strict mining: only numeric-math
    sources {metamath, orca_math, openmath_cot} or rows with explicit answer/task
    fields, and only when the assistant turn shows an explicit `#### <num>` or
    numeric `\boxed{...}` answer — stage3a replay chat rows and opencode rows are
    never mined as math prompts), and/or from the offline
    `reasoning_tasks.py` verifiable generators (`--synthetic N`). Every prompt is
    decontaminated against the eval sets via
    `prepare_stage3_sft.build_contamination_filter` (same index the Stage 3 builder
    uses) unless `--no-decontam` is passed.
  - Generation reuses the exact eval-time prompt contract
    (`eval_reasoning.format_task_prompt`, never double-wrapping questions that
    already carry `#### `/`\boxed{` instructions) and ChatML formatting
    (`chat.format_chat_prompt_ids`), so rollouts are on-policy for both training
    and evaluation. Batched right-padded full-forward sampling
    (`generate_batch_rollouts`) keeps the GPU busy; causal attention makes
    right-padding exact. Decode is memory-safe: only active rows are forwarded
    under `torch.inference_mode()` with `return_logits=False,
    return_final_hidden=True`, and only the `(len(active), d_emb)` last-token
    hidden states (plus `final_quad_hidden` when present) are projected to logits
    via `model._project_logits_from_emb` — no full-sequence `(B, T, V)` logits
    tensor is ever allocated. Rollouts are decoded with
    `skip_special_tokens=False` (matching `eval_reasoning.py`) so leaked special
    tokens stay visible to the trajectory filter.
  - Trajectory filter reuses the Stage 3 hygiene suite
    (`prepare_stage3_sft.has_degenerate_repetition` / `is_slop_chat_text` /
    forbidden-token scan) plus `reasoning_tasks.detect_repetition_loop`, a length
    cap, and strict `<think>` tag balance (rejects unclosed, reversed, and nested
    tags).
  - Outcome filter reuses the eval oracle (`eval_reasoning.extract_answer` +
    `is_correct`, the same verifiers `reasoning_tasks.score_grpo_response` uses).
    Up to `--max-per-prompt` correct traces are kept per prompt, preferring the
    shortest clean correct trace so the 50M learns concise reasoning.
  - `--replay-3a-frac` (default 0.15) mixes a deterministic Stage 3a
    general-instruct replay slice into the output (same helper as the Stage 3b
    replay mixing in `prepare_stage3_sft.py`). Replay rows are re-validated with
    the full hygiene suite (`--replay-full-hygiene`, default on) and draws are
    topped up from the pool after filtering so the written ratio meets the target
    whenever enough valid rows exist (`replay_target_met` records shortfalls).
  - `--multi-turn` keeps multi-turn history: the last user turn becomes the
    prompt, prior turns are preserved verbatim in the generation conversation and
    the written record, and the final turn is still verified against the oracle.
    History turns are role/content-validated and decontamination-checked at mining
    time, a top-level `answer` field is authoritative (prompt-only rows are
    allowed), and generation MUST condition on the same history that is written
    (`generate_chat` is required; legacy single-turn generators fail loudly
    instead of emitting records whose context was never seen by the model).
    P1-8: when the formatted prompt exceeds the generator's prompt budget,
    history is truncated at the message level exactly like
    `chat.format_chat_prompt_ids` (oldest non-system turns dropped first), and
    the POST-truncation history is what gets written back; prior history
    assistant turns are marked `supervise_last_assistant_only: true` so
    train_sft.py never supervises unverified history turns.
  - `kept_rows == 0` is a hard failure (non-zero exit, diagnostic manifest, no
    0-byte output file) unless `--allow-empty` is passed explicitly.

Manifest (`stage3c_rft_manifest.json`) records: prompts_seen, total_rollouts,
pass_at_1 (correct_rollouts / total_rollouts), pass_at_n (prompts with >=1 correct
rollout / prompts_seen, n = --num-samples), traj_rejected, outcome_rejected,
kept_rows, correct_overflow, reject reasons, and token-length percentiles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

# Make repo-root modules and sibling scripts importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from eval_reasoning import (  # noqa: E402
    SUPPORTED_TASKS,
    extract_answer,
    format_task_prompt,
    is_correct,
    normalize_number,
    think_block_counts,
)
from reasoning_tasks import (  # noqa: E402
    THINK_MODES,
    ContaminationFilter,
    detect_repetition_loop,
    generate_verifiable_example,
    has_valid_closed_think,
    normalize_for_contamination,
)

import prepare_stage3_sft as p3  # noqa: E402


# ---------------------------------------------------------------------------
# Prompt records
# ---------------------------------------------------------------------------

@dataclass
class RFTPrompt:
    """One verifiable prompt with its ground-truth oracle answer."""

    question: str
    answer: str
    task: str = "gsm8k"
    options: dict[str, str] = field(default_factory=dict)
    source: str = "jsonl"
    # Multi-turn slice (--multi-turn): verbatim message turns BEFORE the final user
    # turn, preserved in both the generation prompt and the written SFT record.
    history: list[dict[str, str]] = field(default_factory=list)


# Sources whose stage3b rows are trusted to be numeric-math problems when mining
# prompts from a built stage3b.jsonl. General-chat sources (stage3a replay rows:
# tulu3, smoltalk, ...) and code sources (opencode) are NEVER mined as math
# prompts unless the row carries explicit answer/task fields.
_RFT_NUMERIC_MATH_SOURCES = frozenset({"metamath", "orca_math", "openmath_cot"})

_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")


def _extract_explicit_numeric_answer(text: str) -> Optional[str]:
    """Explicit `#### <num>` or numeric `\\boxed{...}` answer only.

    Never falls back to a bare last-number scan: general chat and code rows must
    never be turned into fake math prompts (P0).
    """
    if not text:
        return None
    for m in reversed(list(_HASH_ANSWER_RE.finditer(text))):
        val = normalize_number(m.group(1).strip())
        if val is not None:
            return val
    for raw in reversed(p3._extract_all_boxed(text)):
        val = normalize_number(raw.strip())
        if val is not None:
            return val
    return None


def normalize_prompt_record(
    rec: dict[str, Any], *, multi_turn: bool = False
) -> Optional[RFTPrompt]:
    """Normalize a JSONL row into an RFTPrompt.

    Supports two shapes:
      - flat: {"prompt"|"question"|"query", "answer"|"target"|"final_answer",
               "task"?, "options"?, "source"?} (explicitly annotated pairs).
      - messages (stage3a/3b SFT rows): the first user turn is the prompt. Mining
        is strict (P0): the source must be in _RFT_NUMERIC_MATH_SOURCES or the row
        must carry explicit answer/task fields, AND the assistant turn must show
        an explicit `#### <num>` or numeric `\\boxed{...}` answer. There is NO
        bare last-number fallback, so stage3a replay chat rows and opencode rows
        are skipped instead of becoming bogus gsm8k prompts.

    With `multi_turn=True`, messages rows mine the LAST user turn as the prompt
    and keep every prior turn as `history` (multi-turn RFT slice: history kept,
    final turn verified). The oracle answer still comes from explicit fields or
    the final assistant turn's explicit answer, under the same strict P0 rules.
    """
    if not isinstance(rec, dict):
        return None
    task = str(rec.get("task") or "gsm8k").strip() or "gsm8k"
    raw_options = rec.get("options")
    options = dict(raw_options) if isinstance(raw_options, dict) else {}

    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        question = ""
        assistant_text = ""
        history: list[dict[str, str]] = []
        if multi_turn:
            # Locate the last user turn; everything before it is preserved history.
            last_user_idx = -1
            for i, m in enumerate(msgs):
                if not isinstance(m, dict):
                    continue
                if str(m.get("role", "")).strip().lower() == "user":
                    last_user_idx = i
            if last_user_idx < 0:
                return None
            for m in msgs[:last_user_idx]:
                if not isinstance(m, dict):
                    return None
                role = str(m.get("role", "")).strip().lower()
                content = p3._clean_text(m.get("content"))
                if role not in ("system", "user", "assistant") or not content:
                    return None
                history.append({"role": role, "content": content})
            question = p3._clean_text(msgs[last_user_idx].get("content"))
            for m in msgs[last_user_idx + 1:]:
                if not isinstance(m, dict):
                    continue
                if str(m.get("role", "")).strip().lower() == "assistant":
                    assistant_text = p3._clean_text(m.get("content"))
        else:
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).strip().lower()
                content = p3._clean_text(m.get("content"))
                if role == "user" and not question:
                    question = content
                elif role == "assistant":
                    assistant_text = content
        if not question:
            return None
        source = str(rec.get("source") or "messages")
        explicit_answer = _first_present_str(rec, ("answer", "target", "final_answer"))
        explicit_task = bool(str(rec.get("task") or "").strip())
        allowed_source = (
            source in _RFT_NUMERIC_MATH_SOURCES or bool(explicit_answer) or explicit_task
        )
        if not allowed_source:
            return None
        if explicit_answer:
            # A top-level annotated answer is authoritative: the assistant turn does
            # not need to restate it, so prompt-only multi-turn rows (e.g.
            # [u1, a1, u2] + "answer": "7") are valid RFT prompts. The strict P0
            # source gating above still applies (explicit_answer itself satisfies
            # allowed_source, so only annotated rows take this path).
            answer = explicit_answer
        else:
            assistant_answer = _extract_explicit_numeric_answer(assistant_text)
            if assistant_answer is None:
                # No explicit #### / numeric boxed answer in the assistant turn.
                return None
            answer = assistant_answer
        return RFTPrompt(
            question=question,
            answer=answer,
            task=task,
            options=options,
            source=source,
            history=history,
        )

    question = _first_present_str(rec, ("prompt", "question", "query"))
    answer = _first_present_str(rec, ("answer", "target", "final_answer"))
    if not question or not answer:
        return None
    return RFTPrompt(
        question=question,
        answer=answer,
        task=task,
        options=options,
        source=str(rec.get("source") or "jsonl"),
    )


def _first_present_str(rec: dict[str, Any], keys: tuple[str, ...]) -> str:
    """First present, non-empty string value among `keys` (preserves numeric 0)."""
    for k in keys:
        v = rec.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""


def _prompt_key(question: str) -> str:
    return hashlib.sha256(normalize_for_contamination(question).encode("utf-8")).hexdigest()


def load_prompts(
    paths: Iterable[str],
    *,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_prompts: int = 0,
    seed: int = 42,
    synthetic: int = 0,
    multi_turn: bool = False,
    min_synthetic_frac: float = 0.0,
    verbose: bool = True,
) -> list[RFTPrompt]:
    """Load, decontaminate, dedup, and deterministically shuffle RFT prompts.

    `synthetic > 0` additionally draws that many offline verifiable examples from
    `reasoning_tasks.generate_verifiable_example` (contamination-checked).
    With `multi_turn=True`, messages rows keep their history (last user turn is
    the prompt) and every user turn in the history is decontamination-checked.

    When `max_prompts` truncation occurs, `min_synthetic_frac > 0` stratifies the
    cut so solvable synthetic arithmetic prompts are RESERVED instead of being
    drowned out when shuffled into 50k+ hard math prompts: at least
    `ceil(min_synthetic_frac * max_prompts)` synthetic-sourced prompts are kept
    (capped at the available synthetic count), and the remaining slots are filled
    from the non-synthetic pool. The default 0.0 preserves the legacy
    shuffle-then-truncate behavior.
    """
    seen: set[str] = set()
    prompts: list[RFTPrompt] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            if verbose:
                print(f"[rft][warn] prompt file not found: {path}", flush=True)
            continue
        n_in = 0
        for rec in p3.iter_jsonl_rows(path):
            n_in += 1
            rp = normalize_prompt_record(rec, multi_turn=multi_turn)
            if rp is None:
                continue
            key = _prompt_key(rp.question)
            if rp.history:
                key = _prompt_key(
                    json.dumps(rp.history, sort_keys=True) + "\n" + rp.question
                )
            if key in seen:
                continue
            contaminated = contamination_filter is not None and (
                contamination_filter.is_contaminated(rp.question)
                or any(
                    m.get("role") == "user"
                    and contamination_filter.is_contaminated(m.get("content", ""))
                    for m in rp.history
                )
            )
            if contaminated:
                continue
            seen.add(key)
            prompts.append(rp)
        if verbose:
            print(f"[rft] {path}: read {n_in} rows, {len(prompts)} usable prompts so far", flush=True)

    if synthetic > 0:
        rng = random.Random(seed ^ 0x5EED1234)
        added = 0
        for _ in range(synthetic):
            try:
                ex = generate_verifiable_example(rng, contamination_filter=contamination_filter)
            except RuntimeError:
                break
            key = _prompt_key(ex.question)
            if key in seen:
                continue
            seen.add(key)
            prompts.append(
                RFTPrompt(
                    question=ex.question,
                    answer=ex.target,
                    task=ex.eval_task,
                    options=dict(ex.options),
                    source=f"synthetic_{ex.family}",
                )
            )
            added += 1
        if verbose:
            print(f"[rft] synthetic: added {added} verifiable prompts", flush=True)

    rng = random.Random(seed)
    rng.shuffle(prompts)
    if max_prompts and len(prompts) > max_prompts:
        prompts = _stratified_truncate(prompts, max_prompts, min_synthetic_frac, rng)
    return prompts


def _stratified_truncate(
    prompts: list[RFTPrompt],
    max_prompts: int,
    min_synthetic_frac: float,
    rng: random.Random,
) -> list[RFTPrompt]:
    """Truncate a shuffled prompt list to `max_prompts`, reserving synthetic prompts.

    With `min_synthetic_frac <= 0` this is the legacy `prompts[:max_prompts]` cut.
    Otherwise the list is split into synthetic-sourced and other strata (each
    already in shuffled order) and at least `ceil(min_synthetic_frac * max_prompts)`
    synthetic prompts are kept before filling the remaining slots from the other
    stratum, so solvable synthetic arithmetic prompts are not drowned out by a
    large hard-math pool. The combined result is re-shuffled for determinism.
    """
    if min_synthetic_frac <= 0.0:
        return prompts[:max_prompts]
    synthetic = [p for p in prompts if p.source.startswith("synthetic_")]
    other = [p for p in prompts if not p.source.startswith("synthetic_")]
    n_synth = min(len(synthetic), int(math.ceil(min_synthetic_frac * max_prompts)))
    n_synth = max(0, min(n_synth, max_prompts))
    n_other = max_prompts - n_synth
    kept = synthetic[:n_synth] + other[:n_other]
    rng.shuffle(kept)
    return kept


def build_generation_prompt(rp: RFTPrompt, *, wrap: bool = True) -> str:
    """Exact prompt text shown to the model (eval contract when `wrap` is on).

    Never double-wraps a question that already carries an explicit answer-format
    instruction (`#### ` or `\boxed{`).
    """
    q = rp.question
    if (
        wrap
        and rp.task in SUPPORTED_TASKS
        and "#### " not in q
        and "\\boxed{" not in q
    ):
        try:
            return format_task_prompt(rp.task, q)
        except ValueError:
            pass
    return q


def build_generation_messages(rp: RFTPrompt, *, wrap: bool = True) -> list[dict[str, str]]:
    """Full ChatML conversation for generation: preserved history + final user turn.

    Single-turn prompts (empty history) produce exactly the legacy
    `[{"role": "user", "content": <wrapped question>}]` conversation.
    """
    msgs = [dict(m) for m in rp.history]
    msgs.append({"role": "user", "content": build_generation_prompt(rp, wrap=wrap)})
    return msgs


def truncate_conversation_to_prompt_budget(
    tokenizer,
    messages: list[dict[str, str]],
    max_prompt_len: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Mirror `chat.format_chat_prompt_ids(max_prompt_len=...)` at the MESSAGE level (P1-8).

    chat.py drops the oldest non-system turns while the formatted prompt exceeds
    `max_prompt_len`, then head+tail-splices the last turn body when even one turn
    is too long. The old code wrote the PRE-truncation history into the SFT
    record, so the record could contain turns the model never conditioned on.
    This helper returns the post-truncation message list that is BOTH formatted
    for generation and written back, so the record matches the conditioned
    context exactly. Keep in sync with chat.format_chat_prompt_ids.

    Returns (effective_messages, info) with info keys: dropped_history_turns,
    mid_truncated_last_turn, overflow_unrepresentable.
    """
    import chat as chat_mod
    from config import QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID

    max_prompt_len = int(max_prompt_len)
    im_start = chat_mod.resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    im_end = chat_mod.resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    conv: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user")).strip().lower().replace("\n", " ")
        content = str(m.get("content", ""))
        if role:
            conv.append({"role": role, "content": content})

    def _encode_turn(role: str, content: str) -> list[int]:
        header = [im_start] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body = tokenizer.encode(content, add_special_tokens=False)
        # Prevent special-token injection inside text from splitting turns.
        if im_start in body or im_end in body:
            body = [t for t in body if t != im_start and t != im_end]
        return header + body + [im_end] + nl_ids

    assistant_prefix = [im_start] + tokenizer.encode("assistant\n", add_special_tokens=False)

    has_sys = bool(conv and conv[0]["role"] == "system")
    sys_msgs = conv[:1] if has_sys else []
    rest = [dict(m) for m in (conv[1:] if has_sys else conv)]
    sys_ids = _encode_turn(conv[0]["role"], conv[0]["content"]) if has_sys else []
    encoded_rest = [_encode_turn(m["role"], m["content"]) for m in rest]

    info: dict[str, Any] = {
        "dropped_history_turns": 0,
        "mid_truncated_last_turn": False,
        "overflow_unrepresentable": False,
    }
    # Drop oldest non-system turns while over budget (mirrors chat.py exactly).
    while len(encoded_rest) > 1:
        total = len(sys_ids) + sum(len(t) for t in encoded_rest) + len(assistant_prefix)
        if total <= max_prompt_len:
            break
        encoded_rest.pop(0)
        rest.pop(0)
        info["dropped_history_turns"] += 1

    full_len = len(sys_ids) + sum(len(t) for t in encoded_rest) + len(assistant_prefix)
    if full_len <= max_prompt_len:
        return [dict(m) for m in sys_msgs] + rest, info

    # Even the single remaining turn exceeds the budget: mirror chat.py's
    # head+tail splice of the last turn body, written back as decoded text.
    if rest:
        last = rest[-1]
        header = [im_start] + tokenizer.encode(f"{last['role']}\n", add_special_tokens=False)
        body = tokenizer.encode(last["content"], add_special_tokens=False)
        if im_start in body or im_end in body:
            body = [t for t in body if t != im_start and t != im_end]
        closing = [im_end] + nl_ids + assistant_prefix
        overhead = len(sys_ids) + len(header) + len(closing)
        budget = max_prompt_len - overhead
        # Shrink until the re-encoded splice actually fits (decode/encode
        # round-trip can drift by a few tokens).
        for shrink in range(9):
            b = budget - shrink
            if b <= 0:
                break
            head_n = b // 2
            tail_n = b - head_n
            trunc_body = (body[:head_n] + body[-tail_n:]) if tail_n > 0 else body[:head_n]
            spliced = _decode_ids(tokenizer, trunc_body)
            cand_ids = _encode_turn(last["role"], spliced)
            if len(sys_ids) + len(cand_ids) + len(assistant_prefix) <= max_prompt_len:
                info["mid_truncated_last_turn"] = True
                return [dict(m) for m in sys_msgs] + [
                    {"role": last["role"], "content": spliced}
                ], info
        # Pathological: headers alone exceed the budget. Keep only the final turn
        # with a tail window of its body (flagged; ChatML structure is broken,
        # same as chat.py's full[-max_prompt_len:] last-resort fallback).
        info["overflow_unrepresentable"] = True
        keep = max(1, max_prompt_len - len(assistant_prefix) - 4)
        tail = body[-keep:]
        return [{"role": last["role"], "content": _decode_ids(tokenizer, tail)}], info
    return [dict(m) for m in sys_msgs] + rest, info


def _effective_conversations(
    generator,
    conversations: list[list[dict[str, str]]],
) -> tuple[list[list[dict[str, str]]], int, int, list[bool]]:
    """P1-8/P2-11: apply message-level prompt-budget truncation before generation.

    Returns (write_conversations, total_dropped_turns, mid_truncated_count,
    overflow_flags) where overflow_flags[i] is True when conversation i hit the
    pathological overflow path whose conditioned prompt cannot be represented
    as a verbatim message list (callers must NOT write those records back).
    Generators without a tokenizer/max_prompt_len (test stubs) pass through
    unchanged so legacy behavior is preserved for them.
    """
    tok = getattr(generator, "tokenizer", None)
    max_pl = getattr(generator, "max_prompt_len", None)
    if tok is None or not max_pl:
        return [[dict(m) for m in c] for c in conversations], 0, 0, [False] * len(conversations)
    out: list[list[dict[str, str]]] = []
    dropped_total = 0
    mid_count = 0
    overflow_flags: list[bool] = []
    for conv in conversations:
        eff, info = truncate_conversation_to_prompt_budget(tok, conv, int(max_pl))
        if not eff and conv:
            eff = [dict(conv[-1])]
        dropped_total += int(info.get("dropped_history_turns", 0))
        mid_count += int(bool(info.get("mid_truncated_last_turn")))
        overflow_flags.append(bool(info.get("overflow_unrepresentable", False)))
        out.append(eff)
    return out, dropped_total, mid_count, overflow_flags


# ---------------------------------------------------------------------------
# Two-stage filter: trajectory hygiene, then outcome verification
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"<(/?)think>", re.IGNORECASE)


def _think_tags_balanced(text: str) -> bool:
    """Strict `<think>` tag balance: tags must alternate open/close, open first.

    Rejects unclosed blocks, stray or reversed closes (`</think>...<think>`), and
    nested opens (`<think><think>`). Sequential sibling blocks
    (`<think>a</think>...<think>b</think>`) remain allowed.
    """
    inside = False
    for m in _THINK_TAG_RE.finditer(text or ""):
        if m.group(1):  # closing tag
            if not inside:
                return False
            inside = False
        else:  # opening tag
            if inside:
                return False
            inside = True
    return not inside


def _word_count(text: str) -> int:
    return len((text or "").split())


def trajectory_filter(
    text: str,
    *,
    max_tokens: int,
    count_tokens: Optional[Callable[[str], int]] = None,
    min_tokens: int = 1,
    think_mode: str = "optional",
) -> tuple[bool, str]:
    """Stage (a) filter: hygiene of a raw rollout. Returns (ok, reason).

    `think_mode` (matching `reasoning_tasks.THINK_MODES`) controls the <think>
    contract:
      - "optional" (default, legacy): strict tag balance - unclosed, reversed,
        and nested tags are all rejected as "malformed_think".
      - "none": plain-answer contract. A clean plain `#### N` response (and a
        stray leaked close tag) is accepted; only a genuinely UNCLOSED <think>
        open (truncation) is rejected as "malformed_think".
      - "required": a valid closed <think>...</think> block is REQUIRED;
        responses without one are rejected as "missing_think".
    """
    if think_mode not in THINK_MODES:
        raise ValueError(f"Unknown think_mode {think_mode!r} (expected one of {THINK_MODES})")
    count = count_tokens or _word_count
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "empty"
    if p3._has_forbidden_tokens(cleaned):
        return False, "forbidden_token"
    n_tok = count(cleaned)
    if n_tok > max_tokens:
        return False, "too_long"
    if n_tok < min_tokens:
        return False, "too_short"
    if p3.is_slop_chat_text(cleaned):
        return False, "slop"
    if p3.has_degenerate_repetition(cleaned) or detect_repetition_loop(cleaned):
        return False, "repetition_loop"
    if think_mode == "required":
        if not has_valid_closed_think(cleaned):
            return False, "missing_think"
    elif think_mode == "none":
        # Only a genuinely unclosed <think> open (truncation) is rejected; a
        # clean plain answer is the expected contract in this mode.
        if think_block_counts(cleaned)[1] > 0:
            return False, "malformed_think"
    else:  # "optional": strict legacy tag balance
        if not _think_tags_balanced(cleaned):
            return False, "malformed_think"
    return True, "ok"


def verify_outcome(
    text: str,
    task: str,
    target: str,
    options: Optional[dict[str, str]] = None,
) -> tuple[bool, Optional[str]]:
    """Stage (b) filter: verify the extracted final answer against the oracle."""
    try:
        pred = extract_answer(task, text, options or {})
    except Exception:
        return False, None
    try:
        correct = is_correct(task, pred, target)
    except Exception:
        correct = False
    return bool(correct), pred


def filter_prompt_rollouts(
    rollouts: list[str],
    *,
    task: str,
    target: str,
    options: Optional[dict[str, str]] = None,
    max_per_prompt: int = 2,
    max_tokens: int = 512,
    count_tokens: Optional[Callable[[str], int]] = None,
    think_mode: str = "optional",
) -> dict[str, Any]:
    """Apply both filter stages to one prompt's rollouts.

    Keeps up to `max_per_prompt` correct trajectories, preferring the shortest
    clean correct trace (concise reasoning for 50M). Returns kept texts plus
    exact accounting counters. `think_mode` is threaded to `trajectory_filter`.
    """
    count = count_tokens or _word_count
    reject_reasons: Counter[str] = Counter()
    traj_rejected = 0
    outcome_rejected = 0
    all_lens: list[int] = []
    correct_candidates: list[tuple[int, str]] = []

    for text in rollouts:
        all_lens.append(count(text or ""))
        ok, reason = trajectory_filter(
            text, max_tokens=max_tokens, count_tokens=count, think_mode=think_mode
        )
        if not ok:
            traj_rejected += 1
            reject_reasons[reason] += 1
            continue
        correct, _pred = verify_outcome(text, task, target, options)
        if not correct:
            outcome_rejected += 1
            reject_reasons["wrong_answer"] += 1
            continue
        correct_candidates.append((count(text), text))

    # Prefer the shortest clean correct traces; tie-break on text for determinism.
    correct_candidates.sort(key=lambda item: (item[0], item[1]))
    kept = correct_candidates[: max(0, max_per_prompt)]
    return {
        "kept": [text for _len, text in kept],
        "kept_lens": [length for length, _text in kept],
        "all_lens": all_lens,
        "traj_rejected": traj_rejected,
        "outcome_rejected": outcome_rejected,
        "correct_total": len(correct_candidates),
        "correct_overflow": max(0, len(correct_candidates) - len(kept)),
        "reject_reasons": dict(reject_reasons),
    }


# ---------------------------------------------------------------------------
# Batched rollout generation (GPU-ready)
# ---------------------------------------------------------------------------

def _supports_hidden_logits_path(model) -> bool:
    """True when the model can return final hidden states instead of full logits.

    Mirrors the capability probe in `eval_reasoning._generate_custom_exact_batch`,
    but WITHOUT excluding Quad-RBF heads: `LoopedTransformer.forward` returns
    `final_quad_hidden` alongside `final_hidden` when `return_final_hidden=True`
    (model.py), and `_project_logits_from_emb(h_emb, q_emb)` reproduces the exact
    full-forward logits for both plain and Quad-RBF heads.
    """
    import inspect

    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return (
        "return_logits" in params
        and "return_final_hidden" in params
        and callable(getattr(model, "_project_logits_from_emb", None))
    )


def generate_batch_rollouts(
    model,
    batch_prompt_ids: list[list[int]],
    *,
    num_samples: int = 8,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 0,
    max_new_tokens: int = 512,
    num_loops: Optional[int] = None,
    repetition_penalty: float = 1.0,
    stop_ids: Optional[set[int]] = None,
    pad_id: int = 0,
    device: Any = None,
    max_seq_len: int = 2048,
) -> list[list[list[int]]]:
    """Sample `num_samples` continuations per prompt with one batched forward per step.

    Memory-safe decode: each step forwards ONLY the still-active rows under
    `torch.inference_mode()`, and when the model supports it requests
    `return_logits=False, return_final_hidden=True` so no full-sequence
    `(B, T, V)` logits tensor is ever allocated (with the 248k vocab that is tens
    of GiB per step). Only the `(len(active), d_emb)` last-token hidden states are
    gathered at each active row's OWN last real position (plus `final_quad_hidden`
    when present) and projected to `(len(active), V)` logits via
    `model._project_logits_from_emb` (~31 MiB for 64 active rows). Rows are
    right-padded to the longest active sequence; because attention is causal, pad
    positions are never attended, so per-row logits at each row's last real
    position are exact. Models without the hidden-state path fall back to full
    logits, still restricted to the active rows. Returns, per prompt, a list of
    `num_samples` generated token-id sequences (stop tokens are not included).
    """
    import torch

    from chat import sample_next_token

    if not batch_prompt_ids:
        return []
    num_samples = max(1, int(num_samples))
    stop = set(stop_ids or ())
    device = device or torch.device("cpu")
    hidden_path = _supports_hidden_logits_path(model)

    seqs: list[list[int]] = []
    for prompt_ids in batch_prompt_ids:
        prompt = list(prompt_ids)[-(max_seq_len - 1):] if prompt_ids else []
        for _ in range(num_samples):
            seqs.append(list(prompt))
    n_rows = len(seqs)
    n_prompts = len(batch_prompt_ids)
    generated: list[list[int]] = [[] for _ in range(n_rows)]
    finished = [False] * n_rows

    for _step in range(max(0, int(max_new_tokens))):
        active = [r for r in range(n_rows) if not finished[r] and seqs[r]]
        for r in range(n_rows):
            if not finished[r] and not seqs[r]:
                finished[r] = True
        if not active:
            break
        width = max(len(seqs[r]) for r in active)
        if width >= max_seq_len:
            for r in active:
                finished[r] = True
            break
        n_active = len(active)
        # Forward ONLY the active rows (finished rows are dropped from the batch).
        input_ids = torch.full((n_active, width), int(pad_id), dtype=torch.long, device=device)
        for i, r in enumerate(active):
            s = seqs[r]
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        rows_idx = torch.arange(n_active, device=device)
        pos_idx = torch.tensor([len(seqs[r]) - 1 for r in active], dtype=torch.long, device=device)

        with torch.inference_mode():
            step_logits = None
            if hidden_path:
                out = model(
                    input_ids,
                    num_loops=num_loops,
                    return_logits=False,
                    return_final_hidden=True,
                )
                final_hidden = getattr(out, "final_hidden", None)
                if final_hidden is not None:
                    # Gather ONLY each active row's last-real-position hidden state.
                    h_last = final_hidden[rows_idx, pos_idx]  # (A, d_emb)
                    quad_hidden = getattr(out, "final_quad_hidden", None)
                    q_last = quad_hidden[rows_idx, pos_idx] if quad_hidden is not None else None
                    step_logits = model._project_logits_from_emb(h_last, q_last)  # (A, V)
            if step_logits is None:
                # Fallback for models without the hidden-state path: full logits,
                # but still only for the active rows, gathered at each row's own
                # last real position.
                out = model(input_ids, num_loops=num_loops)
                full = getattr(out, "logits", None)
                if full is None:
                    full = out[0] if isinstance(out, (tuple, list)) else out
                if full is None:
                    raise RuntimeError(
                        "model returned neither final_hidden nor logits; cannot decode"
                    )
                step_logits = full[rows_idx, pos_idx]  # (A, V)

        for i, r in enumerate(active):
            tok = sample_next_token(
                step_logits[i],
                generated_ids=generated[r],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            if tok in stop:
                finished[r] = True
                continue
            generated[r].append(int(tok))
            seqs[r].append(int(tok))
            if len(seqs[r]) >= max_seq_len:
                finished[r] = True

    results: list[list[Optional[list[int]]]] = [[None] * num_samples for _ in range(n_prompts)]
    for r in range(n_rows):
        pi, slot = divmod(r, num_samples)
        results[pi][slot] = generated[r]
    return [[ids if ids is not None else [] for ids in per_prompt] for per_prompt in results]


def _decode_ids(tokenizer, ids: list[int]) -> str:
    """Decode generated ids WITHOUT stripping special tokens.

    Matches `eval_reasoning.py`'s generation decode (`skip_special_tokens=False`):
    stop tokens are already excluded from the generated ids, so any special token
    that appears in the decoded text is a genuine leak that the trajectory
    filter's forbidden-token scan must see (P1).
    """
    if not ids:
        return ""
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode(ids)


class RolloutGenerator:
    """Loads a `looped_engram_*` checkpoint and generates batched on-policy rollouts."""

    def __init__(
        self,
        ckpt: str,
        *,
        variant: str = "",
        num_loops: Optional[int] = None,
        dtype: str = "bf16",
        device: str = "auto",
        batch_size: int = 8,
        num_samples: int = 8,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 0,
        max_new_tokens: int = 512,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        tokenizer=None,
    ) -> None:
        import torch

        import chat
        from tokenizer_utils import load_qwen_tokenizer

        self.tokenizer = tokenizer or load_qwen_tokenizer()
        self.model, self.cfg, self.info = chat.load_checkpoint(
            ckpt, device_arg=device, dtype_arg=dtype
        )
        if variant and self.info.get("variant") and self.info["variant"] != variant:
            print(
                f"[rft][warn] --variant {variant} != checkpoint variant "
                f"{self.info['variant']}; checkpoint config wins",
                flush=True,
            )
        self.device = chat.resolve_device(device)
        self.num_loops = int(num_loops) if num_loops else None
        self.batch_size = max(1, int(batch_size))
        self.num_samples = max(1, int(num_samples))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.max_new_tokens = int(max_new_tokens)
        self.repetition_penalty = float(repetition_penalty)
        self.max_seq_len = int(self.cfg.max_seq_len)
        self.max_prompt_len = max(16, self.max_seq_len - self.max_new_tokens - 8)
        self.pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        self.stop_ids = chat.get_stop_token_ids(self.tokenizer)
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    def generate(self, prompts: list[str]) -> list[list[str]]:
        """Generate `num_samples` decoded rollouts per prompt (batched internally)."""
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        return self.generate_chat(conversations)

    def generate_chat(self, conversations: list[list[dict[str, str]]]) -> list[list[str]]:
        """Generate rollouts for full ChatML conversations (multi-turn aware).

        Each conversation is formatted with `chat.format_chat_prompt_ids` exactly
        like the SFT/eval path, so multi-turn history is preserved on-policy.
        """
        import chat

        all_results: list[list[str]] = []
        for i in range(0, len(conversations), self.batch_size):
            chunk = conversations[i : i + self.batch_size]
            ids_batch = [
                chat.format_chat_prompt_ids(
                    self.tokenizer,
                    conv,
                    max_prompt_len=self.max_prompt_len,
                )
                for conv in chunk
            ]
            batched = generate_batch_rollouts(
                self.model,
                ids_batch,
                num_samples=self.num_samples,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                max_new_tokens=self.max_new_tokens,
                num_loops=self.num_loops,
                repetition_penalty=self.repetition_penalty,
                stop_ids=self.stop_ids,
                pad_id=self.pad_id,
                device=self.device,
                max_seq_len=self.max_seq_len,
            )
            for per_prompt in batched:
                all_results.append([_decode_ids(self.tokenizer, ids) for ids in per_prompt])
        return all_results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

_UNSET = object()


def _resolve_count_tokens(generator) -> Callable[[str], int]:
    tok = getattr(generator, "tokenizer", None)
    if tok is not None and hasattr(tok, "encode"):
        return lambda text: p3.count_tokens(tok, text)
    return _word_count


def _resolve_stage3a_path(args) -> Optional[Path]:
    if getattr(args, "stage3a_jsonl", ""):
        p = Path(args.stage3a_jsonl)
        return p if p.is_file() else None
    for d in (getattr(args, "replay_from", ""), getattr(args, "from_stage3b", "")):
        if d:
            p = Path(d) / "stage3a.jsonl"
            if p.is_file():
                return p
    return None


def run_rft(args, *, generator=None, contamination_filter=_UNSET) -> dict[str, Any]:
    """Generate, filter, mix replay, and write stage3c_rft.jsonl + manifest."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if contamination_filter is _UNSET:
        if args.no_decontam:
            cf: Optional[ContaminationFilter] = None
        else:
            tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
            cf = p3.build_contamination_filter(
                eval_tasks=tasks,
                eval_cache_dir=args.eval_cache_dir,
                limit_per_task=args.eval_limit_per_task,
                ngram_size=args.decontam_ngram,
                overlap_threshold=args.decontam_threshold,
            )
    else:
        cf = contamination_filter

    prompt_files: list[str] = []
    if args.prompts:
        prompt_files.extend(p for p in args.prompts.split(",") if p.strip())
    if args.from_stage3b:
        prompt_files.append(str(Path(args.from_stage3b) / "stage3b.jsonl"))
    multi_turn = bool(getattr(args, "multi_turn", False))
    think_mode = str(getattr(args, "think_mode", "optional"))
    if think_mode not in THINK_MODES:
        raise SystemExit(f"error: --think-mode must be one of {THINK_MODES}, got {think_mode!r}")
    prompts = load_prompts(
        prompt_files,
        contamination_filter=cf,
        max_prompts=args.max_prompts,
        seed=args.seed,
        synthetic=args.synthetic,
        multi_turn=multi_turn,
        min_synthetic_frac=float(getattr(args, "synthetic_min_frac", 0.0)),
    )
    if not prompts:
        raise SystemExit("error: no usable RFT prompts (check --prompts/--from-stage3b/--synthetic)")

    if generator is None:
        generator = RolloutGenerator(
            args.ckpt,
            variant=args.variant,
            num_loops=args.num_loops,
            dtype=args.dtype,
            device=args.device,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )
    count_tokens = _resolve_count_tokens(generator)
    max_rollout_tokens = args.max_rollout_tokens or args.max_new_tokens
    wrap = not args.no_prompt_wrapper

    kept_records: list[dict[str, Any]] = []
    prompts_seen = 0
    total_rollouts = 0
    correct_rollouts = 0
    prompts_with_any_correct = 0
    traj_rejected = 0
    outcome_rejected = 0
    correct_overflow = 0
    multi_turn_dropped_history_turns = 0
    multi_turn_mid_truncated_prompts = 0
    overflow_unrepresentable_dropped = 0
    reject_reasons: Counter[str] = Counter()
    kept_lens: list[int] = []
    all_lens: list[int] = []
    prompt_sources: Counter[str] = Counter()

    chunk_size = max(1, int(args.batch_size))
    max_kept_rows = int(getattr(args, "max_kept_rows", 0) or 0)
    for i in range(0, len(prompts), chunk_size):
        if max_kept_rows > 0 and len(kept_records) >= max_kept_rows:
            # Yield cap reached: stop generating early (clean, configurable yield).
            break
        chunk = prompts[i : i + chunk_size]
        gen_prompts = [build_generation_prompt(rp, wrap=wrap) for rp in chunk]
        if multi_turn:
            conversations = [build_generation_messages(rp, wrap=wrap) for rp in chunk]
            if not hasattr(generator, "generate_chat"):
                # Fail clearly instead of silently writing records whose history
                # was never conditioned on (train/eval mismatch).
                raise ValueError(
                    "--multi-turn requires a generator with generate_chat() so the "
                    "preserved history is actually conditioned on during generation; "
                    "refusing to emit multi-turn records the model never saw"
                )
            # P1-8: truncate at the message level exactly like
            # chat.format_chat_prompt_ids does internally, so the written records
            # match the history the model actually conditioned on.
            write_conversations, dropped_turns, mid_truncated, overflow_flags = (
                _effective_conversations(generator, conversations)
            )
            multi_turn_dropped_history_turns += dropped_turns
            multi_turn_mid_truncated_prompts += mid_truncated
            chunk_rollouts = generator.generate_chat(write_conversations)
        else:
            # P2-11: single-turn prompts go through the same message-level
            # truncation so their written records also match the conditioned
            # prompt (chat.format_chat_prompt_ids truncates over-long prompts).
            conversations = [[{"role": "user", "content": gp}] for gp in gen_prompts]
            write_conversations, _dropped, mid_truncated, overflow_flags = (
                _effective_conversations(generator, conversations)
            )
            multi_turn_mid_truncated_prompts += mid_truncated
            chunk_rollouts = generator.generate(
                [wc[-1]["content"] if wc else gp for wc, gp in zip(write_conversations, gen_prompts)]
            )
        for rp, write_conv, overflow, rollouts in zip(
            chunk, write_conversations, overflow_flags, chunk_rollouts
        ):
            res = filter_prompt_rollouts(
                rollouts,
                task=rp.task,
                target=rp.answer,
                options=rp.options,
                max_per_prompt=args.max_per_prompt,
                max_tokens=max_rollout_tokens,
                count_tokens=count_tokens,
                think_mode=think_mode,
            )
            traj_rejected += res["traj_rejected"]
            outcome_rejected += res["outcome_rejected"]
            correct_overflow += res["correct_overflow"]
            reject_reasons.update(res["reject_reasons"])
            all_lens.extend(res["all_lens"])
            prompt_sources[rp.source] += 1
            if overflow:
                # P2-12 / P2-072: a record whose conditioned prompt cannot be represented
                # as a verbatim message list is dropped; it must NOT inflate correctness
                # stats or deflate pass@1 / pass@n denominators (`prompts_seen`, `total_rollouts`).
                overflow_unrepresentable_dropped += len(res["kept"])
                continue
            prompts_seen += 1
            total_rollouts += len(rollouts)
            correct_rollouts += res["correct_total"]
            if res["correct_total"] > 0:
                prompts_with_any_correct += 1
            kept_lens.extend(res["kept_lens"])
            for text in res["kept"]:
                # P1-8: write back the POST-truncation conversation (what the model
                # actually conditioned on), not the pre-truncation full history.
                out_msgs: list[dict[str, str]] = [dict(m) for m in write_conv]
                out_msgs.append({"role": "assistant", "content": text})
                history_turns = max(0, len(write_conv) - 1)
                history_assistant_turns = any(
                    str(m.get("role", "")).strip().lower() == "assistant"
                    for m in write_conv[:-1]
                )
                kept_records.append(
                    {
                        "messages": out_msgs,
                        "source": f"rft_{rp.task}",
                        "has_think": "<think>" in text.lower(),
                        # P1-8: unverified history assistant turns must NOT be
                        # supervised; train_sft.py honors this flag in loss masking
                        # (only the final, oracle-verified assistant turn is trained).
                        "supervise_last_assistant_only": bool(history_assistant_turns),
                        "rft": {
                            "task": rp.task,
                            "target": rp.answer,
                            "prompt_source": rp.source,
                            # P2-11: multi_turn reflects the WRITTEN record (post-
                            # truncation history), not the mined prompt.
                            "multi_turn": history_turns > 0,
                            "history_turns": history_turns,
                        },
                    }
                )
        print(
            f"[rft] {min(i + chunk_size, len(prompts))}/{len(prompts)} prompts: "
            f"kept {len(kept_records)} rows so far",
            flush=True,
        )

    # Optional Stage 3a replay slice mixed into the RFT output.
    # P1: kept_rows == 0 is a hard failure (non-zero exit) unless --allow-empty was
    # passed explicitly; no 0-byte stage3c_rft.jsonl is left behind, but a
    # diagnostic manifest is always written.
    abort_empty = (not kept_records) and (not getattr(args, "allow_empty", False))
    replay_stats: dict[str, Any]
    out_path = out_dir / "stage3c_rft.jsonl"
    frac = float(args.replay_3a_frac)
    if abort_empty:
        replay_stats = {
            "status": "aborted_kept_rows_zero",
            "replay_3a_frac_requested": frac,
        }
    elif frac > 0.0 and kept_records:
        stage3a_path = _resolve_stage3a_path(args)
        if stage3a_path is not None:
            n_replay = int(round(len(kept_records) * frac / (1.0 - frac)))
            full_hygiene = bool(getattr(args, "replay_full_hygiene", True))

            def validate_fn(rec: dict[str, Any]) -> bool:
                return p3.validate_replay_record(
                    rec,
                    cf,
                    full_hygiene=full_hygiene,
                    tokenizer=getattr(generator, "tokenizer", None),
                    max_assistant_tokens=getattr(args, "max_rollout_tokens", None)
                    or args.max_new_tokens,
                    max_total_tokens=None,
                )

            draw = p3.sample_valid_replay_rows(
                stage3a_path,
                n_replay,
                random.Random(args.seed ^ 0x5EED5EED),
                validate_fn,
                top_up=True,
            )
            kept_replay: list[dict[str, Any]] = draw["kept"]
            rejected = int(draw["rejected"]) + int(draw["topup_rejected"])
            if not draw["target_met"]:
                print(
                    f"[rft][replay][warn] replay target NOT met: kept {len(kept_replay)}/"
                    f"{n_replay} valid stage3a rows (pool exhausted after hygiene "
                    f"filtering); exact replay fraction will fall below {frac}",
                    flush=True,
                )
            tmp_path = out_dir / "stage3c_rft.jsonl.replay-tmp"
            written = p3.write_merged_shuffled_jsonl(
                iter(kept_records),
                len(kept_records),
                kept_replay,
                tmp_path,
                rng=random.Random(args.seed ^ 0xA11CE),
                shuffle_buffer=args.shuffle_buffer,
            )
            tmp_path.replace(out_path)
            replay_stats = {
                "status": "mixed",
                "replay_3a_frac_requested": frac,
                "stage3a_source": str(stage3a_path),
                "replay_rows_sampled": draw["sampled"],
                "replay_rows_kept": len(kept_replay),
                "replay_rows_rejected": rejected,
                "replay_rows_topup_sampled": draw["topup_sampled"],
                "replay_rows_topup_kept": draw["topup_kept"],
                "replay_rows_topup_rejected": draw["topup_rejected"],
                "replay_target": n_replay,
                "replay_target_met": bool(draw["target_met"]),
                "full_hygiene": full_hygiene,
                "rft_rows": len(kept_records),
                "final_rows": written,
                "exact_replay_fraction": round(len(kept_replay) / float(written), 6)
                if written
                else 0.0,
            }
        else:
            with out_path.open("w", encoding="utf-8") as f:
                for rec in kept_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            replay_stats = {"status": "skipped_no_stage3a", "replay_3a_frac_requested": frac}
            print("[rft][warn] no stage3a.jsonl found; writing RFT rows without replay", flush=True)
    else:
        with out_path.open("w", encoding="utf-8") as f:
            for rec in kept_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        replay_stats = {
            "status": "disabled" if frac <= 0.0 else "skipped_no_kept_rows",
            "replay_3a_frac_requested": frac,
        }

    manifest: dict[str, Any] = {
        "stage": "stage3c_rft",
        "seed": args.seed,
        "ckpt": args.ckpt,
        "variant": args.variant,
        "num_loops": args.num_loops,
        "dtype": args.dtype,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "max_per_prompt": args.max_per_prompt,
        "max_rollout_tokens": max_rollout_tokens,
        "think_mode": think_mode,
        "synthetic_min_frac": float(getattr(args, "synthetic_min_frac", 0.0)),
        "max_kept_rows": max_kept_rows,
        "prompts_seen": prompts_seen,
        "total_rollouts": total_rollouts,
        "correct_rollouts": correct_rollouts,
        "pass_at_1": round(correct_rollouts / float(total_rollouts), 6) if total_rollouts else 0.0,
        "pass_at_n": round(prompts_with_any_correct / float(prompts_seen), 6) if prompts_seen else 0.0,
        "pass_at_n_n": args.num_samples,
        "prompts_with_any_correct": prompts_with_any_correct,
        "traj_rejected": traj_rejected,
        "outcome_rejected": outcome_rejected,
        "correct_overflow": correct_overflow,
        "reject_reasons": dict(reject_reasons),
        "kept_rows": len(kept_records),
        "kept_assistant_token_percentiles": p3._token_percentiles(kept_lens),
        "rollout_token_percentiles": p3._token_percentiles(all_lens),
        "prompt_sources": dict(prompt_sources),
        "multi_turn": multi_turn,
        # P1-8: history turns dropped by the prompt-budget truncation (records
        # write back the post-truncation history the model conditioned on).
        "multi_turn_dropped_history_turns": multi_turn_dropped_history_turns,
        "multi_turn_mid_truncated_prompts": multi_turn_mid_truncated_prompts,
        # P2-11: kept rollouts dropped because their conditioned prompt could not
        # be represented as a verbatim message list (pathological overflow).
        "overflow_unrepresentable_dropped": overflow_unrepresentable_dropped,
        "replay": replay_stats,
        "definitions": {
            "pass_at_1": "correct_rollouts / total_rollouts (per-rollout accuracy)",
            "pass_at_n": "prompts_with_any_correct / prompts_seen, n = num_samples",
        },
    }
    manifest_path = out_dir / "stage3c_rft_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if abort_empty:
        raise SystemExit(
            f"error: kept_rows == 0 after filtering {total_rollouts} rollouts from "
            f"{prompts_seen} prompts (pass@1={manifest['pass_at_1']:.4f}, "
            f"pass@{args.num_samples}={manifest['pass_at_n']:.4f}); refusing to write an "
            f"empty {out_path}. diagnostic manifest: {manifest_path}. "
            f"pass --allow-empty to override."
        )
    print(f"[rft] wrote {len(kept_records)} kept rows -> {out_path}", flush=True)
    print(f"[rft] manifest -> {manifest_path}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3c on-policy rejection-sampling RFT rollout generator."
    )
    p.add_argument("--ckpt", type=str, required=True,
                   help="Stage 3b checkpoint .pt to generate rollouts from.")
    p.add_argument("--variant", type=str, default="looped_engram_50m_v4")
    p.add_argument("--num-loops", type=int, default=None,
                   help="Loop count R for generation (default: checkpoint default).")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32", "auto"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=8,
                   help="Prompts per batched forward (each expanded to --num-samples rows).")
    # Prompts
    p.add_argument("--prompts", type=str, default="",
                   help="Comma-separated JSONL files with ground-truth answers.")
    p.add_argument("--from-stage3b", type=str, default="",
                   help="Dir containing a built stage3b.jsonl to mine prompts from.")
    p.add_argument("--synthetic", type=int, default=0,
                   help="Number of offline reasoning_tasks verifiable prompts to add.")
    p.add_argument("--max-prompts", type=int, default=0, help="Cap prompts (0 = all).")
    p.add_argument("--synthetic-min-frac", type=float, default=0.0,
                   help="When --max-prompts truncation occurs, reserve at least this "
                        "fraction of the kept prompts for synthetic-sourced (solvable "
                        "arithmetic) prompts so they are not drowned out by a large "
                        "hard-math pool (default 0.0 = legacy shuffle-then-truncate).")
    p.add_argument("--no-prompt-wrapper", action="store_true",
                   help="Send the raw question instead of the eval-task prompt wrapper.")
    p.add_argument("--multi-turn", action="store_true",
                   help="Multi-turn RFT slice: mine the LAST user turn of messages rows as "
                        "the prompt and preserve all prior turns as history in both the "
                        "generation conversation and the written SFT record (final turn "
                        "still verified against the oracle answer).")
    # Sampling
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=0, help="0 disables top-k filtering.")
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    # Filtering
    p.add_argument("--max-per-prompt", type=int, default=2,
                   help="Max kept correct traces per prompt (shortest preferred).")
    p.add_argument("--max-rollout-tokens", type=int, default=None,
                   help="Trajectory-filter length cap (default: --max-new-tokens).")
    p.add_argument("--think-mode", type=str, default="optional", choices=list(THINK_MODES),
                   help="<think> contract for kept rollouts (matches reasoning_tasks): "
                        "'optional' = strict tag balance (legacy); 'none' = plain `#### N` "
                        "contract, only an unclosed <think> open is rejected; 'required' = a "
                        "valid closed <think>...</think> block is mandatory.")
    p.add_argument("--max-kept-rows", type=int, default=0,
                   help="Stop generating early once this many rows are kept (0 = unlimited). "
                        "Makes the rollout yield cleanly configurable.")
    p.add_argument("--allow-empty", action="store_true",
                   help="Allow kept_rows == 0 to exit 0 and write an empty "
                        "stage3c_rft.jsonl (default: hard failure with a diagnostic).")
    # Replay
    p.add_argument("--replay-3a-frac", type=p3._replay_frac_type, default=0.15,
                   help="Fraction of the FINAL stage3c_rft.jsonl drawn from stage3a.jsonl "
                        "replay (default 0.15; range [0.0, 0.5]; 0.0 disables).")
    p.add_argument("--stage3a-jsonl", type=str, default="",
                   help="Explicit path to the stage3a.jsonl to replay from.")
    p.add_argument("--replay-from", type=str, default="",
                   help="Dir containing stage3a.jsonl to replay from.")
    p.add_argument("--replay-full-hygiene", action=argparse.BooleanOptionalAction, default=True,
                   help="Re-apply the full build-time hygiene suite (english, slop, "
                        "repetition, length caps) to replay rows (default: True). Replay "
                        "draws are topped up from the stage3a pool after hygiene filtering "
                        "so the written replay ratio meets --replay-3a-frac whenever the "
                        "pool has enough valid rows.")
    # Decontamination
    p.add_argument("--no-decontam", action="store_true")
    p.add_argument("--eval-tasks", type=str, default=",".join(p3.DEFAULT_EVAL_TASKS))
    p.add_argument("--eval-cache-dir", type=str, default="")
    p.add_argument("--eval-limit-per-task", type=int, default=0)
    p.add_argument("--decontam-ngram", type=int, default=13)
    p.add_argument("--decontam-threshold", type=float, default=0.75)
    # Output
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=2000)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    manifest = run_rft(args)
    print(
        f"[rft] done: prompts={manifest['prompts_seen']} rollouts={manifest['total_rollouts']} "
        f"pass@1={manifest['pass_at_1']:.4f} pass@{manifest['pass_at_n_n']}="
        f"{manifest['pass_at_n']:.4f} kept={manifest['kept_rows']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
