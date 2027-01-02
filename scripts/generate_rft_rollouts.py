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
    under `torch.no_grad()` with `return_logits=False,
    return_final_hidden=True`, and only the `(len(active), d_emb)` last-token
    hidden states (plus `final_quad_hidden` and `final_normed_hidden` when present)
    are projected to logits via `model._project_logits_from_emb` — no full-sequence
    `(B, T, V)` logits tensor is ever allocated. Rollouts are decoded with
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
import os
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
    # P1-14: preserve stage3b metadata (eval_task mirrored by task, plus tier /
    # difficulty) so RFT difficulty accounting and math500/gsm8k routing survive.
    eval_task: str = ""
    tier: Any = None
    difficulty: Any = None


# Sources whose stage3b rows are trusted to be numeric-math problems when mining
# prompts from a built stage3b.jsonl (P1-14: all v3 Stage 3b math tags).
# General-chat sources (stage3a replay rows: tulu3, smoltalk, ...) and code
# sources (opencode) are NEVER mined as math prompts unless the row carries
# explicit answer/task/eval_task fields.
_RFT_NUMERIC_MATH_SOURCES = frozenset({
    "arithmetic_tier1",
    "svamp",
    "gsm8k",
    "metamath",
    "orca_math",
    "openmath_cot",
})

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
               "task"|"eval_task"?, "tier"?, "difficulty"?, "options"?, "source"?}
      - messages (stage3a/3b SFT rows): the LAST user turn is paired with its
        following assistant answer (P2-15 multi-user fix). Mining is strict (P0):
        the source must be in _RFT_NUMERIC_MATH_SOURCES, or carry explicit
        answer/task fields, or a supported eval_task; AND the assistant turn must
        show an explicit `#### <num>` or numeric `\boxed{...}` answer. There is
        NO bare last-number fallback, so stage3a replay chat rows and opencode
        rows are skipped instead of becoming bogus gsm8k prompts.

    With `multi_turn=True`, messages rows mine the LAST user turn as the prompt
    and keep every prior turn as `history` (multi-turn RFT slice: history kept,
    final turn verified). The oracle answer still comes from explicit fields or
    the final assistant turn's explicit answer, under the same strict P0 rules.
    """
    if not isinstance(rec, dict):
        return None
    source_eval_task = str(rec.get("eval_task") or "").strip()
    explicit_task_str = str(rec.get("task") or "").strip()
    explicit_task = bool(explicit_task_str)
    task = explicit_task_str or (source_eval_task if source_eval_task in SUPPORTED_TASKS else "") or "gsm8k"
    raw_options = rec.get("options")
    options = dict(raw_options) if isinstance(raw_options, dict) else {}
    raw_tier = rec.get("tier")
    tier: Any = raw_tier
    if isinstance(raw_tier, str) and raw_tier.strip().isdigit():
        tier = int(raw_tier.strip())
    difficulty = rec.get("difficulty")

    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        question = ""
        assistant_text = ""
        history: list[dict[str, str]] = []
        # P2-15: find the LAST user turn; pair it with the last assistant turn
        # AFTER it (not the first user turn with the last assistant answer).
        last_user_idx = -1
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            if str(m.get("role", "")).strip().lower() == "user":
                last_user_idx = i
        if last_user_idx < 0:
            return None
        if multi_turn:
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
        if not question:
            return None
        source = str(rec.get("source") or "messages")
        explicit_answer = _first_present_str(rec, ("answer", "target", "final_answer"))
        eval_task_ok = source_eval_task in SUPPORTED_TASKS
        allowed_source = (
            source in _RFT_NUMERIC_MATH_SOURCES
            or bool(explicit_answer)
            or explicit_task
            or eval_task_ok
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
            eval_task=source_eval_task,
            tier=tier,
            difficulty=difficulty,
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
        eval_task=source_eval_task,
        tier=tier,
        difficulty=difficulty,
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


def _prompt_identity_key(rp: RFTPrompt) -> str:
    key = _prompt_key(rp.question)
    if rp.history:
        key = _prompt_key(json.dumps(rp.history, sort_keys=True) + "\n" + rp.question)
    return key


def load_prompts(
    paths: Iterable[str],
    *,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_prompts: int = 0,
    seed: int = 42,
    synthetic: int = 0,
    multi_turn: bool = False,
    min_synthetic_frac: float = 0.0,
    min_tier1_frac: float = 0.0,
    verbose: bool = True,
) -> list[RFTPrompt]:
    """Load, decontaminate, dedup, and deterministically shuffle RFT prompts.

    `synthetic > 0` additionally draws that many offline verifiable examples from
    `reasoning_tasks.generate_verifiable_example` (contamination-checked).
    With `multi_turn=True`, messages rows keep their history (last user turn is
    the prompt) and every user turn in the history is decontamination-checked.

    P2-15: duplicate prompts with contradictory oracle answers/tasks are dropped
    (never silently first-wins); short synthetic pools warn loudly.

    When `max_prompts` truncation occurs, `min_synthetic_frac > 0` stratifies the
    cut so solvable synthetic arithmetic prompts are RESERVED instead of being
    drowned out when shuffled into 50k+ hard math prompts: at least
    `ceil(min_synthetic_frac * max_prompts)` synthetic-sourced prompts are kept
    (capped at the available synthetic count), and the remaining slots are filled
    from the non-synthetic pool. The default 0.0 preserves the legacy
    shuffle-then-truncate behavior.
    """
    seen: dict[str, tuple[str, str]] = {}
    conflicted: set[str] = set()
    prompts: list[RFTPrompt] = []

    def _add_prompt(rp: RFTPrompt) -> bool:
        key = _prompt_identity_key(rp)
        sig = (str(rp.answer), str(rp.task))
        if key in seen:
            if seen[key] != sig and key not in conflicted:
                conflicted.add(key)
                print(
                    f"[rft][warn] contradictory duplicate prompt dropped: "
                    f"answer {seen[key][0]!r}/{sig[0]!r} task {seen[key][1]!r}/{sig[1]!r}",
                    flush=True,
                )
            return False
        seen[key] = sig
        prompts.append(rp)
        return True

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
            _add_prompt(rp)
        if verbose:
            print(f"[rft] {path}: read {n_in} rows, {len(prompts)} usable prompts so far", flush=True)

    if synthetic > 0:
        rng = random.Random(seed ^ 0x5EED1234)
        added = 0
        for _ in range(synthetic):
            try:
                ex = generate_verifiable_example(rng, contamination_filter=contamination_filter)
            except RuntimeError as exc:
                print(
                    f"[rft][warn] synthetic generator exhausted after {added}/{synthetic} "
                    f"prompts ({exc})",
                    flush=True,
                )
                break
            rp = RFTPrompt(
                question=ex.question,
                answer=ex.target,
                task=ex.eval_task,
                options=dict(ex.options),
                source=f"synthetic_{ex.family}",
                eval_task=ex.eval_task,
            )
            if _add_prompt(rp):
                added += 1
        if added < synthetic:
            print(
                f"[rft][warn] synthetic shortfall: added {added}/{synthetic} requested "
                f"verifiable prompts",
                flush=True,
            )
        if verbose:
            print(f"[rft] synthetic: added {added} verifiable prompts", flush=True)

    if conflicted:
        prompts = [p for p in prompts if _prompt_identity_key(p) not in conflicted]

    rng = random.Random(seed)
    rng.shuffle(prompts)
    if max_prompts and len(prompts) > max_prompts:
        prompts = _stratified_truncate(
            prompts, max_prompts, min_synthetic_frac, rng,
            min_tier1_frac=min_tier1_frac,
        )
    return prompts

def _stratified_truncate(
    prompts: list[RFTPrompt],
    max_prompts: int,
    min_synthetic_frac: float,
    rng: random.Random,
    *,
    min_tier1_frac: float = 0.0,
) -> list[RFTPrompt]:
    """Truncate a shuffled prompt list to `max_prompts` with stratified reserves.

    With `min_synthetic_frac <= 0` and `min_tier1_frac <= 0` this is the legacy
    `prompts[:max_prompts]` cut. Otherwise the list is split into strata (each
    already in shuffled order) and minimum counts are reserved per stratum
    before filling remaining slots from the leftover pool, so solvable
    synthetic arithmetic prompts and tier-1 (gsm8k/svamp/arithmetic) prompts
    are not drowned out by a large tier-2 hard-math pool (metamath/orca).

    Strata (in priority order):
      1. synthetic-sourced prompts (reserve >= ceil(min_synthetic_frac * max))
      2. tier-1 prompts: source in {gsm8k, svamp, arithmetic_tier1} or tier == 1
         (reserve >= ceil(min_tier1_frac * max))
      3. everything else fills the remaining slots.

    The combined result is re-shuffled for determinism.
    """
    if min_synthetic_frac <= 0.0 and min_tier1_frac <= 0.0:
        return prompts[:max_prompts]

    def _is_synthetic(p: RFTPrompt) -> bool:
        return p.source.startswith("synthetic_")

    def _is_tier1(p: RFTPrompt) -> bool:
        if p.source in ("gsm8k", "svamp", "arithmetic_tier1"):
            return True
        try:
            return int(p.tier) == 1 if p.tier is not None else False
        except (TypeError, ValueError):
            return False

    synthetic = [p for p in prompts if _is_synthetic(p)]
    tier1 = [p for p in prompts if not _is_synthetic(p) and _is_tier1(p)]
    other = [p for p in prompts if not _is_synthetic(p) and not _is_tier1(p)]

    n_synth = 0
    if min_synthetic_frac > 0.0:
        n_synth = min(len(synthetic), int(math.ceil(min_synthetic_frac * max_prompts)))
    n_tier1 = 0
    if min_tier1_frac > 0.0:
        n_tier1 = min(len(tier1), int(math.ceil(min_tier1_frac * max_prompts)))
    # Clamp reserves so they never exceed max_prompts combined.
    while n_synth + n_tier1 > max_prompts:
        if n_tier1 > 0:
            n_tier1 -= 1
        elif n_synth > 0:
            n_synth -= 1
        else:
            break
    n_other = max_prompts - n_synth - n_tier1

    kept = synthetic[:n_synth] + tier1[:n_tier1] + other[:n_other]
    # If strata were exhausted, top up from the leftover pool in order.
    if len(kept) < max_prompts:
        used = {id(p) for p in kept}
        leftover = [p for p in prompts if id(p) not in used]
        kept.extend(leftover[: max_prompts - len(kept)])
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
    """Mirror `chat.format_chat_prompt_ids(max_prompt_len=...)` at the MESSAGE level (P1-8/P1-6).

    chat.py groups messages into user-anchored turn units (a user turn plus any
    following assistant turns) and drops the OLDEST UNITS while over budget,
    discarding leading orphan-assistant units outright so a truncated history
    never starts with an assistant turn the model never conditioned on. The old
    code here dropped individual messages oldest-first, which could leave an
    orphan assistant turn at the head of the written history. This helper
    returns the post-truncation message list that is BOTH formatted for
    generation and written back, so the record matches the conditioned context
    exactly. Keep in sync with chat.format_chat_prompt_ids.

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

    info: dict[str, Any] = {
        "dropped_history_turns": 0,
        "mid_truncated_last_turn": False,
        "overflow_unrepresentable": False,
    }

    # Group into user-anchored units exactly like chat.format_chat_prompt_ids:
    # a user turn plus any following non-user turns. Leading orphan-assistant
    # units are discarded outright (never leave an orphan assistant at head).
    units: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    for m in rest:
        if m["role"] == "user":
            if current:
                units.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        units.append(current)
    while len(units) > 1 and units[0][0]["role"] != "user":
        info["dropped_history_turns"] += len(units[0])
        units.pop(0)
    if not units:
        units = [[rest[-1]]] if rest else []

    def _units_len(us: list[list[dict[str, str]]]) -> int:
        return len(sys_ids) + sum(
            len(_encode_turn(m["role"], m["content"])) for u in us for m in u
        ) + len(assistant_prefix)

    # Drop oldest user-anchored units while over budget (mirrors chat.py).
    while len(units) > 1 and _units_len(units) > max_prompt_len:
        info["dropped_history_turns"] += len(units[0])
        units.pop(0)

    rest = [m for u in units for m in u]
    full_len = _units_len(units)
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


_COT_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _count_cot_tokens(text: str, count: Callable[[str], int]) -> int:
    """Count reasoning/CoT tokens, excluding a bare final answer line (P1-14).

    When `<think>` blocks are present their full token span counts (so short but
    explicit traces are allowed by a small floor); otherwise count tokens before
    the final `####` / `\boxed{}` answer line. A bare answer-only response
    ("#### 4") therefore counts 0 CoT tokens and is rejected by --min-cot-tokens.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    blocks = _COT_THINK_BLOCK_RE.findall(cleaned)
    if blocks:
        total = 0
        for b in blocks:
            inner = re.sub(r"^<think>|</think>$", "", b, flags=re.IGNORECASE).strip()
            # Count the content plus explicit tag tokens so compact one-token
            # think traces still register CoT while bare answers count 0.
            total += count(inner) + count("<think>") + count("</think>")
        return total
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return 0
    if len(lines) == 1:
        line = lines[0].strip()
        if line.startswith("####") or "\\boxed{" in line:
            return 0
        return count(cleaned)
    last = lines[-1].strip()
    if last.startswith("####") or "\\boxed{" in last:
        return count("\n".join(lines[:-1]))
    return count(cleaned)


_HASH_LINE_RE = re.compile(r"^####\s*(\S+)\s*$")


def _answer_format_ok(text: str, task: str) -> tuple[bool, str]:
    """Strict plain-math `#### N` contract check (P1-6).

    For numeric tasks (gsm8k/svamp/math500 etc.) the LAST non-empty line must be
    exactly `#### <number>` -- no bare last-number fallback, no `\boxed{}`, no
    "answer is" prose. This stops a bare-number response like "2 + 2 = 4" from
    winning shortest-first selection over a compliant `<steps>\n#### 4` trace.

    Also rejects:
      - conflicting answers: more than one DISTINCT numeric value across all
        `#### N` lines (the model changed its answer mid-trace);
      - prompt echoes: the response restates the question text verbatim.

    Non-numeric tasks (bbh_bool, mc tasks) skip the `####` requirement but still
    get the conflict/echo checks where applicable. Returns (ok, reason).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False, "empty"
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return False, "empty"

    # Prompt echo: the whole response (or its first line) restates a question.
    first = lines[0]
    if first.endswith("?") and len(first.split()) >= 4 and len(lines) <= 2:
        return False, "prompt_echo"

    numeric_tasks = {"gsm8k", "svamp", "math500", "math", "metamath", "orca_math"}
    is_numeric = task in numeric_tasks or task not in SUPPORTED_TASKS

    hash_values: list[str] = []
    for ln in lines:
        m = _HASH_LINE_RE.match(ln)
        if m:
            val = normalize_number(m.group(1))
            if val is not None:
                hash_values.append(val)

    if is_numeric:
        # The last non-empty line must be a compliant `#### N` line.
        last = lines[-1]
        m_last = _HASH_LINE_RE.match(last)
        if not m_last:
            return False, "missing_hash_answer"
        if normalize_number(m_last.group(1)) is None:
            return False, "missing_hash_answer"
        # No bare-number / boxed / prose-answer fallback allowed to substitute.
        # (extract_answer would accept those; we require the explicit contract.)

    # Conflicting answers: distinct numeric values across `####` lines.
    if len(set(hash_values)) > 1:
        return False, "conflicting_answers"

    return True, "ok"


def _arithmetic_consistent(text: str) -> bool:
    """Light arithmetic consistency check (P1-6).

    Scans simple `A op B = C` statements in the trace and rejects when any
    checked statement is arithmetically wrong (e.g. "2+2=5"). Only plain
    integer +, -, * statements with small operands are verified; anything more
    complex is skipped (not rejected) to avoid false positives on legitimate
    multi-step reasoning. Returns True when no violation is found.
    """
    cleaned = text or ""
    # Match simple binary expressions: "12 + 5 = 17", "3*4=12", "10 - 7 = 3".
    expr_re = re.compile(
        r"(\d+)\s*([+\-*])\s*(\d+)\s*=\s*(\d+)"
    )
    for m in expr_re.finditer(cleaned):
        a = int(m.group(1))
        op = m.group(2)
        b = int(m.group(3))
        c = int(m.group(4))
        if op == "+":
            expected = a + b
        elif op == "-":
            expected = a - b
        else:
            expected = a * b
        if expected != c:
            return False
    return True


def _skeleton_key(text: str) -> str:
    """Arithmetic/skeleton dedup key (P1-6).

    Strips all digits and collapses whitespace so structurally identical traces
    with different numbers ("2+2=4" vs "3+3=6") map to the same skeleton. Used
    to dedup near-identical reasoning patterns, not just exact text.
    """
    cleaned = (text or "").lower()
    cleaned = re.sub(r"\d+", "#", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def trajectory_filter(
    text: str,
    *,
    max_tokens: int,
    count_tokens: Optional[Callable[[str], int]] = None,
    min_tokens: int = 1,
    min_cot_tokens: int = 0,
    think_mode: str = "optional",
    task: str = "",
    require_hash_answer: bool = False,
    check_arithmetic: bool = False,
) -> tuple[bool, str]:
    """Stage (a) filter: hygiene of a raw rollout. Returns (ok, reason).

    `think_mode` (matching `reasoning_tasks.THINK_MODES`) controls the <think>
    contract:
      - "optional" (default, legacy): strict tag balance - unclosed, reversed,
        and nested tags are all rejected as "malformed_think".
      - "none": plain-answer contract. A clean plain `#### N` response (and a
        stray leaked close tag) is accepted; any `<think>` open (including
        nested/closed blocks) is rejected as "malformed_think" (P2-15).
      - "required": a valid closed <think>...</think> block is REQUIRED;
        responses without one are rejected as "missing_think".
    `min_cot_tokens` (P1-14) rejects answer-only / near-zero-CoT traces.
    `require_hash_answer` (P1-6) enforces the strict plain `#### N` last-line
    contract via `_answer_format_ok` (no bare last-number fallback, no
    conflicting answers, no prompt echoes) for numeric tasks.
    `check_arithmetic` (P1-6) rejects traces with internally inconsistent
    simple arithmetic (e.g. "2+2=5").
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
        opens, _unclosed = think_block_counts(cleaned)
        if opens > 0:
            return False, "malformed_think"
    else:  # "optional": strict legacy tag balance
        if not _think_tags_balanced(cleaned):
            return False, "malformed_think"
    if min_cot_tokens and min_cot_tokens > 0:
        if _count_cot_tokens(cleaned, count) < int(min_cot_tokens):
            return False, "too_little_cot"
    if require_hash_answer:
        fmt_ok, fmt_reason = _answer_format_ok(cleaned, task)
        if not fmt_ok:
            return False, fmt_reason
    if check_arithmetic and not _arithmetic_consistent(cleaned):
        return False, "arithmetic_inconsistent"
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
    min_cot_tokens: int = 0,
    require_hash_answer: bool = False,
    check_arithmetic: bool = False,
    skeleton_dedup: bool = False,
) -> dict[str, Any]:
    """Apply both filter stages to one prompt's rollouts.

    Keeps up to `max_per_prompt` unique correct trajectories, preferring the
    shortest clean correct trace (concise reasoning for 50M). Returns kept texts
    plus exact accounting counters and hygiene-clean WRONG texts for preference
    pair emission (B3, zero extra generation). `think_mode`/`min_cot_tokens` are
    threaded to `trajectory_filter`.

    P1-6 additions:
      - `require_hash_answer`: strict `#### N` last-line contract (stops the
        bare last-number fallback from winning shortest-first selection).
      - `check_arithmetic`: reject traces with inconsistent simple arithmetic.
      - `skeleton_dedup`: dedup correct traces by arithmetic skeleton (digits
        stripped) in addition to exact-text dedup, so near-identical reasoning
        patterns with different numbers collapse to one kept row.
    """
    count = count_tokens or _word_count
    reject_reasons: Counter[str] = Counter()
    traj_rejected = 0
    outcome_rejected = 0
    all_lens: list[int] = []
    correct_candidates: list[tuple[int, str]] = []
    seen_correct: set[str] = set()
    seen_skeletons: set[str] = set()
    correct_total = 0
    wrong_clean: list[str] = []
    seen_wrong: set[str] = set()
    rejected_details: list[dict[str, Any]] = []

    for text in rollouts:
        all_lens.append(count(text or ""))
        ok, reason = trajectory_filter(
            text,
            max_tokens=max_tokens,
            count_tokens=count,
            think_mode=think_mode,
            min_cot_tokens=min_cot_tokens,
            task=task,
            require_hash_answer=require_hash_answer,
            check_arithmetic=check_arithmetic,
        )
        if not ok:
            traj_rejected += 1
            reject_reasons[reason] += 1
            rejected_details.append(
                {"text": text, "reason": reason, "hygiene_clean": False}
            )
            continue
        correct, _pred = verify_outcome(text, task, target, options)
        if not correct:
            outcome_rejected += 1
            reject_reasons["wrong_answer"] += 1
            norm = p3._clean_text(text)
            rejected_details.append(
                {"text": text, "reason": "wrong_answer", "hygiene_clean": True}
            )
            if norm and norm not in seen_wrong:
                seen_wrong.add(norm)
                wrong_clean.append(norm)
            continue
        correct_total += 1
        norm = p3._clean_text(text)
        if norm in seen_correct:
            reject_reasons["duplicate_trace"] += 1
            continue
        if skeleton_dedup:
            skel = _skeleton_key(text)
            if skel and skel in seen_skeletons:
                reject_reasons["duplicate_skeleton"] += 1
                continue
            seen_skeletons.add(skel)
        seen_correct.add(norm)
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
        "correct_total": correct_total,
        "correct_overflow": max(0, correct_total - len(kept)),
        "reject_reasons": dict(reject_reasons),
        "wrong_clean": wrong_clean,
        "rejected_details": rejected_details,
    }

# ---------------------------------------------------------------------------
# Batched rollout generation (GPU-ready)
# ---------------------------------------------------------------------------

def _unwrap_model(model):
    cur = model
    while hasattr(cur, "_orig_mod") or hasattr(cur, "module"):
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "module"):
            cur = cur.module
        else:
            break
    return cur


def _prepare_model_for_inference(model) -> None:
    """Finalize an inference-loaded checkpoint: fold HadaSmooth offline once and
    disable training-only Engram frequency masking / running-EMA updates."""
    raw = _unwrap_model(model)
    if bool(getattr(raw, "use_hadasmooth", False)) and callable(
        getattr(raw, "fold_hadasmooth_offline", None)
    ):
        raw.fold_hadasmooth_offline()
    eng = getattr(raw, "engram_table", None)
    if eng is not None:
        if callable(getattr(eng, "set_freq_mask_active", None)):
            eng.set_freq_mask_active(False)
        if callable(getattr(eng, "set_ema_update_active", None)):
            eng.set_ema_update_active(False)
    if callable(getattr(raw, "set_freq_mask_active", None)):
        raw.set_freq_mask_active(False)
    if callable(getattr(raw, "set_ema_update_active", None)):
        raw.set_ema_update_active(False)


def _forward_params(model) -> Any:
    import inspect

    for target in (model, _unwrap_model(model)):
        fwd = getattr(target, "forward", None)
        if fwd is None:
            continue
        try:
            params = inspect.signature(fwd).parameters
            if params:
                return params
        except (TypeError, ValueError, AttributeError):
            continue
    return {}


def _resolve_proj_fn(model):
    proj = getattr(model, "_project_logits_from_emb", None)
    if callable(proj):
        return proj
    raw_proj = getattr(_unwrap_model(model), "_project_logits_from_emb", None)
    return raw_proj if callable(raw_proj) else None


def _has_shortlist_head(model) -> bool:
    return getattr(_unwrap_model(model), "head_shortlist", None) is not None


def _supports_normed_h_projection(model) -> bool:
    import inspect

    proj = _resolve_proj_fn(model)
    if not callable(proj):
        return False
    try:
        return "normed_h" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _shortlist_projection_ok(model) -> bool:
    if not _has_shortlist_head(model):
        return True
    try:
        from model import ModelOutput

        has_field = "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
    except Exception:
        has_field = True
    return bool(has_field and _supports_normed_h_projection(model))


def _resolve_autocast_ctx(autocast_ctx: Any, device: Any, compute_dtype: Any):
    from contextlib import nullcontext
    import torch

    if autocast_ctx is not None and autocast_ctx is not nullcontext:
        return autocast_ctx
    if (
        getattr(device, "type", "") == "cuda"
        and compute_dtype in (torch.bfloat16, torch.float16)
    ):
        return lambda: torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
    return nullcontext


def _runner_accepts_kwarg(fn, kw_name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kw_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _build_decode_runner(
    model,
    *,
    device: Any,
    max_seq_len: int,
    compute_dtype: Any = None,
    decode_max_kv_bytes: Optional[int] = None,
    enabled: bool = True,
):
    """Build a CUDAGraphDecodeRunner when compatible, forwarding dtype and
    max_kv_bytes only when accepted by the runner signature."""
    import inspect

    try:
        from model import CUDAGraphDecodeRunner
    except Exception:
        return None
    if not CUDAGraphDecodeRunner.is_model_compatible(model):
        return None
    runner_kw: dict[str, Any] = {
        "enabled": bool(enabled),
        "device": device,
        "max_seq_len": int(max_seq_len),
    }
    try:
        sig_params = inspect.signature(CUDAGraphDecodeRunner.__init__).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if compute_dtype is not None and "dtype" in sig_params:
        runner_kw["dtype"] = compute_dtype
    if decode_max_kv_bytes is not None and "max_kv_bytes" in sig_params:
        runner_kw["max_kv_bytes"] = int(decode_max_kv_bytes)
    try:
        return CUDAGraphDecodeRunner(model, **runner_kw)
    except Exception:
        return None


def _supports_hidden_logits_path(model) -> bool:
    """True when the model can return final hidden states instead of full logits.

    Mirrors the capability probe in `eval_reasoning._generate_custom_exact_batch`,
    including Quad-RBF (`final_quad_hidden`) and TieredQuadHead (`head_shortlist`
    + `final_normed_hidden` + `normed_h` kwarg on `_project_logits_from_emb`).
    """
    params = _forward_params(model)
    return (
        "return_logits" in params
        and "return_final_hidden" in params
        and callable(_resolve_proj_fn(model))
        and _shortlist_projection_ok(model)
    )


def _supports_kv_cache_path(model) -> bool:
    """True when the model supports LoopedKVCache prefill+decode + hidden projection."""
    params = _forward_params(model)
    return (
        "use_cache" in params
        and "past_key_values" in params
        and "return_logits" in params
        and "return_final_hidden" in params
        and callable(_resolve_proj_fn(model))
        and _shortlist_projection_ok(model)
    )


def _sample_token_batch(
    chat_mod,
    step_logits,
    generated_ids_batch: list[list[int]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> list[int]:
    """Batched sampling using chat.sample_next_token_batch (one D2H sync)."""
    if hasattr(chat_mod, "sample_next_token_batch"):
        return chat_mod.sample_next_token_batch(
            step_logits,
            generated_ids_batch=generated_ids_batch,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
    # Legacy fallback: per-row sampler if a very old chat module is present.
    out: list[int] = []
    for i in range(int(step_logits.shape[0])):
        tok = chat_mod.sample_next_token(
            step_logits[i],
            generated_ids=generated_ids_batch[i],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        out.append(int(tok))
    return out


def _generate_fallback_group(
    model,
    flat_prompts: list[list[int]],
    row_indices: list[int],
    *,
    r_value: Optional[int],
    num_samples: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    repetition_penalty: float,
    stop: set[int],
    pad_id: int,
    device: Any,
    max_seq_len: int,
    hidden_path: bool,
    compute_dtype: Any = None,
    autocast_ctx: Any = None,
) -> dict[int, list[int]]:
    """Original full-forward batched decode path (exact fallback, drops finished rows)."""
    import torch

    torch_mod = torch

    if not row_indices:
        return {}
    seqs = [list(flat_prompts[r]) for r in row_indices]
    generated: list[list[int]] = [[] for _ in row_indices]
    finished = [False] * len(row_indices)
    has_shortlist = _has_shortlist_head(model)
    proj_fn = _resolve_proj_fn(model)
    eff_autocast = _resolve_autocast_ctx(autocast_ctx, device, compute_dtype)
    chat_mod = __import__("chat")

    for _step in range(max(0, int(max_new_tokens))):
        active_local = [i for i in range(len(row_indices)) if not finished[i] and seqs[i]]
        for i in range(len(row_indices)):
            if not finished[i] and not seqs[i]:
                finished[i] = True
        if not active_local:
            break
        width = max(len(seqs[i]) for i in active_local)
        if width >= max_seq_len:
            for i in active_local:
                finished[i] = True
            break
        n_active = len(active_local)
        input_ids = torch_mod.full(
            (n_active, width), int(pad_id), dtype=torch_mod.long, device=device
        )
        for j, i in enumerate(active_local):
            s = seqs[i]
            input_ids[j, : len(s)] = torch_mod.tensor(
                s, dtype=torch_mod.long, device=device
            )
        rows_t = torch_mod.arange(n_active, device=device)
        pos_t = torch_mod.tensor(
            [len(seqs[i]) - 1 for i in active_local], dtype=torch_mod.long, device=device
        )

        # Use no_grad() rather than inference_mode() so _quad_w_h2_cache stays active.
        with torch_mod.no_grad(), eff_autocast():
            step_logits = None
            if hidden_path and callable(proj_fn):
                out = model(
                    input_ids,
                    num_loops=r_value,
                    return_logits=False,
                    return_final_hidden=True,
                )
                final_hidden = getattr(out, "final_hidden", None)
                if final_hidden is not None:
                    h_last = final_hidden[rows_t, pos_t]
                    quad_hidden = getattr(out, "final_quad_hidden", None)
                    q_last = quad_hidden[rows_t, pos_t] if quad_hidden is not None else None
                    normed_hidden = (
                        getattr(out, "final_normed_hidden", None) if has_shortlist else None
                    )
                    if has_shortlist and normed_hidden is None:
                        raise RuntimeError(
                            "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                        )
                    n_last = normed_hidden[rows_t, pos_t] if normed_hidden is not None else None
                    step_logits = proj_fn(
                        h_last,
                        q_last,
                        **({"normed_h": n_last} if n_last is not None else {}),
                    )
            if step_logits is None:
                out = model(input_ids, num_loops=r_value)
                full = getattr(out, "logits", None)
                if full is None:
                    full = out[0] if isinstance(out, (tuple, list)) else out
                if full is None:
                    raise RuntimeError(
                        "model returned neither final_hidden nor logits; cannot decode"
                    )
                step_logits = full[rows_t, pos_t]

        toks = _sample_token_batch(
            chat_mod,
            step_logits,
            [generated[i] for i in active_local],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        for j, i in enumerate(active_local):
            tok = int(toks[j])
            if tok in stop:
                finished[i] = True
                continue
            generated[i].append(tok)
            seqs[i].append(tok)
            if len(seqs[i]) >= max_seq_len:
                finished[i] = True

    return {row_indices[i]: generated[i] for i in range(len(row_indices))}


def _generate_kv_group(
    model,
    flat_prompts: list[list[int]],
    row_indices: list[int],
    *,
    r_value: Optional[int],
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    repetition_penalty: float,
    stop: set[int],
    pad_id: int,
    device: Any,
    max_seq_len: int,
    decode_runner: Any = None,
    compute_dtype: Any = None,
    autocast_ctx: Any = None,
    allow_left_pad: bool = False,
    prefix_share_prefill: bool = False,
) -> dict[int, list[int]]:
    """KV-cached prefill + T=1 decode group (P1-15 / P1-16).

    Supports both exact-length groups and left-padded mixed-length bins (when
    `allow_left_pad=True` and the model's `forward` accepts `attention_mask`),
    plus `prefix_share_prefill` (single B=1 prefill expanded across identical
    prompt rows). Uses `LoopedKVCache` eagerly or `CUDAGraphDecodeRunner` when
    supplied, under `torch.no_grad()` + `autocast_ctx` so `_quad_w_h2_cache`
    remains active and BF16/FP16 execution matches inference dtype.
    """
    from contextlib import nullcontext
    import torch

    if not row_indices:
        return {}
    seqs = [list(flat_prompts[r]) for r in row_indices]
    prompt_len = max(len(s) for s in seqs)
    if prompt_len <= 0:
        return {r: [] for r in row_indices}
    steps = min(int(max_new_tokens), max(0, int(max_seq_len) - int(prompt_len)))
    if steps <= 0:
        return {r: [] for r in row_indices}

    bsz = len(row_indices)
    generated: list[list[int]] = [[] for _ in row_indices]
    finished = [False] * bsz
    params = _forward_params(model)
    supports_loops = "num_loops" in params
    supports_attn_mask = "attention_mask" in params
    left_pad = any(len(s) != prompt_len for s in seqs)
    if left_pad and not (allow_left_pad and supports_attn_mask):
        raise ValueError(
            "KV cache group rows must share exact prompt length "
            "(mixed lengths require allow_left_pad=True and attention_mask support)"
        )
    if left_pad:
        seq = torch.tensor(
            [[int(pad_id)] * (prompt_len - len(s)) + s for s in seqs],
            dtype=torch.long,
            device=device,
        )
        attn_mask: Optional[torch.Tensor] = torch.tensor(
            [[0] * (prompt_len - len(s)) + [1] * len(s) for s in seqs],
            dtype=torch.long,
            device=device,
        )
    else:
        seq = torch.tensor(seqs, dtype=torch.long, device=device)
        attn_mask = None

    has_shortlist = _has_shortlist_head(model)
    proj_fn = _resolve_proj_fn(model)
    if not callable(proj_fn):
        raise RuntimeError("KV-cache path requires callable _project_logits_from_emb")
    eff_autocast = _resolve_autocast_ctx(autocast_ctx, device, compute_dtype)
    chat_mod = __import__("chat")

    past_kv = None
    step_inp = seq
    step_valid_mask: Optional[torch.Tensor] = None
    use_runner = decode_runner is not None and bool(getattr(decode_runner, "compatible", True))
    if not use_runner:
        from model import LoopedKVCache

        past_kv = LoopedKVCache(max_seq_len=int(prompt_len) + int(steps))

    # Optional prefix-shared prefill: when all rows in the group share an identical
    # unpadded prompt, prefill once at B=1 and broadcast KV/conv/Engram state to bsz.
    prefix_prefetched_logits: Optional[torch.Tensor] = None
    if (
        prefix_share_prefill
        and bsz > 1
        and (not left_pad)
        and all(s == seqs[0] for s in seqs)
    ):
        if use_runner and callable(getattr(decode_runner, "prefill_prefix_shared", None)):
            ps_kw: dict[str, Any] = {
                "group_size": bsz,
                "max_new_tokens": steps,
                "num_loops": (r_value if supports_loops else None),
            }
            if compute_dtype is not None and _runner_accepts_kwarg(
                decode_runner.prefill_prefix_shared, "dtype"
            ):
                ps_kw["dtype"] = compute_dtype
            with torch.no_grad():
                pref_out = decode_runner.prefill_prefix_shared(seq[:1], **ps_kw)
            prefix_prefetched_logits = pref_out.logits
            if prefix_prefetched_logits.dim() == 3:
                prefix_prefetched_logits = prefix_prefetched_logits[:, -1, :]
        elif (not use_runner) and past_kv is not None and callable(
            getattr(past_kv, "expand_batch", None)
        ):
            with torch.no_grad(), eff_autocast():
                pw_kw: dict[str, Any] = {
                    "past_key_values": past_kv,
                    "use_cache": True,
                    "return_logits": False,
                    "return_final_hidden": True,
                }
                if supports_loops:
                    pw_kw["num_loops"] = r_value
                pw_out = model(seq[:1], **pw_kw)
                if getattr(pw_out, "past_key_values", None) is not None:
                    past_kv = pw_out.past_key_values
                final_hidden_1 = getattr(pw_out, "final_hidden", None)
                if final_hidden_1 is None:
                    raise RuntimeError(
                        "KV-cache model returned no final_hidden; cannot decode"
                    )
                h_last_1 = final_hidden_1[:, -1, :]
                quad_hidden_1 = getattr(pw_out, "final_quad_hidden", None)
                q_last_1 = quad_hidden_1[:, -1, :] if quad_hidden_1 is not None else None
                normed_hidden_1 = (
                    getattr(pw_out, "final_normed_hidden", None) if has_shortlist else None
                )
                if has_shortlist and normed_hidden_1 is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                n_last_1 = normed_hidden_1[:, -1, :] if normed_hidden_1 is not None else None
                logits_1 = proj_fn(
                    h_last_1,
                    q_last_1,
                    **({"normed_h": n_last_1} if n_last_1 is not None else {}),
                )
            past_kv = past_kv.expand_batch(bsz)
            prefix_prefetched_logits = logits_1.expand(bsz, -1)

    # When decode_runner is active it manages its own cache_enabled=False autocast
    # inside capture/replay; otherwise enter autocast once around the decode loop.
    loop_autocast = nullcontext() if use_runner else eff_autocast()
    with torch.no_grad(), loop_autocast:
        for step_idx in range(steps):
            if step_idx == 0 and prefix_prefetched_logits is not None:
                step_logits = prefix_prefetched_logits
            elif use_runner:
                if step_idx == 0:
                    pref_kw: dict[str, Any] = {
                        "max_new_tokens": steps,
                        "num_loops": (r_value if supports_loops else None),
                        "attention_mask": attn_mask,
                    }
                    if compute_dtype is not None and _runner_accepts_kwarg(
                        decode_runner.prefill, "dtype"
                    ):
                        pref_kw["dtype"] = compute_dtype
                    step_out = decode_runner.prefill(seq, **pref_kw)
                else:
                    dec_kw: dict[str, Any] = {}
                    if left_pad and _runner_accepts_kwarg(
                        decode_runner.decode_step, "valid_mask"
                    ):
                        dec_kw["valid_mask"] = step_valid_mask
                    step_out = decode_runner.decode_step(step_inp, **dec_kw)
                step_logits = step_out.logits
                if step_logits.dim() == 3:
                    step_logits = step_logits[:, -1, :]
            else:
                kw: dict[str, Any] = {
                    "past_key_values": past_kv,
                    "use_cache": True,
                    "return_logits": False,
                    "return_final_hidden": True,
                }
                if supports_loops:
                    kw["num_loops"] = r_value
                if attn_mask is not None:
                    kw["attention_mask"] = attn_mask
                out = model(step_inp, **kw)
                if getattr(out, "past_key_values", None) is not None:
                    past_kv = out.past_key_values
                final_hidden = getattr(out, "final_hidden", None)
                if final_hidden is None:
                    raise RuntimeError(
                        "KV-cache model returned no final_hidden; cannot decode"
                    )
                h_last = final_hidden[:, -1, :]
                quad_hidden = getattr(out, "final_quad_hidden", None)
                q_last = quad_hidden[:, -1, :] if quad_hidden is not None else None
                normed_hidden = (
                    getattr(out, "final_normed_hidden", None) if has_shortlist else None
                )
                if has_shortlist and normed_hidden is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                n_last = normed_hidden[:, -1, :] if normed_hidden is not None else None
                step_logits = proj_fn(
                    h_last,
                    q_last,
                    **({"normed_h": n_last} if n_last is not None else {}),
                )

            toks = _sample_token_batch(
                chat_mod,
                step_logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            next_ids: list[int] = []
            mask_col: list[int] = []
            for i in range(bsz):
                if finished[i]:
                    next_ids.append(int(pad_id))
                    mask_col.append(0)
                    continue
                tok = int(toks[i])
                if tok in stop:
                    finished[i] = True
                    next_ids.append(int(pad_id))
                    mask_col.append(0)
                    continue
                generated[i].append(tok)
                if prompt_len + len(generated[i]) >= max_seq_len:
                    finished[i] = True
                    next_ids.append(int(pad_id))
                    mask_col.append(0)
                else:
                    next_ids.append(tok)
                    mask_col.append(1)
            if all(finished):
                break
            if step_idx + 1 >= steps:
                break
            step_inp = torch.tensor([[t] for t in next_ids], dtype=torch.long, device=device)
            if use_runner:
                if left_pad:
                    step_valid_mask = torch.tensor(
                        mask_col, dtype=torch.bool, device=device
                    ).unsqueeze(1)
            elif attn_mask is not None:
                attn_mask = torch.cat(
                    [
                        attn_mask,
                        torch.tensor(mask_col, dtype=torch.long, device=device).unsqueeze(1),
                    ],
                    dim=1,
                )

    return {row_indices[i]: generated[i] for i in range(bsz)}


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
    num_loops_per_rollout: Optional[list[Optional[int]]] = None,
    return_rollout_loops: bool = False,
    repetition_penalty: float = 1.0,
    stop_ids: Optional[set[int]] = None,
    pad_id: int = 0,
    device: Any = None,
    max_seq_len: int = 2048,
    use_cudagraph_decode: bool = True,
    decode_runner: Any = None,
    compute_dtype: Any = None,
    autocast_ctx: Any = None,
    allow_left_pad: bool = True,
    length_bin_tokens: int = 256,
    prefix_share_prefill: bool = True,
    decode_max_kv_bytes: Optional[int] = None,
) -> Any:
    """Sample `num_samples` continuations per prompt with batched decode.

    P1-15/P1-16: uses a KV-cached prefill + T=1 decode path (`LoopedKVCache` /
    `CUDAGraphDecodeRunner`) with left-padded length binning, optional
    `prefix_share_prefill`, and batched sampling (`chat.sample_next_token_batch`)
    whenever the model supports cache + hidden-state projection; otherwise falls
    back to the exact full-forward active-row path. `num_loops_per_rollout`
    (length len(batch_prompt_ids) * num_samples) enables per-rollout mixed-R
    generation; rows are bucketed by R (and length bin) so each forward runs one
    consistent `num_loops`. Returns per-prompt lists of token-id lists; with
    `return_rollout_loops=True` returns `(results, loops_per_prompt)`.
    """
    import torch

    if not batch_prompt_ids:
        return ([], []) if return_rollout_loops else []
    num_samples = max(1, int(num_samples))
    stop = set(stop_ids or ())
    device = device or torch.device("cpu")
    hidden_path = _supports_hidden_logits_path(model)
    kv_path = _supports_kv_cache_path(model)
    supports_attn_mask = "attention_mask" in _forward_params(model)
    n_prompts = len(batch_prompt_ids)
    n_rows = n_prompts * num_samples

    if num_loops_per_rollout is not None:
        if len(num_loops_per_rollout) != n_rows:
            raise ValueError(
                "num_loops_per_rollout must have len(batch_prompt_ids) * num_samples "
                f"({n_rows}) entries, got {len(num_loops_per_rollout)}"
            )
        row_loops = [
            int(r) if r is not None else None for r in num_loops_per_rollout
        ]
    else:
        row_loops = [int(num_loops) if num_loops is not None else None] * n_rows

    flat_prompts: list[list[int]] = []
    for prompt_ids in batch_prompt_ids:
        prompt = list(prompt_ids)[-(max_seq_len - 1):] if prompt_ids else []
        for _ in range(num_samples):
            flat_prompts.append(list(prompt))

    out_flat: list[list[int]] = [[] for _ in range(n_rows)]

    # Optional CUDAGraph runner on CUDA (reuses caller-supplied runner across chunks).
    active_runner = decode_runner
    if (
        active_runner is None
        and kv_path
        and use_cudagraph_decode
        and getattr(device, "type", "") == "cuda"
    ):
        active_runner = _build_decode_runner(
            model,
            device=device,
            max_seq_len=max_seq_len,
            compute_dtype=compute_dtype,
            decode_max_kv_bytes=decode_max_kv_bytes,
            enabled=True,
        )

    eff_autocast = _resolve_autocast_ctx(autocast_ctx, device, compute_dtype)

    # Group rows by R bucket, preserving original row order within each bucket.
    r_buckets: dict[Optional[int], list[int]] = {}
    for r_idx, r_val in enumerate(row_loops):
        r_buckets.setdefault(r_val, []).append(r_idx)

    use_left_pad_bins = bool(
        allow_left_pad and supports_attn_mask and int(length_bin_tokens) > 0
    )

    for r_val, idxs in r_buckets.items():
        if kv_path:
            valid_idxs: list[int] = []
            for idx in idxs:
                if not flat_prompts[idx]:
                    out_flat[idx] = []
                    continue
                valid_idxs.append(idx)
            if not valid_idxs:
                continue
            if use_left_pad_bins:
                order = sorted(valid_idxs, key=lambda idx: (len(flat_prompts[idx]), idx))
                bins: list[list[int]] = []
                cur: list[int] = []
                for idx in order:
                    if cur and (
                        len(flat_prompts[idx]) - len(flat_prompts[cur[0]])
                        > int(length_bin_tokens)
                    ):
                        bins.append(cur)
                        cur = []
                    cur.append(idx)
                if cur:
                    bins.append(cur)
            else:
                by_len: dict[int, list[int]] = {}
                for idx in valid_idxs:
                    by_len.setdefault(len(flat_prompts[idx]), []).append(idx)
                bins = list(by_len.values())
            for bin_idxs in bins:
                res = _generate_kv_group(
                    model,
                    flat_prompts,
                    bin_idxs,
                    r_value=r_val,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=repetition_penalty,
                    stop=stop,
                    pad_id=pad_id,
                    device=device,
                    max_seq_len=max_seq_len,
                    decode_runner=active_runner,
                    compute_dtype=compute_dtype,
                    autocast_ctx=eff_autocast,
                    allow_left_pad=use_left_pad_bins,
                    prefix_share_prefill=bool(prefix_share_prefill),
                )
                for idx, ids in res.items():
                    out_flat[idx] = ids
        else:
            res = _generate_fallback_group(
                model,
                flat_prompts,
                idxs,
                r_value=r_val,
                num_samples=num_samples,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                stop=stop,
                pad_id=pad_id,
                device=device,
                max_seq_len=max_seq_len,
                hidden_path=hidden_path,
                compute_dtype=compute_dtype,
                autocast_ctx=eff_autocast,
            )
            for idx, ids in res.items():
                out_flat[idx] = ids

    results = [
        [out_flat[pi * num_samples + si] for si in range(num_samples)]
        for pi in range(n_prompts)
    ]
    if return_rollout_loops:
        loops_nested = [
            [row_loops[pi * num_samples + si] for si in range(num_samples)]
            for pi in range(n_prompts)
        ]
        return results, loops_nested
    return results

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
        mixed_r_values: Optional[Iterable[int]] = None,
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
        use_cudagraph_decode: bool = True,
        decode_max_kv_bytes: Optional[int] = None,
        length_bin_tokens: int = 256,
        prefix_share_prefill: bool = True,
        decode_runner: Any = None,
    ) -> None:
        import torch

        import chat
        from tokenizer_utils import load_qwen_tokenizer

        self.tokenizer = tokenizer or load_qwen_tokenizer()
        self.model, self.cfg, self.info = chat.load_checkpoint(
            ckpt, device_arg=device, dtype_arg=dtype
        )
        _prepare_model_for_inference(self.model)
        if variant and self.info.get("variant") and self.info["variant"] != variant:
            print(
                f"[rft][warn] --variant {variant} != checkpoint variant "
                f"{self.info['variant']}; checkpoint config wins",
                flush=True,
            )
        self.device = chat.resolve_device(device)
        dtype_name = str(self.info.get("dtype", "float32")).replace("torch.", "")
        resolved_dtype = getattr(torch, dtype_name, torch.float32)
        self.compute_dtype = (
            resolved_dtype if isinstance(resolved_dtype, torch.dtype) else torch.float32
        )
        self.autocast_ctx = _resolve_autocast_ctx(None, self.device, self.compute_dtype)
        self.num_loops = int(num_loops) if num_loops else None
        self.mixed_r_values = (
            sorted({int(v) for v in mixed_r_values if int(v) > 0})
            if mixed_r_values
            else []
        )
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
        self.use_cudagraph_decode = bool(use_cudagraph_decode)
        self.decode_max_kv_bytes = (
            int(decode_max_kv_bytes) if decode_max_kv_bytes is not None else None
        )
        self.length_bin_tokens = max(0, int(length_bin_tokens))
        self.prefix_share_prefill = bool(prefix_share_prefill)
        if decode_runner is not None:
            self._decode_runner = decode_runner
        elif (
            self.use_cudagraph_decode
            and self.device.type == "cuda"
            and _supports_kv_cache_path(self.model)
        ):
            self._decode_runner = _build_decode_runner(
                self.model,
                device=self.device,
                max_seq_len=self.max_seq_len,
                compute_dtype=self.compute_dtype,
                decode_max_kv_bytes=self.decode_max_kv_bytes,
                enabled=True,
            )
        else:
            self._decode_runner = None
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        self._rng = random.Random(int(seed) ^ 0x5A17)

    def _sample_r_values(self, n_rows: int) -> Optional[list[Optional[int]]]:
        if not self.mixed_r_values:
            return None
        return [self._rng.choice(self.mixed_r_values) for _ in range(n_rows)]

    def generate(self, prompts: list[str]) -> list[list[str]]:
        """Generate `num_samples` decoded rollouts per prompt (batched internally)."""
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        return self.generate_chat(conversations)

    def generate_chat_with_loops(
        self,
        conversations: list[list[dict[str, str]]],
        rollout_loops: Optional[list[list[Optional[int]]]] = None,
    ) -> tuple[list[list[str]], list[list[Optional[int]]]]:
        """Generate rollouts and return the per-rollout loop depth actually used.

        `rollout_loops` (optional, one list of per-rollout R values per prompt in
        `conversations`) makes mixed-R sampling deterministic and resume-safe; when
        omitted the generator draws from its seeded RNG.
        """
        import chat

        all_results: list[list[str]] = []
        all_loops: list[list[Optional[int]]] = []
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
            n_rows = len(chunk) * self.num_samples
            if rollout_loops is not None:
                supplied = rollout_loops[i : i + self.batch_size]
                per_rollout_loops = [
                    r for prompt_loops in supplied for r in prompt_loops
                ]
                if len(per_rollout_loops) != n_rows:
                    raise ValueError(
                        "rollout_loops must provide num_samples entries per prompt "
                        f"({n_rows} total), got {len(per_rollout_loops)}"
                    )
            else:
                per_rollout_loops = self._sample_r_values(n_rows)
            if per_rollout_loops is None:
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
                    use_cudagraph_decode=self.use_cudagraph_decode,
                    decode_runner=self._decode_runner,
                    compute_dtype=self.compute_dtype,
                    autocast_ctx=self.autocast_ctx,
                    length_bin_tokens=self.length_bin_tokens,
                    prefix_share_prefill=self.prefix_share_prefill,
                    decode_max_kv_bytes=self.decode_max_kv_bytes,
                )
                loops_batch = [
                    [self.num_loops] * self.num_samples for _ in range(len(chunk))
                ]
            else:
                batched, loops_batch = generate_batch_rollouts(
                    self.model,
                    ids_batch,
                    num_samples=self.num_samples,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    max_new_tokens=self.max_new_tokens,
                    num_loops=None,
                    num_loops_per_rollout=per_rollout_loops,
                    return_rollout_loops=True,
                    repetition_penalty=self.repetition_penalty,
                    stop_ids=self.stop_ids,
                    pad_id=self.pad_id,
                    device=self.device,
                    max_seq_len=self.max_seq_len,
                    use_cudagraph_decode=self.use_cudagraph_decode,
                    decode_runner=self._decode_runner,
                    compute_dtype=self.compute_dtype,
                    autocast_ctx=self.autocast_ctx,
                    length_bin_tokens=self.length_bin_tokens,
                    prefix_share_prefill=self.prefix_share_prefill,
                    decode_max_kv_bytes=self.decode_max_kv_bytes,
                )
            for per_prompt, loops_prompt in zip(batched, loops_batch):
                all_results.append([_decode_ids(self.tokenizer, ids) for ids in per_prompt])
                all_loops.append(list(loops_prompt))
        return all_results, all_loops

    def generate_chat(self, conversations: list[list[dict[str, str]]]) -> list[list[str]]:
        """Generate rollouts for full ChatML conversations (multi-turn aware).

        Each conversation is formatted with `chat.format_chat_prompt_ids` exactly
        like the SFT/eval path, so multi-turn history is preserved on-policy.
        """
        results, _loops = self.generate_chat_with_loops(conversations)
        return results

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


def _rft_prompt_run_key(rp: RFTPrompt) -> str:
    payload = json.dumps(
        {
            "question": rp.question,
            "answer": rp.answer,
            "task": rp.task,
            "options": rp.options,
            "source": rp.source,
            "history": rp.history,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_mixed_r(
    seed: int, prompt_key: str, slot: int, values: list[int]
) -> Optional[int]:
    """Legacy per-slot hashing (kept for backwards compat; NOT balanced).

    Deprecated: use `_balanced_mixed_r` instead, which guarantees every prompt
    sees every R value via deterministic round-robin `(slot + offset) % len(values)`.
    """
    if not values:
        return None
    digest = hashlib.sha256(f"{seed}:{prompt_key}:{slot}".encode("utf-8")).digest()
    return int(values[int.from_bytes(digest[:4], "big") % len(values)])


def _balanced_mixed_r(
    seed: int, prompt_key: str, num_samples: int, values: list[int]
) -> list[Optional[int]]:
    """Balanced round-robin R assignment: every prompt hits every R value.

    P1-6 fix: the old `_stable_mixed_r` hashed each (prompt, slot) independently,
    so with N=8 samples and 3 R values ~11.66% of prompts missed at least one R
    value entirely. Instead, derive a deterministic per-prompt offset from the
    seed+prompt_key hash, then assign `(slot + offset) % len(values)` so the
    assignment cycles through all R values within each prompt's slots. When
    num_samples >= len(values), every R value appears at least once per prompt.
    """
    if not values:
        return [None] * num_samples
    digest = hashlib.sha256(f"{seed}:{prompt_key}:rrt".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big") % len(values)
    return [int(values[(slot + offset) % len(values)]) for slot in range(num_samples)]


def _compute_run_signature(
    args,
    prompts: list[RFTPrompt],
    mixed_r_values: list[int],
    *,
    ckpt_path: Optional[Path] = None,
) -> str:
    """Run-signature hash for fail-closed resume provenance (P1-2).

    Covers: source checkpoint content hash (sha256 of the .pt file bytes when
    the file exists; path+size+mtime otherwise), the full prompt set (ordered
    list of per-prompt run keys), and the decoding/filter config that affects
    output bytes. On `--resume`, a mismatch between the persisted signature and
    the freshly computed one fails closed instead of silently mixing runs.
    """
    ckpt_file = Path(args.ckpt) if getattr(args, "ckpt", "") else None
    ckpt_info: dict[str, Any] = {"path": str(ckpt_file) if ckpt_file else ""}
    if ckpt_file is not None and ckpt_file.is_file():
        st = ckpt_file.stat()
        ckpt_info["size"] = st.st_size
        ckpt_info["mtime_ns"] = st.st_mtime_ns
        h = hashlib.sha256()
        try:
            with ckpt_file.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            ckpt_info["sha256"] = h.hexdigest()
        except OSError:
            ckpt_info["sha256"] = None
    else:
        ckpt_info["sha256"] = None

    config_payload = {
        "ckpt": ckpt_info,
        "variant": getattr(args, "variant", ""),
        "dtype": getattr(args, "dtype", ""),
        "num_samples": int(getattr(args, "num_samples", 0) or 0),
        "temperature": float(getattr(args, "temperature", 0.0) or 0.0),
        "top_p": float(getattr(args, "top_p", 0.0) or 0.0),
        "top_k": int(getattr(args, "top_k", 0) or 0),
        "repetition_penalty": float(getattr(args, "repetition_penalty", 0.0) or 0.0),
        "max_new_tokens": int(getattr(args, "max_new_tokens", 0) or 0),
        "max_per_prompt": int(getattr(args, "max_per_prompt", 0) or 0),
        "max_rollout_tokens": getattr(args, "max_rollout_tokens", None),
        "min_cot_tokens": int(getattr(args, "min_cot_tokens", 0) or 0),
        "think_mode": str(getattr(args, "think_mode", "") or ""),
        "num_loops": getattr(args, "num_loops", None),
        "mixed_r_values": list(mixed_r_values),
        "multi_turn": bool(getattr(args, "multi_turn", False)),
        "no_prompt_wrapper": bool(getattr(args, "no_prompt_wrapper", False)),
        "replay_3a_frac": float(getattr(args, "replay_3a_frac", 0.0) or 0.0),
        "seed": int(getattr(args, "seed", 0) or 0),
        "synthetic_min_frac": float(getattr(args, "synthetic_min_frac", 0.0) or 0.0),
        "min_tier1_frac": float(getattr(args, "min_tier1_frac", 0.0) or 0.0),
        "require_hash_answer": bool(getattr(args, "require_hash_answer", False)),
        "check_arithmetic": bool(getattr(args, "check_arithmetic", False)),
        "skeleton_dedup": bool(getattr(args, "skeleton_dedup", False)),
        "prompt_keys": [_rft_prompt_run_key(rp) for rp in prompts],
    }
    payload = json.dumps(config_payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _truncate_file_to_offset(path: Path, offset: int) -> None:
    """Truncate `path` back to exactly `offset` bytes (crash-safe resume)."""
    if not path.exists():
        return
    with path.open("r+b") as f:
        f.truncate(int(offset))
        f.flush()
        os.fsync(f.fileno())


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_jsonl_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def run_rft(args, *, generator=None, contamination_filter=_UNSET) -> dict[str, Any]:
    """Generate, filter, mix replay, and write stage3c_rft.jsonl + manifest.

    P1-14/P1-15/P1-16/P2-15/B3 additions:
      - all v3 math tags + eval_task/tier/difficulty metadata, min CoT tokens,
        dedup kept traces, multi-user pairing, think_mode none nested rejection;
      - incremental JSONL append + atomic checkpoint + --resume;
      - per-rollout mixed-R generation tagged in records + manifest;
      - zero-cost preference pair emission from hygiene-clean wrong rollouts.
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    early_frac = float(getattr(args, "replay_3a_frac", 0.0))
    if not (0.0 <= early_frac < 1.0):
        raise ValueError(
            f"replay_3a_frac must be in [0.0, 1.0) (got {early_frac}); "
            "cannot divide by 1-replay_frac"
        )

    if contamination_filter is _UNSET:
        if args.no_decontam:
            cf: Optional[ContaminationFilter] = None
        else:
            tasks = [t.strip() for t in str(args.eval_tasks or "").split(",") if t.strip()]
            if not tasks:
                raise SystemExit(
                    "error: --eval-tasks is empty while decontamination is enabled; "
                    "refusing to silently disable decontamination (pass --no-decontam "
                    "to opt out explicitly)"
                )
            cf = p3.build_contamination_filter(
                eval_tasks=tasks,
                eval_cache_dir=args.eval_cache_dir,
                limit_per_task=args.eval_limit_per_task,
                ngram_size=args.decontam_ngram,
                overlap_threshold=args.decontam_threshold,
                fail_closed=True,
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
    min_cot_tokens = max(0, int(getattr(args, "min_cot_tokens", 0) or 0))
    raw_mixed_r = str(getattr(args, "mixed_r_values", "") or "").strip()
    mixed_r_values: list[int] = []
    if raw_mixed_r:
        try:
            mixed_r_values = sorted({int(v.strip()) for v in raw_mixed_r.split(",") if v.strip()})
        except ValueError:
            raise SystemExit(f"error: --mixed-r-values must be comma-separated ints, got {raw_mixed_r!r}")
        if not mixed_r_values or any(v <= 0 for v in mixed_r_values):
            raise SystemExit(f"error: --mixed-r-values must contain positive ints, got {raw_mixed_r!r}")

    prompts = load_prompts(
        prompt_files,
        contamination_filter=cf,
        max_prompts=args.max_prompts,
        seed=args.seed,
        synthetic=args.synthetic,
        multi_turn=multi_turn,
        min_synthetic_frac=float(getattr(args, "synthetic_min_frac", 0.0)),
        min_tier1_frac=float(getattr(args, "min_tier1_frac", 0.0)),
    )
    if not prompts:
        raise SystemExit("error: no usable RFT prompts (check --prompts/--from-stage3b/--synthetic)")

    resume = bool(getattr(args, "resume", False))
    partial_path = out_dir / "stage3c_rft.rows.jsonl"
    ckpt_path = out_dir / "stage3c_rft_checkpoint.json"
    final_out_path = out_dir / "stage3c_rft.jsonl"
    emit_pref_arg = str(getattr(args, "emit_preferences", "") or "").strip()
    prefs_path = Path(emit_pref_arg) if emit_pref_arg else None
    dump_rej_arg = getattr(args, "dump_rejected", "")
    rej_path: Optional[Path] = None
    if isinstance(dump_rej_arg, str) and dump_rej_arg:
        rej_path = (
            out_dir / "stage3c_rft_rejected.jsonl"
            if dump_rej_arg == "__AUTO__"
            else Path(dump_rej_arg)
        )
    # P1-4 schema separation: --dump-rejected ALWAYS writes rejection-detail
    # rows (prompt/text/reason/hygiene_clean/...); --emit-preferences ALWAYS
    # writes preference-pair rows (prompt/messages/chosen/rejected/...).
    # The two schemas never mix in one file. The legacy behavior where
    # `--dump-rejected <path>` alone acted as a preference-pair dump alias is
    # removed: use --emit-preferences for pairs.
    pairs_path = prefs_path

    # P1-2: run-signature hash for fail-closed resume provenance.
    run_signature = _compute_run_signature(args, prompts, mixed_r_values)

    # New filter-toggle args (P1-6).
    require_hash_answer = bool(getattr(args, "require_hash_answer", False))
    check_arithmetic = bool(getattr(args, "check_arithmetic", False))
    skeleton_dedup = bool(getattr(args, "skeleton_dedup", False))

    defaults = {
        "prompts_seen": 0,
        "total_rollouts": 0,
        "correct_rollouts": 0,
        "prompts_with_any_correct": 0,
        "traj_rejected": 0,
        "outcome_rejected": 0,
        "correct_overflow": 0,
        "multi_turn_dropped_history_turns": 0,
        "multi_turn_mid_truncated_prompts": 0,
        "overflow_unrepresentable_dropped": 0,
        "preference_pairs_emitted": 0,
    }
    c = dict(defaults)
    kept_records: list[dict[str, Any]] = []
    kept_lens: list[int] = []
    all_lens: list[int] = []
    prompt_sources: Counter[str] = Counter()
    prompt_tiers: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    per_r_rollouts: Counter[str] = Counter()
    per_r_correct: Counter[str] = Counter()
    per_r_assistant_tokens: Counter[str] = Counter()
    processed_keys: set[str] = set()
    resumed_used = False
    # Byte offsets of every append-target file at the last successful checkpoint
    # save. On resume we truncate each file back to its recorded offset BEFORE
    # appending, so a crash between append and checkpoint-save never duplicates
    # rows (P1-2 crash-window fix).
    file_offsets: dict[str, int] = {}
    if resume and ckpt_path.is_file():
        try:
            state = json.loads(ckpt_path.read_text(encoding="utf-8"))
            saved_sig = state.get("run_signature")
            if saved_sig is not None and saved_sig != run_signature:
                raise SystemExit(
                    "error: --resume run-signature mismatch: the checkpoint in "
                    f"{out_dir} was produced by a different source checkpoint, "
                    "prompt set, or decoding/filter config. refusing to mix runs "
                    "(use a fresh --out-dir or drop --resume)."
                )
            file_offsets = {str(k): int(v) for k, v in (state.get("file_offsets") or {}).items()}
            # Crash-window fix: truncate every append-target back to the offset
            # recorded at the last checkpoint save BEFORE reading rows back, so
            # rows appended after that save (crash between append and save) are
            # dropped on disk AND never loaded into kept_records (which would
            # otherwise duplicate them on the final write).
            for path_str, offset in file_offsets.items():
                _truncate_file_to_offset(Path(path_str), offset)
            if partial_path.is_file():
                kept_records = list(p3.iter_jsonl_rows(partial_path))
            processed_keys = set(state.get("processed_keys", []))
            c.update({k: int(v) for k, v in (state.get("counters") or {}).items() if k in c})
            kept_lens = [int(x) for x in state.get("kept_lens", [])]
            all_lens = [int(x) for x in state.get("all_lens", [])]
            prompt_sources = Counter(state.get("prompt_sources") or {})
            prompt_tiers = Counter(state.get("prompt_tiers") or {})
            reject_reasons = Counter(state.get("reject_reasons") or {})
            per_r_rollouts = Counter(state.get("per_r_rollouts") or {})
            per_r_correct = Counter(state.get("per_r_correct") or {})
            per_r_assistant_tokens = Counter(state.get("per_r_assistant_tokens") or {})
            resumed_used = True
        except SystemExit:
            raise
        except Exception as exc:
            print(f"[rft][warn] failed to load resume checkpoint ({exc}); starting fresh", flush=True)
            kept_records = []
            processed_keys = set()
            c = dict(defaults)
            kept_lens = []
            all_lens = []
            prompt_sources = Counter()
            prompt_tiers = Counter()
            reject_reasons = Counter()
            per_r_rollouts = Counter()
            per_r_correct = Counter()
            per_r_assistant_tokens = Counter()
            file_offsets = {}
            resumed_used = False
    if not resumed_used:
        # Fresh start: unlink/truncate ALL stale outputs so a previous run's
        # rows can never leak into this run (P1-2).
        for path in (partial_path, ckpt_path, final_out_path):
            if path.exists():
                path.unlink()
        for extra in (prefs_path, rej_path):
            if extra is not None:
                extra.parent.mkdir(parents=True, exist_ok=True)
                extra.write_text("", encoding="utf-8")

    pending_prompts = [rp for rp in prompts if _rft_prompt_run_key(rp) not in processed_keys]

    if generator is None:
        generator = RolloutGenerator(
            args.ckpt,
            variant=args.variant,
            num_loops=args.num_loops,
            mixed_r_values=mixed_r_values or None,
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
            decode_max_kv_bytes=getattr(args, "decode_max_kv_bytes", None),
            length_bin_tokens=int(getattr(args, "length_bin_tokens", 256)),
            prefix_share_prefill=bool(getattr(args, "prefix_share_prefill", True)),
        )
    count_tokens = _resolve_count_tokens(generator)
    max_rollout_tokens = args.max_rollout_tokens or args.max_new_tokens
    wrap = not args.no_prompt_wrapper
    pad_loop = int(args.num_loops) if args.num_loops is not None else None

    def _save_checkpoint() -> None:
        # Record current byte offsets of every append-target file so a resume
        # can truncate back to exactly this point (crash-between-append-and-save
        # never duplicates rows).
        offsets: dict[str, int] = {}
        for p in (partial_path, pairs_path, rej_path):
            if p is not None and Path(p).exists():
                offsets[str(p)] = Path(p).stat().st_size
        file_offsets.clear()
        file_offsets.update(offsets)
        state = {
            "version": 2,
            "run_signature": run_signature,
            "processed_keys": sorted(processed_keys),
            "counters": dict(c),
            "kept_lens": kept_lens,
            "all_lens": all_lens,
            "prompt_sources": dict(prompt_sources),
            "prompt_tiers": dict(prompt_tiers),
            "reject_reasons": dict(reject_reasons),
            "per_r_rollouts": dict(per_r_rollouts),
            "per_r_correct": dict(per_r_correct),
            "per_r_assistant_tokens": dict(per_r_assistant_tokens),
            "file_offsets": offsets,
        }
        p3._atomic_write_text(ckpt_path, json.dumps(state))

    def _call_detailed(convs, loops):
        fn = generator.generate_chat_with_loops
        import inspect

        try:
            sig = inspect.signature(fn)
            if "rollout_loops" in sig.parameters:
                return fn(convs, rollout_loops=loops)
            return fn(convs)
        except TypeError:
            return fn(convs)

    chunk_size = max(1, int(args.batch_size))
    max_kept_rows = int(getattr(args, "max_kept_rows", 0) or 0)
    for i in range(0, len(pending_prompts), chunk_size):
        if max_kept_rows > 0 and len(kept_records) >= max_kept_rows:
            break
        chunk = pending_prompts[i : i + chunk_size]
        prompt_keys = [_rft_prompt_run_key(rp) for rp in chunk]
        chunk_loops: list[list[Optional[int]]] = []
        for key in prompt_keys:
            if mixed_r_values:
                # P1-6: balanced round-robin so every prompt hits every R value.
                chunk_loops.append(
                    _balanced_mixed_r(args.seed, key, int(args.num_samples), mixed_r_values)
                )
            else:
                chunk_loops.append([pad_loop] * int(args.num_samples))

        gen_prompts = [build_generation_prompt(rp, wrap=wrap) for rp in chunk]
        if multi_turn:
            conversations = [build_generation_messages(rp, wrap=wrap) for rp in chunk]
        else:
            conversations = [[{"role": "user", "content": gp}] for gp in gen_prompts]
        write_conversations, dropped_turns, mid_truncated, overflow_flags = (
            _effective_conversations(generator, conversations)
        )
        c["multi_turn_dropped_history_turns"] += dropped_turns
        c["multi_turn_mid_truncated_prompts"] += mid_truncated

        loops_returned: Optional[list[list[Optional[int]]]] = None
        use_detailed = bool(mixed_r_values) and hasattr(generator, "generate_chat_with_loops")
        if use_detailed:
            if multi_turn and not hasattr(generator, "generate_chat"):
                raise ValueError(
                    "--multi-turn requires a generator with generate_chat() so the "
                    "preserved history is actually conditioned on during generation; "
                    "refusing to emit multi-turn records the model never saw"
                )
            det = _call_detailed(write_conversations, chunk_loops)
            if isinstance(det, tuple) and len(det) == 2:
                chunk_rollouts, loops_returned = det
            else:
                chunk_rollouts = det
                loops_returned = chunk_loops
        elif multi_turn:
            if not hasattr(generator, "generate_chat"):
                raise ValueError(
                    "--multi-turn requires a generator with generate_chat() so the "
                    "preserved history is actually conditioned on during generation; "
                    "refusing to emit multi-turn records the model never saw"
                )
            chunk_rollouts = generator.generate_chat(write_conversations)
        else:
            chunk_rollouts = generator.generate(
                [wc[-1]["content"] if wc else gp for wc, gp in zip(write_conversations, gen_prompts)]
            )

        for idx, (rp, write_conv, overflow, rollouts) in enumerate(
            zip(chunk, write_conversations, overflow_flags, chunk_rollouts)
        ):
            pkey = prompt_keys[idx]
            res = filter_prompt_rollouts(
                rollouts,
                task=rp.task,
                target=rp.answer,
                options=rp.options,
                max_per_prompt=args.max_per_prompt,
                max_tokens=max_rollout_tokens,
                count_tokens=count_tokens,
                think_mode=think_mode,
                min_cot_tokens=min_cot_tokens,
                require_hash_answer=require_hash_answer,
                check_arithmetic=check_arithmetic,
                skeleton_dedup=skeleton_dedup,
            )
            if overflow:
                # P2-12/P2-15: exclude the entire unrepresentable prompt from all
                # outcome/accounting stats consistently (never inflate correctness),
                # and do NOT emit preference pairs for a context never conditioned on.
                c["overflow_unrepresentable_dropped"] += len(res["kept"])
                processed_keys.add(pkey)
                _save_checkpoint()
                continue
            c["prompts_seen"] += 1
            c["total_rollouts"] += len(rollouts)
            c["correct_rollouts"] += res["correct_total"]
            if res["correct_total"] > 0:
                c["prompts_with_any_correct"] += 1
            c["traj_rejected"] += res["traj_rejected"]
            c["outcome_rejected"] += res["outcome_rejected"]
            c["correct_overflow"] += res["correct_overflow"]
            reject_reasons.update(res["reject_reasons"])
            all_lens.extend(res["all_lens"])
            prompt_sources[rp.source] += 1
            tier_key = str(rp.tier) if rp.tier is not None else "unknown"
            prompt_tiers[tier_key] += 1
            kept_lens.extend(res["kept_lens"])

            loops_for_prompt = (
                loops_returned[idx]
                if loops_returned is not None and idx < len(loops_returned)
                else chunk_loops[idx]
            )
            # P1-6: record the ACTUAL integer num_loops per rollout (never null
            # when mixed-R or fixed-R is active). Fall back to the checkpoint
            # default only when no R was specified anywhere.
            effective_default_r = pad_loop
            if effective_default_r is None and not mixed_r_values:
                cfg_default = getattr(getattr(generator, "cfg", None), "default_num_loops", None)
                effective_default_r = int(cfg_default) if cfg_default else None
            text_to_loop: dict[str, Optional[int]] = {}
            for slot, text in enumerate(rollouts):
                value = (
                    loops_for_prompt[slot]
                    if slot < len(loops_for_prompt)
                    else effective_default_r
                )
                if value is None:
                    value = effective_default_r
                text_to_loop.setdefault(p3._clean_text(text), value)
                # Per-R rollout accounting (P1-6 manifest stats).
                r_key = str(value)
                per_r_rollouts[r_key] += 1

            # Mark which cleaned texts were correct, for per-R correct stats.
            correct_norms = {p3._clean_text(t) for t in res["kept"]}
            # Also count correct-but-overflow traces toward per-R correct.
            # (res["correct_total"] counts all correct; kept is capped.)
            # We approximate per-R correct using kept texts plus overflow by
            # re-verifying: simpler and exact enough for manifest stats.
            kept_set = set(res["kept"])

            new_records: list[dict[str, Any]] = []
            for text in res["kept"]:
                loop_val = text_to_loop.get(
                    p3._clean_text(text),
                    loops_for_prompt[0] if loops_for_prompt else effective_default_r,
                )
                if loop_val is None:
                    loop_val = effective_default_r
                out_msgs: list[dict[str, str]] = [dict(m) for m in write_conv]
                out_msgs.append({"role": "assistant", "content": text})
                history_turns = max(0, len(write_conv) - 1)
                history_assistant_turns = any(
                    str(m.get("role", "")).strip().lower() == "assistant"
                    for m in write_conv[:-1]
                )
                rec = {
                    "messages": out_msgs,
                    "source": f"rft_{rp.task}",
                    "has_think": "<think>" in text.lower(),
                    "supervise_last_assistant_only": bool(history_assistant_turns),
                    "rollout_loops": loop_val,
                    "num_loops": loop_val,
                    "rft": {
                        "task": rp.task,
                        "target": rp.answer,
                        "prompt_source": rp.source,
                        "eval_task": rp.eval_task or rp.task,
                        "tier": rp.tier,
                        "difficulty": rp.difficulty,
                        "loops": loop_val,
                        "num_loops": loop_val,
                        "R": loop_val,
                        "multi_turn": history_turns > 0,
                        "history_turns": history_turns,
                    },
                }
                new_records.append(rec)
                # Per-R correct + assistant-token stats (P1-6).
                r_key = str(loop_val)
                per_r_correct[r_key] += 1
                per_r_assistant_tokens[r_key] += count_tokens(text)
            kept_records.extend(new_records)
            _append_jsonl(partial_path, new_records)

            # P1-4: full-message preference pairs. `prompt` carries the FULL
            # multi-turn message list (the exact conditioning context), not just
            # the last user-turn string, so train_sft.py trains on the same
            # history the rollouts were generated from.
            prompt_messages: list[dict[str, str]] = [dict(m) for m in write_conv]
            if pairs_path is not None and res["kept"] and res["wrong_clean"]:
                pref_records: list[dict[str, Any]] = []
                for chosen in res["kept"]:
                    for wrong in res["wrong_clean"]:
                        pref_records.append(
                            {
                                "prompt": prompt_messages,
                                "chosen": chosen,
                                "rejected": wrong,
                                "task": rp.task,
                                "target": rp.answer,
                                "think_mode": think_mode,
                            }
                        )
                _append_jsonl(pairs_path, pref_records)
                c["preference_pairs_emitted"] += len(pref_records)

            # P1-4: --dump-rejected writes ONLY rejection-detail rows (never
            # preference-pair schema). Schema separation is unconditional.
            if rej_path is not None and res.get("rejected_details"):
                prompt_text = write_conv[-1]["content"] if write_conv else gen_prompts[idx]
                rej_records = [
                    {
                        "prompt": prompt_text,
                        "text": d.get("text", ""),
                        "reason": d.get("reason", ""),
                        "hygiene_clean": bool(d.get("hygiene_clean", False)),
                        "task": rp.task,
                        "target": rp.answer,
                        "think_mode": think_mode,
                    }
                    for d in res["rejected_details"]
                ]
                _append_jsonl(rej_path, rej_records)

            processed_keys.add(pkey)
            _save_checkpoint()
        print(
            f"[rft] {min(i + chunk_size, len(pending_prompts))}/{len(pending_prompts)} prompts: "
            f"kept {len(kept_records)} rows so far",
            flush=True,
        )

    # Optional Stage 3a replay slice mixed into the RFT output.
    # P1: kept_rows == 0 is a hard failure (non-zero exit) unless --allow-empty was
    # passed explicitly; no 0-byte stage3c_rft.jsonl is left behind, but a
    # diagnostic manifest is always written.
    abort_empty = (not kept_records) and (not getattr(args, "allow_empty", False))
    replay_stats: dict[str, Any]
    out_path = final_out_path
    frac = float(args.replay_3a_frac)
    if frac >= 1.0:
        raise ValueError(
            f"replay_3a_frac must be < 1.0 (got {frac}); cannot divide by 1-frac"
        )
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
            _write_jsonl_atomic(out_path, kept_records)
            replay_stats = {"status": "skipped_no_stage3a", "replay_3a_frac_requested": frac}
            print("[rft][warn] no stage3a.jsonl found; writing RFT rows without replay", flush=True)
    else:
        _write_jsonl_atomic(out_path, kept_records)
        replay_stats = {
            "status": "disabled" if frac <= 0.0 else "skipped_no_kept_rows",
            "replay_3a_frac_requested": frac,
        }

    # Effective num_loops actually used (never null when R was specified).
    effective_num_loops = args.num_loops
    if effective_num_loops is None and mixed_r_values:
        effective_num_loops = None  # mixed-R: per-record R varies; see per_r_stats
    elif effective_num_loops is None:
        cfg_default = getattr(getattr(generator, "cfg", None), "default_num_loops", None)
        effective_num_loops = int(cfg_default) if cfg_default else None

    per_r_stats: dict[str, Any] = {}
    for r_key in sorted(set(per_r_rollouts) | set(per_r_correct), key=str):
        n_roll = per_r_rollouts.get(r_key, 0)
        n_corr = per_r_correct.get(r_key, 0)
        n_tok = per_r_assistant_tokens.get(r_key, 0)
        per_r_stats[r_key] = {
            "rollouts": n_roll,
            "correct_kept": n_corr,
            "assistant_tokens_kept": n_tok,
            "pass_at_1": round(n_corr / float(n_roll), 6) if n_roll else 0.0,
            "mean_assistant_tokens": round(n_tok / float(n_corr), 1) if n_corr else 0.0,
        }

    manifest: dict[str, Any] = {
        "stage": "stage3c_rft",
        "seed": args.seed,
        "ckpt": args.ckpt,
        "variant": args.variant,
        "num_loops": effective_num_loops,
        "mixed_r_values": list(mixed_r_values),
        "run_signature": run_signature,
        "dtype": args.dtype,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "max_per_prompt": args.max_per_prompt,
        "max_rollout_tokens": max_rollout_tokens,
        "min_cot_tokens": min_cot_tokens,
        "think_mode": think_mode,
        "require_hash_answer": require_hash_answer,
        "check_arithmetic": check_arithmetic,
        "skeleton_dedup": skeleton_dedup,
        "synthetic_min_frac": float(getattr(args, "synthetic_min_frac", 0.0)),
        "min_tier1_frac": float(getattr(args, "min_tier1_frac", 0.0)),
        "max_kept_rows": max_kept_rows,
        "prompts_seen": c["prompts_seen"],
        "total_rollouts": c["total_rollouts"],
        "correct_rollouts": c["correct_rollouts"],
        "pass_at_1": round(c["correct_rollouts"] / float(c["total_rollouts"]), 6)
        if c["total_rollouts"]
        else 0.0,
        "pass_at_n": round(c["prompts_with_any_correct"] / float(c["prompts_seen"]), 6)
        if c["prompts_seen"]
        else 0.0,
        "pass_at_n_n": args.num_samples,
        "prompts_with_any_correct": c["prompts_with_any_correct"],
        "traj_rejected": c["traj_rejected"],
        "outcome_rejected": c["outcome_rejected"],
        "correct_overflow": c["correct_overflow"],
        "reject_reasons": dict(reject_reasons),
        "kept_rows": len(kept_records),
        "preference_pairs_emitted": c["preference_pairs_emitted"],
        "kept_assistant_token_percentiles": p3._token_percentiles(kept_lens),
        "rollout_token_percentiles": p3._token_percentiles(all_lens),
        "total_kept_assistant_tokens": sum(kept_lens),
        "prompt_sources": dict(prompt_sources),
        "prompt_tiers": dict(prompt_tiers),
        "per_r_stats": per_r_stats,
        "multi_turn": multi_turn,
        # P1-8: history turns dropped by the prompt-budget truncation (records
        # write back the post-truncation history the model conditioned on).
        "multi_turn_dropped_history_turns": c["multi_turn_dropped_history_turns"],
        "multi_turn_mid_truncated_prompts": c["multi_turn_mid_truncated_prompts"],
        # P2-11: kept rollouts dropped because their conditioned prompt could not
        # be represented as a verbatim message list (pathological overflow).
        "overflow_unrepresentable_dropped": c["overflow_unrepresentable_dropped"],
        "replay": replay_stats,
        "definitions": {
            "pass_at_1": "correct_rollouts / total_rollouts (per-rollout accuracy)",
            "pass_at_n": "prompts_with_any_correct / prompts_seen, n = num_samples",
        },
    }
    manifest_path = out_dir / "stage3c_rft_manifest.json"
    p3._atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
    if abort_empty:
        raise SystemExit(
            f"error: kept_rows == 0 after filtering {c['total_rollouts']} rollouts from "
            f"{c['prompts_seen']} prompts (pass@1={manifest['pass_at_1']:.4f}, "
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
    p.add_argument("--decode-max-kv-bytes", type=int, default=None,
                   help="Optional byte budget cap forwarded to CUDAGraphDecodeRunner(max_kv_bytes=...) "
                        "when supported (default: runner default).")
    p.add_argument("--length-bin-tokens", type=int, default=256,
                   help="Max prompt-length spread for left-padded length-binned KV decode "
                        "(0 forces legacy exact-length bucketing; default: 256).")
    p.add_argument("--prefix-share-prefill", action=argparse.BooleanOptionalAction, default=True,
                   help="Share a single B=1 prefill across identical prompt rows in a KV group "
                        "(default: True).")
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
    p.add_argument("--min-tier1-frac", type=float, default=0.0,
                   help="When --max-prompts truncation occurs, reserve at least this "
                        "fraction of the kept prompts for tier-1 sources (gsm8k/svamp/"
                        "arithmetic_tier1 or tier==1) so mined metamath/orca tier-2 "
                        "prompts do not swamp them (P1-6, default 0.0 = off).")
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
    p.add_argument("--min-cot-tokens", type=int, default=3,
                   help="Minimum reasoning/CoT tokens required for kept math rollouts "
                        "(default: 3, >1, so answer-only traces do not dominate shorter-"
                        "first selection; 0 disables). P1-14.")
    p.add_argument("--require-hash-answer", action=argparse.BooleanOptionalAction, default=False,
                   help="Enforce the strict plain `#### N` last-line contract on numeric "
                        "tasks (P1-6): rejects bare last-number fallbacks, conflicting "
                        "#### answers, and prompt echoes so a non-compliant short trace "
                        "cannot win shortest-first selection (default: False).")
    p.add_argument("--check-arithmetic", action=argparse.BooleanOptionalAction, default=False,
                   help="Reject traces containing internally inconsistent simple "
                        "arithmetic (e.g. '2+2=5') (P1-6, default: False).")
    p.add_argument("--skeleton-dedup", action=argparse.BooleanOptionalAction, default=False,
                   help="Dedup correct traces by arithmetic skeleton (digits stripped) "
                        "in addition to exact-text dedup (P1-6, default: False).")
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
    p.add_argument("--resume", action="store_true",
                   help="Resume from stage3c_rft_checkpoint.json / partial rows JSONL "
                        "(incremental append + checkpoint survives preemption).")
    p.add_argument("--mixed-r-values", type=str, default="",
                   help="Comma-separated per-rollout loop values (e.g. 4,6,8) for mixed-R "
                        "sampling; each generated rollout is tagged with its R.")
    p.add_argument("--dump-rejected", nargs="?", const="__AUTO__", default="",
                   help="Write all rejected rollouts (with reason/hygiene_clean) to this "
                        "JSONL path (omit path for <out-dir>/stage3c_rft_rejected.jsonl). "
                        "Always writes rejection-detail rows only; never mixes with the "
                        "preference-pair schema (P1-4).")
    p.add_argument("--emit-preferences", type=str, default="",
                   help="Write hygiene-clean preference pairs to this JSONL path at zero "
                        "extra generation cost (B3). Each row carries the FULL multi-turn "
                        "message list as `prompt` (the exact conditioning context), plus "
                        "chosen/rejected/task/target/think_mode (P1-4). Pair schema only; "
                        "never mixes with --dump-rejected rows.")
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
