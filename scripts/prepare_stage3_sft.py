#!/usr/bin/env python3
"""Stage 3 two-stage SFT dataset builder (Stage 3a General Instruct + Stage 3b Distilled Reasoning).

Why two stages: MobileLLM-R1 showed joint general+reasoning SFT drops GSM8K 68.5 -> 53.1,
so Stage 3 MUST be two distinct sequential runs (3a then 3b), each with its own dataset.

Design constraints (ct124, 10 GiB RAM):
  - Every HuggingFace source is read with `streaming=True`; nothing is downloaded whole.
  - Bounded memory: only per-source caps (`--limit`, `--max-per-source`) and a shuffle
    buffer are held in RAM; the output is written incrementally as JSONL.

Small-model trace hygiene (critical for 50M/100M):
  - `--max-assistant-tokens` caps assistant turn length (default 512 for 3a, 768 for 3b)
    to filter bloated 8k-16k token CoT rambles.
  - Degenerate repetition detection rejects loops like "wait, wait, wait..." or repeated
    n-gram cycles common in long R1-style traces.
  - Balanced answer formats: reasoning rows end with an explicit final answer line
    (`#### <num>` for math, `\\boxed{}` kept when present, or a code block for code).

Eval decontamination:
  - Builds a `reasoning_tasks.ContaminationFilter` (exact sha256 + 8-gram shingle overlap
    + short-prompt containment) from the same HF eval splits that `eval_reasoning.py`
    and `eval_mc.py` use (gsm8k, svamp, bbh_*, hellaswag, piqa, arc_easy, winogrande),
    plus any local eval cache JSONs passed via `--eval-cache-dir`.
  - Every candidate prompt is checked with `is_contaminated()` before being written.

Output:
  - `<out-dir>/stage3a.jsonl` / `<out-dir>/stage3b.jsonl`: records with a `messages`
    list (ChatML roles) directly consumable by `train_sft.py --sft-data`.
  - `<out-dir>/stage3{a,b}_manifest.json`: exact per-source counts, filter pass rates,
    and assistant/total token-length percentiles.

All dataset IDs, configs and splits below were verified live via streaming on ct124
(datasets 5.2.0). See the module docstring of each `_iter_*` for the schema notes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

# Make repo-root modules importable when run as `python scripts/prepare_stage3_sft.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoning_tasks import ContaminationFilter  # noqa: E402


# ---------------------------------------------------------------------------
# Text hygiene helpers
# ---------------------------------------------------------------------------

_FORBIDDEN_SUBSTRINGS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_META_ANS_RE = re.compile(r"the\s+answer\s+is\s*:?\s*", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)

# Degenerate repetition: same short line repeated many times, or a repeated word cycle.
_REPEAT_LINE_RE = re.compile(r"^\s*(.{1,80}?)\s*$")
_MAX_IDENTICAL_LINE_RUN = 4
_MAX_IDENTICAL_LINE_FRAC = 0.30
_REPEAT_WORD_CYCLE_RE = re.compile(r"\b(\w{1,12})\b(?:\s+\1\b){5,}", re.IGNORECASE)

# AI-slop openers/body (aligned with prepare_sft_reasoning.is_slop_chat_text).
_CHAT_SLOP_OPENER_RE = re.compile(
    r"^(?:"
    r"the concept of\b|"
    r"in today'?s (?:fast-paced|modern|digital|ever-evolving|interconnected)\b|"
    r"in the realm of\b|"
    r"delving into\b|"
    r"let'?s delve into\b|"
    r"in this (?:essay|article|comprehensive guide)\b|"
    r"as an ai\b|"
    r"i'?m (?:happy|glad|excited) to help\b"
    r")",
    re.IGNORECASE,
)
_CHAT_SLOP_BODY_RE = re.compile(
    r"\b(?:in conclusion,|to summarize in conclusion|in summary,\s+the concept of)\b",
    re.IGNORECASE,
)
_VERBOSE_SYSTEM_RE = re.compile(
    r"\b(?:detailed and long answer|long and detailed)\b",
    re.IGNORECASE,
)


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def _has_forbidden_tokens(text: str) -> bool:
    return any(tok in text for tok in _FORBIDDEN_SUBSTRINGS)


def _is_mostly_english(text: str, max_non_ascii_ratio: float = 0.15) -> bool:
    s = (text or "").strip()
    if len(s) <= 24:
        return True
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (non_ascii / float(len(s))) <= max_non_ascii_ratio


def is_slop_chat_text(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return bool(_CHAT_SLOP_OPENER_RE.search(cleaned) or _CHAT_SLOP_BODY_RE.search(cleaned))


def strip_calc_tags(text: str) -> str:
    cleaned = _CALC_TAG_RE.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def has_degenerate_repetition(text: str) -> bool:
    """Detect degenerate repetition loops in a reasoning trace.

    Flags either (a) a single line repeated >= _MAX_IDENTICAL_LINE_RUN times in a row
    or accounting for > _MAX_IDENTICAL_LINE_FRAC of all lines, or (b) a word repeated
    6+ times consecutively ("wait wait wait wait wait wait").
    """
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    if _REPEAT_WORD_CYCLE_RE.search(text or ""):
        return True
    counts = Counter(ln.strip() for ln in lines)
    top_line, top_count = counts.most_common(1)[0]
    if len(top_line) <= 80 and top_count >= _MAX_IDENTICAL_LINE_RUN:
        # Require the run to be consecutive OR dominant to avoid false-positiving on
        # legitimate repeated structure (e.g. "Step 1:" headers in well-formed traces).
        run = 1
        max_run = 1
        prev = None
        for ln in lines:
            s = ln.strip()
            if s == prev:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 1
            prev = s
        if max_run >= _MAX_IDENTICAL_LINE_RUN:
            return True
        if top_count / float(len(lines)) > _MAX_IDENTICAL_LINE_FRAC and top_count >= 6:
            return True
    return False


def extract_think_block(text: str) -> Optional[str]:
    m = _THINK_BLOCK_RE.search(text or "")
    return m.group(1).strip() if m else None


def format_think_response(think_text: str, final_answer: str) -> str:
    return f"<think>\n{think_text.strip()}\n</think>\n{final_answer.strip()}"


def _last_number(text: str) -> Optional[str]:
    matches = _NUM_RE.findall(text or "")
    if not matches:
        return None
    raw = matches[-1].replace(",", "").replace("$", "")
    try:
        from decimal import Decimal, InvalidOperation

        val = Decimal(raw)
    except InvalidOperation:
        return None
    if not val.is_finite():
        return None
    if val == val.to_integral_value():
        return str(int(val))
    return format(val.normalize(), "f")


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _token_percentiles(vals: list[int]) -> dict[str, float]:
    s = sorted(vals)
    return {
        "p50": round(_percentile(s, 50), 1),
        "p90": round(_percentile(s, 90), 1),
        "p95": round(_percentile(s, 95), 1),
        "p99": round(_percentile(s, 99), 1),
        "max": float(s[-1]) if s else 0.0,
        "mean": round(sum(s) / float(len(s)), 1) if s else 0.0,
    }


# ---------------------------------------------------------------------------
# Eval decontamination index
# ---------------------------------------------------------------------------

# (hf_dataset_id, config, split, prompt_field_callable) for every eval task used by
# eval_reasoning.py and eval_mc.py. Verified live via streaming on ct124.
def _eval_prompt_fields(task: str) -> tuple[str, Optional[str], str, Callable[[dict], str]]:
    if task == "gsm8k":
        return ("openai/gsm8k", "main", "test", lambda r: _clean_text(r.get("question")))
    if task == "svamp":
        return (
            "ChilleD/SVAMP",
            None,
            "test",
            lambda r: _clean_text(r.get("question_concat"))
            or f"{_clean_text(r.get('Body'))} {_clean_text(r.get('Question'))}".strip(),
        )
    if task.startswith("bbh_"):
        from eval_reasoning import BBH_SUBSETS

        return ("lukaemon/bbh", BBH_SUBSETS[task], "test", lambda r: _clean_text(r.get("input")))
    if task == "hellaswag":
        return (
            "Rowan/hellaswag",
            None,
            "validation",
            lambda r: f"{_clean_text(r.get('activity_label'))}: "
            f"{_clean_text(r.get('ctx_a'))} {_clean_text(r.get('ctx_b'))}".strip(),
        )
    if task == "piqa":
        # Mirror eval_mc.py's fallback chain: some piqa mirrors are gone/gated.
        return ("baber/piqa", None, "validation", lambda r: _clean_text(r.get("goal")))
    if task == "arc_easy":
        return ("allenai/ai2_arc", "ARC-Easy", "test", lambda r: _clean_text(r.get("question")))
    if task == "winogrande":
        return (
            "allenai/winogrande",
            "winogrande_xl",
            "validation",
            lambda r: _clean_text(r.get("sentence")),
        )
    raise ValueError(f"Unknown eval task {task!r}")


DEFAULT_EVAL_TASKS = ("gsm8k", "svamp", "bbh_bool", "bbh_nav", "bbh_track3",
                      "hellaswag", "piqa", "arc_easy", "winogrande")


def build_contamination_filter(
    eval_tasks: Iterable[str] = DEFAULT_EVAL_TASKS,
    eval_cache_dir: str = "",
    limit_per_task: int = 0,
    ngram_size: int = 13,
    overlap_threshold: float = 0.75,
    verbose: bool = True,
) -> ContaminationFilter:
    """Build a ContaminationFilter from live HF eval splits (+ optional local cache JSONs).

    Uses 13-gram shingles by default (tighter than the 8-gram default) since our
    training prompts are short; exact-hash and short-prompt containment still apply.
    """
    from datasets import load_dataset

    cf = ContaminationFilter(ngram_size=ngram_size, overlap_threshold=overlap_threshold)
    for task in eval_tasks:
        try:
            ds_id, config, split, field_fn = _eval_prompt_fields(task)
            ds = load_dataset(ds_id, config, split=split, streaming=True)
            n = 0
            for row in ds:
                if limit_per_task and n >= limit_per_task:
                    break
                text = field_fn(row)
                if text:
                    cf.add_eval_text(text)
                    n += 1
            if verbose:
                print(f"[decontam] {task}: indexed {n} eval prompts from {ds_id}/{split}", flush=True)
        except Exception as exc:  # never let one eval source kill the build
            print(f"[decontam][warn] {task}: failed to index ({type(exc).__name__}: {exc})", flush=True)
    if eval_cache_dir:
        added = cf.load_eval_cache_dir(eval_cache_dir)
        if verbose:
            print(f"[decontam] local cache {eval_cache_dir}: +{added} items", flush=True)
    if verbose:
        print(f"[decontam] total eval items indexed: {cf.num_eval_items}", flush=True)
    return cf


# ---------------------------------------------------------------------------
# Source iterators (all streaming). Each yields raw row dicts.
# ---------------------------------------------------------------------------

def _stream_hf(ds_id: str, config: Optional[str], split: str) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(ds_id, config, split=split, streaming=True)
    for row in ds:
        yield dict(row)


def _iter_tulu3() -> Iterator[dict[str, Any]]:
    """allenai/tulu-3-sft-mixture [default]/train: keys id, messages, source."""
    return _stream_hf("allenai/tulu-3-sft-mixture", "default", "train")


def _iter_smoltalk() -> Iterator[dict[str, Any]]:
    """HuggingFaceTB/smoltalk [all]/train: keys messages (mixed sources)."""
    return _stream_hf("HuggingFaceTB/smoltalk", "all", "train")


def _iter_smoltalk2_split(split: str) -> Callable[[], Iterator[dict[str, Any]]]:
    """HuggingFaceTB/smoltalk2 [SFT]/<split>: keys messages, chat_template_kwargs, source.

    Split names are per-source (no `train` split). Use `*_no_think` splits only.
    """

    def _it() -> Iterator[dict[str, Any]]:
        return _stream_hf("HuggingFaceTB/smoltalk2", "SFT", split)

    return _it


def _iter_openmath_cot() -> Iterator[dict[str, Any]]:
    """nvidia/OpenMathReasoning [default]/cot: keys problem, generated_solution, expected_answer, ...

    generated_solution is a DeepSeek-R1 style trace starting with `<think>`. Often long;
    the assistant-token cap + repetition filter do the hygiene work here.
    """
    return _stream_hf("nvidia/OpenMathReasoning", "default", "cot")


def _iter_opencode() -> Iterator[dict[str, Any]]:
    """nvidia/OpenCodeReasoning [split_0]/split_0: keys input, output, solution, source, ...

    output starts with `<think>`; solution holds the final code.
    """
    return _stream_hf("nvidia/OpenCodeReasoning", "split_0", "split_0")


def _iter_nemotron_math() -> Iterator[dict[str, Any]]:
    """nvidia/Nemotron-Post-Training-Dataset-v1 [default]/math: keys messages, reasoning, ...

    NOTE: `nvidia/Nemotron-Post-Training-Dataset` (no -v1) does not exist; -v2 is gated.
    """
    return _stream_hf("nvidia/Nemotron-Post-Training-Dataset-v1", "default", "math")


def _iter_openr1_math() -> Iterator[dict[str, Any]]:
    """open-r1/OpenR1-Math-220k [default]/train: keys problem, solution, answer, messages, ..."""
    return _stream_hf("open-r1/OpenR1-Math-220k", "default", "train")


def _iter_metamath() -> Iterator[dict[str, Any]]:
    """meta-math/MetaMathQA /train: keys query, response, type, original_question.

    response is a concise step-by-step ending with 'The answer is ...'. Good for 50M.
    """
    return _stream_hf("meta-math/MetaMathQA", None, "train")


def _iter_orca_math() -> Iterator[dict[str, Any]]:
    """microsoft/orca-math-word-problems-200k /train: keys question, answer.

    answer is a short explanation ending with the result. Very concise; good for 50M.
    """
    return _stream_hf("microsoft/orca-math-word-problems-200k", None, "train")


# ---------------------------------------------------------------------------
# Row formatters: raw row -> (record, assistant_tokens, total_tokens) or None
# ---------------------------------------------------------------------------

def _finalize_chatml_record(
    msgs: list[dict[str, str]],
    source_tag: str,
    tokenizer,
    max_assistant_tokens: int,
    max_total_tokens: int,
    contamination_filter: Optional[ContaminationFilter],
    filter_slop: bool,
    english_only: bool,
    has_think: bool,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Shared validation + token counting for a normalized message list."""
    has_user = False
    has_assistant = False
    assistant_toks = 0
    total_toks = 0
    clean_msgs: list[dict[str, str]] = []
    for m in msgs:
        role = m["role"].strip().lower()
        content = _clean_text(m["content"])
        if role not in ("system", "user", "assistant"):
            return None
        if not content:
            return None
        if _has_forbidden_tokens(content):
            return None
        if english_only and not _is_mostly_english(content):
            return None
        if filter_slop:
            if role == "system" and _VERBOSE_SYSTEM_RE.search(content):
                return None
            if role == "assistant" and is_slop_chat_text(content):
                return None
        if role == "assistant" and has_degenerate_repetition(content):
            return None
        n_tok = count_tokens(tokenizer, content)
        if role == "assistant":
            if n_tok < 1 or n_tok > max_assistant_tokens:
                return None
            assistant_toks += n_tok
            has_assistant = True
        elif role == "user":
            if contamination_filter is not None and contamination_filter.is_contaminated(content):
                return None
            has_user = True
        total_toks += n_tok + 6  # ChatML header/im_end/newline overhead per turn
        if total_toks > max_total_tokens:
            return None
        clean_msgs.append({"role": role, "content": content})
    if not (has_user and has_assistant):
        return None
    if clean_msgs[-1]["role"] != "assistant":
        return None
    rec = {"messages": clean_msgs, "source": source_tag, "has_think": has_think}
    return rec, assistant_toks, total_toks


def format_messages_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str,
    max_assistant_tokens: int = 512,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    filter_slop: bool = True,
    english_only: bool = True,
    drop_think: bool = False,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Normalize a generic `messages` row (tulu-3, smoltalk, smoltalk2, nemotron)."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    msgs: list[dict[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            return None
        role = _clean_text(m.get("role")).lower()
        content = _clean_text(m.get("content"))
        # Skip tool-call/tool-response turns: not supported by the ChatML SFT path.
        if role in ("tool", "tool_calls") or m.get("tool_calls"):
            return None
        if drop_think and role == "assistant" and ("<think>" in content.lower()):
            return None
        msgs.append({"role": role, "content": content})
    has_think = any("<think>" in m["content"].lower() for m in msgs if m["role"] == "assistant")
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop, english_only, has_think,
    )


def _truncate_text_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    """Truncate text to ~max_tokens on a sentence/line boundary (for long-trace capping)."""
    if count_tokens(tokenizer, text) <= max_tokens:
        return text
    # Binary-search the largest prefix (on a line boundary) within the token budget.
    lines = text.splitlines(keepends=True)
    lo, hi = 0, len(lines)
    best = ""
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = "".join(lines[:mid])
        if count_tokens(tokenizer, cand) <= max_tokens:
            best = cand
            lo = mid
        else:
            hi = mid - 1
    return best.rstrip() if best else text[: max_tokens * 4]


def _extract_boxed_answer(text: str) -> Optional[str]:
    """Return the last \\boxed{...} content in text, or None."""
    matches = _BOXED_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def format_openmath_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "openmath",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    truncate_long_traces: bool = False,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """nvidia/OpenMathReasoning cot row -> <think> trace + final answer.

    Final answer format: keep a `\\boxed{...}` answer when the solution has one
    (matches eval_reasoning.py's math500 contract); otherwise fall back to a clean
    numeric `#### <num>` from expected_answer or the solution tail.
    """
    problem = _clean_text(row.get("problem"))
    solution = _clean_text(row.get("generated_solution"))
    expected = _clean_text(row.get("expected_answer"))
    if not problem or not solution:
        return None
    if _has_forbidden_tokens(problem) or _has_forbidden_tokens(solution):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(problem):
        return None
    think = extract_think_block(solution)
    if think is None:
        # No explicit think block: use the whole solution as the trace if it is short.
        think = solution
    think = strip_calc_tags(think)
    if not think or has_degenerate_repetition(think):
        return None

    # Final answer: prefer \boxed{...} from the solution, else a clean numeric.
    boxed = _extract_boxed_answer(solution)
    if boxed:
        final_answer = f"\\boxed{{{boxed}}}"
    else:
        ans = _last_number(expected) or _last_number(solution[-500:])
        if ans is None:
            return None
        final_answer = f"#### {ans}"

    if truncate_long_traces:
        # Keep a bounded prefix of the trace (sentence boundary) + the final answer,
        # so long R1 traces still contribute concise examples instead of being dropped.
        budget = max_assistant_tokens - count_tokens(tokenizer, final_answer) - 8
        if budget > 32:
            think = _truncate_text_to_tokens(tokenizer, think, budget)

    assistant_text = format_think_response(think, final_answer)
    msgs = [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=True,
    )


def format_opencode_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "opencode",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    truncate_long_traces: bool = False,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """nvidia/OpenCodeReasoning row -> <think> trace + final code block."""
    problem = _clean_text(row.get("input"))
    output = _clean_text(row.get("output"))
    solution = _clean_text(row.get("solution"))
    if not problem or not output:
        return None
    if _has_forbidden_tokens(problem) or _has_forbidden_tokens(output):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(problem):
        return None
    think = extract_think_block(output)
    if think is None:
        return None  # require an explicit trace; bare code dumps teach nothing
    if not think or has_degenerate_repetition(think):
        return None
    code = solution
    if not code:
        m = _CODE_FENCE_RE.search(output)
        code = m.group(1).strip() if m else ""
    if not code:
        return None
    if "```" not in code:
        code = f"```python\n{code}\n```"
    if truncate_long_traces:
        budget = max_assistant_tokens - count_tokens(tokenizer, code) - 8
        if budget > 32:
            think = _truncate_text_to_tokens(tokenizer, think, budget)
    assistant_text = format_think_response(think, code)
    msgs = [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=True,
    )


def format_openr1_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "openr1_math",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """open-r1/OpenR1-Math-220k row -> problem + solution (with \\boxed answer kept)."""
    problem = _clean_text(row.get("problem"))
    solution = _clean_text(row.get("solution"))
    if not problem or not solution:
        return None
    if _has_forbidden_tokens(problem) or _has_forbidden_tokens(solution):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(problem):
        return None
    if has_degenerate_repetition(solution):
        return None
    # Keep the solution as-is when it already ends with a boxed answer; otherwise
    # append one from the `answer` field when it is a clean numeric.
    if "\\boxed{" in solution:
        assistant_text = solution
    else:
        ans = _last_number(_clean_text(row.get("answer"))) or _last_number(solution[-300:])
        if ans is None:
            return None
        assistant_text = f"{solution}\n\\boxed{{{ans}}}"
    msgs = [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=False,
    )


def format_metamath_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "metamath",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    min_think_tokens: int = 8,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """meta-math/MetaMathQA row -> <think> steps + #### answer (concise, 50M-friendly)."""
    q = _clean_text(row.get("query"))
    resp = _clean_text(row.get("response"))
    if not q or not resp:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(resp):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None
    matches = list(_META_ANS_RE.finditer(resp))
    if not matches:
        return None
    last_m = matches[-1]
    steps = strip_calc_tags(resp[: last_m.start()])
    ans_tail = resp[last_m.end():].strip()
    if not steps or not ans_tail:
        return None
    ans = _last_number(ans_tail.splitlines()[0].strip().rstrip("."))
    if ans is None:
        return None
    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens:
        return None
    if has_degenerate_repetition(steps):
        return None
    assistant_text = format_think_response(steps, f"#### {ans}")
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=True,
    )


def format_orca_math_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "orca_math",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """microsoft/orca-math-word-problems-200k row -> question + concise explanation.

    The `answer` field is already a short step-by-step explanation ending with the
    result; we append a `#### <num>` line when a clean numeric can be extracted so the
    format matches eval_reasoning.py's gsm8k/svamp prompt contract.
    """
    q = _clean_text(row.get("question"))
    a = _clean_text(row.get("answer"))
    if not q or not a:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(a):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None
    if has_degenerate_repetition(a):
        return None
    ans = _last_number(a[-200:])
    assistant_text = a if ans is None else f"{a}\n#### {ans}"
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=False,
    )


# ---------------------------------------------------------------------------
# Stage source registries
# ---------------------------------------------------------------------------

# Each entry: (source_tag, iterator_factory, row_formatter, default_max_per_source)
# Formatters take (row, tokenizer, source_tag=..., max_assistant_tokens=...,
# max_total_tokens=..., contamination_filter=...).

_STAGE3A_SOURCES: list[tuple[str, Callable[[], Iterator[dict]], Callable, int]] = [
    ("tulu3", _iter_tulu3, format_messages_row, 30_000),
    ("smoltalk", _iter_smoltalk, format_messages_row, 20_000),
    ("smoltalk2_openhermes", _iter_smoltalk2_split("OpenHermes_2.5_no_think"), format_messages_row, 15_000),
    ("smoltalk2_tulu3_personas", _iter_smoltalk2_split("tulu_3_sft_personas_instruction_following_no_think"), format_messages_row, 10_000),
    ("smoltalk2_everyday", _iter_smoltalk2_split("smoltalk_smollm3_everyday_conversations_no_think"), format_messages_row, 10_000),
    ("smoltalk2_summarize", _iter_smoltalk2_split("smoltalk_smollm3_smol_summarize_no_think"), format_messages_row, 5_000),
]

_STAGE3B_SOURCES: list[tuple[str, Callable[[], Iterator[dict]], Callable, int]] = [
    ("metamath", _iter_metamath, format_metamath_row, 40_000),
    ("orca_math", _iter_orca_math, format_orca_math_row, 30_000),
    ("openmath_cot", _iter_openmath_cot, format_openmath_row, 15_000),
    ("openr1_math", _iter_openr1_math, format_openr1_row, 10_000),
    ("nemotron_math", _iter_nemotron_math, format_messages_row, 10_000),
    ("opencode", _iter_opencode, format_opencode_row, 8_000),
]


# ---------------------------------------------------------------------------
# Build driver
# ---------------------------------------------------------------------------

def build_stage_dataset(
    stage: str,
    out_dir: Path,
    tokenizer,
    *,
    limit: int = 0,
    max_per_source: Optional[int] = None,
    max_assistant_tokens: Optional[int] = None,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    seed: int = 42,
    shuffle_buffer: int = 2000,
    english_only: bool = True,
    filter_slop: bool = True,
    truncate_long_traces: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream all sources for one stage, filter, shuffle-buffer, and write JSONL + manifest."""
    if stage == "3a":
        sources = _STAGE3A_SOURCES
        default_max_assistant = 512
    elif stage == "3b":
        sources = _STAGE3B_SOURCES
        default_max_assistant = 768
    else:
        raise ValueError(f"Unknown stage {stage!r}; expected '3a' or '3b'")
    if max_assistant_tokens is None:
        max_assistant_tokens = default_max_assistant

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"stage{stage}.jsonl"
    manifest_path = out_dir / f"stage{stage}_manifest.json"

    rng = random.Random(seed)
    buffer: list[tuple[dict[str, Any], int, int]] = []
    stats: dict[str, Any] = {
        "stage": f"stage{stage}",
        "seed": seed,
        "max_assistant_tokens": max_assistant_tokens,
        "max_total_tokens": max_total_tokens,
        "truncate_long_traces": truncate_long_traces,
        "sources": {},
        "totals": {},
    }
    total_seen = 0
    total_kept = 0
    assistant_lens: list[int] = []
    total_lens: list[int] = []
    t0 = time.time()
    # Track every opened stream so we can exhaust/close them deterministically at the
    # end; abandoning a streaming dataset mid-iteration leaves a pyarrow prefetch thread
    # running and crashes the interpreter at exit ("PyGILState_Release ... must be current").
    open_streams: list[Any] = []

    def _flush_buffer() -> None:
        nonlocal total_kept
        rng.shuffle(buffer)
        with jsonl_path.open("a", encoding="utf-8") as f:
            for rec, a_tok, t_tok in buffer:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                assistant_lens.append(a_tok)
                total_lens.append(t_tok)
                total_kept += 1
        buffer.clear()

    # Truncate any previous output so re-runs are deterministic.
    if jsonl_path.exists():
        jsonl_path.unlink()

    for tag, iter_factory, formatter, default_cap in sources:
        cap = max_per_source if max_per_source is not None else default_cap
        if limit and cap > limit:
            cap = limit
        src_seen = 0
        src_kept = 0
        reject_reasons: Counter[str] = Counter()
        stream: Any = None
        try:
            stream = iter_factory()
            open_streams.append(stream)
        except Exception as exc:
            print(f"[stage{stage}][{tag}] FAIL to open stream: {type(exc).__name__}: {exc}", flush=True)
            stats["sources"][tag] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        try:
            for row in stream:
                if src_seen >= cap:
                    break
                src_seen += 1
                total_seen += 1
                try:
                    out = formatter(
                        row,
                        tokenizer,
                        source_tag=tag,
                        max_assistant_tokens=max_assistant_tokens,
                        max_total_tokens=max_total_tokens,
                        contamination_filter=contamination_filter,
                        filter_slop=filter_slop,
                        english_only=english_only,
                        truncate_long_traces=truncate_long_traces,
                    )
                except Exception as exc:
                    reject_reasons[f"error:{type(exc).__name__}"] += 1
                    continue
                if out is None:
                    reject_reasons["filtered"] += 1
                    continue
                rec, a_tok, t_tok = out
                buffer.append((rec, a_tok, t_tok))
                src_kept += 1
                if len(buffer) >= shuffle_buffer:
                    _flush_buffer()
        except Exception as exc:
            print(f"[stage{stage}][{tag}] stream error after {src_seen} rows: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            reject_reasons[f"stream_error:{type(exc).__name__}"] += 1
        stats["sources"][tag] = {
            "seen": src_seen,
            "kept": src_kept,
            "pass_rate": round(src_kept / float(src_seen), 4) if src_seen else 0.0,
            "reject_reasons": dict(reject_reasons),
        }
        if verbose:
            print(f"[stage{stage}][{tag}] seen={src_seen} kept={src_kept} "
                  f"pass_rate={src_kept / max(1, src_seen):.3f}", flush=True)

    # Close every opened stream deterministically while the interpreter is fully alive.
    # (Abandoning a streaming dataset mid-iteration can leave a pyarrow prefetch thread
    # running and crash CPython at exit with "PyGILState_Release ... must be current".)
    for stream in open_streams:
        try:
            stream.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    open_streams.clear()
    import gc

    gc.collect()

    _flush_buffer()

    stats["totals"] = {
        "seen": total_seen,
        "kept": total_kept,
        "pass_rate": round(total_kept / float(total_seen), 4) if total_seen else 0.0,
        "assistant_token_percentiles": _token_percentiles(assistant_lens),
        "total_token_percentiles": _token_percentiles(total_lens),
        "build_seconds": round(time.time() - t0, 1),
    }
    stats["eval_items_indexed"] = (
        contamination_filter.num_eval_items if contamination_filter is not None else 0
    )
    manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if verbose:
        print(f"[stage{stage}] wrote {total_kept} records -> {jsonl_path}", flush=True)
        print(f"[stage{stage}] manifest -> {manifest_path}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Stage 3a / Stage 3b SFT datasets (streaming, decontaminated)."
    )
    p.add_argument("--stage", type=str, required=True, choices=["3a", "3b", "both"],
                   help="Which stage dataset(s) to build.")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--limit", type=int, default=0,
                   help="Cap rows seen PER SOURCE (0 = use per-source defaults). "
                        "Every configured source is always exercised, so this is the "
                        "smoke-test knob: --limit 200 reads 200 rows from each source.")
    p.add_argument("--max-per-source", type=int, default=None,
                   help="Override per-source row cap (overrides defaults and --limit per source).")
    p.add_argument("--max-assistant-tokens", type=int, default=None,
                   help="Cap on assistant-turn tokens (default 512 for 3a, 768 for 3b). "
                        "Filters bloated long-CoT rambles for 50M/100M models.")
    p.add_argument("--max-total-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=2000)
    p.add_argument("--no-slop-filter", action="store_true")
    p.add_argument("--no-english-only", action="store_true")
    p.add_argument("--truncate-long-traces", action="store_true",
                   help="Instead of rejecting over-long reasoning traces, keep a bounded "
                        "prefix (sentence boundary) plus the final answer. Off by default: "
                        "for 50M/100M models, concise atomic traces are preferred.")
    # Decontamination
    p.add_argument("--no-decontam", action="store_true",
                   help="Skip building the eval contamination index (not recommended).")
    p.add_argument("--eval-tasks", type=str, default=",".join(DEFAULT_EVAL_TASKS))
    p.add_argument("--eval-cache-dir", type=str, default="",
                   help="Optional dir of eval_reasoning.py cache JSONs to also index.")
    p.add_argument("--eval-limit-per-task", type=int, default=0,
                   help="Cap eval prompts indexed per task (0 = all).")
    p.add_argument("--decontam-ngram", type=int, default=13)
    p.add_argument("--decontam-threshold", type=float, default=0.75)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    from tokenizer_utils import load_qwen_tokenizer

    tokenizer = load_qwen_tokenizer()
    out_dir = Path(args.out_dir)

    contamination_filter: Optional[ContaminationFilter] = None
    if not args.no_decontam:
        tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
        contamination_filter = build_contamination_filter(
            eval_tasks=tasks,
            eval_cache_dir=args.eval_cache_dir,
            limit_per_task=args.eval_limit_per_task,
            ngram_size=args.decontam_ngram,
            overlap_threshold=args.decontam_threshold,
        )

    stages = ["3a", "3b"] if args.stage == "both" else [args.stage]
    for stage in stages:
        build_stage_dataset(
            stage,
            out_dir,
            tokenizer,
            limit=args.limit,
            max_per_source=args.max_per_source,
            max_assistant_tokens=args.max_assistant_tokens,
            max_total_tokens=args.max_total_tokens,
            contamination_filter=contamination_filter,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
            english_only=not args.no_english_only,
            filter_slop=not args.no_slop_filter,
            truncate_long_traces=args.truncate_long_traces,
        )

    # datasets' streaming iteration prefetches shards on a ThreadPoolExecutor; if a
    # stream was abandoned mid-shard, an in-flight HTTP request can still be running
    # when the interpreter finalizes, which crashes CPython with
    # "Fatal Python error: PyGILState_Release: thread state ... must be current".
    # All outputs are already written and flushed at this point, so exit immediately
    # after a short grace period instead of running interpreter finalization.
    import os
    import sys as _sys
    import time as _time

    _sys.stdout.flush()
    _sys.stderr.flush()
    _time.sleep(1.0)
    os._exit(0)


if __name__ == "__main__":
    main()
