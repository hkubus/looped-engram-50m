"""Build the curated Stage 3 Reasoning SFT JSONL mix for looped-engram-50m.

Produces a ChatML-ready JSONL dataset (`{"messages": [...], "source": ..., "has_think": ...}`)
compatible with both `train_sft.py` and `train_kd.py --sft-data`:
  - ~50% concise `<think>...</think>\\n<answer>` reasoning examples (math + science MC/QA)
    from non-gated HuggingFace datasets (`openai/gsm8k`, `meta-math/MetaMathQA`,
    `microsoft/orca-math-word-problems-200k`, `allenai/sciq`), strictly filtered to
    15-150 think tokens and aligned with `eval_reasoning.py`.
  - ~50% concise general chat/instruction examples from `HuggingFaceTB/smoltalk`.

Streams datasets line-by-line with a small bounded shuffle buffer so peak RAM stays well
below 1 GiB (safe on 10 GiB containers) and disk usage stays minimal.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Optional

from eval_reasoning import (
    extract_numeric_answer,
    format_task_prompt,
    normalize_number,
)
from reasoning_tasks import (
    ContaminationFilter,
    SYNTHETIC_TASK_FAMILIES,
    TIER_FAMILIES,
    generate_verifiable_example,
)
from tokenizer_utils import load_qwen_tokenizer

try:
    from eval_mc import _clean_hellaswag
except ImportError:
    def _clean_hellaswag(text: str) -> str:
        text = text.strip()
        text = text.replace(" [title]", ". ")
        text = re.sub(r"\[.*?\]", "", text)
        text = text.replace("  ", " ")
        return text


DEFAULT_EVAL_CACHE_DIR = "data/reasoning_cache"


SFT_PRESETS: dict[str, dict[str, Any]] = {
    "default": {
        "total_examples": 120_000,
        "reasoning_ratio": 0.50,
        "smoltalk_ratio": 0.25,
        "mc_replay_ratio": 0.15,
        "pretrain_replay_ratio": 0.10,
        "synth_reasoning_frac": 0.35,
        "math_synth_weight": 1.0,
        "use_tiered_synth": False,
        "mc_chatml": False,
        "filter_chat_slop": False,
        "max_think_tokens": 512,
        "max_chat_tokens": 1024,
        "max_chat_assistant_tokens": 512,
        "max_total_tokens": 2048,
    },
    "math-100m": {
        "total_examples": 400_000,
        "reasoning_ratio": 0.55,
        "smoltalk_ratio": 0.20,
        "mc_replay_ratio": 0.15,
        "pretrain_replay_ratio": 0.10,
        "synth_reasoning_frac": 0.30,
        "math_synth_weight": 2.5,
        "use_tiered_synth": True,
        "mc_chatml": False,
        "filter_chat_slop": False,
        "max_think_tokens": 512,
        "max_chat_tokens": 1024,
        "max_chat_assistant_tokens": 512,
        "max_total_tokens": 2048,
    },
    "chat-40m": {
        "total_examples": 210_000,
        "reasoning_ratio": 0.22,
        "smoltalk_ratio": 0.54,
        "mc_replay_ratio": 0.24,
        "pretrain_replay_ratio": 0.0,
        "synth_reasoning_frac": 0.40,
        "math_synth_weight": 1.5,
        "use_tiered_synth": True,
        "mc_chatml": True,
        "filter_chat_slop": True,
        "max_think_tokens": 384,
        "max_chat_tokens": 768,
        "max_chat_assistant_tokens": 256,
        "max_total_tokens": 1024,
    },
}


_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_META_ANS_RE = re.compile(r"the\s+answer\s+is\s*:\s*", re.IGNORECASE)
_FORBIDDEN_SUBSTRINGS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

_CHAT_SLOP_OPENER_RE = re.compile(
    r"^(?:"
    r"the concept of\b|"
    r"in today'?s (?:fast-paced|modern|digital|ever-evolving|interconnected)\b|"
    r"in the realm of\b|"
    r"delving into\b|"
    r"let'?s delve into\b|"
    r"as an ai\b|"
    r"i am an ai\b|"
    r"i'?m an ai\b|"
    r"as a large language model\b|"
    r"as a language model\b|"
    r"certainly!\s+here(?:'s| is)\b|"
    r"sure,\s+i'?d be happy to\b|"
    r"absolutely!\s+here(?:'s| is)\b|"
    r"of course!\s+here(?:'s| is)\b"
    r")",
    re.IGNORECASE,
)
_CHAT_SLOP_BODY_RE = re.compile(
    r"\b(?:in conclusion,|to summarize in conclusion|in summary,\s+the concept of)",
    re.IGNORECASE,
)
_VERBOSE_SYSTEM_RE = re.compile(
    r"\b(?:detailed and long answer|long and detailed)\b",
    re.IGNORECASE,
)


def is_slop_chat_text(text: str) -> bool:
    """Return True if an assistant response matches robotic AI-slop / essay-opener patterns."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return bool(_CHAT_SLOP_OPENER_RE.search(cleaned) or _CHAT_SLOP_BODY_RE.search(cleaned))


def _is_mostly_english(text: str, max_non_ascii_ratio: float = 0.15) -> bool:
    """Reject predominantly non-English long messages while allowing short accented/emoji text."""
    s = (text or "").strip()
    if len(s) <= 24:
        return True
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (non_ascii / float(len(s))) <= max_non_ascii_ratio


def strip_gsm8k_calc_tags(text: str) -> str:
    """Remove GSM8K calculator annotations like `<<48/2=24>>`."""
    cleaned = _CALC_TAG_RE.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def format_think_response(think_text: str, final_answer: str) -> str:
    """Format a concise reasoning trace and final answer aligned with eval_reasoning.py."""
    return f"<think>\n{think_text.strip()}\n</think>\n{final_answer.strip()}"


def extract_think_block(text: str) -> Optional[str]:
    """Return the inner text of `<think>...</think>`, or None if absent."""
    m = _THINK_BLOCK_RE.search(text or "")
    return m.group(1).strip() if m else None


def count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def _has_forbidden_tokens(text: str) -> bool:
    if any(tok in text for tok in _FORBIDDEN_SUBSTRINGS):
        return True
    low = text.lower()
    return "<think>" in low or "</think>" in low


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def format_gsm8k_row(
    row: dict[str, Any],
    tokenizer,
    min_think_tokens: int = 15,
    max_think_tokens: int = 512,
    include_format_hint: bool = True,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one `openai/gsm8k` row into `<think>...</think>\\n#### <num>`."""
    q = _clean_text(row.get("question"))
    raw_a = _clean_text(row.get("answer"))
    if not q or not raw_a or "####" not in raw_a:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(raw_a):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None

    idx = raw_a.rfind("####")
    steps = strip_gsm8k_calc_tags(raw_a[:idx])
    ans_raw = raw_a[idx + 4 :].strip()
    ans = normalize_number(ans_raw)
    if not steps or ans is None:
        return None

    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens or think_toks > max_think_tokens:
        return None

    user_prompt = format_task_prompt("gsm8k", q) if include_format_hint else q
    assistant_text = format_think_response(steps, f"#### {ans}")
    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12

    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": "gsm8k",
        "has_think": True,
    }
    return rec, think_toks, total_toks


def format_metamath_row(
    row: dict[str, Any],
    tokenizer,
    min_think_tokens: int = 15,
    max_think_tokens: int = 512,
    include_format_hint: bool = True,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one `meta-math/MetaMathQA` row into `<think>...</think>\\n#### <num>`."""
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
    steps = strip_gsm8k_calc_tags(resp[: last_m.start()])
    ans_tail = resp[last_m.end() :].strip()
    if not steps or not ans_tail:
        return None

    # Prefer clean numeric answers so format matches eval_reasoning.py (`#### <num>`).
    first_line = ans_tail.splitlines()[0].strip().rstrip(".")
    ans = normalize_number(first_line)
    if ans is None:
        return None

    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens or think_toks > max_think_tokens:
        return None

    user_prompt = format_task_prompt("gsm8k", q) if include_format_hint else q
    assistant_text = format_think_response(steps, f"#### {ans}")
    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12

    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": "metamath",
        "has_think": True,
    }
    return rec, think_toks, total_toks


_ORCA_SELF_CHECK_RE = re.compile(
    r"\b(?:check|verify|verifying|verification|confirm|sanity|double[\s-]?check)\b",
    re.IGNORECASE,
)
_ORCA_FRAC_OR_RATIO_RE = re.compile(r"(?:\d\s*/\s*\d|\\frac\b|\d\s*:\s*\d|\bratio\b)", re.IGNORECASE)
_ORCA_NUM_RE = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?!\w)"
)
_ORCA_ANS_CLAUSE_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|result|total)\s*(?:is|:)\s*([^\n;]+)",
    re.IGNORECASE,
)


def _extract_strict_orca_answer(raw_a: str) -> Optional[str]:
    """Strictly validate and extract a single unambiguous numeric answer from Orca-Math.

    Rejects ambiguous fractions, ratios, self-check/verification endings, and multi-number
    concluding sentences where fragile last-number regexes would grab the wrong target.
    """
    text = (raw_a or "").strip()
    if not text:
        return None

    # 1. Explicit `#### <answer>` line: must normalize cleanly to a single number.
    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        cand = hash_matches[-1].strip()
        if _ORCA_FRAC_OR_RATIO_RE.search(cand):
            return None
        return normalize_number(cand)

    # 2. Explicit `\boxed{...}`: reject fractions/ratios and require clean numeric value.
    if "\\boxed{" in text:
        idx = text.rfind("\\boxed{")
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            return None
        boxed = text[start : pos - 1].strip()
        if _ORCA_FRAC_OR_RATIO_RE.search(boxed):
            return None
        return normalize_number(boxed)

    # 3. Concluding non-empty line / sentence validation.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = lines[-1]
    # Split on sentence-ending punctuation followed by whitespace (avoid splitting decimals).
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_line) if s.strip()]
    last_sent = sentences[-1] if sentences else last_line

    if _ORCA_SELF_CHECK_RE.search(last_sent) or _ORCA_SELF_CHECK_RE.search(last_line):
        return None
    if _ORCA_FRAC_OR_RATIO_RE.search(last_sent):
        return None

    # If the final sentence contains an equation (`=`), validate its RHS has a single number.
    if "=" in last_sent:
        rhs = last_sent.rsplit("=", 1)[1].strip()
        if _ORCA_FRAC_OR_RATIO_RE.search(rhs):
            return None
        rhs_nums = _ORCA_NUM_RE.findall(rhs)
        if len(rhs_nums) != 1:
            return None
        return normalize_number(rhs_nums[0])

    # Explicit concluding clause (`the answer is 42`, `total: 15`) with a single number.
    ans_clauses = _ORCA_ANS_CLAUSE_RE.findall(last_sent)
    if ans_clauses:
        clause = re.sub(r"[.!?]+$", "", ans_clauses[-1].strip()).strip()
        if _ORCA_FRAC_OR_RATIO_RE.search(clause):
            return None
        clause_nums = _ORCA_NUM_RE.findall(clause)
        if len(clause_nums) != 1:
            return None
        return normalize_number(clause_nums[0])

    # Otherwise, require an unambiguous single numeric value in the final sentence.
    sent_nums = _ORCA_NUM_RE.findall(last_sent)
    if len(sent_nums) != 1:
        return None
    return normalize_number(sent_nums[0])


def format_orca_math_row(
    row: dict[str, Any],
    tokenizer,
    min_think_tokens: int = 15,
    max_think_tokens: int = 512,
    include_format_hint: bool = True,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one `microsoft/orca-math-word-problems-200k` row into `<think>...</think>\\n#### <num>`."""
    q = _clean_text(row.get("question"))
    raw_a = _clean_text(row.get("answer"))
    if not q or not raw_a:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(raw_a):
        return None
    if "<think>" in raw_a.lower() or "</think>" in raw_a.lower():
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None

    ans = _extract_strict_orca_answer(raw_a)
    if ans is None:
        return None

    # P2-16: strip any `#### ...` answer marker (line or inline) anywhere in the
    # reasoning body so the gold marker never leaks into the think trace.
    steps = re.sub(r"####\s*[^\n]*", "", raw_a)
    steps = re.sub(r"\n{2,}", "\n", steps).strip()
    steps = strip_gsm8k_calc_tags(steps)
    if not steps:
        return None

    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens or think_toks > max_think_tokens:
        return None

    user_prompt = format_task_prompt("gsm8k", q) if include_format_hint else q
    assistant_text = format_think_response(steps, f"#### {ans}")
    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12

    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": "orca_math",
        "has_think": True,
    }
    return rec, think_toks, total_toks


def format_svamp_row(
    row: dict[str, Any],
    tokenizer,
    min_think_tokens: int = 10,
    max_think_tokens: int = 512,
    include_format_hint: bool = True,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one `ChilleD/SVAMP` train row into `<think>...</think>\\n#### <num>`."""
    q = _clean_text(row.get("question_concat"))
    if not q:
        body = _clean_text(row.get("Body"))
        ques = _clean_text(row.get("Question"))
        q = f"{body} {ques}".strip()
    eq = _clean_text(row.get("Equation"))
    ans = normalize_number(_clean_text(row.get("Answer")))
    if not q or not eq or ans is None:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(eq):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None

    # P2-16: never inject the gold answer into the think trace. Keep the setup
    # equation on the LHS only and reserve the value for the final `#### N` line.
    lhs = eq.split("=", 1)[0].strip() if "=" in eq else eq.strip()
    if not lhs:
        return None
    steps = (
        "Identify the known quantities in the problem and choose the arithmetic "
        "operation that connects them to the unknown quantity.\n"
        f"Set up the equation: {lhs} = ?"
    )
    if ans in steps:
        return None
    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens or think_toks > max_think_tokens:
        return None

    user_prompt = format_task_prompt("svamp", q) if include_format_hint else q
    assistant_text = format_think_response(steps, f"#### {ans}")
    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12

    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": "svamp_train",
        "has_think": True,
    }
    return rec, think_toks, total_toks


def format_sciq_row(
    row: dict[str, Any],
    tokenizer,
    rng: random.Random,
    min_think_tokens: int = 15,
    max_think_tokens: int = 512,
    num_options: int = 3,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one `allenai/sciq` row as 3-way (BBH-aligned, default) or 4-way MC reasoning."""
    if num_options not in (3, 4):
        raise ValueError(f"num_options must be 3 or 4, got {num_options}")
    q = _clean_text(row.get("question"))
    support = _clean_text(row.get("support"))
    correct = _clean_text(row.get("correct_answer"))
    distractors = [
        _clean_text(row.get("distractor1")),
        _clean_text(row.get("distractor2")),
        _clean_text(row.get("distractor3")),
    ]
    if not q or not support or not correct or not all(distractors):
        return None
    if len({correct.lower(), *(d.lower() for d in distractors)}) < 4:
        return None
    if any(_has_forbidden_tokens(s) for s in (q, support, correct, *distractors)):
        return None
    if "<think>" in support.lower() or "</think>" in support.lower():
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None

    think_toks = count_tokens(tokenizer, support)
    if think_toks < min_think_tokens or think_toks > max_think_tokens:
        return None

    if num_options == 3:
        chosen_distractors = rng.sample(distractors, 2)
        letters: tuple[str, ...] = ("A", "B", "C")
        hint_letters = "(A), (B), or (C)"
    else:
        chosen_distractors = distractors
        letters = ("A", "B", "C", "D")
        hint_letters = "(A), (B), (C), or (D)"

    choices = [correct, *chosen_distractors]
    rng.shuffle(choices)
    correct_letter = letters[choices.index(correct)]
    opts_str = "\n".join(f"({ltr}) {txt}" for ltr, txt in zip(letters, choices))
    user_prompt = (
        f"{q}\n"
        f"Options:\n"
        f"{opts_str}\n"
        f"Respond with only the correct option letter, e.g. {hint_letters}, on the last line."
    )
    assistant_text = format_think_response(support, f"({correct_letter})")
    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12

    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": "sciq",
        "has_think": True,
    }
    return rec, think_toks, total_toks


def format_mc_replay_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "mc_replay",
    max_total_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format a raw MC-format completion replay example (no ChatML wrappers, matching eval_mc.py).

    Accepts rows with (`question` + `correct_answer`), (`ctx` + `endings` + `label`),
    (`goal` + `sol1`/`sol2` + `label`), or (`question`/`question_stem` + `choices` + `answerKey`).
    """
    prompt = ""
    completion = ""
    if "question" in row and "correct_answer" in row:
        q = _clean_text(row.get("question"))
        ans = _clean_text(row.get("correct_answer"))
        support = _clean_text(row.get("support"))
        if q and ans:
            if support:
                prompt = f"{support}\nQuestion: {q}\nAnswer:"
            else:
                prompt = f"Question: {q}\nAnswer:"
            completion = f" {ans}"
    elif ("ctx" in row or "ctx_a" in row) and "endings" in row and row.get("label") is not None:
        activity_label = _clean_text(row.get("activity_label"))
        ctx_a = _clean_text(row.get("ctx_a"))
        ctx_b = _clean_text(row.get("ctx_b"))
        if ctx_a or ctx_b:
            raw_ctx = f"{ctx_a} {ctx_b.capitalize()}".strip() if ctx_b else ctx_a
        else:
            raw_ctx = _clean_text(row.get("ctx"))
        if raw_ctx and activity_label:
            ctx = _clean_hellaswag(f"{activity_label}: {raw_ctx}")
        else:
            ctx = _clean_hellaswag(raw_ctx) if raw_ctx else ""
        endings = row.get("endings")
        try:
            lbl = int(row["label"])
        except (TypeError, ValueError):
            lbl = -1
        if ctx and isinstance(endings, list) and 0 <= lbl < len(endings):
            ans = _clean_hellaswag(_clean_text(endings[lbl]))
            if ans:
                prompt = ctx
                completion = f" {ans}"
    elif "goal" in row and "sol1" in row and "sol2" in row and row.get("label") is not None:
        goal = _clean_text(row.get("goal"))
        try:
            lbl = int(row["label"])
        except (TypeError, ValueError):
            lbl = -1
        if goal and lbl in (0, 1):
            ans = _clean_text(row["sol1"] if lbl == 0 else row["sol2"])
            if ans:
                prompt = f"Question: {goal}\nAnswer:"
                completion = f" {ans}"
    elif ("question_stem" in row or "question" in row) and isinstance(row.get("choices"), dict) and row.get("answerKey"):
        q = _clean_text(row.get("question_stem") or row.get("question"))
        choices = row["choices"]
        labels = choices.get("label")
        texts = choices.get("text")
        ans_key = _clean_text(row.get("answerKey"))
        if q and isinstance(labels, list) and isinstance(texts, list) and ans_key in labels:
            idx = labels.index(ans_key)
            if 0 <= idx < len(texts):
                ans = _clean_text(texts[idx])
                if ans:
                    prompt = f"Question: {q}\nAnswer:"
                    completion = f" {ans}"

    if not prompt or not completion:
        return None
    if _has_forbidden_tokens(prompt) or _has_forbidden_tokens(completion):
        return None
    if contamination_filter is not None:
        if (
            contamination_filter.is_contaminated(prompt)
            or contamination_filter.is_contaminated(completion)
            or contamination_filter.is_contaminated(f"{prompt}{completion}")
        ):
            return None
    total_toks = count_tokens(tokenizer, prompt) + count_tokens(tokenizer, completion)
    if total_toks < 4 or total_toks > max_total_tokens:
        return None

    rec = {
        "raw_prompt": prompt,
        "raw_completion": completion,
        "source": source_tag,
        "has_think": False,
    }
    return rec, 0, total_toks


def format_mc_chatml_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "mc_anchor",
    max_total_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format an MC/knowledge train row as a clean ChatML user/assistant turn (no raw unwrapped text)."""
    user_prompt = ""
    assistant_text = ""

    if "question" in row and "correct_answer" in row:
        q = _clean_text(row.get("question"))
        ans = _clean_text(row.get("correct_answer"))
        if q and ans:
            user_prompt = q
            assistant_text = ans
    elif ("ctx" in row or "ctx_a" in row) and "endings" in row and row.get("label") is not None:
        activity_label = _clean_text(row.get("activity_label"))
        ctx_a = _clean_text(row.get("ctx_a"))
        ctx_b = _clean_text(row.get("ctx_b"))
        if ctx_a or ctx_b:
            raw_ctx = f"{ctx_a} {ctx_b.capitalize()}".strip() if ctx_b else ctx_a
        else:
            raw_ctx = _clean_text(row.get("ctx"))
        if raw_ctx and activity_label:
            ctx = _clean_hellaswag(f"{activity_label}: {raw_ctx}")
        else:
            ctx = _clean_hellaswag(raw_ctx) if raw_ctx else ""
        endings = row.get("endings")
        try:
            lbl = int(row["label"])
        except (TypeError, ValueError):
            lbl = -1
        if ctx and isinstance(endings, list) and 0 <= lbl < len(endings):
            ans = _clean_hellaswag(_clean_text(endings[lbl]))
            if ans:
                user_prompt = f"Continue this passage naturally:\n{ctx}"
                assistant_text = ans
    elif "goal" in row and "sol1" in row and "sol2" in row and row.get("label") is not None:
        goal = _clean_text(row.get("goal"))
        sol1 = _clean_text(row.get("sol1"))
        sol2 = _clean_text(row.get("sol2"))
        try:
            lbl = int(row["label"])
        except (TypeError, ValueError):
            lbl = -1
        if goal and sol1 and sol2 and lbl in (0, 1):
            user_prompt = f"{goal}\n\nOption A: {sol1}\nOption B: {sol2}\nWhich option is better?"
            assistant_text = f"Option {'A' if lbl == 0 else 'B'}: {sol1 if lbl == 0 else sol2}"
    elif (
        ("question_stem" in row or "question" in row)
        and isinstance(row.get("choices"), dict)
        and row.get("answerKey")
    ):
        q = _clean_text(row.get("question_stem") or row.get("question"))
        choices = row["choices"]
        labels = choices.get("label")
        texts = choices.get("text")
        ans_key = _clean_text(row.get("answerKey"))
        if q and isinstance(labels, list) and isinstance(texts, list) and ans_key in labels:
            idx = labels.index(ans_key)
            if 0 <= idx < len(texts):
                ans = _clean_text(texts[idx])
                opts_str = "\n".join(
                    f"({lbl}) {_clean_text(txt)}" for lbl, txt in zip(labels, texts) if _clean_text(txt)
                )
                if ans and opts_str:
                    user_prompt = f"{q}\n\n{opts_str}"
                    assistant_text = f"({ans_key}) {ans}"

    if not user_prompt or not assistant_text:
        return None
    if _has_forbidden_tokens(user_prompt) or _has_forbidden_tokens(assistant_text):
        return None
    if "<think>" in assistant_text.lower() or "</think>" in assistant_text.lower():
        return None
    if contamination_filter is not None:
        if (
            contamination_filter.is_contaminated(user_prompt)
            or contamination_filter.is_contaminated(assistant_text)
            or contamination_filter.is_contaminated(f"{user_prompt} {assistant_text}")
        ):
            return None

    total_toks = count_tokens(tokenizer, user_prompt) + count_tokens(tokenizer, assistant_text) + 12
    if total_toks < 10 or total_toks > max_total_tokens:
        return None

    tag = source_tag if source_tag.endswith("_chatml") else f"{source_tag}_chatml"
    rec = {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": tag,
        "has_think": False,
    }
    return rec, 0, total_toks


def format_pretrain_replay_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "fineweb_edu_replay",
    min_tokens: int = 64,
    max_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format a raw FineWeb-Edu pretraining replay snippet (no ChatML wrappers)."""
    text = _clean_text(row.get("text"))
    if not text or _has_forbidden_tokens(text):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(text):
        return None
    toks = tokenizer.encode(text, add_special_tokens=False)
    if len(toks) < min_tokens:
        return None
    if len(toks) > max_tokens:
        toks = toks[:max_tokens]
        text = tokenizer.decode(toks, skip_special_tokens=False)
        if not text or _has_forbidden_tokens(text):
            return None
        if contamination_filter is not None and contamination_filter.is_contaminated(text):
            return None
    rec = {
        "text": text,
        "source": source_tag,
        "has_think": False,
    }
    return rec, 0, len(toks)


def _is_record_contaminated(rec: dict[str, Any], contamination_filter: ContaminationFilter) -> bool:
    """Check all text payload fields (`messages`, `raw_prompt`, `raw_completion`, `text`) for contamination."""
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                content = m.get("content", "")
                if content and contamination_filter.is_contaminated(str(content)):
                    return True
    raw_prompt = rec.get("raw_prompt")
    raw_comp = rec.get("raw_completion")
    if raw_prompt and contamination_filter.is_contaminated(str(raw_prompt)):
        return True
    if raw_comp and contamination_filter.is_contaminated(str(raw_comp)):
        return True
    if raw_prompt and raw_comp and contamination_filter.is_contaminated(f"{raw_prompt}{raw_comp}"):
        return True
    text = rec.get("text")
    if text and contamination_filter.is_contaminated(str(text)):
        return True
    return False


def format_smoltalk_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str,
    max_total_tokens: int = 1024,
    max_assistant_tokens: int = 512,
    filter_slop: bool = False,
    english_only: bool = False,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Filter and normalize one ChatML conversation (SmolTalk / No-Robots / etc.)."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None

    msgs: list[dict[str, str]] = []
    has_user = False
    has_assistant = False
    total_toks = 0

    for m in raw_msgs:
        if not isinstance(m, dict):
            return None
        role = _clean_text(m.get("role")).lower()
        content = _clean_text(m.get("content"))
        if role not in ("system", "user", "assistant"):
            return None
        if not content:
            return None
        if _has_forbidden_tokens(content):
            return None
        if "<think>" in content.lower() or "</think>" in content.lower():
            return None
        if english_only and not _is_mostly_english(content):
            return None
        if filter_slop:
            if role == "system" and _VERBOSE_SYSTEM_RE.search(content):
                return None
            if role == "assistant" and is_slop_chat_text(content):
                return None

        n_tok = count_tokens(tokenizer, content)
        if role == "assistant":
            if n_tok < 2 or n_tok > max_assistant_tokens:
                return None
            has_assistant = True
        elif role == "user":
            has_user = True
        total_toks += n_tok + 6
        if total_toks > max_total_tokens:
            return None
        msgs.append({"role": role, "content": content})

    if not (has_user and has_assistant):
        return None
    # Ensure conversation ends on an assistant turn.
    if msgs[-1]["role"] != "assistant":
        return None

    rec = {
        "messages": msgs,
        "source": source_tag,
        "has_think": False,
    }
    if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
        return None
    return rec, 0, total_toks


def _record_dedup_key(rec: dict[str, Any]) -> str:
    """Stable content hash for duplicate row detection (P2-16)."""
    import hashlib

    payload = json.dumps(rec.get("messages", []), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def _filter_pre_quota(
    stream: Iterator[tuple[dict[str, Any], int, int]],
    *,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Drop contaminated or overlength records before per-source/pool quota accounting."""
    for rec, think_toks, tot_toks in stream:
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks


def _iter_gsm8k(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    emitted = 0
    for row in ds:
        item = format_gsm8k_row(
            row,
            tokenizer,
            min_think_tokens=min_think_tokens,
            max_think_tokens=max_think_tokens,
            include_format_hint=True,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        rec, think_toks, tot_toks = item
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1
        if emitted >= limit:
            break


def _iter_svamp_train(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("ChilleD/SVAMP", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=1000)
    emitted = 0
    for row in ds:
        item = format_svamp_row(
            row,
            tokenizer,
            min_think_tokens=min(min_think_tokens, 10),
            max_think_tokens=max_think_tokens,
            include_format_hint=True,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        rec, think_toks, tot_toks = item
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1
        if emitted >= limit:
            break


def _iter_synthetic_reasoning(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    contamination_filter: Optional[ContaminationFilter] = None,
    families: tuple[str, ...] = SYNTHETIC_TASK_FAMILIES,
    use_tiered_synth: bool = False,
    math_synth_weight: float = 1.0,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Yield verified, contamination-free synthetic CoT traces across all reasoning families."""
    if limit <= 0:
        return
    rng = random.Random(seed + 777)
    emitted = 0
    attempts = 0
    max_attempts = max(limit * 6, 1000)
    min_tok_floor = 4 if use_tiered_synth else min(min_think_tokens, 10)
    while emitted < limit and attempts < max_attempts:
        attempts += 1
        if use_tiered_synth:
            tier = rng.choices([1, 2, 3], weights=[0.30, 0.40, 0.30], k=1)[0]
            allowed = [f for f in families if f in TIER_FAMILIES[tier]] or list(families)
            weights = [
                float(math_synth_weight) if f in ("arithmetic", "word_math") else 1.0
                for f in allowed
            ]
            fam = rng.choices(allowed, weights=weights, k=1)[0]
            ex = generate_verifiable_example(
                rng,
                family=fam,
                tier=tier,
                contamination_filter=contamination_filter,
            )
        else:
            fam = families[emitted % len(families)]
            ex = generate_verifiable_example(
                rng,
                family=fam,
                contamination_filter=contamination_filter,
            )
        rec = ex.to_sft_record(source_prefix="synth")
        think_toks = count_tokens(tokenizer, ex.think)
        if think_toks < min_tok_floor or think_toks > max_think_tokens:
            continue
        tot_toks = (
            count_tokens(tokenizer, rec["messages"][0]["content"])
            + count_tokens(tokenizer, rec["messages"][1]["content"])
            + 12
        )
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1


def _iter_metamath(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=4000)
    emitted = 0
    for row in ds:
        item = format_metamath_row(
            row,
            tokenizer,
            min_think_tokens=min_think_tokens,
            max_think_tokens=max_think_tokens,
            include_format_hint=True,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        rec, think_toks, tot_toks = item
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1
        if emitted >= limit:
            break


def _iter_orca_math(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=4000)
    emitted = 0
    for row in ds:
        item = format_orca_math_row(
            row,
            tokenizer,
            min_think_tokens=min_think_tokens,
            max_think_tokens=max_think_tokens,
            include_format_hint=True,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        rec, think_toks, tot_toks = item
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1
        if emitted >= limit:
            break


def _iter_sciq(
    tokenizer,
    limit: int,
    min_think_tokens: int,
    max_think_tokens: int,
    seed: int,
    num_options: int = 3,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_total_tokens: int = 0,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("allenai/sciq", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    rng = random.Random(seed + 303)
    emitted = 0
    for row in ds:
        item = format_sciq_row(
            row,
            tokenizer,
            rng=rng,
            min_think_tokens=min_think_tokens,
            max_think_tokens=max_think_tokens,
            num_options=num_options,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        rec, think_toks, tot_toks = item
        if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
            if counters is not None:
                counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
            continue
        if max_total_tokens > 0 and tot_toks > max_total_tokens:
            if counters is not None:
                counters["overlength_skipped"] = counters.get("overlength_skipped", 0) + 1
            continue
        yield rec, think_toks, tot_toks
        emitted += 1
        if emitted >= limit:
            break


# Clean MC train sources with known approximate train split sizes (total ~76k rows,
# comfortably covering `math-100m`'s 60k MC replay target with backfill headroom).
# Prefer parquet-backed PIQA mirrors first (datasets>=3 dropped legacy scripts like ybisk/piqa).
MC_REPLAY_SOURCES: tuple[tuple[str | tuple[str, ...], Optional[str], str, str, int], ...] = (
    ("Rowan/hellaswag", None, "train", "mc_replay_hellaswag", 39_905),
    (("baber/piqa", "lighteval/piqa", "ybisk/piqa"), None, "train", "mc_replay_piqa", 16_113),
    ("allenai/sciq", None, "train", "mc_replay_sciq", 11_679),
    ("allenai/openbookqa", "main", "train", "mc_replay_openbookqa", 4_957),
    ("allenai/ai2_arc", "ARC-Easy", "train", "mc_replay_arc_easy", 2_251),
    ("allenai/ai2_arc", "ARC-Challenge", "train", "mc_replay_arc_challenge", 1_119),
)


def _iter_single_mc_source(
    repo: str | tuple[str, ...],
    cfg_name: Optional[str],
    split: str,
    tag: str,
    tokenizer,
    seed: int,
    max_total_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
    chatml: bool = False,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    candidates = (repo,) if isinstance(repo, str) else tuple(repo)
    ds = None
    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            ds = load_dataset(cand, name=cfg_name, split=split, streaming=True)
            break
        except Exception as err:
            last_err = err
    if ds is None:
        raise RuntimeError(f"Failed to load MC replay dataset {candidates}: {last_err}")

    ds = ds.shuffle(seed=seed, buffer_size=2000)
    fmt_fn = format_mc_chatml_row if chatml else format_mc_replay_row
    for row in ds:
        item = fmt_fn(
            row,
            tokenizer,
            source_tag=tag,
            max_total_tokens=max_total_tokens,
            contamination_filter=contamination_filter,
        )
        if item is not None:
            yield item


def _iter_mc_replay(
    tokenizer,
    limit: int,
    seed: int,
    max_total_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
    chatml: bool = False,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Stream contamination-filtered MC replay across multiple train sets with full backfill.

    Uses proportional primary quotas without artificial per-source hard caps so larger
    sources (`hellaswag`, `piqa`, `sciq`) seamlessly backfill any shortfall up to `limit`.
    """
    if limit <= 0:
        return
    total_cap = sum(src[4] for src in MC_REPLAY_SOURCES)
    pool: list[tuple[Any, ...]] = []
    for idx, (repo, cfg_name, split, tag, approx_n) in enumerate(MC_REPLAY_SOURCES):
        primary_quota = min(approx_n, max(1, int(round(limit * (approx_n / float(total_cap))))))
        raw_it = _iter_single_mc_source(
            repo,
            cfg_name,
            split,
            tag,
            tokenizer,
            seed=seed + 400 + idx,
            max_total_tokens=max_total_tokens,
            contamination_filter=contamination_filter,
            chatml=chatml,
        )

        def _safe_source(inner_it=raw_it, src_tag=tag):
            # P1-28/P2-16: a dead mirror/source must not kill the whole build;
            # skip it with a warning so healthy sources backfill the quota.
            try:
                yield from inner_it
            except Exception as exc:
                print(
                    f"[prepare_sft][warn] MC replay source {src_tag} failed and was "
                    f"skipped: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        pool.append((tag, _safe_source(), primary_quota))
    yield from _round_robin_pool(pool, limit)


def _iter_pretrain_replay(
    tokenizer,
    limit: int,
    seed: int,
    max_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed + 500, buffer_size=2000)
    emitted = 0
    for row in ds:
        item = format_pretrain_replay_row(
            row,
            tokenizer,
            source_tag="fineweb_edu_replay",
            max_tokens=max_tokens,
            contamination_filter=contamination_filter,
        )
        if item is None:
            continue
        yield item
        emitted += 1
        if emitted >= limit:
            break


def _iter_smoltalk_subset(
    tokenizer,
    config_name: str,
    source_tag: str,
    limit: int,
    max_total_tokens: int,
    max_assistant_tokens: int,
    seed: int,
    filter_slop: bool = False,
    english_only: bool = False,
    repeat_passes: int = 1,
    contamination_filter: Optional[ContaminationFilter] = None,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    from datasets import load_dataset

    if limit <= 0:
        return
    emitted = 0
    passes = max(1, int(repeat_passes))
    seen_keys: set[str] = set()
    for p_idx in range(passes):
        ds = load_dataset("HuggingFaceTB/smoltalk", config_name, split="train", streaming=True)
        ds = ds.shuffle(seed=seed + p_idx * 997, buffer_size=2000)
        for row in ds:
            item = format_smoltalk_row(
                row,
                tokenizer,
                source_tag=source_tag,
                max_total_tokens=max_total_tokens,
                max_assistant_tokens=max_assistant_tokens,
                filter_slop=filter_slop,
                english_only=english_only,
            )
            if item is None:
                continue
            rec, think_toks, tot_toks = item
            # P2-16: repeat_passes must not emit duplicate conversations.
            key = _record_dedup_key(rec)
            if key in seen_keys:
                if counters is not None:
                    counters["duplicate_dropped"] = counters.get("duplicate_dropped", 0) + 1
                continue
            if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
                if counters is not None:
                    counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
                continue
            seen_keys.add(key)
            yield rec, think_toks, tot_toks
            emitted += 1
            if emitted >= limit:
                return


def _iter_no_robots(
    tokenizer,
    limit: int,
    max_total_tokens: int,
    max_assistant_tokens: int,
    seed: int,
    filter_slop: bool = True,
    english_only: bool = True,
    repeat_passes: int = 2,
    contamination_filter: Optional[ContaminationFilter] = None,
    counters: Optional[dict[str, int]] = None,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Stream human-written `HuggingFaceH4/no_robots` conversations."""
    from datasets import load_dataset

    if limit <= 0:
        return
    emitted = 0
    passes = max(1, int(repeat_passes))
    seen_keys: set[str] = set()
    for p_idx in range(passes):
        ds = load_dataset("HuggingFaceH4/no_robots", split="train", streaming=True)
        ds = ds.shuffle(seed=seed + p_idx * 997, buffer_size=2000)
        for row in ds:
            item = format_smoltalk_row(
                row,
                tokenizer,
                source_tag="no_robots",
                max_total_tokens=max_total_tokens,
                max_assistant_tokens=max_assistant_tokens,
                filter_slop=filter_slop,
                english_only=english_only,
            )
            if item is None:
                continue
            rec, think_toks, tot_toks = item
            key = _record_dedup_key(rec)
            if key in seen_keys:
                if counters is not None:
                    counters["duplicate_dropped"] = counters.get("duplicate_dropped", 0) + 1
                continue
            if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
                if counters is not None:
                    counters["contamination_hits"] = counters.get("contamination_hits", 0) + 1
                continue
            seen_keys.add(key)
            yield rec, think_toks, tot_toks
            emitted += 1
            if emitted >= limit:
                return


def _round_robin_pool(
    pool: list[tuple[Any, ...]],
    cap: int,
) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Interleave iterators while enforcing primary quotas before shortfall backfill.

    Each entry is `(name, iterator)` or `(name, iterator, primary_quota)`.
    Phase 1 round-robins across entries until each reaches its `primary_quota` (or exhausts).
    Phase 2 backfills any remaining shortfall up to `cap` from iterators that still have
    headroom beyond their primary quota.
    """
    if cap <= 0:
        return
    primary: list[list[Any]] = []
    backfill: list[tuple[str, Iterator[tuple[dict[str, Any], int, int]]]] = []
    for entry in pool:
        if len(entry) == 2:
            name, it = entry
            quota: Optional[int] = None
        else:
            name, it, quota = entry[0], entry[1], entry[2]
        if quota is not None and quota <= 0:
            backfill.append((name, it))
        else:
            primary.append([name, it, quota, 0])

    emitted = 0
    idx = 0
    while primary and emitted < cap:
        pos = idx % len(primary)
        slot = primary[pos]
        name, it, quota, cnt = slot
        try:
            item = next(it)
        except StopIteration:
            primary.pop(pos)
            continue
        yield item
        emitted += 1
        cnt += 1
        slot[3] = cnt
        if quota is not None and cnt >= quota:
            primary.pop(pos)
            backfill.append((name, it))
        else:
            idx = pos + 1

    b_idx = 0
    while backfill and emitted < cap:
        pos = b_idx % len(backfill)
        _, it = backfill[pos]
        try:
            item = next(it)
        except StopIteration:
            backfill.pop(pos)
            continue
        yield item
        emitted += 1
        b_idx = pos + 1


MC_EVAL_DECONTAM_TASKS: tuple[str, ...] = (
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "sciq",
)


def _add_mc_eval_decontam(
    cf: ContaminationFilter,
    tasks: Optional[list[str]] = None,
    *,
    limit_per_task: int = 0,
    verbose: bool = True,
) -> int:
    """Index exact eval_mc prompt wrapper strings into an existing filter (P1-28).

    Fail-closed: any requested MC eval task that fails to index raises instead of
    silently leaving the MC replay trough unconscious of eval overlap.
    """
    task_list = list(MC_EVAL_DECONTAM_TASKS if tasks is None else tasks)
    if not task_list:
        raise ValueError(
            "MC eval decontamination requires at least one MC eval task; refusing "
            "to silently skip MC decontamination"
        )
    scripts_dir = str(Path(__file__).resolve().parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import prepare_stage3_sft as p3

    indexed_rows = 0
    for task in task_list:
        n = 0
        try:
            from datasets import load_dataset

            ds_id, config, split, _field_fn = p3._eval_prompt_fields(task)
            ds = load_dataset(ds_id, config, split=split, streaming=True)
            for row in ds:
                if limit_per_task and n >= limit_per_task:
                    break
                texts = p3._eval_prompt_texts(task, row)
                if texts:
                    for text in texts:
                        cf.add_eval_text(text)
                    n += 1
            if n == 0:
                raise ValueError(f"indexed 0 rows from {ds_id}/{split}")
            indexed_rows += n
            if verbose:
                print(
                    f"[prepare_sft][decontam] MC {task}: indexed {n} eval prompts "
                    f"from {ds_id}/{split}",
                    flush=True,
                )
        except Exception as exc:
            raise ValueError(
                f"[prepare_sft][decontam] MC eval task {task!r} failed to index "
                f"({type(exc).__name__}: {exc}); failing closed instead of building "
                f"MC replay without eval decontamination coverage"
            ) from exc
    if indexed_rows <= 0:
        raise ValueError(
            "MC eval decontamination indexed 0 rows; failing closed"
        )
    return indexed_rows


def build_sft_reasoning_dataset(
    out_path: Path,
    total_examples: Optional[int] = None,
    reasoning_ratio: Optional[float] = None,
    smoltalk_ratio: Optional[float] = None,
    mc_replay_ratio: Optional[float] = None,
    pretrain_replay_ratio: Optional[float] = None,
    synth_reasoning_frac: Optional[float] = None,
    sciq_num_options: int = 3,
    min_think_tokens: int = 15,
    max_think_tokens: Optional[int] = None,
    max_chat_tokens: Optional[int] = None,
    max_chat_assistant_tokens: Optional[int] = None,
    max_pretrain_tokens: int = 512,
    max_total_tokens: Optional[int] = None,
    shuffle_buffer_size: int = 2000,
    seed: int = 42,
    eval_cache_dir: Optional[str] = None,
    contamination_filter: Optional[ContaminationFilter] = None,
    disable_contamination_filter: bool = False,
    offline_synth_only: bool = False,
    preset: str = "default",
    use_tiered_synth: Optional[bool] = None,
    math_synth_weight: Optional[float] = None,
    mc_eval_tasks: Optional[Iterable[str]] = None,
    mc_eval_limit_per_task: int = 0,
    tokenizer=None,
) -> dict[str, Any]:
    """Stream, filter, interleave, and write the curated Stage 3 SFT v2 JSONL mix.

    Presets:
      - `default`: 120k examples (~25-30M tok), 50% reasoning / 25% SmolTalk / 15% MC / 10% pretrain
      - `math-100m`: 400k examples (~80-100M tok), 55% math-heavy reasoning (SVAMP + GSM8K +
        MetaMath + Orca-Math + tiered synthetic math/logic) / 20% SmolTalk / 15% MC / 10% pretrain
      - `chat-40m`: 210k examples (~35-45M tok), 54% crisp multi-turn/human chat (No-Robots +
        Everyday + SmolTalk constraints/rewrite/summarize/systemchats/openhermes, zero magpie) /
        22% concise `<think>` reasoning (GSM8K + SVAMP + Orca-Math + SciQ + tiered synth) /
        24% ChatML-wrapped MC/knowledge anchor (zero raw unwrapped FineWeb replay)
    """
    if preset not in SFT_PRESETS:
        raise ValueError(f"Unknown SFT preset: {preset!r} (expected one of {sorted(SFT_PRESETS)})")
    p_cfg = SFT_PRESETS[preset]
    total_examples_val = int(p_cfg["total_examples"] if total_examples is None else total_examples)
    reasoning_ratio_val = float(p_cfg["reasoning_ratio"] if reasoning_ratio is None else reasoning_ratio)
    smoltalk_ratio_val = float(p_cfg["smoltalk_ratio"] if smoltalk_ratio is None else smoltalk_ratio)
    mc_replay_ratio_val = float(p_cfg["mc_replay_ratio"] if mc_replay_ratio is None else mc_replay_ratio)
    pretrain_replay_ratio_val = float(
        p_cfg["pretrain_replay_ratio"] if pretrain_replay_ratio is None else pretrain_replay_ratio
    )
    synth_reasoning_frac_val = float(
        p_cfg["synth_reasoning_frac"] if synth_reasoning_frac is None else synth_reasoning_frac
    )
    use_tiered_val = bool(p_cfg["use_tiered_synth"] if use_tiered_synth is None else use_tiered_synth)
    math_synth_weight_val = float(
        p_cfg["math_synth_weight"] if math_synth_weight is None else math_synth_weight
    )
    mc_chatml_val = bool(p_cfg.get("mc_chatml", False))
    filter_chat_slop_val = bool(p_cfg.get("filter_chat_slop", False))
    max_think_tokens_val = int(
        p_cfg.get("max_think_tokens", 512) if max_think_tokens is None else max_think_tokens
    )
    max_chat_tokens_val = int(
        p_cfg.get("max_chat_tokens", 1024) if max_chat_tokens is None else max_chat_tokens
    )
    max_chat_assistant_tokens_val = int(
        p_cfg.get("max_chat_assistant_tokens", 512)
        if max_chat_assistant_tokens is None
        else max_chat_assistant_tokens
    )
    max_total_tokens_val = int(
        p_cfg.get("max_total_tokens", 2048) if max_total_tokens is None else max_total_tokens
    )

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer()

    mc_eval_items_indexed = 0
    if disable_contamination_filter:
        contamination_filter = None
    elif contamination_filter is not None:
        # P1-28: fail-closed guard for caller-provided filters too.
        if getattr(contamination_filter, "num_eval_items", 0) <= 0:
            raise ValueError(
                "contamination_filter was provided with 0 eval items; refusing to "
                "build SFT data with an inactive decontamination guard. Load eval "
                "items first or set disable_contamination_filter=True explicitly."
            )
        contamination_filter.fail_closed = True
        if not offline_synth_only:
            mc_tasks = (
                list(MC_EVAL_DECONTAM_TASKS)
                if mc_eval_tasks is None
                else [str(t).strip() for t in mc_eval_tasks if str(t).strip()]
            )
            mc_eval_items_indexed = _add_mc_eval_decontam(
                contamination_filter,
                mc_tasks,
                limit_per_task=mc_eval_limit_per_task,
                verbose=True,
            )
    else:
        eff_eval_cache_dir = ""
        if eval_cache_dir is not None and eval_cache_dir != "":
            if not Path(eval_cache_dir).is_dir():
                raise FileNotFoundError(
                    f"Explicit eval_cache_dir does not exist: {eval_cache_dir!r}"
                )
            eff_eval_cache_dir = eval_cache_dir
        elif eval_cache_dir is None:
            if Path(DEFAULT_EVAL_CACHE_DIR).is_dir():
                eff_eval_cache_dir = DEFAULT_EVAL_CACHE_DIR
            else:
                raise FileNotFoundError(
                    f"Default eval cache dir {DEFAULT_EVAL_CACHE_DIR!r} does not exist while "
                    "contamination filtering is enabled. Pass --eval-cache-dir <dir> or "
                    "--no-contamination-filter to explicitly disable it."
                )
        else:
            raise FileNotFoundError(
                "eval_cache_dir is empty while contamination filtering is enabled. "
                "Pass --eval-cache-dir <dir> or --no-contamination-filter to explicitly disable it."
            )

        if eff_eval_cache_dir:
            # P1-6: fail closed. When decontamination is active (explicit or default
            # eval cache dir), an index that loads 0 eval items must abort instead of
            # silently disabling the guard; --no-contamination-filter is the explicit
            # opt-out (handled above via disable_contamination_filter).
            contamination_filter = ContaminationFilter(fail_closed=True)
            loaded_eval = contamination_filter.load_eval_cache_dir(eff_eval_cache_dir)
            if loaded_eval <= 0:
                raise ValueError(
                    f"eval cache dir {eff_eval_cache_dir!r} loaded 0 eval prompts; the "
                    f"contamination guard would be silently INACTIVE. Pass a directory "
                    f"with eval_reasoning.py JSON caches via --eval-cache-dir, or pass "
                    f"--no-contamination-filter to explicitly disable decontamination."
                )
            print(
                f"[prepare_sft] loaded {loaded_eval:,d} eval prompts from {eff_eval_cache_dir} "
                f"for zero-contamination filtering",
                flush=True,
            )
            if not offline_synth_only:
                # P1-28: the legacy builder previously indexed zero MC eval items.
                # Index exact eval_mc wrapper strings for every MC replay/QA stream.
                mc_tasks = (
                    list(MC_EVAL_DECONTAM_TASKS)
                    if mc_eval_tasks is None
                    else [str(t).strip() for t in mc_eval_tasks if str(t).strip()]
                )
                mc_eval_items_indexed = _add_mc_eval_decontam(
                    contamination_filter,
                    mc_tasks,
                    limit_per_task=mc_eval_limit_per_task,
                    verbose=True,
                )

    drop_counters: dict[str, int] = {"contamination_hits": 0, "overlength_skipped": 0}
    eff_chat_max_tokens = (
        min(max_chat_tokens_val, max_total_tokens_val)
        if max_total_tokens_val > 0
        else max_chat_tokens_val
    )
    eff_mc_max_tokens = min(512, max_total_tokens_val) if max_total_tokens_val > 0 else 512
    eff_pretrain_max_tokens = (
        min(max_pretrain_tokens, max_total_tokens_val)
        if max_total_tokens_val > 0
        else max_pretrain_tokens
    )

    if offline_synth_only:
        target_reasoning = int(total_examples_val)
        target_chat = 0
        target_mc_replay = 0
        target_pretrain_replay = 0
        ratios = [1.0, 0.0, 0.0, 0.0]
        reasoning_iters: list[tuple[Any, ...]] = [
            (
                "synth_reasoning",
                _iter_synthetic_reasoning(
                    tokenizer,
                    target_reasoning,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 5,
                    contamination_filter=contamination_filter,
                    use_tiered_synth=use_tiered_val,
                    math_synth_weight=math_synth_weight_val,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
            ),
        ]
        chat_iters: list[tuple[Any, ...]] = []
    else:
        ratios = [
            max(0.0, reasoning_ratio_val),
            max(0.0, smoltalk_ratio_val),
            max(0.0, mc_replay_ratio_val),
            max(0.0, pretrain_replay_ratio_val),
        ]
        ratio_sum = sum(ratios)
        if ratio_sum <= 0.0:
            raise ValueError("Sum of dataset mix ratios must be > 0")
        ratios = [r / ratio_sum for r in ratios]

        target_reasoning = int(round(total_examples_val * ratios[0]))
        target_chat = int(round(total_examples_val * ratios[1]))
        target_mc_replay = int(round(total_examples_val * ratios[2]))
        target_pretrain_replay = max(
            0, total_examples_val - target_reasoning - target_chat - target_mc_replay
        )

        # Reasoning quotas: verified synthetic skill families + GSM8K/SVAMP/SciQ train + Orca (+ MetaMath for default/math-100m).
        synth_frac = min(1.0, max(0.0, synth_reasoning_frac_val))
        q_synth = int(round(target_reasoning * synth_frac))
        hf_reason = max(0, target_reasoning - q_synth)

        if preset == "chat-40m":
            q_gsm8k = min(7_000, int(round(hf_reason * 0.30)))
            q_svamp = min(700, max(1, int(round(hf_reason * 0.04))) if hf_reason >= 10 else 0)
            q_sciq = min(4_000, int(round(hf_reason * 0.17)))
            rem_reason = max(0, hf_reason - q_gsm8k - q_svamp - q_sciq)
            q_metamath = 0
            q_orca = rem_reason
            headroom = q_gsm8k + q_svamp + q_sciq
        else:
            q_gsm8k = min(7_500, int(round(hf_reason * 0.18)))
            q_svamp = min(700, max(700, int(round(hf_reason * 0.05))) if preset == "math-100m" and hf_reason >= 700 else int(round(hf_reason * 0.05)))
            q_sciq = min(5_000 if preset == "math-100m" else 7_500, int(round(hf_reason * (0.05 if preset == "math-100m" else 0.15))))
            rem_reason = max(0, hf_reason - q_gsm8k - q_svamp - q_sciq)
            q_metamath = rem_reason // 2
            q_orca = rem_reason - q_metamath
            # Allow metamath / orca_math headroom so shortfalls in gsm8k/svamp/sciq are topped up.
            headroom = q_gsm8k + q_svamp + q_sciq

        reasoning_iters = [
            (
                "synth_reasoning",
                _iter_synthetic_reasoning(
                    tokenizer,
                    q_synth,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 5,
                    contamination_filter=contamination_filter,
                    use_tiered_synth=use_tiered_val,
                    math_synth_weight=math_synth_weight_val,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
                q_synth,
            ),
            (
                "gsm8k",
                _iter_gsm8k(
                    tokenizer,
                    q_gsm8k,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 1,
                    contamination_filter=contamination_filter,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
                q_gsm8k,
            ),
            (
                "svamp_train",
                _iter_svamp_train(
                    tokenizer,
                    q_svamp,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 6,
                    contamination_filter=contamination_filter,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
                q_svamp,
            ),
            (
                "sciq",
                _iter_sciq(
                    tokenizer,
                    q_sciq,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 2,
                    num_options=sciq_num_options,
                    contamination_filter=contamination_filter,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
                q_sciq,
            ),
        ]
        if q_metamath > 0:
            reasoning_iters.append(
                (
                    "metamath",
                    _iter_metamath(
                        tokenizer,
                        q_metamath + headroom,
                        min_think_tokens,
                        max_think_tokens_val,
                        seed + 3,
                        contamination_filter=contamination_filter,
                        max_total_tokens=max_total_tokens_val,
                        counters=drop_counters,
                    ),
                    q_metamath,
                )
            )
        reasoning_iters.append(
            (
                "orca_math",
                _iter_orca_math(
                    tokenizer,
                    q_orca + headroom,
                    min_think_tokens,
                    max_think_tokens_val,
                    seed + 4,
                    contamination_filter=contamination_filter,
                    max_total_tokens=max_total_tokens_val,
                    counters=drop_counters,
                ),
                q_orca,
            )
        )

        if preset == "chat-40m":
            # Crisp, zero-magpie conversational & human-written chat mix.
            q_everyday = min(9_040, int(round(target_chat * 0.09)))
            q_no_robots = min(19_000, int(round(target_chat * 0.18)))
            q_constraints = min(16_000, int(round(target_chat * 0.14)))
            q_rewrite = min(12_000, int(round(target_chat * 0.09)))
            q_summarize = min(12_000, int(round(target_chat * 0.09)))
            q_systemchats = min(12_000, int(round(target_chat * 0.09)))
            q_openhermes = max(
                0,
                target_chat
                - q_everyday
                - q_no_robots
                - q_constraints
                - q_rewrite
                - q_summarize
                - q_systemchats,
            )
            chat_iters = [
                (
                    "smoltalk_everyday",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "everyday-conversations",
                        "smoltalk_everyday",
                        q_everyday,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 11,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        repeat_passes=4,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_everyday,
                ),
                (
                    "no_robots",
                    _iter_no_robots(
                        tokenizer,
                        q_no_robots,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 17,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        repeat_passes=2,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_no_robots,
                ),
                (
                    "smoltalk_constraints",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-constraints",
                        "smoltalk_constraints",
                        q_constraints,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 12,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_constraints,
                ),
                (
                    "smoltalk_rewrite",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-rewrite",
                        "smoltalk_rewrite",
                        q_rewrite,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 13,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_rewrite,
                ),
                (
                    "smoltalk_summarize",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-summarize",
                        "smoltalk_summarize",
                        q_summarize,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 14,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_summarize,
                ),
                (
                    "smoltalk_systemchats",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "systemchats-30k",
                        "smoltalk_systemchats",
                        q_systemchats,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 18,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_systemchats,
                ),
                (
                    "smoltalk_openhermes",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "openhermes-100k",
                        "smoltalk_openhermes",
                        q_openhermes + 8_000,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 16,
                        filter_slop=filter_chat_slop_val,
                        english_only=True,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_openhermes,
                ),
            ]
        else:
            # General chat quotas across SmolTalk configs (default / math-100m).
            q_everyday = min(2_260, int(round(target_chat * 0.04)))
            q_constraints = min(4_000, int(round(target_chat * 0.07)))
            q_rewrite = min(4_000, int(round(target_chat * 0.07)))
            q_summarize = min(4_000, int(round(target_chat * 0.07)))
            rem_chat = max(0, target_chat - q_everyday - q_constraints - q_rewrite - q_summarize)
            q_magpie = int(round(rem_chat * 0.75))
            q_openhermes = max(0, rem_chat - q_magpie)

            chat_iters = [
                (
                    "smoltalk_everyday",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "everyday-conversations",
                        "smoltalk_everyday",
                        q_everyday,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 11,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_everyday,
                ),
                (
                    "smoltalk_constraints",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-constraints",
                        "smoltalk_constraints",
                        q_constraints,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 12,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_constraints,
                ),
                (
                    "smoltalk_rewrite",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-rewrite",
                        "smoltalk_rewrite",
                        q_rewrite,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 13,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_rewrite,
                ),
                (
                    "smoltalk_summarize",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-summarize",
                        "smoltalk_summarize",
                        q_summarize,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 14,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_summarize,
                ),
                (
                    "smoltalk_magpie",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "smol-magpie-ultra",
                        "smoltalk_magpie",
                        q_magpie + 5_000,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 15,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_magpie,
                ),
                (
                    "smoltalk_openhermes",
                    _iter_smoltalk_subset(
                        tokenizer,
                        "openhermes-100k",
                        "smoltalk_openhermes",
                        q_openhermes + 5_000,
                        eff_chat_max_tokens,
                        max_chat_assistant_tokens_val,
                        seed + 16,
                        contamination_filter=contamination_filter,
                        counters=drop_counters,
                    ),
                    q_openhermes,
                ),
            ]

    reason_stream = _round_robin_pool(reasoning_iters, target_reasoning)
    chat_stream = _round_robin_pool(chat_iters, target_chat)
    mc_replay_stream = _iter_mc_replay(
        tokenizer,
        target_mc_replay,
        seed=seed,
        max_total_tokens=eff_mc_max_tokens,
        contamination_filter=contamination_filter,
        chatml=mc_chatml_val,
    )
    pretrain_replay_stream = _iter_pretrain_replay(
        tokenizer,
        target_pretrain_replay,
        seed=seed,
        max_tokens=eff_pretrain_max_tokens,
        contamination_filter=contamination_filter,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")

    rng = random.Random(seed)
    buf: list[str] = []
    source_counts: Counter[str] = Counter()
    source_tokens: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    think_lengths: list[int] = []
    total_written = 0
    total_tokens = 0
    contamination_hits = 0
    overlength_skipped = 0
    t0 = time.perf_counter()

    def _emit_line(f_out, line: str) -> None:
        if shuffle_buffer_size <= 1:
            f_out.write(line)
            return
        if len(buf) < shuffle_buffer_size:
            buf.append(line)
        else:
            pick = rng.randrange(len(buf))
            f_out.write(buf[pick])
            buf[pick] = line

    active_streams: list[tuple[str, Iterator[tuple[dict[str, Any], int, int]], float]] = []
    if target_reasoning > 0:
        active_streams.append(("reasoning", reason_stream, ratios[0]))
    if target_chat > 0:
        active_streams.append(("smoltalk", chat_stream, ratios[1]))
    if target_mc_replay > 0:
        active_streams.append(("mc_replay", mc_replay_stream, ratios[2]))
    if target_pretrain_replay > 0:
        active_streams.append(("pretrain_replay", pretrain_replay_stream, ratios[3]))

    pool_emitted: Counter[str] = Counter()

    try:
        with tmp_path.open("w", encoding="utf-8") as f_out:
            while active_streams:
                # Pick the active pool most behind its target ratio for smooth interleaving.
                pick_idx = max(
                    range(len(active_streams)),
                    key=lambda i: active_streams[i][2] * (total_written + 1) - pool_emitted[active_streams[i][0]],
                )
                pool_name, stream_it, _ = active_streams[pick_idx]
                try:
                    rec, think_toks, tot_toks = next(stream_it)
                except StopIteration:
                    active_streams.pop(pick_idx)
                    continue

                if contamination_filter is not None and _is_record_contaminated(rec, contamination_filter):
                    contamination_hits += 1
                    continue
                if max_total_tokens_val > 0 and tot_toks > max_total_tokens_val:
                    overlength_skipped += 1
                    continue

                pool_emitted[pool_name] += 1
                src = rec["source"]
                source_counts[src] += 1
                source_tokens[src] += tot_toks
                if "tier" in rec:
                    tier_counts[str(rec["tier"])] += 1
                total_tokens += tot_toks
                if think_toks > 0:
                    think_lengths.append(think_toks)
                _emit_line(f_out, json.dumps(rec, ensure_ascii=False) + "\n")
                total_written += 1

                if total_written % 20_000 == 0:
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[prepare_sft] {total_written:,d}/{total_examples_val:,d} examples "
                        f"({total_tokens / 1e6:.1f}M est tokens, {total_written / dt:,.0f} ex/s)",
                        flush=True,
                    )

            rng.shuffle(buf)
            for line in buf:
                f_out.write(line)
            buf.clear()
        if total_written > 0:
            os.replace(tmp_path, out_path)
        else:
            print(
                f"[prepare_sft] WARNING: 0 examples written; preserving existing {out_path}",
                flush=True,
            )
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    quota_shortfall = max(0, int(total_examples_val) - int(total_written))
    if quota_shortfall > 0 and int(total_examples_val) > 0:
        print(
            f"[prepare_sft][warn] quota shortfall: wrote {total_written:,d}/"
            f"{int(total_examples_val):,d} requested examples (short by "
            f"{quota_shortfall:,d}); pools exhausted after filtering",
            flush=True,
        )

    think_lengths.sort()
    reasoning_count = len(think_lengths)
    chat_count = total_written - reasoning_count
    think_stats = {
        "count": reasoning_count,
        "min": think_lengths[0] if think_lengths else 0,
        "p50": round(_percentile(think_lengths, 50.0), 1),
        "p90": round(_percentile(think_lengths, 90.0), 1),
        "p99": round(_percentile(think_lengths, 99.0), 1),
        "max": think_lengths[-1] if think_lengths else 0,
    }
    stats = {
        "output_path": str(out_path),
        "preset": preset,
        "total_examples": total_written,
        "requested_total_examples": int(total_examples_val),
        "quota_shortfall": int(quota_shortfall),
        "mc_eval_items_indexed": int(mc_eval_items_indexed),
        "reasoning_examples": reasoning_count,
        "chat_examples": chat_count,
        "reasoning_frac": round(reasoning_count / max(1, total_written), 4),
        "est_total_tokens": total_tokens,
        "contamination_hits": contamination_hits + drop_counters["contamination_hits"],
        "overlength_skipped": overlength_skipped + drop_counters["overlength_skipped"],
        "source_counts": dict(sorted(source_counts.items())),
        "source_tokens": dict(sorted(source_tokens.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
        "think_token_stats": think_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    stats_path = out_path.with_suffix(out_path.suffix + ".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print("\n=== Stage 3 Reasoning SFT Mix Summary ===", flush=True)
    print(f"output: {out_path}", flush=True)
    print(
        f"total: {total_written:,d} examples "
        f"(reasoning={reasoning_count:,d} [{stats['reasoning_frac']*100:.1f}%], "
        f"chat={chat_count:,d} [{(1-stats['reasoning_frac'])*100:.1f}%])",
        flush=True,
    )
    print(f"est_total_tokens: {total_tokens:,d} ({total_tokens / 1e6:.2f}M)", flush=True)
    print("source breakdown:", flush=True)
    for src, cnt in sorted(source_counts.items(), key=lambda kv: -kv[1]):
        pct = 100.0 * cnt / max(1, total_written)
        mtok = source_tokens[src] / 1e6
        print(f"  - {src:22s}: {cnt:7,d} ({pct:5.1f}%) | {mtok:5.2f}M tok", flush=True)
    print(
        f"think_tokens: min={think_stats['min']} p50={think_stats['p50']} "
        f"p90={think_stats['p90']} p99={think_stats['p99']} max={think_stats['max']}",
        flush=True,
    )
    print(f"elapsed: {stats['elapsed_sec']}s", flush=True)
    return stats


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Stage 3 Reasoning SFT JSONL dataset")
    p.add_argument(
        "--preset",
        type=str,
        default="default",
        choices=sorted(SFT_PRESETS.keys()),
        help=(
            "Dataset mix preset ('default', 'math-100m', or 'chat-40m' targeting "
            "~35-45M balanced chat+reasoning tokens)"
        ),
    )
    p.add_argument(
        "--out",
        type=str,
        default="/var/tmp/le50m_sft/sft_reasoning_mix.jsonl",
        help="Output JSONL path",
    )
    p.add_argument("--total-examples", type=int, default=None)
    p.add_argument("--reasoning-ratio", type=float, default=None)
    p.add_argument("--smoltalk-ratio", type=float, default=None)
    p.add_argument("--mc-replay-ratio", type=float, default=None)
    p.add_argument("--pretrain-replay-ratio", type=float, default=None)
    p.add_argument(
        "--synth-reasoning-frac",
        type=float,
        default=None,
        help="Fraction of the reasoning pool from verified synthetic arithmetic/word/bool/nav/track3 generators",
    )
    p.add_argument("--sciq-num-options", type=int, default=3, choices=[3, 4])
    p.add_argument("--min-think-tokens", type=int, default=15)
    p.add_argument(
        "--max-think-tokens",
        type=int,
        default=None,
        help="Max BPE tokens inside <think>...</think> for SFT reasoning rows (default: preset "
        "value, 512 for default/math-100m). Aligned with the 512-token on-policy budget of "
        "train_grpo.py / generate_rft_rollouts.py / eval_reasoning.py so SFT never teaches "
        "unproducible 513-1024-token thinks (P1-11).",
    )
    p.add_argument("--max-chat-tokens", type=int, default=None)
    p.add_argument("--max-chat-assistant-tokens", type=int, default=None)
    p.add_argument("--max-pretrain-tokens", type=int, default=512)
    p.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Filter out examples exceeding this total token length (0 = disabled; defaults per preset)",
    )
    p.add_argument("--shuffle-buffer", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--eval-cache-dir",
        type=str,
        default=None,
        help=(
            "eval_reasoning.py cache dir for strict zero-contamination filtering "
            f"(defaults to {DEFAULT_EVAL_CACHE_DIR!r} when that directory exists)"
        ),
    )
    p.add_argument(
        "--no-contamination-filter",
        action="store_true",
        help="Explicitly disable eval-cache contamination filtering",
    )
    p.add_argument(
        "--offline-synth-only",
        action="store_true",
        help="Generate 100%% offline verified synthetic reasoning dataset without HF downloads",
    )
    args = p.parse_args(argv)
    if args.no_contamination_filter:
        args.eval_cache_dir = ""
    elif args.eval_cache_dir is not None:
        if not args.eval_cache_dir or not Path(args.eval_cache_dir).is_dir():
            raise FileNotFoundError(
                f"Explicit --eval-cache-dir does not exist: {args.eval_cache_dir!r}"
            )
    else:
        if Path(DEFAULT_EVAL_CACHE_DIR).is_dir():
            args.eval_cache_dir = DEFAULT_EVAL_CACHE_DIR
        else:
            args.eval_cache_dir = None
    p_cfg = SFT_PRESETS[args.preset]
    if args.total_examples is None:
        args.total_examples = int(p_cfg["total_examples"])
    if args.reasoning_ratio is None:
        args.reasoning_ratio = float(p_cfg["reasoning_ratio"])
    if args.smoltalk_ratio is None:
        args.smoltalk_ratio = float(p_cfg["smoltalk_ratio"])
    if args.mc_replay_ratio is None:
        args.mc_replay_ratio = float(p_cfg["mc_replay_ratio"])
    if args.pretrain_replay_ratio is None:
        args.pretrain_replay_ratio = float(p_cfg["pretrain_replay_ratio"])
    if args.synth_reasoning_frac is None:
        args.synth_reasoning_frac = float(p_cfg["synth_reasoning_frac"])
    args.use_tiered_synth = bool(p_cfg["use_tiered_synth"])
    args.math_synth_weight = float(p_cfg["math_synth_weight"])
    if args.max_think_tokens is None:
        args.max_think_tokens = int(p_cfg.get("max_think_tokens", 512))
    if args.max_chat_tokens is None:
        args.max_chat_tokens = int(p_cfg.get("max_chat_tokens", 1024))
    if args.max_chat_assistant_tokens is None:
        args.max_chat_assistant_tokens = int(p_cfg.get("max_chat_assistant_tokens", 512))
    if args.max_total_tokens is None:
        args.max_total_tokens = int(p_cfg.get("max_total_tokens", 2048))
    return args


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    build_sft_reasoning_dataset(
        out_path=Path(args.out),
        total_examples=args.total_examples,
        reasoning_ratio=args.reasoning_ratio,
        smoltalk_ratio=args.smoltalk_ratio,
        mc_replay_ratio=args.mc_replay_ratio,
        pretrain_replay_ratio=args.pretrain_replay_ratio,
        synth_reasoning_frac=args.synth_reasoning_frac,
        sciq_num_options=args.sciq_num_options,
        min_think_tokens=args.min_think_tokens,
        max_think_tokens=args.max_think_tokens,
        max_chat_tokens=args.max_chat_tokens,
        max_chat_assistant_tokens=args.max_chat_assistant_tokens,
        max_pretrain_tokens=args.max_pretrain_tokens,
        max_total_tokens=args.max_total_tokens,
        shuffle_buffer_size=args.shuffle_buffer,
        seed=args.seed,
        eval_cache_dir=args.eval_cache_dir,
        disable_contamination_filter=args.no_contamination_filter,
        offline_synth_only=args.offline_synth_only,
        preset=args.preset,
        use_tiered_synth=args.use_tiered_synth,
        math_synth_weight=args.math_synth_weight,
    )


if __name__ == "__main__":
    main()
