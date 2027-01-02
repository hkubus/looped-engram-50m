#!/usr/bin/env python3
"""Stage 3 two-stage SFT dataset builder (Stage 3a General Instruct + Stage 3b Distilled Reasoning).

Why two stages: MobileLLM-R1 showed joint general+reasoning SFT drops GSM8K 68.5 -> 53.1,
so Stage 3 MUST be two distinct sequential runs (3a then 3b), each with its own dataset.

Design constraints (ct124, 10 GiB RAM):
  - Every HuggingFace source is read with `streaming=True`; nothing is downloaded whole.
  - Bounded memory: only per-source caps (`--limit`, `--max-per-source`) and a shuffle
    buffer are held in RAM; the output is written incrementally as JSONL.

Small-model trace hygiene (critical for 50M/100M):
  - `--max-assistant-tokens` caps assistant turn length (default 384 for 3a, 768 for 3b)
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

Stage 3a replay inside Stage 3b:
  - `--stage3a-replay-frac` (default 0.15, range [0.0, 0.5], 0.0 disables) mixes a
    deterministic general-instruct replay slice from `stage3a.jsonl` (found in
    `--out-dir` or `--replay-from`) into the freshly built `stage3b.jsonl`, guarding
    against catastrophic forgetting of 3a chat behavior during 3b. Replay rows are
    verbatim stage3a records (identical ChatML formatting), re-validated with the
    full build-time hygiene suite (`--replay-full-hygiene`, default on) and
    re-decontaminated, then shuffled with the reasoning rows. Draws are TOPPED UP
    from the stage3a pool after hygiene filtering so the written replay ratio meets
    the requested target whenever the pool has enough valid rows; if the pool is
    exhausted the manifest records `replay_target_met: false` and a warning is
    printed (never silent). Exact replay counts/fraction are recorded under
    `replay` in `stage3b_manifest.json`.

Raw-text + MC replay (both stages):
  - `--raw-text-replay-frac` (default 0.25) mixes raw pretraining-text replay rows
    (`{"raw_text": ..., "source": "raw_text_replay"}`, no ChatML wrappers) into
    BOTH stage JSONLs, from local files (`--raw-text-files`) or HF streaming
    (`--raw-text-hf-dataset`, default HuggingFaceFW/fineweb-edu sample-10BT train).
  - `--mc-replay-frac` (default 0.05) mixes multiple-choice replay rows
    (`{"raw_prompt": ..., "raw_completion": ..., "source": "mc_replay",
    "eval_task": "chat"}`) into BOTH stage JSONLs, from local JSONL files
    (`--mc-replay-files`) or the built-in HF train-split MC sources. Both schemas
    are consumed natively by train_sft.encode_sft_record. Replay rows always carry
    an explicit `source`; `eval_task` is `"chat"` or omitted, never `"gsm8k"`.

Unified Stage 3b math contract + staged curriculum:
  - `--math-format plain|think` (default `plain`): every `#### N`-contract math row
    (arithmetic drills, svamp, metamath, orca_math, gsm8k) shares ONE answer format.
    `plain` = clean steps + `#### N` tail with NO `<think>` tags; `think` wraps ALL
    of them identically in `<think>...</think>\n#### N`.
  - Tier 1 `arithmetic_tier1`: Python-generated exact 1-3 digit drills (add, sub,
    mul, exact division, 2-step expressions); gold computed with exact Python int
    arithmetic and re-verified by evaluating the problem expression at format time
    (`eval_task="gsm8k"`, `tier=1`).
  - Tier 2: short 1-step svamp/metamath/orca_math rows (<=256 assistant tokens,
    `eval_task="gsm8k"`, `tier=2`).
  - Tier 3: gsm8k-train rows (<=384 assistant tokens, `eval_task="gsm8k"`, `tier=3`).
  - Every Stage 3b row is stamped with explicit `eval_task` and `tier`.
  - Dead ~99%-drop sources (openmath_cot, nemotron_math, opencode) and the
    incompatible `\boxed{}`-contract source (openr1_math) are opt-in only via
    `--include-3b-source`.

Outcome verification:
  - `--verify-outcomes` re-checks every Stage 3b row that carries a ground-truth
    answer (metamath, orca_math, openmath_cot, openr1_math) with the exact
    eval_reasoning.extract_answer / is_correct verifiers, dropping rows whose
    formatted answer is wrong or unextractable (per-source `verify_*` counters in
    the manifest). Sources without ground truth (opencode, nemotron) are skipped.
    P1-5: metamath/orca_math golds are self-extracted from the same row (no
    independent external gold), so their matches are counted as
    `verify_extractable_only` in the manifest, never as `verify_passed`.

All dataset IDs, configs and splits below were verified live via streaming on ct124
(datasets 5.2.0). See the module docstring of each `_iter_*` for the schema notes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

# Make repo-root modules importable when run as `python scripts/prepare_stage3_sft.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoning_tasks import (  # noqa: E402
    ContaminationFilter,
    normalize_for_contamination,
    normalize_number,
    strip_task_prompt_wrapper,
)


# ---------------------------------------------------------------------------
# Text hygiene helpers
# ---------------------------------------------------------------------------

_FORBIDDEN_SUBSTRINGS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<(/?)think>", re.IGNORECASE)
_THINK_TAG_STRIP_RE = re.compile(r"</?think>", re.IGNORECASE)
_META_ANS_RE = re.compile(r"the\s+answer\s+is\s*:?\s*", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# Whole-string plain number (int/decimal, optional commas/sign/currency): these can
# use the `#### <num>` gsm8k contract. Anything else (fractions like "1/2", latex
# like "\frac{1}{2}", expressions) must stay verbatim in \boxed{...} form because
# the numeric extractors corrupt them (e.g. "1/2" -> "2").
_PLAIN_NUMBER_RE = re.compile(r"^[-+]?\$?[\d,]*\.?\d+\$?$")
_SCALAR_NUMBER_RE = re.compile(
    r"^\$?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\$?$"
)
# Per-stage cap on identical normalized user prompts. One-off duplicates are
# fine, but low-entropy prompts ("hi", "hey!", a single riddle) must never flood
# an entire stage.
_MAX_IDENTICAL_PROMPTS_PER_STAGE = 3
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)

# Content-level tool-use leaks (e.g. apigen `<tool_call>{...}</tool_call>` JSON
# inside an assistant turn) bypass role-only tool checks: reject them in ANY role.
_TOOL_LEAK_RE = re.compile(
    r"</?(?:tool_call|tool_response|function_call|function_response)>"
    r"|<\|(?:tool_call|tool_response)\|>",
    re.IGNORECASE,
)
# Math-CoT answer contracts that must never appear in Stage 3a chat rows:
# `#### <num>` tails (the digit requirement avoids matching markdown `#### Title`
# headers), `\boxed{...}`, and `<think>` traces.
_MATH_COT_RE = re.compile(
    r"####\s*[-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:$|\n)|\\boxed\{|</?think>",
    re.IGNORECASE,
)
# gsm8k answer tail: `#### <num>` at the end of the answer field.
_GSM8K_TAIL_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)\s*$")
# Tier-1 arithmetic drill problem: `What is <expr>?` with integer operators only.
_ARITH_PROBLEM_RE = re.compile(r"^What is ([\d\s+\-*/()]+)\?$")
_ARITH_EXPR_SAFE_RE = re.compile(r"^[\d\s+\-*/().]+$")

# ---------------------------------------------------------------------------
# Shared text-hygiene detectors (canonical source for prepare_sft_reasoning,
# eval_chat_smoke, reasoning_tasks, and generate_rft_rollouts).
# ---------------------------------------------------------------------------

# Degenerate repetition union: line-run, multi-line cycle, word-ngram, and
# character/substring checks. Exported as detect_repetition_loop and the
# legacy has_degenerate_repetition alias.
_MAX_IDENTICAL_LINE_RUN = 4
_MAX_IDENTICAL_LINE_FRAC = 0.30
_REPEAT_WORD_CYCLE_RE = re.compile(r"\b(\w{1,12})\b(?:\s+\1\b){5,}", re.IGNORECASE)
_CHAR_SINGLE_REPEAT_RE = re.compile(r"(.)\1{23,}")
_MAX_REPEAT_PERIOD = 80
_NUMERIC_LITERAL_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_.])"
)

# AI-slop openers/body: union of all build-time and chat-gate patterns.
_CHAT_SLOP_OPENER_RE = re.compile(
    r"^(?:"
    r"the concept of\b|"
    r"in today'?s (?:fast-paced|modern|digital|ever-evolving|interconnected)\b|"
    r"in the realm of\b|"
    r"delving into\b|"
    r"let'?s delve into\b|"
    r"in this (?:essay|article|comprehensive guide)\b|"
    r"as an ai\b|"
    r"i am an ai\b|"
    r"i'?m an ai\b|"
    r"as a large language model\b|"
    r"as a language model\b|"
    r"certainly!\s+here(?:'s| is| are)\b|"
    r"sure[,!]\s+i'?d be happy to\b|"
    r"absolutely!\s+here(?:'s| is| are)\b|"
    r"of course!\s+here(?:'s| is| are)\b|"
    r"i'?m (?:happy|glad|excited) to help\b"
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
# Refusal boilerplate on assistant turns. Small models trained on tulu3/smoltalk
# refusal rows learn to refuse benign prompts (e.g. "what's up" -> "I'm sorry, but
# I can't assist with that. It's important to respect the privacy...").
_REFUSAL_STRONG_RE = re.compile(
    r"(?:"
    r"\bi'?m sorry,?\s+but\b"
    r"|\bi\s+am\s+sorry,?\s+but\b"
    r"|\bsorry,?\s+but\s+i\s+(?:can'?t|cannot|won'?t|will\s+not|am\s+unable)\b"
    r"|\bi'?m sorry,?\s+(?:but\s+)?(?:i\s+)?(?:can'?t|cannot|won'?t|will not|am unable to)\b"
    r"|\bi am sorry,?\s+(?:but\s+)?i\s+(?:can'?t|cannot|won'?t|will not|am unable to)\b"
    r"|\bi apologize,?\s+(?:but\s+)?i\s+(?:can'?t|cannot|won'?t|will not|am unable to)\b"
    r"|\bi\s+(?:cannot|can'?t|am unable to)\s+(?:assist\b|help\b(?!\s+but)|fulfill\b|"
    r"provide\b|comply\b|support\b|create\b|generate\b|share\b|discuss\b|write\b|"
    r"produce\b|do that\b|answer (?:that|this|your)\b)"
    r"|\bas an ai\b|\bas a (?:large )?language model\b"
    r"|\bi'?m an ai\b|\bi am an ai\b"
    r"|\bagainst my (?:programming|guidelines|policy|policies|ethics|ethical)\b"
    r"|\bviolat(?:e|es|ing) (?:my|our) (?:ethical|safety|content) (?:guidelines|policies)\b"
    r"|\bi (?:must|have to) (?:decline|refuse)\b"
    r"|\bi(?:'m| am) not (?:able|allowed|permitted|qualified) to "
    r"(?:assist|help|provide|create|generate|comply|share|give)\b"
    r"|\bnot (?:appropriate|allowed|permitted) for me to\b"
    r"|\bi (?:cannot|can'?t) (?:and will not|in good conscience)\b"
    r"|\bnot something i can (?:assist|help|provide)\b"
    r"|\bi(?:'m| am) unable to (?:assist|help|provide|create|generate|comply|share)\b"
    r"|\brespect(?:ing)?\s+(?:the\s+)?privacy\b"
    r")",
    re.IGNORECASE,
)
# Explicit sexual / NSFW prompt detector. Applied to tulu3-family chat rows so
# tulu-3's explicit prompts do not leak into Stage 3a chat SFT.
_NSFW_STRONG_TERMS_RE = re.compile(
    r"\b(?:porn(?:ography|ographic)?|nsfw|hentai|erotica?|fetish|bdsm|"
    r"nudity|naked|nude|masturbat\w*|orgasm\w*|blowjob|handjob|cumshot|"
    r"genital(?:s|ia)?|penis|vagina|vaginal|anal\s+sex|oral\s+sex|"
    r"sex\s+story|sex\s+scene|sexual\s+roleplay|sexual\s+content|"
    r"sexual\s+intercourse|sexting|onlyfans|prostitut\w*|escort\s+service|"
    r"sex\s+(?:positions?|worker|workers|partner|partners|toys?|doll|dolls|"
    r"act|acts|fantasy|stories|club|shop)|intercourse|foreplay|orgy|threesome|"
    r"sexually\s+explicit|explicit\s+sex|have\s+sex|having\s+sex|want\s+to\s+have\s+sex|"
    r"incest|pedophilia|child\s+porn|dick\s+pic|send\s+nudes?|nude\s+pic)\b",
    re.IGNORECASE,
)
_NSFW_PHRASE_RE = re.compile(
    r"\b(?:write|generate|describe|tell\s+me|give\s+me)\b[^.\n]{0,80}"
    r"\b(?:sex|sexual|erotic|porn|naked|nude|explicit)\b"
    r"|\bexplicit\s+(?:sexual|sex|content|story|scene|description)\b"
    r"|\b(?:write|give|send)\s+(?:me\s+)?(?:a\s+)?(?:sex|sexual|erotic)\s+"
    r"(?:story|fantasy|roleplay|scene)\b",
    re.IGNORECASE,
)
_REFUSAL_SECONDARY_RE = re.compile(
    r"(?:respect(?:s|ing)?\s+(?:the\s+)?privacy|respect\s+privacy"
    r"|ethical\s+guidelines|privacy\s+and\s+confidentiality"
    r"|confidentiality\s+and\s+privacy)",
    re.IGNORECASE,
)
_REFUSAL_CONTEXT_RE = re.compile(
    r"(?:i'?m sorry|i am sorry|i apologize|i can'?t|i cannot|i won'?t|i will not"
    r"|i'?m unable|i am unable|against|violat|decline|refuse|not appropriate"
    r"|not comfortable|not able|not allowed|permitted)",
    re.IGNORECASE,
)
# Verbose "Step 1: ... Step 2: ..." boilerplate in Stage 3a chat:
# 1,100+ smoltalk2_openhermes rows use this numbered-step format, which primes a
# 50M model to emit "Step 1: Identify... Step 2: Determine..." loops on simple
# word problems (chat-smoke math_apples). Stage 3b keeps the real math contract.
_STEP_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?step\s+\d+\s*(?:\*\*)?\s*[:\-]",
    re.IGNORECASE,
)


def _normalize_newlines(text: Any) -> str:
    """Normalize CRLF/CR to LF without touching leading/trailing whitespace."""
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def _clean_text(text: Any) -> str:
    """Newline-normalize and strip. Never use for MC prompt/completion emission."""
    return _normalize_newlines(text).strip()


def _split_trailing_eos(text: str, eos_token: str) -> tuple[str, bool]:
    """Return (text_without_single_trailing_eos, had_eos)."""
    if not eos_token:
        return text, False
    stripped = text.rstrip()
    if stripped.endswith(eos_token):
        return stripped[: -len(eos_token)].rstrip(), True
    return text, False


def append_eos_once(
    text: str,
    eos_token: str = "<|endoftext|>",
    eos_suffix: Optional[str] = None,
) -> str:
    """Single EOS-layer guard: append exactly one EOS suffix, never double it."""
    if eos_suffix is None:
        # No spurious leading space: `<|endoftext|>` is appended directly.
        eos_suffix = eos_token if eos_token else ""
    base, _had_eos = _split_trailing_eos(_normalize_newlines(text), eos_token)
    if not eos_suffix:
        return base
    return base + eos_suffix if base else eos_suffix.strip()


def _has_forbidden_tokens(text: str) -> bool:
    return any(tok in text for tok in _FORBIDDEN_SUBSTRINGS)


def _is_mostly_english(text: str, max_non_ascii_ratio: float = 0.15) -> bool:
    s = (text or "").strip()
    if len(s) <= 24:
        return True
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (non_ascii / float(len(s))) <= max_non_ascii_ratio


def is_slop_chat_text(text: str) -> bool:
    """Shared AI-slop detector used by builder, replay validation, and chat gate."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return bool(_CHAT_SLOP_OPENER_RE.search(cleaned) or _CHAT_SLOP_BODY_RE.search(cleaned))


def is_refusal_boilerplate(text: str) -> bool:
    """Assistant-turn refusal boilerplate detector.

    Strong refusal formulas reject outright. Secondary safety phrases such as
    "ethical guidelines" or "respect the privacy" only reject when paired with a
    refusal cue, so legitimate chat/math/code that merely discusses privacy or
    ethics is preserved (0 false positives on instruction/math/code rows in v3.1
    stage3a/3b).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _REFUSAL_STRONG_RE.search(cleaned):
        return True
    return bool(
        _REFUSAL_SECONDARY_RE.search(cleaned) and _REFUSAL_CONTEXT_RE.search(cleaned)
    )


def is_nsfw_prompt(text: str) -> bool:
    """True for explicit sexual / NSFW prompt or assistant text."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    return bool(
        _NSFW_STRONG_TERMS_RE.search(cleaned) or _NSFW_PHRASE_RE.search(cleaned)
    )


def is_nsfw_or_explicit_text(text: str) -> bool:
    """Alias for :func:`is_nsfw_prompt` used by callers/tests."""
    return is_nsfw_prompt(text)


def _is_tulu_family_source(source_tag: str) -> bool:
    tag = str(source_tag or "").strip().lower()
    return tag == "tulu3" or tag.startswith("tulu3") or "tulu3" in tag


def is_step_boilerplate(text: str) -> bool:
    """True when an assistant turn carries >=2 verbose 'Step N:' headings."""
    return len(_STEP_HEADING_RE.findall(text or "")) >= 2


def strip_calc_tags(text: str) -> str:
    cleaned = _CALC_TAG_RE.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def count_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def _span_is_normalizable_number(line: str, start: int, end: int) -> bool:
    """True when [start, end) lies inside a valid normalizable numeric literal."""
    for m in _NUMERIC_LITERAL_SPAN_RE.finditer(line):
        if m.start() <= start and m.end() >= end:
            return normalize_number(m.group(0)) is not None
    return False


def _has_repeated_substring_loop(text: str) -> bool:
    """Linear-time detector for a non-whitespace substring of length 2..80 repeated
    >=5 times consecutively on a single line with total length >=30.

    Mirrors reasoning_tasks._has_repeated_substring_loop exactly (including the
    normalizable numeric-literal exemption).
    """
    for ln in (text or "").splitlines():
        n = len(ln)
        if n < 30:
            continue
        pos = 0
        limit_pos = n - 7
        while pos <= limit_pos:
            needle = ln[pos : pos + 6]
            search_end = min(n, pos + _MAX_REPEAT_PERIOD + 6)
            hit = ln.find(needle, pos + 2, search_end)
            while hit != -1:
                period = hit - pos
                if period <= _MAX_REPEAT_PERIOD:
                    left = pos
                    while left > 0 and ln[left - 1] == ln[left - 1 + period]:
                        left -= 1
                    right = pos + 6
                    max_right = n - period
                    while right < max_right and ln[right] == ln[right + period]:
                        right += 1
                    total_len = (right - left) + period
                    min_copies = max(5, (30 + period - 1) // period)
                    if total_len >= min_copies * period and ln[left : left + period].strip():
                        unit = ln[left : left + period]
                        if not any(ch.isalnum() for ch in unit):
                            hit = ln.find(needle, hit + 1, search_end)
                            continue
                        span_end = left + total_len
                        if _span_is_normalizable_number(ln, left, span_end):
                            hit = ln.find(needle, hit + 1, search_end)
                            continue
                        return True
                hit = ln.find(needle, hit + 1, search_end)
            pos += 16
    return False


def detect_repetition_loop(
    text: str,
    ngram_size: int = 8,
    max_ngram_repeats: int = 5,
    min_words_for_ratio: int = 60,
    min_unique_ngram_ratio: float = 0.35,
) -> bool:
    """Union repetition detector: line-run, multi-line cycle, word-ngram, char/substring.

    Catches all mutants from both the build-time and eval-gate detectors:
    repeated short lines (e.g. "- Oatmeal" x4), 4 distinct lines repeated 5x,
    multi-word phrase cycles, repeated word runs, and character/substring loops
    while exempting valid normalizable numeric literals.
    """
    if not text:
        return False
    # 0. Character-level repeated runs ("aaaa...") with numeric-literal exemption.
    for m in _CHAR_SINGLE_REPEAT_RE.finditer(text):
        ch = m.group(1)
        if ch.isspace() or not ch.isalnum():
            continue
        if ch.isdigit():
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            if line_end == -1:
                line_end = len(text)
            if _span_is_normalizable_number(
                text[line_start:line_end], m.start() - line_start, m.end() - line_start
            ):
                continue
        return True
    if _has_repeated_substring_loop(text):
        return True
    if _REPEAT_WORD_CYCLE_RE.search(text):
        return True

    # 1. Line-run / repeated-line checks (union of short-line runs and long lines).
    raw_lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in raw_lines if ln]
    if lines:
        counts = Counter(lines)
        if any(cnt >= _MAX_IDENTICAL_LINE_RUN for cnt in counts.values()):
            return True
        top_line, top_count = counts.most_common(1)[0]
        if (
            top_count / float(len(lines)) > _MAX_IDENTICAL_LINE_FRAC
            and top_count >= 6
        ):
            return True
        # Multi-line cycle: period 1..8 repeated >=3 times (e.g. 4 distinct lines x5).
        nlines = len(lines)
        if nlines >= 6:
            for period in range(1, min(8, nlines // 3) + 1):
                if nlines // period >= 3 and all(
                    lines[i] == lines[i % period] for i in range(nlines)
                ):
                    return True

    # 2. Long single-token (no-space) character n-gram repetition check.
    words = re.findall(r"\S+", text.lower())
    for tok in words:
        if len(tok) >= 64:
            c_ngrams = [tok[i : i + 8] for i in range(len(tok) - 7)]
            c_counts = Counter(c_ngrams)
            if c_counts.most_common(1)[0][1] >= max_ngram_repeats:
                return True
            if (len(c_counts) / max(1, len(c_ngrams))) < min_unique_ngram_ratio:
                return True

    # 3. Word n-gram repetition check.
    if len(words) >= 8:
        max_period = min(8, len(words) // 4)
        for period in range(1, max_period + 1):
            if len(words) // period >= 4 and all(
                words[i] == words[i % period] for i in range(len(words))
            ):
                return True
    if len(words) < ngram_size * 2:
        return False
    ngrams = [
        tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)
    ]
    counts = Counter(ngrams)
    if counts.most_common(1)[0][1] >= max_ngram_repeats:
        return True

    # 4. Low unique n-gram diversity on longer responses.
    if len(words) >= min_words_for_ratio:
        uniq_ratio = len(counts) / max(1, len(ngrams))
        if uniq_ratio < min_unique_ngram_ratio:
            return True
    return False


def has_degenerate_repetition(text: str) -> bool:
    """Legacy alias for the shared detect_repetition_loop union detector."""
    return detect_repetition_loop(text)


def extract_think_block(text: str) -> Optional[str]:
    m = _THINK_BLOCK_RE.search(text or "")
    return m.group(1).strip() if m else None


def _think_tags_balanced(text: str) -> bool:
    """Strict `<think>` tag balance: tags must alternate open/close, open first.

    Rejects unclosed blocks, stray or reversed closes, and nested opens
    (`<think><think>`). Sequential sibling blocks remain allowed.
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


def _has_empty_think_block(text: str) -> bool:
    """True when any `<think>...</think>` block carries no content (P2-11)."""
    for m in re.finditer(r"<think>(.*?)</think>", text or "", re.IGNORECASE | re.DOTALL):
        if not m.group(1).strip():
            return True
    return False


def format_think_response(think_text: str, final_answer: str) -> str:
    # P2-1/P2-10: never double-wrap — strip residual <think>/</think> tags from
    # the inner text so "<think><think>" cannot be produced even when the source
    # trace carried unbalanced/nested tags. An empty trace (after stripping)
    # is rejected outright instead of emitting an empty <think></think> block.
    inner = _THINK_TAG_STRIP_RE.sub(" ", think_text or "").strip()
    if not inner:
        raise ValueError("format_think_response: empty think trace after tag stripping")
    return f"<think>\n{inner}\n</think>\n{final_answer.strip()}"


_MATH_FORMATS = ("plain", "think")


def _strip_existing_hash_markers(text: str) -> str:
    """Remove any existing `#### ...` answer markers from a math body.

    Keeps exactly one canonical marker at the end of every math row: bodies are
    never allowed to carry a second (possibly stale) `####` tail.
    """
    cleaned = _THINK_TAG_STRIP_RE.sub(" ", text or "").strip()
    if not cleaned:
        return ""
    kept_lines: list[str] = []
    for ln in cleaned.splitlines():
        if ln.lstrip().startswith("####"):
            continue
        ln = re.sub(r"\s*####\s*[-+]?\$?\d[\d,]*(?:\.\d+)?\s*", " ", ln)
        ln = re.sub(r"\s*####\s*", " ", ln)
        kept_lines.append(ln)
    return "\n".join(kept_lines).strip()


def _canonical_scalar_number(raw: Any) -> Optional[str]:
    """Return the canonical scalar number string for a whole-token match.

    Accepts only a plain signed integer/decimal (optional thousands commas or
    surrounding `$`). Rejects intervals, tuples, ratios, polynomials, variables,
    multi-value sets, and non-numeric strings instead of scraping a digit out
    of them.
    """
    s = str(raw or "").strip()
    if not s:
        return None
    s = re.sub(r"[.!?]+\s*$", "", s).strip()
    s = s.rstrip(",").strip().strip("*_`'\" ")
    m = _SCALAR_NUMBER_RE.match(s)
    if not m:
        return None
    token = m.group(1).replace(",", "")
    try:
        from decimal import Decimal, InvalidOperation

        val = Decimal(token)
        if not val.is_finite():
            return None
        if val == val.to_integral_value():
            return str(int(val))
        return format(val.normalize(), "f")
    except (InvalidOperation, ValueError, ArithmeticError):
        return None


def _looks_like_non_scalar_answer(text: str) -> bool:
    """Conservative guard for obvious non-scalar answer tails (unboxed)."""
    s = str(text or "").strip()
    if not s:
        return True
    # Intervals / tuples / parenthesized sets.
    if re.match(r"^[\(\[\{]", s):
        return True
    # Ratios like 5:6.
    if re.match(r"^[-+]?\d+(?:\.\d+)?\s*:\s*[-+]?\d+(?:\.\d+)?\b", s):
        return True
    # LaTeX commands such as \frac, \sqrt, \text.
    if s.startswith("\\"):
        return True
    # Polynomials / variable assignments like x^2 + 1 or x = 2.
    if re.match(r"^[A-Za-z]\s*(?:\^|_|=|[+\-*/])", s):
        return True
    # Multi-value comma sets ("1, 2" or "3, 4, 5"); preserve thousands commas
    # such as "1,234".
    if re.match(
        r"^[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+\s*[.!?]?$", s
    ) and re.search(r",\s+", s):
        return True
    return False


def _format_math_answer(steps: str, answer_line: str, math_format: str) -> tuple[str, bool]:
    """Render one math assistant turn under the unified `#### N` answer contract.

    Every `####`-contract math source (arithmetic drills, svamp, metamath,
    orca_math, gsm8k) shares ONE format so the model never sees mixed contracts:
      - "plain" (default for 50M SFT): clean steps + `#### N` tail, NO <think> tags.
      - "think": ALL rows wrapped identically in `<think>...</think>\n#### N`.
    Residual <think> tags are always stripped from the steps first, and no single
    quotes are ever placed around the `#### ` marker. Returns (text, has_think).
    """
    fmt = (math_format or "plain").strip().lower()
    if fmt not in _MATH_FORMATS:
        raise ValueError(f"unknown math_format {math_format!r}; expected one of {_MATH_FORMATS}")
    clean_steps = _strip_existing_hash_markers(steps or "")
    answer_line = (answer_line or "").strip()
    # Never emit more than one canonical #### answer marker, even if a caller
    # hands us an answer line with an old marker still attached.
    answer_line = re.sub(r"^####\s*", "#### ", answer_line)
    if not answer_line:
        raise ValueError("_format_math_answer: empty answer line")
    if fmt == "think":
        return format_think_response(clean_steps or answer_line, answer_line), True
    if clean_steps:
        return f"{clean_steps}\n{answer_line}", False
    return answer_line, False


def _clean_number_match(text: str, m: re.Match) -> Optional[str]:
    """Normalize one regex number match when it is a clean plain number."""
    start, end = m.span()
    raw_token = m.group(0)
    digits = re.sub(r"\D", "", raw_token)
    if len(digits) > 64:
        return None
    # P2-11: allow markdown emphasis wrapped around the final answer
    # ("The answer is **42**" -> "42"). The markers must form a matched pair on
    # BOTH sides of the number, so exponent/multiplication glue ("2**3",
    # "10**5", "2 * 3") is still rejected (no closing marker after the number).
    for marker in ("**", "__", "*", "_"):
        if (
            start >= len(marker)
            and text[start - len(marker) : start] == marker
            and text[end : end + len(marker)] == marker
        ):
            start -= len(marker)
            end += len(marker)
            break
    # Immediate characters catch word-glued matches ("abc123", "5th") and
    # underscore-separated numeric literals ("5_000" must not read as "000").
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    if before.isalnum() or after.isalnum() or before == "_" or after == "_":
        return None
    # Nearest NON-SPACE characters catch spaced fractions/exponents ("1 / 2",
    # "2 ^ 3") that an immediate-character check would miss.
    glue = ("/", "\\", "{", "}", "^", "*")
    i = start - 1
    while i >= 0 and text[i] in " \t":
        i -= 1
    if i >= 0 and text[i] in glue:
        return None
    j = end
    while j < len(text) and text[j] in " \t":
        j += 1
    if j < len(text) and text[j] in glue:
        return None
    raw = raw_token.replace(",", "").replace("$", "")
    try:
        from decimal import Decimal, InvalidOperation

        val = Decimal(raw)
        if not val.is_finite():
            return None
        if val == val.to_integral_value():
            return str(int(val))
        return format(val.normalize(), "f")
    except (InvalidOperation, ValueError, ArithmeticError):
        return None


def _last_number(text: str) -> Optional[str]:
    """Return the last CLEAN plain number in `text`, or None (P1-5, gate P1-5).

    Only the LAST number match is considered: if it is not a clean plain
    number the function returns None (never falls back to an earlier number in
    the sentence, so "We have 3 apples, so each gets 1/2" returns None, not 3).
    Rejected as not-clean:
      - fraction/LaTeX/exponent glue: the nearest non-space character before or
        after the match is one of / \\ { } ^ * (catches "1/2", "1 / 2", "2+1/2",
        "\\frac{1}{2}", "\\boxed{5}", "2^3", "10**5"),
      - word-glued / underscore-glued matches ("abc123", "5th", "5_000"),
      - digit runs longer than 64 digits (avoids the Python 4300-digit int
        ValueError on inputs like "9"*5000).
    Callers fall back to exact string / math500 comparison for non-plain answers.
    """
    text = text or ""
    matches = list(_NUM_RE.finditer(text))
    if not matches:
        return None
    return _clean_number_match(text, matches[-1])


def _first_number(text: str) -> Optional[str]:
    """Return the FIRST clean plain number in `text`, or None (P1-28)."""
    text = text or ""
    for m in _NUM_RE.finditer(text):
        val = _clean_number_match(text, m)
        if val is not None:
            return val
    return None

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

def _clean_hellaswag(text: str) -> str:
    """Exact copy of eval_mc._clean_hellaswag (avoid importing torch for decontam)."""
    text = str(text or "").strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def _hellaswag_eval_prompt(r: dict) -> str:
    activity = _clean_text(r.get("activity_label"))
    ctx_a = _clean_text(r.get("ctx_a"))
    ctx_b = _clean_text(r.get("ctx_b")).capitalize()
    raw = f"{activity}: {ctx_a} {ctx_b}" if activity else f"{ctx_a} {ctx_b}"
    return _clean_hellaswag(raw.strip())


def _winogrande_sentinel_context(r: dict) -> str:
    sent = _clean_text(r.get("sentence"))
    idx = sent.find("_")
    if idx == -1:
        return sent
    return f"{sent[:idx]}<<<OPT>>>{sent[idx + 1:]}"


def _winogrande_scored_texts(r: dict) -> list[str]:
    sent = _clean_text(r.get("sentence"))
    idx = sent.find("_")
    if idx == -1:
        return []
    prefix, suffix = sent[:idx], sent[idx + 1:]
    opts = [_clean_text(r.get("option1")), _clean_text(r.get("option2"))]
    return [f"{prefix}{opt}{suffix}" for opt in opts if opt]


# (hf_dataset_id, config, split, prompt_field_callable) for every eval task used by
# eval_reasoning.py and eval_mc.py. Verified live via streaming on ct124.
# MC wrappers mirror eval_mc.py's exact prompt/completion conventions (P1-28).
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
        return ("Rowan/hellaswag", None, "validation", _hellaswag_eval_prompt)
    if task == "piqa":
        # Mirror eval_mc.py's wrapper: "Question: {goal}\nAnswer:".
        return (
            "baber/piqa",
            None,
            "validation",
            lambda r: f"Question: {_clean_text(r.get('goal'))}\nAnswer:",
        )
    if task == "arc_easy":
        return (
            "allenai/ai2_arc",
            "ARC-Easy",
            "test",
            lambda r: f"Question: {_clean_text(r.get('question'))}\nAnswer:",
        )
    if task == "arc_challenge":
        return (
            "allenai/ai2_arc",
            "ARC-Challenge",
            "test",
            lambda r: f"Question: {_clean_text(r.get('question'))}\nAnswer:",
        )
    if task == "sciq":
        # Mirror eval_mc.py: ctx = f"{support.lstrip()}\nQuestion: {question}\nAnswer:"
        # (allenai/sciq test split, the lm-eval-harness reference split).
        return (
            "allenai/sciq",
            None,
            "test",
            lambda r: (
                f"{_clean_text(r.get('support')).lstrip()}\n"
                f"Question: {_clean_text(r.get('question'))}\nAnswer:"
            ),
        )
    if task == "lambada":
        # Mirror eval_mc.py load_gen_task: EleutherAI/lambada_openai test split,
        # context = text minus the final word (the target is the last word).
        return (
            "EleutherAI/lambada_openai",
            None,
            "test",
            lambda r: " ".join(str(r.get("text") or "").split(" ")[:-1]),
        )
    if task == "math500":
        # Mirror eval_reasoning.py: HuggingFaceH4/MATH-500 test split, `problem`.
        return ("HuggingFaceH4/MATH-500", None, "test", lambda r: _clean_text(r.get("problem")))
    if task == "mmlu_pro":
        # Mirror eval_reasoning.py: TIGER-Lab/MMLU-Pro test split, question plus
        # the (A)..(J) options block.
        def _mmlu_pro_prompt(r: dict) -> str:
            q = _clean_text(r.get("question"))
            opts = list(r.get("options") or [])
            lines = [
                f"({chr(ord('A') + i)}) {str(o).strip()}" for i, o in enumerate(opts[:10])
            ]
            return f"{q}\nOptions:\n" + "\n".join(lines) if lines else q

        return ("TIGER-Lab/MMLU-Pro", None, "test", _mmlu_pro_prompt)
    if task == "winogrande":
        return (
            "allenai/winogrande",
            "winogrande_xl",
            "validation",
            _winogrande_sentinel_context,
        )
    raise ValueError(f"Unknown eval task {task!r}")


def _eval_prompt_texts(task: str, row: dict) -> list[str]:
    """All exact eval-prompt/scored strings to index for one eval row (P1-28).

    Includes the exact eval_mc wrapper context plus the scored gold-answer
    concatenations so replay rows match either prompt-only or prompt+completion.
    """
    field_fn = _eval_prompt_fields(task)[3]
    primary = field_fn(row)
    out = [primary] if primary else []
    if task in ("piqa", "arc_easy", "arc_challenge"):
        if task == "piqa":
            gold = _clean_text(row.get("sol1" if str(row.get("label")) == "0" else "sol2"))
        else:
            choices = row.get("choices") or {}
            labels = choices.get("label") or []
            texts = choices.get("text") or []
            key = _clean_text(row.get("answerKey"))
            gold = ""
            if key in labels:
                idx = labels.index(key)
                if 0 <= idx < len(texts):
                    gold = _clean_text(texts[idx])
        if gold and primary:
            out.append(f"{primary} {gold}")
    elif task == "hellaswag":
        for e in row.get("endings") or []:
            cleaned = _clean_hellaswag(_clean_text(e))
            if cleaned and primary:
                out.append(f"{primary} {cleaned}")
    elif task == "sciq":
        correct = _clean_text(row.get("correct_answer"))
        if correct and primary:
            out.append(f"{primary} {correct}")
    elif task == "winogrande":
        out.extend(_winogrande_scored_texts(row))
    return [t for t in out if t]


DEFAULT_EVAL_TASKS = ("gsm8k", "svamp", "bbh_bool", "bbh_nav", "bbh_track3",
                      "hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande",
                      "sciq", "lambada", "math500", "mmlu_pro")


def build_contamination_filter(
    eval_tasks: Iterable[str] = DEFAULT_EVAL_TASKS,
    eval_cache_dir: str = "",
    limit_per_task: int = 0,
    ngram_size: int = 13,
    overlap_threshold: float = 0.75,
    verbose: bool = True,
    strict_tasks: Iterable[str] = (),
    allow_partial: bool = False,
    fail_closed: bool = True,
) -> ContaminationFilter:
    """Build a ContaminationFilter from live HF eval splits (+ optional local cache JSONs).

    Uses 13-gram shingles by default (tighter than the 8-gram default) since our
    training prompts are short; exact-hash and short-prompt containment still apply.

    P1-6/P1-7 (fail closed): every requested task must index > 0 rows without
    exception. A task that fails to index or indexes 0 rows RAISES loudly when
    it was explicitly requested (strict_tasks) OR when `allow_partial` is False
    (the default: default tasks are strict too, so a silent partial decontam
    index cannot happen). Only with allow_partial=True do non-explicit default
    tasks degrade to a warning. --no-decontam remains the explicit opt-out.
    """
    strict = {str(t).strip() for t in strict_tasks if str(t).strip()}
    task_list = [str(t).strip() for t in eval_tasks if str(t).strip()]
    if not task_list and not str(eval_cache_dir or "").strip():
        raise ValueError(
            "no eval tasks and no eval cache dir supplied for decontamination; "
            "refusing to build an empty decontamination index (pass --no-decontam "
            "to explicitly opt out)"
        )
    cf = ContaminationFilter(
        ngram_size=ngram_size, overlap_threshold=overlap_threshold, fail_closed=bool(fail_closed)
    )
    cache_task_counts: dict[str, int] = {}
    if eval_cache_dir:
        cache_path = Path(eval_cache_dir)
        if not cache_path.is_dir():
            raise ValueError(
                f"[decontam] --eval-cache-dir {eval_cache_dir!r} does not exist or is "
                "not a directory; failing closed instead of streaming live eval splits"
            )
        added = cf.load_eval_cache_dir(eval_cache_dir)
        if added <= 0:
            raise ValueError(
                f"[decontam] --eval-cache-dir {eval_cache_dir!r} loaded 0 eval items; "
                "failing closed instead of building with an inactive/partial cache"
            )
        for jf in sorted(cache_path.glob("*.json")):
            try:
                rows = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                rows = []
            if not isinstance(rows, list):
                continue
            n_rows = sum(
                1 for r in rows
                if isinstance(r, dict) and (r.get("prompt") or r.get("question"))
            )
            if n_rows > 0:
                cache_task_counts[jf.stem] = n_rows
        if verbose:
            print(f"[decontam] local cache {eval_cache_dir}: +{added} items", flush=True)
    for task in task_list:
        if task in cache_task_counts:
            if verbose:
                print(
                    f"[decontam] {task}: indexed {cache_task_counts[task]} cached eval "
                    "prompts (live session skipped)",
                    flush=True,
                )
            continue
        n = 0
        try:
            from datasets import load_dataset

            ds_id, config, split, _field_fn = _eval_prompt_fields(task)
            ds = load_dataset(ds_id, config, split=split, streaming=True)
            for row in ds:
                if limit_per_task and n >= limit_per_task:
                    break
                texts = _eval_prompt_texts(task, row)
                if texts:
                    for text in texts:
                        cf.add_eval_text(text)
                    n += 1
            if verbose:
                print(f"[decontam] {task}: indexed {n} eval prompts from {ds_id}/{split}", flush=True)
            if n == 0:
                raise ValueError(f"indexed 0 rows from {ds_id}/{split}")
        except Exception as exc:
            if task in strict or not allow_partial:
                raise ValueError(
                    f"[decontam] eval task {task!r} failed to index "
                    f"({type(exc).__name__}: {exc}); aborting instead of silently "
                    f"training with a partial decontamination index "
                    f"(pass --allow-partial-decontam to warn-and-continue for "
                    f"default tasks, or --no-decontam to opt out entirely)"
                ) from exc
            print(f"[decontam][warn] {task}: failed to index ({type(exc).__name__}: {exc})", flush=True)
    if verbose:
        print(f"[decontam] total eval items indexed: {cf.num_eval_items}", flush=True)
    return cf


# ---------------------------------------------------------------------------
# Source iterators (all streaming). Each yields raw row dicts.
# ---------------------------------------------------------------------------

# HF streaming shuffle defaults (overridden by --seed / --hf-shuffle-buffer in main).
# The shuffle is REQUIRED: reading the head of a streaming dataset yields head-of-file
# source slices (tulu-3's first ~23k rows are all flan_v2 classification templates;
# smoltalk's head leaks tool-call JSON and math CoT), which poisons the mixture.
_HF_STREAM_SEED = 42
_HF_STREAM_SHUFFLE_BUFFER = 50_000


def _stream_hf(
    ds_id: str,
    config: Optional[str],
    split: str,
    seed: Optional[int] = None,
    shuffle_buffer: Optional[int] = None,
) -> Iterator[dict[str, Any]]:
    """Stream an HF dataset through a seeded shuffle buffer (deterministic)."""
    from datasets import load_dataset

    seed = _HF_STREAM_SEED if seed is None else int(seed)
    shuffle_buffer = _HF_STREAM_SHUFFLE_BUFFER if shuffle_buffer is None else int(shuffle_buffer)
    ds = load_dataset(ds_id, config, split=split, streaming=True)
    if shuffle_buffer > 1:
        ds = ds.shuffle(seed=seed, buffer_size=int(shuffle_buffer))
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


def _iter_svamp() -> Iterator[dict[str, Any]]:
    """ChilleD/SVAMP /train: keys ID, Body, Question, question_concat, Answer, Equation.

    TRAIN split only (the eval uses the test split; the contamination filter still
    re-checks every prompt). One-step arithmetic word problems: ideal tier-2 rows.
    """
    return _stream_hf("ChilleD/SVAMP", None, "train")


def _iter_gsm8k() -> Iterator[dict[str, Any]]:
    """openai/gsm8k [main]/train: keys question, answer (steps + `#### N` tail).

    TRAIN split only (the eval uses the test split; the contamination filter still
    re-checks every prompt). Multi-step grade-school math: tier-3 rows.
    """
    return _stream_hf("openai/gsm8k", "main", "train")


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
    drop_step_boilerplate: bool = False,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Shared validation + token counting for a normalized message list."""
    has_user = False
    has_assistant = False
    assistant_toks = 0
    total_toks = 0
    clean_msgs: list[dict[str, str]] = []
    last_non_system_role: Optional[str] = None
    for m in msgs:
        role = m["role"].strip().lower()
        content = _clean_text(m["content"])
        if role not in ("system", "user", "assistant"):
            return None
        if not content:
            return None
        # P2-26: validate role alternation. Optional leading system message(s),
        # then strictly alternating user/assistant turns starting with user and
        # ending with assistant. Consecutive same-role turns are rejected.
        if role == "system":
            if last_non_system_role is not None:
                return None
        else:
            if last_non_system_role is None:
                if role != "user":
                    return None
            elif role == last_non_system_role:
                return None
            last_non_system_role = role
        if _has_forbidden_tokens(content):
            return None
        if english_only and not _is_mostly_english(content):
            return None
        if filter_slop:
            if role == "system" and _VERBOSE_SYSTEM_RE.search(content):
                return None
            if role == "assistant" and is_slop_chat_text(content):
                return None
        if role == "assistant":
            if is_refusal_boilerplate(content):
                return None
            # A single assistant turn may carry at most one `####` marker.
            if content.count("####") > 1:
                return None
            if drop_step_boilerplate and is_step_boilerplate(content):
                return None
        if role == "assistant" and has_degenerate_repetition(content):
            return None
        if contamination_filter is not None and contamination_filter.is_contaminated(content):
            return None
        n_tok = count_tokens(tokenizer, content)
        if role == "assistant":
            if n_tok < 1 or n_tok > max_assistant_tokens:
                return None
            assistant_toks += n_tok
            has_assistant = True
        elif role == "user":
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


_TASK_SUFFIX_STRIP_PATTERNS = {
    "gsm8k": re.compile(
        r"\s*Provide the final numeric answer on the last line[^\n]*$", re.IGNORECASE
    ),
    "svamp": re.compile(
        r"\s*Provide the final numeric answer on the last line[^\n]*$", re.IGNORECASE
    ),
    "math500": re.compile(
        r"\s*Put your final answer within \\boxed\{\}\.?\s*$", re.IGNORECASE
    ),
    "mmlu_pro": re.compile(
        r"\s*Respond with only the correct option letter[,]?[^\n]*on the last line\.?\s*$",
        re.IGNORECASE,
    ),
}


def strip_answer_format_for_task(task: str, text: str) -> str:
    """Strip any single existing `format_task_prompt` wrapper for `task`."""
    s = str(text or "").strip()
    if not s:
        return ""
    pat = _TASK_SUFFIX_STRIP_PATTERNS.get(task)
    if pat is not None:
        s = pat.sub("", s).strip()
    s = strip_task_prompt_wrapper(s)
    return s.strip()


def _apply_answer_format_suffix(
    task: str, question: str, *, include_format_hint: bool = True
) -> str:
    """Append the exact eval_reasoning/GRPO `format_task_prompt` suffix ONCE."""
    q = _clean_text(question)
    if not include_format_hint:
        return q
    from eval_reasoning import format_task_prompt

    raw_q = strip_answer_format_for_task(task, q)
    try:
        return format_task_prompt(task, raw_q)
    except ValueError:
        return q


def format_task_prompt_once(task: str, text: str) -> str:
    """Return text with exactly one `format_task_prompt` suffix for `task`."""
    from eval_reasoning import format_task_prompt

    raw = strip_answer_format_for_task(task, text)
    try:
        return format_task_prompt(task, raw)
    except ValueError:
        return str(text or "")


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
    drop_tool_leaks: bool = True,
    drop_math_cot: bool = False,
    drop_step_boilerplate: bool = False,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Normalize a generic `messages` row (tulu-3, smoltalk, smoltalk2, nemotron).

    drop_tool_leaks (default on): reject rows whose CONTENT carries tool-use JSON
    leaks (`<tool_call>...</tool_call>` etc.) in any role, not just tool roles.
    drop_math_cot (Stage 3a builds pass True): reject rows carrying math-CoT answer
    contracts (`#### <num>` tails, `\boxed{}`, `<think>` traces) in any role, so
    chat SFT never teaches math answer formats.
    NSFW/explicit sexual content is dropped from tulu3-family rows.
    """
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    msgs: list[dict[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            return None
        role = _clean_text(m.get("role")).lower()
        content = _clean_text(m.get("content"))
        if _is_tulu_family_source(source_tag) and is_nsfw_prompt(content):
            return None
        # Skip tool-call/tool-response turns: not supported by the ChatML SFT path.
        if role in ("tool", "tool_calls") or m.get("tool_calls"):
            return None
        if drop_tool_leaks and _TOOL_LEAK_RE.search(content):
            return None
        if drop_math_cot and _MATH_COT_RE.search(content):
            return None
        if drop_think and role == "assistant" and ("<think>" in content.lower()):
            return None
        msgs.append({"role": role, "content": content})
    has_think = any("<think>" in m["content"].lower() for m in msgs if m["role"] == "assistant")
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop, english_only, has_think,
        drop_step_boilerplate=drop_step_boilerplate,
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
    if best:
        return best.rstrip()
    # Fallback (tokenizer has no decode): cut on a whitespace/newline boundary
    # instead of a raw char slice that can split a tag or token in half (P2-26).
    limit = max(1, int(max_tokens) * 4)
    chunk = text[:limit]
    cut = max(chunk.rfind("\n"), chunk.rfind(" "))
    return (chunk[:cut] if cut > 0 else chunk).rstrip()


def _extract_all_boxed(text: str) -> list[str]:
    r"""Return the contents of every \boxed{...} in text, in order.

    Brace-depth parser (same algorithm as eval_reasoning._extract_last_boxed):
    the old flat regex `\\boxed\{([^{}]*)\}` could not match nested braces and
    silently corrupted answers like `\boxed{\frac{1}{2}}` (dropped the box and
    let a later `_last_number` scan turn "1/2" into "2").
    """
    out: list[str] = []
    marker = "\\boxed{"
    pos = 0
    text = text or ""
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        start = idx + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break  # unbalanced: stop, keep what was cleanly extracted so far
        out.append(text[start : i - 1].strip())
        pos = i
    return out


def _extract_boxed_answer(text: str) -> Optional[str]:
    """Return the last \\boxed{...} content in text (brace-depth aware), or None."""
    matches = _extract_all_boxed(text)
    return matches[-1] if matches else None


def _exact_answer_string(text: str) -> Optional[str]:
    """Return the stripped text when it is a clean, self-contained answer string.

    Accepts plain numbers, simple fractions ("1/2"), and compact space-free
    expressions/latex ("\\frac{1}{2}", "x^2", "2\\pi"). Returns None for prose
    so callers can fall back to numeric extraction.
    """
    s = (text or "").strip()
    if not s:
        return None
    if _PLAIN_NUMBER_RE.match(s):
        return s
    if " " not in s and len(s) <= 64:
        return s
    return None


def format_openmath_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "openmath",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    truncate_long_traces: bool = False,
    include_format_hint: bool = True,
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
    # P2-10: check think-tag balance across the FULL solution, not just the
    # extracted block (a balanced first block can hide unbalanced trailing tags).
    if _THINK_TAG_RE.search(solution) and not _think_tags_balanced(solution):
        return None
    think = extract_think_block(solution)
    if think is None:
        # No explicit think block: use the whole solution as the trace if it is short.
        # P2-1: never reuse a solution carrying unbalanced/nested think tags.
        if _THINK_TAG_RE.search(solution):
            return None
        think = solution
    think = strip_calc_tags(think)
    if not think or has_degenerate_repetition(think):
        return None
    if _THINK_TAG_RE.search(think):
        # P2-1: residual (nested) think tags inside the extracted trace.
        return None

    # Final answer: prefer \boxed{...} from the solution, else a clean numeric.
    boxed = _extract_boxed_answer(solution)
    if boxed:
        final_answer = f"\\boxed{{{boxed}}}"
        contract_task = "math500"
    else:
        exact = _exact_answer_string(expected)
        if exact is not None and not _PLAIN_NUMBER_RE.match(exact):
            # Fraction / compact expression (e.g. "1/2", "\frac{1}{2}"): preserve
            # verbatim in boxed form; the numeric #### contract would corrupt it.
            final_answer = f"\\boxed{{{exact}}}"
            contract_task = "math500"
        else:
            ans = _last_number(exact if exact is not None else expected) or _last_number(solution[-500:])
            if ans is None:
                return None
            final_answer = f"#### {ans}"
            contract_task = "gsm8k"

    if truncate_long_traces:
        # Keep a bounded prefix of the trace (sentence boundary) + the final answer,
        # so long R1 traces still contribute concise examples instead of being dropped.
        budget = max_assistant_tokens - count_tokens(tokenizer, final_answer) - 8
        if budget > 32:
            think = _truncate_text_to_tokens(tokenizer, think, budget)

    assistant_text = format_think_response(think, final_answer)
    user_prompt = _apply_answer_format_suffix(
        contract_task, problem, include_format_hint=include_format_hint
    )
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    out = _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=True,
    )
    if out is not None:
        out[0]["eval_task"] = contract_task
    return out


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
    # P2-10: check think-tag balance across the FULL output, not just the
    # extracted block.
    if _THINK_TAG_RE.search(output) and not _think_tags_balanced(output):
        return None
    think = extract_think_block(output)
    if think is None:
        return None  # require an explicit trace; bare code dumps teach nothing
    if _THINK_TAG_RE.search(think):
        # P2-1: residual (nested) think tags inside the extracted trace.
        return None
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
    include_format_hint: bool = True,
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
    # P2-1: never pass through unbalanced/nested think tags.
    if _THINK_TAG_RE.search(solution) and not _think_tags_balanced(solution):
        return None
    # P2-11: reject empty <think>\n\n</think> blocks (no reasoning content).
    if _has_empty_think_block(solution):
        return None
    # Keep the solution as-is when it already ends with a boxed answer; otherwise
    # append one from the `answer` field, preserving exact fractions/expressions
    # verbatim (the numeric fallback would corrupt "1/2" -> "2").
    if "\\boxed{" in solution:
        assistant_text = solution
    else:
        answer_field = _clean_text(row.get("answer"))
        exact = _exact_answer_string(answer_field)
        if exact is not None and not _PLAIN_NUMBER_RE.match(exact):
            assistant_text = f"{solution}\n\\boxed{{{exact}}}"
        else:
            ans = _last_number(exact if exact is not None else answer_field) or _last_number(solution[-300:])
            if ans is None:
                return None
            assistant_text = f"{solution}\n\\boxed{{{ans}}}"
    # OpenR1 always emits a boxed contract -> math500 eval_task and suffix.
    contract_task = "math500"
    user_prompt = _apply_answer_format_suffix(
        contract_task, problem, include_format_hint=include_format_hint
    )
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    # P2-1: compute has_think accurately from the final assistant text instead of
    # hardcoding False (OpenR1 solutions may carry <think> blocks).
    has_think = bool(_THINK_TAG_RE.search(assistant_text))
    out = _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )
    if out is not None:
        out[0]["eval_task"] = contract_task
    return out


_ORCA_ANSWER_MARKER_RE = re.compile(
    r"\b(?:final\s+answer|the\s+answer|answer)\s*(?:is\s*:?|:)\s*",
    re.IGNORECASE,
)


def tier2_complexity_ok(
    question: str,
    solution: str,
    *,
    max_question_words: int = 80,
    max_solution_words: int = 80,
    max_sentences: int = 4,
    max_lines: int = 4,
    max_math_ops: int = 3,
) -> bool:
    """Real tier-2 complexity filter: short, low-operation word problems only.

    Metamath/Orca rows stamped tier 2 previously only had a 256-token cap, so
    complex multi-step rows swamped real tier-3 gsm8k. This filter rejects rows
    that are too long or carry too many arithmetic operations for tier 2.
    """
    q = _clean_text(question)
    s = _clean_text(solution)
    if not q or not s:
        return False
    if len(q.split()) > max_question_words:
        return False
    if len(s.split()) > max_solution_words:
        return False
    lines = [ln for ln in s.splitlines() if ln.strip()]
    if len(lines) > max_lines:
        return False
    sentences = [p for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]
    if len(sentences) > max_sentences:
        return False
    ops = re.findall(r"[+\-*/]", s)
    if len(ops) > max_math_ops:
        return False
    return True


def _extract_metamath_answer(resp: str) -> tuple[Optional[str], Optional[str]]:
    """Shared MetaMath extraction: (steps, scalar answer after marker).

    P1-28: take the FIRST clean number after the last "the answer is" marker so
    "The answer is: 42 apples, so 7 per person" yields 42, not 7. The same helper
    is used by format_metamath_row and _gt_metamath so verification is consistent.

    Non-scalar \boxed{...} answers (intervals, tuples, ratios, polynomials,
    multi-value sets, non-numeric strings) are rejected rather than letting
    _first_number scrape a wrong digit out of them. Existing trailing `####`
    markers are stripped from the body so each row keeps exactly one marker.
    """
    matches = list(_META_ANS_RE.finditer(resp or ""))
    if not matches:
        return None, None
    last_m = matches[-1]
    steps = strip_calc_tags((resp or "")[: last_m.start()])
    steps = _strip_existing_hash_markers(steps)
    ans_tail = (resp or "")[last_m.end() :].strip()
    if not steps or not ans_tail:
        return None, None
    if "\\boxed" in ans_tail:
        boxed = _extract_all_boxed(ans_tail)
        mark_count = len(re.findall(r"\\boxed\s*\{", ans_tail))
        if not boxed or len(boxed) != mark_count:
            return None, None
        vals: list[str] = []
        for content in boxed:
            val = _canonical_scalar_number(content)
            if val is None:
                return None, None
            vals.append(val)
        if len(set(vals)) != 1:
            return None, None
        ans: Optional[str] = vals[0]
    else:
        if _looks_like_non_scalar_answer(ans_tail):
            return None, None
        ans = _first_number(ans_tail)
    if ans is None:
        return None, None
    return steps, ans


def _strip_boxed_expressions(text: str) -> str:
    """Remove balanced \\boxed{...} expressions (brace-depth aware)."""
    text = text or ""
    out: list[str] = []
    pos = 0
    marker = "\\boxed{"
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:idx])
        start = idx + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth != 0:
            # Unbalanced: drop the remainder so no marker leaks into steps.
            pos = len(text)
            break
        pos = i
    return "".join(out)


def _extract_orca_answer_and_steps(answer: str) -> tuple[Optional[str], Optional[str]]:
    """Shared OrcaMath extraction: (answer, steps_without_#### markers).

    P0: only explicit, unambiguous final-answer markers are accepted:
      - `#### <scalar>` (possibly mid-text; every marker must agree),
      - `\\boxed{<scalar>}` (scalar only; every box must agree),
      - `final answer is <scalar>` / `the answer is <scalar>` / `answer: <scalar>`
        where the whole clause is a single scalar.
    Premise/remainder scraping (`_last_number(a[-200:])`, weak "total/result is")
    is gone: rows with no explicit marker or conflicting/non-scalar markers are
    dropped (None, None).
    """
    a = _clean_text(answer)
    if not a:
        return None, None
    candidates: list[str] = []

    # 1) Explicit hash markers (#### <scalar>).
    hash_positions = [m.start() for m in re.finditer(r"####", a)]
    for idx, pos in enumerate(hash_positions):
        seg_end = hash_positions[idx + 1] if idx + 1 < len(hash_positions) else len(a)
        nl = a.find("\n", pos + 4)
        if nl != -1 and nl < seg_end:
            seg_end = nl
        val = _canonical_scalar_number(a[pos + 4 : seg_end])
        if val is None:
            return None, None
        candidates.append(val)

    # 2) Explicit boxed scalar answers.
    if "\\boxed" in a:
        boxed = _extract_all_boxed(a)
        mark_count = len(re.findall(r"\\boxed\s*\{", a))
        if not boxed or len(boxed) != mark_count:
            return None, None
        for content in boxed:
            val = _canonical_scalar_number(content)
            if val is None:
                return None, None
            candidates.append(val)

    # 3) Explicit final-answer clauses. The whole line tail must be one scalar:
    #    weak "total/result is" and trailing prose/multi-number clauses are
    #    deliberately rejected as ambiguous.
    for m in _ORCA_ANSWER_MARKER_RE.finditer(a):
        tail_start = m.end()
        nl = a.find("\n", tail_start)
        line_tail = a[tail_start : nl if nl != -1 else len(a)].strip()
        val = _canonical_scalar_number(line_tail)
        if val is None:
            return None, None
        candidates.append(val)

    if not candidates:
        return None, None
    if len(set(candidates)) != 1:
        return None, None
    ans = candidates[0]
    steps = re.sub(r"####[^\n]*", " ", a)
    steps = _strip_boxed_expressions(steps)
    steps = re.sub(
        r"(?is)\b(?:final\s+)?(?:the\s+)?answer\s*(?:is\s*:?|:)\s*"
        r"[-+]?\$?\d[\d,]*(?:\.\d+)?\s*[.!?]*",
        " ",
        steps,
    )
    steps = _GSM8K_TAIL_RE.sub("", steps)
    steps = re.sub(r"####", " ", steps)
    steps = re.sub(r"[ \t]+", " ", steps)
    steps = re.sub(r"\n\s*\n+", "\n", steps).strip()
    return ans, steps


def format_metamath_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "metamath",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    min_think_tokens: int = 8,
    math_format: str = "think",
    include_format_hint: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """meta-math/MetaMathQA row -> steps + #### answer (concise, 50M-friendly).

    math_format defaults to "think" (the legacy behavior for direct calls); stage
    builds pass --math-format explicitly (default "plain") so every ####-contract
    source shares one answer format. The user turn carries the exact eval/GRPO
    answer-format suffix (P1-3).
    """
    q = _clean_text(row.get("query"))
    resp = _clean_text(row.get("response"))
    if not q or not resp:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(resp):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None
    steps, ans = _extract_metamath_answer(resp)
    if steps is None or ans is None:
        return None
    if not tier2_complexity_ok(q, steps):
        return None
    think_toks = count_tokens(tokenizer, steps)
    if think_toks < min_think_tokens:
        return None
    if has_degenerate_repetition(steps):
        return None
    assistant_text, has_think = _format_math_answer(steps, f"#### {ans}", math_format)
    user_prompt = _apply_answer_format_suffix("gsm8k", q, include_format_hint=include_format_hint)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )


def format_orca_math_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "orca_math",
    max_assistant_tokens: int = 768,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    math_format: str = "plain",
    include_format_hint: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """microsoft/orca-math-word-problems-200k row -> question + explanation + `#### N`.

    Rows without a clean numeric gold are dropped instead of passed through with
    no `####` contract (P1-5/P1-28). The user turn carries the exact eval/GRPO
    answer-format suffix (P1-3).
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
    ans, steps = _extract_orca_answer_and_steps(a)
    if ans is None:
        return None
    if not steps:
        # A bare explicit marker (e.g. "#### 4" or "final answer is 4") still
        # carries a valid contract; give the trace a minimal scalar restatement.
        steps = f"The final answer is {ans}."
    if not tier2_complexity_ok(q, steps):
        return None
    if has_degenerate_repetition(steps):
        return None
    assistant_text, has_think = _format_math_answer(steps, f"#### {ans}", math_format)
    user_prompt = _apply_answer_format_suffix("gsm8k", q, include_format_hint=include_format_hint)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )


# ---------------------------------------------------------------------------
# Unified-contract math formatters (gsm8k / svamp / tier-1 arithmetic drills)
# ---------------------------------------------------------------------------

def format_gsm8k_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "gsm8k",
    max_assistant_tokens: int = 384,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    math_format: str = "plain",
    include_format_hint: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """openai/gsm8k train row -> question + steps + unified `#### N` tail.

    The source `answer` field carries `<<...>>` calculator annotations and a
    `#### N` tail; annotations are stripped and the tail is re-emitted under the
    shared math_format contract (never single-quoted).
    """
    q = _clean_text(row.get("question"))
    a = _clean_text(row.get("answer"))
    if not q or not a:
        return None
    if _has_forbidden_tokens(q) or _has_forbidden_tokens(a):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None
    m = _GSM8K_TAIL_RE.search(a)
    if not m:
        return None
    ans = m.group(1).replace(",", "")
    steps = strip_calc_tags(a[: m.start()])
    if not steps or has_degenerate_repetition(steps):
        return None
    assistant_text, has_think = _format_math_answer(steps, f"#### {ans}", math_format)
    user_prompt = _apply_answer_format_suffix("gsm8k", q, include_format_hint=include_format_hint)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )


def _pretty_equation(equation: str) -> str:
    """Render a compact SVAMP Equation string (`45-12=33`) with spaced operators."""
    return re.sub(r"\s*([+\-*/=])\s*", r" \1 ", equation).strip()


def format_svamp_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "svamp",
    max_assistant_tokens: int = 256,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    math_format: str = "plain",
    include_format_hint: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """ChilleD/SVAMP train row -> 1-step word problem + unified `#### N` tail.

    Gold is the dataset's `Answer` field (independent of the generated steps).
    When the `Equation` field parses as integer arithmetic AND its left-hand side
    evaluates exactly to `Answer`, the equation is rendered as the steps;
    otherwise a generic one-line step is used (and --verify-outcomes can still
    drop the row against the independent gold).
    """
    body = _clean_text(row.get("Body"))
    question = _clean_text(row.get("Question"))
    q = _clean_text(row.get("question_concat")) or f"{body} {question}".strip()
    raw_ans = row.get("Answer")
    if not q or raw_ans is None:
        return None
    ans = _last_number(str(raw_ans))
    if ans is None:
        return None
    if _has_forbidden_tokens(q):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(q):
        return None
    steps = ""
    equation = _clean_text(row.get("Equation"))
    if equation and _ARITH_EXPR_SAFE_RE.match(equation.replace("=", " ")):
        lhs = equation.split("=", 1)[0]
        val = _eval_arith_expression(lhs)
        if val is not None and str(val) == ans:
            steps = _pretty_equation(equation)
    if not steps:
        # P1-5: never emit content-free fake steps; require the dataset Equation
        # to evaluate exactly to the independent Answer field.
        return None
    if has_degenerate_repetition(steps):
        return None
    assistant_text, has_think = _format_math_answer(steps, f"#### {ans}", math_format)
    user_prompt = _apply_answer_format_suffix("gsm8k", q, include_format_hint=include_format_hint)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )


def _eval_arith_expression(expr: str) -> Optional[int]:
    """Evaluate a safe arithmetic expression with exact rational arithmetic.

    Safe by construction: AST-walked, numeric literals only. Decimal literals
    such as SVAMP's ``( 290.0 / 2.0 )`` are parsed exactly via ``Fraction``;
    only expressions whose exact value is an integer are returned. ``/`` is
    exact division: a non-divisible expression such as ``10/4`` returns None
    instead of silently flooring to 2 (P2-26).
    """
    expr = (expr or "").strip()
    if not expr or not _ARITH_EXPR_SAFE_RE.match(expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except (SyntaxError, ValueError):
        return None

    def _ev(n: ast.AST) -> Optional[Fraction]:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool):
                return None
            if isinstance(n.value, int):
                return Fraction(n.value)
            if isinstance(n.value, float):
                return Fraction(str(n.value))
            return None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _ev(n.operand)
            if val is None:
                return None
            return val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left = _ev(n.left)
            right = _ev(n.right)
            if left is None or right is None:
                return None
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            if isinstance(n.op, ast.Mult):
                return left * right
            if right == 0:
                return None
            return left / right
        return None

    val = _ev(node)
    if val is None or val.denominator != 1:
        return None
    return int(val)


def _place_value_parts(n: int) -> list[int]:
    """Return nonzero decimal place-value parts of n, largest first (456 -> [400,50,6])."""
    n = abs(int(n))
    parts: list[int] = []
    scale = 1
    while n > 0:
        digit = n % 10
        if digit:
            parts.append(digit * scale)
        n //= 10
        scale *= 10
    return list(reversed(parts))


def _add_decomposition_steps(a: int, b: int) -> str:
    a_parts = _place_value_parts(a) or [0]
    b_parts = _place_value_parts(b) or [0]
    expanded = a_parts + b_parts
    place_groups: list[int] = []
    scale = 1
    while a // scale > 0 or b // scale > 0:
        da = (a // scale) % 10
        db = (b // scale) % 10
        if da or db:
            place_groups.append((da + db) * scale)
        scale *= 10
    place_groups.reverse()
    lines = [
        f"{a} + {b}",
        "= " + " + ".join(str(p) for p in expanded),
    ]
    if len(place_groups) > 1:
        lines.append("= " + " + ".join(str(p) for p in place_groups))
    lines.append(f"= {a + b}")
    return "\n".join(lines)


def _sub_decomposition_steps(a: int, b: int) -> str:
    b_parts = _place_value_parts(b) or [0]
    lines = [f"{a} - {b}", f"= {a} - " + " - ".join(str(p) for p in b_parts)]
    cur = a
    remaining = list(b_parts)
    while len(remaining) > 1:
        cur -= remaining.pop(0)
        lines.append(f"= {cur} - " + " - ".join(str(p) for p in remaining))
    lines.append(f"= {a - b}")
    return "\n".join(lines)


def _mul_decomposition_steps(a: int, b: int) -> str:
    """Partial-product decomposition for multiplication; never single-line 3x3."""
    head = f"{a} * {b}"
    # Decompose the multi-digit operand with the most nonzero place parts.
    a_parts, b_parts = _place_value_parts(a), _place_value_parts(b)
    if len(b_parts) > len(a_parts):
        parts, other, from_b = b_parts, a, True
    else:
        parts, other, from_b = a_parts, b, False
    if len(parts) >= 2:
        if from_b:
            expanded = " + ".join(f"{a} * {p}" for p in parts)
            products = " + ".join(str(a * p) for p in parts)
        else:
            expanded = " + ".join(f"{p} * {b}" for p in parts)
            products = " + ".join(str(p * b) for p in parts)
        return "\n".join([head, f"= {expanded}", f"= {products}", f"= {a * b}"])
    # Only one nonzero place part (e.g. 90 * 2): factor out 10 / 100 stepwise.
    p = parts[0] if parts else 0
    if p >= 10 and (a >= 10 or b >= 10):
        scalar = p // 10
        if from_b:
            # b = scalar * 10; a * b = (a * scalar) * 10
            return "\n".join([
                head, f"= {a} * {scalar} * 10", f"= {a * scalar} * 10", f"= {a * b}",
            ])
        return "\n".join([
            head, f"= {scalar} * {b} * 10", f"= {scalar * b} * 10", f"= {a * b}",
        ])
    return f"{a} * {b} = {a * b}"


def _div_decomposition_steps(a: int, b: int, q: int) -> str:
    parts = _place_value_parts(q) or [q]
    if len(parts) <= 1:
        return f"{a} / {b} = {q}"
    expanded = " + ".join(str(b * p) for p in parts)
    quotients = " + ".join(str(p) for p in parts)
    return "\n".join(
        [f"{a} / {b}", f"= ({expanded}) / {b}", f"= {quotients}", f"= {q}"]
    )


_ARITH_SUBLEVELS = (
    "add_easy",
    "add_2digit",
    "add_3digit",
    "sub_easy",
    "sub_2digit",
    "sub_3digit",
    "mul_1x2",
    "mul_2x2",
    "mul_3x1",
    "div_small",
    "div_decomp",
    "div_two_digit",
    "two_step_add_mul",
    "two_step_mul_add",
    "two_step_paren",
    "two_step_add_sub",
)


def iter_arithmetic_drills(seed: int = 42, count: int = 0) -> Iterator[dict[str, Any]]:
    """Yield Python-generated exact tier-1 arithmetic drills split into sublevels.

    Sublevels cover 1-3 digit add/sub (with place-value decomposition), small and
    partial-product multiplication (never single-line 3-digit x 3-digit), exact
    division with quotient decomposition, and 2-step expressions. Every gold
    answer is computed with exact Python integer arithmetic; format_arithmetic_row
    independently re-evaluates the problem expression before emitting it.
    `count` <= 0 yields indefinitely; seeding is deterministic per run (`--seed`).
    """
    rng = random.Random(int(seed))
    emitted = 0
    seen_problems: set[str] = set()
    duplicate_attempts = 0
    while count <= 0 or emitted < count:
        sublevel = rng.choice(_ARITH_SUBLEVELS)
        if sublevel == "add_easy":
            a, b = rng.randint(1, 50), rng.randint(1, 50)
            kind = "add"
            problem = f"What is {a} + {b}?"
            steps = f"{a} + {b} = {a + b}"
            gold = a + b
        elif sublevel == "add_2digit":
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            kind = "add"
            problem = f"What is {a} + {b}?"
            steps = _add_decomposition_steps(a, b)
            gold = a + b
        elif sublevel == "add_3digit":
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            kind = "add"
            problem = f"What is {a} + {b}?"
            steps = _add_decomposition_steps(a, b)
            gold = a + b
        elif sublevel == "sub_easy":
            a = rng.randint(1, 50)
            b = rng.randint(1, a)
            kind = "sub"
            problem = f"What is {a} - {b}?"
            steps = f"{a} - {b} = {a - b}"
            gold = a - b
        elif sublevel == "sub_2digit":
            a = rng.randint(10, 99)
            b = rng.randint(10, a)
            kind = "sub"
            problem = f"What is {a} - {b}?"
            steps = _sub_decomposition_steps(a, b)
            gold = a - b
        elif sublevel == "sub_3digit":
            a = rng.randint(100, 999)
            b = rng.randint(100, a)
            kind = "sub"
            problem = f"What is {a} - {b}?"
            steps = _sub_decomposition_steps(a, b)
            gold = a - b
        elif sublevel == "mul_1x1":
            a, b = rng.randint(2, 9), rng.randint(2, 9)
            kind = "mul"
            problem = f"What is {a} * {b}?"
            steps = f"{a} * {b} = {a * b}"
            gold = a * b
        elif sublevel == "mul_1x2":
            a, b = rng.randint(10, 99), rng.randint(2, 9)
            kind = "mul"
            problem = f"What is {a} * {b}?"
            steps = _mul_decomposition_steps(a, b)
            gold = a * b
        elif sublevel == "mul_2x2":
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            kind = "mul"
            problem = f"What is {a} * {b}?"
            steps = _mul_decomposition_steps(a, b)
            gold = a * b
        elif sublevel == "mul_3x1":
            a, b = rng.randint(100, 999), rng.randint(2, 9)
            kind = "mul"
            problem = f"What is {a} * {b}?"
            steps = _mul_decomposition_steps(a, b)
            gold = a * b
        elif sublevel == "div_small":
            b = rng.randint(2, 20)
            q = rng.randint(2, 99)
            a = b * q
            kind = "div"
            problem = f"What is {a} / {b}?"
            steps = f"{a} / {b} = {q}"
            gold = q
        elif sublevel == "div_decomp":
            b = rng.randint(2, 9)
            q = rng.randint(12, 999)
            a = b * q
            kind = "div"
            problem = f"What is {a} / {b}?"
            steps = _div_decomposition_steps(a, b, q)
            gold = q
        elif sublevel == "div_two_digit":
            b = rng.randint(10, 99)
            q = rng.randint(2, 99)
            a = b * q
            kind = "div"
            problem = f"What is {a} / {b}?"
            steps = _div_decomposition_steps(a, b, q)
            gold = q
        else:
            a, b, c = rng.randint(0, 99), rng.randint(0, 99), rng.randint(0, 99)
            kind = "two_step"
            if sublevel == "two_step_add_mul":
                expr = f"{a} + {b} * {c}"
                steps = (
                    f"{b} * {c} = {b * c}\n"
                    f"{a} + {b * c} = {a + b * c}"
                )
                gold = a + b * c
            elif sublevel == "two_step_mul_add":
                expr = f"{a} * {b} + {c}"
                steps = (
                    f"{a} * {b} = {a * b}\n"
                    f"{a * b} + {c} = {a * b + c}"
                )
                gold = a * b + c
            elif sublevel == "two_step_paren":
                expr = f"({a} + {b}) * {c}"
                steps = (
                    f"{a} + {b} = {a + b}\n"
                    f"{a + b} * {c} = {(a + b) * c}"
                )
                gold = (a + b) * c
            else:
                expr = f"{a} + {b} - {c}"
                steps = (
                    f"{a} + {b} = {a + b}\n"
                    f"{a + b} - {c} = {a + b - c}"
                )
                gold = a + b - c
            problem = f"What is {expr}?"
        if problem in seen_problems and duplicate_attempts < 100:
            duplicate_attempts += 1
            continue
        seen_problems.add(problem)
        duplicate_attempts = 0
        emitted += 1
        yield {
            "problem": problem,
            "steps": steps,
            "answer": gold,
            "kind": kind,
            "sublevel": sublevel,
        }


def format_arithmetic_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "arithmetic_tier1",
    max_assistant_tokens: int = 256,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    math_format: str = "plain",
    include_format_hint: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Tier-1 arithmetic drill -> user problem + verified steps + `#### N` tail.

    The gold answer is re-verified at format time by evaluating the problem
    expression with exact Python integer arithmetic (independent of the
    generator's own computation); any mismatch drops the row.
    """
    problem = _clean_text(row.get("problem"))
    steps = _clean_text(row.get("steps"))
    raw_gold = row.get("answer")
    if not problem or not steps or raw_gold is None:
        return None
    try:
        gold = int(raw_gold)
    except (TypeError, ValueError):
        return None
    m = _ARITH_PROBLEM_RE.match(problem)
    if not m:
        return None
    val = _eval_arith_expression(m.group(1))
    if val is None or val != gold:
        # Gold does not match an independent exact evaluation of the problem.
        return None
    if _has_forbidden_tokens(problem) or _has_forbidden_tokens(steps):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(problem):
        return None
    if has_degenerate_repetition(steps):
        return None
    assistant_text, has_think = _format_math_answer(steps, f"#### {gold}", math_format)
    user_prompt = _apply_answer_format_suffix("gsm8k", problem, include_format_hint=include_format_hint)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    return _finalize_chatml_record(
        msgs, source_tag, tokenizer, max_assistant_tokens, max_total_tokens,
        contamination_filter, filter_slop=False, english_only=False, has_think=has_think,
    )


# ---------------------------------------------------------------------------
# Deterministic instruction-following drills (Stage 3a + small Stage 3b replay)
# ---------------------------------------------------------------------------

# Prompts used by eval_chat_smoke.py. Mirrored here (stdlib-only; eval_chat_smoke
# imports the model stack) so instruction drills/casual greetings can never leak
# an exact or near-exact eval prompt into training.
_EVAL_CHAT_SMOKE_PROTECTED_PROMPTS: tuple[str, ...] = (
    "what's up",
    "hi how are you?",
    "hey! tell me a quick joke.",
    "I'm thinking about getting a pet dog.",
    "Which breed is best for a small apartment?",
    "My favorite color is blue.",
    "What did I just say my favorite color is?",
    "Explain what gravity is in two simple sentences.",
    "Why is the sky blue? Keep it brief.",
    "What is the difference between RAM and storage?",
    "List exactly 3 healthy breakfast ideas as bullet points.",
    "Rewrite this to sound more polite: 'Send me the report now.'",
    (
        "Summarize in one sentence: The library will close early at 5 PM on Friday "
        "for roof repairs and reopen Monday at 9 AM."
    ),
    "What is photosynthesis?",
    "What is 17 * 6?",
    "A train leaves at 2:00 PM and travels at 60 mph. How far does it travel by 4:30 PM?",
    (
        "If all roses are flowers and some flowers fade quickly, "
        "can we conclude that all roses fade quickly?"
    ),
    "Sarah has 12 apples. She gives 4 to Tom and buys 7 more. How many apples does she have now?",
)
_EVAL_CHAT_SMOKE_PROTECTED_SYSTEM_PROMPTS: tuple[str, ...] = (
    "You are a concise, friendly assistant who answers in one sentence.",
)
_EVAL_SMOKE_PROTECTED_NORMS: tuple[str, ...] = tuple(
    normalize_for_contamination(p) for p in _EVAL_CHAT_SMOKE_PROTECTED_PROMPTS
)
_EVAL_SMOKE_PROTECTED_SYSTEM_NORMS: tuple[str, ...] = tuple(
    normalize_for_contamination(p) for p in _EVAL_CHAT_SMOKE_PROTECTED_SYSTEM_PROMPTS
)
_EVAL_SMOKE_EXACT_PROMPTS: frozenset[str] = frozenset(
    p.strip().lower() for p in _EVAL_CHAT_SMOKE_PROTECTED_PROMPTS
)


def _protected_text_overlap(
    text: str,
    protected_norms: tuple[str, ...],
    *,
    ngram: int = 4,
    ngram_ratio: float = 0.6,
) -> bool:
    norm = normalize_for_contamination(text)
    if not norm or not protected_norms:
        return False
    words = norm.split()
    gen_ngrams = (
        {" ".join(words[i : i + ngram]) for i in range(len(words) - ngram + 1)}
        if len(words) >= ngram
        else set()
    )
    for pnorm in protected_norms:
        if not pnorm:
            continue
        if norm == pnorm:
            return True
        if min(len(norm), len(pnorm)) >= 16 and (pnorm in norm or norm in pnorm):
            return True
        pwords = pnorm.split()
        if len(pwords) >= ngram:
            pset = {
                " ".join(pwords[i : i + ngram])
                for i in range(len(pwords) - ngram + 1)
            }
            if pset and len(pset & gen_ngrams) / len(pset) >= ngram_ratio:
                return True
    return False


def _leaks_eval_chat_smoke(prompt: str, system: str = "") -> bool:
    """True when an instruction drill matches/leaks an eval_chat_smoke prompt."""
    if _protected_text_overlap(prompt, _EVAL_SMOKE_PROTECTED_NORMS):
        return True
    if system:
        snorm = normalize_for_contamination(system)
        for pnorm in _EVAL_SMOKE_PROTECTED_SYSTEM_NORMS:
            if not pnorm:
                continue
            if snorm == pnorm:
                return True
            if min(len(snorm), len(pnorm)) >= 20 and (
                pnorm in snorm or snorm in pnorm
            ):
                return True
    return False


def _collides_with_eval_chat_smoke_exact(prompt: str) -> bool:
    """Exact-string collision check (used by casual greeting pairs)."""
    return str(prompt or "").strip().lower() in _EVAL_SMOKE_EXACT_PROMPTS


def _record_leaks_eval_chat_smoke(rec: dict[str, Any]) -> bool:
    """True when any user turn of a ChatML record leaks an eval_chat_smoke prompt."""
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return False
    system = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        content = _clean_text(m.get("content"))
        if role == "system":
            system = content
        elif role == "user":
            if _leaks_eval_chat_smoke(content, system):
                return True
    return False


_INSTR_LIST_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("healthy breakfast options", (
        "oatmeal with fresh berries", "whole grain toast with eggs",
        "plain greek yogurt with honey", "banana peanut butter smoothie",
        "vegetable omelette with spinach", "chia seed pudding with fruit",
        "cottage cheese with sliced peaches", "avocado toast on rye",
        "fruit salad with almonds", "warm millet porridge",
        "boiled eggs with sliced tomato", "whole wheat pancakes with apples",
    )),
    ("ways to save water at home", (
        "take shorter showers", "fix dripping faucets quickly",
        "run full laundry loads", "turn off taps while brushing",
        "collect rainwater for plants", "use a broom on driveways",
        "install low flow showerheads", "check toilets for leaks",
        "water garden in early morning", "reuse pasta water for plants",
        "wash vegetables in a bowl", "set dishwasher to eco mode",
    )),
    ("healthy lunch ideas", (
        "grilled chicken salad bowl", "lentil soup with carrots",
        "turkey wrap with lettuce", "quinoa bowl with roasted vegetables",
        "bean burrito with salsa", "tuna sandwich on whole wheat",
        "vegetable stir fry with rice", "chickpea salad with cucumber",
        "baked salmon with green beans", "tomato soup with whole grain crackers",
        "tofu rice bowl with broccoli", "egg salad on dark bread",
    )),
    ("simple ways to stay focused", (
        "keep your phone away", "work in short focused blocks",
        "write a clear task list", "remove extra desk clutter",
        "take brief regular breaks", "choose one task at a time",
        "turn off extra notifications", "drink enough water regularly",
        "prepare your workspace first", "set a timer for each block",
        "review progress every hour", "put needed tools within reach",
    )),
    ("household items to keep in a first aid kit", (
        "adhesive bandages of several sizes", "sterile gauze pads and tape",
        "an antiseptic wipe packet", "disposable medical gloves",
        "sharp tweezers for splinters", "a digital thermometer",
        "an elastic wrap bandage", "a small pair of scissors",
        "pain relief tablets", "a saline eye wash",
        "a cold compress pack", "a list of emergency numbers",
    )),
    ("ways to reduce household waste", (
        "reuse glass jars for storage", "bring reusable bags shopping",
        "compost fruit and vegetable scraps", "repair clothes instead of replacing them",
        "avoid single use plastic cutlery", "buy loose produce when possible",
        "donate unused household items", "print only essential documents",
        "use refillable water bottles", "plan meals before grocery shopping",
        "share extra food with neighbors", "choose durable household tools",
    )),
    ("tips for a tidy bedroom", (
        "make the bed every morning", "put clothes in their drawers",
        "clear cups from the nightstand", "open the curtains for daylight",
        "fold blankets at the end of the bed", "keep only essential items on the desk",
        "empty the wastebasket daily", "store shoes on a small rack",
        "sort papers into one folder", "wipe dusty surfaces each week",
        "return borrowed books to the shelf", "keep charging cables in a drawer",
    )),
    ("simple exercises for beginners", (
        "walk briskly for ten minutes", "practice gentle neck stretches",
        "do five bodyweight squats", "hold a steady wall plank",
        "try slow arm circles", "perform light marching in place",
        "stretch hamstrings while seated", "do ten standing calf raises",
        "practice slow shoulder rolls", "try a short stationary bike ride",
        "do gentle knee lifts", "take a relaxed evening walk",
    )),
    ("books suitable for young readers", (
        "Charlotte's Web by E. B. White", "The Wind in the Willows by Kenneth Grahame",
        "Matilda by Roald Dahl", "The Little Prince by Antoine de Saint-Exupery",
        "Stuart Little by E. B. White", "The Secret Garden by Frances Hodgson Burnett",
        "Black Beauty by Anna Sewell", "The Tale of Peter Rabbit by Beatrix Potter",
        "The Lion the Witch and the Wardrobe", "Anne of Green Gables by L. M. Montgomery",
        "The Velveteen Rabbit by Margery Williams", "The Wonderful Wizard of Oz",
    )),
    ("ways to prepare for a job interview", (
        "research the company carefully", "rehearse answers out loud",
        "prepare thoughtful questions to ask", "review your resume details",
        "arrive early at the location", "dress in neat professional clothes",
        "bring copies of your resume", "plan your route in advance",
        "practice a confident introduction", "note examples of past work",
        "turn off your phone beforehand", "thank the interviewer politely",
    )),
    ("simple tips for learning a new language", (
        "practice a few words daily", "listen to short native audio",
        "keep a small vocabulary notebook", "speak simple phrases aloud",
        "label household objects with words", "review old words each week",
        "watch short shows with subtitles", "write a daily sentence",
        "find a patient conversation partner", "read short children's stories",
        "record yourself speaking clearly", "celebrate small weekly progress",
    )),
    ("ideas for a relaxing weekend", (
        "take a slow morning walk", "visit a local public library",
        "prepare a simple home meal", "call an old friend",
        "read a short novel", "tidy one small corner of home",
        "watch a gentle documentary", "plant a few herb seeds",
        "bake a simple loaf of bread", "take a short bike ride",
        "write a few journal pages", "enjoy tea on the balcony",
    )),
)

_INSTR_CONTEXTS: tuple[str, ...] = (
    "", " for a beginner", " for a busy weekday", " for a student",
    " for a small apartment", " for a quick guide", " in plain language",
    " for a short checklist", " for everyday use", " for a weekend",
    " for a family", " for a class project", " for a friend",
    " for a first attempt", " for a simple plan", " for a healthy routine",
    " for a travel note", " for a budget plan", " for a calm routine",
    " for a clear answer",
)

_INSTR_BULLET_FORMATS: tuple[str, ...] = (
    "Give a bulleted list of exactly {n} {cat}{ctx}. Reply with only the list and stop.",
    "Give exactly {n} {cat} as bullet points{ctx}. Reply with only the list and stop.",
    "As a bulleted list, name exactly {n} {cat}{ctx}. Stop after the last bullet.",
    "Provide exactly {n} {cat} as bullet points, one per line{ctx}. Reply with only the list and stop.",
    "Write exactly {n} bullet points naming {cat}{ctx}. Do not add any other text and stop.",
    "List exactly {n} {cat}{ctx} and use bullet points, then stop immediately.",
    "Using bullet points, list exactly {n} {cat}{ctx}. Reply with just the list.",
    "Show exactly {n} {cat} as bullet points{ctx}. Answer with the list only.",
)

_INSTR_NUMBERED_FORMATS: tuple[str, ...] = (
    "List exactly {n} {cat} as a numbered list{ctx}. Reply with only the list and stop.",
    "Give exactly {n} {cat} in a numbered list{ctx}. Reply with only the list and stop.",
    "As a numbered list, name exactly {n} {cat}{ctx}. Stop after the last item.",
    "Provide exactly {n} {cat} as numbered items, one per line{ctx}. Reply with only the list and stop.",
    "Write exactly {n} numbered points naming {cat}{ctx}. Do not add any other text and stop.",
    "List exactly {n} {cat} using numbers{ctx}, then stop immediately.",
    "Using a numbered list, list exactly {n} {cat}{ctx}. Reply with just the list.",
    "Show exactly {n} {cat} as numbered items{ctx}. Answer with the list only.",
)

_INSTR_ONE_SENTENCE_FACTS: tuple[tuple[str, str], ...] = (
    ("photosynthesis", "Photosynthesis is how green plants use sunlight, water, and carbon dioxide to make food."),
    ("gravity", "Gravity is the force that pulls objects with mass toward one another."),
    ("evaporation", "Evaporation is the process where liquid water changes into water vapor."),
    ("the water cycle", "The water cycle describes water moving between the ground, oceans, and air."),
    ("a habitat", "A habitat is the natural place where a plant or animal lives and finds food."),
    ("recycling", "Recycling is the process of collecting used materials and turning them into new products."),
    ("a food chain", "A food chain shows how energy moves from plants through animals that eat them."),
    ("a magnet", "A magnet is an object that can attract certain metals such as iron and nickel."),
    ("a river", "A river is a large natural stream of fresh water flowing toward a lake or ocean."),
    ("a glacier", "A glacier is a large mass of slow moving ice formed from packed snow over many years."),
    ("the moon", "The moon is Earth's natural satellite that orbits our planet and reflects sunlight."),
    ("a volcano", "A volcano is an opening in Earth's surface where hot rock and gas can escape."),
    ("a seed", "A seed is a small plant structure that can grow into a new plant when conditions are right."),
    ("a cloud", "A cloud is a visible collection of tiny water droplets or ice crystals floating in the air."),
    ("a battery", "A battery stores chemical energy and releases it as electrical energy for devices."),
    ("a shadow", "A shadow is a dark area created when an object blocks light from reaching a surface."),
    ("a map", "A map is a drawing that shows the layout of places, roads, and land features."),
    ("a thermometer", "A thermometer is a tool that measures temperature and displays the result."),
    ("a compass", "A compass is an instrument that uses a magnetic needle to show direction."),
    ("a library", "A library is a place where people can read, borrow, and study books and other materials."),
    ("a pulley", "A pulley is a simple machine with a wheel and rope that helps lift heavy objects."),
    ("a bridge", "A bridge is a structure built to carry people and vehicles across an obstacle."),
    ("a farm", "A farm is an area of land used to grow crops and raise animals for food."),
    ("a dictionary", "A dictionary is a reference book that lists words and explains their meanings."),
    ("a calendar", "A calendar is a system for organizing days, weeks, and months of the year."),
    ("a garden", "A garden is a piece of land where flowers, vegetables, or herbs are grown."),
    ("a telescope", "A telescope is an optical tool that makes distant objects appear larger and clearer."),
    ("a microphone", "A microphone is a device that captures sound waves and converts them into signals."),
    ("a lighthouse", "A lighthouse is a tall tower with a bright light that helps ships find their way."),
    ("a compass rose", "A compass rose is a drawing on a map that shows the directions north, south, east, and west."),
)

_INSTR_ONE_SENTENCE_FORMATS: tuple[str, ...] = (
    "Explain {topic} in exactly one sentence{ctx}. Reply with one sentence and stop.",
    "Describe {topic} in one sentence{ctx}. Reply with only that sentence.",
    "Tell me about {topic} in a single sentence{ctx}. Stop after one sentence.",
    "Answer in exactly one sentence: what is {topic}?{ctx} Reply with one sentence only.",
    "Give one concise sentence explaining {topic}{ctx}. Reply with only that sentence and stop.",
    "Summarize {topic} in one sentence{ctx}. Reply with only the sentence.",
    "Define {topic} using exactly one short sentence{ctx}. Stop after that sentence.",
    "In one sentence only, explain {topic}{ctx}. Reply with just the sentence.",
)

_INSTR_REWRITE_PAIRS: tuple[tuple[str, str], ...] = (
    ("Send me the report before noon.", "Please send me the report before noon when you have a moment."),
    ("Give me the password immediately.", "Could you please share the password when convenient?"),
    ("Fix this bug today.", "Could you please fix this bug today if you have time?"),
    ("Call me back right away.", "Please call me back when you get a chance."),
    ("Bring me some coffee.", "Would you kindly bring me some coffee when you can?"),
    ("Move your car from my spot.", "Could you please move your car from my spot?"),
    ("I need the files now.", "Please share the files with me as soon as you can."),
    ("Explain this again.", "Could you please explain that again when you have a moment?"),
    ("Close the window.", "Please close the window if you do not mind."),
    ("Reply to my email.", "Could you please reply to my email when convenient?"),
    ("Turn down the music.", "Would you please turn down the music a little?"),
    ("Lend me your pen.", "Could I please borrow your pen for a moment?"),
    ("Wait for me outside.", "Please wait for me outside if that works for you."),
    ("Check my work.", "Could you please check my work when you have time?"),
    ("Cancel the meeting.", "Please cancel the meeting if you think that is best."),
    ("Open the door.", "Could you please open the door when you can?"),
    ("Finish the draft tonight.", "Could you please finish the draft tonight if possible?"),
    ("Stop talking so loudly.", "Would you please speak a little more quietly?"),
    ("Send the invoice again.", "Could you please send the invoice again when convenient?"),
    ("Meet me at noon.", "Would you be able to meet me at noon if that works?"),
)

_INSTR_REWRITE_FORMATS: tuple[str, ...] = (
    "Rewrite this to sound more polite: '{src}'. Reply with only the rewritten sentence and stop.",
    "Make this request polite: '{src}'. Reply with one sentence only and stop.",
    "Rewrite the following request in a polite tone: '{src}'. Stop after one sentence.",
    "Change this message to be more polite without changing its meaning: '{src}'. Reply with only the rewrite.",
    "Rephrase this politely in one sentence: '{src}'. Reply with the sentence only and stop.",
    "Write a polite version of: '{src}'. Reply with exactly one sentence and stop.",
)

_INSTR_SUMMARIZE_PAIRS: tuple[tuple[str, str], ...] = (
    ("The post office will open late at 10 AM on Thursday for staff training and resume normal hours Friday.",
     "The post office will open late Thursday for staff training and resume normal hours Friday."),
    ("The city bus route will change next month to serve the new hospital and the central market.",
     "The city bus route will change next month to reach the hospital and market."),
    ("A heavy storm delayed the evening train by almost two hours, and passengers waited inside the station.",
     "A storm delayed the evening train by nearly two hours while passengers waited inside."),
    ("The school gym will host a science fair on Saturday, and students will present more than thirty projects.",
     "The school gym will host a science fair Saturday featuring over thirty student projects."),
    ("The bakery opens at seven every morning, sells fresh bread until noon, and closes on Sundays.",
     "The bakery opens daily at seven, sells bread until noon, and closes Sundays."),
    ("Volunteers collected old coats this week and will give them to families before the cold weather arrives.",
     "Volunteers collected old coats to give to families before the cold weather arrives."),
    ("The museum added a new wing with ancient pottery and plans to open it to visitors next spring.",
     "The museum added a pottery wing that will open to visitors next spring."),
    ("Rainfall was above average this spring, so local farmers expect a strong wheat harvest this year.",
     "Above average spring rainfall has local farmers expecting a strong wheat harvest."),
    ("The community garden needs more helpers on weekends to water plants and repair wooden beds.",
     "The community garden needs weekend volunteers to water plants and repair beds."),
    ("A new bicycle lane will open downtown next month and connect the park to the train station.",
     "A new downtown bicycle lane will open next month linking the park to the station."),
    ("The town council voted to extend park hours during summer and add more lights along the paths.",
     "The town council extended summer park hours and added lights along the paths."),
    ("Students raised money for new classroom books by selling handmade cards at the spring festival.",
     "Students raised money for classroom books by selling handmade cards at the festival."),
    ("The ferry will run every thirty minutes this weekend because many visitors are expected at the island.",
     "The ferry will run every thirty minutes this weekend for the many island visitors."),
    ("A local repair shop fixed forty broken bicycles last month and donated ten of them to children.",
     "A repair shop fixed forty bicycles last month and donated ten to children."),
    ("The weather service predicts clear skies tomorrow morning followed by light rain in the late afternoon.",
     "The weather service predicts clear skies tomorrow morning and light rain in the afternoon."),
    ("The new grocery store will open on Main Street in October and hire about fifty local workers.",
     "A new grocery store will open on Main Street in October and hire about fifty workers."),
    ("The firefighters visited three schools this week to teach children about kitchen safety and smoke alarms.",
     "Firefighters visited three schools to teach children about kitchen safety and smoke alarms."),
    ("The river trail reopened after repairs, and hikers can now cross the new wooden footbridge.",
     "The river trail reopened after repairs with a new wooden footbridge for hikers."),
    ("A winter coat drive at the community center will continue through the end of the month.",
     "A community center coat drive will continue through the end of the month."),
    ("The orchestra will perform a free concert in the park on Sunday evening and welcome families.",
     "The orchestra will give a free family concert in the park on Sunday evening."),
)

_INSTR_SUMMARIZE_FORMATS: tuple[str, ...] = (
    "Summarize the following in exactly one sentence: {src} Reply with one sentence and stop.",
    "Give a one sentence summary of this passage: {src} Reply with only the sentence.",
    "Summarize this text in a single sentence and stop: {src}",
    "In exactly one sentence, summarize: {src} Reply with the sentence only.",
    "Write one concise sentence that summarizes this passage: {src} Stop after one sentence.",
    "Provide a one sentence summary of: {src} Reply with one sentence and nothing else.",
)

_INSTR_SYSTEM_SENTENCE_PROMPTS: tuple[str, ...] = (
    "You are a concise, friendly assistant who answers in one short sentence.",
    "You are a concise, friendly assistant who always answers in exactly one sentence.",
    "You must reply with one short sentence and then stop.",
    "You are a helpful tutor who answers each question in one sentence.",
    "Always answer the user using exactly one sentence.",
    "You are a calm assistant who answers every question in a single sentence.",
    "You are a direct assistant who replies in one sentence only and then stops.",
    "You are a patient teacher who explains things in exactly one sentence.",
)

_INSTR_SYSTEM_BULLET_PROMPTS: tuple[str, ...] = (
    "You are a helpful assistant who always answers with exactly 2 bullet points.",
    "You must answer using exactly 2 bullet points and nothing else.",
    "You are a list making assistant who replies with exactly 2 bullet points.",
    "Always reply with exactly two bullet points and then stop.",
)


def _count_sentences(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    parts = [p for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]
    return len(parts)


def validate_instruction_drill_row(row: dict[str, Any]) -> bool:
    """Validate one generated instruction drill's structural constraints."""
    prompt = _clean_text(row.get("prompt"))
    response = _clean_text(row.get("response"))
    kind = str(row.get("kind") or "").strip()
    if not prompt or not response or not kind:
        return False
    if not re.search(r"\b(?:stop|only|nothing else|just the)\b", prompt, re.IGNORECASE):
        return False
    expected_n = int(row.get("expected_list_count") or 0)
    if kind in ("bullets", "numbered"):
        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        if len(lines) != expected_n or expected_n < 1:
            return False
        items: list[str] = []
        if kind == "bullets":
            for ln in lines:
                m = re.match(r"^-\s+(.+)$", ln)
                if not m:
                    return False
                items.append(m.group(1).strip())
        else:
            for idx, ln in enumerate(lines, start=1):
                m = re.match(r"^(\d+)\.\s+(.+)$", ln)
                if not m or int(m.group(1)) != idx:
                    return False
                items.append(m.group(2).strip())
        if any(not it for it in items):
            return False
        norm_items = [re.sub(r"\s+", " ", it.lower()).strip() for it in items]
        if len(set(norm_items)) != len(norm_items):
            return False
    elif kind == "rewrite":
        if _count_sentences(response) != 1 or not response.rstrip().endswith((".", "!", "?")):
            return False
        if not re.search(
            r"\b(?:please|could you|would you|kindly|thank you)\b", response, re.IGNORECASE
        ):
            return False
    elif kind == "system_prompt":
        system = str(row.get("system") or "").lower()
        if not system:
            return False
        if "bullet" in system:
            lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
            if len(lines) != expected_n or expected_n < 1:
                return False
            for ln in lines:
                if not re.match(r"^-\s+.+$", ln):
                    return False
        elif "one sentence" in system or "single sentence" in system or "1 sentence" in system:
            if _count_sentences(response) != 1:
                return False
        else:
            if _count_sentences(response) != 1:
                return False
    else:
        # one_sentence and summarize both require exactly one sentence.
        if _count_sentences(response) != 1 or not response.rstrip().endswith((".", "!", "?")):
            return False
    return True


def iter_instruction_drills(
    seed: int = 42, count: int = 0
) -> Iterator[dict[str, Any]]:
    """Yield deterministic instruction-following drills for Stage 3a/3b replay.

    Covers exact bullet/numbered counts with unique list items, one-sentence
    limits, polite rewrite, single-sentence summarize, and system-prompt
    adherence, always with explicit concise stop instructions. Seeded per run;
    `count` <= 0 yields indefinitely.
    """
    rng = random.Random(int(seed))
    emitted = 0
    seen_prompts: set[str] = set()

    def _unique_prompt(make_prompt: Callable[[], tuple[dict[str, Any], str]]) -> dict[str, Any]:
        for _attempt in range(400):
            row, prompt = make_prompt()
            if _leaks_eval_chat_smoke(prompt, str(row.get("system") or "")):
                continue
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                return row
        # Deterministic non-leaking fallback (never emits an eval prompt).
        row = {
            "prompt": (
                "Explain one simple everyday idea in exactly one sentence and stop. "
                f"Focus on example {len(seen_prompts)}."
            ),
            "response": (
                "A simple everyday idea can be explained clearly in one short sentence."
            ),
            "kind": "one_sentence",
            "system": "",
            "expected_list_count": 0,
            "expected_sentences": 1,
        }
        prompt = row["prompt"]
        seen_prompts.add(prompt)
        return row

    while count <= 0 or emitted < count:
        kind_choice = rng.choice(
            ("bullets", "numbered", "one_sentence", "rewrite", "summarize", "system_prompt")
        )

        def _make() -> tuple[dict[str, Any], str]:
            if kind_choice in ("bullets", "numbered"):
                n = rng.randint(2, 5)
                cat, pool = rng.choice(_INSTR_LIST_CATEGORIES)
                items = rng.sample(list(pool), n)
                ctx = rng.choice(_INSTR_CONTEXTS)
                fmt = rng.choice(
                    _INSTR_BULLET_FORMATS if kind_choice == "bullets" else _INSTR_NUMBERED_FORMATS
                )
                prompt = fmt.format(n=n, cat=cat, ctx=ctx)
                if kind_choice == "bullets":
                    response = "\n".join(f"- {it}" for it in items)
                else:
                    response = "\n".join(
                        f"{i}. {it}" for i, it in enumerate(items, start=1)
                    )
                row = {
                    "prompt": prompt,
                    "response": response,
                    "kind": kind_choice,
                    "system": "",
                    "expected_list_count": n,
                    "expected_sentences": 0,
                }
                return row, prompt
            if kind_choice == "one_sentence":
                topic, sentence = rng.choice(_INSTR_ONE_SENTENCE_FACTS)
                ctx = rng.choice(_INSTR_CONTEXTS)
                fmt = rng.choice(_INSTR_ONE_SENTENCE_FORMATS)
                prompt = fmt.format(topic=topic, ctx=ctx)
                row = {
                    "prompt": prompt,
                    "response": sentence,
                    "kind": "one_sentence",
                    "system": "",
                    "expected_list_count": 0,
                    "expected_sentences": 1,
                }
                return row, prompt
            if kind_choice == "rewrite":
                src, polite = rng.choice(_INSTR_REWRITE_PAIRS)
                fmt = rng.choice(_INSTR_REWRITE_FORMATS)
                prompt = fmt.format(src=src)
                row = {
                    "prompt": prompt,
                    "response": polite,
                    "kind": "rewrite",
                    "system": "",
                    "expected_list_count": 0,
                    "expected_sentences": 1,
                }
                return row, prompt
            if kind_choice == "summarize":
                passage, summary = rng.choice(_INSTR_SUMMARIZE_PAIRS)
                fmt = rng.choice(_INSTR_SUMMARIZE_FORMATS)
                prompt = fmt.format(src=passage)
                row = {
                    "prompt": prompt,
                    "response": summary,
                    "kind": "summarize",
                    "system": "",
                    "expected_list_count": 0,
                    "expected_sentences": 1,
                }
                return row, prompt
            # system_prompt adherence
            if rng.random() < 0.30:
                system = rng.choice(_INSTR_SYSTEM_BULLET_PROMPTS)
                cat, pool = rng.choice(_INSTR_LIST_CATEGORIES)
                items = rng.sample(list(pool), 2)
                prompt = (
                    f"List two {cat} as bullet points. Reply with only the list and stop."
                )
                response = "\n".join(f"- {it}" for it in items)
                row = {
                    "prompt": prompt,
                    "response": response,
                    "kind": "system_prompt",
                    "system": system,
                    "expected_list_count": 2,
                    "expected_sentences": 0,
                }
                return row, prompt
            topic, sentence = rng.choice(_INSTR_ONE_SENTENCE_FACTS)
            system = rng.choice(_INSTR_SYSTEM_SENTENCE_PROMPTS)
            prompt = f"What is {topic}? Reply with exactly one sentence and stop."
            row = {
                "prompt": prompt,
                "response": sentence,
                "kind": "system_prompt",
                "system": system,
                "expected_list_count": 0,
                "expected_sentences": 1,
            }
            return row, prompt

        row = _unique_prompt(_make)
        emitted += 1
        yield row


def format_instruction_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "instruction_drills",
    max_assistant_tokens: int = 384,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    filter_slop: bool = True,
    english_only: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one instruction drill into a ChatML row with 8-80 token answers."""
    if not validate_instruction_drill_row(row):
        return None
    prompt = _clean_text(row.get("prompt"))
    response = _clean_text(row.get("response"))
    system = _clean_text(row.get("system"))
    if not prompt or not response:
        return None
    if _has_forbidden_tokens(prompt) or _has_forbidden_tokens(response):
        return None
    if system and _has_forbidden_tokens(system):
        return None
    if _MATH_COT_RE.search(prompt) or _MATH_COT_RE.search(response):
        return None
    if _leaks_eval_chat_smoke(prompt, system):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(prompt):
        return None
    answer_toks = count_tokens(tokenizer, response)
    if answer_toks < 8 or answer_toks > 80:
        return None
    if has_degenerate_repetition(response):
        return None
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    )
    out = _finalize_chatml_record(
        msgs,
        source_tag,
        tokenizer,
        max_assistant_tokens,
        max_total_tokens,
        contamination_filter,
        filter_slop=filter_slop,
        english_only=english_only,
        has_think=False,
    )
    if out is not None:
        out[0]["drill_kind"] = str(row.get("kind") or "")
    return out


# ---------------------------------------------------------------------------
# Casual greeting pairs (Stage 3a) and short verified BBH CoT drills (Stage 3b)
# ---------------------------------------------------------------------------

_CASUAL_GREETING_PAIRS: tuple[tuple[str, str], ...] = (
    ("hey there", "hey! what can i help you with?"),
    ("what's up?", "not much, just ready to help. what do you need?"),
    ("how's it going?", "it's going well, thanks! how can i help?"),
    ("hi!", "hi! what can i do for you today?"),
    ("hello there", "hello! how can i help you today?"),
    ("good morning!", "good morning! what would you like to do today?"),
    ("good afternoon", "good afternoon! how can i help?"),
    ("good evening", "good evening! what can i help you with?"),
    ("hey, how are you?", "i'm doing well, thanks! how are you doing?"),
    ("how have you been?", "i've been doing great, thanks for asking. how can i help?"),
    ("nice to meet you", "nice to meet you too! what can i help with?"),
    ("thanks!", "you're welcome! let me know if you need anything else."),
    ("thank you so much", "you're welcome! i'm happy to help."),
    ("bye!", "goodbye! have a great day."),
    ("see you later", "see you later! take care."),
    ("good night", "good night! sleep well."),
    ("what's new?", "not much here. what can i help you with?"),
    ("yo", "hey! what do you need?"),
    ("hi there!", "hello! how can i help?"),
    ("morning!", "good morning! what can i do for you?"),
    ("afternoon!", "good afternoon! how can i help?"),
    ("evening!", "good evening! how can i help?"),
    ("long time no see", "good to see you again! how can i help?"),
    ("hope you're doing well", "thanks, i am! i hope you're doing well too. how can i help?"),
)


def iter_casual_greeting_drills(
    seed: int = 42, count: int = 0
) -> Iterator[dict[str, Any]]:
    """Yield clean, diverse short casual-greeting pairs (no eval collisions)."""
    pairs = [
        (p, r)
        for p, r in _CASUAL_GREETING_PAIRS
        if not _collides_with_eval_chat_smoke_exact(p)
    ]
    rng = random.Random(int(seed))
    rng.shuffle(pairs)
    emitted = 0
    for prompt, response in pairs:
        if count > 0 and emitted >= count:
            break
        yield {
            "prompt": prompt,
            "response": response,
            "kind": "casual_greeting",
        }
        emitted += 1


def format_casual_greeting_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "casual_greetings",
    max_assistant_tokens: int = 128,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    filter_slop: bool = True,
    english_only: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one casual-greeting pair into a short ChatML chat record."""
    prompt = _clean_text(row.get("prompt"))
    response = _clean_text(row.get("response"))
    if not prompt or not response:
        return None
    if _collides_with_eval_chat_smoke_exact(prompt):
        return None
    if _has_forbidden_tokens(prompt) or _has_forbidden_tokens(response):
        return None
    if is_refusal_boilerplate(response) or is_nsfw_prompt(prompt) or is_nsfw_prompt(response):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(prompt):
        return None
    if has_degenerate_repetition(response):
        return None
    msgs = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    return _finalize_chatml_record(
        msgs,
        source_tag,
        tokenizer,
        max_assistant_tokens,
        max_total_tokens,
        contamination_filter,
        filter_slop=filter_slop,
        english_only=english_only,
        has_think=False,
    )


# Convenience aliases for callers/tests that use the plural form.
iter_casual_greetings = iter_casual_greeting_drills
format_casual_greetings_row = format_casual_greeting_row


_BBH_NAMES: tuple[str, str, str] = ("Alice", "Bob", "Carol")
_BBH_NAME_LETTERS = {"Alice": "A", "Bob": "B", "Carol": "C"}
_BBH_DIRS: tuple[str, ...] = ("north", "east", "south", "west")
_BBH_DIR_VECTORS = {
    "north": (0, 1),
    "east": (1, 0),
    "south": (0, -1),
    "west": (-1, 0),
}
_BBH_LEFT = {"north": "west", "west": "south", "south": "east", "east": "north"}
_BBH_RIGHT = {"north": "east", "east": "south", "south": "west", "west": "north"}
_BBH_AROUND = {"north": "south", "south": "north", "east": "west", "west": "east"}


def _bbh_make_nav(rng: random.Random, idx: int) -> dict[str, Any]:
    start_dir = rng.choice(_BBH_DIRS)
    actions: list[tuple[str, Optional[int]]] = []
    if idx % 2 == 0:
        a = rng.randint(1, 4)
        b = rng.randint(1, 4)
        actions = [
            ("walk", a), ("right", None),
            ("walk", b), ("right", None),
            ("walk", a), ("right", None),
            ("walk", b), ("right", None),
        ]
    else:
        for _ in range(rng.randint(2, 4)):
            if rng.random() < 0.6:
                actions.append(("walk", rng.randint(1, 4)))
            else:
                actions.append((rng.choice(("left", "right", "around")), None))
    x = y = 0
    direction = start_dir
    phrases: list[str] = []
    trace: list[str] = [f"Start at (0, 0) facing {start_dir}."]
    for kind, val in actions:
        if kind == "walk":
            dx, dy = _BBH_DIR_VECTORS[direction]
            x += dx * int(val or 0)
            y += dy * int(val or 0)
            unit = "step" if int(val or 0) == 1 else "steps"
            phrases.append(f"walk forward {val} {unit}")
            trace.append(f"Walk forward {val} {unit} -> ({x}, {y}).")
        elif kind == "left":
            direction = _BBH_LEFT[direction]
            phrases.append("turn left")
            trace.append(f"Turn left -> facing {direction}.")
        elif kind == "right":
            direction = _BBH_RIGHT[direction]
            phrases.append("turn right")
            trace.append(f"Turn right -> facing {direction}.")
        else:
            direction = _BBH_AROUND[direction]
            phrases.append("turn around")
            trace.append(f"Turn around -> facing {direction}.")
    at_start = (x == 0 and y == 0)
    trace.append(
        "The person is back at the starting point."
        if at_start
        else "The person is not back at the starting point."
    )
    answer = "Yes" if at_start else "No"
    question = (
        f"A person starts at the origin facing {start_dir}. "
        f"They {', '.join(phrases)}. "
        "Are they back at the starting point?"
    )
    return {
        "task": "bbh_nav",
        "question": question,
        "steps": "\n".join(trace),
        "answer": answer,
        "kind": "bbh_nav_cot",
    }


def _bbh_make_bool_expr(
    rng: random.Random, depth: int
) -> tuple[str, bool, list[str]]:
    if depth <= 0 or (depth < 2 and rng.random() < 0.35):
        val = rng.choice((True, False))
        return ("True" if val else "False"), val, []
    op = rng.choice(("not", "and", "or"))
    if op == "not":
        sub_s, sub_v, sub_trace = _bbh_make_bool_expr(rng, depth - 1)
        val = not sub_v
        expr = f"not ({sub_s})"
        trace = sub_trace + [f"not {sub_v} is {val}."]
        return expr, val, trace
    left_s, left_v, left_trace = _bbh_make_bool_expr(rng, depth - 1)
    right_s, right_v, right_trace = _bbh_make_bool_expr(rng, depth - 1)
    val = (left_v and right_v) if op == "and" else (left_v or right_v)
    expr = f"({left_s}) {op} ({right_s})"
    trace = left_trace + right_trace + [f"{left_v} {op} {right_v} is {val}."]
    return expr, val, trace


def _bbh_make_bool(rng: random.Random, _idx: int) -> dict[str, Any]:
    expr, val, trace = _bbh_make_bool_expr(rng, rng.randint(2, 3))
    answer = "True" if val else "False"
    trace = trace + [f"The expression evaluates to {answer}."]
    question = f"Evaluate the boolean expression: {expr}."
    return {
        "task": "bbh_bool",
        "question": question,
        "steps": "\n".join(trace),
        "answer": answer,
        "kind": "bbh_bool_cot",
    }


def _bbh_make_track(rng: random.Random, _idx: int) -> dict[str, Any]:
    initial = rng.choice(_BBH_NAMES)
    holder = initial
    swaps: list[tuple[str, str]] = []
    for _ in range(rng.randint(2, 4)):
        a, b = rng.sample(_BBH_NAMES, 2)
        swaps.append((a, b))
    swap_sentences: list[str] = []
    trace: list[str] = [f"Start: {initial} has the ball."]
    for i, (a, b) in enumerate(swaps):
        if i == 0:
            prefix = "First"
        elif i == len(swaps) - 1:
            prefix = "Finally"
        else:
            prefix = "Next"
        swap_sentences.append(f"{prefix}, {a} and {b} swap places.")
        if holder == a:
            holder = b
        elif holder == b:
            holder = a
        trace.append(f"{a} and {b} swap places, so the ball is with {holder}.")
    letter = _BBH_NAME_LETTERS[holder]
    trace.append(f"{holder} has the ball, which is option ({letter}).")
    answer = f"({letter})"
    options = "\n".join(
        f"({_BBH_NAME_LETTERS[name]}) {name}" for name in _BBH_NAMES
    )
    question = (
        "Alice, Bob, and Carol are playing a game. "
        f"{initial} starts with the ball. "
        f"{' '.join(swap_sentences)} "
        "Who has the ball at the end?\nOptions:\n"
        f"{options}"
    )
    return {
        "task": "bbh_track3",
        "question": question,
        "steps": "\n".join(trace),
        "answer": answer,
        "kind": "bbh_track3_cot",
    }


def iter_bbh_cot_drills(
    seed: int = 42, count: int = 0
) -> Iterator[dict[str, Any]]:
    """Yield clean, verified short BBH bool/nav/track3 CoT examples for Stage 3b.

    Every gold answer is computed from the generated scenario (grid simulation,
    boolean evaluation, holder tracking), so examples are verified by
    construction and also re-checked by the eval verifiers in unit tests.
    """
    total = count if count > 0 else 300
    rng = random.Random(int(seed))
    builders = (
        ("bbh_nav", _bbh_make_nav),
        ("bbh_bool", _bbh_make_bool),
        ("bbh_track3", _bbh_make_track),
    )
    per_kind_idx = {"bbh_nav": 0, "bbh_bool": 0, "bbh_track3": 0}
    for i in range(total):
        task, builder = builders[i % len(builders)]
        idx = per_kind_idx[task]
        per_kind_idx[task] += 1
        yield builder(rng, idx)


def format_bbh_cot_row(
    row: dict[str, Any],
    tokenizer,
    source_tag: str = "bbh_cot",
    max_assistant_tokens: int = 256,
    max_total_tokens: int = 2048,
    contamination_filter: Optional[ContaminationFilter] = None,
    filter_slop: bool = True,
    english_only: bool = True,
    **_: Any,
) -> Optional[tuple[dict[str, Any], int, int]]:
    """Format one short BBH CoT drill (exact eval task prompt + verified answer)."""
    task = str(row.get("task") or "").strip()
    if task not in ("bbh_bool", "bbh_nav", "bbh_track3"):
        return None
    question = _clean_text(row.get("question"))
    steps = _clean_text(row.get("steps"))
    answer = _clean_text(row.get("answer"))
    if not question or not steps or not answer:
        return None
    if _has_forbidden_tokens(question) or _has_forbidden_tokens(steps):
        return None
    if _MATH_COT_RE.search(question) or _MATH_COT_RE.search(steps):
        return None
    if contamination_filter is not None and contamination_filter.is_contaminated(question):
        return None
    if has_degenerate_repetition(steps) or has_degenerate_repetition(answer):
        return None
    assistant_text = f"{steps}\n{answer}"
    try:
        from eval_reasoning import extract_answer

        pred = extract_answer(task, assistant_text)
        if pred is None or str(pred).strip().lower() != answer.strip().lower():
            return None
    except Exception:
        # Keep generator-verified rows if eval_reasoning is unavailable.
        pass
    user_prompt = format_task_prompt_once(task, question)
    msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    out = _finalize_chatml_record(
        msgs,
        source_tag,
        tokenizer,
        max_assistant_tokens,
        max_total_tokens,
        contamination_filter,
        filter_slop=filter_slop,
        english_only=english_only,
        has_think=False,
    )
    if out is not None:
        out[0]["eval_task"] = task
        out[0]["drill_kind"] = str(row.get("kind") or task)
    return out


iter_bbh_cot = iter_bbh_cot_drills
format_bbh_cot = format_bbh_cot_row


# ---------------------------------------------------------------------------
# Outcome verification (--verify-outcomes)
# ---------------------------------------------------------------------------
# Reuses the EXACT eval verifiers (eval_reasoning.extract_answer / is_correct) on
# Stage 3b sources that carry ground-truth answers, dropping rows whose formatted
# assistant answer cannot be extracted or contradicts the source's gold answer.
# Sources without ground truth (opencode: never executed; nemotron: answer only
# inside messages) are skipped and counted, never dropped.


def _gt_metamath(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """MetaMathQA: gold = first numeric value after the answer marker.

    Shared with format_metamath_row (P1-28) so extraction is identical on both
    sides. Still self-extracted from the source row: counted as extractable_only
    by verify_formatted_outcome, never as an independent passed verdict.
    """
    _steps, ans = _extract_metamath_answer(_clean_text(row.get("response")))
    return ("gsm8k", ans) if ans is not None else None


def _gt_orca_math(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """orca-math-word-problems: gold = numeric result extracted identically to
    format_orca_math_row (explicit unambiguous scalar markers only)."""
    ans, _steps = _extract_orca_answer_and_steps(_clean_text(row.get("answer")))
    return ("gsm8k", ans) if ans is not None else None


def _gt_openmath(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """OpenMathReasoning: gold = `expected_answer` verbatim (never `_last_number`,
    which corrupts fractions like "1/2" -> "2").

    When the solution carries its own \boxed answer, the gold is still the
    dataset's `expected_answer` so a contradicting box is caught. When
    `expected_answer` is missing there is NO ground truth: return None
    (verify_no_gold) instead of comparing the model's own answer against
    itself. Mirrors format_openmath_row's fallback chain exactly.
    """
    expected = _clean_text(row.get("expected_answer"))
    solution = _clean_text(row.get("generated_solution"))
    if not expected:
        # No ground truth at all: never compare the model's own answer (boxed or
        # solution-tail number) against itself; drop as verify_no_gold.
        return None
    boxed = _extract_boxed_answer(solution)
    if boxed:
        return ("math500", expected.strip())
    exact = _exact_answer_string(expected)
    if exact is not None and not _PLAIN_NUMBER_RE.match(exact):
        return ("math500", exact)
    ans = _last_number(exact if exact is not None else expected) or _last_number(solution[-500:])
    if ans is None:
        return None
    return ("gsm8k", ans)


def _gt_openr1(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """OpenR1-Math: gold = the `answer` field verbatim; a boxed solution that
    contradicts it is dropped. Mirrors format_openr1_row's append chain exactly
    (fractions/expressions stay verbatim instead of `_last_number` corruption).
    """
    answer = _clean_text(row.get("answer"))
    solution = _clean_text(row.get("solution"))
    if not answer:
        return None
    if "\\boxed{" in solution:
        return ("math500", answer.strip())
    exact = _exact_answer_string(answer)
    if exact is not None and not _PLAIN_NUMBER_RE.match(exact):
        return ("math500", exact)
    ans = _last_number(exact if exact is not None else answer) or _last_number(solution[-300:])
    if ans is None:
        return None
    return ("gsm8k", ans)


def _gt_gsm8k(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """gsm8k train: gold = the `#### N` tail of the source answer field."""
    a = _clean_text(row.get("answer"))
    m = _GSM8K_TAIL_RE.search(a)
    if not m:
        return None
    return ("gsm8k", m.group(1).replace(",", ""))


def _gt_svamp(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """SVAMP train: gold = the dataset's independent `Answer` field."""
    raw_ans = row.get("Answer")
    if raw_ans is None:
        return None
    ans = _last_number(str(raw_ans))
    return ("gsm8k", ans) if ans is not None else None


def _gt_arithmetic(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """Tier-1 drills: gold = the Python-computed exact answer.

    Not circular: the gold is computed with exact Python integer arithmetic at
    generation time and format_arithmetic_row independently re-verifies it by
    evaluating the problem expression, so the formatted `#### N` tail is checked
    against Python, not against the row's own text.
    """
    raw_gold = row.get("answer")
    if raw_gold is None:
        return None
    try:
        return ("gsm8k", str(int(raw_gold)))
    except (TypeError, ValueError):
        return None


_STAGE3B_GROUND_TRUTH: dict[str, Callable[[dict[str, Any]], Optional[tuple[str, str]]]] = {
    "arithmetic_tier1": _gt_arithmetic,
    "svamp": _gt_svamp,
    "metamath": _gt_metamath,
    "orca_math": _gt_orca_math,
    "gsm8k": _gt_gsm8k,
    "openmath_cot": _gt_openmath,
    "openr1_math": _gt_openr1,
}

# P1-5: sources whose "gold" is self-extracted from the SAME row text that the
# formatter turns into the training answer (MetaMath's response tail, OrcaMath's
# answer field). No independent external gold exists in the row, so a matching
# verification only proves the formatted answer is extractable and self-consistent
# (circular), NOT that it is correct. These are counted as `extractable_only`,
# never as `passed`.
_CIRCULAR_GT_SOURCES = frozenset({"metamath", "orca_math"})


def _load_eval_verifiers() -> tuple[Callable, Callable]:
    """Import the exact eval verifiers lazily (only when --verify-outcomes is on)."""
    from eval_reasoning import extract_answer, is_correct

    return extract_answer, is_correct


def verify_formatted_outcome(
    source_tag: str,
    raw_row: dict[str, Any],
    rec: dict[str, Any],
    reject_reasons: Counter,
    verify_stats: dict[str, int],
    *,
    extract_answer_fn: Optional[Callable] = None,
    is_correct_fn: Optional[Callable] = None,
) -> bool:
    """Verify one formatted Stage 3b record against its source ground truth.

    Returns True when the row may be kept. Drop reasons are counted under
    `verify_*` keys in `reject_reasons`; passes/skips are counted in
    `verify_stats`. Sources without a ground-truth extractor are always kept
    (counted as skipped_no_gt_source).

    P1-5: metamath/orca_math golds are self-extracted from the same row text
    (no independent external gold), so a match there is counted as
    `extractable_only` (extractable + self-consistent), never as `passed`.
    """
    gt_fn = _STAGE3B_GROUND_TRUTH.get(source_tag)
    if gt_fn is None:
        verify_stats["skipped_no_gt_source"] = verify_stats.get("skipped_no_gt_source", 0) + 1
        return True
    gt = gt_fn(raw_row)
    if gt is None:
        reject_reasons["verify_no_gold"] += 1
        verify_stats["dropped_no_gold"] = verify_stats.get("dropped_no_gold", 0) + 1
        return False
    task, gold = gt
    if extract_answer_fn is None or is_correct_fn is None:
        extract_answer_fn, is_correct_fn = _load_eval_verifiers()
    msgs = rec.get("messages")
    assistant_text = ""
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "assistant":
                assistant_text = _clean_text(m.get("content"))
    try:
        pred = extract_answer_fn(task, assistant_text)
    except Exception:
        pred = None
    if pred is None:
        reject_reasons["verify_no_pred"] += 1
        verify_stats["dropped_no_pred"] = verify_stats.get("dropped_no_pred", 0) + 1
        return False
    try:
        correct = bool(is_correct_fn(task, pred, gold))
    except Exception:
        correct = False
    if not correct:
        reject_reasons["verify_wrong"] += 1
        verify_stats["dropped_wrong"] = verify_stats.get("dropped_wrong", 0) + 1
        return False
    if source_tag in _CIRCULAR_GT_SOURCES:
        # Circular self-extracted gold (P1-5): keep the row but count it as
        # extractable_only, never as a verified pass.
        verify_stats["extractable_only"] = verify_stats.get("extractable_only", 0) + 1
        return True
    verify_stats["passed"] = verify_stats.get("passed", 0) + 1
    return True


# ---------------------------------------------------------------------------
# Stage source registries
# ---------------------------------------------------------------------------

# Each entry: (source_tag, iterator_factory, row_formatter, default_max_per_source)
# Formatters take (row, tokenizer, source_tag=..., max_assistant_tokens=...,
# max_total_tokens=..., contamination_filter=...).

def _default_instruction_3a_factory() -> Iterator[dict[str, Any]]:
    return iter_instruction_drills(seed=_HF_STREAM_SEED)


def _default_instruction_3b_factory() -> Iterator[dict[str, Any]]:
    return iter_instruction_drills(seed=_HF_STREAM_SEED ^ 0x3B)


def _default_arithmetic_factory() -> Iterator[dict[str, Any]]:
    return iter_arithmetic_drills(seed=_HF_STREAM_SEED)


def _default_casual_greeting_factory() -> Iterator[dict[str, Any]]:
    return iter_casual_greeting_drills(seed=_HF_STREAM_SEED ^ 0xCA5)


def _default_bbh_cot_factory() -> Iterator[dict[str, Any]]:
    return iter_bbh_cot_drills(seed=_HF_STREAM_SEED ^ 0xBB)


_STAGE3A_SOURCES: list[tuple[str, Callable[[], Iterator[dict]], Callable, int]] = [
    ("instruction_drills", _default_instruction_3a_factory, format_instruction_row, 10_000),
    ("casual_greetings", _default_casual_greeting_factory, format_casual_greeting_row, 500),
    ("tulu3", _iter_tulu3, format_messages_row, 30_000),
    ("smoltalk", _iter_smoltalk, format_messages_row, 20_000),
    ("smoltalk2_openhermes", _iter_smoltalk2_split("OpenHermes_2.5_no_think"), format_messages_row, 15_000),
    ("smoltalk2_tulu3_personas", _iter_smoltalk2_split("tulu_3_sft_personas_instruction_following_no_think"), format_messages_row, 10_000),
    ("smoltalk2_everyday", _iter_smoltalk2_split("smoltalk_smollm3_everyday_conversations_no_think"), format_messages_row, 10_000),
    ("smoltalk2_summarize", _iter_smoltalk2_split("smoltalk_smollm3_smol_summarize_no_think"), format_messages_row, 5_000),
]

_STAGE3B_SOURCES: list[tuple[str, Callable[[], Iterator[dict]], Callable, int]] = [
    # Tier 1: Python-generated exact arithmetic drills (eval_task="gsm8k").
    ("arithmetic_tier1", _default_arithmetic_factory, format_arithmetic_row, 8_000),
    # Small instruction-following replay (eval_task="chat") to keep stop/list
    # behavior anchored during Stage 3b as well.
    ("instruction_drills", _default_instruction_3b_factory, format_instruction_row, 1_500),
    # Tier 2: short 1-step word problems (eval_task="gsm8k", <=256 assistant tokens).
    ("svamp", _iter_svamp, format_svamp_row, 700),
    ("metamath", _iter_metamath, format_metamath_row, 40_000),
    ("orca_math", _iter_orca_math, format_orca_math_row, 30_000),
    # Tier 3: gsm8k-train multi-step math (eval_task="gsm8k", <=384 assistant tokens).
    ("gsm8k", _iter_gsm8k, format_gsm8k_row, 7_473),
    # Verified short BBH bool/nav/track3 CoT examples (prevents 1-token priors).
    ("bbh_cot", _default_bbh_cot_factory, format_bbh_cot_row, 1_200),
]

# Opt-in only via --include-3b-source (backward compatibility): sources with a ~99%
# drop rate under the assistant-token cap (openmath_cot, nemotron_math, opencode) and
# openr1_math, whose \boxed{} math500 answer contract is incompatible with the
# unified `#### N` contract every default Stage 3b row now shares.
_STAGE3B_LEGACY_SOURCES: list[tuple[str, Callable[[], Iterator[dict]], Callable, int]] = [
    ("openmath_cot", _iter_openmath_cot, format_openmath_row, 15_000),
    ("openr1_math", _iter_openr1_math, format_openr1_row, 10_000),
    ("nemotron_math", _iter_nemotron_math, format_messages_row, 10_000),
    ("opencode", _iter_opencode, format_opencode_row, 8_000),
]

# (eval_task, tier) stamped onto every Stage 3b row by build_stage_dataset.
_STAGE3B_ROW_META: dict[str, tuple[str, int]] = {
    "arithmetic_tier1": ("gsm8k", 1),
    "instruction_drills": ("chat", 2),
    "bbh_cot": ("bbh_nav", 2),
    "svamp": ("gsm8k", 2),
    "metamath": ("gsm8k", 2),
    "orca_math": ("gsm8k", 2),
    "gsm8k": ("gsm8k", 3),
    "openmath_cot": ("math500", 3),
    "openr1_math": ("math500", 3),
    "nemotron_math": ("gsm8k", 2),
    "opencode": ("chat", 3),
}

# Per-source assistant-token caps implementing the staged curriculum: tier 1/2 rows
# are capped at 256 assistant tokens, tier 3 at 384. The effective cap is
# min(--max-assistant-tokens, tier cap), so a stricter global cap always wins.
_STAGE3B_ASSISTANT_CAPS: dict[str, int] = {
    "arithmetic_tier1": 256,
    "instruction_drills": 128,
    "bbh_cot": 256,
    "svamp": 256,
    "metamath": 256,
    "orca_math": 256,
    "gsm8k": 384,
}

# Kept-row quotas per source / tier implement the difficulty ladder so tier-2
# metamath/orca cannot swamp real tier-3 gsm8k and svamp/gsm8k keep a real share.
_STAGE3A_KEPT_QUOTAS: dict[str, int] = {
    "instruction_drills": 8_000,
    "casual_greetings": 200,
}
_STAGE3B_KEPT_QUOTAS: dict[str, int] = {
    "arithmetic_tier1": 6_000,
    "instruction_drills": 1_500,
    "bbh_cot": 600,
    "svamp": 700,
    "metamath": 4_500,
    "orca_math": 3_500,
    "gsm8k": 7_473,
}
_STAGE3B_TIER_QUOTAS: dict[int, int] = {
    1: 6_000,
    2: 10_200,
    3: 7_473,
}


# ---------------------------------------------------------------------------
# Build driver
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    """Atomic tmp+replace text write (P2-26)."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _normalized_prompt_key(rec: dict[str, Any]) -> Optional[str]:
    """Normalized user-prompt key for dedup across sources (P1-5)."""
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return None
    user_parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if str(m.get("role", "")).strip().lower() == "user":
            content = strip_task_prompt_wrapper(_clean_text(m.get("content")))
            norm = normalize_for_contamination(content)
            if norm:
                user_parts.append(norm)
    if not user_parts:
        return None
    return hashlib.sha256("\n".join(user_parts).encode("utf-8")).hexdigest()


def _normalized_prompt_keys(rec: dict[str, Any]) -> list[str]:
    """All normalized prompt keys for a record: each user turn plus the full conversation.

    Capping each individual user turn prevents a single low-entropy opener (e.g.
    "hi" repeated across many multi-turn conversations) from flooding a stage,
    while the full-conversation key still caps verbatim duplicate dialogues.
    """
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return []
    keys: list[str] = []
    user_parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if str(m.get("role", "")).strip().lower() == "user":
            content = strip_task_prompt_wrapper(_clean_text(m.get("content")))
            norm = normalize_for_contamination(content)
            if norm:
                user_parts.append(norm)
                keys.append("u:" + hashlib.sha256(norm.encode("utf-8")).hexdigest())
    if user_parts:
        keys.append(
            "f:" + hashlib.sha256("\n".join(user_parts).encode("utf-8")).hexdigest()
        )
    return keys


def _last_user_content(rec: dict[str, Any]) -> str:
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return ""
    last = ""
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "user":
            last = _normalize_newlines(m.get("content"))
    return last


def attach_stage3b_grpo_prompt(rec: dict[str, Any]) -> dict[str, Any]:
    """Attach `formatted_prompt` so stage3b->GRPO preserves a single suffix.

    train_grpo.py uses `formatted_prompt` verbatim when present instead of
    calling format_task_prompt again, preventing double-wrapped instructions.
    """
    user_prompt = _last_user_content(rec)
    eval_task = str(rec.get("eval_task") or "").strip()
    if user_prompt and eval_task and eval_task != "chat":
        rec["formatted_prompt"] = format_task_prompt_once(eval_task, user_prompt)
    else:
        rec["formatted_prompt"] = user_prompt
    return rec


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
    verify_outcomes: bool = False,
    verbose: bool = True,
    math_format: str = "plain",
    include_sources: Iterable[str] = (),
) -> dict[str, Any]:
    """Stream all sources for one stage, filter, shuffle-buffer, and write JSONL + manifest.

    math_format threads the unified `#### N` answer contract ("plain"/"think") to
    every math formatter. include_sources opts legacy Stage 3b sources back in by
    tag (see _STAGE3B_LEGACY_SOURCES). Every Stage 3b row is stamped with explicit
    `eval_task` and `tier` from _STAGE3B_ROW_META, and per-source assistant-token
    caps from _STAGE3B_ASSISTANT_CAPS implement the staged curriculum.
    P1-5/P1-28: normalized user-prompt dedup, atomic tmp+replace output, and
    explicit source_errors accounting (callers must exit non-zero when non-empty).
    """
    if stage == "3a":
        sources = list(_STAGE3A_SOURCES)
        default_max_assistant = 384
    elif stage == "3b":
        sources = list(_STAGE3B_SOURCES)
        wanted = {str(t).strip() for t in include_sources if str(t).strip()}
        if wanted:
            legacy_by_tag = {t[0]: t for t in _STAGE3B_LEGACY_SOURCES}
            for tag in sorted(wanted):
                if tag == "all":
                    sources.extend(_STAGE3B_LEGACY_SOURCES)
                    break
                if tag in legacy_by_tag:
                    sources.append(legacy_by_tag[tag])
                else:
                    raise ValueError(
                        f"unknown --include-3b-source tag {tag!r}; "
                        f"expected one of {sorted(legacy_by_tag) + ['all']}"
                    )
        default_max_assistant = 768
    else:
        raise ValueError(f"Unknown stage {stage!r}; expected '3a' or '3b'")
    if max_assistant_tokens is None:
        max_assistant_tokens = default_max_assistant

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"stage{stage}.jsonl"
    manifest_path = out_dir / f"stage{stage}_manifest.json"
    tmp_jsonl_path = jsonl_path.with_name(f"{jsonl_path.name}.{os.getpid()}.build-tmp")

    rng = random.Random(seed)
    buffer: list[tuple[dict[str, Any], int, int]] = []
    stats: dict[str, Any] = {
        "stage": f"stage{stage}",
        "seed": seed,
        "max_assistant_tokens": max_assistant_tokens,
        "max_total_tokens": max_total_tokens,
        "truncate_long_traces": truncate_long_traces,
        "verify_outcomes": verify_outcomes,
        "math_format": math_format,
        "sources": {},
        "totals": {},
        "source_errors": [],
        "source_error_count": 0,
        "dedup_dropped": 0,
        "max_identical_prompts_per_stage": _MAX_IDENTICAL_PROMPTS_PER_STAGE,
        "quota_dropped": 0,
        "tier_quotas": (
            {str(k): int(v) for k, v in _STAGE3B_TIER_QUOTAS.items()}
            if stage == "3b" else {}
        ),
    }
    verify_stats = {
        "passed": 0,
        "extractable_only": 0,
        "dropped_wrong": 0,
        "dropped_no_pred": 0,
        "dropped_no_gold": 0,
        "skipped_no_gt_source": 0,
    }
    extract_answer_fn = is_correct_fn = None
    if verify_outcomes:
        extract_answer_fn, is_correct_fn = _load_eval_verifiers()
    total_seen = 0
    total_kept = 0
    total_dedup_dropped = 0
    total_quota_dropped = 0
    tier_kept: Counter[int] = Counter()
    assistant_lens: list[int] = []
    total_lens: list[int] = []
    t0 = time.time()
    prompt_key_counts: Counter[str] = Counter()
    # Track every opened stream so we can exhaust/close them deterministically at the
    # end; abandoning a streaming dataset mid-iteration leaves a pyarrow prefetch thread
    # running and crashes the interpreter at exit ("PyGILState_Release ... must be current").
    open_streams: list[Any] = []

    def _flush_buffer() -> None:
        nonlocal total_kept
        rng.shuffle(buffer)
        with tmp_jsonl_path.open("a", encoding="utf-8") as f:
            for rec, a_tok, t_tok in buffer:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                assistant_lens.append(a_tok)
                total_lens.append(t_tok)
                total_kept += 1
        buffer.clear()

    # Truncate any previous output/stale tmp so re-runs are deterministic.
    for stale in (jsonl_path, tmp_jsonl_path):
        if stale.exists():
            stale.unlink()

    for tag, iter_factory, formatter, default_cap in sources:
        cap = max_per_source if max_per_source is not None else default_cap
        if limit and cap > limit:
            cap = limit
        kept_quotas = _STAGE3A_KEPT_QUOTAS if stage == "3a" else _STAGE3B_KEPT_QUOTAS
        kept_quota = kept_quotas.get(tag)
        if kept_quota is not None and max_per_source is not None:
            kept_quota = min(kept_quota, cap)
        meta = _STAGE3B_ROW_META.get(tag) if stage == "3b" else None
        source_tier = meta[1] if meta is not None else None
        tier_quota = (
            _STAGE3B_TIER_QUOTAS.get(source_tier)
            if stage == "3b" and source_tier is not None else None
        )
        # Staged curriculum: per-source assistant-token cap. The effective cap is
        # min(global --max-assistant-tokens, tier cap), so a stricter global cap
        # always wins and legacy sources keep the global cap.
        src_max_assistant = max_assistant_tokens
        if stage == "3b":
            tier_cap = _STAGE3B_ASSISTANT_CAPS.get(tag)
            if tier_cap is not None:
                src_max_assistant = min(max_assistant_tokens, tier_cap)
        src_seen = 0
        src_kept = 0
        src_total_tokens = 0
        reject_reasons: Counter[str] = Counter()
        stream: Any = None
        try:
            if tag == "arithmetic_tier1" and iter_factory is _default_arithmetic_factory:
                stream = iter_arithmetic_drills(seed=seed)
            elif tag == "instruction_drills" and iter_factory is _default_instruction_3a_factory:
                stream = iter_instruction_drills(seed=(seed ^ 0x3B) if stage == "3b" else seed)
            elif tag == "instruction_drills" and iter_factory is _default_instruction_3b_factory:
                stream = iter_instruction_drills(seed=(seed ^ 0x3B) if stage == "3b" else seed)
            elif tag == "casual_greetings" and iter_factory is _default_casual_greeting_factory:
                stream = iter_casual_greeting_drills(seed=seed ^ 0xCA5)
            elif tag == "bbh_cot" and iter_factory is _default_bbh_cot_factory:
                stream = iter_bbh_cot_drills(seed=seed ^ 0xBB)
            else:
                stream = iter_factory()
            open_streams.append(stream)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[stage{stage}][{tag}] FAIL to open stream: {msg}", flush=True)
            err = {"source": tag, "phase": "open", "error": msg, "seen": 0}
            stats["source_errors"].append(err)
            stats["source_error_count"] = len(stats["source_errors"])
            stats["sources"][tag] = {
                "seen": 0, "kept": 0, "pass_rate": 0.0,
                "reject_reasons": {}, "error": msg,
            }
            continue
        try:
            for row in stream:
                if src_seen >= cap:
                    break
                if kept_quota is not None and src_kept >= kept_quota:
                    break
                if tier_quota is not None and tier_kept[source_tier] >= tier_quota:
                    break
                src_seen += 1
                total_seen += 1
                try:
                    out = formatter(
                        row,
                        tokenizer,
                        source_tag=tag,
                        max_assistant_tokens=src_max_assistant,
                        max_total_tokens=max_total_tokens,
                        contamination_filter=contamination_filter,
                        filter_slop=filter_slop,
                        english_only=english_only,
                        truncate_long_traces=truncate_long_traces,
                        math_format=math_format,
                        drop_math_cot=(stage == "3a"),
                        drop_tool_leaks=True,
                        drop_step_boilerplate=(stage == "3a"),
                    )
                except Exception as exc:
                    reject_reasons[f"error:{type(exc).__name__}"] += 1
                    continue
                if out is None:
                    reject_reasons["filtered"] += 1
                    continue
                rec, a_tok, t_tok = out
                if _record_leaks_eval_chat_smoke(rec):
                    reject_reasons["eval_chat_smoke_leak"] += 1
                    continue
                pkeys = _normalized_prompt_keys(rec)
                if any(
                    prompt_key_counts[k] >= _MAX_IDENTICAL_PROMPTS_PER_STAGE
                    for k in pkeys
                ):
                    reject_reasons["duplicate_prompt"] += 1
                    total_dedup_dropped += 1
                    continue
                if stage == "3b":
                    # Stamp the explicit eval_task + tier contract on every 3b row.
                    if meta is not None:
                        if not rec.get("eval_task"):
                            rec["eval_task"] = meta[0]
                        rec["tier"] = meta[1]
                        attach_stage3b_grpo_prompt(rec)
                if verify_outcomes and not verify_formatted_outcome(
                    tag,
                    row,
                    rec,
                    reject_reasons,
                    verify_stats,
                    extract_answer_fn=extract_answer_fn,
                    is_correct_fn=is_correct_fn,
                ):
                    continue
                if kept_quota is not None and src_kept >= kept_quota:
                    total_quota_dropped += 1
                    continue
                if (
                    tier_quota is not None
                    and tier_kept[source_tier] >= tier_quota
                ):
                    total_quota_dropped += 1
                    continue
                for k in pkeys:
                    prompt_key_counts[k] += 1
                buffer.append((rec, a_tok, t_tok))
                src_kept += 1
                src_total_tokens += int(t_tok)
                if source_tier is not None:
                    tier_kept[source_tier] += 1
                if len(buffer) >= shuffle_buffer:
                    _flush_buffer()
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[stage{stage}][{tag}] stream error after {src_seen} rows: {msg}", flush=True)
            reject_reasons[f"stream_error:{type(exc).__name__}"] += 1
            err = {
                "source": tag, "phase": "stream", "error": msg,
                "seen": src_seen, "kept": src_kept,
            }
            stats["source_errors"].append(err)
            stats["source_error_count"] = len(stats["source_errors"])
        stats["sources"][tag] = {
            "seen": src_seen,
            "kept": src_kept,
            "pass_rate": round(src_kept / float(src_seen), 4) if src_seen else 0.0,
            "tokens": src_total_tokens,
            "kept_quota": kept_quota,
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
    if tmp_jsonl_path.exists():
        tmp_jsonl_path.replace(jsonl_path)
    else:
        jsonl_path.write_text("", encoding="utf-8")

    stats["totals"] = {
        "seen": total_seen,
        "kept": total_kept,
        "pass_rate": round(total_kept / float(total_seen), 4) if total_seen else 0.0,
        "dedup_dropped": total_dedup_dropped,
        "quota_dropped": total_quota_dropped,
        "tier_kept": {str(k): int(v) for k, v in sorted(tier_kept.items())},
        "assistant_token_percentiles": _token_percentiles(assistant_lens),
        "total_token_percentiles": _token_percentiles(total_lens),
        "total_tokens": sum(total_lens),
        "build_seconds": round(time.time() - t0, 1),
    }
    stats["eval_items_indexed"] = (
        contamination_filter.num_eval_items if contamination_filter is not None else 0
    )
    if verify_outcomes:
        stats["verify"] = verify_stats
    _atomic_write_text(manifest_path, json.dumps(stats, indent=2))
    if verbose:
        print(f"[stage{stage}] wrote {total_kept} records -> {jsonl_path}", flush=True)
        print(f"[stage{stage}] manifest -> {manifest_path}", flush=True)
    return stats

# ---------------------------------------------------------------------------
# Stage 3a replay mixing (general-instruct slice inside Stage 3b)
# ---------------------------------------------------------------------------

def iter_jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed dict rows from a JSONL file, skipping blank/malformed lines."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def count_jsonl_rows(path: Path) -> int:
    n = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def reservoir_sample_jsonl(path: Path, k: int, rng: random.Random) -> list[dict[str, Any]]:
    """Deterministic reservoir sample of k parsed rows from a JSONL file (O(k) memory)."""
    if k <= 0:
        return []
    reservoir: list[dict[str, Any]] = []
    for i, rec in enumerate(iter_jsonl_rows(path)):
        if len(reservoir) < k:
            reservoir.append(rec)
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = rec
    return reservoir


def _reservoir_sample_indexed_jsonl(
    path: Path, k: int, rng: random.Random
) -> tuple[list[int], list[dict[str, Any]]]:
    """Reservoir sample of k parsed rows, returning (row indices, rows)."""
    idxs: list[int] = []
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(iter_jsonl_rows(path)):
        if len(rows) < k:
            idxs.append(i)
            rows.append(rec)
        else:
            j = rng.randint(0, i)
            if j < k:
                idxs[j] = i
                rows[j] = rec
    return idxs, rows


def sample_valid_replay_rows(
    path: Path,
    k: int,
    rng: random.Random,
    validate_fn: Callable[[dict[str, Any]], bool],
    *,
    top_up: bool = True,
) -> dict[str, Any]:
    """Draw up to `k` VALID replay rows from a stage3a JSONL pool.

    Phase 1 draws a deterministic reservoir sample of `k` rows and validates each
    (hygiene revalidation). Phase 2 (when `top_up` and phase 1 kept fewer than `k`
    valid rows) streams the pool again and reservoir-samples the shortfall from
    rows NOT already drawn, validating each candidate — so hygiene filtering can
    no longer silently drop the replay share below its target: the kept count is
    min(k, number of valid rows in the pool). When the pool itself cannot meet
    the target, `target_met` is False and callers must log it loudly.

    Returns kept rows plus exact counters (initial draw vs top-up separated).
    """
    empty = {
        "kept": [],
        "sampled": 0,
        "rejected": 0,
        "topup_sampled": 0,
        "topup_kept": 0,
        "topup_rejected": 0,
        "target": k,
        "target_met": k <= 0,
    }
    if k <= 0:
        return empty
    drawn_idx, drawn_rows = _reservoir_sample_indexed_jsonl(path, k, rng)
    kept: list[dict[str, Any]] = []
    rejected = 0
    for rec in drawn_rows:
        if validate_fn(rec):
            kept.append(rec)
        else:
            rejected += 1
    topup_sampled = topup_kept = topup_rejected = 0
    if top_up and len(kept) < k:
        need = k - len(kept)
        drawn_set = set(drawn_idx)
        cand_rows: list[dict[str, Any]] = []
        valid_seen = 0
        for i, rec in enumerate(iter_jsonl_rows(path)):
            if i in drawn_set:
                continue
            topup_sampled += 1
            if not validate_fn(rec):
                topup_rejected += 1
                continue
            valid_seen += 1
            if len(cand_rows) < need:
                cand_rows.append(rec)
            else:
                j = rng.randint(0, valid_seen - 1)
                if j < need:
                    cand_rows[j] = rec
        kept.extend(cand_rows)
        topup_kept = len(cand_rows)
    return {
        "kept": kept,
        "sampled": len(drawn_rows),
        "rejected": rejected,
        "topup_sampled": topup_sampled,
        "topup_kept": topup_kept,
        "topup_rejected": topup_rejected,
        "target": k,
        "target_met": len(kept) >= k,
    }


def validate_replay_record(
    rec: dict[str, Any],
    contamination_filter: Optional[ContaminationFilter] = None,
    *,
    full_hygiene: bool = False,
    tokenizer=None,
    max_assistant_tokens: Optional[int] = None,
    max_total_tokens: Optional[int] = None,
) -> bool:
    """Structural + hygiene re-check for a finalized stage3a row reused as replay.

    Replay rows are verbatim copies of already-filtered stage3a output, so ChatML
    formatting cannot split-brain (same `messages` schema, same turn structure). This
    guard rejects malformed records and, when a filter is provided, re-verifies
    decontamination of every user turn so replay never reintroduces eval overlap.

    With `full_hygiene=True` the BUILD-TIME hygiene suite is re-applied as well
    (english ratio, AI-slop openers on assistant turns, degenerate repetition, and
    token-length caps when a tokenizer + limits are given), closing the gap where
    replay rows skipped slop/english/repetition/length re-checks.
    """
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    has_user = False
    has_assistant = False
    total_toks = 0
    last_non_system_role: Optional[str] = None
    for m in msgs:
        if not isinstance(m, dict):
            return False
        role = str(m.get("role", "")).strip().lower()
        content = _clean_text(m.get("content"))
        if role not in ("system", "user", "assistant") or not content:
            return False
        if role == "system":
            if last_non_system_role is not None:
                return False
        else:
            if last_non_system_role is None:
                if role != "user":
                    return False
            elif role == last_non_system_role:
                return False
            last_non_system_role = role
        if _has_forbidden_tokens(content):
            return False
        if full_hygiene:
            if not _is_mostly_english(content):
                return False
            if role == "system" and _VERBOSE_SYSTEM_RE.search(content):
                return False
            if role == "assistant":
                if (
                    is_slop_chat_text(content)
                    or has_degenerate_repetition(content)
                    or is_step_boilerplate(content)
                    or is_refusal_boilerplate(content)
                ):
                    return False
        if role == "user":
            has_user = True
            if contamination_filter is not None and contamination_filter.is_contaminated(content):
                return False
        elif role == "assistant":
            has_assistant = True
        if full_hygiene and tokenizer is not None:
            n_tok = count_tokens(tokenizer, content)
            if role == "assistant":
                if n_tok < 1 or (max_assistant_tokens is not None and n_tok > max_assistant_tokens):
                    return False
            total_toks += n_tok + 6  # ChatML header/im_end/newline overhead per turn
            if max_total_tokens is not None and total_toks > max_total_tokens:
                return False
    if not (has_user and has_assistant):
        return False
    return str(msgs[-1].get("role", "")).strip().lower() == "assistant"


def write_merged_shuffled_jsonl(
    primary_rows: Iterable[dict[str, Any]],
    primary_count: int,
    extra_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    rng: random.Random,
    shuffle_buffer: int = 2000,
) -> int:
    """Merge a primary row stream + extra rows into one cleanly shuffled JSONL.

    At each step the next row is drawn from the primary stream or the extra pool with
    probability proportional to the remaining counts, so extra rows interleave
    uniformly; every buffer flush shuffles before writing (the same scheme the stage
    builder uses). Memory stays bounded at shuffle_buffer + len(extra_rows). The output
    is deterministic for a given rng state and input order.
    """
    extra = list(extra_rows)
    rng.shuffle(extra)
    n_primary_left = int(primary_count)
    n_extra_left = len(extra)
    extra_idx = 0
    primary_iter = iter(primary_rows)
    buffer: list[dict[str, Any]] = []
    written = 0
    out_path = Path(out_path)
    if out_path.exists():
        out_path.unlink()

    def _flush() -> None:
        nonlocal written
        if not buffer:
            return
        rng.shuffle(buffer)
        with out_path.open("a", encoding="utf-8") as f:
            for rec in buffer:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        buffer.clear()

    while n_primary_left > 0 or n_extra_left > 0:
        if n_primary_left > 0 and n_extra_left > 0:
            take_primary = rng.random() < (n_primary_left / float(n_primary_left + n_extra_left))
        else:
            take_primary = n_primary_left > 0
        if take_primary:
            try:
                rec = next(primary_iter)
            except StopIteration:
                n_primary_left = 0
                continue
            n_primary_left -= 1
        else:
            rec = extra[extra_idx]
            extra_idx += 1
            n_extra_left -= 1
        buffer.append(rec)
        if len(buffer) >= max(1, int(shuffle_buffer)):
            _flush()
    _flush()
    return written


def mix_stage3a_replay_into_stage3b(
    stage3b_path: Path,
    stage3a_path: Path,
    frac: float,
    *,
    seed: int = 42,
    shuffle_buffer: int = 2000,
    contamination_filter: Optional[ContaminationFilter] = None,
    full_hygiene: bool = False,
    tokenizer=None,
    max_assistant_tokens: Optional[int] = None,
    max_total_tokens: Optional[int] = None,
    top_up: bool = True,
) -> Optional[dict[str, Any]]:
    """Mix a deterministic stage3a general-instruct replay slice into stage3b.jsonl.

    `frac` is the target replay fraction of the FINAL mixed file, so the number of
    replay rows drawn is round(n_3b * frac / (1 - frac)). Replay rows are verbatim
    stage3a records (identical ChatML formatting by construction) and are re-validated
    before mixing; with `top_up=True` (default) the draw is topped up from the
    remaining pool after hygiene filtering so the written replay ratio meets the
    requested target whenever the pool has enough valid rows. When the pool cannot
    meet the target, `replay_target_met` is False and a warning is printed (never
    silent). Returns manifest stats, or None when replay is disabled (frac <= 0)
    or an input file is missing/empty.
    """
    stage3b_path = Path(stage3b_path)
    stage3a_path = Path(stage3a_path)
    if frac <= 0.0:
        return None
    if frac >= 1.0:
        raise ValueError(f"stage3a replay frac must be < 1.0, got {frac}")
    if not stage3b_path.is_file() or not stage3a_path.is_file():
        return None
    n_b = count_jsonl_rows(stage3b_path)
    if n_b == 0:
        return None
    n_replay = int(round(n_b * frac / (1.0 - frac)))

    def validate_fn(rec: dict[str, Any]) -> bool:
        return validate_replay_record(
            rec,
            contamination_filter,
            full_hygiene=full_hygiene,
            tokenizer=tokenizer,
            max_assistant_tokens=max_assistant_tokens,
            max_total_tokens=max_total_tokens,
        )

    sample_rng = random.Random(seed ^ 0x5EED5EED)
    draw = sample_valid_replay_rows(stage3a_path, n_replay, sample_rng, validate_fn, top_up=top_up)
    kept: list[dict[str, Any]] = draw["kept"]
    rejected = int(draw["rejected"]) + int(draw["topup_rejected"])
    if not draw["target_met"]:
        print(
            f"[stage3b][replay][warn] replay target NOT met: kept {len(kept)}/{n_replay} "
            f"valid stage3a rows (pool exhausted after hygiene filtering); exact replay "
            f"fraction will fall below the requested {frac}",
            flush=True,
        )
    merge_rng = random.Random(seed ^ 0xA11CE)
    tmp_path = stage3b_path.with_name(stage3b_path.name + ".replay-tmp")
    written = write_merged_shuffled_jsonl(
        iter_jsonl_rows(stage3b_path), n_b, kept, tmp_path,
        rng=merge_rng, shuffle_buffer=shuffle_buffer,
    )
    tmp_path.replace(stage3b_path)
    exact_frac = round(len(kept) / float(written), 6) if written else 0.0
    return {
        "stage3a_replay_frac_requested": frac,
        "stage3a_source": str(stage3a_path),
        "stage3b_rows": n_b,
        "replay_rows_sampled": draw["sampled"],
        "replay_rows_kept": len(kept),
        "replay_rows_rejected": rejected,
        "replay_rows_topup_sampled": draw["topup_sampled"],
        "replay_rows_topup_kept": draw["topup_kept"],
        "replay_rows_topup_rejected": draw["topup_rejected"],
        "replay_target": n_replay,
        "replay_target_met": bool(draw["target_met"]),
        "full_hygiene": bool(full_hygiene),
        "final_rows": written,
        "exact_replay_fraction": exact_frac,
        "seed": seed,
    }


def update_stage3b_manifest_with_replay(
    manifest_path: Path, replay_stats: dict[str, Any]
) -> None:
    """Record exact replay counts/fraction in stage3b_manifest.json under 'replay'."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["replay"] = replay_stats
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))


def update_stage_manifest_section(
    manifest_path: Path, section: str, stats: dict[str, Any]
) -> None:
    """Record a stats dict under `section` in a stage manifest JSON (generic)."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[section] = stats
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Raw-text + MC replay rows (mixed into BOTH stage JSONLs)
# ---------------------------------------------------------------------------
# Row schemas match train_sft.encode_sft_record exactly:
#   raw text: {"raw_text": str, "source": "raw_text_replay"}            (no eval_task)
#   MC:       {"raw_prompt": str, "raw_completion": str,
#              "source": "mc_replay", "eval_task": "chat"}
# Replay rows always carry an explicit `source`; `eval_task` is "chat" or omitted,
# never "gsm8k" (a gsm8k label would route the row into math eval/RL tooling).

_RAW_TEXT_SOURCE_TAG = "raw_text_replay"
_MC_SOURCE_TAG = "mc_replay"


_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]+[\"')\]]*(?:\s+|$)|\n+")


def _fit_text_to_token_budget(
    tokenizer, text: str, max_tokens: int, min_tokens: int = 0
) -> Optional[str]:
    """Fit raw text within max_tokens by cutting at the LAST sentence boundary.

    Never returns a mid-sentence chop. When the text already fits it is returned
    unchanged. When it must be cut, the longest sentence-boundary prefix within
    max_tokens is chosen; if that prefix has fewer than min_tokens (or no
    sentence boundary fits), None is returned so the caller rejects instead of
    appending EOS after a chopped fragment.
    """
    n = count_tokens(tokenizer, text)
    if n <= max_tokens:
        return text
    bounds = [m.end() for m in _SENTENCE_BOUNDARY_RE.finditer(text) if m.end() > 0]
    if not bounds:
        return None
    lo, hi = 0, len(bounds) - 1
    best: Optional[str] = None
    while lo <= hi:
        mid = (lo + hi + 1) // 2
        cand = text[: bounds[mid]].rstrip()
        if not cand:
            lo = mid + 1
            continue
        if count_tokens(tokenizer, cand) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None
    if min_tokens and count_tokens(tokenizer, best) < min_tokens:
        return None
    return best


def _iter_raw_text_file_rows(paths: Iterable[str]) -> Iterator[str]:
    """Yield raw documents from local .jsonl (text/raw_text/content field) or .txt
    (blank-line-separated documents) files."""
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            continue
        if p.suffix == ".jsonl":
            for rec in iter_jsonl_rows(p):
                for key in ("raw_text", "text", "content"):
                    val = _clean_text(rec.get(key))
                    if val:
                        yield val
                        break
        else:
            doc_lines: list[str] = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        doc_lines.append(line.rstrip("\n"))
                    elif doc_lines:
                        yield "\n".join(doc_lines)
                        doc_lines = []
            if doc_lines:
                yield "\n".join(doc_lines)


def _eos_suffix_for(tokenizer, eos_token: str = "<|endoftext|>") -> str:
    """Return the EOS suffix appended directly, with no leading space."""
    return eos_token if eos_token else ""


def iter_raw_text_replay_rows(
    tokenizer,
    *,
    files: Iterable[str] = (),
    hf_dataset: str = "",
    hf_config: Optional[str] = None,
    hf_split: str = "train",
    hf_field: str = "text",
    min_tokens: int = 32,
    max_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
    seed: int = 42,
    reject_reasons: Optional[Counter] = None,
    append_eos: bool = True,
    eos_token: str = "<|endoftext|>",
) -> Iterator[dict[str, Any]]:
    """Yield validated raw-text replay rows ({"raw_text", "source"}).

    P1-8: by default the supervised `<|endoftext|>` EOS suffix is appended so
    raw-text replay teaches stop/termination calibration (train_sft encodes the
    raw_text string verbatim and supervises every token after index 0).
    """
    def _reject(reason: str) -> None:
        if reject_reasons is not None:
            reject_reasons[reason] += 1

    eos_suffix = _eos_suffix_for(tokenizer, eos_token) if append_eos else ""
    eos_toks = count_tokens(tokenizer, eos_suffix) if eos_suffix else 0
    seen_texts: set[str] = set()

    def _emit(text: str) -> Optional[dict[str, Any]]:
        text = _normalize_newlines(text)
        base, _had_eos = _split_trailing_eos(text, eos_token)
        if not base.strip():
            _reject("empty")
            return None
        if _has_forbidden_tokens(base):
            _reject("forbidden_tokens")
            return None
        if has_degenerate_repetition(base):
            _reject("degenerate_repetition")
            return None
        n = count_tokens(tokenizer, base)
        if n < min_tokens:
            _reject("too_short")
            return None
        fitted = _fit_text_to_token_budget(
            tokenizer,
            base,
            max(1, max_tokens - eos_toks),
            min_tokens=min_tokens,
        )
        if fitted is None:
            _reject("too_long")
            return None
        fitted = _normalize_newlines(fitted).strip()
        if not fitted:
            _reject("empty")
            return None
        norm = normalize_for_contamination(fitted)
        if norm and norm in seen_texts:
            _reject("duplicate_prompt")
            return None
        if contamination_filter is not None and contamination_filter.is_contaminated(fitted):
            _reject("contaminated")
            return None
        if norm:
            seen_texts.add(norm)
        final_text = fitted + eos_suffix if append_eos else fitted
        if eos_suffix and final_text.count(eos_token) != 1:
            _reject("forbidden_tokens")
            return None
        return {"raw_text": final_text, "source": _RAW_TEXT_SOURCE_TAG}

    if files:
        for text in _iter_raw_text_file_rows(files):
            rec = _emit(text)
            if rec is not None:
                yield rec
        return
    if hf_dataset:
        for row in _stream_hf(hf_dataset, hf_config, hf_split, seed=seed):
            rec = _emit(_normalize_newlines(row.get(hf_field)))
            if rec is not None:
                yield rec


def _mc_hellaswag(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """HellaSwag row -> exact eval_mc.py prompt/choice convention (P1-4).

    eval_mc builds `_clean_hellaswag(f"{activity}: {ctx_a} {ctx_b.capitalize()}")`
    and scores choices as `" " + _clean_hellaswag(ending)`.
    """
    activity = _normalize_newlines(row.get("activity_label"))
    ctx_a = _normalize_newlines(row.get("ctx_a"))
    ctx_b = _normalize_newlines(row.get("ctx_b")).capitalize()
    endings = row.get("endings") or []
    try:
        label = int(row.get("label"))
    except (TypeError, ValueError):
        return None
    if not (ctx_a.strip() or ctx_b.strip()) or not isinstance(endings, list) or not (0 <= label < len(endings)):
        return None
    raw_ctx = f"{activity}: {ctx_a} {ctx_b}" if activity.strip() else f"{ctx_a} {ctx_b}"
    prompt = _clean_hellaswag(raw_ctx.strip())
    completion = " " + _clean_hellaswag(_normalize_newlines(endings[label]))
    return (prompt, completion) if prompt and completion.strip() else None


def _mc_piqa(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """PIQA row -> eval_mc wrapper `Question: {goal}\nAnswer:` + leading space."""
    goal = _normalize_newlines(row.get("goal"))
    sol1 = _normalize_newlines(row.get("sol1"))
    sol2 = _normalize_newlines(row.get("sol2"))
    try:
        label = int(row.get("label"))
    except (TypeError, ValueError):
        return None
    if not goal.strip() or not sol1.strip() or not sol2.strip() or label not in (0, 1):
        return None
    prompt = f"Question: {goal}\nAnswer:"
    completion = " " + (sol1 if label == 0 else sol2)
    return (prompt, completion) if prompt.strip() and completion.strip() else None


def _mc_arc(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """ARC row -> eval_mc wrapper `Question: {question}\nAnswer:` + leading-space gold text."""
    q = _normalize_newlines(row.get("question"))
    choices = row.get("choices")
    if not isinstance(choices, dict):
        return None
    texts = choices.get("text") or []
    labels = choices.get("label") or []
    key = _normalize_newlines(row.get("answerKey"))
    if not q.strip() or not texts or not key.strip():
        return None
    idx: Optional[int] = None
    for i, lab in enumerate(labels):
        if _normalize_newlines(lab) == key:
            idx = i
            break
    if idx is None:
        try:
            idx = int(key) - 1
        except (TypeError, ValueError):
            return None
    if not (0 <= idx < len(texts)):
        return None
    prompt = f"Question: {q}\nAnswer:"
    completion = " " + _normalize_newlines(texts[idx])
    return (prompt, completion) if completion.strip() else None


def _mc_winogrande(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """WinoGrande row -> eval_mc sentinel scoring convention (prefix+option / suffix)."""
    sent = _normalize_newlines(row.get("sentence"))
    o1 = _normalize_newlines(row.get("option1"))
    o2 = _normalize_newlines(row.get("option2"))
    ans = _normalize_newlines(row.get("answer"))
    if not sent.strip() or not o1.strip() or not o2.strip() or ans not in ("1", "2"):
        return None
    idx = sent.find("_")
    if idx == -1:
        return None
    prefix, suffix = sent[:idx], sent[idx + 1:]
    gold_opt = o1 if ans == "1" else o2
    prompt = f"{prefix}{gold_opt}"
    completion = suffix
    return (prompt, completion) if prompt.strip() and completion.strip() else None


def _mc_sciq(row: dict[str, Any]) -> Optional[tuple[str, str]]:
    """SciQ row -> eval_mc wrapper + leading-space completion (P1-4)."""
    support = _normalize_newlines(row.get("support"))
    q = _normalize_newlines(row.get("question"))
    correct = _normalize_newlines(row.get("correct_answer"))
    if not support.strip() or not q.strip() or not correct.strip():
        return None
    prompt = f"{support.lstrip()}\nQuestion: {q}\nAnswer:"
    return (prompt, " " + correct)


# Built-in MC replay sources: TRAIN splits only (evals use validation/test; the
# contamination filter still re-checks every prompt). (tag, ds_id, config, split, builder)
_MC_REPLAY_HF_SOURCES: list[tuple[str, str, Optional[str], str, Callable[[dict[str, Any]], Optional[tuple[str, str]]]]] = [
    ("hellaswag", "Rowan/hellaswag", None, "train", _mc_hellaswag),
    ("piqa", "baber/piqa", None, "train", _mc_piqa),
    ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "train", _mc_arc),
    ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "train", _mc_arc),
    ("winogrande", "allenai/winogrande", "winogrande_xl", "train", _mc_winogrande),
    ("sciq", "allenai/sciq", None, "train", _mc_sciq),
]


def iter_mc_replay_rows(
    tokenizer,
    *,
    files: Iterable[str] = (),
    use_hf: bool = True,
    max_tokens: int = 512,
    contamination_filter: Optional[ContaminationFilter] = None,
    seed: int = 42,
    reject_reasons: Optional[Counter] = None,
    append_eos: bool = True,
    eos_token: str = "<|endoftext|>",
) -> Iterator[dict[str, Any]]:
    """Yield validated MC replay rows, round-robin balanced across sources (P1-4/P1-8).

    Local JSONL files provide raw_prompt/raw_completion (or prompt/completion) rows;
    otherwise the built-in HF train-split sources are streamed in a per-source
    round-robin so one huge source (hellaswag) cannot dominate the replay trough.
    """
    def _reject(reason: str) -> None:
        if reject_reasons is not None:
            reject_reasons[reason] += 1

    eos_suffix = _eos_suffix_for(tokenizer, eos_token) if append_eos else ""
    eos_toks = count_tokens(tokenizer, eos_suffix) if eos_suffix else 0

    def _emit(prompt: str, completion: str) -> Optional[dict[str, Any]]:
        # P1-3: normalize newlines ONLY. eval_mc completions deliberately carry
        # leading/trailing whitespace (e.g. " freeze it", " was too big.");
        # stripping here breaks prompt+completion parity and decontamination text.
        prompt = _normalize_newlines(prompt)
        completion = _normalize_newlines(completion)
        if not prompt.strip() or not completion.strip():
            _reject("empty")
            return None
        comp_base, had_eos = _split_trailing_eos(completion, eos_token)
        if _has_forbidden_tokens(prompt) or _has_forbidden_tokens(comp_base):
            _reject("forbidden_tokens")
            return None
        if append_eos:
            # Keep leakage-preserving leading space, but never leave whitespace
            # immediately before the supervised EOS token.
            final_completion = (
                comp_base.rstrip() + eos_suffix if eos_suffix else comp_base
            )
        else:
            final_completion = completion if had_eos else comp_base
        if eos_suffix and final_completion.count(eos_token) > 1:
            _reject("forbidden_tokens")
            return None
        if (
            count_tokens(tokenizer, prompt)
            + count_tokens(tokenizer, final_completion)
            > max_tokens
        ):
            _reject("too_long")
            return None
        if contamination_filter is not None and (
            contamination_filter.is_contaminated(prompt)
            or contamination_filter.is_contaminated(comp_base)
            or contamination_filter.is_contaminated(f"{prompt}{comp_base}")
        ):
            _reject("contaminated")
            return None
        return {
            "raw_prompt": prompt,
            "raw_completion": final_completion,
            "source": _MC_SOURCE_TAG,
            "eval_task": "chat",
        }

    def _iter_file(path_str: str) -> Iterator[dict[str, Any]]:
        p = Path(path_str)
        if not p.is_file():
            return
        for rec in iter_jsonl_rows(p):
            raw_prompt = rec.get("raw_prompt")
            if raw_prompt is None:
                raw_prompt = rec.get("prompt")
            raw_completion = rec.get("raw_completion")
            if raw_completion is None:
                raw_completion = rec.get("completion")
            prompt = _normalize_newlines(raw_prompt)
            completion = _normalize_newlines(raw_completion)
            if not prompt.strip() or not completion.strip():
                _reject("missing_fields")
                continue
            out = _emit(prompt, completion)
            if out is not None:
                yield out

    def _iter_hf_source(
        tag: str,
        ds_id: str,
        config: Optional[str],
        split: str,
        builder: Callable[[dict[str, Any]], Optional[tuple[str, str]]],
    ) -> Iterator[dict[str, Any]]:
        stream = _stream_hf(ds_id, config, split, seed=seed)
        try:
            for row in stream:
                try:
                    built = builder(row)
                except Exception as exc:
                    _reject(f"{tag}:builder_error:{type(exc).__name__}")
                    continue
                if built is None:
                    _reject(f"{tag}:unparseable")
                    continue
                out = _emit(built[0], built[1])
                if out is not None:
                    yield out
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    active: list[tuple[str, Iterator[dict[str, Any]]]] = []
    if files:
        for idx, path in enumerate(files):
            p = Path(path)
            if not p.is_file():
                continue
            active.append((p.name or f"file{idx}", _iter_file(str(p))))
    elif use_hf:
        for tag, ds_id, config, split, builder in _MC_REPLAY_HF_SOURCES:
            active.append((tag, _iter_hf_source(tag, ds_id, config, split, builder)))
    pos = 0
    while active:
        if pos >= len(active):
            pos = 0
        tag, it = active[pos]
        try:
            out = next(it)
        except StopIteration:
            active.pop(pos)
            continue
        except Exception as exc:
            _reject(f"{tag}:stream_error:{type(exc).__name__}")
            print(f"[mc-replay][warn] {tag} stream failed: {type(exc).__name__}: {exc}", flush=True)
            active.pop(pos)
            continue
        yield out
        pos += 1

def _reservoir_sample_valid_rows(
    rows: Iterable[dict[str, Any]],
    k: int,
    rng: random.Random,
    *,
    max_seen: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Reservoir-sample up to k rows from an iterator (O(k) memory).

    max_seen > 0 bounds how many candidates are pulled from the iterator (the
    iterators are already shuffled upstream, so an early bound is unbiased).
    max_seen <= 0 defaults to a bounded cap of max(5 * k, 64) so an unbounded
    streaming source (e.g. FineWeb-Edu sample-10BT) can never be streamed
    indefinitely. Returns (kept_rows, candidates_seen).
    """
    if k <= 0:
        return [], 0
    if max_seen <= 0:
        max_seen = max(5 * k, 64)
    reservoir: list[dict[str, Any]] = []
    seen = 0
    it = iter(rows)
    while seen < max_seen:
        try:
            rec = next(it)
        except StopIteration:
            break
        seen += 1
        if len(reservoir) < k:
            reservoir.append(rec)
        else:
            j = rng.randint(0, seen - 1)
            if j < k:
                reservoir[j] = rec
    return reservoir, seen


def mix_raw_mc_replay_into_stage_file(
    stage_path: Path,
    *,
    raw_rows: Iterable[dict[str, Any]],
    mc_rows: Iterable[dict[str, Any]],
    raw_frac: float,
    mc_frac: float,
    seed: int = 42,
    shuffle_buffer: int = 2000,
) -> Optional[dict[str, Any]]:
    """Mix raw-text and MC replay rows into an existing stage JSONL.

    Each frac is the target fraction of the FINAL file: with n0 current rows,
    final = n0 / (1 - raw_frac - mc_frac), n_raw = round(final * raw_frac),
    n_mc = round(final * mc_frac). Both pools are merged in ONE shuffled pass via
    write_merged_shuffled_jsonl. Returns manifest stats (exact fractions, counts,
    target_met flags), or None when both fracs are 0 or the file is missing/empty.
    """
    stage_path = Path(stage_path)
    if raw_frac <= 0.0 and mc_frac <= 0.0:
        return None
    if not stage_path.is_file():
        return None
    n0 = count_jsonl_rows(stage_path)
    if n0 == 0:
        return None
    if raw_frac < 0.0 or mc_frac < 0.0 or (raw_frac + mc_frac) >= 0.9:
        raise ValueError(
            f"invalid replay fracs raw={raw_frac} mc={mc_frac}; each must be >= 0 and "
            "their sum must be < 0.9"
        )
    final_target = n0 / (1.0 - raw_frac - mc_frac)
    n_raw = int(round(final_target * raw_frac)) if raw_frac > 0 else 0
    n_mc = int(round(final_target * mc_frac)) if mc_frac > 0 else 0

    sample_rng = random.Random(seed ^ 0x5EED1234)
    kept_raw, seen_raw = _reservoir_sample_valid_rows(
        raw_rows, n_raw, sample_rng, max_seen=0
    ) if n_raw > 0 else ([], 0)
    kept_mc, seen_mc = _reservoir_sample_valid_rows(
        mc_rows, n_mc, sample_rng, max_seen=0
    ) if n_mc > 0 else ([], 0)
    extra = kept_raw + kept_mc
    if not extra:
        print(
            f"[replay][warn] {stage_path.name}: no valid raw/MC replay rows available "
            f"(requested raw={n_raw} mc={n_mc}); file left unchanged",
            flush=True,
        )
        return {
            "raw_frac_requested": raw_frac,
            "mc_frac_requested": mc_frac,
            "stage_rows_before": n0,
            "raw_rows_kept": 0,
            "mc_rows_kept": 0,
            "raw_candidates_seen": seen_raw,
            "mc_candidates_seen": seen_mc,
            "raw_target": n_raw,
            "mc_target": n_mc,
            "raw_target_met": n_raw == 0,
            "mc_target_met": n_mc == 0,
            "final_rows": n0,
            "exact_raw_fraction": 0.0,
            "exact_mc_fraction": 0.0,
            "seed": seed,
        }
    merge_rng = random.Random(seed ^ 0xA11CE5)
    tmp_path = stage_path.with_name(stage_path.name + ".rawmc-tmp")
    written = write_merged_shuffled_jsonl(
        iter_jsonl_rows(stage_path), n0, extra, tmp_path,
        rng=merge_rng, shuffle_buffer=shuffle_buffer,
    )
    tmp_path.replace(stage_path)
    exact_raw = round(len(kept_raw) / float(written), 6) if written else 0.0
    exact_mc = round(len(kept_mc) / float(written), 6) if written else 0.0
    if len(kept_raw) < n_raw or len(kept_mc) < n_mc:
        print(
            f"[replay][warn] {stage_path.name}: replay target NOT fully met "
            f"(raw {len(kept_raw)}/{n_raw}, mc {len(kept_mc)}/{n_mc}); pool exhausted",
            flush=True,
        )
    return {
        "raw_frac_requested": raw_frac,
        "mc_frac_requested": mc_frac,
        "stage_rows_before": n0,
        "raw_rows_kept": len(kept_raw),
        "mc_rows_kept": len(kept_mc),
        "raw_candidates_seen": seen_raw,
        "mc_candidates_seen": seen_mc,
        "raw_target": n_raw,
        "mc_target": n_mc,
        "raw_target_met": len(kept_raw) >= n_raw,
        "mc_target_met": len(kept_mc) >= n_mc,
        "final_rows": written,
        "exact_raw_fraction": exact_raw,
        "exact_mc_fraction": exact_mc,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Final manifest reconciliation (final per-source rows + token counts)
# ---------------------------------------------------------------------------

def _resolve_special_id(tokenizer, token_str: str, default_id: int) -> int:
    fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(fn):
        try:
            tid = fn(token_str)
        except Exception:
            tid = -1
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
            return int(tid)
    return int(default_id)


def _chatml_token_accounting(
    rec: dict[str, Any], tokenizer
) -> tuple[int, int]:
    """Exact train_sft.format_chatml_with_mask(assistant_only=True) accounting."""
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return 0, 0
    im_start_id = _resolve_special_id(tokenizer, "<|im_start|>", 248045)
    im_end_id = _resolve_special_id(tokenizer, "<|im_end|>", 248046)
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    supervise_last = bool(rec.get("supervise_last_assistant_only", False))
    last_assistant_idx = -1
    if supervise_last:
        for i, m in enumerate(msgs):
            if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "assistant":
                last_assistant_idx = i
    total = 0
    supervised = 0
    for msg_idx, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower().replace("\n", " ")
        content = "" if m.get("content") is None else str(m.get("content"))
        is_assistant = role == "assistant"
        supervise_turn = is_assistant
        if supervise_last and is_assistant and msg_idx != last_assistant_idx:
            supervise_turn = False
        content_ids = tokenizer.encode(content, add_special_tokens=False)
        if im_start_id in content_ids or im_end_id in content_ids:
            content_ids = [
                t for t in content_ids if t != im_start_id and t != im_end_id
            ]
        if is_assistant and not content_ids:
            continue
        header_ids = [im_start_id] + tokenizer.encode(
            f"{role}\n", add_special_tokens=False
        )
        total += len(header_ids) + len(content_ids) + 1 + len(newline_ids)
        if supervise_turn:
            supervised += len(content_ids) + 1
    return total, supervised


def record_token_accounting(
    rec: dict[str, Any], tokenizer
) -> tuple[int, int]:
    """Return (total_tokens, supervised_tokens) matching train_sft.encode_sft_record.

    raw_text: all tokens after index 0 are supervised.
    raw MC: prompt tokens unsupervised, completion tokens supervised.
    ChatML: assistant content + closing <|im_end|> supervised; headers/newlines/user
    tokens unsupervised (exact format_chatml_with_mask assistant_only=True mask).
    """
    exact = callable(getattr(tokenizer, "encode", None))
    if exact:
        if "raw_text" in rec or (
            "text" in rec and "messages" not in rec and "conversations" not in rec
        ):
            raw_val = rec["raw_text"] if "raw_text" in rec else rec.get("text")
            ids = tokenizer.encode(
                "" if raw_val is None else str(raw_val), add_special_tokens=False
            )
            if len(ids) < 2:
                return 0, 0
            return len(ids), len(ids) - 1
        if "raw_prompt" in rec and "raw_completion" in rec:
            prompt_ids = tokenizer.encode(
                "" if rec.get("raw_prompt") is None else str(rec.get("raw_prompt")),
                add_special_tokens=False,
            )
            comp_ids = tokenizer.encode(
                "" if rec.get("raw_completion") is None else str(rec.get("raw_completion")),
                add_special_tokens=False,
            )
            if not comp_ids:
                return 0, 0
            total = len(prompt_ids) + len(comp_ids)
            supervised = len(comp_ids) - (1 if not prompt_ids else 0)
            return total, max(0, supervised)
        if isinstance(rec.get("messages"), list):
            return _chatml_token_accounting(rec, tokenizer)
        ids = tokenizer.encode(json.dumps(rec, ensure_ascii=False), add_special_tokens=False)
        return len(ids), 0
    # Fallback estimate when no tokenizer is available (word counts).
    def wc(text: Any) -> int:
        return len(str(text or "").split())

    if "raw_text" in rec:
        n = wc(rec.get("raw_text"))
        return (n, n - 1) if n >= 2 else (0, 0)
    if "raw_prompt" in rec and "raw_completion" in rec:
        np = wc(rec.get("raw_prompt"))
        nc = wc(rec.get("raw_completion"))
        if nc == 0:
            return 0, 0
        return np + nc, max(0, nc - (1 if np == 0 else 0))
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        total = supervised = 0
        for m in msgs:
            if isinstance(m, dict):
                n = wc(m.get("content"))
                total += n + 6
                if str(m.get("role", "")).strip().lower() == "assistant":
                    supervised += n + 1
        return total, supervised
    return wc(json.dumps(rec, ensure_ascii=False)), 0


def _record_token_count(rec: dict[str, Any], tokenizer) -> int:
    """Backward-compatible wrapper returning total tokens for one row."""
    return record_token_accounting(rec, tokenizer)[0]


def summarize_stage_file(stage_path: Path, tokenizer) -> dict[str, Any]:
    """Compute final per-source row counts, total tokens, and supervised tokens."""
    stage_path = Path(stage_path)
    exact = callable(getattr(tokenizer, "encode", None))
    by_source: dict[str, dict[str, Any]] = {}
    total_rows = 0
    total_tokens = 0
    total_supervised = 0
    if stage_path.is_file():
        for rec in iter_jsonl_rows(stage_path):
            src = str(rec.get("source") or "unknown")
            toks, sup = record_token_accounting(rec, tokenizer)
            toks = int(toks)
            sup = int(sup)
            entry = by_source.setdefault(
                src,
                {
                    "rows": 0,
                    "tokens": 0,
                    "supervised_tokens": 0,
                    "exact_tokens": bool(exact),
                },
            )
            entry["rows"] += 1
            entry["tokens"] += toks
            entry["supervised_tokens"] += sup
            total_rows += 1
            total_tokens += toks
            total_supervised += sup
    for entry in by_source.values():
        entry["supervised_token_fraction"] = (
            round(entry["supervised_tokens"] / float(entry["tokens"]), 6)
            if entry["tokens"] else 0.0
        )
        entry["supervised_token_share"] = (
            round(entry["supervised_tokens"] / float(total_supervised), 6)
            if total_supervised else 0.0
        )
    return {
        "rows": total_rows,
        "tokens": total_tokens,
        "supervised_tokens": total_supervised,
        "supervised_token_fraction": (
            round(total_supervised / float(total_tokens), 6) if total_tokens else 0.0
        ),
        "supervised_token_share_by_source": {
            src: info["supervised_token_share"]
            for src, info in sorted(by_source.items())
        },
        "token_count_method": "tokenizer_encode" if exact else "word_count_estimate",
        "sources": dict(sorted(by_source.items())),
    }


def parse_supervised_token_targets(
    spec: str,
) -> list[dict[str, Any]]:
    """Parse `SOURCE>=FRAC,SOURCE<=FRAC` supervised-token fraction targets."""
    out: list[dict[str, Any]] = []
    raw = str(spec or "").strip()
    if not raw:
        return out
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        m = re.match(r"^([A-Za-z0-9_]+)\s*(>=|<=|=)\s*([0-9]*\.?[0-9]+)$", part)
        if not m:
            raise ValueError(
                f"invalid supervised token target {part!r}; expected SOURCE>=FRAC, "
                "SOURCE<=FRAC, or SOURCE=FRAC (fraction of total supervised tokens)"
            )
        source, op, raw_val = m.group(1), m.group(2), m.group(3)
        val = float(raw_val)
        if not (0.0 <= val <= 1.0):
            raise ValueError(
                f"supervised token target {part!r} fraction must be within [0, 1]"
            )
        out.append({"source": source, "op": ">=" if op == "=" else op, "target": val})
    return out


def evaluate_supervised_token_targets(
    summary: dict[str, Any], targets: list[dict[str, Any]]
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    shares = summary.get("supervised_token_share_by_source", {})
    for tgt in targets:
        actual = float(shares.get(tgt["source"], 0.0))
        if tgt["op"] == ">=":
            met = actual >= float(tgt["target"])
        else:
            met = actual <= float(tgt["target"])
        results.append(
            {
                "source": tgt["source"],
                "op": tgt["op"],
                "target": float(tgt["target"]),
                "actual": actual,
                "met": bool(met),
            }
        )
    return {
        "fraction_basis": "share_of_total_supervised_tokens",
        "results": results,
        "all_met": all(r["met"] for r in results),
    }


def finalize_stage_manifest(
    out_dir: Path,
    stage: str,
    tokenizer,
    *,
    token_targets: Optional[list[dict[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    """Reconcile exact replay fractions against the FINAL file and record source stats.

    P1-5: after all replay mixing, the requested stage3a/raw/MC fractions are
    fractions of the FINAL rows. Recompute exact fractions from the final file
    and record per-source row + token counts atomically in the manifest.
    """
    out_dir = Path(out_dir)
    manifest_path = out_dir / f"stage{stage}_manifest.json"
    stage_path = out_dir / f"stage{stage}.jsonl"
    if not manifest_path.is_file():
        return None
    summary = summarize_stage_file(stage_path, tokenizer)
    total = max(0, int(summary["rows"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "replay" in manifest and isinstance(manifest["replay"], dict):
        r = manifest["replay"]
        if "replay_rows_kept" in r:
            kept = int(r.get("replay_rows_kept", 0))
            r["final_rows"] = total
            r["exact_replay_fraction"] = round(kept / float(total), 6) if total else 0.0
    if "raw_mc_replay" in manifest and isinstance(manifest["raw_mc_replay"], dict):
        rm = manifest["raw_mc_replay"]
        raw_kept = int(rm.get("raw_rows_kept", 0))
        mc_kept = int(rm.get("mc_rows_kept", 0))
        rm["final_rows"] = total
        rm["exact_raw_fraction"] = round(raw_kept / float(total), 6) if total else 0.0
        rm["exact_mc_fraction"] = round(mc_kept / float(total), 6) if total else 0.0
    manifest["final"] = summary
    manifest["final_rows"] = total
    manifest["final_tokens"] = int(summary["tokens"])
    manifest["final_supervised_tokens"] = int(summary["supervised_tokens"])
    manifest["final_supervised_token_fraction"] = summary["supervised_token_fraction"]
    manifest["final_source_rows"] = {
        src: int(info["rows"]) for src, info in summary["sources"].items()
    }
    manifest["final_source_tokens"] = {
        src: int(info["tokens"]) for src, info in summary["sources"].items()
    }
    manifest["final_source_supervised_tokens"] = {
        src: int(info["supervised_tokens"]) for src, info in summary["sources"].items()
    }
    if token_targets is not None:
        manifest["supervised_token_targets"] = evaluate_supervised_token_targets(
            summary, token_targets
        )
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _replay_frac_type(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}")
    if not (0.0 <= val <= 0.5):
        raise argparse.ArgumentTypeError(
            f"--stage3a-replay-frac must be within [0.0, 0.5] (0.0 disables); got {val}"
        )
    return val


def _bounded_frac_type(lo: float, hi: float, name: str) -> Callable[[str], float]:
    """Argparse type factory for a bounded replay fraction in [lo, hi]."""
    def _type(raw: str) -> float:
        try:
            val = float(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}")
        if not (lo <= val <= hi):
            raise argparse.ArgumentTypeError(
                f"{name} must be within [{lo}, {hi}] (0.0 disables); got {val}"
            )
        return val
    return _type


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
                   help="Cap on assistant-turn tokens (default 384 for 3a, 768 for 3b). "
                        "Filters bloated long-CoT rambles for 50M/100M models.")
    p.add_argument("--max-total-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=2000)
    p.add_argument("--no-slop-filter", action="store_true")
    p.add_argument("--no-english-only", action="store_true")
    p.add_argument("--verify-outcomes", action="store_true",
                   help="Verify Stage 3b rows against their source ground-truth answers "
                        "using the exact eval_reasoning.extract_answer/is_correct verifiers; "
                        "rows with wrong or unextractable answers are dropped with clear "
                        "per-source counters (sources without ground truth are skipped). "
                        "metamath/orca_math golds are self-extracted from the same row, so "
                        "their matches count as verify_extractable_only, not verify_passed.")
    p.add_argument("--truncate-long-traces", action="store_true",
                   help="Instead of rejecting over-long reasoning traces, keep a bounded "
                        "prefix (sentence boundary) plus the final answer. Off by default: "
                        "for 50M/100M models, concise atomic traces are preferred.")
    # Decontamination
    p.add_argument("--no-decontam", action="store_true",
                   help="Skip building the eval contamination index (not recommended).")
    p.add_argument("--allow-partial-decontam", action="store_true",
                   help="Allow default (non-explicitly-requested) eval tasks to warn-and-"
                        "continue when they fail to index or index 0 rows. Default: fail "
                        "closed — every requested task must index > 0 rows or the build "
                        "aborts (explicitly requested --eval-tasks entries always abort).")
    p.add_argument("--eval-tasks", type=str, default=",".join(DEFAULT_EVAL_TASKS))
    p.add_argument("--eval-cache-dir", type=str, default="",
                   help="Optional dir of eval_reasoning.py cache JSONs to also index.")
    p.add_argument("--eval-limit-per-task", type=int, default=0,
                   help="Cap eval prompts indexed per task (0 = all).")
    p.add_argument("--decontam-ngram", type=int, default=13)
    p.add_argument("--decontam-threshold", type=float, default=0.75)
    # Stage 3a replay slice inside Stage 3b
    p.add_argument("--stage3a-replay-frac", type=_replay_frac_type, default=0.15,
                   help="Fraction of the FINAL stage3b.jsonl drawn from stage3a.jsonl "
                        "general-instruct replay (default 0.15; range [0.0, 0.5]; 0.0 disables). "
                        "Requires stage3a.jsonl in --out-dir or --replay-from. Replay rows are "
                        "verbatim stage3a records, re-validated and deterministically shuffled "
                        "with the stage3b reasoning rows.")
    p.add_argument("--replay-from", type=str, default="",
                   help="Dir containing the stage3a.jsonl to replay from (default: --out-dir).")
    p.add_argument("--replay-full-hygiene", action=argparse.BooleanOptionalAction, default=True,
                   help="Re-apply the full build-time hygiene suite (english, slop, "
                        "repetition, token-length caps) to replay rows, not just the "
                        "structural/decontamination checks (default: True). Replay draws "
                        "are always topped up from the stage3a pool after hygiene "
                        "filtering so the written replay ratio meets --stage3a-replay-frac "
                        "whenever the pool has enough valid rows.")
    # Unified Stage 3b math contract + staged curriculum
    p.add_argument("--math-format", type=str, default="plain", choices=["plain", "think"],
                   help="Unified Stage 3b math answer contract for every ####-contract source "
                        "(arithmetic_tier1, svamp, metamath, orca_math, gsm8k): 'plain' = clean "
                        "steps + `#### N` tail with NO <think> tags (default for 50M); 'think' = "
                        "wrap ALL math rows identically in <think>...</think> + `#### N`.")
    p.add_argument("--include-3b-source", type=str, default="",
                   help="Comma-separated legacy Stage 3b source tags to opt back in "
                        "(openmath_cot, openr1_math, nemotron_math, opencode, or 'all'). "
                        "Dead ~99%%-drop sources and the \\boxed{}-contract source are opt-in only.")
    # HF streaming shuffle (required: unshuffled streams yield head-of-file slices)
    p.add_argument("--hf-shuffle-buffer", type=int, default=50_000,
                   help="Shuffle buffer size for every HF streaming source (default 50000; "
                        "<=1 disables). Deterministic seed comes from --seed. Without the "
                        "shuffle, tulu-3/smoltalk heads are single-source slices (flan_v2 "
                        "templates, tool-call JSON leaks).")
    # Raw-text + MC replay into BOTH stage JSONLs
    p.add_argument("--raw-text-replay-frac", type=_bounded_frac_type(0.0, 0.5, "--raw-text-replay-frac"),
                   default=0.25,
                   help="Fraction of the FINAL stage JSONL mixed from raw pretraining-text "
                        "replay rows (default 0.25; range [0.0, 0.5]; 0.0 disables). Rows use "
                        "the train_sft raw_text schema with explicit source and no eval_task.")
    p.add_argument("--mc-replay-frac", type=_bounded_frac_type(0.0, 0.2, "--mc-replay-frac"),
                   default=0.05,
                   help="Fraction of the FINAL stage JSONL mixed from multiple-choice "
                        "raw_prompt/raw_completion replay rows (default 0.05; range [0.0, 0.2]; "
                        "0.0 disables). Rows carry source=mc_replay and eval_task=chat.")
    p.add_argument("--raw-text-files", type=str, default="",
                   help="Comma-separated local .jsonl/.txt files for raw-text replay "
                        "(overrides the HF source when set).")
    p.add_argument("--raw-text-hf-dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--raw-text-hf-config", type=str, default="sample-10BT")
    p.add_argument("--raw-text-hf-split", type=str, default="train")
    p.add_argument("--raw-text-hf-field", type=str, default="text")
    p.add_argument("--no-raw-text-hf", action="store_true",
                   help="Disable the HF raw-text replay source (use --raw-text-files only).")
    p.add_argument("--raw-text-min-tokens", type=int, default=32)
    p.add_argument("--raw-text-max-tokens", type=int, default=512)
    p.add_argument("--mc-replay-files", type=str, default="",
                   help="Comma-separated local JSONL files with raw_prompt/raw_completion "
                        "rows for MC replay (overrides the built-in HF sources when set).")
    p.add_argument("--no-mc-replay-hf", action="store_true",
                   help="Disable the built-in HF train-split MC replay sources.")
    p.add_argument("--mc-replay-max-tokens", type=int, default=512)
    p.add_argument("--replay-append-eos", action=argparse.BooleanOptionalAction, default=True,
                   help="Append/supervise the `<|endoftext|>` EOS suffix on raw-text and "
                        "MC replay rows consistently with train_sft.py (default: True; "
                        "P1-8 stop/termination calibration).")
    p.add_argument(
        "--supervised-token-targets",
        "--supervised-token-target",
        "--token-fraction-targets",
        "--token-fraction-target",
        dest="supervised_token_targets",
        type=str,
        default="",
        help="Optional comma-separated targets on each source's share of total "
             "supervised tokens, e.g. 'mc_replay>=0.01,raw_text_replay<=0.25,"
             "gsm8k>=0.10'. SOURCE=FRAC is treated as a minimum (>=). Any unmet "
             "target makes the build exit non-zero after writing the manifest.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    try:
        token_targets = parse_supervised_token_targets(
            getattr(args, "supervised_token_targets", "")
        )
    except ValueError as exc:
        raise SystemExit(f"prepare_stage3_sft: {exc}")
    # Thread the CLI seed + shuffle buffer into every HF streaming source so no
    # source is read as an unshuffled head-of-file slice.
    global _HF_STREAM_SEED, _HF_STREAM_SHUFFLE_BUFFER
    _HF_STREAM_SEED = int(args.seed)
    _HF_STREAM_SHUFFLE_BUFFER = int(args.hf_shuffle_buffer)
    from tokenizer_utils import load_qwen_tokenizer

    tokenizer = load_qwen_tokenizer()
    out_dir = Path(args.out_dir)

    contamination_filter: Optional[ContaminationFilter] = None
    if not args.no_decontam:
        tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
        if not tasks and not str(getattr(args, "eval_cache_dir", "") or "").strip():
            raise SystemExit(
                "prepare_stage3_sft: --eval-tasks is empty and no --eval-cache-dir was "
                "given; refusing to silently disable decontamination (pass --no-decontam "
                "to explicitly opt out)."
            )
        # P1-6: an explicitly requested --eval-tasks entry must index or abort.
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        eval_tasks_explicit = any(
            a == "--eval-tasks" or a.startswith("--eval-tasks=") for a in raw_argv
        )
        try:
            contamination_filter = build_contamination_filter(
                eval_tasks=tasks,
                eval_cache_dir=args.eval_cache_dir,
                limit_per_task=args.eval_limit_per_task,
                ngram_size=args.decontam_ngram,
                overlap_threshold=args.decontam_threshold,
                strict_tasks=tasks if eval_tasks_explicit else (),
                allow_partial=bool(getattr(args, "allow_partial_decontam", False)),
            )
        except ValueError as exc:
            raise SystemExit(f"prepare_stage3_sft: {exc}")
        if contamination_filter.num_eval_items == 0:
            # P1-6: fail closed — never build SFT data with an empty decontamination
            # index unless --no-decontam was passed explicitly.
            raise SystemExit(
                "prepare_stage3_sft: decontamination index is EMPTY (num_eval_items == 0); "
                "failing closed rather than building SFT data with no eval decontamination. "
                "Fix the eval source indexing (see [decontam] warnings above) or pass "
                "--no-decontam explicitly to opt out."
            )

    stages = ["3a", "3b"] if args.stage == "both" else [args.stage]
    stage_stats: dict[str, dict[str, Any]] = {}
    for stage in stages:
        stage_stats[stage] = build_stage_dataset(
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
            verify_outcomes=args.verify_outcomes,
            math_format=args.math_format,
            include_sources=[t for t in args.include_3b_source.split(",") if t.strip()],
        )
    # P1-28: any source stream open/mid-stream error is fatal (exit 1), never
    # masked behind a successful unconditional os._exit(0).
    error_stages = {
        st: stats.get("source_errors", [])
        for st, stats in stage_stats.items()
        if stats.get("source_error_count") or stats.get("source_errors")
    }
    if error_stages:
        for st, errs in error_stages.items():
            for err in errs:
                print(
                    f"[stage{st}] SOURCE ERROR ({err.get('phase')}) "
                    f"{err.get('source')}: {err.get('error')}",
                    flush=True,
                )
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(1)

    p_frac = float(args.stage3a_replay_frac) if "3b" in stages else 0.0
    raw_frac = float(args.raw_text_replay_frac)
    mc_frac = float(args.mc_replay_frac)
    if p_frac >= 1.0:
        raise SystemExit(f"prepare_stage3_sft: --stage3a-replay-frac must be < 1.0; got {p_frac}")
    if raw_frac + mc_frac >= 0.9 or p_frac + raw_frac + mc_frac >= 0.9:
        raise SystemExit(
            "prepare_stage3_sft: replay fractions (stage3a + raw + mc) must sum to < 0.9 "
            f"(got {p_frac} + {raw_frac} + {mc_frac})"
        )
    replay_dir = Path(args.replay_from) if args.replay_from else out_dir
    stage3a_replay_path = replay_dir / "stage3a.jsonl"
    stage3b_replay_path = out_dir / "stage3b.jsonl"
    will_replay = bool(
        "3b" in stages
        and p_frac > 0.0
        and stage3a_replay_path.is_file()
        and stage3b_replay_path.is_file()
    )
    if "3b" in stages and p_frac > 0.0 and not will_replay:
        print(
            f"[stage3b][replay][warn] stage3a.jsonl not found in {replay_dir}; "
            "requested replay fraction will NOT be met",
            flush=True,
        )

    raw_files = [p.strip() for p in args.raw_text_files.split(",") if p.strip()]
    mc_files = [p.strip() for p in args.mc_replay_files.split(",") if p.strip()]
    use_raw_hf = (not raw_files) and (not args.no_raw_text_hf) and bool(args.raw_text_hf_dataset)
    use_mc_hf = (not mc_files) and (not args.no_mc_replay_hf)
    append_eos = bool(getattr(args, "replay_append_eos", True))

    replay_failures: list[str] = []

    def _mix_raw_mc_for_stage(stage: str, r_frac: float, m_frac: float) -> Optional[dict[str, Any]]:
        if r_frac <= 0.0 and m_frac <= 0.0:
            return None
        stage_path = out_dir / f"stage{stage}.jsonl"
        if not stage_path.is_file():
            replay_failures.append(
                f"stage{stage}: raw/mc replay requested but {stage_path.name} is missing"
            )
            return None
        reject_reasons: Counter = Counter()
        raw_iter = (
            iter_raw_text_replay_rows(
                tokenizer,
                files=raw_files,
                hf_dataset=args.raw_text_hf_dataset if use_raw_hf else "",
                hf_config=args.raw_text_hf_config or None,
                hf_split=args.raw_text_hf_split,
                hf_field=args.raw_text_hf_field,
                min_tokens=args.raw_text_min_tokens,
                max_tokens=args.raw_text_max_tokens,
                contamination_filter=contamination_filter,
                seed=args.seed,
                reject_reasons=reject_reasons,
                append_eos=append_eos,
            )
            if r_frac > 0.0
            else iter(())
        )
        mc_iter = (
            iter_mc_replay_rows(
                tokenizer,
                files=mc_files,
                use_hf=use_mc_hf,
                max_tokens=args.mc_replay_max_tokens,
                contamination_filter=contamination_filter,
                seed=args.seed,
                reject_reasons=reject_reasons,
                append_eos=append_eos,
            )
            if m_frac > 0.0
            else iter(())
        )
        try:
            stats = mix_raw_mc_replay_into_stage_file(
                stage_path,
                raw_rows=raw_iter,
                mc_rows=mc_iter,
                raw_frac=r_frac,
                mc_frac=m_frac,
                seed=args.seed,
                shuffle_buffer=args.shuffle_buffer,
            )
        except Exception as exc:
            print(
                f"[stage{stage}][raw-mc-replay] SOURCE ERROR: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            raise SystemExit(1) from exc
        if stats is not None:
            stats["reject_reasons"] = dict(reject_reasons)
            stats["effective_raw_frac_vs_intermediate"] = r_frac
            stats["effective_mc_frac_vs_intermediate"] = m_frac
            stats["append_eos"] = append_eos
            stats["eos_token"] = "<|endoftext|>" if append_eos else ""
            stats["eos_token_id"] = 248044 if append_eos else None
            update_stage_manifest_section(
                out_dir / f"stage{stage}_manifest.json", "raw_mc_replay", stats
            )
            print(
                f"[stage{stage}][raw-mc-replay] mixed raw={stats['raw_rows_kept']} "
                f"mc={stats['mc_rows_kept']} rows into {stage_path.name} "
                f"(exact final fractions recorded in manifest; targets "
                f"{'met' if stats['raw_target_met'] and stats['mc_target_met'] else 'NOT fully met'})",
                flush=True,
            )
            if not stats.get("raw_target_met", True):
                replay_failures.append(
                    f"stage{stage}: raw_text_replay target unmet "
                    f"({stats.get('raw_rows_kept', 0)}/{stats.get('raw_target', 0)})"
                )
            if not stats.get("mc_target_met", True):
                replay_failures.append(
                    f"stage{stage}: mc_replay target unmet "
                    f"({stats.get('mc_rows_kept', 0)}/{stats.get('mc_target', 0)})"
                )
        return stats

    # P1-5: make every requested fraction a fraction of the FINAL file.
    # If stage3a replay p applies to stage3b, first mix raw/mc relative to the
    # intermediate pre-replay file with adjusted fracs r/(1-p), m/(1-p). After
    # stage3a replay p is applied, final raw/mc/replay fractions are exactly
    # r, m, p of the final rows. Stage 3a replay reads the pure stage3a chat
    # rows BEFORE raw/mc are mixed into stage3a.
    if will_replay:
        denom = 1.0 - p_frac
        adj_r = raw_frac / denom
        adj_m = mc_frac / denom
        if adj_r + adj_m >= 0.9:
            raise SystemExit(
                "prepare_stage3_sft: adjusted raw/mc fractions exceed bounds after "
                f"stage3a replay reconciliation (p={p_frac}, raw={raw_frac}, mc={mc_frac})"
            )
        _mix_raw_mc_for_stage("3b", adj_r, adj_m)
        replay_max_assistant = (
            args.max_assistant_tokens if args.max_assistant_tokens is not None else 384
        )
        replay_stats = mix_stage3a_replay_into_stage3b(
            stage3b_replay_path,
            stage3a_replay_path,
            p_frac,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
            contamination_filter=contamination_filter,
            full_hygiene=args.replay_full_hygiene,
            tokenizer=tokenizer,
            max_assistant_tokens=replay_max_assistant,
            max_total_tokens=args.max_total_tokens,
            top_up=True,
        )
        if replay_stats is not None:
            update_stage3b_manifest_with_replay(
                out_dir / "stage3b_manifest.json", replay_stats
            )
            print(
                f"[stage3b][replay] mixed {replay_stats['replay_rows_kept']} stage3a rows "
                f"into stage3b.jsonl (target fraction {p_frac}; exact final fraction "
                f"recorded in manifest; target "
                f"{'met' if replay_stats['replay_target_met'] else 'NOT MET - pool exhausted'})",
                flush=True,
            )
            if not replay_stats.get("replay_target_met", False):
                replay_failures.append(
                    f"stage3b: stage3a_replay target unmet "
                    f"({replay_stats.get('replay_rows_kept', 0)}/"
                    f"{replay_stats.get('replay_target', 0)})"
                )
        else:
            replay_failures.append(
                "stage3b: stage3a_replay requested but mixing produced no stats"
            )
        if "3a" in stages:
            _mix_raw_mc_for_stage("3a", raw_frac, mc_frac)
    else:
        for stage in stages:
            _mix_raw_mc_for_stage(stage, raw_frac, mc_frac)
        if "3b" in stages and p_frac > 0.0:
            missing_stats = {
                "stage3a_replay_frac_requested": p_frac,
                "stage3a_source": str(stage3a_replay_path),
                "replay_rows_kept": 0,
                "replay_target_met": False,
                "error": f"stage3a.jsonl not found in {replay_dir}",
            }
            update_stage3b_manifest_with_replay(
                out_dir / "stage3b_manifest.json", missing_stats
            )
            replay_failures.append(
                f"stage3b: stage3a_replay requested {p_frac} but "
                f"{stage3a_replay_path} is missing"
            )

    token_target_failures: list[str] = []
    for stage in stages:
        manifest = finalize_stage_manifest(
            out_dir, stage, tokenizer, token_targets=token_targets or None
        )
        if manifest is not None:
            for res in manifest.get("supervised_token_targets", {}).get("results", []):
                if not res.get("met", False):
                    token_target_failures.append(
                        f"stage{stage}: source {res['source']} supervised token share "
                        f"{res['actual']:.6f} missed {res['op']} {res['target']:.6f}"
                    )

    if replay_failures or token_target_failures:
        for msg in replay_failures:
            print(f"[replay][FAIL] {msg}", flush=True)
        for msg in token_target_failures:
            print(f"[supervised-token-target][FAIL] {msg}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        raise SystemExit(1)

    # datasets' streaming iteration prefetches shards on a ThreadPoolExecutor; if a
    # stream was abandoned mid-shard, an in-flight HTTP request can still be running
    # when the interpreter finalizes, which crashes CPython with
    # "Fatal Python error: PyGILState_Release: thread state ... must be current".
    # All outputs are already written and flushed at this point, so exit immediately
    # after a short grace period instead of running interpreter finalization.
    import time as _time

    sys.stdout.flush()
    sys.stderr.flush()
    _time.sleep(1.0)
    # In-process test harnesses must not be killed by os._exit; production CLI
    # runs still exit immediately to avoid pyarrow finalizer thread crashes.
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        os._exit(0)


if __name__ == "__main__":
    main()
