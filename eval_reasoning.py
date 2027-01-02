"""Fast reasoning benchmark evaluator for 50M looped/engram models and HF baselines.

Supports head-to-head comparison across:
  - SVAMP (ChilleD/SVAMP, test split, numeric exact match)
  - GSM8K (openai/gsm8k main, test split, numeric exact match)
  - BBH-lite (lukaemon/bbh):
      * bbh_bool   (boolean_expressions, True/False)
      * bbh_nav    (navigate, Yes/No)
      * bbh_track3 (tracking_shuffled_objects_three_objects, (A)/(B)/(C) or option text)
  - MATH-500 (HuggingFaceH4/MATH-500, test split, boxed symbolic/numeric match)
  - MMLU-Pro (TIGER-Lab/MMLU-Pro, test split, (A)-(J) choice match)

Features:
  - Local `--checkpoint` evaluation across multiple loop counts (e.g. `--num-loops 4,6,8`)
    with `<think>...</think>` generation capped by `--max-think-tokens`.
  - Batched HuggingFace `--hf-model` baseline evaluation (e.g. google/gemma-3-270m-it,
    Qwen/Qwen2.5-0.5B-Instruct).
  - Offline JSON bundle caching via `--cache-dir` (download once, reuse offline on Colab G4).
  - `--dry-run` mode to verify dataset loading and prompt formatting without running a model.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import random
import re
import time
import warnings
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, getcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import torch

import eval_probes
from chat import ThinkLoopBreaker, sample_next_token_batch
from config import QWEN_EOT_TOKEN_ID, QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID
from eval_mc import _maybe_precast_model_for_amp, load_model_from_checkpoint
from model import CUDAGraphDecodeRunner, LoopedKVCache, ModelOutput, apply_loopcd_logits, count_parameters
from tokenizer_utils import load_qwen_tokenizer


ALL_TASKS = ("svamp", "gsm8k", "bbh_bool", "bbh_nav", "bbh_track3")
EXTRA_TASKS = ("math500", "mmlu_pro")
SUPPORTED_TASKS = ALL_TASKS + EXTRA_TASKS
# MC/generative eval tasks whose prompts feed the shared decontamination cache.
# `eval_reasoning.py --dry-run --cache-dir DIR --tasks ...` populates <task>.json
# bundles readable by reasoning_tasks.ContaminationFilter.load_eval_cache_dir.
MC_CACHE_TASKS = (
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "sciq",
    "lambada",
)

BBH_SUBSETS = {
    "bbh_bool": "boolean_expressions",
    "bbh_nav": "navigate",
    "bbh_track3": "tracking_shuffled_objects_three_objects",
}

SPECIAL_END_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<end_of_turn>",
    "<eos>",
    "</s>",
    "<|end|>",
    "<|eot_id|>",
    "<pad>",
)


@dataclass
class ReasoningItem:
    task: str
    item_id: str
    prompt: str
    target: str
    options: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Answer extraction & normalization
# ---------------------------------------------------------------------------


def strip_thinking(text: str, *, salvage_unclosed: bool = False) -> str:
    """Strip <think>...</think> reasoning blocks and trailing special tokens.

    With `salvage_unclosed=False` (default, strict legacy behavior) an unclosed
    `<think>` yields "" (the model never produced a final answer). With
    `salvage_unclosed=True` the text AFTER the last unclosed `<think>` is kept
    instead, so answer extraction can still find a `#### <num>` / boxed / last-line
    answer inside an unclosed reasoning block (callers log `closed_think_rate`
    separately so salvaged extractions stay visible as format failures).

    Stray trailing `</think>` tags after a closed block (or with no matching
    `<think>`) are discarded instead of wiping a valid answer to "".
    """
    if not text:
        return ""

    open_matches = list(re.finditer(r"<think>", text, flags=re.IGNORECASE))
    close_matches = list(re.finditer(r"</think>", text, flags=re.IGNORECASE))
    if not open_matches and not close_matches:
        cleaned = text
    else:
        depth = 0
        stack: list[int] = []
        last_root_close_end: Optional[int] = None
        for m in re.finditer(r"<think>|</think>", text, flags=re.IGNORECASE):
            if m.group(0).lower() == "<think>":
                stack.append(m.start())
                depth += 1
            else:
                if depth > 0:
                    depth -= 1
                    if stack:
                        stack.pop()
                    if depth == 0:
                        last_root_close_end = m.end()
                # stray close at depth 0: ignored, removed from tail below
        if depth > 0:
            # A subsequent <think> block opened after the last </think> and never closed
            # (or an outer block never closed). Strict mode discards the whole answer.
            if not salvage_unclosed:
                return ""
            last_open = open_matches[-1]
            cleaned = text[last_open.end() :]
        elif last_root_close_end is not None:
            cleaned = text[last_root_close_end:]
        else:
            # Only stray close tag(s) and no think block at all.
            cleaned = text
        # Drop any unmatched/stray think tag left in the kept tail.
        cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)

    for tok in SPECIAL_END_TOKENS:
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def think_block_counts(text: str) -> tuple[int, int]:
    """Return (n_think_opens, n_unclosed) for a raw model response.

    `n_unclosed` is 1 whenever any `<think>` open remains unmatched after a
    stack-based scan. This catches nested unclosed blocks such as
    `<think>outer<think>inner</think>` (the old last-open/last-close check missed
    the unclosed outer block).
    """
    text = text or ""
    opens = list(re.finditer(r"<think>", text, flags=re.IGNORECASE))
    if not opens:
        return 0, 0
    depth = 0
    for m in re.finditer(r"<think>|</think>", text, flags=re.IGNORECASE):
        if m.group(0).lower() == "<think>":
            depth += 1
        elif depth > 0:
            depth -= 1
    return len(opens), (1 if depth > 0 else 0)


_BOXED_SCAN_RE = re.compile(r"\\boxed\{|[{}]")


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last balanced \\boxed{...} expression (handles nesting).

    Single-pass O(N) brace-stack scan (no backward re-scan per unclosed marker, so
    20k unclosed `\\boxed{` markers stay linear instead of quadratic). If the
    rightmost marker is unclosed, returns the rightmost *balanced* marker instead.
    """
    if not text or "\\boxed{" not in text or "}" not in text:
        return None
    stack: list[tuple[int, int]] = []  # (marker_start, content_start); marker_start<0 for plain '{'
    best_start = -1
    best_content: Optional[str] = None
    for m in _BOXED_SCAN_RE.finditer(text):
        tok = m.group(0)
        if tok == "\\boxed{":
            stack.append((m.start(), m.end()))
        elif tok == "{":
            stack.append((-1, -1))
        else:  # '}'
            if not stack:
                continue
            marker_start, content_start = stack.pop()
            if marker_start >= 0 and marker_start > best_start:
                best_start = marker_start
                best_content = text[content_start : m.start()].strip()
    return best_content


_PLAIN_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_SCI_DECIMAL_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))[eE]([+-]?\d+)$")
# Strict guards (Addendum a): cap the input length and the scientific-notation
# exponent so a degenerate rollout (e.g. "1e999999" or "1e-999999") can never make
# Decimal/int/format materialize millions of digits (hang/OOM/ValueError).
_MAX_NUMBER_CHARS = 64
_MAX_SCI_EXPONENT = 12


def normalize_number(raw: str) -> Optional[str]:
    """Normalize a numeric string (commas, $, trailing .0) into canonical Decimal string.

    Hardened (Addendum a): non-plain-decimal input (huge exponents, NaN/Infinity,
    hex, ...), over-long strings, and any internal error return None instead of
    raising or hanging, so GRPO/eval can never crash on a malicious rollout.
    """
    try:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s or len(s) > _MAX_NUMBER_CHARS:
            return None
        s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace(" ", "")
        s = s.strip("\"'()[]{}`’‘“”")
        if s.endswith("%"):
            s = s[:-1]
        if s.endswith("."):
            s = s[:-1]
        if not s or len(s) > _MAX_NUMBER_CHARS:
            return None
        if not _PLAIN_DECIMAL_RE.match(s):
            # Allow scientific notation only with a small, bounded exponent.
            m = _SCI_DECIMAL_RE.match(s)
            if not m or abs(int(m.group(2))) > _MAX_SCI_EXPONENT:
                return None
        val = Decimal(s)
        if not val.is_finite():
            return None
        if val == 0:
            return "0"
        if val == val.to_integral_value():
            return str(int(val))
        # Remove trailing fractional zeros without switching to scientific notation.
        normalized = format(val.normalize(), "f")
        if "." in normalized:
            normalized = normalized.rstrip("0").rstrip(".")
        return normalized or "0"
    except Exception:
        return None


_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+(?!\w))?")


def _last_number_in(text: str) -> Optional[str]:
    matches = _NUM_RE.findall(text)
    if not matches:
        return None
    return normalize_number(matches[-1])


def _parse_latex_fraction_value(expr: str) -> Optional[Fraction]:
    """Recursively parse a LaTeX fraction (\\frac, \\dfrac, \\tfrac, nested) to Fraction."""
    from decimal import localcontext

    s = _strip_outer_latex_wrappers(expr)
    if not s or len(s) > 256:
        return None
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad)", "", s)
    s = re.sub(r"\s+", "", s)
    pos = 0
    n = len(s)

    def _parse_atom() -> Fraction:
        nonlocal pos
        sign = 1
        if pos < n and s[pos] in "+-":
            if s[pos] == "-":
                sign = -1
            pos += 1
        if s.startswith("\\frac", pos):
            pos += 5
            if pos >= n or s[pos] != "{":
                raise ValueError("expected numerator brace")
            pos += 1
            num = _parse_atom()
            if pos >= n or s[pos] != "}":
                raise ValueError("unterminated numerator")
            pos += 1
            if pos >= n or s[pos] != "{":
                raise ValueError("expected denominator brace")
            pos += 1
            den = _parse_atom()
            if pos >= n or s[pos] != "}":
                raise ValueError("unterminated denominator")
            pos += 1
            if den == 0:
                raise ValueError("zero denominator")
            return sign * (num / den)
        m = re.match(r"\d+(?:\.\d+)?", s[pos:])
        if not m:
            raise ValueError("expected number")
        pos += len(m.group(0))
        return sign * Fraction(m.group(0))

    try:
        val = _parse_atom()
        if pos != n:
            return None
        with localcontext() as ctx:
            ctx.prec = max(60, ctx.prec)
        return val
    except (ValueError, ZeroDivisionError):
        return None


def _fraction_to_number_string(frac: Fraction) -> str:
    """Render a Fraction as an exact decimal string when terminating, else a/b."""
    if frac.denominator == 1:
        return str(frac.numerator)
    d = frac.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1:
        from decimal import localcontext

        with localcontext() as ctx:
            ctx.prec = 80
            dec = Decimal(frac.numerator) / Decimal(frac.denominator)
            s = format(dec.normalize(), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s or "0"
    return f"{frac.numerator}/{frac.denominator}"


def _extract_cand_number(raw: str) -> Optional[str]:
    """Normalize a stripped answer candidate whole first (preserving scientific notation
    and leading-dot decimals), then LaTeX fractions, falling back to the last numeric
    token when prose is present."""
    cand = _strip_quote_echo(raw)
    if not cand:
        return None
    num = normalize_number(cand)
    if num is not None:
        return num
    frac = _parse_latex_fraction_value(cand)
    if frac is not None:
        return _fraction_to_number_string(frac)
    return _last_number_in(cand)


_QUOTE_ECHO_CHARS = "\"'`’‘“”"


def _strip_quote_echo(text: str) -> str:
    """Strip leading/trailing quote characters a model may echo around an answer.

    Greedy echo loops copy quotes out of prompt templates (e.g. `#### '42'.` or
    `#### “42”`); stripping them before number extraction keeps those answers
    extractable instead of failing normalization.
    """
    return (text or "").strip().strip(_QUOTE_ECHO_CHARS).strip()


def _strip_numeric_answer_wrappers(text: str) -> str:
    """Loop-strip markdown emphasis / quotes / trailing punctuation from an answer token."""
    s = (text or "").strip()
    for _ in range(8):
        nxt = s.strip().strip("*_" + _QUOTE_ECHO_CHARS).rstrip(" .!").strip()
        if nxt == s:
            break
        s = nxt
    return s


def _strict_hash_payload(cleaned: str) -> Optional[str]:
    """Return the payload of a strict single `#### <answer>` final line, else None.

    Strict contract: at most one `####` marker in the cleaned tail, located on the
    final non-empty line with the answer as the remainder of that line. Rejects
    duplicate `####` markers and trailing junk lines after the answer line.
    Returns None when no marker is present at all (so callers can fall back to
    boxed/answer-is paths).
    """
    if "####" not in cleaned:
        return None
    if cleaned.count("####") != 1:
        return None
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1]
    idx = last.find("####")
    if idx < 0:
        return None
    payload = last[idx + 4 :].strip()
    return payload or None


def _strict_hash_numeric_answer(cleaned: str) -> Optional[str]:
    """Normalize a strict `#### <num>` answer, rejecting trailing junk/duplicates."""
    payload = _strict_hash_payload(cleaned)
    if payload is None:
        return None
    cand = _strip_numeric_answer_wrappers(payload)
    if not cand:
        return None
    num = normalize_number(cand)
    if num is not None:
        return num
    frac = _parse_latex_fraction_value(cand)
    if frac is not None:
        return _fraction_to_number_string(frac)
    return None


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract and normalize a final numeric answer for SVAMP / GSM8K.

    Unclosed `<think>` blocks are salvaged: the body after the last `<think>` is
    scanned for EXPLICIT answer markers only (`#### <num>`, `\\boxed{...}`,
    "answer is ..."), never the bare last-line/last-number fallback, so truncated
    reasoning without an explicit final answer still extracts nothing. Callers
    track `closed_think_rate` separately so salvaged extractions stay visible as
    format failures.
    """
    cleaned = strip_thinking(text)
    salvaged = False
    if not cleaned:
        body = strip_thinking(text, salvage_unclosed=True)
        if not body:
            return None
        cleaned = body
        salvaged = True

    # 1. Explicit `#### <answer>` with a strict single-marker final-line contract.
    if "####" in cleaned:
        return _strict_hash_numeric_answer(cleaned)

    # 2. Explicit `\boxed{...}`.
    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        num = _extract_cand_number(boxed)
        if num is not None:
            return num

    # 3. Explicit "answer is/:" across all reversed lines BEFORE any bare-number fallback.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for line in reversed(lines):
        ans_m = re.findall(
            r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*([^\n]+)",
            line,
            flags=re.IGNORECASE,
        )
        if ans_m:
            num = _extract_cand_number(ans_m[-1])
            if num is not None:
                return num

    if salvaged:
        return None

    # 4. Bare last-line number fallback (only on cleanly closed or think-free text).
    for line in reversed(lines):
        num = _last_number_in(_strip_quote_echo(line))
        if num is not None:
            return num
    return _last_number_in(_strip_quote_echo(cleaned))


_BOOL_KEYWORD_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)
# Clause breaks: sentence punctuation AND boolean-equation separators so a
# negator on the LEFT operand never leaks into the final answer
# ("not False = True" -> True, "not true -> false" -> False, "No: False" -> False).
_CLAUSE_BREAK_RE = re.compile(r"[.!?;,\n\r:=>]")
# Word-level clause break: only "is", which can open a new clause ("... it is
# true"). Verb phrases like "evaluates to"/"gives"/"yields" must NOT break:
# they stay inside the same clause, so a pre-verb negator keeps its scope
# ("It never evaluates to true." -> False, P2 round 5).
_CLAUSE_BREAK_WORD_RE = re.compile(r"\bis\b", re.IGNORECASE)
_NEGATOR_WORDS = frozenset({
    "not", "never", "no", "cannot", "cant", "can't", "couldnt", "couldn't",
    "wont", "won't", "wouldnt", "wouldn't", "isnt", "isn't", "arent", "aren't",
    "wasnt", "wasn't", "werent", "weren't", "dont", "don't", "doesnt", "doesn't",
    "didnt", "didn't", "hardly", "barely", "n't",
})
_HEDGE_WORDS = frozenset({
    "always", "necessarily", "sometimes", "usually", "often", "generally",
    "purely", "entirely", "completely", "totally", "strictly", "technically",
})
_NEGATOR_GAP_WORDS = 3  # max words allowed between a negator and the keyword


def _is_negator(word: str) -> bool:
    """Negator test incl. any contraction ending in n't (shouldn't, wouldn't,
    can't, isn't, aren't, doesn't, ... — P2-10)."""
    return word in _NEGATOR_WORDS or word.endswith("n't")


def _extract_polarity_keyword(
    text: str,
    keyword_re: re.Pattern[str],
    positive_word: str,
    negative_word: str,
    pos_label: str,
    neg_label: str,
) -> Optional[str]:
    matches = list(keyword_re.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    keyword = last.group(1).lower()
    # Slice strictly after the previous keyword match when one exists.
    window_start = matches[-2].end() if len(matches) >= 2 else 0
    prefix = text[window_start : last.start()]

    # Clause start: after the last clause break (char- or word-level).
    clause_start = 0
    for m in _CLAUSE_BREAK_RE.finditer(prefix):
        clause_start = m.end()
    for m in _CLAUSE_BREAK_WORD_RE.finditer(prefix):
        clause_start = max(clause_start, m.end())
    clause = prefix[clause_start:]

    # "neither ... nor ...": abstain when the final keyword sits in a
    # neither/nor construction.
    if re.search(r"\bneither\b", text[: last.start()], re.IGNORECASE) and re.search(
        r"\bnor\b[\w\s']*$", prefix, re.IGNORECASE
    ):
        return None

    words = re.findall(r"[a-z']+", clause.lower())
    window = words[-(1 + _NEGATOR_GAP_WORDS) :]
    negators = [w for w in window if _is_negator(w)]
    if negators:
        if any(w in _HEDGE_WORDS for w in window):
            return None
        if len(negators) % 2 == 1:
            keyword = negative_word if keyword == positive_word else positive_word
    return pos_label if keyword == positive_word else neg_label


def _extract_bool_polarity(text: str) -> Optional[str]:
    """Last True/False keyword in `text`, clause-bounded and negation-aware (P1-3/P1-4).

    A final keyword is flipped ONLY when a negator immediately modifies it
    within the SAME clause ("not true", "isn't true", "shouldn't be true",
    "cannot be true", "never true", "not false"): negation never crosses
    sentence/clause boundaries, so "No, false." extracts `False`,
    "Is it false? No, true." extracts `True`, and "No\nTrue" extracts `True`.
    When two or more boolean keywords exist, the analysis window starts strictly
    AFTER the previous keyword (matches[-2].end()), so a negator attached to a
    left operand ("not False = True", "not True is False") never leaks into the
    final answer. Double negation cancels ("not not true" -> `True`). Hedged
    negations ("not always true") and "neither true nor false" abstain (None).
    """
    return _extract_polarity_keyword(
        text, _BOOL_KEYWORD_RE, "true", "false", "True", "False"
    )


def _strict_bool_line(line: str) -> Optional[str]:
    s = line.strip()
    if not s:
        return None
    core = _strip_numeric_answer_wrappers(s)
    if re.fullmatch(r"(?:true|false)", core, flags=re.IGNORECASE):
        return _extract_bool_polarity(core)
    m = _ANSWER_DECL_RE.search(s)
    if m:
        tail = m.group(1).strip()
        if re.fullmatch(
            r"[\s*_`'\"\(\[\]]*(?:not\s+)?(?:true|false)[\s*_`'\"\)\]\.,!?;:]*",
            tail,
            flags=re.IGNORECASE,
        ):
            return _extract_bool_polarity(tail)
    return None


def _last_nonempty_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def extract_bool_answer(text: str) -> Optional[str]:
    """Extract `True` or `False` from cleaned output (negation-aware, Addendum d).

    Last-line-first: a strict answer line (standalone True/False or an explicit
    "answer is ..." declaration) is preferred over trailing prose/commentary; the
    whole-tail polarity parser is only the fallback when no line matches strictly.
    """
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        m = _extract_bool_polarity(boxed)
        if m is not None:
            return m

    lines = _last_nonempty_lines(cleaned)
    for line in reversed(lines):
        m = _strict_bool_line(line)
        if m is not None:
            return m
    return _extract_bool_polarity(cleaned)


_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def _extract_yes_no_polarity(text: str) -> Optional[str]:
    return _extract_polarity_keyword(
        text, _YES_NO_RE, "yes", "no", "Yes", "No"
    )


def _strict_yes_no_line(line: str) -> Optional[str]:
    s = line.strip()
    if not s:
        return None
    core = _strip_numeric_answer_wrappers(s)
    if re.fullmatch(r"(?:yes|no)", core, flags=re.IGNORECASE):
        return _extract_yes_no_polarity(core)
    m = _ANSWER_DECL_RE.search(s)
    if m:
        tail = m.group(1).strip()
        if re.fullmatch(
            r"[\s*_`'\"\(\[\]]*(?:not\s+)?(?:yes|no)[\s*_`'\"\)\]\.,!?;:]*",
            tail,
            flags=re.IGNORECASE,
        ):
            return _extract_yes_no_polarity(tail)
    return None


def extract_yes_no_answer(text: str) -> Optional[str]:
    """Extract `Yes` or `No` from cleaned output (last-line-first, negation-aware)."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        m = _extract_yes_no_polarity(boxed)
        if m is not None:
            return m

    lines = _last_nonempty_lines(cleaned)
    for line in reversed(lines):
        m = _strict_yes_no_line(line)
        if m is not None:
            return m
    return _extract_yes_no_polarity(cleaned)


_ANSWER_DECL_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*(.+)$", re.IGNORECASE
)
_OPTION_TEXT_STOPWORDS = frozenset({"a", "an", "the"})


def _strict_choice_line(line: str, letters: str) -> Optional[str]:
    s = line.strip()
    if not s:
        return None
    up = letters.upper()
    low = up.lower()
    valid = set(up)
    core = s.strip("*_`\"' ")
    m = re.fullmatch(rf"\(?([{up}{low}])\)?\s*[.)]?", core)
    if m and m.group(1).upper() in valid:
        return f"({m.group(1).upper()})"
    pattern = (
        rf"(?i:final\s+answer|the\s+answer|answer|option|choice)\s*(?:is|:)\s*"
        rf"(?:\(\s*([{up}{low}])\s*\)"
        rf"|([{up}])(?![A-Za-z0-9])"
        rf"|([{low}])(?=\s*(?:[.)]|,|;|:|$)))"
    )
    found: Optional[str] = None
    for m in re.finditer(pattern, s):
        ch = m.group(1) or m.group(2) or m.group(3)
        if ch and ch.upper() in valid:
            found = f"({ch.upper()})"
    if found is not None:
        return found
    m = re.search(rf"\(([{up}{low}])\)\s*[.)]?\s*$", s)
    if m and m.group(1).upper() in valid:
        return f"({m.group(1).upper()})"
    return None


def _option_text_answer(
    lines: list[str], options: Optional[dict[str, str]]
) -> Optional[str]:
    if not options:
        return None
    for line in reversed(lines):
        best_pos = -1
        best_letter: Optional[str] = None
        for letter, opt_text in options.items():
            opt = str(opt_text).strip()
            if not opt or opt.lower() in _OPTION_TEXT_STOPWORDS:
                continue
            pat = re.compile(rf"(?<!\w){re.escape(opt)}(?!\w)", flags=re.IGNORECASE)
            matches = list(pat.finditer(line))
            if matches:
                pos = matches[-1].end()
                if pos > best_pos:
                    best_pos = pos
                    best_letter = letter.upper()
        if best_letter is not None:
            return f"({best_letter})"
    return None


def extract_bbh_choice_answer(
    text: str, options: Optional[dict[str, str]] = None
) -> Optional[str]:
    """Extract `(A)`, `(B)`, or `(C)` (or matched option text) from cleaned output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    # 1. \boxed{(A)} or \boxed{A} or \boxed{option text}
    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        m = re.search(r"^\s*\(?([ABCabc])\)?\s*\.?\s*$", boxed)
        if m:
            return f"({m.group(1).upper()})"
        m = re.findall(r"\(([ABCabc])\)", boxed)
        if m:
            return f"({m[-1].upper()})"
        strict_boxed = _strict_choice_line(boxed, "ABC")
        if strict_boxed is not None:
            return strict_boxed
        if options:
            b_low = boxed.strip().lower().rstrip(".")
            for letter, opt_text in options.items():
                if b_low == opt_text.strip().lower().rstrip("."):
                    return f"({letter.upper()})"

    lines = _last_nonempty_lines(cleaned)
    # 2. Last-line-first strict answer grammar (standalone letter / answer-is / EOL letter).
    for line in reversed(lines):
        strict = _strict_choice_line(line, "ABC")
        if strict is not None:
            return strict

    # 3. Fallback whole tail: explicit `(A)` / `(B)` / `(C)` (take last).
    paren_matches = re.findall(r"\(([ABCabc])\)", cleaned)
    if paren_matches:
        return f"({paren_matches[-1].upper()})"

    # 4. Option text match (prefer last-occurring match, ignoring articles).
    ans = _option_text_answer(lines, options)
    if ans is not None:
        return ans

    return None


def extract_mmlu_pro_choice_answer(
    text: str, options: Optional[dict[str, str]] = None
) -> Optional[str]:
    """Extract `(A)`..`(J)` (or matched option text) from cleaned output for MMLU-Pro."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    valid_letters = (
        "".join(sorted(k.upper() for k in options.keys() if len(k) == 1 and "A" <= k.upper() <= "J"))
        if options
        else "ABCDEFGHIJ"
    )
    if not valid_letters:
        valid_letters = "ABCDEFGHIJ"
    cls = f"[{valid_letters}{valid_letters.lower()}]"

    # 1. \boxed{(A)} or \boxed{A} or \boxed{option text}
    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        m = re.search(rf"^\s*\(?({cls})\)?\s*\.?\s*$", boxed)
        if m:
            return f"({m.group(1).upper()})"
        m_all = re.findall(rf"\(({cls})\)", boxed)
        if m_all:
            return f"({m_all[-1].upper()})"
        strict_boxed = _strict_choice_line(boxed, valid_letters)
        if strict_boxed is not None:
            return strict_boxed
        if options:
            b_low = boxed.strip().lower().rstrip(".")
            for letter, opt_text in options.items():
                if b_low == opt_text.strip().lower().rstrip("."):
                    return f"({letter.upper()})"

    lines = _last_nonempty_lines(cleaned)
    # 2. Last-line-first strict answer grammar.
    for line in reversed(lines):
        strict = _strict_choice_line(line, valid_letters)
        if strict is not None:
            return strict

    # 3. Fallback whole tail: explicit `(A)`..`(J)` anywhere (take last).
    paren_matches = re.findall(rf"\(({cls})\)", cleaned)
    if paren_matches:
        return f"({paren_matches[-1].upper()})"

    # 4. Option text match (prefer last-occurring match, ignoring articles).
    ans = _option_text_answer(lines, options)
    if ans is not None:
        return ans

    return None


def _strip_outer_latex_wrappers(expr: str) -> str:
    """Strip surrounding math delimiters, \\text{}, \\left/\\right, and spacing macros."""
    s = str(expr).strip()
    if not s:
        return ""
    for prefix, suffix in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(prefix) and s.endswith(suffix) and len(s) >= len(prefix) + len(suffix):
            s = s[len(prefix) : len(s) - len(suffix)].strip()
    s = s.replace("\\displaystyle", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad)\b", "", s)
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace("\\:", "")
    # Unwrap simple \text{...} / \mathrm{...} / \textbf{...}
    while True:
        m = re.match(r"^\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}$", s)
        if not m:
            break
        s = m.group(1).strip()
    return s.strip().rstrip(".")


def normalize_math_expr(expr: str) -> str:
    """Normalize a MATH-500 LaTeX/numeric expression to a canonical string."""
    s = _strip_outer_latex_wrappers(expr)
    if not s:
        return ""
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![a-zA-Z0-9])", r"\\sqrt{\1}", s)
    s = s.replace("−", "-").replace("×", "*").replace("\\times", "*").replace("\\cdot", "*")
    s = s.replace("\\%", "%")
    s = re.sub(r"\s+", "", s)
    # Remove thousands commas inside pure numbers (preserve tuples like (1,2)).
    if not (s.startswith("(") and s.endswith(")")):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    return s


def _parse_math_fraction(expr: str) -> Optional[Fraction]:
    """Parse exact rational / decimal / simple \\frac{a}{b} expressions into Fraction."""
    s = normalize_math_expr(expr)
    if not s:
        return None
    if s.endswith("%"):
        s = s[:-1]
    if not s:
        return None
    # \frac{a}{b} or -\frac{a}{b}
    m_frac = re.match(r"^([-+]?)\\frac\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}$", s)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        try:
            num = Fraction(m_frac.group(2))
            den = Fraction(m_frac.group(3))
            if den != 0:
                return sign * (num / den)
        except (ValueError, ZeroDivisionError):
            return None
    # Plain a/b
    m_slash = re.match(r"^([-+]?\d+(?:\.\d+)?)/([-+]?\d+(?:\.\d+)?)$", s)
    if m_slash:
        try:
            num = Fraction(m_slash.group(1))
            den = Fraction(m_slash.group(2))
            if den != 0:
                return num / den
        except (ValueError, ZeroDivisionError):
            return None
    # Plain decimal / integer
    if re.match(r"^[-+]?\d+(?:\.\d+)?$", s):
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def _latex_frac_to_py(s: str) -> str:
    """Convert nested \\frac{a}{b} into ((a)/(b)) for sympy parsing."""
    marker = "\\frac{"
    while True:
        idx = s.find(marker)
        if idx == -1:
            return s
        # Parse numerator brace group
        p = idx + len(marker)
        depth = 1
        while p < len(s) and depth > 0:
            if s[p] == "{":
                depth += 1
            elif s[p] == "}":
                depth -= 1
            p += 1
        if depth != 0 or p >= len(s) or s[p] != "{":
            return s
        num = s[idx + len(marker) : p - 1]
        # Parse denominator brace group
        p2 = p + 1
        depth = 1
        while p2 < len(s) and depth > 0:
            if s[p2] == "{":
                depth += 1
            elif s[p2] == "}":
                depth -= 1
            p2 += 1
        if depth != 0:
            return s
        den = s[p + 1 : p2 - 1]
        s = s[:idx] + f"(({num})/({den}))" + s[p2:]


_SYMPY_MAX_CHARS = 128
_SYMPY_MAX_SC_EXP = 16
_SYMPY_MAX_DIGIT_RUN = 64
_SYMPY_MAX_POWER_EXPONENT_DIGITS = 3
_SYMPY_MAX_POWER_EXPONENT = 100  # AST-level: |exponent| <= this for atomic bases
_SYMPY_MAX_COMPOUND_POW_EXPONENT = 8  # tighter cap when the Pow base is compound
_SYMPY_MAX_EXP_ARG = 100  # exp(...) numeric arguments must be <= this magnitude
_SYMPY_MAX_CALL_DEPTH = 2  # max nested allowed-function calls
_SCI_EXP_RE = re.compile(r"(?<=\d)[eE]([+-]?)(\d+)")  # digit required before e/E
_DIGIT_RUN_RE = re.compile(r"\d{" + str(_SYMPY_MAX_DIGIT_RUN + 1) + r",}")
# Power exponent in braces OR parens: 10**50000, 10**(50000), 2^{2023}, 2^(3).
_POWER_EXPONENT_RE = re.compile(r"(?:\*{2}|\^)\s*[\(\{]?\s*([+-]?\d+)")
# Nested exponents in braces OR parens: 9^{9^9}, 9**(9**9).
_NESTED_POWER_RE = re.compile(r"(?:\*{2}|\^)\s*[\(\{][^\)\}]*(?:\*{2}|\^)[^\)\}]*[\)\}]")
# Function names that can explode compute/memory inside sympy (P0-2 round 4).
_SYMPY_DENIED_NAMES = frozenset({
    "factorial", "fac", "binomial", "gamma", "fibonacci", "rf", "ff",
    "subfactorial", "primorial", "zeta", "polylog", "lerchphi", "hyper",
    "meijerg", "bell", "partition", "npartitions", "lucas", "tribonacci",
})
# The ONLY functions allowed to appear as calls in a sympy-bound expression.
_SYMPY_ALLOWED_FUNCS = frozenset({
    "sqrt", "cbrt", "root", "sin", "cos", "tan", "asin", "acos", "atan",
    "log", "ln", "exp", "abs", "min", "max", "sign", "floor", "ceiling",
})


def _sympy_input_safe(s: str) -> bool:
    """Strict pre-guard before sympy parse_expr (P0-2 DoS/OOM/hang bypass).

    Rejects, BEFORE any parsing/evaluation:
      - strings longer than _SYMPY_MAX_CHARS,
      - scientific notation with |exponent| > _SYMPY_MAX_SC_EXP (e.g. 1e999999),
      - integer/decimal digit runs longer than _SYMPY_MAX_DIGIT_RUN digits,
      - power operators (`**` / `^`) whose exponent has more than
        _SYMPY_MAX_POWER_EXPONENT_DIGITS digits (e.g. 10**50000, 10**(50000)), and
      - nested exponents (e.g. 9^{9^9}, 9**(9**9)).
    The AST whitelist in `_sympy_ast_safe` is the authoritative second layer.
    """
    if not s or len(s) > _SYMPY_MAX_CHARS:
        return False
    for m in _SCI_EXP_RE.finditer(s):
        digits = m.group(2)
        if len(digits) > 2 or int(digits) > _SYMPY_MAX_SC_EXP:
            return False
    if _DIGIT_RUN_RE.search(s):
        return False
    if _NESTED_POWER_RE.search(s):
        return False
    for m in _POWER_EXPONENT_RE.finditer(s):
        if len(m.group(1).lstrip("+-")) > _SYMPY_MAX_POWER_EXPONENT_DIGITS:
            return False
    return True


def _sympy_expr_to_py(expr: str) -> str:
    """Shared LaTeX-ish -> python transform so the AST guard and the sympy
    parser always inspect the exact same string."""
    e = _latex_frac_to_py(expr)
    e = e.replace("\\sqrt{", "sqrt(")
    # Convert remaining LaTeX braces from sqrt{...} or ^{...}
    e = e.replace("{", "(").replace("}", ")")
    e = e.replace("^", "**")
    e = e.replace("\\pi", "pi").replace("\\infty", "oo")
    e = re.sub(r"\\(sin|cos|tan|log|ln|exp)", r"\1", e)
    # Conservative implicit-multiplication insertion ("2sqrt(3)" -> "2*sqrt(3)",
    # "2x" -> "2*x") so the AST whitelist does not reject legitimate algebra.
    # Scientific notation ("1e5") and hex ("0x1F") are left untouched.
    e = re.sub(r"(?<=[\d\)])\s*(?![eE][+-]?\d)(?![xX][0-9a-fA-F])(?=[a-zA-Z\(])", "*", e)
    # P0-1 round 6: a SINGLE-LETTER non-function name directly before "(" is
    # implicit multiplication ("x(x+1)" -> "x*(x+1)"), so python's ast never
    # sees an unknown Call for the legit case. multi-letter names are left as
    # calls and rejected by the guard/raw filter (print(, eye(, catalan(, ...).
    def _implicit_call_mul(m: re.Match) -> str:
        name = m.group(1)
        if name.lower() in _SYMPY_ALLOWED_FUNCS or name.lower() in _SYMPY_DENIED_NAMES:
            return m.group(0)
        return name + "*" + m.group(2)

    e = re.sub(r"(?<![a-zA-Z_])([a-zA-Z])\s*(\()", _implicit_call_mul, e)
    return e


_SYMPY_RAW_CHAR_RE = re.compile(r"[^0-9a-zA-Z+\-*/^(){},\s.]")
_DOT_NUM_RE = re.compile(r"(?:\d+\.\d*|\.\d+)")
_SYMPY_MAX_TERMS = 256  # max expanded-term estimate before rejection
_CONST_EVAL_CAP = 10 ** 6  # bailout magnitude for constant subexpression evaluation


def _sympy_raw_input_ok(s: str) -> bool:
    """Strict raw pre-filter applied to the exact string that would reach
    parse_expr (P0-1 round 6: RCE fix).

    Rejects:
      - any char outside the whitelist (alphanumerics plus + - * / ^ ( ) { }
        comma, whitespace, dot — kills quotes, brackets, underscores,
        semicolons, attribute syntax, ...),
      - `__` anywhere (dunder access like __import__),
      - any `.` that is not part of a plain numeric literal (kills attribute
        access like foo.bar or (1).bit_length).
    """
    if not s or len(s) > _SYMPY_MAX_CHARS:
        return False
    if "__" in s:
        return False
    if _SYMPY_RAW_CHAR_RE.search(s):
        return False
    # any name directly before "(" must be an allowed function: single-letter
    # implicit multiplication (x(x+1)) was already rewritten to x*(x+1) by
    # _sympy_expr_to_py, so a remaining name-( is a call we never parse
    # (print(, eye(, catalan(, foo(, ...).
    for m in re.finditer(r"([a-zA-Z_]\w*)\s*\(", s):
        if m.group(1).lower() not in _SYMPY_ALLOWED_FUNCS:
            return False
    # P2 round 7: reject chained/malformed dots (1.2.3) and dots adjacent to
    # letters (1.real, x.5) — attribute-access shapes.
    if re.search(r"\.\d*\.", s) or re.search(r"[a-zA-Z]\.|\.[a-zA-Z]", s):
        return False
    # P2 round 7: reject sympy internal constructor tokens as identifier words
    # so direct inputs like "Add 1" never reach the parser.
    if re.search(r"\b(Add|Mul|Pow|Integer|Float|Number|Rational|Symbol)\b", s):
        return False
    covered = set()
    for m in _DOT_NUM_RE.finditer(s):
        for i in range(m.start(), m.end()):
            if s[i] == ".":
                covered.add(i)
    for i, ch in enumerate(s):
        if ch == "." and i not in covered:
            return False
    return True


def _const_eval(node: ast.AST) -> Optional[float]:
    """Safely evaluate a constant numeric subtree. Returns None when the
    subtree is non-constant or any intermediate magnitude exceeds
    _CONST_EVAL_CAP (bailout instead of computing huge values)."""
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        if not math.isfinite(float(v)):
            return None
        return float(v)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _const_eval(node.operand)
        if v is None:
            return None
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        a = _const_eval(node.left)
        b = _const_eval(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            r = a + b
        elif isinstance(node.op, ast.Sub):
            r = a - b
        elif isinstance(node.op, ast.Mult):
            r = a * b
        elif isinstance(node.op, ast.Div):
            if b == 0:
                return None
            r = a / b
        elif isinstance(node.op, ast.Pow):
            # bail out instead of computing huge powers
            if abs(b) > 8 or abs(a) > 1000 or b < 0:
                return None
            try:
                r = float(a ** b)
            except (OverflowError, ZeroDivisionError, ValueError):
                return None
        else:
            return None
        if not math.isfinite(r) or abs(r) > _CONST_EVAL_CAP:
            return None
        return r
    return None


def _term_bound(node: ast.AST) -> int:
    """Upper bound on the expanded term count, capped at _SYMPY_MAX_TERMS + 1
    (P0-2 round 6: kills multinomial expansions like (a+b+...+h)**8)."""
    cap = _SYMPY_MAX_TERMS + 1
    if isinstance(node, ast.Expression):
        return _term_bound(node.body)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return min(cap, _term_bound(node.left) + _term_bound(node.right))
        if isinstance(node.op, (ast.Mult, ast.Div, ast.Mod, ast.FloorDiv)):
            return min(cap, _term_bound(node.left) * _term_bound(node.right))
        if isinstance(node.op, ast.Pow):
            t = _term_bound(node.left)
            exp = node.right
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, (ast.UAdd, ast.USub)):
                exp = exp.operand
            if not (
                isinstance(exp, ast.Constant)
                and isinstance(exp.value, int)
                and not isinstance(exp.value, bool)
            ):
                return cap  # non-constant exponent: conservative
            e = int(exp.value)
            if e < 0:
                return cap
            if t <= 1 or e <= 1:
                return t
            if t > _SYMPY_MAX_TERMS:
                return cap
            # multinomial upper bound: comb(t + e - 1, e)
            return min(cap, math.comb(t + e - 1, e))
    if isinstance(node, ast.UnaryOp):
        return _term_bound(node.operand)
    if isinstance(node, ast.Call):
        # P0-2b round 7: recurse into args so a multinomial cannot hide
        # behind a function call (sin((a+b+c+d+e+f+g+h)**8)).
        for arg in node.args:
            if _term_bound(arg) > _SYMPY_MAX_TERMS:
                return cap
        return 1
    return 1  # Constant, Name: a single term


def _sympy_ast_check(expr_py: str) -> Optional[bool]:
    """AST whitelist guard on the transformed expression, BEFORE any sympy
    evaluation (P0-1/P0-2 round 6: RCE + DoS hardening).

    Returns:
      True  - whitelisted (safe to parse and evaluate),
      False - definitively dangerous (must never reach sympy),
      None  - ONLY on python SyntaxError (implicit multiplication such as
              ``2xa`` that python's ast cannot represent); the caller resolves
              these through sympy's locked-down parser and re-checks.

    Definitive rejections:
      - denylisted names/calls, UNKNOWN calls (print, eye, zeros, pow, ...),
        operators outside + - * / ** % //,
      - any Pow with another Pow anywhere in its BASE (left-nested towers),
        a non-constant exponent, |exp| > 100 for atomic bases, or |exp| > 8
        for compound bases,
      - exp() whose argument contains a Pow, a nested exp, a constant
        evaluating beyond 100 (with safe recursive evaluation and bailout),
        or a leaf constant beyond 100,
      - expanded-term estimates above _SYMPY_MAX_TERMS (multinomials),
      - integer literals longer than _SYMPY_MAX_DIGIT_RUN digits, non-finite
        floats, and any other node type (attributes, subscripts, comparisons,
        lambdas, containers, keyword args, ...).
    """
    if not expr_py or len(expr_py) > _SYMPY_MAX_CHARS:
        return False
    try:
        tree = ast.parse(expr_py, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None  # python ast cannot represent it: maybe implicit multiplication
    allowed_binops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)

    def _is_atomic(node: ast.AST) -> bool:
        if isinstance(node, (ast.Constant, ast.Name)):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _is_atomic(node.operand)
        return False

    def _contains_pow(node: ast.AST) -> bool:
        return any(
            isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow)
            for sub in ast.walk(node)
        )

    def _exp_arg_mag_bound(node: ast.AST) -> Optional[float]:
        """Worst-case magnitude upper bound of one exp() argument subtree
        (P0-2a round 7). Returns None when the subtree must be rejected.
        Every visited subtree's bound must stay <= _SYMPY_MAX_EXP_ARG, so
        symbols cannot hide large constant terms (x - x + 99*99*99,
        pi*99*99*99, 0*x + 99*99*99 all fail on the large child)."""
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            fv = abs(float(v))
            if not math.isfinite(fv) or fv > _SYMPY_MAX_EXP_ARG:
                return None
            return fv
        if isinstance(node, ast.Name):
            low = node.id.lower()
            if low in _SYMPY_DENIED_NAMES or low in ("oo", "inf", "infinity", "nan", "zoo"):
                return None
            if low == "pi":
                return math.pi
            if low == "e":
                return math.e
            return 1.0  # any other symbol: conservative unit bound
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return None
            return _exp_arg_mag_bound(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return None  # Pow inside exp args: reject (as before)
            left = _exp_arg_mag_bound(node.left)
            if left is None:
                return None
            right = _exp_arg_mag_bound(node.right)
            if right is None:
                return None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                # no cancellation credit: x - x still bounds as 1 + 1
                bound = left + right
            elif isinstance(node.op, ast.Mult):
                if left > _SYMPY_MAX_EXP_ARG or right > _SYMPY_MAX_EXP_ARG:
                    return None
                bound = left * right
            elif isinstance(node.op, ast.Div):
                if left > _SYMPY_MAX_EXP_ARG or right > _SYMPY_MAX_EXP_ARG:
                    return None
                r_val = _const_eval(node.right)
                if r_val is not None:
                    if r_val == 0:
                        return None
                    bound = left / abs(r_val) if 0 < abs(r_val) < 1 else left
                else:
                    bound = left
            else:
                return None  # Mod/FloorDiv inside exp args: reject
            if not math.isfinite(bound) or bound > _SYMPY_MAX_EXP_ARG:
                return None
            return bound
        if isinstance(node, ast.Call):
            fname = node.func.id.lower() if isinstance(node.func, ast.Name) else ""
            if fname == "exp" or fname not in _SYMPY_ALLOWED_FUNCS:
                return None  # nested exp or unknown call
            bounds = []
            for arg in node.args:
                b = _exp_arg_mag_bound(arg)
                if b is None:
                    return None
                bounds.append(b)
            return max(bounds, default=1.0)
        return None  # any other node type inside exp args: reject

    def _exp_arg_safe(args: list) -> bool:
        for arg in args:
            if _contains_pow(arg):
                return False
            bound = _exp_arg_mag_bound(arg)
            if bound is None or bound > _SYMPY_MAX_EXP_ARG:
                return False
        return True

    def _check(node: ast.AST, call_depth: int) -> Optional[bool]:
        if isinstance(node, ast.Expression):
            return _check(node.body, call_depth)
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, allowed_binops):
                return False
            left = _check(node.left, call_depth)
            if left is False:
                return False
            right = _check(node.right, call_depth)
            if right is False:
                return False
            if isinstance(node.op, ast.Pow):
                # no power towers — reject any Pow in the base
                if _contains_pow(node.left):
                    return False
                exp = node.right
                if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, (ast.UAdd, ast.USub)):
                    exp = exp.operand
                if isinstance(exp, ast.Constant) and isinstance(exp.value, bool):
                    return False
                if not isinstance(exp, ast.Constant) or not isinstance(exp.value, (int, float)):
                    return False  # non-constant exponent (x**y, 2**n)
                if not math.isfinite(float(exp.value)):
                    return False
                limit = (
                    _SYMPY_MAX_POWER_EXPONENT
                    if _is_atomic(node.left)
                    else _SYMPY_MAX_COMPOUND_POW_EXPONENT
                )
                if abs(float(exp.value)) > limit:
                    return False
            return None if (left is None or right is None) else True
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
            return _check(node.operand, call_depth)
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id.lower() if isinstance(func, ast.Name) else ""
            if not name or name in _SYMPY_DENIED_NAMES or node.keywords:
                return False
            if name not in _SYMPY_ALLOWED_FUNCS:
                # P0-1 round 6: unknown calls (print, eye, zeros, pow, ...) are
                # definitive rejects — never fall through to parse_expr.
                return False
            if call_depth + 1 > _SYMPY_MAX_CALL_DEPTH:
                return False
            if name == "exp" and not _exp_arg_safe(node.args):
                return False
            arg_states = [_check(arg, call_depth + 1) for arg in node.args]
            if any(s is False for s in arg_states):
                return False
            return None if any(s is None for s in arg_states) else True
        if isinstance(node, ast.Name):
            return False if node.id.lower() in _SYMPY_DENIED_NAMES else True
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False
            if isinstance(v, int) and len(str(abs(v))) > _SYMPY_MAX_DIGIT_RUN:
                return False
            if isinstance(v, float) and not math.isfinite(v):
                return False
            return True
        return False

    state = _check(tree, 0)
    if state is True and _term_bound(tree) > _SYMPY_MAX_TERMS:
        return False
    return state


def _sympy_ast_safe(expr_py: str) -> bool:
    """Backwards-compatible wrapper: True only when definitively whitelisted."""
    return _sympy_ast_check(expr_py) is True


def _parse_expr_locked(e_py: str):
    """parse_expr with a strictly closed global dict (P0-1 round 6: RCE fix).

    The exec'd transformation code can only reference the whitelisted names
    below; __builtins__ is empty so __import__/print/open/... do not exist.
    """
    import sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    global_dict: dict[str, Any] = {"__builtins__": {}}
    for name in ("Symbol", "Integer", "Float", "Rational"):
        global_dict[name] = getattr(sympy, name)
    for name in ("pi", "oo", "E", "I"):
        global_dict[name] = getattr(sympy, name)
    # verified: with evaluate=False sympy's transformations emit Add/Mul/Pow
    # calls to keep operations unevaluated, and split_symbols emits Number(...)
    # for digit runs inside names, so these are required.
    for name in ("Add", "Mul", "Pow", "Number"):
        global_dict[name] = getattr(sympy, name)
    for fn in sorted(_SYMPY_ALLOWED_FUNCS):
        obj = getattr(sympy, fn, None)
        if obj is not None:
            global_dict[fn] = obj
    transformations = standard_transformations + (implicit_multiplication_application,)
    # note: no convert_xor transformation — _sympy_expr_to_py already rewrote
    # ^ to **, and any residual ^ parses as BitXor which the AST guard rejects.
    # P0 round 7: parse_expr(evaluate=False) only suppresses auto-evaluation
    # for sympy's hardcoded transformer whitelist (exp/sin/log/sqrt/...);
    # floor/ceiling still ran Floor.eval -> evalf(exp(huge)) INSIDE parse_expr
    # (mpmath hang) when the fallback parsed a string that failed the AST
    # pre-check. the global evaluate(False) context is honored by
    # Function.__new__ for every call, so nothing auto-evaluates at parse time.
    with sympy.evaluate(False):
        return parse_expr(
            e_py,
            local_dict={},
            global_dict=global_dict,
            transformations=transformations,
            evaluate=False,
        )


def _try_sympy_equal(pred_norm: str, tgt_norm: str) -> Optional[bool]:
    """Optional sympy symbolic equivalence check; returns None if sympy unavailable or unparseable."""
    # P0-2: hard pre-guard so a degenerate rollout can never reach parse_expr
    # with a hang/OOM payload (10**50000, 9^{9^9}, 1e-500000, ...).
    if not _sympy_input_safe(pred_norm) or not _sympy_input_safe(tgt_norm):
        return None
    # P0-1 round 5/6: transform + raw pre-filter + AST whitelist BEFORE
    # importing sympy, so denied payloads never even pay the import cost.
    pred_py = _sympy_expr_to_py(pred_norm)
    tgt_py = _sympy_expr_to_py(tgt_norm)
    if not _sympy_raw_input_ok(pred_py) or not _sympy_raw_input_ok(tgt_py):
        return None
    pred_state = _sympy_ast_check(pred_py)
    tgt_state = _sympy_ast_check(tgt_py)
    if pred_state is False or tgt_state is False:
        return None
    try:
        import sympy
    except Exception:
        return None

    # P2 round 5 / P0-1 round 6: ambiguous shapes (implicit multiplication
    # like 2xa) are resolved by the locked-down parser, then re-checked
    # through the AST whitelist on the canonical string form.
    # P0 round 7: sstr must use order="none" — the default Add ordering calls
    # as_ordered_terms -> as_terms -> complex(coeff) -> evalf, which hung on
    # floor(exp(pi*99*99*99)) while printing an unvalidated fallback parse.
    if pred_state is None or tgt_state is None:
        try:
            resolved: list[str] = []
            for e_py, state in ((pred_py, pred_state), (tgt_py, tgt_state)):
                if state is True:
                    resolved.append(e_py)
                    continue
                canon = sympy.sstr(_parse_expr_locked(e_py), order="none")
                if not _sympy_raw_input_ok(canon) or _sympy_ast_check(canon) is not True:
                    return None
                resolved.append(canon)
            pred_py, tgt_py = resolved
        except Exception:
            return None

    try:
        s1 = _parse_expr_locked(pred_py)
        s2 = _parse_expr_locked(tgt_py)
        # P0-1 round 6: re-validate the canonical forms before ANY
        # simplify/evalf evaluation (order="none": see note above).
        if _sympy_ast_check(sympy.sstr(s1, order="none")) is not True:
            return None
        if _sympy_ast_check(sympy.sstr(s2, order="none")) is not True:
            return None
        diff = sympy.simplify(s1 - s2)
        if diff == 0:
            return True
        if diff.is_number:
            return abs(complex(diff.evalf())) < 1e-6
        return False
    except Exception:
        return None


def extract_math_answer(text: str) -> Optional[str]:
    """Extract final MATH-500 answer from \\boxed{...} or fallback tail patterns."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        val = _strip_outer_latex_wrappers(boxed)
        if val:
            return val

    if "####" in cleaned:
        payload = _strict_hash_payload(cleaned)
        if payload is None:
            return None
        val = _strip_outer_latex_wrappers(payload)
        if val:
            return val

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for line in reversed(lines):
        ans_m = re.findall(
            r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*([^\n]+)",
            line,
            flags=re.IGNORECASE,
        )
        if ans_m:
            val = _strip_outer_latex_wrappers(ans_m[-1])
            if val:
                return val

    if lines:
        val = _strip_outer_latex_wrappers(lines[-1])
        if val:
            return val
    return None


def math_answers_equal(prediction: str, target: str) -> bool:
    """Compare two MATH-500 answers using canonical LaTeX, exact Fraction, and sympy fallback."""
    p_norm = normalize_math_expr(prediction)
    t_norm = normalize_math_expr(target)
    if not p_norm or not t_norm:
        return False
    if p_norm.lower() == t_norm.lower():
        return True

    p_frac = _parse_math_fraction(p_norm)
    t_frac = _parse_math_fraction(t_norm)
    if p_frac is not None and t_frac is not None:
        return p_frac == t_frac

    p_num = normalize_number(p_norm)
    t_num = normalize_number(t_norm)
    if p_num is not None and t_num is not None:
        return p_num == t_num

    sym_eq = _try_sympy_equal(p_norm, t_norm)
    if sym_eq is not None:
        return sym_eq
    return False


def extract_answer(
    task: str, text: str, options: Optional[dict[str, str]] = None
) -> Optional[str]:
    """Dispatch answer extraction by task name."""
    if task in ("svamp", "gsm8k"):
        return extract_numeric_answer(text)
    if task == "bbh_bool":
        return extract_bool_answer(text)
    if task == "bbh_nav":
        return extract_yes_no_answer(text)
    if task == "bbh_track3":
        return extract_bbh_choice_answer(text, options=options)
    if task == "math500":
        return extract_math_answer(text)
    if task == "mmlu_pro":
        return extract_mmlu_pro_choice_answer(text, options=options)
    if task in ("if_bullets", "if_json", "if_concise", "if_antirepeat"):
        tail = strip_thinking(text).strip()
        return tail or None
    raise ValueError(f"Unknown task {task!r}")


def is_correct(
    task: str, prediction: Optional[str], target: str
) -> bool:
    if prediction is None:
        return False
    if task in ("svamp", "gsm8k"):
        pred_n = normalize_number(prediction)
        tgt_n = normalize_number(target)
        return pred_n is not None and tgt_n is not None and pred_n == tgt_n
    if task == "math500":
        return math_answers_equal(prediction, target)
    if task == "mmlu_pro":
        p_let = prediction.strip().strip("()").upper()
        t_let = target.strip().strip("()").upper()
        return bool(p_let) and p_let == t_let
    if task in ("if_bullets", "if_json", "if_concise", "if_antirepeat"):
        return prediction.strip().lower() == target.strip().lower()
    return prediction.strip().lower() == target.strip().lower()


# ---------------------------------------------------------------------------
# Dataset loading, prompt formatting, and offline caching
# ---------------------------------------------------------------------------


def parse_bbh_options(text: str) -> dict[str, str]:
    """Extract `{"A": "...", "B": "...", "C": "..."}` from a BBH Options block."""
    options: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\(([A-Z])\)\s+(.+?)\s*$", line)
        if m:
            options[m.group(1).upper()] = m.group(2).strip()
    return options


def format_task_prompt(task: str, raw_question: str) -> str:
    q = raw_question.strip()
    if task in ("svamp", "gsm8k"):
        # No quotes around the #### marker: quoted templates get echoed back by
        # greedy decode loops ("#### '.") and break answer extraction.
        return f"{q}\nProvide the final numeric answer on the last line in the form: #### <number>"
    if task == "bbh_bool":
        return (
            "Evaluate the following boolean expression. "
            "Respond with True or False on the last line.\n\n"
            f"{q}"
        )
    if task == "bbh_nav":
        return f"{q}\nRespond with Yes or No on the last line."
    if task == "bbh_track3":
        return (
            f"{q}\n"
            "Respond with only the correct option letter, e.g. (A), (B), or (C), on the last line."
        )
    if task == "math500":
        return f"{q}\nPut your final answer within \\boxed{{}}."
    if task == "mmlu_pro":
        return (
            f"{q}\n"
            "Respond with only the correct option letter, e.g. (A) through (J), on the last line."
        )
    if task in ("if_bullets", "if_json", "if_concise", "if_antirepeat"):
        # Instruction-following prompts carry their own constraints; add no wrapper.
        return q
    raise ValueError(f"Unknown task {task!r}")


def _parse_task_list(tasks_arg: str, *, allow_cache_tasks: bool = False) -> list[str]:
    if not tasks_arg or tasks_arg.strip().lower() == "all":
        return list(ALL_TASKS)
    if tasks_arg.strip().lower() == "all_extended":
        return list(SUPPORTED_TASKS)
    if tasks_arg.strip().lower() == "all_cache":
        return list(SUPPORTED_TASKS) + list(MC_CACHE_TASKS)
    allowed = set(SUPPORTED_TASKS) | (set(MC_CACHE_TASKS) if allow_cache_tasks else set())
    out = [t.strip() for t in tasks_arg.split(",") if t.strip()]
    for t in out:
        if t not in allowed:
            raise ValueError(
                f"Unknown task {t!r}. Expected one of: {', '.join(sorted(allowed))}"
            )
    return out


def _clean_mc_eval_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _clean_hellaswag_prompt_row(r: dict[str, Any]) -> str:
    raw = str(r.get("ctx_a", "") or "") + " " + str(r.get("ctx_b", "") or "")
    activity = _clean_mc_eval_text(r.get("activity_label"))
    raw = str(r.get("activity_label", "") or "")
    ctx = _clean_mc_eval_text(r.get("ctx_a")) + " " + _clean_mc_eval_text(r.get("ctx_b"))
    text = f"{_clean_mc_eval_text(r.get('activity_label'))}: {ctx}" if _clean_mc_eval_text(r.get("activity_label")) else ctx
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return _clean_mc_eval_text(text)


def _warm_mc_eval_cache(task: str, cache_dir: Optional[Path]) -> list[dict[str, Any]]:
    """Fetch MC eval prompts (offline warm-up) and write `<task>.json` cache."""
    from datasets import load_dataset

    if task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation", streaming=True)
        field_fn = lambda r: _clean_hellaswag_prompt_row(r)
    elif task == "piqa":
        ds = load_dataset("baber/piqa", split="validation", streaming=True)
        field_fn = lambda r: f"Question: {_clean_mc_eval_text(r.get('goal'))}\nAnswer:"
    elif task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test", streaming=True)
        field_fn = lambda r: f"Question: {_clean_mc_eval_text(r.get('question'))}\nAnswer:"
    elif task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", streaming=True)
        field_fn = lambda r: f"Question: {_clean_mc_eval_text(r.get('question'))}\nAnswer:"
    elif task == "sciq":
        ds = load_dataset("allenai/sciq", split="test", streaming=True)
        field_fn = lambda r: (
            f"{str(r.get('support', '') or '').lstrip()}\n"
            f"Question: {_clean_mc_eval_text(r.get('question'))}\nAnswer:"
        )
    elif task == "lambada":
        ds = load_dataset("EleutherAI/lambada_openai", split="test", streaming=True)
        field_fn = lambda r: " ".join(str(r.get("text") or "").split(" ")[:-1])
    elif task == "winogrande":
        ds = load_dataset(
            "allenai/winogrande", "winogrande_xl", split="validation", streaming=True
        )
        def field_fn(r):
            sent = str(r.get("sentence", "") or "")
            idx = sent.find("_")
            return sent if idx < 0 else f"{sent[:idx]}<<<OPT>>>{sent[idx + 1:]}"
    else:
        raise ValueError(f"Unknown MC cache task {task!r}")

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        try:
            text = str(field_fn(row) or "").strip()
        except Exception:
            text = ""
        if text:
            rows.append({"task": task, "item_id": f"{task}-{idx}", "prompt": text})
        # Include gold/option concatenations for stronger decontam coverage.
        extras: list[str] = []
        if task == "hellaswag":
            base = rows[-1]["prompt"] if rows else ""
            for e in row.get("endings") or []:
                e_clean = _clean_mc_eval_text(e)
                if e_clean and base:
                    extras.append(f"{base} {e_clean}")
        elif task == "piqa":
            goal = f"Question: {_clean_mc_eval_text(row.get('goal'))}\nAnswer:"
            for key in ("sol1", "sol2"):
                sol = _clean_mc_eval_text(row.get(key))
                if sol:
                    extras.append(f"{goal} {sol}")
        elif task in ("arc_easy", "arc_challenge"):
            q = f"Question: {_clean_mc_eval_text(row.get('question'))}\nAnswer:"
            choices = row.get("choices") or {}
            for c in (choices.get("text") or []):
                if str(c).strip():
                    extras.append(f"{q} {_clean_mc_eval_text(c)}")
        elif task == "sciq":
            q = (
                f"{str(row.get('support', '') or '').lstrip()}\n"
                f"Question: {_clean_mc_eval_text(row.get('question'))}\nAnswer:"
            )
            for key in ("correct_answer", "distractor1", "distractor2", "distractor3"):
                c = _clean_mc_eval_text(row.get(key))
                if c:
                    extras.append(f"{q} {c}")
        elif task == "winogrande":
            sent = str(row.get("sentence", "") or "")
            idx_u = sent.find("_")
            if idx_u >= 0:
                prefix, suffix = sent[:idx_u], sent[idx_u + 1 :]
                for key in ("option1", "option2"):
                    opt = str(row.get(key, "") or "").strip()
                    if opt:
                        extras.append(f"{prefix}{opt}{suffix}")
        for e in extras:
            rows.append({"task": task, "item_id": f"{task}-{idx}-text", "prompt": e})
    if cache_dir is not None:
        _save_items_json_or_rows(cache_dir / f"{task}.json", rows)
    return rows


def _save_items_json_or_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def _download_task_full(task: str) -> list[ReasoningItem]:
    from datasets import load_dataset

    items: list[ReasoningItem] = []
    if task == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split="test")
        for idx, row in enumerate(ds):
            q = str(row.get("question_concat") or f"{row['Body']} {row['Question']}").strip()
            ans = normalize_number(str(row["Answer"]))
            if ans is None:
                continue
            items.append(
                ReasoningItem(
                    task=task,
                    item_id=str(row.get("ID", f"svamp-{idx}")),
                    prompt=format_task_prompt(task, q),
                    target=ans,
                )
            )
    elif task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds):
            q = str(row["question"]).strip()
            ans = extract_numeric_answer(str(row["answer"]))
            if ans is None:
                continue
            items.append(
                ReasoningItem(
                    task=task,
                    item_id=f"gsm8k-{idx}",
                    prompt=format_task_prompt(task, q),
                    target=ans,
                )
            )
    elif task in BBH_SUBSETS:
        ds = load_dataset("lukaemon/bbh", BBH_SUBSETS[task], split="test")
        for idx, row in enumerate(ds):
            q = str(row["input"]).strip()
            tgt = str(row["target"]).strip()
            opts = parse_bbh_options(q) if task == "bbh_track3" else {}
            items.append(
                ReasoningItem(
                    task=task,
                    item_id=f"{task}-{idx}",
                    prompt=format_task_prompt(task, q),
                    target=tgt,
                    options=opts,
                )
            )
    elif task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, row in enumerate(ds):
            q = str(row["problem"]).strip()
            ans = str(row["answer"]).strip()
            if not q or not ans:
                continue
            items.append(
                ReasoningItem(
                    task=task,
                    item_id=str(row.get("unique_id", f"math500-{idx}")),
                    prompt=format_task_prompt(task, q),
                    target=ans,
                )
            )
    elif task == "mmlu_pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for idx, row in enumerate(ds):
            q = str(row["question"]).strip()
            raw_opts = list(row.get("options") or [])
            ans_letter = str(row.get("answer", "")).strip().upper()
            if not q or not raw_opts or not ans_letter:
                continue
            opts: dict[str, str] = {}
            opt_lines: list[str] = []
            for oi, opt_text in enumerate(raw_opts):
                if oi >= 10:
                    break
                letter = chr(ord("A") + oi)
                clean_opt = str(opt_text).strip()
                opts[letter] = clean_opt
                opt_lines.append(f"({letter}) {clean_opt}")
            q_with_opts = f"{q}\nOptions:\n" + "\n".join(opt_lines)
            items.append(
                ReasoningItem(
                    task=task,
                    item_id=str(row.get("question_id", f"mmlu_pro-{idx}")),
                    prompt=format_task_prompt(task, q_with_opts),
                    target=f"({ans_letter})",
                    options=opts,
                )
            )
    else:
        raise ValueError(f"Unknown task {task!r}")
    return items


def _save_items_json(path: Path, items: list[ReasoningItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "task": it.task,
            "item_id": it.item_id,
            "prompt": it.prompt,
            "target": it.target,
            "options": it.options,
        }
        for it in items
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_items_json(path: Path) -> list[ReasoningItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        ReasoningItem(
            task=str(row["task"]),
            item_id=str(row["item_id"]),
            prompt=str(row["prompt"]),
            target=str(row["target"]),
            options={str(k): str(v) for k, v in (row.get("options") or {}).items()},
        )
        for row in data
    ]


def load_reasoning_task(
    task: str,
    limit: int = 200,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
) -> list[ReasoningItem]:
    """Load a reasoning task from local cache (if present) or HF Hub, then subset."""
    items: Optional[list[ReasoningItem]] = None
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cache_file = cache_dir / f"{task}.json"
        if cache_file.is_file():
            items = _load_items_json(cache_file)

    if items is None:
        items = _download_task_full(task)
        if cache_file is not None:
            _save_items_json(cache_file, items)

    if limit and 0 < limit < len(items):
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(items)), limit))
        items = [items[i] for i in idxs]
    return items


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------


def _resolve_special_id(tokenizer, token_str: str, fallback: int) -> int:
    tid = tokenizer.convert_tokens_to_ids(token_str)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
        return int(tid)
    return int(fallback)


def _format_chatml_prompt(tokenizer, user_prompt: str) -> list[int]:
    im_start = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    im_end = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    return (
        [im_start]
        + tokenizer.encode("user\n", add_special_tokens=False)
        + tokenizer.encode(user_prompt, add_special_tokens=False)
        + [im_end]
        + tokenizer.encode("\n", add_special_tokens=False)
        + [im_start]
        + tokenizer.encode("assistant\n", add_special_tokens=False)
    )


def _format_and_truncate_chatml_prompt(
    tokenizer,
    user_prompt: str,
    max_prompt_len: int,
    *,
    warn_prefix: str = "[chatml]",
) -> list[int]:
    """Format a ChatML user prompt and truncate only the user body if over `max_prompt_len`.

    Preserves the `<|im_start|>user\\n` prefix and `<|im_end|>\\n<|im_start|>assistant\\n`
    closing turn (truncating the middle of the user body so both setup and final format
    instructions stay intact) and logs a warning whenever truncation occurs.
    """
    im_start = _resolve_special_id(tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID)
    im_end = _resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID)
    prefix_ids = [im_start] + tokenizer.encode("user\n", add_special_tokens=False)
    body_ids = tokenizer.encode(user_prompt, add_special_tokens=False)
    suffix_ids = (
        [im_end]
        + tokenizer.encode("\n", add_special_tokens=False)
        + [im_start]
        + tokenizer.encode("assistant\n", add_special_tokens=False)
    )
    full_ids = prefix_ids + body_ids + suffix_ids
    if len(full_ids) <= max_prompt_len:
        return full_ids

    warnings.warn(
        f"{warn_prefix} prompt length {len(full_ids)} exceeds max_prompt_len={max_prompt_len}; "
        "truncating user body while preserving ChatML headers.",
        RuntimeWarning,
        stacklevel=2,
    )
    budget = max_prompt_len - len(prefix_ids) - len(suffix_ids)
    if budget > 0:
        head_n = budget // 2
        tail_n = budget - head_n
        trunc_body = (body_ids[:head_n] + body_ids[-tail_n:]) if tail_n > 0 else body_ids[:head_n]
        return prefix_ids + trunc_body + suffix_ids
    if budget == 0:
        return prefix_ids + suffix_ids
    return full_ids[-max_prompt_len:]


def _resolve_enable_thinking(
    tokenizer, enable_thinking: str | bool | None
) -> Optional[bool]:
    """Resolve `--enable-thinking` mode against tokenizer chat_template.

    When `enable_thinking` is `'auto'` or `None`, inspects `tokenizer.chat_template`:
    if the template references `enable_thinking` (e.g. Qwen3.5), explicitly resolves
    to `True` so Qwen3.5's `else` branch does not silently emit `<think>\\n\\n</think>\\n\\n`
    and disable thinking. Otherwise returns `None` (omit kwarg).
    """
    if isinstance(enable_thinking, bool):
        return enable_thinking
    if isinstance(enable_thinking, str):
        low = enable_thinking.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, str) and "enable_thinking" in tpl:
        return True
    return None


def _format_hf_prompt_with_meta(
    tokenizer,
    user_prompt: str,
    enable_thinking: Optional[bool] = None,
) -> tuple[str, bool]:
    resolved_thinking = _resolve_enable_thinking(tokenizer, enable_thinking)
    if getattr(tokenizer, "chat_template", None):
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if resolved_thinking is not None:
            kwargs["enable_thinking"] = resolved_thinking
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                **kwargs,
            )
            return text, True
        except TypeError:
            if resolved_thinking is not None:
                try:
                    text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    return text, True
                except Exception:
                    pass
        except Exception:
            pass
    return user_prompt, False


def _prompt_has_unclosed_think(prompt_text: str) -> bool:
    """Return True if prompt ends inside an unclosed <think> block (e.g. Qwen3.5 thinking mode)."""
    low = prompt_text.lower()
    open_idx = low.rfind("<think>")
    if open_idx == -1:
        return False
    close_idx = low.rfind("</think>")
    return close_idx < open_idx


def _format_hf_prompt(tokenizer, user_prompt: str) -> str:
    text, _ = _format_hf_prompt_with_meta(tokenizer, user_prompt)
    return text


def _hf_should_add_special_tokens(
    tokenizer, formatted_text: str, used_chat_template: bool
) -> bool:
    """Avoid double-BOS when apply_chat_template already emits bos_token."""
    if not used_chat_template:
        return True
    bos_tok = getattr(tokenizer, "bos_token", None)
    if bos_tok and formatted_text.startswith(bos_tok):
        return False
    return True


def _sequence_stop_ids(tokenizer, is_chatml: bool) -> set[int]:
    stops: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            stops.add(tokenizer.eos_token_id)
        else:
            stops.update(int(x) for x in tokenizer.eos_token_id)
    if is_chatml:
        stops.add(_resolve_special_id(tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID))
        stops.add(_resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID))
    return stops


def _supports_quad_projection(model) -> bool:
    """True when the model's _project_logits_from_emb accepts a q_emb argument.

    Quad-RBF models MUST project with the quad hidden state (the c_det * <q, w^2>
    term); a quad model whose projection lacks the q_emb parameter cannot use the
    hidden path at all (plain projection would drop the quad term and produce
    wrong logits), so it falls back to the logits branches.
    """
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "q_emb" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _supports_normed_h_projection(model) -> bool:
    """True when the model's _project_logits_from_emb accepts a normed_h argument."""
    proj = getattr(model, "_project_logits_from_emb", None)
    if not callable(proj):
        return False
    try:
        return "normed_h" in inspect.signature(proj).parameters
    except (TypeError, ValueError):
        return False


def _resolve_autocast_ctx(
    autocast_ctx,
    device: torch.device,
    compute_dtype: Optional[torch.dtype],
):
    """Build a CUDA autocast factory from compute_dtype when caller left autocast_ctx unset."""
    if autocast_ctx is not None and autocast_ctx is not nullcontext:
        return autocast_ctx
    if device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16):
        return lambda: torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
    return nullcontext


def _prepare_model_for_inference(model: torch.nn.Module) -> None:
    """Finalize an inference-loaded checkpoint: fold HadaSmooth offline once and
    disable training-only Engram frequency masking / running-EMA updates."""
    raw = model
    while hasattr(raw, "_orig_mod") or hasattr(raw, "module"):
        if hasattr(raw, "_orig_mod"):
            raw = raw._orig_mod
        elif hasattr(raw, "module"):
            raw = raw.module
        else:
            break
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


@torch.no_grad()
def _loopcd_adaptive_effective(model, num_loops: Optional[int], loopcd_mode: str, loopcd_adaptive: bool) -> bool:
    """Whether cosine-gated adaptive LoopCD can actually run for this model.

    The gated contrast is applied eval-side on the generation path only in the
    supports_final_hidden branches (return_final_hidden + _project_logits_from_emb)
    with loopcd_mode='logits'. Quad-RBF v4 flagships are supported when their
    projection accepts q_emb: the final_quad_hidden state is threaded into
    _project_logits_from_emb so the quad term is not dropped. Models without the
    hidden path (or quad models without q_emb projection support) fall back to
    fixed-alpha LoopCD and must log effective=False.
    """
    if not loopcd_adaptive or loopcd_mode != "logits" or num_loops is None:
        return False
    forward = getattr(model, "forward", None)
    if forward is None:
        return False
    try:
        fwd_params = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return False
    quad_head = bool(getattr(model, "use_quad_rbf_head", False))
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    supports_final_hidden = (
        ("return_logits" in fwd_params)
        and ("return_final_hidden" in fwd_params)
        and callable(getattr(model, "_project_logits_from_emb", None))
        and (not quad_head or _supports_quad_projection(model))
        and (not has_shortlist)
    )
    return bool(supports_final_hidden and "loopcd_mode" in fwd_params)


def _resolve_early_loopcd_pair(out, early_loop_eff: int, want_quad: bool):
    """Return `(early_hidden, early_quad)` for the eval-side LoopCD logits contrast.

    The model exports `loopcd_early_hidden` but not its quad pair; when per-loop exit
    hiddens were requested, `exit_hiddens[r]` / `exit_quad_hiddens[r]` at the clamped
    early loop r are the same tensors the model uses internally for its own logits-mode
    contrast, so the eval-side early projection can include the Quad-RBF q_emb term
    instead of silently dropping it. Falls back to the plain early hidden when exit
    hiddens are unavailable.
    """
    early_hidden = getattr(out, "loopcd_early_hidden", None)
    early_quad = getattr(out, "loopcd_early_quad", None) if want_quad else None
    if want_quad and early_quad is None:
        exit_h = getattr(out, "exit_hiddens", None)
        exit_q = getattr(out, "exit_quad_hiddens", None)
        if exit_h and exit_q and len(exit_q) == len(exit_h) and len(exit_h) >= 2:
            r_eff = min(max(int(early_loop_eff) - 1, 0), len(exit_h) - 2)
            if 0 <= r_eff < len(exit_h):
                early_hidden = exit_h[r_eff]
                early_quad = exit_q[r_eff]
    return early_hidden, early_quad


def _generate_custom_exact_batch(
    model: torch.nn.Module,
    tokenizer,
    prompt_id_list: list[list[int]],
    max_new_tokens: int,
    max_think_tokens: int,
    max_seq_len: int,
    num_loops: Optional[int],
    device: torch.device,
    autocast_ctx,
    *,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 50,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_range: int = 256,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    think_loop_breaker: bool = False,
    think_loop_window: int = 24,
    think_loop_threshold: float = 0.55,
    think_loop_streak: int = 3,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    allow_left_pad: bool = False,
    cudagraph_decode: bool = True,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
    compute_dtype: Optional[torch.dtype] = None,
    collect_meta: bool = False,
):
    """Exact greedy generation for a batch of prompts sharing the same token length.

    No attention_mask is required in `model.py`, so grouping by exact prompt length avoids
    any padding distortion before each sequence reaches its own EOS token.
    When `allow_left_pad=True` AND the model forward accepts `attention_mask`, mixed-length
    batches are instead left-padded to the longest prompt with the mask threaded through
    prefill and every cached decode step (position ids come from the mask cumsum, so
    padded rows decode bit-identically to solo exact-length runs).
    Enforces `max_think_tokens`: if a sequence opens `<think>` and does not emit `</think>`
    within `max_think_tokens` tokens, forces `</think>\\n` so it can produce a final answer.
    """
    bsz = len(prompt_id_list)
    if bsz == 0:
        return ([], []) if collect_meta else []
    prompt_len = max(len(p) for p in prompt_id_list)
    avail = max(1, max_seq_len - prompt_len)
    steps = min(max_new_tokens, avail)

    stop_ids = _sequence_stop_ids(tokenizer, is_chatml=True)
    pad_id = _resolve_special_id(tokenizer, "<|endoftext|>", QWEN_EOT_TOKEN_ID)
    think_close_ids = tokenizer.encode("</think>\n", add_special_tokens=False)
    # Memoize per-token '>' presence so the hot decode loop skips tokenizer.decode
    # on tokens that cannot complete a `<think>` or `</think>` tag.
    think_tag_trigger_cache: dict[int, bool] = {}
    for _seed_tag in ("<think>", "</think>", "</think>\n"):
        for _tid in tokenizer.encode(_seed_tag, add_special_tokens=False):
            think_tag_trigger_cache[int(_tid)] = True
    for _tid in think_close_ids:
        think_tag_trigger_cache[int(_tid)] = True

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    hit_stop = [False] * bsz
    forced_close = [False] * bsz
    in_think = [False] * bsz
    think_tokens = [0] * bsz
    last_think_event_pos = [0] * bsz
    pending_force: list[list[int]] = [[] for _ in range(bsz)]

    import inspect

    fwd_params = inspect.signature(model.forward).parameters
    supports_kv_cache = ("use_cache" in fwd_params) and ("past_key_values" in fwd_params)
    supports_attn_mask = "attention_mask" in fwd_params
    left_pad = any(len(p) != prompt_len for p in prompt_id_list)
    if left_pad and not (allow_left_pad and supports_attn_mask):
        raise ValueError(
            "mixed-length prompt batches require allow_left_pad=True AND a model "
            "forward that accepts attention_mask"
        )
    if left_pad:
        # Left-pad shorter rows so every row's last real token sits at position -1;
        # the mask is threaded through prefill and every cached decode step (the
        # model derives position ids from the mask cumsum, so padded rows decode
        # bit-identically to solo exact-length runs).
        seq = torch.tensor(
            [[pad_id] * (prompt_len - len(p)) + list(p) for p in prompt_id_list],
            dtype=torch.long,
            device=device,
        )
        attn_mask: Optional[torch.Tensor] = torch.tensor(
            [[0] * (prompt_len - len(p)) + [1] * len(p) for p in prompt_id_list],
            dtype=torch.long,
            device=device,
        )
    else:
        seq = torch.tensor(prompt_id_list, dtype=torch.long, device=device)
        attn_mask = None
    # Quad-RBF models are included when their projection accepts q_emb:
    # final_quad_hidden is then threaded into _project_logits_from_emb at the
    # projection sites below (a quad model without q_emb support stays on the
    # logits branches so the quad term is never silently dropped).
    quad_head = bool(getattr(model, "use_quad_rbf_head", False))
    quad_proj_ok = _supports_quad_projection(model)
    has_shortlist = getattr(model, "head_shortlist", None) is not None
    _proj_fn = getattr(model, "_project_logits_from_emb", None)
    _shortlist_proj_ok = (
        (not has_shortlist)
        or (
            "final_normed_hidden" in getattr(ModelOutput, "__dataclass_fields__", {})
            and _supports_normed_h_projection(model)
            and loopcd_mode == "none"
            and not loopcd_adaptive
        )
    )
    supports_final_hidden = (
        ("return_logits" in fwd_params)
        and ("return_final_hidden" in fwd_params)
        and callable(_proj_fn)
        and ((not quad_head) or quad_proj_ok)
        and _shortlist_proj_ok
    )
    use_tier0_sampler = (
        float(temperature) > 0.0
        or float(repetition_penalty) != 1.0
        or float(dry_multiplier) > 0.0
        or float(xtc_probability) > 0.0
        or (0.0 < float(min_p) < 1.0)
    )
    loop_breakers = (
        [
            ThinkLoopBreaker(
                window=think_loop_window,
                repeat_threshold=think_loop_threshold,
                streak_limit=think_loop_streak,
            )
            for _ in range(bsz)
        ]
        if think_loop_breaker
        else None
    )
    supports_loopcd = ("loopcd_mode" in fwd_params) and (num_loops is not None)
    if loopcd_adaptive and loopcd_mode != "logits":
        raise ValueError(
            "loopcd_adaptive in eval_reasoning generation supports loopcd_mode='logits' "
            "(cosine-gated alpha on the eval-side logits contrast); for gated "
            "hidden_ortho scoring use eval_mc.py --loopcd-adaptive"
        )
    anchor = loopcd_anchor
    if anchor == "auto":
        anchor = "mid" if loopcd_adaptive else "fixed"
    early_loop_eff = eval_probes.resolve_early_loop(loopcd_early_loop, num_loops, anchor)
    loopcd_kwargs: dict[str, Any] = {}
    if supports_loopcd and loopcd_mode != "none":
        loopcd_kwargs = {
            "loopcd_mode": loopcd_mode,
            "loopcd_early_loop": int(early_loop_eff),
            "loopcd_alpha": float(loopcd_alpha),
            "loopcd_beta": float(loopcd_beta),
            # generation path: plausibility truncation to -inf is safe here
            "loopcd_mask_plausibility": True,
        }
    # Model exports `loopcd_early_quad` directly alongside `loopcd_early_hidden` in
    # logits mode, so requesting `return_exit_hiddens=True` (which would project all
    # R exits through the coda) is unnecessary.
    want_early_quad = (
        bool(loopcd_kwargs)
        and loopcd_kwargs.get("loopcd_mode") == "logits"
        and quad_head
        and quad_proj_ok
    )
    if loopcd_adaptive and not _loopcd_adaptive_effective(
        model, num_loops, loopcd_mode, loopcd_adaptive
    ):
        warnings.warn(
            "loopcd_adaptive is not effective for this model on the generation path "
            "(needs return_final_hidden + _project_logits_from_emb and "
            "loopcd_mode='logits'); falling back to "
            "fixed-alpha LoopCD",
            RuntimeWarning,
            stacklevel=2,
        )
    eff_autocast_ctx = _resolve_autocast_ctx(autocast_ctx, device, compute_dtype)
    active_runner: Optional[CUDAGraphDecodeRunner] = None
    if supports_kv_cache and supports_final_hidden:
        if decode_runner is not None and decode_runner.compatible:
            active_runner = decode_runner
        elif (
            decode_runner is None
            and cudagraph_decode
            and device.type == "cuda"
            and CUDAGraphDecodeRunner.is_model_compatible(model)
        ):
            active_runner = CUDAGraphDecodeRunner(
                model,
                enabled=True,
                dtype=compute_dtype,
                device=device,
                max_seq_len=max_seq_len,
            )

    past_key_values = (
        LoopedKVCache(max_seq_len=max_seq_len)
        if (supports_kv_cache and active_runner is None)
        else None
    )
    step_input = seq
    step_attn_kw: dict[str, Any] = (
        {"attention_mask": attn_mask} if attn_mask is not None else {}
    )
    step_valid_mask: Optional[torch.Tensor] = None

    # When active_runner is used, it manages its own cache_enabled=False autocast
    # inside capture/replay so cached weight casts never conflict with CUDA graphs.
    # Otherwise enter autocast once around the whole eager decode loop.
    loop_ctx = nullcontext() if active_runner is not None else eff_autocast_ctx()
    with loop_ctx:
        for step_idx in range(steps):
            if all(finished):
                break
            if active_runner is not None:
                if step_idx == 0:
                    step_out = active_runner.prefill(
                        seq,
                        max_new_tokens=steps,
                        num_loops=num_loops,
                        attention_mask=attn_mask,
                        dtype=compute_dtype,
                        loopcd_mode=(loopcd_mode if supports_loopcd else "none"),
                        loopcd_early_loop=int(early_loop_eff),
                        loopcd_alpha=float(loopcd_alpha),
                        loopcd_beta=float(loopcd_beta),
                        loopcd_mask_plausibility=True,
                        return_loopcd_early=bool(loopcd_adaptive and loopcd_mode == "logits"),
                    )
                else:
                    step_out = active_runner.decode_step(
                        step_input,
                        valid_mask=(step_valid_mask if left_pad else None),
                    )
                next_logits = step_out.logits
                if (
                    loopcd_adaptive
                    and step_out.early_logits is not None
                    and step_out.final_hidden is not None
                    and step_out.early_hidden is not None
                ):
                    next_logits = eval_probes.apply_loopcd_logits_gated(
                        next_logits,
                        step_out.early_logits,
                        step_out.final_hidden,
                        step_out.early_hidden,
                        alpha0=loopcd_alpha,
                        tau=loopcd_tau,
                        beta=loopcd_beta,
                        for_sampling=True,
                    )
            elif supports_kv_cache and supports_final_hidden:
                out = model(
                    step_input,
                    num_loops=num_loops,
                    return_logits=False,
                    return_final_hidden=True,
                    past_key_values=past_key_values,
                    use_cache=True,
                    **loopcd_kwargs,
                    **step_attn_kw,
                )
                past_key_values = getattr(out, "past_key_values", past_key_values)
                quad_last = getattr(out, "final_quad_hidden", None)
                if quad_last is not None and not quad_proj_ok:
                    quad_last = None
                normed_last = getattr(out, "final_normed_hidden", None) if has_shortlist else None
                if has_shortlist and normed_last is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                next_logits = model._project_logits_from_emb(
                    out.final_hidden[:, -1:, :],
                    quad_last[:, -1:, :] if quad_last is not None else None,
                    **({"normed_h": normed_last[:, -1:, :]} if normed_last is not None else {}),
                ).squeeze(1)
                early_hidden, early_quad = _resolve_early_loopcd_pair(
                    out, early_loop_eff, want_early_quad
                )
                if early_hidden is not None:
                    early_logits = model._project_logits_from_emb(
                        early_hidden[:, -1:, :],
                        early_quad[:, -1:, :] if early_quad is not None else None,
                    ).squeeze(1)
                    if loopcd_adaptive:
                        # cosine-gated per-token alpha on the eval-side logits contrast
                        next_logits = eval_probes.apply_loopcd_logits_gated(
                            next_logits,
                            early_logits,
                            out.final_hidden[:, -1:, :],
                            early_hidden[:, -1:, :],
                            alpha0=loopcd_alpha,
                            tau=loopcd_tau,
                            beta=loopcd_beta,
                            for_sampling=True,
                        )
                    else:
                        next_logits = apply_loopcd_logits(
                            next_logits,
                            early_logits,
                            alpha=loopcd_alpha,
                            beta=loopcd_beta,
                            for_sampling=True,
                        )
            elif supports_kv_cache:
                out = model(
                    step_input,
                    num_loops=num_loops,
                    past_key_values=past_key_values,
                    use_cache=True,
                    **loopcd_kwargs,
                    **step_attn_kw,
                )
                past_key_values = getattr(out, "past_key_values", past_key_values)
                next_logits = out.logits[:, -1, :]
            elif supports_final_hidden:
                out = model(
                    seq,
                    num_loops=num_loops,
                    return_logits=False,
                    return_final_hidden=True,
                    **loopcd_kwargs,
                    **step_attn_kw,
                )
                quad_last = getattr(out, "final_quad_hidden", None)
                if quad_last is not None and not quad_proj_ok:
                    quad_last = None
                normed_last = getattr(out, "final_normed_hidden", None) if has_shortlist else None
                if has_shortlist and normed_last is None:
                    raise RuntimeError(
                        "TieredQuadHead (head_shortlist) requires ModelOutput.final_normed_hidden"
                    )
                next_logits = model._project_logits_from_emb(
                    out.final_hidden[:, -1:, :],
                    quad_last[:, -1:, :] if quad_last is not None else None,
                    **({"normed_h": normed_last[:, -1:, :]} if normed_last is not None else {}),
                ).squeeze(1)
                early_hidden, early_quad = _resolve_early_loopcd_pair(
                    out, early_loop_eff, want_early_quad
                )
                if early_hidden is not None:
                    early_logits = model._project_logits_from_emb(
                        early_hidden[:, -1:, :],
                        early_quad[:, -1:, :] if early_quad is not None else None,
                    ).squeeze(1)
                    if loopcd_adaptive:
                        # cosine-gated per-token alpha on the eval-side logits contrast
                        next_logits = eval_probes.apply_loopcd_logits_gated(
                            next_logits,
                            early_logits,
                            out.final_hidden[:, -1:, :],
                            early_hidden[:, -1:, :],
                            alpha0=loopcd_alpha,
                            tau=loopcd_tau,
                            beta=loopcd_beta,
                            for_sampling=True,
                        )
                    else:
                        next_logits = apply_loopcd_logits(
                            next_logits,
                            early_logits,
                            alpha=loopcd_alpha,
                            beta=loopcd_beta,
                            for_sampling=True,
                        )
            else:
                out = model(seq, num_loops=num_loops, **loopcd_kwargs, **step_attn_kw)
                next_logits = out.logits[:, -1, :]
            if use_tier0_sampler:
                # One batched sampler call per step: per-row filters run on-device and
                # the whole batch syncs to host once, instead of one .item() D2H sync
                # per row per step in the per-row sample_next_token loop. Greedy
                # (temperature <= 0) results are bit-identical to the per-row calls.
                active_rows = [i for i in range(bsz) if not finished[i]]
                next_ids = [pad_id] * bsz
                if active_rows:
                    sampled_ids = sample_next_token_batch(
                        next_logits[active_rows],
                        generated_ids_batch=[generated[i] for i in active_rows],
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        dry_multiplier=dry_multiplier,
                        dry_base=dry_base,
                        dry_allowed_length=dry_allowed_length,
                        dry_range=dry_range,
                        xtc_probability=xtc_probability,
                        xtc_threshold=xtc_threshold,
                        in_think_batch=[in_think[i] for i in active_rows],
                    )
                    for i, tok in zip(active_rows, sampled_ids):
                        next_ids[i] = tok
            else:
                # Greedy path: a single batch-wide argmax + .tolist() per step (already
                # one sync per step, not per token).
                next_ids = next_logits.argmax(dim=-1).tolist()

            append_col: list[int] = []
            mask_col: list[int] = []
            for i in range(bsz):
                if finished[i]:
                    append_col.append(pad_id)
                    mask_col.append(0)
                    continue

                from_pending = bool(pending_force[i])
                if from_pending:
                    tok = pending_force[i].pop(0)
                else:
                    tok = int(next_ids[i])

                if tok in stop_ids:
                    finished[i] = True
                    hit_stop[i] = True
                    append_col.append(tok)
                    mask_col.append(1)
                    continue

                generated[i].append(tok)
                append_col.append(tok)
                mask_col.append(1)

                if from_pending:
                    # Advance event marker past forced </think>\n tokens so prior tags are not re-matched.
                    last_think_event_pos[i] = len(generated[i])
                    continue

                # Track <think>...</think> state lazily: only decode the recent suffix when
                # the newly generated token can actually complete a `<think>` / `</think>` tag.
                if max_think_tokens > 0 or loop_breakers is not None:
                    may_close_tag = think_tag_trigger_cache.get(tok)
                    if may_close_tag is None:
                        piece = tokenizer.decode([tok], skip_special_tokens=False)
                        may_close_tag = ">" in piece
                        think_tag_trigger_cache[tok] = may_close_tag
                    tail_low = ""
                    if may_close_tag:
                        tail_start = max(last_think_event_pos[i], len(generated[i]) - 6)
                        tail_text = tokenizer.decode(
                            generated[i][tail_start:], skip_special_tokens=False
                        )
                        tail_low = tail_text.lower()
                    if not in_think[i]:
                        if may_close_tag and "<think>" in tail_low:
                            in_think[i] = True
                            last_think_event_pos[i] = len(generated[i])
                            if max_think_tokens > 0 and think_tokens[i] >= max_think_tokens:
                                in_think[i] = False
                                if think_close_ids:
                                    forced_close[i] = True
                                    pending_force[i].extend(think_close_ids)
                    else:
                        if may_close_tag and "</think>" in tail_low:
                            in_think[i] = False
                            last_think_event_pos[i] = len(generated[i])
                            if loop_breakers is not None:
                                loop_breakers[i].reset()
                        else:
                            think_tokens[i] += 1
                            tripped_breaker = (
                                loop_breakers is not None
                                and loop_breakers[i].update(tok, in_think=True)
                            )
                            budget_hit = max_think_tokens > 0 and think_tokens[i] >= max_think_tokens
                            if budget_hit or tripped_breaker:
                                in_think[i] = False
                                last_think_event_pos[i] = len(generated[i])
                                if loop_breakers is not None:
                                    loop_breakers[i].reset()
                                if think_close_ids:
                                    forced_close[i] = True
                                    pending_force[i].extend(think_close_ids)

            next_col = torch.tensor(append_col, dtype=torch.long, device=device).unsqueeze(1)
            if active_runner is not None:
                if left_pad:
                    step_valid_mask = torch.tensor(
                        mask_col, dtype=torch.bool, device=device
                    ).unsqueeze(1)
                step_input = next_col
            else:
                if attn_mask is not None:
                    # Grow the mask with one column for the token just fed: 1 for rows
                    # that were active, 0 for finished rows (their input is pad_id).
                    attn_mask = torch.cat(
                        [
                            attn_mask,
                            torch.tensor(mask_col, dtype=torch.long, device=device).unsqueeze(1),
                        ],
                        dim=1,
                    )
                    step_attn_kw = {"attention_mask": attn_mask}
                if supports_kv_cache and past_key_values is not None:
                    step_input = next_col
                else:
                    seq = torch.cat([seq, next_col], dim=1)
                    step_input = seq

    texts = [tokenizer.decode(ids, skip_special_tokens=False) for ids in generated]
    if not collect_meta:
        return texts
    metas = [
        {
            "forced_close": bool(forced_close[i]),
            "hit_stop": bool(hit_stop[i]),
            "gen_len": int(len(generated[i])),
        }
        for i in range(bsz)
    ]
    return texts, metas


@torch.no_grad()
def generate_custom(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    max_think_tokens: int,
    max_seq_len: int,
    num_loops: Optional[int],
    batch_size: int,
    device: torch.device,
    autocast_ctx,
    *,
    loopcd_mode: str = "none",
    loopcd_early_loop: int = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 50,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_range: int = 256,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    think_loop_breaker: bool = False,
    think_loop_window: int = 24,
    think_loop_threshold: float = 0.55,
    think_loop_streak: int = 3,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    length_bin_tokens: int = 256,
    cudagraph_decode: bool = True,
    decode_runner: Optional[CUDAGraphDecodeRunner] = None,
    compute_dtype: Optional[torch.dtype] = None,
    collect_meta: bool = False,
):
    """Generate completions for custom 50M models with length-binned batching."""
    # Truncate only the user prompt body if prompt alone leaves no room for output,
    # preserving ChatML header/assistant turn boundaries.
    max_prompt_len = max(1, max_seq_len - min(max_new_tokens, max_seq_len // 2))
    encoded = [
        _format_and_truncate_chatml_prompt(
            tokenizer, p, max_prompt_len, warn_prefix="[eval_reasoning]"
        )
        for p in prompts
    ]

    outputs = [""] * len(prompts)
    meta_out: list[dict[str, Any]] = [
        {"forced_close": False, "hit_stop": False, "gen_len": 0}
        for _ in prompts
    ]
    bs = max(1, batch_size)
    import inspect

    supports_attn_mask = "attention_mask" in inspect.signature(model.forward).parameters
    chunks: list[tuple[list[list[int]], list[int]]] = []
    if supports_attn_mask:
        # Length-binned batching: sort by length and fill batches up to `bs` rows while
        # the length spread stays within `length_bin_tokens`; shorter rows are
        # left-padded with the mask threaded through decode (bit-identical to solo
        # runs). This avoids one tiny exact-length batch per distinct prompt length
        # (launch-bound B=1..3 batches) at the cost of bounded one-time prefill padding.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        groups: list[list[int]] = []
        cur: list[int] = []
        for i in order:
            if cur and (
                len(cur) >= bs
                or len(encoded[i]) - len(encoded[cur[0]]) > int(length_bin_tokens)
            ):
                groups.append(cur)
                cur = []
            cur.append(i)
        if cur:
            groups.append(cur)
        for g in groups:
            chunks.append(([encoded[i] for i in g], g))
    else:
        # Legacy exact-length bucketing for models without attention_mask support.
        buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        for idx, ids in enumerate(encoded):
            buckets[len(ids)].append((idx, ids))
        for length in sorted(buckets.keys()):
            group = buckets[length]
            for start in range(0, len(group), bs):
                chunk = group[start : start + bs]
                chunks.append(([c[1] for c in chunk], [c[0] for c in chunk]))

    eff_autocast_ctx = _resolve_autocast_ctx(autocast_ctx, device, compute_dtype)
    shared_runner = decode_runner
    if (
        shared_runner is None
        and cudagraph_decode
        and device.type == "cuda"
        and CUDAGraphDecodeRunner.is_model_compatible(model)
    ):
        shared_runner = CUDAGraphDecodeRunner(
            model,
            enabled=True,
            dtype=compute_dtype,
            device=device,
            max_seq_len=max_seq_len,
        )

    for chunk_ids, chunk_idxs in chunks:
        gen_res = _generate_custom_exact_batch(
            model=model,
            tokenizer=tokenizer,
            prompt_id_list=chunk_ids,
            max_new_tokens=max_new_tokens,
            max_think_tokens=max_think_tokens,
            max_seq_len=max_seq_len,
            num_loops=num_loops,
            device=device,
            autocast_ctx=eff_autocast_ctx,
            loopcd_mode=loopcd_mode,
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_range=dry_range,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            think_loop_breaker=think_loop_breaker,
            think_loop_window=think_loop_window,
            think_loop_threshold=think_loop_threshold,
            think_loop_streak=think_loop_streak,
            loopcd_adaptive=loopcd_adaptive,
            loopcd_tau=loopcd_tau,
            loopcd_anchor=loopcd_anchor,
            allow_left_pad=supports_attn_mask,
            cudagraph_decode=cudagraph_decode,
            decode_runner=shared_runner,
            compute_dtype=compute_dtype,
            collect_meta=bool(collect_meta),
        )
        if collect_meta:
            texts, chunk_metas = gen_res
        else:
            texts, chunk_metas = gen_res, None
        for pos, (idx, txt) in enumerate(zip(chunk_idxs, texts)):
            outputs[idx] = txt
            if chunk_metas is not None:
                meta_out[idx] = dict(chunk_metas[pos])
    if collect_meta:
        return outputs, meta_out
    return outputs


def _hf_stop_token_ids(model, tokenizer) -> set[int]:
    stops: set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if src is None:
            continue
        if isinstance(src, int):
            stops.add(src)
        elif isinstance(src, (list, tuple, set)):
            stops.update(int(x) for x in src if x is not None)
    return stops


def _trim_hf_generated_row(
    row_ids: list[int],
    stop_ids: set[int],
    pad_token_id: Optional[int],
) -> tuple[list[int], bool]:
    """Truncate a batched HF generation row at the first stop or pad token ID.

    Returns `(trimmed_ids, hit_stop)` so batched right-padding (e.g. Gemma-3 `<pad>`
    tokens distinct from `<eos>`/`<end_of_turn>`) never leaks into decoded outputs or
    Phase-2 token-ID continuations.
    """
    trimmed: list[int] = []
    hit_stop = False
    for tid in row_ids:
        if tid in stop_ids or (pad_token_id is not None and tid == pad_token_id):
            hit_stop = True
            break
        trimmed.append(tid)
    return trimmed, hit_stop


def _decode_hf_trimmed_rows(
    tokenizer,
    token_rows: list[list[int]],
) -> list[str]:
    """Decode trimmed HF token rows preserving `<think>` tags while stripping trailing pad strings."""
    decoded = tokenizer.batch_decode(token_rows, skip_special_tokens=False)
    pad_tok = getattr(tokenizer, "pad_token", None)
    if isinstance(pad_tok, str) and pad_tok:
        cleaned: list[str] = []
        for txt in decoded:
            while txt.endswith(pad_tok):
                txt = txt[: -len(pad_tok)]
            cleaned.append(txt)
        return cleaned
    return decoded


@torch.no_grad()
def _hf_supports_min_p(model) -> bool:
    """True when the model's generation config accepts min_p (transformers >= 4.41)."""
    gen_cfg = getattr(model, "generation_config", None)
    return gen_cfg is not None and hasattr(gen_cfg, "min_p")


def generate_hf(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    enable_thinking: Optional[bool] = None,
    max_think_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    min_p: float = 0.0,
    collect_meta: bool = False,
):
    """Batched greedy generation for HuggingFace AutoModelForCausalLM baselines.

    `temperature > 0` switches both generate phases to sampling
    (do_sample=True with temperature/top_p, plus top_k / repetition_penalty /
    min_p when set and supported); the default temperature=0.0 keeps the legacy
    greedy behavior byte-identical.

    When `max_think_tokens > 0` and `< max_new_tokens`, runs a two-phase generate:
    Phase 1 generates up to `phase1_max = min(max_new_tokens, max_think_tokens)` total
    tokens (exact for prompts that open `<think>` in the chat template such as Qwen3.5,
    and an upper bound when a model opens `<think>` late inside Phase 1, since batched
    `model.generate` shares a uniform Phase-1 cap across the batch). Any unfinished
    sequence still inside an unclosed `<think>` block has `</think>\\n` token IDs
    concatenated directly onto its Phase-1 token IDs (avoiding string re-tokenization
    BPE boundary skew) before Phase 2 generates the remaining `phase2_max` answer tokens;
    unfinished sequences that already closed (or never opened) `<think>` seamlessly
    continue from their exact Phase-1 token IDs.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    resolved_thinking = _resolve_enable_thinking(tokenizer, enable_thinking)
    stop_ids = _hf_stop_token_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id
    use_two_phase = max_think_tokens > 0 and max_think_tokens < max_new_tokens
    phase1_max = min(max_new_tokens, max_think_tokens) if use_two_phase else max_new_tokens
    phase2_max = max_new_tokens - phase1_max if use_two_phase else 0
    close_tag_str = "</think>\n"
    close_tag_ids = tokenizer.encode(close_tag_str, add_special_tokens=False) if use_two_phase else []

    formatted_meta = [
        _format_hf_prompt_with_meta(tokenizer, p, enable_thinking=resolved_thinking)
        for p in prompts
    ]
    outputs: list[str] = []
    metas: list[dict[str, Any]] = []
    bs = max(1, batch_size)
    for start in range(0, len(formatted_meta), bs):
        batch_pairs = formatted_meta[start : start + bs]
        batch_texts = [t for t, _ in batch_pairs]
        unclosed_think = [_prompt_has_unclosed_think(t) for t in batch_texts]
        add_special = any(
            _hf_should_add_special_tokens(tokenizer, t, used)
            for t, used in batch_pairs
        )
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=add_special,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]

        gen_kwargs: dict[str, Any] = {}
        if float(temperature) > 0.0:
            gen_kwargs = {
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
            }
            if int(top_k) > 0:
                gen_kwargs["top_k"] = int(top_k)
            if float(repetition_penalty) != 1.0:
                gen_kwargs["repetition_penalty"] = float(repetition_penalty)
            if float(min_p) > 0.0 and _hf_supports_min_p(model):
                gen_kwargs["min_p"] = float(min_p)
        else:
            gen_kwargs = {"do_sample": False}
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=phase1_max,
            pad_token_id=pad_id,
            **gen_kwargs,
        )
        new_tokens = gen_ids[:, prompt_len:]
        trimmed_rows_1: list[list[int]] = []
        hit_stop_1: list[bool] = []
        for i in range(new_tokens.shape[0]):
            t_ids, stopped = _trim_hf_generated_row(new_tokens[i].tolist(), stop_ids, pad_id)
            trimmed_rows_1.append(t_ids)
            hit_stop_1.append(stopped)
        # Keep special tokens during decode so <think>/</think> tags are preserved if present,
        # while stripping trailing pad/stop tokens from batched rows.
        decoded = _decode_hf_trimmed_rows(tokenizer, trimmed_rows_1)

        if not use_two_phase or new_tokens.shape[1] < phase1_max or phase2_max <= 0:
            for i, (txt, opened) in enumerate(zip(decoded, unclosed_think)):
                if opened and "</think>" not in txt.lower():
                    outputs.append("<think>\n" + txt)
                else:
                    outputs.append(txt)
                metas.append(
                    {
                        "forced_close": False,
                        "hit_stop": bool(hit_stop_1[i]),
                        "gen_len": int(len(trimmed_rows_1[i])),
                    }
                )
            continue

        # Phase 2: continue unfinished items using exact token-ID concatenation
        # (prompt_ids_i + gen1_ids_i [+ close_tag_ids]) to avoid BPE boundary corruption.
        batch_out: list[str] = [""] * len(batch_pairs)
        batch_meta: list[dict[str, Any]] = [
            {"forced_close": False, "hit_stop": False, "gen_len": 0}
            for _ in batch_pairs
        ]
        cont_indices: list[int] = []
        cont_id_seqs: list[list[int]] = []
        cont_prefixes: list[str] = []
        cont_forced: list[bool] = []
        cont_gen_lens: list[int] = []

        input_ids_cpu = input_ids.tolist()
        attn_mask_cpu = attention_mask.tolist()

        for i, (txt1, opened, gen1_ids, stopped_id) in enumerate(
            zip(decoded, unclosed_think, trimmed_rows_1, hit_stop_1)
        ):
            hit_stop = stopped_id or any(tok in txt1 for tok in SPECIAL_END_TOKENS)
            if hit_stop:
                if opened and "</think>" not in txt1.lower():
                    batch_out[i] = "<think>\n" + txt1
                else:
                    batch_out[i] = txt1
                batch_meta[i] = {
                    "forced_close": False,
                    "hit_stop": True,
                    "gen_len": int(len(gen1_ids)),
                }
                continue

            prompt_ids_i = [
                tid for tid, m in zip(input_ids_cpu[i], attn_mask_cpu[i]) if m != 0
            ]
            full_think_state = ("<think>\n" + txt1) if opened else txt1
            still_thinking = _prompt_has_unclosed_think(full_think_state)
            if still_thinking:
                cont_id_seqs.append(prompt_ids_i + gen1_ids + close_tag_ids)
                cont_prefixes.append(
                    ("<think>\n" if opened else "") + txt1 + close_tag_str
                )
                cont_forced.append(True)
                cont_gen_lens.append(len(gen1_ids) + len(close_tag_ids))
            else:
                cont_id_seqs.append(prompt_ids_i + gen1_ids)
                cont_prefixes.append(txt1)
                cont_forced.append(False)
                cont_gen_lens.append(len(gen1_ids))
            cont_indices.append(i)

        if cont_indices:
            max_len_2 = max(len(seq_ids) for seq_ids in cont_id_seqs)
            pad_fill_2 = int(pad_id) if pad_id is not None else 0
            padded_ids_2 = [
                [pad_fill_2] * (max_len_2 - len(seq_ids)) + seq_ids
                for seq_ids in cont_id_seqs
            ]
            attn_mask_2 = [
                [0] * (max_len_2 - len(seq_ids)) + [1] * len(seq_ids)
                for seq_ids in cont_id_seqs
            ]
            input_ids_2 = torch.tensor(padded_ids_2, dtype=torch.long, device=device)
            attention_mask_2 = torch.tensor(attn_mask_2, dtype=torch.long, device=device)
            prompt_len_2 = input_ids_2.shape[1]

            gen_ids_2 = model.generate(
                input_ids=input_ids_2,
                attention_mask=attention_mask_2,
                max_new_tokens=phase2_max,
                pad_token_id=pad_id,
                **gen_kwargs,
            )
            new_tokens_2 = gen_ids_2[:, prompt_len_2:]
            trimmed_pairs_2 = [
                _trim_hf_generated_row(new_tokens_2[j].tolist(), stop_ids, pad_id)
                for j in range(new_tokens_2.shape[0])
            ]
            trimmed_rows_2 = [p[0] for p in trimmed_pairs_2]
            decoded_2 = _decode_hf_trimmed_rows(tokenizer, trimmed_rows_2)
            for idx_local, prefix_txt, txt2, (ids2, stopped2), forced_flag, base_len in zip(
                cont_indices,
                cont_prefixes,
                decoded_2,
                trimmed_pairs_2,
                cont_forced,
                cont_gen_lens,
            ):
                batch_out[idx_local] = prefix_txt + txt2
                batch_meta[idx_local] = {
                    "forced_close": bool(forced_flag),
                    "hit_stop": bool(stopped2),
                    "gen_len": int(base_len + len(ids2)),
                }

        outputs.extend(batch_out)
        metas.extend(batch_meta)
    if collect_meta:
        return outputs, metas
    return outputs


# ---------------------------------------------------------------------------
# Evaluation loop & CLI
# ---------------------------------------------------------------------------


def _unpack_generation_output(out: Any) -> tuple[list[str], Optional[list[dict[str, Any]]]]:
    """Unpack generate_custom/generate_hf output: texts or (texts, row_meta)."""
    if (
        isinstance(out, tuple)
        and len(out) == 2
        and isinstance(out[0], list)
        and isinstance(out[1], list)
    ):
        return out[0], out[1]
    return out, None


def _row_meta_at(
    row_meta: Optional[list[dict[str, Any]]], idx: int
) -> dict[str, Any]:
    if row_meta is not None and 0 <= idx < len(row_meta) and isinstance(row_meta[idx], dict):
        return row_meta[idx]
    return {}


def score_task_outputs(
    task: str,
    items: list[ReasoningItem],
    raw_outputs: list[str],
    seconds: float,
    save_preds: bool = False,
    row_meta: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    correct = 0
    extracted_count = 0
    n_think_open = 0
    n_think_unclosed = 0
    n_forced_close = 0
    n_hit_stop = 0
    n_hit_stop_known = 0
    n_gen_len_known = 0
    gen_len_sum = 0
    preds: list[dict[str, Any]] = []
    for idx, (item, raw) in enumerate(zip(items, raw_outputs)):
        meta = _row_meta_at(row_meta, idx)
        forced_close = bool(meta.get("forced_close", False))
        hit_stop = meta.get("hit_stop")
        gen_len = meta.get("gen_len")
        opens, unclosed = think_block_counts(raw)
        row_opened = bool(opens) or forced_close
        # Harness-forced `</think>` closures are NOT model-closed think blocks:
        # exclude them from closed_think_rate and report forced_close_rate separately.
        row_unclosed = bool(unclosed) or forced_close
        n_think_open += 1 if row_opened else 0
        n_think_unclosed += 1 if row_unclosed else 0
        if forced_close:
            n_forced_close += 1
        if hit_stop is not None:
            n_hit_stop_known += 1
            if bool(hit_stop):
                n_hit_stop += 1
        if gen_len is not None:
            n_gen_len_known += 1
            gen_len_sum += int(gen_len)
        pred = extract_answer(task, raw, options=item.options)
        if pred is not None:
            extracted_count += 1
        ok = is_correct(task, pred, item.target)
        if ok:
            correct += 1
        if save_preds:
            preds.append(
                {
                    "task": task,
                    "idx": int(idx),
                    "id": item.item_id,
                    "gold": item.target,
                    "target": item.target,
                    "pred": pred,
                    "correct": bool(ok),
                    "raw": raw,
                    "forced_close": forced_close,
                    "hit_stop": (bool(hit_stop) if hit_stop is not None else None),
                    "gen_len": (int(gen_len) if gen_len is not None else None),
                }
            )
    n = len(items)
    res: dict[str, Any] = {
        "task": task,
        "n": n,
        "correct": correct,
        "acc": correct / max(1, n),
        "extract_rate": extracted_count / max(1, n),
        "extracted": extracted_count,
        # Fraction of think-opening responses CLOSED by the model itself (vacuous
        # 1.0 when no response opened one); harness-forced closures are excluded.
        "closed_think_rate": (
            (n_think_open - n_think_unclosed) / max(1, n_think_open)
            if n_think_open
            else 1.0
        ),
        "n_think_open": n_think_open,
        "n_think_unclosed": n_think_unclosed,
        "n_forced_close": n_forced_close,
        "forced_close_rate": (
            n_forced_close / max(1, n_think_open) if n_think_open else 0.0
        ),
        "n_hit_stop": n_hit_stop,
        "hit_stop_rate": (n_hit_stop / n_hit_stop_known) if n_hit_stop_known else 0.0,
        "mean_gen_len": (gen_len_sum / n_gen_len_known) if n_gen_len_known else 0.0,
        # Addendum (b): accuracy conditioned on successful extraction.
        "acc_given_extracted": (correct / extracted_count) if extracted_count > 0 else 0.0,
        "seconds": round(seconds, 2),
    }
    if save_preds:
        res["predictions"] = preds
    return res


def _mean_acc_given_extracted(task_results: list[dict[str, Any]]) -> Optional[float]:
    """Mean acc_given_extracted over tasks that extracted anything (P2-13).

    Tasks with extracted == 0 are EXCLUDED (their 0.0 would drag the mean down
    for a reason unrelated to answer quality); returns None when no task
    extracted anything.
    """
    aged = [
        float(r.get("acc_given_extracted", 0.0))
        for r in task_results
        if int(r.get("extracted", 0) or 0) > 0
    ]
    return (sum(aged) / len(aged)) if aged else None


def _canonical_numeric_key(value: Fraction) -> str:
    """Canonical key for an exact rational: 'num:<decimal>' when the decimal
    terminates, else 'frac:<p>/<q>'. Makes \\frac{1}{2}, 0.5 and 1/2 share a key.
    """
    if value.denominator == 1:
        return f"num:{value.numerator}"
    d = value.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1:
        # denominator only has factors 2 and 5 -> exact terminating decimal
        getcontext().prec = 60
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        s = format(dec.normalize(), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return f"num:{s}"
    return f"frac:{value.numerator}/{value.denominator}"


def _vote_key(task: str, pred: str) -> str:
    """Canonical vote-grouping key for an extracted answer (per-task normalization).

    math500 answers that parse as exact rationals (\\frac{a}{b}, a/b, plain
    decimals) canonicalize to one key, so equivalent forms like \\frac{1}{2},
    0.5 and 1/2 cluster together instead of splitting the vote.
    """
    if task in ("svamp", "gsm8k"):
        norm = normalize_number(pred)
        return norm if norm is not None else pred.strip()
    if task == "math500":
        try:
            frac = _parse_math_fraction(pred)
        except Exception:
            frac = None
        if frac is not None:
            return _canonical_numeric_key(frac)
        try:
            return "expr:" + normalize_math_expr(pred).lower()
        except Exception:
            return "expr:" + pred.strip().lower()
    return pred.strip().lower()


def _answers_equivalent(task: str, a: str, b: str) -> bool:
    """Task-aware equivalence between two extracted answers.

    Reuses the repo's own verifiers (math_answers_equal for math500,
    normalize_number for numeric tasks, letter match for mmlu_pro) so voting
    clusters mathematically equivalent answers instead of splitting on strings.
    """
    if task == "math500":
        return math_answers_equal(a, b)
    if task in ("svamp", "gsm8k"):
        na, nb = normalize_number(a), normalize_number(b)
        if na is not None and nb is not None:
            return na == nb
        return a.strip() == b.strip()
    if task == "mmlu_pro":
        pa = a.strip().strip("()").upper()
        pb = b.strip().strip("()").upper()
        return bool(pa) and pa == pb
    return a.strip().lower() == b.strip().lower()


def _rollout_hygiene_ok(raw: str) -> bool:
    """Hygiene gate for one sampled rollout: non-empty after strip_thinking (salvaging
    unclosed-think explicit answers, matching single-sample extraction) and no
    degenerate repetition loop."""
    if not (strip_thinking(raw) or strip_thinking(raw, salvage_unclosed=True)):
        return False
    try:
        from reasoning_tasks import detect_repetition_loop

        if detect_repetition_loop(raw):
            return False
    except ImportError:
        pass
    return True


def vote_sampled_answers(
    task: str,
    items: list[ReasoningItem],
    sampled_outputs: list[list[str]],
) -> list[dict[str, Any]]:
    """Majority-vote self-consistency over N sampled rollouts per item.

    `sampled_outputs[r][i]` is the raw generation of round r for item i. Rounds
    failing hygiene (empty after strip_thinking, or a degenerate repetition loop
    per reasoning_tasks.detect_repetition_loop) abstain for that item. Votes are
    clustered by task-aware answer equivalence (_answers_equivalent, reusing
    math_answers_equal / normalize_number), so equivalent forms like \\frac{1}{2},
    0.5 and 1/2 count as one answer. The winner is the largest cluster; ties
    break deterministically toward the cluster first seen in the earliest round.
    Items with no valid vote get pred=None (scored wrong, same as a single
    failed extraction).
    """
    if not sampled_outputs:
        raise ValueError("vote_sampled_answers requires at least one round")
    n_rounds = len(sampled_outputs)
    n_items = len(items)
    for r, round_outputs in enumerate(sampled_outputs):
        if len(round_outputs) != n_items:
            raise ValueError(
                f"round {r} has {len(round_outputs)} outputs for {n_items} items"
            )
    results: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        clusters: list[dict[str, Any]] = []  # {rep, count, first_seen}
        n_filtered = 0
        for r in range(n_rounds):
            raw = sampled_outputs[r][i]
            if not _rollout_hygiene_ok(raw):
                n_filtered += 1
                continue
            pred = extract_answer(task, raw, options=item.options)
            if pred is None:
                n_filtered += 1
                continue
            for cl in clusters:
                if _answers_equivalent(task, cl["rep"], pred):
                    cl["count"] += 1
                    break
            else:
                clusters.append({"rep": pred, "count": 1, "first_seen": r})
        if not clusters:
            results.append(
                {
                    "pred": None,
                    "votes": {},
                    "n_valid": 0,
                    "n_filtered": n_filtered,
                    "winner_count": 0,
                    "tie": False,
                }
            )
            continue
        best_count = max(cl["count"] for cl in clusters)
        tied = [cl for cl in clusters if cl["count"] == best_count]
        winner = min(tied, key=lambda cl: cl["first_seen"])
        results.append(
            {
                "pred": winner["rep"],
                "votes": {cl["rep"]: cl["count"] for cl in clusters},
                "n_valid": sum(cl["count"] for cl in clusters),
                "n_filtered": n_filtered,
                "winner_count": best_count,
                "tie": len(tied) > 1,
            }
        )
    return results


def _pass_at_k_estimate(n: int, c: int, k: int) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    k = min(int(k), int(n))
    c = max(0, min(int(c), int(n)))
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def score_task_outputs_self_consistency(
    task: str,
    items: list[ReasoningItem],
    sampled_outputs: list[list[str]],
    seconds: float,
    save_preds: bool = False,
    round_meta: Optional[list[Optional[list[dict[str, Any]]]]] = None,
) -> dict[str, Any]:
    """Score majority-vote self-consistency predictions (see vote_sampled_answers).

    Also reports pass@k (unbiased estimator, k=1..N), per-round accuracy and
    forced-close / stop / generation-length counters per row.
    """
    votes = vote_sampled_answers(task, items, sampled_outputs)
    correct = 0
    extracted_count = 0
    n_think_open = 0
    n_think_unclosed = 0
    n_forced_close = 0
    n_hit_stop = 0
    n_hit_stop_known = 0
    n_gen_len_known = 0
    gen_len_sum = 0
    n_rounds = len(sampled_outputs)
    n_items = len(items)
    item_forced_list: list[list[bool]] = [[] for _ in range(n_items)]
    item_hit_list: list[list[Optional[bool]]] = [[] for _ in range(n_items)]
    item_gen_list: list[list[Optional[int]]] = [[] for _ in range(n_items)]
    for r, round_outputs in enumerate(sampled_outputs):
        rmeta = (
            round_meta[r]
            if round_meta is not None and r < len(round_meta)
            else None
        )
        for i, raw in enumerate(round_outputs):
            meta = _row_meta_at(rmeta, i)
            forced_close = bool(meta.get("forced_close", False))
            hit_stop = meta.get("hit_stop")
            gen_len = meta.get("gen_len")
            opens, unclosed = think_block_counts(raw)
            row_opened = bool(opens) or forced_close
            row_unclosed = bool(unclosed) or forced_close
            n_think_open += 1 if row_opened else 0
            n_think_unclosed += 1 if row_unclosed else 0
            if forced_close:
                n_forced_close += 1
            if hit_stop is not None:
                n_hit_stop_known += 1
                if bool(hit_stop):
                    n_hit_stop += 1
            if gen_len is not None:
                n_gen_len_known += 1
                gen_len_sum += int(gen_len)
            item_forced_list[i].append(forced_close)
            item_hit_list[i].append(bool(hit_stop) if hit_stop is not None else None)
            item_gen_list[i].append(int(gen_len) if gen_len is not None else None)
    item_correct_counts: list[int] = []
    per_round_correct: list[int] = [0] * n_rounds
    for i, item in enumerate(items):
        c_ok = 0
        for r in range(n_rounds):
            raw = sampled_outputs[r][i]
            pred_r = extract_answer(task, raw, options=item.options)
            ok_r = is_correct(task, pred_r, item.target)
            if ok_r:
                c_ok += 1
                per_round_correct[r] += 1
        item_correct_counts.append(c_ok)
    n_ties = 0
    n_no_vote = 0
    n_filtered = 0
    winner_votes_sum = 0
    preds: list[dict[str, Any]] = []
    for item_idx, (item, v) in enumerate(zip(items, votes)):
        pred = v["pred"]
        if pred is not None:
            extracted_count += 1
        else:
            n_no_vote += 1
        ok = is_correct(task, pred, item.target)
        if ok:
            correct += 1
        n_ties += int(v["tie"])
        n_filtered += int(v["n_filtered"])
        winner_votes_sum += int(v["winner_count"])
        if save_preds:
            preds.append(
                {
                    "task": task,
                    "idx": int(item_idx),
                    "id": item.item_id,
                    "gold": item.target,
                    "target": item.target,
                    "pred": pred,
                    "correct": bool(ok),
                    "votes": v["votes"],
                    "n_valid": v["n_valid"],
                    "n_filtered": v["n_filtered"],
                    "winner_count": v["winner_count"],
                    "tie": v["tie"],
                    "samples": [round_outputs[item_idx] for round_outputs in sampled_outputs],
                    "forced_close": item_forced_list[item_idx],
                    "hit_stop": item_hit_list[item_idx],
                    "gen_len": item_gen_list[item_idx],
                }
            )
    n = len(items)
    res: dict[str, Any] = {
        "task": task,
        "n": n,
        "correct": correct,
        "acc": correct / max(1, n),
        "maj_at_k": correct / max(1, n),
        "maj@k": correct / max(1, n),
        "extract_rate": extracted_count / max(1, n),
        "extracted": extracted_count,
        "closed_think_rate": (
            (n_think_open - n_think_unclosed) / max(1, n_think_open)
            if n_think_open
            else 1.0
        ),
        "n_think_open": n_think_open,
        "n_think_unclosed": n_think_unclosed,
        "n_forced_close": n_forced_close,
        "forced_close_rate": (
            n_forced_close / max(1, n_think_open) if n_think_open else 0.0
        ),
        "n_hit_stop": n_hit_stop,
        "hit_stop_rate": (n_hit_stop / n_hit_stop_known) if n_hit_stop_known else 0.0,
        "mean_gen_len": (gen_len_sum / n_gen_len_known) if n_gen_len_known else 0.0,
        # Addendum (b): accuracy conditioned on successful extraction.
        "acc_given_extracted": (correct / extracted_count) if extracted_count > 0 else 0.0,
        "seconds": round(seconds, 2),
        "samples": n_rounds,
        "n_ties": n_ties,
        "n_no_vote": n_no_vote,
        "n_filtered": n_filtered,
        "mean_winner_votes": (winner_votes_sum / n) if n else 0.0,
        "per_round_acc": [
            c / max(1, n) for c in per_round_correct
        ],
    }
    pass_by_k = {
        k: sum(_pass_at_k_estimate(n_rounds, c, k) for c in item_correct_counts)
        / max(1, n)
        for k in range(1, max(1, n_rounds) + 1)
    }
    res["pass_at_1"] = pass_by_k.get(1, 0.0)
    res["pass_at_k"] = pass_by_k.get(n_rounds, res["pass_at_1"])
    res["pass@1"] = res["pass_at_1"]
    res["pass@k"] = res["pass_at_k"]
    res["pass_at_k_by_k"] = {str(k): float(v) for k, v in pass_by_k.items()}
    if save_preds:
        res["predictions"] = preds
    return res


def _resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[torch.device, torch.dtype]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "cuda" and dtype_arg == "bf16":
        return device, torch.bfloat16
    if device.type == "cuda" and dtype_arg == "fp16":
        return device, torch.float16
    return device, torch.float32


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reasoning benchmark evaluator (SVAMP, GSM8K, BBH-lite)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", type=str, default="", help="Path to local .pt checkpoint")
    src.add_argument("--hf-model", type=str, default="", help="HuggingFace model repo ID")
    p.add_argument(
        "--num-loops",
        type=str,
        default="",
        help="Comma-separated loop counts for looped checkpoints, e.g. 4,6,8",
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
    p.add_argument(
        "--loopcd-adaptive",
        action="store_true",
        help=(
            "Cosine-gated adaptive LoopCD alpha on the generation-time logits contrast: "
            "alpha_t = alpha_0 * clamp((1 - cos(h_R, h_e)) / tau, 0, 1) per token "
            "(requires --loopcd-mode logits)"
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
            "early_loop = R//2 + 1 (1-based off-by-one fix), 'supervised' anchors at "
            "the first v4-supervised early exit (early_loop=2 -> r=1; r=0 is "
            "unsupervised under v4 r_min_sup=1), 'auto' = 'mid' when "
            "--loopcd-adaptive else 'fixed' (default: auto)"
        ),
    )
    p.add_argument(
        "--samples",
        type=int,
        default=1,
        help=(
            "Self-consistency samples per item (majority vote over extracted answers; "
            "N=1 keeps the legacy single-rollout behavior). N>1 requires --temp > 0 "
            "(default: 1)"
        ),
    )
    p.add_argument("--temp", "--temperature", dest="temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--rep-penalty", "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0)
    p.add_argument("--dry-multiplier", type=float, default=0.0)
    p.add_argument("--dry-base", type=float, default=1.75)
    p.add_argument("--dry-allowed-length", type=int, default=2)
    p.add_argument("--dry-range", type=int, default=256)
    p.add_argument("--xtc-probability", type=float, default=0.0)
    p.add_argument("--xtc-threshold", type=float, default=0.1)
    p.add_argument(
        "--think-loop-breaker",
        action="store_true",
        help="Force-close runaway <think> loops using ThinkLoopBreaker",
    )
    p.add_argument("--think-loop-window", type=int, default=24)
    p.add_argument("--think-loop-threshold", type=float, default=0.55)
    p.add_argument("--think-loop-streak", type=int, default=3)
    p.add_argument(
        "--max-think-tokens",
        type=int,
        default=512,
        help="Cap on tokens inside <think>...</think> before forcing </think> (default: 512)",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum newly generated tokens per problem (default: 1024)",
    )
    p.add_argument(
        "--enable-thinking",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="For --hf-model chat templates: true, false, or auto (passes True if template supports enable_thinking)",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading --hf-model",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="all",
        help=f"Comma-separated tasks or 'all' ({','.join(ALL_TASKS)}; extra: {','.join(EXTRA_TASKS)})",
    )
    p.add_argument("--limit", type=int, default=200, help="Max items per task (0 = full split)")
    p.add_argument("--seed", type=int, default=42, help="Seed for deterministic subsetting")
    p.add_argument("--batch-size", type=int, default=16, help="Generation batch size")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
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
        "--cache-dir",
        "--eval-cache-dir",
        dest="cache_dir",
        type=str,
        default="",
        help="Directory to save/load offline JSON task bundles (warm-up with --dry-run)",
    )
    p.add_argument("--output", type=str, default="", help="Optional path to write JSON results")
    p.add_argument("--save-preds", action="store_true", help="Include per-item predictions in JSON")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Load datasets and verify formatting without loading any model",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    if int(args.samples) < 1:
        raise SystemExit("eval_reasoning: --samples must be >= 1")
    if int(args.samples) > 1 and float(args.temperature) <= 0.0:
        raise SystemExit(
            "eval_reasoning: --samples N>1 requires --temp > 0 for diverse rollouts "
            "(e.g. --samples 8 --temp 0.7)"
        )
    if args.loopcd_adaptive and args.loopcd_mode != "logits":
        raise SystemExit(
            "eval_reasoning: --loopcd-adaptive requires --loopcd-mode logits "
            "(for cosine-gated hidden_ortho scoring use eval_mc.py --loopcd-adaptive)"
        )
    tasks = _parse_task_list(args.tasks, allow_cache_tasks=bool(args.dry_run))
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    if args.dry_run:
        summary: dict[str, Any] = {"dry_run": True, "cache_dir": str(cache_dir) if cache_dir else "", "tasks": {}}
        for task in tasks:
            if task in MC_CACHE_TASKS:
                cache_file = (cache_dir / f"{task}.json") if cache_dir is not None else None
                if cache_file is not None and cache_file.is_file():
                    try:
                        rows = json.loads(cache_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        rows = []
                    if rows:
                        print(
                            f"[dry-run] {task:12s} | cached n={len(rows):5d} | {cache_file}",
                            flush=True,
                        )
                        summary["tasks"][task] = {
                            "n": len(rows),
                            "cached": True,
                            "cache_file": str(cache_file),
                        }
                        continue
                rows = _warm_mc_eval_cache(task, cache_dir)
                print(
                    f"[dry-run] {task:12s} | n={len(rows):5d} | "
                    f"cached={cache_file if cache_dir is not None else 'no'}",
                    flush=True,
                )
                summary["tasks"][task] = {
                    "n": len(rows),
                    "cached": cache_file is not None,
                    "cache_file": str(cache_file) if cache_file is not None else None,
                }
                continue
            items = load_reasoning_task(
                task, limit=args.limit, seed=args.seed, cache_dir=cache_dir
            )
            sample = items[0] if items else None
            print(
                f"[dry-run] {task:12s} | n={len(items):4d} | "
                f"sample_target={sample.target if sample else None!r}",
                flush=True,
            )
            if sample is not None:
                preview = sample.prompt.replace("\n", " \\n ")
                print(f"          prompt: {preview[:180]}", flush=True)
            summary["tasks"][task] = {
                "n": len(items),
                "sample_id": sample.item_id if sample else None,
                "sample_target": sample.target if sample else None,
            }
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    loaded: dict[str, list[ReasoningItem]] = {}
    for task in tasks:
        loaded[task] = load_reasoning_task(
            task, limit=args.limit, seed=args.seed, cache_dir=cache_dir
        )

    if not args.checkpoint and not args.hf_model:
        raise SystemExit("Error: specify either --checkpoint <path> or --hf-model <repo_id> (or --dry-run)")

    device, amp_dtype = _resolve_device_and_dtype(args.device, args.dtype)
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    autocast_ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=amp_dtype))
        if use_amp
        else nullcontext
    )

    if args.checkpoint:
        model, cfg = load_model_from_checkpoint(Path(args.checkpoint), device)
        _prepare_model_for_inference(model)
        _maybe_precast_model_for_amp(model, use_amp, amp_dtype)
        model.requires_grad_(False)
        eff_compute_dtype = amp_dtype if use_amp else torch.float32
        tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
        param_counts = count_parameters(model)
        eval_decode_runner: Optional[CUDAGraphDecodeRunner] = (
            CUDAGraphDecodeRunner(
                model,
                enabled=bool(args.cudagraph_decode),
                dtype=eff_compute_dtype,
                device=device,
                max_seq_len=cfg.max_seq_len,
            )
            if (args.cudagraph_decode and device.type == "cuda" and CUDAGraphDecodeRunner.is_model_compatible(model))
            else None
        )
        if args.num_loops.strip():
            loop_list = [int(x.strip()) for x in args.num_loops.split(",") if x.strip()]
        else:
            loop_list = [cfg.default_num_loops if cfg.is_looped else 1]

        runs: list[dict[str, Any]] = []
        for n_loops in loop_list:
            if eval_decode_runner is not None:
                eval_decode_runner.clear()
            gen_num_loops = n_loops if cfg.is_looped else None
            anchor = args.loopcd_anchor
            if anchor == "auto":
                anchor = "mid" if args.loopcd_adaptive else "fixed"
            early_loop_eff = eval_probes.resolve_early_loop(
                args.loopcd_early_loop, gen_num_loops, anchor
            )
            adaptive_eff = _loopcd_adaptive_effective(
                model, gen_num_loops, args.loopcd_mode, args.loopcd_adaptive
            )
            loopcd_tag = (
                f" loopcd={args.loopcd_mode}(b={early_loop_eff},a={args.loopcd_alpha},beta={args.loopcd_beta}"
                f"{',adaptive,tau=' + str(args.loopcd_tau) if args.loopcd_adaptive else ''}"
                f",anchor={args.loopcd_anchor},adaptive_effective={adaptive_eff})"
                if args.loopcd_mode != "none"
                else ""
            )
            print(
                f"[eval_reasoning] ckpt={args.checkpoint} variant={cfg.variant} "
                f"num_loops={n_loops}{loopcd_tag} max_think={args.max_think_tokens} "
                f"backbone={param_counts['backbone_params']/1e6:.2f}M device={device}",
                flush=True,
            )
            task_results: list[dict[str, Any]] = []
            for task in tasks:
                items = loaded[task]
                t0 = time.perf_counter()
                n_samples = max(1, int(args.samples))
                sampled_rounds: list[list[str]] = []
                sampled_metas: list[Optional[list[dict[str, Any]]]] = []
                for round_idx in range(n_samples):
                    if n_samples > 1:
                        # deterministic but distinct RNG stream per round
                        torch.manual_seed(int(args.seed) + 1000003 * round_idx)
                    gen_out = generate_custom(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=[it.prompt for it in items],
                        max_new_tokens=args.max_new_tokens,
                        max_think_tokens=args.max_think_tokens,
                        max_seq_len=cfg.max_seq_len,
                        num_loops=n_loops if cfg.is_looped else None,
                        batch_size=args.batch_size,
                        device=device,
                        autocast_ctx=autocast_ctx,
                        loopcd_mode=args.loopcd_mode,
                        loopcd_early_loop=args.loopcd_early_loop,
                        loopcd_alpha=args.loopcd_alpha,
                        loopcd_beta=args.loopcd_beta,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        min_p=args.min_p,
                        repetition_penalty=args.repetition_penalty,
                        dry_multiplier=args.dry_multiplier,
                        dry_base=args.dry_base,
                        dry_allowed_length=args.dry_allowed_length,
                        dry_range=args.dry_range,
                        xtc_probability=args.xtc_probability,
                        xtc_threshold=args.xtc_threshold,
                        think_loop_breaker=args.think_loop_breaker,
                        think_loop_window=args.think_loop_window,
                        think_loop_threshold=args.think_loop_threshold,
                        think_loop_streak=args.think_loop_streak,
                        loopcd_adaptive=args.loopcd_adaptive,
                        loopcd_tau=args.loopcd_tau,
                        loopcd_anchor=args.loopcd_anchor,
                        cudagraph_decode=bool(args.cudagraph_decode),
                        decode_runner=eval_decode_runner,
                        compute_dtype=eff_compute_dtype,
                        collect_meta=True,
                    )
                    texts, metas = _unpack_generation_output(gen_out)
                    sampled_rounds.append(texts)
                    sampled_metas.append(metas)
                dt = time.perf_counter() - t0
                if n_samples > 1:
                    res = score_task_outputs_self_consistency(
                        task,
                        items,
                        sampled_rounds,
                        dt,
                        save_preds=args.save_preds,
                        round_meta=sampled_metas,
                    )
                else:
                    res = score_task_outputs(
                        task,
                        items,
                        sampled_rounds[0],
                        dt,
                        save_preds=args.save_preds,
                        row_meta=sampled_metas[0],
                    )
                task_results.append(res)
                sc_tag = (
                    f" | samples={res['samples']} ties={res['n_ties']} filtered={res['n_filtered']}"
                    f" maj@k={res.get('maj@k', res.get('maj_at_k', res['acc']))*100:5.2f}%"
                    f" pass@k={res.get('pass@k', 0.0)*100:5.2f}%"
                    if n_samples > 1
                    else ""
                )
                print(
                    f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
                    f"acc_given_extracted={res['acc_given_extracted']*100:5.2f}% | "
                    f"extract={res['extract_rate']*100:5.1f}% | "
                    f"closed_think={res.get('closed_think_rate', 1.0)*100:5.1f}%{sc_tag} | {res['seconds']:.1f}s",
                    flush=True,
                )
            mean_acc = sum(r["acc"] for r in task_results) / max(1, len(task_results))
            mean_acc_given_extracted = _mean_acc_given_extracted(task_results)
            mean_aged_txt = (
                f"{mean_acc_given_extracted*100:5.2f}%"
                if mean_acc_given_extracted is not None
                else "  None"
            )
            print(
                f"  {'MEAN':12s} | acc={mean_acc*100:5.2f}% | "
                f"acc_given_extracted={mean_aged_txt}",
                flush=True,
            )
            runs.append(
                {
                    "num_loops": n_loops,
                    "loopcd_mode": args.loopcd_mode,
                    "loopcd_early_loop": args.loopcd_early_loop,
                    "loopcd_early_loop_effective": int(early_loop_eff),
                    "loopcd_alpha": args.loopcd_alpha,
                    "loopcd_beta": args.loopcd_beta,
                    "loopcd_adaptive_requested": bool(args.loopcd_adaptive),
                    "loopcd_adaptive_effective": bool(adaptive_eff),
                    "loopcd_adaptive": bool(adaptive_eff),
                    "loopcd_tau": float(args.loopcd_tau),
                    "loopcd_anchor": str(args.loopcd_anchor),
                    "samples": int(args.samples),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "min_p": args.min_p,
                    "repetition_penalty": args.repetition_penalty,
                    "dry_multiplier": args.dry_multiplier,
                    "xtc_probability": args.xtc_probability,
                    "xtc_threshold": args.xtc_threshold,
                    "think_loop_breaker": bool(args.think_loop_breaker),
                    "mean_acc": mean_acc,
                    "mean_acc_given_extracted": mean_acc_given_extracted,
                    "tasks": task_results,
                }
            )

        summary = {
            "mode": "checkpoint",
            "checkpoint": args.checkpoint,
            "variant": cfg.variant,
            "param_counts": param_counts,
            "max_think_tokens": args.max_think_tokens,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "seed": args.seed,
            "samples": int(args.samples),
            "runs": runs,
        }
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.hf_model, trust_remote_code=args.trust_remote_code
        )
        enable_thinking = _resolve_enable_thinking(tokenizer, args.enable_thinking)
        print(
            f"[eval_reasoning] hf_model={args.hf_model} dtype={amp_dtype} "
            f"enable_thinking={args.enable_thinking} (resolved={enable_thinking}) "
            f"max_think={args.max_think_tokens} max_new={args.max_new_tokens} "
            f"trust_remote_code={args.trust_remote_code} device={device}",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.hf_model,
            torch_dtype=amp_dtype,
            trust_remote_code=args.trust_remote_code,
        )
        model.to(device)
        model.eval()

        task_results = []
        for task in tasks:
            items = loaded[task]
            t0 = time.perf_counter()
            n_samples = max(1, int(args.samples))
            sampled_rounds: list[list[str]] = []
            sampled_metas: list[Optional[list[dict[str, Any]]]] = []
            for round_idx in range(n_samples):
                if n_samples > 1:
                    torch.manual_seed(int(args.seed) + 1000003 * round_idx)
                gen_out = generate_hf(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=[it.prompt for it in items],
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                    device=device,
                    enable_thinking=enable_thinking,
                    max_think_tokens=args.max_think_tokens,
                    # legacy invocations (samples=1) keep greedy decoding even
                    # when --temp is passed; sampling activates for N>1 only
                    temperature=(float(args.temperature) if n_samples > 1 else 0.0),
                    top_p=float(args.top_p),
                    top_k=int(args.top_k),
                    repetition_penalty=float(args.repetition_penalty),
                    min_p=float(args.min_p),
                    collect_meta=True,
                )
                texts, metas = _unpack_generation_output(gen_out)
                sampled_rounds.append(texts)
                sampled_metas.append(metas)
            dt = time.perf_counter() - t0
            if n_samples > 1:
                res = score_task_outputs_self_consistency(
                    task,
                    items,
                    sampled_rounds,
                    dt,
                    save_preds=args.save_preds,
                    round_meta=sampled_metas,
                )
            else:
                res = score_task_outputs(
                    task,
                    items,
                    sampled_rounds[0],
                    dt,
                    save_preds=args.save_preds,
                    row_meta=sampled_metas[0],
                )
            task_results.append(res)
            sc_tag = (
                f" | samples={res['samples']} ties={res['n_ties']} filtered={res['n_filtered']}"
                f" maj@k={res.get('maj@k', res.get('maj_at_k', res['acc']))*100:5.2f}%"
                f" pass@k={res.get('pass@k', 0.0)*100:5.2f}%"
                if n_samples > 1
                else ""
            )
            print(
                f"  {task:12s} | n={res['n']:4d} | acc={res['acc']*100:5.2f}% | "
                f"acc_given_extracted={res['acc_given_extracted']*100:5.2f}% | "
                f"extract={res['extract_rate']*100:5.1f}% | "
                f"closed_think={res.get('closed_think_rate', 1.0)*100:5.1f}%{sc_tag} | {res['seconds']:.1f}s",
                flush=True,
            )
        mean_acc = sum(r["acc"] for r in task_results) / max(1, len(task_results))
        mean_acc_given_extracted = _mean_acc_given_extracted(task_results)
        mean_aged_txt = (
            f"{mean_acc_given_extracted*100:5.2f}%"
            if mean_acc_given_extracted is not None
            else "  None"
        )
        print(
            f"  {'MEAN':12s} | acc={mean_acc*100:5.2f}% | "
            f"acc_given_extracted={mean_aged_txt}",
            flush=True,
        )
        summary = {
            "mode": "hf_model",
            "hf_model": args.hf_model,
            "enable_thinking": args.enable_thinking,
            "enable_thinking_resolved": enable_thinking,
            "max_think_tokens": args.max_think_tokens,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "seed": args.seed,
            "samples": int(args.samples),
            "temperature": float(args.temperature) if int(args.samples) > 1 else 0.0,
            "temperature_requested": float(args.temperature),
            "mean_acc": mean_acc,
            "mean_acc_given_extracted": mean_acc_given_extracted,
            "tasks": task_results,
        }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
