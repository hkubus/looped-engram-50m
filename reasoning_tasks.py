"""Programmatic verifiable reasoning tasks, contamination filter, and GRPO reward suite.

Provides 100% offline, contamination-free, verified step-by-step reasoning generators
covering all five `eval_reasoning.py` skill families without ever touching eval splits:
  - `arithmetic`: multi-step integer arithmetic & nested order-of-operations
  - `word_math`: grade-school math word problems (SVAMP / GSM8K style)
  - `bool_logic`: boolean expression AST evaluation (BBH boolean_expressions style)
  - `navigation`: 2D grid navigation & coordinate/facing tracking (BBH navigate style)
  - `object_tracking`: 3-object pairwise swap tracking (BBH tracking_shuffled_objects_3 style)

Each generator supports difficulty tiers (`easy`, `medium`, `hard`) so easy problems
produce concise ~50-200 token `<think>` traces while hard problems produce deeper
step-by-step scratchpad + self-verification traces up to ~512-1024 tokens.

Also provides:
  - `ContaminationFilter`: exact normalized hash + n-gram shingle overlap filter against
    eval test sets (SVAMP, GSM8K, BBH).
  - Verifiable GRPO reward suite: exact-answer reward, clean `<think>...</think>` +
    answer format reward, adaptive-length shaping, and anti-loop / anti-truncation guard.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from eval_reasoning import (
    _extract_last_boxed as _er_extract_last_boxed,
    _NUM_RE as _ER_NUM_RE,
    _strict_bool_line,
    _strict_choice_line,
    _strict_yes_no_line,
    extract_answer,
    format_task_prompt,
    is_correct,
    normalize_number,
    parse_bbh_options,
    strip_thinking,
)


SYNTHETIC_TASK_FAMILIES = (
    "arithmetic",
    "word_math",
    "bool_logic",
    "navigation",
    "object_tracking",
)

# Map synthetic task family -> eval_reasoning.py task type for prompt/extractor alignment.
FAMILY_TO_EVAL_TASK = {
    "arithmetic": "gsm8k",
    "word_math": "gsm8k",
    "bool_logic": "bbh_bool",
    "navigation": "bbh_nav",
    "object_tracking": "bbh_track3",
}


@dataclass
class VerifiableExample:
    """One verifiable reasoning prompt with ground-truth answer and reference CoT."""

    family: str
    eval_task: str
    question: str
    prompt: str
    think: str
    final_answer: str
    target: str
    difficulty: str = "medium"
    options: dict[str, str] = field(default_factory=dict)
    tier: int = 2

    def to_sft_record(self, source_prefix: str = "synth") -> dict[str, Any]:
        assistant = f"<think>\n{self.think.strip()}\n</think>\n{self.final_answer.strip()}"
        return {
            "messages": [
                {"role": "user", "content": self.prompt},
                {"role": "assistant", "content": assistant},
            ],
            "source": f"{source_prefix}_{self.family}",
            "difficulty": self.difficulty,
            "tier": self.tier,
            "has_think": True,
        }


# ---------------------------------------------------------------------------
# Strict zero-contamination filter
# ---------------------------------------------------------------------------


_NORM_WS_RE = re.compile(r"\s+")
_NORM_PUNCT_RE = re.compile(r"[^a-z0-9\s]")

_TASK_PROMPT_PREFIXES = (
    re.compile(
        r"^\s*Evaluate the following boolean expression\.\s*"
        r"Respond with True or False on the last line\.\s*",
        re.IGNORECASE,
    ),
)
_TASK_PROMPT_SUFFIXES = (
    # Tolerant of both the legacy quoted form ("after '#### '.") and the current
    # unquoted form ("in the form: #### <number>") so older JSONL rows still strip.
    re.compile(
        r"\s*Provide the final numeric answer on the last line[^\n]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s*Respond with Yes or No on the last line\.?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s*Respond with only the correct option letter,\s*e\.g\.\s*\(A\),\s*\(B\),\s*or\s*\(C\),\s*on the last line\.?\s*$",
        re.IGNORECASE,
    ),
)


def strip_task_prompt_wrapper(text: str) -> str:
    """Strip `eval_reasoning.format_task_prompt` instruction prefix/suffix wrappers."""
    s = (text or "").strip()
    if not s:
        return ""
    for pat in _TASK_PROMPT_PREFIXES:
        s = pat.sub("", s)
    for pat in _TASK_PROMPT_SUFFIXES:
        s = pat.sub("", s)
    return s.strip()


def normalize_for_contamination(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for contamination checks."""
    s = _NORM_PUNCT_RE.sub(" ", (text or "").lower())
    return _NORM_WS_RE.sub(" ", s).strip()


def _word_shingles(norm_text: str, n: int = 8) -> set[str]:
    words = norm_text.split()
    if len(words) < n:
        return {norm_text} if norm_text else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class ContaminationFilter:
    """Exact + n-gram shingle + short-item contamination guard against eval test sets.

    When `fail_closed=True`, an empty index (zero eval items loaded) makes
    `is_contaminated` raise instead of silently returning False, so an explicitly
    requested decontamination step cannot fail open to `num_eval_items == 0`.
    """

    def __init__(
        self,
        ngram_size: int = 8,
        overlap_threshold: float = 0.75,
        fail_closed: bool = False,
    ) -> None:
        self.ngram_size = max(3, int(ngram_size))
        self.overlap_threshold = float(overlap_threshold)
        self.fail_closed = bool(fail_closed)
        self._exact_hashes: set[str] = set()
        self._shingle_to_docs: dict[str, list[int]] = {}
        self._doc_shingle_counts: list[int] = []
        # Normalized short eval texts (< ngram_size words) for word-boundary substring fallback.
        self._short_eval_norms: dict[str, int] = {}
        self.num_eval_items = 0

    def _index_normalized(self, norm: str) -> bool:
        if not norm:
            return False
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self._exact_hashes:
            return False
        self._exact_hashes.add(h)
        words = norm.split()
        if len(words) < self.ngram_size:
            self._short_eval_norms[norm] = len(words)
        shingles = _word_shingles(norm, self.ngram_size)
        doc_id = len(self._doc_shingle_counts)
        self._doc_shingle_counts.append(len(shingles))
        for sh in shingles:
            self._shingle_to_docs.setdefault(sh, []).append(doc_id)
        return True

    def add_eval_text(self, text: str) -> None:
        stripped_norm = normalize_for_contamination(strip_task_prompt_wrapper(text))
        target_norm = stripped_norm or normalize_for_contamination(text)
        if target_norm and self._index_normalized(target_norm):
            self.num_eval_items += 1

    def add_eval_texts(self, texts: Iterable[str]) -> int:
        before = self.num_eval_items
        for t in texts:
            self.add_eval_text(t)
        return self.num_eval_items - before

    def load_eval_cache_dir(self, cache_dir: str | Path) -> int:
        """Load cached `eval_reasoning.py` JSON files (svamp.json, gsm8k.json, bbh_*.json)."""
        p = Path(cache_dir)
        if not p.is_dir():
            return 0
        added = 0
        for jf in sorted(p.glob("*.json")):
            try:
                rows = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                if self.fail_closed:
                    raise ValueError(
                        f"Corrupted eval cache file {jf} ({exc}); fail_closed=True refuses "
                        f"to continue with a partial decontamination index. Fix or remove "
                        f"the file, or construct the filter with fail_closed=False."
                    ) from exc
                continue
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                candidates: list[str] = []
                if row.get("prompt"):
                    candidates.append(str(row["prompt"]))
                if row.get("question"):
                    candidates.append(str(row["question"]))
                if not candidates:
                    continue
                added_row = False
                for cand in candidates:
                    stripped_norm = normalize_for_contamination(strip_task_prompt_wrapper(cand))
                    target_norm = stripped_norm or normalize_for_contamination(cand)
                    if target_norm:
                        added_row = self._index_normalized(target_norm) or added_row
                if added_row:
                    self.num_eval_items += 1
                    added += 1
        return added

    def _is_norm_contaminated(self, norm: str) -> bool:
        if not norm:
            return False
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self._exact_hashes:
            return True
        q_words = norm.split()
        q_len = len(q_words)
        # Fallback for short (< ngram_size words) eval prompts such as bbh_bool or short math:
        # check word-boundary containment when the short eval prompt accounts for a meaningful
        # fraction of the query (catches wrapped/prefixed variants without false-positiving
        # on unrelated longer problems).
        if self._short_eval_norms and q_len > 0:
            padded_q = f" {norm} "
            for short_norm, short_len in self._short_eval_norms.items():
                if short_len < 3:
                    continue
                if short_len <= q_len:
                    if (short_len / float(q_len)) >= 0.25 and f" {short_norm} " in padded_q:
                        return True
                elif q_len >= 4 and (q_len / float(short_len)) >= 0.75:
                    if f" {norm} " in f" {short_norm} ":
                        return True
        shingles = _word_shingles(norm, self.ngram_size)
        if not shingles:
            return False
        hits: Counter[int] = Counter()
        for sh in shingles:
            doc_ids = self._shingle_to_docs.get(sh)
            if doc_ids:
                for did in doc_ids:
                    hits[did] += 1
        if not hits:
            return False
        n_q = len(shingles)
        for did, cnt in hits.items():
            denom = max(1, min(n_q, self._doc_shingle_counts[did]))
            if (cnt / denom) >= self.overlap_threshold:
                return True
        return False

    def is_contaminated(self, text: str) -> bool:
        """Return True if `text` exactly matches or heavily overlaps any eval prompt.

        Fails closed (raises ValueError) when `fail_closed=True` and the index is empty,
        instead of silently treating every prompt as clean.
        """
        if self.num_eval_items == 0:
            if self.fail_closed:
                raise ValueError(
                    "ContaminationFilter index is empty (num_eval_items == 0) but "
                    "fail_closed=True: the decontamination guard would silently pass "
                    "every prompt. Load eval items first or construct the filter with "
                    "fail_closed=False to explicitly disable the guard."
                )
            return False
        stripped_norm = normalize_for_contamination(strip_task_prompt_wrapper(text))
        target_norm = stripped_norm or normalize_for_contamination(text)
        return self._is_norm_contaminated(target_norm)


# ---------------------------------------------------------------------------
# 1. Programmatic Arithmetic Generator
# ---------------------------------------------------------------------------


def _eval_binary(op: str, a: int, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"Unsupported op: {op}")


def generate_arithmetic_example(
    rng: random.Random,
    difficulty: str = "medium",
) -> VerifiableExample:
    """Generate a multi-step arithmetic problem with verified step-by-step CoT."""
    if difficulty == "easy":
        n_terms = rng.randint(2, 3)
        a = rng.randint(12, 180)
        b = rng.randint(5, 95)
        op1 = rng.choice(["+", "-", "*"])
        if op1 == "*":
            a = rng.randint(6, 35)
            b = rng.randint(3, 19)
        val1 = _eval_binary(op1, a, b)
        if n_terms == 2:
            expr = f"{a} {op1} {b}"
            ans = val1
            think = (
                f"Compute {a} {op1} {b}.\n"
                f"Step 1: {a} {op1} {b} = {ans}.\n"
                f"The result is {ans}."
            )
        else:
            op2 = rng.choice(["+", "-"])
            c = rng.randint(4, 90)
            ans = _eval_binary(op2, val1, c)
            expr = f"({a} {op1} {b}) {op2} {c}"
            think = (
                f"Evaluate inside parentheses first.\n"
                f"Step 1: {a} {op1} {b} = {val1}.\n"
                f"Step 2: {val1} {op2} {c} = {ans}.\n"
                f"So the answer is {ans}."
            )
    elif difficulty == "medium":
        a, b = rng.randint(10, 45), rng.randint(3, 18)
        c, d = rng.randint(8, 35), rng.randint(2, 14)
        op_l = rng.choice(["+", "-", "*"])
        op_r = rng.choice(["+", "-", "*"])
        op_mid = rng.choice(["+", "-"])
        v_l = _eval_binary(op_l, a, b)
        v_r = _eval_binary(op_r, c, d)
        v_mid = _eval_binary(op_mid, v_l, v_r)
        e = rng.randint(5, 80)
        op_tail = rng.choice(["+", "-"])
        ans = _eval_binary(op_tail, v_mid, e)
        expr = f"({a} {op_l} {b}) {op_mid} ({c} {op_r} {d}) {op_tail} {e}"
        think = (
            f"Break the expression into sub-expressions and evaluate each one.\n"
            f"Step 1: Left parentheses: {a} {op_l} {b} = {v_l}.\n"
            f"Step 2: Right parentheses: {c} {op_r} {d} = {v_r}.\n"
            f"Step 3: Combine them: {v_l} {op_mid} {v_r} = {v_mid}.\n"
            f"Step 4: Apply the final term: {v_mid} {op_tail} {e} = {ans}.\n"
            f"Check: ({v_l}) {op_mid} ({v_r}) {op_tail} {e} = {ans}."
        )
    else:
        # Hard: nested multi-stage arithmetic with explicit digit/reverse verification
        n_groups = rng.randint(3, 4)
        group_exprs: list[str] = []
        group_vals: list[int] = []
        steps: list[str] = ["Evaluate each bracketed group carefully, then combine left to right."]
        for gi in range(n_groups):
            x = rng.randint(11, 59)
            y = rng.randint(3, 19)
            z = rng.randint(4, 35)
            op_a = rng.choice(["*", "+", "-"])
            op_b = rng.choice(["+", "-"])
            v1 = _eval_binary(op_a, x, y)
            v2 = _eval_binary(op_b, v1, z)
            g_str = f"(({x} {op_a} {y}) {op_b} {z})"
            group_exprs.append(g_str)
            group_vals.append(v2)
            steps.append(
                f"Group {gi + 1}: {g_str}\n"
                f"  - Inner: {x} {op_a} {y} = {v1}\n"
                f"  - Outer: {v1} {op_b} {z} = {v2}"
            )
        ops = [rng.choice(["+", "-"]) for _ in range(n_groups - 1)]
        expr = group_exprs[0]
        running = group_vals[0]
        steps.append(f"Now combine the group results starting from {running}:")
        for gi in range(1, n_groups):
            op = ops[gi - 1]
            expr = f"{expr} {op} {group_exprs[gi]}"
            nxt = _eval_binary(op, running, group_vals[gi])
            steps.append(f"  - Combine step {gi}: {running} {op} {group_vals[gi]} = {nxt}")
            running = nxt
        ans = running
        # Explicit verification pass
        check_terms = [str(group_vals[0])]
        for gi in range(1, n_groups):
            check_terms.append(f"{ops[gi - 1]} {group_vals[gi]}")
        steps.append(f"Verification: {' '.join(check_terms)} = {ans}. Confirmed.")
        think = "\n".join(steps)

    q = f"Compute the exact value of: {expr}"
    prompt = format_task_prompt("gsm8k", q)
    ans_str = str(ans)
    return VerifiableExample(
        family="arithmetic",
        eval_task="gsm8k",
        question=q,
        prompt=prompt,
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty=difficulty,
    )


# ---------------------------------------------------------------------------
# 2. Programmatic Word-Problem Generator (SVAMP / GSM8K style)
# ---------------------------------------------------------------------------


_NAMES = (
    "Maya", "Liam", "Noah", "Elena", "Omar", "Priya", "Lucas", "Hana",
    "Mateo", "Sofia", "Tariq", "Nora", "Devon", "Chloe", "Kofi", "Amina",
)
_ITEMS = (
    ("notebooks", "notebook"),
    ("apples", "apple"),
    ("marbles", "marble"),
    ("stickers", "sticker"),
    ("pencils", "pencil"),
    ("muffins", "muffin"),
    ("books", "book"),
    ("beads", "bead"),
    ("tickets", "ticket"),
    ("cards", "card"),
)


def generate_word_math_example(
    rng: random.Random,
    difficulty: str = "medium",
) -> VerifiableExample:
    """Generate a verified grade-school word problem with step-by-step CoT."""
    name = rng.choice(_NAMES)
    plural, singular = rng.choice(_ITEMS)

    if difficulty == "easy":
        tmpl = rng.randint(0, 2)
        if tmpl == 0:
            # Start + buy - give away
            start = rng.randint(15, 85)
            bought = rng.randint(8, 45)
            gave = rng.randint(5, start + bought - 3)
            after_buy = start + bought
            ans = after_buy - gave
            q = (
                f"{name} had {start} {plural}. {name} bought {bought} more {plural} "
                f"and then gave {gave} {plural} to a friend. How many {plural} does {name} have now?"
            )
            think = (
                f"Start with {start} {plural}.\n"
                f"After buying {bought} more: {start} + {bought} = {after_buy}.\n"
                f"After giving away {gave}: {after_buy} - {gave} = {ans}."
            )
        elif tmpl == 1:
            # Boxes * per_box + extra
            boxes = rng.randint(3, 12)
            per_box = rng.randint(4, 15)
            extra = rng.randint(2, 25)
            in_boxes = boxes * per_box
            ans = in_boxes + extra
            q = (
                f"{name} has {boxes} boxes with {per_box} {plural} in each box, "
                f"plus {extra} loose {plural}. How many {plural} does {name} have in total?"
            )
            think = (
                f"Count the {plural} inside the boxes: {boxes} * {per_box} = {in_boxes}.\n"
                f"Add the {extra} loose {plural}: {in_boxes} + {extra} = {ans}."
            )
        else:
            # Equal sharing
            groups = rng.randint(3, 9)
            each = rng.randint(4, 18)
            total = groups * each
            q = (
                f"{name} collected {total} {plural} and divided them equally into {groups} bags. "
                f"How many {plural} are in each bag?"
            )
            ans = each
            think = (
                f"Divide {total} {plural} equally among {groups} bags.\n"
                f"{total} / {groups} = {ans} {plural} per bag."
            )
    elif difficulty == "medium":
        tmpl = rng.randint(0, 2)
        if tmpl == 0:
            # Shopping with change
            n1 = rng.randint(2, 7)
            p1 = rng.randint(3, 14)
            n2 = rng.randint(2, 6)
            p2 = rng.randint(2, 12)
            cost1 = n1 * p1
            cost2 = n2 * p2
            total_cost = cost1 + cost2
            paid = total_cost + rng.randint(5, 40)
            ans = paid - total_cost
            other_plural, _ = rng.choice([it for it in _ITEMS if it[0] != plural])
            q = (
                f"{name} bought {n1} {plural} at ${p1} each and {n2} {other_plural} at ${p2} each. "
                f"{name} paid with ${paid}. How much change in dollars did {name} receive?"
            )
            think = (
                f"Find the cost of each item type.\n"
                f"Cost of {plural}: {n1} * {p1} = {cost1} dollars.\n"
                f"Cost of {other_plural}: {n2} * {p2} = {cost2} dollars.\n"
                f"Total cost: {cost1} + {cost2} = {total_cost} dollars.\n"
                f"Change from ${paid}: {paid} - {total_cost} = {ans} dollars.\n"
                f"Check: {total_cost} + {ans} = {paid}."
            )
        elif tmpl == 1:
            # Two-stage rate / production
            rate1 = rng.randint(5, 16)
            hrs1 = rng.randint(2, 5)
            rate2 = rng.randint(4, 14)
            hrs2 = rng.randint(2, 5)
            part1 = rate1 * hrs1
            part2 = rate2 * hrs2
            ans = part1 + part2
            q = (
                f"A workshop makes {rate1} {plural} per hour for {hrs1} hours in the morning, "
                f"and {rate2} {plural} per hour for {hrs2} hours in the afternoon. "
                f"How many {plural} does it make in total?"
            )
            think = (
                f"Morning output: {rate1} * {hrs1} = {part1} {plural}.\n"
                f"Afternoon output: {rate2} * {hrs2} = {part2} {plural}.\n"
                f"Total output: {part1} + {part2} = {ans} {plural}."
            )
        else:
            # Comparison + total
            base = rng.randint(12, 48)
            mult = rng.randint(2, 4)
            offset = rng.randint(3, 19)
            second = base * mult - offset
            ans = base + second
            other = rng.choice([nm for nm in _NAMES if nm != name])
            q = (
                f"{name} has {base} {plural}. {other} has {offset} fewer than {mult} times "
                f"as many {plural} as {name}. How many {plural} do they have together?"
            )
            think = (
                f"{name} has {base} {plural}.\n"
                f"{mult} times {name}'s count is {mult} * {base} = {base * mult}.\n"
                f"{other} has {offset} fewer than that: {base * mult} - {offset} = {second}.\n"
                f"Together they have {base} + {second} = {ans} {plural}."
            )
    else:
        # Hard: multi-day inventory / discount / restock + explicit verification
        days = rng.randint(3, 4)
        init_stock = rng.randint(80, 180)
        stock = init_stock
        day_lines: list[str] = []
        think_lines: list[str] = [
            f"Track the store's inventory of {plural} day by day, starting from {init_stock}."
        ]
        total_sold = 0
        total_restocked = 0
        for d in range(1, days + 1):
            sold = rng.randint(12, min(45, max(15, stock - 10)))
            restock = rng.randint(10, 40)
            after_sale = stock - sold
            after_restock = after_sale + restock
            day_lines.append(f"On day {d}, it sells {sold} {plural} and receives a shipment of {restock} {plural}.")
            think_lines.append(
                f"Day {d}: start = {stock}.\n"
                f"  - After selling {sold}: {stock} - {sold} = {after_sale}.\n"
                f"  - After receiving {restock}: {after_sale} + {restock} = {after_restock}."
            )
            stock = after_restock
            total_sold += sold
            total_restocked += restock

        pack_size = rng.choice([2, 4, 5])
        # Make final answer cleanly ask for remaining stock minus a reserve or total value
        price = rng.randint(2, 9)
        reserve = rng.randint(5, min(25, stock - 5))
        sellable = stock - reserve
        ans = sellable * price
        q = (
            f"A shop starts with {init_stock} {plural}. "
            + " ".join(day_lines)
            + f" At the end, the shop sets aside {reserve} {plural} as reserve and sells the rest "
            f"at ${price} per {singular}. How many dollars does the shop earn from selling the rest?"
        )
        think_lines.append(
            f"Verification via totals: initial {init_stock} - total sold {total_sold} + "
            f"total restocked {total_restocked} = {init_stock - total_sold + total_restocked}, "
            f"matching {stock}."
        )
        think_lines.append(f"Subtract the {reserve} reserve {plural}: {stock} - {reserve} = {sellable} {plural} to sell.")
        think_lines.append(f"Revenue at ${price} each: {sellable} * {price} = {ans} dollars.")
        think = "\n".join(think_lines)

    prompt = format_task_prompt("gsm8k", q)
    ans_str = str(ans)
    return VerifiableExample(
        family="word_math",
        eval_task="gsm8k",
        question=q,
        prompt=prompt,
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty=difficulty,
    )


# ---------------------------------------------------------------------------
# 3. Programmatic Boolean Expression Generator (BBH boolean_expressions style)
# ---------------------------------------------------------------------------


def _build_bool_ast(rng: random.Random, depth: int) -> tuple[Any, bool]:
    if depth <= 0:
        val = rng.choice([True, False])
        return ("lit", val), val
    kind = rng.choices(["not", "and", "or"], weights=[0.25, 0.375, 0.375], k=1)[0]
    if kind == "not":
        child, cval = _build_bool_ast(rng, depth - 1)
        return ("not", child), (not cval)
    l_depth = depth - 1
    r_depth = rng.randint(0, depth - 1)
    if rng.random() < 0.5:
        l_depth, r_depth = r_depth, l_depth
    left, lval = _build_bool_ast(rng, l_depth)
    right, rval = _build_bool_ast(rng, r_depth)
    val = (lval and rval) if kind == "and" else (lval or rval)
    return (kind, left, right), val


def _format_bool_ast(node: Any, is_root: bool = True) -> str:
    kind = node[0]
    if kind == "lit":
        return "True" if node[1] else "False"
    if kind == "not":
        inner = _format_bool_ast(node[1], is_root=False)
        s = f"not {inner}"
        return s if is_root else f"( {s} )"
    l_str = _format_bool_ast(node[1], is_root=False)
    r_str = _format_bool_ast(node[2], is_root=False)
    s = f"{l_str} {kind} {r_str}"
    return s if is_root else f"( {s} )"


def _trace_bool_ast(node: Any, steps: list[str]) -> bool:
    kind = node[0]
    if kind == "lit":
        return bool(node[1])
    if kind == "not":
        v = _trace_bool_ast(node[1], steps)
        res = not v
        steps.append(f"Evaluate `not {v}` -> {res}.")
        return res
    lv = _trace_bool_ast(node[1], steps)
    rv = _trace_bool_ast(node[2], steps)
    res = (lv and rv) if kind == "and" else (lv or rv)
    steps.append(f"Evaluate `{lv} {kind} {rv}` -> {res}.")
    return res


def generate_bool_logic_example(
    rng: random.Random,
    difficulty: str = "medium",
) -> VerifiableExample:
    """Generate a boolean expression with verified inside-out reduction CoT."""
    depth = {"easy": 2, "medium": 3, "hard": 4}.get(difficulty, 3)
    ast_node, ans_val = _build_bool_ast(rng, depth)
    expr = _format_bool_ast(ast_node, is_root=True)
    eval_steps: list[str] = []
    verified = _trace_bool_ast(ast_node, eval_steps)
    assert verified == ans_val

    think_lines = [f"Simplify `{expr}` from the innermost sub-expressions outward:"]
    for i, st in enumerate(eval_steps, 1):
        think_lines.append(f"Step {i}: {st}")
    if difficulty == "hard":
        think_lines.append(
            f"Double-check the top-level operator: final value is {'True' if ans_val else 'False'}."
        )
    else:
        think_lines.append(f"Therefore, the expression evaluates to {'True' if ans_val else 'False'}.")

    q = f"{expr} is"
    prompt = format_task_prompt("bbh_bool", q)
    ans_str = "True" if ans_val else "False"
    return VerifiableExample(
        family="bool_logic",
        eval_task="bbh_bool",
        question=q,
        prompt=prompt,
        think="\n".join(think_lines),
        final_answer=ans_str,
        target=ans_str,
        difficulty=difficulty,
    )


# ---------------------------------------------------------------------------
# 4. Programmatic 2D Navigation Generator (BBH navigate style)
# ---------------------------------------------------------------------------


_DIRS = ("North", "East", "South", "West")
_DIR_DELTAS = {
    "North": (0, 1),
    "East": (1, 0),
    "South": (0, -1),
    "West": (-1, 0),
}


def generate_navigation_example(
    rng: random.Random,
    difficulty: str = "medium",
) -> VerifiableExample:
    """Generate a 2D navigation state-tracking problem with verified (x, y, facing) CoT."""
    n_steps = {
        "easy": rng.randint(3, 4),
        "medium": rng.randint(5, 7),
        "hard": rng.randint(8, 10),
    }.get(difficulty, 6)
    always_forward = rng.random() < 0.40
    # Balance Yes and No targets (~50/50) so the model cannot exploit class imbalance.
    want_return = rng.random() < 0.50

    x, y = 0, 0
    facing_idx = 0  # 0=North, 1=East, 2=South, 3=West
    instrs: list[str] = []
    think_lines: list[str] = [
        "Start at position (0, 0) facing North (+y is North, +x is East)."
        if not always_forward
        else "Start at position (0, 0), always facing North (+y forward, -y backward, +x right, -x left)."
    ]

    def _apply_rel_move(direction_word: str, dist: int) -> None:
        nonlocal x, y
        if always_forward:
            rel_map = {"forward": (0, 1), "backward": (0, -1), "right": (1, 0), "left": (-1, 0)}
            dx, dy = rel_map[direction_word]
        else:
            offset_map = {"forward": 0, "right": 1, "backward": 2, "left": 3}
            move_dir = _DIRS[(facing_idx + offset_map[direction_word]) % 4]
            dx, dy = _DIR_DELTAS[move_dir]
        x += dx * dist
        y += dy * dist

    # Generate first (n_steps - 2) random steps, then optionally close the loop if want_return.
    n_free = max(1, n_steps - (2 if want_return else 0))
    for step_i in range(1, n_free + 1):
        if not always_forward and rng.random() < 0.35:
            turn = rng.choice(["Turn left.", "Turn right.", "Turn around."])
            if turn == "Turn left.":
                facing_idx = (facing_idx - 1) % 4
            elif turn == "Turn right.":
                facing_idx = (facing_idx + 1) % 4
            else:
                facing_idx = (facing_idx + 2) % 4
            instrs.append(turn)
            think_lines.append(
                f"Step {step_i}: {turn} Now at ({x}, {y}) facing {_DIRS[facing_idx]}."
            )
        else:
            dist = rng.randint(1, 6)
            d_word = rng.choice(["forward", "backward", "left", "right"]) if always_forward else "forward"
            unit = "step" if dist == 1 else "steps"
            txt = f"Take {dist} {unit} {d_word}."
            _apply_rel_move(d_word, dist)
            instrs.append(txt)
            face_note = "" if always_forward else f" facing {_DIRS[facing_idx]}"
            think_lines.append(f"Step {step_i}: {txt} Position becomes ({x}, {y}){face_note}.")

    if want_return:
        # Emit exact canceling moves so final position is guaranteed (0, 0).
        if always_forward:
            if x != 0:
                d_word = "left" if x > 0 else "right"
                dist = abs(x)
                unit = "step" if dist == 1 else "steps"
                txt = f"Take {dist} {unit} {d_word}."
                _apply_rel_move(d_word, dist)
                instrs.append(txt)
                think_lines.append(f"Step {len(instrs)}: {txt} Position becomes ({x}, {y}).")
            if y != 0:
                d_word = "backward" if y > 0 else "forward"
                dist = abs(y)
                unit = "step" if dist == 1 else "steps"
                txt = f"Take {dist} {unit} {d_word}."
                _apply_rel_move(d_word, dist)
                instrs.append(txt)
                think_lines.append(f"Step {len(instrs)}: {txt} Position becomes ({x}, {y}).")
        else:
            # Turn to cancel x, then turn to cancel y.
            for target_dir_name, dist in [
                ("West" if x > 0 else "East", abs(x)),
                ("South" if y > 0 else "North", abs(y)),
            ]:
                if dist == 0:
                    continue
                target_idx = _DIRS.index(target_dir_name)
                diff = (target_idx - facing_idx) % 4
                if diff == 1:
                    turn = "Turn right."
                elif diff == 2:
                    turn = "Turn around."
                elif diff == 3:
                    turn = "Turn left."
                else:
                    turn = ""
                if turn:
                    facing_idx = target_idx
                    instrs.append(turn)
                    think_lines.append(
                        f"Step {len(instrs)}: {turn} Now at ({x}, {y}) facing {_DIRS[facing_idx]}."
                    )
                unit = "step" if dist == 1 else "steps"
                txt = f"Take {dist} {unit} forward."
                _apply_rel_move("forward", dist)
                instrs.append(txt)
                think_lines.append(
                    f"Step {len(instrs)}: {txt} Position becomes ({x}, {y}) facing {_DIRS[facing_idx]}."
                )

    returned = (x == 0 and y == 0)
    ans_str = "Yes" if returned else "No"
    if difficulty == "hard":
        think_lines.append(
            f"Final coordinates are ({x}, {y}). "
            f"Check if x == 0 ({x == 0}) and y == 0 ({y == 0}) -> {ans_str}."
        )
    else:
        think_lines.append(
            f"Final position is ({x}, {y}), which is "
            f"{'the starting point (0, 0)' if returned else 'not (0, 0)'}. Answer: {ans_str}."
        )

    prefix = (
        "If you follow these instructions, do you return to the starting point? "
        + ("Always face forward. " if always_forward else "")
    )
    q = prefix + " ".join(instrs)
    prompt = format_task_prompt("bbh_nav", q)
    return VerifiableExample(
        family="navigation",
        eval_task="bbh_nav",
        question=q,
        prompt=prompt,
        think="\n".join(think_lines),
        final_answer=ans_str,
        target=ans_str,
        difficulty=difficulty,
    )


# ---------------------------------------------------------------------------
# 5. Programmatic 3-Object Swap Tracking Generator (BBH track3 style)
# ---------------------------------------------------------------------------


_TRACK_SCENARIOS = (
    ("playing a game", "ball", ["red ball", "blue ball", "green ball", "yellow ball", "white ball"]),
    ("in a book club", "book", ["Moby Dick", "The Odyssey", "Dune", "Hamlet", "1984"]),
    ("at a gift exchange", "gift", ["red present", "gold box", "silver bag", "blue ribbon", "green parcel"]),
    ("trying on hats", "hat", ["red cap", "blue beret", "green beanie", "black fedora", "white sunhat"]),
)


def generate_object_tracking_example(
    rng: random.Random,
    difficulty: str = "medium",
) -> VerifiableExample:
    """Generate a 3-object swap tracking problem with verified state-table CoT."""
    n_swaps = {
        "easy": rng.randint(2, 3),
        "medium": rng.randint(4, 5),
        "hard": rng.randint(6, 8),
    }.get(difficulty, 4)

    people = rng.sample(_NAMES, 3)
    activity, item_noun, item_pool = rng.choice(_TRACK_SCENARIOS)
    items = rng.sample(item_pool, 3)

    state = dict(zip(people, items))
    init_desc = (
        f"{people[0]}, {people[1]}, and {people[2]} are {activity}. "
        f"At the start, {people[0]} has the {state[people[0]]}, "
        f"{people[1]} has the {state[people[1]]}, and "
        f"{people[2]} has the {state[people[2]]}."
    )

    swap_sentences: list[str] = []
    think_lines: list[str] = [
        f"Initial state: {people[0]}={state[people[0]]}, {people[1]}={state[people[1]]}, {people[2]}={state[people[2]]}."
    ]
    prev_pair: Optional[tuple[str, str]] = None
    for si in range(1, n_swaps + 1):
        p1, p2 = rng.sample(people, 2)
        if prev_pair is not None and {p1, p2} == set(prev_pair):
            # Avoid immediate back-and-forth duplicate swap
            others = [p for p in people if p not in prev_pair]
            p2 = others[0]
        prev_pair = (p1, p2)
        state[p1], state[p2] = state[p2], state[p1]
        swap_sentences.append(f"Next, {p1} and {p2} trade their {item_noun}s.")
        think_lines.append(
            f"Swap {si} ({p1} <-> {p2}): "
            f"{people[0]}={state[people[0]]}, {people[1]}={state[people[1]]}, {people[2]}={state[people[2]]}."
        )

    queried = rng.choice(people)
    correct_item = state[queried]
    opt_items = list(items)
    rng.shuffle(opt_items)
    letters = ("A", "B", "C")
    correct_letter = letters[opt_items.index(correct_item)]
    opts_str = "\n".join(f"({ltr}) the {itm}" for ltr, itm in zip(letters, opt_items))

    q = (
        f"{init_desc} "
        + " ".join(swap_sentences)
        + f" At the end, {queried} has\nOptions:\n{opts_str}"
    )
    if difficulty == "hard":
        think_lines.append(
            f"Verify final assignment for {queried}: {queried} holds the {correct_item}."
        )
        think_lines.append(
            f"Match against options: ({correct_letter}) is 'the {correct_item}'."
        )
    else:
        think_lines.append(
            f"At the end, {queried} has the {correct_item}, which is option ({correct_letter})."
        )

    prompt = format_task_prompt("bbh_track3", q)
    options = parse_bbh_options(q)
    ans_str = f"({correct_letter})"
    return VerifiableExample(
        family="object_tracking",
        eval_task="bbh_track3",
        question=q,
        prompt=prompt,
        think="\n".join(think_lines),
        final_answer=ans_str,
        target=ans_str,
        difficulty=difficulty,
        options=options,
    )


_GENERATORS = {
    "arithmetic": generate_arithmetic_example,
    "word_math": generate_word_math_example,
    "bool_logic": generate_bool_logic_example,
    "navigation": generate_navigation_example,
    "object_tracking": generate_object_tracking_example,
}

# Explicit easy-to-hard curriculum tiers:
#   tier=1: 1-step arithmetic & simple single-op word problems
#   tier=2: 2-step SVAMP-style word problems & simple equations/logic
#   tier=3: multi-step GSM8K-style, BBH bool/nav/track3
TIER_FAMILIES: dict[int, tuple[str, ...]] = {
    1: ("arithmetic", "word_math"),
    2: ("arithmetic", "word_math", "bool_logic"),
    3: SYNTHETIC_TASK_FAMILIES,
}


def curriculum_tier_weights(step_frac: float) -> tuple[float, float, float]:
    """Return `(w_tier1, w_tier2, w_tier3)` sampling weights for `step_frac` in `[0, 1]`.

    - First 30% (`0.0 -> 0.30`): mostly tier 1 + 2 (90% -> 75%) so a 50M model gets
      >0% pass@8 immediately instead of hitting a zero-variance wall.
    - Mid-run (`0.30 -> 0.70`): smoothly ramps to the full tier 1+2+3 mix.
    - Final 30% (`0.70 -> 1.00`): full mix `(0.15, 0.35, 0.50)` retaining easy/medium
      tasks to prevent forgetting while emphasizing GSM8K/BBH difficulty.
    """
    f = max(0.0, min(1.0, float(step_frac)))
    if f <= 0.30:
        t = f / 0.30
        w1 = 0.55 + (0.35 - 0.55) * t
        w2 = 0.35 + (0.40 - 0.35) * t
        w3 = 0.10 + (0.25 - 0.10) * t
    elif f <= 0.70:
        t = (f - 0.30) / 0.40
        w1 = 0.35 + (0.15 - 0.35) * t
        w2 = 0.40 + (0.35 - 0.40) * t
        w3 = 0.25 + (0.50 - 0.25) * t
    else:
        w1, w2, w3 = 0.15, 0.35, 0.50
    return (round(w1, 6), round(w2, 6), round(w3, 6))


def _generate_tier1_arithmetic(rng: random.Random) -> VerifiableExample:
    """Tier 1: single-operation integer arithmetic (`a op b`)."""
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        a = rng.randint(5, 95)
        b = rng.randint(4, 85)
    elif op == "-":
        a = rng.randint(20, 120)
        b = rng.randint(4, a - 1)
    else:
        a = rng.randint(3, 19)
        b = rng.randint(2, 12)
    ans = _eval_binary(op, a, b)
    q = f"Compute the exact value of: {a} {op} {b}"
    think = (
        f"Compute {a} {op} {b}.\n"
        f"{a} {op} {b} = {ans}.\n"
        f"The answer is {ans}."
    )
    ans_str = str(ans)
    return VerifiableExample(
        family="arithmetic",
        eval_task="gsm8k",
        question=q,
        prompt=format_task_prompt("gsm8k", q),
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty="easy",
        tier=1,
    )


def _generate_tier1_word_math(rng: random.Random) -> VerifiableExample:
    """Tier 1: single-operation word problem (add, subtract, multiply, or exact divide)."""
    name = rng.choice(_NAMES)
    plural, singular = rng.choice(_ITEMS)
    tmpl = rng.randint(0, 3)
    if tmpl == 0:
        a = rng.randint(8, 65)
        b = rng.randint(5, 45)
        ans = a + b
        q = f"{name} had {a} {plural} and bought {b} more {plural}. How many {plural} does {name} have now?"
        think = f"Add the starting count and the bought count: {a} + {b} = {ans}."
    elif tmpl == 1:
        a = rng.randint(20, 90)
        b = rng.randint(4, a - 2)
        ans = a - b
        q = f"{name} had {a} {plural} and gave {b} {plural} to a friend. How many {plural} does {name} have left?"
        think = f"Subtract the {plural} given away: {a} - {b} = {ans}."
    elif tmpl == 2:
        boxes = rng.randint(2, 12)
        per_box = rng.randint(3, 12)
        ans = boxes * per_box
        q = f"{name} has {boxes} boxes with {per_box} {plural} in each box. How many {plural} does {name} have in total?"
        think = f"Multiply the number of boxes by {plural} per box: {boxes} * {per_box} = {ans}."
    else:
        groups = rng.randint(2, 9)
        each = rng.randint(3, 15)
        total = groups * each
        ans = each
        q = f"{name} divided {total} {plural} equally into {groups} bags. How many {plural} are in each bag?"
        think = f"Divide {total} {plural} equally into {groups} bags: {total} / {groups} = {ans}."

    ans_str = str(ans)
    return VerifiableExample(
        family="word_math",
        eval_task="gsm8k",
        question=q,
        prompt=format_task_prompt("gsm8k", q),
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty="easy",
        tier=1,
    )


def _generate_tier2_arithmetic(rng: random.Random) -> VerifiableExample:
    """Tier 2: two-step arithmetic or simple linear equation (`a * x + b = c`)."""
    if rng.random() < 0.35:
        a = rng.randint(2, 9)
        x_val = rng.randint(3, 18)
        b = rng.randint(4, 35)
        c = a * x_val + b
        q = f"Solve for x: {a} * x + {b} = {c}"
        rhs_sub = c - b
        think = (
            f"Subtract {b} from both sides: {c} - {b} = {rhs_sub}.\n"
            f"Divide by {a}: {rhs_sub} / {a} = {x_val}.\n"
            f"So x = {x_val}."
        )
        ans_str = str(x_val)
        return VerifiableExample(
            family="arithmetic",
            eval_task="gsm8k",
            question=q,
            prompt=format_task_prompt("gsm8k", q),
            think=think,
            final_answer=f"#### {ans_str}",
            target=ans_str,
            difficulty="medium",
            tier=2,
        )

    op1 = rng.choice(["+", "-", "*"])
    op2 = rng.choice(["+", "-"])
    if op1 == "*":
        a = rng.randint(4, 20)
        b = rng.randint(3, 12)
    else:
        a = rng.randint(15, 95)
        b = rng.randint(6, 55)
    v1 = _eval_binary(op1, a, b)
    c = rng.randint(4, 65)
    ans = _eval_binary(op2, v1, c)
    expr = f"({a} {op1} {b}) {op2} {c}"
    q = f"Compute the exact value of: {expr}"
    think = (
        f"Evaluate inside parentheses first.\n"
        f"Step 1: {a} {op1} {b} = {v1}.\n"
        f"Step 2: {v1} {op2} {c} = {ans}.\n"
        f"So the answer is {ans}."
    )
    ans_str = str(ans)
    return VerifiableExample(
        family="arithmetic",
        eval_task="gsm8k",
        question=q,
        prompt=format_task_prompt("gsm8k", q),
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty="medium",
        tier=2,
    )


def _generate_tier2_word_math(rng: random.Random) -> VerifiableExample:
    """Tier 2: genuine two-step SVAMP-style word problem (never 1-step)."""
    name = rng.choice(_NAMES)
    plural, _ = rng.choice(_ITEMS)
    tmpl = rng.randint(0, 2)
    if tmpl == 0:
        # 2-step: start + bought - gave
        start = rng.randint(15, 85)
        bought = rng.randint(8, 45)
        gave = rng.randint(5, start + bought - 3)
        after_buy = start + bought
        ans = after_buy - gave
        q = (
            f"{name} had {start} {plural}. {name} bought {bought} more {plural} "
            f"and then gave {gave} {plural} to a friend. How many {plural} does {name} have now?"
        )
        think = (
            f"Start with {start} {plural}.\n"
            f"Step 1: After buying {bought} more: {start} + {bought} = {after_buy}.\n"
            f"Step 2: After giving away {gave}: {after_buy} - {gave} = {ans}."
        )
    elif tmpl == 1:
        # 2-step: boxes * per_box + extra
        boxes = rng.randint(3, 12)
        per_box = rng.randint(4, 15)
        extra = rng.randint(2, 25)
        in_boxes = boxes * per_box
        ans = in_boxes + extra
        q = (
            f"{name} has {boxes} boxes with {per_box} {plural} in each box, "
            f"plus {extra} loose {plural}. How many {plural} does {name} have in total?"
        )
        think = (
            f"Step 1: Count the {plural} inside the boxes: {boxes} * {per_box} = {in_boxes}.\n"
            f"Step 2: Add the {extra} loose {plural}: {in_boxes} + {extra} = {ans}."
        )
    else:
        # 2-step: collect from two piles then divide equally
        groups = rng.randint(3, 8)
        each = rng.randint(4, 15)
        total = groups * each
        part1 = rng.randint(5, total - 5)
        part2 = total - part1
        ans = each
        q = (
            f"{name} collected {part1} {plural} in the morning and {part2} {plural} in the afternoon, "
            f"then divided all of them equally into {groups} bags. How many {plural} are in each bag?"
        )
        think = (
            f"Step 1: Find the total {plural}: {part1} + {part2} = {total}.\n"
            f"Step 2: Divide equally into {groups} bags: {total} / {groups} = {ans}."
        )

    ans_str = str(ans)
    return VerifiableExample(
        family="word_math",
        eval_task="gsm8k",
        question=q,
        prompt=format_task_prompt("gsm8k", q),
        think=think,
        final_answer=f"#### {ans_str}",
        target=ans_str,
        difficulty="medium",
        tier=2,
    )


def generate_tiered_example(
    rng: random.Random,
    tier: int,
    family: Optional[str] = None,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_retries: int = 256,
) -> VerifiableExample:
    """Generate one contamination-free verifiable example for explicit curriculum `tier` (1, 2, or 3)."""
    tier_i = int(tier)
    if tier_i not in TIER_FAMILIES:
        raise ValueError(f"Unsupported curriculum tier: {tier!r} (expected 1, 2, or 3)")
    allowed_fams = TIER_FAMILIES[tier_i]

    for _ in range(max_retries):
        fam = family or rng.choice(allowed_fams)
        if fam not in _GENERATORS:
            raise ValueError(f"Unknown synthetic task family: {fam}")

        if tier_i == 1:
            if fam == "arithmetic":
                ex = _generate_tier1_arithmetic(rng)
            elif fam == "word_math":
                ex = _generate_tier1_word_math(rng)
            else:
                ex = _GENERATORS[fam](rng, difficulty="easy")
                ex.tier = 1
        elif tier_i == 2:
            if fam == "arithmetic":
                ex = _generate_tier2_arithmetic(rng)
            elif fam == "word_math":
                ex = _generate_tier2_word_math(rng)
            elif fam == "bool_logic":
                ex = generate_bool_logic_example(rng, difficulty="easy")
                ex.tier = 2
            else:
                ex = _GENERATORS[fam](rng, difficulty="easy")
                ex.tier = 2
        else:
            if fam in ("arithmetic", "word_math", "bool_logic"):
                diff = rng.choices(["medium", "hard"], weights=[0.55, 0.45], k=1)[0]
            else:
                diff = rng.choices(["easy", "medium", "hard"], weights=[0.25, 0.45, 0.30], k=1)[0]
            ex = _GENERATORS[fam](rng, difficulty=diff)
            ex.tier = 3

        if contamination_filter is None or not contamination_filter.is_contaminated(ex.question):
            return ex
    raise RuntimeError("Failed to generate a non-contaminated tiered synthetic example after retries")


def generate_verifiable_example(
    rng: random.Random,
    family: Optional[str] = None,
    difficulty: Optional[str] = None,
    contamination_filter: Optional[ContaminationFilter] = None,
    max_retries: int = 256,
    tier: Optional[int] = None,
) -> VerifiableExample:
    """Generate one contamination-free verifiable reasoning example."""
    if tier is not None:
        return generate_tiered_example(
            rng,
            tier=tier,
            family=family,
            contamination_filter=contamination_filter,
            max_retries=max_retries,
        )
    for _ in range(max_retries):
        fam = family or rng.choice(SYNTHETIC_TASK_FAMILIES)
        if fam not in _GENERATORS:
            raise ValueError(f"Unknown synthetic task family: {fam}")
        diff = difficulty or rng.choices(["easy", "medium", "hard"], weights=[0.35, 0.40, 0.25], k=1)[0]
        ex = _GENERATORS[fam](rng, difficulty=diff)
        ex.tier = {"easy": 1, "medium": 2, "hard": 3}.get(diff, 2)
        if contamination_filter is None or not contamination_filter.is_contaminated(ex.question):
            return ex
    raise RuntimeError("Failed to generate a non-contaminated synthetic example after retries")


# ---------------------------------------------------------------------------
# Verifiable GRPO Reward Suite (Correctness + Format + Adaptive Length + Anti-Loop)
# ---------------------------------------------------------------------------


_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)

# P1 reward-DoS guard: `Decimal("1e999999")` is finite, so eval_reasoning.normalize_number
# proceeds to `str(int(val))`, which raises ValueError (int_max_str_digits) or OOMs while
# materializing the integer. Numeric inputs beyond these bounds are rejected as "no number".
_MAX_SAFE_NUMERIC_CHARS = 64
_MAX_SAFE_SCI_EXPONENT = 12
# Scientific notation requires a preceding digit so prose words like "case20"/"line100"
# (letter before 'e') are never falsely flagged.
_SCIENTIFIC_NOTATION_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.?\d*|\.\d+)[eE][-+]?\d+")
_NUMERIC_CHARS_RE = re.compile(r"^[\s\d.,+$€£%()\[\]{}\"'-]+$")
# Power expressions are judged by exponent MAGNITUDE (not digit count) so legitimate
# answers like `2^{2024}` stay allowed while `10**(50000)` / `2^{99999}` are rejected.
_MAX_SAFE_POWER_EXPONENT = 10000
_POWER_RE = re.compile(r"(?:\*\*|\^)\s*[+-]*\s*[\(\{]?\s*([-+]?\d+)")
_NESTED_POWER_RE = re.compile(r"(?:\*\*|\^)\s*[+-]*\s*[\(\{][^)\}]*[\*\^]")
# Factorials with large N (N > 200 or 3+ digits) can hang sympy simplification.
_MAX_SAFE_FACTORIAL_N = 200
_FACTORIAL_FUNC_RE = re.compile(r"factorial\s*\(\s*([-+]?\d+)\s*\)", re.IGNORECASE)
_FACTORIAL_BANG_RE = re.compile(r"(\d+)\s*!")
# Digit runs beyond the int_max_str_digits comfort zone crash str(int(...)).
_LONG_DIGIT_RUN_RE = re.compile(r"\d{65,}")
# Right-chained power towers without grouping (e.g. `9**9**9`, `a^b^c`).
_RIGHT_CHAINED_POWER_RE = re.compile(
    r"(?:\*\*|\^)\s*[+-]*\s*(?:[A-Za-z0-9_.]+)\s*(?:\*\*|\^)"
)
# SymPy function calls are only safe for a small whitelist of math basics; any other
# attached `word(` (binomial, gamma, fibonacci, lucas, rf, ff, subfactorial, bell,
# bernoulli, catalan, harmonic, prime, factorint, summation, product, ...) can hang
# or explode inside parse_expr(evaluate=True). `factorial` is whitelisted here because
# _dangerous_factorial already rejects it by N magnitude (N > 200 or 3+ digits).
_SAFE_FUNC_NAMES = frozenset(
    {
        "sqrt", "sin", "cos", "tan", "log", "ln", "exp", "abs",
        "frac", "dfrac", "tfrac", "left", "right", "text", "mathrm",
        "factorial",
    }
)
# Known dangerous SymPy / Python callables that must be rejected even with a space
# before `(` (e.g. `binomial (200000, 100000)`), while ordinary prose like
# `So the answer (in dollars) is 11` or `Option (B) 11` stays allowed.
_DANGEROUS_SPACED_FUNC_NAMES = frozenset(
    {
        "fac", "factorial2", "binomial", "gamma", "fibonacci", "lucas", "tribonacci",
        "rf", "ff", "risingfactorial", "fallingfactorial", "subfactorial",
        "primorial", "bell", "bernoulli", "catalan", "harmonic", "stirling",
        "euler", "partition", "partitions", "npartitions", "multinomial", "mobius",
        "totient", "divisors", "prime", "primerange", "nextprime", "prevprime",
        "isprime", "factor", "factorint", "sum", "summation", "product", "pow",
        "poly", "matrix", "zeta", "polylog", "lerchphi", "hyper", "meijerg",
        "expand", "simplify", "integrate", "integral", "derivative", "limit",
        "series", "solve", "nsolve", "evalf", "sympify", "parse_expr", "range",
        "eval", "exec", "compile", "open", "getattr", "__import__",
    }
)
_ATTACHED_FUNC_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\(")
_SPACED_FUNC_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+\(")


def _decimal_preprocessed(s: str) -> str:
    """Mirror eval_reasoning.normalize_number's preprocessing (strips spaces, commas,
    and currency signs) so guard scans see what Decimal would actually parse:
    '1 e -100000', '1$e-100000', '1e-1,000,000' all become dangerous tokens."""
    return s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace(" ", "")


def _huge_sci_exponent(text: str) -> bool:
    """True when ANY scientific-notation token in `text` has a huge exponent.

    Iterates every match (finditer), so `1e1 + 1e999999` is caught by the second token.
    """
    for m in _SCIENTIFIC_NOTATION_RE.finditer(text):
        token = m.group(0)
        idx = max(token.rfind("e"), token.rfind("E"))
        try:
            if abs(int(token[idx + 1 :])) > _MAX_SAFE_SCI_EXPONENT:
                return True
        except ValueError:
            return True
    return False


def _dangerous_power(text: str) -> bool:
    """True for nested powers (`9**(9**9)`, `9^{9^9}`) or huge exponent magnitudes."""
    if _NESTED_POWER_RE.search(text):
        return True
    for m in _POWER_RE.finditer(text):
        try:
            if abs(int(m.group(1))) > _MAX_SAFE_POWER_EXPONENT:
                return True
        except ValueError:
            return True
    return False


def _dangerous_factorial(text: str) -> bool:
    """True for factorial(N) / N! with large N (N > 200 or 3+ digits)."""
    for regex in (_FACTORIAL_FUNC_RE, _FACTORIAL_BANG_RE):
        for m in regex.finditer(text):
            try:
                n = int(m.group(1))
            except ValueError:
                return True
            if n > _MAX_SAFE_FACTORIAL_N or len(m.group(1).lstrip("+-")) >= 3:
                return True
    return False


def _has_power_op(text: str) -> bool:
    return "**" in text or "^" in text


def _chained_power(text: str) -> bool:
    """True when a candidate contains chained or nested power operators
    (e.g. `9**9**9`, `(10**999)**999`, `9^{9^9}`, `9**(9**9)`), which can hang
    sympy even when every individual exponent is small. Additive or separate
    powers such as `(x+1)^2 + (x-1)^2` or `x^2 + y^2` are allowed."""
    if not _has_power_op(text):
        return False
    if _RIGHT_CHAINED_POWER_RE.search(text):
        return True
    n = len(text)
    pairs = {"(": ")", "{": "}"}
    i = 0
    while i < n:
        ch = text[i]
        if ch in pairs:
            close_ch = pairs[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] == ch:
                    depth += 1
                elif text[j] == close_ch:
                    depth -= 1
                j += 1
            inner = text[i + 1 : j - 1] if depth == 0 else text[i + 1 :]
            # Preceding power operator (skipping whitespace and unary +/-): e.g. `9**(9)`, `9**+(9**9)`
            k = i - 1
            while k >= 0 and (text[k].isspace() or text[k] in "+-"):
                k -= 1
            prev_is_pow = (k >= 0 and text[k] == "^") or (k >= 1 and text[k - 1 : k + 1] == "**")
            # Trailing power operator: e.g. `(9)**9`, `(10**999)**999`
            next_is_pow = False
            if depth == 0:
                m = j
                while m < n and text[m].isspace():
                    m += 1
                next_is_pow = (m < n and text[m] == "^") or (m + 1 < n and text[m : m + 2] == "**")
            # Reject both grouped power chains (`9**(9)**9`, `9^{9}^{9}`) and
            # nested powers inside a grouped base or exponent (`(10**999)**999`, `9**-(9**9)`).
            if (prev_is_pow and next_is_pow) or (_has_power_op(inner) and (prev_is_pow or next_is_pow)):
                return True
        i += 1
    return False


def _dangerous_func_call(text: str) -> bool:
    """True when `text` calls a function outside the safe math whitelist.

    Attached `word(` calls are checked against `_SAFE_FUNC_NAMES`; spaced
    `word (` sequences are only rejected when `word` is a known dangerous
    SymPy/Python callable, so ordinary prose such as `the answer (in dollars) is 11`
    or `Option (B) 11` is never falsely flagged."""
    for m in _ATTACHED_FUNC_CALL_RE.finditer(text):
        if m.group(1).lower() not in _SAFE_FUNC_NAMES:
            return True
    for m in _SPACED_FUNC_CALL_RE.finditer(text):
        if m.group(1).lower() in _DANGEROUS_SPACED_FUNC_NAMES:
            return True
    return False


def is_safe_numeric_input(raw: Any) -> bool:
    """True when `raw` is small enough to normalize without DoS/crash risk.

    Rejects scientific notation with huge exponents (e.g. `1e999999`, both signs,
    including whitespace/comma/currency-disguised forms like `1 e -100000` or
    `1e-1,000,000`) and over-long numeric-looking strings. Long prose is left alone
    (Decimal rejects it harmlessly with InvalidOperation), and prose words like
    "case20" are never flagged (the exponent regex requires a preceding digit).
    """
    s = str(raw).strip()
    if not s:
        return False
    if has_dangerous_numerics(s):
        return False
    if len(_decimal_preprocessed(s)) > _MAX_SAFE_NUMERIC_CHARS and _NUMERIC_CHARS_RE.match(s):
        return False
    return True


def has_dangerous_numerics(text: str) -> bool:
    """True when `text` contains numeric patterns that can OOM/hang reward scoring.

    Scans both the raw text and its Decimal-preprocessed form (spaces/commas/currency
    stripped) for: huge-exponent scientific notation (both signs), power towers with
    huge, nested, or chained (>= 2 operators) exponents, large factorials, non-
    whitelisted function calls (binomial(, gamma(, ...), and over-long digit runs.
    Scope this to the extracted answer candidate, never the full <think> CoT prose
    (which may legitimately cite 6.022e23 or 2^{2024}).
    """
    if not text:
        return False
    # Check function calls on the original text only; _decimal_preprocessed strips
    # spaces, which would falsely turn prose like "answer (in dollars)" into "answer(".
    if _dangerous_func_call(text):
        return True
    for variant in (text, _decimal_preprocessed(text)):
        if not variant:
            continue
        if _LONG_DIGIT_RUN_RE.search(variant):
            return True
        if _huge_sci_exponent(variant):
            return True
        if _dangerous_power(variant):
            return True
        if _chained_power(variant):
            return True
        if _dangerous_factorial(variant):
            return True
    return False


def safe_normalize_number(raw: Any) -> Optional[str]:
    """`normalize_number` guarded against degenerate huge/scientific inputs.

    Returns None (treated as "no numeric answer") instead of raising ValueError or
    OOMing on inputs like `1e999999` or 10k-digit strings.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not is_safe_numeric_input(s):
        return None
    try:
        return normalize_number(s)
    except Exception:
        return None


_RAW_HASH_RE = re.compile(r"####\s*([^\n]+)")
_RAW_ANSWER_IS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", re.IGNORECASE
)


def _raw_last_boxed(text: str) -> str:
    """Content of the last balanced `\\boxed{...}` with depth counting (mirrors
    eval_reasoning._extract_last_boxed; single-pass O(N) brace scan). Returns ""
    when absent or all unbalanced."""
    boxed = _er_extract_last_boxed(text)
    return boxed if boxed is not None else ""


_NUMERIC_GUARDED_TASKS = ("gsm8k", "svamp", "math500")
_PLAIN_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def tail_has_huge_plain_number(text: str) -> bool:
    """True when the extracted answer candidate contains an over-long plain digit
    run (normalize_number would choke on int->str).

    Scoped to the answer candidate itself (#### tail / \\boxed{} / "answer is" /
    last answer line), never arbitrary post-think prose or <think> CoT. Callers
    normally pass raw_answer_candidate(...) directly.
    """
    if not text:
        return False
    cleaned = strip_thinking(str(text))
    if not cleaned:
        return False
    hash_matches = _RAW_HASH_RE.findall(cleaned)
    if hash_matches:
        candidate = hash_matches[-1].strip()
    else:
        boxed = _raw_last_boxed(cleaned)
        if boxed:
            candidate = boxed
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            candidate = ""
            for line in reversed(lines):
                ans_m = _RAW_ANSWER_IS_RE.findall(line)
                if ans_m:
                    candidate = ans_m[-1].strip()
                    break
            if not candidate:
                candidate = lines[-1] if lines else ""
    for m in _PLAIN_NUM_RE.finditer(candidate):
        digits = re.sub(r"\D", "", _decimal_preprocessed(m.group(0)))
        if len(digits) > _MAX_SAFE_NUMERIC_CHARS:
            return True
    return False


_PURE_NUM_CAND_RE = re.compile(
    r"^[\s\$€£\"'`]*[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)%?[\"'`\s]*$"
)
_LATEX_FRAC_CHARS_RE = re.compile(r"^[\s+\-\.\d{},]+$")


def _looks_pure_latex_fraction(cand: str) -> bool:
    s = cand.strip()
    if not s:
        return False
    sign = s[0] in "+-"
    body = s[1:] if sign else s
    for macro in ("\\dfrac", "\\tfrac", "\\frac"):
        if body.startswith(macro):
            rest = body[len(macro) :]
            rest = rest.replace("\\frac", "").replace("\\dfrac", "").replace("\\tfrac", "")
            return bool(rest) and bool(_LATEX_FRAC_CHARS_RE.match(rest))
    return False


def _narrow_numeric_candidate(raw: str) -> str:
    """Return the raw substring normalize_number/_last_number_in would evaluate.

    Pure numeric/scientific candidates and LaTeX fractions stay whole so the DoS
    guard sees dangerous exponents. Otherwise mirror the last-number fallback, so
    trailing prose like `42, see fig(2)` narrows to `2` instead of letting the
    prose function call `fig(` trip dangerous-numerics.
    """
    cand = str(raw or "").strip()
    if not cand:
        return ""
    if _PURE_NUM_CAND_RE.match(cand) or _looks_pure_latex_fraction(cand):
        return cand
    nums = _ER_NUM_RE.findall(cand)
    if nums:
        return nums[-1]
    return cand


def raw_answer_candidate(eval_task: str, response: str) -> str:
    """Raw answer-candidate substring that downstream normalize_number/sympy would
    actually evaluate, mirroring each extractor's preference order (pure string
    scanning, no Decimal/sympy).

    gsm8k/svamp prefer the `####` tail over `\\boxed{}`; math500 prefers `\\boxed{}`
    over the `####` tail. Boxed/hash payloads are returned whole (so nested
    dangerous expressions are seen). The "answer is" and bare last-line fallbacks
    are narrowed to the numeric candidate that extraction would evaluate, keeping
    trailing prose such as `fig(2)` out of the dangerous-numerics guard. bbh_*/
    mmlu_pro never reach numeric evaluation, so they return "".
    """
    cleaned = strip_thinking(response or "")
    if not cleaned:
        return ""
    if eval_task in ("gsm8k", "svamp"):
        hash_matches = _RAW_HASH_RE.findall(cleaned)
        if hash_matches:
            return hash_matches[-1].strip()
        boxed = _raw_last_boxed(cleaned)
        if boxed:
            return boxed
    elif eval_task == "math500":
        boxed = _raw_last_boxed(cleaned)
        if boxed:
            return boxed
        hash_matches = _RAW_HASH_RE.findall(cleaned)
        if hash_matches:
            return hash_matches[-1].strip()
    else:
        return ""
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for line in reversed(lines):
        ans_m = _RAW_ANSWER_IS_RE.findall(line)
        if ans_m:
            return _narrow_numeric_candidate(ans_m[-1].strip())
    return _narrow_numeric_candidate(lines[-1]) if lines else ""


def _non_think_word_count(text: str) -> tuple[int, int]:
    """(words outside the single valid <think>...</think> block, number of </think> tags).

    Counts every CoT-bypass region: pre-<think> text, text between multiple think tags,
    post-</think> text, or the full text when no valid single think block exists. The
    short final-answer line is covered by the caller's word budget.
    """
    text = text or ""
    opens = list(_OPEN_THINK_RE.finditer(text))
    closes = list(_CLOSE_THINK_RE.finditer(text))
    if len(opens) == 1 and len(closes) == 1 and opens[0].end() <= closes[0].start():
        outside = text[: opens[0].start()] + " " + text[closes[0].end() :]
    else:
        outside = text
    return len(outside.split()), len(closes)
_FINAL_HASH_NUM_RE = re.compile(r"####\s*[^\n]+")


@dataclass
class RewardBreakdown:
    """Decomposed reward for a single GRPO rollout."""

    total: float
    correct: bool
    correct_reward: float
    format_ok: bool
    format_reward: float
    length_penalty: float
    loop_detected: bool
    unclosed_think: bool
    loop_penalty: float
    pred: Optional[str]
    think_tokens: int
    total_tokens: int
    partial_credit: float = 0.0


_CHAR_SINGLE_REPEAT_RE = re.compile(r"(.)\1{23,}")
_MAX_REPEAT_PERIOD = 80
_NUMERIC_LITERAL_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_.])"
)


def _span_is_normalizable_number(line: str, start: int, end: int) -> bool:
    """True when [start, end) lies inside a valid normalizable numeric literal."""
    for m in _NUMERIC_LITERAL_SPAN_RE.finditer(line):
        if m.start() <= start and m.end() >= end:
            return normalize_number(m.group(0)) is not None
    return False


def _has_repeated_substring_loop(text: str) -> bool:
    """Linear-time detector for a non-whitespace substring of length 2..80 repeated >=5 times
    consecutively on a single line with total length >=30 (matches `(.{2,80}?)\1{4,}`).

    Whitespace/punctuation-only repeated runs are exempt; the period is capped at 80.
    """
    for ln in text.splitlines():
        n = len(ln)
        if n < 30:
            continue
        # Any valid match has L in [2, _MAX_REPEAT_PERIOD], k >= 5, k*L >= 30, so
        # at least 19 consecutive positions satisfy mask equality; stepping by 16
        # guarantees hitting every valid match.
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
                        span_end = left + total_len
                        if not any(ch.isalnum() for ch in unit):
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
    """Detect degenerate n-gram, line, or character/substring repetition loops."""
    if not text:
        return False
    # 0. Character-level / repeated-substring loop check (catches single-line / no-space loops
    #    that otherwise bypass word-based n-gram checks). Exempt whitespace/punctuation-only
    #    runs and valid normalizable digit literals (e.g. a 25-digit numeric answer).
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

    # 1. Identical non-trivial line repeated >= 4 times
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if lines:
        top_line_cnt = Counter(lines).most_common(1)[0][1]
        if top_line_cnt >= 4:
            return True

    # 2. Long single-token (no-space) character n-gram repetition check
    words = re.findall(r"\S+", text.lower())
    for tok in words:
        if len(tok) >= 64:
            c_ngrams = [tok[i : i + 8] for i in range(len(tok) - 7)]
            c_counts = Counter(c_ngrams)
            if c_counts.most_common(1)[0][1] >= max_ngram_repeats:
                return True
            if (len(c_counts) / max(1, len(c_ngrams))) < min_unique_ngram_ratio:
                return True

    # 3. Word n-gram repetition check (8-grams repeated >= 5 times catches stuck loops
    #    without false-positiving on legitimate 8-10 step navigation/state-tracking traces)
    if len(words) < ngram_size * 2:
        return False
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    counts = Counter(ngrams)
    if counts.most_common(1)[0][1] >= max_ngram_repeats:
        return True

    # 4. Low unique n-gram diversity on longer responses (catches subtle multi-sentence cycles)
    if len(words) >= min_words_for_ratio:
        uniq_ratio = len(counts) / max(1, len(ngrams))
        if uniq_ratio < min_unique_ngram_ratio:
            return True
    return False


THINK_MODES = ("none", "optional", "required")


def _think_inner_is_meaningful(think_inner: str) -> bool:
    """Reject degenerate toy think blocks like `abcd` that gamed the >=4-char floor.

    Requires at least 4 non-space chars, alphanumeric content, and either >=2
    word tokens or an equation-like operator expression (e.g. `2+2=4`).
    """
    s = (think_inner or "").strip()
    if len(s) < 4:
        return False
    if not re.search(r"[A-Za-z0-9]", s):
        return False
    tokens = re.findall(r"[A-Za-z0-9_]+", s)
    if len(tokens) >= 2:
        return True
    if re.search(r"[+\-*/=<>^%]", s) and re.search(r"[A-Za-z0-9]", s):
        return True
    return False


def _answer_format_ok(eval_task: str, tail: str) -> bool:
    """Task-specific final-answer format check on think-stripped tail text."""
    if not tail:
        return False
    if eval_task in ("gsm8k", "svamp"):
        hash_matches = re.findall(r"####\s*([^\n]+)", tail)
        return bool(hash_matches) and (
            safe_normalize_number(hash_matches[-1].strip()) is not None
        )
    if eval_task in ("bbh_bool", "bbh_nav", "bbh_track3"):
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if not lines:
            return False
        last_line = lines[-1]
        if eval_task == "bbh_bool":
            line_ok = (
                last_line.rstrip(".") in ("True", "False")
                or _strict_bool_line(last_line) is not None
            )
        elif eval_task == "bbh_nav":
            line_ok = (
                last_line.rstrip(".") in ("Yes", "No")
                or _strict_yes_no_line(last_line) is not None
            )
        else:
            line_ok = bool(re.fullmatch(r"\([ABC]\)\.?", last_line)) or (
                _strict_choice_line(last_line, "ABC") is not None
            )
        if not line_ok:
            return False
        # Prevent dual-answer format exploitation where an earlier \boxed{...} overrides
        # the last-line answer checked above.
        if _raw_last_boxed(tail):
            return extract_answer(eval_task, tail) == extract_answer(eval_task, last_line)
        return True
    return bool(tail)


def has_valid_closed_think(response: str) -> bool:
    """True when the response opens exactly one <think> at the start and closes it.

    The block must open at the first non-whitespace position, close after it, and
    contain meaningful content (not a toy `abcd` block), matching the structure
    `analyze_think_format` requires before awarding the format bonus.
    """
    text = response or ""
    opens = list(_OPEN_THINK_RE.finditer(text))
    closes = list(_CLOSE_THINK_RE.finditer(text))
    if len(opens) != 1 or len(closes) != 1:
        return False
    if opens[0].end() > closes[0].start():
        return False
    if opens[0].start() != len(text) - len(text.lstrip()):
        return False
    return _think_inner_is_meaningful(text[opens[0].end() : closes[0].start()])


def analyze_think_format(
    eval_task: str, response: str, think_mode: str = "optional"
) -> tuple[bool, bool, str]:
    """Check `<think>...</think>` structure and task-specific final answer format.

    `think_mode` controls how a response with NO <think> tags is judged:
      - "optional" (default, legacy): no think tags -> format_ok False.
      - "none": the plain answer format is the expected contract, so the tail is
        format-checked directly and a clean `steps -> #### N` response can earn
        the format bonus without any think tags.
      - "required": same format judgment as "optional" here;
        `score_grpo_response` additionally gates the correctness reward on a
        valid closed think block in this mode.
    An unclosed <think> is reported as (False, True, inner) in every mode.

    Returns:
      (format_ok, unclosed_think, think_inner_text)
    """
    if think_mode not in THINK_MODES:
        raise ValueError(
            f"Unknown think_mode {think_mode!r} (expected one of {THINK_MODES})"
        )
    text = response or ""
    opens = list(_OPEN_THINK_RE.finditer(text))
    closes = list(_CLOSE_THINK_RE.finditer(text))
    if not opens:
        if think_mode == "none":
            tail = strip_thinking(text).strip()
            return _answer_format_ok(eval_task, tail), False, ""
        return False, False, ""
    if not closes or closes[-1].start() < opens[-1].end():
        return False, True, text[opens[0].end() :].strip()
    if len(opens) != 1 or len(closes) != 1:
        # Multiple nested/reopened think blocks are messy
        return False, False, text[opens[0].end() : closes[0].start()].strip()
    if opens[0].start() != len(text) - len(text.lstrip()):
        # Require <think> to open at the start of the response so pre-<think> CoT
        # cannot earn full format_bonus with tiny think_tokens and bypass length_penalty.
        return False, False, text[opens[0].end() : closes[0].start()].strip()

    think_inner = text[opens[0].end() : closes[0].start()].strip()
    if not _think_inner_is_meaningful(think_inner):
        return False, False, think_inner

    tail = strip_thinking(text).strip()
    return _answer_format_ok(eval_task, tail), False, think_inner


_PROMPT_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_NUM_TOKEN_PAT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_ARITH_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_./×÷])"
    r"([-+]?" + _NUM_TOKEN_PAT + r"(?:\s*[+\-*/×÷]\s*[-+]?" + _NUM_TOKEN_PAT + r")+)"
    r"\s*=\s*"
    r"([-+]?" + _NUM_TOKEN_PAT + r")"
    r"(?![A-Za-z0-9_])"
)
_ARITH_TERM_RE = re.compile(r"[-+]?" + _NUM_TOKEN_PAT + r"|[+\-*/×÷]")


def _parse_float_clean(raw: str) -> Optional[float]:
    try:
        val = float(raw.replace(",", ""))
    except ValueError:
        return None
    if val != val or abs(val) > 1e12:  # reject NaN / Inf / huge values
        return None
    return val


def _eval_arith_chain(lhs_str: str) -> Optional[tuple[list[float], list[str], float]]:
    """Safely parse and evaluate an arithmetic expression chain `n0 op1 n1 [op2 n2 ...]`."""
    tokens: list[str] = []
    pos = 0
    s = lhs_str.strip()
    expect_num = True
    while pos < len(s):
        while pos < len(s) and s[pos].isspace():
            pos += 1
        if pos >= len(s):
            break
        if expect_num:
            m = re.match(r"[-+]?" + _NUM_TOKEN_PAT, s[pos:])
            if not m:
                return None
            tokens.append(m.group(0))
            pos += len(m.group(0))
            expect_num = False
        else:
            ch = s[pos]
            if ch not in "+-*/×÷":
                return None
            tokens.append("*" if ch == "×" else ("/" if ch == "÷" else ch))
            pos += 1
            expect_num = True

    if expect_num or len(tokens) < 3:
        return None

    nums: list[float] = []
    ops: list[str] = []
    for i, tok in enumerate(tokens):
        if i % 2 == 0:
            v = _parse_float_clean(tok)
            if v is None:
                return None
            nums.append(v)
        else:
            ops.append(tok)

    # Standard operator precedence: * and / left-to-right, then + and - left-to-right.
    val_stack = [nums[0]]
    op_stack: list[str] = []
    for op, nxt in zip(ops, nums[1:]):
        if op == "*":
            val_stack[-1] = val_stack[-1] * nxt
        elif op == "/":
            if abs(nxt) < 1e-9:
                return None
            val_stack[-1] = val_stack[-1] / nxt
        else:
            op_stack.append(op)
            val_stack.append(nxt)

    res = val_stack[0]
    for op, nxt in zip(op_stack, val_stack[1:]):
        res = (res + nxt) if op == "+" else (res - nxt)

    if res != res or abs(res) > 1e12:
        return None
    return nums, ops, res


_SINGLE_NUM_ALLOWED_CONSTANTS: tuple[float, ...] = (
    0.1,
    0.25,
    0.5,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    10.0,
    12.0,
    24.0,
    60.0,
    100.0,
    1000.0,
)


def _is_standard_math_constant(val: float, tol: float = 1e-6) -> bool:
    return any(abs(val - c) <= tol for c in _SINGLE_NUM_ALLOWED_CONSTANTS)


def _find_known_sources(
    val: float, known_entries: list[tuple[float, frozenset[int]]], tol: float = 1e-6
) -> Optional[frozenset[int]]:
    for kv, srcs in known_entries:
        if abs(val - kv) <= tol:
            return srcs
    return None


def _answer_numeric_value(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        v = float(s)
        if v == v and abs(v) <= 1e12:
            return v
    except ValueError:
        pass
    norm = safe_normalize_number(s)
    if norm is not None:
        try:
            v = float(norm)
            if v == v and abs(v) <= 1e12:
                return v
        except ValueError:
            pass
    return None


def compute_math_partial_credit(
    prompt: str,
    think_inner: str,
    *,
    max_partial_credit: float = 0.15,
    tier: Optional[int] = None,
    final_answer: Optional[str] = None,
    target: Optional[str] = None,
) -> float:
    """Compute small, hardened anti-hack intermediate-step partial credit for wrong math responses.

    Strictly capped at `<= min(0.15, max_partial_credit)`. Disabled on `tier == 1` (1-step
    problems). Only rewards verifiable, non-trivial arithmetic equations grounded in the
    prompt's numbers (or values derived from them in earlier verified steps).

    Anti-hack guards:
      - Disabled on `tier == 1`.
      - Parses full multi-op equations (`15 + 8 - 5 = 18`) with standard precedence instead
        of misparsing tails as wrong binary equations.
      - Rejects trivial identities (`+0`, `-0`, `*1`, `/1`, `*0`, `0+`, `0*`, `0/`),
        self-canceling ops (`a - a = 0`, `a / a = 1`), and trivial results `rhs in {0, 1}`.
      - Disallows reusing the same unordered operand pair across multiple equations/ops
        (blocks `17 + 9 = 26; 17 - 9 = 8`) and disallows self-doubling chains from a single
        prompt number (`a + a = 2a; 2a + a = 3a`).
      - Requires `n_irrelevant == 0` (any unrelated/spam/trivial equation yields `0.0`).
      - Rejects equation spam (> 12 equations or more wrong equations than verified ones).
    """
    cap = min(0.15, max(0.0, float(max_partial_credit)))
    if cap <= 0.0 or tier == 1 or not prompt or not think_inner:
        return 0.0

    stripped_prompt = strip_task_prompt_wrapper(prompt)
    prompt_nums: list[float] = []
    for m in _PROMPT_NUM_RE.finditer(stripped_prompt):
        v = _parse_float_clean(m.group(0))
        if v is not None and not any(abs(v - p) <= 1e-6 for p in prompt_nums):
            prompt_nums.append(v)
    if not prompt_nums:
        return 0.0

    eq_matches = list(_ARITH_EQ_RE.finditer(think_inner))
    if not eq_matches or len(eq_matches) > 12:
        return 0.0

    # Track (value, frozenset_of_prompt_indices) to enforce multi-source grounding.
    known_entries: list[tuple[float, frozenset[int]]] = [
        (val, frozenset({idx})) for idx, val in enumerate(prompt_nums)
    ]
    require_multi_prompt = len(prompt_nums) >= 2
    seen_valid: set[tuple[tuple[str, ...], tuple[float, ...], float]] = set()
    seen_operand_sets: set[tuple[float, ...]] = set()
    seen_source_sets: set[frozenset[int]] = set()
    verified_values: list[float] = []
    n_wrong = 0
    n_irrelevant = 0

    for m in eq_matches:
        lhs_str = m.group(1)
        rhs = _parse_float_clean(m.group(2))
        if rhs is None:
            continue

        parsed = _eval_arith_chain(lhs_str)
        if parsed is None:
            n_wrong += 1
            continue
        nums, ops, expected = parsed

        # Reject trivial identities, self-canceling ops (a - a, a / a), and trivial rhs in {0, 1}
        is_trivial = False
        if abs(rhs) < 1e-9 or abs(rhs - 1.0) < 1e-9:
            is_trivial = True
        for op, a, b in zip(ops, nums[:-1], nums[1:]):
            if op in ("+", "-") and (abs(a) < 1e-9 or abs(b) < 1e-9):
                is_trivial = True
                break
            if op == "*" and (
                abs(a) < 1e-9 or abs(b) < 1e-9 or abs(a - 1.0) < 1e-9 or abs(b - 1.0) < 1e-9
            ):
                is_trivial = True
                break
            if op == "/" and (abs(a) < 1e-9 or abs(b) < 1e-9 or abs(b - 1.0) < 1e-9):
                is_trivial = True
                break
            if op in ("-", "/") and abs(a - b) < 1e-9:
                is_trivial = True
                break
            # Disallow self-doubling (`a + a = 2a`)
            if op == "+" and abs(a - b) < 1e-9:
                is_trivial = True
                break
        if is_trivial:
            n_irrelevant += 1
            continue

        # Check arithmetic exactness
        if abs(expected - rhs) > 1e-4 * max(1.0, abs(expected)):
            n_wrong += 1
            continue

        # Reject equations whose result equals one of their operands (no-op step)
        if any(abs(rhs - x) < 1e-9 for x in nums):
            n_irrelevant += 1
            continue

        # Check grounding & provenance in prompt / previously derived values
        operand_sources = [_find_known_sources(x, known_entries) for x in nums]
        if require_multi_prompt:
            if any(s is None for s in operand_sources):
                n_irrelevant += 1
                continue
            union_srcs: set[int] = set()
            for s in operand_sources:
                assert s is not None
                union_srcs.update(s)
            # Must combine >= 2 distinct prompt numbers (blocks a + a = 2a; 2a + a = 3a)
            if len(union_srcs) < 2:
                n_irrelevant += 1
                continue
            # Require distinct operands in binary equations
            if len(nums) == 2 and abs(nums[0] - nums[1]) < 1e-9:
                n_irrelevant += 1
                continue
            # Close operand-chaining loophole (e.g. `a + b = c; c + b = d`):
            # every operand in the equation must contribute at least one source prompt number
            # not already contained in the other operands' provenance.
            redundant_chain = False
            for op_i, src_i in enumerate(operand_sources):
                assert src_i is not None
                other_srcs: set[int] = set()
                for op_j, src_j in enumerate(operand_sources):
                    if op_j != op_i and src_j is not None:
                        other_srcs.update(src_j)
                if src_i.issubset(other_srcs):
                    redundant_chain = True
                    break
            if redundant_chain:
                n_irrelevant += 1
                continue
            rhs_sources = frozenset(union_srcs)
        else:
            # Single-number prompt: require >= 1 grounded operand, disallow chaining two
            # values derived from that same single prompt number (blocks 2a + a = 3a), AND
            # require every ungrounded operand to be a standard small math/unit constant
            # (blocks invented arbitrary equations like `5 + 137 = 142`).
            grounded_count = sum(1 for s in operand_sources if s is not None)
            if grounded_count == 0 or grounded_count == len(nums):
                n_irrelevant += 1
                continue
            if any(
                (s is None and not _is_standard_math_constant(x))
                for x, s in zip(nums, operand_sources)
            ):
                n_irrelevant += 1
                continue
            rhs_sources = frozenset({0})

        # Disallow reusing the same unordered operand pair or the same prompt-source signature
        # across multiple ops/equations (blocks `17 + 9 = 26; 17 - 9 = 8` and `a + b = c; c + b = d`).
        operand_key = tuple(sorted(round(x, 6) for x in nums))
        canon = (tuple(ops), operand_key, round(rhs, 6))
        if canon in seen_valid:
            continue
        if operand_key in seen_operand_sets or rhs_sources in seen_source_sets:
            n_irrelevant += 1
            continue

        seen_operand_sets.add(operand_key)
        seen_source_sets.add(rhs_sources)
        seen_valid.add(canon)
        verified_values.append(rhs)
        if _find_known_sources(rhs, known_entries) is None:
            known_entries.append((rhs, rhs_sources))

    n_valid = len(seen_valid)
    if n_valid == 0:
        return 0.0
    # Equal wrong/valid must not pay partial credit (tightened from n_wrong > n_valid).
    if n_irrelevant > 0 or n_wrong >= n_valid:
        return 0.0
    # Chain-to-answer check: verified intermediates must reach either the model's
    # stated final answer or the gold target; isolated unrelated valid arithmetic
    # does not earn partial credit.
    answer_values = [
        v
        for v in (
            _answer_numeric_value(final_answer),
            _answer_numeric_value(target),
        )
        if v is not None
    ]
    if answer_values and not any(
        abs(rhs - av) <= 1e-4 * max(1.0, abs(av))
        for rhs in verified_values
        for av in answer_values
    ):
        return 0.0

    # 1 verified relevant step -> 50% of cap (0.075); >= 2 steps -> 100% of cap (0.15).
    return min(cap, cap * 0.5 * float(n_valid))


def score_grpo_response(
    eval_task: str,
    response: str,
    target: str,
    *,
    options: Optional[dict[str, str]] = None,
    prompt: str = "",
    tier: Optional[int] = None,
    response_token_count: Optional[int] = None,
    think_token_count: Optional[int] = None,
    format_bonus: float = 0.15,
    soft_think_tokens: int = 200,
    max_think_tokens: int = 1024,
    max_length_penalty: float = 0.15,
    loop_penalty_value: float = -0.5,
    max_partial_credit: float = 0.0,
    max_post_think_tail_words: int = 32,
    think_mode: str = "optional",
) -> RewardBreakdown:
    """Compute programmatic GRPO reward with format, adaptive-length, partial-credit, and anti-loop shaping.

    `think_mode` selects the answer-format contract:
      - "optional" (default, legacy): the format bonus requires a valid closed
        <think>...</think> block; a bare correct answer earns +1.00 without it.
      - "none": unified plain `steps -> #### N` contract. Absence of <think> is
        NOT penalized (the plain tail is format-checked directly and can earn
        the format bonus), the non-think CoT bypass guard is disabled, and a
        spurious UNCLOSED <think> is still penalized via the anti-truncation
        guard below.
      - "required": like "optional", but the +1.00 correctness reward is gated
        on a valid closed <think>...</think> block, so skipping <think> cannot
        collect full credit.

    Rules:
      - Exact answer correctness: `+1.0` (verified via `eval_reasoning.extract_answer` + `is_correct`).
      - Clean format (`<think>...</think>` + expected answer format): `+format_bonus` (default `+0.15`).
      - Intermediate-step partial credit (math tasks only, wrong final answer, valid format,
        no looping/truncation, `tier != 1`, and `prompt` provided): up to `+0.15` for verifiable
        relevant arithmetic steps grounded in prompt numbers.
      - Adaptive-length shaping: on *correct* answers whose `<think>` length exceeds
        `soft_think_tokens` (default 200), apply a smooth linear penalty up to `max_length_penalty`
        at `max_think_tokens` (1024).
      - Non-think CoT bypass guard: reasoning outside the single valid <think>...</think>
        block (pre-<think>, between multiple tags, post-</think>, or full text with no
        think block) beyond `max_post_think_tail_words` (default 32) forfeits the format
        bonus (format_ok=False) and the excess words count toward the length penalty,
        so the policy cannot dodge length shaping by moving CoT out of the think block.
      - Anti-loop / anti-truncation guard: repetitive n-gram looping or an unclosed/truncated
        `<think>` block immediately returns `loop_penalty_value` with zero correctness/format/
        partial-credit reward.
      - Degenerate numeric inputs (huge exponents, power towers, long digit runs, e.g.
        `#### 1e999999` or `10**50000`) are rejected before extraction/sympy and never
        raise or hang scoring. The guard scans only the extracted answer candidate (and
        the gold target), never the full <think> CoT, so legitimate CoT citations like
        `6.022e23` or `2^{2024}` still score correct when the final answer is clean.
    """
    if think_mode not in THINK_MODES:
        raise ValueError(
            f"Unknown think_mode {think_mode!r} (expected one of {THINK_MODES})"
        )
    fmt_ok, unclosed_think, think_inner = analyze_think_format(
        eval_task, response, think_mode=think_mode
    )
    loop_detected = detect_repetition_loop(response)

    est_total_toks = (
        int(response_token_count)
        if response_token_count is not None
        else len(re.findall(r"\S+", response or ""))
    )
    est_think_toks = (
        int(think_token_count)
        if think_token_count is not None
        else len(re.findall(r"\S+", think_inner))
    )

    try:
        # P0/P1 (round 2): scope the DoS guard to the raw answer *candidate* that
        # normalize_number/sympy would actually evaluate, never the full response.
        # A legitimate <think> CoT may cite 6.022e23 / 1.6e-19 / 2^{2024}; only the
        # extracted candidate (#### tail, \boxed{...} content, answer-is/last line),
        # the gold target, and post-think plain digit runs are guarded. bbh_*/mmlu_pro
        # never reach numeric/sympy evaluation, so they skip the guard entirely.
        if eval_task in _NUMERIC_GUARDED_TASKS:
            raw_cand = raw_answer_candidate(eval_task, response)
            gold_raw = str(target).strip()
            if (
                has_dangerous_numerics(raw_cand)
                or has_dangerous_numerics(gold_raw)
                or tail_has_huge_plain_number(raw_cand)
            ):
                # P0 reward-DoS: huge exponents / power towers / long digit runs must be
                # rejected BEFORE the raw-match shortcut or any extraction/sympy. The
                # gold target is guarded too so a dangerous gold cannot bypass the guard.
                pred = None
                correct = False
                fmt_ok = False
            elif raw_cand and gold_raw and raw_cand.strip() == gold_raw:
                # Cheap exact raw match (e.g. math500 gold `2^{2023}`): safe because
                # both candidate and gold already passed has_dangerous_numerics.
                pred = raw_cand.strip()
                correct = True
            else:
                pred = extract_answer(eval_task, response, options or {})
                correct = is_correct(eval_task, pred, target)
        else:
            pred = extract_answer(eval_task, response, options or {})
            correct = is_correct(eval_task, pred, target)
    except Exception:
        # Degenerate input (huge exponents, unknown task, ...) must never crash scoring.
        pred = None
        correct = False

    if unclosed_think or loop_detected:
        return RewardBreakdown(
            total=float(loop_penalty_value),
            correct=False,
            correct_reward=0.0,
            format_ok=False,
            format_reward=0.0,
            length_penalty=0.0,
            loop_detected=loop_detected,
            unclosed_think=unclosed_think,
            loop_penalty=float(loop_penalty_value),
            pred=pred,
            think_tokens=est_think_toks,
            total_tokens=est_total_toks,
            partial_credit=0.0,
        )

    correct_r = 1.0 if correct else 0.0
    if think_mode == "required" and correct_r > 0.0 and not has_valid_closed_think(response):
        # Think-required contract: a correct final answer that skips the closed
        # <think>...</think> block must not collect the +1.00 correctness reward.
        # rb.correct still records true correctness so accuracy metrics stay honest.
        correct_r = 0.0
    # P1 length-penalty bypass: CoT outside the single valid <think>...</think> block
    # (pre-<think>, between multiple tags, post-</think>, or full text with no think
    # block) used to keep the full format bonus with zero length penalty. Deny the
    # format bonus when the non-think word count exceeds the budget or multiple
    # </think> tags appear, and count the excess words toward the length penalty.
    # In "none" mode the plain response IS the expected contract, so the guard is
    # disabled (a spurious unclosed <think> is still penalized above).
    if think_mode == "none":
        non_think_words, n_close_tags = 0, 0
    else:
        non_think_words, n_close_tags = _non_think_word_count(response)
    tail_excess_words = max(0, non_think_words - int(max_post_think_tail_words))
    format_ok_effective = bool(fmt_ok) and tail_excess_words == 0 and n_close_tags <= 1
    fmt_r = float(format_bonus) if format_ok_effective else 0.0

    partial_r = 0.0
    if (
        (not correct)
        and format_ok_effective
        and eval_task in ("gsm8k", "svamp")
        and tier != 1
        and prompt
        and max_partial_credit > 0.0
    ):
        partial_body = strip_thinking(response) if think_mode == "none" else think_inner
        partial_r = compute_math_partial_credit(
            prompt,
            partial_body,
            max_partial_credit=max_partial_credit,
            tier=tier,
            final_answer=pred,
            target=target,
        )

    len_pen = 0.0
    len_basis_toks = (
        est_total_toks if think_mode == "none" else (est_think_toks + tail_excess_words)
    )
    if correct and len_basis_toks > soft_think_tokens and max_length_penalty > 0.0:
        span = max(1, max_think_tokens - soft_think_tokens)
        frac = min(1.0, (len_basis_toks - soft_think_tokens) / float(span))
        len_pen = float(max_length_penalty) * frac

    total = correct_r + fmt_r + partial_r - len_pen
    return RewardBreakdown(
        total=total,
        correct=correct,
        correct_reward=correct_r,
        format_ok=format_ok_effective,
        format_reward=fmt_r,
        length_penalty=len_pen,
        loop_detected=False,
        unclosed_think=False,
        loop_penalty=0.0,
        pred=pred,
        think_tokens=est_think_toks,
        total_tokens=est_total_toks,
        partial_credit=partial_r,
    )
