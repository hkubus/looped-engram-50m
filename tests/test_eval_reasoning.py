"""Unit tests for eval_reasoning.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import eval_reasoning as er


# ---------------------------------------------------------------------------
# strip_thinking & normalize_number
# ---------------------------------------------------------------------------


def test_strip_thinking_variants():
    assert er.strip_thinking("#### 42") == "#### 42"
    assert er.strip_thinking("<think>2+2=4, wait 42</think>\n#### 42") == "#### 42"
    assert er.strip_thinking("<think>first</think> mid <think>second</think> final") == "final"
    assert er.strip_thinking("<think>never closed 42") == ""
    assert er.strip_thinking("True<|im_end|><|endoftext|>") == "True"
    assert er.strip_thinking("<THINK>reasoning</THINK>\nYes<end_of_turn>") == "Yes"
    assert er.strip_thinking("") == ""


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("42", "42"),
        ("42.0", "42"),
        ("42.000", "42"),
        ("1,234", "1234"),
        ("$1,234.50", "1234.5"),
        ("-7.0", "-7"),
        ("0.00", "0"),
        ("-0.0", "0"),
        ("15%", "15"),
        ("18.", "18"),
        ("not a number", None),
        ("", None),
    ],
)
def test_normalize_number(raw, expected):
    assert er.normalize_number(raw) == expected


# ---------------------------------------------------------------------------
# Numeric extraction (SVAMP / GSM8K)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("So she has 18 eggs.\n#### 18", "18"),
        ("#### $1,000.00", "1000"),
        ("<think>10 + 5 = 999</think>\nThe total is \\boxed{15}.", "15"),
        ("<think>wrong 99</think>\n#### 27", "27"),
        ("<think>still thinking 27", None),
        ("Therefore the answer is \\boxed{1,234.0}", "1234"),
        ("Let me compute: 3 * 4 = 12.\n12.0", "12"),
        ("First 5 apples, then 3 more. Final answer is 8", "8"),
        ("No numbers here at all.", None),
    ],
)
def test_extract_numeric_answer(text, expected):
    assert er.extract_numeric_answer(text) == expected


def test_numeric_is_correct():
    assert er.is_correct("svamp", "18.0", "18")
    assert er.is_correct("gsm8k", "1,000", "1000.00")
    assert not er.is_correct("gsm8k", "19", "18")
    assert not er.is_correct("svamp", None, "18")


# ---------------------------------------------------------------------------
# BBH extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("True", "True"),
        ("false", "False"),
        ("<think>it is True? no, False</think>\nFalse", "False"),
        ("<think>False</think>\n\\boxed{True}", "True"),
        ("<think>True", None),
        ("neither", None),
    ],
)
def test_extract_bool_answer(text, expected):
    assert er.extract_bool_answer(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes", "Yes"),
        ("The answer is no.", "No"),
        ("<think>no wait yes</think>\nYes<|im_end|>", "Yes"),
        ("\\boxed{No}", "No"),
        ("maybe", None),
    ],
)
def test_extract_yes_no_answer(text, expected):
    assert er.extract_yes_no_answer(text) == expected


def test_extract_bbh_choice_answer():
    opts = {"A": "Ulysses", "B": "Frankenstein", "C": "Lolita"}
    assert er.extract_bbh_choice_answer("(A)", opts) == "(A)"
    assert er.extract_bbh_choice_answer("<think>maybe (A)</think>\n(B)", opts) == "(B)"
    assert er.extract_bbh_choice_answer("\\boxed{C}", opts) == "(C)"
    assert er.extract_bbh_choice_answer("The final answer is \\boxed{(A)}.", opts) == "(A)"
    assert er.extract_bbh_choice_answer("C", opts) == "(C)"
    assert er.extract_bbh_choice_answer("At the end, Bob has Lolita.", opts) == "(C)"
    assert er.extract_bbh_choice_answer("<think>(A) Ulysses", opts) is None
    assert er.extract_bbh_choice_answer("unknown response", opts) is None


def test_parse_bbh_options():
    sample = (
        "At the end of the semester, Bob has\n"
        "Options:\n"
        "(A) Ulysses\n"
        "(B) Frankenstein\n"
        "(C) Lolita"
    )
    assert er.parse_bbh_options(sample) == {
        "A": "Ulysses",
        "B": "Frankenstein",
        "C": "Lolita",
    }


def test_score_task_outputs_with_preds():
    items = [
        er.ReasoningItem(task="svamp", item_id="1", prompt="q1", target="27"),
        er.ReasoningItem(task="svamp", item_id="2", prompt="q2", target="10"),
    ]
    res = er.score_task_outputs(
        "svamp",
        items,
        ["<think>calc</think>\n#### 27.0", "unparseable"],
        seconds=1.234,
        save_preds=True,
    )
    assert res["n"] == 2
    assert res["correct"] == 1
    assert res["acc"] == pytest.approx(0.5)
    assert res["extract_rate"] == pytest.approx(0.5)
    assert len(res["predictions"]) == 2
    assert res["predictions"][0]["correct"] is True
    assert res["predictions"][1]["pred"] is None


# ---------------------------------------------------------------------------
# Offline cache loading & deterministic subsetting
# ---------------------------------------------------------------------------


def test_cache_dir_offline_and_deterministic_subset(tmp_path: Path):
    rows = [
        {
            "task": "svamp",
            "item_id": f"svamp-{i}",
            "prompt": f"Question {i}?",
            "target": str(i),
            "options": {},
        }
        for i in range(20)
    ]
    (tmp_path / "svamp.json").write_text(json.dumps(rows), encoding="utf-8")

    a = er.load_reasoning_task("svamp", limit=5, seed=42, cache_dir=tmp_path)
    b = er.load_reasoning_task("svamp", limit=5, seed=42, cache_dir=tmp_path)
    c = er.load_reasoning_task("svamp", limit=5, seed=99, cache_dir=tmp_path)
    assert [x.item_id for x in a] == [x.item_id for x in b]
    assert [x.item_id for x in a] != [x.item_id for x in c]
    assert len(a) == 5


# ---------------------------------------------------------------------------
# max_think_tokens cap in custom generation
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self):
        self.eos_token_id = 0
        self.vocab = {
            "<eos>": 0,
            "<|im_end|>": 1,
            "<|endoftext|>": 2,
            "<think>": 3,
            "x": 4,
            "</think>\n": 5,
            "42": 6,
        }
        self.inv = {v: k for k, v in self.vocab.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "</think>\n":
            return [5]
        return [self.vocab.get(text, 4)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.inv.get(i, "?") for i in ids)


class _FakeLoopModel(torch.nn.Module):
    """Emits <think>, then loops 'x' until </think> appears, then emits '42' and EOS."""

    def __init__(self, vocab_size: int = 8):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, input_ids: torch.Tensor, num_loops=None):
        bsz, seqlen = input_ids.shape
        logits = torch.full((bsz, seqlen, self.vocab_size), -10.0)
        for i in range(bsz):
            row = input_ids[i].tolist()
            if 5 in row:
                # After </think>\n -> emit 42 once, then EOS.
                next_tok = 0 if row[-1] == 6 else 6
            elif 3 not in row:
                next_tok = 3
            else:
                next_tok = 4
            logits[i, -1, next_tok] = 10.0
        return SimpleNamespace(logits=logits)


def test_custom_generation_enforces_max_think_tokens():
    tok = _FakeTokenizer()
    model = _FakeLoopModel()
    out = er._generate_custom_exact_batch(
        model=model,
        tokenizer=tok,
        prompt_id_list=[[4, 4]],
        max_new_tokens=20,
        max_think_tokens=3,
        max_seq_len=64,
        num_loops=4,
        device=torch.device("cpu"),
        autocast_ctx=lambda: torch.enable_grad(),
    )
    assert len(out) == 1
    assert "</think>\n" in out[0]
    assert er.extract_numeric_answer(out[0]) == "42"
    # Verify think block was capped at 3 'x' tokens.
    assert out[0].startswith("<think>xxx</think>\n42")
