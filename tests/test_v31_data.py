"""v3.1 data hygiene and curriculum tests for prepare_stage3_sft.py."""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_reasoning as er  # noqa: E402
import prepare_sft_reasoning as psr  # noqa: E402
import prepare_stage3_sft as p3  # noqa: E402


class _WordTokenizer:
    def __init__(self) -> None:
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
        }

    def convert_tokens_to_ids(self, tok: str):
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in str(text).split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % 240))
        if not ids and "\n" in str(text):
            ids.append(6)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self._special.items()}
        return " ".join(inv.get(int(i), f"tok{int(i)}") for i in ids)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _clean_hellaswag_local(text: str) -> str:
    text = str(text or "").strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


# ---------------------------------------------------------------------------
# 1. Post-_emit MC parity across all 6 tasks (whitespace preserved)
# ---------------------------------------------------------------------------

def test_mc_post_emit_parity_all_six_tasks_whitespace_preserved(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    rows_and_builders = {
        "hellaswag": (
            {
                "activity_label": "Cooking",
                "ctx_a": "A man heats oil [title] in a pan.",
                "ctx_b": "he cracks an egg into it",
                "endings": [" [title] he cooks it", "he leaves", "he eats raw", "he sleeps"],
                "label": 0,
            },
            p3._mc_hellaswag,
            (
                _clean_hellaswag_local(
                    "Cooking: A man heats oil [title] in a pan. He cracks an egg into it"
                ),
                " " + _clean_hellaswag_local(" [title] he cooks it"),
            ),
        ),
        "piqa": (
            {"goal": "Boil water", "sol1": "heat it", "sol2": "freeze it", "label": 1},
            p3._mc_piqa,
            ("Question: Boil water\nAnswer:", " freeze it"),
        ),
        "arc_easy": (
            {
                "question": "What is 2+2?",
                "choices": {"text": ["4", "5"], "label": ["A", "B"]},
                "answerKey": "A",
            },
            p3._mc_arc,
            ("Question: What is 2+2?\nAnswer:", " 4"),
        ),
        "arc_challenge": (
            {
                "question": "Why is the sky blue?",
                "choices": {"text": ["scattering", "paint"], "label": ["A", "B"]},
                "answerKey": "A",
            },
            p3._mc_arc,
            ("Question: Why is the sky blue?\nAnswer:", " scattering"),
        ),
        "winogrande": (
            {
                "sentence": "The trophy didn't fit in the suitcase because _ was too big.",
                "option1": "it",
                "option2": "the trophy",
                "answer": "2",
            },
            p3._mc_winogrande,
            (
                "The trophy didn't fit in the suitcase because the trophy",
                " was too big.",
            ),
        ),
        "sciq": (
            {
                "support": "  Support one. ",
                "question": "What process?",
                "correct_answer": "photosynthesis",
            },
            p3._mc_sciq,
            (
                "Support one. \nQuestion: What process?\nAnswer:",
                " photosynthesis",
            ),
        ),
    }
    expected = {tag: val[2] for tag, val in rows_and_builders.items()}
    fake_sources = [
        (tag, f"fake/{tag}", None, "train", val[1])
        for tag, val in rows_and_builders.items()
    ]
    fake_rows = {f"fake/{tag}": val[0] for tag, val in rows_and_builders.items()}
    monkeypatch.setattr(p3, "_MC_REPLAY_HF_SOURCES", fake_sources)

    def _fake_stream(ds_id, config, split, seed=None, shuffle_buffer=None):
        yield fake_rows[ds_id]

    monkeypatch.setattr(p3, "_stream_hf", _fake_stream)
    emitted = list(p3.iter_mc_replay_rows(tok, use_hf=True, append_eos=False))
    got = {(r["raw_prompt"], r["raw_completion"]) for r in emitted}
    assert got == set(expected.values())

    # File round-trip preserves leading/trailing whitespace exactly too.
    mc_file = _write_jsonl(
        tmp_path / "parity.jsonl",
        [
            {"raw_prompt": prompt, "raw_completion": completion}
            for prompt, completion in expected.values()
        ],
    )
    file_rows = list(p3.iter_mc_replay_rows(tok, files=[str(mc_file)], append_eos=False))
    assert {(r["raw_prompt"], r["raw_completion"]) for r in file_rows} == set(
        expected.values()
    )
    # Decontamination sees the unstripped completion, never a stripped copy.
    seen: list[str] = []

    class _RecordingFilter:
        num_eval_items = 1

        def is_contaminated(self, text: str) -> bool:
            seen.append(text)
            return False

    wg_file = _write_jsonl(
        tmp_path / "wg.jsonl",
        [{"raw_prompt": expected["winogrande"][0],
          "raw_completion": expected["winogrande"][1]}],
    )
    wg_rows = list(
        p3.iter_mc_replay_rows(
            tok, files=[str(wg_file)], append_eos=False,
            contamination_filter=_RecordingFilter(),
        )
    )
    assert wg_rows[0]["raw_completion"] == " was too big."
    assert " was too big." in seen
    assert "was too big." not in seen


# ---------------------------------------------------------------------------
# 2. Shared repetition / slop detectors (union mutants)
# ---------------------------------------------------------------------------

def test_shared_repetition_and_slop_detector_union():
    mutants = {
        "short_line_run": "- Oatmeal\n" * 4,
        "four_lines_x5": (
            "First distinct line is long enough\n"
            "Second distinct line is long enough\n"
            "Third distinct line is long enough\n"
            "Fourth distinct line is long enough\n"
        ) * 5,
        "word_phrase_cycle": "alpha beta gamma " * 8,
        "short_phrase_cycle": "foo bar " * 4,
        "word_repeat": "wait wait wait wait wait wait",
        "char_repeat": "z" * 40,
        "substring_loop": "ab" * 20,
    }
    for name, text in mutants.items():
        assert p3.detect_repetition_loop(text) is True, name
        assert p3.has_degenerate_repetition(text) is True, name
        assert psr.detect_repetition_loop(text) is True, name
        assert psr.has_degenerate_repetition(text) is True, name

    # Valid numeric literals are exempt from char/substring repetition loops.
    for literal_text in ("#### " + "9" * 30, "1212" * 15, "123456" * 5):
        assert p3.detect_repetition_loop(literal_text) is False, literal_text
        assert psr.has_degenerate_repetition(literal_text) is False, literal_text

    # Shared slop detector catches every required robotic opener in both modules.
    slops = (
        "Sure, I'd be happy to help with that.",
        "Absolutely! Here is the answer you asked for.",
        "As a large language model, I cannot browse the web.",
        "Certainly! Here are the steps you requested.",
        "In conclusion, the concept of 4 is #### 4",
    )
    for text in slops:
        assert p3.is_slop_chat_text(text) is True, text
        assert psr.is_slop_chat_text(text) is True, text
    assert p3.is_slop_chat_text("Here is a simple answer.") is False
    # Same shared function objects (single implementation, not a duplicate).
    assert psr.detect_repetition_loop is p3.detect_repetition_loop
    assert psr.is_slop_chat_text is p3.is_slop_chat_text


def test_refusal_boilerplate_filter_rejects_refusals_without_false_positives():
    positives = (
        "I'm sorry, but I can't assist with that.",
        "I'm sorry, I can't help with that.",
        "I cannot assist with that request.",
        "I can't help with that.",
        "I cannot fulfill this request.",
        "I cannot provide that information.",
        "As an AI, I must decline.",
        "As a language model, I don't have access to that.",
        "It's important to respect the privacy of all individuals.",
        "This would violate my ethical guidelines.",
        "I'm sorry, but I cannot comply with that.",
        "I understand, however it's against my guidelines to do that.",
    )
    for text in positives:
        assert p3.is_refusal_boilerplate(text) is True, text

    negatives = (
        "Hi! How can I help you today?",
        "2 + 2 = 4. #### 4",
        "Sure, I can't help but smile at that joke.",
        "def protect_privacy(user):\n    return user.anonymized",
        "The app respects the privacy of its users by encrypting local data.",
        "Our essay discusses ethical guidelines for medical research.",
        "The purchase respects the privacy policy posted on the website.",
        "Step 1: add the numbers.\nStep 2: subtract.\nThe answer is 4.",
    )
    for text in negatives:
        assert p3.is_refusal_boilerplate(text) is False, text

    tok = _WordTokenizer()
    bad = {
        "messages": [
            {"role": "user", "content": "what's up"},
            {"role": "assistant", "content": "I'm sorry, but I can't assist with that."},
        ]
    }
    assert p3.format_messages_row(bad, tok, source_tag="tulu3") is None
    assert p3.validate_replay_record(bad, full_hygiene=True) is False
    good = {
        "messages": [
            {"role": "user", "content": "what's up"},
            {"role": "assistant", "content": "Not much, just ready to help!"},
        ]
    }
    assert p3.format_messages_row(good, tok, source_tag="tulu3") is not None


def test_stage3a_step_boilerplate_filter_keeps_stage3b_math_steps():
    tok = _WordTokenizer()
    row = {
        "messages": [
            {"role": "user", "content": "Solve the word problem."},
            {
                "role": "assistant",
                "content": "Step 1: Identify the numbers.\nStep 2: Add them together.",
            },
        ]
    }
    assert p3.is_step_boilerplate(row["messages"][1]["content"]) is True
    # Stage 3a chat drops verbose numbered-step boilerplate.
    assert p3.format_messages_row(
        row, tok, source_tag="smoltalk2_openhermes", drop_step_boilerplate=True
    ) is None
    # Stage 3b / other callers keep legitimate step-by-step math formatting.
    assert p3.format_messages_row(
        row, tok, source_tag="smoltalk2_openhermes", drop_step_boilerplate=False
    ) is not None
    assert p3.validate_replay_record(
        {"messages": row["messages"], "source": "tulu3"}, full_hygiene=True
    ) is False


# ---------------------------------------------------------------------------
# 3. Exact supervised-token accounting + targets + fail-closed replay
# ---------------------------------------------------------------------------

def test_supervised_token_manifest_matches_train_sft_loss_mask(tmp_path):
    import train_sft

    tok = _WordTokenizer()
    records = [
        {
            "raw_text": "alpha beta gamma delta <|endoftext|>",
            "source": "raw_text_replay",
        },
        {
            "raw_prompt": "Question: What?\nAnswer:",
            "raw_completion": " freeze it <|endoftext|>",
            "source": "mc_replay",
            "eval_task": "chat",
        },
        {
            "messages": [
                {"role": "user", "content": "hello there"},
                {"role": "assistant", "content": "hello friend"},
            ],
            "source": "tulu3",
        },
        {
            "messages": [
                {"role": "system", "content": "be concise"},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "second question"},
                {"role": "assistant", "content": "second answer"},
            ],
            "source": "tulu3",
        },
    ]
    for rec in records:
        ids, mask = train_sft.encode_sft_record(rec, tok, append_replay_eos=False)
        total, sup = p3.record_token_accounting(rec, tok)
        assert total == len(ids), rec["source"]
        assert sup == sum(bool(x) for x in mask), rec["source"]

    stage_file = _write_jsonl(tmp_path / "stage3a.jsonl", records)
    summary = p3.summarize_stage_file(stage_file, tok)
    assert summary["rows"] == len(records)
    assert summary["supervised_tokens"] > 0
    assert 0.0 < summary["supervised_token_fraction"] < 1.0
    assert summary["sources"]["raw_text_replay"]["supervised_tokens"] == 4
    assert summary["sources"]["mc_replay"]["supervised_tokens"] == 3
    assert "mc_replay" in summary["supervised_token_share_by_source"]
    assert sum(summary["supervised_token_share_by_source"].values()) == pytest.approx(
        1.0, abs=1e-4
    )

    targets = p3.parse_supervised_token_targets(
        "mc_replay>=0.001,raw_text_replay<=0.99"
    )
    res = p3.evaluate_supervised_token_targets(summary, targets)
    assert res["all_met"] is True
    bad = p3.evaluate_supervised_token_targets(
        summary, p3.parse_supervised_token_targets("mc_replay>=0.999")
    )
    assert bad["all_met"] is False


def test_replay_shortfall_exits_nonzero_and_records_manifest(monkeypatch, tmp_path):
    import tokenizer_utils

    tok = _WordTokenizer()
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: tok)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    b_rows = [
        {"question": f"math question {i}?", "answer": f"step {i}\n#### {i}"}
        for i in range(100)
    ]
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [("gsm8k", lambda: iter(b_rows), p3.format_gsm8k_row, 100)],
    )
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    _write_jsonl(
        replay_dir / "stage3a.jsonl",
        [{
            "messages": [
                {"role": "user", "content": "only one valid replay row"},
                {"role": "assistant", "content": "sure thing"},
            ],
            "source": "tulu3",
        }],
    )
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as ei:
        p3.main([
            "--stage", "3b", "--out-dir", str(out_dir), "--no-decontam",
            "--stage3a-replay-frac", "0.3", "--replay-from", str(replay_dir),
            "--raw-text-replay-frac", "0.0", "--mc-replay-frac", "0.0",
        ])
    assert ei.value.code == 1
    manifest = json.loads((out_dir / "stage3b_manifest.json").read_text())
    assert manifest["replay"]["replay_target_met"] is False
    assert manifest["replay"]["replay_rows_kept"] < manifest["replay"]["replay_target"]


def test_unmet_supervised_token_target_exits_nonzero(monkeypatch, tmp_path):
    import tokenizer_utils

    tok = _WordTokenizer()
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: tok)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    a_rows = [
        {"messages": [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i}"},
        ]}
        for i in range(10)
    ]
    monkeypatch.setattr(
        p3, "_STAGE3A_SOURCES",
        [("tulu3", lambda: iter(a_rows), p3.format_messages_row, 10)],
    )
    out_dir = tmp_path / "out_targets"
    with pytest.raises(SystemExit) as ei:
        p3.main([
            "--stage", "3a", "--out-dir", str(out_dir), "--no-decontam",
            "--raw-text-replay-frac", "0.0", "--mc-replay-frac", "0.0",
            "--supervised-token-targets", "mc_replay>=0.5",
        ])
    assert ei.value.code == 1
    manifest = json.loads((out_dir / "stage3a_manifest.json").read_text())
    assert manifest["supervised_token_targets"]["all_met"] is False


def test_raw_mc_replay_shortfall_exits_nonzero(monkeypatch, tmp_path):
    import tokenizer_utils

    tok = _WordTokenizer()
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: tok)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    a_rows = [
        {"messages": [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i}"},
        ]}
        for i in range(20)
    ]
    monkeypatch.setattr(
        p3, "_STAGE3A_SOURCES",
        [("tulu3", lambda: iter(a_rows), p3.format_messages_row, 20)],
    )
    empty_mc = _write_jsonl(tmp_path / "empty_mc.jsonl", [])
    out_dir = tmp_path / "out_mc"
    with pytest.raises(SystemExit) as ei:
        p3.main([
            "--stage", "3a", "--out-dir", str(out_dir), "--no-decontam",
            "--raw-text-replay-frac", "0.0", "--mc-replay-frac", "0.1",
            "--mc-replay-files", str(empty_mc),
        ])
    assert ei.value.code == 1
    manifest = json.loads((out_dir / "stage3a_manifest.json").read_text())
    assert manifest["raw_mc_replay"]["mc_target_met"] is False


# ---------------------------------------------------------------------------
# 4. Instruction drills + Stage 3a cap 384
# ---------------------------------------------------------------------------

def test_iter_instruction_drills_deterministic_unique_and_constrained():
    rows = list(itertools.islice(p3.iter_instruction_drills(seed=123), 600))
    assert len({r["prompt"] for r in rows}) == 600
    again = list(itertools.islice(p3.iter_instruction_drills(seed=123), 50))
    assert [r["prompt"] for r in again] == [r["prompt"] for r in rows[:50]]
    other = list(itertools.islice(p3.iter_instruction_drills(seed=124), 50))
    assert [r["prompt"] for r in other] != [r["prompt"] for r in rows[:50]]
    kinds = {r["kind"] for r in rows}
    assert {
        "bullets", "numbered", "one_sentence", "rewrite", "summarize", "system_prompt"
    } <= kinds

    tok = _WordTokenizer()
    for row in rows:
        assert p3.validate_instruction_drill_row(row) is True, row
        assert re.search(r"\b(?:stop|only|nothing else|just the)\b", row["prompt"], re.I)
        answer_toks = p3.count_tokens(tok, row["response"])
        assert 8 <= answer_toks <= 80, (answer_toks, row["response"])
        if row["kind"] in ("bullets", "numbered"):
            lines = [ln for ln in row["response"].splitlines() if ln.strip()]
            n = row["expected_list_count"]
            assert len(lines) == n
            assert f"exactly {n}" in row["prompt"]
            items = []
            for idx, ln in enumerate(lines, start=1):
                if row["kind"] == "bullets":
                    m = re.match(r"^-\s+(.+)$", ln)
                    assert m, ln
                else:
                    m = re.match(r"^(\d+)\.\s+(.+)$", ln)
                    assert int(m.group(1)) == idx, ln
                items.append(m.group(m.lastindex).strip().lower())
            assert len(set(items)) == len(items)
        elif row["kind"] == "rewrite":
            assert re.search(
                r"\b(?:please|could you|would you|kindly|thank you)\b",
                row["response"], re.I,
            )
        if row["kind"] == "system_prompt":
            assert row["system"]
        out = p3.format_instruction_row(row, tok)
        assert out is not None, row
        rec = out[0]
        assert rec["messages"][-1]["role"] == "assistant"
        if row["system"]:
            assert rec["messages"][0]["role"] == "system"


def test_stage3a_default_cap_384_and_instruction_source_registry(monkeypatch, tmp_path):
    a_tags = {t[0]: t[3] for t in p3._STAGE3A_SOURCES}
    b_tags = {t[0]: t[3] for t in p3._STAGE3B_SOURCES}
    assert a_tags["instruction_drills"] >= 5000
    assert 0 < b_tags["instruction_drills"] <= 2000
    assert p3._STAGE3A_KEPT_QUOTAS["instruction_drills"] >= 5000
    assert p3.parse_args(["--stage", "3a", "--out-dir", "/tmp/x"]).max_assistant_tokens is None
    tok = _WordTokenizer()
    monkeypatch.setattr(
        p3, "_STAGE3A_SOURCES",
        [("instruction_drills", p3._default_instruction_3a_factory,
          p3.format_instruction_row, 5)],
    )
    stats = p3.build_stage_dataset("3a", tmp_path / "a", tok, verbose=False)
    assert stats["max_assistant_tokens"] == 384
    assert stats["sources"]["instruction_drills"]["kept"] > 0


# ---------------------------------------------------------------------------
# 5. Difficulty ladder + seeded arithmetic sublevels
# ---------------------------------------------------------------------------

def test_seeded_arithmetic_drills_exact_sublevels_and_decomposition():
    tok = _WordTokenizer()
    drills_a = list(itertools.islice(p3.iter_arithmetic_drills(seed=77), 8000))
    drills_b = list(itertools.islice(p3.iter_arithmetic_drills(seed=77), 100))
    assert [d["problem"] for d in drills_b] == [d["problem"] for d in drills_a[:100]]
    drills_c = list(itertools.islice(p3.iter_arithmetic_drills(seed=78), 100))
    assert [d["problem"] for d in drills_c] != [d["problem"] for d in drills_a[:100]]
    assert len({d["problem"] for d in drills_a}) / len(drills_a) >= 0.90
    assert len({d["sublevel"] for d in drills_a}) >= 10
    by_kind = {}
    for d in drills_a[:500]:
        by_kind.setdefault(d["kind"], []).append(d)
    assert {"add", "sub", "mul", "div", "two_step"} <= set(by_kind)
    for d in drills_a:
        m = re.match(r"^What is ([\d\s+\-*/()]+)\?$", d["problem"])
        assert m, d["problem"]
        assert p3._eval_arith_expression(m.group(1)) == d["answer"]
        if d["kind"] == "mul":
            assert "\n" in d["steps"], d
        if d["kind"] == "add" and d["sublevel"] in ("add_2digit", "add_3digit"):
            assert "\n" in d["steps"] and "= " in d["steps"]
        if d["kind"] == "sub" and d["sublevel"] in ("sub_2digit", "sub_3digit"):
            assert "\n" in d["steps"]
        if d["kind"] == "mul":
            nums = [int(x) for x in re.findall(r"\d+", d["problem"])]
            assert len(nums) == 2
            assert not (nums[0] >= 100 and nums[1] >= 100), d["problem"]
    for d in drills_a[:200]:
        out = p3.format_arithmetic_row(d, tok)
        assert out is not None, d
        assert "####" in out[0]["messages"][1]["content"]


def test_arithmetic_seed_threaded_through_build(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [("arithmetic_tier1", p3._default_arithmetic_factory,
          p3.format_arithmetic_row, 20)],
    )
    p3.build_stage_dataset("3b", tmp_path / "s1", tok, seed=101, verbose=False)
    p3.build_stage_dataset("3b", tmp_path / "s2", tok, seed=202, verbose=False)
    p1 = [r["messages"][0]["content"] for r in _read_jsonl(tmp_path / "s1" / "stage3b.jsonl")]
    p2 = [r["messages"][0]["content"] for r in _read_jsonl(tmp_path / "s2" / "stage3b.jsonl")]
    assert p1 and p1 != p2


def test_tier2_complexity_filter_and_kept_quotas(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    assert p3.tier2_complexity_ok("Tom has 5 apples and buys 3 more.", "5 + 3 = 8.")
    long_solution = " ".join(
        f"Step {i}: {i} + {i + 1} = {2 * i + 1}." for i in range(6)
    )
    assert p3.tier2_complexity_ok("A long problem", long_solution) is False
    complex_meta = {
        "query": "A long multi step problem with many operations?",
        "response": long_solution + " The answer is: 13",
    }
    assert p3.format_metamath_row(complex_meta, tok, min_think_tokens=1) is None
    simple_meta = {
        "query": "Tom has 5 apples and buys 3 more. How many?",
        "response": "5 + 3 = 8. The answer is: 8",
    }
    assert p3.format_metamath_row(simple_meta, tok, min_think_tokens=1) is not None

    # Kept-row quotas cap source + tier output even when more valid rows exist.
    simple_rows = [
        {
            "query": f"Simple problem number {i} with five apples.",
            "response": (
                f"Tom starts with {i} and gets one more, so {i} + 1 = {i + 1}. "
                f"The answer is: {i + 1}"
            ),
        }
        for i in range(40)
    ]
    monkeypatch.setitem(p3._STAGE3B_KEPT_QUOTAS, "metamath", 5)
    monkeypatch.setitem(p3._STAGE3B_TIER_QUOTAS, 2, 5)
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [("metamath", lambda: iter(simple_rows), p3.format_metamath_row, 40)],
    )
    stats = p3.build_stage_dataset("3b", tmp_path / "quota", tok, verbose=False)
    assert stats["sources"]["metamath"]["kept"] == 5
    assert stats["sources"]["metamath"]["kept_quota"] == 5
    assert stats["totals"]["tier_kept"].get("2") == 5
    assert p3._STAGE3B_KEPT_QUOTAS["gsm8k"] >= p3._STAGE3B_KEPT_QUOTAS["metamath"]


# ---------------------------------------------------------------------------
# 6. Raw sentence-boundary truncation, single EOS, eval cache, legacy suffix
# ---------------------------------------------------------------------------

def test_raw_replay_sentence_boundary_truncation_and_single_eos(tmp_path):
    tok = _WordTokenizer()
    long_doc = (
        "Sentence one has five words here. "
        "Sentence two has six words right now. "
        "Sentence three is also here with words."
    )
    raw_file = _write_jsonl(tmp_path / "raw.jsonl", [{"text": long_doc}])
    reasons = Counter()
    rows = list(p3.iter_raw_text_replay_rows(
        tok, files=[str(raw_file)], min_tokens=4, max_tokens=10,
        append_eos=True, reject_reasons=reasons,
    ))
    assert len(rows) == 1
    text = rows[0]["raw_text"]
    assert text.count("<|endoftext|>") == 1
    body = text[: -len(" <|endoftext|>")]
    assert body.endswith("."), body
    assert body.endswith("here."), body
    assert p3.count_tokens(tok, text) <= 10
    assert "Sentence two" not in body  # never a mid-sentence chop of sentence 2
    assert reasons.get("too_long", 0) == 0

    # No sentence boundary within budget -> reject instead of chopping mid-sentence.
    no_punct_file = _write_jsonl(
        tmp_path / "nopunct.jsonl", [{"text": " ".join(f"word{i}" for i in range(40))}]
    )
    reasons2 = Counter()
    rows2 = list(p3.iter_raw_text_replay_rows(
        tok, files=[str(no_punct_file)], min_tokens=4, max_tokens=8,
        reject_reasons=reasons2,
    ))
    assert rows2 == []
    assert reasons2["too_long"] >= 1

    # Input already carrying a trailing EOS is not doubled (single EOS layer guard).
    already = _write_jsonl(
        tmp_path / "already_eos.jsonl",
        [{"text": "alpha beta gamma delta epsilon. <|endoftext|>"}],
    )
    rows3 = list(p3.iter_raw_text_replay_rows(
        tok, files=[str(already)], min_tokens=2, max_tokens=20, append_eos=True,
    ))
    assert len(rows3) == 1
    assert rows3[0]["raw_text"].count("<|endoftext|>") == 1
    assert p3.append_eos_once(rows3[0]["raw_text"]).count("<|endoftext|>") == 1

    # MC completion already ending in EOS is not doubled either.
    mc_file = _write_jsonl(
        tmp_path / "mc_eos.jsonl",
        [{"raw_prompt": "Question: What?\nAnswer:", "raw_completion": " 4 <|endoftext|>"}],
    )
    mc_rows = list(p3.iter_mc_replay_rows(tok, files=[str(mc_file)], append_eos=True))
    assert len(mc_rows) == 1
    assert mc_rows[0]["raw_completion"].count("<|endoftext|>") == 1
    assert mc_rows[0]["raw_completion"].startswith(" 4")


def test_eval_cache_dir_fail_closed_and_cache_only(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        p3.build_contamination_filter(
            eval_tasks=["piqa"], eval_cache_dir=str(tmp_path / "missing"), verbose=False
        )
    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="loaded 0"):
        p3.build_contamination_filter(
            eval_tasks=["piqa"], eval_cache_dir=str(empty_dir), verbose=False
        )

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "piqa.json").write_text(json.dumps([
        {"prompt": "Question: Boil water\nAnswer:"}
    ]))
    import types

    fake_mod = types.ModuleType("datasets")

    def _should_not_stream(*args, **kwargs):
        raise AssertionError("live HF streaming must be skipped for cached tasks")

    fake_mod.load_dataset = _should_not_stream
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)
    cf = p3.build_contamination_filter(
        eval_tasks=["piqa"], eval_cache_dir=str(cache_dir), verbose=False
    )
    assert cf.num_eval_items > 0
    assert cf.is_contaminated("Question: Boil water\nAnswer:") is True


def test_legacy_openmath_openr1_suffix_eval_task_and_grpo_single_suffix():
    tok = _WordTokenizer()
    openmath_numeric = {
        "problem": "What is 2+2?",
        "generated_solution": "2 + 2 = 4.",
        "expected_answer": "4",
    }
    out = p3.format_openmath_row(openmath_numeric, tok)
    assert out is not None
    rec = out[0]
    assert rec["eval_task"] == "gsm8k"
    assert rec["messages"][0]["content"].endswith(
        "\nProvide the final numeric answer on the last line in the form: #### <number>"
    )
    assert rec["messages"][1]["content"].rstrip().endswith("#### 4")

    openmath_boxed = {
        "problem": "What is 2+2?",
        "generated_solution": "2 + 2 = 4.\n\\boxed{4}",
        "expected_answer": "4",
    }
    out2 = p3.format_openmath_row(openmath_boxed, tok)
    assert out2 is not None
    rec2 = out2[0]
    assert rec2["eval_task"] == "math500"
    assert rec2["messages"][0]["content"].endswith(
        "\nPut your final answer within \\boxed{}."
    )
    assert "\\boxed{4}" in rec2["messages"][1]["content"]

    openr1 = {"problem": "What is 2+2?", "solution": "2 + 2 = 4.", "answer": "4"}
    out3 = p3.format_openr1_row(openr1, tok)
    assert out3 is not None
    rec3 = out3[0]
    assert rec3["eval_task"] == "math500"
    assert rec3["messages"][0]["content"].endswith(
        "\nPut your final answer within \\boxed{}."
    )
    assert "\\boxed{4}" in rec3["messages"][1]["content"]
    assert p3._gt_openr1(openr1)[1] == "4"

    # Stage 3b -> GRPO formatted_prompt preserves exactly one suffix.
    gsm = {
        "question": "John has 3 apples and buys 2 more. How many?",
        "answer": "3 + 2 = 5.\n#### 5",
    }
    out4 = p3.format_gsm8k_row(gsm, tok)
    assert out4 is not None
    rec4 = out4[0]
    rec4["eval_task"] = "gsm8k"
    rec4["tier"] = 3
    p3.attach_stage3b_grpo_prompt(rec4)
    expected = er.format_task_prompt("gsm8k", gsm["question"])
    assert rec4["formatted_prompt"] == expected
    assert rec4["formatted_prompt"].count("Provide the final numeric answer") == 1
    assert p3.format_task_prompt_once("gsm8k", rec4["formatted_prompt"]) == expected
    assert p3._apply_answer_format_suffix("gsm8k", rec4["formatted_prompt"]) == expected


def test_stage3b_build_attaches_single_suffix_formatted_prompt(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    b_rows = [
        {"question": f"Question {i}: Tom has {i} apples and gets 1 more. How many?",
         "answer": f"{i} + 1 = {i + 1}.\n#### {i + 1}"}
        for i in range(5)
    ]
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [("gsm8k", lambda: iter(b_rows), p3.format_gsm8k_row, 5)],
    )
    p3.build_stage_dataset(
        "3b", tmp_path / "b", tok, verbose=False, shuffle_buffer=1
    )
    rows = _read_jsonl(tmp_path / "b" / "stage3b.jsonl")
    assert len(rows) == 5
    for rec, raw in zip(rows, b_rows):
        expected = er.format_task_prompt("gsm8k", raw["question"])
        assert rec["formatted_prompt"] == expected
        assert rec["formatted_prompt"].count("Provide the final numeric answer") == 1
        assert rec["eval_task"] == "gsm8k"
        assert rec["tier"] == 3


# ---------------------------------------------------------------------------
# 7. SVAMP decimal equations + bounded raw/mc candidate sampling regressions
# ---------------------------------------------------------------------------

def test_svamp_decimal_equation_verification_keeps_rows():
    tok = _WordTokenizer()
    decimal_eq = "( 290.0 / 2.0 )"
    assert p3._ARITH_EXPR_SAFE_RE.match(decimal_eq)
    assert p3._ARITH_EXPR_SAFE_RE.match("( ( 7.0 + 12.0 ) - 15.0 )")
    assert p3._eval_arith_expression(decimal_eq) == 145
    assert p3._eval_arith_expression("( ( 7.0 + 12.0 ) - 15.0 )") == 4
    # Exact division still rejects a non-integral quotient (no silent flooring).
    assert p3._eval_arith_expression("( 290.0 / 3.0 )") is None
    assert p3._eval_arith_expression("10/4") is None
    assert p3._eval_arith_expression("10/2") == 5

    row = {
        "Body": "There are 87 oranges and 290 bananas in Philip's collection. "
                "The bananas are organized into 2 groups.",
        "Question": "How big is each group of bananas?",
        "question_concat": "There are 87 oranges and 290 bananas in Philip's collection. "
                          "The bananas are organized into 2 groups. "
                          "How big is each group of bananas?",
        "Answer": "145",
        "Equation": decimal_eq,
    }
    out = p3.format_svamp_row(row, tok)
    assert out is not None
    rec, _, _ = out
    assert rec["source"] == "svamp"
    assert rec["messages"][-1]["content"].rstrip().endswith("#### 145")
    # The independent Answer field still rejects an inconsistent decimal equation.
    bad = dict(row, Equation="( 290.0 / 2.0 )", Answer="144")
    assert p3.format_svamp_row(bad, tok) is None


def test_raw_mc_reservoir_sampling_default_is_bounded(tmp_path):
    def _infinite():
        i = 0
        while True:
            yield {"raw_text": f"doc {i}", "source": "raw_text_replay"}
            i += 1

    rows = _infinite()
    pulls = 0

    def _counted():
        nonlocal pulls
        for r in rows:
            pulls += 1
            yield r

    kept, seen = p3._reservoir_sample_valid_rows(
        _counted(), 10, random.Random(0), max_seen=0
    )
    assert len(kept) == 10
    assert seen == max(5 * 10, 64) == 64
    assert pulls == 64  # stopped instead of draining the infinite stream

    # Small k still uses the 64-candidate floor.
    kept1, seen1 = p3._reservoir_sample_valid_rows(
        _infinite(), 1, random.Random(0), max_seen=0
    )
    assert len(kept1) == 1 and seen1 == 64

    # mix_raw_mc_replay_into_stage_file passes max_seen<=0 and must terminate on
    # infinite raw/MC iterators with bounded candidate counts and met targets.
    stage = _write_jsonl(tmp_path / "stage3b.jsonl", [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i}"}], "source": "tulu3"}
        for i in range(100)
    ])
    raw_pulls = 0

    def _raw_infinite():
        nonlocal raw_pulls
        i = 0
        while True:
            raw_pulls += 1
            yield {"raw_text": f"raw document {i} with enough words for replay",
                   "source": "raw_text_replay"}
            i += 1

    mc_pulls = 0

    def _mc_infinite():
        nonlocal mc_pulls
        i = 0
        while True:
            mc_pulls += 1
            yield {"raw_prompt": f"Question {i}?", "raw_completion": " answer",
                   "source": "mc_replay", "eval_task": "chat"}
            i += 1

    stats = p3.mix_raw_mc_replay_into_stage_file(
        stage, raw_rows=_raw_infinite(), mc_rows=_mc_infinite(),
        raw_frac=0.2, mc_frac=0.05, seed=42, shuffle_buffer=50,
    )
    assert stats is not None
    assert stats["raw_target_met"] is True and stats["mc_target_met"] is True
    assert stats["raw_rows_kept"] == stats["raw_target"]
    assert stats["mc_rows_kept"] == stats["mc_target"]
    assert stats["raw_candidates_seen"] == raw_pulls == max(5 * stats["raw_target"], 64)
    assert stats["mc_candidates_seen"] == mc_pulls == max(5 * stats["mc_target"], 64)
    assert len(_read_jsonl(stage)) == stats["final_rows"] == 134
