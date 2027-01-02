"""Tests for the verified Stage 3a/3b data-prep and RFT/STaR fixes.

Covers P1-3 (format suffix), P1-4 (eval_mc parity + balanced MC replay),
P1-5 (final replay fractions, manifest token/source stats, dedup, arithmetic
space, slop/math-CoT regexes, gold extraction, no fake fallbacks, atomic writes),
P1-8 (raw/MC EOS suffix), P1-14/P1-15/P1-16/P2-15/B3 (RFT allowlist/eval_task,
metadata, multi-user pairing, min-CoT, think_mode none, dedup, mixed-R,
resume/checkpoint, KV-cache decode parity, preference pair dump), P1-28
(non-zero exit on source errors, fail-closed decontam wrappers + empty tasks),
and P2-16 (legacy SVAMP/orca/decontam/dead constants).
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_reasoning as er  # noqa: E402
import prepare_sft_reasoning as psr  # noqa: E402
import prepare_stage3_sft as p3  # noqa: E402
import generate_rft_rollouts as rft  # noqa: E402
from reasoning_tasks import ContaminationFilter  # noqa: E402


class _WordTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = None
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
                ids.append(10 + (h % (self.vocab_size - 10)))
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


# ---------------------------------------------------------------------------
# P1-3: exact eval/GRPO answer-format suffix in all Stage 3b math formatters
# ---------------------------------------------------------------------------

def test_p1_3_all_stage3b_math_formatters_have_exact_eval_suffix():
    tok = _WordTokenizer()
    mm = {
        "query": "Natalia sold 48 clips in April and half as many in May. How many total?",
        "response": "Natalia sold 48/2 = 24 clips in May. 48+24=72. The answer is: 72",
    }
    orca = {
        "question": "Jungkook is 5th place. How many finished faster?",
        "answer": "If Jungkook is 5th, then 4 people finished faster. #### 4",
    }
    gsm = {
        "question": "John has 3 apples and buys 2 more. How many?",
        "answer": "He has 3, then buys 2, so 3 + 2 = 5.\n#### 5",
    }
    svamp = {"Body": "Tom had 45 marbles. ", "Question": "He lost 12. How many left?",
             "Answer": 33, "Equation": "45-12=33"}
    drill = next(p3.iter_arithmetic_drills(seed=3))
    cases = [
        (p3.format_metamath_row, mm, mm["query"]),
        (p3.format_orca_math_row, orca, orca["question"]),
        (p3.format_gsm8k_row, gsm, gsm["question"]),
        (p3.format_svamp_row, svamp, "Tom had 45 marbles.  He lost 12. How many left?".strip()),
        (p3.format_arithmetic_row, drill, drill["problem"]),
    ]
    expected_suffix = "\nProvide the final numeric answer on the last line in the form: #### <number>"
    for fn, row, q in cases:
        out = fn(row, tok, math_format="plain")
        assert out is not None, fn.__name__
        rec = out[0]
        user = rec["messages"][0]["content"]
        assert user.endswith(expected_suffix), fn.__name__
        # Exact equality with eval_reasoning.format_task_prompt (all 3b math is gsm8k task).
        assert user == er.format_task_prompt("gsm8k", user[: -len(expected_suffix)].strip())


# ---------------------------------------------------------------------------
# P1-4: MC replay format parity with eval_mc + balanced round-robin
# ---------------------------------------------------------------------------

def test_p1_4_mc_builders_match_eval_mc_conventions():
    hs = {
        "activity_label": "Cooking",
        "ctx_a": "A man heats oil [title] in a pan.",
        "ctx_b": "he cracks an egg into it",
        "endings": [" [title] he cooks it", "he leaves the kitchen", "he eats raw", "he sleeps"],
        "label": 0,
    }
    prompt, comp = p3._mc_hellaswag(hs)
    expected_ctx = p3._clean_hellaswag(
        f"{hs['activity_label']}: {hs['ctx_a']} {hs['ctx_b'].capitalize()}"
    )
    assert prompt == expected_ctx
    assert comp == " " + p3._clean_hellaswag(hs["endings"][0])

    p, c = p3._mc_piqa({"goal": "Boil water", "sol1": "heat it", "sol2": "freeze it", "label": 1})
    assert p == "Question: Boil water\nAnswer:"
    assert c == " freeze it"

    p, c = p3._mc_arc({
        "question": "What is 2+2?",
        "choices": {"text": ["4", "5"], "label": ["A", "B"]},
        "answerKey": "A",
    })
    assert p == "Question: What is 2+2?\nAnswer:"
    assert c == " 4"
    assert "Options:" not in p

    p, c = p3._mc_winogrande({
        "sentence": "The trophy didn't fit in the suitcase because _ was too big.",
        "option1": "it",
        "option2": "the trophy",
        "answer": "2",
    })
    assert p == "The trophy didn't fit in the suitcase because the trophy"
    assert c == " was too big."
    assert "_" not in p

    p, c = p3._mc_sciq({
        "support": "  Photosynthesis converts sunlight to energy.",
        "question": "What process converts sunlight?",
        "correct_answer": "photosynthesis",
    })
    assert p == "Photosynthesis converts sunlight to energy.\nQuestion: What process converts sunlight?\nAnswer:"
    assert c == " photosynthesis"


def test_p1_4_mc_replay_round_robin_balanced_across_six_sources(monkeypatch):
    tok = _WordTokenizer()
    tags = ["hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande", "sciq"]
    fake_sources = []
    for tag in tags:
        def _builder(row, tag=tag):
            return (f"{tag}_prompt_{row['i']}", " answer")
        fake_sources.append((tag, f"ds/{tag}", None, "train", _builder))
    monkeypatch.setattr(p3, "_MC_REPLAY_HF_SOURCES", fake_sources)

    def _fake_stream(ds_id, config, split, seed=None, shuffle_buffer=None):
        for i in range(100):
            yield {"i": i}

    monkeypatch.setattr(p3, "_stream_hf", _fake_stream)
    rows = list(itertools.islice(p3.iter_mc_replay_rows(tok, use_hf=True, append_eos=False), 60))
    counts = Counter(r["raw_prompt"].split("_prompt_")[0] for r in rows)
    assert set(counts) == set(tags)
    assert all(counts[t] == 10 for t in tags), counts


# ---------------------------------------------------------------------------
# P1-5 / P2-26: replay fractions, manifest stats, dedup, drills, regex, gold
# ---------------------------------------------------------------------------

def test_p1_5_main_replay_fractions_and_final_manifest(monkeypatch, tmp_path):
    import tokenizer_utils

    tok = _WordTokenizer()
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: tok)
    a_rows = [
        {"messages": [{"role": "user", "content": f"chat q {i}"},
                      {"role": "assistant", "content": f"chat a {i}"}],
         "source": "tulu3", "has_think": False}
        for i in range(100)
    ]
    b_rows = [
        {"question": f"math question {i}?", "answer": f"step {i} arithmetic\n#### {i}"}
        for i in range(100)
    ]
    monkeypatch.setattr(p3, "_STAGE3A_SOURCES",
                        [("tulu3", lambda: iter(a_rows), p3.format_messages_row, 100)])
    monkeypatch.setattr(p3, "_STAGE3B_SOURCES",
                        [("gsm8k", lambda: iter(b_rows), p3.format_gsm8k_row, 100)])
    raw_file = _write_jsonl(tmp_path / "raw.jsonl", [
        {"text": f"doc{i} " + " ".join(f"w{j}" for j in range(60))} for i in range(150)
    ])
    mc_file = _write_jsonl(tmp_path / "mc.jsonl", [
        {"raw_prompt": f"prompt {i} question", "raw_completion": f" answer {i}"}
        for i in range(80)
    ])
    out_dir = tmp_path / "out"
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(p3, "os", SimpleNamespace(
        getpid=os.getpid,
        environ=os.environ,
        _exit=lambda code: (_ for _ in ()).throw(SystemExit(code)),
    ))
    p3.main([
        "--stage", "both", "--out-dir", str(out_dir), "--no-decontam",
        "--stage3a-replay-frac", "0.2",
        "--raw-text-replay-frac", "0.25",
        "--mc-replay-frac", "0.05",
        "--raw-text-min-tokens", "8",
        "--raw-text-files", str(raw_file),
        "--mc-replay-files", str(mc_file),
        "--shuffle-buffer", "32",
    ])
    m3b = json.loads((out_dir / "stage3b_manifest.json").read_text())
    rows3b = _read_jsonl(out_dir / "stage3b.jsonl")
    assert len(rows3b) == m3b["final_rows"] == 200
    assert m3b["replay"]["exact_replay_fraction"] == pytest.approx(0.2, abs=1e-6)
    assert m3b["raw_mc_replay"]["exact_raw_fraction"] == pytest.approx(0.25, abs=1e-6)
    assert m3b["raw_mc_replay"]["exact_mc_fraction"] == pytest.approx(0.05, abs=1e-6)
    assert m3b["replay"]["final_rows"] == 200
    # Final per-source row and token counts recorded in manifest.
    assert m3b["final_source_rows"]["raw_text_replay"] == 50
    assert m3b["final_source_rows"]["mc_replay"] == 10
    assert m3b["final_source_rows"]["tulu3"] == 40
    assert m3b["final_source_rows"]["gsm8k"] == 100
    assert m3b["final_tokens"] > 0
    assert set(m3b["final_source_tokens"]) == set(m3b["final_source_rows"])
    # Stage 3a raw/mc fractions recorded against final too.
    m3a = json.loads((out_dir / "stage3a_manifest.json").read_text())
    rows3a = _read_jsonl(out_dir / "stage3a.jsonl")
    assert m3a["final_rows"] == len(rows3a)
    assert m3a["raw_mc_replay"]["exact_raw_fraction"] == pytest.approx(
        m3a["final_source_rows"]["raw_text_replay"] / len(rows3a), abs=1e-6
    )
    assert m3a["final_source_rows"]["raw_text_replay"] == 36
    assert m3a["final_source_rows"]["mc_replay"] == 7
    # No stale tmp files after atomic writes.
    assert not list(out_dir.glob("*.tmp"))


def test_p1_5_dedup_caps_arithmetic_and_regex_hygiene(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    # Default 3b caps rebalanced to real split sizes + lower tier1.
    caps = {t[0]: t[3] for t in p3._STAGE3B_SOURCES}
    assert caps["svamp"] <= 700
    assert caps["gsm8k"] <= 7473
    assert caps["arithmetic_tier1"] < 30_000

    # Division drill space enlarged (b in [2, 99], more distinct problems).
    drills = list(itertools.islice(p3.iter_arithmetic_drills(seed=7), 6000))
    divs = [d for d in drills if d["kind"] == "div"]
    assert divs
    divisors = {int(d["problem"].split()[-1].rstrip("?")) for d in divs}
    assert min(divisors) >= 2 and max(divisors) >= 40
    assert len({d["problem"] for d in divs}) >= 0.9 * len(divs)

    # Exact arithmetic: floor division no longer accepted.
    assert p3._eval_arith_expression("10/4") is None
    assert p3._eval_arith_expression("10/2") == 5
    assert p3._eval_arith_expression("(2+3)*4") == 20

    # Underscore number hole fixed; dead slop regex fixed; #### 3 tips kept.
    assert p3._last_number("5_000") is None
    assert p3._last_number("5,000") == "5000"
    assert p3.is_slop_chat_text("In conclusion, the concept of 4 is #### 4") is True
    assert p3._MATH_COT_RE.search("#### 3 tips") is None
    assert p3._MATH_COT_RE.search("1+1=2\n#### 2") is not None
    assert p3.format_messages_row(
        {"messages": [{"role": "user", "content": "show examples"},
                      {"role": "assistant", "content": "#### 3 tips\n- a\n- b"}]},
        tok, source_tag="t", drop_math_cot=True,
    ) is not None

    # Role alternation validation.
    bad_roles = {"messages": [
        {"role": "user", "content": "q1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a"},
    ]}
    assert p3.format_messages_row(bad_roles, tok, source_tag="t") is None
    assert p3.validate_replay_record(bad_roles) is False

    # Normalized user-prompt dedup cap is 3 identical prompts per stage; 2
    # identical normalized prompts are both kept.
    dup_rows = [
        {"messages": [{"role": "user", "content": "What is 2+2?"},
                      {"role": "assistant", "content": "four"}]},
        {"messages": [{"role": "user", "content": "  what is 2+2?  "},
                      {"role": "assistant", "content": "still four"}]},
        {"messages": [{"role": "user", "content": "What is 3+3?"},
                      {"role": "assistant", "content": "six"}]},
    ]
    monkeypatch.setattr(p3, "_STAGE3A_SOURCES",
                        [("tulu3", lambda: iter(dup_rows), p3.format_messages_row, 10)])
    stats = p3.build_stage_dataset("3a", tmp_path, tok, shuffle_buffer=1, verbose=False)
    assert stats["totals"]["kept"] == 3
    assert stats["totals"]["dedup_dropped"] == 0


def test_p1_5_gold_extraction_no_fake_fallback_and_atomic(tmp_path):
    tok = _WordTokenizer()
    mm = {
        "query": "A box has 42 apples. How many per person?",
        "response": "Divide 42 by 6 to get 7. The answer is: 42 apples, so 7 per person",
    }
    out = p3.format_metamath_row(mm, tok, min_think_tokens=1)
    assert out is not None
    assert out[0]["messages"][1]["content"].rstrip().endswith("#### 42")
    assert p3._gt_metamath(mm) == ("gsm8k", "42")
    assert p3._gt_metamath({"response": "steps. the answer is 42"}) == ("gsm8k", "42")

    orca = {"question": "q?", "answer": "Work out 42 / 6. The answer is: 7."}
    out2 = p3.format_orca_math_row(orca, tok)
    assert out2 is not None
    assert out2[0]["messages"][1]["content"].rstrip().endswith("#### 7")
    assert p3._gt_orca_math(orca) == ("gsm8k", "7")
    # No-gold orca row is dropped (never passed through with no #### contract).
    assert p3.format_orca_math_row({"question": "q?", "answer": "no number"}, tok) is None
    # Mid-answer #### markers are stripped from the think body.
    ans, steps = p3._extract_orca_answer_and_steps(
        "Step one.\n#### 12\ntrailing words. The answer is 12."
    )
    assert ans == "12" and "####" not in steps
    # SVAMP requires a valid exact equation; no content-free fake steps.
    assert p3.format_svamp_row(
        {"Body": "A had 5.", "Question": "More?", "Answer": 8, "Equation": "5+2=7"}, tok
    ) is None
    ok_svamp = p3.format_svamp_row(
        {"Body": "A had 5.", "Question": "More?", "Answer": 8, "Equation": "5+3=8"}, tok
    )
    assert ok_svamp is not None and "#### 8" in ok_svamp[0]["messages"][1]["content"]


# ---------------------------------------------------------------------------
# P1-8: EOS suffix on raw/MC replay + P1-28 stream errors/decontam wrappers
# ---------------------------------------------------------------------------

def test_p1_8_raw_and_mc_replay_append_eos_suffix(tmp_path):
    tok = _WordTokenizer()
    raw_file = _write_jsonl(tmp_path / "raw.jsonl", [
        {"text": " ".join(f"word{j}" for j in range(40))},
    ])
    raw_rows = list(p3.iter_raw_text_replay_rows(tok, files=[str(raw_file)], min_tokens=8))
    assert len(raw_rows) == 1
    assert set(raw_rows[0].keys()) == {"raw_text", "source"}
    assert raw_rows[0]["raw_text"].endswith("<|endoftext|>")
    assert not raw_rows[0]["raw_text"].endswith(" <|endoftext|>")
    # Option disables the suffix.
    raw_no = list(p3.iter_raw_text_replay_rows(
        tok, files=[str(raw_file)], min_tokens=8, append_eos=False
    ))
    assert not raw_no[0]["raw_text"].endswith("<|endoftext|>")

    mc_file = _write_jsonl(tmp_path / "mc.jsonl", [
        {"raw_prompt": "Question: What is 2+2?\nAnswer:", "raw_completion": " 4"},
    ])
    mc_rows = list(p3.iter_mc_replay_rows(tok, files=[str(mc_file)], append_eos=True))
    assert len(mc_rows) == 1
    assert mc_rows[0]["raw_completion"].endswith("<|endoftext|>")
    assert mc_rows[0]["raw_prompt"] == "Question: What is 2+2?\nAnswer:"
    assert not mc_rows[0]["raw_completion"].endswith(" <|endoftext|>")
    assert mc_rows[0]["eval_task"] == "chat"


def test_p1_28_source_stream_errors_exit_nonzero(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    def _bad_open():
        raise RuntimeError("boom-open")
    monkeypatch.setattr(p3, "_STAGE3A_SOURCES", [("bad", _bad_open, p3.format_messages_row, 5)])
    stats = p3.build_stage_dataset("3a", tmp_path / "b", tok, verbose=False)
    assert stats["source_error_count"] == 1
    assert stats["source_errors"][0]["phase"] == "open"

    # Main exits 1 (never masks behind os._exit(0)) when a source errors.
    import tokenizer_utils
    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: tok)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    called = {"exit": []}
    monkeypatch.setattr(p3, "os", SimpleNamespace(
        getpid=os.getpid,
        environ=os.environ,
        _exit=lambda code: called["exit"].append(code),
    ))
    with pytest.raises(SystemExit) as ei:
        p3.main([
            "--stage", "3a", "--out-dir", str(tmp_path / "m"), "--no-decontam",
            "--raw-text-replay-frac", "0.0", "--mc-replay-frac", "0.0",
        ])
    assert ei.value.code == 1
    assert called["exit"] == []

    # Mid-stream error is also recorded and fatal.
    def _bad_stream():
        yield {"messages": [{"role": "user", "content": "q"},
                            {"role": "assistant", "content": "a"}]}
        raise RuntimeError("boom-mid")
    monkeypatch.setattr(p3, "_STAGE3A_SOURCES", [("mid", _bad_stream, p3.format_messages_row, 5)])
    stats2 = p3.build_stage_dataset("3a", tmp_path / "mid", tok, verbose=False)
    assert stats2["source_error_count"] == 1
    assert stats2["source_errors"][0]["phase"] == "stream"
    assert stats2["sources"]["mid"]["kept"] == 1


def test_p1_28_decontam_wrappers_and_fail_closed(monkeypatch):
    # Exact eval_mc prompt wrapper strings in the decontamination index.
    piqa_fields = p3._eval_prompt_fields("piqa")[3]
    assert piqa_fields({"goal": "Boil water"}) == "Question: Boil water\nAnswer:"
    assert p3._eval_prompt_fields("arc_easy")[3]({"question": "Q?"}) == "Question: Q?\nAnswer:"
    hs = {"activity_label": "Cooking", "ctx_a": "A man [title] runs.", "ctx_b": "he jumps"}
    assert p3._eval_prompt_fields("hellaswag")[3](hs) == p3._clean_hellaswag(
        f"Cooking: A man [title] runs. He jumps"
    )
    wg = {"sentence": "A _ ran.", "option1": "cat", "option2": "dog"}
    assert "<<<OPT>>>" in p3._eval_prompt_fields("winogrande")[3](wg)
    sciq = p3._eval_prompt_fields("sciq")[3]({
        "support": "  Support text", "question": "Q?", "correct_answer": "A"
    })
    assert sciq == "Support text\nQuestion: Q?\nAnswer:"

    # Fail-closed build_contamination_filter: indexes wrappers + gold concatenation.
    fake_mod = types.ModuleType("datasets")
    fake_mod.load_dataset = lambda ds_id, config, split, streaming=True: iter([
        {"goal": "Boil water", "sol1": "heat it", "sol2": "freeze it", "label": 0}
    ])
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)
    cf = p3.build_contamination_filter(eval_tasks=["piqa"], verbose=False)
    assert cf.fail_closed is True
    assert cf.is_contaminated("Question: Boil water\nAnswer:") is True
    assert cf.is_contaminated("Question: Boil water\nAnswer: heat it") is True

    # Empty eval task list with no cache is rejected.
    with pytest.raises(ValueError, match="no eval tasks"):
        p3.build_contamination_filter(eval_tasks=[], verbose=False)

    # RFT empty --eval-tasks refuses to silently disable decontamination.
    prompts = _write_jsonl(Path("/tmp") / f"pt_rft_empty_eval_{os.getpid()}.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"}
    ])
    try:
        args = rft.parse_args([
            "--ckpt", "/tmp/unused.pt", "--out-dir", "/tmp/rft_empty_eval_out",
            "--prompts", str(prompts), "--eval-tasks", "", "--min-cot-tokens", "0",
        ])
        with pytest.raises(SystemExit):
            rft.run_rft(args, generator=_RftStub(lambda p: ["#### 4"]))
    finally:
        prompts.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# P1-14 / P2-15 / B3: RFT prompt allowlist, metadata, filtering, preferences
# ---------------------------------------------------------------------------

class _RftStub:
    def __init__(self, script):
        self.script = script
        self.calls: list[list[str]] = []

    def generate(self, prompts: list[str]) -> list[list[str]]:
        self.calls.append(list(prompts))
        return [list(self.script(p)) for p in prompts]

    def generate_chat(self, conversations):
        self.calls.append([c[-1]["content"] for c in conversations])
        return [list(self.script(c[-1]["content"])) for c in conversations]


def test_p1_14_allowlist_eval_task_tier_multiuser():
    assert rft._RFT_NUMERIC_MATH_SOURCES >= {
        "arithmetic_tier1", "svamp", "gsm8k", "metamath", "orca_math", "openmath_cot"
    }
    for src in sorted(rft._RFT_NUMERIC_MATH_SOURCES):
        rec = {
            "messages": [
                {"role": "user", "content": f"{src} question?"},
                {"role": "assistant", "content": "reasoning\n#### 7"},
            ],
            "source": src,
            "eval_task": "math500" if src == "openmath_cot" else "gsm8k",
            "tier": 2,
            "difficulty": "medium",
        }
        rp = rft.normalize_prompt_record(rec)
        assert rp is not None, src
        assert rp.task == rec["eval_task"]
        assert rp.eval_task == rec["eval_task"]
        assert rp.tier == 2
        assert rp.difficulty == "medium"
    # openmath_cot with eval_task=math500 keeps math500 wrapper routing.
    rp = rft.normalize_prompt_record({
        "messages": [{"role": "user", "content": "Solve x=2"},
                     {"role": "assistant", "content": "\\boxed{2}"}],
        "source": "openmath_cot",
        "eval_task": "math500",
    })
    assert rp is not None and rp.task == "math500"
    assert "\\boxed{}" in rft.build_generation_prompt(rp, wrap=True)

    # P2-15 multi-user pairing: last user + the assistant AFTER it.
    rec_multi = {
        "messages": [
            {"role": "user", "content": "first user"},
            {"role": "assistant", "content": "first answer #### 1"},
            {"role": "user", "content": "second user"},
            {"role": "assistant", "content": "second answer #### 2"},
        ],
        "source": "metamath",
    }
    rp_m = rft.normalize_prompt_record(rec_multi)
    assert rp_m is not None
    assert rp_m.question == "second user"
    assert rp_m.answer == "2"
    # Stage3a replay chat eval_task=chat is still never mined.
    assert rft.normalize_prompt_record({
        "messages": [{"role": "user", "content": "chat"},
                     {"role": "assistant", "content": "#### 5"}],
        "source": "tulu3", "eval_task": "chat",
    }) is None


def test_p1_14_min_cot_think_none_dedup_replay_guard_contradictory(tmp_path):
    args = rft.parse_args(["--ckpt", "/tmp/c.pt", "--out-dir", "/tmp/o"])
    assert args.min_cot_tokens > 1
    # Answer-only shortest trace rejected by min CoT; real think trace accepted.
    ok, reason = rft.trajectory_filter("#### 4", max_tokens=512, min_cot_tokens=args.min_cot_tokens)
    assert ok is False and reason == "too_little_cot"
    ok2, _ = rft.trajectory_filter(
        "<think>2+2=4 so the total is four</think>\n#### 4",
        max_tokens=512, min_cot_tokens=args.min_cot_tokens,
    )
    assert ok2 is True

    # think_mode=none rejects nested (and closed) think tags.
    for bad in ("<think><think>x</think></think>#### 4", "<think>x</think>#### 4"):
        okb, rb = rft.trajectory_filter(bad, max_tokens=512, think_mode="none")
        assert okb is False and rb == "malformed_think"

    # Kept-trace dedup + hygiene-clean wrong traces for preferences.
    rollouts = [
        "<think>2+2=4</think>\n#### 4",
        "<think>2+2=4</think>\n#### 4",  # duplicate correct
        "<think>2+2=5</think>\n#### 5",  # hygiene-clean wrong -> preference candidate
        "<think>unclosed",              # not hygiene clean -> never in wrong_clean
    ]
    res = rft.filter_prompt_rollouts(
        rollouts, task="gsm8k", target="4", max_per_prompt=2,
        max_tokens=512, min_cot_tokens=3,
    )
    assert res["kept"] == ["<think>2+2=4</think>\n#### 4"]
    assert res["correct_total"] == 2
    assert res["wrong_clean"] == ["<think>2+2=5</think>\n#### 5"]

    # replay_frac >= 1.0 programmatic guard.
    prompts_file = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"}
    ])
    bad_args = rft.parse_args([
        "--ckpt", "/tmp/c.pt", "--out-dir", str(tmp_path / "o"),
        "--prompts", str(prompts_file), "--no-decontam", "--min-cot-tokens", "0",
    ])
    bad_args.replay_3a_frac = 1.0
    with pytest.raises(ValueError, match="1.0"):
        rft.run_rft(bad_args, generator=_RftStub(lambda p: ["#### 4"]), contamination_filter=None)

    # Contradictory duplicate oracles are dropped instead of first-wins.
    conflict_file = _write_jsonl(tmp_path / "conflict.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
        {"prompt": "What is 2+2?", "answer": "5", "task": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k"},
    ])
    loaded = rft.load_prompts([str(conflict_file)], verbose=False)
    assert {p.question for p in loaded} == {"What is 3+3?"}


def test_b3_preference_pairs_and_dump_rejected(tmp_path):
    prompts = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    prefs_path = tmp_path / "prefs.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    args = rft.parse_args([
        "--ckpt", "/tmp/unused.pt", "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts), "--no-decontam", "--replay-3a-frac", "0.0",
        "--num-samples", "3", "--max-per-prompt", "1", "--min-cot-tokens", "0",
        "--emit-preferences", str(prefs_path), "--dump-rejected", str(rejected_path),
    ])
    gen = _RftStub(lambda p: [
        "<think>2+2=4</think>\n#### 4",
        "<think>2+2=5</think>\n#### 5",
        "wait wait wait wait wait wait wait",
    ])
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    prefs = _read_jsonl(prefs_path)
    assert len(prefs) == 1
    assert set(prefs[0].keys()) == {"prompt", "chosen", "rejected", "task", "target", "think_mode"}
    assert prefs[0]["chosen"] == "<think>2+2=4</think>\n#### 4"
    assert prefs[0]["rejected"] == "<think>2+2=5</think>\n#### 5"
    assert prefs[0]["task"] == "gsm8k" and prefs[0]["target"] == "4"
    # P1-4: prompt is the FULL message list (exact conditioning context), not a
    # bare last-user-turn string.
    assert isinstance(prefs[0]["prompt"], list)
    assert any("#### <number>" in m.get("content", "") for m in prefs[0]["prompt"])
    assert manifest["preference_pairs_emitted"] == 1
    rej = _read_jsonl(rejected_path)
    assert any(r["hygiene_clean"] is True and r["reason"] == "wrong_answer" for r in rej)
    assert any(r["hygiene_clean"] is False for r in rej)


# ---------------------------------------------------------------------------
# P1-15 / P1-16: resume/checkpoint, mixed-R, KV-cache decode parity
# ---------------------------------------------------------------------------

def test_p1_15_resume_checkpoint_and_mixed_r_tagging(tmp_path):
    prompts = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k"},
    ])
    def script(p):
        if "3+3" in p:
            return [
                "<think>3+3=6</think>\n#### 6",
                "<think>3+3=7</think>\n#### 7",
            ]
        return [
            "<think>2+2=4</think>\n#### 4",
            "<think>2+2=5</think>\n#### 5",
        ]
    args = rft.parse_args([
        "--ckpt", "/tmp/unused.pt", "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts), "--no-decontam", "--replay-3a-frac", "0.0",
        "--batch-size", "1", "--num-samples", "2", "--max-per-prompt", "1",
        "--min-cot-tokens", "0", "--mixed-r-values", "4,6,8",
    ])
    manifest = rft.run_rft(args, generator=_RftStub(script), contamination_filter=None)
    assert manifest["mixed_r_values"] == [4, 6, 8]
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert len(rows) == 2
    for r in rows:
        assert r["rollout_loops"] in (4, 6, 8)
        assert r["rft"]["loops"] == r["rollout_loops"]
    out_bytes = (tmp_path / "out" / "stage3c_rft.jsonl").read_text(encoding="utf-8")
    ckpt_path = tmp_path / "out" / "stage3c_rft_checkpoint.json"
    assert ckpt_path.is_file()

    # Second --resume run skips every processed prompt (no generation) and is idempotent.
    args2 = rft.parse_args([
        "--ckpt", "/tmp/unused.pt", "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts), "--no-decontam", "--replay-3a-frac", "0.0",
        "--batch-size", "1", "--num-samples", "2", "--max-per-prompt", "1",
        "--min-cot-tokens", "0", "--mixed-r-values", "4,6,8", "--resume",
    ])
    gen2 = _RftStub(script)
    manifest2 = rft.run_rft(args2, generator=gen2, contamination_filter=None)
    assert gen2.calls == []
    assert (tmp_path / "out" / "stage3c_rft.jsonl").read_text(encoding="utf-8") == out_bytes
    assert manifest2 == manifest

    # Preemption recovery: fail on the second prompt, then resume generates only it.
    out2 = tmp_path / "out_preempt"
    class _FlakyStub(_RftStub):
        def generate(self, prompts):
            self.calls.append(list(prompts))
            if len(self.calls) == 2:
                raise RuntimeError("preempted")
            return [list(self.script(p)) for p in prompts]
    args3 = rft.parse_args([
        "--ckpt", "/tmp/unused.pt", "--out-dir", str(out2),
        "--prompts", str(prompts), "--no-decontam", "--replay-3a-frac", "0.0",
        "--batch-size", "1", "--num-samples", "2", "--max-per-prompt", "1",
        "--min-cot-tokens", "0",
    ])
    with pytest.raises(RuntimeError, match="preempted"):
        rft.run_rft(args3, generator=_FlakyStub(script), contamination_filter=None)
    assert (out2 / "stage3c_rft.rows.jsonl").is_file()
    assert (out2 / "stage3c_rft_checkpoint.json").is_file()
    gen_resume = _RftStub(script)
    args4 = rft.parse_args([
        "--ckpt", "/tmp/unused.pt", "--out-dir", str(out2),
        "--prompts", str(prompts), "--no-decontam", "--replay-3a-frac", "0.0",
        "--batch-size", "1", "--num-samples", "2", "--max-per-prompt", "1",
        "--min-cot-tokens", "0", "--resume",
    ])
    manifest_r = rft.run_rft(args4, generator=gen_resume, contamination_filter=None)
    assert len(gen_resume.calls) == 1  # only the unprocessed second prompt
    assert manifest_r["prompts_seen"] == 2
    assert len(_read_jsonl(out2 / "stage3c_rft.jsonl")) == 2


def test_p1_15_mixed_r_rollout_generation_and_kv_cache_parity():
    from config import get_preset_config
    from model import build_model

    torch.manual_seed(0)
    cfg = get_preset_config(
        "looped_engram_50m_v4",
        vocab_size=256, d_emb=16, dim=64, n_heads=4, n_kv_heads=2, d_ff=128,
        max_seq_len=64, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        default_num_loops=2, max_loops=4, engram_d_head=8,
        engram_2gram_primes=(31, 37), engram_3gram_primes=(41, 43),
        engram_dropout=0.0, use_fused_ops=False, eot_token_id=250,
    )
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()
    assert rft._supports_kv_cache_path(model)

    import functools

    forward_calls = []
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def spy_forward(*args, **kwargs):
        forward_calls.append((tuple(args[0].shape), dict(kwargs)))
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward
    prompts = [[1, 2, 3], [4, 5, 6]]
    out = rft.generate_batch_rollouts(
        model, prompts, num_samples=2, temperature=0.0, max_new_tokens=3,
        num_loops=2, stop_ids=set(), pad_id=0, device=torch.device("cpu"),
        max_seq_len=64,
    )
    # KV cache path: prefill T=prompt_len, then decode T=1 (no growing full recompute).
    gen_calls = list(forward_calls)
    assert gen_calls
    assert all(call[1].get("use_cache") is True for call in gen_calls)
    assert all(call[1].get("past_key_values") is not None for call in gen_calls)
    assert all(call[1].get("return_logits") is False for call in gen_calls)
    assert all(call[1].get("return_final_hidden") is True for call in gen_calls)
    decode_widths = [call[0][1] for call in gen_calls if call[0][1] == 1]
    assert decode_widths  # T=1 decode steps occurred
    assert max(call[0][1] for call in gen_calls) <= max(len(p) for p in prompts)

    # Exact greedy parity with full-sequence forward on each prompt.
    for p, per_prompt in zip(prompts, out):
        seq = list(p)
        ref = []
        for _ in range(3):
            with torch.inference_mode():
                logits = model(torch.tensor([seq]), num_loops=2, return_logits=True).logits[0, -1]
            tok = int(logits.argmax())
            ref.append(tok)
            seq.append(tok)
        assert all(ids == ref for ids in per_prompt)

    # Mixed-R per-rollout sampling returns tagged loop depths.
    out_mixed, loops_mixed = rft.generate_batch_rollouts(
        model, [[1, 2, 3]], num_samples=2, temperature=0.0, max_new_tokens=2,
        num_loops_per_rollout=[2, 3], return_rollout_loops=True, stop_ids=set(),
        pad_id=0, device=torch.device("cpu"), max_seq_len=64,
    )
    assert loops_mixed == [[2, 3]]
    assert len(out_mixed) == 1 and len(out_mixed[0]) == 2

    # Exact fallback path when cache is unavailable (no use_cache/past_key_values).
    class _NoCacheWrapper:
        def __init__(self, inner):
            self.inner = inner
            self.vocab_size = inner.tok_emb.weight.shape[0]
        def __call__(self, input_ids, num_loops=None):
            out = self.inner(input_ids, num_loops=num_loops, return_logits=True)
            return SimpleNamespace(logits=out.logits)
    fallback = _NoCacheWrapper(model)
    assert not rft._supports_kv_cache_path(fallback)
    out_fb = rft.generate_batch_rollouts(
        fallback, [[1, 2, 3]], num_samples=1, temperature=0.0, max_new_tokens=3,
        num_loops=2, stop_ids=set(), pad_id=0, device=torch.device("cpu"),
        max_seq_len=64,
    )
    assert out_fb == [[out[0][0]]]


# ---------------------------------------------------------------------------
# P2-16 / P1-28: legacy prepare_sft_reasoning fixes
# ---------------------------------------------------------------------------

def test_p2_16_legacy_svamp_orca_decontam_and_dead_constants(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    # SVAMP: gold must not be injected into the think trace.
    svamp = {
        "Body": "Tom had 45 marbles. ", "Question": "He lost 12. How many left?",
        "Answer": 33, "Equation": "45-12=33",
    }
    res = psr.format_svamp_row(svamp, tok, min_think_tokens=5, max_think_tokens=1024)
    assert res is not None
    asst = res[0]["messages"][1]["content"]
    think = psr.extract_think_block(asst)
    assert think is not None and "33" not in think
    assert asst.rstrip().endswith("#### 33")

    # Orca: strip #### markers regardless of position (no mid-answer leak in think).
    body = " ".join(f"step{i}" for i in range(20))
    orca = {"question": "Q?", "answer": f"{body}\n#### 12\ntrailing explanation"}
    ores = psr.format_orca_math_row(orca, tok, min_think_tokens=10)
    assert ores is not None
    oasst = ores[0]["messages"][1]["content"]
    othink = psr.extract_think_block(oasst)
    assert othink is not None and "####" not in othink
    assert oasst.rstrip().endswith("#### 12")

    # Dead token-target constants removed from every preset.
    for cfg in psr.SFT_PRESETS.values():
        assert "target_tokens_min" not in cfg
        assert "target_tokens_max" not in cfg

    # Legacy MC decontam indexing covers exact wrapped MC eval prompts; fail-closed.
    fake_mod = types.ModuleType("datasets")
    fake_mod.load_dataset = lambda ds_id, config, split, streaming=True: iter([
        {"goal": "Boil water", "sol1": "heat it", "sol2": "freeze it", "label": 0}
    ])
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)
    cf = ContaminationFilter(fail_closed=True)
    assert psr._add_mc_eval_decontam(cf, ["piqa"], verbose=False) == 1
    assert cf.is_contaminated("Question: Boil water\nAnswer:") is True
    assert cf.is_contaminated("Question: Boil water\nAnswer: heat it") is True

    # Fail-closed when an MC eval task cannot index.
    bad_mod = types.ModuleType("datasets")
    def _boom(*a, **k):
        raise RuntimeError("offline")
    bad_mod.load_dataset = _boom
    monkeypatch.setitem(sys.modules, "datasets", bad_mod)
    cf2 = ContaminationFilter(fail_closed=True)
    with pytest.raises(ValueError, match="failing closed"):
        psr._add_mc_eval_decontam(cf2, ["piqa"], verbose=False)

    # External empty contamination_filter is rejected fail-closed.
    with pytest.raises(ValueError, match="0 eval items"):
        psr.build_sft_reasoning_dataset(
            out_path=tmp_path / "o.jsonl", total_examples=2,
            offline_synth_only=True, tokenizer=tok,
            contamination_filter=ContaminationFilter(fail_closed=False),
        )

    # All MC mirrors failing must not kill the whole replay stream (healthy backfill).
    def _fake_single(repo, cfg_name, split, tag, tokenizer, seed, **kw):
        if tag == "dead":
            raise RuntimeError("all mirrors failed")
        for i in range(5):
            yield ({"raw_prompt": f"{tag} q{i}", "raw_completion": " ans",
                    "source": tag, "has_think": False}, 0, 10)
    monkeypatch.setattr(psr, "MC_REPLAY_SOURCES", (
        ("dead/repo", None, "train", "dead", 10),
        ("ok/repo", None, "train", "ok", 10),
    ))
    monkeypatch.setattr(psr, "_iter_single_mc_source", _fake_single)
    emitted = list(psr._iter_mc_replay(tok, limit=4, seed=42, contamination_filter=None))
    assert len(emitted) == 4
    assert all(rec["source"] == "ok" for rec, _, _ in emitted)
