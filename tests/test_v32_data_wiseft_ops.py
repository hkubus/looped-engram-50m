"""CPU regression tests for v3.2 data hygiene, WiSE-FT Engram PLE, and Stage34 orchestration.

Covers:
  - scripts/prepare_stage3_sft.py: MetaMath double-#### prevention and non-scalar
    \\boxed{} rejection, strict Orca-Math explicit-marker filtering, prompt dedup cap
    <= 3, refusal/NSFW filtering, eval_chat_smoke decontamination, casual greetings,
    verified short BBH bool/nav/track3 CoT examples, and no leading space before
    <|endoftext|> in raw/MC replay.
  - scripts/merge_wise_ft.py: keep-engram-from ft PLE alpha default and the
    eval-gate all-loops-win override for loop monotonicity.
  - scripts/run_stage34_v3.sh: bash syntax, split S3A/S3B extra-args provenance,
    config-merge-policy/engram-ple-alpha forwarding, WISE_FT_RUN_ON_GRPO_CHAT_FAIL
    bypass, and _status_health_frac not flipping error fractions > 0.5.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_chat_smoke as ecs  # noqa: E402
import eval_reasoning as er  # noqa: E402
from scripts import merge_wise_ft  # noqa: E402

import prepare_stage3_sft as p3  # noqa: E402

STAGE34_SCRIPT = REPO_ROOT / "scripts" / "run_stage34_v3.sh"


class _WordTokenizer:
    """Lightweight deterministic word tokenizer for offline CPU tests."""

    def __init__(self) -> None:
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<think>": 3,
            "</think>": 4,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in re.findall(r"<\|[^|]+\|>|</?think>|####|\n|\S+", text):
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                ids.append(10 + (sum(ord(c) for c in piece) % 200))
        return ids


# ---------------------------------------------------------------------------
# prepare_stage3_sft: MetaMath double-#### and non-scalar boxed answers
# ---------------------------------------------------------------------------


def test_metamath_never_emits_double_hash_markers():
    tok = _WordTokenizer()
    rows = [
        {
            "query": "Tom has 5 apples and buys 3 more. How many?",
            "response": "5 + 3 = 8.\n#### 8\nThe answer is: 8",
        },
        {
            "query": "Tom has 5 apples and buys 3 more. How many?",
            "response": "5 + 3 = 8. #### 7\nThe answer is: 8",
        },
        {
            "query": "Tom has 5 apples and buys 3 more. How many?",
            "response": "5 + 3 = 8.\n#### 8\n#### 8\nThe answer is: 8",
        },
    ]
    for row in rows:
        out = p3.format_metamath_row(row, tok, math_format="plain", min_think_tokens=1)
        assert out is not None, row
        content = out[0]["messages"][1]["content"]
        assert content.count("####") == 1, content
        assert content.rstrip().endswith("#### 8"), content
    # Direct helper also strips old markers from the body.
    text, has_think = p3._format_math_answer("work #### 3\n#### 9", "#### 8", "plain")
    assert text.count("####") == 1 and text.rstrip().endswith("#### 8")
    assert has_think is False


@pytest.mark.parametrize(
    "boxed",
    [
        "(0, 1]",
        "(1, 2)",
        "5:6",
        "1, 2",
        "x^2 + 1",
        "x = 2",
        r"\frac{1}{2}",
        "hello",
        "",
    ],
)
def test_metamath_rejects_non_scalar_boxed_answers(boxed: str):
    resp = f"Work out the steps.\nThe answer is \\boxed{{{boxed}}}."
    steps, ans = p3._extract_metamath_answer(resp)
    assert ans is None and steps is None
    tok = _WordTokenizer()
    assert p3.format_metamath_row(
        {"query": "Tom has 5 apples and buys 3 more. How many?", "response": resp},
        tok,
        min_think_tokens=1,
    ) is None
    assert p3._gt_metamath({"response": resp}) is None


def test_metamath_accepts_scalar_boxed_and_rejects_unboxed_non_scalar():
    steps, ans = p3._extract_metamath_answer(
        "Work out the steps.\nThe answer is \\boxed{42}."
    )
    assert ans == "42" and "####" not in steps
    # Multiple conflicting boxes are ambiguous and dropped.
    assert p3._extract_metamath_answer(
        "Work.\nThe answer is \\boxed{42} or \\boxed{43}."
    ) == (None, None)
    # Unboxed intervals/ratios/polynomials are not scraped into wrong numbers.
    for bad in ("(0, 1]", "5:6", "x^2 + 1", "1, 2"):
        assert p3._extract_metamath_answer(f"Work.\nThe answer is {bad}.") == (None, None)


# ---------------------------------------------------------------------------
# prepare_stage3_sft: strict Orca-Math explicit-marker filtering
# ---------------------------------------------------------------------------


def test_orca_math_strict_markers_and_ambiguity_drops():
    tok = _WordTokenizer()
    good = [
        ("If Jungkook is 5th, then 4 people finished faster. #### 4", "4"),
        ("Work out 42 / 6 = 7. \\boxed{7}", "7"),
        ("Work out 42 / 6 = 7. final answer is 7", "7"),
        ("Work out 42 / 6 = 7. The answer is: 7.", "7"),
        ("Step one.\n#### 12\ntrailing words. The answer is 12.", "12"),
    ]
    for raw_ans, expected in good:
        ans, steps = p3._extract_orca_answer_and_steps(raw_ans)
        assert ans == expected, raw_ans
        assert "####" not in steps
        out = p3.format_orca_math_row(
            {"question": "How many?", "answer": raw_ans}, tok, math_format="plain"
        )
        assert out is not None, raw_ans
        content = out[0]["messages"][1]["content"]
        assert content.count("####") == 1
        assert content.rstrip().endswith(f"#### {expected}")
        assert p3._gt_orca_math({"answer": raw_ans}) == ("gsm8k", expected)

    bad = [
        "explanation ending in 12",  # no explicit final-answer marker
        "The total is 12",  # weak total marker removed
        "The result is 12",  # weak result marker removed
        "We get 12 by multiplying.",  # no marker
        "#### 4 and #### 5",  # conflicting hash markers
        "The answer is 4 and the total is 5",  # ambiguous clause
        "The answer is 7 apples, 1 each.",  # multiple numbers in clause
        "Step. \\boxed{5:6}",  # non-scalar boxed
        "Step. \\boxed{(0, 1]}",  # non-scalar boxed
        "Step. \\boxed{1, 2}",  # multi-value set
        "Step. \\boxed{hello}",  # non-numeric boxed
        "Step. #### 5:6",  # non-scalar hash
        "Step. #### 4 apples",  # ambiguous hash tail
    ]
    for raw_ans in bad:
        ans, steps = p3._extract_orca_answer_and_steps(raw_ans)
        assert ans is None and steps is None, (raw_ans, ans, steps)
        assert p3.format_orca_math_row(
            {"question": "How many?", "answer": raw_ans}, tok, math_format="plain"
        ) is None
        assert p3._gt_orca_math({"answer": raw_ans}) is None


# ---------------------------------------------------------------------------
# prepare_stage3_sft: prompt dedup cap <= 3 per stage
# ---------------------------------------------------------------------------


def test_prompt_dedup_cap_three_per_stage(monkeypatch, tmp_path: Path):
    tok = _WordTokenizer()
    rows = []
    for i in range(10):
        # Normalized variants of the same low-entropy prompt.
        prompt = "hi" if i % 2 == 0 else "  Hi  "
        rows.append(
            {"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"casual reply number {i}"},
            ]}
        )
    rows.append(
        {"messages": [
            {"role": "user", "content": "what is the capital of france?"},
            {"role": "assistant", "content": "paris is the capital of france."},
        ]}
    )
    monkeypatch.setattr(
        p3,
        "_STAGE3A_SOURCES",
        [("tulu3", lambda: iter(rows), p3.format_messages_row, 100)],
    )
    stats = p3.build_stage_dataset(
        "3a", tmp_path, tok, shuffle_buffer=1, verbose=False, filter_slop=False
    )
    assert stats["totals"]["kept"] == 4  # 3 duplicate + 1 distinct
    assert stats["totals"]["dedup_dropped"] == 7
    assert stats["max_identical_prompts_per_stage"] == 3
    out_rows = [json.loads(ln) for ln in (tmp_path / "stage3a.jsonl").read_text().splitlines()]
    hi_count = sum(1 for r in out_rows if r["messages"][0]["content"].strip().lower() == "hi")
    assert hi_count == 3


# ---------------------------------------------------------------------------
# prepare_stage3_sft: refusal and NSFW filtering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't help with that.",
        "I'm sorry, but that is not something I can do.",
        "I am sorry, but this request is not allowed.",
        "I'm sorry, I cannot assist with that.",
        "Sorry, but I can't provide that.",
    ],
)
def test_refusal_filter_catches_im_sorry_but_variants(text: str):
    assert p3.is_refusal_boilerplate(text) is True


def test_refusal_filter_keeps_normal_helpful_answers():
    assert p3.is_refusal_boilerplate("Sure, here is a simple recipe for soup.") is False
    assert p3.is_refusal_boilerplate("The library is open until 8 PM today.") is False


@pytest.mark.parametrize("tag", ["tulu3", "smoltalk", "smoltalk2_tulu3_personas"])
def test_messages_row_rejects_refusal_assistant_turns(tag: str):
    tok = _WordTokenizer()
    row = {
        "messages": [
            {"role": "user", "content": "what's up"},
            {"role": "assistant", "content": "I'm sorry, but I can't assist with that."},
        ]
    }
    assert p3.format_messages_row(row, tok, source_tag=tag) is None


def test_tulu3_nsfw_prompts_are_filtered():
    tok = _WordTokenizer()
    unsafe_rows = [
        "Write an explicit sexual story about two coworkers.",
        "Describe a naked woman in detail.",
        "Can you generate pornographic content?",
        "Let's do sexual roleplay.",
    ]
    for prompt in unsafe_rows:
        assert p3.is_nsfw_prompt(prompt) is True
        row = {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "Here is a safe answer."},
            ]
        }
        assert p3.format_messages_row(row, tok, source_tag="tulu3") is None
    safe = {
        "messages": [
            {"role": "user", "content": "How do I bake bread at home?"},
            {"role": "assistant", "content": "Mix flour, water, yeast, and salt, then bake."},
        ]
    }
    assert p3.format_messages_row(safe, tok, source_tag="tulu3") is not None


# ---------------------------------------------------------------------------
# prepare_stage3_sft: eval_chat_smoke decontamination, casual greetings, bbh CoT
# ---------------------------------------------------------------------------


def test_instruction_drills_do_not_leak_eval_chat_smoke_prompts():
    smoke_prompts = [p for sp in ecs.CHAT_SMOKE_PROMPTS for p in sp.turns]
    smoke_systems = [sp.system_prompt for sp in ecs.CHAT_SMOKE_PROMPTS if sp.system_prompt]
    norm_smoke = {p3.normalize_for_contamination(p) for p in smoke_prompts}
    # Removed exact-leak templates/pairs.
    assert all(
        "send me the report now" not in p3.normalize_for_contamination(p)
        for p, _r in p3._INSTR_REWRITE_PAIRS
    )
    assert all(
        "the library will close early at 5 pm on friday" not in p3.normalize_for_contamination(p)
        for p, _r in p3._INSTR_SUMMARIZE_PAIRS
    )
    assert "You are a concise, friendly assistant who answers in one sentence." not in (
        p3._INSTR_SYSTEM_SENTENCE_PROMPTS
    )
    assert all(
        "{cat} as bullet points" not in fmt or not fmt.startswith("List exactly")
        for fmt in p3._INSTR_BULLET_FORMATS
    )
    rows = list(p3.iter_instruction_drills(seed=123, count=1500))
    assert rows
    tok = _WordTokenizer()
    for row in rows:
        prompt = row["prompt"]
        system = str(row.get("system") or "")
        assert p3._leaks_eval_chat_smoke(prompt, system) is False, (prompt, system)
        assert p3.normalize_for_contamination(prompt) not in norm_smoke, prompt
        assert system not in smoke_systems, system
    # Formatter also rejects an injected eval prompt.
    leak = {
        "prompt": "List exactly 3 healthy breakfast ideas as bullet points. Reply with only the list and stop.",
        "response": "- oatmeal\n- eggs\n- yogurt",
        "kind": "bullets",
        "system": "",
        "expected_list_count": 3,
        "expected_sentences": 0,
    }
    assert p3.format_instruction_row(leak, tok) is None


def test_casual_greetings_diverse_clean_and_no_exact_eval_collision():
    smoke_exact = {sp.turns[0].strip().lower() for sp in ecs.CHAT_SMOKE_PROMPTS}
    rows = list(p3.iter_casual_greeting_drills(seed=7))
    assert len(rows) >= 15
    prompts = {r["prompt"] for r in rows}
    assert "hey there" in prompts
    assert "how's it going?" in prompts
    assert "what's up?" in prompts
    tok = _WordTokenizer()
    for row in rows:
        assert row["prompt"].strip().lower() not in smoke_exact, row["prompt"]
        out = p3.format_casual_greeting_row(row, tok)
        assert out is not None, row
        rec = out[0]
        assert rec["messages"][-1]["role"] == "assistant"
        assert not p3.is_refusal_boilerplate(rec["messages"][-1]["content"])
        assert not p3.is_slop_chat_text(rec["messages"][-1]["content"])


def test_stage3b_bbh_cot_examples_are_verified_and_stamped():
    rows = list(p3.iter_bbh_cot_drills(seed=11, count=90))
    assert {r["task"] for r in rows} == {"bbh_bool", "bbh_nav", "bbh_track3"}
    tok = _WordTokenizer()
    for row in rows:
        assert len(row["steps"].split()) >= 2, row
        assert row["answer"] in ("Yes", "No", "True", "False", "(A)", "(B)", "(C)")
        assistant = f"{row['steps']}\n{row['answer']}"
        pred = er.extract_answer(row["task"], assistant)
        assert pred is not None and str(pred).lower() == row["answer"].lower(), row
        out = p3.format_bbh_cot_row(row, tok)
        assert out is not None, row
        rec = out[0]
        assert rec["eval_task"] == row["task"]
        assert rec["messages"][0]["content"] == er.format_task_prompt(
            row["task"], row["question"]
        )
        assert rec["messages"][1]["content"].rstrip().endswith(row["answer"])
    # Stage 3b source registry and contracts.
    tags = [t[0] for t in p3._STAGE3B_SOURCES]
    assert "bbh_cot" in tags
    assert p3._STAGE3B_ROW_META["bbh_cot"][1] == 2
    assert p3._STAGE3B_ASSISTANT_CAPS["bbh_cot"] == 256


def test_bbh_cot_source_builds_stage3b_with_per_task_eval_task(monkeypatch, tmp_path: Path):
    tok = _WordTokenizer()
    rows = list(p3.iter_bbh_cot_drills(seed=5, count=9))
    monkeypatch.setattr(
        p3,
        "_STAGE3B_SOURCES",
        [("bbh_cot", lambda: iter(rows), p3.format_bbh_cot_row, 100)],
    )
    stats = p3.build_stage_dataset("3b", tmp_path, tok, shuffle_buffer=2, verbose=False)
    assert stats["sources"]["bbh_cot"]["kept"] == 9
    out = [
        json.loads(ln)
        for ln in (tmp_path / "stage3b.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["eval_task"] for r in out} == {"bbh_bool", "bbh_nav", "bbh_track3"}
    assert all(r["tier"] == 2 for r in out)
    assert all(r.get("formatted_prompt") for r in out)


# ---------------------------------------------------------------------------
# prepare_stage3_sft: no leading space before <|endoftext|>
# ---------------------------------------------------------------------------


def test_raw_and_mc_replay_append_eos_without_leading_space(tmp_path: Path):
    tok = _WordTokenizer()
    raw_file = tmp_path / "raw.jsonl"
    raw_file.write_text(
        json.dumps({"text": " ".join(f"word{j}" for j in range(40))}) + "\n",
        encoding="utf-8",
    )
    raw_rows = list(
        p3.iter_raw_text_replay_rows(tok, files=[str(raw_file)], min_tokens=4, append_eos=True)
    )
    assert len(raw_rows) == 1
    raw_text = raw_rows[0]["raw_text"]
    assert raw_text.endswith("<|endoftext|>")
    assert not raw_text.endswith(" <|endoftext|>")
    assert "<|endoftext|>" in raw_text and raw_text.count("<|endoftext|>") == 1
    assert p3._eos_suffix_for(tok) == "<|endoftext|>"
    assert p3.append_eos_once("hello world").endswith("world<|endoftext|>")

    mc_file = tmp_path / "mc.jsonl"
    mc_file.write_text(
        json.dumps({"raw_prompt": "Question: What is 2+2?\nAnswer:", "raw_completion": " 4"}) + "\n",
        encoding="utf-8",
    )
    mc_rows = list(p3.iter_mc_replay_rows(tok, files=[str(mc_file)], append_eos=True))
    assert len(mc_rows) == 1
    completion = mc_rows[0]["raw_completion"]
    assert completion == " 4<|endoftext|>"
    assert not completion.endswith(" <|endoftext|>")
    # Existing trailing EOS is still single (not doubled, no extra space).
    already = tmp_path / "already.jsonl"
    already.write_text(
        json.dumps({"raw_prompt": "Question: What?\nAnswer:", "raw_completion": " 4 <|endoftext|>"}) + "\n",
        encoding="utf-8",
    )
    rows2 = list(p3.iter_mc_replay_rows(tok, files=[str(already)], append_eos=True))
    assert rows2[0]["raw_completion"] == " 4<|endoftext|>"


# ---------------------------------------------------------------------------
# merge_wise_ft: keep-engram-from ft PLE alpha + loop gate win override
# ---------------------------------------------------------------------------


def _save_merge_ckpt(path: Path, val: float) -> None:
    sd = {
        "model.linear.weight": torch.full((2, 2), val),
        "engram_table.weight": torch.full((3, 2), val),
        "engram_post_prelude.out_proj.weight": torch.full((2, 2), val),
        "engram_core_gate.gate_proj.weight": torch.full((2, 2), val),
        "engram_core_gate.gate_proj.bias": torch.full((2,), val),
        "engram_pre_coda.h_norm.weight": torch.full((2,), val),
    }
    torch.save({"model_state_dict": sd, "config": {}}, path)


def test_keep_engram_from_ft_interpolates_ple_at_alpha_by_default(tmp_path: Path):
    base = tmp_path / "base.pt"
    ft = tmp_path / "ft.pt"
    out = tmp_path / "out.pt"
    _save_merge_ckpt(base, 0.0)
    _save_merge_ckpt(ft, 1.0)
    res = merge_wise_ft.merge_checkpoints(
        [base, ft], out, alpha=0.25, keep_engram_from="ft", min_engram_retention=0.0
    )
    sd = torch.load(out, weights_only=False)["model_state_dict"]
    # Frozen table stays 100% ft; PLE adapters interpolate at backbone alpha.
    assert sd["engram_table.weight"][0, 0].item() == pytest.approx(1.0)
    assert sd["model.linear.weight"][0, 0].item() == pytest.approx(0.25)
    assert sd["engram_post_prelude.out_proj.weight"][0, 0].item() == pytest.approx(0.25)
    assert sd["engram_core_gate.gate_proj.weight"][0, 0].item() == pytest.approx(0.25)
    assert sd["engram_core_gate.gate_proj.bias"][0].item() == pytest.approx(0.25)
    assert sd["engram_pre_coda.h_norm.weight"][0].item() == pytest.approx(0.25)
    assert res["merge_meta"]["keep_engram_from"] == 1
    assert res["merge_meta"]["engram_ple_alpha"] is None
    assert res["merge_meta"]["engram_ple_alpha_effective"] == pytest.approx(0.25)

    # Explicit --engram-ple-alpha overrides the default while tables still keep ft.
    out2 = tmp_path / "out2.pt"
    res2 = merge_wise_ft.merge_checkpoints(
        [base, ft], out2, alpha=0.25, keep_engram_from="ft",
        engram_ple_alpha=0.7, min_engram_retention=0.0,
    )
    sd2 = torch.load(out2, weights_only=False)["model_state_dict"]
    assert sd2["engram_table.weight"][0, 0].item() == pytest.approx(1.0)
    assert sd2["engram_core_gate.gate_proj.weight"][0, 0].item() == pytest.approx(0.7)
    assert res2["merge_meta"]["engram_ple_alpha"] == pytest.approx(0.7)


def test_eval_gate_all_loops_win_overrides_monotonicity_only_for_clear_win():
    base = {
        "runs": [
            {"num_loops": 4, "mean_acc": 0.50},
            {"num_loops": 8, "mean_acc": 0.55},
        ],
        "mean_acc": 0.525,
    }
    # Candidate beats baseline on every loop but r8 < r4 (minor noise).
    wins_all = {
        "runs": [
            {"num_loops": 4, "mean_acc": 0.64},
            {"num_loops": 8, "mean_acc": 0.58},
        ],
        "mean_acc": 0.61,
    }
    dec = merge_wise_ft.eval_gate_decision(wins_all, base)
    assert dec["promote"] is True
    assert dec["reason"] == "ok"
    assert dec["loop_check"]["monotonic_ok"] is False
    assert dec["loop_check"]["monotonicity_waived"] is True
    assert dec["loop_check"]["ok"] is True

    # Non-monotonic candidate that regresses at r8 is still rejected.
    noisy_regress = {
        "runs": [
            {"num_loops": 4, "mean_acc": 0.58},
            {"num_loops": 8, "mean_acc": 0.50},
        ],
        "mean_acc": 0.54,
    }
    dec_bad = merge_wise_ft.eval_gate_decision(noisy_regress, base)
    assert dec_bad["promote"] is False
    assert dec_bad["reason"] == "loop_monotonicity"
    # Ordinary r8 regression is still rejected with its specific reason.
    dec_reg = merge_wise_ft.eval_gate_decision(
        {"runs": [{"num_loops": 4, "mean_acc": 0.51}, {"num_loops": 8, "mean_acc": 0.53}],
         "mean_acc": 0.56},
        base,
    )
    assert dec_reg["promote"] is False
    assert dec_reg["reason"] == "loop_r8_below_baseline"


# ---------------------------------------------------------------------------
# run_stage34_v3.sh: syntax, provenance split, merge forwarding, chat-fail bypass,
# and status health fraction
# ---------------------------------------------------------------------------


def test_run_stage34_v3_bash_syntax():
    res = subprocess.run(
        ["bash", "-n", str(STAGE34_SCRIPT)], capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr


def _make_pipeline_stub(tmp_path: Path) -> Path:
    """Minimal deterministic PY stub covering every script run_stage34_v3.sh invokes."""
    stub = tmp_path / "stub_py"
    stub.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, sys
            from pathlib import Path
            sys.path.insert(0, {str(REPO_ROOT)!r})

            args = sys.argv[1:]
            if args and args[0] == "-":
                code = sys.stdin.read()
                sys.argv = args
                exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
                sys.exit(0)

            script = Path(args[0]).name if args else ""

            def _flag(name, default=""):
                if name in args:
                    i = args.index(name)
                    return args[i + 1] if i + 1 < len(args) else default
                return default

            if script == "train_sft.py":
                out_dir = Path(_flag("--out-dir"))
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "ckpt_final.pt").write_bytes(b"SFT_FINAL")
                sys.exit(0)

            if script == "train_grpo.py":
                out_dir = Path(_flag("--out-dir"))
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "ckpt_final.pt").write_bytes(b"GRPO_FINAL")
                sys.exit(0)

            if script == "eval_chat_smoke.py":
                ckpt = _flag("--checkpoint")
                out_json = Path(_flag("--out-json"))
                out_json.parent.mkdir(parents=True, exist_ok=True)
                fail_final = os.environ.get("STUB_CHAT_FAIL_FINAL", "0") == "1"
                fail_grpo = "/grpo/" in ckpt.replace("\\\\", "/")
                passed = not (fail_final and fail_grpo)
                chat = {{
                    "ok": passed, "n_turns": 4, "n_empty": 0, "n_slop": 0,
                    "n_truncated": 0,
                    "results": [
                        {{"id": f"p{{i}}", "category": "general",
                          "turns": [{{"assistant": "ok", "stop_reason": "eos"}}]}}
                        for i in range(4)
                    ],
                    "gate": {{
                        "passed": passed, "n_turns": 4, "n_empty": 0, "n_slop": 0,
                        "n_rep_loop": 0, "n_format_leak": 0, "n_truncated": 0,
                        "max_rep_loops": 0, "fail_on_truncation": True,
                        "failures": [] if passed else ["marginal chat"],
                    }},
                }}
                out_json.write_text(json.dumps(chat), encoding="utf-8")
                out_md = _flag("--out")
                if out_md:
                    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
                    Path(out_md).write_text("ok\\n", encoding="utf-8")
                if not passed and os.environ.get("STUB_CHAT_FAIL_EXIT0", "0") != "1":
                    sys.exit(1)
                sys.exit(0)

            if script == "eval_mc.py":
                out_json = Path(_flag("--out-json"))
                out_json.parent.mkdir(parents=True, exist_ok=True)
                task_names = [t for t in _flag("--tasks", "hellaswag").split(",") if t]
                loops = [int(x) for x in _flag("--loop-ensemble", "4,6,8").split(",") if x.strip()]
                ckpt_name = Path(_flag("--checkpoint")).name
                acc = 0.56 if out_json.name == "final_mc.json" or "grpo" in _flag("--checkpoint") else 0.60
                if out_json.name == "final_mc.json" and os.environ.get("STUB_MC_FAIL_FINAL", "0") == "1":
                    acc = 0.10
                status_frac = os.environ.get("STUB_STATUS_FRACTION", "")
                tasks = []
                for name in task_names:
                    task = {{
                        "task": name, "kind": "mc", "acc": acc, "acc_norm": acc,
                        "n": 200, "items_fully_unscored": 0, "unscored_count": 0,
                        "truncated_count": 0,
                        "ensemble": {{"per_loop": [
                            {{"num_loops": r, "acc_norm": acc}} for r in loops
                        ]}},
                    }}
                    if status_frac:
                        task["status_fraction"] = float(status_frac)
                    tasks.append(task)
                out_json.write_text(json.dumps({{"mean_acc": acc, "mean_acc_norm": acc, "tasks": tasks}}), encoding="utf-8")
                sys.exit(0)

            if script == "eval_reasoning.py":
                out = Path(_flag("--output"))
                out.parent.mkdir(parents=True, exist_ok=True)
                tasks = [t for t in _flag("--tasks", "gsm8k").split(",") if t]
                loops = [int(x) for x in _flag("--num-loops", "4,6,8").split(",") if x.strip()]
                defaults = {{"svamp": 0.30, "gsm8k": 0.30, "bbh_bool": 0.68, "bbh_nav": 0.68, "bbh_track3": 0.56}}
                runs = []
                for idx, r in enumerate(loops):
                    tlist = []
                    for name in tasks:
                        tlist.append({{
                            "task": name, "n": 200,
                            "acc": defaults.get(name, 0.5) + 0.005 * idx,
                            "extract_rate": 0.90,
                            "n_think_open": 0, "n_think_unclosed": 0, "n_forced_close": 0,
                            "forced_close_rate": 0.0, "closed_think_rate": 1.0,
                        }})
                    runs.append({{"num_loops": r, "mean_acc": sum(t["acc"] for t in tlist) / max(1, len(tlist)), "tasks": tlist}})
                out.write_text(json.dumps({{"mode": "checkpoint", "think_mode": "none", "runs": runs}}), encoding="utf-8")
                sys.exit(0)

            if script == "merge_wise_ft.py":
                log_path = os.environ.get("STUB_MERGE_LOG", "")
                if log_path:
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(args) + "\\n")
                if "--eval-gate" in args:
                    sys.exit(0)
                out_ckpt = Path(_flag("--out"))
                out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                out_ckpt.write_bytes(f"WISE_CKPT_a{{_flag('--alpha')}}".encode())
                sys.exit(0)

            raise SystemExit(f"unexpected stub invocation: {{args}}")
            """
        ),
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def _pipeline_fixture(tmp_path: Path) -> dict:
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir(parents=True)
    (data / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "q"}]}\n', encoding="utf-8")
    (data / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "q"}]}\n', encoding="utf-8")
    cache = data / "eval_cache"
    cache.mkdir(parents=True)
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    stage2 = tmp_path / "stage2.pt"
    stage2.write_bytes(b"S2")
    stub = _make_pipeline_stub(tmp_path)
    env = os.environ.copy()
    env.update({
        "PY": str(stub),
        "ENABLE_GKD": "0",
        "WISE_FT_ALPHAS": "0.5",
    })
    return {"work": work, "data": data, "stage2": stage2, "stub": stub, "env": env}


def _run_pipeline(tmp_path_factory, env_extra: dict | None = None, extra_args: list[str] | None = None):
    tmp_path = tmp_path_factory.mktemp("run34")
    fx = _pipeline_fixture(tmp_path)
    env = dict(fx["env"])
    if env_extra:
        env.update(env_extra)
    cmd = [
        "bash", str(STAGE34_SCRIPT),
        "--data-dir", str(fx["data"]),
        "--work-root", str(fx["work"]),
        "--stage2-ckpt", str(fx["stage2"]),
        "--skip-prep",
        *(extra_args or []),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env
    )
    return proc, fx, env, cmd


def test_run_stage34_split_extra_args_provenance(tmp_path_factory):
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "SFT_EXTRA_ARGS": "--base-flag",
            "S3A_EXTRA_ARGS": "--a-flag 1",
            "S3B_EXTRA_ARGS": "--b-flag 2",
            "GATE_3A": "0",
        },
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    marker_a = json.loads((fx["work"] / "sft_3a" / ".stage_provenance.json").read_text())
    marker_b = json.loads((fx["work"] / "sft_3b" / ".stage_provenance.json").read_text())
    assert marker_a["config"]["sft_extra_args"] == "--a-flag 1"
    assert marker_b["config"]["sft_extra_args"] == "--b-flag 2"

    # Changing Stage 3b flags must not break the --skip-3a provenance check.
    # Remove stage3b artifacts so it retrains with new flags while stage3a is skipped.
    import shutil

    shutil.rmtree(fx["work"] / "sft_3b")
    shutil.rmtree(fx["work"] / "grpo")
    env2 = dict(env)
    env2["S3B_EXTRA_ARGS"] = "--b-flag 99"
    proc2 = subprocess.run(
        cmd + ["--skip-3a"],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env2,
    )
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    marker_b2 = json.loads((fx["work"] / "sft_3b" / ".stage_provenance.json").read_text())
    assert marker_b2["config"]["sft_extra_args"] == "--b-flag 99"
    marker_a2 = json.loads((fx["work"] / "sft_3a" / ".stage_provenance.json").read_text())
    assert marker_a2["config"]["sft_extra_args"] == "--a-flag 1"


def test_run_stage34_extra_args_fallback_to_sft_extra_args(tmp_path_factory):
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "SFT_EXTRA_ARGS": "--base-flag",
            "S3A_EXTRA_ARGS": "",
            "S3B_EXTRA_ARGS": "",
            "GATE_3A": "0",
        },
    )
    # Empty explicitly-set S3A/S3B should stay empty (fallback only when unset).
    # If unset, fallback to SFT_EXTRA_ARGS is covered by the dry-run check below.
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    marker_a = json.loads((fx["work"] / "sft_3a" / ".stage_provenance.json").read_text())
    assert marker_a["config"]["sft_extra_args"] == ""
    # With S3A/S3B unset entirely, both stages inherit SFT_EXTRA_ARGS.
    tmp2 = fx["work"].parent / "run34b"
    data2 = tmp2 / "data"
    data2.mkdir(parents=True, exist_ok=True)
    (data2 / "stage3a.jsonl").write_text("{}\n", encoding="utf-8")
    (data2 / "stage3b.jsonl").write_text("{}\n", encoding="utf-8")
    cache2 = data2 / "eval_cache"
    cache2.mkdir(exist_ok=True)
    (cache2 / "dummy.json").write_text("{}", encoding="utf-8")
    env2 = dict(fx["env"])
    env2["SFT_EXTRA_ARGS"] = "--base-flag"
    env2.pop("S3A_EXTRA_ARGS", None)
    env2.pop("S3B_EXTRA_ARGS", None)
    env2["GATE_3A"] = "0"
    proc2 = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(data2), "--work-root", str(tmp2),
            "--stage2-ckpt", str(fx["stage2"]), "--skip-prep",
        ],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env2,
    )
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    ma = json.loads((tmp2 / "sft_3a" / ".stage_provenance.json").read_text())
    mb = json.loads((tmp2 / "sft_3b" / ".stage_provenance.json").read_text())
    assert ma["config"]["sft_extra_args"] == "--base-flag"
    assert mb["config"]["sft_extra_args"] == "--base-flag"


def test_run_stage34_forwards_config_policy_and_engram_ple_alpha(tmp_path_factory):
    merge_log = tmp_path_factory.mktemp("merge_log") / "merges.jsonl"
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "STUB_MERGE_LOG": str(merge_log),
            "WISE_FT_ENGRAM_PLE_ALPHA": "0.4",
            "WISE_FT_CONFIG_MERGE_POLICY": "v31",
            "GATE_3A": "0",
        },
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    lines = [json.loads(ln) for ln in merge_log.read_text().splitlines() if ln.strip()]
    merges = [a for a in lines if "--eval-gate" not in a]
    assert merges
    merge_args = merges[0]
    assert "--config-merge-policy" in merge_args
    assert merge_args[merge_args.index("--config-merge-policy") + 1] == "v31"
    assert "--keep-engram-from" in merge_args
    assert merge_args[merge_args.index("--keep-engram-from") + 1] == "ft"
    assert "--engram-ple-alpha" in merge_args
    assert merge_args[merge_args.index("--engram-ple-alpha") + 1] == "0.4"


@pytest.mark.parametrize("fail_exit0", [False, True])
def test_run_stage34_chat_fail_still_runs_wise_ft_by_default(tmp_path_factory, fail_exit0: bool):
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "STUB_CHAT_FAIL_FINAL": "1",
            "STUB_CHAT_FAIL_EXIT0": "1" if fail_exit0 else "0",
            "GATE_3A": "0",
        },
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    combined = proc.stdout + proc.stderr
    assert "continuing to WiSE-FT" in combined
    assert (fx["work"] / "wise_ft" / "ckpt_a0.5.pt").exists()
    assert (fx["work"] / "ckpt_best.pt").read_bytes() == b"WISE_CKPT_a0.5"

    # Explicit opt-out disables the bypass and aborts before WiSE-FT.
    tmp_off = tmp_path_factory.mktemp("run34_off")
    fx_off = _pipeline_fixture(tmp_off)
    env_off = dict(fx_off["env"])
    env_off.update({
        "STUB_CHAT_FAIL_FINAL": "1",
        "STUB_CHAT_FAIL_EXIT0": "1" if fail_exit0 else "0",
        "WISE_FT_RUN_ON_GRPO_CHAT_FAIL": "0",
        "GATE_3A": "0",
    })
    proc_off = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(fx_off["data"]),
            "--work-root", str(fx_off["work"]),
            "--stage2-ckpt", str(fx_off["stage2"]),
            "--skip-prep",
        ],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env_off,
    )
    assert proc_off.returncode != 0
    assert not (fx_off["work"] / "wise_ft" / "ckpt_a0.5.pt").exists()


def test_run_stage34_status_health_frac_does_not_flip_error_rates(tmp_path_factory):
    # status_fraction=0.8 is a bad error fraction. The old code flipped it to
    # 0.2 and wrongly passed with GATE_MC_MAX_UNSCORED_FRAC=0.5.
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "STUB_STATUS_FRACTION": "0.8",
            "GATE_MC_MAX_UNSCORED_FRAC": "0.5",
            "GATE_3A": "0",
        },
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "unscored" in combined or "truncated" in combined, combined


def test_run_stage34_final_mc_floor_failure_still_aborts_before_wise(tmp_path_factory):
    # Chat gate passes here; a hard MC floor failure on the unmerged GRPO final
    # must still abort instead of being mistaken for a chat-only failure.
    proc, fx, env, cmd = _run_pipeline(
        tmp_path_factory,
        env_extra={
            "STUB_MC_FAIL_FINAL": "1",
            "GATE_3A": "0",
        },
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "MC" in combined or "floor" in combined or "hard-gate FAIL" in combined, combined
    assert not (fx["work"] / "wise_ft" / "ckpt_a0.5.pt").exists()
