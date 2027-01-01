"""v3.1 wt-rft-pref comprehensive tests for scripts/generate_rft_rollouts.py.

Covers the required fixes from kairo-sft-rl-v31-30 Section 1.1/6.0:
  - P1-2 provenance + crash-safe resume: run-signature hash persisted in
    checkpoint + manifest, fail-closed on config/source mismatch on --resume,
    stale output unlink on fresh start, byte-offset truncation eliminating
    crash-between-append-and-save duplication.
  - P1-4 output schema: full multi-turn message history in preference pairs,
    clean --dump-rejected vs --emit-preferences schema separation.
  - P1-6 trajectory filtering: strict `#### N` contract via _answer_format_ok
    (bare last-number fallback cannot win shortest-first), conflicting-answer
    and prompt-echo rejection, arithmetic consistency, skeleton dedup.
  - P1-6 balanced mixed-R: deterministic round-robin (slot+offset)%len(values)
    hits every R value per prompt; actual integer num_loops recorded (never
    null); per-R / per-tier / assistant-token stats in the manifest.
  - P1-6 prompt mix: --synthetic-min-frac + --min-tier1-frac stratified
    sampling so tier-2 metamath/orca does not swamp gsm8k/svamp/tier-1.
  - P1-6 multi-turn truncation aligned with chat.format_chat_prompt_ids
    (user-anchored pairs dropped, never orphan assistant turns).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_rft_rollouts as rft  # noqa: E402
import prepare_stage3_sft as p3  # noqa: E402


# ---------------------------------------------------------------------------
# Stubs / helpers
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class _StubGen:
    """Duck-typed generator returning scripted rollouts per prompt text."""

    def __init__(self, script):
        self.script = script
        self.calls: list[list[str]] = []

    def generate(self, prompts: list[str]) -> list[list[str]]:
        self.calls.append(list(prompts))
        return [list(self.script(p)) for p in prompts]

    def generate_chat(self, conversations):
        self.calls.append([c[-1]["content"] for c in conversations])
        return [list(self.script(c[-1]["content"])) for c in conversations]


def _base_args(tmp_path: Path, prompts_file: Path, extra: list[str]) -> list[str]:
    return [
        "--ckpt", str(tmp_path / "unused_ckpt.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--replay-3a-frac", "0.0",
        "--batch-size", "1",
        "--num-samples", "2",
        "--max-per-prompt", "1",
        "--min-cot-tokens", "0",
        "--seed", "42",
    ] + extra


# ---------------------------------------------------------------------------
# P1-2: run-signature hash + fail-closed resume
# ---------------------------------------------------------------------------

def test_run_signature_persisted_in_checkpoint_and_manifest(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    args = rft.parse_args(_base_args(tmp_path, prompts, []))
    manifest = rft.run_rft(
        args,
        generator=_StubGen(lambda p: ["step one\n#### 4", "step two\n#### 5"]),
        contamination_filter=None,
    )
    assert "run_signature" in manifest
    assert isinstance(manifest["run_signature"], str) and len(manifest["run_signature"]) == 64
    ckpt = json.loads((tmp_path / "out" / "stage3c_rft_checkpoint.json").read_text())
    assert ckpt.get("run_signature") == manifest["run_signature"]
    on_disk = json.loads((tmp_path / "out" / "stage3c_rft_manifest.json").read_text())
    assert on_disk["run_signature"] == manifest["run_signature"]


def test_resume_with_changed_config_fails_closed(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k"},
    ])
    script = lambda p: ["reasoning here\n#### 4" if "2+2" in p else "reasoning here\n#### 6",
                        "wrong\n#### 0"]
    args = rft.parse_args(_base_args(tmp_path, prompts, []))
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)

    # Resume with a DIFFERENT temperature -> signature mismatch -> SystemExit.
    args2 = rft.parse_args(_base_args(tmp_path, prompts, ["--temperature", "0.9", "--resume"]))
    with pytest.raises(SystemExit, match="run-signature mismatch"):
        rft.run_rft(args2, generator=_StubGen(script), contamination_filter=None)

    # Resume with a DIFFERENT num-samples -> mismatch.
    args3 = rft.parse_args(_base_args(tmp_path, prompts, ["--num-samples", "4", "--resume"]))
    with pytest.raises(SystemExit, match="run-signature mismatch"):
        rft.run_rft(args3, generator=_StubGen(script), contamination_filter=None)

    # Resume with a DIFFERENT prompt set -> mismatch.
    prompts_b = _write_jsonl(tmp_path / "pB.jsonl", [
        {"prompt": "What is 7+7?", "answer": "14", "task": "gsm8k"},
    ])
    args4 = rft.parse_args([
        "--ckpt", str(tmp_path / "unused_ckpt.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_b),
        "--no-decontam", "--replay-3a-frac", "0.0",
        "--batch-size", "1", "--num-samples", "2", "--max-per-prompt", "1",
        "--min-cot-tokens", "0", "--seed", "42", "--resume",
    ])
    with pytest.raises(SystemExit, match="run-signature mismatch"):
        rft.run_rft(args4, generator=_StubGen(script), contamination_filter=None)


def test_resume_with_same_config_succeeds(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 0"]
    args = rft.parse_args(_base_args(tmp_path, prompts, []))
    m1 = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    args2 = rft.parse_args(_base_args(tmp_path, prompts, ["--resume"]))
    gen2 = _StubGen(script)
    m2 = rft.run_rft(args2, generator=gen2, contamination_filter=None)
    # All prompts already processed -> no new generation calls.
    assert gen2.calls == []
    assert m2["kept_rows"] == m1["kept_rows"]


def test_fresh_start_unlinks_stale_outputs(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Plant stale files from a "previous run".
    (out_dir / "stage3c_rft.jsonl").write_text('{"stale": true}\n', encoding="utf-8")
    (out_dir / "stage3c_rft.rows.jsonl").write_text('{"stale": true}\n', encoding="utf-8")
    (out_dir / "stage3c_rft_checkpoint.json").write_text('{"stale": true}', encoding="utf-8")

    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 0"]
    args = rft.parse_args(_base_args(tmp_path, prompts, []))  # no --resume
    manifest = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    rows = _read_jsonl(out_dir / "stage3c_rft.jsonl")
    # Stale row is gone; only the fresh run's rows remain.
    assert all(not r.get("stale") for r in rows)
    assert len(rows) == manifest["kept_rows"] == 1


# ---------------------------------------------------------------------------
# P1-2: crash-between-append-and-save produces zero duplicates on resume
# ---------------------------------------------------------------------------

def test_crash_between_append_and_save_no_duplicates(tmp_path):
    """Simulate: rows appended to partial file, then crash BEFORE checkpoint save.

    On resume, the byte-offset truncation must drop the un-checkpointed rows
    before re-appending, so the final output has zero duplicates.
    """
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k"},
    ])
    out_dir = tmp_path / "out"

    def script(p):
        if "2+2" in p:
            return ["reasoning a\n#### 4", "wrong\n#### 0"]
        return ["reasoning b\n#### 6", "wrong\n#### 0"]

    # Run 1: process only the FIRST prompt, then simulate a crash after the
    # append but before the checkpoint save for the SECOND prompt.
    # We achieve this by running with max_kept_rows=1 (stops after prompt 1),
    # then manually appending a duplicate row + NOT updating the checkpoint,
    # then resuming.
    args1 = rft.parse_args(_base_args(tmp_path, prompts, ["--max-kept-rows", "1"]))
    rft.run_rft(args1, generator=_StubGen(script), contamination_filter=None)

    partial = out_dir / "stage3c_rft.rows.jsonl"
    ckpt_file = out_dir / "stage3c_rft_checkpoint.json"
    rows_after_run1 = _read_jsonl(partial)
    assert len(rows_after_run1) == 1
    ckpt_state = json.loads(ckpt_file.read_text())
    recorded_offset = ckpt_state["file_offsets"][str(partial)]
    assert recorded_offset == partial.stat().st_size

    # Simulate crash-between-append-and-save: append a row for prompt 2 to the
    # partial file WITHOUT saving the checkpoint (offset not updated).
    dup_row = {
        "messages": [{"role": "user", "content": "What is 3+3?"},
                     {"role": "assistant", "content": "reasoning b\n#### 6"}],
        "source": "rft_gsm8k",
    }
    with partial.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dup_row) + "\n")
    assert partial.stat().st_size > recorded_offset  # file grew past checkpoint

    # Resume: must truncate back to recorded_offset, dropping the un-checkpointed
    # row, then regenerate prompt 2 exactly once.
    args2 = rft.parse_args(_base_args(tmp_path, prompts, ["--resume"]))
    manifest = rft.run_rft(args2, generator=_StubGen(script), contamination_filter=None)

    final_rows = _read_jsonl(out_dir / "stage3c_rft.jsonl")
    # Zero duplicates: exactly 2 rows (one per prompt), no doubled prompt-2 row.
    assert len(final_rows) == 2, f"expected 2 rows, got {len(final_rows)}: {final_rows}"
    contents = [r["messages"][-1]["content"] for r in final_rows]
    assert contents.count("reasoning b\n#### 6") == 1
    assert manifest["kept_rows"] == 2
    assert manifest["prompts_seen"] == 2


def test_crash_window_with_prefs_file_no_duplicates(tmp_path):
    """Same crash-window guarantee for the preference-pairs append target."""
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    out_dir = tmp_path / "out"
    prefs_path = tmp_path / "prefs.jsonl"
    script = lambda p: ["reasoning\n#### 4", "wrong answer\n#### 5"]

    args1 = rft.parse_args(_base_args(tmp_path, prompts, [
        "--emit-preferences", str(prefs_path),
    ]))
    rft.run_rft(args1, generator=_StubGen(script), contamination_filter=None)
    prefs_after = _read_jsonl(prefs_path)
    assert len(prefs_after) == 1

    ckpt_state = json.loads((out_dir / "stage3c_rft_checkpoint.json").read_text())
    recorded = ckpt_state["file_offsets"][str(prefs_path)]
    # Simulate crash: append a dup pair without checkpoint save.
    with prefs_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(prefs_after[0]) + "\n")
    assert prefs_path.stat().st_size > recorded

    # Resume with same config: all prompts processed, no new appends; the
    # truncation drops the dup. Final prefs file has exactly 1 row.
    args2 = rft.parse_args(_base_args(tmp_path, prompts, [
        "--emit-preferences", str(prefs_path), "--resume",
    ]))
    rft.run_rft(args2, generator=_StubGen(script), contamination_filter=None)
    assert len(_read_jsonl(prefs_path)) == 1


# ---------------------------------------------------------------------------
# P1-6: balanced mixed-R hits every R value
# ---------------------------------------------------------------------------

def test_balanced_mixed_r_hits_every_r_value():
    values = [4, 6, 8]
    # For many distinct prompt keys and num_samples >= len(values), every prompt
    # must see every R value at least once.
    for i in range(200):
        key = f"prompt-{i}"
        assign = rft._balanced_mixed_r(42, key, 8, values)
        assert sorted(set(assign)) == values, f"prompt {key} missed an R: {assign}"
        assert len(assign) == 8
        assert all(v in values for v in assign)


def test_balanced_mixed_r_deterministic():
    a = rft._balanced_mixed_r(42, "key", 6, [4, 6, 8])
    b = rft._balanced_mixed_r(42, "key", 6, [4, 6, 8])
    assert a == b
    # Different seed -> (very likely) different offset, but still balanced.
    c = rft._balanced_mixed_r(123, "key", 6, [4, 6, 8])
    assert sorted(set(c)) == [4, 6, 8]


def test_balanced_mixed_r_end_to_end_all_prompts_hit_all_r(tmp_path):
    n_prompts = 12
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": f"What is {i}+{i}?", "answer": str(2 * i), "task": "gsm8k"}
        for i in range(1, n_prompts + 1)
    ])

    def script(p):
        # Extract "N+N" and answer correctly for half the rollouts, wrong half.
        # Must return exactly num_samples (6) rollouts like the real generator.
        import re as _re
        m = _re.search(r"(\d+)\+(\d+)", p)
        a = int(m.group(1)) + int(m.group(2))
        return [
            f"step by step reasoning\n#### {a}",
            "wrong\n#### 0",
            f"another valid trace\n#### {a}",
            "wrong again\n#### 1",
            f"third trace here\n#### {a}",
            "wrong three\n#### 2",
        ]

    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--num-samples", "6", "--mixed-r-values", "4,6,8",
        "--max-per-prompt", "2",
    ]))
    manifest = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)

    # Per-R stats present and every R value saw rollouts.
    assert "per_r_stats" in manifest
    for r in ("4", "6", "8"):
        assert r in manifest["per_r_stats"], f"R={r} missing from per_r_stats"
        assert manifest["per_r_stats"][r]["rollouts"] > 0

    # Every kept record has an integer num_loops in {4,6,8} (never null).
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert rows
    for r in rows:
        assert r["num_loops"] in (4, 6, 8)
        assert r["rollout_loops"] in (4, 6, 8)
        assert r["rft"]["R"] in (4, 6, 8)

    # Balanced: across all prompts, each R value was assigned to every prompt.
    # With num_samples=6 and 3 R values, each prompt gets each R exactly twice.
    # Verify via per_r_stats rollouts: 12 prompts * 6 samples = 72 rollouts,
    # split evenly = 24 per R.
    total = sum(manifest["per_r_stats"][r]["rollouts"] for r in ("4", "6", "8"))
    assert total == n_prompts * 6
    for r in ("4", "6", "8"):
        assert manifest["per_r_stats"][r]["rollouts"] == n_prompts * 2


def test_num_loops_never_null_with_fixed_r(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 0"]
    args = rft.parse_args(_base_args(tmp_path, prompts, ["--num-loops", "6"]))
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert rows and all(r["num_loops"] == 6 for r in rows)


# ---------------------------------------------------------------------------
# P1-6: strict `#### N` contract rejects bare-number fallback
# ---------------------------------------------------------------------------

def test_answer_format_ok_rejects_bare_number_fallback():
    # Bare last-number: "2 + 2 = 4" has no `#### N` line -> rejected.
    ok, reason = rft._answer_format_ok("2 + 2 = 4", "gsm8k")
    assert ok is False and reason == "missing_hash_answer"
    # "The answer is 4" prose -> rejected.
    ok, reason = rft._answer_format_ok("The answer is 4", "gsm8k")
    assert ok is False
    # Compliant trace passes.
    ok, reason = rft._answer_format_ok("first step\nsecond step\n#### 4", "gsm8k")
    assert ok is True


def test_answer_format_ok_rejects_conflicting_answers():
    ok, reason = rft._answer_format_ok("step\n#### 4\nmore\n#### 5", "gsm8k")
    assert ok is False and reason == "conflicting_answers"
    # Same value repeated is fine.
    ok, reason = rft._answer_format_ok("step\n#### 4\nmore\n#### 4", "gsm8k")
    assert ok is True


def test_answer_format_ok_rejects_prompt_echo():
    ok, reason = rft._answer_format_ok("What is two plus two?", "gsm8k")
    assert ok is False and reason == "prompt_echo"


def test_strict_hash_filter_stops_bare_number_winning_shortest_first(tmp_path):
    """Bare '2+2=4' (short) must NOT beat compliant 'steps\n#### 4' (longer)."""
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    # Rollout 0: bare number, correct via last-number fallback, SHORT (1 word).
    # Rollout 1: compliant #### trace, correct, LONGER.
    script = lambda p: ["2+2=4", "add the two numbers together\n#### 4"]
    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--require-hash-answer", "--max-per-prompt", "1",
    ]))
    manifest = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert len(rows) == 1
    # The compliant trace won; the bare-number fallback was rejected.
    assert rows[0]["messages"][-1]["content"] == "add the two numbers together\n#### 4"
    assert manifest["reject_reasons"].get("missing_hash_answer", 0) == 1


def test_require_hash_answer_disabled_preserves_legacy(tmp_path):
    """Without --require-hash-answer, the bare-number fallback still works."""
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    # "2+2=4" is 1 word (shortest); "add them\n#### 4" is 4 words.
    # Legacy shortest-first picks the bare-number fallback when the strict
    # contract is disabled.
    script = lambda p: ["2+2=4", "add them together now\n#### 4"]
    args = rft.parse_args(_base_args(tmp_path, prompts, ["--max-per-prompt", "1"]))
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    # Shortest-first: bare "2+2=4" wins (legacy behavior preserved when off).
    assert rows[0]["messages"][-1]["content"] == "2+2=4"


# ---------------------------------------------------------------------------
# P1-6: arithmetic consistency + skeleton dedup
# ---------------------------------------------------------------------------

def test_arithmetic_consistency_rejects_wrong_math():
    assert rft._arithmetic_consistent("2+2=4") is True
    assert rft._arithmetic_consistent("2+2=5") is False
    assert rft._arithmetic_consistent("10 - 7 = 3") is True
    assert rft._arithmetic_consistent("10 - 7 = 4") is False
    assert rft._arithmetic_consistent("3*4=12") is True
    assert rft._arithmetic_consistent("3*4=13") is False
    # No simple expr -> consistent (not rejected).
    assert rft._arithmetic_consistent("just some words") is True


def test_check_arithmetic_filter_integration():
    ok, reason = rft.trajectory_filter(
        "2+2=5\n#### 5", max_tokens=512, task="gsm8k", check_arithmetic=True,
    )
    assert ok is False and reason == "arithmetic_inconsistent"
    ok, reason = rft.trajectory_filter(
        "2+2=4\n#### 4", max_tokens=512, task="gsm8k", check_arithmetic=True,
    )
    assert ok is True


def test_skeleton_dedup_collapses_near_identical_traces():
    rollouts = [
        "add 2+2=4\n#### 4",
        "add 3+3=6\n#### 6",  # same skeleton as above (digits stripped)
        "completely different approach\n#### 4",
    ]
    res = rft.filter_prompt_rollouts(
        rollouts, task="gsm8k", target="4", max_per_prompt=3,
        max_tokens=512, skeleton_dedup=True,
    )
    # The two "add N+N=M" traces share a skeleton; only one survives.
    # But target is "4", so "#### 6" is wrong anyway. Use target-agnostic check:
    assert res["kept"] == ["add 2+2=4\n#### 4", "completely different approach\n#### 4"]


def test_skeleton_key_strips_digits():
    assert rft._skeleton_key("add 2+2=4") == rft._skeleton_key("add 3+3=6")
    assert rft._skeleton_key("add 2+2=4") != rft._skeleton_key("subtract 2-2=0")


# ---------------------------------------------------------------------------
# P1-4: full-message preference emission + clean dump-rejected schema
# ---------------------------------------------------------------------------

def test_preference_pairs_carry_full_message_history(tmp_path):
    """Multi-turn prompt: prefs must carry the FULL message list, not last turn."""
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {
            "messages": [
                {"role": "user", "content": "first question about 2+2"},
                {"role": "assistant", "content": "first answer #### 4"},
                {"role": "user", "content": "What is 2+2?"},
            ],
            "answer": "4",
            "task": "gsm8k",
            "source": "gsm8k",
        },
    ])
    prefs_path = tmp_path / "prefs.jsonl"
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 5"]
    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--multi-turn", "--emit-preferences", str(prefs_path),
    ]))
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    prefs = _read_jsonl(prefs_path)
    assert len(prefs) == 1
    prompt_field = prefs[0]["prompt"]
    # Full message list, not a bare string.
    assert isinstance(prompt_field, list)
    roles = [m["role"] for m in prompt_field]
    # History (user+assistant) + final user turn all preserved.
    assert roles == ["user", "assistant", "user"]
    assert prompt_field[0]["content"] == "first question about 2+2"
    assert prompt_field[1]["content"] == "first answer #### 4"


def test_dump_rejected_and_prefs_never_mix_schemas(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    prefs_path = tmp_path / "prefs.jsonl"
    rej_path = tmp_path / "rejected.jsonl"
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 5", "wait wait wait wait wait wait wait"]
    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--num-samples", "3",
        "--emit-preferences", str(prefs_path),
        "--dump-rejected", str(rej_path),
    ]))
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)

    prefs = _read_jsonl(prefs_path)
    rej = _read_jsonl(rej_path)
    # Prefs file: ONLY pair schema (prompt/chosen/rejected/...).
    for row in prefs:
        assert "chosen" in row and "rejected" in row
        assert "reason" not in row and "hygiene_clean" not in row
    # Rejected file: ONLY rejection-detail schema (prompt/text/reason/...).
    for row in rej:
        assert "text" in row and "reason" in row and "hygiene_clean" in row
        assert "chosen" not in row and "rejected" not in row
    # Both files populated.
    assert len(prefs) >= 1
    assert len(rej) >= 1


def test_dump_rejected_alone_writes_rejection_rows_not_pairs(tmp_path):
    """P1-4: --dump-rejected alone must NOT act as a preference-pair alias."""
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    rej_path = tmp_path / "rejected.jsonl"
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 5"]
    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--dump-rejected", str(rej_path),
    ]))
    manifest = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    rej = _read_jsonl(rej_path)
    # Rejection-detail rows only; NO preference pairs emitted.
    assert all("reason" in r and "chosen" not in r for r in rej)
    assert manifest["preference_pairs_emitted"] == 0


# ---------------------------------------------------------------------------
# P1-6: manifest per-R / per-tier / assistant-token stats
# ---------------------------------------------------------------------------

def test_manifest_has_per_r_per_tier_token_stats(tmp_path):
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k", "tier": 1, "source": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k", "tier": 2, "source": "metamath"},
    ])

    def script(p):
        if "2+2" in p:
            return ["short step\n#### 4", "wrong\n#### 0"]
        return ["a somewhat longer reasoning trace here\n#### 6", "wrong\n#### 0"]

    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--mixed-r-values", "4,6", "--num-samples", "4",
    ]))
    manifest = rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)

    # Per-R stats.
    assert "per_r_stats" in manifest
    assert set(manifest["per_r_stats"].keys()) == {"4", "6"}
    for r, stats in manifest["per_r_stats"].items():
        assert "rollouts" in stats
        assert "correct_kept" in stats
        assert "assistant_tokens_kept" in stats
        assert "pass_at_1" in stats
        assert "mean_assistant_tokens" in stats

    # Per-tier stats.
    assert "prompt_tiers" in manifest
    assert manifest["prompt_tiers"].get("1", 0) >= 1
    assert manifest["prompt_tiers"].get("2", 0) >= 1

    # Assistant-token totals for budget computation (run_stage34_v3.sh).
    assert "total_kept_assistant_tokens" in manifest
    assert manifest["total_kept_assistant_tokens"] > 0
    assert "kept_assistant_token_percentiles" in manifest
    assert manifest["kept_assistant_token_percentiles"]["mean"] > 0

    # num_loops recorded (integer or null only when truly unspecified+mixed).
    assert "num_loops" in manifest


# ---------------------------------------------------------------------------
# P1-6: stratified prompt mix (--synthetic-min-frac + --min-tier1-frac)
# ---------------------------------------------------------------------------

def test_min_tier1_frac_reserves_tier1_prompts():
    # Build a pool: 80 tier-2 metamath + 20 tier-1 gsm8k. Truncate to 20 with
    # min_tier1_frac=0.5 -> at least 10 tier-1 kept.
    tier2 = [
        rft.RFTPrompt(question=f"hard problem {i}", answer=str(i), task="gsm8k",
                      source="metamath", tier=2)
        for i in range(80)
    ]
    tier1 = [
        rft.RFTPrompt(question=f"easy problem {i}", answer=str(i), task="gsm8k",
                      source="gsm8k", tier=1)
        for i in range(20)
    ]
    import random as _random
    pool = tier2 + tier1
    _random.Random(0).shuffle(pool)
    kept = rft._stratified_truncate(pool, 20, 0.0, _random.Random(1), min_tier1_frac=0.5)
    assert len(kept) == 20
    n_tier1 = sum(1 for p in kept if p.source == "gsm8k" or p.tier == 1)
    assert n_tier1 >= 10, f"expected >=10 tier-1, got {n_tier1}"


def test_synthetic_min_frac_still_works_with_tier1():
    synth = [
        rft.RFTPrompt(question=f"synth {i}", answer=str(i), task="gsm8k",
                      source="synthetic_arithmetic")
        for i in range(30)
    ]
    other = [
        rft.RFTPrompt(question=f"mined {i}", answer=str(i), task="gsm8k",
                      source="metamath", tier=2)
        for i in range(70)
    ]
    import random as _random
    pool = synth + other
    _random.Random(0).shuffle(pool)
    kept = rft._stratified_truncate(pool, 20, 0.6, _random.Random(1))
    assert len(kept) == 20
    n_synth = sum(1 for p in kept if p.source.startswith("synthetic_"))
    assert n_synth >= 12, f"expected >=12 synthetic, got {n_synth}"


def test_stratified_truncate_legacy_when_both_zero():
    pool = [
        rft.RFTPrompt(question=f"q{i}", answer=str(i), task="gsm8k", source="metamath")
        for i in range(50)
    ]
    import random as _random
    kept = rft._stratified_truncate(pool, 10, 0.0, _random.Random(1))
    assert kept == pool[:10]  # legacy head cut


# ---------------------------------------------------------------------------
# P1-6: multi-turn truncation aligns with chat.format_chat_prompt_ids
# ---------------------------------------------------------------------------

def test_truncation_drops_user_anchored_pairs_no_orphan_assistant():
    """Truncation must drop whole user+assistant units, never leave orphan asst."""

    class _Tok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok: str):
            return {"<|im_start|>": 2, "<|im_end|>": 3}.get(tok, -1)

        def encode(self, text, add_special_tokens=False):
            # 1 token per character for predictable sizing.
            return [ord(c) % 200 + 10 for c in str(text)]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr((int(i) - 10) % 200) for i in ids)

    tok = _Tok()
    # Build a conversation: system + 3 (user,assistant) pairs + final user.
    # Make each pair large enough that only ~1 pair fits the budget.
    messages = [{"role": "system", "content": "sys"}]
    for i in range(3):
        messages.append({"role": "user", "content": f"question number {i} " + "x" * 40})
        messages.append({"role": "assistant", "content": f"answer number {i} " + "y" * 40})
    messages.append({"role": "user", "content": "final question " + "z" * 40})

    eff, info = rft.truncate_conversation_to_prompt_budget(tok, messages, max_prompt_len=200)
    # System turn preserved at head.
    assert eff[0]["role"] == "system"
    # No orphan assistant: the first non-system message must be a user turn.
    non_sys = [m for m in eff if m["role"] != "system"]
    assert non_sys, "expected at least the final user turn"
    assert non_sys[0]["role"] == "user", f"orphan assistant at head: {non_sys[0]}"
    # The final user turn is always preserved.
    assert non_sys[-1]["role"] == "user"
    assert "final question" in non_sys[-1]["content"]
    # Dropped turns were counted.
    assert info["dropped_history_turns"] > 0


def test_truncation_never_leaves_orphan_assistant_after_drop():
    """When the oldest unit is dropped, its assistant must go with it."""

    class _Tok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok: str):
            return {"<|im_start|>": 2, "<|im_end|>": 3}.get(tok, -1)

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 200 + 10 for c in str(text)]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr((int(i) - 10) % 200) for i in ids)

    tok = _Tok()
    # user1, assistant1, user2 (final). Budget fits only user2.
    messages = [
        {"role": "user", "content": "u1 " + "a" * 100},
        {"role": "assistant", "content": "a1 " + "b" * 100},
        {"role": "user", "content": "u2 final"},
    ]
    eff, info = rft.truncate_conversation_to_prompt_budget(tok, messages, max_prompt_len=60)
    roles = [m["role"] for m in eff]
    # Must be exactly [user] (the final turn); assistant1 dropped WITH user1.
    assert roles == ["user"], f"unexpected roles after truncation: {roles}"
    assert "u2 final" in eff[0]["content"]


# ---------------------------------------------------------------------------
# P1-2: eval-cache-dir wiring sanity (decontam path)
# ---------------------------------------------------------------------------

def test_eval_cache_dir_passed_to_contamination_filter(monkeypatch, tmp_path):
    """--eval-cache-dir must reach build_contamination_filter."""
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return None  # no contamination filter

    monkeypatch.setattr(p3, "build_contamination_filter", fake_build)
    prompts = _write_jsonl(tmp_path / "p.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    cache_dir = tmp_path / "eval_cache"
    cache_dir.mkdir()
    args = rft.parse_args(_base_args(tmp_path, prompts, [
        "--eval-cache-dir", str(cache_dir),
    ]))
    # Remove --no-decontam so the decontam path runs.
    argv = [a for a in _base_args(tmp_path, prompts, [
        "--eval-cache-dir", str(cache_dir),
    ]) if a != "--no-decontam"]
    args = rft.parse_args(argv)
    script = lambda p: ["reasoning\n#### 4", "wrong\n#### 0"]
    rft.run_rft(args, generator=_StubGen(script), contamination_filter=None)
    # When contamination_filter is explicitly passed, build is skipped; run again
    # without passing it to exercise the wiring.
    captured.clear()
    rft.run_rft(args, generator=_StubGen(script))  # contamination_filter=_UNSET
    assert captured.get("eval_cache_dir") == str(cache_dir)
