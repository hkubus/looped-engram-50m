"""Tests for the Stage 3c on-policy rejection-sampling RFT pipeline.

Covers:
  - scripts/generate_rft_rollouts.py prompt normalization (flat + messages rows),
    decontamination, dedup, determinism, and synthetic verifiable prompts.
  - Trajectory filter (hygiene) + outcome filter (oracle verification) accounting.
  - Batched rollout sampling with a scripted stub model and with a real tiny
    looped_engram v4 model on CPU.
  - End-to-end run_rft with an injected stub generator: kept-row selection,
    Stage 3a replay mixing, manifest accounting, determinism.
  - scripts/run_stage3_sft.sh --dry-run with and without --enable-rft.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from config import get_preset_config  # noqa: E402
from model import build_model  # noqa: E402
from reasoning_tasks import ContaminationFilter  # noqa: E402

import generate_rft_rollouts as rft  # noqa: E402
import prepare_stage3_sft as p3  # noqa: E402


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _ScriptedModel:
    """Stub model: one-hot logits favoring a scripted token per forward call."""

    def __init__(self, vocab_size: int, script: list[int]) -> None:
        self.vocab_size = vocab_size
        self.script = script
        self.calls = 0
        self.seen_batch_sizes: list[int] = []
        self.seen_num_loops: list[object] = []

    def __call__(self, input_ids: torch.Tensor, num_loops=None):
        self.calls += 1
        self.seen_batch_sizes.append(int(input_ids.shape[0]))
        self.seen_num_loops.append(num_loops)
        step = self.calls - 1
        tok = self.script[min(step, len(self.script) - 1)]
        logits = torch.full(
            (input_ids.shape[0], input_ids.shape[1], self.vocab_size), -1e9
        )
        logits[:, :, tok] = 1e9
        return SimpleNamespace(logits=logits)


class _StubGenerator:
    """Duck-typed RolloutGenerator returning scripted rollouts per prompt."""

    def __init__(self, script) -> None:
        self.script = script  # callable(prompt_text) -> list[str]
        self.calls: list[list[str]] = []

    def generate(self, prompts: list[str]) -> list[list[str]]:
        self.calls.append(list(prompts))
        return [list(self.script(p)) for p in prompts]


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _tiny_v4_overrides(**extra):
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=250,
    )
    base.update(extra)
    return base


# ---------------------------------------------------------------------------
# Prompt normalization + loading
# ---------------------------------------------------------------------------

def test_normalize_prompt_record_flat():
    rp = rft.normalize_prompt_record(
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"}
    )
    assert rp is not None
    assert rp.question == "What is 2+2?"
    assert rp.answer == "4"
    assert rp.task == "gsm8k"
    # question/query aliases and target/final_answer aliases.
    rp2 = rft.normalize_prompt_record({"question": "q?", "target": "7"})
    assert rp2 is not None and rp2.question == "q?" and rp2.answer == "7"
    rp3 = rft.normalize_prompt_record({"query": "q?", "final_answer": "9"})
    assert rp3 is not None and rp3.answer == "9"
    # Missing question or answer -> None.
    assert rft.normalize_prompt_record({"prompt": "no answer"}) is None
    assert rft.normalize_prompt_record({"answer": "4"}) is None
    assert rft.normalize_prompt_record("not a dict") is None


def test_normalize_prompt_record_messages():
    # stage3b-style row: answer extracted from the assistant turn.
    rec = {
        "messages": [
            {"role": "user", "content": "Natalia sold 48 clips. How many total?"},
            {"role": "assistant", "content": "<think>\n48+24=72\n</think>\n#### 72"},
        ],
        "source": "metamath",
    }
    rp = rft.normalize_prompt_record(rec)
    assert rp is not None
    assert rp.question == "Natalia sold 48 clips. How many total?"
    assert rp.answer == "72"
    assert rp.source == "metamath"
    # Explicit answer field wins over extraction.
    rec2 = dict(rec)
    rec2["answer"] = "72"
    assert rft.normalize_prompt_record(rec2).answer == "72"
    # No extractable answer -> None.
    rec3 = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there friend"},
        ]
    }
    assert rft.normalize_prompt_record(rec3) is None


def test_load_prompts_decontam_dedup_determinism(tmp_path: Path):
    eval_q = "John has 3 apples and buys 2 more. How many apples does he have?"
    cf = ContaminationFilter(ngram_size=13, overlap_threshold=0.75)
    cf.add_eval_text(eval_q)
    rows = [
        {"prompt": eval_q, "answer": "5"},                       # contaminated
        {"prompt": "What is 2+2?", "answer": "4"},               # clean
        {"prompt": "What is 2+2?", "answer": "4"},               # duplicate
        {"prompt": "What is 3+3?", "answer": "6"},               # clean
        {"prompt": "no answer row"},                             # unusable
    ]
    f = _write_jsonl(tmp_path / "prompts.jsonl", rows)
    prompts = rft.load_prompts([str(f)], contamination_filter=cf, seed=42, verbose=False)
    questions = [p.question for p in prompts]
    assert eval_q not in questions
    assert sorted(questions) == ["What is 2+2?", "What is 3+3?"]
    # Deterministic order for the same seed.
    again = rft.load_prompts([str(f)], contamination_filter=cf, seed=42, verbose=False)
    assert [p.question for p in again] == questions
    # max_prompts cap.
    capped = rft.load_prompts(
        [str(f)], contamination_filter=cf, seed=42, max_prompts=1, verbose=False
    )
    assert len(capped) == 1
    # Missing file is skipped with a warning, not a crash.
    assert rft.load_prompts([str(tmp_path / "nope.jsonl")], verbose=False) == []


def test_load_prompts_synthetic_verifiable():
    prompts = rft.load_prompts([], seed=42, synthetic=6, verbose=False)
    assert len(prompts) == 6
    for p in prompts:
        assert p.question and p.answer
        assert p.task in ("gsm8k", "svamp", "bbh_bool", "bbh_nav", "bbh_track3")
        assert p.source.startswith("synthetic_")
    # Deterministic for the same seed.
    again = rft.load_prompts([], seed=42, synthetic=6, verbose=False)
    assert [p.question for p in again] == [p.question for p in prompts]
    # Synthetic prompts respect the contamination filter.
    cf = ContaminationFilter(ngram_size=13, overlap_threshold=0.75)
    cf.add_eval_text(prompts[0].question)
    filtered = rft.load_prompts([], seed=42, synthetic=6, contamination_filter=cf, verbose=False)
    assert all(p.question != prompts[0].question for p in filtered)


def test_build_generation_prompt_wrapper():
    rp = rft.RFTPrompt(question="What is 2+2?", answer="4", task="gsm8k")
    wrapped = rft.build_generation_prompt(rp, wrap=True)
    assert "#### " in wrapped and "2+2" in wrapped
    assert rft.build_generation_prompt(rp, wrap=False) == "What is 2+2?"
    # Unknown task falls back to the raw question even when wrapping.
    rp2 = rft.RFTPrompt(question="raw?", answer="x", task="unknown_task")
    assert rft.build_generation_prompt(rp2, wrap=True) == "raw?"


# ---------------------------------------------------------------------------
# Two-stage filter
# ---------------------------------------------------------------------------

def test_trajectory_filter_reasons():
    ok, reason = rft.trajectory_filter("", max_tokens=512)
    assert (ok, reason) == (False, "empty")
    ok, reason = rft.trajectory_filter("hi <|im_end|> there", max_tokens=512)
    assert (ok, reason) == (False, "forbidden_token")
    ok, reason = rft.trajectory_filter("one two three four five", max_tokens=3)
    assert (ok, reason) == (False, "too_long")
    ok, reason = rft.trajectory_filter(
        "In today's fast-paced world, we must delve into things", max_tokens=512
    )
    assert (ok, reason) == (False, "slop")
    ok, reason = rft.trajectory_filter("wait\nwait\nwait\nwait\nwait", max_tokens=512)
    assert (ok, reason) == (False, "repetition_loop")
    ok, reason = rft.trajectory_filter("<think>unclosed trace", max_tokens=512)
    assert (ok, reason) == (False, "malformed_think")
    ok, reason = rft.trajectory_filter(
        "<think>\n2+2=4\n</think>\n#### 4", max_tokens=512
    )
    assert (ok, reason) == (True, "ok")
    # Custom token counter is honored.
    ok, reason = rft.trajectory_filter(
        "a b c d", max_tokens=3, count_tokens=lambda t: len(t.split())
    )
    assert (ok, reason) == (False, "too_long")


def test_verify_outcome_oracle():
    assert rft.verify_outcome("<think>2+2=4</think>\n#### 4", "gsm8k", "4") == (True, "4")
    assert rft.verify_outcome("#### 5", "gsm8k", "4")[0] is False
    assert rft.verify_outcome("no answer here", "gsm8k", "4") == (False, None)
    assert rft.verify_outcome("True", "bbh_bool", "True")[0] is True
    assert rft.verify_outcome("False", "bbh_bool", "True")[0] is False
    # Unknown task -> extractor raises -> treated as incorrect, not a crash.
    assert rft.verify_outcome("#### 4", "nope", "4") == (False, None)


def test_filter_prompt_rollouts_accounting_and_shortest_preference():
    rollouts = [
        "<think>\nlong reasoning trace with many words here\n</think>\n#### 4",  # correct, long
        "#### 4",                                                                  # correct, short
        "#### 5",                                                                  # wrong answer
        "wait wait wait wait wait wait wait",                                     # loop
        "<think>unclosed",                                                        # malformed
    ]
    res = rft.filter_prompt_rollouts(
        rollouts, task="gsm8k", target="4", max_per_prompt=1, max_tokens=512
    )
    # Shortest clean correct trace wins.
    assert res["kept"] == ["#### 4"]
    assert res["traj_rejected"] == 2  # loop + malformed
    assert res["outcome_rejected"] == 1  # wrong answer
    assert res["correct_total"] == 2
    assert res["correct_overflow"] == 1  # second correct trace over the cap
    assert res["reject_reasons"]["repetition_loop"] == 1
    assert res["reject_reasons"]["malformed_think"] == 1
    assert res["reject_reasons"]["wrong_answer"] == 1
    assert len(res["all_lens"]) == 5

    res2 = rft.filter_prompt_rollouts(
        rollouts, task="gsm8k", target="4", max_per_prompt=2, max_tokens=512
    )
    assert res2["kept"] == ["#### 4", rollouts[0]]  # shortest first
    assert res2["correct_overflow"] == 0
    # Length cap rejects over-long rollouts at the trajectory stage.
    res3 = rft.filter_prompt_rollouts(
        ["#### 4", "word " * 100 + "#### 4"],
        task="gsm8k", target="4", max_per_prompt=2, max_tokens=10,
    )
    assert res3["kept"] == ["#### 4"]
    assert res3["traj_rejected"] == 1
    assert res3["reject_reasons"]["too_long"] == 1


# ---------------------------------------------------------------------------
# Batched rollout generation
# ---------------------------------------------------------------------------

def test_generate_batch_rollouts_stub_model():
    vocab = 16
    stop = {3}
    model = _ScriptedModel(vocab, script=[7, 8, 3])
    prompts = [[1, 2], [4, 5, 6]]  # different lengths exercise right-padding
    out = rft.generate_batch_rollouts(
        model,
        prompts,
        num_samples=2,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=8,
        num_loops=4,
        stop_ids=stop,
        pad_id=0,
        device=torch.device("cpu"),
        max_seq_len=64,
    )
    assert len(out) == 2
    for per_prompt in out:
        assert len(per_prompt) == 2
        for ids in per_prompt:
            assert ids == [7, 8]  # stop token 3 is not included
    # One batched forward per step, all 4 rows (2 prompts x 2 samples) per call.
    assert model.calls == 3
    assert all(b == 4 for b in model.seen_batch_sizes)
    assert all(nl == 4 for nl in model.seen_num_loops)


def test_generate_batch_rollouts_max_tokens_and_immediate_stop():
    vocab = 16
    # max_new_tokens caps the sequence even without a stop token.
    model = _ScriptedModel(vocab, script=[7, 7, 7, 7])
    out = rft.generate_batch_rollouts(
        model, [[1, 2]], num_samples=3, temperature=0.0, max_new_tokens=2,
        stop_ids=set(), pad_id=0, device=torch.device("cpu"), max_seq_len=64,
    )
    assert out == [[[7, 7], [7, 7], [7, 7]]]
    # Immediate stop -> empty continuations.
    model2 = _ScriptedModel(vocab, script=[3])
    out2 = rft.generate_batch_rollouts(
        model2, [[1, 2]], num_samples=2, temperature=0.7, max_new_tokens=8,
        stop_ids={3}, pad_id=0, device=torch.device("cpu"), max_seq_len=64,
    )
    assert out2 == [[[], []]]
    # Empty prompt list -> empty result.
    assert rft.generate_batch_rollouts(model2, [], num_samples=2) == []


def test_generate_batch_rollouts_real_tiny_v4_model():
    """Batched sampling runs against a real (tiny) looped_engram v4 model on CPU."""
    torch.manual_seed(0)
    cfg = get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides())
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()
    out = rft.generate_batch_rollouts(
        model,
        [[1, 2, 3], [4, 5]],
        num_samples=2,
        temperature=0.0,  # argmax: deterministic
        max_new_tokens=3,
        num_loops=2,
        stop_ids={1},
        pad_id=0,
        device=torch.device("cpu"),
        max_seq_len=64,
    )
    assert len(out) == 2
    for per_prompt in out:
        assert len(per_prompt) == 2
        for ids in per_prompt:
            assert len(ids) <= 3
            assert all(0 <= t < 256 for t in ids)
            assert 1 not in ids  # stop token never included


# ---------------------------------------------------------------------------
# End-to-end run_rft with an injected stub generator
# ---------------------------------------------------------------------------

def _rft_args(tmp_path: Path, prompts_file: Path, extra: list[str]) -> list[str]:
    return [
        "--ckpt", str(tmp_path / "unused_ckpt.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--batch-size", "2",
        "--num-samples", "3",
        "--max-per-prompt", "2",
        "--seed", "42",
    ] + extra


def _scripted_rollouts(prompt: str) -> list[str]:
    if "2+2" in prompt:
        return [
            "<think>\n2+2=4\n</think>\n#### 4",   # correct
            "#### 4",                             # correct (shortest)
            "#### 5",                             # wrong
        ]
    if "3+3" in prompt:
        return [
            "wait wait wait wait wait wait wait",  # loop
            "<think>unclosed",                     # malformed
            "#### 7",                              # wrong
        ]
    return [
        "<think>\n10/2=5\n</think>\n#### 5",       # correct
        "#### 5",                                  # correct
        "#### 5",                                  # correct (overflow at cap 2)
    ]


def test_run_rft_end_to_end_stub_generator(tmp_path: Path):
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
        {"prompt": "What is 3+3?", "answer": "6", "task": "gsm8k"},
        {"prompt": "What is 10/2?", "answer": "5", "task": "gsm8k"},
    ])
    stage3a = _write_jsonl(tmp_path / "stage3a.jsonl", [
        {"messages": [{"role": "user", "content": f"chat q {i}"},
                      {"role": "assistant", "content": f"chat a {i}"}],
         "source": "tulu3", "has_think": False}
        for i in range(20)
    ])
    args = rft.parse_args(_rft_args(tmp_path, prompts_file, [
        "--replay-3a-frac", "0.5",
        "--stage3a-jsonl", str(stage3a),
    ]))
    gen = _StubGenerator(_scripted_rollouts)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)

    # Accounting: 3 prompts x 3 rollouts; correct = 2 + 0 + 3 = 5.
    assert manifest["prompts_seen"] == 3
    assert manifest["total_rollouts"] == 9
    assert manifest["correct_rollouts"] == 5
    assert abs(manifest["pass_at_1"] - 5.0 / 9.0) < 1e-6
    assert abs(manifest["pass_at_n"] - 2.0 / 3.0) < 1e-6  # 2 of 3 prompts have a correct rollout
    assert manifest["pass_at_n_n"] == 3
    assert manifest["traj_rejected"] == 2   # loop + malformed (3+3 prompt)
    assert manifest["outcome_rejected"] == 2  # wrong answers (2+2 and 3+3 prompts)
    assert manifest["correct_overflow"] == 1  # third correct trace on the 10/2 prompt
    # Kept rows: 2 (2+2) + 0 (3+3) + 2 (10/2, capped) = 4 RFT rows.
    assert manifest["kept_rows"] == 4
    assert manifest["reject_reasons"]["repetition_loop"] == 1
    assert manifest["reject_reasons"]["malformed_think"] == 1
    assert manifest["reject_reasons"]["wrong_answer"] == 2
    for key in ("p50", "p90", "p95", "p99", "max", "mean"):
        assert key in manifest["kept_assistant_token_percentiles"]
        assert key in manifest["rollout_token_percentiles"]

    # Replay mixing at frac 0.5: n_replay = round(4 * 0.5/0.5) = 4.
    replay = manifest["replay"]
    assert replay["status"] == "mixed"
    assert replay["rft_rows"] == 4
    assert replay["replay_rows_kept"] == 4
    assert replay["final_rows"] == 8
    assert abs(replay["exact_replay_fraction"] - 0.5) < 1e-6

    out_path = tmp_path / "out" / "stage3c_rft.jsonl"
    rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    rft_rows = [r for r in rows if r["source"].startswith("rft_")]
    replay_rows = [r for r in rows if r["source"] == "tulu3"]
    assert len(rft_rows) == 4
    assert len(replay_rows) == 4
    # Replay rows are verbatim stage3a records.
    a_rows = {json.dumps(r, sort_keys=True) for r in
              (json.loads(ln) for ln in stage3a.read_text(encoding="utf-8").splitlines())}
    for r in replay_rows:
        assert json.dumps(r, sort_keys=True) in a_rows
    # RFT rows: user turn is the exact (wrapped) generation prompt, assistant is the
    # kept rollout; shortest correct trace preferred.
    for r in rft_rows:
        assert r["messages"][-1]["role"] == "assistant"
        assert "#### " in r["messages"][0]["content"]  # eval wrapper applied
        assert r["rft"]["task"] == "gsm8k"
    kept_texts = sorted(r["messages"][1]["content"] for r in rft_rows)
    assert "#### 4" in kept_texts
    assert kept_texts.count("#### 5") == 2  # 10/2 prompt kept 2 of its 3 correct traces
    # The 3+3 prompt contributed no rows (all rollouts rejected).
    assert all("3+3" not in r["messages"][0]["content"] for r in rft_rows)

    # Manifest file on disk matches the returned dict.
    on_disk = json.loads((tmp_path / "out" / "stage3c_rft_manifest.json").read_text())
    assert on_disk == manifest

    # Determinism: identical inputs + seed -> identical output bytes.
    args2 = rft.parse_args(_rft_args(tmp_path, prompts_file, [
        "--replay-3a-frac", "0.5",
        "--stage3a-jsonl", str(stage3a),
        "--out-dir", str(tmp_path / "out2"),
    ]))
    gen2 = _StubGenerator(_scripted_rollouts)
    manifest2 = rft.run_rft(args2, generator=gen2, contamination_filter=None)
    assert manifest2 == manifest
    assert (tmp_path / "out2" / "stage3c_rft.jsonl").read_text(encoding="utf-8") == \
        out_path.read_text(encoding="utf-8")


def test_run_rft_replay_disabled_and_no_stage3a(tmp_path: Path):
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    # frac 0.0 disables replay entirely.
    args = rft.parse_args(_rft_args(tmp_path, prompts_file, ["--replay-3a-frac", "0.0"]))
    manifest = rft.run_rft(args, generator=_StubGenerator(_scripted_rollouts),
                           contamination_filter=None)
    assert manifest["replay"]["status"] == "disabled"
    rows = [json.loads(ln) for ln in
            (tmp_path / "out" / "stage3c_rft.jsonl").read_text().splitlines()]
    assert len(rows) == manifest["kept_rows"] == 2
    assert all(r["source"].startswith("rft_") for r in rows)

    # frac > 0 but no stage3a.jsonl anywhere -> skipped with a warning, RFT rows kept.
    args2 = rft.parse_args(_rft_args(tmp_path, prompts_file, [
        "--replay-3a-frac", "0.15", "--out-dir", str(tmp_path / "out_b"),
    ]))
    manifest2 = rft.run_rft(args2, generator=_StubGenerator(_scripted_rollouts),
                            contamination_filter=None)
    assert manifest2["replay"]["status"] == "skipped_no_stage3a"
    rows2 = [json.loads(ln) for ln in
             (tmp_path / "out_b" / "stage3c_rft.jsonl").read_text().splitlines()]
    assert len(rows2) == manifest2["kept_rows"]


def test_run_rft_decontamination_blocks_eval_prompts(tmp_path: Path):
    eval_q = "John has 3 apples and buys 2 more. How many apples does he have?"
    cf = ContaminationFilter(ngram_size=13, overlap_threshold=0.75)
    cf.add_eval_text(eval_q)
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": eval_q, "answer": "5"},
        {"prompt": "What is 2+2?", "answer": "4"},
    ])
    args = rft.parse_args(_rft_args(tmp_path, prompts_file, []))
    gen = _StubGenerator(_scripted_rollouts)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=cf)
    assert manifest["prompts_seen"] == 1
    # The contaminated prompt was never sent to the generator.
    sent = [p for call in gen.calls for p in call]
    assert all(eval_q not in p for p in sent)


def test_run_rft_no_prompts_raises(tmp_path: Path):
    empty = _write_jsonl(tmp_path / "empty.jsonl", [])
    args = rft.parse_args(_rft_args(tmp_path, empty, []))
    with pytest.raises(SystemExit):
        rft.run_rft(args, generator=_StubGenerator(_scripted_rollouts),
                    contamination_filter=None)


def test_rft_cli_defaults():
    args = rft.parse_args(["--ckpt", "/tmp/c.pt", "--out-dir", "/tmp/o"])
    assert args.num_samples == 8
    assert args.temperature == 0.7
    assert args.top_p == 0.95
    assert args.max_new_tokens == 512
    assert args.max_per_prompt == 2
    assert args.replay_3a_frac == 0.15
    assert args.dtype == "bf16"
    assert args.batch_size == 8
    assert args.num_loops is None
    # replay frac range validated like the stage 3 builder.
    with pytest.raises(SystemExit):
        rft.parse_args(["--ckpt", "/tmp/c.pt", "--out-dir", "/tmp/o",
                        "--replay-3a-frac", "0.9"])


# ---------------------------------------------------------------------------
# run_stage3_sft.sh --dry-run wiring
# ---------------------------------------------------------------------------

def _run_runner(tmp_path: Path, extra_args: list[str], env: dict | None = None):
    cmd = [
        "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
        "--variant", "looped_engram_50m_v4",
        "--stage2-ckpt", str(tmp_path / "s2.pt"),
        "--data-dir", str(tmp_path / "data"),
        "--work-root", str(tmp_path / "w"),
        "--dry-run",
    ] + extra_args
    import os

    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, env=full_env)


def test_run_stage3_sft_sh_dry_run_default_no_rft(tmp_path: Path):
    res = _run_runner(tmp_path, [])
    assert res.returncode == 0, res.stderr
    assert "stage3a" in res.stdout
    assert "stage3b" in res.stdout
    # Stage 3c is off by default: no rollout generation, no stage3c training.
    assert "generate_rft_rollouts" not in res.stdout
    assert "stage3c" not in res.stdout


def test_run_stage3_sft_sh_dry_run_enable_rft(tmp_path: Path):
    res = _run_runner(tmp_path, ["--enable-rft"])
    assert res.returncode == 0, res.stderr
    out = res.stdout
    # Rollout generation from the stage 3b checkpoint with the spec defaults.
    assert "scripts/generate_rft_rollouts.py" in out
    gen_line = [ln for ln in out.splitlines() if "generate_rft_rollouts.py" in ln][0]
    assert "stage3b/ckpt_final.pt" in gen_line
    for flag in ("--num-samples 8", "--temperature 0.7", "--top-p 0.95",
                 "--max-new-tokens 512", "--max-per-prompt 2",
                 "--replay-3a-frac 0.15", "--dtype bf16", "--batch-size 8"):
        assert flag in gen_line, flag
    # Stage 3c SFT: from the 3b ckpt, fresh out-dir, low LR, short budget, stage tag.
    sft_lines = [ln for ln in out.splitlines()
                 if "train_sft.py" in ln and "stage3c" in ln]
    assert len(sft_lines) == 1
    sft = sft_lines[0]
    assert "stage3b/ckpt_final.pt" in sft
    assert "--lr 5e-6" in sft
    assert "--max-tokens 20000000" in sft
    assert "--stage-tag stage3c" in sft
    assert "stage3c_rft.jsonl" in sft
    assert "--out-dir" in sft and "stage3c_rft" in sft
    # Eval after 3c is wired too.
    assert "eval_after_3c" in out


def test_run_stage3_sft_sh_dry_run_enable_rft_via_env(tmp_path: Path):
    res = _run_runner(tmp_path, [], env={"ENABLE_RFT": "1"})
    assert res.returncode == 0, res.stderr
    assert "generate_rft_rollouts.py" in res.stdout
    assert "--stage-tag stage3c" in res.stdout


def test_run_stage3_sft_sh_dry_run_rft_knob_overrides(tmp_path: Path):
    res = _run_runner(tmp_path, ["--enable-rft"], env={
        "RFT_NUM_SAMPLES": "4",
        "RFT_TEMPERATURE": "0.9",
        "S3C_LR": "1e-6",
        "S3C_MAX_TOKENS": "5000000",
        "RFT_NUM_LOOPS": "6",
        "RFT_SYNTHETIC": "100",
    })
    assert res.returncode == 0, res.stderr
    out = res.stdout
    gen_line = [ln for ln in out.splitlines() if "generate_rft_rollouts.py" in ln][0]
    assert "--num-samples 4" in gen_line
    assert "--temperature 0.9" in gen_line
    assert "--num-loops 6" in gen_line
    assert "--synthetic 100" in gen_line
    sft = [ln for ln in out.splitlines() if "train_sft.py" in ln and "stage3c" in ln][0]
    assert "--lr 1e-6" in sft
    assert "--max-tokens 5000000" in sft
