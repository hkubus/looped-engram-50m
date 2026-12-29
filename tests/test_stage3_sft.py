"""Tests for the Stage 3 two-stage SFT pipeline.

Covers:
  - train_sft.py v4 variant acceptance + stage3a/stage3b presets + --stage-tag.
  - The --ckpt/--resume conflict guard (stage-handoff hazard).
  - scripts/prepare_stage3_sft.py filters: trace-length caps, degenerate repetition,
    slop/english filtering, decontamination, and per-source formatters.
  - ChatML formatting + assistant-only masking of builder output via train_sft.
  - A tiny v4 synthetic smoke step and a full 3a -> 3b handoff on CPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_sft  # noqa: E402
from config import get_preset_config  # noqa: E402
from model import build_model  # noqa: E402
from reasoning_tasks import ContaminationFilter  # noqa: E402

import prepare_stage3_sft as p3  # noqa: E402


class _WordTokenizer:
    """Lightweight deterministic word tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % (self.vocab_size - 10)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids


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


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


# ---------------------------------------------------------------------------
# train_sft.py CLI: v4 variants, stage presets, handoff guard
# ---------------------------------------------------------------------------

def test_v4_variants_accepted_by_variant_flag():
    for variant in ("looped_engram_50m_v4", "looped_engram_100m_v4"):
        args = train_sft.parse_args(["--variant", variant])
        assert args.variant == variant


def test_stage3_presets():
    a = train_sft.parse_args(["--preset", "stage3a", "--variant", "looped_engram_50m_v4"])
    assert a.lr == 1.5e-5
    assert a.max_tokens == 60_000_000
    assert a.lr_schedule == "wsd"
    assert a.loop_schedule == "uniform"
    assert (a.min_loops, a.max_loops) == (4, 8)
    assert a.stage_tag == "stage3a"

    b = train_sft.parse_args(["--preset", "stage3b", "--variant", "looped_engram_50m_v4"])
    assert b.lr == 1e-5
    assert b.max_tokens == 80_000_000
    assert b.loop_schedule == "high_weighted"
    assert (b.min_loops, b.max_loops) == (4, 8)
    assert b.stage_tag == "stage3b"

    # Explicit overrides win over preset defaults.
    c = train_sft.parse_args(["--preset", "stage3b", "--lr", "3e-5", "--max-tokens", "1000"])
    assert c.lr == 3e-5
    assert c.max_tokens == 1000
    assert c.stage_tag == "stage3b"


def test_ckpt_resume_conflict_refused(tmp_path: Path):
    """--ckpt (new stage) + --resume (old stage state) must be refused, not silently merged."""
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [
        {"messages": [
            {"role": "user", "content": "What is 2 plus 2?"},
            {"role": "assistant", "content": "2 plus 2 is 4. #### 4"},
        ]},
    ])
    out_dir = tmp_path / "run"
    # First create a real checkpoint in out_dir via a 1-step run.
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4", "--sft-data", str(data),
        "--out-dir", str(out_dir), "--device", "cpu", "--dtype", "fp32",
        "--no-compile", "--no-fused-ops", "--ce-backend", "chunked",
        "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
        "--max-steps", "1", "--save-every", "1", "--log-every", "1",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
    ])
    train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert (out_dir / "ckpt_final.pt").is_file()

    # Now --ckpt + --resume auto in the same out-dir must raise.
    bad = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4", "--sft-data", str(data),
        "--out-dir", str(out_dir), "--ckpt", str(out_dir / "ckpt_final.pt"),
        "--resume", "auto", "--device", "cpu", "--dtype", "fp32", "--no-compile",
        "--max-steps", "1", "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
    ])
    with pytest.raises(ValueError, match="conflicts with --resume"):
        train_sft.train_sft(bad, tokenizer=tok, model_overrides=_tiny_v4_overrides())


# ---------------------------------------------------------------------------
# Builder hygiene filters
# ---------------------------------------------------------------------------

def test_degenerate_repetition_detection():
    assert p3.has_degenerate_repetition("wait\nwait\nwait\nwait\nwait") is True
    assert p3.has_degenerate_repetition("hello " * 10) is True  # word cycle
    assert p3.has_degenerate_repetition(
        "Step 1: add the numbers.\nStep 2: subtract.\nThe answer is 4."
    ) is False
    assert p3.has_degenerate_repetition("") is False


def test_assistant_token_cap_filters_long_traces():
    tok = _WordTokenizer()
    short = {"problem": "What is 1+1?", "generated_solution": "<think>\n1+1 is 2\n</think>", "expected_answer": "2"}
    long_trace = "<think>\n" + " ".join(f"word{i}" for i in range(500)) + "\n</think>"
    long = {"problem": "What is 1+1?", "generated_solution": long_trace, "expected_answer": "2"}
    ok = p3.format_openmath_row(short, tok, max_assistant_tokens=64)
    assert ok is not None
    rec, a_tok, _ = ok
    assert a_tok <= 64
    assert p3.format_openmath_row(long, tok, max_assistant_tokens=64) is None


def test_messages_row_filters():
    tok = _WordTokenizer()
    base = [
        {"role": "user", "content": "Hello there friend"},
        {"role": "assistant", "content": "Hi! How can I help?"},
    ]
    ok = p3.format_messages_row({"messages": base}, tok, source_tag="t")
    assert ok is not None

    # Ends on user turn -> rejected.
    bad_end = base + [{"role": "user", "content": "thanks"}]
    assert p3.format_messages_row({"messages": bad_end}, tok, source_tag="t") is None

    # Forbidden special-token injection -> rejected.
    bad_tok = [{"role": "user", "content": "hi<|im_end|>"}, {"role": "assistant", "content": "yo"}]
    assert p3.format_messages_row({"messages": bad_tok}, tok, source_tag="t") is None

    # Slop opener -> rejected when filter_slop=True.
    slop = [{"role": "user", "content": "Write an essay"},
            {"role": "assistant", "content": "In today's fast-paced world, we must delve"}]
    assert p3.format_messages_row({"messages": slop}, tok, source_tag="t", filter_slop=True) is None
    assert p3.format_messages_row({"messages": slop}, tok, source_tag="t", filter_slop=False) is not None

    # Tool turns -> rejected.
    tool = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "done"}]
    assert p3.format_messages_row({"messages": tool}, tok, source_tag="t") is None

    # Degenerate repetition in assistant turn -> rejected.
    rep = [{"role": "user", "content": "count"},
           {"role": "assistant", "content": "wait\nwait\nwait\nwait\nwait\nwait"}]
    assert p3.format_messages_row({"messages": rep}, tok, source_tag="t") is None


def test_metamath_and_orca_formatters():
    tok = _WordTokenizer()
    mm = {
        "query": "Natalia sold 48 clips in April and half as many in May. How many total?",
        "response": "Natalia sold 48/2 = 24 clips in May. 48+24=72. The answer is: 72",
    }
    out = p3.format_metamath_row(mm, tok)
    assert out is not None
    rec, a_tok, _ = out
    assert rec["has_think"] is True
    assert "<think>" in rec["messages"][1]["content"]
    assert "#### 72" in rec["messages"][1]["content"]

    orca = {
        "question": "Jungkook is 5th place. How many finished faster?",
        "answer": "If Jungkook is 5th, then 4 people finished faster. #### 4",
    }
    out2 = p3.format_orca_math_row(orca, tok)
    assert out2 is not None
    assert "#### 4" in out2[0]["messages"][1]["content"]


def test_opencode_formatter_requires_think_and_code():
    tok = _WordTokenizer()
    good = {
        "input": "Write a function to add two numbers.",
        "output": "<think>\nI need a simple add function\n</think>\n```python\ndef add(a, b):\n    return a + b\n```",
        "solution": "def add(a, b):\n    return a + b",
    }
    out = p3.format_opencode_row(good, tok)
    assert out is not None
    assert "```python" in out[0]["messages"][1]["content"]
    # No think block -> rejected.
    no_think = {"input": "Write add.", "output": "def add(a,b): return a+b", "solution": "def add(a,b): return a+b"}
    assert p3.format_opencode_row(no_think, tok) is None


def test_openmath_boxed_answer_and_truncation():
    tok = _WordTokenizer()
    # Boxed latex answer is kept in math500 format (not forced to numeric ####).
    row = {
        "problem": "Solve for x: x^2 = 4",
        "generated_solution": "<think>\nx^2 = 4 so x = 2 or -2\n</think>\n\\[\\boxed{x = 2}\\]",
        "expected_answer": "x = 2",
    }
    out = p3.format_openmath_row(row, tok, max_assistant_tokens=768)
    assert out is not None
    assert "\\boxed{x = 2}" in out[0]["messages"][1]["content"]

    # Long trace is rejected by default...
    long_think = " ".join(f"reasoning step number {i} about the problem" for i in range(300))
    long_row = {
        "problem": "Hard problem",
        "generated_solution": f"<think>\n{long_think}\n</think>\n\\boxed{{42}}",
        "expected_answer": "42",
    }
    assert p3.format_openmath_row(long_row, tok, max_assistant_tokens=64) is None
    # ...but kept (bounded) with truncate_long_traces=True.
    out2 = p3.format_openmath_row(long_row, tok, max_assistant_tokens=64, truncate_long_traces=True)
    assert out2 is not None
    rec, a_tok, _ = out2
    assert a_tok <= 64
    assert "\\boxed{42}" in rec["messages"][1]["content"]
    assert "<think>" in rec["messages"][1]["content"]


# ---------------------------------------------------------------------------
# Decontamination
# ---------------------------------------------------------------------------

def test_decontamination_blocks_eval_overlap():
    cf = ContaminationFilter(ngram_size=13, overlap_threshold=0.75)
    eval_q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
    cf.add_eval_text(eval_q)
    tok = _WordTokenizer()

    # Exact eval question as a training prompt -> blocked.
    row = {"query": eval_q, "response": "She sold 48 + 24 = 72. The answer is: 72"}
    assert p3.format_metamath_row(row, tok, contamination_filter=cf) is None

    # Unrelated question -> allowed.
    clean = {"query": "What is the capital of France?", "response": "The capital is Paris. The answer is: Paris"}
    # metamath formatter needs a numeric answer; use messages row instead for this check.
    msgs = {"messages": [{"role": "user", "content": "What is the capital of France?"},
                         {"role": "assistant", "content": "The capital of France is Paris."}]}
    assert p3.format_messages_row(msgs, tok, source_tag="t", contamination_filter=cf) is not None

    # Near-duplicate (13-gram overlap) of the eval question -> blocked.
    near = ("Natalia sold clips to 48 of her friends in April, and then she sold "
            "half as many clips in May. How many clips did Natalia sell in total?")
    row2 = {"query": near, "response": "48 + 24 = 72. The answer is: 72"}
    assert p3.format_metamath_row(row2, tok, contamination_filter=cf) is None


def test_build_contamination_filter_offline_cache(tmp_path: Path):
    """Local eval cache JSONs are indexed without any network."""
    cache = tmp_path / "evalcache"
    cache.mkdir()
    (cache / "gsm8k.json").write_text(json.dumps([
        {"prompt": "John has 3 apples and buys 2 more. How many apples does he have?",
         "question": "John has 3 apples and buys 2 more. How many apples does he have?"},
    ]))
    cf = p3.build_contamination_filter(eval_tasks=[], eval_cache_dir=str(cache), verbose=False)
    assert cf.num_eval_items >= 1
    assert cf.is_contaminated("John has 3 apples and buys 2 more. How many apples does he have?") is True
    assert cf.is_contaminated("Completely unrelated question about weather today?") is False


# ---------------------------------------------------------------------------
# ChatML formatting of builder output + assistant-only masking
# ---------------------------------------------------------------------------

def test_builder_output_chatml_masking():
    tok = _WordTokenizer()
    rec = {
        "messages": [
            {"role": "user", "content": "What is 6 times 7?"},
            {"role": "assistant", "content": "<think> 6 times 7 is 42 </think> #### 42"},
        ],
        "source": "metamath",
        "has_think": True,
    }
    ids, mask = train_sft.encode_sft_record(rec, tok, assistant_only=True)
    assert ids and len(ids) == len(mask)
    # User content tokens are masked; assistant content tokens are supervised.
    assert any(mask)
    assert not all(mask)
    # First token (im_start header) is never supervised.
    assert mask[0] is False


# ---------------------------------------------------------------------------
# Tiny v4 smoke step + 3a -> 3b handoff (CPU)
# ---------------------------------------------------------------------------

def _sft_args(data: Path, out_dir: Path, extra: list[str]) -> list[str]:
    base = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data),
        "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "fp32",
        "--no-compile", "--no-fused-ops", "--ce-backend", "chunked",
        "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
        "--max-steps", "2", "--log-every", "1", "--save-every", "0",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "4",
    ]
    return base + extra


def test_v4_synthetic_smoke_step(tmp_path: Path):
    """One tiny v4 (Quad-RBF + Engram v4) SFT run end-to-end on CPU."""
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "sft.jsonl", [
        {"messages": [
            {"role": "user", "content": "What is 2 plus 2?"},
            {"role": "assistant", "content": "2 plus 2 equals 4. #### 4"},
        ]},
        {"messages": [
            {"role": "user", "content": "Say hi briefly."},
            {"role": "assistant", "content": "Hi there!"},
        ]},
    ])
    out_dir = tmp_path / "smoke"
    args = train_sft.parse_args(_sft_args(data, out_dir, ["--preset", "stage3a"]))
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["steps"] == 2
    assert len(res["loss_history"]) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in res["loss_history"])
    ckpt = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt["config"]["use_quad_rbf_head"] is True
    assert ckpt["config"]["engram_version"] == 4
    assert ckpt.get("stage") == "stage3a"
    assert ckpt["loop_range"] == {"min": 2, "max": 4}


def test_stage3a_to_3b_handoff(tmp_path: Path):
    """3b loads 3a weights with a fresh optimizer/LR; weights carry over exactly."""
    tok = _WordTokenizer()
    data_a = _write_jsonl(tmp_path / "a.jsonl", [
        {"messages": [
            {"role": "user", "content": "What is 2 plus 2?"},
            {"role": "assistant", "content": "2 plus 2 equals 4. #### 4"},
        ]},
    ])
    data_b = _write_jsonl(tmp_path / "b.jsonl", [
        {"messages": [
            {"role": "user", "content": "What is 3 times 3?"},
            {"role": "assistant", "content": "<think> 3 times 3 is 9 </think> #### 9"},
        ]},
    ])

    # Stage 3a. (--pack: this test asserts the PADDED tokens_per_step accounting,
    # which is the pack=True behavior; the default --no-pack counts real tokens.)
    out_a = tmp_path / "stage3a"
    args_a = train_sft.parse_args(_sft_args(data_a, out_a, ["--preset", "stage3a", "--pack"]))
    res_a = train_sft.train_sft(args_a, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ckpt_a = torch.load(res_a["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt_a.get("stage") == "stage3a"

    # Stage 3b from the 3a checkpoint, fresh out-dir (no model_overrides: cfg comes
    # from the checkpoint, exactly like the real handoff).
    out_b = tmp_path / "stage3b"
    args_b = train_sft.parse_args(_sft_args(data_b, out_b, [
        "--preset", "stage3b", "--ckpt", res_a["final_checkpoint"], "--pack",
    ]))
    assert args_b.ckpt == res_a["final_checkpoint"]
    res_b = train_sft.train_sft(args_b, tokenizer=tok)
    assert res_b["steps"] == 2

    ckpt_b = torch.load(res_b["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt_b.get("stage") == "stage3b"
    # Fresh stage: step counter and tokens restart from 0-based schedule.
    assert ckpt_b["step"] == 2
    assert ckpt_b["tokens_seen"] == 2 * 1 * 1 * 32

    # Weights carried over: with lr=0 the 3b weights would equal 3a's; instead verify
    # the handoff loaded 3a weights by checking a fresh-optimizer run started from
    # 3a's parameters (loss at step 1 of 3b is finite and the config matches 3a).
    assert ckpt_b["config"]["variant"] == ckpt_a["config"]["variant"]
    assert ckpt_b["config"]["use_quad_rbf_head"] is True

    # Parameter-level check: run 3b with --lr 0 for 1 step; weights must be identical
    # to 3a's final weights (proves the handoff loaded them, not random init).
    out_b0 = tmp_path / "stage3b_lr0"
    args_b0 = train_sft.parse_args(_sft_args(data_b, out_b0, [
        "--ckpt", res_a["final_checkpoint"], "--lr", "0.0", "--max-steps", "1", "--pack",
    ]))
    res_b0 = train_sft.train_sft(args_b0, tokenizer=tok)
    ckpt_b0 = torch.load(res_b0["final_checkpoint"], map_location="cpu", weights_only=False)
    sd_a = ckpt_a["model_state_dict"]
    sd_b0 = ckpt_b0["model_state_dict"]
    assert set(sd_a.keys()) == set(sd_b0.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b0[k]), f"param {k} differs after lr=0 handoff step"


# ---------------------------------------------------------------------------
# Stage 3a replay slice inside Stage 3b
# ---------------------------------------------------------------------------

def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _chat_row(i: int, source: str = "tulu3") -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"chat question {i}"},
            {"role": "assistant", "content": f"chat answer {i}"},
        ],
        "source": source,
        "has_think": False,
    }


def _math_row(i: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"math question {i}"},
            {"role": "assistant", "content": f"<think> step {i} </think> #### {i}"},
        ],
        "source": "metamath",
        "has_think": True,
    }


def test_replay_frac_arg_validation():
    args = p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x"])
    assert args.stage3a_replay_frac == 0.15
    assert args.replay_from == ""
    args = p3.parse_args(
        ["--stage", "3b", "--out-dir", "/tmp/x", "--stage3a-replay-frac", "0.0"]
    )
    assert args.stage3a_replay_frac == 0.0
    args = p3.parse_args(
        ["--stage", "both", "--out-dir", "/tmp/x", "--stage3a-replay-frac", "0.5",
         "--replay-from", "/tmp/y"]
    )
    assert args.stage3a_replay_frac == 0.5
    assert args.replay_from == "/tmp/y"
    for bad in ("0.6", "-0.1", "1.0", "abc"):
        with pytest.raises(SystemExit):
            p3.parse_args(
                ["--stage", "3b", "--out-dir", "/tmp/x", "--stage3a-replay-frac", bad]
            )


def test_mix_stage3a_replay_counts_and_determinism(tmp_path: Path):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_rows(b, [_math_row(i) for i in range(10)])
    _write_rows(a, [_chat_row(i) for i in range(100)])
    original_b = b.read_text(encoding="utf-8")

    stats = p3.mix_stage3a_replay_into_stage3b(b, a, 0.15, seed=42, shuffle_buffer=4)
    assert stats is not None
    assert stats["stage3b_rows"] == 10
    # frac is the target share of the FINAL file: round(10 * 0.15 / 0.85) = 2
    assert stats["replay_rows_sampled"] == 2
    assert stats["replay_rows_kept"] == 2
    assert stats["replay_rows_rejected"] == 0
    assert stats["final_rows"] == 12
    assert abs(stats["exact_replay_fraction"] - 2.0 / 12.0) < 1e-6

    rows = [json.loads(ln) for ln in b.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    assert sum(1 for r in rows if r["source"] == "tulu3") == 2
    assert sum(1 for r in rows if r["source"] == "metamath") == 10
    # Replay rows are verbatim stage3a records (identical ChatML formatting).
    a_rows = {json.dumps(r, sort_keys=True) for r in
              (json.loads(ln) for ln in a.read_text(encoding="utf-8").splitlines())}
    for r in rows:
        if r["source"] == "tulu3":
            assert json.dumps(r, sort_keys=True) in a_rows
        # No split-brain: every row keeps a valid messages list ending on assistant.
        assert r["messages"][-1]["role"] == "assistant"

    # Determinism: restore the original stage3b and re-mix with the same seed.
    first_mix = b.read_text(encoding="utf-8")
    b.write_text(original_b, encoding="utf-8")
    stats2 = p3.mix_stage3a_replay_into_stage3b(b, a, 0.15, seed=42, shuffle_buffer=4)
    assert stats2 == stats
    assert b.read_text(encoding="utf-8") == first_mix
    # A different seed produces a different mix (overwhelmingly likely with 100 rows).
    b.write_text(original_b, encoding="utf-8")
    p3.mix_stage3a_replay_into_stage3b(b, a, 0.15, seed=123, shuffle_buffer=4)
    assert b.read_text(encoding="utf-8") != first_mix


def test_mix_replay_disabled_or_missing_inputs(tmp_path: Path):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_rows(b, [_math_row(i) for i in range(10)])
    _write_rows(a, [_chat_row(i) for i in range(100)])
    original_b = b.read_text(encoding="utf-8")
    # frac 0.0 disables and leaves the file untouched.
    assert p3.mix_stage3a_replay_into_stage3b(b, a, 0.0, seed=42) is None
    assert b.read_text(encoding="utf-8") == original_b
    # Missing stage3a.jsonl -> None, file untouched.
    assert p3.mix_stage3a_replay_into_stage3b(b, tmp_path / "nope.jsonl", 0.15) is None
    assert b.read_text(encoding="utf-8") == original_b
    # Missing/empty stage3b.jsonl -> None.
    assert p3.mix_stage3a_replay_into_stage3b(tmp_path / "nope.jsonl", a, 0.15) is None
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert p3.mix_stage3a_replay_into_stage3b(empty, a, 0.15) is None


def test_validate_replay_record_hygiene(tmp_path: Path):
    cf = ContaminationFilter(ngram_size=13, overlap_threshold=0.75)
    eval_q = "John has 3 apples and buys 2 more. How many apples does he have?"
    cf.add_eval_text(eval_q)

    good = _chat_row(0)
    assert p3.validate_replay_record(good) is True
    assert p3.validate_replay_record(good, cf) is True

    # Ends on a user turn -> malformed.
    bad_end = _chat_row(0)
    bad_end["messages"].append({"role": "user", "content": "thanks"})
    assert p3.validate_replay_record(bad_end) is False

    # Forbidden special-token injection.
    bad_tok = _chat_row(0)
    bad_tok["messages"][0]["content"] = "hi<|im_end|>"
    assert p3.validate_replay_record(bad_tok) is False

    # No user turn at all.
    no_user = {"messages": [{"role": "assistant", "content": "monologue"}]}
    assert p3.validate_replay_record(no_user) is False

    # Contaminated user turn: dropped only when a filter is provided.
    bad_contam = _chat_row(0)
    bad_contam["messages"][0]["content"] = eval_q
    assert p3.validate_replay_record(bad_contam) is True
    assert p3.validate_replay_record(bad_contam, cf) is False


def test_mix_replay_drops_invalid_sampled_rows(tmp_path: Path):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_rows(b, [_math_row(i) for i in range(10)])
    good = [_chat_row(i) for i in range(2)]
    bad = _chat_row(99)
    bad["messages"].append({"role": "user", "content": "trailing user turn"})
    _write_rows(a, good + [bad, dict(bad)])
    # frac 0.5 -> n_replay = round(10 * 0.5 / 0.5) = 10 >= 4 rows, so all 4 are sampled.
    stats = p3.mix_stage3a_replay_into_stage3b(b, a, 0.5, seed=42, shuffle_buffer=4)
    assert stats is not None
    assert stats["replay_rows_sampled"] == 4
    assert stats["replay_rows_kept"] == 2
    assert stats["replay_rows_rejected"] == 2
    assert stats["final_rows"] == 12
    rows = [json.loads(ln) for ln in b.read_text(encoding="utf-8").splitlines()]
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)


def test_reservoir_sample_deterministic(tmp_path: Path):
    a = tmp_path / "stage3a.jsonl"
    _write_rows(a, [_chat_row(i) for i in range(50)])
    import random

    s1 = p3.reservoir_sample_jsonl(a, 5, random.Random(7))
    s2 = p3.reservoir_sample_jsonl(a, 5, random.Random(7))
    assert s1 == s2
    assert len(s1) == 5
    # k larger than the file returns every row.
    assert len(p3.reservoir_sample_jsonl(a, 1000, random.Random(7))) == 50
    assert p3.reservoir_sample_jsonl(a, 0, random.Random(7)) == []


def test_write_merged_shuffled_jsonl_preserves_all_rows(tmp_path: Path):
    import random

    primary = [{"id": f"p{i}"} for i in range(20)]
    extra = [{"id": f"e{i}"} for i in range(5)]
    out = tmp_path / "merged.jsonl"
    written = p3.write_merged_shuffled_jsonl(
        iter(primary), len(primary), extra, out, rng=random.Random(3), shuffle_buffer=6
    )
    assert written == 25
    ids = [json.loads(ln)["id"] for ln in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == sorted([r["id"] for r in primary] + [r["id"] for r in extra])
    # Deterministic for the same seed.
    out2 = tmp_path / "merged2.jsonl"
    p3.write_merged_shuffled_jsonl(
        iter(primary), len(primary), extra, out2, rng=random.Random(3), shuffle_buffer=6
    )
    assert out.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")


def test_update_stage3b_manifest_with_replay(tmp_path: Path):
    manifest = tmp_path / "stage3b_manifest.json"
    manifest.write_text(
        json.dumps({"stage": "stage3b", "totals": {"kept": 10}}), encoding="utf-8"
    )
    stats = {"replay_rows_kept": 2, "exact_replay_fraction": 0.166667}
    p3.update_stage3b_manifest_with_replay(manifest, stats)
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["replay"] == stats
    assert m["totals"]["kept"] == 10  # pre-existing fields preserved
    # Missing manifest is a no-op (no crash).
    p3.update_stage3b_manifest_with_replay(tmp_path / "missing.json", stats)
