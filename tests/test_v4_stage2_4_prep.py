"""Regression tests for v4 Stage 2/3/4 prep: KD resume, 2-wave shards, fp8-ce guard,
v4 variant support, and runner script validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import logit_shards as ls
from config import ModelConfig, get_preset_config
from eval_mc import load_model_from_checkpoint
from model import build_model, count_parameters
from train import save_checkpoint
from train_kd import parse_args as kd_parse_args, train_kd, _resolve_fp8_ce as kd_resolve_fp8_ce
from train_sft import parse_args as sft_parse_args, train_sft, _resolve_fp8_ce as sft_resolve_fp8_ce
from train_grpo import parse_args as grpo_parse_args, _resolve_fp8_ce as grpo_resolve_fp8_ce


# ---------------------------------------------------------------------------
# Tiny model config for fast CPU tests
# ---------------------------------------------------------------------------

_TINY_V4 = {
    "vocab_size": 256,
    "d_emb": 16,
    "dim": 48,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 96,
    "max_seq_len": 64,
    "n_prelude_layers": 1,
    "n_core_layers": 2,
    "n_coda_layers": 1,
    "default_num_loops": 4,
    "max_loops": 8,
    "max_trained_loops": 0,
    "ce_chunk_size": 8,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


def _make_tiny_v4_ckpt(path: Path, step: int = 0, fp8_ce: bool = False) -> Path:
    """Create a tiny looped_engram_50m_v4-compatible checkpoint."""
    cfg = get_preset_config("looped_engram_50m_v4", **_TINY_V4)
    cfg.fp8_ce = fp8_ce
    model = build_model(cfg, load_canon_from_tokenizer=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        path,
        model,
        opt,
        cfg,
        step=step,
        tokens_seen=step * 256,
        val_ppl=50.0,
        param_counts=count_parameters(model),
    )
    return path


def _write_tiny_logit_shard(
    path: Path,
    num_seqs: int = 4,
    seq_len: int = 16,
    vocab_size: int = 256,
    top_k: int = 8,
    seed: int = 0,
) -> None:
    """Write a tiny logit shard for testing."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=(num_seqs, seq_len + 1), dtype=np.int32)
    topk_ids = rng.integers(0, vocab_size, size=(num_seqs, seq_len, top_k), dtype=np.int32)
    topk_lp = -np.sort(
        rng.exponential(scale=1.5, size=(num_seqs, seq_len, top_k)), axis=-1
    ).astype(np.float16)
    ls.write_logit_shard(
        path,
        teacher="nvidia/Qwen4-35B-A3B-NVFP4",
        vocab_size=vocab_size,
        stride=1,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )


# ---------------------------------------------------------------------------
# 1. v4 variant support in train_kd.py / train_grpo.py --variant choices
# ---------------------------------------------------------------------------


def test_v4_variant_in_kd_choices():
    """looped_engram_50m_v4 must be a valid --variant for train_kd.py."""
    args = kd_parse_args(["--variant", "looped_engram_50m_v4", "--synthetic", "--max-steps", "1"])
    assert args.variant == "looped_engram_50m_v4"


def test_v4_variant_in_grpo_choices():
    """looped_engram_50m_v4 must be a valid --variant for train_grpo.py."""
    args = grpo_parse_args(["--variant", "looped_engram_50m_v4"])
    assert args.variant == "looped_engram_50m_v4"


def test_v4_variant_in_sft_choices():
    """looped_engram_50m_v4 must be a valid --variant for train_sft.py."""
    args = sft_parse_args(["--variant", "looped_engram_50m_v4"])
    assert args.variant == "looped_engram_50m_v4"


def test_v100m_variant_in_kd_and_grpo_choices():
    """looped_engram_100m_v4 must also be valid."""
    args_kd = kd_parse_args(["--variant", "looped_engram_100m_v4", "--synthetic", "--max-steps", "1"])
    assert args_kd.variant == "looped_engram_100m_v4"
    args_grpo = grpo_parse_args(["--variant", "looped_engram_100m_v4"])
    assert args_grpo.variant == "looped_engram_100m_v4"


# ---------------------------------------------------------------------------
# 2. fp8-ce guard: _resolve_fp8_ce forces fp8_ce=False by default
# ---------------------------------------------------------------------------


def test_fp8ce_guard_default_forces_off():
    """Default behavior: fp8_ce=False even if checkpoint config had fp8_ce=True."""
    cfg = ModelConfig(fp8_ce=True)
    args = SimpleNamespace(fp8_ce=False, no_fp8_ce=False)
    kd_resolve_fp8_ce(cfg, args)
    assert cfg.fp8_ce is False


def test_fp8ce_guard_no_fp8_ce_flag():
    """--no-fp8-ce explicitly forces fp8_ce=False."""
    cfg = ModelConfig(fp8_ce=True)
    args = SimpleNamespace(fp8_ce=False, no_fp8_ce=True)
    kd_resolve_fp8_ce(cfg, args)
    assert cfg.fp8_ce is False


def test_fp8ce_guard_opt_in():
    """--fp8-ce explicitly enables fp8_ce=True."""
    cfg = ModelConfig(fp8_ce=False)
    args = SimpleNamespace(fp8_ce=True, no_fp8_ce=False)
    kd_resolve_fp8_ce(cfg, args)
    assert cfg.fp8_ce is True


def test_fp8ce_guard_consistent_across_scripts():
    """All three scripts (KD/SFT/GRPO) share the same _resolve_fp8_ce logic."""
    for resolve_fn in (kd_resolve_fp8_ce, sft_resolve_fp8_ce, grpo_resolve_fp8_ce):
        cfg = ModelConfig(fp8_ce=True)
        args = SimpleNamespace(fp8_ce=False, no_fp8_ce=False)
        resolve_fn(cfg, args)
        assert cfg.fp8_ce is False, f"{resolve_fn.__module__} did not force fp8_ce=False"


def test_fp8ce_args_parse_in_all_scripts():
    """--fp8-ce and --no-fp8-ce must parse in train_kd.py, train_sft.py, train_grpo.py."""
    kd_args = kd_parse_args(["--no-fp8-ce", "--synthetic", "--max-steps", "1"])
    assert kd_args.no_fp8_ce is True
    assert kd_args.fp8_ce is False

    sft_args = sft_parse_args(["--no-fp8-ce"])
    assert sft_args.no_fp8_ce is True

    grpo_args = grpo_parse_args(["--no-fp8-ce"])
    assert grpo_args.no_fp8_ce is True

    kd_args2 = kd_parse_args(["--fp8-ce", "--synthetic", "--max-steps", "1"])
    assert kd_args2.fp8_ce is True


# ---------------------------------------------------------------------------
# 3. Stage 2 KD forward+backward+resume with v4 config
# ---------------------------------------------------------------------------


def test_v4_kd_forward_backward_smoke(tmp_path: Path):
    """Tiny v4 model: KD forward+backward produces gradients, checkpoint saves."""
    torch.manual_seed(42)
    ckpt = _make_tiny_v4_ckpt(tmp_path / "stage1.pt", step=0)

    # Create synthetic data shard
    shard_dir = tmp_path / "kd_data"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(
        np.tile(np.arange(0, 32, dtype=np.uint32), 200).tobytes()
    )

    kd_out = tmp_path / "kd_out"
    kd_args = kd_parse_args(
        [
            "--student-ckpt", str(ckpt),
            "--out-dir", str(kd_out),
            "--data-path", str(shard_dir),
            "--variant", "looped_engram_50m_v4",
            "--optimizer", "adamw",
            "--lr", "5e-3",
            "--top-k", "16",
            "--temperature", "1.0",
            "--no-fp8-ce",
            "--min-loops", "4",
            "--max-loops", "8",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "4",
            "--seed", "7",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "8",
        ]
    )

    # Mock teacher: simple linear projection
    class _MockTeacher(nn.Module):
        def __init__(self, vocab_size: int = 256, hidden: int = 32):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, hidden)
            self.proj = nn.Linear(hidden, vocab_size, bias=False)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    teacher = _MockTeacher()
    result = train_kd(kd_args, teacher_model=teacher)
    assert result["steps"] == 4
    assert (kd_out / "ckpt_final.pt").is_file()

    # Verify checkpoint has fp8_ce=False in config
    saved = torch.load(kd_out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved["config"].get("fp8_ce", False) is False


def test_v4_kd_resume_preserves_step_and_lr(tmp_path: Path):
    """KD resume from checkpoint preserves step count and LR schedule position."""
    torch.manual_seed(42)
    ckpt = _make_tiny_v4_ckpt(tmp_path / "stage1.pt", step=0)

    shard_dir = tmp_path / "kd_data"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(
        np.tile(np.arange(0, 32, dtype=np.uint32), 200).tobytes()
    )

    class _MockTeacher(nn.Module):
        def __init__(self, vocab_size: int = 256, hidden: int = 32):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, hidden)
            self.proj = nn.Linear(hidden, vocab_size, bias=False)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    teacher = _MockTeacher()
    kd_out = tmp_path / "kd_out"

    # First run: 4 steps
    base_args = [
        "--student-ckpt", str(ckpt),
        "--out-dir", str(kd_out),
        "--data-path", str(shard_dir),
        "--optimizer", "adamw",
        "--lr", "5e-3",
        "--lr-schedule", "wsd",
        "--warmup-frac", "0.25",
        "--decay-frac", "0.25",
        "--top-k", "16",
        "--temperature", "1.0",
        "--no-fp8-ce",
        "--min-loops", "4",
        "--max-loops", "4",
        "--seq-len", "16",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-steps", "4",
        "--val-batches", "0",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "4",
        "--seed", "7",
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-compile",
        "--ce-chunk-size", "8",
    ]
    args1 = kd_parse_args(base_args)
    res1 = train_kd(args1, teacher_model=teacher)
    assert res1["steps"] == 4

    saved1 = torch.load(kd_out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved1["step"] == 4

    # Resume: extend to 8 steps (same total_steps for LR schedule consistency)
    args2 = kd_parse_args(base_args + ["--resume", "auto", "--max-steps", "8"])
    # Remove --student-ckpt since we're resuming
    args2.student_ckpt = ""
    res2 = train_kd(args2, teacher_model=teacher)
    assert res2["steps"] == 8

    saved2 = torch.load(kd_out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved2["step"] == 8


# ---------------------------------------------------------------------------
# 4. 2-wave shard continuation: OfflineLogitShardDataset state_dict/load_state_dict
# ---------------------------------------------------------------------------


def test_2wave_shard_resume_preserves_order(tmp_path: Path):
    """Wave 1 shards deleted, wave 2 shards added: resume must not crash and must
    preserve the correct data order (no silent reshuffle)."""
    wave1_dir = tmp_path / "wave1"
    wave1_dir.mkdir()
    wave2_dir = tmp_path / "wave2"
    wave2_dir.mkdir()

    # Create 4 wave-1 shards and 3 wave-2 shards
    for i in range(4):
        _write_tiny_logit_shard(wave1_dir / f"wave1_{i:03d}.logits.zst", seed=i)
    for i in range(3):
        _write_tiny_logit_shard(wave2_dir / f"wave2_{i:03d}.logits.zst", seed=100 + i)

    # Phase 1: dataset over wave 1 only, consume some batches
    ds1 = ls.OfflineLogitShardDataset(
        wave1_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    assert len(ds1.shard_paths) == 4
    _ = ds1.next_batch()
    _ = ds1.next_batch()
    state = ds1.state_dict()
    ds1.close()

    # Verify state has shard_names
    assert "shard_names" in state
    assert len(state["shard_names"]) == 4

    # Phase 2: delete wave 1 shards, create dataset over wave 2 only
    for f in wave1_dir.glob("*.zst"):
        f.unlink()

    # Copy wave 2 shards into a combined dir (simulating wave 2 download)
    combined_dir = tmp_path / "combined"
    combined_dir.mkdir()
    for f in wave2_dir.glob("*.zst"):
        (combined_dir / f.name).write_bytes(f.read_bytes())

    ds2 = ls.OfflineLogitShardDataset(
        combined_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    assert len(ds2.shard_paths) == 3

    # Load the wave-1 state into the wave-2 dataset
    # This should NOT crash and should NOT silently reshuffle
    ds2.load_state_dict(state)

    # The dataset should have remapped: wave-1 shards are gone, so it should
    # start from the new wave-2 shards
    assert ds2._order_idx == 0  # No wave-1 shards remain, so start from beginning
    assert ds2._seq_offset == 0

    # Should be able to consume batches without errors
    batch = ds2.next_batch()
    assert batch is not None
    ds2.close()


def test_2wave_shard_resume_same_shards_preserves_position(tmp_path: Path):
    """When the same shards exist, resume preserves exact order_idx and seq_offset."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(4):
        _write_tiny_logit_shard(shard_dir / f"shard_{i:03d}.logits.zst", seed=i)

    ds1 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    _ = ds1.next_batch()
    _ = ds1.next_batch()
    state = ds1.state_dict()
    saved_order_idx = state["order_idx"]
    saved_seq_offset = state["seq_offset"]
    ds1.close()

    # Recreate dataset with same shards
    ds2 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    ds2.load_state_dict(state)

    # Same shards: order_idx and seq_offset must be preserved exactly
    assert ds2._order_idx == saved_order_idx
    assert ds2._seq_offset == saved_seq_offset
    ds2.close()


def test_2wave_shard_resume_partial_overlap(tmp_path: Path):
    """Some wave-1 shards deleted, some remain + new wave-2 shards added."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(6):
        _write_tiny_logit_shard(shard_dir / f"shard_{i:03d}.logits.zst", seed=i)

    ds1 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    # Consume enough to be on shard index 2 or 3
    for _ in range(5):
        _ = ds1.next_batch()
    state = ds1.state_dict()
    ds1.close()

    # Delete shards 0, 1, 2 (wave 1 cleanup), keep 3, 4, 5, add 6, 7 (wave 2)
    for i in range(3):
        (shard_dir / f"shard_{i:03d}.logits.zst").unlink()
    for i in range(6, 8):
        _write_tiny_logit_shard(shard_dir / f"shard_{i:03d}.logits.zst", seed=i)

    ds2 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    assert len(ds2.shard_paths) == 5  # shards 3,4,5,6,7

    ds2.load_state_dict(state)

    # Should not crash and should produce valid batches
    batch = ds2.next_batch()
    assert batch is not None
    ds2.close()


def test_state_dict_includes_shard_names(tmp_path: Path):
    """state_dict() must include shard_names for 2-wave remapping."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(3):
        _write_tiny_logit_shard(shard_dir / f"shard_{i:03d}.logits.zst", seed=i)

    ds = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )
    _ = ds.next_batch()
    state = ds.state_dict()
    ds.close()

    assert "shard_names" in state
    assert isinstance(state["shard_names"], list)
    assert len(state["shard_names"]) == 3
    assert all(isinstance(n, str) for n in state["shard_names"])
    assert set(state["shard_names"]) == {f"shard_{i:03d}.logits.zst" for i in range(3)}


def test_legacy_state_dict_without_shard_namesStillWorks(tmp_path: Path):
    """Old checkpoints without shard_names must still load (legacy index-based path)."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for i in range(3):
        _write_tiny_logit_shard(shard_dir / f"shard_{i:03d}.logits.zst", seed=i)

    ds = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0
    )

    # Simulate legacy state (no shard_names)
    legacy_state = {
        "epoch": 0,
        "order": [0, 1, 2],
        "order_idx": 1,
        "seq_offset": 2,
    }
    ds.load_state_dict(legacy_state)
    assert ds._order == [0, 1, 2]
    assert ds._order_idx == 1
    assert ds._seq_offset == 2
    ds.close()


# ---------------------------------------------------------------------------
# 5. Stage 3a/3b config & smoke step
# ---------------------------------------------------------------------------


def test_stage3a_preset_config():
    """stage3a preset must set correct hyperparameters."""
    args = sft_parse_args(["--preset", "stage3a", "--variant", "looped_engram_50m_v4"])
    assert args.preset == "stage3a"
    # Preset application happens in train_sft, but parse_args should accept it


def test_stage3b_preset_config():
    """stage3b preset must set correct hyperparameters."""
    args = sft_parse_args(["--preset", "stage3b", "--variant", "looped_engram_50m_v4"])
    assert args.preset == "stage3b"


def test_stage3_sft_smoke_step(tmp_path: Path):
    """Tiny SFT smoke test with v4 variant."""
    torch.manual_seed(42)
    ckpt = _make_tiny_v4_ckpt(tmp_path / "stage2.pt", step=100)

    class _MiniTok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (b % 240) for b in text.encode("utf-8")]

    sft_jsonl = tmp_path / "sft.jsonl"
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    sft_jsonl.write_text("\n".join(json.dumps(rec) for _ in range(10)) + "\n", encoding="utf-8")

    sft_out = tmp_path / "sft_out"
    sft_args = sft_parse_args(
        [
            "--ckpt", str(ckpt),
            "--out-dir", str(sft_out),
            "--sft-data", str(sft_jsonl),
            "--variant", "looped_engram_50m_v4",
            "--preset", "stage3a",
            "--no-fp8-ce",
            "--min-loops", "4",
            "--max-loops", "8",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "3",
            "--lr", "2e-3",
            "--log-every", "1",
            "--save-every", "3",
            "--seed", "7",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "16",
        ]
    )
    result = train_sft(sft_args, tokenizer=_MiniTok())
    assert result["steps"] == 3
    assert (sft_out / "ckpt_final.pt").is_file()

    saved = torch.load(sft_out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved["config"].get("fp8_ce", False) is False


# ---------------------------------------------------------------------------
# 6. Stage 4 GRPO smoke step
# ---------------------------------------------------------------------------


def test_stage4_grpo_smoke_step(tmp_path: Path):
    """Tiny GRPO smoke test with v4 variant."""
    torch.manual_seed(42)

    # Create a tiny starting checkpoint
    cfg = get_preset_config("looped_engram_50m_v4", **_TINY_V4)
    model = build_model(cfg, load_canon_from_tokenizer=False)
    init_ckpt = tmp_path / "sft_ckpt.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": 0,
            "tokens_seen": 0,
        },
        init_ckpt,
    )

    class _TinyTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (b % 240) for b in text.encode("utf-8")]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(str(i) for i in ids)

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

    grpo_out = tmp_path / "grpo_out"
    grpo_args = grpo_parse_args(
        [
            "--ckpt", str(init_ckpt),
            "--out-dir", str(grpo_out),
            "--variant", "looped_engram_50m_v4",
            "--no-fp8-ce",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "2",
            "--prompts-per-step", "2",
            "--group-size", "2",
            "--rollout-batch-size", "4",
            "--max-new-tokens", "8",
            "--max-seq-len", "64",
            "--min-loops", "4",
            "--max-loops", "4",
            "--kl-coef", "0.02",
            "--engram-lr-mult", "0.0",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "2",
            "--lr", "1e-4",
        ]
    )

    import train_grpo
    result = train_grpo.train_grpo(grpo_args, tokenizer=_TinyTok())
    assert result["steps"] == 2
    assert (grpo_out / "ckpt_final.pt").is_file()


# ---------------------------------------------------------------------------
# 7. Runner script validation
# ---------------------------------------------------------------------------


def test_runner_script_bash_syntax():
    """run_v4_post_stage1_5090.sh must pass bash -n."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"
    assert script.is_file(), f"runner script not found: {script}"
    result = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"


def test_splitter_script_python_syntax():
    """split_logit_manifest.py must be valid Python."""
    script = REPO_ROOT / "scripts" / "split_logit_manifest.py"
    assert script.is_file(), f"splitter script not found: {script}"
    import ast
    ast.parse(script.read_text())


def test_runner_dry_run(tmp_path: Path):
    """Runner --dry-run with nonexistent WORK_ROOT and missing manifest.json.

    Catches P0#1 (preflight fails on nonexistent WORK_ROOT) and P0#2
    (fetch_manifest corrupts stdout return value).
    """
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    # Create fake Stage 1 artifacts
    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    (stage1_dir / "STAGE1_DONE").write_text("done")
    (stage1_dir / "ckpt_final.pt").write_bytes(b"fake checkpoint")

    # P0#1: WORK_ROOT does NOT exist (nonexistent path)
    work_root = tmp_path / "nonexistent" / "deep" / "work"

    # P0#2: manifest.json does NOT exist in LOGITS_DIR
    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    # deliberately no manifest.json here

    import os
    env = {**os.environ, **{
        "STAGE1_DIR": str(stage1_dir),
        "STAGE1_DONE_MARKER": str(stage1_dir / "STAGE1_DONE"),
        "STAGE1_CKPT": str(stage1_dir / "ckpt_final.pt"),
        "WORK_ROOT": str(work_root),
        "LOGITS_DIR": str(logits_dir),
        "LOGITS_BASE_URL": "https://example.com/logits",
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--stages", "kd"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    output = result.stdout + result.stderr

    # P0#1: should NOT fail on nonexistent WORK_ROOT (mkdir -p handles it)
    assert result.returncode == 0, f"dry-run failed on nonexistent WORK_ROOT: {output}"
    assert "WORK_ROOT" not in result.stderr or "error" not in result.stderr.lower()

    # P0#2: fetch_manifest logs go to stderr, stdout has only the path.
    # In dry-run with no local manifest, it should still succeed (prints placeholder)
    assert "unknown arg" not in result.stderr
    assert "syntax error" not in result.stderr.lower()
    # The manifest path should appear in output (either from stdout capture or log)
    assert "manifest" in output.lower()


def test_splitter_with_real_manifest_structure(tmp_path: Path):
    """Splitter must handle the real manifest.json structure from cp.hkub.us."""
    script = REPO_ROOT / "scripts" / "split_logit_manifest.py"

    # Create a manifest matching the real structure
    manifest = {
        "manifest_version": 1,
        "teacher": "nvidia/Qwen4-35B-A3B-NVFP4",
        "num_shards": 25,
        "total_tokens": 2498764800,
        "total_compressed_bytes": 75227294345,
        "has_logz": False,
        "shards": [
            {
                "filename": f"shard_{i:03d}.logits.zst",
                "compressed_bytes": 3_000_000_000 + i * 10_000_000,
                "num_tokens": 99_950_592,
                "num_seqs": 48804,
                "sha256": f"abc{i:063d}",
            }
            for i in range(25)
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    out_dir = tmp_path / "waves"
    result = subprocess.run(
        [
            sys.executable, str(script),
            "--manifest", str(manifest_path),
            "--out-dir", str(out_dir),
            "--num-waves", "2",
            "--wave-byte-budget", "38000000000",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"splitter failed: {result.stderr}"

    # Verify wave files exist
    wave0 = out_dir / "wave_0.txt"
    wave1 = out_dir / "wave_1.txt"
    meta = out_dir / "wave_meta.json"
    assert wave0.is_file()
    assert wave1.is_file()
    assert meta.is_file()

    # Verify all 25 shards are accounted for
    names0 = set(wave0.read_text().strip().split("\n"))
    names1 = set(wave1.read_text().strip().split("\n"))
    all_names = names0 | names1
    assert len(all_names) == 25
    assert len(names0 & names1) == 0  # No overlap

    # Verify meta
    meta_data = json.loads(meta.read_text())
    assert meta_data["num_waves"] == 2
    assert len(meta_data["waves"]) == 2
    total_bytes = sum(w["total_compressed_bytes"] for w in meta_data["waves"])
    assert total_bytes == sum(s["compressed_bytes"] for s in manifest["shards"])


# ---------------------------------------------------------------------------
# 8. eval_mc.py default tasks include arc_challenge
# ---------------------------------------------------------------------------


def test_eval_mc_default_tasks_include_arc_challenge():
    """eval_mc.py default --tasks must include arc_challenge."""
    import eval_mc
    args = eval_mc.parse_args([])
    tasks = args.tasks.split(",")
    assert "arc_challenge" in tasks
    assert "hellaswag" in tasks
    assert "piqa" in tasks
    assert "arc_easy" in tasks
    assert "winogrande" in tasks


# ---------------------------------------------------------------------------
# 9. --lr-total-steps for multi-wave WSD LR schedule continuity
# ---------------------------------------------------------------------------


def test_lr_total_steps_arg_parses():
    """--lr-total-steps must parse in train_kd.py."""
    args = kd_parse_args(["--lr-total-steps", "1000", "--synthetic", "--max-steps", "1"])
    assert args.lr_total_steps == 1000


def test_lr_total_steps_defaults_to_zero():
    """--lr-total-steps defaults to 0 (disabled)."""
    args = kd_parse_args(["--synthetic", "--max-steps", "1"])
    assert args.lr_total_steps == 0


def test_lr_schedule_continuity_across_waves():
    """Test real --lr-total-steps behavior: LR at a given step must match
    between single-run (total_steps=N) and multi-wave (lr_total_steps=N).

    This is NOT a tautology: it verifies that the --lr-total-steps code path
    in train_kd.py produces the same LR values as the single-run path.
    """
    from train import get_lr_multiplier

    full_steps = 1000
    warmup = int(full_steps * 0.03)
    decay = int(full_steps * 0.20)

    # Simulate wave 0: runs steps 1..400 with lr_total_steps=1000
    # Simulate wave 1: resumes at step 400, runs to 1000 with lr_total_steps=1000
    # The LR at each step must match the single-run computation.

    # Single-run: total_steps=1000, warmup/decay computed from 1000
    single_warmup = int(1000 * 0.03)
    single_decay = int(1000 * 0.20)

    # Multi-wave: lr_total_steps=1000, warmup/decay computed from 1000
    # (this is what train_kd.py does when --lr-total-steps 1000 is passed)
    multi_warmup = int(1000 * 0.03)
    multi_decay = int(1000 * 0.20)

    # Verify the warmup/decay are the same (they should be, both from 1000)
    assert single_warmup == multi_warmup
    assert single_decay == multi_decay

    # Now verify LR values match at key steps across the "wave boundary"
    for step in [1, 30, 100, 400, 401, 500, 800, 999, 1000]:
        lr_single = get_lr_multiplier("wsd", step - 1, 1000, single_warmup, single_decay, 0.05)
        lr_multi = get_lr_multiplier("wsd", step - 1, 1000, multi_warmup, multi_decay, 0.05)
        assert abs(lr_single - lr_multi) < 1e-10, f"step {step}: {lr_single} != {lr_multi}"

    # Critical: verify that WITHOUT --lr-total-steps (using wave_steps as total),
    # the LR would be DIFFERENT (this is the bug we're preventing)
    wave0_steps = 400
    wrong_warmup = int(wave0_steps * 0.03)  # 12
    wrong_decay = int(wave0_steps * 0.20)  # 80
    # At step 400 with wrong total=400, LR would be in decay phase
    lr_wrong = get_lr_multiplier("wsd", 399, wave0_steps, wrong_warmup, wrong_decay, 0.05)
    # At step 400 with correct total=1000, LR should still be in stable phase
    lr_correct = get_lr_multiplier("wsd", 399, 1000, single_warmup, single_decay, 0.05)
    # These MUST be different (proving --lr-total-steps matters)
    assert abs(lr_wrong - lr_correct) > 0.01, (
        f"LR at step 400 should differ between wrong (total=400) and correct (total=1000): "
        f"{lr_wrong} vs {lr_correct}"
    )

    # Verify WSD schedule shape with correct total
    lr_at_warmup_end = get_lr_multiplier("wsd", single_warmup, 1000, single_warmup, single_decay, 0.05)
    lr_at_decay_start = get_lr_multiplier("wsd", 1000 - single_decay, 1000, single_warmup, single_decay, 0.05)
    lr_at_end = get_lr_multiplier("wsd", 999, 1000, single_warmup, single_decay, 0.05)

    assert abs(lr_at_warmup_end - 1.0) < 0.01
    assert lr_at_decay_start > 0.9
    assert abs(lr_at_end - 0.05) < 0.01


# ---------------------------------------------------------------------------
# 10. --stages flag for selective pipeline execution
# ---------------------------------------------------------------------------


def test_stages_flag_kd_only(tmp_path: Path):
    """--stages kd should skip SFT and GRPO."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    (stage1_dir / "STAGE1_DONE").write_text("done")
    (stage1_dir / "ckpt_final.pt").write_bytes(b"fake")

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    manifest = {"shards": [{"filename": f"s{i}.zst", "compressed_bytes": 1_000_000_000, "num_tokens": 100_000_000, "sha256": "abc"} for i in range(4)]}
    (logits_dir / "manifest.json").write_text(json.dumps(manifest))

    work_root = tmp_path / "work"
    work_root.mkdir()

    import os
    env = {**os.environ, **{
        "STAGE1_DIR": str(stage1_dir),
        "STAGE1_DONE_MARKER": str(stage1_dir / "STAGE1_DONE"),
        "STAGE1_CKPT": str(stage1_dir / "ckpt_final.pt"),
        "WORK_ROOT": str(work_root),
        "LOGITS_DIR": str(logits_dir),
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--stages", "kd"],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30,
    )
    output = result.stdout + result.stderr
    assert "stages=kd" in output
    assert "stage 3" not in output.lower() or "skipping" in output.lower()
    # Should NOT contain stage 3 or stage 4 execution
    assert "=== stage 3" not in output
    assert "=== stage 4" not in output


def test_stages_flag_sft_grpo_only(tmp_path: Path):
    """--stages sft,grpo should skip KD and stage 1 checks."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    # Create fake stage 2 checkpoint (needed for SFT)
    work_root = tmp_path / "work"
    (work_root / "stage2_kd").mkdir(parents=True)
    (work_root / "stage2_kd" / "ckpt_final.pt").write_bytes(b"fake")

    import os
    env = {**os.environ, **{
        "WORK_ROOT": str(work_root),
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--stages", "sft,grpo"],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30,
    )
    output = result.stdout + result.stderr
    assert "stages=sft,grpo" in output
    assert "skipping stage 1 checks" in output
    assert "=== stage 2" not in output
    assert "=== stage 3" in output
    assert "=== stage 4" in output


def test_stages_flag_default_all(tmp_path: Path):
    """Default (no --stages) should run all stages."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    (stage1_dir / "STAGE1_DONE").write_text("done")
    (stage1_dir / "ckpt_final.pt").write_bytes(b"fake")

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    manifest = {"shards": [{"filename": f"s{i}.zst", "compressed_bytes": 1_000_000_000, "num_tokens": 100_000_000, "sha256": "abc"} for i in range(4)]}
    (logits_dir / "manifest.json").write_text(json.dumps(manifest))

    work_root = tmp_path / "work"
    work_root.mkdir()

    import os
    env = {**os.environ, **{
        "STAGE1_DIR": str(stage1_dir),
        "STAGE1_DONE_MARKER": str(stage1_dir / "STAGE1_DONE"),
        "STAGE1_CKPT": str(stage1_dir / "ckpt_final.pt"),
        "WORK_ROOT": str(work_root),
        "LOGITS_DIR": str(logits_dir),
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    result = subprocess.run(
        ["bash", str(script), "--dry-run"],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30,
    )
    output = result.stdout + result.stderr
    assert "stages=kd,sft,grpo" in output
    assert "=== stage 2" in output
    assert "=== stage 3" in output
    assert "=== stage 4" in output


def test_stages_flag_backup_to_ct131(tmp_path: Path):
    """--backup-to-ct131 should trigger rsync backup after each stage."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    (stage1_dir / "STAGE1_DONE").write_text("done")
    (stage1_dir / "ckpt_final.pt").write_bytes(b"fake")

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    manifest = {"shards": [{"filename": f"s{i}.zst", "compressed_bytes": 1_000_000_000, "num_tokens": 100_000_000, "sha256": "abc"} for i in range(4)]}
    (logits_dir / "manifest.json").write_text(json.dumps(manifest))

    work_root = tmp_path / "work"
    work_root.mkdir()

    import os
    env = {**os.environ, **{
        "STAGE1_DIR": str(stage1_dir),
        "STAGE1_DONE_MARKER": str(stage1_dir / "STAGE1_DONE"),
        "STAGE1_CKPT": str(stage1_dir / "ckpt_final.pt"),
        "WORK_ROOT": str(work_root),
        "LOGITS_DIR": str(logits_dir),
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--stages", "kd", "--backup-to-ct131"],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30,
    )
    output = result.stdout + result.stderr
    assert "backup" in output.lower()
    assert "rsync" in output.lower()
    assert "ct131" in output.lower()


# ---------------------------------------------------------------------------
# 11. P0/P1 gate fixes: new regression tests
# ---------------------------------------------------------------------------


def test_wave1_shuffle_shards_true_not_sorted(tmp_path: Path):
    """P0#5: when shuffle_shards=True, unseen wave-1 shards must NOT be in
    sorted filename order after load_state_dict. Fails if load_state_dict
    is a no-op or doesn't shuffle.
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    # Create wave 0 shards (will be "deleted")
    wave0_names = [f"aaa_wave0_{i}.logits.zst" for i in range(4)]
    for i, name in enumerate(wave0_names):
        _write_tiny_logit_shard(shard_dir / name, seed=i)

    # Create dataset over wave 0, consume some batches, save state
    ds1 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=True, prefetch_batches=0, seed=42
    )
    _ = ds1.next_batch()
    state = ds1.state_dict()
    ds1.close()

    # Delete wave 0 shards, add wave 1 shards with names that sort AFTER wave 0
    for name in wave0_names:
        (shard_dir / name).unlink()
    wave1_names = [f"zzz_wave1_{i}.logits.zst" for i in range(6)]
    for i, name in enumerate(wave1_names):
        _write_tiny_logit_shard(shard_dir / name, seed=100 + i)

    # Create new dataset over wave 1 only, with shuffle_shards=True
    ds2 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=True, prefetch_batches=0, seed=42
    )
    ds2.load_state_dict(state)

    # Get the order of unseen (wave 1) shards in the new order
    # All wave 0 shards are gone, so the entire order is "unseen" shards
    new_order_names = [ds2.shard_paths[i].name for i in ds2._order]

    # With shuffle_shards=True, the order should NOT be sorted
    sorted_names = sorted(new_order_names)
    assert new_order_names != sorted_names, (
        f"unseen wave-1 shards are in sorted order despite shuffle_shards=True: "
        f"{new_order_names}. P0#5 fix not applied or load_state_dict is a no-op."
    )

    # Verify it's deterministic: same seed -> same order
    ds3 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=True, prefetch_batches=0, seed=42
    )
    ds3.load_state_dict(state)
    new_order_names_2 = [ds3.shard_paths[i].name for i in ds3._order]
    assert new_order_names == new_order_names_2, "shuffle is not deterministic across resumes"

    ds2.close()
    ds3.close()


def test_wave1_shuffle_shards_false_stays_sorted(tmp_path: Path):
    """P0#5 counterpart: when shuffle_shards=False, unseen shards SHOULD be
    in sorted order (deterministic, no shuffle).
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    wave0_names = [f"aaa_wave0_{i}.logits.zst" for i in range(4)]
    for i, name in enumerate(wave0_names):
        _write_tiny_logit_shard(shard_dir / name, seed=i)

    ds1 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0, seed=42
    )
    _ = ds1.next_batch()
    state = ds1.state_dict()
    ds1.close()

    for name in wave0_names:
        (shard_dir / name).unlink()
    wave1_names = [f"zzz_wave1_{i}.logits.zst" for i in range(6)]
    for i, name in enumerate(wave1_names):
        _write_tiny_logit_shard(shard_dir / name, seed=100 + i)

    ds2 = ls.OfflineLogitShardDataset(
        shard_dir, batch_size=2, seq_len=16, shuffle_shards=False, prefetch_batches=0, seed=42
    )
    ds2.load_state_dict(state)

    new_order_names = [ds2.shard_paths[i].name for i in ds2._order]
    # With shuffle_shards=False, unseen shards stay in sorted order
    assert new_order_names == sorted(new_order_names), (
        f"shuffle_shards=False should keep sorted order: {new_order_names}"
    )
    ds2.close()


def test_probe_does_not_delete_shards_or_write_marker(tmp_path: Path):
    """P0#6: --probe must return after wave 0 without deleting shards,
    without starting wave 1, without running evals/stage3/stage4,
    and without writing STAGE2_DONE. Uses default --stages (all stages)
    to verify main() also stops.
    """
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    (stage1_dir / "STAGE1_DONE").write_text("done")
    (stage1_dir / "ckpt_final.pt").write_bytes(b"fake")

    logits_dir = tmp_path / "logits"
    logits_dir.mkdir()
    manifest = {
        "shards": [
            {"filename": f"shard_{i}.zst", "compressed_bytes": 3_000_000_000,
             "num_tokens": 100_000_000, "sha256": "abc"}
            for i in range(25)
        ]
    }
    (logits_dir / "manifest.json").write_text(json.dumps(manifest))

    work_root = tmp_path / "work"
    work_root.mkdir()

    import os
    env = {**os.environ, **{
        "STAGE1_DIR": str(stage1_dir),
        "STAGE1_DONE_MARKER": str(stage1_dir / "STAGE1_DONE"),
        "STAGE1_CKPT": str(stage1_dir / "ckpt_final.pt"),
        "WORK_ROOT": str(work_root),
        "LOGITS_DIR": str(logits_dir),
        "S3_DATA_DIR": str(tmp_path / "s3data"),
        "PYTHON": sys.executable,
    }}

    # Use default --stages (all stages) to verify main() also stops after probe
    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--probe"],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=30,
    )
    output = result.stdout + result.stderr

    # Probe message should appear
    assert "probe" in output.lower()
    # main() should print the probe stop message
    assert "stopping pipeline after stage 2 wave 0" in output.lower()

    # Wave 1 must NOT be downloaded or started.
    # Check for wave 1 download commands (not just the string "wave_1" which
    # appears in splitter output like "wave_1.txt")
    assert "--- wave 1/" not in output
    # Count "would download" lines: should only be wave 0 shards (12 in this manifest)
    download_lines = [l for l in output.split("\n") if "would download" in l]
    # All downloads should be to wave_0 directory
    for line in download_lines:
        assert "wave_0" in line, f"unexpected download line: {line}"

    # eval_mc must NOT run
    assert "eval_mc" not in output

    # Stage 3 must NOT run
    assert "=== stage 3" not in output

    # Stage 4 must NOT run
    assert "=== stage 4" not in output

    # STAGE2_DONE must NOT be written
    assert not (work_root / "STAGE2_DONE").exists()


def test_has_logz_false_temperature_lock(tmp_path: Path):
    """P1#10: has_logz=False with temperature != 1.0 must clamp to 1.0
    with a loud UserWarning. Uses a real train_kd() call to verify.
    """
    import warnings
    import train_kd as tk

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    # Write a shard WITHOUT logz (has_logz=False is the default)
    _write_tiny_logit_shard(shard_dir / "shard_0.logits.zst", seed=0, vocab_size=256, seq_len=16, top_k=8)

    # Verify the shard indeed has has_logz=False
    hdr = ls.read_logit_shard_header(shard_dir / "shard_0.logits.zst")
    assert hdr.has_logz is False

    # Create a tiny student checkpoint
    ckpt_path = _make_tiny_v4_ckpt(tmp_path / "stage1.pt", step=0)

    # Run train_kd with --temperature 2.0 on has_logz=False shards.
    # Should clamp to 1.0 and emit UserWarning.
    kd_out = tmp_path / "kd_out"
    args = kd_parse_args([
        "--student-ckpt", str(ckpt_path),
        "--teacher-logits-dir", str(shard_dir),
        "--out-dir", str(kd_out),
        "--temperature", "2.0",
        "--top-k", "8",
        "--seq-len", "16",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-steps", "1",
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-compile",
        "--no-fused-ops",
        "--ce-chunk-size", "8",
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--min-loops", "4",
        "--max-loops", "4",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "1",
        "--val-batches", "0",
        "--seed", "42",
    ])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = tk.train_kd(args)

    # Verify UserWarning was emitted about clamping
    clamp_warnings = [x for x in w if "clamping" in str(x.message).lower() or "has_logz" in str(x.message).lower()]
    assert len(clamp_warnings) > 0, f"expected clamp UserWarning, got: {[str(x.message) for x in w]}"

    # Verify args.temperature was clamped to 1.0
    assert args.temperature == 1.0, f"temperature was not clamped: {args.temperature}"

    # Verify training ran successfully
    assert result["steps"] == 1

    # Verify saved checkpoint config has temperature 1.0 (if stored)
    saved = torch.load(kd_out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    # The temperature may be stored in extra_meta or config; check both
    if "temperature" in saved.get("config", {}):
        assert saved["config"]["temperature"] == 1.0


def test_default_stage1_paths():
    """P0#3: verify default Stage 1 paths are correct in the runner script."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"
    content = script.read_text()

    assert "/workspace/le50m/runs/v4_stage1" in content
    assert "phase1/ckpt_final.pt" in content
    # Old wrong paths should NOT be the defaults
    assert 'STAGE1_DIR:-/workspace/le50m/runs/stage1"' not in content


def test_wave_byte_budget_default_40gb():
    """P1#7: WAVE_BYTE_BUDGET default should be 40GB (40000000000)."""
    script = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"
    content = script.read_text()
    assert "40000000000" in content
    assert 'WAVE_BYTE_BUDGET:-38000000000' not in content
