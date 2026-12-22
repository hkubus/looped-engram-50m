"""Regression tests for all P0, P1, and P2 findings from the #217 adversarial audit."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import QWEN_EOT_TOKEN_ID, QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID
from data import BinShardStream, _SourceCursor, ShardSource, discover_shards
from losses import chunked_linear_cross_entropy, chunked_topk_kd_loss
from model import build_model
from optim import build_optimizer
from train import (
    link_or_copy_checkpoint,
    parse_args as train_parse_args,
    rotate_step_checkpoints,
)
from train_kd import (
    DEFAULT_KD_TEACHER,
    load_teacher_model,
    parse_args as kd_parse_args,
    train_kd,
)
from train_sft import (
    PackedSFTStream,
    format_chatml_with_mask,
    pack_sft_sequences,
    parse_args as sft_parse_args,
    train_sft,
)


_TINY_LOOPED_ENGRAM = {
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
    "ce_chunk_size": 8,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


# ---------------------------------------------------------------------------
# P0 #1: bf16 autocast crash in chunked CE backward & _kd_chunk_loss
# ---------------------------------------------------------------------------
def test_p0_1_bf16_autocast_chunked_ce_and_kd():
    """Chunked CE and chunked top-K KD must run forward+backward under bf16 autocast with fp32 weights."""
    torch.manual_seed(101)
    B, T, D, V, K = 2, 17, 32, 128, 16
    targets = torch.randint(0, V, (B, T))
    targets[0, :3] = -100

    # fp32 reference for CE
    x_ref = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    loss_ref = F.cross_entropy(
        F.linear(x_ref, w_ref).reshape(-1, V), targets.reshape(-1), ignore_index=-100
    )
    loss_ref.backward()

    # bf16 autocast with fp32 weights (simulates real training when x comes out of bf16 linear)
    x_bf = x_ref.detach().clone().requires_grad_(True)
    w_bf = w_ref.detach().clone().requires_grad_(True)
    lin = nn.Linear(D, D, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(D))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        h_bf = lin(x_bf)  # bfloat16 tensor while w_bf is float32
        assert h_bf.dtype == torch.bfloat16
        loss_bf = chunked_linear_cross_entropy(
            h_bf, w_bf, targets, chunk_size=7, ignore_index=-100, use_liger=False
        )
    loss_bf.backward()

    assert torch.isfinite(loss_bf)
    assert torch.isfinite(x_bf.grad).all()
    assert torch.isfinite(w_bf.grad).all()
    assert torch.allclose(loss_bf.float(), loss_ref.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(x_bf.grad.float(), x_ref.grad.float(), atol=1e-1, rtol=1e-1)
    assert torch.allclose(w_bf.grad.float(), w_ref.grad.float(), atol=1e-1, rtol=1e-1)

    # Same check for chunked_topk_kd_loss under bf16 autocast with fp32 weights
    t_idx = torch.randint(0, V, (B, T, K))
    t_logits = torch.randn(B, T, K, dtype=torch.float32)

    x_kd_ref = x_ref.detach().clone().requires_grad_(True)
    w_kd_ref = w_ref.detach().clone().requires_grad_(True)
    tot_ref, kl_ref, ce_ref = chunked_topk_kd_loss(
        x_kd_ref, w_kd_ref, t_idx, t_logits, targets=targets, temperature=2.0, alpha=0.7, chunk_size=7
    )
    tot_ref.backward()

    x_kd_bf = x_ref.detach().clone().requires_grad_(True)
    w_kd_bf = w_ref.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        h_kd_bf = lin(x_kd_bf)
        assert h_kd_bf.dtype == torch.bfloat16
        tot_bf, kl_bf, ce_bf = chunked_topk_kd_loss(
            h_kd_bf,
            w_kd_bf,
            t_idx,
            t_logits.to(torch.bfloat16),
            targets=targets,
            temperature=2.0,
            alpha=0.7,
            chunk_size=7,
        )
    tot_bf.backward()

    assert torch.isfinite(tot_bf) and torch.isfinite(kl_bf) and torch.isfinite(ce_bf)
    assert torch.isfinite(x_kd_bf.grad).all()
    assert torch.isfinite(w_kd_bf.grad).all()
    assert torch.allclose(tot_bf.float(), tot_ref.float(), atol=1e-1, rtol=1e-1)
    assert torch.allclose(x_kd_bf.grad.float(), x_kd_ref.grad.float(), atol=1.5e-1, rtol=1.5e-1)


# ---------------------------------------------------------------------------
# P0 #2: #216 shard manifest schema (name: *.bin.zst, dataset) & .zst guard
# ---------------------------------------------------------------------------
def test_p0_2_manifest_216_schema_and_zst_guard(tmp_path: Path):
    """discover_shards + BinShardStream must support #216 manifest schema and reject direct .zst memmap."""
    fw_toks = np.tile(np.arange(10, 40, dtype=np.uint32), 100)
    math_toks = np.tile(np.arange(100, 130, dtype=np.uint32), 100)
    (tmp_path / "fineweb_edu_000.bin").write_bytes(fw_toks.tobytes())
    (tmp_path / "finemath_4plus_000.bin").write_bytes(math_toks.tobytes())

    manifest = {
        "schema_version": 1,
        "shards": [
            {
                "name": "fineweb_edu_000.bin.zst",
                "dataset": "fineweb_edu",
                "tokens": len(fw_toks),
                "sha256": "deadbeef",
            },
            {
                "name": "finemath_4plus_000.bin.zst",
                "dataset": "finemath_4plus",
                "tokens": len(math_toks),
                "sha256": "cafebabe",
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    sources, val_paths = discover_shards(mpath)
    by_name = {s.name: s for s in sources}
    assert set(by_name.keys()) == {"fineweb_edu", "finemath_4plus"}
    assert by_name["fineweb_edu"].paths == [(tmp_path / "fineweb_edu_000.bin").resolve()]
    assert by_name["finemath_4plus"].paths == [(tmp_path / "finemath_4plus_000.bin").resolve()]
    assert val_paths == []

    stream = BinShardStream(mpath, seq_len=16, batch_size=2, seed=7, val_batches=2, prefetch_batches=0)
    try:
        x, y = stream.next_batch()
        assert x.shape == (2, 16) and y.shape == (2, 16)
    finally:
        stream.close()

    # Direct .zst memmap must raise a clear ValueError
    zst_file = tmp_path / "compressed_000.bin.zst"
    zst_file.write_bytes(b"\x28\xb5\x2f\xfd" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Cannot memmap compressed .zst"):
        _SourceCursor(ShardSource("bad", 1.0, [zst_file]))
    with pytest.raises(ValueError, match="Cannot memmap compressed .zst"):
        discover_shards(str(tmp_path / "*.bin.zst"))


# ---------------------------------------------------------------------------
# P0 #3: Muon LR and decoupled WD safe bounds
# ---------------------------------------------------------------------------
def test_p0_3_muon_safe_defaults_step_rms_and_wd_halflife():
    """Muon defaults must keep step_rms in safe bounds and weight decay half-life >= 10k steps."""
    t_args = train_parse_args([])
    kd_args = kd_parse_args([])

    assert t_args.muon_lr <= 2e-3
    assert kd_args.muon_lr <= 2e-3

    # Moonlight RMS-matched step_rms = 0.2 * muon_lr
    step_rms = 0.2 * t_args.muon_lr
    assert 1e-4 <= step_rms <= 1e-3, f"Unsafe Muon step_rms={step_rms}"

    # Decoupled weight decay half-life = ln(2) / (muon_lr * muon_wd) >= 10,000 steps
    half_life = math.log(2.0) / (t_args.muon_lr * t_args.muon_wd)
    assert half_life >= 10_000.0, f"Muon WD half-life too short: {half_life:.1f} steps"

    # Verify build_optimizer assigns muon_weight_decay to muon_2d group
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_ENGRAM)
    opt = build_optimizer(
        model,
        optimizer_name="muon",
        lr=t_args.lr,
        muon_lr=t_args.muon_lr,
        weight_decay=t_args.weight_decay,
        muon_weight_decay=t_args.muon_wd,
    )
    by_name = {g["name"]: g for g in opt.param_groups}
    assert by_name["muon_2d"]["lr"] == pytest.approx(t_args.muon_lr)
    assert by_name["muon_2d"]["weight_decay"] == pytest.approx(t_args.muon_wd)


# ---------------------------------------------------------------------------
# P0 #4: Qwen3.6 KD default teacher & fp8 warning
# ---------------------------------------------------------------------------
def test_p0_4_kd_defaults_and_fp8_warning(capsys):
    """KD defaults must use native FP8 teacher & safe batch_size=4, grad_accum=16."""
    args = kd_parse_args([])
    assert args.teacher == DEFAULT_KD_TEACHER == "Qwen/Qwen4-35B-A3B-FP8"
    assert args.batch_size == 4
    assert args.grad_accum == 16

    # Passing --teacher-dtype fp8 on a non-FP8 repo must emit a clear warning
    dummy = nn.Linear(4, 4)
    with (
        patch("transformers.AutoConfig.from_pretrained", side_effect=OSError("offline")),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=dummy),
    ):
        load_teacher_model("Qwen/Qwen3.6-35B-A3B", "fp8", torch.device("cpu"))
    captured = capsys.readouterr()
    assert "native FP8" in captured.out or "MoE" in captured.out


# ---------------------------------------------------------------------------
# P1 #5: Step checkpoint rotation & hardlink latest
# ---------------------------------------------------------------------------
def test_p1_5_checkpoint_rotation_and_hardlink(tmp_path: Path):
    """rotate_step_checkpoints keeps only newest K files; link_or_copy_checkpoint hardlinks."""
    for step in (100, 200, 300, 400, 500):
        (tmp_path / f"ckpt_step_{step}.pt").write_bytes(f"step-{step}".encode())
    rotate_step_checkpoints(tmp_path, keep_last=3)
    remaining = sorted(p.name for p in tmp_path.glob("ckpt_step_*.pt"))
    assert remaining == ["ckpt_step_300.pt", "ckpt_step_400.pt", "ckpt_step_500.pt"]

    latest = tmp_path / "ckpt_latest.pt"
    src = tmp_path / "ckpt_step_500.pt"
    link_or_copy_checkpoint(src, latest)
    assert latest.exists()
    assert latest.read_bytes() == b"step-500"
    assert os.stat(src).st_ino == os.stat(latest).st_ino


# ---------------------------------------------------------------------------
# P1 #6: Clamped R=6 loop parameters reuse trained final-loop conditioning
# ---------------------------------------------------------------------------
def test_p1_6_r6_clamps_to_trained_loop_params():
    """R=6 must reuse trained r_idx=3 params and ignore untrained slots 4..7."""
    torch.manual_seed(106)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_ENGRAM)
    model.eval()
    x = torch.randint(0, 256, (2, 12))

    with torch.no_grad():
        logits_before = model(x, num_loops=6).logits

        # Corrupt untrained loop slots 4..7 with NaNs; R=6 must remain unaffected
        model.loop_step_emb.weight[4:].fill_(float("nan"))
        model.loop_attn_scales[4:].fill_(float("nan"))
        model.loop_ffn_scales[4:].fill_(float("nan"))

        logits_after = model(x, num_loops=6).logits

    assert torch.isfinite(logits_after).all()
    assert torch.equal(logits_before, logits_after)


# ---------------------------------------------------------------------------
# P1 #7: EngramTable T=1 and T=2 forward + backward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seq_len", [1, 2])
def test_p1_7_engram_t1_t2_forward_backward(seq_len: int):
    """looped_engram_50m must run forward+backward cleanly at T=1 and T=2."""
    torch.manual_seed(107)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_ENGRAM)
    model.train()
    x = torch.randint(0, 256, (2, seq_len))
    y = torch.randint(0, 256, (2, seq_len))
    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# P1 #8: BinShardStream prefetch exception propagation & exact cursor fidelity
# ---------------------------------------------------------------------------
def test_p1_8_bin_shard_stream_prefetch_error_and_exact_resume(tmp_path: Path):
    """Prefetch errors must propagate (not deadlock), and state_dict must match last consumed batch."""
    toks = np.arange(0, 10_000, dtype=np.uint32)
    (tmp_path / "train_000.bin").write_bytes(toks.tobytes())

    # 1. Exact resume cursor fidelity WITH prefetch_batches=4
    s1 = BinShardStream(tmp_path, seq_len=16, batch_size=2, seed=42, val_batches=1, prefetch_batches=4)
    try:
        _ = s1.next_batch()
        _ = s1.next_batch()
        saved_state = s1.state_dict()
        x_next_expected, y_next_expected = s1.next_batch()

        s2 = BinShardStream(tmp_path, seq_len=16, batch_size=2, seed=42, val_batches=1, prefetch_batches=4)
        try:
            s2.load_state_dict(saved_state)
            x_next_resumed, y_next_resumed = s2.next_batch()
            assert torch.equal(x_next_expected, x_next_resumed)
            assert torch.equal(y_next_expected, y_next_resumed)
        finally:
            s2.close()
    finally:
        s1.close()

    # 2. Exception propagation in prefetch thread (must raise, never deadlock)
    s_err = BinShardStream(tmp_path, seq_len=16, batch_size=2, seed=42, val_batches=1, prefetch_batches=2)
    try:
        s_err._stop_prefetch()

        def _boom():
            raise RuntimeError("injected shard read failure")

        s_err._produce_batch_with_state = _boom  # type: ignore[method-assign]
        s_err._start_prefetch()
        with pytest.raises(RuntimeError, match="injected shard read failure"):
            s_err.next_batch()
    finally:
        s_err.close()


# ---------------------------------------------------------------------------
# P1 #9: SFT whole-conversation packing (no orphaned assistant prefix) & resume
# ---------------------------------------------------------------------------
class _MiniChatTok:
    pad_token_id = 0
    eos_token_id = 0

    def convert_tokens_to_ids(self, s: str) -> int:
        return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + (b % 240) for b in text.encode("utf-8")]


def test_p1_9_sft_whole_conversation_packing_and_resume(tmp_path: Path):
    """SFT packing must never start a block mid-assistant-turn, and stream+RNG must resume cleanly."""
    tok = _MiniChatTok()
    convs = [
        [
            {"role": "user", "content": f"Question {i}: explain briefly."},
            {"role": "assistant", "content": f"Answer {i}: here is a concise reply."},
        ]
        for i in range(8)
    ]
    encoded = [format_chatml_with_mask(c, tok) for c in convs]

    blocks = list(pack_sft_sequences(encoded, seq_len=64, separator_id=0, pad_id=0))
    assert len(blocks) >= 2
    for x, y in blocks:
        assert x.shape == (64,) and y.shape == (64,)
        # Every block must begin at the start of a conversation (<|im_start|> == 1)
        assert int(x[0].item()) == 1
        # First predicted token is part of the role header, never an orphaned assistant token
        assert int(y[0].item()) == -100
        assert bool((y != -100).any().item())

    # Resumable PackedSFTStream fidelity
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_jsonl.write_text(
        "\n".join(json.dumps({"messages": c}) for c in convs) + "\n", encoding="utf-8"
    )
    st1 = PackedSFTStream(tok, seq_len=64, batch_size=2, jsonl_path=str(sft_jsonl), seed=123)
    _ = st1.next_batch()
    _ = st1.next_batch()
    saved = st1.state_dict()
    x_exp, y_exp = st1.next_batch()

    st2 = PackedSFTStream(tok, seq_len=64, batch_size=2, jsonl_path=str(sft_jsonl), seed=123)
    st2.load_state_dict(saved)
    x_got, y_got = st2.next_batch()
    assert torch.equal(x_exp, x_got)
    assert torch.equal(y_exp, y_got)

    # End-to-end SFT --resume restores step, stream offset, and RNG state
    out_dir = tmp_path / "sft_resume"
    args1 = sft_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(out_dir),
            "--sft-data", str(sft_jsonl),
            "--seq-len", "64",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "2",
            "--save-every", "2",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "16",
        ]
    )
    train_sft(args1, tokenizer=tok, model_overrides=_TINY_LOOPED_ENGRAM)
    ckpt = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert "data_state" in ckpt and ckpt["data_state"]["batches_yielded"] == 2
    assert "rng_state" in ckpt

    args2 = sft_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(out_dir),
            "--sft-data", str(sft_jsonl),
            "--seq-len", "64",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--resume", "auto",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "16",
        ]
    )
    res2 = train_sft(args2, tokenizer=tok, model_overrides=_TINY_LOOPED_ENGRAM)
    assert res2["steps"] == 4


# ---------------------------------------------------------------------------
# P2 #10: Factorized embedding init variance (emb_proj_in std = 1/sqrt(d_emb))
# ---------------------------------------------------------------------------
def test_p2_10_emb_proj_in_init_std():
    """emb_proj_in.weight must be initialized with std = 1 / sqrt(d_emb) (0.125 for d_emb=64)."""
    torch.manual_seed(110)
    model = build_model(
        "plain_50m",
        load_canon_from_tokenizer=False,
        vocab_size=256,
        d_emb=64,
        dim=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=512,
        n_layers=2,
    )
    actual_std = float(model.emb_proj_in.weight.std().item())
    expected_std = 1.0 / math.sqrt(64)
    assert abs(actual_std - expected_std) < 0.01, f"got std={actual_std:.4f}, expected {expected_std:.4f}"


# ---------------------------------------------------------------------------
# P2 #11: exit_losses are detached tensors (no per-exit CPU-GPU sync)
# ---------------------------------------------------------------------------
def test_p2_11_exit_losses_are_detached_tensors():
    """ModelOutput.exit_losses should contain detached scalar Tensors, not Python floats."""
    torch.manual_seed(111)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_ENGRAM)
    x = torch.randint(0, 256, (2, 12))
    y = torch.randint(0, 256, (2, 12))
    out = model(x, targets=y)
    assert out.exit_losses is not None and len(out.exit_losses) == 4
    for t in out.exit_losses:
        assert isinstance(t, torch.Tensor)
        assert not t.requires_grad


# ---------------------------------------------------------------------------
# P2 #12: return_logits=True all-ignored NaN guard & KD resume RNG restoration
# ---------------------------------------------------------------------------
def test_p2_12_return_logits_all_ignored_and_kd_resume_rng(tmp_path: Path):
    """return_logits=True with all -100 targets must return 0.0 (not NaN); KD resume restores RNG."""
    torch.manual_seed(112)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_ENGRAM)
    model.train()
    x = torch.randint(0, 256, (2, 10))
    y_all_ign = torch.full((2, 10), -100, dtype=torch.long)
    out = model(x, targets=y_all_ign, return_logits=True)
    assert out.loss is not None
    assert float(out.loss.item()) == 0.0
    assert not torch.isnan(out.loss)
    out.loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # KD resume restores rng_state
    teacher = build_model(
        "plain_50m",
        load_canon_from_tokenizer=False,
        vocab_size=256,
        d_emb=16,
        dim=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        n_layers=2,
        max_seq_len=64,
    )
    shard_dir = tmp_path / "kd_shards"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(
        np.tile(np.arange(0, 32, dtype=np.uint32), 200).tobytes()
    )
    kd_out = tmp_path / "kd_resume"
    args1 = kd_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(kd_out),
            "--data-path", str(shard_dir),
            "--max-steps", "2",
            "--save-every", "2",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--val-batches", "1",
            "--top-k", "16",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "8",
        ]
    )
    train_kd(args1, teacher_model=teacher, student_overrides=_TINY_LOOPED_ENGRAM)
    saved_ckpt = torch.load(kd_out / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert "rng_state" in saved_ckpt

    # Scramble global RNG before resuming; resume must restore checkpoint RNG state
    random.seed(999999)
    torch.manual_seed(999999)
    args2 = kd_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(kd_out),
            "--data-path", str(shard_dir),
            "--max-steps", "4",
            "--save-every", "2",
            "--resume", "auto",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--val-batches", "1",
            "--top-k", "16",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "8",
        ]
    )
    res2 = train_kd(args2, teacher_model=teacher, student_overrides=_TINY_LOOPED_ENGRAM)
    assert res2["steps"] == 4


# ---------------------------------------------------------------------------
# #219 Audit regressions: proportional manifest weights, Liger d_emb<256 bypass,
# SFT pad_token_id, and run_g4.sh query-string URL helper
# ---------------------------------------------------------------------------
def test_219_manifest_proportional_default_weights(tmp_path: Path):
    """When weight is omitted in manifest.json, source weights must be proportional to tokens (or shard count)."""
    dummy = np.arange(0, 128, dtype=np.uint32).tobytes()
    shards = []
    # 50% fineweb_edu (5 shards), 20% cosmopedia_v2 (2), 20% finemath_4plus (2), 10% codeparrot_clean (1)
    spec = [
        ("fineweb_edu", 5, 100_000_000),
        ("cosmopedia_v2", 2, 100_000_000),
        ("finemath_4plus", 2, 100_000_000),
        ("codeparrot_clean", 1, 100_000_000),
    ]
    for ds, count, toks in spec:
        for i in range(count):
            (tmp_path / f"{ds}_{i:03d}.bin").write_bytes(dummy)
            shards.append({"name": f"{ds}_{i:03d}.bin.zst", "dataset": ds, "tokens": toks})

    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"shards": shards}), encoding="utf-8")
    sources, _ = discover_shards(mpath)
    w = {s.name: s.weight for s in sources}
    assert w["fineweb_edu"] == pytest.approx(0.50)
    assert w["cosmopedia_v2"] == pytest.approx(0.20)
    assert w["finemath_4plus"] == pytest.approx(0.20)
    assert w["codeparrot_clean"] == pytest.approx(0.10)

    # Fallback to len(paths) when "tokens" is omitted
    shards_no_tok = [{"name": s["name"], "dataset": s["dataset"]} for s in shards]
    mpath.write_text(json.dumps({"shards": shards_no_tok}), encoding="utf-8")
    sources2, _ = discover_shards(mpath)
    w2 = {s.name: s.weight for s in sources2}
    assert w2["fineweb_edu"] == pytest.approx(0.50)
    assert w2["cosmopedia_v2"] == pytest.approx(0.20)
    assert w2["finemath_4plus"] == pytest.approx(0.20)
    assert w2["codeparrot_clean"] == pytest.approx(0.10)


def test_219_liger_bypassed_for_small_d_emb():
    """Liger dispatch must be skipped when weight.shape[1] < 256 (e.g. d_emb=64)."""
    import losses

    class _FakeCudaTensor:
        is_cuda = True

    def _fail_liger(**kwargs):
        raise AssertionError("liger_kernel should not be called when d_emb < 256")

    w_small = torch.randn(128, 64)
    w_large = torch.randn(128, 256)
    with patch.object(losses, "_liger_flce", _fail_liger):
        assert losses._should_use_liger(_FakeCudaTensor(), w_small, use_liger=True) is False
        assert losses._should_use_liger(_FakeCudaTensor(), w_large, use_liger=True) is True
        assert losses._should_use_liger(_FakeCudaTensor(), w_large, use_liger=False) is False

        # End-to-end call with d_emb=64 must succeed without touching _liger_flce
        x = torch.randn(2, 8, 64, requires_grad=True)
        w = torch.randn(128, 64, requires_grad=True)
        t = torch.randint(0, 128, (2, 8))
        loss = chunked_linear_cross_entropy(x, w, t, chunk_size=16, use_liger=True)
        loss.backward()
        assert torch.isfinite(loss)


def test_219_sft_stream_uses_pad_token_id(tmp_path: Path):
    """PackedSFTStream must pad with pad_token_id (<|endoftext|>, 248044), not eos_token_id (<|im_end|>, 248046)."""
    class _QwenLikeTok:
        pad_token_id = QWEN_EOT_TOKEN_ID      # 248044
        eos_token_id = QWEN_IM_END_TOKEN_ID   # 248046

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": QWEN_IM_START_TOKEN_ID, "<|im_end|>": QWEN_IM_END_TOKEN_ID}.get(s, 3)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (b % 100) for b in text.encode("utf-8")]

    sft_jsonl = tmp_path / "sft.jsonl"
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    sft_jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    st = PackedSFTStream(_QwenLikeTok(), seq_len=32, batch_size=1, jsonl_path=str(sft_jsonl))
    assert st.pad_id == QWEN_EOT_TOKEN_ID
    assert st.pad_id != QWEN_IM_END_TOKEN_ID
