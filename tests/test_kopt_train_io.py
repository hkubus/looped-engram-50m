"""CPU unit + regression tests for training-loop, optimizer, shard-IO, and benchmark fixes.

Covers: multi-frame zstd decompression, pinned prefetch ring sizing, optimizer
found_inf skip semantics (NaN safety, zero-drift), batched polar express parity,
row-sparse optimizer keep-skip, async checkpoint round-trip, zero-sync EMA,
and benchmark flag plumbing. All tests run on CPU (no CUDA/Triton required).
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# multi-frame zstd decompression
# ---------------------------------------------------------------------------


def test_zstd_decompress_multi_frame_roundtrip():
    """Concatenated zstd frames must decompress to the full payload, not frame 0."""
    import logit_shards

    zstd = pytest.importorskip("zstandard")
    cctx = zstd.ZstdCompressor(level=3)
    part_a = b"A" * 10000
    part_b = b"B" * 10000
    frame_a = cctx.compress(part_a)
    frame_b = cctx.compress(part_b)
    multi = frame_a + frame_b
    out = logit_shards._zstd_decompress_bytes(multi)
    assert len(out) == 20000, f"expected 20000 bytes, got {len(out)} (frame-0 truncation)"
    assert out == part_a + part_b


def test_zstd_decompress_single_frame_still_works():
    """Single-frame payloads must still decompress correctly."""
    import logit_shards

    zstd = pytest.importorskip("zstandard")
    cctx = zstd.ZstdCompressor(level=3)
    raw = bytes(range(256)) * 40
    compressed = cctx.compress(raw)
    out = logit_shards._zstd_decompress_bytes(compressed)
    assert out == raw


# ---------------------------------------------------------------------------
# pinned prefetch ring sizing
# ---------------------------------------------------------------------------


def test_pin_ring_size_is_prefetch_plus_three():
    """Ring must be sized prefetch_batches + 3 (not + 2) to avoid H2D overwrite."""
    src = (REPO_ROOT / "logit_shards.py").read_text(encoding="utf-8")
    assert "+ 3" in src, "ring size must be prefetch_batches + 3"
    # The old + 2 sizing must be gone from ring-size computations.
    import re

    assert not re.search(r"ring_size\s*=\s*max\(self\.prefetch_batches,\s*1\)\s*\+\s*2", src), (
        "old ring_size = prefetch + 2 pattern still present"
    )


# ---------------------------------------------------------------------------
# optimizer found_inf skip semantics
# ---------------------------------------------------------------------------


def _make_muon_adamw_with_groups():
    from optim import MuonAdamW

    torch.manual_seed(0)
    p_muon = torch.nn.Parameter(torch.randn(8, 8))
    p_adamw = torch.nn.Parameter(torch.randn(16))
    p_hp = torch.nn.Parameter(torch.randn(32, 64))
    opt = MuonAdamW(
        [
            {"params": [p_muon], "use_muon": True, "lr": 1e-2, "momentum": 0.9},
            {"params": [p_adamw], "lr": 1e-2},
            {"params": [p_hp], "use_hybrid_polar": True, "lr": 1e-2},
        ],
        lr=1e-2,
    )
    return opt, p_muon, p_adamw, p_hp


def test_muon_found_inf_with_nan_grads_no_poison():
    """found_inf=1 with NaN grads must not poison muon params or momentum state."""
    opt, p_muon, p_adamw, p_hp = _make_muon_adamw_with_groups()

    # Prime momentum state with a finite step first.
    p_muon.grad = torch.randn_like(p_muon)
    p_adamw.grad = torch.randn_like(p_adamw)
    p_hp.grad = torch.randn_like(p_hp)
    opt.step()

    p_before = p_muon.detach().clone()
    buf_before = opt.state[p_muon]["momentum_buffer"].clone()

    # Now inject NaN grads and skip via found_inf=1.
    p_muon.grad = torch.full_like(p_muon, float("nan"))
    p_adamw.grad = torch.full_like(p_adamw, float("nan"))
    p_hp.grad = torch.full_like(p_hp, float("nan"))
    found_inf = torch.tensor(1.0)
    opt.step(found_inf=found_inf)

    assert torch.isfinite(p_muon).all(), "muon param poisoned by NaN grad on skipped step"
    assert torch.equal(p_muon.detach(), p_before), "muon param drifted on skipped step"
    buf_after = opt.state[p_muon]["momentum_buffer"]
    assert torch.isfinite(buf_after).all(), "momentum buffer poisoned by NaN grad"
    assert torch.equal(buf_after, buf_before), "momentum buffer drifted on skipped step"


def test_hybrid_polar_found_inf_zero_drift():
    """found_inf=1 with finite grads must not mutate hybrid_polar weights or momentum."""
    opt, p_muon, p_adamw, p_hp = _make_muon_adamw_with_groups()

    # Prime state.
    p_muon.grad = torch.randn_like(p_muon)
    p_adamw.grad = torch.randn_like(p_adamw)
    p_hp.grad = torch.randn_like(p_hp)
    opt.step()

    p_before = p_hp.detach().clone()
    m_before = opt.state[p_hp]["momentum_buffer"].clone()

    # Finite grads + found_inf=1: must be an exact no-op for hybrid_polar.
    p_muon.grad = torch.randn_like(p_muon)
    p_adamw.grad = torch.randn_like(p_adamw)
    p_hp.grad = torch.randn_like(p_hp)
    opt.step(found_inf=torch.tensor(1.0))

    p_drift = (p_hp.detach() - p_before).abs().max().item()
    m_drift = (opt.state[p_hp]["momentum_buffer"] - m_before).abs().max().item()
    assert p_drift == 0.0, f"hybrid_polar param drift={p_drift} on skipped step"
    assert m_drift == 0.0, f"hybrid_polar momentum drift={m_drift} on skipped step"


def test_muon_found_inf_zero_step_normal():
    """found_inf=0 must step normally (sanity: the skip flag is not stuck on)."""
    opt, p_muon, p_adamw, p_hp = _make_muon_adamw_with_groups()
    p_before = p_muon.detach().clone()
    p_muon.grad = torch.randn_like(p_muon)
    p_adamw.grad = torch.randn_like(p_adamw)
    p_hp.grad = torch.randn_like(p_hp)
    opt.step(found_inf=torch.tensor(0.0))
    assert not torch.equal(p_muon.detach(), p_before), "found_inf=0 should step normally"


def test_muon_defaults_has_foreach():
    """MuonAdamW.defaults must include foreach=True for multi-tensor fast path."""
    from optim import MuonAdamW

    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = MuonAdamW([p], lr=1e-3)
    assert opt.defaults.get("foreach") is True
    assert opt.param_groups[0].get("foreach") is True


# ---------------------------------------------------------------------------
# batched polar express parity
# ---------------------------------------------------------------------------


def test_batched_pe6_matches_unbatched():
    """Batched PE6 must produce the same result as per-matrix PE6."""
    from optim import zeropower_via_polar_express6, zeropower_via_polar_express6_batched

    torch.manual_seed(42)
    mats = [torch.randn(16, 32) for _ in range(4)]
    # Batch expects (B, M, N) with M <= N.
    stacked = torch.stack(mats, dim=0)
    batched_out = zeropower_via_polar_express6_batched(stacked)
    for i, m in enumerate(mats):
        single_out = zeropower_via_polar_express6(m)
        torch.testing.assert_close(
            batched_out[i], single_out, rtol=1e-4, atol=1e-5,
            msg=f"batched PE6 mismatch at matrix {i}",
        )


def test_batched_pe6_transposed_orientation():
    """Batched PE6 with tall matrices (M > N) must match per-matrix with transpose."""
    from optim import zeropower_via_polar_express6, zeropower_via_polar_express6_batched

    torch.manual_seed(7)
    # Tall matrices: (32, 16). Caller orients them to (16, 32) for the batch.
    mats = [torch.randn(32, 16) for _ in range(3)]
    oriented = torch.stack([m.t() for m in mats], dim=0)  # (3, 16, 32)
    batched_out = zeropower_via_polar_express6_batched(oriented)
    for i, m in enumerate(mats):
        single_out = zeropower_via_polar_express6(m)
        torch.testing.assert_close(
            batched_out[i].t(), single_out, rtol=1e-4, atol=1e-5,
            msg=f"batched PE6 (transposed) mismatch at matrix {i}",
        )


# ---------------------------------------------------------------------------
# row-sparse optimizer keep-skip and lazy lion sparse COO
# ---------------------------------------------------------------------------


def test_row_sparse_adamw_found_inf_skip_cpu():
    """CPU fallback: found_inf=1 must zero grads via where (not mul) and no-op."""
    from sparse_adamw import row_sparse_adamw_step_param

    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(16, 8))
    state: dict = {}
    # Prime state with one real step.
    p.grad = torch.randn(16, 8)
    with torch.no_grad():
        row_sparse_adamw_step_param(p, state, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    p_before = p.detach().clone()
    m_before = state["exp_avg"].clone()
    v_before = state["exp_avg_sq"].clone()
    step_before = state["row_step"].clone()

    # NaN grads + found_inf=1: must be exact no-op (NaN*0=NaN must not leak).
    p.grad = torch.full((16, 8), float("nan"))
    with torch.no_grad():
        row_sparse_adamw_step_param(
            p, state, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
            found_inf=torch.tensor(1.0),
        )
    assert torch.isfinite(p).all(), "param poisoned by NaN on skipped step"
    assert torch.equal(p.detach(), p_before), "param drifted on skipped step"
    assert torch.equal(state["exp_avg"], m_before), "exp_avg drifted on skipped step"
    assert torch.equal(state["exp_avg_sq"], v_before), "exp_avg_sq drifted on skipped step"
    assert torch.equal(state["row_step"], step_before), "row_step drifted on skipped step"


def test_lazy_lion_sparse_coo_no_dense_explosion():
    """Lazy lion sparse COO path must not materialize a dense [V, D] grad tensor."""
    from sparse_adamw import row_sparse_lazy_lion_step_param

    torch.manual_seed(0)
    V, D = 1000, 16
    p = torch.nn.Parameter(torch.randn(V, D))
    state: dict = {}

    # Build a sparse COO grad with only 5 active rows.
    indices = torch.tensor([[10, 500, 999, 3, 42]], dtype=torch.int64)
    values = torch.randn(5, D)
    sparse_grad = torch.sparse_coo_tensor(indices, values, (V, D))
    p.grad = sparse_grad

    with torch.no_grad():
        row_sparse_lazy_lion_step_param(p, state, lr=1e-2)

    # Only the 5 active rows should have changed.
    active_rows = {10, 500, 999, 3, 42}
    for r in range(V):
        if r not in active_rows:
            assert state["exp_avg"][r].abs().max().item() == 0.0, (
                f"dormant row {r} has non-zero momentum"
            )
    for r in active_rows:
        assert state["exp_avg"][r].abs().max().item() > 0.0, (
            f"active row {r} has zero momentum"
        )


def test_lazy_lion_found_inf_skip_cpu():
    """CPU fallback: found_inf=1 must no-op lazy lion even with NaN grads."""
    from sparse_adamw import row_sparse_lazy_lion_step_param

    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(16, 8))
    state: dict = {}
    p.grad = torch.randn(16, 8)
    with torch.no_grad():
        row_sparse_lazy_lion_step_param(p, state, lr=1e-2)
    p_before = p.detach().clone()
    m_before = state["exp_avg"].clone()

    p.grad = torch.full((16, 8), float("nan"))
    with torch.no_grad():
        row_sparse_lazy_lion_step_param(p, state, lr=1e-2, found_inf=torch.tensor(1.0))
    assert torch.isfinite(p).all()
    assert torch.equal(p.detach(), p_before), "lazy lion param drifted on skipped step"
    assert torch.equal(state["exp_avg"], m_before), "lazy lion momentum drifted on skipped step"


def test_triton_num_warps_small_block():
    """BLOCK_D <= 32 must use num_warps=1 (not 2)."""
    from sparse_adamw import _triton_num_warps

    assert _triton_num_warps(16) == 1
    assert _triton_num_warps(32) == 1
    assert _triton_num_warps(64) == 4
    assert _triton_num_warps(128) == 8


# ---------------------------------------------------------------------------
# zero-sync EMA
# ---------------------------------------------------------------------------


def test_ema_update_zero_sync_skip():
    """EMA update with _step_nonfinite=1 must leave the shadow bit-exact."""
    import torch.nn as nn
    from train import EmaShadow

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    ema = EmaShadow(model, decay=0.99)
    shadow_before = {k: v.clone() for k, v in ema.shadow.items()}

    # Mutate model params, then skip the EMA update via _step_nonfinite.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    ema._step_nonfinite = torch.tensor(1.0)
    ema.update(model)
    ema._step_nonfinite = None

    for k, v in ema.shadow.items():
        assert torch.equal(v, shadow_before[k]), f"EMA shadow '{k}' drifted on skipped step"


def test_ema_update_normal_step():
    """EMA update with _step_nonfinite=0 (or None) must lerp toward params."""
    import torch.nn as nn
    from train import EmaShadow

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8))
    ema = EmaShadow(model, decay=0.5)
    shadow_before = {k: v.clone() for k, v in ema.shadow.items()}

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)

    for (name, p), (_, s_before) in zip(model.named_parameters(), shadow_before.items()):
        expected = 0.5 * s_before + 0.5 * p.detach().float()
        torch.testing.assert_close(ema.shadow[name], expected, rtol=1e-5, atol=1e-6)


def test_ema_no_item_in_source():
    """train.py must not contain step_nonfinite.item() (zero-sync requirement)."""
    src = (REPO_ROOT / "train.py").read_text(encoding="utf-8")
    assert "step_nonfinite.item()" not in src, "train.py still has step_nonfinite.item() host sync"


# ---------------------------------------------------------------------------
# async checkpoint round-trip
# ---------------------------------------------------------------------------


def test_async_checkpoint_writer_roundtrip():
    """Async writer must produce a loadable checkpoint identical to sync save."""
    import torch.nn as nn
    from train import _AsyncCheckpointWriter, _build_checkpoint_payload, _snapshot_payload_to_cpu
    from config import get_preset_config

    torch.manual_seed(0)
    model = nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = get_preset_config("looped_engram_50m")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "ckpt_test.pt"
        payload = _build_checkpoint_payload(
            model, opt, cfg, step=5, tokens_seen=1000, val_ppl=3.14,
            param_counts={"total_params": 80},
        )
        snapshot = _snapshot_payload_to_cpu(payload)

        writer = _AsyncCheckpointWriter()
        writer.submit(snapshot, path)
        writer.join()

        assert path.exists(), "async writer did not produce the checkpoint file"
        loaded = torch.load(path, weights_only=False)
        assert loaded["step"] == 5
        assert loaded["tokens_seen"] == 1000
        assert abs(loaded["val_ppl"] - 3.14) < 1e-6
        # Model state must match.
        for k, v in model.state_dict().items():
            torch.testing.assert_close(loaded["model_state_dict"][k], v)


def test_async_checkpoint_writer_hardlink():
    """Async writer must create the hardlink target after the atomic replace."""
    import torch.nn as nn
    from train import _AsyncCheckpointWriter, _build_checkpoint_payload, _snapshot_payload_to_cpu
    from config import get_preset_config

    torch.manual_seed(0)
    model = nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = get_preset_config("looped_engram_50m")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "ckpt_step_5.pt"
        link_path = Path(tmpdir) / "ckpt_latest.pt"
        payload = _build_checkpoint_payload(
            model, opt, cfg, step=5, tokens_seen=1000, val_ppl=None,
            param_counts={"total_params": 80},
        )
        snapshot = _snapshot_payload_to_cpu(payload)

        writer = _AsyncCheckpointWriter()
        writer.submit(snapshot, path, hardlink_to=link_path)
        writer.join()

        assert path.exists()
        assert link_path.exists(), "hardlink target not created"
        # Both must have identical content.
        a = torch.load(path, weights_only=False)
        b = torch.load(link_path, weights_only=False)
        assert a["step"] == b["step"] == 5


# ---------------------------------------------------------------------------
# benchmark flag plumbing (static source checks)
# ---------------------------------------------------------------------------


def test_bench_has_gpu_tflops_fp8_flag():
    """bench_g4_turbo.py must expose --gpu-tflops-fp8."""
    src = (REPO_ROOT / "bench_g4_turbo.py").read_text(encoding="utf-8")
    assert "--gpu-tflops-fp8" in src
    assert "gpu_tflops_fp8" in src


def test_bench_parity_disables_tf32():
    """verify_cuda_parity must disable TF32 before comparing against fp32 ref."""
    src = (REPO_ROOT / "bench_g4_turbo.py").read_text(encoding="utf-8")
    # Find the verify_cuda_parity function body.
    idx = src.index("def verify_cuda_parity")
    body = src[idx : idx + 2000]
    assert "allow_tf32 = False" in body, "verify_cuda_parity must disable TF32"


def test_bench_fp8_mfu_uses_fp8_denominator():
    """FP8 rows must compute MFU against the FP8 peak, not the BF16 peak."""
    src = (REPO_ROOT / "bench_g4_turbo.py").read_text(encoding="utf-8")
    assert "mfu_fp8_pct" in src
    assert "gpu_tflops_fp8" in src


# ---------------------------------------------------------------------------
# fp8 ordering in train.py
# ---------------------------------------------------------------------------


def test_fp8_applied_after_model_to_device():
    """apply_fp8_training must come after model.to(device) in train.py source."""
    src = (REPO_ROOT / "train.py").read_text(encoding="utf-8")
    idx_to = src.index("model.to(device)")
    idx_fp8 = src.index("apply_fp8_training(model")
    assert idx_to < idx_fp8, "apply_fp8_training must run after model.to(device)"


# ---------------------------------------------------------------------------
# train_sft zero-sync guard
# ---------------------------------------------------------------------------


def test_train_sft_no_per_step_isfinite_item():
    """train_sft.py must not call bool(torch.isfinite(total_norm).item()) per step."""
    src = (REPO_ROOT / "train_sft.py").read_text(encoding="utf-8")
    assert "bool(torch.isfinite(total_norm).item())" not in src, (
        "train_sft.py still has per-step D2H sync on grad norm finiteness"
    )
    assert "found_inf" in src, "train_sft.py must forward found_inf to the optimizer"
