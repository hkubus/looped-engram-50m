"""Branch 1 (fix/w2-bugs-kernels) CPU regression tests for the w2 bug-hunt ledger.

Covers:
  - P0-1 `_norm_canon_k4_fwd_op` no fp8e4nv dummy when `return_fp8=False` + cc>=8.9 guard.
  - P0-2 `persistent_dw_acc + torch.compile` explicit `dw_acc` custom_op mutation.
  - P1-3 `cc >= (8, 9)` Triton FP8 capability guards + device-aware `apply_fp8_training` cap.
  - P1-4 CE SMEM pruner two-stream FP8 prequant accounting + hard budget fallback (D=576).
  - P1-5 DeltaLoop FP32-weight IEEE precision path.
  - P1-6 `_powlu_m3_fp8_backward` STE grad through `out_q`/`out_scale`.
  - P2-1/5/7/8/9/10/11/14/26..36 targeted edge fixes.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from unittest.mock import patch

import fp8_utils
import fused_ops
import triton_attn
import triton_ce

REPO_ROOT = Path(__file__).resolve().parents[1]


def _src(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denom = expected.float().norm().item()
    if denom == 0.0:
        return actual.float().norm().item()
    return ((actual.float() - expected.float()).norm().item()) / denom


# ===========================================================================
# P0-1: norm_canon_k4 dummy out_q dtype + cc>=8.9 return_fp8 guard
# ===========================================================================


def test_p0_1_norm_canon_k4_cpu_return_fp8_and_sm86_guard(monkeypatch):
    torch.manual_seed(1)
    B, T, D = 2, 7, 32
    u = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.randn(D, dtype=torch.bfloat16)
    cw = torch.randn(D, 4, dtype=torch.bfloat16)
    cb = torch.randn(D, dtype=torch.bfloat16)
    bm = fused_ops.build_eot_tap_bitmask(torch.zeros(B, T, dtype=torch.bool), 4)

    out, h = fused_ops.fused_norm_canon_k4(
        u, z, nw, cw, cb, bm, use_olt=True, add_residual=True, return_fp8=False
    )
    assert out.shape == (B, T, D) and h.shape == (B, T, D)
    assert torch.isfinite(out.float()).all() and torch.isfinite(h.float()).all()

    out2, h2, out_q, out_scale = fused_ops.fused_norm_canon_k4(
        u, z, nw, cw, cb, bm, use_olt=True, add_residual=True, return_fp8=True
    )
    assert out_q.dtype == torch.float8_e4m3fn and out_scale.dtype == torch.float32
    torch.testing.assert_close(out2, out, atol=0.0, rtol=0.0)

    # Capability helper logic for sm_86 vs sm_89.
    cuda_dev = torch.device("cuda", 0)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            assert fused_ops._cuda_cc_at_least(cuda_dev, (8, 9)) is False
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert fused_ops._cuda_cc_at_least(cuda_dev, (8, 9)) is True
    assert fused_ops._cuda_cc_at_least(torch.device("cpu"), (8, 9)) is False

    src = _src("fused_ops.py")
    # Guard return_fp8=True behind cc >= (8, 9).
    assert "if return_fp8 and not _cuda_cc_at_least(device, (8, 9)):" in src
    # Dummy out_q argument must use activation dtype, never fp8e4nv, when EMIT_FP8=False.
    assert "out_q_arg = (" in src
    assert "else torch.empty((1,), dtype=u.dtype, device=device)" in src
    assert "torch.empty((1,), dtype=torch.float8_e4m3fn, device=device)" not in src


# ===========================================================================
# P0-2: persistent_dw_acc + torch.compile keeps dW via explicit dw_acc input
# ===========================================================================


def test_p0_2_persistent_dw_acc_compile_aot_eager_nonzero():
    torch.manual_seed(2)
    torch._dynamo.reset()
    lin = nn.Linear(32, 32, bias=False)
    mod = fp8_utils.NativeCachedFP8Linear.from_linear(lin, persistent_dw_acc=True)
    x = torch.randn(8, 32)

    y = mod(x)
    y.sum().backward()
    eager = mod._dw_acc.clone()
    assert eager.abs().sum().item() > 0.0
    assert mod.weight.grad is None

    mod.zero_dw_acc()
    assert mod._dw_acc.abs().sum().item() == 0.0

    def _loss(z):
        return mod(z).sum()

    cf = torch.compile(_loss, backend="aot_eager", fullgraph=True)
    cf(x).backward()
    assert mod._dw_acc.abs().sum().item() > 0.0
    torch.testing.assert_close(mod._dw_acc, eager, atol=1e-5, rtol=1e-5)
    assert mod.weight.grad is None

    # Schema must expose dw_acc as an explicitly mutated tensor argument.
    schema = str(torch.ops.looped_engram.fp8_dw_accum.default._schema)
    assert "dw_acc" in schema
    assert "a" in schema.split("dw_acc")[0][-8:] or "!" in schema


def test_p0_2_persistent_dw_acc_compile_r2_multiple_backwards():
    torch.manual_seed(22)
    torch._dynamo.reset()
    lin = nn.Linear(32, 32, bias=False)
    mod = fp8_utils.NativeCachedFP8Linear.from_linear(lin, persistent_dw_acc=True)
    xs = [torch.randn(8, 32) for _ in range(2)]

    def _loss(zs):
        return sum(mod(z).sum() for z in zs)

    _loss(xs).backward()
    eager = mod._dw_acc.clone()
    mod.zero_dw_acc()
    cf = torch.compile(_loss, backend="aot_eager", fullgraph=True)
    cf(xs).backward()
    torch.testing.assert_close(mod._dw_acc, eager, atol=1e-5, rtol=1e-5)


def test_p2_1_lookup_dw_acc_fail_closed():
    fake_wt = torch.empty((4, 4), dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="lookup failed"):
        fp8_utils._lookup_dw_acc_by_wt(fake_wt)


# ===========================================================================
# P1-3: cc >= (8, 9) guards + device-aware apply_fp8_training cap
# ===========================================================================


def test_p1_3_capability_helpers_and_dispatch_guards(monkeypatch):
    cuda_dev = torch.device("cuda", 0)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            assert fp8_utils._cuda_fp8_cap_ok(cuda_dev) is False
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert fp8_utils._cuda_fp8_cap_ok(cuda_dev) is True
            monkeypatch.setattr(fp8_utils, "HAS_TRITON", True)
            assert fp8_utils._triton_fp8_supported(cuda_dev) is True
            monkeypatch.setattr(fp8_utils, "HAS_TRITON", False)
            assert fp8_utils._triton_fp8_supported(cuda_dev) is False
    assert fp8_utils._cuda_fp8_cap_ok(torch.device("cpu")) is False
    assert fp8_utils._triton_fp8_supported(torch.device("cpu")) is False

    src = _src("fp8_utils.py")
    assert "is_cuda and HAS_TRITON" not in src
    assert src.count("_triton_fp8_supported(") >= 12
    assert "triton_fp8_ok = _triton_fp8_supported(w.device)" in src
    # No unguarded direct fp8e4nv Triton quant call in the fwd/bwd custom ops.
    for fn_name in (
        "_native_cached_fp8_linear_fwd_op",
        "_native_cached_fp8_linear_bwd_op",
        "_fp8_dw_accum_into_buffer",
    ):
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        body = ast.unparse(fn)
        assert "_triton_fp8_supported" in body


def test_p1_3_apply_fp8_training_device_aware_cap():
    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(64, 64, bias=False)

        def parameters(self, recurse=True):
            return iter(
                [SimpleNamespace(is_cuda=True, device=torch.device("cuda", 2))]
            )

    seen = []

    def _cap(dev=None):
        seen.append(dev)
        return (8, 6)

    with patch("torch.cuda.get_device_capability", side_effect=_cap):
        with pytest.raises(RuntimeError, match="sm_86"):
            fp8_utils.apply_fp8_training(
                _FakeModel(), recipe="rowwise", min_dim=64, backend="native"
            )
    assert seen and seen[0] == torch.device("cuda", 2)


def test_p2_5_fp8_quant_nan_inf_consistency_cpu():
    x = torch.tensor(
        [
            [1.0, float("nan"), 2.0, 0.0],
            [1.0, float("inf"), 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    q, s = fp8_utils._quantize_rowwise_e4m3(x)
    # NaN row: NaN propagates through scale and all outputs.
    assert torch.isnan(s[0]).all() and torch.isnan(q[0].float()).all()
    # Inf row: scale inf, inf position becomes NaN (inf * 0), finite positions 0.
    assert torch.isinf(s[1]).all()
    assert torch.isnan(q[1, 1].float()) and (q[1, [0, 2, 3]].float() == 0).all()
    # Zero row: clamped min scale, zero q.
    assert s[2, 0].item() == pytest.approx(fp8_utils.FP8_MIN_SCALE)
    assert (q[2].float() == 0).all()

    qt, st = fp8_utils._transpose_quantize_rowwise_e4m3(x)
    q_ref, s_ref = fp8_utils._quantize_rowwise_e4m3(x.t().contiguous())
    assert torch.equal(qt.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(st.view(torch.int32), s_ref.view(torch.int32))

    # MXFP8 1x32 CPU: finite/inf/NaN patterns are stable and match transpose path.
    xmx = torch.zeros((32, 32), dtype=torch.float32)
    xmx[0, 0] = 1.0
    xmx[0, 1] = float("nan")
    xmx[1, 0] = 1.0
    xmx[1, 1] = float("inf")
    qm, sm = fp8_utils._quantize_mxfp8_1x32(xmx)
    assert torch.isnan(qm[0, 1].float()) and qm[0, 0].float().item() == 448.0
    assert qm[1, 1].float().item() == 448.0 and qm[1, 0].float().item() == 0.0
    qmt, smt = fp8_utils._transpose_quantize_mxfp8_1x32(xmx)
    q_ref2, s_ref2 = fp8_utils._quantize_mxfp8_1x32(xmx.t().contiguous())
    assert torch.equal(qmt.view(torch.uint8), q_ref2.view(torch.uint8))
    assert torch.equal(smt, s_ref2)

    src = _src("fp8_utils.py")
    assert "def _tl_nan_max" in src and "def _tl_nan_clamp" in src
    assert "tl.clamp(" not in src
    assert src.count("_tl_nan_clamp(") >= 6
    assert src.count("_tl_nan_max(") >= 6


# ===========================================================================
# P1-4 / P2-7..11,14: CE SMEM pruner, TMA guard, reciprocal clamp, E guard
# ===========================================================================


def test_p1_4_ce_smem_two_stream_and_fallback_budget():
    # FP8 prequant fwd/dx loads two [BLOCK_V, D_PAD] streams.
    base = triton_ce._estimate_ce_smem_bytes(
        64, 128, 64, 2, 1, is_dw=False, is_quad=True, fp8_prequant=False
    )
    two = triton_ce._estimate_ce_smem_bytes(
        64, 128, 64, 2, 1, is_dw=False, is_quad=True, fp8_prequant=True
    )
    assert two - base == 128 * 2 * 64 * 1
    assert two == (2 * 64 + 2 * 128 * 2) * 64 * 1

    def _cfg(n, v, ns=2, nw=4):
        return SimpleNamespace(kwargs={"BLOCK_N": n, "BLOCK_V": v}, num_stages=ns, num_warps=nw)

    real_like = [_cfg(16, 16, 2), _cfg(32, 32, 2), _cfg(64, 64, 3), _cfg(128, 128, 4)]

    # D=576 bf16 quad fwd: no stock config fits hard cap -> synthesize stages=1 16x16.
    existing, synth = triton_ce._ce_select_fallback_config(
        real_like,
        configs=real_like,
        d_pad=1024,
        elem_bytes=2,
        is_dw=False,
        is_dual=False,
        is_quad=True,
        e_exits=1,
        fp8_mode=False,
        fp8_prequant=False,
        device_smem_limit=101376,
    )
    assert existing is None and synth == (16, 16, 1)
    est = triton_ce._estimate_ce_smem_bytes(
        synth[0], synth[1], 1024, synth[2], 2, is_dw=False, is_quad=True
    )
    assert est <= 101376

    # D=576 bf16 quad dw: same synthesized fallback under hard cap.
    existing_dw, synth_dw = triton_ce._ce_select_fallback_config(
        real_like,
        configs=real_like,
        d_pad=1024,
        elem_bytes=2,
        is_dw=True,
        is_dual=False,
        is_quad=True,
        e_exits=1,
        fp8_mode=False,
        fp8_prequant=False,
        device_smem_limit=101376,
    )
    assert existing_dw is None and synth_dw == (16, 16, 1)
    assert triton_ce._estimate_ce_smem_bytes(
        synth_dw[0], synth_dw[1], 1024, synth_dw[2], 2, is_dw=True, is_quad=True
    ) <= 101376

    # Single non-quad D=576 bf16: a stock stages=2 min config already fits hard cap.
    existing_s, synth_s = triton_ce._ce_select_fallback_config(
        real_like,
        configs=real_like,
        d_pad=1024,
        elem_bytes=2,
        is_dw=False,
        is_dual=False,
        is_quad=False,
        e_exits=1,
        fp8_mode=False,
        fp8_prequant=False,
        device_smem_limit=101376,
    )
    assert existing_s is not None and synth_s is None
    assert triton_ce._estimate_ce_smem_bytes(
        int(existing_s.kwargs["BLOCK_N"]),
        int(existing_s.kwargs["BLOCK_V"]),
        1024,
        int(existing_s.num_stages),
        2,
        is_dw=False,
    ) <= 101376

    # Over-large D_PAD must raise a clear error, never return an over-budget config.
    with pytest.raises(RuntimeError, match="hard budget"):
        triton_ce._ce_select_fallback_config(
            real_like,
            configs=real_like,
            d_pad=4096,
            elem_bytes=2,
            is_dw=False,
            is_dual=False,
            is_quad=True,
            e_exits=1,
            fp8_mode=False,
            fp8_prequant=False,
            device_smem_limit=101376,
        )


def test_p2_7_can_use_tma_ce_d_pad_cap(monkeypatch):
    cuda_dev = torch.device("cuda", 0)
    fake_tl = SimpleNamespace(make_tensor_descriptor=lambda *a, **kw: None)
    fake_triton = SimpleNamespace(set_allocator=lambda fn: None)
    monkeypatch.setattr(triton_ce, "HAS_TRITON", True)
    monkeypatch.setattr(triton_ce, "tl", fake_tl)
    monkeypatch.setattr(triton_ce, "triton", fake_triton)
    monkeypatch.setattr(triton_ce, "_TMA_ALLOCATOR_SET", False)
    monkeypatch.delenv("TRITON_CE_DISABLE_TMA", raising=False)
    t256 = torch.empty((128, 256), dtype=torch.bfloat16)
    t512 = torch.empty((128, 512), dtype=torch.bfloat16)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
            assert triton_ce._can_use_tma_ce(cuda_dev, t256, 256, 256, 2) is True
            assert triton_ce._can_use_tma_ce(cuda_dev, t512, 512, 512, 2) is False


def test_p2_8_9_11_14_ce_edges_and_source():
    # P2-8: n_acc=2 increases register estimate vs n_acc=1.
    r1 = triton_ce._estimate_ce_acc_regs(
        64, 128, 8, n_acc=1, d_pad=64, is_dw=False, is_quad=True
    )
    r2 = triton_ce._estimate_ce_acc_regs(
        64, 128, 8, n_acc=2, d_pad=64, is_dw=False, is_quad=True
    )
    assert r2 > r1
    src = _src("triton_ce.py")
    assert "n_acc = max(1, int(eff_exits)) if is_dual else (2 if is_quad else 1)" in src

    # P2-9: tiny positive absmax stays finite (no 448/amax inf reciprocal).
    tiny = torch.zeros((2, 32), dtype=torch.float32)
    tiny[0, 0] = 1e-37
    tiny[0, 1] = -1e-37
    tiny[1, 0] = 1e-40
    q, s = triton_ce.quantize_block32_e4m3(tiny, block_size=32)
    assert torch.isfinite(q.float()).all() and torch.isfinite(s).all()
    assert (s > 0).all()
    assert "_FP8_RECIP_AMAX_MIN" in src
    assert src.count("tl.maximum(") >= 15
    assert "1.3165546e-36" in src

    # P2-11: online fwd op rejects E > _MAX_MULTI_EXITS and E < 1 before fallback.
    h = torch.randn(5, 4, 8)
    q_ = torch.randn(5, 4, 8)
    w = torch.randn(16, 8)
    targets = torch.randint(0, 16, (4,))
    c_det = torch.tensor(0.05)
    with pytest.raises(ValueError, match="at most 4 exits"):
        triton_ce._triton_multi_quad_rbf_ce_online_fwd_op(
            h, q_, w, None, c_det, targets
        )
    with pytest.raises(ValueError, match="at least one exit"):
        triton_ce._triton_multi_quad_rbf_ce_online_fwd_op(
            torch.randn(0, 4, 8),
            torch.randn(0, 4, 8),
            w,
            None,
            c_det,
            targets,
        )

    # P2-14: bwd same_cuda must include c_det.device.
    tree = ast.parse(src)
    bwd_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_triton_multi_quad_rbf_ce_bwd_op"
    )
    bwd_src = ast.unparse(bwd_fn)
    assert "c_det.device == device" in bwd_src


def test_p2_10_fp8_ce_ref_w2_mean_dtype_consistency():
    torch.manual_seed(10)
    h = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    q = torch.randn_like(h)
    w_bf16 = torch.randn(24, 16, dtype=torch.bfloat16)
    w_fp32 = w_bf16.float()
    targets = torch.randint(0, 24, (8,))
    c = torch.tensor(0.05)

    out_bf16 = triton_ce.fp8_ce_shared_block32_ref(h, q, w_bf16, targets, c)
    out_fp32 = triton_ce.fp8_ce_shared_block32_ref(h, q, w_fp32, targets, c)
    for a, b in zip(out_bf16, out_fp32):
        if a is None:
            assert b is None
        else:
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


# ===========================================================================
# P1-5: DeltaLoop FP32-weight IEEE path
# ===========================================================================


def test_p1_5_deltaloop_fp32_weights_parity_and_source():
    torch.manual_seed(5)
    B, T, D, R = 2, 9, 32, 4
    ao = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    ai = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    wd = torch.randn(R, D, dtype=torch.float32, requires_grad=True)
    wu = torch.randn(D, R, dtype=torch.float32, requires_grad=True)
    bu = torch.randn(D, dtype=torch.float32, requires_grad=True)
    sc = torch.tensor(0.35, dtype=torch.float32, requires_grad=True)

    y = fused_ops.fused_deltaloop_channel_gate(ao, ai, wd, wu, bu, sc)
    ao_r = ao.detach().clone().requires_grad_(True)
    ai_r = ai.detach().clone().requires_grad_(True)
    wd_r = wd.detach().clone().requires_grad_(True)
    wu_r = wu.detach().clone().requires_grad_(True)
    bu_r = bu.detach().clone().requires_grad_(True)
    sc_r = sc.detach().clone().requires_grad_(True)
    g_r = 2.0 * torch.sigmoid(F.linear(F.silu(F.linear(ai_r.float(), wd_r)), wu_r, bu_r))
    y_r = (ao_r.float() * g_r * sc_r.clamp(0.0, 2.0)).to(torch.bfloat16)
    torch.testing.assert_close(y, y_r, atol=2e-2, rtol=2e-2)
    dy = torch.randn_like(y)
    y.backward(dy)
    y_r.backward(dy)
    torch.testing.assert_close(ao.grad, ao_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ai.grad, ai_r.grad, atol=2e-2, rtol=2e-2)

    src = _src("fused_ops.py")
    assert "or w_down.dtype == torch.float32" in src
    assert "or w_up.dtype == torch.float32" in src
    assert "USE_IEEE=use_ieee" in src


# ===========================================================================
# P1-6: powlu_m3_fp8_backward STE through out_q/out_scale
# ===========================================================================


def test_p1_6_powlu_m3_fp8_backward_only_out_q_nonzero_grad():
    torch.manual_seed(6)
    gu = torch.randn(2, 8, 64, requires_grad=True)
    out, out_q, out_scale = fused_ops.fused_powlu_m3(gu, return_fp8=True)
    loss_q = (out_q.float() * out_scale).sum()
    loss_q.backward()
    assert gu.grad is not None
    assert torch.isfinite(gu.grad).all()
    assert gu.grad.abs().sum().item() > 0.0

    gu2 = torch.randn(2, 8, 64, requires_grad=True)
    out2, out_q2, out_s2 = fused_ops.fused_powlu_m3(gu2, return_fp8=True)
    out2.sum().backward()
    assert gu2.grad is not None and gu2.grad.abs().sum().item() > 0.0

    # Direct out_q-only gradient (no out_scale multiply) also propagates nonzero.
    gu3 = torch.randn(2, 8, 64, requires_grad=True)
    _, out_q3, _ = fused_ops.fused_powlu_m3(gu3, return_fp8=True)
    out_q3.float().sum().backward()
    assert gu3.grad is not None and gu3.grad.abs().sum().item() > 0.0


# ===========================================================================
# P2-26/27/28/29/30/31/32/33/34: fused_ops edge fixes
# ===========================================================================


def test_p2_26_ple_residual_bwd_int64_offsets_source():
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_ple_residual_bwd_from_s_kernel"
    )
    body = ast.unparse(fn)
    assert "offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)" in body


def test_p2_27_olt_fp64_guard_and_fake_rstd_dtype():
    torch.manual_seed(27)
    B, T, D = 2, 3, 8
    d = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    w = torch.randn(D, dtype=torch.float64, requires_grad=True)

    y, h, rstd = fused_ops._fused_olt_add_rms_norm_fwd_op(d, z, w, 1e-6, 1e-6)
    y_r, h_r, rstd_r = fused_ops._olt_add_rms_norm_fwd_ref(
        d.detach(), z.detach(), w.detach(), 1e-6, 1e-6
    )
    assert rstd.dtype == torch.float64 and rstd_r.dtype == torch.float64
    torch.testing.assert_close(y, y_r, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(h, h_r, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(rstd, rstd_r, atol=1e-12, rtol=1e-12)

    dy = torch.randn_like(y)
    dd, dz, dw = fused_ops._fused_olt_add_rms_norm_bwd_op(
        dy,
        torch.empty((0,), dtype=torch.float64),
        d.detach(),
        z.detach(),
        w.detach(),
        rstd.detach(),
        1e-6,
        False,
        True,
        True,
        True,
    )
    dd_r, dz_r, dw_r = fused_ops._olt_add_rms_norm_bwd_ref(
        dy, torch.empty((0,), dtype=torch.float64), d.detach(), z.detach(), w.detach(),
        rstd.detach(), 1e-6, False, True, True, True
    )
    torch.testing.assert_close(dd, dd_r, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(dz, dz_r, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(dw, dw_r, atol=1e-12, rtol=1e-12)

    # Fake rstd dtype matches real ref for fp64 vs fp32.
    fake64 = fused_ops._fused_olt_add_rms_norm_fwd_fake(d, z, w, 1e-6, 1e-6)
    assert fake64[2].dtype == torch.float64
    fake32 = fused_ops._fused_olt_add_rms_norm_fwd_fake(
        d.float(), z.float(), w.float(), 1e-6, 1e-6
    )
    assert fake32[2].dtype == torch.float32

    src = _src("fused_ops.py")
    assert "or d.dtype == torch.float64" in src


def test_p2_28_save_gate_fp16_keeps_fp32_activations():
    torch.manual_seed(28)
    h = torch.randn(2, 4, 8, dtype=torch.float32)
    v = torch.randn_like(h)
    w = torch.randn(8, 8, dtype=torch.float32)
    b = torch.randn(8, dtype=torch.float32)
    out, s32 = fused_ops._fused_ple_residual_save_gate_op(h, v, w, b, 1.0, True)
    assert s32.dtype == torch.float32 and out.dtype == torch.float32
    fake32 = fused_ops._fused_ple_residual_save_gate_fake(h, v, w, b, 1.0, True)
    assert fake32[1].dtype == torch.float32

    hb = h.to(torch.bfloat16)
    vb = v.to(torch.bfloat16)
    wb = w.to(torch.bfloat16)
    bb = b.to(torch.bfloat16)
    out_b, s16 = fused_ops._fused_ple_residual_save_gate_op(hb, vb, wb, bb, 1.0, True)
    assert s16.dtype == torch.float16 and out_b.dtype == torch.bfloat16
    fake_b = fused_ops._fused_ple_residual_save_gate_fake(hb, vb, wb, bb, 1.0, True)
    assert fake_b[1].dtype == torch.float16


def test_p2_29_conformal_g2_fp64_guards():
    torch.manual_seed(29)
    h = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    p = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    res = torch.randn(2, 4,8, dtype=torch.float64, requires_grad=True)
    g2 = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)

    y = fused_ops.fused_conformal_g2_blend(h, p, g2, residual=res)
    y_r = fused_ops._conformal_g2_blend_fwd_ref(
        h.detach(), p.detach(), g2.detach(), res.detach(), True
    )
    assert y.dtype == torch.float64
    torch.testing.assert_close(y, y_r, atol=1e-12, rtol=1e-12)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert h.grad is not None and p.grad is not None and g2.grad is not None and res.grad is not None

    rc = torch.cos(torch.randn(4, dtype=torch.float64)).requires_grad_(True)
    rs = torch.sin(torch.randn(4, dtype=torch.float64)).requires_grad_(True)
    yr = fused_ops.fused_conformal_g2_rot(h.detach(), rc, rs)
    yr_ref = fused_ops._conformal_g2_rot_fwd_ref(h.detach(), rc.detach(), rs.detach())
    assert yr.dtype == torch.float64
    torch.testing.assert_close(yr, yr_ref, atol=1e-12, rtol=1e-12)
    yr.sum().backward()
    assert rc.grad is not None and rs.grad is not None

    src = _src("fused_ops.py")
    assert "or h.dtype == torch.float64" in src


def test_p2_30_31_powlu_validation_and_aux_grads():
    torch.manual_seed(31)
    # P2-30 shape validation
    d_out = torch.randn(4, 16)
    gu_bad = torch.randn(4, 32)
    wd_bad = torch.randn(16, 8)
    with pytest.raises(ValueError, match="weight shape mismatch"):
        fused_ops._fused_down_dx_powlu_bwd_op(d_out, wd_bad, gu_bad)
    with pytest.raises(ValueError, match="even gate_up"):
        fused_ops._fused_down_dx_powlu_bwd_op(
            d_out, torch.randn(16, 8), torch.randn(4, 15)
        )

    # P2-31 auxiliary `act` / `gate_up` output gradients are no longer dropped.
    x = torch.randn(2, 4, 16, requires_grad=True)
    wgu = torch.randn(32, 16, requires_grad=True)
    wd = torch.randn(8, 16, requires_grad=True)
    out, act, gu = fused_ops._fused_powlu_mlp_fwd_op(x, wgu, wd)
    loss = act.sum() + 0.5 * gu.sum()
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0
    assert wgu.grad is not None and wgu.grad.abs().sum().item() > 0.0
    assert torch.isfinite(x.grad).all() and torch.isfinite(wgu.grad).all()

    # gate_up-only path also propagates
    x2 = torch.randn(2, 4, 16, requires_grad=True)
    wgu2 = torch.randn(32, 16, requires_grad=True)
    wd2 = torch.randn(8, 16, requires_grad=True)
    _, act2, gu2 = fused_ops._fused_powlu_mlp_fwd_op(x2, wgu2, wd2)
    gu2.sum().backward()
    assert x2.grad is not None and x2.grad.abs().sum().item() > 0.0
    assert wgu2.grad is not None and wgu2.grad.abs().sum().item() > 0.0


def test_p2_32_down_dx_fp64_underflow_floor():
    # gate=1e-20 gives (p-1)*log2(g) ~ -133, between fp32 (-126) and fp64 (-1074)
    # underflow floors: fp64 derivative must be nonzero (old fp32 floor zeroed it).
    g = torch.tensor([1e-20, 1e-10, 0.5, -1e-20], dtype=torch.float64)
    u = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    gate_up = torch.cat((g, u), dim=-1).view(1, 8)
    d_out = torch.tensor([[1.0]], dtype=torch.float64)
    w_down = torch.ones((1, 4), dtype=torch.float64)
    actual = fused_ops._down_dx_powlu_bwd_ref(d_out, w_down, gate_up).reshape(8)

    g_pos = torch.where(g > 0.0, g, torch.ones_like(g))
    s = torch.sqrt(g_pos)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = torch.log2(g_pos)
    a = torch.where(g > 0.0, torch.exp2(p * log2_g), g)
    sig = torch.sigmoid(g)
    phi = a * sig
    raw_exp_arg = (p - 1.0) * log2_g
    exp_arg = raw_exp_arg.clamp(min=-1074.0, max=80.0)
    a_prime_pos = p * torch.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
    a_prime_pos = torch.where(raw_exp_arg < -1074.0, torch.zeros_like(a_prime_pos), a_prime_pos)
    a_prime = torch.where(g > 0.0, a_prime_pos, torch.ones_like(g))
    phi_prime = a_prime * sig + a * sig * (1.0 - sig)
    expected = torch.cat((u * phi_prime, phi), dim=-1)

    assert actual[0].item() > 0.0, "fp64 underflow floor must not zero derivative at raw_exp=-133"
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=1e-12)


def test_p2_33_eot_decode_eot_state_only():
    torch.manual_seed(33)
    B, D, K = 2, 8, 4
    x_new = torch.randn(B, 1, D)
    state = torch.randn(B, D, K - 1)
    w = torch.randn(D, K)
    b = torch.randn(D)
    eot_state = torch.tensor([[False, True, False], [True, False, False]])
    out, ns, ne = fused_ops.fused_eot_dw_conv1d_decode(
        x_new, state, w, b, K, eot_state=eot_state, eot_new=None, add_residual=True
    )
    out_ref, ns_ref, ne_ref = fused_ops._eot_dw_conv1d_decode_ref(
        x_new, state, eot_state, None, w, b, K, add_residual=True
    )
    assert ne is None and ne_ref is None
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ns, ns_ref, atol=1e-6, rtol=1e-6)

    out_unmasked, _, _ = fused_ops.fused_eot_dw_conv1d_decode(
        x_new, state, w, b, K, eot_state=None, eot_new=None, add_residual=True
    )
    assert (out - out_unmasked).abs().max().item() > 1e-3

    eot_new = torch.tensor([[True], [False]])
    out2, _, ne2 = fused_ops.fused_eot_dw_conv1d_decode(
        x_new, state, w, b, K, eot_state=eot_state, eot_new=eot_new, add_residual=True
    )
    assert ne2 is not None and torch.equal(
        ne2, torch.cat((eot_state[:, 1:], eot_new.bool()), dim=1)
    )

    src = _src("fused_ops.py")
    assert "has_eot = eot_state is not None" in src
    assert "has_eot_new = eot_new is not None" in src


def test_p2_34_eot_conv1d_ref_fp32_accumulation():
    torch.manual_seed(34)
    B, T, D, K = 1, 3, 4, 2
    x = torch.tensor(
        [[[1.0, -1.0, 2.0, 0.5], [0.001, -0.001, 0.5, -0.25], [3.0, 1.0, -2.0, 0.125]]],
        dtype=torch.bfloat16,
    )
    bm = torch.zeros((B, T), dtype=torch.uint8)
    w = torch.tensor(
        [[1.0, -1.0], [2.0, 3.0], [-0.5, 0.25], [4.0, -2.0]], dtype=torch.bfloat16
    )
    b = torch.zeros(D, dtype=torch.bfloat16)
    out = fused_ops._eot_dw_conv1d_fwd_ref(x, bm, w, b, K, add_residual=False)

    # Manual fp32 accumulation (matching Triton kernel), cast to bf16 at end.
    xf = x.float().transpose(1, 2)
    x_ext = F.pad(xf, (K - 1, 0), value=0.0)
    acc = torch.zeros((B, D, T), dtype=torch.float32)
    for j in range(K):
        acc = acc + x_ext[:, :, j:j + T] * w.float()[:, j].view(1, -1, 1)
    expected = acc.transpose(1, 2).to(torch.bfloat16)
    assert torch.equal(out, expected)

    # fp64 input still accumulates in fp64 (no fp32 downcast).
    x64 = x.double()
    out64 = fused_ops._eot_dw_conv1d_fwd_ref(x64, bm, w.double(), b.double(), K)
    assert out64.dtype == torch.float64


# ===========================================================================
# P2-35/36: triton_attn explicit delta/g_cache strides + fp32 dbias
# ===========================================================================


def test_p2_35_36_attn_strides_and_fp32_dbias():
    src = _src("triton_attn.py")
    tree = ast.parse(src)
    for kname in ("_gqa_gated_attn_bwd_dkdv_kernel", "_gqa_gated_attn_bwd_dq_kernel"):
        fn = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == kname
        )
        args = [a.arg for a in fn.args.args]
        assert "stride_db" in args and "stride_dh" in args, f"{kname} missing delta strides"
        body = ast.unparse(fn)
        assert "DELTA_ptr + b * stride_db + h * stride_dh" in body
        assert "G_CACHE_ptr + b * stride_db + h * stride_dh" in body
    # Launches pass explicit delta strides after lse strides.
    assert src.count("delta.stride(0),\n                delta.stride(1),") >= 2
    # dbias accumulates an fp32 dlogit buffer when bias grad is needed.
    assert "dl_buf_dtype = (" in src
    assert "if (has_gate and needs_dbias and has_bias)" in src
    assert "torch.float32" in src

    # CPU fallback bwd op returns finite, correctly-shaped outputs.
    torch.manual_seed(36)
    B, H_q, H_kv, T, D = 1, 4, 2, 6, 8
    q = torch.randn(B, H_q, T, D, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16, requires_grad=True)
    gl = torch.randn(B, T, H_q, dtype=torch.bfloat16, requires_grad=True)
    gb = torch.randn(H_q, dtype=torch.bfloat16, requires_grad=True)
    y = triton_attn.triton_gqa_gated_attn(
        q, k, v, gl, gb, is_causal=True, return_bt_hd=True
    )
    dy = torch.randn_like(y)
    y.backward(dy)
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert gl.grad is not None and gb.grad is not None
    assert gb.grad.dtype == gb.dtype


# ===========================================================================
# r2 fixes: P1-1 + P2-1..P2-8 (Branch A fix/w2-r2-kernels-attn)
# ===========================================================================


def test_p1_1_triton_attn_bwd_ungated_none_gate_logits(monkeypatch):
    """P1-1: ungated backward must not evaluate `gate_logits.dtype` when it is None."""
    # No Triton on the CPU host: only the pre-launch dtype/stride setup runs (B=0 skips launches).
    with patch.object(triton_attn, "_triton_attn_eligible", lambda *a, **k: True):
        with patch.object(
            triton_attn,
            "triton",
            SimpleNamespace(
                next_power_of_2=lambda n: 1 << max(0, int(n - 1).bit_length()),
                cdiv=lambda a, b: (int(a) + int(b) - 1) // int(b),
            ),
        ):
            B, H_q, H_kv, T, D = 0, 4, 2, 2, 8
            q = torch.randn(B, H_q, T, D, dtype=torch.bfloat16)
            k = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
            v = torch.randn(B, H_kv, T, D, dtype=torch.bfloat16)
            y = torch.randn(B, H_q, T, D, dtype=torch.bfloat16)
            dy = torch.randn(B, H_q, T, D, dtype=torch.bfloat16)
            lse = torch.randn(B, H_q, T, dtype=torch.float32)
            dq, dk, dv, dlogit, dbias = triton_attn._triton_gqa_gated_attn_bwd_op(
                dy, q, k, v, y, lse, None, None, True, 0.1, True,
                True, True, True, True, True,
            )
    assert dq.shape == (B, H_q, T, D) and dq.dtype == q.dtype
    assert dk.shape == (B, H_kv, T, D) and dv.shape == (B, H_kv, T, D)
    assert dlogit.numel() == 0 and dbias.numel() == 0

    # CPU reference ungated forward+backward still works end to end.
    torch.manual_seed(11)
    q2 = torch.randn(1, 4, 5, 8, requires_grad=True)
    k2 = torch.randn(1, 2, 5, 8, requires_grad=True)
    v2 = torch.randn(1, 2, 5, 8, requires_grad=True)
    y2 = triton_attn.triton_gqa_gated_attn(q2, k2, v2, None, None, is_causal=True)
    y2.sum().backward()
    assert q2.grad is not None and k2.grad is not None and v2.grad is not None
    assert torch.isfinite(q2.grad).all() and torch.isfinite(k2.grad).all()


def test_p2_8_triton_attn_shape_dtype_and_gate_bias_validation():
    """P2-8: validate GQA divisibility, D/T/B/dtype match, and gate-bias-only edge case."""
    q = torch.randn(1, 4, 5, 8)
    k = torch.randn(1, 2, 5, 8)
    v = torch.randn(1, 2, 5, 8)
    gl = torch.randn(1, 5, 4)
    gb = torch.randn(4)

    with pytest.raises(ValueError, match="divisible"):
        triton_attn.triton_gqa_gated_attn(
            q, torch.randn(1, 3, 5, 8), torch.randn(1, 3, 5, 8), gl, gb
        )
    with pytest.raises(ValueError, match="head_dim"):
        triton_attn.triton_gqa_gated_attn(q, torch.randn(1, 2, 5, 16), torch.randn(1, 2, 5, 16), gl, gb)
    with pytest.raises(ValueError, match="dtype"):
        triton_attn.triton_gqa_gated_attn(
            q, k.to(torch.bfloat16), v.to(torch.bfloat16), gl, gb
        )
    with pytest.raises(ValueError, match="gate_bias requires gate_logits"):
        triton_attn.triton_gqa_gated_attn(q, k, v, None, gb)
    with pytest.raises(ValueError, match="gate_logits shape"):
        triton_attn.triton_gqa_gated_attn(q, k, v, torch.randn(1, 4, 4), gb)
    # Inner custom op validates too (not only the public wrapper).
    with pytest.raises(ValueError, match="divisible"):
        triton_attn._triton_gqa_gated_attn_fwd_op(
            q, torch.randn(1, 3, 5, 8), torch.randn(1, 3, 5, 8), gl, gb,
            True, 0.1, True,
        )


def test_p2_1_persistent_dw_acc_optimizer_hook_and_contract():
    """P2-1: optimizer hook syncs/zeros persistent accumulator; sync consumes; un-zeroed step fails closed."""
    torch.manual_seed(201)
    xs = [torch.randn(8, 32) for _ in range(2)]
    dys = [torch.randn(8, 32) for _ in range(2)]

    lin_ref = nn.Linear(32, 32, bias=False)
    lin = nn.Linear(32, 32, bias=False)
    lin.load_state_dict(lin_ref.state_dict())
    mod = fp8_utils.NativeCachedFP8Linear.from_linear(lin, persistent_dw_acc=True)

    opt_ref = torch.optim.SGD(lin_ref.parameters(), lr=0.5)
    opt = torch.optim.SGD(mod.parameters(), lr=0.5)
    handle = fp8_utils.register_fp8_optimizer_hook(opt, mod)
    try:
        for x, dy in zip(xs, dys):
            (lin_ref(x) * dy).sum().backward()
            opt_ref.step()
            opt_ref.zero_grad()

            (mod(x) * dy).sum().backward()
            assert mod.weight.grad is None, "persistent_dw_acc defers weight.grad until pre-step sync"
            opt.step()
            assert mod.weight.grad is not None
            assert torch.isfinite(mod.weight.grad).all()
            assert mod._dw_acc.abs().max().item() == 0.0, "post-step hook must zero accumulator"
            opt.zero_grad()
        torch.testing.assert_close(mod.weight, lin_ref.weight, atol=1e-5, rtol=1e-5)
    finally:
        handle.remove()

    # Manual sync consumes the accumulator; module.zero_grad clears both grad and accumulator.
    lin2 = nn.Linear(32, 32, bias=False)
    mod2 = fp8_utils.NativeCachedFP8Linear.from_linear(lin2, persistent_dw_acc=True)
    x, dy = torch.randn(8, 32), torch.randn(8, 32)
    (mod2(x) * dy).sum().backward()
    acc = mod2._dw_acc.clone()
    assert acc.abs().sum().item() > 0.0
    assert fp8_utils.sync_fp8_dw_grads(mod2) == 1
    assert mod2._dw_acc.abs().max().item() == 0.0
    assert mod2.weight.grad is not None
    torch.testing.assert_close(mod2.weight.grad, acc.to(mod2.weight.dtype), atol=1e-6, rtol=1e-5)
    mod2.zero_grad()
    assert mod2.weight.grad is None and mod2._dw_acc.abs().max().item() == 0.0

    # Un-zeroed accumulator + non-None weight.grad (optimizer.zero_grad(set_to_none=False)) fails closed.
    lin3 = nn.Linear(32, 32, bias=False)
    mod3 = fp8_utils.NativeCachedFP8Linear.from_linear(lin3, persistent_dw_acc=True)
    (mod3(x) * dy).sum().backward()
    mod3.weight.grad = torch.zeros_like(mod3.weight)
    with pytest.raises(RuntimeError, match="pending _dw_acc"):
        (mod3(x) * dy).sum().backward()


def test_p2_2_powlu_m3_fp8_ste_divide_by_scale():
    """P2-2: out_q/out_scale STE must divide by out_scale (not multiply)."""
    torch.manual_seed(202)
    gu = torch.randn(2, 8, 128, dtype=torch.float32)

    g_ref = gu.clone().requires_grad_(True)
    out_ref = fused_ops._powlu_m3_fwd_ref(g_ref)
    _, _, out_scale = fused_ops.fused_powlu_m3(gu, return_fp8=True)
    inv_scale = 1.0 / out_scale.float().clamp(min=fused_ops._FP8_MIN_SCALE)

    # out_q-only loss sum(out_q) -> STE dy_eff = 1/out_scale per row.
    g_q = gu.clone().requires_grad_(True)
    _, out_q, out_scale = fused_ops.fused_powlu_m3(g_q, return_fp8=True)
    out_q.float().sum().backward()
    assert g_q.grad is not None and torch.isfinite(g_q.grad).all()
    g_ref_q = gu.clone().requires_grad_(True)
    fused_ops._powlu_m3_fwd_ref(g_ref_q).backward(inv_scale.expand_as(out_ref))
    torch.testing.assert_close(g_q.grad, g_ref_q.grad, atol=1e-5, rtol=1e-4)

    # mixed out + out_q loss: 0.75*sum(out) + 1.25*sum(out_q) -> dy_eff = 0.75 + 1.25/out_scale.
    # (coefficients are exact in E4M3 so the float8 `out_q` gradient is not rounded.)
    g_m = gu.clone().requires_grad_(True)
    out_m, q_m, _ = fused_ops.fused_powlu_m3(g_m, return_fp8=True)
    (0.75 * out_m.sum() + 1.25 * q_m.float().sum()).backward()
    g_ref_m = gu.clone().requires_grad_(True)
    dy_m = 0.75 + 1.25 * inv_scale
    fused_ops._powlu_m3_fwd_ref(g_ref_m).backward(dy_m.expand_as(out_ref))
    torch.testing.assert_close(g_m.grad, g_ref_m.grad, atol=1e-5, rtol=1e-4)

    # out-only backward (dy=1) remains the control.
    g_out = gu.clone().requires_grad_(True)
    fused_ops.fused_powlu_m3(g_out).sum().backward()
    g_ref_out = gu.clone().requires_grad_(True)
    fused_ops._powlu_m3_fwd_ref(g_ref_out).sum().backward()
    torch.testing.assert_close(g_out.grad, g_ref_out.grad, atol=1e-6, rtol=1e-5)


def test_p2_3_norm_canon_k4_out_q_only_and_mixed_grads():
    """P2-3: out_q consumer contributes `_gq / out_scale` into u/z/weight grads."""
    torch.manual_seed(203)
    B, T, D = 2, 7, 64
    u0 = torch.randn(B, T, D, dtype=torch.float32)
    z0 = torch.randn(B, T, D, dtype=torch.float32)
    nw0 = torch.randn(D, dtype=torch.float32)
    cw0 = torch.randn(D, 4, dtype=torch.float32)
    cb0 = torch.randn(D, dtype=torch.float32)
    bm = fused_ops.build_eot_tap_bitmask(torch.zeros(B, T, dtype=torch.bool), 4)

    def _run(loss_mode):
        u = u0.clone().requires_grad_(True)
        z = z0.clone().requires_grad_(True)
        nw = nw0.clone().requires_grad_(True)
        cw = cw0.clone().requires_grad_(True)
        cb = cb0.clone().requires_grad_(True)
        out, _h, out_q, out_scale = fused_ops.fused_norm_canon_k4(
            u, z, nw, cw, cb, bm, use_olt=True, add_residual=True, return_fp8=True
        )
        if loss_mode == "out":
            out.sum().backward()
        elif loss_mode == "q_raw":
            out_q.float().sum().backward()
        elif loss_mode == "mixed":
            (0.75 * out.sum() + 1.25 * out_q.float().sum()).backward()
        return (u.grad, z.grad, nw.grad, cw.grad, cb.grad), out_scale.detach()

    _, scale_raw = _run("out")
    inv_scale = 1.0 / scale_raw.float().clamp(min=fused_ops._FP8_MIN_SCALE)

    # out_q-only loss sum(out_q): expected dy_eff = 1/out_scale against the differentiable ref.
    g_raw, _ = _run("q_raw")
    for g in g_raw:
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0
    u_r = u0.clone().requires_grad_(True)
    z_r = z0.clone().requires_grad_(True)
    nw_r = nw0.clone().requires_grad_(True)
    cw_r = cw0.clone().requires_grad_(True)
    cb_r = cb0.clone().requires_grad_(True)
    out_ref = fused_ops._norm_canon_k4_fwd_ref(
        u_r, z_r, torch.empty((0,), dtype=u0.dtype), nw_r, cw_r, cb_r, bm,
        1e-6, 1e-6, 1e-6, True, False, True, True, True,
    )[0]
    out_ref.backward(inv_scale.expand_as(out_ref))
    torch.testing.assert_close(u_r.grad, g_raw[0], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(z_r.grad, g_raw[1], atol=2e-5, rtol=1e-4)

    # mixed out + out_q loss: dy_eff = 0.75 + 1.25/out_scale (E4M3-exact coefficients).
    g_mix, _ = _run("mixed")
    u_m = u0.clone().requires_grad_(True)
    z_m = z0.clone().requires_grad_(True)
    nw_m = nw0.clone().requires_grad_(True)
    cw_m = cw0.clone().requires_grad_(True)
    cb_m = cb0.clone().requires_grad_(True)
    out_ref_m = fused_ops._norm_canon_k4_fwd_ref(
        u_m, z_m, torch.empty((0,), dtype=u0.dtype), nw_m, cw_m, cb_m, bm,
        1e-6, 1e-6, 1e-6, True, False, True, True, True,
    )[0]
    out_ref_m.backward((0.75 + 1.25 * inv_scale).expand_as(out_ref_m))
    torch.testing.assert_close(u_m.grad, g_mix[0], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(z_m.grad, g_mix[1], atol=2e-5, rtol=1e-4)


def test_p2_4_powlu_m3_fp8_cc_guard_and_cpu_parity():
    """P2-4: `_fused_powlu_m3_fp8_fwd_op` guards fp8e4nv codegen behind cc >= (8, 9)."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_fused_powlu_m3_fp8_fwd_op"
    )
    body = ast.unparse(fn)
    assert "_cuda_cc_at_least" in body and "(8, 9)" in body

    torch.manual_seed(204)
    gu = torch.randn(2, 8, 64)
    out_a = fused_ops.fused_powlu_m3(gu)
    out_b, out_q, out_scale = fused_ops.fused_powlu_m3(gu, return_fp8=True)
    torch.testing.assert_close(out_b, out_a, atol=0.0, rtol=0.0)
    ref_q, ref_scale = fused_ops._quantize_rowwise_e4m3_ref(out_a)
    assert torch.equal(out_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out_scale, ref_scale)


def test_p2_5_powlu_mlp_skips_discarded_act_gate_up_grads():
    """P2-5: production fused_powlu_mlp discards aux outputs; no redundant zero-grad powlu bwd."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    setup = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_fused_powlu_mlp_setup_context"
    )
    assert "ctx.set_materialize_grads(False)" in ast.unparse(setup)

    torch.manual_seed(205)
    x = torch.randn(2, 4, 16, requires_grad=True)
    wgu = torch.randn(32, 16, requires_grad=True)
    wd = torch.randn(8, 16, requires_grad=True)
    calls = []
    orig = fused_ops._fused_powlu_m3_bwd_op

    def _spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    with patch.object(fused_ops, "_fused_powlu_m3_bwd_op", side_effect=_spy):
        out = fused_ops.fused_powlu_mlp(x, wgu, wd)
        out.sum().backward()
    assert calls == [], "discarded act/gate_up grads must not invoke powlu_m3 bwd"
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0
    assert wgu.grad is not None and wd.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(wd.grad).all()


def test_p2_6_fp64_guards_nan_propagation_and_sm86_direct_quant(monkeypatch):
    """P2-6 + sm_86 direct-call guard: fp64 routes to exact torch path; NaN amax propagates."""
    fused_src = _src("fused_ops.py")
    fused_tree = ast.parse(fused_src)
    for name in (
        "_eot_dw_conv1d_fwd_op",
        "_eot_dw_conv1d_bwd_op",
        "_norm_canon_k4_fwd_op",
        "_norm_canon_k4_bwd_op",
        "_fused_powlu_m3_fp8_fwd_op",
    ):
        fn = next(
            n for n in ast.walk(fused_tree)
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        assert "torch.float64" in ast.unparse(fn), f"{name} missing fp64 guard"

    fp8_src = _src("fp8_utils.py")
    fp8_tree = ast.parse(fp8_src)
    assert "def _tl_nan_amax(" in fp8_src
    assert fp8_src.count("_tl_nan_amax(") >= 6
    assert fp8_src.count("tl.max(tl.abs") == 1, "all loads must use NaN-propagating amax helper"
    for name in (
        "_quantize_rowwise_e4m3_cuda",
        "_transpose_quantize_rowwise_e4m3_cuda",
        "_quantize_mxfp8_1x32_cuda",
        "_transpose_quantize_mxfp8_1x32_cuda",
        "_quantize_rowwise_e4m3",
        "_transpose_quantize_rowwise_e4m3",
        "_quantize_mxfp8_1x32",
        "_transpose_quantize_mxfp8_1x32",
    ):
        fn = next(
            n for n in ast.walk(fp8_tree)
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        body = ast.unparse(fn)
        assert "torch.float64" in body and "_triton_fp8_supported" in body, name

    # fp64 CPU path keeps fp64 scale precision instead of silently downcasting to fp32.
    big = torch.tensor([[1e40, -1e40, 0.0, 0.0]], dtype=torch.float64)
    q64, s64 = fp8_utils._quantize_rowwise_e4m3(big)
    assert s64.dtype == torch.float32 and torch.isfinite(s64).all()
    assert q64.float()[0, 0].item() == 448.0 and q64.float()[0, 1].item() == -448.0
    q64c, s64c = fp8_utils._quantize_rowwise_e4m3_cuda(big)
    assert torch.equal(q64c.view(torch.uint8), q64.view(torch.uint8))
    assert torch.equal(s64c, s64)

    # Direct *_cuda calls on an unsupported device (simulated cc < 8.9) fall back cleanly.
    monkeypatch.setattr(fp8_utils, "_triton_fp8_supported", lambda dev: False)
    x32 = torch.randn(4, 64)
    q_r, s_r = fp8_utils._quantize_rowwise_e4m3_cuda(x32)
    q_r_ref, s_r_ref = fp8_utils._quantize_rowwise_e4m3_cpu(x32)
    assert torch.equal(q_r.view(torch.uint8), q_r_ref.view(torch.uint8))
    assert torch.equal(s_r, s_r_ref)
    qt, st = fp8_utils._transpose_quantize_rowwise_e4m3_cuda(x32)
    qt_ref, st_ref = fp8_utils._transpose_quantize_rowwise_e4m3_cpu(x32)
    assert torch.equal(qt.view(torch.uint8), qt_ref.view(torch.uint8))
    assert torch.equal(st, st_ref)
    x32m = torch.randn(32, 64)
    qm, sm = fp8_utils._quantize_mxfp8_1x32_cuda(x32m)
    qm_ref, sm_ref = fp8_utils._quantize_mxfp8_1x32_cpu(x32m)
    assert torch.equal(qm.view(torch.uint8), qm_ref.view(torch.uint8))
    assert torch.equal(sm, sm_ref)
    qtm, stm = fp8_utils._transpose_quantize_mxfp8_1x32_cuda(x32m)
    qtm_ref, stm_ref = fp8_utils._transpose_quantize_mxfp8_1x32_cpu(x32m)
    assert torch.equal(qtm.view(torch.uint8), qtm_ref.view(torch.uint8))
    assert torch.equal(stm, stm_ref)

    # fp64 norm_canon_k4 forward/backward still works on CPU (reference path).
    torch.manual_seed(206)
    u = torch.randn(1, 3, 32, dtype=torch.float64, requires_grad=True)
    z = torch.randn(1, 3, 32, dtype=torch.float64, requires_grad=True)
    nw = torch.randn(32, dtype=torch.float64, requires_grad=True)
    cw = torch.randn(32, 4, dtype=torch.float64, requires_grad=True)
    cb = torch.randn(32, dtype=torch.float64, requires_grad=True)
    bm = fused_ops.build_eot_tap_bitmask(torch.zeros(1, 3, dtype=torch.bool), 4)
    out64, h64 = fused_ops.fused_norm_canon_k4(
        u, z, nw, cw, cb, bm, use_olt=True, add_residual=True
    )
    assert out64.dtype == torch.float64 and h64.dtype == torch.float64
    (out64.sum() + h64.sum()).backward()
    assert u.grad is not None and u.grad.dtype == torch.float64
    assert torch.isfinite(u.grad).all() and u.grad.abs().sum().item() > 0.0
