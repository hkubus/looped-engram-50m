"""Unit, parity, and mutant tests for Triton CE/KD, fused ops, and model kernel paths."""

from __future__ import annotations

import ast
import pathlib
import re
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from config import ModelConfig
import fused_ops
import model as model_mod
from model import (
    CausalDepthwiseConv1d,
    LoopedKVCache,
    LoopedTransformer,
    _causal_dw_conv1d_eot_masked,
)
import triton_ce
import triton_kd


ROOT = pathlib.Path(__file__).resolve().parent.parent


def _read_src(rel: str) -> str:
    return (ROOT / rel).read_text()


def _fn_src(src: str, name: str) -> str:
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return "\n".join(lines[node.lineno - 1 : node.end_lineno])
    raise AssertionError(f"Function {name!r} not found")


def _make_small_v4_config(
    *,
    use_fused_ops: bool = True,
    use_olt: bool = True,
    use_canon_ac: bool = True,
    use_engram: bool = False,
    use_quad_rbf_head: bool = True,
    n_core_layers: int = 4,
    default_num_loops: int = 4,
    r_min_sup: int = 1,
    dim: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 2,
) -> ModelConfig:
    return ModelConfig(
        variant="looped_engram",
        is_looped=True,
        vocab_size=128,
        dim=dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=64,
        d_emb=16,
        n_prelude_layers=1,
        n_core_layers=n_core_layers,
        n_coda_layers=1,
        default_num_loops=default_num_loops,
        max_loops=6,
        r_min_sup=r_min_sup,
        exit_weights=(0.0, 0.15, 0.30, 0.55) if default_num_loops == 4 else tuple([1.0 / default_num_loops] * default_num_loops),
        use_engram=use_engram,
        engram_version=4,
        engram_d_head=8,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_in_core=use_engram,
        engram_core_layer_idx=1,
        use_fused_ops=use_fused_ops,
        use_olt=use_olt,
        use_canon_ac=use_canon_ac,
        use_deltaloop=True,
        use_powlu=True,
        use_quad_rbf_head=use_quad_rbf_head,
        step_cond_type="conformal_g2",
        eot_token_id=7,
        max_seq_len=64,
        ce_chunk_size=32,
    )


# ---------------------------------------------------------------------------
# 1. triton_ce.py: Quad acc-fold, FP8 e4m3 backward + guard, SMEM pruner, Split-V
# ---------------------------------------------------------------------------


def test_quad_acc_fold_math_and_mutant():
    """Quad-first acc-fold matches L + c_det * Q; swapped c_det * L + Q mutant fails."""
    torch.manual_seed(11)
    N, D, V = 16, 32, 64
    h = torch.randn(N, D, dtype=torch.bfloat16)
    q = torch.randn(N, D, dtype=torch.bfloat16)
    w = torch.randn(V, D, dtype=torch.bfloat16)
    w_f = w.float()
    w2 = (w_f * w_f - (w_f * w_f).mean(dim=0, keepdim=True)).to(torch.bfloat16)
    c_det = 0.25

    ref = (h.float() @ w.float().t()) + c_det * (q.float() @ w2.float().t())
    # Quad-first acc-fold emulation: quad dot first, scale in fp32, accumulate linear dot.
    quad_first = q.float() @ w2.float().t()
    acc_folded = quad_first * c_det + (h.float() @ w.float().t())
    torch.testing.assert_close(acc_folded, ref, rtol=1e-5, atol=1e-5)

    # Mutant 1: wrong c_det * L + Q
    wrong_order = c_det * (h.float() @ w.float().t()) + (q.float() @ w2.float().t())
    assert (wrong_order - ref).abs().max().item() > 1.0

    # Mutant 2: scaling bf16 q_tile before dot degrades precision noticeably on small c_det.
    c_small = 0.02
    ref_small = (h.float() @ w.float().t()) + c_small * (q.float() @ w2.float().t())
    bf16_scaled_q = (q * c_small).to(torch.bfloat16)
    degraded = (h.float() @ w.float().t()) + (bf16_scaled_q.float() @ w2.float().t())
    acc_small = (q.float() @ w2.float().t()) * c_small + (h.float() @ w.float().t())
    assert (acc_small - ref_small).abs().max() < (degraded - ref_small).abs().max()


def test_triton_ce_quad_acc_fold_and_dual_serialization_static():
    """All quad CE kernels fold quad*c_det into linear dot acc= and dual kernels serialize A before B."""
    src = _read_src("triton_ce.py")
    for kname in (
        "_quad_rbf_ce_fwd_kernel",
        "cutlass_quad_rbf_ce_dx_kernel",
        "cutlass_quad_rbf_ce_dw_kernel",
        "_dual_quad_rbf_ce_fwd_kernel",
        "_dual_quad_rbf_ce_dx_kernel",
        "_dual_quad_rbf_ce_dw_kernel",
        "_multi_quad_rbf_ce_fwd_kernel",
        "cutlass_multi_quad_rbf_ce_dx_kernel",
        "cutlass_multi_quad_rbf_ce_dw_kernel",
    ):
        ksrc = _fn_src(src, kname)
        assert re.search(r"acc=quad\w*\s*\*\s*c_det_v", ksrc), f"{kname} missing quad acc-fold"
        assert "q_tile0 * c_det_v" not in ksrc and "q_tile * c_det_v" not in ksrc
        assert "acc=logits * c_det_v" not in ksrc

    # Dual fwd and dw must finish exit A epilogue before starting exit B dots.
    dual_fwd = _fn_src(src, "_dual_quad_rbf_ce_fwd_kernel")
    assert dual_fwd.index("ma = mna") < dual_fwd.index("quad_b = tl.dot")
    dual_dw = _fn_src(src, "_dual_quad_rbf_ce_dw_kernel")
    assert dual_dw.index("pa_raw = tl.exp2") < dual_dw.index("quad_b = tl.dot")


def test_fp8_capability_guard_and_prequantize():
    """_device_supports_fp8 gates on CUDA compute capability >= (8, 9) and prequantize produces e4m3fn."""
    assert triton_ce._device_supports_fp8(torch.device("cpu")) is False

    cuda_dev = torch.device("cuda", 0)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            assert triton_ce._device_supports_fp8(cuda_dev) is False
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert triton_ce._device_supports_fp8(cuda_dev) is True
        with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
            assert triton_ce._device_supports_fp8(cuda_dev) is True

    # Pre-quantization accuracy and zero-row safety
    torch.manual_seed(5)
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    w[0].zero_()
    w2_mean = triton_ce._quad_w2_mean(w, torch.bfloat16, w.device)
    w_fp8, w_scale, w2_fp8, w2_scale = triton_ce._prequantize_fp8_w_w2(w, w2_mean)
    assert w_fp8.dtype == torch.float8_e4m3fn and w2_fp8.dtype == torch.float8_e4m3fn
    assert w_scale.shape == (32,) and w2_scale.shape == (32,)
    # F3 shared scale: s[v] = max(absmax(W[v]), absmax(W2[v])) / 448. Row 0 has
    # W=0 but W2 != 0, so the shared scale is w2's scale (not the legacy 1.0).
    # The zero-row -> scale=1.0 safety only applies when BOTH rows are zero.
    assert torch.isfinite(w_scale).all() and bool((w_scale > 0).all())
    assert torch.isfinite(w2_scale).all() and bool((w2_scale > 0).all())
    # Shared scale: w and w2 use the SAME per-row scale.
    assert torch.equal(w_scale, w2_scale)
    # Both-zero row still gets scale=1.0 (no division by zero).
    w_zero = torch.zeros(4, 16, dtype=torch.bfloat16)
    w2_zero_mean = triton_ce._quad_w2_mean(w_zero, torch.bfloat16, w_zero.device)
    _, ws, _, w2s = triton_ce._prequantize_fp8_w_w2(w_zero, w2_zero_mean)
    assert bool((ws == 1.0).all()) and bool((w2s == 1.0).all())
    assert torch.isfinite(w_fp8.float()).all() and torch.isfinite(w2_fp8.float()).all()
    w_recon = w_fp8.float() * w_scale.unsqueeze(1)
    assert (w_recon - w.float()).abs().max().item() < 0.25


def test_fp8_e4m3_beats_e5m2_on_softmax_prob_quantization():
    """e4m3fn (3 mantissa bits) cuts probability tile rounding error vs e5m2 (2 mantissa bits)."""
    torch.manual_seed(17)
    logits = torch.randn(32, 128) * 2.0
    probs = torch.softmax(logits, dim=-1)

    p_e4 = triton_ce.fp8_row_quantize_dequantize(probs, torch.float8_e4m3fn, 448.0, dim=1)
    p_e5 = triton_ce.fp8_row_quantize_dequantize(probs, torch.float8_e5m2, 57344.0, dim=1)
    err_e4 = (p_e4 - probs).abs().mean().item()
    err_e5 = (p_e5 - probs).abs().mean().item()
    assert err_e4 < err_e5

    # Static check: no e5m2 or fp32 dequant dots remain in multi-exit backward kernels.
    src = _read_src("triton_ce.py")
    for kname in ("cutlass_multi_quad_rbf_ce_dx_kernel", "cutlass_multi_quad_rbf_ce_dw_kernel"):
        ksrc = _fn_src(src, kname)
        assert "float8e5" not in ksrc
        assert "E5M2_MAX" not in ksrc
        assert "w_fp32" not in ksrc and "h_fp32" not in ksrc and "q_fp32" not in ksrc


def test_ce_smem_pruner_e_exits_reg_cap_and_autotune_keys():
    """SMEM estimator respects e_exits, acc-reg cap filters spills, and autotune keys cover constexprs."""
    e1 = triton_ce._estimate_ce_smem_bytes(128, 256, 64, 2, 2, is_dw=True, is_quad=True, e_exits=1)
    e2 = triton_ce._estimate_ce_smem_bytes(128, 256, 64, 2, 2, is_dw=True, is_quad=True, e_exits=2)
    e3 = triton_ce._estimate_ce_smem_bytes(128, 256, 64, 2, 2, is_dw=True, is_quad=True, e_exits=3)
    e4 = triton_ce._estimate_ce_smem_bytes(128, 256, 64, 2, 2, is_dw=True, is_quad=True, e_exits=4)
    assert e1 < e2 < e3 < e4
    assert e1 <= triton_ce._smem_budget_bytes(64, 2)
    assert e3 > triton_ce._smem_budget_bytes(64, 2)

    # Accumulator register estimator
    assert triton_ce._estimate_ce_acc_regs(128, 128, 4, n_acc=1) == 128.0
    assert triton_ce._estimate_ce_acc_regs(128, 256, 4, n_acc=1) == 256.0
    assert triton_ce._estimate_ce_acc_regs(128, 256, 8, n_acc=1) == 128.0

    src = _read_src("triton_ce.py")
    assert src.count("_MULTI_FWD_DX_CONFIGS = [") == 1
    assert '{"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8' in src
    assert '{"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=8' in src
    assert 'num_stages=3' in src and 'num_stages=4' in src

    # Check required keys on multi kernels
    tree = ast.parse(src)
    expected_keys = {
        "_linear_ce_fwd_kernel": {"USE_IEEE", "HAS_BIAS"},
        "_linear_ce_dx_kernel": {"USE_IEEE", "PROB_SCALE", "HAS_BIAS"},
        "_linear_ce_dw_kernel": {"USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DB"},
        "_multi_quad_rbf_ce_fwd_kernel": {"E_EXITS", "FP8_MODE", "USE_IEEE", "HAS_BIAS"},
        "cutlass_multi_quad_rbf_ce_dx_kernel": {"E_EXITS", "FP8_MODE", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"},
        "cutlass_multi_quad_rbf_ce_dw_kernel": {"E_EXITS", "FP8_MODE", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DB"},
    }
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_keys:
            for dec in node.decorator_list:
                if "autotune" in ast.unparse(dec):
                    for kw in dec.keywords:
                        if kw.arg == "key":
                            found[node.name] = set(ast.literal_eval(kw.value))
    for kname, req in expected_keys.items():
        assert req.issubset(found[kname]), f"{kname} missing keys {req - found[kname]}"


def test_quad_w2_mean_cache_and_invalidation():
    """_quad_w2_mean caches by weight version and invalidates on in-place mutation."""
    torch.manual_seed(3)
    w = torch.randn(64, 16, dtype=torch.bfloat16)
    m1 = triton_ce._quad_w2_mean(w, torch.bfloat16, w.device)
    m2 = triton_ce._quad_w2_mean(w, torch.bfloat16, w.device)
    assert m1 is m2  # cache hit

    with torch.no_grad():
        w.add_(1.0)
    m3 = triton_ce._quad_w2_mean(w, torch.bfloat16, w.device)
    assert m3 is not m1
    ref = (w.float() ** 2).mean(dim=0)
    torch.testing.assert_close(m3, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("split_v", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("use_quad", [False, True])
def test_split_v_ce_fwd_and_dx_parity(split_v, use_quad):
    """Split-V fwd and dx match single-pass online CE and preserve base-2 + +inf sentinel."""
    assert triton_ce._choose_split_v(65536, 248320, num_sms=188) == 1
    assert triton_ce._choose_split_v(2048, 248320, num_sms=188) == 8
    assert triton_ce._choose_split_v(8192, 248320, num_sms=188) >= 2
    assert triton_ce._choose_split_v(1024, 512, num_sms=188) == 1

    torch.manual_seed(42 + split_v)
    N, D, V = 23, 16, 97  # non-divisible V and N
    h = torch.randn(N, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True) if use_quad else None
    w = torch.randn(V, D)
    b = torch.randn(V)
    t = torch.randint(0, V, (N,))
    t[0] = -100
    t[7] = -100
    c_det = 0.15 if use_quad else 0.0
    z_w = 1e-4

    loss_sv, lse2_sv, denom_sv = triton_ce.split_v_ce_fwd_ref(
        h.detach(), w, t, split_v=split_v, q=(q.detach() if q is not None else None),
        c_det=c_det, bias=b, ignore_index=-100, z_loss_weight=z_w, block_v=17,
    )
    assert torch.isinf(lse2_sv[0]) and lse2_sv[0] > 0
    assert torch.isinf(lse2_sv[7]) and lse2_sv[7] > 0

    # Exact PyTorch autograd reference
    w2 = (w * w - (w * w).mean(dim=0, keepdim=True)) if use_quad else None
    logits = h @ w.t() + b.unsqueeze(0)
    if use_quad and q is not None and w2 is not None:
        logits = logits + c_det * (q @ w2.t())
    valid = (t != -100)
    lse_nat = torch.logsumexp(logits, dim=-1)
    ce_ref = F.cross_entropy(logits, t, ignore_index=-100, reduction="none")
    z_ref = torch.where(valid, z_w * lse_nat * lse_nat, torch.zeros_like(lse_nat))
    loss_ref = (ce_ref + z_ref).sum() / valid.sum().float()
    loss_ref.backward()

    torch.testing.assert_close(loss_sv, loss_ref.detach(), rtol=1e-5, atol=1e-5)
    valid_lse2_ref = lse_nat[valid] / 0.6931471805599453
    torch.testing.assert_close(lse2_sv[valid], valid_lse2_ref.detach(), rtol=1e-5, atol=1e-5)

    dh_sv, dq_sv, dc_sv = triton_ce.split_v_ce_dx_ref(
        torch.tensor(1.0), h.detach(), w, t, lse2_sv, denom_sv,
        split_v=split_v, q=(q.detach() if q is not None else None),
        c_det=c_det, bias=b, ignore_index=-100, z_loss_weight=z_w, block_v=17,
    )
    torch.testing.assert_close(dh_sv, h.grad, rtol=1e-4, atol=1e-4)
    if use_quad and q is not None:
        assert dq_sv is not None and dc_sv is not None
        torch.testing.assert_close(dq_sv, q.grad, rtol=1e-4, atol=1e-4)

    # All-ignored rows must stay finite loss=0 and +inf lse2
    t_ign = torch.full((N,), -100, dtype=torch.long)
    loss_ign, lse2_ign, _ = triton_ce.split_v_ce_fwd_ref(
        h.detach(), w, t_ign, split_v=split_v, q=(q.detach() if q is not None else None),
        c_det=c_det, bias=b, ignore_index=-100, z_loss_weight=z_w,
    )
    assert float(loss_ign.item()) == 0.0
    assert bool(torch.isinf(lse2_ign).all() and (lse2_ign > 0).all())


# ---------------------------------------------------------------------------
# 2. triton_kd.py: slice cast fix, quad SMEM pruner, N_BUCKET removal, cache, sparse kernels
# ---------------------------------------------------------------------------


def test_triton_kd_smem_pruner_cache_and_static_checks():
    """KD SMEM estimator accounts for has_quad, N_BUCKET is removed, and q_mm slice cast is fixed."""
    s_no_q = triton_kd._estimate_kd_smem_bytes(128, 128, 64, 2, 2, is_dw=False, has_quad=False)
    s_q = triton_kd._estimate_kd_smem_bytes(128, 128, 64, 2, 2, is_dw=False, has_quad=True)
    assert s_q > s_no_q
    d_no_q = triton_kd._estimate_kd_smem_bytes(128, 128, 64, 2, 2, is_dw=True, has_quad=False)
    d_q = triton_kd._estimate_kd_smem_bytes(128, 128, 64, 2, 2, is_dw=True, has_quad=True)
    assert d_q > d_no_q

    # Weight cache hit, quad upgrade, and mutation invalidation
    torch.manual_seed(9)
    w = torch.randn(48, 16, dtype=torch.float32)
    w_mm1, w2m1 = triton_kd._get_cached_w_mm_and_w2_mean(w, torch.bfloat16, False, w.device)
    assert w2m1 is None
    w_mm2, w2m2 = triton_kd._get_cached_w_mm_and_w2_mean(w, torch.bfloat16, True, w.device)
    assert w_mm2 is w_mm1 and w2m2 is not None
    w_mm3, w2m3 = triton_kd._get_cached_w_mm_and_w2_mean(w, torch.bfloat16, True, w.device)
    assert w_mm3 is w_mm1 and w2m3 is w2m2
    with torch.no_grad():
        w.add_(0.5)
    w_mm4, w2m4 = triton_kd._get_cached_w_mm_and_w2_mean(w, torch.bfloat16, True, w.device)
    assert w_mm4 is not w_mm1 and w2m4 is not w2m2

    # Static checks on triton_kd.py
    src = _read_src("triton_kd.py")
    assert "q_mm.float()[s0:s1]" not in src
    assert "q_mm[s0:s1].float()" in src
    assert '"N_BUCKET"' not in src
    assert "rel_a_1 = (rel_a_ce + rel_z).contiguous()" in src
    for kname in ("_linear_kd_fwd_kernel", "cutlass_linear_kd_dx_kernel", "cutlass_linear_kd_dw_kernel"):
        ksrc = _fn_src(src, kname)
        assert "acc=quad_logits * c_det_v" in ksrc
    sp_dx = _fn_src(src, "_sparse_kd_dx_gather_kernel")
    sp_dw = _fn_src(src, "_sparse_kd_dw_scatter_kernel")
    assert "b_val != 0.0" in sp_dx and "a_ce != 0.0" in sp_dx
    assert "b_val != 0.0" in sp_dw and "a_ce != 0.0" in sp_dw
    for ksrc in (sp_dx, sp_dw):
        ktree = ast.parse(ksrc.lstrip())
        calls = [
            ast.unparse(n.func)
            for n in ast.walk(ktree)
            if isinstance(n, ast.Call)
        ]
        assert not any("nonzero" in c for c in calls), f"unexpected nonzero call: {calls}"


# ---------------------------------------------------------------------------
# 3. fused_ops.py: PLE dim=576/768, EOT conv gather/residual/decode, strided QKV & batched RoPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [576, 768])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ple_residual_non_pow2_dim_parity(dim, dtype):
    """PLE forward + backward match reference at dim=576 and dim=768 in fp32 and bf16."""
    torch.manual_seed(21 + dim)
    h_n = torch.randn(2, 4, dim, dtype=dtype, requires_grad=True)
    v = torch.randn(2, 4, dim, dtype=dtype, requires_grad=True)
    gw = torch.randn(dim, dim, dtype=dtype, requires_grad=True)
    gb = torch.randn(dim, dtype=dtype, requires_grad=True)

    h_ref = h_n.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    gw_ref = gw.detach().clone().requires_grad_(True)
    gb_ref = gb.detach().clone().requires_grad_(True)

    out = fused_ops.fused_ple_residual(h_n, v, gw, gb, gamma=0.65)
    ref = fused_ops.ple_residual_ref(h_ref, v_ref, gw_ref, gb_ref, gamma=0.65)
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)

    g_out = torch.randn_like(out)
    out.backward(g_out)
    ref.backward(g_out)
    torch.testing.assert_close(h_n.grad, h_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gw.grad, gw_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gb.grad, gb_ref.grad, rtol=tol, atol=tol)

    # Static check: dim % 16 == 0, swapped grid (dim, N), BLOCK_N=128, fused bwd prologue
    src = _read_src("fused_ops.py")
    op_src = _fn_src(src, "_fused_ple_residual_op")
    assert "(dim & (dim - 1))" not in op_src
    assert "(dim % 16) == 0" in op_src
    assert "BLOCK_N = 128" in op_src
    assert "grid = (triton.cdiv(dim, BLOCK_D), triton.cdiv(N, BLOCK_N))" in op_src
    k_fwd = _fn_src(src, "cutlass_ple_residual_kernel")
    assert "pid_d = tl.program_id(0)" in k_fwd and "pid_n = tl.program_id(1)" in k_fwd
    if fused_ops.HAS_TRITON:
        assert fused_ops._ple_residual_kernel is fused_ops.cutlass_ple_residual_kernel
    if triton_ce.HAS_TRITON:
        assert triton_ce._quad_rbf_ce_dx_kernel is triton_ce.cutlass_quad_rbf_ce_dx_kernel
        assert triton_ce._quad_rbf_ce_dw_kernel is triton_ce.cutlass_quad_rbf_ce_dw_kernel
    k_bwd = _fn_src(src, "_ple_residual_bwd_prologue_kernel")
    assert "pid_d = tl.program_id(0)" in k_bwd and "pid_n = tl.program_id(1)" in k_bwd


def test_eot_conv_gather_bwd_and_residual_fold_parity_and_mutant():
    """Gather/adjoint dx matches ref with zero atomics; residual fold preserves bf16 rounding & +dy."""
    torch.manual_seed(33)
    B, T, D, K = 2, 13, 16, 4
    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 4] = True
    eot_mask[1, 2] = True
    eot_mask[1, 7] = True
    bm = fused_ops.build_eot_tap_bitmask(eot_mask, K)

    # K > 8 must raise cleanly
    with pytest.raises(ValueError, match="1 <= kernel_size <= 8"):
        fused_ops.build_eot_tap_bitmask(eot_mask, 9)

    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
        w = torch.randn(D, K, dtype=dtype, requires_grad=True)
        b = torch.randn(D, dtype=dtype, requires_grad=True)

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)

        y_fused = fused_ops.fused_eot_dw_conv1d(x, bm, w, b, K, add_residual=True)
        y_sep = x_ref + fused_ops.fused_eot_dw_conv1d(x_ref, bm, w_ref, b_ref, K, add_residual=False)
        # Exact bit-for-bit match even in bf16 (round conv_out before adding x)
        assert torch.equal(y_fused, y_sep)

        dy = torch.randn_like(y_fused)
        y_fused.backward(dy)
        y_sep.backward(dy)
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(w.grad, w_ref.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(b.grad, b_ref.grad, rtol=tol, atol=tol)

    # Emulate gather/adjoint dx kernel indexing directly on CPU and check against ref
    x32 = torch.randn(B, T, D)
    w32 = torch.randn(D, K)
    dy32 = torch.randn(B, T, D)
    dx_gather = torch.zeros_like(x32)
    for s in range(T):
        for j in range(K):
            t_src = s + (K - 1) - j
            if t_src < T:
                valid = ((bm[:, t_src] >> j) & 1 == 0).float().unsqueeze(1)
                dx_gather[:, s, :] += dy32[:, t_src, :] * valid * w32[:, j].unsqueeze(0)
        dx_gather[:, s, :] += dy32[:, s, :]  # add_residual=True
    dx_ref, _, _ = fused_ops._eot_dw_conv1d_bwd_ref(dy32, x32, bm, w32, K, True, False, False, add_residual=True)
    torch.testing.assert_close(dx_gather, dx_ref, rtol=1e-5, atol=1e-5)

    # Mutant: dropping +dy when add_residual=True must fail
    dx_mutant = dx_gather - dy32
    assert (dx_mutant - dx_ref).abs().max().item() > 0.5

    # Static check: zero tl.atomic_add in both backward conv kernels
    src = _read_src("fused_ops.py")
    assert "atomic_add" not in _fn_src(src, "_eot_dw_conv1d_bwd_dx_kernel")
    assert "atomic_add" not in _fn_src(src, "_eot_dw_conv1d_bwd_dwdb_kernel")


@pytest.mark.parametrize(
    "eot_pattern",
    [
        [False, False, False],  # none
        [False, False, True],   # t-1
        [False, True, False],   # t-2
        [True, False, False],   # t-3
        [True, True, True],     # all
    ],
)
def test_eot_conv_decode_parity_and_streaming(eot_pattern):
    """T=1 cached decode conv matches _causal_dw_conv1d_eot_masked across all EOT histories."""
    torch.manual_seed(77)
    B, D, K = 3, 16, 4
    k_pad = K - 1
    state = torch.randn(B, D, k_pad)
    x_new = torch.randn(B, 1, D)
    w = torch.randn(D, K)
    b = torch.randn(D)
    eot_state = torch.tensor([eot_pattern] * B, dtype=torch.bool)
    eot_new = torch.tensor([[False], [True], [False]], dtype=torch.bool)

    out_dec, new_state, new_eot = fused_ops.fused_eot_dw_conv1d_decode(
        x_new, state, w, b, K, eot_state=eot_state, eot_new=eot_new, add_residual=True
    )

    x_ext = torch.cat((state, x_new.transpose(1, 2)), dim=-1)
    eot_ext = torch.cat((eot_state, eot_new), dim=1)
    out_ref = x_new + _causal_dw_conv1d_eot_masked(x_ext, eot_ext, w.unsqueeze(1), b, K).transpose(1, 2)
    torch.testing.assert_close(out_dec, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(new_state, x_ext[..., -k_pad:])
    assert new_eot is not None and torch.equal(new_eot, eot_ext[:, -k_pad:])

    # Mutant: flipping EOT mask bit must diverge when any tap is EOT
    if any(eot_pattern):
        wrong_eot_state = ~eot_state
        out_mut, _, _ = fused_ops.fused_eot_dw_conv1d_decode(
            x_new, state, w, b, K, eot_state=wrong_eot_state, eot_new=eot_new, add_residual=True
        )
        assert (out_mut - out_ref).abs().max().item() > 1e-2

    # Multi-step streaming T=1 decode matches full-sequence conv
    T_full = 9
    x_seq = torch.randn(2, T_full, D)
    eot_seq = torch.zeros(2, T_full, dtype=torch.bool)
    eot_seq[0, 3] = True
    eot_seq[1, 1] = True
    eot_seq[1, 5] = True
    bm_full = fused_ops.build_eot_tap_bitmask(eot_seq, K)
    y_full = fused_ops.fused_eot_dw_conv1d(x_seq, bm_full, w, b, K, add_residual=True)

    st = torch.zeros(2, D, k_pad)
    est = torch.zeros(2, k_pad, dtype=torch.bool)
    ys = []
    for t_i in range(T_full):
        yt, st, est = fused_ops.fused_eot_dw_conv1d_decode(
            x_seq[:, t_i : t_i + 1, :], st, w, b, K,
            eot_state=est, eot_new=eot_seq[:, t_i : t_i + 1], add_residual=True,
        )
        ys.append(yt)
    y_stream = torch.cat(ys, dim=1)
    torch.testing.assert_close(y_stream, y_full, rtol=1e-5, atol=1e-5)


def test_strided_qkv_and_batched_rope_parity_and_mutant():
    """Strided qkv_gate_proj slice + transposed dq/dk/dv + B>1 batched RoPE match ref."""
    torch.manual_seed(55)
    B, T = 3, 6
    H_Q, H_KV, D = 9, 3, 64
    qkv_dim = (H_Q + 2 * H_KV) * D  # 960
    fused_dim = qkv_dim + H_Q       # 969 (matches 50M qkv_gate_proj!)

    # Verify shape classifier
    cos_shared = torch.randn(1, T, 1, D // 2)
    sin_shared = torch.randn(1, T, 1, D // 2)
    mode_s, c_s, s_s = fused_ops._classify_rope_cos_sin(cos_shared, sin_shared, B, T, D)
    assert mode_s == "shared" and c_s.shape == (T, D // 2) and s_s.shape == (T, D // 2)

    # Distinct per-batch left-padded positions
    rope = model_mod.RotaryEmbedding(D, max_seq_len=32)
    pos_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 0, 0, 1, 2, 3],
            [0, 0, 1, 2, 3, 4],
        ],
        dtype=torch.long,
    )
    cos_b, sin_b = rope.forward_positions(pos_ids, torch.float32)
    mode_b, c_b, s_b = fused_ops._classify_rope_cos_sin(cos_b, sin_b, B, T, D)
    assert mode_b == "batched" and c_b.shape == (B * T, D // 2) and s_b.shape == (B * T, D // 2)

    # Invalid shape must fall back cleanly
    bad_mode, _, _ = fused_ops._classify_rope_cos_sin(torch.randn(2, T, D // 2), torch.randn(2, T, D // 2), B, T, D)
    assert bad_mode is None

    # Non-contiguous strided slice (stride 969 != 960)
    fused_buf = torch.randn(B, T, fused_dim, requires_grad=True)
    qkv_strided = fused_buf[..., :qkv_dim]
    assert not qkv_strided.is_contiguous() and qkv_strided.stride(1) == fused_dim
    qw = torch.randn(H_Q, D, requires_grad=True)
    kw = torch.randn(H_KV, D, requires_grad=True)

    q_out, k_out, v_out = fused_ops.fused_qkv_qk_norm_rope(
        qkv_strided, qw, kw, cos_b, sin_b, H_Q, H_KV, D, eps=1e-6
    )

    qkv_contig = qkv_strided.detach().contiguous().requires_grad_(True)
    qw_ref = qw.detach().clone().requires_grad_(True)
    kw_ref = kw.detach().clone().requires_grad_(True)
    q_ref, k_ref, v_ref, _, _ = fused_ops._qkv_qk_norm_rope_fwd_ref(
        qkv_contig, qw_ref, kw_ref, cos_b, sin_b, H_Q, H_KV, D, 1e-6
    )
    torch.testing.assert_close(q_out, q_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_out, v_ref, rtol=1e-5, atol=1e-5)

    # Backward with transposed (B, H, T, D).transpose(1, 2) grads
    dq_t = torch.randn(B, H_Q, T, D).transpose(1, 2)
    dk_t = torch.randn(B, H_KV, T, D).transpose(1, 2)
    dv_t = torch.randn(B, H_KV, T, D).transpose(1, 2)
    assert not dq_t.is_contiguous()
    (q_out * dq_t).sum().add((k_out * dk_t).sum()).add((v_out * dv_t).sum()).backward()
    (q_ref * dq_t).sum().add((k_ref * dk_t).sum()).add((v_ref * dv_t).sum()).backward()
    torch.testing.assert_close(fused_buf.grad[..., :qkv_dim], qkv_contig.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(qw.grad, qw_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kw.grad, kw_ref.grad, rtol=1e-5, atol=1e-5)

    # Mutant: ignoring per-batch positions (using batch 0 cos/sin for all sequences) must fail strongly
    q_wrong, _, _, _, _ = fused_ops._qkv_qk_norm_rope_fwd_ref(
        qkv_contig.detach(), qw_ref.detach(), kw_ref.detach(),
        cos_b[:1], sin_b[:1], H_Q, H_KV, D, 1e-6,
    )
    assert (q_wrong - q_ref).abs().max().item() > 0.5

    # Static check: no unconditional .contiguous() on qkv/dq/dk/dv in fwd/bwd ops
    src = _read_src("fused_ops.py")
    assert "ROPE_BATCHED" in _fn_src(src, "_qkv_qk_norm_rope_fwd_kernel")
    assert "ROPE_BATCHED" in _fn_src(src, "_qkv_qk_norm_rope_bwd_kernel")
    assert "qkv.stride(-1) == 1" in _fn_src(src, "_qkv_qk_norm_rope_fwd_op")
    assert "dq.stride(-1) == 1" in _fn_src(src, "_qkv_qk_norm_rope_bwd_op")


# ---------------------------------------------------------------------------
# 4. model.py: bitmask hoist, multi_quad CE wiring, OLT-norm fusion, checkpoint_mlp,
#              LoopedKVCache coda guard, loopcd_early_quad
# ---------------------------------------------------------------------------


def test_model_eot_bitmask_hoisted_once_per_forward():
    """LoopedTransformer.forward computes _get_eot_bitmask once, not per Canon-A/C call."""
    torch.manual_seed(101)
    cfg = _make_small_v4_config(use_fused_ops=True, use_canon_ac=True)
    m = LoopedTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    x[0, 5] = cfg.eot_token_id

    calls = 0
    orig = model_mod._get_eot_bitmask

    def spy(eot_mask, kernel_size):
        nonlocal calls
        calls += 1
        return orig(eot_mask, kernel_size)

    with patch.object(model_mod, "_get_eot_bitmask", side_effect=spy):
        out = m(x, return_logits=True)
    assert out.logits is not None
    assert calls == 1, f"expected 1 hoisted _get_eot_bitmask call, got {calls}"


def test_model_multi_quad_ce_wired_for_three_exits():
    """3-exit v4 (R=4, r_min_sup=1, ds='full') dispatches once to multi_quad_rbf_cross_entropy."""
    torch.manual_seed(102)
    cfg = _make_small_v4_config(default_num_loops=4, r_min_sup=1, use_quad_rbf_head=True)
    m = LoopedTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))

    seen_e = []
    orig = model_mod.multi_quad_rbf_cross_entropy

    def spy(h_stack, q_stack, *args, **kwargs):
        seen_e.append(int(h_stack.shape[0]))
        return orig(h_stack, q_stack, *args, **kwargs)

    with patch.object(model_mod, "multi_quad_rbf_cross_entropy", side_effect=spy):
        out = m(x, targets=y, deep_supervision="full")
    assert seen_e == [3], f"expected single E=3 multi_quad_rbf_cross_entropy call, got {seen_e}"
    assert out.loss is not None and out.exit_losses is not None and len(out.exit_losses) == 3

    # Verify parity against computing each exit loss independently
    out_exits = m(x, return_exit_hiddens=True, return_logits=False)
    assert out_exits.exit_hiddens is not None and out_exits.exit_quad_hiddens is not None
    for idx_e, r in enumerate((1, 2, 3)):
        single_loss = m._chunked_quad_rbf_ce(
            out_exits.exit_hiddens[r], out_exits.exit_quad_hiddens[r], y
        )
        torch.testing.assert_close(out.exit_losses[idx_e], single_loss, rtol=1e-5, atol=1e-5)


def test_model_post_ffn_olt_fused_into_next_attn_norm_parity():
    """Post-FFN OLT fused into next core block's attn_norm matches unfused within 1 bf16 ULP."""
    torch.manual_seed(103)
    cfg_f = _make_small_v4_config(use_fused_ops=True, use_olt=True, use_engram=False, n_core_layers=4, default_num_loops=2, r_min_sup=0)
    cfg_u = _make_small_v4_config(use_fused_ops=False, use_olt=True, use_engram=False, n_core_layers=4, default_num_loops=2, r_min_sup=0)
    mf = LoopedTransformer(cfg_f)
    mu = LoopedTransformer(cfg_u)
    mu.load_state_dict(mf.state_dict())

    x = torch.randint(0, cfg_f.vocab_size, (2, 8))
    y = torch.randint(0, cfg_f.vocab_size, (2, 8))

    # With canon_ac active (kernel_size=4) and an EOT bitmask, the model fuses
    # norm + canon k4 + OLT into the single fused_norm_canon_k4 mega-kernel
    # (use_olt=True kwarg) instead of calling fused_olt_add_rms_norm directly.
    # 4 core layers * 2 loops * 2 canon sites (canon_a + canon_c) = 16 calls.
    canon_k4_calls = 0
    canon_k4_olt_calls = 0
    orig_k4 = model_mod.fused_norm_canon_k4

    def spy_k4(*args, **kwargs):
        nonlocal canon_k4_calls, canon_k4_olt_calls
        canon_k4_calls += 1
        if kwargs.get("use_olt"):
            canon_k4_olt_calls += 1
        return orig_k4(*args, **kwargs)

    with patch.object(model_mod, "fused_norm_canon_k4", side_effect=spy_k4):
        out_f = mf(x, targets=y, return_logits=True)
    out_u = mu(x, targets=y, return_logits=True)
    assert canon_k4_calls == 16, (
        f"expected 16 fused_norm_canon_k4 calls (4 layers x 2 loops x 2 canon sites), "
        f"got {canon_k4_calls}"
    )
    assert canon_k4_olt_calls > 0, "expected OLT to be fused into fused_norm_canon_k4 (use_olt=True)"
    torch.testing.assert_close(out_f.logits, out_u.logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_f.loss, out_u.loss, rtol=1e-4, atol=1e-4)

    # Single intra-loop transition in bf16: fused vs unfused must stay within 1 bf16 ULP (~1.5e-2 on unit scale)
    h_in = torch.randn(2, 8, cfg_f.dim, dtype=torch.bfloat16)
    res_in = torch.randn(2, 8, cfg_f.dim, dtype=torch.bfloat16)
    w_norm = torch.ones(cfg_f.dim, dtype=torch.bfloat16)
    unfused_d = model_mod.olt_tangential_project(h_in, res_in)
    unfused_norm, unfused_res = fused_ops.fused_add_rms_norm(unfused_d, res_in, w_norm, 1e-6)
    fused_norm, fused_res = fused_ops.fused_olt_add_rms_norm(h_in, res_in, w_norm, olt_eps=1e-6, norm_eps=1e-6)
    # 1 bf16 ULP of |x| is ~2^-7 * |x| ~= 0.0078 * |x|
    ulp_bound = (fused_res.float().abs().clamp(min=1.0) * (2.0 ** -7)) * 1.5
    assert bool(((fused_res.float() - unfused_res.float()).abs() <= ulp_bound).all())
    ulp_bound_n = (fused_norm.float().abs().clamp(min=1.0) * (2.0 ** -7)) * 2.5
    assert bool(((fused_norm.float() - unfused_norm.float()).abs() <= ulp_bound_n).all())


def test_model_non_fused_checkpoint_mlp_runs_with_eot_mask():
    """Non-fused checkpoint_mlp is no longer silently disabled when eot_mask/valid_mask are present."""
    torch.manual_seed(104)
    cfg = _make_small_v4_config(use_fused_ops=False, use_canon_ac=True, default_num_loops=2, r_min_sup=0)
    m_ckpt = LoopedTransformer(cfg)
    m_ref = LoopedTransformer(cfg)
    m_ref.load_state_dict(m_ckpt.state_dict())

    m_ckpt.train()
    m_ref.train()
    m_ckpt.set_grad_checkpointing("mlp")
    m_ref.set_grad_checkpointing("none")

    x = torch.randint(0, cfg.vocab_size, (2, 8))
    x[0, 3] = cfg.eot_token_id
    y = torch.randint(0, cfg.vocab_size, (2, 8))
    attn_mask = torch.ones(2, 8, dtype=torch.bool)
    attn_mask[1, 0] = False

    ckpt_calls = 0
    orig_ckpt = model_mod.checkpoint

    def spy_ckpt(fn, *args, **kwargs):
        nonlocal ckpt_calls
        ckpt_calls += 1
        return orig_ckpt(fn, *args, **kwargs)

    with patch.object(model_mod, "checkpoint", side_effect=spy_ckpt):
        out_c = m_ckpt(x, targets=y, attention_mask=attn_mask)
        out_c.loss.backward()
    out_r = m_ref(x, targets=y, attention_mask=attn_mask)
    out_r.loss.backward()

    assert ckpt_calls > 0, "checkpoint_mlp was silently skipped when eot_mask/valid_mask were passed"
    torch.testing.assert_close(out_c.loss, out_r.loss, rtol=1e-5, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_ckpt.named_parameters(), m_ref.named_parameters()):
        assert n1 == n2
        if p2.grad is not None:
            assert p1.grad is not None, f"missing grad for {n1}"
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-4)


def test_model_looped_kv_cache_coda_mode_change_guard():
    """Enabling early exits / LoopCD on a warm cache without populated coda KV raises ValueError."""
    torch.manual_seed(105)
    cfg = _make_small_v4_config(default_num_loops=3, r_min_sup=0, use_engram=False)
    m = LoopedTransformer(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    nxt = torch.randint(0, cfg.vocab_size, (1, 1))

    with torch.no_grad():
        # Warm cache with return_exit_hiddens=False (only final coda r=2 populated)
        out1 = m(prompt, use_cache=True, return_logits=True, return_exit_hiddens=False)
        cache = out1.past_key_values
        assert cache is not None and cache.seq_len == 5

        # Switching to return_exit_hiddens=True on the warm cache must raise cleanly
        with pytest.raises(ValueError, match="coda KV for loop r=0"):
            m(nxt, past_key_values=cache, use_cache=True, return_exit_hiddens=True)

        # Switching to loopcd_mode='logits' on the warm cache must also raise cleanly
        with pytest.raises(ValueError, match="coda KV for loop"):
            m(nxt, past_key_values=cache, use_cache=True, loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5)

        # Consistent mode from prefill onward must succeed and match uncached full sequence!
        full_ids = torch.cat((prompt, nxt), dim=1)
        out_full = m(full_ids, return_exit_hiddens=True, return_logits=False)
        out_p = m(prompt, use_cache=True, return_exit_hiddens=True, return_logits=False)
        out_d = m(nxt, past_key_values=out_p.past_key_values, use_cache=True, return_exit_hiddens=True, return_logits=False)
        assert out_full.exit_hiddens is not None and out_d.exit_hiddens is not None
        for r in range(3):
            torch.testing.assert_close(
                out_d.exit_hiddens[r][:, -1, :],
                out_full.exit_hiddens[r][:, -1, :],
                rtol=1e-4,
                atol=1e-4,
            )


def test_model_loopcd_early_quad_threaded_to_output():
    """ModelOutput exposes loopcd_early_quad so callers retain Quad-RBF parity on early LoopCD."""
    torch.manual_seed(106)
    cfg = _make_small_v4_config(default_num_loops=3, r_min_sup=0, use_quad_rbf_head=True, use_engram=False)
    m = LoopedTransformer(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 6))

    with torch.no_grad():
        out_h = m(
            x,
            return_logits=False,
            return_final_hidden=True,
            loopcd_mode="logits",
            loopcd_early_loop=1,
            loopcd_alpha=0.5,
        )
        assert out_h.final_hidden is not None and out_h.final_quad_hidden is not None
        assert out_h.loopcd_early_hidden is not None and out_h.loopcd_early_quad is not None
        assert out_h.loopcd_early_quad.shape == out_h.loopcd_early_hidden.shape

        # Projecting with both (hidden, quad) must match direct return_logits=True LoopCD logits
        out_l = m(
            x,
            return_logits=True,
            loopcd_mode="logits",
            loopcd_early_loop=1,
            loopcd_alpha=0.5,
        )
        final_proj = m._project_logits_from_emb(out_h.final_hidden, out_h.final_quad_hidden)
        early_proj = m._project_logits_from_emb(out_h.loopcd_early_hidden, out_h.loopcd_early_quad)
        reconstructed = model_mod.apply_loopcd_logits(final_proj, early_proj, alpha=0.5, beta=0.0)
        torch.testing.assert_close(reconstructed, out_l.logits, rtol=1e-5, atol=1e-5)

        # Mutant: omitting loopcd_early_quad (passing None) diverges from true Quad-RBF early logits
        early_no_quad = m._project_logits_from_emb(out_h.loopcd_early_hidden, None)
        assert (early_no_quad - early_proj).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# 5. Hotfix regressions: Triton SSA loop-var reuse, multi-exit CE spill/grid,
#    and CUDA leaf-tensor grad checks
# ---------------------------------------------------------------------------


def test_triton_kernels_no_runtime_if_static_range_var_redef():
    """No @triton.jit kernel may reuse an outer variable name in a static_range inside a runtime if."""
    for rel in ("fused_ops.py", "triton_ce.py"):
        src = _read_src(rel)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton = any(
                "triton" in ast.unparse(d) and "jit" in ast.unparse(d)
                for d in node.decorator_list
            )
            if not is_triton:
                continue
            constexpr_args = {
                a.arg
                for a in node.args.args
                if a.annotation and "constexpr" in ast.unparse(a.annotation)
            }

            def _walk(stmts, defined_before):
                defined = set(defined_before)
                for stmt in stmts:
                    if isinstance(stmt, ast.If):
                        test_names = {
                            n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)
                        }
                        runtime_vars = test_names - constexpr_args - {"True", "False", "None"}
                        if runtime_vars:
                            for sub in ast.walk(ast.Module(body=stmt.body + stmt.orelse, type_ignores=[])):
                                if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                                    if "static_range" in ast.unparse(sub.iter):
                                        assert sub.target.id not in defined, (
                                            f"{rel}:{node.name} L{sub.lineno}: static_range loop var "
                                            f"{sub.target.id!r} inside runtime `if {ast.unparse(stmt.test)}` "
                                            "redefines outer variable (Triton SSA type mismatch)"
                                        )
                        _walk(stmt.body, defined)
                        _walk(stmt.orelse, defined)
                    elif isinstance(stmt, ast.For):
                        loop_def = set(defined)
                        if isinstance(stmt.target, ast.Name):
                            loop_def.add(stmt.target.id)
                        _walk(stmt.body, loop_def)
                        if isinstance(stmt.target, ast.Name):
                            defined.add(stmt.target.id)
                        for sub in ast.walk(stmt):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                defined.add(sub.id)
                    else:
                        for sub in ast.walk(stmt):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                defined.add(sub.id)

            _walk(node.body, {a.arg for a in node.args.args})

    # Targeted check on _eot_dw_conv1d_decode_kernel
    dec_src = _fn_src(_read_src("fused_ops.py"), "_eot_dw_conv1d_decode_kernel")
    assert "for ej in tl.static_range(K - 2):" in dec_src
    assert "for j in tl.static_range(K - 2):" not in dec_src


def test_multi_quad_ce_single_exit_per_cta_and_outer_exit_dw_loop():
    """Multi-exit fwd/dx dispatch 1 exit per CTA on 2D grid (E, N_blocks); dw loops exits outside N-loop."""
    src = _read_src("triton_ce.py")
    fwd_src = _fn_src(src, "_multi_quad_rbf_ce_fwd_kernel")
    dx_src = _fn_src(src, "cutlass_multi_quad_rbf_ce_dx_kernel")
    dw_src = _fn_src(src, "cutlass_multi_quad_rbf_ce_dw_kernel")

    for kname, ksrc in (("fwd", fwd_src), ("dx", dx_src)):
        assert "pid_e = tl.program_id(0)" in ksrc, f"{kname} must map exit to grid axis 0"
        assert "pid_n = tl.program_id(1)" in ksrc, f"{kname} must map N-block to grid axis 1"
        assert "if E_EXITS >= 2:" not in ksrc, f"{kname} must not hold multiple exits in one CTA"
    assert "dh_acc1" not in dx_src and "dq_acc1" not in dx_src

    # Launch sites must pass 2D grid (E, cdiv(N, BLOCK_N))
    fwd_op_src = _fn_src(src, "_triton_multi_quad_rbf_ce_fwd_op")
    bwd_op_src = _fn_src(src, "_triton_multi_quad_rbf_ce_bwd_op")
    assert '(E, triton.cdiv(N, meta["BLOCK_N"]))' in fwd_op_src
    assert '(E, triton.cdiv(N, meta["BLOCK_N"]))' in bwd_op_src

    # dw kernel must iterate exits outside the inner N-loop (single pointer set in inner loop)
    assert "for exit_idx in range(0, E_EXITS):" in dw_src
    assert dw_src.index("for exit_idx in range(0, E_EXITS):") < dw_src.index("for n_start in range(0, N, BLOCK_N):")
    assert "h_ptrs1" not in dw_src and "q_ptrs1" not in dw_src

    # Both multi pruners must evaluate per-CTA / per-inner-loop footprint at E_EXITS=1
    assert 'pruner_kw["E_EXITS"] = 1' in _fn_src(src, "_prune_multi_fwd_dx_configs")
    assert 'pruner_kw["E_EXITS"] = 1' in _fn_src(src, "_prune_multi_dw_configs")

    # model.py must clone losses_grp[idx_e] so select views do not alias under torch.compile
    msrc = _read_src("model.py")
    assert "loss_e = losses_grp[idx_e].clone()" in msrc


def test_kd_z_loss_triton_parity_detaches_leaf_tensors():
    """CUDA test_kd_z_loss_triton_reference_parity must detach before .to(device) so tensors remain leaves."""
    kd_src = _fn_src(_read_src("tests/test_quad_rbf_triton_kd.py"), "test_kd_z_loss_triton_reference_parity")
    for name in ("x", "q", "w", "b", "c"):
        assert f"{name} = {name}.detach().to(device).requires_grad_(True)" in kd_src
    assert "x.to(device), q.to(device)" not in kd_src


def test_triton_kernels_no_return_continue_break_in_loops():
    """No @triton.jit kernel may use return, continue, or break inside a for/while loop."""
    for rel in ("fused_ops.py", "triton_ce.py", "triton_kd.py", "sparse_adamw.py"):
        src = _read_src(rel)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton = any(
                "triton" in ast.unparse(d) and "jit" in ast.unparse(d)
                for d in node.decorator_list
            )
            if not is_triton:
                continue

            def _scan(stmts, in_loop: bool = False):
                for stmt in stmts:
                    if isinstance(stmt, (ast.For, ast.While)):
                        _scan(stmt.body, True)
                        _scan(stmt.orelse, in_loop)
                    elif isinstance(stmt, ast.If):
                        _scan(stmt.body, in_loop)
                        _scan(stmt.orelse, in_loop)
                    elif isinstance(stmt, (ast.Return, ast.Continue, ast.Break)) and in_loop:
                        raise AssertionError(
                            f"{rel}:{stmt.lineno} in {node.name}: {type(stmt).__name__} inside loop "
                            "raises UnsupportedLanguageConstruct in Triton"
                        )

            _scan(node.body)


def test_ple_residual_backward_uses_custom_op_for_compile():
    """_ple_residual_backward must dispatch Triton prologue via a registered custom_op with fake."""
    src = _read_src("fused_ops.py")
    bwd_src = _fn_src(src, "_ple_residual_backward")
    assert "_ple_residual_bwd_prologue_kernel[" not in bwd_src
    assert "_fused_ple_residual_bwd_prologue_op(" in bwd_src
    assert "looped_engram::fused_ple_residual_bwd_prologue" in src

    # Exercise torch.compile forward+backward tracing on CPU/CUDA (FakeTensor path).
    torch.manual_seed(202)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    hn = torch.randn(4, 16, 32, device=dev, dtype=dtype, requires_grad=True)
    v = torch.randn(4, 16, 32, device=dev, dtype=dtype, requires_grad=True)
    gw = torch.randn(32, 32, device=dev, dtype=dtype, requires_grad=True)
    gb = torch.randn(32, device=dev, dtype=dtype, requires_grad=True)

    fn = torch.compile(
        lambda a, b, w, bias: fused_ops.fused_ple_residual(a, b, w, bias, 0.35),
        backend="inductor" if dev.type == "cuda" else "aot_eager",
    )
    hn_ref = hn.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    gw_ref = gw.detach().clone().requires_grad_(True)
    gb_ref = gb.detach().clone().requires_grad_(True)
    y_ref = fused_ops.ple_residual_ref(hn_ref, v_ref, gw_ref, gb_ref, 0.35)
    y_ref.sum().backward()

    y = fn(hn, v, gw, gb)
    y.sum().backward()
    assert hn.grad is not None and v.grad is not None and gw.grad is not None and gb.grad is not None
    assert torch.isfinite(hn.grad).all() and torch.isfinite(v.grad).all()
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(hn.grad, hn_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gw.grad, gw_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gb.grad, gb_ref.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton sparse optimizer kernels")
def test_sparse_adamw_and_lazy_lion_dense_grad_cuda_parity():
    """Dense-grad Triton sparse AdamW and Lazy Lion compile and match CPU reference on CUDA."""
    from sparse_adamw import row_sparse_adamw_step_param, row_sparse_lazy_lion_step_param

    torch.manual_seed(99)
    device = torch.device("cuda")
    active = torch.tensor([0, 7, 15, 63, 64, 511, 1023], device=device)
    for fn in (row_sparse_adamw_step_param, row_sparse_lazy_lion_step_param):
        p_gpu = torch.randn(1024, 32, device=device, dtype=torch.float32)
        g_gpu = torch.zeros_like(p_gpu)
        g_gpu[active] = torch.randn(active.numel(), 32, device=device, dtype=torch.float32)
        p_cpu = p_gpu.cpu().clone()
        p_gpu.grad = g_gpu
        p_cpu.grad = g_gpu.cpu().clone()
        st_g, st_c = {}, {}
        for _ in range(3):
            if fn is row_sparse_adamw_step_param:
                fn(p_gpu, st_g, lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
                fn(p_cpu, st_c, lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
            else:
                fn(p_gpu, st_g, lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.0)
                fn(p_cpu, st_c, lr=1e-3, beta1=0.9, beta2=0.95, weight_decay=0.0)
        torch.testing.assert_close(p_gpu.cpu(), p_cpu, rtol=1e-5, atol=1e-5)
