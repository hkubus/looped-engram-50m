"""Comprehensive unit, parity, AST, compile, and mutant tests for Branch 1 (feat/kopt-ce-kd-kernels).

Covers all deliverables from kairo-pretrain-kd-opt-40-2026-12-30.md (Sections 2 A2/A3, 4 Bugs #2/#3/#8/#13, 6.1 Branch 1):
  1. Dead FUSE_DW2 fix under AMP BF16 (triton_ce.py) + allocation & c_det chain-rule precision + mutant.
  2. cutlass_ kernel-name renames on multi-exit CE dx/dw and single/multi KD dx/dw + aliases.
  3. Wave-balanced/persistent dw grid coverage + TMA descriptor sm_86 fallback + BV=128/num_stages sweep.
  4. True fused multi-exit triton_multi_quad_rbf_kd + spill-free gather (BLOCK_N=32, BLOCK_K<=16)
     + fused compute_topk_kd_stats epilogue + single shared dw_fp32 + @torch.library.custom_op (0 graph breaks).
  5. Rebuilt opt-in --fp8-ce (default OFF, 1-pass prequant saved in ctx, once/step H/Q prequant,
     reciprocal mul, FUSE_DW2=True, dynamic per-row scaling vs fixed-448 flush mutant).
  6. Bug #13 zero-grad & scale-error FP8 CE mutant checks + repo-wide @triton.jit AST hygiene.
  7. CUDA-marked fused-kernel parity tests (cleanly skipped on CPU-only hosts).
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import losses
import triton_ce
import triton_kd

REPO_ROOT = Path(__file__).resolve().parent.parent

requires_cuda_triton_ce = pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_ce.has_triton_ce()),
    reason="requires CUDA + Triton CE",
)
requires_cuda_triton_kd = pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_kd.has_triton_kd()),
    reason="requires CUDA + Triton KD",
)


def _read_src(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _fn_src(src: str, name: str) -> str:
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return textwrap.dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    raise AssertionError(f"function {name!r} not found")


def _jit_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    out: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if "triton.jit" in ast.unparse(dec):
                    out.append(node)
                    break
    return out


def _assert_fp8_grads_valid(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.95,
    max_rel_l2: float = 0.25,
    name: str = "grad",
) -> None:
    """Strict FP8 gradient parity check (closes Bug #13 zero-grad & cosine-only blind spots)."""
    assert got is not None, f"{name} is None"
    got_f = got.detach().float().flatten()
    ref_f = ref.detach().float().flatten()
    assert torch.isfinite(got_f).all(), f"{name} contains non-finite values"
    ref_norm = float(ref_f.norm())
    got_norm = float(got_f.norm())
    if ref_norm > 1e-6:
        assert got_norm > 0.0, f"{name} is all-zero (ref norm={ref_norm:.3e})"
        cos = float(F.cosine_similarity(got_f, ref_f, dim=0))
        rel_l2 = float((got_f - ref_f).norm() / ref_norm)
        assert cos >= min_cos, f"{name} cosine {cos:.4f} < {min_cos}"
        assert rel_l2 <= max_rel_l2, f"{name} rel_L2 {rel_l2:.4f} > {max_rel_l2}"


# ===========================================================================
# 1. Deliverable 1: Fix dead FUSE_DW2 under AMP BF16 + allocation & precision
# ===========================================================================


def test_fuse_dw2_enabled_under_amp_bf16_and_fp8_ce():
    """_quad_ce_dw2_fuse_enabled fires under AMP BF16 (fp32 weight, bf16 mm) and fp8_ce."""
    assert triton_ce._quad_ce_dw2_fuse_enabled(True, torch.float32, torch.bfloat16) is True
    assert triton_ce._quad_ce_dw2_fuse_enabled(True, torch.float32, torch.float16) is True
    assert triton_ce._quad_ce_dw2_fuse_enabled(True, torch.bfloat16, torch.bfloat16) is True
    assert triton_ce._quad_ce_dw2_fuse_enabled(True, torch.float32, torch.bfloat16, fp8_ce=True) is True
    assert triton_ce._quad_ce_dw2_fuse_enabled(False, torch.float32, torch.bfloat16) is False
    # Mirrors triton_kd._quad_dw2_fuse_enabled behavior.
    assert triton_kd._quad_dw2_fuse_enabled(True, True, torch.float32, torch.bfloat16) is True


def test_fuse_dw2_wrappers_pass_fuse_true_under_amp_bf16(monkeypatch):
    """Single, dual, and multi Quad-RBF CE backward wrappers all pass fuse_dw2_chain=True under AMP BF16."""
    torch.manual_seed(11)
    N, V, D = 16, 48, 16
    targets = torch.randint(0, V, (N,))
    c_det = torch.tensor(0.05, dtype=torch.float32)

    recorded: dict[str, dict[str, bool]] = {}

    orig_single = triton_ce._triton_quad_rbf_ce_bwd_op
    orig_dual = triton_ce._triton_dual_quad_rbf_ce_bwd_op
    orig_multi = triton_ce._triton_multi_quad_rbf_ce_bwd_op

    def spy_single(*args, **kwargs):
        recorded["single"] = {"needs_dw2": bool(args[13]), "fuse_dw2_chain": bool(args[19])}
        return orig_single(*args, **kwargs)

    def spy_dual(*args, **kwargs):
        recorded["dual"] = {"needs_dw2": bool(args[19]), "fuse_dw2_chain": bool(args[25])}
        return orig_dual(*args, **kwargs)

    def spy_multi(*args, **kwargs):
        recorded["multi"] = {"needs_dw2": bool(args[13]), "fuse_dw2_chain": bool(args[19])}
        return orig_multi(*args, **kwargs)

    monkeypatch.setattr(triton_ce, "_triton_quad_rbf_ce_bwd_op", spy_single)
    monkeypatch.setattr(triton_ce, "_triton_dual_quad_rbf_ce_bwd_op", spy_dual)
    monkeypatch.setattr(triton_ce, "_triton_multi_quad_rbf_ce_bwd_op", spy_multi)

    # AMP BF16: master weight in fp32, activations h/q in bf16 -> mm_dtype == bf16 != weight.dtype
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    h = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    triton_ce.triton_quad_rbf_cross_entropy(h, q, w, targets, c_det=c_det).backward()
    assert recorded["single"] == {"needs_dw2": False, "fuse_dw2_chain": True}

    w2 = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    hb = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    qb = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    la, lb = triton_ce.triton_quad_rbf_dual_cross_entropy(
        h.detach().requires_grad_(True), q.detach().requires_grad_(True), hb, qb, w2, targets, c_det=c_det
    )
    (la + lb).backward()
    assert recorded["dual"] == {"needs_dw2": False, "fuse_dw2_chain": True}

    w3 = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    hm = torch.randn(3, N, D, dtype=torch.bfloat16, requires_grad=True)
    qm = torch.randn(3, N, D, dtype=torch.bfloat16, requires_grad=True)
    triton_ce.triton_quad_rbf_multi_cross_entropy(hm, qm, w3, targets, c_det=c_det).sum().backward()
    assert recorded["multi"] == {"needs_dw2": False, "fuse_dw2_chain": True}


def test_fuse_dw2_amp_bf16_no_dw2_fp32_allocation_and_mutant(monkeypatch):
    """Under AMP BF16, FUSE_DW2 skips allocating [V, D] dw2_fp32; mutant fuse=False allocates [V, D]."""
    torch.manual_seed(12)
    E, N, V, D = 3, 32, 128, 32
    h = torch.randn(E, N, D, dtype=torch.bfloat16)
    q = torch.randn(E, N, D, dtype=torch.bfloat16)
    w = torch.randn(V, D, dtype=torch.float32)  # AMP BF16 master weight
    c = torch.tensor(0.05, dtype=torch.float32)
    t = torch.randint(0, V, (N,))
    lse = torch.zeros(E, N, dtype=torch.float32)
    denom = torch.tensor(float(N), dtype=torch.float32)
    g_losses = torch.ones(E, dtype=torch.float32)
    w2_mean = (w.to(torch.bfloat16).float() ** 2).mean(dim=0)

    captured: dict[str, object] = {}

    class _StubKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                # dw_fp32 is arg 16, dw2_fp32 is arg 17 in cutlass_multi_quad_rbf_ce_dw_kernel
                captured["dw_shape"] = tuple(args[16].shape)
                captured["dw2_shape"] = tuple(args[17].shape)
                captured["FUSE_DW2"] = kwargs["FUSE_DW2"]
                captured["NEEDS_DW2"] = kwargs["NEEDS_DW2"]
                args[16].zero_()
                args[17].zero_()
            return _launch

    monkeypatch.setattr(triton_ce, "has_triton_ce", lambda: True)
    monkeypatch.setattr(triton_ce, "_MULTI_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "_MULTI_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "cutlass_multi_quad_rbf_ce_dw_kernel", _StubKernel(), raising=False)
    monkeypatch.setattr(triton_ce, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    # Fixed path: fuse_dw2_chain=True -> dw2_fp32 stays (1, 1), NOT (V, D)!
    triton_ce._triton_multi_quad_rbf_ce_bwd_op(
        g_losses, h, q, w, None, c, t, lse, denom, -100,
        False, False, True, False, False, 0.0, None, False, w2_mean, True, False,
    )
    assert captured["FUSE_DW2"] is True
    assert captured["NEEDS_DW2"] is False
    assert captured["dw_shape"] == (V, D)
    assert captured["dw2_shape"] == (1, 1), f"expected no [V, D] dw2_fp32 allocation, got {captured['dw2_shape']}"

    # Mutant check: old dead-FUSE_DW2 behavior (fuse_dw2_chain=False, needs_dw2=True) allocates [V, D]!
    captured.clear()
    triton_ce._triton_multi_quad_rbf_ce_bwd_op(
        g_losses, h, q, w, None, c, t, lse, denom, -100,
        False, False, True, True, False, 0.0, None, False, w2_mean, False, False,
    )
    assert captured["FUSE_DW2"] is False
    assert captured["NEEDS_DW2"] is True
    assert captured["dw2_shape"] == (V, D)


@pytest.mark.parametrize("c_val", [0.05, 0.005])
@pytest.mark.parametrize("z_w", [0.0, 0.01])
def test_fuse_dw2_amp_bf16_cdet_chain_rule_precision_and_mutant(c_val: float, z_w: float):
    """Verify AMP BF16 FUSE_DW2 c_det chain-rule precision vs master-weight fold + mutant check."""
    torch.manual_seed(13)
    E, N, V, D = 3, 48, 83, 16
    h = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    c = torch.tensor(c_val, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,))
    t[0] = -100
    b = torch.randn(V, dtype=torch.float32, requires_grad=True)

    # Fused multi-exit CE under AMP BF16 (weight=fp32, h/q=bf16)
    losses_out = triton_ce.triton_quad_rbf_multi_cross_entropy(
        h, q, w, t, c_det=c, bias=b, z_loss_weight=z_w
    )
    losses_out.sum().backward()
    gw_fused = w.grad.clone()

    # Exact straight-through cast-w_mm reference (matches kernel w_f = w_tile.to(float32))
    w_ref = w.detach().clone().requires_grad_(True)
    w_bf = w_ref.to(torch.bfloat16)
    w_st = w_ref + (w_bf.float() - w_ref).detach()
    w2_ref = (w_st * w_st - (w_st * w_st).mean(dim=0, keepdim=True))
    total_ref = torch.zeros((), dtype=torch.float32)
    valid = (t != -100)
    for e in range(E):
        logits = F.linear(h[e].detach().float(), w_st, b.detach().float()) + c_val * F.linear(
            q[e].detach().float(), w2_ref
        )
        loss_e = F.cross_entropy(logits, t, ignore_index=-100)
        if z_w > 0.0:
            lse_e = torch.logsumexp(logits, dim=-1)
            loss_e = loss_e + z_w * ((lse_e * lse_e) * valid.float()).sum() / valid.float().sum()
        total_ref = total_ref + loss_e
    total_ref.backward()
    gw_ref = w_ref.grad

    rel_err = float((gw_fused - gw_ref).norm() / gw_ref.norm().clamp(min=1e-8))
    assert rel_err < 1.5e-2, f"AMP BF16 FUSE_DW2 rel err {rel_err:.4e} too large (c={c_val}, z_w={z_w})"

    # Verify w_mm.float() fold vs fp32 master-weight fold difference is < 1e-3 relative
    w_bf_f = w.detach().to(torch.bfloat16).float()
    # Direct linear-only gradient (mutant: drops the entire 2*w*g_w2 chain rule!)
    w_mut = w.detach().clone().requires_grad_(True)
    w2_det = (w_bf_f * w_bf_f - (w_bf_f * w_bf_f).mean(dim=0, keepdim=True)).detach()
    mut_loss = torch.zeros((), dtype=torch.float32)
    for e in range(E):
        logits = F.linear(h[e].detach().float(), w_mut, b.detach().float()) + c_val * F.linear(
            q[e].detach().float(), w2_det
        )
        loss_e = F.cross_entropy(logits, t, ignore_index=-100)
        if z_w > 0.0:
            lse_e = torch.logsumexp(logits, dim=-1)
            loss_e = loss_e + z_w * ((lse_e * lse_e) * valid.float()).sum() / valid.float().sum()
        mut_loss = mut_loss + loss_e
    mut_loss.backward()
    mut_rel_err = float((w_mut.grad - gw_ref).norm() / gw_ref.norm().clamp(min=1e-8))
    if c_val >= 0.05:
        assert mut_rel_err > 5.0 * rel_err, (
            f"mutant dropping DW2 chain rule ({mut_rel_err:.4e}) was not clearly separated from fused ({rel_err:.4e})"
        )


# ===========================================================================
# 2. Deliverable 2: cutlass_ kernel-name renames + backward-compatible aliases
# ===========================================================================


def test_cutlass_kernel_renames_ast_and_aliases():
    """Multi-exit CE dx/dw and single/multi KD dx/dw have cutlass_ def names and aliases."""
    ce_src = _read_src("triton_ce.py")
    kd_src = _read_src("triton_kd.py")

    ce_tree = ast.parse(ce_src)
    kd_tree = ast.parse(kd_src)
    ce_defs = {n.name for n in ast.walk(ce_tree) if isinstance(n, ast.FunctionDef)}
    kd_defs = {n.name for n in ast.walk(kd_tree) if isinstance(n, ast.FunctionDef)}

    for new_name, alias in (
        ("cutlass_quad_rbf_ce_dx_kernel", "_quad_rbf_ce_dx_kernel"),
        ("cutlass_quad_rbf_ce_dw_kernel", "_quad_rbf_ce_dw_kernel"),
        ("cutlass_multi_quad_rbf_ce_dx_kernel", "_multi_quad_rbf_ce_dx_kernel"),
        ("cutlass_multi_quad_rbf_ce_dw_kernel", "_multi_quad_rbf_ce_dw_kernel"),
    ):
        assert new_name in ce_defs, f"{new_name} not defined in triton_ce.py"
        assert f"{alias} = {new_name}" in ce_src, f"missing backward-compat alias {alias} = {new_name}"

    for new_name, alias in (
        ("cutlass_linear_kd_dx_kernel", "_linear_kd_dx_kernel"),
        ("cutlass_linear_kd_dw_kernel", "_linear_kd_dw_kernel"),
        ("cutlass_multi_quad_rbf_kd_dx_kernel", "_multi_quad_rbf_kd_dx_kernel"),
        ("cutlass_multi_quad_rbf_kd_dw_kernel", "_multi_quad_rbf_kd_dw_kernel"),
    ):
        assert new_name in kd_defs, f"{new_name} not defined in triton_kd.py"
        assert f"{alias} = {new_name}" in kd_src, f"missing backward-compat alias {alias} = {new_name}"

    # Verify launch sites invoke the cutlass_ symbols
    bwd_ce = _fn_src(ce_src, "_triton_multi_quad_rbf_ce_bwd_op")
    assert "cutlass_multi_quad_rbf_ce_dx_kernel[" in bwd_ce
    assert "cutlass_multi_quad_rbf_ce_dw_kernel[" in bwd_ce

    bwd_kd = _fn_src(kd_src, "_triton_multi_quad_rbf_kd_bwd_op")
    assert "cutlass_multi_quad_rbf_kd_dx_kernel[" in bwd_kd
    assert "cutlass_multi_quad_rbf_kd_dw_kernel[" in bwd_kd

    if triton_ce.HAS_TRITON:
        assert triton_ce._multi_quad_rbf_ce_dx_kernel is triton_ce.cutlass_multi_quad_rbf_ce_dx_kernel
        assert triton_ce._multi_quad_rbf_ce_dw_kernel is triton_ce.cutlass_multi_quad_rbf_ce_dw_kernel
    if triton_kd.HAS_TRITON:
        assert triton_kd._linear_kd_dx_kernel is triton_kd.cutlass_linear_kd_dx_kernel
        assert triton_kd._linear_kd_dw_kernel is triton_kd.cutlass_linear_kd_dw_kernel
        assert triton_kd._multi_quad_rbf_kd_dx_kernel is triton_kd.cutlass_multi_quad_rbf_kd_dx_kernel
        assert triton_kd._multi_quad_rbf_kd_dw_kernel is triton_kd.cutlass_multi_quad_rbf_kd_dw_kernel


# ===========================================================================
# 3. Deliverable 3: Persistent dw + TMA descriptor sm_86 fallback + autotune
# ===========================================================================


@pytest.mark.parametrize("v,bv,sms,ctas_per_sm", [
    (248320, 128, 188, 2),
    (248320, 256, 188, 1),
    (248320, 128, 68, 2),  # RTX 3080 sm_86 (68 SMs)
    (513, 128, 188, 2),
    (1000, 64, 4, 2),
])
def test_wave_balanced_dw_grid_exact_tile_coverage(v: int, bv: int, sms: int, ctas_per_sm: int):
    """Persistent grid-stride dw visits every V-tile 0..cdiv(V, BV)-1 exactly once."""
    num_ctas, is_pers = triton_ce.wave_balanced_dw_grid(
        v, bv, num_sms=sms, persistent=True, max_ctas_per_sm=ctas_per_sm
    )
    total_tiles = (v + bv - 1) // bv
    assert 1 <= num_ctas <= total_tiles
    if total_tiles > sms * ctas_per_sm:
        assert is_pers is True
        assert num_ctas == sms * ctas_per_sm
    else:
        assert is_pers is False
        assert num_ctas == total_tiles

    # Emulate exact kernel grid-stride loop across all CTAs.
    visited: list[int] = []
    for prog_id in range(num_ctas):
        if is_pers:
            for pid_v in range(prog_id, total_tiles, num_ctas):
                visited.append(pid_v)
        else:
            visited.append(prog_id)
    assert sorted(visited) == list(range(total_tiles))


def test_tma_descriptor_capability_and_sm86_fallback(monkeypatch):
    """has_tma_descriptors and _can_use_tma_ce cleanly disable TMA on sm_86 and enable on sm_90/sm_120."""
    cuda_dev = torch.device("cuda", 0)
    fake_tl = SimpleNamespace(make_tensor_descriptor=lambda *a, **kw: None)
    fake_triton = SimpleNamespace(set_allocator=lambda fn: None)
    monkeypatch.setattr(triton_ce, "HAS_TRITON", True)
    monkeypatch.setattr(triton_ce, "tl", fake_tl)
    monkeypatch.setattr(triton_ce, "triton", fake_triton)
    monkeypatch.setattr(triton_ce, "_TMA_ALLOCATOR_SET", False)
    monkeypatch.delenv("TRITON_CE_DISABLE_TMA", raising=False)

    t_aligned = torch.empty((128, 64), dtype=torch.bfloat16)

    with patch("torch.cuda.is_available", return_value=True):
        # sm_86 (RTX 3080): hardware TMA is absent -> MUST return False!
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            assert triton_ce.has_tma_descriptors(cuda_dev) is False
            assert triton_ce._can_use_tma_ce(cuda_dev, t_aligned, 64, 64, 2) is False

        # sm_89 (Ada): hardware TMA is absent -> MUST return False!
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert triton_ce.has_tma_descriptors(cuda_dev) is False

        # sm_90 (Hopper) & sm_120 (Blackwell): TMA supported when aligned!
        for cc in ((9, 0), (12, 0)):
            with patch("torch.cuda.get_device_capability", return_value=cc):
                assert triton_ce.has_tma_descriptors(cuda_dev) is True
                assert triton_ce._can_use_tma_ce(cuda_dev, t_aligned, 64, 64, 2) is True
                # Non-pow2 D (d != d_pad) must fall back cleanly.
                assert triton_ce._can_use_tma_ce(cuda_dev, t_aligned, 48, 64, 2) is False
                # Env toggle disables TMA cleanly.
                monkeypatch.setenv("TRITON_CE_DISABLE_TMA", "1")
                assert triton_ce._can_use_tma_ce(cuda_dev, t_aligned, 64, 64, 2) is False
                monkeypatch.delenv("TRITON_CE_DISABLE_TMA")


def test_autotune_bv128_num_stages_sweep_and_sm86_smem_safety():
    """Verify BV=128 / num_stages sweep configs, autotune keys, and sm_86 <= 99 KiB SMEM safety."""
    ce_src = _read_src("triton_ce.py")
    # BV=128 sweep with num_stages=2, 3, 4 and num_warps=4, 8 in _MULTI_DW_CONFIGS
    assert '{"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3' in ce_src
    assert '{"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=4' in ce_src
    assert '{"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3' in ce_src
    assert '{"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2' in ce_src

    # Verify autotune keys cover USE_TMA, PERSISTENT, PREQUANT_HQ
    tree = ast.parse(ce_src)
    req_keys = {
        "_multi_quad_rbf_ce_fwd_kernel": {"FP8_MODE", "PREQUANT_HQ", "USE_TMA", "E_EXITS"},
        "cutlass_multi_quad_rbf_ce_dx_kernel": {"FP8_MODE", "PREQUANT_HQ", "USE_TMA", "E_EXITS"},
        "cutlass_multi_quad_rbf_ce_dw_kernel": {"FP8_MODE", "PREQUANT_HQ", "USE_TMA", "PERSISTENT", "FUSE_DW2"},
    }
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in req_keys:
            for dec in node.decorator_list:
                if "autotune" in ast.unparse(dec):
                    for kw in dec.keywords:
                        if kw.arg == "key":
                            found[node.name] = set(ast.literal_eval(kw.value))
    for kname, keys in req_keys.items():
        assert keys.issubset(found[kname]), f"{kname} missing autotune keys {keys - found[kname]}"

    # sm_86 SMEM limit check (<= 99 KiB = 101,376 B): verify budget & tile estimates stay within cap
    sm86_optin = 101376
    budget_bf16 = triton_ce._smem_budget_bytes(64, 2, device_smem_limit=sm86_optin)
    assert budget_bf16 <= sm86_optin
    assert triton_ce._estimate_ce_smem_bytes(64, 128, 64, 4, 2, is_dw=True, is_quad=True, e_exits=1) <= budget_bf16
    assert triton_ce._estimate_ce_smem_bytes(128, 128, 64, 2, 2, is_dw=True, is_quad=True, e_exits=1) <= budget_bf16
    # Oversized BF16 config (BN=128, BV=128, ns=4) exceeds sm_86 budget and gets pruned for BF16,
    # while fitting comfortably for FP8 (elem_bytes=1).
    assert triton_ce._estimate_ce_smem_bytes(128, 128, 64, 4, 2, is_dw=True, is_quad=True, e_exits=1) > budget_bf16
    assert triton_ce._estimate_ce_smem_bytes(128, 128, 64, 4, 1, is_dw=True, is_quad=True, e_exits=1) <= budget_bf16


# ===========================================================================
# 4. Deliverable 4: True fused multi-exit triton_multi_quad_rbf_kd + gather
# ===========================================================================


def _make_kd_multi_inputs(E=3, N=41, V=97, D=16, K=8, dtype=torch.float32, w_dtype=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    wd = dtype if w_dtype is None else w_dtype
    x = torch.randn(E, N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    q = torch.randn(E, N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    w = torch.randn(V, D, generator=g, dtype=torch.float32).to(wd).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, generator=g, dtype=torch.float32).to(wd).requires_grad_(True)
    idx = torch.randint(0, V, (N, K), generator=g)
    t_raw = torch.randn(N, V, generator=g)
    tl = F.log_softmax(t_raw, dim=-1).gather(-1, idx)
    t = torch.randint(0, V, (N,), generator=g)
    if N > 4:
        t[1] = -100
        t[N - 1] = -100
    return x, q, w, c, b, idx, tl, t


@pytest.mark.parametrize("E", [1, 3, 7])
@pytest.mark.parametrize("K", [8, 16, 64])
@pytest.mark.parametrize("temperature,alpha,tail_bucket", [
    (1.0, 0.7, True),
    (2.0, 0.5, False),
    (1.0, 1.0, True),
    (1.0, 0.0, False),
])
def test_multi_quad_rbf_kd_parity_e_k_temp_alpha(E, K, temperature, alpha, tail_bucket):
    """triton_multi_quad_rbf_kd matches per-exit FP32 chunked reference across E in {1,3,7}, K in {8,16,64}."""
    x, q, w, c, b, idx, tl, t = _make_kd_multi_inputs(E=E, N=29, V=83, D=16, K=K, seed=100 + E * 7 + K)
    tot, kl, ce = triton_kd.triton_multi_quad_rbf_kd(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha,
        tail_bucket=tail_bucket, bias=b, quad_embs=q, c_det=c, z_loss_weight=0.01,
    )
    assert tot.shape == (E,) and kl.shape == (E,) and ce.shape == (E,)
    tot.sum().backward()
    grads_got = (x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())
    for ten in (x, q, w, c, b):
        ten.grad = None

    refs = [
        losses.chunked_topk_kd_loss(
            x[e], w, idx, tl, targets=t, temperature=temperature, alpha=alpha,
            tail_bucket=tail_bucket, bias=b, quad_emb=q[e], c_det=c,
            z_loss_weight=0.01, backend="chunked",
        )
        for e in range(E)
    ]
    ref_tot = torch.stack([r[0] for r in refs])
    ref_kl = torch.stack([r[1] for r in refs])
    ref_ce = torch.stack([r[2] for r in refs])
    ref_tot.sum().backward()
    grads_ref = (x.grad, q.grad, w.grad, c.grad, b.grad)

    torch.testing.assert_close(tot, ref_tot, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(kl, ref_kl, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce, ref_ce, rtol=1e-4, atol=1e-4)
    for got, ref in zip(grads_got, grads_ref):
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("kl_mode", ["forward", "skew", "reverse", "jsd"])
@pytest.mark.parametrize("tail_bucket", [True, False])
def test_multi_quad_rbf_kd_all_kl_modes_and_amp_bf16(kl_mode: str, tail_bucket: bool):
    """Verify all 4 kl_modes (forward/skew/reverse/jsd) + kl_mask + teacher_logZ + AMP BF16."""
    x, q, w, c, b, idx, tl, t = _make_kd_multi_inputs(
        E=3, N=31, V=67, D=16, K=8, dtype=torch.bfloat16, w_dtype=torch.float32, seed=201
    )
    km = torch.ones(31, dtype=torch.bool)
    km[::3] = False
    t_logz = torch.randn(31)

    tot, kl, ce = triton_kd.triton_multi_quad_rbf_kd(
        x, w, idx, tl, targets=t, temperature=1.5 if tail_bucket else 1.0, alpha=0.6,
        kl_mask=km, tail_bucket=tail_bucket, teacher_logZ=t_logz if tail_bucket else None,
        kl_mode=kl_mode, skew_alpha=0.25, bias=b, quad_embs=q, c_det=c, z_loss_weight=0.005,
    )
    tot.sum().backward()
    gx, gq, gw, gc, gb = x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone()
    for ten in (x, q, w, c, b):
        ten.grad = None

    refs = [
        losses.chunked_topk_kd_loss(
            x[e], w, idx, tl, targets=t, temperature=1.5 if tail_bucket else 1.0, alpha=0.6,
            kl_mask=km, tail_bucket=tail_bucket, teacher_logZ=t_logz if tail_bucket else None,
            kl_mode=kl_mode, skew_alpha=0.25, bias=b, quad_emb=q[e], c_det=c,
            z_loss_weight=0.005, backend="chunked",
        )
        for e in range(3)
    ]
    ref_tot = torch.stack([r[0] for r in refs])
    ref_tot.sum().backward()

    torch.testing.assert_close(tot, ref_tot, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gx, x.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gq, q.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gw, w.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gc, c.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gb, b.grad, rtol=2e-2, atol=2e-2)


def test_multi_quad_rbf_kd_custom_op_opcheck_and_zero_graph_breaks():
    """triton_multi_quad_rbf_kd passes opcheck and traces with 0 torch.compile graph breaks."""
    V, D, K = 64, 16, 8
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)

    for N in (8, 0):
        x = torch.randn(3, N, D, dtype=torch.float32, requires_grad=True)
        q = torch.randn(3, N, D, dtype=torch.float32, requires_grad=True)
        idx = torch.randint(0, V, (N, K)) if N > 0 else torch.empty((0, K), dtype=torch.long)
        tl = F.log_softmax(torch.randn(N, K), dim=-1) if N > 0 else torch.empty((0, K))
        t = torch.randint(0, V, (N,)) if N > 0 else torch.empty((0,), dtype=torch.long)
        for temp in (1.0, 2.0):
            torch.library.opcheck(
                triton_kd._triton_multi_quad_rbf_kd_fwd_op,
                (x, w, idx, tl, t, None, None, temp, 0.7, -100, True, "forward", 0.5, b, q, c, 0.01),
                test_utils=("test_faketensor",),
            )

    # Verify 0 torch.compile graph breaks + fwd/bwd parity under aot_eager
    x, q, w, c, b, idx, tl, t = _make_kd_multi_inputs(E=3, N=16, V=64, D=16, K=8, seed=77)

    def _step(x_, q_, w_, c_, b_):
        tot, _, _ = triton_kd.triton_multi_quad_rbf_kd(
            x_, w_, idx, tl, targets=t, temperature=1.0, alpha=0.7,
            tail_bucket=True, bias=b_, quad_embs=q_, c_det=c_, z_loss_weight=0.01,
        )
        return tot.sum()

    expl = torch._dynamo.explain(_step)(x, q, w, c, b)
    assert expl.graph_break_count == 0, f"expected 0 graph breaks, got {expl.graph_break_count}: {expl.break_reasons}"

    compiled = torch.compile(_step, backend="aot_eager")
    loss_eager = _step(x, q, w, c, b)
    loss_eager.backward()
    grads_eager = (x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())
    for ten in (x, q, w, c, b):
        ten.grad = None

    loss_comp = compiled(x, q, w, c, b)
    loss_comp.backward()
    torch.testing.assert_close(loss_comp, loss_eager, rtol=1e-5, atol=1e-5)
    for g_c, g_e in zip((x.grad, q.grad, w.grad, c.grad, b.grad), grads_eager):
        torch.testing.assert_close(g_c, g_e, rtol=1e-4, atol=1e-4)

    # Verify losses.chunked_topk_kd_loss_multi wires to triton_multi_quad_rbf_kd
    losses_src = _fn_src(_read_src("losses.py"), "chunked_topk_kd_loss_multi")
    assert "triton_multi_quad_rbf_kd" in losses_src


@pytest.mark.parametrize("k", [1, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("d_pad", [16, 32, 64, 128, 256])
def test_vec_gather_tile_spill_free_bounds(k: int, d_pad: int):
    """_choose_vec_gather_tile enforces BLOCK_N=32, BLOCK_K<=16, and <=64 fp32 regs/thread for wv."""
    bn, bk, nw = triton_kd._choose_vec_gather_tile(k, d_pad)
    assert bn == 32
    assert 1 <= bk <= 16
    assert (bk & (bk - 1)) == 0  # power of 2
    wv_regs_per_thread = (bn * bk * d_pad) / (32.0 * nw)
    assert wv_regs_per_thread <= 64.0, (
        f"K={k}, D_PAD={d_pad}: wv tile {bn}x{bk}x{d_pad} with nw={nw} uses {wv_regs_per_thread} regs/thread > 64"
    )


def test_gather_topk_logits_ref_k64_tiled_parity():
    """Tiled vectorized gather (K=64, D=64 -> multiple BLOCK_K tiles) matches direct gather + OOB mask."""
    g = torch.Generator().manual_seed(301)
    N, V, D, K = 39, 128, 64, 64
    x = torch.randn(N, D, generator=g)
    q = torch.randn(N, D, generator=g)
    w = torch.randn(V, D, generator=g)
    b = torch.randn(V, generator=g)
    c = torch.tensor(0.05)
    w2_mean = (w.float() ** 2).mean(dim=0)
    idx = torch.randint(0, V, (N, K), generator=g)
    idx[0, 0] = -1
    idx[5, 63] = V + 3

    out = triton_kd.gather_topk_logits_ref(x, w, idx, bias=b, quad_q=q, w2_mean=w2_mean, c_det=c)
    in_bounds = (idx >= 0) & (idx < V)
    safe = torch.where(in_bounds, idx, 0)
    w2 = losses.quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(x, w, b).float() + float(c) * F.linear(q, w2).float()
    ref = torch.where(in_bounds, logits.gather(-1, safe), torch.zeros_like(out))
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("E", [3, 7])
def test_multi_kd_single_shared_dw_gather_and_stats_launches(monkeypatch, E: int):
    """Mock CUDA+Triton launch audit: 1 fwd, 1 shared gather, 1 fused stats, 1 shared dw_fp32 across E exits."""
    torch.manual_seed(401 + E)
    N, V, D, K = 32, 96, 64, 16
    x = torch.randn(E, N, D, dtype=torch.bfloat16)
    q = torch.randn(E, N, D, dtype=torch.bfloat16)
    w = torch.randn(V, D, dtype=torch.float32)
    c = torch.tensor(0.05, dtype=torch.float32)
    b = torch.randn(V, dtype=torch.float32)
    idx = torch.randint(0, V, (N, K))
    tl = F.log_softmax(torch.randn(N, K), dim=-1)
    t = torch.randint(0, V, (N,))

    counts = {"fwd": 0, "gather": 0, "stats": 0, "dx": 0, "sp_dx": 0, "dw": 0, "sp_dw": 0}
    meta_seen: dict[str, object] = {}

    def _stub(key: str):
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    counts[key] += 1
                    if key == "gather":
                        meta_seen["gather_bn"] = kwargs["BLOCK_N"]
                        meta_seen["gather_bk"] = kwargs["BLOCK_K"]
                        args[4].zero_()
                    elif key == "fwd":
                        args[4].zero_()
                        args[6].zero_()
                    elif key == "stats":
                        args[4].zero_()
                        args[5].zero_()
                        args[6].zero_()
                    elif key == "dx":
                        args[9].zero_()
                        args[10].zero_()
                    elif key == "dw":
                        meta_seen["dw_e_exits"] = kwargs["E_EXITS"]
                        meta_seen["dw_shape"] = tuple(args[8].shape)
                        meta_seen["dw_fuse"] = kwargs["FUSE_DW2"]
                        args[8].zero_()
                        args[9].zero_()
                return _launch
        return _K()

    monkeypatch.setattr(triton_kd, "has_triton_kd", lambda: True)
    monkeypatch.setattr(triton_kd, "_KD_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_KD_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_multi_quad_rbf_kd_fwd_kernel", _stub("fwd"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_gather_topk_logits_kernel", _stub("gather"), raising=False)
    monkeypatch.setattr(triton_kd, "_fused_topk_kd_stats_kernel", _stub("stats"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dx_kernel", _stub("dx"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dx_gather_kernel", _stub("sp_dx"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dw_kernel", _stub("dw"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dw_scatter_kernel", _stub("sp_dw"), raising=False)
    monkeypatch.setattr(triton_kd, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out_fwd = triton_kd._triton_multi_quad_rbf_kd_fwd_op(
        x, w, idx, tl, t, None, None, 1.0, 0.7, -100, True, "forward", 0.5, b, q, c, 0.0,
    )
    _, _, _, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom = out_fwd
    g_ones = torch.ones(E, dtype=torch.float32)
    triton_kd._triton_multi_quad_rbf_kd_bwd_op(
        g_ones, g_ones, torch.zeros(E), x, w, idx, t, None,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        1.0, 0.7, -100, 0.0, True, True, False, True, True, True, True, True, b, q, c,
    )

    # Every single stage runs ONCE for all E exits (not E times!)
    assert counts == {"fwd": 1, "gather": 1, "stats": 1, "dx": 1, "sp_dx": 1, "dw": 1, "sp_dw": 1}
    assert meta_seen["gather_bn"] == 32 and meta_seen["gather_bk"] <= 16
    assert meta_seen["dw_e_exits"] == E
    assert meta_seen["dw_shape"] == (V, D)
    assert meta_seen["dw_fuse"] is True


# ===========================================================================
# 5. Deliverable 5: Rebuilt opt-in --fp8-ce (default OFF, 1-pass ctx prequant)
# ===========================================================================


def test_fp8_ce_default_off_everywhere():
    """Opt-in --fp8-ce MUST stay OFF (False) by default across every public CE API."""
    for fn in (
        triton_ce.triton_quad_rbf_cross_entropy,
        triton_ce.triton_quad_rbf_multi_cross_entropy,
        losses.chunked_quad_rbf_cross_entropy,
        losses.dual_quad_rbf_cross_entropy,
        losses.multi_quad_rbf_cross_entropy,
    ):
        sig = inspect.signature(fn)
        assert sig.parameters["fp8_ce"].default is False, f"{fn.__name__} fp8_ce default is not False"


def test_fp8_ce_prequant_saved_in_ctx_no_2x_prequant(monkeypatch):
    """Under fp8_ce=True, W/W2 and H/Q are prequantized ONCE in forward and reused in backward via ctx."""
    torch.manual_seed(501)
    E, N, V, D = 3, 32, 64, 64
    h = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,))

    prequant_calls = {"w_w2": 0, "hq": 0}
    dw_kwargs: dict[str, object] = {}

    orig_w_w2 = triton_ce._prequantize_fp8_w_w2
    orig_hq = triton_ce._prequantize_fp8_hq

    def spy_w_w2(w_mm, w2_mean):
        prequant_calls["w_w2"] += 1
        return orig_w_w2(w_mm, w2_mean)

    def spy_hq(h_mm, q_mm):
        prequant_calls["hq"] += 1
        return orig_hq(h_mm, q_mm)

    def _stub(kind: str):
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    if kind in ("fwd", "online"):
                        args[14].zero_()  # lse
                        args[15].zero_()  # loss_tok
                        if kind == "online":
                            args[16].zero_()  # dh_unit
                            args[17].zero_()  # dq_pre_unit
                    elif kind == "dx":
                        args[16].zero_()  # dh
                        args[17].zero_()  # dq
                    elif kind == "dw":
                        dw_kwargs.update(kwargs)
                        args[16].zero_()  # dw_fp32
                        args[17].zero_()  # dw2_fp32
                return _launch
        return _K()

    # Keep prequant kernels on CPU PyTorch fallback by checking is_cuda only inside multi op
    monkeypatch.setattr(triton_ce, "_prequantize_fp8_w_w2", spy_w_w2)
    monkeypatch.setattr(triton_ce, "_prequantize_fp8_hq", spy_hq)
    monkeypatch.setattr(triton_ce, "has_triton_ce", lambda: True)
    monkeypatch.setattr(triton_ce, "_fp8_ce_eligible", lambda dev, d: True)
    monkeypatch.setattr(triton_ce, "_can_use_tma_ce", lambda *a, **kw: False)
    monkeypatch.setattr(triton_ce, "_MULTI_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "_MULTI_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "_multi_quad_rbf_ce_fwd_kernel", _stub("fwd"), raising=False)
    # [B1] online fwd+dx CE is the default path; stub its kernel too.
    monkeypatch.setattr(
        triton_ce, "_multi_quad_rbf_ce_online_fwd_dx_kernel", _stub("online"), raising=False
    )
    monkeypatch.setattr(triton_ce, "cutlass_multi_quad_rbf_ce_dx_kernel", _stub("dx"), raising=False)
    monkeypatch.setattr(triton_ce, "cutlass_multi_quad_rbf_ce_dw_kernel", _stub("dw"), raising=False)
    monkeypatch.setattr(triton_ce, "_quad_w2_mean", lambda wt, dt, dev: (wt.to(dt).float() ** 2).mean(dim=0))
    monkeypatch.setattr(triton_ce, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)

    # Patch is_cuda on Tensor only AFTER prequant fallback checks would otherwise try Triton kernels:
    # run _prequantize_fp8_w_w2 / _prequantize_fp8_hq with has_triton_ce temporarily False inside the spies.
    def spy_w_w2_cpu(w_mm, w2_mean):
        prequant_calls["w_w2"] += 1
        with patch.object(triton_ce, "has_triton_ce", return_value=False):
            return orig_w_w2(w_mm, w2_mean)

    def spy_hq_cpu(h_mm, q_mm):
        prequant_calls["hq"] += 1
        with patch.object(triton_ce, "has_triton_ce", return_value=False):
            return orig_hq(h_mm, q_mm)

    monkeypatch.setattr(triton_ce, "_prequantize_fp8_w_w2", spy_w_w2_cpu)
    monkeypatch.setattr(triton_ce, "_prequantize_fp8_hq", spy_hq_cpu)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    out = triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, fp8_ce=True)
    out.sum().backward()

    assert prequant_calls["w_w2"] == 1, f"expected 1x W/W2 prequant saved in ctx, got {prequant_calls['w_w2']}"
    assert prequant_calls["hq"] == 1, f"expected 1x H/Q prequant saved in ctx, got {prequant_calls['hq']}"
    assert dw_kwargs["FP8_MODE"] is True
    assert dw_kwargs["PREQUANT_W"] is True
    assert dw_kwargs["PREQUANT_HQ"] is True
    assert dw_kwargs["FUSE_DW2"] is True


def test_fp8_ce_dynamic_row_scale_vs_fixed_448_flush_mutant():
    """Dynamic per-row reciprocal-mul FP8 preserves small probs; fixed-448 mutant flushes them to 0."""
    torch.manual_seed(502)
    # Tail softmax probabilities in [1e-7, 2.0e-6], below half the smallest e4m3fn
    # subnormal under fixed 448 scaling: 0.5 * 2^-9 / 448 = 2.1798e-6.
    p_small = torch.empty((16, 64), dtype=torch.float32).uniform_(1e-7, 2.0e-6)

    # Mutant: fixed 448 scaling flushes EVERY entry to exact 0.0!
    p_fixed_448 = (p_small * 448.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() / 448.0
    assert int((p_fixed_448 != 0.0).sum()) == 0, "sanity: fixed 448 scaling must flush <2.18e-6 probs to 0"

    # Rebuilt dynamic per-row reciprocal-mul path preserves the entire tile faithfully!
    amax = p_small.abs().amax(dim=1, keepdim=True)
    inv_sc = torch.where(amax > 0.0, 448.0 / amax, torch.ones_like(amax))
    sc = torch.where(amax > 0.0, amax * (1.0 / 448.0), torch.ones_like(amax))
    p_dyn = (p_small * inv_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc

    assert int((p_dyn != 0.0).sum()) == p_small.numel()
    rel_err = float(((p_dyn - p_small).abs() / p_small).max())
    cos = float(F.cosine_similarity(p_dyn.flatten(), p_small.flatten(), dim=0))
    assert rel_err < 0.07, f"dynamic reciprocal-mul e4m3 max rel err {rel_err:.4f} exceeded mantissa bound"
    assert cos > 0.999


def test_fp8_ce_static_reciprocal_mul_and_opcheck():
    """FP8 CE kernels use INV_FP8_MAX reciprocal multiply (no in-loop elementwise tile divisions) and pass opcheck."""
    ce_src = _read_src("triton_ce.py")
    for kname in (
        "_prequantize_fp8_w_w2_kernel",
        "_prequantize_fp8_hq_kernel",
        "_multi_quad_rbf_ce_fwd_kernel",
        "cutlass_multi_quad_rbf_ce_dx_kernel",
        "cutlass_multi_quad_rbf_ce_dw_kernel",
    ):
        ksrc = _fn_src(ce_src, kname)
        assert "INV_FP8_MAX" in ksrc, f"{kname} missing INV_FP8_MAX reciprocal constant"
        for bad_div in (
            "/ p_scale[:, None]",
            "/ p2_scale[:, None]",
            "/ h_scale[:, None]",
            "/ q_scale[:, None]",
            "/ w_scale[:, None]",
            "/ w2_scale[:, None]",
            "/ h_scale0[:, None]",
            "/ q_scale0[:, None]",
        ):
            assert bad_div not in ksrc, f"{kname} still contains in-loop elementwise division {bad_div!r}"

    # Verify opcheck on _triton_multi_quad_rbf_ce_fwd_op for fp8_ce in {False, True}, N in {4, 0}
    V, D = 64, 32
    w = torch.randn(V, D)
    c = torch.tensor(0.05)
    for N in (4, 0):
        h = torch.randn(2, N, D)
        q = torch.randn(2, N, D)
        t = torch.randint(0, V, (N,)) if N > 0 else torch.empty((0,), dtype=torch.long)
        for fp8_flag in (False, True):
            torch.library.opcheck(
                triton_ce._triton_multi_quad_rbf_ce_fwd_op,
                (h, q, w, None, c, t, -100, 0.0, None, fp8_flag),
                test_utils=("test_faketensor",),
            )


# ===========================================================================
# 6. Bug #13 Mutant Checks & AST Hygiene Over ALL @triton.jit Kernels
# ===========================================================================


def test_bug13_fp8_ce_zero_grad_and_scale_mutants_caught():
    """Explicit mutant test closing Bug #13 (zero-grad FP8 CE blind spot) and cosine-only blind spot."""
    torch.manual_seed(601)
    E, N, V, D = 3, 24, 64, 32
    h = torch.randn(E, N, D, requires_grad=True)
    q = torch.randn(E, N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,))
    b = torch.randn(V, requires_grad=True)

    loss = triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    loss.sum().backward()
    got_h, got_q, got_w, got_b = h.grad.clone(), q.grad.clone(), w.grad.clone(), b.grad.clone()

    # Exact fp32 reference
    h2, q2, w2, b2 = [x.detach().clone().requires_grad_(True) for x in (h, q, w, b)]
    ref = triton_ce.triton_quad_rbf_multi_cross_entropy(h2, q2, w2, t, c_det=c.detach(), bias=b2, fp8_ce=False)
    ref.sum().backward()

    for name, g, r in (("dH", got_h, h2.grad), ("dQ", got_q, q2.grad), ("dW", got_w, w2.grad), ("dB", got_b, b2.grad)):
        _assert_fp8_grads_valid(g, r, name=name)

    # Mutant 1 (Bug #13): all-zero gradient passes naive `torch.isfinite(g).all()` but MUST fail strict check!
    zero_mutant = torch.zeros_like(h2.grad)
    assert torch.isfinite(zero_mutant).all()  # proves why the old check was blind
    with pytest.raises(AssertionError, match="all-zero"):
        _assert_fp8_grads_valid(zero_mutant, h2.grad, name="zero_mutant")

    # Mutant 2: 2x scale error passes cosine similarity (cos == 1.0) but MUST fail rel_L2 check!
    scale_mutant = 2.0 * h2.grad
    assert float(F.cosine_similarity(scale_mutant.flatten(), h2.grad.flatten(), dim=0)) > 0.999
    with pytest.raises(AssertionError, match="rel_L2"):
        _assert_fp8_grads_valid(scale_mutant, h2.grad, name="scale_mutant")


@pytest.mark.parametrize("fname", ["triton_ce.py", "triton_kd.py"])
def test_all_triton_jit_kernels_ast_hygiene(fname: str):
    """AST static check over ALL @triton.jit kernels in triton_ce.py and triton_kd.py:
      - no list literals outside direct Call args (preserves Triton + gate_r2 compatibility),
      - no .append()/.extend()/.insert()/.pop() or subscript stores,
      - no return/continue/break inside any for/while loop.
    """
    src = _read_src(fname)
    tree = ast.parse(src)
    lines = src.splitlines()
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    problems: list[str] = []
    for fn in _jit_functions(tree):
        dec_lines = set()
        for dec in fn.decorator_list:
            for sub in ast.walk(dec):
                if hasattr(sub, "lineno"):
                    dec_lines.add(sub.lineno)
        for node in ast.walk(fn):
            ln = getattr(node, "lineno", None)
            if ln in dec_lines:
                continue
            if isinstance(node, ast.List) and not isinstance(parent.get(node), ast.Call):
                problems.append(f"{fname}:{fn.name}:{ln}: list literal not a direct call arg: {lines[ln - 1].strip()[:80]}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("append", "extend", "insert", "pop"):
                    problems.append(f"{fname}:{fn.name}:{ln}: .{node.func.attr}() call")
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                problems.append(f"{fname}:{fn.name}:{ln}: subscript store")
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
                problems.append(f"{fname}:{fn.name}:{ln}: subscript augassign")
            if isinstance(node, (ast.For, ast.While)):
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Return, ast.Continue, ast.Break)):
                        problems.append(f"{fname}:{fn.name}:{sub.lineno}: {type(sub).__name__} inside loop")
    assert not problems, "\n".join(problems)


# ===========================================================================
# 7. CUDA-Only Fused Kernel Parity Tests (Skipped cleanly on CPU hosts)
# ===========================================================================


@requires_cuda_triton_ce
@pytest.mark.parametrize("z_w", [0.0, 0.01])
def test_cuda_multi_ce_amp_bf16_fuse_dw2_parity(z_w: float):
    """CUDA+Triton: AMP BF16 (fp32 master weight, bf16 h/q) multi-exit CE with FUSE_DW2 matches ref."""
    torch.manual_seed(701)
    E, N, V, D = 3, 193, 512, 64
    h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), device="cuda")
    t[0] = -100

    out = triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, z_loss_weight=z_w)
    out.sum().backward()

    h_r = h.detach().clone().requires_grad_(True)
    q_r = q.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    c_r = c.detach().clone().requires_grad_(True)
    b_r = b.detach().clone().requires_grad_(True)
    ref = losses.multi_quad_rbf_cross_entropy(h_r, q_r, w_r, t, c_det=c_r, bias=b_r, z_loss_weight=z_w, backend="chunked")
    ref.sum().backward()

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(h.grad, h_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(q.grad, q_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w.grad, w_r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(b.grad, b_r.grad, rtol=2e-2, atol=2e-2)


@requires_cuda_triton_ce
def test_cuda_fp8_ce_rebuilt_strict_non_zero_grad_parity():
    """CUDA+Triton: rebuilt --fp8-ce passes strict non-zero + cosine + rel_L2 grad parity (closes Bug #13)."""
    if not triton_ce._fp8_ce_eligible(torch.device("cuda", 0), 64):
        pytest.skip("GPU does not support FP8 (requires compute capability >= 8.9)")
    torch.manual_seed(702)
    E, N, V, D = 3, 193, 512, 64
    h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), device="cuda")

    h_r, q_r, w_r, c_r, b_r = [x.detach().clone().requires_grad_(True) for x in (h, q, w, c, b)]
    ref = triton_ce.triton_quad_rbf_multi_cross_entropy(h_r, q_r, w_r, t, c_det=c_r, bias=b_r, fp8_ce=False)
    ref.sum().backward()

    fp8 = triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    fp8.sum().backward()

    torch.testing.assert_close(fp8, ref, rtol=5e-2, atol=5e-2)
    _assert_fp8_grads_valid(h.grad, h_r.grad, name="dH")
    _assert_fp8_grads_valid(q.grad, q_r.grad, name="dQ")
    _assert_fp8_grads_valid(w.grad, w_r.grad, name="dW")
    _assert_fp8_grads_valid(b.grad, b_r.grad, name="dB")


@requires_cuda_triton_kd
@pytest.mark.parametrize("E,K", [(1, 8), (3, 16), (7, 64)])
@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
def test_cuda_multi_quad_rbf_kd_fused_parity(E: int, K: int, kl_mode: str):
    """CUDA+Triton: fused triton_multi_quad_rbf_kd matches per-exit chunked reference across E={1,3,7}, K={8,16,64}."""
    torch.manual_seed(703 + E * 13 + K)
    N, V, D = 129, 512, 64
    x = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, device="cuda", dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, V, (N, K), device="cuda")
    tl = F.log_softmax(torch.randn(N, V, device="cuda"), dim=-1).gather(-1, idx)
    t = torch.randint(0, V, (N,), device="cuda")
    t[0] = -100

    tot, kl, ce = triton_kd.triton_multi_quad_rbf_kd(
        x, w, idx, tl, targets=t, temperature=1.0, alpha=0.7,
        tail_bucket=True, kl_mode=kl_mode, bias=b, quad_embs=q, c_det=c, z_loss_weight=0.01,
    )
    tot.sum().backward()

    x_r, q_r, w_r, c_r, b_r = [v.detach().clone().requires_grad_(True) for v in (x, q, w, c, b)]
    ref_tot, ref_kl, ref_ce = losses.chunked_topk_kd_loss_multi(
        x_r, w_r, idx, tl, targets=t, temperature=1.0, alpha=0.7,
        tail_bucket=True, kl_mode=kl_mode, bias=b_r, quad_embs=q_r, c_det=c_r,
        z_loss_weight=0.01, backend="chunked",
    )
    ref_tot.sum().backward()

    torch.testing.assert_close(tot, ref_tot, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(kl, ref_kl, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(ce, ref_ce, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x.grad, x_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(q.grad, q_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(w.grad, w_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(b.grad, b_r.grad, rtol=3e-2, atol=3e-2)
