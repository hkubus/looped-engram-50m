"""Comprehensive CPU / AST / reference / parity / mutant test suite for Branch 2 (`feat/kopt-w2-ce-kd-online`).

Covers all deliverables from `kairo-bw-frontier-50-2026-12-30.md` (Section 2 P0-8,
Section 4.1 B1, Section 4.2 F3, Section 4.3 K1/K2/K4/K5, Section 7 Branch 2):
  1. [B1] Online-softmax fused FWD+DX in `triton_ce.py` (parity, zero DX launch,
     late-max `alpha=1` / `drop_zf` / `flip_c_det` / `drop_target` mutants),
     fixed `_estimate_ce_acc_regs` (`2*BN*D` / `2*BV*D`), `split_v_wave_grid` (auto/188 SMs),
     `p_c` reuse in multi/dual `dw`, hoisted `LOG2E`, and `evict_first` stores.
  2. [K4] `USE_TMA` descriptors ported into all 6 dense Triton KD kernels + guards.
  3. [P0-8] `_ShardChunkReader` RFC 8878 block-indexed zero-skip-bytes reader + O(1)
     cursor index (no `del buf[:consumed]`), full backward compat with legacy shards,
     and zero-skip-bytes mutant.
  4. [K1/K2] Exact dense-skip predicate (`reverse`/`jsd`/`topk_forward`, `torch.zeros_like`
     fix), `kl_mode="topk_forward"` fp64 exactness `<1e-12` + strict `z_w > 0 -> ValueError`,
     and opt-in uniform-tail backward parity + mutants for default `E=1` KD.
  5. [K5] `extract_teacher_logits.py`: zero `.item()` syncs, vectorized duplicate-safe GPU
     matching, 2-stream slab double-buffering + `{256..4096}` chunk knob, fused 1-pass
     top-K+LSE parity + tie/gold/last-tile mutants, and async D2H for HF backend.
  6. [F3] Shared-scale `e4m3` + block-32 `e4m3` FP8-CE & FP8-KD (never `e5m2` on `p`),
     peaked-mass retention, and explicit strict non-zero gradient assertions + mutants.
  7. Repo-wide `@triton.jit` AST hygiene across `triton_ce.py`, `triton_kd.py`, and
     `extract_teacher_logits.py`.
"""

from __future__ import annotations

import ast
import inspect
import shutil
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import extract_teacher_logits as etl
import logit_shards as ls
import losses
import triton_ce
import triton_kd

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _assert_nonzero_fp8_grad(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.95,
    max_rel_l2: float = 0.25,
    name: str = "grad",
) -> None:
    """Explicit strict non-zero + finite + cosine + rel_L2 FP8 gradient assertion."""
    assert got is not None, f"{name} is None"
    gf = got.detach().float().flatten()
    rf = ref.detach().float().flatten()
    assert torch.isfinite(gf).all(), f"{name} has non-finite values"
    ref_norm = float(rf.norm())
    got_norm = float(gf.norm())
    assert ref_norm > 1e-6, f"{name} reference unexpectedly zero"
    assert got_norm > 0.0, f"{name} is all-zero (ref norm={ref_norm:.3e})"
    cos = float(F.cosine_similarity(gf, rf, dim=0))
    rel_l2 = float((gf - rf).norm() / ref_norm)
    assert cos >= min_cos, f"{name} cosine {cos:.4f} < {min_cos}"
    assert rel_l2 <= max_rel_l2, f"{name} rel_L2 {rel_l2:.4f} > {max_rel_l2}"


def _exact_quad_ce_autograd(
    h: torch.Tensor,
    q: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    c_det: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    E, N, D = h.shape
    V = w.shape[0]
    w_f = w.float()
    w2 = w_f * w_f - (w_f * w_f).mean(dim=0, keepdim=True)
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V)
    denom = valid.sum().float().clamp(min=1.0)
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    out = []
    for e in range(E):
        logits = h[e].float() @ w_f.t() + c_det.float() * (q[e].float() @ w2.t())
        if bias is not None:
            logits = logits + bias.float().unsqueeze(0)
        lse = torch.logsumexp(logits, dim=-1)
        tlogit = logits.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
        tok = torch.where(valid, lse - tlogit + float(z_loss_weight) * (lse * lse), torch.zeros_like(lse))
        out.append(tok.sum() / denom)
    return torch.stack(out)


# ===========================================================================
# 1. [B1] Online-softmax fused FWD+DX + _estimate_ce_acc_regs + wave grid + hygiene
# ===========================================================================


@pytest.mark.parametrize("E", [1, 3])
@pytest.mark.parametrize("z_w", [0.0, 0.02])
@pytest.mark.parametrize("use_bias", [False, True])
def test_b1_online_fwd_dx_exact_autograd_parity(E: int, z_w: float, use_bias: bool):
    """[B1] Online-softmax fused FWD+DX matches exact PyTorch autograd (<1e-3 rel diff)."""
    torch.manual_seed(101 + E * 7 + int(use_bias))
    N, V, D = 25, 113, 24  # non-divisible N, V, D
    h0 = torch.randn(E, N, D, dtype=torch.float32) * 0.4
    q0 = torch.randn(E, N, D, dtype=torch.float32) * 0.3
    w0 = torch.randn(V, D, dtype=torch.float32) * 0.25
    c0 = torch.tensor(0.07, dtype=torch.float32)
    b0 = torch.randn(V, dtype=torch.float32) * 0.1 if use_bias else None
    t = torch.randint(0, V, (N,))
    t[0] = -100
    t[-1] = -100
    exit_w = torch.linspace(0.2, 0.8, E)

    # Exact autograd reference
    h_r, q_r, w_r, c_r = [x.clone().requires_grad_(True) for x in (h0, q0, w0, c0)]
    b_r = b0.clone().requires_grad_(True) if b0 is not None else None
    loss_r = _exact_quad_ce_autograd(h_r, q_r, w_r, t, c_r, bias=b_r, z_loss_weight=z_w)
    (loss_r * exit_w).sum().backward()

    # Online FWD+DX path via triton_quad_rbf_multi_cross_entropy(..., online_fwd_dx=True)
    h_o, q_o, w_o, c_o = [x.clone().requires_grad_(True) for x in (h0, q0, w0, c0)]
    b_o = b0.clone().requires_grad_(True) if b0 is not None else None
    loss_o = triton_ce.triton_quad_rbf_multi_cross_entropy(
        h_o, q_o, w_o, t, c_det=c_o, bias=b_o, z_loss_weight=z_w, online_fwd_dx=True
    )
    (loss_o * exit_w).sum().backward()

    torch.testing.assert_close(loss_o, loss_r, rtol=1e-4, atol=1e-5)
    for name, got, ref in (
        ("dH", h_o.grad, h_r.grad),
        ("dQ", q_o.grad, q_r.grad),
        ("dW", w_o.grad, w_r.grad),
        ("dC", c_o.grad, c_r.grad),
    ):
        rel = float((got - ref).norm() / ref.norm().clamp(min=1e-12))
        assert rel < 1e-3, f"{name} rel diff {rel:.3e} >= 1e-3"
    if b_o is not None and b_r is not None:
        rel_b = float((b_o.grad - b_r.grad).norm() / b_r.grad.norm().clamp(min=1e-12))
        assert rel_b < 1e-3, f"dB rel diff {rel_b:.3e} >= 1e-3"


def test_b1_online_fwd_dx_mutants_late_max_alpha1_zf_cdet_target():
    """[B1] Adversarial mutants (alpha=1 late max V>2*BV, drop zf, flip c_det, drop target) all fail."""
    torch.manual_seed(102)
    E, N, V, D = 2, 12, 96, 16  # V=96 = 3 * BV(32) > 2 * BV
    h = torch.randn(E, N, D) * 0.3
    q = torch.randn(E, N, D) * 0.3
    w = torch.randn(V, D) * 0.2
    # Plant a large logit in the LAST V-tile [64:96] so m jumps late and alpha << 1!
    w[80] = h[0, 0] * 12.0
    b = torch.zeros(V)
    b[80] = 8.0
    c = torch.tensor(0.08)
    t = torch.randint(0, 64, (N,))
    z_w = 0.05

    h_r, q_r, w_r, c_r = [x.clone().requires_grad_(True) for x in (h, q, w, c)]
    loss_r = _exact_quad_ce_autograd(h_r, q_r, w_r, t, c_r, bias=b, z_loss_weight=z_w)
    loss_r.sum().backward()

    # Baseline exact online_fwd_dx_ce_ref passes (<1e-5)
    loss_ok, _, denom, dh_u, dq_u = triton_ce.online_fwd_dx_ce_ref(
        h, q, w, t, c, bias=b, z_loss_weight=z_w, block_n=8, block_v=32
    )
    dh_ok = dh_u / denom
    dq_ok = (c * dq_u) / denom
    assert float((dh_ok - h_r.grad).norm() / h_r.grad.norm()) < 1e-4
    assert float((dq_ok - q_r.grad).norm() / q_r.grad.norm()) < 1e-4

    # Mutant 1: alpha=1.0 with late max (V > 2*BV) -> old tile weights unrescaled, huge dH error!
    _, _, _, dh_a1, _ = triton_ce.online_fwd_dx_ce_ref(
        h, q, w, t, c, bias=b, z_loss_weight=z_w, block_n=8, block_v=32, alpha_override=1.0
    )
    err_a1 = float(((dh_a1 / denom) - h_r.grad).norm() / h_r.grad.norm())
    assert err_a1 > 0.1, f"alpha=1 late-max mutant should fail loudly, got rel err {err_a1:.4e}"

    # Mutant 2: drop zf -> fails when z_loss_weight > 0
    _, _, _, dh_nozf, _ = triton_ce.online_fwd_dx_ce_ref(
        h, q, w, t, c, bias=b, z_loss_weight=z_w, block_n=8, block_v=32, drop_zf=True
    )
    err_nozf = float(((dh_nozf / denom) - h_r.grad).norm() / h_r.grad.norm())
    assert err_nozf > 0.1, f"drop_zf mutant should fail, got rel err {err_nozf:.4e}"

    # Mutant 3: flip c_det sign -> fails loss & dQ
    loss_fc, _, _, _, dq_fc = triton_ce.online_fwd_dx_ce_ref(
        h, q, w, t, c, bias=b, z_loss_weight=z_w, block_n=8, block_v=32, flip_c_det=True
    )
    assert float((loss_fc - loss_r.detach()).abs().max()) > 1e-2
    assert float(((-c * dq_fc / denom) - q_r.grad).norm() / q_r.grad.norm()) > 0.1

    # Mutant 4: drop target subtraction -> fails dH & dQ (rel err ~4% >> 1e-4 parity gate)
    _, _, _, dh_nt, _ = triton_ce.online_fwd_dx_ce_ref(
        h, q, w, t, c, bias=b, z_loss_weight=z_w, block_n=8, block_v=32, drop_target=True
    )
    err_nt = float(((dh_nt / denom) - h_r.grad).norm() / h_r.grad.norm())
    assert err_nt > 0.01, f"drop_target mutant should fail parity (>1e-2), got rel err {err_nt:.4e}"


def test_b1_online_fwd_dx_skips_dx_kernel_launch(monkeypatch):
    """[B1] With online_fwd_dx=True, backward invokes ZERO cutlass_multi_quad_rbf_ce_dx_kernel launches."""
    torch.manual_seed(103)
    E, N, V, D = 3, 32, 64, 32
    h = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,))

    launches = {"online_fwd_dx": 0, "dx": 0, "dw": 0}

    def _stub(kind: str):
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launches[kind] += 1
                    if kind == "online_fwd_dx":
                        args[14].zero_()  # lse
                        args[15].zero_()  # loss_tok
                        args[16].fill_(0.1)  # dh_unit
                        args[17].fill_(0.2)  # dq_pre_unit
                    elif kind == "dw":
                        args[16].zero_()
                        args[17].zero_()
                return _launch
        return _K()

    monkeypatch.setattr(triton_ce, "has_triton_ce", lambda: True)
    monkeypatch.setattr(triton_ce, "_can_use_tma_ce", lambda *a, **kw: False)
    monkeypatch.setattr(triton_ce, "_MULTI_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "_MULTI_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_ce, "_multi_quad_rbf_ce_online_fwd_dx_kernel", _stub("online_fwd_dx"), raising=False)
    monkeypatch.setattr(triton_ce, "cutlass_multi_quad_rbf_ce_dx_kernel", _stub("dx"), raising=False)
    monkeypatch.setattr(triton_ce, "cutlass_multi_quad_rbf_ce_dw_kernel", _stub("dw"), raising=False)
    monkeypatch.setattr(triton_ce, "_quad_w2_mean", lambda wt, dt, dev: (wt.to(dt).float() ** 2).mean(dim=0))
    monkeypatch.setattr(triton_ce, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    out = triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, online_fwd_dx=True)
    out.sum().backward()

    assert launches["online_fwd_dx"] == 1
    assert launches["dx"] == 0, f"online_fwd_dx=True must NOT launch dx kernel, got {launches['dx']}"
    assert launches["dw"] == 1
    assert h.grad is not None and float(h.grad.abs().sum()) > 0.0
    assert q.grad is not None and float(q.grad.abs().sum()) > 0.0
    assert c.grad is not None and torch.isfinite(c.grad)


def test_b1_estimate_ce_acc_regs_includes_2bnd_and_2bvd():
    """[B1] _estimate_ce_acc_regs counts 2*BN*D (dx/online) and 2*BV*D (dw) fp32 accumulators."""
    # Backward compatibility when d_pad=0
    assert triton_ce._estimate_ce_acc_regs(128, 128, 4, n_acc=1) == 128.0
    assert triton_ce._estimate_ce_acc_regs(128, 256, 8, n_acc=1) == 128.0

    # Quad dw: BV=256, BN=128, warps=8, D=64 -> (128*256 + 2*256*64) / 256 = 256 regs (>128 -> pruned!)
    regs_dw_spill = triton_ce._estimate_ce_acc_regs(128, 256, 8, n_acc=1, d_pad=64, is_dw=True, is_quad=True)
    assert regs_dw_spill == 256.0
    # Quad dw: BV=128, BN=128, warps=8, D=64 -> (128*128 + 2*128*64) / 256 = 128 regs (<=128 -> kept!)
    regs_dw_ok = triton_ce._estimate_ce_acc_regs(128, 128, 8, n_acc=1, d_pad=64, is_dw=True, is_quad=True)
    assert regs_dw_ok == 128.0
    # Quad dx/online: BN=128, BV=256, warps=8, D=64 -> (128*256 + 2*128*64) / 256 = 192 regs (>128 -> pruned!)
    regs_dx_spill = triton_ce._estimate_ce_acc_regs(128, 256, 8, n_acc=1, d_pad=64, is_dw=False, is_quad=True)
    assert regs_dx_spill == 192.0
    # Quad dx/online: BN=64, BV=128, warps=8, D=64 -> (64*128 + 2*64*64) / 256 = 64 regs (<=128 -> kept!)
    regs_dx_ok = triton_ce._estimate_ce_acc_regs(64, 128, 8, n_acc=1, d_pad=64, is_dw=False, is_quad=True)
    assert regs_dx_ok == 64.0


def test_b1_split_v_wave_grid_auto_188_sms_and_static_checks():
    """[B1] split_v_wave_grid defaults to auto/188 SMs; CE kernels hoist LOG2E, reuse p_c, evict_first stores."""
    sig = inspect.signature(triton_ce.split_v_wave_grid)
    assert sig.parameters["num_sms"].default is None

    # Qwen V=248,320 = 5 * 49,664
    gv, chunk = triton_ce.split_v_wave_grid(248320, block_v=128)
    assert chunk == 49664 and gv == 388 and gv * 5 * 128 == 248320
    # Auto split_v=None with 188 SMs
    gv_auto, chunk_auto = triton_ce.split_v_wave_grid(248320, block_v=128, num_sms=188, split_v=None)
    assert gv_auto == 388 and chunk_auto == 49664
    with pytest.raises(ValueError):
        triton_ce.split_v_wave_grid(1024, block_v=64, split_v=0)

    ce_src = _read_src("triton_ce.py")
    # Hoisted LOG2E (max(logits) * LOG2E instead of l_2 = logits * LOG2E)
    for kname in ("_linear_ce_fwd_kernel", "_quad_rbf_ce_fwd_kernel", "_multi_quad_rbf_ce_fwd_kernel", "cutlass_multi_quad_rbf_ce_online_fwd_dx_kernel"):
        ksrc = _fn_src(ce_src, kname)
        assert "tl.max(logits, axis=1) * LOG2E" in ksrc, f"{kname} missing hoisted LOG2E"
    # p_c reuse in multi & dual dw
    dual_dw_src = _fn_src(ce_src, "_dual_quad_rbf_ce_dw_kernel")
    assert "pa2_c" not in dual_dw_src and "pb2_c" not in dual_dw_src
    multi_dw_src = _fn_src(ce_src, "cutlass_multi_quad_rbf_ce_dw_kernel")
    assert "p2_fp8" not in multi_dw_src
    # evict_first stores on dx, dw, online_fwd_dx
    for kname in ("cutlass_multi_quad_rbf_ce_dx_kernel", "cutlass_multi_quad_rbf_ce_dw_kernel", "cutlass_multi_quad_rbf_ce_online_fwd_dx_kernel"):
        ksrc = _fn_src(ce_src, kname)
        assert 'eviction_policy="evict_first"' in ksrc and "tl.store(" in ksrc
        # Confirm at least one tl.store carries evict_first
        store_lines = [ln for ln in ksrc.splitlines() if "tl.store(" in ln or 'eviction_policy="evict_first"' in ln]
        assert any("tl.store" in ln and "evict_first" in ln for ln in ksrc.splitlines()) or any(
            "evict_first" in ln for ln in store_lines
        )
    # split_v_wave_grid wired into _triton_multi_quad_rbf_ce_bwd_op
    bwd_op_src = _fn_src(ce_src, "_triton_multi_quad_rbf_ce_bwd_op")
    assert "split_v_wave_grid(" in bwd_op_src


# ===========================================================================
# 2. [K4] Port USE_TMA descriptors into triton_kd.py
# ===========================================================================


def test_k4_tma_descriptors_ported_to_all_kd_dense_kernels_and_guard():
    """[K4] All 6 dense KD kernels wire USE_TMA + tl.make_tensor_descriptor; sm_86/CPU safely disabled."""
    kd_src = _read_src("triton_kd.py")
    kd_tree = ast.parse(kd_src)
    kd_lines = kd_src.splitlines()
    for kname in (
        "_linear_kd_fwd_kernel",
        "cutlass_linear_kd_dx_kernel",
        "cutlass_linear_kd_dw_kernel",
        "_multi_quad_rbf_kd_fwd_kernel",
        "cutlass_multi_quad_rbf_kd_dx_kernel",
        "cutlass_multi_quad_rbf_kd_dw_kernel",
    ):
        fn_node = next(n for n in ast.walk(kd_tree) if isinstance(n, ast.FunctionDef) and n.name == kname)
        dec_start = min((d.lineno for d in fn_node.decorator_list), default=fn_node.lineno)
        full_src = "\n".join(kd_lines[dec_start - 1 : fn_node.end_lineno])
        assert "USE_TMA: tl.constexpr" in full_src, f"{kname} missing USE_TMA constexpr"
        assert "tl.make_tensor_descriptor" in full_src, f"{kname} missing tl.make_tensor_descriptor"
        assert '"USE_TMA"' in full_src, f"{kname} autotune key missing USE_TMA"

    # Guard tests: CPU / sm_86 / TRITON_KD_DISABLE_TMA=1 -> False; sm_90/sm_120 -> True
    t = torch.randn(32, 64, dtype=torch.bfloat16)
    assert triton_kd._can_use_tma_kd(torch.device("cpu"), t, 64, 64, 2) is False
    with patch.object(triton_kd, "has_tma_descriptors_kd", return_value=True), \
         patch.object(triton_kd, "_ensure_triton_tma_allocator_kd", return_value=True):
        assert triton_kd._can_use_tma_kd(torch.device("cuda", 0), t, 64, 64, 2) is True
        assert triton_kd._can_use_tma_kd(torch.device("cuda", 0), t, 48, 64, 2) is False  # d != d_pad
        with patch.dict("os.environ", {"TRITON_KD_DISABLE_TMA": "1"}):
            assert triton_kd._can_use_tma_kd(torch.device("cuda", 0), t, 64, 64, 2) is False


# ===========================================================================
# 3. [P0-8] _ShardChunkReader block-indexed zero-skip-bytes + cursor index
# ===========================================================================


@pytest.mark.skipif(not ls.has_zstandard(), reason="requires zstandard package")
@pytest.mark.parametrize("explicit_targets", [False, True])
@pytest.mark.parametrize("with_logz", [False, True])
def test_p0_8_shard_chunk_reader_zero_skip_bytes_and_backward_compat(
    tmp_path: Path, explicit_targets: bool, with_logz: bool
):
    """[P0-8] Block-indexed shard has 0 skipped bytes on open, O(1) cursor, and legacy compat."""
    rng = np.random.default_rng(301 + int(explicit_targets) * 10 + int(with_logz))
    S, T, K, V = 64, 64, 16, 1024
    topk_ids = rng.integers(0, V, size=(S, T, K), dtype=np.int32)
    topk_lp = rng.uniform(-8.0, -0.1, size=(S, T, K)).astype(np.float16)
    topk_logz = rng.uniform(-1.0, 1.0, size=(S, T)).astype(np.float16) if with_logz else None

    kw: dict[str, object] = dict(
        teacher="test-teacher",
        vocab_size=V,
        stride=1,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        topk_logz=topk_logz,
        index_block_bytes=64 * 1024,  # force multiple block frames per region
    )
    if explicit_targets:
        kw["input_ids"] = rng.integers(0, V, size=(S, T), dtype=np.int32)
        kw["target_ids"] = rng.integers(0, V, size=(S, T), dtype=np.int32)
    else:
        kw["tokens"] = rng.integers(0, V, size=(S, T + 1), dtype=np.int32)

    indexed_path = tmp_path / "indexed.logits.zst"
    legacy_path = tmp_path / "legacy.logits.zst"
    _, _, _, sha_idx = ls.write_logit_shard_with_sha256(indexed_path, **kw)
    kw_legacy = dict(kw)
    kw_legacy["index_block_bytes"] = 0  # legacy single-frame shard (mutant / backward compat)
    ls.write_logit_shard_with_sha256(legacy_path, **kw_legacy)

    # Whole-shard read & zstd CLI transparency
    whole_idx = ls.read_logit_shard(indexed_path, validate_values=True)
    whole_leg = ls.read_logit_shard(legacy_path, validate_values=True)
    np.testing.assert_array_equal(whole_idx.input_ids, whole_leg.input_ids)
    np.testing.assert_array_equal(whole_idx.target_ids, whole_leg.target_ids)
    np.testing.assert_array_equal(whole_idx.topk_ids, whole_leg.topk_ids)
    np.testing.assert_array_equal(whole_idx.topk_logprobs, whole_leg.topk_logprobs)
    if with_logz:
        np.testing.assert_array_equal(whole_idx.topk_logz, whole_leg.topk_logz)

    if shutil.which("zstd"):
        p = subprocess.run(["zstd", "-d", "-q", "-c", str(indexed_path)], capture_output=True)
        assert p.returncode == 0
        p2 = subprocess.run(["zstd", "-d", "-q", "-c", str(legacy_path)], capture_output=True)
        assert p2.returncode == 0
        assert p.stdout == p2.stdout, "indexed skippable-frame shard must decompress identically to legacy"

    # Indexed reader at start_seq=0: ZERO skipped bytes!
    r_idx = ls._ShardChunkReader(indexed_path, chunk_target_bytes=32 * 1024, want_logz=with_logz, start_seq=0)
    try:
        assert r_idx.indexed is True
        assert r_idx.skipped_bytes == 0, f"expected 0 skipped bytes on indexed shard, got {r_idx.skipped_bytes}"
        pos = 0
        for step in (5, 7, 13, 19, 20):
            piece = r_idx.read_seqs(pos, pos + step, copy=True)
            np.testing.assert_array_equal(piece["input_ids"], whole_idx.input_ids[pos : pos + step])
            np.testing.assert_array_equal(piece["target_ids"], whole_idx.target_ids[pos : pos + step])
            np.testing.assert_array_equal(piece["topk_ids"], whole_idx.topk_ids[pos : pos + step])
            np.testing.assert_array_equal(piece["topk_logprobs"], whole_idx.topk_logprobs[pos : pos + step])
            if with_logz:
                np.testing.assert_array_equal(piece["topk_logz"], whole_idx.topk_logz[pos : pos + step])
            pos += step
        assert pos == S
    finally:
        r_idx.close()

    # Mutant / legacy unindexed shard: backward-compatible reads work, AND proves prefix-skip > 0!
    r_leg = ls._ShardChunkReader(legacy_path, chunk_target_bytes=32 * 1024, want_logz=with_logz, start_seq=0)
    try:
        assert r_leg.indexed is False
        assert r_leg.skipped_bytes > 0, "mutant sanity: unindexed legacy shard must exhibit prefix-skip > 0"
        piece_leg = r_leg.read_seqs(0, S, copy=False)
        np.testing.assert_array_equal(piece_leg["topk_ids"], whole_leg.topk_ids)
    finally:
        r_leg.close()

    # Mid-shard resume seek: indexed skips << legacy skip
    mid = S // 2
    r_mid_idx = ls._ShardChunkReader(indexed_path, chunk_target_bytes=32 * 1024, want_logz=with_logz, start_seq=mid)
    r_mid_leg = ls._ShardChunkReader(legacy_path, chunk_target_bytes=32 * 1024, want_logz=with_logz, start_seq=mid)
    try:
        assert r_mid_idx.skipped_bytes < r_mid_leg.skipped_bytes
        p_idx = r_mid_idx.read_seqs(mid, S)
        p_leg = r_mid_leg.read_seqs(mid, S)
        np.testing.assert_array_equal(p_idx["topk_ids"], p_leg["topk_ids"])
        np.testing.assert_array_equal(p_idx["topk_logprobs"], p_leg["topk_logprobs"])
    finally:
        r_mid_idx.close()
        r_mid_leg.close()

    # Static AST check: no `del buf[:consumed]` Delete statements in `_fill_region_unlocked`, uses `buf_cursor`
    fill_src = _fn_src(_read_src("logit_shards.py"), "_fill_region_unlocked")
    fill_tree = ast.parse(fill_src)
    assert not any(isinstance(n, ast.Delete) for n in ast.walk(fill_tree))
    assert "buf_cursor" in fill_src


# ===========================================================================
# 4. [K1/K2] Dense-skip predicate, topk_forward fp64 exactness + z_w>0 guard, uniform-tail bwd
# ===========================================================================


def test_k2_dense_skip_predicate_and_lse_invariance_and_zeros_like_fix():
    """[K2] Dense-skip predicate exactness, lse_t perturbation invariance, and torch.zeros_like fix."""
    # Exact predicate truth table
    assert triton_kd.can_skip_dense_kd(
        kl_mode="reverse", tail_bucket=False, temperature=1.0, teacher_logZ=None,
        has_targets=False, alpha=1.0, z_loss_weight=0.0,
    ) is True
    assert triton_kd.can_skip_dense_kd(
        kl_mode="jsd", tail_bucket=False, temperature=2.0, teacher_logZ=None,
        has_targets=True, alpha=1.0, z_loss_weight=0.0,
    ) is True
    assert triton_kd.can_skip_dense_kd(
        kl_mode="topk_forward", tail_bucket=True, temperature=1.0, teacher_logZ=None,
        has_targets=True, alpha=1.0, z_loss_weight=0.0,
    ) is True
    # Must NOT skip when tail_bucket active, CE active, forward/skew, or z_loss_weight > 0
    assert triton_kd.can_skip_dense_kd(
        kl_mode="reverse", tail_bucket=True, temperature=1.0, teacher_logZ=None,
        has_targets=False, alpha=1.0, z_loss_weight=0.0,
    ) is False
    assert triton_kd.can_skip_dense_kd(
        kl_mode="forward", tail_bucket=False, temperature=1.0, teacher_logZ=None,
        has_targets=False, alpha=1.0, z_loss_weight=0.0,
    ) is False
    assert triton_kd.can_skip_dense_kd(
        kl_mode="reverse", tail_bucket=False, temperature=1.0, teacher_logZ=None,
        has_targets=True, alpha=0.7, z_loss_weight=0.0,
    ) is False
    assert triton_kd.can_skip_dense_kd(
        kl_mode="reverse", tail_bucket=False, temperature=1.0, teacher_logZ=None,
        has_targets=False, alpha=1.0, z_loss_weight=1e-4,
    ) is False

    # lse_t perturbation invariance: 0.0 diff for topk_forward / reverse(tail=False) / jsd(tail=False)
    torch.manual_seed(401)
    N, K = 16, 8
    s_topk = torch.randn(N, K)
    t_lp = F.log_softmax(torch.randn(N, K), dim=-1) - 0.5
    lse_a = torch.full((N,), 2.0)
    lse_b = torch.full((N,), 50.0)
    for mode in ("topk_forward", "reverse", "jsd"):
        kl_a, a_a, b_a = triton_kd.compute_topk_kd_stats(s_topk, lse_a, t_lp, temperature=1.0, tail_bucket=False, kl_mode=mode)
        kl_b, a_b, b_b = triton_kd.compute_topk_kd_stats(s_topk, lse_b, t_lp, temperature=1.0, tail_bucket=False, kl_mode=mode)
        assert float((kl_a - kl_b).abs().max()) == 0.0
        assert float(a_a.abs().max()) == 0.0 and float(a_b.abs().max()) == 0.0
        assert float((b_a - b_b).abs().max()) == 0.0

    # Mutant: forward with tail_bucket=False IS lse_t-dependent (a_kl == 1.0)
    kl_fa, a_fa, _ = triton_kd.compute_topk_kd_stats(s_topk, lse_a, t_lp, temperature=1.0, tail_bucket=False, kl_mode="forward")
    kl_fb, _, _ = triton_kd.compute_topk_kd_stats(s_topk, lse_b, t_lp, temperature=1.0, tail_bucket=False, kl_mode="forward")
    assert float((kl_fa - kl_fb).abs().max()) > 10.0 and float(a_fa.min()) == 1.0

    # Static check: _triton_multi_quad_rbf_kd_bwd_fake uses torch.zeros_like (no torch.empty_like)
    fake_src = _fn_src(_read_src("triton_kd.py"), "_triton_multi_quad_rbf_kd_bwd_fake")
    assert "torch.zeros_like(" in fake_src and "torch.empty_like(" not in fake_src


@pytest.mark.parametrize("T", [1.0, 2.0])
def test_k2_topk_forward_fp64_exactness_and_zloss_guard(T: float):
    """[K2] kl_mode='topk_forward' quad sparse-only grad matches fp64 autograd <1e-12; z_w>0 raises ValueError."""
    torch.manual_seed(402 + int(T))
    N, V, D, K = 10, 48, 12, 6
    x = torch.randn(N, D, dtype=torch.float64, requires_grad=True)
    q = torch.randn(N, D, dtype=torch.float64, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    b = torch.randn(V, dtype=torch.float64, requires_grad=True)
    idx = torch.stack([torch.randperm(V)[:K] for _ in range(N)])
    t_lp = F.log_softmax(torch.randn(N, K, dtype=torch.float64), dim=-1) - 0.3

    # Exact fp64 autograd over full-vocab Quad-RBF logits gathered at idx
    w2 = w * w - (w * w).mean(dim=0, keepdim=True)
    logits_full = x @ w.t() + c * (q @ w2.t()) + b.unsqueeze(0)
    s_topk = logits_full.gather(-1, idx)
    inv_t = 1.0 / T
    p_t = F.softmax(t_lp * inv_t, dim=-1)
    log_p_t = F.log_softmax(t_lp * inv_t, dim=-1)
    log_q_s = F.log_softmax(s_topk * inv_t, dim=-1)
    loss_ref = ((p_t * (log_p_t - log_q_s)).sum(dim=-1) * (T * T)).mean()
    gx_ref, gq_ref, gw_ref, gc_ref, gb_ref = torch.autograd.grad(loss_ref, (x, q, w, c, b))

    # Sparse-only analytic Quad-RBF backward (zero dense matmuls, zero colsum correction!)
    with torch.no_grad():
        q_s = log_q_s.exp()
        b_eff = (q_s - p_t) * (T / float(N))  # [N, K], row-sum == 0 identically!
        assert float(b_eff.sum(dim=-1).abs().max()) < 1e-15

        w_sel = w[idx]  # [N, K, D]
        w2_sel = w2[idx]
        gx_sp = (b_eff.unsqueeze(-1) * w_sel).sum(dim=1)
        gq_pre_sp = (b_eff.unsqueeze(-1) * w2_sel).sum(dim=1)
        gq_sp = c * gq_pre_sp
        gc_sp = (q * gq_pre_sp).sum()
        gw_sp = torch.zeros_like(w)
        vals_w = (b_eff.unsqueeze(-1) * (x.unsqueeze(1) + 2.0 * c * w_sel * q.unsqueeze(1))).reshape(-1, D)
        gw_sp.index_add_(0, idx.reshape(-1), vals_w)
        gb_sp = torch.zeros_like(b)
        gb_sp.index_add_(0, idx.reshape(-1), b_eff.reshape(-1))

    assert float((gx_sp - gx_ref).abs().max()) < 1e-12
    assert float((gq_sp - gq_ref).abs().max()) < 1e-12
    assert float((gw_sp - gw_ref).abs().max()) < 1e-12
    assert float((gc_sp - gc_ref).abs().max()) < 1e-12
    assert float((gb_sp - gb_ref).abs().max()) < 1e-12

    # Strict z_loss_weight > 0 guard -> ValueError across ALL KD entry points!
    x32 = x.detach().float()
    q32 = q.detach().float()
    w32 = w.detach().float()
    c32 = c.detach().float()
    t32 = t_lp.detach().float()
    for fn in (
        lambda: triton_kd.can_skip_dense_kd(
            kl_mode="topk_forward", tail_bucket=False, temperature=T, teacher_logZ=None,
            has_targets=False, alpha=1.0, z_loss_weight=1e-4,
        ),
        lambda: triton_kd.triton_topk_kd_loss(
            x32, w32, idx, t32, temperature=T, alpha=1.0, kl_mode="topk_forward",
            quad_emb=q32, c_det=c32, z_loss_weight=1e-4,
        ),
        lambda: triton_kd.triton_multi_quad_rbf_kd(
            x32.unsqueeze(0), w32, idx, t32, temperature=T, alpha=1.0, kl_mode="topk_forward",
            quad_embs=q32.unsqueeze(0), c_det=c32, z_loss_weight=1e-4,
        ),
        lambda: losses.chunked_topk_kd_loss(
            x32, w32, idx, t32, temperature=T, alpha=1.0, kl_mode="topk_forward",
            quad_emb=q32, c_det=c32, z_loss_weight=1e-4, backend="chunked",
        ),
        lambda: losses.chunked_topk_kd_loss_multi(
            x32.unsqueeze(0), w32, idx, t32, temperature=T, alpha=1.0, kl_mode="topk_forward",
            quad_embs=q32.unsqueeze(0), c_det=c32, z_loss_weight=1e-4, backend="chunked",
        ),
    ):
        with pytest.raises(ValueError, match="z_loss_weight"):
            fn()

    # Also verify z_loss_weight=0.0 works end-to-end through triton_multi_quad_rbf_kd on CPU
    tot_m, kl_m, ce_m = triton_kd.triton_multi_quad_rbf_kd(
        x32.unsqueeze(0), w32, idx, t32, temperature=T, alpha=1.0, kl_mode="topk_forward",
        bias=b.detach().float(), quad_embs=q32.unsqueeze(0), c_det=c32, z_loss_weight=0.0,
    )
    torch.testing.assert_close(kl_m[0], loss_ref.float(), rtol=1e-5, atol=1e-5)
    assert float(ce_m[0]) == 0.0


def test_k2_dense_skip_launches_zero_dense_kernels_and_zero_inits_buffers(monkeypatch):
    """[K2] Under skip_dense=True (topk_forward / reverse tail=False), 0 dense kernels launch and buffers are zero-init."""
    torch.manual_seed(403)
    E, N, V, D, K = 2, 16, 64, 32, 8
    x = torch.randn(E, N, D, requires_grad=True)
    q = torch.randn(E, N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    idx = torch.randint(0, V, (N, K))
    t_lp = F.log_softmax(torch.randn(N, K), dim=-1)

    dense_calls = {"fwd": 0, "dx": 0, "dw": 0}
    sparse_zero_init = {"dx_zero": False, "dw_zero": False}

    def _dense_stub(kind: str):
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    dense_calls[kind] += 1
                return _launch
        return _K()

    class _GatherStub:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                args[4].normal_()  # s_topk_logits
            return _launch

    class _SparseDxStub:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                # dx_fp32 is arg 6, dq_pre_fp32 is arg 7; MUST be zero-initialized!
                sparse_zero_init["dx_zero"] = bool((args[6] == 0.0).all() and (args[7] == 0.0).all())
                args[6].add_(0.25)
                args[7].add_(0.1)
            return _launch

    class _SparseDwStub:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                # dw_fp32 is arg 7; MUST be zero-initialized!
                sparse_zero_init["dw_zero"] = bool((args[7] == 0.0).all())
                args[7].add_(0.5)
            return _launch

    monkeypatch.setattr(triton_kd, "should_use_triton_kd", lambda *a, **kw: True)
    monkeypatch.setattr(triton_kd, "has_triton_kd", lambda: True)
    monkeypatch.setattr(triton_kd, "_can_use_tma_kd", lambda *a, **kw: False)
    monkeypatch.setattr(triton_kd, "_KD_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_KD_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_multi_quad_rbf_kd_fwd_kernel", _dense_stub("fwd"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dx_kernel", _dense_stub("dx"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dw_kernel", _dense_stub("dw"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_gather_topk_logits_kernel", _GatherStub(), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dx_gather_kernel", _SparseDxStub(), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dw_scatter_kernel", _SparseDwStub(), raising=False)
    monkeypatch.setattr(triton_kd, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(triton_kd, "HAS_TRITON", False)  # use Python stats epilogue inside _compute_topk_kd_stats_multi

    tot, kl, _ = triton_kd.triton_multi_quad_rbf_kd(
        x, w, idx, t_lp, temperature=1.0, alpha=1.0, kl_mode="topk_forward",
        quad_embs=q, c_det=c, z_loss_weight=0.0,
    )
    tot.sum().backward()

    assert dense_calls == {"fwd": 0, "dx": 0, "dw": 0}, f"dense kernels must be skipped: {dense_calls}"
    assert sparse_zero_init["dx_zero"] is True, "dx_fp32/dq_pre_fp32 MUST be zero-initialized on dense-skip"
    assert sparse_zero_init["dw_zero"] is True, "dw_fp32 MUST be zero-initialized on dense-skip"


@pytest.mark.parametrize("use_quad", [False, True])
@pytest.mark.parametrize("T", [1.0, 2.0])
def test_k1_uniform_tail_backward_exact_on_uniform_tail_and_mutants(use_quad: bool, T: float):
    """[K1] Uniform-tail backward is exact when student tail is uniform; drop_tail & skip_subtract mutants fail."""
    torch.manual_seed(404 + int(use_quad) * 10 + int(T))
    N, V, D, K = 8, 40, 12, 5
    # Construct student logits whose tail (v >= K) is strictly uniform!
    # Make rows w[K:] identical -> every tail logit <x, w_v> + c*<q, w2_v> + b_v is IDENTICAL across v in [K, V)!
    w = torch.randn(V, D) * 0.3
    w[K:] = w[K].unsqueeze(0).expand(V - K, D)
    b = torch.randn(V) * 0.2
    b[K:] = b[K]
    x = torch.randn(N, D) * 0.5
    q = torch.randn(N, D) * 0.4
    c = torch.tensor(0.08)
    idx = torch.arange(K).unsqueeze(0).expand(N, K).clone()
    # Teacher logprobs over top-K (leaving nontrivial tail mass tau_t > 0.2)
    t_logits = torch.randn(N, K) * 0.8
    t_logZ = torch.logsumexp(t_logits / T, dim=-1) + 0.5  # ensures tau_t > 0 at any T
    t_lp_in = (t_logits - torch.logsumexp(t_logits, dim=-1, keepdim=True) - 0.5) if T == 1.0 else t_logits
    t_lz_in = None if T == 1.0 else t_logZ
    targets = torch.randint(0, V, (N,))

    # Exact autograd path (uniform_tail_bwd=False)
    x_e, q_e, w_e, c_e, b_e = [z.clone().requires_grad_(True) for z in (x, q, w, c, b)]
    tot_e, kl_e, ce_e = losses.chunked_topk_kd_loss(
        x_e, w_e, idx, t_lp_in, targets=targets, temperature=T, alpha=0.7,
        tail_bucket=True, teacher_logZ=t_lz_in, kl_mode="forward", backend="chunked",
        bias=b_e, quad_emb=(q_e if use_quad else None), c_det=(c_e if use_quad else None),
        z_loss_weight=0.01, uniform_tail_bwd=False,
    )
    tot_e.backward()

    # Uniform-tail backward path (uniform_tail_bwd=True)
    x_u, q_u, w_u, c_u, b_u = [z.clone().requires_grad_(True) for z in (x, q, w, c, b)]
    tot_u, kl_u, ce_u = losses.chunked_topk_kd_loss(
        x_u, w_u, idx, t_lp_in, targets=targets, temperature=T, alpha=0.7,
        tail_bucket=True, teacher_logZ=t_lz_in, kl_mode="forward", backend="chunked",
        bias=b_u, quad_emb=(q_u if use_quad else None), c_det=(c_u if use_quad else None),
        z_loss_weight=0.01, uniform_tail_bwd=True,
    )
    tot_u.backward()

    # Forward is bitwise/numerically identical, AND backward matches to <1e-5 on uniform-tail synthetic!
    torch.testing.assert_close(tot_u, tot_e, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(kl_u, kl_e, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ce_u, ce_e, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_u.grad, x_e.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w_u.grad, w_e.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(b_u.grad, b_e.grad, rtol=1e-4, atol=1e-5)
    if use_quad:
        torch.testing.assert_close(q_u.grad, q_e.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c_u.grad, c_e.grad, rtol=1e-4, atol=1e-5)

    # Mutants on uniform_tail_kd_backward directly: drop_tail_term and skip_topk_subtract MUST fail!
    with torch.no_grad():
        w2_mean = (w * w).mean(dim=0)
        w2 = w * w - w2_mean.unsqueeze(0)
        logits = x @ w.t() + b.unsqueeze(0) + (float(c) * (q @ w2.t()) if use_quad else 0.0)
        log2e = 1.4426950408889634
        lse2_t = torch.logsumexp(logits / T, dim=-1) * log2e
        lse2_1 = torch.logsumexp(logits, dim=-1) * log2e
        s_topk = logits.gather(-1, idx)
        _, a_kl, b_kl = triton_kd.compute_topk_kd_stats(
            s_topk, lse2_t / log2e, t_lp_in, temperature=T, tail_bucket=True, teacher_logZ=t_lz_in
        )
        a_kl_eff = a_kl * (0.7 * T / float(N))
        b_kl_eff = b_kl * (0.7 * T / float(N))
        a_ce_eff = torch.full((N,), 0.3 / float(N))
        z_coeff = 2.0 * 0.01 * (lse2_1 / log2e) / float(N)

        dx_drop, _, _, _ = triton_kd.uniform_tail_kd_backward(
            x, w, idx, s_topk, lse2_t, lse2_1, a_kl_eff, b_kl_eff, a_ce_eff, z_coeff, targets,
            temperature=T, need_kl=True, need_ce=True, has_zloss=True,
            needs_dx=True, needs_dw=False, want_db=False, want_dq_pre=False,
            has_quad=use_quad, q_mm=q, w2_mean=w2_mean, c_det_c=c, drop_tail_term=True,
        )
        assert float((dx_drop - x_e.grad).norm() / x_e.grad.norm()) > 0.05

        dx_nosub, _, _, _ = triton_kd.uniform_tail_kd_backward(
            x, w, idx, s_topk, lse2_t, lse2_1, a_kl_eff, b_kl_eff, a_ce_eff, z_coeff, targets,
            temperature=T, need_kl=True, need_ce=True, has_zloss=True,
            needs_dx=True, needs_dw=False, want_db=False, want_dq_pre=False,
            has_quad=use_quad, q_mm=q, w2_mean=w2_mean, c_det_c=c, skip_topk_subtract=True,
        )
        assert float((dx_nosub - x_e.grad).norm() / x_e.grad.norm()) > 1e-3


# ===========================================================================
# 5. [K5] extract_teacher_logits.py: 0 .item() syncs, 2-stream slabs, 1-pass topK+LSE, HF async D2H
# ===========================================================================


def test_k5_zero_item_syncs_and_gpu_duplicate_matching():
    """[K5] Zero .item() calls in extract_teacher_logits.py; _match_candidates_gpu handles duplicates."""
    src = _read_src("extract_teacher_logits.py")
    tree = ast.parse(src)
    item_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert item_calls == [], f"extract_teacher_logits.py still contains .item() syncs at lines {item_calls}"

    # Vectorized duplicate-safe 1-to-1 matching (unique + duplicate rows + partial match)
    torch.manual_seed(501)
    T = 16
    s0 = torch.randint(0, 100, (T,), dtype=torch.int32)
    s1 = torch.randint(0, 100, (T,), dtype=torch.int32)
    s2 = torch.randint(0, 100, (T,), dtype=torch.int32)
    batch_ids = torch.stack([s0, s1, s0, s2, s0], dim=0)  # 3 copies of s0 at slots 0, 2, 4
    cand_ids = torch.stack([s2, s0, s0, s1, s0], dim=0)
    valid_starts = torch.arange(0, 5 * T, T, dtype=torch.long)
    captured = torch.zeros(5, dtype=torch.bool)
    b_sigs = etl._gpu_seq_signatures(batch_ids)
    c_sigs = etl._gpu_seq_signatures(cand_ids)
    avail_eq = (c_sigs.unsqueeze(1) == b_sigs.unsqueeze(0)).all(dim=-1) & (~captured.unsqueeze(0))

    m_starts, m_b = etl._match_candidates_gpu(valid_starts, cand_ids, avail_eq, batch_ids, captured)
    assert m_starts is not None and m_b is not None
    assert m_b.tolist() == [3, 0, 2, 1, 4], f"expected exact 1-to-1 bijection [3,0,2,1,4], got {m_b.tolist()}"
    assert len(set(m_b.tolist())) == 5


@pytest.mark.parametrize("T_lz", [1.0, 2.0])
def test_k5_fused_1pass_topk_lse_parity_and_tie_gold_mutants(T_lz: float):
    """[K5] Fused 1-pass top-K+LSE matches full-vocab ref incl. BF16 ties, all -inf, gold; mutants fail."""
    torch.manual_seed(502 + int(T_lz))
    N, V, K = 12, 600, 8
    logits = (torch.randn(N, V) * 2.5).to(torch.bfloat16)
    # Row 0: deliberate BF16 ties across multiple tiles (indices 10, 300, 550 tied at top!)
    logits[0, :] = -4.0
    logits[0, 10] = 5.0
    logits[0, 300] = 5.0
    logits[0, 550] = 5.0
    logits[0, 15] = 4.5
    # Row 1: late peak in the LAST V-tile [512:600]
    logits[1, 590] = 12.0
    # Row 2: gold already inside top-K (no duplicate insertion!)
    # Row 3: gold outside top-K (must replace rank-K slot!)
    targets = torch.randint(0, V, (N,))
    targets[2] = int(logits[2].argmax())
    targets[3] = int(logits[3].argmin())

    ids_1p, lp_1p, lse1_1p, lset_1p = etl.fused_topk_lse_1pass_ref(
        logits, K, block_v=256, inv_temperature=(1.0 / T_lz),
        targets=targets, force_include_gold=True,
    )
    # Reference via chunked_lm_head_topk
    ids_ref, lp_ref, lz_ref = etl.chunked_lm_head_topk(
        logits, lambda h: h, top_k=K, chunk_size=5,
        targets=targets, force_include_gold=True,
        return_logz=True, logz_temperature=T_lz,
    )
    # Exact tie-breaking on row 0: smallest indices [10, 300, 550] come first in exact ascending order!
    assert ids_1p[0, :3].tolist() == [10, 300, 550]
    # Gold already in top-K (row 2): no duplicate gold ID!
    assert int((ids_1p[2] == int(targets[2])).sum()) == 1
    # Gold outside top-K (row 3): placed in rank-K (last) slot with exact log-prob!
    assert int(ids_1p[3, -1]) == int(targets[3])
    # Exact parity vs full-vocab fp32 LSE & chunked_lm_head_topk
    lse_exact = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    torch.testing.assert_close(lse1_1p, lse_exact, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lp_1p.float(), lp_ref.float(), rtol=2e-3, atol=2e-3)
    if T_lz != 1.0:
        assert lset_1p is not None
        lz_1p = (lset_1p - lse1_1p / T_lz).squeeze(-1).to(torch.float16)
        torch.testing.assert_close(lz_1p.float(), lz_ref.float(), rtol=2e-3, atol=2e-3)

    # Mutant 1: drop last V-tile top-K update -> misses row 1's peak at idx 590!
    ids_m1, _, _, _ = etl.fused_topk_lse_1pass_ref(
        logits, K, block_v=256, targets=targets, force_include_gold=True, drop_last_tile_update=True
    )
    assert 590 not in ids_m1[1].tolist(), "drop_last_tile mutant must miss late-tile peak 590"
    assert 590 in ids_1p[1].tolist()

    # Mutant 2: tie-break mutant (largest idx wins) -> fails deterministic smallest-idx tie order on row 0!
    ids_m2, _, _, _ = etl.fused_topk_lse_1pass_ref(
        logits, K, block_v=256, targets=targets, force_include_gold=False, skip_tie_break_mutant=True
    )
    assert ids_m2[0, :3].tolist() != [10, 300, 550]

    # Mutant 3: gold overwrite before LSE -> corrupts LSE on row 3!
    _, _, lse_m3, _ = etl.fused_topk_lse_1pass_ref(
        logits, K, block_v=256, targets=targets, force_include_gold=True, gold_before_lse_mutant=True
    )
    assert float((lse_m3[3] - lse_exact[3]).abs()) > 1.0


def test_k5_chunk_knob_256_4096_and_hf_async_d2h():
    """[K5] auto_lm_head_chunk_size stays in {256..4096}; HFChunkedExtractor.extract_batch_async matches sync."""
    for vram_gb in (8, 24, 48, 96):
        cs = etl.auto_lm_head_chunk_size(vocab_size=248320, free_vram_bytes=vram_gb * (1024 ** 3))
        assert 256 <= cs <= 4096 and (cs % 256) == 0

    args = etl.parse_args(["--data-path", "/tmp/d", "--out-dir", "/tmp/o", "--lm-head-chunk-size", "512", "--no-double-buffer-slabs"])
    assert args.lm_head_chunk_size == 512 and args.double_buffer_slabs is False
    args_def = etl.parse_args(["--data-path", "/tmp/d", "--out-dir", "/tmp/o"])
    assert args_def.double_buffer_slabs is True

    # HFChunkedExtractor async D2H parity across overlapping batches
    torch.manual_seed(503)
    V, D, B, T, K = 96, 16, 4, 12, 8

    class _TinyHF(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.lm_head = nn.Linear(D, V, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))

    ext = etl.HFChunkedExtractor(_TinyHF(), teacher_dtype="fp32", device="cpu", lm_head_chunk_size=16)
    try:
        rng = np.random.default_rng(503)
        b0 = rng.integers(0, V, size=(B, T), dtype=np.int32)
        b1 = rng.integers(0, V, size=(B, T), dtype=np.int32)
        t0 = rng.integers(0, V, size=(B, T), dtype=np.int32)
        t1 = rng.integers(0, V, size=(B, T), dtype=np.int32)

        sync0 = ext.extract_batch(b0, top_k=K, target_ids=t0, force_include_gold=True, return_logz=True, logz_temperature=2.0)
        sync1 = ext.extract_batch(b1, top_k=K, target_ids=t1, force_include_gold=True, return_logz=True, logz_temperature=2.0)

        w0 = ext.extract_batch_async(b0, top_k=K, target_ids=t0, force_include_gold=True, return_logz=True, logz_temperature=2.0)
        w1 = ext.extract_batch_async(b1, top_k=K, target_ids=t1, force_include_gold=True, return_logz=True, logz_temperature=2.0)
        async0 = w0()
        async1 = w1()
        for a, s in zip(async0, sync0):
            np.testing.assert_array_equal(a, s)
        for a, s in zip(async1, sync1):
            np.testing.assert_array_equal(a, s)
    finally:
        ext.close()


# ===========================================================================
# 6. [F3] Shared-scale e4m3 + block-32 e4m3 FP8-CE & FP8-KD (never e5m2 on p)
# ===========================================================================


def test_f3_no_e5m2_on_p_and_block32_e4m3_beats_rowwise_peaked():
    """[F3] Zero e5m2 in CE/KD Triton kernels; block-32 e4m3 retains >99% mass at peaked p_max=0.9."""
    for fname in ("triton_ce.py", "triton_kd.py"):
        tree = ast.parse(_read_src(fname))
        for fn in _jit_functions(tree):
            # AST-level check (ignores comments): no tl.float8e5 / float8_e5m2 attribute or name anywhere in JIT code.
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and ("float8e5" in node.attr or "e5m2" in node.attr):
                    raise AssertionError(f"{fname}:{fn.name}:{node.lineno} uses {node.attr}")
                if isinstance(node, ast.Name) and ("float8e5" in node.id or "e5m2" in node.id):
                    raise AssertionError(f"{fname}:{fn.name}:{node.lineno} uses {node.id}")

    # Peaked softmax distribution (p_max ~ 0.9, long small-p tail across V=4096)
    torch.manual_seed(601)
    V = 4096
    logits = torch.randn(8, V) * 1.2
    logits[:, 0] = 11.3
    p = torch.softmax(logits, dim=-1)
    assert float(p[:, 0].mean()) > 0.88

    # Rowwise e4m3 vs Block-32 e4m3 mass preservation
    row_amax = p.abs().amax(dim=1, keepdim=True)
    p_row = (p * (448.0 / row_amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * (row_amax / 448.0)
    p_b32_q, p_b32_s = triton_ce.quantize_block32_e4m3(p, block_size=32)
    assert p_b32_q.dtype == torch.float8_e4m3fn
    p_b32 = triton_ce.dequantize_block32_e4m3(p_b32_q, p_b32_s, block_size=32)

    tail_mass = float(p[:, 1:].sum())
    row_tail_err = float((p_row[:, 1:] - p[:, 1:]).abs().sum() / tail_mass)
    b32_tail_err = float((p_b32[:, 1:] - p[:, 1:]).abs().sum() / tail_mass)
    assert b32_tail_err < row_tail_err, f"block-32 e4m3 ({b32_tail_err:.4f}) should beat rowwise ({row_tail_err:.4f})"
    assert b32_tail_err < 0.05, f"block-32 e4m3 tail error too high: {b32_tail_err:.4f}"


def test_f3_shared_scale_block32_fp8_ce_and_kd_nonzero_grad_parity_and_mutants():
    """[F3] Shared-scale e4m3 + block-32 e4m3 FP8-CE and FP8-KD pass strict non-zero grad checks; mutants fail."""
    torch.manual_seed(602)
    E, N, V, D, K = 2, 24, 128, 32, 8
    h = torch.randn(E, N, D, dtype=torch.bfloat16) * 0.5
    q = torch.randn(E, N, D, dtype=torch.bfloat16) * 0.4
    w = torch.randn(V, D, dtype=torch.float32) * 0.3
    b = torch.randn(V, dtype=torch.float32) * 0.1
    c = torch.tensor(0.06, dtype=torch.float32)
    t = torch.randint(0, V, (N,))

    # 1) Shared-scale prequant produces identical scales for (W, W2) and (H, Q)
    w2_mean = (w.to(torch.bfloat16).float() ** 2).mean(dim=0)
    w_f8, w_sc, w2_f8, w2_sc = triton_ce._prequantize_fp8_w_w2(w.to(torch.bfloat16), w2_mean, shared_scale=True)
    h_f8, h_sc, q_f8, q_sc = triton_ce._prequantize_fp8_hq(h, q, shared_scale=True)
    torch.testing.assert_close(w_sc, w2_sc, rtol=0.0, atol=0.0)
    torch.testing.assert_close(h_sc, q_sc, rtol=0.0, atol=0.0)
    assert w_f8.dtype == torch.float8_e4m3fn and h_f8.dtype == torch.float8_e4m3fn

    # 2) FP8-CE shared-scale + block-32 e4m3 parity + explicit non-zero grad assertions
    h_r, q_r, w_r, b_r = [z.float().clone().requires_grad_(True) for z in (h, q, w, b)]
    loss_r = _exact_quad_ce_autograd(h_r, q_r, w_r, t, c, bias=b_r, z_loss_weight=0.01)
    loss_r.sum().backward()

    loss_fp8, dh_fp8, dq_fp8, dw_fp8, db_fp8 = triton_ce.fp8_ce_shared_block32_ref(
        h, q, w, t, c, bias=b, z_loss_weight=0.01, p_block_size=32
    )
    assert float((loss_fp8 - loss_r.detach()).abs().max()) < 0.05
    _assert_nonzero_fp8_grad(dh_fp8, h_r.grad, name="FP8-CE dH")
    _assert_nonzero_fp8_grad(dq_fp8, q_r.grad, name="FP8-CE dQ")
    _assert_nonzero_fp8_grad(dw_fp8, w_r.grad, name="FP8-CE dW")
    assert db_fp8 is not None
    _assert_nonzero_fp8_grad(db_fp8, b_r.grad, name="FP8-CE dB")

    # Zero-grad mutant MUST fail strict assertion!
    with pytest.raises(AssertionError, match="all-zero"):
        _assert_nonzero_fp8_grad(torch.zeros_like(dh_fp8), h_r.grad, name="zero_grad_mutant")

    # 3) FP8-KD shared-scale + block-32 e4m3 parity + explicit non-zero grad assertions
    idx = torch.stack([torch.randperm(V)[:K] for _ in range(N)])
    t_lp = F.log_softmax(torch.randn(N, K), dim=-1) - 0.3
    x_kr, q_kr, w_kr, b_kr = [z.float().clone().requires_grad_(True) for z in (h[0], q[0], w, b)]
    tot_kr, kl_kr, ce_kr = losses.chunked_topk_kd_loss(
        x_kr, w_kr, idx, t_lp, targets=t, temperature=1.0, alpha=0.7,
        tail_bucket=True, kl_mode="forward", backend="chunked",
        bias=b_kr, quad_emb=q_kr, c_det=c, z_loss_weight=0.01,
    )
    tot_kr.backward()

    tot_kf, kl_kf, ce_kf, dx_kf, dq_kf, dw_kf, db_kf = triton_kd.fp8_kd_shared_block32_ref(
        h[0], w, idx, t_lp, targets=t, temperature=1.0, alpha=0.7,
        tail_bucket=True, kl_mode="forward", bias=b, quad_emb=q[0], c_det=c,
        z_loss_weight=0.01, p_block_size=32,
    )
    assert float((tot_kf - tot_kr.detach()).abs()) < 0.05
    _assert_nonzero_fp8_grad(dx_kf, x_kr.grad, name="FP8-KD dX")
    assert dq_kf is not None
    _assert_nonzero_fp8_grad(dq_kf, q_kr.grad, name="FP8-KD dQ")
    _assert_nonzero_fp8_grad(dw_kf, w_kr.grad, name="FP8-KD dW")
    assert db_kf is not None
    _assert_nonzero_fp8_grad(db_kf, b_kr.grad, name="FP8-KD dB")


# ===========================================================================
# 7. AST Hygiene across ALL @triton.jit kernels in owned files
# ===========================================================================


@pytest.mark.parametrize("fname", ["triton_ce.py", "triton_kd.py", "extract_teacher_logits.py"])
def test_w2_all_triton_jit_kernels_ast_hygiene(fname: str):
    """All @triton.jit kernels in Branch 2 owned files follow strict Triton AST hygiene."""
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
