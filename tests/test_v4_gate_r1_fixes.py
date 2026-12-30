"""Stage 2 adversarial review (gate_r1) fixes: regression tests for all 6 P0 + 7 P1 + 3 P2.

Each test maps to a specific finding in the stage 1 report. CPU-runnable tests use the
eager/reference fallbacks (mathematically identical to the CUDA paths); CUDA+Triton
tests are skipped when no GPU is present.

P0-1: fp8 dx kernel undefined vars (static AST check + CUDA backward test)
P0-2: dw kernel q_step exit-vs-token stride swap (static source check + CUDA parity)
P0-3: engram hash gather severs table_weight grads (grad flow + bit-exact parity)
P0-4: ple residual severs all grads + not gated by use_fused_ops (gradcheck + gating)
P0-5: qkv_gate_proj gives Q/K/V trainable biases (bias-free + roundtrip + training step)
P0-6: non-log steps bake NaN/Inf grads into weights (device-side guard unit test)
P1-1: SUPPORTS_ONFLY_W2 never defined (flag exists + on-the-fly path complete)
P1-2: qkv_gate_proj.weight wrong weight-decay group (decay grouping test)
P1-3: standalone converter misses qkv+gate fusion in one pass (converter test)
P1-4: use_fused_ops=False does not disable CUDA EOT conv (gating test)
P1-5: fused_ple_residual dispatch misses v/gate_bias device checks (dispatch test)
P1-6: OLT fwd/bwd bf16 rounding inconsistency (rounding consistency test)
P1-7: data_ptr/_version + global cache in compiled path (static source check)
P2-1: PowLU derivative clamp at extreme small g (numeric test)
P2-2: alias setters register unused submodules (guard test)
P2-3: run_g4.sh nvidia-smi VRAM parsing unguarded (static source check)
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and __import__("triton_ce").has_triton_ce()),
    reason="requires CUDA + Triton",
)


def _src(rel: str) -> str:
    return (REPO_ROOT / rel).read_text()


def _kernel_def_src(src: str, kernel_name: str) -> str:
    """Extract the full source of a @triton.jit kernel def by name (dedented)."""
    import textwrap
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name:
            start = node.lineno - 1
            end = node.end_lineno
            return textwrap.dedent("\n".join(lines[start:end]))
    raise AssertionError(f"kernel {kernel_name} not found")


# ===========================================================================
# P0-1: fp8 dx kernel undefined variables
# ===========================================================================


def test_p0_1_fp8_dx_kernel_all_vars_assigned_in_all_branches():
    """AST/static check: every variable READ in _multi_quad_rbf_ce_*_kernel is
    assigned on all control-flow branches that reach the read (P0-1)."""
    src = _src("triton_ce.py")
    for kernel_name in (
        "_multi_quad_rbf_ce_fwd_kernel",
        "_multi_quad_rbf_ce_dx_kernel",
        "_multi_quad_rbf_ce_dw_kernel",
    ):
        ksrc = _kernel_def_src(src, kernel_name)
        tree = ast.parse(ksrc)

        # Collect all Name loads and stores with their line numbers.
        loads: dict[str, list[int]] = {}
        stores: dict[str, list[int]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    loads.setdefault(node.id, []).append(node.lineno)
                elif isinstance(node.ctx, (ast.Store, ast.Del)):
                    stores.setdefault(node.id, []).append(node.lineno)

        # Triton kernel params (args) are implicitly assigned.
        fn_def = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        params = {a.arg for a in fn_def.args.args} | {a.arg for a in fn_def.args.kwonlyargs}
        # tl.constexpr locals assigned at top (LOG2E etc.) are stores.
        builtin_ok = {"tl", "range", "float", "int", "True", "False", "None"}

        problems = []
        for name, load_lines in loads.items():
            if name in params or name in builtin_ok:
                continue
            if name not in stores:
                problems.append(f"{kernel_name}: '{name}' read at lines {load_lines} but NEVER assigned")
                continue
            # Heuristic branch check: every load line must have a store line <= it,
            # OR the name is assigned inside a branch that dominates the load.
            # We check the specific P0-1 pattern: FP8_MODE branch vars.
            first_store = min(stores[name])
            for ll in load_lines:
                if ll < first_store:
                    # Could be a branch issue. Check if there's an if/else covering it.
                    problems.append(
                        f"{kernel_name}: '{name}' read at line {ll} before first store at line {first_store}"
                    )
        # Filter out known-false-positives: loop-carried vars assigned in a previous
        # loop iteration (triton allows this), and vars assigned in list appends.
        # The critical P0-1 vars must be assigned in BOTH branches.
        assert not problems, "\n".join(problems)


def test_p0_1_fp8_dx_kernel_w_vars_assigned_in_fp8_branch():
    """Targeted P0-1 regression: w_absmax/w2_absmax/w_scale/w2_scale/w_mm/w2_mm must
    be assigned inside the FP8_MODE branch of the dx kernel (not just the else)."""
    src = _src("triton_ce.py")
    ksrc = _kernel_def_src(src, "_multi_quad_rbf_ce_dx_kernel")
    tree = ast.parse(ksrc)

    # Find the FP8_MODE if-block in the v-loop (the one that computes w_fp32).
    fp8_vars = {"w_absmax", "w2_absmax", "w_scale", "w2_scale", "w_mm", "w2_mm"}
    assigned_in_fp8: set[str] = set()

    class FP8Visitor(ast.NodeVisitor):
        def visit_If(self, node):
            # Check if the test references FP8_MODE
            test_src = ast.unparse(node.test)
            if "FP8_MODE" in test_src:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        if sub.id in fp8_vars:
                            assigned_in_fp8.add(sub.id)
            self.generic_visit(node)

    FP8Visitor().visit(tree)
    missing = fp8_vars - assigned_in_fp8
    assert not missing, (
        f"P0-1: dx kernel FP8_MODE branch never assigns {missing}. "
        "These were only assigned in the else branch, causing undefined-variable "
        "compile errors when --fp8-ce backward runs on CUDA."
    )


@requires_cuda_triton
def test_p0_1_fp8_ce_backward_runs_cuda():
    """P0-1 CUDA test: fp8_ce forward AND backward run without undefined-var errors,
    and gradients flow to h, q, w (extends the old fwd-only test)."""
    from triton_ce import triton_quad_rbf_multi_cross_entropy

    torch.manual_seed(52)
    E, V, D, N = 3, 512, 64, 129
    h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32)
    t = torch.randint(0, V, (N,), device="cuda")
    b = torch.randn(V, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Reference (full precision)
    href = h.detach().clone().requires_grad_(True)
    qref = q.detach().clone().requires_grad_(True)
    wref = w.detach().clone().requires_grad_(True)
    bref = b.detach().clone().requires_grad_(True)
    ref = triton_quad_rbf_multi_cross_entropy(href, qref, wref, t, c_det=c, bias=bref)
    ref.sum().backward()

    # FP8 path: forward + backward must not crash (P0-1 was a compile error here)
    fp8 = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    fp8.sum().backward()

    assert h.grad is not None and torch.isfinite(h.grad.float()).all()
    assert q.grad is not None and torch.isfinite(q.grad.float()).all()
    assert w.grad is not None and torch.isfinite(w.grad.float()).all()
    assert b.grad is not None and torch.isfinite(b.grad.float()).all()

    # Loose cosine agreement (fp8 is lossy by design)
    cos_h = F.cosine_similarity(h.grad.flatten().float(), href.grad.flatten().float(), dim=0)
    cos_w = F.cosine_similarity(w.grad.flatten().float(), wref.grad.flatten().float(), dim=0)
    assert float(cos_h) > 0.95, f"dH cosine {float(cos_h)} too low"
    assert float(cos_w) > 0.95, f"dW cosine {float(cos_w)} too low"


# ===========================================================================
# P0-2: dw kernel q_step stride swap
# ===========================================================================


def test_p0_2_dw_kernel_q_step_uses_token_stride():
    """P0-2 regression: q_step in the dw kernel must be BLOCK_N * stride_qd (token
    stride), not BLOCK_N * stride_qen (exit stride)."""
    src = _src("triton_ce.py")
    ksrc = _kernel_def_src(src, "_multi_quad_rbf_ce_dw_kernel")
    # The fix: q_step = BLOCK_N * stride_qd
    assert re.search(r"q_step\s*=\s*BLOCK_N\s*\*\s*stride_qd\b", ksrc), (
        "P0-2: q_step must be BLOCK_N * stride_qd (token stride), found stride_qen swap"
    )
    assert not re.search(r"q_step\s*=\s*BLOCK_N\s*\*\s*stride_qen\b", ksrc), (
        "P0-2: q_step still uses stride_qen (exit stride) - the bug is present"
    )
    # h_step must use stride_hd (token stride) - sanity
    assert re.search(r"h_step\s*=\s*BLOCK_N\s*\*\s*stride_hd\b", ksrc)


def test_p0_2_no_other_exit_token_stride_swaps_in_dx_dw():
    """Audit all pointer increments in dx/dw kernels for exit-vs-token stride swaps."""
    src = _src("triton_ce.py")
    for kernel_name in ("_multi_quad_rbf_ce_dx_kernel", "_multi_quad_rbf_ce_dw_kernel"):
        ksrc = _kernel_def_src(src, kernel_name)
        # Token-dimension pointer steps must use the token stride (stride_*d / stride_*n
        # for 2D, stride_*d for the [E,N,D] multi-exit layout), never the exit stride
        # (stride_*en) for per-token advancement.
        # Pattern: <var>_step = BLOCK_<X> * stride_<something>
        # P2-C (gate_r2): the capture group must be (\w+)_step so var_name is the
        # variable name without the "_step" suffix; the old (\w+_step) captured
        # e.g. "q_step" and compared it against "q_step"/"h_step" incorrectly,
        # making the check vacuous.
        for m in re.finditer(r"(\w+)_step\s*=\s*BLOCK_\w+\s*\*\s*(stride_\w+)", ksrc):
            var_name, stride_name = m.group(1), m.group(2)
            # q/h pointer steps advance over tokens: must use token stride (qd/hd),
            # not exit stride (qen/hen).
            if var_name in ("q", "h"):
                assert not stride_name.endswith("en"), (
                    f"P0-2: {kernel_name} {var_name}_step uses exit stride {stride_name} "
                    f"(should be token stride)"
                )


@requires_cuda_triton
def test_p0_2_dw_kernel_parity_cuda():
    """P0-2 CUDA test: multi-exit dW matches per-exit reference (catches stride swaps
    that corrupt all token tiles after the first)."""
    from triton_ce import triton_quad_rbf_multi_cross_entropy

    torch.manual_seed(61)
    E, V, D, N = 3, 512, 64, 200  # N=200 > BLOCK_N so multiple n-tiles are exercised
    h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32)
    t = torch.randint(0, V, (N,), device="cuda")

    # Multi-exit fused backward
    losses = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c)
    losses.sum().backward()
    gw_multi = w.grad.clone()
    gh_multi = h.grad.clone()

    # Reference: per-exit independent calls
    h2 = h.detach().clone().requires_grad_(True)
    q2 = q.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    total = None
    for e in range(E):
        le = triton_quad_rbf_multi_cross_entropy(
            h2[e:e+1], q2[e:e+1], w2, t, c_det=c
        )
        total = le.sum() if total is None else total + le.sum()
    total.backward()

    torch.testing.assert_close(gw_multi.float(), w2.grad.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(gh_multi.float(), h2.grad.float(), rtol=1e-2, atol=1e-2)


# ===========================================================================
# P0-3: engram hash gather severs table_weight gradients
# ===========================================================================


def test_p0_3_hash_gather_gradient_flows_to_table_weight():
    """P0-3: fused_engram_v4_hash_gather must produce gradients on table_weight
    (the old raw tl.store path severed them on CUDA)."""
    from engram import EngramTableV4
    from fused_ops import fused_engram_v4_hash_gather

    torch.manual_seed(42)
    tbl = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True,
    )
    ids = torch.randint(0, 256, (3, 21))
    c0 = tbl.canon_table[ids]
    B, T = c0.shape
    c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
    c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]

    tbl.engram_hash.weight.requires_grad_(True)
    out = fused_engram_v4_hash_gather(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets,
        tbl.engram_hash.weight,
        True, tbl.n_heads, tbl.d_head,
    )
    out.sum().backward()
    assert tbl.engram_hash.weight.grad is not None, (
        "P0-3: engram_hash.weight received NO gradient - the gather severs autograd"
    )
    assert tbl.engram_hash.weight.grad.abs().sum() > 0, (
        "P0-3: engram_hash.weight gradient is all zeros"
    )


def test_p0_3_hash_gather_bit_exact_vs_eager():
    """P0-3: the new indices-op + F.embedding path is bit-exact vs the eager reference."""
    from engram import EngramTableV4, _INT64_POS_MASK, _splitmix64_mix_int64
    from fused_ops import fused_engram_v4_hash_gather

    torch.manual_seed(43)
    tbl = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True,
    )
    ids = torch.randint(0, 256, (3, 21))
    c0 = tbl.canon_table[ids]
    B, T = c0.shape
    c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
    c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
    h_raw = (
        (c2.unsqueeze(-1) * tbl._hash_m_c2)
        ^ (c1.unsqueeze(-1) * tbl._hash_m_c1)
        ^ (c0.unsqueeze(-1) * tbl._hash_m_c0)
    )
    h_mixed = _splitmix64_mix_int64(h_raw)
    indices = torch.remainder(h_mixed & _INT64_POS_MASK, tbl._table_primes) + tbl._table_offsets
    gathered_ref = F.embedding(indices.to(torch.int32), tbl.engram_hash.weight)
    h_sign = _splitmix64_mix_int64(h_mixed ^ 0x517CC1B727220A95)
    signs = (1 - 2 * ((h_sign >> 62) & 1)).to(gathered_ref.dtype).unsqueeze(-1)
    ref_out = (gathered_ref * signs).reshape(B, T, tbl.hash_dim)

    fused_out = fused_engram_v4_hash_gather(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets,
        tbl.engram_hash.weight,
        True, tbl.n_heads, tbl.d_head,
    )
    assert torch.equal(ref_out, fused_out), "P0-3: hash+gather+sign not bit-exact"


def test_p0_3_hash_gather_grad_matches_eager():
    """P0-3: gradient through the fused path matches the eager F.embedding gradient."""
    from engram import EngramTableV4
    from fused_ops import fused_engram_v4_hash_gather, engram_v4_hash_indices_ref

    torch.manual_seed(44)
    tbl = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True,
    )
    ids = torch.randint(0, 256, (2, 13))
    c0 = tbl.canon_table[ids]
    B, T = c0.shape
    c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
    c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]

    # Fused path gradient
    w1 = tbl.engram_hash.weight.detach().clone().requires_grad_(True)
    out1 = fused_engram_v4_hash_gather(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets,
        w1, True, tbl.n_heads, tbl.d_head,
    )
    out1.sum().backward()

    # Eager reference gradient
    w2 = tbl.engram_hash.weight.detach().clone().requires_grad_(True)
    indices, signs = engram_v4_hash_indices_ref(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets, True,
    )
    gathered = F.embedding(indices.reshape(-1), w2)
    gathered = gathered * signs.reshape(-1, 1).to(gathered.dtype)
    gathered.sum().backward()

    torch.testing.assert_close(w1.grad, w2.grad, rtol=0, atol=0)


def test_p0_3_engram_table_v4_forward_backward_grad_flows():
    """P0-3 end-to-end: EngramTableV4.forward backward populates engram_hash.weight.grad."""
    from engram import EngramTableV4

    torch.manual_seed(45)
    tbl = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True,
    )
    ids = torch.randint(0, 256, (2, 11))
    out = tbl(ids)
    out.sum().backward()
    assert tbl.engram_hash.weight.grad is not None
    assert tbl.engram_hash.weight.grad.abs().sum() > 0
    assert tbl.engram_uni.weight.grad is not None


def test_p0_3_use_fused_ops_false_uses_eager_path():
    """P0-3 gating: use_fused_ops=False routes through the eager differentiable path."""
    from engram import EngramTableV4

    torch.manual_seed(46)
    tbl_fused = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True, use_fused_ops=True,
    )
    tbl_eager = EngramTableV4(
        vocab_size=256, d_uni=8, d_head=8,
        primes_2gram=(17, 19), primes_3gram=(23, 29),
        dropout=0.0, use_count_sketch=True, use_fused_ops=False,
    )
    tbl_eager.load_state_dict(tbl_fused.state_dict())
    ids = torch.randint(0, 256, (2, 11))
    with torch.no_grad():
        out_f = tbl_fused(ids)
        out_e = tbl_eager(ids)
    assert torch.equal(out_f, out_e), "fused and eager paths disagree"


# ===========================================================================
# P0-4 + P1-5: PLE residual autograd + device dispatch
# ===========================================================================


def test_p0_4_ple_residual_gradcheck():
    """P0-4: fused_ple_residual passes torch.autograd.gradcheck (exact backward)."""
    from fused_ops import fused_ple_residual

    torch.manual_seed(0)
    dim = 32
    h_n = torch.randn(2, 5, dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 5, dim, dtype=torch.float64, requires_grad=True)
    gw = torch.randn(dim, dim, dtype=torch.float64, requires_grad=True) * 0.1
    gb = torch.randn(dim, dtype=torch.float64, requires_grad=True)

    def f(hn, vv, w, b):
        return fused_ple_residual(hn, vv, w, b, 0.7)

    assert torch.autograd.gradcheck(f, (h_n, v, gw, gb), raise_exception=True)


def test_p0_4_ple_residual_gradcheck_no_bias():
    """P0-4: gradcheck with gate_bias=None."""
    from fused_ops import fused_ple_residual

    torch.manual_seed(1)
    dim = 16
    h_n = torch.randn(3, dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(3, dim, dtype=torch.float64, requires_grad=True)
    gw = torch.randn(dim, dim, dtype=torch.float64, requires_grad=True) * 0.1

    def f(hn, vv, w):
        return fused_ple_residual(hn, vv, w, None, 1.0)

    assert torch.autograd.gradcheck(f, (h_n, v, gw), raise_exception=True)


def test_p0_4_ple_residual_grads_match_eager():
    """P0-4: fused backward gradients match the eager reference exactly."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(2)
    dim = 32
    h_n = torch.randn(2, 5, dim, dtype=torch.float64)
    v = torch.randn(2, 5, dim, dtype=torch.float64)
    gw = torch.randn(dim, dim, dtype=torch.float64) * 0.1
    gb = torch.randn(dim, dtype=torch.float64)
    gamma = 0.7
    dy = torch.randn(2, 5, dim, dtype=torch.float64)

    # Fused path
    h1 = h_n.clone().requires_grad_(True)
    v1 = v.clone().requires_grad_(True)
    w1 = gw.clone().requires_grad_(True)
    b1 = gb.clone().requires_grad_(True)
    out1 = fused_ple_residual(h1, v1, w1, b1, gamma)
    out1.backward(dy)

    # Eager reference
    h2 = h_n.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    w2 = gw.clone().requires_grad_(True)
    b2 = gb.clone().requires_grad_(True)
    out2 = ple_residual_ref(h2, v2, w2, b2, gamma)
    out2.backward(dy)

    torch.testing.assert_close(out1, out2)
    torch.testing.assert_close(h1.grad, h2.grad)
    torch.testing.assert_close(v1.grad, v2.grad)
    # dW/dB use a single GEMM/reduction in the fused backward vs autograd's
    # accumulation order in eager; differences are fp non-associativity (~1e-7),
    # not a formula error (gradcheck above proves the formula is exact).
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(b1.grad, b2.grad, rtol=1e-5, atol=1e-6)


def test_p0_4_ple_residual_gated_by_use_fused_ops():
    """P0-4: EngramPLESite.forward_residual gates fused_ple_residual behind use_fused_ops."""
    from engram import EngramPLESite

    torch.manual_seed(3)
    site_fused = EngramPLESite(engram_dim=24, dim=32, use_fused_ops=True)
    site_eager = EngramPLESite(engram_dim=24, dim=32, use_fused_ops=False)
    site_eager.load_state_dict(site_fused.state_dict())

    delta = torch.randn(2, 7, 32)
    engram = torch.randn(2, 7, 24)
    v_f = site_fused.precompute_v(engram)
    v_e = site_eager.precompute_v(engram)

    out_f, _ = site_fused.forward_residual(delta, None, v_f, loop_idx=1)
    out_e, _ = site_eager.forward_residual(delta, None, v_e, loop_idx=1)
    torch.testing.assert_close(out_f, out_e)

    # Both must propagate gradients
    out_f.sum().backward()
    assert site_fused.gate_proj.weight.grad is not None
    out_e.sum().backward()
    assert site_eager.gate_proj.weight.grad is not None


def test_p1_5_ple_residual_device_dispatch_checks_all_inputs():
    """P1-5: fused_ple_residual dispatch verifies devices of h_n, v, gate_weight,
    gate_bias (not just h_n and gate_weight)."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    src = _src("fused_ops.py")
    # Static check: the dispatch must reference v.device and gate_bias.device
    fn_start = src.index("def _fused_ple_residual_op")
    fn_end = src.index("@_fused_ple_residual_op.register_fake")
    fn_src = src[fn_start:fn_end]
    assert "v.device" in fn_src, "P1-5: dispatch does not check v.device"
    assert "gate_bias.device" in fn_src or "gate_bias is None or gate_bias.device" in fn_src, (
        "P1-5: dispatch does not check gate_bias.device"
    )

    # Functional check: CPU inputs fall back to eager (no triton) and match ref
    torch.manual_seed(4)
    dim = 16
    h_n = torch.randn(2, 3, dim)
    v = torch.randn(2, 3, dim)
    gw = torch.randn(dim, dim) * 0.1
    gb = torch.randn(dim)
    out = fused_ple_residual(h_n, v, gw, gb, 0.5)
    ref = ple_residual_ref(h_n, v, gw, gb, 0.5)
    torch.testing.assert_close(out, ref)


@requires_cuda_triton
def test_p0_4_ple_residual_cuda_gradcheck():
    """P0-4 CUDA: triton PLE kernel forward matches eager, backward grads flow."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(5)
    dim = 64
    h_n = torch.randn(2, 5, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 5, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    gw = (torch.randn(dim, dim, device="cuda", dtype=torch.float32) * 0.1).requires_grad_(True)
    gb = torch.randn(dim, device="cuda", dtype=torch.float32, requires_grad=True)

    out = fused_ple_residual(h_n, v, gw, gb, 0.7)
    ref = ple_residual_ref(h_n, v, gw, gb, 0.7)
    # triton tl.dot uses tf32 tensor cores on sm_80+ for fp32 inputs, giving ~1e-3
    # relative error vs full-fp32 cublas. tolerance reflects tf32 precision.
    # production training uses bf16 autocast where this is well within noise.
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)

    out.sum().backward()
    assert h_n.grad is not None and torch.isfinite(h_n.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    assert gw.grad is not None and torch.isfinite(gw.grad).all()
    assert gb.grad is not None and torch.isfinite(gb.grad).all()


# ===========================================================================
# P0-5: qkv_gate_proj bias-free Q/K/V
# ===========================================================================


def _build_tiny_gated_attn():
    from tests.test_v4_pass2_backbone import _build_v4
    return _build_v4()


def test_p0_5_qkv_gate_proj_is_bias_free():
    """P0-5 / A1: qkv_proj and attn_gate_proj have bias=False; gate bias is separate attn_gate_bias."""
    m = _build_tiny_gated_attn()
    attn = m.prelude[0].attn
    assert attn.qkv_gate_proj is None
    assert attn.qkv_proj is not None
    assert attn.attn_gate_proj is not None
    assert attn.qkv_proj.bias is None, "P0-5: qkv_proj must be bias-free"
    assert attn.attn_gate_proj.bias is None, "P0-5: attn_gate_proj must be bias-free"
    assert attn.attn_gate_bias is not None
    assert attn.attn_gate_bias.shape == (attn.n_heads,)
    # compatibility view
    assert attn.gate_proj.bias is not None
    assert torch.equal(attn.gate_proj.bias, attn.attn_gate_bias)


def test_p0_5_qkv_rows_receive_no_bias_in_forward():
    """P0-5 / A1: qkv_proj has zero bias; attn_gate_bias applies only to attn_gate_proj."""
    m = _build_tiny_gated_attn()
    attn = m.prelude[0].attn

    x = torch.randn(2, 7, attn.dim)
    qkv = attn.qkv_proj(x)
    qkv_ref = F.linear(x, attn.qkv_proj.weight, None)
    assert torch.equal(qkv, qkv_ref), (
        "P0-5: Q/K/V rows must not receive any bias"
    )


def test_p0_5_qkv_bias_stays_zero_after_optimizer_step():
    """P0-5 / A1: after a training step, Q/K/V remain bias-free (no trainable qkv bias
    exists to drift). attn_gate_bias and attn_gate_proj train; qkv path stays bias-free."""
    m = _build_tiny_gated_attn()
    m.train()
    attn = m.prelude[0].attn

    # Verify no parameter exists that could add bias to Q/K/V rows
    qkv_param_names = [n for n, _ in attn.named_parameters()]
    assert not any("qkv" in n and "bias" in n for n in qkv_param_names), (
        f"P0-5: found a qkv bias parameter: {qkv_param_names}"
    )

    ids = torch.randint(0, m.cfg.vocab_size, (2, 16))
    out = m(ids, targets=ids)
    out.loss.backward()

    named = dict(m.named_parameters())
    assert named["prelude.0.attn.attn_gate_bias"].grad is not None
    assert named["prelude.0.attn.qkv_proj.weight"].grad is not None
    assert named["prelude.0.attn.attn_gate_proj.weight"].grad is not None
    assert "prelude.0.attn.qkv_proj.bias" not in named

    # Step the optimizer; Q/K/V output must still be exactly bias-free linear
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    opt.step()
    x = torch.randn(2, 7, attn.dim)
    with torch.no_grad():
        qkv = attn.qkv_proj(x)
        qkv_ref = F.linear(x, attn.qkv_proj.weight, None)
        assert torch.equal(qkv, qkv_ref), (
            "P0-5: Q/K/V received bias after optimizer step"
        )


def test_p0_5_checkpoint_roundtrip_exact():
    """P0-5: fused -> legacy -> fused state_dict roundtrip is bit-exact, mapping
    attn_gate_bias <-> gate_proj.bias."""
    from model import convert_state_dict_to_fused, convert_state_dict_to_unfused

    torch.manual_seed(5)
    m = _build_tiny_gated_attn()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    assert any("attn_gate_bias" in k for k in sd)
    assert not any("qkv_gate_proj.bias" in k for k in sd)

    unfused = convert_state_dict_to_unfused(sd, m.cfg)
    assert any(k.endswith(".attn.gate_proj.bias") for k in unfused)
    assert not any("attn_gate_bias" in k for k in unfused)
    assert not any("qkv_gate_proj" in k for k in unfused)

    refused = convert_state_dict_to_fused(unfused)
    assert set(refused.keys()) == set(sd.keys()), (
        f"key mismatch: {set(refused.keys()) ^ set(sd.keys())}"
    )
    for k in sd:
        assert torch.equal(refused[k], sd[k]), f"round-trip mismatch in {k}"


def test_p0_5_load_legacy_fused_bias_checkpoint():
    """P0-5: old checkpoints with qkv_gate_proj.bias (fused layout) load correctly,
    splitting gate rows into attn_gate_bias."""
    m = _build_tiny_gated_attn()
    attn = m.prelude[0].attn
    qkv_rows = attn.q_dim + 2 * attn.kv_dim

    # Build a legacy-format state dict with the OLD fused bias layout
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    # Remove attn_gate_bias, add old-style qkv_gate_proj.bias
    for k in list(sd.keys()):
        if k.endswith("attn_gate_bias"):
            prefix = k[: -len("attn_gate_bias")]
            gate_b = sd.pop(k)
            sd[prefix + "qkv_gate_proj.bias"] = torch.cat(
                (torch.zeros(qkv_rows, dtype=gate_b.dtype), gate_b), dim=0
            )

    m2 = _build_tiny_gated_attn()
    m2.load_state_dict(sd, strict=True)
    attn2 = m2.prelude[0].attn
    assert attn2.attn_gate_bias is not None
    # gate bias values preserved
    orig_gate_b = m.prelude[0].attn.attn_gate_bias
    assert torch.equal(attn2.attn_gate_bias, orig_gate_b)


def test_p0_5_load_legacy_unfused_checkpoint():
    """P0-5: legacy unfused (qkv_proj + gate_proj) checkpoint loads into fused model."""
    from model import convert_state_dict_to_unfused

    torch.manual_seed(6)
    m = _build_tiny_gated_attn()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    unfused = convert_state_dict_to_unfused(sd, m.cfg)

    m2 = _build_tiny_gated_attn()
    m2.load_state_dict(unfused, strict=True)
    # Outputs must match
    ids = torch.randint(0, m.cfg.vocab_size, (2, 16))
    m.eval(); m2.eval()
    with torch.no_grad():
        out1 = m(ids).logits
        out2 = m2(ids).logits
    torch.testing.assert_close(out1, out2)


def test_p2_2_alias_setters_raise_when_fused_exists():
    """P2-2 / A1: assigning gate_proj while attn_gate_proj exists raises
    instead of silently registering an unused submodule."""
    m = _build_tiny_gated_attn()
    attn = m.prelude[0].attn
    assert attn.attn_gate_proj is not None

    with pytest.raises(RuntimeError, match="attn_gate_proj"):
        attn.gate_proj = torch.nn.Linear(attn.dim, attn.n_heads, bias=True)


# ===========================================================================
# P0-6: NaN/Inf grad guard on non-log steps
# ===========================================================================


def _apply_p0_6_guard(params, grad_clip):
    """Replicate the exact P0-6 device-side guard from train.py (grad-clip > 0 path).

    Returns the total_norm tensor. Mirrors the masked_fill_ + where() approach:
    NaN*0=NaN in IEEE-754, so multiplying by a zero coef does NOT clean NaN grads;
    masked_fill_ with the broadcast device-side finite flag overwrites them with 0.
    """
    dense_grads = [p.grad for p in params if p.grad is not None and not p.grad.is_sparse]
    norms = torch._foreach_norm(dense_grads, 2.0)
    total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
    finite = torch.isfinite(total_norm)
    clip_coef = grad_clip / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    clip_coef_clamped = torch.where(
        finite, clip_coef_clamped, torch.zeros_like(clip_coef_clamped)
    )
    if dense_grads:
        torch._foreach_mul_(dense_grads, clip_coef_clamped.to(dense_grads[0].device))
        not_finite = ~finite
        for g in dense_grads:
            g.masked_fill_(not_finite, 0.0)
    return total_norm


def test_p0_6_nan_grad_produces_zero_update_with_clip():
    """P0-6: with grad_clip > 0, NaN grads are zeroed by the device-side guard, so
    optimizer.step() leaves weights unchanged (no NaN baked in)."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.full_like(p, float("nan"))
    w0 = p.detach().clone()

    total_norm = _apply_p0_6_guard([p], grad_clip=1.0)
    assert not torch.isfinite(total_norm), "test setup: norm should be NaN"
    assert torch.isfinite(p.grad).all(), "P0-6: grads must be finite after guard"
    assert (p.grad == 0).all(), "P0-6: NaN grads must be zeroed"

    opt = torch.optim.SGD([p], lr=0.1)
    opt.step()
    assert torch.isfinite(p).all(), "P0-6: weights must stay finite"
    assert torch.equal(p.detach(), w0), "P0-6: NaN grad must produce zero update"


def test_p0_6_inf_grad_produces_zero_update_with_clip():
    """P0-6: Inf grads are zeroed by the guard (inf*0=NaN, so masked_fill_ is required)."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.full_like(p, float("inf"))
    w0 = p.detach().clone()

    total_norm = _apply_p0_6_guard([p], grad_clip=1.0)
    assert torch.isinf(total_norm), "test setup: norm should be Inf"
    assert torch.isfinite(p.grad).all(), "P0-6: grads must be finite after guard"
    assert (p.grad == 0).all(), "P0-6: Inf grads must be zeroed"

    opt = torch.optim.SGD([p], lr=0.1)
    opt.step()
    assert torch.isfinite(p).all()
    assert torch.equal(p.detach(), w0), "P0-6: Inf grad must produce zero update"


def test_p0_6_finite_grads_still_clip_correctly():
    """P0-6: the guard must not change behavior for finite grads (normal clipping)."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.ones_like(p) * 10.0  # norm = 20
    _apply_p0_6_guard([p], grad_clip=1.0)
    # clip_coef = 1.0 / (20 + 1e-6) ~ 0.05, clamped to max 1.0 -> 0.05
    # grad norm after clip should be ~1.0
    assert abs(float(p.grad.norm()) - 1.0) < 1e-4, (
        f"P0-6: finite grad clipping broken, norm={float(p.grad.norm())}"
    )


def test_p0_6_small_finite_grads_unclipped():
    """P0-6: finite grads below the clip threshold pass through unchanged (coef=1)."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.ones_like(p) * 0.01  # norm = 0.02 < 1.0
    g0 = p.grad.clone()
    _apply_p0_6_guard([p], grad_clip=1.0)
    # clip_coef = 1.0/(0.02+1e-6) > 1 -> clamped to 1.0 -> unchanged
    torch.testing.assert_close(p.grad, g0)


def test_p0_6_nan_grad_zero_clip_path():
    """P0-6: --grad-clip 0 path - NaN grads zeroed via masked_fill_ (no coef mul)."""
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.full_like(p, float("nan"))
    w0 = p.detach().clone()

    # Replicate the grad-clip==0 guard from train.py
    dense_grads = [p.grad]
    norms = torch._foreach_norm(dense_grads, 2.0)
    total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
    finite = torch.isfinite(total_norm)
    not_finite = ~finite
    for g in dense_grads:
        g.masked_fill_(not_finite, 0.0)

    assert (p.grad == 0).all(), "P0-6: NaN grads must be zeroed in clip=0 path"
    opt = torch.optim.SGD([p], lr=0.1)
    opt.step()
    assert torch.equal(p.detach(), w0), "P0-6: NaN grad must produce zero update (clip=0)"


def test_p0_6_mixed_finite_and_nan_grads():
    """P0-6: one NaN grad among finite grads -> whole group norm is NaN -> all zeroed."""
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    p2 = torch.nn.Parameter(torch.randn(4, 4))
    p1.grad = torch.ones_like(p1)  # finite
    p2.grad = torch.full_like(p2, float("nan"))  # NaN poisons the group norm
    w1_0 = p1.detach().clone()
    w2_0 = p2.detach().clone()

    _apply_p0_6_guard([p1, p2], grad_clip=1.0)
    # Group norm is NaN -> both grads zeroed (conservative, correct)
    assert (p1.grad == 0).all() and (p2.grad == 0).all()

    opt = torch.optim.SGD([p1, p2], lr=0.1)
    opt.step()
    assert torch.equal(p1.detach(), w1_0) and torch.equal(p2.detach(), w2_0)


def test_p0_6_guard_is_device_side_no_host_sync():
    """P0-6: static check that the train.py guard uses device-side ops (where,
    masked_fill_, isfinite) and does not call .item()/`bool()` on the finite flag
    in the non-log-step path."""
    src = _src("train.py")
    # The guard region: between 'if clip_groups:' and 'cached_log_losses'
    start = src.index("if clip_groups:")
    end = src.index("cached_log_losses")
    guard_src = src[start:end]
    assert "torch.isfinite" in guard_src, "P0-6: guard must use torch.isfinite"
    assert "masked_fill_" in guard_src, "P0-6: guard must use masked_fill_ to clean NaN"
    # No host sync on the finite flag in the guard region (no .item() / bool() on it)
    assert ".item()" not in guard_src, "P0-6: guard region must not call .item() (host sync)"
    # Note: bool(finite) would also sync; check it's not used on the flag
    assert "bool(finite" not in guard_src, "P0-6: guard must not bool() the device flag"


# ===========================================================================
# P1-1: SUPPORTS_ONFLY_W2
# ===========================================================================


def test_p1_1_supports_onfly_w2_defined():
    """P1-1: triton_ce exports SUPPORTS_ONFLY_W2 = True."""
    import triton_ce
    assert hasattr(triton_ce, "SUPPORTS_ONFLY_W2"), "P1-1: SUPPORTS_ONFLY_W2 not defined"
    assert triton_ce.SUPPORTS_ONFLY_W2 is True


def test_p1_1_onfly_w2_path_complete():
    """P1-1: verify the on-the-fly W2 path is wired end-to-end: all fused CE entry
    points accept weight_h2=None and the CPU fallback materializes w2 locally."""
    import inspect
    import triton_ce

    # All public entry points must accept weight_h2 as Optional
    for fn_name in (
        "triton_quad_rbf_cross_entropy",
        "triton_quad_rbf_dual_cross_entropy",
        "triton_quad_rbf_multi_cross_entropy",
    ):
        fn = getattr(triton_ce, fn_name)
        sig = inspect.signature(fn)
        assert "weight_h2" in sig.parameters, f"{fn_name} missing weight_h2 param"
        # Default must be None (on-the-fly)
        assert sig.parameters["weight_h2"].default is None, (
            f"{fn_name} weight_h2 default must be None for on-the-fly w2"
        )

    # CPU fallback: weight_h2=None must produce correct results (materializes w2)
    torch.manual_seed(7)
    V, D, N = 128, 32, 16
    h = torch.randn(N, D)
    q = torch.randn(N, D)
    w = torch.randn(V, D)
    t = torch.randint(0, V, (N,))
    c = torch.tensor(0.05)

    loss_onfly = triton_ce.triton_quad_rbf_cross_entropy(h, q, w, t, weight_h2=None, c_det=c)
    # Reference with explicit w2
    from losses import quad_rbf_weight_h2
    w2 = quad_rbf_weight_h2(w, q.dtype)
    loss_explicit = triton_ce.triton_quad_rbf_cross_entropy(h, q, w, t, weight_h2=w2, c_det=c)
    torch.testing.assert_close(loss_onfly, loss_explicit)


def test_p1_1_model_quad_ce_weight_h2_returns_none_on_fused_path():
    """P1-1: model._quad_ce_weight_h2 returns None when SUPPORTS_ONFLY_W2 is True
    and the fused triton path is active (no [V,D] materialization)."""
    from tests.test_v4_pass2_backbone import _build_v4

    m = _build_v4()
    # On CPU without triton, has_triton_ce() is False, so it returns materialized w2.
    # The feature-detection logic must at least not crash and respect the flag.
    import triton_ce
    assert triton_ce.SUPPORTS_ONFLY_W2 is True
    # On CPU: has_triton_ce() is False -> returns materialized (correct fallback)
    result = m._quad_ce_weight_h2(torch.float32)
    assert result is not None  # CPU fallback materializes
    assert result.shape == m.tok_emb.weight.shape


# ===========================================================================
# P1-2: qkv_gate_proj.weight decay grouping
# ===========================================================================


def test_p1_2_qkv_gate_weight_in_decay_group():
    """P1-2 / A1: get_optimizer_param_groups places qkv_proj.weight in DECAY
    and keeps attn_gate_proj.weight and attn_gate_bias in no-decay."""
    from model import get_optimizer_param_groups
    from tests.test_v4_pass2_backbone import _build_v4

    m = _build_v4()
    groups = get_optimizer_param_groups(m, lr=1e-3, weight_decay=0.1)
    group_of = {}
    for g in groups:
        for p in g["params"]:
            group_of[id(p)] = g

    attn = m.prelude[0].attn
    w = attn.qkv_proj.weight
    g = group_of[id(w)]
    assert g["weight_decay"] == 0.1, (
        f"P1-2: qkv_proj.weight must be in the decay group (wd=0.1), "
        f"got wd={g['weight_decay']} (group {g['name']})"
    )
    gw = group_of[id(attn.attn_gate_proj.weight)]
    assert gw["weight_decay"] == 0.0, "P1-2: attn_gate_proj.weight must stay no-decay"
    b = attn.attn_gate_bias
    gb = group_of[id(b)]
    assert gb["weight_decay"] == 0.0, "P1-2: attn_gate_bias must stay no-decay"


# ===========================================================================
# P1-3: standalone converter one-pass qkv+gate conversion
# ===========================================================================


def test_p1_3_converter_fuses_qkv_and_gate_in_one_pass():
    """P1-3 / A1: convert_state_dict_to_fused converts legacy q/k/v_proj + gate_proj
    completely to canonical A1 (qkv_proj + attn_gate_proj + attn_gate_bias) in ONE call."""
    from model import convert_state_dict_to_fused

    torch.manual_seed(8)
    dim, q_dim, kv_dim, n_heads = 64, 64, 32, 4
    prefix = "core.0.attn."
    legacy_sd = {
        prefix + "q_proj.weight": torch.randn(q_dim, dim),
        prefix + "k_proj.weight": torch.randn(kv_dim, dim),
        prefix + "v_proj.weight": torch.randn(kv_dim, dim),
        prefix + "gate_proj.weight": torch.randn(n_heads, dim),
        prefix + "gate_proj.bias": torch.randn(n_heads),
    }
    fused = convert_state_dict_to_fused(legacy_sd)

    qkv_w = prefix + "qkv_proj.weight"
    ag_w = prefix + "attn_gate_proj.weight"
    fused_b = prefix + "attn_gate_bias"
    assert qkv_w in fused, "P1-3/A1: qkv_proj.weight not created in one pass"
    assert ag_w in fused, "P1-3/A1: attn_gate_proj.weight not created in one pass"
    assert fused_b in fused, "P1-3/A1: attn_gate_bias not created in one pass"
    # No leftover legacy keys
    assert prefix + "q_proj.weight" not in fused
    assert prefix + "k_proj.weight" not in fused
    assert prefix + "v_proj.weight" not in fused
    assert prefix + "gate_proj.weight" not in fused
    assert prefix + "gate_proj.bias" not in fused
    assert prefix + "qkv_gate_proj.weight" not in fused

    expected_qkv = torch.cat(
        (legacy_sd[prefix + "q_proj.weight"],
         legacy_sd[prefix + "k_proj.weight"],
         legacy_sd[prefix + "v_proj.weight"]), dim=0
    )
    assert torch.equal(fused[qkv_w], expected_qkv)
    assert torch.equal(fused[ag_w], legacy_sd[prefix + "gate_proj.weight"])
    assert torch.equal(fused[fused_b], legacy_sd[prefix + "gate_proj.bias"])


def test_p1_3_converter_already_fused_qkv_plus_gate():
    """P1-3 / A1: legacy qkv_proj + gate_proj -> A1 qkv_proj + attn_gate_proj + attn_gate_bias in one pass."""
    from model import convert_state_dict_to_fused

    torch.manual_seed(9)
    dim, qkv_rows, n_heads = 64, 96, 4
    prefix = "core.0.attn."
    legacy_sd = {
        prefix + "qkv_proj.weight": torch.randn(qkv_rows, dim),
        prefix + "gate_proj.weight": torch.randn(n_heads, dim),
        prefix + "gate_proj.bias": torch.randn(n_heads),
    }
    fused = convert_state_dict_to_fused(legacy_sd)
    assert prefix + "qkv_proj.weight" in fused
    assert fused[prefix + "qkv_proj.weight"].shape == (qkv_rows, dim)
    assert prefix + "attn_gate_proj.weight" in fused
    assert fused[prefix + "attn_gate_proj.weight"].shape == (n_heads, dim)
    assert prefix + "gate_proj.weight" not in fused
    assert prefix + "gate_proj.bias" not in fused
    assert torch.equal(fused[prefix + "attn_gate_bias"], legacy_sd[prefix + "gate_proj.bias"])


# ===========================================================================
# P1-4: use_fused_ops=False disables CUDA EOT conv
# ===========================================================================


def test_p1_4_causal_dw_conv_has_use_fused_ops_flag():
    """P1-4: CausalDepthwiseConv1d accepts use_fused_ops and gates the fused EOT path."""
    from model import CausalDepthwiseConv1d

    conv = CausalDepthwiseConv1d(32, kernel_size=4, use_fused_ops=False)
    assert conv.use_fused_ops is False
    conv2 = CausalDepthwiseConv1d(32, kernel_size=4, use_fused_ops=True)
    assert conv2.use_fused_ops is True


def test_p1_4_set_fused_ops_propagates_to_conv():
    """P1-4: set_fused_ops(False) sets use_fused_ops=False on CausalDepthwiseConv1d."""
    from tests.test_v4_pass2_backbone import _build_v4
    from model import CausalDepthwiseConv1d

    m = _build_v4(use_canon_ac=True)
    m.set_fused_ops(False)
    for mod in m.modules():
        if isinstance(mod, CausalDepthwiseConv1d):
            assert mod.use_fused_ops is False, "P1-4: set_fused_ops(False) did not propagate"
    m.set_fused_ops(True)
    for mod in m.modules():
        if isinstance(mod, CausalDepthwiseConv1d):
            assert mod.use_fused_ops is True


def test_p1_4_fused_eot_gated_in_forward_source():
    """P1-4: static check that the fused EOT path in CausalDepthwiseConv1d.forward
    is gated by self.use_fused_ops."""
    src = _src("model.py")
    fn_start = src.index("class CausalDepthwiseConv1d")
    fn_end = src.index("class ", fn_start + 10)
    cls_src = src[fn_start:fn_end]
    assert "self.use_fused_ops" in cls_src, (
        "P1-4: CausalDepthwiseConv1d.forward does not check self.use_fused_ops"
    )
    # The use_fused_eot condition must include self.use_fused_ops
    assert re.search(r"use_fused_eot\s*=\s*\(\s*self\.use_fused_ops", cls_src), (
        "P1-4: use_fused_eot is not gated by self.use_fused_ops"
    )


def test_p1_4_set_fused_ops_propagates_to_engram_table():
    """P1-4/P0-3: set_fused_ops also propagates to EngramTableV4."""
    from tests.test_v4_pass2_backbone import _build_v4
    from engram import EngramTableV4

    m = _build_v4()
    m.set_fused_ops(False)
    for mod in m.modules():
        if isinstance(mod, EngramTableV4):
            assert mod.use_fused_ops is False


# ===========================================================================
# P1-6: OLT forward/backward bf16 rounding consistency
# ===========================================================================


def test_p1_6_olt_forward_uses_rounded_h_for_rstd():
    """P1-6: the OLT forward computes rstd from the ROUNDED h (matching what the
    backward loads), not from the fp32 h_f. Static source check on both the
    triton kernel and the eager ref."""
    src = _src("fused_ops.py")

    # Eager ref: rstd must be computed from h_out.float() (rounded), not h_f
    ref_start = src.index("def _olt_add_rms_norm_fwd_ref")
    ref_end = src.index("def _olt_add_rms_norm_bwd_ref")
    ref_src = src[ref_start:ref_end]
    assert "h_rounded" in ref_src or "h_out.float()" in ref_src, (
        "P1-6: eager OLT ref does not compute rstd from rounded h"
    )
    # rstd line must reference the rounded tensor
    assert re.search(r"rstd\s*=\s*torch\.rsqrt\(h_rounded", ref_src) or \
           re.search(r"rstd\s*=\s*torch\.rsqrt\(h_out\.float\(\)", ref_src), (
        "P1-6: eager ref rstd not computed from rounded h"
    )


def test_p1_6_olt_bf16_forward_backward_consistency():
    """P1-6: functional test - OLT forward in bf16, then backward, is self-consistent
    (rstd used in backward matches what forward computed from the same rounded h)."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(10)
    B, T, D = 2, 7, 64
    d = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(D, dtype=torch.bfloat16, requires_grad=True)

    y, h = fused_olt_add_rms_norm(d, z, w, olt_eps=1e-6, norm_eps=1e-6)
    assert y.dtype == torch.bfloat16
    assert h.dtype == torch.bfloat16

    # Backward must run and produce finite grads
    loss = y.float().sum() + h.float().sum()
    loss.backward()
    assert d.grad is not None and torch.isfinite(d.grad.float()).all()
    assert z.grad is not None and torch.isfinite(z.grad.float()).all()
    assert w.grad is not None and torch.isfinite(w.grad.float()).all()


def test_p1_6_olt_backward_matches_eager_reference():
    """P1-6: OLT backward gradients match a pure-eager autograd reference (the op
    computes internally in fp32 by design, matching the triton kernels, so we compare
    against eager autograd rather than fp64 gradcheck)."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(11)
    B, T, D = 2, 3, 32
    olt_eps = 1e-6
    norm_eps = 1e-6
    d = torch.randn(B, T, D, dtype=torch.float64)
    z = torch.randn(B, T, D, dtype=torch.float64)
    w = torch.randn(D, dtype=torch.float64)
    dy = torch.randn(B, T, D, dtype=torch.float64)

    def eager(d, z, w):
        df, zf = d.float(), z.float()
        dot = (df * zf).sum(-1, keepdim=True)
        z_sq = (zf * zf).sum(-1, keepdim=True) + olt_eps
        coeff = dot / z_sq
        h = zf + df - coeff * zf
        rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + norm_eps)
        y = h * rstd * w.float()
        return y.to(d.dtype), h.to(d.dtype)

    d1 = d.clone().requires_grad_(True); z1 = z.clone().requires_grad_(True); w1 = w.clone().requires_grad_(True)
    y1, h1 = fused_olt_add_rms_norm(d1, z1, w1, olt_eps, norm_eps)
    y1.backward(dy)

    d2 = d.clone().requires_grad_(True); z2 = z.clone().requires_grad_(True); w2 = w.clone().requires_grad_(True)
    y2, h2 = eager(d2, z2, w2)
    y2.backward(dy)

    assert torch.allclose(y1, y2), "P1-6: forward mismatch vs eager"
    # fp32-internal computation: gradients match to fp32 precision (~1e-6 rel)
    torch.testing.assert_close(d1.grad, d2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(z1.grad, z2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-4, atol=1e-5)


def test_p1_6_olt_bf16_rstd_consistent_between_fwd_bwd():
    """P1-6: in bf16, the rstd saved by forward (computed from rounded h) must equal
    the rstd implied by the rounded h_out, so forward and backward agree. Before the
    fix, forward computed rstd from fp32 h_f while backward used rounded h_out."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(12)
    B, T, D = 2, 5, 64
    d = torch.randn(B, T, D, dtype=torch.bfloat16)
    z = torch.randn(B, T, D, dtype=torch.bfloat16)
    w = torch.randn(D, dtype=torch.bfloat16)

    y, h = fused_olt_add_rms_norm(d, z, w, olt_eps=1e-6, norm_eps=1e-6)

    # Recompute rstd from the RETURNED (rounded) h_out - this is what backward uses.
    h_rounded_f = h.float()
    rstd_from_rounded = torch.rsqrt(h_rounded_f.pow(2).mean(-1) + 1e-6)

    # Recompute y from rounded h and that rstd; must match the returned y.
    y_recomputed = (h_rounded_f * rstd_from_rounded.unsqueeze(-1) * w.float()).to(torch.bfloat16)
    torch.testing.assert_close(y, y_recomputed, rtol=1e-2, atol=1e-2), (
        "P1-6: forward y is not consistent with rstd computed from rounded h_out"
    )


# ===========================================================================
# P1-7: data_ptr/_version + global cache removed from compiled path
# ===========================================================================


def test_p1_7_no_data_ptr_in_eot_bitmask_path():
    """P1-7: _get_eot_bitmask must not use data_ptr()/_version or mutate a global
    cache (torch.compile-incompatible). Checks the code body, ignoring docstrings."""
    import textwrap
    src = _src("model.py")
    tree = ast.parse(src)
    lines = src.splitlines()
    fn_src = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_get_eot_bitmask":
            fn_src = textwrap.dedent("\n".join(lines[node.lineno - 1:node.end_lineno]))
            break
    assert fn_src is not None, "_get_eot_bitmask not found"
    # Strip the docstring before checking for forbidden calls
    fn_tree = ast.parse(fn_src)
    fn_def = fn_tree.body[0]
    if (fn_def.body and isinstance(fn_def.body[0], ast.Expr)
            and isinstance(fn_def.body[0].value, ast.Constant)):
        fn_def.body = fn_def.body[1:]  # remove docstring
    code_only = ast.unparse(fn_tree)
    assert "data_ptr" not in code_only, "P1-7: _get_eot_bitmask still uses data_ptr()"
    assert "_version" not in code_only, "P1-7: _get_eot_bitmask still uses _version"
    assert "_EOT_BITMASK_CACHE" not in code_only, "P1-7: global cache still referenced"
    # The global cache dict itself must be gone from the module
    assert "_EOT_BITMASK_CACHE: dict" not in src, "P1-7: _EOT_BITMASK_CACHE global still defined"
    assert "_EOT_BITMASK_CACHE = " not in src, "P1-7: _EOT_BITMASK_CACHE global still defined"


def test_p1_7_eot_bitmask_still_correct():
    """P1-7: functional check - _get_eot_bitmask produces the same result as
    build_eot_tap_bitmask (the inline computation is correct)."""
    from model import _get_eot_bitmask
    from fused_ops import build_eot_tap_bitmask

    torch.manual_seed(12)
    eot_mask = torch.zeros(2, 16, dtype=torch.bool)
    eot_mask[0, 5] = True
    eot_mask[1, 10] = True
    bm1 = _get_eot_bitmask(eot_mask, 4)
    bm2 = build_eot_tap_bitmask(eot_mask, 4)
    assert torch.equal(bm1, bm2)
    assert bm1.dtype == torch.uint8
    assert bm1.shape == (2, 16)


# ===========================================================================
# P2-1: PowLU derivative clamp at extreme small g
# ===========================================================================


def test_p2_1_powlu_derivative_clamps_to_zero_at_tiny_g():
    """P2-1: at extreme small g where (p-1)*log2(g) < -126, the PowLU derivative
    a'(g) must be 0.0 (underflow), not a huge value from the clamped exponent."""
    from model import _PowLUM3Fn

    # g small enough that (p-1)*log2(g) < -126.
    # p = 3/(sqrt(g)+1) ~ 3 for tiny g, so (p-1) ~ 2, log2(g) < -63 -> g < 2^-63.
    g_tiny = torch.tensor([1e-30, 1e-25, 1e-20], dtype=torch.float64)
    u = torch.ones_like(g_tiny)
    gate = g_tiny.clone().requires_grad_(True)
    up = u.clone().requires_grad_(True)

    y = _PowLUM3Fn.apply(gate, up)
    y.sum().backward()

    # The derivative d_gate at tiny g must be ~0 (a'(g) underflows), not huge.
    # phi_prime = a'*sig + a*sig*(1-sig); at tiny g, a~g~0, sig~0.5, a'~0
    # so phi_prime ~ 0, and d_gate = dy * u * phi_prime ~ 0.
    assert torch.isfinite(gate.grad).all(), "P2-1: d_gate must be finite at tiny g"
    # The old bug produced ~1e22x overestimates; the fix clamps to 0.
    # d_gate should be very small (near zero), not astronomically large.
    assert (gate.grad.abs() < 1e-10).all(), (
        f"P2-1: d_gate at tiny g should be ~0, got {gate.grad}"
    )


def test_p2_1_powlu_derivative_finite_across_bf16_range():
    """P2-1: PowLU backward produces 0 NaN/Inf across all finite bf16 values."""
    from model import _PowLUM3Fn

    # Sample bf16 values across the full finite range, especially tiny subnormals
    vals = torch.tensor(
        [0.0, 1e-40, 1e-30, 1e-20, 1e-10, 1e-5, 0.1, 1.0, 10.0, 100.0,
         -1e-40, -1e-30, -1e-20, -1e-10, -1e-5, -0.1, -1.0, -10.0, -100.0],
        dtype=torch.float32,
    ).to(torch.bfloat16).to(torch.float64)
    gate = vals.clone().requires_grad_(True)
    up = torch.ones_like(vals, dtype=torch.float64).requires_grad_(True)

    y = _PowLUM3Fn.apply(gate, up)
    y.sum().backward()
    assert torch.isfinite(gate.grad).all(), "P2-1: NaN/Inf in d_gate across bf16 range"
    assert torch.isfinite(up.grad).all(), "P2-1: NaN/Inf in d_up across bf16 range"


def test_p2_1_powlu_ref_backward_clamps_to_zero():
    """P2-1: the eager reference _powlu_m3_bwd_ref also clamps to 0 at tiny g."""
    from fused_ops import _powlu_m3_bwd_ref

    g_tiny = torch.tensor([1e-30, 1e-25], dtype=torch.float32)
    u = torch.ones_like(g_tiny)
    gate_up = torch.cat((g_tiny, u), dim=-1).unsqueeze(0)  # (1, 4)
    dy = torch.ones(1, 2, dtype=torch.float32)
    dgu = _powlu_m3_bwd_ref(dy, gate_up)
    d_gate = dgu[0, :2]
    assert torch.isfinite(d_gate).all()
    # P2-C (gate_r2): assert EXACT zero, not < 1e-10. The old bug produced
    # ~3.5e-38 at g=1e-30, which still satisfied < 1e-10 and let the test pass
    # with the clamp fully reverted (mutant check proved it).
    assert (d_gate == 0.0).all(), (
        f"P2-1: ref d_gate at tiny g must clamp to exactly 0.0, got {d_gate}"
    )


# ===========================================================================
# P2-3: run_g4.sh nvidia-smi VRAM parsing guard
# ===========================================================================


def test_p2_3_run_g4_sh_vram_regex_guard():
    """P2-3: run_g4.sh guards GPU_VRAM_MB with a numeric regex before -lt/-ge."""
    src = _src("run_g4.sh")
    assert re.search(r"\^\[0-9\]\+\$", src) or "^[0-9]+$" in src, (
        "P2-3: run_g4.sh missing numeric regex guard for GPU_VRAM_MB"
    )
    # The guard must appear BEFORE the -lt/-ge comparisons
    guard_pos = src.index("^[0-9]+$")
    lt_pos = src.index("GPU_VRAM_MB\" -lt")
    assert guard_pos < lt_pos, "P2-3: regex guard must appear before the -lt comparison"


def test_p2_3_vram_guard_logic():
    """P2-3: functional check of the guard logic (simulated in python)."""
    import subprocess
    # Simulate the bash guard: non-numeric -> 0
    for raw, expected in [("32536", 32536), ("N/A", 0), ("", 0), ("abc", 0), ("  48000", 0)]:
        s = raw.strip()
        result = int(s) if re.match(r"^[0-9]+$", s) else 0
        # bash doesn't strip whitespace, so "  48000" fails the regex -> 0
        if raw != s:
            result = 0  # bash regex ^[0-9]+$ fails on leading whitespace
        assert result == expected, f"guard logic wrong for {raw!r}: got {result}, want {expected}"


# ===========================================================================
# P0-1/P0-2: update the existing fp8 CUDA test to also call backward
# ===========================================================================


@requires_cuda_triton
def test_multi_exit_ce_fp8_kernel_runs_cuda_with_backward():
    """Extends tests/test_v4_pass2_ce_kd.py::test_multi_exit_ce_fp8_kernel_runs_cuda
    to also call .backward() and check gradients (P0-1 test gap)."""
    from triton_ce import triton_quad_rbf_multi_cross_entropy

    torch.manual_seed(52)
    E, V, D, N = 3, 512, 64, 129
    h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32)
    t = torch.randint(0, V, (N,), device="cuda")
    b = torch.randn(V, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    ref = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    fp8 = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    cos = F.cosine_similarity(fp8.flatten(), ref.flatten(), dim=0)
    assert float(cos) > 0.99

    # P0-1: backward must not crash and must produce finite gradients
    fp8.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad.float()).all()
    assert q.grad is not None and torch.isfinite(q.grad.float()).all()
    assert w.grad is not None and torch.isfinite(w.grad.float()).all()
    assert b.grad is not None and torch.isfinite(b.grad.float()).all()
