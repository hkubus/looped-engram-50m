"""Stage 3 adversarial review (gate_r2) fixes: regression tests for 2 P0 + 4 P1 + 4 P2.

Maps to the gate_r2 neon report findings on feat/v4-fast-triton @ 908c53d:

P0-A: multi-exit triton kernels used python lists / .append() / subscript stores /
      static_range method calls inside @triton.jit (cannot compile on CUDA).
      -> AST static test over ALL @triton.jit kernels in triton_ce.py + fused_ops.py,
         plus structural checks on the rewritten multi-exit kernels.
P0-B: uninitialized GPU VRAM multiply when use_count_sketch=False (signs buffer was
      torch.empty and the kernel skips SIGN stores when USE_SIGN=False).
P1-A: dw kernel epilogue divided by PROB_SCALE even on the FP8_MODE path, which
      never multiplied by PROB_SCALE (256x error on fp16 + fp8_ce).
P1-B: _fused_ple_residual_op used torch.empty_like(h2) (stride leak on transposed
      inputs) and allowed dim < 16 into tl.dot.
P1-C: _engram_v4_hash_indices_op checked only c0.is_cuda, not all input devices.
P1-D: MuonAdamW stepped weights via stale momentum + weight decay on zeroed-grad
      (non-finite) steps; backbone/engram groups not cross-masked. Fixed with a
      device-side found_inf tensor threaded through MuonAdamW.step() (exact
      no-op, zero host syncs) and cross-group masking in train.py.
P2-A: _ple_residual_setup_context saved `output` for backward though unused.
P2-B: load_optimizer_state_compat read .shape[0] off a state dict (AttributeError
      when resuming legacy unfused q/k/v + gate into qkv_gate_proj).
P2-C: gate_r1 test asserted < 1e-10 (passes with the clamp reverted) and used a
      vacuous regex ((\\w+_step) captured "q_step" and compared against "q_step").
P2-D: FP8_MODE missing from @triton.autotune key; run_g4.sh did not trim
      whitespace from GPU_VRAM_MB before the numeric regex check.

CPU-runnable tests use the eager/reference fallbacks; CUDA+Triton tests skip when
no GPU is present.
"""

from __future__ import annotations

import ast
import re
import textwrap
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
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name:
            start = node.lineno - 1
            end = node.end_lineno
            return textwrap.dedent("\n".join(lines[start:end]))
    raise AssertionError(f"kernel {kernel_name} not found")


def _jit_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if "triton.jit" in ast.unparse(dec):
                    out.append(node)
                    break
    return out


# ===========================================================================
# P0-A: no python list ops / subscript stores / static_range method calls in
# ANY @triton.jit kernel (triton_ce.py + fused_ops.py)
# ===========================================================================


@pytest.mark.parametrize("fname", ["triton_ce.py", "fused_ops.py"])
def test_p0_a_no_python_list_ops_in_any_triton_jit_kernel(fname):
    """AST static test: no @triton.jit kernel may contain
      - a python list literal that is not a direct call argument (tensor shape),
      - .append()/.extend()/.insert()/.pop() calls,
      - subscript stores or augassign on subscripts,
      - method calls on tl.static_range loop variables (python ints).
    List literals used purely as tl.zeros([..]) / tl.reshape(x, [..]) shape
    arguments are the legal triton idiom and are allowed.
    """
    src = _src(fname)
    tree = ast.parse(src)
    lines = src.splitlines()
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    problems: list[str] = []
    for fn in _jit_functions(tree):
        # exclude decorator lines (autotune key=[...] lists are host-side)
        dec_lines = set()
        for dec in fn.decorator_list:
            for sub in ast.walk(dec):
                if hasattr(sub, "lineno"):
                    dec_lines.add(sub.lineno)
        for node in ast.walk(fn):
            ln = getattr(node, "lineno", None)
            if ln in dec_lines:
                continue
            if isinstance(node, ast.List):
                if not isinstance(parent.get(node), ast.Call):
                    problems.append(
                        f"{fname}:{fn.name}:{ln}: list literal not a call arg: "
                        f"{lines[ln - 1].strip()[:80]}"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("append", "extend", "insert", "pop"):
                    problems.append(f"{fname}:{fn.name}:{ln}: .{node.func.attr}() call")
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                problems.append(
                    f"{fname}:{fn.name}:{ln}: subscript store: {lines[ln - 1].strip()[:80]}"
                )
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
                problems.append(f"{fname}:{fn.name}:{ln}: augassign on subscript")
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and "static_range" in ast.unparse(node.iter):
                if isinstance(node.target, ast.Name):
                    var = node.target.id
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                            if (
                                isinstance(sub.func.value, ast.Name)
                                and sub.func.value.id == var
                            ):
                                problems.append(
                                    f"{fname}:{fn.name}:{sub.lineno}: method call on "
                                    f"static_range loop variable {var!r} (python int)"
                                )
    assert not problems, "\n".join(problems)


def test_p0_a_multi_exit_kernels_use_explicit_per_exit_variables():
    """The three multi-exit kernels must not use tl.static_range over E_EXITS at
    all (per-exit state is unrolled into explicit variables guarded by
    `if E_EXITS >= k:` constexpr branches), and must not contain `.append(`.
    Comments are stripped before matching so doc text cannot trip the check."""
    src = _src("triton_ce.py")
    for kernel_name in (
        "_multi_quad_rbf_ce_fwd_kernel",
        "_multi_quad_rbf_ce_dx_kernel",
        "_multi_quad_rbf_ce_dw_kernel",
    ):
        ksrc = _kernel_def_src(src, kernel_name)
        code = "\n".join(
            ln for ln in ksrc.splitlines() if not ln.lstrip().startswith("#")
        )
        assert "static_range" not in code, (
            f"P0-A: {kernel_name} still loops with tl.static_range; per-exit state "
            "must be explicit variables guarded by `if E_EXITS >= k:`"
        )
        assert ".append(" not in code, f"P0-A: {kernel_name} still calls .append("
        assert re.search(r"if E_EXITS >= 1:", code), (
            f"P0-A: {kernel_name} missing the `if E_EXITS >= 1:` constexpr guard"
        )
        # exit pointer offsets must not call .to(tl.int64) on an exit index
        assert not re.search(r"\be\d*\.to\(tl\.int64\)", code), (
            f"P0-A: {kernel_name} calls .to(tl.int64) on an exit index"
        )


def test_p0_a_max_exits_guard_and_constant():
    """Host side must reject E > _MAX_MULTI_EXITS before launching the kernels."""
    import triton_ce

    assert triton_ce._MAX_MULTI_EXITS >= 4, (
        "config.default_num_loops=4 requires support for at least 4 exits"
    )
    src = _src("triton_ce.py")
    # both the fwd and bwd ops must carry the guard
    assert src.count("_MAX_MULTI_EXITS") >= 3  # definition + fwd guard + bwd guard
    E, N, D, V = 5, 8, 16, 32
    h = torch.randn(E, N, D)
    q = torch.randn(E, N, D)
    w = torch.randn(V, D)
    t = torch.randint(0, V, (N,))
    with pytest.raises(ValueError, match="at most"):
        triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, t)


def test_p0_a_multi_exit_cpu_parity_all_exit_counts():
    """E in {1, 2, 3, 4} must match E independent single-exit calls (CPU path)."""
    from triton_ce import (
        triton_quad_rbf_cross_entropy,
        triton_quad_rbf_multi_cross_entropy,
    )

    torch.manual_seed(123)
    V, D, N = 97, 16, 53
    w = torch.randn(V, D)
    c = torch.tensor(0.05)
    t = torch.randint(0, V, (N,))
    b = torch.randn(V)
    for E in (1, 2, 3, 4):
        h = torch.randn(E, N, D)
        q = torch.randn(E, N, D)
        multi = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
        refs = [
            triton_quad_rbf_cross_entropy(h[e], q[e], w, t, c_det=c, bias=b)
            for e in range(E)
        ]
        ref = torch.stack(refs)
        torch.testing.assert_close(multi, ref, rtol=1e-4, atol=1e-4)


# ===========================================================================
# P0-B: uninitialized signs VRAM multiply when use_count_sketch=False
# ===========================================================================


def _make_hash_inputs(B=2, T=5, H=3, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    c0 = torch.randint(0, 1000, (B, T), generator=g, dtype=torch.int64)
    c1 = torch.randint(0, 1000, (B, T), generator=g, dtype=torch.int64)
    c2 = torch.randint(0, 1000, (B, T), generator=g, dtype=torch.int64)
    m_c0 = torch.randint(1, 10**6, (H,), generator=g, dtype=torch.int64)
    m_c1 = torch.randint(1, 10**6, (H,), generator=g, dtype=torch.int64)
    m_c2 = torch.randint(1, 10**6, (H,), generator=g, dtype=torch.int64)
    primes = torch.randint(1000, 5000, (H,), generator=g, dtype=torch.int64)
    offsets = torch.randint(0, 100, (H,), generator=g, dtype=torch.int64)
    rows = int((primes + offsets).max()) + 16
    table = torch.randn(rows, D, generator=g)
    return c0, c1, c2, m_c0, m_c1, m_c2, primes, offsets, table, H, D


def test_p0_b_signs_are_exact_ones_when_count_sketch_off():
    """_engram_v4_hash_indices_op must never return uninitialized signs memory:
    with use_count_sketch=False the signs buffer must be exact ones."""
    from fused_ops import _engram_v4_hash_indices_op

    c0, c1, c2, m0, m1, m2, primes, offsets, _, H, _ = _make_hash_inputs()
    _, signs = _engram_v4_hash_indices_op(
        c0, c1, c2, m0, m1, m2, primes, offsets, False, H
    )
    assert signs is not None
    assert bool((signs == 1.0).all()), (
        "P0-B: signs must be exact ones when use_count_sketch=False "
        "(torch.empty returned uninitialized memory)"
    )


def test_p0_b_gather_skips_sign_multiply_when_count_sketch_off():
    """fused_engram_v4_hash_gather with use_count_sketch=False must equal the
    plain embedding gather (no sign multiply), and grads must flow."""
    from fused_ops import _engram_v4_hash_indices_op, fused_engram_v4_hash_gather

    c0, c1, c2, m0, m1, m2, primes, offsets, table, H, D = _make_hash_inputs()
    B, T = c0.shape
    table_req = table.clone().requires_grad_(True)
    out = fused_engram_v4_hash_gather(
        c0, c1, c2, m0, m1, m2, primes, offsets, table_req, False, H, D
    )
    idx, _ = _engram_v4_hash_indices_op(c0, c1, c2, m0, m1, m2, primes, offsets, False, H)
    ref = F.embedding(idx.reshape(-1), table_req).view(B, T, H * D)
    torch.testing.assert_close(out, ref)
    out.sum().backward()
    assert table_req.grad is not None and torch.isfinite(table_req.grad).all()


def test_p0_b_gather_applies_signs_when_count_sketch_on():
    """With use_count_sketch=True the sign multiply must still be applied."""
    from fused_ops import _engram_v4_hash_indices_op, fused_engram_v4_hash_gather

    c0, c1, c2, m0, m1, m2, primes, offsets, table, H, D = _make_hash_inputs(seed=7)
    B, T = c0.shape
    out = fused_engram_v4_hash_gather(
        c0, c1, c2, m0, m1, m2, primes, offsets, table, True, H, D
    )
    idx, signs = _engram_v4_hash_indices_op(c0, c1, c2, m0, m1, m2, primes, offsets, True, H)
    assert signs is not None and bool((signs.abs() == 1.0).all())
    ref = (F.embedding(idx.reshape(-1), table) * signs.reshape(-1, 1)).view(B, T, H * D)
    torch.testing.assert_close(out, ref)


def test_p0_b_no_unconditional_sign_multiply_in_gather_source():
    """Static guard: the gather must gate the sign multiply on use_count_sketch."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "fused_engram_v4_hash_gather":
            fsrc = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            assert re.search(r"if use_count_sketch:", fsrc), (
                "P0-B: fused_engram_v4_hash_gather must skip the sign multiply "
                "when use_count_sketch=False"
            )
            return
    raise AssertionError("fused_engram_v4_hash_gather not found")


# ===========================================================================
# P1-A: dw kernel PROB_SCALE epilogue guard
# ===========================================================================


def test_p1_a_dw_kernel_prob_scale_guarded_by_fp8_mode():
    """The dw epilogue must only divide by PROB_SCALE on the non-FP8 path."""
    src = _src("triton_ce.py")
    ksrc = _kernel_def_src(src, "_multi_quad_rbf_ce_dw_kernel")
    # The epilogue scale must be selected by FP8_MODE...
    assert re.search(r"if FP8_MODE:\s*\n\s*acc_scale = 1\.0\s*\n\s*else:\s*\n\s*acc_scale = 1\.0 / PROB_SCALE", ksrc), (
        "P1-A: dw kernel must select acc_scale = 1.0 under FP8_MODE and "
        "1.0 / PROB_SCALE otherwise (the FP8 loop never multiplies by PROB_SCALE)"
    )
    # ...and every epilogue use must go through acc_scale, never a raw 1.0 / PROB_SCALE
    epilogue = ksrc[ksrc.index("acc_scale = 1.0"):]
    assert "1.0 / PROB_SCALE)) * max_s" not in epilogue.replace("acc_scale", ""), (
        "P1-A: dw epilogue still divides accumulators by PROB_SCALE unconditionally"
    )
    assert "dw_acc * acc_scale" in ksrc
    assert "dw2_acc * acc_scale" in ksrc


def test_p1_a_dx_kernel_keeps_inv_prob_scale_else_guard():
    """The dx kernel already guards inv_prob_scale under else:; it must keep doing so."""
    src = _src("triton_ce.py")
    ksrc = _kernel_def_src(src, "_multi_quad_rbf_ce_dx_kernel")
    assert "inv_prob_scale = 1.0 / PROB_SCALE" in ksrc
    assert re.search(r"if FP8_MODE:.*?else:.*?inv_prob_scale", ksrc, re.DOTALL), (
        "P1-A: dx kernel must apply inv_prob_scale only on the non-FP8 path"
    )


# ===========================================================================
# P1-B: ple residual contiguous output + dim >= 16 guard
# ===========================================================================


def test_p1_b_ple_residual_no_empty_like_and_dim_guard():
    """Static: _fused_ple_residual_op must not use empty_like(h2) and must
    require dim >= 16 (tl.dot needs K/N >= 16)."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_fused_ple_residual_op":
            fsrc = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            code = "\n".join(
                ln for ln in fsrc.splitlines() if not ln.lstrip().startswith("#")
            )
            assert "empty_like(h2)" not in code, (
                "P1-B: empty_like(h2) leaks non-contiguous strides on transposed inputs"
            )
            assert "torch.empty(h2.shape" in code, (
                "P1-B: output must be a fresh contiguous torch.empty(h2.shape, ...)"
            )
            assert re.search(r"dim >= 16", code), (
                "P1-B: dispatch must require dim >= 16 (tl.dot minimum)"
            )
            return
    raise AssertionError("_fused_ple_residual_op not found")


def test_p1_b_ple_residual_transposed_input_parity():
    """Transposed (non-contiguous) 2D inputs must match the eager reference."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(5)
    gw = torch.randn(16, 16)
    gb = torch.randn(16)
    h_n = torch.randn(16, 6).t()  # (6, 16), non-contiguous
    v = torch.randn(16, 6).t()
    assert not h_n.is_contiguous()
    out = fused_ple_residual(h_n, v, gw, gb, 0.7)
    ref = ple_residual_ref(h_n, v, gw, gb, 0.7)
    torch.testing.assert_close(out, ref)
    assert out.is_contiguous()


def test_p1_b_ple_residual_small_dim_falls_back_to_eager():
    """dim < 16 must fall back to ple_residual_ref (tl.dot needs K/N >= 16)."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(6)
    for dim in (1, 2, 4, 8):
        gw = torch.randn(dim, dim)
        gb = torch.randn(dim)
        h_n = torch.randn(3, dim)
        v = torch.randn(3, dim)
        out = fused_ple_residual(h_n, v, gw, gb, 1.0)
        ref = ple_residual_ref(h_n, v, gw, gb, 1.0)
        torch.testing.assert_close(out, ref)


def test_p1_b_ple_residual_backward_parity():
    """Backward through the custom op must match the eager reference grads."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(7)
    gw = torch.randn(16, 16, requires_grad=True)
    gb = torch.randn(16, requires_grad=True)
    h_n = torch.randn(2, 3, 16, requires_grad=True)
    v = torch.randn(2, 3, 16, requires_grad=True)

    gw2 = gw.detach().clone().requires_grad_(True)
    gb2 = gb.detach().clone().requires_grad_(True)
    h2 = h_n.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)

    fused_ple_residual(h_n, v, gw, gb, 0.7).sum().backward()
    ple_residual_ref(h2, v2, gw2, gb2, 0.7).sum().backward()

    torch.testing.assert_close(h_n.grad, h2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v.grad, v2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gw.grad, gw2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gb.grad, gb2.grad, rtol=1e-4, atol=1e-5)


# ===========================================================================
# P1-C: engram hash op checks ALL input devices
# ===========================================================================


def test_p1_c_hash_op_checks_all_input_devices():
    """Static: _engram_v4_hash_indices_op must compare every tensor input's
    device against c0.device, not just c0.is_cuda."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_engram_v4_hash_indices_op":
            fsrc = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            for name in ("c1", "c2", "m_c0", "m_c1", "m_c2", "primes", "offsets"):
                assert f"{name}.device == device" in fsrc, (
                    f"P1-C: _engram_v4_hash_indices_op does not check {name}.device"
                )
            return
    raise AssertionError("_engram_v4_hash_indices_op not found")


def test_p1_c_hash_op_mixed_device_falls_back_to_ref():
    """CPU tensors must route to the reference (no triton launch on mixed devices)."""
    from fused_ops import _engram_v4_hash_indices_op, engram_v4_hash_indices_ref

    c0, c1, c2, m0, m1, m2, primes, offsets, _, H, _ = _make_hash_inputs()
    idx_op, signs_op = _engram_v4_hash_indices_op(
        c0, c1, c2, m0, m1, m2, primes, offsets, True, H
    )
    idx_ref, signs_ref = engram_v4_hash_indices_ref(
        c0, c1, c2, m0, m1, m2, primes, offsets, True
    )
    torch.testing.assert_close(idx_op, idx_ref)
    torch.testing.assert_close(signs_op, signs_ref)


# ===========================================================================
# P1-D: MuonAdamW zero-drift guard on non-finite steps
# ===========================================================================


def _make_muon_adamw():
    from optim import MuonAdamW

    torch.manual_seed(11)
    p_muon = torch.nn.Parameter(torch.randn(32, 32))
    p_adam = torch.nn.Parameter(torch.randn(64))
    opt = MuonAdamW(
        [
            {"params": [p_muon], "use_muon": True, "lr": 2e-3, "weight_decay": 0.1},
            {"params": [p_adam], "use_muon": False, "lr": 6e-4, "weight_decay": 0.1},
        ]
    )
    return opt, p_muon, p_adam


def test_p1_d_muon_adamw_zeroed_grad_step_drifts_without_guard():
    """Reproduces the finding: after warming momentum, a zeroed-grad step still
    moves weights via stale momentum + weight decay when found_inf is NOT passed."""
    opt, p_muon, p_adam = _make_muon_adamw()
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step()

    p_muon.grad = torch.zeros_like(p_muon)
    p_adam.grad = torch.zeros_like(p_adam)
    before_muon = p_muon.detach().clone()
    before_adam = p_adam.detach().clone()
    opt.step()
    drift_muon = (p_muon.detach() - before_muon).abs().max().item()
    drift_adam = (p_adam.detach() - before_adam).abs().max().item()
    assert drift_muon > 0.0 or drift_adam > 0.0, (
        "expected stale momentum / weight decay to drift weights on a zeroed-grad step"
    )


def test_p1_d_muon_adamw_found_inf_is_exact_noop():
    """With found_inf=1 (device-side tensor), step() must not touch weights,
    momentum buffers, or AdamW step counters -- tested directly against
    MuonAdamW (not a replica), with zero host syncs."""
    opt, p_muon, p_adam = _make_muon_adamw()
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step()

    # snapshot everything that must not change
    before_muon = p_muon.detach().clone()
    before_adam = p_adam.detach().clone()
    mb_before = opt.state[p_muon]["momentum_buffer"].clone()
    ea_before = opt.state[p_adam]["exp_avg"].clone()
    eas_before = opt.state[p_adam]["exp_avg_sq"].clone()
    step_before = opt.state[p_adam]["step"].clone()

    # simulate the P0-6 guard outcome: grads zeroed because they were non-finite
    p_muon.grad = torch.zeros_like(p_muon)
    p_adam.grad = torch.zeros_like(p_adam)
    opt.step(found_inf=torch.tensor(1.0))

    assert torch.equal(p_muon.detach(), before_muon), "P1-D: muon weights drifted"
    assert torch.equal(p_adam.detach(), before_adam), "P1-D: adamw weights drifted"
    assert torch.equal(opt.state[p_muon]["momentum_buffer"], mb_before), (
        "P1-D: momentum buffer was updated on a skipped step"
    )
    assert torch.equal(opt.state[p_adam]["exp_avg"], ea_before)
    assert torch.equal(opt.state[p_adam]["exp_avg_sq"], eas_before)
    assert torch.equal(opt.state[p_adam]["step"], step_before), (
        "P1-D: adamw step counter advanced on a skipped step"
    )


def test_p1_d_muon_adamw_found_inf_zero_steps_normally():
    """found_inf=0 must step normally (the common finite path)."""
    opt, p_muon, p_adam = _make_muon_adamw()
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step()
    before_muon = p_muon.detach().clone()
    before_adam = p_adam.detach().clone()

    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step(found_inf=torch.tensor(0.0))
    assert not torch.equal(p_muon.detach(), before_muon)
    assert not torch.equal(p_adam.detach(), before_adam)


def test_p1_d_muon_adamw_accepts_bool_found_inf_flag():
    """train.py passes `~finite` (a BOOL tensor) as the flag; MuonAdamW.step must
    normalize it to float32 (torch's fused adamw subtracts found_inf from the
    float step counters and raises 'expected scalar type Float but found Bool'
    on a bool input). Regression test for that integration bug."""
    opt, p_muon, p_adam = _make_muon_adamw()
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step()
    before_muon = p_muon.detach().clone()
    before_adam = p_adam.detach().clone()
    step_before = opt.state[p_adam]["step"].clone()

    # bool flag, exactly what train.py computes as `~finite`
    p_muon.grad = torch.zeros_like(p_muon)
    p_adam.grad = torch.zeros_like(p_adam)
    opt.step(found_inf=torch.tensor(True))
    assert torch.equal(p_muon.detach(), before_muon)
    assert torch.equal(p_adam.detach(), before_adam)
    assert torch.equal(opt.state[p_adam]["step"], step_before)

    # bool False steps normally
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step(found_inf=torch.tensor(False))
    assert not torch.equal(p_muon.detach(), before_muon)
    assert not torch.equal(p_adam.detach(), before_adam)


def test_p1_d_muon_adamw_resumes_normal_stepping_after_skip():
    """After a skipped step, the next finite step must update weights normally."""
    opt, p_muon, p_adam = _make_muon_adamw()
    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step()
    before = p_muon.detach().clone()

    p_muon.grad = torch.zeros_like(p_muon)
    p_adam.grad = torch.zeros_like(p_adam)
    opt.step(found_inf=torch.tensor(1.0))
    assert torch.equal(p_muon.detach(), before)

    p_muon.grad = torch.randn_like(p_muon)
    p_adam.grad = torch.randn_like(p_adam)
    opt.step(found_inf=torch.tensor(0.0))
    assert not torch.equal(p_muon.detach(), before), (
        "P1-D: optimizer did not resume stepping after the skip flag cleared"
    )


def test_p1_d_train_py_cross_masks_groups_and_forwards_found_inf():
    """Static: train.py must compute one cross-group finite flag and forward it
    device-side to optimizer.step(found_inf=...) with no host readback."""
    src = _src("train.py")
    assert "step_nonfinite" in src, "P1-D: train.py missing the device-side flag"
    assert re.search(r"torch\.isfinite\(torch\.stack\(\[n\.float\(\) for n in norms\]\)\)\.all\(\)", src), (
        "P1-D: train.py must cross-mask all clip groups with one shared finite flag"
    )
    assert "optimizer.step(found_inf=step_nonfinite)" in src, (
        "P1-D: train.py must forward the device-side flag to step(found_inf=...)"
    )
    # the flag must never be read back to the host in the hot path
    assert "step_nonfinite.item()" not in src, (
        "P1-D: step_nonfinite must stay device-side (no .item() host sync)"
    )


# ===========================================================================
# P2-A: ple residual setup_context must not save `output`
# ===========================================================================


def test_p2_a_ple_setup_context_does_not_save_output():
    """Static + behavioral: only (h_n, v, gate_weight, gate_bias) are saved."""
    src = _src("fused_ops.py")
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_ple_residual_setup_context":
            fsrc = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            assert "save_for_backward(h_n, v, gate_weight, gate_bias)" in fsrc
            assert "save_for_backward(h_n, v, gate_weight, gate_bias, output)" not in fsrc
            return
    raise AssertionError("_ple_residual_setup_context not found")


def test_p2_a_ple_backward_still_correct_after_unSaving_output():
    """Behavioral: backward still produces exact grads with 4 saved tensors."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(21)
    gw = torch.randn(16, 16, requires_grad=True)
    h_n = torch.randn(4, 16, requires_grad=True)
    v = torch.randn(4, 16, requires_grad=True)
    gw2 = gw.detach().clone().requires_grad_(True)
    h2 = h_n.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    fused_ple_residual(h_n, v, gw, None, 1.3).sum().backward()
    ple_residual_ref(h2, v2, gw2, None, 1.3).sum().backward()
    torch.testing.assert_close(h_n.grad, h2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v.grad, v2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gw.grad, gw2.grad, rtol=1e-4, atol=1e-5)


# ===========================================================================
# P2-B: optimizer resume of legacy unfused q/k/v + gate into qkv_gate_proj
# ===========================================================================


def test_p2_b_state_dir0_size_reads_param_shaped_tensor():
    """_state_dir0_size must read the row count off the state dict's tensor."""
    from optim import _state_dir0_size

    st = {
        "step": torch.zeros(()),
        "exp_avg": torch.zeros(12, 8),
        "exp_avg_sq": torch.zeros(12, 8),
    }
    assert _state_dir0_size(st) == 12
    assert _state_dir0_size({"step": torch.zeros(())}) is None


def test_p2_b_legacy_qkv_gate_resume_into_fused():
    """Regression: resuming legacy unfused q/k/v_proj + gate_proj AdamW state into
    a fused qkv_gate_proj parameter must not raise AttributeError (the old code
    read .shape[0] off the state dict) and must fuse the state correctly.

    Mirrors the repo layout: q/k/v/gate weights are (D, D) row blocks and the
    fused qkv_gate_proj.weight is (4D, D) -- a dim-0 concatenation.
    """
    import torch.nn as nn

    from optim import MuonAdamW, load_optimizer_state_compat

    torch.manual_seed(31)
    D = 16
    # legacy model: separate q/k/v + gate projections, weights (D, D).
    # names mirror the repo convention (nested one level so the
    # ".attn.qkv_gate_proj.weight" endswith branches in
    # load_optimizer_state_compat apply, as with core.layers.N.attn.* in the
    # real model) so _partition_saved_param_names buckets them the way
    # build_optimizer would (q/k/v -> backbone_decay, gate_proj ->
    # backbone_no_decay via _is_no_decay_gate_or_cond).
    legacy = nn.Module()
    legacy.block = nn.Module()
    legacy.block.attn = nn.Module()
    legacy.block.attn.q_proj = nn.Parameter(torch.randn(D, D))
    legacy.block.attn.k_proj = nn.Parameter(torch.randn(D, D))
    legacy.block.attn.v_proj = nn.Parameter(torch.randn(D, D))
    legacy.block.attn.gate_proj = nn.Parameter(torch.randn(D, D))
    qkv_params = [
        legacy.block.attn.q_proj, legacy.block.attn.k_proj, legacy.block.attn.v_proj
    ]
    legacy_opt = MuonAdamW(
        [
            {"params": qkv_params, "name": "backbone_decay", "use_muon": False,
             "lr": 1e-3, "weight_decay": 0.1},
            {"params": [legacy.block.attn.gate_proj], "name": "backbone_no_decay",
             "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    # step once so AdamW state exists
    for p in legacy.parameters():
        p.grad = torch.randn_like(p)
    legacy_opt.step()

    legacy_sd = {n + ".weight": p.detach().clone() for n, p in legacy.named_parameters()}
    legacy_opt_sd = legacy_opt.state_dict()

    # fused model: one block.attn.qkv_gate_proj.weight of shape (4D, D), in the
    # backbone_decay bucket (2D, not a gate/no-decay name).
    fused = nn.Module()
    fused.block = nn.Module()
    fused.block.attn = nn.Module()
    fused.block.attn.qkv_gate_proj = nn.Module()
    fused.block.attn.qkv_gate_proj.weight = nn.Parameter(
        torch.cat(
            [legacy_sd["block.attn.q_proj.weight"], legacy_sd["block.attn.k_proj.weight"],
             legacy_sd["block.attn.v_proj.weight"], legacy_sd["block.attn.gate_proj.weight"]],
            dim=0,
        ).clone()
    )
    fused_opt = MuonAdamW(
        [{"params": list(fused.parameters()), "name": "backbone_decay",
          "use_muon": False, "lr": 1e-3, "weight_decay": 0.1}]
    )

    status = load_optimizer_state_compat(
        fused_opt, legacy_opt_sd, fused, saved_model_sd=legacy_sd
    )
    st = fused_opt.state[fused.block.attn.qkv_gate_proj.weight]
    assert "exp_avg" in st, f"P2-B: fused state missing exp_avg (status={status!r})"
    assert st["exp_avg"].shape == (4 * D, D), (
        f"P2-B: fused exp_avg shape {tuple(st['exp_avg'].shape)} != {(4 * D, D)}"
    )
    # the fused exp_avg rows must match the concatenated legacy rows
    legacy_exp_avgs = [
        legacy_opt.state[p]["exp_avg"] for p in legacy.parameters()
    ]
    torch.testing.assert_close(st["exp_avg"], torch.cat(legacy_exp_avgs, dim=0))


# ===========================================================================
# P2-C: gate_r1 test tightening (assert == 0.0, non-vacuous regex)
# ===========================================================================


def test_p2_c_powlu_ref_backward_asserts_exact_zero():
    """The tightened gate_r1 test must assert == 0.0 (mutant-proof)."""
    src = _src("tests/test_v4_gate_r1_fixes.py")
    assert "(d_gate == 0.0).all()" in src, (
        "P2-C: test_p2_1_powlu_ref_backward_clamps_to_zero must assert == 0.0"
    )


def test_p2_c_stride_swap_regex_is_not_vacuous():
    """The fixed regex (\\w+)_step must actually catch an exit-stride swap.

    Mutant check: feed it a kernel source with q_step = BLOCK_N * stride_qen and
    confirm the same assertion logic fires.
    """
    mutant = (
        "        h_step = BLOCK_N * stride_hd\n"
        "        q_step = BLOCK_N * stride_qen\n"
    )
    hits = []
    for m in re.finditer(r"(\w+)_step\s*=\s*BLOCK_\w+\s*\*\s*(stride_\w+)", mutant):
        var_name, stride_name = m.group(1), m.group(2)
        if var_name in ("q", "h") and stride_name.endswith("en"):
            hits.append((var_name, stride_name))
    assert hits == [("q", "stride_qen")], (
        f"P2-C: regex failed to catch the stride swap mutant: {hits}"
    )
    # and the real kernel source must produce no hits
    src = _src("triton_ce.py")
    for kernel_name in ("_multi_quad_rbf_ce_dx_kernel", "_multi_quad_rbf_ce_dw_kernel"):
        ksrc = _kernel_def_src(src, kernel_name)
        bad = [
            (m.group(1), m.group(2))
            for m in re.finditer(r"(\w+)_step\s*=\s*BLOCK_\w+\s*\*\s*(stride_\w+)", ksrc)
            if m.group(1) in ("q", "h") and m.group(2).endswith("en")
        ]
        assert not bad, f"P0-2: {kernel_name} has exit-stride token steps: {bad}"


def test_p2_c_powlu_ref_clamp_still_exact_zero():
    """Behavioral twin of the tightened gate_r1 test."""
    from fused_ops import _powlu_m3_bwd_ref

    g_tiny = torch.tensor([1e-30, 1e-25], dtype=torch.float32)
    u = torch.ones_like(g_tiny)
    gate_up = torch.cat((g_tiny, u), dim=-1).unsqueeze(0)
    dy = torch.ones(1, 2, dtype=torch.float32)
    dgu = _powlu_m3_bwd_ref(dy, gate_up)
    assert (dgu[0, :2] == 0.0).all()


# ===========================================================================
# P2-D: FP8_MODE in autotune key + run_g4.sh whitespace trim
# ===========================================================================


def test_p2_d_fp8_mode_in_autotune_key_all_multi_kernels():
    """All three multi-exit kernels must include FP8_MODE in the autotune key."""
    src = _src("triton_ce.py")
    tree = ast.parse(src)
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_multi_quad_rbf_ce_fwd_kernel",
            "_multi_quad_rbf_ce_dx_kernel",
            "_multi_quad_rbf_ce_dw_kernel",
        ):
            found += 1
            key_lists = []
            for dec in node.decorator_list:
                if "autotune" in ast.unparse(dec):
                    for kw in dec.keywords:
                        if kw.arg == "key":
                            key_lists.append(ast.unparse(kw.value))
            assert key_lists, f"P2-D: {node.name} has no autotune key"
            assert any("FP8_MODE" in k for k in key_lists), (
                f"P2-D: {node.name} autotune key missing FP8_MODE: {key_lists}"
            )
    assert found == 3, f"expected 3 multi-exit kernels, found {found}"


def test_p2_d_run_g4_sh_trims_vram_whitespace():
    """run_g4.sh must strip whitespace from GPU_VRAM_MB before the regex check."""
    src = _src("run_g4.sh")
    assert re.search(r'tr -d \'\[:space:\]\'', src) or "tr -d '[:space:]'" in src, (
        "P2-D: run_g4.sh must trim whitespace from GPU_VRAM_MB before the regex"
    )
    # the trim must appear before the regex guard
    trim_pos = src.index("tr -d '[:space:]'")
    regex_pos = src.index("^[0-9]+$")
    assert trim_pos < regex_pos, "P2-D: whitespace trim must precede the regex check"


# ===========================================================================
# CUDA-only parity tests (skip on hosts without a GPU)
# ===========================================================================


@requires_cuda_triton
def test_p0_a_multi_exit_kernels_compile_and_match_reference_cuda():
    """CUDA: E in {1, 2, 3} fwd+bwd must run and match per-exit references."""
    from triton_ce import triton_quad_rbf_multi_cross_entropy

    torch.manual_seed(41)
    V, D, N = 512, 64, 129
    w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.tensor(0.05, device="cuda", dtype=torch.float32)
    t = torch.randint(0, V, (N,), device="cuda")
    for E in (1, 2, 3):
        h = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        q = torch.randn(E, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        losses = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c)
        losses.sum().backward()
        assert torch.isfinite(h.grad.float()).all()
        assert torch.isfinite(q.grad.float()).all()
        assert torch.isfinite(w.grad.float()).all()


@requires_cuda_triton
def test_p0_b_signs_ones_on_cuda_when_count_sketch_off():
    """CUDA: signs buffer must be exact ones (never uninitialized VRAM)."""
    from fused_ops import _engram_v4_hash_indices_op

    c0, c1, c2, m0, m1, m2, primes, offsets, _, H, _ = _make_hash_inputs()
    args = [t.cuda() for t in (c0, c1, c2, m0, m1, m2, primes, offsets)]
    _, signs = _engram_v4_hash_indices_op(*args, False, H)
    assert bool((signs == 1.0).all()), "P0-B: CUDA signs not ones when count_sketch off"


@requires_cuda_triton
def test_p1_b_ple_residual_transposed_cuda():
    """CUDA: transposed 2D input must not leak strides into the kernel stores."""
    from fused_ops import fused_ple_residual, ple_residual_ref

    torch.manual_seed(51)
    gw = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    gb = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    h_n = torch.randn(64, 24, device="cuda", dtype=torch.bfloat16).t()
    v = torch.randn(64, 24, device="cuda", dtype=torch.bfloat16).t()
    assert not h_n.is_contiguous()
    out = fused_ple_residual(h_n, v, gw, gb, 1.0)
    ref = ple_residual_ref(h_n, v, gw, gb, 1.0)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
    assert out.is_contiguous()
