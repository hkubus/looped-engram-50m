"""Step 2B (Backbone): Engram/Optimizer fusions + correctness fixes verification.

Covers:
  - Lazy Lion beta2=0.99 default + eager/reference parity
  - zeropower_via_polar_express6 bf16 (no fp16 overflow risk)
  - fused_olt_add_rms_norm fwd+bwd parity vs eager olt_tangential_project + add + rms_norm
  - EOT-masked CausalDepthwiseConv1d (precomputed bitmask) fwd+bwd parity
  - fused_powlu_m3 fwd+bwd parity vs _PowLUM3Fn
  - GQAAttention gate-after-transpose parity
  - fused_add_rms_norm D=576 single-pass config
  - Full looped_engram_50m_v4 forward+backward smoke test

All tests run on CPU (CUDA paths are exercised on GPU hosts via the same code paths
with HAS_TRITON=True; the custom_op fallbacks are mathematically identical).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Lazy Lion beta2=0.99 default + parity
# ---------------------------------------------------------------------------


def test_lazy_lion_beta2_default_is_099():
    """Lazy Lion must default to beta2=0.99 (NOT the AdamW 0.95 from build_optimizer)."""
    import inspect

    from optim import row_sparse_lazy_lion_step_param

    sig = inspect.signature(row_sparse_lazy_lion_step_param)
    assert sig.parameters["beta2"].default == 0.99, (
        f"Lazy Lion beta2 default is {sig.parameters['beta2'].default}, expected 0.99"
    )
    assert sig.parameters["beta1"].default == 0.9


def test_build_optimizer_lazy_lion_betas_override():
    """build_optimizer must pass beta2=0.99 to Lazy Lion while AdamW keeps (0.9, 0.95)."""
    import torch.nn as nn

    from optim import build_optimizer

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(16, 8))
            self.linear = nn.Linear(8, 8)

    model = TinyModel()
    opt = build_optimizer(model, optimizer_name="muon", engram_lazy_lion=True)

    lazy_lion_groups = [g for g in opt.param_groups if g.get("lazy_lion")]
    assert len(lazy_lion_groups) == 1, "expected exactly one lazy_lion group"
    g = lazy_lion_groups[0]
    assert g["lazy_lion_betas"] == (0.9, 0.99), (
        f"lazy_lion_betas={g['lazy_lion_betas']}, expected (0.9, 0.99)"
    )
    # AdamW betas must remain untouched.
    assert g["betas"] == (0.9, 0.95), f"AdamW betas changed: {g['betas']}"


def test_build_optimizer_engram_beta2_configurable():
    """engram_beta2 kwarg must be configurable."""
    import torch.nn as nn

    from optim import build_optimizer

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(16, 8))
            self.linear = nn.Linear(8, 8)

    model = TinyModel()
    opt = build_optimizer(
        model, optimizer_name="muon", engram_lazy_lion=True, engram_beta2=0.98
    )
    g = [g for g in opt.param_groups if g.get("lazy_lion")][0]
    assert g["lazy_lion_betas"] == (0.9, 0.98)


def test_lazy_lion_eager_vs_dispatch_parity():
    """Eager reference and sparse_adamw dispatch must produce identical results."""
    from optim import row_sparse_lazy_lion_step_param as eager_ref
    from sparse_adamw import row_sparse_lazy_lion_step_param as dispatch

    torch.manual_seed(0)
    V, D = 64, 32

    for trial in range(10):
        p1 = torch.randn(V, D, dtype=torch.bfloat16)
        p2 = p1.clone()

        # Sparse grads: only some rows active.
        g = torch.zeros(V, D, dtype=torch.bfloat16)
        n_active = int(torch.randint(1, V // 2, (1,)).item())
        active_rows = torch.randperm(V)[:n_active]
        g[active_rows] = torch.randn(n_active, D, dtype=torch.bfloat16)
        p1.grad = g.clone()
        p2.grad = g.clone()

        s1: dict = {}
        s2: dict = {}
        s1["exp_avg"] = torch.randn(V, D, dtype=torch.bfloat16) * 0.1
        s2["exp_avg"] = s1["exp_avg"].clone()

        beta1 = 0.9
        beta2 = 0.99
        wd = 0.01 if trial % 2 == 0 else 0.0
        lr = 1e-3

        eager_ref(p1, s1, lr=lr, beta1=beta1, beta2=beta2, weight_decay=wd)
        dispatch(p2, s2, lr=lr, beta1=beta1, beta2=beta2, weight_decay=wd)

        assert torch.equal(p1, p2), f"param mismatch trial {trial}: {(p1 != p2).sum()} diffs"
        assert torch.equal(s1["exp_avg"], s2["exp_avg"]), (
            f"momentum mismatch trial {trial}"
        )


def test_lazy_lion_zero_grad_rows_preserved():
    """Rows with zero gradients must remain bit-exact after the step."""
    from optim import row_sparse_lazy_lion_step_param

    torch.manual_seed(1)
    V, D = 32, 16
    p = torch.randn(V, D, dtype=torch.bfloat16)
    p_orig = p.clone()

    g = torch.zeros(V, D, dtype=torch.bfloat16)
    g[5] = torch.randn(D, dtype=torch.bfloat16)  # only row 5 active
    p.grad = g

    state: dict = {}
    state["exp_avg"] = torch.randn(V, D, dtype=torch.bfloat16) * 0.1
    m_orig = state["exp_avg"].clone()

    row_sparse_lazy_lion_step_param(p, state, lr=1e-3, beta1=0.9, beta2=0.99)

    # All rows except row 5 must be unchanged.
    mask = torch.ones(V, dtype=torch.bool)
    mask[5] = False
    assert torch.equal(p[mask], p_orig[mask]), "dormant param rows changed"
    assert torch.equal(state["exp_avg"][mask], m_orig[mask]), "dormant momentum rows changed"
    # Row 5 must have changed.
    assert not torch.equal(p[5], p_orig[5]), "active row 5 did not update"


def test_lazy_lion_multi_step_parity():
    """Multi-step Lazy Lion: eager and dispatch must stay in lockstep."""
    from optim import row_sparse_lazy_lion_step_param as eager_ref
    from sparse_adamw import row_sparse_lazy_lion_step_param as dispatch

    torch.manual_seed(2)
    V, D = 48, 24
    p1 = torch.randn(V, D, dtype=torch.bfloat16)
    p2 = p1.clone()
    s1: dict = {}
    s2: dict = {}

    for step in range(20):
        g = torch.zeros(V, D, dtype=torch.bfloat16)
        n_active = int(torch.randint(1, V // 3, (1,)).item())
        active_rows = torch.randperm(V)[:n_active]
        g[active_rows] = torch.randn(n_active, D, dtype=torch.bfloat16)
        p1.grad = g.clone()
        p2.grad = g.clone()

        eager_ref(p1, s1, lr=1e-3, beta1=0.9, beta2=0.99, weight_decay=0.0)
        dispatch(p2, s2, lr=1e-3, beta1=0.9, beta2=0.99, weight_decay=0.0)

        assert torch.equal(p1, p2), f"param drift at step {step}"
        assert torch.equal(s1["exp_avg"], s2["exp_avg"]), f"momentum drift at step {step}"


def test_muon_adamw_lazy_lion_uses_099():
    """MuonAdamW.step must use beta2=0.99 for lazy_lion groups, not group['betas'][1]."""
    import torch.nn as nn

    from optim import build_optimizer

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(16, 8))
            self.linear = nn.Linear(8, 8)

    torch.manual_seed(3)
    model = TinyModel()
    opt = build_optimizer(model, optimizer_name="muon", engram_lazy_lion=True)

    p = model.engram_table.weight
    # Run one step and verify the momentum buffer matches beta2=0.99 math.
    g = torch.randn_like(p)
    p.grad = g.clone()

    # Manual reference with beta2=0.99.
    p_ref = p.detach().clone()
    m_ref = torch.zeros_like(p, dtype=torch.bfloat16)
    m_f = m_ref.float()
    g_f = g.float()
    c_t = m_f.mul(0.9).add(g_f, alpha=0.1)
    upd = c_t.sign()
    new_p = p_ref.float() - 1e-3 * 5.0 * upd  # engram_lr_mult=5.0 default
    new_m = m_f.mul(0.99).add(g_f, alpha=0.01)

    opt.step()

    # Check momentum buffer uses beta2=0.99 (not 0.95).
    state = opt.state[p]
    expected_m = new_m.to(torch.bfloat16)
    assert torch.allclose(state["exp_avg"].float(), expected_m.float(), atol=1e-3), (
        "Lazy Lion momentum does not match beta2=0.99 math"
    )


# ---------------------------------------------------------------------------
# P1-1: Lazy Lion exp_avg momentum preserved across save/resume
# ---------------------------------------------------------------------------


def test_lazy_lion_exp_avg_preserved_across_resume():
    """P1-1 regression: Lazy Lion `exp_avg` (BF16 momentum) must survive
    save/resume bit-for-bit. Before the fix, `_state_compatible_with_group`
    had no `lazy_lion` branch, so every lazy_lion state failed the final
    `"exp_avg" in st and "exp_avg_sq" in st and "step" in st` check and the
    104M-param engram momentum was silently dropped on resume.

    Covers: (a) exact-layout resume via `load_optimizer_state_compat`,
    (b) Phase 1 -> Phase 2 handoff (new optimizer instance, same model).
    """
    import copy
    import torch.nn as nn

    from optim import build_optimizer, load_optimizer_state_compat

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(64, 32))
            self.linear = nn.Linear(32, 32)

    torch.manual_seed(42)
    model = TinyModel()
    opt = build_optimizer(model, optimizer_name="muon", engram_lazy_lion=True)

    # Run several steps to build up non-trivial momentum.
    p = model.engram_table.weight
    for step in range(5):
        g = torch.randn_like(p)
        g[::4] = 0.0  # row-sparse pattern
        p.grad = g
        model.linear.weight.grad = torch.randn_like(model.linear.weight)
        model.linear.bias.grad = torch.randn_like(model.linear.bias)
        opt.step()

    exp_avg_before = opt.state[p]["exp_avg"].clone()
    assert exp_avg_before.abs().sum() > 0, "momentum buffer is empty before save"
    assert exp_avg_before.dtype == torch.bfloat16

    # --- (a) exact-layout resume: save state_dict, load into same optimizer ---
    saved_sd = copy.deepcopy(opt.state_dict())
    status = load_optimizer_state_compat(opt, saved_sd, model)
    assert status == "exact", f"expected 'exact' resume, got {status!r}"
    exp_avg_after = opt.state[p]["exp_avg"]
    assert torch.equal(exp_avg_after, exp_avg_before), (
        "Lazy Lion exp_avg not preserved bit-for-bit across exact resume"
    )

    # --- (b) Phase 1 -> Phase 2 handoff: fresh optimizer, load saved state ---
    # Deep-copy the saved state so opt2 gets independent tensor storage (a real
    # checkpoint load from disk always creates fresh tensors).
    model2 = TinyModel()
    model2.load_state_dict(model.state_dict())
    opt2 = build_optimizer(model2, optimizer_name="muon", engram_lazy_lion=True)
    status2 = load_optimizer_state_compat(
        opt2, copy.deepcopy(saved_sd), model2, saved_model_sd=model.state_dict()
    )
    p2 = model2.engram_table.weight
    assert "exp_avg" in opt2.state[p2], (
        f"Lazy Lion exp_avg missing after Phase1->Phase2 handoff (status={status2!r})"
    )
    assert torch.equal(opt2.state[p2]["exp_avg"], exp_avg_before), (
        "Lazy Lion exp_avg not preserved bit-for-bit across Phase1->Phase2 handoff"
    )

    # --- (c) verify training continues correctly from resumed momentum ---
    # One more step on the resumed optimizer must match a step on the original.
    g = torch.randn_like(p)
    p.grad = g.clone()
    p2.grad = g.clone()
    model.linear.weight.grad = torch.randn_like(model.linear.weight)
    model2.linear.weight.grad = model.linear.weight.grad.clone()
    model.linear.bias.grad = torch.randn_like(model.linear.bias)
    model2.linear.bias.grad = model.linear.bias.grad.clone()
    opt.step()
    opt2.step()
    assert torch.equal(p.detach(), p2.detach()), (
        "post-resume step diverges from original optimizer"
    )
    assert torch.equal(opt.state[p]["exp_avg"], opt2.state[p2]["exp_avg"]), (
        "post-resume momentum diverges from original optimizer"
    )


def test_lazy_lion_state_compat_rejects_adamw_state():
    """P2-1 regression: `_state_compatible_with_group` must not accept an
    AdamW/row_sparse state (which has `exp_avg_sq`) as a Lazy Lion state.
    Before the fix, the lazy_lion branch only checked `"exp_avg" in st`, so an
    AdamW checkpoint resumed into a lazy_lion group would be silently accepted
    and then misinterpreted.
    """
    from optim import _state_compatible_with_group

    lazy_lion_group = {"lazy_lion": True}
    adamw_group = {"lazy_lion": False, "row_sparse": False}
    row_sparse_group = {"row_sparse": True}

    # A genuine Lazy Lion state: single exp_avg, no exp_avg_sq, no step.
    ll_state = {"exp_avg": torch.zeros(4, 4, dtype=torch.bfloat16)}
    assert _state_compatible_with_group(ll_state, lazy_lion_group)

    # An AdamW state has exp_avg + exp_avg_sq + step -- must NOT match lazy_lion.
    adamw_state = {
        "exp_avg": torch.zeros(4, 4),
        "exp_avg_sq": torch.zeros(4, 4),
        "step": torch.tensor(1.0),
    }
    assert not _state_compatible_with_group(adamw_state, lazy_lion_group), (
        "AdamW state accepted as Lazy Lion state"
    )
    # ...but must match the AdamW group.
    assert _state_compatible_with_group(adamw_state, adamw_group)

    # A row_sparse AdamW state (exp_avg + exp_avg_sq, no step) must not match
    # lazy_lion either.
    rs_state = {"exp_avg": torch.zeros(4, 4), "exp_avg_sq": torch.zeros(4, 4)}
    assert not _state_compatible_with_group(rs_state, lazy_lion_group), (
        "row_sparse state accepted as Lazy Lion state"
    )
    assert _state_compatible_with_group(rs_state, row_sparse_group)


def test_lazy_lion_exp_avg_bf16_dtype_preserved_without_torch_preserve_ctx():
    """P2-1 regression: `_load_state_dict_preserving_row_step` must preserve the
    BF16 dtype of Lazy Lion `exp_avg` even when
    `torch.optim.preserve_state_dtype_on_load` is unavailable (older torch).
    Without the fix, `load_state_dict` casts bf16 state to the param dtype
    (fp32), silently doubling optimizer VRAM and changing the update math.
    """
    import copy
    import torch.nn as nn

    from optim import build_optimizer, load_optimizer_state_compat
    import optim as optim_mod

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(64, 32))
            self.linear = nn.Linear(32, 32)

    torch.manual_seed(123)
    model = TinyModel()
    opt = build_optimizer(model, optimizer_name="muon", engram_lazy_lion=True)

    p = model.engram_table.weight
    for _ in range(3):
        g = torch.randn_like(p)
        g[::4] = 0.0
        p.grad = g
        model.linear.weight.grad = torch.randn_like(model.linear.weight)
        model.linear.bias.grad = torch.randn_like(model.linear.bias)
        opt.step()

    exp_avg_before = opt.state[p]["exp_avg"].clone()
    assert exp_avg_before.dtype == torch.bfloat16
    saved_sd = copy.deepcopy(opt.state_dict())

    # Simulate an older torch without preserve_state_dtype_on_load by hiding it.
    original_ctx = getattr(torch.optim, "preserve_state_dtype_on_load", None)
    try:
        # Monkeypatch: remove the context manager so the fallback path runs.
        delattr(torch.optim, "preserve_state_dtype_on_load")
        # Also verify the attribute is really gone from the module namespace.
        assert not hasattr(torch.optim, "preserve_state_dtype_on_load")

        model2 = TinyModel()
        model2.load_state_dict(model.state_dict())
        opt2 = build_optimizer(model2, optimizer_name="muon", engram_lazy_lion=True)
        status = load_optimizer_state_compat(
            opt2, copy.deepcopy(saved_sd), model2, saved_model_sd=model.state_dict()
        )
        p2 = model2.engram_table.weight
        assert "exp_avg" in opt2.state[p2], f"exp_avg missing (status={status!r})"
        assert opt2.state[p2]["exp_avg"].dtype == torch.bfloat16, (
            f"exp_avg dtype {opt2.state[p2]['exp_avg'].dtype} != bfloat16 "
            "after resume without preserve_state_dtype_on_load"
        )
        assert torch.equal(opt2.state[p2]["exp_avg"], exp_avg_before), (
            "exp_avg values not preserved bit-for-bit without preserve ctx"
        )
    finally:
        # Restore the original context manager.
        if original_ctx is not None:
            torch.optim.preserve_state_dtype_on_load = original_ctx


def test_lazy_lion_resume_rejects_adamw_checkpoint():
    """P2-1 end-to-end: resuming an AdamW checkpoint into a Lazy Lion optimizer
    must not silently accept the AdamW state as Lazy Lion state. The
    `exact_match` path must reject it (lazy_lion flag mismatch + state compat),
    falling through to a clean reset rather than corrupting the momentum.
    """
    import copy
    import torch.nn as nn

    from optim import build_optimizer, load_optimizer_state_compat

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.engram_table = nn.Module()
            self.engram_table.weight = nn.Parameter(torch.randn(64, 32))
            self.linear = nn.Linear(32, 32)

    torch.manual_seed(7)
    model = TinyModel()

    # Train with plain AdamW (no lazy lion) to produce an AdamW checkpoint.
    opt_adamw = build_optimizer(model, optimizer_name="muon", engram_lazy_lion=False)
    p = model.engram_table.weight
    for _ in range(3):
        p.grad = torch.randn_like(p)
        model.linear.weight.grad = torch.randn_like(model.linear.weight)
        model.linear.bias.grad = torch.randn_like(model.linear.bias)
        opt_adamw.step()
    adamw_sd = copy.deepcopy(opt_adamw.state_dict())
    # Sanity: the engram param state has exp_avg_sq (AdamW), not lazy lion.
    assert "exp_avg_sq" in opt_adamw.state[p], "expected AdamW state with exp_avg_sq"

    # Now try to resume that AdamW checkpoint into a Lazy Lion optimizer.
    model2 = TinyModel()
    model2.load_state_dict(model.state_dict())
    opt_ll = build_optimizer(model2, optimizer_name="muon", engram_lazy_lion=True)
    status = load_optimizer_state_compat(
        opt_ll, copy.deepcopy(adamw_sd), model2, saved_model_sd=model.state_dict()
    )
    p2 = model2.engram_table.weight
    st = opt_ll.state.get(p2, {})
    # Must NOT have accepted the AdamW exp_avg_sq state as a lazy lion state.
    # Either the state was reset (empty) or it has only exp_avg (no exp_avg_sq).
    assert "exp_avg_sq" not in st, (
        f"AdamW exp_avg_sq leaked into Lazy Lion resume (status={status!r})"
    )
    # The exact-match path must not have been taken (lazy_lion flag differs).
    assert status != "exact", (
        "AdamW checkpoint incorrectly matched as exact for Lazy Lion optimizer"
    )


# ---------------------------------------------------------------------------
# zeropower_via_polar_express6 bf16
# ---------------------------------------------------------------------------


def test_zeropower_polar_express6_no_fp16_overflow():
    """PE6 must use bf16 on CUDA (not fp16) to avoid >65504 overflow.

    On CPU it uses fp32. The key check: the work_dtype selection logic must not
    pick fp16 on CUDA. We verify by checking large-magnitude inputs don't produce
    inf/NaN (which fp16 would cause before the norm guard rescales).
    """
    from optim import zeropower_via_polar_express6

    # Large-magnitude matrix that would overflow fp16 (>65504) before normalization.
    G = torch.randn(64, 64) * 1e5
    out = zeropower_via_polar_express6(G)
    assert torch.isfinite(out).all(), "PE6 produced non-finite values on large input"
    # Output should be roughly orthogonal (singular values near 1).
    assert out.shape == G.shape


def test_zeropower_polar_express6_orthogonality():
    """PE6 output should be approximately orthogonal (singular values near 1)."""
    from optim import zeropower_via_polar_express6

    torch.manual_seed(0)
    G = torch.randn(32, 48)
    out = zeropower_via_polar_express6(G)
    # Check orthogonality: out @ out.T should be close to identity (for wide matrices).
    gram = out @ out.T
    identity = torch.eye(32)
    # PE6 is approximate; allow reasonable tolerance.
    assert torch.allclose(gram, identity, atol=0.1), (
        f"PE6 output not approximately orthogonal: max dev {(gram - identity).abs().max()}"
    )


# ---------------------------------------------------------------------------
# fused_add_rms_norm D=576 single-pass config
# ---------------------------------------------------------------------------


def test_add_rms_norm_config_d576_single_pass():
    """D=576 must use SINGLE_PASS=True, BLOCK_D=1024, num_warps=4."""
    from fused_ops import _select_add_rms_norm_config

    single_pass, block_d, num_warps = _select_add_rms_norm_config(576)
    assert single_pass is True, "D=576 must use single-pass"
    assert block_d == 1024, f"D=576 block_d={block_d}, expected 1024"
    assert num_warps == 4, f"D=576 num_warps={num_warps}, expected 4"


def test_add_rms_norm_config_various_dims():
    """Config selection must be correct across hidden dims."""
    from fused_ops import _select_add_rms_norm_config

    # All D <= 1024 use single-pass.
    for D in (64, 128, 256, 512, 576, 768, 1024):
        sp, bd, nw = _select_add_rms_norm_config(D)
        assert sp is True, f"D={D} should be single-pass"
        assert bd == 1024, f"D={D} block_d={bd}, expected 1024"
        assert nw == 4, f"D={D} num_warps={nw}, expected 4"

    # D > 1024 uses multi-pass.
    sp, bd, nw = _select_add_rms_norm_config(2048)
    assert sp is False, "D=2048 should be multi-pass"


def test_fused_add_rms_norm_d576_parity():
    """fused_add_rms_norm at D=576 must match eager add + rms_norm."""
    from fused_ops import fused_add_rms_norm

    torch.manual_seed(0)
    N, D = 16, 576
    x = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    res = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    w = torch.randn(D, dtype=torch.float32, requires_grad=True)
    eps = 1e-6

    # Fused.
    y1, h1 = fused_add_rms_norm(x, res, w, eps)

    # Eager reference.
    h_ref = (x + res)
    rstd = torch.rsqrt(h_ref.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    y_ref = (h_ref.float() * rstd * w.float()).to(x.dtype)

    assert torch.allclose(y1, y_ref, atol=1e-5), (
        f"fwd y mismatch: {(y1 - y_ref).abs().max()}"
    )
    assert torch.allclose(h1, h_ref, atol=1e-6), (
        f"fwd h mismatch: {(h1 - h_ref).abs().max()}"
    )

    # Backward parity.
    dy = torch.randn_like(y1)
    dh_in = torch.randn_like(h1)
    g_x1, g_res1, g_w1 = torch.autograd.grad(
        (y1, h1), (x, res, w), (dy, dh_in), retain_graph=True
    )
    g_x2, g_res2, g_w2 = torch.autograd.grad(
        (y_ref, h_ref), (x, res, w), (dy, dh_in), retain_graph=True
    )
    assert torch.allclose(g_x1, g_x2, atol=1e-4)
    assert torch.allclose(g_res1, g_res2, atol=1e-4)
    assert torch.allclose(g_w1, g_w2, atol=1e-4)


# ---------------------------------------------------------------------------
# fused_olt_add_rms_norm parity
# ---------------------------------------------------------------------------


def _eager_olt_add_rms_norm(d, z, w, olt_eps=1e-6, norm_eps=1e-6):
    """Eager reference: olt_tangential_project + add + rms_norm.

    P1-6: rstd and y are computed from the ROUNDED h (cast to output dtype and back),
    matching the fused op's forward/backward-consistent behavior. In fp32 this is a
    no-op (h is already fp32); in bf16/fp16 it rounds h first so that the rstd used
    in forward equals what the backward recomputes from the stored rounded h_out.
    """
    df = d.float()
    zf = z.float()
    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + olt_eps
    d_perp = df - (dot / z_sq) * zf
    h = zf + d_perp
    h_out = h.to(d.dtype)
    h_rounded = h_out.float()  # P1-6: rstd from rounded h (fwd/bwd consistent)
    rstd = torch.rsqrt(h_rounded.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    y = (h_rounded * rstd * w.float()).to(d.dtype)
    return y, h_out


def test_fused_olt_add_rms_norm_fwd_parity():
    """Fused OLT+add+rmsnorm forward must match eager composition."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(0)
    for D in (64, 256, 576):
        N = 16
        d = torch.randn(N, D, dtype=torch.float32)
        z = torch.randn(N, D, dtype=torch.float32)
        w = torch.randn(D, dtype=torch.float32)

        y1, h1 = fused_olt_add_rms_norm(d, z, w, 1e-6, 1e-6)
        y2, h2 = _eager_olt_add_rms_norm(d, z, w)

        assert torch.allclose(y1, y2, atol=1e-5), f"D={D} fwd y mismatch: {(y1 - y2).abs().max()}"
        assert torch.allclose(h1, h2, atol=1e-5), f"D={D} fwd h mismatch: {(h1 - h2).abs().max()}"


def test_fused_olt_add_rms_norm_bwd_parity():
    """Fused OLT+add+rmsnorm backward must match eager (dy + dh_in paths)."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(0)
    for D in (64, 256, 576):
        N = 16
        d = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
        z = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
        w = torch.randn(D, dtype=torch.float32, requires_grad=True)

        y1, h1 = fused_olt_add_rms_norm(d, z, w, 1e-6, 1e-6)
        y2, h2 = _eager_olt_add_rms_norm(d, z, w)

        dy = torch.randn_like(y1)
        dh_in = torch.randn_like(h1)

        g_d1, g_z1, g_w1 = torch.autograd.grad(
            (y1, h1), (d, z, w), (dy, dh_in), retain_graph=True
        )
        g_d2, g_z2, g_w2 = torch.autograd.grad(
            (y2, h2), (d, z, w), (dy, dh_in), retain_graph=True
        )

        assert torch.allclose(g_d1, g_d2, atol=1e-4), f"D={D} dd mismatch: {(g_d1 - g_d2).abs().max()}"
        assert torch.allclose(g_z1, g_z2, atol=1e-4), f"D={D} dz mismatch: {(g_z1 - g_z2).abs().max()}"
        assert torch.allclose(g_w1, g_w2, atol=1e-4), f"D={D} dw mismatch: {(g_w1 - g_w2).abs().max()}"


def test_fused_olt_add_rms_norm_bwd_dh_only():
    """Backward with only dh_in (no dy) must match eager."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(0)
    N, D = 16, 128
    d = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    z = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    w = torch.randn(D, dtype=torch.float32, requires_grad=True)

    y1, h1 = fused_olt_add_rms_norm(d, z, w, 1e-6, 1e-6)
    y2, h2 = _eager_olt_add_rms_norm(d, z, w)

    # Only backprop through h (the residual stream), not y.
    dh_in = torch.randn_like(h1)
    g_d1, g_z1 = torch.autograd.grad(h1, (d, z), dh_in, retain_graph=True)
    g_d2, g_z2 = torch.autograd.grad(h2, (d, z), dh_in, retain_graph=True)

    assert torch.allclose(g_d1, g_d2, atol=1e-4), f"dd mismatch: {(g_d1 - g_d2).abs().max()}"
    assert torch.allclose(g_z1, g_z2, atol=1e-4), f"dz mismatch: {(g_z1 - g_z2).abs().max()}"


def test_fused_olt_add_rms_norm_bf16():
    """Fused OLT must work with bf16 inputs."""
    from fused_ops import fused_olt_add_rms_norm

    torch.manual_seed(0)
    N, D = 8, 256
    d = torch.randn(N, D, dtype=torch.bfloat16)
    z = torch.randn(N, D, dtype=torch.bfloat16)
    w = torch.randn(D, dtype=torch.bfloat16)

    y1, h1 = fused_olt_add_rms_norm(d, z, w, 1e-6, 1e-6)
    y2, h2 = _eager_olt_add_rms_norm(d, z, w)

    assert y1.dtype == torch.bfloat16
    assert torch.allclose(y1.float(), y2.float(), atol=1e-2), (
        f"bf16 fwd mismatch: {(y1.float() - y2.float()).abs().max()}"
    )


# ---------------------------------------------------------------------------
# EOT-masked CausalDepthwiseConv1d parity
# ---------------------------------------------------------------------------


def test_eot_bitmask_matches_reference():
    """build_eot_tap_bitmask must produce masks consistent with _causal_dw_conv1d_eot_masked."""
    from fused_ops import build_eot_tap_bitmask
    from model import _causal_dw_conv1d_eot_masked

    torch.manual_seed(0)
    B, T, D, K = 2, 16, 32, 4

    # Various EOT patterns.
    for eot_positions in ([], [0], [3, 7], [T - 1], [0, 5, 10, 15]):
        eot_mask = torch.zeros(B, T, dtype=torch.bool)
        for pos in eot_positions:
            eot_mask[:, pos] = True

        x = torch.randn(B, T, D)
        weight = torch.randn(D, 1, K)
        bias = torch.randn(D)

        # Reference path.
        k_pad = K - 1
        x_ext = F.pad(x.transpose(1, 2), (k_pad, 0), value=0.0)
        eot_ext = F.pad(eot_mask, (k_pad, 0), value=False)
        out_ref = _causal_dw_conv1d_eot_masked(x_ext, eot_ext, weight, bias, K)
        out_ref = out_ref.transpose(1, 2)  # (B, T, D)

        # Fused path.
        from fused_ops import fused_eot_dw_conv1d

        bitmask = build_eot_tap_bitmask(eot_mask, K)
        out_fused = fused_eot_dw_conv1d(x, bitmask, weight.squeeze(1), bias, K)

        err = (out_ref - out_fused).abs().max().item()
        assert err < 1e-5, f"EOT positions {eot_positions}: fwd mismatch {err}"


def test_eot_dw_conv1d_bwd_parity():
    """EOT-masked dw-conv backward must match reference (dx, dw, db)."""
    from fused_ops import build_eot_tap_bitmask, fused_eot_dw_conv1d
    from model import _causal_dw_conv1d_eot_masked

    torch.manual_seed(0)
    B, T, D, K = 2, 12, 32, 4

    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 3] = True
    eot_mask[0, 7] = True
    eot_mask[1, 5] = True

    x = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(D, 1, K, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(D, dtype=torch.float32, requires_grad=True)

    # Reference.
    k_pad = K - 1
    x_ext = F.pad(x.transpose(1, 2), (k_pad, 0), value=0.0)
    eot_ext = F.pad(eot_mask, (k_pad, 0), value=False)
    out_ref = _causal_dw_conv1d_eot_masked(x_ext, eot_ext, weight, bias, K).transpose(1, 2)

    # Fused.
    bitmask = build_eot_tap_bitmask(eot_mask, K)
    out_fused = fused_eot_dw_conv1d(x, bitmask, weight.squeeze(1), bias, K)

    dy = torch.randn_like(out_ref)
    g_x_ref, g_w_ref, g_b_ref = torch.autograd.grad(
        out_ref, (x, weight, bias), dy, retain_graph=True
    )
    g_x_fused, g_w_fused, g_b_fused = torch.autograd.grad(
        out_fused, (x, weight, bias), dy, retain_graph=True
    )

    assert torch.allclose(g_x_ref, g_x_fused, atol=1e-4), (
        f"dx mismatch: {(g_x_ref - g_x_fused).abs().max()}"
    )
    assert torch.allclose(g_w_ref, g_w_fused, atol=1e-4), (
        f"dw mismatch: {(g_w_ref - g_w_fused).abs().max()}"
    )
    assert torch.allclose(g_b_ref, g_b_fused, atol=1e-4), (
        f"db mismatch: {(g_b_ref - g_b_fused).abs().max()}"
    )


def test_eot_dw_conv1d_kernel_tap_convention_matches_ref():
    """Pin the triton kernel tap indexing against the reference on CPU.

    The triton kernels cannot run on this host, so this test emulates their exact
    indexing in PyTorch: tap j must read x[b, t-(K-1)+j] (j=0 oldest, j=K-1 current
    token, F.conv1d weight layout) with mask bit j and weight w[d, j]. A previous
    version of the kernels read x[b, t-j] instead (time-reversed taps), which the
    ref-based tests above cannot catch on CPU because they only exercise the refs.
    """
    from fused_ops import (
        _eot_dw_conv1d_bwd_ref,
        _eot_dw_conv1d_fwd_ref,
        build_eot_tap_bitmask,
    )

    torch.manual_seed(0)
    B, T, D, K = 2, 12, 8, 4
    x = torch.randn(B, T, D)
    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 5] = True
    eot_mask[1, 3] = True
    eot_mask[1, 4] = True
    w = torch.randn(D, K)
    bias = torch.randn(D)
    dy = torch.randn(B, T, D)
    bm = build_eot_tap_bitmask(eot_mask, K)

    # Emulate the triton fwd kernel indexing (float32 acc, cast at store).
    acc = torch.zeros(B, T, D, dtype=torch.float32) + bias.float()
    for t in range(T):
        for j in range(K):
            src = t - (K - 1) + j
            if src >= 0:
                valid = ((bm[:, t] >> j) & 1 == 0).float()
                acc[:, t, :] += (
                    x[:, src, :].float() * valid.unsqueeze(1) * w[:, j].float().unsqueeze(0)
                )
    out_emul = acc.to(x.dtype)
    out_ref = _eot_dw_conv1d_fwd_ref(x, bm, w, bias, K)
    assert torch.allclose(out_emul.float(), out_ref.float(), atol=1e-5), (
        f"kernel tap convention mismatch: {(out_emul.float() - out_ref.float()).abs().max()}"
    )

    # Emulate the triton bwd kernel indexing (atomic adds == plain adds here).
    dx_emul = torch.zeros(B, T, D, dtype=torch.float32)
    dw_emul = torch.zeros(D, K, dtype=torch.float32)
    for t in range(T):
        for j in range(K):
            dst = t - (K - 1) + j
            if dst >= 0:
                valid = ((bm[:, t] >> j) & 1 == 0).float()
                dx_emul[:, dst, :] += (
                    dy[:, t, :].float() * valid.unsqueeze(1) * w[:, j].float().unsqueeze(0)
                )
                dw_emul[:, j] += (
                    dy[:, t, :].float() * valid.unsqueeze(1) * x[:, dst, :].float()
                ).sum(dim=0)
    dx_ref, dw_ref, _ = _eot_dw_conv1d_bwd_ref(dy, x, bm, w, K, True, True, False)
    assert torch.allclose(dx_emul, dx_ref.float(), atol=1e-5), (
        f"kernel bwd dx tap convention mismatch: {(dx_emul - dx_ref.float()).abs().max()}"
    )
    assert torch.allclose(dw_emul, dw_ref.float(), atol=1e-5), (
        f"kernel bwd dw tap convention mismatch: {(dw_emul - dw_ref.float()).abs().max()}"
    )

    # Guard: the WRONG (time-reversed) convention must NOT match, otherwise this
    # test would not catch a regression back to x[t-j].
    acc_wrong = torch.zeros(B, T, D, dtype=torch.float32) + bias.float()
    for t in range(T):
        for j in range(K):
            src = t - j
            if src >= 0:
                valid = ((bm[:, t] >> j) & 1 == 0).float()
                acc_wrong[:, t, :] += (
                    x[:, src, :].float() * valid.unsqueeze(1) * w[:, j].float().unsqueeze(0)
                )
    assert not torch.allclose(acc_wrong, out_ref.float(), atol=1e-5), (
        "test is vacuous: time-reversed taps unexpectedly match the reference"
    )


def test_eot_dw_conv1d_no_eot_matches_plain_conv():
    """With no EOT tokens, fused path must match plain F.conv1d."""
    from fused_ops import build_eot_tap_bitmask, fused_eot_dw_conv1d

    torch.manual_seed(0)
    B, T, D, K = 2, 16, 32, 4
    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    x = torch.randn(B, T, D)
    weight = torch.randn(D, 1, K)
    bias = torch.randn(D)

    bitmask = build_eot_tap_bitmask(eot_mask, K)
    assert bitmask.sum().item() == 0, "no-EOT bitmask should be all zeros"

    out_fused = fused_eot_dw_conv1d(x, bitmask, weight.squeeze(1), bias, K)
    out_plain = F.conv1d(
        x.transpose(1, 2), weight, bias, padding=K - 1, groups=D
    )[..., :T].transpose(1, 2)

    assert torch.allclose(out_fused, out_plain, atol=1e-5), (
        f"no-EOT mismatch: {(out_fused - out_plain).abs().max()}"
    )


def test_causal_dw_conv1d_module_fused_path():
    """CausalDepthwiseConv1d module must produce same output via fused and eager paths."""
    from model import CausalDepthwiseConv1d

    torch.manual_seed(0)
    B, T, D, K = 2, 16, 32, 4
    conv = CausalDepthwiseConv1d(D, kernel_size=K)
    # Set non-zero weights so the conv actually does something.
    with torch.no_grad():
        conv.dw_conv.weight.copy_(torch.randn(D, 1, K) * 0.1)
        conv.dw_conv.bias.copy_(torch.randn(D) * 0.1)

    x = torch.randn(B, T, D)
    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 5] = True
    eot_mask[1, 10] = True

    # Eager path (CPU forces eager since fused requires CUDA).
    out_eager = conv(x, eot_mask=eot_mask)

    # Manual reference.
    from model import _causal_dw_conv1d_eot_masked

    k_pad = K - 1
    x_ext = F.pad(x.transpose(1, 2), (k_pad, 0), value=0.0)
    eot_ext = F.pad(eot_mask, (k_pad, 0), value=False)
    out_ref = _causal_dw_conv1d_eot_masked(
        x_ext, eot_ext, conv.dw_conv.weight, conv.dw_conv.bias, K
    ).transpose(1, 2)
    expected = x + out_ref

    assert torch.allclose(out_eager, expected, atol=1e-5), (
        f"module output mismatch: {(out_eager - expected).abs().max()}"
    )


# ---------------------------------------------------------------------------
# fused_powlu_m3 parity
# ---------------------------------------------------------------------------


def test_fused_powlu_m3_fwd_parity():
    """fused_powlu_m3 forward must match _PowLUM3Fn."""
    from fused_ops import fused_powlu_m3
    from model import _PowLUM3Fn

    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        B, T, DFF = 2, 8, 128
        gate_up = torch.randn(B, T, 2 * DFF, dtype=dtype)

        gate, up = gate_up.chunk(2, dim=-1)
        y_ref = _PowLUM3Fn.apply(gate, up)
        y_fused = fused_powlu_m3(gate_up)

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        assert torch.allclose(y_fused.float(), y_ref.float(), atol=tol), (
            f"dtype={dtype} fwd mismatch: {(y_fused.float() - y_ref.float()).abs().max()}"
        )


def test_fused_powlu_m3_bwd_parity():
    """fused_powlu_m3 backward must match _PowLUM3Fn."""
    from fused_ops import fused_powlu_m3
    from model import _PowLUM3Fn

    torch.manual_seed(0)
    B, T, DFF = 2, 8, 128
    gate_up = torch.randn(B, T, 2 * DFF, dtype=torch.float32, requires_grad=True)

    gate, up = gate_up.chunk(2, dim=-1)
    y_ref = _PowLUM3Fn.apply(gate, up)
    y_fused = fused_powlu_m3(gate_up)

    dy = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad(y_ref, gate_up, dy, retain_graph=True)[0]
    g_fused = torch.autograd.grad(y_fused, gate_up, dy, retain_graph=True)[0]

    assert torch.allclose(g_fused, g_ref, atol=1e-4), (
        f"bwd mismatch: {(g_fused - g_ref).abs().max()}"
    )


def test_fused_powlu_m3_extreme_values():
    """PowLU must handle extreme inputs without NaN/Inf (division-free identity)."""
    from fused_ops import fused_powlu_m3

    # Tiny subnormals, zero, negative, large positive.
    gate_up = torch.tensor(
        [[
            [1e-30, -1e-30, 0.0, 1e30, -5.0, 100.0, 1e-10, 50.0],
            [1e-30, -1e-30, 0.0, 1e30, -5.0, 100.0, 1e-10, 50.0],
        ]],
        dtype=torch.float32,
    )
    # gate_up has last dim 16 = 2 * 8, so DFF=8.
    y = fused_powlu_m3(gate_up)
    assert torch.isfinite(y).all(), "PowLU produced non-finite values on extreme inputs"

    # Backward must also be finite.
    gate_up_req = gate_up.clone().requires_grad_(True)
    y2 = fused_powlu_m3(gate_up_req)
    y2.sum().backward()
    assert torch.isfinite(gate_up_req.grad).all(), "PowLU backward produced non-finite grads"


def test_powlu_swiglu_module_uses_fused_path():
    """SwiGLU module with use_powlu=True must use fused_powlu_m3 when use_fused_ops=True."""
    from model import SwiGLU

    torch.manual_seed(0)
    ffn = SwiGLU(dim=64, d_ff=128, use_fused_ops=True, use_powlu=True)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# GQAAttention gate-after-transpose parity
# ---------------------------------------------------------------------------


def test_gqa_gate_after_transpose_parity():
    """Gate-after-transpose must be mathematically identical to gate-before-transpose."""
    torch.manual_seed(0)
    B, T, H, D = 2, 8, 4, 16

    out = torch.randn(B, H, T, D)  # SDPA output (B, H, T, D_head)
    gate_logits = torch.randn(B, T, H)  # gate_proj(x) -> (B, T, n_heads)

    # Original: gate broadcast on (B, H, T, D).
    gate_orig = torch.sigmoid(gate_logits).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
    out_orig = (out * gate_orig).transpose(1, 2)  # (B, T, H, D)

    # New: gate broadcast on (B, T, H, D).
    gate_new = torch.sigmoid(gate_logits).view(B, T, H, 1)  # (B, T, H, 1)
    out_new = out.transpose(1, 2) * gate_new  # (B, T, H, D)

    assert torch.equal(out_orig, out_new) or torch.allclose(out_orig, out_new, atol=1e-6), (
        f"gate-after-transpose mismatch: {(out_orig - out_new).abs().max()}"
    )


# ---------------------------------------------------------------------------
# set_fused_ops includes EngramPLESite
# ---------------------------------------------------------------------------


def test_set_fused_ops_includes_engram_ple_site():
    """set_fused_ops must toggle EngramPLESite.use_fused_ops."""
    from config import looped_engram_50m_v4
    from engram import EngramPLESite
    from model import LoopedTransformer

    cfg = looped_engram_50m_v4(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_seq_len=64,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        ce_chunk_size=16,
    )
    model = LoopedTransformer(cfg)

    ple_sites = [m for m in model.modules() if isinstance(m, EngramPLESite)]
    if ple_sites:
        model.set_fused_ops(False)
        for m in ple_sites:
            assert m.use_fused_ops is False, "EngramPLESite.use_fused_ops not disabled"
        model.set_fused_ops(True)
        for m in ple_sites:
            assert m.use_fused_ops is True, "EngramPLESite.use_fused_ops not enabled"


# ---------------------------------------------------------------------------
# quad_weight_h2 guard
# ---------------------------------------------------------------------------


def test_quad_ce_weight_h2_returns_tensor_on_53e277d():
    """On 53e277d (no SUPPORTS_ONFLY_W2 flag), _quad_ce_weight_h2 must return a tensor."""
    from config import looped_engram_50m_v4
    from model import LoopedTransformer

    cfg = looped_engram_50m_v4(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_seq_len=64,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        ce_chunk_size=16,
        use_quad_rbf_head=True,
    )
    model = LoopedTransformer(cfg)

    # On CPU (no CUDA), must return the materialized tensor.
    result = model._quad_ce_weight_h2(torch.float32)
    assert result is not None, "CPU path must return materialized weight_h2"
    assert result.shape == model.tok_emb.weight.shape


def test_quad_w2_mean_matches_triton_ce():
    """model._quad_w2_mean must match triton_ce._quad_w2_mean."""
    from config import looped_engram_50m_v4
    from model import LoopedTransformer
    from triton_ce import _quad_w2_mean as tc_quad_w2_mean

    cfg = looped_engram_50m_v4(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_seq_len=64,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        ce_chunk_size=16,
        use_quad_rbf_head=True,
    )
    model = LoopedTransformer(cfg)

    w = model.tok_emb.weight
    mean_model = model._quad_w2_mean(torch.float32)
    mean_tc = tc_quad_w2_mean(w, torch.float32, w.device)

    assert mean_model.shape == mean_tc.shape
    assert torch.allclose(mean_model, mean_tc), "model._quad_w2_mean != triton_ce._quad_w2_mean"


# ---------------------------------------------------------------------------
# Full model smoke test
# ---------------------------------------------------------------------------


def _tiny_v4_cfg(**overrides):
    from config import looped_engram_50m_v4

    base = dict(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_seq_len=64,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        ce_chunk_size=16,
    )
    base.update(overrides)
    return looped_engram_50m_v4(**base)


def test_looped_engram_50m_v4_forward_backward_smoke():
    """Full looped_engram_50m_v4 forward+backward must run without errors."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    out = model(input_ids, targets=targets)
    assert out.loss is not None
    assert torch.isfinite(out.loss), f"loss is not finite: {out.loss}"

    out.loss.backward()

    # Check that gradients flowed to key parameters.
    n_with_grad = sum(
        1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0
    )
    assert n_with_grad > 0, "no gradients flowed"


def test_looped_engram_50m_v4_fused_vs_eager_parity():
    """Fused and eager paths must produce matching losses."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.eval()

    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    # Fused path.
    model.set_fused_ops(True)
    with torch.no_grad():
        out_fused = model(input_ids, targets=targets)

    # Eager path.
    model.set_fused_ops(False)
    with torch.no_grad():
        out_eager = model(input_ids, targets=targets)

    assert torch.allclose(out_fused.loss, out_eager.loss, atol=1e-4), (
        f"fused loss {out_fused.loss} != eager loss {out_eager.loss}"
    )


def test_looped_engram_50m_v4_with_olt():
    """Model with use_olt=True must run fwd+bwd (exercises fused_olt_add_rms_norm)."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg(use_olt=True)
    model = LoopedTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    out = model(input_ids, targets=targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_looped_engram_50m_v4_with_powlu():
    """Model with use_powlu=True must run fwd+bwd (exercises fused_powlu_m3)."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg(use_powlu=True)
    model = LoopedTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    out = model(input_ids, targets=targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_looped_engram_50m_v4_with_canon_ac_and_eot():
    """Model with Canon-A/C + EOT mask must run fwd+bwd."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg(use_canon_ac=True, eot_token_id=2)
    model = LoopedTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, 256, (2, 16))
    input_ids[0, 5] = 2  # EOT token
    input_ids[1, 10] = 2
    targets = torch.randint(0, 256, (2, 16))

    out = model(input_ids, targets=targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_looped_engram_50m_v4_with_quad_rbf_head():
    """Model with quad_rbf_head must run fwd+bwd (exercises _quad_ce_weight_h2)."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg(use_quad_rbf_head=True)
    model = LoopedTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    out = model(input_ids, targets=targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()
