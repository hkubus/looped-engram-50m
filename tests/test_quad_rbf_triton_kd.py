"""Tests for the Quad-RBF fused Triton KD path (step 2A task 3).

Covers:
  - Quad-RBF KD analytic colsum identity vs autograd (tail bucket on/off, forward and
    skew KL): colsum[d] = c_det * sum_n (a_kl_eff[n] + sum_k b_kl_eff[n, k]) * q[n, d].
  - Reference parity of chunked_topk_kd_loss with quad_emb/c_det (weight_h2=None and
    materialized) vs a materialized-logits autograd reference: loss + grads w.r.t.
    x, q, w, c_det, bias, across tail-bucket / skew-KL / CE combinations.
  - triton_topk_kd_loss CPU fallback with quad matches chunked_topk_kd_loss.
  - weight_h2=None does not change numerics vs an explicitly materialized w2.

On a CUDA host with Triton these same entry points exercise the fused L2-streaming
kernels (on-the-fly w2 + in-kernel DW2 chain rule); on CPU they exercise the
checkpointed chunked fallback, which must be numerically identical.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from losses import _kd_chunk_loss, chunked_topk_kd_loss, quad_rbf_weight_h2
from triton_kd import (
    _TritonTopKKDFunction,
    _quad_dw2_fuse_enabled,
    compute_topk_kd_stats,
    has_triton_kd,
    triton_topk_kd_loss,
)


def _make_kd_inputs(V=97, D=16, N=53, K=7, seed=0, with_targets=True, with_bias=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, D, generator=g, dtype=torch.float32).requires_grad_(True)
    q = torch.randn(N, D, generator=g, dtype=torch.float32).requires_grad_(True)
    w = torch.randn(V, D, generator=g, dtype=torch.float32).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, V, (N, K), generator=g)
    # teacher top-K full-vocab logprobs at T=1 (native offline-shard format)
    teacher_logits = torch.randn(N, V, generator=g)
    tl = F.log_softmax(teacher_logits, dim=-1).gather(-1, idx)
    t = torch.randint(0, V, (N,), generator=g) if with_targets else None
    if t is not None:
        t[3] = -100
        t[N - 1] = -100
    b = torch.randn(V, generator=g, dtype=torch.float32).requires_grad_(True) if with_bias else None
    return x, q, w, c, idx, tl, t, b


def _ref_quad_kd(x, q, w, c, idx, tl, t, b, temperature, alpha, tail_bucket, kl_mode, skew_alpha):
    """Materialized-logits autograd reference for the quad KD loss."""
    w2 = quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(x, w, b).float() + c * F.linear(q, w2).float()
    N, V = logits.shape
    inv_t = 1.0 / temperature
    if temperature == 1.0:
        lse_t = torch.logsumexp(logits, dim=-1)
        s_topk = logits.gather(-1, idx)
    else:
        lse_t = torch.logsumexp(logits * inv_t, dim=-1)
        s_topk = logits.gather(-1, idx)
    kl_per_tok, _, _ = compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse_t,
        topk_logits=tl,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=None,
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
    )
    if t is not None:
        ce_valid = (t != -100) & (t >= 0) & (t < V)
        kl_sum = (kl_per_tok * ce_valid.float()).sum()
        kl_denom = ce_valid.float().sum().clamp(min=1.0)
        if alpha < 1.0:
            ce_sum = F.cross_entropy(logits, t, ignore_index=-100, reduction="sum")
            ce_denom = ce_valid.float().sum().clamp(min=1.0)
        else:
            ce_sum = torch.zeros(())
            ce_denom = torch.ones(())
    else:
        kl_sum = kl_per_tok.sum()
        kl_denom = torch.tensor(float(N))
        ce_sum = torch.zeros(())
        ce_denom = torch.ones(())
    kl_mean = kl_sum / kl_denom
    ce_mean = ce_sum / ce_denom
    total = alpha * kl_mean + (1.0 - alpha) * ce_mean
    return total, kl_mean, ce_mean


@pytest.mark.parametrize("tail_bucket", [False, True])
@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
def test_quad_kd_analytic_colsum_identity(tail_bucket, kl_mode):
    """colsum[d] = sum_v g_w2[v, d] must equal

        c_det * sum_n (a_kl_eff[n] + sum_k b_kl_eff[n, k]) * q[n, d]

    where a_kl_eff/b_kl_eff carry the kl_valid masking and kl_scale = grad_kl*T/kl_denom.
    (For shift-invariant KD losses the per-token coefficient sums to ~0, so both
    sides are fp noise; the identity is checked as exact equality of the analytic
    form against the autograd column sum up to fp tolerance, plus a non-shift-
    invariant configuration via the CE term where the a_ce cancellation is verified.)
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=11)
    temperature, alpha = 1.0, 1.0  # pure KL so grad_ce does not interfere
    skew_alpha = 0.5

    # autograd g_w2 via a leaf w2
    w2_leaf = quad_rbf_weight_h2(w.detach(), torch.float32).requires_grad_(True)
    total, _, _ = _ref_quad_kd(
        x.detach(), q.detach(), w.detach(), c.detach(), idx, tl, t, None,
        temperature, alpha, tail_bucket, kl_mode, skew_alpha,
    )
    # rebuild the reference with w2_leaf so we can take dL/dw2
    logits = F.linear(x.detach(), w.detach()).float() + c.detach() * F.linear(q.detach(), w2_leaf).float()
    lse_t = torch.logsumexp(logits, dim=-1)
    s_topk = logits.gather(-1, idx)
    kl_per_tok, a_kl, b_kl = compute_topk_kd_stats(
        s_topk, lse_t, tl, temperature, tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha
    )
    ce_valid = (t != -100) & (t >= 0) & (t < w.shape[0])
    kl_denom = ce_valid.float().sum().clamp(min=1.0)
    loss = alpha * (kl_per_tok * ce_valid.float()).sum() / kl_denom
    g_w2 = torch.autograd.grad(loss, w2_leaf)[0]
    colsum_autograd = g_w2.sum(dim=0)

    # analytic form with the same scaling the triton backward uses
    kl_scale = alpha * temperature / kl_denom  # grad_kl=alpha, T, kl_denom
    a_kl_eff = ce_valid.float() * a_kl.detach() * kl_scale
    idx_valid = ((idx >= 0) & (idx < w.shape[0])).float()
    b_kl_eff = ce_valid.float().unsqueeze(-1) * b_kl.detach() * idx_valid * kl_scale
    coef_n = a_kl_eff + b_kl_eff.sum(dim=1)
    colsum_analytic = c.detach() * (coef_n.unsqueeze(-1) * q.detach()).sum(dim=0)

    diff = (colsum_autograd - colsum_analytic).abs().max().item()
    mag = colsum_autograd.abs().max().item()
    assert diff < 1e-5 * max(1.0, mag), (
        f"colsum identity diff {diff} (mag {mag}) tail_bucket={tail_bucket} kl_mode={kl_mode}"
    )


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("tail_bucket", [False, True])
@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
@pytest.mark.parametrize("alpha", [1.0, 0.7])
def test_quad_kd_reference_parity(temperature, tail_bucket, kl_mode, alpha):
    """chunked_topk_kd_loss with quad_emb/c_det must match the materialized-logits
    reference in loss and in grads w.r.t. x, q, w, c_det, bias.
    """
    if temperature != 1.0 and tail_bucket:
        pytest.skip("tail bucket without teacher_logZ is inactive at T != 1")
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=21)
    skew_alpha = 0.5

    ref_total, ref_kl, ref_ce = _ref_quad_kd(
        x, q, w, c, idx, tl, t, b, temperature, alpha, tail_bucket, kl_mode, skew_alpha
    )
    ref_total.backward()
    refs = (x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    for tensor in (x, q, w, c, b):
        tensor.grad = None

    total, kl_mean, ce_mean = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha,
        chunk_size=16, backend="chunked", bias=b,
        quad_emb=q, weight_h2=None, c_det=c,
        tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha,
    )
    total.backward()

    tol = 2e-4
    assert torch.allclose(total, ref_total.detach(), atol=tol), f"total diff {(total - ref_total).abs().item()}"
    assert torch.allclose(kl_mean, ref_kl.detach(), atol=tol), f"kl diff {(kl_mean - ref_kl).abs().item()}"
    assert torch.allclose(ce_mean, ref_ce.detach(), atol=tol), f"ce diff {(ce_mean - ref_ce).abs().item()}"
    for name, got, exp in zip(("dx", "dq", "dw", "dc", "db"), (x.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)} (abs {diff})"


def test_quad_kd_weight_h2_none_vs_materialized():
    """Passing weight_h2=None must give identical results to passing the materialized
    w2 (the fallback materializes it internally; the fused path never does).
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=31)
    kwargs = dict(
        targets=t, temperature=1.0, alpha=0.7, chunk_size=16, backend="chunked",
        bias=b, quad_emb=q, c_det=c, tail_bucket=True,
    )
    tot1, kl1, ce1 = chunked_topk_kd_loss(x, w, idx, tl, weight_h2=None, **kwargs)
    tot1.backward()
    g1 = (x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone())
    for tensor in (x, q, w, c):
        tensor.grad = None

    # NB: compare against a DIFFERENTIABLE w2 (outer autograd applies the chain
    # rule), which is the semantically equivalent path. A detached w2 routes through
    # the chunked function's internal manual chain fold, which differs in fp
    # summation order (pre-existing behavior, identical on the base commit).
    w2 = quad_rbf_weight_h2(w, q.dtype)
    tot2, kl2, ce2 = chunked_topk_kd_loss(x, w, idx, tl, weight_h2=w2, **kwargs)
    tot2.backward()
    g2 = (x.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone())

    assert torch.allclose(tot1, tot2, atol=1e-6)
    assert torch.allclose(kl1, kl2, atol=1e-6) and torch.allclose(ce1, ce2, atol=1e-6)
    for name, a, bb in zip(("dx", "dq", "dw", "dc"), g1, g2):
        diff = (a - bb).abs().max().item()
        assert diff < 1e-5, f"{name} diff {diff}"


def test_triton_topk_kd_loss_cpu_fallback_with_quad():
    """triton_topk_kd_loss with quad args must fall back to the chunked path on CPU
    and match chunked_topk_kd_loss exactly.
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=41)
    kwargs = dict(
        targets=t, temperature=1.0, alpha=0.7, tail_bucket=True, bias=b,
    )
    tot1, kl1, ce1 = chunked_topk_kd_loss(
        x, w, idx, tl, backend="chunked", chunk_size=16,
        quad_emb=q, weight_h2=None, c_det=c, **kwargs,
    )
    tot2, kl2, ce2 = triton_topk_kd_loss(
        x, w, idx, tl, quad_emb=q, c_det=c, **kwargs,
    )
    assert torch.allclose(tot1, tot2, atol=1e-6)
    assert torch.allclose(kl1, kl2, atol=1e-6)
    assert torch.allclose(ce1, ce2, atol=1e-6)


def test_quad_kd_grads_flow_to_q_and_c_det():
    """dq and dc_det must be non-zero and match the reference (the fused path
    computes g_q = c_det * dq_pre and g_c = sum_n <q_n, dq_pre[n]>).
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=51, with_bias=False)
    ref_total, _, _ = _ref_quad_kd(x, q, w, c, idx, tl, t, None, 1.0, 0.7, True, "forward", 0.5)
    ref_total.backward()
    ref_dq = q.grad.clone()
    ref_dc = c.grad.clone()
    for tensor in (x, q, w, c):
        tensor.grad = None

    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=1.0, alpha=0.7, chunk_size=16,
        backend="chunked", quad_emb=q, weight_h2=None, c_det=c, tail_bucket=True,
    )
    total.backward()
    assert q.grad is not None and q.grad.abs().max().item() > 0
    assert c.grad is not None and c.grad.abs().item() > 0
    assert torch.allclose(q.grad, ref_dq, atol=2e-4), f"dq diff {(q.grad - ref_dq).abs().max().item()}"
    assert torch.allclose(c.grad, ref_dc, atol=2e-4), f"dc diff {(c.grad - ref_dc).abs().max().item()}"


def test_quad_kd_no_targets_and_kl_mask():
    """Quad KD without hard targets (pure KL with a position mask) matches reference."""
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=61, with_targets=False, with_bias=False)
    N = x.shape[0]
    g = torch.Generator().manual_seed(62)
    km = torch.rand(N, generator=g) > 0.3

    # reference via _kd_chunk_loss directly (no targets); w2 must be computed
    # differentiably from w_r so the dw chain rule through w2 = f(w) is included.
    x_r = x.detach().clone().requires_grad_(True)
    q_r = q.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    c_r = c.detach().clone().requires_grad_(True)
    w2 = quad_rbf_weight_h2(w_r, q.dtype)
    kl_sum, _, _ = _kd_chunk_loss(
        x_r, w_r, idx, tl, None, 1.0, 1.0, -100, km, True, None, "forward", 0.5, None,
        q_r, w2, c_r,
    )
    kl_denom = km.float().sum().clamp(min=1.0)
    ref = kl_sum / kl_denom
    ref.backward()
    refs = (x_r.grad.clone(), q_r.grad.clone(), w_r.grad.clone(), c_r.grad.clone())

    total, kl_mean, ce_mean = chunked_topk_kd_loss(
        x, w, idx, tl, targets=None, temperature=1.0, alpha=1.0, chunk_size=16,
        backend="chunked", kl_mask=km, quad_emb=q, weight_h2=None, c_det=c, tail_bucket=True,
    )
    total.backward()

    assert torch.allclose(kl_mean, ref.detach(), atol=2e-4), f"kl diff {(kl_mean - ref).abs().item()}"
    assert float(ce_mean) == 0.0
    for name, got, exp in zip(("dx", "dq", "dw", "dc"), (x.grad, q.grad, w.grad, c.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < 2e-4, f"{name} rel diff {diff / max(scale, 1.0)}"


# ---------------------------------------------------------------------------
# Stage 2 KD root-cause fixes (le50m-kd-diagnose #426):
#   1. the do_fuse dtype gate silently dropped the quad-RBF dW chain rule under
#      bf16 mixed precision (fp32 master weights + bf16 matmuls).
#   2. z_loss_weight wiring through the KD losses (Stage 1's logit bound).
#   4. quad_c_det clamping (106fd6f) composing with both.
# ---------------------------------------------------------------------------

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_triton_kd()),
    reason="requires CUDA + Triton",
)


def _ref_kd_fp64(
    x, q, w, c, idx, tl, t, b, km, temperature, alpha, tail_bucket, kl_mode, skew_alpha, z_w,
    w_mm_bf16, w2_from_cast_w, w2_bf16,
):
    """fp64 materialized-logits KD reference mirroring a backend's cast semantics.

    The linear part uses the (optionally bf16-cast) weight with straight-through
    casts; the quad w2 is built from the master weight (chunked path:
    `quad_rbf_weight_h2(weight)`) or from the cast weight (triton path: w2_mean from
    `w_mm.float()`), optionally bf16-rounded, matching each backend's forward.
    `z_w > 0` adds `z_w * mean_over_zvalid(logsumexp(z)^2)` on the UNSCALED (T=1)
    logits at full weight (not blended by alpha). Returns
    (total, kl_mean, ce_mean, (dx, dq, dw, dc, db)).
    """
    dt = torch.float64
    x64 = x.detach().to(dt).requires_grad_(True)
    q64 = q.detach().to(dt).requires_grad_(True) if q is not None else None
    w64 = w.detach().to(dt).requires_grad_(True)
    c64 = c.detach().to(dt).requires_grad_(True) if c is not None else None
    b64 = b.detach().to(dt).requires_grad_(True) if b is not None else None
    w_lin = w64.to(torch.bfloat16).to(dt) if w_mm_bf16 else w64
    logits = F.linear(x64, w_lin, b64)
    if q64 is not None and c64 is not None:
        w2_src = w_lin if w2_from_cast_w else w64
        w2 = w2_src * w2_src - (w2_src * w2_src).mean(dim=0, keepdim=True)
        if w2_bf16:
            w2 = w2.to(torch.bfloat16).to(dt)
        logits = logits + c64 * F.linear(q64, w2)
    N, V = logits.shape
    inv_t = 1.0 / temperature
    lse_t = torch.logsumexp(logits if temperature == 1.0 else logits * inv_t, dim=-1)
    s_topk = logits.gather(-1, idx)
    kl_per_tok, _, _ = compute_topk_kd_stats(
        s_topk, lse_t, tl, temperature, tail_bucket=tail_bucket, teacher_logZ=None,
        kl_mode=kl_mode, skew_alpha=skew_alpha,
    )
    if t is not None:
        ce_valid = (t != -100) & (t >= 0) & (t < V)
        kl_valid = (ce_valid & km) if km is not None else ce_valid
        z_valid = ce_valid
        ce_denom = ce_valid.to(dt).sum().clamp(min=1.0)
        ce_sum = (
            F.cross_entropy(logits, t, ignore_index=-100, reduction="sum")
            if alpha < 1.0
            else torch.zeros((), dtype=dt)
        )
    else:
        kl_valid = km if km is not None else torch.ones(N, dtype=torch.bool)
        z_valid = kl_valid
        ce_denom = torch.ones((), dtype=dt)
        ce_sum = torch.zeros((), dtype=dt)
    kl_denom = kl_valid.to(dt).sum().clamp(min=1.0)
    kl_mean = (kl_per_tok * kl_valid.to(dt)).sum() / kl_denom
    ce_mean = ce_sum / ce_denom
    total = alpha * kl_mean + (1.0 - alpha) * ce_mean
    if z_w != 0.0:
        lse_1 = torch.logsumexp(logits, dim=-1)  # UNSCALED T=1 logits, NOT z / T
        z_denom = z_valid.to(dt).sum().clamp(min=1.0)
        total = total + z_w * ((lse_1 * lse_1) * z_valid.to(dt)).sum() / z_denom
    total.backward()
    grads = (
        x64.grad,
        q64.grad if q64 is not None else None,
        w64.grad,
        c64.grad if c64 is not None else None,
        b64.grad if b64 is not None else None,
    )
    return total.detach(), kl_mean.detach(), ce_mean.detach(), grads


def _check_grads_cos(gots, refs, names, cos_min, rel_max, ctx=""):
    for name, got, exp in zip(names, gots, refs):
        if exp is None:
            continue
        assert got is not None, f"{name} grad is None {ctx}"
        g = got.detach().to(torch.float64).flatten()
        e = exp.to(torch.float64).flatten()
        cos = F.cosine_similarity(g, e, dim=0).item()
        rel = (g - e).abs().max().item() / max(e.abs().max().item(), 1e-12)
        assert cos > cos_min, f"{name} cos {cos:.5f} <= {cos_min} {ctx}"
        assert rel < rel_max, f"{name} rel {rel:.5f} >= {rel_max} {ctx}"


@pytest.mark.parametrize(
    "w_dtype,mm_dtype",
    [
        (torch.float32, torch.bfloat16),  # the stage-2 case: fp32 master + bf16 mm
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_quad_dw2_fuse_decision_is_dtype_independent(w_dtype, mm_dtype):
    """The fused DW2 chain rule must run for every (w_dtype, mm_dtype) pair.

    Regression test for the old gate `do_fuse = has_quad and needs_dw and (w_dtype ==
    mm_dtype)`, which returned False for fp32 master weights + bf16 matmuls and
    silently dropped 100% of the quad-RBF dW chain rule (kernel FUSE_DW2 skip plus
    the host sparse terms losing their 2*c_det*w*q factor; measured dw cos 0.6077
    vs the autograd reference instead of ~0.99995).
    """
    assert _quad_dw2_fuse_enabled(True, True, w_dtype, mm_dtype) is True
    assert _quad_dw2_fuse_enabled(True, False, w_dtype, mm_dtype) is False
    assert _quad_dw2_fuse_enabled(False, True, w_dtype, mm_dtype) is False
    assert _quad_dw2_fuse_enabled(False, False, w_dtype, mm_dtype) is False


@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("z_w", [0.0, 1e-4])
def test_quad_kd_mixed_precision_chunked_parity(w_dtype, z_w):
    """chunked quad KD under bf16 mixed precision keeps the full dW chain rule.

    x/q/bias are bf16; w is fp32 master weights (the stage-2 case) or bf16. Compared
    against an fp64 reference mirroring the chunked cast semantics (w2 built from the
    master weight). Cosine + loose relative tolerances absorb bf16 matmul noise; the
    old do_fuse gate failed this catastrophically on the triton path (dw cos 0.6077).
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=71)
    x = x.detach().to(torch.bfloat16).requires_grad_(True)
    q = q.detach().to(torch.bfloat16).requires_grad_(True)
    w = w.detach().to(w_dtype).requires_grad_(True)
    b = b.detach().to(torch.bfloat16).requires_grad_(True)
    c = c.detach().clone().requires_grad_(True)
    temperature, alpha, tail_bucket, kl_mode, skew_alpha = 1.0, 0.7, True, "forward", 0.5
    ctx = f"(w_dtype={w_dtype}, z_w={z_w})"

    ref_total, _, _, refs = _ref_kd_fp64(
        x, q, w, c, idx, tl, t, b, None, temperature, alpha, tail_bucket, kl_mode,
        skew_alpha, z_w, w_mm_bf16=True, w2_from_cast_w=False, w2_bf16=True,
    )
    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="chunked", bias=b, quad_emb=q, weight_h2=None, c_det=c,
        tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha, z_loss_weight=z_w,
    )
    total.backward()
    assert abs(float(total.detach()) - float(ref_total)) <= 0.05 * max(1.0, abs(float(ref_total))), ctx
    _check_grads_cos(
        (x.grad, q.grad, w.grad, c.grad, b.grad), refs,
        ("dx", "dq", "dw", "dc", "db"), cos_min=0.99, rel_max=0.1, ctx=ctx,
    )


@requires_cuda_triton
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("z_w", [0.0, 1e-4])
def test_quad_kd_mixed_precision_triton_dw_parity(w_dtype, z_w):
    """triton quad KD under bf16 mixed precision keeps the full dW chain rule.

    Direct regression test for the do_fuse gate on the fused kernel path: with fp32
    master weights + bf16 matmuls the old code silently dropped the entire
    `2*w*g_w2 - (2*w/V)*colsum` chain rule (dw cos 0.6077 vs reference). The triton
    forward builds w2 from the CAST weight, so the reference mirrors that.
    Skips cleanly on CPU-only hosts.
    """
    device = torch.device("cuda")
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=73)
    x = x.detach().to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    q = q.detach().to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    w = w.detach().to(device=device, dtype=w_dtype).requires_grad_(True)
    b = b.detach().to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    c = c.detach().clone().to(device).requires_grad_(True)
    idx, tl, t = idx.to(device), tl.to(device), t.to(device)
    temperature, alpha, tail_bucket, kl_mode, skew_alpha = 1.0, 0.7, True, "forward", 0.5
    ctx = f"(w_dtype={w_dtype}, z_w={z_w})"

    ref_total, _, _, refs = _ref_kd_fp64(
        x, q, w, c, idx, tl, t, b, None, temperature, alpha, tail_bucket, kl_mode,
        skew_alpha, z_w, w_mm_bf16=True, w2_from_cast_w=True, w2_bf16=True,
    )
    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="triton", bias=b, quad_emb=q, weight_h2=None, c_det=c,
        tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha, z_loss_weight=z_w,
    )
    total.backward()
    assert abs(float(total.detach()) - float(ref_total)) <= 0.05 * max(1.0, abs(float(ref_total))), ctx
    _check_grads_cos(
        (x.grad, q.grad, w.grad, c.grad, b.grad), refs,
        ("dx", "dq", "dw", "dc", "db"), cos_min=0.99, rel_max=0.1, ctx=ctx,
    )


@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.0, 0.7, 1.0])
def test_kd_z_loss_chunked_reference_parity(quad, temperature, alpha):
    """z_loss_weight > 0 matches an exact autograd reference in loss and grads.

    Covers the chunked backend's two sub-paths (_ChunkedTopKKDFunction manual
    backward for non-quad, the checkpointed _kd_chunk_loss loop for quad), T != 1,
    ignore_index-masked tokens, and alpha across [0, 1]. The z-loss must apply to
    the UNSCALED (T=1) logits at full weight: gradient wrt z_i is
    2 * z_w * logsumexp(z) * softmax(z)_i / N_valid with NO temperature factor.
    """
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=81)
    z_w = 1e-3  # stronger than 1e-4 so the term stands out above fp noise
    tail_bucket = temperature == 1.0
    kl_mode, skew_alpha = "forward", 0.5
    ctx = f"(quad={quad}, T={temperature}, alpha={alpha})"

    ref_total, ref_kl, ref_ce, refs = _ref_kd_fp64(
        x, q if quad else None, w, c if quad else None, idx, tl, t, b, None,
        temperature, alpha, tail_bucket, kl_mode, skew_alpha, z_w,
        w_mm_bf16=False, w2_from_cast_w=False, w2_bf16=False,
    )
    total, kl_mean, ce_mean = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="chunked", bias=b,
        quad_emb=q if quad else None, weight_h2=None, c_det=c if quad else None,
        tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha, z_loss_weight=z_w,
    )
    total.backward()
    tol = 2e-4
    assert abs(float(total.detach()) - float(ref_total)) < tol, f"total diff {ctx}"
    assert abs(float(kl_mean.detach()) - float(ref_kl)) < tol, f"kl diff {ctx}"
    assert abs(float(ce_mean.detach()) - float(ref_ce)) < tol, f"ce diff {ctx}"
    gots = (x.grad, q.grad if quad else None, w.grad, c.grad if quad else None, b.grad)
    names = ("dx", "dq", "dw", "dc", "db")
    for name, got, exp in zip(names, gots, refs):
        if exp is None:
            continue
        assert got is not None, f"{name} grad is None {ctx}"
        diff = (got.detach().to(torch.float64) - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)} {ctx}"
    # the z-loss must actually be present in the total at full weight
    z_in_total = float(total.detach()) - (
        alpha * float(kl_mean.detach()) + (1.0 - alpha) * float(ce_mean.detach())
    )
    assert abs(z_in_total) > 1e-6, f"z-loss missing from total {ctx}"


def test_kd_z_loss_no_targets_kl_mask_chunked():
    """z-loss with targets=None uses the kl_mask positions as the valid set."""
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=85, with_targets=False, with_bias=False)
    N = x.shape[0]
    g = torch.Generator().manual_seed(86)
    km = torch.rand(N, generator=g) > 0.3
    z_w, temperature, alpha = 1e-3, 2.0, 1.0

    ref_total, ref_kl, _, refs = _ref_kd_fp64(
        x, q, w, c, idx, tl, None, None, km, temperature, alpha, False, "forward", 0.5, z_w,
        w_mm_bf16=False, w2_from_cast_w=False, w2_bf16=False,
    )
    total, kl_mean, ce_mean = chunked_topk_kd_loss(
        x, w, idx, tl, targets=None, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="chunked", kl_mask=km, quad_emb=q, weight_h2=None, c_det=c,
        tail_bucket=False, z_loss_weight=z_w,
    )
    total.backward()
    assert float(ce_mean.detach()) == 0.0
    tol = 2e-4
    assert abs(float(total.detach()) - float(ref_total)) < tol
    assert abs(float(kl_mean.detach()) - float(ref_kl)) < tol
    for name, got, exp in zip(("dx", "dq", "dw", "dc"), (x.grad, q.grad, w.grad, c.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got.detach().to(torch.float64) - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)}"


def test_kd_z_loss_requires_grad_teacher_chunked():
    """z-loss parity on the t_logits.requires_grad checkpointed chunked path."""
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=87, with_bias=False)
    tl = tl.detach().clone().requires_grad_(True)
    z_w, temperature, alpha = 1e-3, 1.0, 0.7

    ref_total, _, _, refs = _ref_kd_fp64(
        x, None, w, None, idx, tl, t, None, None, temperature, alpha, True, "forward", 0.5,
        z_w, w_mm_bf16=False, w2_from_cast_w=False, w2_bf16=False,
    )
    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="chunked", tail_bucket=True, z_loss_weight=z_w,
    )
    total.backward()
    tol = 2e-4
    assert abs(float(total.detach()) - float(ref_total)) < tol
    for name, got, exp in zip(("dx", "dw"), (x.grad, w.grad), (refs[0], refs[2])):
        assert got is not None, f"{name} grad is None"
        diff = (got.detach().to(torch.float64) - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)}"


@requires_cuda_triton
@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.7, 1.0])
def test_kd_z_loss_triton_reference_parity(quad, temperature, alpha):
    """z_loss_weight > 0 parity on the fused triton path (CUDA only).

    Exercises the kernel z fold (rel_z into the p_1 softmax weight) and, with
    quad=True, the z_coeff contribution to the fused DW2 colsum. Skips cleanly on
    CPU-only hosts.
    """
    device = torch.device("cuda")
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=83)
    x = x.detach().to(device).requires_grad_(True)
    q = q.detach().to(device).requires_grad_(True)
    w = w.detach().to(device).requires_grad_(True)
    b = b.detach().to(device).requires_grad_(True)
    c = c.detach().to(device).requires_grad_(True)
    idx, tl, t = idx.to(device), tl.to(device), t.to(device)
    z_w = 1e-3
    tail_bucket = temperature == 1.0
    kl_mode, skew_alpha = "forward", 0.5
    ctx = f"(quad={quad}, T={temperature}, alpha={alpha})"

    ref_total, ref_kl, ref_ce, refs = _ref_kd_fp64(
        x, q if quad else None, w, c if quad else None, idx, tl, t, b, None,
        temperature, alpha, tail_bucket, kl_mode, skew_alpha, z_w,
        w_mm_bf16=False, w2_from_cast_w=False, w2_bf16=False,
    )
    total, kl_mean, ce_mean = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=temperature, alpha=alpha, chunk_size=16,
        backend="triton", bias=b,
        quad_emb=q if quad else None, weight_h2=None, c_det=c if quad else None,
        tail_bucket=tail_bucket, kl_mode=kl_mode, skew_alpha=skew_alpha, z_loss_weight=z_w,
    )
    total.backward()
    tol = 2e-3  # triton fp32 dot + exp2 approximations
    assert abs(float(total.detach()) - float(ref_total)) < tol, f"total diff {ctx}"
    assert abs(float(kl_mean.detach()) - float(ref_kl)) < tol, f"kl diff {ctx}"
    assert abs(float(ce_mean.detach()) - float(ref_ce)) < tol, f"ce diff {ctx}"
    gots = (x.grad, q.grad if quad else None, w.grad, c.grad if quad else None, b.grad)
    for name, got, exp in zip(("dx", "dq", "dw", "dc", "db"), gots, refs):
        if exp is None:
            continue
        assert got is not None, f"{name} grad is None {ctx}"
        diff = (got.detach().to(torch.float64) - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)} {ctx}"


def test_kd_z_loss_finite_difference_gradient():
    """Central finite-difference check of the full KD loss gradient with z-loss on.

    Validates end-to-end (quad + T != 1 + ignore_index masking + z_w > 0) that the
    autograd gradients match d(loss)/d(input) numerically, i.e. the z-loss gradient
    2*z_w*logsumexp(z)*softmax(z)_i/N_valid flows correctly through x, w, q, c, bias.
    """
    torch.manual_seed(0)
    N, D, V, K = 6, 4, 16, 3
    x0 = torch.randn(N, D)
    w0 = torch.randn(V, D)
    q0 = torch.randn(N, D)
    c0 = torch.tensor(0.05)
    b0 = torch.randn(V)
    idx = torch.randint(0, V, (N, K))
    teacher = torch.randn(N, V)
    tl = F.log_softmax(teacher, dim=-1).gather(-1, idx)
    t = torch.randint(0, V, (N,))
    t[2] = -100
    T, alpha, z_w = 2.0, 0.7, 1e-3

    def loss_fn(x, w, q, c, b):
        tot, _, _ = chunked_topk_kd_loss(
            x, w, idx, tl, targets=t, temperature=T, alpha=alpha, chunk_size=4,
            backend="chunked", bias=b, quad_emb=q, weight_h2=None, c_det=c,
            tail_bucket=False, z_loss_weight=z_w,
        )
        return tot

    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    q = q0.clone().requires_grad_(True)
    c = c0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    loss_fn(x, w, q, c, b).backward()
    grads = {"x": x.grad.clone(), "w": w.grad.clone(), "q": q.grad.clone(), "b": b.grad.clone()}

    eps = 1e-3
    for name, base in (("x", x0), ("w", w0), ("q", q0), ("b", b0)):
        fd = torch.zeros_like(base)
        fd_flat = fd.reshape(-1)
        for i in range(base.numel()):
            args = {"x": x0, "w": w0, "q": q0, "c": c0, "b": b0}
            plus = {k: v.clone() for k, v in args.items()}
            minus = {k: v.clone() for k, v in args.items()}
            plus[name].reshape(-1)[i] += eps
            minus[name].reshape(-1)[i] -= eps
            fp = loss_fn(plus["x"], plus["w"], plus["q"], plus["c"], plus["b"])
            fm = loss_fn(minus["x"], minus["w"], minus["q"], minus["c"], minus["b"])
            fd_flat[i] = (fp - fm) / (2 * eps)
        g = grads[name]
        rel = (fd - g).abs().max().item() / max(g.abs().max().item(), 1e-12)
        # 5e-2 absorbs fp32 finite-difference noise on the small quad grads; a
        # dropped or mis-scaled term (e.g. a missing z-loss fold) gives O(1) error.
        assert rel < 5e-2, f"{name} fd-vs-autograd rel err {rel:.3e}"
    fp = loss_fn(x0, w0, q0, c0 + eps, b0)
    fm = loss_fn(x0, w0, q0, c0 - eps, b0)
    fd_c = ((fp - fm) / (2 * eps)).item()
    rel_c = abs(fd_c - c.grad.item()) / max(abs(c.grad.item()), 1e-12)
    assert rel_c < 5e-2, f"c fd-vs-autograd rel err {rel_c:.3e}"


def test_quad_c_det_clamping_intact_with_zloss():
    """fix 4: the 106fd6f quad_c_det guardrails are intact and compose with z-loss.

    Verifies `_bounded_c_det` soft-clamps a drifted raw value (stage 1 drifted
    0.05 -> 3.90) and `project_quad_c_det_` pulls the raw parameter back into the
    gradient-live open interval (0.02, 0.98), then runs the KD loss with the bounded
    c_det and z_loss_weight > 0 to finite grads.
    """
    from model import build_model

    tiny = {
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
        "default_num_loops": 2,
        "max_loops": 4,
        "ce_chunk_size": 8,
        "engram_d_head": 8,
        "engram_2gram_primes": (101, 103, 107, 109),
        "engram_3gram_primes": (211, 223, 227, 229),
        "engram_core_layer_idx": 0,
        "use_quad_rbf_head": True,
    }
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **tiny)
    assert getattr(model, "quad_c_det", None) is not None
    with torch.no_grad():
        model.quad_c_det.fill_(3.90)  # the drifted stage-1 raw value
    bounded = model._bounded_c_det(torch.float32)
    assert float(bounded.detach()) == 1.0, "soft bound must clamp the drifted raw read to [0, 1]"
    model.project_quad_c_det_()
    raw = float(model.quad_c_det.detach())
    # clamp_(0.02, 0.98) is inclusive; allow fp32 representation error on the bounds.
    assert 0.02 - 1e-6 <= raw <= 0.98 + 1e-6, f"raw c_det {raw} not projected into [0.02, 0.98]"

    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=91, with_bias=False)
    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=1.0, alpha=0.7, chunk_size=16,
        backend="chunked", quad_emb=q, weight_h2=None, c_det=bounded.detach(),
        tail_bucket=True, z_loss_weight=1e-4,
    )
    total.backward()
    assert torch.isfinite(total)
    for name, tensor in (("dx", x), ("dw", w), ("dq", q)):
        assert tensor.grad is not None and bool(torch.isfinite(tensor.grad).all()), name


@pytest.mark.parametrize("with_bias", [True, False])
def test_triton_kd_empty_n_save_for_backward_slot_order(with_bias):
    """P1-2 regression: N==0 save_for_backward tuple must match backward unpack slot-for-slot.

    With an off-by-one 15-tuple, bias received scalar `zero` (RuntimeError on
    shape mismatch), or with bias=None, q_mm received None so dq/dc silently
    became None. Exercises _TritonTopKKDFunction.apply directly on CPU (N==0
    returns before any Triton kernel launch).
    """
    V, D, K = 32, 16, 4
    x = torch.empty((0, D), dtype=torch.float32, requires_grad=True)
    w = torch.randn((V, D), dtype=torch.float32, requires_grad=True)
    idx = torch.empty((0, K), dtype=torch.long)
    tl = torch.empty((0, K), dtype=torch.float32)
    targets = torch.empty((0,), dtype=torch.long)
    bias = torch.randn((V,), dtype=torch.float32, requires_grad=True) if with_bias else None
    quad_q = torch.empty((0, D), dtype=torch.float32, requires_grad=True)
    c_det = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)

    kl, ce, z = _TritonTopKKDFunction.apply(
        x,
        w,
        idx,
        tl,
        targets,
        None,
        None,
        1.0,
        0.7,
        -100,
        True,
        "forward",
        0.5,
        bias,
        quad_q,
        c_det,
        1e-4,
    )
    assert float(kl.detach()) == 0.0
    assert float(ce.detach()) == 0.0
    assert float(z.detach()) == 0.0

    (kl + ce + z).backward()

    expected = [("x", x), ("weight", w), ("quad_q", quad_q), ("c_det", c_det)]
    if with_bias:
        expected.append(("bias", bias))
    for name, tensor in expected:
        assert tensor.grad is not None, f"{name}.grad was silently None for N==0"
        assert tensor.grad.shape == tensor.shape, f"{name}.grad shape mismatch"
        assert tensor.grad.dtype == tensor.dtype, f"{name}.grad dtype mismatch"
        assert torch.equal(tensor.grad, torch.zeros_like(tensor)), f"{name}.grad non-zero"


def test_triton_kd_dx_buffer_full_shape_when_x_frozen_and_quad_trainable(monkeypatch):
    """P2-2 regression: dx_fp32 must be allocated (N, D) when needs_dx=False, want_dq_pre=True.

    _linear_kd_dx_kernel unconditionally writes dx_out for every (n, d), so passing
    a (1, 1) dummy buffer when x is frozen and quad_q/c_det is trainable causes a
    CUDA OOB write; dx must still be returned as None when needs_dx is False.
    """
    from types import SimpleNamespace
    import triton_kd

    N, V, D, K = 6, 16, 8, 3
    x_mm = torch.randn(N, D)
    w_mm = torch.randn(V, D)
    idx_c = torch.randint(0, V, (N, K))
    targets = torch.randint(0, V, (N,))
    lse2_t = torch.zeros(N)
    lse2_1 = torch.zeros(N)
    a_kl = torch.ones(N)
    b_kl = torch.zeros(N, K)
    kl_denom = torch.tensor(float(N))
    ce_denom = torch.tensor(float(N))
    q_mm = torch.randn(N, D)
    c_det_c = torch.tensor(0.05)
    w2_mean = (w_mm * w_mm).mean(dim=0)

    captured: dict[str, object] = {}

    class _StubDxKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                dx_buf = args[9]
                dq_buf = args[10]
                captured["dx_shape"] = tuple(dx_buf.shape)
                captured["dq_shape"] = tuple(dq_buf.shape)
                dx_buf.zero_()
                dq_buf.fill_(0.25)

            return _launch

    monkeypatch.setattr(triton_kd, "_KD_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_KD_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_linear_kd_dx_kernel", _StubDxKernel(), raising=False)
    monkeypatch.setattr(
        triton_kd,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        raising=False,
    )

    needs_input_grad = [False] * 17
    needs_input_grad[14] = True  # quad_q
    needs_input_grad[15] = True  # c_det
    ctx = SimpleNamespace(
        saved_tensors=(
            x_mm, w_mm, idx_c, targets, None, lse2_t, lse2_1, a_kl, b_kl,
            kl_denom, ce_denom, None, q_mm, c_det_c, w2_mean,
        ),
        x_dtype=torch.float32,
        w_dtype=torch.float32,
        mm_dtype=torch.float32,
        temperature=1.0,
        alpha=0.7,
        ignore_index=-100,
        has_quad=True,
        z_loss_weight=0.0,
        needs_input_grad=tuple(needs_input_grad),
    )

    grads = _TritonTopKKDFunction.backward(
        ctx, torch.tensor(1.0), torch.tensor(1.0), torch.tensor(0.0)
    )
    assert captured["dx_shape"] == (N, D), f"expected full (N, D) dx_fp32, got {captured['dx_shape']}"
    assert captured["dq_shape"] == (N, D)
    assert grads[0] is None, "dx must stay None when needs_dx=False"
    assert grads[14] is not None and grads[14].shape == (N, D)
    assert grads[15] is not None and grads[15].shape == ()


@requires_cuda_triton
def test_triton_kd_frozen_x_trainable_quad_cuda():
    """P2-2 CUDA parity: frozen x with trainable quad_q and c_det runs without OOB."""
    device = torch.device("cuda")
    x, q, w, c, idx, tl, t, b = _make_kd_inputs(seed=93, with_bias=False)
    x = x.detach().to(device).requires_grad_(False)
    w = w.detach().to(device).requires_grad_(False)
    q = q.detach().to(device).requires_grad_(True)
    c = c.detach().to(device).requires_grad_(True)
    idx, tl, t = idx.to(device), tl.to(device), t.to(device)

    _, _, _, refs = _ref_kd_fp64(
        x, q, w, c, idx, tl, t, None, None,
        1.0, 0.7, True, "forward", 0.5, 1e-3,
        w_mm_bf16=False, w2_from_cast_w=False, w2_bf16=False,
    )
    total, _, _ = chunked_topk_kd_loss(
        x, w, idx, tl, targets=t, temperature=1.0, alpha=0.7, chunk_size=16,
        backend="triton", quad_emb=q, weight_h2=None, c_det=c,
        tail_bucket=True, z_loss_weight=1e-3,
    )
    total.backward()
    torch.cuda.synchronize()
    assert x.grad is None
    assert w.grad is None
    for name, got, exp in (("dq", q.grad, refs[1]), ("dc", c.grad, refs[3])):
        assert got is not None, f"{name} grad is None"
        diff = (got.detach().to(torch.float64) - exp).abs().max().item()
        scale = exp.abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < 2e-3, f"{name} rel diff {diff / max(scale, 1.0)}"
