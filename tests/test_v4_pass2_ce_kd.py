"""Tests for the v4 pass 2 CE/KD optimizations (3-exit W-streaming CE, FP8 CE, stage 2 KD).

Covers:
  - Multi-exit (E=3, matching v4 ds=full R=4 r_min_sup=1) Quad-RBF CE parity vs
    per-exit eager/reference calls: losses + grads w.r.t. h, q, w, c_det, bias,
    in fp32 and bf16, with/without bias, z-loss, and ignored targets.
  - losses.multi_quad_rbf_cross_entropy dispatch (auto/chunked) parity.
  - FP8 scaling math parity: per-tile e4m3 absmax scaling and row-scaled e5m2
    quantization round trips vs a materialized reference, plus cosine-similarity
    sanity bounds on peaky softmax gradient tiles.
  - Stage 2 KD: triton_topk_kd_loss_multi / chunked_topk_kd_loss_multi parity vs
    per-exit calls (loss + grads), with quad head, tail bucket, skew KL.
  - Zero host-sync static checks: no `bool(tensor.any())` per-chunk syncs remain in
    the chunked CE autograd functions; train_kd exit-weight skipping is host-side.
  - Kernel indexing emulation: multi_exit_fwd_indexing_ref reproduces the fused
    forward's per-token losses/LSE under the same tiling; gather_topk_logits_ref
    reproduces the vectorized top-K gather including OOB index masking.
  - Capability helpers: has_tma_descriptors guard, split_v_wave_grid math
    (248320 = 5 * 49664).

On a CUDA host with Triton the same entry points additionally exercise the fused
multi-exit kernels; on CPU they exercise the exact tiled/chunked fallbacks, which
must be numerically identical to the per-exit references.
"""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F

from losses import (
    _ChunkedQuadRBFCEFunction,
    chunked_quad_rbf_cross_entropy,
    chunked_topk_kd_loss,
    chunked_topk_kd_loss_multi,
    multi_quad_rbf_cross_entropy,
    quad_rbf_weight_h2,
)
from triton_ce import (
    fp8_quantize_dequantize,
    fp8_row_quantize_dequantize,
    fp8_row_scale,
    fp8_tile_scale,
    has_tma_descriptors,
    multi_exit_fwd_indexing_ref,
    split_v_wave_grid,
    triton_quad_rbf_cross_entropy,
    triton_quad_rbf_multi_cross_entropy,
)
from triton_kd import (
    gather_topk_logits_ref,
    triton_topk_kd_loss,
    triton_topk_kd_loss_multi,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_multi_ce_inputs(E=3, V=97, D=16, N=53, dtype=torch.float32, seed=0, with_bias=True):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(E, N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    q = torch.randn(E, N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    w = torch.randn(V, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), generator=g)
    t[3] = -100
    t[N - 1] = -100
    b = (
        torch.randn(V, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
        if with_bias
        else None
    )
    return h, q, w, c, t, b


def _zero_grads(*tensors):
    for t in tensors:
        if t is not None:
            t.grad = None


def _ref_multi_quad_ce(h, q, w, c, t, bias=None, z_loss_weight=0.0, ignore_index=-100):
    """Reference: per-exit materialized-logits Quad-RBF CE, stacked into [E]."""
    w2 = quad_rbf_weight_h2(w, q.dtype)
    losses = []
    for e in range(h.shape[0]):
        logits = F.linear(h[e], w, bias).float() + c.float() * F.linear(q[e], w2).float()
        loss = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="mean")
        if z_loss_weight > 0.0:
            valid = (t != ignore_index).float()
            lse = torch.logsumexp(logits, dim=-1)
            loss = loss + z_loss_weight * ((lse * lse) * valid).sum() / valid.sum().clamp(min=1.0)
        losses.append(loss)
    return torch.stack(losses)


# ---------------------------------------------------------------------------
# 1. Multi-exit (3-exit) Quad-RBF CE parity vs per-exit reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("z_loss_weight", [0.0, 0.01])
@pytest.mark.parametrize("with_bias", [True, False])
def test_multi_exit_ce_parity_vs_per_exit(dtype, z_loss_weight, with_bias):
    h, q, w, c, t, b = _make_multi_ce_inputs(dtype=dtype, with_bias=with_bias, seed=42)

    ref = _ref_multi_quad_ce(h, q, w, c, t, bias=b, z_loss_weight=z_loss_weight)
    ref.sum().backward()
    refs = (
        h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(),
        b.grad.clone() if b is not None else None,
    )
    _zero_grads(h, q, w, c, b)

    losses = triton_quad_rbf_multi_cross_entropy(
        h, q, w, t, c_det=c, bias=b, z_loss_weight=z_loss_weight,
    )
    assert losses.shape == (h.shape[0],)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(losses, ref, rtol=tol, atol=tol)

    losses.sum().backward()
    torch.testing.assert_close(h.grad, refs[0], rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, refs[1], rtol=tol, atol=tol)
    torch.testing.assert_close(w.grad, refs[2], rtol=tol, atol=tol)
    torch.testing.assert_close(c.grad, refs[3], rtol=tol, atol=tol)
    if b is not None:
        torch.testing.assert_close(b.grad, refs[4], rtol=tol, atol=tol)


def test_multi_exit_ce_matches_independent_single_calls():
    """E=3 stacked call must equal 3 independent triton_quad_rbf_cross_entropy calls."""
    h, q, w, c, t, b = _make_multi_ce_inputs(seed=7)
    multi = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    singles = torch.stack([
        triton_quad_rbf_cross_entropy(h[e], q[e], w, t, c_det=c, bias=b)
        for e in range(h.shape[0])
    ])
    torch.testing.assert_close(multi, singles, rtol=1e-5, atol=1e-5)

    multi.sum().backward()
    gh, gq, gw = h.grad.clone(), q.grad.clone(), w.grad.clone()
    _zero_grads(h, q, w, c, b)
    singles.sum().backward()
    torch.testing.assert_close(gh, h.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gq, q.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gw, w.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("E", [1, 2, 3, 4])
def test_multi_exit_ce_varying_exit_counts(E):
    h, q, w, c, t, b = _make_multi_ce_inputs(E=E, seed=11)
    multi = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    singles = torch.stack([
        triton_quad_rbf_cross_entropy(h[e], q[e], w, t, c_det=c, bias=b)
        for e in range(E)
    ])
    torch.testing.assert_close(multi, singles, rtol=1e-5, atol=1e-5)


def test_chunked_quad_ce_fully_ignored_chunks_no_sync():
    """Fully-ignored chunks (sync removed) match materialized reference exactly."""
    g = torch.Generator().manual_seed(0)
    N, V, D = 100, 50, 16
    h = torch.randn(N, D, generator=g, requires_grad=True)
    q = torch.randn(N, D, generator=g, requires_grad=True)
    w = torch.randn(V, D, generator=g, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,), generator=g)
    t[20:40] = -100  # fully-ignored chunk
    t[60:80] = -100  # fully-ignored chunk

    loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=20, backend="chunked")
    loss.backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    _zero_grads(h, q, w, c)

    w2 = quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(h, w).float() + c * F.linear(q, w2).float()
    ref = F.cross_entropy(logits, t, ignore_index=-100)
    ref.backward()
    torch.testing.assert_close(loss.detach(), ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gh, h.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gw, w.grad, rtol=1e-4, atol=1e-4)
    # Ignored rows must have exactly zero grad.
    assert torch.all(h.grad[20:40] == 0)
    assert torch.all(h.grad[60:80] == 0)


def test_multi_exit_ce_all_ignored_targets():
    """All-ignored batch: every exit loss is exactly 0 and grads are zero."""
    h, q, w, c, t, b = _make_multi_ce_inputs(seed=3)
    t = torch.full_like(t, -100)
    losses = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    torch.testing.assert_close(losses, torch.zeros_like(losses))
    losses.sum().backward()
    assert h.grad is None or torch.all(h.grad == 0)
    assert w.grad is None or torch.all(w.grad == 0)


def test_multi_exit_ce_losses_dispatch_parity():
    """losses.multi_quad_rbf_cross_entropy (auto/chunked) matches the triton_ce entry."""
    h, q, w, c, t, b = _make_multi_ce_inputs(seed=5)
    direct = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    for backend in ("auto", "chunked"):
        via_losses = multi_quad_rbf_cross_entropy(
            h, q, w, t, c_det=c, bias=b, backend=backend,
        )
        torch.testing.assert_close(via_losses, direct, rtol=1e-4, atol=1e-4)


def test_multi_exit_ce_bad_shapes_raise():
    h, q, w, c, t, b = _make_multi_ce_inputs(seed=1)
    with pytest.raises(ValueError):
        triton_quad_rbf_multi_cross_entropy(h, q[:, :-1], w, t, c_det=c)
    with pytest.raises(ValueError):
        multi_quad_rbf_cross_entropy(h, q, w, t[:-1], c_det=c)


# ---------------------------------------------------------------------------
# 2. FP8 scaling math parity (CPU reference of the kernel quantization path)
# ---------------------------------------------------------------------------


def test_fp8_tile_scale_zero_tile():
    tile = torch.zeros(4, 8)
    scale = fp8_tile_scale(tile, 448.0)
    assert float(scale) == 1.0


def test_fp8_tile_scale_absmax():
    tile = torch.tensor([[0.0, 224.0], [-448.0, 100.0]])
    scale = fp8_tile_scale(tile, 448.0)
    torch.testing.assert_close(scale, torch.tensor(1.0))
    tile2 = torch.tensor([[0.0, 896.0]])
    scale2 = fp8_tile_scale(tile2, 448.0)
    torch.testing.assert_close(scale2, torch.tensor(2.0))


def test_fp8_e4m3_roundtrip_error_bounded():
    """Per-tile e4m3 absmax scaling: relative error bounded by e4m3 mantissa (3 bits)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 64, generator=g) * 3.0
    x_hat = fp8_quantize_dequantize(x, torch.float8_e4m3fn, 448.0)
    # e4m3 has 3 mantissa bits -> max relative rounding error ~2^-4 = 6.25%.
    rel_err = ((x_hat - x).abs() / x.abs().clamp(min=1e-6)).max()
    assert float(rel_err) <= 0.07, f"e4m3 rel err {float(rel_err)} exceeds mantissa bound"
    # Dequantized values stay within e4m3 range * scale.
    assert float(x_hat.abs().max()) <= 448.0 * float(fp8_tile_scale(x, 448.0)) * 1.01


def test_fp8_e5m2_row_scaled_roundtrip_peaky():
    """Row-scaled e5m2 keeps peaky softmax gradients accurate (large dynamic range)."""
    g = torch.Generator().manual_seed(1)
    # Peaky distribution: one dominant logit per row, like a confident softmax grad.
    logits = torch.full((32, 128), -20.0)
    logits[torch.arange(32), torch.randint(0, 128, (32,), generator=g)] = 30.0
    p = F.softmax(logits, dim=-1)
    d_logits = p - F.one_hot(torch.randint(0, 128, (32,), generator=g), 128).float()

    # Row-scaled e5m2 round trip (dim=1 -> per-row scale over vocab).
    d_hat = fp8_row_quantize_dequantize(d_logits, torch.float8_e5m2, 57344.0, dim=1)
    cos = F.cosine_similarity(d_hat.flatten(), d_logits.flatten(), dim=0)
    assert float(cos) > 0.999, f"row-scaled e5m2 cos {float(cos)} too low for peaky grads"

    # Unscaled e5m2 cast would destroy the tiny entries; row scaling must beat it.
    d_naive = d_logits.to(torch.float8_e5m2).float()
    cos_naive = F.cosine_similarity(d_naive.flatten(), d_logits.flatten(), dim=0)
    assert float(cos) >= float(cos_naive) - 1e-6


def test_fp8_row_scale_shape_and_values():
    x = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0]])
    scale = fp8_row_scale(x, 57344.0, dim=1)
    assert scale.shape == (2, 1)
    torch.testing.assert_close(scale[0, 0], torch.tensor(2.0 / 57344.0))
    assert float(scale[1, 0]) == 1.0  # zero row -> scale 1.0


def test_fp8_ce_flag_cpu_fallback_exact():
    """fp8_ce=True on CPU (no Triton) must fall back to the exact reference path."""
    h, q, w, c, t, b = _make_multi_ce_inputs(seed=9)
    ref = triton_quad_rbf_cross_entropy(h[0], q[0], w, t, c_det=c, bias=b)
    via_flag = triton_quad_rbf_cross_entropy(h[0], q[0], w, t, c_det=c, bias=b, fp8_ce=True)
    torch.testing.assert_close(via_flag, ref, rtol=1e-5, atol=1e-5)

    multi_ref = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    multi_flag = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    torch.testing.assert_close(multi_flag, multi_ref, rtol=1e-5, atol=1e-5)


def test_fp8_ce_default_off():
    """Default fp8_ce=False keeps the full-precision path (signature check)."""
    sig = inspect.signature(triton_quad_rbf_cross_entropy)
    assert sig.parameters["fp8_ce"].default is False
    sig_multi = inspect.signature(triton_quad_rbf_multi_cross_entropy)
    assert sig_multi.parameters["fp8_ce"].default is False
    sig_losses = inspect.signature(chunked_quad_rbf_cross_entropy)
    assert sig_losses.parameters["fp8_ce"].default is False


# ---------------------------------------------------------------------------
# 3. Stage 2 KD multi-exit parity
# ---------------------------------------------------------------------------


def _make_multi_kd_inputs(E=3, V=97, D=16, N=53, K=7, seed=0, with_bias=True, with_quad=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(E, N, D, generator=g, dtype=torch.float32).requires_grad_(True)
    q = (
        torch.randn(E, N, D, generator=g, dtype=torch.float32).requires_grad_(True)
        if with_quad
        else None
    )
    w = torch.randn(V, D, generator=g, dtype=torch.float32).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, V, (N, K), generator=g)
    teacher_logits = torch.randn(N, V, generator=g)
    tl = F.log_softmax(teacher_logits, dim=-1).gather(-1, idx)
    t = torch.randint(0, V, (N,), generator=g)
    if N > 3:
        t[3] = -100
    if N > 1:
        t[N - 1] = -100
    b = (
        torch.randn(V, generator=g, dtype=torch.float32).requires_grad_(True)
        if with_bias
        else None
    )
    return x, q, w, c, idx, tl, t, b


@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
@pytest.mark.parametrize("tail_bucket", [True, False])
def test_multi_exit_kd_parity_vs_per_exit(kl_mode, tail_bucket):
    x, q, w, c, idx, tl, t, b = _make_multi_kd_inputs(seed=21)
    kwargs = dict(
        targets=t, temperature=1.0, alpha=0.7, tail_bucket=tail_bucket,
        kl_mode=kl_mode, skew_alpha=0.5, bias=b,
    )
    tot, kl, ce = triton_topk_kd_loss_multi(
        x, w, idx, tl, quad_embs=q, c_det=c, **kwargs,
    )
    refs = [
        triton_topk_kd_loss(x[e], w, idx, tl, quad_emb=q[e], c_det=c, **kwargs)
        for e in range(x.shape[0])
    ]
    ref_tot = torch.stack([r[0] for r in refs])
    ref_kl = torch.stack([r[1] for r in refs])
    ref_ce = torch.stack([r[2] for r in refs])
    torch.testing.assert_close(tot, ref_tot, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(kl, ref_kl, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce, ref_ce, rtol=1e-4, atol=1e-4)

    tot.sum().backward()
    gx, gw, gq = x.grad.clone(), w.grad.clone(), q.grad.clone()
    _zero_grads(x, q, w, c, b)
    ref_tot.sum().backward()
    torch.testing.assert_close(gx, x.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(gw, w.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(gq, q.grad, rtol=1e-3, atol=1e-3)


def test_multi_exit_kd_no_quad():
    x, q, w, c, idx, tl, t, b = _make_multi_kd_inputs(seed=22, with_quad=False)
    tot, kl, ce = triton_topk_kd_loss_multi(
        x, w, idx, tl, targets=t, temperature=2.0, alpha=0.5, bias=b,
    )
    refs = [
        triton_topk_kd_loss(x[e], w, idx, tl, targets=t, temperature=2.0, alpha=0.5, bias=b)
        for e in range(x.shape[0])
    ]
    torch.testing.assert_close(tot, torch.stack([r[0] for r in refs]), rtol=1e-4, atol=1e-4)


def test_chunked_topk_kd_loss_multi_dispatch_parity():
    """losses.chunked_topk_kd_loss_multi matches per-exit chunked_topk_kd_loss."""
    x, q, w, c, idx, tl, t, b = _make_multi_kd_inputs(seed=23)
    tot, kl, ce = chunked_topk_kd_loss_multi(
        x, w, idx, tl, targets=t, temperature=1.0, alpha=0.7,
        tail_bucket=True, bias=b, quad_embs=q, c_det=c, backend="chunked",
    )
    refs = [
        chunked_topk_kd_loss(
            x[e], w, idx, tl, targets=t, temperature=1.0, alpha=0.7,
            tail_bucket=True, bias=b, quad_emb=q[e], c_det=c, backend="chunked",
        )
        for e in range(x.shape[0])
    ]
    torch.testing.assert_close(tot, torch.stack([r[0] for r in refs]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(kl, torch.stack([r[1] for r in refs]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ce, torch.stack([r[2] for r in refs]), rtol=1e-4, atol=1e-4)


def test_multi_exit_kd_zero_size():
    x, q, w, c, idx, tl, t, b = _make_multi_kd_inputs(N=0, seed=24)
    tot, kl, ce = triton_topk_kd_loss_multi(x, w, idx, tl, targets=t)
    assert tot.shape == (x.shape[0],)
    torch.testing.assert_close(tot, torch.zeros_like(tot))


# ---------------------------------------------------------------------------
# 4. Zero host-sync static checks
# ---------------------------------------------------------------------------


def _source_of(obj) -> str:
    return inspect.getsource(obj)


def _code_lines_only(src: str) -> str:
    """Strip comment lines so static sync checks match code, not comments."""
    return "\n".join(
        line for line in src.splitlines() if not line.lstrip().startswith("#")
    )


def test_no_per_chunk_any_sync_in_chunked_quad_ce():
    """_ChunkedQuadRBFCEFunction fwd/bwd must not sync on bool(mask.any()) per chunk."""
    fwd_src = _code_lines_only(_source_of(_ChunkedQuadRBFCEFunction.forward))
    bwd_src = _code_lines_only(_source_of(_ChunkedQuadRBFCEFunction.backward))
    for name, src in (("forward", fwd_src), ("backward", bwd_src)):
        assert "bool(valid_c.any())" not in src, f"{name} still syncs on valid_c.any()"
        assert "bool(mask.any())" not in src, f"{name} still syncs on mask.any()"
        # No bare `.any()` host transfers inside the chunk loops either.
        assert ".any()" not in src, f"{name} still contains a .any() host sync"


def test_no_per_chunk_any_sync_in_chunked_topk_kd():
    """The chunked top-K KD autograd function must not contain .any() host syncs."""
    from losses import _ChunkedTopKKDFunction

    fwd_src = _code_lines_only(_source_of(_ChunkedTopKKDFunction.forward))
    bwd_src = _code_lines_only(_source_of(_ChunkedTopKKDFunction.backward))
    for name, src in (("forward", fwd_src), ("backward", bwd_src)):
        assert ".any()" not in src, f"_ChunkedTopKKDFunction.{name} contains a .any() sync"


def test_train_kd_exit_weight_skip_is_host_side():
    """train_kd skips w_r == 0 exits via Python floats (no tensor .item() sync)."""
    import train_kd

    src = _source_of(train_kd.train_kd)
    # The active-exit filter must compare Python floats, not call float(tensor).
    assert "float(w) != 0.0" in src
    # And the multi-exit batching entry point must be wired in.
    assert "chunked_topk_kd_loss_multi" in src


def test_losses_module_no_new_any_syncs_in_ce_paths():
    """chunked_quad_rbf_cross_entropy dispatch adds no .any() syncs."""
    src = _code_lines_only(_source_of(chunked_quad_rbf_cross_entropy))
    assert ".any()" not in src
    src_multi = _code_lines_only(_source_of(multi_quad_rbf_cross_entropy))
    assert ".any()" not in src_multi


# ---------------------------------------------------------------------------
# 5. Kernel indexing emulation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_n", [7, 16, 64])
@pytest.mark.parametrize("block_v", [8, 32, 128])
def test_multi_exit_fwd_indexing_emulation(block_n, block_v):
    """The tile-loop emulation reproduces the fused forward's per-token losses/LSE."""
    h, q, w, c, t, b = _make_multi_ce_inputs(V=67, N=41, seed=31, with_bias=False)
    c_f = float(c.detach())
    losses_tok, lses = multi_exit_fwd_indexing_ref(
        h.detach(), q.detach(), w.detach(), t, c_f,
        block_n=block_n, block_v=block_v,
    )
    # Reference per-token losses from materialized logits.
    w2 = quad_rbf_weight_h2(w.detach(), q.dtype)
    valid = (t != -100) & (t >= 0) & (t < w.shape[0])
    denom = valid.sum().clamp(min=1)
    for e in range(h.shape[0]):
        logits = F.linear(h[e].detach(), w.detach()).float() + c_f * F.linear(q[e].detach(), w2).float()
        lse = torch.logsumexp(logits, dim=-1)
        tlogit = logits.gather(1, t.clamp(min=0).unsqueeze(1)).squeeze(1)
        ref_tok = torch.where(valid, lse - tlogit, torch.zeros_like(lse))
        torch.testing.assert_close(losses_tok[e], ref_tok, rtol=1e-4, atol=1e-4)
        # LSE is stored base-2 in the kernel; compare in natural log.
        ref_lse2 = torch.where(valid, lse / 0.6931471805599453, torch.full_like(lse, float("inf")))
        torch.testing.assert_close(lses[e], ref_lse2, rtol=1e-4, atol=1e-4)
    # Mean over valid tokens matches the [E] loss vector from the fused entry.
    mean_losses = losses_tok.sum(dim=1) / denom.float()
    fused = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c)
    torch.testing.assert_close(mean_losses, fused.detach(), rtol=1e-4, atol=1e-4)


def test_gather_topk_logits_ref_indexing():
    """The vectorized-gather emulation matches a direct gather, incl. OOB masking."""
    g = torch.Generator().manual_seed(41)
    N, V, D, K = 37, 53, 16, 9
    x = torch.randn(N, D, generator=g)
    w = torch.randn(V, D, generator=g)
    b = torch.randn(V, generator=g)
    idx = torch.randint(0, V, (N, K), generator=g)
    # Inject out-of-bounds indices; the kernel masks them to zero contribution.
    idx[0, 0] = -1
    idx[1, 1] = V
    idx[2, 2] = V + 5

    out = gather_topk_logits_ref(x, w, idx, bias=b, block_n=8, block_k=4)
    # Direct reference with the same OOB -> 0 semantics.
    in_bounds = (idx >= 0) & (idx < V)
    safe = torch.where(in_bounds, idx, 0)
    ref = (x.unsqueeze(1) * w[safe]).sum(-1) + b[safe]
    ref = torch.where(in_bounds, ref, torch.zeros_like(ref))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_gather_topk_logits_ref_with_quad():
    """Quad term in the gather emulation: w2 rebuilt on the fly from w rows."""
    g = torch.Generator().manual_seed(42)
    N, V, D, K = 29, 41, 8, 5
    x = torch.randn(N, D, generator=g)
    q = torch.randn(N, D, generator=g)
    w = torch.randn(V, D, generator=g)
    c = torch.tensor(0.07)
    w2_mean = (w.float() ** 2).mean(dim=0)
    idx = torch.randint(0, V, (N, K), generator=g)

    out = gather_topk_logits_ref(x, w, idx, quad_q=q, w2_mean=w2_mean, c_det=c)
    w2 = quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(x, w).float() + float(c) * F.linear(q, w2).float()
    ref = logits.gather(-1, idx)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 6. Capability helpers
# ---------------------------------------------------------------------------


def test_has_tma_descriptors_guard():
    """TMA capability check returns a bool and is False without Triton."""
    import triton_ce

    val = has_tma_descriptors()
    assert isinstance(val, bool)
    if not triton_ce.HAS_TRITON:
        assert val is False


def test_split_v_wave_grid_math():
    """248320 = 5 * 49664: split-v=5 yields equal chunks covering the vocab."""
    grid_v, chunk_rows = split_v_wave_grid(248320, block_v=128, split_v=5)
    assert chunk_rows % 128 == 0
    assert chunk_rows * 5 >= 248320
    assert (chunk_rows - 128) * 5 < 248320  # minimal multiple of block_v
    # 49664 = 248320 / 5 exactly; with block_v=128 the chunk rounds up to 49664.
    assert chunk_rows == 49664
    assert grid_v == 49664 // 128


def test_split_v_wave_grid_invalid():
    with pytest.raises(ValueError):
        split_v_wave_grid(1000, block_v=128, split_v=0)


# ---------------------------------------------------------------------------
# 7. CUDA-only fused-kernel parity (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and __import__("triton_ce").has_triton_ce()),
    reason="requires CUDA + Triton",
)


@requires_cuda_triton
@pytest.mark.parametrize("E", [1, 3])
def test_multi_exit_ce_fused_kernel_parity_cuda(E):
    """On CUDA+Triton the fused multi-exit kernels match the per-exit fused calls."""
    h, q, w, c, t, b = _make_multi_ce_inputs(E=E, V=512, D=64, N=129, seed=51)
    h, q, w, b = h.cuda(), q.cuda(), w.cuda(), b.cuda()
    c, t = c.cuda(), t.cuda()
    # .cuda() creates non-leaf tensors; retain_grad() so .grad is populated after backward.
    for tensor in (h, q, w, b):
        if tensor is not None and tensor.requires_grad:
            tensor.retain_grad()
    multi = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    singles = torch.stack([
        triton_quad_rbf_cross_entropy(h[e], q[e], w, t, c_det=c, bias=b)
        for e in range(E)
    ])
    torch.testing.assert_close(multi, singles, rtol=1e-3, atol=1e-3)
    multi.sum().backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    _zero_grads(h, q, w, c, b)
    singles.sum().backward()
    torch.testing.assert_close(gh, h.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(gw, w.grad, rtol=1e-2, atol=1e-2)


@requires_cuda_triton
def test_multi_exit_ce_fp8_kernel_runs_cuda():
    """FP8 mode runs on CUDA and stays close to the full-precision result.

    P0-1 (stage 2 gate fix): also calls .backward() and checks gradients flow and
    are finite -- the old test only checked forward loss cosine, missing the
    undefined-variable compile crash in the FP8 dx kernel backward path.
    """
    h, q, w, c, t, b = _make_multi_ce_inputs(E=3, V=512, D=64, N=129, seed=52)
    # Move to CUDA as leaf tensors with requires_grad (`.cuda()` on a requires_grad
    # tensor yields a non-leaf, so detach first then re-enable grad).
    h = h.detach().cuda().requires_grad_(True)
    q = q.detach().cuda().requires_grad_(True)
    w = w.detach().cuda().requires_grad_(True)
    b = b.detach().cuda().requires_grad_(True)
    c, t = c.cuda(), t.cuda()
    ref = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b)
    fp8 = triton_quad_rbf_multi_cross_entropy(h, q, w, t, c_det=c, bias=b, fp8_ce=True)
    # FP8 is lossy by design; require only a loose cosine-level agreement here.
    cos = F.cosine_similarity(fp8.flatten(), ref.flatten(), dim=0)
    assert float(cos) > 0.99
    # P0-1: backward must not crash (undefined vars) and grads must be finite.
    fp8.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad.float()).all()
    assert q.grad is not None and torch.isfinite(q.grad.float()).all()
    assert w.grad is not None and torch.isfinite(w.grad.float()).all()
    assert b.grad is not None and torch.isfinite(b.grad.float()).all()
