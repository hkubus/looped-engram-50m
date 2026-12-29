"""Unit tests for the fused/memory-efficient Signed Hermite-2 Quad-RBF + CE kernel.

Covers:
  - Forward loss + gradient equivalence (w.r.t. h, q, W, W2, c_det, bias) between the
    reference materialized-logits Quad-RBF CE and the new chunked/fused implementations,
    in fp32 and bf16.
  - Chain-rule correctness through w2 = w^2 - mean(w^2) for dW.
  - KD loss/gradient equivalence for the quad-aware chunked_topk_kd_loss path.
  - Peak activation memory: the chunked path never materializes [N, V] tensors.
  - torch.compile compatibility of the chunked autograd function.
  - Model-level integration: LoopedTransformer with use_quad_rbf_head=True produces
    identical losses/gradients via the new fused path vs the reference path.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from losses import (
    _ChunkedQuadRBFCEFunction,
    chunked_quad_rbf_cross_entropy,
    chunked_topk_kd_loss,
    quad_rbf_weight_h2,
)
from triton_ce import triton_quad_rbf_cross_entropy


def _ref_quad_ce(h, q, w, c_det, t, bias=None, z_loss_weight=0.0, ignore_index=-100):
    """Reference: materialize full [N, V] logits and compute CE + z-loss."""
    w2 = quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(h, w, bias).float() + c_det.float() * F.linear(q, w2).float()
    loss = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="mean")
    if z_loss_weight > 0.0:
        valid = (t != ignore_index).float()
        lse = torch.logsumexp(logits, dim=-1)
        loss = loss + z_loss_weight * ((lse * lse) * valid).sum() / valid.sum().clamp(min=1.0)
    return loss


def _make_inputs(V=1000, D=64, N=257, dtype=torch.float32, seed=0, with_bias=True, with_ignore=True):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    q = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    w = torch.randn(V, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), generator=g)
    if with_ignore:
        t[3] = -100
        t[100] = -100
        t[N - 1] = -100
    b = torch.randn(V, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True) if with_bias else None
    return h, q, w, c, t, b


def _zero_grads(*tensors):
    for t in tensors:
        if t is not None:
            t.grad = None


# ---------------------------------------------------------------------------
# Forward + gradient equivalence: chunked path vs reference (fp32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 7, 64, 1024, 100000])
@pytest.mark.parametrize("z_loss_weight", [0.0, 0.01])
def test_chunked_quad_ce_fp32_forward_and_grads(chunk_size, z_loss_weight):
    h, q, w, c, t, b = _make_inputs(seed=42)
    ref = _ref_quad_ce(h, q, w, c, t, bias=b, z_loss_weight=z_loss_weight)
    ref.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(h, q, w, c, b)
    w2_detached = quad_rbf_weight_h2(w.detach(), q.dtype)
    loss = chunked_quad_rbf_cross_entropy(
        h, q, w, t,
        weight_h2=w2_detached, c_det=c,
        chunk_size=chunk_size, backend="chunked",
        bias=b, z_loss_weight=z_loss_weight,
    )
    loss.backward()

    assert torch.allclose(loss, ref, atol=1e-5), f"loss diff {(loss - ref).abs().item()}"
    for name, got, exp in zip(("dh", "dq", "dw", "dc", "db"), (h.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-4, f"{name} max diff {diff}"


def test_chunked_quad_ce_bf16_forward_and_grads():
    h, q, w, c, t, b = _make_inputs(dtype=torch.bfloat16, seed=7)
    # Reference in fp32 (upcast) for a stable ground truth
    h_f = h.detach().float().requires_grad_(True)
    q_f = q.detach().float().requires_grad_(True)
    w_f = w.detach().float().requires_grad_(True)
    b_f = b.detach().float().requires_grad_(True)
    ref = _ref_quad_ce(h_f, q_f, w_f, c, t, bias=b_f)
    ref.backward()

    _zero_grads(h, q, w, c, b)
    w2_detached = quad_rbf_weight_h2(w.detach(), q.dtype)
    loss = chunked_quad_rbf_cross_entropy(
        h, q, w, t,
        weight_h2=w2_detached, c_det=c,
        chunk_size=64, backend="chunked", bias=b,
    )
    loss.backward()

    # bf16 tolerances are looser due to reduced precision matmuls
    assert torch.allclose(loss.float(), ref.detach(), atol=1e-2), f"loss diff {(loss.float() - ref.detach()).abs().item()}"
    for name, got, exp in zip(
        ("dh", "dq", "dw", "db"),
        (h.grad, q.grad, w.grad, b.grad),
        (h_f.grad, q_f.grad, w_f.grad, b_f.grad),
    ):
        assert got is not None, f"{name} grad is None"
        diff = (got.float() - exp).abs().max().item()
        # Relative tolerance: bf16 has ~3 decimal digits
        scale = exp.abs().max().item() + 1e-6
        assert diff / scale < 5e-2, f"{name} rel diff {diff / scale}"


def test_chunked_quad_ce_dw_chain_rule_through_w2():
    """dW must include the chain-rule term through w2 = w^2 - mean(w^2)."""
    h, q, w, c, t, b = _make_inputs(seed=123, with_bias=False)
    # Reference: w2 computed differentiably from w
    ref = _ref_quad_ce(h, q, w, c, t, bias=None)
    ref.backward()
    gw_ref = w.grad.clone()

    _zero_grads(h, q, w, c)
    # Chunked with detached w2 + h2_from_weight=True (default): chain rule applied manually
    w2_detached = quad_rbf_weight_h2(w.detach(), q.dtype)
    loss = chunked_quad_rbf_cross_entropy(
        h, q, w, t, weight_h2=w2_detached, c_det=c,
        chunk_size=64, backend="chunked", bias=None, h2_from_weight=True,
    )
    loss.backward()
    diff = (w.grad - gw_ref).abs().max().item()
    assert diff < 1e-4, f"dw chain-rule diff {diff}"

    # With h2_from_weight=False, dw should NOT include the chain rule term
    _zero_grads(h, q, w, c)
    loss2 = chunked_quad_rbf_cross_entropy(
        h, q, w, t, weight_h2=w2_detached, c_det=c,
        chunk_size=64, backend="chunked", bias=None, h2_from_weight=False,
    )
    loss2.backward()
    diff2 = (w.grad - gw_ref).abs().max().item()
    assert diff2 > 1e-3, f"expected dw to differ without chain rule, got {diff2}"


def test_chunked_quad_ce_no_bias_no_ignore():
    h, q, w, c, t, _ = _make_inputs(seed=5, with_bias=False, with_ignore=False)
    ref = _ref_quad_ce(h, q, w, c, t, bias=None)
    ref.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone())

    _zero_grads(h, q, w, c)
    loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=32, backend="chunked")
    loss.backward()
    assert torch.allclose(loss, ref, atol=1e-5)
    for got, exp in zip((h.grad, q.grad, w.grad, c.grad), refs):
        assert (got - exp).abs().max().item() < 1e-4


def test_chunked_quad_ce_all_ignored():
    h, q, w, c, t, b = _make_inputs(seed=9)
    t[:] = -100
    loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=64, backend="chunked", bias=b)
    assert loss.item() == 0.0
    loss.backward()
    # Gradients should be zero (or None) for all inputs
    for tensor in (h, q, w, c, b):
        if tensor.grad is not None:
            assert tensor.grad.abs().max().item() == 0.0


def test_chunked_quad_ce_empty_batch():
    h = torch.empty(0, 64, requires_grad=True)
    q = torch.empty(0, 64, requires_grad=True)
    w = torch.randn(100, 64, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.empty(0, dtype=torch.long)
    loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=64, backend="chunked")
    assert loss.item() == 0.0
    loss.backward()


# ---------------------------------------------------------------------------
# Triton function CPU fallback equivalence
# ---------------------------------------------------------------------------


def test_triton_quad_ce_cpu_fallback_matches_reference():
    h, q, w, c, t, b = _make_inputs(seed=31)
    ref = _ref_quad_ce(h, q, w, c, t, bias=b)
    ref.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(h, q, w, c, b)
    w2_detached = quad_rbf_weight_h2(w.detach(), q.dtype)
    loss = triton_quad_rbf_cross_entropy(h, q, w, t, weight_h2=w2_detached, c_det=c, bias=b)
    loss.backward()

    assert torch.allclose(loss, ref, atol=1e-4), f"loss diff {(loss - ref).abs().item()}"
    for name, got, exp in zip(("dh", "dq", "dw", "dc", "db"), (h.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-3, f"{name} max diff {diff}"


# ---------------------------------------------------------------------------
# Memory: chunked path must not materialize [N, V]
# ---------------------------------------------------------------------------


def test_chunked_quad_ce_peak_memory_scales_with_chunk_size():
    """Peak activation memory must scale with chunk_size * V, not N * V."""
    V, D = 4096, 64
    N = 8192  # N * V * 4 bytes = 128 MiB if materialized

    h = torch.randn(N, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,))

    # Warm up
    loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=512, backend="chunked")
    loss.backward()

    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Track max tensor size via a monkey-patched torch.empty / F.linear spy.
    # Simpler: verify that no intermediate tensor exceeds chunk_size * V elements.
    max_elems = [0]
    orig_linear = F.linear

    def spy_linear(input, weight, bias=None):
        out = orig_linear(input, weight, bias)
        max_elems[0] = max(max_elems[0], out.numel())
        return out

    import losses as losses_mod
    original_f_linear = losses_mod.F.linear
    losses_mod.F.linear = spy_linear
    try:
        _zero_grads(h, q, w, c)
        loss = chunked_quad_rbf_cross_entropy(h, q, w, t, c_det=c, chunk_size=512, backend="chunked")
        loss.backward()
    finally:
        losses_mod.F.linear = original_f_linear

    # The largest linear output should be at most chunk_size * V (plus the [V, D] w2 matmul)
    chunk_elems = 512 * V
    assert max_elems[0] <= chunk_elems * 2, (
        f"materialized tensor with {max_elems[0]} elements exceeds 2 * chunk_size * V = {chunk_elems * 2}"
    )
    # And critically, much smaller than N * V
    assert max_elems[0] < N * V // 4, (
        f"materialized tensor with {max_elems[0]} elements is too close to N * V = {N * V}"
    )


# ---------------------------------------------------------------------------
# torch.compile compatibility
# ---------------------------------------------------------------------------


def test_chunked_quad_ce_torch_compile():
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile not available")
    h, q, w, c, t, b = _make_inputs(seed=77, N=128)

    def fn(h, q, w, c, t, b):
        return chunked_quad_rbf_cross_entropy(
            h, q, w, t, c_det=c, chunk_size=32, backend="chunked", bias=b
        )

    eager_loss = fn(h, q, w, c, t, b)
    eager_loss.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(h, q, w, c, b)
    compiled_fn = torch.compile(fn, backend="eager")  # eager backend: tests tracing, not codegen
    comp_loss = compiled_fn(h, q, w, c, t, b)
    comp_loss.backward()

    assert torch.allclose(eager_loss, comp_loss, atol=1e-5)
    for got, exp in zip((h.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None
        assert (got - exp).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# KD loss equivalence with quad term
# ---------------------------------------------------------------------------


def test_chunked_topk_kd_loss_quad_equivalence():
    from losses import _kd_chunk_loss

    torch.manual_seed(0)
    V, D, N, K = 500, 32, 128, 16
    h = torch.randn(N, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,))
    t[5] = -100

    with torch.no_grad():
        teacher_logits = torch.randn(N, V)
        topk_logits, topk_idx = teacher_logits.topk(K, dim=-1)

    # Reference: single full-chunk _kd_chunk_loss with quad params
    w2 = quad_rbf_weight_h2(w, torch.float32)
    kl_sum, ce_sum, _ = _kd_chunk_loss(
        h, w, topk_idx, topk_logits, t, 1.0, 0.7, -100,
        None, False, None, "forward", 0.5, None,
        q, w2, c,
    )
    valid = (t != -100).sum().float().clamp(min=1.0)
    ref_kl = kl_sum / valid
    ref_ce = ce_sum / valid
    ref_total = 0.7 * ref_kl + 0.3 * ref_ce
    ref_total.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone())

    _zero_grads(h, q, w, c)
    total, kl, ce = chunked_topk_kd_loss(
        h, w, topk_idx, topk_logits, targets=t,
        temperature=1.0, alpha=0.7, chunk_size=32,
        backend="chunked", tail_bucket=False,
        quad_emb=q, weight_h2=None, c_det=c,
    )
    total.backward()

    assert torch.allclose(total, ref_total, atol=1e-4), f"loss diff {(total - ref_total).abs().item()}"
    for name, got, exp in zip(("dh", "dq", "dw", "dc"), (h.grad, q.grad, w.grad, c.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-3, f"{name} max diff {diff}"


def test_chunked_topk_kd_loss_quad_gradients_flow_to_q_and_c():
    """Quad params must receive gradients in the KD path (regression test for the silent drop)."""
    torch.manual_seed(1)
    V, D, N, K = 500, 32, 64, 8
    h = torch.randn(N, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,))

    with torch.no_grad():
        teacher_logits = torch.randn(N, V)
        topk_logits, topk_idx = teacher_logits.topk(K, dim=-1)

    total, _, _ = chunked_topk_kd_loss(
        h, w, topk_idx, topk_logits, targets=t,
        temperature=1.0, alpha=0.7, chunk_size=16,
        backend="chunked",
        quad_emb=q, weight_h2=None, c_det=c,
    )
    total.backward()
    assert q.grad is not None and q.grad.abs().max().item() > 0, "q.grad is None or zero — quad term dropped!"
    assert c.grad is not None and c.grad.abs().item() > 0, "c.grad is None or zero — quad term dropped!"


def test_chunked_topk_kd_loss_without_quad_unchanged():
    """Without quad params, behavior must be identical to before."""
    torch.manual_seed(2)
    V, D, N, K = 500, 32, 64, 8
    h = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    t = torch.randint(0, V, (N,))

    with torch.no_grad():
        teacher_logits = torch.randn(N, V)
        topk_logits, topk_idx = teacher_logits.topk(K, dim=-1)

    total1, kl1, ce1 = chunked_topk_kd_loss(
        h, w, topk_idx, topk_logits, targets=t,
        temperature=1.0, alpha=0.7, chunk_size=16, backend="chunked",
    )
    total2, kl2, ce2 = chunked_topk_kd_loss(
        h, w, topk_idx, topk_logits, targets=t,
        temperature=1.0, alpha=0.7, chunk_size=16, backend="chunked",
        quad_emb=None, weight_h2=None, c_det=None,
    )
    assert torch.allclose(total1, total2)
    assert torch.allclose(kl1, kl2)
    assert torch.allclose(ce1, ce2)


# ---------------------------------------------------------------------------
# Model-level integration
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


def test_model_quad_ce_matches_reference_logits_path():
    """LoopedTransformer quad CE via new fused path must match materialized-logits CE."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.eval()

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    with torch.no_grad():
        # Path A: return_logits=True -> materializes full logits -> _ce_loss
        out_logits = model(x, targets=y, return_logits=True, deep_supervision="final_only")
        # Path B: return_logits=False -> chunked quad CE (new fused path)
        out_chunk = model(x, targets=y, return_logits=False, deep_supervision="final_only")

    assert out_logits.final_loss is not None
    assert out_chunk.final_loss is not None
    diff = (out_logits.final_loss - out_chunk.final_loss).abs().item()
    assert diff < 1e-3, f"model quad CE path mismatch: {diff}"


def test_model_quad_grads_flow_to_emb_proj_quad_and_c_det():
    """emb_proj_quad and quad_c_det must receive gradients through the new fused CE path."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.train()

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    out = model(x, targets=y, return_logits=False)
    assert out.loss is not None
    out.loss.backward()

    assert model.emb_proj_quad is not None
    # Pass 2B: emb_proj_quad is a slice view of the fused emb_proj_out_quad parameter;
    # grads flow to the quad rows of the fused weight.
    fused_w = model.emb_proj_out_quad.weight
    assert fused_w.grad is not None
    quad_grad = fused_w.grad[model.cfg.d_emb :]
    assert quad_grad.abs().max().item() > 0
    assert model.quad_c_det is not None
    assert model.quad_c_det.grad is not None
    assert model.quad_c_det.grad.abs().item() > 0


def test_model_exit_quad_hiddens_exported():
    """ModelOutput.exit_quad_hiddens / final_quad_hidden must be populated for quad models."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.eval()

    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        out = model(x, return_exit_hiddens=True, return_final_hidden=True)

    assert out.exit_hiddens is not None
    assert out.exit_quad_hiddens is not None
    assert len(out.exit_quad_hiddens) == len(out.exit_hiddens)
    assert out.final_quad_hidden is not None
    assert out.final_quad_hidden.shape == out.final_hidden.shape


def test_model_non_quad_no_quad_hiddens():
    """Non-quad models must not export quad hiddens."""
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg(use_quad_rbf_head=False)
    model = LoopedTransformer(cfg)
    model.eval()

    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        out = model(x, return_exit_hiddens=True, return_final_hidden=True)

    assert out.exit_quad_hiddens is None
    assert out.final_quad_hidden is None


def test_quad_weight_h2_cache_invalidation():
    """The _quad_weight_h2 cache must invalidate when tok_emb.weight changes.

    Cache is only active under no_grad (inference). During training (grad enabled,
    weight requires_grad) the cache is bypassed because the cached tensor would
    retain its autograd graph, causing 'backward through the graph a second time'
    on the next micro-step when grad_accum > 1.
    """
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)

    # --- inference mode (no_grad): cache is active ---
    with torch.no_grad():
        w2_a = model._quad_weight_h2(torch.float32)
        w2_b = model._quad_weight_h2(torch.float32)
        assert w2_a is w2_b  # cache hit

        # Simulate optimizer step (in-place update bumps _version)
        model.tok_emb.weight.add_(0.01)
        w2_c = model._quad_weight_h2(torch.float32)
        assert w2_c is not w2_a  # cache miss after update
        # Verify correctness
        expected = quad_rbf_weight_h2(model.tok_emb.weight, torch.float32)
        assert torch.allclose(w2_c, expected)

    # --- training mode (grad enabled): cache is bypassed ---
    w2_d = model._quad_weight_h2(torch.float32)
    w2_e = model._quad_weight_h2(torch.float32)
    assert w2_d is not w2_e  # no cache hit during training
    assert torch.allclose(w2_d, w2_e)  # but values are identical


# ---------------------------------------------------------------------------
# On-the-fly W2 (no [V, D] W2 tensor streamed) + dual-exit quad-RBF CE
# ---------------------------------------------------------------------------


def _make_dual_inputs(V=1000, D=64, N=257, dtype=torch.float32, seed=0, with_bias=True, with_ignore=True):
    g = torch.Generator().manual_seed(seed)
    ha = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    qa = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    hb = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    qb = torch.randn(N, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    w = torch.randn(V, D, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True)
    c = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), generator=g)
    if with_ignore:
        t[3] = -100
        t[100] = -100
        t[N - 1] = -100
    b = torch.randn(V, generator=g, dtype=torch.float32).to(dtype).requires_grad_(True) if with_bias else None
    return ha, qa, hb, qb, w, c, t, b


def test_quad_w2_mean_matches_materialized_h2():
    """The [D] column-mean vector must reproduce quad_rbf_weight_h2 exactly per tile."""
    from triton_ce import _quad_w2_mean

    g = torch.Generator().manual_seed(3)
    for dtype in (torch.float32, torch.bfloat16):
        w = torch.randn(517, 64, generator=g, dtype=torch.float32).to(dtype)
        mean = _quad_w2_mean(w, dtype, w.device)
        assert mean.shape == (64,) and mean.dtype == torch.float32
        w_mm = w if w.dtype == dtype else w.to(dtype)
        rebuilt = (w_mm.float() * w_mm.float() - mean.unsqueeze(0)).to(w_mm.dtype)
        ref = quad_rbf_weight_h2(w, dtype)
        assert torch.equal(rebuilt, ref), f"on-the-fly w2 mismatch for {dtype}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_quad_ce_onfly_w2_parity_vs_materialized(dtype):
    """Single-exit fused path (on-the-fly w2) must match the materialized reference.

    On CUDA this exercises the rewritten Triton kernels that rebuild w2 in registers
    from W + the [D] mean vector; on CPU it exercises the tiled reference fallback.
    Checks full dh, dq, dw (incl. w2 chain rule), dc, db parity.
    """
    h, q, w, c, t, b = _make_inputs(dtype=dtype, seed=11)
    ref = _ref_quad_ce(h, q, w, c, t, bias=b)
    ref.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(h, q, w, c, b)
    w2_detached = quad_rbf_weight_h2(w.detach(), q.dtype)
    loss = triton_quad_rbf_cross_entropy(h, q, w, t, weight_h2=w2_detached, c_det=c, bias=b)
    loss.backward()

    tol = 1e-4 if dtype == torch.float32 else 5e-2
    assert torch.allclose(loss.float(), ref.detach().float(), atol=tol), (
        f"loss diff {(loss.float() - ref.detach().float()).abs().item()}"
    )
    for name, got, exp in zip(("dh", "dq", "dw", "dc", "db"), (h.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got.float() - exp.float()).abs().max().item()
        scale = exp.float().abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("z_loss_weight", [0.0, 0.01])
def test_dual_quad_ce_parity_vs_two_single_exit(dtype, z_loss_weight):
    """Dual-exit quad CE must match two sequential single-exit calls exactly.

    Compares losses and all gradients (dha, dqa, dhb, dqb, dw incl. w2 chain rule,
    dc, db) between the fused dual path and two independent single-exit calls.
    """
    from triton_ce import triton_quad_rbf_dual_cross_entropy

    ha, qa, hb, qb, w, c, t, b = _make_dual_inputs(dtype=dtype, seed=21)
    w2_detached = quad_rbf_weight_h2(w.detach(), qa.dtype)

    # Reference: two sequential single-exit calls
    la = triton_quad_rbf_cross_entropy(ha, qa, w, t, weight_h2=w2_detached, c_det=c, bias=b, z_loss_weight=z_loss_weight)
    lb = triton_quad_rbf_cross_entropy(hb, qb, w, t, weight_h2=w2_detached, c_det=c, bias=b, z_loss_weight=z_loss_weight)
    (la + lb).backward()
    refs = (
        ha.grad.clone(), qa.grad.clone(), hb.grad.clone(), qb.grad.clone(),
        w.grad.clone(), c.grad.clone(), b.grad.clone() if b is not None else None,
    )
    ref_la, ref_lb = la.detach().clone(), lb.detach().clone()

    _zero_grads(ha, qa, hb, qb, w, c, b)
    da, db_ = triton_quad_rbf_dual_cross_entropy(
        ha, qa, hb, qb, w, t, weight_h2=w2_detached, c_det=c, bias=b, z_loss_weight=z_loss_weight
    )
    (da + db_).backward()

    tol = 1e-4 if dtype == torch.float32 else 5e-2
    assert torch.allclose(da.float(), ref_la.float(), atol=tol), f"loss_a diff {(da.float() - ref_la.float()).abs().item()}"
    assert torch.allclose(db_.float(), ref_lb.float(), atol=tol), f"loss_b diff {(db_.float() - ref_lb.float()).abs().item()}"
    for name, got, exp in zip(
        ("dha", "dqa", "dhb", "dqb", "dw", "dc", "db"),
        (ha.grad, qa.grad, hb.grad, qb.grad, w.grad, c.grad, b.grad),
        refs,
    ):
        if exp is None:
            continue
        assert got is not None, f"{name} grad is None"
        diff = (got.float() - exp.float()).abs().max().item()
        scale = exp.float().abs().max().item() + 1e-6
        assert diff / max(scale, 1.0) < tol, f"{name} rel diff {diff / max(scale, 1.0)}"


def test_dual_quad_ce_losses_impl_parity():
    """losses.dual_quad_rbf_cross_entropy must match two chunked_quad_rbf_cross_entropy calls."""
    from losses import dual_quad_rbf_cross_entropy

    ha, qa, hb, qb, w, c, t, b = _make_dual_inputs(seed=33)
    w2_detached = quad_rbf_weight_h2(w.detach(), qa.dtype)

    la = chunked_quad_rbf_cross_entropy(ha, qa, w, t, weight_h2=w2_detached, c_det=c, chunk_size=64, backend="chunked", bias=b)
    lb = chunked_quad_rbf_cross_entropy(hb, qb, w, t, weight_h2=w2_detached, c_det=c, chunk_size=64, backend="chunked", bias=b)
    (la + lb).backward()
    refs = (ha.grad.clone(), qa.grad.clone(), hb.grad.clone(), qb.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())
    ref_la, ref_lb = la.detach().clone(), lb.detach().clone()

    _zero_grads(ha, qa, hb, qb, w, c, b)
    da, db_ = dual_quad_rbf_cross_entropy(
        ha, qa, hb, qb, w, t, weight_h2=w2_detached, c_det=c,
        chunk_size=64, backend="chunked", bias=b,
    )
    (da + db_).backward()

    assert torch.allclose(da, ref_la, atol=1e-5)
    assert torch.allclose(db_, ref_lb, atol=1e-5)
    for name, got, exp in zip(
        ("dha", "dqa", "dhb", "dqb", "dw", "dc", "db"),
        (ha.grad, qa.grad, hb.grad, qb.grad, w.grad, c.grad, b.grad),
        refs,
    ):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-4, f"{name} max diff {diff}"


def test_dual_quad_ce_all_ignored_and_empty():
    """Dual path must be safe for all-ignored targets and empty batches."""
    from triton_ce import triton_quad_rbf_dual_cross_entropy

    ha, qa, hb, qb, w, c, t, b = _make_dual_inputs(seed=44)
    t[:] = -100
    da, db_ = triton_quad_rbf_dual_cross_entropy(ha, qa, hb, qb, w, t, c_det=c, bias=b)
    assert da.item() == 0.0 and db_.item() == 0.0
    (da + db_).backward()
    for tensor in (ha, qa, hb, qb, w, c, b):
        if tensor.grad is not None:
            assert tensor.grad.abs().max().item() == 0.0

    ha0 = torch.empty(0, 64, requires_grad=True)
    qa0 = torch.empty(0, 64, requires_grad=True)
    hb0 = torch.empty(0, 64, requires_grad=True)
    qb0 = torch.empty(0, 64, requires_grad=True)
    w0 = torch.randn(100, 64, requires_grad=True)
    t0 = torch.empty(0, dtype=torch.long)
    da0, db0 = triton_quad_rbf_dual_cross_entropy(ha0, qa0, hb0, qb0, w0, t0, c_det=c)
    assert da0.item() == 0.0 and db0.item() == 0.0
    (da0 + db0).backward()


def test_dual_quad_ce_torch_compile():
    """The dual quad custom_op + autograd must trace cleanly through torch.compile."""
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile not available")
    from triton_ce import triton_quad_rbf_dual_cross_entropy

    ha, qa, hb, qb, w, c, t, b = _make_dual_inputs(seed=55, N=128)

    def fn(ha, qa, hb, qb, w, c, t, b):
        w2 = quad_rbf_weight_h2(w, qa.dtype)
        da, db_ = triton_quad_rbf_dual_cross_entropy(ha, qa, hb, qb, w, t, weight_h2=w2, c_det=c, bias=b)
        return da + db_

    eager = fn(ha, qa, hb, qb, w, c, t, b)
    eager.backward()
    refs = (ha.grad.clone(), qa.grad.clone(), hb.grad.clone(), qb.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(ha, qa, hb, qb, w, c, b)
    compiled = torch.compile(fn, backend="eager")
    comp = compiled(ha, qa, hb, qb, w, c, t, b)
    comp.backward()

    assert torch.allclose(eager, comp, atol=1e-5)
    for got, exp in zip((ha.grad, qa.grad, hb.grad, qb.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None
        assert (got - exp).abs().max().item() < 1e-4


def test_model_quad_dual_exit_parity():
    """LoopedTransformer v4 end-to-end: dual-exit pairing must not change losses/grads.

    Compares the model forward+backward with the quad dual-exit path enabled against
    the same model where pending exits are forced through the single-exit loop
    (monkeypatched dual_quad_rbf_cross_entropy -> two single calls).

    The model applies engram dropout in train mode, so the RNG state is reseeded
    before each forward to make the two paths see identical dropout masks.
    """
    from model import LoopedTransformer
    import model as model_mod

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.train()

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    # Path A: dual-exit pairing active (default after this change)
    torch.manual_seed(1234)
    out_a = model(x, targets=y, return_logits=False)
    assert out_a.loss is not None
    out_a.loss.backward()
    grads_a = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    loss_a = out_a.loss.detach().clone()
    model.zero_grad(set_to_none=True)

    # Path B: force single-exit loop for quad (pre-change behavior)
    from losses import chunked_quad_rbf_cross_entropy as single_quad

    def forced_single(h_a, q_a, h_b, q_b, weight, targets, **kw):
        la = single_quad(h_a, q_a, weight, targets, **kw)
        lb = single_quad(h_b, q_b, weight, targets, **kw)
        return la, lb

    orig = model_mod.dual_quad_rbf_cross_entropy
    model_mod.dual_quad_rbf_cross_entropy = forced_single
    try:
        torch.manual_seed(1234)
        out_b = model(x, targets=y, return_logits=False)
        assert out_b.loss is not None
        out_b.loss.backward()
    finally:
        model_mod.dual_quad_rbf_cross_entropy = orig

    assert torch.allclose(loss_a, out_b.loss.detach(), atol=1e-5), (
        f"model loss mismatch: {(loss_a - out_b.loss.detach()).abs().item()}"
    )
    grads_b = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    assert set(grads_a) == set(grads_b), "parameter grad sets differ"
    for n in grads_a:
        diff = (grads_a[n] - grads_b[n]).abs().max().item()
        scale = grads_b[n].abs().max().item() + 1e-6
        assert diff / max(scale, 1e-6) < 1e-3, f"param {n} rel grad diff {diff / max(scale, 1e-6)}"


def test_model_quad_dual_exit_torch_compile():
    """The v4 model with quad dual-exit CE must trace through torch.compile."""
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile not available")
    from model import LoopedTransformer

    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    model.train()

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    def fn(x, y):
        return model(x, targets=y, return_logits=False).loss

    torch.manual_seed(1234)
    eager = fn(x, y)
    eager.backward()
    ref = model.tok_emb.weight.grad.clone()
    model.zero_grad(set_to_none=True)

    compiled = torch.compile(fn, backend="eager")
    torch.manual_seed(1234)
    comp = compiled(x, y)
    comp.backward()

    assert torch.allclose(eager, comp, atol=1e-5)
    assert model.tok_emb.weight.grad is not None
    diff = (model.tok_emb.weight.grad - ref).abs().max().item()
    scale = ref.abs().max().item() + 1e-6
    assert diff / max(scale, 1e-6) < 1e-3, f"compiled tok_emb grad rel diff {diff / max(scale, 1e-6)}"


# ---------------------------------------------------------------------------
# Step 2A regression tests: analytic colsum identity, cast-parity w2_mean,
# weight_h2=None path, non-clobber guard semantics, SMEM estimator gates.
# ---------------------------------------------------------------------------


def _ref_quad_ce_full(h, q, w, c_det, t, bias=None, z_loss_weight=0.0, ignore_index=-100):
    """Reference quad CE that also returns per-token lse and the valid mask."""
    w2 = quad_rbf_weight_h2(w, q.dtype)
    logits = F.linear(h, w, bias).float() + c_det.float() * F.linear(q, w2).float()
    valid = (t != ignore_index) & (t >= 0) & (t < w.shape[0])
    lse = torch.logsumexp(logits, dim=-1)
    loss = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="mean")
    if z_loss_weight > 0.0:
        loss = loss + z_loss_weight * ((lse * lse) * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
    return loss, logits, lse, valid


@pytest.mark.parametrize("z_w", [0.0, 1e-4, 0.01])
def test_analytic_colsum_identity_vs_autograd(z_w):
    """colsum[d] = sum_v g_w2[v, d] must equal the analytic form

        scale * c_det * 2*z_w*ln2 * sum_{n valid} lse_2[n] * q[n, d]

    (sum_v p[n, v] == 1 for valid n). At z_w == 0 the true colsum is fp noise only
    and the analytic form is exactly 0; at z_w > 0 it must match autograd.
    """
    h, q, w, c, t, b = _make_inputs(V=101, D=16, N=137, seed=5, with_bias=False)
    h = h.detach().requires_grad_(True)
    q = q.detach().requires_grad_(True)
    w = w.detach().requires_grad_(True)
    c = c.detach().requires_grad_(True)

    # g_w2 via a graph where w2 is a leaf.
    w2_leaf = quad_rbf_weight_h2(w.detach(), torch.float32).requires_grad_(True)
    logits = F.linear(h.detach(), w.detach()).float() + c.detach() * F.linear(q.detach(), w2_leaf).float()
    valid = (t != -100) & (t >= 0) & (t < w.shape[0])
    lse = torch.logsumexp(logits, dim=-1)
    loss = F.cross_entropy(logits, t, ignore_index=-100, reduction="mean")
    if z_w > 0.0:
        loss = loss + z_w * ((lse * lse) * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
    g_w2 = torch.autograd.grad(loss, w2_leaf)[0]
    colsum_autograd = g_w2.sum(dim=0)

    denom = valid.float().sum().clamp(min=1.0)
    scale = 1.0 / denom  # grad_output == 1 for the mean loss
    ln2 = 0.6931471805599453
    lse_2 = lse.detach() / ln2
    lse_m = torch.where(valid, lse_2, torch.zeros_like(lse_2))
    colsum_analytic = (
        scale * c.detach() * (2.0 * z_w * ln2) * (q.detach() * lse_m.unsqueeze(-1)).sum(dim=0)
    )

    diff = (colsum_autograd - colsum_analytic).abs().max().item()
    mag = colsum_autograd.abs().max().item()
    if z_w == 0.0:
        # analytically exactly 0; autograd shows only fp cancellation noise
        assert colsum_analytic.abs().max().item() == 0.0
        assert mag < 1e-6, f"z_w=0 colsum should be fp noise, got {mag}"
    else:
        assert diff < 1e-6 * max(1.0, mag), f"colsum identity diff {diff} (mag {mag})"


@pytest.mark.parametrize("cast_dtype", [torch.bfloat16, torch.float16])
def test_w2_mean_fp32_master_cast_parity(cast_dtype):
    """With an fp32 master weight cast to bf16/fp16, _quad_w2_mean must be computed
    from the CAST weight (the same precision the kernels square in registers), so the
    on-the-fly w2 tiles are internally consistent (zero column mean up to cast
    rounding) instead of carrying a systematic mean_master - mean_cast offset.
    """
    from triton_ce import _quad_w2_mean

    g = torch.Generator().manual_seed(9)
    w_master = torch.randn(513, 32, generator=g, dtype=torch.float32)
    mm_dtype = cast_dtype
    w_mm = w_master.to(mm_dtype)

    mean = _quad_w2_mean(w_master, mm_dtype, w_master.device)
    # must equal the mean of the CAST weight's squares, exactly
    expected = (w_mm.float() * w_mm.float()).mean(dim=0)
    assert torch.equal(mean, expected), "w2_mean must be computed from the cast weight"

    # internal consistency: rebuilt w2 tiles have ~zero column mean
    rebuilt = (w_mm.float() * w_mm.float() - mean.unsqueeze(0)).to(mm_dtype)
    col_mean = rebuilt.float().mean(dim=0).abs().max().item()
    # bf16/fp16 rounding of w^2 gives per-element error ~1e-3 relative; the column
    # mean of the rounding noise averages down over V=513 rows.
    assert col_mean < 5e-3, f"rebuilt w2 column mean {col_mean} too large (systematic offset)"

    # the old (buggy) behavior computed the mean from the fp32 master; verify the
    # two actually differ for this input so the test is meaningful
    mean_master = (w_master * w_master).mean(dim=0)
    assert not torch.allclose(mean, mean_master, atol=0.0, rtol=0.0) or torch.equal(
        w_master, w_mm.float()
    ), "test input does not distinguish master vs cast means"


@pytest.mark.parametrize("z_loss_weight", [0.0, 0.01])
def test_triton_quad_ce_weight_h2_none_path(z_loss_weight):
    """weight_h2=None must not materialize a [V, D] tensor in the entry point and must
    match the materialized reference (loss + all grads) on the CPU fallback path.
    """
    h, q, w, c, t, b = _make_inputs(V=257, D=32, N=165, seed=13, dtype=torch.float32)
    ref = _ref_quad_ce(h, q, w, c, t, bias=b, z_loss_weight=z_loss_weight)
    ref.backward()
    refs = (h.grad.clone(), q.grad.clone(), w.grad.clone(), c.grad.clone(), b.grad.clone())

    _zero_grads(h, q, w, c, b)
    loss = triton_quad_rbf_cross_entropy(
        h, q, w, t, weight_h2=None, c_det=c, bias=b, z_loss_weight=z_loss_weight
    )
    loss.backward()

    assert torch.allclose(loss, ref.detach(), atol=1e-5), f"loss diff {(loss - ref).abs().item()}"
    for name, got, exp in zip(("dh", "dq", "dw", "dc", "db"), (h.grad, q.grad, w.grad, c.grad, b.grad), refs):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-4, f"{name} max diff {diff}"


def test_dual_quad_ce_weight_h2_none_path():
    """Dual-exit entry with weight_h2=None matches two single-exit calls."""
    from triton_ce import triton_quad_rbf_dual_cross_entropy

    g = torch.Generator().manual_seed(17)
    N, V, D = 33, 129, 16
    ha = torch.randn(N, D, generator=g, requires_grad=True)
    qa = torch.randn(N, D, generator=g, requires_grad=True)
    hb = torch.randn(N, D, generator=g, requires_grad=True)
    qb = torch.randn(N, D, generator=g, requires_grad=True)
    w = torch.randn(V, D, generator=g, requires_grad=True)
    c = torch.tensor(0.05, requires_grad=True)
    t = torch.randint(0, V, (N,), generator=g)
    t[0] = -100

    la, lb = triton_quad_rbf_dual_cross_entropy(ha, qa, hb, qb, w, t, weight_h2=None, c_det=c)
    (la + lb).backward()
    grads = (ha.grad.clone(), qa.grad.clone(), hb.grad.clone(), qb.grad.clone(), w.grad.clone(), c.grad.clone())

    for tensor in (ha, qa, hb, qb, w, c):
        tensor.grad = None
    la2 = triton_quad_rbf_cross_entropy(ha, qa, w, t, weight_h2=None, c_det=c)
    lb2 = triton_quad_rbf_cross_entropy(hb, qb, w, t, weight_h2=None, c_det=c)
    (la2 + lb2).backward()

    assert torch.allclose(la, la2, atol=1e-5) and torch.allclose(lb, lb2, atol=1e-5)
    for name, got, exp in zip(
        ("dha", "dqa", "dhb", "dqb", "dw", "dc"),
        (ha.grad, qa.grad, hb.grad, qb.grad, w.grad, c.grad),
        grads,
    ):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-4, f"{name} max diff {diff}"


def test_dual_quad_ce_partial_grads_no_clobber():
    """When only some inputs require grad (needs_dh_a=False, needs_dq_a=True, ...),
    the backward must not clobber the frozen inputs' storage and must produce the
    same grads as the all-grad run. On CPU this exercises the reference fallback and
    the autograd wrapper's needs_* plumbing; the Triton dx kernel guards
    (NEEDS_DHA/DQA/DHB/DQB) mirror the same contract on CUDA.
    """
    from triton_ce import triton_quad_rbf_dual_cross_entropy

    g = torch.Generator().manual_seed(19)
    N, V, D = 21, 97, 16
    ha = torch.randn(N, D, generator=g)
    qa = torch.randn(N, D, generator=g)
    hb = torch.randn(N, D, generator=g)
    qb = torch.randn(N, D, generator=g)
    w = torch.randn(V, D, generator=g)
    c = torch.tensor(0.05)
    t = torch.randint(0, V, (N,), generator=g)

    # full-grad reference
    ha1, qa1, hb1, qb1, w1, c1 = (x.clone().requires_grad_(True) for x in (ha, qa, hb, qb, w, c))
    la, lb = triton_quad_rbf_dual_cross_entropy(ha1, qa1, hb1, qb1, w1, t, c_det=c1)
    (la + lb).backward()
    ref = (qa1.grad.clone(), qb1.grad.clone(), w1.grad.clone())

    # partial: only q_a, q_b, w require grad (needs_dh_a=needs_dh_b=False)
    ha2 = ha.clone()  # frozen
    qa2 = qa.clone().requires_grad_(True)
    hb2 = hb.clone()  # frozen
    qb2 = qb.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    ha2_snapshot = ha2.clone()
    hb2_snapshot = hb2.clone()
    la, lb = triton_quad_rbf_dual_cross_entropy(ha2, qa2, hb2, qb2, w2, t, c_det=c)
    (la + lb).backward()

    assert torch.equal(ha2, ha2_snapshot), "frozen h_a storage was clobbered"
    assert torch.equal(hb2, hb2_snapshot), "frozen h_b storage was clobbered"
    assert ha2.grad is None and hb2.grad is None
    for name, got, exp in zip(("dqa", "dqb", "dw"), (qa2.grad, qb2.grad, w2.grad), ref):
        assert got is not None, f"{name} grad is None"
        diff = (got - exp).abs().max().item()
        assert diff < 1e-4, f"{name} max diff {diff}"


def test_smem_estimator_dual_quad_dw_counts_four_streams():
    """The sm_120 SMEM estimator must count FOUR streamed [BLOCK_N, D] tiles for the
    dual quad dw kernel (ha, qa, hb, qb), so configs over 101,376 B are pruned.
    """
    from triton_ce import _estimate_ce_smem_bytes, _SM120_MAX_SMEM_BYTES

    d_pad, elem = 64, 2
    # dual quad dw: static BLOCK_V rows + 4*BLOCK_N stream rows per stage
    est = _estimate_ce_smem_bytes(128, 64, d_pad, 2, elem, is_dw=True, is_dual=True, is_quad=True)
    expected = (64 + 4 * 128 * 2) * d_pad * elem
    assert est == expected, f"dual quad dw estimate {est} != {expected}"

    # a config that fits under the old 2-stream accounting must now exceed the cap
    big = _estimate_ce_smem_bytes(256, 256, d_pad, 4, elem, is_dw=True, is_dual=True, is_quad=True)
    assert big > _SM120_MAX_SMEM_BYTES, "large dual quad dw config must exceed the sm_120 cap"

    # single-exit quad dw counts 2 streams (h, q); linear dual dw counts 2 (ha, hb)
    single_quad = _estimate_ce_smem_bytes(128, 64, d_pad, 2, elem, is_dw=True, is_dual=False, is_quad=True)
    assert single_quad == (64 + 2 * 128 * 2) * d_pad * elem
    dual_linear = _estimate_ce_smem_bytes(128, 64, d_pad, 2, elem, is_dw=True, is_dual=True, is_quad=False)
    assert dual_linear == (64 + 2 * 128 * 2) * d_pad * elem


def test_even_divisible_gate_matches_config_tiles():
    """EVEN_V/EVEN_N must be true exactly when the size is divisible by every tile
    value in the kernel's autotune config list (not the old hardcoded % 256).
    """
    from triton_ce import _even_divisible

    tiles = [16, 32, 64, 128, 256]
    assert _even_divisible(256, tiles)
    assert _even_divisible(512, tiles)
    assert _even_divisible(96, [16, 32]) and not _even_divisible(96, tiles)
    # the old gate said True for 768 (% 256 == 0) but 768 % 256 == 0 while a
    # hypothetical 320-tile config would break; with real tiles 768 is fine, but
    # 256*3=768 is divisible by all real tiles, so use a case the old gate got wrong:
    # V=384: old gate False (384 % 256 != 0) though 384 is divisible by 16/32/64/128.
    assert _even_divisible(384, [16, 32, 64, 128]) and not _even_divisible(384, tiles)
    assert not _even_divisible(100, tiles)
    assert _even_divisible(0, tiles)  # degenerate but harmless (N==0 early-returns)
