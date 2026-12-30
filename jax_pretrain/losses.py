"""Memory-efficient chunked linear cross-entropy + multi-exit deep supervision (pure JAX).

Avoids materializing full ``[B*T, vocab_size]`` logits during training (critical for
248,320 vocab). Uses ``jax.lax.scan`` over token chunks with ``jax.checkpoint``
(remat) around each chunk body so ``[chunk, V]`` logits are never stored in HBM.

Matches ``losses.py`` ``_ChunkedLinearCEFunction`` exact CE + z-loss formula with
``ignore_index=-100``.
"""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp

from config import ModelConfig
from jax_pretrain.model import _quad_rbf_w_h2, forward_exits


def chunked_linear_cross_entropy_jax(
    h_emb: jax.Array,
    tok_emb_weight: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Exact chunked linear projection + cross-entropy (with optional z-loss).

    When ``h_emb`` is 3D ``(B, T, d_emb)`` and ``targets`` is 2D ``(B, T)``, keeps
    the batch axis ``B`` OUTSIDE ``jax.lax.scan`` (sharded ``P("data")`` across
    devices with ZERO ``all-gather`` of ``h_emb`` / ``targets``!) and scans only
    along the sequence axis ``T`` in chunks of ``t_chunk = min(T, max(1, cs // B))``.
    This preserves the global token budget per chunk (``B * t_chunk <= chunk_size``)
    while reducing per-chip HBM and FLOPs by the device count.

    2D ``(N, d_emb)`` / 1D ``(N,)`` inputs are also supported by viewing them as
    ``B = 1, T = N``. Uses ``jax.checkpoint`` around each chunk body so
    ``[B, t_chunk, V]`` logits are never stored in HBM across chunks.

    Args:
        h_emb: ``(B, T, d_emb)`` (or ``(..., d_emb)``) pre-projection embeddings.
        tok_emb_weight: ``(V, d_emb)`` tied vocabulary projection weight.
        targets: ``(B, T)`` (or ``(...)``) target token IDs matching ``h_emb[:-1]``.
        vocab_bias: Optional ``(V,)`` vocabulary bias.
        chunk_size: Global tokens per chunk across the batch.
        ignore_index: Target index to ignore.
        z_loss_weight: Coefficient for ``z_loss_weight * lse^2`` per valid token.
        compute_dtype: Matmul input dtype (bf16 on TPU, fp32 for parity).

    Returns:
        Scalar mean loss over non-ignored tokens, in FP32.
    """
    cs = max(1, int(chunk_size))
    z_w = float(z_loss_weight)

    if h_emb.ndim == 3 and targets.ndim == 2:
        B, T, D = h_emb.shape
        if targets.shape != (B, T):
            raise ValueError(
                f"targets shape {targets.shape} does not match h_emb batch/seq {(B, T)}"
            )
        x = h_emb
        t = targets
    else:
        D = h_emb.shape[-1]
        x = h_emb.reshape(1, -1, D)
        t = targets.reshape(1, -1)
        B, T, _ = x.shape
        if t.shape != (B, T):
            raise ValueError(
                f"targets size {t.size} does not match h_emb token count {B * T}"
            )

    if B == 0 or T == 0:
        return jnp.zeros((), dtype=jnp.float32)

    # Chunk along sequence axis T so batch axis B stays intact (and P("data")-sharded).
    t_chunk = min(T, max(1, cs // max(1, B)))
    n_chunks = (T + t_chunk - 1) // t_chunk
    t_padded = n_chunks * t_chunk
    if t_padded > T:
        x = jnp.pad(x, ((0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    # Axis 0 is n_chunks (scanned); axis 1 is B (remains sharded P("data")).
    x_chunks = jnp.swapaxes(x.reshape(B, n_chunks, t_chunk, D), 0, 1)
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_chunk), 0, 1)

    w = tok_emb_weight  # (V, D) FP32 master
    vocab_size = w.shape[0]
    b = vocab_bias
    mm_dtype = compute_dtype

    def chunk_loss_fn(x_c: jax.Array, t_c: jax.Array) -> jax.Array:
        # x_c: (B, t_chunk, D), t_c: (B, t_chunk); B stays P("data")-sharded.
        logits = jnp.einsum(
            "btd,vd->btv",
            x_c.astype(mm_dtype),
            w.astype(mm_dtype),
            preferred_element_type=jnp.float32,
        )  # (B, t_chunk, V) FP32
        if b is not None:
            logits = logits + b.astype(jnp.float32)
        lse = jax.scipy.special.logsumexp(logits, axis=-1)  # (B, t_chunk)
        valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < vocab_size)
        mask = valid.astype(jnp.float32)
        safe_t = jnp.where(valid, t_c, 0)
        target_logit = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
        ce = (lse - target_logit) * mask
        # Reduce over sequence chunk only so carry stays (B,) P("data")-sharded
        # (zero cross-device collectives inside the scan loop).
        loss_per_b = jnp.sum(ce, axis=1)
        if z_w != 0.0:
            loss_per_b = loss_per_b + jnp.sum(z_w * (lse**2) * mask, axis=1)
        return loss_per_b

    chunk_loss_ckpt = jax.checkpoint(chunk_loss_fn)

    def scan_body(carry: jax.Array, inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        x_c, t_c = inputs
        return carry + chunk_loss_ckpt(x_c, t_c), None

    init_carry = jnp.zeros_like(t[:, 0], dtype=jnp.float32)
    total_loss_per_b, _ = jax.lax.scan(scan_body, init_carry, (x_chunks, t_chunks))

    total_loss = jnp.sum(total_loss_per_b)
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return total_loss / jnp.maximum(valid_count, 1.0)


def chunked_quad_rbf_cross_entropy_jax(
    h_emb: jax.Array,
    q_emb: jax.Array,
    tok_emb_weight: jax.Array,
    quad_c_det: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    w_h2: Optional[jax.Array] = None,
) -> jax.Array:
    """Memory-safe chunked CE for the Signed Hermite-2 Quad-RBF head.

    Per chunk: ``logits = linear(h, W, b) + c_det * linear(q, w_h2)`` where
    ``w_h2 = W^2 - mean_over_vocab(W^2)`` (FP32), matching
    ``LoopedTransformer._chunked_quad_rbf_ce`` in model.py. Same chunking /
    sharding strategy as ``chunked_linear_cross_entropy_jax``.
    """
    cs = max(1, int(chunk_size))
    z_w = float(z_loss_weight)

    if h_emb.ndim == 3 and targets.ndim == 2:
        B, T, D = h_emb.shape
        x = h_emb
        q = q_emb
        t = targets
    else:
        D = h_emb.shape[-1]
        x = h_emb.reshape(1, -1, D)
        q = q_emb.reshape(1, -1, q_emb.shape[-1])
        t = targets.reshape(1, -1)
        B, T, _ = x.shape

    if B == 0 or T == 0:
        return jnp.zeros((), dtype=jnp.float32)

    t_chunk = min(T, max(1, cs // max(1, B)))
    n_chunks = (T + t_chunk - 1) // t_chunk
    t_padded = n_chunks * t_chunk
    if t_padded > T:
        x = jnp.pad(x, ((0, 0), (0, t_padded - T), (0, 0)))
        q = jnp.pad(q, ((0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    x_chunks = jnp.swapaxes(x.reshape(B, n_chunks, t_chunk, D), 0, 1)
    q_chunks = jnp.swapaxes(q.reshape(B, n_chunks, t_chunk, q.shape[-1]), 0, 1)
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_chunk), 0, 1)

    w = tok_emb_weight  # (V, D) FP32 master
    vocab_size = w.shape[0]
    w_h2_eff = _quad_rbf_w_h2(w, jnp.float32) if w_h2 is None else w_h2  # (V, D) FP32
    b = vocab_bias
    # Bound c_det to [0, 1] to prevent the 68x drift observed in Stage 1 (#347).
    # Matches the PyTorch _bounded_c_det clamp. JIT-friendly, gradient-preserving.
    c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
    mm_dtype = compute_dtype

    def chunk_loss_fn(x_c: jax.Array, q_c: jax.Array, t_c: jax.Array) -> jax.Array:
        logits = jnp.einsum(
            "btd,vd->btv", x_c.astype(mm_dtype), w.astype(mm_dtype),
            preferred_element_type=jnp.float32,
        )
        if b is not None:
            logits = logits + b.astype(jnp.float32)
        quad = jnp.einsum(
            "btd,vd->btv", q_c.astype(mm_dtype), w_h2_eff.astype(mm_dtype),
            preferred_element_type=jnp.float32,
        )
        logits = logits + c_det * quad
        lse = jax.scipy.special.logsumexp(logits, axis=-1)
        valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < vocab_size)
        mask = valid.astype(jnp.float32)
        safe_t = jnp.where(valid, t_c, 0)
        target_logit = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
        ce = (lse - target_logit) * mask
        loss_per_b = jnp.sum(ce, axis=1)
        if z_w != 0.0:
            loss_per_b = loss_per_b + jnp.sum(z_w * (lse**2) * mask, axis=1)
        return loss_per_b

    chunk_loss_ckpt = jax.checkpoint(chunk_loss_fn)

    def scan_body(carry: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        x_c, q_c, t_c = inputs
        return carry + chunk_loss_ckpt(x_c, q_c, t_c), None

    init_carry = jnp.zeros_like(t[:, 0], dtype=jnp.float32)
    total_loss_per_b, _ = jax.lax.scan(scan_body, init_carry, (x_chunks, q_chunks, t_chunks))

    total_loss = jnp.sum(total_loss_per_b)
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return total_loss / jnp.maximum(valid_count, 1.0)


def compute_multi_exit_loss(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    targets: jax.Array,
    engram_indices: Optional[jax.Array] = None,
    engram_signs: Optional[jax.Array] = None,
    engram_c0: Optional[jax.Array] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = True,
    num_loops: Optional[int] = None,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    remat_core: bool = True,
    deep_supervision: str = "full",
    chunk_size: Optional[int] = None,
    use_splash_attn: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Run ``forward_exits`` and compute the weighted sum of chunked CE over exits.

    Returns ``(total_loss, {"final_loss": ..., "exit_losses": jnp.stack(...)})``.
    """
    cs = cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
    z_w = float(cfg.z_loss_weight)
    vocab_bias = params.get("vocab_bias")
    tok_emb_weight = params["tok_emb.weight"]

    exits = forward_exits(
        params,
        cfg,
        input_ids,
        engram_indices=engram_indices,
        engram_signs=engram_signs,
        engram_c0=engram_c0,
        rng_key=rng_key,
        training=training,
        num_loops=num_loops,
        compute_dtype=compute_dtype,
        remat_core=remat_core,
        deep_supervision=deep_supervision,
        use_splash_attn=use_splash_attn,
    )

    exit_h_embs = exits["exit_h_embs"]
    exit_q_embs = exits.get("exit_q_embs")
    exit_weights = exits["exit_weights"]

    use_quad = bool(getattr(cfg, "use_quad_rbf_head", False)) and exit_q_embs is not None \
        and any(q is not None for q in exit_q_embs)
    quad_w_h2 = _quad_rbf_w_h2(tok_emb_weight, jnp.float32) if use_quad else None

    # Match PyTorch LoopedTransformer.forward: exits with zero weight (e.g. r <
    # r_min_sup under v4) get no CE computed and contribute nothing to the loss.
    losses = []
    kept_weights = []
    for i, h_emb in enumerate(exit_h_embs):
        w_r = float(exit_weights[i])
        if w_r <= 0.0:
            continue
        if use_quad:
            q_emb = exit_q_embs[i]
            if q_emb is None:
                raise ValueError("Quad-RBF head enabled but an exit has no q_emb")
            loss = chunked_quad_rbf_cross_entropy_jax(
                h_emb,
                q_emb,
                tok_emb_weight,
                params["quad_c_det"],
                targets,
                vocab_bias=vocab_bias,
                chunk_size=cs,
                ignore_index=-100,
                z_loss_weight=z_w,
                compute_dtype=compute_dtype,
                w_h2=quad_w_h2,
            )
        else:
            loss = chunked_linear_cross_entropy_jax(
                h_emb,
                tok_emb_weight,
                targets,
                vocab_bias=vocab_bias,
                chunk_size=cs,
                ignore_index=-100,
                z_loss_weight=z_w,
                compute_dtype=compute_dtype,
            )
        losses.append(loss)
        kept_weights.append(w_r)

    exit_losses = jnp.stack(losses)
    weights = jnp.array(kept_weights, dtype=jnp.float32)
    total_loss = jnp.sum(weights * exit_losses)
    final_loss = losses[-1]

    return total_loss, {"final_loss": final_loss, "exit_losses": exit_losses}
