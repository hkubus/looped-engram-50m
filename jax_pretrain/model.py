"""Pure JAX functional port of LoopedTransformer / PlainTransformer (model.py).

Parameter pytree is a FLAT ``dict[str, jax.Array]`` of FP32 master weights whose
keys and shapes match PyTorch ``LoopedTransformer.state_dict()`` (or
``PlainTransformer.state_dict()``) EXACTLY — only trainable float parameters,
no integer buffers (``engram_table.canon_table`` is excluded).

Linear weights use PyTorch convention ``(out_features, in_features)`` so
``linear(x, w, b) = x @ w.T + b``. Conv1d weights are ``(dim, 1, kernel_size)``.
Embedding weights are ``(rows, dim)``.

Mixed precision: params stay FP32; matmul inputs/weights are cast to
``compute_dtype`` (bf16 on TPU, fp32 for CPU parity). Norms, RoPE,
FourierStepConditioner, gate logits, and CE/z-loss are computed in FP32.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import jax
import jax.numpy as jnp

from config import ModelConfig

# Exact offset so 0.1 + softplus(1.0 - _SOFTPLUS_TEMP_OFFSET) == 1.0 at init temp=1.0
_SOFTPLUS_TEMP_OFFSET = 1.0 - math.log(math.expm1(0.9))

_FOURIER_N_FREQS = 32


# ---------------------------------------------------------------------------
# Primitive ops (all match PyTorch non-fused reference path bit-for-bit in FP32)
# ---------------------------------------------------------------------------


def _linear(x: jax.Array, w: jax.Array, b: Optional[jax.Array], dtype: jnp.dtype) -> jax.Array:
    """``x @ w.T + b`` with PyTorch ``nn.Linear`` weight layout ``(out, in)``."""
    out = x.astype(dtype) @ w.astype(dtype).T
    if b is not None:
        out = out + b.astype(dtype)
    return out


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float, scale: Optional[jax.Array] = None) -> jax.Array:
    """RMSNorm computed in FP32, cast back to ``x.dtype``. Optional per-channel ``scale``
    multiplies the weight (matches ``RMSNorm.effective_weight``)."""
    w = weight if scale is None else weight * scale
    x_f = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * rstd * w.astype(jnp.float32)).astype(x.dtype)


def _per_head_rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """PerHeadRMSNorm: ``x`` is ``(B, T, H, D)``, ``weight`` is ``(H, D)``. FP32 compute."""
    x_f = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * rstd * weight.astype(jnp.float32)).astype(x.dtype)


def _apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Interleaved-pair RoPE. ``x``: ``(B, T, H, D)``, ``cos``/``sin``: ``(1, T, 1, D//2)``.

    Computed in FP32, cast back to ``x.dtype``. Matches ``apply_rope`` in model.py.
    """
    x_f = x.astype(jnp.float32)
    cos_f = cos.astype(jnp.float32)
    sin_f = sin.astype(jnp.float32)
    half = x_f.shape[-1] // 2
    pair = x_f.reshape(*x_f.shape[:-1], half, 2)
    x1, x2 = pair[..., 0], pair[..., 1]
    out1 = x1 * cos_f - x2 * sin_f
    out2 = x1 * sin_f + x2 * cos_f
    out = jnp.stack((out1, out2), axis=-1).reshape(x_f.shape)
    return out.astype(x.dtype)


def _rope_cache(cfg: ModelConfig, seq_len: int) -> tuple[jax.Array, jax.Array]:
    """Return ``(cos, sin)`` of shape ``(1, T, 1, head_dim//2)`` in FP32."""
    head_dim = cfg.head_dim
    inv_freq = 1.0 / (
        cfg.rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    )
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)  # (T, D//2)
    cos = jnp.cos(freqs)[None, :, None, :]
    sin = jnp.sin(freqs)[None, :, None, :]
    return cos, sin


def _causal_dw_conv1d(
    x: jax.Array,
    weight: jax.Array,
    bias: Optional[jax.Array],
    eot_mask: Optional[jax.Array],
    kernel_size: int,
) -> jax.Array:
    """Strictly causal depthwise Conv1D, EOT-boundary-masked when ``eot_mask`` is given.

    ``x``: ``(B, T, dim)``. ``weight``: ``(dim, 1, k)``. ``bias``: ``(dim,)``.
    ``eot_mask``: ``(B, T)`` bool or None. Returns conv output ONLY ``(B, T, dim)``
    (caller adds the residual, matching ``CausalDepthwiseConv1d`` / ``EngramGate``).

    Matches ``_causal_dw_conv1d_eot_masked`` (EOT path) and
    ``F.conv1d(x_t, w, b, padding=k-1, groups=dim)[..., :T]`` (non-EOT path) exactly:
    both reduce to the same left-padded tap loop when no EOT is present.
    """
    B, T, dim = x.shape
    k = kernel_size
    if k <= 1:
        w = weight[:, 0, 0]  # (dim,)
        out = x * w[None, None, :].astype(x.dtype)
        if bias is not None:
            out = out + bias[None, None, :].astype(x.dtype)
        return out

    k_pad = k - 1
    x_t = x.transpose(0, 2, 1)  # (B, dim, T)
    x_ext = jnp.pad(x_t, ((0, 0), (0, 0), (k_pad, 0)))  # (B, dim, T+k-1)
    w = weight.squeeze(1)  # (dim, k)

    if eot_mask is not None:
        eot_ext = jnp.pad(eot_mask, ((0, 0), (k_pad, 0)), constant_values=False)
        eot_i = eot_ext.astype(jnp.int32)
        # doc_id[i] = number of EOT tokens strictly before position i
        doc_id = jnp.concatenate(
            [jnp.zeros((B, 1), dtype=jnp.int32), jnp.cumsum(eot_i[:, :-1], axis=1)],
            axis=1,
        )  # (B, T+k-1)
        cur_doc = doc_id[:, k - 1 :]  # (B, T)
    else:
        doc_id = None
        cur_doc = None

    out = jnp.zeros((B, dim, T), dtype=x.dtype)
    for j in range(k):
        tap_x = x_ext[:, :, j : j + T]  # (B, dim, T)
        if doc_id is not None:
            tap_doc = doc_id[:, j : j + T]  # (B, T)
            valid = (tap_doc == cur_doc)[:, None, :].astype(x.dtype)
            tap_x = tap_x * valid
        out = out + tap_x * w[:, j][None, :, None].astype(x.dtype)
    if bias is not None:
        out = out + bias[None, :, None].astype(x.dtype)
    return out.transpose(0, 2, 1)  # (B, T, dim)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _splash_causal_gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Causal GQA attention via Pallas TPU SplashAttention.

    Args:
        q: ``(B, T, H, D)`` query tensor.
        k: ``(B, T, H_kv, D)`` key tensor (``H % H_kv == 0``).
        v: ``(B, T, H_kv, D)`` value tensor.
        interpret: Run the Pallas TPU kernel in CPU interpret mode (testing only).

    Note:
        SplashAttention does NOT apply ``1 / sqrt(D)`` scaling internally, and
        TPU Mosaic kernels require ``head_dim`` to be a multiple of 128 lanes.
        We scale ``q`` by ``D**-0.5`` before zero-padding ``D`` up to the next
        multiple of 128 (mathematically exact: zero-padded dims contribute 0 to
        ``Q @ K^T`` and are sliced off from the output).
    """
    from jax.experimental.pallas.ops.tpu import splash_attention

    _B, T, H, D = q.shape
    scale = jnp.asarray(D**-0.5, dtype=q.dtype)
    q_scaled = q * scale

    pad_d = (-D) % 128
    if pad_d:
        q_scaled = jnp.pad(q_scaled, ((0, 0), (0, 0), (0, 0), (0, pad_d)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, 0), (0, pad_d)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (0, pad_d)))

    # SplashAttention expects per-example (H, T, D_pad); vmap over batch axis B
    # keeps B P("data")-sharded with zero cross-device communication.
    q_htd = jnp.swapaxes(q_scaled, 1, 2)
    k_htd = jnp.swapaxes(k, 1, 2)
    v_htd = jnp.swapaxes(v, 1, 2)

    mask = splash_attention.MultiHeadMask(
        [splash_attention.CausalMask((T, T)) for _ in range(H)]
    )
    block_sizes = splash_attention.BlockSizes.get_default()
    splash_fn = splash_attention.make_splash_mha_single_device(
        mask, block_sizes=block_sizes, interpret=interpret
    )
    out_htd = jax.vmap(splash_fn)(q_htd, k_htd, v_htd)
    out = jnp.swapaxes(out_htd, 1, 2)
    if pad_d:
        out = out[..., :D]
    return out.astype(q.dtype)


def _gqa_attention(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    compute_dtype: jnp.dtype,
    v_residual: Optional[jax.Array] = None,
    v_res_lambda: Optional[jax.Array] = None,
    return_v: bool = False,
    use_splash_attn: bool = False,
) -> Any:
    """GQAAttention forward (non-fused reference path).

    ``x``: ``(B, T, dim)``. Returns ``(B, T, dim)`` or ``((B,T,dim), v_raw)`` where
    ``v_raw`` is ``(B, T, n_kv_heads, head_dim)`` captured BEFORE the value-residual lerp.
    """
    B, T, _ = x.shape
    n_heads = cfg.n_heads
    n_kv_heads = cfg.n_kv_heads
    head_dim = cfg.head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    qkv = _linear(x, params[prefix + "qkv_proj.weight"], None, compute_dtype)
    q_raw, k_raw, v_raw = jnp.split(qkv, (q_dim, q_dim + kv_dim), axis=-1)

    if cfg.per_head_qk_norm:
        q = _per_head_rms_norm(
            q_raw.reshape(B, T, n_heads, head_dim), params[prefix + "q_norm.weight"], cfg.norm_eps
        )
        k = _per_head_rms_norm(
            k_raw.reshape(B, T, n_kv_heads, head_dim), params[prefix + "k_norm.weight"], cfg.norm_eps
        )
    else:
        q = _rms_norm(
            q_raw.reshape(B, T, n_heads, head_dim), params[prefix + "q_norm.weight"], cfg.norm_eps
        )
        k = _rms_norm(
            k_raw.reshape(B, T, n_kv_heads, head_dim), params[prefix + "k_norm.weight"], cfg.norm_eps
        )

    q = _apply_rope(q, cos, sin)  # (B, T, H, D)
    k = _apply_rope(k, cos, sin)  # (B, T, H_kv, D)
    v = v_raw.reshape(B, T, n_kv_heads, head_dim)

    v_raw_out = v if return_v else None

    if v_residual is not None and v_res_lambda is not None:
        lam = v_res_lambda.astype(v.dtype)
        v = v + lam * (v_residual.astype(v.dtype) - v)  # lerp(v, v_0, lam)

    # Note: jax.nn.dot_product_attention with implementation=None uses the XLA
    # reference path on TPU/CPU (materializing [B, H, T, T] attention weights;
    # cuDNN FlashAttention is GPU-only, and it does NOT invoke Pallas FlashAttention).
    # When opt-in use_splash_attn=True on TPU with T >= 256 and T % 128 == 0,
    # dispatch to Pallas TPU SplashAttention (GQA-native, zero-padding head_dim
    # to a multiple of 128 when needed).
    if (
        use_splash_attn
        and jax.default_backend() == "tpu"
        and T >= 256
        and T % 128 == 0
        and n_heads % n_kv_heads == 0
    ):
        out = _splash_causal_gqa_attention(q, k, v)  # (B, T, H, D)
    else:
        out = jax.nn.dot_product_attention(q, k, v, is_causal=True)  # (B, T, H, D)

    if cfg.use_gated_attn:
        # Gate logits in FP32; input is `x` (attn_in), same as GQAAttention.forward.
        gate = jax.nn.sigmoid(
            _linear(x, params[prefix + "gate_proj.weight"], params[prefix + "gate_proj.bias"], jnp.float32)
        )  # (B, T, H)
        out = out * gate[..., None].astype(out.dtype)

    out = out.reshape(B, T, q_dim)
    proj = _linear(out, params[prefix + "o_proj.weight"], None, compute_dtype)
    if return_v:
        return proj, v_raw_out
    return proj


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------


def _block_forward_residual(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    hidden: jax.Array,
    residual: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    compute_dtype: jnp.dtype,
    attn_scale: Optional[jax.Array] = None,
    ffn_scale: Optional[jax.Array] = None,
    v_residual: Optional[jax.Array] = None,
    v_res_lambda: Optional[jax.Array] = None,
    return_v: bool = False,
    eot_mask: Optional[jax.Array] = None,
    is_core: bool = False,
    use_splash_attn: bool = False,
) -> Any:
    """TransformerBlock.forward_residual (non-fused path).

    ``residual`` is always a tensor (pass ``zeros_like(hidden)`` for the None case;
    ``hidden + 0 == hidden`` bit-exactly in FP32). Returns ``(ffn_out, res)`` or
    ``(ffn_out, res, v_out)`` when ``return_v=True``.
    """
    use_canon = cfg.use_canon_ac and is_core

    res = hidden + residual
    attn_in = _rms_norm(res, params[prefix + "attn_norm.weight"], cfg.norm_eps, scale=attn_scale)

    if use_canon:
        conv_out = _causal_dw_conv1d(
            attn_in,
            params[prefix + "canon_a.dw_conv.weight"],
            params[prefix + "canon_a.dw_conv.bias"],
            eot_mask,
            4,
        )
        attn_in = attn_in + conv_out

    attn_result = _gqa_attention(
        params,
        prefix + "attn.",
        cfg,
        attn_in,
        cos,
        sin,
        compute_dtype,
        v_residual=v_residual,
        v_res_lambda=v_res_lambda,
        return_v=return_v,
        use_splash_attn=use_splash_attn,
    )
    if return_v:
        attn_out, v_out = attn_result
    else:
        attn_out = attn_result
        v_out = None

    if cfg.use_peri_ln:
        attn_out = _rms_norm(attn_out, params[prefix + "post_attn_norm.weight"], cfg.norm_eps)

    res = res + attn_out
    ffn_in = _rms_norm(res, params[prefix + "ffn_norm.weight"], cfg.norm_eps, scale=ffn_scale)

    if use_canon:
        conv_out = _causal_dw_conv1d(
            ffn_in,
            params[prefix + "canon_c.dw_conv.weight"],
            params[prefix + "canon_c.dw_conv.bias"],
            eot_mask,
            4,
        )
        ffn_in = ffn_in + conv_out

    gate_up = _linear(ffn_in, params[prefix + "ffn.gate_up_proj.weight"], None, compute_dtype)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    ffn_out = _linear(jax.nn.silu(gate) * up, params[prefix + "ffn.down_proj.weight"], None, compute_dtype)

    if cfg.use_peri_ln:
        ffn_out = _rms_norm(ffn_out, params[prefix + "post_ffn_norm.weight"], cfg.norm_eps)

    if return_v:
        return ffn_out, res, v_out
    return ffn_out, res


# ---------------------------------------------------------------------------
# Engram gate
# ---------------------------------------------------------------------------


def _engram_precompute_kv(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    engram: jax.Array,
    compute_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """EngramGate.precompute_kv: project + normalize K, project V once per sequence."""
    k = _linear(engram, params[prefix + "k_proj.weight"], None, compute_dtype)
    v = _linear(engram, params[prefix + "v_proj.weight"], None, compute_dtype)
    k_n = _rms_norm(k, params[prefix + "k_norm.weight"], cfg.norm_eps)
    return k_n, v


def _engram_gate_forward(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    delta: jax.Array,
    residual: jax.Array,
    k_n: jax.Array,
    v: jax.Array,
    eot_mask: Optional[jax.Array],
    loop_idx: Optional[int] = None,
    max_trained_loops: Optional[int] = None,
) -> tuple[jax.Array, jax.Array]:
    """_engram_gate_forward_residual (non-cache path). Returns ``(conv_out, h)``."""
    h = delta + residual
    q_n = _rms_norm(h, params[prefix + "h_norm.weight"], cfg.norm_eps)

    # Gate logits in FP32.
    q_n_f = q_n.astype(jnp.float32)
    k_n_f = k_n.astype(jnp.float32)
    gate_logits = jnp.sum(q_n_f * k_n_f, axis=-1, keepdims=True) * (1.0 / math.sqrt(cfg.dim))

    loop_gate_bias_key = prefix + "loop_gate_bias"
    gate_bias_key = prefix + "gate_bias"
    if loop_gate_bias_key in params and loop_idx is not None:
        cap = params[loop_gate_bias_key].shape[0]
        if max_trained_loops is not None and max_trained_loops > 0:
            cap = min(cap, int(max_trained_loops))
        r_c = min(int(loop_idx), cap - 1)
        temp_pos = 0.1 + jax.nn.softplus(
            params[prefix + "loop_gate_temp"][r_c].astype(jnp.float32) - _SOFTPLUS_TEMP_OFFSET
        )
        gate_logits = (
            gate_logits * temp_pos.astype(gate_logits.dtype)
            + params[loop_gate_bias_key][r_c].astype(jnp.float32)
        )
    elif gate_bias_key in params:
        gate_logits = gate_logits + params[gate_bias_key].astype(jnp.float32)

    alpha = jax.nn.sigmoid(gate_logits)  # (B, T, 1)
    gv = alpha.astype(v.dtype) * v  # (B, T, dim)

    conv_out = _causal_dw_conv1d(
        gv,
        params[prefix + "dw_conv.weight"],
        params[prefix + "dw_conv.bias"],
        eot_mask,
        cfg.engram_conv_kernel,
    )
    conv_out = jax.nn.silu(conv_out)
    return conv_out, h


# ---------------------------------------------------------------------------
# Prelude gate
# ---------------------------------------------------------------------------


def _prelude_gate_precompute(
    params: dict[str, jax.Array], cfg: ModelConfig, h_prelude: jax.Array, compute_dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
    """PreludeGate.precompute_prelude: returns ``(p_normed, p_logit)``."""
    p_n = _rms_norm(h_prelude, params["prelude_gate.p_norm.weight"], cfg.norm_eps)
    w = params["prelude_gate.gate_proj.weight"]  # (dim, 2*dim)
    b = params["prelude_gate.gate_proj.bias"]  # (dim,)
    p_logit = _linear(p_n, w[:, cfg.dim :], b, compute_dtype)
    return p_n, p_logit


def _prelude_gate_forward(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h: jax.Array,
    h_prelude: jax.Array,
    p_logit: jax.Array,
    residual: jax.Array,
    compute_dtype: jnp.dtype,
) -> jax.Array:
    """PreludeGate.forward_with_prelude (non-fused). Returns lerped hidden state."""
    h_in = h + residual
    h_n = _rms_norm(h_in, params["prelude_gate.h_norm.weight"], cfg.norm_eps)
    w = params["prelude_gate.gate_proj.weight"]  # (dim, 2*dim)
    g = jax.nn.sigmoid(_linear(h_n, w[:, : cfg.dim], None, compute_dtype) + p_logit)
    return h_in + g * (h_prelude - h_in)  # torch.lerp(h_in, h_prelude, g)


# ---------------------------------------------------------------------------
# Fourier step conditioner
# ---------------------------------------------------------------------------


def _fourier_step_cond(
    params: dict[str, jax.Array], cfg: ModelConfig, r: int, out_dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """FourierStepConditioner.forward. All FP32 compute.

    Returns ``(step_vec, attn_scales, ffn_scales)`` where ``step_vec`` is cast to
    ``out_dtype`` and scales stay FP32 (matching PyTorch).
    """
    log_min = math.log(2.0 * math.pi / 64.0)
    log_max = math.log(2.0 * math.pi / 4.0)
    freqs = jnp.exp(jnp.linspace(log_min, log_max, _FOURIER_N_FREQS, dtype=jnp.float32))
    ang = float(r) * freqs  # (32,)
    feat = jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)  # (64,)
    h_r = jax.nn.silu(
        _linear(feat, params["step_cond.mlp.0.weight"], params["step_cond.mlp.0.bias"], jnp.float32)
    )
    step_vec = _linear(
        h_r, params["step_cond.step_proj.weight"], params["step_cond.step_proj.bias"], jnp.float32
    )
    scales = _linear(
        h_r, params["step_cond.film_proj.weight"], params["step_cond.film_proj.bias"], jnp.float32
    ).reshape(2, cfg.n_core_layers, cfg.dim)
    attn_scales = 1.0 + 0.5 * jnp.tanh(scales[0])  # (n_core, dim) FP32
    ffn_scales = 1.0 + 0.5 * jnp.tanh(scales[1])
    return step_vec.astype(out_dtype), attn_scales, ffn_scales


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def _embed_tokens(params: dict[str, jax.Array], cfg: ModelConfig, input_ids: jax.Array, compute_dtype: jnp.dtype) -> jax.Array:
    tok = params["tok_emb.weight"][input_ids]  # (B, T, d_emb)
    return _linear(tok, params["emb_proj_in.weight"], None, compute_dtype)


def _project_emb(params: dict[str, jax.Array], cfg: ModelConfig, h: jax.Array, compute_dtype: jnp.dtype) -> jax.Array:
    """project_emb_residual with materialized residual: emb_proj_out(final_norm(h))."""
    h_n = _rms_norm(h, params["final_norm.weight"], cfg.norm_eps)
    return _linear(h_n, params["emb_proj_out.weight"], None, compute_dtype)


def _lookup_engram(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    engram_indices: jax.Array,
    engram_signs: Optional[jax.Array],
    engram_c0: Optional[jax.Array],
    rng_key: Optional[jax.Array],
    training: bool,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Gather Engram embeddings from precomputed CPU hash indices/signs.

    ``engram_indices``: ``(B, T, n_heads)`` int32. ``engram_signs``: ``(B, T, n_heads)``
    or None. ``engram_c0``: ``(B, T)`` canonical token IDs for the 1-gram head, or None.
    The 1-gram head is concatenated FIRST: ``cat([e1, engram_2_3gram], axis=-1)``.
    """
    table = params["engram_table.table.weight"]  # (total_rows, d_head)
    gathered = table[engram_indices]  # (B, T, n_heads, d_head)
    if engram_signs is not None:
        gathered = gathered * engram_signs[..., None].astype(gathered.dtype)
    B, T = engram_indices.shape[0], engram_indices.shape[1]
    n_heads = engram_indices.shape[2]
    d_head = table.shape[1]
    engram = gathered.reshape(B, T, n_heads * d_head)

    if engram_c0 is not None and "engram_table.table_1gram.weight" in params:
        e1 = params["engram_table.table_1gram.weight"][engram_c0]  # (B, T, d_head)
        engram = jnp.concatenate([e1, engram], axis=-1)

    if training and rng_key is not None and cfg.engram_dropout > 0.0:
        keep_prob = 1.0 - cfg.engram_dropout
        mask = jax.random.bernoulli(rng_key, keep_prob, engram.shape)
        engram = engram * mask.astype(engram.dtype) / keep_prob

    return engram.astype(out_dtype)


# ---------------------------------------------------------------------------
# Exit weights
# ---------------------------------------------------------------------------


def _get_exit_weights(cfg: ModelConfig, num_loops: int) -> list[float]:
    if num_loops == 1:
        return [1.0]
    if len(cfg.exit_weights) == num_loops:
        raw = list(cfg.exit_weights)
    else:
        raw = [2.0**i for i in range(num_loops)]
    total = sum(raw)
    return [w / total for w in raw]


# ---------------------------------------------------------------------------
# Parameter initialization
# ---------------------------------------------------------------------------


def _init_params_impl(cfg: ModelConfig, rng_key: jax.Array) -> dict[str, jax.Array]:
    """Initialize all trainable parameters matching ``_init_backbone_weights`` + module inits."""
    params: dict[str, jax.Array] = {}
    std = cfg.init_std
    use_peri_ln = cfg.use_peri_ln
    depth_scaled = cfg.depth_scaled_init
    depth_factor = 1.0 / math.sqrt(2.0 * max(1, cfg.effective_layers))
    scale_linears = depth_scaled and (not use_peri_ln)
    resid_std = std * depth_factor if scale_linears else std

    key = rng_key

    def split_key() -> jax.Array:
        nonlocal key
        key, sub = jax.random.split(key)
        return sub

    def normal(shape: tuple[int, ...], s: float) -> jax.Array:
        return jax.random.normal(split_key(), shape, dtype=jnp.float32) * s

    def zeros(shape: tuple[int, ...]) -> jax.Array:
        return jnp.zeros(shape, dtype=jnp.float32)

    def ones(shape: tuple[int, ...]) -> jax.Array:
        return jnp.ones(shape, dtype=jnp.float32)

    def full(shape: tuple[int, ...], val: float) -> jax.Array:
        return jnp.full(shape, val, dtype=jnp.float32)

    dim = cfg.dim
    d_emb = cfg.d_emb
    head_dim = cfg.head_dim
    n_heads = cfg.n_heads
    n_kv_heads = cfg.n_kv_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    d_ff = cfg.d_ff

    # --- Embeddings ---
    params["tok_emb.weight"] = normal((cfg.vocab_size, d_emb), std)
    if use_peri_ln:
        params["emb_proj_in.weight"] = normal((dim, d_emb), 1.0 / (max(std, 1e-6) * math.sqrt(d_emb)))
        params["emb_proj_out.weight"] = normal((d_emb, dim), 1.0 / math.sqrt(dim))
    else:
        params["emb_proj_in.weight"] = normal((dim, d_emb), 1.0 / math.sqrt(d_emb))
        params["emb_proj_out.weight"] = normal((d_emb, dim), std)
    if cfg.vocab_bias:
        params["vocab_bias"] = zeros((cfg.vocab_size,))
    params["final_norm.weight"] = ones((dim,))

    # --- Transformer blocks ---
    def init_block(prefix: str, is_core: bool) -> None:
        params[prefix + "attn_norm.weight"] = ones((dim,))
        params[prefix + "attn.qkv_proj.weight"] = normal((q_dim + 2 * kv_dim, dim), std)
        params[prefix + "attn.o_proj.weight"] = normal((dim, q_dim), resid_std)
        if cfg.per_head_qk_norm:
            params[prefix + "attn.q_norm.weight"] = ones((n_heads, head_dim))
            params[prefix + "attn.k_norm.weight"] = ones((n_kv_heads, head_dim))
        else:
            params[prefix + "attn.q_norm.weight"] = ones((head_dim,))
            params[prefix + "attn.k_norm.weight"] = ones((head_dim,))
        if cfg.use_gated_attn:
            params[prefix + "attn.gate_proj.weight"] = normal((n_heads, dim), std)
            params[prefix + "attn.gate_proj.bias"] = full((n_heads,), 1.0)
        params[prefix + "ffn_norm.weight"] = ones((dim,))
        params[prefix + "ffn.gate_up_proj.weight"] = normal((2 * d_ff, dim), std)
        params[prefix + "ffn.down_proj.weight"] = normal((dim, d_ff), resid_std)
        if use_peri_ln:
            post_init = depth_factor if depth_scaled else 1.0
            params[prefix + "post_attn_norm.weight"] = full((dim,), post_init)
            params[prefix + "post_ffn_norm.weight"] = full((dim,), post_init)
        if cfg.use_canon_ac and is_core:
            params[prefix + "canon_a.dw_conv.weight"] = zeros((dim, 1, 4))
            params[prefix + "canon_a.dw_conv.bias"] = zeros((dim,))
            params[prefix + "canon_c.dw_conv.weight"] = zeros((dim, 1, 4))
            params[prefix + "canon_c.dw_conv.bias"] = zeros((dim,))

    if cfg.is_looped:
        for i in range(cfg.n_prelude_layers):
            init_block(f"prelude.{i}.", is_core=False)
        for i in range(cfg.n_core_layers):
            init_block(f"core.{i}.", is_core=True)
        for i in range(cfg.n_coda_layers):
            init_block(f"coda.{i}.", is_core=False)
    else:
        for i in range(cfg.n_layers):
            init_block(f"layers.{i}.", is_core=False)

    # --- Loop-specific params ---
    if cfg.is_looped:
        if cfg.step_cond_type == "fourier_film":
            d_feat = 2 * _FOURIER_N_FREQS
            params["step_cond.mlp.0.weight"] = normal((d_feat, d_feat), std)
            params["step_cond.mlp.0.bias"] = zeros((d_feat,))
            params["step_cond.step_proj.weight"] = zeros((dim, d_feat))
            params["step_cond.step_proj.bias"] = zeros((dim,))
            params["step_cond.film_proj.weight"] = zeros((2 * cfg.n_core_layers * dim, d_feat))
            params["step_cond.film_proj.bias"] = zeros((2 * cfg.n_core_layers * dim,))
        else:
            params["loop_step_emb.weight"] = normal((cfg.max_loops, dim), std)
            params["loop_attn_scales"] = ones((cfg.max_loops, cfg.n_core_layers, dim))
            params["loop_ffn_scales"] = ones((cfg.max_loops, cfg.n_core_layers, dim))

        if cfg.use_value_residual:
            # Init to 0.05 (strictly inside (0, 1)) so jax.lax.clamp(0.0, ..., 1.0)
            # has live non-zero gradients from step 0 (matching PyTorch model.py).
            params["v_res_lambdas"] = full((cfg.max_loops, cfg.n_core_layers), 0.05)

        params["prelude_gate.h_norm.weight"] = ones((dim,))
        params["prelude_gate.p_norm.weight"] = ones((dim,))
        params["prelude_gate.gate_proj.weight"] = normal((dim, 2 * dim), std)
        params["prelude_gate.gate_proj.bias"] = full((dim,), -1.0)

    # --- Engram params ---
    if cfg.use_engram:
        n_heads_2g = len(cfg.engram_2gram_primes)
        n_heads_3g = len(cfg.engram_3gram_primes)
        n_heads_total = n_heads_2g + n_heads_3g
        total_rows = sum(cfg.engram_2gram_primes) + sum(cfg.engram_3gram_primes)
        d_head = cfg.engram_d_head
        engram_dim = cfg.engram_dim  # includes +1 head when engram_1gram

        params["engram_table.table.weight"] = normal((total_rows, d_head), std)
        if cfg.engram_1gram:
            params["engram_table.table_1gram.weight"] = normal((cfg.vocab_size + 1, d_head), std)

        def init_engram_gate(prefix: str, loop_gate_bias: bool, zero_init_conv: bool) -> None:
            params[prefix + "k_proj.weight"] = normal((dim, engram_dim), std)
            params[prefix + "v_proj.weight"] = normal((dim, engram_dim), std)
            params[prefix + "h_norm.weight"] = ones((dim,))
            params[prefix + "k_norm.weight"] = ones((dim,))
            if zero_init_conv:
                params[prefix + "dw_conv.weight"] = zeros((dim, 1, cfg.engram_conv_kernel))
            else:
                params[prefix + "dw_conv.weight"] = normal((dim, 1, cfg.engram_conv_kernel), std)
            params[prefix + "dw_conv.bias"] = zeros((dim,))
            if loop_gate_bias:
                bias_val = -1.0 if zero_init_conv else 0.0
                params[prefix + "loop_gate_bias"] = full((cfg.max_loops,), bias_val)
                params[prefix + "loop_gate_temp"] = ones((cfg.max_loops,))
            elif zero_init_conv:
                params[prefix + "gate_bias"] = full((1,), -1.0)

        # engram_post_prelude: engram_loop_gate_bias=False, zero_init from cfg
        init_engram_gate(
            "engram_post_prelude.",
            loop_gate_bias=False,
            zero_init_conv=cfg.engram_zero_init_conv,
        )
        if cfg.engram_in_core:
            init_engram_gate(
                "engram_core_gate.",
                loop_gate_bias=cfg.engram_loop_gate_bias,
                zero_init_conv=cfg.engram_zero_init_conv,
            )

    return params


def init_params(cfg: ModelConfig, rng_key: jax.Array) -> dict[str, jax.Array]:
    """Initialize a flat FP32 parameter pytree matching PyTorch ``state_dict()`` keys/shapes."""
    return _init_params_impl(cfg, rng_key)


# ---------------------------------------------------------------------------
# Parameter counting (matches model.py count_parameters)
# ---------------------------------------------------------------------------


def count_parameters(params: dict[str, jax.Array]) -> dict[str, int]:
    """Return exact parameter counts split into backbone vs Engram components.

    Matches ``model.py`` ``count_parameters`` output keys.
    """
    backbone_params = 0
    embedding_params = 0
    loop_params = 0
    engram_table_params = 0
    engram_fusion_params = 0

    for name, p in params.items():
        n = int(p.size)
        if name.startswith("engram_table."):
            engram_table_params += n
        elif name.startswith("engram_"):
            engram_fusion_params += n
        else:
            backbone_params += n
            if name.startswith(("tok_emb.", "emb_proj_in.", "emb_proj_out.")) or name == "vocab_bias":
                embedding_params += n
            elif name.startswith(
                (
                    "loop_step_emb.",
                    "loop_attn_scales",
                    "loop_ffn_scales",
                    "prelude_gate.",
                    "step_cond.",
                    "v_res_lambdas",
                )
            ):
                loop_params += n

    engram_params = engram_table_params + engram_fusion_params
    total_params = backbone_params + engram_params
    return {
        "backbone_params": backbone_params,
        "embedding_params": embedding_params,
        "non_embedding_backbone_params": backbone_params - embedding_params,
        "loop_params": loop_params,
        "engram_table_params": engram_table_params,
        "engram_fusion_params": engram_fusion_params,
        "engram_params": engram_params,
        "total_params": total_params,
    }


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------


def forward_exits(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    engram_indices: Optional[jax.Array] = None,
    engram_signs: Optional[jax.Array] = None,
    engram_c0: Optional[jax.Array] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    num_loops: Optional[int] = None,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    remat_core: bool = True,
    deep_supervision: str = "full",
    use_splash_attn: bool = False,
) -> dict[str, Any]:
    """Run the model and return per-exit embedding projections.

    Returns a dict with:
      - ``"exit_h_embs"``: list of ``(B, T, d_emb)`` arrays (one per supervised exit)
      - ``"final_h_emb"``: ``(B, T, d_emb)``
      - ``"exit_weights"``: list of normalized float weights for ``exit_h_embs``
    """
    B, T = input_ids.shape

    # --- Plain (non-looped) transformer ---
    if not cfg.is_looped:
        h = _embed_tokens(params, cfg, input_ids, compute_dtype)
        cos, sin = _rope_cache(cfg, T)
        nope_set = set(cfg.nope_layer_indices)
        cos_nope = jnp.ones_like(cos)
        sin_nope = jnp.zeros_like(sin)

        residual = jnp.zeros_like(h)
        for l_idx in range(cfg.n_layers):
            prefix = f"layers.{l_idx}."
            l_cos = cos_nope if l_idx in nope_set else cos
            l_sin = sin_nope if l_idx in nope_set else sin
            ffn_out, residual = _block_forward_residual(
                params, prefix, cfg, h, residual, l_cos, l_sin, compute_dtype,
                is_core=False, use_splash_attn=use_splash_attn,
            )
            h = ffn_out

        h_final = h + residual
        h_emb = _project_emb(params, cfg, h_final, compute_dtype)
        return {
            "exit_h_embs": [h_emb],
            "final_h_emb": h_emb,
            "exit_weights": [1.0],
        }

    # --- Looped transformer ---
    R = cfg.default_num_loops if num_loops is None else int(num_loops)
    if R < 1:
        raise ValueError(f"num_loops must be >= 1, got {R}")

    skip_gate_r0 = cfg.skip_prelude_gate_r0
    nope_set = set(cfg.nope_layer_indices)
    eot_id = cfg.eot_token_id
    eot_mask = (input_ids == int(eot_id)) if eot_id is not None else None
    use_v_res = cfg.use_value_residual and "v_res_lambdas" in params
    max_trained = cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops

    h = _embed_tokens(params, cfg, input_ids, compute_dtype)
    cos, sin = _rope_cache(cfg, T)
    cos_nope = jnp.ones_like(cos)
    sin_nope = jnp.zeros_like(sin)

    # Engram lookup once per sequence.
    engram = None
    if cfg.use_engram:
        if engram_indices is None:
            raise ValueError("engram_indices must be provided when cfg.use_engram=True")
        engram = _lookup_engram(
            params, cfg, engram_indices, engram_signs, engram_c0, rng_key, training, h.dtype
        )

    # --- Prelude ---
    residual = jnp.zeros_like(h)
    v_0 = None
    for l_idx in range(cfg.n_prelude_layers):
        prefix = f"prelude.{l_idx}."
        capture_v0 = use_v_res and (l_idx == 0)
        result = _block_forward_residual(
            params, prefix, cfg, h, residual, cos, sin, compute_dtype,
            return_v=capture_v0, is_core=False, use_splash_attn=use_splash_attn,
        )
        if capture_v0:
            h, residual, v_0 = result
        else:
            h, residual = result

    # --- Engram post-prelude gate ---
    if cfg.use_engram and engram is not None and "engram_post_prelude.k_proj.weight" in params:
        pp_k_n, pp_v = _engram_precompute_kv(params, "engram_post_prelude.", cfg, engram, compute_dtype)
        conv_out, h_base = _engram_gate_forward(
            params, "engram_post_prelude.", cfg, h, residual, pp_k_n, pp_v,
            eot_mask, loop_idx=None,
        )
        h = h_base + conv_out
        residual = jnp.zeros_like(h)
    else:
        h = h + residual
        residual = jnp.zeros_like(h)

    h_prelude = h
    _, p_logit = _prelude_gate_precompute(params, cfg, h_prelude, compute_dtype)

    core_k_n = None
    core_v = None
    if cfg.use_engram and engram is not None and "engram_core_gate.k_proj.weight" in params:
        core_k_n, core_v = _engram_precompute_kv(params, "engram_core_gate.", cfg, engram, compute_dtype)

    exit_weights_list = _get_exit_weights(cfg, R)
    core_inject_idx = cfg.engram_core_layer_idx

    exit_h_embs: list[jax.Array] = []
    exit_weights_out: list[float] = []
    final_h_emb = None

    for r in range(R):
        # --- Step conditioning ---
        if cfg.step_cond_type == "fourier_film":
            step_vec, r_attn_scales, r_ffn_scales = _fourier_step_cond(params, cfg, r, h.dtype)
        else:
            r_idx = min(r, max_trained - 1, cfg.max_loops - 1)
            step_vec = params["loop_step_emb.weight"][r_idx].astype(h.dtype)
            r_attn_scales = params["loop_attn_scales"][r_idx]  # (n_core, dim)
            r_ffn_scales = params["loop_ffn_scales"][r_idx]

        # --- Prelude gate injection ---
        if skip_gate_r0 and r == 0:
            h = h + residual + step_vec
            residual = jnp.zeros_like(h)
        else:
            h = _prelude_gate_forward(
                params, cfg, h + step_vec, h_prelude, p_logit, residual, compute_dtype
            )
            residual = jnp.zeros_like(h)

        # --- Core loop ---
        r_v_idx = min(r, max_trained - 1, cfg.max_loops - 1)

        def _run_core_loop(h_in: jax.Array, res_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            hl, rl = h_in, res_in
            for l_idx in range(cfg.n_core_layers):
                prefix = f"core.{l_idx}."
                l_cos = cos_nope if l_idx in nope_set else cos
                l_sin = sin_nope if l_idx in nope_set else sin
                if use_v_res:
                    # jax.lax.clamp matches PyTorch clamp gradient at boundaries (0 at x==min/max).
                    v_lam = jax.lax.clamp(0.0, params["v_res_lambdas"][r_v_idx, l_idx], 1.0)
                    v_res = v_0
                else:
                    v_lam = None
                    v_res = None
                attn_s = r_attn_scales[l_idx] if r_attn_scales is not None else None
                ffn_s = r_ffn_scales[l_idx] if r_ffn_scales is not None else None
                hl, rl = _block_forward_residual(
                    params, prefix, cfg, hl, rl, l_cos, l_sin, compute_dtype,
                    attn_scale=attn_s, ffn_scale=ffn_s,
                    v_residual=v_res, v_res_lambda=v_lam,
                    eot_mask=eot_mask, is_core=True, use_splash_attn=use_splash_attn,
                )
                if (
                    core_k_n is not None
                    and l_idx == core_inject_idx
                ):
                    conv_out, h_base = _engram_gate_forward(
                        params, "engram_core_gate.", cfg, hl, rl, core_k_n, core_v,
                        eot_mask, loop_idx=r, max_trained_loops=max_trained,
                    )
                    hl = conv_out
                    rl = h_base
            return hl, rl

        if remat_core and training:
            h, residual = jax.checkpoint(_run_core_loop)(h, residual)
        else:
            h, residual = _run_core_loop(h, residual)

        # --- Exit handling ---
        is_last = r == R - 1
        if deep_supervision == "full":
            want_exit = True
            w_r = exit_weights_list[r]
        elif deep_supervision == "final_only":
            want_exit = is_last
            w_r = 1.0
        else:
            raise ValueError(f"Unknown deep_supervision mode: {deep_supervision!r}")

        if want_exit:
            # Run coda for this exit (skip intermediate coda when coda_free_intermediate_exits=True).
            h_exit, res_exit = h, residual
            if not (getattr(cfg, "coda_free_intermediate_exits", False) and not is_last):
                for l_idx in range(cfg.n_coda_layers):
                    prefix = f"coda.{l_idx}."
                    h_exit, res_exit = _block_forward_residual(
                        params, prefix, cfg, h_exit, res_exit, cos, sin, compute_dtype,
                        is_core=False, use_splash_attn=use_splash_attn,
                    )
            h_emb_r = _project_emb(params, cfg, h_exit + res_exit, compute_dtype)
            exit_h_embs.append(h_emb_r)
            exit_weights_out.append(w_r)
            if is_last:
                final_h_emb = h_emb_r

    if final_h_emb is None:
        # Should not happen for valid deep_supervision modes, but guard anyway.
        h_exit, res_exit = h, residual
        for l_idx in range(cfg.n_coda_layers):
            prefix = f"coda.{l_idx}."
            h_exit, res_exit = _block_forward_residual(
                params, prefix, cfg, h_exit, res_exit, cos, sin, compute_dtype,
                is_core=False, use_splash_attn=use_splash_attn,
            )
        final_h_emb = _project_emb(params, cfg, h_exit + res_exit, compute_dtype)
        exit_h_embs = [final_h_emb]
        exit_weights_out = [1.0]

    return {
        "exit_h_embs": exit_h_embs,
        "final_h_emb": final_h_emb,
        "exit_weights": exit_weights_out,
    }


def project_logits(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h_emb: jax.Array,
    compute_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Project ``(B, T, d_emb)`` embeddings to ``(B, T, V)`` logits (tied embeddings).

    For parity tests / small evals only — never materialize this during training.
    """
    bias = params.get("vocab_bias")
    return _linear(h_emb, params["tok_emb.weight"], bias, compute_dtype)


def forward_logits(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    engram_indices: Optional[jax.Array] = None,
    engram_signs: Optional[jax.Array] = None,
    engram_c0: Optional[jax.Array] = None,
    rng_key: Optional[jax.Array] = None,
    training: bool = False,
    num_loops: Optional[int] = None,
    compute_dtype: jnp.dtype = jnp.float32,
    use_splash_attn: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(logits, final_h_emb)`` for parity tests / small evals."""
    exits = forward_exits(
        params, cfg, input_ids,
        engram_indices=engram_indices, engram_signs=engram_signs, engram_c0=engram_c0,
        rng_key=rng_key, training=training, num_loops=num_loops,
        compute_dtype=compute_dtype, remat_core=False, deep_supervision="final_only",
        use_splash_attn=use_splash_attn,
    )
    final_h = exits["final_h_emb"]
    logits = project_logits(params, cfg, final_h, compute_dtype)
    return logits, final_h
