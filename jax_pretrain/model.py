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

import dataclasses
import math
import warnings
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from config import ModelConfig

# Exact offset so 0.1 + softplus(1.0 - _SOFTPLUS_TEMP_OFFSET) == 1.0 at init temp=1.0
_SOFTPLUS_TEMP_OFFSET = 1.0 - math.log(math.expm1(0.9))

_FOURIER_N_FREQS = 32

_BUFFER_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    }
)


def is_buffer_key(name: str) -> bool:
    """Return True for non-trainable FP32 model buffers carried in params (e.g. Engram EMA)."""
    while name.startswith(("_orig_mod.", "module.")):
        name = name.split(".", 1)[1]
    return name in _BUFFER_PARAM_KEYS


# ---------------------------------------------------------------------------
# Primitive ops (all match PyTorch non-fused reference path bit-for-bit in FP32)
# ---------------------------------------------------------------------------


def _linear(x: jax.Array, w: jax.Array, b: Optional[jax.Array], dtype: jnp.dtype) -> jax.Array:
    """``x @ w.T + b`` with PyTorch ``nn.Linear`` weight layout ``(out, in)``."""
    out = x.astype(dtype) @ w.astype(dtype).T
    if b is not None:
        out = out + b.astype(dtype)
    return out


def _effective_norm_weight(
    weight: jax.Array,
    eps: float,
    scale: Optional[jax.Array] = None,
    unit_rms: bool = False,
) -> jax.Array:
    """RMSNorm effective weight in FP32 (supports UnitRMSNorm E[gamma^2]=1 and loop scale)."""
    w = weight.astype(jnp.float32)
    if unit_rms:
        w = w * jax.lax.rsqrt(jnp.mean(w * w) + float(eps))
    if scale is not None:
        w = w * scale.astype(jnp.float32)
    return w


def _rms_norm(
    x: jax.Array,
    weight: jax.Array,
    eps: float,
    scale: Optional[jax.Array] = None,
    unit_rms: bool = False,
) -> jax.Array:
    """RMSNorm computed in FP32, cast back to ``x.dtype``. Optional per-channel ``scale``
    multiplies the weight (matches ``RMSNorm.effective_weight``)."""
    w = _effective_norm_weight(weight, eps, scale=scale, unit_rms=unit_rms)
    x_f = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * rstd * w).astype(x.dtype)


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
    """Return ``(cos, sin)`` of shape ``(1, T, 1, head_dim//2)`` in FP32 (supports pRoPE)."""
    head_dim = cfg.head_dim
    inv_freq = 1.0 / (
        cfg.rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    )
    prope_frac = float(getattr(cfg, "prope_fraction", 1.0))
    if 0.0 < prope_frac < 1.0:
        n_rot = max(1, int(round((head_dim // 2) * prope_frac)))
        inv_freq = inv_freq.at[n_rot:].set(0.0)
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)  # (T, D//2)
    cos = jnp.cos(freqs)[None, :, None, :]
    sin = jnp.sin(freqs)[None, :, None, :]
    return cos, sin


@jax.custom_vjp
def _powlu_m3_gated(gate: jax.Array, up: jax.Array) -> jax.Array:
    """Division-free PowLU (m=3, arXiv:2605.25704) gated activation ``phi_3(gate) * up``.

    ``phi_3(g) = a(g) * sigmoid(g)`` with ``a(g) = 2^(p(g) * log2(g))`` for ``g > 0``
    (else ``a(g) = g``) and ``p(g) = 3 / (sqrt(g) + 1)``. All math in FP32, cast back
    to ``gate.dtype``. Uses ``jax.custom_vjp`` matching ``_PowLUM3Fn`` in ``model.py``
    so normal BF16 ``2^-126`` and subnormals like ``2^-133`` produce finite exact
    gradients (zero NaNs/Infs across all 65,280 finite BF16 values), even under XLA
    FTZ/DAZ where ``g > 0.0`` flushes positive subnormals to zero.
    """
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    g_bits = jax.lax.bitcast_convert_type(g, jnp.int32)
    pos = g_bits > 0
    pos_normal = g_bits >= 0x00800000
    g_pos = jnp.where(pos_normal, g, jnp.ones_like(g))
    s = jnp.sqrt(g_pos)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = jnp.log2(g_pos)
    a_pos = jnp.where(pos_normal, jnp.exp2(p * log2_g), jnp.zeros_like(g))
    a = jnp.where(pos, a_pos, g)
    sig = jax.nn.sigmoid(g)
    phi = a * sig
    return (phi * u).astype(gate.dtype)


def _powlu_m3_gated_fwd(
    gate: jax.Array, up: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    return _powlu_m3_gated(gate, up), (gate, up)


def _powlu_m3_gated_bwd(
    res: tuple[jax.Array, jax.Array], grad_out: jax.Array
) -> tuple[jax.Array, jax.Array]:
    gate, up = res
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    dy = grad_out.astype(jnp.float32)
    g_bits = jax.lax.bitcast_convert_type(g, jnp.int32)
    pos = g_bits > 0
    pos_normal = g_bits >= 0x00800000
    g_pos = jnp.where(pos_normal, g, jnp.ones_like(g))
    s = jnp.sqrt(g_pos)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = jnp.log2(g_pos)
    a_pos = jnp.where(pos_normal, jnp.exp2(p * log2_g), jnp.zeros_like(g))
    a = jnp.where(pos, a_pos, g)
    sig = jax.nn.sigmoid(g)
    phi = a * sig

    # Division-free derivative a'(g) for g > 0 (0 NaN/Inf across all finite BF16,
    # including 2^-126 normals and 2^-133 subnormals). Mirrors _PowLUM3Fn.backward:
    # when raw_exp_arg = (p - 1) * log2(g) < -126 (or g is a positive subnormal),
    # the true derivative underflows fp32 and must be 0.0.
    raw_exp_arg = (p - 1.0) * log2_g
    exp_arg = jnp.clip(raw_exp_arg, -126.0, 80.0)
    a_prime_pos = p * jnp.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
    a_prime_pos = jnp.where(
        pos_normal & (raw_exp_arg >= -126.0), a_prime_pos, jnp.zeros_like(a_prime_pos)
    )
    a_prime = jnp.where(pos, a_prime_pos, jnp.ones_like(g))
    phi_prime = a_prime * sig + a * sig * (1.0 - sig)

    d_up = (dy * phi).astype(up.dtype)
    d_gate = (dy * u * phi_prime).astype(gate.dtype)
    return d_gate, d_up


_powlu_m3_gated.defvjp(_powlu_m3_gated_fwd, _powlu_m3_gated_bwd)


def _olt_tangential_project(d: jax.Array, z: jax.Array, eps: float = 1e-6) -> jax.Array:
    """OLT (arXiv:2612.24410 Eqs. 2-3) tangential residual update, FP32 compute.

    ``d_perp = d - (<d, z> / (||z||^2 + eps)) * z``. Strictly non-expansive.
    Matches ``olt_tangential_project`` in model.py.
    """
    df = d.astype(jnp.float32)
    zf = z.astype(jnp.float32)
    dot = jnp.sum(df * zf, axis=-1, keepdims=True)
    z_sq = jnp.sum(zf * zf, axis=-1, keepdims=True) + float(eps)
    return (df - (dot / z_sq) * zf).astype(d.dtype)


def _proj_spheretnorm_add_rms_norm(
    d: jax.Array,
    z: jax.Array,
    weight: Optional[jax.Array],
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Proj-SpheretNorm (arXiv:2608.02668 + 2612.24410): tangential projection + exact S^{D-1} retraction."""
    df = d.astype(jnp.float32)
    zf = z.astype(jnp.float32)
    dot = jnp.sum(df * zf, axis=-1, keepdims=True)
    z_sq = jnp.sum(zf * zf, axis=-1, keepdims=True) + float(olt_eps)
    z_new = zf + (df - (dot / z_sq) * zf)
    rstd = jax.lax.rsqrt(jnp.mean(z_new * z_new, axis=-1, keepdims=True) + float(norm_eps))
    res_f = z_new * rstd
    res = res_f.astype(z.dtype)
    if weight is None:
        return res, res
    normed = (res_f * weight.astype(jnp.float32)).astype(z.dtype)
    return normed, res


def build_block_hadamard_matrix(dim: int) -> jax.Array:
    """Build normalized Sylvester Hadamard block ``H_m / sqrt(m)`` for HadaSmooth (arXiv:2612.31016)."""
    m = 1
    while (m * 2) <= 256 and (dim % (m * 2) == 0):
        m *= 2
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < m:
        h = np.concatenate(
            [np.concatenate([h, h], axis=1), np.concatenate([h, -h], axis=1)], axis=0
        )
    return jnp.asarray(h / math.sqrt(float(m)), dtype=jnp.float32)


def _hadasmooth_weight(
    w: jax.Array, h_blk: jax.Array, out_dtype: jnp.dtype
) -> jax.Array:
    """Apply fixed block-Hadamard rotation to the input-feature blocks of linear weight ``w``
    (Wave 3 B-4 unrotated-normed convention: keeps ``normed`` unrotated everywhere while
    rotating ``W`` so ``X (W H)^T == (X H) W^T`` identically)."""
    m = int(h_blk.shape[0])
    if m <= 1:
        return w.astype(out_dtype)
    out_f, in_f = w.shape
    w_rot = (w.astype(jnp.float32).reshape(out_f, in_f // m, m) @ h_blk).reshape(out_f, in_f)
    return w_rot.astype(out_dtype)


class _HadaSmoothFoldedParams(dict):
    """Dict subclass carrying static ``_hadasmooth_folded`` pytree metadata.

    Preserves exact ``dict[str, jax.Array]`` keys (no extra leaves that would
    break parameter-shape checks or ``jax.grad``) while making
    :func:`fold_hadasmooth_offline` idempotent and propagating the folded state
    safely through ``jax.jit``.
    """

    def __init__(self, *args: Any, hadasmooth_folded: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._hadasmooth_folded = bool(hadasmooth_folded)


def _flatten_folded_params(d: _HadaSmoothFoldedParams) -> tuple[list[Any], tuple[list[str], bool]]:
    keys = sorted(d.keys())
    return [d[k] for k in keys], (keys, d._hadasmooth_folded)


def _unflatten_folded_params(
    aux: tuple[list[str], bool], children: list[Any]
) -> _HadaSmoothFoldedParams:
    keys, folded = aux
    return _HadaSmoothFoldedParams(zip(keys, children), hadasmooth_folded=folded)


jax.tree_util.register_pytree_node(
    _HadaSmoothFoldedParams, _flatten_folded_params, _unflatten_folded_params
)


def fold_hadasmooth_offline(
    params: dict[str, jax.Array], cfg: ModelConfig
) -> dict[str, jax.Array]:
    """Fold fixed block-Hadamard rotation into output projection weights (0 inference FLOPs).

    Idempotent: tracks ``_hadasmooth_folded`` metadata on the returned dict so
    calling ``fold_hadasmooth_offline`` twice never un-rotates via ``H^2 = I``.
    """
    if not bool(getattr(cfg, "use_hadasmooth", False)):
        return params
    if bool(getattr(params, "_hadasmooth_folded", False)):
        return params
    h_blk = build_block_hadamard_matrix(cfg.dim)
    if int(h_blk.shape[0]) <= 1:
        return _HadaSmoothFoldedParams(params, hadasmooth_folded=True)
    out = dict(params)
    for k in ("emb_proj_out.weight", "emb_proj_quad.weight", "head_shortlist.weight"):
        if k in out:
            out[k] = _hadasmooth_weight(out[k], h_blk, out[k].dtype)
    return _HadaSmoothFoldedParams(out, hadasmooth_folded=True)


def center_output_embeddings(params: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Post-step Output Embedding Centering (arXiv:2601.02031) on ``tok_emb.weight``.

    Computes the column mean in FP32 to prevent BF16 drift over large vocabs.
    Matches ``BaseFactorizedLM.center_output_embeddings_`` in model.py.
    """
    w = params.get("tok_emb.weight")
    if w is None:
        return params
    w_f = w.astype(jnp.float32)
    centered = (w_f - jnp.mean(w_f, axis=0, keepdims=True)).astype(w.dtype)
    out = dict(params)
    out["tok_emb.weight"] = centered
    return out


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


_SPLASH_IMPORT_WARNED = False


# ---------------------------------------------------------------------------
# Runtime Pallas-TPU capability probe / guard
# ---------------------------------------------------------------------------
#
# Pallas TPU lowering is gated on the installed libtpu build date (JAX raises
# ``RuntimeError: Pallas TPU requires a libtpu version that's at most a month
# old`` on stale TPU VM images such as Kaggle's) and on multi-device ``jit``
# lowering unless the kernel is wrapped in ``jax.shard_map``.  We probe once
# on TPU before training compiles and fall back to Concat-K CE + reference SDPA
# attention if lowering is unavailable.

_PALLAS_TPU_CAPABILITY: Optional[bool] = None
_PALLAS_TPU_CAPABILITY_REASON: str = ""
_PALLAS_TPU_WARNED: set[str] = set()


def reset_pallas_tpu_capability_cache() -> None:
    """Clear the cached Pallas-TPU capability probe (tests / backend switches)."""
    global _PALLAS_TPU_CAPABILITY, _PALLAS_TPU_CAPABILITY_REASON
    _PALLAS_TPU_CAPABILITY = None
    _PALLAS_TPU_CAPABILITY_REASON = ""
    _PALLAS_TPU_WARNED.clear()


def _is_jax_tracing() -> bool:
    try:
        from jax._src import core as _jax_core

        clean = getattr(_jax_core, "trace_state_clean", None)
        if clean is not None:
            return not bool(clean())
    except Exception:
        pass
    return False


def _array_abstract_sharding(x: Any) -> Any:
    """Best-effort sharding lookup for both concrete arrays and tracers."""
    try:
        tx = jax.typeof(x)
        sh = getattr(tx, "sharding", None)
        if sh is not None:
            return sh
    except Exception:
        pass
    try:
        sh = getattr(x, "sharding", None)
        if sh is not None:
            return sh
    except Exception:
        pass
    try:
        aval = getattr(x, "aval", None)
        sh = getattr(aval, "sharding", None)
        if sh is not None:
            return sh
    except Exception:
        pass
    return None


def _data_mesh_from_array(x: Any) -> Any:
    """Return the active mesh when it is multi-device and has a ``"data"`` axis."""
    sh = _array_abstract_sharding(x)
    mesh = getattr(sh, "mesh", None)
    return _data_mesh_from_mesh(mesh)


def _data_mesh_from_mesh(mesh: Any) -> Any:
    if mesh is None:
        return None
    names = tuple(getattr(mesh, "axis_names", ()) or ())
    if "data" not in names:
        return None
    try:
        shape = getattr(mesh, "shape", None)
        dsize = int(shape["data"]) if shape is not None else int(getattr(mesh, "size", 1))
    except Exception:
        try:
            dsize = int(getattr(mesh, "size", 1))
        except Exception:
            dsize = 1
    if dsize <= 1:
        return None
    return mesh


def _data_mesh_size(mesh: Any) -> int:
    try:
        shape = getattr(mesh, "shape", None)
        if shape is not None:
            return int(shape["data"])
    except Exception:
        pass
    return int(getattr(mesh, "size", 1))


def _warn_pallas_unavailable(reason: str, *, scope: str) -> None:
    key = f"{scope}:{reason}"
    if key in _PALLAS_TPU_WARNED:
        return
    _PALLAS_TPU_WARNED.add(key)
    msg = (
        f"[pallas] warning: {scope} Pallas TPU unavailable ({reason}); "
        "falling back to Concat-K CE and/or reference SDPA attention."
    )
    print(msg, flush=True)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)


def _mark_pallas_tpu_unavailable(exc: BaseException, *, scope: str) -> None:
    global _PALLAS_TPU_CAPABILITY, _PALLAS_TPU_CAPABILITY_REASON
    _PALLAS_TPU_CAPABILITY = False
    _PALLAS_TPU_CAPABILITY_REASON = f"{type(exc).__name__}: {exc}"
    _warn_pallas_unavailable(_PALLAS_TPU_CAPABILITY_REASON, scope=scope)


def _probe_pallas_tpu_lowering() -> None:
    """Compile+run a tiny Pallas TPU kernel to verify lowering works on this image."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    shape = (128, 128)
    spec = pl.BlockSpec(shape, lambda i, j: (0, 0))

    def _kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] + jnp.float32(1.0)

    kwargs: dict[str, Any] = {}
    if hasattr(pltpu, "CompilerParams"):
        try:
            kwargs["compiler_params"] = pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            )
        except Exception:
            kwargs = {}

    def _fn(x):
        return pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            in_specs=[spec],
            out_specs=spec,
            grid=(1, 1),
            **kwargs,
        )(x)

    y = jax.jit(_fn)(jnp.ones(shape, jnp.float32))
    jax.block_until_ready(y)


def pallas_tpu_supported(*, refresh: bool = False) -> bool:
    """Return True when Pallas TPU lowering works on the current runtime.

    Probed once per process on TPU and cached. Non-TPU backends return False.
    Any ``RuntimeError`` / ``NotImplementedError`` (e.g. stale libtpu build or
    multi-device lowering rejection) is caught and logged as a warning so callers
    can fall back cleanly.
    """
    global _PALLAS_TPU_CAPABILITY, _PALLAS_TPU_CAPABILITY_REASON
    if refresh:
        reset_pallas_tpu_capability_cache()
    if _PALLAS_TPU_CAPABILITY is not None:
        return bool(_PALLAS_TPU_CAPABILITY)
    try:
        backend = str(jax.default_backend())
    except Exception as exc:
        backend = ""
        _PALLAS_TPU_CAPABILITY = False
        _PALLAS_TPU_CAPABILITY_REASON = f"backend probe failed: {type(exc).__name__}: {exc}"
        return False
    if backend != "tpu":
        _PALLAS_TPU_CAPABILITY = False
        _PALLAS_TPU_CAPABILITY_REASON = f"backend={backend}"
        return False
    if _is_jax_tracing():
        # Cannot compile a probe nested inside an active trace; defer the
        # decision (train_tpu.main probes explicitly before building steps).
        return True
    try:
        _probe_pallas_tpu_lowering()
        _PALLAS_TPU_CAPABILITY = True
        _PALLAS_TPU_CAPABILITY_REASON = ""
        return True
    except (RuntimeError, NotImplementedError, Exception) as exc:
        _PALLAS_TPU_CAPABILITY = False
        _PALLAS_TPU_CAPABILITY_REASON = f"{type(exc).__name__}: {exc}"
        _warn_pallas_unavailable(_PALLAS_TPU_CAPABILITY_REASON, scope="Pallas TPU")
        return False


def _select_splash_block_sizes(
    splash_attention: Any,
    seq_len: int,
    *,
    interpret: bool = False,
    block_q: Optional[int] = None,
    block_kv: Optional[int] = None,
    block_kv_dkv: Optional[int] = None,
    device_kind: Optional[str] = None,
) -> Any:
    """Build tuned SplashAttention ``BlockSizes`` with fused backward kernel.

    On TPU v6e (32 MiB VMEM) prefers ``512`` tiles when ``seq_len`` is divisible by
    512; on TPU v5e / v5 lite (16 MiB VMEM) prefers ``256`` tiles when ``seq_len``
    is divisible by 256 (falling back to 128). In CPU ``interpret`` mode keeps
    defaults unless explicitly overridden so small unit-test sequence lengths work.
    """
    _bs = splash_attention.BlockSizes.get_default()

    def _replace_bs(bs, **kw):
        # Filter to fields present in this JAX version's BlockSizes.
        if dataclasses.is_dataclass(bs):
            valid_fields = {f.name for f in dataclasses.fields(bs)}
            kw = {k: v for k, v in kw.items() if k in valid_fields}
        if hasattr(bs, "replace"):
            return bs.replace(**kw)
        if dataclasses.is_dataclass(bs):
            return dataclasses.replace(bs, **kw)
        return bs._replace(**kw)

    T = int(seq_len)
    kw: dict[str, Any] = {"use_fused_bwd_kernel": True}

    if not interpret or any(x is not None for x in (block_q, block_kv, block_kv_dkv)):
        if device_kind is None:
            try:
                device_kind = str(getattr(jax.devices()[0], "device_kind", "") or "")
            except Exception:
                device_kind = ""
        kind_l = device_kind.lower()
        is_v6e = ("v6e" in kind_l) or ("trillium" in kind_l)

        def _pick_tile(explicit: Optional[int], default_max: int) -> int:
            if explicit is not None and int(explicit) > 0:
                cand = int(explicit)
            else:
                cand = default_max
            # Clamp to the largest supported power-of-2 multiple of 128 dividing T.
            for size in (cand, 512, 256, 128):
                if size <= cand and size <= T and (T % size == 0) and (size % 128 == 0):
                    return size
            return min(128, max(1, T))

        target = 512 if is_v6e else 256
        bq = _pick_tile(block_q, target)
        bkv = _pick_tile(block_kv, target)
        bkv_dkv = _pick_tile(block_kv_dkv, target)
        if bq >= 128 and bkv >= 128 and bkv_dkv >= 128 and (T % bq == 0) and (T % bkv == 0):
            kw.update(
                block_q=bq,
                block_kv=bkv,
                block_kv_compute=min(bkv, 256),
                block_q_dkv=bq,
                block_kv_dkv=bkv_dkv,
                block_kv_dkv_compute=min(bkv_dkv, 256),
            )

    try:
        return _replace_bs(_bs, **kw)
    except (TypeError, ValueError):
        try:
            return _replace_bs(_bs, **kw, block_q_dq=None, block_kv_dq=None)
        except (TypeError, ValueError):
            try:
                return _replace_bs(_bs, use_fused_bwd_kernel=True)
            except (TypeError, ValueError):
                return _replace_bs(
                    _bs, use_fused_bwd_kernel=True, block_q_dq=None, block_kv_dq=None
                )


def _splash_causal_gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    interpret: bool = False,
    pad_head_dim: bool = True,
    block_q: Optional[int] = None,
    block_kv: Optional[int] = None,
    block_kv_dkv: Optional[int] = None,
) -> jax.Array:
    """Causal GQA attention via Pallas TPU SplashAttention with ImportError fallback.

    Args:
        q: ``(B, T, H, D)`` query tensor.
        k: ``(B, T, H_kv, D)`` key tensor (``H % H_kv == 0``).
        v: ``(B, T, H_kv, D)`` value tensor.
        interpret: Run the Pallas TPU kernel in CPU interpret mode (testing only).
        pad_head_dim: Zero-pad ``head_dim`` up to a multiple of 128 lanes (default
            True for Mosaic TPU safety; set False via ``--no-splash-pad-head-dim``
            to benchmark unpadded ``head_dim=64`` on TPU).
        block_q: Optional override for SplashAttention ``block_q`` (256..512).
        block_kv: Optional override for SplashAttention ``block_kv`` (256..512).
        block_kv_dkv: Optional override for SplashAttention ``block_kv_dkv``.
    """
    global _SPLASH_IMPORT_WARNED
    q_ref, k_ref, v_ref = q, k, v

    def _reference() -> jax.Array:
        return jax.nn.dot_product_attention(q_ref, k_ref, v_ref, is_causal=True)

    if not interpret and not pallas_tpu_supported():
        _warn_pallas_unavailable(
            _PALLAS_TPU_CAPABILITY_REASON or "capability probe failed",
            scope="SplashAttention",
        )
        return _reference()

    try:
        from jax.experimental.pallas.ops.tpu import splash_attention
    except ImportError as exc:
        if not _SPLASH_IMPORT_WARNED:
            _SPLASH_IMPORT_WARNED = True
            warnings.warn(
                f"SplashAttention unavailable ({exc}); falling back to "
                "jax.nn.dot_product_attention.",
                RuntimeWarning,
                stacklevel=2,
            )
        return _reference()

    _B, T, H, D = q.shape
    scale = jnp.asarray(D**-0.5, dtype=q.dtype)
    q_scaled = q * scale

    pad_d = ((-D) % 128) if pad_head_dim else 0
    if pad_d:
        q_scaled = jnp.pad(q_scaled, ((0, 0), (0, 0), (0, 0), (0, pad_d)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, 0), (0, pad_d)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, 0), (0, pad_d)))

    # SplashAttention expects per-example (H, T, D_pad); vmap over batch axis B
    # keeps B P("data")-sharded with zero cross-device communication.
    q_htd = jnp.swapaxes(q_scaled, 1, 2)
    k_htd = jnp.swapaxes(k, 1, 2)
    v_htd = jnp.swapaxes(v, 1, 2)

    try:
        mask = splash_attention.MultiHeadMask(
            [splash_attention.CausalMask((T, T)) for _ in range(H)]
        )
        block_sizes = _select_splash_block_sizes(
            splash_attention,
            T,
            interpret=interpret,
            block_q=block_q,
            block_kv=block_kv,
            block_kv_dkv=block_kv_dkv,
        )
        splash_fn = splash_attention.make_splash_mha_single_device(
            mask, block_sizes=block_sizes, interpret=interpret
        )

        def _splash_local(qh, kh, vh):
            return jax.vmap(splash_fn)(qh, kh, vh)

        mesh = None if interpret else _data_mesh_from_array(q)
        if (
            mesh is not None
            and hasattr(jax, "shard_map")
            and _B % max(1, _data_mesh_size(mesh)) == 0
        ):
            # Data-parallel batch axis: isolate each device's batch slice so the
            # Pallas kernel lowers on a single-device sub-mesh (required for
            # multi-device jit; auto-partitioning is not supported).
            spec4 = P("data", None, None, None)
            out_htd = jax.shard_map(
                _splash_local,
                mesh=mesh,
                in_specs=(spec4, spec4, spec4),
                out_specs=spec4,
                check_vma=False,
            )(q_htd, k_htd, v_htd)
        else:
            out_htd = _splash_local(q_htd, k_htd, v_htd)
    except (RuntimeError, NotImplementedError) as exc:
        _mark_pallas_tpu_unavailable(exc, scope="SplashAttention")
        return _reference()
    out = jnp.swapaxes(out_htd, 1, 2)
    if pad_d:
        out = out[..., :D]
    return out.astype(q.dtype)


def _resolve_tiled_attn_blocks(
    T: int,
    block_q: Optional[int] = None,
    block_kv: Optional[int] = None,
) -> tuple[int, int]:
    """Resolve safe default tiled attention blocks.

    Defaults 128/128 keep the fp32 logits tile small on v5e's 16 MiB VMEM
    (B_local=4,H=4,G=3: 4*4*3*128*128*4 = 3.15 MiB vs 25.2 MiB for 256/512,
    which exceeded VMEM and risked OOM). Explicit overrides are honored (v6e
    32 MiB VMEM can opt into larger tiles).
    """
    T_eff = max(1, int(T))
    bq = int(block_q) if (block_q is not None and int(block_q) > 0) else 128
    bkv = int(block_kv) if (block_kv is not None and int(block_kv) > 0) else 128
    bq = max(1, min(bq, T_eff))
    bkv = max(1, min(bkv, T_eff))
    return bq, bkv


def tiled_causal_gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    block_q: Optional[int] = None,
    block_kv: Optional[int] = None,
    scale: Optional[float] = None,
    sink_logit: Optional[jax.Array] = None,
) -> jax.Array:
    """Pure-XLA tiled causal GQA FlashAttention (no ``[B, H, T, T]`` materialization).

    Args:
        q: ``(B, T, H, D)`` queries.
        k: ``(B, T, H_kv, D)`` keys (``H % H_kv == 0``).
        v: ``(B, T, H_kv, D)`` values.
        block_q: query tile size (default 128; safe for v5e 16 MiB VMEM).
        block_kv: key/value tile size (default 128; safe for v5e 16 MiB VMEM).
        scale: optional logit scale (default ``D ** -0.5``, matching SDPA).
        sink_logit: optional ``(H,)`` zero-KV learnable sink logit (arXiv:2508.10925).

    Streams ``(B, H, block_q, block_kv)`` score tiles through a static KV-block
    ``lax.scan`` with fp32 online-softmax state ``(m, l)``; future KV tiles are
    skipped with ``lax.cond`` so causal work stays triangular. GQA query groups
    share K/V heads without repeating KV tensors in HBM. Supports arbitrary
    ``T`` (tail padded and masked), QK-norm/logit-scale and attn-gate compose
    upstream in :func:`_gqa_attention_p`.
    """
    B, T, H, D = q.shape
    H_kv = int(k.shape[2])
    if H_kv <= 0 or H % H_kv != 0:
        raise ValueError(f"n_heads={H} must be divisible by n_kv_heads={H_kv}")
    if T == 0:
        return jnp.zeros_like(q)
    if scale is None:
        scale = float(D) ** -0.5
    scale_f = jnp.float32(scale)
    bq, bkv = _resolve_tiled_attn_blocks(T, block_q, block_kv)
    n_q = (T + bq - 1) // bq
    n_kv = (T + bkv - 1) // bkv
    Tq = n_q * bq
    Tk = n_kv * bkv
    G = H // H_kv
    s_sink = (
        sink_logit.astype(jnp.float32).reshape(1, H_kv, G, 1)
        if sink_logit is not None
        else None
    )

    q_t = q.reshape(B, T, H_kv, G, D).transpose(0, 2, 3, 1, 4)  # (B, Hkv, G, T, D)
    k_t = jnp.swapaxes(k, 1, 2)  # (B, Hkv, T, D)
    v_t = jnp.swapaxes(v, 1, 2)
    if Tq > T:
        q_t = jnp.pad(q_t, ((0, 0), (0, 0), (0, 0), (0, Tq - T), (0, 0)))
    if Tk > T:
        k_t = jnp.pad(k_t, ((0, 0), (0, 0), (0, Tk - T), (0, 0)))
        v_t = jnp.pad(v_t, ((0, 0), (0, 0), (0, Tk - T), (0, 0)))

    # Blocks laid out along a leading scan axis.
    q_blocks = q_t.reshape(B, H_kv, G, n_q, bq, D).transpose(3, 0, 1, 2, 4, 5)
    k_blocks = k_t.reshape(B, H_kv, n_kv, bkv, D).transpose(2, 0, 1, 3, 4)
    v_blocks = v_t.reshape(B, H_kv, n_kv, bkv, D).transpose(2, 0, 1, 3, 4)
    q_positions = jnp.arange(Tq, dtype=jnp.int32).reshape(n_q, bq)
    k_positions = jnp.arange(Tk, dtype=jnp.int32).reshape(n_kv, bkv)

    def _q_block(carry, inputs):
        q_blk, q_idx, qb = inputs  # (B,Hkv,G,bq,D), (bq,), scalar
        acc0 = jnp.zeros((B, H_kv, G, bq, D), dtype=jnp.float32)
        m0 = jnp.full((B, H_kv, G, bq), -jnp.inf, dtype=jnp.float32)
        l0 = jnp.zeros((B, H_kv, G, bq), dtype=jnp.float32)

        def _kv_step(kv_carry, kv_inputs):
            j, k_blk, v_blk, k_idx = kv_inputs
            # KV block j is needed when its first key index is <= the last
            # query index in this Q block (correct for block_q != block_kv).
            active = (j * bkv) <= (qb * bq + (bq - 1))

            def _compute(c):
                acc, m, l = c
                logits = jnp.einsum(
                    "bhgqd,bhkd->bhgqk",
                    q_blk,
                    k_blk,
                    preferred_element_type=jnp.float32,
                ) * scale_f
                mask = (
                    (k_idx[None, :] <= q_idx[:, None])
                    & (k_idx[None, :] < T)
                    & (q_idx[:, None] < T)
                )
                logits = jnp.where(
                    mask.reshape((1, 1, 1, bq, bkv)),
                    logits,
                    jnp.float32(-jnp.inf),
                )
                block_max = jnp.max(logits, axis=-1)
                new_m = jnp.maximum(m, block_max)
                safe_m = jnp.where(
                    jnp.isfinite(new_m), new_m, jnp.float32(0.0)
                )
                corr = jnp.where(
                    jnp.isfinite(m), jnp.exp(m - safe_m), jnp.float32(0.0)
                )
                p = jnp.exp(logits - safe_m[..., None])
                new_l = l * corr + jnp.sum(p, axis=-1)
                new_acc = acc * corr[..., None] + jnp.einsum(
                    "bhgqk,bhkd->bhgqd",
                    p,
                    v_blk,
                    preferred_element_type=jnp.float32,
                )
                return new_acc, new_m, new_l

            def _skip(c):
                return c

            new_carry = jax.lax.cond(active, _compute, _skip, kv_carry)
            return new_carry, None

        (acc, m, l), _ = jax.lax.scan(
            _kv_step,
            (acc0, m0, l0),
            (jnp.arange(n_kv, dtype=jnp.int32), k_blocks, v_blocks, k_positions),
        )
        valid_q = l > 0
        if s_sink is not None:
            m_safe = jnp.where(valid_q, m, jnp.float32(0.0))
            m_sink = jnp.maximum(m_safe, s_sink)
            corr_s = jnp.exp(m_safe - m_sink)
            l_sink = l * corr_s + jnp.exp(s_sink - m_sink)
            safe_l = jnp.maximum(l_sink, jnp.float32(1e-38))
            out_blk = jnp.where(
                valid_q[..., None], (acc * corr_s[..., None]) / safe_l[..., None], 0.0
            )
        else:
            safe_l = jnp.where(valid_q, l, jnp.float32(1.0))
            out_blk = jnp.where(valid_q[..., None], acc / safe_l[..., None], 0.0)
        return carry, out_blk.astype(q.dtype)

    _, out_blocks = jax.lax.scan(
        _q_block,
        jnp.int32(0),
        (q_blocks, q_positions, jnp.arange(n_q, dtype=jnp.int32)),
    )
    out = out_blocks.transpose(1, 2, 3, 0, 4, 5).reshape(B, H_kv, G, Tq, D)
    out = out.transpose(0, 3, 1, 2, 4).reshape(B, Tq, H, D)[:, :T, :, :]
    return out


def _causal_gqa_attention_with_sink_ref(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    sink_logit: jax.Array,
) -> jax.Array:
    """Exact zero-KV sink causal GQA attention (FP32 scores/LSE, exact gradients).

    Computes ``O_sink = sigmoid(LSE - s_sink) * O_raw`` directly via ``logaddexp``
    so both forward and backward (``dq, dk, dv, dsink``) are exact without relying
    on ``dot_product_attention(return_residual=True)`` (whose custom VJP ignores
    ``d_lse``).
    """
    B, T, H, D = q.shape
    H_kv = int(k.shape[2])
    G = H // H_kv
    scale = jnp.float32(float(D) ** -0.5)
    qf = q.reshape(B, T, H_kv, G, D).transpose(0, 2, 3, 1, 4).astype(jnp.float32)
    kf = k.transpose(0, 2, 1, 3).astype(jnp.float32)
    vf = v.transpose(0, 2, 1, 3).astype(jnp.float32)
    scores = jnp.einsum("bhgqd,bhkd->bhgqk", qf, kf) * scale
    idx = jnp.arange(T, dtype=jnp.int32)
    causal = idx[None, :] <= idx[:, None]
    scores = jnp.where(causal[None, None, None, :, :], scores, jnp.float32(-jnp.inf))
    lse = jax.scipy.special.logsumexp(scores, axis=-1)
    s_sink = sink_logit.astype(jnp.float32).reshape(1, H_kv, G, 1)
    lse_sink = jnp.logaddexp(lse, s_sink)
    probs = jnp.exp(scores - lse_sink[..., None])
    out = jnp.einsum("bhgqk,bhkd->bhgqd", probs, vf)
    return out.transpose(0, 3, 1, 2, 4).reshape(B, T, H, D).astype(q.dtype)


# Defensive alias for callers importing the underscored helper name.
_tiled_causal_gqa_attention = tiled_causal_gqa_attention


# Test hook: force the SplashAttention dispatch path on non-TPU backends (CPU
# interpret mode) so the kernel math can be parity-checked without TPU hardware.
# Leave False in production; the TPU gate below is unchanged when this is False.
_SPLASH_INTERPRET_FORCE = False


def _gqa_attention_p(
    p: dict[str, jax.Array],
    cfg: ModelConfig,
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    compute_dtype: jnp.dtype,
    v_residual: Optional[jax.Array] = None,
    v_res_lambda: Optional[jax.Array] = None,
    return_v: bool = False,
    use_splash_attn: bool = False,
    splash_pad_head_dim: bool = True,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    delta_erasure_logit: Optional[jax.Array] = None,
    delta_prev_p: Optional[jax.Array] = None,
    has_delta_prev_p: Optional[Any] = None,
    return_delta_p: bool = False,
    da_k_bank: Optional[jax.Array] = None,
    da_v_bank: Optional[jax.Array] = None,
    da_valid: Optional[jax.Array] = None,
    da_bias: Optional[jax.Array] = None,
    return_da_kv: bool = False,
) -> Any:
    """GQAAttention forward (non-fused reference path) on relative-key params.

    Supports all v1/v2/v4/v5 features: per-head QK-norm, 3-slot Pre-RoPE GQA
    Depth-Attention, fractional pRoPE, value-residual lerp, Scalable-Softmax
    (SSMax), zero-KV learnable sink logit, DeltaLoop v5 pre-W_O unit-RMS +
    erasure, and gated attention.
    """
    B, T, _ = x.shape
    n_heads = cfg.n_heads
    n_kv_heads = cfg.n_kv_heads
    n_rep = n_heads // n_kv_heads
    head_dim = cfg.head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    qkv = _linear(x, p["qkv_proj.weight"], None, compute_dtype)
    q_raw, k_raw, v_raw = jnp.split(qkv, (q_dim, q_dim + kv_dim), axis=-1)

    if cfg.per_head_qk_norm:
        q_n = _per_head_rms_norm(
            q_raw.reshape(B, T, n_heads, head_dim), p["q_norm.weight"], cfg.norm_eps
        )
        k_n = _per_head_rms_norm(
            k_raw.reshape(B, T, n_kv_heads, head_dim), p["k_norm.weight"], cfg.norm_eps
        )
    else:
        q_n = _rms_norm(
            q_raw.reshape(B, T, n_heads, head_dim), p["q_norm.weight"], cfg.norm_eps
        )
        k_n = _rms_norm(
            k_raw.reshape(B, T, n_kv_heads, head_dim), p["k_norm.weight"], cfg.norm_eps
        )
    v_cur = v_raw.reshape(B, T, n_kv_heads, head_dim)

    # Capture pre-DA, pre-RoPE (k_n, v_cur) for the 3-slot Depth-Attention bank.
    da_kv_out = (k_n, v_cur) if return_da_kv else None

    if (
        da_k_bank is not None
        and da_v_bank is not None
        and da_valid is not None
        and da_bias is not None
    ):
        q_grp = jnp.mean(
            q_n.reshape(B, T, n_kv_heads, n_rep, head_dim), axis=3
        )  # (B, T, H_kv, D)
        cand_k = jnp.concatenate([da_k_bank, k_n[None, ...]], axis=0)  # (4, B, T, H_kv, D)
        cand_v = jnp.concatenate([da_v_bank, v_cur[None, ...]], axis=0)  # (4, B, T, H_kv, D)
        cand_valid = jnp.concatenate(
            [da_valid.astype(jnp.bool_), jnp.ones((1,), dtype=jnp.bool_)], axis=0
        )  # (4,)
        scores_da = (
            jnp.sum(
                cand_k.astype(jnp.float32) * q_grp.astype(jnp.float32)[None, ...],
                axis=-1,
            )
            / math.sqrt(float(head_dim))
        )  # (4, B, T, H_kv)
        logits_da = scores_da + da_bias.astype(jnp.float32)[:, None, None, None]
        logits_da = jnp.where(
            cand_valid[:, None, None, None], logits_da, jnp.float32(-jnp.inf)
        )
        w_da = jax.nn.softmax(logits_da, axis=0)[..., None]  # (4, B, T, H_kv, 1)
        k_n = jnp.sum(w_da * cand_k.astype(jnp.float32), axis=0).astype(k_n.dtype)
        v_cur = jnp.sum(w_da * cand_v.astype(jnp.float32), axis=0).astype(v_cur.dtype)

    q = _apply_rope(q_n, cos, sin)  # (B, T, H, D)
    k = _apply_rope(k_n, cos, sin)  # (B, T, H_kv, D)
    v = v_cur

    v_raw_out = v if return_v else None

    if v_residual is not None and v_res_lambda is not None:
        v_dtype = v.dtype
        lam = v_res_lambda.astype(jnp.float32)
        v_f = v.astype(jnp.float32)
        v = (v_f + lam * (v_residual.astype(jnp.float32) - v_f)).astype(v_dtype)  # fp32 lerp(v, v_0, lam)

    if bool(getattr(cfg, "use_ssmax", False)) and "ssmax_s" in p:
        pos = jnp.arange(T, dtype=jnp.float32)
        log_n = jnp.log(pos + 2.0)[None, :, None, None]  # (1, T, 1, 1)
        s_h = jax.nn.softplus(p["ssmax_s"].astype(jnp.float32))[None, None, :, None]  # (1, 1, H, 1)
        q = (q.astype(jnp.float32) * (s_h * log_n)).astype(q.dtype)

    sink_logit = (
        p["sink_logit"]
        if (bool(getattr(cfg, "use_sink_logit", False)) and "sink_logit" in p)
        else None
    )

    attn_mode = str(attn_backend or "auto").lower()
    if attn_mode not in ("auto", "sdpa", "tiled_xla", "splash"):
        raise ValueError(
            f"Unknown attn_backend {attn_backend!r}. Expected one of "
            "'auto', 'sdpa', 'tiled_xla', 'splash'."
        )
    splash_interpret = bool(_SPLASH_INTERPRET_FORCE) and jax.default_backend() != "tpu"
    want_splash = False
    want_tiled = False
    if attn_mode == "splash":
        want_splash = True
    elif attn_mode == "tiled_xla":
        want_tiled = True
    elif attn_mode == "auto":
        if use_splash_attn:
            want_splash = True
        elif jax.default_backend() == "tpu" and T >= 512:
            want_tiled = True

    if sink_logit is not None:
        if want_tiled or (jax.default_backend() == "tpu" and T >= 256 and attn_mode != "sdpa"):
            out = tiled_causal_gqa_attention(
                q,
                k,
                v,
                block_q=attn_block_q,
                block_kv=attn_block_kv,
                sink_logit=sink_logit,
            )
        else:
            out = _causal_gqa_attention_with_sink_ref(q, k, v, sink_logit)
    elif (
        want_splash
        and (jax.default_backend() == "tpu" or _SPLASH_INTERPRET_FORCE)
        and ((T >= 256 and T % 128 == 0) or _SPLASH_INTERPRET_FORCE)
        and n_heads % n_kv_heads == 0
    ):
        if splash_pad_head_dim:
            out = _splash_causal_gqa_attention(q, k, v, interpret=splash_interpret)  # (B, T, H, D)
        else:
            out = _splash_causal_gqa_attention(
                q, k, v, interpret=splash_interpret, pad_head_dim=False
            )  # (B, T, H, D)
    elif want_tiled:
        out = tiled_causal_gqa_attention(
            q, k, v, block_q=attn_block_q, block_kv=attn_block_kv
        )
    else:
        out = jax.nn.dot_product_attention(q, k, v, is_causal=True)  # (B, T, H, D)

    delta_p_cur: Optional[jax.Array] = None
    if delta_erasure_logit is not None:
        u_f = out.astype(jnp.float32)
        u_unit = u_f * jax.lax.rsqrt(jnp.mean(u_f * u_f, axis=-1, keepdims=True) + 1e-6)
        delta_p_cur = u_unit.astype(out.dtype)
        if delta_prev_p is not None:
            beta = (
                2.0 * jax.nn.sigmoid(delta_erasure_logit.astype(jnp.float32))
            )[None, None, :, None]
            p_f = delta_prev_p.astype(jnp.float32)
            proj_coeff = jnp.mean(u_unit * p_f, axis=-1, keepdims=True)
            u_erased = u_unit - beta * proj_coeff * p_f
            if has_delta_prev_p is not None:
                u_unit = jnp.where(jnp.asarray(has_delta_prev_p, dtype=jnp.bool_), u_erased, u_unit)
            else:
                u_unit = u_erased
        out = u_unit.astype(out.dtype)

    if cfg.use_gated_attn:
        # Gate logits in FP32; input is `x` (attn_in), same as GQAAttention.forward.
        gate = jax.nn.sigmoid(
            _linear(x, p["gate_proj.weight"], p["gate_proj.bias"], jnp.float32)
        )  # (B, T, H)
        out = out * gate[..., None].astype(out.dtype)

    out = out.reshape(B, T, q_dim)
    proj = _linear(out, p["o_proj.weight"], None, compute_dtype)
    if not (return_v or return_delta_p or return_da_kv):
        return proj
    if return_v and not (return_delta_p or return_da_kv):
        return proj, v_raw_out
    return proj, v_raw_out, delta_p_cur, da_kv_out


def _gqa_attention(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    compute_dtype: jnp.dtype,
    **kw: Any,
) -> Any:
    """Prefix-keyed wrapper around :func:`_gqa_attention_p` (flat-param interface)."""
    p = {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}
    return _gqa_attention_p(p, cfg, x, cos, sin, compute_dtype, **kw)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------


def _block_forward_p(
    p: dict[str, jax.Array],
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
    splash_pad_head_dim: bool = True,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    has_residual: Any = True,
    x0_unit: Optional[jax.Array] = None,
    delta_prev_p: Optional[jax.Array] = None,
    has_delta_prev_p: Optional[Any] = None,
    return_delta_p: bool = False,
    da_k_bank: Optional[jax.Array] = None,
    da_v_bank: Optional[jax.Array] = None,
    da_valid: Optional[jax.Array] = None,
    return_da_kv: bool = False,
    loop_idx: Any = 0,
) -> Any:
    """TransformerBlock.forward_residual (non-fused path) on relative-key params.

    Supports all v1/v2/v4/v5 block features: Canon-A/C, OLT, Proj-SpheretNorm,
    X0R read-only anchor injection, Depth-Attention, DeltaLoop v4/v5, PowLU,
    LC-MoA, and UnitRMSNorm.
    """
    use_canon = cfg.use_canon_ac and is_core
    use_olt = bool(getattr(cfg, "use_olt", False)) and is_core
    use_proj_sph = bool(getattr(cfg, "use_proj_spheretnorm", False)) and is_core
    use_deltaloop = bool(getattr(cfg, "use_deltaloop", False)) and is_core
    use_deltaloop_v5 = bool(getattr(cfg, "deltaloop_v5", False)) and use_deltaloop
    use_powlu = bool(getattr(cfg, "use_powlu", False))
    use_lc_moa = bool(getattr(cfg, "use_lc_moa", False)) and is_core
    unit_rms = bool(getattr(cfg, "use_unit_rms_norm", False))
    use_x0r_here = (
        bool(getattr(cfg, "use_x0r", False))
        and ("x0r_beta" in p)
        and (x0_unit is not None)
    )
    use_da = bool(getattr(cfg, "use_depth_attention", False)) and is_core

    def _entry_no_res(h_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        r_out = h_in
        if use_x0r_here:
            assert x0_unit is not None
            res_rms = jnp.sqrt(
                jnp.mean(
                    jax.lax.stop_gradient(r_out).astype(jnp.float32) ** 2,
                    axis=-1,
                    keepdims=True,
                )
                + 1e-6
            )
            m_in = (
                r_out.astype(jnp.float32)
                + p["x0r_beta"].astype(jnp.float32) * res_rms * x0_unit.astype(jnp.float32)
            ).astype(r_out.dtype)
            a_in = _rms_norm(
                m_in, p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
            )
        else:
            a_in = _rms_norm(
                r_out, p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
            )
        return a_in, r_out

    if use_proj_sph:
        def _entry_with_res(h_in: jax.Array, res_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            if use_x0r_here:
                assert x0_unit is not None
                _, r_out = _proj_spheretnorm_add_rms_norm(
                    h_in, res_in, None, olt_eps=1e-6, norm_eps=cfg.norm_eps
                )
                m_in = (
                    r_out.astype(jnp.float32)
                    + p["x0r_beta"].astype(jnp.float32) * x0_unit.astype(jnp.float32)
                ).astype(r_out.dtype)
                a_in = _rms_norm(
                    m_in, p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
                )
            else:
                eff_w = _effective_norm_weight(
                    p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
                )
                a_in, r_out = _proj_spheretnorm_add_rms_norm(
                    h_in, res_in, eff_w, olt_eps=1e-6, norm_eps=cfg.norm_eps
                )
            return a_in, r_out

        if isinstance(has_residual, bool):
            attn_in, res = _entry_with_res(hidden, residual) if has_residual else _entry_no_res(hidden)
        else:
            attn_in, res = jax.lax.cond(
                jnp.asarray(has_residual, dtype=jnp.bool_),
                lambda args: _entry_with_res(args[0], args[1]),
                lambda args: _entry_no_res(args[0]),
                (hidden, residual),
            )
    else:
        res = hidden + residual
        if use_x0r_here:
            assert x0_unit is not None
            res_rms = jnp.sqrt(
                jnp.mean(
                    jax.lax.stop_gradient(res).astype(jnp.float32) ** 2,
                    axis=-1,
                    keepdims=True,
                )
                + 1e-6
            )
            m_in = (
                res.astype(jnp.float32)
                + p["x0r_beta"].astype(jnp.float32) * res_rms * x0_unit.astype(jnp.float32)
            ).astype(res.dtype)
            attn_in = _rms_norm(
                m_in, p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
            )
        else:
            attn_in = _rms_norm(
                res, p["attn_norm.weight"], cfg.norm_eps, scale=attn_scale, unit_rms=unit_rms
            )

    if use_canon:
        conv_out = _causal_dw_conv1d(
            attn_in,
            p["canon_a.dw_conv.weight"],
            p["canon_a.dw_conv.bias"],
            eot_mask,
            4,
        )
        attn_in = attn_in + conv_out

    attn_p = {k[len("attn."):]: v for k, v in p.items() if k.startswith("attn.")}
    erasure_logit = p["delta_erasure_logit"] if (use_deltaloop_v5 and "delta_erasure_logit" in p) else None
    want_dp = bool(return_delta_p and use_deltaloop_v5)
    want_da = bool(return_da_kv)
    da_bias = p["da_bias"] if (use_da and "da_bias" in p) else None

    attn_result = _gqa_attention_p(
        attn_p,
        cfg,
        attn_in,
        cos,
        sin,
        compute_dtype,
        v_residual=v_residual,
        v_res_lambda=v_res_lambda,
        return_v=return_v,
        use_splash_attn=use_splash_attn,
        splash_pad_head_dim=splash_pad_head_dim,
        attn_backend=attn_backend,
        attn_block_q=attn_block_q,
        attn_block_kv=attn_block_kv,
        delta_erasure_logit=erasure_logit,
        delta_prev_p=delta_prev_p if use_deltaloop_v5 else None,
        has_delta_prev_p=has_delta_prev_p if use_deltaloop_v5 else None,
        return_delta_p=want_dp,
        da_k_bank=da_k_bank if use_da else None,
        da_v_bank=da_v_bank if use_da else None,
        da_valid=da_valid if use_da else None,
        da_bias=da_bias,
        return_da_kv=want_da,
    )
    delta_p_cur: Optional[jax.Array] = None
    da_kv_cur: Optional[tuple[jax.Array, jax.Array]] = None
    if return_v and not (want_dp or want_da):
        attn_out, v_out = attn_result
    elif want_dp or want_da:
        attn_out, v_out, delta_p_cur, da_kv_cur = attn_result
    else:
        attn_out = attn_result
        v_out = None

    # DeltaLoop (arXiv:2612.22671) deletes core post_attn_norm so Peri-LN does not
    # re-normalize away the channel gate g^(r) and Loop-muP scale s_l.
    # P0-7: post_attn_norm / post_ffn_norm keep unit_rms=False to preserve Loop-muP init.
    if cfg.use_peri_ln and not use_deltaloop:
        attn_out = _rms_norm(attn_out, p["post_attn_norm.weight"], cfg.norm_eps)

    if use_deltaloop:
        # rank-16 channel gate g^(r) in (0, 2)^dim + Loop-muP scale s_l.
        g_ch = 2.0 * jax.nn.sigmoid(
            _linear(
                jax.nn.silu(_linear(attn_in, p["delta_gate_down.weight"], None, compute_dtype)),
                p["delta_gate_up.weight"],
                p["delta_gate_up.bias"],
                compute_dtype,
            )
        )
        if use_deltaloop_v5:
            s_eff = jax.nn.softplus(p["delta_loop_scale"].astype(jnp.float32)).astype(attn_out.dtype)
        else:
            s_eff = jnp.clip(p["delta_loop_scale"], 0.0, 2.0).astype(attn_out.dtype)
        attn_out = attn_out * g_ch.astype(attn_out.dtype) * s_eff

    if use_proj_sph:
        eff_ffn_w = _effective_norm_weight(
            p["ffn_norm.weight"], cfg.norm_eps, scale=ffn_scale, unit_rms=unit_rms
        )
        ffn_in, res = _proj_spheretnorm_add_rms_norm(
            attn_out, res, eff_ffn_w, olt_eps=1e-6, norm_eps=cfg.norm_eps
        )
    else:
        if use_olt:
            attn_out = _olt_tangential_project(attn_out, res)
        res = res + attn_out
        ffn_in = _rms_norm(
            res, p["ffn_norm.weight"], cfg.norm_eps, scale=ffn_scale, unit_rms=unit_rms
        )

    if use_canon:
        conv_out = _causal_dw_conv1d(
            ffn_in,
            p["canon_c.dw_conv.weight"],
            p["canon_c.dw_conv.bias"],
            eot_mask,
            4,
        )
        ffn_in = ffn_in + conv_out

    gate_up = _linear(ffn_in, p["ffn.gate_up_proj.weight"], None, compute_dtype)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    if use_lc_moa and "ffn.moa_router.weight" in p:
        r_feat = jnp.full(
            ffn_in.shape[:-1] + (1,),
            jnp.log(jnp.asarray(loop_idx, dtype=jnp.float32) + 1.0),
            dtype=ffn_in.dtype,
        )
        router_in = jnp.concatenate([ffn_in, r_feat], axis=-1)
        w_moa = jax.nn.softmax(
            _linear(
                router_in,
                p["ffn.moa_router.weight"],
                p["ffn.moa_router.bias"],
                compute_dtype,
            ).astype(jnp.float32),
            axis=-1,
        ).astype(gate_up.dtype)
        ffn_act = (
            w_moa[..., 0:1] * _powlu_m3_gated(gate, up)
            + w_moa[..., 1:2] * (jax.nn.sigmoid(gate) * up)
            + w_moa[..., 2:3] * (jnp.clip(jax.nn.relu(gate), 0.0, 6.0) * up)
        )
    elif use_powlu:
        ffn_act = _powlu_m3_gated(gate, up)
    else:
        ffn_act = jax.nn.silu(gate) * up
    ffn_out = _linear(ffn_act, p["ffn.down_proj.weight"], None, compute_dtype)

    if cfg.use_peri_ln:
        ffn_out = _rms_norm(ffn_out, p["post_ffn_norm.weight"], cfg.norm_eps)

    if use_olt or use_proj_sph:
        ffn_out = _olt_tangential_project(ffn_out, res)

    if not (return_v or return_delta_p or return_da_kv):
        return ffn_out, res
    if return_v and not (return_delta_p or return_da_kv):
        return ffn_out, res, v_out
    return ffn_out, res, v_out, delta_p_cur, da_kv_cur


def _block_forward_residual(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    hidden: jax.Array,
    residual: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    compute_dtype: jnp.dtype,
    **kw: Any,
) -> Any:
    """Prefix-keyed wrapper around :func:`_block_forward_p` (flat-param interface)."""
    p = {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}
    return _block_forward_p(p, cfg, hidden, residual, cos, sin, compute_dtype, **kw)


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
    loop_idx: Optional[Any] = None,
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
        r_c = jnp.minimum(jnp.asarray(loop_idx, dtype=jnp.int32), cap - 1)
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
    """PreludeGate.forward_with_prelude (non-fused). Returns FP32-lerped hidden state."""
    h_in = h + residual
    h_n = _rms_norm(h_in, params["prelude_gate.h_norm.weight"], cfg.norm_eps)
    w = params["prelude_gate.gate_proj.weight"]  # (dim, 2*dim)
    g = jax.nn.sigmoid(_linear(h_n, w[:, : cfg.dim], None, compute_dtype) + p_logit)
    out_dtype = h_in.dtype
    h_in_f = h_in.astype(jnp.float32)
    return (h_in_f + g.astype(jnp.float32) * (h_prelude.astype(jnp.float32) - h_in_f)).astype(out_dtype)


# ---------------------------------------------------------------------------
# Conformal-G2 step conditioner (v4 / v5 stationary)
# ---------------------------------------------------------------------------


def _conformal_g2_decay(
    params: dict[str, jax.Array],
    loop_idx: Any,
    decay_floor: float = 0.0,
    stationary: bool = False,
) -> jax.Array:
    """``max(exp(-softplus(decay_raw) * 0.72134752 * loop_idx), decay_floor)`` (FP32 scalar).

    In v5 stationary mode (``stationary=True`` or ``step_cond.decay_raw`` absent),
    returns exact ``1.0`` for every loop index.
    """
    if stationary or ("step_cond.decay_raw" not in params):
        return jnp.float32(1.0)
    rate = jax.nn.softplus(params["step_cond.decay_raw"].astype(jnp.float32)) * 0.72134752
    dec = jnp.exp(-rate * jnp.asarray(loop_idx, dtype=jnp.float32))
    floor = float(decay_floor)
    if floor > 0.0:
        dec = jnp.maximum(dec, jnp.asarray(floor, dtype=jnp.float32))
    return dec


def _conformal_g2_get_scales(
    params: dict[str, jax.Array], cfg: ModelConfig, loop_idx: int
) -> tuple[jax.Array, jax.Array]:
    """ConformalG2StepConditioner.get_scales: ``(attn_scales, ffn_scales)`` each
    ``(n_core_layers, dim)`` FP32, group-tied G=2 halves."""
    stationary = bool(getattr(cfg, "conformal_g2_stationary", False))
    decay_floor = float(getattr(cfg, "conformal_decay_floor", 0.0))
    dec = _conformal_g2_decay(params, loop_idx, decay_floor=decay_floor, stationary=stationary)
    half = cfg.dim // 2
    a_g = 1.0 + 0.5 * jnp.tanh(params["step_cond.attn_delta"].astype(jnp.float32)) * dec
    f_g = 1.0 + 0.5 * jnp.tanh(params["step_cond.ffn_delta"].astype(jnp.float32)) * dec

    def expand(g: jax.Array) -> jax.Array:
        return jnp.concatenate(
            [jnp.broadcast_to(g[:, 0:1], (cfg.n_core_layers, half)),
             jnp.broadcast_to(g[:, 1:2], (cfg.n_core_layers, half))],
            axis=-1,
        )

    return expand(a_g), expand(f_g)


def _conformal_g2_blend_prelude(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h: jax.Array,
    h_prelude: jax.Array,
    loop_idx: Any,
    p_unit: Optional[jax.Array] = None,
) -> jax.Array:
    """ConformalG2StepConditioner.blend_prelude (r==0 -> identity).

    Supports both v4 decaying FP32 lerp (``conformal_g2_stationary=False``) and
    v5 strictly stationary energy-balanced spherical blend (``conformal_g2_stationary=True``).
    """
    stationary = bool(getattr(cfg, "conformal_g2_stationary", False))
    half = cfg.dim // 2
    out_dtype = h.dtype
    sig_p = jax.nn.sigmoid(params["step_cond.prelude_logit"].astype(jnp.float32))
    if stationary:
        c_g = 0.95 * sig_p
        b_g = jnp.sqrt(jnp.maximum(1.0 - c_g * c_g, 1e-4))
        c_vec = jnp.concatenate(
            [jnp.broadcast_to(c_g[0:1], (half,)), jnp.broadcast_to(c_g[1:2], (half,))],
            axis=0,
        )
        b_vec = jnp.concatenate(
            [jnp.broadcast_to(b_g[0:1], (half,)), jnp.broadcast_to(b_g[1:2], (half,))],
            axis=0,
        )
        h_f = h.astype(jnp.float32)
        if p_unit is None:
            p_f = h_prelude.astype(jnp.float32)
            p_u = p_f * jax.lax.rsqrt(jnp.mean(p_f * p_f, axis=-1, keepdims=True) + 1e-6)
        else:
            p_u = p_unit.astype(jnp.float32)
        h_u = h_f * jax.lax.rsqrt(jnp.mean(h_f * h_f, axis=-1, keepdims=True) + 1e-6)
        blended = c_vec * h_u + b_vec * p_u
        blended = blended * jax.lax.rsqrt(
            jnp.mean(blended * blended, axis=-1, keepdims=True) + 1e-6
        )
        return jnp.where(jnp.asarray(loop_idx) == 0, h, blended.astype(out_dtype))

    decay_floor = float(getattr(cfg, "conformal_decay_floor", 0.0))
    dec = _conformal_g2_decay(params, loop_idx, decay_floor=decay_floor, stationary=False)
    g = sig_p * dec  # (2,)
    g_vec = jnp.concatenate(
        [jnp.broadcast_to(g[0:1], (half,)), jnp.broadcast_to(g[1:2], (half,))], axis=0
    )
    blended = (
        h.astype(jnp.float32)
        + g_vec.astype(jnp.float32) * (h_prelude.astype(jnp.float32) - h.astype(jnp.float32))
    ).astype(out_dtype)
    return jnp.where(jnp.asarray(loop_idx) == 0, h, blended)


def _conformal_g2_apply_exit_rotation(
    params: dict[str, jax.Array],
    h: jax.Array,
    loop_idx: int,
    decay_floor: float = 0.0,
    stationary: bool = False,
) -> jax.Array:
    """ConformalG2StepConditioner.apply_exit_rotation: strictly orthogonal planar
    Givens rotation Q(r) on interleaved even/odd channel pairs, FP32 compute."""
    dec = _conformal_g2_decay(params, loop_idx, decay_floor=decay_floor, stationary=stationary)
    theta = (params["step_cond.rot_omega"].astype(jnp.float32) * dec).astype(jnp.float32)
    c = jnp.cos(theta)
    s = jnp.sin(theta)
    hf = h.astype(jnp.float32)
    x0 = hf[..., 0::2]
    x1 = hf[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    out = jnp.stack((y0, y1), axis=-1).reshape(hf.shape)
    return out.astype(h.dtype)


# ---------------------------------------------------------------------------
# Engram v4 / v5 PLE site (multi-site vector-gated injection, zero dw_conv)
# ---------------------------------------------------------------------------


def _ple_precompute_v(
    params: dict[str, jax.Array],
    prefix: str,
    engram: jax.Array,
    compute_dtype: jnp.dtype,
    cfg: Optional[ModelConfig] = None,
) -> jax.Array:
    """EngramPLESite.precompute_v: ``engram / sqrt(engram_dim)`` for v5 pre-proj PLE,
    or ``out_proj(engram)`` for v4 post-proj PLE."""
    pre_proj = (
        bool(getattr(cfg, "engram_pre_proj_ple", False))
        if cfg is not None
        else ((prefix + "out_norm.weight") in params)
    )
    if pre_proj:
        inv_sqrt_e = 1.0 / math.sqrt(max(1, int(engram.shape[-1])))
        e = engram.astype(compute_dtype)
        return e * jnp.asarray(inv_sqrt_e, dtype=e.dtype)
    return _linear(engram, params[prefix + "out_proj.weight"], None, compute_dtype)


def _ple_forward_residual(
    params: dict[str, jax.Array],
    prefix: str,
    cfg: ModelConfig,
    delta: jax.Array,
    residual: jax.Array,
    v_pre: jax.Array,
    decay_factor: Optional[jax.Array] = None,
    compute_dtype: Optional[jnp.dtype] = None,
) -> tuple[jax.Array, jax.Array]:
    """EngramPLESite.forward_residual (non-fused). Returns ``(out, h)`` where
    ``h = delta + residual``.

    - v4 (``engram_pre_proj_ple=False``): ``sigmoid(gate_proj(h_n)) * v_pre * decay_factor``
    - v5 (``engram_pre_proj_ple=True``): ``decay_factor * RMSNorm(out_proj(GELU(gate_proj(h_n)) * v_pre))``
    """
    h = delta + residual
    h_n = _rms_norm(h, params[prefix + "h_norm.weight"], cfg.norm_eps)
    if bool(getattr(cfg, "engram_pre_proj_ple", False)):
        mm_dtype = h_n.dtype if compute_dtype is None else compute_dtype
        v_h = v_pre.astype(h_n.dtype)
        g = jax.nn.gelu(
            _linear(
                h_n,
                params[prefix + "gate_proj.weight"],
                params[prefix + "gate_proj.bias"],
                mm_dtype,
            ),
            approximate=False,
        )
        out = _linear(g * v_h, params[prefix + "out_proj.weight"], None, mm_dtype)
        out_norm_k = prefix + "out_norm.weight"
        if out_norm_k in params:
            out = _rms_norm(out, params[out_norm_k], cfg.norm_eps)
        if decay_factor is not None:
            out = out * decay_factor.astype(out.dtype)
        return out, h

    gate = jax.nn.sigmoid(
        _linear(h_n, params[prefix + "gate_proj.weight"], params[prefix + "gate_proj.bias"], jnp.float32)
    )
    out_f = gate.astype(jnp.float32) * v_pre.astype(jnp.float32)
    if decay_factor is not None:
        out_f = out_f * decay_factor.astype(jnp.float32)
    return out_f.astype(h_n.dtype), h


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
    ang = jnp.asarray(r, dtype=jnp.float32) * freqs  # (32,)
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


def _build_spelling_bee_pos_rope(n_bytes: int, dim: int) -> tuple[jax.Array, jax.Array]:
    """Byte-position RoPE tables ``(cos, sin)`` of shape ``(n_bytes, dim // 2)``."""
    half = dim // 2
    inv_freq = 1.0 / (
        1000.0 ** (jnp.arange(0, half, dtype=jnp.float32) / max(1, half))
    )
    pos = jnp.arange(n_bytes, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)
    return jnp.cos(freqs), jnp.sin(freqs)


def _embed_tokens(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    compute_dtype: jnp.dtype,
    *,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
) -> jax.Array:
    tok = params["tok_emb.weight"][input_ids]  # (B, T, d_emb)
    h = _linear(tok, params["emb_proj_in.weight"], None, compute_dtype)
    if (
        bool(getattr(cfg, "use_spelling_bee", False))
        and sb_byte_ids is not None
        and sb_byte_mask is not None
        and "spelling_bee_emb.weight" in params
    ):
        n_bytes = int(sb_byte_ids.shape[1])
        sb_cos, sb_sin = _build_spelling_bee_pos_rope(n_bytes, cfg.dim)
        b_ids = sb_byte_ids[input_ids].astype(jnp.int32)  # (B, T, L)
        b_mask = sb_byte_mask[input_ids].astype(jnp.bool_)  # (B, T, L)
        b_emb = params["spelling_bee_emb.weight"][b_ids].astype(compute_dtype)
        b_emb = _apply_rope(
            b_emb, sb_cos[None, None, :, :], sb_sin[None, None, :, :]
        )
        m_f = b_mask.astype(jnp.float32)[..., None]  # (B, T, L, 1)
        m_sum = jnp.sum(m_f, axis=-2)  # (B, T, 1)
        b_mean = (
            jnp.sum(b_emb.astype(jnp.float32) * m_f, axis=-2)
            / jnp.maximum(m_sum, 1.0)
        ).astype(h.dtype)
        has_bytes = (m_sum > 0.0).astype(h.dtype)
        sb_normed = _rms_norm(b_mean, params["spelling_bee_norm.weight"], cfg.norm_eps)
        h = h + params["spelling_bee_gamma"].astype(h.dtype) * sb_normed * has_bytes
    return h


def _project_normed_and_emb(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h: jax.Array,
    compute_dtype: jnp.dtype,
    *,
    hadasmooth_folded: bool = False,
) -> tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Return ``(normed_unrotated, h_emb, q_emb)`` using Wave 3 B-4 unrotated-normed HadaSmooth.

    ``normed`` stays UNROTATED everywhere; when ``cfg.use_hadasmooth`` is enabled
    (and not folded offline), the fixed block-Hadamard matrix is applied to the
    projection weights ``emb_proj_out.weight`` and ``emb_proj_quad.weight`` so
    ``X (W H)^T == (X H) W^T`` identically.
    """
    unit_rms = bool(getattr(cfg, "use_unit_rms_norm", False))
    normed = _rms_norm(h, params["final_norm.weight"], cfg.norm_eps, unit_rms=unit_rms)
    eff_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
    use_hs = bool(getattr(cfg, "use_hadasmooth", False)) and (not eff_folded)
    if use_hs:
        h_blk = build_block_hadamard_matrix(cfg.dim)
        w_out = _hadasmooth_weight(params["emb_proj_out.weight"], h_blk, compute_dtype)
    else:
        h_blk = None
        w_out = params["emb_proj_out.weight"]
    h_emb = _linear(normed, w_out, None, compute_dtype)
    q_emb = None
    if getattr(cfg, "use_quad_rbf_head", False) and "emb_proj_quad.weight" in params:
        w_quad = (
            _hadasmooth_weight(params["emb_proj_quad.weight"], h_blk, compute_dtype)
            if (use_hs and h_blk is not None)
            else params["emb_proj_quad.weight"]
        )
        q_emb = _linear(normed, w_quad, None, compute_dtype)
    return normed, h_emb, q_emb


def _project_emb(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h: jax.Array,
    compute_dtype: jnp.dtype,
    *,
    hadasmooth_folded: bool = False,
) -> jax.Array:
    """project_emb_residual with materialized residual: emb_proj_out(final_norm(h))."""
    _, h_emb, _ = _project_normed_and_emb(
        params, cfg, h, compute_dtype, hadasmooth_folded=hadasmooth_folded
    )
    return h_emb


def _project_emb_and_quad(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h: jax.Array,
    compute_dtype: jnp.dtype,
    *,
    hadasmooth_folded: bool = False,
) -> tuple[jax.Array, Optional[jax.Array]]:
    """project_emb_and_quad: ``(h_emb, q_emb)``; ``q_emb`` is None unless Quad-RBF."""
    _, h_emb, q_emb = _project_normed_and_emb(
        params, cfg, h, compute_dtype, hadasmooth_folded=hadasmooth_folded
    )
    return h_emb, q_emb


def _quad_rbf_w_h2(tok_emb_weight: jax.Array, q_dtype: jnp.dtype) -> jax.Array:
    """Signed Hermite-2 Quad-RBF vocab term: ``w^2 - mean_over_vocab(w^2)`` (FP32
    compute, cast to ``q_dtype``), matching ``_project_logits_from_emb`` in model.py."""
    w_f = tok_emb_weight.astype(jnp.float32)
    w_sq = w_f * w_f
    return (w_sq - jnp.mean(w_sq, axis=0, keepdims=True)).astype(q_dtype)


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


def _lookup_engram_v4_with_ema(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    engram_indices: jax.Array,
    engram_signs: Optional[jax.Array],
    rng_key: Optional[jax.Array],
    training: bool,
    out_dtype: jnp.dtype,
) -> tuple[jax.Array, Optional[dict[str, jax.Array]]]:
    """EngramTableV4/v5 lookup with optional strictly-causal EMA zero-mean centering.

    Matches ``EngramTableV4.forward`` in ``engram.py``:
      - ``engram_uni`` gathers RAW uncanonicalized ``input_ids`` (immune to dropout).
      - ``engram_hash`` gathers canonicalized 2-gram/3-gram heads with Count-Sketch signs.
      - When ``engram_ema_zero_mean=True``: subtracts detached ``ema_mean_uni`` /
        ``ema_mean_hash`` BEFORE computing the post-forward EMA update (returns the
        updated FP32 EMA buffers in ``ema_updates`` when ``training=True``).
      - B5 fix: applies dropout to ``hash_vec`` ONLY so dense ``raw_uni`` stays immune.
    """
    raw_uni = params["engram_table.engram_uni.weight"][input_ids]  # (B, T, d_uni)
    table = params["engram_table.engram_hash.weight"]  # (total_hash_rows, d_head)
    gathered = table[engram_indices]  # (B, T, n_heads, d_head)
    if engram_signs is not None:
        gathered = gathered * engram_signs[..., None].astype(gathered.dtype)
    B, T = input_ids.shape[0], input_ids.shape[1]
    n_heads = engram_indices.shape[2]
    d_head = table.shape[1]
    hash_vec = gathered.reshape(B, T, n_heads * d_head)

    ema_updates: Optional[dict[str, jax.Array]] = None
    if (
        bool(getattr(cfg, "engram_ema_zero_mean", False))
        and "engram_table.ema_mean_uni" in params
    ):
        ema_u = params["engram_table.ema_mean_uni"]
        ema_h = params["engram_table.ema_mean_hash"]
        ema_s = params["engram_table.ema_steps"]
        raw_uni_in = raw_uni
        hash_vec_in = hash_vec
        mu_u = jax.lax.stop_gradient(ema_u).astype(raw_uni.dtype)
        mu_h = jax.lax.stop_gradient(ema_h).astype(hash_vec.dtype)
        raw_uni = raw_uni - mu_u
        hash_vec = hash_vec - mu_h
        if training:
            new_steps = jax.lax.stop_gradient(ema_s).astype(jnp.float32) + jnp.float32(1.0)
            rho = jnp.maximum(jnp.float32(1.0) / new_steps, jnp.float32(0.01))
            b_mean_u = jnp.mean(
                jax.lax.stop_gradient(raw_uni_in).astype(jnp.float32), axis=(0, 1)
            )
            b_mean_h = jnp.mean(
                jax.lax.stop_gradient(hash_vec_in).astype(jnp.float32), axis=(0, 1)
            )
            ema_u_f = jax.lax.stop_gradient(ema_u).astype(jnp.float32)
            ema_h_f = jax.lax.stop_gradient(ema_h).astype(jnp.float32)
            ema_updates = {
                "engram_table.ema_mean_uni": ema_u_f + rho * (b_mean_u - ema_u_f),
                "engram_table.ema_mean_hash": ema_h_f + rho * (b_mean_h - ema_h_f),
                "engram_table.ema_steps": new_steps,
            }

    if training and rng_key is not None and cfg.engram_dropout > 0.0:
        keep_prob = 1.0 - cfg.engram_dropout
        mask = jax.random.bernoulli(rng_key, keep_prob, hash_vec.shape)
        hash_vec = hash_vec * mask.astype(hash_vec.dtype) / keep_prob

    engram = jnp.concatenate([raw_uni, hash_vec], axis=-1)
    return engram.astype(out_dtype), ema_updates


def _lookup_engram_v4(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    input_ids: jax.Array,
    engram_indices: jax.Array,
    engram_signs: Optional[jax.Array],
    rng_key: Optional[jax.Array],
    training: bool,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """EngramTableV4 lookup returning the concatenated embedding tensor only."""
    engram, _ = _lookup_engram_v4_with_ema(
        params, cfg, input_ids, engram_indices, engram_signs, rng_key, training, out_dtype
    )
    return engram


# ---------------------------------------------------------------------------
# Exit weights (matches model.py::_get_exit_weights piecewise-linear interp)
# ---------------------------------------------------------------------------


def _get_exit_weights(cfg: ModelConfig, num_loops: int) -> list[float]:
    if num_loops == 1:
        return [1.0]
    cfg_w = [float(w) for w in cfg.exit_weights]
    if len(cfg_w) == num_loops:
        raw = list(cfg_w)
    elif not cfg_w:
        raw = [1.0] * num_loops
    elif len(cfg_w) == 1:
        raw = [cfg_w[0]] * num_loops
    else:
        n_src = len(cfg_w)
        raw = []
        for r in range(num_loops):
            u = float(r) / float(num_loops - 1)
            pos = u * float(n_src - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, n_src - 1)
            frac = pos - float(lo)
            raw.append(cfg_w[lo] * (1.0 - frac) + cfg_w[hi] * frac)
    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    if 0 < r_min_sup < num_loops:
        for i in range(r_min_sup):
            raw[i] = 0.0
    total = sum(raw)
    if total <= 0.0:
        raw = [0.0] * (num_loops - 1) + [1.0]
        total = 1.0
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
    if getattr(cfg, "use_quad_rbf_head", False):
        params["emb_proj_quad.weight"] = normal((d_emb, dim), 1.0 / math.sqrt(dim))
        params["quad_c_det"] = full((), 0.05)
    if bool(getattr(cfg, "use_spelling_bee", False)):
        params["spelling_bee_emb.weight"] = normal((256, dim), std)
        params["spelling_bee_norm.weight"] = ones((dim,))
        params["spelling_bee_gamma"] = full((), 0.1)
    if bool(getattr(cfg, "use_tiered_quad_head", False)):
        tiered_k = min(int(getattr(cfg, "tiered_quad_k", 8192)), cfg.vocab_size)
        if tiered_k > 0:
            params["head_shortlist.weight"] = zeros((tiered_k, dim))

    # --- Transformer blocks ---
    use_deltaloop = bool(getattr(cfg, "use_deltaloop", False))
    deltaloop_v5 = bool(getattr(cfg, "deltaloop_v5", False))
    use_x0r = bool(getattr(cfg, "use_x0r", False))
    use_da = bool(getattr(cfg, "use_depth_attention", False))
    use_sink_logit = bool(getattr(cfg, "use_sink_logit", False))
    use_ssmax = bool(getattr(cfg, "use_ssmax", False))
    use_lc_moa = bool(getattr(cfg, "use_lc_moa", False))
    r_ref = int(getattr(cfg, "loop_mup_r_ref", 0))
    n_core = max(1, int(cfg.n_core_layers))
    mup_scale = (1.0 / (r_ref * math.sqrt(2.0 * n_core))) if r_ref > 0 else None
    ssmax_s_raw = math.log(math.expm1(1.0 / math.log(256.0)))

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
        if use_sink_logit:
            params[prefix + "attn.sink_logit"] = zeros((n_heads,))
        if use_ssmax:
            params[prefix + "attn.ssmax_s"] = full((n_heads,), ssmax_s_raw)
        params[prefix + "ffn_norm.weight"] = ones((dim,))
        params[prefix + "ffn.gate_up_proj.weight"] = normal((2 * d_ff, dim), std)
        params[prefix + "ffn.down_proj.weight"] = normal((dim, d_ff), resid_std)
        if use_lc_moa and is_core:
            params[prefix + "ffn.moa_router.weight"] = zeros((3, dim + 1))
            params[prefix + "ffn.moa_router.bias"] = jnp.array([2.3, 0.0, 0.0], dtype=jnp.float32)
        block_deltaloop = use_deltaloop and is_core
        block_deltaloop_v5 = deltaloop_v5 and block_deltaloop
        if use_peri_ln:
            post_init = depth_factor if depth_scaled else 1.0
            if mup_scale is not None and is_core:
                post_init = mup_scale
            # DeltaLoop deletes core post_attn_norm (Peri-LN would renormalize away
            # the channel gate and Loop-muP scale); post_ffn_norm always present.
            if not block_deltaloop:
                params[prefix + "post_attn_norm.weight"] = full((dim,), post_init)
            params[prefix + "post_ffn_norm.weight"] = full((dim,), post_init)
        if use_x0r:
            params[prefix + "x0r_beta"] = full((), 0.05)
        if use_da and is_core:
            params[prefix + "da_bias"] = jnp.array([0.0, 0.0, 0.0, 2.0], dtype=jnp.float32)
        if block_deltaloop:
            init_s = mup_scale if mup_scale is not None else 1.0
            params[prefix + "delta_erasure_logit"] = zeros((n_heads,))
            params[prefix + "delta_gate_down.weight"] = normal((16, dim), std)
            if block_deltaloop_v5:
                params[prefix + "delta_gate_up.weight"] = normal((dim, 16), 1e-3)
                params[prefix + "delta_gate_up.bias"] = zeros((dim,))
                init_raw = math.log(math.expm1(max(init_s, 1e-4)))
                params[prefix + "delta_loop_scale"] = full((), init_raw)
            else:
                params[prefix + "delta_gate_up.weight"] = zeros((dim, 16))
                params[prefix + "delta_gate_up.bias"] = zeros((dim,))
                params[prefix + "delta_loop_scale"] = full((), init_s)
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
        elif cfg.step_cond_type == "conformal_g2":
            # Unified Conformal-G2 step conditioner (deletes PreludeGate & FourierFiLM).
            if dim % 2 != 0:
                raise ValueError(f"ConformalG2StepConditioner requires even dim, got {dim}")
            params["step_cond.attn_delta"] = zeros((cfg.n_core_layers, 2))
            params["step_cond.ffn_delta"] = zeros((cfg.n_core_layers, 2))
            params["step_cond.rot_omega"] = zeros((dim // 2,))
            if bool(getattr(cfg, "conformal_g2_stationary", False)):
                c0 = 0.90
                c1 = 0.85 if cfg.n_core_layers >= 8 else 0.65
                l0 = math.log((c0 / 0.95) / (1.0 - c0 / 0.95))
                l1 = math.log((c1 / 0.95) / (1.0 - c1 / 0.95))
                params["step_cond.prelude_logit"] = jnp.array([l0, l1], dtype=jnp.float32)
            else:
                params["step_cond.prelude_logit"] = full((2,), -2.0)
                params["step_cond.decay_raw"] = zeros(())
        else:
            params["loop_step_emb.weight"] = normal((cfg.max_loops, dim), std)
            params["loop_attn_scales"] = ones((cfg.max_loops, cfg.n_core_layers, dim))
            params["loop_ffn_scales"] = ones((cfg.max_loops, cfg.n_core_layers, dim))

        if cfg.use_value_residual:
            # Init to 0.05 (strictly inside (0, 1)) so jax.lax.clamp(0.0, ..., 1.0)
            # has live non-zero gradients from step 0 (matching PyTorch model.py).
            params["v_res_lambdas"] = full((cfg.max_loops, cfg.n_core_layers), 0.05)

        if cfg.step_cond_type != "conformal_g2":
            params["prelude_gate.h_norm.weight"] = ones((dim,))
            params["prelude_gate.p_norm.weight"] = ones((dim,))
            params["prelude_gate.gate_proj.weight"] = normal((dim, 2 * dim), std)
            params["prelude_gate.gate_proj.bias"] = full((dim,), -1.0)

        if float(getattr(cfg, "loop_mtp_weight", 0.0)) > 0.0:
            params["loop_mtp_proj.weight"] = normal((d_emb, dim), std)

    # --- Engram params ---
    engram_version = int(getattr(cfg, "engram_version", 2))
    if cfg.use_engram and engram_version == 4:
        # EngramTableV4 dual split + multi-site EngramPLESite (arXiv:2612.13575).
        n_heads_total = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
        total_hash_rows = sum(cfg.engram_2gram_primes) + sum(cfg.engram_3gram_primes)
        d_head = cfg.engram_d_head
        d_uni = int(getattr(cfg, "engram_d_uni", 0)) or d_head
        hash_dim = n_heads_total * d_head
        engram_dim = d_uni + hash_dim
        pre_proj_ple = bool(getattr(cfg, "engram_pre_proj_ple", False))

        params["engram_table.engram_uni.weight"] = normal((cfg.vocab_size, d_uni), std)
        params["engram_table.engram_hash.weight"] = normal((total_hash_rows, d_head), std)
        if bool(getattr(cfg, "engram_ema_zero_mean", False)):
            params["engram_table.ema_mean_uni"] = zeros((d_uni,))
            params["engram_table.ema_mean_hash"] = zeros((hash_dim,))
            params["engram_table.ema_steps"] = zeros(())

        def init_ple_site(prefix: str) -> None:
            params[prefix + "h_norm.weight"] = ones((dim,))
            if pre_proj_ple:
                params[prefix + "gate_proj.weight"] = normal((engram_dim, dim), std)
                params[prefix + "gate_proj.bias"] = zeros((engram_dim,))
                params[prefix + "out_proj.weight"] = normal((dim, engram_dim), std)
                params[prefix + "out_norm.weight"] = full((dim,), 0.1)
            else:
                params[prefix + "gate_proj.weight"] = normal((dim, dim), std)
                params[prefix + "gate_proj.bias"] = full((dim,), -1.0)
                params[prefix + "out_proj.weight"] = normal((dim, engram_dim), std)

        init_ple_site("engram_post_prelude.")
        if cfg.engram_in_core:
            init_ple_site("engram_core_gate.")
        if bool(getattr(cfg, "engram_pre_coda_site", True)):
            init_ple_site("engram_pre_coda.")
    elif cfg.use_engram:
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
        if is_buffer_key(name):
            continue
        n = int(p.size)
        if name.startswith("engram_table."):
            engram_table_params += n
        elif name.startswith("engram_"):
            engram_fusion_params += n
        else:
            backbone_params += n
            if name.startswith(("tok_emb.", "emb_proj_in.", "emb_proj_out.", "emb_proj_quad.")) or name == "vocab_bias":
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
# Forward pass & selective rematerialization policies
# ---------------------------------------------------------------------------

_VALID_REMAT_POLICIES = ("full", "dots_saveable", "tail_loop", "none")


def resolve_remat_policy(
    remat_core: bool = True,
    remat_policy: Optional[str] = None,
) -> str:
    """Resolve ``(remat_core, remat_policy)`` to one of
    ``'full' | 'dots_saveable' | 'tail_loop' | 'none'``."""
    if remat_policy is not None:
        pol = str(remat_policy).lower()
        if pol not in _VALID_REMAT_POLICIES:
            raise ValueError(
                f"Unknown remat_policy {remat_policy!r}. Expected one of {_VALID_REMAT_POLICIES}."
            )
        return pol
    return "full" if bool(remat_core) else "none"


def _apply_remat_policy(fn: Any, *, training: bool, remat_policy: str) -> Any:
    if (not training) or remat_policy == "none":
        return fn
    if remat_policy == "full":
        return jax.checkpoint(fn)
    if remat_policy == "dots_saveable":
        return jax.checkpoint(
            fn,
            policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
        )
    raise ValueError(
        f"Unknown remat_policy {remat_policy!r}. Expected one of {_VALID_REMAT_POLICIES}."
    )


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
    *,
    remat_policy: Optional[str] = None,
    remat_trigger_r: int = 4,
    remat_from_loop: int = 3,
    aux_exit: Optional[Any] = None,
    splash_pad_head_dim: bool = True,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
    return_normed: bool = False,
    return_loop_mtp: bool = False,
) -> dict[str, Any]:
    """Run the model and return per-exit embedding projections (and optional v5 aux outputs).

    Returns a dict with:
      - ``"exit_h_embs"``: list of ``(B, T, d_emb)`` arrays (one per supervised exit)
      - ``"exit_q_embs"``: list of ``(B, T, d_emb)`` quad projections (None entries
        when the Quad-RBF head is disabled)
      - ``"final_h_emb"``: ``(B, T, d_emb)``
      - ``"final_q_emb"``: ``(B, T, d_emb)`` or None
      - ``"exit_weights"``: list of normalized float weights for ``exit_h_embs``
      - optional ``"exit_normed_hiddens"`` / ``"final_normed_hidden"`` (unrotated
        under Wave 3 B-4 HadaSmooth) when tiered head / dispersion / ``return_normed``
      - optional ``"loop_mtp_preds"`` of shape ``(R-1, B, T, d_emb)`` when LoopMTP active
      - optional ``"eot_mask"`` when LoopMTP active and EOT mask exists
      - optional ``"ema_updates"`` dict of updated FP32 EMA buffers when training with
        ``engram_ema_zero_mean=True``
    """
    if bool(getattr(cfg, "use_eot_doc_mask", False)):
        raise NotImplementedError(
            "use_eot_doc_mask=True (FlexAttention/SDPA EOT block-diagonal document mask) "
            "is not yet implemented in jax_pretrain/model.py."
        )
    eff_remat_policy = resolve_remat_policy(remat_core=remat_core, remat_policy=remat_policy)
    eff_hs_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
    B, T = input_ids.shape
    engram_version = int(getattr(cfg, "engram_version", 2))
    use_conformal_g2 = cfg.is_looped and cfg.step_cond_type == "conformal_g2"
    conformal_stationary = bool(getattr(cfg, "conformal_g2_stationary", False))
    conformal_decay_floor = float(getattr(cfg, "conformal_decay_floor", 0.0))
    use_tiered = (
        bool(getattr(cfg, "use_tiered_quad_head", False))
        and ("head_shortlist.weight" in params)
    )
    need_normed = bool(
        return_normed
        or use_tiered
        or (cfg.is_looped and float(getattr(cfg, "dispersion_loss_weight", 0.0)) > 0.0)
    )
    ple_decay = float(getattr(cfg, "engram_loop_depth_decay", 0.35))
    pre_coda_decay_opt = getattr(cfg, "engram_pre_coda_loop_decay", None)
    pre_coda_ple_decay = ple_decay if pre_coda_decay_opt is None else float(pre_coda_decay_opt)

    # --- Plain (non-looped) transformer ---
    if not cfg.is_looped:
        h = _embed_tokens(
            params,
            cfg,
            input_ids,
            compute_dtype,
            sb_byte_ids=sb_byte_ids,
            sb_byte_mask=sb_byte_mask,
        )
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
                splash_pad_head_dim=splash_pad_head_dim,
                attn_backend=attn_backend,
                attn_block_q=attn_block_q,
                attn_block_kv=attn_block_kv,
                has_residual=(l_idx > 0),
            )
            h = ffn_out

        h_final = h + residual
        normed_f, h_emb, q_emb = _project_normed_and_emb(
            params, cfg, h_final, compute_dtype, hadasmooth_folded=eff_hs_folded
        )
        plain_out: dict[str, Any] = {
            "exit_h_embs": [h_emb],
            "exit_q_embs": [q_emb],
            "final_h_emb": h_emb,
            "final_q_emb": q_emb,
            "exit_weights": [1.0],
        }
        if need_normed:
            plain_out["exit_normed_hiddens"] = [normed_f]
            plain_out["final_normed_hidden"] = normed_f
        return plain_out

    # --- Looped transformer ---
    R = cfg.default_num_loops if num_loops is None else int(num_loops)
    if R < 1:
        raise ValueError(f"num_loops must be >= 1, got {R}")

    skip_gate_r0 = cfg.skip_prelude_gate_r0
    nope_set = set(cfg.nope_layer_indices)
    # Match config.ModelConfig.resolved_eot_token_ids(): explicit eot_token_ids=()
    # disables EOT masking and must NOT fall back to eot_token_id.
    if hasattr(cfg, "resolved_eot_token_ids"):
        _eot_ids = tuple(int(t) for t in cfg.resolved_eot_token_ids())
    else:
        _eot_ids_attr = getattr(cfg, "eot_token_ids", None)
        if _eot_ids_attr is not None:
            _eot_ids = tuple(int(t) for t in _eot_ids_attr)
        elif cfg.eot_token_id is not None:
            _eot_ids = (int(cfg.eot_token_id),)
        else:
            _eot_ids = ()
    if len(_eot_ids) == 1:
        eot_mask = input_ids == _eot_ids[0]
    elif _eot_ids:
        eot_mask = jnp.isin(input_ids, jnp.asarray(_eot_ids, dtype=input_ids.dtype))
    else:
        eot_mask = None
    use_v_res = cfg.use_value_residual and "v_res_lambdas" in params
    use_x0r = bool(getattr(cfg, "use_x0r", False))
    use_da = bool(getattr(cfg, "use_depth_attention", False))
    use_proj_sph = bool(getattr(cfg, "use_proj_spheretnorm", False))
    use_deltaloop_v5 = (
        bool(getattr(cfg, "use_deltaloop", False))
        and bool(getattr(cfg, "deltaloop_v5", False))
    )
    use_loop_mtp = bool(
        return_loop_mtp
        and float(getattr(cfg, "loop_mtp_weight", 0.0)) > 0.0
        and ("loop_mtp_proj.weight" in params)
        and R > 1
    )
    max_trained = cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops

    h = _embed_tokens(
        params,
        cfg,
        input_ids,
        compute_dtype,
        sb_byte_ids=sb_byte_ids,
        sb_byte_mask=sb_byte_mask,
    )
    if use_x0r:
        hf0 = h.astype(jnp.float32)
        x0_unit: Optional[jax.Array] = (
            hf0 * jax.lax.rsqrt(jnp.mean(hf0 * hf0, axis=-1, keepdims=True) + 1e-6)
        ).astype(h.dtype)
    else:
        x0_unit = None

    cos, sin = _rope_cache(cfg, T)
    cos_nope = jnp.ones_like(cos)
    sin_nope = jnp.zeros_like(sin)

    # Engram lookup once per sequence.
    engram = None
    ema_updates: Optional[dict[str, jax.Array]] = None
    if cfg.use_engram:
        if engram_indices is None:
            raise ValueError("engram_indices must be provided when cfg.use_engram=True")
        if engram_version == 4:
            engram, ema_updates = _lookup_engram_v4_with_ema(
                params, cfg, input_ids, engram_indices, engram_signs, rng_key, training, h.dtype
            )
        else:
            engram = _lookup_engram(
                params, cfg, engram_indices, engram_signs, engram_c0, rng_key, training, h.dtype
            )

    # --- Prelude ---
    residual = jnp.zeros_like(h)
    v_0 = None
    da_pre0: Optional[tuple[jax.Array, jax.Array]] = None
    n_prelude = int(cfg.n_prelude_layers)
    for l_idx in range(n_prelude):
        prefix = f"prelude.{l_idx}."
        capture_v0 = use_v_res and (l_idx == 0)
        capture_da0 = use_da and (l_idx == n_prelude - 1)
        result = _block_forward_residual(
            params, prefix, cfg, h, residual, cos, sin, compute_dtype,
            return_v=capture_v0, is_core=False, use_splash_attn=use_splash_attn,
            splash_pad_head_dim=splash_pad_head_dim,
            attn_backend=attn_backend,
            attn_block_q=attn_block_q,
            attn_block_kv=attn_block_kv,
            has_residual=(l_idx > 0),
            x0_unit=x0_unit,
            return_da_kv=capture_da0,
        )
        if capture_da0:
            h, residual, v_0_c, _, da_pre0 = result
            if capture_v0:
                v_0 = v_0_c
        elif capture_v0:
            h, residual, v_0 = result
        else:
            h, residual = result

    # --- Engram post-prelude injection ---
    if cfg.use_engram and engram is not None and engram_version == 4:
        pp_v = _ple_precompute_v(params, "engram_post_prelude.", engram, compute_dtype, cfg=cfg)
        ple_out, h_base = _ple_forward_residual(
            params, "engram_post_prelude.", cfg, h, residual, pp_v,
            compute_dtype=compute_dtype,
        )
        h = h_base + ple_out
        residual = jnp.zeros_like(h)
    elif cfg.use_engram and engram is not None and "engram_post_prelude.k_proj.weight" in params:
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
    if use_conformal_g2 and conformal_stationary:
        p_f = h_prelude.astype(jnp.float32)
        p_unit: Optional[jax.Array] = p_f * jax.lax.rsqrt(
            jnp.mean(p_f * p_f, axis=-1, keepdims=True) + 1e-6
        )
    else:
        p_unit = None

    p_logit = None
    if not use_conformal_g2:
        _, p_logit = _prelude_gate_precompute(params, cfg, h_prelude, compute_dtype)

    # Engram core / pre-coda precompute.
    core_k_n = None
    core_v = None
    core_ple_v = None
    pre_coda_ple_v = None
    if cfg.use_engram and engram is not None:
        if engram_version == 4:
            if cfg.engram_in_core and "engram_core_gate.out_proj.weight" in params:
                core_ple_v = _ple_precompute_v(
                    params, "engram_core_gate.", engram, compute_dtype, cfg=cfg
                )
            if (
                bool(getattr(cfg, "engram_pre_coda_site", True))
                and "engram_pre_coda.out_proj.weight" in params
            ):
                pre_coda_ple_v = _ple_precompute_v(
                    params, "engram_pre_coda.", engram, compute_dtype, cfg=cfg
                )
        elif "engram_core_gate.k_proj.weight" in params:
            core_k_n, core_v = _engram_precompute_kv(
                params, "engram_core_gate.", cfg, engram, compute_dtype
            )

    exit_weights_list = _get_exit_weights(cfg, R)
    r_min_sup_cfg = max(0, int(getattr(cfg, "r_min_sup", 0)))
    r_exit_skip = r_min_sup_cfg if 0 < r_min_sup_cfg < R else 0
    core_inject_idx = cfg.engram_core_layer_idx

    n_core = int(cfg.n_core_layers)
    da_mid_idx = n_core // 2
    ple_decay_arr = jnp.array(
        [math.exp(-float(ple_decay) * float(r)) for r in range(R)], dtype=jnp.float32
    )
    pre_coda_ple_decay_arr = jnp.array(
        [math.exp(-float(pre_coda_ple_decay) * float(r)) for r in range(R)], dtype=jnp.float32
    )
    nope_mask = jnp.array([i in nope_set for i in range(n_core)], dtype=jnp.bool_)

    core_suffixes = sorted({k[len("core.0."):] for k in params if k.startswith("core.0.")})
    for i in range(1, n_core):
        if {k[len(f"core.{i}."):] for k in params if k.startswith(f"core.{i}.")} != set(core_suffixes):
            raise ValueError(f"core layer {i} parameter keys differ from core layer 0")
    core_stacked = {
        s: jnp.stack([params[f"core.{i}.{s}"] for i in range(n_core)]) for s in core_suffixes
    }

    use_quad_out = bool(getattr(cfg, "use_quad_rbf_head", False)) and "emb_proj_quad.weight" in params

    def _make_core_layers(layer_remat_pol: str):
        def _core_layers(
            h_in, res_in, r, r_attn_scales, r_ffn_scales, da_state, dp_bank
        ):
            """Run the n_core layer stack under lax.scan (static injection layer split out)."""
            r_v_idx = jnp.minimum(jnp.minimum(r, max_trained - 1), cfg.max_loops - 1)
            v_lam_row = (
                jax.lax.clamp(0.0, params["v_res_lambdas"][r_v_idx], 1.0) if use_v_res else None
            )
            has_dp_prev = (r > 0) if use_deltaloop_v5 else None

            def _layer_body(carry, l):
                hl, rl, da_st, dp_b = carry
                p = {s: core_stacked[s][l] for s in core_suffixes}
                l_cos = jnp.where(nope_mask[l], cos_nope, cos)
                l_sin = jnp.where(nope_mask[l], sin_nope, sin)
                v_lam = v_lam_row[l] if v_lam_row is not None else None
                v_res = v_0 if use_v_res else None
                attn_s = r_attn_scales[l] if r_attn_scales is not None else None
                ffn_s = r_ffn_scales[l] if r_ffn_scales is not None else None
                da_kb, da_vb, da_val = da_st if use_da else (None, None, None)
                dp_in = dp_b[l] if use_deltaloop_v5 else None
                blk_out = _block_forward_p(
                    p, cfg, hl, rl, l_cos, l_sin, compute_dtype,
                    attn_scale=attn_s, ffn_scale=ffn_s,
                    v_residual=v_res, v_res_lambda=v_lam,
                    eot_mask=eot_mask, is_core=True, use_splash_attn=use_splash_attn,
                    splash_pad_head_dim=splash_pad_head_dim,
                    attn_backend=attn_backend,
                    attn_block_q=attn_block_q,
                    attn_block_kv=attn_block_kv,
                    has_residual=(l > 0),
                    x0_unit=x0_unit,
                    delta_prev_p=dp_in,
                    has_delta_prev_p=has_dp_prev,
                    return_delta_p=use_deltaloop_v5,
                    da_k_bank=da_kb,
                    da_v_bank=da_vb,
                    da_valid=da_val,
                    return_da_kv=use_da,
                    loop_idx=r,
                )
                if use_deltaloop_v5 or use_da:
                    hl, rl, _, dp_cur, da_kv_cur = blk_out
                    if use_deltaloop_v5 and dp_cur is not None:
                        dp_b = dp_b.at[l].set(dp_cur)
                    if use_da and da_kv_cur is not None:
                        k_cap, v_cap = da_kv_cur
                        da_kb, da_vb, da_val = da_st
                        is_mid = l == da_mid_idx
                        da_kb = jnp.where(is_mid, da_kb.at[1].set(k_cap), da_kb)
                        da_vb = jnp.where(is_mid, da_vb.at[1].set(v_cap), da_vb)
                        da_val = jnp.where(is_mid, da_val.at[1].set(True), da_val)
                        is_last_c = l == (n_core - 1)
                        da_kb = jnp.where(is_last_c, da_kb.at[2].set(k_cap), da_kb)
                        da_vb = jnp.where(is_last_c, da_vb.at[2].set(v_cap), da_vb)
                        da_val = jnp.where(is_last_c, da_val.at[2].set(True), da_val)
                        da_st = (da_kb, da_vb, da_val)
                else:
                    hl, rl = blk_out
                return (hl, rl, da_st, dp_b), None

            layer_fn = _apply_remat_policy(
                _layer_body, training=training, remat_policy=layer_remat_pol
            )

            has_inject = (core_ple_v is not None) or (core_k_n is not None)
            if not has_inject or not (0 <= int(core_inject_idx) < n_core):
                (hl, rl, da_st, dp_b), _ = jax.lax.scan(
                    layer_fn, (h_in, res_in, da_state, dp_bank), jnp.arange(n_core)
                )
                return hl, rl, da_st, dp_b
            idx = int(core_inject_idx)
            hl, rl, da_st, dp_b = h_in, res_in, da_state, dp_bank
            if idx > 0:
                (hl, rl, da_st, dp_b), _ = jax.lax.scan(
                    layer_fn, (hl, rl, da_st, dp_b), jnp.arange(idx)
                )
            (hl, rl, da_st, dp_b), _ = layer_fn((hl, rl, da_st, dp_b), jnp.int32(idx))
            if core_ple_v is not None:
                ple_out, h_base = _ple_forward_residual(
                    params, "engram_core_gate.", cfg, hl, rl, core_ple_v,
                    decay_factor=ple_decay_arr[r],
                    compute_dtype=compute_dtype,
                )
                if use_proj_sph:
                    # Preserve (ple_out, h_base) so core[inject+1] / loop-exit
                    # Proj-SpheretNorm retracts ple_out tangentially against h_base.
                    hl, rl = ple_out, h_base
                else:
                    hl = h_base + ple_out
                    rl = jnp.zeros_like(hl)
            else:
                conv_out, h_base = _engram_gate_forward(
                    params, "engram_core_gate.", cfg, hl, rl, core_k_n, core_v,
                    eot_mask, loop_idx=r, max_trained_loops=max_trained,
                )
                hl = conv_out
                rl = h_base
            if idx + 1 < n_core:
                (hl, rl, da_st, dp_b), _ = jax.lax.scan(
                    layer_fn, (hl, rl, da_st, dp_b), jnp.arange(idx + 1, n_core)
                )
            return hl, rl, da_st, dp_b

        return _core_layers

    def _make_exit_fn(exit_remat_pol: str):
        def _exit_projection(h_in, res_in, r):
            """Pre-coda PLE site + coda + emb/quad/(normed) projection for one exit."""
            h_exit, res_exit = h_in, res_in
            if pre_coda_ple_v is not None:
                ple_out, h_base = _ple_forward_residual(
                    params, "engram_pre_coda.", cfg, h_exit, res_exit, pre_coda_ple_v,
                    decay_factor=pre_coda_ple_decay_arr[r],
                    compute_dtype=compute_dtype,
                )
                h_exit = h_base + ple_out
                res_exit = jnp.zeros_like(h_exit)

            def _run_coda(state):
                hc, rc = state
                for l_idx in range(cfg.n_coda_layers):
                    hc, rc = _block_forward_residual(
                        params, f"coda.{l_idx}.", cfg, hc, rc, cos, sin, compute_dtype,
                        is_core=False, use_splash_attn=use_splash_attn,
                        splash_pad_head_dim=splash_pad_head_dim,
                        attn_backend=attn_backend,
                        attn_block_q=attn_block_q,
                        attn_block_kv=attn_block_kv,
                        has_residual=(l_idx > 0),
                        x0_unit=x0_unit,
                    )
                return hc, rc

            coda_free = bool(getattr(cfg, "coda_free_intermediate_exits", False))
            if not coda_free or deep_supervision == "final_only" or R == 1:
                h_exit, res_exit = _run_coda((h_exit, res_exit))
            else:
                h_exit, res_exit = jax.lax.cond(
                    r == (R - 1),
                    _run_coda,
                    lambda state: state,
                    (h_exit, res_exit),
                )
            normed_r, h_emb_r, q_emb_r = _project_normed_and_emb(
                params,
                cfg,
                h_exit + res_exit,
                compute_dtype,
                hadasmooth_folded=eff_hs_folded,
            )
            if need_normed:
                return h_emb_r, q_emb_r, normed_r
            return h_emb_r, q_emb_r

        return _apply_remat_policy(
            _exit_projection, training=training, remat_policy=exit_remat_pol
        )

    if deep_supervision not in ("full", "stochastic", "final_only"):
        raise ValueError(f"Unknown deep_supervision mode: {deep_supervision!r}")

    def _make_loop_step(layer_remat_pol: str):
        core_layers_fn = _make_core_layers(layer_remat_pol)

        def _run_loop_step(h_s, res_s, r, da_state, dp_bank):
            # --- Step conditioning ---
            if use_conformal_g2:
                r_attn_scales, r_ffn_scales = _conformal_g2_get_scales(params, cfg, r)
                h_cur = h_s + res_s
                h_s = _conformal_g2_blend_prelude(
                    params, cfg, h_cur, h_prelude, r, p_unit=p_unit
                )
                res_s = jnp.zeros_like(h_s)
                step_vec = None
            elif cfg.step_cond_type == "fourier_film":
                step_vec, r_attn_scales, r_ffn_scales = _fourier_step_cond(params, cfg, r, h_s.dtype)
            else:
                r_idx = jnp.minimum(jnp.minimum(r, max_trained - 1), cfg.max_loops - 1)
                step_vec = params["loop_step_emb.weight"][r_idx].astype(h_s.dtype)
                r_attn_scales = params["loop_attn_scales"][r_idx]
                r_ffn_scales = params["loop_ffn_scales"][r_idx]

            # --- Prelude gate injection (skipped under conformal_g2) ---
            if not use_conformal_g2:
                h_gate = _prelude_gate_forward(
                    params, cfg, h_s + step_vec, h_prelude, p_logit, res_s, compute_dtype
                )
                if skip_gate_r0:
                    h_s = jnp.where(r == 0, h_s + res_s + step_vec, h_gate)
                else:
                    h_s = h_gate
                res_s = jnp.zeros_like(h_s)

            # --- Core loop ---
            h_s, res_s, da_state, dp_bank = core_layers_fn(
                h_s, res_s, r, r_attn_scales, r_ffn_scales, da_state, dp_bank
            )

            # --- Conformal-G2 loop-exit rotation (+ Proj-SpheretNorm retraction) ---
            if use_conformal_g2:
                if use_proj_sph:
                    _, h_post = _proj_spheretnorm_add_rms_norm(h_s, res_s, None)
                else:
                    h_post = h_s + res_s
                h_s = _conformal_g2_apply_exit_rotation(
                    params,
                    h_post,
                    r,
                    decay_floor=conformal_decay_floor,
                    stationary=conformal_stationary,
                )
                res_s = jnp.zeros_like(h_s)
            return h_s, res_s, da_state, dp_bank

        return _run_loop_step

    # Initial v5 recurrent state banks (None when disabled so v4 has 0 overhead).
    if use_da:
        da_k0 = jnp.zeros((3, B, T, cfg.n_kv_heads, cfg.head_dim), dtype=h.dtype)
        da_v0 = jnp.zeros((3, B, T, cfg.n_kv_heads, cfg.head_dim), dtype=h.dtype)
        da_valid0 = jnp.zeros((3,), dtype=jnp.bool_)
        if da_pre0 is not None:
            da_k0 = da_k0.at[0].set(da_pre0[0])
            da_v0 = da_v0.at[0].set(da_pre0[1])
            da_valid0 = da_valid0.at[0].set(True)
        init_da_state: Any = (da_k0, da_v0, da_valid0)
    else:
        init_da_state = None

    if use_deltaloop_v5:
        init_dp_bank: Any = jnp.zeros(
            (n_core, B, T, cfg.n_heads, cfg.head_dim), dtype=h.dtype
        )
    else:
        init_dp_bank = None

    # Resolve tail_loop split: head loops [0, split_r) run unrematted, tail loops
    # [split_r, R) run with full per-layer/per-exit jax.checkpoint.
    use_tail_split = False
    tail_split_r = 0
    if eff_remat_policy == "tail_loop":
        trig_r = int(remat_trigger_r)
        from_l = max(0, int(remat_from_loop))
        if training and R >= trig_r and from_l < R:
            use_tail_split = True
            tail_split_r = from_l
            head_pol = "none"
            tail_pol = "full"
        else:
            head_pol = "none"
            tail_pol = "none"
    else:
        head_pol = eff_remat_policy
        tail_pol = eff_remat_policy

    def _run_r_scan(make_body_fn, init_carry):
        if use_tail_split and tail_split_r > 0:
            body_head = make_body_fn(head_pol)
            body_tail = make_body_fn(tail_pol)
            carry_mid, ys_head = jax.lax.scan(
                body_head, init_carry, jnp.arange(0, tail_split_r, dtype=jnp.int32)
            )
            carry_fin, ys_tail = jax.lax.scan(
                body_tail, carry_mid, jnp.arange(tail_split_r, R, dtype=jnp.int32)
            )
            if ys_head is None:
                return carry_fin, None
            ys = jax.tree_util.tree_map(
                lambda a, b: jnp.concatenate([a, b], axis=0), ys_head, ys_tail
            )
            return carry_fin, ys
        body = make_body_fn(tail_pol if use_tail_split else head_pol)
        return jax.lax.scan(body, init_carry, jnp.arange(R, dtype=jnp.int32))

    # Determine whether stochastic mode has an active intermediate auxiliary exit.
    stoch_has_aux = False
    stoch_aux_idx: Optional[jax.Array] = None
    if deep_supervision == "stochastic":
        if isinstance(aux_exit, jax.Array):
            stoch_has_aux = True
            stoch_aux_idx = jnp.asarray(aux_exit, dtype=jnp.int32)
        elif aux_exit is not None:
            aux_i = int(aux_exit)
            if r_min_sup_cfg <= aux_i < R - 1:
                stoch_has_aux = True
                stoch_aux_idx = jnp.int32(aux_i)

    def _pack_exit_tuple(h_e, q_e, n_e):
        parts = [h_e]
        if use_quad_out:
            parts.append(q_e)
        if need_normed:
            parts.append(n_e)
        return tuple(parts) if len(parts) > 1 else parts[0]

    def _zero_exit_tuple(h_ref):
        z_h = jnp.zeros(
            h_ref.shape[:-1] + (params["emb_proj_out.weight"].shape[0],),
            dtype=compute_dtype,
        )
        parts = [z_h]
        if use_quad_out:
            parts.append(
                jnp.zeros(
                    h_ref.shape[:-1] + (params["emb_proj_quad.weight"].shape[0],),
                    dtype=compute_dtype,
                )
            )
        if need_normed:
            parts.append(jnp.zeros(h_ref.shape, dtype=compute_dtype))
        return tuple(parts) if len(parts) > 1 else parts[0]

    def _unpack_exit_tuple(val):
        if (not use_quad_out) and (not need_normed):
            return val, None, None
        idx = 0
        h_e = val[idx]
        idx += 1
        q_e = val[idx] if use_quad_out else None
        if use_quad_out:
            idx += 1
        n_e = val[idx] if need_normed else None
        return h_e, q_e, n_e

    loop_mtp_preds: Optional[jax.Array] = None
    exit_normed_hiddens: Optional[list[jax.Array]] = None
    final_normed_hidden: Optional[jax.Array] = None

    if deep_supervision == "full":
        def _make_body_full(pol: str):
            run_step = _make_loop_step(pol)
            exit_fn = _make_exit_fn(pol)

            def _loop_body_full(carry, r):
                h_c, res_c, da_st, dp_b = carry
                h_cur, res_cur, da_st, dp_b = run_step(h_c, res_c, r, da_st, dp_b)
                if r_exit_skip > 0:
                    def _exit_compute(_):
                        res = exit_fn(h_cur, res_cur, r)
                        if need_normed:
                            return _pack_exit_tuple(res[0], res[1], res[2])
                        return _pack_exit_tuple(res[0], res[1], None)

                    exit_out = jax.lax.cond(
                        r >= r_exit_skip,
                        _exit_compute,
                        lambda _: _zero_exit_tuple(h_cur),
                        operand=None,
                    )
                else:
                    res = exit_fn(h_cur, res_cur, r)
                    if need_normed:
                        exit_out = _pack_exit_tuple(res[0], res[1], res[2])
                    else:
                        exit_out = _pack_exit_tuple(res[0], res[1], None)
                if use_loop_mtp:
                    h_core_r = h_cur if use_conformal_g2 else (h_cur + res_cur)
                    mtp_r = _linear(
                        h_core_r, params["loop_mtp_proj.weight"], None, compute_dtype
                    )
                    return (h_cur, res_cur, da_st, dp_b), (exit_out, mtp_r)
                return (h_cur, res_cur, da_st, dp_b), exit_out

            return _loop_body_full

        _, ys = _run_r_scan(_make_body_full, (h, residual, init_da_state, init_dp_bank))
        if use_loop_mtp:
            exit_packed, mtp_stacked = ys
            loop_mtp_preds = mtp_stacked[: R - 1]
        else:
            exit_packed = ys
        exit_h_stacked, exit_q_stacked, exit_n_stacked = _unpack_exit_tuple(exit_packed)
        exit_h_embs = [exit_h_stacked[i] for i in range(R)]
        exit_q_embs = (
            [exit_q_stacked[i] for i in range(R)] if exit_q_stacked is not None else [None] * R
        )
        if exit_n_stacked is not None:
            exit_normed_hiddens = [exit_n_stacked[i] for i in range(R)]
            final_normed_hidden = exit_normed_hiddens[-1]
        exit_weights_out = list(exit_weights_list)
        final_h_emb = exit_h_embs[-1]
        final_q_emb = exit_q_embs[-1]
    elif deep_supervision == "stochastic" and stoch_has_aux:
        assert stoch_aux_idx is not None

        def _make_body_stoch(pol: str):
            run_step = _make_loop_step(pol)

            def _loop_body_stoch(carry, r):
                h_c, res_c, da_st, dp_b, h_aux_c, res_aux_c = carry
                h_c, res_c, da_st, dp_b = run_step(h_c, res_c, r, da_st, dp_b)
                is_aux = r == stoch_aux_idx
                h_aux_c = jnp.where(is_aux, h_c, h_aux_c)
                res_aux_c = jnp.where(is_aux, res_c, res_aux_c)
                if use_loop_mtp:
                    h_core_r = h_c if use_conformal_g2 else (h_c + res_c)
                    mtp_r = _linear(
                        h_core_r, params["loop_mtp_proj.weight"], None, compute_dtype
                    )
                    return (h_c, res_c, da_st, dp_b, h_aux_c, res_aux_c), mtp_r
                return (h_c, res_c, da_st, dp_b, h_aux_c, res_aux_c), None

            return _loop_body_stoch

        init_carry = (
            h, residual, init_da_state, init_dp_bank,
            jnp.zeros_like(h), jnp.zeros_like(residual),
        )
        (h_fin, res_fin, _da, _dp, h_aux, res_aux), mtp_ys = _run_r_scan(
            _make_body_stoch, init_carry
        )
        if use_loop_mtp and mtp_ys is not None:
            loop_mtp_preds = mtp_ys[: R - 1]
        exit_fn = _make_exit_fn(tail_pol if use_tail_split else head_pol)
        if isinstance(aux_exit, jax.Array):
            stoch_aux_active: Optional[jax.Array] = (
                (stoch_aux_idx >= jnp.int32(r_min_sup_cfg))
                & (stoch_aux_idx < jnp.int32(R - 1))
            )

            def _aux_compute(_):
                res = exit_fn(h_aux, res_aux, stoch_aux_idx)
                if need_normed:
                    return _pack_exit_tuple(res[0], res[1], res[2])
                return _pack_exit_tuple(res[0], res[1], None)

            aux_out = jax.lax.cond(
                stoch_aux_active,
                _aux_compute,
                lambda _: _zero_exit_tuple(h_aux),
                operand=None,
            )
            aux_h_emb, aux_q_emb, aux_normed = _unpack_exit_tuple(aux_out)
        else:
            stoch_aux_active = None
            res = exit_fn(h_aux, res_aux, stoch_aux_idx)
            if need_normed:
                aux_h_emb, aux_q_emb, aux_normed = res
            else:
                aux_h_emb, aux_q_emb = res
                aux_normed = None
        fin_res = exit_fn(h_fin, res_fin, jnp.int32(R - 1))
        if need_normed:
            final_h_emb, final_q_emb, final_normed_hidden = fin_res
            exit_normed_hiddens = [aux_normed, final_normed_hidden]
        else:
            final_h_emb, final_q_emb = fin_res
        exit_h_embs = [aux_h_emb, final_h_emb]
        exit_q_embs = [aux_q_emb, final_q_emb]
        exit_weights_out = [0.3, 1.0]
    else:
        stoch_aux_active = None

        def _make_body_final(pol: str):
            run_step = _make_loop_step(pol)

            def _loop_body_final(carry, r):
                h_c, res_c, da_st, dp_b = carry
                h_c, res_c, da_st, dp_b = run_step(h_c, res_c, r, da_st, dp_b)
                if use_loop_mtp:
                    h_core_r = h_c if use_conformal_g2 else (h_c + res_c)
                    mtp_r = _linear(
                        h_core_r, params["loop_mtp_proj.weight"], None, compute_dtype
                    )
                    return (h_c, res_c, da_st, dp_b), mtp_r
                return (h_c, res_c, da_st, dp_b), None

            return _loop_body_final

        (h_fin, res_fin, _da, _dp), mtp_ys = _run_r_scan(
            _make_body_final, (h, residual, init_da_state, init_dp_bank)
        )
        if use_loop_mtp and mtp_ys is not None:
            loop_mtp_preds = mtp_ys[: R - 1]
        exit_fn = _make_exit_fn(tail_pol if use_tail_split else head_pol)
        fin_res = exit_fn(h_fin, res_fin, jnp.int32(R - 1))
        if need_normed:
            final_h_emb, final_q_emb, final_normed_hidden = fin_res
            exit_normed_hiddens = [final_normed_hidden]
        else:
            final_h_emb, final_q_emb = fin_res
        exit_h_embs = [final_h_emb]
        exit_q_embs = [final_q_emb]
        exit_weights_out = [1.0]

    out_dict: dict[str, Any] = {
        "exit_h_embs": exit_h_embs,
        "exit_q_embs": exit_q_embs,
        "final_h_emb": final_h_emb,
        "final_q_emb": final_q_emb,
        "exit_weights": exit_weights_out,
    }
    if deep_supervision == "stochastic" and stoch_has_aux and stoch_aux_active is not None:
        out_dict["stoch_aux_active"] = stoch_aux_active
    if exit_normed_hiddens is not None:
        out_dict["exit_normed_hiddens"] = exit_normed_hiddens
        out_dict["final_normed_hidden"] = final_normed_hidden
    if loop_mtp_preds is not None:
        out_dict["loop_mtp_preds"] = loop_mtp_preds
        if eot_mask is not None:
            out_dict["eot_mask"] = eot_mask
    if ema_updates is not None:
        out_dict["ema_updates"] = ema_updates
    return out_dict


# Post-step projection bounds for the raw `quad_c_det` parameter. Matches
# model.py's QUAD_C_DET_PROJ_MIN/MAX: the forward read is clipped to [0, 1]
# (see `_bounded_c_det`), but the raw parameter is projected into the OPEN
# interval after every optimizer step so it never pins at a bound where the
# clip gradient vanishes (torch.clamp boundary gradient is exactly 0; jnp.clip
# gives 0.5 -- parity keeps both frameworks identical).
QUAD_C_DET_PROJ_MIN = 0.02
QUAD_C_DET_PROJ_MAX = 0.98


def project_quad_c_det(params: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Return ``params`` with the raw ``quad_c_det`` clipped into the open interval.

    Called inside the JIT train step after `optax.apply_updates` (matches
    `BaseFactorizedLM.project_quad_c_det_` in model.py). No-op when the Quad-RBF
    head is disabled. Legacy checkpoints with out-of-range raw values keep
    loading unchanged; the forward read stays clipped to [0, 1] regardless.
    """
    raw = params.get("quad_c_det")
    if raw is None:
        return params
    out = dict(params)
    out["quad_c_det"] = jnp.clip(raw, QUAD_C_DET_PROJ_MIN, QUAD_C_DET_PROJ_MAX)
    return out


def _bounded_c_det(params: dict[str, jax.Array], out_dtype: jnp.dtype) -> jax.Array:
    """Soft-bounded quad_c_det in [0, 1] via clip (matches PyTorch model.py).

    The raw parameter drifted 68x (0.05 -> 3.90) during Stage 1 with no weight
    decay. jnp.clip is JIT-friendly, preserves gradients (1.0 inside [0,1],
    0.0 outside), and keeps checkpoint loading unchanged.
    """
    raw = params.get("quad_c_det")
    if raw is None:
        raw = jnp.array(0.05, dtype=jnp.float32)
    return jnp.clip(raw, 0.0, 1.0).astype(out_dtype)


def project_logits(
    params: dict[str, jax.Array],
    cfg: ModelConfig,
    h_emb: jax.Array,
    compute_dtype: jnp.dtype = jnp.float32,
    q_emb: Optional[jax.Array] = None,
    *,
    normed_h: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
) -> jax.Array:
    """Project ``(B, T, d_emb)`` embeddings to ``(B, T, V)`` logits (tied embeddings).

    With the Quad-RBF head enabled and ``q_emb`` given, adds the Signed Hermite-2
    term ``c_det * <q_emb, w_v^2 - mean_over_vocab(w^2)>``.
    With the Tiered Quad-RBF shortlist head enabled and unrotated ``normed_h``
    given, adds the top-K dense residual (applying Wave 3 B-4 HadaSmooth weight
    rotation when ``cfg.use_hadasmooth`` is True and not folded offline).

    For parity tests / small evals only — never materialize this during training.
    """
    bias = params.get("vocab_bias")
    logits = _linear(h_emb, params["tok_emb.weight"], bias, compute_dtype)
    if q_emb is not None and "quad_c_det" in params:
        w_h2 = _quad_rbf_w_h2(params["tok_emb.weight"], q_emb.dtype)
        c_det = _bounded_c_det(params, logits.dtype)
        logits = logits + c_det * _linear(q_emb, w_h2, None, compute_dtype)
    if (
        bool(getattr(cfg, "use_tiered_quad_head", False))
        and "head_shortlist.weight" in params
        and normed_h is not None
    ):
        w_short = params["head_shortlist.weight"]
        eff_folded = bool(hadasmooth_folded) or bool(getattr(params, "_hadasmooth_folded", False))
        if bool(getattr(cfg, "use_hadasmooth", False)) and (not eff_folded):
            h_blk = build_block_hadamard_matrix(cfg.dim)
            w_short = _hadasmooth_weight(w_short, h_blk, compute_dtype)
        short_logits = _linear(normed_h, w_short, None, compute_dtype).astype(logits.dtype)
        k_s = int(short_logits.shape[-1])
        logits = logits.at[..., :k_s].add(short_logits)
    return logits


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
    *,
    splash_pad_head_dim: bool = True,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(logits, final_h_emb)`` for parity tests / small evals."""
    want_tiered = bool(getattr(cfg, "use_tiered_quad_head", False)) and (
        "head_shortlist.weight" in params
    )
    exits = forward_exits(
        params, cfg, input_ids,
        engram_indices=engram_indices, engram_signs=engram_signs, engram_c0=engram_c0,
        rng_key=rng_key, training=training, num_loops=num_loops,
        compute_dtype=compute_dtype, remat_core=False, deep_supervision="final_only",
        use_splash_attn=use_splash_attn, splash_pad_head_dim=splash_pad_head_dim,
        attn_backend=attn_backend,
        attn_block_q=attn_block_q,
        attn_block_kv=attn_block_kv,
        sb_byte_ids=sb_byte_ids,
        sb_byte_mask=sb_byte_mask,
        hadasmooth_folded=hadasmooth_folded,
        return_normed=want_tiered,
        return_loop_mtp=False,
    )
    final_h = exits["final_h_emb"]
    logits = project_logits(
        params,
        cfg,
        final_h,
        compute_dtype,
        q_emb=exits.get("final_q_emb"),
        normed_h=exits.get("final_normed_hidden"),
        hadasmooth_folded=hadasmooth_folded,
    )
    return logits, final_h
