"""Memory-efficient chunked linear & Quad-RBF cross-entropy, Pallas fused CE, and Top-K KD (pure JAX).

Avoids materializing full ``[B*T, vocab_size]`` logits during training (critical for
248,320 vocab):

- Cast-hoisted Concat-K chunked CE (single-exit and stacked multi-exit): hoists
  ``w_bf16`` / ``w_h2_bf16`` casts BEFORE ``jax.lax.scan`` so XLA's backward
  ``@jax.checkpoint`` barrier never re-executes ``[V, D]`` fp32->bf16 casts inside
  the scan loop, and concatenates ``[h | c*q] @ [W | w_h2]^T`` to halve logit HBM
  traffic and hit native 128-wide TPU MXU tiles.
- Opt-in / auto-TPU Pallas vocab-outer fused Quad-RBF CE (``fwd`` + custom ``vjp``)
  with online LSE tiled over ``V`` in VMEM (clean fallback to Stacked Concat-K on
  CPU/GPU).
- Pure-XLA vocab-blocked online-softmax CE (``ce_backend="vblock"`` /
  ``"concat_k_vblock"``, auto-selected on non-Pallas TPU for large vocabs):
  scans ``V`` in blocks inside a custom_vjp so ``[B, E, t_chunk, V]`` fp32
  logits never materialize in HBM, with hoisted bf16 weights and online fp32
  ``(m, l)`` LSE state per row.
- Offline Top-K KD loss (``chunked_quad_rbf_topk_kd_jax``) matching PyTorch
  ``losses.py::chunked_topk_kd_loss`` and ``triton_kd.py::compute_topk_kd_stats``.
- Multi-exit deep supervision supporting ``full``, ``stochastic``, and ``final_only``.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from config import ModelConfig
from jax_pretrain.model import (
    _data_mesh_from_array,
    _data_mesh_size,
    _hadasmooth_weight,
    _mark_pallas_tpu_unavailable,
    _quad_rbf_w_h2,
    _warn_pallas_unavailable,
    build_block_hadamard_matrix,
    forward_exits,
    pallas_tpu_supported,
)
from jax.sharding import PartitionSpec as P

try:
    from jax.experimental import pallas as _pl
except ImportError:  # pragma: no cover - older/minimal JAX builds
    _pl = None

try:
    from jax.experimental.pallas import tpu as _pltpu
except ImportError:  # pragma: no cover - non-TPU / minimal JAX builds
    _pltpu = None


def _detect_device_kind(device_kind: Optional[str] = None) -> str:
    if device_kind is not None:
        return str(device_kind)
    try:
        return str(getattr(jax.devices()[0], "device_kind", "") or "")
    except Exception:
        return ""


_VALID_CE_BACKENDS = ("auto", "concat_k", "pallas", "vblock", "concat_k_vblock")
_VBLOCK_MIN_VOCAB = 4096
# Keep the materialized fp32 logits tile <= 768 MiB on v5e (16 GiB HBM).
_CE_LOGIT_BUDGET_BYTES = 768 * 1024 * 1024
# Safe per-tile fp32 logits budget for vblock CE on v5e's 16 MiB VMEM (leaves
# headroom for exp/prob/softmax buffers; one tile is B*E*tc*bv*4 bytes).
_CE_VBLOCK_TILE_BUDGET_BYTES = 8 * 1024 * 1024


def _cap_t_chunk_for_logit_budget(
    t_chunk: int,
    batch_local: int,
    n_exits: int,
    vocab_size: int,
    *,
    budget_bytes: int = _CE_LOGIT_BUDGET_BYTES,
) -> int:
    """Cap ``t_chunk`` so a ``B_local * E * t_chunk * V * 4`` fp32 logits tile fits."""
    tc = int(t_chunk)
    if tc <= 0 or vocab_size is None or int(vocab_size) <= 0:
        return tc
    denom = max(1, int(batch_local)) * max(1, int(n_exits)) * int(vocab_size) * 4
    max_t = max(1, int(budget_bytes) // max(1, denom))
    return min(tc, max_t)


def _select_vblock_bv(vocab_size: int) -> int:
    """Preferred vocab block size: a 128-multiple divisor of V (zero V_pad)."""
    V = max(1, int(vocab_size))
    if V <= 128:
        return V
    max_k = min(V // 128, 8192 // 128)
    for k in range(max_k, 0, -1):
        cand = 128 * k
        if V % cand == 0:
            return int(cand)
    if V >= 8192:
        return 8192
    if V >= 256:
        return max(64, min(8192, V // 4))
    return V


def _largest_vblock_bv_le(V: int, limit: int) -> int:
    """Largest 128-multiple divisor of V <= limit (falls back to limit/V)."""
    V = max(1, int(V))
    lim = max(1, int(limit))
    if V <= 128:
        return min(V, lim)
    max_k = min(V // 128, max(1, lim // 128))
    for k in range(max_k, 0, -1):
        cand = 128 * k
        if V % cand == 0:
            return int(cand)
    return max(1, min(V, lim))


def _cap_t_chunk_for_vblock(
    t_chunk: int,
    batch_local: int,
    n_exits: int,
    vocab_size: int,
    *,
    budget_bytes: int = _CE_VBLOCK_TILE_BUDGET_BYTES,
) -> int:
    """Cap tc so a vblock CE tile B*E*tc*bv*4 fits the VMEM tile budget."""
    tc = max(1, int(t_chunk))
    bv = _select_vblock_bv(vocab_size)
    denom = max(1, int(batch_local)) * max(1, int(n_exits)) * max(1, bv) * 4
    max_t = max(1, int(budget_bytes) // max(1, denom))
    if tc <= max_t:
        return tc
    # Prefer a power-of-two tc so T sequence padding stays small.
    p = 1
    while p * 2 <= max_t:
        p *= 2
    return int(p)


def default_ce_t_chunk(
    seq_len: int,
    device_kind: Optional[str] = None,
    *,
    batch_local: int = 1,
    n_exits: int = 1,
    vocab_size: Optional[int] = None,
) -> int:
    """Select default sequence-axis ``t_chunk`` for Concat-K CE based on TPU generation.

    Returns 512 on TPU v6e (32 GiB HBM), 256 on TPU v5e/v5 lite (16 GiB HBM) or
    other TPUs, and 0 on non-TPU backends (meaning derive from ``chunk_size // B``).
    """
    T = max(1, int(seq_len))
    kind = _detect_device_kind(device_kind).lower()
    if "v6e" in kind or "trillium" in kind:
        base = min(T, 512)
    elif "v5e" in kind or "v5 lite" in kind or "v5_lite" in kind or "tpu" in kind:
        base = min(T, 256)
    else:
        base = 0
    if base > 0 and vocab_size is not None:
        base = _cap_t_chunk_for_logit_budget(base, batch_local, n_exits, int(vocab_size))
    return int(base)


def default_pallas_ce_blocks(
    n_tokens: int,
    vocab_size: int,
    *,
    device_kind: Optional[str] = None,
    interpret: bool = False,
) -> tuple[int, int]:
    """Choose ``(BLOCK_T, BLOCK_V)`` tile sizes tuned for v5e (16 MiB) / v6e (32 MiB) VMEM."""
    N = max(1, int(n_tokens))
    V = max(1, int(vocab_size))
    kind = _detect_device_kind(device_kind).lower()
    if interpret:
        # Compact tiles for CPU interpret-mode parity tests while preserving multi-tile loops.
        bt = 16 if N >= 16 else max(1, N)
        bv = 64 if V >= 64 else max(1, V)
        return bt, bv
    if "v6e" in kind or "trillium" in kind:
        target_t, target_v = 256, 4096
    else:
        target_t, target_v = 128, 2048
    bt = min(target_t, max(128, ((N + 127) // 128) * 128)) if N >= 128 else max(8, N)
    bv = min(target_v, max(128, ((V + 127) // 128) * 128)) if V >= 128 else max(8, V)
    return int(bt), int(bv)


def has_pallas_tpu_ce() -> bool:
    """Return True when JAX Pallas is importable for the vocab-outer fused CE kernel."""
    return _pl is not None


def _should_use_pallas_ce(
    ce_backend: str,
    vocab_size: int,
    *,
    pallas_interpret: bool = False,
) -> bool:
    mode = str(ce_backend).lower()
    if mode not in _VALID_CE_BACKENDS:
        raise ValueError(
            f"Unknown ce_backend {ce_backend!r}. Expected one of {_VALID_CE_BACKENDS}."
        )
    if mode in ("concat_k", "vblock", "concat_k_vblock"):
        return False
    if not has_pallas_tpu_ce():
        if mode == "pallas":
            raise RuntimeError("ce_backend='pallas' requested but jax.experimental.pallas is unavailable")
        return False
    if mode == "pallas":
        if pallas_interpret:
            return True
        if not pallas_tpu_supported():
            from jax_pretrain.model import _PALLAS_TPU_CAPABILITY_REASON

            _warn_pallas_unavailable(
                _PALLAS_TPU_CAPABILITY_REASON or "capability probe failed",
                scope="Pallas CE",
            )
            return False
        return True
    # mode == "auto": enable on real TPU for nontrivial vocab sizes, fallback cleanly on CPU/GPU.
    if pallas_interpret:
        return True
    if jax.default_backend() != "tpu" or int(vocab_size) < 256:
        return False
    if not pallas_tpu_supported():
        from jax_pretrain.model import _PALLAS_TPU_CAPABILITY_REASON

        _warn_pallas_unavailable(
            _PALLAS_TPU_CAPABILITY_REASON or "capability probe failed",
            scope="Pallas CE",
        )
        return False
    return True


def _should_use_vblock_ce(
    ce_backend: str,
    vocab_size: int,
    *,
    device_kind: Optional[str] = None,
) -> bool:
    """Return True when the pure-XLA vocab-blocked online-LSE CE should be used.

    Explicit ``vblock`` / ``concat_k_vblock`` always selects it. For large
    vocabs (``>= 4096``) the legacy ``concat_k`` path auto-upgrades on TPU when
    Pallas is unavailable (Kaggle Jun-2025 libtpu), and ``auto`` does the same
    after its Pallas dispatch declines. Small vocabs keep the reference path.
    """
    mode = str(ce_backend).lower()
    if mode not in _VALID_CE_BACKENDS:
        raise ValueError(
            f"Unknown ce_backend {ce_backend!r}. Expected one of {_VALID_CE_BACKENDS}."
        )
    if mode in ("vblock", "concat_k_vblock"):
        return True
    if mode in ("pallas", "concat_k"):
        if mode == "pallas":
            return False
        if int(vocab_size) < _VBLOCK_MIN_VOCAB:
            return False
        kind = _detect_device_kind(device_kind).lower()
        if "tpu" in kind:
            return True
        try:
            return jax.default_backend() == "tpu"
        except Exception:
            return False
    # mode == "auto": only used after _should_use_pallas_ce returned False.
    if int(vocab_size) < _VBLOCK_MIN_VOCAB:
        return False
    kind = _detect_device_kind(device_kind).lower()
    try:
        backend_is_tpu = jax.default_backend() == "tpu"
    except Exception:
        backend_is_tpu = False
    return ("tpu" in kind) or backend_is_tpu


def _resolve_t_chunk(
    T: int,
    B: int,
    chunk_size: int,
    t_chunk: Optional[int],
    *,
    n_exits: int = 1,
    vocab_size: Optional[int] = None,
    batch_local: Optional[int] = None,
    ce_backend: str = "auto",
    use_vblock: Optional[bool] = None,
) -> int:
    if t_chunk is not None and int(t_chunk) > 0:
        tc = min(T, max(1, int(t_chunk)))
    else:
        cs = max(1, int(chunk_size))
        tc = min(T, max(1, cs // max(1, B)))
    if vocab_size is not None and int(vocab_size) > 0:
        bl = int(B) if batch_local is None else int(batch_local)
        vblock = (
            _should_use_vblock_ce(ce_backend, int(vocab_size))
            if use_vblock is None
            else bool(use_vblock)
        )
        if vblock:
            tc = _cap_t_chunk_for_vblock(tc, bl, n_exits, int(vocab_size))
        else:
            tc = _cap_t_chunk_for_logit_budget(tc, bl, n_exits, int(vocab_size))
    return min(T, max(1, int(tc)))


# ---------------------------------------------------------------------------
# Pallas Vocab-Outer Fused CE (fwd + custom_vjp, online LSE over V in VMEM)
# ---------------------------------------------------------------------------


def _pallas_compiler_params(interpret: bool, semantics: tuple[str, str]) -> dict[str, Any]:
    if interpret or jax.default_backend() != "tpu" or _pltpu is None:
        return {}
    if hasattr(_pltpu, "CompilerParams"):
        return {"compiler_params": _pltpu.CompilerParams(dimension_semantics=semantics)}
    return {}


def _pallas_vocab_outer_lse_fwd_call(
    x_cat: jax.Array,
    w_cat: jax.Array,
    bias_col: jax.Array,
    targets_col: jax.Array,
    *,
    vocab_size: int,
    block_t: int,
    block_v: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact per-token ``(lse, target_logit)`` over ``V`` via online LSE in VMEM.

    Inputs are pre-padded to multiples of ``(block_t, block_v)``:
      - ``x_cat``: ``(N_pad, K)`` in ``mm_dtype``
      - ``w_cat``: ``(V_pad, K)`` in ``mm_dtype``
      - ``bias_col``: ``(V_pad, 1)`` FP32 (zeros when vocab_bias is None)
      - ``targets_col``: ``(N_pad, 1)`` int32 (invalid/ignored/pad positions set to -1)
    """
    assert _pl is not None
    N_pad, K = x_cat.shape
    V_pad = w_cat.shape[0]
    n_t_blocks = N_pad // block_t
    n_v_blocks = V_pad // block_v
    V_real = int(vocab_size)
    bt = int(block_t)
    bv = int(block_v)

    def _fwd_kernel(x_ref, w_ref, b_ref, t_ref, m_ref, s_ref, tl_ref):
        j = _pl.program_id(1)
        x_tile = x_ref[...]  # (bt, K)
        w_tile = w_ref[...]  # (bv, K)
        b_tile = b_ref[...][:, 0]  # (bv,)
        t_tile = t_ref[...][:, 0]  # (bt,)

        logits = jax.lax.dot_general(
            x_tile,
            w_tile,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (bt, bv) FP32
        logits = logits + b_tile[None, :]

        v0 = j * bv
        v_ids = v0 + jnp.arange(bv, dtype=jnp.int32)
        v_valid = v_ids < V_real
        logits_masked = jnp.where(v_valid[None, :], logits, jnp.float32(-1e30))

        block_max = jnp.max(logits_masked, axis=-1)  # (bt,)
        t_match = t_tile[:, None] == v_ids[None, :]
        t_hit = jnp.sum(jnp.where(t_match, logits_masked, jnp.float32(0.0)), axis=-1)

        is_first = j == 0
        m_prev = jnp.where(is_first, block_max, m_ref[...][:, 0])
        s_prev = jnp.where(is_first, jnp.zeros((bt,), dtype=jnp.float32), s_ref[...][:, 0])
        tl_prev = jnp.where(is_first, jnp.zeros((bt,), dtype=jnp.float32), tl_ref[...][:, 0])

        new_m = jnp.maximum(m_prev, block_max)
        # Guard empty/masked blocks cleanly: m_prev == new_m on j == 0 -> exp(0) = 1, s_prev = 0.
        scale_prev = jnp.exp(m_prev - new_m)
        block_exp = jnp.where(
            v_valid[None, :],
            jnp.exp(logits_masked - new_m[:, None]),
            jnp.float32(0.0),
        )
        new_s = s_prev * scale_prev + jnp.sum(block_exp, axis=-1)
        new_tl = tl_prev + t_hit

        m_ref[...] = new_m[:, None]
        s_ref[...] = new_s[:, None]
        tl_ref[...] = new_tl[:, None]

    in_specs = [
        _pl.BlockSpec((bt, K), lambda i, j: (i, 0)),
        _pl.BlockSpec((bv, K), lambda i, j: (j, 0)),
        _pl.BlockSpec((bv, 1), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
    ]
    out_specs = [
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
    ]
    out_shapes = [
        jax.ShapeDtypeStruct((N_pad, 1), jnp.float32),
        jax.ShapeDtypeStruct((N_pad, 1), jnp.float32),
        jax.ShapeDtypeStruct((N_pad, 1), jnp.float32),
    ]
    call_kwargs = _pallas_compiler_params(interpret, ("parallel", "arbitrary"))
    m_col, s_col, tl_col = _pl.pallas_call(
        _fwd_kernel,
        out_shape=out_shapes,
        in_specs=in_specs,
        out_specs=out_specs,
        grid=(n_t_blocks, n_v_blocks),
        interpret=interpret,
        **call_kwargs,
    )(x_cat, w_cat, bias_col, targets_col)
    lse_col = m_col + jnp.log(jnp.maximum(s_col, jnp.float32(1e-30)))
    return lse_col, tl_col


def _pallas_vocab_outer_bwd_calls(
    x_cat: jax.Array,
    w_cat: jax.Array,
    bias_col: jax.Array,
    targets_col: jax.Array,
    lse_col: jax.Array,
    p_coeff_col: jax.Array,
    t_coeff_col: jax.Array,
    *,
    vocab_size: int,
    block_t: int,
    block_v: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Analytic backward for vocab-outer fused CE: zero ``[N, V]`` HBM materialization."""
    assert _pl is not None
    N_pad, K = x_cat.shape
    V_pad = w_cat.shape[0]
    n_t_blocks = N_pad // block_t
    n_v_blocks = V_pad // block_v
    V_real = int(vocab_size)
    bt = int(block_t)
    bv = int(block_v)
    mm_dtype = x_cat.dtype

    # 1. dX_cat kernel: grid = (n_t_blocks, n_v_blocks); dx_ref stays pinned in VMEM across j.
    def _dx_kernel(x_ref, w_ref, b_ref, t_ref, lse_ref, pc_ref, tc_ref, dx_ref):
        j = _pl.program_id(1)
        x_tile = x_ref[...]
        w_tile = w_ref[...]
        b_tile = b_ref[...][:, 0]
        t_tile = t_ref[...][:, 0]
        lse_tile = lse_ref[...][:, 0]
        pc_tile = pc_ref[...][:, 0]
        tc_tile = tc_ref[...][:, 0]

        logits = jax.lax.dot_general(
            x_tile,
            w_tile,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) + b_tile[None, :]
        v0 = j * bv
        v_ids = v0 + jnp.arange(bv, dtype=jnp.int32)
        v_valid = v_ids < V_real
        p = jnp.where(
            v_valid[None, :],
            jnp.exp(logits - lse_tile[:, None]),
            jnp.float32(0.0),
        )
        dz = pc_tile[:, None] * p + jnp.where(
            t_tile[:, None] == v_ids[None, :],
            tc_tile[:, None],
            jnp.float32(0.0),
        )
        dx_tile = jax.lax.dot_general(
            dz.astype(mm_dtype),
            w_tile,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        is_first = j == 0
        dx_prev = jnp.where(is_first, jnp.zeros((bt, K), dtype=jnp.float32), dx_ref[...])
        dx_ref[...] = dx_prev + dx_tile

    dx_in_specs = [
        _pl.BlockSpec((bt, K), lambda i, j: (i, 0)),
        _pl.BlockSpec((bv, K), lambda i, j: (j, 0)),
        _pl.BlockSpec((bv, 1), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (i, 0)),
    ]
    dx_out_spec = _pl.BlockSpec((bt, K), lambda i, j: (i, 0))
    call_kwargs = _pallas_compiler_params(interpret, ("parallel", "arbitrary"))
    dx_cat = _pl.pallas_call(
        _dx_kernel,
        out_shape=jax.ShapeDtypeStruct((N_pad, K), jnp.float32),
        in_specs=dx_in_specs,
        out_specs=dx_out_spec,
        grid=(n_t_blocks, n_v_blocks),
        interpret=interpret,
        **call_kwargs,
    )(x_cat, w_cat, bias_col, targets_col, lse_col, p_coeff_col, t_coeff_col)

    # 2. dW_cat + db kernel: grid = (n_v_blocks, n_t_blocks); dw/db stay pinned in VMEM across j.
    def _dw_kernel(w_ref, b_ref, x_ref, t_ref, lse_ref, pc_ref, tc_ref, dw_ref, db_ref):
        i = _pl.program_id(0)
        j = _pl.program_id(1)
        w_tile = w_ref[...]
        b_tile = b_ref[...][:, 0]
        x_tile = x_ref[...]
        t_tile = t_ref[...][:, 0]
        lse_tile = lse_ref[...][:, 0]
        pc_tile = pc_ref[...][:, 0]
        tc_tile = tc_ref[...][:, 0]

        logits = jax.lax.dot_general(
            x_tile,
            w_tile,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) + b_tile[None, :]
        v0 = i * bv
        v_ids = v0 + jnp.arange(bv, dtype=jnp.int32)
        v_valid = v_ids < V_real
        p = jnp.where(
            v_valid[None, :],
            jnp.exp(logits - lse_tile[:, None]),
            jnp.float32(0.0),
        )
        dz = pc_tile[:, None] * p + jnp.where(
            t_tile[:, None] == v_ids[None, :],
            tc_tile[:, None],
            jnp.float32(0.0),
        )
        dw_tile = jax.lax.dot_general(
            dz.astype(mm_dtype),
            x_tile,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        db_tile = jnp.sum(dz, axis=0)

        is_first = j == 0
        dw_prev = jnp.where(is_first, jnp.zeros((bv, K), dtype=jnp.float32), dw_ref[...])
        db_prev = jnp.where(is_first, jnp.zeros((bv, 1), dtype=jnp.float32), db_ref[...])
        dw_ref[...] = dw_prev + dw_tile
        db_ref[...] = db_prev + db_tile[:, None]

    dw_in_specs = [
        _pl.BlockSpec((bv, K), lambda i, j: (i, 0)),
        _pl.BlockSpec((bv, 1), lambda i, j: (i, 0)),
        _pl.BlockSpec((bt, K), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (j, 0)),
        _pl.BlockSpec((bt, 1), lambda i, j: (j, 0)),
    ]
    dw_out_specs = [
        _pl.BlockSpec((bv, K), lambda i, j: (i, 0)),
        _pl.BlockSpec((bv, 1), lambda i, j: (i, 0)),
    ]
    dw_cat, db_col = _pl.pallas_call(
        _dw_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((V_pad, K), jnp.float32),
            jax.ShapeDtypeStruct((V_pad, 1), jnp.float32),
        ],
        in_specs=dw_in_specs,
        out_specs=dw_out_specs,
        grid=(n_v_blocks, n_t_blocks),
        interpret=interpret,
        **call_kwargs,
    )(w_cat, bias_col, x_cat, targets_col, lse_col, p_coeff_col, t_coeff_col)
    return dx_cat, dw_cat, db_col


def _pallas_vocab_outer_ce_sum_1d(
    x_cat: jax.Array,
    w_cat: jax.Array,
    bias_f32: jax.Array,
    targets: jax.Array,
    *,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    block_t: Optional[int] = None,
    block_v: Optional[int] = None,
    interpret: bool = False,
) -> jax.Array:
    """Exact Pallas vocab-outer CE sum over ``N`` tokens with custom VJP."""
    N, _K = x_cat.shape
    V = w_cat.shape[0]
    bt_def, bv_def = default_pallas_ce_blocks(N, V, interpret=interpret)
    bt = int(block_t) if (block_t is not None and int(block_t) > 0) else bt_def
    bv = int(block_v) if (block_v is not None and int(block_v) > 0) else bv_def
    bt = max(1, min(bt, max(bt, N)))
    bv = max(1, min(bv, max(bv, V)))
    ig = int(ignore_index)
    z_w = float(z_loss_weight)
    interp = bool(interpret)

    @jax.custom_vjp
    def _op(xc: jax.Array, wc: jax.Array, b: jax.Array, t: jax.Array) -> jax.Array:
        N_pad = ((N + bt - 1) // bt) * bt
        V_pad = ((V + bv - 1) // bv) * bv
        valid = (t != ig) & (t >= 0) & (t < V)
        safe_t = jnp.where(valid, t, jnp.int32(-1))

        x_pad = jnp.pad(xc, ((0, N_pad - N), (0, 0))) if N_pad > N else xc
        w_pad = jnp.pad(wc, ((0, V_pad - V), (0, 0))) if V_pad > V else wc
        b_pad = jnp.pad(b, (0, V_pad - V)) if V_pad > V else b
        t_pad = jnp.pad(safe_t, (0, N_pad - N), constant_values=jnp.int32(-1)) if N_pad > N else safe_t

        lse_col, tl_col = _pallas_vocab_outer_lse_fwd_call(
            x_pad, w_pad, b_pad[:, None], t_pad[:, None],
            vocab_size=V, block_t=bt, block_v=bv, interpret=interp,
        )
        lse = lse_col[:N, 0]
        tl = tl_col[:N, 0]
        mask = valid.astype(jnp.float32)
        ce = (lse - tl) * mask
        if z_w != 0.0:
            ce = ce + z_w * (lse**2) * mask
        return jnp.sum(ce)

    def _op_fwd(xc, wc, b, t):
        N_pad = ((N + bt - 1) // bt) * bt
        V_pad = ((V + bv - 1) // bv) * bv
        valid = (t != ig) & (t >= 0) & (t < V)
        safe_t = jnp.where(valid, t, jnp.int32(-1))

        x_pad = jnp.pad(xc, ((0, N_pad - N), (0, 0))) if N_pad > N else xc
        w_pad = jnp.pad(wc, ((0, V_pad - V), (0, 0))) if V_pad > V else wc
        b_pad = jnp.pad(b, (0, V_pad - V)) if V_pad > V else b
        t_pad = jnp.pad(safe_t, (0, N_pad - N), constant_values=jnp.int32(-1)) if N_pad > N else safe_t

        lse_col, tl_col = _pallas_vocab_outer_lse_fwd_call(
            x_pad, w_pad, b_pad[:, None], t_pad[:, None],
            vocab_size=V, block_t=bt, block_v=bv, interpret=interp,
        )
        lse = lse_col[:N, 0]
        tl = tl_col[:N, 0]
        mask = valid.astype(jnp.float32)
        ce = (lse - tl) * mask
        if z_w != 0.0:
            ce = ce + z_w * (lse**2) * mask
        valid_pad = jnp.pad(mask, (0, N_pad - N)) if N_pad > N else mask
        res = (x_pad, w_pad, b_pad[:, None], t_pad[:, None], lse_col, valid_pad)
        return jnp.sum(ce), res

    def _op_bwd(res, g_loss):
        x_pad, w_pad, b_col, t_col, lse_col, valid_pad = res
        scale = jnp.asarray(g_loss, dtype=jnp.float32) * valid_pad
        lse_1d = lse_col[:, 0]
        p_coeff = scale * (jnp.float32(1.0) + jnp.float32(2.0 * z_w) * lse_1d)
        t_coeff = -scale
        dx_pad, dw_pad, db_col = _pallas_vocab_outer_bwd_calls(
            x_pad, w_pad, b_col, t_col, lse_col, p_coeff[:, None], t_coeff[:, None],
            vocab_size=V, block_t=bt, block_v=bv, interpret=interp,
        )
        return (
            dx_pad[:N].astype(x_cat.dtype),
            dw_pad[:V].astype(w_cat.dtype),
            db_col[:V, 0].astype(jnp.float32),
            None,
        )

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(x_cat, w_cat, bias_f32, targets)


def pallas_vocab_outer_quad_rbf_ce_jax(
    h_emb: jax.Array,
    q_emb: jax.Array,
    tok_emb_weight: jax.Array,
    quad_c_det: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    w_h2: Optional[jax.Array] = None,
    block_t: Optional[int] = None,
    block_v: Optional[int] = None,
    interpret: bool = False,
) -> jax.Array:
    """Vocab-outer Pallas fused Quad-RBF CE with online LSE over ``V`` and custom VJP.

    Concatenates ``[h | c_det * q]`` (``[..., 2*D]``) against ``[W | w_h2]``
    (``[V, 2*D]``) so each TPU VMEM tile runs a single 128-wide MXU dot and never
    materializes ``[t_chunk, V]`` logits in HBM. Vmaps over batch axis ``B`` to
    preserve ``P("data")`` sharding with zero all-gathers.
    """
    if not has_pallas_tpu_ce():
        return chunked_quad_rbf_cross_entropy_jax(
            h_emb, q_emb, tok_emb_weight, quad_c_det, targets,
            vocab_bias=vocab_bias, ignore_index=ignore_index,
            z_loss_weight=z_loss_weight, compute_dtype=compute_dtype,
            w_h2=w_h2, ce_backend="concat_k",
        )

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

    if not interpret and not pallas_tpu_supported():
        from jax_pretrain.model import _PALLAS_TPU_CAPABILITY_REASON

        _warn_pallas_unavailable(
            _PALLAS_TPU_CAPABILITY_REASON or "capability probe failed",
            scope="Pallas CE",
        )
        return chunked_quad_rbf_cross_entropy_jax(
            h_emb, q_emb, tok_emb_weight, quad_c_det, targets,
            vocab_bias=vocab_bias, ignore_index=ignore_index,
            z_loss_weight=z_loss_weight, compute_dtype=compute_dtype,
            w_h2=w_h2, ce_backend="concat_k",
        )

    def _impl() -> jax.Array:
        w = tok_emb_weight
        vocab_size = w.shape[0]
        w_h2_eff = _quad_rbf_w_h2(w, jnp.float32) if w_h2 is None else w_h2
        c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
        mm_dtype = compute_dtype

        w_cat_mm = jnp.concatenate([w.astype(mm_dtype), w_h2_eff.astype(mm_dtype)], axis=-1)
        q_scaled_mm = (q.astype(jnp.float32) * c_det).astype(mm_dtype)
        x_cat_mm = jnp.concatenate([x.astype(mm_dtype), q_scaled_mm], axis=-1)  # (B, T, 2*D)
        b_f32 = (
            vocab_bias.astype(jnp.float32)
            if vocab_bias is not None
            else jnp.zeros((vocab_size,), dtype=jnp.float32)
        )

        def _per_example(
            x_b: jax.Array, t_b: jax.Array, wc: jax.Array, bc: jax.Array
        ) -> jax.Array:
            return _pallas_vocab_outer_ce_sum_1d(
                x_b,
                wc,
                bc,
                t_b,
                ignore_index=ignore_index,
                z_loss_weight=z_loss_weight,
                block_t=block_t,
                block_v=block_v,
                interpret=interpret,
            )

        mesh = None if interpret else _data_mesh_from_array(x_cat_mm)
        if mesh is not None and B % max(1, _data_mesh_size(mesh)) == 0:
            def _sharded_body(xc, wc, bc, tc):
                local = jax.vmap(
                    lambda xb, tb: _per_example(xb, tb, wc, bc)
                )(xc, tc)
                return jax.lax.psum(jnp.sum(local), "data")

            x_spec = P("data", *([None] * (x_cat_mm.ndim - 1)))
            t_spec = P("data", *([None] * (t.ndim - 1)))
            total_loss = jax.shard_map(
                _sharded_body,
                mesh=mesh,
                in_specs=(x_spec, P(), P(), t_spec),
                out_specs=P(),
                check_vma=False,
            )(x_cat_mm, w_cat_mm, b_f32, t)
        else:
            loss_per_b = jax.vmap(
                lambda xb, tb: _per_example(xb, tb, w_cat_mm, b_f32)
            )(x_cat_mm, t)
            total_loss = jnp.sum(loss_per_b)
        valid_count = jnp.sum(
            ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
        )
        return total_loss / jnp.maximum(valid_count, 1.0)

    try:
        return _impl()
    except (RuntimeError, NotImplementedError) as exc:
        _mark_pallas_tpu_unavailable(exc, scope="Pallas CE")
        return chunked_quad_rbf_cross_entropy_jax(
            h_emb, q_emb, tok_emb_weight, quad_c_det, targets,
            vocab_bias=vocab_bias, ignore_index=ignore_index,
            z_loss_weight=z_loss_weight, compute_dtype=compute_dtype,
            w_h2=w_h2, ce_backend="concat_k",
        )


# ---------------------------------------------------------------------------
# Cast-hoisted Chunked Linear CE & Concat-K Quad-RBF CE (single & stacked)
# ---------------------------------------------------------------------------


def _scan_chunked_ce_loss_per_b(
    x_chunks: jax.Array,
    w_f32: jax.Array,
    b_f32: Optional[jax.Array],
    t_chunks: jax.Array,
    *,
    ignore_index: int,
    z_loss_weight: float,
    compute_dtype: jnp.dtype,
    multi_exit: bool,
) -> jax.Array:
    """Analytic ``@jax.custom_vjp`` scanned chunked CE with hoisted ``bf16`` weight cast.

    Hoists ``w_mm = w_f32.astype(compute_dtype)`` ONCE before ``jax.lax.scan`` in
    forward and reuses ``w_mm`` directly in backward (ZERO ``bf16[V, D]`` /
    ``bf16[V, 2*D]`` weight conversions inside either ``while`` loop) while
    accumulating ``dW`` and ``db`` in full FP32 across all chunks (avoiding BF16
    gradient-accumulation truncation).

    Shapes:
      - ``multi_exit=False``: ``x_chunks`` is ``(n_chunks, B, t_chunk, D_cat)`` in
        ``compute_dtype``; returns ``(B,)`` FP32 loss sums.
      - ``multi_exit=True``: ``x_chunks`` is ``(n_chunks, B, E, t_chunk, D_cat)`` in
        ``compute_dtype``; returns ``(B, E)`` FP32 loss sums.
    """
    ig = int(ignore_index)
    z_w = float(z_loss_weight)
    mm_dtype = compute_dtype
    vocab_size = w_f32.shape[0]
    has_bias = b_f32 is not None
    b_eff = b_f32 if b_f32 is not None else jnp.zeros((vocab_size,), dtype=jnp.float32)

    @jax.custom_vjp
    def _scan_op(xc: jax.Array, wf: jax.Array, bf: jax.Array, tc: jax.Array) -> jax.Array:
        w_mm = wf.astype(mm_dtype)

        def fwd_body(carry, inputs):
            x_c, t_c = inputs
            if multi_exit:
                logits = jnp.einsum("betd,vd->betv", x_c, w_mm, preferred_element_type=jnp.float32)
            else:
                logits = jnp.einsum("btd,vd->btv", x_c, w_mm, preferred_element_type=jnp.float32)
            if has_bias:
                logits = logits + bf
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            valid = (t_c != ig) & (t_c >= 0) & (t_c < vocab_size)
            safe_t = jnp.where(valid, t_c, 0)
            if multi_exit:
                mask = valid.astype(jnp.float32)[:, None, :]
                target_logit = jnp.take_along_axis(
                    logits, safe_t[:, None, :, None], axis=-1
                ).squeeze(-1)
                ce = (lse - target_logit) * mask
                delta = jnp.sum(ce, axis=2)
                if z_w != 0.0:
                    delta = delta + jnp.sum(z_w * (lse**2) * mask, axis=2)
            else:
                mask = valid.astype(jnp.float32)
                target_logit = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
                ce = (lse - target_logit) * mask
                delta = jnp.sum(ce, axis=1)
                if z_w != 0.0:
                    delta = delta + jnp.sum(z_w * (lse**2) * mask, axis=1)
            return carry + delta, None

        init_carry = (
            jnp.zeros_like(xc[0, :, :, 0, 0], dtype=jnp.float32)
            if multi_exit
            else jnp.zeros_like(tc[0, :, 0], dtype=jnp.float32)
        )
        total_per_b, _ = jax.lax.scan(fwd_body, init_carry, (xc, tc))
        return total_per_b

    def _scan_fwd(xc, wf, bf, tc):
        # Cast w ONCE before scan and save only the compact mm_dtype weight as residual.
        w_mm = wf.astype(mm_dtype)

        def fwd_body(carry, inputs):
            x_c, t_c = inputs
            if multi_exit:
                logits = jnp.einsum("betd,vd->betv", x_c, w_mm, preferred_element_type=jnp.float32)
            else:
                logits = jnp.einsum("btd,vd->btv", x_c, w_mm, preferred_element_type=jnp.float32)
            if has_bias:
                logits = logits + bf
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            valid = (t_c != ig) & (t_c >= 0) & (t_c < vocab_size)
            safe_t = jnp.where(valid, t_c, 0)
            if multi_exit:
                mask = valid.astype(jnp.float32)[:, None, :]
                target_logit = jnp.take_along_axis(
                    logits, safe_t[:, None, :, None], axis=-1
                ).squeeze(-1)
                ce = (lse - target_logit) * mask
                delta = jnp.sum(ce, axis=2)
                if z_w != 0.0:
                    delta = delta + jnp.sum(z_w * (lse**2) * mask, axis=2)
            else:
                mask = valid.astype(jnp.float32)
                target_logit = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
                ce = (lse - target_logit) * mask
                delta = jnp.sum(ce, axis=1)
                if z_w != 0.0:
                    delta = delta + jnp.sum(z_w * (lse**2) * mask, axis=1)
            return carry + delta, None

        init_carry = (
            jnp.zeros_like(xc[0, :, :, 0, 0], dtype=jnp.float32)
            if multi_exit
            else jnp.zeros_like(tc[0, :, 0], dtype=jnp.float32)
        )
        total_per_b, _ = jax.lax.scan(fwd_body, init_carry, (xc, tc))
        return total_per_b, (xc, w_mm, bf, tc)

    def _scan_bwd(res, g_per_b):
        xc, w_mm, bf, tc = res
        g_f32 = jnp.asarray(g_per_b, dtype=jnp.float32)

        def bwd_body(carry, inputs):
            dw_acc, db_acc = carry
            x_c, t_c = inputs
            if multi_exit:
                logits = jnp.einsum("betd,vd->betv", x_c, w_mm, preferred_element_type=jnp.float32)
            else:
                logits = jnp.einsum("btd,vd->btv", x_c, w_mm, preferred_element_type=jnp.float32)
            if has_bias:
                logits = logits + bf
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            probs = jnp.exp(logits - lse[..., None])
            valid = (t_c != ig) & (t_c >= 0) & (t_c < vocab_size)
            safe_t = jnp.where(valid, t_c, 0)
            if multi_exit:
                scale = g_f32[:, :, None] * valid.astype(jnp.float32)[:, None, :]  # (B, E, t)
                p_coeff = scale * (jnp.float32(1.0) + jnp.float32(2.0 * z_w) * lse)
                dz = probs * p_coeff[..., None]
                # Subtract scale at target index without materializing a dense one_hot tensor.
                t_oh = jax.nn.one_hot(safe_t, vocab_size, dtype=jnp.float32)  # (B, t, V)
                dz = dz - scale[..., None] * t_oh[:, None, :, :]
                dz_mm = dz.astype(mm_dtype)
                dx_c = jnp.einsum(
                    "betv,vd->betd", dz_mm, w_mm, preferred_element_type=jnp.float32
                ).astype(mm_dtype)
                dw_c = jnp.einsum(
                    "betv,betd->vd", dz_mm, x_c, preferred_element_type=jnp.float32
                )
                db_c = jnp.sum(dz, axis=(0, 1, 2)) if has_bias else db_acc
            else:
                scale = g_f32[:, None] * valid.astype(jnp.float32)  # (B, t)
                p_coeff = scale * (jnp.float32(1.0) + jnp.float32(2.0 * z_w) * lse)
                dz = probs * p_coeff[..., None]
                t_oh = jax.nn.one_hot(safe_t, vocab_size, dtype=jnp.float32)  # (B, t, V)
                dz = dz - scale[..., None] * t_oh
                dz_mm = dz.astype(mm_dtype)
                dx_c = jnp.einsum(
                    "btv,vd->btd", dz_mm, w_mm, preferred_element_type=jnp.float32
                ).astype(mm_dtype)
                dw_c = jnp.einsum(
                    "btv,btd->vd", dz_mm, x_c, preferred_element_type=jnp.float32
                )
                db_c = jnp.sum(dz, axis=(0, 1)) if has_bias else db_acc
            dw_acc = dw_acc + dw_c
            db_acc = (db_acc + db_c) if has_bias else db_acc
            return (dw_acc, db_acc), dx_c

        init_dw = jnp.zeros(w_mm.shape, dtype=jnp.float32)
        init_db = jnp.zeros((vocab_size,), dtype=jnp.float32)
        (dw_total, db_total), dx_chunks = jax.lax.scan(bwd_body, (init_dw, init_db), (xc, tc))
        db_out = db_total if has_bias else jnp.zeros_like(bf)
        return dx_chunks, dw_total.astype(w_f32.dtype), db_out, None

    _scan_op.defvjp(_scan_fwd, _scan_bwd)
    return _scan_op(x_chunks, w_f32, b_eff, t_chunks)


def _choose_vblock_size(
    vocab_size: int,
    batch_local: int,
    n_exits: int,
    t_chunk: int,
    requested: Optional[int] = None,
) -> int:
    V = max(1, int(vocab_size))
    if requested is not None and int(requested) > 0:
        bv = int(requested)
    else:
        # Prefer a 128-multiple divisor of V (zero V_pad: e.g. 2560 for V=248320)
        # instead of 8192, which padded V to 253,952 (+2.27%).
        bv = _select_vblock_bv(V)
        bv = max(1, bv)
    # Bound the per-tile fp32 logits slab to the VMEM tile budget (8 MiB) rather
    # than 64 MiB, which is larger than v5e's 16 MiB VMEM once exp/p buffers are
    # counted. When not explicitly requested, keep zero V_pad by picking the
    # largest 128-multiple divisor of V that fits the remaining budget.
    denom = max(1, int(batch_local) * max(1, int(n_exits)) * max(1, int(t_chunk)) * 4)
    max_bv = max(1, int(_CE_VBLOCK_TILE_BUDGET_BYTES) // denom)
    if bv > max_bv:
        if requested is None:
            bv = _largest_vblock_bv_le(V, max_bv)
        else:
            bv = max_bv
    if requested is None and bv > V:
        bv = V
    return max(1, int(bv))


def _scan_chunked_ce_loss_per_b_vblock(
    x_chunks: jax.Array,
    w_f32: jax.Array,
    b_f32: Optional[jax.Array],
    t_chunks: jax.Array,
    *,
    ignore_index: int,
    z_loss_weight: float,
    compute_dtype: jnp.dtype,
    multi_exit: bool,
    v_block_size: Optional[int] = None,
) -> jax.Array:
    """Pure-XLA vocab-blocked online-LSE CE with analytic custom_vjp.

    Scans ``V`` in blocks of ``v_block_size`` (default <= 8192) and keeps only
    fp32 ``(m, l)`` online-LSE state per row. ``[B, E, t_chunk, V]`` fp32
    logits never materialize; the backward pass re-streams ``[V_block, D]``
    weight blocks and accumulates ``dx``/``dW``/``db`` in fp32. Fully
    differentiable with exact math parity vs the materialized ``concat_k`` CE.
    """
    ig = int(ignore_index)
    z_w = float(z_loss_weight)
    mm_dtype = compute_dtype
    V = int(w_f32.shape[0])
    D = int(w_f32.shape[-1])
    has_bias = b_f32 is not None
    b_eff = b_f32 if b_f32 is not None else jnp.zeros((V,), dtype=jnp.float32)
    C = int(x_chunks.shape[0])
    B = int(x_chunks.shape[1])
    if multi_exit:
        E = int(x_chunks.shape[2])
        tc = int(x_chunks.shape[3])
        lse_shape = (B, E, tc)
        row_shape = (B, E)
    else:
        E = 1
        tc = int(x_chunks.shape[2])
        lse_shape = (B, tc)
        row_shape = (B,)
    bv = _choose_vblock_size(V, B, E, tc, requested=v_block_size)
    n_vb = (V + bv - 1) // bv
    V_pad = n_vb * bv

    def _compute_forward(
        xc_in: jax.Array,
        w_in: jax.Array,
        b_in: jax.Array,
        tc_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        x_mm = jnp.asarray(xc_in).astype(mm_dtype)
        w_mm = jnp.asarray(w_in).astype(mm_dtype)
        if V_pad > V:
            w_pad = jnp.pad(w_mm, ((0, V_pad - V), (0, 0)))
            b_pad = jnp.pad(jnp.asarray(b_in, dtype=jnp.float32), (0, V_pad - V))
        else:
            w_pad = w_mm
            b_pad = jnp.asarray(b_in, dtype=jnp.float32)
        w_blocks = w_pad.reshape((n_vb, bv, D))
        b_blocks = b_pad.reshape((n_vb, bv))
        v_blocks = jnp.arange(n_vb, dtype=jnp.int32)

        def _fwd_chunk(carry_loss, inputs):
            x_c, t_c = inputs
            valid = (t_c != ig) & (t_c >= 0) & (t_c < V)  # (B, tc)
            safe_t = jnp.where(valid, t_c, jnp.int32(-1))
            init_m = jnp.full(lse_shape, -jnp.inf, dtype=jnp.float32)
            init_l = jnp.zeros(lse_shape, dtype=jnp.float32)
            init_tl = jnp.zeros(lse_shape, dtype=jnp.float32)

            def _vbody(carry, vblk):
                m, l, tl = carry
                vb_idx, w_b, b_b = vblk
                v_start = vb_idx * bv
                v_ids = v_start + jnp.arange(bv, dtype=jnp.int32)
                valid_v = v_ids < V
                if multi_exit:
                    logits = jnp.einsum(
                        "betd,vd->betv", x_c, w_b, preferred_element_type=jnp.float32
                    )
                else:
                    logits = jnp.einsum(
                        "btd,vd->btv", x_c, w_b, preferred_element_type=jnp.float32
                    )
                logits = logits + b_b
                logits = jnp.where(
                    valid_v.reshape((1,) * (logits.ndim - 1) + (bv,)),
                    logits,
                    jnp.float32(-jnp.inf),
                )
                in_block = valid & (t_c >= v_start) & (t_c < v_start + bv)  # (B, tc)
                local_idx = jnp.clip(t_c - v_start, 0, bv - 1)  # (B, tc)
                if multi_exit:
                    local_idx_b = jnp.broadcast_to(
                        local_idx[:, None, :, None], (B, E, tc, 1)
                    )
                    in_block_b = jnp.broadcast_to(in_block[:, None, :], lse_shape)
                else:
                    local_idx_b = local_idx[..., None]
                    in_block_b = in_block
                target_val = jnp.take_along_axis(
                    logits, local_idx_b, axis=-1
                ).squeeze(-1)
                block_max = jnp.max(logits, axis=-1)
                new_m = jnp.maximum(m, block_max)
                safe_new_m = jnp.where(jnp.isfinite(new_m), new_m, jnp.float32(0.0))
                corr = jnp.where(
                    jnp.isfinite(m), jnp.exp(m - safe_new_m), jnp.float32(0.0)
                )
                exp_b = jnp.exp(logits - safe_new_m[..., None])
                new_l = l * corr + jnp.sum(exp_b, axis=-1)
                new_tl = jnp.where(in_block_b, target_val, tl)
                return (new_m, new_l, new_tl), None

            (m, l, tl), _ = jax.lax.scan(
                _vbody,
                (init_m, init_l, init_tl),
                (v_blocks, w_blocks, b_blocks),
            )
            lse = m + jnp.log(jnp.maximum(l, jnp.float32(1e-38)))
            mask = valid.astype(jnp.float32)  # (B, tc)
            if multi_exit:
                mask_e = mask[:, None, :]
                ce = (lse - tl) * mask_e
                if z_w != 0.0:
                    ce = ce + jnp.float32(z_w) * (lse**2) * mask_e
                delta = jnp.sum(ce, axis=2)  # (B, E)
            else:
                ce = (lse - tl) * mask
                if z_w != 0.0:
                    ce = ce + jnp.float32(z_w) * (lse**2) * mask
                delta = jnp.sum(ce, axis=1)  # (B,)
            return carry_loss + delta, lse

        total_per_row, lse_chunks = jax.lax.scan(
            _fwd_chunk,
            jnp.zeros(row_shape, dtype=jnp.float32),
            (x_mm, tc_in),
        )
        return total_per_row, lse_chunks, x_mm, w_pad, b_pad

    @jax.custom_vjp
    def _scan_op(
        xc: jax.Array, wf: jax.Array, b: jax.Array, tc_in: jax.Array
    ) -> jax.Array:
        total, _lse, _xm, _wp, _bp = _compute_forward(xc, wf, b, tc_in)
        return total

    def _scan_fwd(xc, wf, b, tc_in):
        total, lse_chunks, x_mm, w_pad, b_pad = _compute_forward(xc, wf, b, tc_in)
        return total, (x_mm, w_pad, b_pad, tc_in, lse_chunks)

    def _scan_bwd(res, g_per_b):
        x_mm, w_pad, b_pad, tc_in, lse_chunks = res
        g_f32 = jnp.asarray(g_per_b, dtype=jnp.float32)
        w_blocks = w_pad.reshape((n_vb, bv, D))
        b_blocks = b_pad.reshape((n_vb, bv))
        if multi_exit:
            R = B * E
            x_flat = x_mm.reshape((C, R, tc, D))
            lse_flat = lse_chunks.reshape((C, R, tc))
        else:
            R = B
            x_flat = x_mm.reshape((C, B, tc, D))
            lse_flat = lse_chunks.reshape((C, B, tc))

        def _outer_body(dx_acc, vblk):
            vb_idx, w_b, b_b = vblk
            v_start = vb_idx * bv
            v_ids = v_start + jnp.arange(bv, dtype=jnp.int32)
            valid_v = v_ids < V

            def _bwd_chunk(carry_b, inputs):
                dw_acc, db_acc = carry_b
                x_c, lse_c, t_c = inputs  # (R, tc, D), (R, tc), (B, tc)
                valid = (t_c != ig) & (t_c >= 0) & (t_c < V)
                safe_t = jnp.where(valid, t_c, jnp.int32(-1))
                if multi_exit:
                    scale = (
                        g_f32[:, :, None] * valid.astype(jnp.float32)[:, None, :]
                    ).reshape((R, tc))
                    safe_t_flat = jnp.broadcast_to(
                        safe_t[:, None, :], (B, E, tc)
                    ).reshape((R, tc))
                else:
                    scale = (g_f32[:, None] * valid.astype(jnp.float32)).reshape(
                        (R, tc)
                    )
                    safe_t_flat = safe_t
                p_coeff = scale * (jnp.float32(1.0) + jnp.float32(2.0 * z_w) * lse_c)
                logits = (
                    jnp.einsum(
                        "rtd,vd->rtv",
                        x_c,
                        w_b,
                        preferred_element_type=jnp.float32,
                    )
                    + b_b
                )
                logits = jnp.where(
                    valid_v.reshape((1, 1, bv)), logits, jnp.float32(-jnp.inf)
                )
                probs = jnp.exp(logits - lse_c[:, :, None])
                dz = probs * p_coeff[:, :, None]
                target_mask = v_ids[None, None, :] == safe_t_flat[:, :, None]
                dz = dz - scale[:, :, None] * target_mask.astype(jnp.float32)
                dz_mm = dz.astype(mm_dtype)
                dx_c = jnp.einsum(
                    "rtv,vd->rtd",
                    dz_mm,
                    w_b,
                    preferred_element_type=jnp.float32,
                )
                dw_c = jnp.einsum(
                    "rtv,rtd->vd",
                    dz_mm,
                    x_c,
                    preferred_element_type=jnp.float32,
                )
                db_c = jnp.sum(dz, axis=(0, 1))
                return (dw_acc + dw_c, db_acc + db_c), dx_c

            (dw_b, db_b), dx_flat = jax.lax.scan(
                _bwd_chunk,
                (
                    jnp.zeros((bv, D), dtype=jnp.float32),
                    jnp.zeros((bv,), dtype=jnp.float32),
                ),
                (x_flat, lse_flat, tc_in),
            )
            return dx_acc + dx_flat.reshape(x_mm.shape), (dw_b, db_b)

        init_dx = jnp.zeros(x_mm.shape, dtype=jnp.float32)
        dx_total, (dw_blocks, db_blocks) = jax.lax.scan(
            _outer_body,
            init_dx,
            (jnp.arange(n_vb, dtype=jnp.int32), w_blocks, b_blocks),
        )
        dx_out = dx_total.astype(x_mm.dtype)
        dw_out = dw_blocks.reshape((V_pad, D))[:V].astype(w_f32.dtype)
        if has_bias:
            db_out = db_blocks.reshape((V_pad,))[:V].astype(b_pad.dtype)
        else:
            db_out = jnp.zeros_like(b_pad[:V])
        return dx_out, dw_out, db_out, None

    _scan_op.defvjp(_scan_fwd, _scan_bwd)
    return _scan_op(x_chunks, w_f32, b_eff, t_chunks)


def _make_ce_scan(
    x_chunks: jax.Array,
    w_f32: jax.Array,
    b_f32: Optional[jax.Array],
    t_chunks: jax.Array,
    *,
    use_vblock: bool,
    v_block_size: Optional[int],
    ignore_index: int,
    z_loss_weight: float,
    compute_dtype: jnp.dtype,
    multi_exit: bool,
) -> jax.Array:
    if use_vblock:
        return _scan_chunked_ce_loss_per_b_vblock(
            x_chunks,
            w_f32,
            b_f32,
            t_chunks,
            ignore_index=ignore_index,
            z_loss_weight=z_loss_weight,
            compute_dtype=compute_dtype,
            multi_exit=multi_exit,
            v_block_size=v_block_size,
        )
    return _scan_chunked_ce_loss_per_b(
        x_chunks,
        w_f32,
        b_f32,
        t_chunks,
        ignore_index=ignore_index,
        z_loss_weight=z_loss_weight,
        compute_dtype=compute_dtype,
        multi_exit=multi_exit,
    )


def chunked_linear_cross_entropy_jax(
    h_emb: jax.Array,
    tok_emb_weight: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    v_block_size: Optional[int] = None,
    block_v: Optional[int] = None,
    batch_local: Optional[int] = None,
) -> jax.Array:
    """Exact chunked linear projection + cross-entropy (with optional z-loss).

    Hoists ``w_mm = tok_emb_weight.astype(compute_dtype)`` and ``b_f32`` BEFORE
    ``jax.lax.scan`` (zero ``bf16[V, D]`` weight converts inside either forward
    or backward ``while`` loop) while accumulating ``dW`` in FP32. Keeps batch
    axis ``B`` outside the scan (sharded ``P("data")`` with zero all-gather).
    """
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

    vocab_size = tok_emb_weight.shape[0]
    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=1,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend=ce_backend,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    if t_padded > T:
        x = jnp.pad(x, ((0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    mm_dtype = compute_dtype
    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None

    x_chunks = jnp.swapaxes(x.astype(mm_dtype).reshape(B, n_chunks, t_c_eff, D), 0, 1)
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_c_eff), 0, 1)

    total_loss_per_b = _make_ce_scan(
        x_chunks,
        tok_emb_weight,
        b_f32,
        t_chunks,
        use_vblock=_should_use_vblock_ce(ce_backend, vocab_size),
        v_block_size=v_block_size if v_block_size is not None else block_v,
        ignore_index=ignore_index,
        z_loss_weight=z_w,
        compute_dtype=mm_dtype,
        multi_exit=False,
    )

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
    t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    pallas_interpret: bool = False,
    block_t: Optional[int] = None,
    block_v: Optional[int] = None,
    v_block_size: Optional[int] = None,
    batch_local: Optional[int] = None,
) -> jax.Array:
    """Memory-safe chunked Concat-K (or Pallas vocab-outer) CE for the Quad-RBF head.

    Hoists ``w_bf16`` and ``w_h2_bf16`` BEFORE ``jax.lax.scan`` (zero ``[V, D]``
    or ``[V, 2*D]`` converts inside the backward ``while`` loop), accumulates
    ``dW`` in FP32, and computes a single Concat-K projection
    ``[h | c_det * q] @ [W | w_h2]^T + b`` (128-wide MXU tile, half the logit
    HBM traffic of two separate projections). On TPU when ``ce_backend`` is
    ``"auto"`` or ``"pallas"``, dispatches to the Pallas vocab-outer fused kernel
    with online LSE over ``V``.
    """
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

    vocab_size = tok_emb_weight.shape[0]
    if _should_use_pallas_ce(ce_backend, vocab_size, pallas_interpret=pallas_interpret):
        return pallas_vocab_outer_quad_rbf_ce_jax(
            x,
            q,
            tok_emb_weight,
            quad_c_det,
            t,
            vocab_bias=vocab_bias,
            ignore_index=ignore_index,
            z_loss_weight=z_w,
            compute_dtype=compute_dtype,
            w_h2=w_h2,
            block_t=block_t,
            block_v=block_v,
            interpret=pallas_interpret,
        )

    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=1,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend=ce_backend,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    if t_padded > T:
        x = jnp.pad(x, ((0, 0), (0, t_padded - T), (0, 0)))
        q = jnp.pad(q, ((0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    w = tok_emb_weight  # (V, D) FP32 master
    w_h2_eff = _quad_rbf_w_h2(w, jnp.float32) if w_h2 is None else w_h2  # (V, D) FP32
    # Bound c_det to [0, 1] to prevent the 68x drift observed in Stage 1 (#347).
    c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
    mm_dtype = compute_dtype

    # Concatenate [W | w_h2] -> [V, 2*D] in FP32 outside scan; _scan_chunked_ce_loss_per_b
    # hoists the single w_cat -> mm_dtype cast before lax.scan and accumulates dW in FP32.
    w_cat_f32 = jnp.concatenate([w.astype(jnp.float32), w_h2_eff.astype(jnp.float32)], axis=-1)
    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None

    q_scaled_mm = (q.astype(jnp.float32) * c_det).astype(mm_dtype)
    x_cat_mm = jnp.concatenate([x.astype(mm_dtype), q_scaled_mm], axis=-1)  # (B, t_padded, 2*D)
    D2 = x_cat_mm.shape[-1]

    x_cat_chunks = jnp.swapaxes(x_cat_mm.reshape(B, n_chunks, t_c_eff, D2), 0, 1)
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_c_eff), 0, 1)

    total_loss_per_b = _make_ce_scan(
        x_cat_chunks,
        w_cat_f32,
        b_f32,
        t_chunks,
        use_vblock=_should_use_vblock_ce(ce_backend, vocab_size),
        v_block_size=v_block_size if v_block_size is not None else block_v,
        ignore_index=ignore_index,
        z_loss_weight=z_w,
        compute_dtype=mm_dtype,
        multi_exit=False,
    )

    total_loss = jnp.sum(total_loss_per_b)
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return total_loss / jnp.maximum(valid_count, 1.0)


def stacked_quad_rbf_cross_entropy_jax(
    h_embs: jax.Array | Sequence[jax.Array],
    q_embs: jax.Array | Sequence[jax.Array],
    tok_emb_weight: jax.Array,
    quad_c_det: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    w_h2: Optional[jax.Array] = None,
    t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    pallas_interpret: bool = False,
    block_t: Optional[int] = None,
    block_v: Optional[int] = None,
    v_block_size: Optional[int] = None,
    batch_local: Optional[int] = None,
) -> jax.Array:
    """Multi-exit Stacked Concat-K (or Pallas vocab-outer) Quad-RBF CE.

    Stacks ``E`` supervised exits into one ``jax.lax.scan`` (streaming ``[W | w_h2]``
    once per chunk across all exits instead of ``E`` times) with Concat-K
    ``[h | c_det * q] @ [W | w_h2]^T`` (128-wide MXU tile), hoisted ``bf16``
    weight casts, and FP32 ``dW`` accumulation. Keeps batch axis ``B`` sharded
    ``P("data")`` outside the scan.

    Returns FP32 per-exit losses of shape ``(E,)``.
    """
    h_stack = jnp.stack(list(h_embs), axis=1) if isinstance(h_embs, (list, tuple)) else jnp.swapaxes(h_embs, 0, 1)
    q_stack = jnp.stack(list(q_embs), axis=1) if isinstance(q_embs, (list, tuple)) else jnp.swapaxes(q_embs, 0, 1)
    # h_stack, q_stack: (B, E, T, D) with B on axis 0 (P("data")-sharded).
    B, E, T, D = h_stack.shape
    if B == 0 or E == 0 or T == 0:
        return jnp.zeros((E,), dtype=jnp.float32)

    z_w = float(z_loss_weight)
    w = tok_emb_weight
    vocab_size = w.shape[0]
    w_h2_eff = _quad_rbf_w_h2(w, jnp.float32) if w_h2 is None else w_h2
    c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
    mm_dtype = compute_dtype

    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None
    q_scaled_mm = (q_stack.astype(jnp.float32) * c_det).astype(mm_dtype)
    x_cat_mm = jnp.concatenate([h_stack.astype(mm_dtype), q_scaled_mm], axis=-1)  # (B, E, T, 2*D)
    D2 = x_cat_mm.shape[-1]

    if _should_use_pallas_ce(ce_backend, vocab_size, pallas_interpret=pallas_interpret):
        def _pallas_stacked_impl() -> jax.Array:
            w_cat_mm = jnp.concatenate([w.astype(mm_dtype), w_h2_eff.astype(mm_dtype)], axis=-1)
            b_use = b_f32 if b_f32 is not None else jnp.zeros((vocab_size,), dtype=jnp.float32)

            def _per_example_all_exits(
                x_be: jax.Array, t_b: jax.Array, wc: jax.Array, bc: jax.Array
            ) -> jax.Array:
                # x_be: (E, T, 2*D), t_b: (T,) -> per-exit sums (E,)
                return jax.vmap(
                    lambda x_e: _pallas_vocab_outer_ce_sum_1d(
                        x_e,
                        wc,
                        bc,
                        t_b,
                        ignore_index=ignore_index,
                        z_loss_weight=z_w,
                        block_t=block_t,
                        block_v=block_v,
                        interpret=pallas_interpret,
                    )
                )(x_be)

            valid_count = jnp.sum(
                ((targets != ignore_index) & (targets >= 0) & (targets < vocab_size)).astype(jnp.float32)
            )
            mesh = None if pallas_interpret else _data_mesh_from_array(x_cat_mm)
            if mesh is not None and B % max(1, _data_mesh_size(mesh)) == 0:
                def _sharded_body(xc, wc, bc, tc):
                    loss_local_be = jax.vmap(
                        lambda xb, tb: _per_example_all_exits(xb, tb, wc, bc)
                    )(xc, tc)  # (B_local, E)
                    return jax.lax.psum(jnp.sum(loss_local_be, axis=0), "data")

                x_spec = P("data", *([None] * (x_cat_mm.ndim - 1)))
                t_spec = P("data", *([None] * (targets.ndim - 1)))
                loss_sum_e = jax.shard_map(
                    _sharded_body,
                    mesh=mesh,
                    in_specs=(x_spec, P(), P(), t_spec),
                    out_specs=P(),
                    check_vma=False,
                )(x_cat_mm, w_cat_mm, b_use, targets)
                return loss_sum_e / jnp.maximum(valid_count, 1.0)

            loss_per_be = jax.vmap(
                lambda xb, tb: _per_example_all_exits(xb, tb, w_cat_mm, b_use)
            )(x_cat_mm, targets)  # (B, E)
            return jnp.sum(loss_per_be, axis=0) / jnp.maximum(valid_count, 1.0)

        try:
            return _pallas_stacked_impl()
        except (RuntimeError, NotImplementedError) as exc:
            _mark_pallas_tpu_unavailable(exc, scope="Pallas CE")

    w_cat_f32 = jnp.concatenate([w.astype(jnp.float32), w_h2_eff.astype(jnp.float32)], axis=-1)

    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=E,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend=ce_backend,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    t = targets
    if t_padded > T:
        x_cat_mm = jnp.pad(x_cat_mm, ((0, 0), (0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    # Axis 0 = n_chunks (scanned); axis 1 = B (remains P("data")-sharded); axis 2 = E.
    x_chunks = jnp.transpose(
        x_cat_mm.reshape(B, E, n_chunks, t_c_eff, D2), (2, 0, 1, 3, 4)
    )
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_c_eff), 0, 1)

    total_loss_per_be = _make_ce_scan(
        x_chunks,
        w_cat_f32,
        b_f32,
        t_chunks,
        use_vblock=_should_use_vblock_ce(ce_backend, vocab_size),
        v_block_size=v_block_size if v_block_size is not None else block_v,
        ignore_index=ignore_index,
        z_loss_weight=z_w,
        compute_dtype=mm_dtype,
        multi_exit=True,
    )

    total_loss_per_e = jnp.sum(total_loss_per_be, axis=0)
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return total_loss_per_e / jnp.maximum(valid_count, 1.0)


def stacked_linear_cross_entropy_jax(
    h_embs: jax.Array | Sequence[jax.Array],
    tok_emb_weight: jax.Array,
    targets: jax.Array,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    v_block_size: Optional[int] = None,
    block_v: Optional[int] = None,
    batch_local: Optional[int] = None,
) -> jax.Array:
    """Multi-exit stacked chunked linear CE with hoisted ``bf16`` weight cast & FP32 ``dW`` accum.

    Returns FP32 per-exit losses of shape ``(E,)``.
    """
    h_stack = jnp.stack(list(h_embs), axis=1) if isinstance(h_embs, (list, tuple)) else jnp.swapaxes(h_embs, 0, 1)
    B, E, T, D = h_stack.shape
    if B == 0 or E == 0 or T == 0:
        return jnp.zeros((E,), dtype=jnp.float32)

    z_w = float(z_loss_weight)
    mm_dtype = compute_dtype
    vocab_size = tok_emb_weight.shape[0]
    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None

    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=E,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend=ce_backend,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    t = targets
    h_mm = h_stack.astype(mm_dtype)
    if t_padded > T:
        h_mm = jnp.pad(h_mm, ((0, 0), (0, 0), (0, t_padded - T), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, t_padded - T)), constant_values=ignore_index)

    x_chunks = jnp.transpose(h_mm.reshape(B, E, n_chunks, t_c_eff, D), (2, 0, 1, 3, 4))
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_c_eff), 0, 1)

    total_loss_per_be = _make_ce_scan(
        x_chunks,
        tok_emb_weight,
        b_f32,
        t_chunks,
        use_vblock=_should_use_vblock_ce(ce_backend, vocab_size),
        v_block_size=v_block_size if v_block_size is not None else block_v,
        ignore_index=ignore_index,
        z_loss_weight=z_w,
        compute_dtype=mm_dtype,
        multi_exit=True,
    )

    total_loss_per_e = jnp.sum(total_loss_per_be, axis=0)
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return total_loss_per_e / jnp.maximum(valid_count, 1.0)


# ---------------------------------------------------------------------------
# Offline Top-K Knowledge Distillation loss (pure JAX port of losses.py / triton_kd.py)
# ---------------------------------------------------------------------------


def compute_topk_kd_stats_jax(
    s_topk_logits: jax.Array,
    lse_t: jax.Array,
    topk_logits: jax.Array,
    temperature: float,
    *,
    tail_bucket: bool = True,
    teacher_logZ: Optional[jax.Array] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    eps: float = 1e-7,
) -> jax.Array:
    """Exact per-token Top-K KL divergence (pure JAX port of ``triton_kd.compute_topk_kd_stats``).

    Supports ``forward``, ``skew`` (DistiLLM alpha-SKL), ``reverse``, and ``jsd``
    with optional exact residual tail bucket (active when ``temperature == 1.0`` or
    ``teacher_logZ is not None``). Returns FP32 per-token KL of shape ``lse_t.shape``.
    """
    if kl_mode not in ("forward", "skew", "reverse", "jsd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', or 'jsd'."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    inv_t = 1.0 / float(temperature)
    t2 = float(temperature) * float(temperature)
    eps_f = jnp.float32(eps)
    max_tail_gamma = jnp.float32(100.0)

    tl_f = topk_logits.astype(jnp.float32)
    s_topk_logp = s_topk_logits.astype(jnp.float32) * inv_t - lse_t.astype(jnp.float32)[..., None]
    s_topk_probs = jnp.exp(s_topk_logp)

    use_tail = bool(tail_bucket) and (float(temperature) == 1.0 or teacher_logZ is not None)
    if use_tail:
        if teacher_logZ is not None:
            t_logp_raw = tl_f * inv_t - teacher_logZ.astype(jnp.float32)[..., None]
        else:
            t_logp_raw = tl_f
        valid_k = (tl_f > -1e3) if teacher_logZ is None else (t_logp_raw > -1e3)
        t_probs_raw = jnp.where(valid_k, jnp.exp(jnp.where(valid_k, t_logp_raw, 0.0)), 0.0)
        m_t_raw = jnp.sum(t_probs_raw, axis=-1)
        renorm = jnp.maximum(m_t_raw, 1.0)
        t_probs = t_probs_raw / renorm[..., None]
        t_logp_eff = t_logp_raw - jnp.log(renorm)[..., None]
        m_t = jnp.minimum(m_t_raw, 1.0)
        tau_t = jnp.maximum(1.0 - m_t, 0.0)

        valid_k_f = valid_k.astype(jnp.float32)
        m_s = jnp.sum(s_topk_probs * valid_k_f, axis=-1)
        q_s_raw = 1.0 - m_s
        q_s = jnp.maximum(q_s_raw, eps_f)
    else:
        t_logp_eff = jax.nn.log_softmax(tl_f * inv_t, axis=-1)
        t_probs = jnp.exp(t_logp_eff)
        valid_k = jnp.ones_like(t_probs, dtype=jnp.bool_)
        tau_t = jnp.zeros_like(lse_t, dtype=jnp.float32)
        q_s_raw = jnp.ones_like(lse_t, dtype=jnp.float32)
        q_s = jnp.ones_like(lse_t, dtype=jnp.float32)

    zero_k = jnp.zeros_like(t_probs)
    zero_n = jnp.zeros_like(tau_t)

    if kl_mode == "forward":
        kl_topk = jnp.sum(
            jnp.where(t_probs > 0.0, t_probs * (t_logp_eff - s_topk_logp), zero_k),
            axis=-1,
        )
        if use_tail:
            q_cut = jnp.maximum(tau_t / max_tail_gamma, eps_f)
            q_s_log = jnp.maximum(q_s, q_cut)
            kl_tail = jnp.where(
                tau_t > 0.0,
                tau_t * (jnp.log(jnp.maximum(tau_t, eps_f)) - jnp.log(q_s_log))
                + max_tail_gamma * jnp.maximum(q_cut - q_s, 0.0),
                zero_n,
            )
            return (kl_topk + kl_tail) * t2
        return kl_topk * t2

    if kl_mode == "skew":
        lam = float(skew_alpha)
        one_m_lam = 1.0 - lam
        mix_topk = jnp.maximum(lam * t_probs + one_m_lam * s_topk_probs, eps_f)
        kl_topk = jnp.sum(
            jnp.where(t_probs > 0.0, t_probs * (t_logp_eff - jnp.log(mix_topk)), zero_k),
            axis=-1,
        )
        if use_tail:
            mix_tail_raw = lam * tau_t + one_m_lam * q_s
            mix_tail = jnp.maximum(mix_tail_raw, eps_f)
            m_cut = jnp.maximum((one_m_lam * tau_t) / max_tail_gamma, eps_f)
            mix_tail_log = jnp.maximum(mix_tail, m_cut)
            kl_tail = jnp.where(
                tau_t > 0.0,
                tau_t * (jnp.log(jnp.maximum(tau_t, eps_f)) - jnp.log(mix_tail_log))
                + (max_tail_gamma / one_m_lam) * jnp.maximum(m_cut - mix_tail, 0.0),
                zero_n,
            )
            return (kl_topk + kl_tail) * t2
        return kl_topk * t2

    if kl_mode == "reverse":
        log_eps = jnp.float32(math.log(eps))
        t_logp_safe = jnp.maximum(t_logp_eff, log_eps)
        if use_tail:
            q_pos = valid_k & (s_topk_probs > 0.0)
            kl_topk = jnp.sum(
                jnp.where(q_pos, s_topk_probs * (s_topk_logp - t_logp_safe), zero_k),
                axis=-1,
            )
            log_tau_safe = jnp.log(jnp.maximum(tau_t, eps_f))
            tail_q_active = q_s_raw > eps_f
            kl_tail = jnp.where(tail_q_active, q_s * (jnp.log(q_s) - log_tau_safe), zero_n)
            return (kl_topk + kl_tail) * t2
        s_logp_renorm = jax.nn.log_softmax(s_topk_logits.astype(jnp.float32) * inv_t, axis=-1)
        q_renorm = jnp.exp(s_logp_renorm)
        kl_rev = jnp.sum(
            jnp.where(q_renorm > 0.0, q_renorm * (s_logp_renorm - t_logp_safe), zero_k),
            axis=-1,
        )
        return kl_rev * t2

    # kl_mode == "jsd"
    if use_tail:
        q_pos = valid_k & (s_topk_probs > 0.0)
        m_k = jnp.maximum(0.5 * (t_probs + s_topk_probs), jnp.float32(1e-20))
        log_m_k = jnp.log(m_k)
        kl_p_m_topk = jnp.sum(
            jnp.where(t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), zero_k),
            axis=-1,
        )
        kl_q_m_topk = jnp.sum(
            jnp.where(q_pos, s_topk_probs * (s_topk_logp - log_m_k), zero_k),
            axis=-1,
        )
        tail_q_active = q_s_raw > eps_f
        m_tail = jnp.maximum(0.5 * (tau_t + q_s), 0.5 * eps_f)
        log_m_tail = jnp.log(m_tail)
        kl_p_m_tail = jnp.where(
            tau_t > 0.0, tau_t * (jnp.log(jnp.maximum(tau_t, eps_f)) - log_m_tail), zero_n
        )
        kl_q_m_tail = jnp.where(tail_q_active, q_s * (jnp.log(q_s) - log_m_tail), zero_n)
        return 0.5 * (kl_p_m_topk + kl_q_m_topk + kl_p_m_tail + kl_q_m_tail) * t2

    s_logp_renorm = jax.nn.log_softmax(s_topk_logits.astype(jnp.float32) * inv_t, axis=-1)
    q_renorm = jnp.exp(s_logp_renorm)
    q_pos = q_renorm > 0.0
    m_k = jnp.maximum(0.5 * (t_probs + q_renorm), jnp.float32(1e-20))
    log_m_k = jnp.log(m_k)
    kl_p_m = jnp.sum(
        jnp.where(t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), zero_k), axis=-1
    )
    kl_q_m = jnp.sum(
        jnp.where(q_pos, q_renorm * (s_logp_renorm - log_m_k), zero_k), axis=-1
    )
    return 0.5 * (kl_p_m + kl_q_m) * t2


def chunked_quad_rbf_topk_kd_jax(
    h_emb: jax.Array,
    tok_emb_weight: jax.Array,
    teacher_topk_idx: jax.Array,
    teacher_topk_logits: jax.Array,
    targets: Optional[jax.Array] = None,
    *,
    q_emb: Optional[jax.Array] = None,
    quad_c_det: Optional[jax.Array] = None,
    vocab_bias: Optional[jax.Array] = None,
    kl_mask: Optional[jax.Array] = None,
    teacher_logZ: Optional[jax.Array] = None,
    temperature: float = 1.0,
    alpha: float = 0.7,
    tail_bucket: bool = True,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    chunk_size: int = 1024,
    t_chunk: Optional[int] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    w_h2: Optional[jax.Array] = None,
    batch_local: Optional[int] = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Memory-safe cast-hoisted Concat-K chunked Top-K KD + CE loss (pure JAX).

    Matches PyTorch ``losses.py::chunked_topk_kd_loss`` (both Quad-RBF when
    ``q_emb`` and ``quad_c_det`` are provided, and linear head otherwise).
    Returns ``(total_loss, kl_loss, ce_loss)`` in FP32 where
    ``total_loss = alpha * kl_loss + (1 - alpha) * ce_loss + z_loss``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', or 'jsd'."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    z_w = float(z_loss_weight)
    inv_t = 1.0 / float(temperature)
    use_quad = (q_emb is not None) and (quad_c_det is not None)

    if h_emb.ndim == 3:
        B, T, D = h_emb.shape
        x = h_emb
        q = q_emb
        idx = teacher_topk_idx.reshape(B, T, -1)
        t_lp = teacher_topk_logits.reshape(B, T, -1)
        t = targets.reshape(B, T) if targets is not None else None
        km = kl_mask.reshape(B, T).astype(jnp.bool_) if kl_mask is not None else None
        t_lz = teacher_logZ.reshape(B, T) if teacher_logZ is not None else None
    else:
        D = h_emb.shape[-1]
        x = h_emb.reshape(1, -1, D)
        q = q_emb.reshape(1, -1, q_emb.shape[-1]) if q_emb is not None else None
        B, T, _ = x.shape
        idx = teacher_topk_idx.reshape(1, T, -1)
        t_lp = teacher_topk_logits.reshape(1, T, -1)
        t = targets.reshape(1, T) if targets is not None else None
        km = kl_mask.reshape(1, T).astype(jnp.bool_) if kl_mask is not None else None
        t_lz = teacher_logZ.reshape(1, T) if teacher_logZ is not None else None

    if B == 0 or T == 0:
        z = jnp.zeros((), dtype=jnp.float32)
        return z, z, z

    K = idx.shape[-1]
    vocab_size = tok_emb_weight.shape[0]
    mm_dtype = compute_dtype

    # Hoist weight & bias casts BEFORE scan.
    if use_quad:
        assert q is not None and quad_c_det is not None
        w_h2_eff = _quad_rbf_w_h2(tok_emb_weight, jnp.float32) if w_h2 is None else w_h2
        c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
        w_proj_mm = jnp.concatenate(
            [tok_emb_weight.astype(mm_dtype), w_h2_eff.astype(mm_dtype)], axis=-1
        )
        q_scaled_mm = (q.astype(jnp.float32) * c_det).astype(mm_dtype)
        x_proj_mm = jnp.concatenate([x.astype(mm_dtype), q_scaled_mm], axis=-1)
    else:
        w_proj_mm = tok_emb_weight.astype(mm_dtype)
        x_proj_mm = x.astype(mm_dtype)

    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None
    D_proj = x_proj_mm.shape[-1]

    # Compute exact denominators over unpadded valid tokens BEFORE padding T.
    if t is not None:
        ce_valid_all = (t != ignore_index) & (t >= 0) & (t < vocab_size)
        ce_denom = jnp.maximum(jnp.sum(ce_valid_all.astype(jnp.float32)), 1.0)
        kl_valid_all = (ce_valid_all & km) if km is not None else ce_valid_all
        kl_denom = jnp.maximum(jnp.sum(kl_valid_all.astype(jnp.float32)), 1.0)
        z_denom = ce_denom
    else:
        ce_denom = jnp.maximum(jnp.float32(B * T), 1.0)
        kl_valid_all = km if km is not None else jnp.ones((B, T), dtype=jnp.bool_)
        kl_denom = jnp.maximum(jnp.sum(kl_valid_all.astype(jnp.float32)), 1.0)
        z_denom = kl_denom

    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=1,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend="pallas",
        use_vblock=False,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    pad_t = t_padded - T

    has_targets = t is not None
    t_eff = t if t is not None else jnp.full((B, T), ignore_index, dtype=jnp.int32)
    km_eff = km if km is not None else jnp.ones((B, T), dtype=jnp.bool_)
    has_logz = t_lz is not None
    lz_eff = t_lz.astype(jnp.float32) if t_lz is not None else jnp.zeros((B, T), dtype=jnp.float32)

    if pad_t > 0:
        x_proj_mm = jnp.pad(x_proj_mm, ((0, 0), (0, pad_t), (0, 0)))
        idx = jnp.pad(idx, ((0, 0), (0, pad_t), (0, 0)), constant_values=0)
        t_lp = jnp.pad(t_lp, ((0, 0), (0, pad_t), (0, 0)), constant_values=0.0)
        t_eff = jnp.pad(t_eff, ((0, 0), (0, pad_t)), constant_values=ignore_index)
        km_eff = jnp.pad(km_eff, ((0, 0), (0, pad_t)), constant_values=False)
        lz_eff = jnp.pad(lz_eff, ((0, 0), (0, pad_t)), constant_values=0.0)

    x_chunks = jnp.swapaxes(x_proj_mm.reshape(B, n_chunks, t_c_eff, D_proj), 0, 1)
    idx_chunks = jnp.swapaxes(idx.astype(jnp.int32).reshape(B, n_chunks, t_c_eff, K), 0, 1)
    lp_chunks = jnp.swapaxes(t_lp.astype(jnp.float32).reshape(B, n_chunks, t_c_eff, K), 0, 1)
    t_chunks = jnp.swapaxes(t_eff.reshape(B, n_chunks, t_c_eff), 0, 1)
    km_chunks = jnp.swapaxes(km_eff.reshape(B, n_chunks, t_c_eff), 0, 1)
    lz_chunks = jnp.swapaxes(lz_eff.reshape(B, n_chunks, t_c_eff), 0, 1)

    def chunk_kd_fn(x_c, idx_c, lp_c, t_c, km_c, lz_c):
        logits = jnp.einsum(
            "btd,vd->btv", x_c, w_proj_mm, preferred_element_type=jnp.float32
        )
        if b_f32 is not None:
            logits = logits + b_f32

        if float(temperature) == 1.0:
            lse_t = jax.scipy.special.logsumexp(logits, axis=-1)
            lse_1 = lse_t
        else:
            lse_t = jax.scipy.special.logsumexp(logits * inv_t, axis=-1)
            lse_1 = jax.scipy.special.logsumexp(logits, axis=-1) if (has_targets and alpha < 1.0) or z_w != 0.0 else lse_t

        safe_idx = jnp.clip(idx_c, 0, vocab_size - 1)
        s_topk_logits = jnp.take_along_axis(logits, safe_idx, axis=-1)

        kl_per_tok = compute_topk_kd_stats_jax(
            s_topk_logits,
            lse_t,
            lp_c,
            temperature,
            tail_bucket=tail_bucket,
            teacher_logZ=lz_c if has_logz else None,
            kl_mode=kl_mode,
            skew_alpha=skew_alpha,
        )

        if has_targets:
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < vocab_size)
            kl_valid = ce_valid & km_c
            kl_per_b = jnp.sum(kl_per_tok * kl_valid.astype(jnp.float32), axis=1)
            if alpha < 1.0:
                safe_t = jnp.where(ce_valid, t_c, 0)
                t_logit = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
                ce_per_b = jnp.sum((lse_1 - t_logit) * ce_valid.astype(jnp.float32), axis=1)
            else:
                ce_per_b = jnp.zeros_like(kl_per_b)
            z_valid = ce_valid
        else:
            kl_per_b = jnp.sum(kl_per_tok * km_c.astype(jnp.float32), axis=1)
            ce_per_b = jnp.zeros_like(kl_per_b)
            z_valid = km_c

        if z_w != 0.0:
            z_per_b = jnp.sum(z_w * (lse_1**2) * z_valid.astype(jnp.float32), axis=1)
        else:
            z_per_b = jnp.zeros_like(kl_per_b)
        return kl_per_b, ce_per_b, z_per_b

    chunk_kd_ckpt = jax.checkpoint(chunk_kd_fn)

    def scan_body(carry, inputs):
        kl_acc, ce_acc, z_acc = carry
        kl_c, ce_c, z_c = chunk_kd_ckpt(*inputs)
        return (kl_acc + kl_c, ce_acc + ce_c, z_acc + z_c), None

    z0 = jnp.zeros_like(t_eff[:, 0], dtype=jnp.float32)
    (kl_per_b, ce_per_b, z_per_b), _ = jax.lax.scan(
        scan_body,
        (z0, z0, z0),
        (x_chunks, idx_chunks, lp_chunks, t_chunks, km_chunks, lz_chunks),
    )

    kl_mean = jnp.sum(kl_per_b) / kl_denom
    ce_mean = jnp.sum(ce_per_b) / ce_denom
    z_mean = jnp.sum(z_per_b) / z_denom
    total = float(alpha) * kl_mean + (1.0 - float(alpha)) * ce_mean + z_mean
    return total, kl_mean, ce_mean


# ---------------------------------------------------------------------------
# v5 auxiliary losses: Sampled RBF Dispersion, LoopMTP-Latent, Tiered Quad CE
# ---------------------------------------------------------------------------


def _safe_l2_normalize(x: jax.Array, eps: float = 1e-12) -> jax.Array:
    """L2-normalize along the last axis with double-where safe norm.

    Avoids ``d/dx sqrt(0) == NaN`` poisoning masked or zero-norm rows:
    when ``||x||^2 <= eps^2``, both the numerator and the sqrt input are gated
    so the output is ``0.0`` and the gradient w.r.t. ``x`` is exact ``0.0``
    (matching PyTorch ``F.normalize`` without NaN leakage).
    """
    xf = x.astype(jnp.float32)
    sq = jnp.sum(xf * xf, axis=-1, keepdims=True)
    eps_sq = jnp.float32(eps * eps)
    valid = sq > eps_sq
    safe_sq = jnp.where(valid, sq, eps_sq)
    safe_x = jnp.where(valid, xf, jnp.zeros_like(xf))
    return safe_x / jnp.sqrt(safe_sq)


def compute_dispersion_loss_jax(
    final_normed: jax.Array,
    targets: jax.Array,
    *,
    ignore_index: int = -100,
    max_samples: int = 2048,
) -> jax.Array:
    """Sampled RBF Dispersion Loss (IsoLM arXiv:2612.17062 / arXiv:2602.00217).

    Exact port of ``model.py`` lines 6898-6921: static uniform stride subsample
    (``|S| <= 2048``), L2 normalization with ``eps=1e-12``, pairwise squared
    cosine distance ``d2 = clamp(2 - 2 u u^T, min=0)``, and masked log-mean RBF
    kernel with bandwidth ``0.5``. Note: invariant to orthogonal HadaSmooth rotation.
    """
    flat_h = final_normed.reshape(-1, final_normed.shape[-1])
    flat_valid = targets.reshape(-1) != int(ignore_index)
    n_tot = int(flat_h.shape[0])
    if n_tot <= 1:
        return jnp.zeros((), dtype=jnp.float32)
    k_sub = min(n_tot, int(max_samples))
    if n_tot > k_sub:
        idx_sub = jnp.asarray(
            (np.arange(k_sub, dtype=np.int64) * n_tot) // k_sub, dtype=jnp.int32
        )
        sel = flat_h[idx_sub]
        sel_v = flat_valid[idx_sub]
    else:
        sel = flat_h
        sel_v = flat_valid
    u = _safe_l2_normalize(sel, eps=1e-12)
    d2 = jnp.maximum(jnp.float32(2.0) - jnp.float32(2.0) * (u @ u.T), jnp.float32(0.0))
    v_f = sel_v.astype(jnp.float32)
    eye = jnp.eye(k_sub, dtype=jnp.bool_)
    pair_mask = jnp.where(eye, jnp.float32(0.0), v_f[:, None] * v_f[None, :])
    pair_cnt = jnp.sum(pair_mask)
    has_pairs = (pair_cnt > jnp.float32(0.0)).astype(jnp.float32)
    kern_sum = jnp.sum(jnp.exp(-d2 / jnp.float32(0.5)) * pair_mask)
    return jnp.log(kern_sum / jnp.maximum(pair_cnt, jnp.float32(1.0)) + jnp.float32(1e-8)) * has_pairs


def compute_loop_mtp_loss_jax(
    loop_mtp_preds: jax.Array,
    tok_emb_weight: jax.Array,
    targets: jax.Array,
    *,
    eot_mask: Optional[jax.Array] = None,
    ignore_index: int = -100,
) -> jax.Array:
    """LoopMTP-Latent future cosine alignment loss in ``d_emb`` space (arXiv:2608.03624).

    Exact port of ``model.py`` lines 6364-6388: for each intermediate loop
    ``r in 0 .. R - 2`` with ``T > r + 1``, aligns ``loop_mtp_proj(h_r)[:, :-(r+1)]``
    against ``stop_gradient(tok_emb(targets[:, r+1:]))`` over valid same-document
    tokens and averages across active loops.
    """
    n_pred = int(loop_mtp_preds.shape[0])
    T = int(targets.shape[1])
    V = int(tok_emb_weight.shape[0])
    ig = int(ignore_index)
    eot_cs = jnp.cumsum(eot_mask.astype(jnp.int32), axis=1) if eot_mask is not None else None

    loss_sum = jnp.zeros((), dtype=jnp.float32)
    cnt = 0
    for r in range(n_pred):
        shift = r + 1
        if T <= shift:
            continue
        pred_emb = loop_mtp_preds[r, :, :-shift, :].astype(jnp.float32)
        t_future = targets[:, shift:]
        valid_mtp = t_future != ig
        if eot_cs is not None:
            same_doc = eot_cs[:, :-shift] == eot_cs[:, shift:]
            valid_mtp = valid_mtp & same_doc
        safe_t = jnp.clip(t_future, 0, V - 1)
        tgt_emb = jax.lax.stop_gradient(tok_emb_weight[safe_t]).astype(jnp.float32)
        pred_n = _safe_l2_normalize(pred_emb, eps=1e-12)
        tgt_n = _safe_l2_normalize(tgt_emb, eps=1e-12)
        cos_sim = jnp.sum(pred_n * tgt_n, axis=-1)
        valid_f = valid_mtp.astype(jnp.float32)
        m_loss = jnp.sum((jnp.float32(1.0) - cos_sim) * valid_f) / jnp.maximum(
            jnp.sum(valid_f), jnp.float32(1.0)
        )
        loss_sum = loss_sum + m_loss
        cnt += 1
    if cnt == 0:
        return jnp.zeros((), dtype=jnp.float32)
    return loss_sum / jnp.float32(cnt)


def chunked_tiered_quad_cross_entropy_jax(
    normed_h: jax.Array,
    h_emb: jax.Array,
    q_emb: Optional[jax.Array],
    tok_emb_weight: jax.Array,
    head_shortlist_weight: jax.Array,
    targets: jax.Array,
    *,
    quad_c_det: Optional[jax.Array] = None,
    vocab_bias: Optional[jax.Array] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    w_h2: Optional[jax.Array] = None,
    t_chunk: Optional[int] = None,
    use_hadasmooth: bool = False,
    hadasmooth_folded: bool = False,
    batch_local: Optional[int] = None,
) -> jax.Array:
    """Memory-safe chunked CE for Tiered Quad-RBF shortlist head (``W_head[K, dim]`` + ``W_tail[V, d_emb]``).

    Hoists all weight casts (and Wave 3 B-4 HadaSmooth rotation on ``head_shortlist``)
    BEFORE ``jax.lax.scan`` and checkpoints each sequence chunk so full ``[B, T, V]``
    logits never materialize.
    """
    if h_emb.ndim == 3 and targets.ndim == 2:
        B, T, D_emb = h_emb.shape
        x = h_emb
        q = q_emb
        n_h = normed_h
        t = targets
    else:
        D_emb = h_emb.shape[-1]
        x = h_emb.reshape(1, -1, D_emb)
        q = q_emb.reshape(1, -1, q_emb.shape[-1]) if q_emb is not None else None
        n_h = normed_h.reshape(1, -1, normed_h.shape[-1])
        t = targets.reshape(1, -1)
        B, T, _ = x.shape

    if B == 0 or T == 0:
        return jnp.zeros((), dtype=jnp.float32)

    vocab_size = int(tok_emb_weight.shape[0])
    dim = int(n_h.shape[-1])
    k_short = int(head_shortlist_weight.shape[0])
    z_w = float(z_loss_weight)
    mm_dtype = compute_dtype
    use_quad = (q is not None) and (quad_c_det is not None)

    if use_quad:
        assert q is not None and quad_c_det is not None
        w_h2_eff = _quad_rbf_w_h2(tok_emb_weight, jnp.float32) if w_h2 is None else w_h2
        c_det = jnp.clip(quad_c_det.astype(jnp.float32), 0.0, 1.0)
        w_proj_mm = jnp.concatenate(
            [tok_emb_weight.astype(mm_dtype), w_h2_eff.astype(mm_dtype)], axis=-1
        )
        q_scaled_mm = (q.astype(jnp.float32) * c_det).astype(mm_dtype)
        x_proj_mm = jnp.concatenate([x.astype(mm_dtype), q_scaled_mm], axis=-1)
    else:
        w_proj_mm = tok_emb_weight.astype(mm_dtype)
        x_proj_mm = x.astype(mm_dtype)

    if use_hadasmooth and (not hadasmooth_folded):
        h_blk = build_block_hadamard_matrix(dim)
        w_short_mm = _hadasmooth_weight(head_shortlist_weight, h_blk, mm_dtype)
    else:
        w_short_mm = head_shortlist_weight.astype(mm_dtype)
    b_f32 = vocab_bias.astype(jnp.float32) if vocab_bias is not None else None
    n_mm = n_h.astype(mm_dtype)

    t_c_eff = _resolve_t_chunk(
        T,
        B,
        chunk_size,
        t_chunk,
        n_exits=1,
        vocab_size=vocab_size,
        batch_local=batch_local,
        ce_backend="concat_k",
        use_vblock=False,
    )
    n_chunks = (T + t_c_eff - 1) // t_c_eff
    t_padded = n_chunks * t_c_eff
    if t_padded > T:
        pad_t = t_padded - T
        x_proj_mm = jnp.pad(x_proj_mm, ((0, 0), (0, pad_t), (0, 0)))
        n_mm = jnp.pad(n_mm, ((0, 0), (0, pad_t), (0, 0)))
        t = jnp.pad(t, ((0, 0), (0, pad_t)), constant_values=ignore_index)

    D_proj = int(x_proj_mm.shape[-1])
    x_chunks = jnp.swapaxes(x_proj_mm.reshape(B, n_chunks, t_c_eff, D_proj), 0, 1)
    n_chunks_arr = jnp.swapaxes(n_mm.reshape(B, n_chunks, t_c_eff, dim), 0, 1)
    t_chunks = jnp.swapaxes(t.reshape(B, n_chunks, t_c_eff), 0, 1)

    @jax.checkpoint
    def _chunk_fn(x_c, n_c, t_c):
        logits = jnp.einsum(
            "btd,vd->btv", x_c, w_proj_mm, preferred_element_type=jnp.float32
        )
        if b_f32 is not None:
            logits = logits + b_f32
        short_c = jnp.einsum(
            "btd,kd->btk", n_c, w_short_mm, preferred_element_type=jnp.float32
        )
        logits = logits.at[..., :k_short].add(short_c)
        lse = jax.scipy.special.logsumexp(logits, axis=-1)
        valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < vocab_size)
        safe_t = jnp.where(valid, t_c, 0)
        tl = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
        mask = valid.astype(jnp.float32)
        ce = (lse - tl) * mask
        if z_w != 0.0:
            ce = ce + jnp.float32(z_w) * (lse**2) * mask
        return jnp.sum(ce, axis=1)

    def _body(carry, inputs):
        return carry + _chunk_fn(*inputs), None

    total_per_b, _ = jax.lax.scan(
        _body,
        jnp.zeros_like(t[:, 0], dtype=jnp.float32),
        (x_chunks, n_chunks_arr, t_chunks),
    )
    valid_count = jnp.sum(
        ((t != ignore_index) & (t >= 0) & (t < vocab_size)).astype(jnp.float32)
    )
    return jnp.sum(total_per_b) / jnp.maximum(valid_count, jnp.float32(1.0))


# ---------------------------------------------------------------------------
# Multi-exit supervision loss (full | stochastic | final_only)
# ---------------------------------------------------------------------------


def stochastic_aux_exit(
    global_micro: int,
    num_loops: int,
    r_min_sup: int = 0,
) -> int:
    """Deterministic 1/4-cadence auxiliary exit selector matching ``train.py:2119-2123``.

    Returns an intermediate exit index in ``[r_min_sup, num_loops - 2]`` on every
    4th microbatch (``global_micro % 4 == 0``), cycling deterministically across
    eligible intermediate exits, or ``-1`` (final-only) on the other 3/4 microbatches.
    """
    r_min = max(0, int(r_min_sup))
    n_aux_choices = int(num_loops) - 1 - r_min
    if n_aux_choices > 0 and (int(global_micro) % 4 == 0):
        return r_min + ((int(global_micro) // 4) % n_aux_choices)
    return -1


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
    *,
    remat_policy: Optional[str] = None,
    remat_trigger_r: int = 4,
    remat_from_loop: int = 3,
    aux_exit: Optional[Any] = None,
    t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    splash_pad_head_dim: bool = True,
    pallas_interpret: bool = False,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    batch_local: Optional[int] = None,
    ce_v_block_size: Optional[int] = None,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
    kd_topk_idx: Optional[jax.Array] = None,
    kd_topk_logits: Optional[jax.Array] = None,
    kd_kl_mask: Optional[jax.Array] = None,
    kd_teacher_logZ: Optional[jax.Array] = None,
    kd_temperature: float = 1.0,
    kd_alpha: float = 0.7,
    kd_tail_bucket: bool = True,
    kd_kl_mode: str = "forward",
    kd_skew_alpha: float = 0.5,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Run ``forward_exits`` and compute weighted CE (or KD) + optional v5 dispersion & LoopMTP losses.

    ``aux["final_loss"]`` is always the pure final-exit CE loss (matching PyTorch
    ``ModelOutput.final_loss`` so validation perplexity is never perturbed by
    negative dispersion loss or LoopMTP aux loss). When ``engram_ema_zero_mean=True``
    and ``training=True``, ``aux["ema_updates"]`` carries the updated FP32 EMA buffers.
    """
    cs = cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
    z_w = float(cfg.z_loss_weight)
    disp_w = float(getattr(cfg, "dispersion_loss_weight", 0.0) or 0.0)
    mtp_w = float(getattr(cfg, "loop_mtp_weight", 0.0) or 0.0)
    vocab_bias = params.get("vocab_bias")
    tok_emb_weight = params["tok_emb.weight"]
    use_kd = (kd_topk_idx is not None) and (kd_topk_logits is not None)
    use_tiered = (
        bool(getattr(cfg, "use_tiered_quad_head", False))
        and ("head_shortlist.weight" in params)
    )
    if use_kd and use_tiered:
        raise NotImplementedError(
            "TieredQuadHead (head_shortlist) is not yet supported by chunked_quad_rbf_topk_kd_jax; "
            "refusing to silently drop the head_shortlist residual."
        )
    use_hadasmooth = bool(getattr(cfg, "use_hadasmooth", False))
    eff_hadasmooth_folded = bool(hadasmooth_folded) or bool(
        getattr(params, "_hadasmooth_folded", False)
    )

    # Hoist _quad_rbf_w_h2 ONCE across all exits (and across lax.cond branches).
    use_quad_cfg = bool(getattr(cfg, "use_quad_rbf_head", False)) and "emb_proj_quad.weight" in params
    quad_w_h2 = _quad_rbf_w_h2(tok_emb_weight, jnp.float32) if use_quad_cfg else None

    def _add_v5_aux_losses(
        total_loss: jax.Array, aux: dict[str, Any], exits: dict[str, Any]
    ) -> tuple[jax.Array, dict[str, Any]]:
        if cfg.is_looped and disp_w > 0.0 and exits.get("final_normed_hidden") is not None:
            d_loss = compute_dispersion_loss_jax(exits["final_normed_hidden"], targets)
            total_loss = total_loss + jnp.float32(disp_w) * d_loss
            aux["dispersion_loss"] = d_loss
        if mtp_w > 0.0 and exits.get("loop_mtp_preds") is not None:
            m_loss = compute_loop_mtp_loss_jax(
                exits["loop_mtp_preds"],
                tok_emb_weight,
                targets,
                eot_mask=exits.get("eot_mask"),
            )
            total_loss = total_loss + jnp.float32(mtp_w) * m_loss
            aux["loop_mtp_loss"] = m_loss
        if exits.get("ema_updates") is not None:
            aux["ema_updates"] = exits["ema_updates"]
        return total_loss, aux

    def _loss_from_exits(exits: dict[str, Any]) -> tuple[jax.Array, dict[str, jax.Array]]:
        exit_h_embs = exits["exit_h_embs"]
        exit_q_embs = exits.get("exit_q_embs")
        exit_normed_hiddens = exits.get("exit_normed_hiddens")
        exit_weights = exits["exit_weights"]

        use_quad = (
            bool(getattr(cfg, "use_quad_rbf_head", False))
            and exit_q_embs is not None
            and any(q is not None for q in exit_q_embs)
        )
        w_h2_use = quad_w_h2 if use_quad else None
        if use_quad and w_h2_use is None:
            w_h2_use = _quad_rbf_w_h2(tok_emb_weight, jnp.float32)

        kept_h: list[jax.Array] = []
        kept_q: list[jax.Array] = []
        kept_n: list[jax.Array] = []
        kept_weights: list[float] = []
        for i, h_emb in enumerate(exit_h_embs):
            w_r = float(exit_weights[i])
            if w_r <= 0.0:
                continue
            kept_h.append(h_emb)
            kept_weights.append(w_r)
            if use_quad:
                q_emb = exit_q_embs[i]
                if q_emb is None:
                    raise ValueError("Quad-RBF head enabled but an exit has no q_emb")
                kept_q.append(q_emb)
            if use_tiered:
                if exit_normed_hiddens is None or exit_normed_hiddens[i] is None:
                    raise ValueError("TieredQuadHead enabled but an exit has no normed_h")
                kept_n.append(exit_normed_hiddens[i])

        if use_kd:
            losses = []
            kl_losses = []
            ce_losses = []
            for i, h_emb in enumerate(kept_h):
                tot_i, kl_i, ce_i = chunked_quad_rbf_topk_kd_jax(
                    h_emb,
                    tok_emb_weight,
                    kd_topk_idx,
                    kd_topk_logits,
                    targets=targets,
                    q_emb=kept_q[i] if use_quad else None,
                    quad_c_det=params["quad_c_det"] if use_quad else None,
                    vocab_bias=vocab_bias,
                    kl_mask=kd_kl_mask,
                    teacher_logZ=kd_teacher_logZ,
                    temperature=kd_temperature,
                    alpha=kd_alpha,
                    tail_bucket=kd_tail_bucket,
                    kl_mode=kd_kl_mode,
                    skew_alpha=kd_skew_alpha,
                    chunk_size=cs,
                    t_chunk=t_chunk,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    batch_local=batch_local,
                )
                losses.append(tot_i)
                kl_losses.append(kl_i)
                ce_losses.append(ce_i)
            exit_losses = jnp.stack(losses)
            weights = jnp.array(kept_weights, dtype=jnp.float32)
            total_loss = jnp.sum(weights * exit_losses)
            return _add_v5_aux_losses(
                total_loss,
                {
                    "final_loss": exit_losses[-1],
                    "exit_losses": exit_losses,
                    "kl_loss": kl_losses[-1],
                    "ce_loss": ce_losses[-1],
                },
                exits,
            )

        if use_tiered:
            losses = [
                chunked_tiered_quad_cross_entropy_jax(
                    kept_n[i],
                    kept_h[i],
                    kept_q[i] if use_quad else None,
                    tok_emb_weight,
                    params["head_shortlist.weight"],
                    targets,
                    quad_c_det=params["quad_c_det"] if use_quad else None,
                    vocab_bias=vocab_bias,
                    chunk_size=cs,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    t_chunk=t_chunk,
                    use_hadasmooth=use_hadasmooth,
                    hadasmooth_folded=eff_hadasmooth_folded,
                    batch_local=batch_local,
                )
                for i in range(len(kept_h))
            ]
            exit_losses = jnp.stack(losses)
            weights = jnp.array(kept_weights, dtype=jnp.float32)
            total_loss = jnp.sum(weights * exit_losses)
            return _add_v5_aux_losses(
                total_loss,
                {"final_loss": exit_losses[-1], "exit_losses": exit_losses},
                exits,
            )

        if len(kept_h) == 1:
            if use_quad:
                loss0 = chunked_quad_rbf_cross_entropy_jax(
                    kept_h[0],
                    kept_q[0],
                    tok_emb_weight,
                    params["quad_c_det"],
                    targets,
                    vocab_bias=vocab_bias,
                    chunk_size=cs,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    t_chunk=t_chunk,
                    ce_backend=ce_backend,
                    pallas_interpret=pallas_interpret,
                    v_block_size=ce_v_block_size,
                    batch_local=batch_local,
                )
            else:
                loss0 = chunked_linear_cross_entropy_jax(
                    kept_h[0],
                    tok_emb_weight,
                    targets,
                    vocab_bias=vocab_bias,
                    chunk_size=cs,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    t_chunk=t_chunk,
                    ce_backend=ce_backend,
                    v_block_size=ce_v_block_size,
                    batch_local=batch_local,
                )
            exit_losses = jnp.stack([loss0])
            weights = jnp.array(kept_weights, dtype=jnp.float32)
            return _add_v5_aux_losses(
                jnp.sum(weights * exit_losses),
                {"final_loss": loss0, "exit_losses": exit_losses},
                exits,
            )

        # Multi-exit stacked path: single scan streaming [W | w_h2] ONCE across all exits!
        if use_quad:
            exit_losses = stacked_quad_rbf_cross_entropy_jax(
                kept_h,
                kept_q,
                tok_emb_weight,
                params["quad_c_det"],
                targets,
                vocab_bias=vocab_bias,
                chunk_size=cs,
                ignore_index=-100,
                z_loss_weight=z_w,
                compute_dtype=compute_dtype,
                w_h2=w_h2_use,
                t_chunk=t_chunk,
                ce_backend=ce_backend,
                pallas_interpret=pallas_interpret,
                v_block_size=ce_v_block_size,
                batch_local=batch_local,
            )
        else:
            exit_losses = stacked_linear_cross_entropy_jax(
                kept_h,
                tok_emb_weight,
                targets,
                vocab_bias=vocab_bias,
                chunk_size=cs,
                ignore_index=-100,
                z_loss_weight=z_w,
                compute_dtype=compute_dtype,
                t_chunk=t_chunk,
                ce_backend=ce_backend,
                v_block_size=ce_v_block_size,
                batch_local=batch_local,
            )
        weights = jnp.array(kept_weights, dtype=jnp.float32)
        total_loss = jnp.sum(weights * exit_losses)
        return _add_v5_aux_losses(
            total_loss,
            {"final_loss": exit_losses[-1], "exit_losses": exit_losses},
            exits,
        )

    fwd_common = dict(
        engram_indices=engram_indices,
        engram_signs=engram_signs,
        engram_c0=engram_c0,
        rng_key=rng_key,
        training=training,
        num_loops=num_loops,
        compute_dtype=compute_dtype,
        remat_core=remat_core,
        remat_policy=remat_policy,
        remat_trigger_r=remat_trigger_r,
        remat_from_loop=remat_from_loop,
        use_splash_attn=use_splash_attn,
        splash_pad_head_dim=splash_pad_head_dim,
        attn_backend=attn_backend,
        attn_block_q=attn_block_q,
        attn_block_kv=attn_block_kv,
        sb_byte_ids=sb_byte_ids,
        sb_byte_mask=sb_byte_mask,
        hadasmooth_folded=eff_hadasmooth_folded,
        return_normed=(use_tiered or (cfg.is_looped and disp_w > 0.0)),
        return_loop_mtp=(cfg.is_looped and mtp_w > 0.0),
    )

    # Dynamic traced aux_exit under deep_supervision="stochastic":
    exits = forward_exits(
        params,
        cfg,
        input_ids,
        deep_supervision=deep_supervision,
        aux_exit=aux_exit,
        **fwd_common,
    )
    stoch_aux_active = exits.get("stoch_aux_active")
    if stoch_aux_active is not None:
        exit_h_embs = exits["exit_h_embs"]
        exit_q_embs = exits.get("exit_q_embs")
        exit_normed_hiddens = exits.get("exit_normed_hiddens")
        use_quad = (
            bool(getattr(cfg, "use_quad_rbf_head", False))
            and exit_q_embs is not None
            and any(q is not None for q in exit_q_embs)
        )
        w_h2_use = quad_w_h2 if use_quad else None
        if use_quad and w_h2_use is None:
            w_h2_use = _quad_rbf_w_h2(tok_emb_weight, jnp.float32)

        def _single_exit_loss(
            h_e: jax.Array, q_e: Optional[jax.Array], n_e: Optional[jax.Array]
        ) -> jax.Array:
            if use_kd:
                tot_i, _kl_i, _ce_i = chunked_quad_rbf_topk_kd_jax(
                    h_e,
                    tok_emb_weight,
                    kd_topk_idx,
                    kd_topk_logits,
                    targets=targets,
                    q_emb=q_e if use_quad else None,
                    quad_c_det=params["quad_c_det"] if use_quad else None,
                    vocab_bias=vocab_bias,
                    kl_mask=kd_kl_mask,
                    teacher_logZ=kd_teacher_logZ,
                    temperature=kd_temperature,
                    alpha=kd_alpha,
                    tail_bucket=kd_tail_bucket,
                    kl_mode=kd_kl_mode,
                    skew_alpha=kd_skew_alpha,
                    chunk_size=cs,
                    t_chunk=t_chunk,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    batch_local=batch_local,
                )
                return tot_i
            if use_tiered:
                assert n_e is not None
                return chunked_tiered_quad_cross_entropy_jax(
                    n_e,
                    h_e,
                    q_e if use_quad else None,
                    tok_emb_weight,
                    params["head_shortlist.weight"],
                    targets,
                    quad_c_det=params["quad_c_det"] if use_quad else None,
                    vocab_bias=vocab_bias,
                    chunk_size=cs,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    t_chunk=t_chunk,
                    use_hadasmooth=use_hadasmooth,
                    hadasmooth_folded=eff_hadasmooth_folded,
                    batch_local=batch_local,
                )
            if use_quad:
                assert q_e is not None
                return chunked_quad_rbf_cross_entropy_jax(
                    h_e,
                    q_e,
                    tok_emb_weight,
                    params["quad_c_det"],
                    targets,
                    vocab_bias=vocab_bias,
                    chunk_size=cs,
                    ignore_index=-100,
                    z_loss_weight=z_w,
                    compute_dtype=compute_dtype,
                    w_h2=w_h2_use,
                    t_chunk=t_chunk,
                    ce_backend=ce_backend,
                    pallas_interpret=pallas_interpret,
                    v_block_size=ce_v_block_size,
                    batch_local=batch_local,
                )
            return chunked_linear_cross_entropy_jax(
                h_e,
                tok_emb_weight,
                targets,
                vocab_bias=vocab_bias,
                chunk_size=cs,
                ignore_index=-100,
                z_loss_weight=z_w,
                compute_dtype=compute_dtype,
                t_chunk=t_chunk,
                ce_backend=ce_backend,
                v_block_size=ce_v_block_size,
                batch_local=batch_local,
            )

        final_loss = _single_exit_loss(
            exit_h_embs[1],
            exit_q_embs[1] if exit_q_embs is not None else None,
            exit_normed_hiddens[1] if exit_normed_hiddens is not None else None,
        )
        aux_loss = jax.lax.cond(
            stoch_aux_active,
            lambda _: _single_exit_loss(
                exit_h_embs[0],
                exit_q_embs[0] if exit_q_embs is not None else None,
                exit_normed_hiddens[0] if exit_normed_hiddens is not None else None,
            ),
            lambda _: jnp.zeros((), dtype=jnp.float32),
            operand=None,
        )
        total_loss = jnp.float32(0.3) * aux_loss + final_loss
        return _add_v5_aux_losses(
            total_loss,
            {
                "final_loss": final_loss,
                "exit_losses": jnp.stack([aux_loss, final_loss]),
            },
            exits,
        )

    return _loss_from_exits(exits)
