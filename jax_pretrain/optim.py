"""Pure JAX + Optax port of `optim.py` (MuonAdamW) and `train.py` LR schedules.

Part of the Stage 1 pretraining port to pure JAX + Optax on Kaggle TPU v5e-8
(see docs/JAX_TPU_PORT_HANDOFF.md). The PyTorch originals are NOT modified.

Interface contract
------------------
`params` is a flat `dict[str, jax.Array]` whose keys are the exact PyTorch
`named_parameters()` names (e.g. "tok_emb.weight", "core.0.attn.qkv_proj.weight",
"core.0.ffn.gate_up_proj.weight", "prelude_gate.gate_proj.weight",
"engram_table.table.weight", "engram_table.table_1gram.weight",
"step_cond.step_proj.weight", "core.0.attn.gate_proj.weight", "v_res_lambdas").

Structural difference vs PyTorch (P1-4, intentional — do not "fix"):
  PyTorch v4 FUSES the attention gate into the QKV GEMM: a single
  `*.attn.qkv_gate_proj.weight` (rows [q; k; v; gate], Muon) plus a separate
  `*.attn.attn_gate_bias` (n_heads,) parameter (AdamW no-decay). JAX keeps the
  UNFUSED layout: `*.attn.qkv_proj.weight` (Muon) + `*.attn.gate_proj.weight`
  (AdamW no-decay, matched by `.attn.gate_proj.` below) + `*.attn.gate_proj.bias`
  (AdamW no-decay, == PyTorch `attn_gate_bias`). Likewise PyTorch fuses
  `emb_proj_out` + `emb_proj_quad` into one `emb_proj_out_quad.weight` while
  JAX keeps both unfused. The param-group ROUTING is equivalent modulo this
  fusion (qkv rows -> Muon, gate rows/bias -> AdamW no-decay, emb_proj_* ->
  AdamW decay); `jax_pretrain/checkpoint.py` fuses/splits these keys on
  export/import so .pt round-trips stay strict=True. Legacy unfused PyTorch
  checkpoints are handled by `emb_proj_quad.` in `_is_embedding_or_non_muon_2d`
  (mirrored in optim.py as of P1-4).

Parity targets (formula-exact ports)
-------------------------------------
- `optim.py`: `zeropower_via_newtonschulz5`, `MuonAdamW.step` (momentum buffer,
  nesterov, decoupled weight decay, fused QKV / Gate+Up / PreludeGate slicing
  with Moonlight aspect scaling `0.2 * sqrt(max(rows, cols))` per logical slice),
  and `build_optimizer` parameter partitioning (`_is_embedding_or_non_muon_2d`,
  `_is_no_decay_embedding_or_bias`, `_is_no_decay_gate_or_cond`).
- `train.py`: `wsd_lr_multiplier`, `cosine_lr_multiplier`, `get_lr_multiplier`.
  Step indexing: train.py's 1-based loop step `s` uses multiplier index `s - 1`;
  Optax schedules receive `count = 0, 1, 2, ...`, so `count` IS the multiplier
  index (first optimizer step uses multiplier index 0, exactly like train.py).

Grad clipping: train.py applies `clip_grad_norm_` to the gradients BEFORE
`optimizer.step()` in two separate calls — one for backbone params and one for
`engram_table.*` params. Here `grad_clip_norm > 0` matches that exact dual
per-group clipping by default (`per_group_grad_clip=True`), or applies a single
global clip over the whole pytree when `per_group_grad_clip=False`. Use
`grad_clip_norm=0.0` to disable clipping.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import optax

from jax_pretrain.model import is_buffer_key

__all__ = [
    "zeropower_via_newtonschulz5",
    "zeropower_via_newtonschulz5_batched",
    "muon_ns5_shape_buckets",
    "partition_param_labels",
    "wsd_lr_multiplier",
    "cosine_lr_multiplier",
    "get_lr_multiplier",
    "make_lr_schedule",
    "get_decay_start_step",
    "build_optimizer",
]


# ---------------------------------------------------------------------------
# Newton-Schulz 5 orthogonalization (exact port of optim.py)
# ---------------------------------------------------------------------------


def _default_work_dtype() -> Any:
    """Auto NS5 work dtype: fp32 on CPU (parity with PyTorch CPU), bf16 on TPU/GPU."""
    return jnp.float32 if jax.default_backend() == "cpu" else jnp.bfloat16


def zeropower_via_newtonschulz5(
    G: jax.Array,
    steps: int = 5,
    work_dtype: Optional[Any] = None,
) -> jax.Array:
    """Orthogonalize a 2D matrix via 5-step quintic Newton-Schulz iteration.

    Exact port of `optim.py::zeropower_via_newtonschulz5` with coefficients
    a=3.4445, b=-4.7750, c=2.0315. `work_dtype=None` means auto: `jnp.float32`
    when the default backend is CPU (so CPU parity tests match PyTorch's FP32
    CPU path tightly) and `jnp.bfloat16` on TPU/GPU (matching PyTorch's BF16
    CUDA path and keeping TPU runs fast).
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects 2D array, got {G.ndim}D")
    if work_dtype is None:
        work_dtype = _default_work_dtype()
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.astype(work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # Compute Frobenius norm in fp32 so clamp(min=1e-7) is never rounded to 0 in bf16.
    norm = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32)), 1e-7).astype(work_dtype)
    X = X / norm

    def _ns_step(X: jax.Array, _: None) -> tuple[jax.Array, None]:
        A = X @ X.T
        B = b * A + c * (A @ A)
        return a * X + B @ X, None

    # lax.scan (not a Python unroll) keeps the HLO graph bounded: one loop body
    # instead of `steps` static copies per Muon matrix. Same op order per
    # iteration; bitwise-identical to the unrolled loop on the real Muon matrix
    # shapes under jit (small odd shapes may differ by a few ulps because XLA
    # compiles while-bodies with different dot fusion than straight-line code).
    X, _ = jax.lax.scan(_ns_step, X, None, length=int(steps))
    if transposed:
        X = X.T
    return X.astype(G.dtype)


def zeropower_via_newtonschulz5_batched(
    G_batch: jax.Array,
    steps: int = 5,
    work_dtype: Optional[Any] = None,
) -> jax.Array:
    """Batched 5-step quintic Newton-Schulz via ``jax.vmap`` over axis 0.

    Expects ``G_batch`` of shape ``(N, rows, cols)`` and emits ONE batched XLA
    ``lax.scan`` for the whole bucket instead of ``N`` separate sequential scans.
    """
    if G_batch.ndim != 3:
        raise ValueError(
            f"zeropower_via_newtonschulz5_batched expects 3D array (N, R, C), got {G_batch.ndim}D"
        )
    return jax.vmap(
        lambda m: zeropower_via_newtonschulz5(m, steps=steps, work_dtype=work_dtype)
    )(G_batch)


def muon_ns5_shape_buckets(
    params: dict[str, jax.Array],
    splits: dict[str, tuple[int, tuple[int, ...]]],
    member_names: tuple[str, ...],
) -> dict[tuple[int, int, Any], int]:
    """Return canonical ``(short, long, dtype) -> matrix_count`` buckets for Muon NS5.

    Tall matrices ``(r > c)`` are canonically transposed to ``(c, r)`` (matching
    ``zeropower_via_newtonschulz5``'s internal transpose), collapsing standard
    looped transformers (e.g. ``looped_engram_50m_v4`` / ``100m_v4``) from 70-84
    separate scans into exactly 3 ``jax.vmap`` shape buckets.
    """
    counts: dict[tuple[int, int, Any], int] = {}
    for k in member_names:
        p = params[k]
        spec = splits.get(k)
        if spec is None:
            r, c = int(p.shape[0]), int(p.shape[1])
            key = (min(r, c), max(r, c), p.dtype)
            counts[key] = counts.get(key, 0) + 1
        else:
            axis, sizes = spec
            for s in sizes:
                r = int(s) if axis == 0 else int(p.shape[0])
                c = int(s) if axis == 1 else int(p.shape[1])
                key = (min(r, c), max(r, c), p.dtype)
                counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Parameter-name predicates (exact ports of optim.py)
# ---------------------------------------------------------------------------


def _strip_orig_mod(name: str) -> str:
    while True:
        if name.startswith("_orig_mod."):
            name = name[len("_orig_mod.") :]
        elif name.startswith("module."):
            name = name[len("module.") :]
        else:
            return name


def _is_embedding_or_non_muon_2d(name: str) -> bool:
    name = _strip_orig_mod(name)
    return (
        name.startswith("engram_")
        or name.startswith("tok_emb.")
        or name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("emb_proj_out_quad.")
        or name.startswith("emb_proj_quad.")
        or name.startswith("loop_step_emb.")
        or name.startswith("step_cond.")
        or name.startswith("spelling_bee_")
        or name.startswith("loop_mtp_proj.")
        or name.startswith("head_shortlist.")
        or ".attn.gate_proj." in name
        or name.startswith("attn.gate_proj.")
        or name.endswith(".attn.gate_proj")
        or ".attn_gate_proj." in name
        or name.startswith("attn_gate_proj.")
        or name.endswith(".attn_gate_proj")
        or ".moa_router." in name
    )


def _is_no_decay_embedding_or_bias(name: str) -> bool:
    """Embedding tables, scalar head coefficients and output biases use weight_decay=0.0 (B3).

    2D projection matrices (emb_proj_in, emb_proj_out, emb_proj_quad) are NOT
    matched here: they are full-rank linear layers and must receive proper weight
    decay. Matches the PyTorch optim.py v5 grouping exactly.
    """
    name = _strip_orig_mod(name)
    return (
        name.startswith("tok_emb.")
        or name.startswith("spelling_bee_")
        or name.startswith("loop_mtp_proj.")
        or name.startswith("head_shortlist.")
        or "quad_c_det" in name
        or "vocab_bias" in name
        or "lm_head_bias" in name
    )


def _is_legacy_emb_proj_no_decay(name: str) -> bool:
    """Old (buggy) grouping: 2D emb_proj_* matrices were in the wd=0 group.

    Kept for parity with the PyTorch optim.py legacy resume path.
    """
    name = _strip_orig_mod(name)
    return (
        name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("emb_proj_out_quad.")
        or name.startswith("emb_proj_quad.")
    )


def _is_no_decay_gate_or_cond(name: str) -> bool:
    """Zero-init step/FiLM/conformal projections and attention/DeltaLoop/v5 gates use AdamW with wd=0.0."""
    name = _strip_orig_mod(name)
    return (
        name.startswith("step_cond.")
        or ".attn.gate_proj." in name
        or name.startswith("attn.gate_proj.")
        or name.endswith(".attn.gate_proj")
        or ".attn_gate_proj." in name
        or name.startswith("attn_gate_proj.")
        or name.endswith(".attn_gate_proj")
        or ".delta_gate_" in name
        or ".delta_erasure_logit" in name
        or ".delta_loop_scale" in name
        or ".x0r_beta" in name
        or ".da_bias" in name
        or ".sink_logit" in name
        or ".ssmax_s" in name
        or ".moa_router." in name
    )


def _is_no_decay(name: str, ndim: int) -> bool:
    """The shared no-decay condition from `optim.py::build_optimizer`."""
    name = _strip_orig_mod(name)
    return (
        ndim < 2
        or name.endswith(".bias")
        or "norm" in name
        or "scales" in name
        or "v_res_lambdas" in name
        or _is_no_decay_embedding_or_bias(name)
        or _is_no_decay_gate_or_cond(name)
    )


# ---------------------------------------------------------------------------
# Parameter partitioning (exact port of optim.py::build_optimizer)
# ---------------------------------------------------------------------------


def partition_param_labels(
    params: dict[str, jax.Array],
    cfg: Any,
    optimizer_name: str = "muon",
) -> dict[str, str]:
    """Map every parameter name to its optimizer group label.

    Matches `optim.py::build_optimizer` group membership IDENTICALLY (including
    v5 `engram_split_uni_optim`, routing `engram_table.engram_uni.weight` into
    1x LR + weight decay instead of sparse `engram_tables`, and routing non-trainable
    EMA buffers to `frozen_buffers`).
    """
    opt_name = str(optimizer_name).lower()
    if opt_name not in ("adamw", "muon"):
        raise ValueError(f"Unknown optimizer {optimizer_name!r}. Expected 'adamw' or 'muon'.")
    split_engram_uni = bool(getattr(cfg, "engram_split_uni_optim", False))
    labels: dict[str, str] = {}
    for name, p in params.items():
        n = _strip_orig_mod(name)
        ndim = int(p.ndim)
        if is_buffer_key(n):
            labels[name] = "frozen_buffers"
        elif n.startswith("engram_table."):
            if split_engram_uni and n == "engram_table.engram_uni.weight":
                labels[name] = "adamw_decay" if opt_name == "muon" else "backbone_decay"
            else:
                labels[name] = "engram_tables"
        elif _is_no_decay(n, ndim):
            labels[name] = "adamw_no_decay" if opt_name == "muon" else "backbone_no_decay"
        elif opt_name == "muon" and ndim == 2 and not _is_embedding_or_non_muon_2d(n):
            labels[name] = "muon_2d"
        else:
            labels[name] = "adamw_decay" if opt_name == "muon" else "backbone_decay"
    return labels


def _fused_projection_splits(
    params: dict[str, jax.Array],
    labels: dict[str, str],
    cfg: Any,
) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Fused-projection split specs for Muon members: name -> (axis, sizes).

    Replicates `optim.py::build_optimizer`'s module-attribute-based detection
    using exact parameter names + cfg (flat-dict interface):
      - "*.attn.qkv_proj.weight"      -> axis 0, (q_dim, kv_dim, kv_dim)
      - "*.ffn.gate_up_proj.weight"   -> axis 0, (d_ff, d_ff)
      - "*prelude_gate.gate_proj.weight" with shape[1] == 2*dim -> axis 1, (dim, dim)

    Like the PyTorch reference, a spec whose sizes do not sum to the parameter's
    shape along the split axis is dropped (PyTorch warns and orthogonalizes the
    full matrix instead).
    """
    head_dim = int(cfg.dim) // int(cfg.n_heads)
    q_dim = int(cfg.n_heads) * head_dim
    kv_dim = int(cfg.n_kv_heads) * head_dim
    d_ff = int(cfg.d_ff)
    dim = int(cfg.dim)
    splits: dict[str, tuple[int, tuple[int, ...]]] = {}
    for name, p in params.items():
        if labels.get(name) != "muon_2d":
            continue
        n = _strip_orig_mod(name)
        shape = tuple(int(s) for s in p.shape)
        if len(shape) != 2:
            continue
        if n.endswith(".attn.qkv_proj.weight"):
            axis, sizes = 0, (q_dim, kv_dim, kv_dim)
        elif n.endswith(".ffn.gate_up_proj.weight"):
            axis, sizes = 0, (d_ff, d_ff)
        elif n.endswith("prelude_gate.gate_proj.weight") and shape[1] == 2 * dim:
            axis, sizes = 1, (dim, dim)
        else:
            continue
        if sum(sizes) == shape[axis]:
            splits[name] = (axis, sizes)
        else:
            warnings.warn(
                f"Muon fused split {sizes} (axis={axis}) sums to {sum(sizes)} "
                f"!= {shape[axis]} for {name}; orthogonalizing full matrix without slicing.",
                RuntimeWarning,
                stacklevel=2,
            )
    return splits


# ---------------------------------------------------------------------------
# LR schedules (exact ports of train.py + JAX-traceable Optax schedule)
# ---------------------------------------------------------------------------


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    decay_shape: str = "linear",
) -> float:
    """Warmup-Stable-Decay (WSD) LR schedule multiplier in [min_lr_ratio, 1.0].

    Verbatim port of `train.py::wsd_lr_multiplier` (Python float version).
    """
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start or decay_steps <= 0:
        return 1.0
    if decay_steps == 1:
        progress = 1.0
    else:
        progress = min(1.0, float(step - decay_start) / float(decay_steps - 1))
    if decay_shape == "linear":
        factor = 1.0 - progress
    elif decay_shape == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown wsd decay_shape {decay_shape!r}. Expected 'linear' or 'cosine'.")
    return min_lr_ratio + (1.0 - min_lr_ratio) * factor


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    """Linear warmup + cosine decay LR multiplier in [min_lr_ratio, 1.0].

    Verbatim port of `train.py::cosine_lr_multiplier` (Python float version).
    """
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_len = total_steps - warmup_steps
    if decay_len <= 1:
        progress = 1.0
    else:
        progress = min(1.0, float(step - warmup_steps) / float(decay_len - 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def get_lr_multiplier(
    schedule: str,
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    wsd_decay_shape: str = "linear",
) -> float:
    """Verbatim port of `train.py::get_lr_multiplier` (Python float version)."""
    if schedule == "cosine":
        return cosine_lr_multiplier(step, total_steps, warmup_steps, min_lr_ratio)
    if schedule == "wsd":
        return wsd_lr_multiplier(
            step, total_steps, warmup_steps, decay_steps, min_lr_ratio, decay_shape=wsd_decay_shape
        )
    raise ValueError(f"Unknown lr_schedule {schedule!r}. Expected 'wsd' or 'cosine'.")


def get_decay_start_step(total_steps: int, warmup_steps: int, decay_steps: int) -> int:
    """Return train.py's WSD `decay_start` = max(warmup_steps, total_steps - decay_steps).

    This is the first 0-based LR-multiplier index that enters the decay branch of
    `wsd_lr_multiplier`. train.py (1-based loop step `s`, multiplier index `s - 1`)
    saves `ckpt_stable_end.pt` right after `optimizer.step()` when
    `s == decay_start` — i.e. at the last fully-stable step, before decay affects
    the LR. `train_tpu.py` should save its stable-end checkpoint with the same
    convention.
    """
    return max(int(warmup_steps), int(total_steps) - int(decay_steps))


def make_lr_schedule(
    schedule: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    wsd_decay_shape: str = "linear",
) -> Callable[[Any], jax.Array]:
    """JAX-traceable Optax LR-multiplier schedule matching train.py EXACTLY.

    Returns `multiplier(count)` where `count` is the Optax update count
    (0 on the first optimizer step — identical to train.py's multiplier index
    `step - 1` for 1-based loop step `step`). The result is a float32 scalar
    array in [min_lr_ratio, 1.0]; pass it as `lr_schedule_fn` to
    `build_optimizer` to scale ALL group LRs uniformly by `mult(count)`.

    Computed in float32 (TPU-friendly); matches the Python float64 reference to
    within float32 rounding (~1e-7 relative).
    """
    schedule = str(schedule).lower()
    if schedule not in ("wsd", "cosine"):
        raise ValueError(f"Unknown lr_schedule {schedule!r}. Expected 'wsd' or 'cosine'.")
    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    decay_steps = int(decay_steps)
    min_lr_ratio = float(min_lr_ratio)
    if schedule == "wsd" and wsd_decay_shape not in ("linear", "cosine"):
        raise ValueError(
            f"Unknown wsd decay_shape {wsd_decay_shape!r}. Expected 'linear' or 'cosine'."
        )
    decay_start = max(warmup_steps, total_steps - decay_steps)

    def multiplier(count: Any) -> jax.Array:
        step = jnp.asarray(count, dtype=jnp.float32)
        one = jnp.float32(1.0)
        if total_steps <= 1:
            return one
        # Warmup phase (checked first, exactly like train.py).
        if warmup_steps > 0:
            warm_mult = (step + one) / jnp.float32(warmup_steps)
            in_warmup = step < jnp.float32(warmup_steps)
        else:
            warm_mult = one
            in_warmup = jnp.bool_(False)
        # Post-warmup phase.
        if schedule == "cosine":
            decay_len = total_steps - warmup_steps
            if decay_len <= 1:
                progress = one
            else:
                progress = jnp.minimum(
                    one, (step - jnp.float32(warmup_steps)) / jnp.float32(decay_len - 1)
                )
            cos_factor = jnp.float32(0.5) * (one + jnp.cos(jnp.pi * progress))
            rest = jnp.float32(min_lr_ratio) + jnp.float32(1.0 - min_lr_ratio) * cos_factor
        else:  # "wsd"
            if decay_steps <= 0:
                rest = one
            else:
                if decay_steps == 1:
                    progress = one
                else:
                    progress = jnp.minimum(
                        one, (step - jnp.float32(decay_start)) / jnp.float32(decay_steps - 1)
                    )
                if wsd_decay_shape == "linear":
                    factor = one - progress
                else:
                    factor = jnp.float32(0.5) * (one + jnp.cos(jnp.pi * progress))
                decayed = jnp.float32(min_lr_ratio) + jnp.float32(1.0 - min_lr_ratio) * factor
                rest = jnp.where(step < jnp.float32(decay_start), one, decayed)
        return jnp.where(in_warmup, warm_mult, rest)

    return multiplier


# ---------------------------------------------------------------------------
# Muon (Newton-Schulz orthogonalized momentum) Optax transform
# ---------------------------------------------------------------------------


class _MuonState(NamedTuple):
    count: jax.Array
    momentum_buffer: dict[str, jax.Array]


def _make_muon_transform(
    *,
    lr_schedule: Any,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    work_dtype: Any,
    weight_decay: float,
    splits: dict[str, tuple[int, tuple[int, ...]]],
    member_names: tuple[str, ...],
    batched_ns: bool = True,
) -> optax.GradientTransformation:
    """Muon update matching `optim.py::MuonAdamW.step` EXACTLY (per parameter):

        buf_new = momentum * buf + g
        u       = g + momentum * buf_new   (nesterov)  else  buf_new
        orth_scaled = concat_i[ NS5(u_slice_i) * 0.2 * sqrt(max(slice_rows, slice_cols)) ]
        update  = -lr_t * (weight_decay * param + orth_scaled)

    which is algebraically identical to PyTorch's
    `p * (1 - lr*wd)` followed by per-slice `p.add_(orth, alpha=-lr*scale)`.
    The momentum buffer and the nesterov update are computed on the FULL fused
    tensor and only then sliced, exactly like the PyTorch reference.

    When ``batched_ns=True`` (default), all 2D slices across ``member_names`` are
    grouped by canonical ``(min(r, c), max(r, c), dtype)`` shape (transposing tall
    slices before stacking and transposing back after) and orthogonalized with one
    ``jax.vmap`` NS5 scan per shape bucket (collapsing ``70 -> 3`` XLA scans on
    ``looped_engram_50m_v4``).
    """
    member_names = tuple(member_names)
    momentum = float(momentum)
    weight_decay = float(weight_decay)
    ns_steps = int(ns_steps)
    batched_ns = bool(batched_ns)

    def init_fn(params: dict[str, jax.Array]) -> _MuonState:
        return _MuonState(
            count=jnp.zeros([], jnp.int32),
            momentum_buffer={k: jnp.zeros_like(params[k]) for k in member_names},
        )

    def update_fn(
        updates: dict[str, jax.Array],
        state: _MuonState,
        params: Optional[dict[str, jax.Array]] = None,
    ) -> tuple[dict[str, jax.Array], _MuonState]:
        lr_t = lr_schedule(state.count) if callable(lr_schedule) else lr_schedule
        buf = {k: momentum * state.momentum_buffer[k] + updates[k] for k in member_names}
        if nesterov:
            u = {k: updates[k] + momentum * buf[k] for k in member_names}
        else:
            u = buf
        if params is None and weight_decay != 0.0:
            raise ValueError("Muon update requires `params` when weight_decay != 0.")
        new_updates: dict[str, jax.Array] = {}

        if not batched_ns:
            for k in member_names:
                uk = u[k]
                spec = splits.get(k)
                if spec is None:
                    orth = zeropower_via_newtonschulz5(uk, steps=ns_steps, work_dtype=work_dtype)
                    scale = 0.2 * math.sqrt(max(uk.shape))
                    orth_scaled = orth * scale
                else:
                    axis, sizes = spec
                    bounds = []
                    running = 0
                    for s in sizes[:-1]:
                        running += s
                        bounds.append(running)
                    pieces = jnp.split(uk, bounds, axis=axis)
                    scaled_pieces = []
                    for piece in pieces:
                        o = zeropower_via_newtonschulz5(piece, steps=ns_steps, work_dtype=work_dtype)
                        sc = 0.2 * math.sqrt(max(piece.shape))
                        scaled_pieces.append(o * sc)
                    orth_scaled = jnp.concatenate(scaled_pieces, axis=axis)
                wd_term = 0.0 if params is None else weight_decay * params[k]
                new_updates[k] = -lr_t * (wd_term + orth_scaled)
            return new_updates, _MuonState(count=state.count + 1, momentum_buffer=buf)

        # Group every logical 2D slice by canonical (short, long, dtype) bucket.
        # Each bucket executes a single batched jax.vmap(NS5) scan on TPU MXU.
        buckets: dict[tuple[int, int, Any], list[tuple[str, int, bool, jax.Array]]] = {}
        piece_counts: dict[str, int] = {}
        for k in member_names:
            uk = u[k]
            spec = splits.get(k)
            if spec is None:
                pieces = [uk]
            else:
                axis, sizes = spec
                bounds = []
                running = 0
                for s in sizes[:-1]:
                    running += s
                    bounds.append(running)
                pieces = list(jnp.split(uk, bounds, axis=axis))
            piece_counts[k] = len(pieces)
            for idx, piece in enumerate(pieces):
                r, c = int(piece.shape[0]), int(piece.shape[1])
                transposed = r > c
                canon = piece.T if transposed else piece  # (short, long) with short <= long
                bkey = (int(canon.shape[0]), int(canon.shape[1]), canon.dtype)
                buckets.setdefault(bkey, []).append((k, idx, transposed, canon))

        reconstructed: dict[str, list[Optional[jax.Array]]] = {
            k: [None] * piece_counts[k] for k in member_names
        }
        for bkey, items in buckets.items():
            _short, long_dim, _dtype = bkey
            scale = 0.2 * math.sqrt(long_dim)
            if len(items) == 1:
                k, idx, transposed, canon = items[0]
                orth = zeropower_via_newtonschulz5(canon, steps=ns_steps, work_dtype=work_dtype)
                scaled = (orth.T if transposed else orth) * scale
                reconstructed[k][idx] = scaled
            else:
                stacked = jnp.stack([it[3] for it in items], axis=0)
                orth_batch = zeropower_via_newtonschulz5_batched(
                    stacked, steps=ns_steps, work_dtype=work_dtype
                )
                scaled_batch = orth_batch * scale
                for i, (k, idx, transposed, _canon) in enumerate(items):
                    o = scaled_batch[i]
                    reconstructed[k][idx] = o.T if transposed else o

        for k in member_names:
            spec = splits.get(k)
            parts = reconstructed[k]
            if spec is None:
                orth_scaled = parts[0]
            else:
                axis, _sizes = spec
                orth_scaled = jnp.concatenate(parts, axis=axis)
            wd_term = 0.0 if params is None else weight_decay * params[k]
            new_updates[k] = -lr_t * (wd_term + orth_scaled)
        return new_updates, _MuonState(count=state.count + 1, momentum_buffer=buf)

    return optax.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Row-sparse Lazy Lion (BF16 single-momentum, zero-sync) Optax transform
# ---------------------------------------------------------------------------


class _LazyLionState(NamedTuple):
    count: jax.Array
    exp_avg: dict[str, jax.Array]  # BF16 momentum buffers


def _make_lazy_lion_transform(
    *,
    lr_schedule: Any,
    beta1: float,
    beta2: float,
    weight_decay: float,
    member_names: tuple[str, ...],
) -> optax.GradientTransformation:
    """Zero-sync BF16 Row-Sparse Lazy Lion for Engram tables (arXiv:2612.13575).

    Exact port of ``optim.py::row_sparse_lazy_lion_step_param``:

        active = (g != 0).any(dim=-1, keepdim=True)     # branchless row mask
        c_t    = m * beta1 + (1 - beta1) * g
        upd    = sign(c_t) (+ weight_decay * p when wd != 0)
        p_new  = where(active, p - lr * upd, p)
        m_new  = where(active, m * beta2 + (1 - beta2) * g, m)   # BF16 state

    Single BF16 momentum buffer (no `v`) -> -75% optimizer VRAM vs FP32 AdamW.
    """
    member_names = tuple(member_names)
    beta1 = float(beta1)
    beta2 = float(beta2)
    weight_decay = float(weight_decay)

    def init_fn(params: dict[str, jax.Array]) -> _LazyLionState:
        return _LazyLionState(
            count=jnp.zeros([], jnp.int32),
            exp_avg={k: jnp.zeros_like(params[k], dtype=jnp.bfloat16) for k in member_names},
        )

    def update_fn(
        updates: dict[str, jax.Array],
        state: _LazyLionState,
        params: Optional[dict[str, jax.Array]] = None,
    ) -> tuple[dict[str, jax.Array], _LazyLionState]:
        lr_t = lr_schedule(state.count) if callable(lr_schedule) else lr_schedule
        if params is None and weight_decay != 0.0:
            raise ValueError("Lazy Lion update requires `params` when weight_decay != 0.")
        new_updates: dict[str, jax.Array] = {}
        new_exp_avg: dict[str, jax.Array] = {}
        for k in member_names:
            g = updates[k].astype(jnp.float32)
            m = state.exp_avg[k].astype(jnp.float32)
            active = jnp.any(g != 0.0, axis=-1, keepdims=True)
            c_t = m * beta1 + (1.0 - beta1) * g
            upd = jnp.sign(c_t)
            if params is not None:
                p = params[k].astype(jnp.float32)
                if weight_decay != 0.0:
                    upd = upd + weight_decay * p
                p_new = jnp.where(active, p - lr_t * upd, p)
                delta = p_new - p
                out_dtype = params[k].dtype
            else:
                delta = jnp.where(active, -lr_t * upd, 0.0)
                out_dtype = updates[k].dtype
            m_new = jnp.where(active, m * beta2 + (1.0 - beta2) * g, m)
            # Optax applies updates as p + update; emit the delta.
            new_updates[k] = delta.astype(out_dtype)
            new_exp_avg[k] = m_new.astype(jnp.bfloat16)
        return new_updates, _LazyLionState(count=state.count + 1, exp_avg=new_exp_avg)

    return optax.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Grouped transform: dispatch a flat dict[str, Array] to per-group inner txs
# ---------------------------------------------------------------------------


class _GroupedState(NamedTuple):
    groups: dict[str, Any]


def _make_grouped_transform(
    group_members: dict[str, tuple[str, ...]],
    inner_txs: dict[str, optax.GradientTransformation],
) -> optax.GradientTransformation:
    """One GradientTransformation over a flat `dict[str, Array]` params pytree.

    Each parameter is routed to its group's inner transform with a clean subtree
    (plain dict of arrays — no optax MaskedNode placeholders), so the Muon
    transform can slice fused projections by exact parameter name. Every inner
    transform is called exactly once per update, so their internal step counts
    (Adam bias correction, LR schedules) stay synchronized with the global step.
    """
    labels_order = tuple(inner_txs.keys())

    def init_fn(params: dict[str, jax.Array]) -> _GroupedState:
        return _GroupedState(
            groups={
                label: inner_txs[label].init({k: params[k] for k in group_members[label]})
                for label in labels_order
            }
        )

    def update_fn(
        updates: dict[str, jax.Array],
        state: _GroupedState,
        params: Optional[dict[str, jax.Array]] = None,
        **extra_args: Any,
    ) -> tuple[dict[str, jax.Array], _GroupedState]:
        del extra_args  # not forwarded; inner transforms here take none
        new_updates: dict[str, jax.Array] = {}
        new_groups: dict[str, Any] = {}
        for label in labels_order:
            names = group_members[label]
            tx = inner_txs[label]
            sub_updates = {k: updates[k] for k in names}
            sub_params = None if params is None else {k: params[k] for k in names}
            sub_new, sub_state = tx.update(sub_updates, state.groups[label], sub_params)
            new_updates.update(sub_new)
            new_groups[label] = sub_state
        return new_updates, _GroupedState(groups=new_groups)

    return optax.GradientTransformation(init_fn, update_fn)


def _make_per_group_grad_clip(
    params: dict[str, jax.Array],
    max_norm: float,
    cfg: Any = None,
) -> optax.GradientTransformation:
    """Clip backbone and ``engram_table.*`` gradients in two separate global-norm clips.

    Matches PyTorch ``train.py`` (including v5 ``engram_split_uni_optim``, where
    ``engram_table.engram_uni.weight`` joins the backbone clip group; non-trainable
    buffers pass through untouched).
    """
    max_norm = float(max_norm)
    split_engram_uni = bool(getattr(cfg, "engram_split_uni_optim", False))
    backbone_names_list: list[str] = []
    engram_names_list: list[str] = []
    buffer_names_list: list[str] = []
    for k in params:
        n = _strip_orig_mod(k)
        if is_buffer_key(n):
            buffer_names_list.append(k)
        elif n.startswith("engram_table.") and not (
            split_engram_uni and n == "engram_table.engram_uni.weight"
        ):
            engram_names_list.append(k)
        else:
            backbone_names_list.append(k)
    clip_members: dict[str, tuple[str, ...]] = {}
    clip_txs: dict[str, optax.GradientTransformation] = {}
    if backbone_names_list:
        clip_members["backbone"] = tuple(backbone_names_list)
        clip_txs["backbone"] = optax.clip_by_global_norm(max_norm)
    if engram_names_list:
        clip_members["engram_tables"] = tuple(engram_names_list)
        clip_txs["engram_tables"] = optax.clip_by_global_norm(max_norm)
    if buffer_names_list:
        clip_members["frozen_buffers"] = tuple(buffer_names_list)
        clip_txs["frozen_buffers"] = optax.identity()
    if not clip_txs:
        return optax.identity()
    if len(clip_txs) == 1 and "frozen_buffers" not in clip_txs:
        return optax.clip_by_global_norm(max_norm)
    return _make_grouped_transform(clip_members, clip_txs)


# ---------------------------------------------------------------------------
# Optimizer construction (exact port of optim.py::build_optimizer)
# ---------------------------------------------------------------------------


def build_optimizer(
    cfg: Any,
    params: dict[str, jax.Array],
    optimizer_name: str = "muon",
    lr: float = 6e-4,
    muon_lr: float = 2e-3,
    weight_decay: float = 0.1,
    muon_weight_decay: float = 0.03,
    engram_lr_mult: float = 5.0,
    engram_weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    ns_steps: int = 5,
    ns_work_dtype: Optional[Any] = None,
    grad_clip_norm: float = 0.0,
    lr_schedule_fn: Optional[Callable[[Any], Any]] = None,
    per_group_grad_clip: bool = True,
    engram_lazy_lion: bool = False,
    engram_beta2: float = 0.99,
    batched_ns: bool = True,
) -> tuple[optax.GradientTransformation, dict[str, str]]:
    """Build the JAX/Optax equivalent of `optim.py::build_optimizer`.

    Returns `(tx, param_labels)` where `tx` is an Optax `GradientTransformation`
    over the flat `params` dict and `param_labels` maps every parameter name to
    its group ("engram_tables", "adamw_no_decay"/"backbone_no_decay",
    "muon_2d", "adamw_decay"/"backbone_decay").

    Group hyperparameters (identical to the PyTorch reference):
      - "engram_tables"   : AdamW, lr * engram_lr_mult, wd = engram_weight_decay
      - "adamw_no_decay"  : AdamW, lr, wd = 0.0            (muon mode)
      - "backbone_no_decay": AdamW, lr, wd = 0.0           (adamw mode)
      - "muon_2d"         : Muon, muon_lr, wd = muon_weight_decay, momentum =
                            muon_momentum, nesterov = muon_nesterov, ns_steps
      - "adamw_decay"     : AdamW, lr, wd = weight_decay   (muon mode)
      - "backbone_decay"  : AdamW, lr, wd = weight_decay   (adamw mode)
    All AdamW groups use betas / eps. `lr_schedule_fn` (e.g. from
    `make_lr_schedule`) scales ALL group LRs uniformly by `mult(count)`.
    When `grad_clip_norm > 0`, gradients are clipped BEFORE the optimizer step:
    with `per_group_grad_clip=True` (default), backbone params and
    `engram_table.*` params are clipped in two separate global-norm clips
    matching `train.py`; with `per_group_grad_clip=False`, a single global-norm
    clip is applied across all parameters. Use `grad_clip_norm=0.0` to disable.

    Note: `tx.update(grads, state, params)` must be called WITH `params`
    (required by decoupled weight decay, as in Optax generally).
    """
    opt_name = str(optimizer_name).lower()
    if opt_name not in ("adamw", "muon"):
        raise ValueError(f"Unknown optimizer {optimizer_name!r}. Expected 'adamw' or 'muon'.")
    labels = partition_param_labels(params, cfg, opt_name)
    if ns_work_dtype is None:
        ns_work_dtype = _default_work_dtype()
    b1, b2 = float(betas[0]), float(betas[1])
    lr = float(lr)
    muon_lr = float(muon_lr)

    def group_lr(base_lr: float) -> Any:
        """Constant base LR, or schedule count -> base_lr * mult(count)."""
        base_lr = float(base_lr)
        if lr_schedule_fn is None:
            return base_lr
        return lambda count: base_lr * lr_schedule_fn(count)

    def adamw_tx(base_lr: float, wd: float) -> optax.GradientTransformation:
        return optax.adamw(
            learning_rate=group_lr(base_lr),
            b1=b1,
            b2=b2,
            eps=float(eps),
            weight_decay=float(wd),
        )

    members: dict[str, list[str]] = {}
    for name, label in labels.items():
        members.setdefault(label, []).append(name)
    group_members = {label: tuple(names) for label, names in members.items()}

    inner_txs: dict[str, optax.GradientTransformation] = {}
    if "frozen_buffers" in group_members:
        inner_txs["frozen_buffers"] = optax.set_to_zero()
    if "engram_tables" in group_members:
        if engram_lazy_lion:
            # BF16 row-sparse Lazy Lion (arXiv:2612.13575): beta1 from the group,
            # beta2 from `engram_beta2` (default 0.99, matching PyTorch train.py
            # --engram-beta2; NOT the AdamW b2=0.95). P1-3 fix: previously this
            # silently used b2 (0.95), mismatching the PyTorch lazy_lion dispatch.
            inner_txs["engram_tables"] = _make_lazy_lion_transform(
                lr_schedule=group_lr(lr * float(engram_lr_mult)),
                beta1=b1,
                beta2=float(engram_beta2),
                weight_decay=float(engram_weight_decay),
                member_names=group_members["engram_tables"],
            )
        else:
            inner_txs["engram_tables"] = adamw_tx(lr * float(engram_lr_mult), engram_weight_decay)
    if opt_name == "muon":
        if "adamw_no_decay" in group_members:
            inner_txs["adamw_no_decay"] = adamw_tx(lr, 0.0)
        if "adamw_decay" in group_members:
            inner_txs["adamw_decay"] = adamw_tx(lr, weight_decay)
        if "muon_2d" in group_members:
            splits = _fused_projection_splits(params, labels, cfg)
            inner_txs["muon_2d"] = _make_muon_transform(
                lr_schedule=group_lr(muon_lr),
                momentum=muon_momentum,
                nesterov=bool(muon_nesterov),
                ns_steps=ns_steps,
                work_dtype=ns_work_dtype,
                weight_decay=muon_weight_decay,
                splits=splits,
                member_names=group_members["muon_2d"],
                batched_ns=bool(batched_ns),
            )
    else:
        if "backbone_no_decay" in group_members:
            inner_txs["backbone_no_decay"] = adamw_tx(lr, 0.0)
        if "backbone_decay" in group_members:
            inner_txs["backbone_decay"] = adamw_tx(lr, weight_decay)

    tx = _make_grouped_transform(group_members, inner_txs)
    if grad_clip_norm is not None and float(grad_clip_norm) > 0.0:
        if per_group_grad_clip:
            clip_tx = _make_per_group_grad_clip(params, float(grad_clip_norm), cfg=cfg)
        else:
            clip_tx = optax.clip_by_global_norm(float(grad_clip_norm))
        tx = optax.chain(clip_tx, tx)
    return tx, labels
