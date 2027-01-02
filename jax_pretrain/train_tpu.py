"""Stage 1 pretraining driver: pure JAX + Optax on Kaggle TPU v5e-8.

Implements the training loop for the pure-JAX port (see
``docs/JAX_TPU_PORT_HANDOFF.md``):

- modern ``jax.jit`` + ``NamedSharding`` data parallelism over a 1D ``("data",)``
  mesh (NO ``pmap``); works on 1 CPU, 8 simulated CPU devices, and 8 TPU v5e chips;
- optional ``--shard-engram`` FSDP-style row sharding of divisible Engram tables
  (``PartitionSpec("data", None)``) with matching optimizer-state leaves;
- gradient accumulation via ``jax.lax.scan`` over microbatches inside one XLA
  program (fresh dropout RNG split per microbatch), with a no-scan fast path for
  ``--grad-accum 1``;
- Optax MuonAdamW + WSD/cosine LR schedule with automatic pre-decay
  ``ckpt_stable_end.pt`` export (same convention as ``train.py``);
- periodic JIT-compiled validation, JSONL metrics + clean console lines
  (loss, lr, grad_norm, tok/s, step_ms, approximate MFU, live/peak HBM);
- Kaggle 9h session safety: ``--max-wall-mins`` cutoff, SIGINT/SIGTERM graceful
  handler, atomic resume checkpoints, ``--resume auto|path|url``, async upload to
  ``--backup-url``, and ``--keep-last`` disk rotation for the 20 GB limit.

``.pt`` exports match ``train.py``'s checkpoint payload so
``build_model(cfg).load_state_dict(ckpt["model_state_dict"], strict=True)``
works out-of-the-box for Stage 2 KD / Stage 3 SFT / Stage 4 DAPO-GRPO / evals.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gc
import json
import math
import os
import re
import shutil
import signal
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
import jax.numpy as jnp
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from config import (
    ModelConfig,
    get_preset_config,
    loop_curriculum_num_loops,
    resolve_loop_curriculum,
)
from jax_pretrain import checkpoint as ckpt
from jax_pretrain.data import (
    OfflineTopKKDShardStream,
    PrefetchingDataLoader,
    StreamingShardStream,
    SyntheticTokenStream,
)
from jax_pretrain.engram_cpu import (
    EngramCPUHasher,
    load_or_build_canon_table,
    load_or_build_spelling_bee_table,
)
from jax_pretrain.losses import (
    _cap_t_chunk_for_logit_budget,
    compute_multi_exit_loss,
    default_ce_t_chunk,
    stochastic_aux_exit,
)
from jax_pretrain.model import (
    center_output_embeddings,
    count_parameters,
    init_params,
    pallas_tpu_supported,
    project_quad_c_det,
    resolve_remat_policy,
)
from jax_pretrain.optim import (
    build_optimizer,
    get_decay_start_step,
    get_lr_multiplier,
    make_lr_schedule,
)

try:
    from safetensors import SafetensorError as _SafetensorError
except Exception:  # pragma: no cover - safetensors is optional
    class _SafetensorError(Exception):
        pass

_BATCH_FIELDS = (
    "input_ids",
    "target_ids",
    "engram_indices",
    "engram_signs",
    "engram_c0",
    "kd_topk_idx",
    "kd_topk_logits",
    "kd_kl_mask",
    "kd_teacher_logZ",
)


# ---------------------------------------------------------------------------
# --override-config parsing (commas inside brackets/quotes are respected)
# ---------------------------------------------------------------------------


def _split_top_level(spec: str) -> list[str]:
    parts: list[str] = []
    cur = ""
    depth = 0
    quote: Optional[str] = None
    for ch in spec:
        if quote is not None:
            cur += ch
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            cur += ch
        elif ch in "([{":
            depth += 1
            cur += ch
        elif ch in ")]}":
            depth -= 1
            cur += ch
        elif ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _parse_override_config(spec: str) -> dict[str, Any]:
    """Parse ``--override-config k=v,...`` into a dict of ModelConfig overrides."""
    out: dict[str, Any] = {}
    if not spec:
        return out
    for part in _split_top_level(spec):
        if "=" not in part:
            raise ValueError(f"Invalid --override-config entry {part!r}; expected key=value")
        key, raw = part.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in --override-config entry {part!r}")
        try:
            out[key] = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Cannot parse value for {key!r}: {raw!r} ({exc})") from exc
    return out


_TPU_UNSUPPORTED_V5_BOOL_FLAGS: tuple[str, ...] = (
    "use_eot_doc_mask",
)


def _validate_tpu_supported_config(cfg: ModelConfig) -> None:
    """Fail closed if ``cfg`` enables architecture flags not supported on JAX/TPU.

    ``jax_pretrain`` implements full v1/v2/v4/v5 parity (including
    ``looped_engram_50m_v5``, ``looped_engram_100m_v5``,
    ``looped_engram_50m_v5_iso576``, ``looped_engram_50m_v5_maxcap_49k``,
    ``looped_engram_50m_v5_maxcap_32k``, LC-MoA, UnitRMSNorm, Tiered Quad-RBF,
    Spelling Bee, OEC, HadaSmooth, LoopMTP, and Dispersion loss). Only flags
    that genuinely lack a JAX/TPU implementation (currently ``use_eot_doc_mask``
    FlexAttention block-diagonal document masking) remain fail-closed here.
    """
    unsupported: list[str] = []
    for flag in _TPU_UNSUPPORTED_V5_BOOL_FLAGS:
        if bool(getattr(cfg, flag, False)):
            unsupported.append(f"{flag}=True")

    if unsupported:
        variant = getattr(cfg, "variant", "<unknown>")
        raise ValueError(
            f"[train_tpu] Config variant {variant!r} enables features not yet "
            f"ported to jax_pretrain/TPU: {', '.join(unsupported)}."
        )


# ---------------------------------------------------------------------------
# Sharding layout (1D data mesh, modern NamedSharding, no pmap)
# ---------------------------------------------------------------------------


class _Sharding:
    """Mesh + NamedSharding layout for data-parallel training.

    - batch arrays ``(B, ...)`` use ``PartitionSpec("data")`` (axis 0 sharded,
      trailing axes replicated);
    - stacked microbatch arrays ``(G, B, ...)`` use ``PartitionSpec(None, "data")``;
    - params / optimizer state are replicated except optionally Engram table rows
      (``PartitionSpec("data", None)``) when ``--shard-engram`` is on, the table is
      2D, and ``shape[0] % n_dev == 0`` (e.g. ``table.weight`` with 6,250,272 rows is
      divisible by 8 while ``table_1gram.weight`` with vocab+1 rows usually is not and
      therefore stays replicated).
    """

    def __init__(self, params: dict[str, jax.Array], shard_engram: bool) -> None:
        self.devices = np.asarray(jax.devices())
        self.n_dev = int(len(self.devices))
        self.mesh = Mesh(self.devices, ("data",))
        self.replicated = NamedSharding(self.mesh, PartitionSpec())
        self.data = NamedSharding(self.mesh, PartitionSpec("data"))
        self.micro = NamedSharding(self.mesh, PartitionSpec(None, "data"))
        self.engram_rows = NamedSharding(self.mesh, PartitionSpec("data", None))

        self.params: dict[str, NamedSharding] = {}
        self.shardable_keys: set[str] = set()
        self.shardable_param_shapes: dict[str, tuple[int, ...]] = {}
        self.sharded_param_names: list[str] = []
        for name, p in params.items():
            if (
                shard_engram
                and self.n_dev > 1
                and name.startswith("engram_table.")
                and p.ndim == 2
                and int(p.shape[0]) % self.n_dev == 0
            ):
                self.params[name] = self.engram_rows
                self.shardable_keys.add(name)
                self.shardable_param_shapes[name] = tuple(int(s) for s in p.shape)
                self.sharded_param_names.append(name)
            else:
                self.params[name] = self.replicated

    def opt_state_sharding(self, opt_state: Any) -> Any:
        """Sharding pytree for optimizer state: leaves located under a pytree key
        in ``self.shardable_keys`` (with matching 2D shape) are row-sharded;
        everything else (including unrelated params sharing the same 2D shape or
        non-dict containers) stays replicated."""

        def leaf_fn(path: tuple[Any, ...], leaf: Any) -> NamedSharding:
            if not self.shardable_keys:
                return self.replicated
            shape = getattr(leaf, "shape", None)
            if shape is None or len(shape) != 2:
                return self.replicated
            leaf_shape = tuple(int(s) for s in shape)
            for entry in path:
                key = getattr(entry, "key", None)
                if isinstance(key, str) and key in self.shardable_keys:
                    if leaf_shape == self.shardable_param_shapes[key]:
                        return self.engram_rows
            return self.replicated

        return jax.tree_util.tree_map_with_path(leaf_fn, opt_state)

    def put_params(self, params: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return {k: jax.device_put(v, self.params[k]) for k, v in params.items()}

    def put_opt_state(self, opt_state: Any, sharding_tree: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda leaf, sh: jax.device_put(leaf, sh), opt_state, sharding_tree
        )


def _resolve_ce_n_exits(
    deep_supervision: str, R: int, r_min_sup: int = 0
) -> int:
    """Number of supervised exits E used for static CE t_chunk sizing.

    full -> max(1, R - r_min_sup); final_only -> 1; stochastic -> 1 (each
    lax.cond branch runs a single-exit CE call, final-only on 3/4 microbatches).
    """
    if str(deep_supervision) == "final_only":
        return 1
    if str(deep_supervision) == "stochastic":
        return 1
    return max(1, int(R) - max(0, int(r_min_sup)))


# ---------------------------------------------------------------------------
# JIT-compiled train / eval steps
# ---------------------------------------------------------------------------


class _GradNormAwareStep:
    """Callable wrapper for the jitted train step with optional ``want_grad_norm``.

    The jitted kernel takes a replicated bool ``want_grad_norm``. When False,
    the logging-only ``optax.global_norm(grads)`` reduction is skipped via
    ``lax.cond`` (per-group optimizer clips stay untouched for exact parity).
    The wrapper keeps the legacy 4-argument call signature (default True) and
    delegates ``.lower``/other attributes so existing tests and compile probes
    keep working.
    """

    def __init__(self, jitted: Any, replicated_sharding: Any) -> None:
        self._jitted = jitted
        self._replicated = replicated_sharding

    def _want_array(self, want: Any) -> Any:
        if isinstance(want, jax.Array):
            return want
        return jax.device_put(jnp.asarray(bool(want), dtype=jnp.bool_), self._replicated)

    def __call__(
        self,
        params: Any,
        opt_state: Any,
        rng_key: Any,
        mb: Any,
        want_grad_norm: Any = True,
    ) -> Any:
        return self._jitted(
            params, opt_state, rng_key, mb, self._want_array(want_grad_norm)
        )

    def lower(
        self,
        params: Any,
        opt_state: Any,
        rng_key: Any,
        mb: Any,
        want_grad_norm: Any = True,
    ) -> Any:
        if isinstance(want_grad_norm, bool):
            want: Any = jax.ShapeDtypeStruct((), jnp.bool_)
        else:
            want = want_grad_norm
        try:
            return self._jitted.lower(params, opt_state, rng_key, mb, want)
        except Exception:
            return self._jitted.lower(
                params, opt_state, rng_key, mb, self._want_array(want_grad_norm)
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._jitted, name)


def _make_train_step(
    cfg: ModelConfig,
    tx: Any,
    *,
    grad_accum: int,
    compute_dtype: Any,
    remat_core: bool,
    deep_supervision: str,
    ce_chunk_size: int,
    num_loops: Optional[int],
    sharding: _Sharding,
    opt_sharding_tree: Any,
    use_splash_attn: bool = False,
    remat_policy: Optional[str] = None,
    remat_trigger_r: int = 4,
    remat_from_loop: int = 3,
    ce_t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    splash_pad_head_dim: bool = True,
    kd_temperature: float = 1.0,
    kd_alpha: float = 0.7,
    kd_tail_bucket: bool = True,
    kd_kl_mode: str = "forward",
    kd_skew_alpha: float = 0.5,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    batch_local: Optional[int] = None,
    ce_v_block_size: Optional[int] = None,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
) -> Any:
    """Build the JIT-compiled train step.

    Returns a function ``(params, opt_state, rng_key, batch) -> (params, opt_state,
    rng_key, metrics)``. With ``grad_accum > 1`` the batch arrays carry a leading
    microbatch axis ``(G, B, ...)`` and gradients are accumulated in FP32 inside one
    ``jax.lax.scan``; each microbatch gets a fresh split of ``rng_key`` so Engram
    dropout masks differ across microbatches.
    """
    eff_remat_policy = resolve_remat_policy(remat_core=remat_core, remat_policy=remat_policy)
    eff_t_chunk = ce_t_chunk if (ce_t_chunk is not None and int(ce_t_chunk) > 0) else None
    is_stoch = str(deep_supervision) == "stochastic"
    use_oec = bool(getattr(cfg, "use_oec", False))
    use_ema = (
        bool(getattr(cfg, "use_engram", False))
        and int(getattr(cfg, "engram_version", 2)) == 4
        and bool(getattr(cfg, "engram_ema_zero_mean", False))
    )
    _ema_keys = (
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    )

    def loss_fn(params: dict[str, jax.Array], mb: dict[str, jax.Array], key: jax.Array):
        aux_ex = mb.get("aux_exit") if is_stoch else None
        if is_stoch and aux_ex is None:
            aux_ex = jnp.int32(-1)
        total_loss, aux = compute_multi_exit_loss(
            params,
            cfg,
            mb["input_ids"],
            mb["target_ids"],
            engram_indices=mb.get("engram_indices"),
            engram_signs=mb.get("engram_signs"),
            engram_c0=mb.get("engram_c0"),
            rng_key=key,
            training=True,
            num_loops=num_loops,
            compute_dtype=compute_dtype,
            remat_core=remat_core,
            remat_policy=eff_remat_policy,
            remat_trigger_r=remat_trigger_r,
            remat_from_loop=remat_from_loop,
            deep_supervision=deep_supervision,
            aux_exit=aux_ex,
            chunk_size=ce_chunk_size,
            t_chunk=eff_t_chunk,
            ce_backend=ce_backend,
            use_splash_attn=use_splash_attn,
            splash_pad_head_dim=splash_pad_head_dim,
            attn_backend=attn_backend,
            attn_block_q=attn_block_q,
            attn_block_kv=attn_block_kv,
            batch_local=batch_local,
            ce_v_block_size=ce_v_block_size,
            kd_topk_idx=mb.get("kd_topk_idx"),
            kd_topk_logits=mb.get("kd_topk_logits"),
            kd_kl_mask=mb.get("kd_kl_mask"),
            kd_teacher_logZ=mb.get("kd_teacher_logZ"),
            kd_temperature=kd_temperature,
            kd_alpha=kd_alpha,
            kd_tail_bucket=kd_tail_bucket,
            kd_kl_mode=kd_kl_mode,
            kd_skew_alpha=kd_skew_alpha,
            sb_byte_ids=sb_byte_ids,
            sb_byte_mask=sb_byte_mask,
            hadasmooth_folded=hadasmooth_folded,
        )
        return total_loss, aux

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def _apply(grads, params, opt_state, loss, final_loss, want_grad_norm, ema_updates=None):
        grad_norm = jax.lax.cond(
            want_grad_norm,
            lambda _: optax.global_norm(grads),
            lambda _: jnp.float32(0.0),
            operand=None,
        )
        # P0 correctness: when want_grad_norm is False (most steps) grad_norm is
        # lax.cond-skipped to 0.0, so a finite loss with NaN/Inf gradients used to
        # pass `finite` and commit corrupted params. Track an explicit grads_finite
        # boolean over every gradient leaf and roll back whenever loss OR grads are
        # non-finite.
        grads_finite = jnp.asarray(True, dtype=jnp.bool_)
        for _g in jax.tree_util.tree_leaves(grads):
            grads_finite = grads_finite & jnp.all(jnp.isfinite(_g))
        finite = (
            jnp.isfinite(loss)
            & jnp.isfinite(final_loss)
            & jnp.isfinite(grad_norm)
            & grads_finite
        )
        updates, new_opt_state = tx.update(grads, opt_state, params)

        # NaN/Inf guard: a non-finite step never corrupts params or optimizer state.
        # lax.cond selects whole pytrees instead of running a full-tree jnp.where
        # over updates + optimizer state (~5.8 GB of traffic) on every healthy step.
        def _commit(_):
            new_p = optax.apply_updates(params, updates)
            # Quad-RBF guardrail: project the raw quad_c_det parameter back into
            # the gradient-live open interval after every COMMITTED optimizer
            # step (matches model.py's post-step projection; keeps legacy
            # out-of-range raw values recovering instead of pinning at a
            # zero-gradient clip boundary). P2-52: the projection now lives
            # inside the commit branch -- the old unconditional call clamped
            # out-of-range raw values even on non-finite rollbacks (3.9 -> 0.98).
            new_p = project_quad_c_det(new_p)
            if use_oec:
                new_p = center_output_embeddings(new_p)
            if ema_updates is not None:
                new_p = dict(new_p)
                for _ek, _ev in ema_updates.items():
                    if _ek in new_p:
                        new_p[_ek] = _ev.astype(new_p[_ek].dtype)
            return new_p, new_opt_state

        def _rollback(_):
            return params, opt_state

        new_params, new_opt_state = jax.lax.cond(finite, _commit, _rollback, operand=None)
        metrics = {
            "loss": loss,
            "final_loss": final_loss,
            "grad_norm": grad_norm,
            "grads_finite": grads_finite,
            "finite": finite,
        }
        return new_params, new_opt_state, metrics

    if grad_accum == 1:

        def step_impl(params, opt_state, rng_key, mb, want_grad_norm):
            next_key, subkey = jax.random.split(rng_key)
            (loss, aux), grads = grad_fn(params, mb, subkey)
            ema_upd = aux.get("ema_updates") if use_ema else None
            new_params, new_opt_state, metrics = _apply(
                grads,
                params,
                opt_state,
                loss,
                aux["final_loss"],
                want_grad_norm,
                ema_updates=ema_upd,
            )
            # P1-28: a non-finite step rolls back params/opt_state in _apply;
            # roll back the rng key too (transactional semantics) so the async
            # skip and sync paths advance the key identically.
            out_key = jax.lax.cond(
                metrics["finite"], lambda _: next_key, lambda _: rng_key, operand=None
            )
            return new_params, new_opt_state, out_key, metrics

        # In stochastic mode mb may include a replicated 0D "aux_exit" scalar alongside
        # data-sharded batch tensors, so leave batch in_sharding unspecified and let each
        # device_put array carry its exact NamedSharding.
        batch_sharding = None if is_stoch else sharding.data
    else:
        inv_grad_accum = 1.0 / float(grad_accum)

        def loss_fn_scaled(params, mb, key):
            total_loss, aux = loss_fn(params, mb, key)
            # Fold the 1/grad_accum scaling into the differentiated loss so the scan
            # accumulates pre-scaled grads (no full-tree divide after the scan); the
            # unscaled loss rides along in aux for logging/metrics.
            aux = dict(aux)
            aux["total_loss"] = total_loss
            return total_loss * inv_grad_accum, aux

        grad_fn_scaled = jax.value_and_grad(loss_fn_scaled, has_aux=True)

        def step_impl(params, opt_state, rng_key, mbs, want_grad_norm):
            track_ema = use_ema and all(k in params for k in _ema_keys)

            def body(carry, mb):
                grad_acc, key, ema_state = carry
                key, subkey = jax.random.split(key)  # fresh dropout RNG per microbatch
                if track_ema and ema_state is not None:
                    p_mb = dict(params)
                    p_mb.update(ema_state)
                else:
                    p_mb = params
                (_loss_scaled, aux), g = grad_fn_scaled(p_mb, mb, subkey)
                grad_acc = jax.tree_util.tree_map(jnp.add, grad_acc, g)
                next_ema = aux.get("ema_updates") if track_ema else None
                return (grad_acc, key, next_ema), (aux["total_loss"], aux["final_loss"])

            init_ema = (
                {k: params[k].astype(jnp.float32) for k in _ema_keys}
                if track_ema
                else None
            )
            init_grad_acc = {
                k: jnp.zeros(
                    v.shape,
                    dtype=jnp.float32 if (track_ema and k in _ema_keys) else v.dtype,
                )
                for k, v in params.items()
            }
            init_carry = (init_grad_acc, rng_key, init_ema)
            (grads, next_key, final_ema), (losses, final_losses) = jax.lax.scan(
                body, init_carry, mbs
            )
            if track_ema:
                grads = {
                    k: (grads[k].astype(params[k].dtype) if k in _ema_keys else grads[k])
                    for k in grads
                }
            new_params, new_opt_state, metrics = _apply(
                grads,
                params,
                opt_state,
                jnp.mean(losses),
                jnp.mean(final_losses),
                want_grad_norm,
                ema_updates=final_ema if track_ema else None,
            )
            # P1-28: roll back the rng key on non-finite steps (see grad_accum==1).
            out_key = jax.lax.cond(
                metrics["finite"], lambda _: next_key, lambda _: rng_key, operand=None
            )
            return new_params, new_opt_state, out_key, metrics

        batch_sharding = None if is_stoch else sharding.micro

    jitted = jax.jit(
        step_impl,
        in_shardings=(
            sharding.params,
            opt_sharding_tree,
            sharding.replicated,
            batch_sharding,
            sharding.replicated,
        ),
        out_shardings=(
            sharding.params,
            opt_sharding_tree,
            sharding.replicated,
            sharding.replicated,
        ),
        donate_argnums=(0, 1),
    )
    return _GradNormAwareStep(jitted, sharding.replicated)


def _make_eval_step(
    cfg: ModelConfig,
    *,
    compute_dtype: Any,
    ce_chunk_size: int,
    num_loops: Optional[int],
    sharding: _Sharding,
    use_splash_attn: bool = False,
    ce_t_chunk: Optional[int] = None,
    ce_backend: str = "auto",
    splash_pad_head_dim: bool = True,
    attn_backend: str = "auto",
    attn_block_q: Optional[int] = None,
    attn_block_kv: Optional[int] = None,
    batch_local: Optional[int] = None,
    ce_v_block_size: Optional[int] = None,
    sb_byte_ids: Optional[jax.Array] = None,
    sb_byte_mask: Optional[jax.Array] = None,
    hadasmooth_folded: bool = False,
) -> Any:
    """JIT-compiled validation step (final exit pure CE loss, no dropout, no remat)."""
    eff_t_chunk = ce_t_chunk if (ce_t_chunk is not None and int(ce_t_chunk) > 0) else None

    def eval_impl(params, mb):
        _total_loss, aux = compute_multi_exit_loss(
            params,
            cfg,
            mb["input_ids"],
            mb["target_ids"],
            engram_indices=mb.get("engram_indices"),
            engram_signs=mb.get("engram_signs"),
            engram_c0=mb.get("engram_c0"),
            rng_key=None,
            training=False,
            num_loops=num_loops,
            compute_dtype=compute_dtype,
            remat_core=False,
            remat_policy="none",
            deep_supervision="final_only",
            chunk_size=ce_chunk_size,
            t_chunk=eff_t_chunk,
            ce_backend=ce_backend,
            use_splash_attn=use_splash_attn,
            splash_pad_head_dim=splash_pad_head_dim,
            attn_backend=attn_backend,
            attn_block_q=attn_block_q,
            attn_block_kv=attn_block_kv,
            batch_local=batch_local,
            ce_v_block_size=ce_v_block_size,
            sb_byte_ids=sb_byte_ids,
            sb_byte_mask=sb_byte_mask,
            hadasmooth_folded=hadasmooth_folded,
        )
        return aux["final_loss"]

    return jax.jit(
        eval_impl,
        in_shardings=(sharding.params, sharding.data),
        out_shardings=sharding.replicated,
    )


@jax.jit
def _update_nan_counters_device(
    consecutive_nan: jax.Array,
    skipped_nan: jax.Array,
    finite: jax.Array,
    consec_nan_exceeded: Optional[jax.Array] = None,
    max_nan_steps: Optional[int] = None,
) -> Any:
    """Device-side consecutive/total NaN step counter (zero host sync per step).

    When ``consec_nan_exceeded`` + ``max_nan_steps`` are supplied, also returns a
    sticky boolean latch ``exceeded |= (new_consec > max_nan_steps)`` so a NaN
    burst that recovers before a host sync boundary cannot evade the abort
    contract (P2-5). The legacy 3-argument call still returns ``(consec, skipped)``.
    """
    is_fin = jnp.asarray(finite, dtype=jnp.bool_)
    new_consec = jnp.where(is_fin, jnp.int32(0), consecutive_nan + jnp.int32(1))
    new_skipped = skipped_nan + jnp.where(is_fin, jnp.int32(0), jnp.int32(1))
    if consec_nan_exceeded is None and max_nan_steps is None:
        return new_consec, new_skipped
    prev_exceeded = (
        jnp.bool_(False)
        if consec_nan_exceeded is None
        else jnp.asarray(consec_nan_exceeded, dtype=jnp.bool_)
    )
    limit = jnp.int32(0) if max_nan_steps is None else jnp.asarray(max_nan_steps, dtype=jnp.int32)
    new_exceeded = jnp.logical_or(prev_exceeded, new_consec > limit)
    return new_consec, new_skipped, new_exceeded


def _compute_wall_clock_deadlines(
    t_wall0: float,
    max_wall_mins: float,
    shutdown_budget_mins: float,
) -> tuple[Optional[float], Optional[float]]:
    """Compute ``(train_deadline, hard_deadline)`` monotonic timestamps in seconds.

    Subtracts ``shutdown_budget_mins`` cleanly from ``max_wall_mins`` so final
    checkpoint save, ``.pt`` export, and upload drain finish BEFORE
    ``t_wall0 + max_wall_mins * 60`` (never exceeding Kaggle's 540-minute limit).
    """
    max_m = float(max_wall_mins)
    if max_m <= 0.0:
        return None, None
    hard_s = max_m * 60.0
    shut_s = max(0.0, float(shutdown_budget_mins) * 60.0)
    train_s = max(0.0, hard_s - shut_s)
    return t_wall0 + train_s, t_wall0 + hard_s


# ---------------------------------------------------------------------------
# Telemetry helpers
# ---------------------------------------------------------------------------


def _estimate_flops_per_token(
    cfg: ModelConfig,
    params: Optional[dict[str, jax.Array]] = None,
    num_loops: Optional[int] = None,
    deep_supervision: str = "full",
    seq_len: Optional[int] = None,
) -> float:
    """Exact fwd+bwd FLOPs/token matching ``bench_g4_turbo._estimate_looped_flops_per_token``.

    Counts effective transformer layers (prelude + R*core + coda*n_coda_runs),
    attention ``6 * eff_layers * d * seq_len``, gated attention, prelude/Engram v4
    PLE gates, and tied vocabulary + Quad-RBF head projections across supervised
    exits (``1.4768 GFLOP/tok`` on ``looped_engram_50m_v4`` with ``ds=full``,
    ``seq_len=2048``).
    """
    del params  # analytical formula depends on cfg + seq_len + num_loops + deep_supervision
    d = int(cfg.dim)
    d_kv = int(cfg.n_kv_heads) * int(cfg.head_dim)
    gated_attn_params = (d * int(cfg.n_heads)) if bool(getattr(cfg, "use_gated_attn", False)) else 0
    attn_linear_params = 2 * d * d + 2 * d * d_kv + gated_attn_params
    ffn_linear_params = 3 * d * int(cfg.d_ff)
    layer_linear_params = attn_linear_params + ffn_linear_params
    use_quad = bool(getattr(cfg, "use_quad_rbf_head", False))
    head_mult = 2.0 if use_quad else 1.0
    T = int(seq_len) if (seq_len is not None and int(seq_len) > 0) else int(getattr(cfg, "max_seq_len", 2048))

    if not cfg.is_looped:
        eff_layers = float(cfg.n_layers)
        n_supervised_exits = 1.0
        gate_params_eff = 0.0
    else:
        R = int(num_loops) if (num_loops is not None and int(num_loops) > 0) else int(cfg.default_num_loops)
        r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
        if deep_supervision == "final_only":
            n_supervised_exits = 1.0
        elif deep_supervision == "stochastic":
            n_aux_choices = max(0, R - 1 - r_min_sup)
            n_supervised_exits = 1.25 if n_aux_choices > 0 else 1.0
        elif deep_supervision == "full":
            n_supervised_exits = float(max(1, R - r_min_sup))
        else:
            raise ValueError(f"Unknown deep_supervision mode: {deep_supervision!r}")

        coda_free = bool(getattr(cfg, "coda_free_intermediate_exits", False))
        n_coda_runs = 1.0 if coda_free else n_supervised_exits
        eff_layers = (
            float(cfg.n_prelude_layers)
            + float(cfg.n_core_layers) * float(R)
            + float(cfg.n_coda_layers) * n_coda_runs
        )

        prelude_gate_params = (
            0.0
            if getattr(cfg, "step_cond_type", "learned") == "conformal_g2"
            else float(R * (2 * d * d))
        )
        engram_gate_params = 0.0
        if bool(getattr(cfg, "use_engram", False)):
            if int(getattr(cfg, "engram_version", 2)) == 4:
                has_pre_coda = bool(getattr(cfg, "engram_pre_coda_site", True))
                if bool(getattr(cfg, "engram_pre_proj_ple", False)):
                    n_ple_sites = (
                        1.0
                        + (float(R) if cfg.engram_in_core else 0.0)
                        + (n_supervised_exits if has_pre_coda else 0.0)
                    )
                    engram_gate_params = n_ple_sites * (2.0 * int(cfg.engram_dim) * d)
                else:
                    n_ple_out = (
                        1.0
                        + (1.0 if cfg.engram_in_core else 0.0)
                        + (1.0 if has_pre_coda else 0.0)
                    )
                    n_ple_gates = (
                        1.0
                        + (float(R) if cfg.engram_in_core else 0.0)
                        + (n_supervised_exits if has_pre_coda else 0.0)
                    )
                    engram_gate_params = n_ple_out * (int(cfg.engram_dim) * d) + n_ple_gates * (d * d)
            else:
                engram_gate_params = float(1 + R) * (2.0 * int(cfg.engram_dim) * d)
        gate_params_eff = prelude_gate_params + engram_gate_params

    shortlist_params_eff = (
        n_supervised_exits * float(cfg.tiered_quad_k) * float(d)
        if bool(getattr(cfg, "use_tiered_quad_head", False))
        else 0.0
    )
    head_params_eff = (
        float(cfg.d_emb) * float(d)
        + n_supervised_exits
        * head_mult
        * (float(d) * float(cfg.d_emb) + float(cfg.vocab_size) * float(cfg.d_emb))
        + shortlist_params_eff
    )
    active_params = eff_layers * float(layer_linear_params) + gate_params_eff + head_params_eff
    attn_flops = 6.0 * eff_layers * float(d) * float(T)
    return 6.0 * active_params + attn_flops


def _detect_peak_tflops_per_chip(
    dtype_name: str,
    device_kind: Optional[str] = None,
) -> Optional[float]:
    """Peak dense FLOPS/s per chip for MFU (recognizes TPU v5 lite/v5e and TPU v6e)."""
    if device_kind is None:
        try:
            kind = str(getattr(jax.devices()[0], "device_kind", "") or "")
        except Exception:
            return None
    else:
        kind = str(device_kind)
    kind_l = kind.lower()
    if dtype_name == "bf16":
        if "v6e" in kind_l or "trillium" in kind_l:
            return 918e12  # TPU v6e (Trillium) dense BF16 per chip
        if "v5e" in kind_l or "v5 lite" in kind_l or "v5_lite" in kind_l:
            return 197e12  # TPU v5e / "TPU v5 lite" dense BF16 per chip
    return None


def _hbm_used_bytes() -> Optional[int]:
    """Live HBM bytes of device 0 via memory_stats(), guarded (CPU returns None)."""
    try:
        stats = jax.devices()[0].memory_stats()
        if isinstance(stats, dict):
            used = stats.get("bytes_in_use")
            if used is not None:
                return int(used)
    except Exception:
        pass
    return None


def _host_rss_bytes() -> Optional[int]:
    """Host resident set size in bytes from /proc/self/status (VmRSS), else None."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    # format: "VmRSS:\t  123456 kB"
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        return int(ru * 1024) if sys.platform != "darwin" else int(ru)
    except Exception:
        return None


def _log_phase(phase: str, t_start: float, t_wall0: float) -> None:
    """Log a phase boundary with elapsed time and host RSS so Kaggle runs never fly blind."""
    rss = _host_rss_bytes()
    rss_s = f"{rss / 2**30:.2f}GiB" if rss is not None else "n/a"
    hbm = _hbm_used_bytes()
    hbm_s = f" hbm={hbm / 2**30:.2f}GiB" if hbm is not None else ""
    print(
        f"[phase] {phase}: +{time.monotonic() - t_start:.1f}s "
        f"(wall={((time.monotonic() - t_wall0) / 60.0):.1f}m) host_rss={rss_s}{hbm_s}",
        flush=True,
    )


def _to_host_numpy(x: Any) -> Any:
    """Bring a (possibly multi-device sharded) JAX array to a host numpy array."""
    if isinstance(x, np.ndarray) or isinstance(x, (bool, int, float, complex)):
        return x
    try:
        return np.asarray(jax.device_get(x))
    except Exception:
        return np.asarray(jax.device_put(x, jax.devices()[0]))


def _to_host_numpy_tree(tree: Any) -> Any:
    """Batched host transfer: ONE ``jax.device_get`` for a whole pytree.

    Replaces hundreds of per-leaf blocking ``device_get`` calls (354-707 per
    checkpoint save) with a single runtime sync. Falls back to per-leaf
    ``_to_host_numpy`` if the batched call ever fails.
    """
    try:
        return jax.device_get(tree)
    except Exception:
        return jax.tree_util.tree_map(_to_host_numpy, tree)


class _BoundedAsyncWriter:
    """Single-worker background writer with a BOUNDED pending queue.

    Backpressure (not unbounded queuing) keeps multi-GB host snapshots from piling
    up in RAM when checkpoint IO falls behind the training loop: once
    ``max_pending`` jobs are in flight, ``submit`` blocks until the oldest drains.
    Same-URL upload coalescing lives in ``ckpt.AsyncCheckpointUploader``.
    """

    def __init__(self, max_pending: int = 1) -> None:
        self._max_pending = max(1, int(max_pending))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._futures: list[concurrent.futures.Future] = []

    @property
    def pending(self) -> int:
        return len(self._futures)

    def submit(self, fn: Any) -> None:
        while len(self._futures) >= self._max_pending:
            self._futures.pop(0).result()  # backpressure; propagates worker exceptions
        self._futures.append(self._executor.submit(fn))

    def join(self) -> None:
        while self._futures:
            self._futures.pop(0).result()

    def shutdown(self) -> None:
        try:
            self.join()
        finally:
            self._executor.shutdown(wait=True)


def _compile_jit_executable(jit_fn: Any, *args: Any) -> bool:
    """Ahead-of-time compile a jitted function via ``lower().compile()`` (no execution)."""
    try:
        jit_fn.lower(*args).compile()
        return True
    except Exception as exc:
        print(
            f"[train_tpu] warning: ahead-of-time compile failed ({exc}); "
            "falling back to lazy compile on first use",
            flush=True,
        )
        return False


def _switch_loop_phase_executables(
    train_steps: dict,
    eval_steps: dict,
    old_r: Any,
    new_r: Any,
    *,
    train_args: Optional[tuple] = None,
    eval_args: Optional[tuple] = None,
) -> float:
    """Compile the NEW phase's executables BEFORE evicting the old ones.

    Returns the compile seconds so the caller can exclude them from timed dt/MFU.
    """
    t0 = time.perf_counter()
    new_train = train_steps.get(new_r)
    if new_train is not None and train_args is not None:
        _compile_jit_executable(new_train, *train_args)
    new_eval = eval_steps.get(new_r)
    if new_eval is not None and eval_args is not None:
        _compile_jit_executable(new_eval, *eval_args)
    # Evict the retired phase only AFTER the new executable exists.
    train_steps.pop(old_r, None)
    eval_steps.pop(old_r, None)
    gc.collect()
    return time.perf_counter() - t0


_XLA_CACHE_TAR_NAME = "xla_cache.tar"


def _host_tag() -> str:
    """Unique per-host tag for shared-filesystem tmp/staging paths (P2-30).

    Multi-host TPU pods share the same filesystem, so pid-only tmp names
    collide across hosts. Including ``jax.process_index()`` keeps each host's
    staging/backup paths disjoint.
    """
    try:
        return f"{os.getpid()}.pi{jax.process_index()}"
    except Exception:
        return str(os.getpid())


def _extract_tar_into_dir_atomic(tar_path: Path, cache_dir: Path) -> None:
    """Extract a tar into ``cache_dir`` via a staging dir + rename swap (P2-51).

    The old code extracted directly into the live cache dir, so a failed or
    interrupted extraction left a half-populated cache that the next compile
    would silently reuse. Staging + rename publishes only complete extractions.

    P2-29: the previous good cache (``old``) is kept until the second
    ``os.replace(staging, cache_dir)`` succeeds; on failure it is restored
    instead of being deleted in ``finally`` (which previously destroyed the
    only good cache when the publish replace failed).
    P2-30: staging/old names include the host tag so multi-host pods do not
    collide on the same shared filesystem.
    """
    cache_dir = Path(cache_dir)
    tag = _host_tag()
    staging = cache_dir.with_name(f"{cache_dir.name}.staging.{tag}")
    old = cache_dir.with_name(f"{cache_dir.name}.old.{tag}")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    published = False
    try:
        ckpt.extract_tar_to_directory(tar_path, staging)
        if cache_dir.exists():
            os.replace(cache_dir, old)
        os.replace(staging, cache_dir)
        published = True
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if published:
            # Publish succeeded: the old cache is now redundant.
            shutil.rmtree(old, ignore_errors=True)
        elif old.exists() and not cache_dir.exists():
            # Publish failed after moving the good cache aside: restore it.
            try:
                os.replace(old, cache_dir)
            except OSError:
                pass


def _restore_xla_cache(
    cache_dir: Path,
    out_dir: Path,
    *,
    backup_dir: str = "",
    backup_url: str = "",
) -> Optional[str]:
    """Restore a persistent XLA compilation cache from ``xla_cache.tar`` (lease hops).

    Priority: ``out_dir/xla_cache.tar`` -> ``backup_dir/xla_cache.tar`` ->
    ``<backup_url>/xla_cache.tar``. Returns a human-readable source when restored.
    """
    cache_dir = Path(cache_dir)
    out_dir = Path(out_dir)
    candidates: list[tuple[str, Path]] = []
    local_tar = out_dir / _XLA_CACHE_TAR_NAME
    if local_tar.is_file():
        candidates.append(("out_dir", local_tar))
    if backup_dir:
        bd_tar = Path(backup_dir) / _XLA_CACHE_TAR_NAME
        if bd_tar.is_file():
            candidates.append(("backup_dir", bd_tar))
    for source, tar_path in candidates:
        try:
            _extract_tar_into_dir_atomic(tar_path, cache_dir)
            return f"{source}:{tar_path}"
        except Exception as exc:
            print(
                f"[train_tpu] warning: failed to restore xla cache from {tar_path}: {exc}",
                flush=True,
            )
    if backup_url:
        url = ckpt._join_url_path(backup_url, _XLA_CACHE_TAR_NAME)  # P2-49: query-safe join
        dl_path = out_dir / _XLA_CACHE_TAR_NAME
        try:
            ckpt.download_file(url, dl_path, timeout=300, verify_tar=False)
            _extract_tar_into_dir_atomic(dl_path, cache_dir)
            return f"backup_url:{url}"
        except FileNotFoundError:
            pass  # no cache uploaded yet (first lease)
        except Exception as exc:
            print(f"[train_tpu] warning: xla cache download failed ({url}): {exc}", flush=True)
    return None


def _persist_xla_cache(
    cache_dir: Path,
    out_dir: Path,
    *,
    uploader: Any = None,
    backup_url: str = "",
    backup_dir: str = "",
) -> Optional[Path]:
    """Pack the XLA compilation cache into ``xla_cache.tar`` and upload/mirror it."""
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir() or not any(cache_dir.iterdir()):
        return None
    tar_path = Path(out_dir) / _XLA_CACHE_TAR_NAME
    try:
        ckpt.pack_directory_to_tar(cache_dir, tar_path)
    except Exception as exc:
        print(f"[train_tpu] warning: failed to pack xla cache: {exc}", flush=True)
        return None
    if backup_dir:
        try:
            dst = Path(backup_dir) / _XLA_CACHE_TAR_NAME
            dst.parent.mkdir(parents=True, exist_ok=True)
            # P2-51: atomic publish (tmp + os.replace) instead of a bare copy2
            # that concurrent readers could observe half-written.
            # P2-30: host-tagged tmp name so multi-host pods do not collide.
            tmp_dst = dst.with_name(f"{dst.name}.{_host_tag()}.tmp")
            try:
                shutil.copy2(tar_path, tmp_dst)
                os.replace(tmp_dst, dst)
            finally:
                try:
                    tmp_dst.unlink(missing_ok=True)
                except OSError:
                    pass
        except Exception as exc:
            print(f"[train_tpu] warning: failed to mirror xla cache to backup_dir: {exc}", flush=True)
    if uploader is not None and backup_url:
        try:
            uploader.submit(tar_path, ckpt._join_url_path(backup_url, _XLA_CACHE_TAR_NAME))  # P2-49
        except Exception as exc:
            print(f"[train_tpu] warning: failed to queue xla cache upload: {exc}", flush=True)
    return tar_path


_LOW_PRECISION_HLO_TOKENS = {
    "bf16": ("bf16",),
    "e4m3fn": ("f8e4m3fn",),
    # P2-28: StableHLO prints int8 as `i8` but the backend HLO prints it as `s8`.
    "int8": ("i8", "s8"),
}


def _hlo_dot_keeps_dtype(hlo_text: str, tokens: tuple[str, ...]) -> bool:
    """True when a dot instruction's OPERANDS keep the low-precision dtype.

    P2-50: the old plain substring test (`token in hlo_text`) false-positives on
    upcast -- the input convert still prints the low-precision token while the
    dot itself runs in bf16/f32. This inspects the operand types of the
    dot_general/dot instruction instead.

    P2-28: handles BOTH text formats:
    - StableHLO (``compiler_ir()``): ``... : (tensor<..xTYPE>, tensor<..xTYPE>) -> tensor<..xRET>``
    - backend HLO (``runtime_executable().hlo_modules()``):
      ``ROOT %dot.N = TYPE[SHAPE]{layout} dot(%a, %b), ...`` where the result
      dtype prefix is the dot's output type; when it matches a low-precision
      token the dot kept the dtype (an upcast dot produces an f32/f16 result).
    """
    text = hlo_text.lower()
    if not any(t in text for t in tokens):
        return False
    for line in text.splitlines():
        if "dot_general" not in line and "dot(" not in line:
            continue
        # StableHLO form: : (tensor<..xT1>, tensor<..xT2>) -> tensor<..xRET>
        m = re.search(r":\s*\((.*)\)\s*->", line)
        if m:
            dtypes = [
                t.rsplit("x", 1)[-1]
                for t in re.findall(r"tensor<([^>]*)>", m.group(1))
            ]
            if dtypes and all(d in tokens for d in dtypes):
                return True
            continue
        # Backend HLO form: = RESULT_TYPE[SHAPE]{...} dot(%a, %b), ...
        m = re.search(r"=\s*([a-z0-9]+)\[", line)
        if m and "dot(" in line:
            result_dtype = m.group(1)
            if result_dtype in tokens:
                return True
    return False


def _compiled_hlo_texts(lowered: Any, compiled: Any) -> list[str]:
    """Return HLO texts to inspect, backend (post-optimization) first (P2-28).

    The backend HLO reflects what actually runs on device (including upcasts
    the StableHLO does not show), so it is the authoritative source for the
    low-precision dot gate. Falls back to the StableHLO ``compiler_ir()`` when
    the backend modules are unavailable.
    """
    texts: list[str] = []
    try:
        runtime = compiled.runtime_executable()
        for mod in runtime.hlo_modules():
            texts.append(mod.to_string() if hasattr(mod, "to_string") else str(mod))
    except Exception:
        pass
    try:
        texts.append(str(lowered.compiler_ir()))
    except Exception:
        pass
    return texts


def microbench_low_precision_matmul(
    m: int = 2048,
    k: int = 2048,
    n: int = 2048,
    iters: int = 10,
    seed: int = 0,
) -> dict:
    """Standalone on-device probe: bf16 vs e4m3fn vs int8 dense matmul throughput.

    Gate for any TPU v6e low-precision matmul PR (no blind FP8 lock-in): require
    ``speedup_vs_bf16 >= 1.6`` AND ``hlo_keeps_dtype=True`` (zero HLO upcast)
    before adopting. v6e specs list 918 TF BF16 / 1836 TOPS INT8 and no FP8 MXU.
    """
    kind = str(getattr(jax.devices()[0], "device_kind", type(jax.devices()[0]).__name__))
    x = 0.05 * jax.random.normal(jax.random.PRNGKey(seed), (m, k), dtype=jnp.bfloat16)
    w = 0.05 * jax.random.normal(jax.random.PRNGKey(seed + 1), (k, n), dtype=jnp.bfloat16)

    def _dot(a, b):
        return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())))

    trials = [
        ("bf16", x, w),
        ("e4m3fn", x.astype(jnp.float8_e4m3fn), w.astype(jnp.float8_e4m3fn)),
        ("int8", x.astype(jnp.int8), w.astype(jnp.int8)),
    ]
    out: dict[str, Any] = {
        "device_kind": kind,
        "shape": [int(m), int(k), int(n)],
        "iters": int(iters),
        "trials": {},
    }
    for name, a, b in trials:
        try:
            lowered = jax.jit(_dot).lower(a, b)
            compiled = lowered.compile()
            # P2-28: inspect the backend HLO (what actually runs on device) in
            # addition to the StableHLO; the backend reveals upcasts the
            # StableHLO hides and uses `s8` (not `i8`) for int8 dots.
            hlo_texts = _compiled_hlo_texts(lowered, compiled)
            y = compiled(a, b)
            y.block_until_ready()  # warmup
            t0 = time.perf_counter()
            for _ in range(max(1, int(iters))):
                y = compiled(a, b)
            y.block_until_ready()
            sec = (time.perf_counter() - t0) / max(1, int(iters))
            tokens = _LOW_PRECISION_HLO_TOKENS[name]
            out["trials"][name] = {
                "seconds_per_iter": sec,
                "tflops": (2.0 * m * k * n / sec) / 1e12,
                "hlo_keeps_dtype": any(
                    _hlo_dot_keeps_dtype(t, tokens) for t in hlo_texts
                ),
            }
        except Exception as exc:
            out["trials"][name] = {"error": f"{type(exc).__name__}: {exc}"}
    base = out["trials"].get("bf16", {}).get("tflops")
    if base:
        for trial in out["trials"].values():
            if "tflops" in trial:
                trial["speedup_vs_bf16"] = trial["tflops"] / base
    return out


def _parse_eot_token_spec(spec: str) -> tuple[int, ...]:
    """Parse a comma-separated EOT token id spec like ``248046`` or ``248044,248046``."""
    out: list[int] = []
    for tok in str(spec).replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val not in out:
            out.append(val)
    return tuple(out)


def _apply_eot_token_override(cfg: Any, spec: str) -> tuple[int, ...]:
    """Apply ``--eot-token-id`` to cfg (empty spec preserves the cfg/v4 default 248044).

    Sets ``cfg.eot_token_id`` to the PRIMARY (first) id — keeping the structural
    config key scalar for v4 checkpoint compat — and ``cfg.eot_token_ids`` to the
    full tuple so ``EngramCPUHasher`` and the JAX model reset on every listed id.
    """
    ids = _parse_eot_token_spec(spec)
    if not ids:
        return ()
    vocab = int(cfg.vocab_size)
    for i in ids:
        if i < 0 or i >= vocab:
            raise ValueError(f"--eot-token-id {i} out of range [0, {vocab})")
    cfg.eot_token_id = ids[0]
    cfg.eot_token_ids = ids  # extra non-structural attribute read by hasher/model
    return ids


_STRUCTURAL_CONFIG_KEYS: tuple[str, ...] = (
    "variant",
    "is_looped",
    "vocab_size",
    "eot_token_id",
    "tokenizer_name",
    "dim",
    "d_emb",
    "d_ff",
    "n_layers",
    "n_prelude_layers",
    "n_core_layers",
    "n_coda_layers",
    "n_heads",
    "n_kv_heads",
    "max_loops",
    "default_num_loops",
    "max_trained_loops",
    "r_min_sup",
    "rope_theta",
    "norm_eps",
    "nope_layer_indices",
    "use_engram",
    "engram_version",
    "engram_d_head",
    "engram_1gram",
    "engram_2gram_primes",
    "engram_3gram_primes",
    "engram_conv_kernel",
    "engram_core_layer_idx",
    "engram_in_core",
    "engram_splitmix64",
    "engram_loop_gate_bias",
    "engram_zero_init_conv",
    "engram_count_sketch",
    "engram_loop_depth_decay",
    "engram_pre_coda_loop_decay",
    "engram_freq_mask_tau",
    "skip_prelude_gate_r0",
    "step_cond_type",
    "conformal_decay_floor",
    "vocab_bias",
    "use_canon_ac",
    "use_gated_attn",
    "use_value_residual",
    "use_peri_ln",
    "per_head_qk_norm",
    "coda_free_intermediate_exits",
    "use_powlu",
    "use_olt",
    "use_deltaloop",
    "use_quad_rbf_head",
    "loop_mup_r_ref",
    "conformal_g2_stationary",
    "use_proj_spheretnorm",
    "use_x0r",
    "use_depth_attention",
    "deltaloop_v5",
    "use_sink_logit",
    "use_ssmax",
    "prope_fraction",
    "use_lc_moa",
    "use_unit_rms_norm",
    "engram_pre_proj_ple",
    "engram_d_uni",
    "engram_ema_zero_mean",
    "engram_pre_coda_site",
    "use_hadasmooth",
    "use_oec",
    "engram_split_uni_optim",
    "use_tiered_quad_head",
    "tiered_quad_k",
    "use_spelling_bee",
    "dispersion_loss_weight",
    "loop_mtp_weight",
)

_DEFAULT_STRUCTURAL_VALUES: dict[str, Any] = ModelConfig().to_dict()


def _norm_cfg_val(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_norm_cfg_val(v) for v in val]
    if isinstance(val, list):
        return [_norm_cfg_val(v) for v in val]
    return val


def _structural_config_mismatches(
    saved_cfg: dict[str, Any], cur_cfg: dict[str, Any]
) -> list[str]:
    mismatches: list[str] = []
    for key in _STRUCTURAL_CONFIG_KEYS:
        in_saved = key in saved_cfg
        in_cur = key in cur_cfg
        if not in_saved and not in_cur:
            continue
        sv = _norm_cfg_val(saved_cfg[key] if in_saved else _DEFAULT_STRUCTURAL_VALUES.get(key))
        cv = _norm_cfg_val(cur_cfg[key] if in_cur else _DEFAULT_STRUCTURAL_VALUES.get(key))
        if sv != cv:
            mismatches.append(f"{key}: ckpt={sv!r} != current={cv!r}")
    return mismatches


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pure JAX + Optax Stage 1 pretraining on Kaggle TPU v5e-8.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # config / data
    p.add_argument("--config-variant", "--variant", dest="config_variant", default="looped_engram_100m_v2b")
    p.add_argument(
        "--override-config",
        default="",
        help="Comma-separated ModelConfig key=value overrides, e.g. "
        "'dim=192,n_heads=4,engram_2gram_primes=(89,97,101,103)'",
    )
    p.add_argument("--data-path", default=os.environ.get("JAX_PRETRAIN_DATA_PATH", ""))
    p.add_argument("--source-weights", default="", help="e.g. 'fineweb=0.6,math=0.2,code=0.2'")
    p.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=False, help="Use deterministic synthetic tokens")
    p.add_argument("--out-dir", default="runs/jax_stage1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=1, help="Data prefetch threads (1 = exact resume)")
    p.add_argument("--prefetch-batches", type=int, default=4)
    # batching
    p.add_argument("--batch-size", type=int, default=8, help="GLOBAL batch size per micro-step (must be divisible by device count)")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=1)
    # steps / LR schedule
    p.add_argument("--max-steps", type=int, default=0, help="Override step count if > 0")
    p.add_argument("--max-tokens", type=int, default=20_000_000_000)
    p.add_argument("--lr-schedule", default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--min-lr-ratio", type=float, default=0.0,
                   help="Floor of the LR schedule multiplier in [0, 1] (default 0.0 so WSD/cosine "
                        "decay cleanly to a zero LR at the final step; CLI override preserved)")
    p.add_argument("--wsd-decay-shape", default="linear", choices=["linear", "cosine"])
    # optimizer (mirrors train.py / optim.py defaults)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--muon-wd", type=float, default=0.03)
    p.add_argument("--engram-lr-mult", type=float, default=5.0)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-lazy-lion", action=argparse.BooleanOptionalAction, default=False,
                   help="BF16 row-sparse Lazy Lion for Engram tables (arXiv:2612.13575, -75%% opt VRAM)")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--engram-beta2", type=float, default=0.99,
                   help="Lazy Lion beta2 for engram tables (default 0.99, matching PyTorch train.py; NOT the AdamW 0.95)")
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 disables global grad clipping")
    # model compute
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="Matmul/activation compute dtype (master weights stay FP32)")
    p.add_argument("--remat-core", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--remat-policy",
        default="dots_saveable",
        choices=["full", "dots_saveable", "tail_loop", "none"],
        help="Core/exit activation checkpointing policy: 'dots_saveable' saves linear dots "
        "via dots_with_no_batch_dims_saveable while recomputing attention & elementwise ops; "
        "'tail_loop' keeps loops < --ckpt-from-loop unrematted and full-remats tail loops "
        "when R >= --ckpt-trigger-r (var-R R=2..8 memory safety on TPU v5e-8); "
        "'full' recomputes all ops; 'none' disables remat (overridden by --no-remat-core).",
    )
    p.add_argument(
        "--ckpt-trigger-r",
        type=int,
        default=4,
        help="Minimum loop count R to engage tail_loop remat (default 4).",
    )
    p.add_argument(
        "--ckpt-from-loop",
        type=int,
        default=3,
        help="First 0-indexed loop to remat under --remat-policy tail_loop (default 3).",
    )
    p.add_argument("--ce-chunk-size", type=int, default=1024)
    p.add_argument(
        "--ce-t-chunk",
        type=int,
        default=0,
        help="Sequence-axis t_chunk for CE (0 = auto: 256 on v5e, 512 on v6e, "
        "else ce_chunk_size // batch_size; auto-capped for B_local * E * V so "
        "the fp32 logits tile stays <= 768 MiB).",
    )
    p.add_argument(
        "--ce-backend",
        default="auto",
        choices=["auto", "concat_k", "pallas", "vblock", "concat_k_vblock"],
        help="Quad-RBF CE backend ('auto' selects Pallas vocab-outer when available, "
        "else pure-XLA vocab-blocked online-LSE ('vblock') on TPU for large vocabs; "
        "'vblock'/'concat_k_vblock' force the pure-XLA V-blocked path).",
    )
    p.add_argument(
        "--ce-v-block",
        type=int,
        default=0,
        help="Vocab block size for pure-XLA vblock CE (0 = auto, <=8192).",
    )
    p.add_argument("--deep-supervision", default="full", choices=["full", "stochastic", "final_only"])
    # offline Top-K KD scaffolding
    p.add_argument("--kd-shards", default="", help="Optional path/dir/glob of offline Top-K KD .zst shards")
    p.add_argument("--kd-alpha", type=float, default=0.7)
    p.add_argument("--kd-temperature", type=float, default=1.0)
    p.add_argument("--kd-kl-mode", default="forward", choices=["forward", "skew", "reverse", "jsd"])
    p.add_argument("--kd-skew-alpha", type=float, default=0.5)
    p.add_argument("--kd-tail-bucket", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-loops", type=int, default=0, help="0 => cfg.default_num_loops")
    p.add_argument(
        "--loop-curriculum",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Progressive loop curriculum: train with r=--loop-curriculum-start-loops for the "
            "first --loop-curriculum-switch-frac of steps, then r=--loop-curriculum-end-loops "
            "(default off for fresh runs; inherited from the checkpoint on resume; "
            "--no-loop-curriculum force-disables it). One XLA train step is compiled per "
            "phase loop count. The absolute switch step is persisted in checkpoints so "
            "lease resumes never reset the schedule."
        ),
    )
    p.add_argument(
        "--loop-curriculum-start-loops",
        type=int,
        default=0,
        help="r during the first curriculum phase (0 = saved value or default 2)",
    )
    p.add_argument(
        "--loop-curriculum-end-loops",
        type=int,
        default=0,
        help="r during the final curriculum phase (0 = saved value or cfg.default_num_loops)",
    )
    p.add_argument(
        "--loop-curriculum-switch-frac",
        type=float,
        default=0.0,
        help="Fraction of total steps after which r switches start->end (0 = saved value or 0.65)",
    )
    p.add_argument(
        "--loop-curriculum-switch-step",
        type=int,
        default=0,
        help="Absolute 1-based step of the r switch (0 = derive from switch-frac; persisted in checkpoints)",
    )
    p.add_argument("--shard-engram", action=argparse.BooleanOptionalAction, default=False,
                   help="FSDP-style row sharding of divisible Engram tables across the data mesh axis "
                        "(default off: replicated tables avoid a full-table all-gather per forward)")
    p.add_argument(
        "--use-splash-attn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Dispatch attention to Pallas SplashAttention (fused bwd kernel) instead of the "
        "XLA reference path that materializes [B, H, T, T] scores. Default: on for TPU "
        "backends, off elsewhere (--no-use-splash-attn force-disables).",
    )
    p.add_argument(
        "--splash-pad-head-dim",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Zero-pad head_dim up to a multiple of 128 lanes in SplashAttention "
        "(default True for Mosaic TPU safety; --no-splash-pad-head-dim tests unpadded head_dim=64).",
    )
    p.add_argument(
        "--attn-backend",
        default="auto",
        choices=["auto", "sdpa", "tiled_xla", "splash"],
        help="Attention backend: 'auto' keeps Splash when enabled, otherwise uses "
        "pure-XLA tiled causal GQA FlashAttention ('tiled_xla') on non-Splash TPU "
        "when T >= 512 and SDPA elsewhere; 'tiled_xla' forces the pure-XLA tiled path.",
    )
    p.add_argument(
        "--attn-block-q",
        type=int,
        default=0,
        help="Query tile size for tiled_xla attention (0 = auto: min(128, T)).",
    )
    p.add_argument(
        "--attn-block-kv",
        type=int,
        default=0,
        help="KV tile size for tiled_xla attention (0 = auto: min(128, T)).",
    )
    # logging / eval / checkpointing
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200, help="0 disables validation")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--ckpt-every", type=int, default=500, help="0 disables periodic checkpoints")
    p.add_argument("--max-wall-mins", type=float, default=510, help="Total Kaggle wall-clock budget in minutes including shutdown margin (0 disables)")
    p.add_argument(
        "--shutdown-budget-mins",
        type=float,
        default=20.0,
        help="Minutes subtracted from max-wall-mins and reserved for final save, .pt export, and upload drain",
    )
    p.add_argument(
        "--session-start-monotonic",
        type=float,
        default=0.0,
        help="Optional monotonic clock start timestamp inherited from outer runner (0 = now)",
    )
    p.add_argument("--resume", default="", help="'' | 'auto' | local path | http(s) URL")
    p.add_argument(
        "--allow-config-mismatch",
        action="store_true",
        help="Allow resuming from a checkpoint with structural ModelConfig differences",
    )
    p.add_argument("--backup-url", default="", help="HTTP PUT base URL for async checkpoint upload")
    p.add_argument("--backup-timeout", type=float, default=1800,
                   help="Per-file checkpoint upload timeout in seconds (>=1800 for 1 GB+ checkpoints)")
    p.add_argument("--backup-dir", default="", help="Optional local directory to mirror checkpoints")
    p.add_argument("--keep-last", type=int, default=1)
    p.add_argument("--export-pt", action=argparse.BooleanOptionalAction, default=True, help="Export PyTorch .pt checkpoints")
    p.add_argument(
        "--export-pt-on-final-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only export ckpt_latest.pt on a completed/final stop; intermediate "
        "wall-clock/signal leases skip the 10-15 min .pt export (stable-end and "
        "completed final still export .pt). --no-export-pt-on-final-only restores "
        "per-lease .pt export.",
    )
    p.add_argument("--export-unfused", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--canon-table-path", default="")
    p.add_argument(
        "--spelling-bee-table-path",
        default="",
        help="Optional prebuilt Spelling Bee UTF-8 byte table (.npz or .npy) for use_spelling_bee=True.",
    )
    p.add_argument("--allow-tokenizer-build", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--require-real-canon-table",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Abort instead of silently using the identity canonicalization fallback "
        "(P1-4). Default: abort on TPU backends, allow identity fallback on CPU/GPU.",
    )
    p.add_argument(
        "--max-nan-steps",
        type=int,
        default=10,
        help="Consecutive non-finite steps tolerated before aborting (0 aborts on first NaN)",
    )
    p.add_argument("--peak-tflops-per-chip", type=float, default=0.0, help="MFU denominator override (0 = auto-detect)")
    p.add_argument(
        "--eot-token-id",
        default="",
        help="Comma-separated EOT/document-boundary token id(s), e.g. '248046' or "
        "'248044,248046' (default '': keep the cfg value, 248044 for v4 ckpt compat). "
        "The first id stays the primary cfg.eot_token_id; all listed ids trigger the "
        "Engram/Conv document-boundary reset.",
    )
    p.add_argument(
        "--engram-chunk-rows",
        type=int,
        default=2,
        help="Row-chunk size for EngramCPUHasher.hash_batch (0 = single pass). "
        "Bit-exact vs off; measured 1.7-4.4x faster host hashing on CPU.",
    )
    p.add_argument(
        "--ckpt-writer-queue",
        type=int,
        default=1,
        help="Max in-flight background checkpoint saves before the loop blocks "
        "(backpressure bounds host RAM; same-URL uploads coalesce in the uploader)",
    )
    p.add_argument(
        "--xla-cache-tar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist/restore xla_cache.tar across ephemeral Kaggle leases "
        "(restore at startup before any compile; pack+upload at shutdown)",
    )
    p.add_argument(
        "--microbench-low-precision",
        action="store_true",
        help="Run the standalone bf16 vs e4m3fn/int8 matmul microbench and exit "
        "(gate for v6e low-precision matmul PRs: need >=1.6x bf16, zero HLO upcast)",
    )
    return p


# ---------------------------------------------------------------------------
# Main training driver
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    t_wall0 = (
        float(args.session_start_monotonic)
        if float(getattr(args, "session_start_monotonic", 0.0) or 0.0) > 0.0
        else time.monotonic()
    )
    if not (0.0 <= float(args.min_lr_ratio) <= 1.0):
        raise SystemExit(f"[train_tpu] FATAL: --min-lr-ratio must be in [0, 1], got {args.min_lr_ratio}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Persistent XLA compilation cache: Kaggle resumes otherwise pay a multi-minute
    # recompile per lease. Honors an explicit JAX_COMPILATION_CACHE_DIR if set.
    xla_cache_dir: Optional[Path] = None
    if not os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        xla_cache_dir = out_dir / "xla_compilation_cache"
        xla_cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(xla_cache_dir))
        if bool(getattr(args, "xla_cache_tar", True)):
            # Restore a previous lease's compiled executables BEFORE any compilation.
            restored = _restore_xla_cache(
                xla_cache_dir, out_dir, backup_dir=args.backup_dir, backup_url=args.backup_url
            )
            if restored:
                print(
                    f"[train_tpu] restored persistent XLA compilation cache from {restored}",
                    flush=True,
                )

    backend_name = str(jax.default_backend())
    # SplashAttention default: on for TPU backends (avoids materializing
    # [B, H, T, T] fp32 attention scores per layer), off elsewhere.
    use_splash_attn = (
        bool(args.use_splash_attn)
        if args.use_splash_attn is not None
        else (backend_name == "tpu")
    )
    attn_backend = str(getattr(args, "attn_backend", "auto") or "auto").lower()
    if attn_backend not in ("auto", "sdpa", "tiled_xla", "splash"):
        raise SystemExit(f"[train_tpu] FATAL: unknown --attn-backend {attn_backend!r}")
    if attn_backend == "splash":
        use_splash_attn = True
    elif attn_backend in ("sdpa", "tiled_xla"):
        if use_splash_attn:
            print(
                f"[train_tpu] --attn-backend {attn_backend} overrides "
                "--use-splash-attn (Pallas SplashAttention disabled).",
                flush=True,
            )
        use_splash_attn = False
    eff_ce_backend = str(args.ce_backend)
    eff_ce_v_block = int(getattr(args, "ce_v_block", 0) or 0) or None
    attn_block_q = int(getattr(args, "attn_block_q", 0) or 0) or None
    attn_block_kv = int(getattr(args, "attn_block_kv", 0) or 0) or None
    # P0-1 / live Kaggle libtpu guard: probe Pallas TPU lowering once before
    # building the jitted steps; stale libtpu (RuntimeError) or multi-device
    # Pallas rejection (NotImplementedError) falls back to Concat-K CE +
    # reference SDPA attention instead of killing the lease at compile time.
    _needs_pallas = (
        (eff_ce_backend == "pallas" or (eff_ce_backend == "auto" and backend_name == "tpu"))
        or (use_splash_attn and backend_name == "tpu")
    )
    if _needs_pallas:
        if not pallas_tpu_supported():
            if eff_ce_backend in ("auto", "pallas"):
                print(
                    "[train_tpu] warning: Pallas TPU lowering unavailable; "
                    "falling back ce-backend -> concat_k (P0-1/libtpu guard).",
                    flush=True,
                )
                eff_ce_backend = "concat_k"
            if use_splash_attn:
                print(
                    "[train_tpu] warning: Pallas TPU lowering unavailable; "
                    "disabling --use-splash-attn (auto attn backend falls back to "
                    "tiled_xla on TPU T>=512, else reference SDPA).",
                    flush=True,
                )
                use_splash_attn = False
                if attn_backend == "splash":
                    attn_backend = "auto"

    # Hard guard: torch/torch_xla must never be imported in the JAX training
    # process (they conflict with JAX over TPU host resources on Kaggle TPU VMs
    # and caused a silent SIGKILL). Fail loudly instead of crashing silently.
    for forbidden in ("torch", "torch_xla"):
        if forbidden in sys.modules:
            raise RuntimeError(
                f"[train_tpu] FATAL: {forbidden!r} is already imported in the JAX "
                "training process. torch/torch_xla conflict with JAX on TPU VMs. "
                "Run .pt exports via the isolated subprocess "
                "(python -m jax_pretrain.checkpoint --export-pt-from ...) instead."
            )

    # --- config -------------------------------------------------------------
    overrides = _parse_override_config(args.override_config)
    cfg = get_preset_config(args.config_variant, **overrides)
    _validate_tpu_supported_config(cfg)
    eot_ids = _apply_eot_token_override(cfg, str(getattr(args, "eot_token_id", "") or ""))
    if eot_ids:
        print(
            f"[train_tpu] --eot-token-id override: primary={eot_ids[0]} set={list(eot_ids)} "
            "(document-boundary reset fires on every listed id)",
            flush=True,
        )
    if args.seq_len > int(cfg.max_seq_len):
        print(
            f"[train_tpu] warning: --seq-len {args.seq_len} > cfg.max_seq_len {cfg.max_seq_len}",
            flush=True,
        )
    num_loops = args.num_loops if args.num_loops > 0 else None
    compute_dtype = jnp.bfloat16 if args.dtype == "bf16" else jnp.float32

    n_dev = jax.device_count()
    if args.batch_size % n_dev != 0:
        raise SystemExit(
            f"--batch-size {args.batch_size} must be divisible by jax.device_count()={n_dev}"
        )
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be >= 1")

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    if args.max_steps > 0:
        total_steps = int(args.max_steps)
    else:
        total_steps = max(1, math.ceil(args.max_tokens / tokens_per_step))
    warmup_steps = int(round(total_steps * args.warmup_frac))
    decay_steps = int(round(total_steps * args.decay_frac))
    decay_start = get_decay_start_step(total_steps, warmup_steps, decay_steps)

    kinds = sorted({str(getattr(d, "device_kind", type(d).__name__)) for d in jax.devices()})
    print(
        f"[train_tpu] jax={jax.__version__} backend={jax.default_backend()} "
        f"devices={n_dev} kinds={kinds}",
        flush=True,
    )
    if bool(getattr(args, "microbench_low_precision", False)):
        print("[train_tpu] standalone low-precision matmul microbench (bf16/e4m3fn/int8):", flush=True)
        print(json.dumps(microbench_low_precision_matmul(), indent=2), flush=True)
        return 0
    print(
        f"[train_tpu] variant={args.config_variant} total_steps={total_steps} "
        f"warmup={warmup_steps} decay={decay_steps} decay_start={decay_start} "
        f"tokens/step={tokens_per_step:,} dtype={args.dtype} grad_accum={args.grad_accum}",
        flush=True,
    )

    # --- params / resume (load resume checkpoint BEFORE building data loader so
    #     restored canon_table is used for EngramCPUHasher & eval batches) ------
    rng_key = jax.random.PRNGKey(args.seed)
    start_step = 0
    tokens_seen = 0
    saved_opt_state = None
    saved_data_state = None
    saved_lc_spec: Optional[dict[str, Any]] = None
    saved_skipped_nan = 0
    resumed_val_ppl: Optional[float] = None
    resumed_best_val_ppl: Optional[float] = None
    canon_table = None
    sb_byte_ids_np: Optional[np.ndarray] = None
    sb_byte_mask_np: Optional[np.ndarray] = None
    hadasmooth_folded = False

    resume_spec = args.resume.strip()
    is_auto_resume = resume_spec.lower() == "auto"
    ckpt_path: Optional[Path] = None

    def _quarantine_failed_resume_path(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            if (
                path.exists()
                and path.name.startswith("ckpt")
                and not path.name.endswith(".quarantine")
            ):
                dst = path.with_name(path.name + ".quarantine")
                os.replace(path, dst)
                print(
                    f"[train_tpu] quarantined unreadable checkpoint: {path.name} -> {dst.name}",
                    flush=True,
                )
        except OSError:
            pass

    if resume_spec:
        try:
            ckpt_path = ckpt.download_checkpoint(
                resume_spec, out_dir, backup_url=args.backup_url or None
            )
        except FileNotFoundError:
            if not is_auto_resume:
                raise
            ckpt_path = None
        except (ValueError, tarfile.TarError, ckpt.RemoteCheckpointError) as err:
            # P1-21/P1-5: a truncated/corrupt remote checkpoint must not kill
            # `--resume auto` before step 1; quarantine bad local artifacts,
            # warn, and fall back to a fresh start.
            if not is_auto_resume:
                raise
            print(
                f"[train_tpu] warning: --resume auto found an unreadable checkpoint ({err}); "
                "quarantining bad local artifacts and starting fresh.",
                flush=True,
            )
            try:
                quarantined = ckpt.quarantine_unreadable_checkpoints(out_dir)
                if quarantined:
                    print(
                        f"[train_tpu] quarantined unreadable checkpoint(s): "
                        f"{[p.name for p in quarantined]}",
                        flush=True,
                    )
            except Exception as qerr:
                print(f"[train_tpu] warning: quarantine scan failed: {qerr}", flush=True)
            ckpt_path = None
        except (OSError, zipfile.BadZipFile, _SafetensorError) as err:
            # P1-5: corrupt local payloads (BadZipFile from a truncated
            # opt_state.npz, SafetensorError from a bit-flipped params file,
            # FileNotFoundError from a partial extraction) must be quarantined
            # and retried/fallback under --resume auto instead of killing step 1.
            if not is_auto_resume:
                raise
            print(
                f"[train_tpu] warning: --resume auto found an unreadable checkpoint ({err}); "
                "quarantining bad local artifacts and starting fresh.",
                flush=True,
            )
            try:
                quarantined = ckpt.quarantine_unreadable_checkpoints(out_dir)
                if quarantined:
                    print(
                        f"[train_tpu] quarantined unreadable checkpoint(s): "
                        f"{[p.name for p in quarantined]}",
                        flush=True,
                    )
            except Exception as qerr:
                print(f"[train_tpu] warning: quarantine scan failed: {qerr}", flush=True)
            ckpt_path = None
        if ckpt_path is None and is_auto_resume:
            print(
                "[train_tpu] --resume auto: no checkpoint found locally or remotely; starting fresh.",
                flush=True,
            )

    state: Optional[dict[str, Any]] = None
    if ckpt_path is not None:
        expected_param_shapes = jax.eval_shape(
            lambda k: init_params(cfg, k), jax.random.PRNGKey(0)
        )
        try:
            # P1-5: the load is inside the same error boundary as the download --
            # a truncated/corrupt tar raises tarfile.ReadError (a TarError, not a
            # ValueError), which previously escaped and killed `--resume auto`.
            state = ckpt.load_jax_checkpoint(
                ckpt_path, reference_params=expected_param_shapes
            )
        except (ValueError, tarfile.TarError, ckpt.RemoteCheckpointError) as err:
            if not is_auto_resume:
                raise
            print(
                f"[train_tpu] warning: --resume auto checkpoint failed to load ({err}); "
                "quarantining bad local artifacts and starting fresh.",
                flush=True,
            )
            try:
                quarantined = ckpt.quarantine_unreadable_checkpoints(out_dir)
                if quarantined:
                    print(
                        f"[train_tpu] quarantined unreadable checkpoint(s): "
                        f"{[p.name for p in quarantined]}",
                        flush=True,
                    )
            except Exception as qerr:
                print(f"[train_tpu] warning: quarantine scan failed: {qerr}", flush=True)
            _quarantine_failed_resume_path(ckpt_path)
            ckpt_path = None
            state = None
        except (OSError, zipfile.BadZipFile, _SafetensorError) as err:
            if not is_auto_resume:
                raise
            print(
                f"[train_tpu] warning: --resume auto checkpoint failed to load ({err}); "
                "quarantining bad local artifacts and starting fresh.",
                flush=True,
            )
            try:
                quarantined = ckpt.quarantine_unreadable_checkpoints(out_dir)
                if quarantined:
                    print(
                        f"[train_tpu] quarantined unreadable checkpoint(s): "
                        f"{[p.name for p in quarantined]}",
                        flush=True,
                    )
            except Exception as qerr:
                print(f"[train_tpu] warning: quarantine scan failed: {qerr}", flush=True)
            _quarantine_failed_resume_path(ckpt_path)
            ckpt_path = None
            state = None

    if state is not None:
        params = state["params"]
        saved_cfg = state.get("config")
        # P1-20: restore the checkpoint's eot_token_ids BEFORE the structural
        # mismatch check when --eot-token-id was not explicitly overridden --
        # eot_token_id is a structural key, so the old order raised a mismatch
        # (ckpt=248046 != current=248044) before the restore ever ran.
        if not eot_ids:
            saved_eot = (state.get("meta") or {}).get("extra", {}).get("eot_token_ids")
            if saved_eot:
                eot_ids = _apply_eot_token_override(
                    cfg, ",".join(str(int(t)) for t in saved_eot)
                )
                print(
                    f"[train_tpu] restored eot_token_ids={list(eot_ids)} from checkpoint meta",
                    flush=True,
                )
        if isinstance(saved_cfg, dict):
            cur_cfg_dict = cfg.to_dict()
            if saved_cfg != cur_cfg_dict:
                mismatches = _structural_config_mismatches(saved_cfg, cur_cfg_dict)
                if mismatches and not args.allow_config_mismatch:
                    raise ValueError(
                        "[train_tpu] Checkpoint config structurally mismatches current "
                        f"config ({'; '.join(mismatches)}). "
                        "Pass --allow-config-mismatch to override."
                    )
                print(
                    "[train_tpu] warning: checkpoint config differs from the current "
                    "--config-variant/--override-config; continuing with the current config",
                    flush=True,
                )
        ckpt.validate_param_shapes(params, expected_param_shapes)
        saved_opt_state = state.get("opt_state")
        if state.get("rng_key") is not None:
            rng_key = state["rng_key"]
        start_step = int(state.get("step") or 0)
        tokens_seen = int(state.get("tokens_seen") or 0)
        saved_data_state = state.get("data_state")
        saved_lc_spec = (state.get("meta") or {}).get("extra", {}).get("loop_curriculum")
        saved_skipped_nan = int(
            (state.get("meta") or {}).get("extra", {}).get("skipped_nan_steps") or 0
        )
        if state.get("val_ppl") is not None:
            resumed_val_ppl = float(state["val_ppl"])
        if state.get("best_val_ppl") is not None:
            resumed_best_val_ppl = float(state["best_val_ppl"])
        if cfg.use_engram and state.get("canon_table") is not None:
            canon_table = np.asarray(state["canon_table"], dtype=np.int64)
            print(
                f"[train_tpu] restored canon_table from checkpoint (shape={canon_table.shape})",
                flush=True,
            )
        if state.get("sb_byte_ids") is not None and state.get("sb_byte_mask") is not None:
            sb_byte_ids_np = np.asarray(state["sb_byte_ids"], dtype=np.uint8)
            sb_byte_mask_np = np.asarray(state["sb_byte_mask"], dtype=np.bool_)
        hadasmooth_folded = bool(state.get("hadasmooth_folded", False))
        print(
            f"[train_tpu] resumed from {ckpt_path} at step {start_step} "
            f"(tokens_seen={tokens_seen:,})",
            flush=True,
        )
    else:
        _t_phase = time.monotonic()
        rng_key, init_key = jax.random.split(rng_key)
        params = init_params(cfg, init_key)
        _log_phase("params init", _t_phase, t_wall0)

    # Progressive loop curriculum (r=start -> r=end). The resolved spec --
    # including the absolute switch step -- is persisted in every checkpoint, so
    # resuming across leases (even with a different --max-tokens) never resets
    # the schedule. num_loops is a static XLA closure, so one train/eval step is
    # compiled per phase loop count (see the compiled-steps section below).
    lc_spec = resolve_loop_curriculum(
        cfg,
        total_steps,
        enabled=getattr(args, "loop_curriculum", None),
        start_loops=int(getattr(args, "loop_curriculum_start_loops", 0) or 0),
        end_loops=int(getattr(args, "loop_curriculum_end_loops", 0) or 0),
        switch_frac=float(getattr(args, "loop_curriculum_switch_frac", 0.0) or 0.0),
        switch_step=int(getattr(args, "loop_curriculum_switch_step", 0) or 0),
        saved_spec=saved_lc_spec,
        decay_start=decay_start,
    )
    if lc_spec is not None:
        print(
            f"[train_tpu] loop-curriculum enabled: r={lc_spec['start_loops']} for steps "
            f"1..{lc_spec['switch_step']} then r={lc_spec['end_loops']} for steps "
            f"{lc_spec['switch_step'] + 1}..{total_steps} "
            f"(switch_frac={lc_spec['switch_frac']})",
            flush=True,
        )

    param_counts = count_parameters(params)
    print(f"[train_tpu] params: {param_counts}", flush=True)

    # --- data ---------------------------------------------------------------
    if cfg.use_engram:
        if canon_table is None:
            _t_phase = time.monotonic()
            canon_table = load_or_build_canon_table(
                cfg, args.canon_table_path or None, args.allow_tokenizer_build
            )
            _log_phase("canon table", _t_phase, t_wall0)
        is_identity = bool(
            canon_table.shape == (cfg.vocab_size,)
            and np.array_equal(
                canon_table, np.arange(1, cfg.vocab_size + 1, dtype=np.int64)
            )
        )
        n_unique_canon = int(np.unique(canon_table).size)
        canon_kind = "IDENTITY fallback" if is_identity else "REAL canonicalization"
        _require_real_canon = getattr(args, "require_real_canon_table", None)
        if _require_real_canon is None:
            _require_real_canon = backend_name == "tpu"
        if is_identity and bool(_require_real_canon):
            raise RuntimeError(
                "[train_tpu] FATAL: real canonicalization required on TPU but Engram "
                "canon_table is the IDENTITY fallback (NFKC/lower/strip folding "
                "disabled -> Engram v4 parity drift). Pass --canon-table-path or "
                "ensure tokenizer/cache is available."
            )
        print(
            f"[train_tpu] engram canon_table: {canon_kind} "
            f"(shape={canon_table.shape}, unique_ids={n_unique_canon:,})",
            flush=True,
        )

    if bool(getattr(cfg, "use_spelling_bee", False)):
        if sb_byte_ids_np is None or sb_byte_mask_np is None:
            _t_phase = time.monotonic()
            sb_byte_ids_np, sb_byte_mask_np = load_or_build_spelling_bee_table(
                cfg,
                getattr(args, "spelling_bee_table_path", "") or None,
                allow_tokenizer_build=bool(getattr(args, "allow_tokenizer_build", False)),
            )
            _log_phase("spelling bee table", _t_phase, t_wall0)
        print(
            f"[train_tpu] spelling_bee byte table ready "
            f"(shape={sb_byte_ids_np.shape}, active_tokens={int(np.any(sb_byte_mask_np, axis=1).sum()):,})",
            flush=True,
        )

    want_eval = args.eval_every > 0 and args.eval_batches > 0
    kd_shards_spec = str(getattr(args, "kd_shards", "") or "").strip()
    if kd_shards_spec:
        stream = OfflineTopKKDShardStream(
            kd_shards_spec,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
    elif args.synthetic:
        stream = SyntheticTokenStream(cfg.vocab_size, args.seq_len, args.batch_size, seed=args.seed)
    else:
        if not args.data_path:
            raise SystemExit("--data-path is required unless --synthetic or --kd-shards is set")
        stream = StreamingShardStream(
            args.data_path,
            args.seq_len,
            args.batch_size,
            seed=args.seed,
            val_batches=args.eval_batches if want_eval else 0,
            source_weights=args.source_weights or None,
            vocab_size=cfg.vocab_size,
        )
    if saved_data_state is not None:
        stream.load_state_dict(saved_data_state)

    eff_remat_policy = "none" if (not args.remat_core) else resolve_remat_policy(
        remat_core=args.remat_core, remat_policy=args.remat_policy
    )
    batch_local = max(1, int(args.batch_size) // max(1, int(n_dev)))
    r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
    if lc_spec is not None:
        r_max_ce = max(int(lc_spec["start_loops"]), int(lc_spec["end_loops"]))
    else:
        r_max_ce = int(num_loops if num_loops is not None else cfg.default_num_loops)
    ce_n_exits = _resolve_ce_n_exits(args.deep_supervision, r_max_ce, r_min_sup)
    raw_t_chunk = (
        int(args.ce_t_chunk)
        if int(getattr(args, "ce_t_chunk", 0) or 0) > 0
        else default_ce_t_chunk(
            args.seq_len,
            batch_local=batch_local,
            n_exits=ce_n_exits,
            vocab_size=cfg.vocab_size,
        )
    )
    eff_ce_t_chunk = (
        _cap_t_chunk_for_logit_budget(
            raw_t_chunk, batch_local, ce_n_exits, cfg.vocab_size
        )
        if raw_t_chunk > 0
        else 0
    )

    loader = None
    uploader = None
    metrics_file = None
    save_writer: Optional[_BoundedAsyncWriter] = None

    def _join_saves() -> None:
        if save_writer is not None:
            save_writer.join()  # propagates worker exceptions here

    step = start_step
    stop_reason = "completed"
    train_deadline, hard_deadline = _compute_wall_clock_deadlines(
        t_wall0, args.max_wall_mins, args.shutdown_budget_mins
    )
    try:
        # Build sharding BEFORE PrefetchingDataLoader so the background H2D thread
        # double-buffers sharded JAX arrays asynchronously onto devices.
        _t_phase = time.monotonic()
        sharding = _Sharding(params, args.shard_engram)
        loader_sharding = sharding.data if args.grad_accum == 1 else sharding.micro
        engram_chunk_rows = int(getattr(args, "engram_chunk_rows", 0) or 0) or None
        loader = PrefetchingDataLoader(
            stream,
            cfg=cfg,
            use_engram=bool(cfg.use_engram),
            canon_table=canon_table,
            engram_chunk_rows=engram_chunk_rows,
            # Prefetch depth must cover the whole grad-accum scan (default 4 < 8
            # stalled the TPU on host hashing every step); floor at 16 batches.
            prefetch_batches=max(int(args.prefetch_batches), 16, int(args.grad_accum) * 2),
            num_workers=args.num_workers,
            device_sharding=loader_sharding,
            grad_accum=args.grad_accum,
        )
        _log_phase("data loader init", _t_phase, t_wall0)

        # --- optimizer ----------------------------------------------------------
        _t_phase = time.monotonic()
        lr_schedule_fn = make_lr_schedule(
            args.lr_schedule,
            total_steps,
            warmup_steps,
            decay_steps,
            args.min_lr_ratio,
            args.wsd_decay_shape,
        )
        tx, _param_labels = build_optimizer(
            cfg,
            params,
            optimizer_name=args.optimizer,
            lr=args.lr,
            muon_lr=args.muon_lr,
            weight_decay=args.weight_decay,
            muon_weight_decay=args.muon_wd,
            engram_lr_mult=args.engram_lr_mult,
            engram_weight_decay=args.engram_wd,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
            muon_momentum=args.muon_momentum,
            ns_steps=args.ns_steps,
            grad_clip_norm=args.grad_clip,
            lr_schedule_fn=lr_schedule_fn,
            engram_lazy_lion=bool(getattr(args, "engram_lazy_lion", False)),
            engram_beta2=float(getattr(args, "engram_beta2", 0.99)),
        )
        if saved_opt_state is not None:
            expected_opt_shapes = jax.eval_shape(tx.init, params)
            opt_state = ckpt.align_pytree_scalar_shapes(saved_opt_state, expected_opt_shapes)
        else:
            opt_state = tx.init(params)
        _log_phase("optimizer init", _t_phase, t_wall0)

        # --- sharding placement -------------------------------------------------
        _t_phase = time.monotonic()
        if sharding.sharded_param_names:
            print(
                f"[train_tpu] --shard-engram: row-sharding {sharding.sharded_param_names} "
                f"(+ matching optimizer state) across {sharding.n_dev} devices",
                flush=True,
            )
        elif args.shard_engram:
            print(
                "[train_tpu] --shard-engram requested but no Engram table row count is "
                f"divisible by {sharding.n_dev} devices; all params stay replicated",
                flush=True,
            )
        params = sharding.put_params(params)
        opt_sharding_tree = sharding.opt_state_sharding(opt_state)
        opt_state = sharding.put_opt_state(opt_state, opt_sharding_tree)
        rng_key = jax.device_put(rng_key, sharding.replicated)
        sb_byte_ids_dev = (
            jax.device_put(jnp.asarray(sb_byte_ids_np, dtype=jnp.uint8), sharding.replicated)
            if sb_byte_ids_np is not None
            else None
        )
        sb_byte_mask_dev = (
            jax.device_put(jnp.asarray(sb_byte_mask_np, dtype=jnp.bool_), sharding.replicated)
            if sb_byte_mask_np is not None
            else None
        )
        _log_phase("sharding", _t_phase, t_wall0)

        # --- compiled steps -----------------------------------------------------
        # num_loops is a static XLA closure, so with an active loop curriculum we
        # compile one train/eval step per phase loop count and switch between them
        # at the persisted absolute switch step (XLA compiles lazily on first use).
        if lc_spec is not None:
            r_values: list[Optional[int]] = sorted(
                {int(lc_spec["start_loops"]), int(lc_spec["end_loops"])}
            )
        else:
            r_values = [num_loops]
        train_steps = {
            r: _make_train_step(
                cfg,
                tx,
                grad_accum=args.grad_accum,
                compute_dtype=compute_dtype,
                remat_core=args.remat_core,
                remat_policy=eff_remat_policy,
                remat_trigger_r=int(getattr(args, "ckpt_trigger_r", 4)),
                remat_from_loop=int(getattr(args, "ckpt_from_loop", 3)),
                deep_supervision=args.deep_supervision,
                ce_chunk_size=args.ce_chunk_size,
                ce_t_chunk=eff_ce_t_chunk or None,
                ce_backend=eff_ce_backend,
                ce_v_block_size=eff_ce_v_block,
                num_loops=r,
                sharding=sharding,
                opt_sharding_tree=opt_sharding_tree,
                use_splash_attn=use_splash_attn,
                splash_pad_head_dim=bool(args.splash_pad_head_dim),
                attn_backend=attn_backend,
                attn_block_q=attn_block_q,
                attn_block_kv=attn_block_kv,
                batch_local=batch_local,
                kd_temperature=float(args.kd_temperature),
                kd_alpha=float(args.kd_alpha),
                kd_tail_bucket=bool(args.kd_tail_bucket),
                kd_kl_mode=str(args.kd_kl_mode),
                kd_skew_alpha=float(args.kd_skew_alpha),
                sb_byte_ids=sb_byte_ids_dev,
                sb_byte_mask=sb_byte_mask_dev,
                hadasmooth_folded=hadasmooth_folded,
            )
            for r in r_values
        }
        eval_steps = (
            {
                r: _make_eval_step(
                    cfg,
                    compute_dtype=compute_dtype,
                    ce_chunk_size=args.ce_chunk_size,
                    ce_t_chunk=eff_ce_t_chunk or None,
                    ce_backend=eff_ce_backend,
                    ce_v_block_size=eff_ce_v_block,
                    num_loops=r,
                    sharding=sharding,
                    use_splash_attn=use_splash_attn,
                    splash_pad_head_dim=bool(args.splash_pad_head_dim),
                    attn_backend=attn_backend,
                    attn_block_q=attn_block_q,
                    attn_block_kv=attn_block_kv,
                    batch_local=batch_local,
                    sb_byte_ids=sb_byte_ids_dev,
                    sb_byte_mask=sb_byte_mask_dev,
                    hadasmooth_folded=hadasmooth_folded,
                )
                for r in r_values
            }
            if want_eval
            else {}
        )

        # --- eval batches (held on device) ---------------------------------------
        eval_batches: list[dict[str, jax.Array]] = []
        if eval_steps:
            raw: list[tuple[np.ndarray, np.ndarray]] = []
            if getattr(stream, "val_data", None):
                raw = list(stream.val_data[: args.eval_batches])
            else:
                eval_stream = SyntheticTokenStream(
                    cfg.vocab_size, args.seq_len, args.batch_size, seed=args.seed + 1
                )
                raw = [eval_stream.next_batch() for _ in range(args.eval_batches)]
            hasher = EngramCPUHasher(cfg, canon_table=canon_table) if cfg.use_engram else None
            for x, y in raw:
                fields = {
                    "input_ids": np.ascontiguousarray(x, dtype=np.int32),
                    "target_ids": np.ascontiguousarray(y, dtype=np.int32),
                }
                if hasher is not None:
                    eb = hasher.hash_batch(fields["input_ids"], chunk_rows=engram_chunk_rows)
                    if eb.indices is not None:
                        fields["engram_indices"] = eb.indices
                    if eb.signs is not None:
                        fields["engram_signs"] = eb.signs
                    if eb.c0 is not None:
                        fields["engram_c0"] = eb.c0
                eval_batches.append(
                    {k: jax.device_put(v, sharding.data) for k, v in fields.items()}
                )

        # --- batch fetch ----------------------------------------------------------
        # PrefetchingDataLoader already stacks grad_accum groups and asynchronously
        # device_puts sharded JAX arrays onto devices in its 2-slot double buffer.
        def fetch_step_batch(step_1based: int, active_r: Optional[int]) -> dict[str, jax.Array]:
            b = loader.next_batch()
            fields: dict[str, jax.Array] = {}
            for f in _BATCH_FIELDS:
                val = getattr(b, f, None)
                if val is not None:
                    fields[f] = val
            if args.deep_supervision == "stochastic" and cfg.is_looped:
                eff_r = int(active_r) if active_r is not None else int(cfg.default_num_loops)
                r_min = max(0, int(getattr(cfg, "r_min_sup", 0)))
                base_micro = (step_1based - 1) * args.grad_accum
                if args.grad_accum == 1:
                    aux_val = stochastic_aux_exit(base_micro, eff_r, r_min)
                    fields["aux_exit"] = jax.device_put(jnp.int32(aux_val), sharding.replicated)
                else:
                    aux_vals = np.array(
                        [stochastic_aux_exit(base_micro + m, eff_r, r_min) for m in range(args.grad_accum)],
                        dtype=np.int32,
                    )
                    fields["aux_exit"] = jax.device_put(aux_vals, sharding.replicated)
            return fields

        # --- checkpointing helpers ------------------------------------------------
        uploader = ckpt.AsyncCheckpointUploader(upload_timeout=args.backup_timeout) if args.backup_url else None

        def _upload(local_path: Path, remote_name: str) -> None:
            if uploader is not None and args.backup_url:
                uploader.submit(local_path, ckpt._join_url_path(args.backup_url, remote_name))  # P2-49

        def _link_or_copy(src: Path, dst: Path) -> None:
            # P2-30: host-tagged tmp name so multi-host pods do not collide.
            tmp = dst.with_name(f"{dst.name}.{_host_tag()}.tmp")
            try:
                try:
                    os.link(src, tmp)
                except OSError:
                    shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

        def _data_state() -> Any:
            try:
                return loader.state_dict()
            except Exception:
                return None

        def _host_params() -> dict[str, np.ndarray]:
            # ONE batched device_get for the whole param dict (was per-leaf blocking).
            return {k: np.asarray(v) for k, v in _to_host_numpy_tree(params).items()}

        def _host_opt_state() -> Any:
            return _to_host_numpy_tree(opt_state)

        # Background checkpoint writer: host payloads are snapshotted on the calling
        # thread (one batched device_get), then the tar write + link + upload +
        # rotation run on a single worker thread so multi-GB checkpoint IO overlaps
        # subsequent training steps instead of blocking the loop. The queue is
        # BOUNDED (--ckpt-writer-queue): when full, submit blocks until the oldest
        # save drains, so multi-GB host snapshots never pile up in RAM. A single
        # worker keeps saves ordered; synchronous saves join pending work first.
        save_writer = _BoundedAsyncWriter(
            max_pending=int(getattr(args, "ckpt_writer_queue", 1) or 1)
        )

        def save_resume_checkpoint(
            step: int,
            tokens: int,
            val_ppl,
            best_val_ppl,
            *,
            data_state: Any = None,
            background: bool = False,
        ) -> Optional[Path]:
            tar_path = out_dir / f"ckpt_step_{step}.tar"
            # Snapshot everything the save needs NOW: rng_key is rebound every step,
            # so a background closure must not read the live variable later.
            host_params = _host_params()
            host_opt = _host_opt_state()
            host_rng = _to_host_numpy(rng_key)
            host_data_state = _data_state() if data_state is None else data_state
            host_skipped_nan = int(skipped_nan_steps)

            def _do_save() -> Path:
                ckpt.save_jax_checkpoint(
                    tar_path,
                    host_params,
                    host_opt,
                    cfg,
                    step=step,
                    tokens_seen=tokens,
                    val_ppl=val_ppl,
                    best_val_ppl=best_val_ppl,
                    rng_key=host_rng,
                    data_state=host_data_state,
                    param_counts=param_counts,
                    canon_table=canon_table,
                    sb_byte_ids=sb_byte_ids_np,
                    sb_byte_mask=sb_byte_mask_np,
                    hadasmooth_folded=hadasmooth_folded,
                    export_pt=False,
                    extra_meta={
                        "loop_curriculum": lc_spec,
                        "eot_token_ids": list(eot_ids) if eot_ids else None,
                        "skipped_nan_steps": host_skipped_nan,
                    },
                )
                _link_or_copy(tar_path, out_dir / "ckpt_latest_jax.tar")
                _upload(tar_path, "ckpt_latest_jax.tar")
                if args.backup_dir:
                    ckpt.backup_checkpoint(tar_path, backup_dir=args.backup_dir)
                protected = uploader.pending_paths() if uploader is not None else None
                ckpt.cleanup_old_checkpoints(
                    out_dir, keep_last=args.keep_last, protected_paths=protected
                )
                return tar_path

            if background:
                assert save_writer is not None
                save_writer.submit(_do_save)  # bounded: blocks when the queue is full
                return None
            _join_saves()
            return _do_save()

        def export_pt_file(
            path: Path,
            step: int,
            tokens: int,
            val_ppl,
            best_val_ppl,
            *,
            timeout: float = 600.0,
        ) -> bool:
            """Export a .pt via an isolated subprocess so torch never enters this process.

            torch/torch_xla conflicts with JAX over TPU host resources on Kaggle
            TPU VMs (this caused the silent t=645s SIGKILL on the v5e-8 run).
            We write a params-only JAX checkpoint to a temp dir, run
            ``python -m jax_pretrain.checkpoint --export-pt-from ...`` as a
            subprocess, then clean up.
            """
            import subprocess
            import tempfile

            tmp_dir = Path(tempfile.mkdtemp(prefix="pt_export_"))
            try:
                ckpt.save_jax_checkpoint(
                    tmp_dir,
                    _host_params(),
                    None,
                    cfg,
                    step=step,
                    tokens_seen=tokens,
                    val_ppl=val_ppl,
                    best_val_ppl=best_val_ppl,
                    param_counts=param_counts,
                    canon_table=canon_table,
                    sb_byte_ids=sb_byte_ids_np,
                    sb_byte_mask=sb_byte_mask_np,
                    hadasmooth_folded=hadasmooth_folded,
                    export_pt=False,
                )
                cmd = [
                    sys.executable,
                    "-m",
                    "jax_pretrain.checkpoint",
                    "--export-pt-from",
                    str(tmp_dir),
                    "--out",
                    str(path),
                    "--dtype",
                    "fp32",
                ]
                if args.export_unfused:
                    cmd.append("--unfused")
                proc = subprocess.run(
                    cmd,
                    cwd=str(_REPO_ROOT),
                    # P1-2: isolate the export child from the TPU owned by the
                    # trainer (never initialize/lock the TPU or share its compile
                    # cache in the second process).
                    env={
                        **os.environ,
                        "JAX_PLATFORMS": "cpu",
                        "JAX_PLATFORM_NAME": "cpu",
                        "JAX_COMPILATION_CACHE_DIR": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, float(timeout)),
                )
                if proc.returncode != 0:
                    print(
                        f"[train_tpu] warning: .pt export subprocess failed rc={proc.returncode}: "
                        f"{proc.stderr[-500:]}",
                        flush=True,
                    )
                    return False
                return True
            except Exception as exc:
                print(
                    f"[train_tpu] warning: failed to export {path.name}: {exc}", flush=True
                )
                return False
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        def save_stable_end(
            step: int, tokens: int, val_ppl, best_val_ppl, *, data_state: Any = None
        ) -> None:
            saved: list[str] = []
            if args.export_pt:
                pt_path = out_dir / "ckpt_stable_end.pt"
                # P2-8: clamp synchronous stable-end export to the remaining
                # hard wall budget just like the final export.
                stable_pt_timeout = 600.0
                if hard_deadline is not None:
                    stable_pt_timeout = min(
                        600.0, hard_deadline - time.monotonic() - 120.0
                    )
                if stable_pt_timeout < 30.0:
                    print(
                        "[train_tpu] warning: skipping stable-end .pt export to preserve "
                        "remaining wall-clock margin for checkpoint upload drain",
                        flush=True,
                    )
                elif export_pt_file(
                    pt_path,
                    step,
                    tokens,
                    val_ppl,
                    best_val_ppl,
                    timeout=stable_pt_timeout,
                ):
                    _upload(pt_path, "ckpt_stable_end.pt")
                    saved.append(pt_path.name)
            if not saved or args.backup_url:
                tar_path = out_dir / "ckpt_stable_end_jax.tar"
                ckpt.save_jax_checkpoint(
                    tar_path,
                    _host_params(),
                    _host_opt_state(),
                    cfg,
                    step=step,
                    tokens_seen=tokens,
                    val_ppl=val_ppl,
                    best_val_ppl=best_val_ppl,
                    rng_key=rng_key,
                    data_state=_data_state() if data_state is None else data_state,
                    param_counts=param_counts,
                    canon_table=canon_table,
                    sb_byte_ids=sb_byte_ids_np,
                    sb_byte_mask=sb_byte_mask_np,
                    hadasmooth_folded=hadasmooth_folded,
                    export_pt=False,
                    extra_meta={
                        "loop_curriculum": lc_spec,
                        "eot_token_ids": list(eot_ids) if eot_ids else None,
                        "skipped_nan_steps": int(skipped_nan_steps),
                    },
                )
                _upload(tar_path, "ckpt_stable_end_jax.tar")
                saved.append(tar_path.name)
            print(
                f"[train_tpu] WSD stable-end reached at step {step}/{total_steps}; "
                f"saved {saved} (pre-decay Stage 2 branch point)",
                flush=True,
            )

        # --- metrics ---------------------------------------------------------------
        # Truncate stale metrics.jsonl on a fresh non-resumed run so crash re-runs
        # never mix old and new attempt records; append only when resuming.
        metrics_mode = "a" if ckpt_path is not None else "w"
        metrics_file = open(out_dir / "metrics.jsonl", metrics_mode, buffering=1)
        # Per-phase FLOPs estimate (MFU depends on the active loop count and seq_len).
        flops_per_token = {
            r: _estimate_flops_per_token(
                cfg, params, r, args.deep_supervision, seq_len=args.seq_len
            )
            for r in r_values
        }
        peak_tflops = (
            args.peak_tflops_per_chip
            if args.peak_tflops_per_chip > 0
            else _detect_peak_tflops_per_chip(args.dtype)
        )
        hbm_peak = 0
        last_val_ppl: Optional[float] = resumed_val_ppl
        best_val_ppl: Optional[float] = resumed_best_val_ppl

        def log_step(step, tokens, loss, final_loss, grad_norm, dt, lr_mult, r) -> None:
            nonlocal hbm_peak
            tok_s = tokens_per_step / dt if dt > 0 else 0.0
            mfu = None
            if peak_tflops and dt > 0:
                mfu = (flops_per_token[r] * tokens_per_step / dt) / (peak_tflops * sharding.n_dev)
            hbm = _hbm_used_bytes()
            if hbm is not None:
                hbm_peak = max(hbm_peak, hbm)
            elapsed_mins = (time.monotonic() - t_wall0) / 60.0
            rec = {
                "step": step,
                "tokens_seen": tokens,
                "loss": loss,
                "final_loss": final_loss,
                "lr": args.lr * lr_mult,
                "muon_lr": args.muon_lr * lr_mult,
                "grad_norm": grad_norm,
                "tok_per_s": tok_s,
                "step_ms": dt * 1000.0,
                "mfu": mfu,
                "hbm_used_mb": (hbm / 2**20) if hbm is not None else None,
                "hbm_peak_mb": (hbm_peak / 2**20) if hbm_peak else None,
                "wall_mins": elapsed_mins,
            }
            if lc_spec is not None:
                rec["num_loops"] = r
            metrics_file.write(json.dumps(rec) + "\n")
            mfu_s = f"{mfu:.3f}" if mfu is not None else "n/a"
            hbm_s = f"{hbm / 2**30:.2f}GiB" if hbm is not None else "n/a"
            r_s = f" r={r}" if lc_spec is not None else ""
            print(
                f"[step {step}/{total_steps}] loss={loss:.4f} final={final_loss:.4f} "
                f"lr={args.lr * lr_mult:.2e} gn={grad_norm:.3f} tok/s={tok_s:,.0f} "
                f"step_ms={dt * 1000:.0f} mfu={mfu_s} hbm={hbm_s}{r_s} "
                f"tokens={tokens:,} elapsed={elapsed_mins:.1f}m",
                flush=True,
            )

        def run_eval(r) -> tuple[float, float]:
            losses = [float(eval_steps[r](params, mb)) for mb in eval_batches]
            val_loss = sum(losses) / max(1, len(losses))
            return val_loss, math.exp(min(val_loss, 80.0))

        # --- signals ----------------------------------------------------------------
        stop_flag = {"requested": False}

        def _signal_handler(signum, _frame) -> None:
            stop_flag["requested"] = True
            print(
                f"[train_tpu] signal {signum} received; saving and exiting after the current step",
                flush=True,
            )

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        # --- wall-clock budget (subtract shutdown_budget_mins cleanly) --------------
        train_deadline, hard_deadline = _compute_wall_clock_deadlines(
            t_wall0, args.max_wall_mins, args.shutdown_budget_mins
        )

        # --- training loop -----------------------------------------------------------
        saved_stable_end = start_step >= decay_start
        consecutive_nan_dev = jax.device_put(jnp.int32(0), sharding.replicated)
        skipped_nan_dev = jax.device_put(jnp.int32(0), sharding.replicated)
        consec_nan_exceeded_dev = jax.device_put(jnp.bool_(False), sharding.replicated)
        consecutive_nan_steps = 0
        skipped_nan_steps = int(saved_skipped_nan)
        last_synced_skipped = int(saved_skipped_nan)
        first_step_done = False
        # Active loop count for the upcoming 1-based step (curriculum-aware).
        cur_r: Optional[int] = (
            loop_curriculum_num_loops(lc_spec, start_step + 1) if lc_spec is not None else num_loops
        )
        last_r: Optional[int] = cur_r
        # Snapshot data_state BEFORE fetching the first lookahead batch so every
        # checkpoint persists the exact cursor of the last committed step (never
        # skipping 1 full step on resume). Lookahead batches live in buffered_next
        # so the host fetch of the next batch overlaps the in-flight device step;
        # a non-finite step is SKIPPED in both the async and sync paths (P1-28:
        # params/opt_state/rng_key roll back in-step, the bad batch is dropped).
        trained_data_state = saved_data_state if saved_data_state is not None else _data_state()
        mb: Optional[dict[str, jax.Array]] = None
        mb_data_state: Any = trained_data_state
        buffered_next: Optional[tuple[dict[str, jax.Array], Any]] = None
        if step < total_steps:
            mb = fetch_step_batch(step + 1, cur_r)
            mb_data_state = _data_state()

        t_window_start = time.perf_counter()
        steps_in_window = 0

        while step < total_steps:
            if stop_flag["requested"]:
                stop_reason = "signal"
                break
            if train_deadline is not None and time.monotonic() >= train_deadline:
                stop_reason = "wall"
                break

            if lc_spec is not None:
                new_r = loop_curriculum_num_loops(lc_spec, step + 1)
                if new_r != cur_r:
                    # Pre-bucketed phase switch: compile the NEW r executable BEFORE
                    # evicting the old one, outside the timed step window, so the
                    # switch never pays a lazy-compile stall inside dt/MFU.
                    compile_s = _switch_loop_phase_executables(
                        train_steps,
                        eval_steps,
                        cur_r,
                        new_r,
                        train_args=(params, opt_state, rng_key, mb) if mb is not None else None,
                        eval_args=(params, eval_batches[0]) if eval_batches else None,
                    )
                    cur_r = new_r
                    # Exclude the compile from the timed dt/MFU window.
                    t_window_start += compile_s
                    print(
                        f"[train_tpu] loop-curriculum: step {step + 1}/{total_steps}: "
                        f"r -> {new_r} (new executable precompiled in {compile_s:.1f}s, "
                        "excluded from dt/MFU; retired phase evicted after compile)",
                        flush=True,
                    )
            train_step = train_steps[cur_r]

            if not first_step_done:
                t_window_start = time.perf_counter()
                steps_in_window = 0
                print(
                    f"[phase] xla compile start (step {step + 1}) host_rss="
                    f"{(_host_rss_bytes() or 0) / 2**30:.2f}GiB",
                    flush=True,
                )
                _t_compile = time.monotonic()
            next_step_preview = step + 1
            want_grad_norm = args.log_every > 0 and (
                next_step_preview % args.log_every == 0
                or next_step_preview == total_steps
                or next_step_preview == start_step + 1
            )
            if isinstance(train_step, _GradNormAwareStep):
                params, opt_state, rng_key, metrics = train_step(
                    params,
                    opt_state,
                    rng_key,
                    mb,
                    want_grad_norm=want_grad_norm,
                )
            else:
                params, opt_state, rng_key, metrics = train_step(
                    params, opt_state, rng_key, mb
                )
            # Track consecutive & total non-finite steps on-device (ZERO host sync).
            # P2-5: sticky exceeded latch survives async recovery windows.
            (
                consecutive_nan_dev,
                skipped_nan_dev,
                consec_nan_exceeded_dev,
            ) = _update_nan_counters_device(
                consecutive_nan_dev,
                skipped_nan_dev,
                metrics["finite"],
                consec_nan_exceeded_dev,
                args.max_nan_steps,
            )
            if not first_step_done:
                first_step_done = True
                _log_phase("xla compile + step 1", _t_compile, t_wall0)

            next_step = step + 1
            next_r = (
                loop_curriculum_num_loops(lc_spec, next_step + 1)
                if lc_spec is not None
                else num_loops
            )
            # Overlap the host-side fetch of the NEXT micro-batch with the in-flight
            # device step into buffered_next so mb is never overwritten before a
            # sync-boundary NaN check, and trained_data_state stays aligned to step.
            if next_step < total_steps and buffered_next is None:
                next_mb = fetch_step_batch(next_step + 1, next_r)
                buffered_next = (next_mb, _data_state())

            # Gate host sync of metrics["finite"] to log_every (and eval/ckpt/final/
            # stable-end boundaries) so intermediate steps run fully asynchronously.
            is_log_step = args.log_every > 0 and (
                next_step % args.log_every == 0
                or next_step == total_steps
                or next_step == start_step + 1
            )
            is_eval_step = bool(eval_steps) and (next_step % args.eval_every == 0)
            is_ckpt_step = (
                args.ckpt_every > 0
                and next_step % args.ckpt_every == 0
                and next_step < total_steps
            )
            is_stable_end_step = (
                not saved_stable_end
                and args.lr_schedule == "wsd"
                and decay_steps > 0
                and decay_start > 0
                and next_step == decay_start
            )
            sync_cadence = args.log_every if args.log_every > 0 else max(1, int(args.max_nan_steps))
            should_sync = (
                is_log_step
                or is_eval_step
                or is_ckpt_step
                or is_stable_end_step
                or (next_step % sync_cadence == 0)
                or (next_step == total_steps)
                or stop_flag["requested"]
                or (train_deadline is not None and time.monotonic() >= train_deadline)
            )

            if not should_sync:
                trained_data_state = mb_data_state
                if buffered_next is not None:
                    mb, mb_data_state = buffered_next
                    buffered_next = None
                step = next_step
                tokens_seen += tokens_per_step
                last_r = cur_r
                steps_in_window += 1
                continue

            # Single batched host sync at log / boundary step.
            nan_aux_dev = jnp.stack(
                [
                    skipped_nan_dev,
                    jnp.asarray(consec_nan_exceeded_dev, dtype=jnp.int32),
                ]
            )
            finite_h, consec_h, nan_aux_h = jax.device_get(
                (
                    metrics["finite"],
                    consecutive_nan_dev,
                    nan_aux_dev,
                )
            )
            finite = bool(finite_h)
            consecutive_nan_steps = int(consec_h)
            skipped_h = int(nan_aux_h[0])
            exceeded_h = bool(int(nan_aux_h[1]))
            skipped_nan_steps = int(saved_skipped_nan) + int(skipped_h)
            nan_exceeded = bool(exceeded_h) or consecutive_nan_steps > args.max_nan_steps
            dt = (time.perf_counter() - t_window_start) / float(max(1, steps_in_window + 1))

            # P2-32: boundary actions (eval/ckpt/stable-end) must NOT be silently
            # dropped when a non-finite step lands exactly on a log/eval/ckpt
            # boundary. The in-step guard already rolled params/opt_state back,
            # so eval and checkpoint capture the last-good state. We fall through
            # to the shared boundary blocks below instead of `continue`-ing past
            # them; only the per-step loss log is skipped (the WARNING above
            # already recorded the non-finite values).
            step_was_nonfinite = not finite
            if not finite:
                loss = float(metrics["loss"])
                final_loss = float(metrics["final_loss"])
                grad_norm = float(metrics["grad_norm"])
                last_synced_skipped = skipped_nan_steps
                print(
                    f"[train_tpu] WARNING: non-finite loss/grad after step {next_step} "
                    f"(loss={loss}, final_loss={final_loss}, grad_norm={grad_norm}; "
                    f"consecutive_nan={consecutive_nan_steps}/{args.max_nan_steps}, "
                    f"total_skipped={skipped_nan_steps}); "
                    "params and optimizer state were rolled back by the in-step guard.",
                    flush=True,
                )
            elif skipped_nan_steps > last_synced_skipped:
                delta_skip = skipped_nan_steps - last_synced_skipped
                print(
                    f"[train_tpu] WARNING: {delta_skip} non-finite step(s) rolled back "
                    f"on-device during async window ending at step {next_step} "
                    f"(total_skipped={skipped_nan_steps}).",
                    flush=True,
                )
                last_synced_skipped = skipped_nan_steps
            if nan_exceeded:
                print(
                    f"[train_tpu] FATAL: exceeded --max-nan-steps={args.max_nan_steps} "
                    f"at step {next_step} (consecutive_nan={consecutive_nan_steps}, "
                    f"latch={bool(exceeded_h)}, total_skipped={skipped_nan_steps}); "
                    "saving checkpoint and aborting.",
                    flush=True,
                )
                stop_reason = "nan"
                break

            # Shared state advancement (finite and non-finite paths alike, P1-28:
            # step/data/tokens advance past the bad batch regardless of cadence).
            trained_data_state = mb_data_state
            if buffered_next is not None:
                mb, mb_data_state = buffered_next
                buffered_next = None
            step = next_step
            tokens_seen += tokens_per_step
            last_r = cur_r

            if is_log_step and not step_was_nonfinite:
                loss = float(metrics["loss"])
                final_loss = float(metrics["final_loss"])
                grad_norm = float(metrics["grad_norm"])
                lr_mult = get_lr_multiplier(
                    args.lr_schedule,
                    # P2-6: Optax counts only committed (finite) updates because
                    # non-finite steps roll back opt_state; drive the logged LR
                    # from the same committed-step index to avoid drift.
                    max(0, step - 1 - skipped_nan_steps),
                    total_steps,
                    warmup_steps,
                    decay_steps,
                    args.min_lr_ratio,
                    args.wsd_decay_shape,
                )
                log_step(step, tokens_seen, loss, final_loss, grad_norm, dt, lr_mult, last_r)

            if is_eval_step:
                val_loss, val_ppl = run_eval(last_r)
                last_val_ppl = val_ppl
                if best_val_ppl is None or val_ppl < best_val_ppl:
                    best_val_ppl = val_ppl
                print(
                    f"[eval] step={step} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} "
                    f"best={best_val_ppl:.2f}",
                    flush=True,
                )
                metrics_file.write(
                    json.dumps(
                        {
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "val_loss": val_loss,
                            "val_ppl": val_ppl,
                            "wall_mins": (time.monotonic() - t_wall0) / 60.0,
                        }
                    )
                    + "\n"
                )

            if is_stable_end_step:
                saved_stable_end = True
                save_stable_end(
                    step,
                    tokens_seen,
                    last_val_ppl,
                    best_val_ppl,
                    data_state=trained_data_state,
                )

            if is_ckpt_step:
                save_resume_checkpoint(
                    step,
                    tokens_seen,
                    last_val_ppl,
                    best_val_ppl,
                    data_state=trained_data_state,
                    background=True,
                )
                print(f"[train_tpu] periodic checkpoint at step {step} (background writer)", flush=True)

            t_window_start = time.perf_counter()
            steps_in_window = 0

        # --- final save ---------------------------------------------------------
        shutdown_deadline: Optional[float] = hard_deadline

        if step > start_step or stop_reason != "completed":
            save_resume_checkpoint(
                step,
                tokens_seen,
                last_val_ppl,
                best_val_ppl,
                data_state=trained_data_state,
            )
            export_final_pt = bool(args.export_pt) and (
                stop_reason == "completed"
                or not bool(getattr(args, "export_pt_on_final_only", True))
            )
            if export_final_pt:
                pt_timeout = 600.0
                if shutdown_deadline is not None:
                    # Leave at least 120s for upload drain before hard wall limit.
                    avail_for_export = shutdown_deadline - time.monotonic() - 120.0
                    pt_timeout = min(600.0, avail_for_export)
                if pt_timeout < 30.0:
                    print(
                        "[train_tpu] warning: skipping final .pt export to preserve "
                        "remaining wall-clock margin for checkpoint upload drain",
                        flush=True,
                    )
                else:
                    pt_path = out_dir / "ckpt_latest.pt"
                    if export_pt_file(
                        pt_path,
                        step,
                        tokens_seen,
                        last_val_ppl,
                        best_val_ppl,
                        timeout=pt_timeout,
                    ):
                        _upload(pt_path, "ckpt_latest.pt")
    finally:
        # P1-27: nested try/finally so the uploader drain, metrics close and
        # loader close ALWAYS run even when _join_saves() or the xla-cache
        # persist raises (the old flat sequence skipped them on exception).
        try:
            if save_writer is not None:
                try:
                    _join_saves()
                finally:
                    save_writer.shutdown()
            if xla_cache_dir is not None and bool(getattr(args, "xla_cache_tar", True)):
                # Pack + upload the XLA compilation cache so the NEXT lease skips compile.
                # Runs before the uploader drain so the upload is included in wait_all.
                try:
                    _persist_xla_cache(
                        xla_cache_dir,
                        out_dir,
                        uploader=uploader,
                        backup_url=args.backup_url,
                        backup_dir=args.backup_dir,
                    )
                except Exception as exc:
                    print(f"[train_tpu] warning: xla cache persist failed: {exc}", flush=True)
        finally:
            if uploader is not None:
                try:
                    wait_timeout = max(600.0, float(args.backup_timeout) + 60.0)
                    if hard_deadline is not None:
                        wait_timeout = min(wait_timeout, max(30.0, hard_deadline - time.monotonic()))
                    ok = uploader.wait_all(timeout=wait_timeout)
                    print(f"[train_tpu] checkpoint uploads finished ok={ok}", flush=True)
                except Exception as exc:
                    print(
                        f"[train_tpu] warning: failed while waiting for uploads: {exc}",
                        flush=True,
                    )
                finally:
                    try:
                        uploader.close()
                    except Exception:
                        pass
            if metrics_file is not None:
                try:
                    metrics_file.close()
                except Exception:
                    pass
            if loader is not None:
                try:
                    loader.close()
                except Exception:
                    pass

    elapsed_mins = (time.monotonic() - t_wall0) / 60.0
    if stop_reason == "wall":
        print(
            f"[train_tpu] wall-clock cutoff reached ({elapsed_mins:.1f}m >= "
            f"{args.max_wall_mins}m); final resume checkpoint + .pt export saved at "
            f"step {step} (tokens_seen={tokens_seen:,}); exiting cleanly.",
            flush=True,
        )
        return 0
    if stop_reason == "signal":
        print(
            f"[train_tpu] interrupted; final checkpoint saved at step {step} "
            f"(tokens_seen={tokens_seen:,}); exiting cleanly.",
            flush=True,
        )
        return 0
    if stop_reason == "nan":
        print(
            f"[train_tpu] aborting due to non-finite loss at step {step}; "
            "checkpoint saved for inspection.",
            flush=True,
        )
        return 1
    print(
        f"[train_tpu] training complete: step {step}/{total_steps} "
        f"tokens_seen={tokens_seen:,} elapsed={elapsed_mins:.1f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
