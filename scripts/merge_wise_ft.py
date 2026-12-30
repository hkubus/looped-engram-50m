#!/usr/bin/env python3
"""WiSE-FT 2-checkpoint interpolation and N-checkpoint Model Souping utility.

Supports:
  1. WiSE-FT 2-checkpoint interpolation:
       python scripts/merge_wise_ft.py --base-ckpt ckpt_kd.pt --ft-ckpt ckpt_sft.pt --alpha 0.4 --out ckpt_wise.pt
       merged = (1 - alpha) * base + alpha * ft
  2. N-checkpoint Model Souping (uniform or custom weights):
       python scripts/merge_wise_ft.py --ckpts ckpt_step_1000.pt ckpt_step_1500.pt ckpt_step_2000.pt --out ckpt_soup.pt
       python scripts/merge_wise_ft.py --ckpts a.pt b.pt c.pt --weights 0.2 0.3 0.5 --out ckpt_soup.pt

Floating-point parameters are accumulated in float32 and cast back to their original dtype.
Non-floating buffers (e.g. Engram `canon_table` int64) are preserved from the first/base
checkpoint after checking shape/value consistency. Checkpoint metadata (`config`,
`param_counts`, etc.) is preserved and annotated with `merge_meta`.

Safe-merge guards (exclusive-fact retention):
  - Engram tables can be exempted from averaging or given their own interpolation
    factor (`--keep-engram-from base|ft|N`, `--engram-alpha A`) so blind weight
    averaging cannot silently corrupt sparse Engram rows.
  - An exclusive-fact retention probe (`engram_exclusive_retention`) measures the
    fraction of source-exclusive Engram rows the merged checkpoint still retains;
    `--min-engram-retention` (default 0.80) rejects the merge when retention drops
    below the gate. A rejected merge writes NO output file and exits non-zero.
  - `--eval-gate` compares two eval summary JSONs (eval_mc.py --out-json /
    eval_reasoning.py --output shapes) so a runner can promote a merged checkpoint
    only when it matches the unmerged baseline within `--eval-tol`. When multi-loop
    results (r=4 and r=8) exist in both JSONs, it also logs and enforces r=8
    monotonicity (candidate r=8 non-regression vs baseline r=8 and vs its own r=4,
    within `--eval-loop-tol`, default = `--eval-tol`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch


def normalize_weights(weights: Sequence[float], n: int) -> list[float]:
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    if n <= 0:
        raise ValueError("Must provide at least one checkpoint to merge")
    w = [float(x) for x in weights]
    if not all(math.isfinite(x) for x in w):
        raise ValueError(f"Merge weights must be finite, got {w}")
    if any(x < 0.0 for x in w):
        raise ValueError(f"Merge weights must be non-negative, got {w}")
    total = sum(w)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Sum of merge weights must be finite and > 0, got {total}")
    return [x / total for x in w]


def is_engram_key(key: str) -> bool:
    """True for Engram-owned state-dict keys (tables, PL sites, core gate)."""
    return "engram" in key.lower()


def is_engram_ple_gate_key(key: str) -> bool:
    """True for EngramPLESite GATE params (gate_proj.weight/bias) only.

    Among Engram modules, only EngramPLESite owns a `gate_proj` (the vector gate
    that scales the injected engram residual); EngramTable/EngramTableV4 own the
    embedding tables and EngramGate owns k/v projections. The attention
    `gate_proj`/`qkv_gate_proj` keys never contain "engram", so they are excluded
    by the is_engram_key guard. This lets --engram-ple-alpha interpolate the PLE
    gate independently of the engram tables.
    """
    return is_engram_key(key) and (
        key.endswith(".gate_proj.weight") or key.endswith(".gate_proj.bias")
    )


class RetentionGateError(ValueError):
    """Raised when a merged checkpoint fails the exclusive-fact retention gate."""


def _find_nonfinite_keys(sd: dict[str, torch.Tensor]) -> list[str]:
    """Return float-tensor keys containing NaN or Inf (empty when all finite)."""
    bad: list[str] = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not bool(torch.isfinite(v).all().item()):
                bad.append(k)
    return bad


def engram_exclusive_retention(
    source_sds: Sequence[dict[str, torch.Tensor]],
    merged_sd: dict[str, torch.Tensor],
    source_weights: Optional[Sequence[float]] = None,
    *,
    exclusive_cosine_max: float = 0.5,
    retain_cosine: float = 0.90,
    retain_drift: float = 0.35,
    min_row_norm: float = 1e-12,
    chunk_rows: int = 4096,
) -> dict[str, Any]:
    """Probe how many source-exclusive Engram rows the merged state dict retains.

    Weight averaging over checkpoints that wrote DISJOINT knowledge silently drops
    exclusive facts (arXiv:2612.30467 reports 33-49% loss for disjoint merges).
    This tensor-level probe operationalizes that hazard for Engram rows without
    running the model:

      - For every floating-point Engram key, each row (dim-0 slice; a 1-D tensor
        counts as one row) is owned by the source with the largest row norm
        (ties break toward the later source, i.e. the fine-tuned one in WiSE-FT;
        implemented as a flip+argmax so no additive epsilon can overwhelm tiny
        norms).
      - A row is EXCLUSIVE when its owner norm is >= `min_row_norm` and at least
        one other source disagrees with the owner's direction
        (cosine <= `exclusive_cosine_max`). Rows all sources agree on carry no
        exclusive knowledge and are not counted.
      - An exclusive row is RETAINED only when the merged row stays close to its
        owner in BOTH direction and magnitude: cosine(merged, owner) >=
        `retain_cosine` AND relative drift |merged - owner| / |owner| <=
        `retain_drift`. (Cosine alone is scale-invariant, so a row shrunk to
        0.1% of its magnitude would otherwise pass.)
      - Non-finite (NaN/Inf) values in any probed source or merged tensor raise
        `RetentionGateError` immediately instead of silently dropping rows from
        the contested set.

    Rows are processed in chunks of `chunk_rows` to bound peak CPU memory.
    Returns a dict with `retention` in [0, 1] (1.0 when no exclusive rows exist:
    vacuous pass), plus exact counters and per-key breakdowns for the manifest.
    """
    n = len(source_sds)
    if n == 0:
        raise ValueError("source_sds must be non-empty")
    if source_weights is None:
        norm_w = [1.0 / n] * n
    else:
        norm_w = normalize_weights(source_weights, n)
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")

    per_key: dict[str, Any] = {}
    total_contested = 0
    total_retained = 0
    for key, ref in source_sds[0].items():
        if not is_engram_key(key) or not isinstance(ref, torch.Tensor):
            continue
        if not ref.is_floating_point():
            continue  # int64 buffers (canon_table) carry no averaged knowledge
        if ref.dim() == 0:
            continue  # scalar tensors carry no per-row exclusive knowledge
        if key not in merged_sd or not isinstance(merged_sd[key], torch.Tensor):
            continue
        tensors = []
        skip = False
        for sd in source_sds:
            t = sd.get(key)
            if not isinstance(t, torch.Tensor) or t.shape != ref.shape or not t.is_floating_point():
                skip = True
                break
            # Keep the ORIGINAL dtype here: rows are sliced per chunk and only the
            # chunk is upcast to fp32 below (P1: stacking full fp32 copies of
            # multi-million-row Engram tables up front cost ~2 GB peak RAM).
            tensors.append(t.detach())
        if skip:
            continue
        merged_t = merged_sd[key].detach()
        if merged_t.shape != ref.shape:
            continue

        # Normalize every tensor to [R, D] rows (1-D tensors become a single row).
        if ref.dim() == 1:
            tensors = [t.unsqueeze(0) for t in tensors]
            merged_t = merged_t.unsqueeze(0)
        elif ref.dim() > 2:
            tensors = [t.reshape(t.shape[0], -1) for t in tensors]
            merged_t = merged_t.reshape(merged_t.shape[0], -1)
        s_count = len(tensors)
        r_count = int(tensors[0].shape[0])

        n_contested = 0
        n_retained = 0
        for start in range(0, r_count, chunk_rows):
            end = min(start + chunk_rows, r_count)
            # Slice rows in the original dtype FIRST, then upcast only this chunk
            # to fp32: peak memory is bounded by S * chunk_rows * D * 4 bytes.
            chunk = torch.stack(
                [t[start:end, :].to(dtype=torch.float32) for t in tensors], dim=0
            )  # [S, r, D]
            merged_chunk = merged_t[start:end, :].to(dtype=torch.float32)  # [r, D]
            r_chunk = end - start

            # Non-finite weights must fail loudly, never silently skip rows.
            for idx in range(s_count):
                if not bool(torch.isfinite(chunk[idx]).all().item()):
                    raise RetentionGateError(
                        f"non-finite (NaN/Inf) values in source checkpoint {idx} tensor {key!r}; "
                        f"refusing to evaluate retention on corrupted weights"
                    )
            if not bool(torch.isfinite(merged_chunk).all().item()):
                raise RetentionGateError(
                    f"non-finite (NaN/Inf) values in merged tensor {key!r}; "
                    f"refusing to evaluate retention on corrupted weights"
                )

            norms = chunk.norm(dim=-1)  # [S, r]
            # Owner = largest row norm; ties break toward the LATER source index
            # via flip+argmax (no additive epsilon, so tiny norms are never
            # overwhelmed by a tie-break constant).
            owner_idx = (s_count - 1) - norms.flip(0).argmax(dim=0)  # [r]
            owner_norm = norms.max(dim=0).values  # [r]
            rows_arange = torch.arange(r_chunk)
            owner_rows = chunk[owner_idx, rows_arange]  # [r, D]

            # Cosine of every source row against its owner row.
            chunk_n = chunk / chunk.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            owner_n = owner_rows / owner_rows.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos_to_owner = torch.einsum("srd,rd->sr", chunk_n, owner_n)  # [S, r]
            # Min cosine over the NON-owner sources (owner itself cosines 1.0).
            owner_mask = torch.zeros_like(cos_to_owner, dtype=torch.bool)
            owner_mask[owner_idx, rows_arange] = True
            masked = cos_to_owner.masked_fill(owner_mask, float("inf"))
            min_other_cos = masked.min(dim=0).values  # [r]; inf when S == 1

            contested = (owner_norm >= min_row_norm) & (min_other_cos <= exclusive_cosine_max)
            if s_count < 2:
                contested = torch.zeros_like(contested)

            merged_n = merged_chunk / merged_chunk.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos_merged = torch.einsum("rd,rd->r", merged_n, owner_n)
            rel_drift = (merged_chunk - owner_rows).norm(dim=-1) / owner_norm.clamp(min=1e-12)
            # BOTH direction (cosine) and magnitude (relative drift) must hold:
            # cosine alone is scale-invariant and would pass destroyed rows.
            retained = (cos_merged >= retain_cosine) & (rel_drift <= retain_drift)

            n_contested += int(contested.sum().item())
            n_retained += int((contested & retained).sum().item())

        total_contested += n_contested
        total_retained += n_retained
        per_key[key] = {
            "rows": r_count,
            "contested_rows": n_contested,
            "retained_rows": n_retained,
            "retention": round(n_retained / n_contested, 6) if n_contested else 1.0,
        }

    retention = round(total_retained / total_contested, 6) if total_contested else 1.0
    return {
        "scope": "engram",
        "retention": retention,
        "contested_rows": total_contested,
        "retained_rows": total_retained,
        "exclusive_cosine_max": exclusive_cosine_max,
        "retain_cosine": retain_cosine,
        "retain_drift": retain_drift,
        "chunk_rows": chunk_rows,
        "source_weights": [round(w, 6) for w in norm_w],
        "per_key": per_key,
    }


def merge_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    *,
    key_weight_fn: Optional[Callable[[str], Optional[Sequence[float]]]] = None,
) -> dict[str, torch.Tensor]:
    """Weighted average of N model state dicts in float32, preserving dtypes and non-float buffers.

    `key_weight_fn` optionally returns per-key replacement weights (same length as
    `state_dicts`, normalized internally); keys returning None use the global
    weights. For non-floating buffers a one-hot override selects the source index
    to copy verbatim (used by --keep-engram-from).
    """
    n = len(state_dicts)
    if n == 0:
        raise ValueError("state_dicts must be non-empty")
    if weights is None:
        norm_w = [1.0 / n] * n
    else:
        norm_w = normalize_weights(weights, n)

    base_sd = state_dicts[0]
    base_keys = set(base_sd.keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        keys = set(sd.keys())
        if keys != base_keys:
            missing = sorted(base_keys - keys)
            extra = sorted(keys - base_keys)
            raise ValueError(
                f"State dict key mismatch at index {idx}: missing={missing[:5]}, extra={extra[:5]}"
            )

    merged: dict[str, torch.Tensor] = {}
    for k, ref_t in base_sd.items():
        if not isinstance(ref_t, torch.Tensor):
            merged[k] = ref_t
            continue
        for idx, sd in enumerate(state_dicts[1:], start=1):
            other_t = sd[k]
            if other_t.shape != ref_t.shape:
                raise ValueError(
                    f"Shape mismatch for tensor {k!r} at index {idx}: "
                    f"{tuple(other_t.shape)} != {tuple(ref_t.shape)}"
                )

        key_w = key_weight_fn(k) if key_weight_fn is not None else None
        if key_w is not None:
            key_w = normalize_weights(key_w, n)

        if ref_t.is_floating_point():
            use_w = key_w if key_w is not None else norm_w
            acc = torch.zeros_like(ref_t, dtype=torch.float32)
            for w, sd in zip(use_w, state_dicts):
                if w == 0.0:
                    continue
                acc.add_(sd[k].to(dtype=torch.float32), alpha=w)
            merged[k] = acc.to(dtype=ref_t.dtype)
        else:
            src_idx = 0
            if key_w is not None:
                # One-hot (or dominated) override: copy the buffer from the
                # selected source instead of always taking the base checkpoint.
                src_idx = max(range(n), key=lambda i: key_w[i])
                ref_t = state_dicts[src_idx][k]
            # Check EVERY source against the selected buffer (including index 0
            # when src_idx != 0), so a diverging buffer is never silently skipped.
            for idx, sd in enumerate(state_dicts):
                if idx == src_idx:
                    continue
                if not torch.equal(sd[k], ref_t):
                    warnings.warn(
                        f"Non-floating buffer {k!r} differs at checkpoint {idx}; keeping "
                        f"checkpoint {src_idx} buffer.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            merged[k] = ref_t.clone()
    return merged


_STRUCTURAL_CONFIG_KEYS: tuple[str, ...] = (
    "variant",
    "vocab_size",
    "eot_token_id",
    "tokenizer_name",
    "d_emb",
    "dim",
    "n_heads",
    "n_kv_heads",
    "d_ff",
    "rope_theta",
    "norm_eps",
    "is_looped",
    "n_layers",
    "n_prelude_layers",
    "n_core_layers",
    "n_coda_layers",
    "max_loops",
    "use_engram",
    "engram_d_head",
    "engram_2gram_primes",
    "engram_3gram_primes",
    "engram_conv_kernel",
    "engram_in_core",
    "engram_core_layer_idx",
    "engram_1gram",
    "engram_splitmix64",
    "engram_loop_gate_bias",
    "engram_count_sketch",
    "skip_prelude_gate_r0",
    "step_cond_type",
    "vocab_bias",
    "use_canon_ac",
    "use_gated_attn",
    "use_value_residual",
    "use_peri_ln",
    "per_head_qk_norm",
    "nope_layer_indices",
    "coda_free_intermediate_exits",
    # v4 architecture flags (config.py ModelConfig defaults mirrored below).
    "use_powlu",
    "use_olt",
    "use_deltaloop",
    "use_quad_rbf_head",
    "loop_mup_r_ref",
    "engram_version",
    "engram_loop_depth_decay",
)

_DEFAULT_STRUCTURAL_VALUES: dict[str, Any] = {
    "eot_token_id": None,
    "engram_1gram": False,
    "engram_splitmix64": False,
    "engram_loop_gate_bias": False,
    "engram_count_sketch": False,
    "skip_prelude_gate_r0": False,
    "step_cond_type": "discrete",
    "vocab_bias": False,
    "use_canon_ac": False,
    "use_gated_attn": False,
    "use_value_residual": False,
    "use_peri_ln": False,
    "per_head_qk_norm": False,
    "nope_layer_indices": (),
    "coda_free_intermediate_exits": False,
    "use_powlu": False,
    "use_olt": False,
    "use_deltaloop": False,
    "use_quad_rbf_head": False,
    "loop_mup_r_ref": 0,
    "engram_version": 2,
    "engram_loop_depth_decay": 0.35,
}


def _norm_cfg_val(val: Any) -> Any:
    if isinstance(val, list):
        return tuple(val)
    return val


def validate_configs_compatible(
    payloads: Sequence[dict[str, Any]],
    paths: Sequence[Path],
) -> None:
    """Validate that all merged checkpoints share identical structural model config."""
    if len(payloads) <= 1:
        return
    base_cfg = payloads[0].get("config")
    for idx, (p, pl) in enumerate(zip(paths[1:], payloads[1:]), start=1):
        other_cfg = pl.get("config")
        if base_cfg is None and other_cfg is None:
            continue
        if not isinstance(base_cfg, dict) or not isinstance(other_cfg, dict):
            raise ValueError(
                f"Config presence/type mismatch between {paths[0]} ({type(base_cfg).__name__}) "
                f"and {p} ({type(other_cfg).__name__})"
            )
        mismatches: list[str] = []
        for key in _STRUCTURAL_CONFIG_KEYS:
            in_base = key in base_cfg
            in_other = key in other_cfg
            if not in_base and not in_other:
                continue
            v0 = _norm_cfg_val(base_cfg[key]) if in_base else _DEFAULT_STRUCTURAL_VALUES.get(key)
            vi = _norm_cfg_val(other_cfg[key]) if in_other else _DEFAULT_STRUCTURAL_VALUES.get(key)
            if v0 != vi:
                mismatches.append(f"{key}: {v0!r} != {vi!r}")
        if mismatches:
            raise ValueError(
                f"Structural config mismatch between {paths[0]} and {p} (index {idx}): "
                + "; ".join(mismatches)
            )


def _resolve_keep_engram_index(keep_engram_from: str | int, n: int) -> int:
    """Resolve --keep-engram-from (base|ft|NONNEG INT) to a source index."""
    if isinstance(keep_engram_from, int):
        idx = keep_engram_from
    else:
        raw = str(keep_engram_from).strip().lower()
        if raw == "base":
            idx = 0
        elif raw == "ft":
            idx = n - 1
        else:
            try:
                idx = int(raw)
            except ValueError:
                raise ValueError(
                    f"--keep-engram-from must be 'base', 'ft', or a non-negative integer "
                    f"index; got {keep_engram_from!r}"
                )
    if not (0 <= idx < n):
        raise ValueError(
            f"--keep-engram-from index {idx} out of range for {n} checkpoint(s)"
        )
    return idx


def merge_checkpoints(
    ckpt_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
    min_engram_retention: float = 0.80,
    engram_alpha: Optional[float] = None,
    engram_ple_alpha: Optional[float] = None,
    keep_engram_from: Optional[str | int] = None,
    retention_chunk_rows: int = 4096,
) -> dict[str, Any]:
    """Load N checkpoints, merge their `model_state_dict`, and atomically save to `out_path`.

    Engram safety controls:
      - `engram_alpha`: WiSE-FT only; Engram keys interpolate with this alpha
        instead of `alpha` (e.g. 1.0 keeps the fine-tuned Engram tables verbatim).
      - `engram_ple_alpha`: WiSE-FT only; EngramPLESite GATE params
        (gate_proj.weight/bias) interpolate with this alpha instead of
        `engram_alpha`, decoupling the PLE gate from the engram tables. When
        unset, PLE gate keys follow `engram_alpha` (backwards-compatible).
        Combinable with `engram_alpha`; mutually exclusive with
        `keep_engram_from`.
      - `keep_engram_from`: 'base' | 'ft' | index; Engram keys (float params AND
        non-float buffers) are copied verbatim from that source, exempting them
        from averaging entirely. Mutually exclusive with `engram_alpha` and
        `engram_ple_alpha`.
      - `min_engram_retention`: after merging, `engram_exclusive_retention` probes
        the fraction of source-exclusive Engram rows the merged checkpoint
        retains; below this gate (default 0.80; 0.0 disables) a
        `RetentionGateError` is raised and NO output file is written.

    Memory hygiene: heavy non-model payload keys (optimizer/scaler/data/rng
    state) are dropped immediately after each load, and the retention probe
    processes rows in chunks of `retention_chunk_rows`, so peak CPU RAM stays
    bounded by the model weights themselves rather than full training payloads.
    Non-finite (NaN/Inf) weights in any source or in the merged result raise
    `RetentionGateError` immediately.
    """
    paths = [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("ckpt_paths must be non-empty")

    if alpha is not None:
        if len(paths) != 2:
            raise ValueError(f"WiSE-FT --alpha requires exactly 2 checkpoints, got {len(paths)}")
        a = float(alpha)
        if not math.isfinite(a) or not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha must be finite and in [0, 1], got {a}")
        norm_w = [1.0 - a, a]
        mode = "wise_ft"
    else:
        norm_w = normalize_weights(weights if weights is not None else [1.0] * len(paths), len(paths))
        mode = "soup"

    if not math.isfinite(min_engram_retention) or not (0.0 <= min_engram_retention <= 1.0):
        raise ValueError(
            f"min_engram_retention must be finite and in [0, 1], got {min_engram_retention}"
        )
    if engram_alpha is not None and keep_engram_from is not None:
        raise ValueError("engram_alpha and keep_engram_from are mutually exclusive")
    if engram_ple_alpha is not None and keep_engram_from is not None:
        raise ValueError("engram_ple_alpha and keep_engram_from are mutually exclusive")
    if engram_alpha is not None:
        if mode != "wise_ft":
            raise ValueError("engram_alpha requires WiSE-FT mode (exactly 2 checkpoints + alpha)")
        ea = float(engram_alpha)
        if not math.isfinite(ea) or not (0.0 <= ea <= 1.0):
            raise ValueError(f"engram_alpha must be finite and in [0, 1], got {ea}")
        engram_w: Optional[list[float]] = [1.0 - ea, ea]
        keep_idx: Optional[int] = None
    elif keep_engram_from is not None:
        keep_idx = _resolve_keep_engram_index(keep_engram_from, len(paths))
        engram_w = [1.0 if i == keep_idx else 0.0 for i in range(len(paths))]
    else:
        engram_w = None
        keep_idx = None

    # PLE gate alpha: decouples EngramPLESite gate_proj params from the tables.
    ple_w: Optional[list[float]] = None
    if engram_ple_alpha is not None:
        if mode != "wise_ft":
            raise ValueError(
                "engram_ple_alpha requires WiSE-FT mode (exactly 2 checkpoints + alpha)"
            )
        pa = float(engram_ple_alpha)
        if not math.isfinite(pa) or not (0.0 <= pa <= 1.0):
            raise ValueError(f"engram_ple_alpha must be finite and in [0, 1], got {pa}")
        ple_w = [1.0 - pa, pa]

    def key_weight_fn(key: str) -> Optional[Sequence[float]]:
        if not is_engram_key(key):
            return None
        # PLE gate params get their own alpha when set (decoupled from tables);
        # otherwise they follow engram_w like every other Engram key.
        if ple_w is not None and is_engram_ple_gate_key(key):
            return ple_w
        if engram_w is not None:
            return engram_w
        return None

    # Load one checkpoint at a time and drop heavy non-model payload keys
    # (optimizer/scaler/data/rng state) immediately so peak RAM stays bounded
    # by the model weights instead of full training payloads.
    _HEAVY_KEYS = ("optimizer_state_dict", "scaler_state_dict", "data_state", "rng_state")
    metas: list[dict[str, Any]] = []
    state_dicts: list[dict[str, torch.Tensor]] = []
    for p in paths:
        pl = torch.load(p, map_location="cpu", weights_only=False)
        if "model_state_dict" not in pl:
            raise KeyError(f"Checkpoint {p} missing 'model_state_dict'")
        state_dicts.append(pl["model_state_dict"])
        metas.append({k: v for k, v in pl.items() if k not in _HEAVY_KEYS and k != "model_state_dict"})
        del pl

    validate_configs_compatible(metas, paths)

    # Non-finite weights must fail immediately, never merge silently.
    for p, sd in zip(paths, state_dicts):
        bad = _find_nonfinite_keys(sd)
        if bad:
            raise RetentionGateError(
                f"non-finite (NaN/Inf) values in {p} tensors {bad[:5]}; refusing to merge "
                f"corrupted weights"
            )

    merged_sd = merge_state_dicts(state_dicts, norm_w, key_weight_fn=key_weight_fn)

    bad_merged = _find_nonfinite_keys(merged_sd)
    if bad_merged:
        raise RetentionGateError(
            f"non-finite (NaN/Inf) values produced in merged tensors {bad_merged[:5]}; "
            f"refusing to write {out_path}"
        )

    # Exclusive-fact retention gate (arXiv:2612.30467): probe BEFORE writing
    # anything so a rejected merge leaves no artifact behind.
    # When --keep-engram-from ft (or an explicit soup source) is set, Engram keys
    # are copied verbatim from that source (zero cross-source averaging), so exempt
    # those keys from self-rejection under the cross-source retention gate (e.g. when
    # SFT weight decay slightly lowers ft norms below base norms). Keeping "base" in
    # WiSE-FT still checks against discarding ft-exclusive facts unless
    # --min-engram-retention 0 is passed explicitly.
    retention_probe: Optional[dict[str, Any]] = None
    if min_engram_retention > 0.0 or any(
        is_engram_key(k) and isinstance(v, torch.Tensor) and v.is_floating_point()
        for k, v in state_dicts[0].items()
    ):
        retention_probe = engram_exclusive_retention(
            state_dicts, merged_sd, norm_w, chunk_rows=retention_chunk_rows
        )
        exempt_keep = keep_idx is not None and not (mode == "wise_ft" and keep_idx == 0)
        if exempt_keep:
            retention_probe["gate_exempt"] = True
            retention_probe["keep_engram_from"] = str(keep_engram_from)
            retention_probe["gate_passed"] = True
        else:
            retention_probe["gate_exempt"] = False
            gate_passed = (
                min_engram_retention <= 0.0
                or retention_probe["retention"] >= min_engram_retention
            )
            retention_probe["gate_passed"] = gate_passed
            if not gate_passed:
                if keep_idx is not None:
                    guidance = (
                        f"--keep-engram-from {keep_engram_from!r} discarded fine-tuned Engram rows. "
                        f"Pass --keep-engram-from ft to preserve fine-tuned Engram weights verbatim, "
                        f"or pass --min-engram-retention 0 to explicitly discard them."
                    )
                elif engram_alpha is not None:
                    guidance = (
                        f"Adjust --engram-alpha (currently {engram_alpha}) closer to 1.0, "
                        f"pass --keep-engram-from ft to copy fine-tuned Engram weights verbatim "
                        f"(exempting them from the averaging retention gate), or "
                        f"pass --min-engram-retention 0 to disable the gate."
                    )
                else:
                    guidance = (
                        "Pass --keep-engram-from ft to copy fine-tuned Engram weights verbatim "
                        "(exempting them from the averaging retention gate), adjust "
                        "--engram-alpha, or pass --min-engram-retention 0 to disable the gate."
                    )
                raise RetentionGateError(
                    f"engram exclusive-fact retention {retention_probe['retention']:.4f} "
                    f"< required {min_engram_retention:.4f} "
                    f"({retention_probe['retained_rows']}/{retention_probe['contested_rows']} "
                    f"exclusive rows retained); refusing to write {out_path}. {guidance}"
                )


    # Preserve metadata from the first (base) checkpoint (heavy keys already dropped).
    base_pl = metas[0]
    out_payload: dict[str, Any] = {}
    for k, v in base_pl.items():
        out_payload[k] = dict(v) if k == "config" and isinstance(v, dict) else v

    # Propagate max(max_trained_loops) across merged checkpoint configs so merging a base R=4
    # checkpoint with an expanded R=8 checkpoint does not clamp the merged model back to R=4,
    # while never letting an unset (0) checkpoint's default_num_loops artificially inflate max_mtl.
    if isinstance(out_payload.get("config"), dict):
        explicit_mtls: list[int] = []
        for pl in metas:
            cfg_d = pl.get("config")
            if not isinstance(cfg_d, dict):
                continue
            mtl = int(cfg_d.get("max_trained_loops") or 0)
            if mtl > 0:
                explicit_mtls.append(mtl)
        if explicit_mtls:
            max_mtl = max(explicit_mtls)
            max_loops_cap = int(out_payload["config"].get("max_loops") or 0)
            if max_loops_cap > 0:
                max_mtl = min(max_mtl, max_loops_cap)
            out_payload["config"]["max_trained_loops"] = max_mtl

    out_payload["model_state_dict"] = merged_sd
    out_payload["merge_meta"] = {
        "mode": mode,
        "sources": [str(p) for p in paths],
        "weights": norm_w,
        "alpha": float(alpha) if alpha is not None else None,
        "engram_alpha": float(engram_alpha) if engram_alpha is not None else None,
        "engram_ple_alpha": float(engram_ple_alpha) if engram_ple_alpha is not None else None,
        "keep_engram_from": (keep_idx if keep_engram_from is not None else None),
        "min_engram_retention": float(min_engram_retention),
        "engram_retention": retention_probe,
        "source_steps": [pl.get("step") for pl in metas],
        "source_tokens_seen": [pl.get("tokens_seen") for pl in metas],
        "max_trained_loops": (
            out_payload["config"].get("max_trained_loops")
            if isinstance(out_payload.get("config"), dict)
            else None
        ),
    }

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    try:
        torch.save(out_payload, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return out_payload


# ---------------------------------------------------------------------------
# Eval gate: promote a merged checkpoint only when it matches the baseline
# ---------------------------------------------------------------------------


def extract_eval_metric(summary: dict[str, Any]) -> tuple[Optional[str], Optional[float]]:
    """Extract the headline metric from an eval summary JSON dict.

    Supports the eval_mc.py --out-json shape (top-level `mean_acc_norm` /
    `mean_acc`) and the eval_reasoning.py --output shape (`runs[*].mean_acc`).
    Returns (metric_name, value) or (None, None) when no metric is present.
    """
    if not isinstance(summary, dict):
        return None, None
    for key in ("mean_acc_norm", "mean_acc"):
        val = summary.get(key)
        # P2-9: bool is an int subclass — never accept it as a metric.
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return key, float(val)
    runs = summary.get("runs")
    if isinstance(runs, list) and runs:
        vals = [
            float(r["mean_acc"])
            for r in runs
            if isinstance(r, dict)
            and isinstance(r.get("mean_acc"), (int, float))
            and not isinstance(r.get("mean_acc"), bool)
            and math.isfinite(float(r["mean_acc"]))
        ]
        if vals:
            return "reasoning_mean_acc", sum(vals) / len(vals)
    return None, None


def extract_loop_accs(summary: dict[str, Any]) -> dict[int, float]:
    """Map num_loops -> mean acc from multi-loop eval summary JSONs (P1-4, P2-9).

    Supports:
      - eval_reasoning.py --num-loops 4,6,8 output: runs[*].num_loops / mean_acc.
      - eval_mc.py --loop-ensemble 4,6,8 output: tasks[*].ensemble.per_loop[*]
        (num_loops / acc_norm with acc fallback), averaged over tasks.
    Bool values are rejected (bool is an int subclass). Non-finite accs are
    KEPT as NaN/Inf entries (P2-9) so the eval gate fails on them cleanly
    instead of silently dropping the loop. Returns {} when no multi-loop
    results are present.
    """
    per_loop: dict[int, list[float]] = {}
    if not isinstance(summary, dict):
        return {}

    def _add(nl: Any, acc: Any) -> None:
        if isinstance(nl, bool) or isinstance(acc, bool):
            return
        if isinstance(nl, (int, float)) and isinstance(acc, (int, float)):
            if math.isfinite(float(nl)) and int(nl) >= 1:
                per_loop.setdefault(int(nl), []).append(float(acc))

    runs = summary.get("runs")
    if isinstance(runs, list):
        for r in runs:
            if isinstance(r, dict):
                _add(r.get("num_loops"), r.get("mean_acc"))
    tasks = summary.get("tasks")
    if isinstance(tasks, list):
        for t in tasks:
            if not isinstance(t, dict):
                continue
            ens = t.get("ensemble")
            if not isinstance(ens, dict):
                continue
            per = ens.get("per_loop")
            if isinstance(per, list):
                for pl in per:
                    if not isinstance(pl, dict):
                        continue
                    # P2-9/P2-7: prefer acc_norm (matches the eval_mc headline
                    # metric), fall back to acc. A NaN/Inf acc_norm with no
                    # finite acc fallback must PROPAGATE the NaN (kept by _add)
                    # so the gate fails closed instead of dropping the loop.
                    acc_val = pl.get("acc_norm")
                    if isinstance(acc_val, bool) or not isinstance(acc_val, (int, float)):
                        acc_val = pl.get("acc")
                    elif not math.isfinite(float(acc_val)):
                        alt = pl.get("acc")
                        if (
                            isinstance(alt, (int, float))
                            and not isinstance(alt, bool)
                            and math.isfinite(float(alt))
                        ):
                            acc_val = alt
                        # else: keep the NaN/Inf so the gate fails closed.
                    _add(pl.get("num_loops"), acc_val)
    return {k: sum(v) / len(v) for k, v in per_loop.items() if v}


def eval_gate_decision(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tol: float = 0.0,
    loop_tol: Optional[float] = None,
    loop_pair: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """Decide whether a merged candidate eval matches the unmerged baseline.

    PROMOTE when both summaries yield a metric and
    candidate >= baseline - tol. Any missing/unparseable metric REJECTS (safe
    default: fall back to the unmerged checkpoint).

    P1-4/P1-6 loop monotonicity: when the BASELINE has multi-loop results
    (>= 2 distinct loop counts), the r_lo -> r_hi pair is auto-detected as
    (min, max) of the baseline loop counts (or taken from an explicit
    `loop_pair`), and the candidate MUST have finite results for both: a
    missing or non-finite candidate loop result FAILS the gate
    (never silently skips the check). When both sides have the pair, the
    candidate's r_hi acc must not regress vs the baseline's r_hi acc and must
    not drop below its own r_lo acc, each within `loop_tol` (default: `tol`).
    Single-loop baselines skip the check entirely (legacy behavior).
    """
    cand_name, cand_val = extract_eval_metric(candidate)
    base_name, base_val = extract_eval_metric(baseline)
    decision: dict[str, Any] = {
        "candidate_metric": cand_name,
        "candidate_value": cand_val,
        "baseline_metric": base_name,
        "baseline_value": base_val,
        "tol": float(tol),
    }
    if cand_val is None or base_val is None:
        decision["promote"] = False
        decision["reason"] = "metric_missing"
        return decision
    if cand_name != base_name:
        decision["promote"] = False
        decision["reason"] = f"metric_mismatch:{cand_name}!={base_name}"
        return decision
    promote = bool(cand_val >= base_val - float(tol))
    decision["promote"] = promote
    decision["reason"] = "ok" if promote else "below_baseline"
    decision["delta"] = round(cand_val - base_val, 6)

    # P1-6: loop monotonicity check. Trigger: baseline has multi-loop results
    # (or an explicit loop_pair was requested).
    eff_loop_tol = float(tol) if loop_tol is None else float(loop_tol)
    cand_loops = extract_loop_accs(candidate)
    base_loops = extract_loop_accs(baseline)
    pair: Optional[tuple[int, int]] = None
    if loop_pair is not None and len(loop_pair) == 2:
        pair = (int(loop_pair[0]), int(loop_pair[1]))
    elif len(base_loops) >= 2:
        keys = sorted(base_loops)
        pair = (keys[0], keys[-1])
    if pair is not None:
        lo_r, hi_r = pair
        loop_check: dict[str, Any] = {
            "r_lo": lo_r,
            "r_hi": hi_r,
            "loop_tol": eff_loop_tol,
            "baseline_loops": sorted(base_loops),
            "candidate_loops": sorted(cand_loops),
        }
        def _finite(loops: dict[int, float], key: int) -> bool:
            return key in loops and math.isfinite(loops[key])

        missing = [
            side
            for side, loops in (("baseline", base_loops), ("candidate", cand_loops))
            if not _finite(loops, lo_r) or not _finite(loops, hi_r)
        ]
        if missing:
            # P1-6: missing (or non-finite) loop results on either side MUST
            # fail the gate, never silently skip.
            loop_check["ok"] = False
            loop_check["missing"] = missing
            decision["loop_check"] = loop_check
            decision["promote"] = False
            decision["reason"] = "loop_metric_missing:" + "+".join(missing)
            return decision
        # P2-9: any OTHER expected loop that is NaN/Inf also fails the gate
        # cleanly (extract_loop_accs keeps non-finite entries precisely so they
        # cannot be dropped silently).
        nonfinite: list[str] = []
        for side, loops in (("baseline", base_loops), ("candidate", cand_loops)):
            for k, v in loops.items():
                if math.isfinite(v):
                    continue
                if side == "baseline" or k in base_loops:
                    nonfinite.append(side)
                    break
        if nonfinite:
            loop_check["ok"] = False
            loop_check["nonfinite"] = nonfinite
            decision["loop_check"] = loop_check
            decision["promote"] = False
            decision["reason"] = "loop_metric_nonfinite:" + "+".join(nonfinite)
            return decision
        loop_check.update(
            {
                "candidate_r_lo": cand_loops[lo_r],
                "candidate_r_hi": cand_loops[hi_r],
                "baseline_r_lo": base_loops[lo_r],
                "baseline_r_hi": base_loops[hi_r],
                "candidate_r_hi_minus_r_lo": round(cand_loops[hi_r] - cand_loops[lo_r], 6),
                "baseline_r_hi_minus_r_lo": round(base_loops[hi_r] - base_loops[lo_r], 6),
                "candidate_r_hi_minus_baseline_r_hi": round(
                    cand_loops[hi_r] - base_loops[hi_r], 6
                ),
            }
        )
        mono_ok = bool(cand_loops[hi_r] >= cand_loops[lo_r] - eff_loop_tol)
        nonreg_ok = bool(cand_loops[hi_r] >= base_loops[hi_r] - eff_loop_tol)
        loop_check["monotonic_ok"] = mono_ok
        loop_check["non_regression_ok"] = nonreg_ok
        loop_check["ok"] = mono_ok and nonreg_ok
        decision["loop_check"] = loop_check
        if promote and not loop_check["ok"]:
            decision["promote"] = False
            decision["reason"] = (
                "loop_monotonicity" if not mono_ok else "loop_r8_below_baseline"
            )
    return decision


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="WiSE-FT 2-checkpoint interpolation & N-checkpoint Model Souping"
    )
    p.add_argument("--base-ckpt", type=str, default="", help="Base checkpoint for WiSE-FT (weight 1 - alpha)")
    p.add_argument("--ft-ckpt", type=str, default="", help="Fine-tuned checkpoint for WiSE-FT (weight alpha)")
    p.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="WiSE-FT interpolation factor in [0, 1]: (1 - alpha) * base + alpha * ft",
    )
    p.add_argument(
        "--ckpts",
        type=str,
        nargs="+",
        default=None,
        help="List of checkpoints for N-checkpoint Model Souping",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional weights for --ckpts (normalized to sum to 1.0; default: uniform)",
    )
    p.add_argument("--out", type=str, default="", help="Output merged checkpoint path (.pt)")
    # Engram safety controls
    p.add_argument(
        "--engram-alpha",
        type=float,
        default=None,
        help="WiSE-FT only: interpolation factor for Engram keys instead of --alpha "
        "(e.g. 1.0 keeps the fine-tuned Engram tables verbatim). Mutually exclusive "
        "with --keep-engram-from.",
    )
    p.add_argument(
        "--engram-ple-alpha",
        type=float,
        default=None,
        help="WiSE-FT only: interpolation factor for EngramPLESite GATE params "
        "(gate_proj.weight/bias) instead of --engram-alpha, decoupling the PLE gate "
        "from the engram tables. When unset, PLE gate keys follow --engram-alpha. "
        "Combinable with --engram-alpha; mutually exclusive with --keep-engram-from.",
    )
    p.add_argument(
        "--keep-engram-from",
        type=str,
        default=None,
        help="Exempt Engram keys from averaging: copy them verbatim from 'base', 'ft', "
        "or a checkpoint index. Mutually exclusive with --engram-alpha.",
    )
    p.add_argument(
        "--min-engram-retention",
        type=float,
        default=0.80,
        help="Exclusive-fact retention gate: reject the merge (no output written, "
        "exit 3) when the merged checkpoint retains less than this fraction of "
        "source-exclusive Engram rows (default 0.80; 0.0 disables).",
    )
    p.add_argument(
        "--retention-chunk-rows",
        type=int,
        default=4096,
        help="Row chunk size for the fp32 retention probe (bounds peak CPU RAM; "
        "default 4096).",
    )
    # Eval gate mode
    p.add_argument(
        "--eval-gate",
        action="store_true",
        help="Compare two eval summary JSONs instead of merging: exit 0 = PROMOTE "
        "(candidate >= baseline - --eval-tol), exit 4 = REJECT.",
    )
    p.add_argument("--candidate-eval-json", type=str, default="", help="Eval summary JSON of the merged candidate")
    p.add_argument("--baseline-eval-json", type=str, default="", help="Eval summary JSON of the unmerged baseline")
    p.add_argument(
        "--eval-tol",
        type=float,
        default=0.0,
        help="Tolerance for --eval-gate: candidate metric may drop by at most this much",
    )
    p.add_argument(
        "--eval-loop-tol",
        type=float,
        default=None,
        help=(
            "Tolerance for the loop monotonicity check in --eval-gate when "
            "multi-loop results exist (default: same as --eval-tol). The "
            "candidate's r_hi acc must not regress vs the baseline's r_hi acc "
            "and must not drop below its own r_lo acc beyond this tolerance."
        ),
    )
    p.add_argument(
        "--eval-loop-pair",
        type=str,
        default="",
        help=(
            "Explicit 'LO,HI' loop pair for the --eval-gate monotonicity check "
            "(e.g. '4,8' or '2,4'). Default: auto-detect (min, max) from the "
            "baseline's multi-loop results. When the baseline has multi-loop "
            "results, a missing/non-finite candidate loop result REJECTS."
        ),
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.eval_gate:
        if not args.candidate_eval_json or not args.baseline_eval_json:
            print("error: --eval-gate requires --candidate-eval-json and --baseline-eval-json", file=sys.stderr)
            return 2
        loop_pair: Optional[tuple[int, int]] = None
        if args.eval_loop_pair.strip():
            parts = [p.strip() for p in args.eval_loop_pair.split(",") if p.strip()]
            if len(parts) != 2:
                print(
                    f"error: --eval-loop-pair must be 'LO,HI', got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
            try:
                loop_pair = (int(parts[0]), int(parts[1]))
            except ValueError:
                print(
                    f"error: --eval-loop-pair must be integers, got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
            if not (0 < loop_pair[0] < loop_pair[1]):
                print(
                    f"error: --eval-loop-pair must satisfy 0 < LO < HI, got {args.eval_loop_pair!r}",
                    file=sys.stderr,
                )
                return 2
        with open(args.candidate_eval_json, "r", encoding="utf-8") as f:
            cand = json.load(f)
        with open(args.baseline_eval_json, "r", encoding="utf-8") as f:
            base = json.load(f)
        decision = eval_gate_decision(
            cand, base, tol=args.eval_tol, loop_tol=args.eval_loop_tol, loop_pair=loop_pair
        )
        print(json.dumps(decision, indent=2), flush=True)
        loop_tag = ""
        if "loop_check" in decision:
            lc = decision["loop_check"]
            r_lo, r_hi = lc.get("r_lo"), lc.get("r_hi")
            if all(
                k in lc
                for k in ("candidate_r_lo", "candidate_r_hi", "baseline_r_lo", "baseline_r_hi")
            ):
                loop_tag = (
                    f" loop[r{r_lo}->{r_hi}]: "
                    f"cand={lc['candidate_r_lo']:.4f}->{lc['candidate_r_hi']:.4f} "
                    f"base={lc['baseline_r_lo']:.4f}->{lc['baseline_r_hi']:.4f} "
                    f"mono_ok={lc.get('monotonic_ok')} nonreg_ok={lc.get('non_regression_ok')}"
                )
            else:
                # P1-3: missing/non-finite loop results must exit cleanly with
                # REJECT (code 4), never crash with a KeyError.
                loop_tag = (
                    f" loop[r{r_lo}->{r_hi}]: INCOMPLETE missing={lc.get('missing')} "
                    f"nonfinite={lc.get('nonfinite')} ok={lc.get('ok')}"
                )
        print(
            f"[eval-gate] {'PROMOTE' if decision['promote'] else 'REJECT'}: "
            f"{decision['reason']} "
            f"(candidate={decision['candidate_value']} baseline={decision['baseline_value']} "
            f"tol={decision['tol']}){loop_tag}",
            flush=True,
        )
        return 0 if decision["promote"] else 4

    if not args.out:
        print("error: --out is required for merge mode", file=sys.stderr)
        return 2
    try:
        if args.base_ckpt or args.ft_ckpt:
            if not (args.base_ckpt and args.ft_ckpt):
                raise ValueError("Both --base-ckpt and --ft-ckpt are required for WiSE-FT mode")
            alpha = 0.5 if args.alpha is None else args.alpha
            res = merge_checkpoints(
                [args.base_ckpt, args.ft_ckpt],
                args.out,
                alpha=alpha,
                min_engram_retention=args.min_engram_retention,
                retention_chunk_rows=args.retention_chunk_rows,
                engram_alpha=args.engram_alpha,
                engram_ple_alpha=args.engram_ple_alpha,
                keep_engram_from=args.keep_engram_from,
            )
        elif args.ckpts:
            res = merge_checkpoints(
                args.ckpts,
                args.out,
                weights=args.weights,
                alpha=args.alpha,
                min_engram_retention=args.min_engram_retention,
                retention_chunk_rows=args.retention_chunk_rows,
                engram_alpha=args.engram_alpha,
                engram_ple_alpha=args.engram_ple_alpha,
                keep_engram_from=args.keep_engram_from,
            )
        else:
            raise ValueError("Provide either (--base-ckpt and --ft-ckpt) or --ckpts")
    except RetentionGateError as exc:
        print(f"[merge][REJECT] {exc}", file=sys.stderr, flush=True)
        return 3

    meta = res["merge_meta"]
    retention = meta.get("engram_retention")
    retention_str = (
        f" engram_retention={retention['retention']:.4f}"
        f" ({retention['retained_rows']}/{retention['contested_rows']} exclusive rows)"
        if retention
        else ""
    )
    print(
        f"[merge] mode={meta['mode']} n={len(meta['sources'])} "
        f"weights={[round(w, 4) for w in meta['weights']]}"
        f"{retention_str} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
