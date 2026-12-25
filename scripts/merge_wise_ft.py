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
"""

from __future__ import annotations

import argparse
import math
import os
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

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


def merge_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> dict[str, torch.Tensor]:
    """Weighted average of N model state dicts in float32, preserving dtypes and non-float buffers."""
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

        if ref_t.is_floating_point():
            acc = torch.zeros_like(ref_t, dtype=torch.float32)
            for w, sd in zip(norm_w, state_dicts):
                if w == 0.0:
                    continue
                acc.add_(sd[k].to(dtype=torch.float32), alpha=w)
            merged[k] = acc.to(dtype=ref_t.dtype)
        else:
            for idx, sd in enumerate(state_dicts[1:], start=1):
                if not torch.equal(sd[k], ref_t):
                    warnings.warn(
                        f"Non-floating buffer {k!r} differs at checkpoint {idx}; keeping base buffer.",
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


def merge_checkpoints(
    ckpt_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
) -> dict[str, Any]:
    """Load N checkpoints, merge their `model_state_dict`, and atomically save to `out_path`."""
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

    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    validate_configs_compatible(payloads, paths)
    state_dicts = []
    for p, pl in zip(paths, payloads):
        if "model_state_dict" not in pl:
            raise KeyError(f"Checkpoint {p} missing 'model_state_dict'")
        state_dicts.append(pl["model_state_dict"])

    merged_sd = merge_state_dicts(state_dicts, norm_w)

    # Preserve metadata from the first (base) checkpoint, omitting heavy optimizer/scaler state.
    base_pl = payloads[0]
    out_payload: dict[str, Any] = {}
    for k, v in base_pl.items():
        if k in ("model_state_dict", "optimizer_state_dict", "scaler_state_dict", "data_state", "rng_state"):
            continue
        out_payload[k] = dict(v) if k == "config" and isinstance(v, dict) else v

    # Propagate max(max_trained_loops) across merged checkpoint configs so merging a base R=4
    # checkpoint with an expanded R=8 checkpoint does not clamp the merged model back to R=4.
    if isinstance(out_payload.get("config"), dict):
        trained_loop_vals: list[int] = []
        any_explicit_mtl = False
        for pl in payloads:
            cfg_d = pl.get("config")
            if not isinstance(cfg_d, dict):
                continue
            mtl = int(cfg_d.get("max_trained_loops") or 0)
            if mtl > 0:
                any_explicit_mtl = True
                trained_loop_vals.append(mtl)
            else:
                dnl = int(cfg_d.get("default_num_loops") or 0)
                if dnl > 0:
                    trained_loop_vals.append(dnl)
        if any_explicit_mtl and trained_loop_vals:
            max_mtl = max(trained_loop_vals)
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
        "source_steps": [pl.get("step") for pl in payloads],
        "source_tokens_seen": [pl.get("tokens_seen") for pl in payloads],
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
    p.add_argument("--out", type=str, required=True, help="Output merged checkpoint path (.pt)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.base_ckpt or args.ft_ckpt:
        if not (args.base_ckpt and args.ft_ckpt):
            raise ValueError("Both --base-ckpt and --ft-ckpt are required for WiSE-FT mode")
        alpha = 0.5 if args.alpha is None else args.alpha
        res = merge_checkpoints([args.base_ckpt, args.ft_ckpt], args.out, alpha=alpha)
    elif args.ckpts:
        res = merge_checkpoints(args.ckpts, args.out, weights=args.weights, alpha=args.alpha)
    else:
        raise ValueError("Provide either (--base-ckpt and --ft-ckpt) or --ckpts")

    meta = res["merge_meta"]
    print(
        f"[merge] mode={meta['mode']} n={len(meta['sources'])} "
        f"weights={[round(w, 4) for w in meta['weights']]} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
