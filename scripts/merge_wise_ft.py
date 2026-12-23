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
    if any(x < 0.0 for x in w):
        raise ValueError(f"Merge weights must be non-negative, got {w}")
    total = sum(w)
    if total <= 0.0:
        raise ValueError(f"Sum of merge weights must be > 0, got {total}")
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
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {a}")
        norm_w = [1.0 - a, a]
        mode = "wise_ft"
    else:
        norm_w = normalize_weights(weights if weights is not None else [1.0] * len(paths), len(paths))
        mode = "soup"

    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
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
        out_payload[k] = v
    out_payload["model_state_dict"] = merged_sd
    out_payload["merge_meta"] = {
        "mode": mode,
        "sources": [str(p) for p in paths],
        "weights": norm_w,
        "alpha": float(alpha) if alpha is not None else None,
        "source_steps": [pl.get("step") for pl in payloads],
        "source_tokens_seen": [pl.get("tokens_seen") for pl in payloads],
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
