"""Optional Blackwell FP8 linear training helper via torchao.float8.

Converts eligible 16-aligned transformer nn.Linear layers (Q/K/V/O and SwiGLU projections)
to dynamic FP8 while skipping embedding/head projections, PreludeGate, and Engram K/V
projections where FP8 hurts quality or adds overhead on small shapes.
"""

from __future__ import annotations

import torch.nn as nn

_FP8_SKIP_SUBSTRINGS = (
    "emb_proj_in",
    "emb_proj_out",
    "prelude_gate",
    "engram_",
)


def should_convert_to_fp8(
    mod: nn.Module,
    fqn: str,
    min_dim: int = 192,
) -> bool:
    """Return True if `mod` at `fqn` should be converted to Float8Linear."""
    if not isinstance(mod, nn.Linear):
        return False
    if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
        return False
    if min(mod.in_features, mod.out_features) < min_dim:
        return False
    for skip in _FP8_SKIP_SUBSTRINGS:
        if skip in fqn:
            return False
    return True


def apply_fp8_training(
    model: nn.Module,
    recipe: str = "tensorwise",
    min_dim: int = 192,
) -> dict[str, int]:
    """Convert eligible transformer nn.Linear layers in-place to torchao Float8Linear."""
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except Exception as err:
        raise RuntimeError(
            f"--fp8 requires torchao (install with `pip install torchao`): {err}"
        ) from err

    if hasattr(Float8LinearConfig, "from_recipe_name"):
        cfg = Float8LinearConfig.from_recipe_name(recipe)
    else:
        cfg = Float8LinearConfig()

    converted = 0
    skipped = 0

    def _filter(mod: nn.Module, fqn: str) -> bool:
        nonlocal converted, skipped
        if isinstance(mod, nn.Linear):
            if should_convert_to_fp8(mod, fqn, min_dim=min_dim):
                converted += 1
                return True
            skipped += 1
        return False

    convert_to_float8_training(model, config=cfg, module_filter_fn=_filter)
    return {"converted": converted, "skipped": skipped}
