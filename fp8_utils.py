"""Optional Blackwell FP8 linear training helper via torchao.float8.

Converts eligible 16-aligned transformer nn.Linear layers (fused QKV, O, fused Gate+Up,
and Down projections) to dynamic FP8 (`tensorwise` or `rowwise`) while skipping
embedding/head projections, PreludeGate, and Engram K/V projections where FP8 hurts
quality or adds overhead on small shapes.

Pass 2B: `rowwise` is the recommended default for looped (R>1) models — per-row
scaling is substantially more stable than `tensorwise` when the same weights are
applied R times per forward (looped weight sharing amplifies tensorwise scale error).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

VALID_FP8_RECIPES = ("tensorwise", "rowwise")


def recommend_fp8_recipe(is_looped: bool, num_loops: int = 1) -> str:
    """Return the recommended FP8 recipe for a model configuration.

    `rowwise` for looped models (R > 1): per-row scaling keeps FP8 stable when the
    same projection weights are applied multiple times per forward pass. `tensorwise`
    remains available via explicit `--fp8-recipe tensorwise` for non-looped models.
    """
    if is_looped and int(num_loops) > 1:
        return "rowwise"
    return "tensorwise"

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
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
) -> bool:
    """Return True if `mod` at `fqn` should be converted to Float8Linear."""
    if not isinstance(mod, nn.Linear):
        return False
    if not getattr(mod.weight, "requires_grad", True):
        return False
    align = 32 if require_32_aligned else 16
    if mod.in_features % align != 0 or mod.out_features % align != 0:
        return False
    if min(mod.in_features, mod.out_features) < min_dim:
        return False
    if guard_down_proj and fqn.endswith(".ffn.down_proj"):
        return False
    for skip in _FP8_SKIP_SUBSTRINGS:
        if skip in fqn:
            return False
    return True


def audit_fp8_layers(
    model: nn.Module,
    min_dim: int = 192,
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
) -> dict[str, Any]:
    """Inspect all nn.Linear layers for FP8 eligibility and 16/32-element alignment."""
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    aligned_16 = 0
    aligned_32 = 0

    for fqn, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        inf = int(mod.in_features)
        outf = int(mod.out_features)
        a16 = (inf % 16 == 0) and (outf % 16 == 0)
        a32 = (inf % 32 == 0) and (outf % 32 == 0)
        entry = {
            "fqn": fqn,
            "in_features": inf,
            "out_features": outf,
            "aligned_16": a16,
            "aligned_32": a32,
        }
        if should_convert_to_fp8(
            mod,
            fqn,
            min_dim=min_dim,
            require_32_aligned=require_32_aligned,
            guard_down_proj=guard_down_proj,
        ):
            selected.append(entry)
            if a16:
                aligned_16 += 1
            if a32:
                aligned_32 += 1
        else:
            skipped.append(entry)

    return {
        "converted": len(selected),
        "skipped": len(skipped),
        "aligned_16": aligned_16,
        "aligned_32": aligned_32,
        "selected_layers": selected,
        "skipped_layers": skipped,
    }


def _build_float8_config(recipe: str):
    from torchao.float8 import Float8LinearConfig

    if recipe not in VALID_FP8_RECIPES:
        raise ValueError(
            f"Unknown FP8 recipe {recipe!r}. Expected one of {VALID_FP8_RECIPES}."
        )
    if hasattr(Float8LinearConfig, "from_recipe_name"):
        return Float8LinearConfig.from_recipe_name(recipe)
    if recipe == "tensorwise":
        return Float8LinearConfig()
    # Fallback for older torchao builds without from_recipe_name
    from torchao.float8.config import CastConfig, ScalingGranularity

    axis_kw: dict[str, Any] = {"scaling_granularity": ScalingGranularity.AXISWISE}
    if hasattr(torch, "float8_e4m3fn"):
        axis_kw["target_dtype"] = torch.float8_e4m3fn
    try:
        axis = CastConfig(**axis_kw)
    except TypeError:
        axis = CastConfig(scaling_granularity=ScalingGranularity.AXISWISE)
    cfg_kw: dict[str, Any] = dict(
        cast_config_input=axis,
        cast_config_weight=axis,
        cast_config_grad_output=axis,
    )
    try:
        return Float8LinearConfig(**cfg_kw, round_scales_to_power_of_2=True)
    except TypeError:
        return Float8LinearConfig(**cfg_kw)


def apply_fp8_training(
    model: nn.Module,
    recipe: str = "tensorwise",
    min_dim: int = 192,
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
) -> dict[str, Any]:
    """Convert eligible transformer nn.Linear layers in-place to torchao Float8Linear.

    Call BEFORE `torch.compile` and BEFORE CUDA Graph capture so Float8Linear composes
    cleanly with TorchInductor and static CUDA graphs.
    """
    if recipe not in VALID_FP8_RECIPES:
        raise ValueError(
            f"Unknown FP8 recipe {recipe!r}. Expected one of {VALID_FP8_RECIPES}."
        )
    has_cuda_param = any(p.is_cuda for p in model.parameters())
    if has_cuda_param:
        cap = torch.cuda.get_device_capability()
        if cap < (8, 9):
            raise RuntimeError(
                f"--fp8 requires CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell), "
                f"got sm_{cap[0]}{cap[1]}"
            )
    try:
        from torchao.float8 import convert_to_float8_training
    except Exception as err:
        raise RuntimeError(
            f"--fp8 requires torchao (install with `pip install torchao`): {err}"
        ) from err

    cfg = _build_float8_config(recipe)
    audit = audit_fp8_layers(
        model,
        min_dim=min_dim,
        require_32_aligned=require_32_aligned,
        guard_down_proj=guard_down_proj,
    )

    def _filter(mod: nn.Module, fqn: str) -> bool:
        return should_convert_to_fp8(
            mod,
            fqn,
            min_dim=min_dim,
            require_32_aligned=require_32_aligned,
            guard_down_proj=guard_down_proj,
        )

    convert_to_float8_training(model, config=cfg, module_filter_fn=_filter)
    return {
        "recipe": recipe,
        "converted": audit["converted"],
        "skipped": audit["skipped"],
        "aligned_16": audit["aligned_16"],
        "aligned_32": audit["aligned_32"],
    }
