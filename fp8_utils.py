"""Optional Blackwell FP8 linear training helper via torchao.float8 or native cached-W _scaled_mm.

Converts eligible transformer backbone nn.Linear layers (explicit allowlist: `*.qkv_proj`,
`*.o_proj`, `*.gate_up_proj`, `*.down_proj`) to dynamic FP8 (`tensorwise` or `rowwise`)
while strictly excluding `lm_head`, embeddings (`emb_proj_*`), `attn_gate_proj`,
`PreludeGate`, DeltaLoop gates, and Engram PLE projections where FP8 hurts quality or adds
overhead on small shapes.

Two backends are supported:
  - `torchao` (default): `torchao.float8.Float8Linear`.
  - `native` (opt-in, `--fp8-backend native`): `NativeCachedFP8Linear` caching `W_e4m3` and
    `W_T_e4m3` once per optimizer step (`refresh_fp8_weights(model)`) to amortize weight
    quantization across R=4..8 loop reuses, with rowwise dynamic activation scaling and
    `torch._scaled_mm(..., use_fast_accum=True)` wrapped in `@torch.library.custom_op`
    (safe simulated-FP8 fallback on CPU / sm_86).

Pass 2B: `rowwise` is the recommended default for looped (R>1) models -- per-row
scaling is substantially more stable than `tensorwise` when the same weights are
applied R times per forward (looped weight sharing amplifies tensorwise scale error).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

VALID_FP8_RECIPES = ("tensorwise", "rowwise")
VALID_FP8_BACKENDS = ("torchao", "native")

FP8_E4M3_MAX: float = 448.0
FP8_MIN_SCALE: float = 1e-12

# Explicit allowlist of eligible transformer backbone linear leaf names (Bug #6 fix:
# replaces the old substring blacklist which silently converted `lm_head` to FP8).
# `qkv_gate_proj` is kept solely for legacy unsplit checkpoints / tests (odd 969/1292
# widths are still rejected by the 16/32 alignment check).
_FP8_ALLOWED_LEAF_NAMES = frozenset(
    {
        "qkv_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
        "qkv_gate_proj",
    }
)
_FP8_FORBIDDEN_SUBSTRINGS = (
    "lm_head",
    "tok_emb",
    "emb_proj_",
    "prelude_gate",
    "engram_",
    "delta_gate_",
    "attn_gate_proj",
)


def _clean_fqn(fqn: str) -> str:
    clean = fqn
    while clean.startswith(("_orig_mod.", "module.")):
        clean = clean[len("_orig_mod."):] if clean.startswith("_orig_mod.") else clean[len("module."):]
    return clean


def recommend_fp8_recipe(is_looped: bool, num_loops: int = 1) -> str:
    """Return the recommended FP8 recipe for a model configuration.

    `rowwise` for looped models (R > 1): per-row scaling keeps FP8 stable when the
    same projection weights are applied multiple times per forward pass. `tensorwise`
    remains available via explicit `--fp8-recipe tensorwise` for non-looped models.
    """
    if is_looped and int(num_loops) > 1:
        return "rowwise"
    return "tensorwise"


def should_convert_to_fp8(
    mod: nn.Module,
    fqn: str,
    min_dim: int = 192,
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
) -> bool:
    """Return True iff `mod` at `fqn` matches the explicit FP8 backbone allowlist.

    Strictly excludes `lm_head`, embeddings, `attn_gate_proj`, DeltaLoop, PreludeGate,
    and Engram projections. Wires both `require_32_aligned` and `guard_down_proj` safety knobs.
    """
    if not isinstance(mod, nn.Linear):
        return False
    if not getattr(mod.weight, "requires_grad", True):
        return False
    clean = _clean_fqn(str(fqn))
    for bad in _FP8_FORBIDDEN_SUBSTRINGS:
        if bad in clean:
            return False
    leaf = clean.rsplit(".", 1)[-1]
    if leaf not in _FP8_ALLOWED_LEAF_NAMES:
        return False
    if guard_down_proj and leaf == "down_proj":
        return False
    align = 32 if require_32_aligned else 16
    if mod.in_features % align != 0 or mod.out_features % align != 0:
        return False
    if min(mod.in_features, mod.out_features) < min_dim:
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


def _quantize_rowwise_e4m3(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row FP8 E4M3 quantization: x_2d [M, K] -> (x_q [M, K] e4m3fn, scale [M, 1] fp32)."""
    xf = x_2d.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / FP8_E4M3_MAX).clamp(min=FP8_MIN_SCALE)
    inv_scale = 1.0 / scale
    x_q = (xf * inv_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q.contiguous(), scale.contiguous()


def _can_use_cuda_scaled_mm(a: torch.Tensor, b_col: torch.Tensor) -> bool:
    """True when hardware `torch._scaled_mm` is supported (CUDA cc >= 8.9 and 16-aligned dims)."""
    if not (a.is_cuda and b_col.is_cuda and hasattr(torch, "_scaled_mm")):
        return False
    cap = torch.cuda.get_device_capability(a.device)
    if cap < (8, 9):
        return False
    M, K = a.shape
    K2, N = b_col.shape
    return (
        M > 0
        and K > 0
        and N > 0
        and K == K2
        and (M % 16 == 0)
        and (K % 16 == 0)
        and (N % 16 == 0)
    )


def _scaled_mm_or_fallback(
    a_q: torch.Tensor,
    b_row_q: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b_row: torch.Tensor,
    out_dtype: torch.dtype,
    use_fast_accum: bool,
) -> torch.Tensor:
    """Compute `(a_q * scale_a) @ (b_row_q * scale_b_row)^T` via hardware `_scaled_mm` on
    CUDA sm_89+/sm_120 when 16-aligned, or exact simulated-FP8 matmul on CPU / sm_86.

    `a_q` is [M, K] row-major e4m3fn, `b_row_q` is [N, K] row-major e4m3fn (so `b_row_q.t()`
    is [K, N] column-major as required by cuBLASLt `_scaled_mm`), `scale_a` is [M, 1] fp32,
    and `scale_b_row` is [N, 1] fp32.
    """
    b_col_q = b_row_q.t()
    if _can_use_cuda_scaled_mm(a_q, b_col_q):
        N = b_row_q.shape[0]
        mm_out_dtype = out_dtype if out_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        res = torch._scaled_mm(
            a_q,
            b_col_q,
            scale_a=scale_a.contiguous(),
            scale_b=scale_b_row.view(1, N).contiguous(),
            out_dtype=mm_out_dtype,
            use_fast_accum=bool(use_fast_accum),
        )
        if isinstance(res, tuple):
            res = res[0]
        return res if res.dtype == out_dtype else res.to(dtype=out_dtype)

    # Safe fallback on CPU, sm_86 (cc < 8.9), or non-16-aligned M (e.g. T=1 decode):
    # uses the exact quantized e4m3 weights/activations and scales so numerical parity
    # and mutant tests exercise real FP8 quantization behavior everywhere.
    a_deq = a_q.float() * scale_a.float()
    b_deq = b_row_q.float() * scale_b_row.float()
    return torch.mm(a_deq, b_deq.t()).to(dtype=out_dtype)


@torch.library.custom_op("looped_engram::native_cached_fp8_linear_fwd", mutates_args=())
def _native_cached_fp8_linear_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_e4m3: torch.Tensor,
    w_scale: torch.Tensor,
    w_t_e4m3: torch.Tensor,
    w_t_scale: torch.Tensor,
    use_fast_accum: bool,
) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(-1, K)
    if x_2d.shape[0] == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)
    x_q, x_s = _quantize_rowwise_e4m3(x_2d)
    y_2d = _scaled_mm_or_fallback(x_q, w_e4m3, x_s, w_scale, x.dtype, bool(use_fast_accum))
    if bias is not None:
        b = bias if bias.dtype == y_2d.dtype else bias.to(dtype=y_2d.dtype)
        y_2d = y_2d + b
    return y_2d.view(*orig_shape[:-1], N)


@_native_cached_fp8_linear_fwd_op.register_fake
def _native_cached_fp8_linear_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_e4m3: torch.Tensor,
    w_scale: torch.Tensor,
    w_t_e4m3: torch.Tensor,
    w_t_scale: torch.Tensor,
    use_fast_accum: bool,
) -> torch.Tensor:
    N = weight.shape[0]
    return torch.empty((*x.shape[:-1], N), dtype=x.dtype, device=x.device)


@torch.library.custom_op("looped_engram::native_cached_fp8_linear_bwd", mutates_args=())
def _native_cached_fp8_linear_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    w_t_e4m3: torch.Tensor,
    w_t_scale: torch.Tensor,
    use_fast_accum: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    bias_dtype_code: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_x_shape = x.shape
    K = orig_x_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(-1, K)
    dy_2d = dy.reshape(-1, N)
    M = x_2d.shape[0]
    device = x.device
    b_dtype = (
        torch.bfloat16 if bias_dtype_code == 1 else (torch.float16 if bias_dtype_code == 2 else torch.float32)
    )

    if M == 0:
        return (
            torch.zeros_like(x) if needs_dx else torch.empty((0,), dtype=x.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros((N,), dtype=b_dtype, device=device) if needs_db else torch.empty((0,), dtype=b_dtype, device=device),
        )

    if needs_dx:
        # dX = dY @ W = dY @ (W^T)^T using cached row-major W_T_e4m3 [K, N].
        dy_q, dy_s = _quantize_rowwise_e4m3(dy_2d)
        dx_2d = _scaled_mm_or_fallback(dy_q, w_t_e4m3, dy_s, w_t_scale, x.dtype, bool(use_fast_accum))
        dx_out = dx_2d.view(orig_x_shape)
    else:
        dx_out = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw:
        # dW = dY^T @ X = (dY^T [N, M]) @ (X^T [K, M])^T with dynamic per-row FP8 scaling.
        dyt_q, dyt_s = _quantize_rowwise_e4m3(dy_2d.t().contiguous())
        xt_q, xt_s = _quantize_rowwise_e4m3(x_2d.t().contiguous())
        dw_out = _scaled_mm_or_fallback(dyt_q, xt_q, dyt_s, xt_s, weight.dtype, bool(use_fast_accum))
    else:
        dw_out = torch.empty((0,), dtype=weight.dtype, device=device)

    if needs_db:
        db_out = dy_2d.sum(dim=0, dtype=torch.float32).to(dtype=b_dtype).contiguous()
    else:
        db_out = torch.empty((0,), dtype=b_dtype, device=device)

    return dx_out, dw_out, db_out


@_native_cached_fp8_linear_bwd_op.register_fake
def _native_cached_fp8_linear_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    w_t_e4m3: torch.Tensor,
    w_t_scale: torch.Tensor,
    use_fast_accum: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    bias_dtype_code: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = weight.shape[0]
    b_dtype = (
        torch.bfloat16 if bias_dtype_code == 1 else (torch.float16 if bias_dtype_code == 2 else torch.float32)
    )
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if needs_dx
        else torch.empty((0,), dtype=x.dtype, device=x.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
        torch.empty((N,), dtype=b_dtype, device=weight.device)
        if needs_db
        else torch.empty((0,), dtype=b_dtype, device=weight.device),
    )


def _native_cached_fp8_linear_setup_context(ctx, inputs, output):
    x, weight, bias, _w_e4m3, _w_scale, w_t_e4m3, w_t_scale, use_fast_accum = inputs
    ctx.save_for_backward(x, weight, w_t_e4m3, w_t_scale)
    ctx.use_fast_accum = bool(use_fast_accum)
    ctx.has_bias = bias is not None
    if bias is None:
        ctx.bias_dtype_code = 0
    elif bias.dtype == torch.bfloat16:
        ctx.bias_dtype_code = 1
    elif bias.dtype == torch.float16:
        ctx.bias_dtype_code = 2
    else:
        ctx.bias_dtype_code = 0


def _native_cached_fp8_linear_backward(ctx, dy):
    x, weight, w_t_e4m3, w_t_scale = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = bool(ctx.needs_input_grad[2]) and ctx.has_bias
    if dy is None or not (needs_dx or needs_dw or needs_db):
        return (None,) * 8
    dx, dw, db = _native_cached_fp8_linear_bwd_op(
        dy,
        x,
        weight,
        w_t_e4m3,
        w_t_scale,
        ctx.use_fast_accum,
        needs_dx,
        needs_dw,
        needs_db,
        ctx.bias_dtype_code,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
    )


_native_cached_fp8_linear_fwd_op.register_autograd(
    _native_cached_fp8_linear_backward, setup_context=_native_cached_fp8_linear_setup_context
)


class NativeCachedFP8Linear(nn.Module):
    """Opt-in cached-weight FP8 Linear (`--fp8-backend native`, default off).

    Caches `W_e4m3` (`[out, in]`) + `W_scale` (`[out, 1]`) and `W_T_e4m3` (`[in, out]`) +
    `W_T_scale` (`[in, 1]`) as non-persistent buffers so `state_dict()` stays identical to
    `nn.Linear` and weight quantization is amortized across all R=4..8 loop passes and GA
    microsteps. Call `refresh_fp8_weights(model)` after each optimizer step (updates cached
    buffers in-place so captured CUDAGraph addresses stay valid).

    Uses dynamic rowwise activation scaling and `torch._scaled_mm(..., use_fast_accum=True)`
    wrapped in `@torch.library.custom_op` (0 graph breaks under `torch.compile`, safe
    simulated-FP8 fallback on CPU and CUDA sm_86).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        use_fast_accum: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_fast_accum = bool(use_fast_accum)

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), **factory_kwargs))
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.empty(self.out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        # Non-persistent FP8 weight caches: excluded from state_dict() for exact nn.Linear parity.
        self.register_buffer(
            "_w_e4m3",
            torch.empty((self.out_features, self.in_features), dtype=torch.float8_e4m3fn, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_w_scale",
            torch.ones((self.out_features, 1), dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_w_t_e4m3",
            torch.empty((self.in_features, self.out_features), dtype=torch.float8_e4m3fn, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_w_t_scale",
            torch.ones((self.in_features, 1), dtype=torch.float32, device=device),
            persistent=False,
        )
        self._cached_weight_version: int = -1
        self._cached_weight_ptr: int = -1
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        self.refresh_cache()

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, *, use_fast_accum: bool = True
    ) -> "NativeCachedFP8Linear":
        """Wrap an existing `nn.Linear` sharing its exact weight & bias Parameters."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            use_fast_accum=use_fast_accum,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        mod.refresh_cache()
        return mod

    @torch.no_grad()
    def refresh_cache(self) -> None:
        """Re-quantize `weight` into cached `W_e4m3` + `W_T_e4m3` buffers in-place (CUDAGraph-safe)."""
        w = self.weight.detach()
        w_q, w_s = _quantize_rowwise_e4m3(w)
        wt_q, wt_s = _quantize_rowwise_e4m3(w.t().contiguous())

        def _copy_or_replace(attr: str, src: torch.Tensor) -> None:
            buf = getattr(self, attr)
            if buf.shape == src.shape and buf.dtype == src.dtype and buf.device == src.device:
                buf.copy_(src)
            else:
                setattr(self, attr, src)

        _copy_or_replace("_w_e4m3", w_q)
        _copy_or_replace("_w_scale", w_s)
        _copy_or_replace("_w_t_e4m3", wt_q)
        _copy_or_replace("_w_t_scale", wt_s)
        self._cached_weight_version = int(self.weight._version)
        self._cached_weight_ptr = int(self.weight.data_ptr())

    def _maybe_refresh_cache(self) -> None:
        # Outside torch.compile and CUDA graph capture, auto-refresh if weight mutated
        # (e.g. optimizer.step() or load_state_dict() called before refresh_fp8_weights()).
        if torch.compiler.is_compiling():
            return
        if self.weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if (
            self._cached_weight_version != int(self.weight._version)
            or self._cached_weight_ptr != int(self.weight.data_ptr())
            or self._w_e4m3.device != self.weight.device
        ):
            self.refresh_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._maybe_refresh_cache()
        return _native_cached_fp8_linear_fwd_op(
            x,
            self.weight,
            self.bias,
            self._w_e4m3,
            self._w_scale,
            self._w_t_e4m3,
            self._w_t_scale,
            self.use_fast_accum,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, use_fast_accum={self.use_fast_accum}"
        )


def refresh_fp8_weights(model: nn.Module) -> int:
    """Post-step hook: refresh cached FP8 weights for every `NativeCachedFP8Linear` in `model`."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, NativeCachedFP8Linear):
            mod.refresh_cache()
            count += 1
    return count


def _replace_submodule(root: nn.Module, fqn: str, new_mod: nn.Module) -> None:
    parts = fqn.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def convert_to_native_fp8_training(
    model: nn.Module,
    *,
    min_dim: int = 192,
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
    use_fast_accum: bool = True,
) -> dict[str, Any]:
    """Convert eligible `nn.Linear` modules in-place to `NativeCachedFP8Linear`."""
    audit = audit_fp8_layers(
        model,
        min_dim=min_dim,
        require_32_aligned=require_32_aligned,
        guard_down_proj=guard_down_proj,
    )
    to_replace: list[tuple[str, nn.Linear]] = []
    for fqn, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and should_convert_to_fp8(
            mod,
            fqn,
            min_dim=min_dim,
            require_32_aligned=require_32_aligned,
            guard_down_proj=guard_down_proj,
        ):
            to_replace.append((fqn, mod))
    for fqn, mod in to_replace:
        _replace_submodule(
            model, fqn, NativeCachedFP8Linear.from_linear(mod, use_fast_accum=use_fast_accum)
        )
    return {
        "backend": "native",
        "recipe": "rowwise",
        "converted": len(to_replace),
        "skipped": audit["skipped"],
        "aligned_16": audit["aligned_16"],
        "aligned_32": audit["aligned_32"],
    }


def apply_fp8_training(
    model: nn.Module,
    recipe: str = "tensorwise",
    min_dim: int = 192,
    require_32_aligned: bool = False,
    guard_down_proj: bool = False,
    backend: str = "torchao",
    use_fast_accum: bool = True,
) -> dict[str, Any]:
    """Convert eligible transformer nn.Linear layers in-place to FP8 linear modules.

    Supports `backend="torchao"` (default) and opt-in `backend="native"`
    (`NativeCachedFP8Linear` with cached `W_e4m3`/`W_T_e4m3` + `refresh_fp8_weights()`).
    Call BEFORE `torch.compile` and BEFORE CUDA Graph capture so FP8 linears compose
    cleanly with TorchInductor and static CUDA graphs.
    """
    if recipe not in VALID_FP8_RECIPES:
        raise ValueError(
            f"Unknown FP8 recipe {recipe!r}. Expected one of {VALID_FP8_RECIPES}."
        )
    if backend not in VALID_FP8_BACKENDS:
        raise ValueError(
            f"Unknown FP8 backend {backend!r}. Expected one of {VALID_FP8_BACKENDS}."
        )
    has_cuda_param = any(p.is_cuda for p in model.parameters())
    if has_cuda_param:
        cap = torch.cuda.get_device_capability()
        if cap < (8, 9):
            raise RuntimeError(
                f"--fp8 requires CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell), "
                f"got sm_{cap[0]}{cap[1]}"
            )

    if backend == "native":
        return convert_to_native_fp8_training(
            model,
            min_dim=min_dim,
            require_32_aligned=require_32_aligned,
            guard_down_proj=guard_down_proj,
            use_fast_accum=use_fast_accum,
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
        "backend": "torchao",
        "recipe": recipe,
        "converted": audit["converted"],
        "skipped": audit["skipped"],
        "aligned_16": audit["aligned_16"],
        "aligned_32": audit["aligned_32"],
    }
