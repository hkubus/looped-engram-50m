"""Optional Blackwell FP8 / MXFP8 linear training helper via torchao, native cached-W, or MXFP8.

Converts eligible transformer backbone nn.Linear layers (explicit allowlist: `*.qkv_proj`,
`*.o_proj`, `*.gate_up_proj`, `*.down_proj`) to dynamic FP8 (`tensorwise` or `rowwise`)
while strictly excluding `lm_head`, embeddings (`emb_proj_*`), `attn_gate_proj`,
`PreludeGate`, DeltaLoop gates, and Engram PLE projections where FP8 hurts quality or adds
overhead on small shapes.

Three backends are supported (`VALID_FP8_BACKENDS = ("torchao", "native", "mxfp8")`):
  - `torchao` (default): `torchao.float8.Float8Linear`.
  - `native` (opt-in, `--fp8-backend native`): `NativeCachedFP8Linear` caching `W_e4m3` and
    `W_T_e4m3` once per optimizer step (`refresh_fp8_weights(model)`) to amortize weight
    quantization across R=4..8 loop reuses. Uses fused single-pass Triton rowwise E4M3
    quantization (`3 B/elem`) + tiled SMEM transpose-quant (`5 B/elem`) on CUDA (with
    clean CPU fallbacks), Stage-A sawtooth-safe BF16 `dW` by default, opt-in Stage-B FP8
    `dW` with software Stochastic Rounding (`~19 SASS/pair`, unbiased on `sm_120` which
    lacks `cvt.rs`), and opt-in persistent FP32 `_dw_acc` (`beta=1` across `R=4 x GA`).
  - `mxfp8` (opt-in, `--fp8-backend mxfp8`): `MXFP8Linear` using OCP `1x32 e8m0` block-
    scaled E4M3 via Triton `tl.dot_scaled` (`kind::mxf8f6f4`, 4x BF16 rate on `sm_120`),
    with graceful fallback to fused rowwise `_scaled_mm` on CUDA when `tl.dot_scaled` is
    unavailable and exact simulated `1x32 e8m0` fallback on CPU.

`sm_86` Guard:
  - `apply_fp8_training(...)` rejects CUDA devices with compute capability `< (8, 9)`
    (e.g. RTX 3080 `sm_86`) by default to prevent silent slowdowns in production training.
  - Pass `allow_sm86_fallback=True` with `backend in ("native", "mxfp8")` to explicitly
    opt into simulated-FP8 execution on `sm_86` for parity debugging; standalone
    `NativeCachedFP8Linear` / `MXFP8Linear` modules also fall back cleanly on CPU / `sm_86`
    or non-16-aligned shapes (e.g. `T=1` decode).

Pass 2B: `rowwise` is the recommended default for looped (R>1) models -- per-row
scaling is substantially more stable than `tensorwise` when the same weights are
applied R times per forward (looped weight sharing amplifies tensorwise scale error).
"""

from __future__ import annotations

import weakref
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

VALID_FP8_RECIPES = ("tensorwise", "rowwise")
VALID_FP8_BACKENDS = ("torchao", "native", "mxfp8")
VALID_FP8_DW_MODES = ("bf16", "fp8_sr", "fp8_rne")
VALID_STALE_WEIGHT_POLICIES = ("error", "refresh", "ignore")

FP8_E4M3_MAX: float = 448.0
FP8_MIN_SCALE: float = 1e-12
MXFP8_BLOCK_SIZE: int = 32
MXFP8_E8M0_BIAS: int = 127
MXFP8_MIN_SCALE: float = 2.0 ** -126  # 1.17549435e-38 (e8m0 byte = 1)

_DW_MODE_TO_CODE = {"bf16": 0, "fp8_sr": 1, "fp8_rne": 2}
_CODE_TO_DW_MODE = {0: "bf16", 1: "fp8_sr", 2: "fp8_rne"}


def has_triton_fp8_ops() -> bool:
    """Return True when Triton is importable for fused FP8 quant / transpose-quant kernels."""
    return bool(HAS_TRITON)


_ORIG_GET_DEVICE_CAPABILITY = torch.cuda.get_device_capability
_CUDA_CAP_CACHE: dict[int, Tuple[int, int]] = {}
_CUDA_MM_OUT_DTYPE_CACHE: dict[Tuple[int, torch.dtype, torch.dtype], bool] = {}


def _get_cuda_device_capability(device) -> Tuple[int, int]:
    """Cached `torch.cuda.get_device_capability` that bypasses cache when monkeypatched."""
    cur_fn = torch.cuda.get_device_capability
    if cur_fn is not _ORIG_GET_DEVICE_CAPABILITY:
        return tuple(cur_fn(device))
    if isinstance(device, torch.device):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    elif device is None:
        dev_idx = torch.cuda.current_device()
    else:
        dev_idx = torch.device(device).index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
    dev_idx = int(dev_idx)
    cap = _CUDA_CAP_CACHE.get(dev_idx)
    if cap is None:
        cap = tuple(cur_fn(dev_idx))
        _CUDA_CAP_CACHE[dev_idx] = cap
    return cap


def _cuda_mm_out_dtype_supported(
    device: torch.device, in_dtype: torch.dtype, out_dtype: torch.dtype
) -> bool:
    """One-time probe for CUDA `torch.mm(..., out_dtype=...)` support (avoids FP16 GradScaler overflow)."""
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    key = (dev_idx, in_dtype, out_dtype)
    cached = _CUDA_MM_OUT_DTYPE_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling() or (
        hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    try:
        a = torch.zeros((16, 16), dtype=in_dtype, device=device)
        b = torch.zeros((16, 16), dtype=in_dtype, device=device)
        out = torch.mm(a, b, out_dtype=out_dtype)
        ok = out.dtype == out_dtype
    except Exception:
        ok = False
    _CUDA_MM_OUT_DTYPE_CACHE[key] = ok
    return ok


def _mm_stage_a_dw(
    dy_2d: torch.Tensor, x_2d: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Stage-A dW = dY^T @ X keeping activations in x_2d.dtype (BF16/FP16 TC) and outputting out_dtype."""
    dy_w = dy_2d if dy_2d.dtype == x_2d.dtype else dy_2d.to(dtype=x_2d.dtype)
    if (
        x_2d.is_cuda
        and out_dtype == torch.float32
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and _cuda_mm_out_dtype_supported(x_2d.device, x_2d.dtype, out_dtype)
    ):
        return torch.mm(dy_w.t(), x_2d, out_dtype=out_dtype)
    dw_out = torch.mm(dy_w.t(), x_2d)
    if dw_out.dtype != out_dtype:
        dw_out = dw_out.to(dtype=out_dtype)
    return dw_out


def _cuda_fp8_cap_ok(device) -> bool:
    """True when `device` is a CUDA GPU with compute capability >= (8, 9) (Ada/Hopper/Blackwell).

    Triton `fp8e4nv` codegen is unavailable on Ampere sm_86 (RTX 3080): compiling a
    `tl.float8e4nv` kernel there raises `CompilationError`. All fused FP8 Triton paths
    must gate on this capability and fall back to exact simulated-FP8 PyTorch ops.
    """
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return _get_cuda_device_capability(device) >= (8, 9)
    except Exception:
        return False


def _triton_fp8_supported(device) -> bool:
    """True when fused Triton FP8 kernels can safely compile/run on `device`."""
    return bool(HAS_TRITON and _cuda_fp8_cap_ok(device))


def has_triton_dot_scaled() -> bool:
    """Return True when Triton exposes `tl.dot_scaled` for `sm_120` MXFP8 (`kind::mxf8f6f4`)."""
    return bool(HAS_TRITON and tl is not None and hasattr(tl, "dot_scaled"))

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


# =============================================================================
# Software Stochastic Rounding (E4M3fn) & Fused Triton FP8 / MXFP8 Kernels
# =============================================================================
# sm_120 (RTX PRO 6000 / 5090 Blackwell) has NO hardware `cvt.rs` instruction
# (ptxas rejects `.rs` on sm_110a/sm_120a). Software E4M3 SR (~19 SASS/pair in
# Triton) computes exact E4M3 ULP via exponent bit-ops:
#   ulp = max(2^(exp(|x|) - 3), 2^-9)
# adds u * ulp with u ~ Uniform[0, 1), and floors magnitude onto the E4M3 grid
# (masking the lower 20 FP32 mantissa bits for normals >= 2^-6, or floor(y*512)/512
# for subnormals < 2^-6). This is unbiased (E[SR(x)] == x) across the entire
# E4M3fn range including subnormals and the subnormal/normal knee at 2^-6.

_E4M3_NORM_MIN: float = 2.0 ** -6  # 0.015625 (smallest normal E4M3fn)
_E4M3_SUBNORM_INV: float = 512.0  # 2^9 (1 / min subnormal ULP)
_E4M3_SUBNORM_ULP: float = 2.0 ** -9  # 1 / 512.0
_E4M3_SUBNORM_ULP_I32: int = 0x3B000000  # IEEE754 bits of float32(2^-9)
_FP32_EXP_MASK: int = 0x7F800000
_FP32_EXP_SHIFT_3: int = 0x01800000  # 3 << 23
_FP32_E4M3_MANT_MASK: int = -1048576  # 0xFFF00000 as signed int32 (keep sign+exp+top 3 mant bits)


def _stochastic_round_f32_to_e4m3_cpu(
    x_f32: torch.Tensor, sr_seed: int = 0
) -> torch.Tensor:
    """Bit-exact unbiased software stochastic rounding FP32 -> E4M3fn (CPU / non-Triton fallback)."""
    x_c = x_f32.float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    mag = x_c.abs()
    mag_i32 = mag.view(torch.int32)
    exp_i32 = mag_i32 & _FP32_EXP_MASK
    ulp_i32 = torch.clamp(exp_i32 - _FP32_EXP_SHIFT_3, min=_E4M3_SUBNORM_ULP_I32)
    ulp = ulp_i32.view(torch.float32)

    # Deterministic 16-bit uniform u in [0, 1) keyed by (sr_seed, element index)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(sr_seed) & 0x7FFFFFFF)
    r_u16 = torch.randint(0, 65536, x_c.shape, generator=gen, dtype=torch.int32)
    if x_c.device.type != "cpu":
        r_u16 = r_u16.to(device=x_c.device)
    u = r_u16.to(torch.float32) * (1.0 / 65536.0)

    y = mag + u * ulp
    y_norm = (y.view(torch.int32) & _FP32_E4M3_MANT_MASK).view(torch.float32)
    y_sub = torch.floor(y * _E4M3_SUBNORM_INV) * _E4M3_SUBNORM_ULP
    y_q = torch.where(y >= _E4M3_NORM_MIN, y_norm, y_sub).clamp(max=FP8_E4M3_MAX)
    signed_q = torch.where(x_c < 0.0, -y_q, y_q)
    return signed_q.to(torch.float8_e4m3fn)


def _quantize_rowwise_e4m3_cpu(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU / non-Triton dynamic per-row FP8 E4M3 quantization: [M, K] -> ([M, K] e4m3fn, [M, 1] fp32)."""
    # P2-6: keep fp64 inputs in fp64 for the scale/divide (avoid silent fp32 downcast);
    # returned scales remain fp32 like the CUDA kernels.
    c_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    xf = x_2d.to(c_dtype)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale_c = (amax / FP8_E4M3_MAX).clamp(min=FP8_MIN_SCALE)
    scaled = xf * (1.0 / scale_c)
    if use_sr:
        x_q = _stochastic_round_f32_to_e4m3_cpu(scaled.float(), sr_seed=sr_seed)
    else:
        x_q = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q.contiguous(), scale_c.to(torch.float32).contiguous()


def _transpose_quantize_rowwise_e4m3_cpu(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU / non-Triton transpose + per-row FP8 E4M3 quantization: [M, K] -> ([K, M] e4m3fn, [K, 1] fp32)."""
    return _quantize_rowwise_e4m3_cpu(x_2d.t().contiguous(), use_sr=use_sr, sr_seed=sr_seed)


def _e8m0_scale_from_amax_cpu(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute OCP MXFP8 E8M0 uint8 scale byte `u` (`2^(u-127) >= amax/448`) and exact `inv_scale` fp32."""
    req_raw = amax.float() / FP8_E4M3_MAX
    req_raw_i32 = req_raw.view(torch.int32)
    is_nf = (req_raw_i32 & 0x7F800000) == 0x7F800000
    req = req_raw.clamp(min=MXFP8_MIN_SCALE)
    req_i32 = req.view(torch.int32)
    e8m0_fin = ((req_i32 + 0x007FFFFF) >> 23).clamp(1, 253)
    e8m0_i32 = torch.where(is_nf, torch.full_like(e8m0_fin, 255), e8m0_fin)
    inv_scale_fin = ((254 - e8m0_fin) << 23).view(torch.float32)
    inv_scale = torch.where(is_nf, torch.full_like(inv_scale_fin, float("nan")), inv_scale_fin)
    return e8m0_i32.to(torch.uint8), inv_scale


def _e8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode OCP E8M0 uint8 exponent bytes (`255->NaN`, `0->2^-127`, else `2^(u - 127)`)."""
    u = scale_u8.to(torch.int32)
    bits = torch.where(
        u == 255,
        torch.full_like(u, 0x7FC00000),
        torch.where(u == 0, torch.full_like(u, 0x00400000), u << 23),
    )
    return bits.view(torch.float32)


def _quantize_mxfp8_1x32_cpu(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU / non-Triton OCP MXFP8 `1x32 e8m0` block quantization.

    Args:
        x_2d: [M, K] with K % 32 == 0.
    Returns:
        x_q: [M, K] float8_e4m3fn contiguous
        scales_u8: [M, K // 32] uint8 (E8M0 biased-127 power-of-2 scales) contiguous
    """
    M, K = x_2d.shape
    if K % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 1x32 quantization requires K % 32 == 0, got K={K}")
    G = K // MXFP8_BLOCK_SIZE
    c_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    xf = x_2d.to(c_dtype).reshape(M, G, MXFP8_BLOCK_SIZE)
    amax = xf.abs().amax(dim=-1)  # [M, G]
    scales_u8, inv_scale = _e8m0_scale_from_amax_cpu(amax)
    scaled = xf * inv_scale.unsqueeze(-1)
    if use_sr:
        x_q = _stochastic_round_f32_to_e4m3_cpu(scaled.float(), sr_seed=sr_seed).reshape(M, K)
    else:
        x_q = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(M, K)
    return x_q.contiguous(), scales_u8.contiguous()


def _transpose_quantize_mxfp8_1x32_cpu(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU / non-Triton transpose + MXFP8 `1x32 e8m0` quantization: [M, K] -> ([K, M], [K, M // 32])."""
    return _quantize_mxfp8_1x32_cpu(x_2d.t().contiguous(), use_sr=use_sr, sr_seed=sr_seed)


if HAS_TRITON:

    @triton.jit
    def _tl_nan_max(a, b):
        """NaN-propagating maximum matching `torch.maximum` (P2-5)."""
        return tl.where((a != a) | (b != b), a + b, tl.maximum(a, b))

    @triton.jit
    def _tl_nan_clamp(x, lo, hi):
        """NaN-propagating clamp matching `torch.clamp` (P2-5)."""
        return tl.where(x != x, x, tl.minimum(tl.maximum(x, lo), hi))

    @triton.jit
    def _tl_nan_amax(x, axis: tl.constexpr):
        """NaN-propagating `max(|x|)` matching PyTorch `amax` (P2-6).

        Triton `tl.max` defaults to `propagate_nan=NONE` and silently drops NaNs;
        detect NaN explicitly so the following `_tl_nan_max` sees it and matches the
        CPU quantization path (NaN-poisoned scale / row like `torch.amax`).
        """
        amax = tl.max(tl.abs(x), axis=axis).to(tl.float32)
        has_nan = tl.max((x != x).to(tl.int32), axis=axis) > 0
        nan_f32 = tl.full((), float("nan"), tl.float32)
        return tl.where(has_nan, nan_f32, amax).to(tl.float32)

    @triton.jit
    def _triton_sr_f32_to_e4m3(x_f32, sr_seed, offs):
        """Software unbiased FP32 -> E4M3fn stochastic rounding (~19 SASS/pair on sm_120)."""
        x_c = _tl_nan_clamp(x_f32.to(tl.float32), -448.0, 448.0).to(tl.float32)
        mag = tl.abs(x_c).to(tl.float32)
        mag_i32 = mag.to(tl.int32, bitcast=True)
        exp_i32 = (mag_i32 & 0x7F800000).to(tl.int32)
        ulp_i32 = tl.maximum(exp_i32 - 0x01800000, 0x3B000000).to(tl.int32)
        ulp = ulp_i32.to(tl.float32, bitcast=True)
        r_i32 = tl.randint(sr_seed, offs)
        u = (r_i32 & 0xFFFF).to(tl.float32) * (1.0 / 65536.0)
        y = (mag + u * ulp).to(tl.float32)
        y_norm_i32 = (y.to(tl.int32, bitcast=True) & (-1048576)).to(tl.int32)
        y_norm = y_norm_i32.to(tl.float32, bitcast=True)
        y_sub = tl.floor(y * 512.0) * (1.0 / 512.0)
        y_q = tl.minimum(tl.where(y >= 0.015625, y_norm, y_sub), 448.0)
        signed_q = tl.where(x_c < 0.0, -y_q, y_q)
        return tl.where(x_c != x_c, x_c, signed_q).to(tl.float8e4nv)

    @triton.jit
    def _triton_quantize_rowwise_e4m3_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        sr_seed,
        BLOCK_K: tl.constexpr,
        USE_SR: tl.constexpr,
    ):
        """Fused single-pass rowwise E4M3 quantizer (3 B/elem: 2B BF16 read + 1B E4M3 write)."""
        row = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        mask = offs_k < K
        x = tl.load(
            X_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
        ).to(tl.float32)
        amax = _tl_nan_amax(x, 0)
        scale = _tl_nan_max(amax / 448.0, tl.full((), 1e-12, tl.float32)).to(tl.float32)
        inv_scale = 1.0 / scale
        tl.store(S_ptr + row, scale)
        scaled = x * inv_scale
        if USE_SR:
            q = _triton_sr_f32_to_e4m3(scaled, sr_seed, row * K + offs_k)
        else:
            q = _tl_nan_clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + row * stride_qm + offs_k * stride_qk, q, mask=mask)

    @triton.jit
    def _triton_quantize_rowwise_e4m3_largek_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        sr_seed,
        BLOCK_K: tl.constexpr,
        USE_SR: tl.constexpr,
    ):
        """Multi-chunk fallback rowwise E4M3 quantizer for K > 4096 (single launch, zero intermediates)."""
        row = tl.program_id(0)
        amax = tl.full((), 0.0, dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            x = tl.load(
                X_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
            ).to(tl.float32)
            amax = _tl_nan_max(amax, _tl_nan_amax(x, 0)).to(tl.float32)
        scale = _tl_nan_max(amax / 448.0, tl.full((), 1e-12, tl.float32)).to(tl.float32)
        inv_scale = 1.0 / scale
        tl.store(S_ptr + row, scale)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            x = tl.load(
                X_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
            ).to(tl.float32)
            scaled = x * inv_scale
            if USE_SR:
                q = _triton_sr_f32_to_e4m3(scaled, sr_seed, row * K + offs_k)
            else:
                q = _tl_nan_clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(Q_ptr + row * stride_qm + offs_k * stride_qk, q, mask=mask)

    @triton.jit
    def _triton_col_amax_kernel(
        X_ptr,
        AMAX_I32_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Pass 1 of tiled SMEM transpose-quant: reduce column-wise abs max (2 B/elem)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        col_amax = _tl_nan_amax(x, 0).to(tl.float32)
        tl.atomic_max(
            AMAX_I32_ptr + offs_k,
            col_amax.to(tl.int32, bitcast=True),
            mask=offs_k < K,
        )

    @triton.jit
    def _triton_transpose_quantize_e4m3_kernel(
        X_ptr,
        AMAX_I32_ptr,
        OUT_ptr,
        S_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_out_k,
        stride_out_m,
        sr_seed,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_SR: tl.constexpr,
    ):
        """Pass 2 of tiled SMEM transpose-quant (2B read + 1B transposed write = 5 B/elem total)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        k_mask = offs_k < K
        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = (
            tl.load(AMAX_I32_ptr + offs_k, mask=k_mask, other=0)
            .to(tl.int32)
            .to(tl.float32, bitcast=True)
        )
        scale = _tl_nan_max(amax / 448.0, tl.full((), 1e-12, tl.float32)).to(tl.float32)
        inv_scale = 1.0 / scale
        if pid_m == 0:
            tl.store(S_ptr + offs_k, scale, mask=k_mask)
        scaled = x * inv_scale[None, :]
        if USE_SR:
            q = _triton_sr_f32_to_e4m3(
                scaled, sr_seed, offs_m[:, None] * K + offs_k[None, :]
            )
        else:
            q = _tl_nan_clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
        q_t = tl.trans(q)
        tl.store(
            OUT_ptr + offs_k[:, None] * stride_out_k + offs_m[None, :] * stride_out_m,
            q_t,
            mask=k_mask[:, None] & m_mask[None, :],
        )

    @triton.jit
    def _triton_quantize_mxfp8_1x32_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        K,
        G,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_sm,
        stride_sg,
        sr_seed,
        BLOCK_G: tl.constexpr,
        USE_SR: tl.constexpr,
    ):
        """Fused single-pass MXFP8 `1x32 e8m0` quantizer (3.03 B/elem)."""
        row = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        offs_e = tl.arange(0, 32)
        g_mask = offs_g < G
        offs_k = offs_g[:, None] * 32 + offs_e[None, :]
        k_mask = g_mask[:, None] & (offs_k < K)
        x = tl.load(
            X_ptr + row * stride_xm + offs_k * stride_xk, mask=k_mask, other=0.0
        ).to(tl.float32)
        amax = _tl_nan_amax(x, 1)
        min_scale = tl.full((), 1.17549435e-38, tl.float32)
        req = _tl_nan_max(amax / 448.0, min_scale).to(tl.float32)
        req_i32 = req.to(tl.int32, bitcast=True)
        is_nf = (req_i32 & 0x7F800000) == 0x7F800000
        e8m0_i32 = tl.where(
            is_nf,
            255,
            tl.minimum(tl.maximum((req_i32 + 0x007FFFFF) >> 23, 1), 253),
        ).to(tl.int32)
        inv_scale_bits = ((254 - e8m0_i32) << 23).to(tl.int32)
        inv_scale = tl.where(
            is_nf,
            tl.full((), float("nan"), tl.float32),
            inv_scale_bits.to(tl.float32, bitcast=True),
        ).to(tl.float32)
        scaled = x * inv_scale[:, None]
        if USE_SR:
            q = _triton_sr_f32_to_e4m3(scaled, sr_seed, row * K + offs_k)
        else:
            q = _tl_nan_clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + row * stride_qm + offs_k * stride_qk, q, mask=k_mask)
        tl.store(
            S_ptr + row * stride_sm + offs_g * stride_sg,
            e8m0_i32.to(tl.uint8),
            mask=g_mask,
        )

    @triton.jit
    def _triton_transpose_quantize_mxfp8_1x32_kernel(
        X_ptr,
        OUT_ptr,
        S_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_out_k,
        stride_out_m,
        stride_sk,
        stride_sg,
        sr_seed,
        USE_SR: tl.constexpr,
    ):
        """Single-pass 32x32 tiled transpose + MXFP8 `1x32 e8m0` quantizer (3.03 B/elem)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * 32 + tl.arange(0, 32)
        offs_k = pid_k * 32 + tl.arange(0, 32)
        m_mask = offs_m < M
        k_mask = offs_k < K
        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_t = tl.trans(x)  # [32 (K), 32 (M)]
        amax = _tl_nan_amax(x_t, 1)
        min_scale = tl.full((), 1.17549435e-38, tl.float32)
        req = _tl_nan_max(amax / 448.0, min_scale).to(tl.float32)
        req_i32 = req.to(tl.int32, bitcast=True)
        is_nf = (req_i32 & 0x7F800000) == 0x7F800000
        e8m0_i32 = tl.where(
            is_nf,
            255,
            tl.minimum(tl.maximum((req_i32 + 0x007FFFFF) >> 23, 1), 253),
        ).to(tl.int32)
        inv_scale_bits = ((254 - e8m0_i32) << 23).to(tl.int32)
        inv_scale = tl.where(
            is_nf,
            tl.full((), float("nan"), tl.float32),
            inv_scale_bits.to(tl.float32, bitcast=True),
        ).to(tl.float32)
        scaled = x_t * inv_scale[:, None]
        if USE_SR:
            q_t = _triton_sr_f32_to_e4m3(
                scaled, sr_seed, offs_k[:, None] * M + offs_m[None, :]
            )
        else:
            q_t = _tl_nan_clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            OUT_ptr + offs_k[:, None] * stride_out_k + offs_m[None, :] * stride_out_m,
            q_t,
            mask=k_mask[:, None] & m_mask[None, :],
        )
        tl.store(
            S_ptr + offs_k * stride_sk + pid_m * stride_sg,
            e8m0_i32.to(tl.uint8),
            mask=k_mask,
        )

    @triton.jit
    def _triton_mxfp8_dot_scaled_kernel(
        A_ptr,
        AS_ptr,
        B_ptr,
        BS_ptr,
        C_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_asm,
        stride_ask,
        stride_bn,
        stride_bk,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        beta,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BETA: tl.constexpr,
    ):
        """sm_120 MXFP8 GEMM via `tl.dot_scaled` (`kind::mxf8f6f4`, 4x BF16 peak).

        Computes `C [M, N] = (A_q, A_s) @ (B_row_q, B_s)^T (+ beta * C)` with
        `A_s [M, K//32]` and `B_s [N, K//32]` in uint8 E8M0 (note `rhs_scale` is
        NOT transposed per Triton `tl.dot_scaled` contract).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_scale_cols = K // 32

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            offs_ks = (k0 // 32) + tl.arange(0, BLOCK_K // 32)
            k_mask = offs_k < K
            ks_mask = offs_ks < num_scale_cols
            a = tl.load(
                A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_s = tl.load(
                AS_ptr + offs_m[:, None] * stride_asm + offs_ks[None, :] * stride_ask,
                mask=m_mask[:, None] & ks_mask[None, :],
                other=127,
            )
            b = tl.load(
                B_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            b_s = tl.load(
                BS_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk,
                mask=n_mask[:, None] & ks_mask[None, :],
                other=127,
            )
            acc = tl.dot_scaled(a, a_s, "e4m3", b, b_s, "e4m3", acc=acc)

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = m_mask[:, None] & n_mask[None, :]
        if USE_BETA:
            prev = tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc + beta * prev
        tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _triton_fp8_dw_beta_accum_kernel(
        DYT_ptr,
        DYTS_ptr,
        XT_ptr,
        XTS_ptr,
        DW_ptr,
        N,
        K,
        M,
        stride_dyt_n,
        stride_dyt_m,
        stride_xt_k,
        stride_xt_m,
        stride_dw_n,
        stride_dw_k,
        beta,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_BETA: tl.constexpr,
    ):
        """Fused FP8 dW GEMM with direct FP32 `beta` accumulation into persistent `_dw_acc`."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        n_mask = offs_n < N
        k_mask = offs_k < K
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            m_mask = offs_m < M
            a = tl.load(
                DYT_ptr + offs_n[:, None] * stride_dyt_n + offs_m[None, :] * stride_dyt_m,
                mask=n_mask[:, None] & m_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                XT_ptr + offs_k[:, None] * stride_xt_k + offs_m[None, :] * stride_xt_m,
                mask=k_mask[:, None] & m_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.float32)
        dyt_s = tl.load(DYTS_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        xt_s = tl.load(XTS_ptr + offs_k, mask=k_mask, other=1.0).to(tl.float32)
        acc = acc * (dyt_s[:, None] * xt_s[None, :])
        dw_ptrs = DW_ptr + offs_n[:, None] * stride_dw_n + offs_k[None, :] * stride_dw_k
        dw_mask = n_mask[:, None] & k_mask[None, :]
        if USE_BETA:
            prev = tl.load(dw_ptrs, mask=dw_mask, other=0.0).to(tl.float32)
            acc = acc + beta * prev
        tl.store(dw_ptrs, acc, mask=dw_mask)


def _quantize_rowwise_e4m3_cuda(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass Triton rowwise E4M3 quantization on CUDA (`3 B/elem`, zero eager quant ops)."""
    if x_2d.dtype == torch.float64 or not _triton_fp8_supported(x_2d.device):
        # P2-6 + sm_86 guard: route fp64 and unsupported devices (cc < 8.9 / no Triton)
        # to the exact PyTorch path so direct callers match the public dispatcher.
        return _quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    M, K = x_2d.shape
    q_out = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_2d.device)
    s_out = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
    if M == 0 or K == 0:
        return q_out, s_out
    if K <= 4096:
        block_k = triton.next_power_of_2(max(K, 16))
        num_warps = 4 if block_k <= 1024 else 8
        _triton_quantize_rowwise_e4m3_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            int(sr_seed),
            BLOCK_K=block_k,
            USE_SR=bool(use_sr),
            num_warps=num_warps,
        )
    else:
        _triton_quantize_rowwise_e4m3_largek_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            int(sr_seed),
            BLOCK_K=4096,
            USE_SR=bool(use_sr),
            num_warps=8,
        )
    return q_out, s_out


def _transpose_quantize_rowwise_e4m3_cuda(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused tiled SMEM transpose + rowwise E4M3 quantization on CUDA (`5 B/elem`, zero `.t().contiguous()`)."""
    if x_2d.dtype == torch.float64 or not _triton_fp8_supported(x_2d.device):
        # P2-6 + sm_86 guard: route fp64 and unsupported devices to the exact PyTorch path.
        return _transpose_quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    M, K = x_2d.shape
    out_q = torch.empty((K, M), dtype=torch.float8_e4m3fn, device=x_2d.device)
    out_s = torch.empty((K, 1), dtype=torch.float32, device=x_2d.device)
    if M == 0 or K == 0:
        return out_q, out_s
    amax_i32 = torch.zeros((K,), dtype=torch.int32, device=x_2d.device)
    block_m = 64
    block_k = 64
    grid = (triton.cdiv(M, block_m), triton.cdiv(K, block_k))
    _triton_col_amax_kernel[grid](
        x_2d,
        amax_i32,
        M,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_warps=4,
    )
    _triton_transpose_quantize_e4m3_kernel[grid](
        x_2d,
        amax_i32,
        out_q,
        out_s,
        M,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        out_q.stride(0),
        out_q.stride(1),
        int(sr_seed),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        USE_SR=bool(use_sr),
        num_warps=4,
    )
    return out_q, out_s


def _quantize_mxfp8_1x32_cuda(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass Triton MXFP8 `1x32 e8m0` quantizer on CUDA (`3.03 B/elem`)."""
    if x_2d.dtype == torch.float64 or not _triton_fp8_supported(x_2d.device):
        # P2-6 + sm_86 guard: route fp64 and unsupported devices to the exact PyTorch path.
        return _quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    M, K = x_2d.shape
    if K % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 1x32 quantization requires K % 32 == 0, got K={K}")
    G = K // MXFP8_BLOCK_SIZE
    q_out = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_2d.device)
    s_out = torch.empty((M, G), dtype=torch.uint8, device=x_2d.device)
    if M == 0 or K == 0:
        return q_out, s_out
    block_g = 4 if G >= 4 else 1
    grid = (M, triton.cdiv(G, block_g))
    _triton_quantize_mxfp8_1x32_kernel[grid](
        x_2d,
        q_out,
        s_out,
        K,
        G,
        x_2d.stride(0),
        x_2d.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        s_out.stride(0),
        s_out.stride(1),
        int(sr_seed),
        BLOCK_G=block_g,
        USE_SR=bool(use_sr),
        num_warps=4,
    )
    return q_out, s_out


def _transpose_quantize_mxfp8_1x32_cuda(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass 32x32 tiled transpose + MXFP8 `1x32 e8m0` quantizer on CUDA (`3.03 B/elem`)."""
    if x_2d.dtype == torch.float64 or not _triton_fp8_supported(x_2d.device):
        # P2-6 + sm_86 guard: route fp64 and unsupported devices to the exact PyTorch path.
        return _transpose_quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    M, K = x_2d.shape
    if M % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 transpose-quant requires M % 32 == 0, got M={M}")
    G = M // MXFP8_BLOCK_SIZE
    out_q = torch.empty((K, M), dtype=torch.float8_e4m3fn, device=x_2d.device)
    out_s = torch.empty((K, G), dtype=torch.uint8, device=x_2d.device)
    if M == 0 or K == 0:
        return out_q, out_s
    grid = (triton.cdiv(M, 32), triton.cdiv(K, 32))
    _triton_transpose_quantize_mxfp8_1x32_kernel[grid](
        x_2d,
        out_q,
        out_s,
        M,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        out_q.stride(0),
        out_q.stride(1),
        out_s.stride(0),
        out_s.stride(1),
        int(sr_seed),
        USE_SR=bool(use_sr),
        num_warps=4,
    )
    return out_q, out_s


def _quantize_rowwise_e4m3(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row FP8 E4M3 quantization: fused Triton (`3 B/elem`) on CUDA, clean fallback on CPU."""
    if x_2d.is_cuda and x_2d.dtype != torch.float64 and _triton_fp8_supported(x_2d.device):
        return _quantize_rowwise_e4m3_cuda(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    return _quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)


def _transpose_quantize_rowwise_e4m3(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transpose + rowwise FP8 E4M3 quantization: tiled Triton (`5 B/elem`) on CUDA, fallback on CPU."""
    if x_2d.is_cuda and x_2d.dtype != torch.float64 and _triton_fp8_supported(x_2d.device):
        return _transpose_quantize_rowwise_e4m3_cuda(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    return _transpose_quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)


def _quantize_mxfp8_1x32(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP8 `1x32 e8m0` block quantization: fused Triton on CUDA, exact fallback on CPU."""
    if x_2d.is_cuda and x_2d.dtype != torch.float64 and _triton_fp8_supported(x_2d.device):
        return _quantize_mxfp8_1x32_cuda(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    return _quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)


def _transpose_quantize_mxfp8_1x32(
    x_2d: torch.Tensor,
    *,
    use_sr: bool = False,
    sr_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transpose + OCP MXFP8 `1x32 e8m0` quantization: tiled Triton on CUDA, exact fallback on CPU."""
    if x_2d.is_cuda and x_2d.dtype != torch.float64 and _triton_fp8_supported(x_2d.device):
        return _transpose_quantize_mxfp8_1x32_cuda(x_2d, use_sr=use_sr, sr_seed=sr_seed)
    return _transpose_quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=sr_seed)


def _resolve_mxfp8_execution_mode(
    is_cuda: bool,
    cap: Optional[Tuple[int, int]],
    k: int,
    n: int,
) -> str:
    """Select MXFP8 execution path with graceful fallback when `tl.dot_scaled` is unavailable.

    Returns one of:
      - `"triton_dot_scaled"`: CUDA sm_100+/sm_120 with Triton `tl.dot_scaled` (`kind::mxf8f6f4`)
      - `"cuda_rowwise_fallback"`: CUDA without `tl.dot_scaled`, cc < 10.0, or non-32-aligned dims
      - `"cpu_mxfp8_sim"`: CPU exact simulated `1x32 e8m0` MXFP8 matmul (32-aligned dims)
      - `"cpu_rowwise_fallback"`: CPU non-32-aligned dims fallback
    """
    aligned_32 = (k > 0) and (n > 0) and (k % MXFP8_BLOCK_SIZE == 0) and (n % MXFP8_BLOCK_SIZE == 0)
    if is_cuda:
        if has_triton_dot_scaled() and cap is not None and cap >= (10, 0) and aligned_32:
            return "triton_dot_scaled"
        return "cuda_rowwise_fallback"
    return "cpu_mxfp8_sim" if aligned_32 else "cpu_rowwise_fallback"


def _mxfp8_mm_or_fallback(
    a_q: torch.Tensor,
    b_row_q: torch.Tensor,
    a_scale_u8: torch.Tensor,
    b_scale_u8: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    out_acc: Optional[torch.Tensor] = None,
    beta: float = 0.0,
) -> torch.Tensor:
    """Compute `(a_q, a_scale_u8) @ (b_row_q, b_scale_u8)^T (+ beta * out_acc)`.

    Uses `_triton_mxfp8_dot_scaled_kernel` (`tl.dot_scaled` `kind::mxf8f6f4`) on CUDA sm_100+/sm_120
    when available, or exact `1x32 e8m0` dequantized matmul on CPU / fallback paths.
    """
    M, K = a_q.shape
    N = b_row_q.shape[0]
    cap = _get_cuda_device_capability(a_q.device) if a_q.is_cuda else None
    mode = _resolve_mxfp8_execution_mode(a_q.is_cuda, cap, K, N)

    if mode == "triton_dot_scaled":
        if out_acc is not None:
            c = out_acc
            use_beta = beta != 0.0
        else:
            c = torch.empty((M, N), dtype=out_dtype, device=a_q.device)
            use_beta = False
        block_m = 128 if M >= 64 else 32
        block_n = 128 if N >= 64 else 32
        block_k = 128 if K >= 128 else 32
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        _triton_mxfp8_dot_scaled_kernel[grid](
            a_q,
            a_scale_u8,
            b_row_q,
            b_scale_u8,
            c,
            M,
            N,
            K,
            a_q.stride(0),
            a_q.stride(1),
            a_scale_u8.stride(0),
            a_scale_u8.stride(1),
            b_row_q.stride(0),
            b_row_q.stride(1),
            b_scale_u8.stride(0),
            b_scale_u8.stride(1),
            c.stride(0),
            c.stride(1),
            float(beta),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            USE_BETA=bool(use_beta),
            num_warps=4,
        )
        return c

    # Exact 1x32 E8M0 dequantized matmul (CPU parity or non-dot_scaled fallback)
    G = K // MXFP8_BLOCK_SIZE
    a_deq = (a_q.float().reshape(M, G, MXFP8_BLOCK_SIZE) * _e8m0_to_f32(a_scale_u8).unsqueeze(-1)).reshape(M, K)
    b_deq = (b_row_q.float().reshape(N, G, MXFP8_BLOCK_SIZE) * _e8m0_to_f32(b_scale_u8).unsqueeze(-1)).reshape(N, K)
    res = torch.mm(a_deq, b_deq.t())
    if out_acc is not None:
        if beta == 0.0:
            out_acc.copy_(res)
        elif beta == 1.0:
            out_acc.add_(res)
        else:
            out_acc.mul_(float(beta)).add_(res)
        return out_acc
    return res.to(dtype=out_dtype)


def _can_use_cuda_scaled_mm(a: torch.Tensor, b_col: torch.Tensor) -> bool:
    """True when hardware `torch._scaled_mm` is supported (CUDA cc >= 8.9 and 16-aligned dims)."""
    if not (a.is_cuda and b_col.is_cuda and hasattr(torch, "_scaled_mm")):
        return False
    cap = _get_cuda_device_capability(a.device)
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


# Weakref registry keyed by `int(_w_e4m3.data_ptr())` (and `int(_w_t_e4m3.data_ptr())`)
# for runtime stale-weight verification inside custom_ops with 0 Dynamo guards/breaks.
_FP8_MODULE_REGISTRY: dict[int, "weakref.ref[NativeCachedFP8Linear]"] = {}
_FP8_WT_REGISTRY: dict[int, "weakref.ref[NativeCachedFP8Linear]"] = {}
_FP8_DW_ACC_REGISTRY: dict[int, "weakref.ref[NativeCachedFP8Linear]"] = {}
_FP8_SR_COUNTERS: dict[int, int] = {}


def _register_fp8_module_ptrs(
    mod: "NativeCachedFP8Linear", w_ptr: int, wt_ptr: int, dw_acc_ptr: int = 0
) -> None:
    if w_ptr > 0:
        prev_w = getattr(mod, "_registered_w_ptr", 0)
        if prev_w and prev_w != w_ptr:
            _FP8_MODULE_REGISTRY.pop(prev_w, None)

        def _cleanup_w(_ref, p: int = w_ptr) -> None:
            _FP8_MODULE_REGISTRY.pop(p, None)

        _FP8_MODULE_REGISTRY[w_ptr] = weakref.ref(mod, _cleanup_w)
        mod._registered_w_ptr = w_ptr

    if wt_ptr > 0:
        prev_wt = getattr(mod, "_registered_wt_ptr", 0)
        if prev_wt and prev_wt != wt_ptr:
            _FP8_WT_REGISTRY.pop(prev_wt, None)

        def _cleanup_wt(_ref, p: int = wt_ptr) -> None:
            _FP8_WT_REGISTRY.pop(p, None)

        _FP8_WT_REGISTRY[wt_ptr] = weakref.ref(mod, _cleanup_wt)
        mod._registered_wt_ptr = wt_ptr

    if dw_acc_ptr > 0:
        prev_acc = getattr(mod, "_registered_dw_acc_ptr", 0)
        if prev_acc and prev_acc != dw_acc_ptr:
            _FP8_DW_ACC_REGISTRY.pop(prev_acc, None)

        def _cleanup_acc(_ref, p: int = dw_acc_ptr) -> None:
            _FP8_DW_ACC_REGISTRY.pop(p, None)

        _FP8_DW_ACC_REGISTRY[dw_acc_ptr] = weakref.ref(mod, _cleanup_acc)
        mod._registered_dw_acc_ptr = dw_acc_ptr


def _lookup_dw_acc_by_wt(w_t_e4m3: torch.Tensor) -> Optional[torch.Tensor]:
    ref = _FP8_WT_REGISTRY.get(int(w_t_e4m3.data_ptr()))
    mod = ref() if ref is not None else None
    if mod is None or mod._dw_acc is None:
        raise RuntimeError(
            "Persistent FP8 dW accumulator lookup failed (registry miss or "
            "persistent_dw_acc disabled). Failing closed instead of silently "
            "dropping gradients."
        )
    return mod._dw_acc


def _next_sr_seed(key: int, base_seed: int) -> int:
    """Return a deterministic SR seed; auto-advances inside opaque custom_op when `base_seed < 0`."""
    if base_seed >= 0:
        return int(base_seed) & 0x7FFFFFFF
    step = _FP8_SR_COUNTERS.get(key, 0)
    _FP8_SR_COUNTERS[key] = (step + 1) & 0x7FFFFFFF
    return (((key & 0x7FFFFFFF) * 1000003) ^ (step * 2654435761)) & 0x7FFFFFFF


def _check_fp8_cache_fresh_in_op(w_e4m3: torch.Tensor, weight: torch.Tensor) -> None:
    """Fail-fast staleness check executed at runtime inside `@torch.library.custom_op`.

    Because `_maybe_refresh_cache` must return early during `torch.compile` tracing and
    CUDAGraph capture (to avoid Dynamo graph breaks / graph-captured mutations), this
    runtime check ensures that mutating `weight` (e.g. `optimizer.step()` or `load_state_dict()`)
    without calling `refresh_fp8_weights(model)` NEVER silently freezes FP8 weights.
    """
    ref = _FP8_MODULE_REGISTRY.get(int(w_e4m3.data_ptr()))
    if ref is None:
        return
    mod = ref()
    if mod is None:
        return
    policy = mod._stale_weight_policy
    if policy == "ignore":
        return
    stale = (
        mod._cached_weight_version != int(weight._version)
        or int(getattr(mod, "_cached_weight_mut_counter", -1))
        != int(getattr(weight, "_w_mut_counter", 0))
        or mod._cached_weight_ptr != int(weight.data_ptr())
        or mod._w_e4m3.device != weight.device
    )
    if not stale:
        return
    is_capturing = bool(weight.is_cuda and torch.cuda.is_current_stream_capturing())
    if policy == "refresh" and not is_capturing:
        mod.refresh_cache()
        return
    raise RuntimeError(
        "NativeCachedFP8Linear / MXFP8Linear cached FP8 weights are stale "
        f"(cached_version={mod._cached_weight_version}, live_version={int(weight._version)}, "
        f"cached_mut={int(getattr(mod, '_cached_weight_mut_counter', -1))}, "
        f"live_mut={int(getattr(weight, '_w_mut_counter', 0))}, "
        f"cached_ptr={mod._cached_weight_ptr}, live_ptr={int(weight.data_ptr())}). "
        "Call `refresh_fp8_weights(model)` after every non-skipped `optimizer.step()` and "
        "`load_state_dict()` (or attach `register_fp8_optimizer_hook(optimizer, model)`)."
    )


def _apply_dw_beta_update(
    dw_acc: torch.Tensor,
    dw_step: torch.Tensor,
    beta: float,
) -> None:
    """In-place FP32 accumulator update: `dw_acc = beta * dw_acc + dw_step`."""
    step_f32 = dw_step if dw_step.dtype == torch.float32 else dw_step.float()
    if beta == 0.0:
        dw_acc.copy_(step_f32)
    elif beta == 1.0:
        dw_acc.add_(step_f32)
    else:
        dw_acc.mul_(float(beta)).add_(step_f32)


def _fp8_dw_accum_into_buffer(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw_acc: torch.Tensor,
    dw_mode_code: int,
    use_mxfp8: bool,
    use_fast_accum: bool,
    sr_seed: int,
    beta: float,
) -> None:
    """Accumulate `dW = beta * dw_acc + dY^T @ X` in-place into persistent FP32 `dw_acc`."""
    K = x.shape[-1]
    N = dw_acc.shape[0]
    x_2d = x.reshape(-1, K)
    dy_2d = dy.reshape(-1, N)
    M = x_2d.shape[0]
    if M == 0:
        if beta == 0.0:
            dw_acc.zero_()
        return

    # Stage-A (default): exact BF16/FP32 dW (sawtooth-safe, zero quant overhead)
    if dw_mode_code == 0:
        dw_step = _mm_stage_a_dw(dy_2d, x_2d, dw_acc.dtype)
        _apply_dw_beta_update(dw_acc, dw_step, float(beta))
        return

    # Stage-B: FP8 dW with software Stochastic Rounding (code=1) or RNE (code=2)
    use_sr = dw_mode_code == 1
    seed_a = _next_sr_seed(int(dw_acc.data_ptr()), sr_seed)
    seed_b = (seed_a + 1315423911) & 0x7FFFFFFF
    cap = _get_cuda_device_capability(x_2d.device) if x_2d.is_cuda else None
    mx_mode = _resolve_mxfp8_execution_mode(x_2d.is_cuda, cap, M, K) if use_mxfp8 else ""

    if use_mxfp8 and mx_mode in ("triton_dot_scaled", "cpu_mxfp8_sim") and (M % MXFP8_BLOCK_SIZE == 0):
        if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
            dyt_q, dyt_s = _transpose_quantize_mxfp8_1x32_cuda(dy_2d, use_sr=use_sr, sr_seed=seed_a)
            xt_q, xt_s = _transpose_quantize_mxfp8_1x32_cuda(x_2d, use_sr=use_sr, sr_seed=seed_b)
        else:
            dyt_q, dyt_s = _transpose_quantize_mxfp8_1x32_cpu(dy_2d, use_sr=use_sr, sr_seed=seed_a)
            xt_q, xt_s = _transpose_quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=seed_b)
        _mxfp8_mm_or_fallback(dyt_q, xt_q, dyt_s, xt_s, torch.float32, out_acc=dw_acc, beta=float(beta))
        return

    if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
        dyt_q, dyt_s = _transpose_quantize_rowwise_e4m3_cuda(dy_2d, use_sr=use_sr, sr_seed=seed_a)
        xt_q, xt_s = _transpose_quantize_rowwise_e4m3_cuda(x_2d, use_sr=use_sr, sr_seed=seed_b)
        block_n = 64 if N >= 64 else 32
        block_k = 64 if K >= 64 else 32
        block_m = 64 if M >= 64 else 32
        grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
        _triton_fp8_dw_beta_accum_kernel[grid](
            dyt_q,
            dyt_s,
            xt_q,
            xt_s,
            dw_acc,
            N,
            K,
            M,
            dyt_q.stride(0),
            dyt_q.stride(1),
            xt_q.stride(0),
            xt_q.stride(1),
            dw_acc.stride(0),
            dw_acc.stride(1),
            float(beta),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            BLOCK_M=block_m,
            USE_BETA=bool(beta != 0.0),
            num_warps=4,
        )
        return

    dyt_q, dyt_s = _transpose_quantize_rowwise_e4m3_cpu(dy_2d, use_sr=use_sr, sr_seed=seed_a)
    xt_q, xt_s = _transpose_quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=seed_b)
    dw_step = _scaled_mm_or_fallback(dyt_q, xt_q, dyt_s, xt_s, torch.float32, bool(use_fast_accum))
    _apply_dw_beta_update(dw_acc, dw_step, float(beta))


@torch.library.custom_op("looped_engram::fp8_dw_accum", mutates_args=("dw_acc",))
def _fp8_dw_accum_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw_acc: torch.Tensor,
    dw_mode_code: int,
    use_mxfp8: bool,
    use_fast_accum: bool,
    sr_seed: int,
    beta: float,
) -> None:
    """Accumulate `dw_acc = beta * dw_acc + dY^T @ X` into explicit persistent FP32 `dw_acc`.

    P0-2: `dw_acc` is passed as an explicit tensor input with `mutates_args=("dw_acc",)`
    so AOTAutograd/Inductor never DCEs this no-output op under `torch.compile`.
    """
    if dw_acc is None:
        raise RuntimeError("_fp8_dw_accum_op requires an explicit dw_acc tensor (fail closed).")
    if dw_acc.dtype != torch.float32:
        raise RuntimeError(f"_fp8_dw_accum_op expects fp32 dw_acc, got {dw_acc.dtype}.")
    if dw_acc.device != dy.device or dw_acc.device != x.device:
        raise RuntimeError(
            f"_fp8_dw_accum_op device mismatch: dw_acc={dw_acc.device}, "
            f"dy={dy.device}, x={x.device}."
        )
    # P2-1: track pending accumulation and fail closed if a stale non-None weight.grad
    # (e.g. after `optimizer.zero_grad(set_to_none=False)`) indicates the previous
    # accumulator was never synced/zeroed; otherwise beta=1 silently doubles `_dw_acc`.
    acc_ref = _FP8_DW_ACC_REGISTRY.get(int(dw_acc.data_ptr()))
    acc_mod = acc_ref() if acc_ref is not None else None
    if acc_mod is not None:
        if getattr(acc_mod, "_dw_acc_pending", False) and acc_mod.weight.grad is not None:
            raise RuntimeError(
                "persistent_dw_acc=True has pending _dw_acc accumulation while "
                "weight.grad is already set. Call `sync_fp8_dw_grads(model)` or "
                "`zero_fp8_dw_accumulators(model)` (or use "
                "`register_fp8_optimizer_hook(optimizer, model)`) before the next "
                "backward so the accumulator does not silently double."
            )
        acc_mod._dw_acc_pending = True
    with torch.no_grad():
        _fp8_dw_accum_into_buffer(
            dy, x, dw_acc, dw_mode_code, use_mxfp8, use_fast_accum, sr_seed, beta
        )


@_fp8_dw_accum_op.register_fake
def _fp8_dw_accum_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    dw_acc: torch.Tensor,
    dw_mode_code: int,
    use_mxfp8: bool,
    use_fast_accum: bool,
    sr_seed: int,
    beta: float,
) -> None:
    return None


@torch.library.custom_op("looped_engram::native_cached_fp8_linear_fwd", mutates_args=())
def _native_cached_fp8_linear_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_e4m3: torch.Tensor,
    w_scale: torch.Tensor,
    w_t_e4m3: torch.Tensor,
    w_t_scale: torch.Tensor,
    w_mxfp8_scale: Optional[torch.Tensor],
    w_t_mxfp8_scale: Optional[torch.Tensor],
    dw_acc: Optional[torch.Tensor],
    use_fast_accum: bool,
    dw_mode_code: int,
    use_mxfp8: bool,
    persistent_dw_acc: bool,
    dw_beta: float,
    sr_seed: int,
) -> torch.Tensor:
    _check_fp8_cache_fresh_in_op(w_e4m3, weight)
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(-1, K)
    if x_2d.shape[0] == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)

    if use_mxfp8 and w_mxfp8_scale is not None:
        cap = _get_cuda_device_capability(x_2d.device) if x_2d.is_cuda else None
        mx_mode = _resolve_mxfp8_execution_mode(x_2d.is_cuda, cap, K, N)
        if mx_mode == "triton_dot_scaled":
            x_q, x_s_u8 = _quantize_mxfp8_1x32_cuda(x_2d)
            y_2d = _mxfp8_mm_or_fallback(x_q, w_e4m3, x_s_u8, w_mxfp8_scale, x.dtype)
        elif mx_mode == "cpu_mxfp8_sim":
            x_q, x_s_u8 = _quantize_mxfp8_1x32_cpu(x_2d)
            y_2d = _mxfp8_mm_or_fallback(x_q, w_e4m3, x_s_u8, w_mxfp8_scale, x.dtype)
        else:
            if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
                x_q, x_s = _quantize_rowwise_e4m3_cuda(x_2d)
            else:
                x_q, x_s = _quantize_rowwise_e4m3_cpu(x_2d)
            y_2d = _scaled_mm_or_fallback(x_q, w_e4m3, x_s, w_scale, x.dtype, bool(use_fast_accum))
    else:
        if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
            x_q, x_s = _quantize_rowwise_e4m3_cuda(x_2d)
        else:
            x_q, x_s = _quantize_rowwise_e4m3_cpu(x_2d)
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
    w_mxfp8_scale: Optional[torch.Tensor],
    w_t_mxfp8_scale: Optional[torch.Tensor],
    dw_acc: Optional[torch.Tensor],
    use_fast_accum: bool,
    dw_mode_code: int,
    use_mxfp8: bool,
    persistent_dw_acc: bool,
    dw_beta: float,
    sr_seed: int,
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
    w_t_mxfp8_scale: Optional[torch.Tensor],
    use_fast_accum: bool,
    dw_mode_code: int,
    use_mxfp8: bool,
    sr_seed: int,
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

    cap = _get_cuda_device_capability(x_2d.device) if x_2d.is_cuda else None

    if needs_dx:
        # dX = dY @ W = dY @ (W^T)^T using cached row-major W_T_e4m3 [K, N].
        if use_mxfp8 and w_t_mxfp8_scale is not None:
            mx_mode_dx = _resolve_mxfp8_execution_mode(dy_2d.is_cuda, cap, N, K)
            if mx_mode_dx == "triton_dot_scaled":
                dy_q, dy_s_u8 = _quantize_mxfp8_1x32_cuda(dy_2d)
                dx_2d = _mxfp8_mm_or_fallback(dy_q, w_t_e4m3, dy_s_u8, w_t_mxfp8_scale, x.dtype)
            elif mx_mode_dx == "cpu_mxfp8_sim":
                dy_q, dy_s_u8 = _quantize_mxfp8_1x32_cpu(dy_2d)
                dx_2d = _mxfp8_mm_or_fallback(dy_q, w_t_e4m3, dy_s_u8, w_t_mxfp8_scale, x.dtype)
            else:
                if dy_2d.is_cuda and _triton_fp8_supported(dy_2d.device):
                    dy_q, dy_s = _quantize_rowwise_e4m3_cuda(dy_2d)
                else:
                    dy_q, dy_s = _quantize_rowwise_e4m3_cpu(dy_2d)
                dx_2d = _scaled_mm_or_fallback(dy_q, w_t_e4m3, dy_s, w_t_scale, x.dtype, bool(use_fast_accum))
        else:
            if dy_2d.is_cuda and _triton_fp8_supported(dy_2d.device):
                dy_q, dy_s = _quantize_rowwise_e4m3_cuda(dy_2d)
            else:
                dy_q, dy_s = _quantize_rowwise_e4m3_cpu(dy_2d)
            dx_2d = _scaled_mm_or_fallback(dy_q, w_t_e4m3, dy_s, w_t_scale, x.dtype, bool(use_fast_accum))
        dx_out = dx_2d.view(orig_x_shape)
    else:
        dx_out = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw:
        if dw_mode_code == 0:
            # Stage-A (default): sawtooth-safe exact BF16/FP32 dW = dY^T @ X
            dw_out = _mm_stage_a_dw(dy_2d, x_2d, weight.dtype)
        else:
            # Stage-B: FP8 dW via tiled SMEM transpose-quant (`5 B/elem`) + optional software SR
            use_sr = dw_mode_code == 1
            seed_a = _next_sr_seed(int(w_t_e4m3.data_ptr()), sr_seed)
            seed_b = (seed_a + 1315423911) & 0x7FFFFFFF
            mx_mode_dw = _resolve_mxfp8_execution_mode(x_2d.is_cuda, cap, M, K) if use_mxfp8 else ""
            if use_mxfp8 and mx_mode_dw in ("triton_dot_scaled", "cpu_mxfp8_sim") and (M % MXFP8_BLOCK_SIZE == 0):
                if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
                    dyt_q, dyt_s = _transpose_quantize_mxfp8_1x32_cuda(dy_2d, use_sr=use_sr, sr_seed=seed_a)
                    xt_q, xt_s = _transpose_quantize_mxfp8_1x32_cuda(x_2d, use_sr=use_sr, sr_seed=seed_b)
                else:
                    dyt_q, dyt_s = _transpose_quantize_mxfp8_1x32_cpu(dy_2d, use_sr=use_sr, sr_seed=seed_a)
                    xt_q, xt_s = _transpose_quantize_mxfp8_1x32_cpu(x_2d, use_sr=use_sr, sr_seed=seed_b)
                dw_out = _mxfp8_mm_or_fallback(dyt_q, xt_q, dyt_s, xt_s, weight.dtype)
            else:
                if x_2d.is_cuda and _triton_fp8_supported(x_2d.device):
                    dyt_q, dyt_s = _transpose_quantize_rowwise_e4m3_cuda(dy_2d, use_sr=use_sr, sr_seed=seed_a)
                    xt_q, xt_s = _transpose_quantize_rowwise_e4m3_cuda(x_2d, use_sr=use_sr, sr_seed=seed_b)
                else:
                    dyt_q, dyt_s = _transpose_quantize_rowwise_e4m3_cpu(dy_2d, use_sr=use_sr, sr_seed=seed_a)
                    xt_q, xt_s = _transpose_quantize_rowwise_e4m3_cpu(x_2d, use_sr=use_sr, sr_seed=seed_b)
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
    w_t_mxfp8_scale: Optional[torch.Tensor],
    use_fast_accum: bool,
    dw_mode_code: int,
    use_mxfp8: bool,
    sr_seed: int,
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
    (
        x,
        weight,
        bias,
        _w_e4m3,
        _w_scale,
        w_t_e4m3,
        w_t_scale,
        _w_mxfp8_scale,
        w_t_mxfp8_scale,
        dw_acc,
        use_fast_accum,
        dw_mode_code,
        use_mxfp8,
        persistent_dw_acc,
        dw_beta,
        sr_seed,
    ) = inputs
    ctx.save_for_backward(x, weight, w_t_e4m3, w_t_scale, w_t_mxfp8_scale)
    # Store `dw_acc` as a plain ctx attribute (NOT save_for_backward) so R=4 loop
    # passes can mutate it across multiple backwards without autograd saved-tensor
    # version checks firing. It still enters the forward op graph as an explicit
    # input, which keeps the backward mutation alive under torch.compile.
    ctx.dw_acc = dw_acc
    ctx.use_fast_accum = bool(use_fast_accum)
    ctx.dw_mode_code = int(dw_mode_code)
    ctx.use_mxfp8 = bool(use_mxfp8)
    ctx.persistent_dw_acc = bool(persistent_dw_acc)
    ctx.dw_beta = float(dw_beta)
    ctx.sr_seed = int(sr_seed)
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
    x, weight, w_t_e4m3, w_t_scale, w_t_mxfp8_scale = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = bool(ctx.needs_input_grad[2]) and ctx.has_bias
    if dy is None or not (needs_dx or needs_dw or needs_db):
        return (None,) * 16

    use_persistent = ctx.persistent_dw_acc and needs_dw
    bwd_needs_dw = needs_dw and not use_persistent

    if needs_dx or bwd_needs_dw or needs_db:
        dx, dw, db = _native_cached_fp8_linear_bwd_op(
            dy,
            x,
            weight,
            w_t_e4m3,
            w_t_scale,
            w_t_mxfp8_scale,
            ctx.use_fast_accum,
            ctx.dw_mode_code,
            ctx.use_mxfp8,
            ctx.sr_seed,
            needs_dx,
            bwd_needs_dw,
            needs_db,
            ctx.bias_dtype_code,
        )
    else:
        dx = dw = db = None

    if use_persistent:
        if ctx.dw_acc is None:
            raise RuntimeError(
                "persistent_dw_acc=True but forward received dw_acc=None; refusing to "
                "silently drop the persistent dW gradient."
            )
        _fp8_dw_accum_op(
            dy,
            x,
            ctx.dw_acc,
            ctx.dw_mode_code,
            ctx.use_mxfp8,
            ctx.use_fast_accum,
            ctx.sr_seed,
            ctx.dw_beta,
        )
        dw_ret = None
    else:
        dw_ret = dw if needs_dw else None

    return (
        dx if needs_dx else None,
        dw_ret,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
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
    """Opt-in cached-weight FP8 Linear (`--fp8-backend native` or `mxfp8`).

    Caches `W_e4m3` (`[out, in]`) + `W_scale` (`[out, 1]`) and `W_T_e4m3` (`[in, out]`) +
    `W_T_scale` (`[in, 1]`) (and `1x32 e8m0` uint8 scales when `use_mxfp8=True`) as
    non-persistent buffers so `state_dict()` stays identical to `nn.Linear` and weight
    quantization is amortized across all R=4..8 loop passes and GA microsteps.

    Cache Refresh & Compile/CUDAGraph Contract (P0-2):
      - `load_state_dict()` automatically triggers `refresh_cache()` via post-hook.
      - Call `refresh_fp8_weights(model)` after every non-skipped `optimizer.step()` (or
        attach `register_fp8_optimizer_hook(optimizer, model)`). Updates cached buffers
        in-place so captured CUDAGraph `data_ptr()` addresses stay valid.
      - Under `torch.compile` / CUDAGraph capture, `_maybe_refresh_cache()` returns early
        (0 Dynamo graph breaks), while `_native_cached_fp8_linear_fwd_op` checks version/ptr
        freshness at runtime and raises `RuntimeError` if weights were mutated without
        calling `refresh_fp8_weights(model)` (`stale_weight_policy="error"`, default).

    Backward `dW` Modes (F1):
      - `dw_mode="bf16"` (Stage-A default, sawtooth-safe): FP8 fwd + FP8 dX, exact BF16 dW.
      - `dw_mode="fp8_sr"` (Stage-B opt-in): FP8 dW with unbiased software Stochastic
        Rounding (`~19 SASS/pair`, sm_120-safe without hardware `cvt.rs`) + tiled SMEM
        transpose-quant (`5 B/elem`).
      - `dw_mode="fp8_rne"` (Stage-B ablation): FP8 dW with round-to-nearest-even.
      - `persistent_dw_acc=True`: accumulates FP32 `dW` directly in-place (`beta=1`) into
        non-persistent `_dw_acc` across `R=4 x GA`. Contract: `weight.grad` stays `None`
        until `sync_fp8_dw_grads(model)` publishes `_dw_acc` into `weight.grad` and
        zeroes `_dw_acc` (sync consumes the accumulator); `zero_fp8_dw_accumulators(model)`
        resets it before a new accumulation group. `register_fp8_optimizer_hook(optimizer,
        model)` automates this (pre-step sync + post-step zero/refresh). Without the hook
        or explicit manual sync/zero, a second backward after an un-zeroed step fails
        closed instead of silently doubling `_dw_acc`.

    Hardware Fallback:
      - On CUDA sm_89+/sm_120 uses fused Triton quant (`3 B/elem` rowwise / `5 B/elem`
        transpose-quant) + hardware `torch._scaled_mm` (or `tl.dot_scaled` for MXFP8 on
        sm_100+/sm_120).
      - Standalone modules fall back cleanly to exact simulated FP8 on CPU, CUDA sm_86,
        or non-16-aligned shapes (note `apply_fp8_training` guards `cap < (8, 9)` by
        default unless `allow_sm86_fallback=True`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        use_fast_accum: bool = True,
        dw_mode: str = "bf16",
        use_mxfp8: bool = False,
        persistent_dw_acc: bool = False,
        dw_beta: float = 1.0,
        sr_seed: int = -1,
        stale_weight_policy: str = "error",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if dw_mode not in VALID_FP8_DW_MODES:
            raise ValueError(
                f"Unknown FP8 dw_mode {dw_mode!r}. Expected one of {VALID_FP8_DW_MODES}."
            )
        if stale_weight_policy not in VALID_STALE_WEIGHT_POLICIES:
            raise ValueError(
                f"Unknown stale_weight_policy {stale_weight_policy!r}. "
                f"Expected one of {VALID_STALE_WEIGHT_POLICIES}."
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_fast_accum = bool(use_fast_accum)
        self.dw_mode = str(dw_mode)
        self._dw_mode_code = _DW_MODE_TO_CODE[self.dw_mode]
        self.use_mxfp8 = bool(use_mxfp8)
        self.persistent_dw_acc = bool(persistent_dw_acc)
        self.dw_beta = float(dw_beta)
        self.sr_seed = int(sr_seed)
        self._stale_weight_policy = str(stale_weight_policy)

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

        # Non-persistent MXFP8 1x32 E8M0 scale buffers (allocated only when use_mxfp8 and 32-aligned)
        if (
            self.use_mxfp8
            and (self.in_features % MXFP8_BLOCK_SIZE == 0)
            and (self.out_features % MXFP8_BLOCK_SIZE == 0)
        ):
            self.register_buffer(
                "_w_mxfp8_scale",
                torch.full(
                    (self.out_features, self.in_features // MXFP8_BLOCK_SIZE),
                    MXFP8_E8M0_BIAS,
                    dtype=torch.uint8,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_w_t_mxfp8_scale",
                torch.full(
                    (self.in_features, self.out_features // MXFP8_BLOCK_SIZE),
                    MXFP8_E8M0_BIAS,
                    dtype=torch.uint8,
                    device=device,
                ),
                persistent=False,
            )
        else:
            self.register_buffer("_w_mxfp8_scale", None, persistent=False)
            self.register_buffer("_w_t_mxfp8_scale", None, persistent=False)

        # Non-persistent FP32 dW accumulator for beta=1 accumulation across R=4 x GA
        if self.persistent_dw_acc:
            self.register_buffer(
                "_dw_acc",
                torch.zeros((self.out_features, self.in_features), dtype=torch.float32, device=device),
                persistent=False,
            )
        else:
            self.register_buffer("_dw_acc", None, persistent=False)

        self._cached_weight_version: int = -1
        self._cached_weight_mut_counter: int = -1
        self._cached_weight_ptr: int = -1
        self._registered_w_ptr: int = 0
        self._registered_wt_ptr: int = 0
        self._registered_dw_acc_ptr: int = 0
        self._dw_acc_pending: bool = False
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        self.refresh_cache()

    @staticmethod
    def _post_load_state_dict_hook(module: "NativeCachedFP8Linear", _incompatible_keys) -> None:
        module.refresh_cache()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        use_fast_accum: bool = True,
        dw_mode: str = "bf16",
        use_mxfp8: bool = False,
        persistent_dw_acc: bool = False,
        dw_beta: float = 1.0,
        sr_seed: int = -1,
        stale_weight_policy: str = "error",
    ) -> "NativeCachedFP8Linear":
        """Wrap an existing `nn.Linear` sharing its exact weight & bias Parameters."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            use_fast_accum=use_fast_accum,
            dw_mode=dw_mode,
            use_mxfp8=use_mxfp8,
            persistent_dw_acc=persistent_dw_acc,
            dw_beta=dw_beta,
            sr_seed=sr_seed,
            stale_weight_policy=stale_weight_policy,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        mod.refresh_cache()
        return mod

    def is_cache_stale(self) -> bool:
        """Return True if `weight` mutated or moved since the last `refresh_cache()`."""
        return (
            self._cached_weight_version != int(self.weight._version)
            or int(getattr(self, "_cached_weight_mut_counter", -1))
            != int(getattr(self.weight, "_w_mut_counter", 0))
            or self._cached_weight_ptr != int(self.weight.data_ptr())
            or self._w_e4m3.device != self.weight.device
        )

    @torch.no_grad()
    def zero_dw_acc(self) -> None:
        """Zero persistent FP32 `_dw_acc` buffer in-place (CUDAGraph-safe)."""
        if self._dw_acc is not None:
            self._dw_acc.zero_()
        self._dw_acc_pending = False

    @torch.no_grad()
    def sync_dw_acc_to_grad(self, scale: float = 1.0) -> None:
        """Publish persistent FP32 `_dw_acc` into `self.weight.grad`, then zero `_dw_acc`.

        P2-1 contract: sync consumes the accumulator so the next backward starts fresh
        and cannot silently double previously published gradients.
        """
        if self._dw_acc is None:
            return
        src = self._dw_acc if scale == 1.0 else (self._dw_acc * float(scale))
        if self.weight.grad is None:
            self.weight.grad = src.to(dtype=self.weight.dtype).clone()
        else:
            self.weight.grad.copy_(src.to(dtype=self.weight.grad.dtype))
        self._dw_acc.zero_()
        self._dw_acc_pending = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear parameter grads AND the persistent FP32 `_dw_acc` accumulator (P2-1)."""
        super().zero_grad(set_to_none=set_to_none)
        self.zero_dw_acc()

    @torch.no_grad()
    def refresh_cache(self) -> None:
        """Re-quantize `weight` into cached FP8/MXFP8 buffers in-place (CUDAGraph-safe)."""
        w = self.weight.detach()

        def _copy_or_replace(attr: str, src: torch.Tensor) -> None:
            buf = getattr(self, attr)
            if buf is not None and buf.shape == src.shape and buf.dtype == src.dtype and buf.device == src.device:
                buf.copy_(src)
            else:
                setattr(self, attr, src)

        cap = _get_cuda_device_capability(w.device) if w.is_cuda else None
        mx_mode = (
            _resolve_mxfp8_execution_mode(w.is_cuda, cap, self.in_features, self.out_features)
            if self.use_mxfp8
            else ""
        )
        triton_fp8_ok = _triton_fp8_supported(w.device)

        if self.use_mxfp8 and (
            mx_mode == "cpu_mxfp8_sim"
            or (mx_mode == "triton_dot_scaled" and triton_fp8_ok)
        ):
            w_q, w_s_u8 = _quantize_mxfp8_1x32(w)
            wt_q, wt_s_u8 = _transpose_quantize_mxfp8_1x32(w)
            _copy_or_replace("_w_e4m3", w_q)
            _copy_or_replace("_w_mxfp8_scale", w_s_u8)
            _copy_or_replace("_w_t_e4m3", wt_q)
            _copy_or_replace("_w_t_mxfp8_scale", wt_s_u8)
        else:
            w_q, w_s = _quantize_rowwise_e4m3(w)
            wt_q, wt_s = _transpose_quantize_rowwise_e4m3(w)
            _copy_or_replace("_w_e4m3", w_q)
            _copy_or_replace("_w_scale", w_s)
            _copy_or_replace("_w_t_e4m3", wt_q)
            _copy_or_replace("_w_t_scale", wt_s)

        self._cached_weight_version = int(self.weight._version)
        self._cached_weight_mut_counter = int(getattr(self.weight, "_w_mut_counter", 0))
        self._cached_weight_ptr = int(self.weight.data_ptr())
        _register_fp8_module_ptrs(
            self,
            int(self._w_e4m3.data_ptr()),
            int(self._w_t_e4m3.data_ptr()),
            int(self._dw_acc.data_ptr()) if self._dw_acc is not None else 0,
        )

    def _maybe_refresh_cache(self) -> None:
        # Outside torch.compile and CUDA graph capture, auto-refresh if weight mutated.
        # Under torch.compile / CUDAGraph capture, return early for 0 Dynamo graph breaks;
        # `_check_fp8_cache_fresh_in_op` inside `_native_cached_fp8_linear_fwd_op` then
        # enforces freshness at runtime so weights NEVER silently freeze.
        if torch.compiler.is_compiling():
            return
        if self.weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if self.is_cache_stale():
            self.refresh_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._maybe_refresh_cache()
        if (
            self.persistent_dw_acc
            and getattr(self, "_dw_acc_pending", False)
            and self.weight.grad is not None
        ):
            raise RuntimeError(
                "persistent_dw_acc=True has pending _dw_acc accumulation while "
                "weight.grad is already set. Call `sync_fp8_dw_grads(model)` or "
                "`zero_fp8_dw_accumulators(model)` (or use "
                "`register_fp8_optimizer_hook(optimizer, model)`) before the next "
                "forward/backward so the accumulator does not silently double."
            )
        return _native_cached_fp8_linear_fwd_op(
            x,
            self.weight,
            self.bias,
            self._w_e4m3,
            self._w_scale,
            self._w_t_e4m3,
            self._w_t_scale,
            self._w_mxfp8_scale,
            self._w_t_mxfp8_scale,
            self._dw_acc,
            self.use_fast_accum,
            self._dw_mode_code,
            self.use_mxfp8,
            self.persistent_dw_acc,
            self.dw_beta,
            self.sr_seed,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, use_fast_accum={self.use_fast_accum}, "
            f"dw_mode={self.dw_mode!r}, use_mxfp8={self.use_mxfp8}, "
            f"persistent_dw_acc={self.persistent_dw_acc}"
        )


class MXFP8Linear(NativeCachedFP8Linear):
    """Opt-in OCP MXFP8 (`1x32 e8m0`) cached-weight Linear (`--fp8-backend mxfp8`).

    Uses Triton `tl.dot_scaled` (`kind::mxf8f6f4`, 4x BF16 peak on `sm_120`) when
    available, with graceful fallback to fused rowwise `_scaled_mm` on CUDA without
    `tl.dot_scaled` and exact simulated `1x32 e8m0` matmul on CPU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        use_fast_accum: bool = True,
        dw_mode: str = "bf16",
        use_mxfp8: bool = True,
        persistent_dw_acc: bool = False,
        dw_beta: float = 1.0,
        sr_seed: int = -1,
        stale_weight_policy: str = "error",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            use_fast_accum=use_fast_accum,
            dw_mode=dw_mode,
            use_mxfp8=bool(use_mxfp8),
            persistent_dw_acc=persistent_dw_acc,
            dw_beta=dw_beta,
            sr_seed=sr_seed,
            stale_weight_policy=stale_weight_policy,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        use_fast_accum: bool = True,
        dw_mode: str = "bf16",
        use_mxfp8: bool = True,
        persistent_dw_acc: bool = False,
        dw_beta: float = 1.0,
        sr_seed: int = -1,
        stale_weight_policy: str = "error",
    ) -> "MXFP8Linear":
        return super().from_linear(
            linear,
            use_fast_accum=use_fast_accum,
            dw_mode=dw_mode,
            use_mxfp8=True,
            persistent_dw_acc=persistent_dw_acc,
            dw_beta=dw_beta,
            sr_seed=sr_seed,
            stale_weight_policy=stale_weight_policy,
        )


def _iter_cached_fp8_modules(model: nn.Module):
    """Yield every unique `NativeCachedFP8Linear` / `MXFP8Linear` in `model` (unwrapping `_orig_mod`)."""
    seen: set[int] = set()
    root = getattr(model, "_orig_mod", model)
    for mod in root.modules():
        if isinstance(mod, NativeCachedFP8Linear) and id(mod) not in seen:
            seen.add(id(mod))
            yield mod


def refresh_fp8_weights(model: nn.Module) -> int:
    """Post-step hook: refresh cached FP8/MXFP8 weights in-place for every converted linear."""
    count = 0
    for mod in _iter_cached_fp8_modules(model):
        mod.refresh_cache()
        count += 1
    return count


def is_fp8_cache_stale(model: nn.Module) -> bool:
    """Return True if any `NativeCachedFP8Linear` / `MXFP8Linear` in `model` has a stale cache."""
    return any(mod.is_cache_stale() for mod in _iter_cached_fp8_modules(model))


def verify_fp8_weights_fresh(model: nn.Module) -> None:
    """Raise `RuntimeError` if any cached FP8/MXFP8 layer in `model` is stale."""
    stale_count = sum(1 for mod in _iter_cached_fp8_modules(model) if mod.is_cache_stale())
    if stale_count > 0:
        raise RuntimeError(
            f"{stale_count} cached FP8/MXFP8 linear layer(s) have stale weight caches. "
            "Call `refresh_fp8_weights(model)` after `optimizer.step()` / `load_state_dict()`."
        )


def register_fp8_optimizer_hook(
    optimizer: torch.optim.Optimizer, model: nn.Module
):
    """Register pre/post `optimizer.step()` hooks for cached FP8 weights + persistent dW accum.

    - Pre-step: publishes pending `_dw_acc` accumulators into `weight.grad` (and zeroes
      them) so `persistent_dw_acc=True` cannot silently double or leave `weight.grad=None`.
    - Post-step: refreshes cached FP8/MXFP8 weights in-place and zeroes any residual `_dw_acc`.
    """
    def _pre_step(_opt, _args, _kwargs) -> None:
        for mod in _iter_cached_fp8_modules(model):
            if mod._dw_acc is not None and getattr(mod, "_dw_acc_pending", False):
                mod.sync_dw_acc_to_grad()

    def _post_step(_opt, _args, _kwargs) -> None:
        refresh_fp8_weights(model)
        zero_fp8_dw_accumulators(model)

    class _CompositeHandle:
        def __init__(self, handles):
            self._handles = list(handles)

        def remove(self) -> None:
            for h in self._handles:
                h.remove()
            self._handles = []

    return _CompositeHandle(
        [
            optimizer.register_step_pre_hook(_pre_step),
            optimizer.register_step_post_hook(_post_step),
        ]
    )


def zero_fp8_dw_accumulators(model: nn.Module) -> int:
    """Zero persistent FP32 `_dw_acc` buffers in-place across all converted linears."""
    count = 0
    for mod in _iter_cached_fp8_modules(model):
        if mod._dw_acc is not None:
            mod.zero_dw_acc()
            count += 1
    return count


def sync_fp8_dw_grads(model: nn.Module, scale: float = 1.0) -> int:
    """Publish persistent FP32 `_dw_acc` buffers into `weight.grad` across all converted linears."""
    count = 0
    for mod in _iter_cached_fp8_modules(model):
        if mod._dw_acc is not None:
            mod.sync_dw_acc_to_grad(scale=scale)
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
    dw_mode: str = "bf16",
    persistent_dw_acc: bool = False,
    dw_beta: float = 1.0,
    sr_seed: int = -1,
    stale_weight_policy: str = "error",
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
            model,
            fqn,
            NativeCachedFP8Linear.from_linear(
                mod,
                use_fast_accum=use_fast_accum,
                dw_mode=dw_mode,
                use_mxfp8=False,
                persistent_dw_acc=persistent_dw_acc,
                dw_beta=dw_beta,
                sr_seed=sr_seed,
                stale_weight_policy=stale_weight_policy,
            ),
        )
    return {
        "backend": "native",
        "recipe": "rowwise",
        "dw_mode": dw_mode,
        "persistent_dw_acc": bool(persistent_dw_acc),
        "converted": len(to_replace),
        "skipped": audit["skipped"],
        "aligned_16": audit["aligned_16"],
        "aligned_32": audit["aligned_32"],
    }


def convert_to_mxfp8_training(
    model: nn.Module,
    *,
    min_dim: int = 192,
    require_32_aligned: bool = True,
    guard_down_proj: bool = False,
    use_fast_accum: bool = True,
    dw_mode: str = "bf16",
    persistent_dw_acc: bool = False,
    dw_beta: float = 1.0,
    sr_seed: int = -1,
    stale_weight_policy: str = "error",
) -> dict[str, Any]:
    """Convert eligible 32-aligned `nn.Linear` modules in-place to `MXFP8Linear` (`1x32 e8m0`)."""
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
            model,
            fqn,
            MXFP8Linear.from_linear(
                mod,
                use_fast_accum=use_fast_accum,
                dw_mode=dw_mode,
                persistent_dw_acc=persistent_dw_acc,
                dw_beta=dw_beta,
                sr_seed=sr_seed,
                stale_weight_policy=stale_weight_policy,
            ),
        )
    return {
        "backend": "mxfp8",
        "recipe": "mxfp8_1x32_e8m0",
        "dw_mode": dw_mode,
        "persistent_dw_acc": bool(persistent_dw_acc),
        "dot_scaled_available": has_triton_dot_scaled(),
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
    *,
    fp8_backend: Optional[str] = None,
    dw_mode: str = "bf16",
    persistent_dw_acc: bool = False,
    dw_beta: float = 1.0,
    sr_seed: int = -1,
    stale_weight_policy: str = "error",
    allow_sm86_fallback: bool = False,
) -> dict[str, Any]:
    """Convert eligible transformer nn.Linear layers in-place to FP8/MXFP8 linear modules.

    Supports `backend` (or alias `fp8_backend`) in `("torchao", "native", "mxfp8")`:
      - `"torchao"` (default): `torchao.float8.Float8Linear`
      - `"native"`: `NativeCachedFP8Linear` (fused Triton rowwise/transpose quant,
        Stage-A sawtooth-safe BF16 `dW` default, opt-in Stage-B FP8 SR `dW` + persistent
        FP32 `_dw_acc`, `refresh_fp8_weights(model)` staleness guard)
      - `"mxfp8"`: `MXFP8Linear` (`1x32 e8m0` via Triton `tl.dot_scaled` `kind::mxf8f6f4`
        with graceful fallback when `tl.dot_scaled` is unavailable)

    `sm_86` Guard:
      CUDA devices with compute capability `< (8, 9)` (e.g. RTX 3080 `sm_86`) raise
      `RuntimeError` by default. Set `allow_sm86_fallback=True` with `backend in
      ("native", "mxfp8")` to opt into simulated-FP8 fallback on `sm_86` for testing.

    Call BEFORE `torch.compile` and BEFORE CUDA Graph capture so FP8 linears compose
    cleanly with TorchInductor and static CUDA graphs.
    """
    if fp8_backend is not None:
        if backend != "torchao" and backend != fp8_backend:
            raise ValueError(
                f"Conflicting backend={backend!r} and fp8_backend={fp8_backend!r}."
            )
        backend = fp8_backend

    if recipe not in VALID_FP8_RECIPES:
        raise ValueError(
            f"Unknown FP8 recipe {recipe!r}. Expected one of {VALID_FP8_RECIPES}."
        )
    if backend not in VALID_FP8_BACKENDS:
        raise ValueError(
            f"Unknown FP8 backend {backend!r}. Expected one of {VALID_FP8_BACKENDS}."
        )
    if dw_mode not in VALID_FP8_DW_MODES:
        raise ValueError(
            f"Unknown FP8 dw_mode {dw_mode!r}. Expected one of {VALID_FP8_DW_MODES}."
        )

    has_cuda_param = False
    cuda_device = None
    for p in model.parameters():
        if getattr(p, "is_cuda", False):
            has_cuda_param = True
            dev = getattr(p, "device", None)
            if isinstance(dev, torch.device) and dev.type == "cuda":
                cuda_device = dev
                break
    if has_cuda_param:
        cap = _get_cuda_device_capability(cuda_device)
        if cap < (8, 9):
            if not (allow_sm86_fallback and backend in ("native", "mxfp8")):
                raise RuntimeError(
                    f"--fp8 requires CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell), "
                    f"got sm_{cap[0]}{cap[1]} (pass allow_sm86_fallback=True with "
                    f"backend='native'/'mxfp8' for simulated-FP8 debugging)"
                )

    if backend == "native":
        return convert_to_native_fp8_training(
            model,
            min_dim=min_dim,
            require_32_aligned=require_32_aligned,
            guard_down_proj=guard_down_proj,
            use_fast_accum=use_fast_accum,
            dw_mode=dw_mode,
            persistent_dw_acc=persistent_dw_acc,
            dw_beta=dw_beta,
            sr_seed=sr_seed,
            stale_weight_policy=stale_weight_policy,
        )

    if backend == "mxfp8":
        return convert_to_mxfp8_training(
            model,
            min_dim=min_dim,
            require_32_aligned=True,
            guard_down_proj=guard_down_proj,
            use_fast_accum=use_fast_accum,
            dw_mode=dw_mode,
            persistent_dw_acc=persistent_dw_acc,
            dw_beta=dw_beta,
            sr_seed=sr_seed,
            stale_weight_policy=stale_weight_policy,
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
