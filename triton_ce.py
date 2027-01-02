"""Specialized fused Triton Linear-CE kernels for small D (e.g. D=64), huge V (248,320).

Design tailored for Blackwell (sm_120, 128 MiB L2 cache, 188 SMs, Triton 3.8.0):
  - Never materializes [N, V] logits in HBM (extra scratch memory < 2 MiB vs 31.3 GiB for
    CCE torch_compile).
  - Forward (N-parallel): keeps x_tile [BLOCK_N, D_PAD] in registers/SRAM and streams
    L2-resident W [BLOCK_V, D_PAD] (30.3 MiB for 248,320 x 64 bf16, fits 4x in L2) with
    base-2 online LSE (exp2/log2), hoisted pointer increments, EVEN_V/EVEN_D fast paths
    (Qwen V=248,320 = 970*256, D=64), and single-pass target logit gather.
  - Backward dX (N-parallel): zero atomics; recomputes probs from saved base-2 LSE,
    accumulates probs @ W in fp32 via tensor cores, subtracts W[t_n] once, scales in fp32.
  - Backward dW (V-parallel): zero atomics; keeps w_tile [BLOCK_V, D_PAD] in registers and
    streams L2-resident X [BLOCK_N, D_PAD] (4-8 MiB); stores +inf in LSE2 for ignored tokens
    so inner loop skips target-mask loads completely, followed by a single fp32 index_add_
    for the sparse target term.
  - Dual-exit single-pass fused CE (`triton_dual_linear_cross_entropy`): streams the 30.3 MiB
    W matrix ONCE across forward, dX, and dW when computing two exits (e.g. stochastic aux +
    final exit) against shared weight & targets, cutting W L2/HBM traffic and dW writes 2x.
  - Zero CPU-GPU syncs (.item() / nonzero() / argsort()), all-ignored safe, CUDA-graph safe,
    fp16-underflow-safe via PROB_SCALE, and registered as torch.library.custom_op for 0
    torch.compile graph breaks.
"""

from __future__ import annotations

import os
import weakref
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def has_triton_ce() -> bool:
    """Return True when Triton is installed and fused ops are not disabled via NO_FUSED_OPS=1."""
    return HAS_TRITON and os.environ.get("NO_FUSED_OPS", "0") != "1"


# P1-1 fix: advertise on-the-fly W2 support. All fused Triton CE entry points
# (single/dual/multi, fwd+bwd) accept `weight_h2=None` and rebuild w2 tiles in
# registers from the streamed W tiles plus the tiny [D] `w2_mean` vector, so no
# [V, D] W2 tensor (and no [V, D] autograd graph) is ever materialized. Verified
# by tests/test_v4_gate_r1_fixes.py::test_supports_onfly_w2_path_complete.
SUPPORTS_ONFLY_W2 = True


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _config_axis_values(configs, axis: str) -> set[int]:
    """Distinct values of a BLOCK_* axis across an autotune config list."""
    vals = set()
    for c in configs:
        v = c.kwargs.get(axis)
        if v is not None:
            vals.add(int(v))
    return vals


def _even_divisible(size: int, tiles) -> bool:
    """True when `size` is divisible by every tile value an autotune config may pick.

    The kernels use EVEN_V/EVEN_N to skip bounds masks on the streamed axis, which is
    only sound when the size is a multiple of *every* candidate BLOCK_V/BLOCK_N (the
    old hardcoded `size % 256 == 0` gate was wrong for configs with 16/32/64-wide
    tiles whenever the size was an odd multiple of 256, and needlessly pessimistic
    for sizes like 96 that are divisible by all real tiles but not by 256).
    """
    tiles = [int(t) for t in tiles if int(t) > 1]
    if not tiles:
        return True
    return all(size % t == 0 for t in tiles)


def _matmul_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.bfloat16 or weight.dtype == torch.bfloat16:
        return torch.bfloat16
    if x.dtype == torch.float16 or weight.dtype == torch.float16:
        return torch.float16
    return torch.float32


_HEAD_CAST_CACHE: dict = {}
_HEAD_CAST_CACHE_MAX = 8


def _cast_weight_mm_cached(weight: torch.Tensor, mm_dtype: torch.dtype) -> torch.Tensor:
    """Cast a master fp32 head weight to the matmul dtype, caching bf16/fp16 casts.

    The tied vocab head is 95 MB at V=248,320,D=64 and is re-cast on every fwd/bwd
    fused_linear_logprob call. Cache keyed by tensor identity/version/shape/stride/
    dtype/device/data_ptr/_w_mut_counter with a weakref liveness check (safe across
    in-place updates because ``_version`` increments, plus the explicit mutation
    counter for fused AdamW / row-sparse steps that skip ``_version``); never caches
    FakeTensors or CUDA-graph capture.
    """
    if weight.dtype == mm_dtype:
        return weight if weight.is_contiguous() else weight.contiguous()
    can_cache = not isinstance(weight, torch._subclasses.FakeTensor)
    if can_cache and weight.is_cuda:
        try:
            can_cache = not torch.cuda.is_current_stream_capturing()
        except Exception:
            can_cache = True
    if not can_cache:
        out = weight.to(mm_dtype)
        return out if out.is_contiguous() else out.contiguous()
    try:
        version = int(weight._version)
    except Exception:
        version = -1
    mut_counter = int(getattr(weight, "_w_mut_counter", 0))
    key = (
        id(weight),
        version,
        mut_counter,
        tuple(weight.shape),
        tuple(weight.stride()),
        mm_dtype,
        str(weight.device),
        int(weight.data_ptr()),
    )
    entry = _HEAD_CAST_CACHE.get(key)
    if entry is not None:
        ref, cached = entry
        if ref() is weight and cached.dtype == mm_dtype and cached.device == weight.device:
            return cached
    cast = weight.to(mm_dtype)
    if not cast.is_contiguous():
        cast = cast.contiguous()
    if len(_HEAD_CAST_CACHE) >= _HEAD_CAST_CACHE_MAX:
        try:
            _HEAD_CAST_CACHE.pop(next(iter(_HEAD_CAST_CACHE)))
        except Exception:
            _HEAD_CAST_CACHE.clear()
    try:
        _HEAD_CAST_CACHE[key] = (weakref.ref(weight), cast)
    except TypeError:
        pass
    return cast


def _quad_ce_dw2_fuse_enabled(
    need_w2_for_chain: bool,
    w_dtype: Optional[torch.dtype] = None,
    mm_dtype: Optional[torch.dtype] = None,
    *,
    fp8_ce: bool = False,
) -> bool:
    """Whether the fused in-kernel DW2 chain rule runs for Quad-RBF CE dW.

    Mirrors `triton_kd._quad_dw2_fuse_enabled`: the in-kernel fused epilogue
    `dw = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum` (with `w_f = w_tile.float()`)
    is the exact straight-through gradient of the cast forward for every
    `(w_dtype, mm_dtype)` pair, including AMP BF16 (`weight=fp32, mm_dtype=bf16`)
    and rebuilt opt-in FP8-CE (`fp8_ce=True`). Enabling it eliminates the 64 MB
    `dw2_fp32` allocation, second sparse target scatter, and wrapper fold pass.
    `w_dtype`, `mm_dtype`, and `fp8_ce` are accepted for call-site clarity and
    regression tests but deliberately do NOT disable the fuse.
    """
    return bool(need_w2_for_chain)


_SM120_MAX_SMEM_BYTES = 101376
# ptxas allows up to 255 registers/thread; the old 128-reg estimator cap pruned
# healthy tiles (e.g. measured 64x128 w4s3 at 228 regs / 0 spills) and blocked
# BV=256. Keep a conservative cap at the hardware limit.
_PTXAS_MAX_REGS = 255.0
# P2-9: smallest absmax whose 448/amax reciprocal is still finite in fp32.
_FP8_RECIP_AMAX_MIN = 448.0 / torch.finfo(torch.float32).max


def _device_supports_fp8(device: torch.device) -> bool:
    """True when `device` is a CUDA GPU with compute capability >= (8, 9) (Ada/Hopper/Blackwell)."""
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return tuple(torch.cuda.get_device_capability(device)) >= (8, 9)
    except Exception:
        return False


def _fp8_ce_eligible(device: torch.device, d: int) -> bool:
    """True when Triton FP8 CE can run on `device` with embedding dim `d`."""
    return (
        has_triton_ce()
        and _device_supports_fp8(device)
        and max(16, _next_pow2(int(d))) >= 32
    )


def _estimate_ce_smem_bytes(
    block_n: int,
    block_v: int,
    d_pad: int,
    num_stages: int,
    elem_bytes: int,
    *,
    is_dw: bool = False,
    is_dual: bool = False,
    is_quad: bool = False,
    e_exits: Optional[int] = None,
    fp8_prequant: bool = False,
) -> int:
    """Conservative dynamic SMEM estimate (bytes) for Triton linear-CE tiles."""
    exits = max(1, int(e_exits)) if e_exits is not None else (2 if is_dual else 1)
    per_exit = 2 if is_quad else 1
    if is_dw:
        static_rows = block_v
        # Each exit streams H (and Q when quadratic) tiles of shape [BLOCK_N, D_PAD].
        stream_rows = exits * per_exit * block_n
    else:
        # Each exit holds H (and Q when quadratic) resident tiles of shape [BLOCK_N, D_PAD].
        static_rows = exits * per_exit * block_n
        # FP8 prequant fwd/dx loads TWO [BLOCK_V, D_PAD] streams (W_FP8 and W2_FP8).
        stream_rows = block_v * (2 if fp8_prequant else 1)
    return (static_rows + stream_rows * max(1, int(num_stages))) * int(d_pad) * int(elem_bytes)


def _estimate_ce_acc_regs(
    block_n: int,
    block_v: int,
    num_warps: int,
    *,
    n_acc: int = 1,
    d_pad: int = 0,
    is_dw: bool = False,
    is_quad: bool = False,
    e_exits: int = 1,
) -> float:
    """Estimated fp32 registers per thread for live CE dot + grad accumulators.

    Always counts the `[BLOCK_N, BLOCK_V]` logits tile (`n_acc * BN * BV`).
    When `d_pad > 0`, also counts live fp32 gradient accumulators so autotune
    pruning rejects spill-prone tiles (e.g. BV=256, BN=128, warps=8, D=64):
      - `is_dw=True`: `2 * BV * D_PAD` (quad `dw_acc` + `dw2_acc`) or `BV * D_PAD`
      - `is_dw=False`: `2 * BN * D_PAD * E` (quad `dh_acc` + `dq_acc` / online `ah` + `aq`)
        or `BN * D_PAD * E`
    """
    bn = int(block_n)
    bv = int(block_v)
    dp = max(0, int(d_pad))
    logit_elems = max(1, int(n_acc)) * bn * bv
    grad_elems = 0
    if dp > 0:
        per_exit = 2 if is_quad else 1
        if is_dw:
            grad_elems = per_exit * bv * dp
        else:
            grad_elems = per_exit * bn * dp * max(1, int(e_exits))
    return (logit_elems + grad_elems) / (32.0 * max(1, int(num_warps)))


def _choose_split_v(n: int, v: int, num_sms: int = 188) -> int:
    """Choose deterministic split-V factor for fwd/dx launches to balance SM waves.

    Old code pinned every N > 16384 to split_v=1, under-utilizing the 188 SMs on
    Blackwell G4 (e.g. N=32768 has only 128 BLOCK_N=256 CTAs). Picks the split in
    [1, min(8, V // 512)] that minimizes ``ceil(ctas * split / num_sms) / split``
    (wave-tail time), breaking ties toward the smaller split. Still returns 1
    when N is invalid, V < 2048, or the unsplit grid already fills SM waves.
    """
    if n <= 0 or v < 2048:
        return 1
    ctas = (int(n) + 255) // 256
    sms = max(1, int(num_sms))
    if ctas <= 0 or ctas >= sms:
        return 1
    max_s = max(1, min(8, int(v) // 512))
    if max_s <= 1:
        return 1
    best_s = 1
    best_cost = float((ctas + sms - 1) // sms)
    for cand in range(2, max_s + 1):
        total = ctas * cand
        waves = (total + sms - 1) // sms
        cost = float(waves) / float(cand)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_s = cand
    return int(best_s)


def _choose_online_split_v(
    n: int,
    v: int,
    e_exits: int = 1,
    num_sms: int = 188,
    block_n_est: int = 128,
) -> int:
    """Choose deterministic split-V factor for multi-exit online FWD+DX CE.

    Kept separate from `_choose_split_v` (which legacy single-exit tests pin to 1 when
    ctas >= sms). Prefers exact 256-aligned divisors of V (e.g. S_V=5 for Qwen3
    V=248,320 = 5 * 194 * 256, giving EVEN_V=True on every split) to collapse SM
    wave-tail stalls on B=16/32 E=1..2 workloads.
    """
    env = os.environ.get("TRITON_CE_ONLINE_SPLIT_V", "").strip()
    if env:
        try:
            forced = int(env)
            if forced <= 1:
                return 1
            if int(v) >= 512 and int(n) > 0:
                return min(forced, max(1, int(v) // 256))
            return 1
        except ValueError:
            pass
    if n <= 0 or v < 16384 or e_exits <= 0:
        return 1
    sms = max(1, int(num_sms))
    bn = max(16, int(block_n_est))
    base_ctas = int(e_exits) * ((int(n) + bn - 1) // bn)
    if base_ctas <= 0:
        return 1
    max_s = min(5, int(v) // 2048)
    if max_s <= 1:
        return 1
    base_cost = float((base_ctas + sms - 1) // sms)
    exact_cands = [s for s in range(2, max_s + 1) if (int(v) % (s * 256)) == 0]
    cands = exact_cands if exact_cands else list(range(2, max_s + 1))
    best_s = 1
    best_cost = base_cost
    for s in cands:
        total = base_ctas * s
        waves = (total + sms - 1) // sms
        cost = float(waves) / float(s)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_s = s
    if best_s > 1 and best_cost <= base_cost * 0.96 + 1e-9:
        return int(best_s)
    return 1


_TMA_ALLOCATOR_SET = False


def _ensure_triton_tma_allocator() -> bool:
    """Install a lightweight CUDA scratch allocator for Triton 3.x TMA descriptors."""
    global _TMA_ALLOCATOR_SET
    if not HAS_TRITON or not hasattr(triton, "set_allocator"):
        return False
    # Triton 3.9 stores the allocator in a ContextVar; set it in the current
    # execution context every time (torch.compile/autograd can run kernels in a
    # fresh context where the import-time value is not visible).
    if True:
        def _alloc_fn(size: int, alignment: int, stream: int):
            return torch.empty(size, device="cuda", dtype=torch.int8)

        triton.set_allocator(_alloc_fn)
        _TMA_ALLOCATOR_SET = True
    return True


def _can_use_tma_ce(
    device: torch.device,
    tensor: torch.Tensor,
    d: int,
    d_pad: int,
    elem_bytes: int,
) -> bool:
    """True when hardware TMA descriptor loads are safe and supported for `tensor`.

    Cleanly returns False on sm_86 (Ampere/RTX 3080, where TMA hardware is absent),
    CPU, non-16B-aligned strides/pointers, non-pow2 D, or when TRITON_CE_DISABLE_TMA=1.
    """
    if os.environ.get("TRITON_CE_DISABLE_TMA", "0") == "1":
        return False
    if not has_tma_descriptors(device):
        return False
    if d_pad > 256:
        # TMA tensor-map box dimensions are capped at 256 elements per axis (P2-7).
        return False
    if d != d_pad or d_pad < 16 or ((d * elem_bytes) % 16) != 0:
        return False
    if tensor.ndim < 2 or tensor.stride(-1) != 1:
        return False
    if ((tensor.stride(-2) * elem_bytes) % 16) != 0:
        return False
    if not isinstance(tensor, torch._subclasses.FakeTensor):
        if (int(tensor.data_ptr()) % 16) != 0:
            return False
    return _ensure_triton_tma_allocator()


def wave_balanced_dw_grid(
    v: int,
    block_v: int,
    num_sms: int = 188,
    *,
    persistent: bool = True,
    max_ctas_per_sm: int = 2,
) -> Tuple[int, bool]:
    """Wave-balanced persistent CTA count for V-parallel dw kernels.

    On sm_120 (188 SMs) with V=248,320, non-persistent BV=256 launches 970 CTAs
    (5.16 waves -> 14% tail bubble). Launching `min(total_tiles, num_sms * max_ctas_per_sm)`
    persistent CTAs that grid-stride over V keeps L2-resident H/Q warm across V-tiles
    and avoids wave-tail bubbles. Returns `(num_ctas, use_persistent)`.
    """
    if block_v < 1:
        raise ValueError(f"block_v must be >= 1, got {block_v}")
    total_tiles = (max(0, int(v)) + int(block_v) - 1) // int(block_v)
    if total_tiles == 0:
        return 0, False
    sms = max(1, int(num_sms))
    cap = max(1, sms * max(1, int(max_ctas_per_sm)))
    if persistent and total_tiles > cap:
        return cap, True
    return total_tiles, False


def quantize_block32_e4m3(
    x: torch.Tensor,
    *,
    block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor along its last dim into block-32 `float8_e4m3fn` + fp32 block scales.

    Never uses `e5m2`: block-32 `e4m3` preserves small tail probabilities even at peaked
    `p_max=0.9` (0.19% mass lost vs 7.73% rowwise e4m3) without e5m2's 2-bit mantissa hit.
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be > 0, got {bs}")
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    pad = (bs - (last_dim % bs)) % bs
    x_f = x.float()
    if pad > 0:
        x_f = torch.nn.functional.pad(x_f, (0, pad))
    n_blocks = x_f.shape[-1] // bs
    x_blk = x_f.reshape(*orig_shape[:-1], n_blocks, bs)
    fp8_max = 448.0
    inv_fp8_max = 1.0 / fp8_max
    amax = x_blk.abs().amax(dim=-1)
    inv_sc = torch.where(amax > 0.0, fp8_max / amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(amax))
    scales = torch.where(amax > 0.0, amax * inv_fp8_max, torch.ones_like(amax)).contiguous()
    q_blk = (x_blk * inv_sc.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    q_flat = q_blk.reshape(*orig_shape[:-1], n_blocks * bs)
    if pad > 0:
        q_flat = q_flat[..., :last_dim]
    return q_flat.contiguous(), scales


def dequantize_block32_e4m3(
    x_fp8: torch.Tensor,
    scales: torch.Tensor,
    *,
    block_size: int = 32,
) -> torch.Tensor:
    """Dequantize block-32 `float8_e4m3fn` tensor back to fp32."""
    bs = int(block_size)
    orig_shape = x_fp8.shape
    last_dim = orig_shape[-1]
    pad = (bs - (last_dim % bs)) % bs
    x_f = x_fp8.float()
    if pad > 0:
        x_f = torch.nn.functional.pad(x_f, (0, pad))
    n_blocks = x_f.shape[-1] // bs
    out = (x_f.reshape(*orig_shape[:-1], n_blocks, bs) * scales.float().unsqueeze(-1)).reshape(
        *orig_shape[:-1], n_blocks * bs
    )
    if pad > 0:
        out = out[..., :last_dim]
    return out


def _prequantize_fp8_w_w2(
    w_mm: torch.Tensor,
    w2_mean: torch.Tensor,
    *,
    shared_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-quantize W and W2 once per step into row-scaled float8_e4m3fn + fp32 row scales.

    When `shared_scale=True` (default, F3), W and W2 share one per-row scale
    `s_w[v] = max(absmax(W[v]), absmax(W2[v])) / 448.0`, halving FP8 logit accumulators
    from 2 to 1 and halving p-quantization ALU in dx/dw.
    Uses a 1-pass fused Triton kernel on CUDA (reading W once with reciprocal multiply,
    no intermediate [V, D] fp32 tensors) and falls back to an exact reciprocal-multiply
    PyTorch path on CPU.
    """
    _ensure_triton_tma_allocator()
    V, D = w_mm.shape
    device = w_mm.device
    if has_triton_ce() and w_mm.is_cuda and w2_mean.is_cuda and V > 0 and D > 0:
        w_c = w_mm.contiguous()
        w2m_c = w2_mean.float().contiguous()
        w_fp8 = torch.empty((V, D), dtype=torch.float8_e4m3fn, device=device)
        w2_fp8 = torch.empty((V, D), dtype=torch.float8_e4m3fn, device=device)
        w_scale = torch.empty((V,), dtype=torch.float32, device=device)
        w2_scale = torch.empty((V,), dtype=torch.float32, device=device)
        d_pad = max(16, _next_pow2(D))
        block_v = 128 if d_pad <= 64 else 64
        _prequantize_fp8_w_w2_kernel[(triton.cdiv(V, block_v),)](
            w_c, w2m_c, w_fp8, w_scale, w2_fp8, w2_scale,
            V, D,
            w_c.stride(0), w_c.stride(1),
            w_fp8.stride(0), w_fp8.stride(1),
            D_PAD=d_pad,
            EVEN_D=(D == d_pad),
            BLOCK_V=block_v,
            SHARED_SCALE=bool(shared_scale),
        )
        return w_fp8, w_scale, w2_fp8, w2_scale

    fp8_max = 448.0
    inv_fp8_max = 1.0 / fp8_max
    w_f = w_mm.float()
    w2_mm = (w_f * w_f - w2_mean.unsqueeze(0)).to(w_mm.dtype)
    w2_f = w2_mm.float()
    w_amax = w_f.abs().amax(dim=1)
    w2_amax = w2_f.abs().amax(dim=1)
    if shared_scale:
        sh_amax = torch.maximum(w_amax, w2_amax)
        sh_inv = torch.where(sh_amax > 0.0, fp8_max / sh_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(sh_amax))
        sh_scale = torch.where(sh_amax > 0.0, sh_amax * inv_fp8_max, torch.ones_like(sh_amax)).contiguous()
        w_fp8 = (w_f * sh_inv.unsqueeze(1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
        w2_fp8 = (w2_f * sh_inv.unsqueeze(1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
        return w_fp8, sh_scale, w2_fp8, sh_scale.clone()

    w_inv = torch.where(w_amax > 0.0, fp8_max / w_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(w_amax))
    w_scale = torch.where(w_amax > 0.0, w_amax * inv_fp8_max, torch.ones_like(w_amax)).contiguous()
    w_fp8 = (w_f * w_inv.unsqueeze(1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()

    w2_inv = torch.where(w2_amax > 0.0, fp8_max / w2_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(w2_amax))
    w2_scale = torch.where(w2_amax > 0.0, w2_amax * inv_fp8_max, torch.ones_like(w2_amax)).contiguous()
    w2_fp8 = (w2_f * w2_inv.unsqueeze(1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, w_scale, w2_fp8, w2_scale


def _prequantize_fp8_hq(
    h_mm: torch.Tensor,
    q_mm: torch.Tensor,
    *,
    shared_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-quantize stacked H/Q [E, N, D] once per step into row-scaled float8_e4m3fn.

    When `shared_scale=True` (default, F3), H and Q share one per-row scale
    `s_hq[n] = max(absmax(H[n]), absmax(Q[n])) / 448.0`.
    Eliminates per-CTA in-loop H/Q re-quantization inside dw (~12.2B redundant ops at
    E=3, N=32768, V=248320) and replaces per-element divisions with reciprocal multiplies.
    """
    _ensure_triton_tma_allocator()
    E, N, D = h_mm.shape
    EN = E * N
    device = h_mm.device
    if has_triton_ce() and h_mm.is_cuda and q_mm.is_cuda and EN > 0 and D > 0:
        h_c = h_mm.contiguous().reshape(EN, D)
        q_c = q_mm.contiguous().reshape(EN, D)
        h_fp8 = torch.empty((EN, D), dtype=torch.float8_e4m3fn, device=device)
        q_fp8 = torch.empty((EN, D), dtype=torch.float8_e4m3fn, device=device)
        h_scale = torch.empty((EN,), dtype=torch.float32, device=device)
        q_scale = torch.empty((EN,), dtype=torch.float32, device=device)
        d_pad = max(16, _next_pow2(D))
        block_n = 128 if d_pad <= 64 else 64
        _prequantize_fp8_hq_kernel[(triton.cdiv(EN, block_n),)](
            h_c, q_c, h_fp8, h_scale, q_fp8, q_scale,
            EN, D,
            h_c.stride(0), h_c.stride(1),
            q_c.stride(0), q_c.stride(1),
            h_fp8.stride(0), h_fp8.stride(1),
            D_PAD=d_pad,
            EVEN_D=(D == d_pad),
            BLOCK_N=block_n,
            SHARED_SCALE=bool(shared_scale),
        )
        return (
            h_fp8.reshape(E, N, D),
            h_scale.reshape(E, N),
            q_fp8.reshape(E, N, D),
            q_scale.reshape(E, N),
        )

    fp8_max = 448.0
    inv_fp8_max = 1.0 / fp8_max
    h_f = h_mm.float()
    q_f = q_mm.float()
    h_amax = h_f.abs().amax(dim=-1)
    q_amax = q_f.abs().amax(dim=-1)
    if shared_scale:
        sh_amax = torch.maximum(h_amax, q_amax)
        sh_inv = torch.where(sh_amax > 0.0, fp8_max / sh_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(sh_amax))
        sh_scale = torch.where(sh_amax > 0.0, sh_amax * inv_fp8_max, torch.ones_like(sh_amax)).contiguous()
        h_fp8 = (h_f * sh_inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
        q_fp8 = (q_f * sh_inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
        return h_fp8, sh_scale, q_fp8, sh_scale.clone()

    h_inv = torch.where(h_amax > 0.0, fp8_max / h_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(h_amax))
    h_scale = torch.where(h_amax > 0.0, h_amax * inv_fp8_max, torch.ones_like(h_amax)).contiguous()
    h_fp8 = (h_f * h_inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()

    q_inv = torch.where(q_amax > 0.0, fp8_max / q_amax.clamp(min=_FP8_RECIP_AMAX_MIN), torch.ones_like(q_amax))
    q_scale = torch.where(q_amax > 0.0, q_amax * inv_fp8_max, torch.ones_like(q_amax)).contiguous()
    q_fp8 = (q_f * q_inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
    return h_fp8, h_scale, q_fp8, q_scale


def _smem_budget_bytes(d_pad: int, elem_bytes: int, device_smem_limit: int = _SM120_MAX_SMEM_BYTES) -> int:
    """Return an sm_120-safe SMEM budget (<= 101,376 B) with headroom for large D / fp32."""
    cap = min(int(device_smem_limit), _SM120_MAX_SMEM_BYTES)
    if d_pad >= 128 or elem_bytes >= 4:
        return min(cap, 81920)
    return min(cap, 98304)


def _ce_select_fallback_config(
    pool,
    *,
    configs,
    d_pad: int,
    elem_bytes: int,
    is_dw: bool,
    is_dual: bool,
    is_quad: bool,
    e_exits: Optional[int],
    fp8_mode: bool,
    fp8_prequant: bool,
    device_smem_limit: int = _SM120_MAX_SMEM_BYTES,
):
    """Select a <=hard-SMEM-budget fallback config (P1-4).

    Returns `(existing_config, None)` when a config from `pool` fits the hard cap,
    or `(None, (synth_block_n, synth_block_v, synth_num_stages))` when a minimal
    num_stages=1 config fits, else raises RuntimeError instead of returning an
    over-budget config that would trigger OutOfResources.
    """
    hard_budget = min(int(device_smem_limit), _SM120_MAX_SMEM_BYTES)

    def _smem_obj(c) -> int:
        return _estimate_ce_smem_bytes(
            int(c.kwargs.get("BLOCK_N", 64)),
            int(c.kwargs.get("BLOCK_V", 64)),
            d_pad,
            int(getattr(c, "num_stages", 2)),
            elem_bytes,
            is_dw=is_dw,
            is_dual=is_dual,
            is_quad=is_quad,
            e_exits=e_exits,
            fp8_prequant=fp8_prequant,
        )

    hard_kept = [c for c in pool if _smem_obj(c) <= hard_budget]
    if hard_kept:
        return min(hard_kept, key=_smem_obj), None

    min_n = min(int(c.kwargs.get("BLOCK_N", 16)) for c in configs)
    min_v = min(int(c.kwargs.get("BLOCK_V", 16)) for c in configs)
    if fp8_mode:
        if is_dw:
            synth_n = max(32, min_n)
            synth_v = max(16, min_v)
        else:
            synth_n = max(16, min_n)
            synth_v = max(32, min_v)
    else:
        synth_n = max(16, min_n)
        synth_v = max(16, min_v)
    synth_est = _estimate_ce_smem_bytes(
        synth_n,
        synth_v,
        d_pad,
        1,
        elem_bytes,
        is_dw=is_dw,
        is_dual=is_dual,
        is_quad=is_quad,
        e_exits=e_exits,
        fp8_prequant=fp8_prequant,
    )
    if synth_est <= hard_budget:
        return None, (synth_n, synth_v, 1)
    raise RuntimeError(
        f"Triton CE config for D_PAD={d_pad}, elem_bytes={elem_bytes}, "
        f"is_dw={is_dw}, is_dual={is_dual}, is_quad={is_quad}, "
        f"fp8_prequant={fp8_prequant} needs {synth_est} B SMEM > "
        f"hard budget {hard_budget} B even at minimum tile/stage."
    )


if HAS_TRITON:
    # Tuned for sm_120 (188 SMs, 128 MiB L2, 99 KiB = 101,376 B opt-in SMEM/SM):
    # Includes high-throughput tiles for D=64 bf16 plus smaller num_stages=2 tiles for
    # D=128/256 and fp32 so autotune never hits OutOfResources on Blackwell sm_120.
    _FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=3),
    ]

    _DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=3),
    ]

    _DUAL_FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
    ]

    _DUAL_DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ]

    def _make_smem_pruner(
        *, is_dw: bool, is_dual: bool, is_quad: bool = False, fused_acc: bool = False
    ):
        def _prune(configs, named_args, **kwargs):
            d_pad = int(kwargs.get("D_PAD", named_args.get("D_PAD", 64)))
            e_exits_raw = kwargs.get("E_EXITS", named_args.get("E_EXITS", None))
            e_exits = int(e_exits_raw) if e_exits_raw is not None else None
            fp8_mode = bool(kwargs.get("FP8_MODE", named_args.get("FP8_MODE", False)))
            prequant_w = bool(kwargs.get("PREQUANT_W", named_args.get("PREQUANT_W", False)))
            prequant_hq = bool(kwargs.get("PREQUANT_HQ", named_args.get("PREQUANT_HQ", False)))
            fp8_prequant = bool(fp8_mode and (prequant_w or prequant_hq))
            w_ptr = named_args.get("W_ptr")
            is_ieee = (
                bool(kwargs.get("USE_IEEE", False))
                or bool(named_args.get("USE_IEEE", False))
                or getattr(w_ptr, "dtype", None) == torch.float32
            )
            elem_bytes = 4 if is_ieee else (1 if fp8_mode else 2)
            device_smem = _SM120_MAX_SMEM_BYTES
            if isinstance(w_ptr, torch.Tensor) and w_ptr.is_cuda:
                try:
                    props = torch.cuda.get_device_properties(w_ptr.device)
                    optin = getattr(props, "shared_memory_per_block_optin", 0)
                    if optin and optin > 0:
                        device_smem = min(device_smem, int(optin))
                except Exception:
                    pass
            budget = _smem_budget_bytes(d_pad, elem_bytes, device_smem_limit=device_smem)
            hard_budget = min(int(device_smem), _SM120_MAX_SMEM_BYTES)

            def _smem(c) -> int:
                return _estimate_ce_smem_bytes(
                    int(c.kwargs.get("BLOCK_N", 64)),
                    int(c.kwargs.get("BLOCK_V", 64)),
                    d_pad,
                    int(getattr(c, "num_stages", 2)),
                    elem_bytes,
                    is_dw=is_dw,
                    is_dual=is_dual,
                    is_quad=is_quad,
                    e_exits=e_exits,
                    fp8_prequant=fp8_prequant,
                )

            pool = configs
            if fp8_mode:
                # FP8 tl.dot requires reduction dim K >= 32 on sm_89/sm_90/sm_120
                # (K=BLOCK_V in dx, K=BLOCK_N in dw); drop <32 tiles so Triton never
                # fails min_dot_size during autotune.
                fp8_valid = [
                    c
                    for c in configs
                    if int(c.kwargs.get("BLOCK_N", 0)) >= 32
                    and int(c.kwargs.get("BLOCK_V", 0)) >= 32
                ]
                if fp8_valid:
                    pool = fp8_valid
            kept = [c for c in pool if _smem(c) <= budget]
            # Accumulator register cap: keep live [BLOCK_N, BLOCK_V] logits +
            # 2*BN*D (dx/online) or 2*BV*D (dw) fp32 accumulators <= ptxas's
            # 255-register limit (the old 128 cap pruned spill-free BV=256 tiles).
            eff_exits = e_exits if e_exits is not None else (2 if is_dual else 1)
            # P2-8: dual / quad kernels keep two live [BLOCK_N, BLOCK_V] logits tiles.
            n_acc = max(1, int(eff_exits)) if is_dual else (2 if is_quad else 1)
            if fused_acc and not is_dual:
                n_acc = 1
            reg_safe = [
                c
                for c in kept
                if _estimate_ce_acc_regs(
                    int(c.kwargs.get("BLOCK_N", 64)),
                    int(c.kwargs.get("BLOCK_V", 64)),
                    int(getattr(c, "num_warps", 4)),
                    n_acc=n_acc,
                    d_pad=d_pad,
                    is_dw=is_dw,
                    is_quad=is_quad,
                    e_exits=eff_exits,
                )
                <= _PTXAS_MAX_REGS
            ]
            if reg_safe:
                kept = reg_safe
            if eff_exits >= 2 and not is_dw:
                # Multi-exit dx keeps per-exit [BLOCK_N, D_PAD] fp32 accumulators live
                # across the V loop; require 8 warps for BLOCK_N >= 128.
                spill_safe = [
                    c
                    for c in kept
                    if int(c.kwargs.get("BLOCK_N", 0)) < 128
                    or int(getattr(c, "num_warps", 4)) >= 8
                ]
                if spill_safe:
                    kept = spill_safe
                else:
                    kept = [
                        c for c in kept if int(c.kwargs.get("BLOCK_N", 0)) <= 64
                    ] or kept
            if eff_exits >= 2 and is_ieee:
                # fp32 IEEE FMA dot products spill massively in ptxas on large multi-exit tiles.
                small = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) <= 64 and c.kwargs.get("BLOCK_V", 0) <= 64
                ]
                if small:
                    kept = small
            elif d_pad <= 64 and elem_bytes <= 2:
                # Skip tiny fallback tiles for fast D<=64 bf16/fp16/fp8 autotuning.
                fast = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) >= 64 and c.kwargs.get("BLOCK_V", 0) >= 64
                ]
                if fast:
                    kept = fast
            elif d_pad == 128 and elem_bytes <= 2:
                # Skip tiny <32 fallback tiles for D=128 bf16/fp16.
                fast = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) >= 32 and c.kwargs.get("BLOCK_V", 0) >= 32
                ]
                if fast:
                    kept = fast
            if kept:
                return kept
            # P1-4: never fail open with an over-budget config. Try configs under the
            # hard device SMEM cap (e.g. D=576 bf16 single-tile), then synthesize a
            # minimal num_stages=1 config, and finally raise a clear error.
            existing, synth_spec = _ce_select_fallback_config(
                pool,
                configs=configs,
                d_pad=d_pad,
                elem_bytes=elem_bytes,
                is_dw=is_dw,
                is_dual=is_dual,
                is_quad=is_quad,
                e_exits=e_exits,
                fp8_mode=fp8_mode,
                fp8_prequant=fp8_prequant,
                device_smem_limit=device_smem,
            )
            if existing is not None:
                return [existing]
            synth_n, synth_v, synth_ns = synth_spec
            return [
                triton.Config(
                    {"BLOCK_N": synth_n, "BLOCK_V": synth_v},
                    num_warps=4,
                    num_stages=synth_ns,
                )
            ]

        return _prune

    _prune_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=False)
    _prune_dw_configs = _make_smem_pruner(is_dw=True, is_dual=False)
    _prune_dual_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=True)
    _prune_dual_dw_configs = _make_smem_pruner(is_dw=True, is_dual=True)
    _prune_quad_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=False, is_quad=True, fused_acc=True)
    _prune_quad_dw_configs = _make_smem_pruner(is_dw=True, is_dual=False, is_quad=True, fused_acc=True)
    _prune_dual_quad_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=True, is_quad=True)
    _prune_dual_quad_dw_configs = _make_smem_pruner(is_dw=True, is_dual=True, is_quad=True)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        LOSS_ptr,
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Load targets FIRST: if every lane in this block is masked
        # (ignore_index / out of range), skip the entire V-loop immediately by
        # setting the loop trip count to 0. Device-side scalar bound: no host
        # sync, no shape/recompile change (CUDA-graph safe). The epilogue below
        # then stores lse2=+inf and loss=0 for all lanes via the existing
        # tl.where(valid, ...) masks.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x_tile = tl.load(
                x_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            m_block = tl.max(logits, axis=1) * LOG2E
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.exp2(logits * LOG2E - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            w_ptrs += w_step

        # Gather W[t_n] after V-loop while W is L2-hot and out of the main loop's live registers.
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            target_logit = target_logit + b_target

        lse_2 = m_i + tl.log2(l_i)
        lse = lse_2 * LN2
        loss_i = tl.where(valid, lse - target_logit + z_loss_weight * (lse * lse), 0.0)
        # Store +inf for ignored tokens so backward dW skips loading targets completely.
        lse_2_store = tl.where(valid, lse_2, float("inf"))
        tl.store(LSE2_ptr + n_offs, lse_2_store, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DX_ptr,
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dxn,
        stride_dxd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first tile early-out: all-masked blocks skip the V-loop.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        scale = tl.load(SCALE_ptr)

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x_tile = tl.load(
                x_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            if PROB_SCALE != 1.0:
                probs_cast = (probs * PROB_SCALE).to(x_tile.dtype)
            else:
                probs_cast = probs.to(x_tile.dtype)

            if USE_IEEE:
                dx_acc = tl.dot(
                    probs_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                dx_acc = tl.dot(probs_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        if PROB_SCALE != 1.0:
            dx_raw = dx_acc * (1.0 / PROB_SCALE) * z_factor[:, None] - w_target.to(tl.float32)
        else:
            dx_raw = dx_acc * z_factor[:, None] - w_target.to(tl.float32)
        dx_out = tl.where(valid[:, None], dx_raw * scale, 0.0)
        dx_ptrs = (
            DX_ptr
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        if EVEN_D:
            tl.store(dx_ptrs, dx_out.to(DX_ptr.dtype.element_ty), mask=n_mask[:, None])
        else:
            tl.store(
                dx_ptrs,
                dx_out.to(DX_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )

    @triton.autotune(
        configs=_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DB"],
        prune_configs_by={"early_config_prune": _prune_dw_configs},
    )
    @triton.jit
    def _linear_ce_dw_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DW_ptr,
        DB_ptr,
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        scale = tl.load(SCALE_ptr)

        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            w_tile = tl.load(
                w_ptrs,
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x_ptrs = (
            X_ptr
            + n_init[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        x_step = BLOCK_N * stride_xn
        lse_ptrs = LSE2_ptr + n_init

        for n_start in range(0, N, BLOCK_N):
            # [C1] Load the lse tile first; skip the entire N-tile when every token
            # in it is masked (lse2 == +inf, stored by the forward early-out).
            if EVEN_N:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse_2 = tl.load(
                    lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
            if tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0:
                if EVEN_N and EVEN_D:
                    x_tile = tl.load(x_ptrs, eviction_policy="evict_last")
                elif EVEN_N:
                    x_tile = tl.load(
                        x_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    if EVEN_D:
                        x_tile = tl.load(
                            x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                        )
                    else:
                        x_tile = tl.load(
                            x_ptrs,
                            mask=n_mask[:, None] & d_mask[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        )

                if USE_IEEE:
                    logits = tl.dot(
                        w_tile, tl.trans(x_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    logits = tl.dot(w_tile, tl.trans(x_tile), out_dtype=tl.float32)
                if HAS_BIAS:
                    logits = logits + b_tile[:, None]

                # Ignored and OOB tokens have lse_2 = +inf, so exp2(-inf) == 0.0 automatically.
                probs = tl.exp2(logits * LOG2E - lse_2[None, :])
                if z_loss_weight != 0.0:
                    z_factor = tl.where(
                        lse_2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0
                    )
                    probs = probs * z_factor[None, :]
                if NEEDS_DB:
                    db_acc += tl.sum(probs, axis=1)
                if NEEDS_DW:
                    if PROB_SCALE != 1.0:
                        probs_cast = (probs * PROB_SCALE).to(w_tile.dtype)
                    else:
                        probs_cast = probs.to(w_tile.dtype)

                    if USE_IEEE:
                        dw_acc = tl.dot(
                            probs_cast,
                            x_tile,
                            acc=dw_acc,
                            input_precision="ieee",
                            out_dtype=tl.float32,
                        )
                    else:
                        dw_acc = tl.dot(probs_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)
            x_ptrs += x_step
            lse_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * scale
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * scale, mask=v_mask)

    # -----------------------------------------------------------------------
    # Dual-exit single-pass fused Triton kernels (stream W ONCE for 2 exits)
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_dual_fwd_dx_configs},
    )
    @triton.jit
    def _dual_linear_ce_fwd_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE1_ptr,
        LSE2_ptr,
        LOSS1_ptr,
        LOSS2_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out shared by both exits: all-masked blocks skip
        # the V-loop entirely and store lse=+inf, loss=0 for both exits.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        x1_ptrs = (
            X1_ptr
            + n_offs[:, None].to(tl.int64) * stride_x1n
            + d_offs[None, :].to(tl.int64) * stride_x1d
        )
        x2_ptrs = (
            X2_ptr
            + n_offs[:, None].to(tl.int64) * stride_x2n
            + d_offs[None, :].to(tl.int64) * stride_x2d
        )
        if EVEN_D:
            x1_tile = tl.load(
                x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
            x2_tile = tl.load(
                x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x1_tile = tl.load(
                x1_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            x2_tile = tl.load(
                x2_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        m1 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        m2 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l2 = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            wt = tl.trans(w_tile)

            if USE_IEEE:
                logits1 = tl.dot(x1_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                logits2 = tl.dot(x2_tile, wt, input_precision="ieee", out_dtype=tl.float32)
            else:
                logits1 = tl.dot(x1_tile, wt, out_dtype=tl.float32)
                logits2 = tl.dot(x2_tile, wt, out_dtype=tl.float32)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits1 = logits1 + b_tile[None, :]
                logits2 = logits2 + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits1 = tl.where(v_mask[None, :], logits1, float("-inf"))
                logits2 = tl.where(v_mask[None, :], logits2, float("-inf"))

            l1_2 = logits1 * LOG2E
            mb1 = tl.max(l1_2, axis=1)
            mn1 = tl.maximum(m1, mb1)
            a1 = tl.where(mn1 == float("-inf"), 0.0, tl.exp2(m1 - mn1))
            l1 = l1 * a1 + tl.sum(tl.exp2(l1_2 - mn1[:, None]), axis=1)
            m1 = mn1

            l2_2 = logits2 * LOG2E
            mb2 = tl.max(l2_2, axis=1)
            mn2 = tl.maximum(m2, mb2)
            a2 = tl.where(mn2 == float("-inf"), 0.0, tl.exp2(m2 - mn2))
            l2 = l2 * a2 + tl.sum(tl.exp2(l2_2 - mn2[:, None]), axis=1)
            m2 = mn2

            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        else:
            w_target = tl.load(
                wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)
        tlogit1 = tl.sum(x1_tile.to(tl.float32) * w_target, axis=1)
        tlogit2 = tl.sum(x2_tile.to(tl.float32) * w_target, axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            tlogit1 = tlogit1 + b_target
            tlogit2 = tlogit2 + b_target

        lse1 = m1 + tl.log2(l1)
        lse2 = m2 + tl.log2(l2)
        lse1_e = lse1 * LN2
        lse2_e = lse2 * LN2
        loss1_i = tl.where(valid, lse1_e - tlogit1 + z_loss_weight * (lse1_e * lse1_e), 0.0)
        loss2_i = tl.where(valid, lse2_e - tlogit2 + z_loss_weight * (lse2_e * lse2_e), 0.0)
        tl.store(LSE1_ptr + n_offs, tl.where(valid, lse1, float("inf")), mask=n_mask)
        tl.store(LSE2_ptr + n_offs, tl.where(valid, lse2, float("inf")), mask=n_mask)
        tl.store(LOSS1_ptr + n_offs, loss1_i, mask=n_mask)
        tl.store(LOSS2_ptr + n_offs, loss2_i, mask=n_mask)

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "COMPUTE_DX1", "COMPUTE_DX2", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_dual_fwd_dx_configs},
    )
    @triton.jit
    def _dual_linear_ce_dx_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE1_ptr,
        LSE2_ptr,
        SCALE1_ptr,
        SCALE2_ptr,
        DX1_ptr,
        DX2_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        stride_dx1n,
        stride_dx1d,
        stride_dx2n,
        stride_dx2d,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        COMPUTE_DX1: tl.constexpr,
        COMPUTE_DX2: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the V-loop and store 0.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        if COMPUTE_DX1:
            scale1 = tl.load(SCALE1_ptr)
            x1_ptrs = (
                X1_ptr
                + n_offs[:, None].to(tl.int64) * stride_x1n
                + d_offs[None, :].to(tl.int64) * stride_x1d
            )
            if EVEN_D:
                x1_tile = tl.load(
                    x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                x1_tile = tl.load(
                    x1_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            lse1 = tl.load(LSE1_ptr + n_offs, mask=n_mask, other=float("inf"))
            dx1_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        if COMPUTE_DX2:
            scale2 = tl.load(SCALE2_ptr)
            x2_ptrs = (
                X2_ptr
                + n_offs[:, None].to(tl.int64) * stride_x2n
                + d_offs[None, :].to(tl.int64) * stride_x2d
            )
            if EVEN_D:
                x2_tile = tl.load(
                    x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                x2_tile = tl.load(
                    x2_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            lse2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))
            dx2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            wt = tl.trans(w_tile)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if COMPUTE_DX1:
                if USE_IEEE:
                    logits1 = tl.dot(x1_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits1 = tl.dot(x1_tile, wt, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits1 = logits1 + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits1 = tl.where(v_mask[None, :], logits1, float("-inf"))
                p1 = tl.exp2(logits1 * LOG2E - lse1[:, None])
                p1_c = (p1 * PROB_SCALE).to(x1_tile.dtype) if PROB_SCALE != 1.0 else p1.to(x1_tile.dtype)
                if USE_IEEE:
                    dx1_acc = tl.dot(
                        p1_c, w_tile, acc=dx1_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dx1_acc = tl.dot(p1_c, w_tile, acc=dx1_acc, out_dtype=tl.float32)

            if COMPUTE_DX2:
                if USE_IEEE:
                    logits2 = tl.dot(x2_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits2 = tl.dot(x2_tile, wt, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits2 = logits2 + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits2 = tl.where(v_mask[None, :], logits2, float("-inf"))
                p2 = tl.exp2(logits2 * LOG2E - lse2[:, None])
                p2_c = (p2 * PROB_SCALE).to(x2_tile.dtype) if PROB_SCALE != 1.0 else p2.to(x2_tile.dtype)
                if USE_IEEE:
                    dx2_acc = tl.dot(
                        p2_c, w_tile, acc=dx2_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dx2_acc = tl.dot(p2_c, w_tile, acc=dx2_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        else:
            w_target = tl.load(
                wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)

        if COMPUTE_DX1:
            z1_f = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse1 * LN2), 0.0)
            dx1_raw = (
                (dx1_acc * (1.0 / PROB_SCALE) * z1_f[:, None] - w_target)
                if PROB_SCALE != 1.0
                else (dx1_acc * z1_f[:, None] - w_target)
            )
            dx1_out = tl.where(valid[:, None], dx1_raw * scale1, 0.0)
            dx1_ptrs = (
                DX1_ptr
                + n_offs[:, None].to(tl.int64) * stride_dx1n
                + d_offs[None, :].to(tl.int64) * stride_dx1d
            )
            if EVEN_D:
                tl.store(dx1_ptrs, dx1_out.to(DX1_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dx1_ptrs,
                    dx1_out.to(DX1_ptr.dtype.element_ty),
                    mask=n_mask[:, None] & d_mask[None, :],
                )

        if COMPUTE_DX2:
            z2_f = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse2 * LN2), 0.0)
            dx2_raw = (
                (dx2_acc * (1.0 / PROB_SCALE) * z2_f[:, None] - w_target)
                if PROB_SCALE != 1.0
                else (dx2_acc * z2_f[:, None] - w_target)
            )
            dx2_out = tl.where(valid[:, None], dx2_raw * scale2, 0.0)
            dx2_ptrs = (
                DX2_ptr
                + n_offs[:, None].to(tl.int64) * stride_dx2n
                + d_offs[None, :].to(tl.int64) * stride_dx2d
            )
            if EVEN_D:
                tl.store(dx2_ptrs, dx2_out.to(DX2_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dx2_ptrs,
                    dx2_out.to(DX2_ptr.dtype.element_ty),
                    mask=n_mask[:, None] & d_mask[None, :],
                )

    @triton.autotune(
        configs=_DUAL_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DB"],
        prune_configs_by={"early_config_prune": _prune_dual_dw_configs},
    )
    @triton.jit
    def _dual_linear_ce_dw_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        LSE1_ptr,
        LSE2_ptr,
        R1_ptr,
        R2_ptr,
        MAXS_ptr,
        DW_ptr,
        DB_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        r1 = tl.load(R1_ptr)
        r2 = tl.load(R2_ptr)
        max_s = tl.load(MAXS_ptr)

        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            w_tile = tl.load(
                w_ptrs,
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x1_ptrs = (
            X1_ptr
            + n_init[:, None].to(tl.int64) * stride_x1n
            + d_offs[None, :].to(tl.int64) * stride_x1d
        )
        x2_ptrs = (
            X2_ptr
            + n_init[:, None].to(tl.int64) * stride_x2n
            + d_offs[None, :].to(tl.int64) * stride_x2d
        )
        x1_step = BLOCK_N * stride_x1n
        x2_step = BLOCK_N * stride_x2n
        lse1_ptrs = LSE1_ptr + n_init
        lse2_ptrs = LSE2_ptr + n_init

        r1_ps = r1 * PROB_SCALE
        r2_ps = r2 * PROB_SCALE

        for n_start in range(0, N, BLOCK_N):
            # [C1] Skip N-tiles whose lse2 tile is all +inf (all-masked tokens).
            if EVEN_N:
                lse1 = tl.load(lse1_ptrs, eviction_policy="evict_last")
                lse2 = tl.load(lse2_ptrs, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse1 = tl.load(
                    lse1_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
                lse2 = tl.load(
                    lse2_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
            if tl.max((lse1 < 1e30).to(tl.int32), axis=0) > 0 or tl.max(
                (lse2 < 1e30).to(tl.int32), axis=0
            ) > 0:
                if EVEN_N and EVEN_D:
                    x1_tile = tl.load(x1_ptrs, eviction_policy="evict_last")
                    x2_tile = tl.load(x2_ptrs, eviction_policy="evict_last")
                elif EVEN_N:
                    x1_tile = tl.load(
                        x1_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    x2_tile = tl.load(
                        x2_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                elif EVEN_D:
                    x1_tile = tl.load(
                        x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                    x2_tile = tl.load(
                        x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    x1_tile = tl.load(
                        x1_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    x2_tile = tl.load(
                        x2_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

                if USE_IEEE:
                    logits1 = tl.dot(
                        w_tile, tl.trans(x1_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                    logits2 = tl.dot(
                        w_tile, tl.trans(x2_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    logits1 = tl.dot(w_tile, tl.trans(x1_tile), out_dtype=tl.float32)
                    logits2 = tl.dot(w_tile, tl.trans(x2_tile), out_dtype=tl.float32)
                if HAS_BIAS:
                    logits1 = logits1 + b_tile[:, None]
                    logits2 = logits2 + b_tile[:, None]

                p1_raw = tl.exp2(logits1 * LOG2E - lse1[None, :])
                p2_raw = tl.exp2(logits2 * LOG2E - lse2[None, :])
                if z_loss_weight != 0.0:
                    zf1 = tl.where(lse1 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse1 * LN2), 0.0)
                    zf2 = tl.where(lse2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse2 * LN2), 0.0)
                    p1_raw = p1_raw * zf1[None, :]
                    p2_raw = p2_raw * zf2[None, :]
                if NEEDS_DB:
                    db_acc += tl.sum(p1_raw * r1 + p2_raw * r2, axis=1)
                if NEEDS_DW:
                    p1 = (p1_raw * r1_ps).to(w_tile.dtype)
                    p2 = (p2_raw * r2_ps).to(w_tile.dtype)

                    if USE_IEEE:
                        dw_acc = tl.dot(
                            p1, x1_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                        )
                        dw_acc = tl.dot(
                            p2, x2_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                        )
                    else:
                        dw_acc = tl.dot(p1, x1_tile, acc=dw_acc, out_dtype=tl.float32)
                        dw_acc = tl.dot(p2, x2_tile, acc=dw_acc, out_dtype=tl.float32)

            x1_ptrs += x1_step
            x2_ptrs += x2_step
            lse1_ptrs += BLOCK_N
            lse2_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * max_s
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask)

    # -----------------------------------------------------------------------
    # Signed Hermite-2 Quad-RBF fused CE kernels.
    #
    # Logits: z_v = <h, w_v> + b_v + c_det * <q, w2_v> with w2_v = w_v^2 - mean(w^2).
    # Forward and dX/dQ stream W and W2 tiles together (both L2-resident, 30.3 MiB each
    # in bf16 for V=248,320 x D=64) so the vocab matrices are read once per pass.
    # dW/dW2 is V-parallel and streams X/Q tiles; the sparse target term is applied
    # afterwards with a single fp32 index_add_ (W) and a q outer product (W2).
    # dC_det is a tiny [BLOCK_N] reduction accumulated with tl.atomic_add (one scalar).
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_quad_fwd_dx_configs},
    )
    @triton.jit
    def _quad_rbf_ce_fwd_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        LOSS_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the entire V-loop.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        # w2 = w^2 - mean_dim0(w^2) computed on the fly in registers from the streamed
        # W tile and the tiny [D] fp32 column-mean vector (no [V, D] W2 HBM traffic).
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            q_tile = tl.load(
                q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

            if USE_IEEE:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                logits = tl.dot(
                    h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = tl.dot(
                    h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                )

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            m_block = tl.max(logits, axis=1) * LOG2E
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.exp2(logits * LOG2E - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            w_ptrs += w_step

        # Target logit: <h, w_t> + b_t + c_det * <q, w2_t>
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
        target_logit = tl.sum(h_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
        target_logit += c_det_v * tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            target_logit = target_logit + b_target

        lse_2 = m_i + tl.log2(l_i)
        lse = lse_2 * LN2
        loss_i = tl.where(valid, lse - target_logit + z_loss_weight * (lse * lse), 0.0)
        lse_2_store = tl.where(valid, lse_2, float("inf"))
        tl.store(LSE2_ptr + n_offs, lse_2_store, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DH", "NEEDS_DQ", "NEEDS_DC"],
        prune_configs_by={"early_config_prune": _prune_quad_fwd_dx_configs},
        reset_to_zero=["DC_ptr"],
    )
    @triton.jit
    def cutlass_quad_rbf_ce_dx_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DH_ptr,
        DQ_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_dhn,
        stride_dhd,
        stride_dqn,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        NEEDS_DC: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the V-loop and store 0.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        scale = tl.load(SCALE_ptr)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the streamed W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            q_tile = tl.load(
                q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dh_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dc_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

            if USE_IEEE:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                logits = tl.dot(
                    h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = tl.dot(
                    h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                )

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            if PROB_SCALE != 1.0:
                probs_cast = (probs * PROB_SCALE).to(h_tile.dtype)
            else:
                probs_cast = probs.to(h_tile.dtype)

            if NEEDS_DH:
                if USE_IEEE:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, out_dtype=tl.float32)
            if NEEDS_DQ or NEEDS_DC:
                if USE_IEEE:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        inv_prob_scale = 1.0 / PROB_SCALE

        if NEEDS_DH:
            dh_raw = dh_acc * inv_prob_scale * z_factor[:, None] - w_target.to(tl.float32)
            dh_out = tl.where(valid[:, None], dh_raw * scale, 0.0)
            dh_ptrs = (
                DH_ptr
                + n_offs[:, None].to(tl.int64) * stride_dhn
                + d_offs[None, :].to(tl.int64) * stride_dhd
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                )
        if NEEDS_DQ:
            dq_raw = c_det_v * (dq_acc * inv_prob_scale * z_factor[:, None]) - c_det_v * w2_target.to(tl.float32)
            dq_out = tl.where(valid[:, None], dq_raw * scale, 0.0)
            dq_ptrs = (
                DQ_ptr
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                )
        if NEEDS_DC:
            # dL/dc_det per token = <dL/dz_n, quad_logit_n> where
            # quad_logit_n,v = <q_n, w2_v>; using probs (pre-onehot) and the target term:
            #   dc_n = scale * ( sum_v g_n,v * <q_n, w2_v> )
            # with g_n,v = probs*z_factor - onehot(t_n) (masked).
            # sum_v probs*z_factor*<q,w2_v> = <q_n, dq_acc * inv_prob_scale * z_factor>
            # and the onehot term contributes -<q_n, w2_{t_n}>.
            dc_dense = tl.sum(q_tile.to(tl.float32) * (dq_acc * inv_prob_scale), axis=1) * z_factor
            dc_target = tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
            dc_n = tl.where(valid, (dc_dense - dc_target) * scale, 0.0)
            tl.atomic_add(DC_ptr, tl.sum(dc_n))

    _quad_rbf_ce_dx_kernel = cutlass_quad_rbf_ce_dx_kernel

    @triton.autotune(
        configs=_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DW2", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_quad_dw_configs},
    )
    @triton.jit
    def cutlass_quad_rbf_ce_dw_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DW_ptr,
        DW2_ptr,
        DB_ptr,
        COLSUM_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        stride_dw2v,
        stride_dw2d,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        FUSE_DW2: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        scale = tl.load(SCALE_ptr)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the resident W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
        w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        h_ptrs = (
            H_ptr
            + n_init[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_init[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        h_step = BLOCK_N * stride_hn
        q_step = BLOCK_N * stride_qn
        lse_ptrs = LSE2_ptr + n_init

        for n_start in range(0, N, BLOCK_N):
            # [C1] Skip N-tiles whose lse2 tile is all +inf (all-masked tokens).
            if EVEN_N:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse_2 = tl.load(lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
            if tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0:
                if EVEN_N and EVEN_D:
                    h_tile = tl.load(h_ptrs, eviction_policy="evict_last")
                    q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
                elif EVEN_N:
                    h_tile = tl.load(h_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    q_tile = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                elif EVEN_D:
                    h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    h_tile = tl.load(
                        h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    q_tile = tl.load(
                        q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )

                if USE_IEEE:
                    quad_logits = tl.dot(w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(
                        w_tile, tl.trans(h_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    quad_logits = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
                    logits = tl.dot(
                        w_tile, tl.trans(h_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                    )
                if HAS_BIAS:
                    logits = logits + b_tile[:, None]

                # Ignored and OOB tokens have lse_2 = +inf, so exp2(-inf) == 0.0 automatically.
                probs = tl.exp2(logits * LOG2E - lse_2[None, :])
                if z_loss_weight != 0.0:
                    z_factor = tl.where(lse_2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
                    probs = probs * z_factor[None, :]
                if NEEDS_DB:
                    db_acc += tl.sum(probs, axis=1)
                if PROB_SCALE != 1.0:
                    probs_cast = (probs * PROB_SCALE).to(w_tile.dtype)
                else:
                    probs_cast = probs.to(w_tile.dtype)
                if NEEDS_DW:
                    if USE_IEEE:
                        dw_acc = tl.dot(probs_cast, h_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dw_acc = tl.dot(probs_cast, h_tile, acc=dw_acc, out_dtype=tl.float32)
                if NEEDS_DW2 or FUSE_DW2:
                    if USE_IEEE:
                        dw2_acc = tl.dot(
                            probs_cast, q_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32
                        )
                    else:
                        dw2_acc = tl.dot(probs_cast, q_tile, acc=dw2_acc, out_dtype=tl.float32)
            h_ptrs += h_step
            q_ptrs += q_step
            lse_ptrs += BLOCK_N

        if FUSE_DW2:
            # Fused DW2 chain rule in registers:
            #   dw_out = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum_full
            # the one-hot target terms of both dw and dw2 (plus their chain rule)
            # are merged by the host into the single dw_fp32.index_add_.
            g_w2_dense = (dw2_acc * (1.0 / PROB_SCALE)) * (scale * c_det_v)
            colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_f = w_tile.to(tl.float32)
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * scale + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        elif NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * scale
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DW2:
            dw2_out = (dw2_acc * (1.0 / PROB_SCALE)) * (scale * c_det_v)
            dw2_ptrs = (
                DW2_ptr
                + v_offs[:, None].to(tl.int64) * stride_dw2v
                + d_offs[None, :].to(tl.int64) * stride_dw2d
            )
            if EVEN_D:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None])
            else:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * scale, mask=v_mask)

    _quad_rbf_ce_dw_kernel = cutlass_quad_rbf_ce_dw_kernel

    # -----------------------------------------------------------------------
    # Dual-exit Signed Hermite-2 Quad-RBF fused CE kernels.
    #
    # Two exits (h_a, q_a) and (h_b, q_b) share weight W, targets, bias and c_det.
    # Each W tile is streamed from HBM ONCE per pass and used for both exits; w2 is
    # rebuilt in registers once per tile from W and the tiny [D] column-mean vector
    # and reused for both exits. dW/dW2 accumulates both exits' contributions into
    # the same registers, so the [V, D] grad matrices are written once for the pair.
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_dual_quad_fwd_dx_configs},
    )
    @triton.jit
    def _dual_quad_rbf_ce_fwd_kernel(
        HA_ptr,
        QA_ptr,
        HB_ptr,
        QB_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LSEA_ptr,
        LSEB_ptr,
        LOSSA_ptr,
        LOSSB_ptr,
        N,
        V,
        D,
        c_det,
        stride_han,
        stride_had,
        stride_qan,
        stride_qad,
        stride_hbn,
        stride_hbd,
        stride_qbn,
        stride_qbd,
        stride_wv,
        stride_wd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out shared by both exits: all-masked blocks skip
        # the entire V-loop and store lse=+inf, loss=0 for both exits.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the streamed W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        ha_ptrs = (
            HA_ptr
            + n_offs[:, None].to(tl.int64) * stride_han
            + d_offs[None, :].to(tl.int64) * stride_had
        )
        qa_ptrs = (
            QA_ptr
            + n_offs[:, None].to(tl.int64) * stride_qan
            + d_offs[None, :].to(tl.int64) * stride_qad
        )
        hb_ptrs = (
            HB_ptr
            + n_offs[:, None].to(tl.int64) * stride_hbn
            + d_offs[None, :].to(tl.int64) * stride_hbd
        )
        qb_ptrs = (
            QB_ptr
            + n_offs[:, None].to(tl.int64) * stride_qbn
            + d_offs[None, :].to(tl.int64) * stride_qbd
        )
        if EVEN_D:
            ha_tile = tl.load(ha_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            qa_tile = tl.load(qa_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            hb_tile = tl.load(hb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            qb_tile = tl.load(qb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            ha_tile = tl.load(
                ha_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            qa_tile = tl.load(
                qa_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            hb_tile = tl.load(
                hb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            qb_tile = tl.load(
                qb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        ma = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        la = tl.zeros([BLOCK_N], dtype=tl.float32)
        mb = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        lb = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
            wt = tl.trans(w_tile)
            w2t = tl.trans(w2_tile)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            # Run exit A's dots and online-softmax epilogue before exit B's dots so
            # peak live [BLOCK_N, BLOCK_V] fp32 accumulators stay at 1 instead of 4.
            if USE_IEEE:
                quad_a = tl.dot(qa_tile, w2t, input_precision="ieee", out_dtype=tl.float32)
                logits_a = tl.dot(ha_tile, wt, acc=quad_a * c_det_v, input_precision="ieee", out_dtype=tl.float32)
            else:
                quad_a = tl.dot(qa_tile, w2t, out_dtype=tl.float32)
                logits_a = tl.dot(ha_tile, wt, acc=quad_a * c_det_v, out_dtype=tl.float32)
            if HAS_BIAS:
                logits_a = logits_a + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits_a = tl.where(v_mask[None, :], logits_a, float("-inf"))
            la_2 = logits_a * LOG2E
            mba = tl.max(la_2, axis=1)
            mna = tl.maximum(ma, mba)
            aa = tl.where(mna == float("-inf"), 0.0, tl.exp2(ma - mna))
            la = la * aa + tl.sum(tl.exp2(la_2 - mna[:, None]), axis=1)
            ma = mna

            if USE_IEEE:
                quad_b = tl.dot(qb_tile, w2t, input_precision="ieee", out_dtype=tl.float32)
                logits_b = tl.dot(hb_tile, wt, acc=quad_b * c_det_v, input_precision="ieee", out_dtype=tl.float32)
            else:
                quad_b = tl.dot(qb_tile, w2t, out_dtype=tl.float32)
                logits_b = tl.dot(hb_tile, wt, acc=quad_b * c_det_v, out_dtype=tl.float32)
            if HAS_BIAS:
                logits_b = logits_b + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits_b = tl.where(v_mask[None, :], logits_b, float("-inf"))
            lb_2 = logits_b * LOG2E
            mbb = tl.max(lb_2, axis=1)
            mnb = tl.maximum(mb, mbb)
            ab = tl.where(mnb == float("-inf"), 0.0, tl.exp2(mb - mnb))
            lb = lb * ab + tl.sum(tl.exp2(lb_2 - mnb[:, None]), axis=1)
            mb = mnb

            w_ptrs += w_step

        # Target logits for both exits share the same gathered W row; w2 rebuilt once.
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
        w_target_f = w_target.to(tl.float32)
        w2_target_f = w2_target.to(tl.float32)
        tlogit_a = tl.sum(ha_tile.to(tl.float32) * w_target_f, axis=1)
        tlogit_a += c_det_v * tl.sum(qa_tile.to(tl.float32) * w2_target_f, axis=1)
        tlogit_b = tl.sum(hb_tile.to(tl.float32) * w_target_f, axis=1)
        tlogit_b += c_det_v * tl.sum(qb_tile.to(tl.float32) * w2_target_f, axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            tlogit_a = tlogit_a + b_target
            tlogit_b = tlogit_b + b_target

        lse_a = ma + tl.log2(la)
        lse_b = mb + tl.log2(lb)
        lse_a_e = lse_a * LN2
        lse_b_e = lse_b * LN2
        loss_a_i = tl.where(valid, lse_a_e - tlogit_a + z_loss_weight * (lse_a_e * lse_a_e), 0.0)
        loss_b_i = tl.where(valid, lse_b_e - tlogit_b + z_loss_weight * (lse_b_e * lse_b_e), 0.0)
        tl.store(LSEA_ptr + n_offs, tl.where(valid, lse_a, float("inf")), mask=n_mask)
        tl.store(LSEB_ptr + n_offs, tl.where(valid, lse_b, float("inf")), mask=n_mask)
        tl.store(LOSSA_ptr + n_offs, loss_a_i, mask=n_mask)
        tl.store(LOSSB_ptr + n_offs, loss_b_i, mask=n_mask)

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "COMPUTE_DA", "COMPUTE_DB", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_dual_quad_fwd_dx_configs},
        reset_to_zero=["DC_ptr"],
    )
    @triton.jit
    def _dual_quad_rbf_ce_dx_kernel(
        HA_ptr,
        QA_ptr,
        HB_ptr,
        QB_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LSEA_ptr,
        LSEB_ptr,
        SCALEA_ptr,
        SCALEB_ptr,
        DHA_ptr,
        DQA_ptr,
        DHB_ptr,
        DQB_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        stride_han,
        stride_had,
        stride_qan,
        stride_qad,
        stride_hbn,
        stride_hbd,
        stride_qbn,
        stride_qbd,
        stride_wv,
        stride_wd,
        stride_dhan,
        stride_dhad,
        stride_dqan,
        stride_dqad,
        stride_dhbn,
        stride_dhbd,
        stride_dqbn,
        stride_dqbd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        COMPUTE_DA: tl.constexpr,
        COMPUTE_DB: tl.constexpr,
        NEEDS_DHA: tl.constexpr,
        NEEDS_DQA: tl.constexpr,
        NEEDS_DHB: tl.constexpr,
        NEEDS_DQB: tl.constexpr,
        NEEDS_DC: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out shared by both exits: all-masked blocks skip
        # the V-loop; existing tl.where(valid, ...) masks store 0 for all lanes.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the streamed W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        # Per-output guards: the logits dots need BOTH the h and q tiles of an exit
        # whenever that exit is computed at all (probs feed every gradient), so the
        # tile loads are guarded only by COMPUTE_DA/COMPUTE_DB. only the accumulation
        # dots and the stores are per-output guarded.
        # NOTE: do not alias COMPUTE_DA/COMPUTE_DB into intermediate variables
        # (e.g. `LOAD_HA = COMPUTE_DA`) -- triton 3.8 fails to propagate the
        # constexpr through the alias, causing "ha_tile is not defined" at
        # compile time when the aliased guard is skipped but the direct guard
        # is not. Use COMPUTE_DA/COMPUTE_DB directly in all guards.
        # ACC_* guards are also inlined below for the same reason.

        if COMPUTE_DA:
            scale_a = tl.load(SCALEA_ptr)
            lse_a = tl.load(LSEA_ptr + n_offs, mask=n_mask, other=float("inf"))
            if COMPUTE_DA:
                ha_ptrs = (
                    HA_ptr
                    + n_offs[:, None].to(tl.int64) * stride_han
                    + d_offs[None, :].to(tl.int64) * stride_had
                )
                if EVEN_D:
                    ha_tile = tl.load(ha_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    ha_tile = tl.load(
                        ha_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
            if COMPUTE_DA:
                qa_ptrs = (
                    QA_ptr
                    + n_offs[:, None].to(tl.int64) * stride_qan
                    + d_offs[None, :].to(tl.int64) * stride_qad
                )
                if EVEN_D:
                    qa_tile = tl.load(qa_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    qa_tile = tl.load(
                        qa_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
            if COMPUTE_DA and NEEDS_DHA:
                dha_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
            if COMPUTE_DA and (NEEDS_DQA or NEEDS_DC):
                dqa_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        if COMPUTE_DB:
            scale_b = tl.load(SCALEB_ptr)
            lse_b = tl.load(LSEB_ptr + n_offs, mask=n_mask, other=float("inf"))
            if COMPUTE_DB:
                hb_ptrs = (
                    HB_ptr
                    + n_offs[:, None].to(tl.int64) * stride_hbn
                    + d_offs[None, :].to(tl.int64) * stride_hbd
                )
                if EVEN_D:
                    hb_tile = tl.load(hb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    hb_tile = tl.load(
                        hb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
            if COMPUTE_DB:
                qb_ptrs = (
                    QB_ptr
                    + n_offs[:, None].to(tl.int64) * stride_qbn
                    + d_offs[None, :].to(tl.int64) * stride_qbd
                )
                if EVEN_D:
                    qb_tile = tl.load(qb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    qb_tile = tl.load(
                        qb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
            if COMPUTE_DB and NEEDS_DHB:
                dhb_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
            if COMPUTE_DB and (NEEDS_DQB or NEEDS_DC):
                dqb_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if COMPUTE_DA:
                if USE_IEEE:
                    quad_a = tl.dot(qa_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits_a = tl.dot(ha_tile, tl.trans(w_tile), acc=quad_a * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_a = tl.dot(qa_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits_a = tl.dot(ha_tile, tl.trans(w_tile), acc=quad_a * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits_a = logits_a + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits_a = tl.where(v_mask[None, :], logits_a, float("-inf"))
                pa = tl.exp2(logits_a * LOG2E - lse_a[:, None])
                pa_c = (pa * PROB_SCALE).to(w_tile.dtype) if PROB_SCALE != 1.0 else pa.to(w_tile.dtype)
                if COMPUTE_DA and NEEDS_DHA:
                    if USE_IEEE:
                        dha_acc = tl.dot(pa_c, w_tile, acc=dha_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dha_acc = tl.dot(pa_c, w_tile, acc=dha_acc, out_dtype=tl.float32)
                if COMPUTE_DA and (NEEDS_DQA or NEEDS_DC):
                    if USE_IEEE:
                        dqa_acc = tl.dot(pa_c, w2_tile, acc=dqa_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dqa_acc = tl.dot(pa_c, w2_tile, acc=dqa_acc, out_dtype=tl.float32)

            if COMPUTE_DB:
                if USE_IEEE:
                    quad_b = tl.dot(qb_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits_b = tl.dot(hb_tile, tl.trans(w_tile), acc=quad_b * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_b = tl.dot(qb_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits_b = tl.dot(hb_tile, tl.trans(w_tile), acc=quad_b * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits_b = logits_b + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits_b = tl.where(v_mask[None, :], logits_b, float("-inf"))
                pb = tl.exp2(logits_b * LOG2E - lse_b[:, None])
                pb_c = (pb * PROB_SCALE).to(w_tile.dtype) if PROB_SCALE != 1.0 else pb.to(w_tile.dtype)
                if COMPUTE_DB and NEEDS_DHB:
                    if USE_IEEE:
                        dhb_acc = tl.dot(pb_c, w_tile, acc=dhb_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dhb_acc = tl.dot(pb_c, w_tile, acc=dhb_acc, out_dtype=tl.float32)
                if COMPUTE_DB and (NEEDS_DQB or NEEDS_DC):
                    if USE_IEEE:
                        dqb_acc = tl.dot(pb_c, w2_tile, acc=dqb_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dqb_acc = tl.dot(pb_c, w2_tile, acc=dqb_acc, out_dtype=tl.float32)

            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        inv_prob_scale = 1.0 / PROB_SCALE

        # Target-row gathers are per-output as well: only gather w_target when some
        # exit needs a dh output, and w2_target only when some dq/dc output needs it.
        # NOTE: constexpr aliases (NEED_WT/NEED_W2T) are inlined below because
        # triton 3.8 does not propagate constexpr through variable assignment.
        if (COMPUTE_DA and NEEDS_DHA) or (COMPUTE_DB and NEEDS_DHB) or (COMPUTE_DA and (NEEDS_DQA or NEEDS_DC)) or (COMPUTE_DB and (NEEDS_DQB or NEEDS_DC)):
            wt_ptrs = (
                W_ptr
                + safe_t[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            else:
                w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            if (COMPUTE_DA and (NEEDS_DQA or NEEDS_DC)) or (COMPUTE_DB and (NEEDS_DQB or NEEDS_DC)):
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)

        if COMPUTE_DA:
            zf_a = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_a * LN2), 0.0)
            if NEEDS_DHA:
                dha_raw = dha_acc * inv_prob_scale * zf_a[:, None] - w_target.to(tl.float32)
                dha_out = tl.where(valid[:, None], dha_raw * scale_a, 0.0)
                dha_ptrs = (
                    DHA_ptr
                    + n_offs[:, None].to(tl.int64) * stride_dhan
                    + d_offs[None, :].to(tl.int64) * stride_dhad
                )
                if EVEN_D:
                    tl.store(dha_ptrs, dha_out.to(DHA_ptr.dtype.element_ty), mask=n_mask[:, None])
                else:
                    tl.store(
                        dha_ptrs, dha_out.to(DHA_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                    )
            if NEEDS_DQA:
                dqa_raw = c_det_v * (dqa_acc * inv_prob_scale * zf_a[:, None]) - c_det_v * w2_target.to(tl.float32)
                dqa_out = tl.where(valid[:, None], dqa_raw * scale_a, 0.0)
                dqa_ptrs = (
                    DQA_ptr
                    + n_offs[:, None].to(tl.int64) * stride_dqan
                    + d_offs[None, :].to(tl.int64) * stride_dqad
                )
                if EVEN_D:
                    tl.store(dqa_ptrs, dqa_out.to(DQA_ptr.dtype.element_ty), mask=n_mask[:, None])
                else:
                    tl.store(
                        dqa_ptrs, dqa_out.to(DQA_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                    )

        if COMPUTE_DB:
            zf_b = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_b * LN2), 0.0)
            if NEEDS_DHB:
                dhb_raw = dhb_acc * inv_prob_scale * zf_b[:, None] - w_target.to(tl.float32)
                dhb_out = tl.where(valid[:, None], dhb_raw * scale_b, 0.0)
                dhb_ptrs = (
                    DHB_ptr
                    + n_offs[:, None].to(tl.int64) * stride_dhbn
                    + d_offs[None, :].to(tl.int64) * stride_dhbd
                )
                if EVEN_D:
                    tl.store(dhb_ptrs, dhb_out.to(DHB_ptr.dtype.element_ty), mask=n_mask[:, None])
                else:
                    tl.store(
                        dhb_ptrs, dhb_out.to(DHB_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                    )
            if NEEDS_DQB:
                dqb_raw = c_det_v * (dqb_acc * inv_prob_scale * zf_b[:, None]) - c_det_v * w2_target.to(tl.float32)
                dqb_out = tl.where(valid[:, None], dqb_raw * scale_b, 0.0)
                dqb_ptrs = (
                    DQB_ptr
                    + n_offs[:, None].to(tl.int64) * stride_dqbn
                    + d_offs[None, :].to(tl.int64) * stride_dqbd
                )
                if EVEN_D:
                    tl.store(dqb_ptrs, dqb_out.to(DQB_ptr.dtype.element_ty), mask=n_mask[:, None])
                else:
                    tl.store(
                        dqb_ptrs, dqb_out.to(DQB_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                    )

        if NEEDS_DC:
            # dL/dc_det = sum over both exits of <dL/dz_n, <q_n, w2_v>>; the dense part
            # reuses the dqa/dqb accumulators, the onehot part uses the gathered w2 row.
            dc_total = tl.zeros([BLOCK_N], dtype=tl.float32)
            if COMPUTE_DA:
                dc_dense_a = tl.sum(qa_tile.to(tl.float32) * (dqa_acc * inv_prob_scale), axis=1) * zf_a
                dc_target_a = tl.sum(qa_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
                dc_total += tl.where(valid, (dc_dense_a - dc_target_a) * scale_a, 0.0)
            if COMPUTE_DB:
                dc_dense_b = tl.sum(qb_tile.to(tl.float32) * (dqb_acc * inv_prob_scale), axis=1) * zf_b
                dc_target_b = tl.sum(qb_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
                dc_total += tl.where(valid, (dc_dense_b - dc_target_b) * scale_b, 0.0)
            tl.atomic_add(DC_ptr, tl.sum(dc_total))

    @triton.autotune(
        configs=_DUAL_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DW2", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_dual_quad_dw_configs},
    )
    @triton.jit
    def _dual_quad_rbf_ce_dw_kernel(
        HA_ptr,
        QA_ptr,
        HB_ptr,
        QB_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        LSEA_ptr,
        LSEB_ptr,
        RA_ptr,
        RB_ptr,
        MAXS_ptr,
        DW_ptr,
        DW2_ptr,
        DB_ptr,
        COLSUM_ptr,
        N,
        V,
        D,
        c_det,
        stride_han,
        stride_had,
        stride_qan,
        stride_qad,
        stride_hbn,
        stride_hbd,
        stride_qbn,
        stride_qbd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        stride_dw2v,
        stride_dw2d,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        FUSE_DW2: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        ra = tl.load(RA_ptr)
        rb = tl.load(RB_ptr)
        max_s = tl.load(MAXS_ptr)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the resident W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
        w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        ha_ptrs = (
            HA_ptr
            + n_init[:, None].to(tl.int64) * stride_han
            + d_offs[None, :].to(tl.int64) * stride_had
        )
        qa_ptrs = (
            QA_ptr
            + n_init[:, None].to(tl.int64) * stride_qan
            + d_offs[None, :].to(tl.int64) * stride_qad
        )
        hb_ptrs = (
            HB_ptr
            + n_init[:, None].to(tl.int64) * stride_hbn
            + d_offs[None, :].to(tl.int64) * stride_hbd
        )
        qb_ptrs = (
            QB_ptr
            + n_init[:, None].to(tl.int64) * stride_qbn
            + d_offs[None, :].to(tl.int64) * stride_qbd
        )
        ha_step = BLOCK_N * stride_han
        qa_step = BLOCK_N * stride_qan
        hb_step = BLOCK_N * stride_hbn
        qb_step = BLOCK_N * stride_qbn
        lse_a_ptrs = LSEA_ptr + n_init
        lse_b_ptrs = LSEB_ptr + n_init

        ra_ps = ra * PROB_SCALE
        rb_ps = rb * PROB_SCALE
        c_ra_ps = c_det_v * ra_ps
        c_rb_ps = c_det_v * rb_ps

        for n_start in range(0, N, BLOCK_N):
            # [C1] Skip N-tiles whose lse tile is all +inf (all-masked tokens).
            if EVEN_N:
                lse_a = tl.load(lse_a_ptrs, eviction_policy="evict_last")
                lse_b = tl.load(lse_b_ptrs, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse_a = tl.load(lse_a_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
                lse_b = tl.load(lse_b_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
            if tl.max((lse_a < 1e30).to(tl.int32), axis=0) > 0 or tl.max(
                (lse_b < 1e30).to(tl.int32), axis=0
            ) > 0:
                if EVEN_N and EVEN_D:
                    ha_tile = tl.load(ha_ptrs, eviction_policy="evict_last")
                    qa_tile = tl.load(qa_ptrs, eviction_policy="evict_last")
                    hb_tile = tl.load(hb_ptrs, eviction_policy="evict_last")
                    qb_tile = tl.load(qb_ptrs, eviction_policy="evict_last")
                elif EVEN_N:
                    ha_tile = tl.load(ha_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    qa_tile = tl.load(qa_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    hb_tile = tl.load(hb_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    qb_tile = tl.load(qb_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                elif EVEN_D:
                    ha_tile = tl.load(ha_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    qa_tile = tl.load(qa_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    hb_tile = tl.load(hb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    qb_tile = tl.load(qb_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    ha_tile = tl.load(
                        ha_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    qa_tile = tl.load(
                        qa_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    hb_tile = tl.load(
                        hb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    qb_tile = tl.load(
                        qb_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                # Process exit A completely before exit B so peak live [BLOCK_V, BLOCK_N]
                # fp32 accumulators stay at 1 instead of 4.
                if USE_IEEE:
                    quad_a = tl.dot(w2_tile, tl.trans(qa_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits_a = tl.dot(w_tile, tl.trans(ha_tile), acc=quad_a * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_a = tl.dot(w2_tile, tl.trans(qa_tile), out_dtype=tl.float32)
                    logits_a = tl.dot(w_tile, tl.trans(ha_tile), acc=quad_a * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits_a = logits_a + b_tile[:, None]
                pa_raw = tl.exp2(logits_a * LOG2E - lse_a[None, :])
                if z_loss_weight != 0.0:
                    zfa = tl.where(lse_a < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_a * LN2), 0.0)
                    pa_raw = pa_raw * zfa[None, :]
                if NEEDS_DB:
                    db_acc += tl.sum(pa_raw * ra, axis=1)
                if NEEDS_DW or NEEDS_DW2 or FUSE_DW2:
                    pa_c = (pa_raw * ra_ps).to(w_tile.dtype)
                    if NEEDS_DW:
                        if USE_IEEE:
                            dw_acc = tl.dot(pa_c, ha_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                        else:
                            dw_acc = tl.dot(pa_c, ha_tile, acc=dw_acc, out_dtype=tl.float32)
                    if NEEDS_DW2 or FUSE_DW2:
                        if USE_IEEE:
                            dw2_acc = tl.dot(pa_c, qa_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32)
                        else:
                            dw2_acc = tl.dot(pa_c, qa_tile, acc=dw2_acc, out_dtype=tl.float32)

                if USE_IEEE:
                    quad_b = tl.dot(w2_tile, tl.trans(qb_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits_b = tl.dot(w_tile, tl.trans(hb_tile), acc=quad_b * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_b = tl.dot(w2_tile, tl.trans(qb_tile), out_dtype=tl.float32)
                    logits_b = tl.dot(w_tile, tl.trans(hb_tile), acc=quad_b * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits_b = logits_b + b_tile[:, None]
                pb_raw = tl.exp2(logits_b * LOG2E - lse_b[None, :])
                if z_loss_weight != 0.0:
                    zfb = tl.where(lse_b < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_b * LN2), 0.0)
                    pb_raw = pb_raw * zfb[None, :]
                if NEEDS_DB:
                    db_acc += tl.sum(pb_raw * rb, axis=1)
                if NEEDS_DW or NEEDS_DW2 or FUSE_DW2:
                    pb_c = (pb_raw * rb_ps).to(w_tile.dtype)
                    if NEEDS_DW:
                        if USE_IEEE:
                            dw_acc = tl.dot(pb_c, hb_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                        else:
                            dw_acc = tl.dot(pb_c, hb_tile, acc=dw_acc, out_dtype=tl.float32)
                    if NEEDS_DW2 or FUSE_DW2:
                        if USE_IEEE:
                            dw2_acc = tl.dot(pb_c, qb_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32)
                        else:
                            dw2_acc = tl.dot(pb_c, qb_tile, acc=dw2_acc, out_dtype=tl.float32)


            ha_ptrs += ha_step
            qa_ptrs += qa_step
            hb_ptrs += hb_step
            qb_ptrs += qb_step
            lse_a_ptrs += BLOCK_N
            lse_b_ptrs += BLOCK_N

        if FUSE_DW2:
            # Fused DW2 chain rule in registers (c_det applied once in fp32 epilogue):
            #   dw_out = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum_full
            g_w2_dense = (dw2_acc * (1.0 / PROB_SCALE)) * (max_s * c_det_v)
            colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_f = w_tile.to(tl.float32)
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * max_s + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        elif NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * max_s
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DW2:
            dw2_out = (dw2_acc * (1.0 / PROB_SCALE)) * (max_s * c_det_v)
            dw2_ptrs = (
                DW2_ptr
                + v_offs[:, None].to(tl.int64) * stride_dw2v
                + d_offs[None, :].to(tl.int64) * stride_dw2d
            )
            if EVEN_D:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask)

    # -----------------------------------------------------------------------
    # Multi-exit (E_EXITS <= 4) single-pass W-streaming Quad-RBF CE kernels.
    #
    # All E exits share weight W, targets, bias and c_det. Each W tile is
    # streamed from HBM ONCE per pass and reused for every exit (w2 rebuilt in
    # registers from W + the tiny [D] column-mean vector), so W crosses L2 once
    # per microbatch instead of once per exit. Exits are passed stacked:
    # H [E, N, D] / Q [E, N, D] with per-exit row stride stride_hen == N*D.
    #
    # Logit fusion computes the quadratic dot first, scales by c_det in fp32,
    # then accumulates the linear dot onto it via `acc=quad * c_det_v`, keeping
    # a single [BLOCK_N, BLOCK_V] fp32 accumulator live per exit.
    #
    # FP8 tensor-core mode (FP8_MODE constexpr): W and W2 are pre-quantized
    # once per call into row-scaled float8_e4m3fn + fp32 row scales; backward
    # probability tiles use row-scaled float8_e4m3fn (FP8_MAX=448.0) and dot
    # directly against FP8 W/H tiles with fp32 accumulation. Opt-in only
    # (fp8_ce=True, gated on compute capability >= (8, 9)).
    # -----------------------------------------------------------------------

    _MULTI_FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=2),
    ]

    _MULTI_DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    ]

    @triton.jit
    def _prequantize_fp8_w_w2_kernel(
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        V,
        D,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SHARED_SCALE: tl.constexpr = True,
    ):
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0
        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0)
        else:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0)

        w_f = w_tile.to(tl.float32)
        w2_f = (w_f * w_f - w2_mean[None, :]).to(w_tile.dtype).to(tl.float32)
        w_amax = tl.max(tl.abs(w_f), axis=1)
        w2_amax = tl.max(tl.abs(w2_f), axis=1)
        if SHARED_SCALE:
            sh_amax = tl.maximum(w_amax, w2_amax)
            sh_inv = tl.where(sh_amax > 0.0, FP8_MAX / tl.maximum(sh_amax, 1.3165546e-36), 1.0)
            w_sc = tl.where(sh_amax > 0.0, sh_amax * INV_FP8_MAX, 1.0)
            w2_sc = w_sc
            w_q = tl.clamp(w_f * sh_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            w2_q = tl.clamp(w2_f * sh_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        else:
            w_inv = tl.where(w_amax > 0.0, FP8_MAX / tl.maximum(w_amax, 1.3165546e-36), 1.0)
            w_sc = tl.where(w_amax > 0.0, w_amax * INV_FP8_MAX, 1.0)
            w_q = tl.clamp(w_f * w_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            w2_inv = tl.where(w2_amax > 0.0, FP8_MAX / tl.maximum(w2_amax, 1.3165546e-36), 1.0)
            w2_sc = tl.where(w2_amax > 0.0, w2_amax * INV_FP8_MAX, 1.0)
            w2_q = tl.clamp(w2_f * w2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

        out_offs = (
            v_offs[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        if EVEN_D:
            tl.store(W_FP8_ptr + out_offs, w_q, mask=v_mask[:, None])
            tl.store(W2_FP8_ptr + out_offs, w2_q, mask=v_mask[:, None])
        else:
            tl.store(W_FP8_ptr + out_offs, w_q, mask=v_mask[:, None] & d_mask[None, :])
            tl.store(W2_FP8_ptr + out_offs, w2_q, mask=v_mask[:, None] & d_mask[None, :])
        tl.store(W_SCALE_ptr + v_offs, w_sc, mask=v_mask)
        tl.store(W2_SCALE_ptr + v_offs, w2_sc, mask=v_mask)

    @triton.jit
    def _prequantize_fp8_hq_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        EN,
        D,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_hfp8n,
        stride_hfp8d,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SHARED_SCALE: tl.constexpr = True,
    ):
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < EN
        d_mask = d_offs < D

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0)
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0)
        else:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        h_f = h_tile.to(tl.float32)
        q_f = q_tile.to(tl.float32)
        h_amax = tl.max(tl.abs(h_f), axis=1)
        q_amax = tl.max(tl.abs(q_f), axis=1)
        if SHARED_SCALE:
            sh_amax = tl.maximum(h_amax, q_amax)
            sh_inv = tl.where(sh_amax > 0.0, FP8_MAX / tl.maximum(sh_amax, 1.3165546e-36), 1.0)
            h_sc = tl.where(sh_amax > 0.0, sh_amax * INV_FP8_MAX, 1.0)
            q_sc = h_sc
            h_q = tl.clamp(h_f * sh_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            q_q = tl.clamp(q_f * sh_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        else:
            h_inv = tl.where(h_amax > 0.0, FP8_MAX / tl.maximum(h_amax, 1.3165546e-36), 1.0)
            h_sc = tl.where(h_amax > 0.0, h_amax * INV_FP8_MAX, 1.0)
            h_q = tl.clamp(h_f * h_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            q_inv = tl.where(q_amax > 0.0, FP8_MAX / tl.maximum(q_amax, 1.3165546e-36), 1.0)
            q_sc = tl.where(q_amax > 0.0, q_amax * INV_FP8_MAX, 1.0)
            q_q = tl.clamp(q_f * q_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

        out_offs = (
            n_offs[:, None].to(tl.int64) * stride_hfp8n
            + d_offs[None, :].to(tl.int64) * stride_hfp8d
        )
        if EVEN_D:
            tl.store(H_FP8_ptr + out_offs, h_q, mask=n_mask[:, None])
            tl.store(Q_FP8_ptr + out_offs, q_q, mask=n_mask[:, None])
        else:
            tl.store(H_FP8_ptr + out_offs, h_q, mask=n_mask[:, None] & d_mask[None, :])
            tl.store(Q_FP8_ptr + out_offs, q_q, mask=n_mask[:, None] & d_mask[None, :])
        tl.store(H_SCALE_ptr + n_offs, h_sc, mask=n_mask)
        tl.store(Q_SCALE_ptr + n_offs, q_sc, mask=n_mask)

    def _prune_multi_fwd_dx_configs(configs, named_args, **kwargs):
        # Multi-exit fwd/dx dispatch 1 exit per CTA on a 2D grid (E, cdiv(N, BLOCK_N)),
        # so per-CTA SMEM and register pressure match a single quad-RBF exit.
        pruner_kw = dict(kwargs)
        pruner_kw["E_EXITS"] = 1
        pruner_named = dict(named_args)
        pruner_named["E_EXITS"] = 1
        return _make_smem_pruner(is_dw=False, is_dual=False, is_quad=True, fused_acc=True)(
            configs, pruner_named, **pruner_kw
        )

    def _prune_multi_dw_configs(configs, named_args, **kwargs):
        # Multi-exit dw iterates exits outside the inner N-loop (streaming 1 exit per
        # inner loop), so inner-loop SMEM staging matches a single quad-RBF exit.
        pruner_kw = dict(kwargs)
        pruner_kw["E_EXITS"] = 1
        pruner_named = dict(named_args)
        pruner_named["E_EXITS"] = 1
        return _make_smem_pruner(is_dw=True, is_dual=False, is_quad=True, fused_acc=True)(
            configs, pruner_named, **pruner_kw
        )


    @triton.autotune(
        configs=_MULTI_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "E_EXITS", "FP8_MODE", "PREQUANT_HQ", "USE_TMA", "USE_IEEE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_multi_fwd_dx_configs},
    )
    @triton.jit
    def _multi_quad_rbf_ce_fwd_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        B_ptr,
        T_ptr,
        LSE_ptr,
        LOSS_ptr,
        N,
        V,
        D,
        c_det,
        stride_hen,
        stride_hd,
        stride_qen,
        stride_qd,
        stride_hfp8en,
        stride_hfp8d,
        stride_hs_e,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        stride_lse_e,
        stride_loss_e,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        FP8_MODE: tl.constexpr,
        PREQUANT_W: tl.constexpr,
        PREQUANT_HQ: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        c_det_v = tl.load(c_det).to(tl.float32)

        # 2D grid (E, cdiv(N, BLOCK_N)): axis 0 is exit so all E exits for a given
        # N-block launch together and stream identical W tiles in lockstep through L2,
        # while each CTA holds only 1 exit's tiles in registers (zero register spills).
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the entire V-loop and
        # store lse=+inf, loss=0 for this exit via the existing valid masks.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        # w2 = w^2 - mean_dim0(w^2) on the fly from the streamed W tile + [D] mean vector.
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if E_EXITS >= 1:
            if FP8_MODE and PREQUANT_HQ:
                h_fp8_ptrs = (
                    H_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                q_fp8_ptrs = (
                    Q_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                h_scale0 = tl.load(H_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
                q_scale0 = tl.load(Q_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
            else:
                h_ptrs = (
                    H_ptr + exit_i64 * stride_hen
                    + n_offs[:, None].to(tl.int64) * stride_hd
                    + d_offs[None, :].to(tl.int64)
                )
                q_ptrs = (
                    Q_ptr + exit_i64 * stride_qen
                    + n_offs[:, None].to(tl.int64) * stride_qd
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                if FP8_MODE:
                    h_absmax0 = tl.max(tl.abs(h_tile0.to(tl.float32)), axis=1)
                    q_absmax0 = tl.max(tl.abs(q_tile0.to(tl.float32)), axis=1)
                    hq_amax0 = tl.maximum(h_absmax0, q_absmax0)
                    hq_inv0 = tl.where(hq_amax0 > 0.0, FP8_MAX / tl.maximum(hq_amax0, 1.3165546e-36), 1.0)
                    h_scale0 = tl.where(hq_amax0 > 0.0, hq_amax0 * INV_FP8_MAX, 1.0)
                    q_scale0 = h_scale0
                    h_tile0 = tl.clamp(h_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    q_tile0 = tl.clamp(q_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    h_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
                    q_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            m0 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
            l0 = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        w_fp8_ptrs = (
            W_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w2_fp8_ptrs = (
            W2_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w_fp8_step = BLOCK_V * stride_wfp8v

        if USE_TMA:
            if FP8_MODE and PREQUANT_W:
                w_fp8_desc = tl.make_tensor_descriptor(W_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
                w2_fp8_desc = tl.make_tensor_descriptor(W2_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
            else:
                w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, v_end, BLOCK_V):
            if FP8_MODE and PREQUANT_W:
                if USE_TMA:
                    w_fp8 = w_fp8_desc.load([v_start, 0])
                    w2_fp8 = w2_fp8_desc.load([v_start, 0])
                    if EVEN_V:
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                        w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    else:
                        v_mask = (v_start + v_init) < V
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                        w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                elif EVEN_V and EVEN_D:
                    w_fp8 = tl.load(w_fp8_ptrs, eviction_policy="evict_last")
                    w2_fp8 = tl.load(w2_fp8_ptrs, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                elif EVEN_V:
                    w_fp8 = tl.load(w_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w2_fp8 = tl.load(w2_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < V
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                    w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                    if EVEN_D:
                        w_fp8 = tl.load(w_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                        w2_fp8 = tl.load(w2_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_fp8 = tl.load(w_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                        w2_fp8 = tl.load(w2_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                wt = tl.trans(w_fp8)
                w2t = tl.trans(w2_fp8)
            else:
                if USE_TMA:
                    w_tile = w_desc.load([v_start, 0])
                elif EVEN_V and EVEN_D:
                    w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                elif EVEN_V:
                    w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < V
                    if EVEN_D:
                        w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_tile = tl.load(
                            w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                        )
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if FP8_MODE:
                    w_absmax = tl.max(tl.abs(w_tile.to(tl.float32)), axis=1)
                    w2_absmax = tl.max(tl.abs(w2_tile.to(tl.float32)), axis=1)
                    ww2_amax = tl.maximum(w_absmax, w2_absmax)
                    ww2_inv = tl.where(ww2_amax > 0.0, FP8_MAX / tl.maximum(ww2_amax, 1.3165546e-36), 1.0)
                    w_scale = tl.where(ww2_amax > 0.0, ww2_amax * INV_FP8_MAX, 1.0)
                    w2_scale = w_scale
                    w_fp8 = tl.clamp(w_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    w2_fp8 = tl.clamp(w2_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    wt = tl.trans(w_fp8)
                    w2t = tl.trans(w2_fp8)
                else:
                    w_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    w2_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    wt = tl.trans(w_tile)
                    w2t = tl.trans(w2_tile)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if E_EXITS >= 1:
                if FP8_MODE:
                    # F3 shared-scale e4m3: single fp32 accumulator (acc=quad*c_det_v) + 1 scale mul.
                    quad = tl.dot(q_tile0, w2t, out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, wt, acc=quad * c_det_v, out_dtype=tl.float32) * (
                        h_scale0[:, None] * w_scale[None, :]
                    )
                elif USE_IEEE:
                    quad = tl.dot(q_tile0, w2t, input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, wt, acc=quad * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad = tl.dot(q_tile0, w2t, out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, wt, acc=quad * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits = logits + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits = tl.where(v_mask[None, :], logits, float("-inf"))

                # Hoisted LOG2E: avoid materializing full [BN, BV] l_2 tile before row-max.
                m_blk = tl.max(logits, axis=1) * LOG2E
                m_new = tl.maximum(m0, m_blk)
                alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m0 - m_new))
                l0 = l0 * alpha + tl.sum(tl.exp2(logits * LOG2E - m_new[:, None]), axis=1)
                m0 = m_new

            w_ptrs += w_step
            w_fp8_ptrs += w_fp8_step
            w2_fp8_ptrs += w_fp8_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)

        if E_EXITS >= 1:
            if FP8_MODE and PREQUANT_W:
                h_f = h_tile0.to(tl.float32) * h_scale0[:, None]
                q_f = q_tile0.to(tl.float32) * q_scale0[:, None]
                wt_fp8_ptrs = (
                    W_FP8_ptr
                    + safe_t[:, None].to(tl.int64) * stride_wfp8v
                    + d_offs[None, :].to(tl.int64) * stride_wfp8d
                )
                w2t_fp8_ptrs = (
                    W2_FP8_ptr
                    + safe_t[:, None].to(tl.int64) * stride_wfp8v
                    + d_offs[None, :].to(tl.int64) * stride_wfp8d
                )
                if EVEN_D:
                    wt_q_raw = tl.load(wt_fp8_ptrs, mask=valid[:, None], other=0.0)
                    w2t_q_raw = tl.load(w2t_fp8_ptrs, mask=valid[:, None], other=0.0)
                else:
                    wt_q_raw = tl.load(wt_fp8_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
                    w2t_q_raw = tl.load(w2t_fp8_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
                wt_sc = tl.load(W_SCALE_ptr + safe_t, mask=valid, other=1.0)
                w2t_sc = tl.load(W2_SCALE_ptr + safe_t, mask=valid, other=1.0)
                w_target_q = wt_q_raw.to(tl.float32) * wt_sc[:, None]
                w2_target_q = w2t_q_raw.to(tl.float32) * w2t_sc[:, None]
                tlogit = tl.sum(h_f * w_target_q, axis=1)
                tlogit += c_det_v * tl.sum(q_f * w2_target_q, axis=1)
            else:
                wt_ptrs = (
                    W_ptr
                    + safe_t[:, None].to(tl.int64) * stride_wv
                    + d_offs[None, :].to(tl.int64) * stride_wd
                )
                if EVEN_D:
                    w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
                else:
                    w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                w_target_f = w_target.to(tl.float32)
                w2_target_f = w2_target.to(tl.float32)
                if FP8_MODE:
                    h_f = h_tile0.to(tl.float32) * h_scale0[:, None]
                    q_f = q_tile0.to(tl.float32) * q_scale0[:, None]
                    wt_amax = tl.max(tl.abs(w_target_f), axis=1)
                    w2t_amax = tl.max(tl.abs(w2_target_f), axis=1)
                    wt_inv = tl.where(wt_amax > 0.0, FP8_MAX / tl.maximum(wt_amax, 1.3165546e-36), 1.0)
                    w2t_inv = tl.where(w2t_amax > 0.0, FP8_MAX / tl.maximum(w2t_amax, 1.3165546e-36), 1.0)
                    wt_sc = tl.where(wt_amax > 0.0, wt_amax * INV_FP8_MAX, 1.0)
                    w2t_sc = tl.where(w2t_amax > 0.0, w2t_amax * INV_FP8_MAX, 1.0)
                    w_target_q = tl.clamp(w_target_f * wt_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.float32) * wt_sc[:, None]
                    w2_target_q = tl.clamp(w2_target_f * w2t_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.float32) * w2t_sc[:, None]
                    tlogit = tl.sum(h_f * w_target_q, axis=1)
                    tlogit += c_det_v * tl.sum(q_f * w2_target_q, axis=1)
                else:
                    h_f = h_tile0.to(tl.float32)
                    q_f = q_tile0.to(tl.float32)
                    tlogit = tl.sum(h_f * w_target_f, axis=1)
                    tlogit += c_det_v * tl.sum(q_f * w2_target_f, axis=1)
            if HAS_BIAS:
                tlogit = tlogit + b_target
            lse = m0 + tl.log2(l0)
            lse_e = lse * LN2
            loss_i = tl.where(valid, lse_e - tlogit + z_loss_weight * (lse_e * lse_e), 0.0)
            tl.store(LSE_ptr + exit_i64 * stride_lse_e + n_offs, tl.where(valid, lse, float("inf")), mask=n_mask)
            tl.store(LOSS_ptr + exit_i64 * stride_loss_e + n_offs, loss_i, mask=n_mask)


    @triton.autotune(
        configs=_MULTI_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "E_EXITS", "FP8_MODE", "PREQUANT_HQ", "USE_TMA", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_multi_fwd_dx_configs},
    )
    @triton.jit
    def cutlass_multi_quad_rbf_ce_online_fwd_dx_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        B_ptr,
        T_ptr,
        LSE_ptr,
        LOSS_ptr,
        DH_UNIT_ptr,
        DQ_UNIT_ptr,
        N,
        V,
        D,
        c_det,
        stride_hen,
        stride_hd,
        stride_qen,
        stride_qd,
        stride_hfp8en,
        stride_hfp8d,
        stride_hs_e,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        stride_lse_e,
        stride_loss_e,
        stride_dhen,
        stride_dhd,
        stride_dqen,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        FP8_MODE: tl.constexpr,
        PREQUANT_W: tl.constexpr,
        PREQUANT_HQ: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        """[B1] Online-softmax fused FWD+DX kernel for multi-exit Quad-RBF CE.

        Maintains running `(m0, l0, ah0, aq0)` across the V-loop using online rescaling
        `alpha = exp2(m_old - m_new)`:
            ah0 = ah0 * alpha + p_unnorm @ W
            aq0 = aq0 * alpha + p_unnorm @ W2
        Eliminates 1 full logit-recompute pass (`cutlass_multi_quad_rbf_ce_dx_kernel`)
        with zero atomics and exact BF16/FP32 numerics. Writes unscaled per-token
        `dh_unit` and `dq_pre_unit` with `evict_first` streaming stores so backward
        only applies scalar `grad_losses[e] / denom` scaling.
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the entire V-loop and
        # store lse=+inf, loss=0, dh_unit=0, dq_pre_unit=0.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if E_EXITS >= 1:
            if FP8_MODE and PREQUANT_HQ:
                h_fp8_ptrs = (
                    H_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                q_fp8_ptrs = (
                    Q_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                h_scale0 = tl.load(H_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
            else:
                h_ptrs = (
                    H_ptr + exit_i64 * stride_hen
                    + n_offs[:, None].to(tl.int64) * stride_hd
                    + d_offs[None, :].to(tl.int64)
                )
                q_ptrs = (
                    Q_ptr + exit_i64 * stride_qen
                    + n_offs[:, None].to(tl.int64) * stride_qd
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                if FP8_MODE:
                    h_absmax0 = tl.max(tl.abs(h_tile0.to(tl.float32)), axis=1)
                    q_absmax0 = tl.max(tl.abs(q_tile0.to(tl.float32)), axis=1)
                    hq_amax0 = tl.maximum(h_absmax0, q_absmax0)
                    hq_inv0 = tl.where(hq_amax0 > 0.0, FP8_MAX / tl.maximum(hq_amax0, 1.3165546e-36), 1.0)
                    h_scale0 = tl.where(hq_amax0 > 0.0, hq_amax0 * INV_FP8_MAX, 1.0)
                    h_tile0 = tl.clamp(h_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    q_tile0 = tl.clamp(q_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    h_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            m0 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
            l0 = tl.zeros([BLOCK_N], dtype=tl.float32)
            ah0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
            aq0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        w_fp8_ptrs = (
            W_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w2_fp8_ptrs = (
            W2_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w_fp8_step = BLOCK_V * stride_wfp8v

        if USE_TMA:
            if FP8_MODE and PREQUANT_W:
                w_fp8_desc = tl.make_tensor_descriptor(W_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
                w2_fp8_desc = tl.make_tensor_descriptor(W2_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
            else:
                w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, v_end, BLOCK_V):
            if FP8_MODE and PREQUANT_W:
                if USE_TMA:
                    w_mm = w_fp8_desc.load([v_start, 0])
                    w2_mm = w2_fp8_desc.load([v_start, 0])
                    if EVEN_V:
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    else:
                        v_mask = (v_start + v_init) < V
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                elif EVEN_V and EVEN_D:
                    w_mm = tl.load(w_fp8_ptrs, eviction_policy="evict_last")
                    w2_mm = tl.load(w2_fp8_ptrs, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                elif EVEN_V:
                    w_mm = tl.load(w_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w2_mm = tl.load(w2_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < V
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                    if EVEN_D:
                        w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                if USE_TMA:
                    w_tile = w_desc.load([v_start, 0])
                elif EVEN_V and EVEN_D:
                    w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                elif EVEN_V:
                    w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < V
                    if EVEN_D:
                        w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_tile = tl.load(
                            w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                        )
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if FP8_MODE:
                    w_absmax = tl.max(tl.abs(w_tile.to(tl.float32)), axis=1)
                    w2_absmax = tl.max(tl.abs(w2_tile.to(tl.float32)), axis=1)
                    ww2_amax = tl.maximum(w_absmax, w2_absmax)
                    ww2_inv = tl.where(ww2_amax > 0.0, FP8_MAX / tl.maximum(ww2_amax, 1.3165546e-36), 1.0)
                    w_scale = tl.where(ww2_amax > 0.0, ww2_amax * INV_FP8_MAX, 1.0)
                    w_mm = tl.clamp(w_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    w2_mm = tl.clamp(w2_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    w_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    w_mm = w_tile
                    w2_mm = w2_tile

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if E_EXITS >= 1:
                if FP8_MODE:
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32) * (
                        h_scale0[:, None] * w_scale[None, :]
                    )
                elif USE_IEEE:
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits = logits + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits = tl.where(v_mask[None, :], logits, float("-inf"))

                m_blk = tl.max(logits, axis=1) * LOG2E
                if tl.max(((m_blk > m0) | (m0 == float("-inf"))).to(tl.int32), axis=0) > 0:
                    m_new = tl.maximum(m0, m_blk)
                    alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m0 - m_new))
                    p_unnorm = tl.where(
                        m_new[:, None] == float("-inf"),
                        0.0,
                        tl.exp2(logits * LOG2E - m_new[:, None]),
                    )
                    l0 = l0 * alpha + tl.sum(p_unnorm, axis=1)
                    ah0 = ah0 * alpha[:, None]
                    aq0 = aq0 * alpha[:, None]
                    m0 = m_new
                else:
                    p_unnorm = tl.exp2(logits * LOG2E - m0[:, None])
                    l0 = l0 + tl.sum(p_unnorm, axis=1)

                if FP8_MODE:
                    pw = p_unnorm * w_scale[None, :]
                    p_absmax = tl.max(tl.abs(pw), axis=1)
                    p_inv = tl.where(p_absmax > 0.0, FP8_MAX / tl.maximum(p_absmax, 1.3165546e-36), 1.0)
                    p_scale = tl.where(p_absmax > 0.0, p_absmax * INV_FP8_MAX, 1.0)
                    p_fp8 = tl.clamp(pw * p_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    ah0 = ah0 + tl.dot(p_fp8, w_mm, out_dtype=tl.float32) * p_scale[:, None]
                    aq0 = aq0 + tl.dot(p_fp8, w2_mm, out_dtype=tl.float32) * p_scale[:, None]
                else:
                    p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype) if PROB_SCALE != 1.0 else p_unnorm.to(w_tile.dtype)
                    if USE_IEEE:
                        ah0 = tl.dot(p_c, w_tile, acc=ah0, input_precision="ieee", out_dtype=tl.float32)
                        aq0 = tl.dot(p_c, w2_tile, acc=aq0, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        ah0 = tl.dot(p_c, w_tile, acc=ah0, out_dtype=tl.float32)
                        aq0 = tl.dot(p_c, w2_tile, acc=aq0, out_dtype=tl.float32)

            w_ptrs += w_step
            w_fp8_ptrs += w_fp8_step
            w2_fp8_ptrs += w_fp8_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)

        wt_ptrs = (
            W_ptr
            + safe_t[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w_target_f = w_target.to(tl.float32)
        w2_target_f = (w_target_f * w_target_f - w2_mean[None, :]).to(w_target.dtype).to(tl.float32)

        if E_EXITS >= 1:
            if FP8_MODE:
                h_f = h_tile0.to(tl.float32) * h_scale0[:, None]
                q_f = q_tile0.to(tl.float32) * h_scale0[:, None]
                inv_scale_l = tl.where(valid & (l0 > 0.0), 1.0 / l0, 0.0)
            else:
                h_f = h_tile0.to(tl.float32)
                q_f = q_tile0.to(tl.float32)
                inv_scale_l = tl.where(valid & (l0 > 0.0), (1.0 / PROB_SCALE) / l0, 0.0)

            tlogit = tl.sum(h_f * w_target_f, axis=1) + c_det_v * tl.sum(q_f * w2_target_f, axis=1)
            if HAS_BIAS:
                tlogit = tlogit + b_target
            lse = m0 + tl.log2(l0)
            lse_e = lse * LN2
            loss_i = tl.where(valid, lse_e - tlogit + z_loss_weight * (lse_e * lse_e), 0.0)
            tl.store(LSE_ptr + exit_i64 * stride_lse_e + n_offs, tl.where(valid, lse, float("inf")), mask=n_mask)
            tl.store(LOSS_ptr + exit_i64 * stride_loss_e + n_offs, loss_i, mask=n_mask)

            zf = tl.where(valid, 1.0 + 2.0 * z_loss_weight * lse_e, 0.0)
            norm_zf = inv_scale_l * zf
            dh_unit = tl.where(valid[:, None], ah0 * norm_zf[:, None] - w_target_f, 0.0)
            dq_pre_unit = tl.where(valid[:, None], aq0 * norm_zf[:, None] - w2_target_f, 0.0)
            dh_ptrs = (
                DH_UNIT_ptr + exit_i64 * stride_dhen
                + n_offs[:, None].to(tl.int64) * stride_dhd
                + d_offs[None, :].to(tl.int64)
            )
            dq_ptrs = (
                DQ_UNIT_ptr + exit_i64 * stride_dqen
                + n_offs[:, None].to(tl.int64) * stride_dqd
                + d_offs[None, :].to(tl.int64)
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_unit.to(DH_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
                tl.store(dq_ptrs, dq_pre_unit.to(DQ_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(
                    dh_ptrs, dh_unit.to(DH_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
                )
                tl.store(
                    dq_ptrs, dq_pre_unit.to(DQ_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
                )

    _multi_quad_rbf_ce_online_fwd_dx_kernel = cutlass_multi_quad_rbf_ce_online_fwd_dx_kernel

    @triton.autotune(
        configs=_MULTI_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "E_EXITS", "SPLIT_V", "FP8_MODE", "PREQUANT_HQ", "USE_TMA", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_multi_fwd_dx_configs},
    )
    @triton.jit
    def cutlass_multi_quad_rbf_ce_online_fwd_dx_splitv_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        B_ptr,
        T_ptr,
        M_part_ptr,
        L_part_ptr,
        AH_part_ptr,
        AQ_part_ptr,
        TLOGIT_ptr,
        N,
        V,
        D,
        v_chunk,
        c_det,
        stride_hen,
        stride_hd,
        stride_qen,
        stride_qd,
        stride_hfp8en,
        stride_hfp8d,
        stride_hs_e,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        stride_ms,
        stride_me,
        stride_ahs,
        stride_ahe,
        stride_ahn,
        stride_tl_e,
        ignore_index,
        N_BUCKET,
        SPLIT_V: tl.constexpr,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        FP8_MODE: tl.constexpr,
        PREQUANT_W: tl.constexpr,
        PREQUANT_HQ: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        """Split-V online-softmax fused FWD+DX kernel (grid=(E, cdiv(N, BLOCK_N), SPLIT_V)).

        `v_chunk` is rounded to a multiple of 256 (`max(BLOCK_V)`), guaranteeing TMA loads
        never cross `v_hi` into the next split. Non-even splits mask strictly on `< v_hi`.
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        exit_i64 = pid_e.to(tl.int64)
        split_i64 = pid_s.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_lo = pid_s * v_chunk
        v_split_hi = tl.maximum(v_lo, tl.minimum(V, v_lo + v_chunk))
        v_hi = tl.where(tl.max(valid.to(tl.int32), axis=0) > 0, v_split_hi, v_lo)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if FP8_MODE and PREQUANT_HQ:
            h_fp8_ptrs = (
                H_FP8_ptr + exit_i64 * stride_hfp8en
                + n_offs[:, None].to(tl.int64) * stride_hfp8d
                + d_offs[None, :].to(tl.int64)
            )
            q_fp8_ptrs = (
                Q_FP8_ptr + exit_i64 * stride_hfp8en
                + n_offs[:, None].to(tl.int64) * stride_hfp8d
                + d_offs[None, :].to(tl.int64)
            )
            if EVEN_D:
                h_tile0 = tl.load(h_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                q_tile0 = tl.load(q_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                h_tile0 = tl.load(
                    h_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
                q_tile0 = tl.load(
                    q_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            h_scale0 = tl.load(H_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
        else:
            h_ptrs = (
                H_ptr + exit_i64 * stride_hen
                + n_offs[:, None].to(tl.int64) * stride_hd
                + d_offs[None, :].to(tl.int64)
            )
            q_ptrs = (
                Q_ptr + exit_i64 * stride_qen
                + n_offs[:, None].to(tl.int64) * stride_qd
                + d_offs[None, :].to(tl.int64)
            )
            if EVEN_D:
                h_tile0 = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                q_tile0 = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                h_tile0 = tl.load(
                    h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
                q_tile0 = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            if FP8_MODE:
                h_absmax0 = tl.max(tl.abs(h_tile0.to(tl.float32)), axis=1)
                q_absmax0 = tl.max(tl.abs(q_tile0.to(tl.float32)), axis=1)
                hq_amax0 = tl.maximum(h_absmax0, q_absmax0)
                hq_inv0 = tl.where(hq_amax0 > 0.0, FP8_MAX / tl.maximum(hq_amax0, 1.3165546e-36), 1.0)
                h_scale0 = tl.where(hq_amax0 > 0.0, hq_amax0 * INV_FP8_MAX, 1.0)
                h_tile0 = tl.clamp(h_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                q_tile0 = tl.clamp(q_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            else:
                h_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

        m0 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        ah0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        aq0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + (v_lo + v_init)[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        w_fp8_ptrs = (
            W_FP8_ptr
            + (v_lo + v_init)[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w2_fp8_ptrs = (
            W2_FP8_ptr
            + (v_lo + v_init)[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w_fp8_step = BLOCK_V * stride_wfp8v

        if USE_TMA:
            if FP8_MODE and PREQUANT_W:
                w_fp8_desc = tl.make_tensor_descriptor(W_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
                w2_fp8_desc = tl.make_tensor_descriptor(W2_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
            else:
                w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(v_lo, v_hi, BLOCK_V):
            if FP8_MODE and PREQUANT_W:
                if USE_TMA:
                    w_mm = w_fp8_desc.load([v_start, 0])
                    w2_mm = w2_fp8_desc.load([v_start, 0])
                    if EVEN_V:
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    else:
                        v_mask = (v_start + v_init) < v_hi
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                elif EVEN_V and EVEN_D:
                    w_mm = tl.load(w_fp8_ptrs, eviction_policy="evict_last")
                    w2_mm = tl.load(w2_fp8_ptrs, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                elif EVEN_V:
                    w_mm = tl.load(w_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w2_mm = tl.load(w2_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < v_hi
                    w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                    if EVEN_D:
                        w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                if USE_TMA:
                    w_tile = w_desc.load([v_start, 0])
                elif EVEN_V and EVEN_D:
                    w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                elif EVEN_V:
                    w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < v_hi
                    if EVEN_D:
                        w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_tile = tl.load(
                            w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                        )
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if FP8_MODE:
                    w_absmax = tl.max(tl.abs(w_tile.to(tl.float32)), axis=1)
                    w2_absmax = tl.max(tl.abs(w2_tile.to(tl.float32)), axis=1)
                    ww2_amax = tl.maximum(w_absmax, w2_absmax)
                    ww2_inv = tl.where(ww2_amax > 0.0, FP8_MAX / tl.maximum(ww2_amax, 1.3165546e-36), 1.0)
                    w_scale = tl.where(ww2_amax > 0.0, ww2_amax * INV_FP8_MAX, 1.0)
                    w_mm = tl.clamp(w_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    w2_mm = tl.clamp(w2_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    w_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    w_mm = w_tile
                    w2_mm = w2_tile

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < v_hi
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if FP8_MODE:
                quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32) * (
                    h_scale0[:, None] * w_scale[None, :]
                )
            elif USE_IEEE:
                quad = tl.dot(q_tile0, tl.trans(w2_mm), input_precision="ieee", out_dtype=tl.float32)
                logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, input_precision="ieee", out_dtype=tl.float32)
            else:
                quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32)
            if HAS_BIAS:
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < v_hi
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            m_blk = tl.max(logits, axis=1) * LOG2E
            if tl.max(((m_blk > m0) | (m0 == float("-inf"))).to(tl.int32), axis=0) > 0:
                m_new = tl.maximum(m0, m_blk)
                alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m0 - m_new))
                p_unnorm = tl.where(
                    m_new[:, None] == float("-inf"),
                    0.0,
                    tl.exp2(logits * LOG2E - m_new[:, None]),
                )
                l0 = l0 * alpha + tl.sum(p_unnorm, axis=1)
                ah0 = ah0 * alpha[:, None]
                aq0 = aq0 * alpha[:, None]
                m0 = m_new
            else:
                p_unnorm = tl.exp2(logits * LOG2E - m0[:, None])
                l0 = l0 + tl.sum(p_unnorm, axis=1)

            if FP8_MODE:
                pw = p_unnorm * w_scale[None, :]
                p_absmax = tl.max(tl.abs(pw), axis=1)
                p_inv = tl.where(p_absmax > 0.0, FP8_MAX / tl.maximum(p_absmax, 1.3165546e-36), 1.0)
                p_scale = tl.where(p_absmax > 0.0, p_absmax * INV_FP8_MAX, 1.0)
                p_fp8 = tl.clamp(pw * p_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                ah0 = ah0 + tl.dot(p_fp8, w_mm, out_dtype=tl.float32) * p_scale[:, None]
                aq0 = aq0 + tl.dot(p_fp8, w2_mm, out_dtype=tl.float32) * p_scale[:, None]
            else:
                p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype) if PROB_SCALE != 1.0 else p_unnorm.to(w_tile.dtype)
                if USE_IEEE:
                    ah0 = tl.dot(p_c, w_tile, acc=ah0, input_precision="ieee", out_dtype=tl.float32)
                    aq0 = tl.dot(p_c, w2_tile, acc=aq0, input_precision="ieee", out_dtype=tl.float32)
                else:
                    ah0 = tl.dot(p_c, w_tile, acc=ah0, out_dtype=tl.float32)
                    aq0 = tl.dot(p_c, w2_tile, acc=aq0, out_dtype=tl.float32)

            w_ptrs += w_step
            w_fp8_ptrs += w_fp8_step
            w2_fp8_ptrs += w_fp8_step

        part_off = split_i64 * stride_ms + exit_i64 * stride_me + n_offs
        tl.store(M_part_ptr + part_off, m0, mask=n_mask, eviction_policy="evict_first")
        tl.store(L_part_ptr + part_off, l0, mask=n_mask, eviction_policy="evict_first")
        ah_ptrs = (
            AH_part_ptr
            + split_i64 * stride_ahs
            + exit_i64 * stride_ahe
            + n_offs[:, None].to(tl.int64) * stride_ahn
            + d_offs[None, :].to(tl.int64)
        )
        aq_ptrs = (
            AQ_part_ptr
            + split_i64 * stride_ahs
            + exit_i64 * stride_ahe
            + n_offs[:, None].to(tl.int64) * stride_ahn
            + d_offs[None, :].to(tl.int64)
        )
        if EVEN_D:
            tl.store(ah_ptrs, ah0, mask=n_mask[:, None], eviction_policy="evict_first")
            tl.store(aq_ptrs, aq0, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(ah_ptrs, ah0, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            tl.store(aq_ptrs, aq0, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if pid_s == 0:
            safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
            wt_ptrs = (
                W_ptr
                + safe_t[:, None] * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            else:
                w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            w_target_f = w_target.to(tl.float32)
            w2_target_f = (w_target_f * w_target_f - w2_mean[None, :]).to(w_target.dtype).to(tl.float32)
            if FP8_MODE:
                h_f = h_tile0.to(tl.float32) * h_scale0[:, None]
                q_f = q_tile0.to(tl.float32) * h_scale0[:, None]
            else:
                h_f = h_tile0.to(tl.float32)
                q_f = q_tile0.to(tl.float32)
            tlogit = tl.sum(h_f * w_target_f, axis=1) + c_det_v * tl.sum(q_f * w2_target_f, axis=1)
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                tlogit = tlogit + b_target
            tl.store(TLOGIT_ptr + exit_i64 * stride_tl_e + n_offs, tlogit, mask=n_mask)

    _multi_quad_rbf_ce_online_fwd_dx_splitv_kernel = cutlass_multi_quad_rbf_ce_online_fwd_dx_splitv_kernel

    @triton.jit
    def _multi_quad_rbf_ce_online_fwd_dx_splitv_merge_kernel(
        M_part_ptr,
        L_part_ptr,
        AH_part_ptr,
        AQ_part_ptr,
        TLOGIT_ptr,
        W_ptr,
        W2Mean_ptr,
        T_ptr,
        LSE_ptr,
        LOSS_ptr,
        DH_UNIT_ptr,
        DQ_UNIT_ptr,
        N,
        V,
        D,
        stride_ms,
        stride_me,
        stride_ahs,
        stride_ahe,
        stride_ahn,
        stride_tl_e,
        stride_wv,
        stride_wd,
        stride_lse_e,
        stride_loss_e,
        stride_dhen,
        stride_dhd,
        stride_dqen,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        FP8_MODE: tl.constexpr,
    ):
        """Deterministic merge kernel for Split-V online FWD+DX CE."""
        LN2: tl.constexpr = 0.6931471805599453

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        m_acc = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        ah_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        aq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        ml_ptrs = exit_i64 * stride_me + n_offs
        ah_ptrs = (
            AH_part_ptr
            + exit_i64 * stride_ahe
            + n_offs[:, None].to(tl.int64) * stride_ahn
            + d_offs[None, :].to(tl.int64)
        )
        aq_ptrs = (
            AQ_part_ptr
            + exit_i64 * stride_ahe
            + n_offs[:, None].to(tl.int64) * stride_ahn
            + d_offs[None, :].to(tl.int64)
        )
        for s in range(0, SPLIT_V):
            m_s = tl.load(M_part_ptr + ml_ptrs, mask=n_mask, other=float("-inf"))
            l_s = tl.load(L_part_ptr + ml_ptrs, mask=n_mask, other=0.0)
            if EVEN_D:
                ah_s = tl.load(ah_ptrs, mask=n_mask[:, None], other=0.0)
                aq_s = tl.load(aq_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                ah_s = tl.load(ah_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                aq_s = tl.load(aq_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            m_new = tl.maximum(m_acc, m_s)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_acc - m_new))
            beta = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_s - m_new))
            l_acc = l_acc * alpha + l_s * beta
            ah_acc = ah_acc * alpha[:, None] + ah_s * beta[:, None]
            aq_acc = aq_acc * alpha[:, None] + aq_s * beta[:, None]
            m_acc = m_new
            ml_ptrs += stride_ms
            ah_ptrs += stride_ahs
            aq_ptrs += stride_ahs

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w_target_f = w_target.to(tl.float32)
        w2_target_f = (w_target_f * w_target_f - w2_mean[None, :]).to(w_target.dtype).to(tl.float32)
        tlogit = tl.load(TLOGIT_ptr + exit_i64 * stride_tl_e + n_offs, mask=n_mask, other=0.0)

        lse = m_acc + tl.log2(l_acc)
        lse_e = lse * LN2
        loss_i = tl.where(valid, lse_e - tlogit + z_loss_weight * (lse_e * lse_e), 0.0)
        tl.store(LSE_ptr + exit_i64 * stride_lse_e + n_offs, tl.where(valid, lse, float("inf")), mask=n_mask)
        tl.store(LOSS_ptr + exit_i64 * stride_loss_e + n_offs, loss_i, mask=n_mask)

        if FP8_MODE:
            inv_scale_l = tl.where(valid & (l_acc > 0.0), 1.0 / l_acc, 0.0)
        else:
            inv_scale_l = tl.where(valid & (l_acc > 0.0), (1.0 / PROB_SCALE) / l_acc, 0.0)
        zf = tl.where(valid, 1.0 + 2.0 * z_loss_weight * lse_e, 0.0)
        norm_zf = inv_scale_l * zf
        dh_unit = tl.where(valid[:, None], ah_acc * norm_zf[:, None] - w_target_f, 0.0)
        dq_pre_unit = tl.where(valid[:, None], aq_acc * norm_zf[:, None] - w2_target_f, 0.0)
        dh_ptrs = (
            DH_UNIT_ptr + exit_i64 * stride_dhen
            + n_offs[:, None].to(tl.int64) * stride_dhd
            + d_offs[None, :].to(tl.int64)
        )
        dq_ptrs = (
            DQ_UNIT_ptr + exit_i64 * stride_dqen
            + n_offs[:, None].to(tl.int64) * stride_dqd
            + d_offs[None, :].to(tl.int64)
        )
        if EVEN_D:
            tl.store(dh_ptrs, dh_unit.to(DH_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
            tl.store(dq_ptrs, dq_pre_unit.to(DQ_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(
                dh_ptrs, dh_unit.to(DH_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
            )
            tl.store(
                dq_ptrs, dq_pre_unit.to(DQ_UNIT_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
            )


    @triton.autotune(
        configs=_MULTI_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "E_EXITS", "FP8_MODE", "PREQUANT_HQ", "USE_TMA", "USE_IEEE", "PROB_SCALE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_multi_fwd_dx_configs},
        reset_to_zero=["DC_ptr"],
    )
    @triton.jit
    def cutlass_multi_quad_rbf_ce_dx_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        B_ptr,
        T_ptr,
        LSE_ptr,
        SCALE_ptr,
        DH_ptr,
        DQ_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        stride_hen,
        stride_hd,
        stride_qen,
        stride_qd,
        stride_hfp8en,
        stride_hfp8d,
        stride_hs_e,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        stride_lse_e,
        stride_dhen,
        stride_dhd,
        stride_dqen,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEED_DC: tl.constexpr,
        FP8_MODE: tl.constexpr,
        PREQUANT_W: tl.constexpr,
        PREQUANT_HQ: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        c_det_v = tl.load(c_det).to(tl.float32)

        # 2D grid (E, cdiv(N, BLOCK_N)): each CTA computes 1 exit (holding 2 fp32
        # accumulators dh_acc0/dq_acc0 instead of 2*E = 6-8), eliminating the ~448
        # reg/thread local-memory spill that stalled multi-exit backward on sm_86.
        # Placing E on axis 0 launches all exits of an N-block together so they
        # stream W tiles in lockstep through L2.
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip the V-loop and store 0.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if E_EXITS >= 1:
            scale0 = tl.load(SCALE_ptr + pid_e)
            lse0 = tl.load(LSE_ptr + exit_i64 * stride_lse_e + n_offs, mask=n_mask, other=float("inf"))
            if FP8_MODE and PREQUANT_HQ:
                h_fp8_ptrs = (
                    H_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                q_fp8_ptrs = (
                    Q_FP8_ptr + exit_i64 * stride_hfp8en
                    + n_offs[:, None].to(tl.int64) * stride_hfp8d
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                h_scale0 = tl.load(H_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
                q_scale0 = tl.load(Q_SCALE_ptr + exit_i64 * stride_hs_e + n_offs, mask=n_mask, other=1.0)
            else:
                h_ptrs = (
                    H_ptr + exit_i64 * stride_hen
                    + n_offs[:, None].to(tl.int64) * stride_hd
                    + d_offs[None, :].to(tl.int64)
                )
                q_ptrs = (
                    Q_ptr + exit_i64 * stride_qen
                    + n_offs[:, None].to(tl.int64) * stride_qd
                    + d_offs[None, :].to(tl.int64)
                )
                if EVEN_D:
                    h_tile0 = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                    q_tile0 = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    h_tile0 = tl.load(
                        h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                    q_tile0 = tl.load(
                        q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                if FP8_MODE:
                    h_absmax0 = tl.max(tl.abs(h_tile0.to(tl.float32)), axis=1)
                    q_absmax0 = tl.max(tl.abs(q_tile0.to(tl.float32)), axis=1)
                    hq_amax0 = tl.maximum(h_absmax0, q_absmax0)
                    hq_inv0 = tl.where(hq_amax0 > 0.0, FP8_MAX / tl.maximum(hq_amax0, 1.3165546e-36), 1.0)
                    h_scale0 = tl.where(hq_amax0 > 0.0, hq_amax0 * INV_FP8_MAX, 1.0)
                    q_scale0 = h_scale0
                    h_tile0 = tl.clamp(h_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    q_tile0 = tl.clamp(q_tile0.to(tl.float32) * hq_inv0[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    h_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
                    q_scale0 = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            dh_acc0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
            dq_acc0 = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        w_fp8_ptrs = (
            W_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w2_fp8_ptrs = (
            W2_FP8_ptr
            + v_init[:, None].to(tl.int64) * stride_wfp8v
            + d_offs[None, :].to(tl.int64) * stride_wfp8d
        )
        w_fp8_step = BLOCK_V * stride_wfp8v

        if USE_TMA:
            if FP8_MODE and PREQUANT_W:
                w_fp8_desc = tl.make_tensor_descriptor(W_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
                w2_fp8_desc = tl.make_tensor_descriptor(W2_FP8_ptr, [V, D], [stride_wfp8v, 1], [BLOCK_V, D_PAD])
            else:
                w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, v_end, BLOCK_V):
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
            if FP8_MODE:
                # Forward logits and backward grad GEMMs both run natively on e4m3
                # tensor cores (matching operand dtypes tl.float8e4nv). Row scales are
                # folded into p before quantizing via reciprocal multiply (no in-loop
                # elementwise div and no fixed-448 flush of small probabilities).
                if PREQUANT_W:
                    if USE_TMA:
                        w_mm = w_fp8_desc.load([v_start, 0])
                        w2_mm = w2_fp8_desc.load([v_start, 0])
                        if EVEN_V:
                            w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                            w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                        else:
                            v_mask = (v_start + v_init) < V
                            w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                            w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                    elif EVEN_V and EVEN_D:
                        w_mm = tl.load(w_fp8_ptrs, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, eviction_policy="evict_last")
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                        w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    elif EVEN_V:
                        w_mm = tl.load(w_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                        w2_mm = tl.load(w2_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                        w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, eviction_policy="evict_last")
                    else:
                        v_mask = (v_start + v_init) < V
                        w_scale = tl.load(W_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                        w2_scale = tl.load(W2_SCALE_ptr + v_start + v_init, mask=v_mask, other=1.0, eviction_policy="evict_last")
                        if EVEN_D:
                            w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                            w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                        else:
                            w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                            w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    if USE_TMA:
                        w_tile = w_desc.load([v_start, 0])
                    elif EVEN_V and EVEN_D:
                        w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                    elif EVEN_V:
                        w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    else:
                        v_mask = (v_start + v_init) < V
                        if EVEN_D:
                            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                        else:
                            w_tile = tl.load(
                                w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                            )
                    w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                    w_absmax = tl.max(tl.abs(w_tile.to(tl.float32)), axis=1)
                    w2_absmax = tl.max(tl.abs(w2_tile.to(tl.float32)), axis=1)
                    ww2_amax = tl.maximum(w_absmax, w2_absmax)
                    ww2_inv = tl.where(ww2_amax > 0.0, FP8_MAX / tl.maximum(ww2_amax, 1.3165546e-36), 1.0)
                    w_scale = tl.where(ww2_amax > 0.0, ww2_amax * INV_FP8_MAX, 1.0)
                    w2_scale = w_scale
                    w_mm = tl.clamp(w_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    w2_mm = tl.clamp(w2_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            else:
                if USE_TMA:
                    w_tile = w_desc.load([v_start, 0])
                elif EVEN_V and EVEN_D:
                    w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                elif EVEN_V:
                    w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                else:
                    v_mask = (v_start + v_init) < V
                    if EVEN_D:
                        w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        w_tile = tl.load(
                            w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                        )
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                w_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                w2_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                w_mm = w_tile
                w2_mm = w2_tile

            if E_EXITS >= 1:
                if FP8_MODE:
                    # F3 shared-scale e4m3: single fp32 logits accumulator + single p_fp8 quant
                    # (never e5m2 on p) reused across both dh_acc0 and dq_acc0.
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32) * (
                        h_scale0[:, None] * w_scale[None, :]
                    )
                elif USE_IEEE:
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad = tl.dot(q_tile0, tl.trans(w2_mm), out_dtype=tl.float32)
                    logits = tl.dot(h_tile0, tl.trans(w_mm), acc=quad * c_det_v, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits = logits + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits = tl.where(v_mask[None, :], logits, float("-inf"))
                p = tl.exp2(logits * LOG2E - lse0[:, None])
                if FP8_MODE:
                    pw = p * w_scale[None, :]
                    p_absmax = tl.max(tl.abs(pw), axis=1)
                    p_inv = tl.where(p_absmax > 0.0, FP8_MAX / tl.maximum(p_absmax, 1.3165546e-36), 1.0)
                    p_scale = tl.where(p_absmax > 0.0, p_absmax * INV_FP8_MAX, 1.0)
                    p_fp8 = tl.clamp(pw * p_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    dh_acc0 = dh_acc0 + tl.dot(p_fp8, w_mm, out_dtype=tl.float32) * p_scale[:, None]
                    dq_acc0 = dq_acc0 + tl.dot(p_fp8, w2_mm, out_dtype=tl.float32) * p_scale[:, None]
                else:
                    p_c = (p * PROB_SCALE).to(w_tile.dtype) if PROB_SCALE != 1.0 else p.to(w_tile.dtype)
                    if USE_IEEE:
                        dh_acc0 = tl.dot(p_c, w_tile, acc=dh_acc0, input_precision="ieee", out_dtype=tl.float32)
                        dq_acc0 = tl.dot(p_c, w2_tile, acc=dq_acc0, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dh_acc0 = tl.dot(p_c, w_tile, acc=dh_acc0, out_dtype=tl.float32)
                        dq_acc0 = tl.dot(p_c, w2_tile, acc=dq_acc0, out_dtype=tl.float32)

            w_ptrs += w_step
            w_fp8_ptrs += w_fp8_step
            w2_fp8_ptrs += w_fp8_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        inv_prob_scale = 1.0 / PROB_SCALE

        wt_ptrs = (
            W_ptr
            + safe_t[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)

        dc_total = tl.zeros([BLOCK_N], dtype=tl.float32)
        if E_EXITS >= 1:
            zf = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse0 * LN2), 0.0)
            if FP8_MODE:
                dh_raw = dh_acc0 * zf[:, None] - w_target.to(tl.float32)
                dq_raw = c_det_v * (dq_acc0 * zf[:, None]) - c_det_v * w2_target.to(tl.float32)
            else:
                dh_raw = dh_acc0 * inv_prob_scale * zf[:, None] - w_target.to(tl.float32)
                dq_raw = c_det_v * (dq_acc0 * inv_prob_scale * zf[:, None]) - c_det_v * w2_target.to(tl.float32)
            dh_out = tl.where(valid[:, None], dh_raw * scale0, 0.0)
            dq_out = tl.where(valid[:, None], dq_raw * scale0, 0.0)
            dh_ptrs = (
                DH_ptr + exit_i64 * stride_dhen
                + n_offs[:, None].to(tl.int64) * stride_dhd
                + d_offs[None, :].to(tl.int64)
            )
            dq_ptrs = (
                DQ_ptr + exit_i64 * stride_dqen
                + n_offs[:, None].to(tl.int64) * stride_dqd
                + d_offs[None, :].to(tl.int64)
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
                tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(
                    dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
                )
                tl.store(
                    dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first"
                )
            if NEED_DC:
                if FP8_MODE:
                    q_f = q_tile0.to(tl.float32) * q_scale0[:, None]
                    dc_dense = tl.sum(q_f * dq_acc0, axis=1) * zf
                else:
                    q_f = q_tile0.to(tl.float32)
                    dc_dense = tl.sum(q_f * (dq_acc0 * inv_prob_scale), axis=1) * zf
                dc_target = tl.sum(q_f * w2_target.to(tl.float32), axis=1)
                dc_total += tl.where(valid, (dc_dense - dc_target) * scale0, 0.0)

        if NEED_DC:
            tl.atomic_add(DC_ptr, tl.sum(dc_total))

    _multi_quad_rbf_ce_dx_kernel = cutlass_multi_quad_rbf_ce_dx_kernel

    @triton.autotune(
        configs=_MULTI_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "E_EXITS", "FP8_MODE", "PREQUANT_HQ", "USE_TMA", "PERSISTENT", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DW", "NEEDS_DW2", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_multi_dw_configs},
        reset_to_zero=["CTR_ptr"],
    )
    @triton.jit
    def cutlass_multi_quad_rbf_ce_dw_kernel(
        H_ptr,
        Q_ptr,
        H_FP8_ptr,
        H_SCALE_ptr,
        Q_FP8_ptr,
        Q_SCALE_ptr,
        W_ptr,
        W2Mean_ptr,
        W_FP8_ptr,
        W_SCALE_ptr,
        W2_FP8_ptr,
        W2_SCALE_ptr,
        B_ptr,
        LSE_ptr,
        R_ptr,
        MAXS_ptr,
        DW_ptr,
        DW2_ptr,
        DB_ptr,
        COLSUM_ptr,
        CTR_ptr,
        N,
        V,
        D,
        c_det,
        stride_hen,
        stride_hd,
        stride_qen,
        stride_qd,
        stride_hfp8en,
        stride_hfp8d,
        stride_hs_e,
        stride_wv,
        stride_wd,
        stride_wfp8v,
        stride_wfp8d,
        stride_lse_e,
        stride_dwv,
        stride_dwd,
        stride_dw2v,
        stride_dw2d,
        z_loss_weight,
        N_BUCKET,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        FUSE_DW2: tl.constexpr,
        FP8_MODE: tl.constexpr,
        PREQUANT_W: tl.constexpr,
        PREQUANT_HQ: tl.constexpr,
        USE_TMA: tl.constexpr,
        PERSISTENT: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        FP8_MAX: tl.constexpr = 448.0
        INV_FP8_MAX: tl.constexpr = 1.0 / 448.0

        c_det_v = tl.load(c_det).to(tl.float32)
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D
        max_s = tl.load(MAXS_ptr)
        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if FUSE_DW2:
            colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if USE_TMA:
            if FP8_MODE and PREQUANT_HQ:
                h_fp8_desc = tl.make_tensor_descriptor(
                    H_FP8_ptr, [E_EXITS, N, D], [stride_hfp8en, stride_hfp8d, 1], [1, BLOCK_N, D_PAD]
                )
                q_fp8_desc = tl.make_tensor_descriptor(
                    Q_FP8_ptr, [E_EXITS, N, D], [stride_hfp8en, stride_hfp8d, 1], [1, BLOCK_N, D_PAD]
                )
            else:
                h_desc = tl.make_tensor_descriptor(
                    H_ptr, [E_EXITS, N, D], [stride_hen, stride_hd, 1], [1, BLOCK_N, D_PAD]
                )
                q_desc = tl.make_tensor_descriptor(
                    Q_ptr, [E_EXITS, N, D], [stride_qen, stride_qd, 1], [1, BLOCK_N, D_PAD]
                )

        n_init = tl.arange(0, BLOCK_N)
        n_h_offs = n_init[:, None].to(tl.int64) * stride_hd + d_offs[None, :].to(tl.int64)
        n_q_offs = n_init[:, None].to(tl.int64) * stride_qd + d_offs[None, :].to(tl.int64)
        n_hfp8_offs = n_init[:, None].to(tl.int64) * stride_hfp8d + d_offs[None, :].to(tl.int64)
        h_step = BLOCK_N * stride_hd
        q_step = BLOCK_N * stride_qd
        hfp8_step = BLOCK_N * stride_hfp8d

        num_v_tiles = (V + BLOCK_V - 1) // BLOCK_V
        if PERSISTENT:
            pid_v = tl.atomic_add(CTR_ptr, 1)
            tile_end = num_v_tiles
        else:
            # Supports both 1D (num_v_tiles,) and 2D split_v_wave_grid (grid_v, split_v) launches.
            pid_v = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
            tile_end = tl.minimum(pid_v + 1, num_v_tiles)

        while pid_v < tile_end:
            v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V

            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )

            dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
            dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
            db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

            if FP8_MODE and PREQUANT_W:
                w_fp8_ptrs = (
                    W_FP8_ptr
                    + v_offs[:, None].to(tl.int64) * stride_wfp8v
                    + d_offs[None, :].to(tl.int64) * stride_wfp8d
                )
                w2_fp8_ptrs = (
                    W2_FP8_ptr
                    + v_offs[:, None].to(tl.int64) * stride_wfp8v
                    + d_offs[None, :].to(tl.int64) * stride_wfp8d
                )
                if EVEN_D:
                    w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
                    w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    w_mm = tl.load(w_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
                    w2_mm = tl.load(w2_fp8_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
                w_scale = tl.load(W_SCALE_ptr + v_offs, mask=v_mask, other=1.0, eviction_policy="evict_first")
                w2_scale = tl.load(W2_SCALE_ptr + v_offs, mask=v_mask, other=1.0, eviction_policy="evict_first")
            else:
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                    )
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if FP8_MODE:
                    w_absmax = tl.max(tl.abs(w_tile.to(tl.float32)), axis=1)
                    w2_absmax = tl.max(tl.abs(w2_tile.to(tl.float32)), axis=1)
                    ww2_amax = tl.maximum(w_absmax, w2_absmax)
                    ww2_inv = tl.where(ww2_amax > 0.0, FP8_MAX / tl.maximum(ww2_amax, 1.3165546e-36), 1.0)
                    w_scale = tl.where(ww2_amax > 0.0, ww2_amax * INV_FP8_MAX, 1.0)
                    w2_scale = w_scale
                    w_mm = tl.clamp(w_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                    w2_mm = tl.clamp(w2_tile.to(tl.float32) * ww2_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                else:
                    w_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    w2_scale = tl.full([BLOCK_V], 1.0, dtype=tl.float32)
                    w_mm = w_tile
                    w2_mm = w2_tile

            # Iterate exits outside the inner N-loop so W/W2 and dW/dW2 accumulators stay
            # resident ONCE across all exits, while the inner loop pipelines only 1 exit's
            # (H, Q) tiles and 1 set of pointer arrays (unlocking BLOCK_N=64/128 in SMEM).
            h_exit_ptr = H_ptr
            q_exit_ptr = Q_ptr
            h_fp8_exit_ptr = H_FP8_ptr
            q_fp8_exit_ptr = Q_FP8_ptr
            hs_exit_ptr = H_SCALE_ptr
            qs_exit_ptr = Q_SCALE_ptr
            lse_exit_ptr = LSE_ptr

            if E_EXITS >= 1:
                for exit_idx in range(0, E_EXITS):
                    r_e = tl.load(R_ptr + exit_idx)
                    r_ps = r_e * PROB_SCALE
                    h_ptrs = h_exit_ptr + n_h_offs
                    q_ptrs = q_exit_ptr + n_q_offs
                    h_fp8_ptrs = h_fp8_exit_ptr + n_hfp8_offs
                    q_fp8_ptrs = q_fp8_exit_ptr + n_hfp8_offs
                    hs_ptrs = hs_exit_ptr + n_init
                    qs_ptrs = qs_exit_ptr + n_init
                    lse_ptrs = lse_exit_ptr + n_init

                    for n_start in range(0, N, BLOCK_N):
                        if EVEN_N:
                            lse_e = tl.load(lse_ptrs, eviction_policy="evict_last")
                        else:
                            n_mask = (n_start + n_init) < N
                            lse_e = tl.load(lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")

                        # [C1] Skip N-tiles whose lse tile is all +inf (all-masked tokens).
                        if tl.max((lse_e < 1e30).to(tl.int32), axis=0) > 0:
                            if FP8_MODE and PREQUANT_HQ:
                                if USE_TMA:
                                    h_mm = tl.reshape(h_fp8_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                                    q_mm = tl.reshape(q_fp8_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                                    if EVEN_N:
                                        h_scale = tl.load(hs_ptrs, eviction_policy="evict_last")
                                        q_scale = tl.load(qs_ptrs, eviction_policy="evict_last")
                                    else:
                                        n_mask = (n_start + n_init) < N
                                        h_scale = tl.load(hs_ptrs, mask=n_mask, other=1.0, eviction_policy="evict_last")
                                        q_scale = tl.load(qs_ptrs, mask=n_mask, other=1.0, eviction_policy="evict_last")
                                elif EVEN_N and EVEN_D:
                                    h_mm = tl.load(h_fp8_ptrs, eviction_policy="evict_last")
                                    q_mm = tl.load(q_fp8_ptrs, eviction_policy="evict_last")
                                    h_scale = tl.load(hs_ptrs, eviction_policy="evict_last")
                                    q_scale = tl.load(qs_ptrs, eviction_policy="evict_last")
                                elif EVEN_N:
                                    h_mm = tl.load(h_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                    q_mm = tl.load(q_fp8_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                    h_scale = tl.load(hs_ptrs, eviction_policy="evict_last")
                                    q_scale = tl.load(qs_ptrs, eviction_policy="evict_last")
                                else:
                                    n_mask = (n_start + n_init) < N
                                    h_scale = tl.load(hs_ptrs, mask=n_mask, other=1.0, eviction_policy="evict_last")
                                    q_scale = tl.load(qs_ptrs, mask=n_mask, other=1.0, eviction_policy="evict_last")
                                    if EVEN_D:
                                        h_mm = tl.load(h_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                                        q_mm = tl.load(q_fp8_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                                    else:
                                        h_mm = tl.load(h_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                        q_mm = tl.load(q_fp8_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                quad = tl.dot(w2_mm, tl.trans(q_mm), out_dtype=tl.float32)
                                logits = tl.dot(w_mm, tl.trans(h_mm), acc=quad * c_det_v, out_dtype=tl.float32) * (
                                    w_scale[:, None] * h_scale[None, :]
                                )
                            else:
                                if USE_TMA:
                                    h_tile = tl.reshape(h_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                                    q_tile = tl.reshape(q_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                                elif EVEN_N and EVEN_D:
                                    h_tile = tl.load(h_ptrs, eviction_policy="evict_last")
                                    q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
                                elif EVEN_N:
                                    h_tile = tl.load(h_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                    q_tile = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                                else:
                                    n_mask = (n_start + n_init) < N
                                    if EVEN_D:
                                        h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                                        q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                                    else:
                                        h_tile = tl.load(
                                            h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                                        )
                                        q_tile = tl.load(
                                            q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                                        )
                                if FP8_MODE:
                                    h_absmax = tl.max(tl.abs(h_tile.to(tl.float32)), axis=1)
                                    q_absmax = tl.max(tl.abs(q_tile.to(tl.float32)), axis=1)
                                    hq_amax = tl.maximum(h_absmax, q_absmax)
                                    hq_inv = tl.where(hq_amax > 0.0, FP8_MAX / tl.maximum(hq_amax, 1.3165546e-36), 1.0)
                                    h_scale = tl.where(hq_amax > 0.0, hq_amax * INV_FP8_MAX, 1.0)
                                    q_scale = h_scale
                                    h_mm = tl.clamp(h_tile.to(tl.float32) * hq_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                                    q_mm = tl.clamp(q_tile.to(tl.float32) * hq_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                                    quad = tl.dot(w2_mm, tl.trans(q_mm), out_dtype=tl.float32)
                                    logits = tl.dot(w_mm, tl.trans(h_mm), acc=quad * c_det_v, out_dtype=tl.float32) * (
                                        w_scale[:, None] * h_scale[None, :]
                                    )
                                elif USE_IEEE:
                                    quad = tl.dot(w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
                                    logits = tl.dot(w_tile, tl.trans(h_tile), acc=quad * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                                else:
                                    quad = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
                                    logits = tl.dot(w_tile, tl.trans(h_tile), acc=quad * c_det_v, out_dtype=tl.float32)
                            if HAS_BIAS:
                                logits = logits + b_tile[:, None]

                            # Ignored and OOB tokens have lse = +inf, so exp2(-inf) == 0.0 automatically.
                            p_raw = tl.exp2(logits * LOG2E - lse_e[None, :])
                            if z_loss_weight != 0.0:
                                zf = tl.where(lse_e < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_e * LN2), 0.0)
                                p_raw = p_raw * zf[None, :]
                            if NEEDS_DB:
                                db_acc += tl.sum(p_raw * r_e, axis=1)
                            if FP8_MODE:
                                # F3 shared-scale e4m3: single p_fp8 quant (never e5m2) reused for dw and dw2.
                                if NEEDS_DW or NEEDS_DW2 or FUSE_DW2:
                                    p_scaled = p_raw * (r_e * h_scale[None, :])
                                    p_absmax = tl.max(tl.abs(p_scaled), axis=1)
                                    p_inv = tl.where(p_absmax > 0.0, FP8_MAX / tl.maximum(p_absmax, 1.3165546e-36), 1.0)
                                    p_scale = tl.where(p_absmax > 0.0, p_absmax * INV_FP8_MAX, 1.0)
                                    p_fp8 = tl.clamp(p_scaled * p_inv[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                                    if NEEDS_DW:
                                        dw_acc += tl.dot(p_fp8, h_mm, out_dtype=tl.float32) * p_scale[:, None]
                                    if NEEDS_DW2 or FUSE_DW2:
                                        dw2_acc += tl.dot(p_fp8, q_mm, out_dtype=tl.float32) * p_scale[:, None]
                            else:
                                if NEEDS_DW or NEEDS_DW2 or FUSE_DW2:
                                    p_c = (p_raw * r_ps).to(w_tile.dtype)
                                    if NEEDS_DW:
                                        if USE_IEEE:
                                            dw_acc = tl.dot(p_c, h_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                                        else:
                                            dw_acc = tl.dot(p_c, h_tile, acc=dw_acc, out_dtype=tl.float32)
                                    if NEEDS_DW2 or FUSE_DW2:
                                        if USE_IEEE:
                                            dw2_acc = tl.dot(p_c, q_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32)
                                        else:
                                            dw2_acc = tl.dot(p_c, q_tile, acc=dw2_acc, out_dtype=tl.float32)

                        h_ptrs += h_step
                        q_ptrs += q_step
                        h_fp8_ptrs += hfp8_step
                        q_fp8_ptrs += hfp8_step
                        hs_ptrs += BLOCK_N
                        qs_ptrs += BLOCK_N
                        lse_ptrs += BLOCK_N

                    h_exit_ptr += stride_hen
                    q_exit_ptr += stride_qen
                    h_fp8_exit_ptr += stride_hfp8en
                    q_fp8_exit_ptr += stride_hfp8en
                    hs_exit_ptr += stride_hs_e
                    qs_exit_ptr += stride_hs_e
                    lse_exit_ptr += stride_lse_e

            # P1-A fix: PROB_SCALE division is guarded by FP8_MODE. The FP8 loop
            # accumulates unscaled fp32 dots (matching the dx kernel), so dividing
            # by PROB_SCALE there would shrink dW/dW2 by PROB_SCALE (256x on fp16).
            if FP8_MODE:
                acc_scale = 1.0
            else:
                acc_scale = 1.0 / PROB_SCALE

            if FUSE_DW2:
                # Fused DW2 chain rule in registers (c_det multiplied in fp32 here):
                #   dw_out = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum_full
                g_w2_dense = (dw2_acc * acc_scale) * (max_s * c_det_v)
                if FP8_MODE and PREQUANT_W:
                    if EVEN_D:
                        w_f = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
                    else:
                        w_f = tl.load(
                            w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                else:
                    w_f = w_tile.to(tl.float32)
                dw_out = (dw_acc * acc_scale) * max_s + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
                dw_ptrs = (
                    DW_ptr
                    + v_offs[:, None].to(tl.int64) * stride_dwv
                    + d_offs[None, :].to(tl.int64) * stride_dwd
                )
                if EVEN_D:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None], eviction_policy="evict_first")
                else:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            elif NEEDS_DW:
                dw_out = (dw_acc * acc_scale) * max_s
                dw_ptrs = (
                    DW_ptr
                    + v_offs[:, None].to(tl.int64) * stride_dwv
                    + d_offs[None, :].to(tl.int64) * stride_dwd
                )
                if EVEN_D:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None], eviction_policy="evict_first")
                else:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if NEEDS_DW2:
                dw2_out = (dw2_acc * acc_scale) * (max_s * c_det_v)
                dw2_ptrs = (
                    DW2_ptr
                    + v_offs[:, None].to(tl.int64) * stride_dw2v
                    + d_offs[None, :].to(tl.int64) * stride_dw2d
                )
                if EVEN_D:
                    tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None], eviction_policy="evict_first")
                else:
                    tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if NEEDS_DB:
                tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask, eviction_policy="evict_first")
            if PERSISTENT:
                pid_v = tl.atomic_add(CTR_ptr, 1)
            else:
                pid_v = tile_end

    _multi_quad_rbf_ce_dw_kernel = cutlass_multi_quad_rbf_ce_dw_kernel

    # -----------------------------------------------------------------------
    # 1-pass Triton reduction for mean_dim0(W^2) (avoids [V, D] fp32 buffer).
    # -----------------------------------------------------------------------

    @triton.jit
    def _quad_w2_mean_partial_kernel(
        W_ptr,
        PART_ptr,
        V,
        D,
        stride_wv,
        stride_wd,
        stride_pb,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D
        v_lo = pid * ROWS_PER_PROG
        v_hi = tl.minimum(V, v_lo + ROWS_PER_PROG)
        acc = tl.zeros([D_PAD], dtype=tl.float32)
        v_init = tl.arange(0, BLOCK_V)
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_offs = v_start + v_init
            v_mask = v_offs < v_hi
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0)
            else:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0)
            w_f = w_tile.to(tl.float32)
            acc += tl.sum(w_f * w_f, axis=0)
        tl.store(PART_ptr + pid.to(tl.int64) * stride_pb + d_offs, acc, mask=d_mask)

    # -----------------------------------------------------------------------
    # Split-V 2D-grid kernels (grid = (cdiv(N, BLOCK_N), SPLIT_V)) +
    # deterministic merge kernels for small-N SM saturation.
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_fwd_splitv_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        M_part_ptr,
        L_part_ptr,
        TLOGIT_ptr,
        N,
        V,
        D,
        v_chunk,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ms,
        ignore_index,
        N_BUCKET,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip every split's V-loop.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_split_hi = tl.minimum(V, pid_s * v_chunk + v_chunk)
        v_hi = tl.where(tl.max(valid.to(tl.int32), axis=0) > 0, v_split_hi, pid_s * v_chunk)

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        v_lo = pid_s * v_chunk
        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_offs = v_start + v_init
            v_mask = v_offs < v_hi
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
            else:
                w_tile = tl.load(
                    w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            if USE_IEEE:
                logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            logits_2 = logits * LOG2E
            m_block = tl.max(logits_2, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            l_i = l_i * alpha + tl.sum(tl.exp2(logits_2 - m_new[:, None]), axis=1)
            m_i = m_new

        part_off = pid_s.to(tl.int64) * stride_ms + n_offs
        tl.store(M_part_ptr + part_off, m_i, mask=n_mask)
        tl.store(L_part_ptr + part_off, l_i, mask=n_mask)

        if pid_s == 0:
            safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
            wt_ptrs = (
                W_ptr
                + safe_t[:, None] * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            else:
                w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            tl.store(TLOGIT_ptr + n_offs, target_logit, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "HAS_BIAS", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_quad_fwd_dx_configs},
    )
    @triton.jit
    def _quad_rbf_ce_fwd_splitv_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        M_part_ptr,
        L_part_ptr,
        TLOGIT_ptr,
        N,
        V,
        D,
        v_chunk,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_ms,
        ignore_index,
        N_BUCKET,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        # [C1] Target-first early-out: all-masked blocks skip every split's V-loop.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_split_hi = tl.minimum(V, pid_s * v_chunk + v_chunk)
        v_hi = tl.where(tl.max(valid.to(tl.int32), axis=0) > 0, v_split_hi, pid_s * v_chunk)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")

        v_lo = pid_s * v_chunk
        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_offs = v_start + v_init
            v_mask = v_offs < v_hi
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
            else:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
            if USE_IEEE:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                logits = tl.dot(h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
            else:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = tl.dot(h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            logits_2 = logits * LOG2E
            m_block = tl.max(logits_2, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            l_i = l_i * alpha + tl.sum(tl.exp2(logits_2 - m_new[:, None]), axis=1)
            m_i = m_new

        part_off = pid_s.to(tl.int64) * stride_ms + n_offs
        tl.store(M_part_ptr + part_off, m_i, mask=n_mask)
        tl.store(L_part_ptr + part_off, l_i, mask=n_mask)

        if pid_s == 0:
            safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
            wt_ptrs = (
                W_ptr
                + safe_t[:, None] * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            else:
                w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
            target_logit = tl.sum(h_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            target_logit += c_det_v * tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            tl.store(TLOGIT_ptr + n_offs, target_logit, mask=n_mask)

    @triton.jit
    def _ce_fwd_splitv_merge_kernel(
        M_part_ptr,
        L_part_ptr,
        TLOGIT_ptr,
        T_ptr,
        LSE2_ptr,
        LOSS_ptr,
        N,
        V,
        stride_ms,
        ignore_index,
        z_loss_weight,
        SPLIT_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        LN2: tl.constexpr = 0.6931471805599453
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        m_acc = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for s in range(0, SPLIT_V):
            part_off = s * stride_ms + n_offs
            m_s = tl.load(M_part_ptr + part_off, mask=n_mask, other=float("-inf"))
            l_s = tl.load(L_part_ptr + part_off, mask=n_mask, other=0.0)
            m_new = tl.maximum(m_acc, m_s)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_acc - m_new))
            beta = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_s - m_new))
            l_acc = l_acc * alpha + l_s * beta
            m_acc = m_new

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        target_logit = tl.load(TLOGIT_ptr + n_offs, mask=n_mask, other=0.0)
        lse_2 = m_acc + tl.log2(l_acc)
        lse = lse_2 * LN2
        loss_i = tl.where(valid, lse - target_logit + z_loss_weight * (lse * lse), 0.0)
        lse_2_store = tl.where(valid, lse_2, float("inf"))
        tl.store(LSE2_ptr + n_offs, lse_2_store, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_dx_splitv_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_ptr,
        DX_part_ptr,
        N,
        V,
        D,
        v_chunk,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ps,
        stride_pn,
        stride_pd,
        N_BUCKET,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        v_lo = pid_s * v_chunk
        v_split_hi = tl.minimum(V, v_lo + v_chunk)
        # [C1] Skip every split's V-loop when the whole n-block is all-masked.
        v_hi = tl.where(tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0, v_split_hi, v_lo)
        v_init = tl.arange(0, BLOCK_V)
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_offs = v_start + v_init
            v_mask = v_offs < v_hi
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
            else:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
            if USE_IEEE:
                logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            probs_cast = (probs * PROB_SCALE).to(x_tile.dtype) if PROB_SCALE != 1.0 else probs.to(x_tile.dtype)
            if USE_IEEE:
                dx_acc = tl.dot(probs_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                dx_acc = tl.dot(probs_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)

        out_ptrs = (
            DX_part_ptr
            + pid_s.to(tl.int64) * stride_ps
            + n_offs[:, None].to(tl.int64) * stride_pn
            + d_offs[None, :].to(tl.int64) * stride_pd
        )
        if EVEN_D:
            tl.store(out_ptrs, dx_acc, mask=n_mask[:, None])
        else:
            tl.store(out_ptrs, dx_acc, mask=n_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _ce_dx_splitv_merge_kernel(
        DX_part_ptr,
        W_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DX_ptr,
        N,
        V,
        D,
        stride_ps,
        stride_pn,
        stride_pd,
        stride_wv,
        stride_wd,
        stride_dxn,
        stride_dxd,
        ignore_index,
        z_loss_weight,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
    ):
        LN2: tl.constexpr = 0.6931471805599453
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        for s in range(0, SPLIT_V):
            p_ptrs = (
                DX_part_ptr
                + s * stride_ps
                + n_offs[:, None].to(tl.int64) * stride_pn
                + d_offs[None, :].to(tl.int64) * stride_pd
            )
            if EVEN_D:
                dx_acc += tl.load(p_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                dx_acc += tl.load(p_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        scale = tl.load(SCALE_ptr)
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        dx_raw = dx_acc * (1.0 / PROB_SCALE) * z_factor[:, None] - w_target.to(tl.float32)
        dx_out = tl.where(valid[:, None], dx_raw * scale, 0.0)
        dx_ptrs = (
            DX_ptr
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        if EVEN_D:
            tl.store(dx_ptrs, dx_out.to(DX_ptr.dtype.element_ty), mask=n_mask[:, None])
        else:
            tl.store(dx_ptrs, dx_out.to(DX_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :])

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "USE_IEEE", "PROB_SCALE", "HAS_BIAS", "NEEDS_DH", "NEEDS_DQ", "NEEDS_DC", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_quad_fwd_dx_configs},
    )
    @triton.jit
    def _quad_rbf_ce_dx_splitv_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        LSE2_ptr,
        DH_part_ptr,
        DQ_part_ptr,
        N,
        V,
        D,
        v_chunk,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_ps,
        stride_pn,
        stride_pd,
        N_BUCKET,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        NEEDS_DC: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dh_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        v_lo = pid_s * v_chunk
        v_split_hi = tl.minimum(V, v_lo + v_chunk)
        # [C1] Skip every split's V-loop when the whole n-block is all-masked.
        v_hi = tl.where(tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0, v_split_hi, v_lo)
        v_init = tl.arange(0, BLOCK_V)
        for v_start in range(v_lo, v_hi, BLOCK_V):
            v_offs = v_start + v_init
            v_mask = v_offs < v_hi
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
            else:
                w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last")
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
            if USE_IEEE:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                logits = tl.dot(h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
            else:
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = tl.dot(h_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            probs_cast = (probs * PROB_SCALE).to(h_tile.dtype) if PROB_SCALE != 1.0 else probs.to(h_tile.dtype)
            if NEEDS_DH:
                if USE_IEEE:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, out_dtype=tl.float32)
            if NEEDS_DQ or NEEDS_DC:
                if USE_IEEE:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, out_dtype=tl.float32)

        off = (
            pid_s.to(tl.int64) * stride_ps
            + n_offs[:, None].to(tl.int64) * stride_pn
            + d_offs[None, :].to(tl.int64) * stride_pd
        )
        if NEEDS_DH:
            if EVEN_D:
                tl.store(DH_part_ptr + off, dh_acc, mask=n_mask[:, None])
            else:
                tl.store(DH_part_ptr + off, dh_acc, mask=n_mask[:, None] & d_mask[None, :])
        if NEEDS_DQ or NEEDS_DC:
            if EVEN_D:
                tl.store(DQ_part_ptr + off, dq_acc, mask=n_mask[:, None])
            else:
                tl.store(DQ_part_ptr + off, dq_acc, mask=n_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _quad_ce_dx_splitv_merge_kernel(
        DH_part_ptr,
        DQ_part_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DH_ptr,
        DQ_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        stride_ps,
        stride_pn,
        stride_pd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_dhn,
        stride_dhd,
        stride_dqn,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        NEEDS_DC: tl.constexpr,
    ):
        LN2: tl.constexpr = 0.6931471805599453
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        dh_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        for s in range(0, SPLIT_V):
            off = (
                s * stride_ps
                + n_offs[:, None].to(tl.int64) * stride_pn
                + d_offs[None, :].to(tl.int64) * stride_pd
            )
            if NEEDS_DH:
                if EVEN_D:
                    dh_acc += tl.load(DH_part_ptr + off, mask=n_mask[:, None], other=0.0)
                else:
                    dh_acc += tl.load(DH_part_ptr + off, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            if NEEDS_DQ or NEEDS_DC:
                if EVEN_D:
                    dq_acc += tl.load(DQ_part_ptr + off, mask=n_mask[:, None], other=0.0)
                else:
                    dq_acc += tl.load(DQ_part_ptr + off, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        scale = tl.load(SCALE_ptr)
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)

        w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        inv_prob_scale = 1.0 / PROB_SCALE

        if NEEDS_DH:
            dh_raw = dh_acc * inv_prob_scale * z_factor[:, None] - w_target.to(tl.float32)
            dh_out = tl.where(valid[:, None], dh_raw * scale, 0.0)
            dh_ptrs = (
                DH_ptr
                + n_offs[:, None].to(tl.int64) * stride_dhn
                + d_offs[None, :].to(tl.int64) * stride_dhd
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :])
        if NEEDS_DQ:
            dq_raw = c_det_v * (dq_acc * inv_prob_scale * z_factor[:, None]) - c_det_v * w2_target.to(tl.float32)
            dq_out = tl.where(valid[:, None], dq_raw * scale, 0.0)
            dq_ptrs = (
                DQ_ptr
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :])
        if NEEDS_DC:
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            dc_dense = tl.sum(q_tile.to(tl.float32) * (dq_acc * inv_prob_scale), axis=1) * z_factor
            dc_target = tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
            dc_n = tl.where(valid, (dc_dense - dc_target) * scale, 0.0)
            tl.atomic_add(DC_ptr, tl.sum(dc_n))

    # -----------------------------------------------------------------------
    # [C2] Fused per-token linear / Quad-RBF logprob (+ optional exact entropy)
    # kernels. Forward streams W (and rebuilds w2 on the fly from W +
    # W2Mean) with online base-2 m/l, storing natural per-token
    # logp = target_logit / T - lse2 * LN2 and (optionally) entropy. Backward
    # consumes arbitrary per-token upstream grad_logp / grad_entropy and
    # computes exact dH, dQ, dW, dB and d_c_det without materializing [N, V].
    # -----------------------------------------------------------------------

    @triton.jit
    def _fused_linear_logprob_fwd_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LOGP_ptr,
        ENT_ptr,
        LSE2_ptr,
        N,
        V,
        D,
        c_det,
        inv_temperature,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        ignore_index,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ENTROPY: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_QUAD:
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)
        q_i = tl.zeros([BLOCK_N], dtype=tl.float32)
        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            if USE_IEEE:
                logits = tl.dot(h_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(h_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(
                        q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = logits + quad_logits * c_det_v
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            s_tile = logits * inv_temperature
            u_tile = s_tile * LOG2E
            m_blk = tl.max(u_tile, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.where(
                m_new[:, None] == float("-inf"),
                0.0,
                tl.exp2(u_tile - m_new[:, None]),
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if HAS_ENTROPY:
                if EVEN_V:
                    q_i = q_i * alpha + tl.sum(tl.where(p > 0.0, p * s_tile, 0.0), axis=1)
                else:
                    v_mask = (v_start + v_init) < V
                    q_i = q_i * alpha + tl.sum(
                        tl.where((p > 0.0) & v_mask[None, :], p * s_tile, 0.0), axis=1
                    )
            m_i = m_new
            w_ptrs += w_step

        lse_2 = m_i + tl.log2(l_i)
        lse_nat = lse_2 * LN2
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        tlogit = tl.sum(h_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
        if HAS_QUAD:
            w2_target = (
                w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]
            ).to(w_target.dtype)
            tlogit = tlogit + c_det_v * tl.sum(
                q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
            )
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            tlogit = tlogit + b_target
        s_target = tlogit * inv_temperature
        safe_l = tl.where(valid, l_i, 1.0)
        inv_l = tl.where(valid & (l_i > 0.0), 1.0 / safe_l, 0.0)
        logp_i = tl.where(valid, s_target - lse_nat, 0.0)
        entropy_i = tl.where(valid, lse_nat - q_i * inv_l, 0.0)
        tl.store(LOGP_ptr + n_offs, logp_i, mask=n_mask)
        if HAS_ENTROPY:
            tl.store(ENT_ptr + n_offs, entropy_i, mask=n_mask)
        else:
            tl.store(ENT_ptr + n_offs, tl.zeros([BLOCK_N], dtype=tl.float32), mask=n_mask)
        tl.store(LSE2_ptr + n_offs, tl.where(valid, lse_2, float("inf")), mask=n_mask)

    @triton.jit
    def _fused_linear_logprob_dx_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        ENT_ptr,
        G_LOGPR_ptr,
        G_ENT_ptr,
        G_LSE2_ptr,
        DH_ptr,
        DQ_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        inv_temperature,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_dhn,
        stride_dhd,
        stride_dqn,
        stride_dqd,
        ignore_index,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_GRAD_ENT: tl.constexpr,
        HAS_GRAD_LSE2: tl.constexpr,
        USE_FP32_COEFF: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        NEEDS_DC: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        v_end = V * tl.max(valid.to(tl.int32), axis=0)
        g_lp = tl.load(G_LOGPR_ptr + n_offs, mask=n_mask, other=0.0)
        g_lp = tl.where(valid, g_lp, 0.0)
        if HAS_GRAD_ENT:
            g_ent = tl.load(G_ENT_ptr + n_offs, mask=n_mask, other=0.0)
            g_ent = tl.where(valid, g_ent, 0.0)
            ent = tl.load(ENT_ptr + n_offs, mask=n_mask, other=0.0)
        else:
            g_ent = tl.zeros([BLOCK_N], dtype=tl.float32)
            ent = tl.zeros([BLOCK_N], dtype=tl.float32)
        if HAS_GRAD_LSE2:
            g_lse2 = tl.load(G_LSE2_ptr + n_offs, mask=n_mask, other=0.0)
            g_lse2 = tl.where(valid, g_lse2, 0.0)
        else:
            g_lse2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))
        lse_nat = lse_2 * LN2

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_QUAD:
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dh_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, v_end, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            if USE_IEEE:
                logits = tl.dot(h_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(h_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(
                        q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                logits = logits + quad_logits * c_det_v
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))
            s_tile = logits * inv_temperature
            p = tl.exp2(s_tile * LOG2E - lse_2[:, None])
            lse_nat_safe = tl.where(valid, lse_nat, 0.0)
            if EVEN_V:
                logp_v = s_tile - lse_nat_safe[:, None]
            else:
                v_mask_ent = (v_start + v_init) < V
                logp_v = tl.where(v_mask_ent[None, :], s_tile - lse_nat_safe[:, None], 0.0)
            coeff = p * (
                -g_lp[:, None]
                - g_ent[:, None] * (logp_v + ent[:, None])
                + (g_lse2 / LN2)[:, None]
            ) * inv_temperature
            if USE_FP32_COEFF:
                coeff_cast = coeff
                w_dot = w_tile.to(tl.float32)
            else:
                coeff_cast = coeff.to(h_tile.dtype)
                w_dot = w_tile
            if NEEDS_DH:
                if USE_IEEE or USE_FP32_COEFF:
                    dh_acc = tl.dot(coeff_cast, w_dot, acc=dh_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dh_acc = tl.dot(coeff_cast, w_dot, acc=dh_acc, out_dtype=tl.float32)
            if HAS_QUAD and (NEEDS_DQ or NEEDS_DC):
                if USE_FP32_COEFF:
                    w2_dot = w2_tile.to(tl.float32)
                else:
                    w2_dot = w2_tile
                if USE_IEEE or USE_FP32_COEFF:
                    dq_acc = tl.dot(coeff_cast, w2_dot, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dq_acc = tl.dot(coeff_cast, w2_dot, acc=dq_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        w_target_f = w_target.to(tl.float32)
        t_coeff = g_lp * inv_temperature
        if NEEDS_DH:
            dh_raw = dh_acc + t_coeff[:, None] * w_target_f
            dh_out = tl.where(valid[:, None], dh_raw, 0.0)
            dh_ptrs = (
                DH_ptr
                + n_offs[:, None].to(tl.int64) * stride_dhn
                + d_offs[None, :].to(tl.int64) * stride_dhd
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dh_ptrs,
                    dh_out.to(DH_ptr.dtype.element_ty),
                    mask=n_mask[:, None] & d_mask[None, :],
                )
        if HAS_QUAD:
            w2_target = (
                w_target_f * w_target_f - w2_mean[None, :]
            ).to(w_target.dtype)
            w2_target_f = w2_target.to(tl.float32)
            dq_pre = dq_acc + t_coeff[:, None] * w2_target_f
            dq_pre_out = tl.where(valid[:, None], dq_pre, 0.0)
            if NEEDS_DQ:
                dq_out = c_det_v * dq_pre_out
                dq_ptrs = (
                    DQ_ptr
                    + n_offs[:, None].to(tl.int64) * stride_dqn
                    + d_offs[None, :].to(tl.int64) * stride_dqd
                )
                if EVEN_D:
                    tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None])
                else:
                    tl.store(
                        dq_ptrs,
                        dq_out.to(DQ_ptr.dtype.element_ty),
                        mask=n_mask[:, None] & d_mask[None, :],
                    )
            if NEEDS_DC:
                dc_n = tl.sum(q_tile.to(tl.float32) * dq_pre_out, axis=1)
                # Deterministic per-N-tile partial; host sums the [grid_n] vector
                # in fp32 order instead of a nondeterministic scalar atomic_add.
                tl.store(DC_ptr + pid_n, tl.sum(dc_n))

    @triton.jit
    def _fused_linear_logprob_dw_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2Mean_ptr,
        B_ptr,
        LSE2_ptr,
        ENT_ptr,
        G_LOGPR_ptr,
        G_ENT_ptr,
        G_LSE2_ptr,
        DW_ptr,
        DW2_ptr,
        DB_ptr,
        N,
        V,
        D,
        c_det,
        inv_temperature,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        stride_dw2v,
        stride_dw2d,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_GRAD_ENT: tl.constexpr,
        HAS_GRAD_LSE2: tl.constexpr,
        USE_FP32_COEFF: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        c_det_v = tl.load(c_det).to(tl.float32)

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D
        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            w_tile = tl.load(
                w_ptrs,
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_QUAD:
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)
        n_init = tl.arange(0, BLOCK_N)
        h_ptrs = (
            H_ptr
            + n_init[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        if HAS_QUAD:
            q_ptrs = (
                Q_ptr
                + n_init[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
        h_step = BLOCK_N * stride_hn
        q_step = BLOCK_N * stride_qn
        lse_ptrs = LSE2_ptr + n_init
        ent_ptrs = ENT_ptr + n_init
        glp_ptrs = G_LOGPR_ptr + n_init
        gent_ptrs = G_ENT_ptr + n_init
        glse2_ptrs = G_LSE2_ptr + n_init

        for n_start in range(0, N, BLOCK_N):
            if EVEN_N:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse_2 = tl.load(lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
            if tl.max((lse_2 < 1e30).to(tl.int32), axis=0) > 0:
                if EVEN_N and EVEN_D:
                    h_tile = tl.load(h_ptrs, eviction_policy="evict_last")
                elif EVEN_N:
                    h_tile = tl.load(h_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                elif EVEN_D:
                    h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    h_tile = tl.load(
                        h_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                if HAS_QUAD:
                    if EVEN_N and EVEN_D:
                        q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
                    elif EVEN_N:
                        q_tile = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                    elif EVEN_D:
                        q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    else:
                        q_tile = tl.load(
                            q_ptrs,
                            mask=n_mask[:, None] & d_mask[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                if EVEN_N:
                    g_lp = tl.load(glp_ptrs, eviction_policy="evict_last")
                    lse_2v = lse_2
                    if HAS_GRAD_ENT:
                        g_ent = tl.load(gent_ptrs, eviction_policy="evict_last")
                        ent = tl.load(ent_ptrs, eviction_policy="evict_last")
                    else:
                        g_ent = tl.zeros([BLOCK_N], dtype=tl.float32)
                        ent = tl.zeros([BLOCK_N], dtype=tl.float32)
                    if HAS_GRAD_LSE2:
                        g_lse2 = tl.load(glse2_ptrs, eviction_policy="evict_last")
                    else:
                        g_lse2 = tl.zeros([BLOCK_N], dtype=tl.float32)
                else:
                    g_lp = tl.load(glp_ptrs, mask=n_mask, other=0.0, eviction_policy="evict_last")
                    lse_2v = tl.load(lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
                    if HAS_GRAD_ENT:
                        g_ent = tl.load(gent_ptrs, mask=n_mask, other=0.0, eviction_policy="evict_last")
                        ent = tl.load(ent_ptrs, mask=n_mask, other=0.0, eviction_policy="evict_last")
                    else:
                        g_ent = tl.zeros([BLOCK_N], dtype=tl.float32)
                        ent = tl.zeros([BLOCK_N], dtype=tl.float32)
                    if HAS_GRAD_LSE2:
                        g_lse2 = tl.load(glse2_ptrs, mask=n_mask, other=0.0, eviction_policy="evict_last")
                    else:
                        g_lse2 = tl.zeros([BLOCK_N], dtype=tl.float32)
                valid_n = lse_2v < 1e30
                g_lp = tl.where(valid_n, g_lp, 0.0)
                g_ent = tl.where(valid_n, g_ent, 0.0)
                g_lse2 = tl.where(valid_n, g_lse2, 0.0)
                lse_nat = lse_2v * LN2
                lse_nat_safe = tl.where(valid_n, lse_nat, 0.0)
                if USE_IEEE:
                    logits = tl.dot(w_tile, tl.trans(h_tile), input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits = tl.dot(w_tile, tl.trans(h_tile), out_dtype=tl.float32)
                if HAS_QUAD:
                    if USE_IEEE:
                        quad = tl.dot(w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
                    else:
                        quad = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
                    logits = logits + quad * c_det_v
                if HAS_BIAS:
                    logits = logits + b_tile[:, None]
                s = logits * inv_temperature
                p = tl.exp2(s * LOG2E - lse_2v[None, :])
                logp_v = s - lse_nat_safe[None, :]
                coeff = p * (
                    -g_lp[None, :]
                    - g_ent[None, :] * (logp_v + ent[None, :])
                    + (g_lse2 / LN2)[None, :]
                ) * inv_temperature
                if USE_FP32_COEFF:
                    coeff_cast = coeff
                    h_dot = h_tile.to(tl.float32)
                    if HAS_QUAD:
                        q_dot = q_tile.to(tl.float32)
                    else:
                        q_dot = h_dot
                else:
                    coeff_cast = coeff.to(w_tile.dtype)
                    h_dot = h_tile
                    if HAS_QUAD:
                        q_dot = q_tile
                    else:
                        q_dot = h_tile
                if NEEDS_DB:
                    db_acc += tl.sum(coeff, axis=1)
                if NEEDS_DW:
                    if USE_IEEE or USE_FP32_COEFF:
                        dw_acc = tl.dot(coeff_cast, h_dot, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dw_acc = tl.dot(coeff_cast, h_dot, acc=dw_acc, out_dtype=tl.float32)
                if HAS_QUAD and (NEEDS_DW2 or NEEDS_DW):
                    if USE_IEEE or USE_FP32_COEFF:
                        dw2_acc = tl.dot(coeff_cast, q_dot, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dw2_acc = tl.dot(coeff_cast, q_dot, acc=dw2_acc, out_dtype=tl.float32)
            h_ptrs += h_step
            if HAS_QUAD:
                q_ptrs += q_step
            lse_ptrs += BLOCK_N
            ent_ptrs += BLOCK_N
            glp_ptrs += BLOCK_N
            gent_ptrs += BLOCK_N
            glse2_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_acc, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_acc, mask=v_mask[:, None] & d_mask[None, :])
        if HAS_QUAD and NEEDS_DW2:
            dw2_ptrs = (
                DW2_ptr
                + v_offs[:, None].to(tl.int64) * stride_dw2v
                + d_offs[None, :].to(tl.int64) * stride_dw2d
            )
            if EVEN_D:
                tl.store(dw2_ptrs, dw2_acc, mask=v_mask[:, None])
            else:
                tl.store(dw2_ptrs, dw2_acc, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc, mask=v_mask)



# ---------------------------------------------------------------------------
# Exact CPU / PyTorch reference implementations mirroring the Triton kernels
# ---------------------------------------------------------------------------


def _tiled_online_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton base-2 online-LSE forward algorithm."""
    N, _ = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    w_target = w_mm[safe_t]
    target_logit = (x_mm.float() * w_target.float()).sum(dim=-1)
    if b_f is not None:
        target_logit = target_logit + b_f[safe_t]

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        x_tile = x_mm[n0:n1].float()
        m_i = torch.full((n1 - n0,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((n1 - n0,), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            logits = x_tile @ w_tile.t()
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            logits_2 = logits * log2e
            m_block = logits_2.max(dim=-1).values
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_i - m_new))
            p = torch.exp2(logits_2 - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new
        lse_2[n0:n1] = m_i + torch.log2(l_i)

    lse_e = lse_2 * ln2
    loss_per_tok = torch.where(
        valid, lse_e - target_logit + float(z_loss_weight) * (lse_e * lse_e), torch.zeros_like(lse_2)
    )
    lse_2_store = torch.where(valid, lse_2, torch.full_like(lse_2, float("inf")))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2_store, denom


def _tiled_online_bwd_impl(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton decomposed zero-atomic backward algorithm."""
    N, D = x.shape
    V, _ = weight.shape
    device = x.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    if N == 0 or V == 0:
        gx = (
            torch.zeros_like(x, memory_format=torch.contiguous_format)
            if needs_dx
            else torch.empty((0,), dtype=x.dtype, device=device)
        )
        gw = (
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device)
        )
        gb = (
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (needs_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return gx, gw, gb

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    z_w = float(z_loss_weight)

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    scale = grad_output.float() / denom
    z_factor_all = torch.where(
        valid, 1.0 + 2.0 * z_w * (lse_2 * ln2), torch.zeros_like(lse_2)
    )

    if needs_dx:
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        w_target = w_mm[safe_t].float()
        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            x_tile = x_mm[n0:n1].float()
            lse_tile = lse_2[n0:n1]
            dx_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            for v0 in range(0, V, block_v):
                v1 = min(v0 + block_v, V)
                w_tile = w_mm[v0:v1].float()
                logits = x_tile @ w_tile.t()
                if b_f is not None:
                    logits = logits + b_f[v0:v1].unsqueeze(0)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(-1))
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                dx_acc = dx_acc + (probs_cast @ w_tile)
            dx_raw = dx_acc * (1.0 / prob_scale) * z_factor_all[n0:n1].unsqueeze(-1) - w_target[n0:n1]
            dx_out = torch.where(valid[n0:n1].unsqueeze(-1), dx_raw * scale, torch.zeros_like(dx_raw))
            dx[n0:n1] = dx_out.to(x.dtype)
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    want_db = bool(needs_db and bias is not None)
    if needs_dw or want_db:
        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                x_tile = x_mm[n0:n1].float()
                lse_tile = lse_2[n0:n1]
                logits = w_tile @ x_tile.t()
                if b_tile is not None:
                    logits = logits + b_tile.unsqueeze(-1)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(0))
                if z_w != 0.0:
                    probs = probs * z_factor_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + probs.sum(dim=-1)
                if dw_acc is not None:
                    probs_cast = (probs * prob_scale).to(mm_dtype).float()
                    dw_acc = dw_acc + (probs_cast @ x_tile)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * scale
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * scale

        neg_scale = -(scale * valid.to(torch.float32))
        if dw_fp32 is not None:
            dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
            dw = (
                dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
            ).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx, dw, db


def _tiled_dual_online_fwd_impl(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring single-pass dual-exit Triton forward."""
    loss1, lse1, denom = _tiled_online_fwd_impl(
        x1, weight, targets, ignore_index, z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v
    )
    loss2, lse2, _ = _tiled_online_fwd_impl(
        x2, weight, targets, ignore_index, z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v
    )
    return loss1, loss2, lse1, lse2, denom


def _tiled_dual_online_bwd_impl(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring single-pass dual-exit Triton backward."""
    N, D = x1.shape
    V, _ = weight.shape
    device = x1.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    if N == 0 or V == 0:
        return (
            torch.zeros_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((0,), dtype=x1.dtype, device=device),
            torch.zeros_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((0,), dtype=x2.dtype, device=device),
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (needs_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device),
        )

    dx1, _, _ = _tiled_online_bwd_impl(
        grad_loss1,
        x1,
        weight,
        targets,
        lse1,
        denom,
        ignore_index,
        needs_dx1,
        False,
        z_loss_weight=z_loss_weight,
        bias=bias,
        needs_db=False,
        block_n=block_n,
        block_v=block_v,
    )
    dx2, _, _ = _tiled_online_bwd_impl(
        grad_loss2,
        x2,
        weight,
        targets,
        lse2,
        denom,
        ignore_index,
        needs_dx2,
        False,
        z_loss_weight=z_loss_weight,
        bias=bias,
        needs_db=False,
        block_n=block_n,
        block_v=block_v,
    )

    want_db = bool(needs_db and bias is not None)
    if needs_dw or want_db:
        mm_dtype = _matmul_dtype(x1, weight)
        x1_mm = x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)
        x2_mm = x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_f = bias.float() if bias is not None else None
        t_long = targets if targets.dtype == torch.long else targets.long()

        log2e = 1.4426950408889634
        ln2 = 0.6931471805599453
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        z_w = float(z_loss_weight)
        valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
        safe_t = torch.where(valid, t_long, 0)
        zf1_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse1 * ln2), torch.zeros_like(lse1))
        zf2_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse2 * ln2), torch.zeros_like(lse2))

        scale1 = grad_loss1.float() / denom
        scale2 = grad_loss2.float() / denom
        max_s = torch.maximum(scale1.abs(), scale2.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r1 = scale1 / safe_max
        r2 = scale2 / safe_max

        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                x1_t = x1_mm[n0:n1].float()
                x2_t = x2_mm[n0:n1].float()
                logits1 = w_tile @ x1_t.t()
                logits2 = w_tile @ x2_t.t()
                if b_tile is not None:
                    logits1 = logits1 + b_tile.unsqueeze(-1)
                    logits2 = logits2 + b_tile.unsqueeze(-1)
                p1 = torch.exp2(logits1 * log2e - lse1[n0:n1].unsqueeze(0))
                p2 = torch.exp2(logits2 * log2e - lse2[n0:n1].unsqueeze(0))
                if z_w != 0.0:
                    p1 = p1 * zf1_all[n0:n1].unsqueeze(0)
                    p2 = p2 * zf2_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + (p1 * r1 + p2 * r2).sum(dim=-1)
                if dw_acc is not None:
                    p1_c = (p1 * (r1 * prob_scale)).to(mm_dtype).float()
                    p2_c = (p2 * (r2 * prob_scale)).to(mm_dtype).float()
                    dw_acc = dw_acc + (p1_c @ x1_t) + (p2_c @ x2_t)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * safe_max
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * safe_max

        vf = valid.to(torch.float32)
        if dw_fp32 is not None:
            combined_neg = -(scale1 * x1_mm.float() + scale2 * x2_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            dw = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale1 + scale2) * vf))
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx1, dx2, dw, db


# ---------------------------------------------------------------------------
# Dual-exit Signed Hermite-2 Quad-RBF: exact CPU/PyTorch reference + custom_ops
# ---------------------------------------------------------------------------


def _tiled_dual_quad_online_fwd_impl(
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the dual-exit quad-RBF Triton forward."""
    loss_a, lse_a, denom = _tiled_quad_online_fwd_impl(
        h_a, q_a, weight, weight_h2, c_det, targets, ignore_index,
        z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v,
    )
    loss_b, lse_b, _ = _tiled_quad_online_fwd_impl(
        h_b, q_b, weight, weight_h2, c_det, targets, ignore_index,
        z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v,
    )
    return loss_a, loss_b, lse_a, lse_b, denom


def _tiled_dual_quad_online_bwd_impl(
    grad_loss_a: torch.Tensor,
    grad_loss_b: torch.Tensor,
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_a: torch.Tensor,
    lse_b: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh_a: bool,
    needs_dq_a: bool,
    needs_dh_b: bool,
    needs_dq_b: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for the dual-exit quad-RBF backward.

    dX/dQ/dC are per-exit (delegated to the single-exit reference); dW/dW2/dB combine
    both exits with the same ratio-of-scales scheme as the Triton dual dw kernel so the
    fp32 accumulation order mirrors the fused kernel.
    """
    N, D = h_a.shape
    V, _ = weight.shape
    device = h_a.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        return (
            torch.zeros_like(h_a) if needs_dh_a else torch.empty((0,), dtype=h_a.dtype, device=device),
            torch.zeros_like(q_a) if needs_dq_a else torch.empty((0,), dtype=q_a.dtype, device=device),
            torch.zeros_like(h_b) if needs_dh_b else torch.empty((0,), dtype=h_b.dtype, device=device),
            torch.zeros_like(q_b) if needs_dq_b else torch.empty((0,), dtype=q_b.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(weight_h2) if needs_dw2 else torch.empty((0,), dtype=weight_h2.dtype, device=device),
            torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device),
            torch.zeros_like(bias) if (want_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
        )

    # Per-exit dH/dQ (and the per-exit piece of dC) via the single-exit reference.
    g_ha, g_qa, _, _, g_ca, _ = _tiled_quad_online_bwd_impl(
        grad_loss_a, h_a, q_a, weight, weight_h2, c_det, targets, lse_a, denom,
        ignore_index, needs_dh_a, needs_dq_a, False, False, needs_dc,
        z_loss_weight=float(z_loss_weight), bias=bias, needs_db=False,
        block_n=block_n, block_v=block_v,
    )
    g_hb, g_qb, _, _, g_cb, _ = _tiled_quad_online_bwd_impl(
        grad_loss_b, h_b, q_b, weight, weight_h2, c_det, targets, lse_b, denom,
        ignore_index, needs_dh_b, needs_dq_b, False, False, needs_dc,
        z_loss_weight=float(z_loss_weight), bias=bias, needs_db=False,
        block_n=block_n, block_v=block_v,
    )
    if needs_dc:
        g_c = (g_ca.float() + g_cb.float()).to(c_dtype).reshape(c_det.shape).contiguous()
    else:
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        mm_dtype = _matmul_dtype(h_a, weight)
        ha_mm = h_a if h_a.dtype == mm_dtype else h_a.to(mm_dtype)
        qa_mm = q_a if q_a.dtype == mm_dtype else q_a.to(mm_dtype)
        hb_mm = h_b if h_b.dtype == mm_dtype else h_b.to(mm_dtype)
        qb_mm = q_b if q_b.dtype == mm_dtype else q_b.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
        b_f = bias.float() if bias is not None else None
        c_f = float(c_det.float())
        t_long = targets if targets.dtype == torch.long else targets.long()

        log2e = 1.4426950408889634
        ln2 = 0.6931471805599453
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        z_w = float(z_loss_weight)

        valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
        safe_t = torch.where(valid, t_long, 0)
        vf = valid.to(torch.float32)
        zfa_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse_a * ln2), torch.zeros_like(lse_a))
        zfb_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse_b * ln2), torch.zeros_like(lse_b))

        scale_a = grad_loss_a.float() / denom
        scale_b = grad_loss_b.float() / denom
        max_s = torch.maximum(scale_a.abs(), scale_b.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r_a = scale_a / safe_max
        r_b = scale_b / safe_max

        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        dw2_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw2 else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            dw2_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw2 else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                ha_t = ha_mm[n0:n1].float()
                qa_t = qa_mm[n0:n1].float()
                hb_t = hb_mm[n0:n1].float()
                qb_t = qb_mm[n0:n1].float()
                logits_a = w_tile @ ha_t.t() + c_f * (w2_tile @ qa_t.t())
                logits_b = w_tile @ hb_t.t() + c_f * (w2_tile @ qb_t.t())
                if b_tile is not None:
                    logits_a = logits_a + b_tile.unsqueeze(-1)
                    logits_b = logits_b + b_tile.unsqueeze(-1)
                pa = torch.exp2(logits_a * log2e - lse_a[n0:n1].unsqueeze(0))
                pb = torch.exp2(logits_b * log2e - lse_b[n0:n1].unsqueeze(0))
                if z_w != 0.0:
                    pa = pa * zfa_all[n0:n1].unsqueeze(0)
                    pb = pb * zfb_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + (pa * r_a + pb * r_b).sum(dim=-1)
                if dw_acc is not None:
                    pa_c = (pa * (r_a * prob_scale)).to(mm_dtype).float()
                    pb_c = (pb * (r_b * prob_scale)).to(mm_dtype).float()
                    dw_acc = dw_acc + (pa_c @ ha_t) + (pb_c @ hb_t)
                if dw2_acc is not None:
                    pa2_c = (pa * (c_f * r_a * prob_scale)).to(mm_dtype).float()
                    pb2_c = (pb * (c_f * r_b * prob_scale)).to(mm_dtype).float()
                    dw2_acc = dw2_acc + (pa2_c @ qa_t) + (pb2_c @ qb_t)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * safe_max
            if dw2_fp32 is not None and dw2_acc is not None:
                dw2_fp32[v0:v1] = (dw2_acc * (1.0 / prob_scale)) * safe_max
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * safe_max

        if dw_fp32 is not None:
            combined_neg = -(scale_a * ha_mm.float() + scale_b * hb_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if dw2_fp32 is not None:
            c_f = float(c_det.float())
            combined_neg2 = -(scale_a * qa_mm.float() + scale_b * qb_mm.float()) * (vf * c_f).unsqueeze(-1)
            dw2_fp32.index_add_(0, safe_t, combined_neg2)
            g_w2 = (
                dw2_fp32 if weight_h2.dtype == torch.float32 else dw2_fp32.to(weight_h2.dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale_a + scale_b) * vf))
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_ha, g_qa, g_hb, g_qb, g_w, g_w2, g_c, g_b


@torch.library.custom_op("looped_engram::triton_dual_quad_rbf_ce_fwd", mutates_args=())
def _triton_dual_quad_rbf_ce_fwd_op(
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    for name, t in (("h_a", h_a), ("q_a", q_a), ("h_b", h_b), ("q_b", q_b), ("weight", weight)):
        if t.ndim != 2:
            raise ValueError(f"Expected 2D {name}, got {tuple(t.shape)}")
    if weight_h2 is not None and weight_h2.ndim != 2:
        raise ValueError(f"Expected 2D weight_h2, got {tuple(weight_h2.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"Expected 1D targets, got {tuple(targets.shape)}")
    if h_a.shape != q_a.shape or h_b.shape != q_b.shape or h_a.shape != h_b.shape:
        raise ValueError(
            f"Shape mismatch: h_a {tuple(h_a.shape)} q_a {tuple(q_a.shape)} "
            f"h_b {tuple(h_b.shape)} q_b {tuple(q_b.shape)}"
        )
    if h_a.shape[1] != weight.shape[1] or (weight_h2 is not None and weight.shape != weight_h2.shape):
        raise ValueError("Embedding dim mismatch between h/q and weight/weight_h2")
    if targets.shape[0] != h_a.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs h_a.shape[0]={h_a.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = h_a.device
    same_cuda = (
        h_a.is_cuda
        and q_a.device == device
        and h_b.device == device
        and q_b.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and c_det.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        # CPU fallback materializes w2 locally (graph-free inside the op).
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q_a.dtype)
        loss_a, loss_b, lse_a, lse_b, denom = _tiled_dual_quad_online_fwd_impl(
            h_a, q_a, h_b, q_b, weight, weight_h2, c_det, targets, ignore_index,
            z_loss_weight=float(z_loss_weight), bias=bias,
        )
        return loss_a, loss_b, lse_a, lse_b, denom, torch.zeros((weight.shape[1],), dtype=torch.float32, device=device)

    N, D = h_a.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        inf_lse = torch.full((N,), float("inf"), dtype=torch.float32, device=device)
        return (
            zero, zero.clone(), inf_lse, inf_lse.clone(),
            torch.ones((), dtype=torch.float32, device=device),
            torch.zeros((D,), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(h_a, weight)
    ha_mm = (h_a if h_a.dtype == mm_dtype else h_a.to(mm_dtype)).contiguous()
    qa_mm = (q_a if q_a.dtype == mm_dtype else q_a.to(mm_dtype)).contiguous()
    hb_mm = (h_b if h_b.dtype == mm_dtype else h_b.to(mm_dtype)).contiguous()
    qb_mm = (q_b if q_b.dtype == mm_dtype else q_b.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_DUAL_FWD_DX_CONFIGS, "BLOCK_V"))

    lse_a = torch.empty((N,), dtype=torch.float32, device=device)
    lse_b = torch.empty((N,), dtype=torch.float32, device=device)
    loss_a_tok = torch.empty((N,), dtype=torch.float32, device=device)
    loss_b_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _dual_quad_rbf_ce_fwd_kernel[grid](
        ha_mm, qa_mm, hb_mm, qb_mm, w_mm, w2_mean, b_arg, t_c,
        lse_a, lse_b, loss_a_tok, loss_b_tok,
        N, V, D,
        c_det_c,
        ha_mm.stride(0), ha_mm.stride(1),
        qa_mm.stride(0), qa_mm.stride(1),
        hb_mm.stride(0), hb_mm.stride(1),
        qb_mm.stride(0), qb_mm.stride(1),
        w_mm.stride(0), w_mm.stride(1),
        ignore_index,
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss_a = loss_a_tok.sum() / denom
    loss_b = loss_b_tok.sum() / denom
    # w2_mean is returned so the autograd wrapper can save it for the backward pass
    # (avoids recomputing the [V, D] square+mean reduction in backward).
    return loss_a, loss_b, lse_a, lse_b, denom, w2_mean


@_triton_dual_quad_rbf_ce_fwd_op.register_fake
def _triton_dual_quad_rbf_ce_fwd_fake(
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = h_a.shape[0]
    dev = h_a.device
    return (
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((weight.shape[1],), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("looped_engram::triton_dual_quad_rbf_ce_bwd", mutates_args=())
def _triton_dual_quad_rbf_ce_bwd_op(
    grad_loss_a: torch.Tensor,
    grad_loss_b: torch.Tensor,
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_a: torch.Tensor,
    lse_b: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh_a: bool,
    needs_dq_a: bool,
    needs_dh_b: bool,
    needs_dq_b: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = h_a.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q_a.dtype
    same_cuda = (
        h_a.is_cuda
        and q_a.device == device
        and h_b.device == device
        and q_b.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and targets.device == device
        and lse_a.device == device
        and lse_b.device == device
        and denom.device == device
        and grad_loss_a.device == device
        and grad_loss_b.device == device
        and (bias is None or bias.device == device)
    )
    want_db = bool(needs_db and bias is not None)

    if (not has_triton_ce()) or (not same_cuda):
        # CPU fallback materializes w2 locally (graph-free inside the op) and folds
        # g_w2 into g_w when fuse_dw2_chain is requested so returned shapes match fake.
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q_a.dtype)
        g_ha, g_qa, g_hb, g_qb, g_w, g_w2, g_c, g_b = _tiled_dual_quad_online_bwd_impl(
            grad_loss_a, grad_loss_b, h_a, q_a, h_b, q_b, weight, weight_h2, c_det,
            targets, lse_a, lse_b, denom, ignore_index,
            needs_dh_a, needs_dq_a, needs_dh_b, needs_dq_b,
            needs_dw, (needs_dw2 or fuse_dw2_chain), needs_dc,
            z_loss_weight=float(z_loss_weight), bias=bias, needs_db=want_db,
        )
        if fuse_dw2_chain and needs_dw and not needs_dw2 and g_w2.numel() > 0:
            w_f = weight.float()
            g_w2_f = g_w2.float()
            colsum = g_w2_f.sum(dim=0, keepdim=True)
            g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / float(weight.shape[0])) * w_f * colsum).to(weight.dtype)
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        return g_ha, g_qa, g_hb, g_qb, g_w, g_w2, g_c, g_b

    N, D = h_a.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        return (
            torch.zeros_like(h_a) if needs_dh_a else torch.empty((0,), dtype=h_a.dtype, device=device),
            torch.zeros_like(q_a) if needs_dq_a else torch.empty((0,), dtype=q_a.dtype, device=device),
            torch.zeros_like(h_b) if needs_dh_b else torch.empty((0,), dtype=h_b.dtype, device=device),
            torch.zeros_like(q_b) if needs_dq_b else torch.empty((0,), dtype=q_b.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            (
                torch.zeros((V, D), dtype=w2_dtype, device=device)
                if needs_dw2 else torch.empty((0,), dtype=w2_dtype, device=device)
            ),
            torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device),
            torch.zeros_like(bias) if (want_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(h_a, weight)
    ha_mm = (h_a if h_a.dtype == mm_dtype else h_a.to(mm_dtype)).contiguous()
    qa_mm = (q_a if q_a.dtype == mm_dtype else q_a.to(mm_dtype)).contiguous()
    hb_mm = (h_b if h_b.dtype == mm_dtype else h_b.to(mm_dtype)).contiguous()
    qb_mm = (q_b if q_b.dtype == mm_dtype else q_b.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    if w2_mean is None:
        w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_a_c = lse_a.contiguous()
    lse_b_c = lse_b.contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_DUAL_FWD_DX_CONFIGS, "BLOCK_V"))
    even_n = _even_divisible(N, _config_axis_values(_DUAL_DW_CONFIGS, "BLOCK_N"))
    z_w = float(z_loss_weight)

    scale_a_buf = (grad_loss_a.float() / denom).reshape(1).contiguous()
    scale_b_buf = (grad_loss_b.float() / denom).reshape(1).contiguous()

    need_da = needs_dh_a or needs_dq_a or needs_dc
    need_db_x = needs_dh_b or needs_dq_b or needs_dc
    if need_da or need_db_x:
        # Always allocate fresh output buffers: the kernel's NEEDS_DHA/DQA/DHB/DQB
        # guards make aliasing an output onto an input unnecessary, and aliasing was
        # a silent in-place clobber of ha_mm/qa_mm/hb_mm/qb_mm that the dw pass and
        # the target-term index_add_ still read afterwards.
        dha = torch.empty_like(h_a, memory_format=torch.contiguous_format)
        dqa = torch.empty_like(q_a, memory_format=torch.contiguous_format)
        dhb = torch.empty_like(h_b, memory_format=torch.contiguous_format)
        dqb = torch.empty_like(q_b, memory_format=torch.contiguous_format)
        dc_buf = torch.zeros((), dtype=torch.float32, device=device)
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _dual_quad_rbf_ce_dx_kernel[grid_n](
            ha_mm, qa_mm, hb_mm, qb_mm, w_mm, w2_mean, b_arg, t_c,
            lse_a_c, lse_b_c, scale_a_buf, scale_b_buf,
            dha, dqa, dhb, dqb, dc_buf,
            N, V, D,
            c_det_c,
            ha_mm.stride(0), ha_mm.stride(1),
            qa_mm.stride(0), qa_mm.stride(1),
            hb_mm.stride(0), hb_mm.stride(1),
            qb_mm.stride(0), qb_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            dha.stride(0), dha.stride(1),
            dqa.stride(0), dqa.stride(1),
            dhb.stride(0), dhb.stride(1),
            dqb.stride(0), dqb.stride(1),
            ignore_index,
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            COMPUTE_DA=need_da,
            COMPUTE_DB=need_db_x,
            NEEDS_DHA=needs_dh_a,
            NEEDS_DQA=needs_dq_a,
            NEEDS_DHB=needs_dh_b,
            NEEDS_DQB=needs_dq_b,
            NEEDS_DC=needs_dc,
        )
        g_ha = dha if needs_dh_a else torch.empty((0,), dtype=h_a.dtype, device=device)
        g_qa = dqa if needs_dq_a else torch.empty((0,), dtype=q_a.dtype, device=device)
        g_hb = dhb if needs_dh_b else torch.empty((0,), dtype=h_b.dtype, device=device)
        g_qb = dqb if needs_dq_b else torch.empty((0,), dtype=q_b.dtype, device=device)
        g_c = (
            dc_buf.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_ha = torch.empty((0,), dtype=h_a.dtype, device=device)
        g_qa = torch.empty((0,), dtype=q_a.dtype, device=device)
        g_hb = torch.empty((0,), dtype=h_b.dtype, device=device)
        g_qb = torch.empty((0,), dtype=q_b.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        max_s = torch.maximum(scale_a_buf.abs(), scale_b_buf.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r_a_buf = (scale_a_buf / safe_max).contiguous()
        r_b_buf = (scale_b_buf / safe_max).contiguous()
        safe_max = safe_max.contiguous()

        # Fused DW2 chain rule (see the single-exit op for the derivation):
        # the kernel folds 2*w*g_w2_dense - (2*w/V)*colsum into dw_out and the host
        # merges both exits' one-hot target terms plus their chain rule into the
        # single dw_fp32.index_add_. No [V, D] dw2_fp32 on the fused path.
        do_fuse = bool(fuse_dw2_chain and needs_dw and not needs_dw2)
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        dw2_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if (needs_dw2 and not do_fuse) else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db else torch.empty((1,), dtype=torch.float32, device=device)
        )
        scale_a = scale_a_buf.reshape(())
        scale_b = scale_b_buf.reshape(())
        if do_fuse:
            # Analytic [D] colsum of the full g_W2 summed over both exits:
            #   colsum[d] = c_det * 2*z_w*ln2 * sum_{n valid} (
            #       scale_a * lse_a_2[n] * q_a[n, d] + scale_b * lse_b_2[n] * q_b[n, d])
            valid_mask0 = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            if z_w != 0.0:
                ln2 = 0.6931471805599453
                lse_a_m = torch.where(valid_mask0, lse_a_c, torch.zeros_like(lse_a_c))
                lse_b_m = torch.where(valid_mask0, lse_b_c, torch.zeros_like(lse_b_c))
                colsum = (
                    c_det_c
                    * (2.0 * z_w * ln2)
                    * (
                        (qa_mm.float() * (scale_a * lse_a_m).unsqueeze(-1)).sum(dim=0)
                        + (qb_mm.float() * (scale_b * lse_b_m).unsqueeze(-1)).sum(dim=0)
                    )
                ).contiguous()
            else:
                colsum = torch.zeros((D,), dtype=torch.float32, device=device)
        else:
            colsum = torch.empty((1,), dtype=torch.float32, device=device)
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _dual_quad_rbf_ce_dw_kernel[grid_v](
            ha_mm, qa_mm, hb_mm, qb_mm, w_mm, w2_mean, b_arg,
            lse_a_c, lse_b_c, r_a_buf, r_b_buf, safe_max,
            dw_fp32, dw2_fp32, db_fp32, colsum,
            N, V, D,
            c_det_c,
            ha_mm.stride(0), ha_mm.stride(1),
            qa_mm.stride(0), qa_mm.stride(1),
            hb_mm.stride(0), hb_mm.stride(1),
            qb_mm.stride(0), qb_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            dw_fp32.stride(0), dw_fp32.stride(1),
            dw2_fp32.stride(0), dw2_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DW2=(needs_dw2 and not do_fuse),
            NEEDS_DB=want_db,
            FUSE_DW2=do_fuse,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        vf = valid_mask.to(torch.float32)
        if needs_dw:
            if do_fuse:
                # Merged target term over both exits:
                #   dw_target + 2*w[t_n]*g_w2_target[t_n]
                #   = -((s_a*ha + s_b*hb) + 2*c_det*w[t_n]*(s_a*qa + s_b*qb)) * vf
                w_t = w_mm[safe_t].float()
                combined_neg = -(
                    (scale_a * ha_mm.float() + scale_b * hb_mm.float())
                    + 2.0 * c_det_c * w_t * (scale_a * qa_mm.float() + scale_b * qb_mm.float())
                ) * vf.unsqueeze(-1)
            else:
                combined_neg = -(scale_a * ha_mm.float() + scale_b * hb_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if needs_dw2 and not do_fuse:
            # c_det_c is the resident 0-d GPU tensor; multiply on device (zero host
            # syncs, CUDA-graph safe) instead of float(c_det.float()).
            combined_neg2 = -(scale_a * qa_mm.float() + scale_b * qb_mm.float()) * (vf * c_det_c).unsqueeze(-1)
            dw2_fp32.index_add_(0, safe_t, combined_neg2)
            g_w2 = (
                dw2_fp32 if w2_dtype == torch.float32 else dw2_fp32.to(w2_dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale_a + scale_b) * vf))
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_ha, g_qa, g_hb, g_qb, g_w, g_w2, g_c, g_b


@_triton_dual_quad_rbf_ce_bwd_op.register_fake
def _triton_dual_quad_rbf_ce_bwd_fake(
    grad_loss_a: torch.Tensor,
    grad_loss_b: torch.Tensor,
    h_a: torch.Tensor,
    q_a: torch.Tensor,
    h_b: torch.Tensor,
    q_b: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_a: torch.Tensor,
    lse_b: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh_a: bool,
    needs_dq_a: bool,
    needs_dh_b: bool,
    needs_dq_b: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = h_a.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q_a.dtype
    w2_shape = tuple(weight_h2.shape) if weight_h2 is not None else tuple(weight.shape)
    return (
        torch.empty_like(h_a) if needs_dh_a else torch.empty((0,), dtype=h_a.dtype, device=dev),
        torch.empty_like(q_a) if needs_dq_a else torch.empty((0,), dtype=q_a.dtype, device=dev),
        torch.empty_like(h_b) if needs_dh_b else torch.empty((0,), dtype=h_b.dtype, device=dev),
        torch.empty_like(q_b) if needs_dq_b else torch.empty((0,), dtype=q_b.dtype, device=dev),
        torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=dev),
        torch.empty(w2_shape, dtype=w2_dtype, device=dev) if needs_dw2 else torch.empty((0,), dtype=w2_dtype, device=dev),
        torch.empty_like(c_det) if needs_dc else torch.empty((0,), dtype=c_det.dtype, device=dev),
        torch.empty_like(bias) if (needs_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=dev),
    )


def _dual_quad_setup_context(ctx, inputs, output):
    h_a, q_a, h_b, q_b, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias = inputs
    _, _, lse_a, lse_b, denom, w2_mean = output
    ctx.save_for_backward(h_a, q_a, h_b, q_b, weight, weight_h2, c_det, targets, lse_a, lse_b, denom, bias, w2_mean)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _dual_quad_backward(ctx, grad_loss_a, grad_loss_b, _g_lse_a, _g_lse_b, _g_denom, _g_w2m):
    h_a, q_a, h_b, q_b, weight, weight_h2, c_det, targets, lse_a, lse_b, denom, bias, w2_mean = ctx.saved_tensors
    needs_dh_a = bool(ctx.needs_input_grad[0])
    needs_dq_a = bool(ctx.needs_input_grad[1])
    needs_dh_b = bool(ctx.needs_input_grad[2])
    needs_dq_b = bool(ctx.needs_input_grad[3])
    needs_dw = bool(ctx.needs_input_grad[4])
    needs_dw2 = bool(ctx.needs_input_grad[5])
    needs_dc = bool(ctx.needs_input_grad[6])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 10) and bool(ctx.needs_input_grad[10])
    if (grad_loss_a is None and grad_loss_b is None) or not (
        needs_dh_a or needs_dq_a or needs_dh_b or needs_dq_b or needs_dw or needs_dw2 or needs_dc or needs_db
    ):
        return (None,) * 11
    # weight_h2 is always f(weight) = w^2 - mean(w^2) in this codebase, so dL/dw must
    # include the chain-rule term through w2. Force the bwd op to compute g_w2 even
    # when weight_h2 was passed detached, then fold it into g_w and discard it.
    h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
    need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2
    # The in-kernel fused chain rule is only formula-identical to the wrapper fold
    # when the kernel's cast w tile equals weight.float(); otherwise keep the
    # materialized-g_w2 path so the fold uses the master weights exactly as before.
    mm_dtype = _matmul_dtype(h_a, weight)
    fuse_ok = _quad_ce_dw2_fuse_enabled(need_w2_for_chain, weight.dtype, mm_dtype)
    g_a = grad_loss_a if grad_loss_a is not None else torch.zeros((), dtype=torch.float32, device=h_a.device)
    g_b = grad_loss_b if grad_loss_b is not None else torch.zeros((), dtype=torch.float32, device=h_a.device)
    g_ha, g_qa, g_hb, g_qb, g_w, g_w2, g_c, g_b_out = _triton_dual_quad_rbf_ce_bwd_op(
        g_a, g_b, h_a, q_a, h_b, q_b, weight, weight_h2, c_det, targets, lse_a, lse_b, denom,
        ctx.ignore_index,
        needs_dh_a, needs_dq_a, needs_dh_b, needs_dq_b,
        needs_dw, (needs_dw2 or (need_w2_for_chain and not fuse_ok)), needs_dc,
        ctx.z_loss_weight, bias, needs_db,
        w2_mean if (w2_mean is not None and w2_mean.numel() > 0) else None,
        fuse_ok,
    )
    if need_w2_for_chain and g_w is not None and g_w2 is not None and g_w2.numel() > 0:
        w_f = weight.float()
        V = weight.shape[0]
        g_w2_f = g_w2.float()
        colsum = g_w2_f.sum(dim=0, keepdim=True)
        g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / V) * w_f * colsum).to(weight.dtype)
        g_w2 = None
    return (
        g_ha if needs_dh_a else None,
        g_qa if needs_dq_a else None,
        g_hb if needs_dh_b else None,
        g_qb if needs_dq_b else None,
        g_w if needs_dw else None,
        g_w2 if needs_dw2 else None,
        g_c if needs_dc else None,
        None,
        None,
        None,
        g_b_out if needs_db else None,
    )


_triton_dual_quad_rbf_ce_fwd_op.register_autograd(_dual_quad_backward, setup_context=_dual_quad_setup_context)


def triton_quad_rbf_dual_cross_entropy(
    hidden_emb_a: torch.Tensor,
    quad_emb_a: torch.Tensor,
    hidden_emb_b: torch.Tensor,
    quad_emb_b: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass dual-exit fused Signed Hermite-2 Quad-RBF + CE streaming `weight` ONCE.

    Returns (loss_a, loss_b) matching two independent calls to
    `triton_quad_rbf_cross_entropy`, while streaming the [V, D] vocab weight matrix
    once per forward/dX/dW pass for the pair (w2 is rebuilt in registers from W and
    the tiny [D] column-mean vector, so no [V, D] W2 tensor ever crosses HBM).
    Registered as torch.library.custom_op so it traces cleanly through torch.compile.
    Falls back to the exact tiled PyTorch reference on CPU or when Triton is unavailable.
    """
    h_a = hidden_emb_a.reshape(-1, hidden_emb_a.shape[-1])
    q_a = quad_emb_a.reshape(-1, quad_emb_a.shape[-1])
    h_b = hidden_emb_b.reshape(-1, hidden_emb_b.shape[-1])
    q_b = quad_emb_b.reshape(-1, quad_emb_b.shape[-1])
    t = targets.reshape(-1)
    # weight_h2 stays None when not provided: the fused ops rebuild w2 on the fly
    # from the streamed W tiles plus the tiny [D] w2_mean vector, so no [V, D]
    # tensor (and no [V, D] autograd graph) is ever materialized.
    if c_det is None:
        raise ValueError(
            "triton_quad_rbf_dual_cross_entropy requires c_det"
        )
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h_a.device)
    loss_a, loss_b, _, _, _, _ = _triton_dual_quad_rbf_ce_fwd_op(
        h_a, q_a, h_b, q_b, weight, weight_h2, c_det, t,
        int(ignore_index), float(z_loss_weight), bias,
    )
    return loss_a, loss_b


# ---------------------------------------------------------------------------
# Single-exit custom_op registration
# ---------------------------------------------------------------------------


@torch.library.custom_op("looped_engram::triton_linear_ce_fwd", mutates_args=())
def _triton_linear_ce_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    if x.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D x/weight and 1D targets, got {tuple(x.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"Embedding dim mismatch: x.shape[1]={x.shape[1]} vs weight.shape[1]={weight.shape[1]}")
    if targets.shape[0] != x.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs x.shape[0]={x.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = x.device
    same_cuda = (
        x.is_cuda
        and weight.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_online_fwd_impl(
            x, weight, targets, ignore_index, z_loss_weight=float(z_loss_weight), bias=bias
        )

    N, D = x.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_FWD_DX_CONFIGS, "BLOCK_V"))

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss_per_tok = torch.empty((N,), dtype=torch.float32, device=device)

    try:
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        num_sms = 188
    split_v = _choose_split_v(N, V, num_sms=num_sms)

    if split_v > 1:
        v_chunk = ((V + split_v - 1) // split_v + 127) // 128 * 128
        m_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
        l_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
        tlogit = torch.empty((N,), dtype=torch.float32, device=device)
        grid_2d = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_v)
        _linear_ce_fwd_splitv_kernel[grid_2d](
            x_mm,
            w_mm,
            b_arg,
            t_c,
            m_part,
            l_part,
            tlogit,
            N,
            V,
            D,
            v_chunk,
            x_mm.stride(0),
            x_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            m_part.stride(0),
            ignore_index,
            N_BUCKET=n_bucket,
            SPLIT_V=split_v,
            D_PAD=d_pad,
            EVEN_D=even_d,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
        )
        merge_bn = 256
        _ce_fwd_splitv_merge_kernel[(triton.cdiv(N, merge_bn),)](
            m_part,
            l_part,
            tlogit,
            t_c,
            lse_2,
            loss_per_tok,
            N,
            V,
            m_part.stride(0),
            ignore_index,
            float(z_loss_weight),
            SPLIT_V=split_v,
            BLOCK_N=merge_bn,
        )
    else:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _linear_ce_fwd_kernel[grid](
            x_mm,
            w_mm,
            b_arg,
            t_c,
            lse_2,
            loss_per_tok,
            N,
            V,
            D,
            x_mm.stride(0),
            x_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            ignore_index,
            float(z_loss_weight),
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
        )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2, denom


@_triton_linear_ce_fwd_op.register_fake
def _triton_linear_ce_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x.shape[0]
    loss = torch.empty((), dtype=torch.float32, device=x.device)
    lse_2 = torch.empty((N,), dtype=torch.float32, device=x.device)
    denom = torch.empty((), dtype=torch.float32, device=x.device)
    return loss, lse_2, denom


@torch.library.custom_op("looped_engram::triton_linear_ce_bwd", mutates_args=())
def _triton_linear_ce_bwd_op(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = x.device
    same_cuda = (
        x.is_cuda
        and weight.device == device
        and targets.device == device
        and lse_2.device == device
        and denom.device == device
        and grad_output.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_online_bwd_impl(
            grad_output,
            x,
            weight,
            targets,
            lse_2,
            denom,
            ignore_index,
            needs_dx,
            needs_dw,
            z_loss_weight=float(z_loss_weight),
            bias=bias,
            needs_db=bool(needs_db),
        )

    N, D = x.shape
    V, _ = weight.shape
    b_dtype = bias.dtype if bias is not None else weight.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        gx = (
            torch.zeros_like(x, memory_format=torch.contiguous_format)
            if needs_dx
            else torch.empty((0,), dtype=x.dtype, device=device)
        )
        gw = (
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device)
        )
        gb = (
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return gx, gw, gb

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_c = lse_2.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_FWD_DX_CONFIGS, "BLOCK_V"))
    even_n = _even_divisible(N, _config_axis_values(_DW_CONFIGS, "BLOCK_N"))
    z_w = float(z_loss_weight)

    # Keep scale on GPU as a 1-element fp32 tensor (zero CPU-GPU sync).
    scale_buf = (grad_output.float() / denom).reshape(1).contiguous()

    if needs_dx:
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        try:
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            num_sms = 188
        split_v = _choose_split_v(N, V, num_sms=num_sms)
        if split_v > 1:
            v_chunk = ((V + split_v - 1) // split_v + 127) // 128 * 128
            dx_part = torch.empty((split_v, N, D), dtype=torch.float32, device=device)
            grid_2d = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_v)
            _linear_ce_dx_splitv_kernel[grid_2d](
                x_mm,
                w_mm,
                b_arg,
                lse_c,
                dx_part,
                N,
                V,
                D,
                v_chunk,
                x_mm.stride(0),
                x_mm.stride(1),
                w_mm.stride(0),
                w_mm.stride(1),
                dx_part.stride(0),
                dx_part.stride(1),
                dx_part.stride(2),
                N_BUCKET=n_bucket,
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                HAS_BIAS=has_bias,
            )
            merge_bn = 128
            _ce_dx_splitv_merge_kernel[(triton.cdiv(N, merge_bn),)](
                dx_part,
                w_mm,
                t_c,
                lse_c,
                scale_buf,
                dx,
                N,
                V,
                D,
                dx_part.stride(0),
                dx_part.stride(1),
                dx_part.stride(2),
                w_mm.stride(0),
                w_mm.stride(1),
                dx.stride(0),
                dx.stride(1),
                ignore_index,
                z_w,
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                BLOCK_N=merge_bn,
                PROB_SCALE=prob_scale,
            )
        else:
            grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
            _linear_ce_dx_kernel[grid_n](
                x_mm,
                w_mm,
                b_arg,
                t_c,
                lse_c,
                scale_buf,
                dx,
                N,
                V,
                D,
                x_mm.stride(0),
                x_mm.stride(1),
                w_mm.stride(0),
                w_mm.stride(1),
                dx.stride(0),
                dx.stride(1),
                ignore_index,
                z_w,
                N_BUCKET=n_bucket,
                D_PAD=d_pad,
                EVEN_D=even_d,
                EVEN_V=even_v,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                HAS_BIAS=has_bias,
            )
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw or want_db:
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw
            else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _linear_ce_dw_kernel[grid_v](
            x_mm,
            w_mm,
            b_arg,
            lse_c,
            scale_buf,
            dw_fp32,
            db_fp32,
            N,
            V,
            D,
            x_mm.stride(0),
            x_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DB=want_db,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        neg_scale = -(scale_buf[0] * valid_mask.to(torch.float32))
        if needs_dw:
            dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
            dw = (
                dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
            ).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx, dw, db


@_triton_linear_ce_bwd_op.register_fake
def _triton_linear_ce_bwd_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if needs_dx
        else torch.empty((0,), dtype=x.dtype, device=x.device)
    )
    dw = (
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device)
    )
    b_dtype = bias.dtype if bias is not None else weight.dtype
    db = (
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=weight.device)
    )
    return dx, dw, db


def _setup_context(ctx, inputs, output):
    x, weight, targets, ignore_index, z_loss_weight, bias = inputs
    _, lse_2, denom = output
    ctx.save_for_backward(x, weight, targets, lse_2, denom, bias)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _backward(ctx, grad_loss, grad_lse, grad_denom):
    x, weight, targets, lse_2, denom, bias = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 5) and bool(ctx.needs_input_grad[5])
    if grad_loss is None or not (needs_dx or needs_dw or needs_db):
        return (None, None, None, None, None, None)
    dx, dw, db = _triton_linear_ce_bwd_op(
        grad_loss,
        x,
        weight,
        targets,
        lse_2,
        denom,
        ctx.ignore_index,
        needs_dx,
        needs_dw,
        ctx.z_loss_weight,
        bias,
        needs_db,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        None,
        None,
        None,
        db if needs_db else None,
    )


_triton_linear_ce_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def triton_linear_cross_entropy(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton (on CUDA) / tiled online-softmax (on CPU) Linear Cross-Entropy.

    Specialized for small embedding dim D <= 256 (especially D=64/128) and huge vocab V.
    Supports optional `bias` of shape `(V,)` with zero extra HBM passes and optional
    `z_loss_weight` adding `z_loss_weight * lse^2`. Traces cleanly through torch.compile.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)
    loss, _, _ = _triton_linear_ce_fwd_op(x, weight, t, int(ignore_index), float(z_loss_weight), bias)
    return loss


# ---------------------------------------------------------------------------
# Dual-exit custom_op registration (single-pass over W for two exits)
# ---------------------------------------------------------------------------


@torch.library.custom_op("looped_engram::triton_dual_linear_ce_fwd", mutates_args=())
def _triton_dual_linear_ce_fwd_op(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    if x1.ndim != 2 or x2.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D x1/x2/weight and 1D targets, got "
            f"{tuple(x1.shape)}, {tuple(x2.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if x1.shape != x2.shape:
        raise ValueError(f"x1.shape {tuple(x1.shape)} != x2.shape {tuple(x2.shape)}")
    if x1.shape[1] != weight.shape[1]:
        raise ValueError(f"Embedding dim mismatch: x1.shape[1]={x1.shape[1]} vs weight.shape[1]={weight.shape[1]}")
    if targets.shape[0] != x1.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs x1.shape[0]={x1.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = x1.device
    same_cuda = (
        x1.is_cuda
        and x2.device == device
        and weight.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_dual_online_fwd_impl(
            x1, x2, weight, targets, ignore_index, z_loss_weight=float(z_loss_weight), bias=bias
        )

    N, D = x1.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        inf_lse = torch.full((N,), float("inf"), dtype=torch.float32, device=device)
        return zero, zero.clone(), inf_lse, inf_lse.clone(), torch.ones((), dtype=torch.float32, device=device)

    mm_dtype = _matmul_dtype(x1, weight)
    x1_mm = (x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)).contiguous()
    x2_mm = (x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_DUAL_FWD_DX_CONFIGS, "BLOCK_V"))

    lse1 = torch.empty((N,), dtype=torch.float32, device=device)
    lse2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss1_tok = torch.empty((N,), dtype=torch.float32, device=device)
    loss2_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _dual_linear_ce_fwd_kernel[grid](
        x1_mm,
        x2_mm,
        w_mm,
        b_arg,
        t_c,
        lse1,
        lse2,
        loss1_tok,
        loss2_tok,
        N,
        V,
        D,
        x1_mm.stride(0),
        x1_mm.stride(1),
        x2_mm.stride(0),
        x2_mm.stride(1),
        w_mm.stride(0),
        w_mm.stride(1),
        ignore_index,
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss1 = loss1_tok.sum() / denom
    loss2 = loss2_tok.sum() / denom
    return loss1, loss2, lse1, lse2, denom


@_triton_dual_linear_ce_fwd_op.register_fake
def _triton_dual_linear_ce_fwd_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x1.shape[0]
    dev = x1.device
    return (
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("looped_engram::triton_dual_linear_ce_bwd", mutates_args=())
def _triton_dual_linear_ce_bwd_op(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = x1.device
    same_cuda = (
        x1.is_cuda
        and x2.device == device
        and weight.device == device
        and targets.device == device
        and lse1.device == device
        and lse2.device == device
        and denom.device == device
        and grad_loss1.device == device
        and grad_loss2.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_dual_online_bwd_impl(
            grad_loss1,
            grad_loss2,
            x1,
            x2,
            weight,
            targets,
            lse1,
            lse2,
            denom,
            ignore_index,
            needs_dx1,
            needs_dx2,
            needs_dw,
            z_loss_weight=float(z_loss_weight),
            bias=bias,
            needs_db=bool(needs_db),
        )

    N, D = x1.shape
    V, _ = weight.shape
    b_dtype = bias.dtype if bias is not None else weight.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        return (
            torch.zeros_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((0,), dtype=x1.dtype, device=device),
            torch.zeros_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((0,), dtype=x2.dtype, device=device),
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(x1, weight)
    x1_mm = (x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)).contiguous()
    x2_mm = (x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse1_c = lse1.contiguous()
    lse2_c = lse2.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_DUAL_FWD_DX_CONFIGS, "BLOCK_V"))
    even_n = _even_divisible(N, _config_axis_values(_DUAL_DW_CONFIGS, "BLOCK_N"))
    z_w = float(z_loss_weight)

    scale1_buf = (grad_loss1.float() / denom).reshape(1).contiguous()
    scale2_buf = (grad_loss2.float() / denom).reshape(1).contiguous()

    if needs_dx1 or needs_dx2:
        dx1_buf = (
            torch.empty_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((1, 1), dtype=x1.dtype, device=device)
        )
        dx2_buf = (
            torch.empty_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((1, 1), dtype=x2.dtype, device=device)
        )
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _dual_linear_ce_dx_kernel[grid_n](
            x1_mm,
            x2_mm,
            w_mm,
            b_arg,
            t_c,
            lse1_c,
            lse2_c,
            scale1_buf,
            scale2_buf,
            dx1_buf,
            dx2_buf,
            N,
            V,
            D,
            x1_mm.stride(0),
            x1_mm.stride(1),
            x2_mm.stride(0),
            x2_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dx1_buf.stride(0),
            dx1_buf.stride(1),
            dx2_buf.stride(0),
            dx2_buf.stride(1),
            ignore_index,
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            COMPUTE_DX1=needs_dx1,
            COMPUTE_DX2=needs_dx2,
            HAS_BIAS=has_bias,
        )
        dx1 = dx1_buf if needs_dx1 else torch.empty((0,), dtype=x1.dtype, device=device)
        dx2 = dx2_buf if needs_dx2 else torch.empty((0,), dtype=x2.dtype, device=device)
    else:
        dx1 = torch.empty((0,), dtype=x1.dtype, device=device)
        dx2 = torch.empty((0,), dtype=x2.dtype, device=device)

    if needs_dw or want_db:
        max_s = torch.maximum(scale1_buf.abs(), scale2_buf.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r1_buf = (scale1_buf / safe_max).contiguous()
        r2_buf = (scale2_buf / safe_max).contiguous()
        safe_max = safe_max.contiguous()

        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw
            else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _dual_linear_ce_dw_kernel[grid_v](
            x1_mm,
            x2_mm,
            w_mm,
            b_arg,
            lse1_c,
            lse2_c,
            r1_buf,
            r2_buf,
            safe_max,
            dw_fp32,
            db_fp32,
            N,
            V,
            D,
            x1_mm.stride(0),
            x1_mm.stride(1),
            x2_mm.stride(0),
            x2_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DB=want_db,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        vf = valid_mask.to(torch.float32)
        if needs_dw:
            combined_neg = -(scale1_buf[0] * x1_mm.float() + scale2_buf[0] * x2_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            dw = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale1_buf[0] + scale2_buf[0]) * vf))
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx1, dx2, dw, db


@_triton_dual_linear_ce_bwd_op.register_fake
def _triton_dual_linear_ce_bwd_fake(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_dtype = bias.dtype if bias is not None else weight.dtype
    return (
        torch.empty_like(x1, memory_format=torch.contiguous_format)
        if needs_dx1
        else torch.empty((0,), dtype=x1.dtype, device=x1.device),
        torch.empty_like(x2, memory_format=torch.contiguous_format)
        if needs_dx2
        else torch.empty((0,), dtype=x2.dtype, device=x2.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=weight.device),
    )


def _dual_setup_context(ctx, inputs, output):
    x1, x2, weight, targets, ignore_index, z_loss_weight, bias = inputs
    _, _, lse1, lse2, denom = output
    ctx.save_for_backward(x1, x2, weight, targets, lse1, lse2, denom, bias)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _dual_backward(ctx, grad_loss1, grad_loss2, _g_lse1, _g_lse2, _g_denom):
    x1, x2, weight, targets, lse1, lse2, denom, bias = ctx.saved_tensors
    needs_dx1 = bool(ctx.needs_input_grad[0])
    needs_dx2 = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 6) and bool(ctx.needs_input_grad[6])
    g1 = grad_loss1 if grad_loss1 is not None else torch.zeros((), dtype=torch.float32, device=x1.device)
    g2 = grad_loss2 if grad_loss2 is not None else torch.zeros((), dtype=torch.float32, device=x1.device)
    dx1, dx2, dw, db = _triton_dual_linear_ce_bwd_op(
        g1,
        g2,
        x1,
        x2,
        weight,
        targets,
        lse1,
        lse2,
        denom,
        ctx.ignore_index,
        needs_dx1,
        needs_dx2,
        needs_dw,
        ctx.z_loss_weight,
        bias,
        needs_db,
    )
    return (
        dx1 if needs_dx1 else None,
        dx2 if needs_dx2 else None,
        dw if needs_dw else None,
        None,
        None,
        None,
        db if needs_db else None,
    )


_triton_dual_linear_ce_fwd_op.register_autograd(_dual_backward, setup_context=_dual_setup_context)


def triton_dual_linear_cross_entropy(
    hidden_emb_1: torch.Tensor,
    hidden_emb_2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass dual-exit fused Linear Cross-Entropy streaming `weight` ONCE.

    Returns (loss_1, loss_2) matching two independent calls to `triton_linear_cross_entropy`,
    while halving W matrix traffic across forward, dX, and dW on CUDA.
    """
    x1 = hidden_emb_1.reshape(-1, hidden_emb_1.shape[-1])
    x2 = hidden_emb_2.reshape(-1, hidden_emb_2.shape[-1])
    t = targets.reshape(-1)
    loss1, loss2, _, _, _ = _triton_dual_linear_ce_fwd_op(
        x1, x2, weight, t, int(ignore_index), float(z_loss_weight), bias
    )
    return loss1, loss2


# ---------------------------------------------------------------------------
# Signed Hermite-2 Quad-RBF fused CE: custom_op registration + autograd wiring
# ---------------------------------------------------------------------------


def _tiled_quad_online_fwd_impl(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton quad-RBF base-2 online-LSE forward."""
    N, _ = h.shape
    V, _ = weight.shape
    device = h.device
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
    q_mm = q if q.dtype == mm_dtype else q.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    c_f = float(c_det.float())
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    w_target = w_mm[safe_t]
    w2_target = w2_mm[safe_t]
    target_logit = (h_mm.float() * w_target.float()).sum(dim=-1)
    target_logit = target_logit + c_f * (q_mm.float() * w2_target.float()).sum(dim=-1)
    if b_f is not None:
        target_logit = target_logit + b_f[safe_t]

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        h_tile = h_mm[n0:n1].float()
        q_tile = q_mm[n0:n1].float()
        m_i = torch.full((n1 - n0,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((n1 - n0,), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            logits = h_tile @ w_tile.t() + c_f * (q_tile @ w2_tile.t())
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            logits_2 = logits * log2e
            m_block = logits_2.max(dim=-1).values
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_i - m_new))
            p = torch.exp2(logits_2 - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new
        lse_2[n0:n1] = m_i + torch.log2(l_i)

    lse_e = lse_2 * ln2
    loss_per_tok = torch.where(
        valid, lse_e - target_logit + float(z_loss_weight) * (lse_e * lse_e), torch.zeros_like(lse_2)
    )
    lse_2_store = torch.where(valid, lse_2, torch.full_like(lse_2, float("inf")))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2_store, denom


_QUAD_W2_MEAN_CACHE: dict = {}
_QUAD_W2_MEAN_CACHE_MAX = 8


def _quad_w2_mean(weight: torch.Tensor, mm_dtype: torch.dtype, device) -> torch.Tensor:
    """Tiny [D] fp32 column-mean vector `mean_dim0(w^2)` for on-the-fly w2 in the Triton kernels.

    `quad_rbf_weight_h2` computes `w2 = w.float()^2 - mean_dim0(w.float()^2)` then casts to
    the mm dtype; the kernels rebuild the identical tile in registers as
    `(w_mm.float()^2 - mean).to(w_mm.dtype)`, so only this [D] vector crosses HBM instead
    of the full [V, D] W2 matrix.

    Cached by (id(weight), weight._version, weight._w_mut_counter, mm_dtype, device)
    with a weakref liveness check so repeated calls within a microbatch reuse the [D]
    vector without stale hits (the explicit mutation counter catches fused AdamW
    steps that mutate storage without bumping `Tensor._version`). On CUDA with
    Triton, computes the reduction in a single pass without materializing an
    intermediate [V, D] fp32 tensor.
    """
    _ensure_triton_tma_allocator()
    can_cache = (
        not isinstance(weight, torch._subclasses.FakeTensor)
        and not (weight.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    cache_key = None
    if can_cache:
        cache_key = (
            id(weight),
            int(weight._version),
            int(getattr(weight, "_w_mut_counter", 0)),
            tuple(weight.shape),
            tuple(weight.stride()),
            weight.dtype,
            mm_dtype,
            str(device),
        )
        entry = _QUAD_W2_MEAN_CACHE.get(cache_key)
        if entry is not None:
            ref, cached_mean = entry
            if ref() is weight and cached_mean.device == torch.device(device):
                return cached_mean

    if has_triton_ce() and weight.is_cuda and weight.ndim == 2 and weight.shape[0] > 0:
        w_mm = _cast_weight_mm_cached(weight, mm_dtype)
        V, D = w_mm.shape
        d_pad = max(16, _next_pow2(D))
        even_d = D == d_pad
        rows_per_prog = 2048
        num_progs = (V + rows_per_prog - 1) // rows_per_prog
        partials = torch.empty((num_progs, D), dtype=torch.float32, device=w_mm.device)
        _quad_w2_mean_partial_kernel[(num_progs,)](
            w_mm,
            partials,
            V,
            D,
            w_mm.stride(0),
            w_mm.stride(1),
            partials.stride(0),
            D_PAD=d_pad,
            EVEN_D=even_d,
            BLOCK_V=128,
            ROWS_PER_PROG=rows_per_prog,
        )
        out = (partials.sum(dim=0) / float(V)).to(device=device, dtype=torch.float32).contiguous()
    else:
        if weight.dtype == mm_dtype:
            w_f = weight.float()
        else:
            w_f = weight.to(mm_dtype).float()
        out = (w_f * w_f).mean(dim=0).to(device=device, dtype=torch.float32).contiguous()

    if can_cache and cache_key is not None:
        if len(_QUAD_W2_MEAN_CACHE) >= _QUAD_W2_MEAN_CACHE_MAX:
            _QUAD_W2_MEAN_CACHE.pop(next(iter(_QUAD_W2_MEAN_CACHE)))
        try:
            _QUAD_W2_MEAN_CACHE[cache_key] = (weakref.ref(weight), out)
        except TypeError:
            pass
    return out


@torch.library.custom_op("looped_engram::triton_quad_rbf_ce_fwd", mutates_args=())
def _triton_quad_rbf_ce_fwd_op(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    if h.ndim != 2 or q.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D h/q/weight and 1D targets, got "
            f"{tuple(h.shape)}, {tuple(q.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if weight_h2 is not None and weight_h2.ndim != 2:
        raise ValueError(f"Expected 2D weight_h2, got {tuple(weight_h2.shape)}")
    if h.shape != q.shape:
        raise ValueError(f"h.shape {tuple(h.shape)} != q.shape {tuple(q.shape)}")
    if h.shape[1] != weight.shape[1] or (weight_h2 is not None and q.shape[1] != weight_h2.shape[1]):
        raise ValueError("Embedding dim mismatch between h/q and weight/weight_h2")
    if weight_h2 is not None and weight.shape != weight_h2.shape:
        raise ValueError(f"weight.shape {tuple(weight.shape)} != weight_h2.shape {tuple(weight_h2.shape)}")
    if targets.shape[0] != h.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs h.shape[0]={h.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = h.device
    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and c_det.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        # CPU fallback materializes w2 locally (graph-free inside the op).
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q.dtype)
        loss, lse_2, denom = _tiled_quad_online_fwd_impl(
            h, q, weight, weight_h2, c_det, targets, ignore_index,
            z_loss_weight=float(z_loss_weight), bias=bias,
        )
        return loss, lse_2, denom, torch.zeros((weight.shape[1],), dtype=torch.float32, device=device)

    N, D = h.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.zeros((D,), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_FWD_DX_CONFIGS, "BLOCK_V"))

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss_per_tok = torch.empty((N,), dtype=torch.float32, device=device)

    try:
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        num_sms = 188
    split_v = _choose_split_v(N, V, num_sms=num_sms)

    if split_v > 1:
        v_chunk = ((V + split_v - 1) // split_v + 127) // 128 * 128
        m_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
        l_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
        tlogit = torch.empty((N,), dtype=torch.float32, device=device)
        grid_2d = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_v)
        _quad_rbf_ce_fwd_splitv_kernel[grid_2d](
            h_mm, q_mm, w_mm, w2_mean, b_arg, t_c, m_part, l_part, tlogit,
            N, V, D, v_chunk,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            m_part.stride(0),
            ignore_index,
            N_BUCKET=n_bucket,
            SPLIT_V=split_v,
            D_PAD=d_pad,
            EVEN_D=even_d,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
        )
        merge_bn = 256
        _ce_fwd_splitv_merge_kernel[(triton.cdiv(N, merge_bn),)](
            m_part, l_part, tlogit, t_c, lse_2, loss_per_tok,
            N, V, m_part.stride(0),
            ignore_index, float(z_loss_weight),
            SPLIT_V=split_v, BLOCK_N=merge_bn,
        )
    else:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _quad_rbf_ce_fwd_kernel[grid](
            h_mm, q_mm, w_mm, w2_mean, b_arg, t_c, lse_2, loss_per_tok,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            ignore_index,
            float(z_loss_weight),
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
        )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    # w2_mean is returned so the autograd wrapper can save it for the backward pass
    # (avoids recomputing the [V, D] square+mean reduction in backward).
    return loss, lse_2, denom, w2_mean


@_triton_quad_rbf_ce_fwd_op.register_fake
def _triton_quad_rbf_ce_fwd_fake(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = h.shape[0]
    loss = torch.empty((), dtype=torch.float32, device=h.device)
    lse_2 = torch.empty((N,), dtype=torch.float32, device=h.device)
    denom = torch.empty((), dtype=torch.float32, device=h.device)
    w2_mean = torch.empty((weight.shape[1],), dtype=torch.float32, device=h.device)
    return loss, lse_2, denom, w2_mean


@torch.library.custom_op("looped_engram::triton_quad_rbf_ce_bwd", mutates_args=())
def _triton_quad_rbf_ce_bwd_op(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    # weight_h2 is optional: when None the kernels rebuild w2 on the fly from the
    # streamed W tiles plus the tiny [D] w2_mean vector (no [V, D] tensor at all).
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q.dtype
    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and targets.device == device
        and lse_2.device == device
        and denom.device == device
        and grad_output.device == device
        and (bias is None or bias.device == device)
    )
    want_db = bool(needs_db and bias is not None)

    if (not has_triton_ce()) or (not same_cuda):
        # CPU / no-triton fallback: recompute per-chunk grads with plain PyTorch,
        # folding g_w2 into g_w when fuse_dw2_chain is set so output shapes match fake.
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q.dtype)
        g_h, g_q, g_w, g_w2, g_c, g_b = _tiled_quad_online_bwd_impl(
            grad_output, h, q, weight, weight_h2, c_det, targets, lse_2, denom,
            ignore_index, needs_dh, needs_dq, needs_dw, (needs_dw2 or fuse_dw2_chain), needs_dc,
            z_loss_weight=float(z_loss_weight), bias=bias, needs_db=want_db,
        )
        if fuse_dw2_chain and needs_dw and not needs_dw2 and g_w2.numel() > 0:
            w_f = weight.float()
            g_w2_f = g_w2.float()
            colsum = g_w2_f.sum(dim=0, keepdim=True)
            g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / float(weight.shape[0])) * w_f * colsum).to(weight.dtype)
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        return g_h, g_q, g_w, g_w2, g_c, g_b

    N, D = h.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        g_h = torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_w = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = (
            torch.zeros((V, D), dtype=w2_dtype, device=device)
            if needs_dw2
            else torch.empty((0,), dtype=w2_dtype, device=device)
        )
        g_c = torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        g_b = (
            torch.zeros_like(bias) if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return g_h, g_q, g_w, g_w2, g_c, g_b

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    if w2_mean is None:
        w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_c = lse_2.contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_FWD_DX_CONFIGS, "BLOCK_V"))
    even_n = _even_divisible(N, _config_axis_values(_DW_CONFIGS, "BLOCK_N"))
    z_w = float(z_loss_weight)

    scale_buf = (grad_output.float() / denom).reshape(1).contiguous()

    need_dx_like = needs_dh or needs_dq or needs_dc
    if need_dx_like:
        # Always allocate fresh output buffers; the kernel's NEEDS_DH/DQ/DC guards make
        # aliasing an output onto an input unnecessary (and aliasing would clobber
        # h_mm/q_mm before the dw pass and the target-term index_add_ read them).
        dh = torch.empty_like(h, memory_format=torch.contiguous_format)
        dq = torch.empty_like(q, memory_format=torch.contiguous_format)
        dc_buf = torch.zeros((), dtype=torch.float32, device=device) if needs_dc else torch.zeros((1,), dtype=torch.float32, device=device)
        try:
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            num_sms = 188
        split_v = _choose_split_v(N, V, num_sms=num_sms)
        if split_v > 1:
            v_chunk = ((V + split_v - 1) // split_v + 127) // 128 * 128
            dh_part = (
                torch.empty((split_v, N, D), dtype=torch.float32, device=device)
                if needs_dh else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            )
            dq_part = (
                torch.empty((split_v, N, D), dtype=torch.float32, device=device)
                if (needs_dq or needs_dc) else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            )
            part_ref = dh_part if needs_dh else dq_part
            grid_2d = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_v)
            _quad_rbf_ce_dx_splitv_kernel[grid_2d](
                h_mm, q_mm, w_mm, w2_mean, b_arg, lse_c, dh_part, dq_part,
                N, V, D, v_chunk, c_det_c,
                h_mm.stride(0), h_mm.stride(1),
                q_mm.stride(0), q_mm.stride(1),
                w_mm.stride(0), w_mm.stride(1),
                part_ref.stride(0), part_ref.stride(1), part_ref.stride(2),
                N_BUCKET=n_bucket,
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                HAS_BIAS=has_bias,
                NEEDS_DH=needs_dh,
                NEEDS_DQ=needs_dq,
                NEEDS_DC=needs_dc,
            )
            merge_bn = 128
            _quad_ce_dx_splitv_merge_kernel[(triton.cdiv(N, merge_bn),)](
                dh_part, dq_part, q_mm, w_mm, w2_mean, t_c, lse_c, scale_buf,
                dh, dq, dc_buf,
                N, V, D, c_det_c,
                part_ref.stride(0), part_ref.stride(1), part_ref.stride(2),
                q_mm.stride(0), q_mm.stride(1),
                w_mm.stride(0), w_mm.stride(1),
                dh.stride(0), dh.stride(1),
                dq.stride(0), dq.stride(1),
                ignore_index, z_w,
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                BLOCK_N=merge_bn,
                PROB_SCALE=prob_scale,
                NEEDS_DH=needs_dh,
                NEEDS_DQ=needs_dq,
                NEEDS_DC=needs_dc,
            )
        else:
            grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
            cutlass_quad_rbf_ce_dx_kernel[grid_n](
                h_mm, q_mm, w_mm, w2_mean, b_arg, t_c, lse_c, scale_buf,
                dh, dq, dc_buf,
                N, V, D,
                c_det_c,
                h_mm.stride(0), h_mm.stride(1),
                q_mm.stride(0), q_mm.stride(1),
                w_mm.stride(0), w_mm.stride(1),
                dh.stride(0), dh.stride(1),
                dq.stride(0), dq.stride(1),
                ignore_index,
                z_w,
                N_BUCKET=n_bucket,
                D_PAD=d_pad,
                EVEN_D=even_d,
                EVEN_V=even_v,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                HAS_BIAS=has_bias,
                NEEDS_DH=needs_dh,
                NEEDS_DQ=needs_dq,
                NEEDS_DC=needs_dc,
            )
        g_h = dh if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = dq if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_c = (
            dc_buf.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        # Fused DW2 chain rule: when fuse_dw2_chain is set, the dw kernel folds
        # 2*w*g_w2_dense - (2*w/V)*colsum into dw_out in registers and the host
        # merges both one-hot target terms (plus the target term's chain rule) into
        # the single dw_fp32.index_add_. No [V, D] dw2_fp32 is materialized.
        do_fuse = bool(fuse_dw2_chain and needs_dw and not needs_dw2)
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        dw2_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if (needs_dw2 and not do_fuse) else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db else torch.empty((1,), dtype=torch.float32, device=device)
        )
        if do_fuse:
            # Analytic [D] colsum of the full g_W2 (dense + one-hot target):
            #   colsum[d] = scale * c_det * 2*z_w*ln2 * sum_{n valid} lse_2[n] * q[n, d]
            # (sum_v p[n, v] == 1 for valid n; identically 0 when z_w == 0).
            valid_mask0 = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            if z_w != 0.0:
                ln2 = 0.6931471805599453
                lse_m = torch.where(valid_mask0, lse_c, torch.zeros_like(lse_c))
                colsum = (
                    (scale_buf.reshape(() ) * c_det_c)
                    * (2.0 * z_w * ln2)
                    * (q_mm.float() * lse_m.unsqueeze(-1)).sum(dim=0)
                ).contiguous()
            else:
                colsum = torch.zeros((D,), dtype=torch.float32, device=device)
        else:
            colsum = torch.empty((1,), dtype=torch.float32, device=device)
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        cutlass_quad_rbf_ce_dw_kernel[grid_v](
            h_mm, q_mm, w_mm, w2_mean, b_arg, lse_c, scale_buf,
            dw_fp32, dw2_fp32, db_fp32, colsum,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            dw_fp32.stride(0), dw_fp32.stride(1),
            dw2_fp32.stride(0), dw2_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DW2=(needs_dw2 and not do_fuse),
            NEEDS_DB=want_db,
            FUSE_DW2=do_fuse,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        neg_scale = -(scale_buf[0] * valid_mask.to(torch.float32))
        if needs_dw:
            if do_fuse:
                # Merged target term: dw_target + 2*w[t_n]*g_w2_target[t_n]
                #   = (h[n] + 2*c_det*w[t_n]*q[n]) * neg_scale[n]
                w_t = w_mm[safe_t].float()
                combined = (h_mm.float() + 2.0 * c_det_c * w_t * q_mm.float()) * neg_scale.unsqueeze(-1)
                dw_fp32.index_add_(0, safe_t, combined)
            else:
                dw_fp32.index_add_(0, safe_t, h_mm.float() * neg_scale.unsqueeze(-1))
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if needs_dw2 and not do_fuse:
            # c_det_c is the resident 0-d GPU tensor; multiply on device (zero host
            # syncs, CUDA-graph safe) instead of float(c_det.float()).
            dw2_fp32.index_add_(0, safe_t, q_mm.float() * (neg_scale * c_det_c).unsqueeze(-1))
            g_w2 = (
                dw2_fp32 if w2_dtype == torch.float32 else dw2_fp32.to(w2_dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


@_triton_quad_rbf_ce_bwd_op.register_fake
def _triton_quad_rbf_ce_bwd_fake(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_h = torch.empty_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=h.device)
    g_q = torch.empty_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=h.device)
    g_w = torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=h.device)
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q.dtype
    w2_shape = tuple(weight_h2.shape) if weight_h2 is not None else tuple(weight.shape)
    g_w2 = (
        torch.empty(w2_shape, dtype=w2_dtype, device=h.device) if needs_dw2
        else torch.empty((0,), dtype=w2_dtype, device=h.device)
    )
    g_c = torch.empty_like(c_det) if needs_dc else torch.empty((0,), dtype=c_det.dtype, device=h.device)
    b_dtype = bias.dtype if bias is not None else weight.dtype
    g_b = (
        torch.empty_like(bias) if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=h.device)
    )
    return g_h, g_q, g_w, g_w2, g_c, g_b


def _tiled_quad_online_bwd_impl(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for the quad-RBF backward (mirrors the Triton algorithm)."""
    N, D = h.shape
    V, _ = weight.shape
    device = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        g_h = torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_w = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = (
            torch.zeros_like(weight_h2) if needs_dw2
            else torch.empty((0,), dtype=weight_h2.dtype, device=device)
        )
        g_c = torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        g_b = (
            torch.zeros_like(bias) if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return g_h, g_q, g_w, g_w2, g_c, g_b

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
    q_mm = q if q.dtype == mm_dtype else q.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    c_f = float(c_det.float())
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    z_w = float(z_loss_weight)

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    scale = grad_output.float() / denom
    z_factor_all = torch.where(
        valid, 1.0 + 2.0 * z_w * (lse_2 * ln2), torch.zeros_like(lse_2)
    )

    need_dx_like = needs_dh or needs_dq or needs_dc
    if need_dx_like:
        g_h = torch.empty_like(h, memory_format=torch.contiguous_format) if needs_dh else None
        g_q = torch.empty_like(q, memory_format=torch.contiguous_format) if needs_dq else None
        dc_acc = torch.zeros((), dtype=torch.float32, device=device) if needs_dc else None
        w_target_all = w_mm[safe_t].float()
        w2_target_all = w2_mm[safe_t].float()
        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            h_tile = h_mm[n0:n1].float()
            q_tile = q_mm[n0:n1].float()
            lse_tile = lse_2[n0:n1]
            dh_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            dq_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            for v0 in range(0, V, block_v):
                v1 = min(v0 + block_v, V)
                w_tile = w_mm[v0:v1].float()
                w2_tile = w2_mm[v0:v1].float()
                logits = h_tile @ w_tile.t() + c_f * (q_tile @ w2_tile.t())
                if b_f is not None:
                    logits = logits + b_f[v0:v1].unsqueeze(0)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(-1))
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                dh_acc = dh_acc + (probs_cast @ w_tile)
                dq_acc = dq_acc + (probs_cast @ w2_tile)
            zf = z_factor_all[n0:n1].unsqueeze(-1)
            if needs_dh:
                dh_raw = dh_acc * (1.0 / prob_scale) * zf - w_target_all[n0:n1]
                dh_out = torch.where(valid[n0:n1].unsqueeze(-1), dh_raw * scale, torch.zeros_like(dh_raw))
                g_h[n0:n1] = dh_out.to(h.dtype)
            if needs_dq:
                dq_raw = c_f * (dq_acc * (1.0 / prob_scale) * zf - w2_target_all[n0:n1])
                dq_out = torch.where(valid[n0:n1].unsqueeze(-1), dq_raw * scale, torch.zeros_like(dq_raw))
                g_q[n0:n1] = dq_out.to(q.dtype)
            if needs_dc:
                dc_dense = ((dq_acc * (1.0 / prob_scale)) * q_tile).sum(dim=-1) * z_factor_all[n0:n1]
                dc_target = (q_tile * w2_target_all[n0:n1]).sum(dim=-1)
                dc_n = torch.where(valid[n0:n1], (dc_dense - dc_target) * scale, torch.zeros_like(dc_dense))
                dc_acc = dc_acc + dc_n.sum()
        g_h = g_h if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = g_q if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_c = (
            dc_acc.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        dw2_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw2 else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            dw2_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw2 else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                h_tile = h_mm[n0:n1].float()
                q_tile = q_mm[n0:n1].float()
                lse_tile = lse_2[n0:n1]
                logits = w_tile @ h_tile.t() + c_f * (w2_tile @ q_tile.t())
                if b_tile is not None:
                    logits = logits + b_tile.unsqueeze(-1)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(0))
                if z_w != 0.0:
                    probs = probs * z_factor_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + probs.sum(dim=-1)
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                if dw_acc is not None:
                    dw_acc = dw_acc + (probs_cast @ h_tile)
                if dw2_acc is not None:
                    dw2_acc = dw2_acc + (probs_cast @ q_tile)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * scale
            if dw2_fp32 is not None and dw2_acc is not None:
                dw2_fp32[v0:v1] = (dw2_acc * (1.0 / prob_scale)) * (scale * c_f)
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * scale

        neg_scale = -(scale * valid.to(torch.float32))
        if dw_fp32 is not None:
            dw_fp32.index_add_(0, safe_t, h_mm.float() * neg_scale.unsqueeze(-1))
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if dw2_fp32 is not None:
            dw2_fp32.index_add_(0, safe_t, q_mm.float() * (neg_scale * c_f).unsqueeze(-1))
            g_w2 = (
                dw2_fp32 if weight_h2.dtype == torch.float32 else dw2_fp32.to(weight_h2.dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


def _quad_setup_context(ctx, inputs, output):
    h, q, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias = inputs
    _, lse_2, denom, w2_mean = output
    ctx.save_for_backward(h, q, weight, weight_h2, c_det, targets, lse_2, denom, bias, w2_mean)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _quad_backward(ctx, grad_loss, grad_lse, grad_denom, _g_w2m):
    h, q, weight, weight_h2, c_det, targets, lse_2, denom, bias, w2_mean = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dq = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])
    needs_dc = bool(ctx.needs_input_grad[4])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 8) and bool(ctx.needs_input_grad[8])
    if grad_loss is None or not (needs_dh or needs_dq or needs_dw or needs_dw2 or needs_dc or needs_db):
        return (None, None, None, None, None, None, None, None, None)
    # weight_h2 is always f(weight) = w^2 - mean(w^2) in this codebase, so dL/dw must
    # include the chain-rule term through w2. Force the bwd op to compute g_w2 even
    # when weight_h2 was passed detached, then fold it into g_w and discard it.
    h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
    need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2
    # The in-kernel fused chain rule is only formula-identical to the wrapper fold
    # when the kernel's cast w tile equals weight.float(); otherwise keep the
    # materialized-g_w2 path so the fold uses the master weights exactly as before.
    mm_dtype = _matmul_dtype(h, weight)
    fuse_ok = _quad_ce_dw2_fuse_enabled(need_w2_for_chain, weight.dtype, mm_dtype)
    g_h, g_q, g_w, g_w2, g_c, g_b = _triton_quad_rbf_ce_bwd_op(
        grad_loss, h, q, weight, weight_h2, c_det, targets, lse_2, denom,
        ctx.ignore_index,
        needs_dh, needs_dq, needs_dw, (needs_dw2 or (need_w2_for_chain and not fuse_ok)), needs_dc,
        ctx.z_loss_weight, bias, needs_db,
        w2_mean if (w2_mean is not None and w2_mean.numel() > 0) else None,
        fuse_ok,
    )
    if need_w2_for_chain and g_w is not None and g_w2 is not None and g_w2.numel() > 0:
        w_f = weight.float()
        V = weight.shape[0]
        g_w2_f = g_w2.float()
        colsum = g_w2_f.sum(dim=0, keepdim=True)
        g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / V) * w_f * colsum).to(weight.dtype)
        g_w2 = None
    return (
        g_h if needs_dh else None,
        g_q if needs_dq else None,
        g_w if needs_dw else None,
        g_w2 if needs_dw2 else None,
        g_c if needs_dc else None,
        None,
        None,
        None,
        g_b if needs_db else None,
    )


_triton_quad_rbf_ce_fwd_op.register_autograd(_quad_backward, setup_context=_quad_setup_context)


def _resolve_online_fwd_dx(online_fwd_dx: Optional[bool] = None) -> bool:
    """[B1] Resolve whether online fused FWD+DX CE is active.

    Default is ON. `TRITON_CE_ONLINE_FWD_DX=0` is the hard env override to disable
    for A/B benchmarking (takes precedence over an explicit kwarg); `=1` forces on.
    An explicit `online_fwd_dx=False` still opts out when the env var is unset.
    """
    env = os.environ.get("TRITON_CE_ONLINE_FWD_DX")
    if env == "0":
        return False
    if env == "1":
        return True
    if online_fwd_dx is None:
        return True
    return bool(online_fwd_dx)


def _online_fwd_dx_cuda_eligible(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> bool:
    """[B1] Eligibility guard for routing E=1 through the online fwd+dx CE op.

    Requires CUDA + Triton and same-device floating inputs. CPU, no-Triton, or
    unsupported dtypes/flags fall back to the exact single-exit reference path.
    """
    if not has_triton_ce():
        return False
    if not h.is_cuda:
        return False
    device = h.device
    if q.device != device or weight.device != device:
        return False
    if weight_h2 is not None and weight_h2.device != device:
        return False
    if c_det.device != device or targets.device != device:
        return False
    if bias is not None and bias.device != device:
        return False
    if h.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    return True


def triton_quad_rbf_cross_entropy(
    hidden_emb: torch.Tensor,
    quad_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
    online_fwd_dx: Optional[bool] = None,
) -> torch.Tensor:
    """Fused Triton (CUDA) / tiled online-softmax (CPU) Signed Hermite-2 Quad-RBF + CE.

    Computes `CE(h @ W^T + b + c_det * (q @ W2^T), targets)` with
    `W2 = W^2 - mean_dim0(W^2)`, never materializing [N, V] logits in HBM.
    Streams W and W2 once per forward/dX/dW pass. Registered as torch.library.custom_op
    so it traces cleanly through torch.compile. Falls back to the exact tiled PyTorch
    reference on CPU or when Triton is unavailable.

    [B1] `online_fwd_dx` defaults ON (env `TRITON_CE_ONLINE_FWD_DX=0` disables for
    A/B): eligible E=1 calls route through the online-softmax fused FWD+DX
    multi-exit kernel with E=1, eliminating the backward logit recompute pass.
    CPU / no-Triton / unsupported dtypes keep the exact single-exit fallback.

    `fp8_ce=True` opts into the FP8 tensor-core path (row-scaled e4m3 forward
    and backward tiles with fp32 accumulation) by routing through the multi-exit
    fused kernel with E=1 when device and dimension are FP8-eligible.
    Default False keeps the full-precision single-exit kernels.

    WARNING: FP8 e4m3 backward gradient quantization in this path can cause
    val_loss/grad-norm sawtooth instability on some workloads. Keep fp8_ce=False
    (the default) unless you have verified stability on your specific workload.
    """
    h = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    q = quad_emb.reshape(-1, quad_emb.shape[-1])
    t = targets.reshape(-1)
    # weight_h2 stays None when not provided: the fused ops rebuild w2 on the fly
    # from the streamed W tiles plus the tiny [D] w2_mean vector, so no [V, D]
    # tensor (and no [V, D] autograd graph) is ever materialized.
    if c_det is None:
        raise ValueError("triton_quad_rbf_cross_entropy requires c_det")
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h.device)
    use_online = _resolve_online_fwd_dx(online_fwd_dx) and torch.is_grad_enabled()
    if use_online and _online_fwd_dx_cuda_eligible(
        h, q, weight, weight_h2, c_det, t, bias
    ):
        # [B1] E=1 route: share the online-softmax fused FWD+DX path (saves one
        # full logit pass in backward), including the fp8_ce branch when eligible.
        losses = triton_quad_rbf_multi_cross_entropy(
            h.unsqueeze(0), q.unsqueeze(0), weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=ignore_index, z_loss_weight=z_loss_weight, bias=bias,
            fp8_ce=fp8_ce, online_fwd_dx=True,
        )
        return losses[0].clone()
    if fp8_ce and h.is_cuda and _fp8_ce_eligible(h.device, h.shape[1]):
        # FP8 tensor-core mode lives in the multi-exit kernels; E=1 matches the
        # single-exit math exactly (same online-softmax algorithm).
        losses = triton_quad_rbf_multi_cross_entropy(
            h.unsqueeze(0), q.unsqueeze(0), weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=ignore_index, z_loss_weight=z_loss_weight, bias=bias,
            fp8_ce=True, online_fwd_dx=False,
        )
        # Clone the select view: returning raw `losses[0]` alongside detached
        # aliases of the same storage crashes aot_autograd's output_alias_wrapper
        # with "IndexError: select() cannot be applied to a 0-dim tensor" under
        # torch.compile. Cloning breaks the alias relationship.
        return losses[0].clone()
    loss, _, _, _ = _triton_quad_rbf_ce_fwd_op(
        h, q, weight, weight_h2, c_det, t, int(ignore_index), float(z_loss_weight), bias
    )
    return loss


# ---------------------------------------------------------------------------
# Multi-exit (E >= 1) single-pass W-streaming Quad-RBF CE (v4 pass 2)
# ---------------------------------------------------------------------------
#
# Public entry point: `triton_quad_rbf_multi_cross_entropy(h, q, weight, targets)`
# with h/q stacked as [E, N, D]. All E exits share (weight, targets, bias, c_det);
# W is streamed through L2 ONCE per forward/dX/dW pass for the whole batch of
# exits (v4 ds=full has R=4 loops with r_min_sup=1 -> 3 active exits, so this
# cuts W traffic from 3 passes to 1). On CPU or without Triton it falls back to
# the exact tiled PyTorch reference, which delegates per-exit math to the
# single-exit reference implementations above.

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0

# The multi-exit fused kernels (_multi_quad_rbf_ce_{fwd,dx,dw}_kernel) unroll the
# per-exit state into explicit variables guarded by `if E_EXITS >= k:` constexpr
# branches (gate_r2 P0-A: python lists / .append() / subscript stores are not
# compilable inside @triton.jit). 4 covers every caller in this repo:
# config.default_num_loops=4 (v4 ds=full R=4 r_min_sup=1 -> 3 active exits),
# losses.dual_quad_rbf_cross_entropy fp8 path (E=2), and triton_quad_rbf_cross_
# entropy fp8 path (E=1).
_MAX_MULTI_EXITS = 4


def fp8_tile_scale(tile: torch.Tensor, fp8_max: float) -> torch.Tensor:
    """Per-tile absmax scale factor: `scale = absmax / fp8_max` (1.0 when absmax == 0).

    Quantize with `q = (x / scale).to(fp8_dtype)` and dequantize with
    `x_hat = q.float() * scale`. Returns a fp32 scalar tensor on the same device.
    """
    absmax = tile.float().abs().max()
    return torch.where(absmax > 0.0, absmax / float(fp8_max), torch.ones_like(absmax))


def fp8_quantize_dequantize(tile: torch.Tensor, fp8_dtype: torch.dtype, fp8_max: float) -> torch.Tensor:
    """Scale -> cast to fp8 -> dequantize back to fp32 (the exact kernel rounding path)."""
    scale = fp8_tile_scale(tile, fp8_max)
    return (tile.float() / scale).to(fp8_dtype).float() * scale


def fp8_row_scale(tile: torch.Tensor, fp8_max: float, dim: int) -> torch.Tensor:
    """Per-row absmax scale along `dim` (kept dim) for row-scaled FP8 tiles."""
    absmax = tile.float().abs().amax(dim=dim, keepdim=True)
    return torch.where(absmax > 0.0, absmax / float(fp8_max), torch.ones_like(absmax))


def fp8_row_quantize_dequantize(tile: torch.Tensor, fp8_dtype: torch.dtype, fp8_max: float, dim: int) -> torch.Tensor:
    """Row-scaled fp8 round trip: per-row scale, cast, dequantize (mirrors the dx/dw kernels)."""
    scale = fp8_row_scale(tile, fp8_max, dim)
    return (tile.float() / scale).to(fp8_dtype).float() * scale


def _tiled_multi_quad_online_fwd_impl(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for the multi-exit quad-RBF forward.

    Returns (losses [E], lse [E, N] base-2, denom). Each exit delegates to the
    single-exit tiled reference so numerics match `triton_quad_rbf_cross_entropy`.
    """
    E = h.shape[0]
    device = h.device
    losses = []
    lses = []
    denom = None
    for e in range(E):
        loss_e, lse_e, denom = _tiled_quad_online_fwd_impl(
            h[e], q[e], weight, weight_h2, c_det, targets, ignore_index,
            z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v,
        )
        losses.append(loss_e)
        lses.append(lse_e)
    if denom is None:
        denom = torch.ones((), dtype=torch.float32, device=device)
    return torch.stack(losses), torch.stack(lses), denom


def _tiled_multi_quad_online_bwd_impl(
    grad_losses: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for the multi-exit quad-RBF backward.

    dH/dQ are per-exit (delegated to the single-exit reference); dW/dW2/dB/dC
    combine all exits with the same ratio-of-scales scheme as the fused dw kernel
    so the fp32 accumulation order mirrors the Triton kernel.
    """
    E, N, D = h.shape
    V, _ = weight.shape
    device = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        return (
            torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
            torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(weight_h2) if needs_dw2 else torch.empty((0,), dtype=weight_h2.dtype, device=device),
            torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device),
            torch.zeros_like(bias) if (want_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
        )

    # Per-exit dH/dQ (and the per-exit piece of dC) via the single-exit reference.
    g_h = torch.zeros_like(h) if needs_dh else None
    g_q = torch.zeros_like(q) if needs_dq else None
    g_c = torch.zeros((), dtype=torch.float32, device=device) if needs_dc else None
    for e in range(E):
        g_he, g_qe, _, _, g_ce, _ = _tiled_quad_online_bwd_impl(
            grad_losses[e], h[e], q[e], weight, weight_h2, c_det, targets, lse[e], denom,
            ignore_index, needs_dh, needs_dq, False, False, needs_dc,
            z_loss_weight=float(z_loss_weight), bias=bias, needs_db=False,
            block_n=block_n, block_v=block_v,
        )
        if needs_dh:
            g_h[e] = g_he
        if needs_dq:
            g_q[e] = g_qe
        if needs_dc:
            g_c = g_c + g_ce.float()

    if needs_dw or needs_dw2 or want_db:
        mm_dtype = _matmul_dtype(h[0], weight)
        h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
        q_mm = q if q.dtype == mm_dtype else q.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
        b_f = bias.float() if bias is not None else None
        c_f = float(c_det.float())
        t_long = targets if targets.dtype == torch.long else targets.long()

        log2e = 1.4426950408889634
        ln2 = 0.6931471805599453
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        z_w = float(z_loss_weight)

        valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
        safe_t = torch.where(valid, t_long, 0)
        vf = valid.to(torch.float32)
        zf_all = []
        for e in range(E):
            zf_all.append(torch.where(valid, 1.0 + 2.0 * z_w * (lse[e] * ln2), torch.zeros_like(lse[e])))

        scales = [grad_losses[e].float() / denom for e in range(E)]
        max_s = scales[0].abs()
        for e in range(1, E):
            max_s = torch.maximum(max_s, scales[e].abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        rs = [sc / safe_max for sc in scales]

        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        dw2_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw2 else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            dw2_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw2 else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                db_tok = None
                for e in range(E):
                    h_t = h_mm[e, n0:n1].float()
                    q_t = q_mm[e, n0:n1].float()
                    logits = w_tile @ h_t.t() + c_f * (w2_tile @ q_t.t())
                    if b_tile is not None:
                        logits = logits + b_tile.unsqueeze(-1)
                    p = torch.exp2(logits * log2e - lse[e, n0:n1].unsqueeze(0))
                    if z_w != 0.0:
                        p = p * zf_all[e][n0:n1].unsqueeze(0)
                    if db_acc is not None:
                        term = p * rs[e]
                        db_tok = term if db_tok is None else (db_tok + term)
                    if dw_acc is not None:
                        p_c = (p * (rs[e] * prob_scale)).to(mm_dtype).float()
                        dw_acc = dw_acc + (p_c @ h_t)
                    if dw2_acc is not None:
                        p2_c = (p * (c_f * rs[e] * prob_scale)).to(mm_dtype).float()
                        dw2_acc = dw2_acc + (p2_c @ q_t)
                if db_acc is not None and db_tok is not None:
                    db_acc = db_acc + db_tok.sum(dim=-1)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * safe_max
            if dw2_fp32 is not None and dw2_acc is not None:
                dw2_fp32[v0:v1] = (dw2_acc * (1.0 / prob_scale)) * safe_max
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * safe_max

        if dw_fp32 is not None:
            combined_neg = None
            for e in range(E):
                term = scales[e] * h_mm[e].float()
                combined_neg = term if combined_neg is None else (combined_neg + term)
            dw_fp32.index_add_(0, safe_t, -combined_neg * vf.unsqueeze(-1))
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if dw2_fp32 is not None:
            combined_neg2 = None
            for e in range(E):
                term = scales[e] * q_mm[e].float()
                combined_neg2 = term if combined_neg2 is None else (combined_neg2 + term)
            dw2_fp32.index_add_(0, safe_t, -combined_neg2 * (vf * c_f).unsqueeze(-1))
            g_w2 = (
                dw2_fp32 if weight_h2.dtype == torch.float32 else dw2_fp32.to(weight_h2.dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            scale_sum = scales[0]
            for e in range(1, E):
                scale_sum = scale_sum + scales[e]
            db_fp32.index_add_(0, safe_t, -(scale_sum * vf))
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    if needs_dh:
        g_h = g_h.contiguous()
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
    if needs_dq:
        g_q = g_q.contiguous()
    else:
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
    if needs_dc:
        g_c = g_c.to(c_dtype).reshape(c_det.shape).contiguous()
    else:
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_ce_fwd", mutates_args=())
def _triton_multi_quad_rbf_ce_fwd_op(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Forward op: returns (losses [E], lse [E, N] base-2, denom, w2_mean [D],
    and 8 optional prequantized FP8 tensors saved in ctx when fp8_ce is active)."""
    _ensure_triton_tma_allocator()
    if h.ndim != 3 or q.ndim != 3:
        raise ValueError(f"Expected 3D stacked h/q [E, N, D], got {tuple(h.shape)} / {tuple(q.shape)}")
    if h.shape != q.shape:
        raise ValueError(f"Shape mismatch: h {tuple(h.shape)} vs q {tuple(q.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight.shape)}")
    if weight_h2 is not None and weight_h2.ndim != 2:
        raise ValueError(f"Expected 2D weight_h2, got {tuple(weight_h2.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"Expected 1D targets, got {tuple(targets.shape)}")
    E, N, D = h.shape
    if D != weight.shape[1] or (weight_h2 is not None and weight.shape != weight_h2.shape):
        raise ValueError("Embedding dim mismatch between h/q and weight/weight_h2")
    if targets.shape[0] != N:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs N={N}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")
    if E < 1:
        raise ValueError("Expected at least one exit")
    if E > _MAX_MULTI_EXITS:
        raise ValueError(
            f"multi-exit kernels support at most {_MAX_MULTI_EXITS} exits, got E={E}"
        )

    device = h.device

    def _empty_fp8_tuple():
        return (
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and c_det.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    use_fp8 = bool(fp8_ce) and same_cuda and _fp8_ce_eligible(device, D)
    if (not has_triton_ce()) or (not same_cuda):
        # CPU fallback materializes w2 locally (graph-free inside the op).
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q.dtype)
        losses, lse, denom = _tiled_multi_quad_online_fwd_impl(
            h, q, weight, weight_h2, c_det, targets, ignore_index,
            z_loss_weight=float(z_loss_weight), bias=bias,
        )
        return (
            losses,
            lse,
            denom,
            torch.zeros((weight.shape[1],), dtype=torch.float32, device=device),
            *_empty_fp8_tuple(),
        )

    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((E,), dtype=torch.float32, device=device)
        inf_lse = torch.full((E, N), float("inf"), dtype=torch.float32, device=device)
        return (
            zero,
            inf_lse,
            torch.ones((), dtype=torch.float32, device=device),
            torch.zeros((D,), dtype=torch.float32, device=device),
            *_empty_fp8_tuple(),
        )

    mm_dtype = _matmul_dtype(h[0], weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_MULTI_FWD_DX_CONFIGS, "BLOCK_V"))

    lse = torch.empty((E, N), dtype=torch.float32, device=device)
    loss_tok = torch.empty((E, N), dtype=torch.float32, device=device)

    if use_fp8:
        w_fp8, w_scale, w2_fp8, w2_scale = _prequantize_fp8_w_w2(w_mm, w2_mean)
        h_fp8, h_scale, q_fp8, q_scale = _prequantize_fp8_hq(h_mm, q_mm)
        w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg = w_fp8, w_scale, w2_fp8, w2_scale
        h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg = h_fp8, h_scale, q_fp8, q_scale
        tma_w_tensor = w_fp8
        tma_elem_bytes = 1
    else:
        w_fp8, w_scale, w2_fp8, w2_scale, h_fp8, h_scale, q_fp8, q_scale = _empty_fp8_tuple()
        w_fp8_arg, w2_fp8_arg = w_mm, w_mm
        w_scale_arg, w2_scale_arg = w2_mean, w2_mean
        h_fp8_arg, q_fp8_arg = h_mm, q_mm
        h_scale_arg, q_scale_arg = lse, lse
        tma_w_tensor = w_mm
        tma_elem_bytes = 4 if use_ieee else 2

    use_tma_fwd = _can_use_tma_ce(device, tma_w_tensor, D, d_pad, tma_elem_bytes)

    grid = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
    _multi_quad_rbf_ce_fwd_kernel[grid](
        h_mm, q_mm,
        h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg,
        w_mm, w2_mean, w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg,
        b_arg, t_c,
        lse, loss_tok,
        N, V, D,
        c_det_c,
        h_mm.stride(0), h_mm.stride(1),
        q_mm.stride(0), q_mm.stride(1),
        h_fp8_arg.stride(0), h_fp8_arg.stride(1),
        h_scale_arg.stride(0),
        w_mm.stride(0), w_mm.stride(1),
        w_fp8_arg.stride(0), w_fp8_arg.stride(1),
        lse.stride(0), loss_tok.stride(0),
        ignore_index,
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        E_EXITS=E,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
        FP8_MODE=use_fp8,
        PREQUANT_W=use_fp8,
        PREQUANT_HQ=use_fp8,
        USE_TMA=use_tma_fwd,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    losses = loss_tok.sum(dim=1) / denom
    # Return w2_mean + prequantized FP8 tensors so setup_context saves them for backward
    # (zero redundant W/W2 or H/Q prequantization in backward).
    return (
        losses, lse, denom, w2_mean,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    )


@_triton_multi_quad_rbf_ce_fwd_op.register_fake
def _triton_multi_quad_rbf_ce_fwd_fake(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    E, N, D = h.shape
    V = weight.shape[0]
    dev = h.device
    same_cuda = (
        h.is_cuda
        and q.device == dev
        and weight.device == dev
        and (weight_h2 is None or weight_h2.device == dev)
        and c_det.device == dev
        and targets.device == dev
        and (bias is None or bias.device == dev)
    )
    use_fp8 = bool(fp8_ce) and same_cuda and _fp8_ce_eligible(dev, D) and N > 0 and V > 0
    if use_fp8:
        w_fp8 = torch.empty((V, D), dtype=torch.float8_e4m3fn, device=dev)
        w_scale = torch.empty((V,), dtype=torch.float32, device=dev)
        w2_fp8 = torch.empty((V, D), dtype=torch.float8_e4m3fn, device=dev)
        w2_scale = torch.empty((V,), dtype=torch.float32, device=dev)
        h_fp8 = torch.empty((E, N, D), dtype=torch.float8_e4m3fn, device=dev)
        h_scale = torch.empty((E, N), dtype=torch.float32, device=dev)
        q_fp8 = torch.empty((E, N, D), dtype=torch.float8_e4m3fn, device=dev)
        q_scale = torch.empty((E, N), dtype=torch.float32, device=dev)
    else:
        w_fp8 = torch.empty((0,), dtype=torch.float8_e4m3fn, device=dev)
        w_scale = torch.empty((0,), dtype=torch.float32, device=dev)
        w2_fp8 = torch.empty((0,), dtype=torch.float8_e4m3fn, device=dev)
        w2_scale = torch.empty((0,), dtype=torch.float32, device=dev)
        h_fp8 = torch.empty((0,), dtype=torch.float8_e4m3fn, device=dev)
        h_scale = torch.empty((0,), dtype=torch.float32, device=dev)
        q_fp8 = torch.empty((0,), dtype=torch.float8_e4m3fn, device=dev)
        q_scale = torch.empty((0,), dtype=torch.float32, device=dev)
    return (
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((D,), dtype=torch.float32, device=dev),
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    )


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_ce_bwd", mutates_args=())
def _triton_multi_quad_rbf_ce_bwd_op(
    grad_losses: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
    fp8_ce: bool = False,
    w_fp8: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    w2_fp8: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    h_fp8: Optional[torch.Tensor] = None,
    h_scale: Optional[torch.Tensor] = None,
    q_fp8: Optional[torch.Tensor] = None,
    q_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = h.device
    E, N, D = h.shape
    if E > _MAX_MULTI_EXITS:
        raise ValueError(
            f"multi-exit kernels support at most {_MAX_MULTI_EXITS} exits, got E={E}"
        )
    V, _ = weight.shape
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q.dtype
    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and c_det.device == device
        and targets.device == device
        and lse.device == device
        and denom.device == device
        and grad_losses.device == device
        and (bias is None or bias.device == device)
    )
    want_db = bool(needs_db and bias is not None)
    use_fp8 = bool(fp8_ce) and same_cuda and _fp8_ce_eligible(device, D)

    if (not has_triton_ce()) or (not same_cuda):
        # CPU fallback materializes w2 locally (graph-free inside the op) and folds
        # g_w2 into g_w when fuse_dw2_chain is set so output shapes match fake.
        if weight_h2 is None:
            w_f = weight.float()
            w_sq = w_f * w_f
            weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q.dtype)
        g_h, g_q, g_w, g_w2, g_c, g_b = _tiled_multi_quad_online_bwd_impl(
            grad_losses, h, q, weight, weight_h2, c_det,
            targets, lse, denom, ignore_index,
            needs_dh, needs_dq, needs_dw, (needs_dw2 or fuse_dw2_chain), needs_dc,
            z_loss_weight=float(z_loss_weight), bias=bias, needs_db=want_db,
        )
        if fuse_dw2_chain and needs_dw and not needs_dw2 and g_w2.numel() > 0:
            w_f = weight.float()
            g_w2_f = g_w2.float()
            colsum = g_w2_f.sum(dim=0, keepdim=True)
            g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / float(weight.shape[0])) * w_f * colsum).to(weight.dtype)
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        return g_h, g_q, g_w, g_w2, g_c, g_b

    if N == 0 or V == 0:
        return (
            torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
            torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            (
                torch.zeros((V, D), dtype=w2_dtype, device=device)
                if needs_dw2 else torch.empty((0,), dtype=w2_dtype, device=device)
            ),
            torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device),
            torch.zeros_like(bias) if (want_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(h[0], weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    if w2_mean is None or w2_mean.numel() == 0:
        w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_c = lse.contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_MULTI_FWD_DX_CONFIGS, "BLOCK_V"))
    even_n = _even_divisible(N, _config_axis_values(_MULTI_DW_CONFIGS, "BLOCK_N"))
    z_w = float(z_loss_weight)

    # Reuse forward's pre-quantized FP8 W/W2 and H/Q saved in ctx (zero 2x prequant).
    if use_fp8:
        if (
            w_fp8 is not None and w_fp8.numel() > 0
            and w_scale is not None and w_scale.numel() > 0
            and w2_fp8 is not None and w2_fp8.numel() > 0
            and w2_scale is not None and w2_scale.numel() > 0
        ):
            w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg = w_fp8, w_scale, w2_fp8, w2_scale
        else:
            w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg = _prequantize_fp8_w_w2(w_mm, w2_mean)
        if (
            h_fp8 is not None and h_fp8.numel() > 0
            and h_scale is not None and h_scale.numel() > 0
            and q_fp8 is not None and q_fp8.numel() > 0
            and q_scale is not None and q_scale.numel() > 0
        ):
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg = h_fp8, h_scale, q_fp8, q_scale
        else:
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg = _prequantize_fp8_hq(h_mm, q_mm)
        tma_elem_bytes = 1
        tma_w_tensor = w_fp8_arg
        tma_h_tensor = h_fp8_arg
        tma_q_tensor = q_fp8_arg
    else:
        w_fp8_arg, w2_fp8_arg = w_mm, w_mm
        w_scale_arg, w2_scale_arg = w2_mean, w2_mean
        h_fp8_arg, q_fp8_arg = h_mm, q_mm
        h_scale_arg, q_scale_arg = lse_c, lse_c
        tma_elem_bytes = 4 if use_ieee else 2
        tma_w_tensor = w_mm
        tma_h_tensor = h_mm
        tma_q_tensor = q_mm

    use_tma_dx = _can_use_tma_ce(device, tma_w_tensor, D, d_pad, tma_elem_bytes)
    use_tma_dw = (
        _can_use_tma_ce(device, tma_h_tensor, D, d_pad, tma_elem_bytes)
        and _can_use_tma_ce(device, tma_q_tensor, D, d_pad, tma_elem_bytes)
    )

    # Per-exit scales grad_losses[e] / denom, kept as an [E] fp32 buffer (zero host syncs).
    scale_buf = (grad_losses.float() / denom).contiguous()

    if needs_dh or needs_dq or needs_dc:
        dh = torch.empty_like(h, memory_format=torch.contiguous_format)
        dq = torch.empty_like(q, memory_format=torch.contiguous_format)
        dc_buf = torch.zeros((), dtype=torch.float32, device=device)
        grid_n = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
        cutlass_multi_quad_rbf_ce_dx_kernel[grid_n](
            h_mm, q_mm,
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg,
            w_mm, w2_mean, w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg,
            b_arg, t_c,
            lse_c, scale_buf,
            dh, dq, dc_buf,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            h_fp8_arg.stride(0), h_fp8_arg.stride(1),
            h_scale_arg.stride(0),
            w_mm.stride(0), w_mm.stride(1),
            w_fp8_arg.stride(0), w_fp8_arg.stride(1),
            lse_c.stride(0),
            dh.stride(0), dh.stride(1),
            dq.stride(0), dq.stride(1),
            ignore_index,
            z_w,
            N_BUCKET=n_bucket,
            E_EXITS=E,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEED_DC=needs_dc,
            FP8_MODE=use_fp8,
            PREQUANT_W=use_fp8,
            PREQUANT_HQ=use_fp8,
            USE_TMA=use_tma_dx,
        )
        g_h = dh if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = dq if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_c = (
            dc_buf.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        max_s = scale_buf.abs().max()
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r_buf = (scale_buf / safe_max).contiguous()
        safe_max = safe_max.contiguous()

        # Fused DW2 chain rule: the kernel folds 2*w*g_w2_dense - (2*w/V)*colsum into
        # dw_out and the host merges all exits' one-hot target terms plus their chain
        # rule into the single dw_fp32.index_add_. No [V, D] dw2_fp32 on the fused path.
        do_fuse = bool(fuse_dw2_chain and needs_dw and not needs_dw2)
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        dw2_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if (needs_dw2 and not do_fuse) else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db else torch.empty((1,), dtype=torch.float32, device=device)
        )
        if do_fuse:
            # Analytic [D] colsum of the full g_W2 summed over all exits:
            #   colsum[d] = c_det * 2*z_w*ln2 * sum_e sum_{n valid} scale_e * lse_e[n] * q[e, n, d]
            valid_mask0 = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            if z_w != 0.0:
                ln2 = 0.6931471805599453
                colsum = torch.zeros((D,), dtype=torch.float32, device=device)
                for e in range(E):
                    lse_m = torch.where(valid_mask0, lse_c[e], torch.zeros_like(lse_c[e]))
                    colsum = colsum + (q_mm[e].float() * (scale_buf[e] * lse_m).unsqueeze(-1)).sum(dim=0)
                colsum = (c_det_c * (2.0 * z_w * ln2) * colsum).contiguous()
            else:
                colsum = torch.zeros((D,), dtype=torch.float32, device=device)
        else:
            colsum = torch.empty((1,), dtype=torch.float32, device=device)

        try:
            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            num_sms = 188
        use_persistent = (
            os.environ.get("TRITON_CE_DISABLE_PERSISTENT_DW", "0") != "1"
            and V >= max(1, num_sms) * 128
        )

        def _grid_v(meta):
            bv = int(meta["BLOCK_V"])
            bn = int(meta["BLOCK_N"])
            ns = int(meta.get("num_stages", 2)) if isinstance(meta, dict) else int(getattr(meta, "num_stages", 2))
            est_smem = _estimate_ce_smem_bytes(
                bn, bv, d_pad, ns, tma_elem_bytes, is_dw=True, is_quad=True, e_exits=1
            )
            ctas_per_sm = 1 if est_smem > 49152 else 2
            if use_persistent:
                n_ctas, _ = wave_balanced_dw_grid(
                    V, bv, num_sms=num_sms, persistent=True, max_ctas_per_sm=ctas_per_sm
                )
                return (n_ctas,)
            # Non-persistent V-parallel wave balancing via split_v_wave_grid (auto/188 SMs).
            if V >= bv * 5:
                grid_v, _ = split_v_wave_grid(V, bv, num_sms=num_sms)
                return (grid_v, 5)
            return (triton.cdiv(V, bv),)

        tile_ctr = torch.zeros((1,), dtype=torch.int32, device=device)

        cutlass_multi_quad_rbf_ce_dw_kernel[_grid_v](
            h_mm, q_mm,
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg,
            w_mm, w2_mean, w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg,
            b_arg,
            lse_c, r_buf, safe_max,
            dw_fp32, dw2_fp32, db_fp32, colsum, tile_ctr,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            h_fp8_arg.stride(0), h_fp8_arg.stride(1),
            h_scale_arg.stride(0),
            w_mm.stride(0), w_mm.stride(1),
            w_fp8_arg.stride(0), w_fp8_arg.stride(1),
            lse_c.stride(0),
            dw_fp32.stride(0), dw_fp32.stride(1),
            dw2_fp32.stride(0), dw2_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            E_EXITS=E,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DW2=(needs_dw2 and not do_fuse),
            NEEDS_DB=want_db,
            FUSE_DW2=do_fuse,
            FP8_MODE=use_fp8,
            PREQUANT_W=use_fp8,
            PREQUANT_HQ=use_fp8,
            USE_TMA=use_tma_dw,
            PERSISTENT=use_persistent,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        vf = valid_mask.to(torch.float32)
        if needs_dw:
            if do_fuse:
                # Merged target term over all exits:
                #   dw_target + 2*w[t_n]*g_w2_target[t_n]
                #   = -(sum_e s_e*h_e + 2*c_det*w[t_n]*sum_e s_e*q_e) * vf
                w_t = w_mm[safe_t].float()
                sum_sh = None
                sum_sq = None
                for e in range(E):
                    term_h = scale_buf[e] * h_mm[e].float()
                    term_q = scale_buf[e] * q_mm[e].float()
                    sum_sh = term_h if sum_sh is None else (sum_sh + term_h)
                    sum_sq = term_q if sum_sq is None else (sum_sq + term_q)
                combined_neg = -(
                    sum_sh + 2.0 * c_det_c * w_t * sum_sq
                ) * vf.unsqueeze(-1)
            else:
                sum_sh = None
                for e in range(E):
                    term_h = scale_buf[e] * h_mm[e].float()
                    sum_sh = term_h if sum_sh is None else (sum_sh + term_h)
                combined_neg = -sum_sh * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if needs_dw2 and not do_fuse:
            sum_sq = None
            for e in range(E):
                term_q = scale_buf[e] * q_mm[e].float()
                sum_sq = term_q if sum_sq is None else (sum_sq + term_q)
            combined_neg2 = -sum_sq * (vf * c_det_c).unsqueeze(-1)
            dw2_fp32.index_add_(0, safe_t, combined_neg2)
            g_w2 = (
                dw2_fp32 if w2_dtype == torch.float32 else dw2_fp32.to(w2_dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        if want_db and bias is not None:
            scale_sum = scale_buf.sum()
            db_fp32.index_add_(0, safe_t, -(scale_sum * vf))
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=w2_dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


@_triton_multi_quad_rbf_ce_bwd_op.register_fake
def _triton_multi_quad_rbf_ce_bwd_fake(
    grad_losses: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    w2_mean: Optional[torch.Tensor] = None,
    fuse_dw2_chain: bool = False,
    fp8_ce: bool = False,
    w_fp8: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    w2_fp8: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    h_fp8: Optional[torch.Tensor] = None,
    h_scale: Optional[torch.Tensor] = None,
    q_fp8: Optional[torch.Tensor] = None,
    q_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    w2_dtype = weight_h2.dtype if weight_h2 is not None else q.dtype
    w2_shape = tuple(weight_h2.shape) if weight_h2 is not None else tuple(weight.shape)
    return (
        torch.empty_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=dev),
        torch.empty_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=dev),
        torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=dev),
        torch.empty(w2_shape, dtype=w2_dtype, device=dev) if needs_dw2 else torch.empty((0,), dtype=w2_dtype, device=dev),
        torch.empty_like(c_det) if needs_dc else torch.empty((0,), dtype=c_det.dtype, device=dev),
        torch.empty_like(bias) if (needs_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=dev),
    )


def _multi_quad_setup_context(ctx, inputs, output):
    h, q, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias, fp8_ce = inputs
    (
        _, lse, denom, w2_mean,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    ) = output
    ctx.save_for_backward(
        h, q, weight, weight_h2, c_det, targets, lse, denom, bias, w2_mean,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    )
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)
    ctx.fp8_ce = bool(fp8_ce)


def _multi_quad_backward(
    ctx,
    grad_losses,
    _g_lse,
    _g_denom,
    _g_w2m,
    _g_wf8=None,
    _g_wsc=None,
    _g_w2f8=None,
    _g_w2sc=None,
    _g_hf8=None,
    _g_hsc=None,
    _g_qf8=None,
    _g_qsc=None,
):
    (
        h, q, weight, weight_h2, c_det, targets, lse, denom, bias, w2_mean,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    ) = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dq = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])
    needs_dc = bool(ctx.needs_input_grad[4])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 8) and bool(ctx.needs_input_grad[8])
    if grad_losses is None or not (
        needs_dh or needs_dq or needs_dw or needs_dw2 or needs_dc or needs_db
    ):
        return (None,) * 10
    # weight_h2 is always f(weight) = w^2 - mean(w^2) in this codebase, so dL/dw must
    # include the chain-rule term through w2. Force the bwd op to compute g_w2 even
    # when weight_h2 was passed detached, then fold it into g_w and discard it.
    h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
    need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2
    mm_dtype = _matmul_dtype(h[0], weight)
    fuse_ok = _quad_ce_dw2_fuse_enabled(
        need_w2_for_chain, weight.dtype, mm_dtype, fp8_ce=bool(ctx.fp8_ce)
    )
    g_losses = grad_losses
    if g_losses is None:
        g_losses = torch.zeros((h.shape[0],), dtype=torch.float32, device=h.device)
    g_h, g_q, g_w, g_w2, g_c, g_b_out = _triton_multi_quad_rbf_ce_bwd_op(
        g_losses, h, q, weight, weight_h2, c_det, targets, lse, denom,
        ctx.ignore_index,
        needs_dh, needs_dq,
        needs_dw, (needs_dw2 or (need_w2_for_chain and not fuse_ok)), needs_dc,
        ctx.z_loss_weight, bias, needs_db,
        w2_mean if (w2_mean is not None and w2_mean.numel() > 0) else None,
        fuse_ok,
        bool(ctx.fp8_ce),
        w_fp8 if (w_fp8 is not None and w_fp8.numel() > 0) else None,
        w_scale if (w_scale is not None and w_scale.numel() > 0) else None,
        w2_fp8 if (w2_fp8 is not None and w2_fp8.numel() > 0) else None,
        w2_scale if (w2_scale is not None and w2_scale.numel() > 0) else None,
        h_fp8 if (h_fp8 is not None and h_fp8.numel() > 0) else None,
        h_scale if (h_scale is not None and h_scale.numel() > 0) else None,
        q_fp8 if (q_fp8 is not None and q_fp8.numel() > 0) else None,
        q_scale if (q_scale is not None and q_scale.numel() > 0) else None,
    )
    if need_w2_for_chain and g_w is not None and g_w2 is not None and g_w2.numel() > 0:
        w_f = weight.float()
        V = weight.shape[0]
        g_w2_f = g_w2.float()
        colsum = g_w2_f.sum(dim=0, keepdim=True)
        g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / V) * w_f * colsum).to(weight.dtype)
        g_w2 = None
    return (
        g_h if needs_dh else None,
        g_q if needs_dq else None,
        g_w if needs_dw else None,
        g_w2 if needs_dw2 else None,
        g_c if needs_dc else None,
        None,
        None,
        None,
        g_b_out if needs_db else None,
        None,
    )


_triton_multi_quad_rbf_ce_fwd_op.register_autograd(_multi_quad_backward, setup_context=_multi_quad_setup_context)


def online_fwd_dx_ce_ref(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    c_det: float | torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    block_n: int = 16,
    block_v: int = 32,
    alpha_override: Optional[float] = None,
    drop_zf: bool = False,
    flip_c_det: bool = False,
    drop_target: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact tiled CPU/PyTorch reference for `[B1]` online-softmax fused FWD+DX.

    Replays `_multi_quad_rbf_ce_online_fwd_dx_kernel` tile-for-tile with online base-2
    `(m, l, ah, aq)` rescaling across V-blocks, returning:
      `(losses [E], lse [E, N], denom (), dh_unit [E, N, D], dq_pre_unit [E, N, D])`.

    Mutant knobs (`alpha_override`, `drop_zf`, `flip_c_det`, `drop_target`) are strictly
    False/None by default and exist for adversarial mutant testing.
    """
    E, N, D = h.shape
    V, _ = weight.shape
    device = h.device
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    c_f = float(c_det.float()) if isinstance(c_det, torch.Tensor) else float(c_det)
    c_eff = -c_f if flip_c_det else c_f
    z_w = float(z_loss_weight)

    w_f = weight.float()
    w2_mean = (w_f * w_f).mean(dim=0)
    b_f = bias.float() if bias is not None else None
    t_long = targets if targets.dtype == torch.long else targets.long()
    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    denom = valid.sum().to(torch.float32).clamp(min=1.0)

    loss_tok = torch.zeros((E, N), dtype=torch.float32, device=device)
    lses = torch.full((E, N), float("inf"), dtype=torch.float32, device=device)
    dh_unit = torch.zeros((E, N, D), dtype=torch.float32, device=device)
    dq_pre_unit = torch.zeros((E, N, D), dtype=torch.float32, device=device)

    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        bn = n1 - n0
        m = torch.full((E, bn), float("-inf"), dtype=torch.float32, device=device)
        l = torch.zeros((E, bn), dtype=torch.float32, device=device)
        ah = torch.zeros((E, bn, D), dtype=torch.float32, device=device)
        aq = torch.zeros((E, bn, D), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_f[v0:v1]
            w2_tile = w_tile * w_tile - w2_mean
            b_tile = b_f[v0:v1] if b_f is not None else None
            for e in range(E):
                h_tile = h[e, n0:n1].float()
                q_tile = q[e, n0:n1].float()
                logits = h_tile @ w_tile.t() + c_eff * (q_tile @ w2_tile.t())
                if b_tile is not None:
                    logits = logits + b_tile.unsqueeze(0)
                m_blk = logits.max(dim=1).values * log2e
                m_new = torch.maximum(m[e], m_blk)
                if alpha_override is not None:
                    alpha = torch.full_like(m_new, float(alpha_override))
                else:
                    alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m[e] - m_new))
                p_unnorm = torch.exp2(logits * log2e - m_new.unsqueeze(1))
                l[e] = l[e] * alpha + p_unnorm.sum(dim=1)
                ah[e] = ah[e] * alpha.unsqueeze(1) + p_unnorm @ w_tile
                aq[e] = aq[e] * alpha.unsqueeze(1) + p_unnorm @ w2_tile
                m[e] = m_new

        v_n = valid[n0:n1]
        w_target = w_f[safe_t[n0:n1]]
        w2_target = w_target * w_target - w2_mean
        b_target = b_f[safe_t[n0:n1]] if b_f is not None else None
        for e in range(E):
            h_tile = h[e, n0:n1].float()
            q_tile = q[e, n0:n1].float()
            tlogit = (h_tile * w_target).sum(dim=1) + c_eff * (q_tile * w2_target).sum(dim=1)
            if b_target is not None:
                tlogit = tlogit + b_target
            lse = m[e] + torch.log2(l[e])
            lse_e = lse * ln2
            loss_i = torch.where(v_n, lse_e - tlogit + z_w * (lse_e * lse_e), torch.zeros_like(lse_e))
            loss_tok[e, n0:n1] = loss_i
            lses[e, n0:n1] = torch.where(v_n, lse, torch.full_like(lse, float("inf")))
            inv_l = torch.where(v_n & (l[e] > 0.0), 1.0 / l[e].clamp(min=1e-30), torch.zeros_like(l[e]))
            zf = torch.ones_like(lse_e) if drop_zf else torch.where(v_n, 1.0 + 2.0 * z_w * lse_e, torch.zeros_like(lse_e))
            norm_zf = (inv_l * zf).unsqueeze(1)
            if drop_target:
                dh_e = ah[e] * norm_zf
                dq_e = aq[e] * norm_zf
            else:
                dh_e = ah[e] * norm_zf - w_target
                dq_e = aq[e] * norm_zf - w2_target
            dh_unit[e, n0:n1] = torch.where(v_n.unsqueeze(1), dh_e, torch.zeros_like(dh_e))
            dq_pre_unit[e, n0:n1] = torch.where(v_n.unsqueeze(1), dq_e, torch.zeros_like(dq_e))

    losses = loss_tok.sum(dim=1) / denom
    return losses, lses, denom, dh_unit, dq_pre_unit


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_ce_online_fwd", mutates_args=())
def _triton_multi_quad_rbf_ce_online_fwd_op(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """[B1] Online-softmax fused FWD+DX op returning losses, lse, denom, w2_mean,
    dh_unit, dq_pre_unit, and 8 optional FP8 prequant tensors."""
    _ensure_triton_tma_allocator()
    if h.ndim != 3 or q.ndim != 3:
        raise ValueError(f"Expected 3D stacked h/q [E, N, D], got {tuple(h.shape)} / {tuple(q.shape)}")
    if h.shape != q.shape:
        raise ValueError(f"Shape mismatch: h {tuple(h.shape)} vs q {tuple(q.shape)}")
    E, N, D = h.shape
    V, _ = weight.shape
    device = h.device
    if E < 1:
        raise ValueError("Expected at least one exit")
    if E > _MAX_MULTI_EXITS:
        raise ValueError(
            f"multi-exit kernels support at most {_MAX_MULTI_EXITS} exits, got E={E}"
        )

    def _empty_fp8_tuple():
        return (
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and (weight_h2 is None or weight_h2.device == device)
        and c_det.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    use_fp8 = bool(fp8_ce) and same_cuda and _fp8_ce_eligible(device, D)
    if (not has_triton_ce()) or (not same_cuda):
        losses, lse, denom, dh_unit, dq_pre_unit = online_fwd_dx_ce_ref(
            h, q, weight, targets, c_det,
            bias=bias, ignore_index=ignore_index, z_loss_weight=float(z_loss_weight),
        )
        return (
            losses, lse, denom,
            torch.zeros((D,), dtype=torch.float32, device=device),
            dh_unit.to(h.dtype), dq_pre_unit.to(q.dtype),
            *_empty_fp8_tuple(),
        )

    if N == 0 or V == 0:
        return (
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.full((E, N), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.zeros((D,), dtype=torch.float32, device=device),
            torch.zeros_like(h),
            torch.zeros_like(q),
            *_empty_fp8_tuple(),
        )

    mm_dtype = _matmul_dtype(h[0], weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_MULTI_FWD_DX_CONFIGS, "BLOCK_V"))

    lse = torch.empty((E, N), dtype=torch.float32, device=device)
    loss_tok = torch.empty((E, N), dtype=torch.float32, device=device)
    dh_unit = torch.empty_like(h, memory_format=torch.contiguous_format)
    dq_pre_unit = torch.empty_like(q, memory_format=torch.contiguous_format)

    if use_fp8:
        w_fp8, w_scale, w2_fp8, w2_scale = _prequantize_fp8_w_w2(w_mm, w2_mean)
        h_fp8, h_scale, q_fp8, q_scale = _prequantize_fp8_hq(h_mm, q_mm)
        w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg = w_fp8, w_scale, w2_fp8, w2_scale
        h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg = h_fp8, h_scale, q_fp8, q_scale
        tma_w_tensor = w_fp8
        tma_elem_bytes = 1
    else:
        w_fp8, w_scale, w2_fp8, w2_scale, h_fp8, h_scale, q_fp8, q_scale = _empty_fp8_tuple()
        w_fp8_arg, w2_fp8_arg = w_mm, w_mm
        w_scale_arg, w2_scale_arg = w2_mean, w2_mean
        h_fp8_arg, q_fp8_arg = h_mm, q_mm
        h_scale_arg, q_scale_arg = lse, lse
        tma_w_tensor = w_mm
        tma_elem_bytes = 4 if use_ieee else 2

    use_tma_fwd = _can_use_tma_ce(device, tma_w_tensor, D, d_pad, tma_elem_bytes)

    try:
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        num_sms = 188
    split_v = _choose_online_split_v(N, V, e_exits=E, num_sms=num_sms)

    if split_v > 1:
        v_chunk = ((V + split_v - 1) // split_v + 255) // 256 * 256
        even_v_split = (
            _even_divisible(v_chunk, _config_axis_values(_MULTI_FWD_DX_CONFIGS, "BLOCK_V"))
            and _even_divisible(V, _config_axis_values(_MULTI_FWD_DX_CONFIGS, "BLOCK_V"))
        )
        m_part = torch.empty((split_v, E, N), dtype=torch.float32, device=device)
        l_part = torch.empty((split_v, E, N), dtype=torch.float32, device=device)
        ah_part = torch.empty((split_v, E, N, D), dtype=torch.float32, device=device)
        aq_part = torch.empty((split_v, E, N, D), dtype=torch.float32, device=device)
        tlogit = torch.empty((E, N), dtype=torch.float32, device=device)

        grid_splitv = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), split_v)
        _multi_quad_rbf_ce_online_fwd_dx_splitv_kernel[grid_splitv](
            h_mm, q_mm,
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg,
            w_mm, w2_mean, w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg,
            b_arg, t_c,
            m_part, l_part, ah_part, aq_part, tlogit,
            N, V, D, v_chunk,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            h_fp8_arg.stride(0), h_fp8_arg.stride(1),
            h_scale_arg.stride(0),
            w_mm.stride(0), w_mm.stride(1),
            w_fp8_arg.stride(0), w_fp8_arg.stride(1),
            m_part.stride(0), m_part.stride(1),
            ah_part.stride(0), ah_part.stride(1), ah_part.stride(2),
            tlogit.stride(0),
            ignore_index,
            N_BUCKET=n_bucket,
            SPLIT_V=split_v,
            E_EXITS=E,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v_split,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            FP8_MODE=use_fp8,
            PREQUANT_W=use_fp8,
            PREQUANT_HQ=use_fp8,
            USE_TMA=use_tma_fwd,
        )
        merge_bn = 64 if d_pad <= 64 else (32 if d_pad <= 128 else 16)
        _multi_quad_rbf_ce_online_fwd_dx_splitv_merge_kernel[(E, triton.cdiv(N, merge_bn))](
            m_part, l_part, ah_part, aq_part, tlogit,
            w_mm, w2_mean, t_c,
            lse, loss_tok, dh_unit, dq_pre_unit,
            N, V, D,
            m_part.stride(0), m_part.stride(1),
            ah_part.stride(0), ah_part.stride(1), ah_part.stride(2),
            tlogit.stride(0),
            w_mm.stride(0), w_mm.stride(1),
            lse.stride(0), loss_tok.stride(0),
            dh_unit.stride(0), dh_unit.stride(1),
            dq_pre_unit.stride(0), dq_pre_unit.stride(1),
            ignore_index,
            float(z_loss_weight),
            SPLIT_V=split_v,
            D_PAD=d_pad,
            EVEN_D=even_d,
            BLOCK_N=merge_bn,
            PROB_SCALE=prob_scale,
            FP8_MODE=use_fp8,
            num_warps=4,
        )
    else:
        grid = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
        _multi_quad_rbf_ce_online_fwd_dx_kernel[grid](
            h_mm, q_mm,
            h_fp8_arg, h_scale_arg, q_fp8_arg, q_scale_arg,
            w_mm, w2_mean, w_fp8_arg, w_scale_arg, w2_fp8_arg, w2_scale_arg,
            b_arg, t_c,
            lse, loss_tok,
            dh_unit, dq_pre_unit,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            h_fp8_arg.stride(0), h_fp8_arg.stride(1),
            h_scale_arg.stride(0),
            w_mm.stride(0), w_mm.stride(1),
            w_fp8_arg.stride(0), w_fp8_arg.stride(1),
            lse.stride(0), loss_tok.stride(0),
            dh_unit.stride(0), dh_unit.stride(1),
            dq_pre_unit.stride(0), dq_pre_unit.stride(1),
            ignore_index,
            float(z_loss_weight),
            N_BUCKET=n_bucket,
            E_EXITS=E,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            FP8_MODE=use_fp8,
            PREQUANT_W=use_fp8,
            PREQUANT_HQ=use_fp8,
            USE_TMA=use_tma_fwd,
        )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    losses = loss_tok.sum(dim=1) / denom
    return (
        losses, lse, denom, w2_mean,
        dh_unit, dq_pre_unit,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    )


@_triton_multi_quad_rbf_ce_online_fwd_op.register_fake
def _triton_multi_quad_rbf_ce_online_fwd_fake(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: Optional[torch.Tensor],
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
):
    base = _triton_multi_quad_rbf_ce_fwd_fake(
        h, q, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias, fp8_ce
    )
    losses, lse, denom, w2_mean = base[:4]
    fp8_rest = base[4:]
    return (losses, lse, denom, w2_mean, torch.empty_like(h), torch.empty_like(q), *fp8_rest)


def _multi_quad_online_setup_context(ctx, inputs, output):
    h, q, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias, fp8_ce = inputs
    (
        _, lse, denom, w2_mean,
        dh_unit, dq_pre_unit,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    ) = output
    ctx.save_for_backward(
        h, q, weight, weight_h2, c_det, targets, lse, denom, bias, w2_mean,
        dh_unit, dq_pre_unit,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    )
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)
    ctx.fp8_ce = bool(fp8_ce)


def _multi_quad_online_backward(
    ctx,
    grad_losses,
    _g_lse,
    _g_denom,
    _g_w2m,
    _g_dh_unit=None,
    _g_dq_unit=None,
    _g_wf8=None,
    _g_wsc=None,
    _g_w2f8=None,
    _g_w2sc=None,
    _g_hf8=None,
    _g_hsc=None,
    _g_qf8=None,
    _g_qsc=None,
):
    (
        h, q, weight, weight_h2, c_det, targets, lse, denom, bias, w2_mean,
        dh_unit, dq_pre_unit,
        w_fp8, w_scale, w2_fp8, w2_scale,
        h_fp8, h_scale, q_fp8, q_scale,
    ) = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dq = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])
    needs_dc = bool(ctx.needs_input_grad[4])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 8) and bool(ctx.needs_input_grad[8])
    if grad_losses is None or not (
        needs_dh or needs_dq or needs_dw or needs_dw2 or needs_dc or needs_db
    ):
        return (None,) * 10

    # Zero full-vocab DX launch: scale online-computed dh_unit / dq_pre_unit in O(E*N*D).
    scale_buf = grad_losses.float() / denom
    scale_3d = scale_buf.view(-1, 1, 1)
    c_f = c_det.float()
    g_h = (dh_unit.float() * scale_3d).to(h.dtype) if needs_dh else None
    g_q = (dq_pre_unit.float() * (c_f * scale_3d)).to(q.dtype) if needs_dq else None
    g_c = (
        ((q.float() * dq_pre_unit.float()).sum(dim=(1, 2)) * scale_buf)
        .sum()
        .reshape(c_det.shape)
        .to(c_det.dtype)
        if needs_dc
        else None
    )

    g_w = None
    g_w2 = None
    g_b_out = None
    if needs_dw or needs_dw2 or needs_db:
        h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
        need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2
        mm_dtype = _matmul_dtype(h[0], weight)
        fuse_ok = _quad_ce_dw2_fuse_enabled(
            need_w2_for_chain, weight.dtype, mm_dtype, fp8_ce=bool(ctx.fp8_ce)
        )
        _, _, g_w_raw, g_w2_raw, _, g_b_raw = _triton_multi_quad_rbf_ce_bwd_op(
            grad_losses, h, q, weight, weight_h2, c_det, targets, lse, denom,
            ctx.ignore_index,
            False, False,
            needs_dw, (needs_dw2 or (need_w2_for_chain and not fuse_ok)), False,
            ctx.z_loss_weight, bias, needs_db,
            w2_mean if (w2_mean is not None and w2_mean.numel() > 0) else None,
            fuse_ok,
            bool(ctx.fp8_ce),
            w_fp8 if (w_fp8 is not None and w_fp8.numel() > 0) else None,
            w_scale if (w_scale is not None and w_scale.numel() > 0) else None,
            w2_fp8 if (w2_fp8 is not None and w2_fp8.numel() > 0) else None,
            w2_scale if (w2_scale is not None and w2_scale.numel() > 0) else None,
            h_fp8 if (h_fp8 is not None and h_fp8.numel() > 0) else None,
            h_scale if (h_scale is not None and h_scale.numel() > 0) else None,
            q_fp8 if (q_fp8 is not None and q_fp8.numel() > 0) else None,
            q_scale if (q_scale is not None and q_scale.numel() > 0) else None,
        )
        if need_w2_for_chain and g_w_raw.numel() > 0 and g_w2_raw.numel() > 0:
            w_f = weight.float()
            V = weight.shape[0]
            g_w2_f = g_w2_raw.float()
            colsum = g_w2_f.sum(dim=0, keepdim=True)
            g_w = (g_w_raw.float() + 2.0 * w_f * g_w2_f - (2.0 / V) * w_f * colsum).to(weight.dtype)
            g_w2 = None
        else:
            g_w = g_w_raw if needs_dw else None
            g_w2 = g_w2_raw if needs_dw2 else None
        g_b_out = g_b_raw if needs_db else None

    return (
        g_h, g_q, g_w, g_w2, g_c,
        None, None, None,
        g_b_out, None,
    )


_triton_multi_quad_rbf_ce_online_fwd_op.register_autograd(
    _multi_quad_online_backward, setup_context=_multi_quad_online_setup_context
)


def triton_quad_rbf_multi_cross_entropy(
    hidden_embs: torch.Tensor,
    quad_embs: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    fp8_ce: bool = False,
    online_fwd_dx: Optional[bool] = None,
) -> torch.Tensor:
    """Single-pass multi-exit fused Signed Hermite-2 Quad-RBF + CE streaming `weight` ONCE.

    `hidden_embs` / `quad_embs` are stacked [E, N, D] (or [E, B, T, D]) exit
    embeddings sharing (weight, targets, bias, c_det). Returns the per-exit mean
    losses as an [E] fp32 tensor, matching E independent calls to
    `triton_quad_rbf_cross_entropy`, while streaming the [V, D] vocab weight
    matrix once per forward/dX/dW pass for all E exits (w2 is rebuilt in
    registers from W and the tiny [D] column-mean vector, so no [V, D] W2 tensor
    ever crosses HBM). Registered as torch.library.custom_op so it traces cleanly
    through torch.compile. Falls back to the exact tiled PyTorch reference on CPU
    or when Triton is unavailable.

    `[B1]` online-softmax fused FWD+DX is ON by default (saves 1 full logit pass
    in backward); pass `online_fwd_dx=False` or set `TRITON_CE_ONLINE_FWD_DX=0`
    to disable for A/B benchmarking (`=1` forces on).

    `fp8_ce=True` opts into the shared-scale e4m3 FP8 tensor-core path (1-pass fused
    W/W2 and H/Q prequant saved in ctx, shared row scales halving logit accumulators
    and p-quant ALU, reciprocal multiply, FUSE_DW2=True, fp32 accumulation). Default
    False keeps full bf16/fp16/fp32 numerics.
    """
    if hidden_embs.ndim < 2 or quad_embs.ndim < 2:
        raise ValueError(
            f"Expected stacked exit embeddings [..., N, D], got {tuple(hidden_embs.shape)} / {tuple(quad_embs.shape)}"
        )
    E = hidden_embs.shape[0]
    h = hidden_embs.reshape(E, -1, hidden_embs.shape[-1])
    q = quad_embs.reshape(E, -1, quad_embs.shape[-1])
    t = targets.reshape(-1)
    if h.shape != q.shape:
        raise ValueError(f"Shape mismatch: h {tuple(h.shape)} vs q {tuple(q.shape)}")
    if c_det is None:
        raise ValueError("triton_quad_rbf_multi_cross_entropy requires c_det")
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h.device)
    use_online = _resolve_online_fwd_dx(online_fwd_dx) and torch.is_grad_enabled()
    if use_online:
        return _triton_multi_quad_rbf_ce_online_fwd_op(
            h.contiguous(), q.contiguous(), weight, weight_h2, c_det, t,
            int(ignore_index), float(z_loss_weight), bias, bool(fp8_ce),
        )[0]
    losses = _triton_multi_quad_rbf_ce_fwd_op(
        h.contiguous(), q.contiguous(), weight, weight_h2, c_det, t,
        int(ignore_index), float(z_loss_weight), bias, bool(fp8_ce),
    )[0]
    return losses


def fp8_ce_shared_block32_ref(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    c_det: float | torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    p_block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """[F3] Exact CPU reference for shared-scale e4m3 + block-32 e4m3 FP8-CE (never e5m2 on p).

    Quantizes (H, Q) with a single shared row scale `s_hq`, (W, W2) with a single shared
    row scale `s_w`, and softmax probabilities `p` with block-32 `float8_e4m3fn` (never
    e5m2). Returns `(losses [E], dH [E,N,D], dQ [E,N,D], dW [V,D], dB [V] or None)`.
    """
    E, N, D = h.shape
    V, _ = weight.shape
    c_f = float(c_det.float()) if isinstance(c_det, torch.Tensor) else float(c_det)
    z_w = float(z_loss_weight)

    mm_dtype = _matmul_dtype(h[0], weight) if h.numel() > 0 else weight.dtype
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    # P2-10: match production `_quad_w2_mean(weight, mm_dtype)` dtype semantics.
    w2_mean = _quad_w2_mean(weight, mm_dtype, h.device)
    w_f = w_mm.float()
    w_fp8, w_sc, w2_fp8, _ = _prequantize_fp8_w_w2(w_mm, w2_mean, shared_scale=True)
    h_fp8, h_sc, q_fp8, _ = _prequantize_fp8_hq(h, q, shared_scale=True)

    w_q = w_fp8.float() * w_sc.unsqueeze(1)
    w2_q = w2_fp8.float() * w_sc.unsqueeze(1)
    h_q = h_fp8.float() * h_sc.unsqueeze(-1)
    q_q = q_fp8.float() * h_sc.unsqueeze(-1)

    t_long = targets if targets.dtype == torch.long else targets.long()
    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    vf = valid.to(torch.float32)

    losses = torch.zeros((E,), dtype=torch.float32, device=h.device)
    dh = torch.zeros((E, N, D), dtype=torch.float32, device=h.device)
    dq = torch.zeros((E, N, D), dtype=torch.float32, device=h.device)
    dw = torch.zeros((V, D), dtype=torch.float32, device=h.device)
    dw2 = torch.zeros((V, D), dtype=torch.float32, device=h.device)
    db = torch.zeros((V,), dtype=torch.float32, device=h.device) if bias is not None else None
    b_f = bias.float() if bias is not None else None

    for e in range(E):
        logits = h_q[e] @ w_q.t() + c_f * (q_q[e] @ w2_q.t())
        if b_f is not None:
            logits = logits + b_f.unsqueeze(0)
        lse = torch.logsumexp(logits, dim=-1)
        tlogit = logits.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
        loss_tok = torch.where(valid, lse - tlogit + z_w * (lse * lse), torch.zeros_like(lse))
        losses[e] = loss_tok.sum() / denom

        p = torch.softmax(logits, dim=-1)
        zf = torch.where(valid, 1.0 + 2.0 * z_w * lse, torch.zeros_like(lse))
        p_eff = (p * zf.unsqueeze(1)) / denom
        # Block-32 e4m3 quantization on p (never e5m2!).
        p_blk_fp8, p_blk_sc = quantize_block32_e4m3(p_eff, block_size=p_block_size)
        p_dq = dequantize_block32_e4m3(p_blk_fp8, p_blk_sc, block_size=p_block_size)

        w_t = w_f[safe_t]
        w2_t = w_t * w_t - w2_mean.unsqueeze(0)
        dh[e] = p_dq @ w_q - (vf / denom).unsqueeze(1) * w_t
        dq[e] = c_f * (p_dq @ w2_q - (vf / denom).unsqueeze(1) * w2_t)

        # Transpose block-32 e4m3 on p for dW/dW2.
        pt_fp8, pt_sc = quantize_block32_e4m3(p_eff.t().contiguous(), block_size=p_block_size)
        pt_dq = dequantize_block32_e4m3(pt_fp8, pt_sc, block_size=p_block_size)
        dw = dw + pt_dq @ h_q[e]
        dw2 = dw2 + c_f * (pt_dq @ q_q[e])
        dw.index_add_(0, safe_t, -(vf / denom).unsqueeze(1) * h[e].float())
        dw2.index_add_(0, safe_t, -(vf * c_f / denom).unsqueeze(1) * q[e].float())
        if db is not None:
            db = db + p_eff.sum(dim=0)
            db.index_add_(0, safe_t, -(vf / denom))

    colsum = dw2.sum(dim=0, keepdim=True)
    dw = dw + 2.0 * w_f * dw2 - (2.0 / float(V)) * w_f * colsum
    return losses, dh, dq, dw, db


# ---------------------------------------------------------------------------
# Pass-2 capability helpers (TMA descriptors, split-v wave balancing)
# ---------------------------------------------------------------------------


def has_tma_descriptors(device: Optional[torch.device] = None) -> bool:
    """True when Triton exposes `tl.make_tensor_descriptor` AND the target CUDA
    device supports hardware TMA (Hopper sm_90 / Blackwell sm_100, sm_120).

    Cleanly returns False on sm_86 (Ampere / RTX 3080, no TMA hardware), CPU, or
    older Triton versions without `tl.make_tensor_descriptor`.
    """
    if not (HAS_TRITON and hasattr(tl, "make_tensor_descriptor")):
        return False
    if not torch.cuda.is_available():
        return False
    if device is not None:
        if not isinstance(device, torch.device) or device.type != "cuda":
            return False
        try:
            return tuple(torch.cuda.get_device_capability(device)) >= (9, 0)
        except Exception:
            return False
    try:
        return tuple(torch.cuda.get_device_capability()) >= (9, 0)
    except Exception:
        return False


def split_v_wave_grid(
    v: int,
    block_v: int,
    num_sms: Optional[int] = None,
    split_v: Optional[int] = 5,
) -> Tuple[int, int]:
    """Split-v wave-balancing grid for V-parallel kernels on sm_120 (auto / 188 SMs).

    When `num_sms is None`, auto-detects the active CUDA device's SM count and falls
    back to `188` (Blackwell G4 RTX PRO 6000). For Qwen V=248,320 = 5 * 49,664,
    `split_v=5` splits the vocab into 5 equal chunks so each chunk maps cleanly across
    SM waves (`49,664 / block_v` programs per chunk). Passing `split_v=None` auto-picks
    a wave-aligned split factor in `[1, 8]` for the given `(v, block_v, num_sms)`.
    Returns `(grid_v, chunk_rows)` where `chunk_rows = ceil(V / split_v)` rounded up
    to a multiple of `block_v`, and `grid_v = cdiv(chunk_rows, block_v)` programs per
    chunk (launch grid `(grid_v, split_v)`).
    """
    if num_sms is None:
        if torch.cuda.is_available():
            try:
                num_sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
            except Exception:
                num_sms = 188
        else:
            num_sms = 188
    sms = max(1, int(num_sms))
    if split_v is None:
        total_tiles = (max(1, int(v)) + int(block_v) - 1) // int(block_v)
        if int(v) == 248320 and sms >= 170:
            eff_split = 5
        else:
            # Pick split factor in [1..8] minimizing wave tail on `sms`.
            best_s = 1
            best_waste = float("inf")
            for cand in range(1, 9):
                c_rows = ((int(v) + cand - 1) // cand + int(block_v) - 1) // int(block_v) * int(block_v)
                gv = (c_rows + int(block_v) - 1) // int(block_v)
                ctas = gv * cand
                rem = ctas % sms
                waste = 0.0 if rem == 0 else float(sms - rem) / float(ctas)
                if waste < best_waste - 1e-9:
                    best_waste = waste
                    best_s = cand
            eff_split = best_s
    else:
        eff_split = int(split_v)
        if eff_split < 1:
            raise ValueError(f"split_v must be >= 1, got {split_v}")
    chunk_rows = ((v + eff_split - 1) // eff_split + block_v - 1) // block_v * block_v
    grid_v = (chunk_rows + block_v - 1) // block_v
    return grid_v, chunk_rows


def multi_exit_fwd_indexing_ref(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    c_det: float,
    ignore_index: int = -100,
    block_n: int = 16,
    block_v: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU emulation of the multi-exit fwd kernel's indexing (v4 pass 2 tests).

    Replays the kernel's tile loops exactly: N-blocks over tokens, V-blocks over
    the vocab with online base-2 LSE per exit, then the shared target-row gather.
    Returns (per-token losses [E, N], base-2 LSE [E, N]) computed with the same
    tiling/order as `_multi_quad_rbf_ce_fwd_kernel` so indexing bugs (strides,
    masks, exit offsets) show up as numerical mismatches without a GPU.
    """
    E, N, D = h.shape
    V, _ = weight.shape
    device = h.device
    if E < 1:
        raise ValueError("Expected at least one exit")
    if E > _MAX_MULTI_EXITS:
        raise ValueError(
            f"multi-exit kernels support at most {_MAX_MULTI_EXITS} exits, got E={E}"
        )
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    w_f = weight.float()
    w2_mean = (w_f * w_f).mean(dim=0)
    t_long = targets if targets.dtype == torch.long else targets.long()
    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)

    losses = torch.zeros((E, N), dtype=torch.float32, device=device)
    lses = torch.full((E, N), float("inf"), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        m = torch.full((E, n1 - n0), float("-inf"), dtype=torch.float32, device=device)
        l = torch.zeros((E, n1 - n0), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_f[v0:v1]
            w2_tile = w_tile * w_tile - w2_mean
            v_mask = torch.arange(v0, v1, device=device) < V
            for e in range(E):
                h_tile = h[e, n0:n1].float()
                q_tile = q[e, n0:n1].float()
                logits = h_tile @ w_tile.t() + c_det * (q_tile @ w2_tile.t())
                logits = torch.where(v_mask.unsqueeze(0), logits, torch.full_like(logits, float("-inf")))
                l_2 = logits * log2e
                m_new = torch.maximum(m[e], l_2.max(dim=1).values)
                alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m[e] - m_new))
                l[e] = l[e] * alpha + torch.exp2(l_2 - m_new.unsqueeze(1)).sum(dim=1)
                m[e] = m_new
        # Shared target-row gather (same W row for all exits).
        w_target = w_f[safe_t[n0:n1]]
        w2_target = w_target * w_target - w2_mean
        for e in range(E):
            h_tile = h[e, n0:n1].float()
            q_tile = q[e, n0:n1].float()
            tlogit = (h_tile * w_target).sum(dim=1) + c_det * (q_tile * w2_target).sum(dim=1)
            lse = m[e] + torch.log2(l[e])
            lse_e = lse * ln2
            loss_i = torch.where(valid[n0:n1], lse_e - tlogit, torch.zeros_like(lse_e))
            losses[e, n0:n1] = loss_i
            lses[e, n0:n1] = torch.where(valid[n0:n1], lse, torch.full_like(lse, float("inf")))
    return losses, lses


def split_v_ce_fwd_ref(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    split_v: int = 4,
    q: Optional[torch.Tensor] = None,
    c_det: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    block_v: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic CPU reference of the 2D split-V CE forward + merge kernels.

    Preserves the exact base-2 `lse_2` + `+inf` ignored-token sentinel contract.
    """
    if split_v < 1:
        raise ValueError(f"split_v must be >= 1, got {split_v}")
    N, D = h.shape
    V = weight.shape[0]
    device = h.device
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    w_f = weight.float()
    h_f = h.float()
    q_f = q.float() if q is not None else None
    w2_mean = (w_f * w_f).mean(dim=0, keepdim=True) if q_f is not None else None
    b_f = bias.float() if bias is not None else None

    v_chunk = (V + split_v - 1) // split_v
    m_part = torch.full((split_v, N), float("-inf"), dtype=torch.float32, device=device)
    l_part = torch.zeros((split_v, N), dtype=torch.float32, device=device)

    for s in range(split_v):
        v_lo = s * v_chunk
        v_hi = min(V, v_lo + v_chunk)
        m_i = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((N,), dtype=torch.float32, device=device)
        for v0 in range(v_lo, v_hi, block_v):
            v1 = min(v0 + block_v, v_hi)
            w_tile = w_f[v0:v1]
            if q_f is not None and w2_mean is not None:
                w2_tile = w_tile * w_tile - w2_mean
                quad_logits = q_f @ w2_tile.t()
                logits = h_f @ w_tile.t() + float(c_det) * quad_logits
            else:
                logits = h_f @ w_tile.t()
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            l_2 = logits * log2e
            m_new = torch.maximum(m_i, l_2.max(dim=1).values)
            alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_i - m_new))
            l_i = l_i * alpha + torch.exp2(l_2 - m_new.unsqueeze(1)).sum(dim=1)
            m_i = m_new
        m_part[s] = m_i
        l_part[s] = l_i

    # Deterministic merge over s = 0 .. split_v - 1.
    m_acc = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
    l_acc = torch.zeros((N,), dtype=torch.float32, device=device)
    for s in range(split_v):
        m_s = m_part[s]
        l_s = l_part[s]
        m_new = torch.maximum(m_acc, m_s)
        alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_acc - m_new))
        beta = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_s - m_new))
        l_acc = l_acc * alpha + l_s * beta
        m_acc = m_new

    t_c = targets.long()
    valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
    w_target = w_f[safe_t]
    target_logit = (h_f * w_target).sum(dim=1)
    if q_f is not None and w2_mean is not None:
        w2_target = w_target * w_target - w2_mean
        target_logit = target_logit + float(c_det) * (q_f * w2_target).sum(dim=1)
    if b_f is not None:
        target_logit = target_logit + b_f[safe_t]

    lse_2 = m_acc + torch.log2(l_acc)
    lse = lse_2 * ln2
    loss_per_tok = torch.where(
        valid, lse - target_logit + float(z_loss_weight) * (lse * lse), torch.zeros_like(lse)
    )
    lse_2_store = torch.where(valid, lse_2, torch.full_like(lse_2, float("inf")))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2_store, denom


def split_v_ce_dx_ref(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    *,
    split_v: int = 4,
    q: Optional[torch.Tensor] = None,
    c_det: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    block_v: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Deterministic CPU reference of the 2D split-V CE dX + merge kernels."""
    if split_v < 1:
        raise ValueError(f"split_v must be >= 1, got {split_v}")
    N, D = h.shape
    V = weight.shape[0]
    device = h.device
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    w_f = weight.float()
    h_f = h.float()
    q_f = q.float() if q is not None else None
    w2_mean = (w_f * w_f).mean(dim=0, keepdim=True) if q_f is not None else None
    b_f = bias.float() if bias is not None else None

    v_chunk = (V + split_v - 1) // split_v
    dh_part = torch.zeros((split_v, N, D), dtype=torch.float32, device=device)
    dq_part = torch.zeros((split_v, N, D), dtype=torch.float32, device=device) if q_f is not None else None

    for s in range(split_v):
        v_lo = s * v_chunk
        v_hi = min(V, v_lo + v_chunk)
        for v0 in range(v_lo, v_hi, block_v):
            v1 = min(v0 + block_v, v_hi)
            w_tile = w_f[v0:v1]
            if q_f is not None and w2_mean is not None:
                w2_tile = w_tile * w_tile - w2_mean
                logits = h_f @ w_tile.t() + float(c_det) * (q_f @ w2_tile.t())
            else:
                logits = h_f @ w_tile.t()
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            probs = torch.exp2(logits * log2e - lse_2.unsqueeze(1))
            dh_part[s] += probs @ w_tile
            if dq_part is not None and q_f is not None and w2_mean is not None:
                dq_part[s] += probs @ (w_tile * w_tile - w2_mean)

    dh_acc = dh_part.sum(dim=0)
    dq_acc = dq_part.sum(dim=0) if dq_part is not None else None

    t_c = targets.long()
    valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
    w_target = w_f[safe_t]
    z_factor = torch.where(valid, 1.0 + 2.0 * float(z_loss_weight) * (lse_2 * ln2), torch.zeros_like(lse_2))
    scale = grad_output.float() / denom

    dh = torch.where(valid.unsqueeze(1), (dh_acc * z_factor.unsqueeze(1) - w_target) * scale, torch.zeros_like(dh_acc))
    if dq_acc is not None and q_f is not None and w2_mean is not None:
        w2_target = w_target * w_target - w2_mean
        dq = torch.where(
            valid.unsqueeze(1),
            (float(c_det) * dq_acc * z_factor.unsqueeze(1) - float(c_det) * w2_target) * scale,
            torch.zeros_like(dq_acc),
        )
        dc_dense = (q_f * dq_acc).sum(dim=1) * z_factor
        dc_target = (q_f * w2_target).sum(dim=1)
        dc = torch.where(valid, (dc_dense - dc_target) * scale, torch.zeros_like(dc_dense)).sum()
        return dh.to(h.dtype), dq.to(q.dtype), dc
    return dh.to(h.dtype), None, None


# ---------------------------------------------------------------------------
# [C2] Fused per-token linear / Quad-RBF logprob (+ optional entropy)
# Public API: `fused_linear_logprob`, re-exported from losses.py.
# ---------------------------------------------------------------------------


def _lp_mm_dtype(h: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if h.dtype == torch.float64 or weight.dtype == torch.float64:
        return torch.float64
    return _matmul_dtype(h, weight)


def _lp_acc_dtype(mm_dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if mm_dtype == torch.float64 else torch.float32


def _lp_quad_w2(weight: torch.Tensor, mm_dtype: torch.dtype) -> torch.Tensor:
    if mm_dtype == torch.float64:
        w64 = weight.to(torch.float64)
        w_sq = w64 * w64
        return w_sq - w_sq.mean(dim=0, keepdim=True)
    w_f = weight.float()
    w_sq = w_f * w_f
    return (w_sq - w_sq.mean(dim=0, keepdim=True)).to(mm_dtype)


class _ChunkedLinearLogprobFunction(torch.autograd.Function):
    """Exact CPU/chunked reference for `fused_linear_logprob`.

    Forward/backward stream `chunk_size` tokens at a time with O(chunk_size * V)
    transient memory and never materialize full `[N, V]` logits. Supports the
    standard linear head, optional vocab bias, optional Quad-RBF `c_det * <q, w2>`
    term (`w2 = w^2 - mean(w^2)`), arbitrary temperature, ignore_index and
    optional exact entropy `-sum p log p` (all natural-log units).
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: Optional[torch.Tensor],
        quad_q: Optional[torch.Tensor],
        c_det: Optional[torch.Tensor],
        temperature: float,
        ignore_index: int,
        chunk_size: int,
        return_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if h.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError(
                f"Expected 2D h/weight and 1D targets, got {tuple(h.shape)}, "
                f"{tuple(weight.shape)}, {tuple(targets.shape)}"
            )
        if h.shape[1] != weight.shape[1]:
            raise ValueError("Embedding dim mismatch between h and weight")
        if targets.shape[0] != h.shape[0]:
            raise ValueError(
                f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs h.shape[0]={h.shape[0]}"
            )
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
            raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")
        if quad_q is not None and c_det is None:
            raise ValueError(
                "quad_hidden was provided without c_det; pass c_det explicitly"
            )
        has_quad = quad_q is not None and c_det is not None
        if quad_q is not None and quad_q.shape != h.shape:
            raise ValueError(f"quad_hidden shape {tuple(quad_q.shape)} != hidden shape {tuple(h.shape)}")

        N, D = h.shape
        V = weight.shape[0]
        device = h.device
        t = targets if targets.dtype == torch.long else targets.long()
        mm_dtype = _lp_mm_dtype(h, weight)
        acc_dtype = _lp_acc_dtype(mm_dtype)
        cs = max(1, int(chunk_size))
        inv_t = 1.0 / float(temperature)

        logp = torch.zeros((N,), dtype=acc_dtype, device=device)
        ent = torch.zeros((N,), dtype=acc_dtype, device=device)
        lse_all = torch.full((N,), float("inf"), dtype=acc_dtype, device=device)
        if N == 0 or V == 0:
            ctx.save_for_backward(h, weight, t, bias, quad_q, c_det, lse_all, ent)
            ctx.temperature = float(temperature)
            ctx.ignore_index = int(ignore_index)
            ctx.chunk_size = cs
            ctx.has_quad = has_quad
            ctx.return_entropy = bool(return_entropy)
            return logp, ent

        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
        h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
        q_mm = (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)) if has_quad else None
        w2_mm = _lp_quad_w2(weight, mm_dtype) if has_quad else None
        c_f = c_det.to(acc_dtype).reshape(()) if has_quad else None
        valid_all = (t != ignore_index) & (t >= 0) & (t < V)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            for start in range(0, N, cs):
                end = min(start + cs, N)
                logits_c = F.linear(h_mm[start:end], w_mm, b_mm).to(acc_dtype)
                if has_quad and q_mm is not None and w2_mm is not None and c_f is not None:
                    logits_c = logits_c + c_f * F.linear(q_mm[start:end], w2_mm).to(acc_dtype)
                s = logits_c * inv_t
                lse_c = torch.logsumexp(s, dim=-1)
                t_c = t[start:end]
                v_c = valid_all[start:end]
                safe_t_c = torch.where(v_c, t_c, torch.zeros_like(t_c))
                t_logit_s = s.gather(-1, safe_t_c.unsqueeze(1)).squeeze(1)
                logp[start:end] = torch.where(v_c, t_logit_s - lse_c, torch.zeros_like(lse_c))
                lse_all[start:end] = lse_c
                if return_entropy:
                    lse_u = lse_c.unsqueeze(-1)
                    p = torch.where(
                        lse_u == float("-inf"),
                        torch.zeros_like(s),
                        torch.exp(s - lse_u),
                    )
                    ent_c = torch.where(
                        p > 0.0,
                        p * (lse_u - s),
                        torch.zeros_like(p),
                    ).sum(dim=-1)
                    ent[start:end] = torch.where(v_c, ent_c, torch.zeros_like(ent_c))

        ctx.save_for_backward(h, weight, t, bias, quad_q, c_det, lse_all, ent)
        ctx.temperature = float(temperature)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = cs
        ctx.has_quad = has_quad
        ctx.return_entropy = bool(return_entropy)
        return logp, ent

    @staticmethod
    def backward(ctx, grad_logp, grad_entropy):
        h, weight, t, bias, quad_q, c_det, lse_all, ent = ctx.saved_tensors
        temperature = ctx.temperature
        ignore_index = ctx.ignore_index
        cs = ctx.chunk_size
        has_quad = bool(ctx.has_quad) and quad_q is not None and c_det is not None
        needs_h = bool(ctx.needs_input_grad[0])
        needs_w = bool(ctx.needs_input_grad[1])
        needs_b = bool(ctx.needs_input_grad[3]) and bias is not None
        needs_q = bool(ctx.needs_input_grad[4]) and quad_q is not None
        needs_c = bool(ctx.needs_input_grad[5]) and c_det is not None and has_quad
        if grad_logp is None and grad_entropy is None:
            return (None,) * 10
        N, D = h.shape
        V = weight.shape[0]
        device = h.device
        mm_dtype = _lp_mm_dtype(h, weight)
        acc_dtype = _lp_acc_dtype(mm_dtype)
        inv_t = 1.0 / float(temperature)

        g_lp = (
            torch.zeros((N,), dtype=acc_dtype, device=device)
            if grad_logp is None
            else grad_logp.to(acc_dtype)
        )
        g_ent = (
            torch.zeros((N,), dtype=acc_dtype, device=device)
            if grad_entropy is None
            else grad_entropy.to(acc_dtype)
        )
        valid_all = (t != ignore_index) & (t >= 0) & (t < V)
        g_lp = torch.where(valid_all, g_lp, torch.zeros_like(g_lp))
        g_ent = torch.where(valid_all, g_ent, torch.zeros_like(g_ent))

        if N == 0 or V == 0:
            zero_dh = torch.zeros_like(h) if needs_h else None
            zero_dw = torch.zeros_like(weight) if needs_w else None
            zero_db = torch.zeros_like(bias) if needs_b else None
            zero_dq = torch.zeros_like(quad_q) if needs_q else None
            zero_dc = torch.zeros_like(c_det) if needs_c else None
            return (
                zero_dh,
                zero_dw,
                None,
                zero_db,
                zero_dq,
                zero_dc,
                None,
                None,
                None,
                None,
            )

        dh_acc = torch.zeros((N, D), dtype=acc_dtype, device=device) if needs_h else None
        dq_pre_acc = (
            torch.zeros((N, D), dtype=acc_dtype, device=device)
            if has_quad and (needs_q or needs_c)
            else None
        )
        dw_acc = torch.zeros((V, D), dtype=acc_dtype, device=device) if needs_w else None
        dw2_raw_acc = (
            torch.zeros((V, D), dtype=acc_dtype, device=device)
            if has_quad and needs_w
            else None
        )
        db_acc = torch.zeros((V,), dtype=acc_dtype, device=device) if needs_b else None
        dc_acc = torch.zeros((), dtype=acc_dtype, device=device) if needs_c else None

        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
        h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
        q_mm = (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)) if has_quad else None
        w2_mm = _lp_quad_w2(weight, mm_dtype) if has_quad else None
        c_f = c_det.to(acc_dtype).reshape(()) if has_quad else None
        w2_mean_acc = None
        if has_quad:
            if mm_dtype == torch.float64:
                w_sq = weight * weight
                w2_mean_acc = w_sq.mean(dim=0)
            else:
                w_f32 = weight.float()
                w2_mean_acc = (w_f32 * w_f32).mean(dim=0).to(acc_dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            for start in range(0, N, cs):
                end = min(start + cs, N)
                h_mm_c = h_mm[start:end]
                logits_c = F.linear(h_mm_c, w_mm, b_mm).to(acc_dtype)
                if has_quad and q_mm is not None and w2_mm is not None and c_f is not None:
                    logits_c = logits_c + c_f * F.linear(q_mm[start:end], w2_mm).to(acc_dtype)
                s = logits_c * inv_t
                lse_c = lse_all[start:end].to(acc_dtype).unsqueeze(-1)
                p = torch.exp(s - lse_c)
                logp_v = s - lse_c
                gp = g_lp[start:end].unsqueeze(-1)
                ge = g_ent[start:end].unsqueeze(-1)
                he = ent[start:end].to(acc_dtype).unsqueeze(-1)
                coeff = p * (-gp - ge * (logp_v + he)) * inv_t
                t_coeff = g_lp[start:end] * inv_t
                v_c = valid_all[start:end]
                safe_t_c = torch.where(v_c, t[start:end], torch.zeros_like(t[start:end]))
                h_c_acc = h_mm_c.to(acc_dtype)
                coeff_mm = coeff.to(mm_dtype)
                w_target_acc = w_mm[safe_t_c].to(acc_dtype)
                t_scale = t_coeff.unsqueeze(1)

                if needs_h and dh_acc is not None:
                    dh_c = (coeff_mm @ w_mm).to(acc_dtype) + t_scale * w_target_acc
                    dh_acc[start:end] = dh_c
                dq_pre_c = None
                if has_quad and q_mm is not None and w2_mm is not None and w2_mean_acc is not None:
                    q_c_acc = q_mm[start:end].to(acc_dtype)
                    w2_target_acc = w_target_acc * w_target_acc - w2_mean_acc.unsqueeze(0)
                    dq_pre_c = (coeff_mm @ w2_mm).to(acc_dtype) + t_scale * w2_target_acc
                    if needs_q and dq_pre_acc is not None and c_f is not None:
                        dq_pre_acc[start:end] = c_f * dq_pre_c
                    if needs_c and dc_acc is not None:
                        dc_acc = dc_acc + (q_c_acc * dq_pre_c).sum()
                if needs_w and dw_acc is not None:
                    if mm_dtype == torch.float32 or mm_dtype == torch.float64:
                        dw_acc.addmm_(coeff_mm.t(), h_mm_c.to(acc_dtype))
                    else:
                        dw_acc.add_((coeff_mm.t() @ h_mm_c).to(acc_dtype))
                    dw_acc.index_add_(0, safe_t_c, t_scale * h_c_acc)
                if has_quad and needs_w and dw2_raw_acc is not None and q_mm is not None:
                    if mm_dtype == torch.float32 or mm_dtype == torch.float64:
                        dw2_raw_acc.addmm_(coeff_mm.t(), q_mm[start:end].to(acc_dtype))
                    else:
                        dw2_raw_acc.add_((coeff_mm.t() @ q_mm[start:end]).to(acc_dtype))
                    dw2_raw_acc.index_add_(0, safe_t_c, t_scale * q_mm[start:end].to(acc_dtype))
                if needs_b and db_acc is not None:
                    db_acc += coeff.sum(dim=0)
                    db_acc.index_add_(0, safe_t_c, t_coeff)

        g_h = dh_acc.to(h.dtype) if (needs_h and dh_acc is not None) else None
        g_q = dq_pre_acc.to(quad_q.dtype) if (needs_q and dq_pre_acc is not None) else None
        g_w = None
        if needs_w and dw_acc is not None:
            if has_quad and dw2_raw_acc is not None and c_f is not None and w2_mean_acc is not None:
                g_w2 = c_f * dw2_raw_acc
                if mm_dtype == torch.float64:
                    w_chain = weight.to(acc_dtype)
                else:
                    w_chain = weight.float().to(acc_dtype)
                colsum = g_w2.sum(dim=0, keepdim=True)
                dw_final = dw_acc + 2.0 * w_chain * g_w2 - (2.0 / float(V)) * w_chain * colsum
            else:
                dw_final = dw_acc
            g_w = dw_final.to(weight.dtype)
        g_b = db_acc.to(bias.dtype) if (needs_b and db_acc is not None and bias is not None) else None
        g_c = (
            dc_acc.to(c_det.dtype).reshape(c_det.shape)
            if (needs_c and dc_acc is not None and c_det is not None)
            else None
        )
        return (
            g_h,
            g_w,
            None,
            g_b,
            g_q,
            g_c,
            None,
            None,
            None,
            None,
        )


def _fused_linear_logprob_chunked(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor],
    quad_hidden: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    temperature: float,
    ignore_index: int,
    return_entropy: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ChunkedLinearLogprobFunction.apply(
        h,
        weight,
        targets,
        bias,
        quad_hidden,
        c_det,
        float(temperature),
        int(ignore_index),
        int(chunk_size),
        bool(return_entropy),
    )


@torch.library.custom_op("looped_engram::fused_linear_logprob_fwd", mutates_args=())
def _triton_fused_linear_logprob_fwd_op(
    h: torch.Tensor,
    quad_q: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    targets: torch.Tensor,
    ignore_index: int,
    temperature: float,
    return_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    N, D = h.shape
    V = weight.shape[0]
    device = h.device
    if quad_q is not None and c_det is None:
        raise ValueError(
            "quad_hidden/quad_q was provided without c_det; pass c_det explicitly"
        )
    has_quad = quad_q is not None and c_det is not None
    t = targets if targets.dtype == torch.long else targets.long()
    t = t.contiguous()
    logp = torch.zeros((N,), dtype=torch.float32, device=device)
    ent = torch.zeros((N,), dtype=torch.float32, device=device)
    lse2 = torch.full((N,), float("inf"), dtype=torch.float32, device=device)
    same_cuda = (
        h.is_cuda
        and weight.device == device
        and t.device == device
        and (bias is None or bias.device == device)
        and (quad_q is None or quad_q.device == device)
        and (c_det is None or c_det.device == device)
    )
    if N == 0 or V == 0:
        return logp, ent, lse2
    if (not has_triton_ce()) or (not same_cuda):
        raise RuntimeError(
            "triton_fused_linear_logprob requires CUDA + Triton; use losses.fused_linear_logprob for the chunked fallback"
        )
    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    q_mm = (
        (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)).contiguous()
        if has_quad
        else h_mm
    )
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    if not has_quad:
        c_arg = torch.zeros((), dtype=torch.float32, device=device)
        w2_mean = torch.zeros((max(16, _next_pow2(D)),), dtype=torch.float32, device=device)
    else:
        c_arg = c_det.float().contiguous()
        w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    d_pad = max(16, _next_pow2(D))
    use_ieee = mm_dtype == torch.float32
    block_n = 16
    block_v = 128
    even_d = D == d_pad
    even_v = V % block_v == 0
    grid = (triton.cdiv(N, block_n),)
    _fused_linear_logprob_fwd_kernel[grid](
        h_mm,
        q_mm,
        w_mm,
        w2_mean,
        b_arg,
        t,
        logp,
        ent,
        lse2,
        N,
        V,
        D,
        c_arg,
        1.0 / float(temperature),
        h_mm.stride(0),
        h_mm.stride(1),
        q_mm.stride(0),
        q_mm.stride(1),
        w_mm.stride(0),
        w_mm.stride(1),
        int(ignore_index),
        BLOCK_N=block_n,
        BLOCK_V=block_v,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        HAS_BIAS=has_bias,
        HAS_QUAD=has_quad,
        HAS_ENTROPY=bool(return_entropy),
        USE_IEEE=use_ieee,
    )
    return logp, ent, lse2


@_triton_fused_linear_logprob_fwd_op.register_fake
def _triton_fused_linear_logprob_fwd_fake(
    h: torch.Tensor,
    quad_q: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    targets: torch.Tensor,
    ignore_index: int,
    temperature: float,
    return_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = h.shape[0]
    dev = h.device
    return (
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("looped_engram::fused_linear_logprob_bwd", mutates_args=())
def _triton_fused_linear_logprob_bwd_op(
    grad_logp: torch.Tensor,
    grad_entropy: Optional[torch.Tensor],
    grad_lse2: Optional[torch.Tensor],
    h: torch.Tensor,
    quad_q: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    targets: torch.Tensor,
    lse2: torch.Tensor,
    entropy: torch.Tensor,
    ignore_index: int,
    temperature: float,
    has_grad_entropy: bool,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dc: bool,
    needs_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_tma_allocator()
    device = h.device
    N, D = h.shape
    V = weight.shape[0]
    if quad_q is not None and c_det is None:
        raise ValueError(
            "quad_hidden/quad_q was provided without c_det; pass c_det explicitly"
        )
    has_quad = quad_q is not None and c_det is not None
    t = targets if targets.dtype == torch.long else targets.long()
    t = t.contiguous()
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    want_db = bool(needs_db and bias is not None)
    want_dq = bool(needs_dq and quad_q is not None)
    want_dc = bool(needs_dc and has_quad)
    same_cuda = (
        h.is_cuda
        and weight.device == device
        and t.device == device
        and lse2.device == device
        and entropy.device == device
        and grad_logp.device == device
        and (grad_entropy is None or grad_entropy.device == device)
        and (grad_lse2 is None or grad_lse2.device == device)
        and (bias is None or bias.device == device)
        and (quad_q is None or quad_q.device == device)
        and (c_det is None or c_det.device == device)
    )
    if N == 0 or V == 0:
        return (
            torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
            torch.zeros_like(quad_q) if want_dq else torch.empty((0,), dtype=(quad_q.dtype if quad_q is not None else h.dtype), device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias) if (want_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
            torch.zeros_like(c_det) if want_dc else torch.empty((0,), dtype=c_dtype, device=device),
        )
    if (not has_triton_ce()) or (not same_cuda):
        raise RuntimeError(
            "triton_fused_linear_logprob_bwd requires CUDA + Triton"
        )
    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    w_mm = _cast_weight_mm_cached(weight, mm_dtype)
    q_mm = (
        (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)).contiguous()
        if has_quad
        else h_mm
    )
    b_arg = bias.contiguous() if bias is not None else w_mm
    has_bias = bias is not None
    if not has_quad:
        c_arg = torch.zeros((), dtype=torch.float32, device=device)
        w2_mean = torch.zeros((max(16, _next_pow2(D)),), dtype=torch.float32, device=device)
    else:
        c_arg = c_det.float().contiguous()
        w2_mean = _quad_w2_mean(weight, mm_dtype, device)
    lse_c = lse2.contiguous().float()
    ent_c = entropy.contiguous().float()
    glp = (grad_logp if grad_logp.dtype == torch.float32 else grad_logp.float()).contiguous()
    if grad_entropy is None:
        gent = torch.zeros((N,), dtype=torch.float32, device=device)
        has_gent = False
    else:
        gent = (grad_entropy if grad_entropy.dtype == torch.float32 else grad_entropy.float()).contiguous()
        has_gent = bool(has_grad_entropy)
    if grad_lse2 is None:
        glse2 = torch.zeros((N,), dtype=torch.float32, device=device)
        has_glse2 = False
    else:
        glse2 = (grad_lse2 if grad_lse2.dtype == torch.float32 else grad_lse2.float()).contiguous()
        has_glse2 = True
    d_pad = max(16, _next_pow2(D))
    use_ieee = mm_dtype == torch.float32
    use_fp32_coeff = mm_dtype == torch.float16
    block_n = 16
    block_v = 128
    even_d = D == d_pad
    even_v = V % block_v == 0
    inv_t = 1.0 / float(temperature)

    if needs_dh or want_dq or want_dc:
        dh = torch.empty_like(h, memory_format=torch.contiguous_format)
        if want_dq:
            dq = torch.empty_like(quad_q, memory_format=torch.contiguous_format)
        else:
            dq = torch.empty((1, 1), dtype=q_mm.dtype, device=device)
        grid_n = (triton.cdiv(N, block_n),)
        dc_buf = (
            torch.zeros((grid_n[0],), dtype=torch.float32, device=device)
            if want_dc else torch.zeros((1,), dtype=torch.float32, device=device)
        )
        _fused_linear_logprob_dx_kernel[grid_n](
            h_mm,
            q_mm,
            w_mm,
            w2_mean,
            b_arg,
            t,
            lse_c,
            ent_c,
            glp,
            gent,
            glse2,
            dh,
            dq,
            dc_buf,
            N,
            V,
            D,
            c_arg,
            inv_t,
            h_mm.stride(0),
            h_mm.stride(1),
            q_mm.stride(0),
            q_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dh.stride(0),
            dh.stride(1),
            dq.stride(0),
            dq.stride(1),
            int(ignore_index),
            BLOCK_N=block_n,
            BLOCK_V=block_v,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            HAS_BIAS=has_bias,
            HAS_QUAD=has_quad,
            HAS_GRAD_ENT=has_gent,
            HAS_GRAD_LSE2=has_glse2,
            USE_FP32_COEFF=use_fp32_coeff,
            NEEDS_DH=bool(needs_dh),
            NEEDS_DQ=want_dq,
            NEEDS_DC=want_dc,
            USE_IEEE=use_ieee,
        )
        if want_dc:
            dc_buf = dc_buf.sum().reshape(())
    else:
        dh = torch.empty((0,), dtype=h.dtype, device=device)
        dq = torch.empty((0,), dtype=(quad_q.dtype if quad_q is not None else h.dtype), device=device)
        dc_buf = torch.zeros((1,), dtype=torch.float32, device=device)

    if needs_dw or want_db:
        dw_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if needs_dw else torch.zeros((1, 1), dtype=torch.float32, device=device)
        dw2_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if (needs_dw and has_quad) else torch.zeros((1, 1), dtype=torch.float32, device=device)
        db_fp32 = torch.zeros((V,), dtype=torch.float32, device=device) if want_db else torch.zeros((1,), dtype=torch.float32, device=device)
        block_v_dw = 128
        block_n_dw = 64
        even_n = N % block_n_dw == 0
        grid_v = (triton.cdiv(V, block_v_dw),)
        _fused_linear_logprob_dw_kernel[grid_v](
            h_mm,
            q_mm,
            w_mm,
            w2_mean,
            b_arg,
            lse_c,
            ent_c,
            glp,
            gent,
            glse2,
            dw_fp32,
            dw2_fp32,
            db_fp32,
            N,
            V,
            D,
            c_arg,
            inv_t,
            h_mm.stride(0),
            h_mm.stride(1),
            q_mm.stride(0),
            q_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            dw2_fp32.stride(0),
            dw2_fp32.stride(1),
            BLOCK_V=block_v_dw,
            BLOCK_N=block_n_dw,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            HAS_BIAS=has_bias,
            HAS_QUAD=has_quad,
            HAS_GRAD_ENT=has_gent,
            HAS_GRAD_LSE2=has_glse2,
            USE_FP32_COEFF=use_fp32_coeff,
            NEEDS_DW=bool(needs_dw),
            NEEDS_DW2=bool(needs_dw and has_quad),
            NEEDS_DB=want_db,
            USE_IEEE=use_ieee,
        )
        valid_mask = (t != ignore_index) & (t >= 0) & (t < V)
        safe_t = torch.where(valid_mask, t, torch.zeros_like(t))
        g_lp_f = torch.where(valid_mask, glp, torch.zeros_like(glp))
        t_coeff = g_lp_f * inv_t
        if needs_dw:
            dw_fp32.index_add_(0, safe_t, t_coeff.unsqueeze(1) * h_mm.float())
            if has_quad and quad_q is not None:
                dw2_fp32.index_add_(0, safe_t, t_coeff.unsqueeze(1) * q_mm.float())
                g_w2 = c_arg * dw2_fp32
                w_f = w_mm.float()
                colsum = g_w2.sum(dim=0, keepdim=True)
                dw_fp32 = dw_fp32 + 2.0 * w_f * g_w2 - (2.0 / float(V)) * w_f * colsum
            dw = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, t_coeff)
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    dq_out = dq if want_dq else torch.empty((0,), dtype=(quad_q.dtype if quad_q is not None else h.dtype), device=device)
    dc_out = (
        dc_buf.to(c_dtype).reshape(c_det.shape).contiguous()
        if want_dc
        else torch.empty((0,), dtype=c_dtype, device=device)
    )
    dh_out = dh if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
    return dh_out, dq_out, dw, db, dc_out


@_triton_fused_linear_logprob_bwd_op.register_fake
def _triton_fused_linear_logprob_bwd_fake(
    grad_logp: torch.Tensor,
    grad_entropy: Optional[torch.Tensor],
    grad_lse2: Optional[torch.Tensor],
    h: torch.Tensor,
    quad_q: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    targets: torch.Tensor,
    lse2: torch.Tensor,
    entropy: torch.Tensor,
    ignore_index: int,
    temperature: float,
    has_grad_entropy: bool,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dc: bool,
    needs_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = h.device
    q_dtype = quad_q.dtype if quad_q is not None else h.dtype
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    return (
        torch.empty_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=dev),
        torch.empty_like(quad_q) if (needs_dq and quad_q is not None) else torch.empty((0,), dtype=q_dtype, device=dev),
        torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=dev),
        torch.empty_like(bias) if (needs_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=dev),
        torch.empty_like(c_det) if (needs_dc and c_det is not None) else torch.empty((0,), dtype=c_dtype, device=dev),
    )


def _fused_lp_setup_context(ctx, inputs, output):
    h, quad_q, weight, bias, c_det, targets, ignore_index, temperature, return_entropy = inputs
    logp, entropy, lse2 = output
    ctx.save_for_backward(h, quad_q, weight, bias, c_det, targets, lse2, entropy)
    ctx.ignore_index = int(ignore_index)
    ctx.temperature = float(temperature)


def _fused_lp_backward(ctx, grad_logp, grad_entropy, _grad_lse2):
    h, quad_q, weight, bias, c_det, targets, lse2, entropy = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dq = bool(ctx.needs_input_grad[1]) and quad_q is not None
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = bool(ctx.needs_input_grad[3]) and bias is not None
    needs_dc = bool(ctx.needs_input_grad[4]) and quad_q is not None and c_det is not None
    if grad_logp is None and grad_entropy is None and _grad_lse2 is None:
        return (None,) * 9
    if grad_logp is None:
        grad_logp = torch.zeros_like(lse2)
    has_gent = grad_entropy is not None
    has_glse2 = _grad_lse2 is not None
    dh, dq, dw, db, dc = _triton_fused_linear_logprob_bwd_op(
        grad_logp,
        grad_entropy,
        _grad_lse2,
        h,
        quad_q,
        weight,
        bias,
        c_det,
        targets,
        lse2,
        entropy,
        ctx.ignore_index,
        ctx.temperature,
        bool(has_gent),
        bool(needs_dh),
        bool(needs_dq),
        bool(needs_dw),
        bool(needs_dc),
        bool(needs_db),
    )
    return (
        dh if needs_dh else None,
        dq if needs_dq else None,
        dw if needs_dw else None,
        db if needs_db else None,
        dc if needs_dc else None,
        None,
        None,
        None,
        None,
    )


_triton_fused_linear_logprob_fwd_op.register_autograd(
    _fused_lp_backward, setup_context=_fused_lp_setup_context
)


def fused_linear_logprob(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    quad_hidden: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    ignore_index: int = -100,
    return_entropy: bool = False,
    backend: str = "auto",
    chunk_size: int = 1024,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused per-token linear / Quad-RBF log-probability (+ optional exact entropy).

    Forward computes natural per-token `logp = target_logit / T - lse_nat` (and,
    when `return_entropy=True`, exact `-sum_v p_v log p_v` in the same V-loop)
    WITHOUT materializing `[N, V]` logits. Backward accepts arbitrary per-token
    upstream gradients `grad_logp` / `grad_entropy` (e.g. PPO/CISPO/K3-KL) and
    returns exact gradients for hidden, quad_hidden, weight, bias and c_det.
    Ignored positions (`targets == ignore_index` or out of range) return 0 and
    receive zero gradient.

    On CUDA with Triton the fused Triton kernels are used (`backend='auto'` or
    `'triton'`); otherwise (CPU, no Triton, or `backend='chunked'`) the exact
    chunked reference fallback is used. The Triton path supports fp32/bf16/fp16
    only and is gated off for fp64 inputs; the chunked fallback handles fp64
    (for gradcheck). Outputs match `targets.shape` and are fp32 on the fused
    path (fp64 on the chunked path when inputs are fp64).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    mode = str(backend).lower()
    if mode not in ("auto", "triton", "chunked"):
        raise ValueError(f"Unknown backend {backend!r}. Expected 'auto', 'triton', or 'chunked'.")
    if hidden_emb.shape[:-1] != targets.shape:
        raise ValueError(
            f"hidden_emb leading shape {tuple(hidden_emb.shape[:-1])} != targets shape {tuple(targets.shape)}"
        )
    if quad_hidden is not None and quad_hidden.shape != hidden_emb.shape:
        raise ValueError(
            f"quad_hidden shape {tuple(quad_hidden.shape)} != hidden_emb shape {tuple(hidden_emb.shape)}"
        )
    if quad_hidden is not None and c_det is None:
        raise ValueError(
            "quad_hidden was provided without c_det; refusing the old implicit 0.05 "
            "fallback because it silently changes the quad-head function"
        )
    if quad_hidden is None and c_det is not None:
        raise ValueError("c_det was provided without quad_hidden")
    if c_det is not None and not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=hidden_emb.device)

    target_shape = targets.shape
    h = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    q = quad_hidden.reshape(-1, quad_hidden.shape[-1]) if quad_hidden is not None else None
    t = targets.reshape(-1)
    has_fp64 = any(
        tensor is not None and tensor.dtype == torch.float64
        for tensor in (hidden_emb, weight, bias, quad_hidden, c_det)
    )
    use_triton = (
        mode != "chunked"
        and h.is_cuda
        and has_triton_ce()
        and not has_fp64
        and h.shape[1] <= 256
        and (bias is None or (bias.ndim == 1 and bias.shape[0] == weight.shape[0]))
    )
    if mode == "triton" and not use_triton:
        raise RuntimeError(
            "fused_linear_logprob backend='triton' requires CUDA + Triton, "
            "fp32/bf16/fp16 dtypes (fp64 is chunked-only), D <= 256, and a valid 1D bias"
        )
    if use_triton:
        logp, ent, _ = _triton_fused_linear_logprob_fwd_op(
            h.contiguous(),
            q.contiguous() if q is not None else None,
            weight,
            bias,
            c_det if q is not None else None,
            t,
            int(ignore_index),
            float(temperature),
            bool(return_entropy),
        )
    else:
        logp, ent = _fused_linear_logprob_chunked(
            h,
            weight,
            t,
            bias=bias,
            quad_hidden=q,
            c_det=c_det if q is not None else None,
            temperature=float(temperature),
            ignore_index=int(ignore_index),
            return_entropy=bool(return_entropy),
            chunk_size=int(chunk_size),
        )
    logp = logp.reshape(target_shape)
    ent = ent.reshape(target_shape)
    if return_entropy:
        return logp, ent
    return logp


# Install the Triton CUDA scratch allocator once at import (Triton 3.9 sm90
# global-scratch kernels require one regardless of the forward TMA dispatch).
if HAS_TRITON and hasattr(triton, "set_allocator"):
    try:
        _ensure_triton_tma_allocator()
    except Exception:
        pass
