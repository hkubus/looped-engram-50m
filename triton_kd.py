"""Fused L2-streaming Triton Linear-TopK-KD kernel (forward + backward) with exact tail bucket.

Replaces the ~2.1 TB/step HBM traffic of `_ChunkedTopKKDFunction` on CUDA by streaming
the vocabulary projection matrix `W` (V, D) through L2 cache (30.3 MiB for Qwen V=248,320,
D=64 bf16) without ever materializing `[N, V]` or `[chunk, V]` logits in HBM.

Supports:
  - Exact residual tail bucket (`tail_bucket=True`) at `T == 1.0` (with offline top-K
    full-vocab logprobs) or any `T > 0` when `teacher_logZ` is provided.
  - Standard top-K renormalization when `tail_bucket=False` (or `T != 1.0` without `teacher_logZ`).
  - Forward KL (`kl_mode="forward"`), DistiLLM alpha-skew KL (`kl_mode="skew"`),
    reverse KL (`kl_mode="reverse"`), and Jensen-Shannon divergence (`kl_mode="jsd"`).
  - Optional hard-target CE (`targets != None`, `alpha < 1.0`) in the same V-loop pass.
  - Optional position mask (`kl_mask`, e.g. stride-2 offline shards) and `ignore_index`.
  - Clean PyTorch chunked fallback on CPU, when Triton is unavailable, or when `NO_FUSED_OPS=1`.
"""

from __future__ import annotations

import math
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


def has_triton_kd() -> bool:
    """Return True when Triton is installed and fused ops are not disabled via NO_FUSED_OPS=1."""
    return HAS_TRITON and os.environ.get("NO_FUSED_OPS", "0") != "1"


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
    tiles whenever the size was an odd multiple of 256).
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


_SM120_MAX_SMEM_BYTES = 101376


def _estimate_kd_smem_bytes(
    block_n: int,
    block_v: int,
    d_pad: int,
    num_stages: int,
    elem_bytes: int,
    *,
    is_dw: bool = False,
    has_quad: bool = False,
) -> int:
    n_mult = 2 if has_quad else 1
    if is_dw:
        static_rows = block_v
        stream_rows = n_mult * block_n
    else:
        static_rows = n_mult * block_n
        stream_rows = block_v
    return (static_rows + stream_rows * max(1, int(num_stages))) * int(d_pad) * int(elem_bytes)


def _estimate_kd_acc_regs(
    block_n: int,
    block_v: int,
    num_warps: int,
    *,
    n_acc: int = 1,
    d_pad: int = 0,
    is_dw: bool = False,
    has_quad: bool = False,
    fuse_dw2: Optional[bool] = None,
    is_fwd_only: bool = False,
) -> float:
    """[P1-05] Estimated fp32 registers/thread for live KD dot + grad accumulators.

    Ported from `triton_ce._estimate_ce_acc_regs`:
      - Always counts `[BLOCK_N, BLOCK_V]` logits/prob tile (`n_acc * BN * BV`).
      - When `d_pad > 0` and `not is_fwd_only`:
        - `is_dw=True`: `2 * BV * D_PAD` (quad `dw_acc + dw2_acc` when `has_quad and fuse_dw2`)
          or `BV * D_PAD`
        - `is_dw=False`: `2 * BN * D_PAD` (quad `dx_acc + dq_acc` / online `ew_acc + ew2_acc`)
          or `BN * D_PAD`
    """
    bn = int(block_n)
    bv = int(block_v)
    dp = max(0, int(d_pad))
    logit_elems = max(1, int(n_acc)) * bn * bv
    grad_elems = 0
    if dp > 0 and not bool(is_fwd_only):
        if is_dw:
            eff_fuse = bool(has_quad) if fuse_dw2 is None else (bool(has_quad) and bool(fuse_dw2))
            mult = 2 if eff_fuse else 1
            grad_elems = mult * bv * dp
        else:
            mult = 2 if has_quad else 1
            grad_elems = mult * bn * dp
    return (logit_elems + grad_elems) / (32.0 * max(1, int(num_warps)))


def _estimate_kd_total_regs(
    block_n: int,
    block_v: int,
    num_warps: int,
    *,
    n_acc: int = 1,
    d_pad: int = 0,
    elem_bytes: int = 2,
    is_dw: bool = False,
    has_quad: bool = False,
    fuse_dw2: Optional[bool] = None,
    is_fwd_only: bool = False,
) -> float:
    """[P1-05] Estimated total registers/thread (live fp32 accumulators + operand tiles)."""
    acc_regs = _estimate_kd_acc_regs(
        block_n,
        block_v,
        num_warps,
        n_acc=n_acc,
        d_pad=d_pad,
        is_dw=is_dw,
        has_quad=has_quad,
        fuse_dw2=fuse_dw2,
        is_fwd_only=is_fwd_only,
    )
    bn = int(block_n)
    bv = int(block_v)
    dp = max(0, int(d_pad))
    op_mult = 2 if has_quad else 1
    op_regs = (op_mult * (bn + bv) * dp * (float(elem_bytes) / 4.0)) / (
        32.0 * max(1, int(num_warps))
    )
    return acc_regs + op_regs


def _prune_kd_configs(
    configs,
    *,
    d_pad: int,
    elem_bytes: int,
    is_dw: bool,
    has_quad: bool,
    fuse_dw2: Optional[bool] = None,
    is_fwd_only: bool = False,
    device_smem_limit: int = _SM120_MAX_SMEM_BYTES,
    max_acc_regs: float = 128.0,
    max_total_regs: float = 255.0,
):
    """[P1-05] Shared SMEM + register-pressure config pruner (CPU-testable).

    Rejects tiles exceeding dynamic SMEM budget, >128 fp32 acc regs/thread, or
    >255 estimated total regs/thread (eliminating 288-384 reg/thr sm_120 spills).
    """
    budget = _smem_budget_bytes(d_pad, elem_bytes, device_smem_limit=device_smem_limit)

    def _smem(c) -> int:
        return _estimate_kd_smem_bytes(
            int(c.kwargs.get("BLOCK_N", 64)),
            int(c.kwargs.get("BLOCK_V", 64)),
            d_pad,
            int(getattr(c, "num_stages", 2)),
            elem_bytes,
            is_dw=is_dw,
            has_quad=has_quad,
        )

    def _acc(c) -> float:
        return _estimate_kd_acc_regs(
            int(c.kwargs.get("BLOCK_N", 64)),
            int(c.kwargs.get("BLOCK_V", 64)),
            int(getattr(c, "num_warps", 4)),
            d_pad=d_pad,
            is_dw=is_dw,
            has_quad=has_quad,
            fuse_dw2=fuse_dw2,
            is_fwd_only=is_fwd_only,
        )

    def _tot(c) -> float:
        return _estimate_kd_total_regs(
            int(c.kwargs.get("BLOCK_N", 64)),
            int(c.kwargs.get("BLOCK_V", 64)),
            int(getattr(c, "num_warps", 4)),
            d_pad=d_pad,
            elem_bytes=elem_bytes,
            is_dw=is_dw,
            has_quad=has_quad,
            fuse_dw2=fuse_dw2,
            is_fwd_only=is_fwd_only,
        )

    kept = [c for c in configs if _smem(c) <= budget]
    reg_safe = [
        c for c in kept if _acc(c) <= float(max_acc_regs) and _tot(c) <= float(max_total_regs)
    ]
    if reg_safe:
        kept = reg_safe
    else:
        tot_safe = [c for c in kept if _tot(c) <= float(max_total_regs)]
        if tot_safe:
            kept = tot_safe
    if d_pad <= 64 and elem_bytes == 2:
        fast = [
            c
            for c in kept
            if c.kwargs.get("BLOCK_N", 0) >= 64 and c.kwargs.get("BLOCK_V", 0) >= 64
        ]
        if fast:
            kept = fast
    if kept:
        return kept
    return [min(configs, key=lambda c: (_tot(c), _smem(c)))]


def _choose_kd_split_v(
    n: int,
    v: int,
    num_sms: int = 188,
    *,
    e_exits: int = 1,
    d_pad: int = 64,
    has_quad: bool = False,
    max_scratch_bytes: int = 64 * 1024 * 1024,
) -> int:
    """[Tier-A] Deterministic Split-V factor for KD online_fwd_dx SM wave balance.

    Picks `S in [1, min(8, V // 512)]` minimizing `ceil(ctas * S / num_sms) / S`
    (requiring >=8% wave-tail improvement over S=1 to pay the merge kernel), while
    bounding transient `[S, E, N, D]` FP32 partial buffers to `max_scratch_bytes`.
    """
    if n <= 0 or v < 2048:
        return 1
    e = max(1, int(e_exits))
    ctas = e * ((int(n) + 127) // 128)
    sms = max(1, int(num_sms))
    if ctas <= 0:
        return 1
    per_split_bytes = e * int(n) * max(16, int(d_pad)) * 4 * (2 if has_quad else 1)
    max_by_mem = max(1, int(max_scratch_bytes) // max(1, per_split_bytes))
    max_s = max(1, min(8, int(v) // 512, max_by_mem))
    if max_s <= 1:
        return 1
    base_cost = float((ctas + sms - 1) // sms)
    best_s = 1
    best_cost = base_cost
    for cand in range(2, max_s + 1):
        waves = (ctas * cand + sms - 1) // sms
        cost = float(waves) / float(cand)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_s = cand
    if best_s > 1 and best_cost >= base_cost * 0.92:
        return 1
    return int(best_s)


def wave_balanced_kd_dw_grid(
    v: int,
    block_v: int,
    *,
    num_sms: Optional[int] = None,
    persistent: bool = True,
    max_ctas_per_sm: int = 2,
) -> Tuple[int, bool]:
    """[Tier-A] Persistent dynamic work-stealing grid size for KD dW kernels."""
    total_tiles = (int(v) + int(block_v) - 1) // max(1, int(block_v))
    if total_tiles <= 0:
        return 0, False
    if not persistent:
        return total_tiles, False
    sms = int(num_sms) if (num_sms is not None and int(num_sms) > 0) else 188
    cap = max(1, sms * max(1, int(max_ctas_per_sm)))
    if total_tiles > cap:
        return cap, True
    return total_tiles, False


def _use_persistent_kd_dw(v: int, device: torch.device) -> bool:
    """Gate dynamic work-stealing persistent KD dW (V>=2048 and not disabled via env)."""
    if os.environ.get("TRITON_KD_DISABLE_PERSISTENT_DW", "0") == "1":
        return False
    if device.type != "cuda":
        return False
    return int(v) >= 2048


def _resolve_kd_online_fwd_dx(online_fwd_dx: Optional[bool] = None) -> bool:
    """Resolve Tier-A KD online_fwd_dx toggle (env TRITON_KD_ONLINE_FWD_DX overrides None)."""
    if online_fwd_dx is not None:
        return bool(online_fwd_dx)
    env = os.environ.get("TRITON_KD_ONLINE_FWD_DX")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "off", "no")
    return True


def _online_fwd_dx_kd_eligible(
    *,
    temperature: float,
    need_ce: bool,
    has_zloss: bool,
    skip_dense: bool,
    uniform_tail_bwd: bool = False,
    grad_enabled: Optional[bool] = None,
) -> bool:
    """Exact eligibility predicate for Tier-A KD online_fwd_dx.

    Valid when grad is enabled, dense pass is active, uniform_tail_bwd is off,
    and dense softmax expectations come from a single distribution:
      - `T == 1.0` (offline KD default; KL, CE, and z-loss share p_1), OR
      - `not need_ce and not has_zloss` (pure KL at any temperature T > 0).
    """
    is_grad = torch.is_grad_enabled() if grad_enabled is None else bool(grad_enabled)
    if not is_grad or skip_dense or uniform_tail_bwd:
        return False
    return (float(temperature) == 1.0) or ((not bool(need_ce)) and (not bool(has_zloss)))


_KD_WEIGHT_CACHE: dict = {}
_KD_WEIGHT_CACHE_MAX = 8


def _get_cached_w_mm_and_w2_mean(
    weight: torch.Tensor,
    mm_dtype: torch.dtype,
    has_quad: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Cache cast `(w_mm, w2_mean)` per `(id(weight), mm_dtype, device)`.

    Keying the slot on `(id(weight), mm_dtype, device)` and validating
    `(weakref, data_ptr, _version, _w_mut_counter, shape, stride, dtype)`
    ensures each optimizer step replaces the prior version in-place instead of
    retaining up to `_KD_WEIGHT_CACHE_MAX` stale copies in VRAM. The explicit
    `_w_mut_counter` catches fused AdamW / row-sparse steps that mutate storage
    without bumping `Tensor._version`. Bypassed under FakeTensor or CUDA graph
    capture.
    """
    can_cache = (
        not isinstance(weight, torch._subclasses.FakeTensor)
        and not (weight.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    slot_key = None
    w_meta = None
    if can_cache:
        slot_key = (id(weight), mm_dtype, str(device))
        w_meta = (
            int(weight.data_ptr()),
            int(weight._version),
            int(getattr(weight, "_w_mut_counter", 0)),
            tuple(weight.shape),
            tuple(weight.stride()),
            weight.dtype,
        )
        entry = _KD_WEIGHT_CACHE.get(slot_key)
        if entry is not None:
            ref, cached_meta, cached_w_mm, cached_w2_mean = entry
            if (
                ref() is weight
                and cached_meta == w_meta
                and cached_w_mm.device == torch.device(device)
            ):
                if (not has_quad) or (cached_w2_mean is not None):
                    return cached_w_mm, cached_w2_mean
                w_f = cached_w_mm.float()
                w2_mean = (w_f * w_f).mean(dim=0).contiguous()
                _KD_WEIGHT_CACHE[slot_key] = (ref, cached_meta, cached_w_mm, w2_mean)
                return cached_w_mm, w2_mean

    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    if has_quad:
        w_f = w_mm.float()
        w2_mean: Optional[torch.Tensor] = (w_f * w_f).mean(dim=0).contiguous()
    else:
        w2_mean = None

    if can_cache and slot_key is not None and w_meta is not None:
        # Prune dead weakrefs before enforcing max size so freed weights do not linger.
        dead_keys = [k for k, v in _KD_WEIGHT_CACHE.items() if v[0]() is None]
        for k in dead_keys:
            _KD_WEIGHT_CACHE.pop(k, None)
        if slot_key not in _KD_WEIGHT_CACHE and len(_KD_WEIGHT_CACHE) >= _KD_WEIGHT_CACHE_MAX:
            _KD_WEIGHT_CACHE.pop(next(iter(_KD_WEIGHT_CACHE)))
        try:
            _KD_WEIGHT_CACHE[slot_key] = (weakref.ref(weight), w_meta, w_mm, w2_mean)
        except TypeError:
            pass
    return w_mm, w2_mean


def _smem_budget_bytes(
    d_pad: int, elem_bytes: int, device_smem_limit: int = _SM120_MAX_SMEM_BYTES
) -> int:
    cap = min(int(device_smem_limit), _SM120_MAX_SMEM_BYTES)
    if d_pad >= 128 or elem_bytes >= 4:
        return min(cap, 81920)
    return min(cap, 98304)


def _choose_vec_gather_tile(k: int, d_pad: int) -> Tuple[int, int, int]:
    """Choose spill-free vectorized gather tile `(BLOCK_N, BLOCK_K, num_warps)`.

    Keeps `BLOCK_N = 32` and `BLOCK_K <= 16` with peak `wv` register pressure
    `(BLOCK_N * BLOCK_K * D_PAD) / (32 * num_warps) <= 64` fp32 regs/thread so
    the vectorized gather avoids the 257-reg local-memory spills hit by the old
    un-tiled `(16, next_pow2(K), D_PAD)` configuration at `K=64, D=64`.
    """
    block_n = 32
    dp = max(16, int(d_pad))
    if dp <= 32:
        max_k = 16
    elif dp <= 64:
        max_k = 8
    elif dp <= 128:
        max_k = 4
    else:
        max_k = 2
    block_k = min(max_k, _next_pow2(max(1, int(k))))
    num_warps = 8 if (block_n * block_k * dp) > 8192 else 4
    return block_n, block_k, num_warps


_KL_MODE_TO_ID = {"forward": 0, "skew": 1, "reverse": 2, "jsd": 3, "topk_forward": 4}
_VALID_KL_MODES = ("forward", "skew", "reverse", "jsd", "topk_forward")


def _validate_kd_mode_and_zloss(kl_mode: str, z_loss_weight: float = 0.0) -> None:
    """Validate `kl_mode` and enforce `z_loss_weight == 0` for `kl_mode='topk_forward'`."""
    if kl_mode not in _VALID_KL_MODES:
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected one of {_VALID_KL_MODES}."
        )
    if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
        raise ValueError(
            f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 "
            f"(got z_loss_weight={z_loss_weight}): z-loss and its quad colsum "
            f"require full-vocab softmax."
        )


def can_skip_dense_kd(
    *,
    kl_mode: str,
    tail_bucket: bool,
    temperature: float,
    teacher_logZ: Optional[torch.Tensor],
    has_targets: bool,
    alpha: float,
    z_loss_weight: float = 0.0,
) -> bool:
    """Exact dense-skip predicate (`[K2]`): True iff full-vocab fwd/dx/dw can be skipped.

    When True, `a_kl == 0` identically, CE is inactive (`not has_targets or alpha == 1.0`),
    and `z_loss_weight == 0.0`, so neither `lse_t` nor dense softmax gradients are needed;
    only sparse top-K gather/scatter runs (with zero-initialized output buffers).
    """
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    need_ce = bool(has_targets) and (float(alpha) < 1.0)
    has_zloss = float(z_loss_weight) != 0.0
    if need_ce or has_zloss:
        return False
    if kl_mode == "topk_forward":
        return True
    use_tail = bool(tail_bucket) and (float(temperature) == 1.0 or teacher_logZ is not None)
    return (kl_mode in ("reverse", "jsd")) and (not use_tail)


_KD_TMA_ALLOCATOR_SET = False


def has_tma_descriptors_kd(device: Optional[torch.device] = None) -> bool:
    """True when Triton exposes `tl.make_tensor_descriptor` and target CUDA arch >= sm_90."""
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


def _ensure_triton_tma_allocator_kd() -> bool:
    """Install a lightweight CUDA scratch allocator for Triton 3.x TMA descriptors."""
    global _KD_TMA_ALLOCATOR_SET
    if not HAS_TRITON or not hasattr(triton, "set_allocator"):
        return False
    # Triton 3.9 stores the allocator in a ContextVar; set it in the current
    # execution context every time (torch.compile/autograd can run kernels in a
    # fresh context where the import-time value is not visible).
    if True:
        def _alloc_fn(size: int, alignment: int, stream: int):
            return torch.empty(size, device="cuda", dtype=torch.int8)

        triton.set_allocator(_alloc_fn)
        _KD_TMA_ALLOCATOR_SET = True
    return True


def _can_use_tma_kd(
    device: torch.device,
    tensor: torch.Tensor,
    d: int,
    d_pad: int,
    elem_bytes: int,
) -> bool:
    """[K4] True when hardware TMA descriptor loads are safe and supported for `tensor`."""
    if os.environ.get("TRITON_KD_DISABLE_TMA", "0") == "1":
        return False
    if not has_tma_descriptors_kd(device):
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
    return _ensure_triton_tma_allocator_kd()


def compute_topk_kd_stats(
    s_topk_logits: torch.Tensor,
    lse_t: torch.Tensor,
    topk_logits: torch.Tensor,
    temperature: float,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-token KL loss and analytic logit-gradient coefficients `(a_kl, b_kl)`.

    For every token `n` and vocabulary index `v`:
        d(kl_per_tok[n]) / d(z[n, v]) = T * (a_kl[n] * p_s_T[n, v] + sum_{k: idx[n,k]=v} b_kl[n, k])

    This unified decomposition holds identically for:
      - `kl_mode="forward"`, `tail_bucket=False`: a_kl = 1, b_kl = -p_T
      - `kl_mode="forward"`, `tail_bucket=True`:  a_kl = m_T - gamma * m_S, b_kl = gamma * p_S - p_T
        where gamma = tau_T / q_S when (1 - m_S > eps) and (tau_T > 0), else 0
      - `kl_mode="skew"` (DistiLLM forward alpha-skew KL, lambda = skew_alpha):
        D_KL(p_T || lambda * p_T + (1 - lambda) * p_S), with exact tail bucket when active.
      - `kl_mode="reverse"`: D_KL(p_S || p_T) over the (K + tail) bucket partition when
        `tail_bucket=True`, or over renormalized top-K distributions when `tail_bucket=False`.
      - `kl_mode="jsd"`: 0.5 * D_KL(p_T || m) + 0.5 * D_KL(p_S || m) with m = 0.5 * (p_T + p_S),
        over the (K + tail) bucket partition when `tail_bucket=True`, or over renormalized top-K
        distributions when `tail_bucket=False`.

    Args:
        s_topk_logits: Student raw logits at teacher top-K indices, shape (N, K), fp32.
        lse_t: Student full-vocab logsumexp(z / T), shape (N,), fp32.
        topk_logits: Teacher top-K log-probabilities (at T=1.0) or raw logits, shape (N, K).
        temperature: Softmax temperature T > 0.
        tail_bucket: Whether to include the exact residual tail bucket. Active when
            `temperature == 1.0` or `teacher_logZ is not None`; falls back to top-K
            renormalization when `temperature != 1.0` and `teacher_logZ is None`.
        teacher_logZ: Optional teacher full-vocab logsumexp(z_T / T), shape (N,).
        kl_mode: `"forward"`, `"skew"`, `"reverse"`, or `"jsd"`.
        skew_alpha: Mixture weight lambda in [0, 1) for `"skew"` mode.
        eps: Numerical floor for tail probability and log stability.

    Returns:
        (kl_per_tok, a_kl, b_kl) with shapes `(N,)`, `(N,)`, `(N, K)` in fp32.
    """
    if kl_mode not in _VALID_KL_MODES:
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected one of {_VALID_KL_MODES}."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    inv_t = 1.0 / float(temperature)
    t2 = float(temperature) * float(temperature)

    tl_f = topk_logits.float()
    if kl_mode == "topk_forward":
        # Top-K-only renormalized forward KL: completely independent of full-vocab lse_t!
        # L = T^2 * sum_k p_Tk * (log p_Tk - log q_Sk), a_kl = 0, b_kl = q_Sk - p_Tk.
        t_logp_ren = F.log_softmax(tl_f * inv_t, dim=-1)
        p_t_ren = t_logp_ren.exp()
        s_logp_ren = F.log_softmax(s_topk_logits.float() * inv_t, dim=-1)
        q_s_ren = s_logp_ren.exp()
        zero_k = torch.zeros_like(p_t_ren)
        kl_per_tok = torch.where(
            p_t_ren > 0.0, p_t_ren * (t_logp_ren - s_logp_ren), zero_k
        ).sum(dim=-1) * t2
        a_kl = torch.zeros((s_topk_logits.shape[0],), dtype=torch.float32, device=s_topk_logits.device)
        b_kl = q_s_ren - p_t_ren
        return kl_per_tok, a_kl, b_kl
    s_topk_logp = s_topk_logits.float() * inv_t - lse_t.float().unsqueeze(-1)
    s_topk_probs = s_topk_logp.exp()

    use_tail = bool(tail_bucket) and (temperature == 1.0 or teacher_logZ is not None)
    if use_tail:
        if teacher_logZ is not None:
            t_logp_raw = tl_f * inv_t - teacher_logZ.float().unsqueeze(-1)
        else:
            # Offline shards and vLLM store full-vocab log-probabilities at T=1.0.
            t_logp_raw = tl_f
        valid_k = (tl_f > -1e3) if teacher_logZ is None else (t_logp_raw > -1e3)
        t_probs_raw = torch.where(valid_k, t_logp_raw.exp(), torch.zeros_like(t_logp_raw))
        m_t_raw = t_probs_raw.sum(dim=-1)
        # Guard against tiny fp16/bf16 rounding where sum(exp(lp_i)) > 1.0.
        renorm = m_t_raw.clamp(min=1.0)
        t_probs = t_probs_raw / renorm.unsqueeze(-1)
        t_logp_eff = t_logp_raw - renorm.log().unsqueeze(-1)
        m_t = m_t_raw.clamp(max=1.0)
        tau_t = (1.0 - m_t).clamp(min=0.0)

        valid_k_f = valid_k.to(dtype=torch.float32)
        m_s = (s_topk_probs * valid_k_f).sum(dim=-1)
        q_s_raw = 1.0 - m_s
        q_s = q_s_raw.clamp(min=eps)
        tail_active = (q_s_raw > eps) & (tau_t > 0.0)
    else:
        t_logp_eff = F.log_softmax(tl_f * inv_t, dim=-1)
        t_probs = t_logp_eff.exp()
        m_t = torch.ones_like(lse_t, dtype=torch.float32)
        tau_t = torch.zeros_like(lse_t, dtype=torch.float32)
        valid_k_f = torch.ones_like(t_probs, dtype=torch.float32)
        m_s = torch.zeros_like(lse_t, dtype=torch.float32)
        q_s = torch.ones_like(lse_t, dtype=torch.float32)
        tail_active = torch.zeros_like(lse_t, dtype=torch.bool)

    zero_k = torch.zeros_like(t_probs)
    zero_n = torch.zeros_like(tau_t)

    max_tail_gamma = 100.0

    if kl_mode == "forward":
        kl_topk = torch.where(
            t_probs > 0.0, t_probs * (t_logp_eff - s_topk_logp), zero_k
        ).sum(dim=-1)
        if use_tail:
            # Linear continuation below q_cut = tau_t / max_tail_gamma keeps the
            # tail gradient bounded at max_tail_gamma while matching autograd exactly.
            q_cut = (tau_t / max_tail_gamma).clamp(min=eps)
            q_s_log = torch.maximum(q_s, q_cut)
            kl_tail = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(q_s_log))
                + max_tail_gamma * (q_cut - q_s).clamp(min=0.0),
                zero_n,
            )
            kl_per_tok = (kl_topk + kl_tail) * t2
            gamma = torch.where(tail_active, (tau_t / q_s).clamp(max=max_tail_gamma), zero_n)
            a_kl = m_t - gamma * m_s
            b_kl = (gamma.unsqueeze(-1) * s_topk_probs * valid_k_f) - t_probs
        else:
            kl_per_tok = kl_topk * t2
            a_kl = m_t
            b_kl = -t_probs
    elif kl_mode == "skew":
        lam = float(skew_alpha)
        one_m_lam = 1.0 - lam
        mix_topk = (lam * t_probs + one_m_lam * s_topk_probs).clamp(min=eps)
        kl_topk = torch.where(
            t_probs > 0.0, t_probs * (t_logp_eff - torch.log(mix_topk)), zero_k
        ).sum(dim=-1)
        w_k = (one_m_lam * t_probs * s_topk_probs) / mix_topk
        if use_tail:
            mix_tail_raw = lam * tau_t + one_m_lam * q_s
            mix_tail = mix_tail_raw.clamp(min=eps)
            m_cut = ((one_m_lam * tau_t) / max_tail_gamma).clamp(min=eps)
            mix_tail_log = torch.maximum(mix_tail, m_cut)
            kl_tail = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(mix_tail_log))
                + (max_tail_gamma / one_m_lam) * (m_cut - mix_tail).clamp(min=0.0),
                zero_n,
            )
            kl_per_tok = (kl_topk + kl_tail) * t2
            mix_tail_active = tail_active & (mix_tail_raw > eps)
            gamma = torch.where(
                mix_tail_active,
                ((one_m_lam * tau_t) / mix_tail).clamp(max=max_tail_gamma),
                zero_n,
            )
            a_kl = w_k.sum(dim=-1) - gamma * m_s
            b_kl = (gamma.unsqueeze(-1) * s_topk_probs * valid_k_f) - w_k
        else:
            kl_per_tok = kl_topk * t2
            a_kl = w_k.sum(dim=-1)
            b_kl = -w_k
    elif kl_mode == "reverse":
        log_eps = math.log(eps)
        t_logp_safe = t_logp_eff.clamp(min=log_eps)
        if use_tail:
            q_pos = valid_k & (s_topk_probs > 0.0)
            kl_topk = torch.where(
                q_pos, s_topk_probs * (s_topk_logp - t_logp_safe), zero_k
            ).sum(dim=-1)
            log_tau_safe = torch.log(tau_t.clamp(min=eps))
            tail_q_active = q_s_raw > eps
            log_q_s = torch.log(q_s)
            kl_tail = torch.where(tail_q_active, q_s * (log_q_s - log_tau_safe), zero_n)
            kl_per_tok = (kl_topk + kl_tail) * t2

            # Exact analytic gradient coefficients for D_KL(q || p) on (K + tail) buckets:
            # g_k = log(q_k / p_k) + 1, g_s = (log(q_s / tau_t) + 1) when q_s_raw > eps else 0.
            g_k_q_k = torch.where(
                q_pos, s_topk_probs * (s_topk_logp - t_logp_safe + 1.0), zero_k
            )
            g_s = torch.where(tail_q_active, (log_q_s - log_tau_safe) + 1.0, zero_n)
            a_kl = g_s * m_s - g_k_q_k.sum(dim=-1)
            b_kl = g_k_q_k - (g_s.unsqueeze(-1) * s_topk_probs * valid_k_f)
        else:
            s_logp_renorm = F.log_softmax(s_topk_logits.float() * inv_t, dim=-1)
            q_renorm = s_logp_renorm.exp()
            q_pos = q_renorm > 0.0
            diff_k = s_logp_renorm - t_logp_safe
            d_rev = torch.where(q_pos, q_renorm * diff_k, zero_k).sum(dim=-1)
            kl_per_tok = d_rev * t2
            a_kl = zero_n
            b_kl = torch.where(q_pos, q_renorm * (diff_k - d_rev.unsqueeze(-1)), zero_k)
    else:
        # kl_mode == "jsd": 0.5 * KL(p || m) + 0.5 * KL(q || m), m = 0.5 * (p + q)
        if use_tail:
            q_pos = valid_k & (s_topk_probs > 0.0)
            m_k = (0.5 * (t_probs + s_topk_probs)).clamp(min=1e-20)
            log_m_k = torch.log(m_k)
            kl_p_m_topk = torch.where(
                t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), zero_k
            ).sum(dim=-1)
            kl_q_m_topk = torch.where(
                q_pos, s_topk_probs * (s_topk_logp - log_m_k), zero_k
            ).sum(dim=-1)

            tail_q_active = q_s_raw > eps
            m_tail = (0.5 * (tau_t + q_s)).clamp(min=0.5 * eps)
            log_m_tail = torch.log(m_tail)
            kl_p_m_tail = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - log_m_tail),
                zero_n,
            )
            log_q_s = torch.log(q_s)
            kl_q_m_tail = torch.where(tail_q_active, q_s * (log_q_s - log_m_tail), zero_n)
            kl_per_tok = 0.5 * (kl_p_m_topk + kl_q_m_topk + kl_p_m_tail + kl_q_m_tail) * t2

            # Exact analytic gradient: d(JSD)/d(q_k) = 0.5 * log(q_k / m_k),
            # d(JSD)/d(q_s) = 0.5 * log(q_s / m_tail) when q_s_raw > eps else 0.
            g_k_q_k = torch.where(
                q_pos, 0.5 * s_topk_probs * (s_topk_logp - log_m_k), zero_k
            )
            g_s = torch.where(tail_q_active, 0.5 * (log_q_s - log_m_tail), zero_n)
            a_kl = g_s * m_s - g_k_q_k.sum(dim=-1)
            b_kl = g_k_q_k - (g_s.unsqueeze(-1) * s_topk_probs * valid_k_f)
        else:
            s_logp_renorm = F.log_softmax(s_topk_logits.float() * inv_t, dim=-1)
            q_renorm = s_logp_renorm.exp()
            q_pos = q_renorm > 0.0
            m_k = (0.5 * (t_probs + q_renorm)).clamp(min=1e-20)
            log_m_k = torch.log(m_k)
            kl_p_m = torch.where(
                t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), zero_k
            ).sum(dim=-1)
            kl_q_m = torch.where(
                q_pos, q_renorm * (s_logp_renorm - log_m_k), zero_k
            ).sum(dim=-1)
            kl_per_tok = 0.5 * (kl_p_m + kl_q_m) * t2
            a_kl = zero_n
            b_kl = torch.where(
                q_pos,
                0.5 * q_renorm * ((s_logp_renorm - log_m_k) - kl_q_m.unsqueeze(-1)),
                zero_k,
            )

    return kl_per_tok, a_kl, b_kl


if HAS_TRITON:
    _KD_FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=3),
        # [P1-05] Spill-free num_warps=8 configs for Quad-RBF D=64/128 on sm_120 (<=255 regs/thr).
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=8, num_stages=2),
    ]

    _KD_DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=3),
        # [P1-05] Spill-free num_warps=8 dw configs for Quad-RBF FUSE_DW2 on sm_120.
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ]

    def _make_kd_smem_pruner(*, is_dw: bool, is_fwd_only: bool = False):
        def _prune(configs, named_args, **kwargs):
            d_pad = int(kwargs.get("D_PAD", named_args.get("D_PAD", 64)))
            has_quad = bool(kwargs.get("HAS_QUAD", named_args.get("HAS_QUAD", False)))
            fuse_dw2 = bool(kwargs.get("FUSE_DW2", named_args.get("FUSE_DW2", has_quad)))
            w_ptr = named_args.get("W_ptr")
            is_ieee = (
                bool(kwargs.get("USE_IEEE", False))
                or bool(named_args.get("USE_IEEE", False))
                or getattr(w_ptr, "dtype", None) == torch.float32
            )
            elem_bytes = 4 if is_ieee else 2
            device_smem = _SM120_MAX_SMEM_BYTES
            if isinstance(w_ptr, torch.Tensor) and w_ptr.is_cuda:
                try:
                    props = torch.cuda.get_device_properties(w_ptr.device)
                    optin = getattr(props, "shared_memory_per_block_optin", 0)
                    if optin and optin > 0:
                        device_smem = min(device_smem, int(optin))
                except Exception:
                    pass
            return _prune_kd_configs(
                configs,
                d_pad=d_pad,
                elem_bytes=elem_bytes,
                is_dw=is_dw,
                has_quad=has_quad,
                fuse_dw2=fuse_dw2,
                is_fwd_only=is_fwd_only,
                device_smem_limit=device_smem,
            )

        return _prune

    _prune_kd_fwd = _make_kd_smem_pruner(is_dw=False, is_fwd_only=True)
    _prune_kd_fwd_dx = _make_kd_smem_pruner(is_dw=False, is_fwd_only=False)
    _prune_kd_dw = _make_kd_smem_pruner(is_dw=True)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "USE_TMA", "USE_IEEE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd},
    )
    @triton.jit
    def _linear_kd_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        CE_LOSS_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_qn,
        stride_qd,
        inv_t,
        ignore_index,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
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

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                q_tile = tl.load(
                    q_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )

        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        m_1 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_1 = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
            if USE_TMA:
                w_tile = w_desc.load([v_start, 0])
            elif EVEN_V and EVEN_D:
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

            if HAS_QUAD:
                # w2 = w^2 - mean_dim0(w^2) rebuilt in registers from the streamed tile;
                # quad dot runs first and folds into the linear dot via acc= to keep 1 live acc.
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(
                        q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                    )
            else:
                if USE_IEEE:
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, eviction_policy="evict_last"
                    ).to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init,
                        mask=v_mask,
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            if IS_TEMP_ONE:
                logits_2 = logits * LOG2E
                m_blk = tl.max(logits_2, axis=1)
                m_new = tl.maximum(m_t, m_blk)
                alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
                p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits_2 - m_new[:, None]))
                l_t = l_t * alpha_m + tl.sum(p, axis=1)
                m_t = m_new
            else:
                logits_t2 = logits * inv_t_log2e
                m_blk_t = tl.max(logits_t2, axis=1)
                m_new_t = tl.maximum(m_t, m_blk_t)
                alpha_t = tl.where(m_new_t == float("-inf"), 0.0, tl.exp2(m_t - m_new_t))
                p_t = tl.where(m_new_t[:, None] == float("-inf"), 0.0, tl.exp2(logits_t2 - m_new_t[:, None]))
                l_t = l_t * alpha_t + tl.sum(p_t, axis=1)
                m_t = m_new_t

                if NEED_CE or HAS_ZLOSS:
                    logits_12 = logits * LOG2E
                    m_blk_1 = tl.max(logits_12, axis=1)
                    m_new_1 = tl.maximum(m_1, m_blk_1)
                    alpha_1 = tl.where(m_new_1 == float("-inf"), 0.0, tl.exp2(m_1 - m_new_1))
                    p_1 = tl.where(m_new_1[:, None] == float("-inf"), 0.0, tl.exp2(logits_12 - m_new_1[:, None]))
                    l_1 = l_1 * alpha_1 + tl.sum(p_1, axis=1)
                    m_1 = m_new_1

            w_ptrs += w_step

        lse2_t = m_t + tl.log2(l_t)
        tl.store(LSE2_T_ptr + n_offs, lse2_t, mask=n_mask)

        if NEED_CE or HAS_ZLOSS:
            # T=1 (un-temperature-scaled) base-2 lse. Needed by the CE loss and by
            # the z-loss term z_w * logsumexp(z)^2, which must use the UNSCALED
            # logits z (NOT z / T).
            lse2_1 = lse2_t if IS_TEMP_ONE else (m_1 + tl.log2(l_1))

        if NEED_CE:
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
            target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            if HAS_QUAD:
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                target_logit = target_logit + c_det_v * tl.sum(
                    q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                )
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            ce_loss_i = tl.where(valid, lse2_1 * LN2 - target_logit, 0.0)
            tl.store(CE_LOSS_ptr + n_offs, ce_loss_i, mask=n_mask)
            if not IS_TEMP_ONE:
                lse2_1_store = tl.where(valid, lse2_1, float("inf"))
                tl.store(LSE2_1_ptr + n_offs, lse2_1_store, mask=n_mask)
        elif HAS_ZLOSS and not IS_TEMP_ONE:
            # No CE term: store the raw finite T=1 lse; the host applies the
            # z-valid mask (kl_mask or all-ones) when reading it back.
            tl.store(LSE2_1_ptr + n_offs, lse2_1, mask=n_mask)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "USE_TMA", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def _linear_kd_online_fwd_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_T_ptr,
        CE_LOSS_ptr,
        EW_ptr,
        EW2_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ewn,
        stride_ewd,
        stride_ew2n,
        stride_ew2d,
        stride_qn,
        stride_qd,
        inv_t,
        ignore_index,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        """[Tier-A] Exact fused online FWD+DX kernel for single-exit KD.

        Computes `lse2_t`, optional `ce_loss` (when T==1 and NEED_CE), AND exact
        softmax-weighted expectations `E_W[n] = sum_v p[n,v] W[v]` and
        `E_W2[n] = sum_v p[n,v] W2[v]` inside the single forward V-pass using
        Flash-style online rescaling. Backward multiplies `E_W`/`E_W2` by per-token
        scalar `c[n]` and adds only the sparse top-K/CE gather, eliminating 100% of
        `cutlass_linear_kd_dx_kernel`.
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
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
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        scale_log2e = LOG2E if IS_TEMP_ONE else (inv_t * LOG2E)
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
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

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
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

            m_blk = tl.max(logits, axis=1) * scale_log2e
            m_new = tl.maximum(m_t, m_blk)
            alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
            p_unnorm = tl.where(
                m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits * scale_log2e - m_new[:, None])
            )
            l_t = l_t * alpha_m + tl.sum(p_unnorm, axis=1)
            ew_acc = ew_acc * alpha_m[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc * alpha_m[:, None]

            if PROB_SCALE != 1.0:
                p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype)
            else:
                p_c = p_unnorm.to(w_tile.dtype)
            if USE_IEEE:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, input_precision="ieee", out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, out_dtype=tl.float32)
            m_t = m_new
            w_ptrs += w_step

        lse2_t = m_t + tl.log2(l_t)
        tl.store(LSE2_T_ptr + n_offs, lse2_t, mask=n_mask)

        inv_scale_l = tl.where(l_t > 0.0, (1.0 / PROB_SCALE) / l_t, 0.0)
        ew_out = (ew_acc * inv_scale_l[:, None]).to(EW_ptr.dtype.element_ty)
        ew_ptrs = (
            EW_ptr
            + n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        if EVEN_D:
            tl.store(ew_ptrs, ew_out, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(ew_ptrs, ew_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if HAS_QUAD:
            ew2_out = (ew2_acc * inv_scale_l[:, None]).to(EW2_ptr.dtype.element_ty)
            ew2_ptrs = (
                EW2_ptr
                + n_offs[:, None].to(tl.int64) * stride_ew2n
                + d_offs[None, :].to(tl.int64) * stride_ew2d
            )
            if EVEN_D:
                tl.store(ew2_ptrs, ew2_out, mask=n_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(ew2_ptrs, ew2_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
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
            target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            if HAS_QUAD:
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                target_logit = target_logit + c_det_v * tl.sum(
                    q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                )
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            ce_loss_i = tl.where(valid, lse2_t * LN2 - target_logit, 0.0)
            tl.store(CE_LOSS_ptr + n_offs, ce_loss_i, mask=n_mask)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def _linear_kd_online_fwd_dx_splitv_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        M_part_ptr,
        L_part_ptr,
        EW_part_ptr,
        EW2_part_ptr,
        TLOGIT_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        v_chunk,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ms,
        stride_ews,
        stride_ewn,
        stride_ewd,
        stride_qn,
        stride_qd,
        inv_t,
        ignore_index,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
    ):
        """[Tier-A] Split-V 2D-grid `(cdiv(N, BLOCK_N), SPLIT_V)` online FWD+DX partial kernel."""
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
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_lo = pid_s * v_chunk
        v_hi = tl.minimum(V, v_lo + v_chunk)
        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        scale_log2e = LOG2E if IS_TEMP_ONE else (inv_t * LOG2E)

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
            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))

            m_blk = tl.max(logits, axis=1) * scale_log2e
            m_new = tl.maximum(m_t, m_blk)
            alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
            p_unnorm = tl.where(
                m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits * scale_log2e - m_new[:, None])
            )
            l_t = l_t * alpha_m + tl.sum(p_unnorm, axis=1)
            ew_acc = ew_acc * alpha_m[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc * alpha_m[:, None]
            if PROB_SCALE != 1.0:
                p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype)
            else:
                p_c = p_unnorm.to(w_tile.dtype)
            if USE_IEEE:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, input_precision="ieee", out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, out_dtype=tl.float32)
            m_t = m_new

        inv_ps = 1.0 / PROB_SCALE
        part_ml_off = pid_s.to(tl.int64) * stride_ms + n_offs
        tl.store(M_part_ptr + part_ml_off, m_t, mask=n_mask)
        tl.store(L_part_ptr + part_ml_off, l_t, mask=n_mask)

        part_ew_base = (
            pid_s.to(tl.int64) * stride_ews
            + n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        if EVEN_D:
            tl.store(EW_part_ptr + part_ew_base, ew_acc * inv_ps, mask=n_mask[:, None], eviction_policy="evict_first")
            if HAS_QUAD:
                tl.store(EW2_part_ptr + part_ew_base, ew2_acc * inv_ps, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(EW_part_ptr + part_ew_base, ew_acc * inv_ps, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if HAS_QUAD:
                tl.store(EW2_part_ptr + part_ew_base, ew2_acc * inv_ps, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
            if pid_s == 0:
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
                target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
                if HAS_QUAD:
                    w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                    target_logit = target_logit + c_det_v * tl.sum(
                        q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                    )
                if HAS_BIAS:
                    b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                    target_logit = target_logit + b_target
                tl.store(TLOGIT_ptr + n_offs, target_logit, mask=n_mask)

    @triton.jit
    def _kd_online_fwd_dx_splitv_merge_kernel(
        M_part_ptr,
        L_part_ptr,
        EW_part_ptr,
        EW2_part_ptr,
        TLOGIT_ptr,
        T_ptr,
        LSE2_T_ptr,
        CE_LOSS_ptr,
        EW_ptr,
        EW2_ptr,
        N,
        V,
        D,
        stride_ms,
        stride_ews,
        stride_ewn,
        stride_ewd,
        stride_outn,
        stride_outd,
        ignore_index,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_QUAD: tl.constexpr,
    ):
        """[Tier-A] Deterministic zero-atomic Split-V merge for online KD FWD+DX."""
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        m_max = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        for s in range(0, SPLIT_V):
            m_s = tl.load(M_part_ptr + s * stride_ms + n_offs, mask=n_mask, other=float("-inf"))
            m_max = tl.maximum(m_max, m_s)

        l_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        if HAS_QUAD:
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        nd_offs = (
            n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        for s in range(0, SPLIT_V):
            m_s = tl.load(M_part_ptr + s * stride_ms + n_offs, mask=n_mask, other=float("-inf"))
            l_s = tl.load(L_part_ptr + s * stride_ms + n_offs, mask=n_mask, other=0.0)
            beta = tl.where((m_max == float("-inf")) | (m_s == float("-inf")), 0.0, tl.exp2(m_s - m_max))
            l_acc = l_acc + l_s * beta
            part_ptrs = s * stride_ews + nd_offs
            if EVEN_D:
                ew_s = tl.load(EW_part_ptr + part_ptrs, mask=n_mask[:, None], other=0.0)
                if HAS_QUAD:
                    ew2_s = tl.load(EW2_part_ptr + part_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                ew_s = tl.load(EW_part_ptr + part_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                if HAS_QUAD:
                    ew2_s = tl.load(EW2_part_ptr + part_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            ew_acc = ew_acc + ew_s * beta[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc + ew2_s * beta[:, None]

        lse2_t = tl.where(m_max == float("-inf"), float("-inf"), m_max + tl.log2(l_acc))
        tl.store(LSE2_T_ptr + n_offs, lse2_t, mask=n_mask)

        inv_l = tl.where(l_acc > 0.0, 1.0 / l_acc, 0.0)
        out_ptrs = (
            n_offs[:, None].to(tl.int64) * stride_outn
            + d_offs[None, :].to(tl.int64) * stride_outd
        )
        ew_out = (ew_acc * inv_l[:, None]).to(EW_ptr.dtype.element_ty)
        if EVEN_D:
            tl.store(EW_ptr + out_ptrs, ew_out, mask=n_mask[:, None], eviction_policy="evict_first")
            if HAS_QUAD:
                ew2_out = (ew2_acc * inv_l[:, None]).to(EW2_ptr.dtype.element_ty)
                tl.store(EW2_ptr + out_ptrs, ew2_out, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(EW_ptr + out_ptrs, ew_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if HAS_QUAD:
                ew2_out = (ew2_acc * inv_l[:, None]).to(EW2_ptr.dtype.element_ty)
                tl.store(EW2_ptr + out_ptrs, ew2_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
            t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
            valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
            tlogit = tl.load(TLOGIT_ptr + n_offs, mask=n_mask, other=0.0)
            ce_loss_i = tl.where(valid, lse2_t * LN2 - tlogit, 0.0)
            tl.store(CE_LOSS_ptr + n_offs, ce_loss_i, mask=n_mask)

    @triton.jit
    def _gather_topk_logits_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        IDX_ptr,
        OUT_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        K,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_qn,
        stride_qd,
        stride_in,
        stride_ik,
        stride_on,
        stride_ok,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid is (cdiv(N, BLOCK_N),): each program handles BLOCK_N tokens and loops
        # over the K top-k slots, so the x/q rows are loaded once per token block
        # instead of once per (n, k) pair as with the old (N*K,) grid.
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0
                ).to(tl.float32)

        for k in range(0, K):
            idx_val = tl.load(
                IDX_ptr + n_offs.to(tl.int64) * stride_in + k.to(tl.int64) * stride_ik,
                mask=n_mask,
                other=0,
            ).to(tl.int64)
            in_bounds = n_mask & (idx_val >= 0) & (idx_val < V)
            safe_idx = tl.where(in_bounds, idx_val, 0)
            w_ptrs = (
                W_ptr
                + safe_idx[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                wv_raw = tl.load(w_ptrs, mask=in_bounds[:, None], other=0.0)
            else:
                wv_raw = tl.load(
                    w_ptrs, mask=in_bounds[:, None] & d_mask[None, :], other=0.0
                )
            wv = wv_raw.to(tl.float32)

            dot_val = tl.sum(x_tile * wv, axis=1)
            if HAS_QUAD:
                w2v = (wv * wv - w2_mean[None, :]).to(wv_raw.dtype).to(tl.float32)
                dot_val = dot_val + c_det_v * tl.sum(q_tile * w2v, axis=1)
            if HAS_BIAS:
                dot_val = dot_val + tl.load(
                    B_ptr + safe_idx, mask=in_bounds, other=0.0
                ).to(tl.float32)
            dot_val = tl.where(in_bounds, dot_val, 0.0)
            tl.store(
                OUT_ptr + n_offs.to(tl.int64) * stride_on + k.to(tl.int64) * stride_ok,
                dot_val,
                mask=n_mask,
            )

    @triton.jit
    def _gather_topk_logits_kernel_vec(
        X_ptr,
        W_ptr,
        B_ptr,
        IDX_ptr,
        OUT_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        K,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_qn,
        stride_qd,
        stride_in,
        stride_ik,
        stride_on,
        stride_ok,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Spill-free tiled BLOCK_K-vectorized top-K gather (BLOCK_N=32, BLOCK_K<=16):
        # tiles K in steps of BLOCK_K so peak wv tile stays <= 64 fp32 regs/thread
        # even for K=64..128, D=64..256 (eliminating the 257-reg spill of un-tiled K).
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0
                ).to(tl.float32)

        k_init = tl.arange(0, BLOCK_K)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + k_init
            k_mask = k_offs < K
            nk_mask = n_mask[:, None] & k_mask[None, :]

            idx_vals = tl.load(
                IDX_ptr
                + n_offs[:, None].to(tl.int64) * stride_in
                + k_offs[None, :].to(tl.int64) * stride_ik,
                mask=nk_mask,
                other=0,
            ).to(tl.int64)
            in_bounds = nk_mask & (idx_vals >= 0) & (idx_vals < V)
            safe_idx = tl.where(in_bounds, idx_vals, 0)

            w_ptrs = (
                W_ptr
                + safe_idx[:, :, None].to(tl.int64) * stride_wv
                + d_offs[None, None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                wv_raw = tl.load(w_ptrs, mask=in_bounds[:, :, None], other=0.0)
            else:
                wv_raw = tl.load(
                    w_ptrs,
                    mask=in_bounds[:, :, None] & d_mask[None, None, :],
                    other=0.0,
                )
            wv = wv_raw.to(tl.float32)

            dot_val = tl.sum(x_tile[:, None, :] * wv, axis=2)
            if HAS_QUAD:
                w2v = (wv * wv - w2_mean[None, None, :]).to(wv_raw.dtype).to(tl.float32)
                dot_val = dot_val + c_det_v * tl.sum(q_tile[:, None, :] * w2v, axis=2)
            if HAS_BIAS:
                b_vals = tl.load(B_ptr + safe_idx, mask=in_bounds, other=0.0).to(tl.float32)
                dot_val = dot_val + b_vals
            dot_val = tl.where(in_bounds, dot_val, 0.0)
            tl.store(
                OUT_ptr
                + n_offs[:, None].to(tl.int64) * stride_on
                + k_offs[None, :].to(tl.int64) * stride_ok,
                dot_val,
                mask=nk_mask,
            )

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "USE_TMA", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DQ"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def cutlass_linear_kd_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        REL_A_KL_ptr,
        REL_A_1_ptr,
        W2Mean_ptr,
        MAX_S_ptr,
        DX_ptr,
        DQ_ptr,
        Q_ptr,
        N,
        V,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dxn,
        stride_dxd,
        stride_dqn,
        stride_dqd,
        stride_qn,
        stride_qd,
        inv_t,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        max_s = tl.load(MAX_S_ptr)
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

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                q_tile = tl.load(
                    q_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            if NEEDS_DQ:
                # dq_pre (before the c_det factor) so the host can compute both
                # g_q = c_det * dq_pre and g_c = sum_n <q_n, dq_pre[n]> (valid at c_det=0).
                dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        lse2_t = tl.load(LSE2_T_ptr + n_offs, mask=n_mask, other=float("inf"))
        rel_a_kl = tl.load(REL_A_KL_ptr + n_offs, mask=n_mask, other=0.0)
        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
            rel_a_1 = tl.load(REL_A_1_ptr + n_offs, mask=n_mask, other=0.0)
            lse2_1 = tl.load(LSE2_1_ptr + n_offs, mask=n_mask, other=float("inf"))

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
            if USE_TMA:
                w_tile = w_desc.load([v_start, 0])
            elif EVEN_V and EVEN_D:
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

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(
                        q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                    )
            else:
                if USE_IEEE:
                    logits = tl.dot(
                        x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, eviction_policy="evict_last"
                    ).to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init,
                        mask=v_mask,
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            if IS_TEMP_ONE:
                # Host hoisted rel_a_kl + rel_a_ce + rel_z into REL_A_KL_ptr.
                p_t = tl.exp2(logits * LOG2E - lse2_t[:, None])
                coeff = rel_a_kl[:, None] * p_t
            else:
                p_t = tl.exp2(logits * inv_t_log2e - lse2_t[:, None])
                coeff = rel_a_kl[:, None] * p_t
                if NEED_CE or HAS_ZLOSS:
                    # Host hoisted rel_a_1 = rel_a_ce + rel_z into REL_A_1_ptr.
                    p_1 = tl.exp2(logits * LOG2E - lse2_1[:, None])
                    coeff = coeff + rel_a_1[:, None] * p_1

            if PROB_SCALE != 1.0:
                coeff_cast = (coeff * PROB_SCALE).to(x_tile.dtype)
            else:
                coeff_cast = coeff.to(x_tile.dtype)

            if USE_IEEE:
                dx_acc = tl.dot(
                    coeff_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                dx_acc = tl.dot(coeff_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)
            if HAS_QUAD and NEEDS_DQ:
                if USE_IEEE:
                    dq_acc = tl.dot(
                        coeff_cast, w2_tile, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dq_acc = tl.dot(coeff_cast, w2_tile, acc=dq_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        if PROB_SCALE != 1.0:
            dx_out = dx_acc * ((1.0 / PROB_SCALE) * max_s)
        else:
            dx_out = dx_acc * max_s

        dx_ptrs = (
            DX_ptr
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        if EVEN_D:
            tl.store(dx_ptrs, dx_out, mask=n_mask[:, None])
        else:
            tl.store(dx_ptrs, dx_out, mask=n_mask[:, None] & d_mask[None, :])

        if HAS_QUAD and NEEDS_DQ:
            if PROB_SCALE != 1.0:
                dq_out = dq_acc * ((1.0 / PROB_SCALE) * max_s)
            else:
                dq_out = dq_acc * max_s
            dq_ptrs = (
                DQ_ptr
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                tl.store(dq_ptrs, dq_out, mask=n_mask[:, None])
            else:
                tl.store(dq_ptrs, dq_out, mask=n_mask[:, None] & d_mask[None, :])

    _linear_kd_dx_kernel = cutlass_linear_kd_dx_kernel
    _CUTLASS_LINEAR_KD_DX_ORIG = cutlass_linear_kd_dx_kernel

    @triton.autotune(
        configs=_KD_DW_CONFIGS,
        key=["V", "D_PAD", "USE_TMA", "PERSISTENT", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DW", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_kd_dw},
        reset_to_zero=["CTR_ptr"],
    )
    @triton.jit
    def cutlass_linear_kd_dw_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        REL_A_KL_ptr,
        REL_A_1_ptr,
        MAX_S_ptr,
        DW_ptr,
        DB_ptr,
        Q_ptr,
        W2Mean_ptr,
        COLSUM_ptr,
        N,
        V,
        D,
        c_det,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        stride_qn,
        stride_qd,
        inv_t,
        CTR_ptr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        FUSE_DW2: tl.constexpr,
        USE_TMA: tl.constexpr = False,
        PERSISTENT: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D
        max_s = tl.load(MAX_S_ptr)
        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if FUSE_DW2:
                colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x_step = BLOCK_N * stride_xn
        q_step = BLOCK_N * stride_qn
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            x_desc = tl.make_tensor_descriptor(X_ptr, [N, D], [stride_xn, 1], [BLOCK_N, D_PAD])
            if HAS_QUAD:
                q_desc = tl.make_tensor_descriptor(Q_ptr, [N, D], [stride_qn, 1], [BLOCK_N, D_PAD])

        num_v_tiles = tl.cdiv(V, BLOCK_V)
        if PERSISTENT:
            pid_v = tl.atomic_add(CTR_ptr, 1).to(tl.int32)
        else:
            pid_v = tl.program_id(0).to(tl.int32)
        keep_running = pid_v < num_v_tiles

        while keep_running:
            v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V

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
                b_tile = tl.load(
                    B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

            dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
            db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)
            if HAS_QUAD and FUSE_DW2:
                dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)

            x_ptrs = (
                X_ptr
                + n_init[:, None].to(tl.int64) * stride_xn
                + d_offs[None, :].to(tl.int64) * stride_xd
            )
            if HAS_QUAD:
                q_ptrs = (
                    Q_ptr
                    + n_init[:, None].to(tl.int64) * stride_qn
                    + d_offs[None, :].to(tl.int64) * stride_qd
                )

            for n_start in range(0, N, BLOCK_N):
                n_offs = n_start + n_init
                if USE_TMA:
                    if EVEN_N:
                        lse2_t = tl.load(LSE2_T_ptr + n_offs, eviction_policy="evict_last")
                        rel_a_kl = tl.load(REL_A_KL_ptr + n_offs, eviction_policy="evict_last")
                        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                            rel_a_1 = tl.load(REL_A_1_ptr + n_offs, eviction_policy="evict_last")
                            lse2_1 = tl.load(LSE2_1_ptr + n_offs, eviction_policy="evict_last")
                    else:
                        n_mask = n_offs < N
                        lse2_t = tl.load(
                            LSE2_T_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                        )
                        rel_a_kl = tl.load(
                            REL_A_KL_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                        )
                        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                            rel_a_1 = tl.load(
                                REL_A_1_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                            )
                            lse2_1 = tl.load(
                                LSE2_1_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                            )
                    x_tile = x_desc.load([n_start, 0])
                    if HAS_QUAD:
                        q_tile = q_desc.load([n_start, 0])
                elif EVEN_N and EVEN_D:
                    lse2_t = tl.load(LSE2_T_ptr + n_offs, eviction_policy="evict_last")
                    rel_a_kl = tl.load(REL_A_KL_ptr + n_offs, eviction_policy="evict_last")
                    if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                        rel_a_1 = tl.load(REL_A_1_ptr + n_offs, eviction_policy="evict_last")
                        lse2_1 = tl.load(LSE2_1_ptr + n_offs, eviction_policy="evict_last")
                    x_tile = tl.load(x_ptrs, eviction_policy="evict_last")
                    if HAS_QUAD:
                        q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
                else:
                    n_mask = n_offs < N
                    lse2_t = tl.load(
                        LSE2_T_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                    )
                    rel_a_kl = tl.load(
                        REL_A_KL_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                    )
                    if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                        rel_a_1 = tl.load(
                            REL_A_1_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                        )
                        lse2_1 = tl.load(
                            LSE2_1_ptr + n_offs,
                            mask=n_mask,
                            other=float("inf"),
                            eviction_policy="evict_last",
                        )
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
                    if HAS_QUAD:
                        if EVEN_D:
                            q_tile = tl.load(
                                q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                            )
                        else:
                            q_tile = tl.load(
                                q_ptrs,
                                mask=n_mask[:, None] & d_mask[None, :],
                                other=0.0,
                                eviction_policy="evict_last",
                            )

                if HAS_QUAD:
                    if USE_IEEE:
                        quad_logits = tl.dot(
                            w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32
                        )
                        logits = tl.dot(
                            w_tile, tl.trans(x_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32
                        )
                    else:
                        quad_logits = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
                        logits = tl.dot(
                            w_tile, tl.trans(x_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32
                        )
                else:
                    if USE_IEEE:
                        logits = tl.dot(
                            w_tile, tl.trans(x_tile), input_precision="ieee", out_dtype=tl.float32
                        )
                    else:
                        logits = tl.dot(w_tile, tl.trans(x_tile), out_dtype=tl.float32)
                if HAS_BIAS:
                    logits = logits + b_tile[:, None]

                if IS_TEMP_ONE:
                    p_t = tl.exp2(logits * LOG2E - lse2_t[None, :])
                    coeff = rel_a_kl[None, :] * p_t
                else:
                    p_t = tl.exp2(logits * inv_t_log2e - lse2_t[None, :])
                    coeff = rel_a_kl[None, :] * p_t
                    if NEED_CE or HAS_ZLOSS:
                        p_1 = tl.exp2(logits * LOG2E - lse2_1[None, :])
                        coeff = coeff + rel_a_1[None, :] * p_1

                if NEEDS_DB:
                    db_acc += tl.sum(coeff, axis=1)
                if NEEDS_DW or (HAS_QUAD and FUSE_DW2):
                    if PROB_SCALE != 1.0:
                        coeff_cast = (coeff * PROB_SCALE).to(w_tile.dtype)
                    else:
                        coeff_cast = coeff.to(w_tile.dtype)

                    if NEEDS_DW:
                        if USE_IEEE:
                            dw_acc = tl.dot(
                                coeff_cast, x_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                            )
                        else:
                            dw_acc = tl.dot(coeff_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)
                    if HAS_QUAD and FUSE_DW2:
                        if USE_IEEE:
                            dw2_acc = tl.dot(
                                coeff_cast, q_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32
                            )
                        else:
                            dw2_acc = tl.dot(coeff_cast, q_tile, acc=dw2_acc, out_dtype=tl.float32)
                x_ptrs += x_step
                if HAS_QUAD:
                    q_ptrs += q_step

            if HAS_QUAD and FUSE_DW2:
                if PROB_SCALE != 1.0:
                    g_w2_dense = c_det_v * dw2_acc * ((1.0 / PROB_SCALE) * max_s)
                    dw_dense = dw_acc * ((1.0 / PROB_SCALE) * max_s)
                else:
                    g_w2_dense = c_det_v * dw2_acc * max_s
                    dw_dense = dw_acc * max_s
                w_f = w_tile.to(tl.float32)
                dw_out = dw_dense + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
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
                if PROB_SCALE != 1.0:
                    dw_out = dw_acc * ((1.0 / PROB_SCALE) * max_s)
                else:
                    dw_out = dw_acc * max_s

                dw_ptrs = (
                    DW_ptr
                    + v_offs[:, None].to(tl.int64) * stride_dwv
                    + d_offs[None, :].to(tl.int64) * stride_dwd
                )
                if EVEN_D:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None], eviction_policy="evict_first")
                else:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if NEEDS_DB:
                tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask, eviction_policy="evict_first")

            if PERSISTENT:
                pid_v = tl.atomic_add(CTR_ptr, 1).to(tl.int32)
                keep_running = pid_v < num_v_tiles
            else:
                keep_running = pid_v < 0

    _linear_kd_dw_kernel = cutlass_linear_kd_dw_kernel
    _CUTLASS_LINEAR_KD_DW_ORIG = cutlass_linear_kd_dw_kernel

    @triton.jit
    def _sparse_kd_dx_gather_kernel(
        W_ptr,
        W2Mean_ptr,
        IDX_ptr,
        B_KL_ptr,
        T_ptr,
        A_CE_ptr,
        DX_ptr,
        DQ_ptr,
        N,
        K,
        D,
        stride_wv,
        stride_wd,
        stride_in,
        stride_ik,
        stride_bn,
        stride_bk,
        stride_dxn,
        stride_dxd,
        stride_dqn,
        stride_dqd,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEED_KL: tl.constexpr,
        NEED_CE: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        WANT_DQ: tl.constexpr,
    ):
        """Fused predicated sparse gather for KD dx and dq_pre.

        Shares one cast W load in registers across dx and dq_pre, rebuilds
        w2 = (w^2 - w2_mean).to(w.dtype).to(f32) in registers, and skips masked
        zero-coefficient entries without any host .nonzero() sync.
        """
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        if WANT_DQ:
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dx_add = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_add = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        if NEED_KL:
            for k in range(0, K):
                b_val = tl.load(
                    B_KL_ptr + n_offs.to(tl.int64) * stride_bn + k * stride_bk,
                    mask=n_mask,
                    other=0.0,
                )
                active = n_mask & (b_val != 0.0)
                idx_k = tl.load(
                    IDX_ptr + n_offs.to(tl.int64) * stride_in + k * stride_ik,
                    mask=active,
                    other=0,
                ).to(tl.int64)
                w_ptrs = (
                    W_ptr
                    + idx_k[:, None] * stride_wv
                    + d_offs[None, :].to(tl.int64) * stride_wd
                )
                if EVEN_D:
                    w_raw = tl.load(w_ptrs, mask=active[:, None], other=0.0)
                else:
                    w_raw = tl.load(w_ptrs, mask=active[:, None] & d_mask[None, :], other=0.0)
                w_f = w_raw.to(tl.float32)
                if NEEDS_DX:
                    dx_add += b_val[:, None] * w_f
                if WANT_DQ:
                    w2_f = (w_f * w_f - w2_mean[None, :]).to(w_raw.dtype).to(tl.float32)
                    dq_add += b_val[:, None] * w2_f

        if NEED_CE:
            a_ce = tl.load(A_CE_ptr + n_offs, mask=n_mask, other=0.0)
            ce_act = n_mask & (a_ce != 0.0)
            t_idx = tl.load(T_ptr + n_offs, mask=ce_act, other=0).to(tl.int64)
            wt_ptrs = (
                W_ptr
                + t_idx[:, None] * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                wt_raw = tl.load(wt_ptrs, mask=ce_act[:, None], other=0.0)
            else:
                wt_raw = tl.load(wt_ptrs, mask=ce_act[:, None] & d_mask[None, :], other=0.0)
            wt_f = wt_raw.to(tl.float32)
            if NEEDS_DX:
                dx_add -= a_ce[:, None] * wt_f
            if WANT_DQ:
                w2t_f = (wt_f * wt_f - w2_mean[None, :]).to(wt_raw.dtype).to(tl.float32)
                dq_add -= a_ce[:, None] * w2t_f

        if NEEDS_DX:
            dx_ptrs = (
                DX_ptr
                + n_offs[:, None].to(tl.int64) * stride_dxn
                + d_offs[None, :].to(tl.int64) * stride_dxd
            )
            if EVEN_D:
                dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None], other=0.0)
                tl.store(dx_ptrs, dx_cur + dx_add, mask=n_mask[:, None])
            else:
                dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                tl.store(dx_ptrs, dx_cur + dx_add, mask=n_mask[:, None] & d_mask[None, :])

        if WANT_DQ:
            dq_ptrs = (
                DQ_ptr
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None], other=0.0)
                tl.store(dq_ptrs, dq_cur + dq_add, mask=n_mask[:, None])
            else:
                dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                tl.store(dq_ptrs, dq_cur + dq_add, mask=n_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _sparse_kd_dw_scatter_kernel(
        X_ptr,
        Q_ptr,
        W_ptr,
        IDX_ptr,
        B_KL_ptr,
        T_ptr,
        A_CE_ptr,
        DW_ptr,
        DB_ptr,
        c_det,
        K,
        D,
        stride_xn,
        stride_xd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_in,
        stride_ik,
        stride_bn,
        stride_bk,
        stride_dwv,
        stride_dwd,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        NEED_KL: tl.constexpr,
        NEED_CE: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        DO_FUSE: tl.constexpr,
    ):
        """Predicated per-token sparse scatter into DW/DB.

        One CTA per token n checks scalar b_val != 0 / a_ce != 0 before touching
        W or issuing tl.atomic_add, skipping masked and invalid rows with zero
        warp divergence and zero host .nonzero() syncs.
        """
        pid_n = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D

        if NEEDS_DW:
            x_ptrs = X_ptr + pid_n * stride_xn + d_offs.to(tl.int64) * stride_xd
            if EVEN_D:
                x_row = tl.load(x_ptrs).to(tl.float32)
            else:
                x_row = tl.load(x_ptrs, mask=d_mask, other=0.0).to(tl.float32)
            if DO_FUSE:
                c_det_v = tl.load(c_det).to(tl.float32)
                q_ptrs = Q_ptr + pid_n * stride_qn + d_offs.to(tl.int64) * stride_qd
                if EVEN_D:
                    q_row = tl.load(q_ptrs).to(tl.float32)
                else:
                    q_row = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)

        if NEED_KL:
            for k in range(0, K):
                b_val = tl.load(B_KL_ptr + pid_n * stride_bn + k * stride_bk)
                if b_val != 0.0:
                    v_idx = tl.load(IDX_ptr + pid_n * stride_in + k * stride_ik).to(tl.int64)
                    if NEEDS_DW:
                        if DO_FUSE:
                            w_ptrs = W_ptr + v_idx * stride_wv + d_offs.to(tl.int64) * stride_wd
                            if EVEN_D:
                                w_row = tl.load(w_ptrs).to(tl.float32)
                            else:
                                w_row = tl.load(w_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                            val = b_val * (x_row + 2.0 * c_det_v * w_row * q_row)
                        else:
                            val = b_val * x_row
                        dw_ptrs = DW_ptr + v_idx * stride_dwv + d_offs.to(tl.int64) * stride_dwd
                        if EVEN_D:
                            tl.atomic_add(dw_ptrs, val)
                        else:
                            tl.atomic_add(dw_ptrs, val, mask=d_mask)
                    if NEEDS_DB:
                        tl.atomic_add(DB_ptr + v_idx, b_val)

        if NEED_CE:
            a_ce = tl.load(A_CE_ptr + pid_n)
            if a_ce != 0.0:
                t_idx = tl.load(T_ptr + pid_n).to(tl.int64)
                if NEEDS_DW:
                    if DO_FUSE:
                        wt_ptrs = W_ptr + t_idx * stride_wv + d_offs.to(tl.int64) * stride_wd
                        if EVEN_D:
                            wt_row = tl.load(wt_ptrs).to(tl.float32)
                        else:
                            wt_row = tl.load(wt_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                        ce_val = -a_ce * (x_row + 2.0 * c_det_v * wt_row * q_row)
                    else:
                        ce_val = -a_ce * x_row
                    dw_ptrs = DW_ptr + t_idx * stride_dwv + d_offs.to(tl.int64) * stride_dwd
                    if EVEN_D:
                        tl.atomic_add(dw_ptrs, ce_val)
                    else:
                        tl.atomic_add(dw_ptrs, ce_val, mask=d_mask)
                if NEEDS_DB:
                    tl.atomic_add(DB_ptr + t_idx, -a_ce)

    # -----------------------------------------------------------------------
    # True fused multi-exit Quad-RBF KD kernels (v5, mirroring triton_ce.py):
    #   - 2D grid (E, cdiv(N, BLOCK_N)) for fwd and dx (lockstep W streaming)
    #   - Single shared [N, K] top-K gather across all E exits (spill-free tiling)
    #   - 1-pass fused compute_topk_kd_stats Triton epilogue across all E exits
    #   - 1D V-parallel dw with E-inner loop over resident w_tile -> single shared
    #     dw_fp32 accumulation (-127 MB at E=3, -382 MB at E=7)
    #   - Single shared sparse dx gather & merged-exit sparse dw scatter
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "E_EXITS", "USE_TMA", "USE_IEEE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd},
    )
    @triton.jit
    def _multi_quad_rbf_kd_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        CE_LOSS_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_lse_e,
        stride_ce_e,
        inv_t,
        ignore_index,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + exit_i64 * stride_xe
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + exit_i64 * stride_qe
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )

        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        m_1 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_1 = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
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

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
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

            if IS_TEMP_ONE:
                m_blk = tl.max(logits, axis=1) * LOG2E
                m_new = tl.maximum(m_t, m_blk)
                alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
                p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits * LOG2E - m_new[:, None]))
                l_t = l_t * alpha_m + tl.sum(p, axis=1)
                m_t = m_new
            else:
                m_blk_t = tl.max(logits, axis=1) * inv_t_log2e
                m_new_t = tl.maximum(m_t, m_blk_t)
                alpha_t = tl.where(m_new_t == float("-inf"), 0.0, tl.exp2(m_t - m_new_t))
                p_t = tl.where(m_new_t[:, None] == float("-inf"), 0.0, tl.exp2(logits * inv_t_log2e - m_new_t[:, None]))
                l_t = l_t * alpha_t + tl.sum(p_t, axis=1)
                m_t = m_new_t

                if NEED_CE or HAS_ZLOSS:
                    m_blk_1 = tl.max(logits, axis=1) * LOG2E
                    m_new_1 = tl.maximum(m_1, m_blk_1)
                    alpha_1 = tl.where(m_new_1 == float("-inf"), 0.0, tl.exp2(m_1 - m_new_1))
                    p_1 = tl.where(m_new_1[:, None] == float("-inf"), 0.0, tl.exp2(logits * LOG2E - m_new_1[:, None]))
                    l_1 = l_1 * alpha_1 + tl.sum(p_1, axis=1)
                    m_1 = m_new_1

            w_ptrs += w_step

        lse2_t = m_t + tl.log2(l_t)
        tl.store(LSE2_T_ptr + exit_i64 * stride_lse_e + n_offs, lse2_t, mask=n_mask)

        if NEED_CE or HAS_ZLOSS:
            lse2_1 = lse2_t if IS_TEMP_ONE else (m_1 + tl.log2(l_1))

        if NEED_CE:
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
            target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            if HAS_QUAD:
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                target_logit = target_logit + c_det_v * tl.sum(
                    q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                )
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            ce_loss_i = tl.where(valid, lse2_1 * LN2 - target_logit, 0.0)
            tl.store(CE_LOSS_ptr + exit_i64 * stride_ce_e + n_offs, ce_loss_i, mask=n_mask)
            if not IS_TEMP_ONE:
                tl.store(
                    LSE2_1_ptr + exit_i64 * stride_lse_e + n_offs,
                    tl.where(valid, lse2_1, float("inf")),
                    mask=n_mask,
                )
        elif HAS_ZLOSS and not IS_TEMP_ONE:
            tl.store(LSE2_1_ptr + exit_i64 * stride_lse_e + n_offs, lse2_1, mask=n_mask)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "E_EXITS", "USE_TMA", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def _multi_quad_rbf_kd_online_fwd_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE2_T_ptr,
        CE_LOSS_ptr,
        EW_ptr,
        EW2_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ewe,
        stride_ewn,
        stride_ewd,
        stride_ew2e,
        stride_ew2n,
        stride_ew2d,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_lse_e,
        stride_ce_e,
        inv_t,
        ignore_index,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        """[Tier-A] 2D `(E, cdiv(N, BLOCK_N))` fused multi-exit online FWD+DX KD kernel."""
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + exit_i64 * stride_xe
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + exit_i64 * stride_qe
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        scale_log2e = LOG2E if IS_TEMP_ONE else (inv_t * LOG2E)
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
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

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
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

            m_blk = tl.max(logits, axis=1) * scale_log2e
            m_new = tl.maximum(m_t, m_blk)
            alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
            p_unnorm = tl.where(
                m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits * scale_log2e - m_new[:, None])
            )
            l_t = l_t * alpha_m + tl.sum(p_unnorm, axis=1)
            ew_acc = ew_acc * alpha_m[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc * alpha_m[:, None]
            if PROB_SCALE != 1.0:
                p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype)
            else:
                p_c = p_unnorm.to(w_tile.dtype)
            if USE_IEEE:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, input_precision="ieee", out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, out_dtype=tl.float32)
            m_t = m_new
            w_ptrs += w_step

        lse2_t = m_t + tl.log2(l_t)
        tl.store(LSE2_T_ptr + exit_i64 * stride_lse_e + n_offs, lse2_t, mask=n_mask)

        inv_scale_l = tl.where(l_t > 0.0, (1.0 / PROB_SCALE) / l_t, 0.0)
        ew_out = (ew_acc * inv_scale_l[:, None]).to(EW_ptr.dtype.element_ty)
        ew_ptrs = (
            EW_ptr
            + exit_i64 * stride_ewe
            + n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        if EVEN_D:
            tl.store(ew_ptrs, ew_out, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(ew_ptrs, ew_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if HAS_QUAD:
            ew2_out = (ew2_acc * inv_scale_l[:, None]).to(EW2_ptr.dtype.element_ty)
            ew2_ptrs = (
                EW2_ptr
                + exit_i64 * stride_ew2e
                + n_offs[:, None].to(tl.int64) * stride_ew2n
                + d_offs[None, :].to(tl.int64) * stride_ew2d
            )
            if EVEN_D:
                tl.store(ew2_ptrs, ew2_out, mask=n_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(ew2_ptrs, ew2_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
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
            target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
            if HAS_QUAD:
                w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                target_logit = target_logit + c_det_v * tl.sum(
                    q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                )
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            ce_loss_i = tl.where(valid, lse2_t * LN2 - target_logit, 0.0)
            tl.store(CE_LOSS_ptr + exit_i64 * stride_ce_e + n_offs, ce_loss_i, mask=n_mask)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "E_EXITS", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "SPLIT_V"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def _multi_quad_rbf_kd_online_fwd_dx_splitv_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        M_part_ptr,
        L_part_ptr,
        EW_part_ptr,
        EW2_part_ptr,
        TLOGIT_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        D,
        v_chunk,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_ms,
        stride_me,
        stride_ews,
        stride_ewe,
        stride_ewn,
        stride_ewd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_tle,
        inv_t,
        ignore_index,
        E_EXITS: tl.constexpr,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
    ):
        """[Tier-A] 3D `(E, cdiv(N, BLOCK_N), SPLIT_V)` Split-V multi-exit online FWD+DX kernel."""
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        exit_i64 = pid_e.to(tl.int64)
        s_i64 = pid_s.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        x_ptrs = (
            X_ptr
            + exit_i64 * stride_xe
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + exit_i64 * stride_qe
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_lo = pid_s * v_chunk
        v_hi = tl.minimum(V, v_lo + v_chunk)
        m_t = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_t = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        scale_log2e = LOG2E if IS_TEMP_ONE else (inv_t * LOG2E)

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
            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                logits = logits + b_tile[None, :]
            logits = tl.where(v_mask[None, :], logits, float("-inf"))

            m_blk = tl.max(logits, axis=1) * scale_log2e
            m_new = tl.maximum(m_t, m_blk)
            alpha_m = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_t - m_new))
            p_unnorm = tl.where(
                m_new[:, None] == float("-inf"), 0.0, tl.exp2(logits * scale_log2e - m_new[:, None])
            )
            l_t = l_t * alpha_m + tl.sum(p_unnorm, axis=1)
            ew_acc = ew_acc * alpha_m[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc * alpha_m[:, None]
            if PROB_SCALE != 1.0:
                p_c = (p_unnorm * PROB_SCALE).to(w_tile.dtype)
            else:
                p_c = p_unnorm.to(w_tile.dtype)
            if USE_IEEE:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, input_precision="ieee", out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                ew_acc = tl.dot(p_c, w_tile, acc=ew_acc, out_dtype=tl.float32)
                if HAS_QUAD:
                    ew2_acc = tl.dot(p_c, w2_tile, acc=ew2_acc, out_dtype=tl.float32)
            m_t = m_new

        inv_ps = 1.0 / PROB_SCALE
        part_ml_off = s_i64 * stride_ms + exit_i64 * stride_me + n_offs
        tl.store(M_part_ptr + part_ml_off, m_t, mask=n_mask)
        tl.store(L_part_ptr + part_ml_off, l_t, mask=n_mask)

        part_ew_base = (
            s_i64 * stride_ews
            + exit_i64 * stride_ewe
            + n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        if EVEN_D:
            tl.store(EW_part_ptr + part_ew_base, ew_acc * inv_ps, mask=n_mask[:, None], eviction_policy="evict_first")
            if HAS_QUAD:
                tl.store(EW2_part_ptr + part_ew_base, ew2_acc * inv_ps, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(EW_part_ptr + part_ew_base, ew_acc * inv_ps, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if HAS_QUAD:
                tl.store(EW2_part_ptr + part_ew_base, ew2_acc * inv_ps, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
            if pid_s == 0:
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
                target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
                if HAS_QUAD:
                    w2_target = (w_target.to(tl.float32) * w_target.to(tl.float32) - w2_mean[None, :]).to(w_target.dtype)
                    target_logit = target_logit + c_det_v * tl.sum(
                        q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1
                    )
                if HAS_BIAS:
                    b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                    target_logit = target_logit + b_target
                tl.store(TLOGIT_ptr + exit_i64 * stride_tle + n_offs, target_logit, mask=n_mask)

    @triton.jit
    def _multi_kd_online_fwd_dx_splitv_merge_kernel(
        M_part_ptr,
        L_part_ptr,
        EW_part_ptr,
        EW2_part_ptr,
        TLOGIT_ptr,
        T_ptr,
        LSE2_T_ptr,
        CE_LOSS_ptr,
        EW_ptr,
        EW2_ptr,
        N,
        V,
        D,
        stride_ms,
        stride_me,
        stride_ews,
        stride_ewe,
        stride_ewn,
        stride_ewd,
        stride_oute,
        stride_outn,
        stride_outd,
        stride_lse_e,
        stride_ce_e,
        stride_tle,
        ignore_index,
        SPLIT_V: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_QUAD: tl.constexpr,
    ):
        """[Tier-A] 2D `(E, cdiv(N, BLOCK_N))` deterministic Split-V merge for multi-exit KD."""
        LN2: tl.constexpr = 0.6931471805599453

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        m_max = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        for s in range(0, SPLIT_V):
            m_s = tl.load(
                M_part_ptr + s * stride_ms + exit_i64 * stride_me + n_offs,
                mask=n_mask,
                other=float("-inf"),
            )
            m_max = tl.maximum(m_max, m_s)

        l_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        ew_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        if HAS_QUAD:
            ew2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        end_offs = (
            exit_i64 * stride_ewe
            + n_offs[:, None].to(tl.int64) * stride_ewn
            + d_offs[None, :].to(tl.int64) * stride_ewd
        )
        for s in range(0, SPLIT_V):
            ml_off = s * stride_ms + exit_i64 * stride_me + n_offs
            m_s = tl.load(M_part_ptr + ml_off, mask=n_mask, other=float("-inf"))
            l_s = tl.load(L_part_ptr + ml_off, mask=n_mask, other=0.0)
            beta = tl.where((m_max == float("-inf")) | (m_s == float("-inf")), 0.0, tl.exp2(m_s - m_max))
            l_acc = l_acc + l_s * beta
            part_ptrs = s * stride_ews + end_offs
            if EVEN_D:
                ew_s = tl.load(EW_part_ptr + part_ptrs, mask=n_mask[:, None], other=0.0)
                if HAS_QUAD:
                    ew2_s = tl.load(EW2_part_ptr + part_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                ew_s = tl.load(EW_part_ptr + part_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                if HAS_QUAD:
                    ew2_s = tl.load(EW2_part_ptr + part_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            ew_acc = ew_acc + ew_s * beta[:, None]
            if HAS_QUAD:
                ew2_acc = ew2_acc + ew2_s * beta[:, None]

        lse2_t = tl.where(m_max == float("-inf"), float("-inf"), m_max + tl.log2(l_acc))
        tl.store(LSE2_T_ptr + exit_i64 * stride_lse_e + n_offs, lse2_t, mask=n_mask)

        inv_l = tl.where(l_acc > 0.0, 1.0 / l_acc, 0.0)
        out_ptrs = (
            exit_i64 * stride_oute
            + n_offs[:, None].to(tl.int64) * stride_outn
            + d_offs[None, :].to(tl.int64) * stride_outd
        )
        ew_out = (ew_acc * inv_l[:, None]).to(EW_ptr.dtype.element_ty)
        if EVEN_D:
            tl.store(EW_ptr + out_ptrs, ew_out, mask=n_mask[:, None], eviction_policy="evict_first")
            if HAS_QUAD:
                ew2_out = (ew2_acc * inv_l[:, None]).to(EW2_ptr.dtype.element_ty)
                tl.store(EW2_ptr + out_ptrs, ew2_out, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(EW_ptr + out_ptrs, ew_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if HAS_QUAD:
                ew2_out = (ew2_acc * inv_l[:, None]).to(EW2_ptr.dtype.element_ty)
                tl.store(EW2_ptr + out_ptrs, ew2_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if NEED_CE:
            t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
            valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
            tlogit = tl.load(TLOGIT_ptr + exit_i64 * stride_tle + n_offs, mask=n_mask, other=0.0)
            ce_loss_i = tl.where(valid, lse2_t * LN2 - tlogit, 0.0)
            tl.store(CE_LOSS_ptr + exit_i64 * stride_ce_e + n_offs, ce_loss_i, mask=n_mask)

    @triton.jit
    def _multi_gather_topk_logits_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        IDX_ptr,
        OUT_ptr,
        Q_ptr,
        W2Mean_ptr,
        N,
        V,
        K,
        D,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_in,
        stride_ik,
        stride_oe,
        stride_on,
        stride_ok,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Single shared [N, K] top-K gather across all E exits: gathers W[idx] (and
        # builds w2v / loads bias) ONCE per (n_block, k_tile) with spill-free tiling
        # (BLOCK_N=32, BLOCK_K<=16), then dots against each exit's x_tile/q_tile.
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        k_init = tl.arange(0, BLOCK_K)
        x_base_offs = n_offs[:, None].to(tl.int64) * stride_xn + d_offs[None, :].to(tl.int64) * stride_xd
        q_base_offs = n_offs[:, None].to(tl.int64) * stride_qn + d_offs[None, :].to(tl.int64) * stride_qd

        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + k_init
            k_mask = k_offs < K
            nk_mask = n_mask[:, None] & k_mask[None, :]

            idx_vals = tl.load(
                IDX_ptr
                + n_offs[:, None].to(tl.int64) * stride_in
                + k_offs[None, :].to(tl.int64) * stride_ik,
                mask=nk_mask,
                other=0,
            ).to(tl.int64)
            in_bounds = nk_mask & (idx_vals >= 0) & (idx_vals < V)
            safe_idx = tl.where(in_bounds, idx_vals, 0)

            w_ptrs = (
                W_ptr
                + safe_idx[:, :, None].to(tl.int64) * stride_wv
                + d_offs[None, None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                wv_raw = tl.load(w_ptrs, mask=in_bounds[:, :, None], other=0.0)
            else:
                wv_raw = tl.load(
                    w_ptrs,
                    mask=in_bounds[:, :, None] & d_mask[None, None, :],
                    other=0.0,
                )
            wv = wv_raw.to(tl.float32)

            if HAS_QUAD:
                w2v = (wv * wv - w2_mean[None, None, :]).to(wv_raw.dtype).to(tl.float32)
            if HAS_BIAS:
                b_vals = tl.load(B_ptr + safe_idx, mask=in_bounds, other=0.0).to(tl.float32)

            out_nk_offs = (
                n_offs[:, None].to(tl.int64) * stride_on
                + k_offs[None, :].to(tl.int64) * stride_ok
            )
            for exit_idx in range(0, E_EXITS):
                x_ptrs = X_ptr + exit_idx * stride_xe + x_base_offs
                if EVEN_D:
                    x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                else:
                    x_tile = tl.load(x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                dot_val = tl.sum(x_tile[:, None, :] * wv, axis=2)
                if HAS_QUAD:
                    q_ptrs = Q_ptr + exit_idx * stride_qe + q_base_offs
                    if EVEN_D:
                        q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    else:
                        q_tile = tl.load(q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    dot_val = dot_val + c_det_v * tl.sum(q_tile[:, None, :] * w2v, axis=2)
                if HAS_BIAS:
                    dot_val = dot_val + b_vals
                dot_val = tl.where(in_bounds, dot_val, 0.0)
                tl.store(OUT_ptr + exit_idx * stride_oe + out_nk_offs, dot_val, mask=nk_mask)

    @triton.jit
    def _fused_topk_kd_stats_kernel(
        S_TOPK_ptr,
        LSE2_T_ptr,
        TL_ptr,
        T_LOGZ_ptr,
        KL_OUT_ptr,
        A_KL_ptr,
        B_KL_ptr,
        N,
        K,
        stride_se,
        stride_sn,
        stride_sk,
        stride_le,
        stride_tln,
        stride_tlk,
        stride_kle,
        stride_be,
        stride_bn,
        stride_bk,
        inv_t,
        t2,
        skew_alpha,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_TAIL: tl.constexpr,
        HAS_TEACHER_LOGZ: tl.constexpr,
        KL_MODE: tl.constexpr,
    ):
        # 1-pass fused compute_topk_kd_stats epilogue over 2D grid (E, cdiv(N, BLOCK_N)).
        # Replaces ~50-65 eager PyTorch ops per exit (~150-450 ops for E=3..7).
        LN2: tl.constexpr = 0.6931471805599453
        EPS: tl.constexpr = 1e-7
        LOG_EPS: tl.constexpr = -16.11809565095832
        MAX_TAIL_GAMMA: tl.constexpr = 100.0

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_offs = tl.arange(0, BLOCK_K)
        n_mask = n_offs < N
        k_mask = k_offs < K
        nk_mask = n_mask[:, None] & k_mask[None, :]

        s_ptrs = (
            S_TOPK_ptr
            + exit_i64 * stride_se
            + n_offs[:, None].to(tl.int64) * stride_sn
            + k_offs[None, :].to(tl.int64) * stride_sk
        )
        s_raw = tl.load(s_ptrs, mask=nk_mask, other=0.0).to(tl.float32)
        lse_t = tl.load(LSE2_T_ptr + exit_i64 * stride_le + n_offs, mask=n_mask, other=0.0).to(tl.float32) * LN2
        tl_f = tl.load(
            TL_ptr
            + n_offs[:, None].to(tl.int64) * stride_tln
            + k_offs[None, :].to(tl.int64) * stride_tlk,
            mask=nk_mask,
            other=-1e9,
        ).to(tl.float32)

        s_topk_logp = s_raw * inv_t - lse_t[:, None]
        s_topk_probs = tl.where(nk_mask, tl.exp(s_topk_logp), 0.0)

        if USE_TAIL:
            if HAS_TEACHER_LOGZ:
                t_lz = tl.load(T_LOGZ_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
                t_logp_raw = tl_f * inv_t - t_lz[:, None]
                valid_k = nk_mask & (t_logp_raw > -1e3)
            else:
                t_logp_raw = tl_f
                valid_k = nk_mask & (tl_f > -1e3)
            t_probs_raw = tl.where(valid_k, tl.exp(t_logp_raw), 0.0)
            m_t_raw = tl.sum(t_probs_raw, axis=1)
            renorm = tl.maximum(m_t_raw, 1.0)
            t_probs = t_probs_raw / renorm[:, None]
            t_logp_eff = t_logp_raw - tl.log(renorm)[:, None]
            m_t = tl.minimum(m_t_raw, 1.0)
            tau_t = tl.maximum(1.0 - m_t, 0.0)
            valid_k_f = tl.where(valid_k, 1.0, 0.0)
            m_s = tl.sum(s_topk_probs * valid_k_f, axis=1)
            q_s_raw = 1.0 - m_s
            q_s = tl.maximum(q_s_raw, EPS)
            tail_active = (q_s_raw > EPS) & (tau_t > 0.0)
        else:
            tl_scaled = tl.where(nk_mask, tl_f * inv_t, float("-inf"))
            tl_max = tl.where(n_mask, tl.max(tl_scaled, axis=1), 0.0)
            tl_exp = tl.where(nk_mask, tl.exp(tl_scaled - tl_max[:, None]), 0.0)
            tl_lse = tl_max + tl.log(tl.maximum(tl.sum(tl_exp, axis=1), 1e-30))
            t_logp_eff = tl_scaled - tl_lse[:, None]
            t_probs = tl.where(nk_mask, tl.exp(t_logp_eff), 0.0)
            m_t = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            tau_t = tl.zeros([BLOCK_N], dtype=tl.float32)
            valid_k = nk_mask
            valid_k_f = tl.where(nk_mask, 1.0, 0.0)
            m_s = tl.zeros([BLOCK_N], dtype=tl.float32)
            q_s_raw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            q_s = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            tail_active = tau_t > 1.0

        if KL_MODE == 0:
            # forward KL
            kl_topk = tl.sum(tl.where(t_probs > 0.0, t_probs * (t_logp_eff - s_topk_logp), 0.0), axis=1)
            if USE_TAIL:
                q_cut = tl.maximum(tau_t / MAX_TAIL_GAMMA, EPS)
                q_s_log = tl.maximum(q_s, q_cut)
                kl_tail = tl.where(
                    tau_t > 0.0,
                    tau_t * (tl.log(tl.maximum(tau_t, EPS)) - tl.log(q_s_log))
                    + MAX_TAIL_GAMMA * tl.maximum(q_cut - q_s, 0.0),
                    0.0,
                )
                kl_out = (kl_topk + kl_tail) * t2
                gamma = tl.where(tail_active, tl.minimum(tau_t / q_s, MAX_TAIL_GAMMA), 0.0)
                a_out = m_t - gamma * m_s
                b_out = gamma[:, None] * s_topk_probs * valid_k_f - t_probs
            else:
                kl_out = kl_topk * t2
                a_out = m_t
                b_out = -t_probs
        elif KL_MODE == 1:
            # skew KL
            lam = skew_alpha
            one_m_lam = 1.0 - lam
            mix_topk = tl.maximum(lam * t_probs + one_m_lam * s_topk_probs, EPS)
            kl_topk = tl.sum(tl.where(t_probs > 0.0, t_probs * (t_logp_eff - tl.log(mix_topk)), 0.0), axis=1)
            w_k = (one_m_lam * t_probs * s_topk_probs) / mix_topk
            if USE_TAIL:
                mix_tail_raw = lam * tau_t + one_m_lam * q_s
                mix_tail = tl.maximum(mix_tail_raw, EPS)
                m_cut = tl.maximum((one_m_lam * tau_t) / MAX_TAIL_GAMMA, EPS)
                mix_tail_log = tl.maximum(mix_tail, m_cut)
                kl_tail = tl.where(
                    tau_t > 0.0,
                    tau_t * (tl.log(tl.maximum(tau_t, EPS)) - tl.log(mix_tail_log))
                    + (MAX_TAIL_GAMMA / one_m_lam) * tl.maximum(m_cut - mix_tail, 0.0),
                    0.0,
                )
                kl_out = (kl_topk + kl_tail) * t2
                mix_tail_active = tail_active & (mix_tail_raw > EPS)
                gamma = tl.where(
                    mix_tail_active,
                    tl.minimum((one_m_lam * tau_t) / mix_tail, MAX_TAIL_GAMMA),
                    0.0,
                )
                a_out = tl.sum(w_k, axis=1) - gamma * m_s
                b_out = gamma[:, None] * s_topk_probs * valid_k_f - w_k
            else:
                kl_out = kl_topk * t2
                a_out = tl.sum(w_k, axis=1)
                b_out = -w_k
        elif KL_MODE == 2:
            # reverse KL
            t_logp_safe = tl.maximum(t_logp_eff, LOG_EPS)
            if USE_TAIL:
                q_pos = valid_k & (s_topk_probs > 0.0)
                kl_topk = tl.sum(tl.where(q_pos, s_topk_probs * (s_topk_logp - t_logp_safe), 0.0), axis=1)
                log_tau_safe = tl.log(tl.maximum(tau_t, EPS))
                tail_q_active = q_s_raw > EPS
                log_q_s = tl.log(q_s)
                kl_tail = tl.where(tail_q_active, q_s * (log_q_s - log_tau_safe), 0.0)
                kl_out = (kl_topk + kl_tail) * t2
                g_k_q_k = tl.where(q_pos, s_topk_probs * (s_topk_logp - t_logp_safe + 1.0), 0.0)
                g_s = tl.where(tail_q_active, (log_q_s - log_tau_safe) + 1.0, 0.0)
                a_out = g_s * m_s - tl.sum(g_k_q_k, axis=1)
                b_out = g_k_q_k - g_s[:, None] * s_topk_probs * valid_k_f
            else:
                s_scaled = tl.where(nk_mask, s_raw * inv_t, float("-inf"))
                s_max = tl.where(n_mask, tl.max(s_scaled, axis=1), 0.0)
                s_exp = tl.where(nk_mask, tl.exp(s_scaled - s_max[:, None]), 0.0)
                s_lse = s_max + tl.log(tl.maximum(tl.sum(s_exp, axis=1), 1e-30))
                s_logp_renorm = s_scaled - s_lse[:, None]
                q_renorm = tl.where(nk_mask, tl.exp(s_logp_renorm), 0.0)
                q_pos = nk_mask & (q_renorm > 0.0)
                diff_k = s_logp_renorm - t_logp_safe
                d_rev = tl.sum(tl.where(q_pos, q_renorm * diff_k, 0.0), axis=1)
                kl_out = d_rev * t2
                a_out = tl.zeros([BLOCK_N], dtype=tl.float32)
                b_out = tl.where(q_pos, q_renorm * (diff_k - d_rev[:, None]), 0.0)
        elif KL_MODE == 4:
            # topk_forward: renormalized top-K forward KL (lse_t unused; a_out = 0, b_out = q_renorm - p_renorm)
            t_scaled = tl.where(nk_mask, tl_f * inv_t, float("-inf"))
            t_max = tl.where(n_mask, tl.max(t_scaled, axis=1), 0.0)
            t_exp = tl.where(nk_mask, tl.exp(t_scaled - t_max[:, None]), 0.0)
            t_lse = t_max + tl.log(tl.maximum(tl.sum(t_exp, axis=1), 1e-30))
            t_logp_ren = t_scaled - t_lse[:, None]
            p_ren = tl.where(nk_mask, tl.exp(t_logp_ren), 0.0)

            s_scaled = tl.where(nk_mask, s_raw * inv_t, float("-inf"))
            s_max = tl.where(n_mask, tl.max(s_scaled, axis=1), 0.0)
            s_exp = tl.where(nk_mask, tl.exp(s_scaled - s_max[:, None]), 0.0)
            s_lse = s_max + tl.log(tl.maximum(tl.sum(s_exp, axis=1), 1e-30))
            s_logp_ren = s_scaled - s_lse[:, None]
            q_ren = tl.where(nk_mask, tl.exp(s_logp_ren), 0.0)

            kl_out = tl.sum(tl.where(p_ren > 0.0, p_ren * (t_logp_ren - s_logp_ren), 0.0), axis=1) * t2
            a_out = tl.zeros([BLOCK_N], dtype=tl.float32)
            b_out = tl.where(nk_mask, q_ren - p_ren, 0.0)
        else:
            # jsd (KL_MODE == 3)
            if USE_TAIL:
                q_pos = valid_k & (s_topk_probs > 0.0)
                m_k = tl.maximum(0.5 * (t_probs + s_topk_probs), 1e-20)
                log_m_k = tl.log(m_k)
                kl_p_m_topk = tl.sum(tl.where(t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), 0.0), axis=1)
                kl_q_m_topk = tl.sum(tl.where(q_pos, s_topk_probs * (s_topk_logp - log_m_k), 0.0), axis=1)
                tail_q_active = q_s_raw > EPS
                m_tail = tl.maximum(0.5 * (tau_t + q_s), 0.5 * EPS)
                log_m_tail = tl.log(m_tail)
                kl_p_m_tail = tl.where(
                    tau_t > 0.0,
                    tau_t * (tl.log(tl.maximum(tau_t, EPS)) - log_m_tail),
                    0.0,
                )
                log_q_s = tl.log(q_s)
                kl_q_m_tail = tl.where(tail_q_active, q_s * (log_q_s - log_m_tail), 0.0)
                kl_out = 0.5 * (kl_p_m_topk + kl_q_m_topk + kl_p_m_tail + kl_q_m_tail) * t2
                g_k_q_k = tl.where(q_pos, 0.5 * s_topk_probs * (s_topk_logp - log_m_k), 0.0)
                g_s = tl.where(tail_q_active, 0.5 * (log_q_s - log_m_tail), 0.0)
                a_out = g_s * m_s - tl.sum(g_k_q_k, axis=1)
                b_out = g_k_q_k - g_s[:, None] * s_topk_probs * valid_k_f
            else:
                s_scaled = tl.where(nk_mask, s_raw * inv_t, float("-inf"))
                s_max = tl.where(n_mask, tl.max(s_scaled, axis=1), 0.0)
                s_exp = tl.where(nk_mask, tl.exp(s_scaled - s_max[:, None]), 0.0)
                s_lse = s_max + tl.log(tl.maximum(tl.sum(s_exp, axis=1), 1e-30))
                s_logp_renorm = s_scaled - s_lse[:, None]
                q_renorm = tl.where(nk_mask, tl.exp(s_logp_renorm), 0.0)
                q_pos = nk_mask & (q_renorm > 0.0)
                m_k = tl.maximum(0.5 * (t_probs + q_renorm), 1e-20)
                log_m_k = tl.log(m_k)
                kl_p_m = tl.sum(tl.where(t_probs > 0.0, t_probs * (t_logp_eff - log_m_k), 0.0), axis=1)
                kl_q_m = tl.sum(tl.where(q_pos, q_renorm * (s_logp_renorm - log_m_k), 0.0), axis=1)
                kl_out = 0.5 * (kl_p_m + kl_q_m) * t2
                a_out = tl.zeros([BLOCK_N], dtype=tl.float32)
                b_out = tl.where(q_pos, 0.5 * q_renorm * ((s_logp_renorm - log_m_k) - kl_q_m[:, None]), 0.0)

        tl.store(KL_OUT_ptr + exit_i64 * stride_kle + n_offs, kl_out, mask=n_mask)
        tl.store(A_KL_ptr + exit_i64 * stride_kle + n_offs, a_out, mask=n_mask)
        b_ptrs = (
            B_KL_ptr
            + exit_i64 * stride_be
            + n_offs[:, None].to(tl.int64) * stride_bn
            + k_offs[None, :].to(tl.int64) * stride_bk
        )
        tl.store(b_ptrs, b_out, mask=nk_mask)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "E_EXITS", "USE_TMA", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DQ"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def cutlass_multi_quad_rbf_kd_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        REL_A_KL_ptr,
        REL_A_1_ptr,
        W2Mean_ptr,
        MAX_S_ptr,
        DX_ptr,
        DQ_ptr,
        Q_ptr,
        N,
        V,
        D,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dxe,
        stride_dxn,
        stride_dxd,
        stride_dqe,
        stride_dqn,
        stride_dqd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_lse_e,
        inv_t,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        USE_TMA: tl.constexpr = False,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        exit_i64 = pid_e.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        max_s = tl.load(MAX_S_ptr)
        x_ptrs = (
            X_ptr
            + exit_i64 * stride_xe
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        if EVEN_D:
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_ptrs = (
                Q_ptr
                + exit_i64 * stride_qe
                + n_offs[:, None].to(tl.int64) * stride_qn
                + d_offs[None, :].to(tl.int64) * stride_qd
            )
            if EVEN_D:
                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            else:
                q_tile = tl.load(
                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
                )
            if NEEDS_DQ:
                dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        lse2_t = tl.load(LSE2_T_ptr + exit_i64 * stride_lse_e + n_offs, mask=n_mask, other=float("inf"))
        rel_a_kl = tl.load(REL_A_KL_ptr + exit_i64 * stride_lse_e + n_offs, mask=n_mask, other=0.0)
        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
            rel_a_1 = tl.load(REL_A_1_ptr + exit_i64 * stride_lse_e + n_offs, mask=n_mask, other=0.0)
            lse2_1 = tl.load(LSE2_1_ptr + exit_i64 * stride_lse_e + n_offs, mask=n_mask, other=float("inf"))

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            w_desc = tl.make_tensor_descriptor(W_ptr, [V, D], [stride_wv, 1], [BLOCK_V, D_PAD])

        for v_start in range(0, V, BLOCK_V):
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

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)
                if USE_IEEE:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                else:
                    quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
                    logits = tl.dot(x_tile, tl.trans(w_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
            else:
                if USE_IEEE:
                    logits = tl.dot(x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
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

            if IS_TEMP_ONE:
                p_t = tl.exp2(logits * LOG2E - lse2_t[:, None])
                coeff = rel_a_kl[:, None] * p_t
            else:
                p_t = tl.exp2(logits * inv_t_log2e - lse2_t[:, None])
                coeff = rel_a_kl[:, None] * p_t
                if NEED_CE or HAS_ZLOSS:
                    p_1 = tl.exp2(logits * LOG2E - lse2_1[:, None])
                    coeff = coeff + rel_a_1[:, None] * p_1

            if PROB_SCALE != 1.0:
                coeff_cast = (coeff * PROB_SCALE).to(x_tile.dtype)
            else:
                coeff_cast = coeff.to(x_tile.dtype)

            if USE_IEEE:
                dx_acc = tl.dot(coeff_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                dx_acc = tl.dot(coeff_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)
            if HAS_QUAD and NEEDS_DQ:
                if USE_IEEE:
                    dq_acc = tl.dot(coeff_cast, w2_tile, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dq_acc = tl.dot(coeff_cast, w2_tile, acc=dq_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        if PROB_SCALE != 1.0:
            dx_out = dx_acc * ((1.0 / PROB_SCALE) * max_s)
        else:
            dx_out = dx_acc * max_s

        dx_ptrs = (
            DX_ptr
            + exit_i64 * stride_dxe
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        if EVEN_D:
            tl.store(dx_ptrs, dx_out, mask=n_mask[:, None], eviction_policy="evict_first")
        else:
            tl.store(dx_ptrs, dx_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

        if HAS_QUAD and NEEDS_DQ:
            if PROB_SCALE != 1.0:
                dq_out = dq_acc * ((1.0 / PROB_SCALE) * max_s)
            else:
                dq_out = dq_acc * max_s
            dq_ptrs = (
                DQ_ptr
                + exit_i64 * stride_dqe
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                tl.store(dq_ptrs, dq_out, mask=n_mask[:, None], eviction_policy="evict_first")
            else:
                tl.store(dq_ptrs, dq_out, mask=n_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")

    _multi_quad_rbf_kd_dx_kernel = cutlass_multi_quad_rbf_kd_dx_kernel

    @triton.autotune(
        configs=_KD_DW_CONFIGS,
        key=["V", "D_PAD", "E_EXITS", "USE_TMA", "PERSISTENT", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DW", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_kd_dw},
        reset_to_zero=["CTR_ptr"],
    )
    @triton.jit
    def cutlass_multi_quad_rbf_kd_dw_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_T_ptr,
        LSE2_1_ptr,
        REL_A_KL_ptr,
        REL_A_1_ptr,
        MAX_S_ptr,
        DW_ptr,
        DB_ptr,
        Q_ptr,
        W2Mean_ptr,
        COLSUM_ptr,
        N,
        V,
        D,
        c_det,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_lse_e,
        inv_t,
        CTR_ptr,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_QUAD: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        FUSE_DW2: tl.constexpr,
        USE_TMA: tl.constexpr = False,
        PERSISTENT: tl.constexpr = False,
    ):
        # V-parallel multi-exit KD dw kernel: keeps w_tile/w2_tile resident in registers
        # and loops over E exits into ONE shared dw_acc/dw2_acc/db_acc -> single shared
        # dw_fp32 buffer across all exits (-127 MB at E=3, -382 MB at E=7).
        # Optional dynamic persistent work-stealing via `CTR_ptr` (`reset_to_zero`).
        LOG2E: tl.constexpr = 1.4426950408889634

        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D
        max_s = tl.load(MAX_S_ptr)
        if HAS_QUAD:
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if FUSE_DW2:
                colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        n_x_offs = n_init[:, None].to(tl.int64) * stride_xn + d_offs[None, :].to(tl.int64) * stride_xd
        n_q_offs = n_init[:, None].to(tl.int64) * stride_qn + d_offs[None, :].to(tl.int64) * stride_qd
        x_step = BLOCK_N * stride_xn
        q_step = BLOCK_N * stride_qn
        inv_t_log2e = inv_t * LOG2E
        if USE_TMA:
            x_desc = tl.make_tensor_descriptor(
                X_ptr, [E_EXITS, N, D], [stride_xe, stride_xn, 1], [1, BLOCK_N, D_PAD]
            )
            if HAS_QUAD:
                q_desc = tl.make_tensor_descriptor(
                    Q_ptr, [E_EXITS, N, D], [stride_qe, stride_qn, 1], [1, BLOCK_N, D_PAD]
                )

        num_v_tiles = tl.cdiv(V, BLOCK_V)
        if PERSISTENT:
            pid_v = tl.atomic_add(CTR_ptr, 1).to(tl.int32)
        else:
            pid_v = tl.program_id(0).to(tl.int32)
        keep_running = pid_v < num_v_tiles

        while keep_running:
            v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V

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
            if HAS_BIAS:
                b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )

            if HAS_QUAD:
                w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

            dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
            db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)
            if HAS_QUAD and FUSE_DW2:
                dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)

            x_exit_ptr = X_ptr
            q_exit_ptr = Q_ptr
            lse_t_exit_ptr = LSE2_T_ptr
            lse_1_exit_ptr = LSE2_1_ptr
            rel_kl_exit_ptr = REL_A_KL_ptr
            rel_1_exit_ptr = REL_A_1_ptr

            for exit_idx in range(0, E_EXITS):
                x_ptrs = x_exit_ptr + n_x_offs
                q_ptrs = q_exit_ptr + n_q_offs

                for n_start in range(0, N, BLOCK_N):
                    n_offs = n_start + n_init
                    if USE_TMA:
                        if EVEN_N:
                            lse2_t = tl.load(lse_t_exit_ptr + n_offs, eviction_policy="evict_last")
                            rel_a_kl = tl.load(rel_kl_exit_ptr + n_offs, eviction_policy="evict_last")
                            if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                                rel_a_1 = tl.load(rel_1_exit_ptr + n_offs, eviction_policy="evict_last")
                                lse2_1 = tl.load(lse_1_exit_ptr + n_offs, eviction_policy="evict_last")
                        else:
                            n_mask = n_offs < N
                            lse2_t = tl.load(
                                lse_t_exit_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                            )
                            rel_a_kl = tl.load(
                                rel_kl_exit_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                            )
                            if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                                rel_a_1 = tl.load(
                                    rel_1_exit_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                                )
                                lse2_1 = tl.load(
                                    lse_1_exit_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                                )
                        x_tile = tl.reshape(x_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                        if HAS_QUAD:
                            q_tile = tl.reshape(q_desc.load([exit_idx, n_start, 0]), [BLOCK_N, D_PAD])
                    elif EVEN_N and EVEN_D:
                        lse2_t = tl.load(lse_t_exit_ptr + n_offs, eviction_policy="evict_last")
                        rel_a_kl = tl.load(rel_kl_exit_ptr + n_offs, eviction_policy="evict_last")
                        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                            rel_a_1 = tl.load(rel_1_exit_ptr + n_offs, eviction_policy="evict_last")
                            lse2_1 = tl.load(lse_1_exit_ptr + n_offs, eviction_policy="evict_last")
                        x_tile = tl.load(x_ptrs, eviction_policy="evict_last")
                        if HAS_QUAD:
                            q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
                    else:
                        n_mask = n_offs < N
                        lse2_t = tl.load(
                            lse_t_exit_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                        )
                        rel_a_kl = tl.load(
                            rel_kl_exit_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                        )
                        if (NEED_CE or HAS_ZLOSS) and not IS_TEMP_ONE:
                            rel_a_1 = tl.load(
                                rel_1_exit_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                            )
                            lse2_1 = tl.load(
                                lse_1_exit_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                            )
                        if EVEN_D:
                            x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                        else:
                            x_tile = tl.load(
                                x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                            )
                        if HAS_QUAD:
                            if EVEN_D:
                                q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                            else:
                                q_tile = tl.load(
                                    q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                                )

                    if HAS_QUAD:
                        if USE_IEEE:
                            quad_logits = tl.dot(w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
                            logits = tl.dot(w_tile, tl.trans(x_tile), acc=quad_logits * c_det_v, input_precision="ieee", out_dtype=tl.float32)
                        else:
                            quad_logits = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
                            logits = tl.dot(w_tile, tl.trans(x_tile), acc=quad_logits * c_det_v, out_dtype=tl.float32)
                    else:
                        if USE_IEEE:
                            logits = tl.dot(w_tile, tl.trans(x_tile), input_precision="ieee", out_dtype=tl.float32)
                        else:
                            logits = tl.dot(w_tile, tl.trans(x_tile), out_dtype=tl.float32)
                    if HAS_BIAS:
                        logits = logits + b_tile[:, None]

                    if IS_TEMP_ONE:
                        p_t = tl.exp2(logits * LOG2E - lse2_t[None, :])
                        coeff = rel_a_kl[None, :] * p_t
                    else:
                        p_t = tl.exp2(logits * inv_t_log2e - lse2_t[None, :])
                        coeff = rel_a_kl[None, :] * p_t
                        if NEED_CE or HAS_ZLOSS:
                            p_1 = tl.exp2(logits * LOG2E - lse2_1[None, :])
                            coeff = coeff + rel_a_1[None, :] * p_1

                    if NEEDS_DB:
                        db_acc += tl.sum(coeff, axis=1)
                    if NEEDS_DW or (HAS_QUAD and FUSE_DW2):
                        if PROB_SCALE != 1.0:
                            coeff_cast = (coeff * PROB_SCALE).to(w_tile.dtype)
                        else:
                            coeff_cast = coeff.to(w_tile.dtype)

                        if NEEDS_DW:
                            if USE_IEEE:
                                dw_acc = tl.dot(coeff_cast, x_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                            else:
                                dw_acc = tl.dot(coeff_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)
                        if HAS_QUAD and FUSE_DW2:
                            if USE_IEEE:
                                dw2_acc = tl.dot(coeff_cast, q_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32)
                            else:
                                dw2_acc = tl.dot(coeff_cast, q_tile, acc=dw2_acc, out_dtype=tl.float32)

                    x_ptrs += x_step
                    if HAS_QUAD:
                        q_ptrs += q_step

                x_exit_ptr += stride_xe
                q_exit_ptr += stride_qe
                lse_t_exit_ptr += stride_lse_e
                lse_1_exit_ptr += stride_lse_e
                rel_kl_exit_ptr += stride_lse_e
                rel_1_exit_ptr += stride_lse_e

            if HAS_QUAD and FUSE_DW2:
                if PROB_SCALE != 1.0:
                    g_w2_dense = c_det_v * dw2_acc * ((1.0 / PROB_SCALE) * max_s)
                    dw_dense = dw_acc * ((1.0 / PROB_SCALE) * max_s)
                else:
                    g_w2_dense = c_det_v * dw2_acc * max_s
                    dw_dense = dw_acc * max_s
                w_f = w_tile.to(tl.float32)
                dw_out = dw_dense + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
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
                if PROB_SCALE != 1.0:
                    dw_out = dw_acc * ((1.0 / PROB_SCALE) * max_s)
                else:
                    dw_out = dw_acc * max_s
                dw_ptrs = (
                    DW_ptr
                    + v_offs[:, None].to(tl.int64) * stride_dwv
                    + d_offs[None, :].to(tl.int64) * stride_dwd
                )
                if EVEN_D:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None], eviction_policy="evict_first")
                else:
                    tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :], eviction_policy="evict_first")
            if NEEDS_DB:
                tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask, eviction_policy="evict_first")

            if PERSISTENT:
                pid_v = tl.atomic_add(CTR_ptr, 1).to(tl.int32)
                keep_running = pid_v < num_v_tiles
            else:
                keep_running = pid_v < 0

    _multi_quad_rbf_kd_dw_kernel = cutlass_multi_quad_rbf_kd_dw_kernel

    @triton.jit
    def _multi_sparse_kd_dx_gather_kernel(
        W_ptr,
        W2Mean_ptr,
        IDX_ptr,
        B_KL_ptr,
        T_ptr,
        A_CE_ptr,
        DX_ptr,
        DQ_ptr,
        N,
        V,
        K,
        D,
        stride_wv,
        stride_wd,
        stride_in,
        stride_ik,
        stride_be,
        stride_bn,
        stride_bk,
        stride_ace_e,
        stride_dxe,
        stride_dxn,
        stride_dxd,
        stride_dqe,
        stride_dqn,
        stride_dqd,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEED_KL: tl.constexpr,
        NEED_CE: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        WANT_DQ: tl.constexpr,
    ):
        # Single shared W[idx]/W[t] gather across all E exits for sparse dx/dq_pre.
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        if WANT_DQ:
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dx_base_offs = n_offs[:, None].to(tl.int64) * stride_dxn + d_offs[None, :].to(tl.int64) * stride_dxd
        dq_base_offs = n_offs[:, None].to(tl.int64) * stride_dqn + d_offs[None, :].to(tl.int64) * stride_dqd

        if NEED_KL:
            for k in range(0, K):
                idx_k = tl.load(
                    IDX_ptr + n_offs.to(tl.int64) * stride_in + k * stride_ik,
                    mask=n_mask,
                    other=0,
                ).to(tl.int64)
                idx_ok = n_mask & (idx_k >= 0) & (idx_k < V)
                w_ptrs = (
                    W_ptr
                    + idx_k[:, None] * stride_wv
                    + d_offs[None, :].to(tl.int64) * stride_wd
                )
                if EVEN_D:
                    w_raw = tl.load(w_ptrs, mask=idx_ok[:, None], other=0.0)
                else:
                    w_raw = tl.load(w_ptrs, mask=idx_ok[:, None] & d_mask[None, :], other=0.0)
                w_f = w_raw.to(tl.float32)
                if WANT_DQ:
                    w2_f = (w_f * w_f - w2_mean[None, :]).to(w_raw.dtype).to(tl.float32)

                for exit_idx in range(0, E_EXITS):
                    b_val = tl.load(
                        B_KL_ptr
                        + exit_idx * stride_be
                        + n_offs.to(tl.int64) * stride_bn
                        + k * stride_bk,
                        mask=idx_ok,
                        other=0.0,
                    )
                    if NEEDS_DX:
                        dx_ptrs = DX_ptr + exit_idx * stride_dxe + dx_base_offs
                        if EVEN_D:
                            dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None], other=0.0)
                            tl.store(dx_ptrs, dx_cur + b_val[:, None] * w_f, mask=n_mask[:, None])
                        else:
                            dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                            tl.store(dx_ptrs, dx_cur + b_val[:, None] * w_f, mask=n_mask[:, None] & d_mask[None, :])
                    if WANT_DQ:
                        dq_ptrs = DQ_ptr + exit_idx * stride_dqe + dq_base_offs
                        if EVEN_D:
                            dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None], other=0.0)
                            tl.store(dq_ptrs, dq_cur + b_val[:, None] * w2_f, mask=n_mask[:, None])
                        else:
                            dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                            tl.store(dq_ptrs, dq_cur + b_val[:, None] * w2_f, mask=n_mask[:, None] & d_mask[None, :])

        if NEED_CE:
            t_idx = tl.load(T_ptr + n_offs, mask=n_mask, other=0).to(tl.int64)
            wt_ptrs = (
                W_ptr
                + t_idx[:, None] * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            if EVEN_D:
                wt_raw = tl.load(wt_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                wt_raw = tl.load(wt_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            wt_f = wt_raw.to(tl.float32)
            if WANT_DQ:
                w2t_f = (wt_f * wt_f - w2_mean[None, :]).to(wt_raw.dtype).to(tl.float32)

            for exit_idx in range(0, E_EXITS):
                a_ce = tl.load(
                    A_CE_ptr + exit_idx * stride_ace_e + n_offs,
                    mask=n_mask,
                    other=0.0,
                )
                if NEEDS_DX:
                    dx_ptrs = DX_ptr + exit_idx * stride_dxe + dx_base_offs
                    if EVEN_D:
                        dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None], other=0.0)
                        tl.store(dx_ptrs, dx_cur - a_ce[:, None] * wt_f, mask=n_mask[:, None])
                    else:
                        dx_cur = tl.load(dx_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                        tl.store(dx_ptrs, dx_cur - a_ce[:, None] * wt_f, mask=n_mask[:, None] & d_mask[None, :])
                if WANT_DQ:
                    dq_ptrs = DQ_ptr + exit_idx * stride_dqe + dq_base_offs
                    if EVEN_D:
                        dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None], other=0.0)
                        tl.store(dq_ptrs, dq_cur - a_ce[:, None] * w2t_f, mask=n_mask[:, None])
                    else:
                        dq_cur = tl.load(dq_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
                        tl.store(dq_ptrs, dq_cur - a_ce[:, None] * w2t_f, mask=n_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _multi_sparse_kd_dw_scatter_kernel(
        X_ptr,
        Q_ptr,
        W_ptr,
        IDX_ptr,
        B_KL_ptr,
        T_ptr,
        A_CE_ptr,
        DW_ptr,
        DB_ptr,
        c_det,
        K,
        D,
        stride_xe,
        stride_xn,
        stride_xd,
        stride_qe,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_in,
        stride_ik,
        stride_be,
        stride_bn,
        stride_bk,
        stride_ace_e,
        stride_dwv,
        stride_dwd,
        E_EXITS: tl.constexpr,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        NEED_KL: tl.constexpr,
        NEED_CE: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        DO_FUSE: tl.constexpr,
    ):
        # Single merged-exit sparse scatter into the single shared dw_fp32/db_fp32:
        # sums all E exits' contributions in registers before issuing ONE atomic_add
        # per (n, k) and per CE target (cuts atomic traffic and W[v] loads E-fold).
        pid_n = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D
        zero_f = tl.sum(tl.zeros([1], dtype=tl.float32))

        if NEEDS_DW and DO_FUSE:
            c_det_v = tl.load(c_det).to(tl.float32)

        x_row_base = X_ptr + pid_n * stride_xn + d_offs.to(tl.int64) * stride_xd
        q_row_base = Q_ptr + pid_n * stride_qn + d_offs.to(tl.int64) * stride_qd

        if NEED_KL:
            for k in range(0, K):
                val_x = tl.zeros([D_PAD], dtype=tl.float32)
                val_q = tl.zeros([D_PAD], dtype=tl.float32)
                val_b = zero_f
                any_nz = zero_f
                x_e_ptr = x_row_base
                q_e_ptr = q_row_base
                b_e_ptr = B_KL_ptr + pid_n * stride_bn + k * stride_bk
                for exit_idx in range(0, E_EXITS):
                    b_val = tl.load(b_e_ptr)
                    val_b = val_b + b_val
                    any_nz = tl.maximum(any_nz, tl.abs(b_val))
                    if b_val != 0.0:
                        if NEEDS_DW:
                            if EVEN_D:
                                x_row = tl.load(x_e_ptr).to(tl.float32)
                            else:
                                x_row = tl.load(x_e_ptr, mask=d_mask, other=0.0).to(tl.float32)
                            val_x = val_x + b_val * x_row
                            if DO_FUSE:
                                if EVEN_D:
                                    q_row = tl.load(q_e_ptr).to(tl.float32)
                                else:
                                    q_row = tl.load(q_e_ptr, mask=d_mask, other=0.0).to(tl.float32)
                                val_q = val_q + b_val * q_row
                    x_e_ptr += stride_xe
                    q_e_ptr += stride_qe
                    b_e_ptr += stride_be
                if any_nz > 0.0:
                    v_idx = tl.load(IDX_ptr + pid_n * stride_in + k * stride_ik).to(tl.int64)
                    if NEEDS_DW:
                        if DO_FUSE:
                            w_ptrs = W_ptr + v_idx * stride_wv + d_offs.to(tl.int64) * stride_wd
                            if EVEN_D:
                                w_row = tl.load(w_ptrs).to(tl.float32)
                            else:
                                w_row = tl.load(w_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                            dw_upd = val_x + 2.0 * c_det_v * w_row * val_q
                        else:
                            dw_upd = val_x
                        dw_ptrs = DW_ptr + v_idx * stride_dwv + d_offs.to(tl.int64) * stride_dwd
                        if EVEN_D:
                            tl.atomic_add(dw_ptrs, dw_upd)
                        else:
                            tl.atomic_add(dw_ptrs, dw_upd, mask=d_mask)
                    if NEEDS_DB:
                        if val_b != 0.0:
                            tl.atomic_add(DB_ptr + v_idx, val_b)

        if NEED_CE:
            ce_x = tl.zeros([D_PAD], dtype=tl.float32)
            ce_q = tl.zeros([D_PAD], dtype=tl.float32)
            ce_b = zero_f
            ce_nz = zero_f
            x_e_ptr = x_row_base
            q_e_ptr = q_row_base
            ace_e_ptr = A_CE_ptr + pid_n
            for exit_idx in range(0, E_EXITS):
                a_ce = tl.load(ace_e_ptr)
                ce_b = ce_b + a_ce
                ce_nz = tl.maximum(ce_nz, tl.abs(a_ce))
                if a_ce != 0.0:
                    if NEEDS_DW:
                        if EVEN_D:
                            x_row = tl.load(x_e_ptr).to(tl.float32)
                        else:
                            x_row = tl.load(x_e_ptr, mask=d_mask, other=0.0).to(tl.float32)
                        ce_x = ce_x + a_ce * x_row
                        if DO_FUSE:
                            if EVEN_D:
                                q_row = tl.load(q_e_ptr).to(tl.float32)
                            else:
                                q_row = tl.load(q_e_ptr, mask=d_mask, other=0.0).to(tl.float32)
                            ce_q = ce_q + a_ce * q_row
                x_e_ptr += stride_xe
                q_e_ptr += stride_qe
                ace_e_ptr += stride_ace_e
            if ce_nz > 0.0:
                t_idx = tl.load(T_ptr + pid_n).to(tl.int64)
                if NEEDS_DW:
                    if DO_FUSE:
                        wt_ptrs = W_ptr + t_idx * stride_wv + d_offs.to(tl.int64) * stride_wd
                        if EVEN_D:
                            wt_row = tl.load(wt_ptrs).to(tl.float32)
                        else:
                            wt_row = tl.load(wt_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                        ce_upd = -(ce_x + 2.0 * c_det_v * wt_row * ce_q)
                    else:
                        ce_upd = -ce_x
                    dw_ptrs = DW_ptr + t_idx * stride_dwv + d_offs.to(tl.int64) * stride_dwd
                    if EVEN_D:
                        tl.atomic_add(dw_ptrs, ce_upd)
                    else:
                        tl.atomic_add(dw_ptrs, ce_upd, mask=d_mask)
                if NEEDS_DB:
                    if ce_b != 0.0:
                        tl.atomic_add(DB_ptr + t_idx, -ce_b)


def _quad_dw2_fuse_enabled(
    has_quad: bool,
    needs_dw: bool,
    w_dtype: Optional[torch.dtype] = None,
    mm_dtype: Optional[torch.dtype] = None,
) -> bool:
    """Whether the fused DW2 chain rule must run for the quad-RBF dW gradient.

    The fused formula `dw = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum` is the exact
    straight-through gradient of the cast forward for EVERY (w_dtype, mm_dtype) pair:
    the kernel streams the same cast `w_mm` the forward used (`w_f = w_tile.float()`)
    and the host sparse `index_add_` path casts `w_mm` to fp32 the same way, with
    `w2_mean` computed from `w_mm.float()` in the forward. Gating the fuse on
    `w_dtype == mm_dtype` silently dropped the entire quad dW chain rule under bf16
    mixed precision (fp32 master weights + bf16 matmuls): the kernel skipped
    `2*w*g_w2 - (2*w/V)*colsum` and the host sparse terms lost their `2*c_det*w*q`
    chain rule, so dW missed 100% of the quad-RBF contribution (measured dw cos
    0.6077 vs the autograd reference instead of ~0.99995).

    `w_dtype`/`mm_dtype` are accepted for call-site clarity and regression tests but
    deliberately do NOT affect the decision.
    """
    do_fuse = bool(has_quad and needs_dw)
    if has_quad and needs_dw and not do_fuse:
        raise RuntimeError(
            "quad-RBF dW requires the fused DW2 chain rule; refusing to silently drop "
            "the 2*w*g_w2 - (2*w/V)*colsum contribution"
        )
    return do_fuse


def uniform_tail_kd_backward(
    x_mm: torch.Tensor,
    w_mm: torch.Tensor,
    safe_idx_c: torch.Tensor,
    s_topk_logits: torch.Tensor,
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl_eff: torch.Tensor,
    b_kl_eff: torch.Tensor,
    a_ce_eff: torch.Tensor,
    z_coeff: torch.Tensor,
    safe_t: Optional[torch.Tensor],
    *,
    temperature: float,
    need_kl: bool,
    need_ce: bool,
    has_zloss: bool,
    needs_dx: bool,
    needs_dw: bool,
    want_db: bool,
    want_dq_pre: bool,
    has_quad: bool = False,
    q_mm: Optional[torch.Tensor] = None,
    w2_mean: Optional[torch.Tensor] = None,
    c_det_c: Optional[torch.Tensor] = None,
    drop_tail_term: bool = False,
    skip_topk_subtract: bool = False,
    idx_valid: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """[K1] Exact O(N*K*D + V*D) uniform-tail backward for default E=1 KD.

    Replaces the dense V-tail softmax probabilities `p_S(v)` for `v not in top-K` by
    the uniform density `q_s / (V - K)`, cutting backward from 4 dense `[N, V]` matmuls
    to 0 dense matmuls while keeping forward 100% exact:
      - `dX_n = U_n * sumW + sum_k Delta_{n,k} W[idx_{n,k}] - a_ce_n * W[t_n]`
      - `dQ_pre_n = sum_k Delta_{n,k} W2[idx_{n,k}] - a_ce_n * W2[t_n]`
        (since `sum_v W2_v = 0` identically for Signed Hermite-2!)
      - `dW[v] = sum_n U_n x_n + sparse_scatter(Delta_{n,k} x_n) - sparse_scatter(a_ce_n x_n)`
        plus exact Quad-RBF chain rule `2*W*g_W2 - (2/V)*W*colsum(g_W2)`.
      - Exact to machine precision whenever the student tail is uniform over `V - K`.

    Mutant knobs (`drop_tail_term`, `skip_topk_subtract`) default to False.
    Returns `(dx_fp32, dq_pre_fp32, dw_fp32, db_fp32)`.
    """
    N, D = x_mm.shape
    V, _ = w_mm.shape
    K = safe_idx_c.shape[1]
    device = x_mm.device
    inv_t = 1.0 / float(temperature)
    is_temp_one = float(temperature) == 1.0
    ln2 = 0.6931471805599453

    x_f = x_mm.float()
    w_f = w_mm.float()
    q_f = q_mm.float() if (has_quad and q_mm is not None) else None
    c_f_t = c_det_c.float().reshape(()) if (has_quad and c_det_c is not None) else None
    w2m_f = w2_mean.float() if (has_quad and w2_mean is not None) else None

    lse_t_nat = lse2_t.float() * ln2
    # [P2-17] Mask invalid/padded top-K slots (OOB indices or caller-supplied
    # idx_valid=False) so they never create phantom gradients or scatter into
    # token 0 / V-1 through the clamped safe index. The uniform tail denominator
    # is per-row `V - n_valid` so padded slots do not shrink the tail bucket.
    valid_mask = (safe_idx_c >= 0) & (safe_idx_c < V)
    if idx_valid is not None:
        valid_mask = valid_mask & idx_valid.to(dtype=torch.bool, device=device)
    if valid_mask.ndim == 1:
        valid_mask = valid_mask.unsqueeze(-1)
    safe_idx = safe_idx_c.clamp(0, max(V - 1, 0))
    valid_count = valid_mask.to(torch.float32).sum(dim=-1) if K > 0 else torch.zeros((N,), dtype=torch.float32, device=device)
    tail_avail = float(V) - valid_count
    tail_denom_n = tail_avail.clamp(min=1.0)
    has_tail = tail_avail > 0.0
    s_topk_f = s_topk_logits.float()
    p_topk_t = (
        torch.where(valid_mask, torch.exp((s_topk_f * inv_t) - lse_t_nat.unsqueeze(-1)), torch.zeros_like(s_topk_f))
        if K > 0
        else torch.zeros((N, 0), dtype=torch.float32, device=device)
    )
    q_s_t = (1.0 - p_topk_t.sum(dim=-1)).clamp(min=0.0)
    u_t = (
        torch.zeros_like(q_s_t)
        if drop_tail_term
        else torch.where(has_tail, q_s_t / tail_denom_n, torch.zeros_like(q_s_t))
    )
    b_kl_masked = (
        torch.where(valid_mask, b_kl_eff.float(), torch.zeros_like(b_kl_eff.float()))
        if need_kl and K > 0
        else torch.zeros_like(p_topk_t)
    )

    if is_temp_one:
        c_t = a_kl_eff + a_ce_eff + z_coeff
        U = c_t * u_t
        if K > 0:
            p_sub = p_topk_t if skip_topk_subtract else (p_topk_t - u_t.unsqueeze(-1))
            p_sub = torch.where(valid_mask, p_sub, torch.zeros_like(p_sub))
            delta_k = b_kl_masked + c_t.unsqueeze(-1) * p_sub
        else:
            delta_k = torch.zeros((N, 0), dtype=torch.float32, device=device)
    else:
        c_t = a_kl_eff
        c_1 = a_ce_eff + z_coeff
        if need_ce or has_zloss:
            lse_1_nat = lse2_1.float() * ln2
            p_topk_1 = (
                torch.where(valid_mask, torch.exp(s_topk_f - lse_1_nat.unsqueeze(-1)), torch.zeros_like(s_topk_f))
                if K > 0
                else torch.zeros((N, 0), dtype=torch.float32, device=device)
            )
            q_s_1 = (1.0 - p_topk_1.sum(dim=-1)).clamp(min=0.0)
            u_1 = (
                torch.zeros_like(q_s_1)
                if drop_tail_term
                else torch.where(has_tail, q_s_1 / tail_denom_n, torch.zeros_like(q_s_1))
            )
        else:
            p_topk_1 = torch.zeros_like(p_topk_t)
            u_1 = torch.zeros_like(u_t)
        U = c_t * u_t + c_1 * u_1
        if K > 0:
            p_sub_t = p_topk_t if skip_topk_subtract else (p_topk_t - u_t.unsqueeze(-1))
            p_sub_1 = p_topk_1 if skip_topk_subtract else (p_topk_1 - u_1.unsqueeze(-1))
            p_sub_t = torch.where(valid_mask, p_sub_t, torch.zeros_like(p_sub_t))
            p_sub_1 = torch.where(valid_mask, p_sub_1, torch.zeros_like(p_sub_1))
            delta_k = (
                b_kl_masked
                + c_t.unsqueeze(-1) * p_sub_t
                + c_1.unsqueeze(-1) * p_sub_1
            )
        else:
            delta_k = torch.zeros((N, 0), dtype=torch.float32, device=device)

    dx_fp32 = torch.zeros((N, D), dtype=torch.float32, device=device) if needs_dx else None
    dq_pre_fp32 = torch.zeros((N, D), dtype=torch.float32, device=device) if want_dq_pre else None
    dw_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if needs_dw else None
    dw2_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if (needs_dw and has_quad) else None
    db_fp32 = torch.zeros((V,), dtype=torch.float32, device=device) if want_db else None

    if needs_dx:
        sum_w = w_f.sum(dim=0)  # [D]
        dx_fp32 = U.unsqueeze(-1) * sum_w.unsqueeze(0)
        if K > 0:
            w_sel = w_f[safe_idx]  # [N, K, D]
            dx_fp32 = dx_fp32 + (delta_k.unsqueeze(-1) * w_sel).sum(dim=1)
        if need_ce and safe_t is not None:
            dx_fp32 = dx_fp32 - a_ce_eff.unsqueeze(-1) * w_f[safe_t]

    if want_dq_pre and has_quad and w2m_f is not None:
        # Exact identity: sum_{v=0}^{V-1} W2_v = 0, so U * sum(W2) == 0 identically!
        dq_pre_fp32 = torch.zeros((N, D), dtype=torch.float32, device=device)
        if K > 0:
            w_sel = w_f[safe_idx]
            w2_sel = (w_sel * w_sel - w2m_f).to(w_mm.dtype).float()
            dq_pre_fp32 = dq_pre_fp32 + (delta_k.unsqueeze(-1) * w2_sel).sum(dim=1)
        if need_ce and safe_t is not None:
            w_t = w_f[safe_t]
            w2_t = (w_t * w_t - w2m_f).to(w_mm.dtype).float()
            dq_pre_fp32 = dq_pre_fp32 - a_ce_eff.unsqueeze(-1) * w2_t

    if needs_dw:
        g_unif_x = (U.unsqueeze(-1) * x_f).sum(dim=0)  # [D]
        dw_fp32 = g_unif_x.unsqueeze(0).expand(V, D).clone()
        if K > 0:
            vals_x = (delta_k.unsqueeze(-1) * x_f.unsqueeze(1)).reshape(-1, D)
            dw_fp32.index_add_(0, safe_idx.reshape(-1), vals_x)
        if need_ce and safe_t is not None:
            dw_fp32.index_add_(0, safe_t, -(a_ce_eff.unsqueeze(-1) * x_f))

        if has_quad and q_f is not None:
            g_unif_q = (U.unsqueeze(-1) * q_f).sum(dim=0)  # [D]
            dw2_fp32 = g_unif_q.unsqueeze(0).expand(V, D).clone()
            if K > 0:
                vals_q = (delta_k.unsqueeze(-1) * q_f.unsqueeze(1)).reshape(-1, D)
                dw2_fp32.index_add_(0, safe_idx.reshape(-1), vals_q)
            if need_ce and safe_t is not None:
                dw2_fp32.index_add_(0, safe_t, -(a_ce_eff.unsqueeze(-1) * q_f))
            g_w2 = c_f_t * dw2_fp32 if c_f_t is not None else dw2_fp32 * 0.0
            colsum = g_w2.sum(dim=0, keepdim=True)
            dw_fp32 = dw_fp32 + 2.0 * w_f * g_w2 - (2.0 / float(V)) * w_f * colsum

    if want_db:
        db_fp32 = U.sum().reshape(1).expand(V).clone().to(torch.float32)
        if K > 0:
            db_fp32.index_add_(0, safe_idx.reshape(-1), delta_k.reshape(-1))
        if need_ce and safe_t is not None:
            db_fp32.index_add_(0, safe_t, -a_ce_eff)

    return dx_fp32, dq_pre_fp32, dw_fp32, db_fp32


def fp8_kd_shared_block32_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    *,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    alpha: float = 0.7,
    ignore_index: int = -100,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_emb: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor | float] = None,
    z_loss_weight: float = 0.0,
    p_block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """[F3] Exact CPU reference for shared-scale e4m3 + block-32 e4m3 FP8-KD (never e5m2 on p).

    Quantizes dense (X, Q) and (W, W2) with shared per-row `e4m3fn` scales and dense
    softmax probabilities `p` with block-32 `e4m3fn` (never `e5m2`), while keeping
    the sparse top-K gather and scatter in fp32/bf16 so teacher alignment is preserved.
    Returns `(total, kl_mean, ce_mean, dX, dQ_or_None, dW, dB_or_None)`.
    """
    from triton_ce import (
        _prequantize_fp8_hq,
        _prequantize_fp8_w_w2,
        dequantize_block32_e4m3,
        quantize_block32_e4m3,
    )

    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    N, D = x.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x.device
    has_quad = quad_emb is not None and c_det is not None
    c_f = float(c_det.float()) if isinstance(c_det, torch.Tensor) else (float(c_det) if c_det is not None else 0.0)
    z_w = float(z_loss_weight)
    inv_t = 1.0 / float(temperature)

    w_f = weight.float()
    w2_mean = (w_f * w_f).mean(dim=0)
    w_fp8, w_sc, w2_fp8, _ = _prequantize_fp8_w_w2(weight.to(x.dtype), w2_mean, shared_scale=True)
    q_in = quad_emb if has_quad else torch.zeros_like(x)
    x_fp8, xq_sc, q_fp8, _ = _prequantize_fp8_hq(x.unsqueeze(0), q_in.unsqueeze(0), shared_scale=True)
    w_q = w_fp8.float() * w_sc.unsqueeze(1)
    w2_q = w2_fp8.float() * w_sc.unsqueeze(1)
    x_q = x_fp8[0].float() * xq_sc[0].unsqueeze(1)
    q_q = q_fp8[0].float() * xq_sc[0].unsqueeze(1)
    b_f = bias.float() if bias is not None else None

    # Dense FP8 logits for LSE & dense softmax, sparse BF16/FP32 gather for top-K alignment.
    logits_dense = x_q @ w_q.t()
    if has_quad:
        logits_dense = logits_dense + c_f * (q_q @ w2_q.t())
    if b_f is not None:
        logits_dense = logits_dense + b_f.unsqueeze(0)
    lse_t = torch.logsumexp(logits_dense * inv_t, dim=-1)

    # [P2-19] Mask out-of-range/padded top-K indices BEFORE gather/scatter so
    # they never read token 0/V-1 or create phantom gradients.
    idx_raw = topk_idx.long()
    idx_valid = (idx_raw >= 0) & (idx_raw < V)
    idx_valid_f = idx_valid.to(torch.float32)
    idx_l = torch.where(idx_valid, idx_raw, torch.zeros_like(idx_raw))
    w_sel_exact = w_f[idx_l]
    s_topk = (x.float().unsqueeze(1) * w_sel_exact).sum(dim=-1)
    if has_quad:
        w2_sel_exact = w_sel_exact * w_sel_exact - w2_mean.unsqueeze(0).unsqueeze(0)
        s_topk = s_topk + c_f * (quad_emb.float().unsqueeze(1) * w2_sel_exact).sum(dim=-1)
    if b_f is not None:
        s_topk = s_topk + b_f[idx_l]
    # Mask invalid slots to -1e9 (same sentinel as padded teacher logprobs) so
    # compute_topk_kd_stats treats them as inactive padded slots.
    s_topk = torch.where(idx_valid, s_topk, torch.full_like(s_topk, -1e9))
    tl_masked = torch.where(idx_valid, topk_logits.float(), torch.full_like(topk_logits.float(), -1e9))

    kl_per_tok, a_kl, b_kl = compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse_t,
        topk_logits=tl_masked,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=teacher_logZ,
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
    )

    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    if has_targets:
        t_l = targets.long()
        valid = (t_l != ignore_index) & (t_l >= 0) & (t_l < V)
        safe_t = torch.where(valid, t_l, torch.zeros_like(t_l))
        denom = valid.sum().to(torch.float32).clamp(min=1.0)
        vf = valid.to(torch.float32)
    else:
        valid = torch.ones((N,), dtype=torch.bool, device=device)
        safe_t = None
        denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
        vf = torch.ones((N,), dtype=torch.float32, device=device)

    kl_mean = (kl_per_tok * vf).sum() / denom
    if need_ce and safe_t is not None:
        lse_1 = lse_t if float(temperature) == 1.0 else torch.logsumexp(logits_dense, dim=-1)
        t_logit = logits_dense.gather(-1, safe_t.unsqueeze(1)).squeeze(1)
        ce_mean = (torch.where(valid, lse_1 - t_logit, torch.zeros_like(lse_1))).sum() / denom
    else:
        lse_1 = lse_t if float(temperature) == 1.0 else torch.logsumexp(logits_dense, dim=-1)
        ce_mean = torch.zeros((), dtype=torch.float32, device=device)
    z_mean = (z_w * (lse_1 * lse_1 * vf).sum() / denom) if z_w != 0.0 else torch.zeros((), dtype=torch.float32, device=device)
    total = float(alpha) * kl_mean + (1.0 - float(alpha)) * ce_mean + z_mean

    kl_scale = float(alpha) * float(temperature) / denom
    ce_scale = ((1.0 - float(alpha)) / denom) if need_ce else torch.zeros((), dtype=torch.float32, device=device)
    z_coeff = (2.0 * z_w * lse_1 * vf / denom) if z_w != 0.0 else torch.zeros((N,), dtype=torch.float32, device=device)

    p_t = torch.softmax(logits_dense * inv_t, dim=-1)
    p_1 = p_t if float(temperature) == 1.0 else torch.softmax(logits_dense, dim=-1)
    coeff_dense = (vf * a_kl * kl_scale).unsqueeze(1) * p_t + (vf * ce_scale + z_coeff).unsqueeze(1) * p_1
    # Block-32 e4m3 quantization on dense probability coeff (never e5m2!).
    cd_fp8, cd_sc = quantize_block32_e4m3(coeff_dense, block_size=p_block_size)
    cd_dq = dequantize_block32_e4m3(cd_fp8, cd_sc, block_size=p_block_size)

    b_eff = vf.unsqueeze(1) * b_kl * kl_scale * idx_valid_f
    dx = cd_dq @ w_q + (b_eff.unsqueeze(-1) * w_sel_exact).sum(dim=1)
    if need_ce and safe_t is not None:
        dx = dx - (vf * ce_scale).unsqueeze(1) * w_f[safe_t]

    dq: Optional[torch.Tensor] = None
    if has_quad:
        w2_sel_exact = w_sel_exact * w_sel_exact - w2_mean.unsqueeze(0).unsqueeze(0)
        dq_pre = cd_dq @ w2_q + (b_eff.unsqueeze(-1) * w2_sel_exact).sum(dim=1)
        if need_ce and safe_t is not None:
            w_t = w_f[safe_t]
            w2_t = w_t * w_t - w2_mean.unsqueeze(0)
            dq_pre = dq_pre - (vf * ce_scale).unsqueeze(1) * w2_t
        dq = c_f * dq_pre

    cdt_fp8, cdt_sc = quantize_block32_e4m3(coeff_dense.t().contiguous(), block_size=p_block_size)
    cdt_dq = dequantize_block32_e4m3(cdt_fp8, cdt_sc, block_size=p_block_size)
    dw = cdt_dq @ x_q
    dw.index_add_(0, idx_l.reshape(-1), (b_eff.unsqueeze(-1) * x.float().unsqueeze(1)).reshape(-1, D))
    if need_ce and safe_t is not None:
        dw.index_add_(0, safe_t, -(vf * ce_scale).unsqueeze(1) * x.float())

    if has_quad:
        dw2 = cdt_dq @ q_q
        dw2.index_add_(0, idx_l.reshape(-1), (b_eff.unsqueeze(-1) * quad_emb.float().unsqueeze(1)).reshape(-1, D))
        if need_ce and safe_t is not None:
            dw2.index_add_(0, safe_t, -(vf * ce_scale).unsqueeze(1) * quad_emb.float())
        g_w2 = c_f * dw2
        colsum = g_w2.sum(dim=0, keepdim=True)
        dw = dw + 2.0 * w_f * g_w2 - (2.0 / float(V)) * w_f * colsum

    db: Optional[torch.Tensor] = None
    if bias is not None:
        db = coeff_dense.sum(dim=0)
        db.index_add_(0, idx_l.reshape(-1), b_eff.reshape(-1))
        if need_ce and safe_t is not None:
            db.index_add_(0, safe_t, -(vf * ce_scale))

    return total, kl_mean, ce_mean, dx, dq, dw, db


class _TritonTopKKDFunction(torch.autograd.Function):
    """L2-streaming fused Triton Linear-TopK-KD forward + backward autograd function."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_logits: torch.Tensor,
        targets: Optional[torch.Tensor],
        kl_mask: Optional[torch.Tensor],
        teacher_logZ: Optional[torch.Tensor],
        temperature: float,
        alpha: float,
        ignore_index: int,
        tail_bucket: bool,
        kl_mode: str,
        skew_alpha: float,
        bias: Optional[torch.Tensor] = None,
        quad_q: Optional[torch.Tensor] = None,
        c_det: Optional[torch.Tensor] = None,
        z_loss_weight: float = 0.0,
        uniform_tail_bwd: bool = False,
        online_fwd_dx: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ensure_triton_tma_allocator_kd()
        if topk_logits.requires_grad or (
            teacher_logZ is not None and teacher_logZ.requires_grad
        ):
            raise ValueError(
                "_TritonTopKKDFunction does not support requires_grad teacher tensors "
                "(teacher_topk_logits / teacher_logZ); route to the differentiable "
                "chunked PyTorch path instead"
            )
        _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
        N, D = x.shape
        V, _ = weight.shape
        K = topk_idx.shape[1]
        device = x.device
        z_w = float(z_loss_weight)
        has_zloss = z_w != 0.0
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != V):
            raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={V}")
        has_quad = quad_q is not None and c_det is not None
        if has_quad:
            if quad_q.shape != x.shape:
                raise ValueError(
                    f"quad_q shape {tuple(quad_q.shape)} != x shape {tuple(x.shape)}"
                )
            if not isinstance(c_det, torch.Tensor):
                c_det = torch.tensor(float(c_det), dtype=torch.float32, device=device)

        if N == 0 or V == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            empty_f = torch.empty((0,), dtype=torch.float32, device=device)
            empty_k = torch.empty((0, K), dtype=torch.float32, device=device)
            ctx.save_for_backward(
                x, weight, topk_idx, targets, kl_mask, empty_f, empty_f, empty_f, empty_k,
                zero, zero, bias, quad_q, c_det, empty_f, empty_k,
                torch.empty((0, K), dtype=torch.bool, device=device),
                torch.empty((0, D), dtype=x.dtype, device=device),
                torch.empty((0, D), dtype=x.dtype, device=device),
            )
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            ctx.mm_dtype = _matmul_dtype(x, weight)
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.ignore_index = int(ignore_index)
            ctx.has_quad = bool(has_quad)
            ctx.z_loss_weight = z_w
            ctx.skip_dense = False
            ctx.uniform_tail_bwd = bool(uniform_tail_bwd)
            ctx.used_online_fwd_dx = False
            return zero, zero.clone(), zero.clone()

        mm_dtype = _matmul_dtype(x, weight)
        x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
        w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
        if has_quad:
            q_mm = (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)).contiguous()
            c_det_c = c_det.float().contiguous()
            q_arg = q_mm
            w2m_arg = w2_mean
        else:
            q_mm = None
            c_det_c = None
            q_arg = x_mm  # dummy pointer, never read when HAS_QUAD=False
            w2m_arg = x_mm
        has_bias = bias is not None
        b_arg = bias.contiguous() if bias is not None else w_mm
        idx_c = (topk_idx if topk_idx.dtype == torch.long else topk_idx.long()).contiguous()
        has_targets = targets is not None
        need_ce = has_targets and (alpha < 1.0)
        is_temp_one = float(temperature) == 1.0
        inv_t = 1.0 / float(temperature)
        skip_dense = can_skip_dense_kd(
            kl_mode=kl_mode,
            tail_bucket=tail_bucket,
            temperature=temperature,
            teacher_logZ=teacher_logZ,
            has_targets=has_targets,
            alpha=alpha,
            z_loss_weight=z_w,
        )

        t_c = (
            (targets if targets.dtype == torch.long else targets.long()).contiguous()
            if has_targets
            else torch.empty((1,), dtype=torch.long, device=device)
        )

        d_pad = max(16, _next_pow2(D))
        use_ieee = mm_dtype == torch.float32
        elem_bytes = 4 if use_ieee else 2
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        even_d = D == d_pad
        even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
        use_tma_w = _can_use_tma_kd(device, w_mm, D, d_pad, elem_bytes)
        use_online = bool(online_fwd_dx) and _online_fwd_dx_kd_eligible(
            temperature=temperature,
            need_ce=need_ce,
            has_zloss=has_zloss,
            skip_dense=skip_dense,
            uniform_tail_bwd=bool(uniform_tail_bwd),
        )

        lse2_t = (
            torch.zeros((N,), dtype=torch.float32, device=device)
            if skip_dense
            else torch.empty((N,), dtype=torch.float32, device=device)
        )
        lse2_1 = (
            lse2_t
            if (skip_dense or is_temp_one or not (need_ce or has_zloss))
            else torch.empty((N,), dtype=torch.float32, device=device)
        )
        ce_loss_tok = (
            torch.empty((N,), dtype=torch.float32, device=device)
            if need_ce
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        ew_unit = (
            torch.empty((N, D), dtype=mm_dtype, device=device)
            if (use_online and not skip_dense)
            else torch.empty((0, D), dtype=mm_dtype, device=device)
        )
        ew2_unit = (
            torch.empty((N, D), dtype=mm_dtype, device=device)
            if (use_online and not skip_dense and has_quad)
            else torch.empty((0, D), dtype=mm_dtype, device=device)
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            if not skip_dense:
                if use_online:
                    num_sms = 188
                    if device.type == "cuda" and torch.cuda.is_available():
                        try:
                            num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
                        except Exception:
                            num_sms = 188
                    split_v = _choose_kd_split_v(
                        N, V, num_sms=num_sms, e_exits=1, d_pad=d_pad, has_quad=has_quad
                    )
                    ew2_arg = ew2_unit if has_quad else ew_unit
                    if split_v > 1:
                        v_chunk = ((V + split_v - 1) // split_v + 255) // 256 * 256
                        m_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
                        l_part = torch.empty((split_v, N), dtype=torch.float32, device=device)
                        ew_part = torch.empty((split_v, N, D), dtype=torch.float32, device=device)
                        ew2_part = (
                            torch.empty((split_v, N, D), dtype=torch.float32, device=device)
                            if has_quad
                            else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
                        )
                        tlogit_buf = (
                            torch.empty((N,), dtype=torch.float32, device=device)
                            if need_ce
                            else torch.empty((1,), dtype=torch.float32, device=device)
                        )
                        grid_2d = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), split_v)
                        _linear_kd_online_fwd_dx_splitv_kernel[grid_2d](
                            x_mm, w_mm, b_arg, t_c, m_part, l_part, ew_part, ew2_part, tlogit_buf,
                            q_arg, w2m_arg,
                            N, V, D, v_chunk,
                            c_det_c if has_quad else 0.0,
                            x_mm.stride(0), x_mm.stride(1),
                            w_mm.stride(0), w_mm.stride(1),
                            m_part.stride(0),
                            ew_part.stride(0), ew_part.stride(1), ew_part.stride(2),
                            q_arg.stride(0), q_arg.stride(1),
                            inv_t, int(ignore_index),
                            SPLIT_V=split_v,
                            D_PAD=d_pad,
                            EVEN_D=even_d,
                            PROB_SCALE=prob_scale,
                            USE_IEEE=use_ieee,
                            IS_TEMP_ONE=is_temp_one,
                            NEED_CE=need_ce,
                            HAS_BIAS=has_bias,
                            HAS_QUAD=has_quad,
                        )
                        merge_bn = 64 if d_pad <= 128 else 32
                        _kd_online_fwd_dx_splitv_merge_kernel[(triton.cdiv(N, merge_bn),)](
                            m_part, l_part, ew_part, ew2_part, tlogit_buf, t_c,
                            lse2_t, ce_loss_tok, ew_unit, ew2_arg,
                            N, V, D,
                            m_part.stride(0),
                            ew_part.stride(0), ew_part.stride(1), ew_part.stride(2),
                            ew_unit.stride(0), ew_unit.stride(1),
                            int(ignore_index),
                            SPLIT_V=split_v,
                            D_PAD=d_pad,
                            EVEN_D=even_d,
                            BLOCK_N=merge_bn,
                            NEED_CE=need_ce,
                            HAS_QUAD=has_quad,
                        )
                    else:
                        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
                        _linear_kd_online_fwd_dx_kernel[grid_n](
                            x_mm, w_mm, b_arg, t_c, lse2_t, ce_loss_tok, ew_unit, ew2_arg,
                            q_arg, w2m_arg,
                            N, V, D,
                            c_det_c if has_quad else 0.0,
                            x_mm.stride(0), x_mm.stride(1),
                            w_mm.stride(0), w_mm.stride(1),
                            ew_unit.stride(0), ew_unit.stride(1),
                            ew2_arg.stride(0), ew2_arg.stride(1),
                            q_arg.stride(0), q_arg.stride(1),
                            inv_t, int(ignore_index),
                            D_PAD=d_pad,
                            EVEN_D=even_d,
                            EVEN_V=even_v,
                            PROB_SCALE=prob_scale,
                            USE_IEEE=use_ieee,
                            IS_TEMP_ONE=is_temp_one,
                            NEED_CE=need_ce,
                            HAS_BIAS=has_bias,
                            HAS_QUAD=has_quad,
                            USE_TMA=use_tma_w,
                        )
                else:
                    grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
                    _linear_kd_fwd_kernel[grid_n](
                        x_mm,
                        w_mm,
                        b_arg,
                        t_c,
                        lse2_t,
                        lse2_1,
                        ce_loss_tok,
                        q_arg,
                        w2m_arg,
                        N,
                        V,
                        D,
                        c_det_c if has_quad else 0.0,
                        x_mm.stride(0),
                        x_mm.stride(1),
                        w_mm.stride(0),
                        w_mm.stride(1),
                        q_arg.stride(0),
                        q_arg.stride(1),
                        inv_t,
                        int(ignore_index),
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        EVEN_V=even_v,
                        USE_IEEE=use_ieee,
                        IS_TEMP_ONE=is_temp_one,
                        NEED_CE=need_ce,
                        HAS_BIAS=has_bias,
                        HAS_QUAD=has_quad,
                        HAS_ZLOSS=has_zloss,
                        USE_TMA=use_tma_w,
                    )

            s_topk_logits = torch.empty((N, K), dtype=torch.float32, device=device)
            if K > 0:
                if os.environ.get("KD_VEC_GATHER", "0") == "1":
                    # Spill-free tiled BLOCK_K-vectorized gather (BLOCK_N=32, BLOCK_K<=16).
                    gather_block_n, gather_block_k, gather_nw = _choose_vec_gather_tile(K, d_pad)
                    _gather_topk_logits_kernel_vec[(triton.cdiv(N, gather_block_n),)](
                        x_mm,
                        w_mm,
                        b_arg,
                        idx_c,
                        s_topk_logits,
                        q_arg,
                        w2m_arg,
                        N,
                        V,
                        K,
                        D,
                        c_det_c if has_quad else 0.0,
                        x_mm.stride(0),
                        x_mm.stride(1),
                        w_mm.stride(0),
                        w_mm.stride(1),
                        q_arg.stride(0),
                        q_arg.stride(1),
                        idx_c.stride(0),
                        idx_c.stride(1),
                        s_topk_logits.stride(0),
                        s_topk_logits.stride(1),
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        HAS_BIAS=has_bias,
                        HAS_QUAD=has_quad,
                        BLOCK_N=gather_block_n,
                        BLOCK_K=gather_block_k,
                        num_warps=gather_nw,
                    )
                else:
                    gather_block_n = 128
                    _gather_topk_logits_kernel[(triton.cdiv(N, gather_block_n),)](
                        x_mm,
                        w_mm,
                        b_arg,
                        idx_c,
                        s_topk_logits,
                        q_arg,
                        w2m_arg,
                        N,
                        V,
                        K,
                        D,
                        c_det_c if has_quad else 0.0,
                        x_mm.stride(0),
                        x_mm.stride(1),
                        w_mm.stride(0),
                        w_mm.stride(1),
                        q_arg.stride(0),
                        q_arg.stride(1),
                        idx_c.stride(0),
                        idx_c.stride(1),
                        s_topk_logits.stride(0),
                        s_topk_logits.stride(1),
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        HAS_BIAS=has_bias,
                        HAS_QUAD=has_quad,
                        BLOCK_N=gather_block_n,
                    )

            ln2 = 0.6931471805599453
            kl_per_tok_m, a_kl_m, b_kl_m = _compute_topk_kd_stats_multi(
                s_topk_logits=s_topk_logits.unsqueeze(0),
                lse2_t=lse2_t.unsqueeze(0),
                topk_logits=topk_logits,
                temperature=temperature,
                tail_bucket=tail_bucket,
                teacher_logZ=teacher_logZ,
                kl_mode=kl_mode,
                skew_alpha=skew_alpha,
            )
            kl_per_tok, a_kl, b_kl = kl_per_tok_m[0], a_kl_m[0], b_kl_m[0]

            if has_targets:
                ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
                ce_denom = ce_valid.sum().to(torch.float32).clamp(min=1.0)
                kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
                kl_sum = (kl_per_tok * kl_valid.float()).sum()
                ce_sum = ce_loss_tok.sum() if need_ce else torch.zeros((), dtype=torch.float32, device=device)
            else:
                kl_valid = kl_mask if kl_mask is not None else None
                ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
                if kl_valid is not None:
                    kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
                    kl_sum = (kl_per_tok * kl_valid.float()).sum()
                else:
                    kl_denom = ce_denom
                    kl_sum = kl_per_tok.sum()
                ce_sum = torch.zeros((), dtype=torch.float32, device=device)

            if has_zloss:
                # z-loss on the UN-TEMPERATURE-SCALED (T=1) logits z:
                #   z_loss = z_w * mean_over_zvalid(logsumexp(z)^2)
                # lse2_1 is the base-2 T=1 lse (inf-masked on ce-invalid tokens when
                # the CE term stored it); the where() keeps inf out of the sum.
                if has_targets:
                    z_valid = ce_valid
                elif kl_mask is not None:
                    z_valid = kl_mask
                else:
                    z_valid = torch.ones((N,), dtype=torch.bool, device=device)
                z_denom = z_valid.sum().to(torch.float32).clamp(min=1.0)
                lse_nat = lse2_1 * ln2
                z_sq = torch.where(z_valid, lse_nat * lse_nat, torch.zeros_like(lse_nat))
                z_loss_mean = (z_w * z_sq.sum()) / z_denom
            else:
                z_loss_mean = torch.zeros((), dtype=torch.float32, device=device)

        if bool(uniform_tail_bwd):
            use_tail_stats = bool(tail_bucket) and (
                float(temperature) == 1.0 or teacher_logZ is not None
            )
            if kl_mode == "topk_forward" or not use_tail_stats:
                topk_valid_saved = torch.ones((N, K), dtype=torch.bool, device=device)
            elif teacher_logZ is not None:
                topk_valid_saved = (
                    topk_logits.float() * inv_t - teacher_logZ.float().unsqueeze(-1)
                ) > -1e3
            else:
                topk_valid_saved = topk_logits.float() > -1e3
        else:
            topk_valid_saved = torch.empty((0, K), dtype=torch.bool, device=device)
        ctx.save_for_backward(
            x_mm, w_mm, idx_c, targets, kl_mask, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
            bias, q_mm, c_det_c, w2_mean,
            s_topk_logits if bool(uniform_tail_bwd) else torch.empty((0, K), dtype=torch.float32, device=device),
            topk_valid_saved,
            ew_unit,
            ew2_unit,
        )
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.mm_dtype = mm_dtype
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.ignore_index = int(ignore_index)
        ctx.has_quad = bool(has_quad)
        ctx.z_loss_weight = z_w
        ctx.skip_dense = bool(skip_dense)
        ctx.uniform_tail_bwd = bool(uniform_tail_bwd)
        ctx.used_online_fwd_dx = bool(use_online and not skip_dense)

        return kl_sum / kl_denom, ce_sum / ce_denom, z_loss_mean

    @staticmethod
    def backward(
        ctx,
        grad_kl: Optional[torch.Tensor],
        grad_ce: Optional[torch.Tensor],
        grad_z: Optional[torch.Tensor],
    ):
        _ensure_triton_tma_allocator_kd()
        (
            x_mm,
            w_mm,
            idx_c,
            targets,
            kl_mask,
            lse2_t,
            lse2_1,
            a_kl,
            b_kl,
            kl_denom,
            ce_denom,
            bias,
            q_mm,
            c_det_c,
            w2_mean,
        ) = ctx.saved_tensors[:15]
        s_topk_saved = ctx.saved_tensors[15] if len(ctx.saved_tensors) > 15 else None
        topk_valid_saved = ctx.saved_tensors[16] if len(ctx.saved_tensors) > 16 else None
        ew_unit_saved = ctx.saved_tensors[17] if len(ctx.saved_tensors) > 17 else None
        ew2_unit_saved = ctx.saved_tensors[18] if len(ctx.saved_tensors) > 18 else None
        x_dtype = ctx.x_dtype
        w_dtype = ctx.w_dtype
        mm_dtype = ctx.mm_dtype
        temperature = ctx.temperature
        alpha = ctx.alpha
        ignore_index = ctx.ignore_index
        has_quad = bool(getattr(ctx, "has_quad", False)) and q_mm is not None
        z_w = float(getattr(ctx, "z_loss_weight", 0.0))
        skip_dense = bool(getattr(ctx, "skip_dense", False))
        use_uniform_tail = bool(getattr(ctx, "uniform_tail_bwd", False)) and (not skip_dense)
        used_online_fwd_dx = bool(getattr(ctx, "used_online_fwd_dx", False)) and (not skip_dense) and (not use_uniform_tail)

        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dw = bool(ctx.needs_input_grad[1])
        want_db = (bias is not None) and (len(ctx.needs_input_grad) > 13) and bool(ctx.needs_input_grad[13])
        needs_dq = has_quad and len(ctx.needs_input_grad) > 14 and bool(ctx.needs_input_grad[14])
        needs_dc = has_quad and len(ctx.needs_input_grad) > 15 and bool(ctx.needs_input_grad[15])
        N, D = x_mm.shape
        V, _ = w_mm.shape
        K = idx_c.shape[1]

        if (
            N == 0
            or V == 0
            or (not needs_dx and not needs_dw and not want_db and not needs_dq and not needs_dc)
            or (grad_kl is None and grad_ce is None and grad_z is None)
        ):
            dx = torch.zeros((N, D), dtype=x_dtype, device=x_mm.device) if needs_dx else None
            dw = torch.zeros((V, D), dtype=w_dtype, device=w_mm.device) if needs_dw else None
            db = torch.zeros_like(bias) if (want_db and bias is not None) else None
            dq = torch.zeros((N, D), dtype=x_dtype, device=x_mm.device) if needs_dq else None
            dc = torch.zeros((), dtype=torch.float32, device=x_mm.device) if needs_dc else None
            grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db, dq, dc, None, None, None)
            return grads[: len(ctx.needs_input_grad)]

        device = x_mm.device
        is_temp_one = float(temperature) == 1.0
        inv_t = 1.0 / float(temperature)
        has_targets = targets is not None
        need_ce = has_targets and (alpha < 1.0) and (grad_ce is not None)
        need_kl = grad_kl is not None
        has_zloss = (z_w != 0.0) and (grad_z is not None)
        has_bias = bias is not None
        b_arg = bias.contiguous() if bias is not None else w_mm

        with torch.amp.autocast(device_type=device.type, enabled=False):
            zero_f = torch.zeros((), dtype=torch.float32, device=device)
            kl_scale = (grad_kl.float() * (float(temperature) / kl_denom)) if need_kl else zero_f
            ce_scale = (grad_ce.float() / ce_denom) if need_ce else zero_f

            if has_targets:
                t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
                ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
                ce_valid_f = ce_valid.to(torch.float32)
                kl_valid_f = kl_valid.to(torch.float32)
                safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
                # z-loss valid mask: the CE-valid tokens (all trained positions).
                z_valid_f = ce_valid_f
            else:
                ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
                kl_valid_f = (
                    kl_mask.to(torch.float32)
                    if kl_mask is not None
                    else torch.ones((N,), dtype=torch.float32, device=device)
                )
                safe_t = None
                # z-loss valid mask: kl_mask positions, or all tokens.
                z_valid_f = kl_valid_f

            idx_valid = (idx_c >= 0) & (idx_c < V)
            if topk_valid_saved is not None and topk_valid_saved.numel() > 0:
                idx_valid = idx_valid & topk_valid_saved
            safe_idx_c = idx_c.clamp(0, max(V - 1, 0))
            a_kl_eff = (kl_valid_f * a_kl * kl_scale).contiguous()
            a_ce_eff = (ce_valid_f * ce_scale).contiguous() if need_ce else torch.zeros((N,), dtype=torch.float32, device=device)
            b_kl_eff = (kl_valid_f.unsqueeze(-1) * b_kl * idx_valid.to(torch.float32) * kl_scale).contiguous()

            if has_zloss:
                # z-loss grad wrt z_i: 2 * z_w * logsumexp(z) * softmax(z)_i / N_zvalid.
                # NO temperature factor (unlike kl_scale): z-loss lives on the
                # unscaled T=1 logits. z_scale carries grad_z / z_denom only.
                z_denom = z_valid_f.sum().clamp(min=1.0)
                z_scale = grad_z.float() / z_denom
                ln2 = 0.6931471805599453
                lse_nat = lse2_1 * ln2  # lse2_1 is base-2; inf on ce-invalid tokens
                z_coeff = torch.where(
                    z_valid_f > 0,
                    2.0 * z_w * lse_nat * z_scale,
                    torch.zeros_like(lse_nat),
                ).contiguous()
            else:
                z_coeff = torch.zeros((N,), dtype=torch.float32, device=device)

            max_s = torch.maximum(
                torch.maximum(a_kl_eff.abs().max(), a_ce_eff.abs().max()),
                z_coeff.abs().max(),
            ).clamp(min=1e-30)
            rel_a_kl = (a_kl_eff / max_s).contiguous()
            rel_a_ce = (a_ce_eff / max_s).contiguous()
            rel_z = (z_coeff / max_s).contiguous()
            # Hoist T=1 coefficient addition out of the inner V/N loops.
            rel_a_1 = (rel_a_ce + rel_z).contiguous()
            rel_a_kl_arg = (rel_a_kl + rel_a_1).contiguous() if is_temp_one else rel_a_kl
            max_s_buf = max_s.reshape(1).contiguous()

            d_pad = max(16, _next_pow2(D))
            use_ieee = mm_dtype == torch.float32
            elem_bytes = 4 if use_ieee else 2
            prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
            even_d = D == d_pad
            even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
            even_n = _even_divisible(N, _config_axis_values(_KD_DW_CONFIGS, "BLOCK_N"))
            use_tma_w = _can_use_tma_kd(device, w_mm, D, d_pad, elem_bytes)
            use_tma_xq = (
                _can_use_tma_kd(device, x_mm, D, d_pad, elem_bytes)
                and ((not has_quad) or _can_use_tma_kd(device, q_mm, D, d_pad, elem_bytes))
            )

            dx: Optional[torch.Tensor] = None
            dq: Optional[torch.Tensor] = None
            dc: Optional[torch.Tensor] = None
            dw: Optional[torch.Tensor] = None
            db: Optional[torch.Tensor] = None
            want_dq_pre = has_quad and (needs_dq or needs_dc)

            if use_uniform_tail:
                dx_u, dq_pre_u, dw_u, db_u = uniform_tail_kd_backward(
                    x_mm, w_mm, safe_idx_c, s_topk_saved, lse2_t, lse2_1,
                    a_kl_eff, b_kl_eff, a_ce_eff, z_coeff, safe_t,
                    temperature=temperature,
                    need_kl=need_kl,
                    need_ce=need_ce,
                    has_zloss=has_zloss,
                    needs_dx=needs_dx,
                    needs_dw=needs_dw,
                    want_db=want_db,
                    want_dq_pre=want_dq_pre,
                    has_quad=has_quad,
                    q_mm=q_mm,
                    w2_mean=w2_mean,
                    c_det_c=c_det_c,
                    idx_valid=idx_valid,
                )
                if needs_dx and dx_u is not None:
                    dx = dx_u.to(x_dtype)
                if has_quad and want_dq_pre and dq_pre_u is not None:
                    if needs_dq:
                        dq = (c_det_c * dq_pre_u).to(x_dtype)
                    if needs_dc:
                        dc = (q_mm.float() * dq_pre_u).sum().reshape(()).to(c_det_c.dtype)
                if needs_dw and dw_u is not None:
                    dw = dw_u.to(w_dtype)
                if want_db and bias is not None and db_u is not None:
                    db = db_u.to(bias.dtype)
                grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db, dq, dc, None, None, None)
                return grads[: len(ctx.needs_input_grad)]

            if needs_dx or want_dq_pre:
                # [Tier-A] When online_fwd_dx ran in forward, reuse saved E_W / E_W2
                # and skip cutlass_linear_kd_dx_kernel completely (0 dense dx launches).
                can_reuse_online = (
                    used_online_fwd_dx
                    and ew_unit_saved is not None
                    and ew_unit_saved.numel() > 0
                    and (is_temp_one or (not need_ce and not has_zloss))
                )
                if can_reuse_online:
                    c_total = (a_kl_eff + a_ce_eff + z_coeff) if is_temp_one else a_kl_eff
                    dx_fp32 = (
                        (c_total.unsqueeze(-1) * ew_unit_saved.float()).contiguous()
                        if needs_dx
                        else torch.empty((1, 1), dtype=torch.float32, device=device)
                    )
                    dq_pre_fp32 = (
                        (c_total.unsqueeze(-1) * ew2_unit_saved.float()).contiguous()
                        if (want_dq_pre and ew2_unit_saved is not None and ew2_unit_saved.numel() > 0)
                        else torch.empty((1, 1), dtype=torch.float32, device=device)
                    )
                else:
                    # Zero-init when dense dx kernel is skipped (sparse gather accumulates in-place).
                    dx_fp32 = (
                        torch.zeros((N, D), dtype=torch.float32, device=device)
                        if skip_dense
                        else torch.empty((N, D), dtype=torch.float32, device=device)
                    )
                    dq_pre_fp32 = (
                        (torch.zeros((N, D), dtype=torch.float32, device=device) if skip_dense else torch.empty((N, D), dtype=torch.float32, device=device))
                        if want_dq_pre
                        else torch.empty((1, 1), dtype=torch.float32, device=device)
                    )
                    if not skip_dense:
                        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
                        _dx_k = globals().get("_linear_kd_dx_kernel")
                        if HAS_TRITON and (_dx_k is None or _dx_k is _CUTLASS_LINEAR_KD_DX_ORIG):
                            _dx_k = cutlass_linear_kd_dx_kernel
                        _dx_k[grid_n](
                            x_mm,
                            w_mm,
                            b_arg,
                            lse2_t,
                            lse2_1,
                            rel_a_kl_arg,
                            rel_a_1,
                            w2_mean if has_quad else x_mm,
                            max_s_buf,
                            dx_fp32,
                            dq_pre_fp32,
                            q_mm if has_quad else x_mm,
                            N,
                            V,
                            D,
                            c_det_c if has_quad else 0.0,
                            x_mm.stride(0),
                            x_mm.stride(1),
                            w_mm.stride(0),
                            w_mm.stride(1),
                            dx_fp32.stride(0),
                            dx_fp32.stride(1),
                            dq_pre_fp32.stride(0),
                            dq_pre_fp32.stride(1),
                            (q_mm.stride(0) if has_quad else x_mm.stride(0)),
                            (q_mm.stride(1) if has_quad else x_mm.stride(1)),
                            inv_t,
                            D_PAD=d_pad,
                            EVEN_D=even_d,
                            EVEN_V=even_v,
                            PROB_SCALE=prob_scale,
                            USE_IEEE=use_ieee,
                            IS_TEMP_ONE=is_temp_one,
                            NEED_CE=need_ce,
                            HAS_BIAS=has_bias,
                            HAS_QUAD=has_quad,
                            HAS_ZLOSS=has_zloss,
                            NEEDS_DQ=want_dq_pre,
                            USE_TMA=use_tma_w,
                        )
                if has_triton_kd() and x_mm.is_cuda and ((need_kl and K > 0) or (need_ce and safe_t is not None)):
                    sp_bn = 32
                    t_arg = safe_t if safe_t is not None else idx_c[:, 0]
                    _sparse_kd_dx_gather_kernel[(triton.cdiv(N, sp_bn),)](
                        w_mm,
                        w2_mean if has_quad else w_mm,
                        safe_idx_c,
                        b_kl_eff,
                        t_arg,
                        a_ce_eff,
                        dx_fp32,
                        dq_pre_fp32,
                        N,
                        K,
                        D,
                        w_mm.stride(0),
                        w_mm.stride(1),
                        safe_idx_c.stride(0),
                        safe_idx_c.stride(1),
                        b_kl_eff.stride(0),
                        b_kl_eff.stride(1),
                        dx_fp32.stride(0),
                        dx_fp32.stride(1),
                        dq_pre_fp32.stride(0),
                        dq_pre_fp32.stride(1),
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        BLOCK_N=sp_bn,
                        NEED_KL=(need_kl and K > 0),
                        NEED_CE=(need_ce and safe_t is not None),
                        NEEDS_DX=needs_dx,
                        WANT_DQ=want_dq_pre,
                    )
                else:
                    # Sparse top-K contribution: sum_k b_kl_eff[n, k] * W[idx[n, k]]
                    if need_kl and K > 0:
                        sp_chunk = max(1, min(N, (16384 * 8) // max(1, K)))
                        for s0 in range(0, N, sp_chunk):
                            s1 = min(s0 + sp_chunk, N)
                            w_sel = w_mm[safe_idx_c[s0:s1]].float()  # [C, K, D]
                            if needs_dx:
                                dx_fp32[s0:s1].add_(
                                    (b_kl_eff[s0:s1].unsqueeze(-1) * w_sel).sum(dim=1)
                                )
                            if want_dq_pre:
                                w2_sel = (w_sel * w_sel - w2_mean).to(mm_dtype).float()
                                dq_pre_fp32[s0:s1].add_(
                                    (b_kl_eff[s0:s1].unsqueeze(-1) * w2_sel).sum(dim=1)
                                )
                    # Sparse CE target contribution: -a_ce_eff[n] * W[target_n]
                    if need_ce and safe_t is not None:
                        w_t = w_mm.index_select(0, safe_t).float()
                        if needs_dx:
                            dx_fp32.sub_(a_ce_eff.unsqueeze(-1) * w_t)
                        if want_dq_pre:
                            w2_t = (w_t * w_t - w2_mean).to(mm_dtype).float()
                            dq_pre_fp32.sub_(a_ce_eff.unsqueeze(-1) * w2_t)
                if needs_dx:
                    dx = dx_fp32.to(x_dtype)
                if has_quad and want_dq_pre:
                    if needs_dq:
                        dq = (c_det_c * dq_pre_fp32).to(x_dtype)
                    if needs_dc:
                        # g_c = sum_n <q_n, dq_pre[n]> (exact also at c_det == 0).
                        dc = (q_mm.float() * dq_pre_fp32).sum().reshape(()).to(c_det_c.dtype)

            if needs_dw or want_db:
                do_fuse = _quad_dw2_fuse_enabled(has_quad, needs_dw, w_dtype, mm_dtype)
                # Zero-init when dense dw kernel is skipped (sparse scatter uses atomic_add).
                dw_fp32 = (
                    (torch.zeros((V, D), dtype=torch.float32, device=device) if skip_dense else torch.empty((V, D), dtype=torch.float32, device=device))
                    if needs_dw
                    else torch.empty((1, 1), dtype=torch.float32, device=device)
                )
                db_fp32 = (
                    (torch.zeros((V,), dtype=torch.float32, device=device) if skip_dense else torch.empty((V,), dtype=torch.float32, device=device))
                    if want_db
                    else torch.empty((1,), dtype=torch.float32, device=device)
                )
                if not skip_dense:
                    if do_fuse:
                        coef_n = a_kl_eff.clone()
                        if need_kl and K > 0:
                            coef_n = coef_n + b_kl_eff.sum(dim=1)
                        if has_zloss:
                            coef_n = coef_n + z_coeff
                        colsum = (c_det_c * (coef_n.unsqueeze(-1) * q_mm.float()).sum(dim=0)).contiguous()
                    else:
                        colsum = torch.empty((1,), dtype=torch.float32, device=device)
                    dw_ctr = torch.zeros((1,), dtype=torch.int32, device=device)
                    use_pers_dw = _use_persistent_kd_dw(V, device)
                    if use_pers_dw:
                        _dw_sms = 188
                        if torch.cuda.is_available():
                            try:
                                _dw_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
                            except Exception:
                                _dw_sms = 188
                        grid_v = lambda meta: (
                            wave_balanced_kd_dw_grid(V, meta["BLOCK_V"], num_sms=_dw_sms, persistent=True)[0],
                        )
                    else:
                        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
                    _dw_k = globals().get("_linear_kd_dw_kernel")
                    if HAS_TRITON and (_dw_k is None or _dw_k is _CUTLASS_LINEAR_KD_DW_ORIG):
                        _dw_k = cutlass_linear_kd_dw_kernel
                    _dw_k[grid_v](
                        x_mm,
                        w_mm,
                        b_arg,
                        lse2_t,
                        lse2_1,
                        rel_a_kl_arg,
                        rel_a_1,
                        max_s_buf,
                        dw_fp32,
                        db_fp32,
                        q_mm if has_quad else x_mm,
                        w2_mean if has_quad else x_mm,
                        colsum,
                        N,
                        V,
                        D,
                        c_det_c if has_quad else 0.0,
                        x_mm.stride(0),
                        x_mm.stride(1),
                        w_mm.stride(0),
                        w_mm.stride(1),
                        dw_fp32.stride(0),
                        dw_fp32.stride(1),
                        (q_mm.stride(0) if has_quad else x_mm.stride(0)),
                        (q_mm.stride(1) if has_quad else x_mm.stride(1)),
                        inv_t,
                        dw_ctr,
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        EVEN_N=even_n,
                        PROB_SCALE=prob_scale,
                        USE_IEEE=use_ieee,
                        IS_TEMP_ONE=is_temp_one,
                        NEED_CE=need_ce,
                        HAS_BIAS=has_bias,
                        HAS_QUAD=has_quad,
                        HAS_ZLOSS=has_zloss,
                        NEEDS_DW=needs_dw,
                        NEEDS_DB=want_db,
                        FUSE_DW2=do_fuse,
                        USE_TMA=use_tma_xq,
                        PERSISTENT=use_pers_dw,
                    )
                if has_triton_kd() and x_mm.is_cuda and ((need_kl and K > 0) or (need_ce and safe_t is not None)):
                    t_arg = safe_t if safe_t is not None else idx_c[:, 0]
                    _sparse_kd_dw_scatter_kernel[(N,)](
                        x_mm,
                        q_mm if has_quad else x_mm,
                        w_mm,
                        safe_idx_c,
                        b_kl_eff,
                        t_arg,
                        a_ce_eff,
                        dw_fp32,
                        db_fp32,
                        c_det_c if has_quad else 0.0,
                        K,
                        D,
                        x_mm.stride(0),
                        x_mm.stride(1),
                        (q_mm.stride(0) if has_quad else x_mm.stride(0)),
                        (q_mm.stride(1) if has_quad else x_mm.stride(1)),
                        w_mm.stride(0),
                        w_mm.stride(1),
                        safe_idx_c.stride(0),
                        safe_idx_c.stride(1),
                        b_kl_eff.stride(0),
                        b_kl_eff.stride(1),
                        dw_fp32.stride(0),
                        dw_fp32.stride(1),
                        D_PAD=d_pad,
                        EVEN_D=even_d,
                        NEED_KL=(need_kl and K > 0),
                        NEED_CE=(need_ce and safe_t is not None),
                        NEEDS_DW=needs_dw,
                        NEEDS_DB=want_db,
                        DO_FUSE=do_fuse,
                        num_warps=2 if d_pad <= 64 else 4,
                    )
                    if needs_dw:
                        dw = dw_fp32.to(w_dtype)
                    if want_db and bias is not None:
                        db = db_fp32.to(bias.dtype)
                else:
                    if needs_dw:
                        x_fp32 = x_mm.float()
                        if need_kl and K > 0:
                            sp_chunk = max(1, min(N, (16384 * 8) // max(1, K)))
                            for s0 in range(0, N, sp_chunk):
                                s1 = min(s0 + sp_chunk, N)
                                if do_fuse:
                                    # Merged sparse top-K term + its DW2 chain rule:
                                    #   b_kl_eff[n,k] * (x_n + 2*c_det*w[idx[n,k]]*q_n)
                                    w_sel = w_mm[safe_idx_c[s0:s1]].float()  # [C, K, D]
                                    vals = (
                                        b_kl_eff[s0:s1].unsqueeze(-1)
                                        * (
                                            x_fp32[s0:s1].unsqueeze(1)
                                            + 2.0 * c_det_c * w_sel * q_mm[s0:s1].float().unsqueeze(1)
                                        )
                                    ).reshape(-1, D)
                                else:
                                    vals = (b_kl_eff[s0:s1].unsqueeze(-1) * x_fp32[s0:s1].unsqueeze(1)).reshape(-1, D)
                                dw_fp32.index_add_(0, safe_idx_c[s0:s1].reshape(-1), vals)
                        if need_ce and safe_t is not None:
                            if do_fuse:
                                w_t = w_mm.index_select(0, safe_t).float()
                                ce_vals = -(
                                    a_ce_eff.unsqueeze(-1)
                                    * (x_fp32 + 2.0 * c_det_c * w_t * q_mm.float())
                                )
                                dw_fp32.index_add_(0, safe_t, ce_vals)
                            else:
                                dw_fp32.index_add_(0, safe_t, -(a_ce_eff.unsqueeze(-1) * x_fp32))
                        dw = dw_fp32.to(w_dtype)
                    if want_db and bias is not None:
                        if need_kl and K > 0:
                            db_fp32.index_add_(0, safe_idx_c.reshape(-1), b_kl_eff.reshape(-1))
                        if need_ce and safe_t is not None:
                            db_fp32.index_add_(0, safe_t, -a_ce_eff)
                        db = db_fp32.to(bias.dtype)

        grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db, dq, dc, None, None, None)
        return grads[: len(ctx.needs_input_grad)]


def should_use_triton_kd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Return True when the fused L2-streaming Triton Linear-TopK-KD kernel should be used."""
    return (
        has_triton_kd()
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and weight.ndim == 2
        and x.shape[-1] == weight.shape[1]
        and weight.shape[1] <= 256
        and (
            bias is None
            or (bias.is_cuda and bias.device == x.device and bias.ndim == 1 and bias.shape[0] == weight.shape[0])
        )
    )


def triton_topk_kd_loss(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    alpha: float = 0.7,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_emb: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    uniform_tail_bwd: Optional[bool] = None,
    online_fwd_dx: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused L2-streaming Triton Linear-TopK-KD loss with automatic CPU/non-Triton fallback.

    Returns:
        (total_loss, kl_loss, ce_loss)

    `z_loss_weight` adds `z_w * mean_over_valid(logsumexp(z)^2)` on the UNSCALED
    (T=1) student logits to `total_loss` at full weight (not blended by `alpha`).
    `uniform_tail_bwd=True` (or env `TRITON_KD_UNIFORM_TAIL_BWD=1`) opts into `[K1]`
    exact-forward / uniform-tail backward for default E=1 KD.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(
            f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}"
        )
    use_unif_tail = (
        bool(uniform_tail_bwd)
        if uniform_tail_bwd is not None
        else (os.environ.get("TRITON_KD_UNIFORM_TAIL_BWD", "0") == "1")
    )

    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    idx = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1])
    if idx.dtype != torch.long:
        idx = idx.long()
    t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
    t = targets.reshape(-1) if targets is not None else None
    km = kl_mask.reshape(-1).to(dtype=torch.bool, device=x.device) if kl_mask is not None else None
    t_logz = teacher_logZ.reshape(-1).to(dtype=torch.float32, device=x.device) if teacher_logZ is not None else None
    use_quad = quad_emb is not None and c_det is not None
    if use_quad:
        q = quad_emb.reshape(-1, quad_emb.shape[-1])
        if q.shape != x.shape:
            raise ValueError(
                f"quad_emb shape {tuple(q.shape)} != hidden_emb shape {tuple(x.shape)}"
            )
        if not isinstance(c_det, torch.Tensor):
            c_det = torch.tensor(float(c_det), dtype=torch.float32, device=x.device)
    else:
        q = None

    teacher_needs_grad = t_logits.requires_grad or (
        teacher_logZ is not None and teacher_logZ.requires_grad
    )
    if should_use_triton_kd(x, weight, bias=bias) and not teacher_needs_grad:
        use_online_kd = _resolve_kd_online_fwd_dx(online_fwd_dx)
        kl_mean, ce_mean, z_mean = _TritonTopKKDFunction.apply(
            x,
            weight,
            idx,
            t_logits,
            t,
            km,
            t_logz,
            float(temperature),
            float(alpha),
            int(ignore_index),
            bool(tail_bucket),
            str(kl_mode),
            float(skew_alpha),
            bias,
            q,
            c_det,
            float(z_loss_weight),
            bool(use_unif_tail),
            bool(use_online_kd),
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
        return total, kl_mean, ce_mean

    from losses import chunked_topk_kd_loss

    return chunked_topk_kd_loss(
        hidden_emb,
        weight,
        teacher_topk_idx,
        teacher_topk_logits,
        targets=targets,
        temperature=temperature,
        alpha=alpha,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        kl_mask=kl_mask,
        tail_bucket=tail_bucket,
        teacher_logZ=teacher_logZ,
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
        backend="chunked",
        bias=bias,
        quad_emb=quad_emb,
        c_det=c_det,
        z_loss_weight=z_loss_weight,
        uniform_tail_bwd=use_unif_tail,
    )


# ---------------------------------------------------------------------------
# True fused multi-exit (E >= 1) Quad-RBF KD custom_op (v5)
# ---------------------------------------------------------------------------
#
# Mirrors `triton_quad_rbf_multi_cross_entropy` in `triton_ce.py`:
#   - 2D grid (E, cdiv(N, BLOCK_N)) for fwd and dx (streams W through L2 once)
#   - Single shared [N, K] top-K gather across exits (BLOCK_N=32, BLOCK_K<=16)
#   - 1-pass fused Triton `compute_topk_kd_stats` epilogue
#   - 1D V-parallel dw with E-inner loop over resident w_tile accumulating into
#     a SINGLE shared `dw_fp32` (-127 MB at E=3, -382 MB at E=7)
#   - Wrapped in `@torch.library.custom_op` for 0 torch.compile graph breaks.


def _compute_topk_kd_stats_multi(
    s_topk_logits: torch.Tensor,
    lse2_t: torch.Tensor,
    topk_logits: torch.Tensor,
    temperature: float,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(kl_per_tok [E, N], a_kl [E, N], b_kl [E, N, K])` across E exits.

    Uses the 1-pass fused Triton epilogue `_fused_topk_kd_stats_kernel` on CUDA
    when Triton is available and K <= 128; otherwise batches `compute_topk_kd_stats`
    in fp32.
    """
    _ensure_triton_tma_allocator_kd()
    E, N, K = s_topk_logits.shape
    device = s_topk_logits.device
    if N == 0 or K == 0:
        return (
            torch.zeros((E, N), dtype=torch.float32, device=device),
            torch.zeros((E, N), dtype=torch.float32, device=device),
            torch.zeros((E, N, K), dtype=torch.float32, device=device),
        )
    use_tail = bool(tail_bucket) and (float(temperature) == 1.0 or teacher_logZ is not None)
    if (
        has_triton_kd()
        and s_topk_logits.is_cuda
        and lse2_t.is_cuda
        and topk_logits.is_cuda
        and (teacher_logZ is None or teacher_logZ.is_cuda)
        and K <= 128
    ):
        s_c = s_topk_logits.float().contiguous()
        lse_c = lse2_t.float().contiguous()
        tl_c = topk_logits.float().contiguous()
        has_tz = teacher_logZ is not None
        tz_c = teacher_logZ.float().contiguous() if has_tz else lse_c
        kl_out = torch.empty((E, N), dtype=torch.float32, device=device)
        a_out = torch.empty((E, N), dtype=torch.float32, device=device)
        b_out = torch.empty((E, N, K), dtype=torch.float32, device=device)
        block_k = _next_pow2(K)
        block_n = 64 if block_k <= 32 else 32
        inv_t = 1.0 / float(temperature)
        t2 = float(temperature) * float(temperature)
        mode_id = _KL_MODE_TO_ID[kl_mode]
        _fused_topk_kd_stats_kernel[(E, triton.cdiv(N, block_n))](
            s_c, lse_c, tl_c, tz_c, kl_out, a_out, b_out,
            N, K,
            s_c.stride(0), s_c.stride(1), s_c.stride(2),
            lse_c.stride(0),
            tl_c.stride(0), tl_c.stride(1),
            kl_out.stride(0),
            b_out.stride(0), b_out.stride(1), b_out.stride(2),
            inv_t, t2, float(skew_alpha),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            USE_TAIL=use_tail,
            HAS_TEACHER_LOGZ=has_tz,
            KL_MODE=mode_id,
        )
        return kl_out, a_out, b_out

    ln2 = 0.6931471805599453
    lse_t_nat = (lse2_t.float() * ln2).reshape(E * N)
    s_flat = s_topk_logits.float().reshape(E * N, K)
    tl_flat = topk_logits.unsqueeze(0).expand(E, N, K).reshape(E * N, K)
    tz_flat = (
        teacher_logZ.unsqueeze(0).expand(E, N).reshape(E * N)
        if teacher_logZ is not None
        else None
    )
    kl_f, a_f, b_f = compute_topk_kd_stats(
        s_topk_logits=s_flat,
        lse_t=lse_t_nat,
        topk_logits=tl_flat,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=tz_flat,
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
    )
    return kl_f.reshape(E, N), a_f.reshape(E, N), b_f.reshape(E, N, K)


def _tiled_multi_kd_fwd_cpu(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    idx_c: torch.Tensor,
    t_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor],
    q_all: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    z_loss_weight: float,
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
]:
    """Graph-free exact CPU/non-Triton multi-exit KD forward inside custom_op."""
    E, N, D = x_all.shape
    V, _ = weight.shape
    K = idx_c.shape[1]
    device = x_all.device
    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    z_w = float(z_loss_weight)
    has_zloss = z_w != 0.0
    is_temp_one = float(temperature) == 1.0
    need_lse2_1 = (not is_temp_one) and (need_ce or has_zloss)
    skip_dense = can_skip_dense_kd(
        kl_mode=kl_mode,
        tail_bucket=tail_bucket,
        temperature=temperature,
        teacher_logZ=teacher_logZ,
        has_targets=has_targets,
        alpha=alpha,
        z_loss_weight=z_w,
    )
    has_quad = q_all is not None and c_det is not None

    if N == 0 or V == 0:
        return (
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device) if need_lse2_1 else torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((E, N, K), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x_all[0], weight)
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    b_f = bias.float() if bias is not None else None
    if has_quad:
        q_mm = (q_all if q_all.dtype == mm_dtype else q_all.to(mm_dtype)).contiguous()
        w_f = w_mm.float()
        w2_mm = (w_f * w_f - w2_mean.unsqueeze(0)).to(mm_dtype)
        c_f = float(c_det.float())
    else:
        q_mm = None
        w2_mm = None
        c_f = 0.0

    inv_t = 1.0 / float(temperature)
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous() if has_targets else None
    if has_targets:
        ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
    else:
        ce_valid = None
        safe_t = None

    in_bounds = (idx_c >= 0) & (idx_c < V)
    safe_idx = torch.where(in_bounds, idx_c, torch.zeros_like(idx_c))

    lse2_t = torch.empty((E, N), dtype=torch.float32, device=device)
    lse2_1 = (
        torch.empty((E, N), dtype=torch.float32, device=device)
        if need_lse2_1
        else torch.empty((0,), dtype=torch.float32, device=device)
    )
    s_topk = torch.zeros((E, N, K), dtype=torch.float32, device=device)
    ce_loss_tok = torch.zeros((E, N), dtype=torch.float32, device=device)

    chunk = 1024
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        idx_s = safe_idx[s0:s1]
        ib_s = in_bounds[s0:s1]
        for e in range(E):
            logits = F.linear(x_mm[e, s0:s1], w_mm).float()
            if has_quad:
                logits = logits + c_f * F.linear(q_mm[e, s0:s1], w2_mm).float()
            if b_f is not None:
                logits = logits + b_f.unsqueeze(0)
            lse_t_s = torch.logsumexp(logits * inv_t, dim=-1)
            lse2_t[e, s0:s1] = lse_t_s * log2e
            if K > 0:
                gathered = logits.gather(-1, idx_s)
                s_topk[e, s0:s1] = torch.where(ib_s, gathered, torch.zeros_like(gathered))
            if need_ce or has_zloss:
                lse_1_s = lse_t_s if is_temp_one else torch.logsumexp(logits, dim=-1)
                if need_ce:
                    t_logit = logits.gather(-1, safe_t[s0:s1].unsqueeze(-1)).squeeze(-1)
                    ce_v_s = ce_valid[s0:s1]
                    ce_loss_tok[e, s0:s1] = torch.where(ce_v_s, lse_1_s - t_logit, torch.zeros_like(lse_1_s))
                    if need_lse2_1:
                        lse2_1[e, s0:s1] = torch.where(ce_v_s, lse_1_s * log2e, torch.full_like(lse_1_s, float("inf")))
                elif need_lse2_1:
                    lse2_1[e, s0:s1] = lse_1_s * log2e

    kl_per_tok, a_kl, b_kl = _compute_topk_kd_stats_multi(
        s_topk_logits=s_topk,
        lse2_t=lse2_t,
        topk_logits=t_logits,
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=teacher_logZ,
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
    )

    if has_targets:
        kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
        ce_denom = ce_valid.sum().to(torch.float32).clamp(min=1.0)
        kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
        kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
        ce_sums = ce_loss_tok.sum(dim=1) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)
    else:
        kl_valid = kl_mask if kl_mask is not None else None
        ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
        if kl_valid is not None:
            kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
            kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
        else:
            kl_denom = ce_denom.clone()
            kl_sums = kl_per_tok.sum(dim=1)
        ce_sums = torch.zeros((E,), dtype=torch.float32, device=device)

    if has_zloss:
        if has_targets:
            z_valid = ce_valid
        elif kl_mask is not None:
            z_valid = kl_mask
        else:
            z_valid = torch.ones((N,), dtype=torch.bool, device=device)
        z_denom = z_valid.sum().to(torch.float32).clamp(min=1.0)
        lse2_1_eff = lse2_1 if need_lse2_1 else lse2_t
        lse_nat = lse2_1_eff * ln2
        z_sq = torch.where(z_valid.unsqueeze(0), lse_nat * lse_nat, torch.zeros_like(lse_nat))
        z_means = (z_w * z_sq.sum(dim=1)) / z_denom
    else:
        z_means = torch.zeros((E,), dtype=torch.float32, device=device)

    return (
        kl_sums / kl_denom,
        ce_sums / ce_denom,
        z_means,
        lse2_t,
        lse2_1,
        a_kl,
        b_kl,
        kl_denom,
        ce_denom,
    )


def _tiled_multi_kd_bwd_cpu(
    grad_kl: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_z: torch.Tensor,
    x_all: torch.Tensor,
    weight: torch.Tensor,
    idx_c: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl: torch.Tensor,
    b_kl: torch.Tensor,
    kl_denom: torch.Tensor,
    ce_denom: torch.Tensor,
    temperature: float,
    alpha: float,
    ignore_index: int,
    z_loss_weight: float,
    has_grad_kl: bool,
    has_grad_ce: bool,
    has_grad_z: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    needs_dq: bool,
    needs_dc: bool,
    bias: Optional[torch.Tensor],
    q_all: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Graph-free exact CPU/non-Triton multi-exit KD backward inside custom_op."""
    E, N, D = x_all.shape
    V, _ = weight.shape
    K = idx_c.shape[1]
    device = x_all.device
    has_quad = q_all is not None and c_det is not None
    b_dtype = bias.dtype if bias is not None else weight.dtype
    q_dtype = q_all.dtype if q_all is not None else x_all.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    want_db = bool(needs_db and bias is not None)
    want_dq = bool(needs_dq and has_quad)
    want_dc = bool(needs_dc and has_quad)

    if N == 0 or V == 0 or not (needs_dx or needs_dw or want_db or want_dq or want_dc):
        return (
            torch.zeros_like(x_all) if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias) if want_db else torch.empty((0,), dtype=b_dtype, device=device),
            torch.zeros_like(q_all) if want_dq else torch.empty((0,), dtype=q_dtype, device=device),
            torch.zeros_like(c_det) if want_dc else torch.empty((0,), dtype=c_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(x_all[0], weight)
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    b_f = bias.float() if bias is not None else None
    if has_quad:
        q_mm = (q_all if q_all.dtype == mm_dtype else q_all.to(mm_dtype)).contiguous()
        w_f = w_mm.float()
        w2_mm = (w_f * w_f - w2_mean.unsqueeze(0)).to(mm_dtype)
        w2_f = w2_mm.float()
        c_det_c = c_det.float().reshape(())
        c_f = float(c_det_c)
    else:
        q_mm = None
        w_f = w_mm.float()
        w2_mm = None
        w2_f = None
        c_det_c = None
        c_f = 0.0

    is_temp_one = float(temperature) == 1.0
    inv_t = 1.0 / float(temperature)
    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0) and bool(has_grad_ce)
    need_kl = bool(has_grad_kl)
    z_w = float(z_loss_weight)
    has_zloss = (z_w != 0.0) and bool(has_grad_z)
    ln2 = 0.6931471805599453

    kl_scales = (grad_kl.float() * (float(temperature) / kl_denom)) if need_kl else torch.zeros((E,), dtype=torch.float32, device=device)
    ce_scales = (grad_ce.float() / ce_denom) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)

    if has_targets:
        t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
        ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
        ce_valid_f = ce_valid.to(torch.float32)
        kl_valid_f = kl_valid.to(torch.float32)
        safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
        z_valid_f = ce_valid_f
    else:
        ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
        kl_valid_f = kl_mask.to(torch.float32) if kl_mask is not None else torch.ones((N,), dtype=torch.float32, device=device)
        safe_t = None
        z_valid_f = kl_valid_f

    idx_valid = (idx_c >= 0) & (idx_c < V)
    safe_idx_c = idx_c.clamp(0, max(V - 1, 0))
    a_kl_eff = kl_valid_f.unsqueeze(0) * a_kl.float() * kl_scales.unsqueeze(1)
    a_ce_eff = (ce_valid_f.unsqueeze(0) * ce_scales.unsqueeze(1)) if need_ce else torch.zeros((E, N), dtype=torch.float32, device=device)
    b_kl_eff = kl_valid_f.unsqueeze(0).unsqueeze(-1) * b_kl.float() * idx_valid.to(torch.float32).unsqueeze(0) * kl_scales.unsqueeze(1).unsqueeze(-1)

    if has_zloss:
        z_denom = z_valid_f.sum().clamp(min=1.0)
        z_scales = grad_z.float() / z_denom
        lse2_1_eff = lse2_1 if lse2_1.numel() > 0 else lse2_t
        lse_nat = lse2_1_eff.float() * ln2
        z_coeff = torch.where(
            z_valid_f.unsqueeze(0) > 0,
            2.0 * z_w * lse_nat * z_scales.unsqueeze(1),
            torch.zeros_like(lse_nat),
        )
    else:
        z_coeff = torch.zeros((E, N), dtype=torch.float32, device=device)

    want_dq_pre = has_quad and (want_dq or want_dc)
    dx_fp32 = torch.zeros((E, N, D), dtype=torch.float32, device=device) if needs_dx else None
    dq_pre_fp32 = torch.zeros((E, N, D), dtype=torch.float32, device=device) if want_dq_pre else None
    dw_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if needs_dw else None
    dw2_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device) if (needs_dw and has_quad) else None
    db_fp32 = torch.zeros((V,), dtype=torch.float32, device=device) if want_db else None

    chunk = 1024
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        idx_s = safe_idx_c[s0:s1]
        t_s = safe_t[s0:s1] if safe_t is not None else None
        for e in range(E):
            logits = F.linear(x_mm[e, s0:s1], w_mm).float()
            if has_quad:
                logits = logits + c_f * F.linear(q_mm[e, s0:s1], w2_mm).float()
            if b_f is not None:
                logits = logits + b_f.unsqueeze(0)

            p_t = F.softmax(logits * inv_t, dim=-1)
            if is_temp_one:
                a_total = a_kl_eff[e, s0:s1] + a_ce_eff[e, s0:s1] + z_coeff[e, s0:s1]
                coeff = a_total.unsqueeze(-1) * p_t
            else:
                coeff = a_kl_eff[e, s0:s1].unsqueeze(-1) * p_t
                if need_ce or has_zloss:
                    p_1 = F.softmax(logits, dim=-1)
                    coeff = coeff + (a_ce_eff[e, s0:s1] + z_coeff[e, s0:s1]).unsqueeze(-1) * p_1

            if need_kl and K > 0:
                coeff.scatter_add_(1, idx_s, b_kl_eff[e, s0:s1])
            if need_ce and t_s is not None:
                coeff.scatter_add_(1, t_s.unsqueeze(1), -a_ce_eff[e, s0:s1].unsqueeze(1))

            if needs_dx:
                dx_fp32[e, s0:s1] = coeff @ w_f
            if want_dq_pre:
                dq_pre_fp32[e, s0:s1] = coeff @ w2_f
            if needs_dw:
                dw_fp32.add_(coeff.t() @ x_mm[e, s0:s1].float())
                if has_quad:
                    dw2_fp32.add_(coeff.t() @ q_mm[e, s0:s1].float())
            if want_db:
                db_fp32.add_(coeff.sum(dim=0))

    if needs_dw and has_quad:
        g_w2 = c_det_c * dw2_fp32
        colsum = g_w2.sum(dim=0, keepdim=True)
        dw_fp32 = dw_fp32 + 2.0 * w_f * g_w2 - (2.0 / float(V)) * w_f * colsum

    g_x = dx_fp32.to(x_all.dtype).contiguous() if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device)
    g_w = dw_fp32.to(weight.dtype).contiguous() if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
    g_b = db_fp32.to(b_dtype).contiguous() if want_db else torch.empty((0,), dtype=b_dtype, device=device)
    g_q = (c_det_c * dq_pre_fp32).to(q_dtype).contiguous() if want_dq else torch.empty((0,), dtype=q_dtype, device=device)
    g_c = (
        (q_mm.float() * dq_pre_fp32).sum().reshape(c_det.shape).to(c_dtype).contiguous()
        if want_dc
        else torch.empty((0,), dtype=c_dtype, device=device)
    )
    return g_x, g_w, g_b, g_q, g_c


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_kd_fwd", mutates_args=())
def _triton_multi_quad_rbf_kd_fwd_op(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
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
]:
    """Fused multi-exit Quad-RBF KD forward custom_op (0 torch.compile graph breaks)."""
    _ensure_triton_tma_allocator_kd()
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    if x_all.ndim != 3:
        raise ValueError(f"Expected 3D x_all [E, N, D], got {tuple(x_all.shape)}")
    E, N, D = x_all.shape
    V, W_D = weight.shape
    if D != W_D:
        raise ValueError(f"Embedding dim mismatch: x_all D={D} vs weight D={W_D}")
    K = topk_idx.shape[1]
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != V):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={V}")
    has_quad = quad_embs is not None and c_det is not None
    if has_quad and quad_embs.shape != x_all.shape:
        raise ValueError(f"quad_embs shape {tuple(quad_embs.shape)} != x_all shape {tuple(x_all.shape)}")

    device = x_all.device
    idx_c = (topk_idx if topk_idx.dtype == torch.long else topk_idx.long()).contiguous()
    use_cuda_triton = (
        should_use_triton_kd(x_all[0], weight, bias=bias)
        and topk_idx.device == device
        and topk_logits.device == device
        and (targets is None or targets.device == device)
        and (kl_mask is None or kl_mask.device == device)
        and (teacher_logZ is None or teacher_logZ.device == device)
        and (not has_quad or (quad_embs.device == device and c_det.device == device))
    )
    if not use_cuda_triton:
        return _tiled_multi_kd_fwd_cpu(
            x_all, weight, idx_c, topk_logits, targets, kl_mask, teacher_logZ,
            float(temperature), float(alpha), int(ignore_index), bool(tail_bucket),
            str(kl_mode), float(skew_alpha), bias, quad_embs, c_det, float(z_loss_weight),
        )

    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    z_w = float(z_loss_weight)
    has_zloss = z_w != 0.0
    is_temp_one = float(temperature) == 1.0
    need_lse2_1 = (not is_temp_one) and (need_ce or has_zloss)
    skip_dense = can_skip_dense_kd(
        kl_mode=kl_mode,
        tail_bucket=tail_bucket,
        temperature=temperature,
        teacher_logZ=teacher_logZ,
        has_targets=has_targets,
        alpha=alpha,
        z_loss_weight=z_w,
    )

    if N == 0 or V == 0:
        return (
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device) if need_lse2_1 else torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((E, N, K), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x_all[0], weight)
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    if has_quad:
        q_mm = (quad_embs if quad_embs.dtype == mm_dtype else quad_embs.to(mm_dtype)).contiguous()
        c_det_c = c_det.float().contiguous()
        q_arg = q_mm
        w2m_arg = w2_mean
    else:
        q_arg = x_mm
        w2m_arg = x_mm
        c_det_c = None
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    inv_t = 1.0 / float(temperature)
    t_c = (
        (targets if targets.dtype == torch.long else targets.long()).contiguous()
        if has_targets
        else torch.empty((1,), dtype=torch.long, device=device)
    )

    d_pad = max(16, _next_pow2(D))
    use_ieee = mm_dtype == torch.float32
    elem_bytes = 4 if use_ieee else 2
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
    use_tma_w = _can_use_tma_kd(device, w_mm, D, d_pad, elem_bytes)

    lse2_t = (
        torch.zeros((E, N), dtype=torch.float32, device=device)
        if skip_dense
        else torch.empty((E, N), dtype=torch.float32, device=device)
    )
    lse2_1 = (
        torch.empty((E, N), dtype=torch.float32, device=device)
        if (need_lse2_1 and not skip_dense)
        else torch.empty((0,), dtype=torch.float32, device=device)
    )
    lse2_1_arg = lse2_1 if (need_lse2_1 and not skip_dense) else lse2_t
    ce_loss_tok = (
        torch.empty((E, N), dtype=torch.float32, device=device)
        if need_ce
        else torch.empty((1, 1), dtype=torch.float32, device=device)
    )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        if not skip_dense:
            grid_en = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
            _multi_quad_rbf_kd_fwd_kernel[grid_en](
                x_mm, w_mm, b_arg, t_c, lse2_t, lse2_1_arg, ce_loss_tok, q_arg, w2m_arg,
                N, V, D,
                c_det_c if has_quad else 0.0,
                x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                w_mm.stride(0), w_mm.stride(1),
                q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                lse2_t.stride(0), ce_loss_tok.stride(0),
                inv_t, int(ignore_index),
                E_EXITS=E,
                D_PAD=d_pad,
                EVEN_D=even_d,
                EVEN_V=even_v,
                USE_IEEE=use_ieee,
                IS_TEMP_ONE=is_temp_one,
                NEED_CE=need_ce,
                HAS_BIAS=has_bias,
                HAS_QUAD=has_quad,
                HAS_ZLOSS=has_zloss,
                USE_TMA=use_tma_w,
            )

        s_topk_logits = torch.empty((E, N, K), dtype=torch.float32, device=device)
        if K > 0:
            gather_bn, gather_bk, gather_nw = _choose_vec_gather_tile(K, d_pad)
            _multi_gather_topk_logits_kernel[(triton.cdiv(N, gather_bn),)](
                x_mm, w_mm, b_arg, idx_c, s_topk_logits, q_arg, w2m_arg,
                N, V, K, D,
                c_det_c if has_quad else 0.0,
                x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                w_mm.stride(0), w_mm.stride(1),
                q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                idx_c.stride(0), idx_c.stride(1),
                s_topk_logits.stride(0), s_topk_logits.stride(1), s_topk_logits.stride(2),
                E_EXITS=E,
                D_PAD=d_pad,
                EVEN_D=even_d,
                HAS_BIAS=has_bias,
                HAS_QUAD=has_quad,
                BLOCK_N=gather_bn,
                BLOCK_K=gather_bk,
                num_warps=gather_nw,
            )

        kl_per_tok, a_kl, b_kl = _compute_topk_kd_stats_multi(
            s_topk_logits=s_topk_logits,
            lse2_t=lse2_t,
            topk_logits=topk_logits,
            temperature=temperature,
            tail_bucket=tail_bucket,
            teacher_logZ=teacher_logZ,
            kl_mode=kl_mode,
            skew_alpha=skew_alpha,
        )

        ln2 = 0.6931471805599453
        if has_targets:
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
            ce_denom = ce_valid.sum().to(torch.float32).clamp(min=1.0)
            kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
            kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
            ce_sums = ce_loss_tok.sum(dim=1) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)
        else:
            kl_valid = kl_mask if kl_mask is not None else None
            ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
            if kl_valid is not None:
                kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
                kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
            else:
                kl_denom = ce_denom.clone()
                kl_sums = kl_per_tok.sum(dim=1)
            ce_sums = torch.zeros((E,), dtype=torch.float32, device=device)

        if has_zloss:
            if has_targets:
                z_valid = ce_valid
            elif kl_mask is not None:
                z_valid = kl_mask
            else:
                z_valid = torch.ones((N,), dtype=torch.bool, device=device)
            z_denom = z_valid.sum().to(torch.float32).clamp(min=1.0)
            lse_nat = (lse2_1 if need_lse2_1 else lse2_t) * ln2
            z_sq = torch.where(z_valid.unsqueeze(0), lse_nat * lse_nat, torch.zeros_like(lse_nat))
            z_means = (z_w * z_sq.sum(dim=1)) / z_denom
        else:
            z_means = torch.zeros((E,), dtype=torch.float32, device=device)

    return kl_sums / kl_denom, ce_sums / ce_denom, z_means, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom


@_triton_multi_quad_rbf_kd_fwd_op.register_fake
def _triton_multi_quad_rbf_kd_fwd_fake(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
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
]:
    E, N, _ = x_all.shape
    K = topk_idx.shape[1]
    dev = x_all.device
    need_ce = (targets is not None) and (float(alpha) < 1.0)
    need_lse2_1 = (float(temperature) != 1.0) and (need_ce or float(z_loss_weight) != 0.0)
    return (
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev) if need_lse2_1 else torch.empty((0,), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev),
        torch.empty((E, N, K), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_kd_bwd", mutates_args=())
def _triton_multi_quad_rbf_kd_bwd_op(
    grad_kl: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_z: torch.Tensor,
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl: torch.Tensor,
    b_kl: torch.Tensor,
    kl_denom: torch.Tensor,
    ce_denom: torch.Tensor,
    temperature: float,
    alpha: float,
    ignore_index: int,
    z_loss_weight: float,
    has_grad_kl: bool,
    has_grad_ce: bool,
    has_grad_z: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    needs_dq: bool,
    needs_dc: bool,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    skip_dense: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused multi-exit Quad-RBF KD backward custom_op (single shared dw_fp32)."""
    _ensure_triton_tma_allocator_kd()
    E, N, D = x_all.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x_all.device
    has_quad = quad_embs is not None and c_det is not None
    b_dtype = bias.dtype if bias is not None else weight.dtype
    q_dtype = quad_embs.dtype if quad_embs is not None else x_all.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    want_db = bool(needs_db and bias is not None)
    want_dq = bool(needs_dq and has_quad)
    want_dc = bool(needs_dc and has_quad)
    idx_c = (topk_idx if topk_idx.dtype == torch.long else topk_idx.long()).contiguous()

    use_cuda_triton = (
        should_use_triton_kd(x_all[0], weight, bias=bias)
        and topk_idx.device == device
        and (targets is None or targets.device == device)
        and (kl_mask is None or kl_mask.device == device)
        and (not has_quad or (quad_embs.device == device and c_det.device == device))
    )
    if not use_cuda_triton:
        return _tiled_multi_kd_bwd_cpu(
            grad_kl, grad_ce, grad_z, x_all, weight, idx_c, targets, kl_mask,
            lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
            float(temperature), float(alpha), int(ignore_index), float(z_loss_weight),
            bool(has_grad_kl), bool(has_grad_ce), bool(has_grad_z),
            bool(needs_dx), bool(needs_dw), bool(needs_db), bool(needs_dq), bool(needs_dc),
            bias, quad_embs, c_det,
        )

    if N == 0 or V == 0 or not (needs_dx or needs_dw or want_db or want_dq or want_dc):
        return (
            torch.zeros_like(x_all) if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias) if want_db else torch.empty((0,), dtype=b_dtype, device=device),
            torch.zeros_like(quad_embs) if want_dq else torch.empty((0,), dtype=q_dtype, device=device),
            torch.zeros_like(c_det) if want_dc else torch.empty((0,), dtype=c_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(x_all[0], weight)
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    if has_quad:
        q_mm = (quad_embs if quad_embs.dtype == mm_dtype else quad_embs.to(mm_dtype)).contiguous()
        c_det_c = c_det.float().contiguous()
    else:
        q_mm = None
        c_det_c = None

    is_temp_one = float(temperature) == 1.0
    inv_t = 1.0 / float(temperature)
    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0) and bool(has_grad_ce)
    need_kl = bool(has_grad_kl)
    z_w = float(z_loss_weight)
    has_zloss = (z_w != 0.0) and bool(has_grad_z)
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    lse2_t_c = lse2_t.contiguous()
    lse2_1_c = lse2_1.contiguous() if lse2_1.numel() > 0 else lse2_t_c

    with torch.amp.autocast(device_type=device.type, enabled=False):
        kl_scales = (grad_kl.float() * (float(temperature) / kl_denom)) if need_kl else torch.zeros((E,), dtype=torch.float32, device=device)
        ce_scales = (grad_ce.float() / ce_denom) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)

        if has_targets:
            t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
            ce_valid_f = ce_valid.to(torch.float32)
            kl_valid_f = kl_valid.to(torch.float32)
            safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
            z_valid_f = ce_valid_f
        else:
            ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
            kl_valid_f = kl_mask.to(torch.float32) if kl_mask is not None else torch.ones((N,), dtype=torch.float32, device=device)
            safe_t = None
            z_valid_f = kl_valid_f

        idx_valid = (idx_c >= 0) & (idx_c < V)
        safe_idx_c = idx_c.clamp(0, max(V - 1, 0))
        a_kl_eff = (kl_valid_f.unsqueeze(0) * a_kl.float() * kl_scales.unsqueeze(1)).contiguous()
        a_ce_eff = (
            (ce_valid_f.unsqueeze(0) * ce_scales.unsqueeze(1)).contiguous()
            if need_ce
            else torch.zeros((E, N), dtype=torch.float32, device=device)
        )
        b_kl_eff = (
            kl_valid_f.unsqueeze(0).unsqueeze(-1)
            * b_kl.float()
            * idx_valid.to(torch.float32).unsqueeze(0)
            * kl_scales.unsqueeze(1).unsqueeze(-1)
        ).contiguous()

        if has_zloss:
            z_denom = z_valid_f.sum().clamp(min=1.0)
            z_scales = grad_z.float() / z_denom
            ln2 = 0.6931471805599453
            lse_nat = lse2_1_c * ln2
            z_coeff = torch.where(
                z_valid_f.unsqueeze(0) > 0,
                2.0 * z_w * lse_nat * z_scales.unsqueeze(1),
                torch.zeros_like(lse_nat),
            ).contiguous()
        else:
            z_coeff = torch.zeros((E, N), dtype=torch.float32, device=device)

        max_s = torch.maximum(
            torch.maximum(a_kl_eff.abs().max(), a_ce_eff.abs().max()),
            z_coeff.abs().max(),
        ).clamp(min=1e-30)
        rel_a_kl = (a_kl_eff / max_s).contiguous()
        rel_a_ce = (a_ce_eff / max_s).contiguous()
        rel_z = (z_coeff / max_s).contiguous()
        rel_a_1 = (rel_a_ce + rel_z).contiguous()
        rel_a_kl_arg = (rel_a_kl + rel_a_1).contiguous() if is_temp_one else rel_a_kl
        max_s_buf = max_s.reshape(1).contiguous()

        d_pad = max(16, _next_pow2(D))
        use_ieee = mm_dtype == torch.float32
        elem_bytes = 4 if use_ieee else 2
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        even_d = D == d_pad
        even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
        even_n = _even_divisible(N, _config_axis_values(_KD_DW_CONFIGS, "BLOCK_N"))
        use_tma_w = _can_use_tma_kd(device, w_mm, D, d_pad, elem_bytes)
        use_tma_xq = (
            _can_use_tma_kd(device, x_mm, D, d_pad, elem_bytes)
            and ((not has_quad) or _can_use_tma_kd(device, q_mm, D, d_pad, elem_bytes))
        )
        do_skip_dense = bool(skip_dense) and (not need_ce) and (not has_zloss)

        want_dq_pre = has_quad and (want_dq or want_dc)
        if needs_dx or want_dq_pre:
            dx_fp32 = (
                torch.zeros((E, N, D), dtype=torch.float32, device=device)
                if do_skip_dense
                else torch.empty((E, N, D), dtype=torch.float32, device=device)
            )
            dq_pre_fp32 = (
                (torch.zeros((E, N, D), dtype=torch.float32, device=device) if do_skip_dense else torch.empty((E, N, D), dtype=torch.float32, device=device))
                if want_dq_pre
                else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            )
            q_arg = q_mm if has_quad else x_mm
            if not do_skip_dense:
                grid_en = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
                cutlass_multi_quad_rbf_kd_dx_kernel[grid_en](
                    x_mm, w_mm, b_arg, lse2_t_c, lse2_1_c, rel_a_kl_arg, rel_a_1,
                    w2_mean if has_quad else x_mm,
                    max_s_buf, dx_fp32, dq_pre_fp32, q_arg,
                    N, V, D,
                    c_det_c if has_quad else 0.0,
                    x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                    w_mm.stride(0), w_mm.stride(1),
                    dx_fp32.stride(0), dx_fp32.stride(1), dx_fp32.stride(2),
                    dq_pre_fp32.stride(0), dq_pre_fp32.stride(1), dq_pre_fp32.stride(2),
                    q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                    lse2_t_c.stride(0),
                    inv_t,
                    E_EXITS=E,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    EVEN_V=even_v,
                    PROB_SCALE=prob_scale,
                    USE_IEEE=use_ieee,
                    IS_TEMP_ONE=is_temp_one,
                    NEED_CE=need_ce,
                    HAS_BIAS=has_bias,
                    HAS_QUAD=has_quad,
                    HAS_ZLOSS=has_zloss,
                    NEEDS_DQ=want_dq_pre,
                    USE_TMA=use_tma_w,
                )
            if (need_kl and K > 0) or (need_ce and safe_t is not None):
                sp_bn = 32
                t_arg = safe_t if safe_t is not None else idx_c[:, 0]
                _multi_sparse_kd_dx_gather_kernel[(triton.cdiv(N, sp_bn),)](
                    w_mm,
                    w2_mean if has_quad else w_mm,
                    safe_idx_c,
                    b_kl_eff,
                    t_arg,
                    a_ce_eff,
                    dx_fp32,
                    dq_pre_fp32,
                    N, V, K, D,
                    w_mm.stride(0), w_mm.stride(1),
                    safe_idx_c.stride(0), safe_idx_c.stride(1),
                    b_kl_eff.stride(0), b_kl_eff.stride(1), b_kl_eff.stride(2),
                    a_ce_eff.stride(0),
                    dx_fp32.stride(0), dx_fp32.stride(1), dx_fp32.stride(2),
                    dq_pre_fp32.stride(0), dq_pre_fp32.stride(1), dq_pre_fp32.stride(2),
                    E_EXITS=E,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    BLOCK_N=sp_bn,
                    NEED_KL=(need_kl and K > 0),
                    NEED_CE=(need_ce and safe_t is not None),
                    NEEDS_DX=needs_dx,
                    WANT_DQ=want_dq_pre,
                )
            g_x = dx_fp32.to(x_all.dtype).contiguous() if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device)
            g_q = (c_det_c * dq_pre_fp32).to(q_dtype).contiguous() if want_dq else torch.empty((0,), dtype=q_dtype, device=device)
            g_c = (
                (q_mm.float() * dq_pre_fp32).sum().reshape(c_det.shape).to(c_dtype).contiguous()
                if want_dc
                else torch.empty((0,), dtype=c_dtype, device=device)
            )
        else:
            g_x = torch.empty((0,), dtype=x_all.dtype, device=device)
            g_q = torch.empty((0,), dtype=q_dtype, device=device)
            g_c = torch.empty((0,), dtype=c_dtype, device=device)

        if needs_dw or want_db:
            do_fuse = _quad_dw2_fuse_enabled(has_quad, needs_dw, weight.dtype, mm_dtype)
            # Single shared dw_fp32 / db_fp32 across ALL E exits (-127 MB at E=3, -382 MB at E=7).
            # Zero-init when dense dw kernel is skipped (sparse scatter accumulates via atomic_add).
            dw_fp32 = (
                (torch.zeros((V, D), dtype=torch.float32, device=device) if do_skip_dense else torch.empty((V, D), dtype=torch.float32, device=device))
                if needs_dw
                else torch.empty((1, 1), dtype=torch.float32, device=device)
            )
            db_fp32 = (
                (torch.zeros((V,), dtype=torch.float32, device=device) if do_skip_dense else torch.empty((V,), dtype=torch.float32, device=device))
                if want_db
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            q_arg = q_mm if has_quad else x_mm
            if not do_skip_dense:
                if do_fuse:
                    coef_en = a_kl_eff.clone()
                    if need_kl and K > 0:
                        coef_en = coef_en + b_kl_eff.sum(dim=2)
                    if has_zloss:
                        coef_en = coef_en + z_coeff
                    colsum = (c_det_c * (coef_en.unsqueeze(-1) * q_mm.float()).sum(dim=(0, 1))).contiguous()
                else:
                    colsum = torch.empty((1,), dtype=torch.float32, device=device)
                dw_ctr = torch.zeros((1,), dtype=torch.int32, device=device)
                use_pers_dw = _use_persistent_kd_dw(V, device)
                if use_pers_dw:
                    _dw_sms = 188
                    if torch.cuda.is_available():
                        try:
                            _dw_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
                        except Exception:
                            _dw_sms = 188
                    grid_v = lambda meta: (
                        wave_balanced_kd_dw_grid(V, meta["BLOCK_V"], num_sms=_dw_sms, persistent=True)[0],
                    )
                else:
                    grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
                cutlass_multi_quad_rbf_kd_dw_kernel[grid_v](
                    x_mm, w_mm, b_arg, lse2_t_c, lse2_1_c, rel_a_kl_arg, rel_a_1,
                    max_s_buf, dw_fp32, db_fp32, q_arg,
                    w2_mean if has_quad else x_mm,
                    colsum,
                    N, V, D,
                    c_det_c if has_quad else 0.0,
                    x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                    w_mm.stride(0), w_mm.stride(1),
                    dw_fp32.stride(0), dw_fp32.stride(1),
                    q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                    lse2_t_c.stride(0),
                    inv_t,
                    dw_ctr,
                    E_EXITS=E,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    EVEN_N=even_n,
                    PROB_SCALE=prob_scale,
                    USE_IEEE=use_ieee,
                    IS_TEMP_ONE=is_temp_one,
                    NEED_CE=need_ce,
                    HAS_BIAS=has_bias,
                    HAS_QUAD=has_quad,
                    HAS_ZLOSS=has_zloss,
                    NEEDS_DW=needs_dw,
                    NEEDS_DB=want_db,
                    FUSE_DW2=do_fuse,
                    USE_TMA=use_tma_xq,
                    PERSISTENT=use_pers_dw,
                )
            if (need_kl and K > 0) or (need_ce and safe_t is not None):
                t_arg = safe_t if safe_t is not None else idx_c[:, 0]
                _multi_sparse_kd_dw_scatter_kernel[(N,)](
                    x_mm, q_arg, w_mm, safe_idx_c, b_kl_eff, t_arg, a_ce_eff,
                    dw_fp32, db_fp32,
                    c_det_c if has_quad else 0.0,
                    K, D,
                    x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                    q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                    w_mm.stride(0), w_mm.stride(1),
                    safe_idx_c.stride(0), safe_idx_c.stride(1),
                    b_kl_eff.stride(0), b_kl_eff.stride(1), b_kl_eff.stride(2),
                    a_ce_eff.stride(0),
                    dw_fp32.stride(0), dw_fp32.stride(1),
                    E_EXITS=E,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    NEED_KL=(need_kl and K > 0),
                    NEED_CE=(need_ce and safe_t is not None),
                    NEEDS_DW=needs_dw,
                    NEEDS_DB=want_db,
                    DO_FUSE=do_fuse,
                    num_warps=2 if d_pad <= 64 else 4,
                )
            g_w = dw_fp32.to(weight.dtype).contiguous() if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
            g_b = db_fp32.to(b_dtype).contiguous() if want_db else torch.empty((0,), dtype=b_dtype, device=device)
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
            g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_x, g_w, g_b, g_q, g_c


@_triton_multi_quad_rbf_kd_bwd_op.register_fake
def _triton_multi_quad_rbf_kd_bwd_fake(
    grad_kl: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_z: torch.Tensor,
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl: torch.Tensor,
    b_kl: torch.Tensor,
    kl_denom: torch.Tensor,
    ce_denom: torch.Tensor,
    temperature: float,
    alpha: float,
    ignore_index: int,
    z_loss_weight: float,
    has_grad_kl: bool,
    has_grad_ce: bool,
    has_grad_z: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    needs_dq: bool,
    needs_dc: bool,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    skip_dense: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = x_all.device
    has_quad = quad_embs is not None and c_det is not None
    b_dtype = bias.dtype if bias is not None else weight.dtype
    q_dtype = quad_embs.dtype if quad_embs is not None else x_all.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    return (
        torch.zeros_like(x_all) if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=dev),
        torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=dev),
        torch.zeros_like(bias) if (needs_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=dev),
        torch.zeros_like(quad_embs) if (needs_dq and has_quad) else torch.empty((0,), dtype=q_dtype, device=dev),
        torch.zeros_like(c_det) if (needs_dc and has_quad) else torch.empty((0,), dtype=c_dtype, device=dev),
    )


def _multi_kd_setup_context(ctx, inputs, output):
    (
        x_all, weight, topk_idx, _topk_logits, targets, kl_mask, teacher_logZ,
        temperature, alpha, ignore_index, tail_bucket, kl_mode, _skew_alpha,
        bias, quad_embs, c_det, z_loss_weight,
    ) = inputs
    _, _, _, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom = output
    ctx.save_for_backward(
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        bias, quad_embs, c_det,
    )
    ctx.temperature = float(temperature)
    ctx.alpha = float(alpha)
    ctx.ignore_index = int(ignore_index)
    ctx.z_loss_weight = float(z_loss_weight)
    ctx.skip_dense = can_skip_dense_kd(
        kl_mode=str(kl_mode),
        tail_bucket=bool(tail_bucket),
        temperature=float(temperature),
        teacher_logZ=teacher_logZ,
        has_targets=(targets is not None),
        alpha=float(alpha),
        z_loss_weight=float(z_loss_weight),
    )


def _multi_kd_backward(
    ctx,
    grad_kl,
    grad_ce,
    grad_z,
    _g_lse2_t,
    _g_lse2_1,
    _g_a_kl,
    _g_b_kl,
    _g_kl_denom,
    _g_ce_denom,
):
    (
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        bias, quad_embs, c_det,
    ) = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = (bias is not None) and bool(ctx.needs_input_grad[13])
    has_quad = quad_embs is not None and c_det is not None
    needs_dq = has_quad and bool(ctx.needs_input_grad[14])
    needs_dc = has_quad and bool(ctx.needs_input_grad[15])
    if (grad_kl is None and grad_ce is None and grad_z is None) or not (
        needs_dx or needs_dw or needs_db or needs_dq or needs_dc
    ):
        return (None,) * 17

    E = x_all.shape[0]
    dev = x_all.device
    has_g_kl = grad_kl is not None
    has_g_ce = grad_ce is not None
    has_g_z = grad_z is not None
    g_kl_arg = grad_kl if has_g_kl else torch.zeros((E,), dtype=torch.float32, device=dev)
    g_ce_arg = grad_ce if has_g_ce else torch.zeros((E,), dtype=torch.float32, device=dev)
    g_z_arg = grad_z if has_g_z else torch.zeros((E,), dtype=torch.float32, device=dev)

    g_x, g_w, g_b, g_q, g_c = _triton_multi_quad_rbf_kd_bwd_op(
        g_kl_arg, g_ce_arg, g_z_arg,
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        ctx.temperature, ctx.alpha, ctx.ignore_index, ctx.z_loss_weight,
        has_g_kl, has_g_ce, has_g_z,
        needs_dx, needs_dw, needs_db, needs_dq, needs_dc,
        bias, quad_embs, c_det,
        bool(getattr(ctx, "skip_dense", False)),
    )
    return (
        g_x if needs_dx else None,
        g_w if needs_dw else None,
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
        g_b if needs_db else None,
        g_q if needs_dq else None,
        g_c if needs_dc else None,
        None,
    )


_triton_multi_quad_rbf_kd_fwd_op.register_autograd(
    _multi_kd_backward, setup_context=_multi_kd_setup_context
)


def _tiled_multi_kd_online_fwd_cpu(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    idx_c: torch.Tensor,
    t_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor],
    q_all: Optional[torch.Tensor],
    c_det: Optional[torch.Tensor],
    z_loss_weight: float,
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
]:
    """[Tier-A] Exact CPU/non-Triton multi-exit online FWD+DX KD forward inside custom_op."""
    E, N, D = x_all.shape
    V, _ = weight.shape
    K = idx_c.shape[1]
    device = x_all.device
    has_quad = q_all is not None and c_det is not None
    mm_dtype = _matmul_dtype(x_all[0], weight)
    (
        kl_m, ce_m, z_m, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom
    ) = _tiled_multi_kd_fwd_cpu(
        x_all, weight, idx_c, t_logits, targets, kl_mask, teacher_logZ,
        temperature, alpha, ignore_index, tail_bucket, kl_mode, skew_alpha,
        bias, q_all, c_det, z_loss_weight,
    )
    if N == 0 or V == 0:
        return (
            kl_m, ce_m, z_m, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
            torch.empty((E, N, D), dtype=mm_dtype, device=device),
            torch.empty((E, N, D), dtype=mm_dtype, device=device) if has_quad else torch.empty((0,), dtype=mm_dtype, device=device),
        )
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    b_f = bias.float() if bias is not None else None
    w_f = w_mm.float()
    if has_quad:
        q_mm = (q_all if q_all.dtype == mm_dtype else q_all.to(mm_dtype)).contiguous()
        w2_mm = (w_f * w_f - w2_mean.unsqueeze(0)).to(mm_dtype)
        w2_f = w2_mm.float()
        c_f = float(c_det.float())
    else:
        q_mm = None
        w2_mm = None
        w2_f = None
        c_f = 0.0
    inv_t = 1.0 / float(temperature)
    ew_unit = torch.empty((E, N, D), dtype=mm_dtype, device=device)
    ew2_unit = (
        torch.empty((E, N, D), dtype=mm_dtype, device=device)
        if has_quad
        else torch.empty((0,), dtype=mm_dtype, device=device)
    )
    chunk = 1024
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        for e in range(E):
            logits = F.linear(x_mm[e, s0:s1], w_mm).float()
            if has_quad:
                logits = logits + c_f * F.linear(q_mm[e, s0:s1], w2_mm).float()
            if b_f is not None:
                logits = logits + b_f.unsqueeze(0)
            p_t = F.softmax(logits * inv_t, dim=-1)
            ew_unit[e, s0:s1] = (p_t @ w_f).to(mm_dtype)
            if has_quad:
                ew2_unit[e, s0:s1] = (p_t @ w2_f).to(mm_dtype)
    return kl_m, ce_m, z_m, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, ew_unit, ew2_unit


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_kd_online_fwd", mutates_args=())
def _triton_multi_quad_rbf_kd_online_fwd_op(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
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
]:
    """[Tier-A] Fused multi-exit online FWD+DX KD custom_op (0 torch.compile graph breaks)."""
    _ensure_triton_tma_allocator_kd()
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    if x_all.ndim != 3:
        raise ValueError(f"Expected 3D x_all [E, N, D], got {tuple(x_all.shape)}")
    E, N, D = x_all.shape
    V, W_D = weight.shape
    if D != W_D:
        raise ValueError(f"Embedding dim mismatch: x_all D={D} vs weight D={W_D}")
    K = topk_idx.shape[1]
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != V):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={V}")
    has_quad = quad_embs is not None and c_det is not None
    if has_quad and quad_embs.shape != x_all.shape:
        raise ValueError(f"quad_embs shape {tuple(quad_embs.shape)} != x_all shape {tuple(x_all.shape)}")

    device = x_all.device
    idx_c = (topk_idx if topk_idx.dtype == torch.long else topk_idx.long()).contiguous()
    use_cuda_triton = (
        should_use_triton_kd(x_all[0], weight, bias=bias)
        and topk_idx.device == device
        and topk_logits.device == device
        and (targets is None or targets.device == device)
        and (kl_mask is None or kl_mask.device == device)
        and (teacher_logZ is None or teacher_logZ.device == device)
        and (not has_quad or (quad_embs.device == device and c_det.device == device))
    )
    if not use_cuda_triton:
        return _tiled_multi_kd_online_fwd_cpu(
            x_all, weight, idx_c, topk_logits, targets, kl_mask, teacher_logZ,
            float(temperature), float(alpha), int(ignore_index), bool(tail_bucket),
            str(kl_mode), float(skew_alpha), bias, quad_embs, c_det, float(z_loss_weight),
        )

    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    z_w = float(z_loss_weight)
    has_zloss = z_w != 0.0
    is_temp_one = float(temperature) == 1.0
    mm_dtype = _matmul_dtype(x_all[0], weight)

    if N == 0 or V == 0:
        return (
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.zeros((E,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((E, N), dtype=torch.float32, device=device),
            torch.empty((E, N, K), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
            torch.empty((E, N, D), dtype=mm_dtype, device=device),
            torch.empty((E, N, D), dtype=mm_dtype, device=device) if has_quad else torch.empty((0,), dtype=mm_dtype, device=device),
        )

    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    if has_quad:
        q_mm = (quad_embs if quad_embs.dtype == mm_dtype else quad_embs.to(mm_dtype)).contiguous()
        c_det_c = c_det.float().contiguous()
        q_arg = q_mm
        w2m_arg = w2_mean
    else:
        q_arg = x_mm
        w2m_arg = x_mm
        c_det_c = None
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    inv_t = 1.0 / float(temperature)
    t_c = (
        (targets if targets.dtype == torch.long else targets.long()).contiguous()
        if has_targets
        else torch.empty((1,), dtype=torch.long, device=device)
    )

    d_pad = max(16, _next_pow2(D))
    use_ieee = mm_dtype == torch.float32
    elem_bytes = 4 if use_ieee else 2
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
    use_tma_w = _can_use_tma_kd(device, w_mm, D, d_pad, elem_bytes)

    lse2_t = torch.empty((E, N), dtype=torch.float32, device=device)
    lse2_1 = torch.empty((0,), dtype=torch.float32, device=device)
    ce_loss_tok = (
        torch.empty((E, N), dtype=torch.float32, device=device)
        if need_ce
        else torch.empty((1, 1), dtype=torch.float32, device=device)
    )
    ew_unit = torch.empty((E, N, D), dtype=mm_dtype, device=device)
    ew2_unit = (
        torch.empty((E, N, D), dtype=mm_dtype, device=device)
        if has_quad
        else torch.empty((0,), dtype=mm_dtype, device=device)
    )
    ew2_arg = ew2_unit if has_quad else ew_unit

    with torch.amp.autocast(device_type=device.type, enabled=False):
        num_sms = 188
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
            except Exception:
                num_sms = 188
        split_v = _choose_kd_split_v(
            N, V, num_sms=num_sms, e_exits=E, d_pad=d_pad, has_quad=has_quad
        )
        if split_v > 1:
            v_chunk = ((V + split_v - 1) // split_v + 255) // 256 * 256
            m_part = torch.empty((split_v, E, N), dtype=torch.float32, device=device)
            l_part = torch.empty((split_v, E, N), dtype=torch.float32, device=device)
            ew_part = torch.empty((split_v, E, N, D), dtype=torch.float32, device=device)
            ew2_part = (
                torch.empty((split_v, E, N, D), dtype=torch.float32, device=device)
                if has_quad
                else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=device)
            )
            tlogit_buf = (
                torch.empty((E, N), dtype=torch.float32, device=device)
                if need_ce
                else torch.empty((1, 1), dtype=torch.float32, device=device)
            )
            grid_3d = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), split_v)
            _multi_quad_rbf_kd_online_fwd_dx_splitv_kernel[grid_3d](
                x_mm, w_mm, b_arg, t_c, m_part, l_part, ew_part, ew2_part, tlogit_buf,
                q_arg, w2m_arg,
                N, V, D, v_chunk,
                c_det_c if has_quad else 0.0,
                x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                w_mm.stride(0), w_mm.stride(1),
                m_part.stride(0), m_part.stride(1),
                ew_part.stride(0), ew_part.stride(1), ew_part.stride(2), ew_part.stride(3),
                q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                tlogit_buf.stride(0),
                inv_t, int(ignore_index),
                E_EXITS=E,
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                IS_TEMP_ONE=is_temp_one,
                NEED_CE=need_ce,
                HAS_BIAS=has_bias,
                HAS_QUAD=has_quad,
            )
            merge_bn = 64 if d_pad <= 128 else 32
            _multi_kd_online_fwd_dx_splitv_merge_kernel[(E, triton.cdiv(N, merge_bn))](
                m_part, l_part, ew_part, ew2_part, tlogit_buf, t_c,
                lse2_t, ce_loss_tok, ew_unit, ew2_arg,
                N, V, D,
                m_part.stride(0), m_part.stride(1),
                ew_part.stride(0), ew_part.stride(1), ew_part.stride(2), ew_part.stride(3),
                ew_unit.stride(0), ew_unit.stride(1), ew_unit.stride(2),
                lse2_t.stride(0), ce_loss_tok.stride(0), tlogit_buf.stride(0),
                int(ignore_index),
                SPLIT_V=split_v,
                D_PAD=d_pad,
                EVEN_D=even_d,
                BLOCK_N=merge_bn,
                NEED_CE=need_ce,
                HAS_QUAD=has_quad,
            )
        else:
            grid_en = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]))
            _multi_quad_rbf_kd_online_fwd_dx_kernel[grid_en](
                x_mm, w_mm, b_arg, t_c, lse2_t, ce_loss_tok, ew_unit, ew2_arg,
                q_arg, w2m_arg,
                N, V, D,
                c_det_c if has_quad else 0.0,
                x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                w_mm.stride(0), w_mm.stride(1),
                ew_unit.stride(0), ew_unit.stride(1), ew_unit.stride(2),
                ew2_arg.stride(0), ew2_arg.stride(1), ew2_arg.stride(2),
                q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                lse2_t.stride(0), ce_loss_tok.stride(0),
                inv_t, int(ignore_index),
                E_EXITS=E,
                D_PAD=d_pad,
                EVEN_D=even_d,
                EVEN_V=even_v,
                PROB_SCALE=prob_scale,
                USE_IEEE=use_ieee,
                IS_TEMP_ONE=is_temp_one,
                NEED_CE=need_ce,
                HAS_BIAS=has_bias,
                HAS_QUAD=has_quad,
                USE_TMA=use_tma_w,
            )

        s_topk_logits = torch.empty((E, N, K), dtype=torch.float32, device=device)
        if K > 0:
            gather_bn, gather_bk, gather_nw = _choose_vec_gather_tile(K, d_pad)
            _multi_gather_topk_logits_kernel[(triton.cdiv(N, gather_bn),)](
                x_mm, w_mm, b_arg, idx_c, s_topk_logits, q_arg, w2m_arg,
                N, V, K, D,
                c_det_c if has_quad else 0.0,
                x_mm.stride(0), x_mm.stride(1), x_mm.stride(2),
                w_mm.stride(0), w_mm.stride(1),
                q_arg.stride(0), q_arg.stride(1), q_arg.stride(2),
                idx_c.stride(0), idx_c.stride(1),
                s_topk_logits.stride(0), s_topk_logits.stride(1), s_topk_logits.stride(2),
                E_EXITS=E,
                D_PAD=d_pad,
                EVEN_D=even_d,
                HAS_BIAS=has_bias,
                HAS_QUAD=has_quad,
                BLOCK_N=gather_bn,
                BLOCK_K=gather_bk,
                num_warps=gather_nw,
            )

        kl_per_tok, a_kl, b_kl = _compute_topk_kd_stats_multi(
            s_topk_logits=s_topk_logits,
            lse2_t=lse2_t,
            topk_logits=topk_logits,
            temperature=temperature,
            tail_bucket=tail_bucket,
            teacher_logZ=teacher_logZ,
            kl_mode=kl_mode,
            skew_alpha=skew_alpha,
        )

        ln2 = 0.6931471805599453
        if has_targets:
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
            ce_denom = ce_valid.sum().to(torch.float32).clamp(min=1.0)
            kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
            kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
            ce_sums = ce_loss_tok.sum(dim=1) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)
        else:
            kl_valid = kl_mask if kl_mask is not None else None
            ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
            if kl_valid is not None:
                kl_denom = kl_valid.sum().to(torch.float32).clamp(min=1.0)
                kl_sums = (kl_per_tok * kl_valid.float().unsqueeze(0)).sum(dim=1)
            else:
                kl_denom = ce_denom.clone()
                kl_sums = kl_per_tok.sum(dim=1)
            ce_sums = torch.zeros((E,), dtype=torch.float32, device=device)

        if has_zloss:
            if has_targets:
                z_valid = ce_valid
            elif kl_mask is not None:
                z_valid = kl_mask
            else:
                z_valid = torch.ones((N,), dtype=torch.bool, device=device)
            z_denom = z_valid.sum().to(torch.float32).clamp(min=1.0)
            lse_nat = lse2_t * ln2
            z_sq = torch.where(z_valid.unsqueeze(0), lse_nat * lse_nat, torch.zeros_like(lse_nat))
            z_means = (z_w * z_sq.sum(dim=1)) / z_denom
        else:
            z_means = torch.zeros((E,), dtype=torch.float32, device=device)

    return kl_sums / kl_denom, ce_sums / ce_denom, z_means, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, ew_unit, ew2_unit


@_triton_multi_quad_rbf_kd_online_fwd_op.register_fake
def _triton_multi_quad_rbf_kd_online_fwd_fake(
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    teacher_logZ: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    tail_bucket: bool,
    kl_mode: str,
    skew_alpha: float,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
):
    E, N, D = x_all.shape
    K = topk_idx.shape[1]
    dev = x_all.device
    has_quad = quad_embs is not None and c_det is not None
    mm_dtype = _matmul_dtype(x_all[0], weight)
    return (
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E,), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev),
        torch.empty((0,), dtype=torch.float32, device=dev),
        torch.empty((E, N), dtype=torch.float32, device=dev),
        torch.empty((E, N, K), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((E, N, D), dtype=mm_dtype, device=dev),
        torch.empty((E, N, D), dtype=mm_dtype, device=dev) if has_quad else torch.empty((0,), dtype=mm_dtype, device=dev),
    )


@torch.library.custom_op("looped_engram::triton_multi_quad_rbf_kd_online_bwd", mutates_args=())
def _triton_multi_quad_rbf_kd_online_bwd_op(
    grad_kl: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_z: torch.Tensor,
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl: torch.Tensor,
    b_kl: torch.Tensor,
    kl_denom: torch.Tensor,
    ce_denom: torch.Tensor,
    ew_unit: torch.Tensor,
    ew2_unit: torch.Tensor,
    temperature: float,
    alpha: float,
    ignore_index: int,
    z_loss_weight: float,
    has_grad_kl: bool,
    has_grad_ce: bool,
    has_grad_z: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    needs_dq: bool,
    needs_dc: bool,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """[Tier-A] Multi-exit online KD backward custom_op: reuses saved E_W/E_W2 (0 dense dx launches)."""
    _ensure_triton_tma_allocator_kd()
    E, N, D = x_all.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x_all.device
    has_quad = quad_embs is not None and c_det is not None
    b_dtype = bias.dtype if bias is not None else weight.dtype
    q_dtype = quad_embs.dtype if quad_embs is not None else x_all.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    want_db = bool(needs_db and bias is not None)
    want_dq = bool(needs_dq and has_quad)
    want_dc = bool(needs_dc and has_quad)
    idx_c = (topk_idx if topk_idx.dtype == torch.long else topk_idx.long()).contiguous()

    if N == 0 or V == 0 or not (needs_dx or needs_dw or want_db or want_dq or want_dc):
        return (
            torch.zeros_like(x_all) if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias) if want_db else torch.empty((0,), dtype=b_dtype, device=device),
            torch.zeros_like(quad_embs) if want_dq else torch.empty((0,), dtype=q_dtype, device=device),
            torch.zeros_like(c_det) if want_dc else torch.empty((0,), dtype=c_dtype, device=device),
        )

    use_cuda_triton = (
        should_use_triton_kd(x_all[0], weight, bias=bias)
        and topk_idx.device == device
        and (targets is None or targets.device == device)
        and (kl_mask is None or kl_mask.device == device)
        and (not has_quad or (quad_embs.device == device and c_det.device == device))
    )

    mm_dtype = _matmul_dtype(x_all[0], weight)
    x_mm = (x_all if x_all.dtype == mm_dtype else x_all.to(mm_dtype)).contiguous()
    w_mm, w2_mean = _get_cached_w_mm_and_w2_mean(weight, mm_dtype, has_quad, device)
    if has_quad:
        q_mm = (quad_embs if quad_embs.dtype == mm_dtype else quad_embs.to(mm_dtype)).contiguous()
        c_det_c = c_det.float().contiguous()
    else:
        q_mm = None
        c_det_c = None

    is_temp_one = float(temperature) == 1.0
    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0) and bool(has_grad_ce)
    need_kl = bool(has_grad_kl)
    z_w = float(z_loss_weight)
    has_zloss = (z_w != 0.0) and bool(has_grad_z)
    lse2_t_c = lse2_t.contiguous()
    lse2_1_c = lse2_1.contiguous() if lse2_1.numel() > 0 else lse2_t_c

    # Compute dx / dq / dc directly from saved E_W / E_W2 + sparse top-K / CE gather
    # (ZERO dense cutlass_multi_quad_rbf_kd_dx_kernel launches!).
    with torch.amp.autocast(device_type=device.type, enabled=False):
        kl_scales = (grad_kl.float() * (float(temperature) / kl_denom)) if need_kl else torch.zeros((E,), dtype=torch.float32, device=device)
        ce_scales = (grad_ce.float() / ce_denom) if need_ce else torch.zeros((E,), dtype=torch.float32, device=device)
        if has_targets:
            t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
            ce_valid_f = ce_valid.to(torch.float32)
            kl_valid_f = kl_valid.to(torch.float32)
            safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
            z_valid_f = ce_valid_f
        else:
            ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
            kl_valid_f = kl_mask.to(torch.float32) if kl_mask is not None else torch.ones((N,), dtype=torch.float32, device=device)
            safe_t = None
            z_valid_f = kl_valid_f

        idx_valid = (idx_c >= 0) & (idx_c < V)
        safe_idx_c = idx_c.clamp(0, max(V - 1, 0))
        a_kl_eff = (kl_valid_f.unsqueeze(0) * a_kl.float() * kl_scales.unsqueeze(1)).contiguous()
        a_ce_eff = (
            (ce_valid_f.unsqueeze(0) * ce_scales.unsqueeze(1)).contiguous()
            if need_ce
            else torch.zeros((E, N), dtype=torch.float32, device=device)
        )
        b_kl_eff = (
            kl_valid_f.unsqueeze(0).unsqueeze(-1)
            * b_kl.float()
            * idx_valid.to(torch.float32).unsqueeze(0)
            * kl_scales.unsqueeze(1).unsqueeze(-1)
        ).contiguous()

        if has_zloss:
            z_denom = z_valid_f.sum().clamp(min=1.0)
            z_scales = grad_z.float() / z_denom
            ln2 = 0.6931471805599453
            lse_nat = lse2_1_c * ln2
            z_coeff = torch.where(
                z_valid_f.unsqueeze(0) > 0,
                2.0 * z_w * lse_nat * z_scales.unsqueeze(1),
                torch.zeros_like(lse_nat),
            ).contiguous()
        else:
            z_coeff = torch.zeros((E, N), dtype=torch.float32, device=device)

        want_dq_pre = has_quad and (want_dq or want_dc)
        if needs_dx or want_dq_pre:
            c_total = (a_kl_eff + a_ce_eff + z_coeff) if is_temp_one else a_kl_eff
            dx_fp32 = (
                (c_total.unsqueeze(-1) * ew_unit.float()).contiguous()
                if needs_dx
                else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            )
            dq_pre_fp32 = (
                (c_total.unsqueeze(-1) * ew2_unit.float()).contiguous()
                if want_dq_pre
                else torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            )
            if use_cuda_triton and ((need_kl and K > 0) or (need_ce and safe_t is not None)):
                d_pad = max(16, _next_pow2(D))
                even_d = D == d_pad
                sp_bn = 32
                t_arg = safe_t if safe_t is not None else idx_c[:, 0]
                _multi_sparse_kd_dx_gather_kernel[(triton.cdiv(N, sp_bn),)](
                    w_mm,
                    w2_mean if has_quad else w_mm,
                    safe_idx_c,
                    b_kl_eff,
                    t_arg,
                    a_ce_eff,
                    dx_fp32,
                    dq_pre_fp32,
                    N, V, K, D,
                    w_mm.stride(0), w_mm.stride(1),
                    safe_idx_c.stride(0), safe_idx_c.stride(1),
                    b_kl_eff.stride(0), b_kl_eff.stride(1), b_kl_eff.stride(2),
                    a_ce_eff.stride(0),
                    dx_fp32.stride(0), dx_fp32.stride(1), dx_fp32.stride(2),
                    dq_pre_fp32.stride(0), dq_pre_fp32.stride(1), dq_pre_fp32.stride(2),
                    E_EXITS=E,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    BLOCK_N=sp_bn,
                    NEED_KL=(need_kl and K > 0),
                    NEED_CE=(need_ce and safe_t is not None),
                    NEEDS_DX=needs_dx,
                    WANT_DQ=want_dq_pre,
                )
            else:
                if need_kl and K > 0:
                    w_sel = w_mm[safe_idx_c].float()  # [N, K, D]
                    if needs_dx:
                        dx_fp32.add_((b_kl_eff.unsqueeze(-1) * w_sel.unsqueeze(0)).sum(dim=2))
                    if want_dq_pre:
                        w2_sel = (w_sel * w_sel - w2_mean).to(mm_dtype).float()
                        dq_pre_fp32.add_((b_kl_eff.unsqueeze(-1) * w2_sel.unsqueeze(0)).sum(dim=2))
                if need_ce and safe_t is not None:
                    w_t = w_mm.index_select(0, safe_t).float()  # [N, D]
                    if needs_dx:
                        dx_fp32.sub_(a_ce_eff.unsqueeze(-1) * w_t.unsqueeze(0))
                    if want_dq_pre:
                        w2_t = (w_t * w_t - w2_mean).to(mm_dtype).float()
                        dq_pre_fp32.sub_(a_ce_eff.unsqueeze(-1) * w2_t.unsqueeze(0))

            g_x = dx_fp32.to(x_all.dtype).contiguous() if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=device)
            g_q = (c_det_c * dq_pre_fp32).to(q_dtype).contiguous() if want_dq else torch.empty((0,), dtype=q_dtype, device=device)
            g_c = (
                (q_mm.float() * dq_pre_fp32).sum().reshape(c_det.shape).to(c_dtype).contiguous()
                if want_dc
                else torch.empty((0,), dtype=c_dtype, device=device)
            )
        else:
            g_x = torch.empty((0,), dtype=x_all.dtype, device=device)
            g_q = torch.empty((0,), dtype=q_dtype, device=device)
            g_c = torch.empty((0,), dtype=c_dtype, device=device)

    # Delegate dW / dB ONLY to _triton_multi_quad_rbf_kd_bwd_op (needs_dx=False, needs_dq=False, needs_dc=False)
    # so cutlass_multi_quad_rbf_kd_dx_kernel is NEVER launched.
    if needs_dw or want_db:
        _, g_w, g_b, _, _ = _triton_multi_quad_rbf_kd_bwd_op(
            grad_kl, grad_ce, grad_z,
            x_all, weight, topk_idx, targets, kl_mask,
            lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
            temperature, alpha, ignore_index, z_loss_weight,
            has_grad_kl, has_grad_ce, has_grad_z,
            False, needs_dw, want_db, False, False,
            bias, quad_embs, c_det, False,
        )
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_x, g_w, g_b, g_q, g_c


@_triton_multi_quad_rbf_kd_online_bwd_op.register_fake
def _triton_multi_quad_rbf_kd_online_bwd_fake(
    grad_kl: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_z: torch.Tensor,
    x_all: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    targets: Optional[torch.Tensor],
    kl_mask: Optional[torch.Tensor],
    lse2_t: torch.Tensor,
    lse2_1: torch.Tensor,
    a_kl: torch.Tensor,
    b_kl: torch.Tensor,
    kl_denom: torch.Tensor,
    ce_denom: torch.Tensor,
    ew_unit: torch.Tensor,
    ew2_unit: torch.Tensor,
    temperature: float,
    alpha: float,
    ignore_index: int,
    z_loss_weight: float,
    has_grad_kl: bool,
    has_grad_ce: bool,
    has_grad_z: bool,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    needs_dq: bool,
    needs_dc: bool,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
):
    dev = x_all.device
    has_quad = quad_embs is not None and c_det is not None
    b_dtype = bias.dtype if bias is not None else weight.dtype
    q_dtype = quad_embs.dtype if quad_embs is not None else x_all.dtype
    c_dtype = c_det.dtype if c_det is not None else torch.float32
    return (
        torch.zeros_like(x_all) if needs_dx else torch.empty((0,), dtype=x_all.dtype, device=dev),
        torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=dev),
        torch.zeros_like(bias) if (needs_db and bias is not None) else torch.empty((0,), dtype=b_dtype, device=dev),
        torch.zeros_like(quad_embs) if (needs_dq and has_quad) else torch.empty((0,), dtype=q_dtype, device=dev),
        torch.zeros_like(c_det) if (needs_dc and has_quad) else torch.empty((0,), dtype=c_dtype, device=dev),
    )


def _multi_kd_online_setup_context(ctx, inputs, output):
    (
        x_all, weight, topk_idx, _topk_logits, targets, kl_mask, _teacher_logZ,
        temperature, alpha, ignore_index, _tail_bucket, _kl_mode, _skew_alpha,
        bias, quad_embs, c_det, z_loss_weight,
    ) = inputs
    _, _, _, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, ew_unit, ew2_unit = output
    ctx.save_for_backward(
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        ew_unit, ew2_unit, bias, quad_embs, c_det,
    )
    ctx.temperature = float(temperature)
    ctx.alpha = float(alpha)
    ctx.ignore_index = int(ignore_index)
    ctx.z_loss_weight = float(z_loss_weight)


def _multi_kd_online_backward(
    ctx,
    grad_kl,
    grad_ce,
    grad_z,
    _g_lse2_t,
    _g_lse2_1,
    _g_a_kl,
    _g_b_kl,
    _g_kl_denom,
    _g_ce_denom,
    _g_ew_unit,
    _g_ew2_unit,
):
    (
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        ew_unit, ew2_unit, bias, quad_embs, c_det,
    ) = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = (bias is not None) and bool(ctx.needs_input_grad[13])
    has_quad = quad_embs is not None and c_det is not None
    needs_dq = has_quad and bool(ctx.needs_input_grad[14])
    needs_dc = has_quad and bool(ctx.needs_input_grad[15])
    if (grad_kl is None and grad_ce is None and grad_z is None) or not (
        needs_dx or needs_dw or needs_db or needs_dq or needs_dc
    ):
        return (None,) * 17

    E = x_all.shape[0]
    dev = x_all.device
    has_g_kl = grad_kl is not None
    has_g_ce = grad_ce is not None
    has_g_z = grad_z is not None
    g_kl_arg = grad_kl if has_g_kl else torch.zeros((E,), dtype=torch.float32, device=dev)
    g_ce_arg = grad_ce if has_g_ce else torch.zeros((E,), dtype=torch.float32, device=dev)
    g_z_arg = grad_z if has_g_z else torch.zeros((E,), dtype=torch.float32, device=dev)

    g_x, g_w, g_b, g_q, g_c = _triton_multi_quad_rbf_kd_online_bwd_op(
        g_kl_arg, g_ce_arg, g_z_arg,
        x_all, weight, topk_idx, targets, kl_mask,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
        ew_unit, ew2_unit,
        ctx.temperature, ctx.alpha, ctx.ignore_index, ctx.z_loss_weight,
        has_g_kl, has_g_ce, has_g_z,
        needs_dx, needs_dw, needs_db, needs_dq, needs_dc,
        bias, quad_embs, c_det,
    )
    return (
        g_x if needs_dx else None,
        g_w if needs_dw else None,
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
        g_b if needs_db else None,
        g_q if needs_dq else None,
        g_c if needs_dc else None,
        None,
    )


_triton_multi_quad_rbf_kd_online_fwd_op.register_autograd(
    _multi_kd_online_backward, setup_context=_multi_kd_online_setup_context
)


def online_fwd_dx_kd_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    *,
    temperature: float = 1.0,
    alpha: float = 0.7,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_q: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    block_v: int = 32,
    split_v: int = 1,
    compute_dtype: torch.dtype = torch.float64,
    alpha_override: Optional[float] = None,
    drop_target: bool = False,
) -> dict[str, Optional[torch.Tensor]]:
    """[Tier-A] Exact tiled CPU/PyTorch reference for KD online_fwd_dx + Split-V.

    Mirrors `_linear_kd_online_fwd_dx_kernel` (split_v=1) and
    `_linear_kd_online_fwd_dx_splitv_kernel` + `_kd_online_fwd_dx_splitv_merge_kernel`
    (split_v>1) tile-for-tile in `compute_dtype` (default FP64), returning forward
    losses (`total`, `kl`, `ce`, `z`) and exact gradients (`dx`, `dq`, `dc`, `ew_unit`, `ew2_unit`).
    Mutant knobs `alpha_override` (e.g. 1.0) and `drop_target` support adversarial testing.
    """
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    N, D = x.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x.device
    has_quad = quad_q is not None and c_det is not None
    has_targets = targets is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    z_w = float(z_loss_weight)
    has_zloss = z_w != 0.0
    is_temp_one = float(temperature) == 1.0
    if not (is_temp_one or (not need_ce and not has_zloss)):
        raise ValueError(
            "online_fwd_dx_kd_ref requires temperature == 1.0 or (not need_ce and not has_zloss)"
        )

    x_c = x.to(compute_dtype)
    w_c = weight.to(compute_dtype)
    b_c = bias.to(compute_dtype) if bias is not None else None
    if has_quad:
        q_c = quad_q.to(compute_dtype)
        c_val = float(c_det.to(compute_dtype)) if isinstance(c_det, torch.Tensor) else float(c_det)
        w2_mean = (w_c * w_c).mean(dim=0, keepdim=True)
        w2_c = w_c * w_c - w2_mean
    else:
        q_c = None
        c_val = 0.0
        w2_c = None

    inv_t = 1.0 / float(temperature)
    log2e = math.log2(math.e)
    ln2 = math.log(2.0)
    scale_log2e = log2e if is_temp_one else (inv_t * log2e)

    s_cnt = max(1, int(split_v))
    v_chunk = (V + s_cnt - 1) // s_cnt

    m_parts = []
    l_parts = []
    ew_parts = []
    ew2_parts = []
    for s in range(s_cnt):
        v_lo = s * v_chunk
        v_hi = min(V, v_lo + v_chunk)
        m_s = torch.full((N,), float("-inf"), dtype=compute_dtype, device=device)
        l_s = torch.zeros((N,), dtype=compute_dtype, device=device)
        ew_s = torch.zeros((N, D), dtype=compute_dtype, device=device)
        ew2_s = torch.zeros((N, D), dtype=compute_dtype, device=device) if has_quad else None
        for v0 in range(v_lo, v_hi, block_v):
            v1 = min(v0 + block_v, v_hi)
            w_tile = w_c[v0:v1]
            logits = x_c @ w_tile.t()
            if has_quad and q_c is not None and w2_c is not None:
                w2_tile = w2_c[v0:v1]
                logits = logits + c_val * (q_c @ w2_tile.t())
            else:
                w2_tile = None
            if b_c is not None:
                logits = logits + b_c[v0:v1].unsqueeze(0)
            m_blk = logits.max(dim=1).values * scale_log2e
            m_new = torch.maximum(m_s, m_blk)
            if alpha_override is not None:
                alpha_m = torch.full_like(m_new, float(alpha_override))
            else:
                alpha_m = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_s - m_new))
            p_unnorm = torch.where(
                m_new.unsqueeze(1) == float("-inf"),
                torch.zeros_like(logits),
                torch.exp2(logits * scale_log2e - m_new.unsqueeze(1)),
            )
            l_s = l_s * alpha_m + p_unnorm.sum(dim=1)
            ew_s = ew_s * alpha_m.unsqueeze(1) + p_unnorm @ w_tile
            if has_quad and ew2_s is not None and w2_tile is not None:
                ew2_s = ew2_s * alpha_m.unsqueeze(1) + p_unnorm @ w2_tile
            m_s = m_new
        m_parts.append(m_s)
        l_parts.append(l_s)
        ew_parts.append(ew_s)
        if has_quad and ew2_s is not None:
            ew2_parts.append(ew2_s)

    if s_cnt == 1:
        m_glob = m_parts[0]
        l_glob = l_parts[0]
        ew_glob = ew_parts[0]
        ew2_glob = ew2_parts[0] if has_quad else None
    else:
        m_stack = torch.stack(m_parts, dim=0)
        m_glob = m_stack.max(dim=0).values
        l_glob = torch.zeros((N,), dtype=compute_dtype, device=device)
        ew_glob = torch.zeros((N, D), dtype=compute_dtype, device=device)
        ew2_glob = torch.zeros((N, D), dtype=compute_dtype, device=device) if has_quad else None
        for s in range(s_cnt):
            beta = torch.where(
                (m_glob == float("-inf")) | (m_parts[s] == float("-inf")),
                torch.zeros_like(m_glob),
                torch.exp2(m_parts[s] - m_glob),
            )
            l_glob = l_glob + l_parts[s] * beta
            ew_glob = ew_glob + ew_parts[s] * beta.unsqueeze(1)
            if has_quad and ew2_glob is not None:
                ew2_glob = ew2_glob + ew2_parts[s] * beta.unsqueeze(1)

    lse2_t = torch.where(m_glob == float("-inf"), m_glob, m_glob + torch.log2(l_glob))
    inv_l = torch.where(l_glob > 0.0, 1.0 / l_glob, torch.zeros_like(l_glob))
    ew_unit = ew_glob * inv_l.unsqueeze(1)
    ew2_unit = (ew2_glob * inv_l.unsqueeze(1)) if (has_quad and ew2_glob is not None) else None

    # Gather top-K logits
    idx_l = topk_idx.long()
    idx_valid = (idx_l >= 0) & (idx_l < V)
    safe_idx = idx_l.clamp(0, max(V - 1, 0))
    w_sel = w_c[safe_idx]  # [N, K, D]
    s_topk = (x_c.unsqueeze(1) * w_sel).sum(dim=-1)
    if has_quad and q_c is not None and w2_c is not None:
        w2_sel = w2_c[safe_idx]
        s_topk = s_topk + c_val * (q_c.unsqueeze(1) * w2_sel).sum(dim=-1)
    if b_c is not None:
        s_topk = s_topk + b_c[safe_idx]
    s_topk = torch.where(idx_valid, s_topk, torch.zeros_like(s_topk))

    lse_t_nat = lse2_t * ln2
    kl_tok, a_kl, b_kl = compute_topk_kd_stats(
        s_topk.float(),
        lse_t_nat.float(),
        topk_logits.float(),
        temperature=temperature,
        tail_bucket=tail_bucket,
        teacher_logZ=(teacher_logZ.float() if teacher_logZ is not None else None),
        kl_mode=kl_mode,
        skew_alpha=skew_alpha,
    )
    kl_tok = kl_tok.to(compute_dtype)
    a_kl = a_kl.to(compute_dtype)
    b_kl = b_kl.to(compute_dtype)

    if has_targets:
        t_l = targets.long()
        ce_valid = (t_l != ignore_index) & (t_l >= 0) & (t_l < V)
        kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
        safe_t = torch.where(ce_valid, t_l, torch.zeros_like(t_l))
        ce_denom = ce_valid.sum().to(compute_dtype).clamp(min=1.0)
        kl_denom = kl_valid.sum().to(compute_dtype).clamp(min=1.0)
        z_valid = ce_valid
    else:
        ce_valid = torch.zeros((N,), dtype=torch.bool, device=device)
        kl_valid = kl_mask if kl_mask is not None else torch.ones((N,), dtype=torch.bool, device=device)
        safe_t = None
        ce_denom = torch.tensor(float(max(1, N)), dtype=compute_dtype, device=device)
        kl_denom = kl_valid.sum().to(compute_dtype).clamp(min=1.0)
        z_valid = kl_valid

    kl_mean = (kl_tok * kl_valid.to(compute_dtype)).sum() / kl_denom
    if need_ce and safe_t is not None:
        w_t = w_c[safe_t]
        t_logit = (x_c * w_t).sum(dim=-1)
        if has_quad and q_c is not None and w2_c is not None:
            w2_t = w2_c[safe_t]
            t_logit = t_logit + c_val * (q_c * w2_t).sum(dim=-1)
        if b_c is not None:
            t_logit = t_logit + b_c[safe_t]
        ce_tok = torch.where(ce_valid, lse_t_nat - t_logit, torch.zeros_like(lse_t_nat))
        ce_mean = ce_tok.sum() / ce_denom
    else:
        ce_mean = torch.zeros((), dtype=compute_dtype, device=device)

    if has_zloss:
        z_denom = z_valid.sum().to(compute_dtype).clamp(min=1.0)
        z_mean = (z_w * torch.where(z_valid, lse_t_nat * lse_t_nat, torch.zeros_like(lse_t_nat)).sum()) / z_denom
    else:
        z_mean = torch.zeros((), dtype=compute_dtype, device=device)

    total = float(alpha) * kl_mean + (1.0 - float(alpha)) * ce_mean + z_mean

    # Exact backward via saved E_W / E_W2 + sparse top-K / CE gather
    kl_scale = float(alpha) * float(temperature) / kl_denom
    ce_scale = (1.0 - float(alpha)) / ce_denom if need_ce else torch.zeros((), dtype=compute_dtype, device=device)
    a_kl_eff = kl_valid.to(compute_dtype) * a_kl * kl_scale
    a_ce_eff = ce_valid.to(compute_dtype) * ce_scale if need_ce else torch.zeros((N,), dtype=compute_dtype, device=device)
    b_kl_eff = kl_valid.to(compute_dtype).unsqueeze(-1) * b_kl * idx_valid.to(compute_dtype) * kl_scale
    if has_zloss:
        z_denom = z_valid.sum().to(compute_dtype).clamp(min=1.0)
        z_coeff = torch.where(z_valid, 2.0 * z_w * lse_t_nat / z_denom, torch.zeros_like(lse_t_nat))
    else:
        z_coeff = torch.zeros((N,), dtype=compute_dtype, device=device)

    c_total = (a_kl_eff + a_ce_eff + z_coeff) if is_temp_one else a_kl_eff
    dx = c_total.unsqueeze(-1) * ew_unit + (b_kl_eff.unsqueeze(-1) * w_sel).sum(dim=1)
    if need_ce and safe_t is not None and not drop_target:
        dx = dx - a_ce_eff.unsqueeze(-1) * w_c[safe_t]

    dq: Optional[torch.Tensor] = None
    dc: Optional[torch.Tensor] = None
    if has_quad and ew2_unit is not None and q_c is not None and w2_c is not None:
        dq_pre = c_total.unsqueeze(-1) * ew2_unit + (b_kl_eff.unsqueeze(-1) * w2_c[safe_idx]).sum(dim=1)
        if need_ce and safe_t is not None and not drop_target:
            dq_pre = dq_pre - a_ce_eff.unsqueeze(-1) * w2_c[safe_t]
        dq = c_val * dq_pre
        dc = (q_c * dq_pre).sum()

    return {
        "total": total,
        "kl": kl_mean,
        "ce": ce_mean,
        "z": z_mean,
        "lse2_t": lse2_t,
        "ew_unit": ew_unit,
        "ew2_unit": ew2_unit,
        "dx": dx,
        "dq": dq,
        "dc": dc,
    }


def triton_multi_quad_rbf_kd(
    hidden_embs: torch.Tensor,
    weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    alpha: float = 0.7,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    online_fwd_dx: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True fused multi-exit Quad-RBF Top-K KD + CE wrapped in `@torch.library.custom_op`.

    Streams `W [V, D]` ONCE across all E exits via 2D `(E, N_blocks)` fwd/dx grids
    and an E-inner loop over resident `w_tile` in dw accumulating into a single
    shared `dw_fp32` buffer (-127 MB at E=3, -382 MB at E=7), with a single shared
    `[N, K]` top-K gather (spill-free `BLOCK_N=32, BLOCK_K<=16`) and a 1-pass fused
    Triton `compute_topk_kd_stats` epilogue. Zero `torch.compile` graph breaks.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    _validate_kd_mode_and_zloss(kl_mode, z_loss_weight)
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    if hidden_embs.ndim < 2:
        raise ValueError(f"Expected stacked hidden_embs [E, ..., D], got {tuple(hidden_embs.shape)}")
    if teacher_topk_logits.requires_grad or (
        teacher_logZ is not None and teacher_logZ.requires_grad
    ):
        raise ValueError(
            "triton_multi_quad_rbf_kd does not support requires_grad teacher tensors "
            "(teacher_topk_logits / teacher_logZ); use triton_topk_kd_loss_multi or "
            "chunked_topk_kd_loss_multi for differentiable teacher inputs"
        )
    E = hidden_embs.shape[0]
    if teacher_logZ is not None and teacher_logZ.ndim != 1:
        raise ValueError(
            f"triton_multi_quad_rbf_kd requires shared 1-D teacher_logZ [N], got shape "
            f"{tuple(teacher_logZ.shape)}; use chunked_topk_kd_loss_multi for per-exit logZ"
        )
    x_all = hidden_embs.reshape(E, -1, hidden_embs.shape[-1]).contiguous()
    idx = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1])
    if idx.dtype != torch.long:
        idx = idx.long()
    t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
    t = targets.reshape(-1) if targets is not None else None
    km = kl_mask.reshape(-1).to(dtype=torch.bool, device=x_all.device) if kl_mask is not None else None
    t_logz = (
        teacher_logZ.reshape(-1).to(dtype=torch.float32, device=x_all.device)
        if teacher_logZ is not None
        else None
    )
    use_quad = quad_embs is not None and c_det is not None
    if use_quad:
        q_all = quad_embs.reshape(E, -1, quad_embs.shape[-1]).contiguous()
        if q_all.shape != x_all.shape:
            raise ValueError(
                f"quad_embs shape {tuple(q_all.shape)} != hidden_embs shape {tuple(x_all.shape)}"
            )
        if not isinstance(c_det, torch.Tensor):
            c_det = torch.tensor(float(c_det), dtype=torch.float32, device=x_all.device)
    else:
        q_all = None
        c_det = None

    has_targets = t is not None
    need_ce = has_targets and (float(alpha) < 1.0)
    has_zloss = float(z_loss_weight) != 0.0
    skip_dense = can_skip_dense_kd(
        kl_mode=str(kl_mode),
        tail_bucket=bool(tail_bucket),
        temperature=float(temperature),
        teacher_logZ=t_logz,
        has_targets=has_targets,
        alpha=float(alpha),
        z_loss_weight=float(z_loss_weight),
    )
    use_online = _resolve_kd_online_fwd_dx(online_fwd_dx) and _online_fwd_dx_kd_eligible(
        temperature=float(temperature),
        need_ce=need_ce,
        has_zloss=has_zloss,
        skip_dense=skip_dense,
        uniform_tail_bwd=False,
    )
    if use_online:
        kl_means, ce_means, z_means = _triton_multi_quad_rbf_kd_online_fwd_op(
            x_all, weight, idx, t_logits, t, km, t_logz,
            float(temperature), float(alpha), int(ignore_index), bool(tail_bucket),
            str(kl_mode), float(skew_alpha), bias, q_all, c_det, float(z_loss_weight),
        )[:3]
    else:
        kl_means, ce_means, z_means = _triton_multi_quad_rbf_kd_fwd_op(
            x_all, weight, idx, t_logits, t, km, t_logz,
            float(temperature), float(alpha), int(ignore_index), bool(tail_bucket),
            str(kl_mode), float(skew_alpha), bias, q_all, c_det, float(z_loss_weight),
        )[:3]
    totals = float(alpha) * kl_means + (1.0 - float(alpha)) * ce_means + z_means
    return totals, kl_means, ce_means


def triton_topk_kd_loss_multi(
    hidden_embs: torch.Tensor,
    weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    alpha: float = 0.7,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = True,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    online_fwd_dx: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-K KD + CE loss for E stacked exits sharing (weight, teacher top-K, targets).

    Delegates to the true fused `@torch.library.custom_op` `triton_multi_quad_rbf_kd`
    (0 graph breaks, single shared `dw_fp32`, single shared `[N, K]` top-K gather,
    1-pass fused stats epilogue), falling back to chunked PyTorch only when
    `teacher_topk_logits.requires_grad` is True.
    """
    E = hidden_embs.shape[0]
    teacher_needs_grad = teacher_topk_logits.requires_grad or (
        teacher_logZ is not None and teacher_logZ.requires_grad
    )
    per_exit_logz = (
        teacher_logZ is not None
        and teacher_logZ.ndim == 2
        and teacher_logZ.shape[0] == E
    )
    if teacher_logZ is not None and teacher_logZ.ndim == 2 and not per_exit_logz:
        raise ValueError(
            f"teacher_logZ shape {tuple(teacher_logZ.shape)} must be [N] (shared across exits) "
            f"or [E, N] with E={E}"
        )
    if not teacher_needs_grad and not per_exit_logz:
        return triton_multi_quad_rbf_kd(
            hidden_embs,
            weight,
            teacher_topk_idx,
            teacher_topk_logits,
            targets=targets,
            temperature=temperature,
            alpha=alpha,
            ignore_index=ignore_index,
            kl_mask=kl_mask,
            tail_bucket=tail_bucket,
            teacher_logZ=teacher_logZ,
            kl_mode=kl_mode,
            skew_alpha=skew_alpha,
            bias=bias,
            quad_embs=quad_embs,
            c_det=c_det,
            z_loss_weight=z_loss_weight,
            online_fwd_dx=online_fwd_dx,
        )

    from losses import chunked_topk_kd_loss

    x_all = hidden_embs.reshape(E, -1, hidden_embs.shape[-1])
    use_quad = quad_embs is not None and c_det is not None
    q_all = quad_embs.reshape(E, -1, quad_embs.shape[-1]) if use_quad else None
    totals, kls, ces = [], [], []
    for e in range(E):
        tot_e, kl_e, ce_e = chunked_topk_kd_loss(
            x_all[e], weight, teacher_topk_idx, teacher_topk_logits,
            targets=targets, temperature=temperature, alpha=alpha,
            chunk_size=chunk_size, ignore_index=ignore_index, kl_mask=kl_mask,
            tail_bucket=tail_bucket,
            teacher_logZ=(teacher_logZ[e] if per_exit_logz else teacher_logZ),
            kl_mode=kl_mode, skew_alpha=skew_alpha, backend="chunked",
            bias=bias, quad_emb=q_all[e] if use_quad else None,
            c_det=c_det if use_quad else None, z_loss_weight=z_loss_weight,
        )
        totals.append(tot_e)
        kls.append(kl_e)
        ces.append(ce_e)
    return torch.stack(totals), torch.stack(kls), torch.stack(ces)


def gather_topk_logits_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    quad_q: Optional[torch.Tensor] = None,
    w2_mean: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    block_n: int = 32,
    block_k: Optional[int] = None,
) -> torch.Tensor:
    """CPU/PyTorch emulation of the spill-free tiled BLOCK_K-vectorized top-K gather kernel.

    Mirrors `_gather_topk_logits_kernel_vec` / `_multi_gather_topk_logits_kernel`
    tile-for-tile (`BLOCK_N=32`, `BLOCK_K<=16`), with out-of-bounds indices masked
    to zero contribution exactly like the kernel's `in_bounds` guard. Returns the
    [N, K] student top-K logits (fp32).
    """
    N, D = x.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x.device
    if block_k is None:
        _, block_k, _ = _choose_vec_gather_tile(K, max(16, _next_pow2(D)))
    has_quad = quad_q is not None and c_det is not None and w2_mean is not None
    c_f = float(c_det.float()) if has_quad else 0.0
    out = torch.zeros((N, K), dtype=torch.float32, device=device)
    idx_long = topk_idx if topk_idx.dtype == torch.long else topk_idx.long()
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        x_tile = x[n0:n1].float()
        q_tile = quad_q[n0:n1].float() if has_quad else None
        for k0 in range(0, K, block_k):
            k1 = min(k0 + block_k, K)
            idx_tile = idx_long[n0:n1, k0:k1]
            in_bounds = (idx_tile >= 0) & (idx_tile < V)
            safe_idx = torch.where(in_bounds, idx_tile, 0)
            w_raw = weight[safe_idx]
            wv = w_raw.float()  # [C, Kt, D]
            dot = (x_tile.unsqueeze(1) * wv).sum(dim=-1)
            if has_quad:
                w2v = (wv * wv - w2_mean.float()).to(w_raw.dtype).float()
                dot = dot + c_f * (q_tile.unsqueeze(1) * w2v).sum(dim=-1)
            if bias is not None:
                dot = dot + bias[safe_idx].float()
            dot = torch.where(in_bounds, dot, torch.zeros_like(dot))
            out[n0:n1, k0:k1] = dot
    return out


# Triton 3.9 kernels/autotune configs on sm90 (e.g. global-scratch/TMA paths in
# the fused KD backward) require a runtime allocator even when the forward pass
# did not take the TMA helper path. Install the lightweight CUDA allocator once
# at import so no Triton kernel can fail with "no allocator was set".
if HAS_TRITON and hasattr(triton, "set_allocator"):
    try:
        _ensure_triton_tma_allocator_kd()
    except Exception:
        pass
