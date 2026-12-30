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
    `(weakref, data_ptr, _version, shape, stride, dtype)` ensures each optimizer
    step replaces the prior version in-place instead of retaining up to
    `_KD_WEIGHT_CACHE_MAX` stale copies in VRAM. Bypassed under FakeTensor or
    CUDA graph capture.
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
    if kl_mode not in ("forward", "skew", "reverse", "jsd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', or 'jsd'."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    inv_t = 1.0 / float(temperature)
    t2 = float(temperature) * float(temperature)

    tl_f = topk_logits.float()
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
    ]

    def _make_kd_smem_pruner(*, is_dw: bool):
        def _prune(configs, named_args, **kwargs):
            d_pad = int(kwargs.get("D_PAD", named_args.get("D_PAD", 64)))
            has_quad = bool(kwargs.get("HAS_QUAD", named_args.get("HAS_QUAD", False)))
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
            budget = _smem_budget_bytes(d_pad, elem_bytes, device_smem_limit=device_smem)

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

            kept = [c for c in configs if _smem(c) <= budget]
            # Accumulator register cap: keep live [BLOCK_N, BLOCK_V] fp32 accumulator
            # <= 128 regs/thread to avoid local-memory spills.
            reg_safe = [
                c
                for c in kept
                if (int(c.kwargs.get("BLOCK_N", 64)) * int(c.kwargs.get("BLOCK_V", 64)))
                / (32.0 * max(1, int(getattr(c, "num_warps", 4))))
                <= 128.0
            ]
            if reg_safe:
                kept = reg_safe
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
            return [min(configs, key=_smem)]

        return _prune

    _prune_kd_fwd_dx = _make_kd_smem_pruner(is_dw=False)
    _prune_kd_dw = _make_kd_smem_pruner(is_dw=True)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["V", "D_PAD", "USE_IEEE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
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

        for v_start in range(0, V, BLOCK_V):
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
                wv = tl.load(w_ptrs, mask=in_bounds[:, None], other=0.0).to(tl.float32)
            else:
                wv = tl.load(
                    w_ptrs, mask=in_bounds[:, None] & d_mask[None, :], other=0.0
                ).to(tl.float32)

            dot_val = tl.sum(x_tile * wv, axis=1)
            if HAS_QUAD:
                w2v = (wv * wv - w2_mean[None, :]).to(tl.float32)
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
        # BLOCK_K-vectorized variant of `_gather_topk_logits_kernel` (v4 pass 2):
        # loads all K top-k indices for a token block as one [BLOCK_N, BLOCK_K] tile
        # and gathers the W rows as a single [BLOCK_N, BLOCK_K, D_PAD] 3D tile,
        # replacing the scalar per-k load loop. Tiles are kept small
        # (BLOCK_N * BLOCK_K * D_PAD bounded) to avoid register/SMEM spill; enable
        # with KD_VEC_GATHER=1 after GPU validation (default off: the scalar-k
        # kernel above is the proven production path).
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_offs = tl.arange(0, BLOCK_K)
        n_mask = n_offs < N
        k_mask = k_offs < K
        nk_mask = n_mask[:, None] & k_mask[None, :]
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

        # Vectorized index load: one [BLOCK_N, BLOCK_K] tile instead of K scalar loads.
        idx_vals = tl.load(
            IDX_ptr
            + n_offs[:, None].to(tl.int64) * stride_in
            + k_offs[None, :].to(tl.int64) * stride_ik,
            mask=nk_mask,
            other=0,
        ).to(tl.int64)
        in_bounds = nk_mask & (idx_vals >= 0) & (idx_vals < V)
        safe_idx = tl.where(in_bounds, idx_vals, 0)

        # 3D gather of the W rows: [BLOCK_N, BLOCK_K, D_PAD].
        w_ptrs = (
            W_ptr
            + safe_idx[:, :, None].to(tl.int64) * stride_wv
            + d_offs[None, None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            wv = tl.load(w_ptrs, mask=in_bounds[:, :, None], other=0.0).to(tl.float32)
        else:
            wv = tl.load(
                w_ptrs,
                mask=in_bounds[:, :, None] & d_mask[None, None, :],
                other=0.0,
            ).to(tl.float32)

        # Dot over D for every (n, k) pair at once: [BLOCK_N, BLOCK_K].
        dot_val = tl.sum(x_tile[:, None, :] * wv, axis=2)
        if HAS_QUAD:
            w2v = wv * wv - w2_mean[None, None, :]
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
        key=["V", "D_PAD", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DQ"],
        prune_configs_by={"early_config_prune": _prune_kd_fwd_dx},
    )
    @triton.jit
    def _linear_kd_dx_kernel(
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

        for v_start in range(0, V, BLOCK_V):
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

    @triton.autotune(
        configs=_KD_DW_CONFIGS,
        key=["V", "D_PAD", "USE_IEEE", "PROB_SCALE", "IS_TEMP_ONE", "NEED_CE", "HAS_BIAS", "HAS_QUAD", "HAS_ZLOSS", "NEEDS_DW", "NEEDS_DB", "FUSE_DW2"],
        prune_configs_by={"early_config_prune": _prune_kd_dw},
    )
    @triton.jit
    def _linear_kd_dw_kernel(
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
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        max_s = tl.load(MAX_S_ptr)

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
            c_det_v = tl.load(c_det).to(tl.float32)
            w2_mean = tl.load(W2Mean_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2_tile = (w_tile.to(tl.float32) * w_tile.to(tl.float32) - w2_mean[None, :]).to(w_tile.dtype)

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)
        if HAS_QUAD and FUSE_DW2:
            # g_w2 dense tile (before the c_det factor) for the fused chain rule.
            dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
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
            q_step = BLOCK_N * stride_qn
        x_step = BLOCK_N * stride_xn
        inv_t_log2e = inv_t * LOG2E

        for n_start in range(0, N, BLOCK_N):
            n_offs = n_start + n_init
            if EVEN_N and EVEN_D:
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
                    # g_w2 dense tile before the c_det factor: dot(coeff, q).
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
            # Fused DW2 chain rule in registers:
            #   dw_out = dw_dense + 2*w*g_w2_dense - (2*w/V)*colsum_full
            # g_w2_dense = c_det * dw2_acc * (1/PROB_SCALE) * max_s; the one-hot
            # top-K/CE target terms (plus their chain rule) are merged by the host
            # into the existing dw_fp32.index_add_ calls.
            if PROB_SCALE != 1.0:
                g_w2_dense = c_det_v * dw2_acc * ((1.0 / PROB_SCALE) * max_s)
                dw_dense = dw_acc * ((1.0 / PROB_SCALE) * max_s)
            else:
                g_w2_dense = c_det_v * dw2_acc * max_s
                dw_dense = dw_acc * max_s
            colsum = tl.load(COLSUM_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_f = w_tile.to(tl.float32)
            dw_out = dw_dense + 2.0 * w_f * g_w2_dense - (2.0 / V) * w_f * colsum[None, :]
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
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask)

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                zero, zero, bias, quad_q, c_det, empty_f,
            )
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            ctx.mm_dtype = _matmul_dtype(x, weight)
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.ignore_index = int(ignore_index)
            ctx.has_quad = bool(has_quad)
            ctx.z_loss_weight = z_w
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

        t_c = (
            (targets if targets.dtype == torch.long else targets.long()).contiguous()
            if has_targets
            else torch.empty((1,), dtype=torch.long, device=device)
        )

        d_pad = max(16, _next_pow2(D))
        use_ieee = mm_dtype == torch.float32
        even_d = D == d_pad
        even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))

        lse2_t = torch.empty((N,), dtype=torch.float32, device=device)
        lse2_1 = (
            lse2_t
            if (is_temp_one or not (need_ce or has_zloss))
            else torch.empty((N,), dtype=torch.float32, device=device)
        )
        ce_loss_tok = (
            torch.empty((N,), dtype=torch.float32, device=device)
            if need_ce
            else torch.empty((1,), dtype=torch.float32, device=device)
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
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
            )

            s_topk_logits = torch.empty((N, K), dtype=torch.float32, device=device)
            if K > 0:
                if os.environ.get("KD_VEC_GATHER", "0") == "1":
                    # BLOCK_K-vectorized gather (v4 pass 2). Opt-in pending GPU
                    # validation; the scalar-k kernel remains the default.
                    gather_block_n = 16
                    gather_block_k = _next_pow2(K)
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
            lse_t_nat = lse2_t * ln2
            kl_per_tok, a_kl, b_kl = compute_topk_kd_stats(
                s_topk_logits=s_topk_logits,
                lse_t=lse_t_nat,
                topk_logits=topk_logits,
                temperature=temperature,
                tail_bucket=tail_bucket,
                teacher_logZ=teacher_logZ,
                kl_mode=kl_mode,
                skew_alpha=skew_alpha,
            )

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

        ctx.save_for_backward(
            x_mm, w_mm, idx_c, targets, kl_mask, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom,
            bias, q_mm, c_det_c, w2_mean,
        )
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.mm_dtype = mm_dtype
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.ignore_index = int(ignore_index)
        ctx.has_quad = bool(has_quad)
        ctx.z_loss_weight = z_w

        return kl_sum / kl_denom, ce_sum / ce_denom, z_loss_mean

    @staticmethod
    def backward(
        ctx,
        grad_kl: Optional[torch.Tensor],
        grad_ce: Optional[torch.Tensor],
        grad_z: Optional[torch.Tensor],
    ):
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
        ) = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        w_dtype = ctx.w_dtype
        mm_dtype = ctx.mm_dtype
        temperature = ctx.temperature
        alpha = ctx.alpha
        ignore_index = ctx.ignore_index
        has_quad = bool(getattr(ctx, "has_quad", False)) and q_mm is not None
        z_w = float(getattr(ctx, "z_loss_weight", 0.0))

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
            grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db, dq, dc, None)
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
            prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
            even_d = D == d_pad
            even_v = _even_divisible(V, _config_axis_values(_KD_FWD_DX_CONFIGS, "BLOCK_V"))
            even_n = _even_divisible(N, _config_axis_values(_KD_DW_CONFIGS, "BLOCK_N"))

            dx: Optional[torch.Tensor] = None
            dq: Optional[torch.Tensor] = None
            dc: Optional[torch.Tensor] = None
            # dq_pre (before the c_det factor) is needed when the caller wants g_q
            # or g_c; the dx kernel accumulates the dense part of it.
            want_dq_pre = has_quad and (needs_dq or needs_dc)
            if needs_dx or want_dq_pre:
                # _linear_kd_dx_kernel stores dx_out unconditionally for every (n, d),
                # so dx_fp32 must be full (N, D) whenever the kernel launches even when
                # needs_dx is False and only want_dq_pre is True; dx is still only
                # cast and returned below when needs_dx is True.
                dx_fp32 = torch.empty((N, D), dtype=torch.float32, device=device)
                dq_pre_fp32 = (
                    torch.empty((N, D), dtype=torch.float32, device=device)
                    if want_dq_pre
                    else torch.empty((1, 1), dtype=torch.float32, device=device)
                )
                grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
                _linear_kd_dx_kernel[grid_n](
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

            dw: Optional[torch.Tensor] = None
            db: Optional[torch.Tensor] = None
            if needs_dw or want_db:
                do_fuse = _quad_dw2_fuse_enabled(has_quad, needs_dw, w_dtype, mm_dtype)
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
                if do_fuse:
                    coef_n = a_kl_eff.clone()
                    if need_kl and K > 0:
                        coef_n = coef_n + b_kl_eff.sum(dim=1)
                    if has_zloss:
                        coef_n = coef_n + z_coeff
                    colsum = (c_det_c * (coef_n.unsqueeze(-1) * q_mm.float()).sum(dim=0)).contiguous()
                else:
                    colsum = torch.empty((1,), dtype=torch.float32, device=device)
                grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
                _linear_kd_dw_kernel[grid_v](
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

        grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db, dq, dc, None)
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused L2-streaming Triton Linear-TopK-KD loss with automatic CPU/non-Triton fallback.

    Returns:
        (total_loss, kl_loss, ce_loss)

    `z_loss_weight` adds `z_w * mean_over_valid(logsumexp(z)^2)` on the UNSCALED
    (T=1) student logits to `total_loss` at full weight (not blended by `alpha`).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', or 'jsd'."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(
            f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}"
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

    if should_use_triton_kd(x, weight, bias=bias) and not t_logits.requires_grad:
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
    )


# ---------------------------------------------------------------------------
# Multi-exit (E >= 1) top-K KD entry point (v4 pass 2, stage 2)
# ---------------------------------------------------------------------------
#
# `triton_topk_kd_loss_multi` computes the top-K KD + CE loss for E stacked exits
# sharing (weight, teacher top-K, targets, masks). On CUDA with Triton it launches
# the proven per-exit `_TritonTopKKDFunction` once per exit with all host-side
# preparation (index/mask/logit reshaping, stats) shared across exits; on CPU or
# without Triton it falls back to E exact `chunked_topk_kd_loss` calls stacked into
# [E] tensors. A single-pass W-streaming fused multi-exit KD kernel (mirroring the
# multi-exit CE kernels in triton_ce.py) is deferred: the KD kernels additionally
# carry the top-K gather, tail-bucket and skew-KL logic, and blind-fusing them
# without GPU validation risks silent numerical regressions.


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-K KD + CE loss for E stacked exits sharing (weight, teacher top-K, targets).

    `hidden_embs` is [E, ..., D] (quad_embs likewise when the quad head is active).
    Returns (total [E], kl [E], ce [E]) fp32 tensors, matching E independent calls
    to `triton_topk_kd_loss`. On CUDA+Triton each exit launches the fused
    L2-streaming kernel (W is streamed once per exit per pass); the host-side
    prep is shared. On CPU fall back to the exact chunked path per exit.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', or 'jsd'."
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    E = hidden_embs.shape[0]
    x_all = hidden_embs.reshape(E, -1, hidden_embs.shape[-1])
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
        q_all = quad_embs.reshape(E, -1, quad_embs.shape[-1])
        if q_all.shape != x_all.shape:
            raise ValueError(
                f"quad_embs shape {tuple(q_all.shape)} != hidden_embs shape {tuple(x_all.shape)}"
            )
        if not isinstance(c_det, torch.Tensor):
            c_det = torch.tensor(float(c_det), dtype=torch.float32, device=x_all.device)
    else:
        q_all = None

    N = x_all.shape[1]
    if N == 0:
        from losses import _zero_grad_loss

        z_tot = _zero_grad_loss((E,), x_all.device, x_all, weight, t_logits, bias, q_all, c_det)
        z_kl = _zero_grad_loss((E,), x_all.device, x_all, weight, t_logits, bias, q_all, c_det)
        z_ce = _zero_grad_loss((E,), x_all.device, x_all, weight, t_logits, bias, q_all, c_det)
        return z_tot, z_kl, z_ce

    use_triton = (
        should_use_triton_kd(x_all[0], weight, bias=bias)
        and not t_logits.requires_grad
    )
    totals = []
    kls = []
    ces = []
    for e in range(E):
        x_e = x_all[e]
        q_e = q_all[e] if use_quad else None
        if use_triton:
            kl_mean, ce_mean, z_mean = _TritonTopKKDFunction.apply(
                x_e,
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
                q_e,
                c_det if use_quad else None,
                float(z_loss_weight),
            )
        else:
            from losses import chunked_topk_kd_loss

            tot_mean, kl_mean, ce_mean = chunked_topk_kd_loss(
                x_e,
                weight,
                idx,
                t_logits,
                targets=t,
                temperature=temperature,
                alpha=alpha,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                kl_mask=km,
                tail_bucket=tail_bucket,
                teacher_logZ=t_logz,
                kl_mode=kl_mode,
                skew_alpha=skew_alpha,
                backend="chunked",
                bias=bias,
                quad_emb=q_e,
                c_det=c_det if use_quad else None,
                z_loss_weight=z_loss_weight,
            )
            z_mean = tot_mean - (alpha * kl_mean + (1.0 - alpha) * ce_mean)
        kls.append(kl_mean)
        ces.append(ce_mean)
        totals.append(alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean)
    return torch.stack(totals), torch.stack(kls), torch.stack(ces)


def gather_topk_logits_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_idx: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    quad_q: Optional[torch.Tensor] = None,
    w2_mean: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    block_n: int = 16,
    block_k: Optional[int] = None,
) -> torch.Tensor:
    """CPU/PyTorch emulation of the BLOCK_K-vectorized top-K gather kernel.

    Mirrors `_gather_topk_logits_kernel_vec` tile-for-tile: tokens are processed in
    `block_n` blocks and the K slots in `block_k` tiles (default next-pow2(K)), with
    out-of-bounds indices masked to zero contribution exactly like the kernel's
    `in_bounds` guard. Used by the pass-2 tests to validate kernel indexing without
    a GPU. Returns the [N, K] student top-K logits (fp32).
    """
    N, D = x.shape
    V, _ = weight.shape
    K = topk_idx.shape[1]
    device = x.device
    if block_k is None:
        block_k = _next_pow2(max(1, K))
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
            wv = weight[safe_idx].float()  # [C, Kt, D]
            dot = (x_tile.unsqueeze(1) * wv).sum(dim=-1)
            if has_quad:
                w2v = wv * wv - w2_mean.float()
                dot = dot + c_f * (q_tile.unsqueeze(1) * w2v).sum(dim=-1)
            if bias is not None:
                dot = dot + bias[safe_idx].float()
            dot = torch.where(in_bounds, dot, torch.zeros_like(dot))
            out[n0:n1, k0:k1] = dot
    return out
