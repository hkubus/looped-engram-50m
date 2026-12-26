"""Fused L2-streaming Triton Linear-TopK-KD kernel (forward + backward) with exact tail bucket.

Replaces the ~2.1 TB/step HBM traffic of `_ChunkedTopKKDFunction` on CUDA by streaming
the vocabulary projection matrix `W` (V, D) through L2 cache (30.3 MiB for Qwen V=248,320,
D=64 bf16) without ever materializing `[N, V]` or `[chunk, V]` logits in HBM.

Supports:
  - Exact residual tail bucket (`tail_bucket=True`) at `T == 1.0` (with offline top-K
    full-vocab logprobs) or any `T > 0` when `teacher_logZ` is provided.
  - Standard top-K renormalization when `tail_bucket=False` (or `T != 1.0` without `teacher_logZ`).
  - Both standard forward KL (`kl_mode="forward"`) and DistiLLM alpha-skew KL (`kl_mode="skew"`).
  - Optional hard-target CE (`targets != None`, `alpha < 1.0`) in the same V-loop pass.
  - Optional position mask (`kl_mask`, e.g. stride-2 offline shards) and `ignore_index`.
  - Clean PyTorch chunked fallback on CPU, when Triton is unavailable, or when `NO_FUSED_OPS=1`.
"""

from __future__ import annotations

import os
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
) -> int:
    if is_dw:
        static_rows = block_v
        stream_rows = block_n
    else:
        static_rows = block_n
        stream_rows = block_v
    return (static_rows + stream_rows * max(1, int(num_stages))) * int(d_pad) * int(elem_bytes)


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

    Args:
        s_topk_logits: Student raw logits at teacher top-K indices, shape (N, K), fp32.
        lse_t: Student full-vocab logsumexp(z / T), shape (N,), fp32.
        topk_logits: Teacher top-K log-probabilities (at T=1.0) or raw logits, shape (N, K).
        temperature: Softmax temperature T > 0.
        tail_bucket: Whether to include the exact residual tail bucket. Active when
            `temperature == 1.0` or `teacher_logZ is not None`; falls back to top-K
            renormalization when `temperature != 1.0` and `teacher_logZ is None`.
        teacher_logZ: Optional teacher full-vocab logsumexp(z_T / T), shape (N,).
        kl_mode: `"forward"` or `"skew"`.
        skew_alpha: Mixture weight lambda in [0, 1) for `"skew"` mode.
        eps: Numerical floor for tail probability and log stability.

    Returns:
        (kl_per_tok, a_kl, b_kl) with shapes `(N,)`, `(N,)`, `(N, K)` in fp32.
    """
    if kl_mode not in ("forward", "skew"):
        raise ValueError(f"Unknown kl_mode {kl_mode!r}. Expected 'forward' or 'skew'.")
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

    if kl_mode == "forward":
        kl_topk = torch.where(
            t_probs > 0.0, t_probs * (t_logp_eff - s_topk_logp), zero_k
        ).sum(dim=-1)
        if use_tail:
            kl_tail = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(q_s)),
                zero_n,
            )
            kl_per_tok = (kl_topk + kl_tail) * t2
            gamma = torch.where(tail_active, (tau_t / q_s).clamp(max=100.0), zero_n)
            a_kl = m_t - gamma * m_s
            b_kl = (gamma.unsqueeze(-1) * s_topk_probs * valid_k_f) - t_probs
        else:
            kl_per_tok = kl_topk * t2
            a_kl = m_t
            b_kl = -t_probs
    else:
        lam = float(skew_alpha)
        one_m_lam = 1.0 - lam
        mix_topk = (lam * t_probs + one_m_lam * s_topk_probs).clamp(min=eps)
        kl_topk = torch.where(
            t_probs > 0.0, t_probs * (t_logp_eff - torch.log(mix_topk)), zero_k
        ).sum(dim=-1)
        w_k = (one_m_lam * t_probs * s_topk_probs) / mix_topk
        if use_tail:
            mix_tail = (lam * tau_t + one_m_lam * q_s).clamp(min=eps)
            kl_tail = torch.where(
                tau_t > 0.0,
                tau_t * (torch.log(tau_t.clamp(min=eps)) - torch.log(mix_tail)),
                zero_n,
            )
            kl_per_tok = (kl_topk + kl_tail) * t2
            gamma = torch.where(tail_active, ((one_m_lam * tau_t) / mix_tail).clamp(max=100.0), zero_n)
            a_kl = w_k.sum(dim=-1) - gamma * m_s
            b_kl = (gamma.unsqueeze(-1) * s_topk_probs * valid_k_f) - w_k
        else:
            kl_per_tok = kl_topk * t2
            a_kl = w_k.sum(dim=-1)
            b_kl = -w_k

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
            kept = [
                c
                for c in configs
                if _estimate_kd_smem_bytes(
                    int(c.kwargs.get("BLOCK_N", 64)),
                    int(c.kwargs.get("BLOCK_V", 64)),
                    d_pad,
                    int(getattr(c, "num_stages", 2)),
                    elem_bytes,
                    is_dw=is_dw,
                )
                <= budget
            ]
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
            return [
                min(
                    configs,
                    key=lambda c: _estimate_kd_smem_bytes(
                        int(c.kwargs.get("BLOCK_N", 64)),
                        int(c.kwargs.get("BLOCK_V", 64)),
                        d_pad,
                        int(getattr(c, "num_stages", 2)),
                        elem_bytes,
                        is_dw=is_dw,
                    ),
                )
            ]

        return _prune

    _prune_kd_fwd_dx = _make_kd_smem_pruner(is_dw=False)
    _prune_kd_dw = _make_kd_smem_pruner(is_dw=True)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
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
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        inv_t,
        ignore_index,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        IS_TEMP_ONE: tl.constexpr,
        NEED_CE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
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
                p = tl.exp2(logits_2 - m_new[:, None])
                l_t = l_t * alpha_m + tl.sum(p, axis=1)
                m_t = m_new
            else:
                logits_t2 = logits * inv_t_log2e
                m_blk_t = tl.max(logits_t2, axis=1)
                m_new_t = tl.maximum(m_t, m_blk_t)
                alpha_t = tl.where(m_new_t == float("-inf"), 0.0, tl.exp2(m_t - m_new_t))
                p_t = tl.exp2(logits_t2 - m_new_t[:, None])
                l_t = l_t * alpha_t + tl.sum(p_t, axis=1)
                m_t = m_new_t

                if NEED_CE:
                    logits_12 = logits * LOG2E
                    m_blk_1 = tl.max(logits_12, axis=1)
                    m_new_1 = tl.maximum(m_1, m_blk_1)
                    alpha_1 = tl.where(m_new_1 == float("-inf"), 0.0, tl.exp2(m_1 - m_new_1))
                    p_1 = tl.exp2(logits_12 - m_new_1[:, None])
                    l_1 = l_1 * alpha_1 + tl.sum(p_1, axis=1)
                    m_1 = m_new_1

            w_ptrs += w_step

        lse2_t = m_t + tl.log2(l_t)
        tl.store(LSE2_T_ptr + n_offs, lse2_t, mask=n_mask)

        if NEED_CE:
            lse2_1 = lse2_t if IS_TEMP_ONE else (m_1 + tl.log2(l_1))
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
            if HAS_BIAS:
                b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
                target_logit = target_logit + b_target
            ce_loss_i = tl.where(valid, lse2_1 * LN2 - target_logit, 0.0)
            tl.store(CE_LOSS_ptr + n_offs, ce_loss_i, mask=n_mask)
            if not IS_TEMP_ONE:
                lse2_1_store = tl.where(valid, lse2_1, float("inf"))
                tl.store(LSE2_1_ptr + n_offs, lse2_1_store, mask=n_mask)

    @triton.jit
    def _gather_topk_logits_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        IDX_ptr,
        OUT_ptr,
        N,
        V,
        K,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_in,
        stride_ik,
        stride_on,
        stride_ok,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n = pid // K
        k = pid % K
        if n >= N:
            return
        d_offs = tl.arange(0, D_PAD)
        d_mask = d_offs < D

        x_ptrs = X_ptr + n.to(tl.int64) * stride_xn + d_offs.to(tl.int64) * stride_xd
        idx_val = tl.load(IDX_ptr + n.to(tl.int64) * stride_in + k.to(tl.int64) * stride_ik).to(tl.int64)
        in_bounds = (idx_val >= 0) & (idx_val < V)
        safe_idx = tl.where(in_bounds, idx_val, 0)
        w_ptrs = W_ptr + safe_idx * stride_wv + d_offs.to(tl.int64) * stride_wd
        w_mask = d_mask & in_bounds

        if EVEN_D:
            xv = tl.load(x_ptrs).to(tl.float32)
        else:
            xv = tl.load(x_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)

        dot_val = tl.sum(xv * wv, axis=0)
        if HAS_BIAS:
            dot_val = dot_val + tl.load(B_ptr + safe_idx, mask=in_bounds, other=0.0).to(tl.float32)
        dot_val = tl.where(in_bounds, dot_val, 0.0)
        tl.store(OUT_ptr + n.to(tl.int64) * stride_on + k.to(tl.int64) * stride_ok, dot_val)

    @triton.autotune(
        configs=_KD_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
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
        REL_A_CE_ptr,
        MAX_S_ptr,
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
        inv_t,
        N_BUCKET,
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

        lse2_t = tl.load(LSE2_T_ptr + n_offs, mask=n_mask, other=float("inf"))
        rel_a_kl = tl.load(REL_A_KL_ptr + n_offs, mask=n_mask, other=0.0)
        if NEED_CE:
            rel_a_ce = tl.load(REL_A_CE_ptr + n_offs, mask=n_mask, other=0.0)
            if not IS_TEMP_ONE:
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
                p_t = tl.exp2(logits * LOG2E - lse2_t[:, None])
                if NEED_CE:
                    coeff = (rel_a_kl + rel_a_ce)[:, None] * p_t
                else:
                    coeff = rel_a_kl[:, None] * p_t
            else:
                p_t = tl.exp2(logits * inv_t_log2e - lse2_t[:, None])
                coeff = rel_a_kl[:, None] * p_t
                if NEED_CE:
                    p_1 = tl.exp2(logits * LOG2E - lse2_1[:, None])
                    coeff = coeff + rel_a_ce[:, None] * p_1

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

    @triton.autotune(
        configs=_KD_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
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
        REL_A_CE_ptr,
        MAX_S_ptr,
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
        inv_t,
        N_BUCKET,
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
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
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

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x_ptrs = (
            X_ptr
            + n_init[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        x_step = BLOCK_N * stride_xn
        inv_t_log2e = inv_t * LOG2E

        for n_start in range(0, N, BLOCK_N):
            n_offs = n_start + n_init
            if EVEN_N and EVEN_D:
                lse2_t = tl.load(LSE2_T_ptr + n_offs, eviction_policy="evict_last")
                rel_a_kl = tl.load(REL_A_KL_ptr + n_offs, eviction_policy="evict_last")
                if NEED_CE:
                    rel_a_ce = tl.load(REL_A_CE_ptr + n_offs, eviction_policy="evict_last")
                    if not IS_TEMP_ONE:
                        lse2_1 = tl.load(LSE2_1_ptr + n_offs, eviction_policy="evict_last")
                x_tile = tl.load(x_ptrs, eviction_policy="evict_last")
            else:
                n_mask = n_offs < N
                lse2_t = tl.load(
                    LSE2_T_ptr + n_offs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
                rel_a_kl = tl.load(
                    REL_A_KL_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                )
                if NEED_CE:
                    rel_a_ce = tl.load(
                        REL_A_CE_ptr + n_offs, mask=n_mask, other=0.0, eviction_policy="evict_last"
                    )
                    if not IS_TEMP_ONE:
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
                if NEED_CE:
                    coeff = (rel_a_kl + rel_a_ce)[None, :] * p_t
                else:
                    coeff = rel_a_kl[None, :] * p_t
            else:
                p_t = tl.exp2(logits * inv_t_log2e - lse2_t[None, :])
                coeff = rel_a_kl[None, :] * p_t
                if NEED_CE:
                    p_1 = tl.exp2(logits * LOG2E - lse2_1[None, :])
                    coeff = coeff + rel_a_ce[None, :] * p_1

            if NEEDS_DB:
                db_acc += tl.sum(coeff, axis=1)
            if NEEDS_DW:
                if PROB_SCALE != 1.0:
                    coeff_cast = (coeff * PROB_SCALE).to(w_tile.dtype)
                else:
                    coeff_cast = coeff.to(w_tile.dtype)

                if USE_IEEE:
                    dw_acc = tl.dot(
                        coeff_cast, x_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dw_acc = tl.dot(coeff_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)
            x_ptrs += x_step

        if NEEDS_DW:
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, D = x.shape
        V, _ = weight.shape
        K = topk_idx.shape[1]
        device = x.device
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != V):
            raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={V}")

        if N == 0 or V == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            empty_f = torch.empty((0,), dtype=torch.float32, device=device)
            empty_k = torch.empty((0, K), dtype=torch.float32, device=device)
            ctx.save_for_backward(
                x, weight, topk_idx, targets, kl_mask, empty_f, empty_f, empty_f, empty_k, zero, zero, bias
            )
            ctx.x_dtype = x.dtype
            ctx.w_dtype = weight.dtype
            ctx.mm_dtype = _matmul_dtype(x, weight)
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.ignore_index = int(ignore_index)
            return zero, zero.clone()

        mm_dtype = _matmul_dtype(x, weight)
        x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
        w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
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
        n_bucket = _next_pow2(N)
        use_ieee = mm_dtype == torch.float32
        even_d = D == d_pad
        even_v = (V % 256) == 0

        lse2_t = torch.empty((N,), dtype=torch.float32, device=device)
        lse2_1 = (
            lse2_t
            if (is_temp_one or not need_ce)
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
                N,
                V,
                D,
                x_mm.stride(0),
                x_mm.stride(1),
                w_mm.stride(0),
                w_mm.stride(1),
                inv_t,
                int(ignore_index),
                N_BUCKET=n_bucket,
                D_PAD=d_pad,
                EVEN_D=even_d,
                EVEN_V=even_v,
                USE_IEEE=use_ieee,
                IS_TEMP_ONE=is_temp_one,
                NEED_CE=need_ce,
                HAS_BIAS=has_bias,
            )

            s_topk_logits = torch.empty((N, K), dtype=torch.float32, device=device)
            if K > 0:
                _gather_topk_logits_kernel[(N * K,)](
                    x_mm,
                    w_mm,
                    b_arg,
                    idx_c,
                    s_topk_logits,
                    N,
                    V,
                    K,
                    D,
                    x_mm.stride(0),
                    x_mm.stride(1),
                    w_mm.stride(0),
                    w_mm.stride(1),
                    idx_c.stride(0),
                    idx_c.stride(1),
                    s_topk_logits.stride(0),
                    s_topk_logits.stride(1),
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    HAS_BIAS=has_bias,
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

        ctx.save_for_backward(
            x_mm, w_mm, idx_c, targets, kl_mask, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, bias
        )
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.mm_dtype = mm_dtype
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.ignore_index = int(ignore_index)

        return kl_sum / kl_denom, ce_sum / ce_denom

    @staticmethod
    def backward(ctx, grad_kl: Optional[torch.Tensor], grad_ce: Optional[torch.Tensor]):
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
        ) = ctx.saved_tensors
        x_dtype = ctx.x_dtype
        w_dtype = ctx.w_dtype
        mm_dtype = ctx.mm_dtype
        temperature = ctx.temperature
        alpha = ctx.alpha
        ignore_index = ctx.ignore_index

        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dw = bool(ctx.needs_input_grad[1])
        want_db = (bias is not None) and (len(ctx.needs_input_grad) > 13) and bool(ctx.needs_input_grad[13])
        N, D = x_mm.shape
        V, _ = w_mm.shape
        K = idx_c.shape[1]

        if (
            N == 0
            or V == 0
            or (not needs_dx and not needs_dw and not want_db)
            or (grad_kl is None and grad_ce is None)
        ):
            dx = torch.zeros((N, D), dtype=x_dtype, device=x_mm.device) if needs_dx else None
            dw = torch.zeros((V, D), dtype=w_dtype, device=w_mm.device) if needs_dw else None
            db = torch.zeros_like(bias) if (want_db and bias is not None) else None
            grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db)
            return grads[: len(ctx.needs_input_grad)]

        device = x_mm.device
        is_temp_one = float(temperature) == 1.0
        inv_t = 1.0 / float(temperature)
        has_targets = targets is not None
        need_ce = has_targets and (alpha < 1.0) and (grad_ce is not None)
        need_kl = grad_kl is not None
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
            else:
                ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
                kl_valid_f = (
                    kl_mask.to(torch.float32)
                    if kl_mask is not None
                    else torch.ones((N,), dtype=torch.float32, device=device)
                )
                safe_t = None

            idx_valid = (idx_c >= 0) & (idx_c < V)
            safe_idx_c = idx_c.clamp(0, max(V - 1, 0))
            a_kl_eff = (kl_valid_f * a_kl * kl_scale).contiguous()
            a_ce_eff = (ce_valid_f * ce_scale).contiguous() if need_ce else torch.zeros((N,), dtype=torch.float32, device=device)
            b_kl_eff = (kl_valid_f.unsqueeze(-1) * b_kl * idx_valid.to(torch.float32) * kl_scale).contiguous()

            max_s = torch.maximum(a_kl_eff.abs().max(), a_ce_eff.abs().max()).clamp(min=1e-30)
            rel_a_kl = (a_kl_eff / max_s).contiguous()
            rel_a_ce = (a_ce_eff / max_s).contiguous()
            max_s_buf = max_s.reshape(1).contiguous()

            d_pad = max(16, _next_pow2(D))
            n_bucket = _next_pow2(N)
            use_ieee = mm_dtype == torch.float32
            prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
            even_d = D == d_pad
            even_v = (V % 256) == 0
            even_n = (N % 256) == 0

            dx: Optional[torch.Tensor] = None
            if needs_dx:
                dx_fp32 = torch.empty((N, D), dtype=torch.float32, device=device)
                grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
                _linear_kd_dx_kernel[grid_n](
                    x_mm,
                    w_mm,
                    b_arg,
                    lse2_t,
                    lse2_1,
                    rel_a_kl,
                    rel_a_ce,
                    max_s_buf,
                    dx_fp32,
                    N,
                    V,
                    D,
                    x_mm.stride(0),
                    x_mm.stride(1),
                    w_mm.stride(0),
                    w_mm.stride(1),
                    dx_fp32.stride(0),
                    dx_fp32.stride(1),
                    inv_t,
                    N_BUCKET=n_bucket,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    EVEN_V=even_v,
                    PROB_SCALE=prob_scale,
                    USE_IEEE=use_ieee,
                    IS_TEMP_ONE=is_temp_one,
                    NEED_CE=need_ce,
                    HAS_BIAS=has_bias,
                )
                # Sparse top-K contribution: sum_k b_kl_eff[n, k] * W[idx[n, k]]
                # Chunked vectorized gather avoids 4*K Python-loop kernel launches & K passes over dx_fp32.
                if need_kl and K > 0:
                    sp_chunk = max(1, min(N, (16384 * 8) // max(1, K)))
                    for s0 in range(0, N, sp_chunk):
                        s1 = min(s0 + sp_chunk, N)
                        w_sel = w_mm[safe_idx_c[s0:s1]].float()  # [C, K, D]
                        dx_fp32[s0:s1].add_(
                            (b_kl_eff[s0:s1].unsqueeze(-1) * w_sel).sum(dim=1)
                        )
                # Sparse CE target contribution: -a_ce_eff[n] * W[target_n]
                if need_ce and safe_t is not None:
                    w_t = w_mm.index_select(0, safe_t).float()
                    dx_fp32.sub_(a_ce_eff.unsqueeze(-1) * w_t)
                dx = dx_fp32.to(x_dtype)

            dw: Optional[torch.Tensor] = None
            db: Optional[torch.Tensor] = None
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
                _linear_kd_dw_kernel[grid_v](
                    x_mm,
                    w_mm,
                    b_arg,
                    lse2_t,
                    lse2_1,
                    rel_a_kl,
                    rel_a_ce,
                    max_s_buf,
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
                    inv_t,
                    N_BUCKET=n_bucket,
                    D_PAD=d_pad,
                    EVEN_D=even_d,
                    EVEN_N=even_n,
                    PROB_SCALE=prob_scale,
                    USE_IEEE=use_ieee,
                    IS_TEMP_ONE=is_temp_one,
                    NEED_CE=need_ce,
                    HAS_BIAS=has_bias,
                    NEEDS_DW=needs_dw,
                    NEEDS_DB=want_db,
                )
                if needs_dw:
                    x_fp32 = x_mm.float()
                    if need_kl and K > 0:
                        sp_chunk = max(1, min(N, (16384 * 8) // max(1, K)))
                        for s0 in range(0, N, sp_chunk):
                            s1 = min(s0 + sp_chunk, N)
                            vals = (b_kl_eff[s0:s1].unsqueeze(-1) * x_fp32[s0:s1].unsqueeze(1)).reshape(-1, D)
                            dw_fp32.index_add_(0, safe_idx_c[s0:s1].reshape(-1), vals)
                    if need_ce and safe_t is not None:
                        dw_fp32.index_add_(0, safe_t, -(a_ce_eff.unsqueeze(-1) * x_fp32))
                    dw = dw_fp32.to(w_dtype)
                if want_db and bias is not None:
                    if need_kl and K > 0:
                        db_fp32.index_add_(0, safe_idx_c.reshape(-1), b_kl_eff.reshape(-1))
                    if need_ce and safe_t is not None:
                        db_fp32.index_add_(0, safe_t, -a_ce_eff)
                    db = db_fp32.to(bias.dtype)

        grads = (dx, dw, None, None, None, None, None, None, None, None, None, None, None, db)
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused L2-streaming Triton Linear-TopK-KD loss with automatic CPU/non-Triton fallback.

    Returns:
        (total_loss, kl_loss, ce_loss)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew"):
        raise ValueError(f"Unknown kl_mode {kl_mode!r}. Expected 'forward' or 'skew'.")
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

    if should_use_triton_kd(x, weight, bias=bias) and not t_logits.requires_grad:
        kl_mean, ce_mean = _TritonTopKKDFunction.apply(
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
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean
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
    )
