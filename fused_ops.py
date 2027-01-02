"""Fused Triton kernels (with exact PyTorch CPU fallbacks) for Blackwell (sm_120).

Provides zero-graph-break `torch.library.custom_op` ops for the 28-layer unrolled loop:
  1. `fused_qkv_qk_norm_rope`: single-pass fused QKV split + QK RMSNorm + interleaved RoPE
     on CUDA (1 kernel fwd, 1 deterministic zero-atomic kernel bwd writing directly into
     contiguous `dqkv`), eliminating intermediate Q/K norm buffers and `split_backward` cat.
  2. `fused_swiglu`: single-pass `silu(gate) * up` directly on fused `gate_up` (..., 2*d_ff),
     with single-pass backward writing directly into contiguous `d_gate_up` (zero `torch.cat`).
  3. `fused_add_rms_norm`: single-pass residual add `h = x + residual` + RMSNorm `y = rms_norm(h, w)`,
     with deterministic zero-atomic backward fusing `dh_from_norm + dh_residual` directly into
     one gradient tensor (eliminating ~56 residual HBM round-trips in fwd and bwd).
"""

from __future__ import annotations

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


def has_triton_fused_ops() -> bool:
    return HAS_TRITON


def _cuda_cc_at_least(device, cc=(8, 9)) -> bool:
    """True when `device` is a CUDA GPU with compute capability >= `cc`."""
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return tuple(torch.cuda.get_device_capability(device)) >= tuple(cc)
    except Exception:
        return False


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


if HAS_TRITON:
    @triton.jit
    def _qkv_qk_norm_rope_fwd_kernel(
        QKV_ptr,
        QW_ptr,
        KW_ptr,
        COS_ptr,
        SIN_ptr,
        Q_OUT_ptr,
        K_OUT_ptr,
        V_OUT_ptr,
        Q_RSTD_ptr,
        K_RSTD_ptr,
        N,
        T,
        stride_qkv_b,
        stride_qkv_t,
        stride_qkv_n,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        H_TOT: tl.constexpr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PER_HEAD_WEIGHT: tl.constexpr,
        ROPE_BATCHED: tl.constexpr,
        QKV_CONTIGUOUS: tl.constexpr,
        HAS_V_RES: tl.constexpr,
        V_RES_ptr=None,
        VLAM_ptr=None,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        stride_cs_pos=0,
        N_ROT: tl.constexpr = -1,
        RETURN_PRE_ROPE_K: tl.constexpr = False,
        HAS_SSMAX: tl.constexpr = False,
        LOGN_BATCHED: tl.constexpr = False,
        DA_K_OUT_ptr=None,
        SSMAX_S_ptr=None,
        SSMAX_LOGN_ptr=None,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        h_i64 = h.to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        EFF_N_ROT: tl.constexpr = D_HALF if N_ROT < 0 else N_ROT
        cs_stride = D_HALF if N_ROT < 0 else stride_cs_pos

        if h < H_Q + H_KV:
            if EFF_N_ROT == D_HALF // 2 and D >= 4:
                d_lo = tl.arange(0, D_HALF)
                d_hi = D_HALF + d_lo
                if QKV_CONTIGUOUS:
                    base_qkv = QKV_ptr + n_offs[:, None].to(tl.int64) * stride_qkv_n + h_i64 * D
                else:
                    b_idx = (n_offs // T).to(tl.int64)
                    t_idx = (n_offs % T).to(tl.int64)
                    base_qkv = (
                        QKV_ptr
                        + b_idx[:, None] * stride_qkv_b
                        + t_idx[:, None] * stride_qkv_t
                        + h_i64 * D
                    )
                x_lo = tl.load(base_qkv + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                x_hi = tl.load(base_qkv + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=1)
                rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)

                if h < H_Q:
                    w_base = QW_ptr + (h_i64 * D if PER_HEAD_WEIGHT else 0)
                else:
                    hk_w = (h - H_Q).to(tl.int64)
                    w_base = KW_ptr + (hk_w * D if PER_HEAD_WEIGHT else 0)
                w_lo = tl.load(w_base + d_lo).to(tl.float32)
                w_hi = tl.load(w_base + d_hi).to(tl.float32)

                u_lo = x_lo * rstd[:, None] * w_lo[None, :]
                u_hi = x_hi * rstd[:, None] * w_hi[None, :]

                if RETURN_PRE_ROPE_K:
                    if h >= H_Q:
                        hk_i64_da = (h - H_Q).to(tl.int64)
                        da_base = DA_K_OUT_ptr + n_offs[:, None].to(tl.int64) * (H_KV * D) + hk_i64_da * D
                        tl.store(da_base + d_lo[None, :], u_lo.to(DA_K_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                        tl.store(da_base + d_hi[None, :], u_hi.to(DA_K_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])

                rot_offs = tl.arange(0, EFF_N_ROT)
                pos = n_offs if ROPE_BATCHED else (n_offs % T)
                cs_offs = pos[:, None].to(tl.int64) * cs_stride + rot_offs[None, :]
                cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                u_lo_e, u_lo_o = tl.split(tl.reshape(u_lo, [BLOCK_N, EFF_N_ROT, 2]))
                y_lo_e = u_lo_e * cos - u_lo_o * sin
                y_lo_o = u_lo_e * sin + u_lo_o * cos
                y_lo = tl.reshape(tl.join(y_lo_e, y_lo_o), [BLOCK_N, D_HALF])
                y_hi = u_hi

                if h < H_Q:
                    if HAS_SSMAX:
                        s_raw_h = tl.load(SSMAX_S_ptr + h_i64).to(tl.float32)
                        s_soft_h = tl.where(s_raw_h > 20.0, s_raw_h, tl.log(1.0 + tl.exp(s_raw_h)))
                        log_pos = n_offs if LOGN_BATCHED else (n_offs % T)
                        log_n = tl.load(
                            SSMAX_LOGN_ptr + log_pos.to(tl.int64), mask=n_mask, other=0.0
                        ).to(tl.float32)
                        gamma = s_soft_h * log_n
                        y_lo = y_lo * gamma[:, None]
                        y_hi = y_hi * gamma[:, None]
                    out_base = Q_OUT_ptr + n_offs[:, None].to(tl.int64) * (H_Q * D) + h_i64 * D
                    tl.store(out_base + d_lo[None, :], y_lo.to(Q_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                    tl.store(out_base + d_hi[None, :], y_hi.to(Q_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                    tl.store(Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, rstd, mask=n_mask)
                else:
                    hk_i64 = (h - H_Q).to(tl.int64)
                    out_base = K_OUT_ptr + n_offs[:, None].to(tl.int64) * (H_KV * D) + hk_i64 * D
                    tl.store(out_base + d_lo[None, :], y_lo.to(K_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                    tl.store(out_base + d_hi[None, :], y_hi.to(K_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                    tl.store(K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, rstd, mask=n_mask)
            else:
                if QKV_CONTIGUOUS:
                    qkv_ptrs = (
                        QKV_ptr
                        + n_offs[:, None].to(tl.int64) * stride_qkv_n
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                else:
                    b_idx = (n_offs // T).to(tl.int64)
                    t_idx = (n_offs % T).to(tl.int64)
                    qkv_ptrs = (
                        QKV_ptr
                        + b_idx[:, None] * stride_qkv_b
                        + t_idx[:, None] * stride_qkv_t
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0)
                x_f = x.to(tl.float32)

                if h < H_Q:
                    if PER_HEAD_WEIGHT:
                        w = tl.load(QW_ptr + h_i64 * D + d_offs).to(tl.float32)
                    else:
                        w = tl.load(QW_ptr + d_offs).to(tl.float32)
                else:
                    if PER_HEAD_WEIGHT:
                        hk_w = (h - H_Q).to(tl.int64)
                        w = tl.load(KW_ptr + hk_w * D + d_offs).to(tl.float32)
                    else:
                        w = tl.load(KW_ptr + d_offs).to(tl.float32)

                if EFF_N_ROT == 0:
                    sum_sq = tl.sum(x_f * x_f, axis=1)
                    rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)
                    u_f = x_f * rstd[:, None] * w[None, :]
                    if RETURN_PRE_ROPE_K:
                        if h >= H_Q:
                            hk_i64_da = (h - H_Q).to(tl.int64)
                            da_ptrs = (
                                DA_K_OUT_ptr
                                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                                + hk_i64_da * D
                                + d_offs[None, :]
                            )
                            tl.store(da_ptrs, u_f.to(DA_K_OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
                    y_f = u_f
                else:
                    x_even, x_odd = tl.split(tl.reshape(x_f, [BLOCK_N, D_HALF, 2]))
                    sum_sq = tl.sum(x_even * x_even + x_odd * x_odd, axis=1)
                    rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)
                    w_even, w_odd = tl.split(tl.reshape(w, [D_HALF, 2]))

                    u_even = x_even * rstd[:, None] * w_even[None, :]
                    u_odd = x_odd * rstd[:, None] * w_odd[None, :]
                    if RETURN_PRE_ROPE_K:
                        if h >= H_Q:
                            hk_i64_da = (h - H_Q).to(tl.int64)
                            u_full = tl.reshape(tl.join(u_even, u_odd), [BLOCK_N, D]).to(
                                DA_K_OUT_ptr.dtype.element_ty
                            )
                            da_ptrs = (
                                DA_K_OUT_ptr
                                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                                + hk_i64_da * D
                                + d_offs[None, :]
                            )
                            tl.store(da_ptrs, u_full, mask=n_mask[:, None])

                    half_offs = tl.arange(0, D_HALF)
                    if ROPE_BATCHED:
                        pos = n_offs
                    else:
                        pos = n_offs % T
                    cs_offs = pos[:, None].to(tl.int64) * cs_stride + half_offs[None, :]
                    cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                    sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                    y_even = u_even * cos - u_odd * sin
                    y_odd = u_even * sin + u_odd * cos
                    y_f = tl.reshape(tl.join(y_even, y_odd), [BLOCK_N, D])

                if h < H_Q:
                    if HAS_SSMAX:
                        s_raw_h = tl.load(SSMAX_S_ptr + h_i64).to(tl.float32)
                        s_soft_h = tl.where(s_raw_h > 20.0, s_raw_h, tl.log(1.0 + tl.exp(s_raw_h)))
                        log_pos = n_offs if LOGN_BATCHED else (n_offs % T)
                        log_n = tl.load(
                            SSMAX_LOGN_ptr + log_pos.to(tl.int64), mask=n_mask, other=0.0
                        ).to(tl.float32)
                        gamma = s_soft_h * log_n
                        y_f = y_f * gamma[:, None]
                    y_q = y_f.to(Q_OUT_ptr.dtype.element_ty)
                    q_ptrs = (
                        Q_OUT_ptr
                        + n_offs[:, None].to(tl.int64) * (H_Q * D)
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                    tl.store(q_ptrs, y_q, mask=n_mask[:, None])
                    tl.store(Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, rstd, mask=n_mask)
                else:
                    y_k = y_f.to(K_OUT_ptr.dtype.element_ty)
                    hk_i64 = (h - H_Q).to(tl.int64)
                    k_ptrs = (
                        K_OUT_ptr
                        + n_offs[:, None].to(tl.int64) * (H_KV * D)
                        + hk_i64 * D
                        + d_offs[None, :]
                    )
                    tl.store(k_ptrs, y_k, mask=n_mask[:, None])
                    tl.store(K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, rstd, mask=n_mask)
        else:
            if QKV_CONTIGUOUS:
                qkv_ptrs = (
                    QKV_ptr
                    + n_offs[:, None].to(tl.int64) * stride_qkv_n
                    + h_i64 * D
                    + d_offs[None, :]
                )
            else:
                b_idx = (n_offs // T).to(tl.int64)
                t_idx = (n_offs % T).to(tl.int64)
                qkv_ptrs = (
                    QKV_ptr
                    + b_idx[:, None] * stride_qkv_b
                    + t_idx[:, None] * stride_qkv_t
                    + h_i64 * D
                    + d_offs[None, :]
                )
            x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0)
            hv_i64 = (h - H_Q - H_KV).to(tl.int64)
            v_ptrs = (
                V_OUT_ptr
                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                + hv_i64 * D
                + d_offs[None, :]
            )
            if HAS_V_RES:
                b_idx_v = (n_offs // T).to(tl.int64)
                t_idx_v = (n_offs % T).to(tl.int64)
                vr_ptrs = (
                    V_RES_ptr
                    + b_idx_v[:, None] * stride_vr_b
                    + t_idx_v[:, None] * stride_vr_t
                    + hv_i64 * stride_vr_h
                    + d_offs[None, :]
                )
                v_res = tl.load(vr_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                lam = tl.load(VLAM_ptr).to(tl.float32)
                v_f = x.to(tl.float32)
                v_out = (v_f + lam * (v_res - v_f)).to(V_OUT_ptr.dtype.element_ty)
                tl.store(v_ptrs, v_out, mask=n_mask[:, None])
            else:
                tl.store(v_ptrs, x, mask=n_mask[:, None])

    @triton.jit
    def _qkv_qk_norm_rope_bwd_kernel(
        QKV_ptr,
        QW_ptr,
        KW_ptr,
        COS_ptr,
        SIN_ptr,
        Q_RSTD_ptr,
        K_RSTD_ptr,
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        DQKV_ptr,
        DWQ_PART_ptr,
        DWK_PART_ptr,
        N,
        T,
        NUM_N_BLOCKS,
        stride_qkv_b,
        stride_qkv_t,
        stride_qkv_n,
        stride_dq_b,
        stride_dq_t,
        stride_dq_h,
        stride_dk_b,
        stride_dk_t,
        stride_dk_h,
        stride_dv_b,
        stride_dv_t,
        stride_dv_h,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        H_TOT: tl.constexpr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEEDS_DQKV: tl.constexpr,
        NEEDS_DQW: tl.constexpr,
        NEEDS_DKW: tl.constexpr,
        PER_HEAD_WEIGHT: tl.constexpr,
        ROPE_BATCHED: tl.constexpr,
        QKV_CONTIGUOUS: tl.constexpr,
        HAS_V_RES: tl.constexpr,
        NEEDS_DV_RES: tl.constexpr,
        NEEDS_DLAM: tl.constexpr,
        V_RES_ptr=None,
        VLAM_ptr=None,
        DV_RES_ptr=None,
        DLAM_PART_ptr=None,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        stride_cs_pos=0,
        stride_ddak_b=0,
        stride_ddak_t=0,
        stride_ddak_h=0,
        N_ROT: tl.constexpr = -1,
        HAS_DDA_K: tl.constexpr = False,
        HAS_SSMAX: tl.constexpr = False,
        LOGN_BATCHED: tl.constexpr = False,
        NEEDS_DSSMAX: tl.constexpr = False,
        DDA_K_ptr=None,
        SSMAX_S_ptr=None,
        SSMAX_LOGN_ptr=None,
        DSSMAX_PART_ptr=None,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        pid_n_i64 = pid_n.to(tl.int64)
        h_i64 = h.to(tl.int64)
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        half_offs = tl.arange(0, D_HALF)
        step_n = NUM_N_BLOCKS * BLOCK_N
        EFF_N_ROT: tl.constexpr = D_HALF if N_ROT < 0 else N_ROT
        cs_stride = D_HALF if N_ROT < 0 else stride_cs_pos

        if h < H_Q:
            if NEEDS_DQKV or NEEDS_DQW or (HAS_SSMAX and NEEDS_DSSMAX):
                if HAS_SSMAX:
                    s_raw_h = tl.load(SSMAX_S_ptr + h_i64).to(tl.float32)
                    s_soft_h = tl.where(s_raw_h > 20.0, s_raw_h, tl.log(1.0 + tl.exp(s_raw_h)))
                    sig_s_h = tl.sigmoid(s_raw_h)
                dssmax_acc = tl.zeros([], dtype=tl.float32)

                if EFF_N_ROT == D_HALF // 2 and D >= 4:
                    d_lo = tl.arange(0, D_HALF)
                    d_hi = D_HALF + d_lo
                    w_base = QW_ptr + (h_i64 * D if PER_HEAD_WEIGHT else 0)
                    w_lo = tl.load(w_base + d_lo).to(tl.float32)
                    w_hi = tl.load(w_base + d_hi).to(tl.float32)
                    dw_lo_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    dw_hi_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    rot_offs = tl.arange(0, EFF_N_ROT)

                    for n_start in range(pid_n * BLOCK_N, N, step_n):
                        n_offs = n_start + tl.arange(0, BLOCK_N)
                        n_mask = n_offs < N
                        b_idx = (n_offs // T).to(tl.int64)
                        t_idx = (n_offs % T).to(tl.int64)

                        if QKV_CONTIGUOUS:
                            base_qkv = QKV_ptr + n_offs[:, None].to(tl.int64) * stride_qkv_n + h_i64 * D
                        else:
                            base_qkv = (
                                QKV_ptr
                                + b_idx[:, None] * stride_qkv_b
                                + t_idx[:, None] * stride_qkv_t
                                + h_i64 * D
                            )
                        x_lo = tl.load(base_qkv + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        x_hi = tl.load(base_qkv + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)

                        dy_base = (
                            DQ_ptr
                            + b_idx[:, None] * stride_dq_b
                            + t_idx[:, None] * stride_dq_t
                            + h_i64 * stride_dq_h
                        )
                        dy_lo = tl.load(dy_base + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        dy_hi = tl.load(dy_base + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        rstd = tl.load(
                            Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, mask=n_mask, other=0.0
                        )

                        pos = n_offs if ROPE_BATCHED else (n_offs % T)
                        cs_offs = pos[:, None].to(tl.int64) * cs_stride + rot_offs[None, :]
                        cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                        sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                        dy_lo_e, dy_lo_o = tl.split(tl.reshape(dy_lo, [BLOCK_N, EFF_N_ROT, 2]))
                        du_lo_e = dy_lo_e * cos + dy_lo_o * sin
                        du_lo_o = -dy_lo_e * sin + dy_lo_o * cos
                        dq_unrot_lo = tl.reshape(tl.join(du_lo_e, du_lo_o), [BLOCK_N, D_HALF])
                        dq_unrot_hi = dy_hi

                        if HAS_SSMAX:
                            log_pos = n_offs if LOGN_BATCHED else (n_offs % T)
                            log_n = tl.load(
                                SSMAX_LOGN_ptr + log_pos.to(tl.int64), mask=n_mask, other=0.0
                            ).to(tl.float32)
                            gamma = s_soft_h * log_n
                            unrot_w_lo = dq_unrot_lo * w_lo[None, :]
                            unrot_w_hi = dq_unrot_hi * w_hi[None, :]
                            s_dot = tl.sum(unrot_w_lo * x_lo + unrot_w_hi * x_hi, axis=1)
                            if NEEDS_DSSMAX:
                                dssmax_acc += tl.sum(
                                    tl.where(n_mask, rstd * s_dot * log_n * sig_s_h, 0.0), axis=0
                                )
                            du_lo = dq_unrot_lo * gamma[:, None]
                            du_hi = dq_unrot_hi * gamma[:, None]
                            if NEEDS_DQW:
                                dw_lo_acc += tl.sum(du_lo * x_lo * rstd[:, None], axis=0)
                                dw_hi_acc += tl.sum(du_hi * x_hi * rstd[:, None], axis=0)
                            if NEEDS_DQKV:
                                duw_lo = unrot_w_lo * gamma[:, None]
                                duw_hi = unrot_w_hi * gamma[:, None]
                                coeff = rstd * rstd * (gamma * (1.0 / D) * s_dot)
                                dx_lo = (rstd[:, None] * (duw_lo - x_lo * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                                dx_hi = (rstd[:, None] * (duw_hi - x_hi * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                                out_base = DQKV_ptr + n_offs[:, None].to(tl.int64) * (H_TOT * D) + h_i64 * D
                                tl.store(out_base + d_lo[None, :], dx_lo, mask=n_mask[:, None])
                                tl.store(out_base + d_hi[None, :], dx_hi, mask=n_mask[:, None])
                        else:
                            if NEEDS_DQW:
                                dw_lo_acc += tl.sum(dq_unrot_lo * x_lo * rstd[:, None], axis=0)
                                dw_hi_acc += tl.sum(dq_unrot_hi * x_hi * rstd[:, None], axis=0)
                            if NEEDS_DQKV:
                                duw_lo = dq_unrot_lo * w_lo[None, :]
                                duw_hi = dq_unrot_hi * w_hi[None, :]
                                dot = tl.sum(duw_lo * x_lo + duw_hi * x_hi, axis=1) * (1.0 / D)
                                coeff = rstd * rstd * dot
                                dx_lo = (rstd[:, None] * (duw_lo - x_lo * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                                dx_hi = (rstd[:, None] * (duw_hi - x_hi * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                                out_base = DQKV_ptr + n_offs[:, None].to(tl.int64) * (H_TOT * D) + h_i64 * D
                                tl.store(out_base + d_lo[None, :], dx_lo, mask=n_mask[:, None])
                                tl.store(out_base + d_hi[None, :], dx_hi, mask=n_mask[:, None])

                    if NEEDS_DQW:
                        dw_base = DWQ_PART_ptr + (pid_n_i64 * H_Q + h_i64) * D
                        tl.store(dw_base + d_lo, dw_lo_acc)
                        tl.store(dw_base + d_hi, dw_hi_acc)
                else:
                    if PER_HEAD_WEIGHT:
                        w = tl.load(QW_ptr + h_i64 * D + d_offs).to(tl.float32)
                    else:
                        w = tl.load(QW_ptr + d_offs).to(tl.float32)
                    w_even, w_odd = tl.split(tl.reshape(w, [D_HALF, 2]))
                    dw_even_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    dw_odd_acc = tl.zeros([D_HALF], dtype=tl.float32)

                    for n_start in range(pid_n * BLOCK_N, N, step_n):
                        n_offs = n_start + tl.arange(0, BLOCK_N)
                        n_mask = n_offs < N
                        b_idx = (n_offs // T).to(tl.int64)
                        t_idx = (n_offs % T).to(tl.int64)

                        if QKV_CONTIGUOUS:
                            qkv_ptrs = (
                                QKV_ptr
                                + n_offs[:, None].to(tl.int64) * stride_qkv_n
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                        else:
                            qkv_ptrs = (
                                QKV_ptr
                                + b_idx[:, None] * stride_qkv_b
                                + t_idx[:, None] * stride_qkv_t
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                        x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                        x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                        dy_ptrs = (
                            DQ_ptr
                            + b_idx[:, None] * stride_dq_b
                            + t_idx[:, None] * stride_dq_t
                            + h_i64 * stride_dq_h
                            + d_offs[None, :]
                        )
                        dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                        dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                        rstd = tl.load(
                            Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, mask=n_mask, other=0.0
                        )

                        if EFF_N_ROT == 0:
                            unrot_e = dy_even
                            unrot_o = dy_odd
                        else:
                            if ROPE_BATCHED:
                                pos = n_offs
                            else:
                                pos = n_offs % T
                            cs_offs = pos[:, None].to(tl.int64) * cs_stride + half_offs[None, :]
                            cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                            sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                            unrot_e = dy_even * cos + dy_odd * sin
                            unrot_o = -dy_even * sin + dy_odd * cos

                        if HAS_SSMAX:
                            log_pos = n_offs if LOGN_BATCHED else (n_offs % T)
                            log_n = tl.load(
                                SSMAX_LOGN_ptr + log_pos.to(tl.int64), mask=n_mask, other=0.0
                            ).to(tl.float32)
                            gamma = s_soft_h * log_n
                            unrot_we = unrot_e * w_even[None, :]
                            unrot_wo = unrot_o * w_odd[None, :]
                            s_dot = tl.sum(unrot_we * x_even + unrot_wo * x_odd, axis=1)
                            if NEEDS_DSSMAX:
                                dssmax_acc += tl.sum(
                                    tl.where(n_mask, rstd * s_dot * log_n * sig_s_h, 0.0), axis=0
                                )
                            du_even = unrot_e * gamma[:, None]
                            du_odd = unrot_o * gamma[:, None]
                            if NEEDS_DQW:
                                dw_even_acc += tl.sum(du_even * x_even * rstd[:, None], axis=0)
                                dw_odd_acc += tl.sum(du_odd * x_odd * rstd[:, None], axis=0)
                            if NEEDS_DQKV:
                                duw_even = unrot_we * gamma[:, None]
                                duw_odd = unrot_wo * gamma[:, None]
                                coeff = rstd * rstd * (gamma * (1.0 / D) * s_dot)
                                dx_even = rstd[:, None] * (duw_even - x_even * coeff[:, None])
                                dx_odd = rstd[:, None] * (duw_odd - x_odd * coeff[:, None])
                                dx = tl.reshape(tl.join(dx_even, dx_odd), [BLOCK_N, D]).to(
                                    DQKV_ptr.dtype.element_ty
                                )
                                dqkv_ptrs = (
                                    DQKV_ptr
                                    + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                                    + h_i64 * D
                                    + d_offs[None, :]
                                )
                                tl.store(dqkv_ptrs, dx, mask=n_mask[:, None])
                        else:
                            du_even = unrot_e
                            du_odd = unrot_o
                            if NEEDS_DQW:
                                dw_even_acc += tl.sum(du_even * x_even * rstd[:, None], axis=0)
                                dw_odd_acc += tl.sum(du_odd * x_odd * rstd[:, None], axis=0)
                            if NEEDS_DQKV:
                                duw_even = du_even * w_even[None, :]
                                duw_odd = du_odd * w_odd[None, :]
                                dot = tl.sum(duw_even * x_even + duw_odd * x_odd, axis=1) * (1.0 / D)
                                coeff = rstd * rstd * dot
                                dx_even = rstd[:, None] * (duw_even - x_even * coeff[:, None])
                                dx_odd = rstd[:, None] * (duw_odd - x_odd * coeff[:, None])
                                dx = tl.reshape(tl.join(dx_even, dx_odd), [BLOCK_N, D]).to(
                                    DQKV_ptr.dtype.element_ty
                                )
                                dqkv_ptrs = (
                                    DQKV_ptr
                                    + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                                    + h_i64 * D
                                    + d_offs[None, :]
                                )
                                tl.store(dqkv_ptrs, dx, mask=n_mask[:, None])

                    if NEEDS_DQW:
                        dw = tl.reshape(tl.join(dw_even_acc, dw_odd_acc), [D])
                        tl.store(DWQ_PART_ptr + (pid_n_i64 * H_Q + h_i64) * D + d_offs, dw)

                if HAS_SSMAX and NEEDS_DSSMAX:
                    tl.store(DSSMAX_PART_ptr + pid_n_i64 * H_Q + h_i64, dssmax_acc)
        elif h < H_Q + H_KV:
            if NEEDS_DQKV or NEEDS_DKW:
                hk_i64 = (h - H_Q).to(tl.int64)
                if EFF_N_ROT == D_HALF // 2 and D >= 4:
                    d_lo = tl.arange(0, D_HALF)
                    d_hi = D_HALF + d_lo
                    w_base = KW_ptr + (hk_i64 * D if PER_HEAD_WEIGHT else 0)
                    w_lo = tl.load(w_base + d_lo).to(tl.float32)
                    w_hi = tl.load(w_base + d_hi).to(tl.float32)
                    dw_lo_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    dw_hi_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    rot_offs = tl.arange(0, EFF_N_ROT)

                    for n_start in range(pid_n * BLOCK_N, N, step_n):
                        n_offs = n_start + tl.arange(0, BLOCK_N)
                        n_mask = n_offs < N
                        b_idx = (n_offs // T).to(tl.int64)
                        t_idx = (n_offs % T).to(tl.int64)

                        if QKV_CONTIGUOUS:
                            base_qkv = QKV_ptr + n_offs[:, None].to(tl.int64) * stride_qkv_n + h_i64 * D
                        else:
                            base_qkv = (
                                QKV_ptr
                                + b_idx[:, None] * stride_qkv_b
                                + t_idx[:, None] * stride_qkv_t
                                + h_i64 * D
                            )
                        x_lo = tl.load(base_qkv + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        x_hi = tl.load(base_qkv + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)

                        dy_base = (
                            DK_ptr
                            + b_idx[:, None] * stride_dk_b
                            + t_idx[:, None] * stride_dk_t
                            + hk_i64 * stride_dk_h
                        )
                        dy_lo = tl.load(dy_base + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        dy_hi = tl.load(dy_base + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        rstd = tl.load(
                            K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, mask=n_mask, other=0.0
                        )

                        pos = n_offs if ROPE_BATCHED else (n_offs % T)
                        cs_offs = pos[:, None].to(tl.int64) * cs_stride + rot_offs[None, :]
                        cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                        sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                        dy_lo_e, dy_lo_o = tl.split(tl.reshape(dy_lo, [BLOCK_N, EFF_N_ROT, 2]))
                        du_lo_e = dy_lo_e * cos + dy_lo_o * sin
                        du_lo_o = -dy_lo_e * sin + dy_lo_o * cos
                        du_lo = tl.reshape(tl.join(du_lo_e, du_lo_o), [BLOCK_N, D_HALF])
                        du_hi = dy_hi
                        if HAS_DDA_K:
                            ddak_base = (
                                DDA_K_ptr
                                + b_idx[:, None] * stride_ddak_b
                                + t_idx[:, None] * stride_ddak_t
                                + hk_i64 * stride_ddak_h
                            )
                            du_lo = du_lo + tl.load(ddak_base + d_lo[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                            du_hi = du_hi + tl.load(ddak_base + d_hi[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)

                        if NEEDS_DKW:
                            dw_lo_acc += tl.sum(du_lo * x_lo * rstd[:, None], axis=0)
                            dw_hi_acc += tl.sum(du_hi * x_hi * rstd[:, None], axis=0)
                        if NEEDS_DQKV:
                            duw_lo = du_lo * w_lo[None, :]
                            duw_hi = du_hi * w_hi[None, :]
                            dot = tl.sum(duw_lo * x_lo + duw_hi * x_hi, axis=1) * (1.0 / D)
                            coeff = rstd * rstd * dot
                            dx_lo = (rstd[:, None] * (duw_lo - x_lo * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                            dx_hi = (rstd[:, None] * (duw_hi - x_hi * coeff[:, None])).to(DQKV_ptr.dtype.element_ty)
                            out_base = DQKV_ptr + n_offs[:, None].to(tl.int64) * (H_TOT * D) + h_i64 * D
                            tl.store(out_base + d_lo[None, :], dx_lo, mask=n_mask[:, None])
                            tl.store(out_base + d_hi[None, :], dx_hi, mask=n_mask[:, None])

                    if NEEDS_DKW:
                        dw_base = DWK_PART_ptr + (pid_n_i64 * H_KV + hk_i64) * D
                        tl.store(dw_base + d_lo, dw_lo_acc)
                        tl.store(dw_base + d_hi, dw_hi_acc)
                else:
                    if PER_HEAD_WEIGHT:
                        w = tl.load(KW_ptr + hk_i64 * D + d_offs).to(tl.float32)
                    else:
                        w = tl.load(KW_ptr + d_offs).to(tl.float32)
                    w_even, w_odd = tl.split(tl.reshape(w, [D_HALF, 2]))
                    dw_even_acc = tl.zeros([D_HALF], dtype=tl.float32)
                    dw_odd_acc = tl.zeros([D_HALF], dtype=tl.float32)

                    for n_start in range(pid_n * BLOCK_N, N, step_n):
                        n_offs = n_start + tl.arange(0, BLOCK_N)
                        n_mask = n_offs < N
                        b_idx = (n_offs // T).to(tl.int64)
                        t_idx = (n_offs % T).to(tl.int64)

                        if QKV_CONTIGUOUS:
                            qkv_ptrs = (
                                QKV_ptr
                                + n_offs[:, None].to(tl.int64) * stride_qkv_n
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                        else:
                            qkv_ptrs = (
                                QKV_ptr
                                + b_idx[:, None] * stride_qkv_b
                                + t_idx[:, None] * stride_qkv_t
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                        x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                        x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                        dy_ptrs = (
                            DK_ptr
                            + b_idx[:, None] * stride_dk_b
                            + t_idx[:, None] * stride_dk_t
                            + hk_i64 * stride_dk_h
                            + d_offs[None, :]
                        )
                        dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                        dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                        rstd = tl.load(
                            K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, mask=n_mask, other=0.0
                        )

                        if EFF_N_ROT == 0:
                            du_even = dy_even
                            du_odd = dy_odd
                        else:
                            if ROPE_BATCHED:
                                pos = n_offs
                            else:
                                pos = n_offs % T
                            cs_offs = pos[:, None].to(tl.int64) * cs_stride + half_offs[None, :]
                            cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                            sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                            du_even = dy_even * cos + dy_odd * sin
                            du_odd = -dy_even * sin + dy_odd * cos

                        if HAS_DDA_K:
                            ddak_ptrs = (
                                DDA_K_ptr
                                + b_idx[:, None] * stride_ddak_b
                                + t_idx[:, None] * stride_ddak_t
                                + hk_i64 * stride_ddak_h
                                + d_offs[None, :]
                            )
                            ddak = tl.load(ddak_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                            ddak_e, ddak_o = tl.split(tl.reshape(ddak, [BLOCK_N, D_HALF, 2]))
                            du_even = du_even + ddak_e
                            du_odd = du_odd + ddak_o

                        if NEEDS_DKW:
                            dw_even_acc += tl.sum(du_even * x_even * rstd[:, None], axis=0)
                            dw_odd_acc += tl.sum(du_odd * x_odd * rstd[:, None], axis=0)

                        if NEEDS_DQKV:
                            duw_even = du_even * w_even[None, :]
                            duw_odd = du_odd * w_odd[None, :]
                            dot = tl.sum(duw_even * x_even + duw_odd * x_odd, axis=1) * (1.0 / D)
                            coeff = rstd * rstd * dot
                            dx_even = rstd[:, None] * (duw_even - x_even * coeff[:, None])
                            dx_odd = rstd[:, None] * (duw_odd - x_odd * coeff[:, None])
                            dx = tl.reshape(tl.join(dx_even, dx_odd), [BLOCK_N, D]).to(
                                DQKV_ptr.dtype.element_ty
                            )
                            dqkv_ptrs = (
                                DQKV_ptr
                                + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                            tl.store(dqkv_ptrs, dx, mask=n_mask[:, None])

                    if NEEDS_DKW:
                        dw = tl.reshape(tl.join(dw_even_acc, dw_odd_acc), [D])
                        tl.store(DWK_PART_ptr + (pid_n_i64 * H_KV + hk_i64) * D + d_offs, dw)
        else:
            hv_i64 = (h - H_Q - H_KV).to(tl.int64)
            if HAS_V_RES:
                if NEEDS_DQKV or NEEDS_DV_RES or NEEDS_DLAM:
                    lam = tl.load(VLAM_ptr).to(tl.float32)
                    one_minus_lam = 1.0 - lam
                    dlam_acc = tl.zeros([], dtype=tl.float32)
                    for n_start in range(pid_n * BLOCK_N, N, step_n):
                        n_offs = n_start + tl.arange(0, BLOCK_N)
                        n_mask = n_offs < N
                        b_idx = (n_offs // T).to(tl.int64)
                        t_idx = (n_offs % T).to(tl.int64)
                        dv_ptrs = (
                            DV_ptr
                            + b_idx[:, None] * stride_dv_b
                            + t_idx[:, None] * stride_dv_t
                            + hv_i64 * stride_dv_h
                            + d_offs[None, :]
                        )
                        dv_f = tl.load(dv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                        if NEEDS_DQKV:
                            dqkv_ptrs = (
                                DQKV_ptr
                                + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                                + h_i64 * D
                                + d_offs[None, :]
                            )
                            tl.store(
                                dqkv_ptrs,
                                (dv_f * one_minus_lam).to(DQKV_ptr.dtype.element_ty),
                                mask=n_mask[:, None],
                            )
                        if NEEDS_DV_RES:
                            dvr_ptrs = (
                                DV_RES_ptr
                                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                                + hv_i64 * D
                                + d_offs[None, :]
                            )
                            tl.store(
                                dvr_ptrs,
                                (dv_f * lam).to(DV_RES_ptr.dtype.element_ty),
                                mask=n_mask[:, None],
                            )
                        if NEEDS_DLAM:
                            if QKV_CONTIGUOUS:
                                v_raw_ptrs = (
                                    QKV_ptr
                                    + n_offs[:, None].to(tl.int64) * stride_qkv_n
                                    + h_i64 * D
                                    + d_offs[None, :]
                                )
                            else:
                                v_raw_ptrs = (
                                    QKV_ptr
                                    + b_idx[:, None] * stride_qkv_b
                                    + t_idx[:, None] * stride_qkv_t
                                    + h_i64 * D
                                    + d_offs[None, :]
                                )
                            vr_ptrs = (
                                V_RES_ptr
                                + b_idx[:, None] * stride_vr_b
                                + t_idx[:, None] * stride_vr_t
                                + hv_i64 * stride_vr_h
                                + d_offs[None, :]
                            )
                            v_raw_f = tl.load(v_raw_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                            vr_f = tl.load(vr_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                            dlam_acc += tl.sum(dv_f * (vr_f - v_raw_f))
                    if NEEDS_DLAM:
                        tl.store(DLAM_PART_ptr + pid_n_i64 * H_KV + hv_i64, dlam_acc)
            elif NEEDS_DQKV:
                for n_start in range(pid_n * BLOCK_N, N, step_n):
                    n_offs = n_start + tl.arange(0, BLOCK_N)
                    n_mask = n_offs < N
                    b_idx = (n_offs // T).to(tl.int64)
                    t_idx = (n_offs % T).to(tl.int64)
                    dv_ptrs = (
                        DV_ptr
                        + b_idx[:, None] * stride_dv_b
                        + t_idx[:, None] * stride_dv_t
                        + hv_i64 * stride_dv_h
                        + d_offs[None, :]
                    )
                    dv = tl.load(dv_ptrs, mask=n_mask[:, None], other=0.0)
                    dqkv_ptrs = (
                        DQKV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                    tl.store(dqkv_ptrs, dv.to(DQKV_ptr.dtype.element_ty), mask=n_mask[:, None])

    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr,
        OUT_ptr,
        N,
        D_FF,
        stride_gun,
        stride_outn,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (n_offs[:, None] < N) & (d_offs[None, :] < D_FF)

        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        g = tl.load(base_gu + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs[None, :]), mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        out_ptrs = OUT_ptr + n_offs[:, None].to(tl.int64) * stride_outn + d_offs[None, :]
        tl.store(out_ptrs, y.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        GU_ptr,
        DY_ptr,
        DGU_ptr,
        N,
        D_FF,
        stride_gun,
        stride_dyn,
        stride_dgun,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (n_offs[:, None] < N) & (d_offs[None, :] < D_FF)

        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        g = tl.load(base_gu + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs[None, :]), mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(
            DY_ptr + n_offs[:, None].to(tl.int64) * stride_dyn + d_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        d_up = dy * silu_g
        d_gate = dy * u * (sig * (1.0 + g * (1.0 - sig)))

        base_dgu = DGU_ptr + n_offs[:, None].to(tl.int64) * stride_dgun
        out_ty = DGU_ptr.dtype.element_ty
        tl.store(base_dgu + d_offs[None, :], d_gate.to(out_ty), mask=mask)
        tl.store(base_dgu + (D_FF + d_offs[None, :]), d_up.to(out_ty), mask=mask)

    @triton.jit
    def _powlu_m3_fwd_kernel(
        GU_ptr,
        OUT_ptr,
        N,
        D_FF,
        stride_gun,
        stride_outn,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """PowLU (m=3) gated activation on fused gate_up: y = phi_3(g) * u.

        phi_3(g) = a(g) * sigmoid(g), a(g) = 2^(p(g)*log2(g)) for g>0 else g,
        p(g) = 3 / (sqrt(g) + 1). Mirrors `_PowLUM3Fn.forward` in model.py exactly.
        """
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (n_offs[:, None] < N) & (d_offs[None, :] < D_FF)

        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        g = tl.load(base_gu + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs[None, :]), mask=mask, other=0.0).to(tl.float32)

        pos = g > 0.0
        g_pos = tl.where(pos, g, 1.0)
        s = tl.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = tl.log2(g_pos)
        a_pos = tl.exp2(p * log2_g)
        a = tl.where(pos, a_pos, g)
        sig = tl.sigmoid(g)
        phi = a * sig
        y = phi * u
        out_ptrs = OUT_ptr + n_offs[:, None].to(tl.int64) * stride_outn + d_offs[None, :]
        tl.store(out_ptrs, y.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _powlu_m3_bwd_kernel(
        GU_ptr,
        DY_ptr,
        DGU_ptr,
        N,
        D_FF,
        stride_gun,
        stride_dyn,
        stride_dgun,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """PowLU (m=3) backward: returns d_gate, d_up concatenated along last dim.

        Uses the division-free derivative identity from `_PowLUM3Fn.backward`:
        a'(g) = p * 2^((p-1)*log2(g)) * (1 - 0.5*ln(2)*sqrt(g)*q*log2(g)) for g > 0.
        """
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = (n_offs[:, None] < N) & (d_offs[None, :] < D_FF)

        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        g = tl.load(base_gu + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs[None, :]), mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(
            DY_ptr + n_offs[:, None].to(tl.int64) * stride_dyn + d_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        pos = g > 0.0
        g_pos = tl.where(pos, g, 1.0)
        s = tl.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = tl.log2(g_pos)
        a_pos = tl.exp2(p * log2_g)
        a = tl.where(pos, a_pos, g)
        sig = tl.sigmoid(g)
        phi = a * sig

        # Division-free a'(g); clamp exponent so exp2 never overflows on tiny subnormals.
        # P2-1 fix: when the raw exponent (p-1)*log2(g) < -126, the true derivative
        # underflows fp32 and must be 0.0, not p * 2^-126 * (large log2_g term) which
        # overestimates by ~1e22x. Clamp the result to 0 in that regime.
        raw_exp_arg = (p - 1.0) * log2_g
        exp_arg = tl.minimum(tl.maximum(raw_exp_arg, -126.0), 80.0)
        a_prime_pos = p * tl.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
        a_prime_pos = tl.where(raw_exp_arg < -126.0, 0.0, a_prime_pos)
        a_prime = tl.where(pos, a_prime_pos, 1.0)
        phi_prime = a_prime * sig + a * sig * (1.0 - sig)

        d_up = dy * phi
        d_gate = dy * u * phi_prime

        base_dgu = DGU_ptr + n_offs[:, None].to(tl.int64) * stride_dgun
        out_ty = DGU_ptr.dtype.element_ty
        tl.store(base_dgu + d_offs[None, :], d_gate.to(out_ty), mask=mask)
        tl.store(base_dgu + (D_FF + d_offs[None, :]), d_up.to(out_ty), mask=mask)

    @triton.jit
    def _powlu_m3_row_fp8_fwd_kernel(
        GU_ptr,
        OUT_ptr,
        OUT_Q_ptr,
        OUT_SCALE_ptr,
        N,
        D_FF,
        stride_gun,
        stride_outn,
        stride_qn,
        BLOCK_D: tl.constexpr,
        EMIT_FP8: tl.constexpr,
    ):
        """Full-row retiled PowLU (m=3) forward (single pass for D_FF <= 2048, e.g. 1472).

        Holds the entire row in registers to optionally emit rowwise FP8 E4M3 + fp32
        row-scale for `NativeCachedFP8Linear` down_proj without an extra HBM round-trip.
        """
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_FF

        base_gu = GU_ptr + row * stride_gun
        g = tl.load(base_gu + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs), mask=d_mask, other=0.0).to(tl.float32)

        pos = g > 0.0
        g_pos = tl.where(pos, g, 1.0)
        s = tl.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = tl.log2(g_pos)
        a_pos = tl.exp2(p * log2_g)
        a = tl.where(pos, a_pos, g)
        sig = tl.sigmoid(g)
        y = (a * sig * u).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + row * stride_outn + d_offs, y, mask=d_mask)

        if EMIT_FP8:
            yf = tl.where(d_mask, y.to(tl.float32), 0.0)
            amax = tl.max(tl.abs(yf), axis=0)
            scale = tl.maximum(amax / 448.0, 1e-12)
            inv_scale = 1.0 / scale
            yq = tl.minimum(tl.maximum(yf * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(OUT_Q_ptr + row * stride_qn + d_offs, yq, mask=d_mask)
            tl.store(OUT_SCALE_ptr + row, scale)

    @triton.jit
    def _powlu_m3_row_fp8_2pass_fwd_kernel(
        GU_ptr,
        OUT_ptr,
        OUT_Q_ptr,
        OUT_SCALE_ptr,
        N,
        D_FF,
        stride_gun,
        stride_outn,
        stride_qn,
        BLOCK_D: tl.constexpr,
    ):
        """Full-row PowLU (m=3) + rowwise E4M3 quant for wide D_FF > 2048 (e.g. 2304)."""
        row = tl.program_id(0).to(tl.int64)
        base_gu = GU_ptr + row * stride_gun
        base_out = OUT_ptr + row * stride_outn
        base_q = OUT_Q_ptr + row * stride_qn
        amax = 0.0

        for d_start in range(0, D_FF, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_FF
            g = tl.load(base_gu + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            u = tl.load(base_gu + (D_FF + d_offs), mask=d_mask, other=0.0).to(tl.float32)
            pos = g > 0.0
            g_pos = tl.where(pos, g, 1.0)
            s = tl.sqrt(g_pos)
            q = 1.0 / (s + 1.0)
            p = 3.0 * q
            log2_g = tl.log2(g_pos)
            a = tl.where(pos, tl.exp2(p * log2_g), g)
            y = (a * tl.sigmoid(g) * u).to(OUT_ptr.dtype.element_ty)
            tl.store(base_out + d_offs, y, mask=d_mask)
            yf = tl.where(d_mask, y.to(tl.float32), 0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(yf), axis=0))

        scale = tl.maximum(amax / 448.0, 1e-12)
        tl.store(OUT_SCALE_ptr + row, scale)
        inv_scale = 1.0 / scale
        for d_start in range(0, D_FF, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_FF
            yf = tl.load(base_out + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            yq = tl.minimum(tl.maximum(yf * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(base_q + d_offs, yq, mask=d_mask)

    @triton.jit
    def _add_rms_norm_fwd_kernel(
        X_ptr,
        RES_ptr,
        W_ptr,
        Y_ptr,
        H_OUT_ptr,
        RSTD_ptr,
        N,
        D,
        inv_d,
        stride_x,
        stride_res,
        stride_y,
        stride_h,
        eps,
        BLOCK_D: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if SINGLE_PASS:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            x = tl.load(X_ptr + row * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            res = tl.load(RES_ptr + row * stride_res + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            h_cast = (x + res).to(H_OUT_ptr.dtype.element_ty)
            tl.store(H_OUT_ptr + row * stride_h + d_offs, h_cast, mask=d_mask)
            h_f = h_cast.to(tl.float32)
            sum_sq = tl.sum(h_f * h_f, axis=0)
            rstd = tl.rsqrt(sum_sq * inv_d + eps)
            tl.store(RSTD_ptr + row, rstd)
            w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            y = (h_f * rstd * w).to(Y_ptr.dtype.element_ty)
            tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)
        else:
            sum_sq = tl.zeros([], dtype=tl.float32)

            # Pass 1: tiled residual add + store H_out + sum_sq reduction.
            for d_start in range(0, D, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                x = tl.load(X_ptr + row * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                res = tl.load(RES_ptr + row * stride_res + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                h_cast = (x + res).to(H_OUT_ptr.dtype.element_ty)
                tl.store(H_OUT_ptr + row * stride_h + d_offs, h_cast, mask=d_mask)
                h_f = h_cast.to(tl.float32)
                sum_sq += tl.sum(h_f * h_f, axis=0)

            rstd = tl.rsqrt(sum_sq * inv_d + eps)
            tl.store(RSTD_ptr + row, rstd)

            # Pass 2: normalize L1-resident H_out with weight W.
            for d_start in range(0, D, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                h_f = tl.load(H_OUT_ptr + row * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (h_f * rstd * w).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _add_rms_norm_bwd_kernel(
        H_ptr,
        W_ptr,
        RSTD_ptr,
        DY_ptr,
        DH_IN_ptr,
        DH_OUT_ptr,
        DW_PART_ptr,
        N,
        D,
        inv_d,
        NUM_PROGS,
        stride_h,
        stride_dy,
        stride_dhin,
        stride_dhout,
        BLOCK_D: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)

        if SINGLE_PASS:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

            for row in range(pid, N, NUM_PROGS):
                row_i64 = row.to(tl.int64)
                rstd = tl.load(RSTD_ptr + row_i64)
                h_f = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)

                if NEEDS_DW:
                    dw_acc += dy_f * h_f * rstd

                if NEEDS_DH:
                    dyw = dy_f * w
                    dot = tl.sum(dyw * h_f, axis=0) * inv_d
                    dh = rstd * (dyw - h_f * (rstd * rstd * dot))
                    if HAS_DH_IN:
                        dh_in = tl.load(
                            DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                        ).to(tl.float32)
                        dh = dh + dh_in
                    tl.store(
                        DH_OUT_ptr + row_i64 * stride_dhout + d_offs,
                        dh.to(DH_OUT_ptr.dtype.element_ty),
                        mask=d_mask,
                    )

            if NEEDS_DW:
                tl.store(DW_PART_ptr + pid_i64 * D + d_offs, dw_acc, mask=d_mask)
        else:
            for row in range(pid, N, NUM_PROGS):
                row_i64 = row.to(tl.int64)
                rstd = tl.load(RSTD_ptr + row_i64)

                dot = tl.zeros([], dtype=tl.float32)
                if NEEDS_DH:
                    for d_start in range(0, D, BLOCK_D):
                        d_offs = d_start + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < D
                        h_f = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dot += tl.sum(dy_f * w * h_f, axis=0)
                    dot = dot * inv_d

                for d_start in range(0, D, BLOCK_D):
                    d_offs = d_start + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < D
                    h_f = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)

                    if NEEDS_DW:
                        dw_ptrs = DW_PART_ptr + pid_i64 * D + d_offs
                        dw_prev = tl.load(dw_ptrs, mask=d_mask, other=0.0)
                        tl.store(dw_ptrs, dw_prev + dy_f * h_f * rstd, mask=d_mask)

                    if NEEDS_DH:
                        w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dyw = dy_f * w
                        dh = rstd * (dyw - h_f * (rstd * rstd * dot))
                        if HAS_DH_IN:
                            dh_in = tl.load(
                                DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                            ).to(tl.float32)
                            dh = dh + dh_in
                        tl.store(
                            DH_OUT_ptr + row_i64 * stride_dhout + d_offs,
                            dh.to(DH_OUT_ptr.dtype.element_ty),
                            mask=d_mask,
                        )

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        N,
        D,
        inv_d,
        stride_x,
        stride_y,
        eps,
        BLOCK_D: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if SINGLE_PASS:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            x = tl.load(X_ptr + row * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            tl.store(RSTD_ptr + row, rstd)
            w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            y = (x * rstd * w).to(Y_ptr.dtype.element_ty)
            tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)
        else:
            sum_sq = tl.zeros([], dtype=tl.float32)
            for d_start in range(0, D, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                x = tl.load(X_ptr + row * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                sum_sq += tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(sum_sq * inv_d + eps)
            tl.store(RSTD_ptr + row, rstd)
            for d_start in range(0, D, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                x = tl.load(X_ptr + row * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (x * rstd * w).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        X_ptr,
        W_ptr,
        RSTD_ptr,
        DY_ptr,
        DX_ptr,
        DW_PART_ptr,
        N,
        D,
        inv_d,
        NUM_PROGS,
        stride_x,
        stride_dy,
        stride_dx,
        BLOCK_D: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        if SINGLE_PASS:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for row in range(pid, N, NUM_PROGS):
                row_i64 = row.to(tl.int64)
                rstd = tl.load(RSTD_ptr + row_i64)
                x_f = tl.load(X_ptr + row_i64 * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                if NEEDS_DW:
                    dw_acc += dy_f * x_f * rstd
                if NEEDS_DX:
                    dyw = dy_f * w
                    dot = tl.sum(dyw * x_f, axis=0) * inv_d
                    dx = rstd * (dyw - x_f * (rstd * rstd * dot))
                    tl.store(
                        DX_ptr + row_i64 * stride_dx + d_offs,
                        dx.to(DX_ptr.dtype.element_ty),
                        mask=d_mask,
                    )
            if NEEDS_DW:
                tl.store(DW_PART_ptr + pid_i64 * D + d_offs, dw_acc, mask=d_mask)
        else:
            for row in range(pid, N, NUM_PROGS):
                row_i64 = row.to(tl.int64)
                rstd = tl.load(RSTD_ptr + row_i64)
                dot = tl.zeros([], dtype=tl.float32)
                if NEEDS_DX:
                    for d_start in range(0, D, BLOCK_D):
                        d_offs = d_start + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < D
                        x_f = tl.load(X_ptr + row_i64 * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dot += tl.sum(dy_f * w * x_f, axis=0)
                    dot = dot * inv_d
                for d_start in range(0, D, BLOCK_D):
                    d_offs = d_start + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < D
                    x_f = tl.load(X_ptr + row_i64 * stride_x + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    if NEEDS_DW:
                        dw_ptrs = DW_PART_ptr + pid_i64 * D + d_offs
                        dw_prev = tl.load(dw_ptrs, mask=d_mask, other=0.0)
                        tl.store(dw_ptrs, dw_prev + dy_f * x_f * rstd, mask=d_mask)
                    if NEEDS_DX:
                        w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dyw = dy_f * w
                        dx = rstd * (dyw - x_f * (rstd * rstd * dot))
                        tl.store(
                            DX_ptr + row_i64 * stride_dx + d_offs,
                            dx.to(DX_ptr.dtype.element_ty),
                            mask=d_mask,
                        )


def _apply_rope_interleaved_fp32(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_pair = x.unflatten(-1, (-1, 2))
    x1, x2 = x_pair.unbind(-1)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _inv_rope_interleaved_fp32(
    dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    dy_pair = dy.unflatten(-1, (-1, 2))
    dy1, dy2 = dy_pair.unbind(-1)
    du1 = dy1 * cos + dy2 * sin
    du2 = -dy1 * sin + dy2 * cos
    return torch.stack((du1, du2), dim=-1).flatten(-2)


def _qkv_qk_norm_rope_fwd_ref(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_raw, k_raw, v_raw = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_raw = q_raw.view(B, T, n_heads, head_dim)
    k_raw = k_raw.view(B, T, n_kv_heads, head_dim)
    v_out = v_raw.view(B, T, n_kv_heads, head_dim).clone(memory_format=torch.contiguous_format)

    q_f = q_raw.float()
    k_f = k_raw.float()
    q_rstd = torch.rsqrt(q_f.pow(2).mean(dim=-1) + eps)
    k_rstd = torch.rsqrt(k_f.pow(2).mean(dim=-1) + eps)

    cos_n, sin_n = _normalize_rope_cos_sin_ref(cos, sin, B, T, head_dim)
    cos_f = cos_n.float()
    sin_f = sin_n.float()
    q_u = q_f * q_rstd.unsqueeze(-1) * q_weight.float()
    k_u = k_f * k_rstd.unsqueeze(-1) * k_weight.float()
    q_out = _apply_rope_interleaved_fp32(q_u, cos_f, sin_f).to(dtype=qkv.dtype).contiguous()
    k_out = _apply_rope_interleaved_fp32(k_u, cos_f, sin_f).to(dtype=qkv.dtype).contiguous()
    return q_out, k_out, v_out, q_rstd.contiguous(), k_rstd.contiguous()


def _qkv_qk_norm_rope_bwd_ref(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_raw, k_raw, _ = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_f = q_raw.view(B, T, n_heads, head_dim).float()
    k_f = k_raw.view(B, T, n_kv_heads, head_dim).float()

    cos_n, sin_n = _normalize_rope_cos_sin_ref(cos, sin, B, T, head_dim)
    cos_f = cos_n.float()
    sin_f = sin_n.float()
    du_q = _inv_rope_interleaved_fp32(dq.float(), cos_f, sin_f)
    du_k = _inv_rope_interleaved_fp32(dk.float(), cos_f, sin_f)

    if needs_dqw:
        sum_dims_q = (0, 1) if q_weight.ndim == 2 else (0, 1, 2)
        dq_w = (du_q * q_f * q_rstd.unsqueeze(-1)).sum(dim=sum_dims_q).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device)

    if needs_dkw:
        sum_dims_k = (0, 1) if k_weight.ndim == 2 else (0, 1, 2)
        dk_w = (du_k * k_f * k_rstd.unsqueeze(-1)).sum(dim=sum_dims_k).to(dtype=k_weight.dtype)
    else:
        dk_w = torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device)

    if needs_dqkv:
        duw_q = du_q * q_weight.float()
        dot_q = (duw_q * q_f).mean(dim=-1, keepdim=True)
        dx_q = q_rstd.unsqueeze(-1) * (duw_q - q_f * (q_rstd.unsqueeze(-1).pow(2) * dot_q))

        duw_k = du_k * k_weight.float()
        dot_k = (duw_k * k_f).mean(dim=-1, keepdim=True)
        dx_k = k_rstd.unsqueeze(-1) * (duw_k - k_f * (k_rstd.unsqueeze(-1).pow(2) * dot_k))

        dqkv = torch.cat(
            (
                dx_q.to(dtype=qkv.dtype).reshape(B, T, q_dim),
                dx_k.to(dtype=qkv.dtype).reshape(B, T, kv_dim),
                dv.to(dtype=qkv.dtype).reshape(B, T, kv_dim),
            ),
            dim=-1,
        )
    else:
        dqkv = torch.empty((0,), dtype=qkv.dtype, device=qkv.device)

    return dqkv, dq_w, dk_w


def _normalize_rope_cos_sin_ref(
    cos: torch.Tensor,
    sin: torch.Tensor,
    B: int,
    T: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize accepted RoPE cos/sin layouts to (1, T, 1, D/2) or (B, T, 1, D/2)."""
    d_half = head_dim // 2
    s = tuple(cos.shape)
    if s in ((T, d_half), (1, T, d_half), (T, 1, d_half), (1, T, 1, d_half)):
        return cos.reshape(1, T, 1, d_half), sin.reshape(1, T, 1, d_half)
    if s in ((B, T, d_half), (B, T, 1, d_half)):
        return cos.reshape(B, T, 1, d_half), sin.reshape(B, T, 1, d_half)
    return cos, sin


def _classify_rope_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    B: int,
    T: int,
    head_dim: int,
) -> Tuple[Optional[str], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Validate cos/sin shape and classify into 'shared' (T, D/2) or 'batched' (B*T, D/2).

    Validates exact tensor shape rather than raw numel so mis-broadcasted tensors
    safely fall back to the PyTorch reference.
    """
    d_half = head_dim // 2
    if cos.shape != sin.shape:
        return None, None, None
    s = tuple(cos.shape)
    if s in ((T, d_half), (1, T, d_half), (1, T, 1, d_half), (T, 1, d_half)):
        return "shared", cos.reshape(T, d_half).contiguous(), sin.reshape(T, d_half).contiguous()
    if s in ((B, T, d_half), (B, T, 1, d_half)):
        if B == 1:
            return "shared", cos.reshape(T, d_half).contiguous(), sin.reshape(T, d_half).contiguous()
        return "batched", cos.reshape(B * T, d_half).contiguous(), sin.reshape(B * T, d_half).contiguous()
    return None, None, None


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_fwd", mutates_args=())
def _qkv_qk_norm_rope_fwd_op(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, last_dim = qkv.shape
    h_tot = n_heads + 2 * n_kv_heads
    qkv_dim = h_tot * head_dim
    if last_dim < qkv_dim:
        raise ValueError(
            f"qkv last dim {last_dim} < (n_heads + 2*n_kv_heads)*head_dim ({qkv_dim})"
        )
    if last_dim > qkv_dim:
        # Backward compatibility if a legacy packed qkv_gate tensor is passed.
        qkv = qkv[..., :qkv_dim]
    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    if per_head:
        if q_weight.shape != (n_heads, head_dim) or k_weight.shape != (n_kv_heads, head_dim):
            raise ValueError(
                f"per-head q_weight/k_weight must have shapes ({n_heads}, {head_dim}) and "
                f"({n_kv_heads}, {head_dim}), got {tuple(q_weight.shape)} and {tuple(k_weight.shape)}"
            )
    elif q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        raise ValueError(
            f"q_weight/k_weight must have shape ({head_dim},) or (n_heads, {head_dim}), got "
            f"{tuple(q_weight.shape)} and {tuple(k_weight.shape)}"
        )
    device = qkv.device
    same_cuda = (
        qkv.is_cuda
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (rope_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_fwd_ref(
            qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, eps
        )

    N = B * T
    # Fast path for contiguous 16-byte aligned qkv_proj (e.g. 960); keep strided support for legacy slices.
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    # Row-major fast path: contiguous OR a padded row slice (e.g. a [..., :960]
    # slice of a pad-976 qkv+gate tensor) whose batch stride already equals
    # T * row_stride. Avoid an unnecessary .contiguous() copy and kernel div/mod.
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()

    q_out = torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device)
    k_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    v_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    q_rstd = torch.empty((B, T, n_heads), dtype=torch.float32, device=device)
    k_rstd = torch.empty((B, T, n_kv_heads), dtype=torch.float32, device=device)

    if N == 0:
        return q_out, k_out, v_out, q_rstd, k_rstd

    block_n = 64 if head_dim <= 64 else 32
    grid = (triton.cdiv(N, block_n), h_tot)
    _qkv_qk_norm_rope_fwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        q_out,
        k_out,
        v_out,
        q_rstd,
        k_rstd,
        N,
        T,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        eps,
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=False,
        V_RES_ptr=qkv_in,
        VLAM_ptr=qw_c,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        num_warps=4,
    )
    return q_out, k_out, v_out, q_rstd, k_rstd


@_qkv_qk_norm_rope_fwd_op.register_fake
def _qkv_qk_norm_rope_fwd_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    return (
        torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_heads), dtype=torch.float32, device=device),
        torch.empty((B, T, n_kv_heads), dtype=torch.float32, device=device),
    )


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_bwd", mutates_args=())
def _qkv_qk_norm_rope_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    same_cuda = (
        qkv.is_cuda
        and dq.device == device
        and dk.device == device
        and dv.device == device
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
        and q_rstd.device == device
        and k_rstd.device == device
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (rope_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_bwd_ref(
            dq,
            dk,
            dv,
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            q_rstd,
            k_rstd,
            n_heads,
            n_kv_heads,
            head_dim,
            needs_dqkv,
            needs_dqw,
            needs_dkw,
        )

    N = B * T
    h_tot = n_heads + 2 * n_kv_heads

    if N == 0:
        return (
            torch.zeros_like(qkv, memory_format=torch.contiguous_format)
            if needs_dqkv
            else torch.empty((0,), dtype=qkv.dtype, device=device),
            torch.zeros_like(q_weight, memory_format=torch.contiguous_format)
            if needs_dqw
            else torch.empty((0,), dtype=q_weight.dtype, device=device),
            torch.zeros_like(k_weight, memory_format=torch.contiguous_format)
            if needs_dkw
            else torch.empty((0,), dtype=k_weight.dtype, device=device),
        )

    # Fast path for contiguous 16-byte aligned qkv_proj; still reads strided slices directly.
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    # Row-major fast path: contiguous OR a padded row slice (e.g. a [..., :960]
    # slice of a pad-976 qkv+gate tensor) whose batch stride already equals
    # T * row_stride. Avoid an unnecessary .contiguous() copy and kernel div/mod.
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    dq_in = dq if dq.stride(-1) == 1 else dq.contiguous()
    dk_in = dk if dk.stride(-1) == 1 else dk.contiguous()
    dv_in = dv if dv.stride(-1) == 1 else dv.contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    qr_c = q_rstd.contiguous()
    kr_c = k_rstd.contiguous()

    block_n = 64 if head_dim <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)

    dqkv = (
        torch.empty((B, T, h_tot * head_dim), dtype=qkv.dtype, device=device)
        if needs_dqkv
        else torch.empty((1,), dtype=qkv.dtype, device=device)
    )
    dwq_part = (
        torch.empty((num_n_blocks * n_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dqw
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dwk_part = (
        torch.empty((num_n_blocks * n_kv_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dkw
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    grid = (num_n_blocks, h_tot)
    _qkv_qk_norm_rope_bwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        qr_c,
        kr_c,
        dq_in,
        dk_in,
        dv_in,
        dqkv,
        dwq_part,
        dwk_part,
        N,
        T,
        num_n_blocks,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        dq_in.stride(0),
        dq_in.stride(1),
        dq_in.stride(2),
        dk_in.stride(0),
        dk_in.stride(1),
        dk_in.stride(2),
        dv_in.stride(0),
        dv_in.stride(1),
        dv_in.stride(2),
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        NEEDS_DQKV=needs_dqkv,
        NEEDS_DQW=needs_dqw,
        NEEDS_DKW=needs_dkw,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=False,
        NEEDS_DV_RES=False,
        NEEDS_DLAM=False,
        V_RES_ptr=qkv_in,
        VLAM_ptr=qw_c,
        DV_RES_ptr=dqkv,
        DLAM_PART_ptr=dwq_part,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        num_warps=4,
    )

    dq_out = dqkv if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device)
    if needs_dqw:
        dq_w = (
            dwq_part.view(num_n_blocks, n_heads, head_dim).sum(dim=0)
            if per_head
            else dwq_part.sum(dim=0)
        ).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=device)
    if needs_dkw:
        dk_w = (
            dwk_part.view(num_n_blocks, n_kv_heads, head_dim).sum(dim=0)
            if per_head
            else dwk_part.sum(dim=0)
        ).to(dtype=k_weight.dtype)
    else:
        dk_w = torch.empty((0,), dtype=k_weight.dtype, device=device)
    return dq_out, dq_w, dk_w


@_qkv_qk_norm_rope_bwd_op.register_fake
def _qkv_qk_norm_rope_bwd_fake(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv, memory_format=torch.contiguous_format)
        if needs_dqkv
        else torch.empty((0,), dtype=qkv.dtype, device=qkv.device),
        torch.empty_like(q_weight, memory_format=torch.contiguous_format)
        if needs_dqw
        else torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device),
        torch.empty_like(k_weight, memory_format=torch.contiguous_format)
        if needs_dkw
        else torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device),
    )


def _qkv_setup_context(ctx, inputs, output):
    qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, _ = inputs
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("fused_qkv_qk_norm_rope does not support gradients through cos/sin")
    _, _, _, q_rstd, k_rstd = output
    ctx.save_for_backward(qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd)
    ctx.n_heads = n_heads
    ctx.n_kv_heads = n_kv_heads
    ctx.head_dim = head_dim


def _qkv_backward(ctx, dq, dk, dv, _grad_qr, _grad_kr):
    qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
    needs_dqkv = bool(ctx.needs_input_grad[0])
    needs_dqw = bool(ctx.needs_input_grad[1])
    needs_dkw = bool(ctx.needs_input_grad[2])
    if (dq is None and dk is None and dv is None) or not (needs_dqkv or needs_dqw or needs_dkw):
        return (None,) * 9
    B, T, _ = qkv.shape
    if dq is None:
        dq = torch.zeros((B, T, ctx.n_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dk is None:
        dk = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dv is None:
        dv = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    dqkv, dq_w, dk_w = _qkv_qk_norm_rope_bwd_op(
        dq,
        dk,
        dv,
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        q_rstd,
        k_rstd,
        ctx.n_heads,
        ctx.n_kv_heads,
        ctx.head_dim,
        needs_dqkv,
        needs_dqw,
        needs_dkw,
    )
    return (
        dqkv if needs_dqkv else None,
        dq_w if needs_dqw else None,
        dk_w if needs_dkw else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_qkv_qk_norm_rope_fwd_op.register_autograd(_qkv_backward, setup_context=_qkv_setup_context)


def _qkv_qk_norm_rope_vres_fwd_ref(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_out, k_out, v_raw, q_rstd, k_rstd = _qkv_qk_norm_rope_fwd_ref(
        qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, eps
    )
    lam_f = v_res_lambda.float()
    v_f = v_raw.float()
    vr_f = v_residual.float()
    v_out = (v_f + lam_f * (vr_f - v_f)).to(dtype=qkv.dtype).contiguous()
    return q_out, k_out, v_out, q_rstd, k_rstd


def _qkv_qk_norm_rope_vres_bwd_ref(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dv_res: bool,
    needs_dlam: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    lam_f = v_res_lambda.float()
    dv_f = dv.float()
    dv_raw = (dv_f * (1.0 - lam_f)).to(dtype=dv.dtype)
    dqkv, dq_w, dk_w = _qkv_qk_norm_rope_bwd_ref(
        dq,
        dk,
        dv_raw,
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        q_rstd,
        k_rstd,
        n_heads,
        n_kv_heads,
        head_dim,
        needs_dqkv,
        needs_dqw,
        needs_dkw,
    )
    if needs_dv_res:
        dv_res = (dv_f * lam_f).to(dtype=v_residual.dtype).contiguous()
    else:
        dv_res = torch.empty((0,), dtype=v_residual.dtype, device=v_residual.device)
    if needs_dlam:
        v_raw = qkv[..., q_dim + kv_dim : q_dim + 2 * kv_dim].view(B, T, n_kv_heads, head_dim).float()
        dlam = (dv_f * (v_residual.float() - v_raw)).sum().to(dtype=v_res_lambda.dtype).reshape(v_res_lambda.shape)
    else:
        dlam = torch.empty((0,), dtype=v_res_lambda.dtype, device=v_res_lambda.device)
    return dqkv, dq_w, dk_w, dv_res, dlam


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_vres_fwd", mutates_args=())
def _qkv_qk_norm_rope_vres_fwd_op(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, last_dim = qkv.shape
    h_tot = n_heads + 2 * n_kv_heads
    qkv_dim = h_tot * head_dim
    if last_dim < qkv_dim:
        raise ValueError(f"qkv last dim {last_dim} < {qkv_dim}")
    if last_dim > qkv_dim:
        qkv = qkv[..., :qkv_dim]
    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    device = qkv.device
    same_cuda = (
        qkv.is_cuda
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
        and v_residual.device == device
        and v_res_lambda.device == device
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (rope_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_vres_fwd_ref(
            qkv, q_weight, k_weight, cos, sin, v_residual, v_res_lambda,
            n_heads, n_kv_heads, head_dim, eps,
        )

    N = B * T
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    # Row-major fast path: contiguous OR a padded row slice (e.g. a [..., :960]
    # slice of a pad-976 qkv+gate tensor) whose batch stride already equals
    # T * row_stride. Avoid an unnecessary .contiguous() copy and kernel div/mod.
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    vr_in = v_residual if v_residual.stride(-1) == 1 else v_residual.contiguous()
    lam_c = v_res_lambda.reshape(()).contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()

    q_out = torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device)
    k_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    v_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    q_rstd = torch.empty((B, T, n_heads), dtype=torch.float32, device=device)
    k_rstd = torch.empty((B, T, n_kv_heads), dtype=torch.float32, device=device)
    if N == 0:
        return q_out, k_out, v_out, q_rstd, k_rstd

    block_n = 64 if head_dim <= 64 else 32
    grid = (triton.cdiv(N, block_n), h_tot)
    _qkv_qk_norm_rope_fwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        q_out,
        k_out,
        v_out,
        q_rstd,
        k_rstd,
        N,
        T,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        eps,
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=True,
        V_RES_ptr=vr_in,
        VLAM_ptr=lam_c,
        stride_vr_b=vr_in.stride(0),
        stride_vr_t=vr_in.stride(1),
        stride_vr_h=vr_in.stride(2),
        num_warps=4,
    )
    return q_out, k_out, v_out, q_rstd, k_rstd


@_qkv_qk_norm_rope_vres_fwd_op.register_fake
def _qkv_qk_norm_rope_vres_fwd_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    return (
        torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_heads), dtype=torch.float32, device=device),
        torch.empty((B, T, n_kv_heads), dtype=torch.float32, device=device),
    )


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_vres_bwd", mutates_args=())
def _qkv_qk_norm_rope_vres_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dv_res: bool,
    needs_dlam: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    same_cuda = (
        qkv.is_cuda
        and dq.device == device
        and dk.device == device
        and dv.device == device
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
        and q_rstd.device == device
        and k_rstd.device == device
        and v_residual.device == device
        and v_res_lambda.device == device
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (rope_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_vres_bwd_ref(
            dq, dk, dv, qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd,
            v_residual, v_res_lambda, n_heads, n_kv_heads, head_dim,
            needs_dqkv, needs_dqw, needs_dkw, needs_dv_res, needs_dlam,
        )

    N = B * T
    h_tot = n_heads + 2 * n_kv_heads
    if N == 0:
        return (
            torch.zeros((B, T, h_tot * head_dim), dtype=qkv.dtype, device=device)
            if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device),
            torch.zeros_like(q_weight) if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=device),
            torch.zeros_like(k_weight) if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=device),
            torch.zeros_like(v_residual, memory_format=torch.contiguous_format)
            if needs_dv_res else torch.empty((0,), dtype=v_residual.dtype, device=device),
            torch.zeros_like(v_res_lambda) if needs_dlam else torch.empty((0,), dtype=v_res_lambda.dtype, device=device),
        )

    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    # Row-major fast path: contiguous OR a padded row slice (e.g. a [..., :960]
    # slice of a pad-976 qkv+gate tensor) whose batch stride already equals
    # T * row_stride. Avoid an unnecessary .contiguous() copy and kernel div/mod.
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    vr_in = v_residual if v_residual.stride(-1) == 1 else v_residual.contiguous()
    lam_c = v_res_lambda.reshape(()).contiguous()
    dq_in = dq if dq.stride(-1) == 1 else dq.contiguous()
    dk_in = dk if dk.stride(-1) == 1 else dk.contiguous()
    dv_in = dv if dv.stride(-1) == 1 else dv.contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    qr_c = q_rstd.contiguous()
    kr_c = k_rstd.contiguous()

    block_n = 64 if head_dim <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)

    dqkv = (
        torch.empty((B, T, h_tot * head_dim), dtype=qkv.dtype, device=device)
        if needs_dqkv else torch.empty((1,), dtype=qkv.dtype, device=device)
    )
    dwq_part = (
        torch.empty((num_n_blocks * n_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dqw else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dwk_part = (
        torch.empty((num_n_blocks * n_kv_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dkw else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dv_res = (
        torch.empty((B, T, n_kv_heads, head_dim), dtype=v_residual.dtype, device=device)
        if needs_dv_res else torch.empty((1,), dtype=v_residual.dtype, device=device)
    )
    dlam_part = (
        torch.empty((num_n_blocks * n_kv_heads,), dtype=torch.float32, device=device)
        if needs_dlam else torch.empty((1,), dtype=torch.float32, device=device)
    )

    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    grid = (num_n_blocks, h_tot)
    _qkv_qk_norm_rope_bwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        qr_c,
        kr_c,
        dq_in,
        dk_in,
        dv_in,
        dqkv,
        dwq_part,
        dwk_part,
        N,
        T,
        num_n_blocks,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        dq_in.stride(0),
        dq_in.stride(1),
        dq_in.stride(2),
        dk_in.stride(0),
        dk_in.stride(1),
        dk_in.stride(2),
        dv_in.stride(0),
        dv_in.stride(1),
        dv_in.stride(2),
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        NEEDS_DQKV=needs_dqkv,
        NEEDS_DQW=needs_dqw,
        NEEDS_DKW=needs_dkw,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=True,
        NEEDS_DV_RES=needs_dv_res,
        NEEDS_DLAM=needs_dlam,
        V_RES_ptr=vr_in,
        VLAM_ptr=lam_c,
        DV_RES_ptr=dv_res,
        DLAM_PART_ptr=dlam_part,
        stride_vr_b=vr_in.stride(0),
        stride_vr_t=vr_in.stride(1),
        stride_vr_h=vr_in.stride(2),
        num_warps=4,
    )

    dq_out = dqkv if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device)
    if needs_dqw:
        dq_w = (
            dwq_part.view(num_n_blocks, n_heads, head_dim).sum(dim=0)
            if per_head else dwq_part.sum(dim=0)
        ).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=device)
    if needs_dkw:
        dk_w = (
            dwk_part.view(num_n_blocks, n_kv_heads, head_dim).sum(dim=0)
            if per_head else dwk_part.sum(dim=0)
        ).to(dtype=k_weight.dtype)
    else:
        dk_w = torch.empty((0,), dtype=k_weight.dtype, device=device)
    dv_res_out = dv_res if needs_dv_res else torch.empty((0,), dtype=v_residual.dtype, device=device)
    dlam_out = (
        dlam_part.sum().to(dtype=v_res_lambda.dtype).reshape(v_res_lambda.shape)
        if needs_dlam else torch.empty((0,), dtype=v_res_lambda.dtype, device=device)
    )
    return dq_out, dq_w, dk_w, dv_res_out, dlam_out


@_qkv_qk_norm_rope_vres_bwd_op.register_fake
def _qkv_qk_norm_rope_vres_bwd_fake(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    v_residual: torch.Tensor,
    v_res_lambda: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dv_res: bool,
    needs_dlam: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    h_tot = n_heads + 2 * n_kv_heads
    return (
        torch.empty((B, T, h_tot * head_dim), dtype=qkv.dtype, device=qkv.device)
        if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=qkv.device),
        torch.empty_like(q_weight, memory_format=torch.contiguous_format)
        if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device),
        torch.empty_like(k_weight, memory_format=torch.contiguous_format)
        if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device),
        torch.empty_like(v_residual, memory_format=torch.contiguous_format)
        if needs_dv_res else torch.empty((0,), dtype=v_residual.dtype, device=v_residual.device),
        torch.empty_like(v_res_lambda, memory_format=torch.contiguous_format)
        if needs_dlam else torch.empty((0,), dtype=v_res_lambda.dtype, device=v_res_lambda.device),
    )


def _qkv_vres_setup_context(ctx, inputs, output):
    qkv, q_weight, k_weight, cos, sin, v_residual, v_res_lambda, n_heads, n_kv_heads, head_dim, _ = inputs
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("fused_qkv_qk_norm_rope does not support gradients through cos/sin")
    _, _, _, q_rstd, k_rstd = output
    ctx.save_for_backward(qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd, v_residual, v_res_lambda)
    ctx.n_heads = n_heads
    ctx.n_kv_heads = n_kv_heads
    ctx.head_dim = head_dim


def _qkv_vres_backward(ctx, dq, dk, dv, _grad_qr, _grad_kr):
    qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd, v_residual, v_res_lambda = ctx.saved_tensors
    needs_dqkv = bool(ctx.needs_input_grad[0])
    needs_dqw = bool(ctx.needs_input_grad[1])
    needs_dkw = bool(ctx.needs_input_grad[2])
    needs_dv_res = bool(ctx.needs_input_grad[5])
    needs_dlam = bool(ctx.needs_input_grad[6])
    if (dq is None and dk is None and dv is None) or not (
        needs_dqkv or needs_dqw or needs_dkw or needs_dv_res or needs_dlam
    ):
        return (None,) * 11
    B, T, _ = qkv.shape
    if dq is None:
        dq = torch.zeros((B, T, ctx.n_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dk is None:
        dk = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dv is None:
        dv = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    dqkv, dq_w, dk_w, dv_res, dlam = _qkv_qk_norm_rope_vres_bwd_op(
        dq, dk, dv, qkv, q_weight, k_weight, cos, sin, q_rstd, k_rstd,
        v_residual, v_res_lambda, ctx.n_heads, ctx.n_kv_heads, ctx.head_dim,
        needs_dqkv, needs_dqw, needs_dkw, needs_dv_res, needs_dlam,
    )
    return (
        dqkv if needs_dqkv else None,
        dq_w if needs_dqw else None,
        dk_w if needs_dkw else None,
        None,
        None,
        dv_res if needs_dv_res else None,
        dlam if needs_dlam else None,
        None,
        None,
        None,
        None,
    )


_qkv_qk_norm_rope_vres_fwd_op.register_autograd(
    _qkv_vres_backward, setup_context=_qkv_vres_setup_context
)


def _classify_ssmax_log_n(
    ssmax_log_n: torch.Tensor, B: int, T: int
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Classify ssmax_log_n into 'shared' (T,) or 'batched' (B*T,)."""
    s = tuple(ssmax_log_n.shape)
    if s in ((T,), (1, T), (1, 1, T), (1, 1, T, 1), (1, T, 1)):
        return "shared", ssmax_log_n.reshape(T).contiguous()
    if s in ((B, T), (B, 1, T), (B, 1, T, 1), (B, T, 1)):
        if B == 1:
            return "shared", ssmax_log_n.reshape(T).contiguous()
        return "batched", ssmax_log_n.reshape(B * T).contiguous()
    return None, None


def _normalize_ssmax_log_n_ref(
    ssmax_log_n: torch.Tensor, B: int, T: int
) -> torch.Tensor:
    s = tuple(ssmax_log_n.shape)
    if s in ((T,), (1, T), (1, 1, T), (1, 1, T, 1), (1, T, 1)):
        return ssmax_log_n.reshape(1, T, 1, 1)
    if s in ((B, T), (B, 1, T), (B, 1, T, 1), (B, T, 1)):
        return ssmax_log_n.reshape(B, T, 1, 1)
    return ssmax_log_n


def _qkv_qk_norm_rope_v5_fwd_ref(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    n_rot: int,
    has_ssmax: bool,
    return_pre_rope_k: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    c_dtype = (
        torch.float64
        if (
            qkv.dtype == torch.float64
            or q_weight.dtype == torch.float64
            or k_weight.dtype == torch.float64
            or (has_ssmax and ssmax_s.dtype == torch.float64)
        )
        else torch.float32
    )
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_raw, k_raw, v_raw = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_raw = q_raw.view(B, T, n_heads, head_dim)
    k_raw = k_raw.view(B, T, n_kv_heads, head_dim)
    v_out = v_raw.view(B, T, n_kv_heads, head_dim).clone(memory_format=torch.contiguous_format)

    q_f = q_raw.to(c_dtype)
    k_f = k_raw.to(c_dtype)
    q_rstd = torch.rsqrt(q_f.pow(2).mean(dim=-1) + float(eps))
    k_rstd = torch.rsqrt(k_f.pow(2).mean(dim=-1) + float(eps))

    q_u = q_f * q_rstd.unsqueeze(-1) * q_weight.to(c_dtype)
    k_u = k_f * k_rstd.unsqueeze(-1) * k_weight.to(c_dtype)
    da_k_out = (
        k_u.to(dtype=qkv.dtype).clone(memory_format=torch.contiguous_format)
        if return_pre_rope_k
        else torch.empty((0,), dtype=qkv.dtype, device=qkv.device)
    )

    d_half = head_dim // 2
    if n_rot == 0:
        q_rot = q_u
        k_rot = k_u
    else:
        cos_n, sin_n = _normalize_rope_cos_sin_ref(cos, sin, B, T, head_dim)
        cos_f = cos_n.to(c_dtype)
        sin_f = sin_n.to(c_dtype)
        if 0 < n_rot < d_half:
            w_rot = 2 * n_rot
            q_rot = torch.cat(
                (
                    _apply_rope_interleaved_fp32(q_u[..., :w_rot], cos_f[..., :n_rot], sin_f[..., :n_rot]),
                    q_u[..., w_rot:],
                ),
                dim=-1,
            )
            k_rot = torch.cat(
                (
                    _apply_rope_interleaved_fp32(k_u[..., :w_rot], cos_f[..., :n_rot], sin_f[..., :n_rot]),
                    k_u[..., w_rot:],
                ),
                dim=-1,
            )
        else:
            q_rot = _apply_rope_interleaved_fp32(q_u, cos_f, sin_f)
            k_rot = _apply_rope_interleaved_fp32(k_u, cos_f, sin_f)

    if has_ssmax:
        log_n = _normalize_ssmax_log_n_ref(ssmax_log_n, B, T).to(c_dtype)
        s_h = F.softplus(ssmax_s.to(c_dtype)).view(1, 1, n_heads, 1)
        q_rot = q_rot * (s_h * log_n)

    q_out = q_rot.to(dtype=qkv.dtype).clone(memory_format=torch.contiguous_format)
    k_out = k_rot.to(dtype=qkv.dtype).clone(memory_format=torch.contiguous_format)
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32
    return (
        q_out,
        k_out,
        v_out,
        da_k_out,
        q_rstd.to(rstd_dtype).contiguous(),
        k_rstd.to(rstd_dtype).contiguous(),
    )


def _qkv_qk_norm_rope_v5_bwd_ref(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    d_da_k: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    n_rot: int,
    has_ssmax: bool,
    has_dda_k: bool,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dssmax: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    c_dtype = (
        torch.float64
        if (
            qkv.dtype == torch.float64
            or q_weight.dtype == torch.float64
            or k_weight.dtype == torch.float64
            or (has_ssmax and ssmax_s.dtype == torch.float64)
        )
        else torch.float32
    )
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_raw, k_raw, _ = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_f = q_raw.view(B, T, n_heads, head_dim).to(c_dtype)
    k_f = k_raw.view(B, T, n_kv_heads, head_dim).to(c_dtype)
    q_rstd_f = q_rstd.to(c_dtype)
    k_rstd_f = k_rstd.to(c_dtype)

    d_half = head_dim // 2
    dq_f = dq.to(c_dtype)
    dk_f = dk.to(c_dtype)
    if n_rot == 0:
        dq_unrot = dq_f
        du_k = dk_f
    else:
        cos_n, sin_n = _normalize_rope_cos_sin_ref(cos, sin, B, T, head_dim)
        cos_f = cos_n.to(c_dtype)
        sin_f = sin_n.to(c_dtype)
        if 0 < n_rot < d_half:
            w_rot = 2 * n_rot
            dq_unrot = torch.cat(
                (
                    _inv_rope_interleaved_fp32(dq_f[..., :w_rot], cos_f[..., :n_rot], sin_f[..., :n_rot]),
                    dq_f[..., w_rot:],
                ),
                dim=-1,
            )
            du_k = torch.cat(
                (
                    _inv_rope_interleaved_fp32(dk_f[..., :w_rot], cos_f[..., :n_rot], sin_f[..., :n_rot]),
                    dk_f[..., w_rot:],
                ),
                dim=-1,
            )
        else:
            dq_unrot = _inv_rope_interleaved_fp32(dq_f, cos_f, sin_f)
            du_k = _inv_rope_interleaved_fp32(dk_f, cos_f, sin_f)

    if has_dda_k:
        du_k = du_k + d_da_k.to(c_dtype)

    qw_f = q_weight.to(c_dtype)
    kw_f = k_weight.to(c_dtype)
    if has_ssmax:
        log_n = _normalize_ssmax_log_n_ref(ssmax_log_n, B, T).to(c_dtype)
        s_raw = ssmax_s.to(c_dtype).view(1, 1, n_heads, 1)
        s_soft = F.softplus(s_raw)
        gamma = s_soft * log_n
        s_dot = ((dq_unrot * qw_f) * q_f).sum(dim=-1, keepdim=True)
        if needs_dssmax:
            d_gamma = q_rstd_f.unsqueeze(-1) * s_dot
            d_ssmax = (
                (d_gamma * log_n * torch.sigmoid(s_raw))
                .sum(dim=(0, 1, 3))
                .to(dtype=ssmax_s.dtype)
                .contiguous()
            )
        else:
            d_ssmax = torch.empty((0,), dtype=ssmax_s.dtype, device=ssmax_s.device)
        du_q = dq_unrot * gamma
    else:
        d_ssmax = torch.empty((0,), dtype=ssmax_s.dtype, device=ssmax_s.device)
        du_q = dq_unrot

    if needs_dqw:
        sum_dims_q = (0, 1) if q_weight.ndim == 2 else (0, 1, 2)
        dq_w = (du_q * q_f * q_rstd_f.unsqueeze(-1)).sum(dim=sum_dims_q).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device)

    if needs_dkw:
        sum_dims_k = (0, 1) if k_weight.ndim == 2 else (0, 1, 2)
        dk_w = (du_k * k_f * k_rstd_f.unsqueeze(-1)).sum(dim=sum_dims_k).to(dtype=k_weight.dtype)
    else:
        dk_w = torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device)

    if needs_dqkv:
        duw_q = du_q * qw_f
        dot_q = (duw_q * q_f).mean(dim=-1, keepdim=True)
        dx_q = q_rstd_f.unsqueeze(-1) * (duw_q - q_f * (q_rstd_f.unsqueeze(-1).pow(2) * dot_q))

        duw_k = du_k * kw_f
        dot_k = (duw_k * k_f).mean(dim=-1, keepdim=True)
        dx_k = k_rstd_f.unsqueeze(-1) * (duw_k - k_f * (k_rstd_f.unsqueeze(-1).pow(2) * dot_k))

        dqkv = torch.cat(
            (
                dx_q.to(dtype=qkv.dtype).reshape(B, T, q_dim),
                dx_k.to(dtype=qkv.dtype).reshape(B, T, kv_dim),
                dv.to(dtype=qkv.dtype).reshape(B, T, kv_dim),
            ),
            dim=-1,
        )
    else:
        dqkv = torch.empty((0,), dtype=qkv.dtype, device=qkv.device)

    return dqkv, dq_w, dk_w, d_ssmax


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_v5_fwd", mutates_args=())
def _qkv_qk_norm_rope_v5_fwd_op(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    n_rot: int,
    has_ssmax: bool,
    return_pre_rope_k: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, last_dim = qkv.shape
    h_tot = n_heads + 2 * n_kv_heads
    qkv_dim = h_tot * head_dim
    if last_dim < qkv_dim:
        raise ValueError(f"qkv last dim {last_dim} < {qkv_dim}")
    if last_dim > qkv_dim:
        qkv = qkv[..., :qkv_dim]
    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    device = qkv.device
    d_half = head_dim // 2
    triton_n_rot_ok = n_rot in (0, d_half // 2, d_half)
    same_cuda = (
        qkv.is_cuda
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
        and ((not has_ssmax) or (ssmax_s.device == device and ssmax_log_n.device == device))
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    logn_mode: Optional[str] = "shared"
    logn_c: Optional[torch.Tensor] = None
    if has_ssmax:
        logn_mode, logn_c = _classify_ssmax_log_n(ssmax_log_n, B, T)
    is_fp64 = (
        qkv.dtype == torch.float64
        or q_weight.dtype == torch.float64
        or k_weight.dtype == torch.float64
        or (has_ssmax and ssmax_s.dtype == torch.float64)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or is_fp64
        or (not triton_n_rot_ok)
        or (rope_mode is None)
        or (has_ssmax and logn_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 4
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_v5_fwd_ref(
            qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n,
            n_heads, n_kv_heads, head_dim, eps, int(n_rot),
            bool(has_ssmax), bool(return_pre_rope_k),
        )
    eff_n_rot = int(n_rot)

    N = B * T
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()

    q_out = torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device)
    k_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    v_out = torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
    da_k_out = (
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
        if return_pre_rope_k
        else torch.empty((0,), dtype=qkv.dtype, device=device)
    )
    q_rstd = torch.empty((B, T, n_heads), dtype=torch.float32, device=device)
    k_rstd = torch.empty((B, T, n_kv_heads), dtype=torch.float32, device=device)
    if N == 0:
        return q_out, k_out, v_out, da_k_out, q_rstd, k_rstd

    da_k_arg = da_k_out if return_pre_rope_k else torch.empty((1,), dtype=qkv.dtype, device=device)
    ssmax_s_arg = ssmax_s.contiguous() if has_ssmax else torch.empty((1,), dtype=torch.float32, device=device)
    logn_arg = logn_c if (has_ssmax and logn_c is not None) else torch.empty((1,), dtype=torch.float32, device=device)

    block_n = 64 if head_dim <= 64 else 32
    grid = (triton.cdiv(N, block_n), h_tot)
    _qkv_qk_norm_rope_fwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        q_out,
        k_out,
        v_out,
        q_rstd,
        k_rstd,
        N,
        T,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        eps,
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=d_half,
        BLOCK_N=block_n,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=False,
        V_RES_ptr=qkv_in,
        VLAM_ptr=qw_c,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        stride_cs_pos=cos_c.stride(0),
        N_ROT=eff_n_rot,
        RETURN_PRE_ROPE_K=bool(return_pre_rope_k),
        HAS_SSMAX=bool(has_ssmax),
        LOGN_BATCHED=(logn_mode == "batched"),
        DA_K_OUT_ptr=da_k_arg,
        SSMAX_S_ptr=ssmax_s_arg,
        SSMAX_LOGN_ptr=logn_arg,
        num_warps=4,
    )
    return q_out, k_out, v_out, da_k_out, q_rstd, k_rstd


@_qkv_qk_norm_rope_v5_fwd_op.register_fake
def _qkv_qk_norm_rope_v5_fwd_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
    n_rot: int,
    has_ssmax: bool,
    return_pre_rope_k: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    rstd_dtype = (
        torch.float64
        if (
            qkv.dtype == torch.float64
            or q_weight.dtype == torch.float64
            or k_weight.dtype == torch.float64
            or (has_ssmax and ssmax_s.dtype == torch.float64)
        )
        else torch.float32
    )
    return (
        torch.empty((B, T, n_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_kv_heads, head_dim), dtype=qkv.dtype, device=device)
        if return_pre_rope_k
        else torch.empty((0,), dtype=qkv.dtype, device=device),
        torch.empty((B, T, n_heads), dtype=rstd_dtype, device=device),
        torch.empty((B, T, n_kv_heads), dtype=rstd_dtype, device=device),
    )


@torch.library.custom_op("looped_engram::qkv_qk_norm_rope_v5_bwd", mutates_args=())
def _qkv_qk_norm_rope_v5_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    d_da_k: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    n_rot: int,
    has_ssmax: bool,
    has_dda_k: bool,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dssmax: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    device = qkv.device
    d_half = head_dim // 2
    triton_n_rot_ok = n_rot in (0, d_half // 2, d_half)
    same_cuda = (
        qkv.is_cuda
        and dq.device == device
        and dk.device == device
        and dv.device == device
        and ((not has_dda_k) or d_da_k.device == device)
        and q_weight.device == device
        and k_weight.device == device
        and cos.device == device
        and sin.device == device
        and q_rstd.device == device
        and k_rstd.device == device
        and ((not has_ssmax) or (ssmax_s.device == device and ssmax_log_n.device == device))
    )
    rope_mode, cos_c, sin_c = _classify_rope_cos_sin(cos, sin, B, T, head_dim)
    logn_mode: Optional[str] = "shared"
    logn_c: Optional[torch.Tensor] = None
    if has_ssmax:
        logn_mode, logn_c = _classify_ssmax_log_n(ssmax_log_n, B, T)
    is_fp64 = (
        qkv.dtype == torch.float64
        or q_weight.dtype == torch.float64
        or k_weight.dtype == torch.float64
        or (has_ssmax and ssmax_s.dtype == torch.float64)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or is_fp64
        or (not triton_n_rot_ok)
        or (rope_mode is None)
        or (has_ssmax and logn_mode is None)
        or (not _is_pow2(head_dim))
        or head_dim < 4
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_v5_bwd_ref(
            dq, dk, dv, d_da_k, qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n,
            q_rstd, k_rstd, n_heads, n_kv_heads, head_dim, int(n_rot),
            bool(has_ssmax), bool(has_dda_k),
            bool(needs_dqkv), bool(needs_dqw), bool(needs_dkw), bool(needs_dssmax),
        )
    eff_n_rot = int(n_rot)

    N = B * T
    h_tot = n_heads + 2 * n_kv_heads
    if N == 0:
        return (
            torch.zeros((B, T, h_tot * head_dim), dtype=qkv.dtype, device=device)
            if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device),
            torch.zeros_like(q_weight) if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=device),
            torch.zeros_like(k_weight) if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=device),
            torch.zeros_like(ssmax_s) if (has_ssmax and needs_dssmax) else torch.empty((0,), dtype=ssmax_s.dtype, device=device),
        )

    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    qkv_row_major = (
        qkv_in.stride(-1) == 1
        and qkv_in.stride(0) == qkv_in.shape[1] * qkv_in.stride(1)
    )
    qkv_is_contig = qkv_row_major
    qkv_row_stride = int(qkv_in.stride(1)) if qkv_row_major else 0
    dq_in = dq if dq.stride(-1) == 1 else dq.contiguous()
    dk_in = dk if dk.stride(-1) == 1 else dk.contiguous()
    dv_in = dv if dv.stride(-1) == 1 else dv.contiguous()
    ddak_in = (
        (d_da_k if d_da_k.stride(-1) == 1 else d_da_k.contiguous())
        if has_dda_k
        else torch.empty((1,), dtype=qkv.dtype, device=device)
    )
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    qr_c = q_rstd.contiguous()
    kr_c = k_rstd.contiguous()
    ssmax_s_arg = ssmax_s.contiguous() if has_ssmax else torch.empty((1,), dtype=torch.float32, device=device)
    logn_arg = logn_c if (has_ssmax and logn_c is not None) else torch.empty((1,), dtype=torch.float32, device=device)

    block_n = 64 if head_dim <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)

    dqkv = (
        torch.empty((B, T, h_tot * head_dim), dtype=qkv.dtype, device=device)
        if needs_dqkv else torch.empty((1,), dtype=qkv.dtype, device=device)
    )
    dwq_part = (
        torch.empty((num_n_blocks * n_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dqw else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dwk_part = (
        torch.empty((num_n_blocks * n_kv_heads, head_dim), dtype=torch.float32, device=device)
        if needs_dkw else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dssmax_part = (
        torch.empty((num_n_blocks, n_heads), dtype=torch.float32, device=device)
        if (has_ssmax and needs_dssmax) else torch.empty((1,), dtype=torch.float32, device=device)
    )

    per_head = q_weight.ndim == 2 and k_weight.ndim == 2
    grid = (num_n_blocks, h_tot)
    _qkv_qk_norm_rope_bwd_kernel[grid](
        qkv_in,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        qr_c,
        kr_c,
        dq_in,
        dk_in,
        dv_in,
        dqkv,
        dwq_part,
        dwk_part,
        N,
        T,
        num_n_blocks,
        qkv_in.stride(0),
        qkv_in.stride(1),
        qkv_row_stride,
        dq_in.stride(0),
        dq_in.stride(1),
        dq_in.stride(2),
        dk_in.stride(0),
        dk_in.stride(1),
        dk_in.stride(2),
        dv_in.stride(0),
        dv_in.stride(1),
        dv_in.stride(2),
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=d_half,
        BLOCK_N=block_n,
        NEEDS_DQKV=needs_dqkv,
        NEEDS_DQW=needs_dqw,
        NEEDS_DKW=needs_dkw,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
        QKV_CONTIGUOUS=qkv_is_contig,
        HAS_V_RES=False,
        NEEDS_DV_RES=False,
        NEEDS_DLAM=False,
        V_RES_ptr=qkv_in,
        VLAM_ptr=qw_c,
        DV_RES_ptr=dqkv,
        DLAM_PART_ptr=dwq_part,
        stride_vr_b=0,
        stride_vr_t=0,
        stride_vr_h=0,
        stride_cs_pos=cos_c.stride(0),
        stride_ddak_b=ddak_in.stride(0) if has_dda_k else 0,
        stride_ddak_t=ddak_in.stride(1) if has_dda_k else 0,
        stride_ddak_h=ddak_in.stride(2) if has_dda_k else 0,
        N_ROT=eff_n_rot,
        HAS_DDA_K=bool(has_dda_k),
        HAS_SSMAX=bool(has_ssmax),
        LOGN_BATCHED=(logn_mode == "batched"),
        NEEDS_DSSMAX=bool(has_ssmax and needs_dssmax),
        DDA_K_ptr=ddak_in,
        SSMAX_S_ptr=ssmax_s_arg,
        SSMAX_LOGN_ptr=logn_arg,
        DSSMAX_PART_ptr=dssmax_part,
        num_warps=4,
    )

    dq_out = dqkv if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device)
    if needs_dqw:
        dq_w = (
            dwq_part.view(num_n_blocks, n_heads, head_dim).sum(dim=0)
            if per_head else dwq_part.sum(dim=0)
        ).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=device)
    if needs_dkw:
        dk_w = (
            dwk_part.view(num_n_blocks, n_kv_heads, head_dim).sum(dim=0)
            if per_head else dwk_part.sum(dim=0)
        ).to(dtype=k_weight.dtype)
    else:
        dk_w = torch.empty((0,), dtype=k_weight.dtype, device=device)
    d_ssmax_out = (
        dssmax_part.sum(dim=0).to(dtype=ssmax_s.dtype).contiguous()
        if (has_ssmax and needs_dssmax)
        else torch.empty((0,), dtype=ssmax_s.dtype, device=device)
    )
    return dq_out, dq_w, dk_w, d_ssmax_out


@_qkv_qk_norm_rope_v5_bwd_op.register_fake
def _qkv_qk_norm_rope_v5_bwd_fake(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    d_da_k: torch.Tensor,
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ssmax_s: torch.Tensor,
    ssmax_log_n: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    n_rot: int,
    has_ssmax: bool,
    has_dda_k: bool,
    needs_dqkv: bool,
    needs_dqw: bool,
    needs_dkw: bool,
    needs_dssmax: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    h_tot = n_heads + 2 * n_kv_heads
    return (
        torch.empty((B, T, h_tot * head_dim), dtype=qkv.dtype, device=qkv.device)
        if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=qkv.device),
        torch.empty_like(q_weight, memory_format=torch.contiguous_format)
        if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device),
        torch.empty_like(k_weight, memory_format=torch.contiguous_format)
        if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device),
        torch.empty_like(ssmax_s, memory_format=torch.contiguous_format)
        if (has_ssmax and needs_dssmax) else torch.empty((0,), dtype=ssmax_s.dtype, device=ssmax_s.device),
    )


def _qkv_v5_setup_context(ctx, inputs, output):
    (
        qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n,
        n_heads, n_kv_heads, head_dim, _eps, n_rot, has_ssmax, return_pre_rope_k,
    ) = inputs
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("fused_qkv_qk_norm_rope does not support gradients through cos/sin")
    _, _, _, _, q_rstd, k_rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n, q_rstd, k_rstd)
    ctx.n_heads = int(n_heads)
    ctx.n_kv_heads = int(n_kv_heads)
    ctx.head_dim = int(head_dim)
    ctx.n_rot = int(n_rot)
    ctx.has_ssmax = bool(has_ssmax)
    ctx.return_pre_rope_k = bool(return_pre_rope_k)


def _qkv_v5_backward(ctx, dq, dk, dv, d_da_k, _grad_qr, _grad_kr):
    qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n, q_rstd, k_rstd = ctx.saved_tensors
    needs_dqkv = bool(ctx.needs_input_grad[0])
    needs_dqw = bool(ctx.needs_input_grad[1])
    needs_dkw = bool(ctx.needs_input_grad[2])
    needs_dssmax = bool(ctx.needs_input_grad[5]) and ctx.has_ssmax
    has_dda_k = ctx.return_pre_rope_k and (d_da_k is not None) and (d_da_k.numel() > 0)
    if (dq is None and dk is None and dv is None and not has_dda_k) or not (
        needs_dqkv or needs_dqw or needs_dkw or needs_dssmax
    ):
        return (None,) * 14
    B, T, _ = qkv.shape
    if dq is None:
        dq = torch.zeros((B, T, ctx.n_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dk is None:
        dk = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    if dv is None:
        dv = torch.zeros((B, T, ctx.n_kv_heads, ctx.head_dim), dtype=qkv.dtype, device=qkv.device)
    ddak_arg = d_da_k if has_dda_k else torch.empty((0,), dtype=qkv.dtype, device=qkv.device)
    dqkv, dq_w, dk_w, d_ssmax = _qkv_qk_norm_rope_v5_bwd_op(
        dq, dk, dv, ddak_arg,
        qkv, q_weight, k_weight, cos, sin, ssmax_s, ssmax_log_n, q_rstd, k_rstd,
        ctx.n_heads, ctx.n_kv_heads, ctx.head_dim, ctx.n_rot,
        ctx.has_ssmax, has_dda_k,
        needs_dqkv, needs_dqw, needs_dkw, needs_dssmax,
    )
    return (
        dqkv if needs_dqkv else None,
        dq_w if needs_dqw else None,
        dk_w if needs_dkw else None,
        None,
        None,
        d_ssmax if needs_dssmax else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_qkv_qk_norm_rope_v5_fwd_op.register_autograd(
    _qkv_v5_backward, setup_context=_qkv_v5_setup_context
)


def fused_qkv_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    v_residual: Optional[torch.Tensor] = None,
    v_res_lambda: Optional[torch.Tensor] = None,
    *,
    n_rot: Optional[int] = None,
    ssmax_s: Optional[torch.Tensor] = None,
    ssmax_log_n: Optional[torch.Tensor] = None,
    return_pre_rope_k: bool = False,
):
    """Fused QKV split + QK RMSNorm + interleaved (p)RoPE (+ optional SSMax / pre-RoPE K / v_residual)."""
    qkv_dim = (int(n_heads) + 2 * int(n_kv_heads)) * int(head_dim)
    if qkv.shape[-1] > qkv_dim:
        qkv = qkv[..., :qkv_dim]
    has_ssmax = (ssmax_s is not None) and (ssmax_log_n is not None)
    use_v5 = (n_rot is not None) or has_ssmax or bool(return_pre_rope_k)
    if use_v5:
        d_half = int(head_dim) // 2
        n_rot_val = d_half if n_rot is None else max(0, min(d_half, int(n_rot)))
        ss_arg = ssmax_s if has_ssmax else torch.empty((0,), dtype=qkv.dtype, device=qkv.device)
        ln_arg = ssmax_log_n if has_ssmax else torch.empty((0,), dtype=torch.float32, device=qkv.device)
        q, k, v, da_k, _, _ = _qkv_qk_norm_rope_v5_fwd_op(
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            ss_arg,
            ln_arg,
            int(n_heads),
            int(n_kv_heads),
            int(head_dim),
            float(eps),
            n_rot_val,
            bool(has_ssmax),
            bool(return_pre_rope_k),
        )
        if v_residual is not None and v_res_lambda is not None:
            lam_f = v_res_lambda.float()
            v = (v.float() + lam_f * (v_residual.float() - v.float())).to(dtype=v.dtype)
        if return_pre_rope_k:
            return q, k, v, da_k
        return q, k, v
    if v_residual is not None and v_res_lambda is not None:
        q, k, v, _, _ = _qkv_qk_norm_rope_vres_fwd_op(
            qkv,
            q_weight,
            k_weight,
            cos,
            sin,
            v_residual,
            v_res_lambda,
            int(n_heads),
            int(n_kv_heads),
            int(head_dim),
            float(eps),
        )
        return q, k, v
    q, k, v, _, _ = _qkv_qk_norm_rope_fwd_op(
        qkv, q_weight, k_weight, cos, sin, int(n_heads), int(n_kv_heads), int(head_dim), float(eps)
    )
    return q, k, v


# ---------------------------------------------------------------------------
# Fused SwiGLU on concatenated gate_up (..., 2 * d_ff) -> (..., d_ff)
# ---------------------------------------------------------------------------


@torch.library.custom_op("looped_engram::fused_swiglu_fwd", mutates_args=())
def _fused_swiglu_fwd_op(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_swiglu expects even last dim, got {gate_up.shape[-1]}")
    if (not HAS_TRITON) or (not gate_up.is_cuda):
        gate, up = gate_up.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(dtype=gate_up.dtype).contiguous()

    orig_shape = gate_up.shape[:-1]
    d_ff = gate_up.shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    N = gu_2d.shape[0]
    out = torch.empty((N, d_ff), dtype=gate_up.dtype, device=gate_up.device)
    if N > 0 and d_ff > 0:
        block_n, block_d = 16, 256
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _swiglu_fwd_kernel[grid](
            gu_2d,
            out,
            N,
            d_ff,
            gu_2d.stride(0),
            out.stride(0),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out.view(*orig_shape, d_ff)


@_fused_swiglu_fwd_op.register_fake
def _fused_swiglu_fwd_fake(gate_up: torch.Tensor) -> torch.Tensor:
    d_ff = gate_up.shape[-1] // 2
    return torch.empty((*gate_up.shape[:-1], d_ff), dtype=gate_up.dtype, device=gate_up.device)


@torch.library.custom_op("looped_engram::fused_swiglu_bwd", mutates_args=())
def _fused_swiglu_bwd_op(dy: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_swiglu expects even last dim, got {gate_up.shape[-1]}")
    if (not HAS_TRITON) or (not gate_up.is_cuda) or (dy.device != gate_up.device):
        gate, up = gate_up.chunk(2, dim=-1)
        g = gate.float()
        u = up.float()
        dy_f = dy.float()
        sig = torch.sigmoid(g)
        d_up = dy_f * (g * sig)
        d_gate = dy_f * u * (sig * (1.0 + g * (1.0 - sig)))
        return torch.cat((d_gate, d_up), dim=-1).to(dtype=gate_up.dtype).contiguous()

    orig_shape = gate_up.shape
    d_ff = orig_shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    dy_2d = dy.reshape(-1, d_ff).contiguous()
    N = gu_2d.shape[0]
    dgu = torch.empty_like(gu_2d)
    if N > 0 and d_ff > 0:
        block_n, block_d = 16, 256
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _swiglu_bwd_kernel[grid](
            gu_2d,
            dy_2d,
            dgu,
            N,
            d_ff,
            gu_2d.stride(0),
            dy_2d.stride(0),
            dgu.stride(0),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return dgu.view(orig_shape)


@_fused_swiglu_bwd_op.register_fake
def _fused_swiglu_bwd_fake(dy: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate_up, memory_format=torch.contiguous_format)


def _swiglu_setup_context(ctx, inputs, output):
    (gate_up,) = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(gate_up)


def _swiglu_backward(ctx, dy):
    (gate_up,) = ctx.saved_tensors
    if dy is None or not ctx.needs_input_grad[0]:
        return (None,)
    return (_fused_swiglu_bwd_op(dy, gate_up),)


_fused_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up on fused gate_up tensor (..., 2*d_ff) -> (..., d_ff)."""
    return _fused_swiglu_fwd_op(gate_up)


# ---------------------------------------------------------------------------
# Fused Residual-Add + RMSNorm: (x, residual, weight, eps) -> (normed, x + residual)
# ---------------------------------------------------------------------------


_DEVICE_ADD_RMS_MAX_PROGS: dict[int, int] = {}


def _get_add_rms_max_progs(device: torch.device) -> int:
    """Return cached 4 * multi_processor_count per CUDA device (CUDA-graph safe, 0 hot-loop overhead)."""
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _DEVICE_ADD_RMS_MAX_PROGS.get(dev_idx)
    if cached is None:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        cached = max(1, 4 * sm_count)
        _DEVICE_ADD_RMS_MAX_PROGS[dev_idx] = cached
    return cached


def _select_add_rms_norm_config(D: int) -> Tuple[bool, int, int]:
    """Choose (single_pass, block_d, num_warps) for fused_add_rms_norm.

    D <= 1024 (incl. D=576) uses SINGLE_PASS with BLOCK_D=1024, num_warps=4 so the
    whole row and the backward `dw_acc` stay in registers, eliminating the 2-pass
    global `DW_PART_ptr` read-modify-write traffic. Larger D falls back to multi-pass
    tiling with a divisor power-of-2 tile (BLOCK_D=256 for D=2048 -> 8x256, etc.).
    """
    if D <= 1024:
        return True, 1024, 4
    if D % 256 == 0:
        return False, 256, 4
    if D % 128 == 0:
        return False, 128, 4
    if D % 64 == 0:
        return False, 64, 2
    return False, 256, 4


def _add_rms_norm_fwd_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_out = (x.float() + residual.float()).to(dtype=x.dtype).contiguous()
    h_f = h_out.float()
    rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1) + eps)
    y = (h_f * rstd.unsqueeze(-1) * weight.float()).to(dtype=x.dtype).contiguous()
    return y, h_out, rstd.contiguous()


def _add_rms_norm_bwd_ref(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    has_dh_in: bool,
    needs_dh: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h_f = h_out.float()
    dy_f = dy.float()
    w_f = weight.float()
    rstd_u = rstd.unsqueeze(-1)

    if needs_dw:
        reduce_dims = tuple(range(h_f.ndim - 1))
        dw = (dy_f * h_f * rstd_u).sum(dim=reduce_dims).to(dtype=weight.dtype)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)

    if needs_dh:
        dyw = dy_f * w_f
        dot = (dyw * h_f).mean(dim=-1, keepdim=True)
        dh_f = rstd_u * (dyw - h_f * (rstd_u * rstd_u * dot))
        if has_dh_in:
            dh_f = dh_f + dh_in.float()
        dh = dh_f.to(dtype=h_out.dtype).contiguous()
    else:
        dh = torch.empty((0,), dtype=h_out.dtype, device=h_out.device)

    return dh, dw


@torch.library.custom_op("looped_engram::fused_add_rms_norm_fwd", mutates_args=())
def _fused_add_rms_norm_fwd_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    if D <= 0:
        raise ValueError(f"fused_add_rms_norm requires D > 0, got {D}")
    if weight.shape != (D,):
        raise ValueError(f"fused_add_rms_norm weight shape {tuple(weight.shape)} != ({D},)")
    same_cuda = x.is_cuda and residual.device == x.device and weight.device == x.device
    if (not HAS_TRITON) or (not same_cuda):
        return _add_rms_norm_fwd_ref(x, residual, weight, eps)

    orig_shape = x.shape
    x_2d = x.reshape(-1, D).contiguous()
    res_2d = residual.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    N = x_2d.shape[0]
    device = x.device

    y_2d = torch.empty_like(x_2d)
    h_2d = torch.empty_like(x_2d)
    rstd_1d = torch.empty((N,), dtype=torch.float32, device=device)

    if N > 0:
        single_pass, block_d, num_warps = _select_add_rms_norm_config(D)
        _add_rms_norm_fwd_kernel[(N,)](
            x_2d,
            res_2d,
            w_c,
            y_2d,
            h_2d,
            rstd_1d,
            N,
            D,
            1.0 / float(D),
            x_2d.stride(0),
            res_2d.stride(0),
            y_2d.stride(0),
            h_2d.stride(0),
            eps,
            BLOCK_D=block_d,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )

    return y_2d.view(orig_shape), h_2d.view(orig_shape), rstd_1d.view(orig_shape[:-1])


@_fused_add_rms_norm_fwd_op.register_fake
def _fused_add_rms_norm_fwd_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op("looped_engram::fused_add_rms_norm_bwd", mutates_args=())
def _fused_add_rms_norm_bwd_op(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    has_dh_in: bool,
    needs_dh: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = h_out.shape[-1]
    same_cuda = (
        h_out.is_cuda
        and dy.device == h_out.device
        and weight.device == h_out.device
        and rstd.device == h_out.device
        and (not has_dh_in or dh_in.device == h_out.device)
    )
    if (not HAS_TRITON) or (not same_cuda) or D <= 0:
        return _add_rms_norm_bwd_ref(
            dy, dh_in, h_out, weight, rstd, has_dh_in, needs_dh, needs_dw
        )

    orig_shape = h_out.shape
    h_2d = h_out.reshape(-1, D).contiguous()
    dy_2d = dy.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    rstd_1d = rstd.reshape(-1).contiguous()
    N = h_2d.shape[0]
    device = h_out.device

    if N == 0:
        return (
            torch.zeros_like(h_out, memory_format=torch.contiguous_format)
            if needs_dh
            else torch.empty((0,), dtype=h_out.dtype, device=device),
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device),
        )

    if has_dh_in:
        dhin_2d = dh_in.reshape(-1, D).contiguous()
        stride_dhin = dhin_2d.stride(0)
    else:
        dhin_2d = torch.empty((1,), dtype=h_out.dtype, device=device)
        stride_dhin = 0

    dh_2d = torch.empty_like(h_2d) if needs_dh else torch.empty((1,), dtype=h_out.dtype, device=device)
    stride_dhout = dh_2d.stride(0) if needs_dh else 0

    single_pass, block_d, num_warps = _select_add_rms_norm_config(D)
    # 4x SM count cached per device index for clean wave occupancy across GPU generations.
    num_progs = min(N, _get_add_rms_max_progs(device))
    dw_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if (needs_dw and single_pass)
        else (
            torch.zeros((num_progs, D), dtype=torch.float32, device=device)
            if needs_dw
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
    )

    _add_rms_norm_bwd_kernel[(num_progs,)](
        h_2d,
        w_c,
        rstd_1d,
        dy_2d,
        dhin_2d,
        dh_2d,
        dw_part,
        N,
        D,
        1.0 / float(D),
        num_progs,
        h_2d.stride(0),
        dy_2d.stride(0),
        stride_dhin,
        stride_dhout,
        BLOCK_D=block_d,
        HAS_DH_IN=has_dh_in,
        NEEDS_DH=needs_dh,
        NEEDS_DW=needs_dw,
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )

    dh_out = dh_2d.view(orig_shape) if needs_dh else torch.empty((0,), dtype=h_out.dtype, device=device)
    dw_out = (
        dw_part.sum(dim=0).to(dtype=weight.dtype)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=device)
    )
    return dh_out, dw_out


@_fused_add_rms_norm_bwd_op.register_fake
def _fused_add_rms_norm_bwd_fake(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    has_dh_in: bool,
    needs_dh: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(h_out, memory_format=torch.contiguous_format)
        if needs_dh
        else torch.empty((0,), dtype=h_out.dtype, device=h_out.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
    )


def _add_rms_norm_setup_context(ctx, inputs, output):
    _, _, weight, _ = inputs
    _, h_out, rstd = output
    ctx.save_for_backward(h_out, weight, rstd)


def _add_rms_norm_backward(ctx, dy, dh_in, _grad_rstd):
    h_out, weight, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dres = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_dh = needs_dx or needs_dres

    if dy is None:
        if dh_in is None or not needs_dh:
            return None, None, None, None
        dh = dh_in.to(dtype=h_out.dtype)
        return (dh if needs_dx else None, dh if needs_dres else None, None, None)

    has_dh_in = dh_in is not None
    dh_in_arg = dh_in if has_dh_in else torch.empty((0,), dtype=h_out.dtype, device=h_out.device)
    dh, dw = _fused_add_rms_norm_bwd_op(
        dy,
        dh_in_arg,
        h_out,
        weight,
        rstd,
        has_dh_in,
        needs_dh,
        needs_dw,
    )
    return (
        dh if needs_dx else None,
        dh if needs_dres else None,
        dw if needs_dw else None,
        None,
    )


_fused_add_rms_norm_fwd_op.register_autograd(
    _add_rms_norm_backward, setup_context=_add_rms_norm_setup_context
)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm: returns `(rms_norm(x + residual, weight, eps), x + residual)`."""
    if x.shape != residual.shape:
        raise ValueError(
            f"fused_add_rms_norm shape mismatch: x={tuple(x.shape)} vs residual={tuple(residual.shape)}"
        )
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError(f"fused_add_rms_norm requires non-empty last dim, got shape {tuple(x.shape)}")
    if weight.shape != (x.shape[-1],):
        raise ValueError(
            f"fused_add_rms_norm weight shape {tuple(weight.shape)} != ({x.shape[-1]},)"
        )
    if residual.dtype != x.dtype:
        residual = residual.to(dtype=x.dtype)
    y, h_out, _ = _fused_add_rms_norm_fwd_op(x, residual, weight, float(eps))
    return y, h_out


# ---------------------------------------------------------------------------
# Fused standalone RMSNorm (supports D > 1024 via _select_add_rms_norm_config,
# reads FP32 weight directly into FP32 regs on CUDA, preserves FP64 gradcheck)
# ---------------------------------------------------------------------------


def _rms_norm_fwd_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if (x.dtype == torch.float64 or weight.dtype == torch.float64) else torch.float32
    x_f = x.to(c_dtype)
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1) + float(eps))
    y = (x_f * rstd.unsqueeze(-1) * weight.to(c_dtype)).to(dtype=x.dtype).contiguous()
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32
    return y, rstd.to(rstd_dtype).contiguous()


def _rms_norm_bwd_ref(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if (x.dtype == torch.float64 or weight.dtype == torch.float64) else torch.float32
    x_f = x.to(c_dtype)
    dy_f = dy.to(c_dtype)
    w_f = weight.to(c_dtype)
    rstd_u = rstd.to(c_dtype).unsqueeze(-1)

    if needs_dw:
        reduce_dims = tuple(range(x_f.ndim - 1))
        dw = (dy_f * x_f * rstd_u).sum(dim=reduce_dims).to(dtype=weight.dtype).contiguous()
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)

    if needs_dx:
        dyw = dy_f * w_f
        dot = (dyw * x_f).mean(dim=-1, keepdim=True)
        dx = (rstd_u * (dyw - x_f * (rstd_u * rstd_u * dot))).to(dtype=x.dtype).contiguous()
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=x.device)

    return dx, dw


@torch.library.custom_op("looped_engram::fused_rms_norm_fwd", mutates_args=())
def _fused_rms_norm_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    if D <= 0:
        raise ValueError(f"fused_rms_norm requires D > 0, got {D}")
    if weight.shape != (D,):
        raise ValueError(f"fused_rms_norm weight shape {tuple(weight.shape)} != ({D},)")
    same_cuda = x.is_cuda and weight.device == x.device
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or x.dtype == torch.float64
        or weight.dtype == torch.float64
    ):
        return _rms_norm_fwd_ref(x, weight, eps)

    orig_shape = x.shape
    x_2d = x.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    N = x_2d.shape[0]
    device = x.device
    y_2d = torch.empty_like(x_2d)
    rstd_1d = torch.empty((N,), dtype=torch.float32, device=device)

    if N > 0:
        single_pass, block_d, num_warps = _select_add_rms_norm_config(D)
        _rms_norm_fwd_kernel[(N,)](
            x_2d,
            w_c,
            y_2d,
            rstd_1d,
            N,
            D,
            1.0 / float(D),
            x_2d.stride(0),
            y_2d.stride(0),
            float(eps),
            BLOCK_D=block_d,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
    return y_2d.view(orig_shape), rstd_1d.view(orig_shape[:-1])


@_fused_rms_norm_fwd_op.register_fake
def _fused_rms_norm_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rstd_dtype = torch.float64 if (x.dtype == torch.float64 or weight.dtype == torch.float64) else torch.float32
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(x.shape[:-1], dtype=rstd_dtype, device=x.device),
    )


@torch.library.custom_op("looped_engram::fused_rms_norm_bwd", mutates_args=())
def _fused_rms_norm_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    device = x.device
    same_cuda = (
        x.is_cuda
        and dy.device == device
        and weight.device == device
        and rstd.device == device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or x.dtype == torch.float64
        or weight.dtype == torch.float64
        or rstd.dtype == torch.float64
    ):
        return _rms_norm_bwd_ref(dy, x, weight, rstd, bool(needs_dx), bool(needs_dw))

    orig_shape = x.shape
    x_2d = x.reshape(-1, D).contiguous()
    dy_2d = dy.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    rstd_1d = rstd.reshape(-1).contiguous()
    N = x_2d.shape[0]
    if N == 0:
        return (
            torch.zeros_like(x) if needs_dx else torch.empty((0,), dtype=x.dtype, device=device),
            torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device),
        )

    single_pass, block_d, num_warps = _select_add_rms_norm_config(D)
    num_progs = min(N, _get_add_rms_max_progs(device))
    dx_2d = torch.empty_like(x_2d) if needs_dx else torch.empty((1,), dtype=x.dtype, device=device)
    if needs_dw:
        dw_part = (
            torch.empty((num_progs, D), dtype=torch.float32, device=device)
            if single_pass
            else torch.zeros((num_progs, D), dtype=torch.float32, device=device)
        )
    else:
        dw_part = torch.empty((1,), dtype=torch.float32, device=device)

    _rms_norm_bwd_kernel[(num_progs,)](
        x_2d,
        w_c,
        rstd_1d,
        dy_2d,
        dx_2d,
        dw_part,
        N,
        D,
        1.0 / float(D),
        num_progs,
        x_2d.stride(0),
        dy_2d.stride(0),
        dx_2d.stride(0) if needs_dx else 0,
        BLOCK_D=block_d,
        NEEDS_DX=bool(needs_dx),
        NEEDS_DW=bool(needs_dw),
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )
    dx_out = dx_2d.view(orig_shape) if needs_dx else torch.empty((0,), dtype=x.dtype, device=device)
    dw_out = (
        dw_part.sum(dim=0).to(dtype=weight.dtype).contiguous()
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=device)
    )
    return dx_out, dw_out


@_fused_rms_norm_bwd_op.register_fake
def _fused_rms_norm_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if needs_dx else torch.empty((0,), dtype=x.dtype, device=x.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw else torch.empty((0,), dtype=weight.dtype, device=weight.device),
    )


def _rms_norm_setup_context(ctx, inputs, output):
    x, weight, _ = inputs
    _, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight, rstd)


def _rms_norm_backward(ctx, dy, _grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    if dy is None or not (needs_dx or needs_dw):
        return None, None, None
    dx, dw = _fused_rms_norm_bwd_op(dy, x, weight, rstd, needs_dx, needs_dw)
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        None,
    )


_fused_rms_norm_fwd_op.register_autograd(
    _rms_norm_backward, setup_context=_rms_norm_setup_context
)


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused RMSNorm supporting arbitrary D (incl. D > 1024), FP32 weights, and FP64 gradcheck."""
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError(f"fused_rms_norm requires non-empty last dim, got shape {tuple(x.shape)}")
    if weight.shape != (x.shape[-1],):
        raise ValueError(f"fused_rms_norm weight shape {tuple(weight.shape)} != ({x.shape[-1]},)")
    y, _ = _fused_rms_norm_fwd_op(x, weight, float(eps))
    return y


# ---------------------------------------------------------------------------
# Fused PowLU (m=3) on concatenated gate_up (..., 2 * d_ff) -> (..., d_ff)
# ---------------------------------------------------------------------------


def _powlu_m3_fwd_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch reference for PowLU m=3 forward (mirrors `_PowLUM3Fn.forward`)."""
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.float()
    u = up.float()
    pos = g > 0.0
    g_pos = torch.where(pos, g, torch.ones_like(g))
    s = torch.sqrt(g_pos)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = torch.log2(g_pos)
    a_pos = torch.exp2(p * log2_g)
    a = torch.where(pos, a_pos, g)
    sig = torch.sigmoid(g)
    phi = a * sig
    return (phi * u).to(dtype=gate_up.dtype).contiguous()


def _powlu_m3_bwd_ref(dy: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch reference for PowLU m=3 backward (mirrors `_PowLUM3Fn.backward`)."""
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.float()
    u = up.float()
    dy_f = dy.float()
    pos = g > 0.0
    g_pos = torch.where(pos, g, torch.ones_like(g))
    s = torch.sqrt(g_pos)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = torch.log2(g_pos)
    a_pos = torch.exp2(p * log2_g)
    a = torch.where(pos, a_pos, g)
    sig = torch.sigmoid(g)
    phi = a * sig
    # P2-1 fix: at extreme small g (e.g. g < ~5.9e-20, where (p-1)*log2(g) < -126),
    # the true derivative a'(g) = p * 2^((p-1)*log2(g)) * (...) underflows toward 0
    # in fp32. Clamping only the EXPONENT to -126 leaves p * 2^-126 * (large
    # negative log2_g term) which can be a huge value (~1e22x overestimate). The
    # correct behavior: when the unclamped exponent is below the fp32 subnormal
    # range, a'(g) underflows to 0.0, so clamp the RESULT to 0 in that regime.
    raw_exp_arg = (p - 1.0) * log2_g
    exp_arg = raw_exp_arg.clamp(min=-126.0, max=80.0)
    a_prime_pos = p * torch.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
    # Zero out the derivative where the true exponent underflows fp32 (< -126).
    a_prime_pos = torch.where(raw_exp_arg < -126.0, torch.zeros_like(a_prime_pos), a_prime_pos)
    a_prime = torch.where(pos, a_prime_pos, torch.ones_like(g))
    phi_prime = a_prime * sig + a * sig * (1.0 - sig)
    d_up = dy_f * phi
    d_gate = dy_f * u * phi_prime
    return torch.cat((d_gate, d_up), dim=-1).to(dtype=gate_up.dtype).contiguous()


@torch.library.custom_op("looped_engram::fused_powlu_m3_fwd", mutates_args=())
def _fused_powlu_m3_fwd_op(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_powlu_m3 expects even last dim, got {gate_up.shape[-1]}")
    if (not HAS_TRITON) or (not gate_up.is_cuda):
        return _powlu_m3_fwd_ref(gate_up)

    orig_shape = gate_up.shape[:-1]
    d_ff = gate_up.shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    N = gu_2d.shape[0]
    out = torch.empty((N, d_ff), dtype=gate_up.dtype, device=gate_up.device)
    if N > 0 and d_ff > 0:
        block_n, block_d = 16, 256
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _powlu_m3_fwd_kernel[grid](
            gu_2d,
            out,
            N,
            d_ff,
            gu_2d.stride(0),
            out.stride(0),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out.view(*orig_shape, d_ff)


@_fused_powlu_m3_fwd_op.register_fake
def _fused_powlu_m3_fwd_fake(gate_up: torch.Tensor) -> torch.Tensor:
    d_ff = gate_up.shape[-1] // 2
    return torch.empty((*gate_up.shape[:-1], d_ff), dtype=gate_up.dtype, device=gate_up.device)


@torch.library.custom_op("looped_engram::fused_powlu_m3_bwd", mutates_args=())
def _fused_powlu_m3_bwd_op(dy: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_powlu_m3 expects even last dim, got {gate_up.shape[-1]}")
    if (not HAS_TRITON) or (not gate_up.is_cuda) or (dy.device != gate_up.device):
        return _powlu_m3_bwd_ref(dy, gate_up)

    orig_shape = gate_up.shape
    d_ff = orig_shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    dy_2d = dy.reshape(-1, d_ff).contiguous()
    N = gu_2d.shape[0]
    dgu = torch.empty_like(gu_2d)
    if N > 0 and d_ff > 0:
        block_n, block_d = 16, 256
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _powlu_m3_bwd_kernel[grid](
            gu_2d,
            dy_2d,
            dgu,
            N,
            d_ff,
            gu_2d.stride(0),
            dy_2d.stride(0),
            dgu.stride(0),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return dgu.view(orig_shape)


@_fused_powlu_m3_bwd_op.register_fake
def _fused_powlu_m3_bwd_fake(dy: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate_up, memory_format=torch.contiguous_format)


def _powlu_m3_setup_context(ctx, inputs, output):
    (gate_up,) = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(gate_up)


def _powlu_m3_backward(ctx, dy):
    (gate_up,) = ctx.saved_tensors
    if dy is None or not ctx.needs_input_grad[0]:
        return (None,)
    return (_fused_powlu_m3_bwd_op(dy, gate_up),)


_fused_powlu_m3_fwd_op.register_autograd(_powlu_m3_backward, setup_context=_powlu_m3_setup_context)


def fused_powlu_m3(
    gate_up: torch.Tensor,
    *,
    return_fp8: bool = False,
):
    """Compute PowLU m=3 gated activation phi_3(gate) * up on fused gate_up (..., 2*d_ff) -> (..., d_ff).

    Registered as a `torch.library.custom_op` so `torch.compile` traces it with zero graph
    breaks (unlike the raw `_PowLUM3Fn` autograd.Function). When `return_fp8=True`, runs the
    full-row retiled kernel and returns `(out, out_q, out_scale)` with E4M3 quantized output
    and fp32 per-row scales `[..., 1]` for `NativeCachedFP8Linear` consumption.
    """
    if return_fp8:
        return _fused_powlu_m3_fp8_fwd_op(gate_up)
    return _fused_powlu_m3_fwd_op(gate_up)


@torch.library.custom_op("looped_engram::fused_powlu_m3_fp8_fwd", mutates_args=())
def _fused_powlu_m3_fp8_fwd_op(
    gate_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_powlu_m3 expects even last dim, got {gate_up.shape[-1]}")
    orig_shape = gate_up.shape[:-1]
    d_ff = gate_up.shape[-1] // 2
    if (
        (not HAS_TRITON)
        or (not gate_up.is_cuda)
        or (gate_up.dtype == torch.float64)
        or not _cuda_cc_at_least(gate_up.device, (8, 9))
    ):
        # P2-4: Triton fp8e4nv codegen requires Ada+ (cc >= 8.9); route sm_86 and
        # fp64 inputs to the exact PyTorch reference instead of failing compilation
        # or silently downcasting fp64 to fp32 inside the kernel.
        out = _powlu_m3_fwd_ref(gate_up)
        out_q, out_scale = _quantize_rowwise_e4m3_ref(out)
        return out, out_q, out_scale

    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    N = gu_2d.shape[0]
    device = gate_up.device
    out = torch.empty((N, d_ff), dtype=gate_up.dtype, device=device)
    out_q = torch.empty((N, d_ff), dtype=torch.float8_e4m3fn, device=device)
    out_scale = torch.empty((N, 1), dtype=torch.float32, device=device)
    if N > 0 and d_ff > 0:
        if d_ff <= 2048:
            block_d = triton.next_power_of_2(max(16, d_ff))
            num_warps = 8 if block_d >= 1024 else 4
            _powlu_m3_row_fp8_fwd_kernel[(N,)](
                gu_2d,
                out,
                out_q,
                out_scale.view(-1),
                N,
                d_ff,
                gu_2d.stride(0),
                out.stride(0),
                out_q.stride(0),
                BLOCK_D=block_d,
                EMIT_FP8=True,
                num_warps=num_warps,
            )
        else:
            _powlu_m3_row_fp8_2pass_fwd_kernel[(N,)](
                gu_2d,
                out,
                out_q,
                out_scale.view(-1),
                N,
                d_ff,
                gu_2d.stride(0),
                out.stride(0),
                out_q.stride(0),
                BLOCK_D=1024,
                num_warps=4,
            )
    return out.view(*orig_shape, d_ff), out_q.view(*orig_shape, d_ff), out_scale.view(*orig_shape, 1)


@_fused_powlu_m3_fp8_fwd_op.register_fake
def _fused_powlu_m3_fp8_fwd_fake(
    gate_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_ff = gate_up.shape[-1] // 2
    orig_shape = gate_up.shape[:-1]
    return (
        torch.empty((*orig_shape, d_ff), dtype=gate_up.dtype, device=gate_up.device),
        torch.empty((*orig_shape, d_ff), dtype=torch.float8_e4m3fn, device=gate_up.device),
        torch.empty((*orig_shape, 1), dtype=torch.float32, device=gate_up.device),
    )


def _powlu_m3_fp8_setup_context(ctx, inputs, output):
    (gate_up,) = inputs
    ctx.set_materialize_grads(False)
    _out, _out_q, out_scale = output
    ctx.save_for_backward(gate_up, out_scale)


def _powlu_m3_fp8_backward(ctx, dy, grad_q, _grad_s):
    gate_up, out_scale = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return (None,)
    grad = None
    if dy is not None:
        grad = dy
    if grad_q is not None:
        # P1-6: consumers that only use `out_q`/`out_scale` (e.g. FP8 producer-quant
        # paths) must still propagate gradients through the quantized output via
        # the straight-through estimator `out_q = STE(out / out_scale)`, so
        # `d_out = d_out_q / out_scale` (P2-2 fix; previously multiplied by scale).
        q_grad = grad_q.float() / out_scale.float().clamp(min=_FP8_MIN_SCALE)
        grad = q_grad if grad is None else (grad.float() + q_grad)
    if grad is None:
        return (None,)
    return (_fused_powlu_m3_bwd_op(grad, gate_up),)


_fused_powlu_m3_fp8_fwd_op.register_autograd(
    _powlu_m3_fp8_backward, setup_context=_powlu_m3_fp8_setup_context
)


def fused_powlu_m3_fp8(gate_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning `(out, out_q_e4m3, out_scale_fp32)` via full-row retiled PowLU."""
    return _fused_powlu_m3_fp8_fwd_op(gate_up)


# ---------------------------------------------------------------------------
# Fused OLT tangential project + residual add + RMSNorm
#   d_perp = d - (<d,z> / (||z||^2 + olt_eps)) * z
#   h      = z + d_perp
#   y      = rms_norm(h, weight, norm_eps)
# Returns (y, h). Single register pass on CUDA (D <= 1024), exact eager fallback.
# ---------------------------------------------------------------------------


def _olt_add_rms_norm_fwd_ref(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float,
    norm_eps: float,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if d.dtype == torch.float64 else torch.float32
    df = d.to(c_dtype)
    zf = z.to(c_dtype)
    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
    coeff = dot / z_sq
    h_f = zf + df - coeff * zf
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32
    if sphere_retract:
        rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1) + float(norm_eps))
        u_hat = h_f * rstd.unsqueeze(-1)
        h_out = u_hat.to(dtype=d.dtype).clone(memory_format=torch.contiguous_format)
        if has_weight:
            y = (u_hat * weight.to(c_dtype)).to(dtype=d.dtype).contiguous()
        else:
            y = torch.empty((0,), dtype=d.dtype, device=d.device)
        return y, h_out, rstd.to(dtype=rstd_dtype).contiguous()

    h_out = h_f.to(dtype=d.dtype).clone(memory_format=torch.contiguous_format)
    # P1-6 fix: compute rstd and y from the ROUNDED h_out (cast back to compute dtype), so
    # forward and backward use identical values for bf16/fp16.
    h_rounded = h_out.to(c_dtype)
    rstd = torch.rsqrt(h_rounded.pow(2).mean(dim=-1) + float(norm_eps))
    if has_weight:
        y = (h_rounded * rstd.unsqueeze(-1) * weight.to(c_dtype)).to(dtype=d.dtype).contiguous()
    else:
        y = torch.empty((0,), dtype=d.dtype, device=d.device)
    rstd_out = rstd.to(dtype=rstd_dtype).contiguous()
    return y, h_out, rstd_out


def _olt_add_rms_norm_bwd_ref(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
    *,
    round_h_to_input_dtype: bool = True,
    has_weight: bool = True,
    sphere_retract: bool = False,
    has_dy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OLT+add+RMSNorm (or Proj-SpheretNorm) backward recomputing in registers (zero `H_ptr` load)."""
    D = d.shape[-1]
    c_dtype = torch.float64 if d.dtype == torch.float64 else torch.float32
    df = d.to(c_dtype)
    zf = z.to(c_dtype)
    rstd_u = rstd.to(c_dtype).unsqueeze(-1)

    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
    coeff = dot / z_sq
    h_raw = zf + df - coeff * zf
    reduce_dims = tuple(range(h_raw.ndim - 1))

    if sphere_retract:
        u_hat = rstd_u * h_raw
        g_u = torch.zeros_like(u_hat)
        if has_dy:
            dy_f = dy.to(c_dtype)
            if has_weight:
                g_u = g_u + dy_f * weight.to(c_dtype)
                if needs_dw:
                    dw = (dy_f * u_hat).sum(dim=reduce_dims).to(dtype=weight.dtype).contiguous()
                else:
                    dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)
            else:
                g_u = g_u + dy_f
                dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)
        else:
            if needs_dw and has_weight:
                dw = torch.zeros_like(weight)
            else:
                dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)
        if has_dh_in:
            g_u = g_u + dh_in.to(c_dtype)
        # Exact Riemannian sphere pullback: dh = r_z * (g_u - (<g_u, u_hat> / D) * u_hat).
        dot_u = (g_u * u_hat).sum(dim=-1, keepdim=True) / float(D)
        dh = rstd_u * (g_u - dot_u * u_hat)
    else:
        # B5 + P1-6: round recomputed `h` to `d.dtype` (BF16/FP16) so it matches forward's `rstd`/`y` bit-for-bit.
        h_f = h_raw.to(dtype=d.dtype).to(c_dtype) if round_h_to_input_dtype else h_raw
        dh = torch.zeros_like(h_f)
        if has_dy:
            dy_f = dy.to(c_dtype)
            w_f = weight.to(c_dtype) if has_weight else 1.0
            dyw = dy_f * w_f
            dot_h = (dyw * h_f).sum(dim=-1, keepdim=True) / float(D)
            dh = rstd_u * (dyw - h_f * (rstd_u * rstd_u * dot_h))
            if needs_dw and has_weight:
                dw = (dy_f * h_f * rstd_u).sum(dim=reduce_dims).to(dtype=weight.dtype).contiguous()
            else:
                dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)
        else:
            dw = (
                torch.zeros_like(weight)
                if (needs_dw and has_weight)
                else torch.empty((0,), dtype=weight.dtype, device=weight.device)
            )
        if has_dh_in:
            dh = dh + dh_in.to(c_dtype)

    # OLT backward: chain dh back through h = z + d - coeff * z.
    gz = (dh * zf).sum(dim=-1, keepdim=True)
    if needs_dd:
        dd = (dh - zf * (gz / z_sq)).to(dtype=d.dtype).contiguous()
    else:
        dd = torch.empty((0,), dtype=d.dtype, device=d.device)
    if needs_dz:
        dz = (dh * (1.0 - coeff) - gz * (df - 2.0 * coeff * zf) / z_sq).to(dtype=z.dtype).contiguous()
    else:
        dz = torch.empty((0,), dtype=z.dtype, device=z.device)
    return dd, dz, dw


if HAS_TRITON:

    @triton.jit
    def _olt_add_rms_norm_fwd_kernel(
        D_ptr,
        Z_ptr,
        W_ptr,
        Y_ptr,
        H_OUT_ptr,
        RSTD_ptr,
        N,
        D,
        inv_d,
        olt_eps,
        norm_eps,
        stride_d,
        stride_z,
        stride_y,
        stride_h,
        BLOCK_D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr = True,
        SPHERE_RETRACT: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        d = tl.load(D_ptr + row * stride_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        z = tl.load(Z_ptr + row * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dot = tl.sum(d * z, axis=0)
        z_sq = tl.sum(z * z, axis=0) + olt_eps
        coeff = dot / z_sq
        h_f = z + d - coeff * z

        if SPHERE_RETRACT:
            rstd = tl.rsqrt(tl.sum(h_f * h_f, axis=0) * inv_d + norm_eps)
            tl.store(RSTD_ptr + row, rstd)
            u_hat = h_f * rstd
            tl.store(H_OUT_ptr + row * stride_h + d_offs, u_hat.to(H_OUT_ptr.dtype.element_ty), mask=d_mask)
            if HAS_WEIGHT:
                w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (u_hat * w).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)
        else:
            h_cast = h_f.to(H_OUT_ptr.dtype.element_ty)
            tl.store(H_OUT_ptr + row * stride_h + d_offs, h_cast, mask=d_mask)

            # P1-6 fix: compute RMSNorm from the ROUNDED h (h_cast back to fp32), not the
            # fp32 h_f.
            h_rounded = h_cast.to(tl.float32)
            sum_sq = tl.sum(h_rounded * h_rounded, axis=0)
            rstd = tl.rsqrt(sum_sq * inv_d + norm_eps)
            tl.store(RSTD_ptr + row, rstd)
            if HAS_WEIGHT:
                w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (h_rounded * rstd * w).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _olt_add_rms_norm_bwd_kernel(
        D_ptr,
        Z_ptr,
        W_ptr,
        RSTD_ptr,
        DY_ptr,
        DH_IN_ptr,
        DD_ptr,
        DZ_ptr,
        DW_PART_ptr,
        N,
        D,
        inv_d,
        olt_eps,
        NUM_PROGS,
        stride_d,
        stride_z,
        stride_dy,
        stride_dhin,
        stride_dd,
        stride_dz,
        BLOCK_D: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DD: tl.constexpr,
        NEEDS_DZ: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        HAS_WEIGHT: tl.constexpr = True,
        SPHERE_RETRACT: tl.constexpr = False,
        HAS_DY: tl.constexpr = True,
    ):
        """B5 + SPHERE_RETRACT: OLT+add+RMSNorm backward with zero `H_ptr` load."""
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        w = (
            tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT
            else tl.zeros([BLOCK_D], dtype=tl.float32)
        )
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        act_ty = D_ptr.dtype.element_ty

        for row in range(pid, N, NUM_PROGS):
            row_i64 = row.to(tl.int64)
            rstd = tl.load(RSTD_ptr + row_i64)
            d = tl.load(D_ptr + row_i64 * stride_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            z = tl.load(Z_ptr + row_i64 * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            dot = tl.sum(d * z, axis=0)
            z_sq = tl.sum(z * z, axis=0) + olt_eps
            coeff = dot / z_sq
            z_new = z + d - coeff * z

            if SPHERE_RETRACT:
                u_hat = z_new * rstd
                g_u = tl.zeros([BLOCK_D], dtype=tl.float32)
                if HAS_DY:
                    dy_f = tl.load(
                        DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    if HAS_WEIGHT:
                        if NEEDS_DW:
                            dw_acc += dy_f * u_hat
                        g_u = g_u + dy_f * w
                    else:
                        g_u = g_u + dy_f
                if HAS_DH_IN:
                    dh_in = tl.load(
                        DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    g_u = g_u + dh_in
                dot_u = tl.sum(g_u * u_hat, axis=0) * inv_d
                dh = rstd * (g_u - dot_u * u_hat)
            else:
                h_f = z_new.to(act_ty).to(tl.float32)
                dh = tl.zeros([BLOCK_D], dtype=tl.float32)
                if HAS_DY:
                    dy_f = tl.load(
                        DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    if NEEDS_DW and HAS_WEIGHT:
                        dw_acc += dy_f * h_f * rstd
                    dyw = dy_f * w if HAS_WEIGHT else dy_f
                    dot_h = tl.sum(dyw * h_f, axis=0) * inv_d
                    dh = rstd * (dyw - h_f * (rstd * rstd * dot_h))
                if HAS_DH_IN:
                    dh_in = tl.load(
                        DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    dh = dh + dh_in

            if NEEDS_DD or NEEDS_DZ:
                gz = tl.sum(dh * z, axis=0)
                if NEEDS_DD:
                    dd = dh - z * (gz / z_sq)
                    tl.store(
                        DD_ptr + row_i64 * stride_dd + d_offs,
                        dd.to(DD_ptr.dtype.element_ty),
                        mask=d_mask,
                    )
                if NEEDS_DZ:
                    dz = dh * (1.0 - coeff) - gz * (d - 2.0 * coeff * z) / z_sq
                    tl.store(
                        DZ_ptr + row_i64 * stride_dz + d_offs,
                        dz.to(DZ_ptr.dtype.element_ty),
                        mask=d_mask,
                    )

        if NEEDS_DW and HAS_WEIGHT and HAS_DY:
            tl.store(DW_PART_ptr + pid_i64 * D + d_offs, dw_acc, mask=d_mask)


@torch.library.custom_op("looped_engram::fused_olt_add_rms_norm_fwd", mutates_args=())
def _fused_olt_add_rms_norm_fwd_op(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float,
    norm_eps: float,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = d.shape[-1]
    if D <= 0:
        raise ValueError(f"fused_olt_add_rms_norm requires D > 0, got {D}")
    if d.shape != z.shape:
        raise ValueError(
            f"fused_olt_add_rms_norm shape mismatch: d={tuple(d.shape)} vs z={tuple(z.shape)}"
        )
    if has_weight and weight.shape != (D,):
        raise ValueError(f"fused_olt_add_rms_norm weight shape {tuple(weight.shape)} != ({D},)")
    same_cuda = d.is_cuda and z.device == d.device and ((not has_weight) or weight.device == d.device)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D > 1024
        or d.dtype == torch.float64
        or z.dtype == torch.float64
        or (has_weight and weight.dtype == torch.float64)
    ):
        return _olt_add_rms_norm_fwd_ref(
            d, z, weight, olt_eps, norm_eps,
            has_weight=bool(has_weight), sphere_retract=bool(sphere_retract),
        )

    orig_shape = d.shape
    d_2d = d.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    device = d.device
    w_c = weight.contiguous() if has_weight else torch.empty((1,), dtype=d.dtype, device=device)
    N = d_2d.shape[0]

    y_2d = torch.empty_like(d_2d) if has_weight else torch.empty((1,), dtype=d.dtype, device=device)
    h_2d = torch.empty_like(d_2d)
    rstd_1d = torch.empty((N,), dtype=torch.float32, device=device)

    if N > 0:
        _olt_add_rms_norm_fwd_kernel[(N,)](
            d_2d,
            z_2d,
            w_c,
            y_2d,
            h_2d,
            rstd_1d,
            N,
            D,
            1.0 / float(D),
            float(olt_eps),
            float(norm_eps),
            d_2d.stride(0),
            z_2d.stride(0),
            y_2d.stride(0) if has_weight else 0,
            h_2d.stride(0),
            BLOCK_D=1024,
            HAS_WEIGHT=bool(has_weight),
            SPHERE_RETRACT=bool(sphere_retract),
            num_warps=4,
        )

    y_out = y_2d.view(orig_shape) if has_weight else torch.empty((0,), dtype=d.dtype, device=device)
    return y_out, h_2d.view(orig_shape), rstd_1d.view(orig_shape[:-1])


@_fused_olt_add_rms_norm_fwd_op.register_fake
def _fused_olt_add_rms_norm_fwd_fake(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float,
    norm_eps: float,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(d, memory_format=torch.contiguous_format)
        if has_weight
        else torch.empty((0,), dtype=d.dtype, device=d.device),
        torch.empty_like(d, memory_format=torch.contiguous_format),
        torch.empty(
            d.shape[:-1],
            dtype=torch.float64 if d.dtype == torch.float64 else torch.float32,
            device=d.device,
        ),
    )


@torch.library.custom_op("looped_engram::fused_olt_add_rms_norm_bwd", mutates_args=())
def _fused_olt_add_rms_norm_bwd_op(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
    has_dy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = d.shape[-1]
    same_cuda = (
        d.is_cuda
        and z.device == d.device
        and rstd.device == d.device
        and ((not has_dy) or dy.device == d.device)
        and ((not has_weight) or weight.device == d.device)
        and ((not has_dh_in) or dh_in.device == d.device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or d.dtype == torch.float64
        or z.dtype == torch.float64
        or (has_weight and weight.dtype == torch.float64)
        or rstd.dtype == torch.float64
    ):
        return _olt_add_rms_norm_bwd_ref(
            dy, dh_in, d, z, weight, rstd, olt_eps,
            has_dh_in, needs_dd, needs_dz, needs_dw,
            has_weight=bool(has_weight),
            sphere_retract=bool(sphere_retract),
            has_dy=bool(has_dy),
        )

    orig_shape = d.shape
    d_2d = d.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    device = d.device
    w_c = weight.contiguous() if has_weight else torch.empty((1,), dtype=d.dtype, device=device)
    rstd_1d = rstd.reshape(-1).contiguous()
    N = d_2d.shape[0]

    if N == 0:
        empty_d = torch.empty((0,), dtype=d.dtype, device=device)
        empty_z = torch.empty((0,), dtype=z.dtype, device=device)
        empty_w = torch.empty((0,), dtype=weight.dtype, device=device)
        return (
            torch.zeros_like(d) if needs_dd else empty_d,
            torch.zeros_like(z) if needs_dz else empty_z,
            torch.zeros_like(weight) if (needs_dw and has_weight) else empty_w,
        )

    if has_dy:
        dy_2d = dy.reshape(-1, D).contiguous()
        stride_dy = dy_2d.stride(0)
    else:
        dy_2d = torch.empty((1,), dtype=d.dtype, device=device)
        stride_dy = 0
    if has_dh_in:
        dhin_2d = dh_in.reshape(-1, D).contiguous()
        stride_dhin = dhin_2d.stride(0)
    else:
        dhin_2d = torch.empty((1,), dtype=d.dtype, device=device)
        stride_dhin = 0

    dd_2d = torch.empty_like(d_2d) if needs_dd else torch.empty((1,), dtype=d.dtype, device=device)
    dz_2d = torch.empty_like(z_2d) if needs_dz else torch.empty((1,), dtype=z.dtype, device=device)
    stride_dd = dd_2d.stride(0) if needs_dd else 0
    stride_dz = dz_2d.stride(0) if needs_dz else 0

    num_progs = min(N, _get_add_rms_max_progs(device))
    eff_needs_dw = bool(needs_dw and has_weight and has_dy)
    dw_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if eff_needs_dw
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    _olt_add_rms_norm_bwd_kernel[(num_progs,)](
        d_2d,
        z_2d,
        w_c,
        rstd_1d,
        dy_2d,
        dhin_2d,
        dd_2d,
        dz_2d,
        dw_part,
        N,
        D,
        1.0 / float(D),
        float(olt_eps),
        num_progs,
        d_2d.stride(0),
        z_2d.stride(0),
        stride_dy,
        stride_dhin,
        stride_dd,
        stride_dz,
        BLOCK_D=1024,
        HAS_DH_IN=bool(has_dh_in),
        NEEDS_DD=bool(needs_dd),
        NEEDS_DZ=bool(needs_dz),
        NEEDS_DW=eff_needs_dw,
        HAS_WEIGHT=bool(has_weight),
        SPHERE_RETRACT=bool(sphere_retract),
        HAS_DY=bool(has_dy),
        num_warps=4,
    )

    dd_out = dd_2d.view(orig_shape) if needs_dd else torch.empty((0,), dtype=d.dtype, device=device)
    dz_out = dz_2d.view(orig_shape) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device)
    if needs_dw and has_weight:
        dw_out = (
            dw_part.sum(dim=0).to(dtype=weight.dtype).contiguous()
            if has_dy
            else torch.zeros_like(weight)
        )
    else:
        dw_out = torch.empty((0,), dtype=weight.dtype, device=device)
    return dd_out, dz_out, dw_out


@_fused_olt_add_rms_norm_bwd_op.register_fake
def _fused_olt_add_rms_norm_bwd_fake(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
    has_dy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(d, memory_format=torch.contiguous_format)
        if needs_dd
        else torch.empty((0,), dtype=d.dtype, device=d.device),
        torch.empty_like(z, memory_format=torch.contiguous_format)
        if needs_dz
        else torch.empty((0,), dtype=z.dtype, device=z.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if (needs_dw and has_weight)
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
    )


def _olt_add_rms_norm_setup_context(ctx, inputs, output):
    d, z, weight, olt_eps, _norm_eps, has_weight, sphere_retract = inputs
    _, _h_out, rstd = output
    ctx.set_materialize_grads(False)
    # B5: drop h_out from saved tensors (recomputed in-register in backward).
    ctx.save_for_backward(d, z, weight, rstd)
    ctx.olt_eps = float(olt_eps)
    ctx.has_weight = bool(has_weight)
    ctx.sphere_retract = bool(sphere_retract)


def _olt_add_rms_norm_backward(ctx, dy, dh_in, _grad_rstd):
    d, z, weight, rstd = ctx.saved_tensors
    needs_dd = bool(ctx.needs_input_grad[0])
    needs_dz = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2]) and ctx.has_weight
    olt_eps = float(ctx.olt_eps)

    if dy is None and not ctx.sphere_retract:
        # No grad through y; only the h path (residual stream) contributes.
        if dh_in is None or not (needs_dd or needs_dz):
            return (None,) * 7
        c_dtype = torch.float64 if d.dtype == torch.float64 else torch.float32
        df = d.to(c_dtype)
        zf = z.to(c_dtype)
        dot = (df * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + olt_eps
        coeff = dot / z_sq
        g = dh_in.to(c_dtype)
        gz = (g * zf).sum(dim=-1, keepdim=True)
        dd = (g - zf * (gz / z_sq)).to(dtype=d.dtype) if needs_dd else None
        dz = (g * (1.0 - coeff) - gz * (df - 2.0 * coeff * zf) / z_sq).to(dtype=z.dtype) if needs_dz else None
        return dd, dz, None, None, None, None, None

    has_dy = (dy is not None) and ctx.has_weight
    has_dh_in = dh_in is not None
    if (not has_dy and not has_dh_in) or not (needs_dd or needs_dz or needs_dw):
        return (None,) * 7
    dy_arg = dy if has_dy else torch.empty((0,), dtype=d.dtype, device=d.device)
    dh_in_arg = dh_in if has_dh_in else torch.empty((0,), dtype=d.dtype, device=d.device)
    dd, dz, dw = _fused_olt_add_rms_norm_bwd_op(
        dy_arg,
        dh_in_arg,
        d,
        z,
        weight,
        rstd,
        olt_eps,
        has_dh_in,
        needs_dd,
        needs_dz,
        needs_dw,
        ctx.has_weight,
        ctx.sphere_retract,
        has_dy,
    )
    return (
        dd if needs_dd else None,
        dz if needs_dz else None,
        dw if (needs_dw and has_dy) else None,
        None,
        None,
        None,
        None,
    )


_fused_olt_add_rms_norm_fwd_op.register_autograd(
    _olt_add_rms_norm_backward, setup_context=_olt_add_rms_norm_setup_context
)


def fused_olt_add_rms_norm(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: Optional[torch.Tensor],
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    *,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused OLT tangential project + residual add + RMSNorm (or Proj-SpheretNorm) in one pass.

    When `weight is None` (e.g. `sphere_retract=True` before X0R), the inner custom_op
    returns an empty output 0 (avoiding custom_op output aliasing and 84 MB Y write)
    and this Python wrapper returns `(h_out, h_out)`.
    """
    if d.shape != z.shape:
        raise ValueError(
            f"fused_olt_add_rms_norm shape mismatch: d={tuple(d.shape)} vs z={tuple(z.shape)}"
        )
    if d.ndim < 1 or d.shape[-1] <= 0:
        raise ValueError(f"fused_olt_add_rms_norm requires non-empty last dim, got {tuple(d.shape)}")
    has_weight = weight is not None
    if has_weight and weight.shape != (d.shape[-1],):
        raise ValueError(
            f"fused_olt_add_rms_norm weight shape {tuple(weight.shape)} != ({d.shape[-1]},)"
        )
    if z.dtype != d.dtype:
        z = z.to(dtype=d.dtype)
    w_arg = weight if has_weight else torch.empty((0,), dtype=d.dtype, device=d.device)
    y, h_out, _ = _fused_olt_add_rms_norm_fwd_op(
        d, z, w_arg, float(olt_eps), float(norm_eps), bool(has_weight), bool(sphere_retract)
    )
    if not has_weight:
        return h_out, h_out
    return y, h_out


# ---------------------------------------------------------------------------
# Fused EOT-masked causal depthwise Conv1D (Canon-A / Canon-C)
#   Input:  x (B, T, D), eot_bitmask (B, T) uint8 (bit j = tap j crosses EOT),
#           weight (D, K), bias (D,)
#   Output: out (B, T, D) where out[b,t,d] = bias[d] + sum_j w[d,j] * x[b,t-(K-1)+j,d]
#           (tap j=0 is the oldest, j=K-1 the current token; F.conv1d weight layout)
#           with tap j zeroed when bitmask[b,t] has bit j set.
#   The bitmask is precomputed ONCE per forward (see `build_eot_tap_bitmask`)
#   so the kernel needs zero cumsum / zero pad / zero transpose.
# ---------------------------------------------------------------------------


def build_eot_tap_bitmask(eot_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Precompute the [B, T] uint8 EOT tap-valid bitmask for the fused dw-conv kernel.

    Tap j (j = 0..K-1) reads `x[b, t-(K-1)+j, :]` (j=0 is the oldest tap, j=K-1 the
    current token), matching the `F.conv1d` weight layout where `w[:, j]` multiplies
    that tap. Bit j of `out[b, t]` is SET when tap j must be ZEROED because an EOT
    token exists strictly between positions t-(K-1)+j and t (inclusive of the tap
    position, exclusive of t). This matches `_causal_dw_conv1d_eot_masked`:
    a tap is valid iff `doc_id[t-(K-1)+j] == doc_id[t]` where doc_id counts EOT
    tokens strictly before each position.

    Runs once per `LoopedTransformer.forward` on the [B, T] bool `eot_mask`.
    """
    B, T = eot_mask.shape
    k = int(kernel_size)
    if k < 1 or k > 8:
        raise ValueError(f"build_eot_tap_bitmask requires 1 <= kernel_size <= 8 (uint8 bitmask), got {k}")
    device = eot_mask.device
    eot_i = eot_mask.to(dtype=torch.int32)
    # doc_id[t] = number of EOT tokens strictly before t.
    doc_id = F.pad(eot_i[:, :-1].cumsum(dim=1), (1, 0), value=0) if T > 1 else torch.zeros_like(eot_i)
    # left-pad doc_id with k-1 zeros (positions before sequence start are doc 0,
    # and x is zero-padded there so those taps contribute 0 anyway).
    doc_ext = F.pad(doc_id, (k - 1, 0), value=0)  # (B, T + k - 1)
    cur_doc = doc_ext[:, k - 1:]  # (B, T) doc_id at each output position t
    mask = torch.zeros((B, T), dtype=torch.uint8, device=device)
    for j in range(k):
        tap_doc = doc_ext[:, j:j + T]  # doc_id at position t-(k-1)+j (tap j's source)
        # tap j is INVALID (bit set) when tap_doc != cur_doc
        invalid = (tap_doc != cur_doc)
        mask = mask | (invalid.to(torch.uint8) << j)
    return mask.contiguous()


def _eot_dw_conv1d_fwd_ref(
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    add_residual: bool = False,
) -> torch.Tensor:
    """Exact PyTorch reference for the EOT-masked depthwise conv (B, T, D) layout."""
    B, T, D = x.shape
    k = int(kernel_size)
    # P2-34: accumulate in fp32 (matching the Triton kernels) then round to x.dtype.
    c_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    w_f = weight.to(c_dtype)
    b_f = bias.to(c_dtype)
    # left-pad x with k-1 zeros along T
    x_ext = F.pad(x.to(c_dtype).transpose(1, 2), (k - 1, 0), value=0.0)  # (B, D, T + k - 1)
    out = torch.zeros((B, D, T), dtype=c_dtype, device=x.device)
    for j in range(k):
        tap_x = x_ext[:, :, j:j + T]  # (B, D, T) = x[b, t-(k-1)+j, d] (j=0 oldest tap)
        # bit j set => tap invalid => zero it
        valid = ((bitmask >> j) & 1 == 0).unsqueeze(1).to(dtype=c_dtype)  # (B, 1, T)
        out = out + tap_x * valid * w_f[:, j].view(1, -1, 1)
    out = out + b_f.view(1, -1, 1)
    conv_out = out.transpose(1, 2).to(dtype=x.dtype).contiguous()  # (B, T, D) in x.dtype
    if add_residual:
        return (x.to(c_dtype) + conv_out.to(c_dtype)).to(dtype=x.dtype).contiguous()
    return conv_out


def _eot_dw_conv1d_bwd_ref(
    dy: torch.Tensor,
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    kernel_size: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference backward for the EOT-masked depthwise conv."""
    B, T, D = x.shape
    k = int(kernel_size)
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    dy_f = dy.float()
    x_ext = F.pad(x.transpose(1, 2), (k - 1, 0), value=0.0)  # (B, D, T+k-1)
    dy_t = dy.transpose(1, 2)  # (B, D, T)

    if needs_dx:
        dx_ext = torch.zeros_like(x_ext, dtype=torch.float32)
        for j in range(k):
            valid = ((bitmask >> j) & 1 == 0).unsqueeze(1).to(torch.float32)  # (B, 1, T)
            contrib = dy_t * valid * w[:, j].view(1, -1, 1).float()  # (B, D, T)
            dx_ext[:, :, j:j + T] += contrib
        dx_f = dx_ext[:, :, k - 1:].transpose(1, 2)
        if add_residual:
            dx_f = dx_f + dy_f
        dx = dx_f.to(dtype=x.dtype).contiguous()
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=x.device)

    if needs_dw:
        dw = torch.zeros((D, k), dtype=torch.float32, device=x.device)
        for j in range(k):
            tap_x = x_ext[:, :, j:j + T].float()  # (B, D, T)
            valid = ((bitmask >> j) & 1 == 0).unsqueeze(1).to(torch.float32)
            dw[:, j] = (dy_t.float() * valid * tap_x).sum(dim=(0, 2))
        dw = dw.to(dtype=weight.dtype).contiguous()
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=x.device)

    if needs_db:
        db = dy_f.sum(dim=(0, 1)).to(dtype=weight.dtype).contiguous()
    else:
        db = torch.empty((0,), dtype=weight.dtype, device=x.device)

    return dx, dw, db


def _eot_dw_conv1d_decode_ref(
    x_new: torch.Tensor,
    state: torch.Tensor,
    eot_state: Optional[torch.Tensor],
    eot_new: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact PyTorch reference for T=1 cached decode depthwise conv with optional EOT reset.

    Args:
        x_new: (B, 1, D) new token input (already valid-masked if applicable).
        state: (B, D, K-1) previous conv taps [t-(K-1), ..., t-1].
        eot_state: Optional (B, K-1) bool EOT history for taps [t-(K-1), ..., t-1].
        eot_new: Optional (B, 1) bool EOT flag at current token t.
        weight: (D, K) depthwise conv weights.
        bias: (D,) depthwise conv bias.
        kernel_size: K >= 2.
        add_residual: When True, returns x_new + conv_out (preserving conv_out dtype round).
    Returns:
        (out (B, 1, D), new_state (B, D, K-1), new_eot_state Optional (B, K-1)).
    """
    B, _, D = x_new.shape
    k = int(kernel_size)
    k_pad = k - 1
    x_cur = x_new[:, 0, :]  # (B, D)
    w_f = weight.float()
    b_f = bias.float()

    acc = b_f.unsqueeze(0) + x_cur.float() * w_f[:, k - 1].unsqueeze(0)
    if eot_state is not None:
        blocked = torch.zeros((B,), dtype=torch.bool, device=x_new.device)
        for j in range(k_pad - 1, -1, -1):
            blocked = blocked | eot_state[:, j].bool()
            valid = (~blocked).float().unsqueeze(1)  # (B, 1)
            acc = acc + state[:, :, j].float() * valid * w_f[:, j].unsqueeze(0)
    else:
        for j in range(k_pad - 1, -1, -1):
            acc = acc + state[:, :, j].float() * w_f[:, j].unsqueeze(0)

    conv_out = acc.to(dtype=x_new.dtype).unsqueeze(1)
    out = (x_new + conv_out) if add_residual else conv_out
    if k_pad > 1:
        new_state = torch.cat((state[:, :, 1:], x_cur.unsqueeze(-1)), dim=-1).contiguous()
    else:
        new_state = x_cur.unsqueeze(-1).contiguous()

    new_eot_state: Optional[torch.Tensor] = None
    if eot_state is not None and eot_new is not None:
        if k_pad > 1:
            new_eot_state = torch.cat((eot_state[:, 1:], eot_new.bool()), dim=1).contiguous()
        else:
            new_eot_state = eot_new.bool().contiguous()
    return out.contiguous(), new_state, new_eot_state


if HAS_TRITON:

    @triton.jit
    def _eot_dw_conv1d_fwd_kernel(
        X_ptr,
        MASK_ptr,
        W_ptr,
        B_ptr,
        OUT_ptr,
        B,
        T,
        D,
        stride_xb,
        stride_xt,
        stride_mb,
        stride_mt,
        stride_ob,
        stride_ot,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        t_mask = t_offs < T
        d_mask = d_offs < D
        mask_2d = t_mask[:, None] & d_mask[None, :]

        b_i64 = pid_b.to(tl.int64)
        # load bitmask row (B, T) -> (BLOCK_T,)
        m = tl.load(
            MASK_ptr + b_i64 * stride_mb + t_offs * stride_mt,
            mask=t_mask,
            other=0,
        ).to(tl.uint8)

        # load bias (D,)
        bias = tl.load(B_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32) + bias[None, :]

        for j in tl.static_range(K):
            # tap j valid where bit j of mask is NOT set
            bit_j = (m >> j) & 1
            valid = (bit_j == 0).to(tl.float32)  # (BLOCK_T,)
            # tap j reads x[b, t-(K-1)+j, d] (j=0 oldest tap, j=K-1 current token),
            # matching build_eot_tap_bitmask bit j and F.conv1d weight layout;
            # src < 0 is the left zero pad.
            src_t = t_offs - (K - 1) + j
            src_mask = (src_t >= 0) & t_mask
            x_ptrs = (
                X_ptr
                + b_i64 * stride_xb
                + src_t[:, None].to(tl.int64) * stride_xt
                + d_offs[None, :]
            )
            x_raw = tl.load(x_ptrs, mask=src_mask[:, None] & d_mask[None, :], other=0.0)
            if j == K - 1:
                x_cur_raw = x_raw
            w_j = tl.load(W_ptr + d_offs * K + j, mask=d_mask, other=0.0).to(tl.float32)
            acc += x_raw.to(tl.float32) * valid[:, None] * w_j[None, :]

        conv_out = acc.to(OUT_ptr.dtype.element_ty)
        if ADD_RESIDUAL:
            # Preserve exact round-conv-then-add semantics in x's dtype (e.g. bf16).
            out_val = (x_cur_raw.to(tl.float32) + conv_out.to(tl.float32)).to(OUT_ptr.dtype.element_ty)
        else:
            out_val = conv_out

        out_ptrs = (
            OUT_ptr
            + b_i64 * stride_ob
            + t_offs[:, None].to(tl.int64) * stride_ot
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_val, mask=mask_2d)

    @triton.jit
    def _eot_dw_conv1d_k4_halo_fwd_kernel(
        X_ptr,
        MASK_ptr,
        W_ptr,
        B_ptr,
        OUT_ptr,
        B,
        T,
        D,
        stride_xb,
        stride_xt,
        stride_mb,
        stride_mt,
        stride_ob,
        stride_ot,
        CHUNK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
    ):
        """Halo-tile register-shift K=4 EOT depthwise conv forward (1x X load vs 4x)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        t_start = pid_t * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)

        w0 = tl.load(W_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)
        bias = tl.load(B_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        x_base = X_ptr + pid_b * stride_xb + d_offs
        m_base = MASK_ptr + pid_b * stride_mb
        o_base = OUT_ptr + pid_b * stride_ob + d_offs

        t_m3 = t_start - 3
        t_m2 = t_start - 2
        t_m1 = t_start - 1
        x_m3 = tl.load(
            x_base + t_m3.to(tl.int64) * stride_xt,
            mask=((t_m3 >= 0) & (t_m3 < T)) & d_mask,
            other=0.0,
        ).to(tl.float32)
        x_m2 = tl.load(
            x_base + t_m2.to(tl.int64) * stride_xt,
            mask=((t_m2 >= 0) & (t_m2 < T)) & d_mask,
            other=0.0,
        ).to(tl.float32)
        x_m1 = tl.load(
            x_base + t_m1.to(tl.int64) * stride_xt,
            mask=((t_m1 >= 0) & (t_m1 < T)) & d_mask,
            other=0.0,
        ).to(tl.float32)

        for t in range(t_start, t_end):
            t_i64 = t.to(tl.int64)
            x_raw = tl.load(x_base + t_i64 * stride_xt, mask=d_mask, other=0.0)
            x_cur = x_raw.to(tl.float32)
            m = tl.load(m_base + t_i64 * stride_mt).to(tl.uint8)
            v0 = ((m & 1) == 0).to(tl.float32)
            v1 = (((m >> 1) & 1) == 0).to(tl.float32)
            v2 = (((m >> 2) & 1) == 0).to(tl.float32)
            v3 = (((m >> 3) & 1) == 0).to(tl.float32)
            acc = bias + v0 * w0 * x_m3 + v1 * w1 * x_m2 + v2 * w2 * x_m1 + v3 * w3 * x_cur
            conv_out = acc.to(OUT_ptr.dtype.element_ty)
            if ADD_RESIDUAL:
                out_val = (x_raw.to(tl.float32) + conv_out.to(tl.float32)).to(
                    OUT_ptr.dtype.element_ty
                )
            else:
                out_val = conv_out
            tl.store(o_base + t_i64 * stride_ot, out_val, mask=d_mask)
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_cur

    @triton.jit
    def _eot_dw_conv1d_k4_halo_bwd_fused_kernel(
        DY_ptr,
        X_ptr,
        MASK_ptr,
        W_ptr,
        DX_ptr,
        DW_PART_ptr,
        DB_PART_ptr,
        B,
        T,
        D,
        NUM_T_BLOCKS,
        TOTAL_BT_BLOCKS,
        NUM_BT_PROGS,
        stride_dyb,
        stride_dyt,
        stride_xb,
        stride_xt,
        stride_mb,
        stride_mt,
        stride_dxb,
        stride_dxt,
        CHUNK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        """Fused single-pass K=4 halo-tile backward computing dx + dw_part + db_part.

        Reads X once and DY once per token (2x loads vs 9x across separate dx + dwdb
        kernels) with deterministic zero-atomic partial reductions.
        """
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        w0 = tl.load(W_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_D], dtype=tl.float32)
        db = tl.zeros([BLOCK_D], dtype=tl.float32)

        for bt_idx in range(pid_bt, TOTAL_BT_BLOCKS, NUM_BT_PROGS):
            b_idx = (bt_idx // NUM_T_BLOCKS).to(tl.int64)
            t_start = (bt_idx % NUM_T_BLOCKS) * CHUNK_T
            t_end = tl.minimum(t_start + CHUNK_T, T)

            dy_base = DY_ptr + b_idx * stride_dyb + d_offs
            x_base = X_ptr + b_idx * stride_xb + d_offs
            m_base = MASK_ptr + b_idx * stride_mb
            dx_base = DX_ptr + b_idx * stride_dxb + d_offs

            x_m3 = tl.zeros([BLOCK_D], dtype=tl.float32)
            x_m2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            x_m1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            if NEEDS_DW:
                tm3 = t_start - 3
                tm2 = t_start - 2
                tm1 = t_start - 1
                x_m3 = tl.load(
                    x_base + tm3.to(tl.int64) * stride_xt,
                    mask=((tm3 >= 0) & (tm3 < T)) & d_mask,
                    other=0.0,
                ).to(tl.float32)
                x_m2 = tl.load(
                    x_base + tm2.to(tl.int64) * stride_xt,
                    mask=((tm2 >= 0) & (tm2 < T)) & d_mask,
                    other=0.0,
                ).to(tl.float32)
                x_m1 = tl.load(
                    x_base + tm1.to(tl.int64) * stride_xt,
                    mask=((tm1 >= 0) & (tm1 < T)) & d_mask,
                    other=0.0,
                ).to(tl.float32)

            t0 = t_start
            t1 = t_start + 1
            t2 = t_start + 2
            dy0 = tl.load(
                dy_base + t0.to(tl.int64) * stride_dyt,
                mask=(t0 < T) & d_mask,
                other=0.0,
            ).to(tl.float32)
            m0 = tl.load(m_base + t0.to(tl.int64) * stride_mt, mask=(t0 < T), other=0).to(tl.uint8)
            dy1 = tl.load(
                dy_base + t1.to(tl.int64) * stride_dyt,
                mask=(t1 < T) & d_mask,
                other=0.0,
            ).to(tl.float32)
            m1 = tl.load(m_base + t1.to(tl.int64) * stride_mt, mask=(t1 < T), other=0).to(tl.uint8)
            dy2 = tl.load(
                dy_base + t2.to(tl.int64) * stride_dyt,
                mask=(t2 < T) & d_mask,
                other=0.0,
            ).to(tl.float32)
            m2 = tl.load(m_base + t2.to(tl.int64) * stride_mt, mask=(t2 < T), other=0).to(tl.uint8)

            for t in range(t_start, t_end):
                t_i64 = t.to(tl.int64)
                t3 = t + 3
                dy3 = tl.load(
                    dy_base + t3.to(tl.int64) * stride_dyt,
                    mask=(t3 < T) & d_mask,
                    other=0.0,
                ).to(tl.float32)
                m3 = tl.load(
                    m_base + t3.to(tl.int64) * stride_mt,
                    mask=(t3 < T),
                    other=0,
                ).to(tl.uint8)

                if NEEDS_DB:
                    db = db + dy0
                if NEEDS_DW:
                    x_cur = tl.load(x_base + t_i64 * stride_xt, mask=d_mask, other=0.0).to(
                        tl.float32
                    )
                    v0_m0 = ((m0 & 1) == 0).to(tl.float32)
                    v1_m0 = (((m0 >> 1) & 1) == 0).to(tl.float32)
                    v2_m0 = (((m0 >> 2) & 1) == 0).to(tl.float32)
                    v3_m0 = (((m0 >> 3) & 1) == 0).to(tl.float32)
                    dw0 = dw0 + dy0 * v0_m0 * x_m3
                    dw1 = dw1 + dy0 * v1_m0 * x_m2
                    dw2 = dw2 + dy0 * v2_m0 * x_m1
                    dw3 = dw3 + dy0 * v3_m0 * x_cur
                    x_m3 = x_m2
                    x_m2 = x_m1
                    x_m1 = x_cur

                if NEEDS_DX:
                    # Adjoint: dx[t] = sum_{j=0..3} dy[t+3-j] * valid(m[t+3-j], j) * w[j] (+ dy[t])
                    val_j3 = (((m0 >> 3) & 1) == 0).to(tl.float32)
                    val_j2 = (((m1 >> 2) & 1) == 0).to(tl.float32)
                    val_j1 = (((m2 >> 1) & 1) == 0).to(tl.float32)
                    val_j0 = ((m3 & 1) == 0).to(tl.float32)
                    dx_val = (
                        dy0 * val_j3 * w3
                        + dy1 * val_j2 * w2
                        + dy2 * val_j1 * w1
                        + dy3 * val_j0 * w0
                    )
                    if ADD_RESIDUAL:
                        dx_val = dx_val + dy0
                    tl.store(
                        dx_base + t_i64 * stride_dxt,
                        dx_val.to(DX_ptr.dtype.element_ty),
                        mask=d_mask,
                    )

                dy0 = dy1
                dy1 = dy2
                dy2 = dy3
                m0 = m1
                m1 = m2
                m2 = m3

        if NEEDS_DB:
            tl.store(DB_PART_ptr + pid_bt.to(tl.int64) * D + d_offs, db, mask=d_mask)
        if NEEDS_DW:
            dw_base = DW_PART_ptr + (pid_bt.to(tl.int64) * D + d_offs) * 4
            tl.store(dw_base + 0, dw0, mask=d_mask)
            tl.store(dw_base + 1, dw1, mask=d_mask)
            tl.store(dw_base + 2, dw2, mask=d_mask)
            tl.store(dw_base + 3, dw3, mask=d_mask)

    @triton.jit
    def _eot_dw_conv1d_bwd_dx_kernel(
        DY_ptr,
        MASK_ptr,
        W_ptr,
        DX_ptr,
        B,
        T,
        D,
        stride_dyb,
        stride_dyt,
        stride_mb,
        stride_mt,
        stride_dxb,
        stride_dxt,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
    ):
        """Gather/adjoint dx kernel: zero atomics, zero fp32 DX buffer, deterministic.

        For each input position s, gathers dy[b, t, d] * valid[b, t, j] * w[d, j]
        where t = s + (K - 1) - j < T (j = 0..K-1), plus dy[b, s, d] when
        ADD_RESIDUAL is enabled.
        """
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_d = tl.program_id(2)
        s_offs = pid_s * BLOCK_T + tl.arange(0, BLOCK_T)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        s_mask = s_offs < T
        d_mask = d_offs < D

        b_i64 = pid_b.to(tl.int64)
        dx_acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)

        for j in tl.static_range(K):
            t_src = s_offs + (K - 1) - j
            t_valid = s_mask & (t_src < T)
            m = tl.load(
                MASK_ptr + b_i64 * stride_mb + t_src.to(tl.int64) * stride_mt,
                mask=t_valid,
                other=0,
            ).to(tl.uint8)
            bit_j = (m >> j) & 1
            valid = ((bit_j == 0) & t_valid).to(tl.float32)
            dy_ptrs = (
                DY_ptr
                + b_i64 * stride_dyb
                + t_src[:, None].to(tl.int64) * stride_dyt
                + d_offs[None, :]
            )
            dy_val = tl.load(dy_ptrs, mask=t_valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            w_j = tl.load(W_ptr + d_offs * K + j, mask=d_mask, other=0.0).to(tl.float32)
            dx_acc += dy_val * valid[:, None] * w_j[None, :]
            if ADD_RESIDUAL and j == K - 1:
                dx_acc += dy_val

        dx_ptrs = (
            DX_ptr
            + b_i64 * stride_dxb
            + s_offs[:, None].to(tl.int64) * stride_dxt
            + d_offs[None, :]
        )
        tl.store(dx_ptrs, dx_acc.to(DX_ptr.dtype.element_ty), mask=s_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _eot_dw_conv1d_bwd_dwdb_kernel(
        DY_ptr,
        X_ptr,
        MASK_ptr,
        DW_PART_ptr,
        DB_PART_ptr,
        B,
        T,
        D,
        NUM_T_BLOCKS,
        TOTAL_BT_BLOCKS,
        NUM_BT_PROGS,
        stride_dyb,
        stride_dyt,
        stride_xb,
        stride_xt,
        stride_mb,
        stride_mt,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        """Deterministic 2-stage partial reduction for dw and db (zero atomics).

        Single pass over `(bt_idx)` reads `dy`, `mask`, and `x` once per block
        for K <= 8 taps instead of looping over `bt_idx` separately per tap and
        for `db`. All tap accumulators are defined with uniform `[BLOCK_D]` fp32
        types before the loop to keep Triton SSA lowering clean.
        """
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        db_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        if (not NEEDS_DW) or (K <= 8):
            dw0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw3 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw4 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw5 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw6 = tl.zeros([BLOCK_D], dtype=tl.float32)
            dw7 = tl.zeros([BLOCK_D], dtype=tl.float32)

            for bt_idx in range(pid_bt, TOTAL_BT_BLOCKS, NUM_BT_PROGS):
                b_idx = (bt_idx // NUM_T_BLOCKS).to(tl.int64)
                t_blk = bt_idx % NUM_T_BLOCKS
                t_offs = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
                t_mask = t_offs < T
                dy_ptrs = (
                    DY_ptr
                    + b_idx * stride_dyb
                    + t_offs[:, None].to(tl.int64) * stride_dyt
                    + d_offs[None, :]
                )
                dy = tl.load(dy_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                if NEEDS_DB:
                    db_acc = db_acc + tl.sum(dy, axis=0)
                if NEEDS_DW:
                    m = tl.load(
                        MASK_ptr + b_idx * stride_mb + t_offs.to(tl.int64) * stride_mt,
                        mask=t_mask,
                        other=0,
                    ).to(tl.uint8)
                    x_base = X_ptr + b_idx * stride_xb + d_offs[None, :]
                    if K >= 1:
                        src_t0 = t_offs - (K - 1)
                        v0 = (((m & 1) == 0) & t_mask).to(tl.float32)
                        x0 = tl.load(
                            x_base + src_t0[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t0 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw0 = dw0 + tl.sum(dy * v0[:, None] * x0, axis=0)
                    if K >= 2:
                        src_t1 = t_offs - (K - 2)
                        v1 = ((((m >> 1) & 1) == 0) & t_mask).to(tl.float32)
                        x1 = tl.load(
                            x_base + src_t1[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t1 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw1 = dw1 + tl.sum(dy * v1[:, None] * x1, axis=0)
                    if K >= 3:
                        src_t2 = t_offs - (K - 3)
                        v2 = ((((m >> 2) & 1) == 0) & t_mask).to(tl.float32)
                        x2 = tl.load(
                            x_base + src_t2[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t2 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw2 = dw2 + tl.sum(dy * v2[:, None] * x2, axis=0)
                    if K >= 4:
                        src_t3 = t_offs - (K - 4)
                        v3 = ((((m >> 3) & 1) == 0) & t_mask).to(tl.float32)
                        x3 = tl.load(
                            x_base + src_t3[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t3 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw3 = dw3 + tl.sum(dy * v3[:, None] * x3, axis=0)
                    if K >= 5:
                        src_t4 = t_offs - (K - 5)
                        v4 = ((((m >> 4) & 1) == 0) & t_mask).to(tl.float32)
                        x4 = tl.load(
                            x_base + src_t4[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t4 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw4 = dw4 + tl.sum(dy * v4[:, None] * x4, axis=0)
                    if K >= 6:
                        src_t5 = t_offs - (K - 6)
                        v5 = ((((m >> 5) & 1) == 0) & t_mask).to(tl.float32)
                        x5 = tl.load(
                            x_base + src_t5[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t5 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw5 = dw5 + tl.sum(dy * v5[:, None] * x5, axis=0)
                    if K >= 7:
                        src_t6 = t_offs - (K - 7)
                        v6 = ((((m >> 6) & 1) == 0) & t_mask).to(tl.float32)
                        x6 = tl.load(
                            x_base + src_t6[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t6 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw6 = dw6 + tl.sum(dy * v6[:, None] * x6, axis=0)
                    if K >= 8:
                        src_t7 = t_offs - (K - 8)
                        v7 = ((((m >> 7) & 1) == 0) & t_mask).to(tl.float32)
                        x7 = tl.load(
                            x_base + src_t7[:, None].to(tl.int64) * stride_xt,
                            mask=((src_t7 >= 0) & t_mask)[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dw7 = dw7 + tl.sum(dy * v7[:, None] * x7, axis=0)

            if NEEDS_DB:
                tl.store(DB_PART_ptr + pid_bt.to(tl.int64) * D + d_offs, db_acc, mask=d_mask)
            if NEEDS_DW:
                dw_base = DW_PART_ptr + (pid_bt.to(tl.int64) * D + d_offs) * K
                if K >= 1:
                    tl.store(dw_base + 0, dw0, mask=d_mask)
                if K >= 2:
                    tl.store(dw_base + 1, dw1, mask=d_mask)
                if K >= 3:
                    tl.store(dw_base + 2, dw2, mask=d_mask)
                if K >= 4:
                    tl.store(dw_base + 3, dw3, mask=d_mask)
                if K >= 5:
                    tl.store(dw_base + 4, dw4, mask=d_mask)
                if K >= 6:
                    tl.store(dw_base + 5, dw5, mask=d_mask)
                if K >= 7:
                    tl.store(dw_base + 6, dw6, mask=d_mask)
                if K >= 8:
                    tl.store(dw_base + 7, dw7, mask=d_mask)
        else:
            if NEEDS_DB:
                for bt_idx in range(pid_bt, TOTAL_BT_BLOCKS, NUM_BT_PROGS):
                    b_idx = (bt_idx // NUM_T_BLOCKS).to(tl.int64)
                    t_blk = bt_idx % NUM_T_BLOCKS
                    t_offs = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
                    t_mask = t_offs < T
                    dy_ptrs = (
                        DY_ptr
                        + b_idx * stride_dyb
                        + t_offs[:, None].to(tl.int64) * stride_dyt
                        + d_offs[None, :]
                    )
                    dy = tl.load(dy_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    db_acc = db_acc + tl.sum(dy, axis=0)
                tl.store(DB_PART_ptr + pid_bt.to(tl.int64) * D + d_offs, db_acc, mask=d_mask)

            for j in tl.static_range(K):
                dw_j = tl.zeros([BLOCK_D], dtype=tl.float32)
                for bt_idx in range(pid_bt, TOTAL_BT_BLOCKS, NUM_BT_PROGS):
                    b_idx = (bt_idx // NUM_T_BLOCKS).to(tl.int64)
                    t_blk = bt_idx % NUM_T_BLOCKS
                    t_offs = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
                    t_mask = t_offs < T
                    m = tl.load(
                        MASK_ptr + b_idx * stride_mb + t_offs.to(tl.int64) * stride_mt,
                        mask=t_mask,
                        other=0,
                    ).to(tl.uint8)
                    bit_j = (m >> j) & 1
                    valid = ((bit_j == 0) & t_mask).to(tl.float32)
                    dy_ptrs = (
                        DY_ptr
                        + b_idx * stride_dyb
                        + t_offs[:, None].to(tl.int64) * stride_dyt
                        + d_offs[None, :]
                    )
                    dy = tl.load(dy_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    src_t = t_offs - (K - 1) + j
                    src_mask = (src_t >= 0) & t_mask
                    x_ptrs = (
                        X_ptr
                        + b_idx * stride_xb
                        + src_t[:, None].to(tl.int64) * stride_xt
                        + d_offs[None, :]
                    )
                    x_val = tl.load(x_ptrs, mask=src_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    dw_j = dw_j + tl.sum(dy * valid[:, None] * x_val, axis=0)
                tl.store(
                    DW_PART_ptr + (pid_bt.to(tl.int64) * D + d_offs) * K + j,
                    dw_j,
                    mask=d_mask,
                )

    @triton.jit
    def _eot_dw_conv1d_decode_kernel(
        X_NEW_ptr,
        X_RESID_ptr,
        STATE_ptr,
        EOT_STATE_ptr,
        EOT_NEW_ptr,
        W_ptr,
        B_ptr,
        OUT_ptr,
        NEW_STATE_ptr,
        NEW_EOT_STATE_ptr,
        D,
        stride_xnb,
        stride_xrb,
        stride_sb,
        stride_sd,
        stride_sk,
        stride_eb,
        stride_ek,
        stride_enb,
        stride_ob,
        stride_nsb,
        stride_nsd,
        stride_nsk,
        stride_neb,
        stride_nek,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_EOT: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
    ):
        """Fused single-launch T=1 cached decode EOT depthwise conv + state shift."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        x_cur_raw = tl.load(X_NEW_ptr + pid_b * stride_xnb + d_offs, mask=d_mask, other=0.0)
        x_cur = x_cur_raw.to(tl.float32)
        bias = tl.load(B_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w_last = tl.load(W_ptr + d_offs * K + (K - 1), mask=d_mask, other=0.0).to(tl.float32)
        acc = bias + x_cur * w_last

        # Write current token into newest state slot (K - 2).
        tl.store(
            NEW_STATE_ptr + pid_b * stride_nsb + d_offs.to(tl.int64) * stride_nsd + (K - 2) * stride_nsk,
            x_cur_raw,
            mask=d_mask,
        )

        blocked = tl.full([], 0, dtype=tl.int32)
        for step in tl.static_range(K - 1):
            j = (K - 2) - step
            if HAS_EOT:
                e_j = tl.load(EOT_STATE_ptr + pid_b * stride_eb + j * stride_ek).to(tl.int32)
                blocked = blocked | (e_j != 0).to(tl.int32)
            s_raw = tl.load(
                STATE_ptr + pid_b * stride_sb + d_offs.to(tl.int64) * stride_sd + j * stride_sk,
                mask=d_mask,
                other=0.0,
            )
            w_j = tl.load(W_ptr + d_offs * K + j, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_EOT:
                acc += tl.where(blocked == 0, s_raw.to(tl.float32) * w_j, 0.0)
            else:
                acc += s_raw.to(tl.float32) * w_j
            if j > 0:
                tl.store(
                    NEW_STATE_ptr + pid_b * stride_nsb + d_offs.to(tl.int64) * stride_nsd + (j - 1) * stride_nsk,
                    s_raw,
                    mask=d_mask,
                )

        if HAS_EOT and pid_d == 0:
            for ej in tl.static_range(K - 2):
                e_next = tl.load(EOT_STATE_ptr + pid_b * stride_eb + (ej + 1) * stride_ek)
                tl.store(NEW_EOT_STATE_ptr + pid_b * stride_neb + ej * stride_nek, e_next)
            e_cur = tl.load(EOT_NEW_ptr + pid_b * stride_enb)
            tl.store(NEW_EOT_STATE_ptr + pid_b * stride_neb + (K - 2) * stride_nek, e_cur)

        conv_out = acc.to(OUT_ptr.dtype.element_ty)
        if ADD_RESIDUAL:
            x_res = tl.load(X_RESID_ptr + pid_b * stride_xrb + d_offs, mask=d_mask, other=0.0)
            out_val = (x_res.to(tl.float32) + conv_out.to(tl.float32)).to(OUT_ptr.dtype.element_ty)
        else:
            out_val = conv_out
        tl.store(OUT_ptr + pid_b * stride_ob + d_offs, out_val, mask=d_mask)


def _select_canon_k4_tile(B: int, T: int, D: int) -> Tuple[int, int, int]:
    """Select (chunk_t, block_d, num_warps) for K=4 halo canon kernels.

    P0-4 fix: replaces the old (CHUNK_T=64, BLOCK_D=128) scalar 2B/thread tiling
    with BLOCK_D=1024 (16B vectorized loads per thread at num_warps=4, single CTA
    covering D=576 and D=768) and CHUNK_T=16..32 for high SM occupancy.
    """
    block_d = 1024
    chunk_t = 16 if (B * T <= 65536) else 32
    num_warps = 4
    return chunk_t, block_d, num_warps


@torch.library.custom_op("looped_engram::eot_dw_conv1d_fwd", mutates_args=())
def _eot_dw_conv1d_fwd_op(
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    add_residual: bool = False,
) -> torch.Tensor:
    B, T, D = x.shape
    k = int(kernel_size)
    same_cuda = (
        x.is_cuda
        and bitmask.device == x.device
        and weight.device == x.device
        and bias.device == x.device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or x.dtype == torch.float64
        or weight.dtype == torch.float64
        or bias.dtype == torch.float64
    ):
        # P2-6: the Triton kernels accumulate/cast in fp32; keep fp64 exact via ref.
        return _eot_dw_conv1d_fwd_ref(x, bitmask, weight, bias, k, add_residual=bool(add_residual))

    x_c = x.contiguous()
    m_c = bitmask.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    out = torch.empty_like(x_c)
    if B > 0 and T > 0 and D > 0:
        if k == 4:
            chunk_t, block_d, num_warps = _select_canon_k4_tile(B, T, D)
            grid = (B, triton.cdiv(T, chunk_t), triton.cdiv(D, block_d))
            _eot_dw_conv1d_k4_halo_fwd_kernel[grid](
                x_c,
                m_c,
                w_c,
                b_c,
                out,
                B,
                T,
                D,
                x_c.stride(0),
                x_c.stride(1),
                m_c.stride(0),
                m_c.stride(1),
                out.stride(0),
                out.stride(1),
                CHUNK_T=chunk_t,
                BLOCK_D=block_d,
                ADD_RESIDUAL=bool(add_residual),
                num_warps=num_warps,
            )
        else:
            block_t, block_d = 32, 128
            grid = (B, triton.cdiv(T, block_t), triton.cdiv(D, block_d))
            _eot_dw_conv1d_fwd_kernel[grid](
                x_c,
                m_c,
                w_c,
                b_c,
                out,
                B,
                T,
                D,
                x_c.stride(0),
                x_c.stride(1),
                m_c.stride(0),
                m_c.stride(1),
                out.stride(0),
                out.stride(1),
                K=k,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                ADD_RESIDUAL=bool(add_residual),
                num_warps=4,
            )
    return out


@_eot_dw_conv1d_fwd_op.register_fake
def _eot_dw_conv1d_fwd_fake(
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    add_residual: bool = False,
) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("looped_engram::eot_dw_conv1d_bwd", mutates_args=())
def _eot_dw_conv1d_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    kernel_size: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = x.shape
    k = int(kernel_size)
    same_cuda = (
        x.is_cuda
        and dy.device == x.device
        and bitmask.device == x.device
        and weight.device == x.device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or x.dtype == torch.float64
        or dy.dtype == torch.float64
        or weight.dtype == torch.float64
    ):
        # P2-6: Triton kernels cast to fp32; route fp64 to the exact reference.
        return _eot_dw_conv1d_bwd_ref(
            dy, x, bitmask, weight, k, needs_dx, needs_dw, needs_db, add_residual=bool(add_residual)
        )

    dy_c = dy.contiguous()
    x_c = x.contiguous()
    m_c = bitmask.contiguous()
    w_c = weight.contiguous()

    # Fused K=4 halo-tile backward: computes dx + dw_part + db_part in ONE kernel launch
    # reading X once and DY once per token (P0-4: BLOCK_D=1024, CHUNK_T=16..32, uncapped SM grid).
    if k == 4 and B > 0 and T > 0 and D > 0 and (needs_dx or needs_dw or needs_db):
        chunk_t, block_d, num_warps = _select_canon_k4_tile(B, T, D)
        num_t_blocks = triton.cdiv(T, chunk_t)
        total_bt = B * num_t_blocks
        num_bt_progs = min(total_bt, max(128, _get_add_rms_max_progs(x.device)))
        dx_buf = torch.empty_like(x_c) if needs_dx else torch.empty((1,), dtype=x.dtype, device=x.device)
        dw_part = (
            torch.empty((num_bt_progs, D, 4), dtype=torch.float32, device=x.device)
            if needs_dw
            else torch.empty((1,), dtype=torch.float32, device=x.device)
        )
        db_part = (
            torch.empty((num_bt_progs, D), dtype=torch.float32, device=x.device)
            if needs_db
            else torch.empty((1,), dtype=torch.float32, device=x.device)
        )
        grid_k4 = (num_bt_progs, triton.cdiv(D, block_d))
        _eot_dw_conv1d_k4_halo_bwd_fused_kernel[grid_k4](
            dy_c,
            x_c,
            m_c,
            w_c,
            dx_buf,
            dw_part,
            db_part,
            B,
            T,
            D,
            num_t_blocks,
            total_bt,
            num_bt_progs,
            dy_c.stride(0),
            dy_c.stride(1),
            x_c.stride(0),
            x_c.stride(1),
            m_c.stride(0),
            m_c.stride(1),
            dx_buf.stride(0) if needs_dx else 0,
            dx_buf.stride(1) if needs_dx else 0,
            CHUNK_T=chunk_t,
            BLOCK_D=block_d,
            ADD_RESIDUAL=bool(add_residual),
            NEEDS_DX=bool(needs_dx),
            NEEDS_DW=bool(needs_dw),
            NEEDS_DB=bool(needs_db),
            num_warps=num_warps,
        )
        dx_out = dx_buf if needs_dx else torch.empty((0,), dtype=x.dtype, device=x.device)
        dw_out = (
            dw_part.sum(dim=0).to(dtype=weight.dtype).contiguous()
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=x.device)
        )
        db_out = (
            db_part.sum(dim=0).to(dtype=weight.dtype).contiguous()
            if needs_db
            else torch.empty((0,), dtype=weight.dtype, device=x.device)
        )
        return dx_out, dw_out, db_out

    if needs_dx:
        dx_out = torch.empty_like(x_c)
        if B > 0 and T > 0 and D > 0:
            block_t, block_d = 64, 128
            grid_dx = (B, triton.cdiv(T, block_t), triton.cdiv(D, block_d))
            _eot_dw_conv1d_bwd_dx_kernel[grid_dx](
                dy_c,
                m_c,
                w_c,
                dx_out,
                B,
                T,
                D,
                dy_c.stride(0),
                dy_c.stride(1),
                m_c.stride(0),
                m_c.stride(1),
                dx_out.stride(0),
                dx_out.stride(1),
                K=k,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                ADD_RESIDUAL=bool(add_residual),
                num_warps=4,
            )
    else:
        dx_out = torch.empty((0,), dtype=x.dtype, device=x.device)

    if needs_dw or needs_db:
        if B > 0 and T > 0 and D > 0:
            block_t, block_d = 64, 128
            num_t_blocks = triton.cdiv(T, block_t)
            total_bt = B * num_t_blocks
            num_bt_progs = min(total_bt, 128)
            dw_part = (
                torch.empty((num_bt_progs, D, k), dtype=torch.float32, device=x.device)
                if needs_dw
                else torch.empty((1,), dtype=torch.float32, device=x.device)
            )
            db_part = (
                torch.empty((num_bt_progs, D), dtype=torch.float32, device=x.device)
                if needs_db
                else torch.empty((1,), dtype=torch.float32, device=x.device)
            )
            grid_dw = (num_bt_progs, triton.cdiv(D, block_d))
            _eot_dw_conv1d_bwd_dwdb_kernel[grid_dw](
                dy_c,
                x_c,
                m_c,
                dw_part,
                db_part,
                B,
                T,
                D,
                num_t_blocks,
                total_bt,
                num_bt_progs,
                dy_c.stride(0),
                dy_c.stride(1),
                x_c.stride(0),
                x_c.stride(1),
                m_c.stride(0),
                m_c.stride(1),
                K=k,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                NEEDS_DW=needs_dw,
                NEEDS_DB=needs_db,
                num_warps=4,
            )
            dw_out = dw_part.sum(dim=0).to(dtype=weight.dtype).contiguous() if needs_dw else torch.empty((0,), dtype=weight.dtype, device=x.device)
            db_out = db_part.sum(dim=0).to(dtype=weight.dtype).contiguous() if needs_db else torch.empty((0,), dtype=weight.dtype, device=x.device)
        else:
            dw_out = torch.zeros((D, k), dtype=weight.dtype, device=x.device) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=x.device)
            db_out = torch.zeros((D,), dtype=weight.dtype, device=x.device) if needs_db else torch.empty((0,), dtype=weight.dtype, device=x.device)
    else:
        dw_out = torch.empty((0,), dtype=weight.dtype, device=x.device)
        db_out = torch.empty((0,), dtype=weight.dtype, device=x.device)

    return dx_out, dw_out, db_out


@_eot_dw_conv1d_bwd_op.register_fake
def _eot_dw_conv1d_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    kernel_size: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    k = int(kernel_size)
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if needs_dx
        else torch.empty((0,), dtype=x.dtype, device=x.device),
        torch.empty((D, k), dtype=weight.dtype, device=weight.device)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
        torch.empty((D,), dtype=weight.dtype, device=weight.device)
        if needs_db
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
    )


def _eot_dw_conv1d_setup_context(ctx, inputs, output):
    x, bitmask, weight, bias, kernel_size, add_residual = inputs
    ctx.save_for_backward(x, bitmask, weight)
    ctx.kernel_size = int(kernel_size)
    ctx.add_residual = bool(add_residual)


def _eot_dw_conv1d_backward(ctx, dy):
    x, bitmask, weight = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = bool(ctx.needs_input_grad[3])
    if dy is None or not (needs_dx or needs_dw or needs_db):
        return None, None, None, None, None, None
    dx, dw, db = _eot_dw_conv1d_bwd_op(
        dy, x, bitmask, weight, ctx.kernel_size, needs_dx, needs_dw, needs_db, ctx.add_residual
    )
    return (
        dx if needs_dx else None,
        None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
    )


_eot_dw_conv1d_fwd_op.register_autograd(
    _eot_dw_conv1d_backward, setup_context=_eot_dw_conv1d_setup_context
)


def fused_eot_dw_conv1d(
    x: torch.Tensor,
    bitmask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    add_residual: bool = False,
) -> torch.Tensor:
    """Fused EOT-masked causal depthwise Conv1D on (B, T, D) input.

    `bitmask` is the [B, T] uint8 tap-valid mask from `build_eot_tap_bitmask`;
    bit j set => tap j (x[b, t-(K-1)+j], j=0 oldest) is zeroed for that output position.
    `weight` is (D, K), `bias` is (D,). Returns (B, T, D).
    When `add_residual=True`, fuses `x + conv(x)` (matching round-conv-then-add semantics
    and adding `+ dy` in backward).
    Registered as a `torch.library.custom_op` for clean torch.compile tracing.
    """
    return _eot_dw_conv1d_fwd_op(x, bitmask, weight, bias, int(kernel_size), bool(add_residual))


def fused_eot_dw_conv1d_decode(
    x_new: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernel_size: int,
    *,
    eot_state: Optional[torch.Tensor] = None,
    eot_new: Optional[torch.Tensor] = None,
    x_residual: Optional[torch.Tensor] = None,
    add_residual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Single-kernel T=1 cached decode depthwise Conv1D with optional EOT boundary reset.

    Replaces the multi-kernel cat + cumsum + masked tap loop + state slice chain on every
    autoregressive decode step. Falls back to `_eot_dw_conv1d_decode_ref` on CPU or when
    Triton is unavailable.
    """
    B, T, D = x_new.shape
    k = int(kernel_size)
    if T != 1 or k < 2:
        raise ValueError(f"fused_eot_dw_conv1d_decode requires T==1 and K>=2, got T={T}, K={k}")
    # P2-33: EOT masking only needs `eot_state`; `eot_new` is optional (when absent,
    # new_eot_state is returned as None, matching `_eot_dw_conv1d_decode_ref`).
    has_eot = eot_state is not None
    has_eot_new = eot_new is not None
    resid_t = x_residual if x_residual is not None else x_new
    same_cuda = (
        x_new.is_cuda
        and state.device == x_new.device
        and weight.device == x_new.device
        and bias.device == x_new.device
        and resid_t.device == x_new.device
        and ((not has_eot) or (eot_state.device == x_new.device))
        and ((not has_eot_new) or (eot_new.device == x_new.device))
    )
    if (not HAS_TRITON) or (not same_cuda):
        out, new_state, new_eot = _eot_dw_conv1d_decode_ref(
            x_new, state, eot_state, eot_new,
            weight, bias, k, add_residual=False,
        )
        if add_residual:
            out = (resid_t + out).contiguous()
        return out, new_state, new_eot

    x_c = x_new.contiguous()
    xr_c = resid_t.contiguous()
    s_c = state.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    out = torch.empty((B, 1, D), dtype=x_c.dtype, device=x_c.device)
    new_state = torch.empty((B, D, k - 1), dtype=s_c.dtype, device=s_c.device)
    if has_eot:
        es_c = eot_state.to(dtype=torch.uint8).contiguous()
        en_c = (
            eot_new.to(dtype=torch.uint8).contiguous()
            if has_eot_new
            else torch.zeros((B, 1), dtype=torch.uint8, device=x_c.device)
        )
        new_eot_u8 = torch.empty((B, k - 1), dtype=torch.uint8, device=x_c.device)
    else:
        es_c = x_c
        en_c = x_c
        new_eot_u8 = x_c

    if B > 0 and D > 0:
        block_d = 128
        grid = (B, triton.cdiv(D, block_d))
        _eot_dw_conv1d_decode_kernel[grid](
            x_c,
            xr_c,
            s_c,
            es_c,
            en_c,
            w_c,
            b_c,
            out,
            new_state,
            new_eot_u8,
            D,
            x_c.stride(0),
            xr_c.stride(0),
            s_c.stride(0),
            s_c.stride(1),
            s_c.stride(2),
            es_c.stride(0) if has_eot else 0,
            es_c.stride(1) if has_eot else 0,
            en_c.stride(0) if has_eot else 0,
            out.stride(0),
            new_state.stride(0),
            new_state.stride(1),
            new_state.stride(2),
            new_eot_u8.stride(0) if has_eot else 0,
            new_eot_u8.stride(1) if has_eot else 0,
            K=k,
            BLOCK_D=block_d,
            HAS_EOT=has_eot,
            ADD_RESIDUAL=bool(add_residual),
            num_warps=4,
        )
    if has_eot and B > 0 and D == 0:
        # P2-33: kernel launch is skipped when D == 0; still populate new_eot_u8.
        new_eot_u8 = torch.cat((es_c[:, 1:], en_c), dim=1).contiguous()
    new_eot_state = (
        new_eot_u8.to(dtype=torch.bool)
        if (has_eot and has_eot_new)
        else None
    )
    return out, new_state, new_eot_state


# ---------------------------------------------------------------------------
# Pass 2B: Fused Engram v4 hash + gather + Count-Sketch sign (single Triton kernel)
# ---------------------------------------------------------------------------

def _splitmix64_mix_ref(x: torch.Tensor) -> torch.Tensor:
    """Vectorized SplitMix64 finalizer on signed int64 tensors (CPU/CUDA reference).

    Bit-exact with `engram._splitmix64_mix_int64`.
    """
    z = (x ^ (x >> 30)) * (-4658895280553007687)  # 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * (-7723592293110705685)  # 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return z


def engram_v4_hash_indices_ref(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference (eager) Engram v4 hash -> (indices, signs).

    Bit-exact with `EngramTableV4.forward`'s hash path. Returns int64 indices of
    shape (B, T, H) and optional float signs of shape (B, T, H) (None when
    `use_count_sketch=False`).
    """
    h_raw = (
        (c2.unsqueeze(-1) * m_c2)
        ^ (c1.unsqueeze(-1) * m_c1)
        ^ (c0.unsqueeze(-1) * m_c0)
    )
    h_mixed = _splitmix64_mix_ref(h_raw)
    h_pos = h_mixed & 0x7FFFFFFFFFFFFFFF
    indices = torch.remainder(h_pos, primes) + offsets
    signs = None
    if use_count_sketch:
        h_sign = _splitmix64_mix_ref(h_mixed ^ 0x517CC1B727220A95)
        signs = (1 - 2 * ((h_sign >> 62) & 1)).to(dtype=torch.float32)
    return indices, signs


if HAS_TRITON:

    @triton.jit
    def _splitmix64_mix_triton(z):
        z = (z ^ (z >> 30)) * (-4658895280553007687)
        z = (z ^ (z >> 27)) * (-7723592293110705685)
        z = z ^ (z >> 31)
        return z

    @triton.jit
    def _engram_v4_hash_indices_kernel(
        C0_ptr,
        C1_ptr,
        C2_ptr,
        MC0_ptr,
        MC1_ptr,
        MC2_ptr,
        PRIMES_ptr,
        OFFSETS_ptr,
        IDX_ptr,
        SIGN_ptr,
        N_TOKENS,
        H: tl.constexpr,
        USE_SIGN: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Hash-only kernel: writes (indices [N,H] int64, signs [N,H] fp32).

        Split out from the old fused hash+gather kernel so the gather itself can run
        as a differentiable `F.embedding` (P0-3 fix: the old fused kernel wrote the
        output with a raw `tl.store`, severing all gradients to `table_weight`).
        Integer indices and +/-1 signs carry no gradient, so this op needs no
        autograd formula; the embedding backward scatter-adds into `table_weight`.
        """
        pid = tl.program_id(0)
        h = tl.program_id(1)
        t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < N_TOKENS

        c0 = tl.load(C0_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        c1 = tl.load(C1_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        c2 = tl.load(C2_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        m_c0 = tl.load(MC0_ptr + h).to(tl.int64)
        m_c1 = tl.load(MC1_ptr + h).to(tl.int64)
        m_c2 = tl.load(MC2_ptr + h).to(tl.int64)

        h_raw = (c2 * m_c2) ^ (c1 * m_c1) ^ (c0 * m_c0)
        h_mixed = _splitmix64_mix_triton(h_raw)
        h_pos = h_mixed & 0x7FFFFFFFFFFFFFFF
        prime = tl.load(PRIMES_ptr + h).to(tl.int64)
        offset = tl.load(OFFSETS_ptr + h).to(tl.int64)
        idx = (h_pos % prime) + offset

        sign = 1.0
        if USE_SIGN:
            h_sign = _splitmix64_mix_triton(h_mixed ^ 0x517CC1B727220A95)
            sign_bit = (h_sign >> 62) & 1
            sign = 1.0 - 2.0 * sign_bit.to(tl.float32)

        tl.store(
            IDX_ptr + t_offs.to(tl.int64) * H + h,
            idx,
            mask=t_mask,
        )
        if USE_SIGN:
            tl.store(
                SIGN_ptr + t_offs.to(tl.int64) * H + h,
                sign,
                mask=t_mask,
            )

    @triton.jit
    def _engram_v4_canon_hash_indices_kernel(
        IDS_ptr,
        CANON_ptr,
        PREV_ptr,
        VM_ptr,
        MC0_ptr,
        MC1_ptr,
        MC2_ptr,
        PRIMES_ptr,
        OFFSETS_ptr,
        IDX_ptr,
        SIGN_ptr,
        B,
        T,
        N_TOKENS,
        EOT_ID,
        EOT_ID2,
        H: tl.constexpr,
        USE_SIGN: tl.constexpr,
        HAS_PREV: tl.constexpr,
        HAS_VM: tl.constexpr,
        HAS_EOT: tl.constexpr,
        HAS_EOT2: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Fused canon_table gather + causal shifts (c0, c1, c2) + valid_mask + dual-EOT reset
        + SplitMix64 hash + Count-Sketch sign. Keeps F.embedding gather separate so
        embedding gradients and sparse AdamW stay exact.
        """
        pid = tl.program_id(0)
        h = tl.program_id(1)
        n_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        n_mask = n_offs < N_TOKENS
        b_idx = (n_offs // T).to(tl.int64)
        t_idx = n_offs % T
        row_base = b_idx * T

        # Current token t
        tok0 = tl.load(IDS_ptr + n_offs.to(tl.int64), mask=n_mask, other=0).to(tl.int64)
        if HAS_VM:
            vm0 = tl.load(VM_ptr + n_offs.to(tl.int64), mask=n_mask, other=0) != 0
        else:
            vm0 = n_mask
        c0_raw = tl.load(CANON_ptr + tok0, mask=n_mask & vm0, other=0).to(tl.int64)
        c0 = tl.where(vm0, c0_raw, 0)

        # Previous token t - 1
        has_t1 = n_mask & (t_idx >= 1)
        idx1 = row_base + (t_idx - 1).to(tl.int64)
        tok1 = tl.load(IDS_ptr + idx1, mask=has_t1, other=0).to(tl.int64)
        if HAS_VM:
            vm1 = tl.load(VM_ptr + idx1, mask=has_t1, other=0) != 0
        else:
            vm1 = has_t1
        if HAS_EOT:
            eot1_match = tok1 == EOT_ID
            if HAS_EOT2:
                eot1_match = eot1_match | (tok1 == EOT_ID2)
            eot1 = has_t1 & vm1 & eot1_match
        else:
            eot1 = tl.zeros([BLOCK_T], dtype=tl.int1)
        c1_from_cur = tl.load(CANON_ptr + tok1, mask=has_t1 & vm1 & (~eot1), other=0).to(tl.int64)
        if HAS_PREV:
            p1 = tl.load(PREV_ptr + b_idx * 2 + 1, mask=n_mask & (t_idx == 0), other=0).to(tl.int64)
            c1 = tl.where(t_idx >= 1, c1_from_cur, p1)
        else:
            c1 = c1_from_cur

        # Previous token t - 2
        has_t2 = n_mask & (t_idx >= 2)
        idx2 = row_base + (t_idx - 2).to(tl.int64)
        tok2 = tl.load(IDS_ptr + idx2, mask=has_t2, other=0).to(tl.int64)
        if HAS_VM:
            vm2 = tl.load(VM_ptr + idx2, mask=has_t2, other=0) != 0
        else:
            vm2 = has_t2
        if HAS_EOT:
            eot2_match = tok2 == EOT_ID
            if HAS_EOT2:
                eot2_match = eot2_match | (tok2 == EOT_ID2)
            eot2 = has_t2 & vm2 & eot2_match
        else:
            eot2 = tl.zeros([BLOCK_T], dtype=tl.int1)
        c2_from_cur = tl.load(
            CANON_ptr + tok2, mask=has_t2 & vm2 & (~eot1) & (~eot2), other=0
        ).to(tl.int64)
        if HAS_PREV:
            p0 = tl.load(PREV_ptr + b_idx * 2 + 0, mask=n_mask & (t_idx == 0), other=0).to(tl.int64)
            p1_t1 = tl.load(PREV_ptr + b_idx * 2 + 1, mask=n_mask & (t_idx == 1), other=0).to(tl.int64)
            p1_t1_masked = tl.where(eot1, 0, p1_t1)
            c2 = tl.where(t_idx >= 2, c2_from_cur, tl.where(t_idx == 1, p1_t1_masked, p0))
        else:
            c2 = c2_from_cur
        # B7 fix: clear c2 whenever c1 == 0 (EOT or pad barrier, incl. across chunks)
        # so 3-grams never bridge an EOT/pad boundary.
        c2 = tl.where(c1 == 0, 0, c2)

        m_c0 = tl.load(MC0_ptr + h).to(tl.int64)
        m_c1 = tl.load(MC1_ptr + h).to(tl.int64)
        m_c2 = tl.load(MC2_ptr + h).to(tl.int64)

        h_raw = (c2 * m_c2) ^ (c1 * m_c1) ^ (c0 * m_c0)
        h_mixed = _splitmix64_mix_triton(h_raw)
        h_pos = h_mixed & 0x7FFFFFFFFFFFFFFF
        prime = tl.load(PRIMES_ptr + h).to(tl.int64)
        offset = tl.load(OFFSETS_ptr + h).to(tl.int64)
        idx = (h_pos % prime) + offset

        tl.store(IDX_ptr + n_offs.to(tl.int64) * H + h, idx, mask=n_mask)
        if USE_SIGN:
            h_sign = _splitmix64_mix_triton(h_mixed ^ 0x517CC1B727220A95)
            sign_bit = (h_sign >> 62) & 1
            sign = 1.0 - 2.0 * sign_bit.to(tl.float32)
            tl.store(SIGN_ptr + n_offs.to(tl.int64) * H + h, sign, mask=n_mask)


@torch.library.custom_op("looped_engram::engram_v4_hash_indices", mutates_args=())
def _engram_v4_hash_indices_op(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triton hash -> (indices [B,T,H] int64, signs [B,T,H] fp32).

    Registered as a custom_op so `torch.compile` traces it with zero graph breaks.
    The outputs are integer indices and +/-1 signs: neither carries gradient, so no
    autograd formula is registered (P0-3). The differentiable gather happens outside
    this op via `F.embedding(indices, table_weight) * signs`.
    """
    B, T = c0.shape
    H = int(n_heads)
    device = c0.device
    # P1-C: check the devices of ALL tensor inputs, not just c0 (mixed-device
    # inputs would launch the kernel with host pointers and crash on CUDA).
    same_device = (
        c1.device == device
        and c2.device == device
        and m_c0.device == device
        and m_c1.device == device
        and m_c2.device == device
        and primes.device == device
        and offsets.device == device
    )
    use_triton = (
        HAS_TRITON
        and c0.is_cuda
        and same_device
        and c0.dtype == torch.int64
    )
    if not use_triton:
        indices, signs = engram_v4_hash_indices_ref(
            c0, c1, c2, m_c0, m_c1, m_c2, primes, offsets, use_count_sketch
        )
        if signs is None:
            signs = torch.ones((B, T, H), dtype=torch.float32, device=device)
        return indices, signs

    N = B * T
    indices = torch.empty((N, H), dtype=torch.int64, device=device)
    # P0-B: when use_count_sketch=False the kernel skips the SIGN_ptr stores, so
    # torch.empty would return uninitialized VRAM that fused_engram_v4_hash_gather
    # then multiplies into the embeddings. Return exact ones instead (the gather
    # also skips the multiply, but the op must never hand out uninitialized memory).
    signs = (
        torch.empty((N, H), dtype=torch.float32, device=device)
        if use_count_sketch
        else torch.ones((N, H), dtype=torch.float32, device=device)
    )
    if N == 0:
        return indices.view(B, T, H), signs.view(B, T, H)
    BLOCK_T = 64
    grid = (triton.cdiv(N, BLOCK_T), H)
    _engram_v4_hash_indices_kernel[grid](
        c0.contiguous().view(-1),
        c1.contiguous().view(-1),
        c2.contiguous().view(-1),
        m_c0.contiguous(),
        m_c1.contiguous(),
        m_c2.contiguous(),
        primes.contiguous(),
        offsets.contiguous(),
        indices,
        signs,
        N,
        H=H,
        USE_SIGN=bool(use_count_sketch),
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )
    return indices.view(B, T, H), signs.view(B, T, H)


@_engram_v4_hash_indices_op.register_fake
def _engram_v4_hash_indices_fake(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = c0.shape
    H = int(n_heads)
    return (
        torch.empty((B, T, H), dtype=torch.int64, device=c0.device),
        torch.empty((B, T, H), dtype=torch.float32, device=c0.device),
    )


def fused_engram_v4_hash_gather(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    table_weight: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
    d_head: int,
) -> torch.Tensor:
    """Fused Engram v4 SplitMix64 hash + table gather + Count-Sketch sign.

    P0-3 fix: the hash (indices + signs) is computed by the `engram_v4_hash_indices`
    custom_op (integer/sign outputs carry no gradient), then the gather runs as a
    differentiable `F.embedding(indices, table_weight) * signs`. The old code wrote
    the gathered output with a raw `tl.store` inside one fused kernel, which severed
    all gradients to `table_weight` on CUDA. The embedding backward scatter-adds
    exact gradients into `table_weight`, and the whole path is torch.compile-clean.

    `c0`, `c1`, `c2` are (B, T) int64 canonical token IDs (causally shifted);
    `m_c0/m_c1/m_c2`, `primes`, `offsets` are (H,) int64 buffers;
    `table_weight` is (total_hash_rows, d_head).
    """
    B, T = c0.shape
    H = int(n_heads)
    D = int(d_head)

    indices, signs = _engram_v4_hash_indices_op(
        c0, c1, c2, m_c0, m_c1, m_c2, primes, offsets,
        bool(use_count_sketch), H,
    )
    gathered = F.embedding(indices.reshape(-1), table_weight)
    # P0-B: skip the sign multiply entirely when count-sketch is off (the signs
    # buffer is exact ones in that case, so this is numerically identical and
    # avoids reading a buffer the kernel never wrote).
    if use_count_sketch:
        gathered = gathered * signs.reshape(-1, 1).to(dtype=gathered.dtype)
    return gathered.view(B, T, H * D)


def engram_v4_canon_hash_indices_ref(
    input_ids: torch.Tensor,
    canon_table: torch.Tensor,
    prev_canon: Optional[torch.Tensor],
    valid_mask: Optional[torch.Tensor],
    eot_token_id: Optional[int],
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
    eot_token_id_2: Optional[int] = None,
    extra_eot_token_ids: Optional[Tuple[int, ...]] = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference (eager) Engram v4 canon gather + causal shifts + EOT reset + valid mask + hash."""
    c0 = canon_table[input_ids]
    B, T = c0.shape
    vm: Optional[torch.Tensor] = None
    if valid_mask is not None:
        vm = valid_mask.to(device=c0.device, dtype=torch.bool)
        c0 = c0.masked_fill(~vm, 0)

    if prev_canon is not None and prev_canon.shape[1] > 0:
        if prev_canon.shape[1] < 2:
            prev_2 = F.pad(prev_canon, (2 - prev_canon.shape[1], 0), value=0)
        else:
            prev_2 = prev_canon[:, -2:]
        c_ext = torch.cat([prev_2, c0], dim=1)
        c1 = c_ext[:, 1 : 1 + T]
        c2 = c_ext[:, 0:T]
    else:
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]

    eot_list: list[int] = []
    if eot_token_id is not None and int(eot_token_id) >= 0:
        eot_list.append(int(eot_token_id))
    if eot_token_id_2 is not None and int(eot_token_id_2) >= 0:
        eot_list.append(int(eot_token_id_2))
    if extra_eot_token_ids:
        for tid in extra_eot_token_ids:
            if int(tid) >= 0 and int(tid) not in eot_list:
                eot_list.append(int(tid))

    if eot_list:
        is_eot = input_ids.eq(eot_list[0])
        for tid in eot_list[1:]:
            is_eot = is_eot | input_ids.eq(tid)
        if vm is not None:
            is_eot = is_eot & vm
        eot_m1 = F.pad(is_eot[:, :-1], (1, 0), value=False)[:, :T]
        eot_m2 = F.pad(is_eot[:, :-2], (2, 0), value=False)[:, :T]
        c1 = c1.masked_fill(eot_m1, 0)
        c2 = c2.masked_fill(eot_m1 | eot_m2 | c1.eq(0), 0)
    else:
        c2 = c2.masked_fill(c1.eq(0), 0)

    return engram_v4_hash_indices_ref(
        c0, c1, c2, m_c0, m_c1, m_c2, primes, offsets, use_count_sketch
    )


@torch.library.custom_op("looped_engram::engram_v4_canon_hash_indices", mutates_args=())
def _engram_v4_canon_hash_indices_op(
    input_ids: torch.Tensor,
    canon_table: torch.Tensor,
    prev_canon: torch.Tensor,
    valid_mask: torch.Tensor,
    has_prev_canon: bool,
    has_valid_mask: bool,
    eot_token_id: int,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
    eot_token_id_2: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Engram v4 canon gather + causal shifts + valid_mask + dual-EOT reset + SplitMix64 hash.

    Returns `(indices [B, T, H] int64, signs [B, T, H] fp32)`. Keeps `F.embedding`
    outside the custom_op so gradients and sparse AdamW remain exact.
    """
    B, T = input_ids.shape
    H = int(n_heads)
    device = input_ids.device
    has_eot = int(eot_token_id) >= 0
    has_eot2 = has_eot and (int(eot_token_id_2) >= 0)

    same_device = (
        canon_table.device == device
        and m_c0.device == device
        and m_c1.device == device
        and m_c2.device == device
        and primes.device == device
        and offsets.device == device
        and ((not has_prev_canon) or prev_canon.device == device)
        and ((not has_valid_mask) or valid_mask.device == device)
    )
    use_triton = (
        HAS_TRITON
        and input_ids.is_cuda
        and same_device
        and canon_table.dtype == torch.int64
    )
    if not use_triton:
        indices, signs = engram_v4_canon_hash_indices_ref(
            input_ids,
            canon_table,
            prev_canon if has_prev_canon else None,
            valid_mask if has_valid_mask else None,
            int(eot_token_id) if has_eot else None,
            m_c0,
            m_c1,
            m_c2,
            primes,
            offsets,
            bool(use_count_sketch),
            eot_token_id_2=int(eot_token_id_2) if has_eot2 else None,
        )
        if signs is None:
            signs = torch.ones((B, T, H), dtype=torch.float32, device=device)
        return indices, signs

    N = B * T
    indices = torch.empty((N, H), dtype=torch.int64, device=device)
    signs = (
        torch.empty((N, H), dtype=torch.float32, device=device)
        if use_count_sketch
        else torch.ones((N, H), dtype=torch.float32, device=device)
    )
    if N == 0:
        return indices.view(B, T, H), signs.view(B, T, H)

    ids_c = input_ids.contiguous().view(-1)
    canon_c = canon_table.contiguous()
    if has_prev_canon:
        if prev_canon.shape[1] < 2:
            prev_c = F.pad(prev_canon, (2 - prev_canon.shape[1], 0), value=0).to(torch.int64).contiguous()
        else:
            prev_c = prev_canon[:, -2:].to(torch.int64).contiguous()
    else:
        prev_c = canon_c
    if has_valid_mask:
        vm_c = valid_mask.to(dtype=torch.uint8).contiguous().view(-1)
    else:
        vm_c = ids_c

    BLOCK_T = 64
    grid = (triton.cdiv(N, BLOCK_T), H)
    _engram_v4_canon_hash_indices_kernel[grid](
        ids_c,
        canon_c,
        prev_c,
        vm_c,
        m_c0.contiguous(),
        m_c1.contiguous(),
        m_c2.contiguous(),
        primes.contiguous(),
        offsets.contiguous(),
        indices,
        signs,
        B,
        T,
        N,
        int(eot_token_id),
        int(eot_token_id_2),
        H=H,
        USE_SIGN=bool(use_count_sketch),
        HAS_PREV=bool(has_prev_canon),
        HAS_VM=bool(has_valid_mask),
        HAS_EOT=bool(has_eot),
        HAS_EOT2=bool(has_eot2),
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )
    return indices.view(B, T, H), signs.view(B, T, H)


@_engram_v4_canon_hash_indices_op.register_fake
def _engram_v4_canon_hash_indices_fake(
    input_ids: torch.Tensor,
    canon_table: torch.Tensor,
    prev_canon: torch.Tensor,
    valid_mask: torch.Tensor,
    has_prev_canon: bool,
    has_valid_mask: bool,
    eot_token_id: int,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
    eot_token_id_2: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = input_ids.shape
    H = int(n_heads)
    return (
        torch.empty((B, T, H), dtype=torch.int64, device=input_ids.device),
        torch.empty((B, T, H), dtype=torch.float32, device=input_ids.device),
    )


def fused_engram_v4_canon_hash_gather(
    input_ids: torch.Tensor,
    canon_table: torch.Tensor,
    m_c0: torch.Tensor,
    m_c1: torch.Tensor,
    m_c2: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    table_weight: torch.Tensor,
    use_count_sketch: bool,
    n_heads: int,
    d_head: int,
    *,
    prev_canon: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    eot_token_id: Optional[int] = None,
    eot_token_ids: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Fused Engram v4 canon gather + causal shifts + EOT reset (single or dual-set)
    + valid mask + SplitMix64 hash, followed by separate differentiable `F.embedding`.
    """
    B, T = input_ids.shape
    H = int(n_heads)
    D = int(d_head)
    has_prev = prev_canon is not None and prev_canon.shape[1] > 0
    has_vm = valid_mask is not None
    prev_arg = prev_canon if has_prev else torch.empty((0, 2), dtype=torch.int64, device=input_ids.device)
    vm_arg = valid_mask if has_vm else torch.empty((0,), dtype=torch.bool, device=input_ids.device)

    resolved: list[int] = []
    if eot_token_ids:
        for tid in eot_token_ids:
            if int(tid) >= 0 and int(tid) not in resolved:
                resolved.append(int(tid))
    elif eot_token_id is not None and int(eot_token_id) >= 0:
        resolved.append(int(eot_token_id))

    if len(resolved) <= 2:
        eot_arg1 = resolved[0] if len(resolved) >= 1 else -1
        eot_arg2 = resolved[1] if len(resolved) >= 2 else -1
        indices, signs = _engram_v4_canon_hash_indices_op(
            input_ids,
            canon_table,
            prev_arg,
            vm_arg,
            bool(has_prev),
            bool(has_vm),
            eot_arg1,
            m_c0,
            m_c1,
            m_c2,
            primes,
            offsets,
            bool(use_count_sketch),
            H,
            eot_arg2,
        )
    else:
        indices, signs_opt = engram_v4_canon_hash_indices_ref(
            input_ids,
            canon_table,
            prev_canon if has_prev else None,
            valid_mask if has_vm else None,
            resolved[0],
            m_c0,
            m_c1,
            m_c2,
            primes,
            offsets,
            bool(use_count_sketch),
            eot_token_id_2=resolved[1],
            extra_eot_token_ids=tuple(resolved[2:]),
        )
        signs = (
            signs_opt
            if signs_opt is not None
            else torch.ones((B, T, H), dtype=torch.float32, device=input_ids.device)
        )
    gathered = F.embedding(indices.reshape(-1), table_weight)
    if use_count_sketch:
        gathered = gathered * signs.reshape(-1, 1).to(dtype=gathered.dtype)
    return gathered.view(B, T, H * D)


# ---------------------------------------------------------------------------
# Pass 2B: Fused Engram PLE residual (sigmoid(gate_proj(h_n)) * v * gamma)
# ---------------------------------------------------------------------------

def ple_residual_ref(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None,
    gamma: float,
) -> torch.Tensor:
    """Reference PLE residual: gamma * sigmoid(h_n @ W_g^T + b_g) * v.

    Handles mixed dtypes (e.g. bf16 activations under autocast with fp32 weights)
    by computing in fp32 and casting back, matching the triton kernel's behavior.
    For fp32/fp64 inputs, computes in the input dtype to preserve gradcheck precision.
    """
    out_dtype = h_n.dtype
    # Only upcast to fp32 when inputs are lower precision (bf16/fp16).
    # fp32/fp64 inputs keep their dtype for gradcheck compatibility.
    if h_n.dtype in (torch.float16, torch.bfloat16) or gate_weight.dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
        mm_dtype = h_n.dtype
        w_mm = gate_weight if gate_weight.dtype == mm_dtype else gate_weight.to(mm_dtype)
        h_c = h_n.to(compute_dtype)
        w_c = w_mm.to(compute_dtype)
        b_c = gate_bias.to(compute_dtype) if gate_bias is not None else None
        v_c = v.to(compute_dtype)
    else:
        # Same-dtype or fp32/fp64: compute directly, but ensure dtype consistency.
        compute_dtype = h_n.dtype
        h_c = h_n
        w_c = gate_weight.to(compute_dtype) if gate_weight.dtype != compute_dtype else gate_weight
        b_c = gate_bias.to(compute_dtype) if gate_bias is not None and gate_bias.dtype != compute_dtype else gate_bias
        v_c = v.to(compute_dtype) if v.dtype != compute_dtype else v
    gate = torch.sigmoid(F.linear(h_c, w_c, b_c))
    out = gate * v_c
    if gamma != 1.0:
        out = out * gamma
    return out.to(out_dtype) if out.dtype != out_dtype else out


if HAS_TRITON:

    @triton.jit
    def cutlass_ple_residual_kernel(
        HN_ptr,
        V_ptr,
        GW_ptr,
        GB_ptr,
        OUT_ptr,
        N,
        DIM,
        gamma,
        HAS_BIAS: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Grid order (cdiv(DIM, BLOCK_D), cdiv(N, BLOCK_N)) keeps h_n tiles L2-hot
        # across the D blocks when launching over large N.
        pid_d = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_mask = n_offs < N
        d_mask = d_offs < DIM

        k_offs = tl.arange(0, BLOCK_D)
        acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        for k_start in range(0, DIM, BLOCK_D):
            k_idx = k_start + k_offs
            k_mask = k_idx < DIM
            hn_block = tl.load(
                HN_ptr + n_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_block = tl.load(
                GW_ptr + d_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=d_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                acc = tl.dot(
                    hn_block.to(tl.float32),
                    tl.trans(w_block.to(tl.float32)),
                    acc=acc,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                acc = tl.dot(hn_block, tl.trans(w_block), acc=acc, out_dtype=tl.float32)
        if HAS_BIAS:
            bias = tl.load(GB_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            acc += bias[None, :]
        gate = tl.sigmoid(acc)

        v_block = tl.load(
            V_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        out = gate * v_block * gamma
        tl.store(
            OUT_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            out.to(OUT_ptr.dtype.element_ty),
            mask=n_mask[:, None] & d_mask[None, :],
        )

    _ple_residual_kernel = cutlass_ple_residual_kernel

    @triton.jit
    def _ple_residual_bwd_prologue_kernel(
        DY_ptr,
        HN_ptr,
        V_ptr,
        GW_ptr,
        GB_ptr,
        DV_ptr,
        DA_ptr,
        N,
        DIM,
        gamma,
        HAS_BIAS: tl.constexpr,
        USE_IEEE: tl.constexpr,
        NEEDS_DV: tl.constexpr,
        NEEDS_DA: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused PLE backward prologue: recompute s = sigmoid(h_n @ W^T + b) in registers,
        emit native dv = (dy * gamma * s) and fp32 da = dy * gamma * v * s * (1 - s).
        """
        pid_d = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_mask = n_offs < N
        d_mask = d_offs < DIM
        mask_2d = n_mask[:, None] & d_mask[None, :]

        k_offs = tl.arange(0, BLOCK_D)
        acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        for k_start in range(0, DIM, BLOCK_D):
            k_idx = k_start + k_offs
            k_mask = k_idx < DIM
            hn_block = tl.load(
                HN_ptr + n_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_block = tl.load(
                GW_ptr + d_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=d_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                acc = tl.dot(
                    hn_block.to(tl.float32),
                    tl.trans(w_block.to(tl.float32)),
                    acc=acc,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                acc = tl.dot(hn_block, tl.trans(w_block), acc=acc, out_dtype=tl.float32)
        if HAS_BIAS:
            bias = tl.load(GB_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            acc += bias[None, :]
        s = tl.sigmoid(acc)

        dy = tl.load(
            DY_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        g = dy * gamma

        if NEEDS_DV:
            dv = g * s
            tl.store(
                DV_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
                dv.to(DV_ptr.dtype.element_ty),
                mask=mask_2d,
            )
        if NEEDS_DA:
            v_val = tl.load(
                V_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            da = g * v_val * s * (1.0 - s)
            tl.store(
                DA_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
                da.to(DA_ptr.dtype.element_ty),
                mask=mask_2d,
            )

    @triton.jit
    def cutlass_ple_residual_save_gate_kernel(
        HN_ptr,
        V_ptr,
        GW_ptr,
        GB_ptr,
        OUT_ptr,
        S_ptr,
        N,
        DIM,
        gamma,
        HAS_BIAS: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused PLE residual forward that also stores s = sigmoid(h_n @ W^T + b) in
        native activation dtype (e.g. BF16) to skip the backward matmul recompute."""
        pid_d = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_mask = n_offs < N
        d_mask = d_offs < DIM
        mask_2d = n_mask[:, None] & d_mask[None, :]

        k_offs = tl.arange(0, BLOCK_D)
        acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        for k_start in range(0, DIM, BLOCK_D):
            k_idx = k_start + k_offs
            k_mask = k_idx < DIM
            hn_block = tl.load(
                HN_ptr + n_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_block = tl.load(
                GW_ptr + d_offs[:, None].to(tl.int64) * DIM + k_idx[None, :],
                mask=d_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                acc = tl.dot(
                    hn_block.to(tl.float32),
                    tl.trans(w_block.to(tl.float32)),
                    acc=acc,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                acc = tl.dot(hn_block, tl.trans(w_block), acc=acc, out_dtype=tl.float32)
        if HAS_BIAS:
            bias = tl.load(GB_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            acc += bias[None, :]
        gate = tl.sigmoid(acc)
        tl.store(
            S_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            gate.to(S_ptr.dtype.element_ty),
            mask=mask_2d,
        )
        v_block = tl.load(
            V_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        out = gate * v_block * gamma
        tl.store(
            OUT_ptr + n_offs[:, None].to(tl.int64) * DIM + d_offs[None, :],
            out.to(OUT_ptr.dtype.element_ty),
            mask=mask_2d,
        )

    @triton.jit
    def _ple_residual_bwd_from_s_kernel(
        DY_ptr,
        V_ptr,
        S_ptr,
        DV_ptr,
        DA_ptr,
        N_ELEMS,
        gamma,
        NEEDS_DV: tl.constexpr,
        NEEDS_DA: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Elementwise PLE backward prologue using saved s = sigmoid(a)."""
        pid = tl.program_id(0)
        # P2-26: 64-bit offsets prevent int32 overflow at >2^31 elements.
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS
        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(S_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = dy * gamma
        if NEEDS_DV:
            tl.store(DV_ptr + offs, (g * s).to(DV_ptr.dtype.element_ty), mask=mask)
        if NEEDS_DA:
            v_val = tl.load(V_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            da = g * v_val * s * (1.0 - s)
            tl.store(DA_ptr + offs, da.to(DA_ptr.dtype.element_ty), mask=mask)


def _ple_triton_eligible(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
) -> bool:
    """True when the fused Triton PLE kernels can run for the given tensors."""
    dim = h_n.shape[-1]
    N = h_n.numel() // dim if dim > 0 else 0
    device = h_n.device
    same_cuda = (
        h_n.is_cuda
        and v.device == device
        and gate_weight.device == device
        and (gate_bias is None or gate_bias.device == device)
    )
    return (
        HAS_TRITON
        and same_cuda
        and h_n.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and dim <= 1024
        and dim >= 16
        and (dim % 16) == 0
        and N > 0
    )


@torch.library.custom_op("looped_engram::fused_ple_residual", mutates_args=())
def _fused_ple_residual_op(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
) -> torch.Tensor:
    """Fused PLE residual forward: gamma * sigmoid(h_n @ W_g^T + b_g) * v."""
    orig_shape = h_n.shape
    dim = orig_shape[-1]
    h2 = h_n.reshape(-1, dim)
    v2 = v.reshape(-1, dim)
    N = h2.shape[0]
    device = h_n.device

    same_cuda = (
        h_n.is_cuda
        and v.device == device
        and gate_weight.device == device
        and (gate_bias is None or gate_bias.device == device)
    )
    use_triton = (
        HAS_TRITON
        and same_cuda
        and h_n.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and dim <= 1024
        and dim >= 16
        and (dim % 16) == 0
        and N > 0
    )
    if not use_triton:
        return ple_residual_ref(h_n, v, gate_weight, gate_bias, gamma).reshape(orig_shape)

    # Fresh contiguous output buffer (avoid inheriting non-contiguous strides from h2).
    h2 = h2.contiguous()
    v2 = v2.contiguous()
    mm_dtype = h2.dtype
    w2 = (gate_weight if gate_weight.dtype == mm_dtype else gate_weight.to(mm_dtype)).contiguous()
    out = torch.empty(h2.shape, device=h2.device, dtype=h2.dtype)
    BLOCK_N = 128
    BLOCK_D = 64 if dim >= 64 else (32 if dim >= 32 else 16)
    grid = (triton.cdiv(dim, BLOCK_D), triton.cdiv(N, BLOCK_N))
    cutlass_ple_residual_kernel[grid](
        h2,
        v2,
        w2,
        gate_bias.contiguous() if gate_bias is not None else w2,
        out,
        N,
        dim,
        float(gamma),
        HAS_BIAS=gate_bias is not None,
        USE_IEEE=(mm_dtype == torch.float32),
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out.view(orig_shape)


@_fused_ple_residual_op.register_fake
def _fused_ple_residual_fake(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
) -> torch.Tensor:
    return torch.empty_like(h_n, memory_format=torch.contiguous_format)


def _ple_residual_setup_context(ctx, inputs, output):
    h_n, v, gate_weight, gate_bias, gamma = inputs
    ctx.save_for_backward(h_n, v, gate_weight, gate_bias)
    ctx.gamma = float(gamma)
    ctx.has_bias = gate_bias is not None


@torch.library.custom_op(
    "looped_engram::fused_ple_residual_bwd_prologue", mutates_args=()
)
def _fused_ple_residual_bwd_prologue_op(
    dy2: torch.Tensor,
    h2: torch.Tensor,
    v2: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
    needs_dv: bool,
    needs_da: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Custom op wrapper for `_ple_residual_bwd_prologue_kernel` so `torch.compile`
    AOTAutograd traces backward cleanly with FakeTensors."""
    N, dim = h2.shape
    h2_c = h2.contiguous()
    v2_c = v2.contiguous()
    dy2_c = dy2.contiguous()
    mm_dtype = h2_c.dtype
    w_mm = (
        gate_weight if gate_weight.dtype == mm_dtype else gate_weight.to(mm_dtype)
    ).contiguous()
    dv2 = (
        torch.empty((N, dim), device=v2_c.device, dtype=v2_c.dtype)
        if needs_dv
        else torch.empty((1,), device=v2_c.device, dtype=v2_c.dtype)
    )
    da2 = (
        torch.empty((N, dim), device=h2_c.device, dtype=h2_c.dtype)
        if needs_da
        else torch.empty((1,), device=h2_c.device, dtype=h2_c.dtype)
    )

    BLOCK_N = 128
    BLOCK_D = 64 if dim >= 64 else (32 if dim >= 32 else 16)
    grid = (triton.cdiv(dim, BLOCK_D), triton.cdiv(N, BLOCK_N))
    _ple_residual_bwd_prologue_kernel[grid](
        dy2_c,
        h2_c,
        v2_c,
        w_mm,
        gate_bias.contiguous() if gate_bias is not None else w_mm,
        dv2,
        da2,
        N,
        dim,
        float(gamma),
        HAS_BIAS=gate_bias is not None,
        USE_IEEE=(mm_dtype == torch.float32),
        NEEDS_DV=bool(needs_dv),
        NEEDS_DA=bool(needs_da),
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return dv2, da2


@_fused_ple_residual_bwd_prologue_op.register_fake
def _fused_ple_residual_bwd_prologue_fake(
    dy2: torch.Tensor,
    h2: torch.Tensor,
    v2: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
    needs_dv: bool,
    needs_da: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, dim = h2.shape
    dv2 = (
        torch.empty((N, dim), device=v2.device, dtype=v2.dtype)
        if needs_dv
        else torch.empty((1,), device=v2.device, dtype=v2.dtype)
    )
    da2 = (
        torch.empty((N, dim), device=h2.device, dtype=h2.dtype)
        if needs_da
        else torch.empty((1,), device=h2.device, dtype=h2.dtype)
    )
    return dv2, da2


def _ple_residual_backward(ctx, grad_out):
    """Exact backward for y = gamma * sigmoid(h_n @ W^T + b) * v.

    Let a = h_n @ W^T + b (gate logits), s = sigmoid(a), y = gamma * s * v.
      dv  = dy * gamma * s
      da  = dy * gamma * v * s * (1 - s)
      dh  = da @ W
      dW  = da^T @ h_n
      db  = sum(da, over all but last dim)
    On CUDA with Triton and dim % 16 == 0, runs the fused backward prologue custom op
    to recompute s in registers and emit native dv + fp32 da in a single pass.
    """
    h_n, v, gate_weight, gate_bias = ctx.saved_tensors
    gamma = float(ctx.gamma)
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dv = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = bool(ctx.needs_input_grad[3]) and ctx.has_bias

    if grad_out is None or not (needs_dh or needs_dv or needs_dw or needs_db):
        return None, None, None, None, None

    needs_da = needs_dh or needs_dw or needs_db
    orig_shape = h_n.shape
    dim = orig_shape[-1]

    if _ple_triton_eligible(h_n, v, gate_weight, gate_bias) and grad_out.device == h_n.device:
        h2 = h_n.reshape(-1, dim)
        v2 = v.reshape(-1, dim)
        dy2 = grad_out.reshape(-1, dim)
        dv2, da2 = _fused_ple_residual_bwd_prologue_op(
            dy2,
            h2,
            v2,
            gate_weight,
            gate_bias,
            gamma,
            needs_dv,
            needs_da,
        )
        dv = dv2.view(orig_shape) if needs_dv else None
        dh = None
        dw = None
        db = None
        if needs_da:
            da2_mm = da2 if da2.dtype == h2.dtype else da2.to(h2.dtype)
            w_mm = (
                gate_weight
                if gate_weight.dtype == h2.dtype
                else gate_weight.to(h2.dtype)
            )
            with torch.amp.autocast(device_type=h2.device.type, enabled=False):
                if needs_dh:
                    # BF16/FP16 tensor-core GEMM directly (eliminates FP32 cast + FP32 GEMM).
                    dh = torch.mm(da2_mm, w_mm).to(dtype=h_n.dtype).view(orig_shape)
                if needs_dw:
                    if (
                        h2.is_cuda
                        and h2.dtype in (torch.bfloat16, torch.float16)
                        and gate_weight.dtype == torch.float32
                    ):
                        # BF16/FP16 tensor-core GEMM with direct FP32 output accumulator
                        # (preserves full FP32 dw_gate precision for atol=5e-3 parity).
                        dw = torch.mm(da2_mm.t(), h2, out_dtype=torch.float32)
                    else:
                        dw = torch.mm(da2_mm.t(), h2).to(dtype=gate_weight.dtype)
                if needs_db:
                    db = da2.sum(dim=0, dtype=torch.float32).to(dtype=gate_bias.dtype)
        return dh, dv, dw, db, None

    if h_n.dtype == torch.float64:
        compute_dtype = torch.float64
        w_mm_ref = gate_weight
    else:
        compute_dtype = torch.float32
        w_mm_ref = (
            gate_weight.to(h_n.dtype)
            if h_n.dtype in (torch.float16, torch.bfloat16) and gate_weight.dtype != h_n.dtype
            else gate_weight
        )
    dy = grad_out.to(compute_dtype)
    h_f = h_n.to(compute_dtype)
    v_f = v.to(compute_dtype)
    w_f = w_mm_ref.to(compute_dtype)
    b_f = gate_bias.to(compute_dtype) if gate_bias is not None else None
    a = F.linear(h_f, w_f, b_f)
    s = torch.sigmoid(a)

    g = dy * gamma

    dv = (g * s).to(dtype=v.dtype) if needs_dv else None
    da = g * v_f * s * (1.0 - s) if needs_da else None

    dh = None
    dw = None
    db = None
    if da is not None:
        da_2d = da.reshape(-1, da.shape[-1])
        h_2d = h_f.reshape(-1, h_f.shape[-1])
        if needs_dh:
            dh = (da @ w_f).to(dtype=h_n.dtype)
        if needs_dw:
            dw = (da_2d.t() @ h_2d).to(dtype=gate_weight.dtype)
        if needs_db:
            db = da_2d.sum(dim=0).to(dtype=gate_bias.dtype)

    return dh, dv, dw, db, None


_fused_ple_residual_op.register_autograd(
    _ple_residual_backward, setup_context=_ple_residual_setup_context
)


@torch.library.custom_op("looped_engram::fused_ple_residual_save_gate", mutates_args=())
def _fused_ple_residual_save_gate_op(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
    save_fp16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused PLE residual forward returning (out, s_saved) in activation dtype or FP16.

    B5: `save_fp16=True` stores `s = sigmoid(a) in (0, 1)` in `torch.float16` (10-bit
    mantissa vs BF16's 7-bit mantissa -> 8x finer gate precision at the same 2 B/elem).
    """
    orig_shape = h_n.shape
    dim = orig_shape[-1]
    s_dtype = (
        torch.float16
        if (save_fp16 and h_n.dtype in (torch.bfloat16, torch.float16))
        else h_n.dtype
    )
    if not _ple_triton_eligible(h_n, v, gate_weight, gate_bias):
        out_dtype = h_n.dtype
        if h_n.dtype in (torch.float16, torch.bfloat16) or gate_weight.dtype in (torch.float16, torch.bfloat16):
            mm_dtype = h_n.dtype
            w_mm = gate_weight if gate_weight.dtype == mm_dtype else gate_weight.to(mm_dtype)
            h_c = h_n.float()
            w_c = w_mm.float()
            b_c = gate_bias.float() if gate_bias is not None else None
            v_c = v.float()
        else:
            compute_dtype = h_n.dtype
            h_c = h_n
            w_c = gate_weight.to(compute_dtype) if gate_weight.dtype != compute_dtype else gate_weight
            b_c = gate_bias.to(compute_dtype) if gate_bias is not None and gate_bias.dtype != compute_dtype else gate_bias
            v_c = v.to(compute_dtype) if v.dtype != compute_dtype else v
        s_c = torch.sigmoid(F.linear(h_c, w_c, b_c))
        out_c = s_c * v_c * (float(gamma) if gamma != 1.0 else 1.0)
        out = out_c.to(out_dtype).contiguous()
        s_saved = s_c.to(s_dtype).contiguous()
        return out, s_saved

    h2 = h_n.reshape(-1, dim).contiguous()
    v2 = v.reshape(-1, dim).contiguous()
    N = h2.shape[0]
    mm_dtype = h2.dtype
    w2 = (gate_weight if gate_weight.dtype == mm_dtype else gate_weight.to(mm_dtype)).contiguous()
    out = torch.empty(h2.shape, device=h2.device, dtype=h2.dtype)
    s_saved = torch.empty(h2.shape, device=h2.device, dtype=s_dtype)
    BLOCK_N = 128
    BLOCK_D = 64 if dim >= 64 else (32 if dim >= 32 else 16)
    grid = (triton.cdiv(dim, BLOCK_D), triton.cdiv(N, BLOCK_N))
    cutlass_ple_residual_save_gate_kernel[grid](
        h2,
        v2,
        w2,
        gate_bias.contiguous() if gate_bias is not None else w2,
        out,
        s_saved,
        N,
        dim,
        float(gamma),
        HAS_BIAS=gate_bias is not None,
        USE_IEEE=(mm_dtype == torch.float32),
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out.view(orig_shape), s_saved.view(orig_shape)


@_fused_ple_residual_save_gate_op.register_fake
def _fused_ple_residual_save_gate_fake(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    gamma: float,
    save_fp16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_dtype = (
        torch.float16
        if (save_fp16 and h_n.dtype in (torch.bfloat16, torch.float16))
        else h_n.dtype
    )
    return (
        torch.empty_like(h_n, memory_format=torch.contiguous_format),
        torch.empty(h_n.shape, dtype=s_dtype, device=h_n.device),
    )


@torch.library.custom_op("looped_engram::fused_ple_residual_bwd_from_s", mutates_args=())
def _fused_ple_residual_bwd_from_s_op(
    dy2: torch.Tensor,
    v2: torch.Tensor,
    s2: torch.Tensor,
    gamma: float,
    needs_dv: bool,
    needs_da: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, dim = v2.shape
    dy_c = dy2.contiguous()
    v_c = v2.contiguous()
    s_c = s2.contiguous()
    dv2 = (
        torch.empty((N, dim), device=v_c.device, dtype=v_c.dtype)
        if needs_dv
        else torch.empty((1,), device=v_c.device, dtype=v_c.dtype)
    )
    da2 = (
        torch.empty((N, dim), device=dy_c.device, dtype=dy_c.dtype)
        if needs_da
        else torch.empty((1,), device=dy_c.device, dtype=dy_c.dtype)
    )
    n_elems = N * dim
    if n_elems > 0:
        BLOCK = 1024
        grid = (triton.cdiv(n_elems, BLOCK),)
        _ple_residual_bwd_from_s_kernel[grid](
            dy_c,
            v_c,
            s_c,
            dv2,
            da2,
            n_elems,
            float(gamma),
            NEEDS_DV=bool(needs_dv),
            NEEDS_DA=bool(needs_da),
            BLOCK=BLOCK,
            num_warps=4,
        )
    return dv2, da2


@_fused_ple_residual_bwd_from_s_op.register_fake
def _fused_ple_residual_bwd_from_s_fake(
    dy2: torch.Tensor,
    v2: torch.Tensor,
    s2: torch.Tensor,
    gamma: float,
    needs_dv: bool,
    needs_da: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, dim = v2.shape
    return (
        torch.empty((N, dim), device=v2.device, dtype=v2.dtype)
        if needs_dv
        else torch.empty((1,), device=v2.device, dtype=v2.dtype),
        torch.empty((N, dim), device=dy2.device, dtype=dy2.dtype)
        if needs_da
        else torch.empty((1,), device=dy2.device, dtype=dy2.dtype),
    )


def _ple_residual_save_gate_setup_context(ctx, inputs, output):
    h_n, v, gate_weight, gate_bias, gamma, _save_fp16 = inputs
    _, s_saved = output
    ctx.save_for_backward(h_n, v, gate_weight, gate_bias, s_saved)
    ctx.gamma = float(gamma)
    ctx.has_bias = gate_bias is not None


def _ple_residual_save_gate_backward(ctx, grad_out, _grad_s):
    h_n, v, gate_weight, gate_bias, s_saved = ctx.saved_tensors
    gamma = float(ctx.gamma)
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dv = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = bool(ctx.needs_input_grad[3]) and ctx.has_bias

    if grad_out is None or not (needs_dh or needs_dv or needs_dw or needs_db):
        return None, None, None, None, None, None

    needs_da = needs_dh or needs_dw or needs_db
    orig_shape = h_n.shape
    dim = orig_shape[-1]

    if _ple_triton_eligible(h_n, v, gate_weight, gate_bias) and grad_out.device == h_n.device:
        h2 = h_n.reshape(-1, dim)
        v2 = v.reshape(-1, dim)
        dy2 = grad_out.reshape(-1, dim)
        s2 = s_saved.reshape(-1, dim)
        dv2, da2 = _fused_ple_residual_bwd_from_s_op(dy2, v2, s2, gamma, needs_dv, needs_da)
        dv = dv2.view(orig_shape) if needs_dv else None
        dh = dw = db = None
        if needs_da:
            da2_mm = da2 if da2.dtype == h2.dtype else da2.to(h2.dtype)
            w_mm = gate_weight if gate_weight.dtype == h2.dtype else gate_weight.to(h2.dtype)
            with torch.amp.autocast(device_type=h2.device.type, enabled=False):
                if needs_dh:
                    dh = torch.mm(da2_mm, w_mm).to(dtype=h_n.dtype).view(orig_shape)
                if needs_dw:
                    if (
                        h2.is_cuda
                        and h2.dtype in (torch.bfloat16, torch.float16)
                        and gate_weight.dtype == torch.float32
                    ):
                        dw = torch.mm(da2_mm.t(), h2, out_dtype=torch.float32)
                    else:
                        dw = torch.mm(da2_mm.t(), h2).to(dtype=gate_weight.dtype)
                if needs_db:
                    db = da2.sum(dim=0, dtype=torch.float32).to(dtype=gate_bias.dtype)
        return dh, dv, dw, db, None, None

    compute_dtype = torch.float64 if h_n.dtype == torch.float64 else torch.float32
    w_mm_ref = (
        gate_weight.to(h_n.dtype)
        if h_n.dtype in (torch.float16, torch.bfloat16) and gate_weight.dtype != h_n.dtype
        else gate_weight
    )
    dy = grad_out.to(compute_dtype)
    h_f = h_n.to(compute_dtype)
    v_f = v.to(compute_dtype)
    w_f = w_mm_ref.to(compute_dtype)
    s = s_saved.to(compute_dtype)
    g = dy * gamma
    dv = (g * s).to(dtype=v.dtype) if needs_dv else None
    da = g * v_f * s * (1.0 - s) if needs_da else None
    dh = dw = db = None
    if da is not None:
        da_2d = da.reshape(-1, da.shape[-1])
        h_2d = h_f.reshape(-1, h_f.shape[-1])
        if needs_dh:
            dh = (da @ w_f).to(dtype=h_n.dtype)
        if needs_dw:
            dw = (da_2d.t() @ h_2d).to(dtype=gate_weight.dtype)
        if needs_db:
            db = da_2d.sum(dim=0).to(dtype=gate_bias.dtype)
    return dh, dv, dw, db, None, None


_fused_ple_residual_save_gate_op.register_autograd(
    _ple_residual_save_gate_backward, setup_context=_ple_residual_save_gate_setup_context
)


def fused_ple_residual(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None,
    gamma: float = 1.0,
    save_gate: bool = False,
    save_gate_fp16: bool = False,
) -> torch.Tensor:
    """Fused PLE residual: gamma * sigmoid(gate_proj(h_n)) * v.

    `h_n` is (..., dim) RMSNormed hidden, `v` is (..., dim) precomputed out_proj(engram),
    `gate_weight` is (dim, dim), `gate_bias` is (dim,) or None. Returns (..., dim).
    When `save_gate=True` (or `save_gate_fp16=True`), saves sigmoid(a) to skip the backward
    matmul recompute; `save_gate_fp16=True` stores `s in (0, 1)` in FP16 for 10-bit mantissa
    precision (8x finer than BF16 at identical 2 B/elem HBM cost).
    """
    if h_n.shape != v.shape:
        raise ValueError(
            f"fused_ple_residual shape mismatch: h_n={tuple(h_n.shape)} vs v={tuple(v.shape)}"
        )
    if save_gate or save_gate_fp16:
        out, _ = _fused_ple_residual_save_gate_op(
            h_n, v, gate_weight, gate_bias, float(gamma), bool(save_gate_fp16)
        )
        return out
    return _fused_ple_residual_op(h_n, v, gate_weight, gate_bias, float(gamma))



# ---------------------------------------------------------------------------
# A4: Fused Attention Output Gate + Transpose
#   out[b, t, h, d] = attn_out[b, h, t, d] * sigmoid(gate_logits[b, t, h] + gate_bias[h])
#   Returns contiguous (B, T, H * D) in a single pass (eliminating bias add,
#   sigmoid materialization, and post-SDPA transpose+contiguous copy).
# ---------------------------------------------------------------------------


def _attn_out_gate_transpose_fwd_ref(
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    B, H, T, D = attn_out.shape
    c_dtype = torch.float64 if attn_out.dtype == torch.float64 else torch.float32
    gl = gate_logits.to(c_dtype)
    if gate_bias is not None:
        gl = gl + gate_bias.to(c_dtype)
    g = torch.sigmoid(gl).unsqueeze(-1)  # (B, T, H, 1)
    y = attn_out.transpose(1, 2).to(c_dtype) * g
    return y.to(dtype=attn_out.dtype).contiguous().view(B, T, H * D)


def _attn_out_gate_transpose_bwd_ref(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    needs_da: bool,
    needs_dg: bool,
    needs_db: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = attn_out.shape
    c_dtype = torch.float64 if attn_out.dtype == torch.float64 else torch.float32
    dy_4d = dy.reshape(B, T, H, D).to(c_dtype)
    a_bthd = attn_out.transpose(1, 2).to(c_dtype)
    gl = gate_logits.to(c_dtype)
    if gate_bias is not None:
        gl = gl + gate_bias.to(c_dtype)
    g = torch.sigmoid(gl)  # (B, T, H)

    if needs_da:
        d_attn = (dy_4d * g.unsqueeze(-1)).transpose(1, 2).to(dtype=attn_out.dtype).contiguous()
    else:
        d_attn = torch.empty((0,), dtype=attn_out.dtype, device=attn_out.device)

    if needs_dg or needs_db:
        dg_post = (dy_4d * a_bthd).sum(dim=-1)  # (B, T, H)
        d_gl = dg_post * g * (1.0 - g)
        d_gl_out = (
            d_gl.to(dtype=gate_logits.dtype).contiguous()
            if needs_dg
            else torch.empty((0,), dtype=gate_logits.dtype, device=gate_logits.device)
        )
        if needs_db and gate_bias is not None:
            d_b = d_gl.sum(dim=(0, 1)).to(dtype=gate_bias.dtype).contiguous()
        else:
            d_b = torch.empty(
                (0,),
                dtype=gate_bias.dtype if gate_bias is not None else gate_logits.dtype,
                device=gate_logits.device,
            )
    else:
        d_gl_out = torch.empty((0,), dtype=gate_logits.dtype, device=gate_logits.device)
        d_b = torch.empty(
            (0,),
            dtype=gate_bias.dtype if gate_bias is not None else gate_logits.dtype,
            device=gate_logits.device,
        )
    return d_attn, d_gl_out, d_b


if HAS_TRITON:

    @triton.jit
    def _attn_out_gate_transpose_fwd_kernel(
        A_ptr,
        GL_ptr,
        GB_ptr,
        OUT_ptr,
        N,
        T,
        stride_ab,
        stride_ah,
        stride_at,
        stride_glb,
        stride_glt,
        stride_ob,
        stride_ot,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        h_i64 = h.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)

        b_idx = (n_offs // T).to(tl.int64)
        t_idx = (n_offs % T).to(tl.int64)

        gl = tl.load(
            GL_ptr + b_idx * stride_glb + t_idx * stride_glt + h_i64,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_BIAS:
            gb = tl.load(GB_ptr + h_i64).to(tl.float32)
            gl = gl + gb
        g = tl.sigmoid(gl)

        a_ptrs = (
            A_ptr
            + b_idx[:, None] * stride_ab
            + h_i64 * stride_ah
            + t_idx[:, None] * stride_at
            + d_offs[None, :]
        )
        a_val = tl.load(a_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        y = (a_val * g[:, None]).to(OUT_ptr.dtype.element_ty)

        out_ptrs = (
            OUT_ptr
            + b_idx[:, None] * stride_ob
            + t_idx[:, None] * stride_ot
            + h_i64 * D
            + d_offs[None, :]
        )
        tl.store(out_ptrs, y, mask=n_mask[:, None])

    @triton.jit
    def _attn_out_gate_transpose_bwd_kernel(
        DY_ptr,
        A_ptr,
        GL_ptr,
        GB_ptr,
        DA_ptr,
        DGL_ptr,
        DGB_PART_ptr,
        N,
        T,
        NUM_N_BLOCKS,
        stride_dyb,
        stride_dyt,
        stride_ab,
        stride_ah,
        stride_at,
        stride_glb,
        stride_glt,
        stride_dab,
        stride_dah,
        stride_dat,
        stride_dglb,
        stride_dglt,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DA: tl.constexpr,
        NEEDS_DG: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        pid_n_i64 = pid_n.to(tl.int64)
        h_i64 = h.to(tl.int64)
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        step_n = NUM_N_BLOCKS * BLOCK_N

        gb = tl.load(GB_ptr + h_i64).to(tl.float32) if HAS_BIAS else 0.0
        db_acc = tl.zeros([], dtype=tl.float32)

        for n_start in range(pid_n * BLOCK_N, N, step_n):
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N
            b_idx = (n_offs // T).to(tl.int64)
            t_idx = (n_offs % T).to(tl.int64)

            gl = tl.load(
                GL_ptr + b_idx * stride_glb + t_idx * stride_glt + h_i64,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_BIAS:
                gl = gl + gb
            g = tl.sigmoid(gl)

            dy_ptrs = (
                DY_ptr
                + b_idx[:, None] * stride_dyb
                + t_idx[:, None] * stride_dyt
                + h_i64 * D
                + d_offs[None, :]
            )
            dy_f = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            if NEEDS_DA:
                da_ptrs = (
                    DA_ptr
                    + b_idx[:, None] * stride_dab
                    + h_i64 * stride_dah
                    + t_idx[:, None] * stride_dat
                    + d_offs[None, :]
                )
                tl.store(
                    da_ptrs,
                    (dy_f * g[:, None]).to(DA_ptr.dtype.element_ty),
                    mask=n_mask[:, None],
                )

            if NEEDS_DG or NEEDS_DB:
                a_ptrs = (
                    A_ptr
                    + b_idx[:, None] * stride_ab
                    + h_i64 * stride_ah
                    + t_idx[:, None] * stride_at
                    + d_offs[None, :]
                )
                a_f = tl.load(a_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                dg_post = tl.sum(dy_f * a_f, axis=1)
                d_gl = tl.where(n_mask, dg_post * g * (1.0 - g), 0.0)
                if NEEDS_DG:
                    tl.store(
                        DGL_ptr + b_idx * stride_dglb + t_idx * stride_dglt + h_i64,
                        d_gl.to(DGL_ptr.dtype.element_ty),
                        mask=n_mask,
                    )
                if NEEDS_DB:
                    db_acc = db_acc + tl.sum(d_gl, axis=0)

        if NEEDS_DB:
            tl.store(DGB_PART_ptr + pid_n_i64 * H + h_i64, db_acc)


@torch.library.custom_op("looped_engram::attn_out_gate_transpose_fwd", mutates_args=())
def _attn_out_gate_transpose_fwd_op(
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    B, H, T, D = attn_out.shape
    device = attn_out.device
    same_cuda = (
        attn_out.is_cuda
        and gate_logits.device == device
        and (gate_bias is None or gate_bias.device == device)
    )
    if (not HAS_TRITON) or (not same_cuda) or (not _is_pow2(D)) or D < 2 or D > 256:
        return _attn_out_gate_transpose_fwd_ref(attn_out, gate_logits, gate_bias)

    a_in = attn_out if attn_out.stride(-1) == 1 else attn_out.contiguous()
    gl_in = gate_logits if gate_logits.stride(-1) == 1 else gate_logits.contiguous()
    gb_in = gate_bias.contiguous() if gate_bias is not None else gl_in
    out = torch.empty((B, T, H * D), dtype=attn_out.dtype, device=device)
    N = B * T
    if N > 0 and H > 0:
        block_n = 64 if D <= 64 else 32
        grid = (triton.cdiv(N, block_n), H)
        _attn_out_gate_transpose_fwd_kernel[grid](
            a_in,
            gl_in,
            gb_in,
            out,
            N,
            T,
            a_in.stride(0),
            a_in.stride(1),
            a_in.stride(2),
            gl_in.stride(0),
            gl_in.stride(1),
            out.stride(0),
            out.stride(1),
            H=H,
            D=D,
            BLOCK_N=block_n,
            HAS_BIAS=(gate_bias is not None),
            num_warps=4,
        )
    return out


@_attn_out_gate_transpose_fwd_op.register_fake
def _attn_out_gate_transpose_fwd_fake(
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    B, H, T, D = attn_out.shape
    return torch.empty((B, T, H * D), dtype=attn_out.dtype, device=attn_out.device)


@torch.library.custom_op("looped_engram::attn_out_gate_transpose_bwd", mutates_args=())
def _attn_out_gate_transpose_bwd_op(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    needs_da: bool,
    needs_dg: bool,
    needs_db: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = attn_out.shape
    device = attn_out.device
    same_cuda = (
        attn_out.is_cuda
        and dy.device == device
        and gate_logits.device == device
        and (gate_bias is None or gate_bias.device == device)
    )
    if (not HAS_TRITON) or (not same_cuda) or (not _is_pow2(D)) or D < 2 or D > 256:
        return _attn_out_gate_transpose_bwd_ref(
            dy, attn_out, gate_logits, gate_bias, needs_da, needs_dg, needs_db
        )

    N = B * T
    b_dtype = gate_bias.dtype if gate_bias is not None else gate_logits.dtype
    if N == 0 or H == 0:
        return (
            torch.zeros_like(attn_out) if needs_da else torch.empty((0,), dtype=attn_out.dtype, device=device),
            torch.zeros_like(gate_logits) if needs_dg else torch.empty((0,), dtype=gate_logits.dtype, device=device),
            torch.zeros((H,), dtype=b_dtype, device=device) if (needs_db and gate_bias is not None) else torch.empty((0,), dtype=b_dtype, device=device),
        )

    dy_in = dy.contiguous()
    a_in = attn_out if attn_out.stride(-1) == 1 else attn_out.contiguous()
    gl_in = gate_logits if gate_logits.stride(-1) == 1 else gate_logits.contiguous()
    gb_in = gate_bias.contiguous() if gate_bias is not None else gl_in

    da = torch.empty((B, H, T, D), dtype=attn_out.dtype, device=device) if needs_da else torch.empty((1,), dtype=attn_out.dtype, device=device)
    dgl = torch.empty((B, T, H), dtype=gate_logits.dtype, device=device) if needs_dg else torch.empty((1,), dtype=gate_logits.dtype, device=device)

    block_n = 64 if D <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)
    db_part = (
        torch.empty((num_n_blocks, H), dtype=torch.float32, device=device)
        if (needs_db and gate_bias is not None)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    grid = (num_n_blocks, H)
    _attn_out_gate_transpose_bwd_kernel[grid](
        dy_in,
        a_in,
        gl_in,
        gb_in,
        da,
        dgl,
        db_part,
        N,
        T,
        num_n_blocks,
        dy_in.stride(0),
        dy_in.stride(1),
        a_in.stride(0),
        a_in.stride(1),
        a_in.stride(2),
        gl_in.stride(0),
        gl_in.stride(1),
        da.stride(0) if needs_da else 0,
        da.stride(1) if needs_da else 0,
        da.stride(2) if needs_da else 0,
        dgl.stride(0) if needs_dg else 0,
        dgl.stride(1) if needs_dg else 0,
        H=H,
        D=D,
        BLOCK_N=block_n,
        HAS_BIAS=(gate_bias is not None),
        NEEDS_DA=bool(needs_da),
        NEEDS_DG=bool(needs_dg),
        NEEDS_DB=bool(needs_db and gate_bias is not None),
        num_warps=4,
    )
    da_out = da if needs_da else torch.empty((0,), dtype=attn_out.dtype, device=device)
    dgl_out = dgl if needs_dg else torch.empty((0,), dtype=gate_logits.dtype, device=device)
    db_out = (
        db_part.sum(dim=0).to(dtype=b_dtype).contiguous()
        if (needs_db and gate_bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=device)
    )
    return da_out, dgl_out, db_out


@_attn_out_gate_transpose_bwd_op.register_fake
def _attn_out_gate_transpose_bwd_fake(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    needs_da: bool,
    needs_dg: bool,
    needs_db: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_dtype = gate_bias.dtype if gate_bias is not None else gate_logits.dtype
    return (
        torch.empty_like(attn_out, memory_format=torch.contiguous_format)
        if needs_da
        else torch.empty((0,), dtype=attn_out.dtype, device=attn_out.device),
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if needs_dg
        else torch.empty((0,), dtype=gate_logits.dtype, device=gate_logits.device),
        torch.empty_like(gate_bias, memory_format=torch.contiguous_format)
        if (needs_db and gate_bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=gate_logits.device),
    )


def _attn_out_gate_transpose_setup_context(ctx, inputs, output):
    attn_out, gate_logits, gate_bias = inputs
    ctx.save_for_backward(attn_out, gate_logits, gate_bias)
    ctx.has_bias = gate_bias is not None


def _attn_out_gate_transpose_backward(ctx, dy):
    attn_out, gate_logits, gate_bias = ctx.saved_tensors
    needs_da = bool(ctx.needs_input_grad[0])
    needs_dg = bool(ctx.needs_input_grad[1])
    needs_db = bool(ctx.needs_input_grad[2]) and ctx.has_bias
    if dy is None or not (needs_da or needs_dg or needs_db):
        return None, None, None
    da, dgl, db = _attn_out_gate_transpose_bwd_op(
        dy, attn_out, gate_logits, gate_bias, needs_da, needs_dg, needs_db
    )
    return (
        da if needs_da else None,
        dgl if needs_dg else None,
        db if needs_db else None,
    )


_attn_out_gate_transpose_fwd_op.register_autograd(
    _attn_out_gate_transpose_backward, setup_context=_attn_out_gate_transpose_setup_context
)


def fused_attn_out_gate_transpose(
    attn_out: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fuse `(attn_out.transpose(1, 2) * sigmoid(gate_logits + gate_bias)).contiguous().view(B, T, H*D)`."""
    return _attn_out_gate_transpose_fwd_op(attn_out, gate_logits, gate_bias)


# ---------------------------------------------------------------------------
# A4: Fused DeltaLoop Rank-16 Channel Gate (single Triton row kernel fwd + analytic bwd)
#   y = attn_out * (2 * sigmoid(W_up(silu(W_down(attn_in))) + b_up)) * clamp(scale, 0, 2)
#   Replaces 144 tiny rank-16 GEMMs + pointwise ops with 24 fwd + 24 bwd kernels and
#   saves only [N, R] (~1-2 MB) instead of multiple [N, D] tensors (-2.7..3.6 GiB VRAM).
# ---------------------------------------------------------------------------


def _deltaloop_gate_fwd_ref(
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if attn_out.dtype == torch.float64 else torch.float32
    orig_shape = attn_out.shape
    D = orig_shape[-1]
    x_in = attn_in.reshape(-1, D).to(c_dtype)
    x_out = attn_out.reshape(-1, D).to(c_dtype)
    wd = w_down.to(c_dtype)
    wu = w_up.to(c_dtype)
    bu = b_up.to(c_dtype)
    s_raw = delta_loop_scale.to(c_dtype)
    s = F.softplus(s_raw) if use_softplus else s_raw.clamp(0.0, 2.0)

    a = F.linear(x_in, wd)  # (N, R)
    u = F.silu(a)
    z = F.linear(u, wu, bu)  # (N, D)
    g_ch = 2.0 * torch.sigmoid(z)
    y = (x_out * g_ch * s).to(dtype=attn_out.dtype).contiguous().view(orig_shape)
    return y, a.contiguous()


def _deltaloop_gate_bwd_ref(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    a_saved: torch.Tensor,
    needs_dao: bool,
    needs_dai: bool,
    needs_dwd: bool,
    needs_dwu: bool,
    needs_dbu: bool,
    needs_ds: bool,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if attn_out.dtype == torch.float64 else torch.float32
    orig_shape = attn_out.shape
    D = orig_shape[-1]
    dy_2d = dy.reshape(-1, D).to(c_dtype)
    x_out = attn_out.reshape(-1, D).to(c_dtype)
    x_in = attn_in.reshape(-1, D).to(c_dtype)
    wd = w_down.to(c_dtype)
    wu = w_up.to(c_dtype)
    bu = b_up.to(c_dtype)
    s_raw = delta_loop_scale.to(c_dtype)
    s = F.softplus(s_raw) if use_softplus else s_raw.clamp(0.0, 2.0)

    a = a_saved.to(c_dtype)
    sig_a = torch.sigmoid(a)
    u = a * sig_a
    z = F.linear(u, wu, bu)
    sig_z = torch.sigmoid(z)
    g_ch = 2.0 * sig_z

    if needs_dao:
        d_ao = (dy_2d * g_ch * s).to(dtype=attn_out.dtype).contiguous().view(orig_shape)
    else:
        d_ao = torch.empty((0,), dtype=attn_out.dtype, device=attn_out.device)

    if needs_ds:
        ds_val = (dy_2d * x_out * g_ch).sum()
        if use_softplus:
            d_s = (
                (ds_val * torch.sigmoid(s_raw))
                .to(dtype=delta_loop_scale.dtype)
                .reshape(delta_loop_scale.shape)
            )
        else:
            # PyTorch clamp(0, 2) subgradient is 1 strictly on (0, 2), 0 at/outside bounds.
            in_range = (s_raw > 0.0) & (s_raw < 2.0)
            d_s = torch.where(in_range, ds_val, torch.zeros_like(ds_val)).to(
                dtype=delta_loop_scale.dtype
            ).reshape(delta_loop_scale.shape)
    else:
        d_s = torch.empty((0,), dtype=delta_loop_scale.dtype, device=delta_loop_scale.device)

    need_upstream = needs_dai or needs_dwd or needs_dwu or needs_dbu
    if need_upstream:
        dz = dy_2d * x_out * s * g_ch * (1.0 - sig_z)  # (N, D)
        d_bu = (
            dz.sum(dim=0).to(dtype=b_up.dtype).contiguous()
            if needs_dbu
            else torch.empty((0,), dtype=b_up.dtype, device=b_up.device)
        )
        d_wu = (
            (dz.t() @ u).to(dtype=w_up.dtype).contiguous()
            if needs_dwu
            else torch.empty((0,), dtype=w_up.dtype, device=w_up.device)
        )
        if needs_dai or needs_dwd:
            du = dz @ wu  # (N, R)
            da = du * (sig_a * (1.0 + a * (1.0 - sig_a)))  # (N, R)
            d_wd = (
                (da.t() @ x_in).to(dtype=w_down.dtype).contiguous()
                if needs_dwd
                else torch.empty((0,), dtype=w_down.dtype, device=w_down.device)
            )
            d_ai = (
                (da @ wd).to(dtype=attn_in.dtype).contiguous().view(orig_shape)
                if needs_dai
                else torch.empty((0,), dtype=attn_in.dtype, device=attn_in.device)
            )
        else:
            d_wd = torch.empty((0,), dtype=w_down.dtype, device=w_down.device)
            d_ai = torch.empty((0,), dtype=attn_in.dtype, device=attn_in.device)
    else:
        d_ai = torch.empty((0,), dtype=attn_in.dtype, device=attn_in.device)
        d_wd = torch.empty((0,), dtype=w_down.dtype, device=w_down.device)
        d_wu = torch.empty((0,), dtype=w_up.dtype, device=w_up.device)
        d_bu = torch.empty((0,), dtype=b_up.dtype, device=b_up.device)

    return d_ao, d_ai, d_wd, d_wu, d_bu, d_s


if HAS_TRITON:

    @triton.jit
    def _deltaloop_gate_fwd_kernel(
        AO_ptr,
        AI_ptr,
        WD_ptr,
        WU_ptr,
        BU_ptr,
        SCALE_ptr,
        Y_ptr,
        A_SAVED_ptr,
        N,
        D,
        R,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_IEEE: tl.constexpr,
        USE_SOFTPLUS: tl.constexpr = False,
    ):
        """Fused DeltaLoop rank-R channel gate forward.

        Pass 1: a = attn_in @ W_down^T -> [BLOCK_N, BLOCK_R] in registers, store tiny a.
        Pass 2: tile over D, compute z = silu(a) @ W_up^T + b_up, y = attn_out * 2*sig(z) * s.
        """
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        s_raw = tl.load(SCALE_ptr).to(tl.float32)
        if USE_SOFTPLUS:
            s = tl.where(s_raw > 20.0, s_raw, tl.log(1.0 + tl.exp(s_raw)))
        else:
            s = tl.minimum(tl.maximum(s_raw, 0.0), 2.0)

        a_acc = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            ai_tile = tl.load(
                AI_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            wd_tile = tl.load(
                WD_ptr + r_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                a_acc = tl.dot(
                    ai_tile.to(tl.float32),
                    tl.trans(wd_tile.to(tl.float32)),
                    acc=a_acc,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                a_acc = tl.dot(
                    ai_tile,
                    tl.trans(wd_tile),
                    acc=a_acc,
                    out_dtype=tl.float32,
                )

        tl.store(
            A_SAVED_ptr + n_offs[:, None].to(tl.int64) * R + r_offs[None, :],
            a_acc,
            mask=n_mask[:, None] & r_mask[None, :],
        )
        u = a_acc * tl.sigmoid(a_acc)
        u_mm = u if USE_IEEE else u.to(WU_ptr.dtype.element_ty)

        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            wu_tile = tl.load(
                WU_ptr + d_offs[:, None].to(tl.int64) * R + r_offs[None, :],
                mask=d_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                z = tl.dot(
                    u_mm.to(tl.float32),
                    tl.trans(wu_tile.to(tl.float32)),
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                z = tl.dot(u_mm, tl.trans(wu_tile), out_dtype=tl.float32)
            bu_tile = tl.load(BU_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            g_ch = 2.0 * tl.sigmoid(z + bu_tile[None, :])
            ao_tile = tl.load(
                AO_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            y_tile = (ao_tile * g_ch * s).to(Y_ptr.dtype.element_ty)
            tl.store(
                Y_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                y_tile,
                mask=n_mask[:, None] & d_mask[None, :],
            )

    @triton.jit
    def _deltaloop_gate_bwd_kernel(
        DY_ptr,
        AO_ptr,
        AI_ptr,
        WD_ptr,
        WU_ptr,
        BU_ptr,
        SCALE_ptr,
        A_SAVED_ptr,
        DAO_ptr,
        DAI_ptr,
        DWD_PART_ptr,
        DWU_PART_ptr,
        DBU_PART_ptr,
        DS_PART_ptr,
        N,
        D,
        R,
        NUM_N_BLOCKS,
        NUM_PROGS,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_IEEE: tl.constexpr,
        NEEDS_DAO: tl.constexpr,
        NEEDS_DAI: tl.constexpr,
        NEEDS_DWD: tl.constexpr,
        NEEDS_DWU: tl.constexpr,
        NEEDS_DBU: tl.constexpr,
        NEEDS_DS: tl.constexpr,
        USE_SOFTPLUS: tl.constexpr = False,
    ):
        """Deterministic zero-atomic analytic backward for DeltaLoop rank-R channel gate."""
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        s_raw = tl.load(SCALE_ptr).to(tl.float32)
        if USE_SOFTPLUS:
            s = tl.where(s_raw > 20.0, s_raw, tl.log(1.0 + tl.exp(s_raw)))
        else:
            s = tl.minimum(tl.maximum(s_raw, 0.0), 2.0)
        scale_active = (s_raw > 0.0) & (s_raw < 2.0)
        ds_acc = tl.zeros([], dtype=tl.float32)

        for nb in range(pid, NUM_N_BLOCKS, NUM_PROGS):
            n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N

            a = tl.load(
                A_SAVED_ptr + n_offs[:, None].to(tl.int64) * R + r_offs[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sig_a = tl.sigmoid(a)
            u = a * sig_a
            u_mm = u if USE_IEEE else u.to(WU_ptr.dtype.element_ty)

            du_acc = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)

            for d_start in range(0, D, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                wu_tile = tl.load(
                    WU_ptr + d_offs[:, None].to(tl.int64) * R + r_offs[None, :],
                    mask=d_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                if USE_IEEE:
                    z = tl.dot(
                        u_mm.to(tl.float32),
                        tl.trans(wu_tile.to(tl.float32)),
                        input_precision="ieee",
                        out_dtype=tl.float32,
                    )
                else:
                    z = tl.dot(u_mm, tl.trans(wu_tile), out_dtype=tl.float32)
                bu_tile = tl.load(BU_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                sig_z = tl.sigmoid(z + bu_tile[None, :])
                g_ch = 2.0 * sig_z

                dy_tile = tl.load(
                    DY_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                if NEEDS_DAO:
                    tl.store(
                        DAO_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                        (dy_tile * g_ch * s).to(DAO_ptr.dtype.element_ty),
                        mask=n_mask[:, None] & d_mask[None, :],
                    )

                if NEEDS_DS or NEEDS_DBU or NEEDS_DWU or NEEDS_DAI or NEEDS_DWD:
                    ao_tile = tl.load(
                        AO_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if NEEDS_DS:
                        ds_acc = ds_acc + tl.sum(
                            tl.where(n_mask[:, None] & d_mask[None, :], dy_tile * ao_tile * g_ch, 0.0)
                        )
                    if NEEDS_DBU or NEEDS_DWU or NEEDS_DAI or NEEDS_DWD:
                        dz = tl.where(
                            n_mask[:, None] & d_mask[None, :],
                            dy_tile * ao_tile * s * g_ch * (1.0 - sig_z),
                            0.0,
                        )
                        if NEEDS_DBU:
                            db_ptrs = DBU_PART_ptr + pid_i64 * D + d_offs
                            db_prev = tl.load(db_ptrs, mask=d_mask, other=0.0)
                            tl.store(db_ptrs, db_prev + tl.sum(dz, axis=0), mask=d_mask)
                        if NEEDS_DWU:
                            dz_mm = dz if USE_IEEE else dz.to(WU_ptr.dtype.element_ty)
                            if USE_IEEE:
                                dwu_blk = tl.dot(
                                    tl.trans(dz_mm.to(tl.float32)),
                                    u_mm.to(tl.float32),
                                    input_precision="ieee",
                                    out_dtype=tl.float32,
                                )
                            else:
                                dwu_blk = tl.dot(tl.trans(dz_mm), u_mm, out_dtype=tl.float32)
                            dwu_ptrs = (
                                DWU_PART_ptr
                                + (pid_i64 * D + d_offs[:, None].to(tl.int64)) * R
                                + r_offs[None, :]
                            )
                            dwu_prev = tl.load(dwu_ptrs, mask=d_mask[:, None] & r_mask[None, :], other=0.0)
                            tl.store(dwu_ptrs, dwu_prev + dwu_blk, mask=d_mask[:, None] & r_mask[None, :])
                        if NEEDS_DAI or NEEDS_DWD:
                            dz_mm2 = dz if USE_IEEE else dz.to(WU_ptr.dtype.element_ty)
                            if USE_IEEE:
                                du_acc = tl.dot(
                                    dz_mm2.to(tl.float32),
                                    wu_tile.to(tl.float32),
                                    acc=du_acc,
                                    input_precision="ieee",
                                    out_dtype=tl.float32,
                                )
                            else:
                                du_acc = tl.dot(dz_mm2, wu_tile, acc=du_acc, out_dtype=tl.float32)

            if NEEDS_DAI or NEEDS_DWD:
                da = tl.where(
                    n_mask[:, None] & r_mask[None, :],
                    du_acc * (sig_a * (1.0 + a * (1.0 - sig_a))),
                    0.0,
                )
                da_mm = da if USE_IEEE else da.to(WD_ptr.dtype.element_ty)
                for d_start in range(0, D, BLOCK_D):
                    d_offs = d_start + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < D
                    if NEEDS_DAI:
                        wd_tile = tl.load(
                            WD_ptr + r_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                            mask=r_mask[:, None] & d_mask[None, :],
                            other=0.0,
                        )
                        if USE_IEEE:
                            dai_tile = tl.dot(
                                da_mm.to(tl.float32),
                                wd_tile.to(tl.float32),
                                input_precision="ieee",
                                out_dtype=tl.float32,
                            )
                        else:
                            dai_tile = tl.dot(da_mm, wd_tile, out_dtype=tl.float32)
                        tl.store(
                            DAI_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                            dai_tile.to(DAI_ptr.dtype.element_ty),
                            mask=n_mask[:, None] & d_mask[None, :],
                        )
                    if NEEDS_DWD:
                        ai_tile = tl.load(
                            AI_ptr + n_offs[:, None].to(tl.int64) * D + d_offs[None, :],
                            mask=n_mask[:, None] & d_mask[None, :],
                            other=0.0,
                        )
                        if USE_IEEE:
                            dwd_blk = tl.dot(
                                tl.trans(da_mm.to(tl.float32)),
                                ai_tile.to(tl.float32),
                                input_precision="ieee",
                                out_dtype=tl.float32,
                            )
                        else:
                            dwd_blk = tl.dot(tl.trans(da_mm), ai_tile, out_dtype=tl.float32)
                        dwd_ptrs = (
                            DWD_PART_ptr
                            + (pid_i64 * R + r_offs[:, None].to(tl.int64)) * D
                            + d_offs[None, :]
                        )
                        dwd_prev = tl.load(dwd_ptrs, mask=r_mask[:, None] & d_mask[None, :], other=0.0)
                        tl.store(dwd_ptrs, dwd_prev + dwd_blk, mask=r_mask[:, None] & d_mask[None, :])

        if NEEDS_DS:
            if USE_SOFTPLUS:
                tl.store(DS_PART_ptr + pid_i64, ds_acc * tl.sigmoid(s_raw))
            else:
                tl.store(DS_PART_ptr + pid_i64, tl.where(scale_active, ds_acc, 0.0))


@torch.library.custom_op("looped_engram::deltaloop_channel_gate_fwd", mutates_args=())
def _deltaloop_channel_gate_fwd_op(
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = attn_out.shape
    D = orig_shape[-1]
    R = w_down.shape[0]
    device = attn_out.device
    same_cuda = (
        attn_out.is_cuda
        and attn_in.device == device
        and w_down.device == device
        and w_up.device == device
        and b_up.device == device
        and delta_loop_scale.device == device
    )
    use_triton = (
        HAS_TRITON
        and same_cuda
        and attn_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and R > 0
        and R <= 64
        and D > 0
    )
    if not use_triton:
        return _deltaloop_gate_fwd_ref(
            attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale,
            use_softplus=bool(use_softplus),
        )

    ao_2d = attn_out.reshape(-1, D).contiguous()
    ai_2d = attn_in.reshape(-1, D).contiguous()
    N = ao_2d.shape[0]
    mm_dtype = ao_2d.dtype
    # P1-5: keep FP32 weights / IEEE GEMM when master weights are FP32 (matching the
    # FP32 reference semantics); BF16 production weights stay on the fast tensor-core path.
    use_ieee = (
        mm_dtype == torch.float32
        or w_down.dtype == torch.float32
        or w_up.dtype == torch.float32
    )
    if use_ieee:
        wd_c = w_down.to(torch.float32).contiguous()
        wu_c = w_up.to(torch.float32).contiguous()
    else:
        wd_c = (w_down if w_down.dtype == mm_dtype else w_down.to(mm_dtype)).contiguous()
        wu_c = (w_up if w_up.dtype == mm_dtype else w_up.to(mm_dtype)).contiguous()
    bu_c = b_up.contiguous()
    s_c = delta_loop_scale.reshape(()).contiguous()

    y_2d = torch.empty_like(ao_2d)
    a_saved = torch.empty((N, R), dtype=torch.float32, device=device)
    if N > 0:
        block_n = 32
        block_d = 128 if D >= 128 else max(16, triton.next_power_of_2(D))
        block_r = max(16, triton.next_power_of_2(R))
        grid = (triton.cdiv(N, block_n),)
        _deltaloop_gate_fwd_kernel[grid](
            ao_2d,
            ai_2d,
            wd_c,
            wu_c,
            bu_c,
            s_c,
            y_2d,
            a_saved,
            N,
            D,
            R,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            USE_IEEE=use_ieee,
            USE_SOFTPLUS=bool(use_softplus),
            num_warps=4,
        )
    return y_2d.view(orig_shape), a_saved


@_deltaloop_channel_gate_fwd_op.register_fake
def _deltaloop_channel_gate_fwd_fake(
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = attn_out.shape[-1]
    N = attn_out.numel() // D if D > 0 else 0
    R = w_down.shape[0]
    return (
        torch.empty_like(attn_out, memory_format=torch.contiguous_format),
        torch.empty(
            (N, R),
            dtype=torch.float64 if attn_out.dtype == torch.float64 else torch.float32,
            device=attn_out.device,
        ),
    )


def _deltaloop_gate_bwd_prog_count(num_n_blocks: int, device: torch.device) -> int:
    """[B4] SM-aware DeltaLoop gate-bwd grid cap (fallback 128 CTAs if SM query fails)."""
    try:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        sm_count = 0
    target = max(128, 2 * sm_count) if sm_count > 0 else 128
    return max(1, min(int(num_n_blocks), target))


@torch.library.custom_op("looped_engram::deltaloop_channel_gate_bwd", mutates_args=())
def _deltaloop_channel_gate_bwd_op(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    a_saved: torch.Tensor,
    needs_dao: bool,
    needs_dai: bool,
    needs_dwd: bool,
    needs_dwu: bool,
    needs_dbu: bool,
    needs_ds: bool,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = attn_out.shape
    D = orig_shape[-1]
    R = w_down.shape[0]
    device = attn_out.device
    same_cuda = (
        attn_out.is_cuda
        and dy.device == device
        and attn_in.device == device
        and w_down.device == device
        and w_up.device == device
        and b_up.device == device
        and delta_loop_scale.device == device
        and a_saved.device == device
    )
    use_triton = (
        HAS_TRITON
        and same_cuda
        and attn_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and R > 0
        and R <= 64
        and D > 0
    )
    if not use_triton:
        return _deltaloop_gate_bwd_ref(
            dy, attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, a_saved,
            needs_dao, needs_dai, needs_dwd, needs_dwu, needs_dbu, needs_ds,
            use_softplus=bool(use_softplus),
        )

    ao_2d = attn_out.reshape(-1, D).contiguous()
    ai_2d = attn_in.reshape(-1, D).contiguous()
    dy_2d = dy.reshape(-1, D).contiguous()
    N = ao_2d.shape[0]
    if N == 0:
        return (
            torch.zeros_like(attn_out) if needs_dao else torch.empty((0,), dtype=attn_out.dtype, device=device),
            torch.zeros_like(attn_in) if needs_dai else torch.empty((0,), dtype=attn_in.dtype, device=device),
            torch.zeros_like(w_down) if needs_dwd else torch.empty((0,), dtype=w_down.dtype, device=device),
            torch.zeros_like(w_up) if needs_dwu else torch.empty((0,), dtype=w_up.dtype, device=device),
            torch.zeros_like(b_up) if needs_dbu else torch.empty((0,), dtype=b_up.dtype, device=device),
            torch.zeros_like(delta_loop_scale) if needs_ds else torch.empty((0,), dtype=delta_loop_scale.dtype, device=device),
        )

    mm_dtype = ao_2d.dtype
    use_ieee = (
        mm_dtype == torch.float32
        or w_down.dtype == torch.float32
        or w_up.dtype == torch.float32
    )
    if use_ieee:
        wd_c = w_down.to(torch.float32).contiguous()
        wu_c = w_up.to(torch.float32).contiguous()
    else:
        wd_c = (w_down if w_down.dtype == mm_dtype else w_down.to(mm_dtype)).contiguous()
        wu_c = (w_up if w_up.dtype == mm_dtype else w_up.to(mm_dtype)).contiguous()
    bu_c = b_up.contiguous()
    s_c = delta_loop_scale.reshape(()).contiguous()
    a_c = a_saved.contiguous()

    block_n = 32
    block_d = 128 if D >= 128 else max(16, triton.next_power_of_2(D))
    block_r = max(16, triton.next_power_of_2(R))
    num_n_blocks = triton.cdiv(N, block_n)
    num_progs = _deltaloop_gate_bwd_prog_count(num_n_blocks, device)

    dao = torch.empty_like(ao_2d) if needs_dao else torch.empty((1,), dtype=attn_out.dtype, device=device)
    dai = torch.empty_like(ai_2d) if needs_dai else torch.empty((1,), dtype=attn_in.dtype, device=device)
    dwd_part = torch.zeros((num_progs, R, D), dtype=torch.float32, device=device) if needs_dwd else torch.empty((1,), dtype=torch.float32, device=device)
    dwu_part = torch.zeros((num_progs, D, R), dtype=torch.float32, device=device) if needs_dwu else torch.empty((1,), dtype=torch.float32, device=device)
    dbu_part = torch.zeros((num_progs, D), dtype=torch.float32, device=device) if needs_dbu else torch.empty((1,), dtype=torch.float32, device=device)
    ds_part = torch.empty((num_progs,), dtype=torch.float32, device=device) if needs_ds else torch.empty((1,), dtype=torch.float32, device=device)

    _deltaloop_gate_bwd_kernel[(num_progs,)](
        dy_2d,
        ao_2d,
        ai_2d,
        wd_c,
        wu_c,
        bu_c,
        s_c,
        a_c,
        dao,
        dai,
        dwd_part,
        dwu_part,
        dbu_part,
        ds_part,
        N,
        D,
        R,
        num_n_blocks,
        num_progs,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        USE_IEEE=use_ieee,
        NEEDS_DAO=bool(needs_dao),
        NEEDS_DAI=bool(needs_dai),
        NEEDS_DWD=bool(needs_dwd),
        NEEDS_DWU=bool(needs_dwu),
        NEEDS_DBU=bool(needs_dbu),
        NEEDS_DS=bool(needs_ds),
        USE_SOFTPLUS=bool(use_softplus),
        num_warps=4,
    )
    return (
        dao.view(orig_shape) if needs_dao else torch.empty((0,), dtype=attn_out.dtype, device=device),
        dai.view(orig_shape) if needs_dai else torch.empty((0,), dtype=attn_in.dtype, device=device),
        dwd_part.sum(dim=0).to(dtype=w_down.dtype).contiguous() if needs_dwd else torch.empty((0,), dtype=w_down.dtype, device=device),
        dwu_part.sum(dim=0).to(dtype=w_up.dtype).contiguous() if needs_dwu else torch.empty((0,), dtype=w_up.dtype, device=device),
        dbu_part.sum(dim=0).to(dtype=b_up.dtype).contiguous() if needs_dbu else torch.empty((0,), dtype=b_up.dtype, device=device),
        ds_part.sum().to(dtype=delta_loop_scale.dtype).reshape(delta_loop_scale.shape) if needs_ds else torch.empty((0,), dtype=delta_loop_scale.dtype, device=device),
    )


@_deltaloop_channel_gate_bwd_op.register_fake
def _deltaloop_channel_gate_bwd_fake(
    dy: torch.Tensor,
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    a_saved: torch.Tensor,
    needs_dao: bool,
    needs_dai: bool,
    needs_dwd: bool,
    needs_dwu: bool,
    needs_dbu: bool,
    needs_ds: bool,
    use_softplus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(attn_out, memory_format=torch.contiguous_format) if needs_dao else torch.empty((0,), dtype=attn_out.dtype, device=attn_out.device),
        torch.empty_like(attn_in, memory_format=torch.contiguous_format) if needs_dai else torch.empty((0,), dtype=attn_in.dtype, device=attn_in.device),
        torch.empty_like(w_down, memory_format=torch.contiguous_format) if needs_dwd else torch.empty((0,), dtype=w_down.dtype, device=w_down.device),
        torch.empty_like(w_up, memory_format=torch.contiguous_format) if needs_dwu else torch.empty((0,), dtype=w_up.dtype, device=w_up.device),
        torch.empty_like(b_up, memory_format=torch.contiguous_format) if needs_dbu else torch.empty((0,), dtype=b_up.dtype, device=b_up.device),
        torch.empty_like(delta_loop_scale, memory_format=torch.contiguous_format) if needs_ds else torch.empty((0,), dtype=delta_loop_scale.dtype, device=delta_loop_scale.device),
    )


def _deltaloop_channel_gate_setup_context(ctx, inputs, output):
    attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, use_softplus = inputs
    _, a_saved = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, a_saved)
    ctx.use_softplus = bool(use_softplus)


def _deltaloop_channel_gate_backward(ctx, dy, _grad_a):
    attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, a_saved = ctx.saved_tensors
    needs_dao = bool(ctx.needs_input_grad[0])
    needs_dai = bool(ctx.needs_input_grad[1])
    needs_dwd = bool(ctx.needs_input_grad[2])
    needs_dwu = bool(ctx.needs_input_grad[3])
    needs_dbu = bool(ctx.needs_input_grad[4])
    needs_ds = bool(ctx.needs_input_grad[5])
    if dy is None or not (needs_dao or needs_dai or needs_dwd or needs_dwu or needs_dbu or needs_ds):
        return (None,) * 7
    d_ao, d_ai, d_wd, d_wu, d_bu, d_s = _deltaloop_channel_gate_bwd_op(
        dy, attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, a_saved,
        needs_dao, needs_dai, needs_dwd, needs_dwu, needs_dbu, needs_ds,
        ctx.use_softplus,
    )
    return (
        d_ao if needs_dao else None,
        d_ai if needs_dai else None,
        d_wd if needs_dwd else None,
        d_wu if needs_dwu else None,
        d_bu if needs_dbu else None,
        d_s if needs_ds else None,
        None,
    )


_deltaloop_channel_gate_fwd_op.register_autograd(
    _deltaloop_channel_gate_backward, setup_context=_deltaloop_channel_gate_setup_context
)


def fused_deltaloop_channel_gate(
    attn_out: torch.Tensor,
    attn_in: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    b_up: torch.Tensor,
    delta_loop_scale: torch.Tensor,
    *,
    use_softplus: bool = False,
) -> torch.Tensor:
    """Fused DeltaLoop rank-16 channel gate (zero-graph-break custom_op + Triton row kernel).

    Computes `attn_out * (2 * sigmoid(W_up(silu(W_down(attn_in))) + b_up)) * s`
    where `s = softplus(scale)` if `use_softplus` else `clamp(scale, 0, 2)`.
    """
    y, _ = _deltaloop_channel_gate_fwd_op(
        attn_out, attn_in, w_down, w_up, b_up, delta_loop_scale, bool(use_softplus)
    )
    return y


# ---------------------------------------------------------------------------
# A4: Fused post_ffn_norm + (optional OLT) + residual_add + next RMSNorm
#   WITH exact rms(d) reduction:
#     rstd_d = rsqrt(mean(u^2) + post_eps)
#     d      = u * rstd_d * post_weight
#     h      = z + (d - (<d, z> / (||z||^2 + olt_eps)) * z)   [if use_olt else z + d]
#     y      = rms_norm(h, next_weight, norm_eps)
#   Eliminates standalone post_ffn_norm HBM write+read (~2.1 GB fwd + ~2.1 GB bwd).
# ---------------------------------------------------------------------------


def _post_norm_add_rms_norm_fwd_ref(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    use_olt: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    zf = z.to(c_dtype)
    wd = post_weight.to(c_dtype)

    # Exact rms(d) reduction over last dim!
    rstd_d = torch.rsqrt(uf.pow(2).mean(dim=-1) + float(post_eps))
    d_f = uf * rstd_d.unsqueeze(-1) * wd
    if use_olt:
        dot = (d_f * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
        coeff = dot / z_sq
        h_f = zf + d_f - coeff * zf
    else:
        h_f = zf + d_f
    if sphere_retract:
        rstd_h = torch.rsqrt(h_f.pow(2).mean(dim=-1) + float(norm_eps))
        u_hat = h_f * rstd_h.unsqueeze(-1)
        h_out = u_hat.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
        if has_weight:
            y = (u_hat * next_weight.to(c_dtype)).to(dtype=u.dtype).contiguous()
        else:
            y = torch.empty((0,), dtype=u.dtype, device=u.device)
        return y, h_out, rstd_d.to(rstd_dtype).contiguous(), rstd_h.to(rstd_dtype).contiguous()

    h_out = h_f.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
    h_r = h_out.to(c_dtype)
    rstd_h = torch.rsqrt(h_r.pow(2).mean(dim=-1) + float(norm_eps))
    if has_weight:
        y = (h_r * rstd_h.unsqueeze(-1) * next_weight.to(c_dtype)).to(dtype=u.dtype).contiguous()
    else:
        y = torch.empty((0,), dtype=u.dtype, device=u.device)
    return y, h_out, rstd_d.to(rstd_dtype).contiguous(), rstd_h.to(rstd_dtype).contiguous()


def _post_norm_add_rms_norm_bwd_ref(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    use_olt: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    zf = z.to(c_dtype)
    wd = post_weight.to(c_dtype)
    rstd_d_u = rstd_d.to(c_dtype).unsqueeze(-1)
    rstd_h_u = rstd_h.to(c_dtype).unsqueeze(-1)
    reduce_dims = tuple(range(uf.ndim - 1))

    d_f = uf * rstd_d_u * wd
    if use_olt:
        dot = (d_f * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
        coeff = dot / z_sq
        z_new = zf + d_f - coeff * zf
    else:
        dot = None
        z_sq = None
        coeff = None
        z_new = zf + d_f

    if sphere_retract:
        u_hat = z_new * rstd_h_u
        g_u = torch.zeros_like(u_hat)
        if has_dy:
            dy_f = dy.to(c_dtype)
            if has_weight:
                dwh = (
                    (dy_f * u_hat).sum(dim=reduce_dims).to(dtype=next_weight.dtype).contiguous()
                    if needs_dwh
                    else torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
                )
                g_u = g_u + dy_f * next_weight.to(c_dtype)
            else:
                dwh = torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
                g_u = g_u + dy_f
        else:
            dwh = (
                torch.zeros_like(next_weight)
                if (needs_dwh and has_weight)
                else torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
            )
        if has_dh_in:
            g_u = g_u + dh_in.to(c_dtype)
        dot_u = (g_u * u_hat).sum(dim=-1, keepdim=True) / float(D)
        dh = rstd_h_u * (g_u - dot_u * u_hat)
    else:
        h_r = h_out.to(c_dtype)
        if has_dy:
            dy_f = dy.to(c_dtype)
            if has_weight:
                wh = next_weight.to(c_dtype)
                dwh = (
                    (dy_f * h_r * rstd_h_u).sum(dim=reduce_dims).to(dtype=next_weight.dtype).contiguous()
                    if needs_dwh
                    else torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
                )
                dyw = dy_f * wh
            else:
                dwh = torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
                dyw = dy_f
            dot_h = (dyw * h_r).sum(dim=-1, keepdim=True) / float(D)
            dh = rstd_h_u * (dyw - h_r * (rstd_h_u * rstd_h_u * dot_h))
        else:
            dwh = (
                torch.zeros_like(next_weight)
                if (needs_dwh and has_weight)
                else torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device)
            )
            dh = torch.zeros_like(h_r)
        if has_dh_in:
            dh = dh + dh_in.to(c_dtype)

    if use_olt:
        assert z_sq is not None and coeff is not None
        gz = (dh * zf).sum(dim=-1, keepdim=True)
        dd = dh - zf * (gz / z_sq)
        dz_f = dh * (1.0 - coeff) - gz * (d_f - 2.0 * coeff * zf) / z_sq
    else:
        dd = dh
        dz_f = dh

    if needs_dwd:
        dwd = (dd * uf * rstd_d_u).sum(dim=reduce_dims).to(dtype=post_weight.dtype).contiguous()
    else:
        dwd = torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)

    if needs_du:
        ddw = dd * wd
        dot_u_in = (ddw * uf).sum(dim=-1, keepdim=True) / float(D)
        du_f = rstd_d_u * (ddw - uf * (rstd_d_u * rstd_d_u * dot_u_in))
        du = du_f.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
    else:
        du = torch.empty((0,), dtype=u.dtype, device=u.device)

    if needs_dz:
        dz = dz_f.to(dtype=z.dtype).clone(memory_format=torch.contiguous_format)
    else:
        dz = torch.empty((0,), dtype=z.dtype, device=z.device)

    return du, dz, dwd, dwh


if HAS_TRITON:

    @triton.jit
    def _post_norm_add_rms_norm_fwd_kernel(
        U_ptr,
        Z_ptr,
        WD_ptr,
        WH_ptr,
        Y_ptr,
        H_OUT_ptr,
        RSTD_D_ptr,
        RSTD_H_ptr,
        N,
        D,
        inv_d,
        post_eps,
        olt_eps,
        norm_eps,
        stride_u,
        stride_z,
        stride_y,
        stride_h,
        BLOCK_D: tl.constexpr,
        USE_OLT: tl.constexpr,
        HAS_WEIGHT: tl.constexpr = True,
        SPHERE_RETRACT: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        u = tl.load(U_ptr + row * stride_u + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        z = tl.load(Z_ptr + row * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wd = tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        # Exact rms(d) reduction for post_ffn_norm
        sum_sq_u = tl.sum(u * u, axis=0)
        rstd_d = tl.rsqrt(sum_sq_u * inv_d + post_eps)
        tl.store(RSTD_D_ptr + row, rstd_d)
        d = u * rstd_d * wd

        if USE_OLT:
            dot = tl.sum(d * z, axis=0)
            z_sq = tl.sum(z * z, axis=0) + olt_eps
            coeff = dot / z_sq
            h_f = z + d - coeff * z
        else:
            h_f = z + d

        if SPHERE_RETRACT:
            rstd_h = tl.rsqrt(tl.sum(h_f * h_f, axis=0) * inv_d + norm_eps)
            tl.store(RSTD_H_ptr + row, rstd_h)
            u_hat = h_f * rstd_h
            tl.store(H_OUT_ptr + row * stride_h + d_offs, u_hat.to(H_OUT_ptr.dtype.element_ty), mask=d_mask)
            if HAS_WEIGHT:
                wh = tl.load(WH_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (u_hat * wh).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)
        else:
            h_cast = h_f.to(H_OUT_ptr.dtype.element_ty)
            tl.store(H_OUT_ptr + row * stride_h + d_offs, h_cast, mask=d_mask)

            h_rounded = h_cast.to(tl.float32)
            sum_sq_h = tl.sum(h_rounded * h_rounded, axis=0)
            rstd_h = tl.rsqrt(sum_sq_h * inv_d + norm_eps)
            tl.store(RSTD_H_ptr + row, rstd_h)
            if HAS_WEIGHT:
                wh = tl.load(WH_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y = (h_rounded * rstd_h * wh).to(Y_ptr.dtype.element_ty)
                tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _post_norm_add_rms_norm_bwd_kernel(
        U_ptr,
        Z_ptr,
        H_ptr,
        WD_ptr,
        WH_ptr,
        RSTD_D_ptr,
        RSTD_H_ptr,
        DY_ptr,
        DH_IN_ptr,
        DU_ptr,
        DZ_ptr,
        DWD_PART_ptr,
        DWH_PART_ptr,
        N,
        D,
        inv_d,
        olt_eps,
        NUM_PROGS,
        stride_u,
        stride_z,
        stride_h,
        stride_dy,
        stride_dhin,
        stride_du,
        stride_dz,
        BLOCK_D: tl.constexpr,
        USE_OLT: tl.constexpr,
        HAS_DY: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DU: tl.constexpr,
        NEEDS_DZ: tl.constexpr,
        NEEDS_DWD: tl.constexpr,
        NEEDS_DWH: tl.constexpr,
        HAS_WEIGHT: tl.constexpr = True,
        SPHERE_RETRACT: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        wd = tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wh = (
            tl.load(WH_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT
            else tl.zeros([BLOCK_D], dtype=tl.float32)
        )
        dwd_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwh_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            row_i64 = row.to(tl.int64)
            if SPHERE_RETRACT:
                rstd_d = tl.load(RSTD_D_ptr + row_i64)
                rstd_h = tl.load(RSTD_H_ptr + row_i64)
                u = tl.load(U_ptr + row_i64 * stride_u + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                z = tl.load(Z_ptr + row_i64 * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                d = u * rstd_d * wd
                if USE_OLT:
                    dot = tl.sum(d * z, axis=0)
                    z_sq = tl.sum(z * z, axis=0) + olt_eps
                    coeff = dot / z_sq
                    z_new = z + d - coeff * z
                else:
                    z_sq = 1.0
                    coeff = 0.0
                    z_new = z + d
                u_hat = z_new * rstd_h
                g_u = tl.zeros([BLOCK_D], dtype=tl.float32)
                if HAS_DY:
                    dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    if HAS_WEIGHT:
                        if NEEDS_DWH:
                            dwh_acc = dwh_acc + dy_f * u_hat
                        g_u = g_u + dy_f * wh
                    else:
                        g_u = g_u + dy_f
                if HAS_DH_IN:
                    dh_in = tl.load(
                        DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    g_u = g_u + dh_in
                dot_u = tl.sum(g_u * u_hat, axis=0) * inv_d
                dh = rstd_h * (g_u - dot_u * u_hat)

                if NEEDS_DU or NEEDS_DZ or NEEDS_DWD:
                    if USE_OLT:
                        gz = tl.sum(dh * z, axis=0)
                        dd = dh - z * (gz / z_sq)
                        if NEEDS_DZ:
                            dz = dh * (1.0 - coeff) - gz * (d - 2.0 * coeff * z) / z_sq
                            tl.store(
                                DZ_ptr + row_i64 * stride_dz + d_offs,
                                dz.to(DZ_ptr.dtype.element_ty),
                                mask=d_mask,
                            )
                    else:
                        dd = dh
                        if NEEDS_DZ:
                            tl.store(
                                DZ_ptr + row_i64 * stride_dz + d_offs,
                                dh.to(DZ_ptr.dtype.element_ty),
                                mask=d_mask,
                            )
                    if NEEDS_DWD:
                        dwd_acc = dwd_acc + dd * u * rstd_d
                    if NEEDS_DU:
                        ddw = dd * wd
                        dot_u_in = tl.sum(ddw * u, axis=0) * inv_d
                        du = rstd_d * (ddw - u * (rstd_d * rstd_d * dot_u_in))
                        tl.store(
                            DU_ptr + row_i64 * stride_du + d_offs,
                            du.to(DU_ptr.dtype.element_ty),
                            mask=d_mask,
                        )
            else:
                dh = tl.zeros([BLOCK_D], dtype=tl.float32)
                if HAS_DY:
                    rstd_h = tl.load(RSTD_H_ptr + row_i64)
                    h_f = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    if NEEDS_DWH and HAS_WEIGHT:
                        dwh_acc = dwh_acc + dy_f * h_f * rstd_h
                    dyw = dy_f * wh if HAS_WEIGHT else dy_f
                    dot_h = tl.sum(dyw * h_f, axis=0) * inv_d
                    dh = rstd_h * (dyw - h_f * (rstd_h * rstd_h * dot_h))
                if HAS_DH_IN:
                    dh_in = tl.load(
                        DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    dh = dh + dh_in

                if NEEDS_DU or NEEDS_DZ or NEEDS_DWD:
                    rstd_d = tl.load(RSTD_D_ptr + row_i64)
                    u = tl.load(U_ptr + row_i64 * stride_u + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    if USE_OLT:
                        d = u * rstd_d * wd
                        z = tl.load(Z_ptr + row_i64 * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        dot = tl.sum(d * z, axis=0)
                        z_sq = tl.sum(z * z, axis=0) + olt_eps
                        coeff = dot / z_sq
                        gz = tl.sum(dh * z, axis=0)
                        dd = dh - z * (gz / z_sq)
                        if NEEDS_DZ:
                            dz = dh * (1.0 - coeff) - gz * (d - 2.0 * coeff * z) / z_sq
                            tl.store(
                                DZ_ptr + row_i64 * stride_dz + d_offs,
                                dz.to(DZ_ptr.dtype.element_ty),
                                mask=d_mask,
                            )
                    else:
                        dd = dh
                        if NEEDS_DZ:
                            tl.store(
                                DZ_ptr + row_i64 * stride_dz + d_offs,
                                dh.to(DZ_ptr.dtype.element_ty),
                                mask=d_mask,
                            )

                    if NEEDS_DWD:
                        dwd_acc = dwd_acc + dd * u * rstd_d
                    if NEEDS_DU:
                        ddw = dd * wd
                        dot_u_in = tl.sum(ddw * u, axis=0) * inv_d
                        du = rstd_d * (ddw - u * (rstd_d * rstd_d * dot_u_in))
                        tl.store(
                            DU_ptr + row_i64 * stride_du + d_offs,
                            du.to(DU_ptr.dtype.element_ty),
                            mask=d_mask,
                        )

        if NEEDS_DWD:
            tl.store(DWD_PART_ptr + pid_i64 * D + d_offs, dwd_acc, mask=d_mask)
        if NEEDS_DWH and HAS_WEIGHT and HAS_DY:
            tl.store(DWH_PART_ptr + pid_i64 * D + d_offs, dwh_acc, mask=d_mask)


@torch.library.custom_op("looped_engram::post_norm_add_rms_norm_fwd", mutates_args=())
def _post_norm_add_rms_norm_fwd_op(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    use_olt: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    if D <= 0:
        raise ValueError(f"fused_post_norm_add_rms_norm requires D > 0, got {D}")
    if u.shape != z.shape:
        raise ValueError(f"shape mismatch: u={tuple(u.shape)} vs z={tuple(z.shape)}")
    if post_weight.shape != (D,) or (has_weight and next_weight.shape != (D,)):
        raise ValueError(f"weight shape mismatch for D={D}")
    same_cuda = (
        u.is_cuda
        and z.device == u.device
        and post_weight.device == u.device
        and ((not has_weight) or next_weight.device == u.device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D > 1024
        or u.dtype == torch.float64
        or z.dtype == torch.float64
        or post_weight.dtype == torch.float64
        or (has_weight and next_weight.dtype == torch.float64)
    ):
        return _post_norm_add_rms_norm_fwd_ref(
            u, z, post_weight, next_weight, post_eps, olt_eps, norm_eps,
            bool(use_olt), has_weight=bool(has_weight), sphere_retract=bool(sphere_retract),
        )

    orig_shape = u.shape
    u_2d = u.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    device = u.device
    wd_c = post_weight.contiguous()
    wh_c = next_weight.contiguous() if has_weight else torch.empty((1,), dtype=u.dtype, device=device)
    N = u_2d.shape[0]

    y_2d = torch.empty_like(u_2d) if has_weight else torch.empty((1,), dtype=u.dtype, device=device)
    h_2d = torch.empty_like(u_2d)
    rstd_d = torch.empty((N,), dtype=torch.float32, device=device)
    rstd_h = torch.empty((N,), dtype=torch.float32, device=device)
    if N > 0:
        _post_norm_add_rms_norm_fwd_kernel[(N,)](
            u_2d,
            z_2d,
            wd_c,
            wh_c,
            y_2d,
            h_2d,
            rstd_d,
            rstd_h,
            N,
            D,
            1.0 / float(D),
            float(post_eps),
            float(olt_eps),
            float(norm_eps),
            u_2d.stride(0),
            z_2d.stride(0),
            y_2d.stride(0) if has_weight else 0,
            h_2d.stride(0),
            BLOCK_D=1024,
            USE_OLT=bool(use_olt),
            HAS_WEIGHT=bool(has_weight),
            SPHERE_RETRACT=bool(sphere_retract),
            num_warps=4,
        )
    y_out = y_2d.view(orig_shape) if has_weight else torch.empty((0,), dtype=u.dtype, device=device)
    return (
        y_out,
        h_2d.view(orig_shape),
        rstd_d.view(orig_shape[:-1]),
        rstd_h.view(orig_shape[:-1]),
    )


@_post_norm_add_rms_norm_fwd_op.register_fake
def _post_norm_add_rms_norm_fwd_fake(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    use_olt: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rstd_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format)
        if has_weight
        else torch.empty((0,), dtype=u.dtype, device=u.device),
        torch.empty_like(u, memory_format=torch.contiguous_format),
        torch.empty(u.shape[:-1], dtype=rstd_dtype, device=u.device),
        torch.empty(u.shape[:-1], dtype=rstd_dtype, device=u.device),
    )


@torch.library.custom_op("looped_engram::post_norm_add_rms_norm_bwd", mutates_args=())
def _post_norm_add_rms_norm_bwd_op(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    use_olt: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    device = u.device
    same_cuda = (
        u.is_cuda
        and z.device == device
        and (sphere_retract or h_out.device == device)
        and post_weight.device == device
        and ((not has_weight) or next_weight.device == device)
        and rstd_d.device == device
        and rstd_h.device == device
        and ((not has_dy) or dy.device == device)
        and ((not has_dh_in) or dh_in.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or u.dtype == torch.float64
        or z.dtype == torch.float64
        or post_weight.dtype == torch.float64
        or (has_weight and next_weight.dtype == torch.float64)
        or rstd_d.dtype == torch.float64
        or rstd_h.dtype == torch.float64
    ):
        return _post_norm_add_rms_norm_bwd_ref(
            dy, dh_in, u, z, h_out, post_weight, next_weight, rstd_d, rstd_h,
            olt_eps, bool(use_olt), bool(has_dy), bool(has_dh_in),
            bool(needs_du), bool(needs_dz), bool(needs_dwd), bool(needs_dwh),
            has_weight=bool(has_weight), sphere_retract=bool(sphere_retract),
        )

    orig_shape = u.shape
    u_2d = u.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    h_2d = (
        torch.empty((1,), dtype=u.dtype, device=device)
        if sphere_retract
        else h_out.reshape(-1, D).contiguous()
    )
    wd_c = post_weight.contiguous()
    wh_c = next_weight.contiguous() if has_weight else torch.empty((1,), dtype=u.dtype, device=device)
    rstd_d_1d = rstd_d.reshape(-1).contiguous()
    rstd_h_1d = rstd_h.reshape(-1).contiguous()
    N = u_2d.shape[0]
    if N == 0:
        return (
            torch.zeros_like(u) if needs_du else torch.empty((0,), dtype=u.dtype, device=device),
            torch.zeros_like(z) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device),
            torch.zeros_like(post_weight) if needs_dwd else torch.empty((0,), dtype=post_weight.dtype, device=device),
            torch.zeros_like(next_weight) if (needs_dwh and has_weight) else torch.empty((0,), dtype=next_weight.dtype, device=device),
        )

    if has_dy:
        dy_2d = dy.reshape(-1, D).contiguous()
        stride_dy = dy_2d.stride(0)
    else:
        dy_2d = torch.empty((1,), dtype=u.dtype, device=device)
        stride_dy = 0
    if has_dh_in:
        dhin_2d = dh_in.reshape(-1, D).contiguous()
        stride_dhin = dhin_2d.stride(0)
    else:
        dhin_2d = torch.empty((1,), dtype=u.dtype, device=device)
        stride_dhin = 0

    du_2d = torch.empty_like(u_2d) if needs_du else torch.empty((1,), dtype=u.dtype, device=device)
    dz_2d = torch.empty_like(z_2d) if needs_dz else torch.empty((1,), dtype=z.dtype, device=device)
    num_progs = min(N, _get_add_rms_max_progs(device))
    dwd_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if needs_dwd
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    eff_needs_dwh = bool(needs_dwh and has_weight and has_dy)
    dwh_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if eff_needs_dwh
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    _post_norm_add_rms_norm_bwd_kernel[(num_progs,)](
        u_2d,
        z_2d,
        h_2d,
        wd_c,
        wh_c,
        rstd_d_1d,
        rstd_h_1d,
        dy_2d,
        dhin_2d,
        du_2d,
        dz_2d,
        dwd_part,
        dwh_part,
        N,
        D,
        1.0 / float(D),
        float(olt_eps),
        num_progs,
        u_2d.stride(0),
        z_2d.stride(0),
        0 if sphere_retract else h_2d.stride(0),
        stride_dy,
        stride_dhin,
        du_2d.stride(0) if needs_du else 0,
        dz_2d.stride(0) if needs_dz else 0,
        BLOCK_D=1024,
        USE_OLT=bool(use_olt),
        HAS_DY=bool(has_dy),
        HAS_DH_IN=bool(has_dh_in),
        NEEDS_DU=bool(needs_du),
        NEEDS_DZ=bool(needs_dz),
        NEEDS_DWD=bool(needs_dwd),
        NEEDS_DWH=eff_needs_dwh,
        HAS_WEIGHT=bool(has_weight),
        SPHERE_RETRACT=bool(sphere_retract),
        num_warps=4,
    )
    du_out = du_2d.view(orig_shape) if needs_du else torch.empty((0,), dtype=u.dtype, device=device)
    dz_out = dz_2d.view(orig_shape) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device)
    dwd_out = (
        dwd_part.sum(dim=0).to(dtype=post_weight.dtype).contiguous()
        if needs_dwd
        else torch.empty((0,), dtype=post_weight.dtype, device=device)
    )
    if needs_dwh and has_weight:
        dwh_out = (
            dwh_part.sum(dim=0).to(dtype=next_weight.dtype).contiguous()
            if has_dy
            else torch.zeros_like(next_weight)
        )
    else:
        dwh_out = torch.empty((0,), dtype=next_weight.dtype, device=device)
    return du_out, dz_out, dwd_out, dwh_out


@_post_norm_add_rms_norm_bwd_op.register_fake
def _post_norm_add_rms_norm_bwd_fake(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    use_olt: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    has_weight: bool = True,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format) if needs_du else torch.empty((0,), dtype=u.dtype, device=u.device),
        torch.empty_like(z, memory_format=torch.contiguous_format) if needs_dz else torch.empty((0,), dtype=z.dtype, device=z.device),
        torch.empty_like(post_weight, memory_format=torch.contiguous_format) if needs_dwd else torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device),
        torch.empty_like(next_weight, memory_format=torch.contiguous_format) if (needs_dwh and has_weight) else torch.empty((0,), dtype=next_weight.dtype, device=next_weight.device),
    )


def _post_norm_add_rms_norm_setup_context(ctx, inputs, output):
    u, z, post_weight, next_weight, _, olt_eps, _, use_olt, has_weight, sphere_retract = inputs
    _, h_out, rstd_d, rstd_h = output
    ctx.set_materialize_grads(False)
    # Keep `h_out` saved when `sphere_retract=False` (preserving existing test invariants);
    # drop `h_out` save when `sphere_retract=True` (recomputed in-register in backward).
    h_saved = torch.empty((0,), dtype=u.dtype, device=u.device) if sphere_retract else h_out
    ctx.save_for_backward(u, z, h_saved, post_weight, next_weight, rstd_d, rstd_h)
    ctx.olt_eps = float(olt_eps)
    ctx.use_olt = bool(use_olt)
    ctx.has_weight = bool(has_weight)
    ctx.sphere_retract = bool(sphere_retract)


def _post_norm_add_rms_norm_backward(ctx, dy, dh_in, _grad_rd, _grad_rh):
    u, z, h_out, post_weight, next_weight, rstd_d, rstd_h = ctx.saved_tensors
    needs_du = bool(ctx.needs_input_grad[0])
    needs_dz = bool(ctx.needs_input_grad[1])
    needs_dwd = bool(ctx.needs_input_grad[2])
    needs_dwh = bool(ctx.needs_input_grad[3]) and ctx.has_weight
    has_dy = (dy is not None) and ctx.has_weight
    has_dh_in = dh_in is not None
    if (not has_dy and not has_dh_in) or not (needs_du or needs_dz or needs_dwd or needs_dwh):
        return (None,) * 10
    dy_arg = dy if has_dy else torch.empty((0,), dtype=u.dtype, device=u.device)
    dh_arg = dh_in if has_dh_in else torch.empty((0,), dtype=u.dtype, device=u.device)
    du, dz, dwd, dwh = _post_norm_add_rms_norm_bwd_op(
        dy_arg, dh_arg, u, z, h_out, post_weight, next_weight, rstd_d, rstd_h,
        ctx.olt_eps, ctx.use_olt, has_dy, has_dh_in,
        needs_du, needs_dz, needs_dwd, needs_dwh,
        ctx.has_weight, ctx.sphere_retract,
    )
    return (
        du if needs_du else None,
        dz if needs_dz else None,
        dwd if needs_dwd else None,
        dwh if (needs_dwh and has_dy) else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_post_norm_add_rms_norm_fwd_op.register_autograd(
    _post_norm_add_rms_norm_backward, setup_context=_post_norm_add_rms_norm_setup_context
)


def fused_post_norm_add_rms_norm(
    d_raw: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: Optional[torch.Tensor],
    post_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    *,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold `post_ffn_norm` (WITH exact `rms(d_raw)` reduction) into `fused_add_rms_norm`."""
    if z.dtype != d_raw.dtype:
        z = z.to(dtype=d_raw.dtype)
    has_weight = next_weight is not None
    wh_arg = next_weight if has_weight else torch.empty((0,), dtype=d_raw.dtype, device=d_raw.device)
    y, h_out, _, _ = _post_norm_add_rms_norm_fwd_op(
        d_raw, z, post_weight, wh_arg, float(post_eps), 1e-6, float(norm_eps),
        False, bool(has_weight), bool(sphere_retract),
    )
    if not has_weight:
        return h_out, h_out
    return y, h_out


def fused_post_norm_olt_add_rms_norm(
    d_raw: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    next_weight: Optional[torch.Tensor],
    post_eps: float = 1e-6,
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    *,
    sphere_retract: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold `post_ffn_norm` (WITH exact `rms(d_raw)` reduction) into `fused_olt_add_rms_norm`."""
    if z.dtype != d_raw.dtype:
        z = z.to(dtype=d_raw.dtype)
    has_weight = next_weight is not None
    wh_arg = next_weight if has_weight else torch.empty((0,), dtype=d_raw.dtype, device=d_raw.device)
    y, h_out, _, _ = _post_norm_add_rms_norm_fwd_op(
        d_raw, z, post_weight, wh_arg, float(post_eps), float(olt_eps), float(norm_eps),
        True, bool(has_weight), bool(sphere_retract),
    )
    if not has_weight:
        return h_out, h_out
    return y, h_out


# ---------------------------------------------------------------------------
# A4: Fused post_ffn_norm + OLT + residual_add + (optional SPHERE_RETRACT) + ConformalG2 Givens exit rotation
# ---------------------------------------------------------------------------


def _post_norm_olt_add_rot_fwd_ref(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    zf = z.to(c_dtype)
    if use_post_norm:
        rstd_d = torch.rsqrt(uf.pow(2).mean(dim=-1) + float(post_eps))
        d_f = uf * rstd_d.unsqueeze(-1) * post_weight.to(c_dtype)
        rstd_d_out = rstd_d.to(rstd_dtype).contiguous()
    else:
        rstd_d_out = torch.empty((0,), dtype=rstd_dtype, device=u.device)
        d_f = uf
    if use_olt:
        dot = (d_f * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
        h_f = zf + d_f - (dot / z_sq) * zf
    else:
        h_f = zf + d_f
    if sphere_retract:
        r_z = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
        h_f = h_f * r_z
    c = rot_cos.to(c_dtype)
    s = rot_sin.to(c_dtype)
    x0 = h_f[..., 0::2]
    x1 = h_f[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    y = torch.stack((y0, y1), dim=-1).flatten(-2).to(dtype=u.dtype).contiguous()
    return y, rstd_d_out


def _post_norm_olt_add_rot_bwd_ref(
    dy: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    rstd_d: torch.Tensor,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dc: bool,
    needs_ds: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    zf = z.to(c_dtype)
    dy_f = dy.to(c_dtype)
    c = rot_cos.to(c_dtype)
    s = rot_sin.to(c_dtype)
    reduce_dims = tuple(range(uf.ndim - 1))

    if use_post_norm:
        rstd_d_u = rstd_d.to(c_dtype).unsqueeze(-1)
        wd = post_weight.to(c_dtype)
        d_f = uf * rstd_d_u * wd
    else:
        rstd_d_u = None
        wd = None
        d_f = uf
    if use_olt:
        dot = (d_f * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
        coeff = dot / z_sq
        z_new = zf + d_f - coeff * zf
    else:
        coeff = None
        z_sq = None
        z_new = zf + d_f

    if sphere_retract:
        r_z = torch.rsqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
        h_post = z_new * r_z
    else:
        r_z = None
        h_post = z_new

    dy0 = dy_f[..., 0::2]
    dy1 = dy_f[..., 1::2]
    h0 = h_post[..., 0::2]
    h1 = h_post[..., 1::2]

    if needs_dc:
        dc = (dy0 * h0 + dy1 * h1).sum(dim=reduce_dims).to(dtype=rot_cos.dtype).contiguous()
    else:
        dc = torch.empty((0,), dtype=rot_cos.dtype, device=rot_cos.device)
    if needs_ds:
        ds = (-dy0 * h1 + dy1 * h0).sum(dim=reduce_dims).to(dtype=rot_sin.dtype).contiguous()
    else:
        ds = torch.empty((0,), dtype=rot_sin.dtype, device=rot_sin.device)

    if needs_du or needs_dz or needs_dwd:
        gh0 = dy0 * c + dy1 * s
        gh1 = -dy0 * s + dy1 * c
        g_hp = torch.stack((gh0, gh1), dim=-1).flatten(-2)
        if sphere_retract:
            assert r_z is not None
            dot_hp = (g_hp * h_post).sum(dim=-1, keepdim=True) / float(D)
            dh = r_z * (g_hp - dot_hp * h_post)
        else:
            dh = g_hp
        if use_olt:
            assert z_sq is not None and coeff is not None
            gz = (dh * zf).sum(dim=-1, keepdim=True)
            dd = dh - zf * (gz / z_sq)
            dz_f = dh * (1.0 - coeff) - gz * (d_f - 2.0 * coeff * zf) / z_sq
        else:
            dd = dh
            dz_f = dh

        if use_post_norm:
            assert rstd_d_u is not None and wd is not None
            dwd = (
                (dd * uf * rstd_d_u).sum(dim=reduce_dims).to(dtype=post_weight.dtype).clone(memory_format=torch.contiguous_format)
                if needs_dwd
                else torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)
            )
            if needs_du:
                ddw = dd * wd
                dot_u = (ddw * uf).sum(dim=-1, keepdim=True) / float(D)
                du = (rstd_d_u * (ddw - uf * (rstd_d_u * rstd_d_u * dot_u))).to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
            else:
                du = torch.empty((0,), dtype=u.dtype, device=u.device)
        else:
            dwd = torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)
            du = dd.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format) if needs_du else torch.empty((0,), dtype=u.dtype, device=u.device)
        dz = dz_f.to(dtype=z.dtype).clone(memory_format=torch.contiguous_format) if needs_dz else torch.empty((0,), dtype=z.dtype, device=z.device)
    else:
        du = torch.empty((0,), dtype=u.dtype, device=u.device)
        dz = torch.empty((0,), dtype=z.dtype, device=z.device)
        dwd = torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)
    return du, dz, dwd, dc, ds


if HAS_TRITON:

    @triton.jit
    def _post_norm_olt_add_rot_fwd_kernel(
        U_ptr,
        Z_ptr,
        WD_ptr,
        COS_ptr,
        SIN_ptr,
        Y_ptr,
        RSTD_D_ptr,
        N,
        D,
        inv_d,
        post_eps,
        olt_eps,
        norm_eps,
        stride_u,
        stride_z,
        stride_y,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        USE_POST_NORM: tl.constexpr,
        USE_OLT: tl.constexpr,
        SPHERE_RETRACT: tl.constexpr = False,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        half_offs = tl.arange(0, BLOCK_HALF)
        half_mask = half_offs < (D // 2)

        u = tl.load(U_ptr + row * stride_u + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        z = tl.load(Z_ptr + row * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if USE_POST_NORM:
            wd = tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            rstd_d = tl.rsqrt(tl.sum(u * u, axis=0) * inv_d + post_eps)
            tl.store(RSTD_D_ptr + row, rstd_d)
            d = u * rstd_d * wd
        else:
            d = u

        if USE_OLT:
            dot = tl.sum(d * z, axis=0)
            z_sq = tl.sum(z * z, axis=0) + olt_eps
            h_f = z + d - (dot / z_sq) * z
        else:
            h_f = z + d

        if SPHERE_RETRACT:
            r_z = tl.rsqrt(tl.sum(h_f * h_f, axis=0) * inv_d + norm_eps)
            h_f = h_f * r_z

        h0, h1 = tl.split(tl.reshape(h_f, [BLOCK_HALF, 2]))
        c = tl.load(COS_ptr + half_offs, mask=half_mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + half_offs, mask=half_mask, other=0.0).to(tl.float32)
        y0 = h0 * c - h1 * s
        y1 = h0 * s + h1 * c
        y = tl.reshape(tl.join(y0, y1), [BLOCK_D]).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _post_norm_olt_add_rot_bwd_kernel(
        DY_ptr,
        U_ptr,
        Z_ptr,
        WD_ptr,
        COS_ptr,
        SIN_ptr,
        RSTD_D_ptr,
        DU_ptr,
        DZ_ptr,
        DWD_PART_ptr,
        DC_PART_ptr,
        DS_PART_ptr,
        N,
        D,
        inv_d,
        olt_eps,
        norm_eps,
        NUM_PROGS,
        stride_dy,
        stride_u,
        stride_z,
        stride_du,
        stride_dz,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        USE_POST_NORM: tl.constexpr,
        USE_OLT: tl.constexpr,
        NEEDS_DU: tl.constexpr,
        NEEDS_DZ: tl.constexpr,
        NEEDS_DWD: tl.constexpr,
        NEEDS_DC: tl.constexpr,
        NEEDS_DS: tl.constexpr,
        SPHERE_RETRACT: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        half_d = D // 2
        half_offs = tl.arange(0, BLOCK_HALF)
        half_mask = half_offs < half_d

        c = tl.load(COS_ptr + half_offs, mask=half_mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + half_offs, mask=half_mask, other=0.0).to(tl.float32)
        wd = tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32) if USE_POST_NORM else tl.zeros([BLOCK_D], dtype=tl.float32)

        dwd_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dc_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        ds_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            row_i64 = row.to(tl.int64)
            dy_f = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            u = tl.load(U_ptr + row_i64 * stride_u + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            z = tl.load(Z_ptr + row_i64 * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            if USE_POST_NORM:
                rstd_d = tl.load(RSTD_D_ptr + row_i64)
                d = u * rstd_d * wd
            else:
                rstd_d = 1.0
                d = u

            if USE_OLT:
                dot = tl.sum(d * z, axis=0)
                z_sq = tl.sum(z * z, axis=0) + olt_eps
                coeff = dot / z_sq
                z_new = z + d - coeff * z
            else:
                z_sq = 1.0
                coeff = 0.0
                z_new = z + d

            if SPHERE_RETRACT:
                r_z = tl.rsqrt(tl.sum(z_new * z_new, axis=0) * inv_d + norm_eps)
                h_post = z_new * r_z
            else:
                r_z = 1.0
                h_post = z_new

            dy0, dy1 = tl.split(tl.reshape(dy_f, [BLOCK_HALF, 2]))
            if NEEDS_DC or NEEDS_DS:
                h0, h1 = tl.split(tl.reshape(h_post, [BLOCK_HALF, 2]))
                if NEEDS_DC:
                    dc_acc = dc_acc + dy0 * h0 + dy1 * h1
                if NEEDS_DS:
                    ds_acc = ds_acc - dy0 * h1 + dy1 * h0

            if NEEDS_DU or NEEDS_DZ or NEEDS_DWD:
                gh0 = dy0 * c + dy1 * s
                gh1 = -dy0 * s + dy1 * c
                g_hp = tl.reshape(tl.join(gh0, gh1), [BLOCK_D])
                if SPHERE_RETRACT:
                    dot_hp = tl.sum(g_hp * h_post, axis=0) * inv_d
                    dh = r_z * (g_hp - dot_hp * h_post)
                else:
                    dh = g_hp
                if USE_OLT:
                    gz = tl.sum(dh * z, axis=0)
                    dd = dh - z * (gz / z_sq)
                    if NEEDS_DZ:
                        dz = dh * (1.0 - coeff) - gz * (d - 2.0 * coeff * z) / z_sq
                        tl.store(
                            DZ_ptr + row_i64 * stride_dz + d_offs,
                            dz.to(DZ_ptr.dtype.element_ty),
                            mask=d_mask,
                        )
                else:
                    dd = dh
                    if NEEDS_DZ:
                        tl.store(
                            DZ_ptr + row_i64 * stride_dz + d_offs,
                            dh.to(DZ_ptr.dtype.element_ty),
                            mask=d_mask,
                        )

                if USE_POST_NORM:
                    if NEEDS_DWD:
                        dwd_acc = dwd_acc + dd * u * rstd_d
                    if NEEDS_DU:
                        ddw = dd * wd
                        dot_u = tl.sum(ddw * u, axis=0) * inv_d
                        du = rstd_d * (ddw - u * (rstd_d * rstd_d * dot_u))
                        tl.store(
                            DU_ptr + row_i64 * stride_du + d_offs,
                            du.to(DU_ptr.dtype.element_ty),
                            mask=d_mask,
                        )
                elif NEEDS_DU:
                    tl.store(
                        DU_ptr + row_i64 * stride_du + d_offs,
                        dd.to(DU_ptr.dtype.element_ty),
                        mask=d_mask,
                    )

        if NEEDS_DWD and USE_POST_NORM:
            tl.store(DWD_PART_ptr + pid_i64 * D + d_offs, dwd_acc, mask=d_mask)
        if NEEDS_DC:
            tl.store(DC_PART_ptr + pid_i64 * half_d + half_offs, dc_acc, mask=half_mask)
        if NEEDS_DS:
            tl.store(DS_PART_ptr + pid_i64 * half_d + half_offs, ds_acc, mask=half_mask)


@torch.library.custom_op("looped_engram::post_norm_olt_add_rot_fwd", mutates_args=())
def _post_norm_olt_add_rot_fwd_op(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    if D <= 0 or (D % 2) != 0:
        raise ValueError(f"fused_post_norm_olt_add_rot requires even D > 0, got {D}")
    same_cuda = (
        u.is_cuda
        and z.device == u.device
        and ((not use_post_norm) or post_weight.device == u.device)
        and rot_cos.device == u.device
        and rot_sin.device == u.device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D > 1024
        or u.dtype == torch.float64
        or z.dtype == torch.float64
        or (use_post_norm and post_weight.dtype == torch.float64)
        or rot_cos.dtype == torch.float64
        or rot_sin.dtype == torch.float64
    ):
        return _post_norm_olt_add_rot_fwd_ref(
            u, z, post_weight, rot_cos, rot_sin, post_eps, olt_eps,
            bool(use_post_norm), bool(use_olt),
            sphere_retract=bool(sphere_retract), norm_eps=float(norm_eps),
        )

    orig_shape = u.shape
    u_2d = u.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    device = u.device
    wd_c = post_weight.contiguous() if use_post_norm else torch.empty((1,), dtype=u.dtype, device=device)
    c_c = rot_cos.contiguous()
    s_c = rot_sin.contiguous()
    N = u_2d.shape[0]
    y_2d = torch.empty_like(u_2d)
    rstd_d_buf = (
        torch.empty((N,), dtype=torch.float32, device=device)
        if use_post_norm
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    if N > 0:
        _post_norm_olt_add_rot_fwd_kernel[(N,)](
            u_2d,
            z_2d,
            wd_c,
            c_c,
            s_c,
            y_2d,
            rstd_d_buf,
            N,
            D,
            1.0 / float(D),
            float(post_eps),
            float(olt_eps),
            float(norm_eps),
            u_2d.stride(0),
            z_2d.stride(0),
            y_2d.stride(0),
            BLOCK_D=1024,
            BLOCK_HALF=512,
            USE_POST_NORM=bool(use_post_norm),
            USE_OLT=bool(use_olt),
            SPHERE_RETRACT=bool(sphere_retract),
            num_warps=4,
        )
    rstd_d_out = (
        rstd_d_buf.view(orig_shape[:-1])
        if use_post_norm
        else torch.empty((0,), dtype=torch.float32, device=device)
    )
    return y_2d.view(orig_shape), rstd_d_out


@_post_norm_olt_add_rot_fwd_op.register_fake
def _post_norm_olt_add_rot_fwd_fake(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rstd_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format),
        torch.empty(u.shape[:-1], dtype=rstd_dtype, device=u.device)
        if use_post_norm
        else torch.empty((0,), dtype=rstd_dtype, device=u.device),
    )


@torch.library.custom_op("looped_engram::post_norm_olt_add_rot_bwd", mutates_args=())
def _post_norm_olt_add_rot_bwd_op(
    dy: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    rstd_d: torch.Tensor,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dc: bool,
    needs_ds: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    device = u.device
    same_cuda = (
        u.is_cuda
        and dy.device == device
        and z.device == device
        and ((not use_post_norm) or (post_weight.device == device and rstd_d.device == device))
        and rot_cos.device == device
        and rot_sin.device == device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or (D % 2) != 0
        or D > 1024
        or u.dtype == torch.float64
        or z.dtype == torch.float64
        or (use_post_norm and (post_weight.dtype == torch.float64 or rstd_d.dtype == torch.float64))
        or rot_cos.dtype == torch.float64
        or rot_sin.dtype == torch.float64
    ):
        return _post_norm_olt_add_rot_bwd_ref(
            dy, u, z, post_weight, rot_cos, rot_sin, rstd_d, olt_eps,
            bool(use_post_norm), bool(use_olt),
            bool(needs_du), bool(needs_dz), bool(needs_dwd), bool(needs_dc), bool(needs_ds),
            sphere_retract=bool(sphere_retract), norm_eps=float(norm_eps),
        )

    orig_shape = u.shape
    u_2d = u.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    dy_2d = dy.reshape(-1, D).contiguous()
    wd_c = post_weight.contiguous() if use_post_norm else torch.empty((1,), dtype=u.dtype, device=device)
    c_c = rot_cos.contiguous()
    s_c = rot_sin.contiguous()
    rstd_d_1d = rstd_d.reshape(-1).contiguous() if use_post_norm else torch.empty((1,), dtype=torch.float32, device=device)
    N = u_2d.shape[0]
    half_d = D // 2

    if N == 0:
        return (
            torch.zeros_like(u) if needs_du else torch.empty((0,), dtype=u.dtype, device=device),
            torch.zeros_like(z) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device),
            torch.zeros_like(post_weight) if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=device),
            torch.zeros_like(rot_cos) if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=device),
            torch.zeros_like(rot_sin) if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=device),
        )

    du_2d = torch.empty_like(u_2d) if needs_du else torch.empty((1,), dtype=u.dtype, device=device)
    dz_2d = torch.empty_like(z_2d) if needs_dz else torch.empty((1,), dtype=z.dtype, device=device)
    num_progs = min(N, _get_add_rms_max_progs(device))
    dwd_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if (needs_dwd and use_post_norm)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dc_part = (
        torch.empty((num_progs, half_d), dtype=torch.float32, device=device)
        if needs_dc
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    ds_part = (
        torch.empty((num_progs, half_d), dtype=torch.float32, device=device)
        if needs_ds
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    _post_norm_olt_add_rot_bwd_kernel[(num_progs,)](
        dy_2d,
        u_2d,
        z_2d,
        wd_c,
        c_c,
        s_c,
        rstd_d_1d,
        du_2d,
        dz_2d,
        dwd_part,
        dc_part,
        ds_part,
        N,
        D,
        1.0 / float(D),
        float(olt_eps),
        float(norm_eps),
        num_progs,
        dy_2d.stride(0),
        u_2d.stride(0),
        z_2d.stride(0),
        du_2d.stride(0) if needs_du else 0,
        dz_2d.stride(0) if needs_dz else 0,
        BLOCK_D=1024,
        BLOCK_HALF=512,
        USE_POST_NORM=bool(use_post_norm),
        USE_OLT=bool(use_olt),
        NEEDS_DU=bool(needs_du),
        NEEDS_DZ=bool(needs_dz),
        NEEDS_DWD=bool(needs_dwd and use_post_norm),
        NEEDS_DC=bool(needs_dc),
        NEEDS_DS=bool(needs_ds),
        SPHERE_RETRACT=bool(sphere_retract),
        num_warps=4,
    )
    return (
        du_2d.view(orig_shape) if needs_du else torch.empty((0,), dtype=u.dtype, device=device),
        dz_2d.view(orig_shape) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device),
        dwd_part.sum(dim=0).to(dtype=post_weight.dtype).contiguous() if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=device),
        dc_part.sum(dim=0).to(dtype=rot_cos.dtype).contiguous() if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=device),
        ds_part.sum(dim=0).to(dtype=rot_sin.dtype).contiguous() if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=device),
    )


@_post_norm_olt_add_rot_bwd_op.register_fake
def _post_norm_olt_add_rot_bwd_fake(
    dy: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    rstd_d: torch.Tensor,
    olt_eps: float,
    use_post_norm: bool,
    use_olt: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dc: bool,
    needs_ds: bool,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format) if needs_du else torch.empty((0,), dtype=u.dtype, device=u.device),
        torch.empty_like(z, memory_format=torch.contiguous_format) if needs_dz else torch.empty((0,), dtype=z.dtype, device=z.device),
        torch.empty_like(post_weight, memory_format=torch.contiguous_format) if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device),
        torch.empty_like(rot_cos, memory_format=torch.contiguous_format) if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=rot_cos.device),
        torch.empty_like(rot_sin, memory_format=torch.contiguous_format) if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=rot_sin.device),
    )


def _post_norm_olt_add_rot_setup_context(ctx, inputs, output):
    (
        u, z, post_weight, rot_cos, rot_sin, _, olt_eps,
        use_post_norm, use_olt, sphere_retract, norm_eps,
    ) = inputs
    _, rstd_d = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(u, z, post_weight, rot_cos, rot_sin, rstd_d)
    ctx.olt_eps = float(olt_eps)
    ctx.use_post_norm = bool(use_post_norm)
    ctx.use_olt = bool(use_olt)
    ctx.sphere_retract = bool(sphere_retract)
    ctx.norm_eps = float(norm_eps)


def _post_norm_olt_add_rot_backward(ctx, dy, _grad_rd):
    u, z, post_weight, rot_cos, rot_sin, rstd_d = ctx.saved_tensors
    needs_du = bool(ctx.needs_input_grad[0])
    needs_dz = bool(ctx.needs_input_grad[1])
    needs_dwd = bool(ctx.needs_input_grad[2]) and ctx.use_post_norm
    needs_dc = bool(ctx.needs_input_grad[3])
    needs_ds = bool(ctx.needs_input_grad[4])
    if dy is None or not (needs_du or needs_dz or needs_dwd or needs_dc or needs_ds):
        return (None,) * 11
    du, dz, dwd, dc, ds = _post_norm_olt_add_rot_bwd_op(
        dy, u, z, post_weight, rot_cos, rot_sin, rstd_d, ctx.olt_eps,
        ctx.use_post_norm, ctx.use_olt,
        needs_du, needs_dz, needs_dwd, needs_dc, needs_ds,
        ctx.sphere_retract, ctx.norm_eps,
    )
    return (
        du if needs_du else None,
        dz if needs_dz else None,
        dwd if needs_dwd else None,
        dc if needs_dc else None,
        ds if needs_ds else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_post_norm_olt_add_rot_fwd_op.register_autograd(
    _post_norm_olt_add_rot_backward, setup_context=_post_norm_olt_add_rot_setup_context
)


def fused_post_norm_olt_add_rot(
    d_raw: torch.Tensor,
    z: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    post_weight: Optional[torch.Tensor] = None,
    post_eps: float = 1e-6,
    olt_eps: float = 1e-6,
    use_olt: bool = True,
    *,
    sphere_retract: bool = False,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse optional `post_ffn_norm` + optional OLT + residual add + optional sphere retract + Givens exit rotation."""
    if z.dtype != d_raw.dtype:
        z = z.to(dtype=d_raw.dtype)
    use_post_norm = post_weight is not None
    w_arg = (
        post_weight
        if post_weight is not None
        else torch.empty((0,), dtype=d_raw.dtype, device=d_raw.device)
    )
    y, _ = _post_norm_olt_add_rot_fwd_op(
        d_raw, z, w_arg, rot_cos, rot_sin, float(post_eps), float(olt_eps),
        bool(use_post_norm), bool(use_olt), bool(sphere_retract), float(norm_eps),
    )
    return y


# ---------------------------------------------------------------------------
# F1 Producer Quant helper: exact E4M3 rowwise quantization matching fp8_utils
# ---------------------------------------------------------------------------
_FP8_E4M3_MAX: float = 448.0
_FP8_MIN_SCALE: float = 1e-12


def _quantize_rowwise_e4m3_ref(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rowwise FP8 E4M3 quantization matching `fp8_utils._quantize_rowwise_e4m3`.

    Takes `(..., D)` and returns `(x_q [..., D] float8_e4m3fn, scale [..., 1] float32)`.
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / _FP8_E4M3_MAX).clamp(min=_FP8_MIN_SCALE)
    inv_scale = 1.0 / scale
    x_q = (xf * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_q.contiguous(), scale.to(torch.float32).contiguous()


# ---------------------------------------------------------------------------
# B4 + F1: Fused (post_ffn_norm / OLT / add-)RMSNorm + Canon K=4 Mega-Kernel
#   Eliminates the intermediate `y_norm` HBM round-trip (8.4-9.1 GB/step) and
#   autograd saved tensor (-0.85..-1.69 GiB), keeping `y_norm` strictly in a
#   4-slot register halo inside BLOCK_D=1024 CTAs. Optionally emits rowwise
#   E4M3 + fp32 row-scale outputs for F1 `NativeCachedFP8Linear` consumption.
# ---------------------------------------------------------------------------


def _norm_canon_k4_fwd_ref(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    bitmask: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    return_fp8: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = u.shape
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    if use_post_norm:
        rstd_d = torch.rsqrt(uf.pow(2).mean(dim=-1) + float(post_eps))
        d_f = uf * rstd_d.unsqueeze(-1) * post_weight.to(c_dtype)
    else:
        rstd_d = torch.empty((0,), dtype=c_dtype, device=u.device)
        d_f = uf

    if has_residual:
        zf = z.to(c_dtype)
        if use_olt:
            dot = (d_f * zf).sum(dim=-1, keepdim=True)
            z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
            h_f = zf + d_f - (dot / z_sq) * zf
        else:
            h_f = zf + d_f
    else:
        h_f = d_f

    h_out = h_f.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
    # P1-6 exact rounded-h consistency between forward and backward.
    h_rounded = h_out.to(c_dtype)
    rstd_h = torch.rsqrt(h_rounded.pow(2).mean(dim=-1) + float(norm_eps))
    y_norm = (h_rounded * rstd_h.unsqueeze(-1) * norm_weight.to(c_dtype)).to(dtype=u.dtype).contiguous()
    out = _eot_dw_conv1d_fwd_ref(
        y_norm, bitmask, conv_weight, conv_bias, 4, add_residual=bool(add_residual)
    )
    if return_fp8:
        out_q, out_scale = _quantize_rowwise_e4m3_ref(out)
    else:
        out_q = torch.empty((0,), dtype=torch.float8_e4m3fn, device=u.device)
        out_scale = torch.empty((0,), dtype=torch.float32, device=u.device)
    return (
        out,
        h_out,
        rstd_d.to(torch.float32).contiguous(),
        rstd_h.to(torch.float32).contiguous(),
        out_q,
        out_scale,
    )


def _norm_canon_k4_bwd_ref(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    bitmask: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    needs_dwc: bool,
    needs_dbc: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    c_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    uf = u.to(c_dtype)
    rstd_d_u = rstd_d.to(c_dtype).unsqueeze(-1) if use_post_norm else None
    rstd_h_u = rstd_h.to(c_dtype).unsqueeze(-1)
    wh_f = norm_weight.to(c_dtype)
    reduce_dims = (0, 1)

    if use_post_norm:
        assert rstd_d_u is not None
        wd_f = post_weight.to(c_dtype)
        d_f = uf * rstd_d_u * wd_f
    else:
        wd_f = post_weight.to(c_dtype)
        d_f = uf

    if has_residual:
        zf = z.to(c_dtype)
        if use_olt:
            dot = (d_f * zf).sum(dim=-1, keepdim=True)
            z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
            coeff = dot / z_sq
            h_f = zf + d_f - coeff * zf
        else:
            coeff = None
            z_sq = None
            h_f = zf + d_f
    else:
        zf = None
        coeff = None
        z_sq = None
        h_f = d_f

    # Recompute exact rounded h and y_norm without loading H or Y from HBM.
    h_rounded = h_f.to(dtype=u.dtype).to(c_dtype)
    y_norm = (h_rounded * rstd_h_u * wh_f).to(dtype=u.dtype)

    needs_upstream = needs_du or (needs_dz and has_residual) or (needs_dwd and use_post_norm) or needs_dwh
    if has_dy:
        dy_norm_t, dw_c, db_c = _eot_dw_conv1d_bwd_ref(
            dy,
            y_norm,
            bitmask,
            conv_weight,
            4,
            needs_dx=needs_upstream,
            needs_dw=needs_dwc,
            needs_db=needs_dbc,
            add_residual=bool(add_residual),
        )
        if needs_upstream:
            dy_norm = dy_norm_t.to(c_dtype)
            dwh = (
                (dy_norm * h_rounded * rstd_h_u).sum(dim=reduce_dims).to(dtype=norm_weight.dtype).contiguous()
                if needs_dwh
                else torch.empty((0,), dtype=norm_weight.dtype, device=norm_weight.device)
            )
            dyw = dy_norm * wh_f
            dot_h = (dyw * h_rounded).sum(dim=-1, keepdim=True) / float(D)
            dh = rstd_h_u * (dyw - h_rounded * (rstd_h_u * rstd_h_u * dot_h))
        else:
            dwh = torch.empty((0,), dtype=norm_weight.dtype, device=norm_weight.device)
            dh = None
    else:
        dw_c = torch.empty((0,), dtype=conv_weight.dtype, device=conv_weight.device)
        db_c = torch.empty((0,), dtype=conv_weight.dtype, device=conv_weight.device)
        dwh = torch.empty((0,), dtype=norm_weight.dtype, device=norm_weight.device)
        dh = torch.zeros_like(h_rounded) if (has_dh_in and needs_upstream) else None

    if has_dh_in and (needs_du or (needs_dz and has_residual) or (needs_dwd and use_post_norm)):
        if dh is None:
            dh = dh_in.to(c_dtype)
        else:
            dh = dh + dh_in.to(c_dtype)

    if dh is not None and (needs_du or (needs_dz and has_residual) or (needs_dwd and use_post_norm)):
        if has_residual:
            assert zf is not None
            if use_olt:
                assert z_sq is not None and coeff is not None
                gz = (dh * zf).sum(dim=-1, keepdim=True)
                dd = dh - zf * (gz / z_sq)
                dz = (
                    (dh * (1.0 - coeff) - gz * (d_f - 2.0 * coeff * zf) / z_sq).to(dtype=z.dtype).contiguous()
                    if needs_dz
                    else torch.empty((0,), dtype=z.dtype, device=z.device)
                )
            else:
                dd = dh
                dz = (
                    dh.to(dtype=z.dtype).clone(memory_format=torch.contiguous_format)
                    if needs_dz
                    else torch.empty((0,), dtype=z.dtype, device=z.device)
                )
        else:
            dd = dh
            dz = torch.empty((0,), dtype=z.dtype, device=z.device)

        if use_post_norm:
            dwd = (
                (dd * uf * rstd_d_u).sum(dim=reduce_dims).to(dtype=post_weight.dtype).clone(memory_format=torch.contiguous_format)
                if needs_dwd
                else torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)
            )
            if needs_du:
                ddw = dd * wd_f
                dot_u = (ddw * uf).sum(dim=-1, keepdim=True) / float(D)
                du = (rstd_d_u * (ddw - uf * (rstd_d_u * rstd_d_u * dot_u))).to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
            else:
                du = torch.empty((0,), dtype=u.dtype, device=u.device)
        else:
            dwd = torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)
            du = (
                dd.to(dtype=u.dtype).clone(memory_format=torch.contiguous_format)
                if needs_du
                else torch.empty((0,), dtype=u.dtype, device=u.device)
            )
    else:
        du = torch.empty((0,), dtype=u.dtype, device=u.device)
        dz = torch.empty((0,), dtype=z.dtype, device=z.device)
        dwd = torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device)

    return du, dz, dwd, dwh, dw_c, db_c


if HAS_TRITON:

    @triton.jit
    def _norm_canon_compute_y_halo(
        u_base,
        z_base,
        wd,
        wh,
        t_idx,
        T,
        D,
        inv_d,
        post_eps,
        olt_eps,
        norm_eps,
        stride_ut,
        stride_zt,
        d_mask,
        out_ty: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        USE_POST_NORM: tl.constexpr,
        USE_OLT: tl.constexpr,
    ):
        """Recompute single halo token `y_norm` in registers without touching HBM Y."""
        t_valid = (t_idx >= 0) & (t_idx < T)
        t_i64 = t_idx.to(tl.int64)
        tok_mask = t_valid & d_mask
        u_f = tl.load(u_base + t_i64 * stride_ut, mask=tok_mask, other=0.0).to(tl.float32)
        if USE_POST_NORM:
            rstd_d = tl.rsqrt(tl.sum(u_f * u_f, axis=0) * inv_d + post_eps)
            d_f = u_f * rstd_d * wd
        else:
            d_f = u_f
        if HAS_RESIDUAL:
            z_f = tl.load(z_base + t_i64 * stride_zt, mask=tok_mask, other=0.0).to(tl.float32)
            if USE_OLT:
                dot = tl.sum(d_f * z_f, axis=0)
                z_sq = tl.sum(z_f * z_f, axis=0) + olt_eps
                h_f = z_f + d_f - (dot / z_sq) * z_f
            else:
                h_f = z_f + d_f
        else:
            h_f = d_f
        h_rounded = h_f.to(out_ty).to(tl.float32)
        rstd_h = tl.rsqrt(tl.sum(h_rounded * h_rounded, axis=0) * inv_d + norm_eps)
        y_raw = (h_rounded * rstd_h * wh).to(out_ty)
        return tl.where(t_valid, y_raw.to(tl.float32), 0.0)

    @triton.jit
    def _norm_canon_k4_fwd_kernel(
        U_ptr,
        Z_ptr,
        WD_ptr,
        WH_ptr,
        WC_ptr,
        BC_ptr,
        MASK_ptr,
        OUT_ptr,
        H_OUT_ptr,
        RSTD_D_ptr,
        RSTD_H_ptr,
        OUT_Q_ptr,
        OUT_SCALE_ptr,
        B,
        T,
        D,
        inv_d,
        post_eps,
        olt_eps,
        norm_eps,
        stride_ub,
        stride_ut,
        stride_zb,
        stride_zt,
        stride_mb,
        stride_mt,
        stride_ob,
        stride_ot,
        stride_hb,
        stride_ht,
        stride_qb,
        stride_qt,
        CHUNK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        USE_POST_NORM: tl.constexpr,
        USE_OLT: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        EMIT_FP8: tl.constexpr,
    ):
        """Fused (post_norm / OLT / add-)RMSNorm + Canon K=4 mega-kernel forward.

        Single CTA covers the entire feature dim D (BLOCK_D=1024 >= 576/768), keeping
        the RMSNorm output `y_norm` strictly in a 4-slot register halo and optionally
        emitting rowwise FP8 E4M3 + fp32 row-scale outputs in the same pass.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        t_start = pid_t * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)

        wd = (
            tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if USE_POST_NORM
            else tl.zeros([BLOCK_D], dtype=tl.float32)
        )
        wh = tl.load(WH_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wc0 = tl.load(WC_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
        wc1 = tl.load(WC_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        wc2 = tl.load(WC_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        wc3 = tl.load(WC_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)
        bc = tl.load(BC_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        u_base = U_ptr + pid_b * stride_ub + d_offs
        z_base = Z_ptr + pid_b * stride_zb + d_offs
        m_base = MASK_ptr + pid_b * stride_mb
        o_base = OUT_ptr + pid_b * stride_ob + d_offs
        h_base = H_OUT_ptr + pid_b * stride_hb + d_offs
        rd_base = RSTD_D_ptr + pid_b * T
        rh_base = RSTD_H_ptr + pid_b * T
        q_base = OUT_Q_ptr + pid_b * stride_qb + d_offs
        sc_base = OUT_SCALE_ptr + pid_b * T
        out_ty = OUT_ptr.dtype.element_ty

        # Precompute 3 left halo tokens in registers (preceding CTA owns their H/RSTD writes).
        y_m3 = _norm_canon_compute_y_halo(
            u_base, z_base, wd, wh, t_start - 3, T, D, inv_d, post_eps, olt_eps, norm_eps,
            stride_ut, stride_zt, d_mask, out_ty, HAS_RESIDUAL, USE_POST_NORM, USE_OLT,
        )
        y_m2 = _norm_canon_compute_y_halo(
            u_base, z_base, wd, wh, t_start - 2, T, D, inv_d, post_eps, olt_eps, norm_eps,
            stride_ut, stride_zt, d_mask, out_ty, HAS_RESIDUAL, USE_POST_NORM, USE_OLT,
        )
        y_m1 = _norm_canon_compute_y_halo(
            u_base, z_base, wd, wh, t_start - 1, T, D, inv_d, post_eps, olt_eps, norm_eps,
            stride_ut, stride_zt, d_mask, out_ty, HAS_RESIDUAL, USE_POST_NORM, USE_OLT,
        )

        for t in range(t_start, t_end):
            t_i64 = t.to(tl.int64)
            u_f = tl.load(u_base + t_i64 * stride_ut, mask=d_mask, other=0.0).to(tl.float32)
            if USE_POST_NORM:
                rstd_d = tl.rsqrt(tl.sum(u_f * u_f, axis=0) * inv_d + post_eps)
                tl.store(rd_base + t_i64, rstd_d)
                d_f = u_f * rstd_d * wd
            else:
                d_f = u_f

            if HAS_RESIDUAL:
                z_f = tl.load(z_base + t_i64 * stride_zt, mask=d_mask, other=0.0).to(tl.float32)
                if USE_OLT:
                    dot = tl.sum(d_f * z_f, axis=0)
                    z_sq = tl.sum(z_f * z_f, axis=0) + olt_eps
                    h_f = z_f + d_f - (dot / z_sq) * z_f
                else:
                    h_f = z_f + d_f
            else:
                h_f = d_f

            h_cast = h_f.to(H_OUT_ptr.dtype.element_ty)
            tl.store(h_base + t_i64 * stride_ht, h_cast, mask=d_mask)

            h_rounded = h_cast.to(tl.float32)
            rstd_h = tl.rsqrt(tl.sum(h_rounded * h_rounded, axis=0) * inv_d + norm_eps)
            tl.store(rh_base + t_i64, rstd_h)

            y_raw = (h_rounded * rstd_h * wh).to(out_ty)
            y_cur = y_raw.to(tl.float32)

            m = tl.load(m_base + t_i64 * stride_mt).to(tl.uint8)
            v0 = ((m & 1) == 0).to(tl.float32)
            v1 = (((m >> 1) & 1) == 0).to(tl.float32)
            v2 = (((m >> 2) & 1) == 0).to(tl.float32)
            v3 = (((m >> 3) & 1) == 0).to(tl.float32)
            acc = bc + v0 * wc0 * y_m3 + v1 * wc1 * y_m2 + v2 * wc2 * y_m1 + v3 * wc3 * y_cur
            conv_out = acc.to(out_ty)
            if ADD_RESIDUAL:
                out_val = (y_cur + conv_out.to(tl.float32)).to(out_ty)
            else:
                out_val = conv_out
            tl.store(o_base + t_i64 * stride_ot, out_val, mask=d_mask)

            if EMIT_FP8:
                out_f = tl.where(d_mask, out_val.to(tl.float32), 0.0)
                amax = tl.max(tl.abs(out_f), axis=0)
                scale = tl.maximum(amax / 448.0, 1e-12)
                inv_scale = 1.0 / scale
                out_q = tl.minimum(tl.maximum(out_f * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(q_base + t_i64 * stride_qt, out_q, mask=d_mask)
                tl.store(sc_base + t_i64, scale)

            y_m3 = y_m2
            y_m2 = y_m1
            y_m1 = y_cur

    @triton.jit
    def _norm_canon_k4_bwd_kernel(
        DY_ptr,
        DH_IN_ptr,
        U_ptr,
        Z_ptr,
        WD_ptr,
        WH_ptr,
        WC_ptr,
        MASK_ptr,
        RSTD_D_ptr,
        RSTD_H_ptr,
        DU_ptr,
        DZ_ptr,
        DWD_PART_ptr,
        DWH_PART_ptr,
        DWC_PART_ptr,
        DBC_PART_ptr,
        B,
        T,
        D,
        inv_d,
        olt_eps,
        NUM_T_BLOCKS,
        TOTAL_BT_BLOCKS,
        NUM_BT_PROGS,
        stride_dyb,
        stride_dyt,
        stride_dhinb,
        stride_dhint,
        stride_ub,
        stride_ut,
        stride_zb,
        stride_zt,
        stride_mb,
        stride_mt,
        stride_dub,
        stride_dut,
        stride_dzb,
        stride_dzt,
        CHUNK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        USE_POST_NORM: tl.constexpr,
        USE_OLT: tl.constexpr,
        ADD_RESIDUAL: tl.constexpr,
        HAS_DY: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DU: tl.constexpr,
        NEEDS_DZ: tl.constexpr,
        NEEDS_DWD: tl.constexpr,
        NEEDS_DWH: tl.constexpr,
        NEEDS_DWC: tl.constexpr,
        NEEDS_DBC: tl.constexpr,
    ):
        """Fused single-pass backward for (post_norm / OLT / add-)RMSNorm + Canon K=4.

        Zero H_ptr load, zero Y_ptr load, zero atomics: recomputes exact rounded
        h and y_norm in registers from (u, z, rstd_d, rstd_h) with a 4-slot halo.
        """
        pid_bt = tl.program_id(0)
        pid_i64 = pid_bt.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        wd = (
            tl.load(WD_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if USE_POST_NORM
            else tl.zeros([BLOCK_D], dtype=tl.float32)
        )
        wh = tl.load(WH_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        wc0 = tl.load(WC_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)
        wc1 = tl.load(WC_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        wc2 = tl.load(WC_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        wc3 = tl.load(WC_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)

        dwd_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwh_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwc0 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwc1 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwc2 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwc3 = tl.zeros([BLOCK_D], dtype=tl.float32)
        dbc_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        act_ty = U_ptr.dtype.element_ty

        for bt_idx in range(pid_bt, TOTAL_BT_BLOCKS, NUM_BT_PROGS):
            b_idx = (bt_idx // NUM_T_BLOCKS).to(tl.int64)
            t_start = (bt_idx % NUM_T_BLOCKS) * CHUNK_T
            t_end = tl.minimum(t_start + CHUNK_T, T)

            dy_base = DY_ptr + b_idx * stride_dyb + d_offs
            dhin_base = DH_IN_ptr + b_idx * stride_dhinb + d_offs
            u_base = U_ptr + b_idx * stride_ub + d_offs
            z_base = Z_ptr + b_idx * stride_zb + d_offs
            m_base = MASK_ptr + b_idx * stride_mb
            rd_base = RSTD_D_ptr + b_idx * T
            rh_base = RSTD_H_ptr + b_idx * T
            du_base = DU_ptr + b_idx * stride_dub + d_offs
            dz_base = DZ_ptr + b_idx * stride_dzb + d_offs

            # Preload left halo y_m3, y_m2, y_m1 if NEEDS_DWC (using saved rstd_d/rstd_h).
            y_m3 = tl.zeros([BLOCK_D], dtype=tl.float32)
            y_m2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            y_m1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            if NEEDS_DWC and HAS_DY:
                for offset in tl.static_range(3):
                    th = t_start - (3 - offset)
                    th_valid = (th >= 0) & (th < T)
                    th_i64 = th.to(tl.int64)
                    th_mask = th_valid & d_mask
                    uh = tl.load(u_base + th_i64 * stride_ut, mask=th_mask, other=0.0).to(tl.float32)
                    if USE_POST_NORM:
                        rdh = tl.load(rd_base + th_i64, mask=th_valid, other=0.0)
                        dh_val = uh * rdh * wd
                    else:
                        dh_val = uh
                    if HAS_RESIDUAL:
                        zh = tl.load(z_base + th_i64 * stride_zt, mask=th_mask, other=0.0).to(tl.float32)
                        if USE_OLT:
                            hh_f = zh + dh_val - (tl.sum(dh_val * zh, axis=0) / (tl.sum(zh * zh, axis=0) + olt_eps)) * zh
                        else:
                            hh_f = zh + dh_val
                    else:
                        hh_f = dh_val
                    hh_r = hh_f.to(act_ty).to(tl.float32)
                    rhh = tl.load(rh_base + th_i64, mask=th_valid, other=0.0)
                    yh = tl.where(th_valid, (hh_r * rhh * wh).to(act_ty).to(tl.float32), 0.0)
                    if offset == 0:
                        y_m3 = yh
                    elif offset == 1:
                        y_m2 = yh
                    else:
                        y_m1 = yh

            # Preload right lookahead dy0..dy2 and m0..m2
            t0 = t_start
            t1 = t_start + 1
            t2 = t_start + 2
            if HAS_DY:
                dy0 = tl.load(dy_base + t0.to(tl.int64) * stride_dyt, mask=(t0 < T) & d_mask, other=0.0).to(tl.float32)
                m0 = tl.load(m_base + t0.to(tl.int64) * stride_mt, mask=(t0 < T), other=0).to(tl.uint8)
                dy1 = tl.load(dy_base + t1.to(tl.int64) * stride_dyt, mask=(t1 < T) & d_mask, other=0.0).to(tl.float32)
                m1 = tl.load(m_base + t1.to(tl.int64) * stride_mt, mask=(t1 < T), other=0).to(tl.uint8)
                dy2 = tl.load(dy_base + t2.to(tl.int64) * stride_dyt, mask=(t2 < T) & d_mask, other=0.0).to(tl.float32)
                m2 = tl.load(m_base + t2.to(tl.int64) * stride_mt, mask=(t2 < T), other=0).to(tl.uint8)
            else:
                dy0 = tl.zeros([BLOCK_D], dtype=tl.float32)
                dy1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                dy2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                m0 = tl.zeros([], dtype=tl.uint8)
                m1 = tl.zeros([], dtype=tl.uint8)
                m2 = tl.zeros([], dtype=tl.uint8)

            for t in range(t_start, t_end):
                t_i64 = t.to(tl.int64)
                u_f = tl.load(u_base + t_i64 * stride_ut, mask=d_mask, other=0.0).to(tl.float32)
                if USE_POST_NORM:
                    rstd_d = tl.load(rd_base + t_i64)
                    d_f = u_f * rstd_d * wd
                else:
                    rstd_d = 1.0
                    d_f = u_f

                if HAS_RESIDUAL:
                    z_f = tl.load(z_base + t_i64 * stride_zt, mask=d_mask, other=0.0).to(tl.float32)
                    if USE_OLT:
                        dot = tl.sum(d_f * z_f, axis=0)
                        z_sq = tl.sum(z_f * z_f, axis=0) + olt_eps
                        coeff = dot / z_sq
                        h_f = z_f + d_f - coeff * z_f
                    else:
                        z_sq = 1.0
                        coeff = 0.0
                        h_f = z_f + d_f
                else:
                    z_f = tl.zeros([BLOCK_D], dtype=tl.float32)
                    z_sq = 1.0
                    coeff = 0.0
                    h_f = d_f

                h_rounded = h_f.to(act_ty).to(tl.float32)
                rstd_h = tl.load(rh_base + t_i64)

                if HAS_DY:
                    t3 = t + 3
                    dy3 = tl.load(dy_base + t3.to(tl.int64) * stride_dyt, mask=(t3 < T) & d_mask, other=0.0).to(tl.float32)
                    m3 = tl.load(m_base + t3.to(tl.int64) * stride_mt, mask=(t3 < T), other=0).to(tl.uint8)

                    if NEEDS_DBC:
                        dbc_acc = dbc_acc + dy0
                    if NEEDS_DWC:
                        y_cur = (h_rounded * rstd_h * wh).to(act_ty).to(tl.float32)
                        v0_m0 = ((m0 & 1) == 0).to(tl.float32)
                        v1_m0 = (((m0 >> 1) & 1) == 0).to(tl.float32)
                        v2_m0 = (((m0 >> 2) & 1) == 0).to(tl.float32)
                        v3_m0 = (((m0 >> 3) & 1) == 0).to(tl.float32)
                        dwc0 = dwc0 + dy0 * v0_m0 * y_m3
                        dwc1 = dwc1 + dy0 * v1_m0 * y_m2
                        dwc2 = dwc2 + dy0 * v2_m0 * y_m1
                        dwc3 = dwc3 + dy0 * v3_m0 * y_cur
                        y_m3 = y_m2
                        y_m2 = y_m1
                        y_m1 = y_cur

                    val_j3 = (((m0 >> 3) & 1) == 0).to(tl.float32)
                    val_j2 = (((m1 >> 2) & 1) == 0).to(tl.float32)
                    val_j1 = (((m2 >> 1) & 1) == 0).to(tl.float32)
                    val_j0 = ((m3 & 1) == 0).to(tl.float32)
                    dy_norm = (
                        dy0 * val_j3 * wc3
                        + dy1 * val_j2 * wc2
                        + dy2 * val_j1 * wc1
                        + dy3 * val_j0 * wc0
                    )
                    if ADD_RESIDUAL:
                        dy_norm = dy_norm + dy0

                    if NEEDS_DWH:
                        dwh_acc = dwh_acc + dy_norm * h_rounded * rstd_h

                    dyw = dy_norm * wh
                    dot_h = tl.sum(dyw * h_rounded, axis=0) * inv_d
                    dh = rstd_h * (dyw - h_rounded * (rstd_h * rstd_h * dot_h))

                    dy0 = dy1
                    dy1 = dy2
                    dy2 = dy3
                    m0 = m1
                    m1 = m2
                    m2 = m3
                else:
                    dh = tl.zeros([BLOCK_D], dtype=tl.float32)

                if HAS_DH_IN:
                    dh_in = tl.load(dhin_base + t_i64 * stride_dhint, mask=d_mask, other=0.0).to(tl.float32)
                    dh = dh + dh_in

                if NEEDS_DU or (NEEDS_DZ and HAS_RESIDUAL) or (NEEDS_DWD and USE_POST_NORM):
                    if HAS_RESIDUAL:
                        if USE_OLT:
                            gz = tl.sum(dh * z_f, axis=0)
                            dd = dh - z_f * (gz / z_sq)
                            if NEEDS_DZ:
                                dz = dh * (1.0 - coeff) - gz * (d_f - 2.0 * coeff * z_f) / z_sq
                                tl.store(
                                    dz_base + t_i64 * stride_dzt,
                                    dz.to(DZ_ptr.dtype.element_ty),
                                    mask=d_mask,
                                )
                        else:
                            dd = dh
                            if NEEDS_DZ:
                                tl.store(
                                    dz_base + t_i64 * stride_dzt,
                                    dh.to(DZ_ptr.dtype.element_ty),
                                    mask=d_mask,
                                )
                    else:
                        dd = dh

                    if USE_POST_NORM:
                        if NEEDS_DWD:
                            dwd_acc = dwd_acc + dd * u_f * rstd_d
                        if NEEDS_DU:
                            ddw = dd * wd
                            dot_u = tl.sum(ddw * u_f, axis=0) * inv_d
                            du = rstd_d * (ddw - u_f * (rstd_d * rstd_d * dot_u))
                            tl.store(
                                du_base + t_i64 * stride_dut,
                                du.to(DU_ptr.dtype.element_ty),
                                mask=d_mask,
                            )
                    else:
                        if NEEDS_DU:
                            tl.store(
                                du_base + t_i64 * stride_dut,
                                dd.to(DU_ptr.dtype.element_ty),
                                mask=d_mask,
                            )

        if NEEDS_DWD and USE_POST_NORM:
            tl.store(DWD_PART_ptr + pid_i64 * D + d_offs, dwd_acc, mask=d_mask)
        if NEEDS_DWH and HAS_DY:
            tl.store(DWH_PART_ptr + pid_i64 * D + d_offs, dwh_acc, mask=d_mask)
        if NEEDS_DBC and HAS_DY:
            tl.store(DBC_PART_ptr + pid_i64 * D + d_offs, dbc_acc, mask=d_mask)
        if NEEDS_DWC and HAS_DY:
            dwc_base = DWC_PART_ptr + (pid_i64 * D + d_offs) * 4
            tl.store(dwc_base + 0, dwc0, mask=d_mask)
            tl.store(dwc_base + 1, dwc1, mask=d_mask)
            tl.store(dwc_base + 2, dwc2, mask=d_mask)
            tl.store(dwc_base + 3, dwc3, mask=d_mask)


@torch.library.custom_op("looped_engram::norm_canon_k4_fwd", mutates_args=())
def _norm_canon_k4_fwd_op(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    bitmask: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    return_fp8: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = u.shape
    device = u.device
    same_cuda = (
        u.is_cuda
        and norm_weight.device == device
        and conv_weight.device == device
        and conv_bias.device == device
        and bitmask.device == device
        and ((not has_residual) or z.device == device)
        and ((not use_post_norm) or post_weight.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or u.dtype == torch.float64
        or z.dtype == torch.float64
        or post_weight.dtype == torch.float64
        or norm_weight.dtype == torch.float64
        or conv_weight.dtype == torch.float64
        or conv_bias.dtype == torch.float64
    ):
        # P2-6: the fused Triton kernels cast to fp32; keep fp64 exact via ref.
        return _norm_canon_k4_fwd_ref(
            u, z, post_weight, norm_weight, conv_weight, conv_bias, bitmask,
            post_eps, olt_eps, norm_eps,
            bool(has_residual), bool(use_post_norm), bool(use_olt),
            bool(add_residual), bool(return_fp8),
        )
    if return_fp8 and not _cuda_cc_at_least(device, (8, 9)):
        # Triton fp8e4nv codegen requires Ada+ (cc >= 8.9); on sm_86 route to the
        # exact PyTorch reference instead of crashing with a CompilationError.
        return _norm_canon_k4_fwd_ref(
            u, z, post_weight, norm_weight, conv_weight, conv_bias, bitmask,
            post_eps, olt_eps, norm_eps,
            bool(has_residual), bool(use_post_norm), bool(use_olt),
            bool(add_residual), bool(return_fp8),
        )

    u_c = u.contiguous()
    z_c = z.contiguous() if has_residual else torch.empty((1,), dtype=u.dtype, device=device)
    wd_c = post_weight.contiguous() if use_post_norm else torch.empty((1,), dtype=u.dtype, device=device)
    wh_c = norm_weight.contiguous()
    wc_c = conv_weight.contiguous()
    bc_c = conv_bias.contiguous()
    m_c = bitmask.contiguous()

    out = torch.empty_like(u_c)
    h_out = torch.empty_like(u_c)
    rstd_d = (
        torch.empty((B, T), dtype=torch.float32, device=device)
        if use_post_norm
        else torch.empty((0,), dtype=torch.float32, device=device)
    )
    rstd_d_arg = rstd_d if use_post_norm else torch.empty((1,), dtype=torch.float32, device=device)
    rstd_h = torch.empty((B, T), dtype=torch.float32, device=device)
    if return_fp8:
        out_q = torch.empty((B, T, D), dtype=torch.float8_e4m3fn, device=device)
        out_scale = torch.empty((B, T, 1), dtype=torch.float32, device=device)
    else:
        out_q = torch.empty((0,), dtype=torch.float8_e4m3fn, device=device)
        out_scale = torch.empty((0,), dtype=torch.float32, device=device)

    if B > 0 and T > 0:
        chunk_t, block_d, num_warps = _select_canon_k4_tile(B, T, D)
        grid = (B, triton.cdiv(T, chunk_t))
        # P0-1: never pass an `fp8e4nv` dummy tensor when EMIT_FP8 is False; Triton
        # still types the kernel argument and rejects fp8e4nv on sm_86 at compile time.
        out_q_arg = (
            out_q
            if return_fp8
            else torch.empty((1,), dtype=u.dtype, device=device)
        )
        out_scale_arg = (
            out_scale
            if return_fp8
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        _norm_canon_k4_fwd_kernel[grid](
            u_c,
            z_c,
            wd_c,
            wh_c,
            wc_c,
            bc_c,
            m_c,
            out,
            h_out,
            rstd_d_arg,
            rstd_h,
            out_q_arg,
            out_scale_arg,
            B,
            T,
            D,
            1.0 / float(D),
            float(post_eps),
            float(olt_eps),
            float(norm_eps),
            u_c.stride(0),
            u_c.stride(1),
            z_c.stride(0) if has_residual else 0,
            z_c.stride(1) if has_residual else 0,
            m_c.stride(0),
            m_c.stride(1),
            out.stride(0),
            out.stride(1),
            h_out.stride(0),
            h_out.stride(1),
            out_q.stride(0) if return_fp8 else 0,
            out_q.stride(1) if return_fp8 else 0,
            CHUNK_T=chunk_t,
            BLOCK_D=block_d,
            HAS_RESIDUAL=bool(has_residual),
            USE_POST_NORM=bool(use_post_norm),
            USE_OLT=bool(use_olt),
            ADD_RESIDUAL=bool(add_residual),
            EMIT_FP8=bool(return_fp8),
            num_warps=num_warps,
        )
    return out, h_out, rstd_d, rstd_h, out_q, out_scale


@_norm_canon_k4_fwd_op.register_fake
def _norm_canon_k4_fwd_fake(
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    bitmask: torch.Tensor,
    post_eps: float,
    olt_eps: float,
    norm_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    return_fp8: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = u.shape
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format),
        torch.empty_like(u, memory_format=torch.contiguous_format),
        torch.empty((B, T), dtype=torch.float32, device=u.device)
        if use_post_norm
        else torch.empty((0,), dtype=torch.float32, device=u.device),
        torch.empty((B, T), dtype=torch.float32, device=u.device),
        torch.empty((B, T, D), dtype=torch.float8_e4m3fn, device=u.device)
        if return_fp8
        else torch.empty((0,), dtype=torch.float8_e4m3fn, device=u.device),
        torch.empty((B, T, 1), dtype=torch.float32, device=u.device)
        if return_fp8
        else torch.empty((0,), dtype=torch.float32, device=u.device),
    )


@torch.library.custom_op("looped_engram::norm_canon_k4_bwd", mutates_args=())
def _norm_canon_k4_bwd_op(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    bitmask: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    needs_dwc: bool,
    needs_dbc: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = u.shape
    device = u.device
    same_cuda = (
        u.is_cuda
        and norm_weight.device == device
        and conv_weight.device == device
        and bitmask.device == device
        and rstd_d.device == device
        and rstd_h.device == device
        and ((not has_residual) or z.device == device)
        and ((not use_post_norm) or post_weight.device == device)
        and ((not has_dy) or dy.device == device)
        and ((not has_dh_in) or dh_in.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or u.dtype == torch.float64
        or (has_residual and z.dtype == torch.float64)
        or (use_post_norm and post_weight.dtype == torch.float64)
        or norm_weight.dtype == torch.float64
        or conv_weight.dtype == torch.float64
        or (has_dy and dy.dtype == torch.float64)
        or (has_dh_in and dh_in.dtype == torch.float64)
    ):
        # P2-6: the fused Triton backward casts to fp32; keep fp64 exact via ref.
        return _norm_canon_k4_bwd_ref(
            dy, dh_in, u, z, post_weight, norm_weight, conv_weight, bitmask,
            rstd_d, rstd_h, olt_eps,
            bool(has_residual), bool(use_post_norm), bool(use_olt), bool(add_residual),
            bool(has_dy), bool(has_dh_in),
            bool(needs_du), bool(needs_dz), bool(needs_dwd),
            bool(needs_dwh), bool(needs_dwc), bool(needs_dbc),
        )

    if B == 0 or T == 0:
        return (
            torch.zeros_like(u) if needs_du else torch.empty((0,), dtype=u.dtype, device=device),
            torch.zeros_like(z) if (needs_dz and has_residual) else torch.empty((0,), dtype=z.dtype, device=device),
            torch.zeros_like(post_weight) if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=device),
            torch.zeros_like(norm_weight) if needs_dwh else torch.empty((0,), dtype=norm_weight.dtype, device=device),
            torch.zeros_like(conv_weight) if needs_dwc else torch.empty((0,), dtype=conv_weight.dtype, device=device),
            torch.zeros((D,), dtype=conv_weight.dtype, device=device) if needs_dbc else torch.empty((0,), dtype=conv_weight.dtype, device=device),
        )

    u_c = u.contiguous()
    z_c = z.contiguous() if has_residual else torch.empty((1,), dtype=u.dtype, device=device)
    wd_c = post_weight.contiguous() if use_post_norm else torch.empty((1,), dtype=u.dtype, device=device)
    wh_c = norm_weight.contiguous()
    wc_c = conv_weight.contiguous()
    m_c = bitmask.contiguous()
    rd_c = rstd_d.contiguous() if use_post_norm else torch.empty((1,), dtype=torch.float32, device=device)
    rh_c = rstd_h.contiguous()
    dy_c = dy.contiguous() if has_dy else torch.empty((1,), dtype=u.dtype, device=device)
    dhin_c = dh_in.contiguous() if has_dh_in else torch.empty((1,), dtype=u.dtype, device=device)

    chunk_t, block_d, num_warps = _select_canon_k4_tile(B, T, D)
    num_t_blocks = triton.cdiv(T, chunk_t)
    total_bt = B * num_t_blocks
    num_bt_progs = min(total_bt, max(128, _get_add_rms_max_progs(device)))

    du_buf = torch.empty_like(u_c) if needs_du else torch.empty((1,), dtype=u.dtype, device=device)
    dz_buf = torch.empty_like(z_c) if (needs_dz and has_residual) else torch.empty((1,), dtype=z.dtype, device=device)
    dwd_part = torch.empty((num_bt_progs, D), dtype=torch.float32, device=device) if (needs_dwd and use_post_norm) else torch.empty((1,), dtype=torch.float32, device=device)
    dwh_part = torch.empty((num_bt_progs, D), dtype=torch.float32, device=device) if (needs_dwh and has_dy) else torch.empty((1,), dtype=torch.float32, device=device)
    dwc_part = torch.empty((num_bt_progs, D, 4), dtype=torch.float32, device=device) if (needs_dwc and has_dy) else torch.empty((1,), dtype=torch.float32, device=device)
    dbc_part = torch.empty((num_bt_progs, D), dtype=torch.float32, device=device) if (needs_dbc and has_dy) else torch.empty((1,), dtype=torch.float32, device=device)

    _norm_canon_k4_bwd_kernel[(num_bt_progs,)](
        dy_c,
        dhin_c,
        u_c,
        z_c,
        wd_c,
        wh_c,
        wc_c,
        m_c,
        rd_c,
        rh_c,
        du_buf,
        dz_buf,
        dwd_part,
        dwh_part,
        dwc_part,
        dbc_part,
        B,
        T,
        D,
        1.0 / float(D),
        float(olt_eps),
        num_t_blocks,
        total_bt,
        num_bt_progs,
        dy_c.stride(0) if has_dy else 0,
        dy_c.stride(1) if has_dy else 0,
        dhin_c.stride(0) if has_dh_in else 0,
        dhin_c.stride(1) if has_dh_in else 0,
        u_c.stride(0),
        u_c.stride(1),
        z_c.stride(0) if has_residual else 0,
        z_c.stride(1) if has_residual else 0,
        m_c.stride(0),
        m_c.stride(1),
        du_buf.stride(0) if needs_du else 0,
        du_buf.stride(1) if needs_du else 0,
        dz_buf.stride(0) if (needs_dz and has_residual) else 0,
        dz_buf.stride(1) if (needs_dz and has_residual) else 0,
        CHUNK_T=chunk_t,
        BLOCK_D=block_d,
        HAS_RESIDUAL=bool(has_residual),
        USE_POST_NORM=bool(use_post_norm),
        USE_OLT=bool(use_olt),
        ADD_RESIDUAL=bool(add_residual),
        HAS_DY=bool(has_dy),
        HAS_DH_IN=bool(has_dh_in),
        NEEDS_DU=bool(needs_du),
        NEEDS_DZ=bool(needs_dz and has_residual),
        NEEDS_DWD=bool(needs_dwd and use_post_norm),
        NEEDS_DWH=bool(needs_dwh and has_dy),
        NEEDS_DWC=bool(needs_dwc and has_dy),
        NEEDS_DBC=bool(needs_dbc and has_dy),
        num_warps=num_warps,
    )
    return (
        du_buf if needs_du else torch.empty((0,), dtype=u.dtype, device=device),
        dz_buf if (needs_dz and has_residual) else torch.empty((0,), dtype=z.dtype, device=device),
        dwd_part.sum(dim=0).to(dtype=post_weight.dtype).contiguous() if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=device),
        dwh_part.sum(dim=0).to(dtype=norm_weight.dtype).contiguous() if (needs_dwh and has_dy) else torch.empty((0,), dtype=norm_weight.dtype, device=device),
        dwc_part.sum(dim=0).to(dtype=conv_weight.dtype).contiguous() if (needs_dwc and has_dy) else torch.empty((0,), dtype=conv_weight.dtype, device=device),
        dbc_part.sum(dim=0).to(dtype=conv_weight.dtype).contiguous() if (needs_dbc and has_dy) else torch.empty((0,), dtype=conv_weight.dtype, device=device),
    )


@_norm_canon_k4_bwd_op.register_fake
def _norm_canon_k4_bwd_fake(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    post_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    bitmask: torch.Tensor,
    rstd_d: torch.Tensor,
    rstd_h: torch.Tensor,
    olt_eps: float,
    has_residual: bool,
    use_post_norm: bool,
    use_olt: bool,
    add_residual: bool,
    has_dy: bool,
    has_dh_in: bool,
    needs_du: bool,
    needs_dz: bool,
    needs_dwd: bool,
    needs_dwh: bool,
    needs_dwc: bool,
    needs_dbc: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u.shape[-1]
    return (
        torch.empty_like(u, memory_format=torch.contiguous_format) if needs_du else torch.empty((0,), dtype=u.dtype, device=u.device),
        torch.empty_like(z, memory_format=torch.contiguous_format) if (needs_dz and has_residual) else torch.empty((0,), dtype=z.dtype, device=z.device),
        torch.empty_like(post_weight, memory_format=torch.contiguous_format) if (needs_dwd and use_post_norm) else torch.empty((0,), dtype=post_weight.dtype, device=post_weight.device),
        torch.empty_like(norm_weight, memory_format=torch.contiguous_format) if (needs_dwh and has_dy) else torch.empty((0,), dtype=norm_weight.dtype, device=norm_weight.device),
        torch.empty_like(conv_weight, memory_format=torch.contiguous_format) if (needs_dwc and has_dy) else torch.empty((0,), dtype=conv_weight.dtype, device=conv_weight.device),
        torch.empty((D,), dtype=conv_weight.dtype, device=conv_weight.device) if (needs_dbc and has_dy) else torch.empty((0,), dtype=conv_weight.dtype, device=conv_weight.device),
    )


def _norm_canon_k4_setup_context(ctx, inputs, output):
    (
        u, z, post_weight, norm_weight, conv_weight, _conv_bias, bitmask,
        _post_eps, olt_eps, _norm_eps,
        has_residual, use_post_norm, use_olt, add_residual, _return_fp8,
    ) = inputs
    _out, _h_out, rstd_d, rstd_h, _out_q, out_scale = output
    ctx.set_materialize_grads(False)
    # Zero saved `y_norm` and zero saved `h_out` (-0.85..-1.69 GiB VRAM).
    ctx.save_for_backward(
        u, z, post_weight, norm_weight, conv_weight, bitmask, rstd_d, rstd_h, out_scale
    )
    ctx.olt_eps = float(olt_eps)
    ctx.has_residual = bool(has_residual)
    ctx.use_post_norm = bool(use_post_norm)
    ctx.use_olt = bool(use_olt)
    ctx.add_residual = bool(add_residual)


def _norm_canon_k4_backward(ctx, dy, dh_in, _grd, _grh, _gq, _gs):
    (
        u, z, post_weight, norm_weight, conv_weight, bitmask, rstd_d, rstd_h, out_scale
    ) = ctx.saved_tensors
    # P2-3: fold gradients arriving through the quantized producer output (`out_q`)
    # into `dy` via the STE map `out_q = STE(out / out_scale)` -> `d_out = d_out_q / out_scale`.
    # `_gs` (grad through the detached row scale) is intentionally ignored.
    if _gq is not None and _gq.numel() > 0 and out_scale.numel() > 0:
        q_dy = _gq.float() / out_scale.float().clamp(min=_FP8_MIN_SCALE)
        dy = q_dy if dy is None else (dy.float() + q_dy)
    needs_du = bool(ctx.needs_input_grad[0])
    needs_dz = bool(ctx.needs_input_grad[1]) and ctx.has_residual
    needs_dwd = bool(ctx.needs_input_grad[2]) and ctx.use_post_norm
    needs_dwh = bool(ctx.needs_input_grad[3])
    needs_dwc = bool(ctx.needs_input_grad[4])
    needs_dbc = bool(ctx.needs_input_grad[5])
    if (dy is None and dh_in is None) or not (
        needs_du or needs_dz or needs_dwd or needs_dwh or needs_dwc or needs_dbc
    ):
        return (None,) * 15
    has_dy = dy is not None
    has_dh_in = dh_in is not None
    dy_arg = dy if has_dy else torch.empty((0,), dtype=u.dtype, device=u.device)
    dh_arg = dh_in if has_dh_in else torch.empty((0,), dtype=u.dtype, device=u.device)
    du, dz, dwd, dwh, dwc, dbc = _norm_canon_k4_bwd_op(
        dy_arg, dh_arg, u, z, post_weight, norm_weight, conv_weight, bitmask,
        rstd_d, rstd_h, ctx.olt_eps,
        ctx.has_residual, ctx.use_post_norm, ctx.use_olt, ctx.add_residual,
        has_dy, has_dh_in,
        needs_du, needs_dz, needs_dwd, needs_dwh, needs_dwc, needs_dbc,
    )
    return (
        du if needs_du else None,
        dz if needs_dz else None,
        dwd if needs_dwd else None,
        dwh if (needs_dwh and has_dy) else None,
        dwc if (needs_dwc and has_dy) else None,
        dbc if (needs_dbc and has_dy) else None,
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


_norm_canon_k4_fwd_op.register_autograd(
    _norm_canon_k4_backward, setup_context=_norm_canon_k4_setup_context
)


def fused_norm_canon_k4(
    d_raw: torch.Tensor,
    z: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    bitmask: torch.Tensor,
    *,
    post_weight: Optional[torch.Tensor] = None,
    post_eps: float = 1e-6,
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    use_olt: bool = False,
    add_residual: bool = True,
    return_fp8: bool = False,
):
    """Fused (optional post_ffn_norm + optional OLT + optional residual add) + RMSNorm + Canon K=4.

    Eliminates intermediate `y_norm` HBM round-trips and saved tensors.
    Returns `(out, h_out)` when `return_fp8=False`, or `(out, h_out, out_q, out_scale)`
    with rowwise E4M3 quantized output and fp32 row-scale `[B, T, 1]` when `return_fp8=True`.
    """
    has_residual = z is not None
    use_post_norm = post_weight is not None
    z_arg = (
        (z if z.dtype == d_raw.dtype else z.to(dtype=d_raw.dtype))
        if z is not None
        else torch.empty((0,), dtype=d_raw.dtype, device=d_raw.device)
    )
    wd_arg = (
        post_weight
        if post_weight is not None
        else torch.empty((0,), dtype=d_raw.dtype, device=d_raw.device)
    )
    out, h_out, _, _, out_q, out_scale = _norm_canon_k4_fwd_op(
        d_raw,
        z_arg,
        wd_arg,
        norm_weight,
        conv_weight,
        conv_bias,
        bitmask,
        float(post_eps),
        float(olt_eps),
        float(norm_eps),
        bool(has_residual),
        bool(use_post_norm),
        bool(use_olt and has_residual),
        bool(add_residual),
        bool(return_fp8),
    )
    if return_fp8:
        return out, h_out, out_q, out_scale
    return out, h_out


# ---------------------------------------------------------------------------
# B2: Opt-in Triton Dual-Acc `gate_up + PowLU` fwd + `down_dX + PowLU` bwd
#   Lossless fusion saving 12.35 GB/step:
#     - Fwd: single X load, dual FP32 accs (acc_g, acc_u), writes saved `gate_up`
#            and computes PowLU m=3 `act` in registers (kills `gate_up` read).
#     - Bwd: computes `d_act = d_out @ W_down` in registers, loads saved `gate_up`,
#            and writes `d_gate_up` directly (kills `d_act` write + read).
# ---------------------------------------------------------------------------


def _gate_up_powlu_fwd_ref(
    x: torch.Tensor, w_gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.dtype == torch.float64:
        w = w_gate_up.to(torch.float64)
        gu = F.linear(x, w)
        gate, up = gu.chunk(2, dim=-1)
        pos = gate > 0.0
        g_pos = torch.where(pos, gate, torch.ones_like(gate))
        s = torch.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        a = torch.where(pos, torch.exp2(p * torch.log2(g_pos)), gate)
        act = a * torch.sigmoid(gate) * up
        return act.contiguous(), gu.contiguous()
    w = w_gate_up if w_gate_up.dtype == x.dtype else w_gate_up.to(dtype=x.dtype)
    gu = F.linear(x, w).contiguous()
    act = _powlu_m3_fwd_ref(gu)
    return act, gu


def _down_dx_powlu_bwd_ref(
    d_out: torch.Tensor, w_down: torch.Tensor, gate_up: torch.Tensor
) -> torch.Tensor:
    if d_out.dtype == torch.float64:
        d_act = torch.matmul(d_out, w_down.to(torch.float64))
        gate, up = gate_up.to(torch.float64).chunk(2, dim=-1)
        pos = gate > 0.0
        g_pos = torch.where(pos, gate, torch.ones_like(gate))
        s = torch.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = torch.log2(g_pos)
        a = torch.where(pos, torch.exp2(p * log2_g), gate)
        sig = torch.sigmoid(gate)
        phi = a * sig
        raw_exp_arg = (p - 1.0) * log2_g
        # P2-32: fp64 underflow floor is ~2^-1074, not fp32's -126.
        exp_arg = raw_exp_arg.clamp(min=-1074.0, max=80.0)
        a_prime_pos = p * torch.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
        a_prime_pos = torch.where(raw_exp_arg < -1074.0, torch.zeros_like(a_prime_pos), a_prime_pos)
        a_prime = torch.where(pos, a_prime_pos, torch.ones_like(gate))
        phi_prime = a_prime * sig + a * sig * (1.0 - sig)
        return torch.cat((d_act * up * phi_prime, d_act * phi), dim=-1).contiguous()
    w = w_down if w_down.dtype == d_out.dtype else w_down.to(dtype=d_out.dtype)
    d_act = torch.matmul(d_out, w)
    return _powlu_m3_bwd_ref(d_act, gate_up)


if HAS_TRITON:

    @triton.jit
    def _gate_up_powlu_fwd_kernel(
        X_ptr,
        WGU_ptr,
        ACT_ptr,
        GU_ptr,
        N,
        D,
        D_FF,
        stride_xn,
        stride_wrow,
        stride_actn,
        stride_gun,
        USE_IEEE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Dual-accumulator Triton GEMM (`gate`, `up`) + inline PowLU m=3 epilogue."""
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_mask = n_offs < N
        d_mask = d_offs < D_FF
        mask_2d = n_mask[:, None] & d_mask[None, :]

        acc_g = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        k_offs = tl.arange(0, BLOCK_K)

        for k_start in range(0, D, BLOCK_K):
            k_idx = k_start + k_offs
            k_mask = k_idx < D
            x_tile = tl.load(
                X_ptr + n_offs[:, None].to(tl.int64) * stride_xn + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            wg_tile = tl.load(
                WGU_ptr + d_offs[:, None].to(tl.int64) * stride_wrow + k_idx[None, :],
                mask=d_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            wu_tile = tl.load(
                WGU_ptr + (D_FF + d_offs)[:, None].to(tl.int64) * stride_wrow + k_idx[None, :],
                mask=d_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                xf = x_tile.to(tl.float32)
                acc_g = tl.dot(xf, tl.trans(wg_tile.to(tl.float32)), acc=acc_g, input_precision="ieee", out_dtype=tl.float32)
                acc_u = tl.dot(xf, tl.trans(wu_tile.to(tl.float32)), acc=acc_u, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc_g = tl.dot(x_tile, tl.trans(wg_tile), acc=acc_g, out_dtype=tl.float32)
                acc_u = tl.dot(x_tile, tl.trans(wu_tile), acc=acc_u, out_dtype=tl.float32)

        # Store rounded gate_up for backward and compute PowLU from exact rounded values.
        gu_ty = GU_ptr.dtype.element_ty
        g_cast = acc_g.to(gu_ty)
        u_cast = acc_u.to(gu_ty)
        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        tl.store(base_gu + d_offs[None, :], g_cast, mask=mask_2d)
        tl.store(base_gu + (D_FF + d_offs[None, :]), u_cast, mask=mask_2d)

        g = g_cast.to(tl.float32)
        u = u_cast.to(tl.float32)
        pos = g > 0.0
        g_pos = tl.where(pos, g, 1.0)
        s = tl.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = tl.log2(g_pos)
        a = tl.where(pos, tl.exp2(p * log2_g), g)
        act = (a * tl.sigmoid(g) * u).to(ACT_ptr.dtype.element_ty)
        tl.store(
            ACT_ptr + n_offs[:, None].to(tl.int64) * stride_actn + d_offs[None, :],
            act,
            mask=mask_2d,
        )

    @triton.jit
    def _down_dx_powlu_bwd_kernel(
        DOUT_ptr,
        WDOWN_ptr,
        GU_ptr,
        DGU_ptr,
        N,
        D,
        D_FF,
        stride_don,
        stride_wdrow,
        stride_gun,
        stride_dgun,
        USE_IEEE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused `d_act = d_out @ W_down` + division-free PowLU m=3 backward epilogue."""
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        n_mask = n_offs < N
        d_mask = d_offs < D_FF
        mask_2d = n_mask[:, None] & d_mask[None, :]

        acc_da = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        for k_start in range(0, D, BLOCK_K):
            k_idx = k_start + k_offs
            k_mask = k_idx < D
            do_tile = tl.load(
                DOUT_ptr + n_offs[:, None].to(tl.int64) * stride_don + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # W_down is [D, D_FF]; load [BLOCK_K, BLOCK_D]
            wd_tile = tl.load(
                WDOWN_ptr + k_idx[:, None].to(tl.int64) * stride_wdrow + d_offs[None, :],
                mask=k_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                acc_da = tl.dot(
                    do_tile.to(tl.float32),
                    wd_tile.to(tl.float32),
                    acc=acc_da,
                    input_precision="ieee",
                    out_dtype=tl.float32,
                )
            else:
                acc_da = tl.dot(do_tile, wd_tile, acc=acc_da, out_dtype=tl.float32)

        dy = acc_da
        base_gu = GU_ptr + n_offs[:, None].to(tl.int64) * stride_gun
        g = tl.load(base_gu + d_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        u = tl.load(base_gu + (D_FF + d_offs[None, :]), mask=mask_2d, other=0.0).to(tl.float32)

        pos = g > 0.0
        g_pos = tl.where(pos, g, 1.0)
        s = tl.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = tl.log2(g_pos)
        a = tl.where(pos, tl.exp2(p * log2_g), g)
        sig = tl.sigmoid(g)
        phi = a * sig

        raw_exp_arg = (p - 1.0) * log2_g
        exp_arg = tl.minimum(tl.maximum(raw_exp_arg, -126.0), 80.0)
        a_prime_pos = p * tl.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
        a_prime_pos = tl.where(raw_exp_arg < -126.0, 0.0, a_prime_pos)
        a_prime = tl.where(pos, a_prime_pos, 1.0)
        phi_prime = a_prime * sig + a * sig * (1.0 - sig)

        d_up = dy * phi
        d_gate = dy * u * phi_prime

        base_dgu = DGU_ptr + n_offs[:, None].to(tl.int64) * stride_dgun
        out_ty = DGU_ptr.dtype.element_ty
        tl.store(base_dgu + d_offs[None, :], d_gate.to(out_ty), mask=mask_2d)
        tl.store(base_dgu + (D_FF + d_offs[None, :]), d_up.to(out_ty), mask=mask_2d)


@torch.library.custom_op("looped_engram::fused_gate_up_powlu_fwd", mutates_args=())
def _fused_gate_up_powlu_fwd_op(
    x: torch.Tensor, w_gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    d_ff = w_gate_up.shape[0] // 2
    if w_gate_up.shape != (2 * d_ff, D):
        raise ValueError(f"w_gate_up shape {tuple(w_gate_up.shape)} incompatible with x dim {D}")
    if (
        (not HAS_TRITON)
        or (not x.is_cuda)
        or (w_gate_up.device != x.device)
        or (x.dtype == torch.float64)
        or (D < 16)
        or (d_ff < 16)
    ):
        return _gate_up_powlu_fwd_ref(x, w_gate_up)

    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, D).contiguous()
    w_mm = (w_gate_up if w_gate_up.dtype == x_2d.dtype else w_gate_up.to(dtype=x_2d.dtype)).contiguous()
    N = x_2d.shape[0]
    act = torch.empty((N, d_ff), dtype=x_2d.dtype, device=x.device)
    gu = torch.empty((N, 2 * d_ff), dtype=x_2d.dtype, device=x.device)
    if N > 0:
        block_n, block_d, block_k = 64, 64, 64
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _gate_up_powlu_fwd_kernel[grid](
            x_2d,
            w_mm,
            act,
            gu,
            N,
            D,
            d_ff,
            x_2d.stride(0),
            w_mm.stride(0),
            act.stride(0),
            gu.stride(0),
            USE_IEEE=(x_2d.dtype == torch.float32),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return act.view(*orig_shape, d_ff), gu.view(*orig_shape, 2 * d_ff)


@_fused_gate_up_powlu_fwd_op.register_fake
def _fused_gate_up_powlu_fwd_fake(
    x: torch.Tensor, w_gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_ff = w_gate_up.shape[0] // 2
    orig_shape = x.shape[:-1]
    return (
        torch.empty((*orig_shape, d_ff), dtype=x.dtype, device=x.device),
        torch.empty((*orig_shape, 2 * d_ff), dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("looped_engram::fused_down_dx_powlu_bwd", mutates_args=())
def _fused_down_dx_powlu_bwd_op(
    d_out: torch.Tensor, w_down: torch.Tensor, gate_up: torch.Tensor
) -> torch.Tensor:
    D = d_out.shape[-1]
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"fused_down_dx_powlu_bwd expects even gate_up last dim, got {gate_up.shape[-1]}")
    d_ff = gate_up.shape[-1] // 2
    if w_down.ndim != 2 or tuple(w_down.shape) != (D, d_ff):
        raise ValueError(
            f"fused_down_dx_powlu_bwd weight shape mismatch: w_down={tuple(w_down.shape)} "
            f"expected ({D}, {d_ff})"
        )
    if (
        (not HAS_TRITON)
        or (not d_out.is_cuda)
        or (w_down.device != d_out.device)
        or (gate_up.device != d_out.device)
        or (d_out.dtype == torch.float64)
        or (D < 16)
        or (d_ff < 16)
    ):
        return _down_dx_powlu_bwd_ref(d_out, w_down, gate_up)

    orig_shape = gate_up.shape
    do_2d = d_out.reshape(-1, D).contiguous()
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    wd_mm = (w_down if w_down.dtype == do_2d.dtype else w_down.to(dtype=do_2d.dtype)).contiguous()
    N = do_2d.shape[0]
    dgu = torch.empty_like(gu_2d)
    if N > 0:
        block_n, block_d, block_k = 64, 64, 64
        grid = (triton.cdiv(N, block_n), triton.cdiv(d_ff, block_d))
        _down_dx_powlu_bwd_kernel[grid](
            do_2d,
            wd_mm,
            gu_2d,
            dgu,
            N,
            D,
            d_ff,
            do_2d.stride(0),
            wd_mm.stride(0),
            gu_2d.stride(0),
            dgu.stride(0),
            USE_IEEE=(do_2d.dtype == torch.float32),
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return dgu.view(orig_shape)


@_fused_down_dx_powlu_bwd_op.register_fake
def _fused_down_dx_powlu_bwd_fake(
    d_out: torch.Tensor, w_down: torch.Tensor, gate_up: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(gate_up, memory_format=torch.contiguous_format)


@torch.library.custom_op("looped_engram::fused_powlu_mlp_fwd", mutates_args=())
def _fused_powlu_mlp_fwd_op(
    x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    act, gate_up = _fused_gate_up_powlu_fwd_op(x, w_gate_up)
    w_d = w_down if w_down.dtype == act.dtype else w_down.to(dtype=act.dtype)
    out = F.linear(act, w_d).contiguous()
    return out, act, gate_up


@_fused_powlu_mlp_fwd_op.register_fake
def _fused_powlu_mlp_fwd_fake(
    x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_ff = w_gate_up.shape[0] // 2
    out_dim = w_down.shape[0]
    orig_shape = x.shape[:-1]
    return (
        torch.empty((*orig_shape, out_dim), dtype=x.dtype, device=x.device),
        torch.empty((*orig_shape, d_ff), dtype=x.dtype, device=x.device),
        torch.empty((*orig_shape, 2 * d_ff), dtype=x.dtype, device=x.device),
    )


def _fused_powlu_mlp_setup_context(ctx, inputs, output):
    x, w_gate_up, w_down = inputs
    _out, act, gate_up = output
    # P2-5: avoid materializing zero grads for discarded `act`/`gate_up` outputs; the
    # production `fused_powlu_mlp` only uses `out`, so backward receives None and
    # skips the redundant `_fused_powlu_m3_bwd_op`/add work.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, w_gate_up, w_down, act, gate_up)


def _fused_powlu_mlp_backward(ctx, d_out, d_act, d_gu):
    x, w_gate_up, w_down, act, gate_up = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dwgu = bool(ctx.needs_input_grad[1])
    needs_dwdown = bool(ctx.needs_input_grad[2])
    if (d_out is None and d_act is None and d_gu is None) or not (
        needs_dx or needs_dwgu or needs_dwdown
    ):
        return None, None, None

    D = x.shape[-1]
    out_dim = w_down.shape[0]
    d_ff = w_down.shape[1]
    do_2d = d_out.reshape(-1, out_dim) if d_out is not None else None
    act_2d = act.reshape(-1, d_ff)
    x_2d = x.reshape(-1, D)

    dw_down = None
    if needs_dwdown:
        if do_2d is None:
            dw_down = torch.zeros_like(w_down)
        elif (
            do_2d.is_cuda
            and do_2d.dtype in (torch.bfloat16, torch.float16)
            and w_down.dtype == torch.float32
        ):
            dw_down = torch.mm(do_2d.t(), act_2d, out_dtype=torch.float32)
        else:
            dw_down = torch.mm(do_2d.t(), act_2d).to(dtype=w_down.dtype)

    # P2-31: fold direct gradients on the auxiliary `act`/`gate_up` outputs instead of
    # silently dropping them when a consumer uses those outputs directly.
    dx = dw_gu = None
    d_gu_total = d_gu.reshape(-1, 2 * d_ff) if d_gu is not None else None
    if do_2d is not None:
        d_gu_from_out = _fused_down_dx_powlu_bwd_op(
            d_out, w_down, gate_up
        ).reshape(-1, 2 * d_ff)
        d_gu_total = (
            d_gu_from_out
            if d_gu_total is None
            else (d_gu_total.to(dtype=d_gu_from_out.dtype) + d_gu_from_out)
        )
    if d_act is not None:
        d_act_2d = d_act.reshape(-1, d_ff).contiguous()
        gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
        d_gu_from_act = _fused_powlu_m3_bwd_op(d_act_2d, gu_2d).reshape(-1, 2 * d_ff)
        d_gu_total = (
            d_gu_from_act
            if d_gu_total is None
            else (d_gu_total.to(dtype=d_gu_from_act.dtype) + d_gu_from_act)
        )
    if d_gu_total is not None and (needs_dx or needs_dwgu):
        if needs_dx:
            w_gu_mm = w_gate_up if w_gate_up.dtype == d_gu_total.dtype else w_gate_up.to(dtype=d_gu_total.dtype)
            dx = torch.mm(d_gu_total, w_gu_mm).to(dtype=x.dtype).view(x.shape)
        if needs_dwgu:
            if (
                d_gu_total.is_cuda
                and d_gu_total.dtype in (torch.bfloat16, torch.float16)
                and w_gate_up.dtype == torch.float32
            ):
                dw_gu = torch.mm(d_gu_total.t(), x_2d, out_dtype=torch.float32)
            else:
                dw_gu = torch.mm(d_gu_total.t(), x_2d).to(dtype=w_gate_up.dtype)
    return dx, dw_gu, dw_down


_fused_powlu_mlp_fwd_op.register_autograd(
    _fused_powlu_mlp_backward, setup_context=_fused_powlu_mlp_setup_context
)


def fused_powlu_mlp(
    x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """Opt-in lossless dual-acc `gate_up + PowLU` fwd + `down_dX + PowLU` bwd MLP."""
    out, _, _ = _fused_powlu_mlp_fwd_op(x, w_gate_up, w_down)
    return out


# ---------------------------------------------------------------------------
# B5: Opt-in ConformalG2 Pointwise Fusions
#   1. `fused_conformal_g2_blend`: optional residual add + G=2 group-tied lerp
#      `lerp(h + residual, h_prelude, g2[0 if d < D//2 else 1])` in one pass.
#   2. `fused_conformal_g2_rot`: orthogonal planar Givens exit rotation Q(r)
#      in one BLOCK_D=1024 register pass (zero stack/flatten copies).
# ---------------------------------------------------------------------------


def _conformal_g2_blend_fwd_ref(
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
) -> torch.Tensor:
    c_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    hf = h.to(c_dtype)
    if has_residual:
        hf = hf + residual.to(c_dtype)
    pf = h_prelude.to(c_dtype)
    gf = g2.to(c_dtype)
    half = h.shape[-1] // 2
    out0 = torch.lerp(hf[..., :half], pf[..., :half], gf[0])
    out1 = torch.lerp(hf[..., half:], pf[..., half:], gf[1])
    return torch.cat((out0, out1), dim=-1).to(dtype=h.dtype).contiguous()


def _conformal_g2_blend_bwd_ref(
    dy: torch.Tensor,
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
    needs_dh: bool,
    needs_dp: bool,
    needs_dg: bool,
    needs_dres: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    dyf = dy.to(c_dtype)
    gf = g2.to(c_dtype)
    half = h.shape[-1] // 2
    dy0, dy1 = dyf[..., :half], dyf[..., half:]
    if needs_dh or (needs_dres and has_residual):
        dh_f = torch.cat((dy0 * (1.0 - gf[0]), dy1 * (1.0 - gf[1])), dim=-1)
        dh = dh_f.to(dtype=h.dtype).clone(memory_format=torch.contiguous_format) if needs_dh else torch.empty((0,), dtype=h.dtype, device=h.device)
        dres = dh_f.to(dtype=residual.dtype).clone(memory_format=torch.contiguous_format) if (needs_dres and has_residual) else torch.empty((0,), dtype=h.dtype, device=h.device)
    else:
        dh = torch.empty((0,), dtype=h.dtype, device=h.device)
        dres = torch.empty((0,), dtype=h.dtype, device=h.device)
    if needs_dp:
        dp = torch.cat((dy0 * gf[0], dy1 * gf[1]), dim=-1).to(dtype=h_prelude.dtype).clone(memory_format=torch.contiguous_format)
    else:
        dp = torch.empty((0,), dtype=h_prelude.dtype, device=h_prelude.device)
    if needs_dg:
        hf = h.to(c_dtype)
        if has_residual:
            hf = hf + residual.to(c_dtype)
        pf = h_prelude.to(c_dtype)
        dg0 = (dy0 * (pf[..., :half] - hf[..., :half])).sum()
        dg1 = (dy1 * (pf[..., half:] - hf[..., half:])).sum()
        dg = torch.stack((dg0, dg1)).to(dtype=g2.dtype).contiguous()
    else:
        dg = torch.empty((0,), dtype=g2.dtype, device=g2.device)
    return dh, dp, dg, dres


if HAS_TRITON:

    @triton.jit
    def _conformal_g2_blend_fwd_kernel(
        H_ptr,
        P_ptr,
        RES_ptr,
        G2_ptr,
        OUT_ptr,
        N,
        D,
        HALF_D,
        stride_h,
        stride_p,
        stride_res,
        stride_out,
        BLOCK_D: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        g0 = tl.load(G2_ptr + 0).to(tl.float32)
        g1 = tl.load(G2_ptr + 1).to(tl.float32)
        g = tl.where(d_offs < HALF_D, g0, g1)

        h = tl.load(H_ptr + row * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            h = h + tl.load(RES_ptr + row * stride_res + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        p = tl.load(P_ptr + row * stride_p + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        out = h + g * (p - h)
        tl.store(OUT_ptr + row * stride_out + d_offs, out.to(OUT_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _conformal_g2_blend_bwd_kernel(
        DY_ptr,
        H_ptr,
        P_ptr,
        RES_ptr,
        G2_ptr,
        DH_ptr,
        DP_ptr,
        DG_PART_ptr,
        N,
        D,
        HALF_D,
        NUM_PROGS,
        stride_dy,
        stride_h,
        stride_p,
        stride_res,
        stride_dh,
        stride_dp,
        BLOCK_D: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DP: tl.constexpr,
        NEEDS_DG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        is_lo = (d_offs < HALF_D) & d_mask
        is_hi = (d_offs >= HALF_D) & d_mask
        g0 = tl.load(G2_ptr + 0).to(tl.float32)
        g1 = tl.load(G2_ptr + 1).to(tl.float32)
        g = tl.where(d_offs < HALF_D, g0, g1)
        one_minus_g = 1.0 - g

        dg0_acc = 0.0
        dg1_acc = 0.0
        for row in range(pid, N, NUM_PROGS):
            row_i64 = row.to(tl.int64)
            dy = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            if NEEDS_DH:
                tl.store(DH_ptr + row_i64 * stride_dh + d_offs, (dy * one_minus_g).to(DH_ptr.dtype.element_ty), mask=d_mask)
            if NEEDS_DP:
                tl.store(DP_ptr + row_i64 * stride_dp + d_offs, (dy * g).to(DP_ptr.dtype.element_ty), mask=d_mask)
            if NEEDS_DG:
                h = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    h = h + tl.load(RES_ptr + row_i64 * stride_res + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                p = tl.load(P_ptr + row_i64 * stride_p + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                prod = dy * (p - h)
                dg0_acc = dg0_acc + tl.sum(tl.where(is_lo, prod, 0.0), axis=0)
                dg1_acc = dg1_acc + tl.sum(tl.where(is_hi, prod, 0.0), axis=0)

        if NEEDS_DG:
            tl.store(DG_PART_ptr + pid_i64 * 2 + 0, dg0_acc)
            tl.store(DG_PART_ptr + pid_i64 * 2 + 1, dg1_acc)

    @triton.jit
    def _conformal_g2_rot_fwd_kernel(
        H_ptr,
        COS_ptr,
        SIN_ptr,
        Y_ptr,
        N,
        D,
        stride_h,
        stride_y,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        half_offs = tl.arange(0, BLOCK_HALF)
        half_mask = half_offs < (D // 2)
        hf = tl.load(H_ptr + row * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h0, h1 = tl.split(tl.reshape(hf, [BLOCK_HALF, 2]))
        c = tl.load(COS_ptr + half_offs, mask=half_mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + half_offs, mask=half_mask, other=0.0).to(tl.float32)
        y0 = h0 * c - h1 * s
        y1 = h0 * s + h1 * c
        y = tl.reshape(tl.join(y0, y1), [BLOCK_D]).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _conformal_g2_rot_bwd_kernel(
        DY_ptr,
        H_ptr,
        COS_ptr,
        SIN_ptr,
        DH_ptr,
        DC_PART_ptr,
        DS_PART_ptr,
        N,
        D,
        NUM_PROGS,
        stride_dy,
        stride_h,
        stride_dh,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DC: tl.constexpr,
        NEEDS_DS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        half_d = D // 2
        half_offs = tl.arange(0, BLOCK_HALF)
        half_mask = half_offs < half_d
        c = tl.load(COS_ptr + half_offs, mask=half_mask, other=1.0).to(tl.float32)
        s = tl.load(SIN_ptr + half_offs, mask=half_mask, other=0.0).to(tl.float32)
        dc_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        ds_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            row_i64 = row.to(tl.int64)
            dyf = tl.load(DY_ptr + row_i64 * stride_dy + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dy0, dy1 = tl.split(tl.reshape(dyf, [BLOCK_HALF, 2]))
            if NEEDS_DH:
                dh0 = dy0 * c + dy1 * s
                dh1 = -dy0 * s + dy1 * c
                dh = tl.reshape(tl.join(dh0, dh1), [BLOCK_D]).to(DH_ptr.dtype.element_ty)
                tl.store(DH_ptr + row_i64 * stride_dh + d_offs, dh, mask=d_mask)
            if NEEDS_DC or NEEDS_DS:
                hf = tl.load(H_ptr + row_i64 * stride_h + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                h0, h1 = tl.split(tl.reshape(hf, [BLOCK_HALF, 2]))
                if NEEDS_DC:
                    dc_acc = dc_acc + dy0 * h0 + dy1 * h1
                if NEEDS_DS:
                    ds_acc = ds_acc - dy0 * h1 + dy1 * h0

        if NEEDS_DC:
            tl.store(DC_PART_ptr + pid_i64 * half_d + half_offs, dc_acc, mask=half_mask)
        if NEEDS_DS:
            tl.store(DS_PART_ptr + pid_i64 * half_d + half_offs, ds_acc, mask=half_mask)


@torch.library.custom_op("looped_engram::conformal_g2_blend_fwd", mutates_args=())
def _conformal_g2_blend_fwd_op(
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
) -> torch.Tensor:
    D = h.shape[-1]
    device = h.device
    same_cuda = (
        h.is_cuda
        and h_prelude.device == device
        and g2.device == device
        and ((not has_residual) or residual.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or (D % 2 != 0)
        or h.dtype == torch.float64
        or h_prelude.dtype == torch.float64
        or g2.dtype == torch.float64
        or (has_residual and residual.dtype == torch.float64)
    ):
        return _conformal_g2_blend_fwd_ref(h, h_prelude, g2, residual, bool(has_residual))

    orig_shape = h.shape
    h_2d = h.reshape(-1, D).contiguous()
    p_2d = h_prelude.reshape(-1, D).contiguous()
    res_2d = residual.reshape(-1, D).contiguous() if has_residual else torch.empty((1,), dtype=h.dtype, device=device)
    g2_c = g2.contiguous()
    N = h_2d.shape[0]
    out_2d = torch.empty_like(h_2d)
    if N > 0:
        _conformal_g2_blend_fwd_kernel[(N,)](
            h_2d,
            p_2d,
            res_2d,
            g2_c,
            out_2d,
            N,
            D,
            D // 2,
            h_2d.stride(0),
            p_2d.stride(0),
            res_2d.stride(0) if has_residual else 0,
            out_2d.stride(0),
            BLOCK_D=1024,
            HAS_RESIDUAL=bool(has_residual),
            num_warps=4,
        )
    return out_2d.view(orig_shape)


@_conformal_g2_blend_fwd_op.register_fake
def _conformal_g2_blend_fwd_fake(
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
) -> torch.Tensor:
    return torch.empty_like(h, memory_format=torch.contiguous_format)


@torch.library.custom_op("looped_engram::conformal_g2_blend_bwd", mutates_args=())
def _conformal_g2_blend_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
    needs_dh: bool,
    needs_dp: bool,
    needs_dg: bool,
    needs_dres: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    D = h.shape[-1]
    device = h.device
    same_cuda = (
        h.is_cuda
        and dy.device == device
        and h_prelude.device == device
        and g2.device == device
        and ((not has_residual) or residual.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or (D % 2 != 0)
        or h.dtype == torch.float64
        or dy.dtype == torch.float64
        or h_prelude.dtype == torch.float64
        or g2.dtype == torch.float64
        or (has_residual and residual.dtype == torch.float64)
    ):
        return _conformal_g2_blend_bwd_ref(
            dy, h, h_prelude, g2, residual, bool(has_residual),
            bool(needs_dh), bool(needs_dp), bool(needs_dg), bool(needs_dres),
        )

    orig_shape = h.shape
    dy_2d = dy.reshape(-1, D).contiguous()
    h_2d = h.reshape(-1, D).contiguous()
    p_2d = h_prelude.reshape(-1, D).contiguous()
    res_2d = residual.reshape(-1, D).contiguous() if has_residual else torch.empty((1,), dtype=h.dtype, device=device)
    g2_c = g2.contiguous()
    N = h_2d.shape[0]
    if N == 0:
        return (
            torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
            torch.zeros_like(h_prelude) if needs_dp else torch.empty((0,), dtype=h_prelude.dtype, device=device),
            torch.zeros_like(g2) if needs_dg else torch.empty((0,), dtype=g2.dtype, device=device),
            torch.zeros_like(residual) if (needs_dres and has_residual) else torch.empty((0,), dtype=h.dtype, device=device),
        )
    need_dh_any = bool(needs_dh or (needs_dres and has_residual))
    dh_2d = torch.empty_like(h_2d) if need_dh_any else torch.empty((1,), dtype=h.dtype, device=device)
    dp_2d = torch.empty_like(p_2d) if needs_dp else torch.empty((1,), dtype=h_prelude.dtype, device=device)
    num_progs = min(N, _get_add_rms_max_progs(device))
    dg_part = torch.empty((num_progs, 2), dtype=torch.float32, device=device) if needs_dg else torch.empty((1,), dtype=torch.float32, device=device)
    _conformal_g2_blend_bwd_kernel[(num_progs,)](
        dy_2d,
        h_2d,
        p_2d,
        res_2d,
        g2_c,
        dh_2d,
        dp_2d,
        dg_part,
        N,
        D,
        D // 2,
        num_progs,
        dy_2d.stride(0),
        h_2d.stride(0),
        p_2d.stride(0),
        res_2d.stride(0) if has_residual else 0,
        dh_2d.stride(0) if need_dh_any else 0,
        dp_2d.stride(0) if needs_dp else 0,
        BLOCK_D=1024,
        HAS_RESIDUAL=bool(has_residual),
        NEEDS_DH=need_dh_any,
        NEEDS_DP=bool(needs_dp),
        NEEDS_DG=bool(needs_dg),
        num_warps=4,
    )
    dh_out = dh_2d.view(orig_shape) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
    dp_out = dp_2d.view(orig_shape) if needs_dp else torch.empty((0,), dtype=h_prelude.dtype, device=device)
    dg_out = dg_part.sum(dim=0).to(dtype=g2.dtype).contiguous() if needs_dg else torch.empty((0,), dtype=g2.dtype, device=device)
    dres_out = dh_2d.view(orig_shape).to(dtype=residual.dtype).clone(memory_format=torch.contiguous_format) if (needs_dres and has_residual) else torch.empty((0,), dtype=h.dtype, device=device)
    return dh_out, dp_out, dg_out, dres_out


@_conformal_g2_blend_bwd_op.register_fake
def _conformal_g2_blend_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
    needs_dh: bool,
    needs_dp: bool,
    needs_dg: bool,
    needs_dres: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(h, memory_format=torch.contiguous_format) if needs_dh else torch.empty((0,), dtype=h.dtype, device=h.device),
        torch.empty_like(h_prelude, memory_format=torch.contiguous_format) if needs_dp else torch.empty((0,), dtype=h_prelude.dtype, device=h_prelude.device),
        torch.empty_like(g2, memory_format=torch.contiguous_format) if needs_dg else torch.empty((0,), dtype=g2.dtype, device=g2.device),
        torch.empty_like(residual, memory_format=torch.contiguous_format) if (needs_dres and has_residual) else torch.empty((0,), dtype=h.dtype, device=h.device),
    )


def _conformal_g2_blend_setup_context(ctx, inputs, output):
    h, h_prelude, g2, residual, has_residual = inputs
    ctx.save_for_backward(h, h_prelude, g2, residual)
    ctx.has_residual = bool(has_residual)


def _conformal_g2_blend_backward(ctx, dy):
    h, h_prelude, g2, residual = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dp = bool(ctx.needs_input_grad[1])
    needs_dg = bool(ctx.needs_input_grad[2])
    needs_dres = bool(ctx.needs_input_grad[3]) and ctx.has_residual
    if dy is None or not (needs_dh or needs_dp or needs_dg or needs_dres):
        return None, None, None, None, None
    dh, dp, dg, dres = _conformal_g2_blend_bwd_op(
        dy, h, h_prelude, g2, residual, ctx.has_residual,
        needs_dh, needs_dp, needs_dg, needs_dres,
    )
    return (
        dh if needs_dh else None,
        dp if needs_dp else None,
        dg if needs_dg else None,
        dres if needs_dres else None,
        None,
    )


_conformal_g2_blend_fwd_op.register_autograd(
    _conformal_g2_blend_backward, setup_context=_conformal_g2_blend_setup_context
)


def fused_conformal_g2_blend(
    h: torch.Tensor,
    h_prelude: torch.Tensor,
    g2: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused optional residual add + ConformalG2 G=2 group-tied prelude blend."""
    has_res = residual is not None
    res_arg = residual if has_res else torch.empty((0,), dtype=h.dtype, device=h.device)
    return _conformal_g2_blend_fwd_op(h, h_prelude, g2, res_arg, bool(has_res))


def _conformal_g2_rot_fwd_ref(
    h: torch.Tensor, rot_cos: torch.Tensor, rot_sin: torch.Tensor
) -> torch.Tensor:
    c_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    hf = h.to(c_dtype)
    c = rot_cos.to(c_dtype)
    s = rot_sin.to(c_dtype)
    x0 = hf[..., 0::2]
    x1 = hf[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(dtype=h.dtype).contiguous()


def _conformal_g2_rot_bwd_ref(
    dy: torch.Tensor,
    h: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    needs_dh: bool,
    needs_dc: bool,
    needs_ds: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    dyf = dy.to(c_dtype)
    c = rot_cos.to(c_dtype)
    s = rot_sin.to(c_dtype)
    dy0 = dyf[..., 0::2]
    dy1 = dyf[..., 1::2]
    reduce_dims = tuple(range(dyf.ndim - 1))
    if needs_dh:
        dh0 = dy0 * c + dy1 * s
        dh1 = -dy0 * s + dy1 * c
        dh = torch.stack((dh0, dh1), dim=-1).flatten(-2).to(dtype=h.dtype).contiguous()
    else:
        dh = torch.empty((0,), dtype=h.dtype, device=h.device)
    if needs_dc or needs_ds:
        hf = h.to(c_dtype)
        h0 = hf[..., 0::2]
        h1 = hf[..., 1::2]
        dc = (dy0 * h0 + dy1 * h1).sum(dim=reduce_dims).to(dtype=rot_cos.dtype).contiguous() if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=rot_cos.device)
        ds = (-dy0 * h1 + dy1 * h0).sum(dim=reduce_dims).to(dtype=rot_sin.dtype).contiguous() if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=rot_sin.device)
    else:
        dc = torch.empty((0,), dtype=rot_cos.dtype, device=rot_cos.device)
        ds = torch.empty((0,), dtype=rot_sin.dtype, device=rot_sin.device)
    return dh, dc, ds


@torch.library.custom_op("looped_engram::conformal_g2_rot_fwd", mutates_args=())
def _conformal_g2_rot_fwd_op(
    h: torch.Tensor, rot_cos: torch.Tensor, rot_sin: torch.Tensor
) -> torch.Tensor:
    D = h.shape[-1]
    device = h.device
    same_cuda = h.is_cuda and rot_cos.device == device and rot_sin.device == device
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or (D % 2 != 0)
        or h.dtype == torch.float64
        or rot_cos.dtype == torch.float64
        or rot_sin.dtype == torch.float64
    ):
        return _conformal_g2_rot_fwd_ref(h, rot_cos, rot_sin)
    orig_shape = h.shape
    h_2d = h.reshape(-1, D).contiguous()
    N = h_2d.shape[0]
    y_2d = torch.empty_like(h_2d)
    if N > 0:
        _conformal_g2_rot_fwd_kernel[(N,)](
            h_2d,
            rot_cos.contiguous(),
            rot_sin.contiguous(),
            y_2d,
            N,
            D,
            h_2d.stride(0),
            y_2d.stride(0),
            BLOCK_D=1024,
            BLOCK_HALF=512,
            num_warps=4,
        )
    return y_2d.view(orig_shape)


@_conformal_g2_rot_fwd_op.register_fake
def _conformal_g2_rot_fwd_fake(
    h: torch.Tensor, rot_cos: torch.Tensor, rot_sin: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(h, memory_format=torch.contiguous_format)


@torch.library.custom_op("looped_engram::conformal_g2_rot_bwd", mutates_args=())
def _conformal_g2_rot_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    needs_dh: bool,
    needs_dc: bool,
    needs_ds: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = h.shape[-1]
    device = h.device
    same_cuda = (
        h.is_cuda and dy.device == device and rot_cos.device == device and rot_sin.device == device
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or D <= 0
        or D > 1024
        or (D % 2 != 0)
        or h.dtype == torch.float64
        or dy.dtype == torch.float64
        or rot_cos.dtype == torch.float64
        or rot_sin.dtype == torch.float64
    ):
        return _conformal_g2_rot_bwd_ref(dy, h, rot_cos, rot_sin, bool(needs_dh), bool(needs_dc), bool(needs_ds))
    orig_shape = h.shape
    dy_2d = dy.reshape(-1, D).contiguous()
    h_2d = h.reshape(-1, D).contiguous()
    N = h_2d.shape[0]
    half_d = D // 2
    if N == 0:
        return (
            torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
            torch.zeros_like(rot_cos) if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=device),
            torch.zeros_like(rot_sin) if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=device),
        )
    dh_2d = torch.empty_like(h_2d) if needs_dh else torch.empty((1,), dtype=h.dtype, device=device)
    num_progs = min(N, _get_add_rms_max_progs(device))
    dc_part = torch.empty((num_progs, half_d), dtype=torch.float32, device=device) if needs_dc else torch.empty((1,), dtype=torch.float32, device=device)
    ds_part = torch.empty((num_progs, half_d), dtype=torch.float32, device=device) if needs_ds else torch.empty((1,), dtype=torch.float32, device=device)
    _conformal_g2_rot_bwd_kernel[(num_progs,)](
        dy_2d,
        h_2d,
        rot_cos.contiguous(),
        rot_sin.contiguous(),
        dh_2d,
        dc_part,
        ds_part,
        N,
        D,
        num_progs,
        dy_2d.stride(0),
        h_2d.stride(0),
        dh_2d.stride(0) if needs_dh else 0,
        BLOCK_D=1024,
        BLOCK_HALF=512,
        NEEDS_DH=bool(needs_dh),
        NEEDS_DC=bool(needs_dc),
        NEEDS_DS=bool(needs_ds),
        num_warps=4,
    )
    return (
        dh_2d.view(orig_shape) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device),
        dc_part.sum(dim=0).to(dtype=rot_cos.dtype).contiguous() if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=device),
        ds_part.sum(dim=0).to(dtype=rot_sin.dtype).contiguous() if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=device),
    )


@_conformal_g2_rot_bwd_op.register_fake
def _conformal_g2_rot_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    rot_cos: torch.Tensor,
    rot_sin: torch.Tensor,
    needs_dh: bool,
    needs_dc: bool,
    needs_ds: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(h, memory_format=torch.contiguous_format) if needs_dh else torch.empty((0,), dtype=h.dtype, device=h.device),
        torch.empty_like(rot_cos, memory_format=torch.contiguous_format) if needs_dc else torch.empty((0,), dtype=rot_cos.dtype, device=rot_cos.device),
        torch.empty_like(rot_sin, memory_format=torch.contiguous_format) if needs_ds else torch.empty((0,), dtype=rot_sin.dtype, device=rot_sin.device),
    )


def _conformal_g2_rot_setup_context(ctx, inputs, output):
    h, rot_cos, rot_sin = inputs
    ctx.save_for_backward(h, rot_cos, rot_sin)


def _conformal_g2_rot_backward(ctx, dy):
    h, rot_cos, rot_sin = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dc = bool(ctx.needs_input_grad[1])
    needs_ds = bool(ctx.needs_input_grad[2])
    if dy is None or not (needs_dh or needs_dc or needs_ds):
        return None, None, None
    dh, dc, ds = _conformal_g2_rot_bwd_op(dy, h, rot_cos, rot_sin, needs_dh, needs_dc, needs_ds)
    return (
        dh if needs_dh else None,
        dc if needs_dc else None,
        ds if needs_ds else None,
    )


_conformal_g2_rot_fwd_op.register_autograd(
    _conformal_g2_rot_backward, setup_context=_conformal_g2_rot_setup_context
)


def fused_conformal_g2_rot(
    h: torch.Tensor, rot_cos: torch.Tensor, rot_sin: torch.Tensor
) -> torch.Tensor:
    """Fused ConformalG2 orthogonal planar Givens exit rotation Q(r)."""
    return _conformal_g2_rot_fwd_op(h, rot_cos, rot_sin)


# ---------------------------------------------------------------------------
# A2 (Promoted to Wave 4 Core): Single-Pass Fused Post-Attention Epilogue
#   Fuses:
#     1. Zero-KV Sink LSE scaling: lse_sink = logaddexp(lse_raw, s_sink),
#        o_sink = sigmoid(lse_raw - s_sink) * out_raw
#     2. DeltaLoop v5 pre-W_O Unit-RMS + soft erasure:
#        r = rsqrt(mean(o_sink^2) + eps), u = r * o_sink (= delta_p_cur),
#        u_erased = u - (2*sigmoid(e_h)) * mean(u * p) * p
#     3. GatedAttn + BHTD -> BT(HD) transpose: y = sigmoid(gl + gb) * u_erased
#
#   Eliminates the LIVE 107x wrong-sign BF16 `d_sink` cancellation bug on
#   DeltaLoop v5 core blocks via the exact identity:
#     delta_attn = <dO_sink, O_sink> = (eps * r^2) * <du, u>
#     d(s_sink)_h = -sum_{b,t} exp(s_sink_h - lse_sink_{b,h,t}) * delta_attn
#   while keeping `delta_gate = <dy, g * u_erased>` strictly separate.
# ---------------------------------------------------------------------------


def _post_attn_sink_delta_gate_transpose_fwd_ref(
    out_raw: torch.Tensor,
    lse_raw: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    save_out_sink: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = out_raw.shape
    device = out_raw.device
    c_dtype = torch.float64 if out_raw.dtype == torch.float64 else torch.float32
    rstd_dtype = torch.float64 if c_dtype == torch.float64 else torch.float32

    o_f = out_raw.to(c_dtype)
    if has_sink:
        s_h = sink_logit.to(c_dtype).view(1, H, 1)
        lse_f = lse_raw.to(c_dtype)
        lse_sink_f = torch.logaddexp(lse_f, s_h)
        alpha = torch.sigmoid(lse_f - s_h)
        o_f = o_f * alpha.unsqueeze(-1)
        lse_sink = lse_sink_f.to(rstd_dtype).contiguous()
    else:
        lse_sink = torch.empty((0,), dtype=rstd_dtype, device=device)

    if save_out_sink:
        out_sink = torch.empty_like(out_raw)
        out_sink.copy_(o_f.to(dtype=out_raw.dtype))
    else:
        out_sink = torch.empty((0,), dtype=out_raw.dtype, device=device)

    if has_deltaloop:
        r = torch.rsqrt(o_f.pow(2).mean(dim=-1) + float(norm_eps))  # (B, H, T)
        u = o_f * r.unsqueeze(-1)
        delta_p_cur = u.to(dtype=out_raw.dtype).clone(memory_format=torch.contiguous_format)
        delta_rstd = r.to(rstd_dtype).clone(memory_format=torch.contiguous_format)
        if has_prev_p:
            beta = 2.0 * torch.sigmoid(delta_erasure_logit.to(c_dtype)).view(1, H, 1, 1)
            p_f = delta_prev_p.to(c_dtype)
            proj_c = (u * p_f).mean(dim=-1, keepdim=True)
            u_erased = u - beta * proj_c * p_f
        else:
            u_erased = u
    else:
        delta_p_cur = torch.empty((0,), dtype=out_raw.dtype, device=device)
        delta_rstd = torch.empty((0,), dtype=rstd_dtype, device=device)
        u_erased = o_f

    u_bthd = u_erased.transpose(1, 2)
    if has_gate:
        gl = gate_logits.to(c_dtype)
        if has_bias:
            gl = gl + gate_bias.to(c_dtype)
        g = torch.sigmoid(gl).unsqueeze(-1)
        y = (u_bthd * g).to(dtype=out_raw.dtype).clone(memory_format=torch.contiguous_format).view(B, T, H * D)
    else:
        y = u_bthd.to(dtype=out_raw.dtype).clone(memory_format=torch.contiguous_format).view(B, T, H * D)
    return y, out_sink, lse_sink, delta_p_cur, delta_rstd


def _post_attn_sink_delta_gate_transpose_bwd_ref(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_do_sink: bool,
    needs_d_out_raw: bool,
    needs_d_lse_raw: bool,
    needs_d_sink: bool,
    needs_d_prev_p: bool,
    needs_d_erasure: bool,
    needs_d_gl: bool,
    needs_d_gb: bool,
    norm_eps: float,
    shape_bhtd: Tuple[int, int, int, int],
    act_dtype: torch.dtype,
    out_sink_layout_ref: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, H, T, D = shape_bhtd
    device = lse_sink.device if has_sink else (delta_p_cur.device if has_deltaloop else out_sink.device)
    c_dtype = torch.float64 if act_dtype == torch.float64 else torch.float32
    lse_dtype = lse_sink.dtype if has_sink else (torch.float64 if c_dtype == torch.float64 else torch.float32)

    dy_bhtd = (
        dy.reshape(B, T, H, D).transpose(1, 2).to(c_dtype)
        if has_dy
        else torch.zeros((B, H, T, D), dtype=c_dtype, device=device)
    )
    if has_gate:
        gl = gate_logits.to(c_dtype)
        if has_bias:
            gl = gl + gate_bias.to(c_dtype)
        g_bht1 = torch.sigmoid(gl).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
    else:
        g_bht1 = None

    d_gl_out = torch.empty((0,), dtype=gate_logits.dtype, device=device)
    d_gb_out = torch.empty((0,), dtype=gate_bias.dtype, device=device)
    d_prev_p_out = torch.empty((0,), dtype=delta_prev_p.dtype, device=device)
    d_erasure_out = torch.empty((0,), dtype=delta_erasure_logit.dtype, device=device)

    if has_deltaloop:
        u = delta_p_cur.to(c_dtype)
        r = delta_rstd.to(c_dtype)  # (B, H, T)
        if has_prev_p:
            p = delta_prev_p.to(c_dtype)
            e_h = delta_erasure_logit.to(c_dtype).view(1, H, 1, 1)
            sig_e = torch.sigmoid(e_h)
            beta = 2.0 * sig_e
            c_proj = (u * p).mean(dim=-1, keepdim=True)
            u_erased = u - beta * c_proj * p
        else:
            p = None
            sig_e = None
            beta = None
            c_proj = None
            u_erased = u

        if has_dy:
            if has_gate:
                assert g_bht1 is not None
                d_u_erased = dy_bhtd * g_bht1
                if needs_d_gl or needs_d_gb:
                    # Exact division-free gate gradient: delta_gate = <dy, g * u_erased>.
                    delta_gate = (dy_bhtd * (g_bht1 * u_erased)).sum(dim=-1)  # (B, H, T)
                    d_gl_bht = (1.0 - g_bht1.squeeze(-1)) * delta_gate
                    if needs_d_gl:
                        d_gl_out = d_gl_bht.transpose(1, 2).to(dtype=gate_logits.dtype).contiguous()
                    if needs_d_gb and has_bias:
                        d_gb_out = d_gl_bht.sum(dim=(0, 2)).to(dtype=gate_bias.dtype).contiguous()
            else:
                d_u_erased = dy_bhtd
        else:
            d_u_erased = torch.zeros_like(u)
            if needs_d_gl and has_gate:
                d_gl_out = torch.zeros_like(gate_logits)
            if needs_d_gb and has_bias:
                d_gb_out = torch.zeros_like(gate_bias)

        if has_prev_p and has_dy:
            assert p is not None and sig_e is not None and beta is not None and c_proj is not None
            alpha_p = (d_u_erased * p).sum(dim=-1, keepdim=True)  # (B, H, T, 1)
            inv_d = 1.0 / float(D)
            du = d_u_erased - (beta * alpha_p * inv_d) * p
            if needs_d_prev_p:
                d_prev_p_f = -beta * (c_proj * d_u_erased + (alpha_p * inv_d) * u)
                d_prev_p_out = d_prev_p_f.to(dtype=delta_prev_p.dtype).contiguous()
            if needs_d_erasure:
                d_beta = -(c_proj * alpha_p).sum(dim=(0, 2, 3))
                d_e = d_beta * (2.0 * sig_e.view(H) * (1.0 - sig_e.view(H)))
                d_erasure_out = d_e.to(dtype=delta_erasure_logit.dtype).contiguous()
        else:
            du = d_u_erased
            if needs_d_prev_p and has_prev_p:
                d_prev_p_out = torch.zeros_like(delta_prev_p)
            if needs_d_erasure:
                d_erasure_out = torch.zeros_like(delta_erasure_logit)

        if has_dp_ext:
            du = du + d_delta_p_cur_ext.to(c_dtype)

        dot_du_u = (du * u).sum(dim=-1)  # (B, H, T)
        r_u = r.unsqueeze(-1)
        d_o_sink_f = r_u * (du - (dot_du_u.unsqueeze(-1) / float(D)) * u)
        # Exact cancellation-free identity: <dO_sink, O_sink> = (eps * r^2) * <du, u>.
        delta_attn = (float(norm_eps) * (r * r)) * dot_du_u
    else:
        o_s = out_sink.to(c_dtype)
        if has_dy:
            if has_gate:
                assert g_bht1 is not None
                d_o_sink_f = dy_bhtd * g_bht1
                delta_attn = (d_o_sink_f * o_s).sum(dim=-1)
                if needs_d_gl or needs_d_gb:
                    d_gl_bht = (1.0 - g_bht1.squeeze(-1)) * delta_attn
                    if needs_d_gl:
                        d_gl_out = d_gl_bht.transpose(1, 2).to(dtype=gate_logits.dtype).contiguous()
                    if needs_d_gb and has_bias:
                        d_gb_out = d_gl_bht.sum(dim=(0, 2)).to(dtype=gate_bias.dtype).contiguous()
            else:
                d_o_sink_f = dy_bhtd
                delta_attn = (d_o_sink_f * o_s).sum(dim=-1)
        else:
            d_o_sink_f = torch.zeros_like(o_s)
            delta_attn = torch.zeros((B, H, T), dtype=c_dtype, device=device)
            if needs_d_gl and has_gate:
                d_gl_out = torch.zeros_like(gate_logits)
            if needs_d_gb and has_bias:
                d_gb_out = torch.zeros_like(gate_bias)

    if needs_do_sink:
        if out_sink_layout_ref is not None and out_sink_layout_ref.shape == (B, H, T, D):
            d_o_sink_out = torch.empty_like(out_sink_layout_ref, dtype=act_dtype)
            d_o_sink_out.copy_(d_o_sink_f.to(dtype=act_dtype))
        else:
            d_o_sink_out = d_o_sink_f.to(dtype=act_dtype).clone(memory_format=torch.contiguous_format)
    else:
        d_o_sink_out = torch.empty((0,), dtype=act_dtype, device=device)

    if has_sink:
        s_h = sink_logit.to(c_dtype).view(1, H, 1)
        diff_s = s_h - lse_sink.to(c_dtype)
        sink_prob = torch.exp(diff_s)
        if needs_d_sink:
            d_sink_out = -(sink_prob * delta_attn).sum(dim=(0, 2)).to(dtype=sink_logit.dtype).clone(
                memory_format=torch.contiguous_format
            )
        else:
            d_sink_out = torch.empty((0,), dtype=sink_logit.dtype, device=device)
        if needs_d_lse_raw:
            d_lse_raw_out = (sink_prob * delta_attn).to(dtype=lse_dtype).clone(
                memory_format=torch.contiguous_format
            )
        else:
            d_lse_raw_out = torch.empty((0,), dtype=lse_dtype, device=device)
        if needs_d_out_raw:
            # -expm1(s_h - lse_sink) == 1 - exp(s_h - lse_sink) == alpha without cancellation.
            alpha_f = -torch.expm1(diff_s)
            d_out_raw_f = d_o_sink_f * alpha_f.unsqueeze(-1)
            if out_sink_layout_ref is not None and out_sink_layout_ref.shape == (B, H, T, D):
                d_out_raw_out = torch.empty_like(out_sink_layout_ref, dtype=act_dtype)
                d_out_raw_out.copy_(d_out_raw_f.to(dtype=act_dtype))
            else:
                d_out_raw_out = d_out_raw_f.to(dtype=act_dtype).clone(
                    memory_format=torch.contiguous_format
                )
        else:
            d_out_raw_out = torch.empty((0,), dtype=act_dtype, device=device)
    else:
        d_sink_out = torch.empty((0,), dtype=sink_logit.dtype, device=device)
        d_lse_raw_out = torch.empty((0,), dtype=lse_dtype, device=device)
        if needs_d_out_raw:
            if out_sink_layout_ref is not None and out_sink_layout_ref.shape == (B, H, T, D):
                d_out_raw_out = torch.empty_like(out_sink_layout_ref, dtype=act_dtype)
                d_out_raw_out.copy_(d_o_sink_f.to(dtype=act_dtype))
            else:
                d_out_raw_out = d_o_sink_f.to(dtype=act_dtype).clone(
                    memory_format=torch.contiguous_format
                )
        else:
            d_out_raw_out = torch.empty((0,), dtype=act_dtype, device=device)

    return (
        d_o_sink_out,
        d_out_raw_out,
        d_lse_raw_out,
        d_sink_out,
        d_prev_p_out,
        d_erasure_out,
        d_gl_out,
        d_gb_out,
    )


if HAS_TRITON:

    @triton.jit
    def _post_attn_sink_delta_gate_transpose_fwd_kernel(
        ORAW_ptr,
        LRAW_ptr,
        SINK_ptr,
        DPREV_ptr,
        ERASURE_ptr,
        GL_ptr,
        GB_ptr,
        Y_ptr,
        OSINK_ptr,
        LSINK_ptr,
        DPCUR_ptr,
        DRSTD_ptr,
        N,
        T,
        norm_eps,
        stride_orb,
        stride_orh,
        stride_ort,
        stride_lrb,
        stride_lrh,
        stride_osb,
        stride_osh,
        stride_ost,
        stride_lsb,
        stride_lsh,
        stride_dpb,
        stride_dph,
        stride_dpt,
        stride_dpcb,
        stride_dpch,
        stride_dpct,
        stride_drb,
        stride_drh,
        stride_glb,
        stride_glt,
        stride_yb,
        stride_yt,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_SINK: tl.constexpr,
        HAS_DELTALOOP: tl.constexpr,
        HAS_PREV_P: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_OUT_SINK: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        h_i64 = h.to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)

        b_idx = (n_offs // T).to(tl.int64)
        t_idx = (n_offs % T).to(tl.int64)

        o_f = tl.load(
            ORAW_ptr
            + b_idx[:, None] * stride_orb
            + h_i64 * stride_orh
            + t_idx[:, None] * stride_ort
            + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        if HAS_SINK:
            lse_r = tl.load(
                LRAW_ptr + b_idx * stride_lrb + h_i64 * stride_lrh + t_idx,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            s_h = tl.load(SINK_ptr + h_i64).to(tl.float32)
            m_s = tl.maximum(lse_r, s_h)
            lse_s = m_s + tl.log(tl.exp(lse_r - m_s) + tl.exp(s_h - m_s))
            alpha = tl.sigmoid(lse_r - s_h)
            o_f = o_f * alpha[:, None]
            tl.store(
                LSINK_ptr + b_idx * stride_lsb + h_i64 * stride_lsh + t_idx,
                lse_s,
                mask=n_mask,
            )

        if SAVE_OUT_SINK:
            tl.store(
                OSINK_ptr
                + b_idx[:, None] * stride_osb
                + h_i64 * stride_osh
                + t_idx[:, None] * stride_ost
                + d_offs[None, :],
                o_f.to(OSINK_ptr.dtype.element_ty),
                mask=n_mask[:, None],
            )

        if HAS_DELTALOOP:
            r = tl.rsqrt(tl.sum(o_f * o_f, axis=1) * (1.0 / D) + norm_eps)
            u = o_f * r[:, None]
            tl.store(
                DPCUR_ptr
                + b_idx[:, None] * stride_dpcb
                + h_i64 * stride_dpch
                + t_idx[:, None] * stride_dpct
                + d_offs[None, :],
                u.to(DPCUR_ptr.dtype.element_ty),
                mask=n_mask[:, None],
            )
            tl.store(
                DRSTD_ptr + b_idx * stride_drb + h_i64 * stride_drh + t_idx,
                r,
                mask=n_mask,
            )
            if HAS_PREV_P:
                p = tl.load(
                    DPREV_ptr
                    + b_idx[:, None] * stride_dpb
                    + h_i64 * stride_dph
                    + t_idx[:, None] * stride_dpt
                    + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                e_h = tl.load(ERASURE_ptr + h_i64).to(tl.float32)
                beta = 2.0 * tl.sigmoid(e_h)
                c_proj = tl.sum(u * p, axis=1) * (1.0 / D)
                u_erased = u - (beta * c_proj)[:, None] * p
            else:
                u_erased = u
        else:
            u_erased = o_f

        if HAS_GATE:
            gl = tl.load(
                GL_ptr + b_idx * stride_glb + t_idx * stride_glt + h_i64,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_BIAS:
                gl = gl + tl.load(GB_ptr + h_i64).to(tl.float32)
            g = tl.sigmoid(gl)
            y = u_erased * g[:, None]
        else:
            y = u_erased

        tl.store(
            Y_ptr
            + b_idx[:, None] * stride_yb
            + t_idx[:, None] * stride_yt
            + h_i64 * D
            + d_offs[None, :],
            y.to(Y_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )

    @triton.jit
    def _post_attn_sink_delta_gate_transpose_bwd_kernel(
        DY_ptr,
        DPEXT_ptr,
        OSINK_ptr,
        LSINK_ptr,
        SINK_ptr,
        DPCUR_ptr,
        DRSTD_ptr,
        DPREV_ptr,
        ERASURE_ptr,
        GL_ptr,
        GB_ptr,
        DOSINK_ptr,
        DORAW_ptr,
        DLRAW_ptr,
        DSINK_PART_ptr,
        DDPREV_ptr,
        DERAS_PART_ptr,
        DGL_ptr,
        DGB_PART_ptr,
        N,
        T,
        NUM_N_BLOCKS,
        norm_eps,
        stride_dyb,
        stride_dyt,
        stride_dpeb,
        stride_dpeh,
        stride_dpet,
        stride_osb,
        stride_osh,
        stride_ost,
        stride_lsb,
        stride_lsh,
        stride_dpcb,
        stride_dpch,
        stride_dpct,
        stride_drb,
        stride_drh,
        stride_dpb,
        stride_dph,
        stride_dpt,
        stride_glb,
        stride_glt,
        stride_dosb,
        stride_dosh,
        stride_dost,
        stride_dorb,
        stride_dorh,
        stride_dort,
        stride_dlrb,
        stride_dlrh,
        stride_ddpb,
        stride_ddph,
        stride_ddpt,
        stride_dglb,
        stride_dglt,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_SINK: tl.constexpr,
        HAS_DELTALOOP: tl.constexpr,
        HAS_PREV_P: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DY: tl.constexpr,
        HAS_DP_EXT: tl.constexpr,
        NEEDS_DO_SINK: tl.constexpr,
        NEEDS_D_OUT_RAW: tl.constexpr,
        NEEDS_D_LSE_RAW: tl.constexpr,
        NEEDS_D_SINK: tl.constexpr,
        NEEDS_D_PREV_P: tl.constexpr,
        NEEDS_D_ERASURE: tl.constexpr,
        NEEDS_D_GL: tl.constexpr,
        NEEDS_D_GB: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        pid_n_i64 = pid_n.to(tl.int64)
        h_i64 = h.to(tl.int64)
        d_offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        step_n = NUM_N_BLOCKS * BLOCK_N
        inv_d = 1.0 / D

        s_h = tl.load(SINK_ptr + h_i64).to(tl.float32) if HAS_SINK else 0.0
        gb_h = tl.load(GB_ptr + h_i64).to(tl.float32) if (HAS_GATE and HAS_BIAS) else 0.0
        if HAS_DELTALOOP and HAS_PREV_P:
            e_h = tl.load(ERASURE_ptr + h_i64).to(tl.float32)
            sig_e = tl.sigmoid(e_h)
            beta = 2.0 * sig_e
        else:
            sig_e = 0.0
            beta = 0.0

        dsink_acc = tl.zeros([], dtype=tl.float32)
        dbeta_acc = tl.zeros([], dtype=tl.float32)
        dgb_acc = tl.zeros([], dtype=tl.float32)

        for n_start in range(pid_n * BLOCK_N, N, step_n):
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N
            b_idx = (n_offs // T).to(tl.int64)
            t_idx = (n_offs % T).to(tl.int64)

            if HAS_DY:
                dy_f = tl.load(
                    DY_ptr
                    + b_idx[:, None] * stride_dyb
                    + t_idx[:, None] * stride_dyt
                    + h_i64 * D
                    + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                dy_f = tl.zeros([BLOCK_N, D], dtype=tl.float32)

            if HAS_GATE and HAS_DY:
                gl = tl.load(
                    GL_ptr + b_idx * stride_glb + t_idx * stride_glt + h_i64,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                if HAS_BIAS:
                    gl = gl + gb_h
                g = tl.sigmoid(gl)
            else:
                g = tl.full([BLOCK_N], 1.0, dtype=tl.float32)

            if HAS_DELTALOOP:
                u = tl.load(
                    DPCUR_ptr
                    + b_idx[:, None] * stride_dpcb
                    + h_i64 * stride_dpch
                    + t_idx[:, None] * stride_dpct
                    + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                r = tl.load(
                    DRSTD_ptr + b_idx * stride_drb + h_i64 * stride_drh + t_idx,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)

                if HAS_PREV_P:
                    p = tl.load(
                        DPREV_ptr
                        + b_idx[:, None] * stride_dpb
                        + h_i64 * stride_dph
                        + t_idx[:, None] * stride_dpt
                        + d_offs[None, :],
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    c_proj = tl.sum(u * p, axis=1) * inv_d
                    u_erased = u - (beta * c_proj)[:, None] * p
                else:
                    p = tl.zeros([BLOCK_N, D], dtype=tl.float32)
                    c_proj = tl.zeros([BLOCK_N], dtype=tl.float32)
                    u_erased = u

                if HAS_DY:
                    if HAS_GATE:
                        d_u_erased = dy_f * g[:, None]
                        if NEEDS_D_GL or NEEDS_D_GB:
                            delta_gate = tl.sum(d_u_erased * u_erased, axis=1)
                            d_gl = tl.where(n_mask, (1.0 - g) * delta_gate, 0.0)
                            if NEEDS_D_GL:
                                tl.store(
                                    DGL_ptr + b_idx * stride_dglb + t_idx * stride_dglt + h_i64,
                                    d_gl.to(DGL_ptr.dtype.element_ty),
                                    mask=n_mask,
                                )
                            if NEEDS_D_GB:
                                dgb_acc = dgb_acc + tl.sum(d_gl, axis=0)
                    else:
                        d_u_erased = dy_f
                else:
                    d_u_erased = tl.zeros([BLOCK_N, D], dtype=tl.float32)
                    if NEEDS_D_GL and HAS_GATE:
                        tl.store(
                            DGL_ptr + b_idx * stride_dglb + t_idx * stride_dglt + h_i64,
                            tl.zeros([BLOCK_N], dtype=DGL_ptr.dtype.element_ty),
                            mask=n_mask,
                        )

                if HAS_PREV_P and HAS_DY:
                    alpha_p = tl.sum(d_u_erased * p, axis=1)
                    du = d_u_erased - (beta * alpha_p * inv_d)[:, None] * p
                    if NEEDS_D_PREV_P:
                        d_prev_p = -beta * (c_proj[:, None] * d_u_erased + (alpha_p * inv_d)[:, None] * u)
                        tl.store(
                            DDPREV_ptr
                            + b_idx[:, None] * stride_ddpb
                            + h_i64 * stride_ddph
                            + t_idx[:, None] * stride_ddpt
                            + d_offs[None, :],
                            d_prev_p.to(DDPREV_ptr.dtype.element_ty),
                            mask=n_mask[:, None],
                        )
                    if NEEDS_D_ERASURE:
                        dbeta_acc = dbeta_acc - tl.sum(tl.where(n_mask, c_proj * alpha_p, 0.0), axis=0)
                else:
                    du = d_u_erased
                    if NEEDS_D_PREV_P and HAS_PREV_P:
                        tl.store(
                            DDPREV_ptr
                            + b_idx[:, None] * stride_ddpb
                            + h_i64 * stride_ddph
                            + t_idx[:, None] * stride_ddpt
                            + d_offs[None, :],
                            tl.zeros([BLOCK_N, D], dtype=DDPREV_ptr.dtype.element_ty),
                            mask=n_mask[:, None],
                        )

                if HAS_DP_EXT:
                    dp_ext = tl.load(
                        DPEXT_ptr
                        + b_idx[:, None] * stride_dpeb
                        + h_i64 * stride_dpeh
                        + t_idx[:, None] * stride_dpet
                        + d_offs[None, :],
                        mask=n_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    du = du + dp_ext

                dot_du_u = tl.sum(du * u, axis=1)
                d_o_sink = r[:, None] * (du - (dot_du_u * inv_d)[:, None] * u)
                delta_attn = (norm_eps * r * r) * dot_du_u
            else:
                o_s = tl.load(
                    OSINK_ptr
                    + b_idx[:, None] * stride_osb
                    + h_i64 * stride_osh
                    + t_idx[:, None] * stride_ost
                    + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if HAS_DY:
                    if HAS_GATE:
                        d_o_sink = dy_f * g[:, None]
                        delta_attn = tl.sum(d_o_sink * o_s, axis=1)
                        if NEEDS_D_GL or NEEDS_D_GB:
                            d_gl = tl.where(n_mask, (1.0 - g) * delta_attn, 0.0)
                            if NEEDS_D_GL:
                                tl.store(
                                    DGL_ptr + b_idx * stride_dglb + t_idx * stride_dglt + h_i64,
                                    d_gl.to(DGL_ptr.dtype.element_ty),
                                    mask=n_mask,
                                )
                            if NEEDS_D_GB:
                                dgb_acc = dgb_acc + tl.sum(d_gl, axis=0)
                    else:
                        d_o_sink = dy_f
                        delta_attn = tl.sum(d_o_sink * o_s, axis=1)
                else:
                    d_o_sink = tl.zeros([BLOCK_N, D], dtype=tl.float32)
                    delta_attn = tl.zeros([BLOCK_N], dtype=tl.float32)
                    if NEEDS_D_GL and HAS_GATE:
                        tl.store(
                            DGL_ptr + b_idx * stride_dglb + t_idx * stride_dglt + h_i64,
                            tl.zeros([BLOCK_N], dtype=DGL_ptr.dtype.element_ty),
                            mask=n_mask,
                        )

            if NEEDS_DO_SINK:
                tl.store(
                    DOSINK_ptr
                    + b_idx[:, None] * stride_dosb
                    + h_i64 * stride_dosh
                    + t_idx[:, None] * stride_dost
                    + d_offs[None, :],
                    d_o_sink.to(DOSINK_ptr.dtype.element_ty),
                    mask=n_mask[:, None],
                )

            if HAS_SINK:
                lse_s = tl.load(
                    LSINK_ptr + b_idx * stride_lsb + h_i64 * stride_lsh + t_idx,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                diff_s = s_h - lse_s
                sink_prob = tl.exp(diff_s)
                if NEEDS_D_SINK:
                    dsink_acc = dsink_acc - tl.sum(tl.where(n_mask, sink_prob * delta_attn, 0.0), axis=0)
                if NEEDS_D_LSE_RAW:
                    tl.store(
                        DLRAW_ptr + b_idx * stride_dlrb + h_i64 * stride_dlrh + t_idx,
                        (sink_prob * delta_attn).to(DLRAW_ptr.dtype.element_ty),
                        mask=n_mask,
                    )
                if NEEDS_D_OUT_RAW:
                    alpha_f = tl.where(
                        diff_s > -1e-4,
                        -diff_s - 0.5 * diff_s * diff_s,
                        1.0 - sink_prob,
                    )
                    tl.store(
                        DORAW_ptr
                        + b_idx[:, None] * stride_dorb
                        + h_i64 * stride_dorh
                        + t_idx[:, None] * stride_dort
                        + d_offs[None, :],
                        (d_o_sink * alpha_f[:, None]).to(DORAW_ptr.dtype.element_ty),
                        mask=n_mask[:, None],
                    )
            elif NEEDS_D_OUT_RAW:
                tl.store(
                    DORAW_ptr
                    + b_idx[:, None] * stride_dorb
                    + h_i64 * stride_dorh
                    + t_idx[:, None] * stride_dort
                    + d_offs[None, :],
                    d_o_sink.to(DORAW_ptr.dtype.element_ty),
                    mask=n_mask[:, None],
                )

        if HAS_SINK and NEEDS_D_SINK:
            tl.store(DSINK_PART_ptr + pid_n_i64 * H + h_i64, dsink_acc)
        if HAS_DELTALOOP and HAS_PREV_P and NEEDS_D_ERASURE:
            tl.store(
                DERAS_PART_ptr + pid_n_i64 * H + h_i64,
                dbeta_acc * (2.0 * sig_e * (1.0 - sig_e)),
            )
        if HAS_GATE and HAS_BIAS and NEEDS_D_GB:
            tl.store(DGB_PART_ptr + pid_n_i64 * H + h_i64, dgb_acc)


def _post_attn_sink_delta_gate_transpose_fwd_impl(
    out_raw: torch.Tensor,
    lse_raw: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    return_out_sink: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = out_raw.shape
    device = out_raw.device
    save_out_sink = bool(return_out_sink or (not has_deltaloop))
    same_cuda = (
        out_raw.is_cuda
        and ((not has_sink) or (lse_raw.device == device and sink_logit.device == device))
        and ((not has_prev_p) or (delta_prev_p.device == device and delta_erasure_logit.device == device))
        and ((not has_gate) or gate_logits.device == device)
        and ((not (has_gate and has_bias)) or gate_bias.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or out_raw.dtype == torch.float64
        or (not _is_pow2(D))
        or D < 2
        or D > 256
    ):
        return _post_attn_sink_delta_gate_transpose_fwd_ref(
            out_raw, lse_raw, sink_logit, delta_prev_p, delta_erasure_logit, gate_logits, gate_bias,
            bool(has_sink), bool(has_deltaloop), bool(has_prev_p), bool(has_gate), bool(has_bias),
            save_out_sink, float(norm_eps),
        )

    oraw_in = out_raw if out_raw.stride(-1) == 1 else out_raw.contiguous()
    lraw_in = lse_raw.contiguous() if has_sink else torch.empty((1,), dtype=torch.float32, device=device)
    sink_in = sink_logit.contiguous() if has_sink else torch.empty((1,), dtype=torch.float32, device=device)
    dprev_in = (
        (delta_prev_p if delta_prev_p.stride(-1) == 1 else delta_prev_p.contiguous())
        if (has_deltaloop and has_prev_p)
        else torch.empty((1,), dtype=out_raw.dtype, device=device)
    )
    eras_in = (
        delta_erasure_logit.contiguous()
        if (has_deltaloop and has_prev_p)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    gl_in = (
        (gate_logits if gate_logits.stride(-1) == 1 else gate_logits.contiguous())
        if has_gate
        else torch.empty((1,), dtype=out_raw.dtype, device=device)
    )
    gb_in = (
        gate_bias.contiguous()
        if (has_gate and has_bias)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    y_out = torch.empty((B, T, H * D), dtype=out_raw.dtype, device=device)
    out_sink = torch.empty_like(oraw_in) if save_out_sink else torch.empty((0,), dtype=out_raw.dtype, device=device)
    lse_sink = torch.empty((B, H, T), dtype=torch.float32, device=device) if has_sink else torch.empty((0,), dtype=torch.float32, device=device)
    delta_p_cur = (
        torch.empty((B, H, T, D), dtype=out_raw.dtype, device=device)
        if has_deltaloop
        else torch.empty((0,), dtype=out_raw.dtype, device=device)
    )
    delta_rstd = (
        torch.empty((B, H, T), dtype=torch.float32, device=device)
        if has_deltaloop
        else torch.empty((0,), dtype=torch.float32, device=device)
    )

    osink_arg = out_sink if save_out_sink else torch.empty((1,), dtype=out_raw.dtype, device=device)
    lsink_arg = lse_sink if has_sink else torch.empty((1,), dtype=torch.float32, device=device)
    dpcur_arg = delta_p_cur if has_deltaloop else torch.empty((1,), dtype=out_raw.dtype, device=device)
    drstd_arg = delta_rstd if has_deltaloop else torch.empty((1,), dtype=torch.float32, device=device)

    N = B * T
    if N > 0 and H > 0:
        block_n = 64 if D <= 64 else 32
        grid = (triton.cdiv(N, block_n), H)
        _post_attn_sink_delta_gate_transpose_fwd_kernel[grid](
            oraw_in,
            lraw_in,
            sink_in,
            dprev_in,
            eras_in,
            gl_in,
            gb_in,
            y_out,
            osink_arg,
            lsink_arg,
            dpcur_arg,
            drstd_arg,
            N,
            T,
            float(norm_eps),
            oraw_in.stride(0),
            oraw_in.stride(1),
            oraw_in.stride(2),
            lraw_in.stride(0) if has_sink else 0,
            lraw_in.stride(1) if has_sink else 0,
            out_sink.stride(0) if save_out_sink else 0,
            out_sink.stride(1) if save_out_sink else 0,
            out_sink.stride(2) if save_out_sink else 0,
            lse_sink.stride(0) if has_sink else 0,
            lse_sink.stride(1) if has_sink else 0,
            dprev_in.stride(0) if (has_deltaloop and has_prev_p) else 0,
            dprev_in.stride(1) if (has_deltaloop and has_prev_p) else 0,
            dprev_in.stride(2) if (has_deltaloop and has_prev_p) else 0,
            delta_p_cur.stride(0) if has_deltaloop else 0,
            delta_p_cur.stride(1) if has_deltaloop else 0,
            delta_p_cur.stride(2) if has_deltaloop else 0,
            delta_rstd.stride(0) if has_deltaloop else 0,
            delta_rstd.stride(1) if has_deltaloop else 0,
            gl_in.stride(0) if has_gate else 0,
            gl_in.stride(1) if has_gate else 0,
            y_out.stride(0),
            y_out.stride(1),
            H=H,
            D=D,
            BLOCK_N=block_n,
            HAS_SINK=bool(has_sink),
            HAS_DELTALOOP=bool(has_deltaloop),
            HAS_PREV_P=bool(has_deltaloop and has_prev_p),
            HAS_GATE=bool(has_gate),
            HAS_BIAS=bool(has_gate and has_bias),
            SAVE_OUT_SINK=bool(save_out_sink),
            num_warps=4,
        )
    return y_out, out_sink, lse_sink, delta_p_cur, delta_rstd


def _post_attn_sink_delta_gate_transpose_bwd_impl(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_do_sink: bool,
    needs_d_out_raw: bool,
    needs_d_lse_raw: bool,
    needs_d_sink: bool,
    needs_d_prev_p: bool,
    needs_d_erasure: bool,
    needs_d_gl: bool,
    needs_d_gb: bool,
    norm_eps: float,
    shape_bhtd: Tuple[int, int, int, int],
    act_dtype: torch.dtype,
    out_sink_layout_ref: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, H, T, D = shape_bhtd
    ref_t = delta_p_cur if has_deltaloop else out_sink
    device = ref_t.device
    same_cuda = (
        ref_t.is_cuda
        and ((not has_dy) or dy.device == device)
        and ((not has_dp_ext) or d_delta_p_cur_ext.device == device)
        and ((not has_sink) or (lse_sink.device == device and sink_logit.device == device))
        and ((not has_deltaloop) or (delta_p_cur.device == device and delta_rstd.device == device))
        and ((not (has_deltaloop and has_prev_p)) or (delta_prev_p.device == device and delta_erasure_logit.device == device))
        and ((not has_gate) or gate_logits.device == device)
        and ((not (has_gate and has_bias)) or gate_bias.device == device)
    )
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or act_dtype == torch.float64
        or (not _is_pow2(D))
        or D < 2
        or D > 256
    ):
        return _post_attn_sink_delta_gate_transpose_bwd_ref(
            dy, d_delta_p_cur_ext, out_sink, lse_sink, sink_logit,
            delta_p_cur, delta_rstd, delta_prev_p, delta_erasure_logit,
            gate_logits, gate_bias,
            bool(has_sink), bool(has_deltaloop), bool(has_prev_p), bool(has_gate), bool(has_bias),
            bool(has_dy), bool(has_dp_ext),
            bool(needs_do_sink), bool(needs_d_out_raw), bool(needs_d_lse_raw),
            bool(needs_d_sink), bool(needs_d_prev_p), bool(needs_d_erasure),
            bool(needs_d_gl), bool(needs_d_gb),
            float(norm_eps), shape_bhtd, act_dtype, out_sink_layout_ref=out_sink_layout_ref,
        )

    lse_dtype = lse_sink.dtype if has_sink else torch.float32
    N = B * T
    if N == 0 or H == 0:
        return (
            torch.zeros((B, H, T, D), dtype=act_dtype, device=device) if needs_do_sink else torch.empty((0,), dtype=act_dtype, device=device),
            torch.zeros((B, H, T, D), dtype=act_dtype, device=device) if needs_d_out_raw else torch.empty((0,), dtype=act_dtype, device=device),
            torch.zeros((B, H, T), dtype=lse_dtype, device=device) if (has_sink and needs_d_lse_raw) else torch.empty((0,), dtype=lse_dtype, device=device),
            torch.zeros_like(sink_logit) if (has_sink and needs_d_sink) else torch.empty((0,), dtype=sink_logit.dtype, device=device),
            torch.zeros_like(delta_prev_p) if (has_deltaloop and has_prev_p and needs_d_prev_p) else torch.empty((0,), dtype=delta_prev_p.dtype, device=device),
            torch.zeros_like(delta_erasure_logit) if (has_deltaloop and needs_d_erasure) else torch.empty((0,), dtype=delta_erasure_logit.dtype, device=device),
            torch.zeros_like(gate_logits) if (has_gate and needs_d_gl) else torch.empty((0,), dtype=gate_logits.dtype, device=device),
            torch.zeros_like(gate_bias) if (has_gate and has_bias and needs_d_gb) else torch.empty((0,), dtype=gate_bias.dtype, device=device),
        )

    dy_in = dy.contiguous() if has_dy else torch.empty((1,), dtype=act_dtype, device=device)
    dpext_in = (
        (d_delta_p_cur_ext if d_delta_p_cur_ext.stride(-1) == 1 else d_delta_p_cur_ext.contiguous())
        if has_dp_ext
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    osink_in = (
        (out_sink if out_sink.stride(-1) == 1 else out_sink.contiguous())
        if (not has_deltaloop)
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    lsink_in = lse_sink.contiguous() if has_sink else torch.empty((1,), dtype=torch.float32, device=device)
    sink_in = sink_logit.contiguous() if has_sink else torch.empty((1,), dtype=torch.float32, device=device)
    dpcur_in = (
        (delta_p_cur if delta_p_cur.stride(-1) == 1 else delta_p_cur.contiguous())
        if has_deltaloop
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    drstd_in = delta_rstd.contiguous() if has_deltaloop else torch.empty((1,), dtype=torch.float32, device=device)
    dprev_in = (
        (delta_prev_p if delta_prev_p.stride(-1) == 1 else delta_prev_p.contiguous())
        if (has_deltaloop and has_prev_p)
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    eras_in = (
        delta_erasure_logit.contiguous()
        if (has_deltaloop and has_prev_p)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    gl_in = (
        (gate_logits if gate_logits.stride(-1) == 1 else gate_logits.contiguous())
        if has_gate
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    gb_in = (
        gate_bias.contiguous()
        if (has_gate and has_bias)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    layout_ref = out_sink_layout_ref if (out_sink_layout_ref is not None and out_sink_layout_ref.shape == (B, H, T, D) and out_sink_layout_ref.stride(-1) == 1) else None
    if needs_do_sink:
        do_sink_buf = torch.empty_like(layout_ref, dtype=act_dtype) if layout_ref is not None else torch.empty((B, H, T, D), dtype=act_dtype, device=device)
    else:
        do_sink_buf = torch.empty((1,), dtype=act_dtype, device=device)
    if needs_d_out_raw:
        d_oraw_buf = torch.empty_like(layout_ref, dtype=act_dtype) if layout_ref is not None else torch.empty((B, H, T, D), dtype=act_dtype, device=device)
    else:
        d_oraw_buf = torch.empty((1,), dtype=act_dtype, device=device)
    d_lraw_buf = (
        torch.empty((B, H, T), dtype=lse_dtype, device=device)
        if (has_sink and needs_d_lse_raw)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    ddprev_buf = (
        torch.empty((B, H, T, D), dtype=delta_prev_p.dtype, device=device)
        if (has_deltaloop and has_prev_p and needs_d_prev_p)
        else torch.empty((1,), dtype=act_dtype, device=device)
    )
    dgl_buf = (
        torch.empty((B, T, H), dtype=gate_logits.dtype, device=device)
        if (has_gate and needs_d_gl)
        else torch.empty((1,), dtype=act_dtype, device=device)
    )

    block_n = 64 if D <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)
    dsink_part = (
        torch.empty((num_n_blocks, H), dtype=torch.float32, device=device)
        if (has_sink and needs_d_sink)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    deras_part = (
        torch.empty((num_n_blocks, H), dtype=torch.float32, device=device)
        if (has_deltaloop and has_prev_p and needs_d_erasure)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    dgb_part = (
        torch.empty((num_n_blocks, H), dtype=torch.float32, device=device)
        if (has_gate and has_bias and needs_d_gb)
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    _post_attn_sink_delta_gate_transpose_bwd_kernel[(num_n_blocks, H)](
        dy_in,
        dpext_in,
        osink_in,
        lsink_in,
        sink_in,
        dpcur_in,
        drstd_in,
        dprev_in,
        eras_in,
        gl_in,
        gb_in,
        do_sink_buf,
        d_oraw_buf,
        d_lraw_buf,
        dsink_part,
        ddprev_buf,
        deras_part,
        dgl_buf,
        dgb_part,
        N,
        T,
        num_n_blocks,
        float(norm_eps),
        dy_in.stride(0) if has_dy else 0,
        dy_in.stride(1) if has_dy else 0,
        dpext_in.stride(0) if has_dp_ext else 0,
        dpext_in.stride(1) if has_dp_ext else 0,
        dpext_in.stride(2) if has_dp_ext else 0,
        osink_in.stride(0) if (not has_deltaloop) else 0,
        osink_in.stride(1) if (not has_deltaloop) else 0,
        osink_in.stride(2) if (not has_deltaloop) else 0,
        lsink_in.stride(0) if has_sink else 0,
        lsink_in.stride(1) if has_sink else 0,
        dpcur_in.stride(0) if has_deltaloop else 0,
        dpcur_in.stride(1) if has_deltaloop else 0,
        dpcur_in.stride(2) if has_deltaloop else 0,
        drstd_in.stride(0) if has_deltaloop else 0,
        drstd_in.stride(1) if has_deltaloop else 0,
        dprev_in.stride(0) if (has_deltaloop and has_prev_p) else 0,
        dprev_in.stride(1) if (has_deltaloop and has_prev_p) else 0,
        dprev_in.stride(2) if (has_deltaloop and has_prev_p) else 0,
        gl_in.stride(0) if has_gate else 0,
        gl_in.stride(1) if has_gate else 0,
        do_sink_buf.stride(0) if needs_do_sink else 0,
        do_sink_buf.stride(1) if needs_do_sink else 0,
        do_sink_buf.stride(2) if needs_do_sink else 0,
        d_oraw_buf.stride(0) if needs_d_out_raw else 0,
        d_oraw_buf.stride(1) if needs_d_out_raw else 0,
        d_oraw_buf.stride(2) if needs_d_out_raw else 0,
        d_lraw_buf.stride(0) if (has_sink and needs_d_lse_raw) else 0,
        d_lraw_buf.stride(1) if (has_sink and needs_d_lse_raw) else 0,
        ddprev_buf.stride(0) if (has_deltaloop and has_prev_p and needs_d_prev_p) else 0,
        ddprev_buf.stride(1) if (has_deltaloop and has_prev_p and needs_d_prev_p) else 0,
        ddprev_buf.stride(2) if (has_deltaloop and has_prev_p and needs_d_prev_p) else 0,
        dgl_buf.stride(0) if (has_gate and needs_d_gl) else 0,
        dgl_buf.stride(1) if (has_gate and needs_d_gl) else 0,
        H=H,
        D=D,
        BLOCK_N=block_n,
        HAS_SINK=bool(has_sink),
        HAS_DELTALOOP=bool(has_deltaloop),
        HAS_PREV_P=bool(has_deltaloop and has_prev_p),
        HAS_GATE=bool(has_gate),
        HAS_BIAS=bool(has_gate and has_bias),
        HAS_DY=bool(has_dy),
        HAS_DP_EXT=bool(has_dp_ext),
        NEEDS_DO_SINK=bool(needs_do_sink),
        NEEDS_D_OUT_RAW=bool(needs_d_out_raw),
        NEEDS_D_LSE_RAW=bool(has_sink and needs_d_lse_raw),
        NEEDS_D_SINK=bool(has_sink and needs_d_sink),
        NEEDS_D_PREV_P=bool(has_deltaloop and has_prev_p and needs_d_prev_p),
        NEEDS_D_ERASURE=bool(has_deltaloop and has_prev_p and needs_d_erasure),
        NEEDS_D_GL=bool(has_gate and needs_d_gl),
        NEEDS_D_GB=bool(has_gate and has_bias and needs_d_gb),
        num_warps=4,
    )

    d_o_sink_out = do_sink_buf if needs_do_sink else torch.empty((0,), dtype=act_dtype, device=device)
    d_oraw_out = d_oraw_buf if needs_d_out_raw else torch.empty((0,), dtype=act_dtype, device=device)
    d_lraw_out = d_lraw_buf if (has_sink and needs_d_lse_raw) else torch.empty((0,), dtype=lse_dtype, device=device)
    d_sink_out = (
        dsink_part.sum(dim=0).to(dtype=sink_logit.dtype).contiguous()
        if (has_sink and needs_d_sink)
        else torch.empty((0,), dtype=sink_logit.dtype, device=device)
    )
    d_prev_p_out = ddprev_buf if (has_deltaloop and has_prev_p and needs_d_prev_p) else torch.empty((0,), dtype=delta_prev_p.dtype, device=device)
    if has_deltaloop and needs_d_erasure:
        d_erasure_out = (
            deras_part.sum(dim=0).to(dtype=delta_erasure_logit.dtype).contiguous()
            if has_prev_p
            else torch.zeros_like(delta_erasure_logit)
        )
    else:
        d_erasure_out = torch.empty((0,), dtype=delta_erasure_logit.dtype, device=device)
    d_gl_out = dgl_buf if (has_gate and needs_d_gl) else torch.empty((0,), dtype=gate_logits.dtype, device=device)
    d_gb_out = (
        dgb_part.sum(dim=0).to(dtype=gate_bias.dtype).contiguous()
        if (has_gate and has_bias and needs_d_gb)
        else torch.empty((0,), dtype=gate_bias.dtype, device=device)
    )
    return d_o_sink_out, d_oraw_out, d_lraw_out, d_sink_out, d_prev_p_out, d_erasure_out, d_gl_out, d_gb_out


@torch.library.custom_op("looped_engram::post_attn_sink_delta_gate_transpose_fwd", mutates_args=())
def _post_attn_sink_delta_gate_transpose_fwd_op(
    out_raw: torch.Tensor,
    lse_raw: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _post_attn_sink_delta_gate_transpose_fwd_impl(
        out_raw, lse_raw, sink_logit, delta_prev_p, delta_erasure_logit, gate_logits, gate_bias,
        bool(has_sink), bool(has_deltaloop), bool(has_prev_p), bool(has_gate), bool(has_bias),
        False, float(norm_eps),
    )


@_post_attn_sink_delta_gate_transpose_fwd_op.register_fake
def _post_attn_sink_delta_gate_transpose_fwd_fake(
    out_raw: torch.Tensor,
    lse_raw: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = out_raw.shape
    device = out_raw.device
    rstd_dtype = torch.float64 if out_raw.dtype == torch.float64 else torch.float32
    return (
        torch.empty((B, T, H * D), dtype=out_raw.dtype, device=device),
        torch.empty_like(out_raw) if (not has_deltaloop) else torch.empty((0,), dtype=out_raw.dtype, device=device),
        torch.empty((B, H, T), dtype=rstd_dtype, device=device) if has_sink else torch.empty((0,), dtype=rstd_dtype, device=device),
        torch.empty((B, H, T, D), dtype=out_raw.dtype, device=device) if has_deltaloop else torch.empty((0,), dtype=out_raw.dtype, device=device),
        torch.empty((B, H, T), dtype=rstd_dtype, device=device) if has_deltaloop else torch.empty((0,), dtype=rstd_dtype, device=device),
    )


@torch.library.custom_op("looped_engram::post_attn_sink_delta_gate_transpose_bwd", mutates_args=())
def _post_attn_sink_delta_gate_transpose_bwd_op(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    B: int,
    H: int,
    T: int,
    D: int,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_d_out_raw: bool,
    needs_d_lse_raw: bool,
    needs_d_sink: bool,
    needs_d_prev_p: bool,
    needs_d_erasure: bool,
    needs_d_gl: bool,
    needs_d_gb: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    act_dtype = delta_p_cur.dtype if has_deltaloop else out_sink.dtype
    _, d_oraw, d_lraw, d_sink, d_prev_p, d_eras, d_gl, d_gb = (
        _post_attn_sink_delta_gate_transpose_bwd_impl(
            dy, d_delta_p_cur_ext, out_sink, lse_sink, sink_logit,
            delta_p_cur, delta_rstd, delta_prev_p, delta_erasure_logit,
            gate_logits, gate_bias,
            bool(has_sink), bool(has_deltaloop), bool(has_prev_p), bool(has_gate), bool(has_bias),
            bool(has_dy), bool(has_dp_ext),
            False, bool(needs_d_out_raw), bool(needs_d_lse_raw),
            bool(needs_d_sink), bool(needs_d_prev_p), bool(needs_d_erasure),
            bool(needs_d_gl), bool(needs_d_gb),
            float(norm_eps), (int(B), int(H), int(T), int(D)), act_dtype,
        )
    )
    return d_oraw, d_lraw, d_sink, d_prev_p, d_eras, d_gl, d_gb


@_post_attn_sink_delta_gate_transpose_bwd_op.register_fake
def _post_attn_sink_delta_gate_transpose_bwd_fake(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    B: int,
    H: int,
    T: int,
    D: int,
    has_sink: bool,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_d_out_raw: bool,
    needs_d_lse_raw: bool,
    needs_d_sink: bool,
    needs_d_prev_p: bool,
    needs_d_erasure: bool,
    needs_d_gl: bool,
    needs_d_gb: bool,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ref_t = delta_p_cur if has_deltaloop else out_sink
    act_dtype = ref_t.dtype
    device = ref_t.device
    lse_dtype = lse_sink.dtype if has_sink else (torch.float64 if act_dtype == torch.float64 else torch.float32)
    return (
        torch.empty((B, H, T, D), dtype=act_dtype, device=device) if needs_d_out_raw else torch.empty((0,), dtype=act_dtype, device=device),
        torch.empty((B, H, T), dtype=lse_dtype, device=device) if (has_sink and needs_d_lse_raw) else torch.empty((0,), dtype=lse_dtype, device=device),
        torch.empty_like(sink_logit, memory_format=torch.contiguous_format) if (has_sink and needs_d_sink) else torch.empty((0,), dtype=sink_logit.dtype, device=device),
        torch.empty_like(delta_prev_p, memory_format=torch.contiguous_format) if (has_deltaloop and has_prev_p and needs_d_prev_p) else torch.empty((0,), dtype=delta_prev_p.dtype, device=device),
        torch.empty_like(delta_erasure_logit, memory_format=torch.contiguous_format) if (has_deltaloop and needs_d_erasure) else torch.empty((0,), dtype=delta_erasure_logit.dtype, device=device),
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format) if (has_gate and needs_d_gl) else torch.empty((0,), dtype=gate_logits.dtype, device=device),
        torch.empty_like(gate_bias, memory_format=torch.contiguous_format) if (has_gate and has_bias and needs_d_gb) else torch.empty((0,), dtype=gate_bias.dtype, device=device),
    )


def _post_attn_sink_delta_gate_transpose_setup_context(ctx, inputs, output):
    (
        out_raw, _lse_raw, sink_logit, delta_prev_p, delta_erasure_logit,
        gate_logits, gate_bias,
        has_sink, has_deltaloop, has_prev_p, has_gate, has_bias, norm_eps,
    ) = inputs
    _, out_sink, lse_sink, delta_p_cur, delta_rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        out_sink, lse_sink, sink_logit, delta_p_cur, delta_rstd,
        delta_prev_p, delta_erasure_logit, gate_logits, gate_bias,
    )
    ctx.shape_bhtd = tuple(int(x) for x in out_raw.shape)
    ctx.act_dtype = out_raw.dtype
    ctx.has_sink = bool(has_sink)
    ctx.has_deltaloop = bool(has_deltaloop)
    ctx.has_prev_p = bool(has_prev_p)
    ctx.has_gate = bool(has_gate)
    ctx.has_bias = bool(has_bias)
    ctx.norm_eps = float(norm_eps)


def _post_attn_sink_delta_gate_transpose_backward(ctx, dy, _g_os, _g_ls, d_dp_cur_ext, _g_dr):
    (
        out_sink, lse_sink, sink_logit, delta_p_cur, delta_rstd,
        delta_prev_p, delta_erasure_logit, gate_logits, gate_bias,
    ) = ctx.saved_tensors
    needs_d_out_raw = bool(ctx.needs_input_grad[0])
    needs_d_lse_raw = bool(ctx.needs_input_grad[1]) and ctx.has_sink
    needs_d_sink = bool(ctx.needs_input_grad[2]) and ctx.has_sink
    needs_d_prev_p = bool(ctx.needs_input_grad[3]) and ctx.has_deltaloop and ctx.has_prev_p
    needs_d_erasure = bool(ctx.needs_input_grad[4]) and ctx.has_deltaloop
    needs_d_gl = bool(ctx.needs_input_grad[5]) and ctx.has_gate
    needs_d_gb = bool(ctx.needs_input_grad[6]) and ctx.has_gate and ctx.has_bias

    has_dy = dy is not None
    has_dp_ext = ctx.has_deltaloop and (d_dp_cur_ext is not None) and (d_dp_cur_ext.numel() > 0)
    if (not has_dy and not has_dp_ext) or not (
        needs_d_out_raw or needs_d_lse_raw or needs_d_sink
        or needs_d_prev_p or needs_d_erasure or needs_d_gl or needs_d_gb
    ):
        return (None,) * 13

    ref_dev = delta_p_cur.device if ctx.has_deltaloop else out_sink.device
    dy_arg = dy if has_dy else torch.empty((0,), dtype=ctx.act_dtype, device=ref_dev)
    dp_ext_arg = d_dp_cur_ext if has_dp_ext else torch.empty((0,), dtype=ctx.act_dtype, device=ref_dev)
    B, H, T, D = ctx.shape_bhtd
    d_oraw, d_lraw, d_sink, d_prev_p, d_eras, d_gl, d_gb = (
        _post_attn_sink_delta_gate_transpose_bwd_op(
            dy_arg, dp_ext_arg, out_sink, lse_sink, sink_logit,
            delta_p_cur, delta_rstd, delta_prev_p, delta_erasure_logit,
            gate_logits, gate_bias,
            B, H, T, D,
            ctx.has_sink, ctx.has_deltaloop, ctx.has_prev_p, ctx.has_gate, ctx.has_bias,
            has_dy, has_dp_ext,
            needs_d_out_raw, needs_d_lse_raw, needs_d_sink,
            needs_d_prev_p, needs_d_erasure, needs_d_gl, needs_d_gb,
            ctx.norm_eps,
        )
    )
    return (
        d_oraw if needs_d_out_raw else None,
        d_lraw if needs_d_lse_raw else None,
        d_sink if needs_d_sink else None,
        d_prev_p if needs_d_prev_p else None,
        d_eras if needs_d_erasure else None,
        d_gl if needs_d_gl else None,
        d_gb if needs_d_gb else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_post_attn_sink_delta_gate_transpose_fwd_op.register_autograd(
    _post_attn_sink_delta_gate_transpose_backward,
    setup_context=_post_attn_sink_delta_gate_transpose_setup_context,
)


def fused_post_attn_sink_delta_gate_transpose(
    out_raw: torch.Tensor,
    lse_raw: Optional[torch.Tensor] = None,
    sink_logit: Optional[torch.Tensor] = None,
    *,
    delta_prev_p: Optional[torch.Tensor] = None,
    delta_erasure_logit: Optional[torch.Tensor] = None,
    gate_logits: Optional[torch.Tensor] = None,
    gate_bias: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused post-attention epilogue: sink LSE scale + DeltaLoop Unit-RMS/erasure + GatedAttn + transpose.

    Returns `(y_bt_hd, delta_p_cur)` where `delta_p_cur` is `(B, H, T, D)` when
    `delta_erasure_logit is not None`, else `None`.
    """
    device = out_raw.device
    has_sink = (lse_raw is not None) and (sink_logit is not None)
    has_deltaloop = delta_erasure_logit is not None
    has_prev_p = has_deltaloop and (delta_prev_p is not None)
    has_gate = gate_logits is not None
    has_bias = has_gate and (gate_bias is not None)

    lse_arg = lse_raw if has_sink else torch.empty((0,), dtype=torch.float32, device=device)
    sink_arg = sink_logit if has_sink else torch.empty((0,), dtype=torch.float32, device=device)
    prev_arg = delta_prev_p if has_prev_p else torch.empty((0,), dtype=out_raw.dtype, device=device)
    eras_arg = delta_erasure_logit if has_deltaloop else torch.empty((0,), dtype=torch.float32, device=device)
    gl_arg = gate_logits if has_gate else torch.empty((0,), dtype=out_raw.dtype, device=device)
    gb_arg = gate_bias if has_bias else torch.empty((0,), dtype=torch.float32, device=device)

    y_bt_hd, _, _, delta_p_cur, _ = _post_attn_sink_delta_gate_transpose_fwd_op(
        out_raw, lse_arg, sink_arg, prev_arg, eras_arg, gl_arg, gb_arg,
        bool(has_sink), bool(has_deltaloop), bool(has_prev_p), bool(has_gate), bool(has_bias),
        float(norm_eps),
    )
    return y_bt_hd, (delta_p_cur if has_deltaloop else None)
