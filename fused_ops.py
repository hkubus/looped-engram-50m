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

from typing import Tuple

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
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        H_TOT: tl.constexpr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PER_HEAD_WEIGHT: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        h_i64 = h.to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D)

        qkv_ptrs = (
            QKV_ptr
            + n_offs[:, None].to(tl.int64) * (H_TOT * D)
            + h_i64 * D
            + d_offs[None, :]
        )
        x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0)

        if h < H_Q + H_KV:
            x_f = x.to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_f, [BLOCK_N, D_HALF, 2]))
            sum_sq = tl.sum(x_even * x_even + x_odd * x_odd, axis=1)
            rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)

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
            w_even, w_odd = tl.split(tl.reshape(w, [D_HALF, 2]))

            half_offs = tl.arange(0, D_HALF)
            pos = n_offs % T
            cs_offs = pos[:, None].to(tl.int64) * D_HALF + half_offs[None, :]
            cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
            sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            u_even = x_even * rstd[:, None] * w_even[None, :]
            u_odd = x_odd * rstd[:, None] * w_odd[None, :]

            y_even = u_even * cos - u_odd * sin
            y_odd = u_even * sin + u_odd * cos
            y = tl.reshape(tl.join(y_even, y_odd), [BLOCK_N, D]).to(QKV_ptr.dtype.element_ty)

            if h < H_Q:
                q_ptrs = (
                    Q_OUT_ptr
                    + n_offs[:, None].to(tl.int64) * (H_Q * D)
                    + h_i64 * D
                    + d_offs[None, :]
                )
                tl.store(q_ptrs, y, mask=n_mask[:, None])
                tl.store(Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, rstd, mask=n_mask)
            else:
                hk_i64 = (h - H_Q).to(tl.int64)
                k_ptrs = (
                    K_OUT_ptr
                    + n_offs[:, None].to(tl.int64) * (H_KV * D)
                    + hk_i64 * D
                    + d_offs[None, :]
                )
                tl.store(k_ptrs, y, mask=n_mask[:, None])
                tl.store(K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, rstd, mask=n_mask)
        else:
            hv_i64 = (h - H_Q - H_KV).to(tl.int64)
            v_ptrs = (
                V_OUT_ptr
                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                + hv_i64 * D
                + d_offs[None, :]
            )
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
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        pid_n_i64 = pid_n.to(tl.int64)
        h_i64 = h.to(tl.int64)
        d_offs = tl.arange(0, D)
        half_offs = tl.arange(0, D_HALF)
        step_n = NUM_N_BLOCKS * BLOCK_N

        if h < H_Q:
            if NEEDS_DQKV or NEEDS_DQW:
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

                    qkv_ptrs = (
                        QKV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                    x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                    dy_ptrs = (
                        DQ_ptr
                        + n_offs[:, None].to(tl.int64) * (H_Q * D)
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                    dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                    rstd = tl.load(
                        Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h_i64, mask=n_mask, other=0.0
                    )

                    pos = n_offs % T
                    cs_offs = pos[:, None].to(tl.int64) * D_HALF + half_offs[None, :]
                    cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                    sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                    du_even = dy_even * cos + dy_odd * sin
                    du_odd = -dy_even * sin + dy_odd * cos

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
        elif h < H_Q + H_KV:
            if NEEDS_DQKV or NEEDS_DKW:
                hk_i64 = (h - H_Q).to(tl.int64)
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

                    qkv_ptrs = (
                        QKV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                        + h_i64 * D
                        + d_offs[None, :]
                    )
                    x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                    dy_ptrs = (
                        DK_ptr
                        + n_offs[:, None].to(tl.int64) * (H_KV * D)
                        + hk_i64 * D
                        + d_offs[None, :]
                    )
                    dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                    rstd = tl.load(
                        K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk_i64, mask=n_mask, other=0.0
                    )

                    pos = n_offs % T
                    cs_offs = pos[:, None].to(tl.int64) * D_HALF + half_offs[None, :]
                    cos = tl.load(COS_ptr + cs_offs, mask=n_mask[:, None], other=1.0).to(tl.float32)
                    sin = tl.load(SIN_ptr + cs_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

                    du_even = dy_even * cos + dy_odd * sin
                    du_odd = -dy_even * sin + dy_odd * cos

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
            if NEEDS_DQKV:
                hv_i64 = (h - H_Q - H_KV).to(tl.int64)
                for n_start in range(pid_n * BLOCK_N, N, step_n):
                    n_offs = n_start + tl.arange(0, BLOCK_N)
                    n_mask = n_offs < N
                    dv_ptrs = (
                        DV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_KV * D)
                        + hv_i64 * D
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

    cos_f = cos.float()
    sin_f = sin.float()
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

    cos_f = cos.float()
    sin_f = sin.float()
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
    if last_dim != h_tot * head_dim:
        raise ValueError(
            f"qkv last dim {last_dim} != (n_heads + 2*n_kv_heads)*head_dim ({h_tot * head_dim})"
        )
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
    shared_rope = cos.numel() == T * (head_dim // 2) and sin.numel() == T * (head_dim // 2)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (not shared_rope)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_fwd_ref(
            qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, eps
        )

    N = B * T

    qkv_c = qkv.contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    cos_c = cos.reshape(T, head_dim // 2).contiguous()
    sin_c = sin.reshape(T, head_dim // 2).contiguous()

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
        qkv_c,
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
        eps,
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        PER_HEAD_WEIGHT=per_head,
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
    shared_rope = cos.numel() == T * (head_dim // 2) and sin.numel() == T * (head_dim // 2)
    if (
        (not HAS_TRITON)
        or (not same_cuda)
        or (not shared_rope)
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

    qkv_c = qkv.contiguous()
    dq_c = dq.contiguous()
    dk_c = dk.contiguous()
    dv_c = dv.contiguous()
    qw_c = q_weight.contiguous()
    kw_c = k_weight.contiguous()
    cos_c = cos.reshape(T, head_dim // 2).contiguous()
    sin_c = sin.reshape(T, head_dim // 2).contiguous()
    qr_c = q_rstd.contiguous()
    kr_c = k_rstd.contiguous()

    block_n = 64 if head_dim <= 64 else 32
    num_n_blocks = min(triton.cdiv(N, block_n), 256)

    dqkv = torch.empty_like(qkv_c) if needs_dqkv else torch.empty((1,), dtype=qkv.dtype, device=device)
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
        qkv_c,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        qr_c,
        kr_c,
        dq_c,
        dk_c,
        dv_c,
        dqkv,
        dwq_part,
        dwk_part,
        N,
        T,
        num_n_blocks,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV split + QK RMSNorm + interleaved RoPE returning contiguous (Q, K, V) in BTHD layout."""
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

    Avoids wasting lanes on non-power-of-2 hidden dims > 512 (e.g. D=576 or D=768, where
    single-pass BLOCK_D=1024 leaves 25-44% of lanes idle) by using multi-pass tiling with
    a divisor power-of-2 tile (BLOCK_D=256 for D=768 -> 3x256, BLOCK_D=64 for D=576 -> 9x64,
    or BLOCK_D=256 fallback).
    """
    if D <= 512 or (D <= 1024 and _is_pow2(D)):
        next_p2 = triton.next_power_of_2(D) if HAS_TRITON else (1 << max(0, D - 1).bit_length())
        block_d = max(16, int(next_p2))
        num_warps = 8 if block_d >= 1024 else 4
        return True, block_d, num_warps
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
