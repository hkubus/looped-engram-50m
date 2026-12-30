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
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        H_TOT: tl.constexpr,
        D: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PER_HEAD_WEIGHT: tl.constexpr,
        ROPE_BATCHED: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        h_i64 = h.to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D)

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
            if ROPE_BATCHED:
                pos = n_offs
            else:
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
        stride_qkv_b,
        stride_qkv_t,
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
                    b_idx = (n_offs // T).to(tl.int64)
                    t_idx = (n_offs % T).to(tl.int64)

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

                    if ROPE_BATCHED:
                        pos = n_offs
                    else:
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
                    b_idx = (n_offs // T).to(tl.int64)
                    t_idx = (n_offs % T).to(tl.int64)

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

                    if ROPE_BATCHED:
                        pos = n_offs
                    else:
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
    # Avoid copying strided slices from fused qkv_gate_proj when last dim is unit-strided.
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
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
        eps,
        H_Q=n_heads,
        H_KV=n_kv_heads,
        H_TOT=h_tot,
        D=head_dim,
        D_HALF=head_dim // 2,
        BLOCK_N=block_n,
        PER_HEAD_WEIGHT=per_head,
        ROPE_BATCHED=(rope_mode == "batched"),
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

    # Read strided qkv_gate_proj slices and transposed BHTD grads directly without copying.
    qkv_in = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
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


def fused_powlu_m3(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute PowLU m=3 gated activation phi_3(gate) * up on fused gate_up (..., 2*d_ff) -> (..., d_ff).

    Registered as a `torch.library.custom_op` so `torch.compile` traces it with zero graph
    breaks (unlike the raw `_PowLUM3Fn` autograd.Function). Falls back to the exact eager
    PyTorch reference on CPU or when Triton is unavailable.
    """
    return _fused_powlu_m3_fwd_op(gate_up)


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    df = d.float()
    zf = z.float()
    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
    coeff = dot / z_sq
    h_f = zf + df - coeff * zf
    h_out = h_f.to(dtype=d.dtype).contiguous()
    # P1-6 fix: compute rstd and y from the ROUNDED h_out (cast back to fp32), so
    # forward and backward use identical values for bf16/fp16. The backward kernel
    # loads the rounded h_out and the stored rstd; computing rstd from fp32 h_f here
    # while backward uses rounded h_out caused a rounding mismatch.
    h_rounded = h_out.float()
    rstd = torch.rsqrt(h_rounded.pow(2).mean(dim=-1) + float(norm_eps))
    y = (h_rounded * rstd.unsqueeze(-1) * weight.float()).to(dtype=d.dtype).contiguous()
    return y, h_out, rstd.contiguous()


def _olt_add_rms_norm_bwd_ref(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = h_out.shape[-1]
    df = d.float()
    zf = z.float()
    h_f = h_out.float()
    dy_f = dy.float()
    w_f = weight.float()
    rstd_u = rstd.unsqueeze(-1)

    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
    coeff = dot / z_sq

    # RMSNorm backward: total grad wrt h.
    dyw = dy_f * w_f
    dot_h = (dyw * h_f).sum(dim=-1, keepdim=True) / float(D)
    dh = rstd_u * (dyw - h_f * (rstd_u * rstd_u * dot_h))
    if has_dh_in:
        dh = dh + dh_in.float()

    if needs_dw:
        reduce_dims = tuple(range(h_f.ndim - 1))
        dw = (dy_f * h_f * rstd_u).sum(dim=reduce_dims).to(dtype=weight.dtype)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=weight.device)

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
        h_cast = h_f.to(H_OUT_ptr.dtype.element_ty)
        tl.store(H_OUT_ptr + row * stride_h + d_offs, h_cast, mask=d_mask)

        # P1-6 fix: compute RMSNorm from the ROUNDED h (h_cast back to fp32), not the
        # fp32 h_f. The backward kernel loads the rounded h_out from H_ptr and uses
        # the stored rstd; if forward computed rstd from fp32 h_f but backward uses
        # rounded h_out, the two disagree for bf16/fp16 (rounding mismatch). Using
        # the rounded h for both rstd and y makes forward/backward exactly consistent.
        h_rounded = h_cast.to(tl.float32)
        sum_sq = tl.sum(h_rounded * h_rounded, axis=0)
        rstd = tl.rsqrt(sum_sq * inv_d + norm_eps)
        tl.store(RSTD_ptr + row, rstd)
        w = tl.load(W_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y = (h_rounded * rstd * w).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y + d_offs, y, mask=d_mask)

    @triton.jit
    def _olt_add_rms_norm_bwd_kernel(
        D_ptr,
        Z_ptr,
        H_ptr,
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
        stride_h,
        stride_dy,
        stride_dhin,
        stride_dd,
        stride_dz,
        BLOCK_D: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DD: tl.constexpr,
        NEEDS_DZ: tl.constexpr,
        NEEDS_DW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_i64 = pid.to(tl.int64)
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

            # RMSNorm backward -> total grad wrt h.
            dyw = dy_f * w
            dot_h = tl.sum(dyw * h_f, axis=0) * inv_d
            dh = rstd * (dyw - h_f * (rstd * rstd * dot_h))
            if HAS_DH_IN:
                dh_in = tl.load(
                    DH_IN_ptr + row_i64 * stride_dhin + d_offs, mask=d_mask, other=0.0
                ).to(tl.float32)
                dh = dh + dh_in

            if NEEDS_DD or NEEDS_DZ:
                d = tl.load(D_ptr + row_i64 * stride_d + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                z = tl.load(Z_ptr + row_i64 * stride_z + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dot = tl.sum(d * z, axis=0)
                z_sq = tl.sum(z * z, axis=0) + olt_eps
                coeff = dot / z_sq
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

        if NEEDS_DW:
            tl.store(DW_PART_ptr + pid_i64 * D + d_offs, dw_acc, mask=d_mask)


@torch.library.custom_op("looped_engram::fused_olt_add_rms_norm_fwd", mutates_args=())
def _fused_olt_add_rms_norm_fwd_op(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = d.shape[-1]
    if D <= 0:
        raise ValueError(f"fused_olt_add_rms_norm requires D > 0, got {D}")
    if d.shape != z.shape:
        raise ValueError(
            f"fused_olt_add_rms_norm shape mismatch: d={tuple(d.shape)} vs z={tuple(z.shape)}"
        )
    if weight.shape != (D,):
        raise ValueError(f"fused_olt_add_rms_norm weight shape {tuple(weight.shape)} != ({D},)")
    same_cuda = d.is_cuda and z.device == d.device and weight.device == d.device
    if (not HAS_TRITON) or (not same_cuda) or D > 1024:
        return _olt_add_rms_norm_fwd_ref(d, z, weight, olt_eps, norm_eps)

    orig_shape = d.shape
    d_2d = d.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    N = d_2d.shape[0]
    device = d.device

    y_2d = torch.empty_like(d_2d)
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
            y_2d.stride(0),
            h_2d.stride(0),
            BLOCK_D=1024,
            num_warps=4,
        )

    return y_2d.view(orig_shape), h_2d.view(orig_shape), rstd_1d.view(orig_shape[:-1])


@_fused_olt_add_rms_norm_fwd_op.register_fake
def _fused_olt_add_rms_norm_fwd_fake(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float,
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(d, memory_format=torch.contiguous_format),
        torch.empty_like(d, memory_format=torch.contiguous_format),
        torch.empty(d.shape[:-1], dtype=torch.float32, device=d.device),
    )


@torch.library.custom_op("looped_engram::fused_olt_add_rms_norm_bwd", mutates_args=())
def _fused_olt_add_rms_norm_bwd_op(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = h_out.shape[-1]
    same_cuda = (
        h_out.is_cuda
        and dy.device == h_out.device
        and d.device == h_out.device
        and z.device == h_out.device
        and weight.device == h_out.device
        and rstd.device == h_out.device
        and (not has_dh_in or dh_in.device == h_out.device)
    )
    if (not HAS_TRITON) or (not same_cuda) or D <= 0 or D > 1024:
        return _olt_add_rms_norm_bwd_ref(
            dy, dh_in, d, z, h_out, weight, rstd, olt_eps,
            has_dh_in, needs_dd, needs_dz, needs_dw,
        )

    orig_shape = h_out.shape
    h_2d = h_out.reshape(-1, D).contiguous()
    dy_2d = dy.reshape(-1, D).contiguous()
    d_2d = d.reshape(-1, D).contiguous()
    z_2d = z.reshape(-1, D).contiguous()
    w_c = weight.contiguous()
    rstd_1d = rstd.reshape(-1).contiguous()
    N = h_2d.shape[0]
    device = h_out.device

    if N == 0:
        empty_d = torch.empty((0,), dtype=d.dtype, device=device)
        empty_z = torch.empty((0,), dtype=z.dtype, device=device)
        empty_w = torch.empty((0,), dtype=weight.dtype, device=device)
        return (
            torch.zeros_like(d) if needs_dd else empty_d,
            torch.zeros_like(z) if needs_dz else empty_z,
            torch.zeros_like(weight) if needs_dw else empty_w,
        )

    if has_dh_in:
        dhin_2d = dh_in.reshape(-1, D).contiguous()
        stride_dhin = dhin_2d.stride(0)
    else:
        dhin_2d = torch.empty((1,), dtype=h_out.dtype, device=device)
        stride_dhin = 0

    dd_2d = torch.empty_like(d_2d) if needs_dd else torch.empty((1,), dtype=d.dtype, device=device)
    dz_2d = torch.empty_like(z_2d) if needs_dz else torch.empty((1,), dtype=z.dtype, device=device)
    stride_dd = dd_2d.stride(0) if needs_dd else 0
    stride_dz = dz_2d.stride(0) if needs_dz else 0

    num_progs = min(N, _get_add_rms_max_progs(device))
    dw_part = (
        torch.empty((num_progs, D), dtype=torch.float32, device=device)
        if needs_dw
        else torch.empty((1,), dtype=torch.float32, device=device)
    )

    _olt_add_rms_norm_bwd_kernel[(num_progs,)](
        d_2d,
        z_2d,
        h_2d,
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
        h_2d.stride(0),
        dy_2d.stride(0),
        stride_dhin,
        stride_dd,
        stride_dz,
        BLOCK_D=1024,
        HAS_DH_IN=has_dh_in,
        NEEDS_DD=needs_dd,
        NEEDS_DZ=needs_dz,
        NEEDS_DW=needs_dw,
        num_warps=4,
    )

    dd_out = dd_2d.view(orig_shape) if needs_dd else torch.empty((0,), dtype=d.dtype, device=device)
    dz_out = dz_2d.view(orig_shape) if needs_dz else torch.empty((0,), dtype=z.dtype, device=device)
    dw_out = (
        dw_part.sum(dim=0).to(dtype=weight.dtype)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=device)
    )
    return dd_out, dz_out, dw_out


@_fused_olt_add_rms_norm_bwd_op.register_fake
def _fused_olt_add_rms_norm_bwd_fake(
    dy: torch.Tensor,
    dh_in: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor,
    h_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    olt_eps: float,
    has_dh_in: bool,
    needs_dd: bool,
    needs_dz: bool,
    needs_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(d, memory_format=torch.contiguous_format)
        if needs_dd
        else torch.empty((0,), dtype=d.dtype, device=d.device),
        torch.empty_like(z, memory_format=torch.contiguous_format)
        if needs_dz
        else torch.empty((0,), dtype=z.dtype, device=z.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
    )


def _olt_add_rms_norm_setup_context(ctx, inputs, output):
    d, z, weight, olt_eps, _ = inputs
    _, h_out, rstd = output
    ctx.save_for_backward(d, z, h_out, weight, rstd)
    ctx.olt_eps = float(olt_eps)


def _olt_add_rms_norm_backward(ctx, dy, dh_in, _grad_rstd):
    d, z, h_out, weight, rstd = ctx.saved_tensors
    needs_dd = bool(ctx.needs_input_grad[0])
    needs_dz = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    olt_eps = float(ctx.olt_eps)

    if dy is None:
        # No grad through y; only the h path (residual stream) contributes.
        if dh_in is None or not (needs_dd or needs_dz):
            return None, None, None, None, None
        # h = z + d - coeff*z ; dh_in flows into both d and z.
        df = d.float()
        zf = z.float()
        dot = (df * zf).sum(dim=-1, keepdim=True)
        z_sq = (zf * zf).sum(dim=-1, keepdim=True) + olt_eps
        coeff = dot / z_sq
        g = dh_in.float()
        gz = (g * zf).sum(dim=-1, keepdim=True)
        dd = (g - zf * (gz / z_sq)).to(dtype=d.dtype) if needs_dd else None
        dz = (g * (1.0 - coeff) - gz * (df - 2.0 * coeff * zf) / z_sq).to(dtype=z.dtype) if needs_dz else None
        return dd, dz, None, None, None

    has_dh_in = dh_in is not None
    dh_in_arg = dh_in if has_dh_in else torch.empty((0,), dtype=h_out.dtype, device=h_out.device)
    dd, dz, dw = _fused_olt_add_rms_norm_bwd_op(
        dy,
        dh_in_arg,
        d,
        z,
        h_out,
        weight,
        rstd,
        olt_eps,
        has_dh_in,
        needs_dd,
        needs_dz,
        needs_dw,
    )
    return (
        dd if needs_dd else None,
        dz if needs_dz else None,
        dw if needs_dw else None,
        None,
        None,
    )


_fused_olt_add_rms_norm_fwd_op.register_autograd(
    _olt_add_rms_norm_backward, setup_context=_olt_add_rms_norm_setup_context
)


def fused_olt_add_rms_norm(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused OLT tangential project + residual add + RMSNorm in one pass.

    Computes `d_perp = d - (<d,z>/(||z||^2+olt_eps)) * z`, `h = z + d_perp`,
    `y = rms_norm(h, weight, norm_eps)` and returns `(y, h)`. Registered as a
    `torch.library.custom_op` so `torch.compile` traces it with zero graph breaks.
    Falls back to the exact eager PyTorch reference on CPU or when Triton is unavailable.
    """
    if d.shape != z.shape:
        raise ValueError(
            f"fused_olt_add_rms_norm shape mismatch: d={tuple(d.shape)} vs z={tuple(z.shape)}"
        )
    if d.ndim < 1 or d.shape[-1] <= 0:
        raise ValueError(f"fused_olt_add_rms_norm requires non-empty last dim, got {tuple(d.shape)}")
    if weight.shape != (d.shape[-1],):
        raise ValueError(
            f"fused_olt_add_rms_norm weight shape {tuple(weight.shape)} != ({d.shape[-1]},)"
        )
    if z.dtype != d.dtype:
        z = z.to(dtype=d.dtype)
    y, h_out, _ = _fused_olt_add_rms_norm_fwd_op(d, z, weight, float(olt_eps), float(norm_eps))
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
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    b = bias if bias.dtype == x.dtype else bias.to(dtype=x.dtype)
    # left-pad x with k-1 zeros along T
    x_ext = F.pad(x.transpose(1, 2), (k - 1, 0), value=0.0)  # (B, D, T + k - 1)
    out = torch.zeros((B, D, T), dtype=x.dtype, device=x.device)
    for j in range(k):
        tap_x = x_ext[:, :, j:j + T]  # (B, D, T) = x[b, t-(k-1)+j, d] (j=0 oldest tap)
        # bit j set => tap invalid => zero it
        valid = ((bitmask >> j) & 1 == 0).unsqueeze(1).to(dtype=x.dtype)  # (B, 1, T)
        out = out + tap_x * valid * w[:, j].view(1, -1, 1)
    out = out + b.view(1, -1, 1)
    conv_out = out.transpose(1, 2).contiguous()  # (B, T, D) in x.dtype
    if add_residual:
        return (x + conv_out).contiguous()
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
    if (not HAS_TRITON) or (not same_cuda):
        return _eot_dw_conv1d_fwd_ref(x, bitmask, weight, bias, k, add_residual=bool(add_residual))

    x_c = x.contiguous()
    m_c = bitmask.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    out = torch.empty_like(x_c)
    if B > 0 and T > 0 and D > 0:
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
    if (not HAS_TRITON) or (not same_cuda):
        return _eot_dw_conv1d_bwd_ref(
            dy, x, bitmask, weight, k, needs_dx, needs_dw, needs_db, add_residual=bool(add_residual)
        )

    dy_c = dy.contiguous()
    x_c = x.contiguous()
    m_c = bitmask.contiguous()
    w_c = weight.contiguous()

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
    has_eot = (eot_state is not None) and (eot_new is not None)
    resid_t = x_residual if x_residual is not None else x_new
    same_cuda = (
        x_new.is_cuda
        and state.device == x_new.device
        and weight.device == x_new.device
        and bias.device == x_new.device
        and resid_t.device == x_new.device
        and ((not has_eot) or (eot_state.device == x_new.device and eot_new.device == x_new.device))
    )
    if (not HAS_TRITON) or (not same_cuda):
        out, new_state, new_eot = _eot_dw_conv1d_decode_ref(
            x_new, state, eot_state if has_eot else None, eot_new if has_eot else None,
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
        en_c = eot_new.to(dtype=torch.uint8).contiguous()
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
    new_eot_state = new_eot_u8.to(dtype=torch.bool) if has_eot else None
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
                da,
                mask=mask_2d,
            )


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
        torch.empty((N, dim), device=h2_c.device, dtype=torch.float32)
        if needs_da
        else torch.empty((1,), device=h2_c.device, dtype=torch.float32)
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
        torch.empty((N, dim), device=h2.device, dtype=torch.float32)
        if needs_da
        else torch.empty((1,), device=h2.device, dtype=torch.float32)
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
            with torch.amp.autocast(device_type=h2.device.type, enabled=False):
                if needs_dh:
                    w_mm = (
                        gate_weight
                        if gate_weight.dtype == h2.dtype
                        else gate_weight.to(h2.dtype)
                    )
                    dh = (da2 @ w_mm.float()).to(dtype=h_n.dtype).view(orig_shape)
                if needs_dw:
                    dw = (da2.t() @ h2.float()).to(dtype=gate_weight.dtype)
                if needs_db:
                    db = da2.sum(dim=0).to(dtype=gate_bias.dtype)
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


def fused_ple_residual(
    h_n: torch.Tensor,
    v: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor | None,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Fused PLE residual: gamma * sigmoid(gate_proj(h_n)) * v.

    `h_n` is (..., dim) RMSNormed hidden, `v` is (..., dim) precomputed out_proj(engram),
    `gate_weight` is (dim, dim), `gate_bias` is (dim,) or None. Returns (..., dim).
    Registered as a torch.library.custom_op with an exact autograd backward, so it is
    torch.compile-clean and gradient-correct on CUDA (P0-4). Falls back to the eager
    reference on CPU / non-Triton / mixed-device inputs (P1-5).
    """
    if h_n.shape != v.shape:
        raise ValueError(
            f"fused_ple_residual shape mismatch: h_n={tuple(h_n.shape)} vs v={tuple(v.shape)}"
        )
    return _fused_ple_residual_op(h_n, v, gate_weight, gate_bias, float(gamma))
