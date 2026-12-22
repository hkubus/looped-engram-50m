"""Fused Triton kernels (with exact PyTorch CPU fallbacks) for Blackwell (sm_120).

Provides zero-graph-break `torch.library.custom_op` ops for the 28-layer unrolled loop:
  1. `fused_qkv_qk_norm_rope`: single-pass fused QKV split + QK RMSNorm + interleaved RoPE
     on CUDA (1 kernel fwd, 1 deterministic zero-atomic kernel bwd writing directly into
     contiguous `dqkv`), eliminating intermediate Q/K norm buffers and `split_backward` cat.
  2. `fused_swiglu`: single-pass `silu(gate) * up` directly on fused `gate_up` (..., 2*d_ff),
     with single-pass backward writing directly into contiguous `d_gate_up` (zero `torch.cat`).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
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
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        d_offs = tl.arange(0, D)

        qkv_ptrs = (
            QKV_ptr
            + n_offs[:, None].to(tl.int64) * (H_TOT * D)
            + h * D
            + d_offs[None, :]
        )
        x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0)

        if h < H_Q + H_KV:
            x_f = x.to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_f, [BLOCK_N, D_HALF, 2]))
            sum_sq = tl.sum(x_even * x_even + x_odd * x_odd, axis=1)
            rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)

            if h < H_Q:
                w = tl.load(QW_ptr + d_offs).to(tl.float32)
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
                    + h * D
                    + d_offs[None, :]
                )
                tl.store(q_ptrs, y, mask=n_mask[:, None])
                tl.store(Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h, rstd, mask=n_mask)
            else:
                hk = h - H_Q
                k_ptrs = (
                    K_OUT_ptr
                    + n_offs[:, None].to(tl.int64) * (H_KV * D)
                    + hk * D
                    + d_offs[None, :]
                )
                tl.store(k_ptrs, y, mask=n_mask[:, None])
                tl.store(K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk, rstd, mask=n_mask)
        else:
            hv = h - H_Q - H_KV
            v_ptrs = (
                V_OUT_ptr
                + n_offs[:, None].to(tl.int64) * (H_KV * D)
                + hv * D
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
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        d_offs = tl.arange(0, D)
        half_offs = tl.arange(0, D_HALF)
        step_n = NUM_N_BLOCKS * BLOCK_N

        if h < H_Q:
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
                    + h * D
                    + d_offs[None, :]
                )
                x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                dy_ptrs = (
                    DQ_ptr
                    + n_offs[:, None].to(tl.int64) * (H_Q * D)
                    + h * D
                    + d_offs[None, :]
                )
                dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                rstd = tl.load(
                    Q_RSTD_ptr + n_offs.to(tl.int64) * H_Q + h, mask=n_mask, other=0.0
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
                        + h * D
                        + d_offs[None, :]
                    )
                    tl.store(dqkv_ptrs, dx, mask=n_mask[:, None])

            if NEEDS_DQW:
                dw = tl.reshape(tl.join(dw_even_acc, dw_odd_acc), [D])
                tl.store(DWQ_PART_ptr + (pid_n * H_Q + h) * D + d_offs, dw)
        elif h < H_Q + H_KV:
            hk = h - H_Q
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
                    + h * D
                    + d_offs[None, :]
                )
                x = tl.load(qkv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                x_even, x_odd = tl.split(tl.reshape(x, [BLOCK_N, D_HALF, 2]))

                dy_ptrs = (
                    DK_ptr
                    + n_offs[:, None].to(tl.int64) * (H_KV * D)
                    + hk * D
                    + d_offs[None, :]
                )
                dy = tl.load(dy_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                dy_even, dy_odd = tl.split(tl.reshape(dy, [BLOCK_N, D_HALF, 2]))
                rstd = tl.load(
                    K_RSTD_ptr + n_offs.to(tl.int64) * H_KV + hk, mask=n_mask, other=0.0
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
                        + h * D
                        + d_offs[None, :]
                    )
                    tl.store(dqkv_ptrs, dx, mask=n_mask[:, None])

            if NEEDS_DKW:
                dw = tl.reshape(tl.join(dw_even_acc, dw_odd_acc), [D])
                tl.store(DWK_PART_ptr + (pid_n * H_KV + hk) * D + d_offs, dw)
        else:
            if NEEDS_DQKV:
                hv = h - H_Q - H_KV
                for n_start in range(pid_n * BLOCK_N, N, step_n):
                    n_offs = n_start + tl.arange(0, BLOCK_N)
                    n_mask = n_offs < N
                    dv_ptrs = (
                        DV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_KV * D)
                        + hv * D
                        + d_offs[None, :]
                    )
                    dv = tl.load(dv_ptrs, mask=n_mask[:, None], other=0.0)
                    dqkv_ptrs = (
                        DQKV_ptr
                        + n_offs[:, None].to(tl.int64) * (H_TOT * D)
                        + h * D
                        + d_offs[None, :]
                    )
                    tl.store(dqkv_ptrs, dv, mask=n_mask[:, None])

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
    v_out = v_raw.view(B, T, n_kv_heads, head_dim).contiguous()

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
        dq_w = (du_q * q_f * q_rstd.unsqueeze(-1)).sum(dim=(0, 1, 2)).to(dtype=q_weight.dtype)
    else:
        dq_w = torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device)

    if needs_dkw:
        dk_w = (du_k * k_f * k_rstd.unsqueeze(-1)).sum(dim=(0, 1, 2)).to(dtype=k_weight.dtype)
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
    if (
        (not HAS_TRITON)
        or (not qkv.is_cuda)
        or (not _is_pow2(head_dim))
        or head_dim < 2
        or head_dim > 256
    ):
        return _qkv_qk_norm_rope_fwd_ref(
            qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, eps
        )

    B, T, _ = qkv.shape
    N = B * T
    device = qkv.device
    h_tot = n_heads + 2 * n_kv_heads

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

    block_n = 32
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
    if (
        (not HAS_TRITON)
        or (not qkv.is_cuda)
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

    B, T, _ = qkv.shape
    N = B * T
    device = qkv.device
    h_tot = n_heads + 2 * n_kv_heads

    if N == 0:
        return (
            torch.zeros_like(qkv) if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device),
            torch.zeros_like(q_weight) if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=device),
            torch.zeros_like(k_weight) if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=device),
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

    block_n = 32
    num_n_blocks = min(triton.cdiv(N, block_n), 64)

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
        num_warps=4,
    )

    dq_out = dqkv if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=device)
    dq_w = (
        dwq_part.sum(dim=0).to(dtype=q_weight.dtype)
        if needs_dqw
        else torch.empty((0,), dtype=q_weight.dtype, device=device)
    )
    dk_w = (
        dwk_part.sum(dim=0).to(dtype=k_weight.dtype)
        if needs_dkw
        else torch.empty((0,), dtype=k_weight.dtype, device=device)
    )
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
        torch.empty_like(qkv) if needs_dqkv else torch.empty((0,), dtype=qkv.dtype, device=qkv.device),
        torch.empty_like(q_weight) if needs_dqw else torch.empty((0,), dtype=q_weight.dtype, device=q_weight.device),
        torch.empty_like(k_weight) if needs_dkw else torch.empty((0,), dtype=k_weight.dtype, device=k_weight.device),
    )


def _qkv_setup_context(ctx, inputs, output):
    qkv, q_weight, k_weight, cos, sin, n_heads, n_kv_heads, head_dim, _ = inputs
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
    if (not HAS_TRITON) or (not gate_up.is_cuda):
        gate, up = gate_up.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(dtype=gate_up.dtype)

    orig_shape = gate_up.shape[:-1]
    d_ff = gate_up.shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    N = gu_2d.shape[0]
    out = torch.empty((N, d_ff), dtype=gate_up.dtype, device=gate_up.device)
    if N > 0:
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
    if (not HAS_TRITON) or (not gate_up.is_cuda):
        gate, up = gate_up.chunk(2, dim=-1)
        g = gate.float()
        u = up.float()
        dy_f = dy.float()
        sig = torch.sigmoid(g)
        d_up = dy_f * (g * sig)
        d_gate = dy_f * u * (sig * (1.0 + g * (1.0 - sig)))
        return torch.cat((d_gate, d_up), dim=-1).to(dtype=gate_up.dtype)

    orig_shape = gate_up.shape
    d_ff = orig_shape[-1] // 2
    gu_2d = gate_up.reshape(-1, 2 * d_ff).contiguous()
    dy_2d = dy.reshape(-1, d_ff).contiguous()
    N = gu_2d.shape[0]
    dgu = torch.empty_like(gu_2d)
    if N > 0:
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
    return torch.empty_like(gate_up)


def _swiglu_setup_context(ctx, inputs, output):
    (gate_up,) = inputs
    ctx.save_for_backward(gate_up)


def _swiglu_backward(ctx, dy):
    (gate_up,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return (None,)
    return (_fused_swiglu_bwd_op(dy, gate_up),)


_fused_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up on fused gate_up tensor (..., 2*d_ff) -> (..., d_ff)."""
    return _fused_swiglu_fwd_op(gate_up)
