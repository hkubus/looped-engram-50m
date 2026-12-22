"""Specialized fused Triton Linear-CE kernel for small D (e.g. D=64), huge V (248,320).

Design tailored for Blackwell (sm_120, 128 MiB L2 cache, 188 SMs):
  - Never materializes [N, V] logits in HBM (extra scratch memory < 2 MiB vs 31.3 GiB for
    CCE torch_compile).
  - Forward (N-parallel): keeps x_tile [BLOCK_N, D_PAD] in registers/SRAM and streams
    L2-resident W [BLOCK_V, D_PAD] (30.3 MiB for 248,320 x 64 bf16, fits 4x in L2) with
    base-2 online LSE (exp2/log2) and single-pass target logit gather.
  - Backward dX (N-parallel): zero atomics; recomputes probs from saved base-2 LSE,
    accumulates probs @ W in fp32 via tensor cores, subtracts W[t_n] once, scales in fp32.
  - Backward dW (V-parallel): zero atomics; keeps w_tile [BLOCK_V, D_PAD] in registers and
    streams L2-resident X [BLOCK_N, D_PAD] (4-8 MiB), followed by a single fp32 index_add_
    for the sparse target term -sum_{n: t_n == v} scale_n * x_n.
  - Zero CPU-GPU syncs (.item() / nonzero() / argsort()), all-ignored safe, fp16-underflow-safe
    via PROB_SCALE, and registered as a torch.library.custom_op for zero torch.compile graph breaks.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def has_triton_ce() -> bool:
    return HAS_TRITON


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


if HAS_TRITON:
    _FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=3),
    ]

    _DW_CONFIGS = [
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=3),
    ]

    @triton.autotune(configs=_FWD_DX_CONFIGS, key=["N_BUCKET", "V", "D_PAD"])
    @triton.jit
    def _linear_ce_fwd_kernel(
        X_ptr,
        W_ptr,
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
        N_BUCKET: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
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
        x_tile = tl.load(x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)

        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0)
            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            logits_2 = logits * LOG2E
            m_block = tl.max(logits_2, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(logits_2 - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        lse_2 = m_i + tl.log2(l_i)
        loss_i = tl.where(valid, lse_2 * LN2 - target_logit, 0.0)
        tl.store(LSE2_ptr + n_offs, lse_2, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(configs=_FWD_DX_CONFIGS, key=["N_BUCKET", "V", "D_PAD"])
    @triton.jit
    def _linear_ce_dx_kernel(
        X_ptr,
        W_ptr,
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
        N_BUCKET: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        scale = tl.load(SCALE_ptr)

        x_ptrs = (
            X_ptr
            + n_offs[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        x_tile = tl.load(x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=0.0)

        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            w_ptrs = (
                W_ptr
                + v_offs[:, None].to(tl.int64) * stride_wv
                + d_offs[None, :].to(tl.int64) * stride_wd
            )
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0)
            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            logits = tl.where(v_mask[None, :], logits, float("-inf"))
            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            probs_cast = (probs * PROB_SCALE).to(x_tile.dtype)
            if USE_IEEE:
                dx_acc = tl.dot(
                    probs_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                dx_acc = tl.dot(probs_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)

        dx_raw = dx_acc * (1.0 / PROB_SCALE) - w_target.to(tl.float32)
        dx_out = tl.where(valid[:, None], dx_raw * scale, 0.0)
        dx_ptrs = (
            DX_ptr
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        tl.store(
            dx_ptrs,
            dx_out.to(DX_ptr.dtype.element_ty),
            mask=n_mask[:, None] & d_mask[None, :],
        )

    @triton.autotune(configs=_DW_CONFIGS, key=["N_BUCKET", "V", "D_PAD"])
    @triton.jit
    def _linear_ce_dw_kernel(
        X_ptr,
        W_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DW_ptr,
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        ignore_index,
        N_BUCKET: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634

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
        w_tile = tl.load(w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0)

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)

        for n_start in range(0, N, BLOCK_N):
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N
            t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
            valid_n = n_mask & (t_tile != ignore_index)
            lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=0.0)

            x_ptrs = (
                X_ptr
                + n_offs[:, None].to(tl.int64) * stride_xn
                + d_offs[None, :].to(tl.int64) * stride_xd
            )
            x_tile = tl.load(x_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

            if USE_IEEE:
                logits = tl.dot(
                    w_tile, tl.trans(x_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(w_tile, tl.trans(x_tile), out_dtype=tl.float32)
            probs = tl.exp2(logits * LOG2E - lse_2[None, :])
            probs_m = tl.where(valid_n[None, :], probs, 0.0)
            probs_cast = (probs_m * PROB_SCALE).to(w_tile.dtype)
            if USE_IEEE:
                dw_acc = tl.dot(
                    probs_cast, x_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                dw_acc = tl.dot(probs_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)

        dw_out = dw_acc * (scale / PROB_SCALE)
        dw_ptrs = (
            DW_ptr
            + v_offs[:, None].to(tl.int64) * stride_dwv
            + d_offs[None, :].to(tl.int64) * stride_dwd
        )
        tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])


def _tiled_online_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton base-2 online-LSE forward algorithm."""
    N, _ = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return zero, torch.empty((0,), dtype=torch.float32, device=device), torch.ones((), dtype=torch.float32, device=device)

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    valid = targets != ignore_index
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    w_target = w_mm[safe_t]
    target_logit = (x_mm.float() * w_target.float()).sum(dim=-1)

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        x_tile = x_mm[n0:n1]
        m_i = torch.full((n1 - n0,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((n1 - n0,), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1]
            logits_2 = (x_tile @ w_tile.t()).float() * log2e
            m_block = logits_2.max(dim=-1).values
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.exp2(m_i - m_new)
            p = torch.exp2(logits_2 - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new
        lse_2[n0:n1] = m_i + torch.log2(l_i)

    loss_per_tok = torch.where(valid, lse_2 * ln2 - target_logit, torch.zeros_like(lse_2))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2, denom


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
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton decomposed zero-atomic backward algorithm."""
    N, D = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0:
        gx = torch.zeros_like(x) if needs_dx else torch.empty((0,), dtype=x.dtype, device=device)
        gw = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        return gx, gw

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

    log2e = 1.4426950408889634
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0

    valid = targets != ignore_index
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    scale = grad_output.float() / denom

    if needs_dx:
        dx = torch.empty_like(x)
        w_target = w_mm[safe_t].float()
        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            x_tile = x_mm[n0:n1]
            lse_tile = lse_2[n0:n1]
            dx_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            for v0 in range(0, V, block_v):
                v1 = min(v0 + block_v, V)
                w_tile = w_mm[v0:v1]
                logits = (x_tile @ w_tile.t()).float()
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(-1))
                probs_cast = (probs * prob_scale).to(mm_dtype)
                dx_acc = dx_acc + (probs_cast @ w_tile).float()
            dx_raw = dx_acc * (1.0 / prob_scale) - w_target[n0:n1]
            dx_out = torch.where(valid[n0:n1].unsqueeze(-1), dx_raw * scale, torch.zeros_like(dx_raw))
            dx[n0:n1] = dx_out.to(x.dtype)
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw:
        dw_fp32 = torch.zeros((V, D), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1]
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device)
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                x_tile = x_mm[n0:n1]
                lse_tile = lse_2[n0:n1]
                valid_n = valid[n0:n1]
                logits = (w_tile @ x_tile.t()).float()
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(0))
                probs_m = torch.where(valid_n.unsqueeze(0), probs, torch.zeros_like(probs))
                probs_cast = (probs_m * prob_scale).to(mm_dtype)
                dw_acc = dw_acc + (probs_cast @ x_tile).float()
            dw_fp32[v0:v1] = dw_acc * (scale / prob_scale)

        neg_scale = -(scale * valid.to(torch.float32))
        dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
        dw = dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)

    return dx, dw


@torch.library.custom_op("looped_engram::triton_linear_ce_fwd", mutates_args=())
def _triton_linear_ce_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (not HAS_TRITON) or (not x.is_cuda):
        return _tiled_online_fwd_impl(x, weight, targets, ignore_index)

    N, D = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return zero, torch.empty((0,), dtype=torch.float32, device=device), torch.ones((), dtype=torch.float32, device=device)

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    t_c = targets.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss_per_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _linear_ce_fwd_kernel[grid](
        x_mm,
        w_mm,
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
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        USE_IEEE=use_ieee,
    )

    denom = (t_c != ignore_index).sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2, denom


@_triton_linear_ce_fwd_op.register_fake
def _triton_linear_ce_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    if (not HAS_TRITON) or (not x.is_cuda):
        return _tiled_online_bwd_impl(
            grad_output, x, weight, targets, lse_2, denom, ignore_index, needs_dx, needs_dw
        )

    N, D = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0:
        gx = torch.zeros_like(x) if needs_dx else torch.empty((0,), dtype=x.dtype, device=device)
        gw = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        return gx, gw

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    t_c = targets.contiguous()
    lse_c = lse_2.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0

    # Keep scale on GPU as a 1-element fp32 tensor (zero CPU-GPU sync).
    scale_buf = (grad_output.float() / denom).reshape(1).contiguous()

    if needs_dx:
        dx = torch.empty_like(x).contiguous()
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _linear_ce_dx_kernel[grid_n](
            x_mm,
            w_mm,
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
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
        )
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw:
        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device)
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _linear_ce_dw_kernel[grid_v](
            x_mm,
            w_mm,
            t_c,
            lse_c,
            scale_buf,
            dw_fp32,
            N,
            V,
            D,
            x_mm.stride(0),
            x_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            ignore_index,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
        )
        valid_mask = t_c != ignore_index
        safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
        neg_scale = -(scale_buf[0] * valid_mask.to(torch.float32))
        dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
        dw = dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)

    return dx, dw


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x) if needs_dx else torch.empty((0,), dtype=x.dtype, device=x.device)
    dw = torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=weight.device)
    return dx, dw


def _setup_context(ctx, inputs, output):
    x, weight, targets, ignore_index = inputs
    _, lse_2, denom = output
    ctx.save_for_backward(x, weight, targets, lse_2, denom)
    ctx.ignore_index = ignore_index


def _backward(ctx, grad_loss, grad_lse, grad_denom):
    x, weight, targets, lse_2, denom = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    dx, dw = _triton_linear_ce_bwd_op(
        grad_loss,
        x,
        weight,
        targets,
        lse_2,
        denom,
        ctx.ignore_index,
        needs_dx,
        needs_dw,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        None,
        None,
    )


_triton_linear_ce_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def triton_linear_cross_entropy(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Fused Triton (on CUDA) / tiled online-softmax (on CPU) Linear Cross-Entropy.

    Specialized for small embedding dim D <= 256 (especially D=64) and huge vocab V.
    Traces cleanly through torch.compile with zero graph breaks.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)
    loss, _, _ = _triton_linear_ce_fwd_op(x, weight, t, int(ignore_index))
    return loss
