"""Row-Sparse Triton AdamW (with exact PyTorch CPU/fallback) for large Engram tables.

Designed for 100M+ sparse embedding tables (`weight_decay=0.0`) where only ~1.6-8% of
rows receive non-zero gradients per step:
  - Tracks a per-row step counter `row_step[row_id]` so dormant rows are never touched
    (eliminating 2.8 GB/step dense read/write and 1.5-2.4x stale-row bias-correction shock).
  - Mathematically identical to dense `torch.optim.AdamW(weight_decay=0.0)` on active rows
    across consecutive steps.
  - Supports both dense 2D gradients (extracting active rows with non-zero grad) and
    PyTorch sparse COO gradients.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim import Optimizer

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def has_triton_sparse_adamw() -> bool:
    return HAS_TRITON


if HAS_TRITON:

    @triton.jit
    def _row_sparse_adamw_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        V_ptr,
        STEP_ptr,
        ROW_IDS_ptr,
        num_active,
        D,
        stride_p,
        stride_g,
        stride_m,
        stride_v,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        G_INDEXED_BY_ROW_ID: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= num_active:
            return

        row_id = tl.load(ROW_IDS_ptr + pid).to(tl.int64)
        g_row = row_id if G_INDEXED_BY_ROW_ID else pid.to(tl.int64)

        # Skip explicit zero-grad rows in registers (eliminates host sync nz.all()).
        has_nz = tl.zeros([], dtype=tl.int32)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            g_chk = tl.load(G_ptr + g_row * stride_g + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            has_nz = has_nz | tl.sum((g_chk != 0.0).to(tl.int32), axis=0)
        if has_nz == 0:
            return

        step = tl.load(STEP_ptr + row_id).to(tl.int64) + 1
        tl.store(STEP_ptr + row_id, step)

        step_f = step.to(tl.float32)
        # Compute beta1^step and beta2^step in fp32 via exp2(step * log2(beta)).
        log2_b1 = tl.log2(beta1)
        log2_b2 = tl.log2(beta2)
        bc1 = 1.0 - tl.exp2(step_f * log2_b1)
        bc2 = 1.0 - tl.exp2(step_f * log2_b2)
        step_size = lr / bc1
        inv_sqrt_bc2 = tl.rsqrt(bc2)

        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D

            p_ptrs = P_ptr + row_id * stride_p + d_offs
            g_ptrs = G_ptr + g_row * stride_g + d_offs
            m_ptrs = M_ptr + row_id * stride_m + d_offs
            v_ptrs = V_ptr + row_id * stride_v + d_offs

            p = tl.load(p_ptrs, mask=d_mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptrs, mask=d_mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptrs, mask=d_mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=d_mask, other=0.0).to(tl.float32)

            if weight_decay != 0.0:
                p = p * (1.0 - lr * weight_decay)

            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
            p = p - step_size * (m / denom)

            tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=d_mask)
            tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=d_mask)
            tl.store(v_ptrs, v.to(V_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _row_sparse_adamw_dense_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        V_ptr,
        STEP_ptr,
        num_rows,
        D,
        stride_p,
        stride_g,
        stride_m,
        stride_v,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-sync dense-grad row-sparse AdamW: skips dormant rows without .nonzero()."""
        row_id = tl.program_id(0).to(tl.int64)
        if row_id >= num_rows:
            return

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        g = tl.load(G_ptr + row_id * stride_g + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if tl.sum((g != 0.0).to(tl.int32), axis=0) == 0:
            return

        step = tl.load(STEP_ptr + row_id).to(tl.int64) + 1
        tl.store(STEP_ptr + row_id, step)

        step_f = step.to(tl.float32)
        bc1 = 1.0 - tl.exp2(step_f * tl.log2(beta1))
        bc2 = 1.0 - tl.exp2(step_f * tl.log2(beta2))
        step_size = lr / bc1
        inv_sqrt_bc2 = tl.rsqrt(bc2)

        p_ptrs = P_ptr + row_id * stride_p + d_offs
        m_ptrs = M_ptr + row_id * stride_m + d_offs
        v_ptrs = V_ptr + row_id * stride_v + d_offs

        p = tl.load(p_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=d_mask, other=0.0).to(tl.float32)

        if weight_decay != 0.0:
            p = p * (1.0 - lr * weight_decay)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p = p - step_size * (m / denom)

        tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=d_mask)
        tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=d_mask)
        tl.store(v_ptrs, v.to(V_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _row_sparse_lazy_lion_dense_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        CLIP_COEF_ptr,
        num_rows,
        D,
        stride_p,
        stride_g,
        stride_m,
        lr,
        beta1,
        beta2,
        weight_decay,
        HAS_CLIP_COEF: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-sync dense-grad row-sparse Lazy Lion: skips dormant rows in registers.

        Mirrors `row_sparse_lazy_lion_step_param` (optim.py): tracks a single BF16
        momentum buffer `m`, updates `p` only on rows with any non-zero grad element,
        and leaves dormant rows bit-exact. `clip_coef` (when provided) is a 0-d GPU
        scalar tensor read directly from the pointer (no host sync).
        """
        row_id = tl.program_id(0).to(tl.int64)
        if row_id >= num_rows:
            return

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        g = tl.load(G_ptr + row_id * stride_g + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        if tl.sum((g != 0.0).to(tl.int32), axis=0) == 0:
            return

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0
        eff_lr = lr * clip_coef

        p_ptrs = P_ptr + row_id * stride_p + d_offs
        m_ptrs = M_ptr + row_id * stride_m + d_offs

        p = tl.load(p_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptrs, mask=d_mask, other=0.0).to(tl.float32)

        # c_t = beta1 * m + (1 - beta1) * g ; update direction = sign(c_t)
        c_t = beta1 * m + (1.0 - beta1) * g
        upd = tl.where(c_t > 0.0, 1.0, tl.where(c_t < 0.0, -1.0, 0.0))
        if weight_decay != 0.0:
            upd = upd + weight_decay * p
        p = p - eff_lr * upd
        # m = beta2 * m + (1 - beta2) * g  (only on active rows)
        m = beta2 * m + (1.0 - beta2) * g

        tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=d_mask)
        tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=d_mask)


def _row_sparse_adamw_pytorch(
    param: torch.Tensor,
    active_rows: torch.Tensor,
    active_grads: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    row_step: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """Exact PyTorch fallback updating only `active_rows` with per-row step counters."""
    if active_rows.numel() == 0:
        return

    steps = row_step.index_select(0, active_rows) + 1
    row_step.index_copy_(0, active_rows, steps)

    steps_f = steps.to(dtype=torch.float32).unsqueeze(-1)
    bc1 = 1.0 - (beta1 ** steps_f)
    bc2 = 1.0 - (beta2 ** steps_f)
    step_size = lr / bc1
    sqrt_bc2 = torch.sqrt(bc2)

    p_rows = param.data.index_select(0, active_rows).float()
    g_rows = active_grads.float()
    m_rows = exp_avg.index_select(0, active_rows).float()
    v_rows = exp_avg_sq.index_select(0, active_rows).float()

    if weight_decay != 0.0:
        p_rows = p_rows * (1.0 - lr * weight_decay)

    m_rows = beta1 * m_rows + (1.0 - beta1) * g_rows
    v_rows = beta2 * v_rows + (1.0 - beta2) * (g_rows * g_rows)
    denom = (torch.sqrt(v_rows) / sqrt_bc2) + eps
    p_rows = p_rows - step_size * (m_rows / denom)

    param.data.index_copy_(0, active_rows, p_rows.to(dtype=param.dtype))
    exp_avg.index_copy_(0, active_rows, m_rows.to(dtype=exp_avg.dtype))
    exp_avg_sq.index_copy_(0, active_rows, v_rows.to(dtype=exp_avg_sq.dtype))


def _triton_num_warps(block_d: int) -> int:
    return 2 if block_d <= 32 else (4 if block_d <= 64 else 8)


def row_sparse_adamw_step_param(
    p: torch.Tensor,
    state: dict,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """Perform a single row-sparse AdamW update on a 2D embedding parameter in-place.

    Supports both dense 2D gradients and PyTorch sparse COO gradients, updating only
    rows with non-zero gradients and maintaining per-row step counters in `state["row_step"]`.
    """
    grad = p.grad
    if grad is None:
        return
    if p.ndim != 2:
        raise ValueError(
            f"RowSparseAdamW expects 2D row-embedding parameters, got shape {tuple(p.shape)}"
        )

    if len(state) == 0:
        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        state["row_step"] = torch.zeros(
            (p.shape[0],), dtype=torch.int64, device=p.device
        )
    elif "row_step" not in state:
        s_val = state.pop("step", 0)
        init_step = int(s_val.item()) if isinstance(s_val, torch.Tensor) else int(s_val)
        state["row_step"] = torch.full(
            (p.shape[0],), init_step, dtype=torch.int64, device=p.device
        )

    exp_avg: torch.Tensor = state["exp_avg"]
    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
    row_step: torch.Tensor = state["row_step"]

    use_triton = HAS_TRITON and p.is_cuda and grad.is_cuda
    if (not grad.is_sparse) and use_triton and p.shape[1] <= 128:
        # Zero-sync GPU fast path for dense Engram gradients (no .nonzero() host sync).
        D = p.shape[1]
        block_d = max(16, 1 << (D - 1).bit_length())
        g_arg = grad.contiguous()
        num_rows = p.shape[0]
        _row_sparse_adamw_dense_kernel[(num_rows,)](
            p.data,
            g_arg,
            exp_avg,
            exp_avg_sq,
            row_step,
            num_rows,
            D,
            p.data.stride(0),
            g_arg.stride(0),
            exp_avg.stride(0),
            exp_avg_sq.stride(0),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            BLOCK_D=block_d,
            num_warps=_triton_num_warps(block_d),
        )
        return

    if grad.is_sparse:
        g_coal = grad.coalesce()
        active_rows = g_coal.indices()[0].to(dtype=torch.int64).contiguous()
        active_grads = g_coal.values().contiguous()
        g_indexed_by_row_id = False
        # Only filter explicit zero rows on CPU/PyTorch fallback; Triton skips them in registers.
        if (not use_triton) and active_rows.numel() > 0:
            nz = (active_grads != 0).any(dim=-1)
            if not bool(nz.all()):
                active_rows = active_rows[nz].contiguous()
                active_grads = active_grads[nz].contiguous()
    else:
        active_rows = (grad != 0).any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        if active_rows.numel() == 0:
            return
        active_rows = active_rows.to(dtype=torch.int64).contiguous()
        active_grads = grad
        g_indexed_by_row_id = True

    num_active = int(active_rows.numel())
    if num_active == 0:
        return

    if use_triton:
        D = p.shape[1]
        block_d = min(128, max(16, 1 << (D - 1).bit_length()))
        g_arg = active_grads.contiguous()
        _row_sparse_adamw_kernel[(num_active,)](
            p.data,
            g_arg,
            exp_avg,
            exp_avg_sq,
            row_step,
            active_rows,
            num_active,
            D,
            p.data.stride(0),
            g_arg.stride(0),
            exp_avg.stride(0),
            exp_avg_sq.stride(0),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            G_INDEXED_BY_ROW_ID=g_indexed_by_row_id,
            BLOCK_D=block_d,
            num_warps=_triton_num_warps(block_d),
        )
    else:
        g_sel = (
            active_grads.index_select(0, active_rows)
            if g_indexed_by_row_id
            else active_grads
        )
        _row_sparse_adamw_pytorch(
            p,
            active_rows,
            g_sel,
            exp_avg,
            exp_avg_sq,
            row_step,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
        )


def row_sparse_lazy_lion_step_param(
    p: torch.Tensor,
    state: dict,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.99,
    weight_decay: float = 0.0,
    clip_coef: Optional[torch.Tensor] = None,
) -> None:
    """Zero-sync BF16 row-sparse Lazy Lion step on a 2D embedding parameter in-place.

    Mathematically identical to `optim.row_sparse_lazy_lion_step_param`: tracks a single
    BF16 momentum buffer `m` in `state["exp_avg"]`, updates `p` only on rows with any
    non-zero grad element (dormant rows stay bit-exact), and applies
    `p -= lr * clip_coef * (sign(beta1*m + (1-beta1)*g) + weight_decay * p)` on active rows.

    On CUDA with Triton available and dense 2D grads, dispatches to
    `_row_sparse_lazy_lion_dense_kernel` (32-row-per-CTA style, zero host syncs, zero
    intermediate [V, D] temporaries). Falls back to the exact eager PyTorch path
    otherwise (CPU, no Triton, sparse grads, or non-2D params).
    """
    grad = p.grad
    if grad is None:
        return
    if p.ndim != 2:
        raise ValueError(
            f"Row-sparse Lazy Lion expects 2D row-embedding parameters, got shape {tuple(p.shape)}"
        )

    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
    m_bf16: torch.Tensor = state["exp_avg"]

    use_triton = (
        HAS_TRITON
        and p.is_cuda
        and grad.is_cuda
        and not grad.is_sparse
        and grad.device == p.device
        and m_bf16.device == p.device
    )
    if use_triton:
        D = p.shape[1]
        block_d = max(16, 1 << (D - 1).bit_length())
        g_arg = grad.contiguous()
        num_rows = p.shape[0]
        has_clip = clip_coef is not None
        clip_arg = (
            clip_coef.detach().to(dtype=torch.float32, device=p.device).contiguous()
            if has_clip
            else p.data  # dummy pointer, unused when HAS_CLIP_COEF=False
        )
        _row_sparse_lazy_lion_dense_kernel[(num_rows,)](
            p.data,
            g_arg,
            m_bf16,
            clip_arg,
            num_rows,
            D,
            p.data.stride(0),
            g_arg.stride(0),
            m_bf16.stride(0),
            lr,
            beta1,
            beta2,
            weight_decay,
            HAS_CLIP_COEF=has_clip,
            BLOCK_D=block_d,
            num_warps=_triton_num_warps(block_d),
        )
        return

    # Exact eager PyTorch fallback (CPU / no Triton / sparse grads).
    g = grad
    if g.is_sparse:
        g = g.coalesce().to_dense()
    active = g.ne(0).any(dim=-1, keepdim=True)
    m_f = m_bf16.float()
    g_f = g.float()
    c_t = m_f.mul(beta1).add(g_f, alpha=1.0 - beta1)
    upd = c_t.sign()
    if weight_decay != 0.0:
        upd = upd + weight_decay * p.float()
    eff_lr = lr
    if clip_coef is not None:
        eff_lr = lr * float(clip_coef.detach().float().item())
    new_p = torch.where(active, p.float() - eff_lr * upd, p.float())
    new_m = torch.where(active, m_f.mul(beta2).add(g_f, alpha=1.0 - beta2), m_f)
    p.copy_(new_p.to(dtype=p.dtype))
    m_bf16.copy_(new_m.to(dtype=torch.bfloat16))


class RowSparseAdamW(Optimizer):
    """Row-sparse AdamW optimizer with per-row step counters and Triton CUDA acceleration.

    Updates ONLY unique rows with non-zero gradients. For `weight_decay=0.0`, updates on
    active rows match dense `torch.optim.AdamW` to floating-point precision when updated
    across consecutive steps, while leaving inactive rows untouched (zero HBM traffic and
    zero stale-row bias-correction shock).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                row_sparse_adamw_step_param(
                    p,
                    self.state[p],
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=wd,
                )

        return loss
