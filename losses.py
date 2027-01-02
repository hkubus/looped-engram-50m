"""Memory-efficient chunked linear cross-entropy and top-K KD losses.

Avoids materializing full [B*T, vocab_size] logits tensors during training
(critical for Qwen 3.6's 248,320 vocabulary and multi-exit looped models).
Optionally dispatches to liger_kernel's fused linear cross-entropy on CUDA.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy as _liger_flce
except Exception:
    _liger_flce = None

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_ce
except Exception:
    _cce_linear_ce = None

from triton_ce import (
    fused_linear_logprob,
    has_triton_ce,
    triton_dual_linear_cross_entropy,
    triton_linear_cross_entropy,
    triton_quad_rbf_multi_cross_entropy,
)
from triton_kd import (
    _TritonTopKKDFunction,
    compute_topk_kd_stats,
    has_triton_kd,
    should_use_triton_kd,
)


def has_liger_kernel() -> bool:
    return _liger_flce is not None


def has_cut_cross_entropy() -> bool:
    return _cce_linear_ce is not None


def _should_use_triton_ce(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Use specialized Blackwell D<=256 fused Triton Linear-CE on CUDA when Triton is installed."""
    return (
        has_triton_ce()
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and weight.ndim == 2
        and x.shape[-1] == weight.shape[1]
        and weight.shape[1] <= 256
    )


def _matmul_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    """Select native matmul dtype (bf16/fp16 tensor cores when active, else fp32)."""
    if x.dtype == torch.bfloat16 or weight.dtype == torch.bfloat16:
        return torch.bfloat16
    if x.dtype == torch.float16 or weight.dtype == torch.float16:
        return torch.float16
    return torch.float32


class _ZeroGradBridge(torch.autograd.Function):
    """Differentiable zero tensor of arbitrary shape connected to input tensors (no NaN*0 leak)."""

    @staticmethod
    def forward(ctx, out_shape: tuple[int, ...], device: torch.device, *tensors):
        ctx.meta = [
            (t.shape, t.dtype, t.device) if isinstance(t, torch.Tensor) else None
            for t in tensors
        ]
        return torch.zeros(out_shape, dtype=torch.float32, device=device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grads: list[Optional[torch.Tensor]] = [None, None]
        for idx, meta in enumerate(ctx.meta):
            if meta is not None and ctx.needs_input_grad[idx + 2]:
                shape, dtype, dev = meta
                grads.append(torch.zeros(shape, dtype=dtype, device=dev))
            else:
                grads.append(None)
        return tuple(grads)


def _zero_grad_loss(
    out_shape: tuple[int, ...],
    device: torch.device,
    *tensors: Optional[torch.Tensor],
) -> torch.Tensor:
    valid = [t for t in tensors if isinstance(t, torch.Tensor)]
    if any(t.requires_grad for t in valid):
        return _ZeroGradBridge.apply(out_shape, device, *valid)
    return torch.zeros(out_shape, dtype=torch.float32, device=device)


class _ZeroLossFunction(torch.autograd.Function):
    """Differentiable zero scalar loss with guaranteed-zero gradients (no 0.0 * NaN leak)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        return torch.zeros((), dtype=torch.float32, device=x.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_x = (
            torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_w = (
            torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.w_device)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_x, grad_w


class _ChunkedLinearCEFunction(torch.autograd.Function):
    """Exact chunked linear projection + cross-entropy (with optional z-loss) with O(chunk_size * V) memory."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        bias: Optional[torch.Tensor] = None,
        z_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        # x: (N, D), weight: (V, D), targets: (N,), optional bias: (V,)
        N = x.shape[0]
        V = weight.shape[0]
        device = x.device
        z_w = float(z_loss_weight)
        if N == 0 or V == 0:
            denom = torch.ones((), dtype=torch.float32, device=device)
            ctx.save_for_backward(x, weight, targets, denom, bias)
            ctx.chunk_size = max(1, int(chunk_size))
            ctx.ignore_index = int(ignore_index)
            ctx.z_loss_weight = z_w
            return torch.zeros((), dtype=torch.float32, device=device)

        cs = max(1, int(chunk_size))
        mm_dtype = _matmul_dtype(x, weight)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            V = weight.shape[0]
            for start in range(0, N, cs):
                end = min(start + cs, N)
                x_c = x[start:end]
                t_c = targets[start:end]
                valid_c = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                t_safe = t_c.masked_fill(~valid_c, ignore_index)
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm, b_mm).float()
                loss_c = F.cross_entropy(
                    logits_c, t_safe, ignore_index=ignore_index, reduction="sum"
                )
                if z_w != 0.0:
                    mask = valid_c.to(dtype=torch.float32)
                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    loss_c = loss_c + (z_w * (lse_c * lse_c) * mask).sum()
                del logits_c
                total_loss = total_loss + loss_c

            valid_count = (
                ((targets != ignore_index) & (targets >= 0) & (targets < V))
                .sum()
                .to(dtype=torch.float32)
            )
            denom = valid_count.clamp(min=1.0)

        ctx.save_for_backward(x, weight, targets, denom, bias)
        ctx.chunk_size = cs
        ctx.ignore_index = int(ignore_index)
        ctx.z_loss_weight = z_w

        return total_loss / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, targets, denom, bias = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        z_w = float(ctx.z_loss_weight)

        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_b_acc = (
            torch.zeros(bias.shape, dtype=torch.float32, device=bias.device)
            if (bias is not None and len(ctx.needs_input_grad) > 5 and ctx.needs_input_grad[5])
            else None
        )
        N = x.shape[0]
        V = weight.shape[0]
        if N == 0 or V == 0 or (grad_x is None and grad_w_acc is None and grad_b_acc is None):
            grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
            grad_b = grad_b_acc.to(bias.dtype) if (grad_b_acc is not None and bias is not None) else None
            grads = (grad_x, grad_w, None, None, None, grad_b, None)
            return grads[: len(ctx.needs_input_grad)]

        mm_dtype = _matmul_dtype(x, weight)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            scale = grad_output.float() / denom

            V = weight.shape[0]
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                t_c = targets[start:end]
                mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                safe_t = t_c.masked_fill(~mask, 0)
                mask_f = mask.to(dtype=torch.float32).unsqueeze(-1)

                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm, b_mm).float()
                if z_w != 0.0:
                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    probs_c = torch.exp(logits_c - lse_c.unsqueeze(-1))
                    del logits_c
                    # d(z_w * lse^2)/dz_v = 2 * z_w * lse * p_v -> scales dense probs only, -onehot unscaled.
                    probs_c.mul_((1.0 + 2.0 * z_w * lse_c).unsqueeze(-1))
                else:
                    probs_c = F.softmax(logits_c, dim=-1)
                    del logits_c

                # dL/dlogits = (probs * z_factor - one_hot(target)) * mask; defer `scale` to fp32
                # after the low-precision matmul so fp16 does not underflow when denom is large.
                probs_c.scatter_add_(1, safe_t.unsqueeze(1), -mask_f)
                probs_c.mul_(mask_f)

                if grad_b_acc is not None:
                    grad_b_acc.add_(probs_c.sum(dim=0))
                probs_mm = probs_c if probs_c.dtype == mm_dtype else probs_c.to(mm_dtype)
                if grad_x is not None:
                    grad_x[start:end] = ((probs_mm @ w_mm).float() * scale).to(x.dtype)
                if grad_w_acc is not None:
                    if mm_dtype == torch.float32:
                        grad_w_acc.addmm_(probs_mm.t(), x_mm)
                    else:
                        grad_w_acc.add_((probs_mm.t() @ x_mm).float())

            if grad_w_acc is not None:
                grad_w_acc.mul_(scale)
            if grad_b_acc is not None:
                grad_b_acc.mul_(scale)

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        grad_b = grad_b_acc.to(bias.dtype) if (grad_b_acc is not None and bias is not None) else None
        grads = (grad_x, grad_w, None, None, None, grad_b, None)
        return grads[: len(ctx.needs_input_grad)]


def quad_rbf_weight_h2(weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Hermite-2 quad weight `w_h2 = w^2 - mean_dim0(w^2)` cast to `out_dtype`.

    Shared by the reference logits path, the chunked autograd function, and the Triton
    kernels so all three compute the identical Signed Hermite-2 Quad-RBF term
    `z_v += c_det * <q, w_v^2 - mean(w^2)>`.
    """
    w_f = weight.float()
    w_sq = w_f * w_f
    return (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=out_dtype)


class _ChunkedQuadRBFCEFunction(torch.autograd.Function):
    """Exact chunked Signed Hermite-2 Quad-RBF + cross-entropy with O(chunk_size * V) memory.

    Logits per token: `z_v = <h, w_v> + b_v + c_det * <q, w2_v>` where
    `w2_v = w_v^2 - mean_u(w_u^2)` (Hermite-2 head reusing the tied vocab weight).

    Forward streams chunks of `chunk_size` tokens and keeps only fp32 `[N]` LSE + the
    per-chunk loss; backward recomputes each chunk's logits from the saved inputs
    (chunked-with-recompute), so peak activation memory scales with `chunk_size * V`
    instead of `N * V`. Works on CPU and CUDA, with or without Triton, and stays
    compatible with torch.compile (plain tensor ops inside a custom autograd.Function).
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        q: torch.Tensor,
        weight: torch.Tensor,
        weight_h2: torch.Tensor,
        c_det: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        bias: Optional[torch.Tensor] = None,
        z_loss_weight: float = 0.0,
        h2_from_weight: bool = True,
    ) -> torch.Tensor:
        # h, q: (N, D); weight, weight_h2: (V, D); c_det: scalar; targets: (N,)
        N = h.shape[0]
        V = weight.shape[0]
        device = h.device
        z_w = float(z_loss_weight)
        cs = max(1, int(chunk_size))
        if N == 0 or V == 0:
            denom = torch.ones((), dtype=torch.float32, device=device)
            ctx.save_for_backward(h, q, weight, weight_h2, c_det, targets, denom, bias)
            ctx.chunk_size = cs
            ctx.ignore_index = int(ignore_index)
            ctx.z_loss_weight = z_w
            ctx.h2_from_weight = bool(h2_from_weight)
            return torch.zeros((), dtype=torch.float32, device=device)

        mm_dtype = _matmul_dtype(h, weight)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            c_f = c_det.float()
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            V = weight.shape[0]
            for start in range(0, N, cs):
                end = min(start + cs, N)
                t_c = targets[start:end]
                valid_c = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                # No host sync: fully-ignored chunks contribute exactly zero through the
                # masked ops below (cross_entropy with ignore_index sums only valid rows,
                # and the z-loss term is masked by valid_c), so the old
                # `if not bool(valid_c.any()): continue` device->host sync is removed.
                t_safe = t_c.masked_fill(~valid_c, ignore_index)
                h_mm = h[start:end] if h.dtype == mm_dtype else h[start:end].to(mm_dtype)
                q_mm = q[start:end] if q.dtype == mm_dtype else q[start:end].to(mm_dtype)
                logits_c = (
                    F.linear(h_mm, w_mm, b_mm).float()
                    + c_f * F.linear(q_mm, w2_mm).float()
                )
                loss_c = F.cross_entropy(
                    logits_c, t_safe, ignore_index=ignore_index, reduction="sum"
                )
                if z_w != 0.0:
                    mask = valid_c.to(dtype=torch.float32)
                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    loss_c = loss_c + (z_w * (lse_c * lse_c) * mask).sum()
                del logits_c
                total_loss = total_loss + loss_c

            valid_count = (
                ((targets != ignore_index) & (targets >= 0) & (targets < V))
                .sum()
                .to(dtype=torch.float32)
            )
            denom = valid_count.clamp(min=1.0)

        ctx.save_for_backward(h, q, weight, weight_h2, c_det, targets, denom, bias)
        ctx.chunk_size = cs
        ctx.ignore_index = int(ignore_index)
        ctx.z_loss_weight = z_w
        ctx.h2_from_weight = bool(h2_from_weight)
        return total_loss / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h, q, weight, weight_h2, c_det, targets, denom, bias = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        z_w = float(ctx.z_loss_weight)

        needs_dh = bool(ctx.needs_input_grad[0])
        needs_dq = bool(ctx.needs_input_grad[1])
        needs_dw = bool(ctx.needs_input_grad[2])
        needs_dw2 = bool(ctx.needs_input_grad[3])
        needs_dc = bool(ctx.needs_input_grad[4])
        needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 8) and bool(ctx.needs_input_grad[8])
        h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
        # When weight_h2 was passed detached (cached buffer), needs_dw2=False and the
        # outer autograd graph cannot apply the chain rule through w2 = f(w). In that
        # case we compute dL/dw2 internally and apply the chain rule manually.
        # When weight_h2 requires grad (computed differentiably outside), the outer
        # graph handles the chain rule via the returned grad_w2, so we must NOT
        # apply it manually here (would double-count).
        need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2

        grad_h = torch.zeros_like(h) if needs_dh else None
        grad_q = torch.zeros_like(q) if needs_dq else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if needs_dw else None
        )
        grad_w2_acc = (
            torch.zeros(weight_h2.shape, dtype=torch.float32, device=weight_h2.device)
            if (needs_dw2 or need_w2_for_chain)
            else None
        )
        grad_c_acc = (
            torch.zeros((), dtype=torch.float32, device=c_det.device) if needs_dc else None
        )
        grad_b_acc = (
            torch.zeros(bias.shape, dtype=torch.float32, device=bias.device) if needs_db else None
        )

        N = h.shape[0]
        V = weight.shape[0]
        if N == 0 or V == 0 or not any(
            g is not None
            for g in (grad_h, grad_q, grad_w_acc, grad_w2_acc, grad_c_acc, grad_b_acc)
        ):
            return _quad_ce_grads(
                grad_h, grad_q, grad_w_acc, grad_w2_acc, grad_c_acc, grad_b_acc,
                h, q, weight, weight_h2, c_det, bias, ctx.needs_input_grad,
            )

        mm_dtype = _matmul_dtype(h, weight)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            c_f = c_det.float()
            scale = grad_output.float() / denom

            V = weight.shape[0]
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                t_c = targets[start:end]
                mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                # No host sync: fully-ignored chunks produce zero gradients through the
                # mask_f multiplication below, so the old `if not bool(mask.any()): continue`
                # device->host sync is removed.
                safe_t = t_c.masked_fill(~mask, 0)
                mask_f = mask.to(dtype=torch.float32).unsqueeze(-1)

                h_c = h[start:end]
                q_c = q[start:end]
                h_mm = h_c if h_c.dtype == mm_dtype else h_c.to(mm_dtype)
                q_mm = q_c if q_c.dtype == mm_dtype else q_c.to(mm_dtype)
                logits_c = (
                    F.linear(h_mm, w_mm, b_mm).float()
                    + c_f * F.linear(q_mm, w2_mm).float()
                )
                if z_w != 0.0:
                    lse_c = torch.logsumexp(logits_c, dim=-1)
                    probs_c = torch.exp(logits_c - lse_c.unsqueeze(-1))
                    del logits_c
                    # d(z_w * lse^2)/dz_v = 2 * z_w * lse * p_v
                    probs_c.mul_((1.0 + 2.0 * z_w * lse_c).unsqueeze(-1))
                else:
                    probs_c = F.softmax(logits_c, dim=-1)
                    del logits_c

                # dL/dlogits = (probs * z_factor - one_hot(target)) * mask
                probs_c.scatter_add_(1, safe_t.unsqueeze(1), -mask_f)
                probs_c.mul_(mask_f)

                if grad_b_acc is not None:
                    grad_b_acc.add_(probs_c.sum(dim=0))
                if grad_c_acc is not None:
                    # dL/dc_det = sum_n <dL/dz_n, <q_n, w2_v>> = sum over chunk of
                    # (probs_c @ w2_mm) * q_c summed elementwise.
                    grad_c_acc.add_(((probs_c @ w2_mm.float()) * q_c.float()).sum())

                probs_mm = probs_c if probs_c.dtype == mm_dtype else probs_c.to(mm_dtype)
                if grad_h is not None:
                    grad_h[start:end] = ((probs_mm @ w_mm).float() * scale).to(h.dtype)
                if grad_q is not None:
                    grad_q[start:end] = (
                        (c_f * (probs_mm @ w2_mm)).float() * scale
                    ).to(q.dtype)
                if grad_w_acc is not None:
                    if mm_dtype == torch.float32:
                        grad_w_acc.addmm_(probs_mm.t(), h_mm)
                    else:
                        grad_w_acc.add_((probs_mm.t() @ h_mm).float())
                if grad_w2_acc is not None:
                    weighted = probs_c * c_f
                    weighted_mm = (
                        weighted if weighted.dtype == mm_dtype else weighted.to(mm_dtype)
                    )
                    if mm_dtype == torch.float32:
                        grad_w2_acc.addmm_(weighted_mm.t(), q_mm)
                    else:
                        grad_w2_acc.add_((weighted_mm.t() @ q_mm).float())

            if grad_w_acc is not None:
                grad_w_acc.mul_(scale)
            if grad_w2_acc is not None:
                grad_w2_acc.mul_(scale)
            if grad_c_acc is not None:
                grad_c_acc.mul_(scale)
            if grad_b_acc is not None:
                grad_b_acc.mul_(scale)

        # Chain rule through `weight_h2 = w^2 - mean_dim0(w^2)`:
        #   dL/dw[u,d] += 2*w[u,d]*g_w2[u,d] - (2*w[u,d]/V) * sum_v g_w2[v,d]
        # Only applied when weight_h2 was passed DETACHED (need_w2_for_chain=True).
        # When weight_h2 requires grad, the outer autograd graph applies the chain
        # rule via the returned grad_w2, so applying it here would double-count.
        if need_w2_for_chain and grad_w_acc is not None and grad_w2_acc is not None:
            w_f = weight.float()
            V = weight.shape[0]
            colsum = grad_w2_acc.sum(dim=0, keepdim=True)  # (1, D)
            grad_w_acc.add_(2.0 * w_f * grad_w2_acc - (2.0 / V) * w_f * colsum)
            grad_w2_acc = None  # don't return it; it was only for the chain rule

        return _quad_ce_grads(
            grad_h, grad_q, grad_w_acc, grad_w2_acc, grad_c_acc, grad_b_acc,
            h, q, weight, weight_h2, c_det, bias, ctx.needs_input_grad,
        )


def _quad_ce_grads(
    grad_h, grad_q, grad_w_acc, grad_w2_acc, grad_c_acc, grad_b_acc,
    h, q, weight, weight_h2, c_det, bias, needs_input_grad,
):
    """Cast accumulated fp32 grads back to input dtypes and build the backward tuple."""
    grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
    grad_w2 = grad_w2_acc.to(weight_h2.dtype) if grad_w2_acc is not None else None
    grad_c = grad_c_acc.to(c_det.dtype) if grad_c_acc is not None else None
    grad_b = grad_b_acc.to(bias.dtype) if (grad_b_acc is not None and bias is not None) else None
    grads = (grad_h, grad_q, grad_w, grad_w2, grad_c, None, None, None, grad_b, None, None)
    return grads[: len(needs_input_grad)]


def chunked_quad_rbf_cross_entropy(
    hidden_emb: torch.Tensor,
    quad_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    h2_from_weight: bool = True,
    fp8_ce: bool = False,
    online_fwd_dx: Optional[bool] = True,
) -> torch.Tensor:
    """Memory-efficient Signed Hermite-2 Quad-RBF + cross-entropy without full [N, V] logits.

    Computes exactly `CE(h @ W^T + b + c_det * (q @ W2^T), targets)` with
    `W2 = W^2 - mean_dim0(W^2)`, where peak activation memory scales with
    `chunk_size * V` (default 1024-2048 tokens) instead of `B * T * V`.

    Args:
        hidden_emb: Linear head embedding (..., D), e.g. (B, T, d_emb).
        quad_emb: Quad-RBF head embedding (..., D) from `emb_proj_quad(normed)`.
        weight: Tied vocab weight (V, D) (`tok_emb.weight`).
        targets: Target token ids (...), ignore_index marks padded positions.
        weight_h2: Optional precomputed Hermite-2 weight (V, D); computed from `weight`
            when None. Pass a cached buffer to avoid recomputing `W^2` every step.
        c_det: Scalar quad coefficient (required; None raises ValueError).
        chunk_size: Tokens per chunk for the PyTorch fallback path.
        ignore_index: Target index to ignore.
        backend: 'auto' (Triton fused kernel on CUDA when available, else chunked
            autograd), 'triton', or 'chunked'.
        bias: Optional vocab bias (V,).
        z_loss_weight: Optional z-loss coefficient adding `z_loss_weight * lse^2`.
        fp8_ce: Opt-in FP8 tensor-core Triton path (row-scaled e4m3 forward and
            backward tiles with fp32 accumulation).
            Default False keeps full-precision numerics; the chunked fallback
            ignores the flag and stays exact. When True on an eligible CUDA GPU,
            the single-exit call routes through the multi-exit fused kernel with E=1.
        online_fwd_dx: [B1] Opt-in (default True) online-softmax fused FWD+DX CE
            for the E=1 route. Env `TRITON_CE_ONLINE_FWD_DX=0` disables for A/B.

    Returns:
        Scalar mean cross-entropy over non-ignored tokens (fp32).
    """
    h = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    q = quad_emb.reshape(-1, quad_emb.shape[-1])
    t = targets.reshape(-1)
    if h.shape != q.shape:
        raise ValueError(
            f"chunked_quad_rbf_cross_entropy shape mismatch: h {tuple(h.shape)} vs q {tuple(q.shape)}"
        )
    if h.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: h.shape[1]={h.shape[1]} vs weight.shape[1]={weight.shape[1]}"
        )
    if t.shape[0] != h.shape[0]:
        raise ValueError(
            f"Batch size mismatch: targets.shape[0]={t.shape[0]} vs h.shape[0]={h.shape[0]}"
        )
    if c_det is None:
        raise ValueError(
            "chunked_quad_rbf_cross_entropy requires c_det when quad_emb is provided"
        )
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h.device)

    mode = backend.lower()
    z_w = float(z_loss_weight)
    if mode == "triton":
        from triton_ce import has_triton_ce, triton_quad_rbf_cross_entropy

        if h.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        # Pass weight_h2 through (possibly None): the fused Triton path rebuilds w2
        # on the fly from the streamed W tiles + the tiny [D] w2_mean vector, so no
        # [V, D] tensor or autograd graph is materialized.
        return triton_quad_rbf_cross_entropy(
            h, q, weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
            fp8_ce=fp8_ce, online_fwd_dx=online_fwd_dx,
        )
    if mode == "auto":
        from triton_ce import has_triton_ce, triton_quad_rbf_cross_entropy

        if (
            has_triton_ce()
            and h.is_cuda
            and weight.is_cuda
            and weight.device == h.device
            and weight.shape[1] <= 256
        ):
            return triton_quad_rbf_cross_entropy(
                h, q, weight, t,
                weight_h2=weight_h2, c_det=c_det,
                ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
                fp8_ce=fp8_ce, online_fwd_dx=online_fwd_dx,
            )
    elif mode != "chunked":
        raise ValueError(
            f"Unknown quad CE backend {backend!r}. Expected auto|triton|chunked."
        )

    # Chunked path needs the materialized [V, D] w2 tensor.
    if weight_h2 is None:
        weight_h2 = quad_rbf_weight_h2(weight, q.dtype)
    cs = int(chunk_size) if chunk_size > 0 else max(1, h.shape[0])
    return _ChunkedQuadRBFCEFunction.apply(
        h, q, weight, weight_h2, c_det, t, cs, int(ignore_index), bias, z_w, bool(h2_from_weight)
    )


def _should_use_liger(x: torch.Tensor, weight: torch.Tensor, use_liger: bool) -> bool:
    """Skip liger_kernel when weight.shape[1] < 256.

    Factorized embeddings (d_emb=64) hit Liger's chunk_size=16 launch cliff (~65k
    kernel launches/step), whereas our chunked CE runs at chunk_size=1024 cleanly.
    """
    if not (use_liger and _liger_flce is not None and x.is_cuda):
        return False
    if weight.ndim != 2 or weight.shape[1] < 256:
        return False
    if isinstance(x, torch.Tensor):
        _valid_dtypes = (torch.float32, torch.bfloat16, torch.float16)
        if (
            not weight.is_cuda
            or weight.device != x.device
            or x.dtype not in _valid_dtypes
            or weight.dtype not in _valid_dtypes
        ):
            return False
    return True


def _chunked_cut_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 16384,
    ignore_index: int = -100,
    impl: str = "torch_compile",
) -> torch.Tensor:
    """Chunked wrapper around Apple's cut-cross-entropy with all-ignored guard."""
    N = x.shape[0]
    if N == 0:
        return _ZeroLossFunction.apply(x, weight)
    if chunk_size <= 0:
        chunk_size = N

    valid_mask = targets != ignore_index
    if not bool(valid_mask.any()):
        # Keep the host sync on this optional-backend path: cut_cross_entropy is not
        # installed in the test environment, so its all-ignored behavior (exact 0.0 vs
        # NaN) cannot be verified here, and the _ZeroLossFunction early-out guarantees
        # exact zero loss and zero grads regardless of the backend's edge-case behavior.
        return _ZeroLossFunction.apply(x, weight)

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

    valid_count = valid_mask.sum().to(dtype=torch.float32)
    denom = valid_count.clamp(min=1.0)

    if N <= chunk_size:
        loss_sum = _cce_linear_ce(
            x_mm,
            w_mm,
            targets,
            ignore_index=ignore_index,
            reduction="sum",
            impl=impl,
        )
        return loss_sum.float() / denom

    total_loss = torch.zeros((), dtype=torch.float32, device=x.device)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        if not bool(valid_mask[start:end].any()):
            continue
        t_c = targets[start:end]
        loss_c = _cce_linear_ce(
            x_mm[start:end],
            w_mm,
            t_c,
            ignore_index=ignore_index,
            reduction="sum",
            impl=impl,
        )
        total_loss = total_loss + loss_c.float()
    return total_loss / denom


def chunked_linear_cross_entropy(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    use_liger: bool = True,
    use_cce: bool = True,
    cce_impl: str = "torch_compile",
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    """Compute exact cross-entropy from pre-projection embeddings without full [N, V] logits.

    Args:
        hidden_emb: Tensor of shape (..., D), e.g. (B, T, d_emb).
        weight: Vocabulary projection weight of shape (V, D) (tied tok_emb.weight).
        targets: Target token IDs of shape (...) matching hidden_emb[:-1].
        chunk_size: Number of tokens per chunk (default 1024).
        ignore_index: Target index to ignore (default -100).
        use_liger: Use liger_kernel fused linear CE when available on CUDA.
        use_cce: Use Apple's cut-cross-entropy when available on CUDA (bf16/fp16).
        cce_impl: CCE backend implementation (default 'torch_compile').
        backend: Explicit backend override ('auto'|'triton'|'cce'|'cce_torch_compile'|'chunked'|'liger').
        bias: Optional 1D vocabulary bias of shape (V,).
        z_loss_weight: Optional logit z-loss coefficient adding `z_loss_weight * lse^2` per valid token.

    Returns:
        Scalar mean cross-entropy loss over non-ignored tokens.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)
    mode = backend.lower()
    z_w = float(z_loss_weight)

    if mode == "triton":
        if x.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        return triton_linear_cross_entropy(
            x, weight, t, ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias
        )
    if mode == "chunked":
        cs = int(chunk_size) if chunk_size > 0 else max(1, x.shape[0])
        return _ChunkedLinearCEFunction.apply(x, weight, t, cs, int(ignore_index), bias, z_w)
    if mode == "liger":
        if bias is not None or z_w != 0.0:
            cs = int(chunk_size) if chunk_size > 0 else max(1, x.shape[0])
            return _ChunkedLinearCEFunction.apply(x, weight, t, cs, int(ignore_index), bias, z_w)
        if _liger_flce is None or not x.is_cuda:
            raise RuntimeError("ce_backend='liger' requires liger_kernel on CUDA")
        if x.shape[0] == 0 or not bool((t != ignore_index).any()):
            return _ZeroLossFunction.apply(x, weight)
        loss = _liger_flce(
            weight=weight,
            input=x.contiguous(),
            target=t.contiguous(),
            ignore_index=ignore_index,
        )
        return loss.float()
    if mode in ("cce", "cce_torch_compile"):
        if bias is not None or z_w != 0.0:
            cs = int(chunk_size) if chunk_size > 0 else max(1, x.shape[0])
            return _ChunkedLinearCEFunction.apply(x, weight, t, cs, int(ignore_index), bias, z_w)
        if _cce_linear_ce is None or not x.is_cuda:
            raise RuntimeError(f"ce_backend={mode!r} requires cut_cross_entropy on CUDA")
        if _matmul_dtype(x, weight) not in (torch.bfloat16, torch.float16):
            raise RuntimeError(f"ce_backend={mode!r} requires bf16 or fp16 inputs/weights")
        impl = "cce" if mode == "cce" else "torch_compile"
        return _chunked_cut_cross_entropy(
            x,
            weight,
            t,
            chunk_size=int(chunk_size),
            ignore_index=int(ignore_index),
            impl=impl,
        )
    if mode != "auto":
        raise ValueError(
            f"Unknown ce_backend {backend!r}. Expected auto|triton|cce|cce_torch_compile|chunked|liger."
        )

    if _should_use_triton_ce(x, weight):
        return triton_linear_cross_entropy(
            x, weight, t, ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias
        )

    if bias is None and z_w == 0.0 and _should_use_liger(x, weight, use_liger):
        if x.shape[0] == 0 or not bool((t != ignore_index).any()):
            return _ZeroLossFunction.apply(x, weight)
        loss = _liger_flce(
            weight=weight,
            input=x.contiguous(),
            target=t.contiguous(),
            ignore_index=ignore_index,
        )
        return loss.float()

    if (
        bias is None
        and z_w == 0.0
        and use_cce
        and _cce_linear_ce is not None
        and x.is_cuda
        and _matmul_dtype(x, weight) in (torch.bfloat16, torch.float16)
    ):
        return _chunked_cut_cross_entropy(
            x,
            weight,
            t,
            chunk_size=int(chunk_size),
            ignore_index=int(ignore_index),
            impl=cce_impl,
        )

    if chunk_size <= 0:
        chunk_size = max(1, x.shape[0])
    return _ChunkedLinearCEFunction.apply(
        x, weight, t, int(chunk_size), int(ignore_index), bias, z_w
    )


def dual_linear_cross_entropy(
    hidden_emb_1: torch.Tensor,
    hidden_emb_2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    use_liger: bool = True,
    use_cce: bool = True,
    cce_impl: str = "torch_compile",
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cross-entropy for two exits sharing (weight, targets).

    When the specialized Triton CE backend is active (`backend='triton'` or `auto` on CUDA
    with D<=256), streams the 30.3 MiB vocab weight matrix ONCE across both exits in forward,
    dX, and dW via `triton_dual_linear_cross_entropy`. Otherwise falls back cleanly to two
    standard `chunked_linear_cross_entropy` calls.
    """
    if hidden_emb_1.shape != hidden_emb_2.shape:
        raise ValueError(
            f"dual_linear_cross_entropy shape mismatch: "
            f"{tuple(hidden_emb_1.shape)} vs {tuple(hidden_emb_2.shape)}"
        )
    if hidden_emb_1.device != hidden_emb_2.device:
        raise ValueError(
            f"dual_linear_cross_entropy device mismatch: "
            f"{hidden_emb_1.device} vs {hidden_emb_2.device}"
        )
    if hidden_emb_1.dtype != hidden_emb_2.dtype:
        raise ValueError(
            f"dual_linear_cross_entropy dtype mismatch: "
            f"{hidden_emb_1.dtype} vs {hidden_emb_2.dtype}"
        )

    mode = backend.lower()
    z_w = float(z_loss_weight)
    x1 = hidden_emb_1.reshape(-1, hidden_emb_1.shape[-1])
    if mode == "triton":
        if x1.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        return triton_dual_linear_cross_entropy(
            hidden_emb_1,
            hidden_emb_2,
            weight,
            targets,
            ignore_index=int(ignore_index),
            z_loss_weight=z_w,
            bias=bias,
        )
    if mode == "auto" and _should_use_triton_ce(x1, weight):
        return triton_dual_linear_cross_entropy(
            hidden_emb_1,
            hidden_emb_2,
            weight,
            targets,
            ignore_index=int(ignore_index),
            z_loss_weight=z_w,
            bias=bias,
        )
    loss_1 = chunked_linear_cross_entropy(
        hidden_emb_1,
        weight,
        targets,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        use_liger=use_liger,
        use_cce=use_cce,
        cce_impl=cce_impl,
        backend=backend,
        bias=bias,
        z_loss_weight=z_w,
    )
    loss_2 = chunked_linear_cross_entropy(
        hidden_emb_2,
        weight,
        targets,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        use_liger=use_liger,
        use_cce=use_cce,
        cce_impl=cce_impl,
        backend=backend,
        bias=bias,
        z_loss_weight=z_w,
    )
    return loss_1, loss_2


def dual_quad_rbf_cross_entropy(
    hidden_emb_a: torch.Tensor,
    quad_emb_a: torch.Tensor,
    hidden_emb_b: torch.Tensor,
    quad_emb_b: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    fp8_ce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Signed Hermite-2 Quad-RBF CE for two exits sharing (weight, targets, c_det).

    When the specialized Triton backend is active (`backend='triton'` or `auto` on CUDA
    with D<=256), streams the vocab weight matrix ONCE across both exits in forward,
    dX, and dW via `triton_quad_rbf_dual_cross_entropy` (w2 is rebuilt in registers
    from W and the tiny [D] column-mean vector, so no [V, D] W2 tensor crosses HBM).
    Otherwise falls back cleanly to two `chunked_quad_rbf_cross_entropy` calls.

    `fp8_ce=True` routes through the multi-exit FP8 tensor-core kernel with E=2
    (row-scaled e4m3 forward and backward tiles with fp32 accumulation) when the
    device and embedding dimension are eligible. The CPU/chunked fallback ignores
    the flag and stays exact.
    """
    if hidden_emb_a.shape != hidden_emb_b.shape or quad_emb_a.shape != quad_emb_b.shape:
        raise ValueError(
            f"dual_quad_rbf_cross_entropy shape mismatch: "
            f"{tuple(hidden_emb_a.shape)} vs {tuple(hidden_emb_b.shape)}"
        )
    if hidden_emb_a.device != hidden_emb_b.device:
        raise ValueError(
            f"dual_quad_rbf_cross_entropy device mismatch: "
            f"{hidden_emb_a.device} vs {hidden_emb_b.device}"
        )

    h_a = hidden_emb_a.reshape(-1, hidden_emb_a.shape[-1])
    q_a = quad_emb_a.reshape(-1, quad_emb_a.shape[-1])
    h_b = hidden_emb_b.reshape(-1, hidden_emb_b.shape[-1])
    q_b = quad_emb_b.reshape(-1, quad_emb_b.shape[-1])
    t = targets.reshape(-1)
    if c_det is None:
        raise ValueError(
            "dual_quad_rbf_cross_entropy requires c_det when quad embeddings are provided"
        )
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h_a.device)

    mode = backend.lower()
    z_w = float(z_loss_weight)

    # Route fp8_ce through the multi-exit kernel (E=2) only when the device and
    # embedding dimension are FP8-eligible; otherwise fall through to the dedicated
    # full-precision dual kernel.
    if fp8_ce and mode in ("triton", "auto") and h_a.is_cuda and weight.is_cuda and weight.device == h_a.device and weight.shape[1] <= 256:
        from triton_ce import _fp8_ce_eligible, triton_quad_rbf_multi_cross_entropy

        if _fp8_ce_eligible(h_a.device, h_a.shape[1]):
            h_stack = torch.stack([h_a, h_b], dim=0)
            q_stack = torch.stack([q_a, q_b], dim=0)
            losses = triton_quad_rbf_multi_cross_entropy(
                h_stack, q_stack, weight, t,
                weight_h2=weight_h2, c_det=c_det,
                ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
                fp8_ce=True, online_fwd_dx=True,
            )
            # Clone the select views: returning raw `losses[i]` views alongside
            # detached aliases of the same storage (as the model does with
            # `final_loss = loss_a` + `exit_losses.append(loss_a.detach())`)
            # crashes aot_autograd's output_alias_wrapper with
            # "IndexError: select() cannot be applied to a 0-dim tensor" under
            # torch.compile. Cloning breaks the alias relationship.
            return losses[0].clone(), losses[1].clone()

    if mode == "triton":
        if h_a.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        if (
            h_a.is_cuda
            and weight.is_cuda
            and weight.device == h_a.device
            and weight.shape[1] <= 256
        ):
            from triton_ce import triton_quad_rbf_multi_cross_entropy

            h_stack = torch.stack([h_a, h_b], dim=0)
            q_stack = torch.stack([q_a, q_b], dim=0)
            losses = triton_quad_rbf_multi_cross_entropy(
                h_stack, q_stack, weight, t,
                weight_h2=weight_h2, c_det=c_det,
                ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
                fp8_ce=False, online_fwd_dx=True,
            )
            return losses[0].clone(), losses[1].clone()
        from triton_ce import triton_quad_rbf_dual_cross_entropy

        return triton_quad_rbf_dual_cross_entropy(
            h_a, q_a, h_b, q_b, weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
        )
    if mode == "auto" and (
        has_triton_ce()
        and h_a.is_cuda
        and weight.is_cuda
        and weight.device == h_a.device
        and weight.shape[1] <= 256
    ):
        from triton_ce import triton_quad_rbf_multi_cross_entropy

        h_stack = torch.stack([h_a, h_b], dim=0)
        q_stack = torch.stack([q_a, q_b], dim=0)
        losses = triton_quad_rbf_multi_cross_entropy(
            h_stack, q_stack, weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
            fp8_ce=False, online_fwd_dx=True,
        )
        return losses[0].clone(), losses[1].clone()
    if mode not in ("auto", "chunked"):
        raise ValueError(
            f"Unknown quad CE backend {backend!r}. Expected auto|triton|chunked."
        )
    # Chunked fallback needs the materialized [V, D] w2 tensor.
    if weight_h2 is None:
        weight_h2 = quad_rbf_weight_h2(weight, q_a.dtype)
    loss_a = chunked_quad_rbf_cross_entropy(
        h_a, q_a, weight, t,
        weight_h2=weight_h2, c_det=c_det,
        chunk_size=chunk_size, ignore_index=ignore_index, backend="chunked",
        bias=bias, z_loss_weight=z_w,
    )
    loss_b = chunked_quad_rbf_cross_entropy(
        h_b, q_b, weight, t,
        weight_h2=weight_h2, c_det=c_det,
        chunk_size=chunk_size, ignore_index=ignore_index, backend="chunked",
        bias=bias, z_loss_weight=z_w,
    )
    return loss_a, loss_b


def multi_quad_rbf_cross_entropy(
    hidden_embs: torch.Tensor,
    quad_embs: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    fp8_ce: bool = False,
) -> torch.Tensor:
    """Compute Signed Hermite-2 Quad-RBF CE for E exits sharing (weight, targets, c_det).

    `hidden_embs` / `quad_embs` are stacked [E, ..., D] exit embeddings (e.g. the
    3 active exits of v4 `ds=full` with `R=4, r_min_sup=1`). When the specialized
    Triton backend is active (`backend='triton'` or `auto` on CUDA with D<=256),
    streams the vocab weight matrix ONCE across all E exits in forward, dX, and dW
    via `triton_quad_rbf_multi_cross_entropy` (w2 is rebuilt in registers from W and
    the tiny [D] column-mean vector, so no [V, D] W2 tensor crosses HBM). Otherwise
    falls back cleanly to E `chunked_quad_rbf_cross_entropy` calls stacked into an
    [E] tensor, which is numerically identical.

    `fp8_ce=True` opts into the FP8 tensor-core Triton path (row-scaled e4m3
    forward and backward tiles with fp32 accumulation). Default False keeps
    full-precision numerics; the CPU/chunked fallback ignores the flag and stays
    exact.

    Returns an [E] fp32 tensor of per-exit mean losses.
    """
    if hidden_embs.shape != quad_embs.shape:
        raise ValueError(
            f"multi_quad_rbf_cross_entropy shape mismatch: "
            f"{tuple(hidden_embs.shape)} vs {tuple(quad_embs.shape)}"
        )
    E = hidden_embs.shape[0]
    h = hidden_embs.reshape(E, -1, hidden_embs.shape[-1])
    q = quad_embs.reshape(E, -1, quad_embs.shape[-1])
    t = targets.reshape(-1)
    if c_det is None:
        raise ValueError(
            "multi_quad_rbf_cross_entropy requires c_det when quad_embs is provided"
        )
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h.device)

    mode = backend.lower()
    z_w = float(z_loss_weight)
    if mode == "triton":
        if h.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        return triton_quad_rbf_multi_cross_entropy(
            h, q, weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
            fp8_ce=fp8_ce, online_fwd_dx=True,
        )
    if mode == "auto" and (
        has_triton_ce()
        and h.is_cuda
        and weight.is_cuda
        and weight.device == h.device
        and weight.shape[1] <= 256
    ):
        return triton_quad_rbf_multi_cross_entropy(
            h, q, weight, t,
            weight_h2=weight_h2, c_det=c_det,
            ignore_index=int(ignore_index), z_loss_weight=z_w, bias=bias,
            fp8_ce=fp8_ce, online_fwd_dx=True,
        )
    if mode not in ("auto", "chunked"):
        raise ValueError(
            f"Unknown quad CE backend {backend!r}. Expected auto|triton|chunked."
        )
    # Chunked fallback: E independent exact calls (fp8_ce is a Triton-only flag).
    if weight_h2 is None:
        weight_h2 = quad_rbf_weight_h2(weight, q.dtype)
    losses = []
    for e in range(E):
        losses.append(
            chunked_quad_rbf_cross_entropy(
                h[e], q[e], weight, t,
                weight_h2=weight_h2, c_det=c_det,
                chunk_size=chunk_size, ignore_index=ignore_index, backend="chunked",
                bias=bias, z_loss_weight=z_w,
            )
        )
    return torch.stack(losses)


def _kd_chunk_loss(
    x_c: torch.Tensor,
    weight: torch.Tensor,
    topk_idx_c: torch.Tensor,
    topk_logits_c: torch.Tensor,
    targets_c: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
    kl_mask_c: Optional[torch.Tensor] = None,
    tail_bucket: bool = False,
    teacher_logZ_c: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    bias: Optional[torch.Tensor] = None,
    quad_c: Optional[torch.Tensor] = None,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    abkd_alpha: float = 0.7,
    abkd_beta: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (kl_sum, ce_sum, z_sum) for a single token chunk (differentiable autograd reference).

    When `quad_c`, `weight_h2`, and `c_det` are provided, the student logits include the
    Signed Hermite-2 Quad-RBF term: `z_v = <x, w_v> + b_v + c_det * <q, w2_v>`.
    `z_sum` is `z_loss_weight * sum_over_zvalid(logsumexp(z)^2)` on the UNSCALED
    (T=1) logits; autograd handles its gradient (and the dw chain rule) naturally.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd", "topk_forward", "abkd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', 'jsd', 'topk_forward', or 'abkd'."
        )
    if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
        raise ValueError(
            f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 (got {z_loss_weight})"
        )
    if kl_mode == "abkd":
        if float(abkd_alpha) <= 0.0 or float(abkd_beta) <= 0.0:
            raise ValueError(
                f"kl_mode='abkd' requires abkd_alpha > 0 and abkd_beta > 0, "
                f"got ({abkd_alpha}, {abkd_beta})"
            )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")

    mm_dtype = _matmul_dtype(x_c, weight)
    with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
        x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
        logits_c = F.linear(x_mm, w_mm, b_mm).float()  # (C, V)
        if quad_c is not None and weight_h2 is not None and c_det is not None:
            q_mm = quad_c if quad_c.dtype == mm_dtype else quad_c.to(mm_dtype)
            w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
            logits_c = logits_c + c_det.float() * F.linear(q_mm, w2_mm).float()

        inv_t = 1.0 / temperature
        if temperature == 1.0:
            log_z_s = torch.logsumexp(logits_c, dim=-1)
            s_topk_logits = logits_c.gather(-1, topk_idx_c)
        else:
            s_scaled = logits_c * inv_t
            log_z_s = torch.logsumexp(s_scaled, dim=-1)
            s_topk_logits = logits_c.gather(-1, topk_idx_c)
            del s_scaled

        if kl_mode == "abkd":
            kl_per_tok = abkd_topk_divergence(
                logits_c,
                topk_idx_c,
                topk_logits_c,
                alpha_ab=float(abkd_alpha),
                beta_ab=float(abkd_beta),
                temperature=temperature,
                teacher_logZ=teacher_logZ_c,
                return_per_token=True,
            )
        else:
            kl_per_tok, _, _ = compute_topk_kd_stats(
                s_topk_logits=s_topk_logits,
                lse_t=log_z_s,
                topk_logits=topk_logits_c,
                temperature=temperature,
                tail_bucket=tail_bucket,
                teacher_logZ=teacher_logZ_c,
                kl_mode=kl_mode,
                skew_alpha=skew_alpha,
            )

        if targets_c is not None:
            V = weight.shape[0]
            ce_valid = (targets_c != ignore_index) & (targets_c >= 0) & (targets_c < V)
            kl_valid = (ce_valid & kl_mask_c) if kl_mask_c is not None else ce_valid
            kl_sum = (kl_per_tok * kl_valid.float()).sum()
            if alpha < 1.0:
                t_safe = targets_c.masked_fill(~ce_valid, ignore_index)
                ce_sum = F.cross_entropy(
                    logits_c, t_safe, ignore_index=ignore_index, reduction="sum"
                )
            else:
                ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)
        else:
            if kl_mask_c is not None:
                kl_sum = (kl_per_tok * kl_mask_c.float()).sum()
            else:
                kl_sum = kl_per_tok.sum()
            ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)

        z_w = float(z_loss_weight)
        if z_w != 0.0:
            # z-loss on the UN-TEMPERATURE-SCALED (T=1) logits z (NOT z / T).
            lse_1 = log_z_s if temperature == 1.0 else torch.logsumexp(logits_c, dim=-1)
            if targets_c is not None:
                z_valid_c = (targets_c != ignore_index) & (targets_c >= 0) & (targets_c < weight.shape[0])
            elif kl_mask_c is not None:
                z_valid_c = kl_mask_c
            else:
                z_valid_c = torch.ones_like(lse_1, dtype=torch.bool)
            z_sum = (z_w * lse_1 * lse_1 * z_valid_c.to(torch.float32)).sum()
        else:
            z_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)

    return kl_sum, ce_sum, z_sum


class _ChunkedTopKKDFunction(torch.autograd.Function):
    """Exact analytic chunked top-K KL + CE loss with O(chunk_size * V) transient memory.

    Supports exact residual tail bucket (`tail_bucket=True` at T=1.0 or with `teacher_logZ`),
    forward/skew/reverse KL and JSD (`kl_mode="forward"|"skew"|"reverse"|"jsd"`), optional `targets` and `kl_mask`.
    """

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
        chunk_size: int,
        ignore_index: int,
        tail_bucket: bool,
        kl_mode: str,
        skew_alpha: float,
        bias: Optional[torch.Tensor] = None,
        z_loss_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
            raise ValueError(
                f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 (got {z_loss_weight})"
            )
        if topk_logits.requires_grad or (
            teacher_logZ is not None and teacher_logZ.requires_grad
        ):
            raise ValueError(
                "_ChunkedTopKKDFunction does not support requires_grad teacher tensors "
                "(teacher_topk_logits / teacher_logZ)"
            )

        N = x.shape[0]
        K = topk_idx.shape[1]
        device = x.device
        cs = max(1, int(chunk_size))
        z_w = float(z_loss_weight)
        if N == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            denom = torch.ones((), dtype=torch.float32, device=device)
            empty_a = torch.empty((0,), dtype=torch.float32, device=device)
            empty_b = torch.empty((0, K), dtype=torch.float32, device=device)
            ctx.save_for_backward(
                x, weight, topk_idx, empty_a, empty_b, targets, kl_mask, denom, denom, bias,
                empty_a, denom,
            )
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.chunk_size = cs
            ctx.ignore_index = int(ignore_index)
            ctx.z_loss_weight = z_w
            return zero, zero.clone(), zero.clone()

        mm_dtype = _matmul_dtype(x, weight)
        inv_t = 1.0 / temperature

        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            a_kl_all = torch.empty((N,), dtype=torch.float32, device=device)
            b_kl_all = torch.empty((N, K), dtype=torch.float32, device=device)
            z_coeff_all = (
                torch.empty((N,), dtype=torch.float32, device=device)
                if z_w != 0.0
                else torch.empty((0,), dtype=torch.float32, device=device)
            )

            total_kl = torch.zeros((), dtype=torch.float32, device=device)
            total_ce = torch.zeros((), dtype=torch.float32, device=device)
            total_z = torch.zeros((), dtype=torch.float32, device=device)
            has_targets = targets is not None
            has_kl_mask = kl_mask is not None
            need_ce = has_targets and (alpha < 1.0)

            for start in range(0, N, cs):
                end = min(start + cs, N)
                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm, b_mm).float()

                if temperature == 1.0:
                    log_z_s = torch.logsumexp(logits_c, dim=-1)
                else:
                    log_z_s = torch.logsumexp(logits_c * inv_t, dim=-1)
                s_topk_logits = logits_c.gather(-1, topk_idx[start:end])

                t_logz_c = teacher_logZ[start:end] if teacher_logZ is not None else None
                kl_per_tok, a_c, b_c = compute_topk_kd_stats(
                    s_topk_logits=s_topk_logits,
                    lse_t=log_z_s,
                    topk_logits=topk_logits[start:end],
                    temperature=temperature,
                    tail_bucket=tail_bucket,
                    teacher_logZ=t_logz_c,
                    kl_mode=kl_mode,
                    skew_alpha=skew_alpha,
                )
                a_kl_all[start:end] = a_c
                b_kl_all[start:end] = b_c

                if has_targets:
                    V = weight.shape[0]
                    t_c = targets[start:end]
                    ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                    kl_valid = (ce_valid & kl_mask[start:end]) if has_kl_mask else ce_valid
                    total_kl = total_kl + (kl_per_tok * kl_valid.float()).sum()
                    if need_ce:
                        t_safe = t_c.masked_fill(~ce_valid, ignore_index)
                        total_ce = total_ce + F.cross_entropy(
                            logits_c, t_safe, ignore_index=ignore_index, reduction="sum"
                        )
                else:
                    if has_kl_mask:
                        total_kl = total_kl + (kl_per_tok * kl_mask[start:end].float()).sum()
                    else:
                        total_kl = total_kl + kl_per_tok.sum()
                if z_w != 0.0:
                    # z-loss on the UN-TEMPERATURE-SCALED (T=1) logits z (NOT z / T).
                    # z_coeff_all stores the per-token 2*z_w*lse(z) factor (without
                    # z_scale, known only in backward) for the max_s factoring.
                    lse_1_c = log_z_s if temperature == 1.0 else torch.logsumexp(logits_c, dim=-1)
                    if has_targets:
                        z_valid_c = ce_valid
                    elif has_kl_mask:
                        z_valid_c = kl_mask[start:end]
                    else:
                        z_valid_c = torch.ones((end - start,), dtype=torch.bool, device=device)
                    z_valid_f_c = z_valid_c.to(torch.float32)
                    total_z = total_z + (z_w * lse_1_c * lse_1_c * z_valid_f_c).sum()
                    z_coeff_all[start:end] = z_valid_f_c * (2.0 * z_w * lse_1_c)
                del logits_c

            if has_targets:
                V = weight.shape[0]
                ce_valid_all = (targets != ignore_index) & (targets >= 0) & (targets < V)
                ce_denom = ce_valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
                if has_kl_mask:
                    kl_denom = (ce_valid_all & kl_mask).sum().to(dtype=torch.float32).clamp(min=1.0)
                else:
                    kl_denom = ce_denom
                z_denom = ce_denom
            else:
                ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
                if has_kl_mask:
                    kl_denom = kl_mask.sum().to(dtype=torch.float32).clamp(min=1.0)
                else:
                    kl_denom = ce_denom
                z_denom = kl_denom

        ctx.save_for_backward(
            x, weight, topk_idx, a_kl_all, b_kl_all, targets, kl_mask, kl_denom, ce_denom, bias,
            z_coeff_all, z_denom,
        )
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.chunk_size = cs
        ctx.ignore_index = int(ignore_index)
        ctx.z_loss_weight = z_w

        return total_kl / kl_denom, total_ce / ce_denom, total_z / z_denom

    @staticmethod
    def backward(
        ctx,
        grad_kl: Optional[torch.Tensor],
        grad_ce: Optional[torch.Tensor],
        grad_z: Optional[torch.Tensor],
    ):
        (
            x, weight, topk_idx, a_kl_all, b_kl_all, targets, kl_mask, kl_denom, ce_denom, bias,
            z_coeff_all, z_denom,
        ) = ctx.saved_tensors
        temperature = ctx.temperature
        alpha = ctx.alpha
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        z_w = float(getattr(ctx, "z_loss_weight", 0.0))

        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_b_acc = (
            torch.zeros(bias.shape, dtype=torch.float32, device=bias.device)
            if (bias is not None and ctx.needs_input_grad[14])
            else None
        )
        N = x.shape[0]
        has_zloss = (z_w != 0.0) and (grad_z is not None)
        if (
            N == 0
            or (grad_x is None and grad_w_acc is None and grad_b_acc is None)
            or (grad_kl is None and grad_ce is None and grad_z is None)
        ):
            grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
            grad_b = grad_b_acc.to(bias.dtype) if (grad_b_acc is not None and bias is not None) else None
            return (
                grad_x, grad_w, None, None, None, None, None, None, None, None, None, None, None, None, grad_b, None
            )

        mm_dtype = _matmul_dtype(x, weight)
        inv_t = 1.0 / temperature
        has_targets = targets is not None
        has_kl_mask = kl_mask is not None
        need_ce = has_targets and (alpha < 1.0) and (grad_ce is not None)
        need_kl = grad_kl is not None
        zero_f = torch.zeros((), dtype=torch.float32, device=x.device)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
            kl_scale = (grad_kl.float() * (temperature / kl_denom)) if need_kl else zero_f
            ce_scale = (grad_ce.float() / ce_denom) if need_ce else zero_f
            # z-loss grad wrt z_i: 2*z_w*logsumexp(z)*softmax(z)_i / N_zvalid.
            # NO temperature factor (unlike kl_scale): z-loss lives on the unscaled
            # T=1 logits. z_coeff_all already carries 2*z_w*lse(z)*z_valid.
            z_scale = (grad_z.float() / z_denom) if has_zloss else zero_f
            # Factor out max_s in fp32 so g_logits stays O(1) before casting to fp16/bf16.
            a_max = (a_kl_all.abs().max() * kl_scale.abs()) if need_kl else zero_f
            b_max = (b_kl_all.abs().max() * kl_scale.abs()) if (need_kl and b_kl_all.numel() > 0) else zero_f
            z_max = (z_coeff_all.abs().max() * z_scale.abs()) if has_zloss else zero_f
            max_s = torch.maximum(torch.maximum(torch.maximum(a_max, b_max), ce_scale.abs()), z_max).clamp(min=1e-30)
            rel_kl = kl_scale / max_s
            rel_ce = ce_scale / max_s

            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm, b_mm).float()
                if has_zloss:
                    # T=1 softmax for the z-loss grad fold; computed here because
                    # the branches below del logits_c.
                    p_1_z = F.softmax(logits_c, dim=-1)
                    z_rel_c = (z_coeff_all[start:end] * (z_scale / max_s)).unsqueeze(-1)
                a_c = a_kl_all[start:end].unsqueeze(-1)
                b_c = b_kl_all[start:end]

                if has_targets:
                    V = weight.shape[0]
                    t_c = targets[start:end]
                    ce_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                    ce_mask_f = ce_mask.to(dtype=torch.float32).unsqueeze(-1)
                    kl_mask_f = (
                        (ce_mask & kl_mask[start:end]).to(dtype=torch.float32).unsqueeze(-1)
                        if has_kl_mask
                        else ce_mask_f
                    )
                    safe_t = t_c.masked_fill(~ce_mask, 0)
                elif has_kl_mask:
                    kl_mask_f = kl_mask[start:end].to(dtype=torch.float32).unsqueeze(-1)
                else:
                    kl_mask_f = None

                kl_w = (kl_mask_f * rel_kl) if kl_mask_f is not None else rel_kl

                if temperature == 1.0:
                    p_s_t = F.softmax(logits_c, dim=-1)
                    del logits_c
                    if need_ce:
                        if need_kl:
                            g_logits = p_s_t * (kl_w * a_c + ce_mask_f * rel_ce)
                            del p_s_t
                            g_logits.scatter_add_(1, topk_idx[start:end], b_c * kl_w)
                        else:
                            g_logits = p_s_t * (ce_mask_f * rel_ce)
                            del p_s_t
                        g_logits.scatter_add_(
                            1, safe_t.unsqueeze(1), -(ce_mask_f * rel_ce)
                        )
                    else:
                        g_logits = p_s_t * (kl_w * a_c)
                        del p_s_t
                        g_logits.scatter_add_(1, topk_idx[start:end], b_c * kl_w)
                else:
                    if need_ce and need_kl:
                        p_s_t = F.softmax(logits_c * inv_t, dim=-1)
                        g_logits = F.softmax(logits_c, dim=-1)
                        del logits_c
                        g_logits.scatter_add_(1, safe_t.unsqueeze(1), -ce_mask_f)
                        g_logits.mul_(ce_mask_f * rel_ce)
                        p_s_t.mul_(kl_w * a_c)
                        p_s_t.scatter_add_(1, topk_idx[start:end], b_c * kl_w)
                        g_logits.add_(p_s_t)
                        del p_s_t
                    elif need_ce:
                        g_logits = F.softmax(logits_c, dim=-1)
                        del logits_c
                        g_logits.scatter_add_(1, safe_t.unsqueeze(1), -ce_mask_f)
                        g_logits.mul_(ce_mask_f * rel_ce)
                    else:
                        p_s_t = F.softmax(logits_c * inv_t, dim=-1)
                        del logits_c
                        g_logits = p_s_t * (kl_w * a_c)
                        del p_s_t
                        g_logits.scatter_add_(1, topk_idx[start:end], b_c * kl_w)

                if has_zloss:
                    # fold 2*z_w*lse(z)*z_scale/max_s into the T=1 softmax weight.
                    g_logits.add_(p_1_z * z_rel_c)

                if grad_b_acc is not None:
                    grad_b_acc.add_(g_logits.sum(dim=0))
                g_mm = g_logits if g_logits.dtype == mm_dtype else g_logits.to(mm_dtype)
                del g_logits
                if grad_x is not None:
                    grad_x[start:end] = ((g_mm @ w_mm).float() * max_s).to(x.dtype)
                if grad_w_acc is not None:
                    if mm_dtype == torch.float32:
                        grad_w_acc.addmm_(g_mm.t(), x_mm)
                    else:
                        grad_w_acc.add_((g_mm.t() @ x_mm).float())

            if grad_w_acc is not None:
                grad_w_acc.mul_(max_s)
            if grad_b_acc is not None:
                grad_b_acc.mul_(max_s)

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        grad_b = grad_b_acc.to(bias.dtype) if (grad_b_acc is not None and bias is not None) else None
        return (
            grad_x, grad_w, None, None, None, None, None, None, None, None, None, None, None, None, grad_b, None
        )


class _UniformTailChunkedKDFunction(torch.autograd.Function):
    """[K1] Exact-forward + O(N*K*D + V*D) uniform-tail backward autograd Function (CPU/chunked)."""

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
        chunk_size: int,
        ignore_index: int,
        tail_bucket: bool,
        kl_mode: str,
        skew_alpha: float,
        bias: Optional[torch.Tensor] = None,
        quad_q: Optional[torch.Tensor] = None,
        c_det: Optional[torch.Tensor] = None,
        z_loss_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if topk_logits.requires_grad or (
            teacher_logZ is not None and teacher_logZ.requires_grad
        ):
            raise ValueError(
                "_UniformTailChunkedKDFunction does not support requires_grad teacher tensors "
                "(teacher_topk_logits / teacher_logZ)"
            )
        if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
            raise ValueError(
                f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 (got {z_loss_weight})"
            )
        N, D = x.shape
        V = weight.shape[0]
        K = topk_idx.shape[1]
        device = x.device
        cs = max(1, int(chunk_size))
        z_w = float(z_loss_weight)
        has_quad = quad_q is not None and c_det is not None
        if N == 0 or V == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            empty_f = torch.empty((0,), dtype=torch.float32, device=device)
            empty_k = torch.empty((0, K), dtype=torch.float32, device=device)
            ctx.save_for_backward(
                x, weight, topk_idx, targets, kl_mask, empty_f, empty_f, empty_f, empty_k,
                empty_k, zero, zero, bias, quad_q, c_det, empty_f,
                torch.empty((0, K), dtype=torch.bool, device=device),
            )
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.ignore_index = int(ignore_index)
            ctx.z_loss_weight = z_w
            ctx.has_quad = has_quad
            return zero, zero.clone(), zero.clone()

        mm_dtype = _matmul_dtype(x, weight)
        inv_t = 1.0 / float(temperature)
        log2e = 1.4426950408889634
        has_targets = targets is not None
        has_kl_mask = kl_mask is not None
        need_ce = has_targets and (float(alpha) < 1.0)

        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_mm = (bias if bias.dtype == mm_dtype else bias.to(mm_dtype)) if bias is not None else None
        if has_quad:
            w_f = w_mm.float()
            w2_mean = (w_f * w_f).mean(dim=0)
            w2_mm = (w_f * w_f - w2_mean.unsqueeze(0)).to(mm_dtype)
            # [P2-15] Keep c_det on-device (no float()/.item() host sync/graph break).
            c_f = c_det.float().reshape(())
        else:
            w2_mean = None
            w2_mm = None
            c_f = None

        lse2_t = torch.empty((N,), dtype=torch.float32, device=device)
        lse2_1 = torch.empty((N,), dtype=torch.float32, device=device)
        s_topk_all = torch.empty((N, K), dtype=torch.float32, device=device)
        a_kl_all = torch.empty((N,), dtype=torch.float32, device=device)
        b_kl_all = torch.empty((N, K), dtype=torch.float32, device=device)
        total_kl = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        total_z = torch.zeros((), dtype=torch.float32, device=device)
        topk_valid_all = torch.empty((N, K), dtype=torch.bool, device=device)
        use_tail_stats = bool(tail_bucket) and (float(temperature) == 1.0 or teacher_logZ is not None)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            for start in range(0, N, cs):
                end = min(start + cs, N)
                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm, b_mm).float()
                if has_quad and quad_q is not None and w2_mm is not None:
                    q_c = quad_q[start:end]
                    q_mm = q_c if q_c.dtype == mm_dtype else q_c.to(mm_dtype)
                    logits_c = logits_c + c_f * F.linear(q_mm, w2_mm).float() if c_f is not None else logits_c
                lse_t_c = torch.logsumexp(logits_c * inv_t, dim=-1)
                lse_1_c = lse_t_c if float(temperature) == 1.0 else torch.logsumexp(logits_c, dim=-1)
                s_topk_c = logits_c.gather(-1, topk_idx[start:end])
                lse2_t[start:end] = lse_t_c * log2e
                lse2_1[start:end] = lse_1_c * log2e
                s_topk_all[start:end] = s_topk_c
                tz_c = teacher_logZ[start:end] if teacher_logZ is not None else None
                tl_c = topk_logits[start:end]
                if kl_mode == "topk_forward" or not use_tail_stats:
                    valid_c = torch.ones_like(tl_c, dtype=torch.bool)
                elif tz_c is not None:
                    valid_c = (tl_c.float() * inv_t - tz_c.float().unsqueeze(-1)) > -1e3
                else:
                    valid_c = tl_c.float() > -1e3
                topk_valid_all[start:end] = valid_c
                kl_tok, a_c, b_c = compute_topk_kd_stats(
                    s_topk_logits=s_topk_c,
                    lse_t=lse_t_c,
                    topk_logits=tl_c,
                    temperature=temperature,
                    tail_bucket=tail_bucket,
                    teacher_logZ=tz_c,
                    kl_mode=kl_mode,
                    skew_alpha=skew_alpha,
                )
                a_kl_all[start:end] = a_c
                b_kl_all[start:end] = b_c

                if has_targets and targets is not None:
                    t_c = targets[start:end]
                    ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
                    kl_valid = (ce_valid & kl_mask[start:end]) if (has_kl_mask and kl_mask is not None) else ce_valid
                    total_kl = total_kl + (kl_tok * kl_valid.float()).sum()
                    if need_ce:
                        t_safe = t_c.masked_fill(~ce_valid, ignore_index)
                        total_ce = total_ce + F.cross_entropy(logits_c, t_safe, ignore_index=ignore_index, reduction="sum")
                    z_valid_c = ce_valid
                else:
                    if has_kl_mask and kl_mask is not None:
                        total_kl = total_kl + (kl_tok * kl_mask[start:end].float()).sum()
                        z_valid_c = kl_mask[start:end]
                    else:
                        total_kl = total_kl + kl_tok.sum()
                        z_valid_c = torch.ones((end - start,), dtype=torch.bool, device=device)
                if z_w != 0.0:
                    total_z = total_z + (z_w * lse_1_c * lse_1_c * z_valid_c.float()).sum()

            if has_targets and targets is not None:
                ce_valid_all = (targets != ignore_index) & (targets >= 0) & (targets < V)
                ce_denom = ce_valid_all.sum().to(torch.float32).clamp(min=1.0)
                kl_denom = (ce_valid_all & kl_mask).sum().to(torch.float32).clamp(min=1.0) if (has_kl_mask and kl_mask is not None) else ce_denom
                z_denom = ce_denom
            else:
                ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
                kl_denom = kl_mask.sum().to(torch.float32).clamp(min=1.0) if (has_kl_mask and kl_mask is not None) else ce_denom
                z_denom = kl_denom

        ctx.save_for_backward(
            x, weight, topk_idx, targets, kl_mask, lse2_t, lse2_1, a_kl_all, b_kl_all,
            s_topk_all, kl_denom, ce_denom, bias, quad_q, c_det, w2_mean, topk_valid_all,
        )
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.ignore_index = int(ignore_index)
        ctx.z_loss_weight = z_w
        ctx.has_quad = has_quad
        return total_kl / kl_denom, total_ce / ce_denom, total_z / z_denom

    @staticmethod
    def backward(ctx, grad_kl, grad_ce, grad_z):
        from triton_kd import uniform_tail_kd_backward

        (
            x, weight, topk_idx, targets, kl_mask, lse2_t, lse2_1, a_kl, b_kl,
            s_topk_all, kl_denom, ce_denom, bias, quad_q, c_det, w2_mean, topk_valid,
        ) = ctx.saved_tensors
        N, D = x.shape
        V = weight.shape[0]
        device = x.device
        has_quad = bool(ctx.has_quad) and quad_q is not None and c_det is not None
        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dw = bool(ctx.needs_input_grad[1])
        want_db = (bias is not None) and bool(ctx.needs_input_grad[14])
        needs_dq = has_quad and bool(ctx.needs_input_grad[15])
        needs_dc = has_quad and bool(ctx.needs_input_grad[16])
        if N == 0 or V == 0 or (grad_kl is None and grad_ce is None and grad_z is None):
            return (
                torch.zeros_like(x) if needs_dx else None,
                torch.zeros_like(weight) if needs_dw else None,
                None, None, None, None, None, None, None, None, None, None, None, None,
                torch.zeros_like(bias) if want_db else None,
                torch.zeros_like(quad_q) if needs_dq else None,
                torch.zeros_like(c_det) if needs_dc else None,
                None,
            )

        temperature = ctx.temperature
        alpha = ctx.alpha
        ignore_index = ctx.ignore_index
        z_w = float(ctx.z_loss_weight)
        has_targets = targets is not None
        need_ce = has_targets and (alpha < 1.0) and (grad_ce is not None)
        need_kl = grad_kl is not None
        has_zloss = (z_w != 0.0) and (grad_z is not None)
        mm_dtype = _matmul_dtype(x, weight)
        x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        q_mm = (quad_q if quad_q.dtype == mm_dtype else quad_q.to(mm_dtype)) if has_quad else None
        c_det_c = c_det.float() if has_quad else None

        zero_f = torch.zeros((), dtype=torch.float32, device=device)
        kl_scale = (grad_kl.float() * (temperature / kl_denom)) if need_kl else zero_f
        ce_scale = (grad_ce.float() / ce_denom) if need_ce else zero_f
        if has_targets:
            t_c = targets.long()
            ce_valid = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
            kl_valid = (ce_valid & kl_mask) if kl_mask is not None else ce_valid
            ce_valid_f = ce_valid.float()
            kl_valid_f = kl_valid.float()
            safe_t = torch.where(ce_valid, t_c, torch.zeros_like(t_c))
            z_valid_f = ce_valid_f
        else:
            ce_valid_f = torch.zeros((N,), dtype=torch.float32, device=device)
            kl_valid_f = kl_mask.float() if kl_mask is not None else torch.ones((N,), dtype=torch.float32, device=device)
            safe_t = None
            z_valid_f = kl_valid_f

        idx_valid = (topk_idx >= 0) & (topk_idx < V)
        if topk_valid.numel() > 0:
            idx_valid = idx_valid & topk_valid
        safe_idx_c = topk_idx.clamp(0, max(V - 1, 0))
        a_kl_eff = kl_valid_f * a_kl * kl_scale
        a_ce_eff = (ce_valid_f * ce_scale) if need_ce else torch.zeros((N,), dtype=torch.float32, device=device)
        b_kl_eff = kl_valid_f.unsqueeze(-1) * b_kl * idx_valid.float() * kl_scale
        if has_zloss:
            ln2 = 0.6931471805599453
            z_denom = z_valid_f.sum().clamp(min=1.0)
            z_scale = grad_z.float() / z_denom
            z_coeff = torch.where(z_valid_f > 0, 2.0 * z_w * (lse2_1 * ln2) * z_scale, torch.zeros_like(lse2_1))
        else:
            z_coeff = torch.zeros((N,), dtype=torch.float32, device=device)

        want_dq_pre = has_quad and (needs_dq or needs_dc)
        dx_u, dq_pre_u, dw_u, db_u = uniform_tail_kd_backward(
            x_mm, w_mm, safe_idx_c, s_topk_all, lse2_t, lse2_1,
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
        dx = dx_u.to(x.dtype) if (needs_dx and dx_u is not None) else None
        dw = dw_u.to(weight.dtype) if (needs_dw and dw_u is not None) else None
        db = db_u.to(bias.dtype) if (want_db and bias is not None and db_u is not None) else None
        dq = (c_det_c * dq_pre_u).to(quad_q.dtype) if (needs_dq and dq_pre_u is not None) else None
        dc = (q_mm.float() * dq_pre_u).sum().reshape(c_det.shape).to(c_det.dtype) if (needs_dc and dq_pre_u is not None) else None
        return (
            dx, dw, None, None, None, None, None, None, None, None, None, None, None, None,
            db, dq, dc, None,
        )


def chunked_topk_kd_loss(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    alpha: float = 0.7,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = False,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    quad_emb: Optional[torch.Tensor] = None,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    uniform_tail_bwd: bool = False,
    abkd_alpha: float = 0.7,
    abkd_beta: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked/Triton top-K KL divergence + CE loss without full [N, V] logits materialization.

    Args:
        hidden_emb: Student pre-projection embeddings (B, T, d_emb) or (N, d_emb).
        weight: Student tied vocab weight (V, d_emb).
        teacher_topk_idx: Teacher top-K token indices (..., K), int64.
        teacher_topk_logits: Teacher top-K raw logits or full-vocab logprobs (..., K).
        targets: Optional hard targets (...) for CE term and ignore_index masking.
        temperature: Softmax temperature T for KL divergence (scaled by T^2).
        alpha: Blend weight: loss = alpha * KL + (1 - alpha) * CE.
        chunk_size: Tokens per chunk for PyTorch fallback (default 1024).
        ignore_index: Target index to ignore (default -100).
        kl_mask: Optional bool mask (...) selecting positions with teacher logits.
        tail_bucket: If True, compute exact residual tail bucket instead of renormalizing
            top-K to 1.0 (active when `temperature == 1.0` with full-vocab logprobs, or
            when `teacher_logZ` is provided; falls back to top-K renormalization otherwise).
            Defaults to False here for backward compatibility with raw-logit callers;
            `train_kd.py` and `triton_topk_kd_loss` enable `tail_bucket=True` by default.
        teacher_logZ: Optional teacher full-vocab logsumexp(z_T / T) of shape (...).
            Must be computed at the SAME temperature as `temperature`; a logZ stored
            at a different temperature violates normalization (sum_v exp(lp_v/T - logZ) != 1).
        kl_mode: `"forward"`, `"skew"` (DistiLLM alpha-skew KL), `"reverse"` (reverse KL), or `"jsd"` (Jensen-Shannon divergence).
        skew_alpha: Mixture weight lambda in [0, 1) when `kl_mode="skew"`. DistiLLM
            (arXiv:2402.03898 sec 3.1) defines alpha-SKL(p, q) = D_KL(p || alpha*p +
            (1-alpha)*q) with p = teacher, so lambda is the paper's alpha and the
            gradient coefficient scales by (1 - lambda): larger lambda weakens KD
            toward exactly 0 at lambda -> 1. The paper's recommended value is 0.1
            (also the train_kd.py CLI default); the docs' "[0.5, 0.9]" range uses the
            complementary student-weight convention and maps to lambda in [0.1, 0.5].
            Recommended ablation values: {0.05, 0.1, 0.2, 0.35}.
        backend: `"auto"` (Triton L2-streaming kernel on CUDA when available, else chunked),
            `"triton"`, or `"chunked"`.
        quad_emb: Optional Quad-RBF head embedding (..., d_emb). When provided together
            with `weight_h2` and `c_det`, the student logits include the Signed Hermite-2
            Quad-RBF term `c_det * <q, w2_v>`. Uses the checkpointed chunked path
            (autograd handles dq and the dw chain rule through w2 = f(w) naturally).
        weight_h2: Optional precomputed Hermite-2 weight (V, d_emb) for the quad term.
        c_det: Optional scalar quad coefficient.
        z_loss_weight: Optional logit z-loss coefficient adding
            `z_w * mean_over_valid(logsumexp(z)^2)` on the UNSCALED (T=1) student
            logits to the returned total at FULL weight (not blended by `alpha`).
            Valid tokens are the CE-valid targets when `targets` is given, else the
            `kl_mask` positions, else all tokens.

    Returns:
        (total_loss, kl_loss, ce_loss)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd", "topk_forward", "abkd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', 'jsd', 'topk_forward', or 'abkd'."
        )
    if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
        raise ValueError(
            f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 (got {z_loss_weight})"
        )
    abkd_mode = kl_mode == "abkd"
    if abkd_mode and (float(abkd_alpha) <= 0.0 or float(abkd_beta) <= 0.0):
        raise ValueError(
            f"kl_mode='abkd' requires abkd_alpha > 0 and abkd_beta > 0, "
            f"got ({abkd_alpha}, {abkd_beta})"
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    mode = backend.lower()
    if mode not in ("auto", "triton", "chunked"):
        raise ValueError(f"Unknown kd backend {backend!r}. Expected 'auto', 'triton', or 'chunked'.")
    z_w = float(z_loss_weight)

    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    idx = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1])
    if idx.dtype != torch.long:
        idx = idx.long()
    t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
    t = targets.reshape(-1) if targets is not None else None
    km = kl_mask.reshape(-1).to(dtype=torch.bool, device=x.device) if kl_mask is not None else None
    t_logz = (
        teacher_logZ.reshape(-1).to(dtype=torch.float32, device=x.device)
        if teacher_logZ is not None
        else None
    )

    # Quad-RBF path: when quad_emb and c_det are provided, the student logits include
    # the Signed Hermite-2 Quad-RBF term c_det * <q, w2_v>. On CUDA with Triton the
    # fused L2-streaming KD kernel handles the quad term on the fly (w2 rebuilt from
    # the streamed W tiles + the tiny [D] w2_mean vector, DW2 chain rule fused
    # in-kernel), so no [chunk, V] fp32 logits and no [V, D] weight_h2 are
    # materialized. Otherwise fall back to the checkpointed chunked path, where
    # autograd handles dq and the dw chain rule through w2 = f(w) naturally.
    if quad_emb is not None and c_det is None:
        raise ValueError(
            "chunked_topk_kd_loss requires c_det when quad_emb is provided"
        )
    use_quad = quad_emb is not None and c_det is not None
    if use_quad:
        q = quad_emb.reshape(-1, quad_emb.shape[-1])
        if q.shape != x.shape:
            raise ValueError(
                f"quad_emb shape {tuple(q.shape)} != hidden_emb shape {tuple(x.shape)}"
            )
        if not isinstance(c_det, torch.Tensor):
            c_det = torch.tensor(float(c_det), dtype=torch.float32, device=x.device)

    N = x.shape[0]
    if N == 0:
        q_dep = q if use_quad else None
        c_dep = c_det if use_quad else None
        w2_dep = weight_h2 if use_quad else None
        z_tot = _zero_grad_loss((), x.device, x, weight, t_logits, bias, q_dep, w2_dep, c_dep)
        z_kl = _zero_grad_loss((), x.device, x, weight, t_logits, bias, q_dep, w2_dep, c_dep)
        z_ce = _zero_grad_loss((), x.device, x, weight, t_logits, bias, q_dep, w2_dep, c_dep)
        return z_tot, z_kl, z_ce
    if chunk_size <= 0:
        chunk_size = N

    teacher_needs_grad = t_logits.requires_grad or (
        t_logz is not None and t_logz.requires_grad
    )
    differentiable_weight_h2 = weight_h2 is not None and weight_h2.requires_grad

    if use_quad and not teacher_needs_grad and not differentiable_weight_h2 and not abkd_mode:
        # Fused Triton KD path with on-the-fly w2 (weight_h2 stays None; the kernel
        # computes the [D] w2_mean itself). Explicit backend="chunked" still forces
        # the checkpointed fallback below.
        if mode == "triton" and not should_use_triton_kd(x, weight, bias=bias):
            raise RuntimeError(
                "kd backend='triton' requires triton on CUDA with NO_FUSED_OPS!=1 and D <= 256 "
                "(and matching CUDA bias shape if provided)"
            )
        if mode == "triton" or (mode == "auto" and should_use_triton_kd(x, weight, bias=bias)):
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
                z_w,
                bool(uniform_tail_bwd),
            )
            total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
            return total, kl_mean, ce_mean

    if (
        use_quad
        and bool(uniform_tail_bwd)
        and not teacher_needs_grad
        and not differentiable_weight_h2
        and not abkd_mode
    ):
        kl_mean, ce_mean, z_mean = _UniformTailChunkedKDFunction.apply(
            x, weight, idx, t_logits, t, km, t_logz,
            float(temperature), float(alpha), int(chunk_size), int(ignore_index),
            bool(tail_bucket), str(kl_mode), float(skew_alpha),
            bias, q, c_det, z_w,
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
        return total, kl_mean, ce_mean

    if use_quad:
        # Checkpointed chunked fallback with quad logits; materialize w2
        # differentiably whenever weight requires grad so the chain rule flows
        # through autograd (even if the caller passed a detached cached weight_h2).
        if weight_h2 is None or (weight.requires_grad and not weight_h2.requires_grad):
            weight_h2 = quad_rbf_weight_h2(weight, q.dtype)
        # Checkpointed chunked path with quad logits (memory-efficient backward).
        if t is not None:
            V = weight.shape[0]
            ce_valid_all = (t != ignore_index) & (t >= 0) & (t < V)
            ce_denom = ce_valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
            kl_denom = (ce_valid_all & km).sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom
            z_denom = ce_denom
        else:
            ce_denom = torch.tensor(float(N), dtype=torch.float32, device=x.device).clamp(min=1.0)
            kl_denom = km.sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom
            z_denom = kl_denom

        total_kl = torch.zeros((), dtype=torch.float32, device=x.device)
        total_ce = torch.zeros((), dtype=torch.float32, device=x.device)
        total_z = torch.zeros((), dtype=torch.float32, device=x.device)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            kl_c, ce_c, z_c = checkpoint(
                _kd_chunk_loss,
                x[start:end],
                weight,
                idx[start:end],
                t_logits[start:end],
                t[start:end] if t is not None else None,
                temperature,
                alpha,
                ignore_index,
                km[start:end] if km is not None else None,
                tail_bucket,
                t_logz[start:end] if t_logz is not None else None,
                kl_mode,
                skew_alpha,
                bias,
                q[start:end],
                weight_h2,
                c_det,
                z_w,
                float(abkd_alpha),
                float(abkd_beta),
                use_reentrant=False,
            )
            total_kl = total_kl + kl_c
            total_ce = total_ce + ce_c
            total_z = total_z + z_c
        kl_mean = total_kl / kl_denom
        ce_mean = total_ce / ce_denom
        z_mean = total_z / z_denom
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
        return total, kl_mean, ce_mean

    if mode == "triton" and not abkd_mode:
        if teacher_needs_grad:
            raise RuntimeError(
                "kd backend='triton' does not support requires_grad teacher tensors "
                "(teacher_topk_logits / teacher_logZ)"
            )
        if not should_use_triton_kd(x, weight, bias=bias):
            raise RuntimeError(
                "kd backend='triton' requires triton on CUDA with NO_FUSED_OPS!=1 and D <= 256 "
                "(and matching CUDA bias shape if provided)"
            )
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
            None,
            None,
            z_w,
            bool(uniform_tail_bwd),
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
        return total, kl_mean, ce_mean

    if not teacher_needs_grad and not abkd_mode:
        if mode == "auto" and should_use_triton_kd(x, weight, bias=bias):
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
                None,
                None,
                z_w,
                bool(uniform_tail_bwd),
            )
            total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
            return total, kl_mean, ce_mean

        if bool(uniform_tail_bwd):
            kl_mean, ce_mean, z_mean = _UniformTailChunkedKDFunction.apply(
                x, weight, idx, t_logits, t, km, t_logz,
                float(temperature), float(alpha), int(chunk_size), int(ignore_index),
                bool(tail_bucket), str(kl_mode), float(skew_alpha),
                bias, None, None, z_w,
            )
            total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
            return total, kl_mean, ce_mean

        kl_mean, ce_mean, z_mean = _ChunkedTopKKDFunction.apply(
            x,
            weight,
            idx,
            t_logits,
            t,
            km,
            t_logz,
            float(temperature),
            float(alpha),
            int(chunk_size),
            int(ignore_index),
            bool(tail_bucket),
            str(kl_mode),
            float(skew_alpha),
            bias,
            z_w,
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
        return total, kl_mean, ce_mean

    if t is not None:
        V = weight.shape[0]
        ce_valid_all = (t != ignore_index) & (t >= 0) & (t < V)
        ce_denom = ce_valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
        kl_denom = (ce_valid_all & km).sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom
        z_denom = ce_denom
    else:
        ce_denom = torch.tensor(float(N), dtype=torch.float32, device=x.device).clamp(min=1.0)
        kl_denom = km.sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom
        z_denom = kl_denom

    total_kl = torch.zeros((), dtype=torch.float32, device=x.device)
    total_ce = torch.zeros((), dtype=torch.float32, device=x.device)
    total_z = torch.zeros((), dtype=torch.float32, device=x.device)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_c = x[start:end]
        idx_c = idx[start:end]
        tl_c = t_logits[start:end]
        t_c = t[start:end] if t is not None else None
        km_c = km[start:end] if km is not None else None
        tz_c = t_logz[start:end] if t_logz is not None else None

        if x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad):
            kl_c, ce_c, z_c = checkpoint(
                _kd_chunk_loss,
                x_c,
                weight,
                idx_c,
                tl_c,
                t_c,
                temperature,
                alpha,
                ignore_index,
                km_c,
                tail_bucket,
                tz_c,
                kl_mode,
                skew_alpha,
                bias,
                z_loss_weight=z_w,
                abkd_alpha=float(abkd_alpha),
                abkd_beta=float(abkd_beta),
                use_reentrant=False,
            )
        else:
            kl_c, ce_c, z_c = _kd_chunk_loss(
                x_c,
                weight,
                idx_c,
                tl_c,
                t_c,
                temperature,
                alpha,
                ignore_index,
                km_c,
                tail_bucket,
                tz_c,
                kl_mode,
                skew_alpha,
                bias,
                z_loss_weight=z_w,
                abkd_alpha=float(abkd_alpha),
                abkd_beta=float(abkd_beta),
            )
        total_kl = total_kl + kl_c
        total_ce = total_ce + ce_c
        total_z = total_z + z_c

    kl_mean = total_kl / kl_denom
    ce_mean = total_ce / ce_denom
    z_mean = total_z / z_denom
    total = alpha * kl_mean + (1.0 - alpha) * ce_mean + z_mean
    return total, kl_mean, ce_mean


def chunked_topk_kd_loss_multi(
    hidden_embs: torch.Tensor,
    weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    alpha: float = 0.7,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    kl_mask: Optional[torch.Tensor] = None,
    tail_bucket: bool = False,
    teacher_logZ: Optional[torch.Tensor] = None,
    kl_mode: str = "forward",
    skew_alpha: float = 0.5,
    backend: str = "auto",
    bias: Optional[torch.Tensor] = None,
    quad_embs: Optional[torch.Tensor] = None,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    z_loss_weight: float = 0.0,
    uniform_tail_bwd: bool = False,
    abkd_alpha: float = 0.7,
    abkd_beta: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-K KD + CE loss for E stacked exits sharing (weight, teacher top-K, targets).

    `hidden_embs` is [E, ..., D] and `quad_embs` (when the quad head is active) is
    likewise [E, ..., D]; quad is uniform across exits (all or none), matching how
    `train_kd.py` builds the exit lists. Returns (total [E], kl [E], ce [E]) fp32
    tensors, numerically identical to E independent `chunked_topk_kd_loss` calls.

    backend='auto'/'triton' dispatches to `triton_topk_kd_loss_multi` on CUDA with
    Triton (shared host-side prep, per-exit fused L2-streaming kernels); otherwise
    falls back to E exact chunked calls stacked into [E] tensors.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if kl_mode not in ("forward", "skew", "reverse", "jsd", "topk_forward", "abkd"):
        raise ValueError(
            f"Unknown kl_mode {kl_mode!r}. Expected 'forward', 'skew', 'reverse', 'jsd', 'topk_forward', or 'abkd'."
        )
    if kl_mode == "topk_forward" and float(z_loss_weight) != 0.0:
        raise ValueError(
            f"kl_mode='topk_forward' strictly requires z_loss_weight == 0.0 (got {z_loss_weight})"
        )
    abkd_mode = kl_mode == "abkd"
    if abkd_mode and (float(abkd_alpha) <= 0.0 or float(abkd_beta) <= 0.0):
        raise ValueError(
            f"kl_mode='abkd' requires abkd_alpha > 0 and abkd_beta > 0, "
            f"got ({abkd_alpha}, {abkd_beta})"
        )
    if not (0.0 <= skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in [0, 1), got {skew_alpha}")
    mode = backend.lower()
    if mode not in ("auto", "triton", "chunked"):
        raise ValueError(f"Unknown kd backend {backend!r}. Expected 'auto', 'triton', or 'chunked'.")
    z_w = float(z_loss_weight)

    E = hidden_embs.shape[0]
    x_all = hidden_embs.reshape(E, -1, hidden_embs.shape[-1])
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
    if (
        mode in ("auto", "triton")
        and not teacher_needs_grad
        and not per_exit_logz
        and not bool(uniform_tail_bwd)
        and not abkd_mode
    ):
        from triton_kd import should_use_triton_kd, triton_multi_quad_rbf_kd

        if mode == "triton" and not should_use_triton_kd(x_all[0], weight, bias=bias):
            raise RuntimeError(
                "kd backend='triton' requires triton on CUDA with NO_FUSED_OPS!=1 and D <= 256 "
                "(and matching CUDA bias shape if provided)"
            )
        if (mode == "triton" or should_use_triton_kd(x_all[0], weight, bias=bias)) and (
            weight_h2 is None or not weight_h2.requires_grad
        ):
            return triton_multi_quad_rbf_kd(
                x_all,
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
                quad_embs=q_all,
                c_det=c_det if use_quad else None,
                z_loss_weight=z_w,
            )

    # Chunked fallback: E exact independent calls stacked into [E] tensors.
    if x_all.shape[1] == 0:
        z_tot = _zero_grad_loss(
            (E,), x_all.device, x_all, weight, teacher_topk_logits, bias, q_all, weight_h2, c_det
        )
        z_kl = _zero_grad_loss(
            (E,), x_all.device, x_all, weight, teacher_topk_logits, bias, q_all, weight_h2, c_det
        )
        z_ce = _zero_grad_loss(
            (E,), x_all.device, x_all, weight, teacher_topk_logits, bias, q_all, weight_h2, c_det
        )
        return z_tot, z_kl, z_ce
    _per_exit_triton = False
    if (
        mode in ("auto", "triton")
        and not teacher_needs_grad
        and not abkd_mode
        and (weight_h2 is None or not weight_h2.requires_grad)
    ):
        from triton_kd import should_use_triton_kd

        _per_exit_triton = mode == "triton" or should_use_triton_kd(x_all[0], weight, bias=bias)
    if (
        use_quad
        and not _per_exit_triton
        and (weight_h2 is None or (weight.requires_grad and not weight_h2.requires_grad))
    ):
        weight_h2 = quad_rbf_weight_h2(weight, q_all.dtype)
    totals = []
    kls = []
    ces = []
    for e in range(E):
        tot_e, kl_e, ce_e = chunked_topk_kd_loss(
            x_all[e],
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
            teacher_logZ=(teacher_logZ[e] if per_exit_logz else teacher_logZ),
            kl_mode=kl_mode,
            skew_alpha=skew_alpha,
            backend=mode,
            bias=bias,
            quad_emb=q_all[e] if use_quad else None,
            weight_h2=weight_h2,
            c_det=c_det if use_quad else None,
            z_loss_weight=z_w,
            uniform_tail_bwd=bool(uniform_tail_bwd),
            abkd_alpha=float(abkd_alpha),
            abkd_beta=float(abkd_beta),
        )
        totals.append(tot_e)
        kls.append(kl_e)
        ces.append(ce_e)
    return torch.stack(totals), torch.stack(kls), torch.stack(ces)


def _topk_bucketed_masses(
    student_logits: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
    teacher_logZ: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bucketed (top-K + exact residual tail) teacher/student masses, fp32.

    Returns `(s_logp_k, t_logp_k, p_k, q_k, tau_t, q_s, valid_k)`:
      - `s_logp_k`, `t_logp_k` (N, K): student/teacher log-probs on the teacher top-K
        slots at `temperature` (renormalization-guard adjusted, see below).
      - `p_k`, `q_k` (N, K): teacher/student probabilities on the valid top-K slots
        (0 on padded/invalid slots).
      - `tau_t`, `q_s` (N,): exact residual tail masses `1 - sum_k p_k`, `1 - sum_k q_k`.
      - `valid_k` (N, K) bool: False on padded slots (log-prob <= -1e3).

    Teacher convention (mirrors `triton_kd.compute_topk_kd_stats`):
      - `teacher_logZ is None`: `teacher_topk_logprobs` must be full-vocab log-probs at
        T=1.0 and `temperature` must be 1.0. At any other temperature the teacher tail
        mass cannot be recovered from top-K T=1 log-probs, so we raise instead of
        silently renormalizing (which violates normalization and biases the loss).
      - `teacher_logZ` given: `teacher_topk_logprobs` are raw teacher logits and
        `teacher_logZ` must be `logsumexp(z_T / temperature)` at the SAME temperature
        (a logZ stored at a different temperature breaks normalization).

    Both sides get the same `sum(exp(lp)) > 1` fp-rounding guard (clamp the renorm at
    min 1.0), so bitwise-identical inputs give bitwise-identical bucketed masses and
    the divergences built on them are exactly 0 at student == teacher.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if teacher_logZ is None and abs(float(temperature) - 1.0) > 1e-12:
        raise ValueError(
            "teacher_logZ is required for temperature != 1.0: top-K log-probs stored at "
            "T=1.0 cannot be re-normalized at another temperature without violating "
            "normalization. Pass teacher_logZ = logsumexp(z_T / T) at the training "
            "temperature (or clamp the training temperature to the shard logz_temperature)."
        )
    idx = teacher_topk_idx.long()
    tl_f = teacher_topk_logprobs.float()
    inv_t = 1.0 / float(temperature)
    s_f = student_logits.float()
    s_scaled = s_f if abs(float(temperature) - 1.0) <= 1e-12 else s_f * inv_t
    if teacher_logZ is not None:
        # Raw-logit convention: mirror compute_topk_kd_stats (s_topk_logp =
        # s_topk_logits / T - logsumexp(z / T)) so a teacher_logZ computed with
        # torch.logsumexp at the same temperature gives bitwise-exact log-probs
        # when student logits == teacher logits.
        if tuple(teacher_logZ.shape) != tuple(student_logits.shape[:-1]):
            raise ValueError(
                f"teacher_logZ shape {tuple(teacher_logZ.shape)} must equal "
                f"student_logits.shape[:-1] {tuple(student_logits.shape[:-1])} "
                f"(per-token logsumexp at the training temperature)"
            )
        s_logp_k = s_scaled.gather(-1, idx) - torch.logsumexp(s_scaled, dim=-1).unsqueeze(-1)
        t_logp_k = tl_f * inv_t - teacher_logZ.float().unsqueeze(-1)
    else:
        # T=1 full-vocab log-prob convention: match F.log_softmax-produced teacher
        # log-probs bitwise when student logits == teacher logits.
        s_logp_k = F.log_softmax(s_scaled, dim=-1).gather(-1, idx)
        t_logp_k = tl_f
    valid_k = t_logp_k > -1e3

    p_raw = torch.where(valid_k, t_logp_k.exp(), torch.zeros_like(t_logp_k))
    m_t_raw = p_raw.sum(dim=-1)
    t_renorm = m_t_raw.clamp(min=1.0)
    p_k = p_raw / t_renorm.unsqueeze(-1)
    t_logp_k = t_logp_k - t_renorm.log().unsqueeze(-1)
    tau_t = (1.0 - m_t_raw.clamp(max=1.0)).clamp(min=0.0)

    q_raw = torch.where(valid_k, s_logp_k.exp(), torch.zeros_like(s_logp_k))
    m_s_raw = q_raw.sum(dim=-1)
    s_renorm = m_s_raw.clamp(min=1.0)
    q_k = q_raw / s_renorm.unsqueeze(-1)
    s_logp_k = s_logp_k - s_renorm.log().unsqueeze(-1)
    q_s = (1.0 - m_s_raw.clamp(max=1.0)).clamp(min=0.0)
    return s_logp_k, t_logp_k, p_k, q_k, tau_t, q_s, valid_k


def reverse_kl_topk_divergence(
    student_logits: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
    teacher_logZ: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Tail-bucket-exact reverse KL `D_KL(p_S || p_T)` per token, shape (N,), fp32, >= 0.

    Buckets are the valid teacher top-K slots plus ONE exact residual tail bucket, so
    the divergence is exactly 0 iff student and teacher agree on every top-K probability
    AND on the tail mass (no top-K renormalization bias), and strictly positive when
    the tail mass differs. It lower-bounds the full-vocab reverse KL (tail tokens are
    coarsened into a single bucket; log-sum inequality). Log-probs are floored at
    `log(eps)` so the result is always finite.
    """
    s_logp_k, t_logp_k, p_k, q_k, tau_t, q_s, valid_k = _topk_bucketed_masses(
        student_logits,
        teacher_topk_idx,
        teacher_topk_logprobs,
        temperature=temperature,
        teacher_logZ=teacher_logZ,
        eps=eps,
    )
    import math

    # Terms in fp64: near student == teacher the true divergence is second order in
    # the probability ratio (~1e-14 under fp32 input rounding), which fp32 ulp near
    # 1.0 (~6e-8) would swamp and leave randomly signed. fp64 keeps it strictly >= 0.
    log_eps = math.log(eps)
    s64 = s_logp_k.double()
    t64 = t_logp_k.double()
    q64 = q_k.double()
    diff_k = s64.clamp(min=log_eps) - t64.clamp(min=log_eps)
    term_k = torch.where(valid_k & (q64 > 0.0), q64 * diff_k, torch.zeros_like(q64))
    q_s64 = q_s.double()
    tau_t64 = tau_t.double()
    log_q_s = torch.log(q_s64.clamp(min=eps))
    log_tau_t = torch.log(tau_t64.clamp(min=eps))
    term_tail = torch.where(q_s64 > 0.0, q_s64 * (log_q_s - log_tau_t), torch.zeros_like(q_s64))
    return (term_k.sum(dim=-1) + term_tail).clamp(min=0.0).float()


def jsd_topk_divergence(
    student_logits: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    temperature: float = 1.0,
    teacher_logZ: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Tail-bucket-exact Jensen-Shannon divergence per token, shape (N,), fp32, >= 0.

    `JSD = 0.5 * KL(p_T || m) + 0.5 * KL(p_S || m)` with `m = 0.5 * (p_T + p_S)` computed
    per bucket (valid top-K slots + one exact residual tail bucket). Exactly 0 iff
    student and teacher agree on every top-K probability AND the tail mass; strictly
    positive when the tail mass differs. Each KL term uses `-a * log1p((m - a) / a)`,
    which is exactly 0 when `m == a` bitwise (fp: `0.5 * (x + x) == x` exactly), so
    student == teacher gives exactly 0.0 rather than fp noise.
    """
    s_logp_k, t_logp_k, p_k, q_k, tau_t, q_s, valid_k = _topk_bucketed_masses(
        student_logits,
        teacher_topk_idx,
        teacher_topk_logprobs,
        temperature=temperature,
        teacher_logZ=teacher_logZ,
        eps=eps,
    )

    def _kl_to_mix(a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        safe_a = torch.where(a > 0.0, a, torch.ones_like(a))
        ratio = (m - a) / safe_a
        return torch.where(a > 0.0, -a * torch.log1p(ratio), torch.zeros_like(a))

    # fp64 terms (see reverse_kl_topk_divergence): the near-equality residual is
    # second order (~1e-14) and must resolve against rounding noise.
    p64 = p_k.double()
    q64 = q_k.double()
    tau64 = tau_t.double()
    qs64 = q_s.double()
    m_k = 0.5 * (p64 + q64)
    m_tail = 0.5 * (tau64 + qs64)
    div = 0.5 * (
        (_kl_to_mix(p64, m_k) + _kl_to_mix(q64, m_k)).sum(dim=-1)
        + _kl_to_mix(tau64, m_tail)
        + _kl_to_mix(qs64, m_tail)
    )
    return div.clamp(min=0.0).float()


def abkd_topk_divergence(
    student_logits: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    alpha_ab: float = 0.7,
    beta_ab: float = 0.3,
    se_kd_keep_frac: float = 1.0,
    eps: float = 1e-7,
    temperature: float = 1.0,
    teacher_logZ: Optional[torch.Tensor] = None,
    return_per_token: bool = False,
) -> torch.Tensor:
    """Tail-bucket-exact ABKD alpha-beta divergence (arXiv:2505.04560 Def. 4.1), scalar mean.

    Buckets are the valid teacher top-K slots plus ONE residual tail bucket
    (previously p and q were renormalized over top-K only, ignoring tail mass -- the
    b1-style bias). Per bucket the bracket is evaluated directly in fp64 as
    `f(p, q) = a/(a+b) * p^(a+b) + b/(a+b) * q^(a+b) - p^a * q^b` (>= 0, = 0 iff
    p == q), so `D_ab = sum f / (a*b)`. Unlike factoring out `p^(a+b)`, the direct
    form keeps the `b/(a+b) * q^(a+b)` penalty and its student gradient when
    `p == 0` (peaked teacher tokens whose top-K captures ~all mass, so `tau_t == 0`)
    and when `0 < p < eps`. Bitwise-equal masses are masked to exact 0.0 (f is
    minimized at q == p, where the gradient is also 0).

    Tail bucket: the M = V - K residual tokens are assumed uniform
    (`p_j = tau_t / M`, `q_j = q_s / M`); by homogeneity of degree `a+b` their exact
    sum is `M^(1-(a+b)) * f(tau_t, q_s)`, so the tail term is scaled by
    `M^(1-(a+b))` (scale 1 when `a+b == 1`, the default 0.7+0.3). When `K == V` no
    tail tokens exist and the tail term is zeroed. This makes the bucketed
    divergence exactly equal to the full-vocab ABKD whenever the tail is uniform,
    for arbitrary `alpha_ab + beta_ab`.

    Interpolates smoothly between forward KL (alpha->1, beta->0) and
    mode-seeking mass allocation (alpha=0.7, beta=0.3 default for 50M-100M capacity-gap
    KD) with optional SE-KD top-p% teacher-entropy token filtering. Exactly 0 when
    student == teacher including tail mass; strictly positive when the tail mass
    differs. `temperature` / `teacher_logZ` follow `_topk_bucketed_masses`.
    """
    a = float(alpha_ab)
    b = float(beta_ab)
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"abkd_topk_divergence requires alpha_ab > 0 and beta_ab > 0, got ({a}, {b})")

    s_logp_k, t_logp_k, p_k, q_k, tau_t, q_s, valid_k = _topk_bucketed_masses(
        student_logits,
        teacher_topk_idx,
        teacher_topk_logprobs,
        temperature=temperature,
        teacher_logZ=teacher_logZ,
        eps=eps,
    )
    ab = a + b
    a_frac = a / ab
    b_frac = b / ab

    def _ab_terms(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        # Direct fp64 bracket (see docstring). pow inputs are floored at a
        # fp64-tiny value so exact zeros give finite (zero) gradients instead of
        # inf * 0 = nan; the floor never alters real fp32-sourced masses
        # (>= ~1e-45 or exactly 0).
        tiny = 1e-300
        p64 = p.double()
        q64 = q.double()
        p_pow = p64.clamp(min=tiny)
        q_pow = q64.clamp(min=tiny)
        cross = p_pow.pow(a) * q_pow.pow(b)
        term = a_frac * p_pow.pow(ab) + b_frac * q_pow.pow(ab) - cross
        return torch.where(p64 == q64, torch.zeros_like(term), term)

    term_k = _ab_terms(p_k, q_k)
    term_tail = _ab_terms(tau_t, q_s)
    # Uniform-tail exactness for arbitrary a+b (see docstring): the M = V - K
    # residual tokens sum to M^(1-(a+b)) * f(tau_t, q_s). K == V means no tail
    # tokens exist, so the (fp-rounding-only) tail term is zeroed.
    V = student_logits.shape[-1]
    K = teacher_topk_idx.shape[-1]
    M = V - K
    if M > 0:
        term_tail = term_tail * (float(M) ** (1.0 - ab))
    else:
        term_tail = torch.zeros_like(term_tail)
    div_per_tok = ((term_k.sum(dim=-1) + term_tail) / (a * b)).clamp(min=0.0)

    if return_per_token:
        if 0.0 < se_kd_keep_frac < 1.0:
            raise ValueError(
                "return_per_token=True is incompatible with se_kd_keep_frac in (0, 1)"
            )
        return div_per_tok
    if 0.0 < se_kd_keep_frac < 1.0 and div_per_tok.numel() > 1:
        import math

        # Teacher entropy over the full bucketed distribution (top-K + tail bucket).
        p64 = p_k.double()
        tau64 = tau_t.double()
        ent = -(
            (p64 * p64.clamp(min=eps).log()).sum(dim=-1)
            + tau64 * tau64.clamp(min=eps).log()
        ).reshape(-1)
        flat_div = div_per_tok.reshape(-1)
        k_keep = max(1, int(math.ceil(flat_div.numel() * float(se_kd_keep_frac))))
        _, top_i = torch.topk(ent, k_keep, largest=True, sorted=False)
        return flat_div[top_i].mean().float()
    return div_per_tok.mean().float()
