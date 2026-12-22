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
    has_triton_ce,
    triton_dual_linear_cross_entropy,
    triton_linear_cross_entropy,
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
    """Exact chunked linear projection + cross-entropy with O(chunk_size * V) memory."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        # x: (N, D), weight: (V, D), targets: (N,)
        N = x.shape[0]
        device = x.device
        if N == 0:
            denom = torch.ones((), dtype=torch.float32, device=device)
            ctx.save_for_backward(x, weight, targets, denom)
            ctx.chunk_size = max(1, int(chunk_size))
            ctx.ignore_index = int(ignore_index)
            return torch.zeros((), dtype=torch.float32, device=device)

        cs = max(1, int(chunk_size))
        mm_dtype = _matmul_dtype(x, weight)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            for start in range(0, N, cs):
                end = min(start + cs, N)
                x_c = x[start:end]
                t_c = targets[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm).float()
                loss_c = F.cross_entropy(
                    logits_c, t_c, ignore_index=ignore_index, reduction="sum"
                )
                del logits_c
                total_loss = total_loss + loss_c

            valid_count = (targets != ignore_index).sum().to(dtype=torch.float32)
            denom = valid_count.clamp(min=1.0)

        ctx.save_for_backward(x, weight, targets, denom)
        ctx.chunk_size = cs
        ctx.ignore_index = int(ignore_index)

        return total_loss / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, targets, denom = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index

        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )
        N = x.shape[0]
        if N == 0 or (grad_x is None and grad_w_acc is None):
            grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
            return grad_x, grad_w, None, None, None

        mm_dtype = _matmul_dtype(x, weight)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            scale = grad_output.float() / denom

            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                t_c = targets[start:end]
                mask = t_c != ignore_index
                safe_t = t_c.masked_fill(~mask, 0)
                mask_f = mask.to(dtype=torch.float32).unsqueeze(-1)

                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm).float()
                probs_c = F.softmax(logits_c, dim=-1)
                del logits_c

                # dL/dlogits = (probs - one_hot(target)) * mask; defer `scale` to fp32
                # after the low-precision matmul so fp16 does not underflow when denom is large.
                probs_c.scatter_add_(1, safe_t.unsqueeze(1), -mask_f)
                probs_c.mul_(mask_f)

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

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        return grad_x, grad_w, None, None, None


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

    Returns:
        Scalar mean cross-entropy loss over non-ignored tokens.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)
    mode = backend.lower()

    if mode == "triton":
        if x.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        return triton_linear_cross_entropy(x, weight, t, ignore_index=int(ignore_index))
    if mode == "chunked":
        cs = int(chunk_size) if chunk_size > 0 else max(1, x.shape[0])
        return _ChunkedLinearCEFunction.apply(x, weight, t, cs, int(ignore_index))
    if mode == "liger":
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
        return triton_linear_cross_entropy(x, weight, t, ignore_index=int(ignore_index))

    if _should_use_liger(x, weight, use_liger):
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
        use_cce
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
    return _ChunkedLinearCEFunction.apply(x, weight, t, int(chunk_size), int(ignore_index))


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
    x1 = hidden_emb_1.reshape(-1, hidden_emb_1.shape[-1])
    if mode == "triton":
        if x1.is_cuda and not has_triton_ce():
            raise RuntimeError("ce_backend='triton' requires triton on CUDA")
        return triton_dual_linear_cross_entropy(
            hidden_emb_1, hidden_emb_2, weight, targets, ignore_index=int(ignore_index)
        )
    if mode == "auto" and _should_use_triton_ce(x1, weight):
        return triton_dual_linear_cross_entropy(
            hidden_emb_1, hidden_emb_2, weight, targets, ignore_index=int(ignore_index)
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
    )
    return loss_1, loss_2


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (kl_sum, ce_sum) for a single token chunk."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    mm_dtype = _matmul_dtype(x_c, weight)
    with torch.amp.autocast(device_type=x_c.device.type, enabled=False):
        x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        logits_c = F.linear(x_mm, w_mm).float()  # (C, V)

        # Full-vocab normalized student log-probs on teacher's top-K indices
        inv_t = 1.0 / temperature
        if temperature == 1.0:
            log_z_s = torch.logsumexp(logits_c, dim=-1, keepdim=True)
            s_topk_logp = logits_c.gather(-1, topk_idx_c) - log_z_s
        else:
            s_scaled = logits_c * inv_t
            log_z_s = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
            s_topk_logp = s_scaled.gather(-1, topk_idx_c) - log_z_s
            del s_scaled

        t_scaled = topk_logits_c.float() * inv_t
        t_logp = F.log_softmax(t_scaled, dim=-1)
        t_probs = t_logp.exp()

        kl_per_tok = (t_probs * (t_logp - s_topk_logp)).sum(dim=-1) * (temperature * temperature)

        if targets_c is not None:
            ce_valid = targets_c != ignore_index
            kl_valid = (ce_valid & kl_mask_c) if kl_mask_c is not None else ce_valid
            kl_sum = (kl_per_tok * kl_valid.float()).sum()
            if alpha < 1.0:
                ce_sum = F.cross_entropy(
                    logits_c, targets_c, ignore_index=ignore_index, reduction="sum"
                )
            else:
                ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)
        else:
            if kl_mask_c is not None:
                kl_sum = (kl_per_tok * kl_mask_c.float()).sum()
            else:
                kl_sum = kl_per_tok.sum()
            ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)

    return kl_sum, ce_sum


class _ChunkedTopKKDFunction(torch.autograd.Function):
    """Exact analytic chunked top-K KL + CE loss with O(chunk_size * V) transient memory.

    Eliminates per-chunk autograd checkpoint tapes and redundant forward/cross_entropy
    materializations during backward, cutting transient peak memory ~3-4x vs
    `checkpoint(_kd_chunk_loss)` while remaining mathematically exact.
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
        temperature: float,
        alpha: float,
        chunk_size: int,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if topk_logits.requires_grad:
            raise ValueError("_ChunkedTopKKDFunction does not support topk_logits.requires_grad=True")

        N = x.shape[0]
        device = x.device
        cs = max(1, int(chunk_size))
        if N == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            denom = torch.ones((), dtype=torch.float32, device=device)
            empty_probs = torch.empty_like(topk_logits, dtype=torch.float32)
            ctx.save_for_backward(x, weight, topk_idx, empty_probs, targets, kl_mask, denom, denom)
            ctx.temperature = float(temperature)
            ctx.alpha = float(alpha)
            ctx.chunk_size = cs
            ctx.ignore_index = int(ignore_index)
            return zero, zero.clone()

        mm_dtype = _matmul_dtype(x, weight)
        inv_t = 1.0 / temperature
        t2 = temperature * temperature

        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            # Precompute teacher top-K log-probs and probs once on tiny (N, K) tensor.
            t_logp = F.log_softmax(topk_logits.float() * inv_t, dim=-1)
            t_probs = t_logp.exp()

            total_kl = torch.zeros((), dtype=torch.float32, device=device)
            total_ce = torch.zeros((), dtype=torch.float32, device=device)
            has_targets = targets is not None
            has_kl_mask = kl_mask is not None
            need_ce = has_targets and (alpha < 1.0)

            for start in range(0, N, cs):
                end = min(start + cs, N)
                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm).float()

                if temperature == 1.0:
                    log_z_s = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                    s_topk_logp = logits_c.gather(-1, topk_idx[start:end]) - log_z_s
                else:
                    s_scaled = logits_c * inv_t
                    log_z_s = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
                    s_topk_logp = s_scaled.gather(-1, topk_idx[start:end]) - log_z_s
                    del s_scaled

                kl_per_tok = (
                    t_probs[start:end] * (t_logp[start:end] - s_topk_logp)
                ).sum(dim=-1) * t2
                if has_targets:
                    t_c = targets[start:end]
                    ce_valid = t_c != ignore_index
                    kl_valid = (ce_valid & kl_mask[start:end]) if has_kl_mask else ce_valid
                    total_kl = total_kl + (kl_per_tok * kl_valid.float()).sum()
                    if need_ce:
                        total_ce = total_ce + F.cross_entropy(
                            logits_c, t_c, ignore_index=ignore_index, reduction="sum"
                        )
                else:
                    if has_kl_mask:
                        total_kl = total_kl + (kl_per_tok * kl_mask[start:end].float()).sum()
                    else:
                        total_kl = total_kl + kl_per_tok.sum()
                del logits_c

            if has_targets:
                ce_valid_all = targets != ignore_index
                ce_denom = ce_valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
                if has_kl_mask:
                    kl_denom = (ce_valid_all & kl_mask).sum().to(dtype=torch.float32).clamp(min=1.0)
                else:
                    kl_denom = ce_denom
            else:
                ce_denom = torch.tensor(float(N), dtype=torch.float32, device=device).clamp(min=1.0)
                if has_kl_mask:
                    kl_denom = kl_mask.sum().to(dtype=torch.float32).clamp(min=1.0)
                else:
                    kl_denom = ce_denom

        ctx.save_for_backward(x, weight, topk_idx, t_probs, targets, kl_mask, kl_denom, ce_denom)
        ctx.temperature = float(temperature)
        ctx.alpha = float(alpha)
        ctx.chunk_size = cs
        ctx.ignore_index = int(ignore_index)

        return total_kl / kl_denom, total_ce / ce_denom

    @staticmethod
    def backward(ctx, grad_kl: Optional[torch.Tensor], grad_ce: Optional[torch.Tensor]):
        x, weight, topk_idx, t_probs, targets, kl_mask, kl_denom, ce_denom = ctx.saved_tensors
        temperature = ctx.temperature
        alpha = ctx.alpha
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index

        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )
        N = x.shape[0]
        if N == 0 or (grad_x is None and grad_w_acc is None) or (grad_kl is None and grad_ce is None):
            grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
            return grad_x, grad_w, None, None, None, None, None, None, None, None

        mm_dtype = _matmul_dtype(x, weight)
        inv_t = 1.0 / temperature
        has_targets = targets is not None
        has_kl_mask = kl_mask is not None
        need_ce = has_targets and (alpha < 1.0) and (grad_ce is not None)
        need_kl = grad_kl is not None
        zero_f = torch.zeros((), dtype=torch.float32, device=x.device)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
            kl_scale = (grad_kl.float() * (temperature / kl_denom)) if need_kl else zero_f
            ce_scale = (grad_ce.float() / ce_denom) if need_ce else zero_f
            # Factor out max_s in fp32 so g_logits stays O(1) before casting to fp16/bf16
            # (prevents fp16 underflow when denom is large).
            max_s = torch.maximum(kl_scale.abs(), ce_scale.abs()).clamp(min=1e-30)
            rel_kl = kl_scale / max_s
            rel_ce = ce_scale / max_s

            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                x_c = x[start:end]
                x_mm = x_c if x_c.dtype == mm_dtype else x_c.to(mm_dtype)
                logits_c = F.linear(x_mm, w_mm).float()

                if has_targets:
                    t_c = targets[start:end]
                    ce_mask = t_c != ignore_index
                    ce_mask_f = ce_mask.to(dtype=torch.float32).unsqueeze(-1)
                    kl_mask_f = (
                        (ce_mask & kl_mask[start:end]).to(dtype=torch.float32).unsqueeze(-1)
                        if has_kl_mask
                        else ce_mask_f
                    )
                    safe_t = t_c.masked_fill(~ce_mask, 0)
                elif has_kl_mask:
                    kl_mask_f = kl_mask[start:end].to(dtype=torch.float32).unsqueeze(-1)

                if temperature == 1.0:
                    p_s_t = F.softmax(logits_c, dim=-1)
                    del logits_c
                    if need_ce:
                        if need_kl:
                            g_logits = p_s_t * (kl_mask_f * rel_kl + ce_mask_f * rel_ce)
                            del p_s_t
                            g_logits.scatter_add_(
                                1, topk_idx[start:end], -t_probs[start:end] * (kl_mask_f * rel_kl)
                            )
                        else:
                            g_logits = p_s_t * (ce_mask_f * rel_ce)
                            del p_s_t
                        g_logits.scatter_add_(
                            1, safe_t.unsqueeze(1), -(ce_mask_f * rel_ce)
                        )
                    else:
                        g_logits = p_s_t
                        g_logits.scatter_add_(1, topk_idx[start:end], -t_probs[start:end])
                        g_logits.mul_(kl_mask_f * rel_kl if (has_targets or has_kl_mask) else rel_kl)
                else:
                    if need_ce and need_kl:
                        p_s_t = F.softmax(logits_c * inv_t, dim=-1)
                        g_logits = F.softmax(logits_c, dim=-1)
                        del logits_c
                        g_logits.scatter_add_(1, safe_t.unsqueeze(1), -ce_mask_f)
                        g_logits.mul_(ce_mask_f * rel_ce)
                        p_s_t.scatter_add_(1, topk_idx[start:end], -t_probs[start:end])
                        p_s_t.mul_(kl_mask_f * rel_kl)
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
                        g_logits = p_s_t
                        g_logits.scatter_add_(1, topk_idx[start:end], -t_probs[start:end])
                        g_logits.mul_(kl_mask_f * rel_kl if (has_targets or has_kl_mask) else rel_kl)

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

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        return grad_x, grad_w, None, None, None, None, None, None, None, None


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked top-K KL divergence + CE loss with O(chunk_size * V) peak memory.

    Args:
        hidden_emb: Student pre-projection embeddings (B, T, d_emb) or (N, d_emb).
        weight: Student tied vocab weight (V, d_emb).
        teacher_topk_idx: Teacher top-K token indices (..., K), int64.
        teacher_topk_logits: Teacher top-K raw logits or logprobs (..., K).
        targets: Optional hard targets (...) for CE term and ignore_index masking.
        temperature: Softmax temperature T for KL divergence (scaled by T^2).
        alpha: Blend weight: loss = alpha * KL + (1 - alpha) * CE.
        chunk_size: Tokens per chunk (default 1024).
        ignore_index: Target index to ignore (default -100).
        kl_mask: Optional bool mask (...) selecting positions with teacher logits
            (e.g. stride=2 even tokens) while keeping full-token CE over all valid `targets`.

    Returns:
        (total_loss, kl_loss, ce_loss)
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    idx = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1])
    if idx.dtype != torch.long:
        idx = idx.long()
    t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
    t = targets.reshape(-1) if targets is not None else None
    km = kl_mask.reshape(-1).to(dtype=torch.bool, device=x.device) if kl_mask is not None else None

    N = x.shape[0]
    if N == 0:
        zero = torch.zeros((), dtype=torch.float32, device=x.device)
        return zero, zero.clone(), zero.clone()
    if chunk_size <= 0:
        chunk_size = N

    if not t_logits.requires_grad:
        kl_mean, ce_mean = _ChunkedTopKKDFunction.apply(
            x,
            weight,
            idx,
            t_logits,
            t,
            km,
            float(temperature),
            float(alpha),
            int(chunk_size),
            int(ignore_index),
        )
        total = alpha * kl_mean + (1.0 - alpha) * ce_mean
        return total, kl_mean, ce_mean

    if t is not None:
        ce_valid_all = t != ignore_index
        ce_denom = ce_valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
        kl_denom = (ce_valid_all & km).sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom
    else:
        ce_denom = torch.tensor(float(N), dtype=torch.float32, device=x.device).clamp(min=1.0)
        kl_denom = km.sum().to(dtype=torch.float32).clamp(min=1.0) if km is not None else ce_denom

    total_kl = torch.zeros((), dtype=torch.float32, device=x.device)
    total_ce = torch.zeros((), dtype=torch.float32, device=x.device)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_c = x[start:end]
        idx_c = idx[start:end]
        tl_c = t_logits[start:end]
        t_c = t[start:end] if t is not None else None
        km_c = km[start:end] if km is not None else None

        if x.requires_grad or weight.requires_grad:
            kl_c, ce_c = checkpoint(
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
                use_reentrant=False,
            )
        else:
            kl_c, ce_c = _kd_chunk_loss(
                x_c, weight, idx_c, tl_c, t_c, temperature, alpha, ignore_index, km_c
            )
        total_kl = total_kl + kl_c
        total_ce = total_ce + ce_c

    kl_mean = total_kl / kl_denom
    ce_mean = total_ce / ce_denom
    total = alpha * kl_mean + (1.0 - alpha) * ce_mean
    return total, kl_mean, ce_mean
