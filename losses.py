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


def has_liger_kernel() -> bool:
    return _liger_flce is not None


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
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        valid_count = 0

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            x_c = x[start:end]
            t_c = targets[start:end]
            mask = t_c != ignore_index
            n_valid = int(mask.sum().item())
            if n_valid == 0:
                continue
            logits_c = F.linear(x_c.float(), weight.float()).float()
            loss_c = F.cross_entropy(
                logits_c, t_c, ignore_index=ignore_index, reduction="sum"
            )
            total_loss = total_loss + loss_c
            valid_count += n_valid

        ctx.save_for_backward(x, weight, targets)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.valid_count = valid_count

        if valid_count == 0:
            return total_loss
        return total_loss / float(valid_count)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        valid_count = ctx.valid_count

        grad_x = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.needs_input_grad[1]
            else None
        )

        if valid_count == 0:
            grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
            return grad_x, grad_w, None, None, None

        scale = grad_output.float() / float(valid_count)
        N = x.shape[0]

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            t_c = targets[start:end]
            mask = t_c != ignore_index
            if not bool(mask.any().item()):
                continue
            x_c = x[start:end]
            logits_c = F.linear(x_c.float(), weight.float()).float()
            probs_c = F.softmax(logits_c, dim=-1)

            # dL/dlogits = (probs - one_hot(target)) * mask * scale
            valid_idx = mask.nonzero(as_tuple=False).squeeze(-1)
            probs_c[valid_idx, t_c[valid_idx]] -= 1.0
            probs_c = probs_c * mask.unsqueeze(-1).float() * scale

            if grad_x is not None:
                grad_x[start:end] = (probs_c @ weight.float()).to(x.dtype)
            if grad_w_acc is not None:
                grad_w_acc.addmm_(probs_c.t(), x_c.float())

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        return grad_x, grad_w, None, None, None


def _should_use_liger(x: torch.Tensor, weight: torch.Tensor, use_liger: bool) -> bool:
    """Skip liger_kernel when weight.shape[1] < 256.

    Factorized embeddings (d_emb=64) hit Liger's chunk_size=16 launch cliff (~65k
    kernel launches/step), whereas our chunked CE runs at chunk_size=1024 cleanly.
    """
    return (
        use_liger
        and _liger_flce is not None
        and x.is_cuda
        and weight.shape[1] >= 256
    )


def chunked_linear_cross_entropy(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    use_liger: bool = True,
) -> torch.Tensor:
    """Compute exact cross-entropy from pre-projection embeddings without full [N, V] logits.

    Args:
        hidden_emb: Tensor of shape (..., D), e.g. (B, T, d_emb).
        weight: Vocabulary projection weight of shape (V, D) (tied tok_emb.weight).
        targets: Target token IDs of shape (...) matching hidden_emb[:-1].
        chunk_size: Number of tokens per chunk (default 1024).
        ignore_index: Target index to ignore (default -100).
        use_liger: Use liger_kernel fused linear CE when available on CUDA.

    Returns:
        Scalar mean cross-entropy loss over non-ignored tokens.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)

    if _should_use_liger(x, weight, use_liger):
        # Liger expects (N, D), weight (V, D), target (N,)
        return _liger_flce(
            weight=weight,
            input=x.contiguous(),
            target=t.contiguous(),
            ignore_index=ignore_index,
        )

    if chunk_size <= 0:
        chunk_size = x.shape[0]
    return _ChunkedLinearCEFunction.apply(x, weight, t, int(chunk_size), int(ignore_index))


def _kd_chunk_loss(
    x_c: torch.Tensor,
    weight: torch.Tensor,
    topk_idx_c: torch.Tensor,
    topk_logits_c: torch.Tensor,
    targets_c: Optional[torch.Tensor],
    temperature: float,
    alpha: float,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (kl_sum, ce_sum) for a single token chunk."""
    logits_c = F.linear(x_c.float(), weight.float()).float()  # (C, V)

    # Full-vocab normalized student log-probs on teacher's top-K indices
    inv_t = 1.0 / temperature
    s_scaled = logits_c * inv_t
    log_z_s = torch.logsumexp(s_scaled, dim=-1, keepdim=True)
    s_topk_logp = s_scaled.gather(-1, topk_idx_c) - log_z_s

    t_scaled = topk_logits_c.float() * inv_t
    t_logp = F.log_softmax(t_scaled, dim=-1)
    t_probs = t_logp.exp()

    kl_per_tok = (t_probs * (t_logp - s_topk_logp)).sum(dim=-1) * (temperature * temperature)

    if targets_c is not None:
        mask = (targets_c != ignore_index).float()
        kl_sum = (kl_per_tok * mask).sum()
        if alpha < 1.0:
            ce_sum = F.cross_entropy(
                logits_c, targets_c, ignore_index=ignore_index, reduction="sum"
            )
        else:
            ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)
    else:
        kl_sum = kl_per_tok.sum()
        ce_sum = torch.zeros((), dtype=torch.float32, device=x_c.device)

    return kl_sum, ce_sum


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked top-K KL divergence + CE loss with O(chunk_size * V) peak memory.

    Args:
        hidden_emb: Student pre-projection embeddings (B, T, d_emb) or (N, d_emb).
        weight: Student tied vocab weight (V, d_emb).
        teacher_topk_idx: Teacher top-K token indices (..., K), int64.
        teacher_topk_logits: Teacher top-K raw logits (..., K).
        targets: Optional hard targets (...) for CE term and ignore_index masking.
        temperature: Softmax temperature T for KL divergence (scaled by T^2).
        alpha: Blend weight: loss = alpha * KL + (1 - alpha) * CE.
        chunk_size: Tokens per chunk (default 1024).
        ignore_index: Target index to ignore (default -100).

    Returns:
        (total_loss, kl_loss, ce_loss)
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    idx = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1])
    t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
    t = targets.reshape(-1) if targets is not None else None

    N = x.shape[0]
    if chunk_size <= 0:
        chunk_size = N

    if t is not None:
        valid_count = int((t != ignore_index).sum().item())
    else:
        valid_count = N

    if valid_count == 0:
        zero = x.sum() * 0.0
        return zero, zero, zero

    total_kl = torch.zeros((), dtype=torch.float32, device=x.device)
    total_ce = torch.zeros((), dtype=torch.float32, device=x.device)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_c = x[start:end]
        idx_c = idx[start:end]
        tl_c = t_logits[start:end]
        t_c = t[start:end] if t is not None else None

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
                use_reentrant=False,
            )
        else:
            kl_c, ce_c = _kd_chunk_loss(
                x_c, weight, idx_c, tl_c, t_c, temperature, alpha, ignore_index
            )
        total_kl = total_kl + kl_c
        total_ce = total_ce + ce_c

    kl_mean = total_kl / float(valid_count)
    ce_mean = total_ce / float(valid_count)
    total = alpha * kl_mean + (1.0 - alpha) * ce_mean
    return total, kl_mean, ce_mean
