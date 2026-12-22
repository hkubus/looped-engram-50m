"""Optimizers for looped-engram-50m: AdamW and hybrid Muon + AdamW.

Muon (MomentUm Orthogonalized by Newton-schulz) is applied to 2D transformer
hidden weight matrices, while AdamW handles embeddings, Engram tables, norms,
biases, 1D parameters, and 3D Conv1D / loop-scale tensors.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a 2D matrix via 5-step quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bf16 on CUDA for speed, fp32 on CPU for accuracy/support.
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(dtype=G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Single-object hybrid optimizer: Muon for 2D hidden matrices, AdamW for everything else.

    Because this subclasses torch.optim.Optimizer directly, it works seamlessly with
    torch.amp.GradScaler, checkpoint state_dict save/load, and LR schedulers.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        lr: float = 6e-4,
        muon_lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        raise ValueError(f"Muon group received non-2D param with shape {tuple(p.shape)}")
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # Moonlight / Kimi RMS-matched aspect scaling
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    step = state["step"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1 ** step
                    bias_c2 = 1.0 - beta2 ** step
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                    step_size = lr / bias_c1
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def _is_embedding_or_non_muon_2d(name: str) -> bool:
    return (
        name.startswith("engram_table.")
        or name.startswith("tok_emb.")
        or name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("loop_step_emb.")
    )


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 2e-3,
    weight_decay: float = 0.1,
    muon_weight_decay: float = 0.03,
    engram_lr_mult: float = 5.0,
    engram_weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    muon_momentum: float = 0.95,
    use_fused_adamw: bool = False,
) -> torch.optim.Optimizer:
    """Build either AdamW or Muon+AdamW hybrid optimizer with clean param groups.

    Every param group stores `base_lr` so LR schedules can scale each group uniformly.
    """
    opt_name = optimizer_name.lower()
    if opt_name == "adamw":
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        engram_table_params: list[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("engram_table."):
                engram_table_params.append(p)
            elif p.ndim < 2 or name.endswith(".bias") or "norm" in name or "scales" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        groups: list[dict[str, Any]] = [
            {
                "name": "backbone_decay",
                "params": decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": weight_decay,
            },
            {
                "name": "backbone_no_decay",
                "params": no_decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": 0.0,
            },
        ]
        if engram_table_params:
            groups.append(
                {
                    "name": "engram_tables",
                    "params": engram_table_params,
                    "lr": lr * engram_lr_mult,
                    "base_lr": lr * engram_lr_mult,
                    "weight_decay": engram_weight_decay,
                }
            )
        return torch.optim.AdamW(
            groups,
            betas=betas,
            eps=eps,
            fused=(use_fused_adamw and torch.cuda.is_available()),
        )

    if opt_name == "muon":
        muon_params: list[nn.Parameter] = []
        adam_decay_params: list[nn.Parameter] = []
        adam_no_decay_params: list[nn.Parameter] = []
        engram_table_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("engram_table."):
                engram_table_params.append(p)
            elif p.ndim == 2 and not _is_embedding_or_non_muon_2d(name):
                muon_params.append(p)
            elif p.ndim < 2 or name.endswith(".bias") or "norm" in name or "scales" in name:
                adam_no_decay_params.append(p)
            else:
                adam_decay_params.append(p)

        groups = []
        if muon_params:
            groups.append(
                {
                    "name": "muon_2d",
                    "params": muon_params,
                    "lr": muon_lr,
                    "base_lr": muon_lr,
                    "weight_decay": muon_weight_decay,
                    "use_muon": True,
                    "momentum": muon_momentum,
                }
            )
        if adam_decay_params:
            groups.append(
                {
                    "name": "adamw_decay",
                    "params": adam_decay_params,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                }
            )
        if adam_no_decay_params:
            groups.append(
                {
                    "name": "adamw_no_decay",
                    "params": adam_no_decay_params,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        if engram_table_params:
            groups.append(
                {
                    "name": "engram_tables",
                    "params": engram_table_params,
                    "lr": lr * engram_lr_mult,
                    "base_lr": lr * engram_lr_mult,
                    "weight_decay": engram_weight_decay,
                    "use_muon": False,
                }
            )
        return MuonAdamW(
            groups,
            lr=lr,
            muon_lr=muon_lr,
            momentum=muon_momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unknown optimizer {optimizer_name!r}. Expected 'adamw' or 'muon'.")
