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
from torch.optim import _functional as opt_F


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
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a, alpha=1.0)
    if transposed:
        X = X.t()
    return X.to(dtype=G.dtype)


def zeropower_via_newtonschulz5_batched(
    G_batch: torch.Tensor, steps: int = 5
) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz over a stack of same-shape 2D matrices.

    Expects G_batch of shape (B, M, N) with M <= N (caller orients tall matrices).
    Uses fused bmm/baddbmm so small transformer weights saturate GPU SMs.
    """
    assert G_batch.ndim == 3 and G_batch.size(1) <= G_batch.size(2)
    a, b, c = (3.4445, -4.7750, 2.0315)
    work_dtype = torch.bfloat16 if G_batch.is_cuda else torch.float32
    X = G_batch.to(dtype=work_dtype)
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X.to(dtype=G_batch.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Single-object hybrid optimizer: Muon for 2D hidden matrices, AdamW for everything else.

    Because this subclasses torch.optim.Optimizer directly, it works seamlessly with
    torch.amp.GradScaler, checkpoint state_dict save/load, and LR schedulers.

    Performance features:
      - Batched Newton-Schulz (`zeropower_via_newtonschulz5_batched`) grouped by
        canonical shape (min(M, N), max(M, N)) so all same-shape transformer matrices
        run together in fused cuBLAS bmm/baddbmm calls.
      - Foreach momentum/weight-decay/update ops for Muon groups.
      - Native PyTorch fused CUDA AdamW (or foreach CPU AdamW) for non-Muon groups
        including the 100M-param Engram embedding tables.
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
        use_fused_adamw: bool = True,
        batched_ns: bool = True,
        compile_ns: bool = False,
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
        self.use_fused_adamw = bool(use_fused_adamw)
        self.batched_ns = bool(batched_ns)
        self._ns_batched_fn = (
            torch.compile(zeropower_via_newtonschulz5_batched)
            if (compile_ns and torch.cuda.is_available())
            else zeropower_via_newtonschulz5_batched
        )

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

                active_params: list[torch.Tensor] = []
                active_grads: list[torch.Tensor] = []
                active_bufs: list[torch.Tensor] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        raise ValueError(
                            f"Muon group received non-2D param with shape {tuple(p.shape)}"
                        )
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    active_params.append(p)
                    active_grads.append(g)
                    active_bufs.append(state["momentum_buffer"])

                if not active_params:
                    continue

                # Foreach momentum update & decoupled weight decay
                torch._foreach_mul_(active_bufs, momentum)
                torch._foreach_add_(active_bufs, active_grads)
                updates = (
                    torch._foreach_add(active_grads, active_bufs, alpha=momentum)
                    if nesterov
                    else active_bufs
                )
                if wd != 0.0:
                    torch._foreach_mul_(active_params, 1.0 - lr * wd)

                if self.batched_ns and len(updates) > 1:
                    # Group by canonical shape (min(M, N), max(M, N), dtype, device)
                    # so gate/up (1424, 576) and down (576, 1424) share one bmm batch.
                    buckets: dict[
                        tuple[int, int, torch.dtype, torch.device],
                        list[tuple[torch.Tensor, torch.Tensor, bool]],
                    ] = {}
                    for p, u in zip(active_params, updates):
                        r, c = u.shape
                        transposed = r > c
                        key = (c, r, u.dtype, u.device) if transposed else (r, c, u.dtype, u.device)
                        buckets.setdefault(key, []).append((p, u, transposed))

                    for (m_small, n_large, _, _), items in buckets.items():
                        # Moonlight / Kimi RMS-matched aspect scaling (identical within bucket)
                        scale = 0.2 * math.sqrt(n_large)
                        if len(items) == 1:
                            p0, u0, _ = items[0]
                            orth0 = zeropower_via_newtonschulz5(u0, steps=ns_steps)
                            p0.add_(orth0, alpha=-lr * scale)
                        else:
                            oriented = [u.t() if tr else u for _, u, tr in items]
                            stacked = torch.stack(oriented, dim=0)
                            orth_batch = self._ns_batched_fn(stacked, steps=ns_steps)
                            orth_list = [
                                ob.t() if tr else ob
                                for ob, (_, _, tr) in zip(orth_batch.unbind(0), items)
                            ]
                            bucket_params = [p for p, _, _ in items]
                            torch._foreach_add_(bucket_params, orth_list, alpha=-lr * scale)
                else:
                    for p, u in zip(active_params, updates):
                        orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                        scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                        p.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                params_with_grad: list[torch.Tensor] = []
                grads: list[torch.Tensor] = []
                exp_avgs: list[torch.Tensor] = []
                exp_avg_sqs: list[torch.Tensor] = []
                state_steps: list[torch.Tensor] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    params_with_grad.append(p)
                    grads.append(p.grad)

                if not params_with_grad:
                    continue

                use_fused = self.use_fused_adamw and all(
                    p.is_cuda and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    for p in params_with_grad
                )
                for p in params_with_grad:
                    state = self.state[p]
                    step_dev = p.device if use_fused else torch.device("cpu")
                    if len(state) == 0:
                        state["step"] = torch.zeros((), dtype=torch.float32, device=step_dev)
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )
                    else:
                        s_val = state["step"]
                        if not isinstance(s_val, torch.Tensor):
                            state["step"] = torch.tensor(
                                float(s_val), dtype=torch.float32, device=step_dev
                            )
                        elif s_val.device != step_dev or s_val.dtype != torch.float32:
                            state["step"] = s_val.to(device=step_dev, dtype=torch.float32)
                    exp_avgs.append(state["exp_avg"])
                    exp_avg_sqs.append(state["exp_avg_sq"])
                    state_steps.append(state["step"])

                opt_F.adamw(
                    params_with_grad,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    [],
                    state_steps,
                    foreach=(not use_fused),
                    fused=use_fused,
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                )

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
    compile_muon_ns: bool = False,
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
            use_fused_adamw=(use_fused_adamw and torch.cuda.is_available()),
            batched_ns=True,
            compile_ns=compile_muon_ns,
        )

    raise ValueError(f"Unknown optimizer {optimizer_name!r}. Expected 'adamw' or 'muon'.")
