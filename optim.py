"""Optimizers for looped-engram-50m: AdamW and hybrid Muon + AdamW.

Muon (MomentUm Orthogonalized by Newton-schulz) is applied to 2D transformer
hidden weight matrices, while AdamW handles embeddings, Engram tables, norms,
biases, 1D parameters, and 3D Conv1D / loop-scale tensors.
"""

from __future__ import annotations

import math
import os
from typing import Any, Iterable, Optional
import warnings

import torch
import torch.nn as nn
from torch.optim import _functional as opt_F

from sparse_adamw import (
    bump_weight_mutation_counter_,
    row_sparse_adamw_step_param,
    row_sparse_lazy_lion_step_param as _row_sparse_lazy_lion_step_triton,
)
import sparse_adamw as _sparse_adamw_mod


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a 2D matrix via 5-step quintic Newton-Schulz iteration."""
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects 2D tensor, got {G.ndim}D")
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bf16 on CUDA for speed, fp32 on CPU for accuracy/support.
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    # Compute Frobenius norm in fp32 so clamp(min=1e-7) is never rounded to 0 in bf16.
    norm = torch.linalg.vector_norm(X, dtype=torch.float32).clamp(min=1e-7).to(dtype=work_dtype)
    X = X / norm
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
    if G_batch.ndim != 3 or G_batch.size(1) > G_batch.size(2):
        raise ValueError(
            f"zeropower_via_newtonschulz5_batched expects 3D (B, M, N) with M <= N, got {tuple(G_batch.shape)}"
        )
    a, b, c = (3.4445, -4.7750, 2.0315)
    work_dtype = torch.bfloat16 if G_batch.is_cuda else torch.float32
    X = G_batch.to(dtype=work_dtype)
    norms = torch.linalg.vector_norm(X.flatten(1), dim=1, dtype=torch.float32).clamp(min=1e-7).view(-1, 1, 1).to(dtype=work_dtype)
    X = X / norms
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X.to(dtype=G_batch.dtype)


# Exact Polar Express 6-step optimal odd-polynomial coefficients (Amsel et al. 2025/2026).
_PE6_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
)


def zeropower_via_polar_express6(G: torch.Tensor, init_div: float = 1.02) -> torch.Tensor:
    """6-step Polar Express orthogonalization (faster singular-value convergence than NS5)."""
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_polar_express6 expects 2D tensor, got {G.ndim}D")
    # bf16 on CUDA (matching NS5): fp16's 65504 max would silently overflow to inf/NaN
    # for large-norm matrices before the fp32 norm guard can rescale them.
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    norm = (torch.linalg.vector_norm(X, dtype=torch.float32) * float(init_div)).clamp(min=1e-7).to(dtype=work_dtype)
    X = X / norm
    for a, b, c in _PE6_COEFFS:
        A = X @ X.t()
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a, alpha=1.0)
    if transposed:
        X = X.t()
    return X.to(dtype=G.dtype)


def zeropower_via_polar_express6_batched(
    G_batch: torch.Tensor, init_div: float = 1.02
) -> torch.Tensor:
    """Batched 6-step Polar Express over a stack of same-shape 2D matrices.

    Expects G_batch of shape (B, M, N) with M <= N (caller orients tall matrices).
    Uses fused bmm/baddbmm so small transformer weights saturate GPU SMs.
    """
    if G_batch.ndim != 3 or G_batch.size(1) > G_batch.size(2):
        raise ValueError(
            f"zeropower_via_polar_express6_batched expects 3D (B, M, N) with M <= N, got {tuple(G_batch.shape)}"
        )
    work_dtype = torch.bfloat16 if G_batch.is_cuda else torch.float32
    X = G_batch.to(dtype=work_dtype)
    norms = (torch.linalg.vector_norm(X.flatten(1), dim=1, dtype=torch.float32) * float(init_div)).clamp(min=1e-7).view(-1, 1, 1).to(dtype=work_dtype)
    X = X / norms
    for a, b, c in _PE6_COEFFS:
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X.to(dtype=G_batch.dtype)


def samuon_lite_boost(
    O: torch.Tensor, U: torch.Tensor, gamma: float = 2.5, eps: float = 1e-8
) -> torch.Tensor:
    """SAMuon-lite (arXiv:2608.25990): boost bulk singular directions by `gamma` relative to top-1 head.

    Uses 1-step power iteration on `U` to estimate the leading singular direction `(u1, v1)`,
    keeping head scale at 1.0 while scaling orthogonal bulk components by `gamma`.
    """
    if gamma <= 1.0:
        return O
    Of = O.float()
    Uf = U.float()
    # 1-step power iteration initialized from row sums of |U|.
    v = Uf.abs().sum(dim=0)
    v_norm = v.norm().clamp(min=eps)
    v = v / v_norm
    u = Uf @ v
    u_norm = u.norm().clamp(min=eps)
    u = u / u_norm
    v = Uf.t() @ u
    v_norm = v.norm().clamp(min=eps)
    v = v / v_norm
    # Decompose O into head projection along (u, v) and orthogonal bulk.
    proj_coeff = torch.dot(u, Of @ v)
    O_head = proj_coeff * torch.outer(u, v)
    O_bulk = Of - O_head
    return (O_head + float(gamma) * O_bulk).to(dtype=O.dtype)


def muon_gs_project(O: torch.Tensor, W: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """MuonGS (arXiv:2610.37647): Gram-Schmidt radial projection removing component along W.

    Guarantees `<O_gs, W>_F == 0`, bounding weight norm growth to O(sqrt(t)) without
    destroying SAMuon-lite's bulk spectral boost (unlike MuonH normalization).
    """
    Of = O.float()
    Wf = W.float()
    w_sq = (Wf * Wf).sum().clamp(min=eps)
    dot = (Of * Wf).sum()
    return (Of - (dot / w_sq) * Wf).to(dtype=O.dtype)


# Small-dim zero-pad floor for the batched NS5/PE6 buckets: matrices whose small
# dim is below this (e.g. the (9, 576) attn_gate_proj produced by the qkv split)
# are zero-padded on the small dim into a bucket. Zero rows are an exact fixed
# point of the Newton-Schulz / Polar-Express iteration (A = X@X.t() keeps zero
# rows/cols at padded positions, so padded rows of X stay zero), which makes
# slice-back after orthogonalization mathematically exact.
_NS_PAD_MIN = 16


def samuon_lite_boost_batched(
    O_batch: torch.Tensor, U_batch: torch.Tensor, gamma: float = 2.5, eps: float = 1e-8
) -> torch.Tensor:
    """Batched SAMuon-lite over a (B, M, N) stack; mirrors samuon_lite_boost per matrix.

    All reductions run on dim=1 (the 2D function's dim=0) so each batch element
    performs the identical power iteration as the per-matrix path.
    """
    if gamma <= 1.0:
        return O_batch
    Of = O_batch.float()
    Uf = U_batch.float()
    # 1-step power iteration initialized from column sums of |U| (dim=0 in 2D).
    v = Uf.abs().sum(dim=1)
    v = v / v.norm(dim=1, keepdim=True).clamp(min=eps)
    u = torch.bmm(Uf, v.unsqueeze(-1)).squeeze(-1)
    u = u / u.norm(dim=1, keepdim=True).clamp(min=eps)
    v = torch.bmm(Uf.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1)
    v = v / v.norm(dim=1, keepdim=True).clamp(min=eps)
    # Decompose O into head projection along (u, v) and orthogonal bulk.
    proj_coeff = (u * torch.bmm(Of, v.unsqueeze(-1)).squeeze(-1)).sum(dim=1)
    O_head = proj_coeff.view(-1, 1, 1) * u.unsqueeze(2) * v.unsqueeze(1)
    O_bulk = Of - O_head
    return (O_head + float(gamma) * O_bulk).to(dtype=O_batch.dtype)


def muon_gs_project_batched(
    O_batch: torch.Tensor, W_batch: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Batched MuonGS over a (B, M, N) stack; mirrors muon_gs_project per matrix."""
    Of = O_batch.float()
    Wf = W_batch.float()
    w_sq = (Wf * Wf).flatten(1).sum(dim=1).clamp(min=eps)
    dot = (Of * Wf).flatten(1).sum(dim=1)
    return (Of - (dot / w_sq).view(-1, 1, 1) * Wf).to(dtype=O_batch.dtype)


def zeropower_via_polar_express6_gram(G: torch.Tensor, init_div: float = 1.02) -> torch.Tensor:
    """Polar Express 6 via the small-side Gram polynomial (tall-matrix shortcut).

    For tall `G` (M > N) the direct iteration only ever forms `A = X @ X.t()`
    (N x N) and updates `X <- P_k @ X` with `P_k = a_k I + b_k A_k + c_k A_k^2`.
    Tracking the N x N Gram `A_k` and the accumulated left multiplier `Q`
    (`X_final = Q @ X_0`) collapses the 6 large iteration GEMMs into ONE Gram
    GEMM (`X @ X.t`) plus ONE final apply (`Q @ X`), with tiny N x N polynomial
    work in between (~10x fewer FLOPs for V x 64 heads). Mathematically identical
    to zeropower_via_polar_express6 (fp32 max_diff ~1e-6); wide or square matrices
    fall back to the direct iteration unchanged.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_polar_express6_gram expects 2D tensor, got {G.ndim}D")
    # Only clearly-tall matrices (aspect >= 2) take the shortcut: near-square matrices
    # gain nothing (the Gram is barely smaller) and accumulate ~1e-4 iteration drift.
    if G.size(0) < 2 * G.size(1):
        return zeropower_via_polar_express6(G, init_div=init_div)
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype).t()  # (N, M) with N < M, matching the direct path
    norm = (torch.linalg.vector_norm(X, dtype=torch.float32) * float(init_div)).clamp(min=1e-7).to(dtype=work_dtype)
    X = X / norm
    n = X.size(0)
    A = X @ X.t()  # (n, n) Gram -- the only large GEMM besides the final apply
    eye = torch.eye(n, dtype=A.dtype, device=A.device)
    Q = eye.clone()
    for a, b, c in _PE6_COEFFS:
        P = a * eye + b * A + c * (A @ A)
        Q = P @ Q
        A = P @ A @ P
    X = (Q @ X).t()
    return X.to(dtype=G.dtype)


@torch.no_grad()
def hybrid_polar_gradm_step_param(
    p: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    momentum: float = 0.95,
    center: bool = True,
    weight_decay: float = 0.0,
    eps: float = 1e-8,
    tau_row: float = 1e-3,
    found_inf: Optional[torch.Tensor] = None,
    clip_coef: Optional[torch.Tensor] = None,
    splits: Optional[tuple[int, ...]] = None,
    split_dim: int = 0,
) -> None:
    """HybridPolarGradM (arXiv:2605.18106, row->polar, alpha=1, centered Pi_v^perp).

    Cuts untied lm_head / tok_emb optimizer state by -50% (1 momentum buffer, no v),
    eliminates vertical logit drift via column centering, and whitens the d_emb=64 feature
    bottleneck via 64x64 Polar Express orthogonalization (~0.04ms/step on Blackwell).

    When `found_inf` is provided (0-d device tensor, 1.0 = skip), every mutation is
    gated with torch.where so a skipped step is an exact no-op for both weights and
    momentum -- even when grads contain NaN (torch.where selects, it does not multiply,
    so NaN * 0 = NaN cannot leak through).
    """
    g = p.grad
    if g is None:
        return
    if clip_coef is not None:
        # B6: folded clip coefficient (bit-exact vs pre-scaling .grad in the
        # trainer: same fp32 multiply, just applied here instead).
        g = g * clip_coef
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
    m = state["momentum_buffer"]
    skip = None
    if found_inf is not None:
        skip = found_inf.reshape(()).to(device=p.device, dtype=torch.bool)

    # Momentum update, gated by the device-side skip flag.
    m_new = m.mul(momentum).add_(g.float(), alpha=1.0 - momentum)
    if skip is not None:
        m.copy_(torch.where(skip, m, m_new))
    else:
        m.copy_(m_new)

    if splits is not None:
        if split_dim in (0, 1) and p.ndim == 2 and sum(splits) == p.shape[split_dim]:
            work_pairs = list(
                zip(p.split(splits, dim=split_dim), m.split(splits, dim=split_dim))
            )
        else:
            warnings.warn(
                f"HybridPolarGradM param_splits {splits} (dim={split_dim}) sums to {sum(splits)} "
                f"!= {p.shape[split_dim] if split_dim < p.ndim else None}; "
                "orthogonalizing full matrix without slicing.",
                RuntimeWarning,
                stacklevel=2,
            )
            work_pairs = [(p, m)]
    else:
        work_pairs = [(p, m)]

    for p_s, m_s in work_pairs:
        M = m_s
        if center:
            # Horizontal centering projector Pi_v^perp = I_V - (1/V) 1 1^T (eliminates logit drift).
            M = M - M.mean(dim=0, keepdim=True)

        # Smoothed row normalization with tau_row floor preventing 10^6x rare-token blowup.
        row_norms = M.norm(dim=-1, keepdim=True).clamp(min=max(eps, tau_row))
        M_row = M / row_norms

        # 64x64 feature-space whitening via Polar Express on tall V x d matrix (V >> d).
        # Tall matrices use the Gram-polynomial shortcut (one Gram GEMM + one final apply
        # instead of 6 full iteration GEMMs; max_diff < 1e-5 vs the direct iteration).
        U_pol = zeropower_via_polar_express6_gram(M_row)

        # Re-scale to match RMS magnitude of row-normalized update.
        scale = math.sqrt(float(M_row.shape[0]) / max(1.0, float(M_row.shape[1])))
        update = (U_pol * scale).to(dtype=p_s.dtype)

        if skip is not None:
            # Gate weight decay and the param update with torch.where so a skipped
            # step leaves p_s bit-exact (and NaN in update cannot leak via NaN*0=NaN).
            if weight_decay != 0.0:
                p_new = p_s.mul(1.0 - lr * weight_decay) - lr * update.float()
            else:
                p_new = p_s - lr * update.float()
            p_s.copy_(torch.where(skip, p_s, p_new.to(dtype=p_s.dtype)))
        else:
            if weight_decay != 0.0:
                p_s.mul_(1.0 - lr * weight_decay)
            p_s.add_(update, alpha=-lr)


@torch.no_grad()
def row_sparse_lazy_lion_step_param(
    p: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.99,
    weight_decay: float = 0.0,
) -> None:
    """Eager reference: zero-sync BF16 Row-Sparse Lazy Lion for Engram tables (arXiv:2612.13575 Table 21).

    Tracks a single BF16 momentum buffer `m` (zero `v` -> -75% opt VRAM vs FP32 AdamW)
    and skips zero-gradient rows branchlessly (0 `.nonzero()` host-device syncs, 100%
    CUDA-graph compatible).

    This is the exact PyTorch reference implementation. `MuonAdamW.step` dispatches to
    `sparse_adamw.row_sparse_lazy_lion_step_param`, which runs the fused Triton kernel
    on CUDA and falls back to this exact math elsewhere. Tests verify bit-level parity
    between the two paths.
    """
    g = p.grad
    if g is None:
        return
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
    m_bf16 = state["exp_avg"]
    # Branchless active-row mask (zero D2H syncs): active where any grad element != 0.
    active = g.ne(0).any(dim=-1, keepdim=True)
    m_f = m_bf16.float()
    g_f = g.float()
    c_t = m_f.mul(beta1).add(g_f, alpha=1.0 - beta1)
    upd = c_t.sign()
    if weight_decay != 0.0:
        upd = upd + weight_decay * p.float()
    new_p = torch.where(active, p.float() - lr * upd, p.float())
    new_m = torch.where(active, m_f.mul(beta2).add(g_f, alpha=1.0 - beta2), m_f)
    p.copy_(new_p.to(dtype=p.dtype))
    m_bf16.copy_(new_m.to(dtype=torch.bfloat16))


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
        slice_fused_projections: bool = True,
        bf16_moments: Optional[bool] = None,
        ns_stack_bf16: Optional[bool] = None,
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
            foreach=True,
            use_muon=False,
            use_muon_gs=False,
            use_pe6=False,
            samuon_gamma=1.0,
            use_hybrid_polar=False,
            hpgm_center=True,
            row_sparse=False,
            lazy_lion=False,
        )
        # Honor `muon_lr` for direct callers that pass `use_muon=True` groups without explicit `lr`.
        raw_params = list(params)
        if raw_params and isinstance(raw_params[0], dict):
            prepared_groups = []
            for g in raw_params:
                if g.get("use_muon", False) and "lr" not in g:
                    g = dict(g)
                    g["lr"] = muon_lr
                prepared_groups.append(g)
            raw_params = prepared_groups
        super().__init__(raw_params, defaults)
        self.use_fused_adamw = bool(use_fused_adamw)
        self.batched_ns = bool(batched_ns)
        self.slice_fused_projections = bool(slice_fused_projections)
        # F4 (opt-in VRAM diet): BF16 Muon momentum buffers. Off by default
        # (lossy); enable with KOPT_BF16_MOMENTS=1 or bf16_moments=True. Halves
        # Muon momentum state VRAM/traffic. NOT applied to dense AdamW
        # exp_avg/exp_avg_sq: torch's foreach/fused adamw rejects mixed
        # param/state dtypes (verified on torch 2.16). Engram table states have
        # their own opt-in in sparse_adamw.py (KOPT_ENGRAM_BF16_STATES).
        if bf16_moments is None:
            bf16_moments = os.environ.get("KOPT_BF16_MOMENTS", "0") == "1"
        self.bf16_moments = bool(bf16_moments)
        # B6: stack Newton-Schulz inputs in BF16 on CUDA. Bit-exact vs the FP32
        # stack because NS5/PE6 cast their input to BF16 internally on CUDA anyway
        # (verified: the cast is the same RNE either way). Halves the stack-buffer
        # copy traffic and the persistent buffer VRAM. Opt out with
        # KOPT_NS_STACK_BF16=0 (CPU always keeps the update dtype).
        if ns_stack_bf16 is None:
            ns_stack_bf16 = os.environ.get("KOPT_NS_STACK_BF16", "1") == "1"
        self.ns_stack_bf16 = bool(ns_stack_bf16)
        self._ns_batched_fn = (
            torch.compile(zeropower_via_newtonschulz5_batched)
            if (compile_ns and torch.cuda.is_available())
            else zeropower_via_newtonschulz5_batched
        )
        # PE6 gets the same torch.compile treatment as NS5: --muon-pe6 previously
        # bypassed the compiled entry point entirely.
        self._pe6_batched_fn = (
            torch.compile(zeropower_via_polar_express6_batched)
            if (compile_ns and torch.cuda.is_available())
            else zeropower_via_polar_express6_batched
        )
        # Reusable (B, M, N) stack buffers keyed by (B, M, N, dtype, device): the
        # batched NS5/PE6 path fills a persistent buffer with per-slice copy_
        # instead of allocating a fresh torch.stack(...) copy chain every step.
        self._ns_stack_bufs: dict[
            tuple[int, int, int, torch.dtype, torch.device], torch.Tensor
        ] = {}

    @torch.no_grad()
    def step(self, closure=None, found_inf: Optional[torch.Tensor] = None):
        """Single optimizer step.

        P1-D (gate_r2): `found_inf` is an optional device-side 0-d tensor
        (1.0 = skip this step, 0.0 = step normally) so a non-finite-grad step
        can be an EXACT no-op with zero host syncs: stale momentum and
        decoupled weight decay would otherwise still move weights after the
        grads themselves were zeroed. The muon path gates the momentum-buffer
        update, the weight-decay factor, and the orthogonalized update with
        device-side where/mul on `found_inf`; the adamw path forwards
        `found_inf` to the fused adamw kernel (which skips params AND state
        exactly) or, on the non-fused fallback, scales the grads by
        (1 - found_inf).
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        skip = None
        if found_inf is not None:
            # normalize to a float32 0-d tensor: torch's fused adamw wrapper
            # subtracts found_inf from the (float) step counters to undo its
            # +1 on skipped steps, so a bool flag would raise
            # "expected scalar type Float but found Bool".
            found_inf = found_inf.reshape(()).to(dtype=torch.float32)
            skip = found_inf.to(dtype=torch.bool)

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            use_muon_gs = bool(group.get("use_muon_gs", False))
            use_pe6 = bool(group.get("use_pe6", False))
            samuon_gamma = float(group.get("samuon_gamma", 1.0))
            use_hybrid_polar = bool(group.get("use_hybrid_polar", False))
            hpgm_center = bool(group.get("hpgm_center", True))
            row_sparse = bool(group.get("row_sparse", False))
            lazy_lion = bool(group.get("lazy_lion", False))
            # B6 (W2-5): optional device-side clip coefficient folded into this
            # step (set per param group by the trainer instead of pre-scaling
            # every .grad with a separate _foreach_mul_ pass). A 0-d tensor on the
            # param device; None means no clipping this step.
            clip_coef = group.get("clip_coef")
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_hybrid_polar:
                mom = float(group.get("momentum", 0.95))
                eps_hp = float(group.get("eps", 1e-8))
                param_splits = (
                    group.get("param_splits", {})
                    if self.slice_fused_projections
                    else {}
                )
                param_split_dims = (
                    group.get("param_split_dims", {})
                    if self.slice_fused_projections
                    else {}
                )
                for p_idx, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    splits = param_splits.get(p_idx)
                    if splits is None:
                        splits = param_splits.get(str(p_idx))
                    split_dim = int(
                        param_split_dims.get(p_idx, param_split_dims.get(str(p_idx), 0))
                    )
                    hybrid_polar_gradm_step_param(
                        p,
                        self.state[p],
                        lr=lr,
                        momentum=mom,
                        center=hpgm_center,
                        weight_decay=wd,
                        eps=eps_hp,
                        found_inf=found_inf,
                        clip_coef=clip_coef,
                        splits=splits,
                        split_dim=split_dim,
                    )
                continue

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                param_splits = (
                    group.get("param_splits", {})
                    if self.slice_fused_projections
                    else {}
                )
                param_split_dims = (
                    group.get("param_split_dims", {})
                    if self.slice_fused_projections
                    else {}
                )

                active_indices: list[int] = []
                active_params: list[torch.Tensor] = []
                active_grads: list[torch.Tensor] = []
                active_bufs: list[torch.Tensor] = []

                for p_idx, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("MuonAdamW does not support sparse gradients")
                    if g.ndim != 2:
                        raise ValueError(
                            f"Muon group received non-2D param with shape {tuple(p.shape)}"
                        )
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(
                            p,
                            dtype=(
                                torch.bfloat16 if self.bf16_moments else p.dtype
                            ),
                        )
                    active_indices.append(p_idx)
                    active_params.append(p)
                    active_grads.append(g)
                    active_bufs.append(state["momentum_buffer"])

                if not active_params:
                    continue

                # B6: fold the device-side clip_coef into the step. foreach_mul
                # produces new tensors with the same RNE values as the old
                # in-place .grad scaling in the trainer, so this is bit-exact vs
                # pre-scaling the grads before step().
                if clip_coef is not None:
                    if all(
                        g.dtype == clip_coef.dtype or (g.ndim > 0 and g.is_floating_point())
                        for g in active_grads
                    ):
                        torch._foreach_mul_(active_grads, clip_coef)
                    else:
                        scaled = torch._foreach_mul(active_grads, clip_coef)
                        active_grads = [
                            sg if sg.dtype == g.dtype else sg.to(dtype=g.dtype)
                            for sg, g in zip(scaled, active_grads)
                        ]

                # Foreach momentum update & decoupled weight decay on full fused tensors.
                # When found_inf is provided, mask grads once with a 0-D zero scalar
                # and scale momentum / weight decay / orthogonalized updates by
                # device-side scalars so a skipped step is bit-exact with zero host
                # syncs and without per-tensor zeros_like/where buffer storms.
                dev0 = active_params[0].device
                same_dev = all(p.device == dev0 for p in active_params)
                keep_f: Optional[torch.Tensor] = None
                if skip is not None:
                    skip_d = skip if skip.device == dev0 else skip.to(device=dev0)
                    one_f = torch.ones((), dtype=torch.float32, device=dev0)
                    keep_f = (~skip_d).to(dtype=torch.float32)
                    zero_scalars: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}

                    def _zero_scalar(t: torch.Tensor) -> torch.Tensor:
                        zk = (t.dtype, t.device)
                        zv = zero_scalars.get(zk)
                        if zv is None:
                            zv = torch.zeros((), dtype=t.dtype, device=t.device)
                            zero_scalars[zk] = zv
                        return zv

                    safe_grads = [
                        torch.where(
                            skip_d if g.device == dev0 else skip.to(device=g.device),
                            _zero_scalar(g),
                            g,
                        )
                        for g in active_grads
                    ]
                    if same_dev:
                        mom_eff = torch.where(
                            skip_d,
                            one_f,
                            torch.full((), momentum, dtype=torch.float32, device=dev0),
                        )
                        torch._foreach_mul_(active_bufs, mom_eff)
                        torch._foreach_add_(active_bufs, safe_grads)
                    else:
                        for buf, g_safe in zip(active_bufs, safe_grads):
                            sd_b = skip_d if buf.device == dev0 else skip.to(device=buf.device)
                            mom_b = torch.where(
                                sd_b,
                                torch.ones((), dtype=torch.float32, device=buf.device),
                                torch.full((), momentum, dtype=torch.float32, device=buf.device),
                            )
                            buf.mul_(mom_b).add_(g_safe)
                    updates = (
                        torch._foreach_add(safe_grads, active_bufs, alpha=momentum)
                        if nesterov
                        else active_bufs
                    )
                else:
                    torch._foreach_mul_(active_bufs, momentum)
                    torch._foreach_add_(active_bufs, active_grads)
                    updates = (
                        torch._foreach_add(active_grads, active_bufs, alpha=momentum)
                        if nesterov
                        else active_bufs
                    )

                if wd != 0.0:
                    if skip is not None:
                        if same_dev:
                            wd_eff = torch.where(
                                skip_d,
                                one_f,
                                torch.full((), 1.0 - lr * wd, dtype=torch.float32, device=dev0),
                            )
                            torch._foreach_mul_(active_params, wd_eff)
                        else:
                            for p in active_params:
                                sd_p = skip_d if p.device == dev0 else skip.to(device=p.device)
                                wd_p = torch.where(
                                    sd_p,
                                    torch.ones((), dtype=torch.float32, device=p.device),
                                    torch.full((), 1.0 - lr * wd, dtype=torch.float32, device=p.device),
                                )
                                p.mul_(wd_p)
                    else:
                        torch._foreach_mul_(active_params, 1.0 - lr * wd)

                # Zero-copy row/col-slicing for fused QKV, Gate+Up, and PreludeGate.gate_proj
                # so each logical projection (Q, K, V, Gate, Up, h_n, p_normed) is orthogonalized
                # independently with exact Moonlight aspect scaling.
                work_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                for p_idx, p, u in zip(active_indices, active_params, updates):
                    splits = param_splits.get(p_idx)
                    if splits is None:
                        splits = param_splits.get(str(p_idx))
                    if splits is not None:
                        split_dim = int(
                            param_split_dims.get(p_idx, param_split_dims.get(str(p_idx), 0))
                        )
                        if split_dim in (0, 1) and sum(splits) == p.shape[split_dim]:
                            work_pairs.extend(
                                zip(p.split(splits, dim=split_dim), u.split(splits, dim=split_dim))
                            )
                        else:
                            warnings.warn(
                                f"Muon param_splits {splits} (dim={split_dim}) sums to {sum(splits)} "
                                f"!= {p.shape[split_dim]}; orthogonalizing full matrix without slicing.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            work_pairs.append((p, u))
                    else:
                        work_pairs.append((p, u))

                if self.batched_ns and len(work_pairs) > 1:
                    # Group by canonical shape (min(M, N), max(M, N), dtype, device)
                    # so gate/up (1472, 576) and down (576, 1472) share one bmm batch,
                    # q (576, 576) and o (576, 576) share one, and k/v (192, 576) share one.
                    # Both NS5 and PE6 use the same bucketing; PE6 keeps all 6 steps.
                    # SAMuon-lite / MuonGS no longer disable batching: they are applied
                    # batched per original-orientation shape group after unbinding, so
                    # results match the per-matrix path (the SAMuon power iteration is
                    # not transpose-invariant). Matrices whose small dim is below
                    # _NS_PAD_MIN (e.g. the (9, 576) attn_gate_proj after the qkv split)
                    # are zero-padded on the small dim into the smallest fitting bucket
                    # with the same large dim; zero rows are an exact fixed point of the
                    # iteration, so slicing back afterwards is mathematically exact.
                    # Items are (param, update, transposed, orig_small_dim, large_dim).
                    buckets: dict[
                        tuple[int, int, torch.dtype, torch.device],
                        list[tuple[torch.Tensor, torch.Tensor, bool, int, int]],
                    ] = {}
                    small_items: list[tuple[torch.Tensor, torch.Tensor, bool, int, int]] = []
                    for p_s, u_s in work_pairs:
                        r, c = u_s.shape
                        transposed = r > c
                        m_small, n_large = (c, r) if transposed else (r, c)
                        item = (p_s, u_s, transposed, m_small, n_large)
                        if m_small < _NS_PAD_MIN:
                            small_items.append(item)
                        else:
                            key = (m_small, n_large, u_s.dtype, u_s.device)
                            buckets.setdefault(key, []).append(item)
                    # Pass 2 (deterministic: exact buckets are complete first): pad each
                    # small matrix into the smallest fitting same-large-dim bucket, or
                    # up to the next 16-multiple when no bucket fits.
                    for item in small_items:
                        p_s, u_s, transposed, m_small, n_large = item
                        target_m: Optional[int] = None
                        for (bm, bn, bd, bv) in buckets:
                            if (
                                bn == n_large
                                and bd == u_s.dtype
                                and bv == u_s.device
                                and bm >= m_small
                                and (target_m is None or bm < target_m)
                            ):
                                target_m = bm
                        if target_m is None:
                            target_m = max(_NS_PAD_MIN, -(-m_small // 16) * 16)
                        key = (target_m, n_large, u_s.dtype, u_s.device)
                        buckets.setdefault(key, []).append(item)

                    for (m_bucket, n_large, _, _), items in buckets.items():
                        # Moonlight / Kimi RMS-matched aspect scaling (identical within bucket)
                        scale = 0.2 * math.sqrt(n_large)
                        use_post = samuon_gamma > 1.0 or use_muon_gs
                        if len(items) == 1:
                            p0, u0, _tr0, _m0, _n0 = items[0]
                            orth0 = (
                                zeropower_via_polar_express6(u0)
                                if use_pe6
                                else zeropower_via_newtonschulz5(u0, steps=ns_steps)
                            )
                            if samuon_gamma > 1.0:
                                orth0 = samuon_lite_boost(orth0, u0, gamma=samuon_gamma)
                            if use_muon_gs:
                                orth0 = muon_gs_project(orth0, p0)
                            if keep_f is not None:
                                kf = keep_f if orth0.device == keep_f.device else keep_f.to(device=orth0.device)
                                orth0 = orth0 * kf
                            p0.add_(orth0, alpha=-lr * scale)
                        else:
                            n_items = len(items)
                            # B6: stack in BF16 on CUDA (bit-exact: NS5/PE6 cast
                            # their input to BF16 internally on CUDA anyway, and
                            # foreach_copy_ casts with the same RNE as .to()).
                            # Halves stack copy traffic + persistent buffer VRAM.
                            # CPU always keeps the update dtype.
                            update_dtype = items[0][1].dtype
                            stack_dtype = (
                                torch.bfloat16
                                if (items[0][1].is_cuda and self.ns_stack_bf16)
                                else update_dtype
                            )
                            buf_key = (
                                n_items,
                                m_bucket,
                                n_large,
                                stack_dtype,
                                items[0][1].device,
                            )
                            stacked = self._ns_stack_bufs.get(buf_key)
                            if stacked is None:
                                stacked = torch.zeros(
                                    (n_items, m_bucket, n_large),
                                    dtype=stack_dtype,
                                    device=items[0][1].device,
                                )
                                self._ns_stack_bufs[buf_key] = stacked
                            # B6 fused prep: one multi-tensor apply for pad
                            # zeroing + one for the copies instead of ~2N tiny
                            # per-matrix zero_()/copy_() launches.
                            tgt_slices: list[torch.Tensor] = []
                            src_slices: list[torch.Tensor] = []
                            pad_slices: list[torch.Tensor] = []
                            for i, (_p, u_s, tr, m_small, _n) in enumerate(items):
                                oriented = u_s.t() if tr else u_s
                                if m_small < m_bucket:
                                    # Zero-pad rows must be re-zeroed every step: the
                                    # buffer is reused and slot ownership can shift when
                                    # some params have no grad on a given step.
                                    pad_slices.append(stacked[i, m_small:])
                                    tgt_slices.append(stacked[i, :m_small])
                                else:
                                    tgt_slices.append(stacked[i])
                                src_slices.append(oriented)
                            if pad_slices:
                                torch._foreach_zero_(pad_slices)
                            torch._foreach_copy_(tgt_slices, src_slices)
                            if use_pe6:
                                orth_batch = self._pe6_batched_fn(stacked)
                            else:
                                orth_batch = self._ns_batched_fn(stacked, steps=ns_steps)
                            if keep_f is not None and not use_post:
                                kf = keep_f if orth_batch.device == keep_f.device else keep_f.to(device=orth_batch.device)
                                orth_batch = orth_batch * kf
                            # Unbind back to each matrix's ORIGINAL orientation, slicing
                            # off zero-padding rows (an exact fixed point of the iteration).
                            orth_list: list[torch.Tensor] = []
                            for ob, (_p, _u, tr, m_small, _n) in zip(orth_batch.unbind(0), items):
                                ob = ob[:m_small]
                                if ob.dtype != update_dtype:
                                    # P2-41: the bf16 stack is only a transport buffer
                                    # for the NS iteration itself; run everything after
                                    # it (SAMuon-lite/MuonGS post-ops, keep_f multiply,
                                    # final add) in the update dtype exactly like the
                                    # per-matrix path so batched == single bit-for-bit.
                                    ob = ob.to(dtype=update_dtype)
                                orth_list.append(ob.t() if tr else ob)
                            if use_post:
                                # Apply SAMuon-lite / MuonGS batched per original-orientation
                                # shape group so the math matches the per-matrix path exactly.
                                groups: dict[
                                    tuple[int, int, torch.dtype, torch.device], list[int]
                                ] = {}
                                for i, (_p, u_s, _tr, _m, _n) in enumerate(items):
                                    gkey = (u_s.shape[0], u_s.shape[1], u_s.dtype, u_s.device)
                                    groups.setdefault(gkey, []).append(i)
                                new_orth = list(orth_list)
                                for idxs in groups.values():
                                    if len(idxs) == 1:
                                        i = idxs[0]
                                        o = orth_list[i]
                                        if samuon_gamma > 1.0:
                                            o = samuon_lite_boost(o, items[i][1], gamma=samuon_gamma)
                                        if use_muon_gs:
                                            o = muon_gs_project(o, items[i][0])
                                        new_orth[i] = o
                                        continue
                                    o_stack = torch.stack([orth_list[i] for i in idxs], dim=0)
                                    if samuon_gamma > 1.0:
                                        u_stack = torch.stack([items[i][1] for i in idxs], dim=0)
                                        o_stack = samuon_lite_boost_batched(o_stack, u_stack, gamma=samuon_gamma)
                                    if use_muon_gs:
                                        p_stack = torch.stack([items[i][0] for i in idxs], dim=0)
                                        o_stack = muon_gs_project_batched(o_stack, p_stack)
                                    for j, i in enumerate(idxs):
                                        new_orth[i] = o_stack[j]
                                orth_list = new_orth
                                if keep_f is not None:
                                    kf = keep_f if orth_list[0].device == keep_f.device else keep_f.to(device=orth_list[0].device)
                                    orth_list = [o * kf for o in orth_list]
                            bucket_params = [p for p, _, _, _, _ in items]
                            torch._foreach_add_(bucket_params, orth_list, alpha=-lr * scale)
                else:
                    for p_s, u_s in work_pairs:
                        orth = (
                            zeropower_via_polar_express6(u_s)
                            if use_pe6
                            else zeropower_via_newtonschulz5(u_s, steps=ns_steps)
                        )
                        if samuon_gamma > 1.0:
                            orth = samuon_lite_boost(orth, u_s, gamma=samuon_gamma)
                        if use_muon_gs:
                            orth = muon_gs_project(orth, p_s)
                        if keep_f is not None:
                            kf = keep_f if orth.device == keep_f.device else keep_f.to(device=orth.device)
                            orth = orth * kf
                        scale = 0.2 * math.sqrt(max(p_s.shape[0], p_s.shape[1]))
                        p_s.add_(orth, alpha=-lr * scale)
            elif lazy_lion:
                # Lazy Lion has its own beta2 default (0.99, matching its docstring and
                # the JAX/TPU port), NOT the AdamW (0.9, 0.95) group default. Groups built
                # by build_optimizer carry an explicit "lazy_lion_betas" override; bare
                # groups without one fall back to the (0.9, 0.99) Lazy Lion defaults.
                ll_betas = group.get("lazy_lion_betas")
                if ll_betas is not None:
                    beta1, beta2 = float(ll_betas[0]), float(ll_betas[1])
                else:
                    beta1, beta2 = 0.9, 0.99
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    _row_sparse_lazy_lion_step_triton(
                        p,
                        self.state[p],
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=wd,
                        clip_coef=clip_coef,
                        found_inf=found_inf,
                    )
            elif row_sparse:
                beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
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
                        clip_coef=clip_coef,
                        found_inf=found_inf,
                    )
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
                    if p.grad.is_sparse:
                        raise RuntimeError("MuonAdamW does not support sparse gradients")
                    params_with_grad.append(p)
                    grads.append(p.grad)

                if not params_with_grad:
                    continue

                # B6: fold the device-side clip_coef into the step (bit-exact vs
                # the trainer's old in-place .grad pre-scaling; see muon path).
                if clip_coef is not None:
                    if all(
                        g.dtype == clip_coef.dtype or (g.ndim > 0 and g.is_floating_point())
                        for g in grads
                    ):
                        torch._foreach_mul_(grads, clip_coef)
                    else:
                        scaled = torch._foreach_mul(grads, clip_coef)
                        grads = [
                            sg if sg.dtype == g.dtype else sg.to(dtype=g.dtype)
                            for sg, g in zip(scaled, grads)
                        ]

                same_device = len({p.device for p in params_with_grad}) == 1
                all_cuda = same_device and params_with_grad[0].is_cuda
                fused_dtypes_ok = all(
                    p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    for p in params_with_grad
                )
                # P1-D: found_inf is only honored by the fused (single-tensor)
                # adamw kernel; the foreach kernel hard-rejects it. When a
                # device-side skip flag is provided, prefer the fused kernel
                # (CPU fused adamw exists since torch 2.x) so the skip is an
                # exact no-op for params AND state; otherwise fall back to
                # scaling the grads by (1 - found_inf).
                fused_supported = (
                    same_device
                    and fused_dtypes_ok
                    and params_with_grad[0].device.type in ("cuda", "cpu")
                )
                use_fused = (
                    (self.use_fused_adamw and all_cuda and fused_dtypes_ok)
                    or (found_inf is not None and fused_supported)
                )
                adamw_found_inf = found_inf if (found_inf is not None and use_fused) else None
                if found_inf is not None and not use_fused:
                    # P1-26: the non-fused fallback must be an EXACT no-op when
                    # found_inf is set, matching the fused kernel: skip the whole
                    # group so weight decay, moment updates, and the step counter
                    # all stay untouched (zeroing the grads alone still applies
                    # decoupled weight decay and increments step). This path is
                    # the float64/multi-device fallback where one host sync is
                    # acceptable; under active CUDA-graph capture (where a sync
                    # is illegal) keep the device-side zero-grad selection as the
                    # best available gate.
                    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                    if not capturing and bool(found_inf.item()):
                        continue
                    if skip is not None:
                        # torch.where (NOT g * keep) so NaN grads cannot leak via NaN*0=NaN.
                        grads = [torch.where(skip, torch.zeros_like(g), g) for g in grads]
                # Keep step tensors on CUDA when all params are on the same CUDA device so
                # non-fused AdamW is also CUDAGraph-capturable without host-device syncs.
                use_cuda_steps = use_fused or all_cuda
                for p in params_with_grad:
                    state = self.state[p]
                    step_dev = p.device if use_cuda_steps else torch.device("cpu")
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
                    capturable=(use_cuda_steps and not use_fused),
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                    found_inf=adamw_found_inf,
                )
                # P1-11: fused adamw kernels (and .data-style writes) mutate the
                # params without bumping Tensor._version, so version-keyed weight
                # caches (model._quad_weight_h2, CUDAGraph runner quad_h2) would
                # serve stale results. Bump the explicit mutation counter.
                for p in params_with_grad:
                    bump_weight_mutation_counter_(p)

        # P2-42: clip_coef is a per-step transient set by the trainer before each
        # step; never let it persist in param_groups where state_dict() would
        # serialize it into checkpoints (and replay it on resume).
        for group in self.param_groups:
            group.pop("clip_coef", None)

        return loss


def _strip_orig_mod(name: str) -> str:
    while True:
        if name.startswith("_orig_mod."):
            name = name[len("_orig_mod.") :]
        elif name.startswith("module."):
            name = name[len("module.") :]
        else:
            return name


def combined_grad_norms(
    param_groups: list[list[nn.Parameter]],
    device: torch.device,
) -> list[torch.Tensor]:
    """Compute total L2 grad norms for multiple parameter groups in ONE foreach pass.

    Pass 2B: replaces per-group `clip_grad_norm_` / `_compute_grad_norm` calls so the
    hot optimizer step issues a single `torch._foreach_norm` over all dense grads
    (backbone + engram together) instead of one per group. Zero host syncs: all
    results stay on-device; callers only read them on log steps.

    Returns one scalar tensor per group, in the same order as `param_groups`.
    """
    dense_grads: list[torch.Tensor] = []
    group_dense_ranges: list[tuple[int, int]] = []
    group_sparse_grads: list[list[torch.Tensor]] = []
    for params in param_groups:
        d_start = len(dense_grads)
        s_grads: list[torch.Tensor] = []
        for p in params:
            g = p.grad
            if g is None:
                continue
            if g.is_sparse:
                s_grads.append(g)
            else:
                dense_grads.append(g)
        group_dense_ranges.append((d_start, len(dense_grads)))
        group_sparse_grads.append(s_grads)

    dense_norms = (
        torch._foreach_norm(dense_grads, 2.0) if dense_grads else []
    )

    norms_per_group: list[torch.Tensor] = []
    for (d_start, d_end), s_grads in zip(group_dense_ranges, group_sparse_grads):
        parts: list[torch.Tensor] = [n.float() for n in dense_norms[d_start:d_end]]
        for g in s_grads:
            parts.append(g.coalesce().values().float().norm(2))
        if not parts:
            norms_per_group.append(
                torch.zeros((), dtype=torch.float32, device=device)
            )
        else:
            norms_per_group.append(torch.linalg.vector_norm(torch.stack(parts)))
    return norms_per_group


def _is_embedding_or_non_muon_2d(name: str) -> bool:
    name = _strip_orig_mod(name)
    return (
        name.startswith("engram_")
        or name.startswith("tok_emb.")
        or name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("emb_proj_out_quad.")
        or name.startswith("emb_proj_quad.")  # P1-4: legacy unfused checkpoints (matches jax_pretrain/optim.py)
        or name.startswith("loop_step_emb.")
        or name.startswith("step_cond.")
        or name.startswith("spelling_bee_")
        or name.startswith("loop_mtp_proj.")
        or name.startswith("head_shortlist.")
        or ".attn.gate_proj." in name
        or name.startswith("attn.gate_proj.")
        or name.endswith(".attn.gate_proj")
        # P0 routing fix (W2-5): the #752 qkv split renamed the attention gate to
        # `attn_gate_proj` (underscore), which the dot-style patterns above never
        # matched -- the (9, 576) zero-init gate silently fell through to Muon with
        # weight decay. Match the underscore spelling too.
        or ".attn_gate_proj." in name
        or name.startswith("attn_gate_proj.")
        or name.endswith(".attn_gate_proj")
        or ".moa_router." in name
    )


def _is_legacy_embedding_or_non_muon_2d(name: str) -> bool:
    name = _strip_orig_mod(name)
    return (
        name.startswith("engram_table.")
        or name.startswith("tok_emb.")
        or name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("loop_step_emb.")
    )


def _is_no_decay_embedding_or_bias(name: str) -> bool:
    """Embedding tables, scalar head coefficients and output biases use weight_decay=0.0 (B3).

    2D projection matrices (emb_proj_in, emb_proj_out, emb_proj_out_quad, emb_proj_quad)
    are NOT matched here: they are full-rank linear layers and must receive proper
    weight decay. They were accidentally matched by the "emb" substring in earlier
    versions, causing unbounded std growth (4.4x observed on emb_proj_in.weight).
    Use `_is_legacy_emb_proj_no_decay` for checkpoint-resume compatibility with
    runs saved under the old grouping.
    """
    name = _strip_orig_mod(name)
    return (
        name.startswith("tok_emb.")
        or name.startswith("spelling_bee_")
        or name.startswith("loop_mtp_proj.")
        or name.startswith("head_shortlist.")
        or "quad_c_det" in name
        or "vocab_bias" in name
        or "lm_head_bias" in name
    )


def _is_legacy_emb_proj_no_decay(name: str) -> bool:
    """Old (buggy) grouping: 2D emb_proj_* matrices were in the wd=0 group.

    Used only by `_partition_saved_param_names` when reconstructing param-group
    membership for checkpoints saved before the fix, so optimizer state can be
    matched by name during resume.
    """
    name = _strip_orig_mod(name)
    return (
        name.startswith("emb_proj_in.")
        or name.startswith("emb_proj_out.")
        or name.startswith("emb_proj_out_quad.")
        or name.startswith("emb_proj_quad.")
    )


def _is_no_decay_gate_or_cond(name: str) -> bool:
    """Zero-init step/FiLM/conformal projections and attention/DeltaLoop gates must use AdamW with wd=0.0."""
    name = _strip_orig_mod(name)
    return (
        name.startswith("step_cond.")
        or ".attn.gate_proj." in name
        or name.startswith("attn.gate_proj.")
        or name.endswith(".attn.gate_proj")
        # P0 routing fix (W2-5): underscore spelling produced by the #752 qkv split
        # (see _is_embedding_or_non_muon_2d); without this the zero-init
        # attn_gate_proj.weight received Muon + muon weight decay.
        or ".attn_gate_proj." in name
        or name.startswith("attn_gate_proj.")
        or name.endswith(".attn_gate_proj")
        or ".delta_gate_" in name
        or ".delta_erasure_logit" in name
        or ".delta_loop_scale" in name
        or ".x0r_beta" in name
        or ".da_bias" in name
        or ".sink_logit" in name
        or ".ssmax_s" in name
        or ".moa_router." in name
    )


# Exact parameter names routed into the optional embedding-LR groups when
# build_optimizer is called with embed_lr_mult != 1.0 (SFT/GRPO embedding-LR damping).
# `tok_emb.weight` and the optional `vocab_bias` are embedding-adjacent and use
# wd=0; the linear `emb_proj_in` / `emb_proj_out` / `emb_proj_out_quad` projections
# get the damped LR but inherit the backbone weight decay when weight_decay > 0
# (they are full-rank matrices, not tables). RMSNorm weights, biases and
# `step_cond.*` are deliberately NOT matched: they stay in backbone_no_decay.
_EMBED_NO_DECAY_PARAM_NAMES = frozenset(
    {
        "tok_emb.weight",
        "vocab_bias",
        "spelling_bee_emb.weight",
        "head_shortlist.weight",
    }
)
_EMBED_PROJ_PARAM_NAMES = frozenset(
    {"emb_proj_in.weight", "emb_proj_out.weight", "emb_proj_out_quad.weight"}
)
_EMBED_LR_PARAM_NAMES = _EMBED_NO_DECAY_PARAM_NAMES | _EMBED_PROJ_PARAM_NAMES

# Attribute prefixes of the Engram v4 multi-site PLE gates (EngramPLESite modules
# attached in model.py). These are disjoint from the `engram_table.*` hash/uni tables
# so the 100M+ table can be frozen (engram_lr_mult=0.0) while the PLE gates are
# damped independently via engram_ple_lr_mult.
_ENGRAM_PLE_SITE_PREFIXES = (
    "engram_post_prelude.",
    "engram_core_gate.",
    "engram_pre_coda.",
)


def _is_embed_lr_param(name: str) -> bool:
    """True only for the exact embedding parameter names in _EMBED_LR_PARAM_NAMES."""
    return _strip_orig_mod(name) in _EMBED_LR_PARAM_NAMES


def _is_embed_no_decay_param(name: str) -> bool:
    """True for embedding-table parameters that must keep weight_decay=0."""
    return _strip_orig_mod(name) in _EMBED_NO_DECAY_PARAM_NAMES


def _is_embed_proj_param(name: str) -> bool:
    """True for linear embedding projections that inherit backbone weight decay."""
    return _strip_orig_mod(name) in _EMBED_PROJ_PARAM_NAMES


def _is_loop_ctrl_param(name: str) -> bool:
    """True for loop-control parameters damped by `loop_ctrl_lr_mult`.

    Matches `step_cond.*` (ConformalG2 / FourierFiLM loop conditioners) and the
    per-block DeltaLoop / v5 loop controls (`*delta_gate_*`, `*delta_erasure_logit`,
    `*delta_loop_scale`, `*x0r_beta`, `*da_bias`, `*moa_router.*`), plus the v4
    loop conditioning parameters (`v_res_lambdas`, `loop_step_emb`,
    `loop_attn_scales`, `loop_ffn_scales`, `loop_gate_bias`, `loop_gate_temp`).
    """
    n = _strip_orig_mod(name)
    return (
        n.startswith("step_cond.")
        or n.startswith("delta_gate_")
        or ".delta_gate_" in n
        or n.startswith("delta_erasure_logit")
        or ".delta_erasure_logit" in n
        or n.startswith("delta_loop_scale")
        or ".delta_loop_scale" in n
        or n.startswith("x0r_beta")
        or ".x0r_beta" in n
        or n.startswith("da_bias")
        or ".da_bias" in n
        or n.startswith("moa_router.")
        or ".moa_router." in n
        or "v_res_lambdas" in n
        or n.startswith("loop_step_emb.")
        or n.startswith("loop_attn_scales")
        or n.startswith("loop_ffn_scales")
        or "loop_gate_bias" in n
        or "loop_gate_temp" in n
    )


def _engram_ple_param_ids(model: nn.Module) -> Optional[set[int]]:
    """IDs of every parameter owned by an EngramPLESite module.

    Lazy import (engram.py does not import optim.py, and the import happens at call
    time) so module load order cannot create a cycle. Returns None when the class
    cannot be imported so callers can fall back to v4-only name signatures instead
    of accidentally matching legacy v1.5/v2 `engram_core_gate` (EngramGate) params.
    """
    try:
        from engram import EngramPLESite
    except Exception:
        return None
    ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, EngramPLESite):
            for p in mod.parameters():
                ids.add(id(p))
    return ids


# Fallback only used if engram.EngramPLESite cannot be imported: the v4 PLE site
# modules have `gate_proj.*` / `out_proj.weight`; legacy v1.5/v2 EngramGate has
# `k_proj` / `v_proj` / `dw_conv` / `h_norm` and never these names.
_ENGRAM_PLE_FALLBACK_SUFFIXES = (
    "gate_proj.weight",
    "gate_proj.bias",
    "out_proj.weight",
    "out_norm.weight",
)


def _is_engram_ple_param(
    name: str, p: nn.Parameter, ple_param_ids: Optional[set[int]]
) -> bool:
    """True for parameters of the Engram v4 PLE gate sites (never legacy gates/tables).

    When the module inspection is available (`ple_param_ids` is not None) membership
    is decided strictly by module identity, so legacy v1.5/v2 EngramGate parameters
    under the same `engram_core_gate.` attribute prefix are NOT matched.
    """
    if ple_param_ids is not None:
        return id(p) in ple_param_ids
    n = _strip_orig_mod(name)
    if not n.startswith(_ENGRAM_PLE_SITE_PREFIXES):
        return False
    if n.startswith("engram_pre_coda."):
        return n.endswith(_ENGRAM_PLE_FALLBACK_SUFFIXES) or n.endswith("h_norm.weight")
    return n.endswith(_ENGRAM_PLE_FALLBACK_SUFFIXES)


def resolve_engram_uni_lr_mult(
    engram_lr_mult: float,
    engram_uni_lr_mult: Optional[float] = None,
) -> float:
    """Resolve effective LR multiplier for `engram_table.engram_uni.weight` (P0-14).

    When `engram_uni_lr_mult is None`:
      - `engram_lr_mult <= 0.0` -> `0.0` (frozen alongside `engram_hash`)
      - `0.0 < engram_lr_mult < 1.0` -> `min(1.0, engram_lr_mult)` (damped SFT never leaks 1.0x)
      - `engram_lr_mult >= 1.0` -> `1.0` (dense unigram stays at 1.0x backbone LR)
    """
    if engram_uni_lr_mult is not None:
        val = float(engram_uni_lr_mult)
        if val < 0.0:
            raise ValueError(f"engram_uni_lr_mult must be >= 0, got {engram_uni_lr_mult}")
        return val
    e_mult = float(engram_lr_mult)
    if e_mult <= 0.0:
        return 0.0
    if e_mult < 1.0:
        return min(1.0, e_mult)
    return 1.0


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
    engram_sparse_adamw: bool = False,
    use_muon_gs: bool = False,
    use_pe6: bool = False,
    samuon_gamma: float = 1.0,
    engram_lazy_lion: bool = False,
    engram_beta2: float = 0.99,
    embed_lr_mult: float = 1.0,
    engram_ple_lr_mult: float = 1.0,
    loop_ctrl_lr_mult: float = 1.0,
    muon_hybrid_polar: bool = False,
    engram_uni_lr_mult: Optional[float] = None,
) -> torch.optim.Optimizer:
    """Build either AdamW or Muon+AdamW hybrid optimizer with clean param groups.

    Every param group stores `base_lr` so LR schedules can scale each group uniformly.

    Optional groups (only created when the matching multiplier is != 1.0, so the
    default call keeps the legacy grouping byte-identical for pretrain/KD/GRPO):
      - `embed_no_decay` (lr * embed_lr_mult, wd=0.0): embedding tables
        `tok_emb.weight` and optional `vocab_bias`.
      - `embed_decay` (lr * embed_lr_mult, wd=weight_decay): linear embedding
        projections `emb_proj_in.weight` / `emb_proj_out.weight` /
        `emb_proj_out_quad.weight` (inherit the backbone weight decay when
        weight_decay > 0; wd=0 when weight_decay=0).
      - `engram_ple` (lr * engram_ple_lr_mult, wd=0.0): the Engram v4 PLE gate-site
        parameters (EngramPLESite modules: engram_post_prelude / engram_core_gate /
        engram_pre_coda), separated from `engram_table.*` so engram_lr_mult=0.0 can
        freeze the hash/uni tables while the gates train at a damped LR (SFT: 0.1).
      - `loop_ctrl` (lr * loop_ctrl_lr_mult, wd=0.0): loop-control parameters
        (`step_cond.*`, `*delta_gate_*`, `*delta_erasure_logit`, `*delta_loop_scale`).
    """
    if engram_sparse_adamw and float(engram_weight_decay) > 0.0:
        warnings.warn(
            f"engram_sparse_adamw=True with engram_weight_decay={engram_weight_decay} > 0.0 "
            "only applies decoupled weight decay to active rows touched in a step (unlike dense "
            "AdamW, which decays untouched rows every step). Consider engram_weight_decay=0.0.",
            UserWarning,
            stacklevel=2,
        )
    opt_name = optimizer_name.lower()
    # Optional groups activate only on an explicit non-default multiplier; the
    # default (1.0) reproduces the legacy grouping exactly.
    use_embed_group = float(embed_lr_mult) != 1.0
    use_ple_group = float(engram_ple_lr_mult) != 1.0
    use_loop_ctrl_group = float(loop_ctrl_lr_mult) != 1.0
    ple_param_ids = _engram_ple_param_ids(model) if use_ple_group else set()
    split_engram_uni = bool(getattr(getattr(model, "cfg", None), "engram_split_uni_optim", False))
    eff_engram_uni_lr_mult = resolve_engram_uni_lr_mult(engram_lr_mult, engram_uni_lr_mult)
    use_engram_uni_group = (engram_uni_lr_mult is not None) or (
        split_engram_uni and eff_engram_uni_lr_mult != 1.0
    )
    if opt_name == "adamw":
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        engram_table_params: list[nn.Parameter] = []
        engram_uni_params: list[nn.Parameter] = []
        embed_params: list[nn.Parameter] = []
        embed_decay_params: list[nn.Parameter] = []
        engram_ple_params: list[nn.Parameter] = []
        loop_ctrl_params: list[nn.Parameter] = []

        for raw_name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            name = _strip_orig_mod(raw_name)
            if name.startswith("engram_table."):
                if name == "engram_table.engram_uni.weight":
                    if use_engram_uni_group:
                        engram_uni_params.append(p)
                    elif split_engram_uni:
                        # B5 fix: dense unigram table gets 1x LR + weight_decay (never 5x sparse hash LR).
                        decay_params.append(p)
                    else:
                        engram_table_params.append(p)
                else:
                    engram_table_params.append(p)
            elif use_ple_group and _is_engram_ple_param(name, p, ple_param_ids):
                engram_ple_params.append(p)
            elif use_loop_ctrl_group and _is_loop_ctrl_param(name):
                loop_ctrl_params.append(p)
            elif use_embed_group and _is_embed_no_decay_param(name):
                embed_params.append(p)
            elif use_embed_group and _is_embed_proj_param(name):
                embed_decay_params.append(p)
            elif (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
                or "scales" in name
                or "v_res_lambdas" in name
                or _is_no_decay_embedding_or_bias(name)
                or _is_no_decay_gate_or_cond(name)
            ):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        use_lazy_lion_engram = bool(engram_lazy_lion and engram_table_params)
        use_row_sparse_engram = bool(engram_sparse_adamw and not engram_lazy_lion and engram_table_params)
        groups: list[dict[str, Any]] = [
            {
                "name": "backbone_decay",
                "params": decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": weight_decay,
                "use_muon": False,
                "row_sparse": False,
                "lazy_lion": False,
            },
            {
                "name": "backbone_no_decay",
                "params": no_decay_params,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": 0.0,
                "use_muon": False,
                "row_sparse": False,
                "lazy_lion": False,
            },
        ]
        if embed_params:
            groups.append(
                {
                    "name": "embed_no_decay",
                    "params": embed_params,
                    "lr": lr * float(embed_lr_mult),
                    "base_lr": lr * float(embed_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
                }
            )
        if embed_decay_params:
            groups.append(
                {
                    "name": "embed_decay",
                    "params": embed_decay_params,
                    "lr": lr * float(embed_lr_mult),
                    "base_lr": lr * float(embed_lr_mult),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
                }
            )
        if loop_ctrl_params:
            groups.append(
                {
                    "name": "loop_ctrl",
                    "params": loop_ctrl_params,
                    "lr": lr * float(loop_ctrl_lr_mult),
                    "base_lr": lr * float(loop_ctrl_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
                }
            )
        if engram_ple_params:
            groups.append(
                {
                    "name": "engram_ple",
                    "params": engram_ple_params,
                    "lr": lr * float(engram_ple_lr_mult),
                    "base_lr": lr * float(engram_ple_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
                }
            )
        if engram_uni_params:
            groups.append(
                {
                    "name": "engram_uni",
                    "params": engram_uni_params,
                    "lr": lr * eff_engram_uni_lr_mult,
                    "base_lr": lr * eff_engram_uni_lr_mult,
                    "weight_decay": 0.0 if eff_engram_uni_lr_mult == 0.0 else float(weight_decay),
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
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
                    "row_sparse": use_row_sparse_engram,
                    "lazy_lion": use_lazy_lion_engram,
                    "lazy_lion_betas": (float(betas[0]), float(engram_beta2)),
                }
            )
        # Return MuonAdamW (with use_muon=False on all groups) so AdamW runs use
        # the exact same native fused AdamW kernel AND support device-side
        # found_inf skip semantics with zero host syncs.
        return MuonAdamW(
            groups,
            lr=lr,
            muon_lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_fused_adamw=(use_fused_adamw and torch.cuda.is_available()),
            batched_ns=False,
            compile_ns=False,
            slice_fused_projections=False,
        )

    if opt_name == "muon":
        # Detect fused QKV, Gate+Up, and PreludeGate.gate_proj so Muon orthogonalizes each
        # logical matrix independently (exact parity with unfused Muon + faster NS buckets).
        fused_splits_by_id: dict[int, tuple[int, tuple[int, ...]]] = {}
        for mod in model.modules():
            # Pass 2B: qkv_gate_proj (fused qkv + attn gate) takes priority over the
            # qkv_proj slice-view property so the fused Parameter gets 4-way splits.
            qkv_gate_w = getattr(mod, "qkv_gate_proj", None)
            qkv_gate_w = getattr(qkv_gate_w, "weight", None) if qkv_gate_w is not None else None
            if (
                isinstance(qkv_gate_w, nn.Parameter)
                and hasattr(mod, "q_dim")
                and hasattr(mod, "kv_dim")
                and hasattr(mod, "n_heads")
            ):
                fused_splits_by_id[id(qkv_gate_w)] = (
                    0,
                    (
                        int(mod.q_dim),
                        int(mod.kv_dim),
                        int(mod.kv_dim),
                        int(mod.n_heads),
                    ),
                )
            elif hasattr(mod, "qkv_proj") and hasattr(mod, "q_dim") and hasattr(mod, "kv_dim"):
                qkv_w = getattr(mod.qkv_proj, "weight", None)
                if isinstance(qkv_w, nn.Parameter):
                    fused_splits_by_id[id(qkv_w)] = (
                        0,
                        (
                            int(mod.q_dim),
                            int(mod.kv_dim),
                            int(mod.kv_dim),
                        ),
                    )
            if hasattr(mod, "gate_up_proj") and hasattr(mod, "d_ff"):
                gu_w = getattr(mod.gate_up_proj, "weight", None)
                if isinstance(gu_w, nn.Parameter):
                    fused_splits_by_id[id(gu_w)] = (0, (int(mod.d_ff), int(mod.d_ff)))
            if (
                hasattr(mod, "gate_proj")
                and hasattr(mod, "dim")
                and hasattr(mod, "h_norm")
                and hasattr(mod, "p_norm")
            ):
                gp_w = getattr(mod.gate_proj, "weight", None)
                if (
                    isinstance(gp_w, nn.Parameter)
                    and gp_w.ndim == 2
                    and gp_w.shape[1] == 2 * int(mod.dim)
                ):
                    fused_splits_by_id[id(gp_w)] = (1, (int(mod.dim), int(mod.dim)))

        muon_params: list[nn.Parameter] = []
        muon_param_splits: dict[int, tuple[int, ...]] = {}
        muon_param_split_dims: dict[int, int] = {}
        adam_decay_params: list[nn.Parameter] = []
        adam_no_decay_params: list[nn.Parameter] = []
        engram_table_params = []
        engram_uni_params = []
        embed_params: list[nn.Parameter] = []
        embed_decay_params: list[nn.Parameter] = []
        engram_ple_params: list[nn.Parameter] = []
        loop_ctrl_params: list[nn.Parameter] = []

        for raw_name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            name = _strip_orig_mod(raw_name)
            if name.startswith("engram_table."):
                if name == "engram_table.engram_uni.weight":
                    if use_engram_uni_group:
                        engram_uni_params.append(p)
                    elif split_engram_uni:
                        # B5 fix: dense unigram table gets 1x LR + weight_decay in AdamW (not Lazy Lion / 5x).
                        adam_decay_params.append(p)
                    else:
                        engram_table_params.append(p)
                else:
                    engram_table_params.append(p)
            elif use_ple_group and _is_engram_ple_param(name, p, ple_param_ids):
                engram_ple_params.append(p)
            elif use_loop_ctrl_group and _is_loop_ctrl_param(name):
                loop_ctrl_params.append(p)
            elif use_embed_group and _is_embed_no_decay_param(name):
                embed_params.append(p)
            elif use_embed_group and _is_embed_proj_param(name):
                embed_decay_params.append(p)
            elif (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
                or "scales" in name
                or "v_res_lambdas" in name
                or _is_no_decay_embedding_or_bias(name)
                or _is_no_decay_gate_or_cond(name)
            ):
                adam_no_decay_params.append(p)
            elif p.ndim == 2 and not _is_embedding_or_non_muon_2d(name):
                if id(p) in fused_splits_by_id:
                    s_dim, s_sizes = fused_splits_by_id[id(p)]
                    muon_param_splits[len(muon_params)] = s_sizes
                    if s_dim != 0:
                        muon_param_split_dims[len(muon_params)] = s_dim
                muon_params.append(p)
            else:
                adam_decay_params.append(p)

        groups = []
        if muon_params:
            groups.append(
                {
                    "name": "muon_2d",
                    "params": muon_params,
                    "param_splits": muon_param_splits,
                    "param_split_dims": muon_param_split_dims,
                    "lr": muon_lr,
                    "base_lr": muon_lr,
                    "weight_decay": 0.0 if use_muon_gs else muon_weight_decay,
                    "use_muon": True,
                    "use_muon_gs": bool(use_muon_gs),
                    "use_pe6": bool(use_pe6),
                    "samuon_gamma": float(samuon_gamma),
                    # W2-5: wire the previously unreachable use_hybrid_polar flag
                    # (HybridPolarGradM per-param path in MuonAdamW.step).
                    "use_hybrid_polar": bool(muon_hybrid_polar),
                    "row_sparse": False,
                    "lazy_lion": False,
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
                    "row_sparse": False,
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
                    "row_sparse": False,
                }
            )
        if embed_params:
            groups.append(
                {
                    "name": "embed_no_decay",
                    "params": embed_params,
                    "lr": lr * float(embed_lr_mult),
                    "base_lr": lr * float(embed_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                }
            )
        if embed_decay_params:
            groups.append(
                {
                    "name": "embed_decay",
                    "params": embed_decay_params,
                    "lr": lr * float(embed_lr_mult),
                    "base_lr": lr * float(embed_lr_mult),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                    "row_sparse": False,
                }
            )
        if loop_ctrl_params:
            groups.append(
                {
                    "name": "loop_ctrl",
                    "params": loop_ctrl_params,
                    "lr": lr * float(loop_ctrl_lr_mult),
                    "base_lr": lr * float(loop_ctrl_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                }
            )
        if engram_ple_params:
            groups.append(
                {
                    "name": "engram_ple",
                    "params": engram_ple_params,
                    "lr": lr * float(engram_ple_lr_mult),
                    "base_lr": lr * float(engram_ple_lr_mult),
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "row_sparse": False,
                }
            )
        if engram_uni_params:
            groups.append(
                {
                    "name": "engram_uni",
                    "params": engram_uni_params,
                    "lr": lr * eff_engram_uni_lr_mult,
                    "base_lr": lr * eff_engram_uni_lr_mult,
                    "weight_decay": 0.0 if eff_engram_uni_lr_mult == 0.0 else float(weight_decay),
                    "use_muon": False,
                    "row_sparse": False,
                    "lazy_lion": False,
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
                    "row_sparse": bool(engram_sparse_adamw and not engram_lazy_lion),
                    "lazy_lion": bool(engram_lazy_lion),
                    # Lazy Lion uses its own beta2 (default 0.99), NOT the AdamW (0.9, 0.95)
                    # default; store it explicitly so MuonAdamW.step never reads group["betas"].
                    "lazy_lion_betas": (float(betas[0]), float(engram_beta2)),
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
            slice_fused_projections=True,
        )

    raise ValueError(f"Unknown optimizer {optimizer_name!r}. Expected 'adamw' or 'muon'.")


def _partition_saved_param_names(
    saved_model_sd: dict[str, torch.Tensor],
    is_muon: bool,
    legacy_emb_decay: bool = False,
    legacy_gate_cond: bool = False,
    legacy_emb_proj_no_decay: bool = False,
    use_embed_group: bool = False,
    use_embed_decay_group: bool = False,
    use_ple_group: bool = False,
    use_loop_ctrl_group: bool = False,
    ple_param_names: Optional[set[str]] = None,
    exclude_names: Optional[set[str]] = None,
    split_engram_uni: bool = False,
    use_engram_uni_group: bool = False,
) -> dict[str, list[tuple[str, torch.Tensor]]]:
    """Reconstruct build_optimizer param-group membership for a saved state_dict."""
    _buffer_suffixes = (
        "canon_table",
        "inv_freq",
        "cos_cached",
        "sin_cached",
        "ema_mean_uni",
        "ema_mean_hash",
        "ema_steps",
    )
    buckets: dict[str, list[tuple[str, torch.Tensor]]] = {}
    non_muon_fn = (
        _is_legacy_embedding_or_non_muon_2d if legacy_gate_cond else _is_embedding_or_non_muon_2d
    )
    ple_names = ple_param_names or set()
    skip_names = exclude_names or set()

    for raw_name, tensor in saved_model_sd.items():
        name = _strip_orig_mod(raw_name)
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            continue
        if any(name.endswith(sfx) for sfx in _buffer_suffixes):
            continue
        if name in skip_names:
            continue

        is_no_decay = (
            tensor.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "scales" in name
            or "v_res_lambdas" in name
            or (not legacy_emb_decay and _is_no_decay_embedding_or_bias(name))
            or (not legacy_gate_cond and _is_no_decay_gate_or_cond(name))
            or (legacy_emb_proj_no_decay and _is_legacy_emb_proj_no_decay(name))
        )
        if name.startswith("engram_table."):
            if name == "engram_table.engram_uni.weight":
                if use_engram_uni_group:
                    gname = "engram_uni"
                elif split_engram_uni:
                    gname = "adamw_decay" if is_muon else "backbone_decay"
                else:
                    gname = "engram_tables"
            else:
                gname = "engram_tables"
        elif use_ple_group and (
            name in ple_names
            or "engram_ple" in name
            or (
                not ple_names
                and name.startswith(_ENGRAM_PLE_SITE_PREFIXES)
                and name.endswith(_ENGRAM_PLE_FALLBACK_SUFFIXES)
            )
        ):
            gname = "engram_ple"
        elif use_loop_ctrl_group and _is_loop_ctrl_param(name):
            gname = "loop_ctrl"
        elif use_embed_group and _is_embed_no_decay_param(name):
            gname = "embed_no_decay"
        elif use_embed_group and use_embed_decay_group and _is_embed_proj_param(name):
            gname = "embed_decay"
        elif use_embed_group and not use_embed_decay_group and _is_embed_lr_param(name):
            # Legacy saved checkpoint: embed_no_decay held tok_emb + emb_proj_*.
            gname = "embed_no_decay"
        elif is_muon:
            if is_no_decay:
                gname = "adamw_no_decay"
            elif tensor.ndim == 2 and not non_muon_fn(name):
                gname = "muon_2d"
            else:
                gname = "adamw_decay"
        else:
            if is_no_decay:
                gname = "backbone_no_decay"
            else:
                gname = "backbone_decay"
        buckets.setdefault(gname, []).append((name, tensor))
    return buckets


def _state_dir0_size(st: dict[str, Any]) -> Optional[int]:
    """Row count (dim-0 size) of an optimizer state entry's parameter-shaped tensor.

    P2-B: state entries are dicts, not tensors -- reading `.shape[0]` off the dict
    itself raised AttributeError when resuming legacy unfused q/k/v + gate state
    into qkv_gate_proj. Pick the first param-shaped (ndim >= 1) tensor, honoring
    the row_step special case like _state_matches_shape does.
    """
    for k, v in st.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            if k == "row_step":
                continue
            return int(v.shape[0])
    return None


def _fuse_state_entries(
    states: list[dict[str, Any]],
    expected_shape: torch.Size,
) -> Optional[dict[str, Any]]:
    """Concatenate per-parameter optimizer state tensors along dim=0 for fused params."""
    if not states or any(not st for st in states):
        return None
    keys = set(states[0].keys())
    if any(set(st.keys()) != keys for st in states[1:]):
        return None
    fused: dict[str, Any] = {}
    for k in keys:
        vals = [st[k] for st in states]
        if all(isinstance(v, torch.Tensor) and v.ndim >= 1 for v in vals):
            try:
                cat = torch.cat(vals, dim=0)
            except RuntimeError:
                return None
            if k == "row_step" and len(expected_shape) == 2 and cat.shape == (expected_shape[0],):
                fused[k] = cat
                continue
            if cat.shape != expected_shape:
                return None
            fused[k] = cat
        else:
            v0 = vals[0]
            fused[k] = v0.clone() if isinstance(v0, torch.Tensor) else v0
    return fused


def _slice_state_entry_rows(
    st: dict[str, Any],
    start: int,
    end: int,
) -> Optional[dict[str, Any]]:
    """Slice every row-shaped optimizer state tensor along dim 0 to `[start, end)`.

    P1-10: used to split a legacy fused `qkv_gate_proj.weight` state into the
    qkv head rows and the gate tail rows. Scalar (0-d) state such as `step` is
    cloned unchanged; any row-shaped tensor too short for the slice makes the
    entry incompatible (returns None) instead of silently misaligning state.
    """
    if not st or start < 0 or end < start:
        return None
    out: dict[str, Any] = {}
    for k, v in st.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            if v.shape[0] < end:
                return None
            if start == 0 and end == v.shape[0]:
                out[k] = v.clone()
            else:
                out[k] = v[start:end].contiguous()
        elif isinstance(v, torch.Tensor):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


def _state_matches_shape(st: dict[str, Any], expected_shape: torch.Size) -> bool:
    for k, v in st.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            if k == "row_step" and len(expected_shape) == 2 and v.shape == (expected_shape[0],):
                continue
            if v.shape != expected_shape:
                return False
    return True


def _state_compatible_with_group(st: dict[str, Any], group: dict[str, Any]) -> bool:
    if not st:
        return False
    if bool(group.get("use_hybrid_polar", False)):
        return "momentum_buffer" in st
    if bool(group.get("use_muon", False)):
        return "momentum_buffer" in st
    if bool(group.get("lazy_lion", False)):
        # Lazy Lion keeps a single BF16 `exp_avg` momentum buffer (no exp_avg_sq,
        # no step). Without this branch the final return below rejects every
        # lazy_lion state, silently dropping the engram momentum on resume.
        # Must also reject AdamW/row_sparse states (which have exp_avg_sq) so an
        # AdamW checkpoint is never mistaken for a Lazy Lion state.
        return "exp_avg" in st and "exp_avg_sq" not in st
    if bool(group.get("row_sparse", False)):
        return "exp_avg" in st and "exp_avg_sq" in st
    return "exp_avg" in st and "exp_avg_sq" in st and "step" in st


def _clone_state_entry(st: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}


def _load_state_dict_preserving_row_step(
    optimizer: torch.optim.Optimizer,
    sd: dict[str, Any],
) -> None:
    # Snapshot the saved state dtypes per param so we can restore them after load
    # when torch.optim.preserve_state_dtype_on_load is unavailable (older torch)
    # -- without it, load_state_dict casts bf16 state (e.g. Lazy Lion exp_avg) to
    # the param dtype (fp32), silently doubling optimizer VRAM and changing math.
    saved_dtypes: dict[int, dict[str, torch.dtype]] = {}
    saved_state = sd.get("state", {})
    for pid, st in saved_state.items():
        if isinstance(st, dict):
            saved_dtypes[int(pid)] = {
                k: v.dtype for k, v in st.items() if isinstance(v, torch.Tensor)
            }

    preserve_ctx = getattr(torch.optim, "preserve_state_dtype_on_load", None)
    if callable(preserve_ctx):
        with preserve_ctx(True):
            optimizer.load_state_dict(sd)
    else:
        optimizer.load_state_dict(sd)

    # Restore saved dtypes for state tensors that load_state_dict may have cast.
    # Map saved param ids -> current params via the param_groups ordering.
    cur_params: list[torch.Tensor] = []
    for g in optimizer.param_groups:
        cur_params.extend(g["params"])
    saved_groups = sd.get("param_groups", [])
    saved_order: list[int] = []
    for sg in saved_groups:
        saved_order.extend(int(pid) for pid in sg.get("params", []))
    # P2-38: preserve saved uint16 row_step counters when KOPT_ROW_STEP_UINT16 is
    # set (and the param lives on CUDA, the only device whose row-sparse kernels
    # support uint16); otherwise normalize to int64 as before.
    keep_uint16_row_step = bool(getattr(_sparse_adamw_mod, "_ROW_STEP_UINT16", False))
    for p, st in optimizer.state.items():
        if not isinstance(st, dict):
            continue
        rs = st.get("row_step")
        if isinstance(rs, torch.Tensor):
            if rs.dtype == torch.uint16 and keep_uint16_row_step and p.is_cuda:
                continue
            if rs.dtype != torch.int64:
                st["row_step"] = rs.to(dtype=torch.int64)
    # Walk current params in order; match to saved ids by position within groups.
    if len(saved_order) == len(cur_params):
        for pid, p in zip(saved_order, cur_params):
            st = optimizer.state.get(p)
            if not isinstance(st, dict):
                continue
            # P2-21 (r2): a deserialized transient `clip_coef` must never survive
            # the load -- resuming an old train.py checkpoint into SFT/KD/GRPO
            # (which never set/clear it) would apply a stale clip on step 1.
            st.pop("clip_coef", None)
            dtypes = saved_dtypes.get(pid)
            if not dtypes:
                continue
            for k, dt in dtypes.items():
                v = st.get(k)
                if isinstance(v, torch.Tensor) and v.dtype != dt:
                    if k == "row_step" and dt == torch.uint16 and keep_uint16_row_step and p.is_cuda:
                        st[k] = v.to(dtype=torch.uint16)
                    elif dt == torch.int8:
                        # P1-2 (r2): on torch without preserve_state_dtype_on_load,
                        # load_state_dict casts int8 state (exp_avg_sq) to the param
                        # dtype (fp32). Restore int8 explicitly -- casting fp32 back
                        # to int8 truncates, but the companion float `exp_avg_sq_scale`
                        # survives the cast unchanged, so `_validate_and_migrate_
                        # exp_avg_sq_state_` dequantizes float+scale safely instead of
                        # treating the codes as raw v.
                        st[k] = v.to(dtype=torch.int8)
                    elif v.dtype.is_floating_point and dt.is_floating_point:
                        st[k] = v.to(dtype=dt)

    # P2-21 (r2): strip a deserialized transient `clip_coef` from param_groups as
    # well (it is serialized at the group level, not per-param state).
    for g in optimizer.param_groups:
        g.pop("clip_coef", None)


def load_optimizer_state_compat(
    optimizer: torch.optim.Optimizer,
    saved_opt_sd: dict[str, Any],
    model: nn.Module,
    saved_model_sd: Optional[dict[str, torch.Tensor]] = None,
    strict_manifest: bool = False,
) -> str:
    """Load optimizer state_dict with seamless unfused -> fused state migration & safe fallback.

    Handles three cases cleanly:
      1. Exact layout match: loads directly (preserving `param_splits` on fused Muon groups).
      2. Legacy unfused checkpoint (`q/k/v_proj`, `gate/up_proj`, 8-table `engram_table`)
         resumed into a fused model: automatically concatenates Muon `momentum_buffer` and
         AdamW `exp_avg`/`exp_avg_sq` tensors along dim=0 so zero momentum is lost.
      3. Incompatible optimizer layout (e.g. optimizer type switch or unexpected mismatch):
         retains any matching parameter states and cleanly resets only mismatched buffers.

    Returns a short human-readable status string describing what happened.
    """
    saved_groups = saved_opt_sd.get("param_groups", [])
    saved_state = saved_opt_sd.get("state", {})

    if strict_manifest and not saved_groups:
        raise RuntimeError(
            "Fail-closed optimizer resume mismatch: saved optimizer state has empty param_groups"
        )

    # 1. Check for exact layout + shape match first.
    exact_match = bool(saved_groups) and (len(saved_groups) == len(optimizer.param_groups))
    if exact_match:
        for sg, cg in zip(saved_groups, optimizer.param_groups):
            if sg.get("name") != cg.get("name"):
                exact_match = False
                break
            if bool(sg.get("use_muon", False)) != bool(cg.get("use_muon", False)):
                exact_match = False
                break
            if bool(sg.get("use_hybrid_polar", False)) != bool(cg.get("use_hybrid_polar", False)):
                exact_match = False
                break
            if bool(sg.get("hpgm_center", True)) != bool(cg.get("hpgm_center", True)):
                exact_match = False
                break
            if bool(sg.get("row_sparse", False)) != bool(cg.get("row_sparse", False)):
                exact_match = False
                break
            if bool(sg.get("lazy_lion", False)) != bool(cg.get("lazy_lion", False)):
                exact_match = False
                break
            if bool(sg.get("use_muon_gs", False)) != bool(cg.get("use_muon_gs", False)):
                exact_match = False
                break
            if bool(sg.get("use_pe6", False)) != bool(cg.get("use_pe6", False)):
                exact_match = False
                break
            if float(sg.get("samuon_gamma", 1.0)) != float(cg.get("samuon_gamma", 1.0)):
                exact_match = False
                break
            if len(sg.get("params", [])) != len(cg["params"]):
                exact_match = False
                break
            for pid, p in zip(sg["params"], cg["params"]):
                st = saved_state.get(pid)
                if st:
                    if (
                        not _state_matches_shape(st, p.shape)
                        or not _state_compatible_with_group(st, cg)
                    ):
                        exact_match = False
                        break
                elif strict_manifest and saved_state:
                    exact_match = False
                    break
            if not exact_match:
                break

    if exact_match:
        # Preserve current CLI hyperparameters (lr, base_lr, weight_decay, betas, eps,
        # momentum, param_splits, row_sparse) instead of letting saved group dicts overwrite them.
        _preserve_keys = (
            "lr",
            "base_lr",
            "weight_decay",
            "betas",
            "eps",
            "momentum",
            "nesterov",
            "ns_steps",
            "param_splits",
            "param_split_dims",
            "row_sparse",
            "lazy_lion",
            "lazy_lion_betas",
            "use_muon_gs",
            "use_pe6",
            "samuon_gamma",
            "use_hybrid_polar",
            "hpgm_center",
        )
        preserved = [
            {k: g[k] for k in _preserve_keys if k in g}
            for g in optimizer.param_groups
        ]
        _load_state_dict_preserving_row_step(optimizer, saved_opt_sd)
        for g, saved_h in zip(optimizer.param_groups, preserved):
            g.update(saved_h)
        return "exact"

    # 2. Attempt name-based state fusion from saved_model_sd (unfused -> fused resume).
    is_cur_muon = any(
        bool(g.get("use_muon", False)) or g.get("name") == "muon_2d"
        for g in optimizer.param_groups
    )
    is_saved_muon = any(
        bool(g.get("use_muon", False)) or g.get("name") == "muon_2d"
        for g in saved_groups
    )

    if saved_model_sd is not None and saved_groups and (is_cur_muon == is_saved_muon):
        old_name_to_state: dict[str, dict[str, Any]] = {}
        align_ok = False
        saved_group_names = {sg.get("name", "") for sg in saved_groups}
        saved_has_embed = (
            "embed_no_decay" in saved_group_names
            or "embed_decay" in saved_group_names
        )
        saved_has_embed_decay = "embed_decay" in saved_group_names
        saved_has_ple = "engram_ple" in saved_group_names
        saved_has_loop_ctrl = "loop_ctrl" in saved_group_names
        saved_has_engram_uni = "engram_uni" in saved_group_names
        ple_ids = _engram_ple_param_ids(model)
        ple_names = {
            _strip_orig_mod(name)
            for name, p in model.named_parameters()
            if ple_ids is not None and id(p) in ple_ids
        }
        frozen_names = {
            _strip_orig_mod(name)
            for name, p in model.named_parameters()
            if not p.requires_grad
        }
        exclude_candidates: list[Optional[set[str]]] = (
            [frozen_names, None] if frozen_names else [None]
        )
        for exc_names in exclude_candidates:
            for split_engram_uni in (False, True):
                for legacy_gate_cond in (False, True):
                    for legacy_emb_decay in (False, True):
                        for legacy_emb_proj_nd in (False, True):
                            saved_buckets = _partition_saved_param_names(
                                saved_model_sd,
                                is_muon=is_saved_muon,
                                legacy_emb_decay=legacy_emb_decay,
                                legacy_gate_cond=legacy_gate_cond,
                                legacy_emb_proj_no_decay=legacy_emb_proj_nd,
                                use_embed_group=saved_has_embed,
                                use_embed_decay_group=saved_has_embed_decay,
                                use_ple_group=saved_has_ple,
                                use_loop_ctrl_group=saved_has_loop_ctrl,
                                ple_param_names=ple_names,
                                exclude_names=exc_names,
                                split_engram_uni=split_engram_uni,
                                use_engram_uni_group=saved_has_engram_uni,
                            )
                            cand_map: dict[str, dict[str, Any]] = {}
                            ok = True
                            for sg in saved_groups:
                                gname = sg.get("name", "")
                                cand = saved_buckets.get(gname, [])
                                sg_pids = sg.get("params", [])
                                if len(cand) != len(sg_pids):
                                    ok = False
                                    break
                                for pid, (pname, ptensor) in zip(sg_pids, cand):
                                    st = saved_state.get(pid)
                                    if st:
                                        if not _state_matches_shape(st, ptensor.shape):
                                            ok = False
                                            break
                                        cand_map[pname] = st
                                if not ok:
                                    break
                            if ok:
                                old_name_to_state = cand_map
                                align_ok = True
                                break
                        if align_ok:
                            break
                    if align_ok:
                        break
                if align_ok:
                    break
            if align_ok:
                break

        if align_ok:
            param_id_to_name = {
                id(p): _strip_orig_mod(name) for name, p in model.named_parameters()
            }
            # P1-10: current param shapes by name, used to validate legacy fused
            # qkv_gate_proj row splits (qkv head + gate tail) before slicing state.
            name_to_param_shape = {
                _strip_orig_mod(name): p.shape for name, p in model.named_parameters()
            }
            cur_sd = optimizer.state_dict()
            new_state: dict[int, dict[str, Any]] = {}
            matched = 0
            fused = 0
            reset = 0

            # Pre-collect legacy engram table names in exact order
            legacy_t2 = sorted(
                (
                    k
                    for k in old_name_to_state
                    if k.startswith("engram_table.tables_2gram.")
                    and k.endswith(".weight")
                    and len(k.split(".")) >= 3
                    and k.split(".")[2].isdigit()
                ),
                key=lambda s: int(s.split(".")[2]),
            )
            legacy_t3 = sorted(
                (
                    k
                    for k in old_name_to_state
                    if k.startswith("engram_table.tables_3gram.")
                    and k.endswith(".weight")
                    and len(k.split(".")) >= 3
                    and k.split(".")[2].isdigit()
                ),
                key=lambda s: int(s.split(".")[2]),
            )
            legacy_eng_names = legacy_t2 + legacy_t3

            for cg, cg_sd in zip(optimizer.param_groups, cur_sd["param_groups"]):
                for p, new_pid in zip(cg["params"], cg_sd["params"]):
                    pname = param_id_to_name.get(id(p), "")
                    if (
                        pname in old_name_to_state
                        and _state_matches_shape(old_name_to_state[pname], p.shape)
                        and _state_compatible_with_group(old_name_to_state[pname], cg)
                    ):
                        new_state[new_pid] = _clone_state_entry(old_name_to_state[pname])
                        matched += 1
                        continue

                    fused_st: Optional[dict[str, Any]] = None
                    if pname.endswith(".attn.qkv_proj.weight"):
                        prefix = pname[: -len("qkv_proj.weight")]
                        src_names = [
                            prefix + "q_proj.weight",
                            prefix + "k_proj.weight",
                            prefix + "v_proj.weight",
                        ]
                        if all(n in old_name_to_state for n in src_names):
                            fused_st = _fuse_state_entries(
                                [old_name_to_state[n] for n in src_names], p.shape
                            )
                        else:
                            # P1-10: legacy Pass-2B fused qkv_gate_proj.weight ->
                            # take the qkv HEAD rows (gate rows live at the tail and
                            # migrate to attn_gate_proj.weight below).
                            legacy_fused = old_name_to_state.get(prefix + "qkv_gate_proj.weight")
                            if legacy_fused is not None:
                                fused_rows = _state_dir0_size(legacy_fused)
                                gate_shape = name_to_param_shape.get(prefix + "attn_gate_proj.weight")
                                expected_rows = p.shape[0] + (
                                    int(gate_shape[0]) if gate_shape is not None else 0
                                )
                                if fused_rows is not None and fused_rows == expected_rows:
                                    head = _slice_state_entry_rows(legacy_fused, 0, p.shape[0])
                                    if head is not None and _state_matches_shape(head, p.shape):
                                        fused_st = head
                    elif pname.endswith(".attn.qkv_gate_proj.weight"):
                        # Pass 2B: legacy (qkv_proj + gate_proj) or (q/k/v_proj + gate_proj)
                        # -> fused qkv_gate_proj. Muon groups keep the qkv momentum buffer
                        # exactly and zero-init the gate rows (legacy gate was AdamW).
                        prefix = pname[: -len("qkv_gate_proj.weight")]
                        gate_src = prefix + "gate_proj.weight"
                        qkv_src = prefix + "qkv_proj.weight"
                        qk, kk, vk = (
                            prefix + "q_proj.weight",
                            prefix + "k_proj.weight",
                            prefix + "v_proj.weight",
                        )
                        qkv_st: Optional[dict[str, Any]] = None
                        if qkv_src in old_name_to_state:
                            qkv_st = old_name_to_state[qkv_src]
                        elif all(n in old_name_to_state for n in (qk, kk, vk)):
                            # P2-B: old_name_to_state[gate_src] is a state dict, not a
                            # tensor; take the gate row count from its param-shaped
                            # tensor via _state_dir0_size.
                            qkv_rows: Optional[int] = None
                            if gate_src in old_name_to_state:
                                gate_rows = _state_dir0_size(old_name_to_state[gate_src])
                                if gate_rows is not None and p.shape[0] > gate_rows:
                                    qkv_rows = p.shape[0] - gate_rows
                            qkv_st = _fuse_state_entries(
                                [old_name_to_state[n] for n in (qk, kk, vk)],
                                torch.Size([qkv_rows, p.shape[1]])
                                if qkv_rows is not None
                                else p.shape,
                            )
                        if qkv_st is not None and gate_src in old_name_to_state:
                            gate_st = old_name_to_state[gate_src]
                            fused_st = _fuse_state_entries([qkv_st, gate_st], p.shape)
                            if fused_st is None and bool(cg.get("use_muon", False)):
                                # Mixed muon(qkv)/adamw(gate) legacy states: preserve the
                                # qkv momentum buffer, zero-init the gate rows.
                                mb = qkv_st.get("momentum_buffer")
                                if isinstance(mb, torch.Tensor) and mb.ndim == 2:
                                    gate_rows = p.shape[0] - mb.shape[0]
                                    if gate_rows > 0:
                                        fused_st = {
                                            "momentum_buffer": torch.cat(
                                                (
                                                    mb,
                                                    torch.zeros(
                                                        gate_rows,
                                                        p.shape[1],
                                                        dtype=mb.dtype,
                                                        device=mb.device,
                                                    ),
                                                ),
                                                dim=0,
                                            )
                                        }
                    elif pname.endswith(".attn.attn_gate_proj.weight"):
                        # P0 routing fix (W2-5): attn_gate_proj.weight now routes to
                        # AdamW wd=0 (zero-init gate) instead of Muon. Checkpoints
                        # saved under the old routing carry a Muon momentum_buffer
                        # for this param; zero-init the AdamW state (same precedent
                        # as the qkv_gate_proj gate rows above: gate state is
                        # re-initialized, never silently dropped).
                        # P1-10: also resolve legacy sources -- the unfused
                        # `gate_proj.weight` (direct same-shape map) and the Pass-2B
                        # fused `qkv_gate_proj.weight` (gate TAIL rows).
                        prefix = pname[: -len("attn_gate_proj.weight")]
                        legacy_st = old_name_to_state.get(pname)
                        if legacy_st is None:
                            legacy_gate = old_name_to_state.get(prefix + "gate_proj.weight")
                            if legacy_gate is not None and _state_matches_shape(legacy_gate, p.shape):
                                legacy_st = legacy_gate
                        if legacy_st is None:
                            legacy_fused = old_name_to_state.get(prefix + "qkv_gate_proj.weight")
                            if legacy_fused is not None:
                                fused_rows = _state_dir0_size(legacy_fused)
                                qkv_shape = name_to_param_shape.get(prefix + "qkv_proj.weight")
                                if (
                                    fused_rows is not None
                                    and qkv_shape is not None
                                    and fused_rows == int(qkv_shape[0]) + p.shape[0]
                                ):
                                    tail = _slice_state_entry_rows(
                                        legacy_fused, fused_rows - p.shape[0], fused_rows
                                    )
                                    if tail is not None and _state_matches_shape(tail, p.shape):
                                        legacy_st = tail
                        if (
                            legacy_st is not None
                            and "momentum_buffer" in legacy_st
                            and not bool(cg.get("use_muon", False))
                            and not bool(cg.get("use_hybrid_polar", False))
                        ):
                            fused_st = {
                                "exp_avg": torch.zeros_like(p),
                                "exp_avg_sq": torch.zeros_like(p),
                                "step": torch.zeros(
                                    (), dtype=torch.float32, device=p.device
                                ),
                            }
                        elif (
                            legacy_st is not None
                            and _state_matches_shape(legacy_st, p.shape)
                            and _state_compatible_with_group(legacy_st, cg)
                        ):
                            new_state[new_pid] = _clone_state_entry(legacy_st)
                            matched += 1
                            continue
                    elif pname.endswith(".attn.attn_gate_bias"):
                        # P0-5: gate bias is now a standalone `attn_gate_bias` param.
                        # Legacy gate_proj.bias maps directly (same shape, no fuse).
                        prefix = pname[: -len("attn_gate_bias")]
                        gb_src = prefix + "gate_proj.bias"
                        # Also accept the old fused qkv_gate_proj.bias layout:
                        # take the gate rows (tail) from it.
                        old_fused_b = prefix + "qkv_gate_proj.bias"
                        if gb_src in old_name_to_state:
                            gst = old_name_to_state[gb_src]
                            # P2-22 (r2): check group compatibility, not just shape --
                            # strict mode must fail closed on corrupt legacy bias
                            # state (e.g. a momentum_buffer in an AdamW group) instead
                            # of installing it and keyerroring on the next step.
                            if _state_matches_shape(gst, p.shape) and _state_compatible_with_group(
                                gst, cg
                            ):
                                new_state[new_pid] = _clone_state_entry(gst)
                                matched += 1
                                continue
                        if old_fused_b in old_name_to_state:
                            # Clone before slicing: old_name_to_state entries alias the
                            # caller's saved checkpoint payload, and mutating them here
                            # corrupted the payload for any subsequent resume attempt
                            # (strict mode then failed alignment on the shrunken state).
                            gst = _clone_state_entry(old_name_to_state[old_fused_b])
                            for sk, sv in gst.items():
                                if isinstance(sv, torch.Tensor) and sv.ndim == 1 and sv.shape[0] > p.shape[0]:
                                    gst[sk] = sv[-p.shape[0]:].contiguous()
                            if _state_matches_shape(gst, p.shape) and _state_compatible_with_group(
                                gst, cg
                            ):
                                new_state[new_pid] = _clone_state_entry(gst)
                                matched += 1
                                continue
                    elif pname.endswith(".attn.qkv_gate_proj.bias"):
                        # Legacy fused-bias checkpoints (pre-P0-5): the fused bias no
                        # longer exists as a parameter. The gate rows were migrated
                        # into `attn_gate_bias` above; nothing to do here.
                        continue
                    elif pname.endswith("emb_proj_out_quad.weight"):
                        # Pass 2B: legacy emb_proj_out + emb_proj_quad -> fused head.
                        prefix = pname[: -len("emb_proj_out_quad.weight")]
                        src_names = [
                            prefix + "emb_proj_out.weight",
                            prefix + "emb_proj_quad.weight",
                        ]
                        if all(n in old_name_to_state for n in src_names):
                            fused_st = _fuse_state_entries(
                                [old_name_to_state[n] for n in src_names], p.shape
                            )
                    elif pname.endswith(".ffn.gate_up_proj.weight"):
                        prefix = pname[: -len("gate_up_proj.weight")]
                        src_names = [
                            prefix + "gate_proj.weight",
                            prefix + "up_proj.weight",
                        ]
                        if all(n in old_name_to_state for n in src_names):
                            fused_st = _fuse_state_entries(
                                [old_name_to_state[n] for n in src_names], p.shape
                            )
                    elif pname == "engram_table.table.weight" and legacy_eng_names:
                        fused_st = _fuse_state_entries(
                            [old_name_to_state[n] for n in legacy_eng_names], p.shape
                        )

                    if fused_st is not None and _state_compatible_with_group(fused_st, cg):
                        new_state[new_pid] = fused_st
                        fused += 1
                    else:
                        reset += 1

            if strict_manifest and (reset > 0 or (saved_state and (matched + fused) == 0)):
                raise RuntimeError(
                    f"Fail-closed optimizer resume mismatch during state migration "
                    f"(matched={matched}, fused={fused}, reset={reset})"
                )
            cur_sd["state"] = new_state
            _load_state_dict_preserving_row_step(optimizer, cur_sd)
            return f"fused_migrated (matched={matched}, fused={fused}, reset={reset})"

    # 3. Safe fallback (or fail-closed when strict_manifest=True, arXiv:2612.40610).
    if strict_manifest:
        raise RuntimeError(
            f"Fail-closed optimizer resume mismatch "
            f"(saved_muon={is_saved_muon}, current_muon={is_cur_muon}, "
            f"saved_groups={len(saved_groups)}, current_groups={len(optimizer.param_groups)})"
        )
    optimizer.state.clear()
    return (
        f"reset_mismatched (saved_muon={is_saved_muon}, current_muon={is_cur_muon}, "
        f"saved_groups={len(saved_groups)}, current_groups={len(optimizer.param_groups)})"
    )


# P1-4 (r2): centralized FP8-CE resolution shared by all four trainers
# (train.py, train_kd.py, train_sft.py, train_grpo.py) so every stage applies
# the SAME muon guard, backend/eligibility check and quad-RBF effectiveness
# requirement, and checkpoint metadata only ever records fp8_ce when it is
# actually effective (previously train_kd/train_sft set cfg.fp8_ce=True with no
# muon/backend/eligibility guard and persisted it while no loss consumed it).
_FP8_CE_BACKENDS = ("auto", "triton")


def resolve_fp8_ce_flag(
    cfg: Any,
    args: Any,
    *,
    stage: str,
    resume_payload: Optional[dict[str, Any]] = None,
    inherit_checkpoint: bool = False,
    quad_rbf_effective: Optional[bool] = None,
) -> bool:
    """Resolve the effective fp8_ce flag once, identically for every trainer.

    Precedence: --no-fp8-ce > --fp8-ce > (pretrain only) checkpoint inheritance
    > cfg default (KD/SFT/GRPO default OFF, never inherited silently).

    Guardrails applied when the flag would be enabled:
      - ce_backend outside {"auto", "triton"} never receives fp8_ce (cce /
        cce_torch_compile / chunked / liger have no FP8-logit path);
      - Muon runs force-disable fp8_ce unless --allow-fp8-ce-with-muon
        (FP8 e4m3 backward grad quantization caused the RTX 5090 #347
        val_loss/grad-norm sawtooth);
      - on CUDA the active device + d_emb must pass triton_ce._fp8_ce_eligible
        (sm >= 8.9, padded d_emb >= 32);
      - when ``quad_rbf_effective`` is False the flag is force-disabled: fp8_ce
        is only threaded through the quad-RBF CE kernels, so a non-quad run
        would record fp8_ce as active while it is silently inert.

    Sets ``cfg.fp8_ce`` and returns the effective bool. ``stage`` labels the
    warnings (e.g. "pretrain", "kd", "sft", "grpo").
    """
    requested = False
    if bool(getattr(args, "no_fp8_ce", False)):
        requested = False
    elif bool(getattr(args, "fp8_ce", False)):
        requested = True
    elif inherit_checkpoint and resume_payload is not None:
        ckpt_fp8_meta = resume_payload.get("fp8", {}) or {}
        if bool(ckpt_fp8_meta.get("fp8_ce", False)):
            requested = True
            print(
                f"[fp8-ce:{stage}] resuming checkpoint with fp8_ce=True (from fp8_meta); "
                f"use --no-fp8-ce to disable for cooldown",
                flush=True,
            )
        else:
            # resume payload without fp8_ce meta: fall back to the cfg default
            # (matches the original train.py resolve_fp8_ce precedence).
            requested = bool(getattr(cfg, "fp8_ce", False))
    else:
        requested = bool(getattr(cfg, "fp8_ce", False))
        if requested and not inherit_checkpoint:
            print(
                f"[fp8-ce:{stage}] checkpoint config had fp8_ce=True; forcing fp8_ce=False "
                f"for {stage} (FP8 e4m3 backward sawtooth #347). Pass --fp8-ce to opt in.",
                flush=True,
            )
            requested = False

    enabled = bool(requested)
    if enabled:
        ce_backend = str(getattr(cfg, "ce_backend", "auto")).lower()
        if ce_backend not in _FP8_CE_BACKENDS:
            print(
                f"[fp8-ce:{stage}] warning: ce_backend={ce_backend!r} does not support FP8 "
                f"logits; fp8_ce force-disabled.",
                flush=True,
            )
            enabled = False
        elif str(getattr(args, "optimizer", "adamw")).lower() == "muon" and not bool(
            getattr(args, "allow_fp8_ce_with_muon", False)
        ):
            print(
                f"[fp8-ce:{stage}] WARNING: --fp8-ce is disabled by default on Muon runs: "
                f"FP8 e4m3 backward grad quantization caused val_loss/gn sawtooth "
                f"instability on RTX 5090 (#347). Pass --allow-fp8-ce-with-muon to "
                f"override, or --no-fp8-ce to silence this message.",
                flush=True,
            )
            enabled = False
        elif quad_rbf_effective is False:
            print(
                f"[fp8-ce:{stage}] warning: fp8_ce is only honored by the quad-RBF CE "
                f"kernels and this run has no effective quad-RBF head; fp8_ce "
                f"force-disabled (it would be recorded as active while inert).",
                flush=True,
            )
            enabled = False
        elif torch.cuda.is_available():
            from triton_ce import _fp8_ce_eligible

            cuda_dev = torch.device("cuda", torch.cuda.current_device())
            d_emb = int(getattr(cfg, "d_emb", 64))
            if not _fp8_ce_eligible(cuda_dev, d_emb):
                print(
                    f"[fp8-ce:{stage}] warning: active CUDA device or d_emb={d_emb} is not "
                    f"FP8 CE eligible (requires sm >= 8.9 and padded d_emb >= 32); "
                    f"fp8_ce force-disabled.",
                    flush=True,
                )
                enabled = False
            else:
                print(
                    f"[fp8-ce:{stage}] WARNING: FP8 e4m3 backward grad quantization is "
                    f"active. This can cause val_loss/gn sawtooth instability on some "
                    f"runs. Use --no-fp8-ce if you see oscillating grad norms or val_loss.",
                    flush=True,
                )
        else:
            print(
                f"[fp8-ce:{stage}] WARNING: FP8 e4m3 backward grad quantization is active. "
                f"This can cause val_loss/gn sawtooth instability on some runs. "
                f"Use --no-fp8-ce if you see oscillating grad norms or val_loss.",
                flush=True,
            )
    cfg.fp8_ce = bool(enabled)
    return bool(enabled)
