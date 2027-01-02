"""Opt-in GQA-native split-dQ + fused-dKdV causal attention with division-free fused output gate.

Key properties (Branch 3 / B3):
  - Native GQA indexing (`kv_h = h // G`) in forward, split-dQ, and fused-dKdV backward:
    eliminates FA2's `dk_expanded`/`dv_expanded` `[B, T, H_q, D]` allocations, two `at::sum_out`
    reductions, and fp32 `dq_accum` atomic contention.
  - Division-free fused output gate (`y = g * O`, `g = sigmoid(gate_logits + gate_bias)`):
    forward never writes ungated `O` to HBM (saving `-1.21 GiB` @ B=16 / `-2.42 GiB` @ B=32)
    and optionally writes directly in `[B, T, H_q * D]` layout (`return_bt_hd=True`).
  - Exact division-free backward identity (safe even as `g -> 0` or `g -> 1`, zero `0/0` NaNs):
      delta  = rowsum(dy * y) == rowsum((g * dy) * O) == rowsum(dO * O)
      dlogit = (1 - g) * delta
      dbias  = sum_{b,t} dlogit
      dO     = g * dy
  - Registered via `torch.library.custom_op` + `register_fake` + `register_autograd` for
    zero-graph-break `torch.compile`, with an exact pure-PyTorch reference on CPU / non-Triton.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only hosts without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def has_triton_attn() -> bool:
    """Return True when Triton is importable for the custom GQA gated attention kernels."""
    return bool(HAS_TRITON)


def _validate_gqa_gated_attn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    *,
    op_name: str = "triton_gqa_gated_attn",
) -> None:
    """Validate Q/K/V GQA shape/dtype invariants and gate inputs (fail closed)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"{op_name} expects 4D q/k/v, got {tuple(q.shape)}, "
            f"{tuple(k.shape)}, {tuple(v.shape)}"
        )
    B, H_q, T, D = q.shape
    if k.shape[0] != B or v.shape[0] != B:
        raise ValueError(
            f"{op_name} requires matching batch size B for q/k/v, "
            f"got {q.shape[0]}/{k.shape[0]}/{v.shape[0]}"
        )
    if k.shape[2] != T or v.shape[2] != T:
        raise ValueError(
            f"{op_name} requires matching seq_len T for q/k/v, "
            f"got {q.shape[2]}/{k.shape[2]}/{v.shape[2]}"
        )
    if k.shape[3] != D or v.shape[3] != D:
        raise ValueError(
            f"{op_name} requires matching head_dim D for q/k/v, "
            f"got {q.shape[3]}/{k.shape[3]}/{v.shape[3]}"
        )
    if k.shape[1] != v.shape[1]:
        raise ValueError(
            f"{op_name} requires matching H_kv for k/v, got {k.shape[1]}/{v.shape[1]}"
        )
    H_kv = k.shape[1]
    if H_kv <= 0 or (H_q % H_kv) != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            f"{op_name} requires matching q/k/v dtype, got {q.dtype}/{k.dtype}/{v.dtype}"
        )
    if gate_bias is not None and gate_logits is None:
        raise ValueError(
            f"{op_name}: gate_bias requires gate_logits (gate-bias-only without "
            "gate_logits is unsupported; dbias would be empty)"
        )
    if gate_logits is not None:
        if gate_logits.ndim != 3 or tuple(gate_logits.shape) != (B, T, H_q):
            raise ValueError(
                f"{op_name} expects gate_logits shape {(B, T, H_q)}, "
                f"got {tuple(gate_logits.shape)}"
            )
    if gate_bias is not None:
        if gate_bias.ndim != 1 or gate_bias.shape[0] != H_q:
            raise ValueError(
                f"{op_name} expects gate_bias shape {(H_q,)}, got {tuple(gate_bias.shape)}"
            )


# ---------------------------------------------------------------------------
# Exact PyTorch / CPU Reference (Forward & Division-Free Analytical Backward)
# ---------------------------------------------------------------------------


def gqa_gated_attn_fwd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact reference forward computing gated GQA attention and natural-log LSE.

    Args:
        q: `(B, H_q, T, D)`
        k: `(B, H_kv, T, D)`
        v: `(B, H_kv, T, D)`
        gate_logits: optional `(B, T, H_q)`
        gate_bias: optional `(H_q,)`
        is_causal: apply strict lower-triangular causal mask (`t_q >= t_k`)
        sm_scale: softmax scale (typically `1 / sqrt(D)`)
        return_bt_hd: if True, output `(B, T, H_q * D)` contiguous; else `(B, H_q, T, D)`

    Returns:
        `(y, lse)` where `lse` has shape `(B, H_q, T)` in float32 (or float64 for fp64 inputs).
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    n_rep = H_q // H_kv

    c_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(c_dtype)
    kf = k.to(c_dtype)
    vf = v.to(c_dtype)
    if n_rep > 1:
        kf_exp = kf.repeat_interleave(n_rep, dim=1)
        vf_exp = vf.repeat_interleave(n_rep, dim=1)
    else:
        kf_exp = kf
        vf_exp = vf

    scores = torch.matmul(qf, kf_exp.transpose(-2, -1)) * float(sm_scale)  # (B, H_q, T, T)
    if is_causal and T > 0:
        causal_mask = torch.triu(
            torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)  # (B, H_q, T)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    if is_causal and T > 0:
        probs = probs.masked_fill(causal_mask, 0.0)
    o = torch.matmul(probs, vf_exp)  # (B, H_q, T, D)

    if gate_logits is not None:
        gl = gate_logits.to(c_dtype)
        if gate_bias is not None:
            gl = gl + gate_bias.to(c_dtype)
        g = torch.sigmoid(gl).transpose(1, 2).unsqueeze(-1)  # (B, H_q, T, 1)
        y_bhtd = o * g
    else:
        y_bhtd = o

    if return_bt_hd:
        y = y_bhtd.transpose(1, 2).contiguous().view(B, T, H_q * D).to(dtype=q.dtype)
    else:
        y = y_bhtd.to(dtype=q.dtype).contiguous()
    lse_out = lse.to(dtype=torch.float64 if q.dtype == torch.float64 else torch.float32).contiguous()
    return y, lse_out


def gqa_gated_attn_bwd_ref(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    y: torch.Tensor,
    lse: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
    *,
    needs_dq: bool = True,
    needs_dk: bool = True,
    needs_dv: bool = True,
    needs_dlogit: bool = True,
    needs_dbias: bool = True,
    _gate_mutant_use_g: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact division-free GQA-native analytical backward reference.

    Uses the exact identity:
        delta  = rowsum(dy * y)
        dlogit = (1 - g) * delta
        dO     = g * dy
    which avoids dividing by `g` (zero `0/0` NaNs even when `g -> 0`).
    `_gate_mutant_use_g=True` injects the buggy `dlogit = g * delta` mutant for testing.
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    n_rep = H_q // H_kv
    c_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    if return_bt_hd:
        dy_bhtd = dy.reshape(B, T, H_q, D).transpose(1, 2).to(c_dtype)
        y_bhtd = y.reshape(B, T, H_q, D).transpose(1, 2).to(c_dtype)
    else:
        dy_bhtd = dy.to(c_dtype)
        y_bhtd = y.to(c_dtype)

    # Exact division-free identity: delta = rowsum(dy * y) == rowsum(dO * O).
    delta = (dy_bhtd * y_bhtd).sum(dim=-1)  # (B, H_q, T)

    has_gate = gate_logits is not None
    if has_gate:
        gl = gate_logits.to(c_dtype)
        if gate_bias is not None:
            gl = gl + gate_bias.to(c_dtype)
        g_bht = torch.sigmoid(gl).transpose(1, 2)  # (B, H_q, T)
        if _gate_mutant_use_g:
            # Intentional buggy mutant: g * delta instead of (1 - g) * delta.
            dlogit_bht = g_bht * delta
        else:
            dlogit_bht = (1.0 - g_bht) * delta
        dlogit_bth = dlogit_bht.transpose(1, 2)  # (B, T, H_q)
        dlogit_out = (
            dlogit_bth.to(dtype=gate_logits.dtype).contiguous()
            if needs_dlogit
            else torch.empty((0,), dtype=gate_logits.dtype, device=q.device)
        )
        dbias_out = (
            dlogit_bth.sum(dim=(0, 1)).to(dtype=gate_bias.dtype).contiguous()
            if (needs_dbias and gate_bias is not None)
            else torch.empty((0,), dtype=q.dtype, device=q.device)
        )
        dO = g_bht.unsqueeze(-1) * dy_bhtd
    else:
        dlogit_out = torch.empty((0,), dtype=q.dtype, device=q.device)
        dbias_out = torch.empty((0,), dtype=q.dtype, device=q.device)
        dO = dy_bhtd

    qf = q.to(c_dtype)
    kf = k.to(c_dtype)
    vf = v.to(c_dtype)
    lse_f = lse.to(c_dtype)

    dq_out = (
        torch.empty((B, H_q, T, D), dtype=c_dtype, device=q.device)
        if needs_dq
        else torch.empty((0,), dtype=q.dtype, device=q.device)
    )
    dk_out = (
        torch.zeros((B, H_kv, T, D), dtype=c_dtype, device=k.device)
        if needs_dk
        else torch.empty((0,), dtype=k.dtype, device=k.device)
    )
    dv_out = (
        torch.zeros((B, H_kv, T, D), dtype=c_dtype, device=v.device)
        if needs_dv
        else torch.empty((0,), dtype=v.dtype, device=v.device)
    )

    causal_mask = (
        torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
        if (is_causal and T > 0)
        else None
    )

    if needs_dq or needs_dk or needs_dv:
        # GQA-native accumulation over the G query heads per KV head.
        for kv_h in range(H_kv):
            kh = kf[:, kv_h]  # (B, T, D)
            vh = vf[:, kv_h]  # (B, T, D)
            for g_idx in range(n_rep):
                qh_idx = kv_h * n_rep + g_idx
                qh = qf[:, qh_idx]
                doh = dO[:, qh_idx]
                lseh = lse_f[:, qh_idx]
                deltah = delta[:, qh_idx]

                s = torch.matmul(qh, kh.transpose(-2, -1)) * float(sm_scale)
                if causal_mask is not None:
                    s = s.masked_fill(causal_mask, float("-inf"))
                p = torch.exp(s - lseh.unsqueeze(-1))
                if causal_mask is not None:
                    p = p.masked_fill(causal_mask, 0.0)

                if needs_dv:
                    dv_out[:, kv_h] = dv_out[:, kv_h] + torch.matmul(p.transpose(-2, -1), doh)
                if needs_dq or needs_dk:
                    dp = torch.matmul(doh, vh.transpose(-2, -1))
                    ds = p * (dp - deltah.unsqueeze(-1)) * float(sm_scale)
                    if needs_dq:
                        dq_out[:, qh_idx] = torch.matmul(ds, kh)
                    if needs_dk:
                        dk_out[:, kv_h] = dk_out[:, kv_h] + torch.matmul(ds.transpose(-2, -1), qh)

    return (
        dq_out.to(dtype=q.dtype).contiguous() if needs_dq else dq_out,
        dk_out.to(dtype=k.dtype).contiguous() if needs_dk else dk_out,
        dv_out.to(dtype=v.dtype).contiguous() if needs_dv else dv_out,
        dlogit_out,
        dbias_out,
    )


# ---------------------------------------------------------------------------
# Triton Kernels: GQA-Native Forward + Preprocess + Fused-dKdV + Split-dQ
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _gqa_gated_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        GL_ptr,
        GB_ptr,
        Y_ptr,
        LSE_ptr,
        B,
        T,
        H_Q,
        H_KV,
        G,
        sm_scale,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_glb,
        stride_glt,
        stride_glh,
        stride_yb,
        stride_yh,
        stride_yt,
        stride_lseb,
        stride_lseh,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """GQA-native FlashAttention-2 forward with fused output gate & layout transpose."""
        pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if IS_CAUSAL else tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        h = (pid_bh % H_Q).to(tl.int64)
        kv_h = h // G

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < T
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        q_ptrs = (
            Q_ptr
            + b * stride_qb
            + h * stride_qh
            + m_offs[:, None].to(tl.int64) * stride_qt
            + d_offs[None, :]
        )
        q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        qk_scale = sm_scale * LOG2E

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + kv_h * stride_kh
        v_base = V_ptr + b * stride_vb + kv_h * stride_vh

        n_end = tl.minimum((pid_m + 1) * BLOCK_M, T) if IS_CAUSAL else T
        n_offs_base = tl.arange(0, BLOCK_N)

        for n_start in range(0, n_end, BLOCK_N):
            n_offs = n_start + n_offs_base
            n_mask = n_offs < T
            k_ptrs = k_base + n_offs[:, None].to(tl.int64) * stride_kt + d_offs[None, :]
            v_ptrs = v_base + n_offs[:, None].to(tl.int64) * stride_vt + d_offs[None, :]
            k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

            if USE_IEEE:
                qk = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            qk = qk * qk_scale

            valid = m_mask[:, None] & n_mask[None, :]
            if IS_CAUSAL:
                valid = valid & (m_offs[:, None] >= n_offs[None, :])
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(valid, p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if USE_IEEE:
                acc = tl.dot(p, v.to(tl.float32), acc=acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(p.to(v.dtype), v, acc=acc, out_dtype=tl.float32)
            m_i = m_ij

        acc = acc / l_i[:, None]
        lse = (m_i + tl.math.log2(l_i)) * LN2
        tl.store(LSE_ptr + b * stride_lseb + h * stride_lseh + m_offs.to(tl.int64), lse, mask=m_mask)

        if HAS_GATE:
            gl_ptrs = GL_ptr + b * stride_glb + m_offs.to(tl.int64) * stride_glt + h * stride_glh
            logit = tl.load(gl_ptrs, mask=m_mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                logit = logit + tl.load(GB_ptr + h).to(tl.float32)
            g = tl.sigmoid(logit)
            acc = acc * g[:, None]

        y_ptrs = (
            Y_ptr
            + b * stride_yb
            + h * stride_yh
            + m_offs[:, None].to(tl.int64) * stride_yt
            + d_offs[None, :]
        )
        tl.store(y_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _gqa_gated_attn_bwd_preprocess_kernel(
        DY_ptr,
        Y_ptr,
        GL_ptr,
        GB_ptr,
        DELTA_ptr,
        G_CACHE_ptr,
        DLOGIT_ptr,
        T,
        H_Q,
        stride_dyb,
        stride_dyh,
        stride_dyt,
        stride_yb,
        stride_yh,
        stride_yt,
        stride_glb,
        stride_glt,
        stride_glh,
        stride_dlb,
        stride_dlt,
        stride_dlh,
        stride_db,
        stride_dh,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HAS_GATE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DLOGIT: tl.constexpr,
    ):
        """Compute division-free `delta = rowsum(dy * y)` and `dlogit = (1 - g) * delta`."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        h = (pid_bh % H_Q).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < T
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        mask_2d = m_mask[:, None] & d_mask[None, :]

        dy = tl.load(
            DY_ptr + b * stride_dyb + h * stride_dyh + m_offs[:, None].to(tl.int64) * stride_dyt + d_offs[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        y = tl.load(
            Y_ptr + b * stride_yb + h * stride_yh + m_offs[:, None].to(tl.int64) * stride_yt + d_offs[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(dy * y, axis=1)
        tl.store(DELTA_ptr + b * stride_db + h * stride_dh + m_offs.to(tl.int64), delta, mask=m_mask)

        if HAS_GATE:
            logit = tl.load(
                GL_ptr + b * stride_glb + m_offs.to(tl.int64) * stride_glt + h * stride_glh,
                mask=m_mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_BIAS:
                logit = logit + tl.load(GB_ptr + h).to(tl.float32)
            g = tl.sigmoid(logit)
            tl.store(G_CACHE_ptr + b * stride_db + h * stride_dh + m_offs.to(tl.int64), g, mask=m_mask)
            if NEEDS_DLOGIT:
                dlogit = (1.0 - g) * delta
                tl.store(
                    DLOGIT_ptr + b * stride_dlb + m_offs.to(tl.int64) * stride_dlt + h * stride_dlh,
                    dlogit.to(DLOGIT_ptr.dtype.element_ty),
                    mask=m_mask,
                )

    @triton.jit
    def _gqa_gated_attn_bwd_dkdv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DY_ptr,
        LSE_ptr,
        DELTA_ptr,
        G_CACHE_ptr,
        DK_ptr,
        DV_ptr,
        T,
        H_Q,
        H_KV,
        G,
        sm_scale,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_dyb,
        stride_dyh,
        stride_dyt,
        stride_lseb,
        stride_lseh,
        stride_db,
        stride_dh,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_GATE: tl.constexpr,
        NEEDS_DK: tl.constexpr,
        NEEDS_DV: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """GQA-native fused dK+dV kernel: accumulates directly across all G query heads in-reg."""
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        b = (pid_bkv // H_KV).to(tl.int64)
        kv_h = (pid_bkv % H_KV).to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < T
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        k = tl.load(
            K_ptr + b * stride_kb + kv_h * stride_kh + n_offs[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            V_ptr + b * stride_vb + kv_h * stride_vh + n_offs[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E
        m_start_init = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M if IS_CAUSAL else 0
        m_offs_base = tl.arange(0, BLOCK_M)

        for g_idx in range(0, G):
            h = kv_h * G + g_idx
            q_base = Q_ptr + b * stride_qb + h * stride_qh
            dy_base = DY_ptr + b * stride_dyb + h * stride_dyh
            lse_base = LSE_ptr + b * stride_lseb + h * stride_lseh
            delta_base = DELTA_ptr + b * stride_db + h * stride_dh
            g_base = G_CACHE_ptr + b * stride_db + h * stride_dh

            for m_start in range(m_start_init, T, BLOCK_M):
                m_offs = m_start + m_offs_base
                m_mask = m_offs < T
                q = tl.load(
                    q_base + m_offs[:, None].to(tl.int64) * stride_qt + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                dy = tl.load(
                    dy_base + m_offs[:, None].to(tl.int64) * stride_dyt + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                lse = tl.load(lse_base + m_offs.to(tl.int64), mask=m_mask, other=0.0)
                delta = tl.load(delta_base + m_offs.to(tl.int64), mask=m_mask, other=0.0)

                if HAS_GATE:
                    g_val = tl.load(g_base + m_offs.to(tl.int64), mask=m_mask, other=0.0)
                    do_f = dy.to(tl.float32) * g_val[:, None]
                    do = do_f if USE_IEEE else do_f.to(q.dtype)
                else:
                    do = dy.to(tl.float32) if USE_IEEE else dy

                if USE_IEEE:
                    qk = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
                else:
                    qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
                valid = m_mask[:, None] & n_mask[None, :]
                if IS_CAUSAL:
                    valid = valid & (m_offs[:, None] >= n_offs[None, :])
                p = tl.math.exp2(qk * qk_scale - lse[:, None] * LOG2E)
                p = tl.where(valid, p, 0.0)

                if NEEDS_DV:
                    if USE_IEEE:
                        dv_acc = tl.dot(tl.trans(p), do, acc=dv_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dv_acc = tl.dot(tl.trans(p.to(q.dtype)), do, acc=dv_acc, out_dtype=tl.float32)
                if NEEDS_DK:
                    if USE_IEEE:
                        dp = tl.dot(do, tl.trans(v.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
                    ds = p * (dp - delta[:, None]) * sm_scale
                    if USE_IEEE:
                        dk_acc = tl.dot(tl.trans(ds), q.to(tl.float32), acc=dk_acc, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        dk_acc = tl.dot(tl.trans(ds.to(q.dtype)), q, acc=dk_acc, out_dtype=tl.float32)

        if NEEDS_DK:
            tl.store(
                DK_ptr + b * stride_dkb + kv_h * stride_dkh + n_offs[:, None].to(tl.int64) * stride_dkt + d_offs[None, :],
                dk_acc.to(DK_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )
        if NEEDS_DV:
            tl.store(
                DV_ptr + b * stride_dvb + kv_h * stride_dvh + n_offs[:, None].to(tl.int64) * stride_dvt + d_offs[None, :],
                dv_acc.to(DV_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )

    @triton.jit
    def _gqa_gated_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DY_ptr,
        LSE_ptr,
        DELTA_ptr,
        G_CACHE_ptr,
        DQ_ptr,
        T,
        H_Q,
        H_KV,
        G,
        sm_scale,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_dyb,
        stride_dyh,
        stride_dyt,
        stride_lseb,
        stride_lseh,
        stride_db,
        stride_dh,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """Atomic-free split-dQ backward kernel: one CTA per (b, h, q_block)."""
        pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if IS_CAUSAL else tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        h = (pid_bh % H_Q).to(tl.int64)
        kv_h = h // G

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < T
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        q = tl.load(
            Q_ptr + b * stride_qb + h * stride_qh + m_offs[:, None].to(tl.int64) * stride_qt + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        dy = tl.load(
            DY_ptr + b * stride_dyb + h * stride_dyh + m_offs[:, None].to(tl.int64) * stride_dyt + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        lse = tl.load(LSE_ptr + b * stride_lseb + h * stride_lseh + m_offs.to(tl.int64), mask=m_mask, other=0.0)
        delta = tl.load(DELTA_ptr + b * stride_db + h * stride_dh + m_offs.to(tl.int64), mask=m_mask, other=0.0)

        if HAS_GATE:
            g_val = tl.load(G_CACHE_ptr + b * stride_db + h * stride_dh + m_offs.to(tl.int64), mask=m_mask, other=0.0)
            do_f = dy.to(tl.float32) * g_val[:, None]
            do = do_f if USE_IEEE else do_f.to(q.dtype)
        else:
            do = dy.to(tl.float32) if USE_IEEE else dy

        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E
        k_base = K_ptr + b * stride_kb + kv_h * stride_kh
        v_base = V_ptr + b * stride_vb + kv_h * stride_vh
        n_end = tl.minimum((pid_m + 1) * BLOCK_M, T) if IS_CAUSAL else T
        n_offs_base = tl.arange(0, BLOCK_N)

        for n_start in range(0, n_end, BLOCK_N):
            n_offs = n_start + n_offs_base
            n_mask = n_offs < T
            k = tl.load(
                k_base + n_offs[:, None].to(tl.int64) * stride_kt + d_offs[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                v_base + n_offs[:, None].to(tl.int64) * stride_vt + d_offs[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )

            if USE_IEEE:
                qk = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
                dp = tl.dot(do, tl.trans(v.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
                dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)

            valid = m_mask[:, None] & n_mask[None, :]
            if IS_CAUSAL:
                valid = valid & (m_offs[:, None] >= n_offs[None, :])
            p = tl.math.exp2(qk * qk_scale - lse[:, None] * LOG2E)
            p = tl.where(valid, p, 0.0)
            ds = p * (dp - delta[:, None]) * sm_scale
            if USE_IEEE:
                dq_acc = tl.dot(ds, k.to(tl.float32), acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                dq_acc = tl.dot(ds.to(k.dtype), k, acc=dq_acc, out_dtype=tl.float32)

        tl.store(
            DQ_ptr + b * stride_dqb + h * stride_dqh + m_offs[:, None].to(tl.int64) * stride_dqt + d_offs[None, :],
            dq_acc.to(DQ_ptr.dtype.element_ty),
            mask=m_mask[:, None] & d_mask[None, :],
        )


# ---------------------------------------------------------------------------
# torch.library.custom_op Registration (Zero Dynamo Graph Breaks)
# ---------------------------------------------------------------------------


def _select_triton_attn_tiles(
    block_d: int, use_ieee: bool
) -> Tuple[Tuple[int, int, int, int], int, Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Return SMEM-safe sm_120 `(fwd, bm_pre, dkdv, dq)` tile configs `(BM, BN, warps, stages)`."""
    if use_ieee:
        if block_d <= 64:
            return (64, 64, 4, 2), 64, (64, 64, 4, 2), (64, 64, 4, 2)
        return (32, 32, 4, 2), 32, (32, 32, 4, 2), (32, 32, 4, 2)
    if block_d <= 64:
        return (128, 64, 4, 3), 64, (64, 64, 4, 2), (128, 64, 4, 2)
    # D=128: dkdv=(32,64 w4 s2) and dq=(64,32 w4 s2) stay <=64 KiB SMEM on sm_120.
    return (64, 64, 4, 2), 32, (32, 64, 4, 2), (64, 32, 4, 2)


def _triton_attn_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
) -> bool:
    if (not HAS_TRITON) or (not q.is_cuda):
        return False
    if k.device != q.device or v.device != q.device:
        return False
    if gate_logits is not None and gate_logits.device != q.device:
        return False
    if gate_bias is not None and gate_bias.device != q.device:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    D = q.shape[-1]
    return 16 <= D <= 128


@torch.library.custom_op("looped_engram::triton_gqa_gated_attn_fwd", mutates_args=())
def _triton_gqa_gated_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _validate_gqa_gated_attn_inputs(
        q, k, v, gate_logits, gate_bias, op_name="triton_gqa_gated_attn_fwd"
    )
    if not _triton_attn_eligible(q, k, v, gate_logits, gate_bias):
        return gqa_gated_attn_fwd_ref(
            q, k, v, gate_logits, gate_bias, bool(is_causal), float(sm_scale), bool(return_bt_hd)
        )

    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    # [B3] model.py emits non-contiguous BHTD q/k/v with stride(-1)==1; the kernels
    # index outer dims via explicit strides and assume only the last dim is unit
    # stride, so avoid the forced full-tensor copies (+16.1/+29.5 GB/step at B=32).
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    q_c = q
    k_c = k
    v_c = v
    has_gate = gate_logits is not None
    has_bias = has_gate and (gate_bias is not None)
    gl_c = gate_logits.contiguous() if has_gate else torch.empty((1,), dtype=q.dtype, device=q.device)
    gb_c = gate_bias.contiguous() if has_bias else torch.empty((1,), dtype=q.dtype, device=q.device)

    lse = torch.empty((B, H_q, T), dtype=torch.float32, device=q.device)
    if return_bt_hd:
        y = torch.empty((B, T, H_q, D), dtype=q.dtype, device=q.device)
        stride_yb, stride_yh, stride_yt = y.stride(0), y.stride(2), y.stride(1)
    else:
        y = torch.empty((B, H_q, T, D), dtype=q.dtype, device=q.device)
        stride_yb, stride_yh, stride_yt = y.stride(0), y.stride(1), y.stride(2)

    if B > 0 and T > 0:
        block_d = triton.next_power_of_2(D)
        use_ieee = q.dtype == torch.float32
        (block_m, block_n, nw_fwd, ns_fwd), _, _, _ = _select_triton_attn_tiles(block_d, use_ieee)
        grid = (triton.cdiv(T, block_m), B * H_q)
        _gqa_gated_attn_fwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            gl_c,
            gb_c,
            y,
            lse,
            B,
            T,
            H_q,
            H_kv,
            G,
            float(sm_scale),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            gl_c.stride(0) if has_gate else 0,
            gl_c.stride(1) if has_gate else 0,
            gl_c.stride(2) if has_gate else 0,
            stride_yb,
            stride_yh,
            stride_yt,
            lse.stride(0),
            lse.stride(1),
            D=D,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_CAUSAL=bool(is_causal),
            HAS_GATE=bool(has_gate),
            HAS_BIAS=bool(has_bias),
            USE_IEEE=use_ieee,
            num_warps=nw_fwd,
            num_stages=ns_fwd,
        )
    y_out = y.view(B, T, H_q * D) if return_bt_hd else y
    return y_out, lse


@_triton_gqa_gated_attn_fwd_op.register_fake
def _triton_gqa_gated_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H_q, T, D = q.shape
    lse_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    y_shape = (B, T, H_q * D) if return_bt_hd else (B, H_q, T, D)
    return (
        torch.empty(y_shape, dtype=q.dtype, device=q.device),
        torch.empty((B, H_q, T), dtype=lse_dtype, device=q.device),
    )


@torch.library.custom_op("looped_engram::triton_gqa_gated_attn_bwd", mutates_args=())
def _triton_gqa_gated_attn_bwd_op(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    y: torch.Tensor,
    lse: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dlogit: bool,
    needs_dbias: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_gqa_gated_attn_inputs(
        q, k, v, gate_logits, gate_bias, op_name="triton_gqa_gated_attn_bwd"
    )
    if not (_triton_attn_eligible(q, k, v, gate_logits, gate_bias) and dy.device == q.device):
        return gqa_gated_attn_bwd_ref(
            dy,
            q,
            k,
            v,
            y,
            lse,
            gate_logits,
            gate_bias,
            bool(is_causal),
            float(sm_scale),
            bool(return_bt_hd),
            needs_dq=bool(needs_dq),
            needs_dk=bool(needs_dk),
            needs_dv=bool(needs_dv),
            needs_dlogit=bool(needs_dlogit),
            needs_dbias=bool(needs_dbias),
        )

    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    device = q.device
    has_gate = gate_logits is not None
    has_bias = has_gate and (gate_bias is not None)

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if lse.stride(-1) != 1:
        lse = lse.contiguous()
    if dy.dtype != q.dtype:
        dy = dy.to(dtype=q.dtype)
    q_c = q
    k_c = k
    v_c = v
    lse_c = lse
    if return_bt_hd:
        dy_v = dy.contiguous().view(B, T, H_q, D)
        y_v = y.contiguous().view(B, T, H_q, D)
        stride_dyb, stride_dyh, stride_dyt = dy_v.stride(0), dy_v.stride(2), dy_v.stride(1)
        stride_yb, stride_yh, stride_yt = y_v.stride(0), y_v.stride(2), y_v.stride(1)
    else:
        dy_v = dy.contiguous()
        y_v = y.contiguous()
        stride_dyb, stride_dyh, stride_dyt = dy_v.stride(0), dy_v.stride(1), dy_v.stride(2)
        stride_yb, stride_yh, stride_yt = y_v.stride(0), y_v.stride(1), y_v.stride(2)

    gl_c = gate_logits.contiguous() if has_gate else torch.empty((1,), dtype=q.dtype, device=device)
    gb_c = gate_bias.contiguous() if has_bias else torch.empty((1,), dtype=q.dtype, device=device)

    delta = torch.empty((B, H_q, T), dtype=torch.float32, device=device)
    g_cache = (
        torch.empty((B, H_q, T), dtype=torch.float32, device=device)
        if has_gate
        else torch.empty((1,), dtype=torch.float32, device=device)
    )
    need_dl_buf = bool(has_gate and (needs_dlogit or (needs_dbias and has_bias)))
    dl_buf_dtype = (
        torch.float32
        if (has_gate and needs_dbias and has_bias)
        else (gate_logits.dtype if has_gate else q.dtype)
    )
    dlogit_buf = (
        torch.empty((B, T, H_q), dtype=dl_buf_dtype, device=device)
        if need_dl_buf
        else torch.empty((1,), dtype=q.dtype, device=device)
    )

    block_d = triton.next_power_of_2(D)
    use_ieee = q.dtype == torch.float32
    _, bm_pre, (bm_dkdv, bn_dkdv, nw_dkdv, ns_dkdv), (bm_dq, bn_dq, nw_dq, ns_dq) = (
        _select_triton_attn_tiles(block_d, use_ieee)
    )

    if B > 0 and T > 0:
        grid_pre = (triton.cdiv(T, bm_pre), B * H_q)
        _gqa_gated_attn_bwd_preprocess_kernel[grid_pre](
            dy_v,
            y_v,
            gl_c,
            gb_c,
            delta,
            g_cache,
            dlogit_buf,
            T,
            H_q,
            stride_dyb,
            stride_dyh,
            stride_dyt,
            stride_yb,
            stride_yh,
            stride_yt,
            gl_c.stride(0) if has_gate else 0,
            gl_c.stride(1) if has_gate else 0,
            gl_c.stride(2) if has_gate else 0,
            dlogit_buf.stride(0) if need_dl_buf else 0,
            dlogit_buf.stride(1) if need_dl_buf else 0,
            dlogit_buf.stride(2) if need_dl_buf else 0,
            delta.stride(0),
            delta.stride(1),
            D=D,
            BLOCK_D=block_d,
            BLOCK_M=bm_pre,
            HAS_GATE=bool(has_gate),
            HAS_BIAS=bool(has_bias),
            NEEDS_DLOGIT=bool(need_dl_buf),
            num_warps=4,
        )

    dq_out = torch.empty_like(q_c) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
    dk_buf = torch.empty_like(k_c) if needs_dk else torch.empty((1,), dtype=k.dtype, device=device)
    dv_buf = torch.empty_like(v_c) if needs_dv else torch.empty((1,), dtype=v.dtype, device=device)

    if B > 0 and T > 0:
        if needs_dk or needs_dv:
            grid_kv = (triton.cdiv(T, bn_dkdv), B * H_kv)
            _gqa_gated_attn_bwd_dkdv_kernel[grid_kv](
                q_c,
                k_c,
                v_c,
                dy_v,
                lse_c,
                delta,
                g_cache,
                dk_buf,
                dv_buf,
                T,
                H_q,
                H_kv,
                G,
                float(sm_scale),
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                stride_dyb,
                stride_dyh,
                stride_dyt,
                lse_c.stride(0),
                lse_c.stride(1),
                delta.stride(0),
                delta.stride(1),
                dk_buf.stride(0) if needs_dk else 0,
                dk_buf.stride(1) if needs_dk else 0,
                dk_buf.stride(2) if needs_dk else 0,
                dv_buf.stride(0) if needs_dv else 0,
                dv_buf.stride(1) if needs_dv else 0,
                dv_buf.stride(2) if needs_dv else 0,
                D=D,
                BLOCK_D=block_d,
                BLOCK_M=bm_dkdv,
                BLOCK_N=bn_dkdv,
                IS_CAUSAL=bool(is_causal),
                HAS_GATE=bool(has_gate),
                NEEDS_DK=bool(needs_dk),
                NEEDS_DV=bool(needs_dv),
                USE_IEEE=use_ieee,
                num_warps=nw_dkdv,
                num_stages=ns_dkdv,
            )

        if needs_dq:
            grid_q = (triton.cdiv(T, bm_dq), B * H_q)
            _gqa_gated_attn_bwd_dq_kernel[grid_q](
                q_c,
                k_c,
                v_c,
                dy_v,
                lse_c,
                delta,
                g_cache,
                dq_out,
                T,
                H_q,
                H_kv,
                G,
                float(sm_scale),
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                stride_dyb,
                stride_dyh,
                stride_dyt,
                lse_c.stride(0),
                lse_c.stride(1),
                delta.stride(0),
                delta.stride(1),
                dq_out.stride(0),
                dq_out.stride(1),
                dq_out.stride(2),
                D=D,
                BLOCK_D=block_d,
                BLOCK_M=bm_dq,
                BLOCK_N=bn_dq,
                IS_CAUSAL=bool(is_causal),
                HAS_GATE=bool(has_gate),
                USE_IEEE=use_ieee,
                num_warps=nw_dq,
                num_stages=ns_dq,
            )

    dk_out = dk_buf if needs_dk else torch.empty((0,), dtype=k.dtype, device=device)
    dv_out = dv_buf if needs_dv else torch.empty((0,), dtype=v.dtype, device=device)
    dlogit_out = (
        (
            dlogit_buf
            if dlogit_buf.dtype == gate_logits.dtype
            else dlogit_buf.to(dtype=gate_logits.dtype).contiguous()
        )
        if (has_gate and needs_dlogit)
        else torch.empty((0,), dtype=q.dtype, device=device)
    )
    dbias_out = (
        dlogit_buf.float().sum(dim=(0, 1)).to(dtype=gate_bias.dtype).contiguous()
        if (has_bias and needs_dbias)
        else torch.empty((0,), dtype=q.dtype, device=device)
    )
    return dq_out, dk_out, dv_out, dlogit_out, dbias_out


@_triton_gqa_gated_attn_bwd_op.register_fake
def _triton_gqa_gated_attn_bwd_fake(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    y: torch.Tensor,
    lse: torch.Tensor,
    gate_logits: Optional[torch.Tensor],
    gate_bias: Optional[torch.Tensor],
    is_causal: bool,
    sm_scale: float,
    return_bt_hd: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dlogit: bool,
    needs_dbias: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format)
        if needs_dq
        else torch.empty((0,), dtype=q.dtype, device=q.device),
        torch.empty_like(k, memory_format=torch.contiguous_format)
        if needs_dk
        else torch.empty((0,), dtype=k.dtype, device=k.device),
        torch.empty_like(v, memory_format=torch.contiguous_format)
        if needs_dv
        else torch.empty((0,), dtype=v.dtype, device=v.device),
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if (needs_dlogit and gate_logits is not None)
        else torch.empty((0,), dtype=q.dtype, device=q.device),
        torch.empty_like(gate_bias, memory_format=torch.contiguous_format)
        if (needs_dbias and gate_bias is not None)
        else torch.empty((0,), dtype=q.dtype, device=q.device),
    )


def _triton_gqa_gated_attn_setup_context(ctx, inputs, output):
    q, k, v, gate_logits, gate_bias, is_causal, sm_scale, return_bt_hd = inputs
    y, lse = output
    # Saves gated `y` (NEVER ungated `O`!), `lse`, and inputs.
    ctx.save_for_backward(q, k, v, y, lse, gate_logits, gate_bias)
    ctx.is_causal = bool(is_causal)
    ctx.sm_scale = float(sm_scale)
    ctx.return_bt_hd = bool(return_bt_hd)


def _triton_gqa_gated_attn_backward(ctx, dy, _grad_lse):
    q, k, v, y, lse, gate_logits, gate_bias = ctx.saved_tensors
    needs_dq = bool(ctx.needs_input_grad[0])
    needs_dk = bool(ctx.needs_input_grad[1])
    needs_dv = bool(ctx.needs_input_grad[2])
    needs_dlogit = bool(ctx.needs_input_grad[3]) and (gate_logits is not None)
    needs_dbias = bool(ctx.needs_input_grad[4]) and (gate_bias is not None)
    if dy is None or not (needs_dq or needs_dk or needs_dv or needs_dlogit or needs_dbias):
        return (None,) * 8

    dq, dk, dv, dlogit, dbias = _triton_gqa_gated_attn_bwd_op(
        dy,
        q,
        k,
        v,
        y,
        lse,
        gate_logits,
        gate_bias,
        ctx.is_causal,
        ctx.sm_scale,
        ctx.return_bt_hd,
        needs_dq,
        needs_dk,
        needs_dv,
        needs_dlogit,
        needs_dbias,
    )
    return (
        dq if needs_dq else None,
        dk if needs_dk else None,
        dv if needs_dv else None,
        dlogit if needs_dlogit else None,
        dbias if needs_dbias else None,
        None,
        None,
        None,
    )


_triton_gqa_gated_attn_fwd_op.register_autograd(
    _triton_gqa_gated_attn_backward, setup_context=_triton_gqa_gated_attn_setup_context
)


def triton_gqa_gated_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate_logits: Optional[torch.Tensor] = None,
    gate_bias: Optional[torch.Tensor] = None,
    *,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
    return_bt_hd: bool = False,
) -> torch.Tensor:
    """Opt-in GQA-native causal attention with division-free fused output gate.

    Args:
        q: `(B, H_q, T, D)`
        k: `(B, H_kv, T, D)`
        v: `(B, H_kv, T, D)`
        gate_logits: optional `(B, T, H_q)` pre-sigmoid output gate logits
        gate_bias: optional `(H_q,)` bias added to `gate_logits`
        is_causal: apply strict causal mask (default True)
        sm_scale: attention softmax scale (default `1 / sqrt(D)`)
        return_bt_hd: if True, emit contiguous `(B, T, H_q * D)` directly

    Returns:
        Gated attention output of shape `(B, T, H_q * D)` if `return_bt_hd` else `(B, H_q, T, D)`.
    """
    _validate_gqa_gated_attn_inputs(q, k, v, gate_logits, gate_bias)
    scale = (1.0 / math.sqrt(float(q.shape[-1]))) if sm_scale is None else float(sm_scale)
    y, _ = _triton_gqa_gated_attn_fwd_op(
        q,
        k,
        v,
        gate_logits,
        gate_bias,
        bool(is_causal),
        scale,
        bool(return_bt_hd),
    )
    return y
