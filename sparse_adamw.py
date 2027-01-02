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
import os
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


# B6 (W2-5): rows per CTA for the dense row-sparse kernels. The old block_r=4
# launched ~1.62M tiny 1-warp CTAs for a 248k-row Engram table; 64 cuts the CTA
# count 16x. Env-overridable for lease tuning (tests may monkeypatch this).
SPARSE_BLOCK_R: int = int(os.environ.get("KOPT_SPARSE_BLOCK_R", "64"))

# F4 opt-in VRAM diet (all default OFF; tests may monkeypatch these module
# attributes directly):
#   KOPT_ENGRAM_BF16_STATES=1 -> BF16 exp_avg/exp_avg_sq row-sparse state.
#   KOPT_ROW_STEP_UINT16=1   -> uint16 saturating per-row step counters.
#   KOPT_ENGRAM_INT8_V=1     -> int8 sqrt(v) exp_avg_sq storage (PyTorch
#                               fallback path only; forces the non-Triton path
#                               because no int8 Triton kernel exists yet).
_ENGRAM_BF16_STATES: bool = os.environ.get("KOPT_ENGRAM_BF16_STATES", "0") == "1"
_ROW_STEP_UINT16: bool = os.environ.get("KOPT_ROW_STEP_UINT16", "0") == "1"
_ENGRAM_INT8_V: bool = os.environ.get("KOPT_ENGRAM_INT8_V", "0") == "1"


def _row_step_dtype_for(device: torch.device) -> torch.dtype:
    # uint16 is a CUDA VRAM optimization; CPU torch does not implement
    # index_select/index_copy_ for UInt16, so CPU always uses int64.
    if _ROW_STEP_UINT16 and device.type == "cuda":
        return torch.uint16
    return torch.int64


def _row_step_max_for(row_step: torch.Tensor) -> int:
    return 65535 if row_step.dtype == torch.uint16 else (1 << 62)


def bump_weight_mutation_counter_(p: torch.Tensor) -> None:
    """Increment the explicit weight-mutation counter on `p` (P1-11).

    Fused AdamW kernels, Triton row-sparse kernels, and `.data` writes mutate
    parameters without bumping `Tensor._version` (which is not writable from
    Python), so version-keyed weight caches -- `model._quad_weight_h2` and the
    CUDAGraph decode runner's shared quad_h2 -- would serve stale results after
    those steps. Steppers that can mutate weights without an autograd-tracked
    in-place op increment this counter instead; cache keys read it via
    `getattr(w, "_w_mut_counter", 0)` alongside `_version`.
    """
    try:
        p._w_mut_counter = int(getattr(p, "_w_mut_counter", 0)) + 1
    except Exception:
        pass


def _validate_and_migrate_exp_avg_sq_state_(p: torch.Tensor, state: dict) -> None:
    """P1-13: validate stored second-moment state and migrate on flag toggles.

    Checkpoints store `exp_avg_sq` either as a floating tensor (fp32/bf16) or as
    int8 sqrt(v) plus an fp32 `exp_avg_sq_scale` when KOPT_ENGRAM_INT8_V was set
    at save time. Resuming with the flag toggled must never raise a bare
    KeyError or silently run the fp32 kernel on an int8 tensor: migrate the
    stored state to the currently configured representation, and fail closed
    with a clear error when the stored state is corrupt.

    P1-2/P2-23 (r2): also validates `exp_avg` presence/shape and the
    `exp_avg_sq_scale` shape/device/finiteness on every branch (including the
    representation-match early return), and dequantizes a float `exp_avg_sq`
    that still carries a scale (the older-torch load_state_dict cast of an int8
    checkpoint) instead of treating the cast codes as raw v.
    """
    if "exp_avg_sq" not in state:
        raise ValueError(
            "RowSparseAdamW resume state is missing 'exp_avg_sq' "
            f"(keys={sorted(state.keys())}); refusing to continue with silent fresh state."
        )
    # P2-23 (r2): exp_avg must be present with the param's shape; a missing or
    # short exp_avg previously raised a bare KeyError (or broadcast garbage)
    # much later inside the step kernels.
    if "exp_avg" not in state:
        raise ValueError(
            "RowSparseAdamW resume state is missing 'exp_avg' "
            f"(keys={sorted(state.keys())}); refusing to continue with silent fresh state."
        )
    exp_avg_stored = state["exp_avg"]
    if not isinstance(exp_avg_stored, torch.Tensor):
        raise ValueError(
            f"RowSparseAdamW state 'exp_avg' must be a tensor, got {type(exp_avg_stored).__name__}"
        )
    if exp_avg_stored.shape != p.shape:
        raise ValueError(
            f"RowSparseAdamW resume state 'exp_avg' shape {tuple(exp_avg_stored.shape)} does not "
            f"match param shape {tuple(p.shape)}; the checkpoint state is corrupt."
        )
    stored = state["exp_avg_sq"]
    if not isinstance(stored, torch.Tensor):
        raise ValueError(
            f"RowSparseAdamW state 'exp_avg_sq' must be a tensor, got {type(stored).__name__}"
        )
    if stored.shape != p.shape:
        raise ValueError(
            f"RowSparseAdamW resume state 'exp_avg_sq' shape {tuple(stored.shape)} does not "
            f"match param shape {tuple(p.shape)}; the checkpoint state is corrupt."
        )
    stored_int8 = stored.dtype == torch.int8
    scale = state.get("exp_avg_sq_scale")
    if stored_int8 and not isinstance(scale, torch.Tensor):
        raise ValueError(
            "RowSparseAdamW resume state stores int8 exp_avg_sq but is missing the fp32 "
            "'exp_avg_sq_scale' tensor; the checkpoint state is corrupt."
        )
    if isinstance(scale, torch.Tensor):
        # P2-23 (r2): the scale must be a finite fp32 0-d (or 1-elem) tensor on
        # the param's device; a NaN/Inf or wrong-device scale silently poisons
        # every dequantized second moment.
        if scale.numel() != 1:
            raise ValueError(
                f"RowSparseAdamW resume state 'exp_avg_sq_scale' must be a scalar tensor, "
                f"got shape {tuple(scale.shape)}; the checkpoint state is corrupt."
            )
        if scale.device != p.device:
            raise ValueError(
                f"RowSparseAdamW resume state 'exp_avg_sq_scale' is on {scale.device} but the "
                f"param is on {p.device}; the checkpoint state is corrupt."
            )
        if not bool(torch.isfinite(scale.detach().to(dtype=torch.float32)).all()):
            raise ValueError(
                "RowSparseAdamW resume state 'exp_avg_sq_scale' is not finite; "
                "the checkpoint state is corrupt."
            )
    if (not stored_int8) and isinstance(scale, torch.Tensor) and _ENGRAM_INT8_V:
        # P1-2 (r2): on torch without preserve_state_dtype_on_load, load_state_dict
        # casts a saved int8 exp_avg_sq to the param dtype (fp32/bf16) while the
        # fp32 scale survives unchanged; the float values are the original int8
        # codes. Round them back to int8 (exact for |code| <= 127 in fp32/bf16)
        # instead of raising on the inconsistent-looking pair or running the
        # int8 kernel on a float tensor.
        q = torch.round(stored.to(dtype=torch.float32)).clamp(-127.0, 127.0).to(torch.int8)
        state["exp_avg_sq"] = q.contiguous()
        state["exp_avg_sq_scale"] = scale.detach().to(
            dtype=torch.float32, device=p.device
        ).reshape(()).clone()
        return
    if (not stored_int8) and isinstance(scale, torch.Tensor) and not _ENGRAM_INT8_V:
        # Same older-torch cast with int8-v OFF at runtime: dequantize to v and
        # drop the scale so the fp32 kernel sees true second moments.
        scale_f = scale.detach().to(dtype=torch.float32, device=stored.device).reshape(())
        s = stored.to(dtype=torch.float32) * (scale_f / 127.0)
        v = s * s
        state_dtype = torch.bfloat16 if _ENGRAM_BF16_STATES else torch.float32
        state["exp_avg_sq"] = v.to(dtype=state_dtype).contiguous()
        state.pop("exp_avg_sq_scale", None)
        return
    if stored_int8 == bool(_ENGRAM_INT8_V):
        return  # stored representation matches the configured one
    if stored_int8:
        # int8 checkpoint -> floating runtime: dequantize s = sqrt(v), store v.
        scale_f = scale.detach().to(dtype=torch.float32, device=stored.device).reshape(())
        s = stored.to(dtype=torch.float32) * (scale_f / 127.0)
        v = s * s
        state_dtype = torch.bfloat16 if _ENGRAM_BF16_STATES else torch.float32
        state["exp_avg_sq"] = v.to(dtype=state_dtype).contiguous()
        state.pop("exp_avg_sq_scale", None)
    else:
        # floating checkpoint -> int8 runtime: quantize s = sqrt(v) with a
        # device-side fp32 scale (same scheme as _row_sparse_adamw_pytorch_int8v).
        v = stored.to(dtype=torch.float32)
        s = torch.sqrt(torch.clamp(v, min=0.0))
        scale_new = (s.max() / 127.0).clamp(min=1e-12).reshape(())
        q = torch.round((s / scale_new * 127.0).clamp(-127.0, 127.0)).to(torch.int8)
        state["exp_avg_sq"] = q.contiguous()
        state["exp_avg_sq_scale"] = scale_new.to(
            dtype=torch.float32, device=p.device
        ).clone()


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
        CLIP_COEF_ptr,
        step_max,
        G_INDEXED_BY_ROW_ID: tl.constexpr,
        HAS_CLIP_COEF: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= num_active:
            return

        row_id = tl.load(ROW_IDS_ptr + pid).to(tl.int64)
        g_row = row_id if G_INDEXED_BY_ROW_ID else pid.to(tl.int64)

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        # Skip explicit zero-grad rows in registers (eliminates host sync nz.all()).
        # The nz check runs on the CLIP-SCALED grad so row activity matches the
        # trainer's old in-place pre-scaling exactly.
        has_nz = tl.zeros([], dtype=tl.int32)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            g_chk_raw = tl.load(G_ptr + g_row * stride_g + d_offs, mask=d_mask, other=0.0)
            if HAS_CLIP_COEF:
                g_chk = (g_chk_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
            else:
                g_chk = g_chk_raw.to(tl.float32)
            has_nz = has_nz | tl.sum((g_chk != 0.0).to(tl.int32), axis=0)
        if has_nz == 0:
            return

        step = tl.load(STEP_ptr + row_id).to(tl.int64) + 1
        step = tl.minimum(step, step_max)  # saturating counter (uint16 opt-in)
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
            g_raw = tl.load(g_ptrs, mask=d_mask, other=0.0)
            if HAS_CLIP_COEF:
                # Folded clip: scale in the grad's own dtype (same rounding as
                # the trainer's old in-place .grad.mul_(coef)) then upcast.
                g = (g_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
            else:
                g = g_raw.to(tl.float32)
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
        KEEP_ptr,
        CLIP_COEF_ptr,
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
        step_max,
        HAS_KEEP: tl.constexpr,
        HAS_CLIP_COEF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-sync dense-grad row-sparse AdamW: skips dormant rows without .nonzero().

        Each CTA processes BLOCK_R consecutive rows (grid-stride row tiling) and
        loops over D in BLOCK_D chunks, so wide tables (D > BLOCK_D) need no
        host-side cap. KEEP_ptr (when present) is a 0-d device scalar: when it
        reads 0.0 the entire kernel early-returns, making a found_inf=1 step an
        exact no-op even if grads contain NaN. CLIP_COEF_ptr (when present) is a
        0-d device scalar folded in-register (B6: no separate grad-scaling pass).
        """
        if HAS_KEEP:
            keep = tl.load(KEEP_ptr).to(tl.float32)
            if keep == 0.0:
                return

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        pid = tl.program_id(0)
        row_base = pid * BLOCK_R

        for r in range(0, BLOCK_R):
            row_id = (row_base + r).to(tl.int64)
            if row_id < num_rows:
                # Check if any element in this row has non-zero grad (over all D chunks).
                has_nz = tl.zeros([], dtype=tl.int32)
                for d_start in range(0, D, BLOCK_D):
                    d_offs = d_start + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < D
                    g_chk_raw = tl.load(G_ptr + row_id * stride_g + d_offs, mask=d_mask, other=0.0)
                    if HAS_CLIP_COEF:
                        g_chk = (g_chk_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        g_chk = g_chk_raw.to(tl.float32)
                    has_nz = has_nz | tl.sum((g_chk != 0.0).to(tl.int32), axis=0)
                if has_nz != 0:
                    step = tl.load(STEP_ptr + row_id).to(tl.int64) + 1
                    step = tl.minimum(step, step_max)  # saturating counter
                    tl.store(STEP_ptr + row_id, step)

                    step_f = step.to(tl.float32)
                    bc1 = 1.0 - tl.exp2(step_f * tl.log2(beta1))
                    bc2 = 1.0 - tl.exp2(step_f * tl.log2(beta2))
                    step_size = lr / bc1
                    inv_sqrt_bc2 = tl.rsqrt(bc2)

                    for d_start in range(0, D, BLOCK_D):
                        d_offs = d_start + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < D

                        p_ptrs = P_ptr + row_id * stride_p + d_offs
                        g_ptrs = G_ptr + row_id * stride_g + d_offs
                        m_ptrs = M_ptr + row_id * stride_m + d_offs
                        v_ptrs = V_ptr + row_id * stride_v + d_offs

                        p = tl.load(p_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                        g_raw = tl.load(g_ptrs, mask=d_mask, other=0.0)
                        if HAS_CLIP_COEF:
                            g = (g_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
                        else:
                            g = g_raw.to(tl.float32)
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
    def _row_sparse_adamw_dense_2d_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        V_ptr,
        STEP_ptr,
        KEEP_ptr,
        CLIP_COEF_ptr,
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
        step_max,
        HAS_KEEP: tl.constexpr,
        HAS_CLIP_COEF: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """2D tiled [BLOCK_R, BLOCK_D] num_warps=4 dense-grad row-sparse AdamW for D <= 32.

        Achieves 100% 32-lane warp utilization, 1-pass G_ptr load, tile-level dormant
        early exit, int64 row offsets, and uint16-safe masked STEP_ptr cast.
        """
        if HAS_KEEP:
            keep = tl.load(KEEP_ptr).to(tl.float32)
            if keep == 0.0:
                return

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        r_offs = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        rm = r_offs < num_rows
        dm = d_offs < D
        mask = rm[:, None] & dm[None, :]

        g_ptrs = G_ptr + r_offs[:, None] * stride_g + d_offs[None, :]
        g_raw = tl.load(g_ptrs, mask=mask, other=0.0)
        if HAS_CLIP_COEF:
            g = (g_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
        else:
            g = g_raw.to(tl.float32)

        act_row = rm & (tl.sum((g != 0.0).to(tl.int32), axis=1) != 0)
        if tl.sum(act_row.to(tl.int32), axis=0) == 0:
            return
        act_mask = act_row[:, None] & dm[None, :]

        step = tl.load(STEP_ptr + r_offs, mask=act_row, other=0).to(tl.int64) + 1
        step = tl.minimum(step, step_max)
        tl.store(STEP_ptr + r_offs, step.to(STEP_ptr.dtype.element_ty), mask=act_row)

        step_f = step.to(tl.float32)
        bc1 = 1.0 - tl.exp2(step_f * tl.log2(beta1))
        bc2 = 1.0 - tl.exp2(step_f * tl.log2(beta2))
        step_size = lr / bc1
        inv_sqrt_bc2 = tl.rsqrt(bc2)

        p_ptrs = P_ptr + r_offs[:, None] * stride_p + d_offs[None, :]
        m_ptrs = M_ptr + r_offs[:, None] * stride_m + d_offs[None, :]
        v_ptrs = V_ptr + r_offs[:, None] * stride_v + d_offs[None, :]

        p = tl.load(p_ptrs, mask=act_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptrs, mask=act_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=act_mask, other=0.0).to(tl.float32)

        if weight_decay != 0.0:
            p = p * (1.0 - lr * weight_decay)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        denom = tl.sqrt(v) * inv_sqrt_bc2[:, None] + eps
        p = p - step_size[:, None] * (m / denom)

        tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=act_mask)
        tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=act_mask)
        tl.store(v_ptrs, v.to(V_ptr.dtype.element_ty), mask=act_mask)

    @triton.jit
    def _row_sparse_lazy_lion_dense_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        CLIP_COEF_ptr,
        KEEP_ptr,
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
        HAS_KEEP: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-sync dense-grad row-sparse Lazy Lion: skips dormant rows in registers.

        Mirrors `row_sparse_lazy_lion_step_param` (optim.py): tracks a single BF16
        momentum buffer `m`, updates `p` only on rows with any non-zero grad element,
        and leaves dormant rows bit-exact. `clip_coef` (when provided) is a 0-d GPU
        scalar tensor read directly from the pointer (no host sync) that scales the
        GRAD in-register (B6 fold; matches the trainer's old in-place pre-scaling).
        Each CTA
        processes BLOCK_R consecutive rows and loops over D in BLOCK_D chunks so
        wide tables need no host-side D cap. KEEP_ptr (when present) early-returns
        the entire kernel on found_inf=1.
        """
        if HAS_KEEP:
            keep = tl.load(KEEP_ptr).to(tl.float32)
            if keep == 0.0:
                return

        pid = tl.program_id(0)
        row_base = pid * BLOCK_R

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        for r in range(0, BLOCK_R):
            row_id = (row_base + r).to(tl.int64)
            if row_id < num_rows:
                # Check if any element in this row has non-zero grad (over all D chunks).
                has_nz = tl.zeros([], dtype=tl.int32)
                for d_start in range(0, D, BLOCK_D):
                    d_offs = d_start + tl.arange(0, BLOCK_D)
                    d_mask = d_offs < D
                    g_chk_raw = tl.load(G_ptr + row_id * stride_g + d_offs, mask=d_mask, other=0.0)
                    if HAS_CLIP_COEF:
                        g_chk = (g_chk_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
                    else:
                        g_chk = g_chk_raw.to(tl.float32)
                    has_nz = has_nz | tl.sum((g_chk != 0.0).to(tl.int32), axis=0)
                if has_nz != 0:
                    for d_start in range(0, D, BLOCK_D):
                        d_offs = d_start + tl.arange(0, BLOCK_D)
                        d_mask = d_offs < D

                        p_ptrs = P_ptr + row_id * stride_p + d_offs
                        g_ptrs = G_ptr + row_id * stride_g + d_offs
                        m_ptrs = M_ptr + row_id * stride_m + d_offs

                        p = tl.load(p_ptrs, mask=d_mask, other=0.0).to(tl.float32)
                        g_raw = tl.load(g_ptrs, mask=d_mask, other=0.0)
                        if HAS_CLIP_COEF:
                            # B6: folded clip scales the GRAD in-register (same
                            # rounding as the trainer's old in-place pre-scaling),
                            # NOT the lr -- sign(beta1*m + (1-beta1)*c*g) and the
                            # momentum update both see the scaled grad.
                            g = (g_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
                        else:
                            g = g_raw.to(tl.float32)
                        m = tl.load(m_ptrs, mask=d_mask, other=0.0).to(tl.float32)

                        # c_t = beta1 * m + (1 - beta1) * g ; update direction = sign(c_t)
                        c_t = beta1 * m + (1.0 - beta1) * g
                        upd = tl.where(c_t > 0.0, 1.0, tl.where(c_t < 0.0, -1.0, 0.0))
                        if weight_decay != 0.0:
                            upd = upd + weight_decay * p
                        p = p - lr * upd
                        # m = beta2 * m + (1 - beta2) * g  (only on active rows)
                        m = beta2 * m + (1.0 - beta2) * g

                        tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=d_mask)
                        tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _row_sparse_lazy_lion_dense_2d_kernel(
        P_ptr,
        G_ptr,
        M_ptr,
        CLIP_COEF_ptr,
        KEEP_ptr,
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
        HAS_KEEP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """2D tiled [BLOCK_R, BLOCK_D] num_warps=4 dense-grad row-sparse Lazy Lion for D <= 32.

        Achieves 100% 32-lane warp utilization, 1-pass G_ptr load, tile-level dormant
        early exit, and int64 row offsets (bit-exact vs eager and 1D kernel).
        """
        if HAS_KEEP:
            keep = tl.load(KEEP_ptr).to(tl.float32)
            if keep == 0.0:
                return

        if HAS_CLIP_COEF:
            clip_coef = tl.load(CLIP_COEF_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        r_offs = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        rm = r_offs < num_rows
        dm = d_offs < D
        mask = rm[:, None] & dm[None, :]

        g_ptrs = G_ptr + r_offs[:, None] * stride_g + d_offs[None, :]
        g_raw = tl.load(g_ptrs, mask=mask, other=0.0)
        if HAS_CLIP_COEF:
            g = (g_raw * clip_coef).to(G_ptr.dtype.element_ty).to(tl.float32)
        else:
            g = g_raw.to(tl.float32)

        act_row = rm & (tl.sum((g != 0.0).to(tl.int32), axis=1) != 0)
        if tl.sum(act_row.to(tl.int32), axis=0) == 0:
            return
        act_mask = act_row[:, None] & dm[None, :]

        p_ptrs = P_ptr + r_offs[:, None] * stride_p + d_offs[None, :]
        m_ptrs = M_ptr + r_offs[:, None] * stride_m + d_offs[None, :]
        p = tl.load(p_ptrs, mask=act_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptrs, mask=act_mask, other=0.0).to(tl.float32)

        c_t = beta1 * m + (1.0 - beta1) * g
        upd = tl.where(c_t > 0.0, 1.0, tl.where(c_t < 0.0, -1.0, 0.0))
        if weight_decay != 0.0:
            upd = upd + weight_decay * p
        p = p - lr * upd
        m = beta2 * m + (1.0 - beta2) * g

        tl.store(p_ptrs, p.to(P_ptr.dtype.element_ty), mask=act_mask)
        tl.store(m_ptrs, m.to(M_ptr.dtype.element_ty), mask=act_mask)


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

    # Saturating counter: uint16 row_step clamps at 65535 instead of wrapping
    # (int64 default path is value-identical to the old code).
    steps = row_step.index_select(0, active_rows).to(torch.int64) + 1
    steps = steps.clamp(max=_row_step_max_for(row_step)).to(dtype=row_step.dtype)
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


def _row_sparse_adamw_pytorch_int8v(
    param: torch.Tensor,
    active_rows: torch.Tensor,
    active_grads: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq_int8: torch.Tensor,
    sq_scale: torch.Tensor,
    row_step: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """F4 opt-in int8 sqrt(v) second-moment fallback (PyTorch path only).

    Stores `s = sqrt(v)` quantized to int8 with a device-side fp32 per-tensor
    scale instead of fp32 `v`: ~4x smaller second-moment state. AdamW only ever
    reads `sqrt(v)`, so storing the root directly avoids a sqrt per step. The
    update math runs in fp32 on the dequantized value; the stored state is
    lossy (opt-in, default off). The scale tracks the running max of s so the
    int8 range stays utilized: scale <- max(scale * 0.999, max(s_new) / 127).
    """
    if active_rows.numel() == 0:
        return

    steps = row_step.index_select(0, active_rows).to(torch.int64) + 1
    steps = steps.clamp(max=_row_step_max_for(row_step)).to(dtype=row_step.dtype)
    row_step.index_copy_(0, active_rows, steps)

    steps_f = steps.to(dtype=torch.float32).unsqueeze(-1)
    bc1 = 1.0 - (beta1 ** steps_f)
    bc2 = 1.0 - (beta2 ** steps_f)
    step_size = lr / bc1
    inv_sqrt_bc2 = torch.rsqrt(bc2)

    p_rows = param.data.index_select(0, active_rows).float()
    g_rows = active_grads.float()
    m_rows = exp_avg.index_select(0, active_rows).float()
    # Dequantize s = sqrt(v) from int8 storage.
    scale = sq_scale.detach().float().reshape(())
    s_rows = exp_avg_sq_int8.index_select(0, active_rows).float() * (scale / 127.0)
    v_rows = s_rows * s_rows

    if weight_decay != 0.0:
        p_rows = p_rows * (1.0 - lr * weight_decay)

    m_rows = beta1 * m_rows + (1.0 - beta1) * g_rows
    v_new = beta2 * v_rows + (1.0 - beta2) * (g_rows * g_rows)
    s_new = torch.sqrt(v_new)
    denom = s_new * inv_sqrt_bc2 + eps
    p_rows = p_rows - step_size * (m_rows / denom)

    # Re-quantize sqrt(v) to int8 with an updated device-side scale (no host sync).
    new_scale = torch.maximum(scale * 0.999, s_new.max() / 127.0)
    q = torch.round((s_new / new_scale * 127.0).clamp(-127.0, 127.0)).to(torch.int8)

    param.data.index_copy_(0, active_rows, p_rows.to(dtype=param.dtype))
    exp_avg.index_copy_(0, active_rows, m_rows.to(dtype=exp_avg.dtype))
    exp_avg_sq_int8.index_copy_(0, active_rows, q)
    sq_scale.copy_(new_scale)


def _triton_num_warps(block_d: int) -> int:
    # Small BLOCK_D tiles (<=32) only need 1 warp: 2+ warps leaves most lanes
    # masked off, wasting CTA slots on the 6.25M-CTA dense dispatch.
    if block_d <= 32:
        return 1
    return 4 if block_d <= 64 else 8


@torch.no_grad()
def row_sparse_adamw_step_param(
    p: torch.Tensor,
    state: dict,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    clip_coef: Optional[torch.Tensor] = None,
    found_inf: Optional[torch.Tensor] = None,
) -> None:
    """Perform a single row-sparse AdamW update on a 2D embedding parameter in-place.

    Supports both dense 2D gradients and PyTorch sparse COO gradients, updating only
    rows with non-zero gradients and maintaining per-row step counters in `state["row_step"]`.

    When `found_inf` is provided (0-d device tensor, 1.0 = skip), the Triton dense
    kernel early-returns via KEEP_ptr so the step is an exact no-op even if grads
    contain NaN. On the PyTorch fallback, grads are zeroed via torch.where first.

    `clip_coef` (B6 fold, 0-d device tensor or None) scales the grad in-register on
    the Triton paths and on the fallback selection, bit-exact vs the trainer's old
    in-place `.grad.mul_(coef)` pre-scaling (same dtype rounding), so the trainer
    no longer needs a separate _foreach_mul_ pass over the Engram grad.
    """
    grad = p.grad
    if grad is None:
        return
    if p.ndim != 2:
        raise ValueError(
            f"RowSparseAdamW expects 2D row-embedding parameters, got shape {tuple(p.shape)}"
        )

    if len(state) == 0:
        # F4 opt-in state diet: BF16 moments and/or int8 sqrt(v) second moment.
        state_dtype = torch.bfloat16 if _ENGRAM_BF16_STATES else torch.float32
        state["exp_avg"] = torch.zeros_like(p, dtype=state_dtype)
        if _ENGRAM_INT8_V:
            # int8 storage of sqrt(v) with a device-side fp32 scale (fallback
            # path only; Triton is disabled for this mode below).
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.int8)
            state["exp_avg_sq_scale"] = torch.ones((), dtype=torch.float32, device=p.device)
        else:
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=state_dtype)
        state["row_step"] = torch.zeros(
            (p.shape[0],), dtype=_row_step_dtype_for(p.device), device=p.device
        )
    elif "row_step" not in state:
        s_val = state.pop("step", 0)
        init_step = int(s_val.item()) if isinstance(s_val, torch.Tensor) else int(s_val)
        state["row_step"] = torch.full(
            (p.shape[0],), init_step, dtype=_row_step_dtype_for(p.device), device=p.device
        )

    # P2-23 (r2): validate/migrate the stored state only AFTER the found_inf
    # sparse-grad early return below, so a GradScaler-skipped step can never
    # mutate the state representation (a migration would otherwise rewrite
    # exp_avg_sq/scale on a step that must be an exact no-op).
    _found_inf_skip_sparse = (
        found_inf is not None
        and grad.is_sparse
        and bool((found_inf.reshape(()).to(dtype=torch.float32) != 0.0).item())
    )
    if not _found_inf_skip_sparse:
        # P1-13: validate the stored second moment and migrate it when
        # KOPT_ENGRAM_INT8_V was toggled across the checkpoint resume.
        _validate_and_migrate_exp_avg_sq_state_(p, state)

    exp_avg: torch.Tensor = state["exp_avg"]
    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
    row_step: torch.Tensor = state["row_step"]

    # When found_inf is set, prepare a device-side float32 keep scalar (1.0 when
    # fi == 0.0, else 0.0) on p.device for Triton KEEP_ptr early-return. On
    # fallback paths, zero grads via torch.where (NOT mul: NaN * 0 = NaN).
    use_triton_common = (
        HAS_TRITON
        and not _ENGRAM_INT8_V  # int8 sqrt(v) storage has no Triton kernel yet
        and p.is_cuda
        and grad.is_cuda
        and grad.device == p.device
        and exp_avg.device == p.device
        and exp_avg_sq.device == p.device
        and row_step.device == p.device
        and p.data.stride(1) == 1
        and exp_avg.stride(1) == 1
        and exp_avg_sq.stride(1) == 1
    )
    keep_tensor: Optional[torch.Tensor] = None
    effective_grad = grad
    if found_inf is not None:
        fi = found_inf.reshape(()).to(dtype=torch.float32)
        use_triton_dense = use_triton_common and not grad.is_sparse
        if use_triton_dense:
            keep_tensor = (fi == 0.0).to(dtype=torch.float32, device=p.device).contiguous()
        elif not grad.is_sparse:
            skip = (fi != 0.0).to(device=grad.device)
            effective_grad = torch.where(skip, torch.zeros_like(grad), grad)
        else:
            # Sparse COO fallback already syncs on the host; a quick host check
            # here is acceptable on this slow path. (The validation/migration
            # above was already gated on this same condition, P2-23 r2.)
            if bool((fi != 0.0).item()):
                return

    use_triton = use_triton_common
    if (not grad.is_sparse) and use_triton:
        # Zero-sync GPU fast path for dense Engram gradients (no .nonzero() host sync).
        # 2D [32,16]/[16,32] w=4 tiling for D <= 32; BLOCK_R row tiling for D > 32.
        num_rows = p.shape[0]
        D = p.shape[1]
        if num_rows == 0 or D == 0:
            return
        g_arg = grad.contiguous()
        has_keep = keep_tensor is not None
        keep_arg = keep_tensor if has_keep else p.data  # dummy when unused
        has_clip = clip_coef is not None
        clip_arg = (
            clip_coef.detach().to(dtype=torch.float32, device=p.device).contiguous()
            if has_clip
            else p.data  # dummy pointer, unused when HAS_CLIP_COEF=False
        )
        if D <= 32:
            block_r, block_d = (32, 16) if D <= 16 else (16, 32)
            num_ctas = (num_rows + block_r - 1) // block_r
            _row_sparse_adamw_dense_2d_kernel[(num_ctas,)](
                p.data,
                g_arg,
                exp_avg,
                exp_avg_sq,
                row_step,
                keep_arg,
                clip_arg,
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
                _row_step_max_for(row_step),
                HAS_KEEP=has_keep,
                HAS_CLIP_COEF=has_clip,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            block_d = max(16, min(128, 1 << (D - 1).bit_length()))
            block_r = SPARSE_BLOCK_R
            num_ctas = (num_rows + block_r - 1) // block_r
            _row_sparse_adamw_dense_kernel[(num_ctas,)](
                p.data,
                g_arg,
                exp_avg,
                exp_avg_sq,
                row_step,
                keep_arg,
                clip_arg,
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
                _row_step_max_for(row_step),
                HAS_KEEP=has_keep,
                HAS_CLIP_COEF=has_clip,
                BLOCK_D=block_d,
                BLOCK_R=block_r,
                num_warps=_triton_num_warps(block_d),
            )
        # P1-11: the Triton kernel writes p through raw pointers and does not
        # bump Tensor._version; mark the param mutated for version-keyed caches.
        bump_weight_mutation_counter_(p)
        return

    grad = effective_grad

    # P2-37: on the PyTorch fallback, fold clip_coef into the grad BEFORE the
    # active-row nz check so row activity matches the Triton kernel (which
    # checks the clip-scaled grad in registers) and the rounding matches the
    # trainer's old in-place .grad.mul_(coef) (multiply in the promoted dtype,
    # cast back to the grad dtype -- NOT casting the coefficient down first).
    clip_prefolded = False

    if grad.is_sparse:
        g_coal = grad.coalesce()
        active_rows = g_coal.indices()[0].to(dtype=torch.int64).contiguous()
        active_grads = g_coal.values().contiguous()
        g_indexed_by_row_id = False
        if (not use_triton) and clip_coef is not None:
            active_grads = (active_grads * clip_coef).to(dtype=active_grads.dtype)
            clip_prefolded = True
        # Only filter explicit zero rows on CPU/PyTorch fallback; Triton skips them in registers.
        if (not use_triton) and active_rows.numel() > 0:
            nz = (active_grads != 0).any(dim=-1)
            if not bool(nz.all()):
                active_rows = active_rows[nz].contiguous()
                active_grads = active_grads[nz].contiguous()
    else:
        if (not use_triton) and clip_coef is not None:
            grad = (grad * clip_coef).to(dtype=grad.dtype)
            clip_prefolded = True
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
        has_clip = clip_coef is not None
        clip_arg = (
            clip_coef.detach().to(dtype=torch.float32, device=p.device).contiguous()
            if has_clip
            else p.data  # dummy pointer, unused when HAS_CLIP_COEF=False
        )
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
            clip_arg,
            _row_step_max_for(row_step),
            G_INDEXED_BY_ROW_ID=g_indexed_by_row_id,
            HAS_CLIP_COEF=has_clip,
            BLOCK_D=block_d,
            num_warps=_triton_num_warps(block_d),
        )
    else:
        g_sel = (
            active_grads.index_select(0, active_rows)
            if g_indexed_by_row_id
            else active_grads
        )
        if clip_coef is not None and not clip_prefolded:
            # Defensive only: the fallback prefolds clip_coef above (P2-37).
            g_sel = (g_sel * clip_coef).to(dtype=g_sel.dtype)
        if _ENGRAM_INT8_V:
            _row_sparse_adamw_pytorch_int8v(
                p,
                active_rows,
                g_sel,
                exp_avg,
                state["exp_avg_sq"],
                state["exp_avg_sq_scale"],
                row_step,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=weight_decay,
            )
        else:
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

    # P1-11: reached only after a real update (Triton sparse launch or PyTorch
    # fallback); the .data writes and raw kernels do not bump Tensor._version,
    # so mark the param mutated for version-keyed weight caches.
    bump_weight_mutation_counter_(p)


@torch.no_grad()
def row_sparse_lazy_lion_step_param(
    p: torch.Tensor,
    state: dict,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.99,
    weight_decay: float = 0.0,
    clip_coef: Optional[torch.Tensor] = None,
    found_inf: Optional[torch.Tensor] = None,
) -> None:
    """Zero-sync BF16 row-sparse Lazy Lion step on a 2D embedding parameter in-place.

    Mathematically identical to `optim.row_sparse_lazy_lion_step_param`: tracks a single
    BF16 momentum buffer `m` in `state["exp_avg"]`, updates `p` only on rows with any
    non-zero grad element (dormant rows stay bit-exact), and applies
    `p -= lr * (sign(beta1*m + (1-beta1)*g) + weight_decay * p)` on active rows.

    `clip_coef` (B6 fold, 0-d device tensor or None) scales the GRAD -- both in the
    sign() direction and in the momentum update -- matching the trainer's old
    in-place `.grad.mul_(coef)` pre-scaling bit-exactly (it previously scaled
    eff_lr, which is NOT equivalent for Lion; no caller used that form).

    On CUDA with Triton available and dense 2D grads, dispatches to
    `_row_sparse_lazy_lion_dense_kernel` (BLOCK_R rows per CTA, d_start loop over D,
    zero host syncs, zero intermediate [V, D] temporaries). Falls back to the exact
    eager PyTorch path otherwise (CPU, no Triton, sparse grads, or non-2D params).
    Sparse COO grads use a values-only path that never materializes a dense [V, D]
    grad tensor. When `found_inf` is provided, the Triton kernel early-returns via
    KEEP_ptr and the fallback zeroes grads via torch.where.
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
        and p.data.stride(1) == 1
        and m_bf16.stride(1) == 1
    )
    keep_tensor: Optional[torch.Tensor] = None
    effective_grad = grad
    if found_inf is not None:
        fi = found_inf.reshape(()).to(dtype=torch.float32)
        if use_triton:
            keep_tensor = (fi == 0.0).to(dtype=torch.float32, device=p.device).contiguous()
        elif not grad.is_sparse:
            skip = (fi != 0.0).to(device=grad.device)
            effective_grad = torch.where(skip, torch.zeros_like(grad), grad)
        else:
            if bool((fi != 0.0).item()):
                return

    if use_triton:
        num_rows = p.shape[0]
        D = p.shape[1]
        if num_rows == 0 or D == 0:
            return
        g_arg = grad.contiguous()
        has_clip = clip_coef is not None
        has_keep = keep_tensor is not None
        clip_arg = (
            clip_coef.detach().to(dtype=torch.float32, device=p.device).contiguous()
            if has_clip
            else p.data  # dummy pointer, unused when HAS_CLIP_COEF=False
        )
        keep_arg = keep_tensor if has_keep else p.data  # dummy when unused
        if D <= 32:
            block_r, block_d = (32, 16) if D <= 16 else (16, 32)
            num_ctas = (num_rows + block_r - 1) // block_r
            _row_sparse_lazy_lion_dense_2d_kernel[(num_ctas,)](
                p.data,
                g_arg,
                m_bf16,
                clip_arg,
                keep_arg,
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
                HAS_KEEP=has_keep,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            block_d = max(16, min(128, 1 << (D - 1).bit_length()))
            block_r = SPARSE_BLOCK_R
            num_ctas = (num_rows + block_r - 1) // block_r
            _row_sparse_lazy_lion_dense_kernel[(num_ctas,)](
                p.data,
                g_arg,
                m_bf16,
                clip_arg,
                keep_arg,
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
                HAS_KEEP=has_keep,
                BLOCK_D=block_d,
                BLOCK_R=block_r,
                num_warps=_triton_num_warps(block_d),
            )
        # P1-11: raw kernel write does not bump Tensor._version.
        bump_weight_mutation_counter_(p)
        return

    # Exact eager PyTorch fallback (CPU / no Triton / sparse grads).
    g = effective_grad
    if g.is_sparse:
        # Sparse COO path: operate on values only, never materialize [V, D] dense.
        g_coal = g.coalesce()
        indices = g_coal.indices()
        values = g_coal.values()  # (nnz, D)
        if clip_coef is not None:
            # B6 fold: same rounding as the trainer's old in-place
            # .grad.values().mul_(coef) (promoted-dtype multiply, cast back).
            values = (values * clip_coef).to(dtype=values.dtype)
        if values.numel() == 0:
            return
        nz = values.ne(0).any(dim=-1)
        if not bool(nz.any()):
            return
        if not bool(nz.all()):
            indices = indices[:, nz]
            values = values[nz]
        row_ids = indices[0].to(dtype=torch.int64)
        # Update only active rows via index_select/index_copy (no .to_dense()).
        m_rows = m_bf16.index_select(0, row_ids).float()
        g_rows = values.float()
        p_rows = p.detach().index_select(0, row_ids).float()
        c_t = m_rows.mul(beta1).add(g_rows, alpha=1.0 - beta1)
        upd = c_t.sign()
        if weight_decay != 0.0:
            upd = upd + weight_decay * p_rows
        new_p_rows = p_rows - lr * upd
        new_m_rows = m_rows.mul(beta2).add(g_rows, alpha=1.0 - beta2)
        p.detach().index_copy_(0, row_ids, new_p_rows.to(dtype=p.dtype))
        m_bf16.index_copy_(0, row_ids, new_m_rows.to(dtype=torch.bfloat16))
        bump_weight_mutation_counter_(p)
        return

    if clip_coef is not None:
        # B6 fold on the dense fallback: same rounding as the trainer's old
        # in-place pre-scaling (promoted-dtype multiply, cast back).
        g = (g * clip_coef).to(dtype=g.dtype)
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
    bump_weight_mutation_counter_(p)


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
    def step(self, closure=None, found_inf: Optional[torch.Tensor] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            clip_coef = group.get("clip_coef")  # B6 fold (set by the trainer)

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

        # P2-42: clip_coef is a per-step transient set by the trainer before
        # each step; never let it persist in param_groups where state_dict()
        # would serialize it into checkpoints (and replay it on resume).
        for group in self.param_groups:
            group.pop("clip_coef", None)

        return loss
