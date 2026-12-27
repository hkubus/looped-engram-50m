"""Specialized fused Triton Linear-CE kernels for small D (e.g. D=64), huge V (248,320).

Design tailored for Blackwell (sm_120, 128 MiB L2 cache, 188 SMs, Triton 3.8.0):
  - Never materializes [N, V] logits in HBM (extra scratch memory < 2 MiB vs 31.3 GiB for
    CCE torch_compile).
  - Forward (N-parallel): keeps x_tile [BLOCK_N, D_PAD] in registers/SRAM and streams
    L2-resident W [BLOCK_V, D_PAD] (30.3 MiB for 248,320 x 64 bf16, fits 4x in L2) with
    base-2 online LSE (exp2/log2), hoisted pointer increments, EVEN_V/EVEN_D fast paths
    (Qwen V=248,320 = 970*256, D=64), and single-pass target logit gather.
  - Backward dX (N-parallel): zero atomics; recomputes probs from saved base-2 LSE,
    accumulates probs @ W in fp32 via tensor cores, subtracts W[t_n] once, scales in fp32.
  - Backward dW (V-parallel): zero atomics; keeps w_tile [BLOCK_V, D_PAD] in registers and
    streams L2-resident X [BLOCK_N, D_PAD] (4-8 MiB); stores +inf in LSE2 for ignored tokens
    so inner loop skips target-mask loads completely, followed by a single fp32 index_add_
    for the sparse target term.
  - Dual-exit single-pass fused CE (`triton_dual_linear_cross_entropy`): streams the 30.3 MiB
    W matrix ONCE across forward, dX, and dW when computing two exits (e.g. stochastic aux +
    final exit) against shared weight & targets, cutting W L2/HBM traffic and dW writes 2x.
  - Zero CPU-GPU syncs (.item() / nonzero() / argsort()), all-ignored safe, CUDA-graph safe,
    fp16-underflow-safe via PROB_SCALE, and registered as torch.library.custom_op for 0
    torch.compile graph breaks.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def has_triton_ce() -> bool:
    """Return True when Triton is installed and fused ops are not disabled via NO_FUSED_OPS=1."""
    return HAS_TRITON and os.environ.get("NO_FUSED_OPS", "0") != "1"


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


_SM120_MAX_SMEM_BYTES = 101376


def _estimate_ce_smem_bytes(
    block_n: int,
    block_v: int,
    d_pad: int,
    num_stages: int,
    elem_bytes: int,
    *,
    is_dw: bool = False,
    is_dual: bool = False,
) -> int:
    """Conservative dynamic SMEM estimate (bytes) for Triton linear-CE tiles."""
    if is_dw:
        static_rows = block_v
        stream_rows = (2 * block_n) if is_dual else block_n
    else:
        static_rows = (2 * block_n) if is_dual else block_n
        stream_rows = block_v
    return (static_rows + stream_rows * max(1, int(num_stages))) * int(d_pad) * int(elem_bytes)


def _smem_budget_bytes(d_pad: int, elem_bytes: int, device_smem_limit: int = _SM120_MAX_SMEM_BYTES) -> int:
    """Return an sm_120-safe SMEM budget (<= 101,376 B) with headroom for large D / fp32."""
    cap = min(int(device_smem_limit), _SM120_MAX_SMEM_BYTES)
    if d_pad >= 128 or elem_bytes >= 4:
        return min(cap, 81920)
    return min(cap, 98304)


if HAS_TRITON:
    # Tuned for sm_120 (188 SMs, 128 MiB L2, 99 KiB = 101,376 B opt-in SMEM/SM):
    # Includes high-throughput tiles for D=64 bf16 plus smaller num_stages=2 tiles for
    # D=128/256 and fp32 so autotune never hits OutOfResources on Blackwell sm_120.
    _FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 256, "BLOCK_V": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=3),
    ]

    _DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 256}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 256}, num_warps=4, num_stages=3),
    ]

    _DUAL_FWD_DX_CONFIGS = [
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 16, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 32, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_V": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_V": 256}, num_warps=4, num_stages=2),
    ]

    _DUAL_DW_CONFIGS = [
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_V": 256, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ]

    def _make_smem_pruner(*, is_dw: bool, is_dual: bool):
        def _prune(configs, named_args, **kwargs):
            d_pad = int(kwargs.get("D_PAD", named_args.get("D_PAD", 64)))
            w_ptr = named_args.get("W_ptr")
            is_ieee = (
                bool(kwargs.get("USE_IEEE", False))
                or bool(named_args.get("USE_IEEE", False))
                or getattr(w_ptr, "dtype", None) == torch.float32
            )
            elem_bytes = 4 if is_ieee else 2
            device_smem = _SM120_MAX_SMEM_BYTES
            if isinstance(w_ptr, torch.Tensor) and w_ptr.is_cuda:
                try:
                    props = torch.cuda.get_device_properties(w_ptr.device)
                    optin = getattr(props, "shared_memory_per_block_optin", 0)
                    if optin and optin > 0:
                        device_smem = min(device_smem, int(optin))
                except Exception:
                    pass
            budget = _smem_budget_bytes(d_pad, elem_bytes, device_smem_limit=device_smem)

            kept = [
                c
                for c in configs
                if _estimate_ce_smem_bytes(
                    int(c.kwargs.get("BLOCK_N", 64)),
                    int(c.kwargs.get("BLOCK_V", 64)),
                    d_pad,
                    int(getattr(c, "num_stages", 2)),
                    elem_bytes,
                    is_dw=is_dw,
                    is_dual=is_dual,
                )
                <= budget
            ]
            if is_dual and is_ieee:
                # fp32 IEEE FMA dot products spill massively in ptxas on large dual-exit tiles.
                small = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) <= 64 and c.kwargs.get("BLOCK_V", 0) <= 64
                ]
                if small:
                    kept = small
            elif d_pad <= 64 and elem_bytes == 2:
                # Skip tiny fallback tiles for fast D<=64 bf16/fp16 autotuning.
                fast = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) >= 64 and c.kwargs.get("BLOCK_V", 0) >= 64
                ]
                if fast:
                    kept = fast
            elif d_pad == 128 and elem_bytes == 2:
                # Skip tiny <32 fallback tiles for D=128 bf16/fp16 (e.g. Kairo-100M v2b).
                fast = [
                    c
                    for c in kept
                    if c.kwargs.get("BLOCK_N", 0) >= 32 and c.kwargs.get("BLOCK_V", 0) >= 32
                ]
                if fast:
                    kept = fast
            if kept:
                return kept
            # Guaranteed fallback: pick the single config with minimum estimated SMEM.
            return [
                min(
                    configs,
                    key=lambda c: _estimate_ce_smem_bytes(
                        int(c.kwargs.get("BLOCK_N", 64)),
                        int(c.kwargs.get("BLOCK_V", 64)),
                        d_pad,
                        int(getattr(c, "num_stages", 2)),
                        elem_bytes,
                        is_dw=is_dw,
                        is_dual=is_dual,
                    ),
                )
            ]

        return _prune

    _prune_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=False)
    _prune_dw_configs = _make_smem_pruner(is_dw=True, is_dual=False)
    _prune_dual_fwd_dx_configs = _make_smem_pruner(is_dw=False, is_dual=True)
    _prune_dual_dw_configs = _make_smem_pruner(is_dw=True, is_dual=True)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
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
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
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
        if EVEN_D:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x_tile = tl.load(
                x_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            logits_2 = logits * LOG2E
            m_block = tl.max(logits_2, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.exp2(logits_2 - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            w_ptrs += w_step

        # Gather W[t_n] after V-loop while W is L2-hot and out of the main loop's live registers.
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        target_logit = tl.sum(x_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            target_logit = target_logit + b_target

        lse_2 = m_i + tl.log2(l_i)
        lse = lse_2 * LN2
        loss_i = tl.where(valid, lse - target_logit + z_loss_weight * (lse * lse), 0.0)
        # Store +inf for ignored tokens so backward dW skips loading targets completely.
        lse_2_store = tl.where(valid, lse_2, float("inf"))
        tl.store(LSE2_ptr + n_offs, lse_2_store, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _linear_ce_dx_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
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
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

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
        if EVEN_D:
            x_tile = tl.load(
                x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x_tile = tl.load(
                x_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dx_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits = tl.dot(
                    x_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            if PROB_SCALE != 1.0:
                probs_cast = (probs * PROB_SCALE).to(x_tile.dtype)
            else:
                probs_cast = probs.to(x_tile.dtype)

            if USE_IEEE:
                dx_acc = tl.dot(
                    probs_cast, w_tile, acc=dx_acc, input_precision="ieee", out_dtype=tl.float32
                )
            else:
                dx_acc = tl.dot(probs_cast, w_tile, acc=dx_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        if PROB_SCALE != 1.0:
            dx_raw = dx_acc * (1.0 / PROB_SCALE) * z_factor[:, None] - w_target.to(tl.float32)
        else:
            dx_raw = dx_acc * z_factor[:, None] - w_target.to(tl.float32)
        dx_out = tl.where(valid[:, None], dx_raw * scale, 0.0)
        dx_ptrs = (
            DX_ptr
            + n_offs[:, None].to(tl.int64) * stride_dxn
            + d_offs[None, :].to(tl.int64) * stride_dxd
        )
        if EVEN_D:
            tl.store(dx_ptrs, dx_out.to(DX_ptr.dtype.element_ty), mask=n_mask[:, None])
        else:
            tl.store(
                dx_ptrs,
                dx_out.to(DX_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )

    @triton.autotune(
        configs=_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_dw_configs},
    )
    @triton.jit
    def _linear_ce_dw_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DW_ptr,
        DB_ptr,
        N,
        V,
        D,
        stride_xn,
        stride_xd,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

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
        if EVEN_D:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            w_tile = tl.load(
                w_ptrs,
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x_ptrs = (
            X_ptr
            + n_init[:, None].to(tl.int64) * stride_xn
            + d_offs[None, :].to(tl.int64) * stride_xd
        )
        x_step = BLOCK_N * stride_xn
        lse_ptrs = LSE2_ptr + n_init

        for n_start in range(0, N, BLOCK_N):
            if EVEN_N and EVEN_D:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
                x_tile = tl.load(x_ptrs, eviction_policy="evict_last")
            elif EVEN_N:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
                x_tile = tl.load(
                    x_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                n_mask = (n_start + n_init) < N
                lse_2 = tl.load(
                    lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
                if EVEN_D:
                    x_tile = tl.load(
                        x_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    x_tile = tl.load(
                        x_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits = tl.dot(
                    w_tile, tl.trans(x_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits = tl.dot(w_tile, tl.trans(x_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                logits = logits + b_tile[:, None]

            # Ignored and OOB tokens have lse_2 = +inf, so exp2(-inf) == 0.0 automatically.
            probs = tl.exp2(logits * LOG2E - lse_2[None, :])
            if z_loss_weight != 0.0:
                z_factor = tl.where(lse_2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
                probs = probs * z_factor[None, :]
            if NEEDS_DB:
                db_acc += tl.sum(probs, axis=1)
            if NEEDS_DW:
                if PROB_SCALE != 1.0:
                    probs_cast = (probs * PROB_SCALE).to(w_tile.dtype)
                else:
                    probs_cast = probs.to(w_tile.dtype)

                if USE_IEEE:
                    dw_acc = tl.dot(
                        probs_cast, x_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dw_acc = tl.dot(probs_cast, x_tile, acc=dw_acc, out_dtype=tl.float32)
            x_ptrs += x_step
            lse_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * scale
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * scale, mask=v_mask)

    # -----------------------------------------------------------------------
    # Dual-exit single-pass fused Triton kernels (stream W ONCE for 2 exits)
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_dual_fwd_dx_configs},
    )
    @triton.jit
    def _dual_linear_ce_fwd_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE1_ptr,
        LSE2_ptr,
        LOSS1_ptr,
        LOSS2_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        x1_ptrs = (
            X1_ptr
            + n_offs[:, None].to(tl.int64) * stride_x1n
            + d_offs[None, :].to(tl.int64) * stride_x1d
        )
        x2_ptrs = (
            X2_ptr
            + n_offs[:, None].to(tl.int64) * stride_x2n
            + d_offs[None, :].to(tl.int64) * stride_x2d
        )
        if EVEN_D:
            x1_tile = tl.load(
                x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
            x2_tile = tl.load(
                x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            x1_tile = tl.load(
                x1_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            x2_tile = tl.load(
                x2_ptrs,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        m1 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        m2 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l2 = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            wt = tl.trans(w_tile)

            if USE_IEEE:
                logits1 = tl.dot(x1_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                logits2 = tl.dot(x2_tile, wt, input_precision="ieee", out_dtype=tl.float32)
            else:
                logits1 = tl.dot(x1_tile, wt, out_dtype=tl.float32)
                logits2 = tl.dot(x2_tile, wt, out_dtype=tl.float32)

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits1 = logits1 + b_tile[None, :]
                logits2 = logits2 + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits1 = tl.where(v_mask[None, :], logits1, float("-inf"))
                logits2 = tl.where(v_mask[None, :], logits2, float("-inf"))

            l1_2 = logits1 * LOG2E
            mb1 = tl.max(l1_2, axis=1)
            mn1 = tl.maximum(m1, mb1)
            a1 = tl.where(mn1 == float("-inf"), 0.0, tl.exp2(m1 - mn1))
            l1 = l1 * a1 + tl.sum(tl.exp2(l1_2 - mn1[:, None]), axis=1)
            m1 = mn1

            l2_2 = logits2 * LOG2E
            mb2 = tl.max(l2_2, axis=1)
            mn2 = tl.maximum(m2, mb2)
            a2 = tl.where(mn2 == float("-inf"), 0.0, tl.exp2(m2 - mn2))
            l2 = l2 * a2 + tl.sum(tl.exp2(l2_2 - mn2[:, None]), axis=1)
            m2 = mn2

            w_ptrs += w_step

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        else:
            w_target = tl.load(
                wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)
        tlogit1 = tl.sum(x1_tile.to(tl.float32) * w_target, axis=1)
        tlogit2 = tl.sum(x2_tile.to(tl.float32) * w_target, axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            tlogit1 = tlogit1 + b_target
            tlogit2 = tlogit2 + b_target

        lse1 = m1 + tl.log2(l1)
        lse2 = m2 + tl.log2(l2)
        lse1_e = lse1 * LN2
        lse2_e = lse2 * LN2
        loss1_i = tl.where(valid, lse1_e - tlogit1 + z_loss_weight * (lse1_e * lse1_e), 0.0)
        loss2_i = tl.where(valid, lse2_e - tlogit2 + z_loss_weight * (lse2_e * lse2_e), 0.0)
        tl.store(LSE1_ptr + n_offs, tl.where(valid, lse1, float("inf")), mask=n_mask)
        tl.store(LSE2_ptr + n_offs, tl.where(valid, lse2, float("inf")), mask=n_mask)
        tl.store(LOSS1_ptr + n_offs, loss1_i, mask=n_mask)
        tl.store(LOSS2_ptr + n_offs, loss2_i, mask=n_mask)

    @triton.autotune(
        configs=_DUAL_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD", "COMPUTE_DX1", "COMPUTE_DX2"],
        prune_configs_by={"early_config_prune": _prune_dual_fwd_dx_configs},
    )
    @triton.jit
    def _dual_linear_ce_dx_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        T_ptr,
        LSE1_ptr,
        LSE2_ptr,
        SCALE1_ptr,
        SCALE2_ptr,
        DX1_ptr,
        DX2_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        stride_dx1n,
        stride_dx1d,
        stride_dx2n,
        stride_dx2d,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        COMPUTE_DX1: tl.constexpr,
        COMPUTE_DX2: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        if COMPUTE_DX1:
            scale1 = tl.load(SCALE1_ptr)
            x1_ptrs = (
                X1_ptr
                + n_offs[:, None].to(tl.int64) * stride_x1n
                + d_offs[None, :].to(tl.int64) * stride_x1d
            )
            if EVEN_D:
                x1_tile = tl.load(
                    x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                x1_tile = tl.load(
                    x1_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            lse1 = tl.load(LSE1_ptr + n_offs, mask=n_mask, other=float("inf"))
            dx1_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        if COMPUTE_DX2:
            scale2 = tl.load(SCALE2_ptr)
            x2_ptrs = (
                X2_ptr
                + n_offs[:, None].to(tl.int64) * stride_x2n
                + d_offs[None, :].to(tl.int64) * stride_x2d
            )
            if EVEN_D:
                x2_tile = tl.load(
                    x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first"
                )
            else:
                x2_tile = tl.load(
                    x2_ptrs,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            lse2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))
            dx2_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w_step = BLOCK_V * stride_wv

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(
                    w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    w_tile = tl.load(
                        w_ptrs,
                        mask=v_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
            wt = tl.trans(w_tile)
            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)

            if COMPUTE_DX1:
                if USE_IEEE:
                    logits1 = tl.dot(x1_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits1 = tl.dot(x1_tile, wt, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits1 = logits1 + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits1 = tl.where(v_mask[None, :], logits1, float("-inf"))
                p1 = tl.exp2(logits1 * LOG2E - lse1[:, None])
                p1_c = (p1 * PROB_SCALE).to(x1_tile.dtype) if PROB_SCALE != 1.0 else p1.to(x1_tile.dtype)
                if USE_IEEE:
                    dx1_acc = tl.dot(
                        p1_c, w_tile, acc=dx1_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dx1_acc = tl.dot(p1_c, w_tile, acc=dx1_acc, out_dtype=tl.float32)

            if COMPUTE_DX2:
                if USE_IEEE:
                    logits2 = tl.dot(x2_tile, wt, input_precision="ieee", out_dtype=tl.float32)
                else:
                    logits2 = tl.dot(x2_tile, wt, out_dtype=tl.float32)
                if HAS_BIAS:
                    logits2 = logits2 + b_tile[None, :]
                if not EVEN_V:
                    v_mask = (v_start + v_init) < V
                    logits2 = tl.where(v_mask[None, :], logits2, float("-inf"))
                p2 = tl.exp2(logits2 * LOG2E - lse2[:, None])
                p2_c = (p2 * PROB_SCALE).to(x2_tile.dtype) if PROB_SCALE != 1.0 else p2.to(x2_tile.dtype)
                if USE_IEEE:
                    dx2_acc = tl.dot(
                        p2_c, w_tile, acc=dx2_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dx2_acc = tl.dot(p2_c, w_tile, acc=dx2_acc, out_dtype=tl.float32)
            w_ptrs += w_step

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        else:
            w_target = tl.load(
                wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0
            ).to(tl.float32)

        if COMPUTE_DX1:
            z1_f = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse1 * LN2), 0.0)
            dx1_raw = (
                (dx1_acc * (1.0 / PROB_SCALE) * z1_f[:, None] - w_target)
                if PROB_SCALE != 1.0
                else (dx1_acc * z1_f[:, None] - w_target)
            )
            dx1_out = tl.where(valid[:, None], dx1_raw * scale1, 0.0)
            dx1_ptrs = (
                DX1_ptr
                + n_offs[:, None].to(tl.int64) * stride_dx1n
                + d_offs[None, :].to(tl.int64) * stride_dx1d
            )
            if EVEN_D:
                tl.store(dx1_ptrs, dx1_out.to(DX1_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dx1_ptrs,
                    dx1_out.to(DX1_ptr.dtype.element_ty),
                    mask=n_mask[:, None] & d_mask[None, :],
                )

        if COMPUTE_DX2:
            z2_f = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse2 * LN2), 0.0)
            dx2_raw = (
                (dx2_acc * (1.0 / PROB_SCALE) * z2_f[:, None] - w_target)
                if PROB_SCALE != 1.0
                else (dx2_acc * z2_f[:, None] - w_target)
            )
            dx2_out = tl.where(valid[:, None], dx2_raw * scale2, 0.0)
            dx2_ptrs = (
                DX2_ptr
                + n_offs[:, None].to(tl.int64) * stride_dx2n
                + d_offs[None, :].to(tl.int64) * stride_dx2d
            )
            if EVEN_D:
                tl.store(dx2_ptrs, dx2_out.to(DX2_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dx2_ptrs,
                    dx2_out.to(DX2_ptr.dtype.element_ty),
                    mask=n_mask[:, None] & d_mask[None, :],
                )

    @triton.autotune(
        configs=_DUAL_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_dual_dw_configs},
    )
    @triton.jit
    def _dual_linear_ce_dw_kernel(
        X1_ptr,
        X2_ptr,
        W_ptr,
        B_ptr,
        LSE1_ptr,
        LSE2_ptr,
        R1_ptr,
        R2_ptr,
        MAXS_ptr,
        DW_ptr,
        DB_ptr,
        N,
        V,
        D,
        stride_x1n,
        stride_x1d,
        stride_x2n,
        stride_x2d,
        stride_wv,
        stride_wd,
        stride_dwv,
        stride_dwd,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        pid_v = tl.program_id(0)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        d_offs = tl.arange(0, D_PAD)
        v_mask = v_offs < V
        d_mask = d_offs < D

        r1 = tl.load(R1_ptr)
        r2 = tl.load(R2_ptr)
        max_s = tl.load(MAXS_ptr)

        w_ptrs = (
            W_ptr
            + v_offs[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        if EVEN_D:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            w_tile = tl.load(
                w_ptrs,
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )

        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        x1_ptrs = (
            X1_ptr
            + n_init[:, None].to(tl.int64) * stride_x1n
            + d_offs[None, :].to(tl.int64) * stride_x1d
        )
        x2_ptrs = (
            X2_ptr
            + n_init[:, None].to(tl.int64) * stride_x2n
            + d_offs[None, :].to(tl.int64) * stride_x2d
        )
        x1_step = BLOCK_N * stride_x1n
        x2_step = BLOCK_N * stride_x2n
        lse1_ptrs = LSE1_ptr + n_init
        lse2_ptrs = LSE2_ptr + n_init

        r1_ps = r1 * PROB_SCALE
        r2_ps = r2 * PROB_SCALE

        for n_start in range(0, N, BLOCK_N):
            if EVEN_N and EVEN_D:
                lse1 = tl.load(lse1_ptrs, eviction_policy="evict_last")
                lse2 = tl.load(lse2_ptrs, eviction_policy="evict_last")
                x1_tile = tl.load(x1_ptrs, eviction_policy="evict_last")
                x2_tile = tl.load(x2_ptrs, eviction_policy="evict_last")
            elif EVEN_N:
                lse1 = tl.load(lse1_ptrs, eviction_policy="evict_last")
                lse2 = tl.load(lse2_ptrs, eviction_policy="evict_last")
                x1_tile = tl.load(
                    x1_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
                x2_tile = tl.load(
                    x2_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last"
                )
            else:
                n_mask = (n_start + n_init) < N
                lse1 = tl.load(
                    lse1_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
                lse2 = tl.load(
                    lse2_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last"
                )
                if EVEN_D:
                    x1_tile = tl.load(
                        x1_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                    x2_tile = tl.load(
                        x2_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last"
                    )
                else:
                    x1_tile = tl.load(
                        x1_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    x2_tile = tl.load(
                        x2_ptrs,
                        mask=n_mask[:, None] & d_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )

            if USE_IEEE:
                logits1 = tl.dot(
                    w_tile, tl.trans(x1_tile), input_precision="ieee", out_dtype=tl.float32
                )
                logits2 = tl.dot(
                    w_tile, tl.trans(x2_tile), input_precision="ieee", out_dtype=tl.float32
                )
            else:
                logits1 = tl.dot(w_tile, tl.trans(x1_tile), out_dtype=tl.float32)
                logits2 = tl.dot(w_tile, tl.trans(x2_tile), out_dtype=tl.float32)
            if HAS_BIAS:
                logits1 = logits1 + b_tile[:, None]
                logits2 = logits2 + b_tile[:, None]

            p1_raw = tl.exp2(logits1 * LOG2E - lse1[None, :])
            p2_raw = tl.exp2(logits2 * LOG2E - lse2[None, :])
            if z_loss_weight != 0.0:
                zf1 = tl.where(lse1 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse1 * LN2), 0.0)
                zf2 = tl.where(lse2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse2 * LN2), 0.0)
                p1_raw = p1_raw * zf1[None, :]
                p2_raw = p2_raw * zf2[None, :]
            if NEEDS_DB:
                db_acc += tl.sum(p1_raw * r1 + p2_raw * r2, axis=1)
            if NEEDS_DW:
                p1 = (p1_raw * r1_ps).to(w_tile.dtype)
                p2 = (p2_raw * r2_ps).to(w_tile.dtype)

                if USE_IEEE:
                    dw_acc = tl.dot(
                        p1, x1_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                    dw_acc = tl.dot(
                        p2, x2_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dw_acc = tl.dot(p1, x1_tile, acc=dw_acc, out_dtype=tl.float32)
                    dw_acc = tl.dot(p2, x2_tile, acc=dw_acc, out_dtype=tl.float32)

            x1_ptrs += x1_step
            x2_ptrs += x2_step
            lse1_ptrs += BLOCK_N
            lse2_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * max_s
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * max_s, mask=v_mask)

    # -----------------------------------------------------------------------
    # Signed Hermite-2 Quad-RBF fused CE kernels.
    #
    # Logits: z_v = <h, w_v> + b_v + c_det * <q, w2_v> with w2_v = w_v^2 - mean(w^2).
    # Forward and dX/dQ stream W and W2 tiles together (both L2-resident, 30.3 MiB each
    # in bf16 for V=248,320 x D=64) so the vocab matrices are read once per pass.
    # dW/dW2 is V-parallel and streams X/Q tiles; the sparse target term is applied
    # afterwards with a single fp32 index_add_ (W) and a q outer product (W2).
    # dC_det is a tiny [BLOCK_N] reduction accumulated with tl.atomic_add (one scalar).
    # -----------------------------------------------------------------------

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
    )
    @triton.jit
    def _quad_rbf_ce_fwd_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        LOSS_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_w2v,
        stride_w2d,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            q_tile = tl.load(
                q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        m_i = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w2_ptrs = (
            W2_ptr
            + v_init[:, None].to(tl.int64) * stride_w2v
            + d_offs[None, :].to(tl.int64) * stride_w2d
        )
        w_step = BLOCK_V * stride_wv
        w2_step = BLOCK_V * stride_w2v

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                w2_tile = tl.load(w2_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                w2_tile = tl.load(w2_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    w2_tile = tl.load(w2_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    w2_tile = tl.load(
                        w2_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )

            if USE_IEEE:
                logits = tl.dot(h_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(h_tile, tl.trans(w_tile), out_dtype=tl.float32)
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
            logits = logits + c_det_v * quad_logits

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]

            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            logits_2 = logits * LOG2E
            m_block = tl.max(logits_2, axis=1)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp2(m_i - m_new))
            p = tl.exp2(logits_2 - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            w_ptrs += w_step
            w2_ptrs += w2_step

        # Target logit: <h, w_t> + b_t + c_det * <q, w2_t>
        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w2t_ptrs = (
            W2_ptr
            + safe_t[:, None] * stride_w2v
            + d_offs[None, :].to(tl.int64) * stride_w2d
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            w2_target = tl.load(w2t_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            w2_target = tl.load(w2t_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        target_logit = tl.sum(h_tile.to(tl.float32) * w_target.to(tl.float32), axis=1)
        target_logit += c_det_v * tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
        if HAS_BIAS:
            b_target = tl.load(B_ptr + safe_t, mask=valid, other=0.0).to(tl.float32)
            target_logit = target_logit + b_target

        lse_2 = m_i + tl.log2(l_i)
        lse = lse_2 * LN2
        loss_i = tl.where(valid, lse - target_logit + z_loss_weight * (lse * lse), 0.0)
        lse_2_store = tl.where(valid, lse_2, float("inf"))
        tl.store(LSE2_ptr + n_offs, lse_2_store, mask=n_mask)
        tl.store(LOSS_ptr + n_offs, loss_i, mask=n_mask)

    @triton.autotune(
        configs=_FWD_DX_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_fwd_dx_configs},
        reset_to_zero=["DC_ptr"],
    )
    @triton.jit
    def _quad_rbf_ce_dx_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2_ptr,
        B_ptr,
        T_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DH_ptr,
        DQ_ptr,
        DC_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_w2v,
        stride_w2d,
        stride_dhn,
        stride_dhd,
        stride_dqn,
        stride_dqd,
        ignore_index,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DQ: tl.constexpr,
        NEEDS_DC: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, D_PAD)
        n_mask = n_offs < N
        d_mask = d_offs < D

        scale = tl.load(SCALE_ptr)

        h_ptrs = (
            H_ptr
            + n_offs[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_offs[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        if EVEN_D:
            h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
            q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            h_tile = tl.load(
                h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            q_tile = tl.load(
                q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )

        lse_2 = tl.load(LSE2_ptr + n_offs, mask=n_mask, other=float("inf"))

        dh_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_N, D_PAD], dtype=tl.float32)
        dc_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        v_init = tl.arange(0, BLOCK_V)
        w_ptrs = (
            W_ptr
            + v_init[:, None].to(tl.int64) * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w2_ptrs = (
            W2_ptr
            + v_init[:, None].to(tl.int64) * stride_w2v
            + d_offs[None, :].to(tl.int64) * stride_w2d
        )
        w_step = BLOCK_V * stride_wv
        w2_step = BLOCK_V * stride_w2v

        for v_start in range(0, V, BLOCK_V):
            if EVEN_V and EVEN_D:
                w_tile = tl.load(w_ptrs, eviction_policy="evict_last")
                w2_tile = tl.load(w2_ptrs, eviction_policy="evict_last")
            elif EVEN_V:
                w_tile = tl.load(w_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                w2_tile = tl.load(w2_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                v_mask = (v_start + v_init) < V
                if EVEN_D:
                    w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                    w2_tile = tl.load(w2_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    w_tile = tl.load(
                        w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    w2_tile = tl.load(
                        w2_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )

            if USE_IEEE:
                logits = tl.dot(h_tile, tl.trans(w_tile), input_precision="ieee", out_dtype=tl.float32)
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(h_tile, tl.trans(w_tile), out_dtype=tl.float32)
                quad_logits = tl.dot(q_tile, tl.trans(w2_tile), out_dtype=tl.float32)
            logits = logits + c_det_v * quad_logits

            if HAS_BIAS:
                if EVEN_V:
                    b_tile = tl.load(B_ptr + v_start + v_init, eviction_policy="evict_last").to(tl.float32)
                else:
                    v_mask = (v_start + v_init) < V
                    b_tile = tl.load(
                        B_ptr + v_start + v_init, mask=v_mask, other=0.0, eviction_policy="evict_last"
                    ).to(tl.float32)
                logits = logits + b_tile[None, :]
            if not EVEN_V:
                v_mask = (v_start + v_init) < V
                logits = tl.where(v_mask[None, :], logits, float("-inf"))

            probs = tl.exp2(logits * LOG2E - lse_2[:, None])
            if PROB_SCALE != 1.0:
                probs_cast = (probs * PROB_SCALE).to(h_tile.dtype)
            else:
                probs_cast = probs.to(h_tile.dtype)

            if NEEDS_DH:
                if USE_IEEE:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dh_acc = tl.dot(probs_cast, w_tile, acc=dh_acc, out_dtype=tl.float32)
            if NEEDS_DQ or NEEDS_DC:
                if USE_IEEE:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dq_acc = tl.dot(probs_cast, w2_tile, acc=dq_acc, out_dtype=tl.float32)
            w_ptrs += w_step
            w2_ptrs += w2_step

        t_tile = tl.load(T_ptr + n_offs, mask=n_mask, other=ignore_index)
        valid = n_mask & (t_tile != ignore_index) & (t_tile >= 0) & (t_tile < V)
        safe_t = tl.where(valid, t_tile, 0).to(tl.int64)
        wt_ptrs = (
            W_ptr
            + safe_t[:, None] * stride_wv
            + d_offs[None, :].to(tl.int64) * stride_wd
        )
        w2t_ptrs = (
            W2_ptr
            + safe_t[:, None] * stride_w2v
            + d_offs[None, :].to(tl.int64) * stride_w2d
        )
        if EVEN_D:
            w_target = tl.load(wt_ptrs, mask=valid[:, None], other=0.0)
            w2_target = tl.load(w2t_ptrs, mask=valid[:, None], other=0.0)
        else:
            w_target = tl.load(wt_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            w2_target = tl.load(w2t_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)

        z_factor = tl.where(valid, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
        inv_prob_scale = 1.0 / PROB_SCALE

        if NEEDS_DH:
            dh_raw = dh_acc * inv_prob_scale * z_factor[:, None] - w_target.to(tl.float32)
            dh_out = tl.where(valid[:, None], dh_raw * scale, 0.0)
            dh_ptrs = (
                DH_ptr
                + n_offs[:, None].to(tl.int64) * stride_dhn
                + d_offs[None, :].to(tl.int64) * stride_dhd
            )
            if EVEN_D:
                tl.store(dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dh_ptrs, dh_out.to(DH_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                )
        if NEEDS_DQ:
            dq_raw = c_det_v * (dq_acc * inv_prob_scale * z_factor[:, None]) - c_det_v * w2_target.to(tl.float32)
            dq_out = tl.where(valid[:, None], dq_raw * scale, 0.0)
            dq_ptrs = (
                DQ_ptr
                + n_offs[:, None].to(tl.int64) * stride_dqn
                + d_offs[None, :].to(tl.int64) * stride_dqd
            )
            if EVEN_D:
                tl.store(dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None])
            else:
                tl.store(
                    dq_ptrs, dq_out.to(DQ_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :]
                )
        if NEEDS_DC:
            # dL/dc_det per token = <dL/dz_n, quad_logit_n> where
            # quad_logit_n,v = <q_n, w2_v>; using probs (pre-onehot) and the target term:
            #   dc_n = scale * ( sum_v g_n,v * <q_n, w2_v> )
            # with g_n,v = probs*z_factor - onehot(t_n) (masked).
            # sum_v probs*z_factor*<q,w2_v> = <q_n, dq_acc * inv_prob_scale * z_factor>
            # and the onehot term contributes -<q_n, w2_{t_n}>.
            dc_dense = tl.sum(q_tile.to(tl.float32) * (dq_acc * inv_prob_scale), axis=1) * z_factor
            dc_target = tl.sum(q_tile.to(tl.float32) * w2_target.to(tl.float32), axis=1)
            dc_n = tl.where(valid, (dc_dense - dc_target) * scale, 0.0)
            tl.atomic_add(DC_ptr, tl.sum(dc_n))

    @triton.autotune(
        configs=_DW_CONFIGS,
        key=["N_BUCKET", "V", "D_PAD"],
        prune_configs_by={"early_config_prune": _prune_dw_configs},
    )
    @triton.jit
    def _quad_rbf_ce_dw_kernel(
        H_ptr,
        Q_ptr,
        W_ptr,
        W2_ptr,
        B_ptr,
        LSE2_ptr,
        SCALE_ptr,
        DW_ptr,
        DW2_ptr,
        DB_ptr,
        N,
        V,
        D,
        c_det,
        stride_hn,
        stride_hd,
        stride_qn,
        stride_qd,
        stride_wv,
        stride_wd,
        stride_w2v,
        stride_w2d,
        stride_dwv,
        stride_dwd,
        stride_dw2v,
        stride_dw2d,
        z_loss_weight,
        N_BUCKET,
        D_PAD: tl.constexpr,
        EVEN_D: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PROB_SCALE: tl.constexpr,
        USE_IEEE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DW2: tl.constexpr,
        NEEDS_DB: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        c_det_v = tl.load(c_det).to(tl.float32)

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
        w2_ptrs = (
            W2_ptr
            + v_offs[:, None].to(tl.int64) * stride_w2v
            + d_offs[None, :].to(tl.int64) * stride_w2d
        )
        if EVEN_D:
            w_tile = tl.load(w_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
            w2_tile = tl.load(w2_ptrs, mask=v_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            w_tile = tl.load(
                w_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
            w2_tile = tl.load(
                w2_ptrs, mask=v_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first"
            )
        if HAS_BIAS:
            b_tile = tl.load(B_ptr + v_offs, mask=v_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )

        dw_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_V, D_PAD], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        n_init = tl.arange(0, BLOCK_N)
        h_ptrs = (
            H_ptr
            + n_init[:, None].to(tl.int64) * stride_hn
            + d_offs[None, :].to(tl.int64) * stride_hd
        )
        q_ptrs = (
            Q_ptr
            + n_init[:, None].to(tl.int64) * stride_qn
            + d_offs[None, :].to(tl.int64) * stride_qd
        )
        h_step = BLOCK_N * stride_hn
        q_step = BLOCK_N * stride_qn
        lse_ptrs = LSE2_ptr + n_init

        for n_start in range(0, N, BLOCK_N):
            if EVEN_N and EVEN_D:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
                h_tile = tl.load(h_ptrs, eviction_policy="evict_last")
                q_tile = tl.load(q_ptrs, eviction_policy="evict_last")
            elif EVEN_N:
                lse_2 = tl.load(lse_ptrs, eviction_policy="evict_last")
                h_tile = tl.load(h_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
                q_tile = tl.load(q_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_last")
            else:
                n_mask = (n_start + n_init) < N
                lse_2 = tl.load(lse_ptrs, mask=n_mask, other=float("inf"), eviction_policy="evict_last")
                if EVEN_D:
                    h_tile = tl.load(h_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                    q_tile = tl.load(q_ptrs, mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    h_tile = tl.load(
                        h_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )
                    q_tile = tl.load(
                        q_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_last"
                    )

            if USE_IEEE:
                logits = tl.dot(w_tile, tl.trans(h_tile), input_precision="ieee", out_dtype=tl.float32)
                quad_logits = tl.dot(w2_tile, tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                logits = tl.dot(w_tile, tl.trans(h_tile), out_dtype=tl.float32)
                quad_logits = tl.dot(w2_tile, tl.trans(q_tile), out_dtype=tl.float32)
            logits = logits + c_det_v * quad_logits
            if HAS_BIAS:
                logits = logits + b_tile[:, None]

            # Ignored and OOB tokens have lse_2 = +inf, so exp2(-inf) == 0.0 automatically.
            probs = tl.exp2(logits * LOG2E - lse_2[None, :])
            if z_loss_weight != 0.0:
                z_factor = tl.where(lse_2 < 1e30, 1.0 + 2.0 * z_loss_weight * (lse_2 * LN2), 0.0)
                probs = probs * z_factor[None, :]
            if NEEDS_DB:
                db_acc += tl.sum(probs, axis=1)
            if PROB_SCALE != 1.0:
                probs_cast = (probs * PROB_SCALE).to(w_tile.dtype)
            else:
                probs_cast = probs.to(w_tile.dtype)
            if NEEDS_DW:
                if USE_IEEE:
                    dw_acc = tl.dot(probs_cast, h_tile, acc=dw_acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    dw_acc = tl.dot(probs_cast, h_tile, acc=dw_acc, out_dtype=tl.float32)
            if NEEDS_DW2:
                if USE_IEEE:
                    dw2_acc = tl.dot(
                        probs_cast, q_tile, acc=dw2_acc, input_precision="ieee", out_dtype=tl.float32
                    )
                else:
                    dw2_acc = tl.dot(probs_cast, q_tile, acc=dw2_acc, out_dtype=tl.float32)
            h_ptrs += h_step
            q_ptrs += q_step
            lse_ptrs += BLOCK_N

        if NEEDS_DW:
            dw_out = (dw_acc * (1.0 / PROB_SCALE)) * scale
            dw_ptrs = (
                DW_ptr
                + v_offs[:, None].to(tl.int64) * stride_dwv
                + d_offs[None, :].to(tl.int64) * stride_dwd
            )
            if EVEN_D:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None])
            else:
                tl.store(dw_ptrs, dw_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DW2:
            dw2_out = (dw2_acc * (1.0 / PROB_SCALE)) * (scale * c_det_v)
            dw2_ptrs = (
                DW2_ptr
                + v_offs[:, None].to(tl.int64) * stride_dw2v
                + d_offs[None, :].to(tl.int64) * stride_dw2d
            )
            if EVEN_D:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None])
            else:
                tl.store(dw2_ptrs, dw2_out, mask=v_mask[:, None] & d_mask[None, :])
        if NEEDS_DB:
            tl.store(DB_ptr + v_offs, db_acc * scale, mask=v_mask)


# ---------------------------------------------------------------------------
# Exact CPU / PyTorch reference implementations mirroring the Triton kernels
# ---------------------------------------------------------------------------


def _tiled_online_fwd_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton base-2 online-LSE forward algorithm."""
    N, _ = x.shape
    V, _ = weight.shape
    device = x.device
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    w_target = w_mm[safe_t]
    target_logit = (x_mm.float() * w_target.float()).sum(dim=-1)
    if b_f is not None:
        target_logit = target_logit + b_f[safe_t]

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        x_tile = x_mm[n0:n1].float()
        m_i = torch.full((n1 - n0,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((n1 - n0,), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            logits = x_tile @ w_tile.t()
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            logits_2 = logits * log2e
            m_block = logits_2.max(dim=-1).values
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_i - m_new))
            p = torch.exp2(logits_2 - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new
        lse_2[n0:n1] = m_i + torch.log2(l_i)

    lse_e = lse_2 * ln2
    loss_per_tok = torch.where(
        valid, lse_e - target_logit + float(z_loss_weight) * (lse_e * lse_e), torch.zeros_like(lse_2)
    )
    lse_2_store = torch.where(valid, lse_2, torch.full_like(lse_2, float("inf")))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2_store, denom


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
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton decomposed zero-atomic backward algorithm."""
    N, D = x.shape
    V, _ = weight.shape
    device = x.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    if N == 0 or V == 0:
        gx = (
            torch.zeros_like(x, memory_format=torch.contiguous_format)
            if needs_dx
            else torch.empty((0,), dtype=x.dtype, device=device)
        )
        gw = (
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device)
        )
        gb = (
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (needs_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return gx, gw, gb

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = x if x.dtype == mm_dtype else x.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    z_w = float(z_loss_weight)

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    scale = grad_output.float() / denom
    z_factor_all = torch.where(
        valid, 1.0 + 2.0 * z_w * (lse_2 * ln2), torch.zeros_like(lse_2)
    )

    if needs_dx:
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        w_target = w_mm[safe_t].float()
        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            x_tile = x_mm[n0:n1].float()
            lse_tile = lse_2[n0:n1]
            dx_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            for v0 in range(0, V, block_v):
                v1 = min(v0 + block_v, V)
                w_tile = w_mm[v0:v1].float()
                logits = x_tile @ w_tile.t()
                if b_f is not None:
                    logits = logits + b_f[v0:v1].unsqueeze(0)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(-1))
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                dx_acc = dx_acc + (probs_cast @ w_tile)
            dx_raw = dx_acc * (1.0 / prob_scale) * z_factor_all[n0:n1].unsqueeze(-1) - w_target[n0:n1]
            dx_out = torch.where(valid[n0:n1].unsqueeze(-1), dx_raw * scale, torch.zeros_like(dx_raw))
            dx[n0:n1] = dx_out.to(x.dtype)
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    want_db = bool(needs_db and bias is not None)
    if needs_dw or want_db:
        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                x_tile = x_mm[n0:n1].float()
                lse_tile = lse_2[n0:n1]
                logits = w_tile @ x_tile.t()
                if b_tile is not None:
                    logits = logits + b_tile.unsqueeze(-1)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(0))
                if z_w != 0.0:
                    probs = probs * z_factor_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + probs.sum(dim=-1)
                if dw_acc is not None:
                    probs_cast = (probs * prob_scale).to(mm_dtype).float()
                    dw_acc = dw_acc + (probs_cast @ x_tile)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * scale
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * scale

        neg_scale = -(scale * valid.to(torch.float32))
        if dw_fp32 is not None:
            dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
            dw = (
                dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
            ).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx, dw, db


def _tiled_dual_online_fwd_impl(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring single-pass dual-exit Triton forward."""
    loss1, lse1, denom = _tiled_online_fwd_impl(
        x1, weight, targets, ignore_index, z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v
    )
    loss2, lse2, _ = _tiled_online_fwd_impl(
        x2, weight, targets, ignore_index, z_loss_weight=z_loss_weight, bias=bias, block_n=block_n, block_v=block_v
    )
    return loss1, loss2, lse1, lse2, denom


def _tiled_dual_online_bwd_impl(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring single-pass dual-exit Triton backward."""
    N, D = x1.shape
    V, _ = weight.shape
    device = x1.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    if N == 0 or V == 0:
        return (
            torch.zeros_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((0,), dtype=x1.dtype, device=device),
            torch.zeros_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((0,), dtype=x2.dtype, device=device),
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (needs_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device),
        )

    dx1, _, _ = _tiled_online_bwd_impl(
        grad_loss1,
        x1,
        weight,
        targets,
        lse1,
        denom,
        ignore_index,
        needs_dx1,
        False,
        z_loss_weight=z_loss_weight,
        bias=bias,
        needs_db=False,
        block_n=block_n,
        block_v=block_v,
    )
    dx2, _, _ = _tiled_online_bwd_impl(
        grad_loss2,
        x2,
        weight,
        targets,
        lse2,
        denom,
        ignore_index,
        needs_dx2,
        False,
        z_loss_weight=z_loss_weight,
        bias=bias,
        needs_db=False,
        block_n=block_n,
        block_v=block_v,
    )

    want_db = bool(needs_db and bias is not None)
    if needs_dw or want_db:
        mm_dtype = _matmul_dtype(x1, weight)
        x1_mm = x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)
        x2_mm = x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        b_f = bias.float() if bias is not None else None
        t_long = targets if targets.dtype == torch.long else targets.long()

        log2e = 1.4426950408889634
        ln2 = 0.6931471805599453
        prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
        z_w = float(z_loss_weight)
        valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
        safe_t = torch.where(valid, t_long, 0)
        zf1_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse1 * ln2), torch.zeros_like(lse1))
        zf2_all = torch.where(valid, 1.0 + 2.0 * z_w * (lse2 * ln2), torch.zeros_like(lse2))

        scale1 = grad_loss1.float() / denom
        scale2 = grad_loss2.float() / denom
        max_s = torch.maximum(scale1.abs(), scale2.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r1 = scale1 / safe_max
        r2 = scale2 / safe_max

        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                x1_t = x1_mm[n0:n1].float()
                x2_t = x2_mm[n0:n1].float()
                logits1 = w_tile @ x1_t.t()
                logits2 = w_tile @ x2_t.t()
                if b_tile is not None:
                    logits1 = logits1 + b_tile.unsqueeze(-1)
                    logits2 = logits2 + b_tile.unsqueeze(-1)
                p1 = torch.exp2(logits1 * log2e - lse1[n0:n1].unsqueeze(0))
                p2 = torch.exp2(logits2 * log2e - lse2[n0:n1].unsqueeze(0))
                if z_w != 0.0:
                    p1 = p1 * zf1_all[n0:n1].unsqueeze(0)
                    p2 = p2 * zf2_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + (p1 * r1 + p2 * r2).sum(dim=-1)
                if dw_acc is not None:
                    p1_c = (p1 * (r1 * prob_scale)).to(mm_dtype).float()
                    p2_c = (p2 * (r2 * prob_scale)).to(mm_dtype).float()
                    dw_acc = dw_acc + (p1_c @ x1_t) + (p2_c @ x2_t)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * safe_max
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * safe_max

        vf = valid.to(torch.float32)
        if dw_fp32 is not None:
            combined_neg = -(scale1 * x1_mm.float() + scale2 * x2_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            dw = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale1 + scale2) * vf))
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx1, dx2, dw, db


# ---------------------------------------------------------------------------
# Single-exit custom_op registration
# ---------------------------------------------------------------------------


@torch.library.custom_op("looped_engram::triton_linear_ce_fwd", mutates_args=())
def _triton_linear_ce_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D x/weight and 1D targets, got {tuple(x.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"Embedding dim mismatch: x.shape[1]={x.shape[1]} vs weight.shape[1]={weight.shape[1]}")
    if targets.shape[0] != x.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs x.shape[0]={x.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = x.device
    same_cuda = (
        x.is_cuda
        and weight.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_online_fwd_impl(
            x, weight, targets, ignore_index, z_loss_weight=float(z_loss_weight), bias=bias
        )

    N, D = x.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = (V % 256) == 0

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss_per_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _linear_ce_fwd_kernel[grid](
        x_mm,
        w_mm,
        b_arg,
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
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2, denom


@_triton_linear_ce_fwd_op.register_fake
def _triton_linear_ce_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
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
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = x.device
    same_cuda = (
        x.is_cuda
        and weight.device == device
        and targets.device == device
        and lse_2.device == device
        and denom.device == device
        and grad_output.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_online_bwd_impl(
            grad_output,
            x,
            weight,
            targets,
            lse_2,
            denom,
            ignore_index,
            needs_dx,
            needs_dw,
            z_loss_weight=float(z_loss_weight),
            bias=bias,
            needs_db=bool(needs_db),
        )

    N, D = x.shape
    V, _ = weight.shape
    b_dtype = bias.dtype if bias is not None else weight.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        gx = (
            torch.zeros_like(x, memory_format=torch.contiguous_format)
            if needs_dx
            else torch.empty((0,), dtype=x.dtype, device=device)
        )
        gw = (
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device)
        )
        gb = (
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return gx, gw, gb

    mm_dtype = _matmul_dtype(x, weight)
    x_mm = (x if x.dtype == mm_dtype else x.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_c = lse_2.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = (V % 256) == 0
    even_n = (N % 256) == 0
    z_w = float(z_loss_weight)

    # Keep scale on GPU as a 1-element fp32 tensor (zero CPU-GPU sync).
    scale_buf = (grad_output.float() / denom).reshape(1).contiguous()

    if needs_dx:
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _linear_ce_dx_kernel[grid_n](
            x_mm,
            w_mm,
            b_arg,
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
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
        )
    else:
        dx = torch.empty((0,), dtype=x.dtype, device=device)

    if needs_dw or want_db:
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw
            else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _linear_ce_dw_kernel[grid_v](
            x_mm,
            w_mm,
            b_arg,
            lse_c,
            scale_buf,
            dw_fp32,
            db_fp32,
            N,
            V,
            D,
            x_mm.stride(0),
            x_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DB=want_db,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        neg_scale = -(scale_buf[0] * valid_mask.to(torch.float32))
        if needs_dw:
            dw_fp32.index_add_(0, safe_t, x_mm.float() * neg_scale.unsqueeze(-1))
            dw = (
                dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)
            ).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx, dw, db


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
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if needs_dx
        else torch.empty((0,), dtype=x.dtype, device=x.device)
    )
    dw = (
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device)
    )
    b_dtype = bias.dtype if bias is not None else weight.dtype
    db = (
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=weight.device)
    )
    return dx, dw, db


def _setup_context(ctx, inputs, output):
    x, weight, targets, ignore_index, z_loss_weight, bias = inputs
    _, lse_2, denom = output
    ctx.save_for_backward(x, weight, targets, lse_2, denom, bias)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _backward(ctx, grad_loss, grad_lse, grad_denom):
    x, weight, targets, lse_2, denom, bias = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 5) and bool(ctx.needs_input_grad[5])
    if grad_loss is None or not (needs_dx or needs_dw or needs_db):
        return (None, None, None, None, None, None)
    dx, dw, db = _triton_linear_ce_bwd_op(
        grad_loss,
        x,
        weight,
        targets,
        lse_2,
        denom,
        ctx.ignore_index,
        needs_dx,
        needs_dw,
        ctx.z_loss_weight,
        bias,
        needs_db,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        None,
        None,
        None,
        db if needs_db else None,
    )


_triton_linear_ce_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def triton_linear_cross_entropy(
    hidden_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton (on CUDA) / tiled online-softmax (on CPU) Linear Cross-Entropy.

    Specialized for small embedding dim D <= 256 (especially D=64/128) and huge vocab V.
    Supports optional `bias` of shape `(V,)` with zero extra HBM passes and optional
    `z_loss_weight` adding `z_loss_weight * lse^2`. Traces cleanly through torch.compile.
    """
    x = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    t = targets.reshape(-1)
    loss, _, _ = _triton_linear_ce_fwd_op(x, weight, t, int(ignore_index), float(z_loss_weight), bias)
    return loss


# ---------------------------------------------------------------------------
# Dual-exit custom_op registration (single-pass over W for two exits)
# ---------------------------------------------------------------------------


@torch.library.custom_op("looped_engram::triton_dual_linear_ce_fwd", mutates_args=())
def _triton_dual_linear_ce_fwd_op(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x1.ndim != 2 or x2.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D x1/x2/weight and 1D targets, got "
            f"{tuple(x1.shape)}, {tuple(x2.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if x1.shape != x2.shape:
        raise ValueError(f"x1.shape {tuple(x1.shape)} != x2.shape {tuple(x2.shape)}")
    if x1.shape[1] != weight.shape[1]:
        raise ValueError(f"Embedding dim mismatch: x1.shape[1]={x1.shape[1]} vs weight.shape[1]={weight.shape[1]}")
    if targets.shape[0] != x1.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs x1.shape[0]={x1.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = x1.device
    same_cuda = (
        x1.is_cuda
        and x2.device == device
        and weight.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_dual_online_fwd_impl(
            x1, x2, weight, targets, ignore_index, z_loss_weight=float(z_loss_weight), bias=bias
        )

    N, D = x1.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        inf_lse = torch.full((N,), float("inf"), dtype=torch.float32, device=device)
        return zero, zero.clone(), inf_lse, inf_lse.clone(), torch.ones((), dtype=torch.float32, device=device)

    mm_dtype = _matmul_dtype(x1, weight)
    x1_mm = (x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)).contiguous()
    x2_mm = (x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = (V % 256) == 0

    lse1 = torch.empty((N,), dtype=torch.float32, device=device)
    lse2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss1_tok = torch.empty((N,), dtype=torch.float32, device=device)
    loss2_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _dual_linear_ce_fwd_kernel[grid](
        x1_mm,
        x2_mm,
        w_mm,
        b_arg,
        t_c,
        lse1,
        lse2,
        loss1_tok,
        loss2_tok,
        N,
        V,
        D,
        x1_mm.stride(0),
        x1_mm.stride(1),
        x2_mm.stride(0),
        x2_mm.stride(1),
        w_mm.stride(0),
        w_mm.stride(1),
        ignore_index,
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss1 = loss1_tok.sum() / denom
    loss2 = loss2_tok.sum() / denom
    return loss1, loss2, lse1, lse2, denom


@_triton_dual_linear_ce_fwd_op.register_fake
def _triton_dual_linear_ce_fwd_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x1.shape[0]
    dev = x1.device
    return (
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((N,), dtype=torch.float32, device=dev),
        torch.empty((), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("looped_engram::triton_dual_linear_ce_bwd", mutates_args=())
def _triton_dual_linear_ce_bwd_op(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = x1.device
    same_cuda = (
        x1.is_cuda
        and x2.device == device
        and weight.device == device
        and targets.device == device
        and lse1.device == device
        and lse2.device == device
        and denom.device == device
        and grad_loss1.device == device
        and grad_loss2.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_dual_online_bwd_impl(
            grad_loss1,
            grad_loss2,
            x1,
            x2,
            weight,
            targets,
            lse1,
            lse2,
            denom,
            ignore_index,
            needs_dx1,
            needs_dx2,
            needs_dw,
            z_loss_weight=float(z_loss_weight),
            bias=bias,
            needs_db=bool(needs_db),
        )

    N, D = x1.shape
    V, _ = weight.shape
    b_dtype = bias.dtype if bias is not None else weight.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        return (
            torch.zeros_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((0,), dtype=x1.dtype, device=device),
            torch.zeros_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((0,), dtype=x2.dtype, device=device),
            torch.zeros_like(weight, memory_format=torch.contiguous_format)
            if needs_dw
            else torch.empty((0,), dtype=weight.dtype, device=device),
            torch.zeros_like(bias, memory_format=torch.contiguous_format)
            if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device),
        )

    mm_dtype = _matmul_dtype(x1, weight)
    x1_mm = (x1 if x1.dtype == mm_dtype else x1.to(mm_dtype)).contiguous()
    x2_mm = (x2 if x2.dtype == mm_dtype else x2.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse1_c = lse1.contiguous()
    lse2_c = lse2.contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = (V % 256) == 0
    even_n = (N % 256) == 0
    z_w = float(z_loss_weight)

    scale1_buf = (grad_loss1.float() / denom).reshape(1).contiguous()
    scale2_buf = (grad_loss2.float() / denom).reshape(1).contiguous()

    if needs_dx1 or needs_dx2:
        dx1_buf = (
            torch.empty_like(x1, memory_format=torch.contiguous_format)
            if needs_dx1
            else torch.empty((1, 1), dtype=x1.dtype, device=device)
        )
        dx2_buf = (
            torch.empty_like(x2, memory_format=torch.contiguous_format)
            if needs_dx2
            else torch.empty((1, 1), dtype=x2.dtype, device=device)
        )
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _dual_linear_ce_dx_kernel[grid_n](
            x1_mm,
            x2_mm,
            w_mm,
            b_arg,
            t_c,
            lse1_c,
            lse2_c,
            scale1_buf,
            scale2_buf,
            dx1_buf,
            dx2_buf,
            N,
            V,
            D,
            x1_mm.stride(0),
            x1_mm.stride(1),
            x2_mm.stride(0),
            x2_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dx1_buf.stride(0),
            dx1_buf.stride(1),
            dx2_buf.stride(0),
            dx2_buf.stride(1),
            ignore_index,
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            COMPUTE_DX1=needs_dx1,
            COMPUTE_DX2=needs_dx2,
            HAS_BIAS=has_bias,
        )
        dx1 = dx1_buf if needs_dx1 else torch.empty((0,), dtype=x1.dtype, device=device)
        dx2 = dx2_buf if needs_dx2 else torch.empty((0,), dtype=x2.dtype, device=device)
    else:
        dx1 = torch.empty((0,), dtype=x1.dtype, device=device)
        dx2 = torch.empty((0,), dtype=x2.dtype, device=device)

    if needs_dw or want_db:
        max_s = torch.maximum(scale1_buf.abs(), scale2_buf.abs())
        safe_max = torch.where(max_s > 0.0, max_s, torch.ones_like(max_s))
        r1_buf = (scale1_buf / safe_max).contiguous()
        r2_buf = (scale2_buf / safe_max).contiguous()
        safe_max = safe_max.contiguous()

        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw
            else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _dual_linear_ce_dw_kernel[grid_v](
            x1_mm,
            x2_mm,
            w_mm,
            b_arg,
            lse1_c,
            lse2_c,
            r1_buf,
            r2_buf,
            safe_max,
            dw_fp32,
            db_fp32,
            N,
            V,
            D,
            x1_mm.stride(0),
            x1_mm.stride(1),
            x2_mm.stride(0),
            x2_mm.stride(1),
            w_mm.stride(0),
            w_mm.stride(1),
            dw_fp32.stride(0),
            dw_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DB=want_db,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        vf = valid_mask.to(torch.float32)
        if needs_dw:
            combined_neg = -(scale1_buf[0] * x1_mm.float() + scale2_buf[0] * x2_mm.float()) * vf.unsqueeze(-1)
            dw_fp32.index_add_(0, safe_t, combined_neg)
            dw = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            dw = torch.empty((0,), dtype=weight.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, -((scale1_buf[0] + scale2_buf[0]) * vf))
            db = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            db = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        dw = torch.empty((0,), dtype=weight.dtype, device=device)
        db = torch.empty((0,), dtype=b_dtype, device=device)

    return dx1, dx2, dw, db


@_triton_dual_linear_ce_bwd_op.register_fake
def _triton_dual_linear_ce_bwd_fake(
    grad_loss1: torch.Tensor,
    grad_loss2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse1: torch.Tensor,
    lse2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dx1: bool,
    needs_dx2: bool,
    needs_dw: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_dtype = bias.dtype if bias is not None else weight.dtype
    return (
        torch.empty_like(x1, memory_format=torch.contiguous_format)
        if needs_dx1
        else torch.empty((0,), dtype=x1.dtype, device=x1.device),
        torch.empty_like(x2, memory_format=torch.contiguous_format)
        if needs_dx2
        else torch.empty((0,), dtype=x2.dtype, device=x2.device),
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if needs_dw
        else torch.empty((0,), dtype=weight.dtype, device=weight.device),
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=weight.device),
    )


def _dual_setup_context(ctx, inputs, output):
    x1, x2, weight, targets, ignore_index, z_loss_weight, bias = inputs
    _, _, lse1, lse2, denom = output
    ctx.save_for_backward(x1, x2, weight, targets, lse1, lse2, denom, bias)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _dual_backward(ctx, grad_loss1, grad_loss2, _g_lse1, _g_lse2, _g_denom):
    x1, x2, weight, targets, lse1, lse2, denom, bias = ctx.saved_tensors
    needs_dx1 = bool(ctx.needs_input_grad[0])
    needs_dx2 = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 6) and bool(ctx.needs_input_grad[6])
    g1 = grad_loss1 if grad_loss1 is not None else torch.zeros((), dtype=torch.float32, device=x1.device)
    g2 = grad_loss2 if grad_loss2 is not None else torch.zeros((), dtype=torch.float32, device=x1.device)
    dx1, dx2, dw, db = _triton_dual_linear_ce_bwd_op(
        g1,
        g2,
        x1,
        x2,
        weight,
        targets,
        lse1,
        lse2,
        denom,
        ctx.ignore_index,
        needs_dx1,
        needs_dx2,
        needs_dw,
        ctx.z_loss_weight,
        bias,
        needs_db,
    )
    return (
        dx1 if needs_dx1 else None,
        dx2 if needs_dx2 else None,
        dw if needs_dw else None,
        None,
        None,
        None,
        db if needs_db else None,
    )


_triton_dual_linear_ce_fwd_op.register_autograd(_dual_backward, setup_context=_dual_setup_context)


def triton_dual_linear_cross_entropy(
    hidden_emb_1: torch.Tensor,
    hidden_emb_2: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass dual-exit fused Linear Cross-Entropy streaming `weight` ONCE.

    Returns (loss_1, loss_2) matching two independent calls to `triton_linear_cross_entropy`,
    while halving W matrix traffic across forward, dX, and dW on CUDA.
    """
    x1 = hidden_emb_1.reshape(-1, hidden_emb_1.shape[-1])
    x2 = hidden_emb_2.reshape(-1, hidden_emb_2.shape[-1])
    t = targets.reshape(-1)
    loss1, loss2, _, _, _ = _triton_dual_linear_ce_fwd_op(
        x1, x2, weight, t, int(ignore_index), float(z_loss_weight), bias
    )
    return loss1, loss2


# ---------------------------------------------------------------------------
# Signed Hermite-2 Quad-RBF fused CE: custom_op registration + autograd wiring
# ---------------------------------------------------------------------------


def _tiled_quad_online_fwd_impl(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference mirroring the Triton quad-RBF base-2 online-LSE forward."""
    N, _ = h.shape
    V, _ = weight.shape
    device = h.device
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
    q_mm = q if q.dtype == mm_dtype else q.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    c_f = float(c_det.float())
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    w_target = w_mm[safe_t]
    w2_target = w2_mm[safe_t]
    target_logit = (h_mm.float() * w_target.float()).sum(dim=-1)
    target_logit = target_logit + c_f * (q_mm.float() * w2_target.float()).sum(dim=-1)
    if b_f is not None:
        target_logit = target_logit + b_f[safe_t]

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    for n0 in range(0, N, block_n):
        n1 = min(n0 + block_n, N)
        h_tile = h_mm[n0:n1].float()
        q_tile = q_mm[n0:n1].float()
        m_i = torch.full((n1 - n0,), float("-inf"), dtype=torch.float32, device=device)
        l_i = torch.zeros((n1 - n0,), dtype=torch.float32, device=device)
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            logits = h_tile @ w_tile.t() + c_f * (q_tile @ w2_tile.t())
            if b_f is not None:
                logits = logits + b_f[v0:v1].unsqueeze(0)
            logits_2 = logits * log2e
            m_block = logits_2.max(dim=-1).values
            m_new = torch.maximum(m_i, m_block)
            alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp2(m_i - m_new))
            p = torch.exp2(logits_2 - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new
        lse_2[n0:n1] = m_i + torch.log2(l_i)

    lse_e = lse_2 * ln2
    loss_per_tok = torch.where(
        valid, lse_e - target_logit + float(z_loss_weight) * (lse_e * lse_e), torch.zeros_like(lse_2)
    )
    lse_2_store = torch.where(valid, lse_2, torch.full_like(lse_2, float("inf")))
    denom = valid.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2_store, denom


@torch.library.custom_op("looped_engram::triton_quad_rbf_ce_fwd", mutates_args=())
def _triton_quad_rbf_ce_fwd_op(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if h.ndim != 2 or q.ndim != 2 or weight.ndim != 2 or weight_h2.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"Expected 2D h/q/weight/weight_h2 and 1D targets, got "
            f"{tuple(h.shape)}, {tuple(q.shape)}, {tuple(weight.shape)}, {tuple(weight_h2.shape)}, {tuple(targets.shape)}"
        )
    if h.shape != q.shape:
        raise ValueError(f"h.shape {tuple(h.shape)} != q.shape {tuple(q.shape)}")
    if h.shape[1] != weight.shape[1] or q.shape[1] != weight_h2.shape[1]:
        raise ValueError("Embedding dim mismatch between h/q and weight/weight_h2")
    if weight.shape != weight_h2.shape:
        raise ValueError(f"weight.shape {tuple(weight.shape)} != weight_h2.shape {tuple(weight_h2.shape)}")
    if targets.shape[0] != h.shape[0]:
        raise ValueError(f"Batch size mismatch: targets.shape[0]={targets.shape[0]} vs h.shape[0]={h.shape[0]}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"Bias shape mismatch: bias.shape={tuple(bias.shape)} vs V={weight.shape[0]}")

    device = h.device
    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and weight_h2.device == device
        and c_det.device == device
        and targets.device == device
        and (bias is None or bias.device == device)
    )
    if (not has_triton_ce()) or (not same_cuda):
        return _tiled_quad_online_fwd_impl(
            h, q, weight, weight_h2, c_det, targets, ignore_index,
            z_loss_weight=float(z_loss_weight), bias=bias,
        )

    N, D = h.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return (
            zero,
            torch.full((N,), float("inf"), dtype=torch.float32, device=device),
            torch.ones((), dtype=torch.float32, device=device),
        )

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    w2_mm = (weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    even_d = D == d_pad
    even_v = (V % 256) == 0

    lse_2 = torch.empty((N,), dtype=torch.float32, device=device)
    loss_per_tok = torch.empty((N,), dtype=torch.float32, device=device)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
    _quad_rbf_ce_fwd_kernel[grid](
        h_mm, q_mm, w_mm, w2_mm, b_arg, t_c, lse_2, loss_per_tok,
        N, V, D,
        c_det_c,
        h_mm.stride(0), h_mm.stride(1),
        q_mm.stride(0), q_mm.stride(1),
        w_mm.stride(0), w_mm.stride(1),
        w2_mm.stride(0), w2_mm.stride(1),
        ignore_index,
        float(z_loss_weight),
        N_BUCKET=n_bucket,
        D_PAD=d_pad,
        EVEN_D=even_d,
        EVEN_V=even_v,
        USE_IEEE=use_ieee,
        HAS_BIAS=has_bias,
    )

    valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
    denom = valid_mask.sum().to(torch.float32).clamp(min=1.0)
    loss = loss_per_tok.sum() / denom
    return loss, lse_2, denom


@_triton_quad_rbf_ce_fwd_op.register_fake
def _triton_quad_rbf_ce_fwd_fake(
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = h.shape[0]
    loss = torch.empty((), dtype=torch.float32, device=h.device)
    lse_2 = torch.empty((N,), dtype=torch.float32, device=h.device)
    denom = torch.empty((), dtype=torch.float32, device=h.device)
    return loss, lse_2, denom


@torch.library.custom_op("looped_engram::triton_quad_rbf_ce_bwd", mutates_args=())
def _triton_quad_rbf_ce_bwd_op(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    same_cuda = (
        h.is_cuda
        and q.device == device
        and weight.device == device
        and weight_h2.device == device
        and targets.device == device
        and lse_2.device == device
        and denom.device == device
        and grad_output.device == device
        and (bias is None or bias.device == device)
    )
    want_db = bool(needs_db and bias is not None)

    if (not has_triton_ce()) or (not same_cuda):
        # CPU / no-triton fallback: defer to the chunked autograd reference by
        # recomputing per-chunk grads with plain PyTorch (same math as
        # _ChunkedQuadRBFCEFunction.backward but driven from saved lse_2).
        return _tiled_quad_online_bwd_impl(
            grad_output, h, q, weight, weight_h2, c_det, targets, lse_2, denom,
            ignore_index, needs_dh, needs_dq, needs_dw, needs_dw2, needs_dc,
            z_loss_weight=float(z_loss_weight), bias=bias, needs_db=want_db,
        )

    N, D = h.shape
    V, _ = weight.shape
    if N == 0 or V == 0:
        g_h = torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_w = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.zeros_like(weight_h2) if needs_dw2 else torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_c = torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        g_b = (
            torch.zeros_like(bias) if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return g_h, g_q, g_w, g_w2, g_c, g_b

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = (h if h.dtype == mm_dtype else h.to(mm_dtype)).contiguous()
    q_mm = (q if q.dtype == mm_dtype else q.to(mm_dtype)).contiguous()
    w_mm = (weight if weight.dtype == mm_dtype else weight.to(mm_dtype)).contiguous()
    w2_mm = (weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)).contiguous()
    has_bias = bias is not None
    b_arg = bias.contiguous() if bias is not None else w_mm
    t_c = (targets if targets.dtype == torch.long else targets.long()).contiguous()
    lse_c = lse_2.contiguous()
    c_det_c = c_det.float().contiguous()

    d_pad = max(16, _next_pow2(D))
    n_bucket = _next_pow2(N)
    use_ieee = mm_dtype == torch.float32
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    even_d = D == d_pad
    even_v = (V % 256) == 0
    even_n = (N % 256) == 0
    z_w = float(z_loss_weight)

    scale_buf = (grad_output.float() / denom).reshape(1).contiguous()

    need_dx_like = needs_dh or needs_dq or needs_dc
    if need_dx_like:
        dh = torch.empty_like(h, memory_format=torch.contiguous_format) if needs_dh else h_mm
        dq = torch.empty_like(q, memory_format=torch.contiguous_format) if needs_dq else q_mm
        dc_buf = torch.zeros((), dtype=torch.float32, device=device) if needs_dc else torch.zeros((1,), dtype=torch.float32, device=device)
        grid_n = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _quad_rbf_ce_dx_kernel[grid_n](
            h_mm, q_mm, w_mm, w2_mm, b_arg, t_c, lse_c, scale_buf,
            dh, dq, dc_buf,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            w2_mm.stride(0), w2_mm.stride(1),
            dh.stride(0), dh.stride(1),
            dq.stride(0), dq.stride(1),
            ignore_index,
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_V=even_v,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DH=needs_dh,
            NEEDS_DQ=needs_dq,
            NEEDS_DC=needs_dc,
        )
        g_h = dh if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = dq if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_c = (
            dc_buf.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        dw_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        dw2_fp32 = (
            torch.empty((V, D), dtype=torch.float32, device=device)
            if needs_dw2 else torch.empty((1, 1), dtype=torch.float32, device=device)
        )
        db_fp32 = (
            torch.empty((V,), dtype=torch.float32, device=device)
            if want_db else torch.empty((1,), dtype=torch.float32, device=device)
        )
        grid_v = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]),)
        _quad_rbf_ce_dw_kernel[grid_v](
            h_mm, q_mm, w_mm, w2_mm, b_arg, lse_c, scale_buf,
            dw_fp32, dw2_fp32, db_fp32,
            N, V, D,
            c_det_c,
            h_mm.stride(0), h_mm.stride(1),
            q_mm.stride(0), q_mm.stride(1),
            w_mm.stride(0), w_mm.stride(1),
            w2_mm.stride(0), w2_mm.stride(1),
            dw_fp32.stride(0), dw_fp32.stride(1),
            dw2_fp32.stride(0), dw2_fp32.stride(1),
            z_w,
            N_BUCKET=n_bucket,
            D_PAD=d_pad,
            EVEN_D=even_d,
            EVEN_N=even_n,
            PROB_SCALE=prob_scale,
            USE_IEEE=use_ieee,
            HAS_BIAS=has_bias,
            NEEDS_DW=needs_dw,
            NEEDS_DW2=needs_dw2,
            NEEDS_DB=want_db,
        )
        valid_mask = (t_c != ignore_index) & (t_c >= 0) & (t_c < V)
        safe_t = torch.where(valid_mask, t_c, 0)
        neg_scale = -(scale_buf[0] * valid_mask.to(torch.float32))
        if needs_dw:
            dw_fp32.index_add_(0, safe_t, h_mm.float() * neg_scale.unsqueeze(-1))
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if needs_dw2:
            c_f = float(c_det.float())
            dw2_fp32.index_add_(0, safe_t, q_mm.float() * (neg_scale * c_f).unsqueeze(-1))
            g_w2 = (
                dw2_fp32 if weight_h2.dtype == torch.float32 else dw2_fp32.to(weight_h2.dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        if want_db and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


@_triton_quad_rbf_ce_bwd_op.register_fake
def _triton_quad_rbf_ce_bwd_fake(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_h = torch.empty_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=h.device)
    g_q = torch.empty_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=h.device)
    g_w = torch.empty_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=h.device)
    g_w2 = (
        torch.empty_like(weight_h2) if needs_dw2
        else torch.empty((0,), dtype=weight_h2.dtype, device=h.device)
    )
    g_c = torch.empty_like(c_det) if needs_dc else torch.empty((0,), dtype=c_det.dtype, device=h.device)
    b_dtype = bias.dtype if bias is not None else weight.dtype
    g_b = (
        torch.empty_like(bias) if (needs_db and bias is not None)
        else torch.empty((0,), dtype=b_dtype, device=h.device)
    )
    return g_h, g_q, g_w, g_w2, g_c, g_b


def _tiled_quad_online_bwd_impl(
    grad_output: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    weight_h2: torch.Tensor,
    c_det: torch.Tensor,
    targets: torch.Tensor,
    lse_2: torch.Tensor,
    denom: torch.Tensor,
    ignore_index: int,
    needs_dh: bool,
    needs_dq: bool,
    needs_dw: bool,
    needs_dw2: bool,
    needs_dc: bool,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
    needs_db: bool = False,
    block_n: int = 64,
    block_v: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/PyTorch reference for the quad-RBF backward (mirrors the Triton algorithm)."""
    N, D = h.shape
    V, _ = weight.shape
    device = h.device
    b_dtype = bias.dtype if bias is not None else weight.dtype
    c_dtype = c_det.dtype
    want_db = bool(needs_db and bias is not None)
    if N == 0 or V == 0:
        g_h = torch.zeros_like(h) if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.zeros_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_w = torch.zeros_like(weight) if needs_dw else torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = (
            torch.zeros_like(weight_h2) if needs_dw2
            else torch.empty((0,), dtype=weight_h2.dtype, device=device)
        )
        g_c = torch.zeros_like(c_det) if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        g_b = (
            torch.zeros_like(bias) if (want_db and bias is not None)
            else torch.empty((0,), dtype=b_dtype, device=device)
        )
        return g_h, g_q, g_w, g_w2, g_c, g_b

    mm_dtype = _matmul_dtype(h, weight)
    h_mm = h if h.dtype == mm_dtype else h.to(mm_dtype)
    q_mm = q if q.dtype == mm_dtype else q.to(mm_dtype)
    w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
    w2_mm = weight_h2 if weight_h2.dtype == mm_dtype else weight_h2.to(mm_dtype)
    b_f = bias.float() if bias is not None else None
    c_f = float(c_det.float())
    t_long = targets if targets.dtype == torch.long else targets.long()

    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    prob_scale = 256.0 if mm_dtype == torch.float16 else 1.0
    z_w = float(z_loss_weight)

    valid = (t_long != ignore_index) & (t_long >= 0) & (t_long < V)
    safe_t = torch.where(valid, t_long, 0)
    scale = grad_output.float() / denom
    z_factor_all = torch.where(
        valid, 1.0 + 2.0 * z_w * (lse_2 * ln2), torch.zeros_like(lse_2)
    )

    need_dx_like = needs_dh or needs_dq or needs_dc
    if need_dx_like:
        g_h = torch.empty_like(h, memory_format=torch.contiguous_format) if needs_dh else None
        g_q = torch.empty_like(q, memory_format=torch.contiguous_format) if needs_dq else None
        dc_acc = torch.zeros((), dtype=torch.float32, device=device) if needs_dc else None
        w_target_all = w_mm[safe_t].float()
        w2_target_all = w2_mm[safe_t].float()
        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            h_tile = h_mm[n0:n1].float()
            q_tile = q_mm[n0:n1].float()
            lse_tile = lse_2[n0:n1]
            dh_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            dq_acc = torch.zeros((n1 - n0, D), dtype=torch.float32, device=device)
            for v0 in range(0, V, block_v):
                v1 = min(v0 + block_v, V)
                w_tile = w_mm[v0:v1].float()
                w2_tile = w2_mm[v0:v1].float()
                logits = h_tile @ w_tile.t() + c_f * (q_tile @ w2_tile.t())
                if b_f is not None:
                    logits = logits + b_f[v0:v1].unsqueeze(0)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(-1))
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                dh_acc = dh_acc + (probs_cast @ w_tile)
                dq_acc = dq_acc + (probs_cast @ w2_tile)
            zf = z_factor_all[n0:n1].unsqueeze(-1)
            if needs_dh:
                dh_raw = dh_acc * (1.0 / prob_scale) * zf - w_target_all[n0:n1]
                dh_out = torch.where(valid[n0:n1].unsqueeze(-1), dh_raw * scale, torch.zeros_like(dh_raw))
                g_h[n0:n1] = dh_out.to(h.dtype)
            if needs_dq:
                dq_raw = c_f * (dq_acc * (1.0 / prob_scale) * zf - w2_target_all[n0:n1])
                dq_out = torch.where(valid[n0:n1].unsqueeze(-1), dq_raw * scale, torch.zeros_like(dq_raw))
                g_q[n0:n1] = dq_out.to(q.dtype)
            if needs_dc:
                dc_dense = ((dq_acc * (1.0 / prob_scale)) * q_tile).sum(dim=-1) * z_factor_all[n0:n1]
                dc_target = (q_tile * w2_target_all[n0:n1]).sum(dim=-1)
                dc_n = torch.where(valid[n0:n1], (dc_dense - dc_target) * scale, torch.zeros_like(dc_dense))
                dc_acc = dc_acc + dc_n.sum()
        g_h = g_h if needs_dh else torch.empty((0,), dtype=h.dtype, device=device)
        g_q = g_q if needs_dq else torch.empty((0,), dtype=q.dtype, device=device)
        g_c = (
            dc_acc.to(c_dtype).reshape(c_det.shape).contiguous()
            if needs_dc else torch.empty((0,), dtype=c_dtype, device=device)
        )
    else:
        g_h = torch.empty((0,), dtype=h.dtype, device=device)
        g_q = torch.empty((0,), dtype=q.dtype, device=device)
        g_c = torch.empty((0,), dtype=c_dtype, device=device)

    if needs_dw or needs_dw2 or want_db:
        dw_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw else None
        dw2_fp32 = torch.empty((V, D), dtype=torch.float32, device=device) if needs_dw2 else None
        db_fp32 = torch.empty((V,), dtype=torch.float32, device=device) if want_db else None
        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            w_tile = w_mm[v0:v1].float()
            w2_tile = w2_mm[v0:v1].float()
            b_tile = b_f[v0:v1] if b_f is not None else None
            dw_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw else None
            dw2_acc = torch.zeros((v1 - v0, D), dtype=torch.float32, device=device) if needs_dw2 else None
            db_acc = torch.zeros((v1 - v0,), dtype=torch.float32, device=device) if want_db else None
            for n0 in range(0, N, block_n):
                n1 = min(n0 + block_n, N)
                h_tile = h_mm[n0:n1].float()
                q_tile = q_mm[n0:n1].float()
                lse_tile = lse_2[n0:n1]
                logits = w_tile @ h_tile.t() + c_f * (w2_tile @ q_tile.t())
                if b_tile is not None:
                    logits = logits + b_tile.unsqueeze(-1)
                probs = torch.exp2(logits * log2e - lse_tile.unsqueeze(0))
                if z_w != 0.0:
                    probs = probs * z_factor_all[n0:n1].unsqueeze(0)
                if db_acc is not None:
                    db_acc = db_acc + probs.sum(dim=-1)
                probs_cast = (probs * prob_scale).to(mm_dtype).float()
                if dw_acc is not None:
                    dw_acc = dw_acc + (probs_cast @ h_tile)
                if dw2_acc is not None:
                    dw2_acc = dw2_acc + (probs_cast @ q_tile)
            if dw_fp32 is not None and dw_acc is not None:
                dw_fp32[v0:v1] = (dw_acc * (1.0 / prob_scale)) * scale
            if dw2_fp32 is not None and dw2_acc is not None:
                dw2_fp32[v0:v1] = (dw2_acc * (1.0 / prob_scale)) * (scale * c_f)
            if db_fp32 is not None and db_acc is not None:
                db_fp32[v0:v1] = db_acc * scale

        neg_scale = -(scale * valid.to(torch.float32))
        if dw_fp32 is not None:
            dw_fp32.index_add_(0, safe_t, h_mm.float() * neg_scale.unsqueeze(-1))
            g_w = (dw_fp32 if weight.dtype == torch.float32 else dw_fp32.to(weight.dtype)).contiguous()
        else:
            g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        if dw2_fp32 is not None:
            dw2_fp32.index_add_(0, safe_t, q_mm.float() * (neg_scale * c_f).unsqueeze(-1))
            g_w2 = (
                dw2_fp32 if weight_h2.dtype == torch.float32 else dw2_fp32.to(weight_h2.dtype)
            ).contiguous()
        else:
            g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        if db_fp32 is not None and bias is not None:
            db_fp32.index_add_(0, safe_t, neg_scale)
            g_b = (db_fp32 if bias.dtype == torch.float32 else db_fp32.to(bias.dtype)).contiguous()
        else:
            g_b = torch.empty((0,), dtype=b_dtype, device=device)
    else:
        g_w = torch.empty((0,), dtype=weight.dtype, device=device)
        g_w2 = torch.empty((0,), dtype=weight_h2.dtype, device=device)
        g_b = torch.empty((0,), dtype=b_dtype, device=device)

    return g_h, g_q, g_w, g_w2, g_c, g_b


def _quad_setup_context(ctx, inputs, output):
    h, q, weight, weight_h2, c_det, targets, ignore_index, z_loss_weight, bias = inputs
    _, lse_2, denom = output
    ctx.save_for_backward(h, q, weight, weight_h2, c_det, targets, lse_2, denom, bias)
    ctx.ignore_index = ignore_index
    ctx.z_loss_weight = float(z_loss_weight)


def _quad_backward(ctx, grad_loss, grad_lse, grad_denom):
    h, q, weight, weight_h2, c_det, targets, lse_2, denom, bias = ctx.saved_tensors
    needs_dh = bool(ctx.needs_input_grad[0])
    needs_dq = bool(ctx.needs_input_grad[1])
    needs_dw = bool(ctx.needs_input_grad[2])
    needs_dw2 = bool(ctx.needs_input_grad[3])
    needs_dc = bool(ctx.needs_input_grad[4])
    needs_db = (bias is not None) and (len(ctx.needs_input_grad) > 8) and bool(ctx.needs_input_grad[8])
    if grad_loss is None or not (needs_dh or needs_dq or needs_dw or needs_dw2 or needs_dc or needs_db):
        return (None, None, None, None, None, None, None, None, None)
    # weight_h2 is always f(weight) = w^2 - mean(w^2) in this codebase, so dL/dw must
    # include the chain-rule term through w2. Force the bwd op to compute g_w2 even
    # when weight_h2 was passed detached, then fold it into g_w and discard it.
    h2_from_weight = bool(getattr(ctx, "h2_from_weight", True))
    need_w2_for_chain = h2_from_weight and needs_dw and not needs_dw2
    g_h, g_q, g_w, g_w2, g_c, g_b = _triton_quad_rbf_ce_bwd_op(
        grad_loss, h, q, weight, weight_h2, c_det, targets, lse_2, denom,
        ctx.ignore_index,
        needs_dh, needs_dq, needs_dw, (needs_dw2 or need_w2_for_chain), needs_dc,
        ctx.z_loss_weight, bias, needs_db,
    )
    if need_w2_for_chain and g_w is not None and g_w2 is not None:
        w_f = weight.float()
        V = weight.shape[0]
        g_w2_f = g_w2.float()
        colsum = g_w2_f.sum(dim=0, keepdim=True)
        g_w = (g_w.float() + 2.0 * w_f * g_w2_f - (2.0 / V) * w_f * colsum).to(weight.dtype)
        g_w2 = None
    return (
        g_h if needs_dh else None,
        g_q if needs_dq else None,
        g_w if needs_dw else None,
        g_w2 if needs_dw2 else None,
        g_c if needs_dc else None,
        None,
        None,
        None,
        g_b if needs_db else None,
    )


_triton_quad_rbf_ce_fwd_op.register_autograd(_quad_backward, setup_context=_quad_setup_context)


def triton_quad_rbf_cross_entropy(
    hidden_emb: torch.Tensor,
    quad_emb: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight_h2: Optional[torch.Tensor] = None,
    c_det: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton (CUDA) / tiled online-softmax (CPU) Signed Hermite-2 Quad-RBF + CE.

    Computes `CE(h @ W^T + b + c_det * (q @ W2^T), targets)` with
    `W2 = W^2 - mean_dim0(W^2)`, never materializing [N, V] logits in HBM.
    Streams W and W2 once per forward/dX/dW pass. Registered as torch.library.custom_op
    so it traces cleanly through torch.compile. Falls back to the exact tiled PyTorch
    reference on CPU or when Triton is unavailable.
    """
    h = hidden_emb.reshape(-1, hidden_emb.shape[-1])
    q = quad_emb.reshape(-1, quad_emb.shape[-1])
    t = targets.reshape(-1)
    if weight_h2 is None:
        w_f = weight.float()
        w_sq = w_f * w_f
        weight_h2 = (w_sq - w_sq.mean(dim=0, keepdim=True)).to(dtype=q.dtype)
    if c_det is None:
        c_det = torch.zeros((), dtype=torch.float32, device=h.device) + 0.05
    elif not isinstance(c_det, torch.Tensor):
        c_det = torch.tensor(float(c_det), dtype=torch.float32, device=h.device)
    loss, _, _ = _triton_quad_rbf_ce_fwd_op(
        h, q, weight, weight_h2, c_det, t, int(ignore_index), float(z_loss_weight), bias
    )
    return loss
