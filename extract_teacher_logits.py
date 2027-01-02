#!/usr/bin/env python3
"""Ultra-fast zero-HTTP, zero-JSON, GPU-native offline teacher top-K logit extractor.

Primary path (`--backend vllm-hook`):
  - Runs vLLM v1 (`0.36+`) in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) so there is
    zero HTTP, zero JSON serialization, zero ZMQ IPC, and zero Python logprob dicts.
  - Hooks `model.forward` to capture final hidden states during prefill (`max_tokens=1`,
    `prompt_logprobs=None`), slices even tokens when `--stride 2` (halving `lm_head` FLOPs),
    and executes chunked `model.compute_logits` + `torch.topk(k=8)` + `logsumexp` directly
    on GPU without ever materializing full `[B*T, 248320]` logits.
  - Streams completed shards to `AsyncLogitShardWriter` (background zstd compression +
    atomic `.tmp -> .zst` rename) with `--resume` and optional `--upload-cmd` hook.

Fallback paths:
  - `--backend hf`: direct PyTorch/HuggingFace model using the same `chunked_lm_head_topk`
    kernel (also used for CPU tests).
  - `--backend vllm-logprobs`: in-process `vllm.LLM` with `prompt_logprobs=K` (zero HTTP/JSON,
    fallback if a future vLLM internal API changes `model.forward` hook behavior).
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import inspect
import json
import math
import os
import queue
import shlex
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from data import _is_val_stem
from logit_shards import (
    DEFAULT_TOP_K,
    DEFAULT_VOCAB_SIZE,
    AsyncLogitShardWriter,
    _zstd_decompress_bytes,
    logit_positions_per_seq,
    read_logit_shard_header,
)

DEFAULT_NVFP4_MODEL = "nvidia/Qwen4-35B-A3B-NVFP4"
DEFAULT_FP8_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_TOKENIZER_WORKAROUND = "Qwen/Qwen3.6-35B-A3B-FP8"
LM_HEAD_CHUNK_MIN = 256
LM_HEAD_CHUNK_MAX = 4096
LM_HEAD_CHUNK_CHOICES = (256, 512, 1024, 2048, 4096)
SAFE_MAX_SEQS_PER_SHARD_K32 = 12288


def _resolve_extraction_ram_limits(
    *,
    top_k: int,
    stride: int,
    seq_len: int,
    max_seqs_per_shard: int = 0,
    max_pending: int = 2,
) -> tuple[int, int, Optional[str]]:
    """Enforce safe host RAM limits for high-width stride-1 extraction (P1-07).

    At K>=32, stride=1, each raw token takes ~198-200 B (50M-tok shard = 10 GB raw,
    100M-tok shard = 20 GB raw -> 60 GB peak with max_pending=2). When K>=32 and
    stride==1 and no cap <= 12288 seqs is configured, emit a warning and clamp
    `max_pending` to 1 to avoid 3x host-RAM OOM on 51-64 GB G4 hosts.
    """
    eff_max_seqs = max(0, int(max_seqs_per_shard))
    eff_max_pending = max(1, int(max_pending))
    warn_msg: Optional[str] = None
    if int(top_k) >= 32 and int(stride) == 1:
        if eff_max_seqs == 0 or eff_max_seqs > SAFE_MAX_SEQS_PER_SHARD_K32:
            if eff_max_pending > 1:
                eff_max_pending = 1
            est_gb_25m = (SAFE_MAX_SEQS_PER_SHARD_K32 * int(seq_len) * (4 + int(top_k) * 6 + 4)) / 1e9
            warn_msg = (
                f"High-RAM extraction config (top_k={top_k}, stride={stride}, "
                f"max_seqs_per_shard={eff_max_seqs or 'unlimited'} > {SAFE_MAX_SEQS_PER_SHARD_K32}): "
                f"clamping max_pending -> 1 to prevent host RAM OOM. Pass "
                f"--max-seqs-per-shard {SAFE_MAX_SEQS_PER_SHARD_K32} (~{est_gb_25m:.1f} GB/shard) "
                "to enable safe pipelined multi-shard writing."
            )
    return eff_max_seqs, eff_max_pending, warn_msg


def is_nvfp4_model(model: str, quantization: str = "") -> bool:
    """Return True if the model repo or explicit quantization targets NVFP4."""
    q = str(quantization or "").strip().lower()
    if q in ("modelopt_fp4", "nvfp4", "fp4"):
        return True
    m = str(model or "").strip().lower()
    return "nvfp4" in m or "fp4" in m


def infer_quantization_label(model: str, quantization: str = "") -> str:
    """Infer a concise human-readable quantization label for manifest.json."""
    q = str(quantization or "").strip()
    if q:
        ql = q.lower()
        if "fp4" in ql:
            return "NVFP4"
        if "fp8" in ql:
            return "FP8"
        return q
    m = str(model or "").strip().lower()
    if "nvfp4" in m or "fp4" in m:
        return "NVFP4"
    if "fp8" in m:
        return "FP8"
    if "int8" in m or "w8a8" in m:
        return "INT8"
    if "awq" in m or "gptq" in m or "int4" in m:
        return "INT4"
    return "BF16"


def auto_lm_head_chunk_size(
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    *,
    dtype: torch.dtype = torch.bfloat16,
    free_vram_bytes: Optional[int] = None,
) -> int:
    """Pick an HBM/L2-friendly `lm_head` token chunk size for large vocabularies (e.g. 248k).

    Targets ~1-2 GiB per `[chunk, V]` logit slab so large prefill batches (`bs=64..256`,
    `seq=1024..2048`) never OOM while maximizing Tensor Core GEMM utilization.
    """
    v = max(1, int(vocab_size))
    elem_bytes = 4 if dtype == torch.float32 else 2
    if free_vram_bytes is None and torch.cuda.is_available():
        try:
            free_vram_bytes, _ = torch.cuda.mem_get_info()
        except Exception:
            free_vram_bytes = None
    # On 96 GiB G4 (or >= 48 GiB free VRAM) with bf16/fp16, target 2 GiB slab (~4096 tokens @ 248k).
    if free_vram_bytes is not None and free_vram_bytes >= 40 * (1024 ** 3):
        target_bytes = 2 * (1024 ** 3)
    else:
        target_bytes = 1 * (1024 ** 3)
    raw_chunk = max(256, target_bytes // (v * elem_bytes))
    # Round down to a multiple of 256, capped cleanly to [256, 4096] for Tensor Core tiling
    # and 2-stream slab double-buffering (2 slabs <= 4 GiB total @ 248k bf16).
    aligned = (raw_chunk // 256) * 256
    return int(max(LM_HEAD_CHUNK_MIN, min(LM_HEAD_CHUNK_MAX, aligned)))


def configure_blackwell_nvfp4_env(
    *,
    in_process: bool = True,
    nvfp4_moe_backend: str = "auto",
    is_nvfp4: bool = False,
) -> dict[str, str]:
    """Apply safe vLLM v1 / Blackwell (sm_120) environment flags without clobbering user overrides."""
    applied: dict[str, str] = {}
    if in_process:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        applied["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        applied["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    backend = str(nvfp4_moe_backend or "auto").strip().lower()
    if is_nvfp4 and backend != "auto":
        if backend == "marlin":
            os.environ["VLLM_USE_FLASHINFER_MOE_FP4"] = "0"
            os.environ["VLLM_MOE_FORCE_MARLIN"] = "1"
            applied["VLLM_USE_FLASHINFER_MOE_FP4"] = "0"
            applied["VLLM_MOE_FORCE_MARLIN"] = "1"
        elif backend == "cutlass":
            os.environ["VLLM_USE_FLASHINFER_MOE_FP4"] = "0"
            os.environ["VLLM_NVFP4_GEMM_BACKEND"] = "cutlass"
            applied["VLLM_USE_FLASHINFER_MOE_FP4"] = "0"
            applied["VLLM_NVFP4_GEMM_BACKEND"] = "cutlass"
        elif backend == "flashinfer":
            os.environ["VLLM_USE_FLASHINFER_MOE_FP4"] = "1"
            os.environ["VLLM_NVFP4_GEMM_BACKEND"] = "flashinfer-cutlass"
            applied["VLLM_USE_FLASHINFER_MOE_FP4"] = "1"
            applied["VLLM_NVFP4_GEMM_BACKEND"] = "flashinfer-cutlass"
        else:
            raise ValueError(
                f"Unsupported nvfp4_moe_backend={nvfp4_moe_backend!r} "
                "(expected one of: auto, cutlass, flashinfer, marlin)"
            )
    return applied


def build_vllm_engine_kwargs(
    model: str,
    *,
    tokenizer: str = "",
    seq_len: int = 2048,
    max_model_len: int = 0,
    max_num_batched_tokens: int = 131072,
    max_num_seqs: int = 0,
    gpu_memory_utilization: float = 0.90,
    enforce_eager: bool = False,
    quantization: str = "",
    dtype: str = "auto",
    kv_cache_dtype: str = "auto",
    language_model_only: bool = True,
    enable_chunked_prefill: bool = False,
    tensor_parallel_size: int = 1,
    trust_remote_code: bool = True,
    max_logprobs: Optional[int] = None,
    disable_log_stats: bool = True,
) -> dict[str, Any]:
    """Build prefill-only vLLM `LLM(...)` kwargs tuned for NVFP4/FP8 on Blackwell (sm_120).

    - Minimal `max_model_len = seq_len + 16` for prefill-only (`max_tokens=1`).
    - `enable_prefix_caching=False` to eliminate prefix hash/cache overhead.
    - `kv_cache_dtype="fp8"` by default for NVFP4 (never `nvfp4` KV cache, which crashes on sm_120).
    - `language_model_only=True` to skip vision encoder weights/VRAM on multimodal Qwen4 models.
    """
    eff_max_model_len = max(int(max_model_len), int(seq_len) + 16)
    eff_max_seqs = (
        int(max_num_seqs)
        if int(max_num_seqs) > 0
        else max(64, int(max_num_batched_tokens) // max(1, int(seq_len)))
    )
    nvfp4 = is_nvfp4_model(model, quantization)

    eff_kv_dtype = str(kv_cache_dtype or "auto").strip()
    if eff_kv_dtype.lower() in ("nvfp4", "fp4"):
        # sm_120 workstation Blackwell lacks trtllm-gen nvfp4 FMHA KV kernels; use fp8 safely.
        eff_kv_dtype = "fp8"
    elif eff_kv_dtype.lower() == "auto" and nvfp4:
        eff_kv_dtype = "fp8"

    llm_kwargs: dict[str, Any] = {
        "model": model,
        "max_model_len": eff_max_model_len,
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "max_num_seqs": eff_max_seqs,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enable_prefix_caching": False,
        "enable_chunked_prefill": bool(enable_chunked_prefill),
        "enforce_eager": bool(enforce_eager),
        "dtype": dtype,
        "tensor_parallel_size": int(tensor_parallel_size),
        "trust_remote_code": bool(trust_remote_code),
    }
    if tokenizer:
        llm_kwargs["tokenizer"] = tokenizer
    if quantization:
        llm_kwargs["quantization"] = quantization
    if eff_kv_dtype and eff_kv_dtype.lower() != "auto":
        llm_kwargs["kv_cache_dtype"] = eff_kv_dtype
    if language_model_only:
        llm_kwargs["language_model_only"] = True
    if disable_log_stats:
        llm_kwargs["disable_log_stats"] = True
    if max_logprobs is not None:
        llm_kwargs["max_logprobs"] = int(max_logprobs)
    return llm_kwargs


def filter_supported_vllm_kwargs(
    llm_kwargs: dict[str, Any],
    *callables: Any,
) -> dict[str, Any]:
    """Filter optional vLLM kwargs against installed `EngineArgs` / `LLM` signatures for safe fallback."""
    optional_keys = {"language_model_only", "disable_log_stats", "kv_cache_dtype", "enable_chunked_prefill"}
    supported: set[str] = set()
    has_var_kw = False
    for obj in callables:
        if obj is None:
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        for name, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
            else:
                supported.add(name)
    if not supported:
        return dict(llm_kwargs)
    # If only LLM.__init__ was passed and it uses **kwargs, we need EngineArgs to know supported keys.
    if has_var_kw and len(callables) == 1:
        return dict(llm_kwargs)
    out: dict[str, Any] = {}
    for k, v in llm_kwargs.items():
        if k in optional_keys and k not in supported:
            continue
        out[k] = v
    return out


try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON_LSE = True
except Exception:
    _triton = None
    _tl = None
    _HAS_TRITON_LSE = False


if _HAS_TRITON_LSE:

    @_triton.jit
    def _triton_shifted_sum_exp_kernel(
        LOGITS_ptr,
        SAFE_MAX_ptr,
        OUT_ptr,
        N,
        V,
        stride_n,
        stride_v,
        inv_t,
        BLOCK_V: _tl.constexpr,
    ):
        row = _tl.program_id(0).to(_tl.int64)
        if row >= N:
            return
        m = _tl.load(SAFE_MAX_ptr + row).to(_tl.float32)
        acc = _tl.zeros([], dtype=_tl.float32)
        base = LOGITS_ptr + row * stride_n
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + _tl.arange(0, BLOCK_V)
            mask = offs < V
            x = _tl.load(base + offs * stride_v, mask=mask, other=-float("inf")).to(_tl.float32)
            val = x * inv_t - m
            acc += _tl.sum(_tl.where(mask, _tl.exp(val), 0.0), axis=0)
        _tl.store(OUT_ptr + row, m + _tl.log(acc))

    @_triton.jit
    def _triton_fused_topk_lse_kernel(
        LOGITS_ptr,
        OUT_VALS_ptr,
        OUT_IDXS_ptr,
        OUT_LSE1_ptr,
        OUT_LSET_ptr,
        N,
        V,
        stride_n,
        stride_v,
        stride_on,
        stride_ok,
        inv_t,
        K_EFF: _tl.constexpr,
        K_PAD: _tl.constexpr,
        BLOCK_V: _tl.constexpr,
        COMPUTE_LOGZ_T: _tl.constexpr,
        FAST_LARGE_K: _tl.constexpr = False,
    ):
        """[K5 + P1-06] Single-pass fused top-K + online fp32 LSE (T=1 and optional T!=1).

        Reads `[N, V]` logits ONCE per row, maintains online base-e `(m_1, s_1)`
        (and optional `(m_t, s_t)` at `inv_t`), threshold-prunes V tiles whose
        maximum falls below the current K-th value, early-exits the inner peel loop
        as soon as `not better` (cutting K=32 peels by ~8-11x), and breaks ties
        deterministically in favor of the smallest token index.

        [P2-20] NaN tokens are ranked above +inf and returned in smallest-index order;
        LSE matches `torch.logsumexp` (+inf row -> +inf, NaN row -> NaN, all -inf -> -inf).
        """
        row = _tl.program_id(0).to(_tl.int64)
        if row >= N:
            return
        base = LOGITS_ptr + row * stride_n
        k_offs = _tl.arange(0, K_PAD)
        k_mask = k_offs < K_EFF

        m_1 = _tl.full([], -float("inf"), dtype=_tl.float32)
        s_1 = _tl.zeros([], dtype=_tl.float32)
        m_t = _tl.full([], -float("inf"), dtype=_tl.float32)
        s_t = _tl.zeros([], dtype=_tl.float32)
        has_nan = _tl.zeros([], dtype=_tl.float32)
        has_pos_inf = _tl.zeros([], dtype=_tl.float32)

        vals_k = _tl.full([K_PAD], -float("inf"), dtype=_tl.float32)
        idxs_k = _tl.full([K_PAD], V, dtype=_tl.int32)
        cur_min_val = _tl.full([], -float("inf"), dtype=_tl.float32)
        cur_min_idx = _tl.full([], V, dtype=_tl.int32)
        cur_min_slot = _tl.zeros([], dtype=_tl.int32)

        for v0 in range(0, V, BLOCK_V):
            offs = v0 + _tl.arange(0, BLOCK_V)
            mask = offs < V
            x = _tl.load(base + offs * stride_v, mask=mask, other=-float("inf")).to(_tl.float32)

            nan_tile = _tl.max(_tl.where(mask & (x != x), 1.0, 0.0), axis=0)
            pos_inf_tile = _tl.max(_tl.where(mask & (x == float("inf")), 1.0, 0.0), axis=0)
            has_nan = _tl.maximum(has_nan, nan_tile)
            has_pos_inf = _tl.maximum(has_pos_inf, pos_inf_tile)

            # Online fp32 LSE over finite logits only (non-finite handled via flags).
            x_fin = _tl.where(mask & (x != x), -float("inf"), x)
            x_fin = _tl.where(x_fin == float("inf"), -float("inf"), x_fin)
            m_blk = _tl.max(x_fin, axis=0)
            m_new = _tl.maximum(m_1, m_blk)
            alpha_1 = _tl.where(m_new == -float("inf"), 0.0, _tl.exp(m_1 - m_new))
            safe_m = _tl.where(m_new > -float("inf"), m_new, 0.0)
            add_1 = _tl.sum(
                _tl.where(m_new > -float("inf"), _tl.exp(x_fin - safe_m), 0.0), axis=0
            )
            s_1 = s_1 * alpha_1 + add_1
            m_1 = m_new

            if COMPUTE_LOGZ_T:
                xt = _tl.where(x_fin > -float("inf"), x_fin * inv_t, -float("inf"))
                mt_blk = _tl.max(xt, axis=0)
                mt_new = _tl.maximum(m_t, mt_blk)
                alpha_t = _tl.where(mt_new == -float("inf"), 0.0, _tl.exp(m_t - mt_new))
                safe_mt = _tl.where(mt_new > -float("inf"), mt_new, 0.0)
                add_t = _tl.sum(
                    _tl.where(mt_new > -float("inf"), _tl.exp(xt - safe_mt), 0.0), axis=0
                )
                s_t = s_t * alpha_t + add_t
                m_t = mt_new

            # Threshold-pruned top-K merge with NaN/+inf-aware deterministic tie-breaking
            # and early-exit on `not better` (P1-06: eliminates 1,932 peels/row at K=32).
            x_key = _tl.where(x != x, float("inf"), x)
            m_blk_key = _tl.max(_tl.where(mask, x_key, -float("inf")), axis=0)
            tile_qualifies = (
                (m_blk_key > cur_min_val)
                | ((m_blk_key == cur_min_val) & (v0 < cur_min_idx))
                | (nan_tile > 0.0)
            )
            if tile_qualifies:
                if FAST_LARGE_K:
                    cur_is_nan_init = cur_min_val != cur_min_val
                    avail = mask & (
                        ((x != x) & ((~cur_is_nan_init) | (offs < cur_min_idx)))
                        | (
                            (~cur_is_nan_init)
                            & (x == x)
                            & (
                                (x > cur_min_val)
                                | ((x == cur_min_val) & (offs < cur_min_idx))
                            )
                        )
                    )
                    keep_peeling = _tl.where(
                        _tl.max(_tl.where(avail, 1, 0), axis=0) > 0, 1, 0
                    ).to(_tl.int32)
                else:
                    avail = mask
                    keep_peeling = _tl.full([], 1, dtype=_tl.int32)
                peel = _tl.zeros([], dtype=_tl.int32)
                while (peel < K_EFF) & (keep_peeling != 0):
                    # Pre-declare scf.if outputs in outer scope with exact matching
                    # 0-d i1 / i32 types for Triton 3.8.0 SSA safety.
                    has_avail_nan = nan_tile < 0.0
                    cand_idx_nan = _tl.full([], V, dtype=_tl.int32)
                    if nan_tile > 0.0:
                        avail_nan = avail & (x != x)
                        has_avail_nan = _tl.max(_tl.where(avail_nan, 1.0, 0.0), axis=0) > 0.0
                        cand_idx_nan = _tl.min(_tl.where(avail_nan, offs, V), axis=0).to(_tl.int32)
                    else:
                        has_avail_nan = nan_tile < 0.0
                        cand_idx_nan = _tl.full([], V, dtype=_tl.int32)
                    cand_val_non = _tl.max(
                        _tl.where(avail & (x == x), x, -float("inf")), axis=0
                    )
                    is_max = avail & (x == cand_val_non) & (x == x)
                    cand_idx_non = _tl.min(_tl.where(is_max, offs, V), axis=0).to(_tl.int32)
                    cand_val = _tl.where(has_avail_nan, float("nan"), cand_val_non)
                    cand_idx = _tl.where(has_avail_nan, cand_idx_nan, cand_idx_non).to(_tl.int32)
                    cand_is_nan = has_avail_nan
                    cur_is_nan = cur_min_val != cur_min_val
                    same_val = (cand_val == cur_min_val) | (cand_is_nan & cur_is_nan)
                    better = (cand_idx < V) & (
                        (cand_is_nan & (~cur_is_nan))
                        | (
                            (cand_is_nan == cur_is_nan)
                            & (
                                (cand_val > cur_min_val)
                                | (same_val & (cand_idx < cur_min_idx))
                            )
                        )
                    )
                    if better:
                        vals_k = _tl.where(k_offs == cur_min_slot, cand_val, vals_k)
                        idxs_k = _tl.where(k_offs == cur_min_slot, cand_idx, idxs_k)
                        avail = avail & (offs != cand_idx)
                        # Recompute weakest slot (lowest non-NaN value, then largest idx;
                        # NaN ranks above every finite/+inf value).
                        k_nan = k_mask & (vals_k != vals_k)
                        non_nan_mask = k_mask & (~k_nan)
                        has_non_nan = _tl.max(_tl.where(non_nan_mask, 1.0, 0.0), axis=0) > 0.0
                        v_non_nan = _tl.where(non_nan_mask, vals_k, float("inf"))
                        min_non_nan_val = _tl.min(v_non_nan, axis=0)
                        min_non_nan_idx = _tl.max(
                            _tl.where(non_nan_mask & (vals_k == min_non_nan_val), idxs_k, -1),
                            axis=0,
                        ).to(_tl.int32)
                        max_nan_idx = _tl.max(_tl.where(k_nan, idxs_k, -1), axis=0).to(_tl.int32)
                        cur_min_val = _tl.where(has_non_nan, min_non_nan_val, float("nan"))
                        cur_min_idx = _tl.where(
                            has_non_nan, min_non_nan_idx, max_nan_idx
                        ).to(_tl.int32)
                        min_slot_non = _tl.max(
                            _tl.where(
                                non_nan_mask
                                & (vals_k == min_non_nan_val)
                                & (idxs_k == min_non_nan_idx),
                                k_offs,
                                -1,
                            ),
                            axis=0,
                        ).to(_tl.int32)
                        min_slot_nan = _tl.max(
                            _tl.where(k_nan & (idxs_k == max_nan_idx), k_offs, -1), axis=0
                        ).to(_tl.int32)
                        cur_min_slot = _tl.where(
                            has_non_nan, min_slot_non, min_slot_nan
                        ).to(_tl.int32)
                        if FAST_LARGE_K:
                            cur_is_nan_upd = cur_min_val != cur_min_val
                            avail = avail & (
                                ((x != x) & ((~cur_is_nan_upd) | (offs < cur_min_idx)))
                                | (
                                    (~cur_is_nan_upd)
                                    & (x == x)
                                    & (
                                        (x > cur_min_val)
                                        | ((x == cur_min_val) & (offs < cur_min_idx))
                                    )
                                )
                            )
                            keep_peeling = _tl.where(
                                _tl.max(_tl.where(avail, 1, 0), axis=0) > 0, 1, 0
                            ).to(_tl.int32)
                        else:
                            keep_peeling = _tl.full([], 1, dtype=_tl.int32)
                    else:
                        keep_peeling = _tl.zeros([], dtype=_tl.int32)
                    peel = peel + 1

        lse_1 = _tl.where(
            m_1 == -float("inf"), -float("inf"), m_1 + _tl.log(_tl.maximum(s_1, 1e-30))
        )
        lse_1 = _tl.where(
            has_nan > 0.0,
            float("nan"),
            _tl.where(has_pos_inf > 0.0, float("inf"), lse_1),
        )
        _tl.store(OUT_LSE1_ptr + row, lse_1)
        if COMPUTE_LOGZ_T:
            lse_t = _tl.where(
                m_t == -float("inf"), -float("inf"), m_t + _tl.log(_tl.maximum(s_t, 1e-30))
            )
            lse_t = _tl.where(
                has_nan > 0.0,
                float("nan"),
                _tl.where(has_pos_inf > 0.0, float("inf"), lse_t),
            )
            _tl.store(OUT_LSET_ptr + row, lse_t)

        # Sort K_EFF winners descending by value (NaN first), smallest index on ties.
        rem_mask = k_mask
        out_v_base = OUT_VALS_ptr + row * stride_on
        out_i_base = OUT_IDXS_ptr + row * stride_on
        for out_k in range(K_EFF):
            rem_nan = rem_mask & (vals_k != vals_k)
            has_rem_nan = _tl.max(_tl.where(rem_nan, 1.0, 0.0), axis=0) > 0.0
            non_nan_rem = rem_mask & (~rem_nan)
            best_non_val = _tl.max(
                _tl.where(non_nan_rem, vals_k, -float("inf")), axis=0
            )
            best_non_idx = _tl.min(
                _tl.where(non_nan_rem & (vals_k == best_non_val), idxs_k, V), axis=0
            )
            best_nan_idx = _tl.min(_tl.where(rem_nan, idxs_k, V), axis=0)
            best_v = _tl.where(has_rem_nan, float("nan"), best_non_val)
            best_i = _tl.where(has_rem_nan, best_nan_idx, best_non_idx)
            is_best = _tl.where(
                has_rem_nan,
                rem_nan & (idxs_k == best_nan_idx),
                non_nan_rem & (vals_k == best_non_val) & (idxs_k == best_non_idx),
            )
            best_slot = _tl.min(_tl.where(is_best, k_offs, K_PAD), axis=0)
            _tl.store(out_v_base + out_k * stride_ok, best_v)
            _tl.store(out_i_base + out_k * stride_ok, best_i)
            rem_mask = rem_mask & (k_offs != best_slot)


def fused_topk_lse_1pass_ref(
    logits: torch.Tensor,
    k: int,
    *,
    block_v: int = 256,
    inv_temperature: Optional[float] = None,
    targets: Optional[torch.Tensor] = None,
    force_include_gold: bool = False,
    drop_last_tile_update: bool = False,
    gold_before_lse_mutant: bool = False,
    skip_tie_break_mutant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """[K5] Deterministic 1-pass tiled CPU/PyTorch reference for fused top-K + online LSE.

    Mirrors `_triton_fused_topk_lse_kernel` tile-for-tile with threshold pruning,
    smallest-index tie-breaking, exact fp32 online LSE at T=1 and optional T!=1,
    and post-LSE branchless gold force-include.

    Mutant knobs (`drop_last_tile_update`, `gold_before_lse_mutant`, `skip_tie_break_mutant`)
    default to False and are used for adversarial mutant tests.
    Returns `(topk_ids [N, K] int32, topk_lp [N, K] fp16, lse_1 [N, 1] fp32, lse_t [N, 1] fp32 or None)`.
    """
    N, V = logits.shape
    k_eff = min(int(k), V)
    device = logits.device
    compute_t = inv_temperature is not None and abs(float(inv_temperature) - 1.0) > 1e-6
    inv_t = float(inv_temperature) if inv_temperature is not None else 1.0

    m_1 = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
    s_1 = torch.zeros((N,), dtype=torch.float32, device=device)
    m_t = torch.full((N,), float("-inf"), dtype=torch.float32, device=device) if compute_t else None
    s_t = torch.zeros((N,), dtype=torch.float32, device=device) if compute_t else None
    has_nan = torch.zeros((N,), dtype=torch.bool, device=device)
    has_pos_inf = torch.zeros((N,), dtype=torch.bool, device=device)

    cand_vals = torch.full((N, k_eff), float("-inf"), dtype=torch.float32, device=device)
    cand_idxs = torch.full((N, k_eff), V, dtype=torch.int64, device=device)

    n_tiles = (V + block_v - 1) // block_v
    for t_idx, v0 in enumerate(range(0, V, block_v)):
        v1 = min(v0 + block_v, V)
        x = logits[:, v0:v1].float()
        has_nan = has_nan | torch.isnan(x).any(dim=-1)
        has_pos_inf = has_pos_inf | (x == float("inf")).any(dim=-1)
        # [P2-20] Online LSE over finite logits; non-finite rows are resolved below
        # to match torch.logsumexp (+inf row -> +inf, NaN row -> NaN, all -inf -> -inf).
        x_fin = torch.where(torch.isfinite(x), x, torch.full_like(x, float("-inf")))
        m_blk = x_fin.max(dim=-1).values
        m_new = torch.maximum(m_1, m_blk)
        alpha_1 = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), torch.exp(m_1 - m_new))
        safe_m = torch.where(m_new > float("-inf"), m_new, torch.zeros_like(m_new))
        exp_1 = torch.where(m_new.unsqueeze(-1) > float("-inf"), torch.exp(x_fin - safe_m.unsqueeze(-1)), torch.zeros_like(x_fin))
        s_1 = s_1 * alpha_1 + exp_1.sum(dim=-1)
        m_1 = m_new

        if compute_t and m_t is not None and s_t is not None:
            xt = torch.where(x_fin > float("-inf"), x_fin * inv_t, torch.full_like(x_fin, float("-inf")))
            mt_blk = xt.max(dim=-1).values
            mt_new = torch.maximum(m_t, mt_blk)
            alpha_t = torch.where(mt_new == float("-inf"), torch.zeros_like(mt_new), torch.exp(m_t - mt_new))
            safe_mt = torch.where(mt_new > float("-inf"), mt_new, torch.zeros_like(mt_new))
            exp_t = torch.where(mt_new.unsqueeze(-1) > float("-inf"), torch.exp(xt - safe_mt.unsqueeze(-1)), torch.zeros_like(xt))
            s_t = s_t * alpha_t + exp_t.sum(dim=-1)
            m_t = mt_new

        if drop_last_tile_update and t_idx == n_tiles - 1:
            continue

        if k_eff > 0:
            # Merge current tile's top-k with running top-k using deterministic tie-breaking.
            k_blk = min(k_eff, v1 - v0)
            tile_idxs = torch.arange(v0, v1, device=device, dtype=torch.int64).unsqueeze(0).expand(N, -1)
            all_vals = torch.cat([cand_vals, x], dim=-1)
            all_idxs = torch.cat([cand_idxs, tile_idxs], dim=-1)
            if skip_tie_break_mutant:
                # Mutant: reverse index tie-break (prefers largest idx on ties).
                order = torch.argsort(all_idxs, dim=-1, descending=True, stable=True)
                all_vals = all_vals.gather(-1, order)
                all_idxs = all_idxs.gather(-1, order)
                top_v, top_pos = torch.topk(all_vals, k=k_eff, dim=-1, sorted=True)
                cand_vals = top_v
                cand_idxs = all_idxs.gather(-1, top_pos)
            else:
                # Stable sort by index ascending first, then by value descending so smallest idx wins ties.
                idx_ord = torch.argsort(all_idxs, dim=-1, descending=False, stable=True)
                all_vals = all_vals.gather(-1, idx_ord)
                all_idxs = all_idxs.gather(-1, idx_ord)
                val_ord = torch.argsort(all_vals, dim=-1, descending=True, stable=True)
                cand_vals = all_vals.gather(-1, val_ord)[:, :k_eff]
                cand_idxs = all_idxs.gather(-1, val_ord)[:, :k_eff]

    lse_1 = torch.where(m_1 == float("-inf"), torch.full_like(m_1, float("-inf")), m_1 + torch.log(s_1.clamp(min=1e-30)))
    lse_1 = torch.where(
        has_nan,
        torch.full_like(lse_1, float("nan")),
        torch.where(has_pos_inf, torch.full_like(lse_1, float("inf")), lse_1),
    ).unsqueeze(-1)
    lse_t = (
        torch.where(
            has_nan,
            torch.full_like(m_t, float("nan")),
            torch.where(
                has_pos_inf,
                torch.full_like(m_t, float("inf")),
                torch.where(m_t == float("-inf"), torch.full_like(m_t, float("-inf")), m_t + torch.log(s_t.clamp(min=1e-30))),
            ),
        ).unsqueeze(-1)
        if (compute_t and m_t is not None and s_t is not None)
        else None
    )

    if gold_before_lse_mutant and force_include_gold and targets is not None and k_eff > 0:
        # Mutant: overwrites slot 0 (corrupting row_max / LSE) instead of slot K-1 after LSE.
        tgt_l = targets.to(device=device, dtype=torch.long)
        safe_tgt = tgt_l.clamp(0, V - 1)
        gold_val = logits.gather(-1, safe_tgt.unsqueeze(-1)).float().squeeze(-1)
        cand_vals[:, 0] = gold_val
        cand_idxs[:, 0] = safe_tgt
        lse_1 = gold_val.unsqueeze(-1) + torch.log(s_1.clamp(min=1e-30)).unsqueeze(-1)

    lp = (cand_vals - lse_1).to(torch.float16)
    idx_i32 = cand_idxs.to(torch.int32)

    if (not gold_before_lse_mutant) and force_include_gold and targets is not None and k_eff > 0:
        tgt_l = targets.to(device=device, dtype=torch.long)
        valid_tgt = (tgt_l >= 0) & (tgt_l < V)
        safe_tgt = tgt_l.clamp(0, V - 1)
        safe_tgt_i32 = safe_tgt.to(torch.int32)
        in_topk = (idx_i32 == safe_tgt_i32.unsqueeze(-1)).any(dim=-1)
        need_insert = valid_tgt & (~in_topk)
        gold_logit = logits.gather(-1, safe_tgt.unsqueeze(-1)).float()
        gold_lp = (gold_logit - lse_1).to(torch.float16).squeeze(-1)
        idx_i32[:, -1] = torch.where(need_insert, safe_tgt_i32, idx_i32[:, -1])
        lp[:, -1] = torch.where(need_insert, gold_lp, lp[:, -1])

    return idx_i32, lp, lse_1, lse_t


def fused_topk_lse_early_exit_ref(
    logits: torch.Tensor,
    k: int,
    *,
    block_v: int = 256,
    inv_temperature: Optional[float] = None,
    targets: Optional[torch.Tensor] = None,
    force_include_gold: bool = False,
    fast_large_k: Optional[bool] = None,
    disable_early_exit_mutant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], dict[str, int]]:
    """[P1-06] Exact CPU/PyTorch mirror of `_triton_fused_topk_lse_kernel`'s early-exit peel loop.

    Executes the exact tile threshold filter, optional `FAST_LARGE_K` candidate pre-filter
    and post-insert pruning, and early-exit on `not better`, returning
    `(idx_i32, lp_f16, lse_1, lse_t, stats)` where `stats` records `total_peels` and
    `qualifying_tiles` so CPU tests can verify both exact parity (ties, NaN, +inf, -inf,
    gold force-include) and the peel-count speedup vs the naive K*tiles loop.
    """
    N, V = logits.shape
    k_eff = min(int(k), V)
    device = logits.device
    compute_t = inv_temperature is not None and abs(float(inv_temperature) - 1.0) > 1e-6
    inv_t = float(inv_temperature) if inv_temperature is not None else 1.0
    use_fast_k = bool(k_eff > 8) if fast_large_k is None else bool(fast_large_k)

    out_vals = torch.full((N, k_eff), float("-inf"), dtype=torch.float32, device=device)
    out_idxs = torch.full((N, k_eff), V, dtype=torch.int32, device=device)
    lse_1_all = torch.empty((N, 1), dtype=torch.float32, device=device)
    lse_t_all = torch.empty((N, 1), dtype=torch.float32, device=device) if compute_t else None

    total_peels = 0
    qualifying_tiles = 0

    logits_f = logits.float().detach().cpu()
    for row in range(N):
        row_x = logits_f[row]
        m_1 = float("-inf")
        s_1 = 0.0
        m_t = float("-inf")
        s_t = 0.0
        has_nan = False
        has_pos_inf = False

        vals_k = torch.full((k_eff,), float("-inf"), dtype=torch.float32)
        idxs_k = torch.full((k_eff,), V, dtype=torch.int32)
        cur_min_val = float("-inf")
        cur_min_idx = V
        cur_min_slot = 0

        for v0 in range(0, V, block_v):
            v1 = min(v0 + block_v, V)
            x = row_x[v0:v1]
            offs = torch.arange(v0, v1, dtype=torch.int32)
            x_nan = torch.isnan(x)
            nan_tile = bool(x_nan.any())
            pos_inf_tile = bool((x == float("inf")).any())
            has_nan = has_nan or nan_tile
            has_pos_inf = has_pos_inf or pos_inf_tile

            x_fin = torch.where(torch.isfinite(x), x, torch.full_like(x, float("-inf")))
            m_blk = float(x_fin.max()) if x_fin.numel() > 0 else float("-inf")
            m_new = max(m_1, m_blk)
            if m_new > float("-inf"):
                alpha_1 = math.exp(m_1 - m_new)
                add_1 = float(torch.exp(x_fin - m_new).sum())
                s_1 = s_1 * alpha_1 + add_1
            m_1 = m_new

            if compute_t:
                xt = torch.where(x_fin > float("-inf"), x_fin * inv_t, torch.full_like(x_fin, float("-inf")))
                mt_blk = float(xt.max()) if xt.numel() > 0 else float("-inf")
                mt_new = max(m_t, mt_blk)
                if mt_new > float("-inf"):
                    alpha_t = math.exp(m_t - mt_new)
                    add_t = float(torch.exp(xt - mt_new).sum())
                    s_t = s_t * alpha_t + add_t
                m_t = mt_new

            if k_eff == 0:
                continue
            x_key = torch.where(x_nan, torch.full_like(x, float("inf")), x)
            m_blk_key = float(x_key.max())
            cur_is_nan = (cur_min_val != cur_min_val)
            tile_qualifies = (
                (not cur_is_nan and m_blk_key > cur_min_val)
                or (not cur_is_nan and m_blk_key == cur_min_val and v0 < cur_min_idx)
                or nan_tile
            )
            if tile_qualifies:
                qualifying_tiles += 1
                if use_fast_k and not disable_early_exit_mutant:
                    avail = (
                        (x_nan & ((not cur_is_nan) | (offs < cur_min_idx)))
                        | (
                            (not cur_is_nan)
                            & (~x_nan)
                            & ((x > cur_min_val) | ((x == cur_min_val) & (offs < cur_min_idx)))
                        )
                    )
                    keep_peeling = bool(avail.any())
                else:
                    avail = torch.ones_like(offs, dtype=torch.bool)
                    keep_peeling = True

                peel = 0
                while peel < k_eff and (disable_early_exit_mutant or keep_peeling):
                    total_peels += 1
                    if nan_tile:
                        avail_nan = avail & x_nan
                        has_avail_nan = bool(avail_nan.any())
                        cand_idx_nan = int(torch.where(avail_nan, offs, torch.full_like(offs, V)).min())
                    else:
                        has_avail_nan = False
                        cand_idx_nan = V
                    non_nan_avail = avail & (~x_nan)
                    if bool(non_nan_avail.any()):
                        cand_val_non = float(torch.where(non_nan_avail, x, torch.full_like(x, float("-inf"))).max())
                        is_max = non_nan_avail & (x == cand_val_non)
                        cand_idx_non = int(torch.where(is_max, offs, torch.full_like(offs, V)).min())
                    else:
                        cand_val_non = float("-inf")
                        cand_idx_non = V

                    cand_is_nan = has_avail_nan
                    cand_val = float("nan") if cand_is_nan else cand_val_non
                    cand_idx = cand_idx_nan if cand_is_nan else cand_idx_non
                    cur_is_nan = (cur_min_val != cur_min_val)
                    same_val = (cand_val == cur_min_val) or (cand_is_nan and cur_is_nan)
                    better = (cand_idx < V) and (
                        (cand_is_nan and not cur_is_nan)
                        or (
                            (cand_is_nan == cur_is_nan)
                            and (
                                (cand_val > cur_min_val)
                                or (same_val and (cand_idx < cur_min_idx))
                            )
                        )
                    )
                    if better:
                        vals_k[cur_min_slot] = cand_val
                        idxs_k[cur_min_slot] = cand_idx
                        avail = avail & (offs != cand_idx)
                        k_nan = torch.isnan(vals_k)
                        non_nan_mask = ~k_nan
                        if bool(non_nan_mask.any()):
                            v_nn = torch.where(non_nan_mask, vals_k, torch.full_like(vals_k, float("inf")))
                            cur_min_val = float(v_nn.min())
                            at_min = non_nan_mask & (vals_k == cur_min_val)
                            cur_min_idx = int(torch.where(at_min, idxs_k, torch.full_like(idxs_k, -1)).max())
                            at_slot = at_min & (idxs_k == cur_min_idx)
                            cur_min_slot = int(torch.where(at_slot, torch.arange(k_eff), torch.full((k_eff,), -1)).max())
                        else:
                            cur_min_val = float("nan")
                            cur_min_idx = int(torch.where(k_nan, idxs_k, torch.full_like(idxs_k, -1)).max())
                            at_slot = k_nan & (idxs_k == cur_min_idx)
                            cur_min_slot = int(torch.where(at_slot, torch.arange(k_eff), torch.full((k_eff,), -1)).max())
                        if use_fast_k and not disable_early_exit_mutant:
                            cur_is_nan_u = (cur_min_val != cur_min_val)
                            avail = avail & (
                                (x_nan & ((not cur_is_nan_u) | (offs < cur_min_idx)))
                                | (
                                    (not cur_is_nan_u)
                                    & (~x_nan)
                                    & ((x > cur_min_val) | ((x == cur_min_val) & (offs < cur_min_idx)))
                                )
                            )
                            keep_peeling = bool(avail.any())
                        else:
                            keep_peeling = True
                    else:
                        keep_peeling = False
                    peel += 1

        if has_nan:
            lse1 = float("nan")
        elif has_pos_inf:
            lse1 = float("inf")
        elif m_1 == float("-inf"):
            lse1 = float("-inf")
        else:
            lse1 = m_1 + math.log(max(s_1, 1e-30))
        lse_1_all[row, 0] = lse1

        if compute_t and lse_t_all is not None:
            if has_nan:
                lset = float("nan")
            elif has_pos_inf:
                lset = float("inf")
            elif m_t == float("-inf"):
                lset = float("-inf")
            else:
                lset = m_t + math.log(max(s_t, 1e-30))
            lse_t_all[row, 0] = lset

        if k_eff > 0:
            # Sort descending (NaN > +inf > finite, smallest idx on ties)
            vals_list = vals_k.tolist()
            idxs_list = idxs_k.tolist()
            order = sorted(
                range(k_eff),
                key=lambda j: (
                    0 if (vals_list[j] != vals_list[j]) else 1,
                    0.0 if (vals_list[j] != vals_list[j]) else -float(vals_list[j]),
                    int(idxs_list[j]),
                ),
            )
            out_vals[row] = vals_k[order].to(device=device)
            out_idxs[row] = idxs_k[order].to(device=device)

    lp = (out_vals - lse_1_all).to(torch.float16)
    if force_include_gold and targets is not None and k_eff > 0:
        tgt_l = targets.to(device=device, dtype=torch.long)
        valid_tgt = (tgt_l >= 0) & (tgt_l < V)
        safe_tgt = tgt_l.clamp(0, V - 1)
        safe_tgt_i32 = safe_tgt.to(torch.int32)
        in_topk = (out_idxs == safe_tgt_i32.unsqueeze(-1)).any(dim=-1)
        need_insert = valid_tgt & (~in_topk)
        gold_logit = logits.gather(-1, safe_tgt.unsqueeze(-1)).float()
        gold_lp = (gold_logit - lse_1_all).to(torch.float16).squeeze(-1)
        out_idxs[:, -1] = torch.where(need_insert, safe_tgt_i32, out_idxs[:, -1])
        lp[:, -1] = torch.where(need_insert, gold_lp, lp[:, -1])

    return out_idxs, lp, lse_1_all, lse_t_all, {
        "total_peels": total_peels,
        "qualifying_tiles": qualifying_tiles,
    }


def _deterministic_topk(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """[P2-24] Deterministic top-K fallback: NaN > +inf > finite, smallest index on ties.

    Matches the fused Triton kernel and `fused_topk_lse_1pass_ref` ordering across
    CPU/CUDA backends (plain `torch.topk` tie order is unspecified).
    """
    N, V = logits.shape
    if k <= 0 or N == 0 or V == 0:
        return (
            logits.new_empty((N, 0)),
            torch.empty((N, 0), dtype=torch.long, device=logits.device),
        )
    k = min(int(k), V)
    nan_mask = torch.isnan(logits)
    nan_cnt = nan_mask.to(torch.int64).sum(dim=-1)
    nan_sel_cnt = nan_cnt.clamp(max=k)
    nan_cum = nan_mask.to(torch.int64).cumsum(dim=-1)
    nan_sel = nan_mask & (nan_cum <= nan_sel_cnt.unsqueeze(-1))
    rem = k - nan_sel_cnt
    logits_no_nan = torch.where(
        nan_mask, torch.full_like(logits, float("-inf")), logits
    )
    vals_top = torch.topk(logits_no_nan, k=k, dim=-1, sorted=True).values
    thresh_idx = (rem - 1).clamp(min=0).unsqueeze(1)
    threshold = vals_top.gather(1, thresh_idx)
    non_nan = ~nan_mask
    gt = (logits_no_nan > threshold) & non_nan
    eq = (logits_no_nan == threshold) & non_nan
    count_gt = gt.to(torch.int64).sum(dim=-1)
    need_eq = (rem - count_gt).clamp(min=0)
    eq_cum = eq.to(torch.int64).cumsum(dim=-1)
    non_nan_sel = (
        gt | (eq & (eq_cum <= need_eq.unsqueeze(-1)))
    ) & (rem > 0).unsqueeze(-1)
    selected = nan_sel | non_nan_sel
    sel_pos = torch.nonzero(selected, as_tuple=False)
    sel_idx = sel_pos[:, 1].reshape(N, k)
    sel_vals = logits.gather(-1, sel_idx)
    sel_is_nan = torch.isnan(sel_vals)
    key = torch.where(
        sel_is_nan, torch.full_like(sel_vals, float("inf")), sel_vals
    )
    ord1 = torch.argsort(key, dim=-1, descending=True, stable=True)
    ord2 = torch.argsort(
        sel_is_nan.gather(-1, ord1).to(torch.int32),
        dim=-1,
        descending=True,
        stable=True,
    )
    final_ord = ord1.gather(-1, ord2)
    return sel_vals.gather(-1, final_ord), sel_idx.gather(-1, final_ord)


def _fused_topk_and_lse(
    logits_c: torch.Tensor,
    k_eff: int,
    *,
    return_logz: bool = False,
    logz_temperature: float = 1.0,
    compile_lse_kernel: bool = False,
    use_fused_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run fused 1-pass Triton top-K + LSE on CUDA (when eligible), else exact PyTorch fallback.

    Returns `(vals_f32 [N, K], idx_i32 [N, K], lse_1 [N, 1], lse_t [N, 1] or None)`.
    """
    N, V = logits_c.shape
    T_lz = float(logz_temperature)
    need_lse_t = bool(return_logz) and (abs(T_lz - 1.0) >= 1e-6)
    inv_t = (1.0 / T_lz) if need_lse_t else 1.0

    if (
        use_fused_triton
        and _HAS_TRITON_LSE
        and logits_c.is_cuda
        and logits_c.ndim == 2
        and N > 0
        and 0 < k_eff <= 64
    ):
        k_pad = 1
        while k_pad < k_eff:
            k_pad <<= 1
        vals_out = torch.empty((N, k_eff), dtype=torch.float32, device=logits_c.device)
        idxs_out = torch.empty((N, k_eff), dtype=torch.int32, device=logits_c.device)
        lse1_out = torch.empty((N, 1), dtype=torch.float32, device=logits_c.device)
        lset_out = (
            torch.empty((N, 1), dtype=torch.float32, device=logits_c.device)
            if need_lse_t
            else torch.empty((1,), dtype=torch.float32, device=logits_c.device)
        )
        _triton_fused_topk_lse_kernel[(N,)](
            logits_c,
            vals_out,
            idxs_out,
            lse1_out,
            lset_out,
            N,
            V,
            logits_c.stride(0),
            logits_c.stride(1),
            vals_out.stride(0),
            vals_out.stride(1),
            inv_t,
            K_EFF=k_eff,
            K_PAD=k_pad,
            BLOCK_V=(1024 if k_eff > 32 else 2048),
            COMPUTE_LOGZ_T=need_lse_t,
            FAST_LARGE_K=(k_eff > 8),
            num_warps=8,
        )
        return vals_out, idxs_out, lse1_out, (lset_out if need_lse_t else None)

    vals_c, idx_c = _deterministic_topk(logits_c, k_eff)
    row_max_c = vals_c[:, :1] if k_eff > 0 else None
    lse_c = _fused_lse_fp32(
        logits_c,
        row_max=row_max_c,
        compile_kernel=compile_lse_kernel,
    )
    lse_t_c = (
        _fused_lse_fp32(
            logits_c,
            row_max=row_max_c,
            inv_temperature=inv_t,
            compile_kernel=compile_lse_kernel,
        )
        if need_lse_t
        else None
    )
    return vals_c.float(), idx_c.to(torch.int32), lse_c, lse_t_c


def _sum_exp_shifted_eager(logits_slice: torch.Tensor, row_max: torch.Tensor, inv_t: float) -> torch.Tensor:
    if inv_t == 1.0:
        return torch.exp(logits_slice.float() - row_max).sum(dim=-1, keepdim=True)
    return torch.exp(logits_slice.float() * inv_t - row_max).sum(dim=-1, keepdim=True)


_COMPILED_SUM_EXP_CACHE: dict[bool, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = {}


def _get_sum_exp_fn(use_compile: bool) -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    if not use_compile:
        return _sum_exp_shifted_eager
    fn = _COMPILED_SUM_EXP_CACHE.get(True)
    if fn is not None:
        return fn
    try:
        fn = torch.compile(_sum_exp_shifted_eager, dynamic=True)
    except Exception:
        fn = _sum_exp_shifted_eager
    _COMPILED_SUM_EXP_CACHE[True] = fn
    return fn


def _fused_lse_fp32(
    logits: torch.Tensor,
    vocab_chunk: int = 32768,
    *,
    row_max: Optional[torch.Tensor] = None,
    inv_temperature: float = 1.0,
    compile_kernel: bool = False,
) -> torch.Tensor:
    """Compute exact fp32 `logsumexp(logits * inv_temperature, dim=-1, keepdim=True)`.

    When `row_max` (precomputed from `torch.topk`) is provided, executes a single-pass
    shifted `sum(exp(x - row_max))` (using a zero-intermediate Triton kernel on CUDA when
    available, or chunked PyTorch fallback) without materializing a full `[N, V]` fp32 copy.
    """
    inv_t = float(inv_temperature)
    V = logits.shape[-1]

    if row_max is not None:
        scaled_max = row_max.float() if inv_t == 1.0 else (row_max.float() * inv_t)
        safe_max = torch.where(torch.isfinite(scaled_max), scaled_max, torch.zeros_like(scaled_max))
        if _HAS_TRITON_LSE and logits.is_cuda and logits.ndim == 2 and logits.shape[0] > 0:
            N = logits.shape[0]
            out = torch.empty((N, 1), dtype=torch.float32, device=logits.device)
            safe_max_1d = safe_max.reshape(N).contiguous()
            _triton_shifted_sum_exp_kernel[(N,)](
                logits,
                safe_max_1d,
                out,
                N,
                V,
                logits.stride(0),
                logits.stride(1),
                inv_t,
                BLOCK_V=2048,
                num_warps=8,
            )
            return out
        sum_exp_fn = _get_sum_exp_fn(bool(compile_kernel and logits.is_cuda))
        if logits.dtype == torch.float32 and V <= vocab_chunk:
            exp_sum = sum_exp_fn(logits, safe_max, inv_t)
        else:
            exp_sum = torch.zeros((logits.shape[0], 1), dtype=torch.float32, device=logits.device)
            for v0 in range(0, V, vocab_chunk):
                v1 = min(v0 + vocab_chunk, V)
                exp_sum.add_(sum_exp_fn(logits[:, v0:v1], safe_max, inv_t))
        return safe_max + torch.log(exp_sum)

    if logits.dtype == torch.float32 or V <= vocab_chunk:
        x = logits.float() if inv_t == 1.0 else (logits.float() * inv_t)
        return torch.logsumexp(x, dim=-1, keepdim=True)
    parts = [
        torch.logsumexp(
            (logits[:, v0 : min(v0 + vocab_chunk, V)].float() * inv_t)
            if inv_t != 1.0
            else logits[:, v0 : min(v0 + vocab_chunk, V)].float(),
            dim=-1,
            keepdim=True,
        )
        for v0 in range(0, V, vocab_chunk)
    ]
    return torch.logsumexp(torch.cat(parts, dim=-1), dim=-1, keepdim=True)


def chunked_lm_head_topk(
    hidden_states: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    top_k: int = DEFAULT_TOP_K,
    stride: int = 1,
    chunk_size: int = 2048,
    positions: Optional[torch.Tensor] = None,
    targets: Optional[torch.Tensor] = None,
    force_include_gold: bool = False,
    return_logz: bool = False,
    logz_temperature: float = 1.0,
    logz_fp32: bool = False,
    compile_lse_kernel: bool = False,
    double_buffer_slabs: bool = True,
    use_fused_topk_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run chunked `lm_head` + fused native-dtype `torch.topk` + exact fp32 `logsumexp`.

    Avoids materializing full `[N, V]` fp32 logits. Optionally guarantees the gold target
    token is present in the returned top-K (replacing rank-K when missing at +0 bytes)
    and optionally returns per-position `logZ_T` (float16).

    Args:
        hidden_states: `(B, T, D)` or `(N, D)` hidden states before `lm_head`.
        lm_head_fn: Callable mapping `(chunk, D) -> (chunk, V)` logits.
        top_k: Number of top logits to retain per position (default 8).
        stride: 1 (every position) or 2 (even positions `0, 2, 4, ...`, halving `lm_head` FLOPs).
        chunk_size: Token chunk size for `lm_head` projection (default 2048).
        positions: Optional 1D position indices `(N,)` when `hidden_states` is 2D and `stride == 2`.
        targets: Optional `(B, T)` or `(N,)` gold next-token IDs for `--force-include-gold`.
        force_include_gold: If True and `targets` is given, replace slot K-1 with the gold target
            whenever the gold token falls outside the top-K (+0 bytes on disk).
        return_logz: If True, return 3-tuple `(topk_ids, topk_logprobs, topk_logz)`.
        logz_temperature: Temperature T for `logZ_T = logsumexp(logits / T)` (default 1.0).

    Returns:
        `(topk_ids, topk_logprobs)` (or 3-tuple with `topk_logz` when `return_logz=True`)
        on the same device as `hidden_states`:
          - `topk_ids`: `int32` of shape `(B, logit_steps, K)` or `(N_eff, K)`
          - `topk_logprobs`: `float16` of shape `(B, logit_steps, K)` or `(N_eff, K)`
          - `topk_logz`: `float16` of shape `(B, logit_steps)` or `(N_eff,)` (when `return_logz=True`)
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if stride not in (1, 2):
        raise ValueError(f"stride must be 1 or 2, got {stride}")

    is_3d = hidden_states.ndim == 3
    flat_tgt: Optional[torch.Tensor] = None
    if is_3d:
        B, T, D = hidden_states.shape
        if stride == 2:
            h_sel = hidden_states[:, 0:T:2, :]
            if targets is not None:
                flat_tgt = targets[:, 0:T:2].reshape(-1)
        else:
            h_sel = hidden_states
            if targets is not None:
                flat_tgt = targets.reshape(-1)
        lsteps = h_sel.shape[1]
        flat_h = h_sel.reshape(-1, D)
    elif hidden_states.ndim == 2:
        D = hidden_states.shape[-1]
        if stride == 2:
            if positions is not None:
                sel_mask = (positions % 2) == 0
                flat_h = hidden_states[sel_mask]
                if targets is not None:
                    flat_tgt = targets.reshape(-1)[sel_mask]
            else:
                flat_h = hidden_states[0::2]
                if targets is not None:
                    flat_tgt = targets.reshape(-1)[0::2]
        else:
            flat_h = hidden_states
            if targets is not None:
                flat_tgt = targets.reshape(-1)
        B = 0
        lsteps = 0
    else:
        raise ValueError(f"hidden_states must be 2D or 3D, got shape {tuple(hidden_states.shape)}")

    N = flat_h.shape[0]
    device = flat_h.device
    lz_dtype = torch.float32 if bool(logz_fp32) else torch.float16
    if flat_tgt is not None:
        flat_tgt = flat_tgt.to(device=device, dtype=torch.long)
    if N == 0:
        empty_shape = (B, lsteps, 0) if is_3d else (0, 0)
        empty_ids = torch.empty(empty_shape, dtype=torch.int32, device=device)
        empty_lp = torch.empty(empty_shape, dtype=torch.float16, device=device)
        if return_logz:
            empty_lz = torch.empty((B, lsteps) if is_3d else (0,), dtype=lz_dtype, device=device)
            return empty_ids, empty_lp, empty_lz
        return empty_ids, empty_lp

    cs = max(1, int(chunk_size) if chunk_size > 0 else N)
    topk_ids: Optional[torch.Tensor] = None
    topk_lp: Optional[torch.Tensor] = None
    topk_lz: Optional[torch.Tensor] = None

    def _run_epilogue(
        logits_c: torch.Tensor,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        V = logits_c.shape[-1]
        k_eff = min(top_k, V)
        vals_f, idx_i32, lse_c, lse_t_c = _fused_topk_and_lse(
            logits_c,
            k_eff,
            return_logz=return_logz,
            logz_temperature=logz_temperature,
            compile_lse_kernel=compile_lse_kernel,
            use_fused_triton=use_fused_topk_lse,
        )
        # [P1-17] Clamp to the fp16 finite range BEFORE casting so finite logits
        # that would underflow to -inf become a finite -65504 instead of a corrupt
        # non-finite shard. NaN is preserved by clamp and rejected by the writer.
        fp16_min, fp16_max = -65504.0, 65504.0
        lp_c = (vals_f - lse_c).clamp(min=fp16_min, max=fp16_max).to(torch.float16)

        if force_include_gold and flat_tgt is not None and k_eff > 0:
            tgt_c = flat_tgt[start:end]
            valid_tgt = (tgt_c >= 0) & (tgt_c < V)
            safe_tgt = tgt_c.clamp(0, V - 1)
            safe_tgt_i32 = safe_tgt.to(torch.int32)
            in_topk = (idx_i32 == safe_tgt_i32.unsqueeze(-1)).any(dim=-1)
            need_insert = valid_tgt & (~in_topk)
            gold_logit = logits_c.gather(-1, safe_tgt.unsqueeze(-1)).float()
            gold_lp = (gold_logit - lse_c).clamp(min=fp16_min, max=fp16_max).to(torch.float16).squeeze(-1)
            # Replace rank-K (last) slot branchlessly on GPU (+0 bytes, 0 D2H syncs).
            idx_i32[:, -1] = torch.where(need_insert, safe_tgt_i32, idx_i32[:, -1])
            lp_c[:, -1] = torch.where(need_insert, gold_lp, lp_c[:, -1])

        if return_logz:
            T_lz = float(logz_temperature)
            if abs(T_lz - 1.0) < 1e-6 or lse_t_c is None:
                lz_c: Optional[torch.Tensor] = torch.zeros_like(lse_c.squeeze(-1), dtype=lz_dtype)
            elif bool(logz_fp32):
                # P1-07: store exact FP32 relative logZ_T (zero fp16 ULP tail distortion).
                lz_c = (lse_t_c - lse_c / T_lz).squeeze(-1).to(torch.float32)
            else:
                # Store logZ_T relative to the stored T=1 log-probs (lp_k = z_k - lse_1):
                # logsumexp((z - lse_1) / T) = logsumexp(z / T) - lse_1 / T,
                # so `lp_k / T - lz_c == z_k / T - lse_T == log p_T(k)` is exact at every T.
                lz_c = (
                    (lse_t_c - lse_c / T_lz)
                    .clamp(min=fp16_min, max=fp16_max)
                    .squeeze(-1)
                    .to(torch.float16)
                )
        else:
            lz_c = None
        return idx_i32, lp_c, lz_c

    use_2stream = bool(double_buffer_slabs) and (device.type == "cuda") and (N > cs)
    with torch.inference_mode():
        if use_2stream:
            # [K5] 2-stream slab double-buffering: overlap lm_head GEMM (chunk i+1 on
            # gemm_stream) with fused top-K+LSE epilogue (chunk i on epilogue_stream).
            gemm_stream = torch.cuda.current_stream(device)
            epilogue_stream = torch.cuda.Stream(device=device)
            slabs: list[Optional[torch.Tensor]] = [None, None]
            done_events: list[Optional[Any]] = [None, None]
            for c_idx, start in enumerate(range(0, N, cs)):
                end = min(start + cs, N)
                slot = c_idx & 1
                if done_events[slot] is not None:
                    gemm_stream.wait_event(done_events[slot])
                    slabs[slot] = None
                h_c = flat_h[start:end]
                logits_c = lm_head_fn(h_c)
                slabs[slot] = logits_c
                ready_ev = torch.cuda.Event()
                ready_ev.record(gemm_stream)
                if topk_ids is None:
                    k_eff0 = min(top_k, logits_c.shape[-1])
                    topk_ids = torch.empty((N, k_eff0), dtype=torch.int32, device=device)
                    topk_lp = torch.empty((N, k_eff0), dtype=torch.float16, device=device)
                    if return_logz:
                        topk_lz = torch.empty((N,), dtype=lz_dtype, device=device)
                with torch.cuda.stream(epilogue_stream):
                    epilogue_stream.wait_event(ready_ev)
                    logits_c.record_stream(epilogue_stream)
                    idx_i32, lp_c, lz_c = _run_epilogue(logits_c, start, end)
                    assert topk_ids is not None and topk_lp is not None
                    topk_ids[start:end] = idx_i32
                    topk_lp[start:end] = lp_c
                    if return_logz and topk_lz is not None and lz_c is not None:
                        topk_lz[start:end] = lz_c
                    done_ev = torch.cuda.Event()
                    done_ev.record(epilogue_stream)
                    done_events[slot] = done_ev
            for ev in done_events:
                if ev is not None:
                    gemm_stream.wait_event(ev)
            slabs[0] = None
            slabs[1] = None
        else:
            for start in range(0, N, cs):
                end = min(start + cs, N)
                h_c = flat_h[start:end]
                logits_c = lm_head_fn(h_c)
                idx_i32, lp_c, lz_c = _run_epilogue(logits_c, start, end)
                k_eff = idx_i32.shape[-1]
                del logits_c

                if topk_ids is None:
                    topk_ids = torch.empty((N, k_eff), dtype=torch.int32, device=device)
                    topk_lp = torch.empty((N, k_eff), dtype=torch.float16, device=device)
                    if return_logz:
                        topk_lz = torch.empty((N,), dtype=lz_dtype, device=device)
                assert topk_lp is not None
                topk_ids[start:end] = idx_i32
                topk_lp[start:end] = lp_c
                if return_logz and topk_lz is not None and lz_c is not None:
                    topk_lz[start:end] = lz_c

    assert topk_ids is not None and topk_lp is not None
    if is_3d:
        out_ids = topk_ids.view(B, lsteps, -1)
        out_lp = topk_lp.view(B, lsteps, -1)
        if return_logz:
            assert topk_lz is not None
            return out_ids, out_lp, topk_lz.view(B, lsteps)
        return out_ids, out_lp
    if return_logz:
        assert topk_lz is not None
        return topk_ids, topk_lp, topk_lz
    return topk_ids, topk_lp


def _make_vllm_compute_logits_fn(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap vLLM model's `compute_logits` (or `lm_head`) with signature compatibility."""
    compute_logits = getattr(model, "compute_logits", None)
    if callable(compute_logits):
        try:
            sig = inspect.signature(compute_logits)
            required_params = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            takes_sampling_meta = len(required_params) >= 2
        except (TypeError, ValueError):
            takes_sampling_meta = False

        if takes_sampling_meta:
            def _fn_v0(h: torch.Tensor) -> torch.Tensor:
                out = compute_logits(h, None)
                if out is None:
                    raise RuntimeError("model.compute_logits returned None on rank 0")
                return out
            return _fn_v0

        def _fn_v1(h: torch.Tensor) -> torch.Tensor:
            out = compute_logits(h)
            if out is None:
                raise RuntimeError("model.compute_logits returned None on rank 0")
            return out
        return _fn_v1

    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        return lm_head
    raise RuntimeError(
        f"vLLM model {type(model).__name__} exposes neither compute_logits nor lm_head"
    )


def _seq_signature(arr: np.ndarray) -> tuple[int, int, int, int, int]:
    """Fast deterministic signature for matching a sequence inside a vLLM prefill batch."""
    n = int(arr.shape[0])
    if n == 0:
        return (0, 0, 0, 0, 0)
    return (
        n,
        int(arr[0]),
        int(arr[n // 2]),
        int(arr[-1]),
        int(arr.sum(dtype=np.int64) & 0xFFFFFFFF),
    )


def _gpu_seq_signatures(ids_2d: torch.Tensor) -> torch.Tensor:
    """Compute vectorized [N, 4] int64 sequence signatures on GPU (first, mid, last, sum)."""
    T = ids_2d.shape[1]
    ids_i64 = ids_2d.to(dtype=torch.int64)
    return torch.stack(
        (ids_i64[:, 0], ids_i64[:, T // 2], ids_i64[:, -1], ids_i64.sum(dim=-1)),
        dim=-1,
    )


@dataclass
class _PinnedSlot:
    ids: torch.Tensor
    lp: torch.Tensor
    mask: torch.Tensor
    logz: Optional[torch.Tensor] = None
    done_event: Optional[Any] = None
    busy: bool = False
    generation: int = 0


@dataclass
class _PendingD2HBatch:
    slot: _PinnedSlot
    batch_size: int
    store_logz: bool
    has_gpu_output: bool
    # [P0-9] Retain every GPU source tensor until wait() synchronizes so the CUDA
    # caching allocator cannot recycle/free logits while the copy stream reads them.
    gpu_sources: tuple[torch.Tensor, ...] = ()
    slot_generation: int = 0
    host_slot_idx: int = -1

    def wait(self) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Synchronize only this slot's D2H copy event and return host numpy views."""
        if self.slot.done_event is not None:
            self.slot.done_event.synchronize()
        B = self.batch_size
        mask_np = self.slot.mask[:B].numpy()
        ids_np = self.slot.ids[:B].numpy()
        lp_np = self.slot.lp[:B].numpy()
        logz_np = (
            self.slot.logz[:B].numpy()
            if (self.store_logz and self.slot.logz is not None)
            else None
        )
        # [P0-10] Release exclusive host-slot ownership only after the copy has
        # completed and the host views have been materialized.
        if (
            self.slot.busy
            and self.slot.generation == self.slot_generation
        ):
            self.slot.busy = False
            self.slot.done_event = None
        self.gpu_sources = ()
        return ids_np, lp_np, logz_np, mask_np


class _PinnedDoubleBuffer:
    """Double-buffered pinned host + GPU staging slots for non-blocking D2H on a dedicated CUDA stream.

    [P0-10] Host slots are exclusively owned by their pending batch from enqueue
    until `wait()` completes; when all reusable slots are busy a dedicated host
    slot is allocated (and grown back down by `clear()`), so 3+ outstanding async
    batches never alias or overwrite batch 0's host buffer.
    """

    def __init__(self, num_slots: int = 2) -> None:
        self.num_slots = max(2, int(num_slots))
        self._cursor = 0
        self._host_slots: list[Optional[_PinnedSlot]] = [None] * self.num_slots
        self._gpu_slots: list[Optional[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]]] = [
            None
        ] * self.num_slots
        self._gpu_done_events: dict[int, Any] = {}
        self._copy_stream: Optional[Any] = None

    def _get_copy_stream(self, device: torch.device) -> Optional[Any]:
        if device.type != "cuda":
            return None
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device)
        return self._copy_stream

    def next_slot_idx(self) -> int:
        idx = self._cursor % self.num_slots
        self._cursor += 1
        return idx

    def acquire_gpu_slot(
        self,
        slot_idx: int,
        *,
        batch_size: int,
        lsteps: int,
        top_k: int,
        store_logz: bool,
        device: torch.device,
        logz_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return reusable GPU staging buffers for `slot_idx` (waiting if its previous D2H is still active)."""
        prev_ev = self._gpu_done_events.get(slot_idx)
        if prev_ev is not None:
            prev_ev.synchronize()

        lz_dtype = torch.float32 if bool(logz_fp32) else torch.float16
        existing = self._gpu_slots[slot_idx]
        if existing is not None:
            g_ids, g_lp, g_lz, g_mask = existing
            if (
                g_ids.device == device
                and g_ids.shape[0] >= batch_size
                and g_ids.shape[1] == lsteps
                and g_ids.shape[2] == top_k
                and (
                    (not store_logz)
                    or (
                        g_lz is not None
                        and g_lz.dtype == lz_dtype
                        and g_lz.shape[0] >= batch_size
                        and g_lz.shape[1] == lsteps
                    )
                )
            ):
                g_mask[:batch_size].zero_()
                return (
                    g_ids[:batch_size],
                    g_lp[:batch_size],
                    g_lz[:batch_size] if (store_logz and g_lz is not None) else None,
                    g_mask[:batch_size],
                )

        g_ids = torch.empty((batch_size, lsteps, top_k), dtype=torch.int32, device=device)
        g_lp = torch.empty((batch_size, lsteps, top_k), dtype=torch.float16, device=device)
        g_lz = torch.empty((batch_size, lsteps), dtype=lz_dtype, device=device) if store_logz else None
        g_mask = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        self._gpu_slots[slot_idx] = (g_ids, g_lp, g_lz, g_mask)
        return g_ids, g_lp, g_lz, g_mask

    def _acquire_host_slot(
        self,
        slot_idx: int,
        *,
        batch_size: int,
        lsteps: int,
        top_k: int,
        store_logz: bool,
        pin: bool,
        logz_fp32: bool = False,
    ) -> tuple[_PinnedSlot, int]:
        lz_dtype = torch.float32 if bool(logz_fp32) else torch.float16

        def _compatible(slot: Optional[_PinnedSlot]) -> bool:
            return (
                slot is not None
                and not slot.busy
                and slot.ids.shape[0] >= batch_size
                and slot.ids.shape[1] == lsteps
                and slot.ids.shape[2] == top_k
                and (
                    (not store_logz)
                    or (
                        slot.logz is not None
                        and slot.logz.dtype == lz_dtype
                        and slot.logz.shape[0] >= batch_size
                        and slot.logz.shape[1] == lsteps
                    )
                )
            )

        # Prefer the requested slot, then any other free compatible slot.
        order = [slot_idx] + [i for i in range(len(self._host_slots)) if i != slot_idx]
        for idx in order:
            if idx < 0 or idx >= len(self._host_slots):
                continue
            slot = self._host_slots[idx]
            if _compatible(slot):
                assert slot is not None
                slot.done_event = None
                slot.busy = True
                slot.generation += 1
                return slot, idx

        pin_kw = {"pin_memory": True} if (pin and torch.cuda.is_available()) else {}
        h_ids = torch.empty((batch_size, lsteps, top_k), dtype=torch.int32, **pin_kw)
        h_lp = torch.empty((batch_size, lsteps, top_k), dtype=torch.float16, **pin_kw)
        h_mask = torch.empty((batch_size,), dtype=torch.bool, **pin_kw)
        h_lz = torch.empty((batch_size, lsteps), dtype=lz_dtype, **pin_kw) if store_logz else None
        slot = _PinnedSlot(
            ids=h_ids,
            lp=h_lp,
            mask=h_mask,
            logz=h_lz,
            done_event=None,
            busy=True,
            generation=1,
        )
        if slot_idx < len(self._host_slots) and self._host_slots[slot_idx] is None:
            self._host_slots[slot_idx] = slot
            return slot, slot_idx
        # All reusable slots are busy: grow with a dedicated exclusive slot.
        self._host_slots.append(slot)
        return slot, len(self._host_slots) - 1

    def enqueue_d2h(
        self,
        slot_idx: int,
        *,
        out_ids_gpu: torch.Tensor,
        out_lp_gpu: torch.Tensor,
        captured_mask_gpu: torch.Tensor,
        out_logz_gpu: Optional[torch.Tensor] = None,
    ) -> _PendingD2HBatch:
        B, lsteps, top_k = out_ids_gpu.shape
        store_logz = out_logz_gpu is not None
        logz_fp32 = bool(out_logz_gpu is not None and out_logz_gpu.dtype == torch.float32)
        is_cuda = out_ids_gpu.is_cuda
        slot, host_idx = self._acquire_host_slot(
            slot_idx,
            batch_size=B,
            lsteps=lsteps,
            top_k=top_k,
            store_logz=store_logz,
            pin=is_cuda,
            logz_fp32=logz_fp32,
        )
        gpu_sources: tuple[torch.Tensor, ...] = (
            (out_ids_gpu, out_lp_gpu, captured_mask_gpu)
            + ((out_logz_gpu,) if (store_logz and out_logz_gpu is not None) else ())
        )
        copy_stream = self._get_copy_stream(out_ids_gpu.device)
        if copy_stream is not None:
            # [P0-9] Tell the caching allocator these source blocks are still in use
            # on copy_stream, in addition to retaining references on the pending batch.
            for src in gpu_sources:
                if hasattr(src, "record_stream"):
                    src.record_stream(copy_stream)
            compute_ready = torch.cuda.Event()
            compute_ready.record(torch.cuda.current_stream(out_ids_gpu.device))
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(compute_ready)
                slot.ids[:B].copy_(out_ids_gpu, non_blocking=True)
                slot.lp[:B].copy_(out_lp_gpu, non_blocking=True)
                slot.mask[:B].copy_(captured_mask_gpu, non_blocking=True)
                if store_logz and out_logz_gpu is not None and slot.logz is not None:
                    slot.logz[:B].copy_(out_logz_gpu, non_blocking=True)
                done_ev = torch.cuda.Event()
                done_ev.record(copy_stream)
                slot.done_event = done_ev
                self._gpu_done_events[slot_idx] = done_ev
        else:
            slot.ids[:B].copy_(out_ids_gpu.detach())
            slot.lp[:B].copy_(out_lp_gpu.detach())
            slot.mask[:B].copy_(captured_mask_gpu.detach())
            if store_logz and out_logz_gpu is not None and slot.logz is not None:
                slot.logz[:B].copy_(out_logz_gpu.detach())
            slot.done_event = None
            self._gpu_done_events.pop(slot_idx, None)
        return _PendingD2HBatch(
            slot=slot,
            batch_size=B,
            store_logz=store_logz,
            has_gpu_output=True,
            gpu_sources=gpu_sources,
            slot_generation=slot.generation,
            host_slot_idx=host_idx,
        )

    def clear(self) -> None:
        for slot in self._host_slots:
            if slot is not None and slot.done_event is not None:
                slot.done_event.synchronize()
            if slot is not None:
                slot.busy = False
        for ev in self._gpu_done_events.values():
            try:
                ev.synchronize()
            except Exception:
                pass
        self._host_slots = [None] * self.num_slots
        self._gpu_slots = [None] * self.num_slots
        self._gpu_done_events = {}
        self._copy_stream = None


@dataclass
class _ActiveBatchCapture:
    input_ids: np.ndarray              # int32 [B, T]
    seq_len: int
    top_k: int
    stride: int
    chunk_size: int
    slot_idx: int = 0
    target_ids: Optional[np.ndarray] = None
    force_include_gold: bool = False
    store_logz: bool = False
    logz_temperature: float = 1.0
    logz_fp32: bool = False
    compile_lse_kernel: bool = False
    double_buffer_slabs: bool = True
    # GPU-resident buffers populated lazily on first forward call (0 D2H syncs during forward).
    batch_ids_gpu: Optional[torch.Tensor] = None
    batch_sigs_gpu: Optional[torch.Tensor] = None
    batch_tgt_gpu: Optional[torch.Tensor] = None
    captured_mask_gpu: Optional[torch.Tensor] = None
    out_ids_gpu: Optional[torch.Tensor] = None
    out_lp_gpu: Optional[torch.Tensor] = None
    out_logz_gpu: Optional[torch.Tensor] = None
    # Materialized once in end_batch().
    captured_ids: list[Optional[np.ndarray]] = None  # type: ignore[assignment]
    captured_lp: list[Optional[np.ndarray]] = None  # type: ignore[assignment]
    captured_logz: Optional[list[Optional[np.ndarray]]] = None
    remaining: int = 0


def _match_candidates_gpu(
    valid_starts: torch.Tensor,
    cand_ids: torch.Tensor,
    avail_eq: torch.Tensor,
    batch_ids_gpu: torch.Tensor,
    captured_mask_gpu: torch.Tensor,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Resolve exact one-to-one (candidate -> batch_row) matches on GPU with ZERO `.item()` syncs.

    Vectorized rank-matching handles BOTH unique sequences and duplicate sequences in the
    same batch in O(M*B) GPU ops without any host-device `.item()` synchronization:
      - `cand_rank[m]` counts earlier candidates with the same full sequence as `cand_ids[m]`.
      - `avail_rank[m, b]` counts available matching batch slots before `b` for candidate `m`.
      - Candidate `m` pairs 1-to-1 with the unique slot `b` where `avail_rank[m, b] == cand_rank[m]`.
    """
    M = cand_ids.shape[0]
    B = batch_ids_gpu.shape[0]
    if M == 0 or B == 0:
        return None, None

    # Mask avail_eq by exact token equality (prevents any theoretical 4-int64 signature collision).
    exact_avail = avail_eq & (cand_ids.unsqueeze(1) == batch_ids_gpu.unsqueeze(0)).all(dim=-1)  # [M, B]
    # [P1-16] Only rank ELIGIBLE candidates (those with at least one available matching
    # batch slot). An earlier masked/invalid duplicate must not consume a rank number
    # and hide a later valid duplicate candidate.
    eligible = exact_avail.any(dim=1)  # [M]
    cand_eq = (cand_ids.unsqueeze(1) == cand_ids.unsqueeze(0)).all(dim=-1)  # [M, M]
    cand_eq_eligible = cand_eq & eligible.unsqueeze(1) & eligible.unsqueeze(0)
    cand_rank = torch.tril(cand_eq_eligible).to(torch.int32).sum(dim=1) - 1  # [M]

    avail_rank = exact_avail.to(torch.int32).cumsum(dim=1) - 1  # [M, B]
    pair_match = (
        exact_avail
        & eligible.unsqueeze(1)
        & (avail_rank == cand_rank.unsqueeze(1))
    )  # [M, B], <=1 True per row & col

    has_match = pair_match.any(dim=1)
    best_b = pair_match.to(torch.int8).argmax(dim=1)
    matched_m = torch.nonzero(has_match, as_tuple=False).squeeze(-1)
    if matched_m.numel() == 0:
        return None, None
    return valid_starts[matched_m], best_b[matched_m]


class _VLLMHookCollector:
    """In-process collector driven by a PyTorch forward hook on vLLM's `nn.Module`.

    All sequence matching and top-K / LSE gathering run 100% on GPU with zero `.cpu()`
    D2H syncs inside `_on_forward`; results are copied to pinned host buffers on a
    dedicated CUDA stream via double-buffering in `end_batch_async()` / `end_batch()`.
    """

    def __init__(self) -> None:
        self.active: Optional[_ActiveBatchCapture] = None
        self.compute_logits_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.hook_handle: Any = None
        self._d2h = _PinnedDoubleBuffer(num_slots=2)

    def attach(self, model: nn.Module) -> None:
        if self.hook_handle is not None:
            try:
                self.hook_handle.remove()
            except Exception:
                pass
            self.hook_handle = None
        self.compute_logits_fn = _make_vllm_compute_logits_fn(model)
        self.hook_handle = model.register_forward_hook(self._on_forward, with_kwargs=True)

    def detach(self) -> None:
        if self.hook_handle is not None:
            try:
                self.hook_handle.remove()
            except Exception:
                pass
            self.hook_handle = None
        self.active = None
        self._d2h.clear()

    def begin_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int,
        stride: int,
        chunk_size: int,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        store_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
        compile_lse_kernel: bool = False,
        double_buffer_slabs: bool = True,
    ) -> _ActiveBatchCapture:
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        tgt_arr = np.ascontiguousarray(target_ids, dtype=np.int32) if target_ids is not None else None
        B, T = arr.shape
        cap = _ActiveBatchCapture(
            input_ids=arr,
            seq_len=T,
            top_k=top_k,
            stride=stride,
            chunk_size=chunk_size,
            slot_idx=self._d2h.next_slot_idx(),
            target_ids=tgt_arr,
            force_include_gold=bool(force_include_gold),
            store_logz=bool(store_logz),
            logz_temperature=float(logz_temperature),
            logz_fp32=bool(logz_fp32),
            compile_lse_kernel=bool(compile_lse_kernel),
            double_buffer_slabs=bool(double_buffer_slabs),
            captured_ids=[None] * B,
            captured_lp=[None] * B,
            captured_logz=([None] * B) if store_logz else None,
            remaining=B,
        )
        self.active = cap
        return cap

    def end_batch_async(self) -> tuple[_ActiveBatchCapture, Optional[_PendingD2HBatch]]:
        """Launch non-blocking D2H into a pinned double-buffer slot on a dedicated CUDA stream."""
        cap = self.active
        self.active = None
        if cap is None:
            raise RuntimeError("end_batch_async called without an active capture")

        if cap.captured_mask_gpu is not None and cap.out_ids_gpu is not None and cap.out_lp_gpu is not None:
            pending = self._d2h.enqueue_d2h(
                cap.slot_idx,
                out_ids_gpu=cap.out_ids_gpu,
                out_lp_gpu=cap.out_lp_gpu,
                captured_mask_gpu=cap.captured_mask_gpu,
                out_logz_gpu=cap.out_logz_gpu,
            )
            return cap, pending
        return cap, None

    def end_batch(self) -> _ActiveBatchCapture:
        cap, pending = self.end_batch_async()
        B = cap.input_ids.shape[0]
        if pending is not None:
            ids_np, lp_np, logz_np, mask_np = pending.wait()
            rem = 0
            for b in range(B):
                if bool(mask_np[b]):
                    cap.captured_ids[b] = np.array(ids_np[b], copy=True)
                    cap.captured_lp[b] = np.array(lp_np[b], copy=True)
                    if cap.captured_logz is not None and logz_np is not None:
                        cap.captured_logz[b] = np.array(logz_np[b], copy=True)
                else:
                    rem += 1
            cap.remaining = rem
        return cap

    def _ensure_gpu_buffers(self, cap: _ActiveBatchCapture, device: torch.device) -> None:
        if cap.batch_ids_gpu is not None and cap.batch_ids_gpu.device == device:
            return
        B = cap.input_ids.shape[0]
        lsteps = logit_positions_per_seq(cap.seq_len, cap.stride)
        if device.type == "cuda":
            in_t = torch.from_numpy(np.ascontiguousarray(cap.input_ids, dtype=np.int32)).pin_memory()
            cap.batch_ids_gpu = in_t.to(device=device, non_blocking=True)
            if cap.target_ids is not None:
                tgt_t = torch.from_numpy(np.ascontiguousarray(cap.target_ids, dtype=np.int32)).pin_memory()
                cap.batch_tgt_gpu = tgt_t.to(device=device, non_blocking=True)
        else:
            cap.batch_ids_gpu = torch.as_tensor(cap.input_ids, dtype=torch.int32, device=device)
            if cap.target_ids is not None:
                cap.batch_tgt_gpu = torch.as_tensor(cap.target_ids, dtype=torch.int32, device=device)
        cap.batch_sigs_gpu = _gpu_seq_signatures(cap.batch_ids_gpu)
        g_ids, g_lp, g_lz, g_mask = self._d2h.acquire_gpu_slot(
            cap.slot_idx,
            batch_size=B,
            lsteps=lsteps,
            top_k=cap.top_k,
            store_logz=cap.store_logz,
            device=device,
            logz_fp32=cap.logz_fp32,
        )
        cap.out_ids_gpu = g_ids
        cap.out_lp_gpu = g_lp
        cap.out_logz_gpu = g_lz
        cap.captured_mask_gpu = g_mask

    def _on_forward(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        cap = self.active
        if cap is None:
            return

        # Extract input_ids and positions from vLLM model.forward(input_ids, positions, ...).
        in_ids_t = kwargs.get("input_ids", args[0] if len(args) >= 1 else None)
        pos_t = kwargs.get("positions", args[1] if len(args) >= 2 else None)
        if not isinstance(in_ids_t, torch.Tensor) or not isinstance(pos_t, torch.Tensor):
            return

        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            return

        # Handle multimodal MRoPE positions (shape [3, N] -> take row 0).
        pos_1d = (
            pos_t[0].reshape(-1)
            if (pos_t.ndim == 2 and pos_t.shape[0] > 0 and pos_t.shape[0] <= 4)
            else pos_t.reshape(-1)
        )
        ids_1d = in_ids_t.reshape(-1)

        n_tok = min(int(ids_1d.shape[0]), int(pos_1d.shape[0]), int(hidden.shape[0]))
        T = cap.seq_len
        if n_tok < T:
            return

        device = hidden.device
        self._ensure_gpu_buffers(cap, device)
        assert cap.batch_ids_gpu is not None
        assert cap.batch_sigs_gpu is not None
        assert cap.captured_mask_gpu is not None
        assert cap.out_ids_gpu is not None
        assert cap.out_lp_gpu is not None

        pos_slice = pos_1d[:n_tok]
        ids_slice = ids_1d[:n_tok].to(dtype=torch.int32)

        # Zero-sync fast-path for contiguous full-batch prefill (enable_chunked_prefill=False):
        # avoids both `.item()` and full-length `torch.nonzero` syncs when n_tok == B * T.
        B = cap.input_ids.shape[0]
        cand_valid_mask: Optional[torch.Tensor] = None
        if n_tok == B * T:
            valid_starts = torch.arange(0, n_tok, T, device=device, dtype=torch.long)
            cand_valid_mask = (pos_slice[valid_starts] == 0) & (pos_slice[valid_starts + (T - 1)] == (T - 1))
        else:
            # General GPU-side prefill span discovery.
            starts = torch.nonzero(pos_slice == 0, as_tuple=False).squeeze(-1)
            if starts.numel() == 0:
                return
            ends = starts + T
            in_bounds = ends <= n_tok
            safe_end_idx = (ends - 1).clamp(max=n_tok - 1)
            is_full_prefill = in_bounds & (pos_slice[safe_end_idx] == (T - 1))
            if starts.numel() > 1:
                no_overlap = torch.ones_like(is_full_prefill)
                no_overlap[:-1] = starts[1:] >= ends[:-1]
                is_full_prefill = is_full_prefill & no_overlap

            valid_starts = starts[is_full_prefill]
            if valid_starts.numel() == 0:
                return

        # Gather candidate [M, T] token IDs on GPU and match against batch sequences on GPU.
        t_offsets = torch.arange(T, device=device, dtype=torch.long)
        cand_ids = ids_slice[valid_starts.unsqueeze(1) + t_offsets.unsqueeze(0)]  # [M, T]
        cand_sigs = _gpu_seq_signatures(cand_ids)  # [M, 4]

        # Signature pre-filter [M, B] -> vectorized 1-to-1 exact match on GPU (zero .item() syncs).
        sig_eq = (cand_sigs.unsqueeze(1) == cap.batch_sigs_gpu.unsqueeze(0)).all(dim=-1)  # [M, B]
        avail_eq = sig_eq & (~cap.captured_mask_gpu.unsqueeze(0))
        if cand_valid_mask is not None:
            avail_eq = avail_eq & cand_valid_mask.unsqueeze(1)

        matched_starts, matched_b = _match_candidates_gpu(
            valid_starts, cand_ids, avail_eq, cap.batch_ids_gpu, cap.captured_mask_gpu
        )
        if matched_starts is None or matched_b is None:
            return

        n_matched = matched_starts.shape[0]

        assert self.compute_logits_fn is not None
        step_offsets = torch.arange(0, T, cap.stride, device=device, dtype=torch.long)
        lsteps = step_offsets.shape[0]
        gather_idx = (matched_starts.unsqueeze(1) + step_offsets.unsqueeze(0)).reshape(-1)
        h_batch = hidden[gather_idx]  # [n_matched * lsteps, D]

        tgt_batch: Optional[torch.Tensor] = None
        if cap.force_include_gold and cap.batch_tgt_gpu is not None:
            tgt_batch = cap.batch_tgt_gpu[matched_b][:, 0:T:cap.stride].reshape(-1)

        topk_res = chunked_lm_head_topk(
            h_batch,
            self.compute_logits_fn,
            top_k=cap.top_k,
            stride=1,  # already strided via step_offsets
            chunk_size=cap.chunk_size,
            targets=tgt_batch,
            force_include_gold=cap.force_include_gold,
            return_logz=cap.store_logz,
            logz_temperature=cap.logz_temperature,
            logz_fp32=cap.logz_fp32,
            compile_lse_kernel=cap.compile_lse_kernel,
            double_buffer_slabs=cap.double_buffer_slabs,
        )
        if cap.store_logz:
            ids_gpu, lp_gpu, lz_gpu = topk_res  # type: ignore[misc]
            assert cap.out_logz_gpu is not None
            cap.out_logz_gpu[matched_b] = lz_gpu.view(n_matched, lsteps)
        else:
            ids_gpu, lp_gpu = topk_res  # type: ignore[misc]

        cap.out_ids_gpu[matched_b] = ids_gpu.view(n_matched, lsteps, cap.top_k)
        cap.out_lp_gpu[matched_b] = lp_gpu.view(n_matched, lsteps, cap.top_k)
        cap.captured_mask_gpu[matched_b] = True


_GLOBAL_VLLM_COLLECTOR = _VLLMHookCollector()


def _install_global_vllm_hook(model: nn.Module) -> str:
    """Top-level function passed to `llm.apply_model` so it is picklable if needed."""
    _GLOBAL_VLLM_COLLECTOR.attach(model)
    return type(model).__name__


class VLLMInProcessHookExtractor:
    """Zero-HTTP, zero-JSON GPU-native top-K extractor using vLLM v1 in-process forward hook."""

    def __init__(
        self,
        model: str,
        *,
        tokenizer: str = "",
        seq_len: int = 2048,
        max_model_len: int = 0,
        max_num_batched_tokens: int = 131072,
        max_num_seqs: int = 0,
        gpu_memory_utilization: float = 0.90,
        enforce_eager: bool = False,
        quantization: str = "",
        dtype: str = "auto",
        kv_cache_dtype: str = "auto",
        language_model_only: bool = True,
        nvfp4_moe_backend: str = "auto",
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        lm_head_chunk_size: int = 0,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        compile_lse_kernel: bool = False,
        double_buffer_slabs: bool = True,
    ) -> None:
        if tensor_parallel_size != 1:
            raise ValueError(
                "vllm-hook backend requires --tensor-parallel-size 1 with "
                "VLLM_ENABLE_V1_MULTIPROCESSING=0 so the forward hook runs in-process."
            )
        # Must be set before vllm imports its v1 engine client.
        configure_blackwell_nvfp4_env(
            in_process=True,
            nvfp4_moe_backend=nvfp4_moe_backend,
            is_nvfp4=is_nvfp4_model(model, quantization),
        )

        from vllm import LLM, SamplingParams
        try:
            from vllm.engine.arg_utils import EngineArgs
        except Exception:
            EngineArgs = None  # type: ignore[assignment]

        self._SamplingParams = SamplingParams
        self.model_name = model
        self.quantization = quantization
        self.compile_lse_kernel = bool(compile_lse_kernel)
        self.double_buffer_slabs = bool(double_buffer_slabs)

        llm_kwargs = build_vllm_engine_kwargs(
            model,
            tokenizer=tokenizer,
            seq_len=seq_len,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            quantization=quantization,
            dtype=dtype,
            kv_cache_dtype=kv_cache_dtype,
            language_model_only=language_model_only,
            enable_chunked_prefill=False,
            tensor_parallel_size=1,
            trust_remote_code=trust_remote_code,
        )
        llm_kwargs = filter_supported_vllm_kwargs(llm_kwargs, LLM.__init__, EngineArgs)
        self.llm_kwargs = dict(llm_kwargs)

        self.llm = LLM(**llm_kwargs)
        self.model_cls_name = self.llm.apply_model(_install_global_vllm_hook)
        self.lm_head_chunk_size = (
            int(lm_head_chunk_size)
            if int(lm_head_chunk_size) > 0
            else auto_lm_head_chunk_size(vocab_size=vocab_size)
        )
        self._sampling_params = self._SamplingParams(
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=None,
        )

    def extract_batch_async(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        return_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
    ) -> Callable[[], tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Run prefill on GPU and launch non-blocking D2H into a pinned double-buffer slot.

        Returns a zero-arg `.wait()` callable so the caller can launch the next batch's
        prefill while the previous batch's D2H transfer completes on the copy stream.
        """
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        B = arr.shape[0]
        _GLOBAL_VLLM_COLLECTOR.begin_batch(
            arr,
            top_k=top_k,
            stride=stride,
            chunk_size=self.lm_head_chunk_size,
            target_ids=target_ids,
            force_include_gold=force_include_gold,
            store_logz=return_logz,
            logz_temperature=logz_temperature,
            logz_fp32=logz_fp32,
            compile_lse_kernel=self.compile_lse_kernel,
            double_buffer_slabs=self.double_buffer_slabs,
        )
        try:
            prompts = [{"prompt_token_ids": row.tolist()} for row in arr]
            self.llm.generate(prompts, self._sampling_params, use_tqdm=False)
            _, pending = _GLOBAL_VLLM_COLLECTOR.end_batch_async()
        except BaseException:
            _GLOBAL_VLLM_COLLECTOR.active = None
            raise

        def _finalize() -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
            if pending is None:
                raise RuntimeError(
                    f"vLLM hook missed {B}/{B} sequences (no forward hook fired). "
                    f"Try --enforce-eager or reduce --batch-size so B*T <= --max-num-batched-tokens."
                )
            ids_np, lp_np, logz_np, mask_np = pending.wait()
            if not bool(mask_np.all()):
                missing = [int(i) for i in range(B) if not bool(mask_np[i])]
                raise RuntimeError(
                    f"vLLM hook missed {len(missing)}/{B} sequences (indices={missing[:8]}). "
                    f"Try --enforce-eager or reduce --batch-size so B*T <= --max-num-batched-tokens."
                )
            if return_logz:
                assert logz_np is not None
                return ids_np, lp_np, logz_np
            return ids_np, lp_np

        return _finalize

    def extract_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        return_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        wait_fn = self.extract_batch_async(
            input_ids,
            top_k=top_k,
            stride=stride,
            target_ids=target_ids,
            force_include_gold=force_include_gold,
            return_logz=return_logz,
            logz_temperature=logz_temperature,
            logz_fp32=logz_fp32,
        )
        res = wait_fn()
        # Copy out of the reusable pinned slot so synchronous callers own their buffers.
        if return_logz:
            ids_np, lp_np, lz_np = res  # type: ignore[misc]
            return np.array(ids_np, copy=True), np.array(lp_np, copy=True), np.array(lz_np, copy=True)
        ids_np, lp_np = res  # type: ignore[misc]
        return np.array(ids_np, copy=True), np.array(lp_np, copy=True)

    def close(self) -> None:
        _GLOBAL_VLLM_COLLECTOR.detach()
        llm = getattr(self, "llm", None)
        if llm is not None:
            try:
                engine = getattr(llm, "llm_engine", None)
                engine_core = getattr(engine, "engine_core", None) if engine is not None else None
                if engine_core is not None and callable(getattr(engine_core, "shutdown", None)):
                    engine_core.shutdown()
            except Exception:
                pass
            del self.llm
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class VLLMPromptLogprobsExtractor:
    """In-process vLLM fallback using `prompt_logprobs=K` (zero HTTP/JSON, slower than hook)."""

    def __init__(
        self,
        model: str,
        *,
        tokenizer: str = "",
        seq_len: int = 1024,
        max_model_len: int = 0,
        max_num_batched_tokens: int = 65536,
        max_num_seqs: int = 0,
        gpu_memory_utilization: float = 0.90,
        enforce_eager: bool = True,
        quantization: str = "",
        dtype: str = "auto",
        kv_cache_dtype: str = "auto",
        language_model_only: bool = True,
        nvfp4_moe_backend: str = "auto",
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        max_logprobs: int = 16,
    ) -> None:
        configure_blackwell_nvfp4_env(
            in_process=False,
            nvfp4_moe_backend=nvfp4_moe_backend,
            is_nvfp4=is_nvfp4_model(model, quantization),
        )
        from vllm import LLM, SamplingParams
        try:
            from vllm.engine.arg_utils import EngineArgs
        except Exception:
            EngineArgs = None  # type: ignore[assignment]

        self._SamplingParams = SamplingParams
        self.model_name = model
        llm_kwargs = build_vllm_engine_kwargs(
            model,
            tokenizer=tokenizer,
            seq_len=seq_len,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            quantization=quantization,
            dtype=dtype,
            kv_cache_dtype=kv_cache_dtype,
            language_model_only=language_model_only,
            enable_chunked_prefill=False,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=trust_remote_code,
            max_logprobs=max_logprobs,
        )
        llm_kwargs = filter_supported_vllm_kwargs(llm_kwargs, LLM.__init__, EngineArgs)
        self.llm_kwargs = dict(llm_kwargs)
        self.llm = LLM(**llm_kwargs)

    def extract_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        B, T = arr.shape
        lsteps = logit_positions_per_seq(T, stride)
        # Append one dummy tail token so prompt_logprobs[1..T] covers all T positions.
        prompts = [{"prompt_token_ids": row.tolist() + [0]} for row in arr]
        sp = self._SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=int(top_k))
        outputs = self.llm.generate(prompts, sp, use_tqdm=False)

        out_ids = np.zeros((B, lsteps, top_k), dtype=np.int32)
        out_lp = np.full((B, lsteps, top_k), -1e4, dtype=np.float16)
        for b, req_out in enumerate(outputs):
            plp = req_out.prompt_logprobs
            if plp is None or len(plp) < T + 1:
                raise RuntimeError(f"vLLM prompt_logprobs missing or short for seq {b}")
            for out_idx, t in enumerate(range(0, T, stride)):
                entry = plp[t + 1]
                if not entry:
                    continue
                items = sorted(
                    ((int(tid), float(obj.logprob)) for tid, obj in entry.items()),
                    key=lambda kv: (-kv[1], kv[0]),
                )[:top_k]
                for k_i, (tid, lp) in enumerate(items):
                    out_ids[b, out_idx, k_i] = tid
                    out_lp[b, out_idx, k_i] = np.float16(lp)
        return out_ids, out_lp

    def close(self) -> None:
        llm = getattr(self, "llm", None)
        if llm is not None:
            try:
                engine = getattr(llm, "llm_engine", None)
                engine_core = getattr(engine, "engine_core", None) if engine is not None else None
                if engine_core is not None and callable(getattr(engine_core, "shutdown", None)):
                    engine_core.shutdown()
            except Exception:
                pass
            del self.llm
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class HFChunkedExtractor:
    """Direct PyTorch/HF extractor using `chunked_lm_head_topk` (fallback & CPU testing)."""

    def __init__(
        self,
        model: nn.Module | str,
        *,
        teacher_dtype: str = "bf16",
        device: str | torch.device = "auto",
        lm_head_chunk_size: int = 1024,
        attn_implementation: str = "sdpa",
        double_buffer_slabs: bool = True,
    ) -> None:
        from train_kd import (
            _build_teacher_autocast_ctx,
            _resolve_teacher_backbone_and_head,
            load_teacher_model,
        )

        if isinstance(device, str):
            self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        else:
            self.device = device

        if isinstance(model, nn.Module):
            self.model = model.to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        else:
            self.model = load_teacher_model(
                model,
                teacher_dtype=teacher_dtype,
                device=self.device,
                attn_implementation=attn_implementation,
            )
        self.lm_head_chunk_size = int(lm_head_chunk_size)
        self.double_buffer_slabs = bool(double_buffer_slabs)
        self._resolved = _resolve_teacher_backbone_and_head(self.model)
        self._autocast_ctx = _build_teacher_autocast_ctx(
            self.model, teacher_dtype, self.device.type == "cuda"
        )
        self._d2h = _PinnedDoubleBuffer(num_slots=2)

    def _run_forward_gpu(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        return_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.device.type == "cuda":
            in_h = torch.from_numpy(np.ascontiguousarray(input_ids, dtype=np.int64)).pin_memory()
            x = in_h.to(device=self.device, non_blocking=True)
            if target_ids is not None:
                tgt_h = torch.from_numpy(np.ascontiguousarray(target_ids, dtype=np.int64)).pin_memory()
                tgt_t: Optional[torch.Tensor] = tgt_h.to(device=self.device, non_blocking=True)
            else:
                tgt_t = None
        else:
            x = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
            tgt_t = (
                torch.as_tensor(target_ids, dtype=torch.long, device=self.device)
                if target_ids is not None
                else None
            )
        with torch.inference_mode(), self._autocast_ctx():
            if self._resolved is not None:
                backbone, lm_head = self._resolved
                try:
                    base_out = backbone(input_ids=x, use_cache=False)
                except TypeError:
                    base_out = backbone(input_ids=x)
                hidden = getattr(base_out, "last_hidden_state", None)
                if hidden is None and isinstance(base_out, (tuple, list)):
                    hidden = base_out[0]
                assert isinstance(hidden, torch.Tensor)
                res = chunked_lm_head_topk(
                    hidden,
                    lm_head,
                    top_k=top_k,
                    stride=stride,
                    chunk_size=self.lm_head_chunk_size,
                    targets=tgt_t,
                    force_include_gold=force_include_gold,
                    return_logz=return_logz,
                    logz_temperature=logz_temperature,
                    logz_fp32=logz_fp32,
                    double_buffer_slabs=self.double_buffer_slabs,
                )
            else:
                try:
                    out = self.model(input_ids=x, use_cache=False)
                except TypeError:
                    out = self.model(input_ids=x)
                logits = out.logits if hasattr(out, "logits") else out
                B_sz, T_sz, _V_sz = logits.shape
                res = chunked_lm_head_topk(
                    logits,
                    lambda h: h,
                    top_k=top_k,
                    stride=stride,
                    chunk_size=max(1, B_sz * T_sz),
                    targets=tgt_t,
                    force_include_gold=force_include_gold,
                    return_logz=return_logz,
                    logz_temperature=logz_temperature,
                    logz_fp32=logz_fp32,
                    double_buffer_slabs=self.double_buffer_slabs,
                )
        if return_logz:
            ids_t, lp_t, lz_t = res  # type: ignore[misc]
            return ids_t, lp_t, lz_t
        ids_t, lp_t = res  # type: ignore[misc]
        return ids_t, lp_t, None

    def extract_batch_async(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        return_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
    ) -> Callable[[], tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """[K5] Run HF forward + chunked top-K+LSE and enqueue non-blocking D2H on a copy stream."""
        ids_t, lp_t, lz_t = self._run_forward_gpu(
            input_ids,
            top_k=top_k,
            stride=stride,
            target_ids=target_ids,
            force_include_gold=force_include_gold,
            return_logz=return_logz,
            logz_temperature=logz_temperature,
            logz_fp32=logz_fp32,
        )
        B = ids_t.shape[0]
        mask_t = torch.ones((B,), dtype=torch.bool, device=ids_t.device)
        slot_idx = self._d2h.next_slot_idx()
        pending = self._d2h.enqueue_d2h(
            slot_idx,
            out_ids_gpu=ids_t,
            out_lp_gpu=lp_t,
            captured_mask_gpu=mask_t,
            out_logz_gpu=lz_t if return_logz else None,
        )

        def _finalize() -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
            ids_np, lp_np, logz_np, _mask_np = pending.wait()
            if return_logz:
                assert logz_np is not None
                return ids_np, lp_np, logz_np
            return ids_np, lp_np

        return _finalize

    def extract_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
        target_ids: Optional[np.ndarray] = None,
        force_include_gold: bool = False,
        return_logz: bool = False,
        logz_temperature: float = 1.0,
        logz_fp32: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        wait_fn = self.extract_batch_async(
            input_ids,
            top_k=top_k,
            stride=stride,
            target_ids=target_ids,
            force_include_gold=force_include_gold,
            return_logz=return_logz,
            logz_temperature=logz_temperature,
            logz_fp32=logz_fp32,
        )
        res = wait_fn()
        if return_logz:
            ids_np, lp_np, lz_np = res  # type: ignore[misc]
            return np.array(ids_np, copy=True), np.array(lp_np, copy=True), np.array(lz_np, copy=True)
        ids_np, lp_np = res  # type: ignore[misc]
        return np.array(ids_np, copy=True), np.array(lp_np, copy=True)

    def close(self) -> None:
        self._d2h.clear()


def _input_shard_stem(path: Path) -> str:
    name = path.name
    if name.endswith(".bin.zst"):
        return name[:-8]
    if name.endswith(".bin"):
        return name[:-4]
    return path.stem


def _collect_manifest_val_paths(root_dir: Path) -> set[Path]:
    """Return resolved validation shard paths declared in `<root_dir>/manifest.json` (if any)."""
    manifest_file = root_dir / "manifest.json"
    if not manifest_file.is_file():
        return set()
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(data, dict):
        return set()

    val_paths: set[Path] = set()

    def _add_entry(raw: Any) -> None:
        fp: Optional[str] = None
        if isinstance(raw, str):
            fp = raw
        elif isinstance(raw, dict):
            cand = raw.get("path") or raw.get("file") or raw.get("filename") or raw.get("name")
            if isinstance(cand, str):
                fp = cand
        if not fp:
            return
        cand_p = Path(fp)
        resolved = cand_p.resolve() if cand_p.is_absolute() else (root_dir / cand_p).resolve()
        val_paths.add(resolved)
        if resolved.name.lower().endswith(".zst"):
            val_paths.add(resolved.with_name(resolved.name[:-4]))
        elif resolved.name.lower().endswith(".bin"):
            val_paths.add(resolved.with_name(resolved.name + ".zst"))

    for key in ("val_shards", "validation_shards", "val"):
        entries = data.get(key)
        if isinstance(entries, list):
            for entry in entries:
                _add_entry(entry)

    shards = data.get("shards")
    if isinstance(shards, list):
        for entry in shards:
            if isinstance(entry, str):
                cand_p = Path(entry)
                resolved = cand_p.resolve() if cand_p.is_absolute() else (root_dir / cand_p).resolve()
                if _is_val_stem(_input_shard_stem(resolved)):
                    _add_entry(entry)
                continue
            if not isinstance(entry, dict):
                continue
            raw_split = entry.get("split")
            split = str(raw_split).strip().lower() if raw_split is not None else ""
            if split in ("val", "valid", "validation", "dev") or bool(entry.get("is_val", False)):
                _add_entry(entry)
            elif split == "":
                cand = entry.get("path") or entry.get("file") or entry.get("filename") or entry.get("name")
                if isinstance(cand, str) and _is_val_stem(_input_shard_stem(Path(cand))):
                    _add_entry(entry)

    return val_paths


def _has_explicit_val_shards(data_path: str | Path) -> bool:
    """Return True if `data_path` directory or manifest declares/contains explicit validation shards."""
    p = Path(data_path)
    if p.is_file() and p.suffix.lower() == ".json":
        manifest_vals = _collect_manifest_val_paths(p.parent)
        return any(vp.is_file() for vp in manifest_vals)
    if not p.is_dir():
        return False
    manifest_vals = _collect_manifest_val_paths(p)
    if any(vp.is_file() for vp in manifest_vals):
        return True
    for pattern in ("*.bin", "*.bin.zst"):
        for f in p.rglob(pattern):
            if f.is_file() and _is_val_stem(_input_shard_stem(f)):
                return True
    return False


def _discover_from_manifest_file(manifest_path: Path) -> list[Path]:
    """Resolve training `.bin` / `.bin.zst` shards from a manifest JSON (Schema A/B/C), excluding val."""
    base_dir = manifest_path.parent
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest {manifest_path} root must be a JSON object")
    excluded_vals = _collect_manifest_val_paths(base_dir)
    out: list[Path] = []
    seen: set[Path] = set()

    def _add_train(raw: Any) -> None:
        fp: Optional[str] = None
        if isinstance(raw, str):
            fp = raw
        elif isinstance(raw, dict):
            cand = raw.get("path") or raw.get("file") or raw.get("filename") or raw.get("name")
            if isinstance(cand, str):
                fp = cand
        if not fp:
            return
        cand_p = Path(fp)
        resolved = cand_p.resolve() if cand_p.is_absolute() else (base_dir / cand_p).resolve()
        if not resolved.exists():
            # Fallback between .bin and .bin.zst siblings if manifest lists one form.
            if resolved.name.lower().endswith(".zst"):
                alt = resolved.with_name(resolved.name[:-4])
                if alt.exists():
                    resolved = alt.resolve()
            elif resolved.name.lower().endswith(".bin"):
                alt = resolved.with_name(resolved.name + ".zst")
                if alt.exists():
                    resolved = alt.resolve()
        if not resolved.is_file():
            return
        if resolved in excluded_vals or _is_val_stem(_input_shard_stem(resolved)):
            return
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)

    if "sources" in data and isinstance(data["sources"], list):
        for entry in data["sources"]:
            if isinstance(entry, dict):
                for item in entry.get("shards", entry.get("files", [])):
                    _add_train(item)
    elif "shards" in data and isinstance(data["shards"], list):
        for item in data["shards"]:
            if isinstance(item, dict):
                raw_split = item.get("split")
                split = str(raw_split).strip().lower() if raw_split is not None else ""
                if split in ("val", "valid", "validation", "dev") or bool(item.get("is_val", False)):
                    continue
            _add_train(item)
    elif "train" in data and isinstance(data["train"], list):
        for item in data["train"]:
            _add_train(item)

    if not out:
        raise FileNotFoundError(f"No training .bin or .bin.zst shards found in manifest {manifest_path}")
    return out


def discover_input_token_shards(data_path: str | Path) -> list[Path]:
    """Discover pre-tokenized `.bin` or `.bin.zst` training shards in sorted order (excluding val shards)."""
    p = Path(data_path)
    if p.is_file():
        if p.suffix.lower() == ".json":
            return _discover_from_manifest_file(p.resolve())
        return [p.resolve()]
    if not p.is_dir():
        raise FileNotFoundError(f"Input token shard path not found: {data_path!r}")
    manifest_file = p / "manifest.json"
    if manifest_file.is_file():
        try:
            return _discover_from_manifest_file(manifest_file.resolve())
        except FileNotFoundError:
            pass
    excluded_vals = _collect_manifest_val_paths(p)

    def _is_train_shard(f: Path) -> bool:
        if not f.is_file():
            return False
        res = f.resolve()
        if res in excluded_vals:
            return False
        if _is_val_stem(_input_shard_stem(f)):
            return False
        return True

    # Collect both .bin and .bin.zst shards, preferring .bin when both exist for the same stem.
    by_stem: dict[tuple[Path, str], Path] = {}
    for f in sorted(p.rglob("*.bin.zst")):
        if _is_train_shard(f):
            rf = f.resolve()
            by_stem[(rf.parent, _input_shard_stem(rf))] = rf
    for f in sorted(p.rglob("*.bin")):
        if _is_train_shard(f):
            rf = f.resolve()
            by_stem[(rf.parent, _input_shard_stem(rf))] = rf
    shards = sorted(by_stem.values())
    if shards:
        return shards
    raise FileNotFoundError(f"No training .bin or .bin.zst shards found in {data_path!r}")


def load_input_token_shard(path: Path) -> np.ndarray:
    """Load a uint32 `.bin` or `.bin.zst` token shard into a 1D int32 numpy array."""
    if path.name.endswith(".zst"):
        raw = _zstd_decompress_bytes(path.read_bytes())
        if len(raw) == 0 or (len(raw) % 4) != 0:
            raise ValueError(f"Invalid decompressed uint32 shard {path}: {len(raw)} bytes")
        return np.frombuffer(raw, dtype="<u4").astype(np.int32, copy=False)
    arr = np.memmap(path, dtype=np.uint32, mode="r")
    return np.asarray(arr, dtype=np.int32)


def pack_token_sequences(tokens_1d: np.ndarray, seq_len: int) -> np.ndarray:
    """Slice a 1D token array into contiguous `(num_seqs, seq_len + 1)` int32 sequences."""
    span = seq_len + 1
    n_seqs = int(tokens_1d.shape[0]) // span
    if n_seqs <= 0:
        return np.empty((0, span), dtype=np.int32)
    return np.ascontiguousarray(tokens_1d[: n_seqs * span].reshape(n_seqs, span), dtype=np.int32)


def _output_shard_name(input_path: Path, input_root: Optional[Path] = None) -> str:
    stem = _input_shard_stem(input_path)
    if input_root is not None:
        try:
            rel_parent = input_path.resolve().parent.relative_to(Path(input_root).resolve())
            if rel_parent != Path(".") and rel_parent.parts:
                prefix = "__".join(rel_parent.parts)
                return f"{prefix}__{stem}.logits.zst"
        except ValueError:
            pass
    return f"{stem}.logits.zst"


def _run_upload_hook(upload_cmd: str, shard_path: Path, delete_after_upload: bool = False) -> None:
    cmd_str = upload_cmd.replace("{path}", shlex.quote(str(shard_path)))
    if "{path}" not in upload_cmd:
        cmd_str = f"{upload_cmd} {shlex.quote(str(shard_path))}"
    proc = subprocess.run(cmd_str, shell=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Upload hook failed (rc={proc.returncode}) for {shard_path}: {cmd_str}")
    if delete_after_upload:
        shard_path.unlink(missing_ok=True)


def _sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _LogitManifestTracker:
    """Thread-safe atomic `manifest.json` writer for permanent, reusable teacher logit archives."""

    def __init__(
        self,
        out_dir: Path,
        *,
        teacher: str,
        quantization: str,
        vocab_size: int,
        seq_len: int,
        stride: int,
        top_k: int,
        gold_included: bool,
        has_logz: bool,
        logz_temperature: float,
        val_reserve_tokens: int = 0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.manifest_path = self.out_dir / "manifest.json"
        self.teacher = str(teacher)
        self.quantization = str(quantization)
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self.top_k = int(top_k)
        self.gold_included = bool(gold_included)
        self.has_logz = bool(has_logz)
        self.logz_temperature = float(logz_temperature)
        self.val_reserve_tokens = max(0, int(val_reserve_tokens))
        self._loaded_val_reserve_tokens: Optional[int] = None
        self._lock = threading.Lock()
        self._shards: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        raw_val_reserve = data.get("val_reserve_tokens")
        if raw_val_reserve is not None:
            try:
                self._loaded_val_reserve_tokens = max(0, int(raw_val_reserve))
            except (TypeError, ValueError):
                self._loaded_val_reserve_tokens = None
        raw_shards = data.get("shards")
        if isinstance(raw_shards, list):
            for entry in raw_shards:
                if isinstance(entry, dict) and isinstance(entry.get("filename"), str):
                    self._shards[entry["filename"]] = dict(entry)
        elif isinstance(raw_shards, dict):
            for fname, entry in raw_shards.items():
                if isinstance(entry, dict):
                    e = dict(entry)
                    e.setdefault("filename", str(fname))
                    self._shards[str(fname)] = e

    def record_shard(
        self,
        path: Path,
        hdr: Any,
        *,
        raw_bytes: Optional[int] = None,
        compressed_bytes: Optional[int] = None,
        sha256: Optional[str] = None,
        truncated: bool = False,
        expected_full_seqs: Optional[int] = None,
        uploaded: Optional[bool] = None,
        val_reserve_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        fname = path.name
        comp_sz = int(compressed_bytes) if compressed_bytes is not None else int(path.stat().st_size)
        if not sha256:
            sha256 = _sha256_file(path)
        eff_val_reserve = (
            self.val_reserve_tokens
            if val_reserve_tokens is None
            else max(0, int(val_reserve_tokens))
        )
        entry: dict[str, Any] = {
            "filename": fname,
            "format_version": int(hdr.version),
            "teacher": str(hdr.teacher),
            "quantization": self.quantization,
            "vocab_size": int(hdr.vocab_size),
            "seq_len": int(hdr.seq_len),
            "stride": int(hdr.stride),
            "top_k": int(hdr.top_k),
            "gold_included": bool(hdr.gold_included),
            "has_logz": bool(hdr.has_logz),
            "logz_fp32": bool(getattr(hdr, "logz_fp32", False)),
            "logz_temperature": self.logz_temperature,
            "val_reserve_tokens": eff_val_reserve,
            "num_seqs": int(hdr.num_seqs),
            "num_tokens": int(hdr.num_tokens),
            "num_logit_positions": int(hdr.num_logit_positions),
            "compressed_bytes": comp_sz,
            "sha256": sha256,
            "truncated": bool(truncated),
        }
        if expected_full_seqs is not None:
            entry["expected_full_seqs"] = int(expected_full_seqs)
        if uploaded is not None:
            entry["uploaded"] = bool(uploaded)
        if raw_bytes is not None:
            entry["raw_bytes"] = int(raw_bytes)
        with self._lock:
            self._shards[fname] = entry
            self._flush_unlocked()
        return entry

    def mark_uploaded(self, path: Path, uploaded: bool = True) -> None:
        fname = path.name
        with self._lock:
            entry = self._shards.get(fname)
            if entry is not None:
                entry["uploaded"] = bool(uploaded)
                self._flush_unlocked()

    def is_uploaded(self, path: Path) -> bool:
        with self._lock:
            entry = self._shards.get(path.name)
            if entry is None:
                return False
            return bool(entry.get("uploaded", False))

    def is_truncated(self, path: Path) -> bool:
        with self._lock:
            entry = self._shards.get(path.name)
            if entry is None:
                return False
            return bool(entry.get("truncated", False))

    def verify_resumed_shard(
        self, path: Path, hdr: Any, *, shard_idx: Optional[int] = None
    ) -> tuple[bool, Optional[str]]:
        """Verify manifest metadata (logz_temperature, val_reserve_tokens, quantization, sha256) before reusing a shard."""
        with self._lock:
            existing = self._shards.get(path.name)
            existing_copy = dict(existing) if existing is not None else None
            loaded_val_reserve = self._loaded_val_reserve_tokens
        check_val_reserve = shard_idx is None or shard_idx == 0
        expected_val_reserve = self.val_reserve_tokens if check_val_reserve else 0
        if existing_copy is None:
            if self.has_logz and abs(self.logz_temperature - 1.0) > 1e-4:
                return (
                    False,
                    f"no manifest entry for {path.name} to verify logz_temperature={self.logz_temperature}",
                )
            if check_val_reserve and expected_val_reserve > 0:
                return (
                    False,
                    f"no manifest entry for {path.name} to verify val_reserve_tokens={expected_val_reserve}",
                )
            return True, None
        if bool(existing_copy.get("truncated", False)):
            return False, "was truncated by an earlier --max-tokens cap"
        ex_quant = existing_copy.get("quantization")
        if ex_quant is not None and str(ex_quant) != self.quantization:
            return False, f"quantization mismatch ({ex_quant!r} != {self.quantization!r})"
        if self.has_logz:
            ex_t = existing_copy.get("logz_temperature")
            if ex_t is None:
                if abs(self.logz_temperature - 1.0) > 1e-4:
                    return False, f"missing logz_temperature in manifest (expected {self.logz_temperature})"
            else:
                try:
                    ex_tf = float(ex_t)
                except (TypeError, ValueError):
                    return False, f"invalid manifest logz_temperature={ex_t!r}"
                if abs(ex_tf - self.logz_temperature) > 1e-4:
                    return False, f"logz_temperature mismatch ({ex_tf} != {self.logz_temperature})"
        if check_val_reserve:
            ex_vr = existing_copy.get("val_reserve_tokens")
            if ex_vr is None:
                ex_vr = loaded_val_reserve
            if ex_vr is None:
                if expected_val_reserve > 0:
                    return (
                        False,
                        f"missing val_reserve_tokens in manifest (expected {expected_val_reserve})",
                    )
            else:
                try:
                    ex_vr_i = int(ex_vr)
                except (TypeError, ValueError):
                    return False, f"invalid manifest val_reserve_tokens={ex_vr!r}"
                if ex_vr_i != expected_val_reserve:
                    return (
                        False,
                        f"val_reserve_tokens mismatch ({ex_vr_i} != {expected_val_reserve})",
                    )
        ex_sha = existing_copy.get("sha256")
        if ex_sha:
            actual_sha = _sha256_file(path)
            if actual_sha != str(ex_sha):
                return False, f"sha256 mismatch (corrupted on disk)"
        if int(existing_copy.get("num_tokens", hdr.num_tokens)) != int(hdr.num_tokens):
            return False, f"num_tokens mismatch ({existing_copy.get('num_tokens')} != {hdr.num_tokens})"
        return True, None

    def ensure_resumed_shard(
        self, path: Path, hdr: Any, *, shard_idx: Optional[int] = None
    ) -> None:
        fname = path.name
        expected_val_reserve = self.val_reserve_tokens if (shard_idx is None or shard_idx == 0) else 0
        with self._lock:
            existing = self._shards.get(fname)
            if existing is not None:
                ex_t = existing.get("logz_temperature")
                temp_ok = (not self.has_logz) or (
                    ex_t is not None and abs(float(ex_t) - self.logz_temperature) <= 1e-4
                )
                quant_ok = str(existing.get("quantization", "")) == self.quantization
                ex_vr = existing.get("val_reserve_tokens")
                val_reserve_ok = ex_vr is not None and int(ex_vr) == expected_val_reserve
                if (
                    existing.get("sha256")
                    and int(existing.get("num_tokens", -1)) == int(hdr.num_tokens)
                    and str(existing.get("teacher", "")) == str(hdr.teacher)
                    and quant_ok
                    and temp_ok
                    and val_reserve_ok
                ):
                    return
        self.record_shard(path, hdr, val_reserve_tokens=expected_val_reserve)

    def _flush_unlocked(self) -> None:
        ordered = [self._shards[k] for k in sorted(self._shards.keys())]
        versions = sorted({int(e.get("format_version", 1)) for e in ordered})
        payload = {
            "manifest_version": 1,
            "teacher": self.teacher,
            "quantization": self.quantization,
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "stride": self.stride,
            "top_k": self.top_k,
            "gold_included": self.gold_included,
            "has_logz": self.has_logz,
            "logz_temperature": self.logz_temperature,
            "val_reserve_tokens": self.val_reserve_tokens,
            "shard_format_version": versions[-1] if versions else (2 if (self.gold_included or self.has_logz) else 1),
            "num_shards": len(ordered),
            "total_seqs": sum(int(e.get("num_seqs", 0)) for e in ordered),
            "total_tokens": sum(int(e.get("num_tokens", 0)) for e in ordered),
            "total_compressed_bytes": sum(int(e.get("compressed_bytes", 0)) for e in ordered),
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "shards": ordered,
        }
        encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        tmp = self.manifest_path.with_name(
            f"{self.manifest_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            with tmp.open("wb") as f:
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.manifest_path)
        except BaseException:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise


class _AsyncUploadWorker:
    """Dedicated background upload thread with retry+backoff so network blips never stall/crash extraction."""

    def __init__(
        self,
        cmd: str,
        delete_after: bool,
        manifest_tracker: _LogitManifestTracker,
        max_retries: int = 4,
        base_delay: float = 2.0,
    ) -> None:
        self._cmd = cmd
        self._delete_after = delete_after
        self._manifest = manifest_tracker
        self._max_retries = max(1, int(max_retries))
        self._base_delay = float(base_delay)
        self._q: queue.Queue[Optional[tuple[Path, Path]]] = queue.Queue()
        self._failed_uploads: list[tuple[Path, str]] = []
        self._thread: Optional[threading.Thread] = None
        if self._cmd:
            self._thread = threading.Thread(
                target=self._worker, name="logit-shard-uploader", daemon=True
            )
            self._thread.start()

    def _run_with_retry(self, target: Path, delete_after: bool) -> None:
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                _run_upload_hook(self._cmd, target, delete_after_upload=delete_after)
                return
            except BaseException as err:
                last_err = err
                if attempt + 1 < self._max_retries:
                    delay = min(30.0, self._base_delay * (2 ** attempt))
                    print(
                        f"[extract-upload] retry {attempt + 1}/{self._max_retries - 1} for {target.name} "
                        f"in {delay:.1f}s ({err})",
                        flush=True,
                    )
                    time.sleep(delay)
        assert last_err is not None
        raise last_err

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            shard_path, manifest_path = item
            try:
                self._run_with_retry(shard_path, delete_after=self._delete_after)
                self._manifest.mark_uploaded(shard_path, True)
            except BaseException as err:
                self._manifest.mark_uploaded(shard_path, False)
                self._failed_uploads.append((shard_path, str(err)))
                print(
                    f"[extract-upload] WARNING: failed to upload {shard_path.name} after "
                    f"{self._max_retries} attempts ({err}); marked uploaded=false in manifest.json "
                    f"for --resume retry",
                    flush=True,
                )
            else:
                try:
                    self._run_with_retry(manifest_path, delete_after=False)
                except BaseException as err:
                    self._failed_uploads.append((manifest_path, str(err)))
                    print(
                        f"[extract-upload] WARNING: shard {shard_path.name} uploaded and marked "
                        f"uploaded=true, but failed to upload {manifest_path.name} after "
                        f"{self._max_retries} attempts ({err})",
                        flush=True,
                    )
            finally:
                self._q.task_done()

    def submit(self, shard_path: Path, manifest_path: Path) -> None:
        if not self._cmd:
            return
        self._q.put((shard_path, manifest_path))

    def close(self) -> None:
        if self._thread is not None:
            self._q.put(None)
            self._q.join()
            self._thread.join(timeout=60.0)
            self._thread = None

    def __enter__(self) -> "_AsyncUploadWorker":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


class _InputShardPrefetcher:
    """Background prefetcher overlapping `.bin` / `.bin.zst` decompression with GPU extraction."""

    def __init__(
        self,
        input_shards: list[Path],
        out_root: Path,
        *,
        seq_len: int,
        resume: bool,
        expected_hdr_check: Callable[[Any], bool],
        is_truncated_check: Optional[Callable[[Path], bool]] = None,
        resume_verify_check: Optional[Callable[[Path, Any], tuple[bool, Optional[str]]]] = None,
        prefetch_shards: int = 2,
        input_root: Optional[Path] = None,
        skip_val_reserve_tokens: int = 0,
    ) -> None:
        self.input_shards = list(input_shards)
        self.out_root = Path(out_root)
        self.seq_len = int(seq_len)
        self.resume = bool(resume)
        self.expected_hdr_check = expected_hdr_check
        self.is_truncated_check = is_truncated_check
        self.resume_verify_check = resume_verify_check
        self._verify_takes_shard_idx = False
        if callable(resume_verify_check):
            try:
                self._verify_takes_shard_idx = (
                    "shard_idx" in inspect.signature(resume_verify_check).parameters
                )
            except (TypeError, ValueError):
                self._verify_takes_shard_idx = False
        self.prefetch_shards = max(0, int(prefetch_shards))
        self.input_root = Path(input_root).resolve() if input_root is not None else None
        self.skip_val_reserve_tokens = max(0, int(skip_val_reserve_tokens))
        self._stop = threading.Event()
        self._q: Optional[queue.Queue[Any]] = None
        self._thread: Optional[threading.Thread] = None

    def _prepare_one(self, shard_idx: int, in_path: Path) -> tuple[int, Path, Path, Optional[np.ndarray], Any, Optional[str]]:
        out_path = self.out_root / _output_shard_name(in_path, self.input_root)
        resume_note: Optional[str] = None
        if self.resume and out_path.exists():
            if self.is_truncated_check is not None and self.is_truncated_check(out_path):
                resume_note = (
                    f"[extract-resume] existing shard {out_path.name} was truncated by an earlier "
                    f"--max-tokens cap; regenerating"
                )
            else:
                try:
                    hdr = read_logit_shard_header(out_path)
                    if not self.expected_hdr_check(hdr):
                        resume_note = (
                            f"[extract-resume] mismatch on {out_path.name} "
                            f"(teacher={hdr.teacher!r}); regenerating"
                        )
                    elif self.resume_verify_check is not None:
                        if self._verify_takes_shard_idx:
                            ok_meta, reason = self.resume_verify_check(
                                out_path, hdr, shard_idx=shard_idx
                            )
                        else:
                            ok_meta, reason = self.resume_verify_check(out_path, hdr)
                        if ok_meta:
                            return shard_idx, in_path, out_path, None, hdr, None
                        resume_note = (
                            f"[extract-resume] invalid existing shard {out_path.name} "
                            f"({reason}); regenerating"
                        )
                    else:
                        return shard_idx, in_path, out_path, None, hdr, None
                except Exception as err:
                    resume_note = f"[extract-resume] corrupt existing shard {out_path.name} ({err}); regenerating"

        tok_1d = load_input_token_shard(in_path)
        if shard_idx == 0 and self.skip_val_reserve_tokens > 0:
            span = self.seq_len + 1
            if int(tok_1d.shape[0]) > self.skip_val_reserve_tokens + span:
                tok_1d = tok_1d[self.skip_val_reserve_tokens :]
            else:
                warnings.warn(
                    f"First shard {in_path} ({int(tok_1d.shape[0])} tokens) is too small to skip "
                    f"val reserve ({self.skip_val_reserve_tokens} tokens); keeping all tokens.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        seqs = pack_token_sequences(tok_1d, seq_len=self.seq_len)
        return shard_idx, in_path, out_path, seqs, None, resume_note

    def _worker(self) -> None:
        assert self._q is not None
        try:
            for shard_idx, in_path in enumerate(self.input_shards):
                if self._stop.is_set():
                    break
                item = self._prepare_one(shard_idx, in_path)
                while not self._stop.is_set():
                    try:
                        self._q.put(("ok", item), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as err:
            while not self._stop.is_set():
                try:
                    self._q.put(("err", err), timeout=0.1)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    self._q.put(("eof", None), timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        try:
                            self._q.get_nowait()
                        except queue.Empty:
                            pass

    def __enter__(self) -> "_InputShardPrefetcher":
        if self.prefetch_shards > 0 and len(self.input_shards) > 1:
            self._q = queue.Queue(maxsize=self.prefetch_shards)
            self._thread = threading.Thread(
                target=self._worker, name="input-shard-prefetcher", daemon=True
            )
            self._thread.start()
        return self

    def __iter__(self):
        if self._q is None:
            for shard_idx, in_path in enumerate(self.input_shards):
                yield self._prepare_one(shard_idx, in_path)
            return
        while True:
            kind, payload = self._q.get()
            if kind == "eof":
                return
            if kind == "err":
                raise payload
            yield payload

    def close(self) -> None:
        self._stop.set()
        if self._q is not None:
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _sft_default_pad_id(tokenizer: Any, vocab_size: int) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    try:
        pad_i = int(pad) if pad is not None else 248044
    except (TypeError, ValueError):
        pad_i = 248044
    if pad_i < 0 or pad_i >= int(vocab_size):
        pad_i = 0
    return pad_i


def sft_record_to_xy(
    record: dict[str, Any],
    tokenizer: Any,
    seq_len: int,
    *,
    assistant_only: bool = True,
    ignore_index: int = -100,
    pad_id: int = 0,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Encode one SFT JSONL record into right-padded `(x, target)` explicit arrays.

    Uses `train_sft.encode_sft_record` (ChatML assistant-masked encoder with raw
    MC/text replay support). `x` is right-padded with `pad_id`; `target[t]` is the
    next token only where the SFT mask supervises it, else `ignore_index (-100)`
    (which also pads the tail). Over-long conversations are truncated with the same
    turn-boundary `_truncate_sft_conversation` rule as train_sft (never a blind
    head slice). Returns None for records with no supervised target.
    """
    from train_sft import (
        _resolve_special_id,
        _truncate_sft_conversation,
        encode_sft_record,
        normalize_messages,
    )
    from config import QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID

    ids, mask = encode_sft_record(record, tokenizer, assistant_only=assistant_only)
    if not ids or len(ids) < 2:
        return None
    chunk_len = int(seq_len) + 1
    if len(ids) > chunk_len:
        first_role = None
        if isinstance(record, dict):
            is_raw = (
                ("raw_prompt" in record and "raw_completion" in record)
                or "raw_text" in record
                or (
                    "text" in record
                    and "messages" not in record
                    and "conversations" not in record
                )
            )
            if not is_raw:
                msgs = normalize_messages(record)
                if msgs:
                    first_role = str(msgs[0].get("role", "")).strip().lower()
        im_start_id = _resolve_special_id(
            tokenizer, "<|im_start|>", QWEN_IM_START_TOKEN_ID
        )
        im_end_id = _resolve_special_id(
            tokenizer, "<|im_end|>", QWEN_IM_END_TOKEN_ID
        )
        try:
            newline_ids = list(tokenizer.encode("\n", add_special_tokens=False))
        except Exception:
            newline_ids = []
        ids, mask = _truncate_sft_conversation(
            list(ids),
            list(mask),
            chunk_len,
            im_start_id,
            im_end_id=im_end_id,
            newline_ids=newline_ids,
            first_turn_role=first_role,
        )
        if not ids or not any(mask[1:]):
            return None
    n_tok = min(len(ids), int(seq_len) + 1)
    ids = [int(t) for t in ids[:n_tok]]
    mask = [bool(m) for m in mask[:n_tok]]
    if vocab_size and vocab_size > 0:
        for tok in ids:
            if tok < 0 or tok >= int(vocab_size):
                raise ValueError(
                    f"encode_sft_record produced token id {tok} outside vocab_size={vocab_size}"
                )
    x = np.full((int(seq_len),), int(pad_id), dtype=np.int32)
    y = np.full((int(seq_len),), int(ignore_index), dtype=np.int32)
    x_len = min(len(ids), int(seq_len))
    if x_len > 0:
        x[:x_len] = np.asarray(ids[:x_len], dtype=np.int32)
    n_t = min(len(ids) - 1, int(seq_len))
    if n_t > 0:
        tgt = np.asarray(ids[1 : 1 + n_t], dtype=np.int32)
        sup = np.asarray(mask[1 : 1 + n_t], dtype=bool)
        y[:n_t] = np.where(sup, tgt, np.int32(ignore_index)).astype(np.int32)
    if not bool((y != int(ignore_index)).any()):
        return None
    return x, y


def iter_sft_jsonl_sequence_shards(
    jsonl_path: str | Path,
    tokenizer: Any,
    seq_len: int,
    seqs_per_shard: int = 2048,
    *,
    assistant_only: bool = True,
    ignore_index: int = -100,
    pad_id: Optional[int] = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> Any:
    """Yield `(shard_idx, x[int32 N x T], y[int32 N x T])` from an SFT JSONL file."""
    from train_sft import encode_sft_record  # noqa: F401 (fail fast if train_sft broken)

    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT JSONL not found: {str(jsonl_path)!r}")
    if int(seq_len) <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if int(seqs_per_shard) <= 0:
        raise ValueError(f"seqs_per_shard must be > 0, got {seqs_per_shard}")
    eff_pad = (
        int(pad_id)
        if pad_id is not None
        else _sft_default_pad_id(tokenizer, int(vocab_size))
    )
    shard_idx = 0
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    seen_valid = 0
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {err}") from err
            pair = sft_record_to_xy(
                rec,
                tokenizer,
                int(seq_len),
                assistant_only=bool(assistant_only),
                ignore_index=int(ignore_index),
                pad_id=eff_pad,
                vocab_size=int(vocab_size),
            )
            if pair is None:
                continue
            seen_valid += 1
            xs.append(pair[0])
            ys.append(pair[1])
            if len(xs) >= int(seqs_per_shard):
                yield shard_idx, np.stack(xs, axis=0), np.stack(ys, axis=0)
                shard_idx += 1
                xs = []
                ys = []
    if xs:
        yield shard_idx, np.stack(xs, axis=0), np.stack(ys, axis=0)
    elif seen_valid == 0:
        raise ValueError(f"No supervised SFT records encoded from {path}")


class _SFTJsonlShardIterator:
    """Resume-aware iterator over synthetic SFT-pair shards for `extract_shards`."""

    def __init__(
        self,
        jsonl_path: str | Path,
        out_root: Path,
        *,
        tokenizer: Any,
        seq_len: int,
        seqs_per_shard: int,
        assistant_only: bool,
        vocab_size: int,
        ignore_index: int,
        resume: bool,
        expected_hdr_check: Callable[[Any], bool],
        is_truncated_check: Optional[Callable[[Path], bool]] = None,
        resume_verify_check: Optional[Callable[..., tuple[bool, Optional[str]]]] = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.out_root = Path(out_root)
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.seqs_per_shard = int(seqs_per_shard)
        self.assistant_only = bool(assistant_only)
        self.vocab_size = int(vocab_size)
        self.ignore_index = int(ignore_index)
        self.resume = bool(resume)
        self.expected_hdr_check = expected_hdr_check
        self.is_truncated_check = is_truncated_check
        self.resume_verify_check = resume_verify_check
        self._stem = self.jsonl_path.stem or "sft"
        self._gen = iter_sft_jsonl_sequence_shards(
            self.jsonl_path,
            self.tokenizer,
            self.seq_len,
            self.seqs_per_shard,
            assistant_only=self.assistant_only,
            ignore_index=self.ignore_index,
            vocab_size=self.vocab_size,
        )

    def __enter__(self) -> "_SFTJsonlShardIterator":
        return self

    def __iter__(self):
        for shard_idx, x_arr, y_arr in self._gen:
            out_path = self.out_root / f"{self._stem}_{shard_idx:06d}.logits.zst"
            in_path = Path(f"{self._stem}_{shard_idx:06d}.jsonl")
            if self.resume and out_path.exists():
                if self.is_truncated_check is not None and self.is_truncated_check(out_path):
                    pass
                else:
                    try:
                        hdr = read_logit_shard_header(out_path)
                        if self.expected_hdr_check(hdr):
                            ok = True
                            note: Optional[str] = None
                            if self.resume_verify_check is not None:
                                res = self.resume_verify_check(out_path, hdr)
                                ok, note = res[0], res[1]
                            if ok:
                                yield shard_idx, in_path, out_path, None, hdr, note
                                continue
                    except Exception:
                        pass
            yield shard_idx, in_path, out_path, (x_arr, y_arr), None, None

    def close(self) -> None:
        return None

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def extract_shards(
    extractor: Any,
    input_shards: list[Path],
    out_dir: str | Path,
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    seq_len: int = 2048,
    batch_size: int = 64,
    top_k: int = DEFAULT_TOP_K,
    stride: int = 1,
    max_tokens: int = 0,
    resume: bool = True,
    zstd_level: int = 1,
    zstd_threads: int = 4,
    max_pending: int = 2,
    prefetch_shards: int = 2,
    force_include_gold: bool = False,
    store_logz: bool = False,
    logz_temperature: float = 1.0,
    logz_fp32: Optional[bool] = None,
    max_seqs_per_shard: int = 0,
    quantization: str = "",
    upload_cmd: str = "",
    delete_after_upload: bool = False,
    input_root: Optional[Path] = None,
    skip_val_reserve_tokens: int = 0,
    sft_jsonl: Optional[str | Path] = None,
    sft_tokenizer: Any = None,
    sft_seqs_per_shard: int = 2048,
    sft_assistant_only: bool = True,
    force_explicit_targets: bool = False,
) -> dict[str, Any]:
    """Run offline extraction over `input_shards` and write compressed `.logits.zst` shards.

    Preserves all completed shards permanently (atomic `.tmp -> .logits.zst` writes +
    `manifest.json` with per-shard SHA-256 + `--resume` skipping + optional per-shard
    sync/upload hook).
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    is_sft = bool(sft_jsonl)
    eff_explicit_targets = bool(force_explicit_targets or is_sft)
    if is_sft:
        if sft_tokenizer is None:
            raise ValueError("sft_jsonl mode requires sft_tokenizer")
        if int(stride) != 1:
            raise ValueError(
                f"--sft-jsonl extracts top-k at stride=1 on supervised positions; got stride={stride}"
            )

    # Inspect extractor.extract_batch signature for optional v2 kwargs & async D2H compatibility.
    try:
        eb_params = set(inspect.signature(extractor.extract_batch).parameters.keys())
    except (TypeError, ValueError):
        eb_params = set()
    supports_gold = "force_include_gold" in eb_params and "target_ids" in eb_params
    supports_logz = "return_logz" in eb_params
    supports_logz_fp32 = "logz_fp32" in eb_params
    supports_async_d2h = callable(getattr(extractor, "extract_batch_async", None))
    unsupported_flags: list[str] = []
    if force_include_gold and not supports_gold:
        unsupported_flags.append("--force-include-gold (disable with --no-force-include-gold)")
    if store_logz and not supports_logz:
        unsupported_flags.append("--store-logz (disable with --no-store-logz)")
    if unsupported_flags:
        raise ValueError(
            f"Extractor {type(extractor).__name__} does not support requested option(s): "
            + ", ".join(unsupported_flags)
            + ". Pass the corresponding --no-* flag(s) explicitly or use --backend vllm-hook / --backend hf."
        )
    eff_gold = bool(force_include_gold and supports_gold)
    # Skip zero logZ at T=1.0: under the relative-logZ trick, logZ_1 relative to the
    # stored T=1 log-probs is identically 0, so storing it wastes 2 bytes/pos plus a
    # fp16 conversion pass. KD at T=1.0 needs no logZ (top-K logprobs are exact there).
    eff_logz = bool(
        store_logz and supports_logz and abs(float(logz_temperature) - 1.0) > 1e-6
    )
    # P1-07: default K>=32 T!=1 extraction to FP32 logZ (FLAG_LOGZ_FP32) to prevent
    # 19-39% tail-mass ULP distortion (+1% disk); explicit logz_fp32 overrides default.
    eff_logz_fp32 = bool(
        eff_logz and (bool(logz_fp32) if logz_fp32 is not None else (int(top_k) >= 32))
    )
    eff_max_seqs_per_shard, eff_max_pending, ram_warn = _resolve_extraction_ram_limits(
        top_k=top_k,
        stride=stride,
        seq_len=seq_len,
        max_seqs_per_shard=max_seqs_per_shard,
        max_pending=max_pending,
    )
    if ram_warn is not None:
        warnings.warn(ram_warn, UserWarning, stacklevel=2)
        print(f"[extract] WARNING: {ram_warn}", flush=True)
    if store_logz and supports_logz and not eff_logz:
        print(
            f"[extract] --store-logz with logz-temperature={logz_temperature}: logZ is "
            "identically zero at T=1.0 under the relative-logZ trick; skipping logZ "
            "storage (KD at T=1.0 needs none). Pass --logz-temperature != 1.0 to store it.",
            flush=True,
        )

    quant_label = infer_quantization_label(teacher, quantization or getattr(extractor, "quantization", ""))
    manifest = _LogitManifestTracker(
        out_root,
        teacher=teacher,
        quantization=quant_label,
        vocab_size=vocab_size,
        seq_len=seq_len,
        stride=stride,
        top_k=top_k,
        gold_included=eff_gold,
        has_logz=eff_logz,
        logz_temperature=logz_temperature,
        val_reserve_tokens=skip_val_reserve_tokens,
    )

    writer_ref: list[Optional[AsyncLogitShardWriter]] = [None]
    shard_trunc_meta: dict[Path, tuple[bool, int, int]] = {}
    shard_trunc_lock = threading.Lock()
    uploader = _AsyncUploadWorker(upload_cmd, delete_after_upload, manifest)

    def _on_done(path: Path, hdr: Any, raw_sz: int, comp_sz: int) -> None:
        ratio = raw_sz / max(1, comp_sz)
        precomputed_sha = writer_ref[0].get_sha256(path) if writer_ref[0] is not None else None
        with shard_trunc_lock:
            is_trunc, full_seqs, shard_val_reserve = shard_trunc_meta.pop(
                path, (False, int(hdr.num_seqs), 0)
            )
        manifest.record_shard(
            path,
            hdr,
            raw_bytes=raw_sz,
            compressed_bytes=comp_sz,
            sha256=precomputed_sha,
            truncated=is_trunc,
            expected_full_seqs=full_seqs,
            uploaded=False if upload_cmd else None,
            val_reserve_tokens=shard_val_reserve,
        )
        print(
            f"[extract-write] {path.name} | seqs={hdr.num_seqs} tok={hdr.num_tokens:,} | "
            f"{comp_sz / 1e6:.2f} MB ({ratio:.2f}x zstd)"
            f"{' [truncated]' if is_trunc else ''}",
            flush=True,
        )
        if upload_cmd:
            uploader.submit(path, manifest.manifest_path)

    total_tokens = 0
    total_supervised_tokens = 0
    total_raw_bytes = 0
    total_comp_bytes = 0
    skipped_shards = 0
    written_shards = 0
    t_start = time.perf_counter()

    def _matches_expected(hdr: Any) -> bool:
        hdr_logz_temp = getattr(hdr, "logz_temperature", None)
        temp_ok = (
            (not eff_logz)
            or hdr_logz_temp is None
            or abs(float(hdr_logz_temp) - float(logz_temperature)) <= 1e-4
        )
        return (
            hdr.teacher == teacher
            and hdr.seq_len == seq_len
            and hdr.top_k == top_k
            and hdr.stride == stride
            and hdr.vocab_size == vocab_size
            and hdr.gold_included == eff_gold
            and hdr.has_logz == eff_logz
            and bool(getattr(hdr, "logz_fp32", False)) == eff_logz_fp32
            and temp_ok
            and bool(hdr.explicit_targets) == eff_explicit_targets
        )

    eff_input_root: Optional[Path] = Path(input_root).resolve() if input_root is not None else None
    if eff_input_root is None and len(input_shards) > 1:
        parents = [p.resolve().parent for p in input_shards]
        if len(set(parents)) > 1:
            try:
                eff_input_root = Path(os.path.commonpath([str(pr) for pr in parents]))
            except ValueError:
                eff_input_root = None

    if is_sft:
        input_iter_ctx: Any = _SFTJsonlShardIterator(
            sft_jsonl,
            out_root,
            tokenizer=sft_tokenizer,
            seq_len=seq_len,
            seqs_per_shard=sft_seqs_per_shard,
            assistant_only=sft_assistant_only,
            vocab_size=vocab_size,
            ignore_index=-100,
            resume=resume,
            expected_hdr_check=_matches_expected,
            is_truncated_check=manifest.is_truncated,
            resume_verify_check=manifest.verify_resumed_shard,
        )
    else:
        input_iter_ctx = _InputShardPrefetcher(
            input_shards,
            out_root,
            seq_len=seq_len,
            resume=resume,
            expected_hdr_check=_matches_expected,
            is_truncated_check=manifest.is_truncated,
            resume_verify_check=manifest.verify_resumed_shard,
            prefetch_shards=prefetch_shards,
            input_root=eff_input_root,
            skip_val_reserve_tokens=skip_val_reserve_tokens,
        )
    with (
        uploader,
        AsyncLogitShardWriter(
            zstd_level=zstd_level,
            zstd_threads=zstd_threads,
            max_pending=eff_max_pending,
            on_shard_complete=_on_done,
        ) as writer,
        input_iter_ctx as prefetcher,
    ):
        writer_ref[0] = writer
        for shard_idx, in_path, out_path, seqs, skipped_hdr, resume_note in prefetcher:
            budget_used = total_supervised_tokens if is_sft else total_tokens
            if max_tokens > 0 and budget_used >= max_tokens:
                break

            if resume_note:
                print(resume_note, flush=True)

            if skipped_hdr is not None:
                skipped_shards += 1
                total_tokens += skipped_hdr.num_tokens
                manifest.ensure_resumed_shard(out_path, skipped_hdr, shard_idx=shard_idx)
                if upload_cmd and not manifest.is_uploaded(out_path):
                    print(
                        f"[extract-resume] retrying pending upload for {out_path.name}",
                        flush=True,
                    )
                    uploader.submit(out_path, manifest.manifest_path)
                print(
                    f"[extract-resume] skipping existing {out_path.name} "
                    f"({skipped_hdr.num_tokens:,} tok, teacher={skipped_hdr.teacher})",
                    flush=True,
                )
                continue

            if is_sft:
                x_all, y_all = seqs
                n_seqs_raw = int(x_all.shape[0])
            else:
                x_all, y_all = None, None
                n_seqs_raw = 0 if seqs is None else int(seqs.shape[0])
            if seqs is None or n_seqs_raw == 0:
                continue

            full_num_seqs = n_seqs_raw
            is_truncated = False
            sup_rows: Optional[np.ndarray] = None
            if is_sft:
                # Stage 2.5 parity: budget on REAL supervised tokens (target !=
                # ignore_index), the same basis train_kd uses, not padded positions.
                sup_rows = (y_all != -100).sum(axis=1).astype(np.int64)
            if max_tokens > 0:
                if is_sft and sup_rows is not None:
                    remaining = int(max_tokens) - int(total_supervised_tokens)
                    if remaining <= 0:
                        break
                    cum_sup = np.cumsum(sup_rows)
                    fit = int(np.searchsorted(cum_sup, remaining, side="right"))
                    if fit < 1:
                        fit = 1
                    if n_seqs_raw > fit:
                        x_all = x_all[:fit]
                        y_all = y_all[:fit]
                        sup_rows = sup_rows[:fit]
                        is_truncated = True
                else:
                    rem_seqs = max(1, (max_tokens - total_tokens + seq_len - 1) // seq_len)
                    if n_seqs_raw > rem_seqs:
                        seqs = seqs[:rem_seqs]
                        is_truncated = True

            n_seqs_total = int(x_all.shape[0]) if is_sft else int(seqs.shape[0])
            lsteps = logit_positions_per_seq(seq_len, stride)
            logz_np_dtype = np.float32 if eff_logz_fp32 else np.float16
            if (not is_sft) and eff_max_seqs_per_shard > 0 and n_seqs_total > eff_max_seqs_per_shard:
                part_ranges = [
                    (p0, min(p0 + eff_max_seqs_per_shard, n_seqs_total))
                    for p0 in range(0, n_seqs_total, eff_max_seqs_per_shard)
                ]
            else:
                part_ranges = [(0, n_seqs_total)]

            for part_idx, (part_s0, part_s1) in enumerate(part_ranges):
                if len(part_ranges) > 1:
                    base_name = out_path.name
                    if base_name.endswith(".logits.zst"):
                        part_out_path = out_path.with_name(
                            f"{base_name[:-11]}_p{part_idx:03d}.logits.zst"
                        )
                    else:
                        part_out_path = out_path.with_name(
                            f"{out_path.stem}_p{part_idx:03d}{out_path.suffix}"
                        )
                else:
                    part_out_path = out_path
                part_x_all = x_all[part_s0:part_s1] if is_sft else None
                part_y_all = y_all[part_s0:part_s1] if is_sft else None
                part_seqs = None if is_sft else seqs[part_s0:part_s1]
                part_sup_rows = sup_rows[part_s0:part_s1] if (is_sft and sup_rows is not None) else None
                n_seqs = part_s1 - part_s0

                # P1 split-shard --resume: when --max-seqs-per-shard splits an input
                # shard into *_p000..pNNN.logits.zst, probe and validate each part
                # before extracting so already-written parts are skipped cleanly.
                if resume and len(part_ranges) > 1 and part_out_path.exists():
                    part_verify_idx = 0 if (shard_idx == 0 and part_idx == 0) else max(1, shard_idx)
                    part_skip_hdr = None
                    part_resume_note: Optional[str] = None
                    if manifest.is_truncated(part_out_path):
                        part_resume_note = (
                            f"[extract-resume] existing split shard {part_out_path.name} was "
                            f"truncated by an earlier --max-tokens cap; regenerating"
                        )
                    else:
                        try:
                            cand_hdr = read_logit_shard_header(part_out_path)
                            if not _matches_expected(cand_hdr):
                                part_resume_note = (
                                    f"[extract-resume] mismatch on split shard {part_out_path.name} "
                                    f"(teacher={cand_hdr.teacher!r}); regenerating"
                                )
                            elif int(cand_hdr.num_seqs) != int(n_seqs):
                                part_resume_note = (
                                    f"[extract-resume] num_seqs mismatch on split shard {part_out_path.name} "
                                    f"({cand_hdr.num_seqs} != expected {n_seqs}); regenerating"
                                )
                            else:
                                ok_meta, reason = manifest.verify_resumed_shard(
                                    part_out_path, cand_hdr, shard_idx=part_verify_idx
                                )
                                if ok_meta:
                                    part_skip_hdr = cand_hdr
                                else:
                                    part_resume_note = (
                                        f"[extract-resume] invalid existing split shard "
                                        f"{part_out_path.name} ({reason}); regenerating"
                                    )
                        except Exception as err:
                            part_resume_note = (
                                f"[extract-resume] corrupt existing split shard "
                                f"{part_out_path.name} ({err}); regenerating"
                            )
                    if part_resume_note:
                        print(part_resume_note, flush=True)
                    if part_skip_hdr is not None:
                        skipped_shards += 1
                        total_tokens += part_skip_hdr.num_tokens
                        manifest.ensure_resumed_shard(
                            part_out_path, part_skip_hdr, shard_idx=part_verify_idx
                        )
                        if upload_cmd and not manifest.is_uploaded(part_out_path):
                            print(
                                f"[extract-resume] retrying pending upload for {part_out_path.name}",
                                flush=True,
                            )
                            uploader.submit(part_out_path, manifest.manifest_path)
                        print(
                            f"[extract-resume] skipping existing {part_out_path.name} "
                            f"({part_skip_hdr.num_tokens:,} tok, teacher={part_skip_hdr.teacher})",
                            flush=True,
                        )
                        continue

                shard_ids = np.empty((n_seqs, lsteps, top_k), dtype=np.int32)
                shard_lp = np.empty((n_seqs, lsteps, top_k), dtype=np.float16)
                shard_logz = np.empty((n_seqs, lsteps), dtype=logz_np_dtype) if eff_logz else None

                t_shard = time.perf_counter()
                t_last_prog = t_shard
                n_batches = (n_seqs + batch_size - 1) // batch_size
                prog_interval = max(1, min(32, max(1, n_batches // 8)))

                def _maybe_log_progress(batch_idx: int, done_seqs: int) -> None:
                    nonlocal t_last_prog
                    now = time.perf_counter()
                    if (batch_idx + 1) < n_batches and ((batch_idx + 1) % prog_interval == 0 or (now - t_last_prog) >= 30.0):
                        dt_so_far = max(1e-6, now - t_shard)
                        tok_so_far = done_seqs * seq_len
                        print(
                            f"[extract-prog] shard {shard_idx + 1}/{max(1, len(input_shards))} ({in_path.name}) | "
                            f"batch {batch_idx + 1}/{n_batches} ({100.0 * done_seqs / max(1, n_seqs):.1f}%) | "
                            f"{tok_so_far / dt_so_far:,.0f} tok/s",
                            flush=True,
                        )
                        t_last_prog = now

                if supports_async_d2h:
                    # Double-buffered async D2H overlap: drain batch i-1 after launching batch i.
                    pending_job: Optional[tuple[int, int, Callable[[], Any]]] = None
                    for b_idx, s0 in enumerate(range(0, n_seqs, batch_size)):
                        s1 = min(s0 + batch_size, n_seqs)
                        if is_sft:
                            assert part_x_all is not None and part_y_all is not None
                            batch_in = part_x_all[s0:s1]
                            batch_tgt = part_y_all[s0:s1]
                        else:
                            assert part_seqs is not None
                            batch_in = part_seqs[s0:s1, :-1]
                            batch_tgt = part_seqs[s0:s1, 1:]
                        eb_kwargs: dict[str, Any] = {"top_k": top_k, "stride": stride}
                        if eff_gold:
                            eb_kwargs["target_ids"] = batch_tgt
                            eb_kwargs["force_include_gold"] = True
                        if eff_logz:
                            eb_kwargs["return_logz"] = True
                            eb_kwargs["logz_temperature"] = logz_temperature
                            if supports_logz_fp32:
                                eb_kwargs["logz_fp32"] = eff_logz_fp32
                        wait_fn = extractor.extract_batch_async(batch_in, **eb_kwargs)
                        if pending_job is not None:
                            p0, p1, prev_wait = pending_job
                            prev_res = prev_wait()
                            if eff_logz:
                                b_ids, b_lp, b_lz = prev_res
                                assert shard_logz is not None
                                shard_logz[p0:p1] = b_lz
                            else:
                                b_ids, b_lp = prev_res
                            shard_ids[p0:p1] = b_ids
                            shard_lp[p0:p1] = b_lp
                        pending_job = (s0, s1, wait_fn)
                        _maybe_log_progress(b_idx, s1)
                    if pending_job is not None:
                        p0, p1, prev_wait = pending_job
                        prev_res = prev_wait()
                        if eff_logz:
                            b_ids, b_lp, b_lz = prev_res
                            assert shard_logz is not None
                            shard_logz[p0:p1] = b_lz
                        else:
                            b_ids, b_lp = prev_res
                        shard_ids[p0:p1] = b_ids
                        shard_lp[p0:p1] = b_lp
                else:
                    for b_idx, s0 in enumerate(range(0, n_seqs, batch_size)):
                        s1 = min(s0 + batch_size, n_seqs)
                        if is_sft:
                            assert part_x_all is not None and part_y_all is not None
                            batch_in = part_x_all[s0:s1]
                            batch_tgt = part_y_all[s0:s1]
                        else:
                            assert part_seqs is not None
                            batch_in = part_seqs[s0:s1, :-1]
                            batch_tgt = part_seqs[s0:s1, 1:]
                        eb_kwargs = {"top_k": top_k, "stride": stride}
                        if eff_gold:
                            eb_kwargs["target_ids"] = batch_tgt
                            eb_kwargs["force_include_gold"] = True
                        if eff_logz:
                            eb_kwargs["return_logz"] = True
                            eb_kwargs["logz_temperature"] = logz_temperature
                            if supports_logz_fp32:
                                eb_kwargs["logz_fp32"] = eff_logz_fp32
                        res = extractor.extract_batch(batch_in, **eb_kwargs)
                        if eff_logz:
                            b_ids, b_lp, b_lz = res
                            assert shard_logz is not None
                            shard_logz[s0:s1] = b_lz
                        else:
                            b_ids, b_lp = res
                        shard_ids[s0:s1] = b_ids
                        shard_lp[s0:s1] = b_lp
                        _maybe_log_progress(b_idx, s1)

                dt_shard = max(1e-6, time.perf_counter() - t_shard)
                shard_toks = n_seqs * seq_len
                total_tokens += shard_toks
                shard_sup_toks = (
                    int(part_sup_rows[:n_seqs].sum()) if (is_sft and part_sup_rows is not None) else 0
                )
                total_supervised_tokens += shard_sup_toks
                written_shards += 1
                with shard_trunc_lock:
                    shard_trunc_meta[part_out_path] = (
                        is_truncated,
                        n_seqs if len(part_ranges) > 1 else full_num_seqs,
                        skip_val_reserve_tokens if (shard_idx == 0 and part_idx == 0) else 0,
                    )
                print(
                    f"[extract] shard {shard_idx + 1}/{max(1, len(input_shards))} ({part_out_path.name}) | "
                    f"{shard_toks:,} tok in {dt_shard:.2f}s ({shard_toks / dt_shard:,.0f} tok/s)",
                    flush=True,
                )

                submit_logz_temp = float(logz_temperature) if eff_logz else None
                if is_sft:
                    writer.submit(
                        part_out_path,
                        teacher=teacher,
                        vocab_size=vocab_size,
                        stride=stride,
                        input_ids=part_x_all,
                        target_ids=part_y_all,
                        topk_ids=shard_ids,
                        topk_logprobs=shard_lp,
                        topk_logz=shard_logz,
                        gold_included=eff_gold,
                        force_explicit_targets=True,
                        logz_fp32=eff_logz_fp32,
                        logz_temperature=submit_logz_temp,
                    )
                else:
                    writer.submit(
                        part_out_path,
                        teacher=teacher,
                        vocab_size=vocab_size,
                        stride=stride,
                        tokens=part_seqs,
                        topk_ids=shard_ids,
                        topk_logprobs=shard_lp,
                        topk_logz=shard_logz,
                        gold_included=eff_gold,
                        force_explicit_targets=eff_explicit_targets,
                        logz_fp32=eff_logz_fp32,
                        logz_temperature=submit_logz_temp,
                    )

        writer.flush()
        for _, _, r_sz, c_sz in writer.written_shards:
            total_raw_bytes += r_sz
            total_comp_bytes += c_sz

    elapsed = max(1e-6, time.perf_counter() - t_start)
    return {
        "written_shards": written_shards,
        "skipped_shards": skipped_shards,
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "total_real_tokens": total_supervised_tokens if is_sft else total_tokens,
        "elapsed_s": elapsed,
        "tok_s": total_tokens / elapsed if total_tokens > 0 else 0.0,
        "raw_bytes": total_raw_bytes,
        "compressed_bytes": total_comp_bytes,
        "compression_ratio": (total_raw_bytes / total_comp_bytes) if total_comp_bytes > 0 else 0.0,
        "manifest_path": str(manifest.manifest_path),
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultra-fast offline Qwen4 top-K logit extractor")
    p.add_argument("--model", type=str, default=DEFAULT_NVFP4_MODEL, help="Teacher HF model repo or path")
    p.add_argument(
        "--tokenizer",
        type=str,
        default="",
        help=f"Optional tokenizer override (e.g. {DEFAULT_TOKENIZER_WORKAROUND} for Qwen4 nightly)",
    )
    p.add_argument(
        "--backend",
        type=str,
        default="vllm-hook",
        choices=["vllm-hook", "vllm-logprobs", "hf"],
        help="Extraction backend (default: vllm-hook, zero-HTTP GPU-native)",
    )
    p.add_argument(
        "--data-path",
        type=str,
        default="",
        help="Directory or file of uint32 .bin / .bin.zst shards (omit when using --sft-jsonl)",
    )
    p.add_argument(
        "--sft-jsonl",
        type=str,
        default="",
        help="SFT JSONL mode (Stage 2.5 / KD-SFT): tokenize ChatML records via "
        "train_sft.encode_sft_record, right-pad x/target (target=-100 on prompt/pad), "
        "extract top-k at stride=1 on supervised positions, and write explicit-target "
        "shards (force_explicit_targets=True) for zero-teacher-VRAM offline KD.",
    )
    p.add_argument(
        "--sft-seqs-per-shard",
        type=int,
        default=2048,
        help="Sequences per output shard in --sft-jsonl mode (default: 2048)",
    )
    p.add_argument(
        "--sft-assistant-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask prompt/pad tokens (target=-100) in --sft-jsonl mode (default: True)",
    )
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for .logits.zst shards")
    p.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    p.add_argument("--seq-len", type=int, default=2048, choices=[512, 1024, 2048, 4096])
    p.add_argument("--stride", type=int, default=1, choices=[1, 2], help="1=every token, 2=even tokens only (2x faster lm_head)")
    p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-K logits per position (default: {DEFAULT_TOP_K}, recommended; explicit "
        f"values and existing shards keep working)",
    )
    p.add_argument("--batch-size", type=int, default=64, help="Sequences per prefill batch (default: 64)")
    p.add_argument("--max-num-batched-tokens", type=int, default=131072)
    p.add_argument("--max-num-seqs", type=int, default=0, help="0 = auto from max_num_batched_tokens // seq_len")
    p.add_argument("--max-model-len", type=int, default=0, help="0 = seq_len + 16")
    p.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=2048,
        help="Tokens per chunked lm_head + topk call (recommended sweep {256..4096}, 0 = auto-tune for vocab/VRAM)",
    )
    p.add_argument(
        "--double-buffer-slabs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlap lm_head GEMM and fused top-K+LSE epilogue via 2-stream slab double-buffering on CUDA",
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--quantization", type=str, default="", help="Optional vLLM --quantization override")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="auto",
        help="vLLM KV cache dtype ('auto' selects 'fp8' for NVFP4 on sm_120, never 'nvfp4')",
    )
    p.add_argument(
        "--language-model-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip vision encoder weights on multimodal Qwen4 models to save VRAM",
    )
    p.add_argument(
        "--nvfp4-moe-backend",
        type=str,
        default="auto",
        choices=["auto", "cutlass", "flashinfer", "marlin"],
        help="Optional Blackwell sm_120 NVFP4 MoE backend override (default: auto; use 'marlin' as safe fallback)",
    )
    p.add_argument(
        "--compile-lse-kernel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile fusion for the shifted fp32 logsumexp reduction on CUDA",
    )
    p.add_argument("--teacher-dtype", type=str, default="bf16", choices=["bf16", "auto", "fp8", "int8", "fp32"])
    p.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--force-include-gold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ensure gold next-token target is included in top-K (replaces rank-K slot when missing, +0 bytes). "
        "Default: True (recommended); override with --no-force-include-gold.",
    )
    p.add_argument(
        "--store-logz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store optional per-position float16 logZ_T in v2 shard format. Default: True "
        "(recommended: enables exact tail-bucket KD at the training temperature via the "
        "relative-logz trick); override with --no-store-logz.",
    )
    p.add_argument(
        "--logz-temperature",
        type=float,
        default=1.0,
        help="Temperature T for the stored logZ_T = logsumexp(z / T) (relative to the stored "
        "T=1 log-probs). Must match the intended KD training temperature for exact T!=1.0 KD; "
        "train_kd.py clamps --temperature to this value on mismatch.",
    )
    p.add_argument(
        "--logz-fp32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store per-position logZ_T in float32 (FLAG_LOGZ_FP32) to prevent fp16 tail-mass "
        "ULP distortion at T!=1.0 (+1%% disk at K=32). Default: auto (True for K>=32, False otherwise).",
    )
    p.add_argument(
        "--max-seqs-per-shard",
        type=int,
        default=0,
        help="Cap output shard size to at most N sequences to bound host RAM (recommended <= 12288 "
        "for K>=32 stride=1 -> ~14.9 GB peak; 0 = no split, auto-clamps max_pending=1 for K>=32 stride=1).",
    )
    p.add_argument("--max-tokens", type=int, default=0, help="Stop after extracting at least this many tokens (0 = all)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zstd-level", type=int, default=1)
    p.add_argument("--zstd-threads", type=int, default=4, help="Multi-threaded zstd compression threads (default: 4, 0 = all cores)")
    p.add_argument("--max-pending", type=int, default=2, help="Max pending shards in async zstd writer queue")
    p.add_argument("--prefetch-shards", type=int, default=2, help="Background input shard prefetcher queue depth (0 = disable)")
    p.add_argument(
        "--upload-cmd",
        type=str,
        default="",
        help="Optional shell command run per completed shard + manifest.json (e.g. 'rclone copy {path} remote:dir/' or 'scp {path} user@cp.hkub.us:/dir/')",
    )
    p.add_argument(
        "--skip-val-reserve-tokens",
        type=int,
        default=None,
        help="Leading tokens to skip on shard 0 to stay disjoint from BinShardStream's implicit "
        "val reserve when no explicit val shards exist (default: auto-match val_batches*val_batch_size*(seq_len+1); 0 to disable)",
    )
    p.add_argument("--val-batches", type=int, default=16, help="Val batches for auto --skip-val-reserve-tokens (default: 16)")
    p.add_argument("--val-batch-size", type=int, default=8, help="Val batch size for auto --skip-val-reserve-tokens (default: 8)")
    p.add_argument(
        "--delete-after-upload",
        action="store_true",
        help="Dangerous: delete local shard after upload (off by default; extracted logits are preserved permanently)",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    sft_jsonl = str(getattr(args, "sft_jsonl", "") or "").strip()
    data_path_arg = str(getattr(args, "data_path", "") or "").strip()
    if sft_jsonl and data_path_arg:
        raise ValueError("Cannot specify both --sft-jsonl and --data-path; choose one input source.")
    if not sft_jsonl and not data_path_arg:
        raise ValueError("One of --data-path or --sft-jsonl is required.")
    sft_tokenizer: Any = None
    if sft_jsonl:
        if int(args.stride) != 1:
            raise ValueError(
                f"--sft-jsonl requires --stride 1 (supervised explicit-target extraction); got {args.stride}"
            )
        from tokenizer_utils import load_qwen_tokenizer

        sft_tokenizer = load_qwen_tokenizer(args.tokenizer or args.model)
        input_root = None
        input_shards = []
        skip_val_reserve = 0
    else:
        data_path_obj = Path(args.data_path)
        input_root = data_path_obj.resolve() if data_path_obj.is_dir() else None
        input_shards = discover_input_token_shards(args.data_path)
        if args.skip_val_reserve_tokens is not None:
            skip_val_reserve = max(0, int(args.skip_val_reserve_tokens))
        elif (
            data_path_obj.is_dir()
            or (data_path_obj.is_file() and data_path_obj.suffix.lower() == ".json")
        ) and not _has_explicit_val_shards(data_path_obj):
            skip_val_reserve = max(
                0, int(args.val_batches) * int(args.val_batch_size) * (int(args.seq_len) + 1)
            )
        else:
            skip_val_reserve = 0
    print(
        f"[extract] backend={args.backend} model={args.model} tokenizer={args.tokenizer or args.model} "
        f"shards={len(input_shards) if not sft_jsonl else 'sft-jsonl'} seq_len={args.seq_len} stride={args.stride} top_k={args.top_k} "
        f"batch_size={args.batch_size} max_batched_tokens={args.max_num_batched_tokens} "
        f"kv_cache_dtype={args.kv_cache_dtype} lm_only={args.language_model_only} "
        f"zstd=L{args.zstd_level}/T{args.zstd_threads} prefetch={args.prefetch_shards}",
        flush=True,
    )

    if args.backend == "vllm-hook":
        extractor: Any = VLLMInProcessHookExtractor(
            model=args.model,
            tokenizer=args.tokenizer,
            seq_len=args.seq_len,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            quantization=args.quantization,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            language_model_only=args.language_model_only,
            nvfp4_moe_backend=args.nvfp4_moe_backend,
            trust_remote_code=args.trust_remote_code,
            lm_head_chunk_size=args.lm_head_chunk_size,
            vocab_size=args.vocab_size,
            compile_lse_kernel=args.compile_lse_kernel,
            double_buffer_slabs=args.double_buffer_slabs,
        )
    elif args.backend == "vllm-logprobs":
        unsupported_cli: list[str] = []
        if args.force_include_gold:
            unsupported_cli.append("--force-include-gold (pass --no-force-include-gold)")
        if args.store_logz:
            unsupported_cli.append("--store-logz (pass --no-store-logz)")
        if unsupported_cli:
            raise ValueError(
                "--backend vllm-logprobs does not support "
                + " or ".join(unsupported_cli)
                + ". Disable them explicitly or use --backend vllm-hook / --backend hf."
            )
        extractor = VLLMPromptLogprobsExtractor(
            model=args.model,
            tokenizer=args.tokenizer,
            seq_len=args.seq_len,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            quantization=args.quantization,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            language_model_only=args.language_model_only,
            nvfp4_moe_backend=args.nvfp4_moe_backend,
            trust_remote_code=args.trust_remote_code,
            max_logprobs=max(16, args.top_k),
        )
    else:
        extractor = HFChunkedExtractor(
            model=args.model,
            teacher_dtype=args.teacher_dtype,
            lm_head_chunk_size=args.lm_head_chunk_size,
            double_buffer_slabs=args.double_buffer_slabs,
        )

    try:
        summary = extract_shards(
            extractor,
            input_shards,
            args.out_dir,
            teacher=args.model,
            vocab_size=args.vocab_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            top_k=args.top_k,
            stride=args.stride,
            max_tokens=args.max_tokens,
            resume=args.resume,
            zstd_level=args.zstd_level,
            zstd_threads=args.zstd_threads,
            max_pending=args.max_pending,
            prefetch_shards=args.prefetch_shards,
            force_include_gold=args.force_include_gold,
            store_logz=args.store_logz,
            logz_temperature=args.logz_temperature,
            logz_fp32=args.logz_fp32,
            max_seqs_per_shard=int(getattr(args, "max_seqs_per_shard", 0) or 0),
            quantization=args.quantization,
            upload_cmd=args.upload_cmd,
            delete_after_upload=args.delete_after_upload,
            input_root=input_root,
            skip_val_reserve_tokens=skip_val_reserve,
            sft_jsonl=sft_jsonl or None,
            sft_tokenizer=sft_tokenizer,
            sft_seqs_per_shard=int(getattr(args, "sft_seqs_per_shard", 2048)),
            sft_assistant_only=bool(getattr(args, "sft_assistant_only", True)),
        )
    finally:
        extractor.close()

    print(
        f"[extract-done] written={summary['written_shards']} skipped={summary['skipped_shards']} "
        f"tokens={summary['total_tokens']:,} elapsed={summary['elapsed_s']:.1f}s "
        f"throughput={summary['tok_s']:,.0f} tok/s "
        f"size={summary['compressed_bytes'] / 1e9:.3f} GB ({summary['compression_ratio']:.2f}x zstd) "
        f"manifest={summary['manifest_path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
