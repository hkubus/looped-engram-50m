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
import inspect
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from logit_shards import (
    DEFAULT_TOP_K,
    DEFAULT_VOCAB_SIZE,
    AsyncLogitShardWriter,
    _zstd_decompress_bytes,
    logit_positions_per_seq,
    read_logit_shard_header,
)

DEFAULT_NVFP4_MODEL = "Qwen/Qwen4-35B-A3B-NVFP4"
DEFAULT_FP8_MODEL = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_TOKENIZER_WORKAROUND = "Qwen/Qwen3.6-35B-A3B-FP8"


def chunked_lm_head_topk(
    hidden_states: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    top_k: int = DEFAULT_TOP_K,
    stride: int = 1,
    chunk_size: int = 2048,
    positions: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunked `lm_head` + `torch.topk` + exact fp32 `logsumexp` without full `[N, V]` logits.

    Args:
        hidden_states: `(B, T, D)` or `(N, D)` hidden states before `lm_head`.
        lm_head_fn: Callable mapping `(chunk, D) -> (chunk, V)` logits.
        top_k: Number of top logits to retain per position (default 8).
        stride: 1 (every position) or 2 (even positions `0, 2, 4, ...`, halving `lm_head` FLOPs).
        chunk_size: Token chunk size for `lm_head` projection (default 2048).
        positions: Optional 1D position indices `(N,)` when `hidden_states` is 2D and `stride == 2`.

    Returns:
        `(topk_ids, topk_logprobs)` on the same device as `hidden_states`:
          - `topk_ids`: `int32` of shape `(B, logit_steps, K)` or `(N_eff, K)`
          - `topk_logprobs`: `float16` of shape `(B, logit_steps, K)` or `(N_eff, K)`
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if stride not in (1, 2):
        raise ValueError(f"stride must be 1 or 2, got {stride}")

    is_3d = hidden_states.ndim == 3
    if is_3d:
        B, T, D = hidden_states.shape
        if stride == 2:
            h_sel = hidden_states[:, 0:T:2, :]
        else:
            h_sel = hidden_states
        lsteps = h_sel.shape[1]
        flat_h = h_sel.reshape(-1, D)
    elif hidden_states.ndim == 2:
        D = hidden_states.shape[-1]
        if stride == 2:
            if positions is not None:
                sel_mask = (positions % 2) == 0
                flat_h = hidden_states[sel_mask]
            else:
                flat_h = hidden_states[0::2]
        else:
            flat_h = hidden_states
        B = 0
        lsteps = 0
    else:
        raise ValueError(f"hidden_states must be 2D or 3D, got shape {tuple(hidden_states.shape)}")

    N = flat_h.shape[0]
    device = flat_h.device
    if N == 0:
        empty_shape = (B, lsteps, 0) if is_3d else (0, 0)
        return (
            torch.empty(empty_shape, dtype=torch.int32, device=device),
            torch.empty(empty_shape, dtype=torch.float16, device=device),
        )

    cs = max(1, int(chunk_size) if chunk_size > 0 else N)
    topk_ids: Optional[torch.Tensor] = None
    topk_lp: Optional[torch.Tensor] = None

    with torch.inference_mode():
        for start in range(0, N, cs):
            end = min(start + cs, N)
            h_c = flat_h[start:end]
            logits_c = lm_head_fn(h_c)
            logits_f = logits_c.float()
            del logits_c
            k_eff = min(top_k, logits_f.shape[-1])
            vals_c, idx_c = torch.topk(logits_f, k=k_eff, dim=-1)
            lse_c = torch.logsumexp(logits_f, dim=-1, keepdim=True)
            del logits_f
            lp_c = (vals_c - lse_c).to(torch.float16)
            idx_i32 = idx_c.to(torch.int32)

            if topk_ids is None:
                topk_ids = torch.empty((N, k_eff), dtype=torch.int32, device=device)
                topk_lp = torch.empty((N, k_eff), dtype=torch.float16, device=device)
            assert topk_lp is not None
            topk_ids[start:end] = idx_i32
            topk_lp[start:end] = lp_c

    assert topk_ids is not None and topk_lp is not None
    if is_3d:
        return topk_ids.view(B, lsteps, -1), topk_lp.view(B, lsteps, -1)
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


@dataclass
class _ActiveBatchCapture:
    input_ids: np.ndarray              # int32 [B, T]
    seq_len: int
    top_k: int
    stride: int
    chunk_size: int
    sig_to_indices: dict[tuple[int, int, int, int, int], list[int]]
    captured_ids: list[Optional[np.ndarray]]
    captured_lp: list[Optional[np.ndarray]]
    remaining: int


class _VLLMHookCollector:
    """In-process collector driven by a PyTorch forward hook on vLLM's `nn.Module`."""

    def __init__(self) -> None:
        self.active: Optional[_ActiveBatchCapture] = None
        self.compute_logits_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self.hook_handle: Any = None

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

    def begin_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int,
        stride: int,
        chunk_size: int,
    ) -> _ActiveBatchCapture:
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        B, T = arr.shape
        sig_map: dict[tuple[int, int, int, int, int], list[int]] = {}
        for b in range(B):
            sig = _seq_signature(arr[b])
            sig_map.setdefault(sig, []).append(b)
        cap = _ActiveBatchCapture(
            input_ids=arr,
            seq_len=T,
            top_k=top_k,
            stride=stride,
            chunk_size=chunk_size,
            sig_to_indices=sig_map,
            captured_ids=[None] * B,
            captured_lp=[None] * B,
            remaining=B,
        )
        self.active = cap
        return cap

    def end_batch(self) -> _ActiveBatchCapture:
        cap = self.active
        self.active = None
        if cap is None:
            raise RuntimeError("end_batch called without an active capture")
        return cap

    def _on_forward(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        cap = self.active
        if cap is None or cap.remaining <= 0:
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
        if pos_t.ndim == 2:
            pos_1d = pos_t[0]
        else:
            pos_1d = pos_t.reshape(-1)
        ids_1d = in_ids_t.reshape(-1)

        n_tok = min(int(ids_1d.shape[0]), int(pos_1d.shape[0]), int(hidden.shape[0]))
        if n_tok < cap.seq_len:
            return

        pos_np = pos_1d[:n_tok].detach().cpu().numpy()
        ids_np = ids_1d[:n_tok].detach().cpu().numpy().astype(np.int32, copy=False)

        # Find contiguous prefill runs of exact length `cap.seq_len` starting at position 0.
        starts = np.flatnonzero(pos_np == 0)
        matched_spans: list[tuple[int, int, int]] = []  # (batch_idx, start, end)
        T = cap.seq_len
        for idx_s, s in enumerate(starts):
            s_int = int(s)
            e_int = s_int + T
            if e_int > n_tok:
                continue
            # Verify positions are 0..T-1 (not decode or chunked partial prefill).
            if int(pos_np[e_int - 1]) != T - 1:
                continue
            if idx_s + 1 < len(starts) and int(starts[idx_s + 1]) < e_int:
                continue

            seq_slice = ids_np[s_int:e_int]
            sig = _seq_signature(seq_slice)
            cands = cap.sig_to_indices.get(sig)
            if not cands:
                continue
            chosen_b: Optional[int] = None
            for b in cands:
                if cap.captured_ids[b] is None and np.array_equal(seq_slice, cap.input_ids[b]):
                    chosen_b = b
                    break
            if chosen_b is not None:
                matched_spans.append((chosen_b, s_int, e_int))

        if not matched_spans:
            return

        assert self.compute_logits_fn is not None
        # Gather selected hidden states on GPU in one contiguous tensor so chunked lm_head
        # runs at peak tensor-core utilization across the whole prefill batch.
        lsteps = logit_positions_per_seq(T, cap.stride)
        if cap.stride == 1 and len(matched_spans) == 1:
            _, s0, e0 = matched_spans[0]
            h_batch = hidden[s0:e0]
        else:
            slices = []
            for _, s0, e0 in matched_spans:
                h_seq = hidden[s0:e0]
                if cap.stride == 2:
                    h_seq = h_seq[0:T:2]
                slices.append(h_seq)
            h_batch = torch.cat(slices, dim=0)

        ids_gpu, lp_gpu = chunked_lm_head_topk(
            h_batch,
            self.compute_logits_fn,
            top_k=cap.top_k,
            stride=1,  # already strided above
            chunk_size=cap.chunk_size,
        )
        ids_cpu = ids_gpu.cpu().numpy()
        lp_cpu = lp_gpu.cpu().numpy()

        offset = 0
        for b, _, _ in matched_spans:
            cap.captured_ids[b] = np.ascontiguousarray(ids_cpu[offset : offset + lsteps])
            cap.captured_lp[b] = np.ascontiguousarray(lp_cpu[offset : offset + lsteps])
            offset += lsteps
            cap.remaining -= 1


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
        seq_len: int = 1024,
        max_model_len: int = 0,
        max_num_batched_tokens: int = 65536,
        max_num_seqs: int = 0,
        gpu_memory_utilization: float = 0.90,
        enforce_eager: bool = True,
        quantization: str = "",
        dtype: str = "auto",
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        lm_head_chunk_size: int = 2048,
    ) -> None:
        if tensor_parallel_size != 1:
            raise ValueError(
                "vllm-hook backend requires --tensor-parallel-size 1 with "
                "VLLM_ENABLE_V1_MULTIPROCESSING=0 so the forward hook runs in-process."
            )
        # Must be set before vllm imports its v1 engine client.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.model_name = model
        self.lm_head_chunk_size = int(lm_head_chunk_size)

        eff_max_model_len = max(int(max_model_len), int(seq_len) + 16)
        eff_max_seqs = int(max_num_seqs) if max_num_seqs > 0 else max(64, max_num_batched_tokens // max(1, seq_len))

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "max_model_len": eff_max_model_len,
            "max_num_batched_tokens": int(max_num_batched_tokens),
            "max_num_seqs": eff_max_seqs,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "enforce_eager": bool(enforce_eager),
            "dtype": dtype,
            "tensor_parallel_size": 1,
            "trust_remote_code": bool(trust_remote_code),
        }
        if tokenizer:
            llm_kwargs["tokenizer"] = tokenizer
        if quantization:
            llm_kwargs["quantization"] = quantization

        self.llm = LLM(**llm_kwargs)
        self.model_cls_name = self.llm.apply_model(_install_global_vllm_hook)
        self._sampling_params = self._SamplingParams(
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=None,
        )

    def extract_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        B, T = arr.shape
        _GLOBAL_VLLM_COLLECTOR.begin_batch(
            arr,
            top_k=top_k,
            stride=stride,
            chunk_size=self.lm_head_chunk_size,
        )
        try:
            prompts = [{"prompt_token_ids": row.tolist()} for row in arr]
            self.llm.generate(prompts, self._sampling_params, use_tqdm=False)
            cap = _GLOBAL_VLLM_COLLECTOR.end_batch()
        except BaseException:
            _GLOBAL_VLLM_COLLECTOR.active = None
            raise

        if cap.remaining != 0:
            missing = [i for i, x in enumerate(cap.captured_ids) if x is None]
            raise RuntimeError(
                f"vLLM hook missed {cap.remaining}/{B} sequences (indices={missing[:8]}). "
                f"Try --enforce-eager or reduce --batch-size so B*T <= --max-num-batched-tokens."
            )

        out_ids = np.stack([x for x in cap.captured_ids if x is not None], axis=0)
        out_lp = np.stack([x for x in cap.captured_lp if x is not None], axis=0)
        return out_ids, out_lp

    def close(self) -> None:
        _GLOBAL_VLLM_COLLECTOR.detach()
        del self.llm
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
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
        max_logprobs: int = 16,
    ) -> None:
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.model_name = model
        eff_max_model_len = max(int(max_model_len), int(seq_len) + 16)
        eff_max_seqs = int(max_num_seqs) if max_num_seqs > 0 else max(64, max_num_batched_tokens // max(1, seq_len))

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "max_model_len": eff_max_model_len,
            "max_num_batched_tokens": int(max_num_batched_tokens),
            "max_num_seqs": eff_max_seqs,
            "max_logprobs": int(max_logprobs),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enable_prefix_caching": False,
            "enforce_eager": bool(enforce_eager),
            "dtype": dtype,
            "tensor_parallel_size": int(tensor_parallel_size),
            "trust_remote_code": bool(trust_remote_code),
        }
        if tokenizer:
            llm_kwargs["tokenizer"] = tokenizer
        if quantization:
            llm_kwargs["quantization"] = quantization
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
        del self.llm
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
        self._resolved = _resolve_teacher_backbone_and_head(self.model)
        self._autocast_ctx = _build_teacher_autocast_ctx(
            self.model, teacher_dtype, self.device.type == "cuda"
        )

    def extract_batch(
        self,
        input_ids: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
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
                ids_t, lp_t = chunked_lm_head_topk(
                    hidden,
                    lm_head,
                    top_k=top_k,
                    stride=stride,
                    chunk_size=self.lm_head_chunk_size,
                )
            else:
                try:
                    out = self.model(input_ids=x, use_cache=False)
                except TypeError:
                    out = self.model(input_ids=x)
                logits = out.logits if hasattr(out, "logits") else out
                if stride == 2:
                    logits = logits[:, 0::2, :]
                logits_f = logits.float()
                vals, idx = torch.topk(logits_f, k=min(top_k, logits_f.shape[-1]), dim=-1)
                lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                ids_t = idx.to(torch.int32)
                lp_t = (vals - lse).to(torch.float16)

        return ids_t.cpu().numpy(), lp_t.cpu().numpy()

    def close(self) -> None:
        pass


def discover_input_token_shards(data_path: str | Path) -> list[Path]:
    """Discover pre-tokenized `.bin` or `.bin.zst` input shards in sorted order."""
    p = Path(data_path)
    if p.is_file():
        return [p.resolve()]
    if not p.is_dir():
        raise FileNotFoundError(f"Input token shard path not found: {data_path!r}")
    bins = sorted(f.resolve() for f in p.rglob("*.bin") if f.is_file())
    if bins:
        return bins
    zsts = sorted(f.resolve() for f in p.rglob("*.bin.zst") if f.is_file())
    if zsts:
        return zsts
    raise FileNotFoundError(f"No .bin or .bin.zst shards found in {data_path!r}")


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


def _output_shard_name(input_path: Path) -> str:
    name = input_path.name
    if name.endswith(".bin.zst"):
        stem = name[:-8]
    elif name.endswith(".bin"):
        stem = name[:-4]
    else:
        stem = input_path.stem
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


def extract_shards(
    extractor: Any,
    input_shards: list[Path],
    out_dir: str | Path,
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    seq_len: int = 1024,
    batch_size: int = 64,
    top_k: int = DEFAULT_TOP_K,
    stride: int = 1,
    max_tokens: int = 0,
    resume: bool = True,
    zstd_level: int = 3,
    zstd_threads: int = 4,
    upload_cmd: str = "",
    delete_after_upload: bool = False,
) -> dict[str, Any]:
    """Run offline extraction over `input_shards` and write compressed `.logits.zst` shards."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def _on_done(path: Path, hdr: Any, raw_sz: int, comp_sz: int) -> None:
        ratio = raw_sz / max(1, comp_sz)
        print(
            f"[extract-write] {path.name} | seqs={hdr.num_seqs} tok={hdr.num_tokens:,} | "
            f"{comp_sz / 1e6:.2f} MB ({ratio:.2f}x zstd)",
            flush=True,
        )
        if upload_cmd:
            _run_upload_hook(upload_cmd, path, delete_after_upload=delete_after_upload)

    total_tokens = 0
    total_raw_bytes = 0
    total_comp_bytes = 0
    skipped_shards = 0
    written_shards = 0
    t_start = time.perf_counter()

    with AsyncLogitShardWriter(
        zstd_level=zstd_level,
        zstd_threads=zstd_threads,
        max_pending=2,
        on_shard_complete=_on_done,
    ) as writer:
        for shard_idx, in_path in enumerate(input_shards):
            if max_tokens > 0 and total_tokens >= max_tokens:
                break

            out_path = out_root / _output_shard_name(in_path)
            if resume and out_path.exists():
                try:
                    hdr = read_logit_shard_header(out_path)
                    if (
                        hdr.seq_len == seq_len
                        and hdr.top_k == top_k
                        and hdr.stride == stride
                        and hdr.vocab_size == vocab_size
                    ):
                        skipped_shards += 1
                        total_tokens += hdr.num_tokens
                        print(
                            f"[extract-resume] skipping existing {out_path.name} "
                            f"({hdr.num_tokens:,} tok)",
                            flush=True,
                        )
                        continue
                except Exception as err:
                    print(
                        f"[extract-resume] corrupt existing shard {out_path.name} ({err}); regenerating",
                        flush=True,
                    )

            tok_1d = load_input_token_shard(in_path)
            seqs = pack_token_sequences(tok_1d, seq_len=seq_len)
            if seqs.shape[0] == 0:
                continue

            if max_tokens > 0:
                rem_seqs = max(1, (max_tokens - total_tokens + seq_len - 1) // seq_len)
                if seqs.shape[0] > rem_seqs:
                    seqs = seqs[:rem_seqs]

            n_seqs = seqs.shape[0]
            lsteps = logit_positions_per_seq(seq_len, stride)
            shard_ids = np.empty((n_seqs, lsteps, top_k), dtype=np.int32)
            shard_lp = np.empty((n_seqs, lsteps, top_k), dtype=np.float16)

            t_shard = time.perf_counter()
            for s0 in range(0, n_seqs, batch_size):
                s1 = min(s0 + batch_size, n_seqs)
                batch_in = seqs[s0:s1, :-1]
                b_ids, b_lp = extractor.extract_batch(batch_in, top_k=top_k, stride=stride)
                shard_ids[s0:s1] = b_ids
                shard_lp[s0:s1] = b_lp

            dt_shard = max(1e-6, time.perf_counter() - t_shard)
            shard_toks = n_seqs * seq_len
            total_tokens += shard_toks
            written_shards += 1
            print(
                f"[extract] shard {shard_idx + 1}/{len(input_shards)} ({in_path.name}) | "
                f"{shard_toks:,} tok in {dt_shard:.2f}s ({shard_toks / dt_shard:,.0f} tok/s)",
                flush=True,
            )

            writer.submit(
                out_path,
                teacher=teacher,
                vocab_size=vocab_size,
                stride=stride,
                tokens=seqs,
                topk_ids=shard_ids,
                topk_logprobs=shard_lp,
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
        "elapsed_s": elapsed,
        "tok_s": total_tokens / elapsed if total_tokens > 0 else 0.0,
        "raw_bytes": total_raw_bytes,
        "compressed_bytes": total_comp_bytes,
        "compression_ratio": (total_raw_bytes / total_comp_bytes) if total_comp_bytes > 0 else 0.0,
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
    p.add_argument("--data-path", type=str, required=True, help="Directory or file of uint32 .bin / .bin.zst shards")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for .logits.zst shards")
    p.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    p.add_argument("--seq-len", type=int, default=1024, choices=[512, 1024, 2048, 4096])
    p.add_argument("--stride", type=int, default=1, choices=[1, 2], help="1=every token, 2=even tokens only (2x faster lm_head)")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--batch-size", type=int, default=64, help="Sequences per prefill batch (default: 64)")
    p.add_argument("--max-num-batched-tokens", type=int, default=65536)
    p.add_argument("--max-num-seqs", type=int, default=0, help="0 = auto from max_num_batched_tokens // seq_len")
    p.add_argument("--max-model-len", type=int, default=0, help="0 = seq_len + 16")
    p.add_argument("--lm-head-chunk-size", type=int, default=2048, help="Tokens per chunked lm_head + topk call")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--quantization", type=str, default="", help="Optional vLLM --quantization override")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--teacher-dtype", type=str, default="bf16", choices=["bf16", "auto", "fp8", "int8", "fp32"])
    p.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-tokens", type=int, default=0, help="Stop after extracting at least this many tokens (0 = all)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zstd-level", type=int, default=3)
    p.add_argument("--zstd-threads", type=int, default=4)
    p.add_argument(
        "--upload-cmd",
        type=str,
        default="",
        help="Optional shell command run per completed shard (use {path} placeholder or path is appended)",
    )
    p.add_argument("--delete-after-upload", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    input_shards = discover_input_token_shards(args.data_path)
    print(
        f"[extract] backend={args.backend} model={args.model} tokenizer={args.tokenizer or args.model} "
        f"shards={len(input_shards)} seq_len={args.seq_len} stride={args.stride} top_k={args.top_k} "
        f"batch_size={args.batch_size} max_batched_tokens={args.max_num_batched_tokens}",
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
            trust_remote_code=args.trust_remote_code,
            lm_head_chunk_size=args.lm_head_chunk_size,
        )
    elif args.backend == "vllm-logprobs":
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
            trust_remote_code=args.trust_remote_code,
            max_logprobs=max(16, args.top_k),
        )
    else:
        extractor = HFChunkedExtractor(
            model=args.model,
            teacher_dtype=args.teacher_dtype,
            lm_head_chunk_size=args.lm_head_chunk_size,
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
            upload_cmd=args.upload_cmd,
            delete_after_upload=args.delete_after_upload,
        )
    finally:
        extractor.close()

    print(
        f"[extract-done] written={summary['written_shards']} skipped={summary['skipped_shards']} "
        f"tokens={summary['total_tokens']:,} elapsed={summary['elapsed_s']:.1f}s "
        f"throughput={summary['tok_s']:,.0f} tok/s "
        f"size={summary['compressed_bytes'] / 1e9:.3f} GB ({summary['compression_ratio']:.2f}x zstd)",
        flush=True,
    )


if __name__ == "__main__":
    main()
