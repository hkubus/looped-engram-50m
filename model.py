"""Iso-50M backbone Transformer variants: plain_50m, looped_50m, and looped_engram_50m.

All three variants share:
  - Exact Qwen 3.6 248,320 vocab alignment with factorized tied embeddings (d_emb=64).
  - RMSNorm, RoPE, GQA, QK-Norm, and SwiGLU FFN.
  - ~50.0M backbone parameters (within 0.5% across all three variants).
  - Chunked linear cross-entropy so [B*T, 248320] logits are never materialized in training.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import inspect
import math
from typing import Any, Optional, Sequence
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig, get_preset_config
from engram import EngramGate, EngramPLESite, EngramTable, EngramTableV4, _EngramRMSNorm
from fused_ops import (
    _post_attn_sink_delta_gate_transpose_bwd_impl,
    _post_attn_sink_delta_gate_transpose_fwd_impl,
    build_eot_tap_bitmask,
    fused_add_rms_norm,
    fused_attn_out_gate_transpose,
    fused_conformal_g2_blend,
    fused_conformal_g2_rot,
    fused_deltaloop_channel_gate,
    fused_eot_dw_conv1d,
    fused_eot_dw_conv1d_decode,
    fused_norm_canon_k4,
    fused_olt_add_rms_norm,
    fused_post_attn_sink_delta_gate_transpose,
    fused_post_norm_add_rms_norm,
    fused_post_norm_olt_add_rms_norm,
    fused_post_norm_olt_add_rot,
    fused_powlu_m3,
    fused_powlu_mlp,
    fused_qkv_qk_norm_rope,
    fused_swiglu,
)
from triton_attn import (
    _triton_gqa_gated_attn_bwd_op,
    _triton_gqa_gated_attn_fwd_op,
    has_triton_attn,
    triton_gqa_gated_attn,
)
from sparse_adamw import bump_weight_mutation_counter_
from losses import (
    chunked_linear_cross_entropy,
    chunked_quad_rbf_cross_entropy,
    dual_linear_cross_entropy,
    dual_quad_rbf_cross_entropy,
    multi_quad_rbf_cross_entropy,
    quad_rbf_weight_h2,
)
from tokenizer_utils import build_canonicalization_table


# Post-step projection bounds for the raw `quad_c_det` parameter (Quad-RBF head).
#
# The forward read is soft-bounded to [0, 1] via clamp (see
# `BaseFactorizedLM._bounded_c_det`), which keeps legacy checkpoints with
# out-of-range raw values (Stage 1 drifted 0.05 -> 3.90, 68x, with no weight
# decay) loading and behaving identically. However, torch.clamp's backward
# gradient is exactly 0 AT the boundary values 0.0/1.0, and `quad_c_det` sits in
# the wd=0 optimizer group, so a raw parameter that lands exactly on a bound
# would be permanently stuck there. Projecting the raw value after every
# optimizer step into the OPEN interval below keeps it inside the region where
# gradients flow, so out-of-range raw values recover instead of pinning.
QUAD_C_DET_PROJ_MIN = 0.02
QUAD_C_DET_PROJ_MAX = 0.98


@dataclass
class LoopedKVCache:
    """Per-(stage, loop, layer) pre-allocated KV cache plus Engram & Canon-A/C ring buffers.

    Uses exponentially/statically pre-allocated backing tensors so incremental decode
    writes in-place in O(1) per token instead of O(T^2) torch.cat reallocations, while
    exposing exact-length views in `self.kv[key]` for full API backward compatibility.

    When `static_capacity` is set (or `allocate_static(...)` is called), KV buffers keep
    a fixed `[B, H_kv, static_capacity, D]` shape, conv/Engram ring buffers update in-place
    via `.copy_()`, and T=1 decode writes at a device-side `cache_pos` tensor (`[1]` int64)
    using `index_copy_` with a fixed `[B, 1, 1, static_capacity]` attention validity mask
    so zero host `.item()` syncs or dynamic allocations occur during CUDA graph capture
    or replay.
    """

    kv: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]]
    conv_states: dict[tuple[Any, ...], torch.Tensor]
    conv_eot_states: dict[tuple[Any, ...], torch.Tensor]
    engram_canon_history: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    # P1-12: per-position document IDs for use_eot_doc_mask cached prefill/decode.
    doc_ids: Optional[torch.Tensor] = None
    doc_id_base: Optional[torch.Tensor] = None
    seq_len: int = 0
    max_seq_len: int = 0
    static_capacity: Optional[int] = None
    num_loops: Optional[int] = None

    def __init__(
        self,
        max_seq_len: int = 0,
        static_capacity: Optional[int] = None,
        r_write_cap: int = 0,
        num_loops: Optional[int] = None,
    ) -> None:
        self.kv = {}
        self._kv_bufs: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._kv_lens: dict[tuple[Any, ...], int] = {}
        self.conv_states = {}
        self.conv_eot_states: dict[tuple[Any, ...], torch.Tensor] = {}
        self.engram_canon_history = None
        self.attention_mask = None
        # P1-12: per-position doc IDs ([B, seq_len] int64) and the doc ID the next
        # appended position will receive ([B] int64); None until doc masking is used.
        self.doc_ids: Optional[torch.Tensor] = None
        self.doc_id_base: Optional[torch.Tensor] = None
        self.seq_len = 0
        self.static_capacity: Optional[int] = (
            None if static_capacity is None else max(1, int(static_capacity))
        )
        self.max_seq_len = (
            max(int(max_seq_len), self.static_capacity)
            if self.static_capacity is not None
            else max(0, int(max_seq_len))
        )
        self.r_write_cap = max(0, int(r_write_cap))
        if num_loops is not None and int(num_loops) < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        self._init_num_loops: Optional[int] = None if num_loops is None else int(num_loops)
        self.num_loops = self._init_num_loops
        # P1-17: transient LoopSpec prefix-reuse state saved across start_loop/end_loop stages.
        self._loop_resume_state: Optional[dict[str, Any]] = None
        # Speculative prefix-commit staging buffers (B8: LoopSpec/LoopFlash).
        self._spec_recording: bool = False
        self._spec_base_snap: Optional[dict[str, Any]] = None
        self._spec_k_max: int = 0
        self._spec_conv_ext: dict[tuple[Any, ...], torch.Tensor] = {}
        self._spec_conv_eot_ext: dict[tuple[Any, ...], torch.Tensor] = {}
        self._spec_conv_kpad: dict[tuple[Any, ...], int] = {}
        self._spec_engram_ext: Optional[torch.Tensor] = None
        self._spec_engram_eot: Optional[torch.Tensor] = None
        self._spec_doc_eot: Optional[torch.Tensor] = None
        # Static-capacity graph-safe state (allocated lazily or via allocate_static).
        self._static_batch_size: int = 0
        self._static_device: Optional[torch.device] = None
        self._static_attn_mask: Optional[torch.Tensor] = None
        self._static_idx_range: Optional[torch.Tensor] = None
        self._pos_tensor: Optional[torch.Tensor] = None
        self._static_valid_counts: Optional[torch.Tensor] = None
        self._static_ones_b1: Optional[torch.Tensor] = None
        self._has_padding_mask: bool = False
        self._in_static_decode: bool = False
        self._in_graph_capture: bool = False

    @property
    def is_static(self) -> bool:
        return self.static_capacity is not None

    @property
    def static_attn_mask(self) -> Optional[torch.Tensor]:
        return self._static_attn_mask

    @property
    def pos_tensor(self) -> Optional[torch.Tensor]:
        return self._pos_tensor

    def _ensure_static_buffers(self, batch_size: int, device: torch.device) -> None:
        if self.static_capacity is None:
            raise RuntimeError("_ensure_static_buffers requires static_capacity to be set")
        cap = int(self.static_capacity)
        if (
            self._static_attn_mask is not None
            and self._static_attn_mask.shape == (batch_size, 1, 1, cap)
            and self._static_attn_mask.device == device
        ):
            if self._pos_tensor is None or self._pos_tensor.device != device:
                self._pos_tensor = torch.zeros((1,), dtype=torch.long, device=device)
            return
        self._static_batch_size = int(batch_size)
        self._static_device = device
        self._static_attn_mask = torch.zeros((batch_size, 1, 1, cap), dtype=torch.bool, device=device)
        self._static_idx_range = torch.arange(cap, dtype=torch.long, device=device).view(1, 1, 1, cap)
        if self._pos_tensor is None or self._pos_tensor.device != device:
            self._pos_tensor = torch.zeros((1,), dtype=torch.long, device=device)
        self._static_valid_counts = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self._static_ones_b1 = torch.ones((batch_size, 1), dtype=torch.bool, device=device)

    def allocate_static(
        self,
        batch_size: int,
        max_seq_len: int,
        *,
        device: torch.device | str = "cpu",
        dtype: Optional[torch.dtype] = None,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        kv_keys: Optional[list[tuple[Any, ...]]] = None,
        conv_specs: Optional[dict[tuple[Any, ...], tuple[int, int, bool]]] = None,
        allocate_engram_history: bool = False,
    ) -> "LoopedKVCache":
        """Pre-allocate fixed-shape static KV, mask, position, conv, and Engram buffers."""
        cap = max(1, int(max_seq_len))
        dev = torch.device(device)
        self.static_capacity = cap
        self.max_seq_len = max(self.max_seq_len, cap)
        self._ensure_static_buffers(int(batch_size), dev)
        if kv_keys and n_kv_heads is not None and head_dim is not None and dtype is not None:
            shape = (int(batch_size), int(n_kv_heads), cap, int(head_dim))
            for key in kv_keys:
                existing = self._kv_bufs.get(key)
                if (
                    existing is not None
                    and existing[0].shape == shape
                    and existing[0].dtype == dtype
                    and existing[0].device == dev
                ):
                    continue
                k_buf = torch.zeros(shape, dtype=dtype, device=dev)
                v_buf = torch.zeros(shape, dtype=dtype, device=dev)
                self._kv_bufs[key] = (k_buf, v_buf)
                self._kv_lens[key] = 0
        if conv_specs and dtype is not None:
            for key, (dim, k_pad, with_eot) in conv_specs.items():
                if k_pad <= 0:
                    continue
                c_shape = (int(batch_size), int(dim), int(k_pad))
                ex_c = self.conv_states.get(key)
                if ex_c is None or ex_c.shape != c_shape or ex_c.dtype != dtype or ex_c.device != dev:
                    self.conv_states[key] = torch.zeros(c_shape, dtype=dtype, device=dev)
                else:
                    ex_c.zero_()
                if with_eot:
                    e_shape = (int(batch_size), int(k_pad))
                    ex_e = self.conv_eot_states.get(key)
                    if ex_e is None or ex_e.shape != e_shape or ex_e.dtype != torch.bool or ex_e.device != dev:
                        self.conv_eot_states[key] = torch.zeros(e_shape, dtype=torch.bool, device=dev)
                    else:
                        ex_e.zero_()
        if allocate_engram_history:
            eh_shape = (int(batch_size), 2)
            ex_eh = self.engram_canon_history
            if ex_eh is None or ex_eh.shape != eh_shape or ex_eh.dtype != torch.int64 or ex_eh.device != dev:
                self.engram_canon_history = torch.zeros(eh_shape, dtype=torch.int64, device=dev)
            else:
                ex_eh.zero_()
        self.reset()
        return self

    def set_pos_tensor(self, pos_tensor: torch.Tensor) -> None:
        """Bind a device `[1]` int64 cursor tensor used for graph-safe static T=1 writes."""
        if pos_tensor.dtype != torch.long:
            raise ValueError(f"pos_tensor must have dtype torch.long, got {pos_tensor.dtype}")
        if pos_tensor.numel() != 1:
            raise ValueError(f"pos_tensor must have 1 element, got shape {tuple(pos_tensor.shape)}")
        self._pos_tensor = pos_tensor.view(1) if pos_tensor.ndim != 1 else pos_tensor

    def reset(self, *, zero_kv: bool = False) -> None:
        """Reset sequence cursor and recurrent states in-place without reallocating static buffers."""
        self.seq_len = 0
        self.kv = {}
        self.attention_mask = None
        self._has_padding_mask = False
        self._in_static_decode = False
        self._in_graph_capture = False
        # P2-19 (r2): clear per-slot document IDs too -- a dynamic cache reused
        # after reset previously kept stale past doc IDs and raised a size
        # mismatch in the SDPA doc mask (or leaked cross-doc attention).
        self.doc_ids = None
        self.doc_id_base = None
        self._loop_resume_state = None
        if self.is_static:
            self._kv_lens = {k: 0 for k in self._kv_bufs}
            if zero_kv:
                for k_buf, v_buf in self._kv_bufs.values():
                    k_buf.zero_()
                    v_buf.zero_()
            if self._static_attn_mask is not None:
                self._static_attn_mask.zero_()
            if self._static_valid_counts is not None:
                self._static_valid_counts.zero_()
            if self._pos_tensor is not None:
                self._pos_tensor.zero_()
            for t in self.conv_states.values():
                t.zero_()
            for t in self.conv_eot_states.values():
                t.zero_()
            if self.engram_canon_history is not None:
                self.engram_canon_history.zero_()
        else:
            self._kv_lens = {}
            self._kv_bufs = {}
            self.conv_states = {}
            self.conv_eot_states = {}
            self.engram_canon_history = None
            self.num_loops = self._init_num_loops

    def expand_batch(self, batch_size: int) -> "LoopedKVCache":
        """Return a dynamic cache whose batch dimension is replicated `batch_size` times.

        Used by `--prefix-share-prefill`: prefill an identical prompt once at B=1 and
        broadcast the resulting KV/conv/Engram/document state to a group of G rollouts.
        """
        n = int(batch_size)
        if n < 1:
            raise ValueError(f"expand_batch expects batch_size >= 1, got {batch_size}")
        if self.is_static:
            raise RuntimeError("expand_batch is only supported for dynamic LoopedKVCache")

        def _expand_row(t: torch.Tensor, expected_ndim: int | None = None) -> torch.Tensor:
            if t.ndim < 1 or t.shape[0] != 1:
                if t.shape[0] == n:
                    return t.clone()
                raise ValueError(
                    f"expand_batch expects leading dim 1 (or {n}) on cache tensors, got {tuple(t.shape)}"
                )
            return t.expand(n, *t.shape[1:]).clone()

        new = LoopedKVCache(max_seq_len=self.max_seq_len, r_write_cap=self.r_write_cap)
        new.seq_len = self.seq_len
        new.num_loops = self.num_loops
        new._has_padding_mask = self._has_padding_mask
        new.attention_mask = None if self.attention_mask is None else _expand_row(self.attention_mask)
        new._kv_lens = dict(self._kv_lens)
        for key, (kb, vb) in self._kv_bufs.items():
            nkb = _expand_row(kb)
            nvb = _expand_row(vb)
            new._kv_bufs[key] = (nkb, nvb)
            view_len = self.kv[key][0].shape[2] if key in self.kv else self._kv_lens.get(key, self.seq_len)
            new.kv[key] = (nkb[:, :, :view_len, :], nvb[:, :, :view_len, :])
        for key, state in self.conv_states.items():
            new.conv_states[key] = _expand_row(state)
        for key, state in self.conv_eot_states.items():
            new.conv_eot_states[key] = _expand_row(state)
        if self.engram_canon_history is not None:
            new.engram_canon_history = _expand_row(self.engram_canon_history)
        if self.doc_ids is not None:
            new.doc_ids = _expand_row(self.doc_ids)
        if self.doc_id_base is not None:
            new.doc_id_base = _expand_row(self.doc_id_base)
        return new

    def update_kv(
        self, key: tuple[Any, ...], k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, T_new, D = k.shape
        k_det = k.detach()
        v_det = v.detach()

        if self.static_capacity is not None:
            cap = int(self.static_capacity)
            bufs = self._kv_bufs.get(key)
            if (
                bufs is None
                or bufs[0].shape != (B, H, cap, D)
                or bufs[0].dtype != k_det.dtype
                or bufs[0].device != k_det.device
            ):
                k_buf = torch.zeros((B, H, cap, D), dtype=k_det.dtype, device=k_det.device)
                v_buf = torch.zeros((B, H, cap, D), dtype=v_det.dtype, device=v_det.device)
                self._kv_bufs[key] = (k_buf, v_buf)
            else:
                k_buf, v_buf = bufs

            if self._in_static_decode:
                if T_new != 1:
                    raise ValueError(
                        f"Static decode step expects T_new == 1, got {T_new}"
                    )
                if self._pos_tensor is None:
                    self._ensure_static_buffers(B, k_det.device)
                assert self._pos_tensor is not None
                pos_t = self._pos_tensor
                k_buf.index_copy_(2, pos_t, k_det)
                v_buf.index_copy_(2, pos_t, v_det)
                if not self._in_graph_capture:
                    self._kv_lens[key] = self._kv_lens.get(key, 0) + 1
                self.kv[key] = (k_buf, v_buf)
                return k_buf, v_buf

            cur_len = self._kv_lens.get(key, 0)
            new_len = cur_len + T_new
            if new_len > cap:
                raise ValueError(
                    f"LoopedKVCache static_capacity={cap} exceeded: "
                    f"cur_len={cur_len} + T_new={T_new} = {new_len}"
                )
            k_buf[:, :, cur_len:new_len, :].copy_(k_det)
            v_buf[:, :, cur_len:new_len, :].copy_(v_det)
            self._kv_lens[key] = new_len
            k_view = k_buf[:, :, :new_len, :]
            v_view = v_buf[:, :, :new_len, :]
            self.kv[key] = (k_view, v_view)
            return k_view, v_view

        cur_len = self._kv_lens.get(key, 0)
        new_len = cur_len + T_new

        bufs = self._kv_bufs.get(key)
        if bufs is None:
            if self.max_seq_len <= 0:
                cap = max(new_len, 64)
            elif self.max_seq_len <= 256:
                cap = max(new_len, self.max_seq_len)
            else:
                cap = max(new_len, min(self.max_seq_len, max(new_len * 2, 64)))
            k_buf = torch.empty((B, H, cap, D), dtype=k_det.dtype, device=k_det.device)
            v_buf = torch.empty((B, H, cap, D), dtype=v_det.dtype, device=v_det.device)
            k_buf[:, :, :T_new, :] = k_det
            v_buf[:, :, :T_new, :] = v_det
            self._kv_bufs[key] = (k_buf, v_buf)
        else:
            k_buf, v_buf = bufs
            if new_len > k_buf.shape[2]:
                new_cap = max(new_len, k_buf.shape[2] * 2)
                k_next = torch.empty((B, H, new_cap, D), dtype=k_buf.dtype, device=k_buf.device)
                v_next = torch.empty((B, H, new_cap, D), dtype=v_buf.dtype, device=v_buf.device)
                k_next[:, :, :cur_len, :] = k_buf[:, :, :cur_len, :]
                v_next[:, :, :cur_len, :] = v_buf[:, :, :cur_len, :]
                k_buf, v_buf = k_next, v_next
                self._kv_bufs[key] = (k_buf, v_buf)
            k_buf[:, :, cur_len:new_len, :] = k_det
            v_buf[:, :, cur_len:new_len, :] = v_det

        self._kv_lens[key] = new_len
        k_view = k_buf[:, :, :new_len, :]
        v_view = v_buf[:, :, :new_len, :]
        self.kv[key] = (k_view, v_view)
        return k_view, v_view

    def get_conv_state(self, key: tuple[Any, ...]) -> Optional[torch.Tensor]:
        return self.conv_states.get(key)

    def set_conv_state(self, key: tuple[Any, ...], state: torch.Tensor) -> None:
        s_det = state.detach()
        if self.is_static:
            existing = self.conv_states.get(key)
            if (
                existing is not None
                and existing.shape == s_det.shape
                and existing.dtype == s_det.dtype
                and existing.device == s_det.device
            ):
                existing.copy_(s_det)
                return
            self.conv_states[key] = s_det.clone()
            return
        self.conv_states[key] = s_det

    def get_conv_eot_state(self, key: tuple[Any, ...]) -> Optional[torch.Tensor]:
        return self.conv_eot_states.get(key)

    def set_conv_eot_state(self, key: tuple[Any, ...], state: torch.Tensor) -> None:
        s_det = state.detach()
        if self.is_static:
            existing = self.conv_eot_states.get(key)
            if (
                existing is not None
                and existing.shape == s_det.shape
                and existing.dtype == s_det.dtype
                and existing.device == s_det.device
            ):
                existing.copy_(s_det)
                return
            self.conv_eot_states[key] = s_det.clone()
            return
        self.conv_eot_states[key] = s_det

    def set_engram_canon_history(self, hist: torch.Tensor) -> None:
        h_det = hist.detach()
        if self.is_static:
            existing = self.engram_canon_history
            if (
                existing is not None
                and existing.shape == h_det.shape
                and existing.dtype == h_det.dtype
                and existing.device == h_det.device
            ):
                existing.copy_(h_det)
                return
            self.engram_canon_history = h_det.clone()
            return
        self.engram_canon_history = h_det

    def append_doc_ids(self, cur_doc_ids: torch.Tensor, cur_eot_mask: torch.Tensor) -> None:
        """Record per-position doc IDs for a cached chunk (P1-12 doc-mask decode).

        `cur_doc_ids` are the ABSOLUTE doc IDs of the chunk's positions (already
        offset by `doc_id_base`); `cur_eot_mask` marks EOT positions so the next
        chunk's base advances past them. No-op during graph capture (static
        caches reject use_eot_doc_mask before this is ever called).
        """
        if self._in_graph_capture:
            return
        ids = cur_doc_ids.detach().to(dtype=torch.int64)
        eot = cur_eot_mask.detach().to(dtype=torch.int64)
        if self.doc_ids is None:
            self.doc_ids = ids.clone()
        else:
            self.doc_ids = torch.cat((self.doc_ids.to(device=ids.device), ids), dim=1)
        if self._spec_recording:
            self._spec_doc_eot = eot.clone()
        self.doc_id_base = (ids[:, -1] + eot[:, -1]).contiguous()

    def advance(self, n_tokens: int) -> None:
        if self._in_graph_capture:
            return
        n_int = int(n_tokens)
        self.seq_len += n_int
        if self.is_static and self._pos_tensor is not None:
            if self._in_static_decode and n_int == 1:
                self._pos_tensor.add_(1)
            else:
                self._pos_tensor.fill_(self.seq_len)

    def snapshot(self) -> dict[str, Any]:
        """Take a lightweight lossless snapshot for speculative decoding rollback (LoopSkim/LoopMax)."""
        return {
            "kv_lens": dict(self._kv_lens),
            "conv_states": {k: v.clone() for k, v in self.conv_states.items()},
            "conv_eot_states": {k: v.clone() for k, v in self.conv_eot_states.items()},
            "engram_canon_history": (
                None if self.engram_canon_history is None else self.engram_canon_history.clone()
            ),
            "attention_mask": (
                None if self.attention_mask is None else self.attention_mask.clone()
            ),
            "doc_ids": (None if self.doc_ids is None else self.doc_ids.clone()),
            "doc_id_base": (None if self.doc_id_base is None else self.doc_id_base.clone()),
            "static_attn_mask": (
                None if self._static_attn_mask is None else self._static_attn_mask.clone()
            ),
            "pos_tensor": (
                None if self._pos_tensor is None else self._pos_tensor.clone()
            ),
            "static_valid_counts": (
                None if self._static_valid_counts is None else self._static_valid_counts.clone()
            ),
            "has_padding_mask": bool(self._has_padding_mask),
            "seq_len": int(self.seq_len),
            "num_loops": self.num_loops,
        }

    def rollback(self, snap: dict[str, Any]) -> None:
        """Restore cache pointers and ring buffers to a prior `snapshot()` without reallocating KV."""
        self._kv_lens = dict(snap["kv_lens"])
        self.kv = {}
        for k, bufs in list(self._kv_bufs.items()):
            cur_len = self._kv_lens.get(k, 0)
            if cur_len > 0:
                k_buf, v_buf = bufs
                self.kv[k] = (k_buf[:, :, :cur_len, :], v_buf[:, :, :cur_len, :])
            elif not self.is_static:
                self._kv_bufs.pop(k, None)
        if self.is_static:
            for k, v in snap["conv_states"].items():
                ex = self.conv_states.get(k)
                if ex is not None and ex.shape == v.shape and ex.dtype == v.dtype and ex.device == v.device:
                    ex.copy_(v)
                else:
                    self.conv_states[k] = v.clone()
            for k, v in snap["conv_eot_states"].items():
                ex = self.conv_eot_states.get(k)
                if ex is not None and ex.shape == v.shape and ex.dtype == v.dtype and ex.device == v.device:
                    ex.copy_(v)
                else:
                    self.conv_eot_states[k] = v.clone()
            eh = snap["engram_canon_history"]
            if eh is None:
                self.engram_canon_history = None
            elif (
                self.engram_canon_history is not None
                and self.engram_canon_history.shape == eh.shape
                and self.engram_canon_history.dtype == eh.dtype
                and self.engram_canon_history.device == eh.device
            ):
                self.engram_canon_history.copy_(eh)
            else:
                self.engram_canon_history = eh.clone()
            sam = snap.get("static_attn_mask")
            if sam is not None and self._static_attn_mask is not None and self._static_attn_mask.shape == sam.shape:
                self._static_attn_mask.copy_(sam)
            pt = snap.get("pos_tensor")
            if pt is not None and self._pos_tensor is not None and self._pos_tensor.shape == pt.shape:
                self._pos_tensor.copy_(pt)
            svc = snap.get("static_valid_counts")
            if svc is not None and self._static_valid_counts is not None and self._static_valid_counts.shape == svc.shape:
                self._static_valid_counts.copy_(svc)
            self._has_padding_mask = bool(snap.get("has_padding_mask", False))
        else:
            self.conv_states = {k: v.clone() for k, v in snap["conv_states"].items()}
            self.conv_eot_states = {k: v.clone() for k, v in snap["conv_eot_states"].items()}
            eh = snap["engram_canon_history"]
            self.engram_canon_history = None if eh is None else eh.clone()
        am = snap.get("attention_mask")
        self.attention_mask = None if am is None else am.clone()
        dids = snap.get("doc_ids")
        self.doc_ids = None if dids is None else dids.clone()
        dbase = snap.get("doc_id_base")
        self.doc_id_base = None if dbase is None else dbase.clone()
        self.seq_len = int(snap["seq_len"])
        self.num_loops = snap["num_loops"]
        self._loop_resume_state = None

    def begin_spec_verify(self, k_max: int) -> dict[str, Any]:
        """Begin speculative verification of `k_max` draft tokens (B8: exact prefix commit)."""
        snap = self.snapshot()
        self._spec_base_snap = snap
        self._spec_k_max = max(0, int(k_max))
        self._spec_recording = True
        self._spec_conv_ext = {}
        self._spec_conv_eot_ext = {}
        self._spec_conv_kpad = {}
        self._spec_engram_ext = None
        self._spec_engram_eot = None
        self._spec_doc_eot = None
        return snap

    def _record_spec_conv(
        self,
        key: tuple[Any, ...],
        x_ext: torch.Tensor,
        eot_ext: Optional[torch.Tensor] = None,
        k_pad: Optional[int] = None,
    ) -> None:
        if not self._spec_recording:
            return
        self._spec_conv_ext[key] = x_ext.detach().clone()
        if eot_ext is not None:
            self._spec_conv_eot_ext[key] = eot_ext.detach().clone()
        if k_pad is not None:
            self._spec_conv_kpad[key] = int(k_pad)

    def _record_spec_engram(
        self,
        c_ext: torch.Tensor,
        is_eot: Optional[torch.Tensor] = None,
    ) -> None:
        if not self._spec_recording:
            return
        self._spec_engram_ext = c_ext.detach().clone()
        self._spec_engram_eot = (
            None if is_eot is None else is_eot.detach().to(dtype=torch.bool).clone()
        )

    def commit_prefix(self, k: int) -> None:
        """Commit exactly the first `k` (`0 <= k <= k_max`) verified tokens without reallocating KV."""
        if self._spec_base_snap is None:
            raise RuntimeError("commit_prefix(k) requires begin_spec_verify(k_max) first.")
        k_i = int(k)
        if k_i < 0 or k_i > self._spec_k_max:
            raise ValueError(f"commit_prefix k={k_i} out of range [0, {self._spec_k_max}]")
        snap = self._spec_base_snap
        self._spec_recording = False
        if k_i == 0:
            self.rollback(snap)
            self._spec_base_snap = None
            self._spec_conv_ext.clear()
            self._spec_conv_eot_ext.clear()
            self._spec_conv_kpad.clear()
            self._spec_engram_ext = None
            self._spec_engram_eot = None
            self._spec_doc_eot = None
            return

        base_seq_len = int(snap["seq_len"])
        new_seq_len = base_seq_len + k_i

        base_lens: dict[tuple[Any, ...], int] = snap["kv_lens"]
        new_lens: dict[tuple[Any, ...], int] = {}
        new_kv: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        for key, bufs in list(self._kv_bufs.items()):
            target_len = base_lens.get(key, 0) + k_i
            cur_len = self._kv_lens.get(key, 0)
            eff_len = min(target_len, cur_len)
            if eff_len > 0:
                new_lens[key] = eff_len
                k_buf, v_buf = bufs
                new_kv[key] = (k_buf[:, :, :eff_len, :], v_buf[:, :, :eff_len, :])
            elif not self.is_static:
                self._kv_bufs.pop(key, None)
        self._kv_lens = new_lens
        self.kv = new_kv

        for key, x_ext in self._spec_conv_ext.items():
            k_pad = self._spec_conv_kpad.get(key, x_ext.shape[-1] - self._spec_k_max)
            if k_pad > 0:
                k_eff = min(k_i, max(0, x_ext.shape[-1] - k_pad))
                self.set_conv_state(key, x_ext[..., k_eff : k_eff + k_pad].clone())
        for key, eot_ext in self._spec_conv_eot_ext.items():
            k_pad = self._spec_conv_kpad.get(key, eot_ext.shape[1] - self._spec_k_max)
            if k_pad > 0:
                k_eff = min(k_i, max(0, eot_ext.shape[1] - k_pad))
                self.set_conv_eot_state(key, eot_ext[:, k_eff : k_eff + k_pad].clone())

        if self._spec_engram_ext is not None:
            k_eff_e = min(k_i, max(0, self._spec_engram_ext.shape[1] - 2))
            hist = self._spec_engram_ext[:, k_eff_e : k_eff_e + 2].clone()
            if (
                self._spec_engram_eot is not None
                and k_eff_e > 0
                and k_eff_e <= self._spec_engram_eot.shape[1]
            ):
                hist = hist.masked_fill(
                    self._spec_engram_eot[:, k_eff_e - 1 : k_eff_e], 0
                )
            self.set_engram_canon_history(hist)

        if self.attention_mask is not None and self.attention_mask.shape[1] > new_seq_len:
            self.attention_mask = self.attention_mask[:, :new_seq_len].clone()

        if self.doc_ids is not None:
            if self.doc_ids.shape[1] > new_seq_len:
                self.doc_ids = self.doc_ids[:, :new_seq_len].clone()
            if (
                self._spec_doc_eot is not None
                and k_i > 0
                and k_i <= self._spec_doc_eot.shape[1]
                and self.doc_ids.shape[1] > 0
            ):
                self.doc_id_base = (
                    self.doc_ids[:, -1]
                    + self._spec_doc_eot[:, k_i - 1].to(
                        device=self.doc_ids.device, dtype=torch.int64
                    )
                ).contiguous()
            elif self.doc_ids.shape[1] > 0:
                self.doc_id_base = self.doc_ids[:, -1].contiguous()
            else:
                self.doc_id_base = snap.get("doc_id_base")

        if self.is_static:
            if self._static_attn_mask is not None and new_seq_len < self._static_attn_mask.shape[-1]:
                self._static_attn_mask[:, :, :, new_seq_len:].zero_()
            if self._static_valid_counts is not None and self._static_attn_mask is not None:
                self._static_valid_counts.copy_(
                    self._static_attn_mask[:, 0, 0, :new_seq_len]
                    .to(dtype=torch.long)
                    .sum(dim=-1, keepdim=True)
                )
            if self._pos_tensor is not None:
                self._pos_tensor.fill_(new_seq_len)

        self.seq_len = new_seq_len
        self._loop_resume_state = None
        self._spec_base_snap = None
        self._spec_conv_ext.clear()
        self._spec_conv_eot_ext.clear()
        self._spec_conv_kpad.clear()
        self._spec_engram_ext = None
        self._spec_engram_eot = None
        self._spec_doc_eot = None


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    final_loss: Optional[torch.Tensor] = None
    exit_losses: Optional[list[torch.Tensor]] = None
    exit_hiddens: Optional[list[torch.Tensor]] = None
    exit_quad_hiddens: Optional[list[torch.Tensor]] = None
    exit_normed_hiddens: Optional[list[torch.Tensor]] = None
    core_states: Optional[list[torch.Tensor]] = None
    final_hidden: Optional[torch.Tensor] = None
    final_quad_hidden: Optional[torch.Tensor] = None
    final_normed_hidden: Optional[torch.Tensor] = None
    loopcd_early_hidden: Optional[torch.Tensor] = None
    loopcd_early_quad: Optional[torch.Tensor] = None
    loopcd_early_normed: Optional[torch.Tensor] = None
    self_distill_loss: Optional[torch.Tensor] = None
    margin_rank_loss: Optional[torch.Tensor] = None
    past_key_values: Optional[LoopedKVCache] = None


def apply_loopcd_hidden_orthogonal(
    final_hidden: torch.Tensor,
    early_hidden: torch.Tensor,
    *,
    alpha: float,
    eps: float = 1e-6,
    stop_grad_early: bool = True,
) -> torch.Tensor:
    """Adaptive Orthogonal LoopCD-Hidden (arXiv:2610.02185 App. F.2).

    Projects `final_hidden` orthogonal to `early_hidden` so contrastive steering amplifies
    genuinely new deep-loop semantic directions without double-Coda latency:
      h_cd = h_R + alpha * (h_R - (<h_R, h_e> / (||h_e||^2 + eps)) * h_e)
    """
    if alpha < 0.0:
        raise ValueError(f"loopcd_alpha must be >= 0, got {alpha}")
    if alpha == 0.0:
        return final_hidden
    hf = final_hidden.float()
    he = (early_hidden.detach() if stop_grad_early else early_hidden).float()
    dot = (hf * he).sum(dim=-1, keepdim=True)
    he_sq = (he * he).sum(dim=-1, keepdim=True).clamp(min=eps)
    h_orth = hf - (dot / he_sq) * he
    return (hf + float(alpha) * h_orth).to(dtype=final_hidden.dtype)


class _PowLUM3Fn(torch.autograd.Function):
    """Exact division-free PowLU (m=3, arXiv:2605.25704) gated activation.

    Computes y = phi_3(g) * u where:
      phi_3(g) = a(g) * sigmoid(g)
      a(g) = 2^(p(g) * log2(g)) for g > 0, else g;  p(g) = 3 / (sqrt(g) + 1)
    Backward uses the division-free identity:
      a'(g) = p * 2^((p - 1) * log2(g)) * (1 - 0.5 * ln(2) * sqrt(g) * q * log2(g))
    guaranteeing 0 NaNs / 0 Infs across all 65,280 finite BF16 values.
    """

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = gate.float()
        u = up.float()
        pos = g > 0.0
        g_pos = torch.where(pos, g, torch.ones_like(g))
        s = torch.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = torch.log2(g_pos)
        a_pos = torch.exp2(p * log2_g)
        a = torch.where(pos, a_pos, g)
        sig = torch.sigmoid(g)
        phi = a * sig
        y = phi * u
        ctx.save_for_backward(gate, up)
        return y.to(dtype=gate.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        g = gate.float()
        u = up.float()
        dy = grad_out.float()
        pos = g > 0.0
        g_pos = torch.where(pos, g, torch.ones_like(g))
        s = torch.sqrt(g_pos)
        q = 1.0 / (s + 1.0)
        p = 3.0 * q
        log2_g = torch.log2(g_pos)
        a_pos = torch.exp2(p * log2_g)
        a = torch.where(pos, a_pos, g)
        sig = torch.sigmoid(g)
        phi = a * sig

        # Division-free derivative a'(g) for g > 0 (0 NaN/Inf even at 2^-133 BF16 subnormals).
        # Clamp exponent for tiny subnormals so exp2 never overflows.
        # P2-1 fix: when the raw exponent (p-1)*log2(g) < -126, the true derivative
        # underflows fp32 and must be 0.0, not p * 2^-126 * (large log2_g term).
        raw_exp_arg = (p - 1.0) * log2_g
        exp_arg = raw_exp_arg.clamp(min=-126.0, max=80.0)
        a_prime_pos = p * torch.exp2(exp_arg) * (1.0 - 0.34657359027997264 * s * q * log2_g)
        a_prime_pos = torch.where(raw_exp_arg < -126.0, torch.zeros_like(a_prime_pos), a_prime_pos)
        a_prime = torch.where(pos, a_prime_pos, torch.ones_like(g))
        phi_prime = a_prime * sig + a * sig * (1.0 - sig)

        d_up = (dy * phi).to(dtype=up.dtype)
        d_gate = (dy * u * phi_prime).to(dtype=gate.dtype)
        return d_gate, d_up


def powlu_m3_gated(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Apply bounded PowLU (m=3) gated activation `phi_3(gate) * up`."""
    return _PowLUM3Fn.apply(gate, up)


def olt_tangential_project(d: torch.Tensor, z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Orthogonal Looped Transformer (arXiv:2612.24410 Eqs. 2-3) tangential residual update.

    Removes radial component along reference residual `z`:
      d_perp = d - (<d, z> / (||z||^2 + eps)) * z
    Strictly non-expansive (||d_perp|| <= ||d||).
    """
    df = d.float()
    zf = z.float()
    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(eps)
    return (df - (dot / z_sq) * zf).to(dtype=d.dtype)


def proj_spheretnorm_add_rms_norm(
    d: torch.Tensor,
    z: torch.Tensor,
    weight: Optional[torch.Tensor],
    olt_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proj-SpheretNorm (arXiv:2608.02668 + 2612.24410): tangential projection + exact S^{D-1} retraction."""
    df = d.float()
    zf = z.float()
    dot = (df * zf).sum(dim=-1, keepdim=True)
    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + float(olt_eps)
    z_new = zf + (df - (dot / z_sq) * zf)
    rstd = torch.rsqrt(z_new.pow(2).mean(dim=-1, keepdim=True) + float(norm_eps))
    res_f = z_new * rstd
    res = res_f.to(dtype=z.dtype)
    if weight is None:
        return res, res
    normed = (res_f * weight.float()).to(dtype=z.dtype)
    return normed, res


def build_block_hadamard_matrix(dim: int) -> torch.Tensor:
    """Build normalized Sylvester Hadamard block `H_m / sqrt(m)` for HadaSmooth (arXiv:2612.31016)."""
    m = 1
    while (m * 2) <= 256 and (dim % (m * 2) == 0):
        m *= 2
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < m:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(m))


def apply_block_hadamard(x: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
    """Apply fixed block-Hadamard rotation `(I_k (x) H_m) x` with 0 trainable params."""
    m = h_blk.shape[0]
    if m <= 1:
        return x
    orig_shape = x.shape
    h_t = h_blk if h_blk.dtype == x.dtype else h_blk.to(dtype=x.dtype)
    y = torch.matmul(x.reshape(-1, orig_shape[-1] // m, m), h_t)
    return y.reshape(orig_shape)


class ConformalG2StepConditioner(nn.Module):
    """Blockwise-Conformal G=2 Step Conditioning (arXiv:2610.14030 + 2611.07226).

    Supports both legacy asymptotically autonomous mode (`stationary=False`) and v5
    strictly stationary mode (`stationary=True`, 0.000000 Toeplitz defect through R=32).
    """

    def __init__(
        self,
        dim: int,
        n_core_layers: int,
        decay_floor: float = 0.0,
        use_fused_ops: bool = False,
        stationary: bool = False,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"ConformalG2StepConditioner requires even dim, got {dim}")
        self.dim = int(dim)
        self.half_dim = self.dim // 2
        self.n_core_layers = int(n_core_layers)
        self.decay_floor = float(decay_floor)
        self.use_fused_ops = bool(use_fused_ops)
        self.stationary = bool(stationary)

        # Group-tied scales: (n_core_layers, 2) for attn and ffn (zero-init -> identity 1.0)
        self.attn_delta = nn.Parameter(torch.zeros(n_core_layers, 2))
        self.ffn_delta = nn.Parameter(torch.zeros(n_core_layers, 2))
        # Planar rotation frequencies for dim//2 2x2 Givens blocks (zero-init -> exact identity R(0)=I)
        self.rot_omega = nn.Parameter(torch.zeros(self.half_dim))
        if self.stationary:
            c0 = 0.90
            c1 = 0.85 if self.n_core_layers >= 8 else 0.65
            l0 = math.log((c0 / 0.95) / (1.0 - c0 / 0.95))
            l1 = math.log((c1 / 0.95) / (1.0 - c1 / 0.95))
            self.prelude_logit = nn.Parameter(torch.tensor([l0, l1], dtype=torch.float32))
            self.decay_raw: Optional[nn.Parameter] = None
        else:
            # G=2 prelude injection logits (init -2.0 -> small conservative anchor blend ~0.12)
            self.prelude_logit = nn.Parameter(torch.full((2,), -2.0))
            # Decay rate parameter (softplus around 0.5)
            self.decay_raw = nn.Parameter(torch.tensor(0.0))

    def _decay(self, loop_idx: int) -> torch.Tensor:
        if self.stationary or self.decay_raw is None:
            return torch.ones((), dtype=torch.float32, device=self.prelude_logit.device)
        rate = F.softplus(self.decay_raw) * 0.72134752  # softplus(0) * 1/ln(2) == 0.5
        dec = torch.exp(-rate * float(loop_idx))
        if self.decay_floor > 0.0:
            dec = dec.clamp(min=self.decay_floor)
        return dec

    def precompute_loop_params(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hoist loop-invariant softplus/tanh/sigmoid once per forward across all R loops."""
        if self.stationary or self.decay_raw is None:
            rate = torch.zeros((), dtype=torch.float32, device=self.prelude_logit.device)
        else:
            rate = F.softplus(self.decay_raw) * 0.72134752
        half_tanh_attn = 0.5 * torch.tanh(self.attn_delta)
        half_tanh_ffn = 0.5 * torch.tanh(self.ffn_delta)
        sig_prelude = torch.sigmoid(self.prelude_logit)
        return rate, half_tanh_attn, half_tanh_ffn, sig_prelude

    def precompute_stationary_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hoist all loop-invariant stationary Conformal-G2 tensors once per forward (zero per-loop allocs)."""
        a_g = 1.0 + 0.5 * torch.tanh(self.attn_delta)
        f_g = 1.0 + 0.5 * torch.tanh(self.ffn_delta)
        attn_s = torch.cat(
            [
                a_g[:, 0:1].expand(self.n_core_layers, self.half_dim),
                a_g[:, 1:2].expand(self.n_core_layers, self.half_dim),
            ],
            dim=-1,
        ).to(dtype=dtype)
        ffn_s = torch.cat(
            [
                f_g[:, 0:1].expand(self.n_core_layers, self.half_dim),
                f_g[:, 1:2].expand(self.n_core_layers, self.half_dim),
            ],
            dim=-1,
        ).to(dtype=dtype)
        sig_p = torch.sigmoid(self.prelude_logit).float()
        c_g = 0.95 * sig_p
        b_g = torch.sqrt((1.0 - c_g * c_g).clamp(min=1e-4))
        c_vec = torch.cat(
            [c_g[0:1].expand(self.half_dim), c_g[1:2].expand(self.half_dim)], dim=0
        )
        b_vec = torch.cat(
            [b_g[0:1].expand(self.half_dim), b_g[1:2].expand(self.half_dim)], dim=0
        )
        theta = self.rot_omega.to(dtype=torch.float32)
        rot_c = torch.cos(theta)
        rot_s = torch.sin(theta)
        return attn_s, ffn_s, c_vec, b_vec, rot_c, rot_s

    def blend_prelude_stationary(
        self,
        h: torch.Tensor,
        p_unit: torch.Tensor,
        c_vec: torch.Tensor,
        b_vec: torch.Tensor,
        loop_idx: int,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if loop_idx == 0:
            return h if residual is None else (h + residual)
        h_cur = h if residual is None else (h + residual)
        c_dtype = torch.float64 if h_cur.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=h_cur.device.type, enabled=False):
            h_unit = F.rms_norm(h_cur, (h_cur.shape[-1],), None, 1e-6)
        blended = (
            c_vec.to(dtype=c_dtype) * h_unit.to(dtype=c_dtype)
            + b_vec.to(dtype=c_dtype) * p_unit.to(dtype=c_dtype)
        )
        with torch.amp.autocast(device_type=h_cur.device.type, enabled=False):
            blended = F.rms_norm(blended, (blended.shape[-1],), None, 1e-6)
        return blended.to(dtype=h_cur.dtype)

    def apply_exit_rotation_from_cs(
        self, h: torch.Tensor, c: torch.Tensor, s: torch.Tensor
    ) -> torch.Tensor:
        if self.use_fused_ops:
            return fused_conformal_g2_rot(h, c, s)
        c_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
        hf = h.to(dtype=c_dtype)
        cf = c.to(dtype=c_dtype)
        sf = s.to(dtype=c_dtype)
        x0 = hf[..., 0::2]
        x1 = hf[..., 1::2]
        y0 = x0 * cf - x1 * sf
        y1 = x0 * sf + x1 * cf
        return torch.stack((y0, y1), dim=-1).flatten(-2).to(dtype=h.dtype)

    def decay_from_rate(self, rate: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if self.stationary:
            return torch.ones((), dtype=torch.float32, device=self.prelude_logit.device)
        dec = torch.exp(-rate * float(loop_idx))
        if self.decay_floor > 0.0:
            dec = dec.clamp(min=self.decay_floor)
        return dec

    def get_scales_from_dec(
        self,
        dec: torch.Tensor,
        half_tanh_attn: torch.Tensor,
        half_tanh_ffn: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_g = 1.0 + half_tanh_attn * dec
        f_g = 1.0 + half_tanh_ffn * dec
        attn_s = torch.cat(
            [
                a_g[:, 0:1].expand(self.n_core_layers, self.half_dim),
                a_g[:, 1:2].expand(self.n_core_layers, self.half_dim),
            ],
            dim=-1,
        ).to(dtype=dtype)
        ffn_s = torch.cat(
            [
                f_g[:, 0:1].expand(self.n_core_layers, self.half_dim),
                f_g[:, 1:2].expand(self.n_core_layers, self.half_dim),
            ],
            dim=-1,
        ).to(dtype=dtype)
        return attn_s, ffn_s

    def blend_prelude_from_dec(
        self,
        h: torch.Tensor,
        h_prelude: torch.Tensor,
        dec: torch.Tensor,
        sig_prelude: torch.Tensor,
        loop_idx: int,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if loop_idx == 0:
            return h if residual is None else (h + residual)
        if self.stationary:
            h_cur = h if residual is None else (h + residual)
            c_g = 0.95 * sig_prelude.float()
            b_g = torch.sqrt((1.0 - c_g * c_g).clamp(min=1e-4))
            c_vec = torch.cat(
                [c_g[0:1].expand(self.half_dim), c_g[1:2].expand(self.half_dim)], dim=0
            )
            b_vec = torch.cat(
                [b_g[0:1].expand(self.half_dim), b_g[1:2].expand(self.half_dim)], dim=0
            )
            h_f = h_cur.float()
            p_f = h_prelude.float()
            p_unit = p_f * torch.rsqrt(p_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h_unit = h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            blended = c_vec * h_unit + b_vec * p_unit
            blended = blended * torch.rsqrt(blended.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return blended.to(dtype=h_cur.dtype)
        g = sig_prelude * dec  # (2,)
        if self.use_fused_ops:
            return fused_conformal_g2_blend(h, h_prelude, g, residual=residual)
        h_cur = h if residual is None else (h + residual)
        g_vec = torch.cat(
            [g[0:1].expand(self.half_dim), g[1:2].expand(self.half_dim)], dim=0
        ).to(dtype=h_cur.dtype)
        return _lerp_fp32(h_cur, h_prelude, g_vec)

    def get_exit_rot_cos_sin(self, dec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = (self.rot_omega * dec).to(dtype=torch.float32)
        return torch.cos(theta), torch.sin(theta)

    def get_scales(self, loop_idx: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        dec = self._decay(loop_idx)
        return self.get_scales_from_dec(
            dec, 0.5 * torch.tanh(self.attn_delta), 0.5 * torch.tanh(self.ffn_delta), dtype
        )

    def blend_prelude(
        self, h: torch.Tensor, h_prelude: torch.Tensor, loop_idx: int
    ) -> torch.Tensor:
        if loop_idx == 0:
            return h
        return self.blend_prelude_from_dec(
            h, h_prelude, self._decay(loop_idx), torch.sigmoid(self.prelude_logit), loop_idx
        )

    def apply_exit_rotation(
        self, h: torch.Tensor, loop_idx: int, *, detach_params: bool = False
    ) -> torch.Tensor:
        """Apply strictly orthogonal planar Givens rotation Q(r) at loop exit."""
        c, s = self.get_exit_rot_cos_sin(self._decay(loop_idx))
        if detach_params:
            c = c.detach()
            s = s.detach()
        return self.apply_exit_rotation_from_cs(h, c, s)


def _lerp_fp32(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """torch.lerp with all args promoted to fp32 (PyTorch >= 2.14 strict dtype checking).

    Under autocast, ``h_prelude`` may stay fp32 while ``h_in``/``g`` are bf16; pre-2.14
    torch.lerp silently promoted, 2.14+ raises. Computing in fp32 and casting back to
    ``a.dtype`` preserves exact pre-2.14 semantics and matches eager vs compiled.
    """
    out_dtype = a.dtype
    return torch.lerp(a.float(), b.float(), w.float()).to(dtype=out_dtype)


def apply_loopcd_logits(
    final_logits: torch.Tensor,
    early_logits: torch.Tensor,
    *,
    alpha: float,
    beta: float = 0.0,
    for_sampling: bool = False,
    stop_grad_early: bool = True,
) -> torch.Tensor:
    """Apply LoopCD-Logits (arXiv:2610.02185 Eq. 3) with optional plausibility cutoff.

    Computes ``z' = z_R + alpha * (z_R - z_b)`` in float32. When ``beta > 0`` the
    plausibility truncation (mask tokens with ``p_R(v) < beta * max_w p_R(w)`` to
    ``-inf``) is applied **only** when ``for_sampling=True`` (generation paths:
    chat.py / eval_reasoning sampling). Scoring/eval paths (log-prob scoring, NLL/BPB,
    Brier, MC accuracy, training CE) must never receive ``-inf`` on gold tokens, so
    they call with the default ``for_sampling=False`` and get the unmasked guided
    logits (a safe, non-destructive fallback).
    """
    if alpha < 0.0:
        raise ValueError(f"loopcd_alpha must be >= 0, got {alpha}")
    if beta < 0.0 or beta > 1.0:
        raise ValueError(f"loopcd_beta must be in [0, 1], got {beta}")
    if alpha == 0.0 and (beta == 0.0 or not for_sampling):
        return final_logits
    z_f = final_logits.float()
    z_e = (early_logits.detach() if stop_grad_early else early_logits).float()
    guided = z_f + float(alpha) * (z_f - z_e)
    if beta > 0.0 and for_sampling:
        log_cutoff = math.log(float(beta))
        max_zf = z_f.max(dim=-1, keepdim=True).values
        plausible = (z_f - max_zf) >= log_cutoff
        guided = guided.masked_fill(~plausible, float("-inf"))
    return guided.to(dtype=final_logits.dtype)


class PerHeadRMSNorm(nn.Module):
    """Per-head RMSNorm with weight shape (n_heads, head_dim)."""

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(n_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rstd * self.weight.float()).to(dtype=x.dtype)


def _causal_dw_conv1d_eot_masked(
    x_ext: torch.Tensor,
    eot_ext: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    kernel_size: int,
) -> torch.Tensor:
    """Strictly causal depthwise Conv1D masking taps that cross an EOT boundary (0 host syncs).

    Args:
        x_ext: (B, dim, T + k - 1) left-padded or state-prepended signal.
        eot_ext: (B, T + k - 1) bool mask where True marks an EOT token (end of document).
        weight: (dim, 1, k) depthwise conv weight.
        bias: Optional (dim,) bias.
        kernel_size: k >= 1.
    Returns:
        (B, dim, T) output tensor where tap j (offset d = k - 1 - j) is zeroed whenever
        any token strictly between t - d and t (inclusive of t - d) is EOT.
    """
    k = kernel_size
    T = x_ext.shape[-1] - (k - 1)
    # Assign monotonically increasing document IDs after each EOT token:
    # token t belongs to doc_id = number of EOT tokens strictly before t.
    eot_i = eot_ext.to(dtype=torch.int32)
    doc_id = F.pad(eot_i[:, :-1].cumsum(dim=1), (1, 0), value=0)
    cur_doc = doc_id[:, k - 1 :]  # (B, T)

    w = weight.squeeze(1)  # (dim, k)
    if w.dtype != x_ext.dtype:
        w = w.to(dtype=x_ext.dtype)
    out = torch.zeros((x_ext.shape[0], x_ext.shape[1], T), dtype=x_ext.dtype, device=x_ext.device)
    for j in range(k):
        tap_x = x_ext[:, :, j : j + T]
        tap_doc = doc_id[:, j : j + T]
        valid = (tap_doc == cur_doc).unsqueeze(1).to(dtype=x_ext.dtype)
        out = out + tap_x * valid * w[:, j].view(1, -1, 1)
    if bias is not None:
        b = bias if bias.dtype == x_ext.dtype else bias.to(dtype=x_ext.dtype)
        out = out + b.view(1, -1, 1)
    return out


def _get_eot_bitmask(eot_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """[B, T] uint8 EOT tap bitmask for the fused dw-conv kernel.

    P1-7 fix: the old code cached on (data_ptr(), _version, kernel_size) in a global
    python dict, mutating module-level state inside the compiled call path. That is
    incompatible with zero-graph-break torch.compile (data_ptr/_version are not
    traceable, and the dict mutation is a side effect dynamo cannot replay).

    The bitmask build is O(B*T*K) tensor ops (cumsum + pad + compare) - negligible
    next to the conv itself - so we now just compute it inline. This is fully
    torch.compile-clean: pure tensor ops, no data_ptr, no _version, no global state.
    If per-forward reuse across Canon-A/C layers is ever needed, the caller can
    compute it once and pass it down explicitly.
    """
    return build_eot_tap_bitmask(eot_mask, kernel_size)


class CausalDepthwiseConv1d(nn.Module):
    """Short causal depthwise Conv1D (Canon-A / Canon-C) with zero-init identity start."""

    def __init__(self, dim: int, kernel_size: int = 4, use_fused_ops: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.use_fused_ops = bool(use_fused_ops)
        self.dw_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            groups=dim,
            padding=0,
            bias=True,
        )
        nn.init.zeros_(self.dw_conv.weight)
        nn.init.zeros_(self.dw_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[LoopedKVCache] = None,
        cache_key: Optional[tuple[Any, ...]] = None,
        eot_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        bitmask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        x_in = x
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            x_in = x * vm.unsqueeze(-1).to(dtype=x.dtype)
            if eot_mask is not None:
                eot_mask = eot_mask & vm
        use_fused_eot = (
            self.use_fused_ops  # --no-fused-ops disables the CUDA EOT conv
            and eot_mask is not None
            and x_in.is_cuda
            and cache is None  # fused kernel handles the no-cache (training) path
            and self.kernel_size > 1
        )
        if use_fused_eot:
            # Reuse hoisted [B, T] uint8 bitmask when provided; compute inline otherwise.
            bm = bitmask if (bitmask is not None and self.kernel_size <= 8) else _get_eot_bitmask(eot_mask, self.kernel_size)
            w2d = self.dw_conv.weight.squeeze(1)  # (D, K)
            # Fold `x + out` inside the kernel when valid_mask is None (x_in IS x).
            if valid_mask is None:
                return fused_eot_dw_conv1d(
                    x_in, bm, w2d, self.dw_conv.bias, self.kernel_size, add_residual=True
                )
            out = fused_eot_dw_conv1d(
                x_in, bm, w2d, self.dw_conv.bias, self.kernel_size, add_residual=False
            )
            return x + out

        if cache is not None and cache_key is not None and self.kernel_size > 1:
            k_pad = self.kernel_size - 1
            state = cache.get_conv_state(cache_key)
            if state is None:
                state = torch.zeros((B, self.dim, k_pad), dtype=x.dtype, device=x.device)
            if self.use_fused_ops and T == 1 and x_in.is_cuda:
                eot_state = None
                if eot_mask is not None:
                    eot_state = cache.get_conv_eot_state(cache_key)
                    if eot_state is None:
                        eot_state = torch.zeros((B, k_pad), dtype=torch.bool, device=x.device)
                w2d = self.dw_conv.weight.squeeze(1)
                out_dec, new_state, new_eot = fused_eot_dw_conv1d_decode(
                    x_in,
                    state,
                    w2d,
                    self.dw_conv.bias,
                    self.kernel_size,
                    eot_state=eot_state,
                    eot_new=eot_mask,
                    x_residual=x,
                    add_residual=True,
                )
                if cache._spec_recording:
                    x_ext_rec = torch.cat((state, x_in.transpose(1, 2)), dim=-1)
                    eot_ext_rec = (
                        torch.cat((eot_state, eot_mask), dim=1)
                        if (eot_state is not None and eot_mask is not None)
                        else None
                    )
                    cache._record_spec_conv(cache_key, x_ext_rec, eot_ext_rec, k_pad=k_pad)
                cache.set_conv_state(cache_key, new_state)
                if new_eot is not None:
                    cache.set_conv_eot_state(cache_key, new_eot)
                return out_dec
            x_t = x_in.transpose(1, 2)
            x_ext = torch.cat((state, x_t), dim=-1)
            if eot_mask is not None:
                eot_state = cache.get_conv_eot_state(cache_key)
                if eot_state is None:
                    eot_state = torch.zeros((B, k_pad), dtype=torch.bool, device=x.device)
                eot_ext = torch.cat((eot_state, eot_mask), dim=1)
                out = _causal_dw_conv1d_eot_masked(
                    x_ext, eot_ext, self.dw_conv.weight, self.dw_conv.bias, self.kernel_size
                )
                cache._record_spec_conv(cache_key, x_ext, eot_ext, k_pad=k_pad)
                cache.set_conv_eot_state(cache_key, eot_ext[:, -k_pad:])
            else:
                out = F.conv1d(
                    x_ext, self.dw_conv.weight, self.dw_conv.bias, padding=0, groups=self.dim
                )
                cache._record_spec_conv(cache_key, x_ext, None, k_pad=k_pad)
            cache.set_conv_state(cache_key, x_ext[..., -k_pad:])
            return x + out.transpose(1, 2)

        x_t = x_in.transpose(1, 2)
        if self.kernel_size > 1:
            if eot_mask is not None:
                k_pad = self.kernel_size - 1
                x_ext = F.pad(x_t, (k_pad, 0), value=0.0)
                eot_ext = F.pad(eot_mask, (k_pad, 0), value=False)
                out = _causal_dw_conv1d_eot_masked(
                    x_ext, eot_ext, self.dw_conv.weight, self.dw_conv.bias, self.kernel_size
                )
            else:
                out = F.conv1d(
                    x_t,
                    self.dw_conv.weight,
                    self.dw_conv.bias,
                    padding=self.kernel_size - 1,
                    groups=self.dim,
                )[..., :T]
        else:
            out = self.dw_conv(x_t)
        return x + out.transpose(1, 2)


class FourierStepConditioner(nn.Module):
    """32-frequency Fourier continuous step conditioning + bounded FP32 AdaLN-Zero FiLM."""

    def __init__(self, dim: int, n_core_layers: int, n_freqs: int = 32) -> None:
        super().__init__()
        self.dim = dim
        self.n_core_layers = n_core_layers
        self.n_freqs = n_freqs
        d_feat = 2 * n_freqs
        # Log-spaced frequencies in [2*pi/64, 2*pi/4]: zero dead <0.05 rad modes,
        # zero wrap-aliasing through R=32 (fixes P0-3).
        log_min = math.log(2.0 * math.pi / 64.0)
        log_max = math.log(2.0 * math.pi / 4.0)
        freqs = torch.exp(torch.linspace(log_min, log_max, n_freqs, dtype=torch.float32))
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_feat, d_feat),
            nn.SiLU(),
        )
        self.step_proj = nn.Linear(d_feat, dim)
        self.film_proj = nn.Linear(d_feat, 2 * n_core_layers * dim)
        self._zero_init_outputs()

    def _zero_init_outputs(self) -> None:
        nn.init.zeros_(self.step_proj.weight)
        nn.init.zeros_(self.step_proj.bias)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(
        self, r: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Compute in FP32 to avoid BF16 1.0+eps (<0.0039) update underflow, and bound
        # FiLM scales to [0.5, 1.5] via 1.0 + 0.5*tanh(...) to prevent RMSNorm sign flips.
        with torch.amp.autocast(device_type=self.freqs.device.type, enabled=False):
            ang = float(r) * self.freqs.float()
            feat = torch.cat((ang.sin(), ang.cos()), dim=-1)
            w0 = self.mlp[0].weight.float()
            b0 = self.mlp[0].bias.float() if self.mlp[0].bias is not None else None
            h_r = F.silu(F.linear(feat, w0, b0))
            step_vec = F.linear(
                h_r,
                self.step_proj.weight.float(),
                self.step_proj.bias.float() if self.step_proj.bias is not None else None,
            ).to(dtype=dtype)
            scales = F.linear(
                h_r,
                self.film_proj.weight.float(),
                self.film_proj.bias.float() if self.film_proj.bias is not None else None,
            ).view(2, self.n_core_layers, self.dim)
            attn_scales = 1.0 + 0.5 * torch.tanh(scales[0])
            ffn_scales = 1.0 + 0.5 * torch.tanh(scales[1])
        return step_vec, attn_scales, ffn_scales


_SPLITMIX_C1 = 0xBF58476D1CE4E5B9 & 0x7FFFFFFFFFFFFFFF
_SPLITMIX_C2 = 0x94D049BB133111EB & 0x7FFFFFFFFFFFFFFF
_ENGRAM_POS_MASK = 0x7FFFFFFFFFFFFFFF


class EngramTableV2(EngramTable):
    """Opt-in EngramTable extension adding 1-gram canonical head and SplitMix64 finalizer."""

    def __init__(
        self,
        *args: Any,
        engram_1gram: bool = False,
        engram_splitmix64: bool = False,
        **kwargs: Any,
    ) -> None:
        init_std = kwargs.get("init_std", 0.02)
        super().__init__(*args, **kwargs)
        self.engram_1gram = bool(engram_1gram)
        self.use_splitmix64 = bool(engram_splitmix64)
        if self.engram_1gram:
            # Always size table_1gram to vocab_size + 1 so checkpoint load_state_dict(strict=True)
            # never fails across tokenizer vs identity canon_table on resume/KD/eval.
            self.table_1gram = nn.Embedding(self.vocab_size + 1, self.d_head)
            nn.init.normal_(self.table_1gram.weight, mean=0.0, std=init_std)
            self.engram_dim = self.n_heads * self.d_head + self.d_head
        else:
            self.table_1gram = None

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        if self.table_1gram is not None:
            k = prefix + "table_1gram.weight"
            if k in state_dict:
                w = state_dict[k]
                expected_rows = self.vocab_size + 1
                if w.ndim == 2 and w.shape[1] == self.d_head and w.shape[0] < expected_rows:
                    padded = torch.zeros((expected_rows, self.d_head), dtype=w.dtype, device=w.device)
                    padded[: w.shape[0]] = w
                    state_dict[k] = padded
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self, input_ids: torch.Tensor, eot_token_id: Optional[int] = None
    ) -> torch.Tensor:
        return _engram_table_forward_with_cache(self, input_ids, cache=None, eot_token_id=eot_token_id)


class EngramGateV2(EngramGate):
    """Opt-in EngramGate extension adding per-loop gate_bias/gate_temp and zero-init dw_conv."""

    def __init__(
        self,
        *args: Any,
        engram_loop_gate_bias: bool = False,
        engram_zero_init_conv: bool = False,
        max_loops: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.use_loop_gate_bias = bool(engram_loop_gate_bias)
        self.use_zero_init_conv = bool(engram_zero_init_conv)
        if self.use_zero_init_conv:
            # Zero-init ONLY dw_conv.weight (never v_proj, avoiding 0-grad deadlock).
            nn.init.zeros_(self.dw_conv.weight)
            nn.init.zeros_(self.dw_conv.bias)
        if self.use_loop_gate_bias:
            bias_val = -1.0 if self.use_zero_init_conv else 0.0
            self.loop_gate_bias = nn.Parameter(torch.full((max_loops,), bias_val))
            self.loop_gate_temp = nn.Parameter(torch.ones(max_loops))
            self.gate_bias = None
        elif self.use_zero_init_conv:
            self.loop_gate_bias = None
            self.loop_gate_temp = None
            self.gate_bias = nn.Parameter(torch.full((1,), -1.0))
        else:
            self.loop_gate_bias = None
            self.loop_gate_temp = None
            self.gate_bias = None


def _engram_table_forward_with_cache(
    table: nn.Module,
    input_ids: torch.Tensor,
    cache: Optional[LoopedKVCache] = None,
    eot_token_id: Optional[int | Sequence[int]] = None,
    valid_mask: Optional[torch.Tensor] = None,
    eot_token_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Run EngramTable (v1, v2, or v4) with optional 2-token canonical history ring buffer."""
    if cache is not None and bool(getattr(table, "_freq_mask_active", False)):
        raise RuntimeError(
            "Engram frequency masking cannot be active during KV-cached decoding; "
            "call engram_table.set_freq_mask_active(False) before inference."
        )
    if eot_token_ids is not None:
        resolved_eot: tuple[int, ...] = tuple(int(x) for x in eot_token_ids)
    elif eot_token_id is not None:
        if isinstance(eot_token_id, (tuple, list, set)):
            resolved_eot = tuple(int(x) for x in eot_token_id)
        else:
            resolved_eot = (int(eot_token_id),)
    else:
        t_eots = getattr(table, "eot_token_ids", None)
        if t_eots:
            resolved_eot = tuple(int(x) for x in t_eots)
        elif getattr(table, "eot_token_id", None) is not None:
            resolved_eot = (int(table.eot_token_id),)
        else:
            resolved_eot = ()

    if isinstance(table, EngramTableV4):
        prev_c = cache.engram_canon_history if cache is not None else None
        out = table(
            input_ids,
            eot_token_ids=resolved_eot if resolved_eot else None,
            prev_canon=prev_c,
            valid_mask=valid_mask,
        )
        if cache is not None:
            c_cur = table.canon_table[input_ids]
            vm_v4: Optional[torch.Tensor] = None
            if valid_mask is not None:
                vm_v4 = valid_mask.to(device=c_cur.device, dtype=torch.bool)
                c_cur = c_cur.masked_fill(~vm_v4, 0)
            B, T = c_cur.shape
            if prev_c is None:
                hist = torch.zeros((B, 2), dtype=c_cur.dtype, device=c_cur.device)
            elif prev_c.shape[1] < 2:
                hist = F.pad(prev_c, (2 - prev_c.shape[1], 0), value=0)
            else:
                hist = prev_c[:, -2:]
            is_eot = build_eot_mask(input_ids, resolved_eot)
            if is_eot is not None:
                if vm_v4 is not None:
                    is_eot = is_eot & vm_v4
                c_saved = c_cur.masked_fill(is_eot, 0)
                c_ext_v4 = torch.cat((hist, c_saved), dim=1)
                if cache._spec_recording:
                    cache._record_spec_engram(c_ext_v4, is_eot=is_eot)
                new_hist = c_ext_v4[:, -2:]
                if T > 0:
                    new_hist = new_hist.masked_fill(is_eot[:, -1:].to(dtype=torch.bool), 0)
                cache.set_engram_canon_history(new_hist)
            else:
                c_ext_v4 = torch.cat((hist, c_cur), dim=1)
                if cache._spec_recording:
                    cache._record_spec_engram(c_ext_v4, is_eot=None)
                cache.set_engram_canon_history(c_ext_v4[:, -2:])
        return out

    if cache is None and valid_mask is None and type(table) is EngramTable:
        return table(input_ids, eot_token_ids=resolved_eot if resolved_eot else None)

    c0 = table._canonicalize(input_ids)  # (B, T), int64
    vm: Optional[torch.Tensor] = None
    if valid_mask is not None:
        vm = valid_mask.to(device=c0.device, dtype=torch.bool)
        c0 = c0.masked_fill(~vm, 0)
    B, T = c0.shape
    is_eot_all = build_eot_mask(input_ids, resolved_eot)
    if cache is not None:
        hist = cache.engram_canon_history
        if hist is None:
            hist = torch.zeros((B, 2), dtype=torch.int64, device=c0.device)
        c_ext = torch.cat((hist, c0), dim=1)  # (B, 2 + T)
        c2 = c_ext[:, 0:T]
        c1 = c_ext[:, 1 : T + 1]
        c0_cur = c_ext[:, 2 : T + 2]
        if is_eot_all is not None:
            is_eot = is_eot_all & vm if vm is not None else is_eot_all
            eot_m1 = F.pad(is_eot[:, :-1], (1, 0), value=False)[:, :T]
            eot_m2 = F.pad(is_eot[:, :-2], (2, 0), value=False)[:, :T]
            c1 = c1.masked_fill(eot_m1, 0)
            c2 = c2.masked_fill(eot_m1 | eot_m2 | c1.eq(0), 0)
            c_saved = c0.masked_fill(is_eot, 0)
            c_ext_saved = torch.cat((hist, c_saved), dim=1)
            if cache._spec_recording:
                cache._record_spec_engram(c_ext_saved, is_eot=is_eot)
            new_hist = c_ext_saved[:, -2:]
            if T > 0:
                new_hist = new_hist.masked_fill(is_eot[:, -1:].to(dtype=torch.bool), 0)
            cache.set_engram_canon_history(new_hist)
        else:
            c2 = c2.masked_fill(c1.eq(0), 0)
            if cache._spec_recording:
                cache._record_spec_engram(c_ext, is_eot=None)
            cache.set_engram_canon_history(c_ext[:, -2:])
    else:
        c0_cur = c0
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
        if is_eot_all is not None:
            is_eot = is_eot_all & vm if vm is not None else is_eot_all
            eot_m1 = F.pad(is_eot[:, :-1], (1, 0), value=False)[:, :T]
            eot_m2 = F.pad(is_eot[:, :-2], (2, 0), value=False)[:, :T]
            c1 = c1.masked_fill(eot_m1, 0)
            c2 = c2.masked_fill(eot_m1 | eot_m2, 0)

    h = (
        (c2.unsqueeze(-1) * table._hash_m_c2)
        ^ (c1.unsqueeze(-1) * table._hash_m_c1)
        ^ (c0_cur.unsqueeze(-1) * table._hash_m_c0)
    ) & _ENGRAM_POS_MASK
    if getattr(table, "use_splitmix64", False):
        h = (h ^ (h >> 30)) & _ENGRAM_POS_MASK
        h = (h * _SPLITMIX_C1) & _ENGRAM_POS_MASK
        h = (h ^ (h >> 27)) & _ENGRAM_POS_MASK
        h = (h * _SPLITMIX_C2) & _ENGRAM_POS_MASK
        h = (h ^ (h >> 31)) & _ENGRAM_POS_MASK

    indices = torch.remainder(h, table._table_primes) + table._table_offsets
    if table.total_rows < (1 << 31):
        indices = indices.to(dtype=torch.int32)
    gathered = F.embedding(indices, table.table.weight)
    if getattr(table, "use_count_sketch", False):
        signs = (1 - 2 * ((h >> 61) & 1)).to(dtype=gathered.dtype).unsqueeze(-1)
        gathered = gathered * signs
    engram = gathered.reshape(B, T, table.n_heads * table.d_head)
    if getattr(table, "engram_1gram", False) and getattr(table, "table_1gram", None) is not None:
        e1 = F.embedding(c0_cur, table.table_1gram.weight)
        engram = torch.cat((e1, engram), dim=-1)
    return table.dropout(engram)


# Exact offset so 0.1 + softplus(1.0 - _SOFTPLUS_TEMP_OFFSET) == 1.0 at init temp=1.0
_SOFTPLUS_TEMP_OFFSET = 1.0 - math.log(math.expm1(0.9))


def _engram_gate_forward_residual(
    gate: EngramGate,
    delta: torch.Tensor,
    residual: Optional[torch.Tensor],
    k_n: torch.Tensor,
    v: torch.Tensor,
    cache: Optional[LoopedKVCache] = None,
    cache_key: Optional[tuple[Any, ...]] = None,
    loop_idx: Optional[int] = None,
    max_trained_loops: Optional[int] = None,
    eot_mask: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run EngramGate (v1 or v2) with optional Conv1D ring buffer, EOT masking, and per-loop bias/temp."""
    if cache is None and eot_mask is None and valid_mask is None and type(gate) is EngramGate:
        return gate.forward_with_kv_residual(delta, residual, k_n, v)

    if residual is not None:
        if gate.use_fused_ops:
            q_n, h = fused_add_rms_norm(delta, residual, gate.h_norm.weight, gate.h_norm.eps)
        else:
            h = delta + residual
            q_n = gate.h_norm(h)
    else:
        h = delta
        q_n = gate.h_norm(h)

    k_n_h = k_n if k_n.dtype == q_n.dtype else k_n.to(dtype=q_n.dtype)
    v_h = v if v.dtype == q_n.dtype else v.to(dtype=q_n.dtype)
    gate_logits = (q_n * k_n_h).sum(dim=-1, keepdim=True) * gate.scale
    if isinstance(gate, EngramGateV2):
        if gate.loop_gate_bias is not None and loop_idx is not None:
            cap = gate.loop_gate_bias.shape[0]
            if max_trained_loops is not None and max_trained_loops > 0:
                cap = min(cap, int(max_trained_loops))
            r_c = min(int(loop_idx), cap - 1)
            # Smooth positive temperature strictly > 0.1 and exact 1.0 at init temp=1.0 (fixes P0-3).
            temp_pos = 0.1 + F.softplus(gate.loop_gate_temp[r_c].float() - _SOFTPLUS_TEMP_OFFSET)
            gate_logits = (
                gate_logits * temp_pos.to(dtype=gate_logits.dtype)
                + gate.loop_gate_bias[r_c].to(dtype=gate_logits.dtype)
            )
        elif gate.gate_bias is not None:
            gate_logits = gate_logits + gate.gate_bias.to(dtype=gate_logits.dtype)
    alpha = torch.sigmoid(gate_logits)

    gv = alpha * v_h  # (B, T, dim)
    if valid_mask is not None:
        vm = valid_mask.to(device=gv.device, dtype=torch.bool)
        gv = gv * vm.unsqueeze(-1).to(dtype=gv.dtype)
        if eot_mask is not None:
            eot_mask = eot_mask & vm
    B, T, _ = gv.shape
    gv_t = gv.transpose(1, 2)  # (B, dim, T)
    if cache is not None and cache_key is not None and gate.conv_kernel > 1:
        k_pad = gate.conv_kernel - 1
        state = cache.get_conv_state(cache_key)
        if state is None:
            state = torch.zeros((B, gate.dim, k_pad), dtype=gv.dtype, device=gv.device)
        gv_ext = torch.cat((state, gv_t), dim=-1)
        if eot_mask is not None:
            eot_state = cache.get_conv_eot_state(cache_key)
            if eot_state is None:
                eot_state = torch.zeros((B, k_pad), dtype=torch.bool, device=gv.device)
            eot_ext = torch.cat((eot_state, eot_mask), dim=1)
            conv_out = _causal_dw_conv1d_eot_masked(
                gv_ext, eot_ext, gate.dw_conv.weight, gate.dw_conv.bias, gate.conv_kernel
            )
            cache._record_spec_conv(cache_key, gv_ext, eot_ext, k_pad=k_pad)
            cache.set_conv_eot_state(cache_key, eot_ext[:, -k_pad:])
        else:
            conv_out = F.conv1d(
                gv_ext,
                gate.dw_conv.weight,
                gate.dw_conv.bias,
                padding=0,
                groups=gate.dim,
            )
            cache._record_spec_conv(cache_key, gv_ext, None, k_pad=k_pad)
        cache.set_conv_state(cache_key, gv_ext[..., -k_pad:])
    elif gate.conv_kernel > 1:
        if eot_mask is not None:
            k_pad = gate.conv_kernel - 1
            gv_ext = F.pad(gv_t, (k_pad, 0), value=0.0)
            eot_ext = F.pad(eot_mask, (k_pad, 0), value=False)
            conv_out = _causal_dw_conv1d_eot_masked(
                gv_ext, eot_ext, gate.dw_conv.weight, gate.dw_conv.bias, gate.conv_kernel
            )
        else:
            conv_out = F.conv1d(
                gv_t,
                gate.dw_conv.weight,
                gate.dw_conv.bias,
                padding=gate.conv_kernel - 1,
                groups=gate.dim,
            )[..., :T]
    else:
        conv_out = gate.dw_conv(gv_t)
    conv_out = F.silu(conv_out).transpose(1, 2)
    return conv_out, h


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, unit_rms: bool = False) -> None:
        super().__init__()
        self.eps = float(eps)
        self.unit_rms = bool(unit_rms)
        self.weight = nn.Parameter(torch.ones(dim))

    def effective_weight(self, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = self.weight
        if self.unit_rms:
            w_in = w if w.dtype in (torch.float32, torch.float64) else w.float()
            with torch.amp.autocast(device_type=w.device.type, enabled=False):
                w = F.rms_norm(w_in, (w_in.shape[0],), None, self.eps).to(dtype=w.dtype)
        return w if scale is None else (w * scale)

    def forward(
        self,
        x: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        eff_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = eff_weight if eff_weight is not None else self.effective_weight(scale)
        if w.dtype != x.dtype:
            w = w.to(dtype=x.dtype)
        # Disable autocast around F.rms_norm so AutocastCUDA does not upcast bf16
        # activations to fp32; F.rms_norm already accumulates variance/rsqrt in fp32
        # internally and dispatches to the fused CUDA kernel when input/weight dtypes match.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return F.rms_norm(x, (w.shape[0],), w, self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 100_000.0,
        prope_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.prope_fraction = float(prope_fraction)
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        if 0.0 < self.prope_fraction < 1.0:
            n_rot = max(1, int(round((head_dim // 2) * self.prope_fraction)))
            inv_freq[n_rot:] = 0.0
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._cached_len = 0
        self._typed_cache: dict[tuple[torch.dtype, torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._nope_cache: dict[tuple[torch.dtype, torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        alloc_len = max(int(seq_len), int(self._cached_len * 1.5)) if self._cached_len > 0 else int(seq_len)
        t = torch.arange(alloc_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        # BTHD broadcast layout (1, T, 1, head_dim // 2) so RoPE runs before transpose(1, 2)
        # and Q/K/V enter SDPA with identical BTHD-transposed strides.
        cos = freqs.cos()[None, :, None, :]
        sin = freqs.sin()[None, :, None, :]
        self._buffers["cos_cached"] = cos
        self._buffers["sin_cached"] = sin
        self._cached_len = alloc_len
        self._typed_cache.clear()
        self._nope_cache.clear()

    def _get_typed_tables(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if dtype == self.cos_cached.dtype:
            return self.cos_cached, self.sin_cached
        key = (dtype, self.cos_cached.device, self._cached_len)
        cached = self._typed_cache.get(key)
        if cached is None:
            cached = (self.cos_cached.to(dtype=dtype), self.sin_cached.to(dtype=dtype))
            self._typed_cache[key] = cached
        return cached

    def buffer_signature(self) -> tuple[Any, ...]:
        """Return a pointer-and-length signature of all live RoPE/NoPE cached buffers."""
        typed_sig = tuple(
            sorted(
                (str(k[0]), str(k[1]), int(k[2]), int(v[0].data_ptr()), int(v[1].data_ptr()))
                for k, v in self._typed_cache.items()
            )
        )
        nope_sig = tuple(
            sorted(
                (str(k[0]), str(k[1]), int(k[2]), int(v[0].data_ptr()), int(v[1].data_ptr()))
                for k, v in self._nope_cache.items()
            )
        )
        return (
            int(self._cached_len),
            int(self.cos_cached.data_ptr()),
            int(self.sin_cached.data_ptr()),
            typed_sig,
            nope_sig,
        )

    def nope(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached identity (cos=1, sin=0) buffers for NoPE layers without per-step allocs."""
        if seq_len > self._cached_len:
            self._build_cache(seq_len)
        key = (dtype, self.cos_cached.device, self._cached_len)
        cached = self._nope_cache.get(key)
        if cached is None:
            shape = self.cos_cached.shape
            dev = self.cos_cached.device
            cached = (
                torch.ones(shape, dtype=dtype, device=dev),
                torch.zeros(shape, dtype=dtype, device=dev),
            )
            self._nope_cache[key] = cached
        cos_n, sin_n = cached
        return cos_n[:, :seq_len, :, :], sin_n[:, :seq_len, :, :]

    def forward(
        self, seq_len: int, dtype: torch.dtype, offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + seq_len
        if end > self._cached_len:
            self._build_cache(end)
        cos_src, sin_src = self._get_typed_tables(dtype)
        return (
            cos_src[:, offset:end, :, :],
            sin_src[:, offset:end, :, :],
        )

    def ensure_capacity(
        self, max_seq_len: int, dtype: Optional[torch.dtype] = None, *, with_nope: bool = False
    ) -> None:
        """Pre-size RoPE (and optional typed / NoPE) tables so decode capture never reallocates."""
        needed = max(1, int(max_seq_len))
        if needed > self._cached_len:
            self._build_cache(needed)
        if dtype is not None:
            self._get_typed_tables(dtype)
        if with_nope and dtype is not None:
            self.nope(1, dtype)

    def forward_positions(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
        max_pos_hint: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather per-token RoPE (cos, sin) of shape (B, T, 1, head_dim // 2) for arbitrary position_ids."""
        if max_pos_hint is not None:
            needed = max(1, int(max_pos_hint))
        else:
            needed = (int(position_ids.max().item()) + 1) if position_ids.numel() > 0 else 1
        if needed > self._cached_len:
            self._build_cache(needed)
        cos_src, sin_src = self._get_typed_tables(dtype)
        pos = position_ids.to(device=cos_src.device, dtype=torch.long)
        cos_tbl = cos_src[0, :, 0, :]  # (L, head_dim // 2)
        sin_tbl = sin_src[0, :, 0, :]
        return F.embedding(pos, cos_tbl).unsqueeze(2), F.embedding(pos, sin_tbl).unsqueeze(2)


def _prepare_cache_masks_and_positions(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    cache: Optional[LoopedKVCache],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[int], bool]:
    """Resolve `(sdpa_attn_mask, cur_attn_mask, pos_ids, pos_max_hint, use_static_decode)`.

    For dynamic caches (or `cache is None`), delegates to `_resolve_padding_and_positions`
    and `_build_sdpa_attn_mask` with zero behavior change.
    For static-capacity caches (`cache.is_static`), handles both prefill (`T >= 1`, slice
    write into preallocated buffers) and graph-safe T=1 decode (in-place `index_copy_` on
    the fixed `[B, 1, 1, C]` mask, device-side RoPE `pos_ids`, and `pos_max_hint=C` with
    zero host `.item()` syncs and zero `torch.cat` allocations).
    """
    B, T = input_ids.shape
    device = input_ids.device

    if cache is None or not cache.is_static:
        offset = cache.seq_len if cache is not None else 0
        full_attn_mask, cur_attn_mask, pos_ids, pos_max_hint = _resolve_padding_and_positions(
            input_ids, attention_mask, position_ids, cache
        )
        sdpa_attn_mask = (
            _build_sdpa_attn_mask(full_attn_mask, offset, T)
            if full_attn_mask is not None
            else None
        )
        return sdpa_attn_mask, cur_attn_mask, pos_ids, pos_max_hint, False

    assert cache.static_capacity is not None
    cap = int(cache.static_capacity)
    cache._ensure_static_buffers(B, device)
    assert cache._static_attn_mask is not None
    assert cache._static_idx_range is not None
    assert cache._pos_tensor is not None
    assert cache._static_valid_counts is not None
    assert cache._static_ones_b1 is not None

    use_static_decode = (T == 1) and (cache.seq_len > 0 or cache._in_graph_capture)

    def _normalize_pos_ids(p: torch.Tensor) -> torch.Tensor:
        pos = p.to(device=device, dtype=torch.long)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0).expand(B, -1)
        elif pos.ndim == 2 and pos.shape[0] == 1 and B > 1:
            pos = pos.expand(B, -1)
        if pos.shape != (B, T):
            raise ValueError(f"position_ids must have shape ({B}, {T}), got {tuple(pos.shape)}")
        return pos

    if use_static_decode:
        if not cache._in_graph_capture and cache.seq_len >= cap:
            raise ValueError(
                f"LoopedKVCache static_capacity={cap} exhausted at seq_len={cache.seq_len}"
            )
        if attention_mask is not None:
            am = attention_mask.to(device=device, dtype=torch.bool)
            if am.ndim != 2 or am.shape[0] != B:
                raise ValueError(
                    f"attention_mask must have shape (B, 1) or (B, T_total) with B={B}, got {tuple(am.shape)}"
                )
            cur_valid = am if am.shape[1] == 1 else am[:, -1:]
            cur_attn_mask: Optional[torch.Tensor] = cur_valid
            cache._has_padding_mask = True
        else:
            cur_valid = cache._static_ones_b1
            cur_attn_mask = cur_valid if cache._has_padding_mask else None

        pos_t = cache._pos_tensor
        cache._static_attn_mask.index_copy_(3, pos_t, cur_valid.view(B, 1, 1, 1))
        has_any = cache._static_attn_mask.any(dim=-1, keepdim=True)
        diag = cache._static_idx_range == pos_t.view(1, 1, 1, 1)
        sdpa_attn_mask = torch.where(has_any, cache._static_attn_mask, diag)

        # Always advance valid counts on direct static decode (outside runner/graph
        # capture, where decode_step owns the counter) so switching between explicit
        # and implicit position_ids across steps never repeats a stale RoPE position.
        if not cache._in_graph_capture:
            if cache._has_padding_mask or cur_attn_mask is not None:
                cache._static_valid_counts.add_(cur_valid.to(dtype=torch.long))
            else:
                cache._static_valid_counts.add_(1)

        if position_ids is not None:
            pos_ids = _normalize_pos_ids(position_ids)
        elif cache._has_padding_mask or cur_attn_mask is not None:
            pos_ids = (cache._static_valid_counts - 1).clamp(min=0)
        else:
            pos_ids = pos_t.view(1, 1).expand(B, 1)

        return sdpa_attn_mask, cur_attn_mask, pos_ids, cap, True

    # Static prefill or multi-token chunk (outside graph capture).
    offset = cache.seq_len
    if offset + T > cap:
        raise ValueError(
            f"LoopedKVCache static_capacity={cap} exceeded: offset={offset} + T={T} > {cap}"
        )

    cur_attn_mask = None
    sdpa_attn_mask = None
    pos_ids_out: Optional[torch.Tensor] = None
    if attention_mask is not None:
        am = attention_mask.to(device=device, dtype=torch.bool)
        if am.ndim != 2 or am.shape[0] != B:
            raise ValueError(
                f"attention_mask must have shape (B, T_total) or (B, T) with B={B}, got {tuple(am.shape)}"
            )
        if am.shape[1] == offset + T:
            full_am = am
            cur_valid_p = am[:, offset:]
        elif offset > 0 and am.shape[1] == T:
            prev_am = cache._static_attn_mask[:, 0, 0, :offset]
            full_am = torch.cat((prev_am, am), dim=1)
            cur_valid_p = am
        else:
            raise ValueError(
                f"attention_mask length {am.shape[1]} does not match past_len+T ({offset + T}) "
                f"or T ({T})"
            )
        cache._static_attn_mask[:, 0, 0, offset : offset + T].copy_(cur_valid_p)
        if offset == 0 and T < cap:
            cache._static_attn_mask[:, 0, 0, T:].zero_()
        cache._static_valid_counts.copy_(full_am.to(dtype=torch.long).sum(dim=-1, keepdim=True))
        cache._has_padding_mask = True
        cur_attn_mask = cur_valid_p
        sdpa_attn_mask = _build_sdpa_attn_mask(full_am, offset, T)
        if position_ids is None:
            full_pos = (full_am.to(dtype=torch.long).cumsum(dim=-1) - 1).clamp(min=0)
            pos_ids_out = full_pos[:, offset:]
    elif cache._has_padding_mask and offset > 0:
        cur_valid_p = torch.ones((B, T), dtype=torch.bool, device=device)
        cache._static_attn_mask[:, 0, 0, offset : offset + T].fill_(True)
        full_am = cache._static_attn_mask[:, 0, 0, : offset + T]
        cache._static_valid_counts.add_(T)
        cur_attn_mask = cur_valid_p
        sdpa_attn_mask = _build_sdpa_attn_mask(full_am, offset, T)
        if position_ids is None:
            full_pos = (full_am.to(dtype=torch.long).cumsum(dim=-1) - 1).clamp(min=0)
            pos_ids_out = full_pos[:, offset:]
    else:
        cache._static_attn_mask[:, 0, 0, offset : offset + T].fill_(True)
        if offset == 0 and T < cap:
            cache._static_attn_mask[:, 0, 0, T:].zero_()
        cache._static_valid_counts.fill_(offset + T)

    if position_ids is not None:
        pos_ids_out = _normalize_pos_ids(position_ids)

    return sdpa_attn_mask, cur_attn_mask, pos_ids_out, cap, False


def _resolve_padding_and_positions(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    cache: Optional[LoopedKVCache],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[int]]:
    """Resolve `(full_attn_mask, cur_attn_mask, pos_ids, pos_max_hint)` for left-padded decode."""
    B, T = input_ids.shape
    device = input_ids.device
    past_len = cache.seq_len if cache is not None else 0

    full_attn_mask: Optional[torch.Tensor] = None
    cur_attn_mask: Optional[torch.Tensor] = None
    if attention_mask is not None:
        am = attention_mask.to(device=device, dtype=torch.bool)
        if am.ndim != 2 or am.shape[0] != B:
            raise ValueError(
                f"attention_mask must have shape (B, T_total) or (B, T) with B={B}, got {tuple(am.shape)}"
            )
        if am.shape[1] == past_len + T:
            full_attn_mask = am
            cur_attn_mask = am[:, past_len:]
        elif cache is not None and past_len > 0 and am.shape[1] == T:
            prev_am = (
                cache.attention_mask
                if cache.attention_mask is not None
                else torch.ones((B, past_len), dtype=torch.bool, device=device)
            )
            full_attn_mask = torch.cat((prev_am.to(device=device, dtype=torch.bool), am), dim=1)
            cur_attn_mask = am
        else:
            raise ValueError(
                f"attention_mask length {am.shape[1]} does not match past_len+T ({past_len + T}) "
                f"or T ({T})"
            )
        if cache is not None:
            cache.attention_mask = full_attn_mask.detach()
    elif cache is not None and cache.attention_mask is not None:
        cur_attn_mask = torch.ones((B, T), dtype=torch.bool, device=device)
        full_attn_mask = torch.cat(
            (cache.attention_mask.to(device=device, dtype=torch.bool), cur_attn_mask), dim=1
        )
        cache.attention_mask = full_attn_mask.detach()

    pos_ids: Optional[torch.Tensor] = None
    pos_max_hint: Optional[int] = None
    if position_ids is not None:
        pos = position_ids.to(device=device, dtype=torch.long)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0).expand(B, -1)
        elif pos.ndim == 2 and pos.shape[0] == 1 and B > 1:
            pos = pos.expand(B, -1)
        if pos.shape != (B, T):
            raise ValueError(
                f"position_ids must have shape ({B}, {T}), got {tuple(pos.shape)}"
            )
        pos_ids = pos
    elif full_attn_mask is not None:
        full_pos = (full_attn_mask.to(dtype=torch.long).cumsum(dim=-1) - 1).clamp(min=0)
        pos_ids = full_pos[:, past_len:]
        pos_max_hint = past_len + T

    return full_attn_mask, cur_attn_mask, pos_ids, pos_max_hint


def _build_sdpa_attn_mask(
    full_attn_mask: torch.Tensor,
    past_len: int,
    q_len: int,
) -> torch.Tensor:
    """Build NaN-safe causal + key-padding boolean mask of shape `(B, 1, q_len, past_len + q_len)`."""
    total_k = full_attn_mask.shape[1]
    key_valid = full_attn_mask[:, None, None, :]  # (B, 1, 1, total_k)
    if past_len > 0 and q_len == 1:
        has_any = key_valid.any(dim=-1, keepdim=True)
        diag = torch.zeros((1, 1, 1, total_k), dtype=torch.bool, device=full_attn_mask.device)
        diag[..., -1] = True
        return torch.where(has_any, key_valid, diag)
    q_pos = torch.arange(past_len, total_k, device=full_attn_mask.device)[:, None]
    k_pos = torch.arange(total_k, device=full_attn_mask.device)[None, :]
    causal = (q_pos >= k_pos)[None, None, :, :]
    allowed = causal & key_valid
    has_any = allowed.any(dim=-1, keepdim=True)
    # Unmask the diagonal for all-masked pad query rows so softmax never produces NaN;
    # real tokens never attend to pad keys because key_valid is False for pad positions.
    diag = (q_pos == k_pos)[None, None, :, :]
    return torch.where(has_any, allowed, diag)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (..., D) with broadcastable cos/sin.

    Computes in FP64 when `x.dtype == torch.float64`, else FP32, and casts back to
    `x.dtype` so FP32 cached trig tables never silently promote BF16/FP16 Q/K tensors.
    """
    c_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_pair = x.to(dtype=c_dtype).unflatten(-1, (-1, 2))
    x1, x2 = x_pair.unbind(-1)
    c = cos if cos.dtype == c_dtype else cos.to(dtype=c_dtype)
    s = sin if sin.dtype == c_dtype else sin.to(dtype=c_dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(dtype=x.dtype)


_FAILED_SDPA_BACKENDS: set[tuple[str, int, torch.dtype, int, bool, bool]] = set()


def build_eot_mask(
    input_ids: torch.Tensor,
    eot_token_ids: Optional[int | Sequence[int]],
) -> Optional[torch.Tensor]:
    """Build `[B, T]` boolean EOT mask matching a single ID or multi-token set (e.g. `{248044, 248046}`)."""
    if eot_token_ids is None:
        return None
    if isinstance(eot_token_ids, int):
        return input_ids.eq(int(eot_token_ids))
    ids = tuple(int(x) for x in eot_token_ids)
    if not ids:
        return None
    mask = input_ids.eq(ids[0])
    for tid in ids[1:]:
        mask = mask | input_ids.eq(tid)
    return mask


def build_eot_doc_ids(eot_mask: torch.Tensor) -> torch.Tensor:
    """Assign monotonically increasing document IDs `[B, T]` starting a new doc after each EOT token."""
    B, T = eot_mask.shape
    if T == 0:
        return torch.empty((B, 0), dtype=torch.int64, device=eot_mask.device)
    shifted = F.pad(eot_mask[:, :-1].to(dtype=torch.int64), (1, 0), value=0)
    return shifted.cumsum(dim=-1)


def _build_doc_local_pos_ids(
    doc_boundary_mask: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """P0-07: Compile-safe zero-sync doc-local positions (padding-aware when valid_mask is set)."""
    B, T = doc_boundary_mask.shape
    if T == 0:
        return torch.empty((B, 0), dtype=torch.int64, device=doc_boundary_mask.device)
    new_doc = F.pad(doc_boundary_mask[:, :-1].to(dtype=torch.bool), (1, 0), value=False)
    if valid_mask is None:
        t = torch.arange(T, device=doc_boundary_mask.device, dtype=torch.int64).unsqueeze(0)
        doc_start = torch.where(new_doc, t, torch.zeros_like(t)).cummax(dim=1).values
        return t - doc_start
    v = valid_mask.to(device=doc_boundary_mask.device, dtype=torch.int64)
    c = v.cumsum(dim=1)
    c_before = c - v
    doc_base = torch.where(new_doc, c_before, torch.zeros_like(c_before)).cummax(dim=1).values
    return (c - doc_base - 1).clamp(min=0)


def _build_doc_local_pos_ids_from_doc_ids(
    doc_ids_cur: torch.Tensor,
    past_doc_ids: Optional[torch.Tensor] = None,
    full_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """P0-07: Doc-local positions for the current chunk `[B, T]` given optional cached `past_doc_ids`."""
    B, T = doc_ids_cur.shape
    if T == 0:
        return torch.empty((B, 0), dtype=torch.int64, device=doc_ids_cur.device)
    if past_doc_ids is not None and past_doc_ids.shape[1] > 0:
        full_doc = torch.cat((past_doc_ids.to(device=doc_ids_cur.device), doc_ids_cur), dim=1)
    else:
        full_doc = doc_ids_cur
    L = full_doc.shape[1]
    new_doc = F.pad(full_doc[:, 1:] != full_doc[:, :-1], (1, 0), value=False)
    if full_valid_mask is None:
        t = torch.arange(L, device=full_doc.device, dtype=torch.int64).unsqueeze(0)
        doc_start = torch.where(new_doc, t, torch.zeros_like(t)).cummax(dim=1).values
        return (t - doc_start)[:, L - T :]
    v = full_valid_mask.to(device=full_doc.device, dtype=torch.int64)
    c = v.cumsum(dim=1)
    c_before = c - v
    doc_base = torch.where(new_doc, c_before, torch.zeros_like(c_before)).cummax(dim=1).values
    return (c - doc_base - 1).clamp(min=0)[:, L - T :]


def build_eot_doc_attn_mask(
    doc_ids: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build NaN-safe causal + same-document boolean mask `(B, 1, T, T)` for SDPA."""
    B, T = doc_ids.shape
    device = doc_ids.device
    pos = torch.arange(T, device=device)
    causal = (pos[:, None] >= pos[None, :])[None, :, :]  # (1, T, T)
    same_doc = doc_ids[:, :, None].eq(doc_ids[:, None, :])  # (B, T, T)
    allowed = causal & same_doc
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        allowed = allowed & vm[:, None, :]
        has_any = allowed.any(dim=-1, keepdim=True)
        diag = (pos[:, None] == pos[None, :])[None, :, :]
        allowed = torch.where(has_any, allowed, diag)
    return allowed.unsqueeze(1)


def build_eot_doc_attn_mask_cached(
    past_doc_ids: torch.Tensor,
    cur_doc_ids: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build the NaN-safe causal + same-document mask `(B, 1, T, past+T)` for a cached chunk.

    P1-12: `past_doc_ids` holds the absolute doc IDs of the `past` cached
    positions `(B, past)`; `cur_doc_ids` the absolute doc IDs of the current
    chunk `(B, T)` (already offset so doc numbering continues across chunks).
    `valid_mask`, when given, is the full `(B, past+T)` key-validity mask.
    """
    B, T = cur_doc_ids.shape
    past = past_doc_ids.shape[1]
    device = cur_doc_ids.device
    total = past + T
    full_doc = torch.cat((past_doc_ids.to(device=device), cur_doc_ids), dim=1)  # (B, total)
    q_pos = torch.arange(past, total, device=device)[:, None]  # (T, 1)
    k_pos = torch.arange(total, device=device)[None, :]  # (1, total)
    causal = (q_pos >= k_pos)[None, None, :, :]  # (1, 1, T, total)
    same_doc = cur_doc_ids[:, :, None].eq(full_doc[:, None, :]).unsqueeze(1)  # (B, 1, T, total)
    allowed = causal & same_doc
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        allowed = allowed & vm[:, None, None, :]
    has_any = allowed.any(dim=-1, keepdim=True)
    diag = (q_pos == k_pos)[None, None, :, :]
    allowed = torch.where(has_any, allowed, diag)
    return allowed


def _resolve_eot_doc_mask(
    input_ids: torch.Tensor,
    eot_mask: torch.Tensor,
    cache: Optional[LoopedKVCache],
    sdpa_attn_mask: Optional[torch.Tensor],
    cur_attn_mask: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], Any, Optional[torch.Tensor]]:
    """P1-12: apply the EOT block-diagonal doc mask for cached or uncached forwards.

    Returns `(sdpa_attn_mask, flex_block_mask, cur_doc_ids)`: the boolean SDPA
    mask (None when FlexAttention carries the mask), the FlexAttention BlockMask
    (None when a boolean mask is used), and the ABSOLUTE doc IDs of the current
    chunk for the caller to record via `LoopedKVCache.append_doc_ids`.

    Cached prefill/decode is supported for dynamic caches by tracking per-slot
    doc IDs in the cache; static-capacity (CUDAGraph) caches and caches that
    already hold positions without recorded doc IDs raise an explicit error
    instead of silently leaking cross-doc attention.
    """
    B, T = input_ids.shape
    device = input_ids.device
    doc_ids_cur = build_eot_doc_ids(eot_mask)
    if cache is None:
        if input_ids.is_cuda and sdpa_attn_mask is None:
            return sdpa_attn_mask, build_eot_flex_block_mask(doc_ids_cur, block_size=128), doc_ids_cur
        return build_eot_doc_attn_mask(doc_ids_cur, valid_mask=cur_attn_mask), None, doc_ids_cur
    if cache.is_static:
        raise RuntimeError(
            "use_eot_doc_mask=True is not supported with static-capacity (CUDAGraph) "
            "KV caches: per-slot document IDs cannot be tracked device-side during "
            "graph capture/replay. Use a dynamic LoopedKVCache or disable "
            "use_eot_doc_mask."
        )
    offset = int(cache.seq_len)
    past_doc = cache.doc_ids
    if offset > 0 and (
        past_doc is None
        or past_doc.shape[1] != offset
        or past_doc.shape[0] != B
        or cache.doc_id_base is None
    ):
        raise RuntimeError(
            "use_eot_doc_mask=True with a KV cache that already holds positions but has "
            f"no recorded document IDs (cache.seq_len={offset}): refusing to decode "
            "because cross-doc attention would leak. Start a fresh cache with doc "
            "masking enabled from the first prefill."
        )
    if past_doc is None:
        past_doc = torch.empty((B, 0), dtype=torch.int64, device=device)
    base = cache.doc_id_base
    if base is None:
        base = torch.zeros((B,), dtype=torch.int64, device=device)
    doc_ids_cur = doc_ids_cur + base.to(device=device).unsqueeze(1)
    valid_full: Optional[torch.Tensor] = None
    if cur_attn_mask is not None or cache.attention_mask is not None:
        past_valid = (
            cache.attention_mask[:, :offset].to(device=device, dtype=torch.bool)
            if cache.attention_mask is not None
            else torch.ones((B, offset), dtype=torch.bool, device=device)
        )
        cur_valid = (
            cur_attn_mask.to(device=device, dtype=torch.bool)
            if cur_attn_mask is not None
            else torch.ones((B, T), dtype=torch.bool, device=device)
        )
        valid_full = torch.cat((past_valid, cur_valid), dim=1)
    doc_mask = build_eot_doc_attn_mask_cached(past_doc, doc_ids_cur, valid_mask=valid_full)
    return doc_mask, None, doc_ids_cur


def build_eot_flex_block_mask(
    doc_ids: torch.Tensor,
    *,
    block_size: int = 128,
) -> Any:
    """Build a FlexAttention `BlockMask` enforcing strict causal + same-doc masking."""
    from torch.nn.attention.flex_attention import create_block_mask

    B, T = doc_ids.shape

    def _doc_causal_mod(b, _h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    return create_block_mask(
        _doc_causal_mod,
        B=B,
        H=None,
        Q_LEN=T,
        KV_LEN=T,
        device=doc_ids.device,
        BLOCK_SIZE=int(block_size),
    )


def _run_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    enable_gqa: bool,
    sdpa_backend: str = "auto",
    is_causal: bool = True,
    attn_mask: Optional[torch.Tensor] = None,
    block_mask: Any = None,
) -> torch.Tensor:
    if block_mask is not None:
        from torch.nn.attention.flex_attention import flex_attention

        return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)

    effective_is_causal = False if attn_mask is not None else bool(is_causal)
    sdpa_kwargs: dict[str, Any] = {
        "enable_gqa": enable_gqa,
        "is_causal": effective_is_causal,
    }
    if attn_mask is not None:
        sdpa_kwargs["attn_mask"] = attn_mask

    if sdpa_backend == "auto" or not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)

    # Bug #7 fix: key failure cache by (backend_name, device_index, dtype, head_dim, is_causal, has_mask)
    # so one non-causal or fp32 failure never poisons BF16 causal layers.
    fail_key = (
        sdpa_backend,
        q.device.index if q.device.index is not None else 0,
        q.dtype,
        int(q.shape[-1]),
        effective_is_causal,
        attn_mask is not None,
    )
    if fail_key in _FAILED_SDPA_BACKENDS:
        return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)

    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend_map = {
        "cudnn": [SDPBackend.CUDNN_ATTENTION],
        "flash": [SDPBackend.FLASH_ATTENTION],
        "efficient": [SDPBackend.EFFICIENT_ATTENTION],
        "math": [SDPBackend.MATH],
    }
    if sdpa_backend not in backend_map:
        raise ValueError(f"Unknown sdpa_backend {sdpa_backend!r}")
    try:
        with sdpa_kernel(backend_map[sdpa_backend]):
            return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
    except RuntimeError as err:
        _FAILED_SDPA_BACKENDS.add(fail_key)
        warnings.warn(
            f"SDPA backend {sdpa_backend!r} failed ({err}); falling back to auto (cached).",
            RuntimeWarning,
            stacklevel=2,
        )
        return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)


_GQA_LSE_BACKEND_TRITON = 0
_GQA_LSE_BACKEND_FLASH = 1
_GQA_LSE_BACKEND_CUDNN = 2
_GQA_LSE_BACKEND_CACHE: dict[tuple[int, torch.dtype, int, int, int, bool, str], int] = {}


def _gqa_lse_backend_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run selected LSE-returning attention backend returning `(out_raw, lse_raw_3d)`."""
    if backend == _GQA_LSE_BACKEND_CUDNN:
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        out_raw, lse_4d, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_c, k_c, v_c, None, True, 0.0, bool(is_causal), False, scale=float(sm_scale)
        )
        lse_3d = (lse_4d.squeeze(-1) if lse_4d.ndim == 4 else lse_4d).to(dtype=torch.float32).contiguous()
        return out_raw, lse_3d
    if backend == _GQA_LSE_BACKEND_FLASH:
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        out_raw, lse_raw, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_c, k_c, v_c, 0.0, bool(is_causal), False, scale=float(sm_scale)
        )
        lse_3d = (lse_raw.squeeze(-1) if lse_raw.ndim == 4 else lse_raw).to(dtype=torch.float32).contiguous()
        return out_raw, lse_3d
    out_raw, lse_raw = _triton_gqa_gated_attn_fwd_op(
        q, k, v, None, None, bool(is_causal), float(sm_scale), False
    )
    lse_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    lse_3d = lse_raw.to(dtype=lse_dtype).contiguous()
    return out_raw, lse_3d


def _is_non_overlapping_and_dense(t: torch.Tensor) -> bool:
    """Pure-Python equivalent of ATen `is_non_overlapping_and_dense` (no private C++ bindings)."""
    if t.numel() <= 1:
        return True
    dims = [(int(st), int(sz)) for st, sz in zip(t.stride(), t.shape) if int(sz) > 1]
    dims.sort(key=lambda x: x[0])
    expected = 1
    for st, sz in dims:
        if st <= 0 or st != expected:
            return False
        expected *= sz
    return True


def _canonicalize_like(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Ensure `src` matches `torch.empty_like(ref)` shape/strides/dtype (zero-copy when matching).

    Callers pass freshly allocated outputs (`dq/dk/dv`, `out_sink`); if `src` shares
    storage with `ref` (e.g. direct call or 0-byte empty tensor), allocate a fresh
    `torch.empty_like(ref)` copy to preserve the `custom_op` / `opcheck` non-aliasing contract.
    """
    if (
        src.shape == ref.shape
        and src.dtype == ref.dtype
        and src.device == ref.device
        and src.stride() == ref.stride()
        and _is_non_overlapping_and_dense(src)
        and src.untyped_storage().data_ptr() != ref.untyped_storage().data_ptr()
    ):
        return src
    out = torch.empty_like(ref)
    out.copy_(src)
    return out


def _gqa_lse_backend_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run selected LSE-consuming attention backward with distinct cuDNN vs Flash arg orders."""
    if backend == _GQA_LSE_BACKEND_CUDNN:
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        out_c = out_sink if out_sink.stride() == q_c.stride() else torch.empty_like(q_c).copy_(out_sink)
        go_c = grad_out if grad_out.stride() == out_c.stride() else torch.empty_like(out_c).copy_(grad_out)
        lse_4d = lse_sink.to(dtype=torch.float32).contiguous().unsqueeze(-1)
        philox_seed = torch.zeros((), dtype=torch.int64, device=q.device)
        philox_offset = torch.zeros((), dtype=torch.int64, device=q.device)
        max_q = int(q.shape[2])
        max_k = int(k.shape[2])
        # cuDNN backward arg order: philox_seed, philox_offset BEFORE attn_bias..is_causal.
        dq, dk, dv = torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
            go_c,
            q_c,
            k_c,
            v_c,
            out_c,
            lse_4d,
            philox_seed,
            philox_offset,
            None,
            None,
            None,
            max_q,
            max_k,
            0.0,
            bool(is_causal),
            scale=float(sm_scale),
        )
        return (
            _canonicalize_like(dq, q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=q.device),
            _canonicalize_like(dk, k) if needs_dk else torch.empty((0,), dtype=k.dtype, device=k.device),
            _canonicalize_like(dv, v) if needs_dv else torch.empty((0,), dtype=v.dtype, device=v.device),
        )
    if backend == _GQA_LSE_BACKEND_FLASH:
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()
        out_c = out_sink if out_sink.stride() == q_c.stride() else torch.empty_like(q_c).copy_(out_sink)
        go_c = grad_out if grad_out.stride() == out_c.stride() else torch.empty_like(out_c).copy_(grad_out)
        lse_3d = lse_sink.to(dtype=torch.float32).contiguous()
        philox_seed = torch.zeros((2,), dtype=torch.uint64, device=q.device)
        philox_offset = torch.zeros((), dtype=torch.uint64, device=q.device)
        max_q = int(q.shape[2])
        max_k = int(k.shape[2])
        # Flash backward arg order: philox_seed, philox_offset AFTER is_causal, no attn_bias.
        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            go_c,
            q_c,
            k_c,
            v_c,
            out_c,
            lse_3d,
            None,
            None,
            max_q,
            max_k,
            0.0,
            bool(is_causal),
            philox_seed,
            philox_offset,
            scale=float(sm_scale),
        )
        return (
            _canonicalize_like(dq, q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=q.device),
            _canonicalize_like(dk, k) if needs_dk else torch.empty((0,), dtype=k.dtype, device=k.device),
            _canonicalize_like(dv, v) if needs_dv else torch.empty((0,), dtype=v.dtype, device=v.device),
        )
    dq_t, dk_t, dv_t, _, _ = _triton_gqa_gated_attn_bwd_op(
        grad_out,
        q,
        k,
        v,
        out_sink,
        lse_sink,
        None,
        None,
        bool(is_causal),
        float(sm_scale),
        False,
        bool(needs_dq),
        bool(needs_dk),
        bool(needs_dv),
        False,
        False,
    )
    return (
        _canonicalize_like(dq_t, q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=q.device),
        _canonicalize_like(dk_t, k) if needs_dk else torch.empty((0,), dtype=k.dtype, device=k.device),
        _canonicalize_like(dv_t, v) if needs_dv else torch.empty((0,), dtype=v.dtype, device=v.device),
    )


@torch._dynamo.assume_constant_result
def _probe_gqa_lse_backend_cached(
    dev_idx: int,
    dtype: torch.dtype,
    H: int,
    H_kv: int,
    D: int,
    is_causal: bool,
    sm_scale: float,
    sdpa_backend: str,
) -> int:
    """Cached 1-shot CUDA probe evaluated once by Dynamo (`assume_constant_result`) or eager."""
    key = (int(dev_idx), dtype, int(H), int(H_kv), int(D), bool(is_causal), str(sdpa_backend))
    cached = _GQA_LSE_BACKEND_CACHE.get(key)
    if cached is not None:
        return cached
    if (
        hasattr(torch.cuda, "is_current_stream_capturing")
        and torch.cuda.is_current_stream_capturing()
    ):
        return _GQA_LSE_BACKEND_TRITON

    if sdpa_backend == "cudnn":
        candidates = (_GQA_LSE_BACKEND_CUDNN, _GQA_LSE_BACKEND_FLASH, _GQA_LSE_BACKEND_TRITON)
    elif sdpa_backend == "flash":
        candidates = (_GQA_LSE_BACKEND_FLASH, _GQA_LSE_BACKEND_TRITON)
    else:
        candidates = (_GQA_LSE_BACKEND_CUDNN, _GQA_LSE_BACKEND_FLASH, _GQA_LSE_BACKEND_TRITON)

    dev = torch.device("cuda", int(dev_idx))
    chosen = _GQA_LSE_BACKEND_TRITON
    with torch.no_grad():
        t_probe = 16
        # Use BTHD-transposed layout matching live GQAAttention q/k/v strides.
        qp = torch.randn((1, t_probe, H, D), device=dev, dtype=dtype).transpose(1, 2) * 0.2
        kp = torch.randn((1, t_probe, H_kv, D), device=dev, dtype=dtype).transpose(1, 2) * 0.2
        vp = torch.randn((1, t_probe, H_kv, D), device=dev, dtype=dtype).transpose(1, 2) * 0.2
        gop = torch.randn((1, t_probe, H, D), device=dev, dtype=dtype).transpose(1, 2) * 0.2
        # Tiny eager fwd+bwd reference to reject any backend with broken GQA broadcast semantics.
        n_rep = H // H_kv
        k_ref = kp.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else kp.float()
        v_ref = vp.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else vp.float()
        scores_ref = torch.matmul(qp.float(), k_ref.transpose(-2, -1)) * float(sm_scale)
        if is_causal:
            idx = torch.arange(t_probe, device=dev)
            scores_ref = scores_ref.masked_fill(idx[None, :] > idx[:, None], float("-inf"))
        lse_ref = torch.logsumexp(scores_ref, dim=-1)
        probs_ref = torch.exp(scores_ref - lse_ref.unsqueeze(-1))
        out_ref = torch.matmul(probs_ref, v_ref)
        gof = gop.float()
        dv_exp = torch.matmul(probs_ref.transpose(-2, -1), gof)
        d_dot = (gof * out_ref).sum(dim=-1, keepdim=True)
        ds_ref = probs_ref * (torch.matmul(gof, v_ref.transpose(-2, -1)) - d_dot) * float(sm_scale)
        dq_ref = torch.matmul(ds_ref, k_ref)
        dk_exp = torch.matmul(ds_ref.transpose(-2, -1), qp.float())
        if n_rep > 1:
            dk_ref = dk_exp.view(1, H_kv, n_rep, t_probe, D).sum(dim=2)
            dv_ref = dv_exp.view(1, H_kv, n_rep, t_probe, D).sum(dim=2)
        else:
            dk_ref, dv_ref = dk_exp, dv_exp

        for cand in candidates:
            if cand == _GQA_LSE_BACKEND_TRITON:
                chosen = _GQA_LSE_BACKEND_TRITON
                break
            try:
                if cand == _GQA_LSE_BACKEND_CUDNN and not (
                    hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention")
                    and hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention_backward")
                ):
                    continue
                if cand == _GQA_LSE_BACKEND_FLASH and not (
                    hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
                    and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_backward")
                ):
                    continue
                out_c, lse_c = _gqa_lse_backend_fwd(qp, kp, vp, bool(is_causal), float(sm_scale), cand)
                if (
                    out_c.shape != qp.shape
                    or lse_c.shape != (1, H, t_probe)
                    or (not bool(torch.isfinite(out_c).all()))
                    or (not bool(torch.isfinite(lse_c).all()))
                ):
                    continue
                if float((out_c.float() - out_ref).abs().max().item()) > 5e-2:
                    continue
                if float((lse_c.float() - lse_ref).abs().max().item()) > 5e-2:
                    continue
                out_s = torch.empty_like(qp)
                out_s.copy_(out_c)
                dq_c, dk_c, dv_c = _gqa_lse_backend_bwd(
                    gop, qp, kp, vp, out_s, lse_c, bool(is_causal), float(sm_scale), cand, True, True, True
                )
                if (
                    dq_c.shape != qp.shape
                    or dk_c.shape != kp.shape
                    or dv_c.shape != vp.shape
                    or dq_c.stride() != qp.stride()
                    or dk_c.stride() != kp.stride()
                    or dv_c.stride() != vp.stride()
                    or (not bool(torch.isfinite(dq_c).all()))
                    or (not bool(torch.isfinite(dk_c).all()))
                    or (not bool(torch.isfinite(dv_c).all()))
                ):
                    continue
                if (
                    float((dq_c.float() - dq_ref).abs().max().item()) > 1e-1
                    or float((dk_c.float() - dk_ref).abs().max().item()) > 1e-1
                    or float((dv_c.float() - dv_ref).abs().max().item()) > 1e-1
                ):
                    continue
                chosen = cand
                break
            except Exception:
                continue
    _GQA_LSE_BACKEND_CACHE[key] = chosen
    return chosen


def _resolve_gqa_lse_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    sdpa_backend: str = "auto",
) -> int:
    """Resolve cuDNN(2)/Flash(1)/Triton(0) via Dynamo-safe cached 1-shot probe BEFORE custom_op."""
    if (not q.is_cuda) or sdpa_backend == "triton" or q.dtype not in (torch.bfloat16, torch.float16):
        return _GQA_LSE_BACKEND_TRITON
    dev_idx = q.device.index if q.device.index is not None else 0
    return _probe_gqa_lse_backend_cached(
        int(dev_idx),
        q.dtype,
        int(q.shape[1]),
        int(k.shape[1]),
        int(q.shape[3]),
        bool(is_causal),
        float(sm_scale),
        str(sdpa_backend),
    )


@torch.library.custom_op("looped_engram::gqa_lse_sink_attn_fwd", mutates_args=())
def _gqa_lse_sink_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_raw, lse_raw = _gqa_lse_backend_fwd(q, k, v, bool(is_causal), float(sm_scale), int(backend))
    c_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    s_sink = sink_logit.to(dtype=c_dtype).view(1, q.shape[1], 1)
    lse_f = lse_raw.to(dtype=c_dtype)
    lse_sink = torch.logaddexp(lse_f, s_sink).contiguous()
    alpha = torch.sigmoid(lse_f - s_sink)
    out_sink = torch.empty_like(q)
    out_sink.copy_((out_raw.to(dtype=c_dtype) * alpha.unsqueeze(-1)).to(dtype=q.dtype))
    return out_sink, lse_sink


@_gqa_lse_sink_attn_fwd_op.register_fake
def _gqa_lse_sink_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, _ = q.shape
    lse_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    return (
        torch.empty_like(q),
        torch.empty((B, H, T), dtype=lse_dtype, device=q.device),
    )


@torch.library.custom_op("looped_engram::gqa_lse_sink_attn_bwd", mutates_args=())
def _gqa_lse_sink_attn_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dsink: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if needs_dq or needs_dk or needs_dv:
        dq, dk, dv = _gqa_lse_backend_bwd(
            grad_out,
            q,
            k,
            v,
            out_sink,
            lse_sink,
            bool(is_causal),
            float(sm_scale),
            int(backend),
            bool(needs_dq),
            bool(needs_dk),
            bool(needs_dv),
        )
    else:
        dq = torch.empty((0,), dtype=q.dtype, device=q.device)
        dk = torch.empty((0,), dtype=k.dtype, device=k.device)
        dv = torch.empty((0,), dtype=v.dtype, device=v.device)
    if needs_dsink:
        c_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        dot = (grad_out.to(dtype=c_dtype) * out_sink.to(dtype=c_dtype)).sum(dim=-1)
        # Exact identity without saving lse_raw: exp(s_sink - lse_sink) == sigmoid(s_sink - lse_raw).
        sink_prob = torch.exp(
            sink_logit.to(dtype=c_dtype).view(1, q.shape[1], 1) - lse_sink.to(dtype=c_dtype)
        )
        d_sink = -(sink_prob * dot).sum(dim=(0, 2)).to(dtype=sink_logit.dtype).contiguous()
    else:
        d_sink = torch.empty((0,), dtype=sink_logit.dtype, device=sink_logit.device)
    return dq, dk, dv, d_sink


@_gqa_lse_sink_attn_bwd_op.register_fake
def _gqa_lse_sink_attn_bwd_fake(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sink_logit: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dsink: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=q.device),
        torch.empty_like(k) if needs_dk else torch.empty((0,), dtype=k.dtype, device=k.device),
        torch.empty_like(v) if needs_dv else torch.empty((0,), dtype=v.dtype, device=v.device),
        torch.empty_like(sink_logit, memory_format=torch.contiguous_format)
        if needs_dsink
        else torch.empty((0,), dtype=sink_logit.dtype, device=sink_logit.device),
    )


def _gqa_lse_sink_attn_setup_context(ctx, inputs, output):
    q, k, v, sink_logit, is_causal, sm_scale, backend = inputs
    out_sink, lse_sink = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(q, k, v, out_sink, lse_sink, sink_logit)
    ctx.is_causal = bool(is_causal)
    ctx.sm_scale = float(sm_scale)
    ctx.backend = int(backend)


def _gqa_lse_sink_attn_backward(ctx, grad_out, _grad_lse):
    q, k, v, out_sink, lse_sink, sink_logit = ctx.saved_tensors
    needs_dq = bool(ctx.needs_input_grad[0])
    needs_dk = bool(ctx.needs_input_grad[1])
    needs_dv = bool(ctx.needs_input_grad[2])
    needs_dsink = bool(ctx.needs_input_grad[3])
    if grad_out is None or not (needs_dq or needs_dk or needs_dv or needs_dsink):
        return None, None, None, None, None, None, None
    dq, dk, dv, d_sink = _gqa_lse_sink_attn_bwd_op(
        grad_out,
        q,
        k,
        v,
        out_sink,
        lse_sink,
        sink_logit,
        ctx.is_causal,
        ctx.sm_scale,
        ctx.backend,
        needs_dq,
        needs_dk,
        needs_dv,
        needs_dsink,
    )
    return (
        dq if needs_dq else None,
        dk if needs_dk else None,
        dv if needs_dv else None,
        d_sink if needs_dsink else None,
        None,
        None,
        None,
    )


_gqa_lse_sink_attn_fwd_op.register_autograd(
    _gqa_lse_sink_attn_backward, setup_context=_gqa_lse_sink_attn_setup_context
)


def _gqa_lse_sink_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    sdpa_backend: str = "auto",
) -> torch.Tensor:
    backend = _resolve_gqa_lse_backend(q, k, v, bool(is_causal), float(sm_scale), sdpa_backend)
    out_sink, _ = _gqa_lse_sink_attn_fwd_op(
        q, k, v, sink_logit, bool(is_causal), float(sm_scale), int(backend)
    )
    return out_sink


@torch.library.custom_op("looped_engram::gqa_lse_sink_post_attn_fwd", mutates_args=())
def _gqa_lse_sink_post_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Promoted A2: cuDNN/Flash/Triton LSE attention + fused sink/DeltaLoop/gate/transpose.

    Saves `(out_sink, lse_sink, delta_p_cur, delta_rstd)` without saving `out_raw` or
    `lse_raw`, and computes cancellation-free `d_sink = -sum(exp(s_sink - lse_sink) *
    (norm_eps * r^2 * <du, u>))` in backward (eliminating BF16 107x wrong-sign d_sink).
    """
    out_raw, lse_raw = _gqa_lse_backend_fwd(q, k, v, bool(is_causal), float(sm_scale), int(backend))
    y_bt_hd, out_sink, lse_sink, delta_p_cur, delta_rstd = (
        _post_attn_sink_delta_gate_transpose_fwd_impl(
            out_raw,
            lse_raw,
            sink_logit,
            delta_prev_p,
            delta_erasure_logit,
            gate_logits,
            gate_bias,
            True,
            bool(has_deltaloop),
            bool(has_prev_p),
            bool(has_gate),
            bool(has_bias),
            True,
            float(norm_eps),
        )
    )
    # Canonicalize out_sink layout to match torch.empty_like(q) across all 3 backends & fake.
    out_sink = _canonicalize_like(out_sink, q)
    return y_bt_hd, out_sink, lse_sink, delta_p_cur, delta_rstd


@_gqa_lse_sink_post_attn_fwd_op.register_fake
def _gqa_lse_sink_post_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = q.shape
    lse_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    return (
        torch.empty((B, T, H * D), dtype=q.dtype, device=q.device),
        torch.empty_like(q),
        torch.empty((B, H, T), dtype=lse_dtype, device=q.device),
        torch.empty((B, H, T, D), dtype=q.dtype, device=q.device)
        if has_deltaloop
        else torch.empty((0,), dtype=q.dtype, device=q.device),
        torch.empty((B, H, T), dtype=lse_dtype, device=q.device)
        if has_deltaloop
        else torch.empty((0,), dtype=lse_dtype, device=q.device),
    )


@torch.library.custom_op("looped_engram::gqa_lse_sink_post_attn_bwd", mutates_args=())
def _gqa_lse_sink_post_attn_bwd_op(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dsink: bool,
    needs_dprev_p: bool,
    needs_derasure: bool,
    needs_dgl: bool,
    needs_dgb: bool,
    norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    needs_attn_bwd = bool(needs_dq or needs_dk or needs_dv)
    B, H, T, D = q.shape
    d_o_sink, _, _, d_sink, d_prev_p, d_eras, d_gl, d_gb = (
        _post_attn_sink_delta_gate_transpose_bwd_impl(
            dy,
            d_delta_p_cur_ext,
            out_sink,
            lse_sink,
            sink_logit,
            delta_p_cur,
            delta_rstd,
            delta_prev_p,
            delta_erasure_logit,
            gate_logits,
            gate_bias,
            True,
            bool(has_deltaloop),
            bool(has_prev_p),
            bool(has_gate),
            bool(has_bias),
            bool(has_dy),
            bool(has_dp_ext),
            needs_attn_bwd,
            False,
            False,
            bool(needs_dsink),
            bool(needs_dprev_p),
            bool(needs_derasure),
            bool(needs_dgl),
            bool(needs_dgb),
            float(norm_eps),
            (int(B), int(H), int(T), int(D)),
            q.dtype,
            out_sink_layout_ref=out_sink,
        )
    )
    if needs_attn_bwd:
        dq, dk, dv = _gqa_lse_backend_bwd(
            d_o_sink,
            q,
            k,
            v,
            out_sink,
            lse_sink,
            bool(is_causal),
            float(sm_scale),
            int(backend),
            bool(needs_dq),
            bool(needs_dk),
            bool(needs_dv),
        )
    else:
        dq = torch.empty((0,), dtype=q.dtype, device=q.device)
        dk = torch.empty((0,), dtype=k.dtype, device=k.device)
        dv = torch.empty((0,), dtype=v.dtype, device=v.device)
    return dq, dk, dv, d_sink, d_prev_p, d_eras, d_gl, d_gb


@_gqa_lse_sink_post_attn_bwd_op.register_fake
def _gqa_lse_sink_post_attn_bwd_fake(
    dy: torch.Tensor,
    d_delta_p_cur_ext: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    delta_p_cur: torch.Tensor,
    delta_rstd: torch.Tensor,
    delta_prev_p: torch.Tensor,
    delta_erasure_logit: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    is_causal: bool,
    sm_scale: float,
    backend: int,
    has_deltaloop: bool,
    has_prev_p: bool,
    has_gate: bool,
    has_bias: bool,
    has_dy: bool,
    has_dp_ext: bool,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
    needs_dsink: bool,
    needs_dprev_p: bool,
    needs_derasure: bool,
    needs_dgl: bool,
    needs_dgb: bool,
    norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return (
        torch.empty_like(q) if needs_dq else torch.empty((0,), dtype=q.dtype, device=q.device),
        torch.empty_like(k) if needs_dk else torch.empty((0,), dtype=k.dtype, device=k.device),
        torch.empty_like(v) if needs_dv else torch.empty((0,), dtype=v.dtype, device=v.device),
        torch.empty_like(sink_logit, memory_format=torch.contiguous_format)
        if needs_dsink
        else torch.empty((0,), dtype=sink_logit.dtype, device=sink_logit.device),
        torch.empty_like(delta_prev_p, memory_format=torch.contiguous_format)
        if (has_deltaloop and has_prev_p and needs_dprev_p)
        else torch.empty((0,), dtype=delta_prev_p.dtype, device=delta_prev_p.device),
        torch.empty_like(delta_erasure_logit, memory_format=torch.contiguous_format)
        if (has_deltaloop and needs_derasure)
        else torch.empty((0,), dtype=delta_erasure_logit.dtype, device=delta_erasure_logit.device),
        torch.empty_like(gate_logits, memory_format=torch.contiguous_format)
        if (has_gate and needs_dgl)
        else torch.empty((0,), dtype=gate_logits.dtype, device=gate_logits.device),
        torch.empty_like(gate_bias, memory_format=torch.contiguous_format)
        if (has_gate and has_bias and needs_dgb)
        else torch.empty((0,), dtype=gate_bias.dtype, device=gate_bias.device),
    )


def _gqa_lse_sink_post_attn_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        sink_logit,
        delta_prev_p,
        delta_erasure_logit,
        gate_logits,
        gate_bias,
        is_causal,
        sm_scale,
        backend,
        has_deltaloop,
        has_prev_p,
        has_gate,
        has_bias,
        norm_eps,
    ) = inputs
    _, out_sink, lse_sink, delta_p_cur, delta_rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q,
        k,
        v,
        sink_logit,
        out_sink,
        lse_sink,
        delta_p_cur,
        delta_rstd,
        delta_prev_p,
        delta_erasure_logit,
        gate_logits,
        gate_bias,
    )
    ctx.is_causal = bool(is_causal)
    ctx.sm_scale = float(sm_scale)
    ctx.backend = int(backend)
    ctx.has_deltaloop = bool(has_deltaloop)
    ctx.has_prev_p = bool(has_prev_p)
    ctx.has_gate = bool(has_gate)
    ctx.has_bias = bool(has_bias)
    ctx.norm_eps = float(norm_eps)


def _gqa_lse_sink_post_attn_backward(ctx, dy, _g_os, _g_ls, d_dp_cur_ext, _g_dr):
    (
        q,
        k,
        v,
        sink_logit,
        out_sink,
        lse_sink,
        delta_p_cur,
        delta_rstd,
        delta_prev_p,
        delta_erasure_logit,
        gate_logits,
        gate_bias,
    ) = ctx.saved_tensors
    needs_dq = bool(ctx.needs_input_grad[0])
    needs_dk = bool(ctx.needs_input_grad[1])
    needs_dv = bool(ctx.needs_input_grad[2])
    needs_dsink = bool(ctx.needs_input_grad[3])
    needs_dprev_p = bool(ctx.needs_input_grad[4]) and ctx.has_deltaloop and ctx.has_prev_p
    needs_derasure = bool(ctx.needs_input_grad[5]) and ctx.has_deltaloop
    needs_dgl = bool(ctx.needs_input_grad[6]) and ctx.has_gate
    needs_dgb = bool(ctx.needs_input_grad[7]) and ctx.has_gate and ctx.has_bias

    has_dy = dy is not None
    has_dp_ext = ctx.has_deltaloop and (d_dp_cur_ext is not None) and (d_dp_cur_ext.numel() > 0)
    if (not has_dy and not has_dp_ext) or not (
        needs_dq
        or needs_dk
        or needs_dv
        or needs_dsink
        or needs_dprev_p
        or needs_derasure
        or needs_dgl
        or needs_dgb
    ):
        return (None,) * 16

    dy_arg = dy if has_dy else torch.empty((0,), dtype=q.dtype, device=q.device)
    dp_ext_arg = d_dp_cur_ext if has_dp_ext else torch.empty((0,), dtype=q.dtype, device=q.device)
    dq, dk, dv, d_sink, d_prev_p, d_eras, d_gl, d_gb = _gqa_lse_sink_post_attn_bwd_op(
        dy_arg,
        dp_ext_arg,
        q,
        k,
        v,
        sink_logit,
        out_sink,
        lse_sink,
        delta_p_cur,
        delta_rstd,
        delta_prev_p,
        delta_erasure_logit,
        gate_logits,
        gate_bias,
        ctx.is_causal,
        ctx.sm_scale,
        ctx.backend,
        ctx.has_deltaloop,
        ctx.has_prev_p,
        ctx.has_gate,
        ctx.has_bias,
        has_dy,
        has_dp_ext,
        needs_dq,
        needs_dk,
        needs_dv,
        needs_dsink,
        needs_dprev_p,
        needs_derasure,
        needs_dgl,
        needs_dgb,
        ctx.norm_eps,
    )
    return (
        dq if needs_dq else None,
        dk if needs_dk else None,
        dv if needs_dv else None,
        d_sink if needs_dsink else None,
        d_prev_p if needs_dprev_p else None,
        d_eras if needs_derasure else None,
        d_gl if needs_dgl else None,
        d_gb if needs_dgb else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_gqa_lse_sink_post_attn_fwd_op.register_autograd(
    _gqa_lse_sink_post_attn_backward,
    setup_context=_gqa_lse_sink_post_attn_setup_context,
)


def _gqa_lse_sink_post_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    *,
    is_causal: bool,
    sm_scale: float,
    sdpa_backend: str = "auto",
    delta_prev_p: Optional[torch.Tensor] = None,
    delta_erasure_logit: Optional[torch.Tensor] = None,
    gate_logits: Optional[torch.Tensor] = None,
    gate_bias: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    backend = _resolve_gqa_lse_backend(q, k, v, bool(is_causal), float(sm_scale), sdpa_backend)
    device = q.device
    has_deltaloop = delta_erasure_logit is not None
    has_prev_p = has_deltaloop and (delta_prev_p is not None)
    has_gate = gate_logits is not None
    has_bias = has_gate and (gate_bias is not None)
    prev_arg = delta_prev_p if has_prev_p else torch.empty((0,), dtype=q.dtype, device=device)
    eras_arg = (
        delta_erasure_logit
        if has_deltaloop
        else torch.empty((0,), dtype=torch.float32, device=device)
    )
    gl_arg = gate_logits if has_gate else torch.empty((0,), dtype=q.dtype, device=device)
    gb_arg = gate_bias if has_bias else torch.empty((0,), dtype=torch.float32, device=device)
    y_bt_hd, _, _, delta_p_cur, _ = _gqa_lse_sink_post_attn_fwd_op(
        q,
        k,
        v,
        sink_logit,
        prev_arg,
        eras_arg,
        gl_arg,
        gb_arg,
        bool(is_causal),
        float(sm_scale),
        int(backend),
        bool(has_deltaloop),
        bool(has_prev_p),
        bool(has_gate),
        bool(has_bias),
        float(norm_eps),
    )
    return y_bt_hd, (delta_p_cur if has_deltaloop else None)


def _exact_lse_sink_attn_chunk(
    q_c: torch.Tensor,
    k_exp: torch.Tensor,
    v_exp: torch.Tensor,
    sink_logit: torch.Tensor,
    sm_scale: float,
    mask_c: Optional[torch.Tensor],
    causal_offset: Optional[int],
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute exact zero-KV LSE-based sink attention for a query block without zero-KV concat."""
    c_dtype = torch.float64 if q_c.dtype == torch.float64 else torch.float32
    qf = q_c.to(dtype=c_dtype)
    kf = k_exp.to(dtype=c_dtype)
    vf = v_exp.to(dtype=c_dtype)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(sm_scale)  # (B, H, tq, total_k)
    tq = q_c.shape[2]
    total_k = k_exp.shape[2]
    if mask_c is not None:
        if mask_c.dtype == torch.bool:
            scores = scores.masked_fill(~mask_c, float("-inf"))
        else:
            scores = scores + mask_c.to(dtype=c_dtype)
    elif causal_offset is not None:
        q_pos = torch.arange(causal_offset, causal_offset + tq, device=q_c.device)[:, None]
        k_pos = torch.arange(total_k, device=q_c.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # (B, H, tq)
    s_sink = sink_logit.to(dtype=c_dtype).view(1, q_c.shape[1], 1)
    lse_sink = torch.logaddexp(lse, s_sink)
    probs = torch.exp(scores - lse_sink.unsqueeze(-1))
    return torch.matmul(probs, vf).to(dtype=(q_c.dtype if out_dtype is None else out_dtype))


def _run_sdpa_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logit: torch.Tensor,
    enable_gqa: bool,
    sdpa_backend: str = "auto",
    is_causal: bool = True,
    attn_mask: Optional[torch.Tensor] = None,
    block_mask: Any = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Zero-KV-slot learnable per-head sink logit via exact LSE scaling (arXiv:2508.10925 / 2603.11487).

    Computes `O_sink = sigmoid(LSE - s_sink) * O_raw` without concatenating a zero KV
    token or materializing a dense 4D float `[B, H, T, T+1]` mask:
      1. `block_mask is not None`: FlexAttention with `return_aux=AuxRequest(lse=True)`
         (fallback `return_lse=True`) + LSE sink scaling, preserving EOT document masks.
      2. Standard unmasked equal-length attention (`T_q == T_k`, `16 <= D <= 128`):
         Flash/Triton GQA LSE attention (`_GqaLseSinkAttnFn`) with O(T) HBM.
      3. Cached `T_q == 1` decode: zero-copy GQA fast path without `repeat_interleave(n_rep)`
         or full-KV `.float()` expansion (cuts KV HBM traffic from 31x to ~1.15x).
      4. Masked / fallback paths: exact LSE sink computation (chunked along `T_q` on CUDA
         when `T_q >= 256` so `[B, H, T, T+1]` is never materialized).
    """
    B, H, T_q, D = q.shape
    H_kv = k.shape[1]
    total_k = k.shape[2]
    target_out_dtype = q.dtype if out_dtype is None else out_dtype

    if block_mask is not None:
        from torch.nn.attention.flex_attention import flex_attention

        try:
            from torch.nn.attention.flex_attention import AuxRequest

            out, aux = flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=enable_gqa,
                return_aux=AuxRequest(lse=True),
            )
            lse = aux.lse
        except (ImportError, TypeError):
            out, lse = flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                enable_gqa=enable_gqa,
                return_lse=True,
            )
        c_dtype = torch.float64 if out.dtype == torch.float64 else torch.float32
        alpha = torch.sigmoid(
            lse.to(dtype=c_dtype) - sink_logit.to(dtype=c_dtype).view(1, H, 1)
        )
        return (out.to(dtype=c_dtype) * alpha.unsqueeze(-1)).to(dtype=target_out_dtype)

    sm_scale = 1.0 / math.sqrt(float(D))
    can_use_flash_triton = (
        attn_mask is None
        and T_q == total_k
        and T_q > 0
        and 16 <= D <= 128
        and (H % H_kv == 0)
        and sdpa_backend != "math"
        and (not q.is_cuda or has_triton_attn())
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
        and (out_dtype is None or out_dtype == q.dtype)
    )
    if can_use_flash_triton:
        return _gqa_lse_sink_attn(
            q, k, v, sink_logit, bool(is_causal), sm_scale, sdpa_backend=sdpa_backend
        )

    # P0-04: Zero-copy GQA decode fast path for T_q == 1 without repeat_interleave(n_rep)
    # or full-KV FP32 expansion (keeps scores/LSE/logaddexp/exp in FP32, casts probs to v.dtype).
    if (
        T_q == 1
        and total_k > 0
        and (H == H_kv or (enable_gqa and H % H_kv == 0))
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (out_dtype is None or out_dtype == v.dtype)
    ):
        n_rep = H // H_kv
        q_g = q.reshape(B, H_kv, n_rep, D)
        if q.dtype == torch.float16:
            scores = torch.matmul(q_g * float(sm_scale), k.transpose(-2, -1)).float()
        else:
            scores = torch.matmul(q_g, k.transpose(-2, -1)).float() * float(sm_scale)
        if attn_mask is not None:
            m_dec = attn_mask
            if m_dec.ndim == 2:
                m_dec = m_dec.view(1, 1, 1, m_dec.shape[-1])
            elif m_dec.ndim == 3:
                m_dec = m_dec.view(m_dec.shape[0], 1, 1, m_dec.shape[-1])
            elif m_dec.ndim == 4:
                if m_dec.shape[1] == 1:
                    m_dec = m_dec.view(m_dec.shape[0], 1, 1, m_dec.shape[-1])
                elif m_dec.shape[1] == H:
                    m_dec = m_dec.reshape(m_dec.shape[0], H_kv, n_rep, m_dec.shape[-1])
                elif m_dec.shape[1] == H_kv:
                    m_dec = m_dec.view(m_dec.shape[0], H_kv, 1, m_dec.shape[-1])
            if m_dec.dtype == torch.bool:
                scores = scores.masked_fill(~m_dec, float("-inf"))
            else:
                scores = scores + m_dec.to(dtype=torch.float32)
        elif is_causal and total_k > 1:
            k_pos = torch.arange(total_k, device=q.device).view(1, 1, 1, total_k)
            scores = scores.masked_fill(k_pos > 0, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        s_sink = sink_logit.float().view(1, H_kv, n_rep)
        lse_sink = torch.logaddexp(lse, s_sink)
        probs = torch.exp(scores - lse_sink.unsqueeze(-1))
        return torch.matmul(probs.to(dtype=v.dtype), v).reshape(B, H, 1, D)

    if enable_gqa and H != H_kv:
        n_rep = H // H_kv
        k_exp = k.repeat_interleave(n_rep, dim=1)
        v_exp = v.repeat_interleave(n_rep, dim=1)
    else:
        k_exp, v_exp = k, v

    if attn_mask is not None:
        m = attn_mask
        if m.ndim == 2:
            m = m.view(1, 1, m.shape[0], m.shape[1])
        elif m.ndim == 3:
            m = m.unsqueeze(1)
    else:
        m = None

    # Never materialize dense [B, H, T_q, T_k] on CUDA for large T_q: tile over Q blocks.
    if q.is_cuda and T_q >= 256:
        q_block = 128
        outs: list[torch.Tensor] = []
        use_ckpt = torch.is_grad_enabled() and (
            q.requires_grad or k.requires_grad or v.requires_grad or sink_logit.requires_grad
        )
        for q0 in range(0, T_q, q_block):
            q1 = min(q0 + q_block, T_q)
            q_slice = q[:, :, q0:q1, :]
            m_slice = (
                m[:, :, q0:q1, :]
                if (m is not None and m.shape[2] == T_q)
                else m
            )
            c_off = q0 if (m is None and is_causal) else None
            if use_ckpt:
                out_c = checkpoint(
                    _exact_lse_sink_attn_chunk,
                    q_slice,
                    k_exp,
                    v_exp,
                    sink_logit,
                    sm_scale,
                    m_slice,
                    c_off,
                    out_dtype,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                out_c = _exact_lse_sink_attn_chunk(
                    q_slice, k_exp, v_exp, sink_logit, sm_scale, m_slice, c_off, out_dtype
                )
            outs.append(out_c)
        return torch.cat(outs, dim=2)

    return _exact_lse_sink_attn_chunk(
        q,
        k_exp,
        v_exp,
        sink_logit,
        sm_scale,
        m,
        0 if (m is None and is_causal) else None,
        out_dtype,
    )


class GQAAttention(nn.Module):
    """Grouped-Query Attention with 64-aligned QKV, separate attn_gate_proj, QK-Norm, RoPE, and SDPA GQA."""

    def __setattr__(self, name: str, value: Any) -> None:
        # Guard against accidentally registering a dead `gate_proj` submodule while
        # `attn_gate_proj` is active (forward uses `attn_gate_proj` + `attn_gate_bias`).
        if name == "gate_proj" and isinstance(value, nn.Module):
            modules = self.__dict__.get("_modules", {})
            if modules.get("attn_gate_proj") is not None:
                raise RuntimeError(
                    "cannot assign gate_proj while attn_gate_proj exists: "
                    "forward uses attn_gate_proj + attn_gate_bias, so a real gate_proj "
                    "submodule would be unused (no gradients). Load legacy weights via "
                    "_load_from_state_dict or convert_state_dict_to_fused instead."
                )
        super().__setattr__(name, value)

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.sdpa_backend = getattr(cfg, "sdpa_backend", "auto")
        self.use_triton_attn = bool(getattr(cfg, "use_triton_attn", False)) or (
            self.sdpa_backend == "triton"
        )
        self.use_fused_ops = bool(getattr(cfg, "use_fused_ops", True))
        self.per_head_qk_norm = bool(getattr(cfg, "per_head_qk_norm", False))
        self.use_gated_attn = bool(getattr(cfg, "use_gated_attn", False))
        self.use_sink_logit = bool(getattr(cfg, "use_sink_logit", False))
        self.use_ssmax = bool(getattr(cfg, "use_ssmax", False))

        # A1 split (kopt-v5): keep `qkv_proj` (576->960 on 50m_v4, 64-aligned!) separate
        # from `attn_gate_proj` (576->9, kept BF16) + separate `attn_gate_bias`.
        # Eliminates the odd-width 969 SM75 align1 GEMM fallback, restores 16-byte aligned
        # QKV-RoPE loads, and unlocks FP8 conversion on all QKV projections.
        self.qkv_proj = nn.Linear(self.dim, self.q_dim + 2 * self.kv_dim, bias=False)
        self.qkv_gate_proj: Optional[nn.Linear] = None
        if self.use_gated_attn:
            self.attn_gate_proj: Optional[nn.Linear] = nn.Linear(
                self.dim, self.n_heads, bias=False
            )
            self.attn_gate_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(self.n_heads)
            )
        else:
            self.attn_gate_proj = None
            self.attn_gate_bias = None
        self.o_proj = nn.Linear(self.q_dim, self.dim, bias=False)

        if self.use_sink_logit:
            self.sink_logit: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_heads))
        else:
            self.sink_logit = None
        if self.use_ssmax:
            s0 = 1.0 / math.log(256.0)
            s_raw = math.log(math.expm1(s0))
            self.ssmax_s: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.n_heads,), s_raw, dtype=torch.float32)
            )
        else:
            self.ssmax_s = None

        if self.per_head_qk_norm:
            self.q_norm: nn.Module = PerHeadRMSNorm(self.n_heads, self.head_dim, eps=cfg.norm_eps)
            self.k_norm: nn.Module = PerHeadRMSNorm(self.n_kv_heads, self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    @property
    def gate_proj(self) -> Optional[nn.Linear]:
        """Read-only view combining `attn_gate_proj.weight` + `attn_gate_bias`, or None."""
        modules = self.__dict__.get("_modules", {})
        real = modules.get("gate_proj")
        if real is not None:
            return real
        agp = modules.get("attn_gate_proj")
        if agp is None:
            return None
        gate_bias = getattr(self, "attn_gate_bias", None)
        return _LinearSliceView(
            agp, 0, self.n_heads, bias_override=gate_bias
        )

    @gate_proj.setter
    def gate_proj(self, value: Optional[nn.Linear]) -> None:
        if value is not None:
            self.__dict__.setdefault("_modules", {})["gate_proj"] = value

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # Seamlessly load ALL legacy checkpoint layouts into A1 (qkv_proj + attn_gate_proj + attn_gate_bias):
        #   1. Legacy Pass 2B fused `qkv_gate_proj.weight` ([969, 576] / [1292, 768]) + optional `qkv_gate_proj.bias`
        #   2. Legacy unfused `q_proj/k_proj/v_proj.weight` + `gate_proj.{weight,bias}`
        #   3. Legacy `qkv_proj.weight` + `gate_proj.{weight,bias}`
        qkv_k = prefix + "qkv_proj.weight"
        attn_gate_w = prefix + "attn_gate_proj.weight"
        gate_bias_k = prefix + "attn_gate_bias"
        fused_k = prefix + "qkv_gate_proj.weight"
        legacy_fused_b = prefix + "qkv_gate_proj.bias"
        qk, kk, vk = prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight"
        gate_w, gate_b = prefix + "gate_proj.weight", prefix + "gate_proj.bias"
        qkv_rows = self.q_dim + 2 * self.kv_dim

        # 1. Split legacy fused qkv_gate_proj.weight -> qkv_proj.weight + attn_gate_proj.weight
        if fused_k in state_dict and qkv_k not in state_dict:
            w_fused = state_dict[fused_k]
            if (
                w_fused.ndim == 2
                and w_fused.shape[1] == self.dim
                and w_fused.shape[0] == qkv_rows + self.n_heads
            ):
                state_dict.pop(fused_k)
                state_dict[qkv_k] = w_fused[:qkv_rows].contiguous()
                if self.attn_gate_proj is not None and attn_gate_w not in state_dict:
                    state_dict[attn_gate_w] = w_fused[qkv_rows:].contiguous()

        # 2. Split legacy fused qkv_gate_proj.bias -> attn_gate_bias
        if legacy_fused_b in state_dict and gate_bias_k not in state_dict:
            b_full = state_dict.pop(legacy_fused_b)
            if b_full.ndim == 1 and b_full.shape[0] == qkv_rows + self.n_heads:
                state_dict[gate_bias_k] = b_full[qkv_rows:].contiguous()
            else:
                state_dict[legacy_fused_b] = b_full

        # 3. Fuse legacy unfused q/k/v_proj -> qkv_proj.weight
        if qkv_k not in state_dict and qk in state_dict and kk in state_dict and vk in state_dict:
            wq, wk, wv = state_dict[qk], state_dict[kk], state_dict[vk]
            if wq.ndim == 2 and wk.ndim == 2 and wv.ndim == 2 and wq.shape[1] == wk.shape[1] == wv.shape[1]:
                state_dict[qkv_k] = torch.cat(
                    (state_dict.pop(qk), state_dict.pop(kk), state_dict.pop(vk)), dim=0
                )

        # 4. Map legacy gate_proj.{weight,bias} -> attn_gate_proj.weight + attn_gate_bias
        if self.attn_gate_proj is not None:
            if attn_gate_w not in state_dict and gate_w in state_dict:
                w_g = state_dict[gate_w]
                if w_g.ndim == 2 and w_g.shape == (self.n_heads, self.dim):
                    state_dict[attn_gate_w] = state_dict.pop(gate_w)
            if gate_bias_k not in state_dict and gate_b in state_dict:
                b_g = state_dict[gate_b]
                if b_g.ndim == 1 and b_g.shape == (self.n_heads,):
                    state_dict[gate_bias_k] = state_dict.pop(gate_b)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[LoopedKVCache] = None,
        cache_key: Optional[tuple[Any, ...]] = None,
        v_residual: Optional[torch.Tensor] = None,
        v_res_lambda: Optional[torch.Tensor] = None,
        return_v: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        block_mask: Any = None,
        delta_erasure_logit: Optional[torch.Tensor] = None,
        delta_prev_p: Optional[torch.Tensor] = None,
        return_delta_p: bool = False,
        da_bank: Optional[Sequence[Optional[tuple[Any, ...]]]] = None,
        da_bias: Optional[torch.Tensor] = None,
        return_da_kv: bool = False,
        pos_ids: Optional[torch.Tensor] = None,
        ssmax_log_n: Optional[torch.Tensor] = None,
        rope_n_rot: Optional[int] = None,
    ) -> Any:
        B, T, _ = x.shape
        qkv = self.qkv_proj(x)
        gate_logits: Optional[torch.Tensor] = (
            self.attn_gate_proj(x) if self.attn_gate_proj is not None else None
        )

        da_kv_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        active_da_slots: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if da_bank is not None and da_bias is not None:
            for slot_i, item in enumerate(da_bank):
                if item is not None:
                    if len(item) == 3:
                        active_da_slots.append((int(item[0]), item[1], item[2]))
                    else:
                        active_da_slots.append((slot_i, item[0], item[1]))
        need_da_blend = len(active_da_slots) > 0 and da_bias is not None

        can_fold_ssmax = (
            self.use_ssmax
            and (self.ssmax_s is not None)
            and (ssmax_log_n is not None)
            and (kv_cache is None or pos_ids is not None or ssmax_log_n.ndim == 2)
        )
        v_res_folded = False
        ssmax_folded = False
        if self.use_fused_ops and not need_da_blend:
            # Single-pass 16-byte aligned QKV split + QK RMSNorm + (p)RoPE (+ optional SSMax / pre-RoPE K / v_res).
            has_vres = v_residual is not None and v_res_lambda is not None and (not return_v) and (not return_da_kv)
            n_rot_arg = (
                rope_n_rot
                if (rope_n_rot is not None and int(rope_n_rot) != (self.head_dim // 2))
                else None
            )
            # Keep fused v_res kernel when v_residual is active and no v5 extensions are needed.
            if has_vres and (not can_fold_ssmax) and (not return_da_kv):
                n_rot_arg = None
            fused_out = fused_qkv_qk_norm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                cos,
                sin,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.q_norm.eps,
                v_residual=(v_residual.transpose(1, 2) if has_vres else None),
                v_res_lambda=(v_res_lambda if has_vres else None),
                n_rot=n_rot_arg,
                ssmax_s=(self.ssmax_s if can_fold_ssmax else None),
                ssmax_log_n=(ssmax_log_n if can_fold_ssmax else None),
                return_pre_rope_k=bool(return_da_kv),
            )
            if return_da_kv:
                q, k, v, da_k_pre = fused_out
                da_kv_out = (da_k_pre, v)
            else:
                q, k, v = fused_out
            if has_vres:
                v_res_folded = True
            ssmax_folded = can_fold_ssmax
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q_n = self.q_norm(q_raw.view(B, T, self.n_heads, self.head_dim))
            k_n = self.k_norm(k_raw.view(B, T, self.n_kv_heads, self.head_dim))
            v_cur = v_raw.view(B, T, self.n_kv_heads, self.head_dim)
            if return_da_kv:
                da_kv_out = (k_n, v_cur)
            if need_da_blend:
                q_grp = q_n.float().view(B, T, self.n_kv_heads, self.n_rep, self.head_dim).mean(dim=3)
                cand_k = torch.stack([bk for _, bk, _ in active_da_slots] + [k_n], dim=0)
                cand_v = torch.stack([bv for _, _, bv in active_da_slots] + [v_cur], dim=0)
                slot_ids = [sid for sid, _, _ in active_da_slots] + [3]
                S = cand_k.shape[0]
                scores_da = (
                    (cand_k.float() * q_grp.unsqueeze(0)).sum(dim=-1)
                    / math.sqrt(float(self.head_dim))
                )
                bias_s = torch.stack([da_bias[sid] for sid in slot_ids], dim=0).float().view(S, 1, 1, 1)
                w_da = torch.softmax(scores_da + bias_s, dim=0).unsqueeze(-1)
                k_n = (w_da * cand_k.float()).sum(dim=0).to(dtype=k_n.dtype)
                v_cur = (w_da * cand_v.float()).sum(dim=0).to(dtype=v_cur.dtype)
            q = apply_rope(q_n, cos, sin).transpose(1, 2)
            k = apply_rope(k_n, cos, sin).transpose(1, 2)
            v = v_cur.transpose(1, 2)

        v_raw_out = v if return_v else None
        if (not v_res_folded) and v_residual is not None and v_res_lambda is not None:
            lam = v_res_lambda.to(dtype=v.dtype)
            v = _lerp_fp32(v, v_residual, lam)

        past_len = 0
        if kv_cache is not None and cache_key is not None:
            if (
                kv_cache.r_write_cap > 0
                and len(cache_key) >= 3
                and cache_key[0] == "core"
                and int(cache_key[1]) >= kv_cache.r_write_cap
            ):
                src_key = ("core", kv_cache.r_write_cap - 1, cache_key[2])
                if src_key in kv_cache.kv:
                    k, v = kv_cache.kv[src_key]
                    src_len = kv_cache._kv_lens.get(src_key, kv_cache.seq_len + T)
                    past_len = max(0, int(src_len) - T)
                else:
                    if cache_key in kv_cache.kv:
                        past_len = kv_cache._kv_lens.get(cache_key, kv_cache.kv[cache_key][0].shape[2])
                    k, v = kv_cache.update_kv(cache_key, k, v)
            else:
                if cache_key in kv_cache.kv:
                    past_len = kv_cache._kv_lens.get(cache_key, kv_cache.kv[cache_key][0].shape[2])
                k, v = kv_cache.update_kv(cache_key, k, v)

        if (not ssmax_folded) and self.use_ssmax and self.ssmax_s is not None:
            c_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            if ssmax_log_n is not None and (
                kv_cache is None or pos_ids is not None or ssmax_log_n.ndim == 2
            ):
                ln_t = ssmax_log_n.to(device=q.device, dtype=c_dtype)
                log_n = ln_t.view(1, 1, T, 1) if ln_t.ndim == 1 else ln_t.unsqueeze(1).unsqueeze(-1)
            else:
                if pos_ids is not None:
                    pos = pos_ids.to(device=q.device, dtype=c_dtype)
                    if pos.ndim == 1:
                        pos = pos.view(1, 1, T, 1)
                    else:
                        pos = pos.unsqueeze(1).unsqueeze(-1)
                else:
                    pos = torch.arange(
                        past_len, past_len + T, device=q.device, dtype=c_dtype
                    ).view(1, 1, T, 1)
                log_n = torch.log(pos + 2.0)
            s_h = F.softplus(self.ssmax_s.to(dtype=c_dtype)).view(1, self.n_heads, 1, 1)
            q = (q.to(dtype=c_dtype) * (s_h * log_n)).to(dtype=q.dtype)

        if not (q.dtype == k.dtype == v.dtype):
            raise ValueError(
                f"GQAAttention requires matching q/k/v dtypes before attention dispatch, "
                f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
            )

        sdpa_mask: Optional[torch.Tensor] = attn_mask
        if sdpa_mask is not None:
            is_causal = False
        elif past_len == 0:
            is_causal = True
        elif T == 1:
            is_causal = False
        else:
            total_k = past_len + T
            q_pos = torch.arange(past_len, total_k, device=q.device)[:, None]
            k_pos = torch.arange(total_k, device=q.device)[None, :]
            sdpa_mask = q_pos >= k_pos
            is_causal = False

        delta_p_cur: Optional[torch.Tensor] = None
        _, H_q, T_q, D_q = q.shape
        H_kv_q = k.shape[1]
        total_k_q = k.shape[2]
        sm_scale = 1.0 / math.sqrt(float(D_q))
        can_use_a2_combined = (
            self.use_fused_ops
            and self.use_sink_logit
            and self.sink_logit is not None
            and (delta_erasure_logit is not None or gate_logits is not None)
            and sdpa_mask is None
            and block_mask is None
            and T_q == total_k_q
            and T_q > 0
            and 16 <= D_q <= 128
            and (H_q % H_kv_q == 0)
            and self.sdpa_backend != "math"
            and (not q.is_cuda or has_triton_attn())
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
        )
        can_use_a2_flex = (
            self.use_sink_logit
            and self.sink_logit is not None
            and block_mask is not None
            and (
                delta_erasure_logit is not None
                or (self.use_fused_ops and gate_logits is not None)
            )
        )
        if can_use_a2_combined:
            assert self.sink_logit is not None
            out, delta_p_cur = _gqa_lse_sink_post_attn(
                q,
                k,
                v,
                self.sink_logit,
                is_causal=is_causal,
                sm_scale=sm_scale,
                sdpa_backend=self.sdpa_backend,
                delta_prev_p=delta_prev_p,
                delta_erasure_logit=delta_erasure_logit,
                gate_logits=gate_logits,
                gate_bias=self.attn_gate_bias,
                norm_eps=1e-6,
            )
        elif can_use_a2_flex:
            assert self.sink_logit is not None
            from torch.nn.attention.flex_attention import flex_attention

            try:
                from torch.nn.attention.flex_attention import AuxRequest

                out_raw_f, aux_f = flex_attention(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    enable_gqa=(self.n_rep > 1),
                    return_aux=AuxRequest(lse=True),
                )
                lse_raw_f = aux_f.lse
            except (ImportError, TypeError):
                out_raw_f, lse_raw_f = flex_attention(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    enable_gqa=(self.n_rep > 1),
                    return_lse=True,
                )
            out, delta_p_cur = fused_post_attn_sink_delta_gate_transpose(
                out_raw_f,
                lse_raw_f,
                self.sink_logit,
                delta_prev_p=delta_prev_p,
                delta_erasure_logit=delta_erasure_logit,
                gate_logits=gate_logits,
                gate_bias=self.attn_gate_bias,
                norm_eps=1e-6,
            )
        elif (
            self.use_triton_attn
            and sdpa_mask is None
            and block_mask is None
            and is_causal
            and kv_cache is None
            and not self.use_sink_logit
            and delta_erasure_logit is None
        ):
            # B3: GQA-native split-dQ + fused-dKdV with division-free fused output gate + transpose.
            out = triton_gqa_gated_attn(
                q,
                k,
                v,
                gate_logits,
                self.attn_gate_bias,
                is_causal=True,
                return_bt_hd=True,
            )
        else:
            # P0-06: when sink_logit + deltaloop_v5 unit-RMS run through an unfused/masked
            # fallback in BF16/FP16 during autograd, keep out_sink in FP32 across the boundary
            # into unit-RMS so BF16 rounding cannot destroy <dO_sink, O_sink> = O(eps)
            # orthogonality (-1068x d_sink). Gated on torch.is_grad_enabled() so inference /
            # CUDAGraph decode stays on the P0-04 zero-copy BF16/FP16 GQA fast path.
            keep_sink_fp32 = bool(
                torch.is_grad_enabled()
                and self.use_sink_logit
                and self.sink_logit is not None
                and delta_erasure_logit is not None
                and q.dtype in (torch.bfloat16, torch.float16)
            )
            if self.use_sink_logit and self.sink_logit is not None:
                out = _run_sdpa_with_sink(
                    q,
                    k,
                    v,
                    self.sink_logit,
                    enable_gqa=(self.n_rep > 1),
                    sdpa_backend=self.sdpa_backend,
                    is_causal=is_causal,
                    attn_mask=sdpa_mask,
                    block_mask=block_mask,
                    out_dtype=(torch.float32 if keep_sink_fp32 else None),
                )
            else:
                out = _run_sdpa(
                    q,
                    k,
                    v,
                    enable_gqa=(self.n_rep > 1),
                    sdpa_backend=self.sdpa_backend,
                    is_causal=is_causal,
                    attn_mask=sdpa_mask,
                    block_mask=block_mask,
                )
            if self.use_fused_ops and delta_erasure_logit is not None and not keep_sink_fp32:
                out, delta_p_cur = fused_post_attn_sink_delta_gate_transpose(
                    out,
                    None,
                    None,
                    delta_prev_p=delta_prev_p,
                    delta_erasure_logit=delta_erasure_logit,
                    gate_logits=gate_logits,
                    gate_bias=self.attn_gate_bias,
                    norm_eps=1e-6,
                )
            else:
                if delta_erasure_logit is not None:
                    c_dtype = torch.float64 if out.dtype == torch.float64 else torch.float32
                    u_f = out.to(dtype=c_dtype)
                    u_unit = u_f * torch.rsqrt(u_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    delta_p_cur = u_unit.to(dtype=q.dtype)
                    if delta_prev_p is not None:
                        beta = 2.0 * torch.sigmoid(delta_erasure_logit.to(dtype=c_dtype)).view(
                            1, self.n_heads, 1, 1
                        )
                        p_f = delta_prev_p.to(dtype=c_dtype)
                        proj_coeff = (u_unit * p_f).mean(dim=-1, keepdim=True)
                        u_unit = u_unit - beta * proj_coeff * p_f
                    out = u_unit.to(dtype=q.dtype)
                if gate_logits is not None:
                    if self.use_fused_ops:
                        # Single-pass bias add + sigmoid + output gate + BHTD->BT(HD) transpose.
                        out = fused_attn_out_gate_transpose(out, gate_logits, self.attn_gate_bias)
                    else:
                        if self.attn_gate_bias is not None:
                            gate_logits = gate_logits + self.attn_gate_bias.to(dtype=gate_logits.dtype)
                        gate = torch.sigmoid(gate_logits).view(B, T, self.n_heads, 1)
                        out = (out.transpose(1, 2) * gate).contiguous().view(B, T, self.q_dim)
                else:
                    out = out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        proj = self.o_proj(out)
        if not (return_v or return_delta_p or return_da_kv):
            return proj
        if return_v and not (return_delta_p or return_da_kv):
            assert v_raw_out is not None
            return proj, v_raw_out
        return proj, v_raw_out, delta_p_cur, da_kv_out


class SwiGLU(nn.Module):
    """SwiGLU / PowLU (m=3, arXiv:2605.25704) / LC-MoA FFN with fused gate+up projection."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        use_fused_ops: bool = True,
        use_powlu: bool = False,
        use_triton_powlu_gemm: bool = False,
        use_lc_moa: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.d_ff = d_ff
        self.use_fused_ops = bool(use_fused_ops)
        self.use_powlu = bool(use_powlu)
        self.use_triton_powlu_gemm = bool(use_triton_powlu_gemm)
        self.use_lc_moa = bool(use_lc_moa)
        self.gate_up_proj = nn.Linear(dim, 2 * d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, dim, bias=False)
        if self.use_lc_moa:
            self.moa_router: Optional[nn.Linear] = nn.Linear(dim + 1, 3, bias=True)
            nn.init.zeros_(self.moa_router.weight)
            with torch.no_grad():
                self.moa_router.bias.copy_(torch.tensor([2.3, 0.0, 0.0]))
        else:
            self.moa_router = None

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # Seamlessly load legacy unfused (gate_proj, up_proj) checkpoints.
        gu_k = prefix + "gate_up_proj.weight"
        gk, uk = prefix + "gate_proj.weight", prefix + "up_proj.weight"
        if gu_k not in state_dict and gk in state_dict and uk in state_dict:
            wg, wu = state_dict[gk], state_dict[uk]
            if wg.ndim == 2 and wu.ndim == 2 and wg.shape[1] == wu.shape[1]:
                state_dict[gu_k] = torch.cat((state_dict.pop(gk), state_dict.pop(uk)), dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _act(self, gate_up: torch.Tensor) -> torch.Tensor:
        if self.use_powlu:
            if self.use_fused_ops:
                return fused_powlu_m3(gate_up)
            gate, up = gate_up.chunk(2, dim=-1)
            return powlu_m3_gated(gate, up)
        if self.use_fused_ops:
            return fused_swiglu(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _act_and_down(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self._act(gate_up))

    def _lc_moa_act_and_down(self, gate_up: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        act = (
            w[..., 0:1] * powlu_m3_gated(gate, up)
            + w[..., 1:2] * (torch.sigmoid(gate) * up)
            + w[..., 2:3] * (F.relu(gate).clamp(max=6.0) * up)
        )
        return self.down_proj(act)

    def forward(self, x: torch.Tensor, *, checkpoint_act: bool = False, loop_idx: int = 0) -> torch.Tensor:
        if self.use_lc_moa and self.moa_router is not None:
            gate_up = self.gate_up_proj(x)
            rw = self.moa_router.weight
            rb = self.moa_router.bias
            r_log = math.log(float(loop_idx) + 1.0)
            eff_b = (rb + r_log * rw[:, self.dim]) if rb is not None else (r_log * rw[:, self.dim])
            w = torch.softmax(F.linear(x, rw[:, : self.dim], eff_b).float(), dim=-1).to(
                dtype=gate_up.dtype
            )
            if checkpoint_act and self.training:
                return checkpoint(
                    self._lc_moa_act_and_down,
                    gate_up,
                    w,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            return self._lc_moa_act_and_down(gate_up, w)
        if (
            self.use_powlu
            and self.use_triton_powlu_gemm
            and not (checkpoint_act and self.training)
            and type(self.gate_up_proj) is nn.Linear
            and type(self.down_proj) is nn.Linear
            and self.gate_up_proj.bias is None
            and self.down_proj.bias is None
        ):
            return fused_powlu_mlp(x, self.gate_up_proj.weight, self.down_proj.weight)
        gate_up = self.gate_up_proj(x)
        if checkpoint_act and self.training:
            return checkpoint(
                self._act_and_down, gate_up, use_reentrant=False, preserve_rng_state=False
            )
        return self.down_proj(self._act(gate_up))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, is_core: bool = False) -> None:
        super().__init__()
        self.is_core = bool(is_core)
        self.use_fused_ops = bool(getattr(cfg, "use_fused_ops", True))
        self.use_peri_ln = bool(getattr(cfg, "use_peri_ln", False))
        self.use_canon_ac = bool(getattr(cfg, "use_canon_ac", False)) and is_core
        self.use_olt = bool(getattr(cfg, "use_olt", False)) and is_core
        self.use_proj_spheretnorm = bool(getattr(cfg, "use_proj_spheretnorm", False)) and is_core
        self.use_deltaloop = bool(getattr(cfg, "use_deltaloop", False)) and is_core
        self.deltaloop_v5 = bool(getattr(cfg, "deltaloop_v5", False)) and self.use_deltaloop
        self.use_x0r = bool(getattr(cfg, "use_x0r", False))
        self.use_depth_attention = bool(getattr(cfg, "use_depth_attention", False)) and is_core
        unit_rms = bool(getattr(cfg, "use_unit_rms_norm", False))

        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, unit_rms=unit_rms)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, unit_rms=unit_rms)
        self.ffn = SwiGLU(
            cfg.dim,
            cfg.d_ff,
            use_fused_ops=self.use_fused_ops,
            use_powlu=bool(getattr(cfg, "use_powlu", False)),
            use_triton_powlu_gemm=bool(getattr(cfg, "use_triton_powlu_gemm", False)),
            use_lc_moa=bool(getattr(cfg, "use_lc_moa", False)) and is_core,
        )
        # DeltaLoop (arXiv:2612.22671) MUST delete core post_attn_norm so Peri-LN does not
        # re-normalize away DeltaLoop's channel gate g^(r) and Loop-muP scale s_l.
        # P0-7: keep unit_rms=False on post_attn_norm / post_ffn_norm so UnitRMSNorm does
        # not rescale Loop-muP init 1/(R_ref*sqrt(2*n_core)) up to RMS=1 (12.65x-16x blowup).
        if self.use_peri_ln:
            self.post_attn_norm: Optional[RMSNorm] = (
                None if self.use_deltaloop else RMSNorm(cfg.dim, eps=cfg.norm_eps, unit_rms=False)
            )
            self.post_ffn_norm: Optional[RMSNorm] = RMSNorm(cfg.dim, eps=cfg.norm_eps, unit_rms=False)
        else:
            self.post_attn_norm = None
            self.post_ffn_norm = None

        if self.use_x0r:
            self.x0r_beta: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.05))
        else:
            self.x0r_beta = None

        if self.use_depth_attention:
            self.da_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor([0.0, 0.0, 0.0, 2.0], dtype=torch.float32)
            )
        else:
            self.da_bias = None

        if self.use_deltaloop:
            r_ref = int(getattr(cfg, "loop_mup_r_ref", 0))
            n_core = max(1, int(getattr(cfg, "n_core_layers", 1)))
            init_s = (1.0 / (r_ref * math.sqrt(2.0 * n_core))) if r_ref > 0 else 1.0
            self.delta_erasure_logit = nn.Parameter(torch.zeros(cfg.n_heads))
            self.delta_gate_down = nn.Linear(cfg.dim, 16, bias=False)
            self.delta_gate_up = nn.Linear(16, cfg.dim, bias=True)
            if self.deltaloop_v5:
                init_raw = math.log(math.expm1(max(init_s, 1e-4)))
                self.delta_loop_scale = nn.Parameter(torch.tensor(init_raw))
                nn.init.normal_(self.delta_gate_down.weight, mean=0.0, std=cfg.init_std)
                nn.init.normal_(self.delta_gate_up.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(self.delta_gate_up.bias)
            else:
                self.delta_loop_scale = nn.Parameter(torch.tensor(init_s))
                nn.init.normal_(self.delta_gate_down.weight, mean=0.0, std=cfg.init_std)
                nn.init.zeros_(self.delta_gate_up.weight)
                nn.init.zeros_(self.delta_gate_up.bias)  # 2 * sigmoid(0) = 1.0 identity start
        else:
            self.delta_erasure_logit = None
            self.delta_gate_down = None
            self.delta_gate_up = None
            self.delta_loop_scale = None
        if self.use_canon_ac:
            _fused = bool(getattr(cfg, "use_fused_ops", True))
            self.canon_a: Optional[CausalDepthwiseConv1d] = CausalDepthwiseConv1d(cfg.dim, kernel_size=4, use_fused_ops=_fused)
            self.canon_c: Optional[CausalDepthwiseConv1d] = CausalDepthwiseConv1d(cfg.dim, kernel_size=4, use_fused_ops=_fused)
        else:
            self.canon_a = None
            self.canon_c = None

    def _effective_delta_scale(self, dtype: torch.dtype) -> torch.Tensor:
        assert self.delta_loop_scale is not None
        if self.deltaloop_v5:
            return F.softplus(self.delta_loop_scale.float()).to(dtype=dtype)
        return self.delta_loop_scale.clamp(0.0, 2.0).to(dtype=dtype)

    def _ffn_residual(
        self,
        x: torch.Tensor,
        ffn_scale: Optional[torch.Tensor],
        eot_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eot_bitmask: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        ffn_in = self.ffn_norm(x, scale=ffn_scale)
        if self.canon_c is not None:
            ffn_in = self.canon_c(
                ffn_in,
                eot_mask=eot_mask,
                valid_mask=valid_mask,
                bitmask=eot_bitmask,
            )
        ffn_out = self.ffn(ffn_in, loop_idx=loop_idx) if self.ffn.use_lc_moa else self.ffn(ffn_in)
        if self.post_ffn_norm is not None:
            ffn_out = self.post_ffn_norm(ffn_out)
        return ffn_out

    def forward_residual(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        checkpoint_mlp: bool = False,
        checkpoint_powlu: bool = False,
        checkpoint_lc_moa: bool = False,
        kv_cache: Optional[LoopedKVCache] = None,
        cache_key: Optional[tuple[Any, ...]] = None,
        v_residual: Optional[torch.Tensor] = None,
        v_res_lambda: Optional[torch.Tensor] = None,
        return_v: bool = False,
        eot_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eot_bitmask: Optional[torch.Tensor] = None,
        incoming_olt: bool = False,
        defer_post_ffn_olt: bool = False,
        incoming_post_norm_weight: Optional[torch.Tensor] = None,
        incoming_post_norm_eps: float = 1e-6,
        defer_post_ffn_norm: bool = False,
        block_mask: Any = None,
        x0_unit: Optional[torch.Tensor] = None,
        delta_prev_p: Optional[torch.Tensor] = None,
        return_delta_p: bool = False,
        da_bank: Optional[Sequence[Optional[tuple[Any, ...]]]] = None,
        return_da_kv: bool = False,
        loop_idx: int = 0,
        pos_ids: Optional[torch.Tensor] = None,
        detach_loop_gates: bool = False,
        ssmax_log_n: Optional[torch.Tensor] = None,
        rope_n_rot: Optional[int] = None,
        precomputed_eff_attn_w: Optional[torch.Tensor] = None,
        precomputed_eff_ffn_w: Optional[torch.Tensor] = None,
    ) -> Any:
        eff_attn_w = (
            precomputed_eff_attn_w
            if precomputed_eff_attn_w is not None
            else self.attn_norm.effective_weight(attn_scale)
        )
        use_x0r_here = self.use_x0r and self.x0r_beta is not None and x0_unit is not None
        x0r_beta_eff = (
            (self.x0r_beta.detach() if detach_loop_gates else self.x0r_beta)
            if use_x0r_here and self.x0r_beta is not None
            else None
        )
        fuse_norm_canon_a = (
            self.use_fused_ops
            and self.canon_a is not None
            and self.canon_a.use_fused_ops
            and self.canon_a.kernel_size == 4
            and eot_bitmask is not None
            and kv_cache is None
            and valid_mask is None
            and (not self.use_proj_spheretnorm)
            and (not use_x0r_here)
        )
        if fuse_norm_canon_a:
            assert self.canon_a is not None
            attn_in, res = fused_norm_canon_k4(
                hidden,
                residual,
                eff_attn_w,
                self.canon_a.dw_conv.weight.squeeze(1),
                self.canon_a.dw_conv.bias,
                eot_bitmask,
                post_weight=incoming_post_norm_weight,
                post_eps=incoming_post_norm_eps,
                olt_eps=1e-6,
                norm_eps=self.attn_norm.eps,
                use_olt=bool(incoming_olt and residual is not None),
                add_residual=True,
            )
        else:
            if residual is None:
                if incoming_post_norm_weight is not None:
                    hf = hidden.float()
                    rstd_d = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                    hidden = (hf * rstd_d * incoming_post_norm_weight.float()).to(dtype=hidden.dtype)
                res = hidden
                if use_x0r_here:
                    assert x0r_beta_eff is not None and x0_unit is not None
                    res_rms = res.detach().float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                    m_in = (res.float() + x0r_beta_eff.float() * res_rms * x0_unit.float()).to(dtype=res.dtype)
                    attn_in = self.attn_norm(m_in, eff_weight=eff_attn_w)
                else:
                    attn_in = self.attn_norm(res, eff_weight=eff_attn_w)
            elif self.use_proj_spheretnorm:
                if self.use_fused_ops:
                    w_attn = None if use_x0r_here else eff_attn_w
                    if incoming_post_norm_weight is not None:
                        attn_in, res = fused_post_norm_olt_add_rms_norm(
                            hidden,
                            residual,
                            incoming_post_norm_weight,
                            w_attn,
                            post_eps=incoming_post_norm_eps,
                            olt_eps=1e-6,
                            norm_eps=self.attn_norm.eps,
                            sphere_retract=True,
                        )
                    else:
                        attn_in, res = fused_olt_add_rms_norm(
                            hidden,
                            residual,
                            w_attn,
                            olt_eps=1e-6,
                            norm_eps=self.attn_norm.eps,
                            sphere_retract=True,
                        )
                    if use_x0r_here:
                        assert x0r_beta_eff is not None and x0_unit is not None
                        m_in = (res.float() + x0r_beta_eff.float() * x0_unit.float()).to(dtype=res.dtype)
                        attn_in = self.attn_norm(m_in, eff_weight=eff_attn_w)
                else:
                    if incoming_post_norm_weight is not None:
                        hf = hidden.float()
                        rstd_d = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                        hidden = (hf * rstd_d * incoming_post_norm_weight.float()).to(dtype=hidden.dtype)
                    if use_x0r_here:
                        assert x0r_beta_eff is not None and x0_unit is not None
                        _, res = proj_spheretnorm_add_rms_norm(
                            hidden, residual, None,
                            olt_eps=1e-6, norm_eps=self.attn_norm.eps,
                        )
                        m_in = (res.float() + x0r_beta_eff.float() * x0_unit.float()).to(dtype=res.dtype)
                        attn_in = self.attn_norm(m_in, eff_weight=eff_attn_w)
                    else:
                        attn_in, res = proj_spheretnorm_add_rms_norm(
                            hidden, residual, eff_attn_w,
                            olt_eps=1e-6, norm_eps=self.attn_norm.eps,
                        )
            elif use_x0r_here:
                assert x0r_beta_eff is not None and x0_unit is not None
                if incoming_post_norm_weight is not None:
                    hf = hidden.float()
                    rstd_d = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                    hidden = (hf * rstd_d * incoming_post_norm_weight.float()).to(dtype=hidden.dtype)
                if incoming_olt:
                    hidden = olt_tangential_project(hidden, residual)
                res = hidden + residual
                res_rms = res.detach().float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                m_in = (res.float() + x0r_beta_eff.float() * res_rms * x0_unit.float()).to(dtype=res.dtype)
                attn_in = self.attn_norm(m_in, eff_weight=eff_attn_w)
            elif self.use_fused_ops:
                if incoming_post_norm_weight is not None:
                    if incoming_olt:
                        attn_in, res = fused_post_norm_olt_add_rms_norm(
                            hidden,
                            residual,
                            incoming_post_norm_weight,
                            eff_attn_w,
                            post_eps=incoming_post_norm_eps,
                            olt_eps=1e-6,
                            norm_eps=self.attn_norm.eps,
                        )
                    else:
                        attn_in, res = fused_post_norm_add_rms_norm(
                            hidden,
                            residual,
                            incoming_post_norm_weight,
                            eff_attn_w,
                            post_eps=incoming_post_norm_eps,
                            norm_eps=self.attn_norm.eps,
                        )
                elif incoming_olt:
                    attn_in, res = fused_olt_add_rms_norm(
                        hidden,
                        residual,
                        eff_attn_w,
                        olt_eps=1e-6,
                        norm_eps=self.attn_norm.eps,
                    )
                else:
                    attn_in, res = fused_add_rms_norm(
                        hidden,
                        residual,
                        eff_attn_w,
                        self.attn_norm.eps,
                    )
            else:
                if incoming_post_norm_weight is not None:
                    hf = hidden.float()
                    rstd_d = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                    hidden = (hf * rstd_d * incoming_post_norm_weight.float()).to(dtype=hidden.dtype)
                if incoming_olt:
                    hidden = olt_tangential_project(hidden, residual)
                res = hidden + residual
                attn_in = self.attn_norm(res, eff_weight=eff_attn_w)

            if self.canon_a is not None:
                canon_a_key = (cache_key + ("canon_a",)) if cache_key is not None else None
                attn_in = self.canon_a(
                    attn_in,
                    cache=kv_cache,
                    cache_key=canon_a_key,
                    eot_mask=eot_mask,
                    valid_mask=valid_mask,
                    bitmask=eot_bitmask,
                )

        erasure_logit = (
            (self.delta_erasure_logit.detach() if detach_loop_gates else self.delta_erasure_logit)
            if (self.deltaloop_v5 and self.delta_erasure_logit is not None)
            else None
        )
        want_dp = bool(return_delta_p and self.deltaloop_v5)
        want_da = bool(return_da_kv)
        da_bias_eff = (
            (self.da_bias.detach() if detach_loop_gates else self.da_bias)
            if (self.use_depth_attention and self.da_bias is not None)
            else None
        )
        attn_res = self.attn(
            attn_in,
            cos,
            sin,
            kv_cache=kv_cache,
            cache_key=cache_key,
            v_residual=v_residual,
            v_res_lambda=v_res_lambda,
            return_v=return_v,
            attn_mask=attn_mask,
            block_mask=block_mask,
            delta_erasure_logit=erasure_logit,
            delta_prev_p=delta_prev_p if self.deltaloop_v5 else None,
            return_delta_p=want_dp,
            da_bank=da_bank if self.use_depth_attention else None,
            da_bias=da_bias_eff,
            return_da_kv=want_da,
            pos_ids=pos_ids,
            ssmax_log_n=ssmax_log_n,
            rope_n_rot=rope_n_rot,
        )
        delta_p_cur: Optional[torch.Tensor] = None
        da_kv_cur: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        if return_v and not (want_dp or want_da):
            attn_out, v_out = attn_res
        elif want_dp or want_da:
            attn_out, v_out, delta_p_cur, da_kv_cur = attn_res
        else:
            attn_out = attn_res
            v_out = None

        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)

        if self.use_deltaloop and self.delta_gate_down is not None and self.delta_gate_up is not None:
            assert self.delta_loop_scale is not None
            if self.use_fused_ops:
                wd = self.delta_gate_down.weight
                wu = self.delta_gate_up.weight
                if wd.dtype != attn_out.dtype:
                    wd = wd.to(dtype=attn_out.dtype)
                if wu.dtype != attn_out.dtype:
                    wu = wu.to(dtype=attn_out.dtype)
                if detach_loop_gates:
                    attn_out = fused_deltaloop_channel_gate(
                        attn_out,
                        attn_in.detach(),
                        wd.detach(),
                        wu.detach(),
                        self.delta_gate_up.bias.detach()
                        if self.delta_gate_up.bias is not None
                        else None,
                        self.delta_loop_scale.detach(),
                        use_softplus=self.deltaloop_v5,
                    )
                else:
                    attn_out = fused_deltaloop_channel_gate(
                        attn_out,
                        attn_in,
                        wd,
                        wu,
                        self.delta_gate_up.bias,
                        self.delta_loop_scale,
                        use_softplus=self.deltaloop_v5,
                    )
            else:
                if detach_loop_gates:
                    g_ch = (
                        2.0 * torch.sigmoid(self.delta_gate_up(F.silu(self.delta_gate_down(attn_in))))
                    ).detach()
                    s_eff = self._effective_delta_scale(attn_out.dtype).detach()
                    attn_out = attn_out * g_ch * s_eff
                else:
                    g_ch = 2.0 * torch.sigmoid(self.delta_gate_up(F.silu(self.delta_gate_down(attn_in))))
                    attn_out = attn_out * g_ch * self._effective_delta_scale(attn_out.dtype)

        def _pack_return(f_out: torch.Tensor, r_out: torch.Tensor) -> Any:
            if not (return_v or return_delta_p or return_da_kv):
                return f_out, r_out
            if return_v and not (return_delta_p or return_da_kv):
                assert v_out is not None
                return f_out, r_out, v_out
            return f_out, r_out, v_out, delta_p_cur, da_kv_cur

        eff_ffn_w = (
            precomputed_eff_ffn_w
            if precomputed_eff_ffn_w is not None
            else self.ffn_norm.effective_weight(ffn_scale)
        )
        want_ckpt_act = bool(
            self.training
            and (checkpoint_powlu or (checkpoint_lc_moa and self.ffn.use_lc_moa))
        )

        if self.use_proj_spheretnorm:
            if self.use_fused_ops:
                ffn_in, res = fused_olt_add_rms_norm(
                    attn_out,
                    res,
                    eff_ffn_w,
                    olt_eps=1e-6,
                    norm_eps=self.ffn_norm.eps,
                    sphere_retract=True,
                )
            else:
                ffn_in, res = proj_spheretnorm_add_rms_norm(
                    attn_out,
                    res,
                    eff_ffn_w,
                    olt_eps=1e-6,
                    norm_eps=self.ffn_norm.eps,
                )
            if self.canon_c is not None:
                canon_c_key = (cache_key + ("canon_c",)) if cache_key is not None else None
                ffn_in = self.canon_c(
                    ffn_in,
                    cache=kv_cache,
                    cache_key=canon_c_key,
                    eot_mask=eot_mask,
                    valid_mask=valid_mask,
                    bitmask=eot_bitmask,
                )
            if checkpoint_mlp and self.training:
                ffn_out = checkpoint(
                    lambda x_in: self.ffn(x_in, loop_idx=loop_idx) if self.ffn.use_lc_moa else self.ffn(x_in),
                    ffn_in,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            elif want_ckpt_act:
                ffn_out = self.ffn(ffn_in, checkpoint_act=True, loop_idx=loop_idx)
            else:
                ffn_out = self.ffn(ffn_in, loop_idx=loop_idx) if self.ffn.use_lc_moa else self.ffn(ffn_in)
            if self.post_ffn_norm is not None and not defer_post_ffn_norm:
                ffn_out = self.post_ffn_norm(ffn_out)
            if not defer_post_ffn_olt:
                ffn_out = olt_tangential_project(ffn_out, res)
            return _pack_return(ffn_out, res)

        if self.use_fused_ops:
            fuse_norm_canon_c = (
                self.canon_c is not None
                and self.canon_c.use_fused_ops
                and self.canon_c.kernel_size == 4
                and eot_bitmask is not None
                and kv_cache is None
                and valid_mask is None
            )
            if fuse_norm_canon_c:
                assert self.canon_c is not None
                ffn_in, res = fused_norm_canon_k4(
                    attn_out,
                    res,
                    eff_ffn_w,
                    self.canon_c.dw_conv.weight.squeeze(1),
                    self.canon_c.dw_conv.bias,
                    eot_bitmask,
                    post_weight=None,
                    olt_eps=1e-6,
                    norm_eps=self.ffn_norm.eps,
                    use_olt=bool(self.use_olt),
                    add_residual=True,
                )
            else:
                if self.use_olt:
                    ffn_in, res = fused_olt_add_rms_norm(
                        attn_out,
                        res,
                        eff_ffn_w,
                        olt_eps=1e-6,
                        norm_eps=self.ffn_norm.eps,
                    )
                else:
                    ffn_in, res = fused_add_rms_norm(
                        attn_out,
                        res,
                        eff_ffn_w,
                        self.ffn_norm.eps,
                    )
                if self.canon_c is not None:
                    canon_c_key = (cache_key + ("canon_c",)) if cache_key is not None else None
                    ffn_in = self.canon_c(
                        ffn_in,
                        cache=kv_cache,
                        cache_key=canon_c_key,
                        eot_mask=eot_mask,
                        valid_mask=valid_mask,
                        bitmask=eot_bitmask,
                    )
            if checkpoint_mlp and self.training:
                ffn_out = checkpoint(
                    lambda x_in: self.ffn(x_in, loop_idx=loop_idx) if self.ffn.use_lc_moa else self.ffn(x_in),
                    ffn_in,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            elif want_ckpt_act:
                ffn_out = self.ffn(ffn_in, checkpoint_act=True, loop_idx=loop_idx)
            else:
                ffn_out = self.ffn(ffn_in, loop_idx=loop_idx) if self.ffn.use_lc_moa else self.ffn(ffn_in)
            if self.post_ffn_norm is not None and not defer_post_ffn_norm:
                ffn_out = self.post_ffn_norm(ffn_out)
            if self.use_olt and not defer_post_ffn_olt:
                ffn_out = olt_tangential_project(ffn_out, res)
            return _pack_return(ffn_out, res)

        # Non-fused path: OLT applied separately before the residual add.
        if self.use_olt:
            attn_out = olt_tangential_project(attn_out, res)
        res = res + attn_out
        if checkpoint_mlp and self.training and kv_cache is None and not defer_post_ffn_norm:
            ffn_out = checkpoint(
                self._ffn_residual,
                res,
                ffn_scale,
                eot_mask,
                valid_mask,
                eot_bitmask,
                loop_idx,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            ffn_in = self.ffn_norm(res, eff_weight=eff_ffn_w)
            if self.canon_c is not None:
                canon_c_key = (cache_key + ("canon_c",)) if cache_key is not None else None
                ffn_in = self.canon_c(
                    ffn_in,
                    cache=kv_cache,
                    cache_key=canon_c_key,
                    eot_mask=eot_mask,
                    valid_mask=valid_mask,
                    bitmask=eot_bitmask,
                )
            ffn_out = self.ffn(
                ffn_in, checkpoint_act=want_ckpt_act, loop_idx=loop_idx
            )
            if self.post_ffn_norm is not None and not defer_post_ffn_norm:
                ffn_out = self.post_ffn_norm(ffn_out)
        if self.use_olt and not defer_post_ffn_olt:
            ffn_out = olt_tangential_project(ffn_out, res)
        return _pack_return(ffn_out, res)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        checkpoint_mlp: bool = False,
    ) -> torch.Tensor:
        ffn_out, res = self.forward_residual(
            x,
            None,
            cos,
            sin,
            attn_scale=attn_scale,
            ffn_scale=ffn_scale,
            checkpoint_mlp=checkpoint_mlp,
        )
        return res + ffn_out


class PreludeGate(nn.Module):
    """Huginn-style gated prelude input injection at each loop iteration."""

    def __init__(self, dim: int, norm_eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        self.dim = dim
        self.h_norm = RMSNorm(dim, eps=norm_eps)
        self.p_norm = RMSNorm(dim, eps=norm_eps)
        self.gate_proj = nn.Linear(2 * dim, dim, bias=True)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=init_std)
        # Slight negative bias so initial loop iterations mostly preserve refined state
        # while still allowing strong prelude injection.
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def precompute_prelude(
        self, h_prelude: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Precompute p_norm(h_prelude) and optional split linear projection once per sequence."""
        p_n = self.p_norm(h_prelude)
        if type(self.gate_proj) is nn.Linear:
            p_logit = F.linear(
                p_n, self.gate_proj.weight[:, self.dim :], self.gate_proj.bias
            )
            return p_n, p_logit
        return p_n, None

    def forward_with_prelude(
        self,
        h: torch.Tensor,
        h_prelude: torch.Tensor,
        p_normed: torch.Tensor,
        p_logit: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        use_fused_ops: bool = True,
    ) -> torch.Tensor:
        if residual is not None:
            if use_fused_ops:
                h_n, h_in = fused_add_rms_norm(h, residual, self.h_norm.weight, self.h_norm.eps)
            else:
                h_in = h + residual
                h_n = self.h_norm(h_in)
        else:
            h_in = h
            h_n = self.h_norm(h_in)
        if p_logit is not None and type(self.gate_proj) is nn.Linear:
            g = torch.sigmoid(
                F.linear(h_n, self.gate_proj.weight[:, : self.dim]) + p_logit
            )
        else:
            g = torch.sigmoid(self.gate_proj(torch.cat([h_n, p_normed], dim=-1)))
        return _lerp_fp32(h_in, h_prelude, g)

    def forward(self, h: torch.Tensor, h_prelude: torch.Tensor) -> torch.Tensor:
        p_n, p_logit = self.precompute_prelude(h_prelude)
        return self.forward_with_prelude(h, h_prelude, p_n, p_logit)


class _LinearSliceView:
    """Read-only row-slice view of a fused nn.Linear weight, mimicking the nn.Linear API.

    Used for fused projections (Pass 2B): `emb_proj_out` / `emb_proj_quad` are slices of
    the single `emb_proj_out_quad` parameter, and `attn.gate_proj` is a slice of the fused
    `qkv_gate_proj`. The view is NOT an nn.Module, so it never appears in
    `named_modules()` / `state_dict()`; the fused parameter keeps one canonical key.

    P0-5: `qkv_gate_proj` is now bias-free; the gate bias lives in the separate
    `attn_gate_bias` parameter. `_LinearSliceView` accepts an optional `bias_override`
    tensor so the `gate_proj` view can still expose a `.bias` for legacy compat.
    """

    __slots__ = ("_fused", "_start", "_size", "_bias_override")

    def __init__(
        self,
        fused: nn.Linear,
        start: int,
        size: int,
        bias_override: Optional[torch.Tensor] = None,
    ) -> None:
        self._fused = fused
        self._start = int(start)
        self._size = int(size)
        self._bias_override = bias_override

    @property
    def weight(self) -> torch.Tensor:
        return self._fused.weight[self._start : self._start + self._size]

    @property
    def bias(self) -> Optional[torch.Tensor]:
        if self._bias_override is not None:
            return self._bias_override
        b = self._fused.bias
        if b is None:
            return None
        return b[self._start : self._start + self._size]

    @property
    def in_features(self) -> int:
        return self._fused.in_features

    @property
    def out_features(self) -> int:
        return self._size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    __call__ = forward


class BaseFactorizedLM(nn.Module):
    """Shared factorized tied input/output embeddings and RoPE utilities."""

    VALID_CKPT_MODES = ("none", "powlu", "mlp", "every2", "full", "loop", "tail_loop")

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False
        self.grad_checkpoint_mode = "none"
        self.grad_ckpt_trigger_r = 4
        self.grad_ckpt_from_loop = 3

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_emb)
        self.emb_proj_in = nn.Linear(cfg.d_emb, cfg.dim, bias=False)
        self.use_quad_rbf_head = bool(getattr(cfg, "use_quad_rbf_head", False))
        if self.use_quad_rbf_head:
            # Signed Hermite-2 Quad-RBF output head (reuses single W_out, +37K-49K params):
            # z_v = <x, w_v> + c_det * <q, w_v^2 - sigma^2> + b_v  (lifts single-softmax rank 65 -> 129)
            # Pass 2B: `emb_proj_out` (h) and `emb_proj_quad` (q) are fused into ONE
            # `emb_proj_out_quad` GEMM (dim -> 2*d_emb); the `emb_proj_out` / `emb_proj_quad`
            # names remain as read-only slice-view properties so existing checkpoints,
            # optimizer state migration, and param-group rules keep working unchanged.
            self.emb_proj_out_quad = nn.Linear(cfg.dim, 2 * cfg.d_emb, bias=False)
            self.quad_c_det: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.05))
        else:
            self.emb_proj_out = nn.Linear(cfg.dim, cfg.d_emb, bias=False)
            self.emb_proj_out_quad: Optional[nn.Linear] = None
            self.quad_c_det = None
        if getattr(cfg, "vocab_bias", False):
            self.vocab_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(cfg.vocab_size))
        else:
            self.vocab_bias = None
        unit_rms = bool(getattr(cfg, "use_unit_rms_norm", False))
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, unit_rms=unit_rms)
        self.rope = RotaryEmbedding(
            cfg.head_dim,
            cfg.max_seq_len,
            cfg.rope_theta,
            prope_fraction=float(getattr(cfg, "prope_fraction", 1.0)),
        )

        # HadaSmooth (arXiv:2612.31016): fixed pre-head block-Hadamard rotation (0 params).
        self.use_hadasmooth = bool(getattr(cfg, "use_hadasmooth", False))
        self._hadasmooth_folded_py: bool = False
        if self.use_hadasmooth:
            self.register_buffer(
                "_hadasmooth_blk", build_block_hadamard_matrix(cfg.dim), persistent=False
            )
            self.register_buffer(
                "_hadasmooth_folded", torch.tensor(False, dtype=torch.bool), persistent=True
            )
        else:
            self._hadasmooth_folded = False

        # Optional Spelling Bee byte-aware sub-token encoder (arXiv:2612.30956).
        # Stores real UTF-8 byte IDs + validity mask persistently when loaded; emits
        # exact zero residual when no real UTF-8 table has been set (never fake BPE bit-slices).
        self.use_spelling_bee = bool(getattr(cfg, "use_spelling_bee", False))
        self._sb_has_table_py: bool = False
        if self.use_spelling_bee:
            self.spelling_bee_emb: Optional[nn.Embedding] = nn.Embedding(256, cfg.dim)
            self.spelling_bee_norm: Optional[RMSNorm] = RMSNorm(cfg.dim, eps=cfg.norm_eps)
            self.spelling_bee_gamma: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.1))
            default_sb_len = 16
            self.register_buffer(
                "_sb_byte_ids",
                torch.zeros((cfg.vocab_size, default_sb_len), dtype=torch.uint8),
                persistent=True,
            )
            self.register_buffer(
                "_sb_byte_mask",
                torch.zeros((cfg.vocab_size, default_sb_len), dtype=torch.bool),
                persistent=True,
            )
            self.register_buffer(
                "_sb_has_table",
                torch.tensor(False, dtype=torch.bool),
                persistent=True,
            )
            sb_cos, sb_sin = self._build_spelling_bee_pos_rope(
                default_sb_len, cfg.dim, device=self.spelling_bee_emb.weight.device
            )
            self.register_buffer("_sb_pos_cos", sb_cos, persistent=False)
            self.register_buffer("_sb_pos_sin", sb_sin, persistent=False)
        else:
            self.spelling_bee_emb = None
            self.spelling_bee_norm = None
            self.spelling_bee_gamma = None

        # Optional P1 Tiered Quad-RBF shortlist head (top-K unfactored dense residual).
        self.use_tiered_quad_head = bool(getattr(cfg, "use_tiered_quad_head", False))
        self.tiered_quad_k = min(int(getattr(cfg, "tiered_quad_k", 8192)), cfg.vocab_size)
        if self.use_tiered_quad_head and self.tiered_quad_k > 0:
            self.head_shortlist: Optional[nn.Linear] = nn.Linear(
                cfg.dim, self.tiered_quad_k, bias=False
            )
        else:
            self.head_shortlist = None

    @property
    def emb_proj_out(self) -> nn.Linear:
        """Slice view of the fused `emb_proj_out_quad` weight (rows [0, d_emb)).

        Returns a lightweight `_LinearSliceView` (not a registered submodule) so the
        fused parameter keeps a single canonical state_dict key while legacy code
        paths (`emb_proj_out.weight`, FP8 filters, init) keep working unchanged.
        When the quad head is disabled, a real `emb_proj_out` module is registered
        instead and this property returns it directly.
        """
        modules = self.__dict__.get("_modules", {})
        real = modules.get("emb_proj_out")
        if real is not None:
            return real
        fused = modules.get("emb_proj_out_quad")
        if fused is None:
            raise AttributeError("emb_proj_out")
        return _LinearSliceView(fused, 0, self.cfg.d_emb)

    @emb_proj_out.setter
    def emb_proj_out(self, value: nn.Linear) -> None:
        # Non-quad configs assign a real nn.Linear here during __init__.
        self.__dict__.setdefault("_modules", {})["emb_proj_out"] = value

    @property
    def emb_proj_quad(self) -> Optional[nn.Linear]:
        """Slice view of the fused `emb_proj_out_quad` weight (rows [d_emb, 2*d_emb))."""
        modules = self.__dict__.get("_modules", {})
        real = modules.get("emb_proj_quad")
        if real is not None:
            return real
        fused = modules.get("emb_proj_out_quad")
        if fused is None:
            return None
        return _LinearSliceView(fused, self.cfg.d_emb, self.cfg.d_emb)

    @emb_proj_quad.setter
    def emb_proj_quad(self, value: Optional[nn.Linear]) -> None:
        # Legacy assignment path (pre-fusion checkpoints / external code); ignored when
        # the fused module exists since the property is a read-only view of it.
        if value is not None:
            self.__dict__.setdefault("_modules", {})["emb_proj_quad"] = value

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # P0-01: Stage 1/2 checkpoints with loop_mtp_weight > 0 store training-only
        # `loop_mtp_proj.weight`; drop it cleanly when loading into a post-training /
        # inference model built with loop_mtp_weight == 0.0 (self.loop_mtp_proj is None).
        mtp_k = prefix + "loop_mtp_proj.weight"
        if (
            mtp_k in state_dict
            and getattr(self, "loop_mtp_proj", None) is None
            and float(getattr(self.cfg, "loop_mtp_weight", 0.0)) == 0.0
        ):
            state_dict.pop(mtp_k)
        # Seamlessly load legacy unfused (emb_proj_out + emb_proj_quad) checkpoints
        # into the fused emb_proj_out_quad parameter (Pass 2B).
        fused_k = prefix + "emb_proj_out_quad.weight"
        out_k = prefix + "emb_proj_out.weight"
        quad_k = prefix + "emb_proj_quad.weight"
        if fused_k not in state_dict and out_k in state_dict and quad_k in state_dict:
            w_out, w_quad = state_dict[out_k], state_dict[quad_k]
            if (
                w_out.ndim == 2
                and w_quad.ndim == 2
                and w_out.shape == w_quad.shape
                and w_out.shape[1] == self.cfg.dim
            ):
                state_dict[fused_k] = torch.cat(
                    (state_dict.pop(out_k), state_dict.pop(quad_k)), dim=0
                )
        if self.use_hadasmooth:
            hf_k = prefix + "_hadasmooth_folded"
            if hf_k not in state_dict:
                state_dict[hf_k] = torch.tensor(False, dtype=torch.bool)
        if self.use_spelling_bee:
            ids_k = prefix + "_sb_byte_ids"
            mask_k = prefix + "_sb_byte_mask"
            has_k = prefix + "_sb_has_table"
            if ids_k in state_dict:
                saved_ids = state_dict[ids_k]
                if saved_ids.ndim == 2 and saved_ids.shape[0] == self.cfg.vocab_size:
                    n_b = int(saved_ids.shape[1])
                    if self._sb_byte_ids.shape[1] != n_b:
                        dev = self._sb_byte_ids.device
                        self._sb_byte_ids = torch.zeros(
                            (self.cfg.vocab_size, n_b), dtype=torch.uint8, device=dev
                        )
                        self._sb_byte_mask = torch.zeros(
                            (self.cfg.vocab_size, n_b), dtype=torch.bool, device=dev
                        )
                        sb_cos, sb_sin = self._build_spelling_bee_pos_rope(
                            n_b, self.cfg.dim, device=dev
                        )
                        self._sb_pos_cos = sb_cos
                        self._sb_pos_sin = sb_sin
                    if saved_ids.dtype != torch.uint8:
                        state_dict[ids_k] = saved_ids.clamp(0, 255).to(dtype=torch.uint8)
            else:
                state_dict[ids_k] = torch.zeros_like(self._sb_byte_ids)
            if mask_k not in state_dict:
                state_dict[mask_k] = torch.zeros_like(self._sb_byte_mask)
            if has_k not in state_dict:
                state_dict[has_k] = torch.tensor(False, dtype=torch.bool)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.use_hadasmooth and isinstance(self._hadasmooth_folded, torch.Tensor):
            self._hadasmooth_folded_py = bool(self._hadasmooth_folded.item())
        if self.use_spelling_bee and isinstance(self._sb_has_table, torch.Tensor):
            self._sb_has_table_py = bool(self._sb_has_table.item())

    def _init_backbone_weights(self) -> None:
        std = self.cfg.init_std
        use_peri_ln = bool(getattr(self.cfg, "use_peri_ln", False))
        depth_scaled = bool(getattr(self.cfg, "depth_scaled_init", False))
        depth_factor = 1.0 / math.sqrt(2.0 * max(1, self.cfg.effective_layers))
        # When use_peri_ln=True, post_attn_norm / post_ffn_norm immediately follow o_proj / down_proj.
        # Scaling linear weights before RMSNorm cancels in forward while amplifying rstd in backward (P0-1);
        # carry depth scaling on post_*_norm.weight instead and keep linear projections at flat std.
        scale_linears = depth_scaled and (not use_peri_ln)
        resid_std = std * depth_factor if scale_linears else std
        for name, mod in self.named_modules():
            if name.startswith("engram_"):
                continue
            if isinstance(mod, nn.Linear):
                if scale_linears and (name.endswith(".o_proj") or name.endswith(".down_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    if name.endswith("prelude_gate.gate_proj"):
                        nn.init.constant_(mod.bias, -1.0)
                    elif name.endswith(".attn.gate_proj"):
                        nn.init.constant_(mod.bias, 1.0)
                    else:
                        nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, CausalDepthwiseConv1d):
                nn.init.zeros_(mod.dw_conv.weight)
                nn.init.zeros_(mod.dw_conv.bias)
            elif isinstance(mod, RMSNorm) and (
                name.endswith(".post_attn_norm") or name.endswith(".post_ffn_norm")
            ):
                r_ref = int(getattr(self.cfg, "loop_mup_r_ref", 0))
                if r_ref > 0 and name.startswith("core."):
                    n_core = max(1, int(getattr(self.cfg, "n_core_layers", 1)))
                    nn.init.constant_(mod.weight, 1.0 / (r_ref * math.sqrt(2.0 * n_core)))
                else:
                    nn.init.constant_(mod.weight, depth_factor if depth_scaled else 1.0)
        if self.use_quad_rbf_head and self.emb_proj_out_quad is not None:
            # Fused head: out rows keep the generic std init, quad rows use 1/sqrt(dim).
            with torch.no_grad():
                w = self.emb_proj_out_quad.weight
                nn.init.normal_(w[: self.cfg.d_emb], mean=0.0, std=std)
                nn.init.normal_(
                    w[self.cfg.d_emb :], mean=0.0, std=1.0 / math.sqrt(self.cfg.dim)
                )
        # Preserve DeltaLoop identity-start gate_up & Loop-muP scale after generic linear init.
        for mod in self.modules():
            if isinstance(mod, TransformerBlock) and mod.use_deltaloop:
                if mod.delta_gate_up is not None:
                    if mod.deltaloop_v5:
                        nn.init.normal_(mod.delta_gate_up.weight, mean=0.0, std=1e-3)
                        nn.init.zeros_(mod.delta_gate_up.bias)
                    else:
                        nn.init.zeros_(mod.delta_gate_up.weight)
                        nn.init.zeros_(mod.delta_gate_up.bias)
            if isinstance(mod, SwiGLU) and mod.use_lc_moa and mod.moa_router is not None:
                nn.init.zeros_(mod.moa_router.weight)
                with torch.no_grad():
                    mod.moa_router.bias.copy_(torch.tensor([2.3, 0.0, 0.0]))
        if self.head_shortlist is not None:
            nn.init.zeros_(self.head_shortlist.weight)
        if self.spelling_bee_gamma is not None:
            with torch.no_grad():
                self.spelling_bee_gamma.fill_(0.1)
        # A1 split: attn_gate_proj is bias-free; attn_gate_bias keeps conservative bias=1.0 init.
        for mod in self.modules():
            if isinstance(mod, GQAAttention) and mod.attn_gate_proj is not None:
                with torch.no_grad():
                    if mod.attn_gate_bias is not None:
                        nn.init.constant_(mod.attn_gate_bias, 1.0)
        if use_peri_ln:
            # Scale h_0 = emb_proj_in(tok_emb(x)) to unit RMS so Peri-LN residual additions
            # do not drown input token embeddings to -40 dB SNR (P0-1).
            nn.init.normal_(
                self.emb_proj_in.weight,
                mean=0.0,
                std=1.0 / (max(std, 1e-6) * math.sqrt(self.cfg.d_emb)),
            )
            if self.emb_proj_out_quad is not None:
                with torch.no_grad():
                    nn.init.normal_(
                        self.emb_proj_out_quad.weight[: self.cfg.d_emb],
                        mean=0.0,
                        std=1.0 / math.sqrt(self.cfg.dim),
                    )
            else:
                nn.init.normal_(
                    self.emb_proj_out.weight,
                    mean=0.0,
                    std=1.0 / math.sqrt(self.cfg.dim),
                )
        else:
            # Preserve token embedding variance through the factorized projection (std = 1/sqrt(d_emb)).
            nn.init.normal_(self.emb_proj_in.weight, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_emb))
        if self.vocab_bias is not None:
            nn.init.zeros_(self.vocab_bias)
        step_cond = getattr(self, "step_cond", None)
        if isinstance(step_cond, FourierStepConditioner):
            step_cond._zero_init_outputs()

    @staticmethod
    def _build_spelling_bee_pos_rope(
        n_bytes: int, dim: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        half = dim // 2
        inv_freq = 1.0 / (1000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
        pos = torch.arange(n_bytes, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # (L, dim // 2)
        return torch.cos(freqs), torch.sin(freqs)

    @torch.no_grad()
    def center_output_embeddings_(self, skip: Optional[torch.Tensor] = None) -> None:
        """Hard post-step Output Embedding Centering (arXiv:2601.02031) on `tok_emb.weight`.

        Computes the column mean in FP32 (FP64 for FP64 weights) to prevent BF16 drift
        over large vocabs, uses zero-alloc in-place subtraction for FP32/FP64 weights
        (avoiding full `[V, d_emb]` temporaries), bumps `_w_mut_counter`, and preserves
        weights on device-side skipped steps.
        """
        w = self.tok_emb.weight
        c_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
        delta = w.mean(dim=0, keepdim=True, dtype=c_dtype)
        skip_b: Optional[torch.Tensor] = None
        if skip is not None:
            skip_b = skip.to(device=w.device, dtype=torch.bool).reshape(())
            delta = torch.where(skip_b, torch.zeros_like(delta), delta)
        if w.dtype in (torch.float32, torch.float64):
            w.sub_(delta)
        else:
            centered = (w.float() - delta).to(dtype=w.dtype)
            if skip_b is not None:
                w.copy_(torch.where(skip_b, w, centered))
            else:
                w.copy_(centered)
        bump_weight_mutation_counter_(w)

    @torch.no_grad()
    def fold_hadasmooth_offline(self) -> None:
        """Fold fixed block-Hadamard rotation into output projection weights (0 inference FLOPs)."""
        already_folded = self._hadasmooth_folded_py or (
            isinstance(self._hadasmooth_folded, torch.Tensor)
            and bool(self._hadasmooth_folded.item())
        )
        if not self.use_hadasmooth or already_folded:
            if already_folded:
                self._hadasmooth_folded_py = True
            return
        h_blk = self._hadasmooth_blk
        m = h_blk.shape[0]
        if m > 1:
            def _fold_linear(lin: nn.Linear) -> None:
                w = lin.weight
                out_f, in_f = w.shape
                c_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
                h_t = h_blk.to(device=w.device, dtype=c_dtype)
                w_rot = torch.matmul(w.to(dtype=c_dtype).view(out_f, in_f // m, m), h_t).view(out_f, in_f)
                w.copy_(w_rot.to(dtype=w.dtype))
                bump_weight_mutation_counter_(w)

            if self.emb_proj_out_quad is not None:
                _fold_linear(self.emb_proj_out_quad)
            else:
                _fold_linear(self.emb_proj_out)
            if self.head_shortlist is not None:
                _fold_linear(self.head_shortlist)
        if isinstance(self._hadasmooth_folded, torch.Tensor):
            self._hadasmooth_folded.fill_(True)
        else:
            self._hadasmooth_folded = True
        self._hadasmooth_folded_py = True

    def set_spelling_bee_byte_table(
        self,
        byte_ids: torch.Tensor,
        byte_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Load real tokenizer UTF-8 byte table `(vocab_size, n_bytes)` + mask for Spelling Bee."""
        if not self.use_spelling_bee:
            return
        if byte_ids.ndim != 2 or byte_ids.shape[0] != self.cfg.vocab_size:
            raise ValueError(
                f"byte_ids shape {tuple(byte_ids.shape)} must be ({self.cfg.vocab_size}, n_bytes)"
            )
        if byte_ids.shape[1] < 1:
            raise ValueError(f"byte_ids must have n_bytes >= 1, got {tuple(byte_ids.shape)}")
        dev = self.spelling_bee_emb.weight.device if self.spelling_bee_emb is not None else self.tok_emb.weight.device
        b_raw = byte_ids.detach().to(device=dev)
        if byte_mask is not None:
            if byte_mask.shape != byte_ids.shape:
                raise ValueError(
                    f"byte_mask shape {tuple(byte_mask.shape)} != byte_ids shape {tuple(byte_ids.shape)}"
                )
            b_mask = byte_mask.detach().to(device=dev, dtype=torch.bool).clone()
        elif bool((b_raw < 0).any().item()):
            b_mask = (b_raw >= 0) & (b_raw < 256)
        else:
            b_mask = b_raw != 0
        b_u8 = b_raw.clamp(0, 255).to(dtype=torch.uint8).clone()
        self.register_buffer("_sb_byte_ids", b_u8, persistent=True)
        self.register_buffer("_sb_byte_mask", b_mask, persistent=True)
        if isinstance(self._sb_has_table, torch.Tensor):
            self._sb_has_table = torch.tensor(True, dtype=torch.bool, device=dev)
        else:
            self.register_buffer(
                "_sb_has_table", torch.tensor(True, dtype=torch.bool, device=dev), persistent=True
            )
        self._sb_has_table_py = True
        sb_cos, sb_sin = self._build_spelling_bee_pos_rope(
            int(b_u8.shape[1]), self.cfg.dim, device=dev
        )
        self.register_buffer("_sb_pos_cos", sb_cos, persistent=False)
        self.register_buffer("_sb_pos_sin", sb_sin, persistent=False)

    def _apply_hadasmooth(self, normed: torch.Tensor) -> torch.Tensor:
        if self.use_hadasmooth and not self._hadasmooth_folded_py:
            return apply_block_hadamard(normed, self._hadasmooth_blk)
        return normed

    def _hadasmooth_weight(self, w: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Apply fixed block-Hadamard rotation to output head weight `W @ H` in FP32/FP64.

        Keeps `normed` / `final_normed_hidden` / `exit_normed_hiddens` unrotated everywhere
        so `head_shortlist` and offline folding share identical semantics without H^2=I cancellation.
        """
        if self.use_hadasmooth and not self._hadasmooth_folded_py:
            with torch.amp.autocast(device_type=w.device.type, enabled=False):
                w_in = w if w.dtype in (torch.float32, torch.float64) else w.float()
                w_rot = apply_block_hadamard(w_in, self._hadasmooth_blk)
            return w_rot if w_rot.dtype == target_dtype else w_rot.to(dtype=target_dtype)
        return w if w.dtype == target_dtype else w.to(dtype=target_dtype)

    def _linear_hadasmooth(self, lin: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if self.use_hadasmooth and not self._hadasmooth_folded_py:
            w = lin.weight
            d_in = x.shape[-1]
            # P0-09(b): when unfolded and fewer token rows than weight rows (e.g. T=1 decode
            # on head_shortlist [8192, D]), rotate a local copy of x instead of W (exact
            # since H = H^T, keeps caller's final_normed_hidden unrotated, kills +21 MB/tok).
            if d_in > 0 and (x.numel() // d_in) < w.shape[0]:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    x_in = x if x.dtype in (torch.float32, torch.float64) else x.float()
                    x_rot = apply_block_hadamard(x_in, self._hadasmooth_blk)
                x_eff = x_rot if x_rot.dtype == x.dtype else x_rot.to(dtype=x.dtype)
                if w.dtype == x.dtype or torch.is_autocast_enabled(x.device.type):
                    return lin(x_eff)
                b = lin.bias
                if b is not None and b.dtype != x.dtype:
                    b = b.to(dtype=x.dtype)
                return F.linear(x_eff, w.to(dtype=x.dtype), b)
            w_eff = self._hadasmooth_weight(w, x.dtype)
            b = lin.bias
            if b is not None and b.dtype != x.dtype:
                b = b.to(dtype=x.dtype)
            return F.linear(x, w_eff, b)
        return lin(x)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb_proj_in(self.tok_emb(input_ids))
        if (
            self.use_spelling_bee
            and self._sb_has_table_py
            and self.spelling_bee_emb is not None
            and self.spelling_bee_norm is not None
            and self.spelling_bee_gamma is not None
        ):
            b_ids = self._sb_byte_ids[input_ids].to(dtype=torch.long)
            b_mask = self._sb_byte_mask[input_ids]
            b_emb = self.spelling_bee_emb(b_ids)
            b_emb = apply_rope(
                b_emb,
                self._sb_pos_cos.to(dtype=b_emb.dtype),
                self._sb_pos_sin.to(dtype=b_emb.dtype),
            )
            m_f = b_mask.to(dtype=torch.float32).unsqueeze(-1)
            m_sum = m_f.sum(dim=-2)
            b_mean = (b_emb.float() * m_f).sum(dim=-2).div(m_sum.clamp(min=1.0)).to(dtype=h.dtype)
            has_bytes = (m_sum > 0.0).to(dtype=h.dtype)
            h = h + self.spelling_bee_gamma.to(dtype=h.dtype) * self.spelling_bee_norm(b_mean) * has_bytes
        return h

    def project_emb(self, h: torch.Tensor) -> torch.Tensor:
        normed = self.final_norm(h)
        if self.emb_proj_out_quad is not None:
            return self._linear_hadasmooth(self.emb_proj_out_quad, normed)[..., : self.cfg.d_emb]
        return self._linear_hadasmooth(self.emb_proj_out, normed)

    def project_emb_residual(
        self, hidden: torch.Tensor, residual: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if residual is not None and getattr(self.cfg, "use_fused_ops", True):
            normed, _ = fused_add_rms_norm(
                hidden, residual, self.final_norm.effective_weight(), self.final_norm.eps
            )
            if self.emb_proj_out_quad is not None:
                return self._linear_hadasmooth(self.emb_proj_out_quad, normed)[..., : self.cfg.d_emb]
            return self._linear_hadasmooth(self.emb_proj_out, normed)
        h = hidden if residual is None else (hidden + residual)
        return self.project_emb(h)

    def project_emb_and_quad(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        *,
        post_norm_weight: Optional[torch.Tensor] = None,
        post_norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if residual is not None and getattr(self.cfg, "use_fused_ops", True):
            if post_norm_weight is not None:
                normed, _ = fused_post_norm_add_rms_norm(
                    hidden,
                    residual,
                    post_norm_weight,
                    self.final_norm.effective_weight(),
                    post_eps=post_norm_eps,
                    norm_eps=self.final_norm.eps,
                )
            else:
                normed, _ = fused_add_rms_norm(
                    hidden, residual, self.final_norm.effective_weight(), self.final_norm.eps
                )
        else:
            d_cur = hidden
            if post_norm_weight is not None:
                df = d_cur.float()
                rstd_d = torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(post_norm_eps))
                d_cur = (df * rstd_d * post_norm_weight.float()).to(dtype=d_cur.dtype)
            h = d_cur if residual is None else (d_cur + residual)
            normed = self.final_norm(h)
        if self.emb_proj_out_quad is not None:
            fused = self._linear_hadasmooth(self.emb_proj_out_quad, normed)
            h_emb, q_emb = fused.split(self.cfg.d_emb, dim=-1)
            return h_emb, q_emb
        h_emb = self._linear_hadasmooth(self.emb_proj_out, normed)
        q_emb = None
        return h_emb, q_emb

    def _project_normed_and_emb(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        *,
        post_norm_weight: Optional[torch.Tensor] = None,
        post_norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if residual is not None and getattr(self.cfg, "use_fused_ops", True):
            if post_norm_weight is not None:
                normed, _ = fused_post_norm_add_rms_norm(
                    hidden,
                    residual,
                    post_norm_weight,
                    self.final_norm.effective_weight(),
                    post_eps=post_norm_eps,
                    norm_eps=self.final_norm.eps,
                )
            else:
                normed, _ = fused_add_rms_norm(
                    hidden, residual, self.final_norm.effective_weight(), self.final_norm.eps
                )
        else:
            d_cur = hidden
            if post_norm_weight is not None:
                df = d_cur.float()
                rstd_d = torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(post_norm_eps))
                d_cur = (df * rstd_d * post_norm_weight.float()).to(dtype=d_cur.dtype)
            h = d_cur if residual is None else (d_cur + residual)
            normed = self.final_norm(h)
        if self.emb_proj_out_quad is not None:
            fused = self._linear_hadasmooth(self.emb_proj_out_quad, normed)
            h_emb, q_emb = fused.split(self.cfg.d_emb, dim=-1)
            return normed, h_emb, q_emb
        return normed, self._linear_hadasmooth(self.emb_proj_out, normed), None

    def _bounded_c_det(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Soft-bounded quad_c_det in [0, 1] via clamp.

        The raw parameter is unbounded and drifted 68x (0.05 -> 3.90) during
        Stage 1 with no weight decay on it. torch.clamp is compile-friendly,
        preserves gradients (gradient is 1.0 inside [0,1], 0.0 outside), and
        keeps checkpoint loading unchanged (the raw parameter value is stored
        as-is; only the forward read is bounded).

        Bound range [0.0, 1.0]: c_det scales the Hermite-2 correction term;
        values above 1.0 destabilize the logit distribution.
        """
        raw = self.quad_c_det if self.quad_c_det is not None else 0.05
        if not isinstance(raw, torch.Tensor):
            raw = torch.tensor(raw, dtype=out_dtype, device=self.tok_emb.weight.device)
        bounded = torch.clamp(raw, min=0.0, max=1.0)
        return bounded.to(dtype=out_dtype)

    def project_quad_c_det_(self, skip: Optional[torch.Tensor] = None) -> None:
        """Clamp the raw `quad_c_det` parameter into the open projection interval.

        Called by trainers after optimizer steps. Device-side only (no host sync).
        When `skip` is provided (0-D boolean/float tensor indicating a skipped
        non-finite step), preserves `raw` unchanged on skipped steps.
        """
        raw = self.quad_c_det
        if raw is None:
            return
        with torch.no_grad():
            clamped = torch.clamp(raw, QUAD_C_DET_PROJ_MIN, QUAD_C_DET_PROJ_MAX)
            if skip is not None:
                skip_b = skip.to(device=raw.device, dtype=torch.bool).reshape(())
                raw.copy_(torch.where(skip_b, raw, clamped))
            else:
                raw.copy_(clamped)

    def _project_logits_from_emb(
        self,
        h_emb: torch.Tensor,
        q_emb: Optional[torch.Tensor] = None,
        *,
        weight_h2: Optional[torch.Tensor] = None,
        normed_h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bias = self.vocab_bias
        if bias is not None and bias.dtype != h_emb.dtype:
            bias = bias.to(dtype=h_emb.dtype)
        w = self.tok_emb.weight
        logits = F.linear(h_emb, w, bias)
        if self.use_quad_rbf_head and q_emb is not None and self.quad_c_det is not None:
            # Signed Hermite-2 Quad-RBF: z_v += c_det * <q, w_v^2 - mean(w^2)>
            w_h2 = weight_h2 if weight_h2 is not None else self._quad_weight_h2(q_emb.dtype)
            c_det = self._bounded_c_det(logits.dtype)
            logits = logits + c_det * F.linear(q_emb, w_h2)
        if self.head_shortlist is not None and normed_h is not None:
            short_logits = self._linear_hadasmooth(self.head_shortlist, normed_h).to(dtype=logits.dtype)
            k_s = short_logits.shape[-1]
            logits = torch.cat((logits[..., :k_s] + short_logits, logits[..., k_s:]), dim=-1)
        return logits

    def _chunked_tiered_quad_ce(
        self,
        normed_h: torch.Tensor,
        h_emb: torch.Tensor,
        q_emb: Optional[torch.Tensor],
        targets: torch.Tensor,
        chunk_size: Optional[int] = None,
        z_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        if getattr(self.cfg, "ce_backend", "auto") == "triton" and not getattr(
            self, "_warned_tiered_triton_bypass", False
        ):
            self._warned_tiered_triton_bypass = True
            warnings.warn(
                "TieredQuadHead (`head_shortlist`) is not supported by fused Triton CE; "
                "using activation-checkpointed chunked CE instead.",
                RuntimeWarning,
                stacklevel=2,
            )
        cs = self.cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
        flat_n = normed_h.reshape(-1, normed_h.shape[-1])
        flat_h = h_emb.reshape(-1, h_emb.shape[-1])
        flat_q = None if q_emb is None else q_emb.reshape(-1, q_emb.shape[-1])
        flat_t = targets.reshape(-1)
        n_tok = flat_h.shape[0]
        loss_sum = torch.zeros((), dtype=torch.float32, device=flat_h.device)
        z_w = float(z_loss_weight)
        use_ckpt = torch.is_grad_enabled() and (
            flat_n.requires_grad
            or flat_h.requires_grad
            or (flat_q is not None and flat_q.requires_grad)
            or self.tok_emb.weight.requires_grad
            or (self.head_shortlist is not None and self.head_shortlist.weight.requires_grad)
        )

        def _chunk_ce_fn(
            n_c: torch.Tensor,
            h_c: torch.Tensor,
            q_c: Optional[torch.Tensor],
            t_c: torch.Tensor,
        ) -> torch.Tensor:
            logits_c = self._project_logits_from_emb(h_c, q_c, normed_h=n_c).float()
            out_c = F.cross_entropy(logits_c, t_c, ignore_index=-100, reduction="sum")
            if z_w != 0.0:
                lse = torch.logsumexp(logits_c, dim=-1)
                out_c = out_c + (z_w * (lse * lse) * (t_c != -100).float()).sum()
            return out_c

        for start in range(0, n_tok, cs):
            end = min(start + cs, n_tok)
            n_c = flat_n[start:end]
            h_c = flat_h[start:end]
            q_c = None if flat_q is None else flat_q[start:end]
            t_c = flat_t[start:end]
            if use_ckpt:
                chunk_l = checkpoint(
                    _chunk_ce_fn,
                    n_c,
                    h_c,
                    q_c,
                    t_c,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                chunk_l = _chunk_ce_fn(n_c, h_c, q_c, t_c)
            loss_sum = loss_sum + chunk_l
        valid_count = (flat_t != -100).sum().clamp(min=1).to(dtype=torch.float32)
        return loss_sum / valid_count

    def _quad_weight_h2(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Cached Hermite-2 quad weight `w^2 - mean(w^2)` (invalidated when W changes).

        Computing `W^2` for V=248,320 x D=64 in fp32 every call costs a full [V, D]
        read + square + mean-reduce + cast per exit per step; caching the result keyed
        on the weight's `_version` removes that overhead while staying correct under
        optimizer updates (in-place ops bump `_version`). Under torch.compile the cache
        is bypassed (tensor._version is not traceable) and W2 is recomputed, which
        compile then fuses into the graph.
        """
        w = self.tok_emb.weight
        # Bypass cache during training (cached tensor would retain a freed graph)
        # and under inference_mode (inference tensors cannot be reused later inside
        # a normal grad-enabled forward with frozen embeddings).
        use_cache = (
            not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not (torch.is_grad_enabled() and w.requires_grad)
        )
        if use_cache:
            # P0-7 fix: keep non-traceable data_ptr() / _version strictly inside `if use_cache:`
            # so torch.compile folds `use_cache` to False with 0 Dynamo graph breaks.
            w_ptr = int(w.data_ptr())
            w_ver = int(w._version)
            # P1-11: also key on the explicit mutation counter bumped by fused
            # AdamW / row-sparse steppers that do not move Tensor._version.
            w_mut = int(getattr(w, "_w_mut_counter", 0))
            cache = getattr(self, "_quad_w_h2_cache", None)
            if (
                cache is not None
                and len(cache) == 6
                and cache[0] == w_ptr
                and cache[1] == w_ver
                and cache[2] == w_mut
                and cache[3] == w.dtype
                and cache[4] == out_dtype
                and cache[5].device == w.device
                and not cache[5].is_inference()
            ):
                return cache[5]
            w_h2 = quad_rbf_weight_h2(w, out_dtype)
            if not w_h2.is_inference():
                self._quad_w_h2_cache = (w_ptr, w_ver, w_mut, w.dtype, out_dtype, w_h2)
            return w_h2
        return quad_rbf_weight_h2(w, out_dtype)

    def _quad_w2_mean(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Tiny [D] fp32 column-mean vector `mean_dim0(w^2)` for on-the-fly w2 in Triton CE.

        When the fused Triton CE backend supports on-the-fly w2 (rebuilding `w2` tiles
        in registers from W + this [D] vector), only this tiny tensor crosses HBM instead
        of the full [V, D] W2 matrix. Matches `triton_ce._quad_w2_mean` exactly.
        """
        w = self.tok_emb.weight
        w_f = w.float()
        return (w_f * w_f).mean(dim=0).to(dtype=torch.float32).contiguous()

    def _quad_ce_weight_h2(self, q_dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Return `weight_h2` for quad-RBF CE calls, or None when on-the-fly w2 is supported.

        Feature detection: on the current 53e277d losses.py/triton_ce.py, the Triton CE
        fwd op requires a materialized `weight_h2` tensor, so we pass the cached
        `_quad_weight_h2(...)` as before (zero behavior change, all existing tests pass).
        After merging feat/v4-opt-ce-kd (which makes `weight_h2` Optional end-to-end and
        rebuilds w2 in registers from W + the [D] mean vector), this returns None so no
        [V, D] tensor is materialized with autograd on the fused Triton CE path.

        Detection is conservative: we only return None when (a) running on CUDA with
        Triton available, (b) the CE backend resolves to the fused Triton path, and
        (c) `triton_ce` advertises on-the-fly w2 support via the module-level
        `SUPPORTS_ONFLY_W2` flag (set by the sibling branch). On 53e277d the flag is
        absent, so we always pass the materialized tensor and nothing changes.
        """
        w = self.tok_emb.weight
        ce_backend = getattr(self.cfg, "ce_backend", "auto")
        try:
            import triton_ce as _tc
            supports_onfly = bool(getattr(_tc, "SUPPORTS_ONFLY_W2", False))
            has_triton = bool(getattr(_tc, "has_triton_ce", lambda: False)())
        except ImportError:
            supports_onfly = False
            has_triton = False
        use_fused_triton = (
            supports_onfly
            and has_triton
            and w.is_cuda
            and w.shape[1] <= 256
            and ce_backend.lower() in ("auto", "triton")
        )
        if use_fused_triton:
            return None
        return self._quad_weight_h2(q_dtype)

    def _fp8_ce_enabled(self) -> bool:
        """Pass 3: read the fp8_ce flag from config (set by --fp8-ce in train.py)."""
        return bool(getattr(self.cfg, "fp8_ce", False))

    def _chunked_quad_rbf_ce(
        self,
        h_emb: torch.Tensor,
        q_emb: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: Optional[int] = None,
        z_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        """Memory-safe fused/chunked CE for Signed Hermite-2 Quad-RBF (never materializes full [N, V]).

        Dispatches to the Triton fused quad-RBF CE kernel on CUDA (streams W and W2
        once per pass, O(1) extra HBM) or to the chunked-with-recompute autograd
        function elsewhere; peak activation memory scales with ce_chunk_size * V.
        """
        cs = self.cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
        c_det = self._bounded_c_det(h_emb.dtype)
        return chunked_quad_rbf_cross_entropy(
            h_emb,
            q_emb,
            self.tok_emb.weight,
            targets,
            weight_h2=self._quad_ce_weight_h2(q_emb.dtype),
            c_det=c_det,
            chunk_size=cs,
            backend=getattr(self.cfg, "ce_backend", "auto"),
            bias=self.vocab_bias,
            fp8_ce=self._fp8_ce_enabled(),
            z_loss_weight=float(z_loss_weight),
        )

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        normed = self.final_norm(h)
        if self.emb_proj_out_quad is not None:
            fused = self._linear_hadasmooth(self.emb_proj_out_quad, normed)
            h_emb, q_emb = fused.split(self.cfg.d_emb, dim=-1)
            return self._project_logits_from_emb(h_emb, q_emb, normed_h=normed)
        return self._project_logits_from_emb(
            self._linear_hadasmooth(self.emb_proj_out, normed), normed_h=normed
        )

    def _chunked_ce_with_bias(
        self,
        h_emb: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        cs = self.cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
        flat_h = h_emb.reshape(-1, h_emb.shape[-1])
        flat_t = targets.reshape(-1)
        n_tok = flat_h.shape[0]
        loss_sum = torch.zeros((), dtype=torch.float32, device=flat_h.device)
        w = self.tok_emb.weight
        b = self.vocab_bias
        if b is not None and b.dtype != flat_h.dtype:
            b = b.to(dtype=flat_h.dtype)
        for start in range(0, n_tok, cs):
            end = min(start + cs, n_tok)
            logits_c = F.linear(flat_h[start:end], w, b).float()
            loss_sum = loss_sum + F.cross_entropy(
                logits_c, flat_t[start:end], ignore_index=-100, reduction="sum"
            )
        valid_count = (flat_t != -100).sum().clamp(min=1).to(dtype=torch.float32)
        return loss_sum / valid_count

    def compute_ce_loss(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        h_emb = self.project_emb(h)
        cs = self.cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
        return chunked_linear_cross_entropy(
            h_emb,
            self.tok_emb.weight,
            targets,
            chunk_size=cs,
            backend=getattr(self.cfg, "ce_backend", "auto"),
            bias=self.vocab_bias,
            z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
        )

    @staticmethod
    def _ce_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        z_loss_weight: float = 0.0,
    ) -> torch.Tensor:
        flat_logits = logits.reshape(-1, logits.size(-1)).float()
        flat_targets = targets.reshape(-1)
        loss_sum = F.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=-100,
            reduction="sum",
        )
        valid_mask = flat_targets != -100
        z_w = float(z_loss_weight)
        if z_w != 0.0:
            lse = torch.logsumexp(flat_logits, dim=-1)
            loss_sum = loss_sum + (z_w * (lse * lse) * valid_mask.to(dtype=loss_sum.dtype)).sum()
        valid_count = valid_mask.sum()
        return loss_sum / valid_count.clamp(min=1).to(dtype=loss_sum.dtype)

    def set_grad_checkpointing(
        self,
        enabled: bool | str,
        trigger_r: int = 4,
        from_loop: int = 3,
    ) -> None:
        trig = int(trigger_r)
        frm = int(from_loop)
        if trig < 1:
            raise ValueError(f"trigger_r must be >= 1, got {trig}")
        if frm < 0:
            raise ValueError(f"from_loop must be >= 0, got {frm}")
        if isinstance(enabled, str):
            mode = enabled.lower()
            if mode not in self.VALID_CKPT_MODES:
                raise ValueError(
                    f"Unknown grad_checkpoint_mode {enabled!r}. Expected one of {self.VALID_CKPT_MODES}."
                )
            self.grad_checkpoint_mode = mode
            self.grad_checkpoint = mode != "none"
        else:
            self.grad_checkpoint = bool(enabled)
            self.grad_checkpoint_mode = "full" if self.grad_checkpoint else "none"
        self.grad_ckpt_trigger_r = trig
        self.grad_ckpt_from_loop = frm

    def set_sdpa_backend(self, backend: str) -> None:
        self.cfg.sdpa_backend = backend
        use_triton = bool(getattr(self.cfg, "use_triton_attn", False)) or (
            backend == "triton"
        )
        for mod in self.modules():
            if isinstance(mod, GQAAttention):
                mod.sdpa_backend = backend
                # Keep the triton-attn dispatch flag in sync with the requested
                # backend (constructor derives it from sdpa_backend == "triton").
                mod.use_triton_attn = use_triton

    def set_fused_ops(self, enabled: bool) -> None:
        self.cfg.use_fused_ops = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, ConformalG2StepConditioner):
                # Keep the opt-in ConformalG2 fused flag independent of --no-fused-ops,
                # but --no-fused-ops must always disable it cleanly.
                mod.use_fused_ops = bool(
                    getattr(self.cfg, "use_fused_conformal_g2", False)
                ) and bool(enabled)
                continue
            if isinstance(
                mod,
                (
                    GQAAttention,
                    SwiGLU,
                    TransformerBlock,
                    EngramGate,
                    EngramPLESite,
                    EngramTableV4,
                    _EngramRMSNorm,
                    CausalDepthwiseConv1d,
                ),
            ):
                mod.use_fused_ops = bool(enabled)

    def _run_block_residual(
        self,
        block: TransformerBlock,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        block_idx: int = 0,
        kv_cache: Optional[LoopedKVCache] = None,
        cache_key: Optional[tuple[Any, ...]] = None,
        v_residual: Optional[torch.Tensor] = None,
        v_res_lambda: Optional[torch.Tensor] = None,
        return_v: bool = False,
        eot_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eot_bitmask: Optional[torch.Tensor] = None,
        incoming_olt: bool = False,
        defer_post_ffn_olt: bool = False,
        incoming_post_norm_weight: Optional[torch.Tensor] = None,
        incoming_post_norm_eps: float = 1e-6,
        defer_post_ffn_norm: bool = False,
        block_mask: Any = None,
        x0_unit: Optional[torch.Tensor] = None,
        delta_prev_p: Optional[torch.Tensor] = None,
        return_delta_p: bool = False,
        da_bank: Optional[Sequence[Optional[tuple[Any, ...]]]] = None,
        return_da_kv: bool = False,
        loop_idx: int = 0,
        pos_ids: Optional[torch.Tensor] = None,
        detach_loop_gates: bool = False,
        ssmax_log_n: Optional[torch.Tensor] = None,
        rope_n_rot: Optional[int] = None,
        checkpoint_lc_moa: bool = False,
        precomputed_eff_attn_w: Optional[torch.Tensor] = None,
        precomputed_eff_ffn_w: Optional[torch.Tensor] = None,
    ) -> Any:
        mode = self.grad_checkpoint_mode
        if (
            self.training
            and kv_cache is None
            and (mode == "full" or (mode == "every2" and (block_idx % 2 == 1)))
        ):
            # P2: pass x0_unit and all da_bank tensors as explicit checkpoint() positional args.
            da_meta: Optional[list[Optional[tuple[int, Optional[int]]]]] = None
            da_tensors: list[torch.Tensor] = []
            if da_bank is not None:
                da_meta = []
                for item in da_bank:
                    if item is None:
                        da_meta.append(None)
                    elif len(item) == 3:
                        da_meta.append((len(da_tensors), int(item[0])))
                        da_tensors.append(item[1])
                        da_tensors.append(item[2])
                    else:
                        da_meta.append((len(da_tensors), None))
                        da_tensors.append(item[0])
                        da_tensors.append(item[1])

            def _ckpt_fn(
                h_in: torch.Tensor,
                res_in: Optional[torch.Tensor],
                a_s: Optional[torch.Tensor],
                f_s: Optional[torch.Tensor],
                v_res: Optional[torch.Tensor],
                v_lam: Optional[torch.Tensor],
                in_post_w: Optional[torch.Tensor],
                dp_in: Optional[torch.Tensor],
                eff_a_w: Optional[torch.Tensor],
                eff_f_w: Optional[torch.Tensor],
                x0_in: Optional[torch.Tensor],
                *da_flat: torch.Tensor,
            ):
                if da_meta is not None:
                    da_rebuilt: Optional[list[Optional[tuple[Any, ...]]]] = []
                    for entry in da_meta:
                        if entry is None:
                            da_rebuilt.append(None)
                        else:
                            t_idx, slot_id = entry
                            k_t, v_t = da_flat[t_idx], da_flat[t_idx + 1]
                            if slot_id is not None:
                                da_rebuilt.append((slot_id, k_t, v_t))
                            else:
                                da_rebuilt.append((k_t, v_t))
                else:
                    da_rebuilt = None
                return block.forward_residual(
                    h_in,
                    res_in,
                    cos,
                    sin,
                    attn_scale=a_s,
                    ffn_scale=f_s,
                    checkpoint_mlp=False,
                    checkpoint_powlu=False,
                    checkpoint_lc_moa=False,
                    v_residual=v_res,
                    v_res_lambda=v_lam,
                    return_v=return_v,
                    eot_mask=eot_mask,
                    attn_mask=attn_mask,
                    valid_mask=valid_mask,
                    eot_bitmask=eot_bitmask,
                    incoming_olt=incoming_olt,
                    defer_post_ffn_olt=defer_post_ffn_olt,
                    incoming_post_norm_weight=in_post_w,
                    incoming_post_norm_eps=incoming_post_norm_eps,
                    defer_post_ffn_norm=defer_post_ffn_norm,
                    block_mask=block_mask,
                    x0_unit=x0_in,
                    delta_prev_p=dp_in,
                    return_delta_p=return_delta_p,
                    da_bank=da_rebuilt,
                    return_da_kv=return_da_kv,
                    loop_idx=loop_idx,
                    pos_ids=pos_ids,
                    detach_loop_gates=detach_loop_gates,
                    ssmax_log_n=ssmax_log_n,
                    rope_n_rot=rope_n_rot,
                    precomputed_eff_attn_w=eff_a_w,
                    precomputed_eff_ffn_w=eff_f_w,
                )

            return checkpoint(
                _ckpt_fn,
                hidden,
                residual,
                attn_scale,
                ffn_scale,
                v_residual,
                v_res_lambda,
                incoming_post_norm_weight,
                delta_prev_p,
                precomputed_eff_attn_w,
                precomputed_eff_ffn_w,
                x0_unit,
                *da_tensors,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return block.forward_residual(
            hidden,
            residual,
            cos,
            sin,
            attn_scale=attn_scale,
            ffn_scale=ffn_scale,
            checkpoint_mlp=(self.training and mode == "mlp"),
            checkpoint_powlu=(self.training and mode == "powlu"),
            checkpoint_lc_moa=bool(checkpoint_lc_moa),
            kv_cache=kv_cache,
            cache_key=cache_key,
            v_residual=v_residual,
            v_res_lambda=v_res_lambda,
            return_v=return_v,
            eot_mask=eot_mask,
            attn_mask=attn_mask,
            valid_mask=valid_mask,
            eot_bitmask=eot_bitmask,
            incoming_olt=incoming_olt,
            defer_post_ffn_olt=defer_post_ffn_olt,
            incoming_post_norm_weight=incoming_post_norm_weight,
            incoming_post_norm_eps=incoming_post_norm_eps,
            defer_post_ffn_norm=defer_post_ffn_norm,
            block_mask=block_mask,
            x0_unit=x0_unit,
            delta_prev_p=delta_prev_p,
            return_delta_p=return_delta_p,
            da_bank=da_bank,
            return_da_kv=return_da_kv,
            loop_idx=loop_idx,
            pos_ids=pos_ids,
            detach_loop_gates=detach_loop_gates,
            ssmax_log_n=ssmax_log_n,
            rope_n_rot=rope_n_rot,
            precomputed_eff_attn_w=precomputed_eff_attn_w,
            precomputed_eff_ffn_w=precomputed_eff_ffn_w,
        )


class PlainTransformer(BaseFactorizedLM):
    """Standard deep-and-thin dense transformer baseline (~50.0M params)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self._init_backbone_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,  # ignored for plain_50m; kept for uniform API
        return_logits: Optional[bool] = None,
        return_exit_hiddens: bool = False,
        return_final_hidden: bool = False,
        deep_supervision: str = "full",  # ignored for plain_50m; kept for uniform API
        aux_exit: int | torch.Tensor = -1,  # ignored for plain_50m; kept for uniform API
        past_key_values: Optional[LoopedKVCache] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        min_exit_r: Optional[int] = None,  # ignored for plain_50m; uniform API
        doc_boundary_token_ids: Optional[int | Sequence[int]] = None,
        detach_loop_gates: bool = False,  # ignored for plain_50m; uniform API
    ) -> ModelOutput:
        _, T = input_ids.shape
        cache = past_key_values
        if use_cache and cache is None:
            cache = LoopedKVCache()
        offset = cache.seq_len if cache is not None else 0
        explicit_position_ids = position_ids is not None
        sdpa_attn_mask, cur_attn_mask, pos_ids, pos_max_hint, use_static_decode = (
            _prepare_cache_masks_and_positions(input_ids, attention_mask, position_ids, cache)
        )
        flex_block_mask: Any = None
        doc_ids_cur: Optional[torch.Tensor] = None
        eot_mask_p: Optional[torch.Tensor] = None
        if bool(getattr(self.cfg, "use_eot_doc_mask", False)):
            eot_ids_p = self.cfg.resolved_eot_token_ids()
            if doc_boundary_token_ids is not None:
                if isinstance(doc_boundary_token_ids, int):
                    eot_ids_p = (int(doc_boundary_token_ids),)
                else:
                    eot_ids_p = tuple(int(x) for x in doc_boundary_token_ids)
            # P2-20 (r2): fail loudly if the flag resolved to no EOT IDs (e.g.
            # the cfg was mutated after __post_init__ validation) instead of
            # silently skipping the doc-mask path.
            if not eot_ids_p:
                raise ValueError(
                    "use_eot_doc_mask=True but resolved_eot_token_ids() is empty and no "
                    "explicit doc_boundary_token_ids were provided; set eot_token_id / "
                    "eot_token_ids or pass doc_boundary_token_ids."
                )
            eot_mask_p = build_eot_mask(input_ids, eot_ids_p)
            if eot_mask_p is not None:
                if cur_attn_mask is not None:
                    eot_mask_p = eot_mask_p & cur_attn_mask
                sdpa_attn_mask, flex_block_mask, doc_ids_cur = _resolve_eot_doc_mask(
                    input_ids, eot_mask_p, cache, sdpa_attn_mask, cur_attn_mask
                )

        h = self.embed_tokens(input_ids)
        rope_dtype = torch.float32 if bool(getattr(self.cfg, "use_fused_ops", True)) else h.dtype
        nope_set = set(getattr(self.cfg, "nope_layer_indices", ()))
        if cache is not None and cache.is_static and not use_static_decode:
            assert cache.static_capacity is not None
            self.rope.ensure_capacity(cache.static_capacity, rope_dtype, with_nope=bool(nope_set))
        if pos_ids is not None:
            cos, sin = self.rope.forward_positions(pos_ids, rope_dtype, max_pos_hint=pos_max_hint)
        else:
            cos, sin = self.rope(T, rope_dtype, offset=offset)
        cos_nope, sin_nope = self.rope.nope(T, rope_dtype) if nope_set else (None, None)

        prope_frac = float(getattr(self.cfg, "prope_fraction", 1.0))
        rope_n_rot_default = (
            max(1, int(round((self.cfg.head_dim // 2) * prope_frac)))
            if (0.0 < prope_frac < 1.0)
            else (self.cfg.head_dim // 2)
        )
        ssmax_log_n: Optional[torch.Tensor] = None
        if bool(getattr(self.cfg, "use_ssmax", False)):
            if eot_mask_p is not None and not explicit_position_ids:
                if cache is None:
                    doc_pos = _build_doc_local_pos_ids(eot_mask_p, valid_mask=cur_attn_mask)
                else:
                    assert doc_ids_cur is not None
                    doc_pos = _build_doc_local_pos_ids_from_doc_ids(
                        doc_ids_cur, cache.doc_ids, full_valid_mask=cache.attention_mask
                    )
                ssmax_log_n = torch.log(doc_pos.to(device=h.device, dtype=torch.float32) + 2.0)
            elif pos_ids is not None:
                ssmax_log_n = torch.log(pos_ids.to(device=h.device, dtype=torch.float32) + 2.0)
            elif cache is None:
                ssmax_log_n = torch.log(
                    torch.arange(T, device=h.device, dtype=torch.float32) + 2.0
                )

        if cache is not None and cache.is_static:
            cache._in_static_decode = use_static_decode
        try:
            residual: Optional[torch.Tensor] = None
            for l_idx, layer in enumerate(self.layers):
                l_cos = cos_nope if (l_idx in nope_set and cos_nope is not None) else cos
                l_sin = sin_nope if (l_idx in nope_set and sin_nope is not None) else sin
                l_n_rot = 0 if (l_idx in nope_set) else rope_n_rot_default
                ckey = ("plain", l_idx) if cache is not None else None
                h, residual = self._run_block_residual(
                    layer,
                    h,
                    residual,
                    l_cos,
                    l_sin,
                    block_idx=l_idx,
                    kv_cache=cache,
                    cache_key=ckey,
                    attn_mask=sdpa_attn_mask,
                    valid_mask=cur_attn_mask,
                    block_mask=flex_block_mask,
                    pos_ids=pos_ids,
                    ssmax_log_n=ssmax_log_n,
                    rope_n_rot=l_n_rot,
                )

            if cache is not None:
                if doc_ids_cur is not None and eot_mask_p is not None:
                    cache.append_doc_ids(doc_ids_cur, eot_mask_p)
                cache.advance(T)
        finally:
            if cache is not None and cache.is_static:
                cache._in_static_decode = False

        if return_logits is None:
            return_logits = (
                (targets is None)
                and (not return_exit_hiddens)
                and (not return_final_hidden)
            )

        if self.head_shortlist is not None:
            normed_h: Optional[torch.Tensor]
            normed_h, h_emb, q_emb = self._project_normed_and_emb(h, residual)
        else:
            normed_h = None
            h_emb, q_emb = self.project_emb_and_quad(h, residual)
        logits = (
            self._project_logits_from_emb(h_emb, q_emb, normed_h=normed_h)
            if return_logits
            else None
        )
        if targets is not None:
            if logits is not None:
                loss = self._ce_loss(
                    logits,
                    targets,
                    z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
                )
            elif self.head_shortlist is not None and normed_h is not None:
                loss = self._chunked_tiered_quad_ce(
                    normed_h,
                    h_emb,
                    q_emb,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
                )
            elif self.use_quad_rbf_head and q_emb is not None:
                loss = self._chunked_quad_rbf_ce(
                    h_emb,
                    q_emb,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
                )
            else:
                loss = chunked_linear_cross_entropy(
                    h_emb,
                    self.tok_emb.weight,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    backend=getattr(self.cfg, "ce_backend", "auto"),
                    bias=self.vocab_bias,
                    z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
                )
        else:
            loss = None
        return ModelOutput(
            logits=logits,
            loss=loss,
            final_loss=loss,
            exit_losses=[loss.detach()] if loss is not None else None,
            exit_hiddens=[h_emb] if return_exit_hiddens else None,
            # P2 (round 2): export the quad hidden for the exit too, matching
            # LoopedTransformer.forward, so quad-RBF PlainTransformer callers that
            # request exit hiddens can project logits with the q term.
            exit_quad_hiddens=([q_emb] if (return_exit_hiddens and q_emb is not None) else None),
            exit_normed_hiddens=(
                [normed_h] if (return_exit_hiddens and normed_h is not None) else None
            ),
            final_hidden=h_emb if return_final_hidden else None,
            # P1-7: export the quad hidden too (matching LoopedTransformer.forward) so
            # quad-RBF PlainTransformer callers can project logits with the q term.
            final_quad_hidden=(q_emb if return_final_hidden else None),
            final_normed_hidden=(normed_h if return_final_hidden else None),
            past_key_values=cache if use_cache else None,
        )


class LoopedTransformer(BaseFactorizedLM):
    """Prelude-Core-Coda Looped Transformer (~50.0M backbone) with optional ~100M Engram memory."""

    def __init__(
        self,
        cfg: ModelConfig,
        canon_table: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(cfg)
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg, is_core=False) for _ in range(cfg.n_prelude_layers)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg, is_core=True) for _ in range(cfg.n_core_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg, is_core=False) for _ in range(cfg.n_coda_layers)]
        )

        self.step_cond_type = getattr(cfg, "step_cond_type", "discrete")
        if self.step_cond_type == "fourier_film":
            self.step_cond: Optional[nn.Module] = FourierStepConditioner(
                cfg.dim, cfg.n_core_layers, n_freqs=32
            )
            self.loop_step_emb = None
            self.loop_attn_scales = None
            self.loop_ffn_scales = None
        elif self.step_cond_type == "conformal_g2":
            # Unified Conformal-G2 step conditioner (deletes PreludeGate & per-channel FourierFiLM!)
            self.step_cond = ConformalG2StepConditioner(
                cfg.dim,
                cfg.n_core_layers,
                decay_floor=float(getattr(cfg, "conformal_decay_floor", 0.0)),
                use_fused_ops=bool(getattr(cfg, "use_fused_conformal_g2", False)),
                stationary=bool(getattr(cfg, "conformal_g2_stationary", False)),
            )
            self.loop_step_emb = None
            self.loop_attn_scales = None
            self.loop_ffn_scales = None
        else:
            self.step_cond = None
            # Per-loop learned step embeddings and per-loop RMSNorm scales (<0.2M params)
            self.loop_step_emb = nn.Embedding(cfg.max_loops, cfg.dim)
            self.loop_attn_scales = nn.Parameter(
                torch.ones(cfg.max_loops, cfg.n_core_layers, cfg.dim)
            )
            self.loop_ffn_scales = nn.Parameter(
                torch.ones(cfg.max_loops, cfg.n_core_layers, cfg.dim)
            )

        # Optional ResFormer value residual lambdas (init 0.05 => small non-zero mixing with live step-0 grads)
        if getattr(cfg, "use_value_residual", False):
            self.v_res_lambdas: Optional[nn.Parameter] = nn.Parameter(
                torch.full((cfg.max_loops, cfg.n_core_layers), 0.05)
            )
        else:
            self.v_res_lambdas = None

        # Huginn-style gated prelude input injection (deleted under conformal_g2 -> saves ~0.66M-1.18M)
        if self.step_cond_type == "conformal_g2":
            self.prelude_gate: Optional[PreludeGate] = None
        else:
            self.prelude_gate = PreludeGate(cfg.dim, norm_eps=cfg.norm_eps, init_std=cfg.init_std)

        # Optional DeepSeek-style Engram conditional memory (v1/v2 or v4 multi-site PLE)
        self.use_engram = cfg.use_engram
        self.engram_version = int(getattr(cfg, "engram_version", 2))
        if self.use_engram:
            resolved_eot_ids = cfg.resolved_eot_token_ids()
            ple_save_gate = bool(getattr(cfg, "ple_save_gate", False))
            ple_save_gate_fp16 = bool(getattr(cfg, "ple_save_gate_fp16", False))
            if self.engram_version == 4:
                d_uni_eff = int(getattr(cfg, "engram_d_uni", 0)) or cfg.engram_d_head
                pre_proj_ple = bool(getattr(cfg, "engram_pre_proj_ple", False))
                self.engram_table: Optional[nn.Module] = EngramTableV4(
                    vocab_size=cfg.vocab_size,
                    d_uni=d_uni_eff,
                    d_head=cfg.engram_d_head,
                    primes_2gram=cfg.engram_2gram_primes,
                    primes_3gram=cfg.engram_3gram_primes,
                    dropout=cfg.engram_dropout,
                    canon_table=canon_table,
                    init_std=cfg.init_std,
                    eot_token_id=getattr(cfg, "eot_token_id", None),
                    eot_token_ids=resolved_eot_ids if resolved_eot_ids else None,
                    use_count_sketch=bool(getattr(cfg, "engram_count_sketch", True)),
                    freq_mask_tau=int(getattr(cfg, "engram_freq_mask_tau", 8)),
                    use_fused_ops=bool(getattr(cfg, "use_fused_ops", True)),
                    ema_zero_mean=bool(getattr(cfg, "engram_ema_zero_mean", False)),
                )
                decay = float(getattr(cfg, "engram_loop_depth_decay", 0.35))
                self.engram_post_prelude: Optional[nn.Module] = EngramPLESite(
                    engram_dim=self.engram_table.engram_dim,
                    dim=cfg.dim,
                    norm_eps=cfg.norm_eps,
                    init_std=cfg.init_std,
                    loop_depth_decay=0.0,
                    use_fused_ops=getattr(cfg, "use_fused_ops", True),
                    save_gate=ple_save_gate,
                    save_gate_fp16=ple_save_gate_fp16,
                    pre_proj=pre_proj_ple,
                )
                if cfg.engram_in_core:
                    self.engram_core_gate: Optional[nn.Module] = EngramPLESite(
                        engram_dim=self.engram_table.engram_dim,
                        dim=cfg.dim,
                        norm_eps=cfg.norm_eps,
                        init_std=cfg.init_std,
                        loop_depth_decay=decay,
                        use_fused_ops=getattr(cfg, "use_fused_ops", True),
                        save_gate=ple_save_gate,
                        save_gate_fp16=ple_save_gate_fp16,
                        pre_proj=pre_proj_ple,
                    )
                else:
                    self.engram_core_gate = None
                pre_coda_decay_opt = getattr(cfg, "engram_pre_coda_loop_decay", None)
                pre_coda_decay = decay if pre_coda_decay_opt is None else float(pre_coda_decay_opt)
                if bool(getattr(cfg, "engram_pre_coda_site", True)):
                    self.engram_pre_coda: Optional[nn.Module] = EngramPLESite(
                        engram_dim=self.engram_table.engram_dim,
                        dim=cfg.dim,
                        norm_eps=cfg.norm_eps,
                        init_std=cfg.init_std,
                        loop_depth_decay=pre_coda_decay,
                        use_fused_ops=getattr(cfg, "use_fused_ops", True),
                        save_gate=ple_save_gate,
                        save_gate_fp16=ple_save_gate_fp16,
                        pre_proj=pre_proj_ple,
                    )
                else:
                    self.engram_pre_coda = None
            else:
                self.engram_pre_coda = None
                use_engram_table_v2 = bool(
                    getattr(cfg, "engram_1gram", False)
                    or getattr(cfg, "engram_splitmix64", False)
                )
                if use_engram_table_v2:
                    self.engram_table = EngramTableV2(
                        vocab_size=cfg.vocab_size,
                        d_head=cfg.engram_d_head,
                        primes_2gram=cfg.engram_2gram_primes,
                        primes_3gram=cfg.engram_3gram_primes,
                        dropout=cfg.engram_dropout,
                        canon_table=canon_table,
                        init_std=cfg.init_std,
                        eot_token_id=getattr(cfg, "eot_token_id", None),
                        eot_token_ids=resolved_eot_ids if resolved_eot_ids else None,
                        use_count_sketch=bool(getattr(cfg, "engram_count_sketch", False)),
                        engram_1gram=bool(getattr(cfg, "engram_1gram", False)),
                        engram_splitmix64=bool(getattr(cfg, "engram_splitmix64", False)),
                    )
                else:
                    self.engram_table = EngramTable(
                        vocab_size=cfg.vocab_size,
                        d_head=cfg.engram_d_head,
                        primes_2gram=cfg.engram_2gram_primes,
                        primes_3gram=cfg.engram_3gram_primes,
                        dropout=cfg.engram_dropout,
                        canon_table=canon_table,
                        init_std=cfg.init_std,
                        eot_token_id=getattr(cfg, "eot_token_id", None),
                        eot_token_ids=resolved_eot_ids if resolved_eot_ids else None,
                        use_count_sketch=bool(getattr(cfg, "engram_count_sketch", False)),
                    )

                use_engram_gate_v2 = bool(
                    getattr(cfg, "engram_loop_gate_bias", False)
                    or getattr(cfg, "engram_zero_init_conv", False)
                )
                if use_engram_gate_v2:
                    self.engram_post_prelude = EngramGateV2(
                        engram_dim=self.engram_table.engram_dim,
                        dim=cfg.dim,
                        conv_kernel=cfg.engram_conv_kernel,
                        norm_eps=cfg.norm_eps,
                        init_std=cfg.init_std,
                        use_fused_ops=getattr(cfg, "use_fused_ops", True),
                        engram_loop_gate_bias=False,
                        engram_zero_init_conv=bool(getattr(cfg, "engram_zero_init_conv", False)),
                        max_loops=cfg.max_loops,
                    )
                    if cfg.engram_in_core:
                        self.engram_core_gate = EngramGateV2(
                            engram_dim=self.engram_table.engram_dim,
                            dim=cfg.dim,
                            conv_kernel=cfg.engram_conv_kernel,
                            norm_eps=cfg.norm_eps,
                            init_std=cfg.init_std,
                            use_fused_ops=getattr(cfg, "use_fused_ops", True),
                            engram_loop_gate_bias=bool(getattr(cfg, "engram_loop_gate_bias", False)),
                            engram_zero_init_conv=bool(getattr(cfg, "engram_zero_init_conv", False)),
                            max_loops=cfg.max_loops,
                        )
                    else:
                        self.engram_core_gate = None
                else:
                    self.engram_post_prelude = EngramGate(
                        engram_dim=self.engram_table.engram_dim,
                        dim=cfg.dim,
                        conv_kernel=cfg.engram_conv_kernel,
                        norm_eps=cfg.norm_eps,
                        init_std=cfg.init_std,
                        use_fused_ops=getattr(cfg, "use_fused_ops", True),
                    )
                    if cfg.engram_in_core:
                        self.engram_core_gate = EngramGate(
                            engram_dim=self.engram_table.engram_dim,
                            dim=cfg.dim,
                            conv_kernel=cfg.engram_conv_kernel,
                            norm_eps=cfg.norm_eps,
                            init_std=cfg.init_std,
                            use_fused_ops=getattr(cfg, "use_fused_ops", True),
                        )
                    else:
                        self.engram_core_gate = None
        else:
            self.engram_table = None
            self.engram_post_prelude = None
            self.engram_core_gate = None
            self.engram_pre_coda = None

        self.loop_mtp_weight = float(getattr(cfg, "loop_mtp_weight", 0.0))
        if self.loop_mtp_weight > 0.0:
            self.loop_mtp_proj: Optional[nn.Linear] = nn.Linear(cfg.dim, cfg.d_emb, bias=False)
        else:
            self.loop_mtp_proj = None

        self._init_backbone_weights()
        # Re-apply explicit PreludeGate bias (-1.0) after generic init.
        if self.prelude_gate is not None:
            nn.init.constant_(self.prelude_gate.gate_proj.bias, -1.0)

    def _chunked_exit_self_distill_kl(
        self,
        h_student: torch.Tensor,
        q_student: Optional[torch.Tensor],
        h_teacher: torch.Tensor,
        q_teacher: Optional[torch.Tensor],
        targets: torch.Tensor,
        *,
        chunk_size: int = 256,
        normed_student: Optional[torch.Tensor] = None,
        normed_teacher: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chunked stop-gradient KL(p_teacher || p_student) over target-valid tokens.

        `h_*/q_*` are embedding-space exit states (same contract as CE); the final
        exit acts as a detached teacher for the early exit.
        """
        valid = targets != -100
        if not bool(valid.any()):
            return torch.zeros((), dtype=torch.float32, device=h_student.device)
        v_flat = valid.reshape(-1)
        hs = h_student.reshape(-1, h_student.shape[-1])[v_flat]
        ht = h_teacher.reshape(-1, h_teacher.shape[-1])[v_flat].detach()
        qs = (
            q_student.reshape(-1, q_student.shape[-1])[v_flat]
            if q_student is not None
            else None
        )
        qt = (
            q_teacher.reshape(-1, q_teacher.shape[-1])[v_flat].detach()
            if q_teacher is not None
            else None
        )
        ns = (
            normed_student.reshape(-1, normed_student.shape[-1])[v_flat]
            if normed_student is not None
            else None
        )
        nt = (
            normed_teacher.reshape(-1, normed_teacher.shape[-1])[v_flat].detach()
            if normed_teacher is not None
            else None
        )
        n = hs.shape[0]
        cs = max(1, int(chunk_size))
        total = torch.zeros((), dtype=torch.float32, device=hs.device)
        count = 0
        for start in range(0, n, cs):
            end = min(start + cs, n)
            ls = self._project_logits_from_emb(
                hs[start:end],
                qs[start:end] if qs is not None else None,
                normed_h=ns[start:end] if ns is not None else None,
            ).float()
            with torch.no_grad():
                lt = self._project_logits_from_emb(
                    ht[start:end],
                    qt[start:end] if qt is not None else None,
                    normed_h=nt[start:end] if nt is not None else None,
                ).float()
            log_ps = torch.log_softmax(ls, dim=-1)
            log_pt = torch.log_softmax(lt, dim=-1)
            kl = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
            total = total + kl.sum()
            count += int(kl.numel())
        return total / float(max(1, count))

    def _get_exit_weights(self, num_loops: int) -> list[float]:
        """Return normalized per-exit supervision weights for `num_loops` exits.

        When `len(cfg.exit_weights) == num_loops` the configured weights are used
        verbatim. For a different loop count the configured profile is treated as a
        piecewise-linear function of normalized depth `u = r / (R - 1)` and sampled
        onto the target grid, so R != len(exit_weights) smooths/extends the schedule
        instead of switching to a steep geometric ramp (P1-24: r=1 weight dropped 19x
        between R=4 and R=8 under the old fallback).
        """
        if num_loops == 1:
            return [1.0]
        cfg_w = [float(w) for w in self.cfg.exit_weights]
        if len(cfg_w) == num_loops:
            raw = list(cfg_w)
        elif not cfg_w:
            raw = [1.0] * num_loops
        elif len(cfg_w) == 1:
            raw = [cfg_w[0]] * num_loops
        else:
            n_src = len(cfg_w)
            raw = []
            for r in range(num_loops):
                u = float(r) / float(num_loops - 1)
                pos = u * float(n_src - 1)
                lo = int(math.floor(pos))
                hi = min(lo + 1, n_src - 1)
                frac = pos - float(lo)
                raw.append(cfg_w[lo] * (1.0 - frac) + cfg_w[hi] * frac)
        r_min_sup = max(0, int(getattr(self.cfg, "r_min_sup", 0)))
        if r_min_sup > 0 and r_min_sup < num_loops:
            for i in range(r_min_sup):
                raw[i] = 0.0
        total = sum(raw)
        if total <= 0.0:
            raw = [0.0] * (num_loops - 1) + [1.0]
            total = 1.0
        return [w / total for w in raw]

    def _run_coda_residual(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[LoopedKVCache] = None,
        loop_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eot_bitmask: Optional[torch.Tensor] = None,
        defer_last_post_norm: bool = False,
        block_mask: Any = None,
        x0_unit: Optional[torch.Tensor] = None,
        pos_ids: Optional[torch.Tensor] = None,
        detach_loop_gates: bool = False,
        ssmax_log_n: Optional[torch.Tensor] = None,
        rope_n_rot: Optional[int] = None,
        expected_past_len: Optional[int] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        expected_len = (
            kv_cache.seq_len
            if (kv_cache is not None and expected_past_len is None)
            else (0 if expected_past_len is None else int(expected_past_len))
        )
        if (
            kv_cache is not None
            and expected_len > 0
            and not kv_cache._in_graph_capture
            and len(self.coda) > 0
        ):
            coda_len = kv_cache._kv_lens.get(("coda", loop_idx, 0), 0)
            if coda_len != expected_len:
                raise ValueError(
                    f"LoopedKVCache has seq_len={expected_len} but coda KV for loop "
                    f"r={loop_idx} has length {coda_len}; cannot switch exit mode on a warm "
                    f"cache that did not populate coda KV for loop r={loop_idx}."
                )
        h_c, res_c = hidden, residual
        use_fused = bool(getattr(self.cfg, "use_fused_ops", True))
        n_coda = len(self.coda)
        pending_post_w: Optional[torch.Tensor] = None
        pending_post_eps: float = 1e-6
        for l_idx, layer in enumerate(self.coda):
            ckey = ("coda", loop_idx, l_idx) if kv_cache is not None else None
            has_next_coda = (
                (l_idx + 1 < n_coda)
                and self.coda[l_idx + 1].use_fused_ops
                and (not (self.coda[l_idx + 1].use_x0r and x0_unit is not None))
            )
            defer_post = (
                use_fused
                and layer.use_fused_ops
                and (layer.post_ffn_norm is not None)
                and (has_next_coda or (defer_last_post_norm and l_idx + 1 == n_coda))
            )
            h_c, res_c = self._run_block_residual(
                layer,
                h_c,
                res_c,
                cos,
                sin,
                block_idx=l_idx,
                kv_cache=kv_cache,
                cache_key=ckey,
                attn_mask=attn_mask,
                valid_mask=valid_mask,
                eot_bitmask=eot_bitmask,
                incoming_post_norm_weight=pending_post_w,
                incoming_post_norm_eps=pending_post_eps,
                defer_post_ffn_norm=defer_post,
                block_mask=block_mask,
                x0_unit=x0_unit,
                pos_ids=pos_ids,
                detach_loop_gates=detach_loop_gates,
                ssmax_log_n=ssmax_log_n,
                rope_n_rot=rope_n_rot,
            )
            if defer_post:
                assert layer.post_ffn_norm is not None
                pending_post_w = layer.post_ffn_norm.effective_weight()
                pending_post_eps = layer.post_ffn_norm.eps
            else:
                pending_post_w = None
        return h_c, res_c

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        return_logits: Optional[bool] = None,
        return_exit_hiddens: bool = False,
        return_core_states: bool = False,
        return_final_hidden: bool = False,
        deep_supervision: str = "full",
        aux_exit: int | torch.Tensor = -1,
        aux_exit_weight: Optional[float] = None,
        aux_self_distill_weight: float = 0.0,
        past_key_values: Optional[LoopedKVCache] = None,
        use_cache: bool = False,
        loopcd_mode: str = "none",
        loopcd_early_loop: int | str = 1,
        loopcd_alpha: float = 0.0,
        loopcd_beta: float = 0.0,
        loopcd_mask_plausibility: bool = False,
        loopcd_stop_grad_early: Optional[bool] = None,
        margin_rank_weight: float = 0.0,
        margin_rank_margin: float = 0.05,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        min_exit_r: Optional[int] = None,
        doc_boundary_token_ids: Optional[int | Sequence[int]] = None,
        detach_loop_gates: bool = False,
        eval_exit_loops: Optional[Sequence[int]] = None,
        start_loop: int = 0,
        end_loop: Optional[int] = None,
        coda_free_final: bool = False,
    ) -> ModelOutput:
        _, T = input_ids.shape
        eval_exit_set: Optional[set[int]] = None
        eval_exit_sorted: Optional[list[int]] = None
        if eval_exit_loops is not None:
            if self.training:
                raise ValueError(
                    "eval_exit_loops is only supported in eval mode (self.training=False)"
                )
            if past_key_values is not None or use_cache:
                raise ValueError(
                    "eval_exit_loops cannot be combined with KV caching (past_key_values/use_cache)"
                )
            if loopcd_mode != "none":
                raise ValueError(
                    f"eval_exit_loops cannot be combined with loopcd_mode={loopcd_mode!r}"
                )
            if min_exit_r is not None:
                raise ValueError("eval_exit_loops cannot be combined with min_exit_r")
            raw_exits = [int(x) for x in eval_exit_loops]
            if not raw_exits:
                raise ValueError("eval_exit_loops must be non-empty")
            if any(x < 1 for x in raw_exits):
                raise ValueError(f"eval_exit_loops entries must be >= 1, got {raw_exits}")
            eval_exit_sorted = sorted(set(raw_exits))
            eval_exit_set = set(eval_exit_sorted)
            if num_loops is not None and int(num_loops) != eval_exit_sorted[-1]:
                raise ValueError(
                    f"eval_exit_loops max ({eval_exit_sorted[-1]}) must equal num_loops "
                    f"({int(num_loops)}) when both are provided"
                )
            R = eval_exit_sorted[-1]
        else:
            R = self.cfg.default_num_loops if num_loops is None else int(num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")
        eff_start_loop = int(start_loop)
        eff_end_loop = R if end_loop is None else int(end_loop)
        if eff_start_loop < 0 or eff_end_loop <= eff_start_loop or eff_end_loop > R:
            raise ValueError(
                f"Invalid loop range [start_loop={eff_start_loop}, end_loop={eff_end_loop}) "
                f"for num_loops={R}; require 0 <= start_loop < end_loop <= num_loops."
            )
        if eff_start_loop > 0 and eval_exit_set is not None:
            raise ValueError("start_loop > 0 cannot be combined with eval_exit_loops")
        if eff_start_loop > 0 and targets is not None:
            raise ValueError("start_loop > 0 is an inference/LoopSpec hook and does not accept targets")

        # A3 / Bug #4: allow KD --all-exits to skip dead early exits (e.g. r=0 when
        # exit_weights[0] == 0.0), with a strict guard rejecting nonzero-weight skips.
        if min_exit_r is not None:
            eff_min_exit_r = int(min_exit_r)
            if eff_min_exit_r < 0 or eff_min_exit_r >= R:
                raise ValueError(
                    f"min_exit_r must be in [0, {R - 1}], got {eff_min_exit_r}"
                )
            if eff_min_exit_r > 0:
                ew_guard = self._get_exit_weights(R)
                nonzero_skipped = [
                    r_i for r_i in range(eff_min_exit_r) if float(ew_guard[r_i]) > 0.0
                ]
                if nonzero_skipped:
                    raise ValueError(
                        f"min_exit_r={eff_min_exit_r} would skip exit(s) {nonzero_skipped} "
                        f"with non-zero exit_weights {[ew_guard[r_i] for r_i in nonzero_skipped]}"
                    )
        else:
            eff_min_exit_r = 0

        if loopcd_mode not in ("none", "logits", "hidden", "hidden_ortho"):
            raise ValueError(
                f"loopcd_mode must be one of 'none', 'logits', 'hidden', 'hidden_ortho', got {loopcd_mode!r}"
            )
        if loopcd_alpha < 0.0:
            raise ValueError(f"loopcd_alpha must be >= 0, got {loopcd_alpha}")
        if loopcd_beta < 0.0 or loopcd_beta > 1.0:
            raise ValueError(f"loopcd_beta must be in [0, 1], got {loopcd_beta}")
        loopcd_active = (loopcd_mode != "none") and (
            loopcd_alpha > 0.0 or (loopcd_mode == "logits" and loopcd_beta > 0.0)
        )
        if loopcd_stop_grad_early is None:
            loopcd_stop_grad_early = bool(
                getattr(self.cfg, "loopcd_stop_grad_early", True)
            )
        # Never train the early exit to be wrong: detach it for every training
        # forward (targets is not None), and default to detaching in eval too.
        loopcd_detach_early = True if targets is not None else bool(loopcd_stop_grad_early)
        if float(margin_rank_weight) < 0.0:
            raise ValueError(
                f"margin_rank_weight must be >= 0, got {margin_rank_weight}"
            )
        if isinstance(loopcd_early_loop, str):
            if loopcd_early_loop == "mid":
                # 0-based mid anchor: R // 2 (eval_probes.resolve_early_loop uses
                # 1-based R//2 + 1 for the same token).
                loopcd_early_r = R // 2
            else:
                raise ValueError(
                    "loopcd_early_loop must be an int or 'mid', got "
                    f"{loopcd_early_loop!r}"
                )
        else:
            loopcd_early_r = int(loopcd_early_loop) - 1
        if loopcd_active:
            # Clamp instead of raising: with R=2 there is no valid early loop in
            # [1, R-1]; fall back to the earliest loop (r=0) so eval/scoring with
            # loopcd_early_loop=1 never crashes. Out-of-range values are clamped
            # into [0, R-2] (for R >= 2); R=1 has no early exit so LoopCD is inert.
            if R < 2:
                loopcd_active = False
                loopcd_early_r = 0
            else:
                loopcd_early_r = min(max(loopcd_early_r, 0), R - 2)

        if loopcd_active and loopcd_mode == "logits" and targets is not None and loopcd_mask_plausibility:
            raise ValueError(
                "loopcd_mask_plausibility=True cannot be combined with targets "
                "(plausibility masking sets implausible logits to -inf, producing infinite CE loss); "
                "pass loopcd_mask_plausibility=False for scoring."
            )

        cache = past_key_values
        if use_cache and cache is None:
            cache = LoopedKVCache()
        if cache is not None:
            if cache.num_loops is None:
                cache.num_loops = R
            elif R > cache.num_loops:
                raise ValueError(
                    f"LoopedKVCache was initialized with num_loops={cache.num_loops}, "
                    f"cannot switch to num_loops={R} mid-sequence."
                )
        resume_state: Optional[dict[str, Any]] = None
        resume_seq_len_before: int = 0
        if eff_start_loop > 0:
            if cache is None or cache._loop_resume_state is None:
                raise ValueError(
                    f"start_loop={eff_start_loop} > 0 requires a LoopedKVCache containing "
                    "saved loop resume state from a prior [0, start_loop) pass."
                )
            resume_state = cache._loop_resume_state
            if (
                int(resume_state["next_loop"]) != eff_start_loop
                or int(resume_state["T"]) != T
                or int(resume_state["batch_size"]) != int(input_ids.shape[0])
                or cache.seq_len != int(resume_state["seq_len_before"]) + T
            ):
                raise ValueError(
                    f"LoopedKVCache resume state mismatch: expected next_loop={eff_start_loop}, "
                    f"B={int(input_ids.shape[0])}, T={T}, seq_len={int(resume_state['seq_len_before']) + T}; "
                    f"got next_loop={resume_state['next_loop']}, B={resume_state['batch_size']}, "
                    f"T={resume_state['T']}, cache.seq_len={cache.seq_len}."
                )
            resume_seq_len_before = int(resume_state["seq_len_before"])

        if return_logits is None:
            return_logits = (
                (targets is None)
                and (not return_exit_hiddens)
                and (not return_final_hidden)
                and (eval_exit_set is None)
            )

        use_fused = bool(getattr(self.cfg, "use_fused_ops", True))
        skip_gate_r0 = bool(getattr(self.cfg, "skip_prelude_gate_r0", False))
        coda_free_inter = (
            bool(getattr(self.cfg, "coda_free_intermediate_exits", False))
            and (eval_exit_set is None)
        )
        use_v_res = self.v_res_lambdas is not None
        use_x0r = bool(getattr(self.cfg, "use_x0r", False))
        use_deltaloop_v5 = any(b.deltaloop_v5 for b in self.core)
        use_da = bool(getattr(self.cfg, "use_depth_attention", False))
        use_proj_sph = any(b.use_proj_spheretnorm for b in self.core)
        nope_set = set(getattr(self.cfg, "nope_layer_indices", ()))
        prope_frac = float(getattr(self.cfg, "prope_fraction", 1.0))
        rope_n_rot_default = (
            max(1, int(round((self.cfg.head_dim // 2) * prope_frac)))
            if (0.0 < prope_frac < 1.0)
            else (self.cfg.head_dim // 2)
        )

        if resume_state is not None:
            assert cache is not None
            offset = resume_seq_len_before
            sdpa_attn_mask = resume_state["sdpa_attn_mask"]
            cur_attn_mask = resume_state["cur_attn_mask"]
            pos_ids = resume_state["pos_ids"]
            use_static_decode = bool(resume_state["use_static_decode"])
            flex_block_mask = resume_state["flex_block_mask"]
            eot_mask = resume_state["eot_mask"]
            eot_bitmask = resume_state["eot_bitmask"]
            doc_boundary_mask = resume_state["doc_boundary_mask"]
            doc_ids_cur = resume_state["doc_ids_cur"]
            cos = resume_state["cos"]
            sin = resume_state["sin"]
            cos_nope = resume_state["cos_nope"]
            sin_nope = resume_state["sin_nope"]
            ssmax_log_n = resume_state["ssmax_log_n"]
            h = resume_state["h"]
            residual = None
            h_prelude = resume_state["h_prelude"]
            x0_unit = resume_state["x0_unit"]
            v_0 = resume_state["v_0"]
            da_pre0 = resume_state["da_pre0"]
            core_ple_v = resume_state["core_ple_v"]
            pre_coda_ple_v = resume_state["pre_coda_ple_v"]
            core_k_n = resume_state["core_k_n"]
            core_v = resume_state["core_v"]
            p_normed = resume_state["p_normed"]
            p_logit = resume_state["p_logit"]
            if cache.is_static:
                cache._in_static_decode = use_static_decode
                if cache._pos_tensor is not None:
                    cache._pos_tensor.fill_(resume_seq_len_before)
        else:
            offset = cache.seq_len if cache is not None else 0
            explicit_position_ids = position_ids is not None
            sdpa_attn_mask, cur_attn_mask, pos_ids, pos_max_hint, use_static_decode = (
                _prepare_cache_masks_and_positions(input_ids, attention_mask, position_ids, cache)
            )
            if cache is not None and cache.is_static:
                cache._in_static_decode = use_static_decode

            eot_ids = self.cfg.resolved_eot_token_ids()
            doc_boundary_ids: tuple[int, ...] = ()
            if doc_boundary_token_ids is not None:
                if isinstance(doc_boundary_token_ids, int):
                    doc_boundary_ids = (int(doc_boundary_token_ids),)
                else:
                    doc_boundary_ids = tuple(int(x) for x in doc_boundary_token_ids)
            elif bool(getattr(self.cfg, "use_eot_doc_mask", False)):
                doc_boundary_ids = tuple(eot_ids)
            # P2-20 (r2): fail loudly when use_eot_doc_mask=True resolves to no IDs.
            if bool(getattr(self.cfg, "use_eot_doc_mask", False)) and not doc_boundary_ids:
                raise ValueError(
                    "use_eot_doc_mask=True but resolved_eot_token_ids() is empty and no "
                    "explicit doc_boundary_token_ids were provided; set eot_token_id / "
                    "eot_token_ids or pass doc_boundary_token_ids."
                )
            eot_mask = build_eot_mask(input_ids, eot_ids)
            if eot_mask is not None and cur_attn_mask is not None:
                eot_mask = eot_mask & cur_attn_mask
            doc_boundary_mask: Optional[torch.Tensor] = None
            if bool(getattr(self.cfg, "use_eot_doc_mask", False)) and doc_boundary_ids:
                doc_boundary_mask = build_eot_mask(input_ids, doc_boundary_ids)
                if doc_boundary_mask is not None and cur_attn_mask is not None:
                    doc_boundary_mask = doc_boundary_mask & cur_attn_mask
            # Hoist EOT tap bitmask once per forward and thread it down into Canon-A/C convs.
            use_canon_ac = bool(getattr(self.cfg, "use_canon_ac", False))
            eot_bitmask = (
                _get_eot_bitmask(eot_mask, 4)
                if (use_fused and use_canon_ac and eot_mask is not None and cache is None)
                else None
            )
            # P0-5 + P1-12: Opt-in EOT block-diagonal document attention mask
            # (FlexAttention on CUDA for uncached forwards, exact boolean SDPA mask
            # otherwise). Cached prefill/decode tracks per-slot doc IDs in the cache;
            # unsupported cache modes raise instead of leaking cross-doc attention.
            flex_block_mask: Any = None
            doc_ids_cur: Optional[torch.Tensor] = None
            if bool(getattr(self.cfg, "use_eot_doc_mask", False)) and doc_boundary_mask is not None:
                sdpa_attn_mask, flex_block_mask, doc_ids_cur = _resolve_eot_doc_mask(
                    input_ids, doc_boundary_mask, cache, sdpa_attn_mask, cur_attn_mask
                )

            h = self.embed_tokens(input_ids)
            if use_x0r:
                with torch.amp.autocast(device_type=h.device.type, enabled=False):
                    x0_unit: Optional[torch.Tensor] = F.rms_norm(h, (h.shape[-1],), None, 1e-6)
            else:
                x0_unit = None
            rope_dtype = torch.float32 if use_fused else h.dtype
            if cache is not None and cache.is_static and not use_static_decode:
                assert cache.static_capacity is not None
                self.rope.ensure_capacity(cache.static_capacity, rope_dtype, with_nope=bool(nope_set))
            if pos_ids is not None:
                cos, sin = self.rope.forward_positions(pos_ids, rope_dtype, max_pos_hint=pos_max_hint)
            else:
                cos, sin = self.rope(T, rope_dtype, offset=offset)
            cos_nope, sin_nope = self.rope.nope(T, rope_dtype) if nope_set else (None, None)

            ssmax_log_n: Optional[torch.Tensor] = None
            if bool(getattr(self.cfg, "use_ssmax", False)):
                if doc_boundary_mask is not None and not explicit_position_ids:
                    if cache is None:
                        doc_pos = _build_doc_local_pos_ids(
                            doc_boundary_mask, valid_mask=cur_attn_mask
                        )
                    else:
                        assert doc_ids_cur is not None
                        doc_pos = _build_doc_local_pos_ids_from_doc_ids(
                            doc_ids_cur, cache.doc_ids, full_valid_mask=cache.attention_mask
                        )
                    ssmax_log_n = torch.log(doc_pos.to(device=h.device, dtype=torch.float32) + 2.0)
                elif pos_ids is not None:
                    ssmax_log_n = torch.log(pos_ids.to(device=h.device, dtype=torch.float32) + 2.0)
                elif cache is None:
                    ssmax_log_n = torch.log(
                        torch.arange(T, device=h.device, dtype=torch.float32) + 2.0
                    )

            # Engram O(1) vectorized single-table lookup performed once per sequence, cast once.
            if self.use_engram and self.engram_table is not None:
                engram = _engram_table_forward_with_cache(
                    self.engram_table,
                    input_ids,
                    cache=cache,
                    eot_token_ids=eot_ids if eot_ids else None,
                    valid_mask=cur_attn_mask,
                ).to(dtype=h.dtype)
            else:
                engram = None

            # Prelude (chained fused residual-add + post_ffn_norm + RMSNorm)
            residual: Optional[torch.Tensor] = None
            v_0: Optional[torch.Tensor] = None
            da_pre0: Optional[tuple[torch.Tensor, torch.Tensor]] = None
            n_prelude = len(self.prelude)
            has_pp_ple = (
                self.use_engram
                and isinstance(self.engram_post_prelude, EngramPLESite)
                and self.engram_post_prelude.use_fused_ops
            )
            pre_post_w: Optional[torch.Tensor] = None
            pre_post_eps: float = 1e-6
            for l_idx, layer in enumerate(self.prelude):
                ckey = ("prelude", l_idx) if cache is not None else None
                capture_v0 = use_v_res and (l_idx == 0)
                capture_da0 = use_da and (l_idx == n_prelude - 1)
                can_defer_post = (
                    use_fused
                    and layer.use_fused_ops
                    and (layer.post_ffn_norm is not None)
                    and (
                        (l_idx + 1 < n_prelude and self.prelude[l_idx + 1].use_fused_ops and (not use_x0r))
                        or (l_idx + 1 == n_prelude and has_pp_ple)
                    )
                )
                out_pre = self._run_block_residual(
                    layer,
                    h,
                    residual,
                    cos,
                    sin,
                    block_idx=l_idx,
                    kv_cache=cache,
                    cache_key=ckey,
                    return_v=capture_v0,
                    attn_mask=sdpa_attn_mask,
                    valid_mask=cur_attn_mask,
                    incoming_post_norm_weight=pre_post_w,
                    incoming_post_norm_eps=pre_post_eps,
                    defer_post_ffn_norm=can_defer_post,
                    block_mask=flex_block_mask,
                    x0_unit=x0_unit,
                    return_da_kv=capture_da0,
                    pos_ids=pos_ids,
                    detach_loop_gates=detach_loop_gates,
                    ssmax_log_n=ssmax_log_n,
                    rope_n_rot=rope_n_rot_default,
                )
                if capture_da0:
                    h, residual, v_0_c, _, da_pre0 = out_pre
                    if capture_v0:
                        v_0 = v_0_c
                elif capture_v0:
                    h, residual, v_0 = out_pre
                else:
                    h, residual = out_pre
                if can_defer_post:
                    assert layer.post_ffn_norm is not None
                    pre_post_w = layer.post_ffn_norm.effective_weight()
                    pre_post_eps = layer.post_ffn_norm.eps
                else:
                    pre_post_w = None

            # B3: Fold all active EngramPLESite out_proj GEMMs (144->576 x 3) into ONE GEMM (144->1728).
            pp_ple_v: Optional[torch.Tensor] = None
            core_ple_v: Optional[torch.Tensor] = None
            pre_coda_ple_v: Optional[torch.Tensor] = None
            if self.use_engram and engram is not None:
                ple_sites: list[tuple[str, EngramPLESite]] = []
                if isinstance(self.engram_post_prelude, EngramPLESite):
                    ple_sites.append(("pp", self.engram_post_prelude))
                if isinstance(self.engram_core_gate, EngramPLESite):
                    ple_sites.append(("core", self.engram_core_gate))
                pre_coda_mod = getattr(self, "engram_pre_coda", None)
                if isinstance(pre_coda_mod, EngramPLESite):
                    ple_sites.append(("pre_coda", pre_coda_mod))

                can_batch_ple = (
                    len(ple_sites) >= 2
                    and all(
                        (not s.pre_proj) and type(s.out_proj) is nn.Linear and s.out_proj.bias is None
                        for _, s in ple_sites
                    )
                )
                can_share_pre_proj = (
                    len(ple_sites) >= 2
                    and all(s.pre_proj for _, s in ple_sites)
                    and all(s.inv_sqrt_e == ple_sites[0][1].inv_sqrt_e for _, s in ple_sites)
                )
                if can_batch_ple:
                    e_cast = engram if engram.dtype == h.dtype else engram.to(dtype=h.dtype)
                    w_cat = torch.cat([s.out_proj.weight for _, s in ple_sites], dim=0)
                    if w_cat.dtype != e_cast.dtype:
                        w_cat = w_cat.to(dtype=e_cast.dtype)
                    v_all = F.linear(e_cast, w_cat)
                    v_splits = v_all.split([s.dim for _, s in ple_sites], dim=-1)
                    for (tag, _), v_part in zip(ple_sites, v_splits):
                        if tag == "pp":
                            pp_ple_v = v_part
                        elif tag == "core":
                            core_ple_v = v_part
                        else:
                            pre_coda_ple_v = v_part
                elif can_share_pre_proj:
                    v_shared = ple_sites[0][1].precompute_v(engram, dtype=h.dtype)
                    for tag, _ in ple_sites:
                        if tag == "pp":
                            pp_ple_v = v_shared
                        elif tag == "core":
                            core_ple_v = v_shared
                        else:
                            pre_coda_ple_v = v_shared
                else:
                    for tag, site in ple_sites:
                        v_part = site.precompute_v(engram, dtype=h.dtype)
                        if tag == "pp":
                            pp_ple_v = v_part
                        elif tag == "core":
                            core_ple_v = v_part
                        else:
                            pre_coda_ple_v = v_part

            if self.use_engram and self.engram_post_prelude is not None:
                assert engram is not None
                if isinstance(self.engram_post_prelude, EngramPLESite):
                    assert pp_ple_v is not None
                    ple_out, h_base = self.engram_post_prelude.forward_residual(
                        h,
                        residual,
                        pp_ple_v,
                        loop_idx=None,
                        incoming_post_norm_weight=pre_post_w,
                        incoming_post_norm_eps=pre_post_eps,
                    )
                    h = h_base + ple_out
                    residual = None
                else:
                    pp_k_n, pp_v = self.engram_post_prelude.precompute_kv(engram, dtype=h.dtype)
                    pp_ckey = ("engram_post_prelude",) if cache is not None else None
                    conv_out, h_base = _engram_gate_forward_residual(
                        self.engram_post_prelude,
                        h,
                        residual,
                        pp_k_n,
                        pp_v,
                        cache=cache,
                        cache_key=pp_ckey,
                        loop_idx=None,
                        eot_mask=eot_mask,
                        valid_mask=cur_attn_mask,
                    )
                    h = h_base + conv_out
                    residual = None
            elif residual is not None:
                h = h + residual
                residual = None

            h_prelude = h
            if self.prelude_gate is not None:
                p_normed, p_logit = self.prelude_gate.precompute_prelude(h_prelude)
            else:
                p_normed, p_logit = None, None
            if (
                self.use_engram
                and self.engram_core_gate is not None
                and not isinstance(self.engram_core_gate, EngramPLESite)
            ):
                assert engram is not None
                core_k_n, core_v = self.engram_core_gate.precompute_kv(engram, dtype=h.dtype)
            else:
                core_k_n, core_v = None, None

        exit_weights = (
            self._get_exit_weights(R)
            if (targets is not None and eval_exit_set is None)
            else None
        )
        total_loss: Optional[torch.Tensor] = None
        final_loss: Optional[torch.Tensor] = None
        exit_losses: list[torch.Tensor] = []
        exit_hiddens: list[torch.Tensor] = []
        exit_quad_hiddens: list[torch.Tensor] = []
        exit_normed_hiddens: list[torch.Tensor] = []
        core_states: list[torch.Tensor] = []
        final_logits: Optional[torch.Tensor] = None
        final_hidden: Optional[torch.Tensor] = None
        final_quad_hidden: Optional[torch.Tensor] = None
        final_normed_hidden: Optional[torch.Tensor] = None
        loopcd_early_state: Optional[torch.Tensor] = None
        loopcd_early_hidden: Optional[torch.Tensor] = None
        loopcd_early_quad: Optional[torch.Tensor] = None
        loopcd_early_normed: Optional[torch.Tensor] = None
        pending_ce: list[tuple[Any, torch.Tensor, Optional[torch.Tensor], bool, Optional[torch.Tensor]]] = []
        final_logits_ce: Optional[tuple[Any, torch.Tensor]] = None
        final_normed_for_disp: Optional[torch.Tensor] = None
        mtp_loss_sum: Optional[torch.Tensor] = None
        mtp_loss_cnt = 0
        want_margin_rank = float(margin_rank_weight) > 0.0 and (eval_exit_set is None)
        margin_final_ce: Optional[torch.Tensor] = None
        margin_early_ces: list[torch.Tensor] = []

        use_tensor_aux = (
            eval_exit_set is None
            and deep_supervision == "stochastic"
            and targets is not None
            and R > 1
            and isinstance(aux_exit, torch.Tensor)
        )
        aux_hidden_selected: Optional[torch.Tensor] = None
        aux_residual_selected: Optional[torch.Tensor] = None
        # P1-3a/P1-3b: lower bound for supervised exits (v4 sets r_min_sup=1 so exit 0 is
        # never supervised); enforced model-side because train_sft samples aux_exit in
        # [0, R-2] without honoring it.
        r_min_sup = max(0, int(getattr(self.cfg, "r_min_sup", 0)))
        default_aux_exit_weight = (
            0.3 if aux_exit_weight is None else float(aux_exit_weight)
        )

        core_inject_idx = self.cfg.engram_core_layer_idx
        max_trained = (
            self.cfg.max_trained_loops
            if getattr(self.cfg, "max_trained_loops", 0) > 0
            else self.cfg.default_num_loops
        )

        # Hoist loop-invariant ConformalG2 transforms, stationary unit-norm prelude & effective weights,
        # v_res_lambdas clamp, and LoopMTP target embeddings once per forward.
        n_core_layers = len(self.core)
        is_conformal_g2 = isinstance(self.step_cond, ConformalG2StepConditioner)
        is_stationary_g2 = is_conformal_g2 and bool(self.step_cond.stationary)
        g2_stat_attn_s: Optional[torch.Tensor] = None
        g2_stat_ffn_s: Optional[torch.Tensor] = None
        g2_stat_c_vec: Optional[torch.Tensor] = None
        g2_stat_b_vec: Optional[torch.Tensor] = None
        g2_stat_rot_c: Optional[torch.Tensor] = None
        g2_stat_rot_s: Optional[torch.Tensor] = None
        g2_p_unit: Optional[torch.Tensor] = None
        hoisted_eff_attn_w_all: Optional[torch.Tensor] = None
        hoisted_eff_ffn_w_all: Optional[torch.Tensor] = None
        if is_stationary_g2:
            assert isinstance(self.step_cond, ConformalG2StepConditioner)
            (
                g2_stat_attn_s,
                g2_stat_ffn_s,
                g2_stat_c_vec,
                g2_stat_b_vec,
                g2_stat_rot_c,
                g2_stat_rot_s,
            ) = self.step_cond.precompute_stationary_params(h.dtype)
            if detach_loop_gates:
                g2_stat_attn_s = g2_stat_attn_s.detach()
                g2_stat_ffn_s = g2_stat_ffn_s.detach()
                g2_stat_c_vec = g2_stat_c_vec.detach()
                g2_stat_b_vec = g2_stat_b_vec.detach()
                g2_stat_rot_c = g2_stat_rot_c.detach()
                g2_stat_rot_s = g2_stat_rot_s.detach()
            if R > 1:
                with torch.amp.autocast(device_type=h_prelude.device.type, enabled=False):
                    g2_p_unit = F.rms_norm(h_prelude, (h_prelude.shape[-1],), None, 1e-6)
            if n_core_layers > 0:
                hoisted_eff_attn_w_all = torch.stack(
                    [
                        layer.attn_norm.effective_weight(g2_stat_attn_s[l_idx])
                        for l_idx, layer in enumerate(self.core)
                    ],
                    dim=0,
                )
                hoisted_eff_ffn_w_all = torch.stack(
                    [
                        layer.ffn_norm.effective_weight(g2_stat_ffn_s[l_idx])
                        for l_idx, layer in enumerate(self.core)
                    ],
                    dim=0,
                )
            g2_rate = g2_half_tanh_attn = g2_half_tanh_ffn = g2_sig_prelude = None
        elif is_conformal_g2:
            assert isinstance(self.step_cond, ConformalG2StepConditioner)
            g2_rate, g2_half_tanh_attn, g2_half_tanh_ffn, g2_sig_prelude = (
                self.step_cond.precompute_loop_params()
            )
        else:
            g2_rate = g2_half_tanh_attn = g2_half_tanh_ffn = g2_sig_prelude = None

        want_loop_mtp = (
            self.loop_mtp_weight > 0.0
            and self.loop_mtp_proj is not None
            and targets is not None
            and R > 1
            and T > 1
            and (eval_exit_set is None)
        )
        if want_loop_mtp:
            assert targets is not None
            mtp_eot_cs: Optional[torch.Tensor] = (
                eot_mask.to(dtype=torch.int32).cumsum(dim=1) if eot_mask is not None else None
            )
            mtp_tgt_valid_all: Optional[torch.Tensor] = targets != -100
            with torch.no_grad():
                mtp_safe_t_all = targets.clamp(0, self.cfg.vocab_size - 1)
                mtp_tgt_emb_norm_all: Optional[torch.Tensor] = F.normalize(
                    self.tok_emb(mtp_safe_t_all).float(), dim=-1
                )
        else:
            mtp_eot_cs = None
            mtp_tgt_valid_all = None
            mtp_tgt_emb_norm_all = None

        v_res_lambdas_clamped = (
            self.v_res_lambdas.clamp(0.0, 1.0) if self.v_res_lambdas is not None else None
        )
        if detach_loop_gates and v_res_lambdas_clamped is not None:
            v_res_lambdas_clamped = v_res_lambdas_clamped.detach()
        has_core_ple = (
            core_ple_v is not None
            and isinstance(self.engram_core_gate, EngramPLESite)
            and self.engram_core_gate.use_fused_ops
        )
        has_engram_at_last_core = (
            n_core_layers > 0
            and (n_core_layers - 1 == core_inject_idx)
            and (
                (core_ple_v is not None and isinstance(self.engram_core_gate, EngramPLESite))
                or (core_k_n is not None and self.engram_core_gate is not None)
            )
        )
        defer_last_core_to_rot = (
            use_fused
            and is_conformal_g2
            and n_core_layers > 0
            and self.core[-1].use_fused_ops
            and (not has_engram_at_last_core)
        )
        defer_coda_last_post = (
            use_fused
            and len(self.coda) > 0
            and self.coda[-1].use_fused_ops
            and (self.coda[-1].post_ffn_norm is not None)
        )
        ckpt_lc_moa = bool(R > 4)

        # DeltaLoop v5 per-core-layer previous-pass unit attention context carry (B1 fix).
        if resume_state is not None:
            delta_prev_p_list: list[Optional[torch.Tensor]] = list(
                resume_state["delta_prev_p_list"]
            )
            da_mid_slot: Optional[tuple[torch.Tensor, torch.Tensor]] = resume_state["da_mid_slot"]
            da_prev_exit_slot: Optional[tuple[torch.Tensor, torch.Tensor]] = resume_state[
                "da_prev_exit_slot"
            ]
        else:
            delta_prev_p_list = [None] * len(self.core)
            # 3-slot pre-RoPE Depth-Attention transient bank: {pre_0, mid_loop, prev_exit}.
            da_mid_slot = None
            da_prev_exit_slot = None
        da_mid_idx = len(self.core) // 2

        block_counter = eff_start_loop * len(self.core)
        for r in range(eff_start_loop, eff_end_loop):
            r_g2_dec: Optional[torch.Tensor] = None
            if is_stationary_g2:
                assert isinstance(self.step_cond, ConformalG2StepConditioner)
                assert g2_stat_attn_s is not None and g2_stat_ffn_s is not None
                assert g2_stat_c_vec is not None and g2_stat_b_vec is not None
                r_attn_scales = g2_stat_attn_s
                r_ffn_scales = g2_stat_ffn_s
                if r == 0:
                    h = h if residual is None else (h + residual)
                else:
                    assert g2_p_unit is not None
                    h = self.step_cond.blend_prelude_stationary(
                        h, g2_p_unit, g2_stat_c_vec, g2_stat_b_vec, r, residual=residual
                    )
                residual = None
            elif is_conformal_g2:
                assert isinstance(self.step_cond, ConformalG2StepConditioner)
                assert g2_rate is not None and g2_half_tanh_attn is not None
                assert g2_half_tanh_ffn is not None and g2_sig_prelude is not None
                r_g2_dec = self.step_cond.decay_from_rate(g2_rate, r)
                r_attn_scales, r_ffn_scales = self.step_cond.get_scales_from_dec(
                    r_g2_dec, g2_half_tanh_attn, g2_half_tanh_ffn, h.dtype
                )
                if detach_loop_gates:
                    r_g2_dec = r_g2_dec.detach()
                    r_attn_scales = r_attn_scales.detach()
                    r_ffn_scales = r_ffn_scales.detach()
                    sig_p_eff = g2_sig_prelude.detach()
                else:
                    sig_p_eff = g2_sig_prelude
                h = self.step_cond.blend_prelude_from_dec(
                    h, h_prelude, r_g2_dec, sig_p_eff, r, residual=residual
                )
                residual = None
            elif self.step_cond is not None:
                step_vec, r_attn_scales, r_ffn_scales = self.step_cond(r, h.dtype)
                if detach_loop_gates:
                    step_vec = step_vec.detach()
                    r_attn_scales = r_attn_scales.detach()
                    r_ffn_scales = r_ffn_scales.detach()
                if skip_gate_r0 and r == 0:
                    h = (h if residual is None else (h + residual)) + step_vec
                    residual = None
                else:
                    assert self.prelude_gate is not None
                    h = self.prelude_gate.forward_with_prelude(
                        h + step_vec,
                        h_prelude,
                        p_normed,
                        p_logit,
                        residual=residual,
                        use_fused_ops=use_fused,
                    )
                    residual = None
            else:
                assert self.loop_step_emb is not None
                assert self.loop_attn_scales is not None
                assert self.loop_ffn_scales is not None
                r_idx = min(r, max_trained - 1, self.cfg.max_loops - 1)
                step_vec = self.loop_step_emb.weight[r_idx].to(dtype=h.dtype)
                r_attn_scales = self.loop_attn_scales[r_idx]
                r_ffn_scales = self.loop_ffn_scales[r_idx]
                if detach_loop_gates:
                    step_vec = step_vec.detach()
                    r_attn_scales = r_attn_scales.detach()
                    r_ffn_scales = r_ffn_scales.detach()
                if skip_gate_r0 and r == 0:
                    h = (h if residual is None else (h + residual)) + step_vec
                    residual = None
                else:
                    assert self.prelude_gate is not None
                    h = self.prelude_gate.forward_with_prelude(
                        h + step_vec,
                        h_prelude,
                        p_normed,
                        p_logit,
                        residual=residual,
                        use_fused_ops=use_fused,
                    )
                    residual = None

            def _run_core_loop(
                h_loop: torch.Tensor,
                res_loop: Optional[torch.Tensor],
                r_local: int,
                attn_s_all: torch.Tensor,
                ffn_s_all: torch.Tensor,
                b_start: int,
                eff_attn_w_all: Optional[torch.Tensor],
                eff_ffn_w_all: Optional[torch.Tensor],
                da_pre0_k: Optional[torch.Tensor],
                da_pre0_v: Optional[torch.Tensor],
                da_mid_k: Optional[torch.Tensor],
                da_mid_v: Optional[torch.Tensor],
                da_prev_k: Optional[torch.Tensor],
                da_prev_v: Optional[torch.Tensor],
                *dp_prev_args: Optional[torch.Tensor],
            ) -> Any:
                hl, rl = h_loop, res_loop
                da_pre0_l: Optional[tuple[torch.Tensor, torch.Tensor]] = (
                    (da_pre0_k, da_pre0_v)
                    if (da_pre0_k is not None and da_pre0_v is not None)
                    else None
                )
                da_mid_l: Optional[tuple[torch.Tensor, torch.Tensor]] = (
                    (da_mid_k, da_mid_v)
                    if (da_mid_k is not None and da_mid_v is not None)
                    else None
                )
                da_prev_l: Optional[tuple[torch.Tensor, torch.Tensor]] = (
                    (da_prev_k, da_prev_v)
                    if (da_prev_k is not None and da_prev_v is not None)
                    else None
                )
                r_v_idx = min(r_local, max_trained - 1, self.cfg.max_loops - 1)
                pending_olt = False
                pending_post_w: Optional[torch.Tensor] = None
                pending_post_eps: float = 1e-6
                n_core = len(self.core)
                dp_next: list[Optional[torch.Tensor]] = []
                for l_idx, layer in enumerate(self.core):
                    l_cos = cos_nope if (l_idx in nope_set and cos_nope is not None) else cos
                    l_sin = sin_nope if (l_idx in nope_set and sin_nope is not None) else sin
                    l_n_rot = 0 if (l_idx in nope_set) else rope_n_rot_default
                    ckey = ("core", r_local, l_idx) if cache is not None else None
                    v_lam = (
                        v_res_lambdas_clamped[r_v_idx, l_idx]
                        if v_res_lambdas_clamped is not None
                        else None
                    )
                    has_ple_after = has_core_ple and (l_idx == core_inject_idx)
                    has_legacy_engram_after = (
                        l_idx == core_inject_idx
                        and core_k_n is not None
                        and self.engram_core_gate is not None
                        and not isinstance(self.engram_core_gate, EngramPLESite)
                    )
                    has_next_fused_block = (
                        (l_idx + 1 < n_core)
                        and self.core[l_idx + 1].use_fused_ops
                        and (not has_ple_after)
                        and (not has_legacy_engram_after)
                    )
                    is_last_deferred_rot = (l_idx + 1 == n_core) and defer_last_core_to_rot
                    can_defer_consumer = (
                        (has_next_fused_block and ((not use_x0r) or self.core[l_idx + 1].use_proj_spheretnorm))
                        or has_ple_after
                        or is_last_deferred_rot
                    )
                    defer_olt = (
                        use_fused
                        and (layer.use_olt or layer.use_proj_spheretnorm)
                        and layer.use_fused_ops
                        and can_defer_consumer
                    )
                    defer_post = (
                        use_fused
                        and layer.use_fused_ops
                        and (layer.post_ffn_norm is not None)
                        and can_defer_consumer
                    )
                    # Fixed slot IDs [0=pre0, 1=mid, 2=prev_exit] for da_bias indexing (P0-2).
                    da_bank_cur: Optional[list[Optional[tuple[torch.Tensor, torch.Tensor]]]] = (
                        [da_pre0_l, da_mid_l, da_prev_l] if use_da else None
                    )
                    want_da_cap = use_da and (l_idx == da_mid_idx or l_idx == n_core - 1)
                    dp_in = dp_prev_args[l_idx] if (use_deltaloop_v5 and l_idx < len(dp_prev_args)) else None
                    eff_a_w = eff_attn_w_all[l_idx] if eff_attn_w_all is not None else None
                    eff_f_w = eff_ffn_w_all[l_idx] if eff_ffn_w_all is not None else None
                    blk_out = self._run_block_residual(
                        layer,
                        hl,
                        rl,
                        l_cos,
                        l_sin,
                        attn_scale=attn_s_all[l_idx],
                        ffn_scale=ffn_s_all[l_idx],
                        block_idx=b_start + l_idx,
                        kv_cache=cache,
                        cache_key=ckey,
                        v_residual=v_0 if v_lam is not None else None,
                        v_res_lambda=v_lam,
                        eot_mask=eot_mask,
                        attn_mask=sdpa_attn_mask,
                        valid_mask=cur_attn_mask,
                        eot_bitmask=eot_bitmask,
                        incoming_olt=pending_olt,
                        defer_post_ffn_olt=defer_olt,
                        incoming_post_norm_weight=pending_post_w,
                        incoming_post_norm_eps=pending_post_eps,
                        defer_post_ffn_norm=defer_post,
                        block_mask=flex_block_mask,
                        x0_unit=x0_unit,
                        delta_prev_p=dp_in,
                        return_delta_p=use_deltaloop_v5,
                        da_bank=da_bank_cur,
                        return_da_kv=want_da_cap,
                        loop_idx=r_local,
                        pos_ids=pos_ids,
                        detach_loop_gates=detach_loop_gates,
                        ssmax_log_n=ssmax_log_n,
                        rope_n_rot=l_n_rot,
                        checkpoint_lc_moa=ckpt_lc_moa,
                        precomputed_eff_attn_w=eff_a_w,
                        precomputed_eff_ffn_w=eff_f_w,
                    )
                    if use_deltaloop_v5 or want_da_cap:
                        hl, rl, _, dp_cur, da_kv_cur = blk_out
                        if use_deltaloop_v5:
                            dp_next.append(dp_cur)
                        if want_da_cap and da_kv_cur is not None:
                            if l_idx == da_mid_idx:
                                da_mid_l = da_kv_cur
                            if l_idx == n_core - 1:
                                da_prev_l = da_kv_cur
                    else:
                        hl, rl = blk_out
                    if defer_post:
                        assert layer.post_ffn_norm is not None
                        next_post_w: Optional[torch.Tensor] = layer.post_ffn_norm.effective_weight()
                        next_post_eps: float = layer.post_ffn_norm.eps
                    else:
                        next_post_w = None
                        next_post_eps = 1e-6

                    if (
                        core_ple_v is not None
                        and isinstance(self.engram_core_gate, EngramPLESite)
                        and l_idx == core_inject_idx
                    ):
                        hl, rl = self.engram_core_gate.forward_residual(
                            hl,
                            rl,
                            core_ple_v,
                            loop_idx=r_local,
                            incoming_olt=defer_olt,
                            incoming_post_norm_weight=next_post_w,
                            incoming_post_norm_eps=next_post_eps,
                        )
                        pending_olt = False
                        pending_post_w = None
                    elif (
                        core_k_n is not None
                        and self.engram_core_gate is not None
                        and l_idx == core_inject_idx
                    ):
                        eg_ckey = ("engram_core_gate", r_local) if cache is not None else None
                        hl, rl = _engram_gate_forward_residual(
                            self.engram_core_gate,
                            hl,
                            rl,
                            core_k_n,
                            core_v,
                            cache=cache,
                            cache_key=eg_ckey,
                            loop_idx=r_local,
                            max_trained_loops=max_trained,
                            eot_mask=eot_mask,
                            valid_mask=cur_attn_mask,
                        )
                        pending_olt = False
                        pending_post_w = None
                    else:
                        pending_olt = defer_olt
                        pending_post_w = next_post_w
                        pending_post_eps = next_post_eps
                if use_da or use_deltaloop_v5:
                    out_mk = da_mid_l[0] if da_mid_l is not None else None
                    out_mv = da_mid_l[1] if da_mid_l is not None else None
                    out_pk = da_prev_l[0] if da_prev_l is not None else None
                    out_pv = da_prev_l[1] if da_prev_l is not None else None
                    return (hl, rl, out_mk, out_mv, out_pk, out_pv, *dp_next)
                return hl, rl

            da_pre0_k = da_pre0[0] if da_pre0 is not None else None
            da_pre0_v = da_pre0[1] if da_pre0 is not None else None
            da_mid_k = da_mid_slot[0] if da_mid_slot is not None else None
            da_mid_v = da_mid_slot[1] if da_mid_slot is not None else None
            da_prev_k = da_prev_exit_slot[0] if da_prev_exit_slot is not None else None
            da_prev_v = da_prev_exit_slot[1] if da_prev_exit_slot is not None else None

            should_ckpt_loop = (
                self.training
                and cache is None
                and (
                    self.grad_checkpoint_mode == "loop"
                    or (
                        self.grad_checkpoint_mode == "tail_loop"
                        and R > self.grad_ckpt_trigger_r
                        and r >= self.grad_ckpt_from_loop
                    )
                )
            )
            if should_ckpt_loop:
                loop_res = checkpoint(
                    _run_core_loop,
                    h,
                    residual,
                    r,
                    r_attn_scales,
                    r_ffn_scales,
                    block_counter,
                    hoisted_eff_attn_w_all,
                    hoisted_eff_ffn_w_all,
                    da_pre0_k,
                    da_pre0_v,
                    da_mid_k,
                    da_mid_v,
                    da_prev_k,
                    da_prev_v,
                    *delta_prev_p_list,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                loop_res = _run_core_loop(
                    h,
                    residual,
                    r,
                    r_attn_scales,
                    r_ffn_scales,
                    block_counter,
                    hoisted_eff_attn_w_all,
                    hoisted_eff_ffn_w_all,
                    da_pre0_k,
                    da_pre0_v,
                    da_mid_k,
                    da_mid_v,
                    da_prev_k,
                    da_prev_v,
                    *delta_prev_p_list,
                )
            if use_da or use_deltaloop_v5:
                h, residual = loop_res[0], loop_res[1]
                if use_da:
                    mk, mv, pk, pv = loop_res[2], loop_res[3], loop_res[4], loop_res[5]
                    da_mid_slot = (mk, mv) if (mk is not None and mv is not None) else None
                    da_prev_exit_slot = (pk, pv) if (pk is not None and pv is not None) else None
                if use_deltaloop_v5:
                    delta_prev_p_list = list(loop_res[6:])
            else:
                h, residual = loop_res
            block_counter += len(self.core)

            if is_conformal_g2:
                assert isinstance(self.step_cond, ConformalG2StepConditioner)
                if use_fused and residual is not None:
                    if is_stationary_g2:
                        assert g2_stat_rot_c is not None and g2_stat_rot_s is not None
                        rot_c, rot_s = g2_stat_rot_c, g2_stat_rot_s
                    else:
                        assert r_g2_dec is not None
                        rot_c, rot_s = self.step_cond.get_exit_rot_cos_sin(r_g2_dec)
                        if detach_loop_gates:
                            rot_c = rot_c.detach()
                            rot_s = rot_s.detach()
                    if defer_last_core_to_rot:
                        last_layer = self.core[-1]
                        last_pw = (
                            last_layer.post_ffn_norm.effective_weight()
                            if last_layer.post_ffn_norm is not None
                            else None
                        )
                        last_peps = (
                            last_layer.post_ffn_norm.eps
                            if last_layer.post_ffn_norm is not None
                            else 1e-6
                        )
                        h = fused_post_norm_olt_add_rot(
                            h,
                            residual,
                            rot_c,
                            rot_s,
                            post_weight=last_pw,
                            post_eps=last_peps,
                            olt_eps=1e-6,
                            use_olt=bool(last_layer.use_olt or last_layer.use_proj_spheretnorm),
                            sphere_retract=use_proj_sph,
                            norm_eps=self.cfg.norm_eps,
                        )
                    else:
                        h = fused_post_norm_olt_add_rot(
                            h,
                            residual,
                            rot_c,
                            rot_s,
                            post_weight=None,
                            olt_eps=1e-6,
                            use_olt=use_proj_sph,
                            sphere_retract=use_proj_sph,
                            norm_eps=self.cfg.norm_eps,
                        )
                elif use_proj_sph and residual is not None:
                    _, h_post = proj_spheretnorm_add_rms_norm(
                        h, residual, None, olt_eps=1e-6, norm_eps=self.cfg.norm_eps
                    )
                    if is_stationary_g2:
                        assert g2_stat_rot_c is not None and g2_stat_rot_s is not None
                        h = self.step_cond.apply_exit_rotation_from_cs(
                            h_post, g2_stat_rot_c, g2_stat_rot_s
                        )
                    else:
                        h = self.step_cond.apply_exit_rotation(
                            h_post, r, detach_params=detach_loop_gates
                        )
                else:
                    h_post = h if residual is None else (h + residual)
                    if is_stationary_g2:
                        assert g2_stat_rot_c is not None and g2_stat_rot_s is not None
                        h = self.step_cond.apply_exit_rotation_from_cs(
                            h_post, g2_stat_rot_c, g2_stat_rot_s
                        )
                    else:
                        h = self.step_cond.apply_exit_rotation(
                            h_post, r, detach_params=detach_loop_gates
                        )
                residual = None

            if return_core_states:
                core_states.append(h if residual is None else (h + residual))

            # Optional LoopMTP-Latent (arXiv:2608.03624): predict sg(tok_emb(y_{t+r+1})) at d_emb.
            # P0-6: branchless masked mean (zero .any() host syncs, zero graph breaks).
            if want_loop_mtp and r < R - 1 and T > r + 1:
                assert mtp_tgt_valid_all is not None and mtp_tgt_emb_norm_all is not None
                shift = r + 1
                h_cur_mtp = h if residual is None else (h + residual)
                valid_mtp = mtp_tgt_valid_all[:, shift:]
                if mtp_eot_cs is not None:
                    valid_mtp = valid_mtp & (mtp_eot_cs[:, :-shift] == mtp_eot_cs[:, shift:])
                tgt_emb_norm = mtp_tgt_emb_norm_all[:, shift:]
                assert self.loop_mtp_proj is not None
                pred_full = self.loop_mtp_proj(h_cur_mtp)
                pred_emb = pred_full[:, :-shift, :].float()
                cos_sim = (F.normalize(pred_emb, dim=-1) * tgt_emb_norm).sum(dim=-1)
                valid_f = valid_mtp.to(dtype=torch.float32)
                m_loss = ((1.0 - cos_sim) * valid_f).sum() / valid_f.sum().clamp(min=1.0)
                mtp_loss_sum = m_loss if mtp_loss_sum is None else (mtp_loss_sum + m_loss)
                mtp_loss_cnt += 1

            is_last = r == eff_end_loop - 1
            if loopcd_active and loopcd_mode in ("hidden", "hidden_ortho") and r == loopcd_early_r:
                loopcd_early_state = h if residual is None else (h + residual)

            if eval_exit_set is not None:
                want_loss = (targets is not None) and ((r + 1) in eval_exit_set)
                w_r = 1.0 if want_loss else None
            elif deep_supervision == "full":
                want_loss = (targets is not None) and (exit_weights is not None) and (exit_weights[r] > 0.0)
                w_r = exit_weights[r] if want_loss else None
            elif deep_supervision == "stochastic":
                if is_last and targets is not None:
                    want_loss = True
                    w_r = 1.0
                elif use_tensor_aux:
                    # Arm 6 post-loop hoist: select raw core-exit state across loops and
                    # apply engram_pre_coda ONCE after the loop (unpacking both output and residual).
                    h_state_r = h if residual is None else (h + residual)
                    if r == 0:
                        aux_hidden_selected = h_state_r
                    elif r >= r_min_sup and r < R - 1:
                        assert aux_hidden_selected is not None
                        aux_hidden_selected = torch.where(
                            aux_exit == r, h_state_r, aux_hidden_selected
                        )
                    want_loss = False
                    w_r = None
                elif (
                    targets is not None
                    and not isinstance(aux_exit, torch.Tensor)
                    and aux_exit >= r_min_sup
                    and r == aux_exit
                ):
                    want_loss = True
                    w_r = float(default_aux_exit_weight)
                else:
                    want_loss = False
                    w_r = None
            elif deep_supervision == "final_only":
                want_loss = is_last and (targets is not None)
                w_r = 1.0 if want_loss else None
            else:
                raise ValueError(f"Unknown deep_supervision mode: {deep_supervision}")

            need_loopcd_early = (
                loopcd_active
                and loopcd_mode == "logits"
                and r == loopcd_early_r
                and (return_logits or return_final_hidden or (targets is not None) or (cache is not None))
            )
            # When KV caching is active, always execute the final-loop coda (r == R - 1)
            # so coda KV states stay synchronized with prelude/core even on prefill calls
            # that pass return_logits=False.
            if eval_exit_set is not None:
                want_exit_hidden_r = (return_exit_hiddens or (targets is None)) and (
                    (r + 1) in eval_exit_set
                )
            else:
                want_exit_hidden_r = return_exit_hiddens and (r >= eff_min_exit_r)
            need_exit = (
                want_loss
                or want_exit_hidden_r
                or need_loopcd_early
                or (is_last and (return_logits or return_final_hidden or (cache is not None)))
            )
            if need_exit:
                h_for_exit, res_for_exit = h, residual
                if (
                    is_last
                    and loopcd_active
                    and loopcd_mode in ("hidden", "hidden_ortho")
                    and loopcd_early_state is not None
                ):
                    h_final_state = h if residual is None else (h + residual)
                    if loopcd_mode == "hidden_ortho":
                        h_for_exit = apply_loopcd_hidden_orthogonal(
                            h_final_state,
                            loopcd_early_state,
                            alpha=loopcd_alpha,
                            stop_grad_early=loopcd_detach_early,
                        )
                    else:
                        early_hidden_steer = (
                            loopcd_early_state.detach()
                            if loopcd_detach_early
                            else loopcd_early_state
                        )
                        h_for_exit = (
                            h_final_state.float()
                            + float(loopcd_alpha)
                            * (h_final_state.float() - early_hidden_steer.float())
                        ).to(dtype=h_final_state.dtype)
                    res_for_exit = None
                if pre_coda_ple_v is not None and isinstance(getattr(self, "engram_pre_coda", None), EngramPLESite):
                    h_for_exit, res_for_exit = self.engram_pre_coda.forward_residual(
                        h_for_exit, res_for_exit, pre_coda_ple_v, loop_idx=r
                    )
                if (coda_free_inter and not is_last) or (coda_free_final and is_last):
                    h_exit, res_exit = h_for_exit, res_for_exit
                    exit_post_w: Optional[torch.Tensor] = None
                    exit_post_eps: float = 1e-6
                else:
                    single_coda_exit = (
                        (coda_free_inter or (cache is not None and cache.r_write_cap > 0))
                        and (not (loopcd_active and loopcd_mode == "logits"))
                        and (not return_exit_hiddens)
                        and (eval_exit_set is None)
                        and (coda_free_inter or (targets is None) or (deep_supervision == "final_only"))
                    )
                    coda_cache_slot = 0 if single_coda_exit else r
                    h_exit, res_exit = self._run_coda_residual(
                        h_for_exit,
                        res_for_exit,
                        cos,
                        sin,
                        kv_cache=cache,
                        loop_idx=coda_cache_slot,
                        attn_mask=sdpa_attn_mask,
                        valid_mask=cur_attn_mask,
                        defer_last_post_norm=defer_coda_last_post,
                        block_mask=flex_block_mask,
                        x0_unit=x0_unit,
                        pos_ids=pos_ids,
                        detach_loop_gates=detach_loop_gates,
                        ssmax_log_n=ssmax_log_n,
                        rope_n_rot=rope_n_rot_default,
                        expected_past_len=(resume_seq_len_before if eff_start_loop > 0 else None),
                    )
                    if defer_coda_last_post:
                        assert self.coda[-1].post_ffn_norm is not None
                        exit_post_w = self.coda[-1].post_ffn_norm.effective_weight()
                        exit_post_eps = self.coda[-1].post_ffn_norm.eps
                    else:
                        exit_post_w = None
                        exit_post_eps = 1e-6
                need_normed_h = (
                    self.head_shortlist is not None
                    or (
                        is_last
                        and eval_exit_set is None
                        and targets is not None
                        and float(getattr(self.cfg, "dispersion_loss_weight", 0.0)) > 0.0
                    )
                )
                if (
                    want_loss
                    or want_exit_hidden_r
                    or (need_loopcd_early and (return_logits or return_final_hidden or (targets is not None)))
                    or (is_last and return_final_hidden)
                ):
                    if need_normed_h:
                        normed_r, h_emb_r, q_emb_r = self._project_normed_and_emb(
                            h_exit,
                            res_exit,
                            post_norm_weight=exit_post_w,
                            post_norm_eps=exit_post_eps,
                        )
                        if (
                            is_last
                            and targets is not None
                            and float(getattr(self.cfg, "dispersion_loss_weight", 0.0)) > 0.0
                        ):
                            final_normed_for_disp = normed_r
                    else:
                        normed_r = None
                        h_emb_r, q_emb_r = self.project_emb_and_quad(
                            h_exit,
                            res_exit,
                            post_norm_weight=exit_post_w,
                            post_norm_eps=exit_post_eps,
                        )
                    if is_last and return_final_hidden:
                        final_hidden = h_emb_r
                        final_quad_hidden = q_emb_r
                        final_normed_hidden = normed_r
                    if need_loopcd_early:
                        loopcd_early_hidden = h_emb_r
                        loopcd_early_quad = q_emb_r
                        loopcd_early_normed = normed_r
                    if want_exit_hidden_r:
                        exit_hiddens.append(h_emb_r)
                        if q_emb_r is not None:
                            exit_quad_hiddens.append(q_emb_r)
                        if normed_r is not None:
                            exit_normed_hiddens.append(normed_r)
                    if want_loss:
                        assert w_r is not None
                        use_loopcd_logits_ce = (
                            is_last
                            and loopcd_active
                            and loopcd_mode == "logits"
                            and loopcd_early_hidden is not None
                        )
                        if is_last and return_logits:
                            final_logits = self._project_logits_from_emb(
                                h_emb_r, q_emb_r, normed_h=normed_r
                            )
                            if use_loopcd_logits_ce:
                                early_logits = self._project_logits_from_emb(
                                    loopcd_early_hidden,
                                    loopcd_early_quad,
                                    normed_h=loopcd_early_normed,
                                )
                                final_logits = apply_loopcd_logits(
                                    final_logits,
                                    early_logits,
                                    alpha=loopcd_alpha,
                                    beta=loopcd_beta,
                                    for_sampling=loopcd_mask_plausibility,
                                    stop_grad_early=loopcd_detach_early,
                                )
                            final_logits_ce = (
                                w_r,
                                self._ce_loss(
                                    final_logits,
                                    targets,
                                    z_loss_weight=float(getattr(self.cfg, "z_loss_weight", 0.0)),
                                ),
                            )
                        elif use_loopcd_logits_ce:
                            h_flat = h_emb_r.reshape(-1, h_emb_r.shape[-1])
                            eh_flat = loopcd_early_hidden.reshape(-1, loopcd_early_hidden.shape[-1])
                            q_flat = q_emb_r.reshape(-1, q_emb_r.shape[-1]) if q_emb_r is not None else None
                            eq_flat = (
                                loopcd_early_quad.reshape(-1, loopcd_early_quad.shape[-1])
                                if loopcd_early_quad is not None
                                else None
                            )
                            n_flat = normed_r.reshape(-1, normed_r.shape[-1]) if normed_r is not None else None
                            en_flat = (
                                loopcd_early_normed.reshape(-1, loopcd_early_normed.shape[-1])
                                if loopcd_early_normed is not None
                                else None
                            )
                            t_flat = targets.reshape(-1)
                            V_sz = self.tok_emb.weight.shape[0]
                            valid_all = (t_flat != -100) & (t_flat >= 0) & (t_flat < V_sz)
                            denom_c = valid_all.sum().to(dtype=torch.float32).clamp(min=1.0)
                            z_w_c = float(getattr(self.cfg, "z_loss_weight", 0.0))
                            cs_c = max(1, int(getattr(self.cfg, "ce_chunk_size", 1024)))
                            loss_sum_c = torch.zeros((), dtype=torch.float32, device=h_flat.device)
                            for c0 in range(0, h_flat.shape[0], cs_c):
                                c1 = min(c0 + cs_c, h_flat.shape[0])
                                tc = t_flat[c0:c1]
                                vc = valid_all[c0:c1]
                                if not bool(vc.any()):
                                    continue
                                zf_c = self._project_logits_from_emb(
                                    h_flat[c0:c1],
                                    None if q_flat is None else q_flat[c0:c1],
                                    normed_h=None if n_flat is None else n_flat[c0:c1],
                                )
                                ze_c = self._project_logits_from_emb(
                                    eh_flat[c0:c1],
                                    None if eq_flat is None else eq_flat[c0:c1],
                                    normed_h=None if en_flat is None else en_flat[c0:c1],
                                )
                                z_guided_c = apply_loopcd_logits(
                                    zf_c,
                                    ze_c,
                                    alpha=loopcd_alpha,
                                    beta=loopcd_beta,
                                    for_sampling=False,
                                    stop_grad_early=loopcd_detach_early,
                                )
                                tc_safe = tc.masked_fill(~vc, -100)
                                loss_sum_c = loss_sum_c + F.cross_entropy(
                                    z_guided_c.float(), tc_safe, ignore_index=-100, reduction="sum"
                                )
                                if z_w_c > 0.0:
                                    lse_c = torch.logsumexp(z_guided_c.float(), dim=-1)
                                    loss_sum_c = loss_sum_c + z_w_c * (lse_c * lse_c * vc.to(torch.float32)).sum()
                            final_logits_ce = (w_r, loss_sum_c / denom_c)
                        else:
                            pending_ce.append((w_r, h_emb_r, q_emb_r, is_last, normed_r))
                    elif is_last and return_logits:
                        final_logits = self._project_logits_from_emb(
                            h_emb_r, q_emb_r, normed_h=normed_r
                        )
                        if (
                            loopcd_active
                            and loopcd_mode == "logits"
                            and loopcd_early_hidden is not None
                        ):
                            early_logits = self._project_logits_from_emb(
                                loopcd_early_hidden,
                                loopcd_early_quad,
                                normed_h=loopcd_early_normed,
                            )
                            final_logits = apply_loopcd_logits(
                                final_logits,
                                early_logits,
                                alpha=loopcd_alpha,
                                beta=loopcd_beta,
                                for_sampling=loopcd_mask_plausibility,
                                stop_grad_early=loopcd_detach_early,
                            )
                elif is_last and return_logits:
                    if need_normed_h:
                        normed_last, h_emb_last, q_emb_last = self._project_normed_and_emb(
                            h_exit,
                            res_exit,
                            post_norm_weight=exit_post_w,
                            post_norm_eps=exit_post_eps,
                        )
                    else:
                        normed_last = None
                        h_emb_last, q_emb_last = self.project_emb_and_quad(
                            h_exit,
                            res_exit,
                            post_norm_weight=exit_post_w,
                            post_norm_eps=exit_post_eps,
                        )
                    final_logits = self._project_logits_from_emb(
                        h_emb_last, q_emb_last, normed_h=normed_last
                    )
                    if (
                        loopcd_active
                        and loopcd_mode == "logits"
                        and loopcd_early_hidden is not None
                    ):
                        early_logits = self._project_logits_from_emb(
                            loopcd_early_hidden,
                            loopcd_early_quad,
                            normed_h=loopcd_early_normed,
                        )
                        final_logits = apply_loopcd_logits(
                            final_logits,
                            early_logits,
                            alpha=loopcd_alpha,
                            beta=loopcd_beta,
                            for_sampling=loopcd_mask_plausibility,
                            stop_grad_early=loopcd_detach_early,
                        )

        if cache is not None:
            if eff_start_loop == 0:
                if doc_ids_cur is not None and doc_boundary_mask is not None:
                    cache.append_doc_ids(doc_ids_cur, doc_boundary_mask)
                cache.advance(T)
            elif cache.is_static and cache._pos_tensor is not None:
                cache._pos_tensor.fill_(resume_seq_len_before + T)
            if cache.is_static:
                cache._in_static_decode = False
            # P1-17: persist prefix-reuse state when stopping before cache.num_loops so a
            # follow-up verify pass with start_loop=eff_end_loop reuses core[0..eff_end_loop-1].
            if (
                cache.num_loops is not None
                and eff_end_loop < cache.num_loops
                and not cache._in_graph_capture
            ):
                h_resume = (h if residual is None else (h + residual)).detach()
                cache._loop_resume_state = {
                    "next_loop": int(eff_end_loop),
                    "seq_len_before": int(offset if eff_start_loop == 0 else resume_seq_len_before),
                    "batch_size": int(input_ids.shape[0]),
                    "T": int(T),
                    "h": h_resume,
                    "h_prelude": h_prelude.detach(),
                    "x0_unit": None if x0_unit is None else x0_unit.detach(),
                    "v_0": None if v_0 is None else v_0.detach(),
                    "da_pre0": (
                        None
                        if da_pre0 is None
                        else (da_pre0[0].detach(), da_pre0[1].detach())
                    ),
                    "da_mid_slot": (
                        None
                        if da_mid_slot is None
                        else (da_mid_slot[0].detach(), da_mid_slot[1].detach())
                    ),
                    "da_prev_exit_slot": (
                        None
                        if da_prev_exit_slot is None
                        else (da_prev_exit_slot[0].detach(), da_prev_exit_slot[1].detach())
                    ),
                    "delta_prev_p_list": [
                        None if dp is None else dp.detach() for dp in delta_prev_p_list
                    ],
                    "core_ple_v": None if core_ple_v is None else core_ple_v.detach(),
                    "pre_coda_ple_v": None if pre_coda_ple_v is None else pre_coda_ple_v.detach(),
                    "core_k_n": None if core_k_n is None else core_k_n.detach(),
                    "core_v": None if core_v is None else core_v.detach(),
                    "p_normed": None if p_normed is None else p_normed.detach(),
                    "p_logit": None if p_logit is None else p_logit.detach(),
                    "cos": cos.detach(),
                    "sin": sin.detach(),
                    "cos_nope": None if cos_nope is None else cos_nope.detach(),
                    "sin_nope": None if sin_nope is None else sin_nope.detach(),
                    "ssmax_log_n": None if ssmax_log_n is None else ssmax_log_n.detach(),
                    "sdpa_attn_mask": None if sdpa_attn_mask is None else sdpa_attn_mask.detach(),
                    "cur_attn_mask": None if cur_attn_mask is None else cur_attn_mask.detach(),
                    "pos_ids": None if pos_ids is None else pos_ids.detach(),
                    "flex_block_mask": flex_block_mask,
                    "eot_mask": None if eot_mask is None else eot_mask.detach(),
                    "eot_bitmask": None if eot_bitmask is None else eot_bitmask.detach(),
                    "doc_boundary_mask": (
                        None if doc_boundary_mask is None else doc_boundary_mask.detach()
                    ),
                    "doc_ids_cur": None if doc_ids_cur is None else doc_ids_cur.detach(),
                    "use_static_decode": bool(use_static_decode),
                }
            else:
                cache._loop_resume_state = None

        if use_tensor_aux and aux_hidden_selected is not None:
            # Arm 6 post-loop hoist: apply engram_pre_coda ONCE after loop, unpacking
            # BOTH `(aux_hidden_selected, aux_residual_selected)` to preserve residual stream.
            aux_residual_selected = None
            if pre_coda_ple_v is not None and isinstance(
                getattr(self, "engram_pre_coda", None), EngramPLESite
            ):
                aux_hidden_selected, aux_residual_selected = self.engram_pre_coda.forward_residual(
                    aux_hidden_selected,
                    None,
                    pre_coda_ple_v,
                    loop_idx=aux_exit.clamp(0, max(0, R - 2)),
                )
            if coda_free_inter:
                h_exit_aux, res_exit_aux = aux_hidden_selected, aux_residual_selected
                aux_post_w: Optional[torch.Tensor] = None
                aux_post_eps: float = 1e-6
            else:
                h_exit_aux, res_exit_aux = self._run_coda_residual(
                    aux_hidden_selected,
                    aux_residual_selected,
                    cos,
                    sin,
                    attn_mask=sdpa_attn_mask,
                    valid_mask=cur_attn_mask,
                    defer_last_post_norm=defer_coda_last_post,
                    block_mask=flex_block_mask,
                    x0_unit=x0_unit,
                    pos_ids=pos_ids,
                    detach_loop_gates=detach_loop_gates,
                    ssmax_log_n=ssmax_log_n,
                    rope_n_rot=rope_n_rot_default,
                )
                if defer_coda_last_post:
                    assert self.coda[-1].post_ffn_norm is not None
                    aux_post_w = self.coda[-1].post_ffn_norm.effective_weight()
                    aux_post_eps = self.coda[-1].post_ffn_norm.eps
                else:
                    aux_post_w = None
                    aux_post_eps = 1e-6
            if self.head_shortlist is not None:
                normed_aux, h_emb_aux, q_emb_aux = self._project_normed_and_emb(
                    h_exit_aux,
                    res_exit_aux,
                    post_norm_weight=aux_post_w,
                    post_norm_eps=aux_post_eps,
                )
            else:
                normed_aux = None
                h_emb_aux, q_emb_aux = self.project_emb_and_quad(
                    h_exit_aux,
                    res_exit_aux,
                    post_norm_weight=aux_post_w,
                    post_norm_eps=aux_post_eps,
                )
            # P1-3b: enforce the cfg.r_min_sup lower bound on aux exits (v4: r_min_sup=1
            # so exit 0 is never supervised), matching _get_exit_weights / train.py.
            aux_valid_w = (
                ((aux_exit >= r_min_sup) & (aux_exit < R - 1)).to(dtype=torch.float32)
                * float(default_aux_exit_weight)
            )
            pending_ce.insert(0, (aux_valid_w, h_emb_aux, q_emb_aux, False, normed_aux))

        # Pair pending exits to stream the 30.3 MiB vocab weight matrix ONCE per pair.
        ce_backend = getattr(self.cfg, "ce_backend", "auto")
        z_loss_w = float(getattr(self.cfg, "z_loss_weight", 0.0))
        fp8_ce = self._fp8_ce_enabled()
        if self.head_shortlist is not None:
            for w_r, h_r, q_r, is_last_r, n_r in pending_ce:
                assert n_r is not None
                loss_r = self._chunked_tiered_quad_ce(
                    n_r, h_r, q_r, targets, chunk_size=self.cfg.ce_chunk_size, z_loss_weight=z_loss_w
                )
                total_loss = (w_r * loss_r) if total_loss is None else (total_loss + w_r * loss_r)
                exit_losses.append(loss_r.detach())
                if is_last_r:
                    final_loss = loss_r
        elif self.use_quad_rbf_head:
            # Group up to 4 exits per multi_quad_rbf_cross_entropy call so W is
            # streamed once across all active exits (e.g. E=3 in a single pass).
            ce_idx = 0
            while ce_idx < len(pending_ce):
                rem = len(pending_ce) - ce_idx
                if rem >= 2:
                    grp_size = min(rem, 4)
                    grp = pending_ce[ce_idx : ce_idx + grp_size]
                    h_stack = torch.stack([item[1] for item in grp], dim=0)
                    q_stack = torch.stack([item[2] for item in grp], dim=0)
                    losses_grp = multi_quad_rbf_cross_entropy(
                        h_stack,
                        q_stack,
                        self.tok_emb.weight,
                        targets,
                        weight_h2=self._quad_ce_weight_h2(q_stack.dtype),
                        c_det=self._bounded_c_det(q_stack.dtype),
                        chunk_size=self.cfg.ce_chunk_size,
                        ignore_index=-100,
                        backend=ce_backend,
                        bias=self.vocab_bias,
                        z_loss_weight=z_loss_w,
                        fp8_ce=fp8_ce,
                    )
                    for idx_e, (w_e, _, _, is_last_e, _) in enumerate(grp):
                        loss_e = losses_grp[idx_e].clone()
                        term = w_e * loss_e
                        total_loss = term if total_loss is None else (total_loss + term)
                        exit_losses.append(loss_e.detach())
                        if want_margin_rank:
                            if is_last_e:
                                margin_final_ce = loss_e
                            else:
                                w_ok = (
                                    float(torch.max(w_e.detach()).item()) > 0.0
                                    if isinstance(w_e, torch.Tensor)
                                    else float(w_e) > 0.0
                                )
                                if w_ok:
                                    margin_early_ces.append(loss_e)
                        if is_last_e:
                            final_loss = loss_e
                    ce_idx += grp_size
                else:
                    w_r, h_r, q_r, is_last_r, _ = pending_ce[ce_idx]
                    assert q_r is not None
                    loss_r = self._chunked_quad_rbf_ce(
                        h_r, q_r, targets, chunk_size=self.cfg.ce_chunk_size, z_loss_weight=z_loss_w
                    )
                    total_loss = (w_r * loss_r) if total_loss is None else (total_loss + w_r * loss_r)
                    exit_losses.append(loss_r.detach())
                    if want_margin_rank:
                        if is_last_r:
                            margin_final_ce = loss_r
                        else:
                            w_ok = (
                                float(torch.max(w_r.detach()).item()) > 0.0
                                if isinstance(w_r, torch.Tensor)
                                else float(w_r) > 0.0
                            )
                            if w_ok:
                                margin_early_ces.append(loss_r)
                    if is_last_r:
                        final_loss = loss_r
                    ce_idx += 1
        else:
            ce_idx = 0
            while ce_idx + 1 < len(pending_ce):
                w_a, h_a, _, is_last_a, _ = pending_ce[ce_idx]
                w_b, h_b, _, is_last_b, _ = pending_ce[ce_idx + 1]
                loss_a, loss_b = dual_linear_cross_entropy(
                    h_a,
                    h_b,
                    self.tok_emb.weight,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    backend=ce_backend,
                    bias=self.vocab_bias,
                    z_loss_weight=z_loss_w,
                )
                pair_loss = w_a * loss_a + w_b * loss_b
                total_loss = pair_loss if total_loss is None else (total_loss + pair_loss)
                exit_losses.append(loss_a.detach())
                exit_losses.append(loss_b.detach())
                if want_margin_rank:
                    if is_last_a:
                        margin_final_ce = loss_a
                    else:
                        w_a_ok = (
                            float(torch.max(w_a.detach()).item()) > 0.0
                            if isinstance(w_a, torch.Tensor)
                            else float(w_a) > 0.0
                        )
                        if w_a_ok:
                            margin_early_ces.append(loss_a)
                    if is_last_b:
                        margin_final_ce = loss_b
                    else:
                        w_b_ok = (
                            float(torch.max(w_b.detach()).item()) > 0.0
                            if isinstance(w_b, torch.Tensor)
                            else float(w_b) > 0.0
                        )
                        if w_b_ok:
                            margin_early_ces.append(loss_b)
                if is_last_a:
                    final_loss = loss_a
                if is_last_b:
                    final_loss = loss_b
                ce_idx += 2

            if ce_idx < len(pending_ce):
                w_r, h_r, _, is_last_r, _ = pending_ce[ce_idx]
                loss_r = chunked_linear_cross_entropy(
                    h_r,
                    self.tok_emb.weight,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    backend=ce_backend,
                    bias=self.vocab_bias,
                    z_loss_weight=z_loss_w,
                )
                total_loss = (w_r * loss_r) if total_loss is None else (total_loss + w_r * loss_r)
                exit_losses.append(loss_r.detach())
                if want_margin_rank:
                    if is_last_r:
                        margin_final_ce = loss_r
                    else:
                        w_r_ok = (
                            float(torch.max(w_r.detach()).item()) > 0.0
                            if isinstance(w_r, torch.Tensor)
                            else float(w_r) > 0.0
                        )
                        if w_r_ok:
                            margin_early_ces.append(loss_r)
                if is_last_r:
                    final_loss = loss_r

        if final_logits_ce is not None:
            w_f, loss_f = final_logits_ce
            total_loss = (w_f * loss_f) if total_loss is None else (total_loss + w_f * loss_f)
            exit_losses.append(loss_f.detach())
            final_loss = loss_f
            if want_margin_rank:
                margin_final_ce = loss_f

        self_distill_loss_t: Optional[torch.Tensor] = None
        if (
            eval_exit_set is None
            and float(aux_self_distill_weight) > 0.0
            and targets is not None
            and len(pending_ce) >= 2
            and final_logits_ce is None
        ):
            # Stop-grad self-distillation KL(p_final.detach() || p_early) over valid
            # target positions, using the same chunked vocab projection as CE.
            final_entries = [e for e in pending_ce if bool(e[3]) and e[2] is not None]
            early_entries = []
            for e in pending_ce:
                if bool(e[3]) or e[2] is None:
                    continue
                w_e = e[0]
                if isinstance(w_e, torch.Tensor):
                    # tensor aux weight carries the r_min_sup validity mask
                    if float(torch.max(w_e.detach()).item()) <= 0.0:
                        continue
                elif float(w_e) <= 0.0:
                    continue
                early_entries.append(e)
            if final_entries and early_entries:
                ft_h, ft_q, ft_n = final_entries[-1][1], final_entries[-1][2], final_entries[-1][4]
                kl_terms = []
                for _w_e, eh, eq, _is_last, en in early_entries:
                    kl_terms.append(
                        self._chunked_exit_self_distill_kl(
                            eh,
                            eq,
                            ft_h,
                            ft_q,
                            targets,
                            chunk_size=min(max(1, int(self.cfg.ce_chunk_size)), 256),
                            normed_student=en,
                            normed_teacher=ft_n,
                        )
                    )
                kl_mean = kl_terms[0] if len(kl_terms) == 1 else torch.stack(kl_terms).mean()
                self_distill_loss_t = kl_mean * float(aux_self_distill_weight)
                total_loss = (
                    self_distill_loss_t
                    if total_loss is None
                    else (total_loss + self_distill_loss_t)
                )

        margin_rank_loss_t: Optional[torch.Tensor] = None
        if (
            want_margin_rank
            and targets is not None
            and margin_final_ce is not None
            and margin_early_ces
        ):
            # Detached monotonic margin-rank: relu(m + ce_R - stop_grad(ce_r)).
            terms = [
                F.relu(float(margin_rank_margin) + margin_final_ce - ce.detach())
                for ce in margin_early_ces
            ]
            mr_mean = terms[0] if len(terms) == 1 else torch.stack(terms).mean()
            margin_rank_loss_t = mr_mean * float(margin_rank_weight)
            total_loss = (
                margin_rank_loss_t
                if total_loss is None
                else (total_loss + margin_rank_loss_t)
            )

        # Sampled RBF Dispersion Loss (IsoLM arXiv:2612.17062, |S| <= 2048 tokens).
        # P0-6 + B-8: static-K fixed strided slice (offset=0) when divisible else uniform
        # stride index_select; keep FP32 Gram (zero host syncs, zero Dynamo graph breaks).
        disp_w = float(getattr(self.cfg, "dispersion_loss_weight", 0.0))
        if (
            eval_exit_set is None
            and disp_w > 0.0
            and targets is not None
            and final_normed_for_disp is not None
            and total_loss is not None
        ):
            flat_h = final_normed_for_disp.reshape(-1, final_normed_for_disp.shape[-1])
            flat_valid = targets.reshape(-1) != -100
            n_tot = int(flat_h.shape[0])
            if n_tot > 1:
                k_sub = min(n_tot, 2048)
                if n_tot > k_sub:
                    if n_tot % k_sub == 0:
                        stride = n_tot // k_sub
                        sel = flat_h[::stride]
                        sel_v = flat_valid[::stride]
                    else:
                        idx_sub = (
                            torch.arange(k_sub, device=flat_h.device, dtype=torch.long) * n_tot
                        ) // k_sub
                        sel = flat_h.index_select(0, idx_sub)
                        sel_v = flat_valid.index_select(0, idx_sub)
                else:
                    sel = flat_h
                    sel_v = flat_valid
                with torch.amp.autocast(device_type=flat_h.device.type, enabled=False):
                    u = F.normalize(sel.float(), dim=-1)
                    d2 = (2.0 - 2.0 * torch.matmul(u, u.T)).clamp(min=0.0)
                v_f = sel_v.to(dtype=torch.float32)
                eye = torch.eye(k_sub, dtype=torch.bool, device=u.device)
                pair_mask = (v_f[:, None] * v_f[None, :]).masked_fill(eye, 0.0)
                pair_cnt = pair_mask.sum()
                has_pairs = (pair_cnt > 0.0).to(dtype=torch.float32)
                kern_sum = (torch.exp(-d2 / 0.5) * pair_mask).sum()
                disp_loss = torch.log(kern_sum / pair_cnt.clamp(min=1.0) + 1e-8) * has_pairs
                total_loss = total_loss + disp_w * disp_loss

        if mtp_loss_sum is not None and mtp_loss_cnt > 0 and total_loss is not None:
            total_loss = total_loss + self.loop_mtp_weight * (mtp_loss_sum / float(mtp_loss_cnt))

        want_exit_out = return_exit_hiddens or (eval_exit_set is not None and len(exit_hiddens) > 0)
        return ModelOutput(
            logits=final_logits,
            loss=total_loss,
            final_loss=final_loss,
            exit_losses=exit_losses if targets is not None else None,
            exit_hiddens=exit_hiddens if want_exit_out else None,
            exit_quad_hiddens=(
                exit_quad_hiddens
                if (want_exit_out and len(exit_quad_hiddens) == len(exit_hiddens))
                else None
            ),
            exit_normed_hiddens=(
                exit_normed_hiddens
                if (want_exit_out and len(exit_normed_hiddens) == len(exit_hiddens))
                else None
            ),
            core_states=core_states if return_core_states else None,
            final_hidden=final_hidden,
            final_quad_hidden=final_quad_hidden,
            final_normed_hidden=final_normed_hidden,
            loopcd_early_hidden=(
                loopcd_early_hidden
                if (loopcd_active and loopcd_mode == "logits" and return_final_hidden)
                else None
            ),
            loopcd_early_quad=(
                loopcd_early_quad
                if (loopcd_active and loopcd_mode == "logits" and return_final_hidden)
                else None
            ),
            loopcd_early_normed=(
                loopcd_early_normed
                if (loopcd_active and loopcd_mode == "logits" and return_final_hidden)
                else None
            ),
            self_distill_loss=self_distill_loss_t,
            margin_rank_loss=margin_rank_loss_t,
            past_key_values=cache if use_cache else None,
        )


def convert_state_dict_to_fused(
    state_dict: dict[str, torch.Tensor],
    n_heads: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Convert legacy unfused or Pass-2B `qkv_gate_proj` state_dict to the canonical A1 fused format.

    Canonical A1 format:
      - `*.attn.qkv_proj.weight` (64-aligned Q+K+V, bias-free)
      - `*.attn.attn_gate_proj.weight` + `*.attn.attn_gate_bias` (separate BF16 gate)
      - `*.ffn.gate_up_proj.weight`, `emb_proj_out_quad.weight`, single-table `engram_table.table.weight`.

    `n_heads` (P2-39) lets pure Pass-2B checkpoints -- which carry only the fused
    `qkv_gate_proj` weight+bias and no `attn_gate_bias` to infer the gate row
    count from -- still be split into `qkv_proj` + `attn_gate_proj` +
    `attn_gate_bias`.

    Returns a new dict without mutating the input. Already-canonical dicts are returned unchanged.
    """
    out = dict(state_dict)

    # Pass A: legacy q/k/v_proj -> qkv_proj.
    for k in list(out.keys()):
        if k.endswith(".attn.q_proj.weight"):
            prefix = k[: -len("q_proj.weight")]
            kk = prefix + "k_proj.weight"
            vk = prefix + "v_proj.weight"
            qkv_k = prefix + "qkv_proj.weight"
            if qkv_k not in out and kk in out and vk in out:
                out[qkv_k] = torch.cat((out.pop(k), out.pop(kk), out.pop(vk)), dim=0)

    # Pass B: fuse ffn gate+up, emb_proj_out+quad, map legacy attn gate_proj -> attn_gate_proj+attn_gate_bias,
    # and split legacy Pass-2B qkv_gate_proj when n_heads can be inferred from attn_gate_bias.
    for k in list(out.keys()):
        if k.endswith(".ffn.gate_proj.weight"):
            prefix = k[: -len("gate_proj.weight")]
            uk = prefix + "up_proj.weight"
            gu_k = prefix + "gate_up_proj.weight"
            if gu_k not in out and uk in out:
                out[gu_k] = torch.cat((out.pop(k), out.pop(uk)), dim=0)
        elif k.endswith("emb_proj_out.weight"):
            # Pass 2B: fuse legacy emb_proj_out + emb_proj_quad -> emb_proj_out_quad.
            quad_k = k[: -len("emb_proj_out.weight")] + "emb_proj_quad.weight"
            fused_k = k[: -len("emb_proj_out.weight")] + "emb_proj_out_quad.weight"
            if fused_k not in out and quad_k in out:
                w_out, w_quad = out[quad_k], out[k]
                if w_out.ndim == 2 and w_quad.ndim == 2 and w_out.shape == w_quad.shape:
                    out[fused_k] = torch.cat((out.pop(k), out.pop(quad_k)), dim=0)
        elif k.endswith(".attn.gate_proj.weight"):
            # A1 canonical layout: separate attn_gate_proj.weight + attn_gate_bias.
            prefix = k[: -len("gate_proj.weight")]
            ag_w = prefix + "attn_gate_proj.weight"
            gb_k = prefix + "gate_proj.bias"
            ab_k = prefix + "attn_gate_bias"
            if ag_w not in out:
                out[ag_w] = out.pop(k)
            if gb_k in out and ab_k not in out:
                out[ab_k] = out.pop(gb_k)
        elif k.endswith(".attn.qkv_gate_proj.weight"):
            # Split legacy Pass-2B qkv_gate_proj -> A1 qkv_proj + attn_gate_proj when n_heads is known.
            prefix = k[: -len("qkv_gate_proj.weight")]
            ab_k = prefix + "attn_gate_bias"
            old_b_k = prefix + "qkv_gate_proj.bias"
            w_fused = out[k]
            n_heads_inferred: Optional[int] = None
            if ab_k in out and out[ab_k].ndim == 1:
                n_heads_inferred = int(out[ab_k].shape[0])
            elif n_heads is not None:
                # P2-39: pure Pass-2B fused weight+bias checkpoints have no
                # attn_gate_bias to infer the gate rows from; use the explicit
                # n_heads so the (previously unreachable) split still happens.
                n_heads_inferred = int(n_heads)
            if (
                n_heads_inferred is not None
                and w_fused.ndim == 2
                and w_fused.shape[0] > n_heads_inferred
                and (prefix + "qkv_proj.weight") not in out
            ):
                qkv_rows = w_fused.shape[0] - n_heads_inferred
                out.pop(k)
                out[prefix + "qkv_proj.weight"] = w_fused[:qkv_rows].contiguous()
                if (prefix + "attn_gate_proj.weight") not in out:
                    out[prefix + "attn_gate_proj.weight"] = w_fused[qkv_rows:].contiguous()
                if old_b_k in out and ab_k not in out:
                    b_full = out.pop(old_b_k)
                    out[ab_k] = b_full[qkv_rows:].contiguous()

    # Fuse legacy 8-table Engram embeddings (tables_2gram.*, tables_3gram.*) -> table.weight
    # Prefix-agnostic so DDP `module.` and torch.compile `_orig_mod.` wrappers work symmetrically.
    eng_prefixes: set[str] = set()
    for k in out:
        for marker in ("engram_table.tables_2gram.", "engram_table.tables_3gram."):
            idx = k.find(marker)
            if idx != -1 and k.endswith(".weight"):
                eng_prefixes.add(k[:idx])
    for ep in sorted(eng_prefixes):
        fused_k = f"{ep}engram_table.table.weight"
        p2 = f"{ep}engram_table.tables_2gram."
        p3 = f"{ep}engram_table.tables_3gram."
        t2_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p2)
                and k.endswith(".weight")
                and k[len(p2) : -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p2) : -len(".weight")]),
        )
        t3_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p3)
                and k.endswith(".weight")
                and k[len(p3) : -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p3) : -len(".weight")]),
        )
        legacy_eng = t2_keys + t3_keys
        if not legacy_eng:
            continue
        if fused_k in out:
            for k in legacy_eng:
                out.pop(k, None)
        else:
            out[fused_k] = torch.cat([out.pop(k) for k in legacy_eng], dim=0)
    return out


def convert_state_dict_to_unfused(
    state_dict: dict[str, torch.Tensor],
    cfg: ModelConfig,
) -> dict[str, torch.Tensor]:
    """Export a fused (qkv_proj, gate_up_proj, single-table engram, emb_proj_out_quad) state_dict back to legacy unfused format."""
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    d_ff = cfg.d_ff
    d_emb = cfg.d_emb
    out = dict(state_dict)
    for k in list(out.keys()):
        if k.endswith(".attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            w_qkv = out.pop(k)
            w_q, w_k, w_v = w_qkv.split((q_dim, kv_dim, kv_dim), dim=0)
            out[prefix + "q_proj.weight"] = w_q.contiguous()
            out[prefix + "k_proj.weight"] = w_k.contiguous()
            out[prefix + "v_proj.weight"] = w_v.contiguous()
        elif k.endswith(".ffn.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            w_gu = out.pop(k)
            w_g, w_u = w_gu.split((d_ff, d_ff), dim=0)
            out[prefix + "gate_proj.weight"] = w_g.contiguous()
            out[prefix + "up_proj.weight"] = w_u.contiguous()
        elif k.endswith("emb_proj_out_quad.weight"):
            # Pass 2B: split fused emb_proj_out_quad -> emb_proj_out + emb_proj_quad.
            prefix = k[: -len("emb_proj_out_quad.weight")]
            w_fused = out.pop(k)
            if w_fused.shape[0] == 2 * d_emb:
                w_out, w_quad = w_fused.split(d_emb, dim=0)
                out[prefix + "emb_proj_out.weight"] = w_out.contiguous()
                out[prefix + "emb_proj_quad.weight"] = w_quad.contiguous()
            else:
                out[prefix + "emb_proj_out.weight"] = w_fused.contiguous()
        elif k.endswith(".attn.attn_gate_proj.weight"):
            # A1 split: export attn_gate_proj.weight + attn_gate_bias -> legacy gate_proj.{weight,bias}.
            prefix = k[: -len("attn_gate_proj.weight")]
            out[prefix + "gate_proj.weight"] = out.pop(k).contiguous()
            ab_k = prefix + "attn_gate_bias"
            if ab_k in out:
                out[prefix + "gate_proj.bias"] = out.pop(ab_k).contiguous()
        elif k.endswith(".attn.qkv_gate_proj.weight"):
            # Legacy Pass 2B: split fused qkv_gate_proj -> qkv_proj + gate_proj (+bias).
            prefix = k[: -len("qkv_gate_proj.weight")]
            w_fused = out.pop(k)
            qkv_rows = q_dim + 2 * kv_dim
            if w_fused.shape[0] > qkv_rows:
                w_qkv, w_g = w_fused.split((qkv_rows, w_fused.shape[0] - qkv_rows), dim=0)
                out[prefix + "qkv_proj.weight"] = w_qkv.contiguous()
                out[prefix + "gate_proj.weight"] = w_g.contiguous()
                gb_new = prefix + "attn_gate_bias"
                gb_old = prefix + "qkv_gate_proj.bias"
                if gb_new in out:
                    out[prefix + "gate_proj.bias"] = out.pop(gb_new).contiguous()
                elif gb_old in out:
                    b_fused = out.pop(gb_old)
                    out[prefix + "gate_proj.bias"] = b_fused[qkv_rows:].contiguous()
            else:
                out[prefix + "qkv_proj.weight"] = w_fused.contiguous()
                out.pop(prefix + "qkv_gate_proj.bias", None)
                out.pop(prefix + "attn_gate_bias", None)

    for k in list(out.keys()):
        if k == "engram_table.table.weight" or k.endswith(".engram_table.table.weight"):
            ep = k[: -len("engram_table.table.weight")]
            w_tbl = out.pop(k)
            sizes = list(cfg.engram_2gram_primes) + list(cfg.engram_3gram_primes)
            if sum(sizes) != w_tbl.shape[0]:
                raise ValueError(
                    f"Cannot unfuse {k}: sum(engram primes)={sum(sizes)} != rows={w_tbl.shape[0]}"
                )
            chunks = w_tbl.split(sizes, dim=0)
            n2 = len(cfg.engram_2gram_primes)
            for i in range(n2):
                out[f"{ep}engram_table.tables_2gram.{i}.weight"] = chunks[i].contiguous()
            for j in range(len(cfg.engram_3gram_primes)):
                out[f"{ep}engram_table.tables_3gram.{j}.weight"] = chunks[n2 + j].contiguous()
    return out


def resolve_loop_range(
    cfg: ModelConfig,
    min_loops: int = 0,
    max_loops: int = 0,
) -> tuple[int, int]:
    """Resolve (min_loops, max_loops) training bounds against a ModelConfig.

    When both are unset (<= 0), returns the fixed default `(cfg.default_num_loops, cfg.default_num_loops)`.
    For non-looped models, returns `(1, 1)`.
    """
    if not cfg.is_looped:
        return (1, 1)

    lo = int(min_loops)
    hi = int(max_loops)
    if lo <= 0 and hi <= 0:
        return (cfg.default_num_loops, cfg.default_num_loops)
    if lo <= 0:
        lo = min(cfg.default_num_loops, hi)
    if hi <= 0:
        hi = max(lo, cfg.default_num_loops)

    if lo < 1:
        raise ValueError(f"min_loops must be >= 1, got {lo}")
    if hi < lo:
        raise ValueError(f"max_loops ({hi}) must be >= min_loops ({lo})")
    step_cond_type = getattr(cfg, "step_cond_type", "discrete")
    unbounded_step_cond = step_cond_type == "fourier_film" or (
        step_cond_type == "conformal_g2"
        and bool(getattr(cfg, "conformal_g2_stationary", False))
    )
    if hi > cfg.max_loops and not unbounded_step_cond:
        raise ValueError(
            f"max_loops ({hi}) exceeds model capacity cfg.max_loops ({cfg.max_loops})"
        )
    return (lo, hi)


def _build_spelling_bee_utf8_table_from_tokenizer(
    tokenizer_name: str,
    vocab_size: int,
    max_bytes: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build real UTF-8 `(byte_ids [V, L] uint8, byte_mask [V, L] bool)` table from tokenizer."""
    from tokenizer_utils import load_qwen_tokenizer

    tok = load_qwen_tokenizer(tokenizer_name)
    n_tok = min(int(vocab_size), len(tok))
    byte_ids = torch.zeros((int(vocab_size), int(max_bytes)), dtype=torch.uint8)
    byte_mask = torch.zeros((int(vocab_size), int(max_bytes)), dtype=torch.bool)
    for tid in range(n_tok):
        try:
            piece = tok.decode([tid], skip_special_tokens=False)
            raw = piece.encode("utf-8", errors="ignore")[:max_bytes]
        except Exception:
            raw = b""
        if raw:
            n_b = len(raw)
            byte_ids[tid, :n_b] = torch.tensor(list(raw), dtype=torch.uint8)
            byte_mask[tid, :n_b] = True
    return byte_ids, byte_mask


def build_model(
    variant_or_cfg: str | ModelConfig,
    canon_table: Optional[torch.Tensor] = None,
    load_canon_from_tokenizer: bool = True,
    **overrides: Any,
) -> BaseFactorizedLM:
    """Instantiate one of the 3 model variants from a name or ModelConfig."""
    if isinstance(variant_or_cfg, str):
        cfg = get_preset_config(variant_or_cfg, **overrides)
    else:
        cfg = variant_or_cfg
        if overrides:
            data = cfg.to_dict()
            data.update(overrides)
            cfg = ModelConfig.from_dict(data)

    if not cfg.is_looped:
        model: BaseFactorizedLM = PlainTransformer(cfg)
    else:
        if cfg.use_engram and canon_table is None and load_canon_from_tokenizer:
            canon_table, _ = build_canonicalization_table(
                vocab_size=cfg.vocab_size,
                tokenizer_name=cfg.tokenizer_name,
            )
        model = LoopedTransformer(cfg, canon_table=canon_table)

    if bool(getattr(cfg, "use_spelling_bee", False)) and load_canon_from_tokenizer:
        try:
            sb_ids, sb_mask = _build_spelling_bee_utf8_table_from_tokenizer(
                cfg.tokenizer_name, cfg.vocab_size, max_bytes=16
            )
            model.set_spelling_bee_byte_table(sb_ids, byte_mask=sb_mask)
        except Exception as err:
            warnings.warn(
                f"Spelling Bee UTF-8 byte table could not be loaded from tokenizer "
                f"{cfg.tokenizer_name!r} ({err}); emitting zero residual until "
                f"set_spelling_bee_byte_table() is called.",
                RuntimeWarning,
                stacklevel=2,
            )
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return exact parameter counts split into backbone vs Engram components."""
    backbone_params = 0
    embedding_params = 0
    loop_params = 0
    engram_table_params = 0
    engram_fusion_params = 0

    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith("engram_table."):
            engram_table_params += n
        elif name.startswith("engram_"):
            engram_fusion_params += n
        else:
            backbone_params += n
            if name.startswith(("tok_emb.", "emb_proj_in.", "emb_proj_out.", "emb_proj_out_quad.")) or name == "vocab_bias":
                embedding_params += n
            elif name.startswith(("loop_step_emb.", "loop_attn_scales", "loop_ffn_scales", "prelude_gate.", "step_cond.", "v_res_lambdas")):
                loop_params += n

    engram_params = engram_table_params + engram_fusion_params
    total_params = backbone_params + engram_params
    return {
        "backbone_params": backbone_params,
        "embedding_params": embedding_params,
        "non_embedding_backbone_params": backbone_params - embedding_params,
        "loop_params": loop_params,
        "engram_table_params": engram_table_params,
        "engram_fusion_params": engram_fusion_params,
        "engram_params": engram_params,
        "total_params": total_params,
    }


def get_optimizer_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    engram_lr_mult: float = 5.0,
    engram_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups separating Engram tables from backbone weights."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    engram_table_params: list[nn.Parameter] = []
    split_uni = bool(getattr(getattr(model, "cfg", None), "engram_split_uni_optim", False))

    for raw_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        name = raw_name
        while name.startswith(("_orig_mod.", "module.")):
            name = name[len("_orig_mod."):] if name.startswith("_orig_mod.") else name[len("module."):]
        if name.startswith("engram_table."):
            if split_uni and name == "engram_table.engram_uni.weight":
                decay_params.append(p)
            else:
                engram_table_params.append(p)
        elif name.endswith(".attn.attn_gate_bias") or name.endswith("attn_gate_bias"):
            no_decay_params.append(p)
        elif ".attn.qkv_gate_proj.weight" in name or name.endswith(".attn.qkv_gate_proj.weight"):
            decay_params.append(p)
        elif (
            p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "scales" in name
            or "v_res_lambdas" in name
            or name.startswith(
                (
                    "tok_emb.",
                    "step_cond.",
                    "spelling_bee_",
                    "loop_mtp_proj.",
                    "head_shortlist.",
                )
            )
            or "vocab_bias" in name
            or "lm_head_bias" in name
            or ".attn.gate_proj." in name
            or name.startswith("attn.gate_proj.")
            or name.endswith(".attn.gate_proj")
            or ".attn.attn_gate_proj." in name
            or name.startswith("attn.attn_gate_proj.")
            or name.endswith(".attn.attn_gate_proj")
            or ".delta_gate_" in name
            or ".delta_erasure_logit" in name
            or ".delta_loop_scale" in name
            or ".x0r_beta" in name
            or ".da_bias" in name
            or ".sink_logit" in name
            or ".ssmax_s" in name
            or ".moa_router." in name
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups: list[dict[str, Any]] = [
        {"name": "backbone_decay", "params": decay_params, "lr": lr, "weight_decay": weight_decay},
        {"name": "backbone_no_decay", "params": no_decay_params, "lr": lr, "weight_decay": 0.0},
    ]
    if engram_table_params:
        groups.append(
            {
                "name": "engram_tables",
                "params": engram_table_params,
                "lr": lr * engram_lr_mult,
                "weight_decay": engram_weight_decay,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# Static-capacity T=1 decode & torch.cuda.CUDAGraph decode runner
# ---------------------------------------------------------------------------


def bucket_decode_capacity(
    needed_len: int, max_seq_len: Optional[int] = None
) -> int:
    """Round required sequence capacity up to a reusable bucket (128/256 multiples)."""
    n = max(1, int(needed_len))
    if max_seq_len is not None:
        max_len = int(max_seq_len)
        if n > max_len:
            raise ValueError(
                f"Requested decode capacity {n} exceeds max_seq_len={max_len}"
            )
    if n <= 128:
        bucket = 128
    elif n <= 512:
        bucket = ((n + 127) // 128) * 128
    else:
        bucket = ((n + 255) // 256) * 256
    if max_seq_len is not None:
        bucket = min(bucket, int(max_seq_len))
    return bucket


@dataclass
class DecodeStepOutput:
    """Deterministic logits (and optional LoopCD early outputs) from a single decode step."""

    logits: torch.Tensor
    early_logits: Optional[torch.Tensor] = None
    final_hidden: Optional[torch.Tensor] = None
    early_hidden: Optional[torch.Tensor] = None


@dataclass
class _DecodeGraphEntry:
    key: tuple[Any, ...]
    batch_size: int
    capacity: int
    num_loops: Optional[int]
    dtype: torch.dtype
    loopcd_mode: str
    loopcd_early_loop: int
    loopcd_alpha: float
    loopcd_beta: float
    loopcd_mask_plausibility: bool
    return_loopcd_early: bool
    cache: LoopedKVCache
    input_ids: torch.Tensor
    pos_ids: torch.Tensor
    cache_pos: torch.Tensor
    valid_mask: torch.Tensor
    logits: Optional[torch.Tensor] = None
    early_logits: Optional[torch.Tensor] = None
    final_hidden: Optional[torch.Tensor] = None
    early_hidden: Optional[torch.Tensor] = None
    quad_w_h2_buf: Optional[torch.Tensor] = None
    quad_w_version: int = -1
    graph: Optional[Any] = None
    captured: bool = False
    capture_failed: bool = False


class CUDAGraphDecodeRunner:
    """Reusable static-capacity T=1 decode runner with optional `torch.cuda.CUDAGraph` capture.

    Captures ONLY the deterministic T=1 forward + final-token logits projection (never
    sampling / RNG). Graph entries are keyed by `(B, max_len_bucket, num_loops, dtype,
    loopcd_enabled, ...)` so chunks of similar length reuse static KV buffers and captured
    graphs without recapturing per prompt length.

    Weight-update safety (e.g. between GRPO optimizer steps):
      - Uses `torch.amp.autocast(..., cache_enabled=False)` (or pre-cast weights) so
        captured graphs read live weight tensor addresses in-place without stale autocast
        caches.
      - Tracks parameter `data_ptr()`s and automatically invalidates graphs if any weight
        storage pointer changes.
      - Maintains a dedicated static `quad_w_h2_buf` for Quad-RBF models refreshed in-place
        whenever `tok_emb.weight._version` changes, preventing stale Hermite-2 weights.
      - Automatically falls back to eager static-capacity decode on CPU, when disabled,
        when Engram tables are CPU-offloaded, or if CUDA graph capture raises `RuntimeError`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        enabled: bool = True,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        max_seq_len: Optional[int] = None,
        max_entries: int = 32,
        max_kv_bytes: Optional[int] = None,
    ) -> None:
        self.model = model
        self._raw_model = self._unwrap_model(model)
        self.enabled = bool(enabled)
        self.dtype = dtype
        dev = (
            torch.device(device)
            if device is not None
            else self._infer_model_device(self._raw_model)
        )
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        cfg = getattr(self._raw_model, "cfg", None)
        self.max_seq_len = (
            int(max_seq_len)
            if max_seq_len is not None
            else (int(cfg.max_seq_len) if cfg is not None and hasattr(cfg, "max_seq_len") else None)
        )
        self.max_entries = max(1, int(max_entries))
        if max_kv_bytes is not None:
            self.max_kv_bytes: Optional[int] = max(1, int(max_kv_bytes))
        elif dev.type == "cuda":
            self.max_kv_bytes = self._auto_max_kv_bytes(dev)
        else:
            self.max_kv_bytes = None
        self.compatible = self.is_model_compatible(self._raw_model)
        self._entries: OrderedDict[tuple[Any, ...], _DecodeGraphEntry] = OrderedDict()
        self._active_entry: Optional[_DecodeGraphEntry] = None
        self._weight_ptrs: Optional[tuple[Any, ...]] = None
        # P2-14: per-token decode_step can skip the Quad-RBF refresh and full
        # parameter-pointer snapshot unless weights may have changed since the last
        # sync. Set by sync_weights()/invalidate_graphs()/clear() and cleared after
        # the next weight-sync pass.
        self._weights_dirty: bool = True
        # Shared runner-level Quad-RBF W_h2 buffer per dtype: (buf, w_ptr, w_ver, w_mut)
        self._shared_quad_h2: dict[torch.dtype, tuple[torch.Tensor, int, int, int]] = {}
        self._graph_pool: Optional[Any] = None
        self._warned_fallback: bool = False
        self._supports_loops: bool = False
        self._supports_loopcd: bool = False
        self._quad_proj_ok: bool = False
        self._normed_proj_ok: bool = False
        if self.compatible:
            fwd_params = inspect.signature(self._raw_model.forward).parameters
            self._supports_loops = "num_loops" in fwd_params
            self._supports_loopcd = "loopcd_mode" in fwd_params
            proj = getattr(self._raw_model, "_project_logits_from_emb", None)
            if callable(proj):
                try:
                    proj_params = inspect.signature(proj).parameters
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in proj_params.values()
                    )
                    self._quad_proj_ok = "q_emb" in proj_params
                    self._normed_proj_ok = ("normed_h" in proj_params) or has_var_kw
                except (TypeError, ValueError):
                    self._quad_proj_ok = False
                    self._normed_proj_ok = False
            # Pre-size RoPE/NoPE tables to max_seq_len so later decode buckets never
            # reallocate cached RoPE buffers underneath captured CUDA graphs.
            if self.max_seq_len is not None and hasattr(self._raw_model, "rope"):
                rope = self._raw_model.rope
                if callable(getattr(rope, "ensure_capacity", None)):
                    use_fused = bool(getattr(cfg, "use_fused_ops", True))
                    nope_set = set(getattr(cfg, "nope_layer_indices", ())) if cfg is not None else set()
                    init_dtype = torch.float32 if use_fused else self._resolve_compute_dtype()
                    rope.ensure_capacity(self.max_seq_len, init_dtype, with_nope=bool(nope_set))

    @staticmethod
    def _auto_max_kv_bytes(dev: torch.device) -> int:
        """P1-16: auto-size CUDA decode KV cap to min(16 GiB, 20% free VRAM)."""
        cap_16gib = 16 * 1024 * 1024 * 1024
        fallback_2gib = 2 * 1024 * 1024 * 1024
        if dev.type != "cuda" or not torch.cuda.is_available():
            return fallback_2gib
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
            return max(1, min(cap_16gib, int(free_bytes) // 5))
        except Exception:
            return fallback_2gib

    @contextmanager
    def _freeze_engram_ema_ctx(self):
        """P1-04: suspend Engram running-EMA updates during decode / graph capture if training."""
        raw = self._raw_model
        eng = getattr(raw, "engram_table", None)
        if (
            eng is not None
            and bool(getattr(eng, "ema_zero_mean", False))
            and (raw.training or eng.training)
            and bool(getattr(eng, "_ema_update_active", False))
            and callable(getattr(eng, "set_ema_update_active", None))
        ):
            prev = bool(eng._ema_update_active)
            eng.set_ema_update_active(False)
            try:
                yield
            finally:
                eng.set_ema_update_active(prev)
        else:
            yield

    @staticmethod
    def _unwrap_model(model: nn.Module) -> nn.Module:
        cur = model
        while hasattr(cur, "_orig_mod") or hasattr(cur, "module"):
            if hasattr(cur, "_orig_mod"):
                cur = cur._orig_mod
            elif hasattr(cur, "module"):
                cur = cur.module
            else:
                break
        return cur

    @staticmethod
    def _infer_model_device(model: nn.Module) -> torch.device:
        for p in model.parameters():
            return p.device
        for b in model.buffers():
            return b.device
        return torch.device("cpu")

    @classmethod
    def is_model_compatible(cls, model: nn.Module) -> bool:
        raw = cls._unwrap_model(model)
        if not callable(getattr(raw, "_project_logits_from_emb", None)):
            return False
        # P1-3 (r2): use_eot_doc_mask=True is unsupported with static-capacity
        # (CUDAGraph) KV caches -- prefill raises the explicit static-cache error
        # at model.py:_resolve_eot_doc_mask. Report incompatible so chat.py /
        # eval_reasoning.py cleanly fall back to the dynamic cache instead of
        # crashing at prefill.
        cfg = getattr(raw, "cfg", None)
        if bool(getattr(cfg, "use_eot_doc_mask", False)):
            return False
        rope = getattr(raw, "rope", None)
        if rope is None or not callable(getattr(rope, "forward_positions", None)):
            return False
        try:
            fwd_params = inspect.signature(raw.forward).parameters
        except (TypeError, ValueError):
            return False
        required = (
            "use_cache",
            "past_key_values",
            "return_logits",
            "return_final_hidden",
            "attention_mask",
            "position_ids",
        )
        return all(k in fwd_params for k in required)

    def _engram_on_same_device(self) -> bool:
        eng = getattr(self._raw_model, "engram_table", None)
        if eng is None:
            return True
        for p in eng.parameters():
            return p.device == self.device
        for b in eng.buffers():
            return b.device == self.device
        return True

    def _can_capture_cuda_graph(self) -> bool:
        return (
            self.enabled
            and self.compatible
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and self._engram_on_same_device()
        )

    def _resolve_compute_dtype(self, override: Optional[torch.dtype] = None) -> torch.dtype:
        if override is not None:
            return override
        if self.dtype is not None:
            return self.dtype
        for p in self._raw_model.parameters():
            return p.dtype
        return torch.float32

    def _make_autocast_ctx(self, compute_dtype: torch.dtype):
        if self.device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast(
                device_type="cuda",
                dtype=compute_dtype,
                enabled=True,
                cache_enabled=False,
            )
        return nullcontext()

    def _snapshot_weight_ptrs(self) -> tuple[Any, ...]:
        param_ptrs = tuple(int(p.data_ptr()) for p in self._raw_model.parameters())
        rope = getattr(self._raw_model, "rope", None)
        if rope is not None and callable(getattr(rope, "buffer_signature", None)):
            rope_sig = rope.buffer_signature()
        elif rope is not None:
            cos_c = getattr(rope, "cos_cached", None)
            sin_c = getattr(rope, "sin_cached", None)
            rope_sig = (
                int(getattr(rope, "_cached_len", 0)),
                int(cos_c.data_ptr()) if isinstance(cos_c, torch.Tensor) else 0,
                int(sin_c.data_ptr()) if isinstance(sin_c, torch.Tensor) else 0,
            )
        else:
            rope_sig = ()
        quad_sig = tuple(
            sorted(
                (str(dt), int(buf.data_ptr()))
                for dt, (buf, *_) in self._shared_quad_h2.items()
            )
        )
        # P0-09(a): track HadaSmooth offline fold bit so in-place fold_hadasmooth_offline()
        # invalidates captured graphs even though weight data_ptr() stays identical.
        hadasmooth_folded = bool(getattr(self._raw_model, "_hadasmooth_folded_py", False))
        return (param_ptrs, rope_sig, quad_sig, hadasmooth_folded)

    @staticmethod
    def _release_entry(entry: _DecodeGraphEntry) -> None:
        entry.graph = None
        entry.captured = False
        entry.logits = None
        entry.early_logits = None
        entry.final_hidden = None
        entry.early_hidden = None
        entry.cache._kv_bufs.clear()
        entry.cache.kv.clear()
        entry.cache._kv_lens.clear()
        entry.cache.conv_states.clear()
        entry.cache.conv_eot_states.clear()
        entry.cache.engram_canon_history = None

    def _estimate_entry_kv_bytes(self, entry: _DecodeGraphEntry) -> int:
        total = 0
        for k_buf, v_buf in entry.cache._kv_bufs.values():
            total += int(k_buf.numel() * k_buf.element_size())
            total += int(v_buf.numel() * v_buf.element_size())
        if total > 0:
            return total
        # Estimate before first prefill populates _kv_bufs.
        cfg = getattr(self._raw_model, "cfg", None)
        if cfg is None:
            return 0
        n_kv_heads = int(getattr(cfg, "n_kv_heads", getattr(cfg, "n_heads", 1)))
        head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "dim", 64) // max(1, int(getattr(cfg, "n_heads", 1)))))
        if bool(getattr(cfg, "is_looped", False)):
            loops = int(entry.num_loops if entry.num_loops is not None else getattr(cfg, "default_num_loops", 1))
            n_layers = (
                int(getattr(cfg, "n_prelude_layers", 0))
                + int(getattr(cfg, "n_core_layers", 0)) * loops
                + int(getattr(cfg, "n_coda_layers", 0))
            )
        else:
            n_layers = int(getattr(cfg, "n_layers", 1))
        elem_bytes = torch.empty((), dtype=entry.dtype).element_size()
        return 2 * max(1, n_layers) * entry.batch_size * n_kv_heads * entry.capacity * head_dim * elem_bytes

    def _evict_if_needed(self, *, keep_entry: Optional[_DecodeGraphEntry] = None) -> None:
        while len(self._entries) > self.max_entries:
            oldest_key, oldest = next(iter(self._entries.items()))
            if oldest is keep_entry and len(self._entries) > 1:
                self._entries.move_to_end(oldest_key)
                oldest_key, oldest = next(iter(self._entries.items()))
            self._entries.pop(oldest_key, None)
            if oldest is self._active_entry:
                self._active_entry = None
            self._release_entry(oldest)
        if self.max_kv_bytes is not None and len(self._entries) > 1:
            total_bytes = sum(self._estimate_entry_kv_bytes(e) for e in self._entries.values())
            while total_bytes > self.max_kv_bytes and len(self._entries) > 1:
                oldest_key, oldest = next(iter(self._entries.items()))
                if oldest is keep_entry:
                    self._entries.move_to_end(oldest_key)
                    oldest_key, oldest = next(iter(self._entries.items()))
                    if oldest is keep_entry:
                        break
                total_bytes -= self._estimate_entry_kv_bytes(oldest)
                self._entries.pop(oldest_key, None)
                if oldest is self._active_entry:
                    self._active_entry = None
                self._release_entry(oldest)

    def invalidate_graphs(self) -> None:
        """Drop captured CUDA graphs (called automatically if weight/RoPE pointers change)."""
        for entry in self._entries.values():
            self._release_entry(entry)
        self._entries.clear()
        self._active_entry = None
        self._graph_pool = None
        self._weights_dirty = True

    def clear(self) -> None:
        """Release all cached decode entries, KV buffers, and shared Quad-RBF buffers."""
        self.invalidate_graphs()
        self._shared_quad_h2.clear()
        self._weight_ptrs = None
        self._weights_dirty = True

    def _sync_shared_quad_h2(self, target_dtype: torch.dtype) -> Optional[torch.Tensor]:
        raw = self._raw_model
        if not bool(getattr(raw, "use_quad_rbf_head", False)):
            return None
        if not self._quad_proj_ok:
            return None
        w = raw.tok_emb.weight
        w_ptr = int(w.data_ptr())
        w_ver = int(w._version)
        # P1-11: fused AdamW / Triton row-sparse steps mutate weights without
        # bumping _version; the explicit mutation counter catches those.
        w_mut = int(getattr(w, "_w_mut_counter", 0))
        cached = self._shared_quad_h2.get(target_dtype)
        if (
            cached is not None
            and cached[1] == w_ptr
            and cached[2] == w_ver
            and cached[3] == w_mut
            and cached[0].shape == w.shape
            and cached[0].dtype == target_dtype
            and cached[0].device == w.device
        ):
            return cached[0]
        fresh = quad_rbf_weight_h2(w, target_dtype).detach()
        if (
            cached is not None
            and cached[0].shape == fresh.shape
            and cached[0].dtype == fresh.dtype
            and cached[0].device == fresh.device
        ):
            buf = cached[0]
            buf.copy_(fresh)
        else:
            buf = fresh.clone()
        self._shared_quad_h2[target_dtype] = (buf, w_ptr, w_ver, w_mut)
        # Clear any eager cache on the model too so prefill/external reads stay consistent.
        if getattr(raw, "_quad_w_h2_cache", None) is not None:
            raw._quad_w_h2_cache = None
        return buf

    def _sync_entry_quad_h2(
        self, entry: _DecodeGraphEntry, target_dtype: Optional[torch.dtype] = None
    ) -> None:
        raw = self._raw_model
        if not bool(getattr(raw, "use_quad_rbf_head", False)):
            return
        if not self._quad_proj_ok:
            return
        desired_dtype = (
            target_dtype
            if target_dtype is not None
            else (entry.quad_w_h2_buf.dtype if entry.quad_w_h2_buf is not None else entry.dtype)
        )
        old_buf = entry.quad_w_h2_buf
        buf = self._sync_shared_quad_h2(desired_dtype)
        if buf is None:
            return
        if old_buf is not None and old_buf.data_ptr() != buf.data_ptr() and entry.captured:
            entry.graph = None
            entry.captured = False
        entry.quad_w_h2_buf = buf
        entry.quad_w_version = int(raw.tok_emb.weight._version)

    def sync_weights(self) -> bool:
        """Verify weight/RoPE pointers and refresh shared Quad-RBF `W_h2` buffers in-place.

        Returns True if captured graphs had to be invalidated because a parameter,
        RoPE/NoPE, or Quad-RBF buffer storage address changed; False if all
        addresses remained stable.
        """
        self._weights_dirty = True
        # Refresh existing shared Quad-RBF buffers once per dtype (in-place when
        # shape/device match) before taking the pointer snapshot.
        for dt in list(self._shared_quad_h2.keys()):
            self._sync_shared_quad_h2(dt)
        cur_ptrs = self._snapshot_weight_ptrs()
        if self._weight_ptrs is not None and cur_ptrs != self._weight_ptrs:
            self.invalidate_graphs()
            self._weight_ptrs = cur_ptrs
            self._weights_dirty = False
            return True
        if self._weight_ptrs is None:
            self._weight_ptrs = cur_ptrs
        for entry in self._entries.values():
            if entry.quad_w_h2_buf is not None:
                self._sync_entry_quad_h2(entry, target_dtype=entry.quad_w_h2_buf.dtype)
        self._weights_dirty = False
        return False

    @staticmethod
    def make_key(
        batch_size: int,
        max_len_bucket: int,
        num_loops: Optional[int],
        compute_dtype: torch.dtype,
        *,
        loopcd_mode: str = "none",
        loopcd_early_loop: int = 1,
        loopcd_alpha: float = 0.0,
        loopcd_beta: float = 0.0,
        loopcd_mask_plausibility: bool = True,
        return_loopcd_early: bool = False,
    ) -> tuple[Any, ...]:
        loopcd_enabled = (loopcd_mode != "none") and (
            float(loopcd_alpha) > 0.0
            or (loopcd_mode == "logits" and float(loopcd_beta) > 0.0)
        )
        if not loopcd_enabled:
            return (int(batch_size), int(max_len_bucket), num_loops, compute_dtype, False)
        return (
            int(batch_size),
            int(max_len_bucket),
            num_loops,
            compute_dtype,
            True,
            str(loopcd_mode),
            int(loopcd_early_loop),
            float(loopcd_alpha),
            float(loopcd_beta),
            bool(loopcd_mask_plausibility),
            bool(return_loopcd_early),
        )

    @property
    def num_entries(self) -> int:
        return len(self._entries)

    @property
    def active_cache(self) -> Optional[LoopedKVCache]:
        return None if self._active_entry is None else self._active_entry.cache

    def _get_or_create_entry(
        self,
        *,
        batch_size: int,
        capacity: int,
        num_loops: Optional[int],
        compute_dtype: torch.dtype,
        loopcd_mode: str,
        loopcd_early_loop: int,
        loopcd_alpha: float,
        loopcd_beta: float,
        loopcd_mask_plausibility: bool,
        return_loopcd_early: bool,
    ) -> _DecodeGraphEntry:
        key = self.make_key(
            batch_size,
            capacity,
            num_loops,
            compute_dtype,
            loopcd_mode=loopcd_mode,
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            loopcd_mask_plausibility=loopcd_mask_plausibility,
            return_loopcd_early=return_loopcd_early,
        )
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            return entry
        cache = LoopedKVCache(static_capacity=capacity)
        cache._ensure_static_buffers(batch_size, self.device)
        cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        cache.set_pos_tensor(cache_pos)
        entry = _DecodeGraphEntry(
            key=key,
            batch_size=int(batch_size),
            capacity=int(capacity),
            num_loops=num_loops,
            dtype=compute_dtype,
            loopcd_mode=str(loopcd_mode),
            loopcd_early_loop=int(loopcd_early_loop),
            loopcd_alpha=float(loopcd_alpha),
            loopcd_beta=float(loopcd_beta),
            loopcd_mask_plausibility=bool(loopcd_mask_plausibility),
            return_loopcd_early=bool(return_loopcd_early),
            cache=cache,
            input_ids=torch.zeros((batch_size, 1), dtype=torch.long, device=self.device),
            pos_ids=torch.zeros((batch_size, 1), dtype=torch.long, device=self.device),
            cache_pos=cache_pos,
            valid_mask=torch.ones((batch_size, 1), dtype=torch.bool, device=self.device),
        )
        self._entries[key] = entry
        self._evict_if_needed(keep_entry=entry)
        return entry

    def _build_forward_kwargs(self, entry: _DecodeGraphEntry) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "past_key_values": entry.cache,
            "use_cache": True,
            "return_logits": False,
            "return_final_hidden": True,
        }
        if self._supports_loops and entry.num_loops is not None:
            kw["num_loops"] = entry.num_loops
        if self._supports_loopcd and entry.loopcd_mode != "none":
            kw["loopcd_mode"] = entry.loopcd_mode
            kw["loopcd_early_loop"] = entry.loopcd_early_loop
            kw["loopcd_alpha"] = entry.loopcd_alpha
            kw["loopcd_beta"] = entry.loopcd_beta
            kw["loopcd_mask_plausibility"] = entry.loopcd_mask_plausibility
        return kw

    def _project_from_output(
        self, entry: _DecodeGraphEntry, out: ModelOutput
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        raw = self._raw_model
        assert out.final_hidden is not None
        h_last = out.final_hidden[:, -1:, :]
        q_last_full = getattr(out, "final_quad_hidden", None)
        q_last = (
            q_last_full[:, -1:, :]
            if (q_last_full is not None and self._quad_proj_ok)
            else None
        )
        n_last_full = getattr(out, "final_normed_hidden", None)
        n_last = (
            n_last_full[:, -1:, :]
            if (n_last_full is not None and self._normed_proj_ok)
            else None
        )
        w_h2 = entry.quad_w_h2_buf if q_last is not None else None
        proj_kw: dict[str, Any] = {"weight_h2": w_h2}
        if n_last is not None:
            proj_kw["normed_h"] = n_last
        logits = raw._project_logits_from_emb(h_last, q_last, **proj_kw).squeeze(1)

        early_logits_out: Optional[torch.Tensor] = None
        final_h_out: Optional[torch.Tensor] = None
        early_h_out: Optional[torch.Tensor] = None
        early_hidden = getattr(out, "loopcd_early_hidden", None)
        if early_hidden is not None:
            eh_last = early_hidden[:, -1:, :]
            eq_full = getattr(out, "loopcd_early_quad", None)
            eq_last = (
                eq_full[:, -1:, :]
                if (eq_full is not None and self._quad_proj_ok)
                else None
            )
            en_full = getattr(out, "loopcd_early_normed", None)
            en_last = (
                en_full[:, -1:, :]
                if (en_full is not None and self._normed_proj_ok)
                else None
            )
            e_proj_kw: dict[str, Any] = {
                "weight_h2": (entry.quad_w_h2_buf if eq_last is not None else None),
            }
            if en_last is not None:
                e_proj_kw["normed_h"] = en_last
            e_logits = raw._project_logits_from_emb(eh_last, eq_last, **e_proj_kw).squeeze(1)
            if entry.return_loopcd_early:
                early_logits_out = e_logits
                final_h_out = h_last
                early_h_out = eh_last
            else:
                logits = apply_loopcd_logits(
                    logits,
                    e_logits,
                    alpha=entry.loopcd_alpha,
                    beta=entry.loopcd_beta,
                    for_sampling=entry.loopcd_mask_plausibility,
                )
        return logits, early_logits_out, final_h_out, early_h_out

    def _run_static_step_body(self, entry: _DecodeGraphEntry, *, allocate_outputs: bool) -> None:
        raw = self._raw_model
        kw = self._build_forward_kwargs(entry)
        kw["attention_mask"] = entry.valid_mask
        kw["position_ids"] = entry.pos_ids
        with self._freeze_engram_ema_ctx(), self._make_autocast_ctx(entry.dtype):
            out = raw(entry.input_ids, **kw)
            logits, early_logits, final_h, early_h = self._project_from_output(entry, out)

        if allocate_outputs or entry.logits is None:
            entry.logits = logits.detach().clone()
        else:
            entry.logits.copy_(logits)

        if early_logits is not None:
            if allocate_outputs or entry.early_logits is None:
                entry.early_logits = early_logits.detach().clone()
            else:
                entry.early_logits.copy_(early_logits)
        if final_h is not None:
            if allocate_outputs or entry.final_hidden is None:
                entry.final_hidden = final_h.detach().clone()
            else:
                entry.final_hidden.copy_(final_h)
        if early_h is not None:
            if allocate_outputs or entry.early_hidden is None:
                entry.early_hidden = early_h.detach().clone()
            else:
                entry.early_hidden.copy_(early_h)

    def _capture_entry(self, entry: _DecodeGraphEntry) -> None:
        cache = entry.cache
        # Save only the tiny recurrent states (conv/EOT/Engram history/mask); KV slot at
        # cache_pos will be immediately overwritten by the real replay right after capture.
        saved_conv = {k: v.clone() for k, v in cache.conv_states.items()}
        saved_eot = {k: v.clone() for k, v in cache.conv_eot_states.items()}
        saved_eh = (
            None if cache.engram_canon_history is None else cache.engram_canon_history.clone()
        )
        assert cache._static_attn_mask is not None
        saved_mask = cache._static_attn_mask.clone()

        def _restore_recurrent() -> None:
            for k, v in saved_conv.items():
                cache.conv_states[k].copy_(v)
            for k, v in saved_eot.items():
                cache.conv_eot_states[k].copy_(v)
            if saved_eh is not None and cache.engram_canon_history is not None:
                cache.engram_canon_history.copy_(saved_eh)
            assert cache._static_attn_mask is not None
            cache._static_attn_mask.copy_(saved_mask)

        cache._in_graph_capture = True
        try:
            with self._freeze_engram_ema_ctx():
                warmup_stream = torch.cuda.Stream(device=self.device)
                warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(warmup_stream):
                    for w_idx in range(2):
                        _restore_recurrent()
                        self._run_static_step_body(entry, allocate_outputs=(w_idx == 0))
                torch.cuda.current_stream(self.device).wait_stream(warmup_stream)

                _restore_recurrent()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._graph_pool):
                    self._run_static_step_body(entry, allocate_outputs=False)
                if self._graph_pool is None:
                    self._graph_pool = g.pool()
                entry.graph = g
                entry.captured = True
        except RuntimeError as err:
            entry.capture_failed = True
            entry.graph = None
            entry.captured = False
            if not self._warned_fallback:
                self._warned_fallback = True
                warnings.warn(
                    f"CUDAGraphDecodeRunner capture failed ({err}); falling back to eager static decode.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        finally:
            _restore_recurrent()
            cache._in_graph_capture = False

    @torch.no_grad()
    def prefill_prefix_shared(
        self,
        prompt_ids: torch.Tensor,
        *,
        group_size: int,
        max_new_tokens: int,
        num_loops: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        loopcd_mode: str = "none",
        loopcd_early_loop: int = 1,
        loopcd_alpha: float = 0.0,
        loopcd_beta: float = 0.0,
        loopcd_mask_plausibility: bool = True,
        return_loopcd_early: bool = False,
    ) -> DecodeStepOutput:
        """Prefill one prompt at B=1, then broadcast the static cache to `group_size` rows."""
        G = int(group_size)
        if G < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if tuple(prompt_ids.shape[:1]) != (1,):
            raise ValueError(
                "prefill_prefix_shared expects a B=1 prompt tensor of shape (1, P), got "
                f"{tuple(prompt_ids.shape)}"
            )
        if G == 1:
            return self.prefill(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                num_loops=num_loops,
                dtype=dtype,
                loopcd_mode=loopcd_mode,
                loopcd_early_loop=loopcd_early_loop,
                loopcd_alpha=loopcd_alpha,
                loopcd_beta=loopcd_beta,
                loopcd_mask_plausibility=loopcd_mask_plausibility,
                return_loopcd_early=return_loopcd_early,
            )
        # Prefill B=1 first.
        step = self.prefill(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            num_loops=num_loops,
            dtype=dtype,
            loopcd_mode=loopcd_mode,
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            loopcd_mask_plausibility=loopcd_mask_plausibility,
            return_loopcd_early=return_loopcd_early,
        )
        entry1 = self._active_entry
        if entry1 is None:
            raise RuntimeError("prefill_prefix_shared: B=1 prefill produced no active entry")
        compute_dtype = self._resolve_compute_dtype(dtype)
        entryG = self._get_or_create_entry(
            batch_size=G,
            capacity=entry1.capacity,
            num_loops=num_loops,
            compute_dtype=compute_dtype,
            loopcd_mode=loopcd_mode,
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            loopcd_mask_plausibility=loopcd_mask_plausibility,
            return_loopcd_early=return_loopcd_early,
        )
        c1 = entry1.cache
        cG = entryG.cache
        cG.reset()
        cG.set_pos_tensor(entryG.cache_pos)
        entryG.cache_pos.copy_(entry1.cache_pos)

        def _exp(t: torch.Tensor) -> torch.Tensor:
            return t.expand(G, *t.shape[1:]).clone()

        def _invalidate_graph_if_captured() -> None:
            # Never reallocate a tensor whose pointer is baked into a captured graph.
            if entryG.captured or entryG.graph is not None:
                entryG.graph = None
                entryG.captured = False
                entryG.capture_failed = False
                self._graph_pool = None

        def _same_buf(a: Optional[torch.Tensor], b: torch.Tensor) -> bool:
            return (
                isinstance(a, torch.Tensor)
                and a.shape == b.shape
                and a.dtype == b.dtype
                and a.device == b.device
            )

        def _copy_or_replace(old: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
            if _same_buf(old, new):
                old.copy_(new)
                return old
            _invalidate_graph_if_captured()
            return new

        cG.num_loops = c1.num_loops
        cG.seq_len = c1.seq_len
        cG._has_padding_mask = c1._has_padding_mask
        if c1.attention_mask is not None:
            cG.attention_mask = _copy_or_replace(
                cG.attention_mask, _exp(c1.attention_mask)
            )
        else:
            cG.attention_mask = None
        # Drop any stale KV keys not present in this prefill; if captured, the graph
        # must be invalidated before buffers can be removed/reallocated.
        stale_kv_keys = [k for k in list(cG._kv_bufs) if k not in c1._kv_bufs]
        if stale_kv_keys:
            _invalidate_graph_if_captured()
            for k in stale_kv_keys:
                cG._kv_bufs.pop(k, None)
                cG._kv_lens.pop(k, None)
                cG.kv.pop(k, None)
        for key, (kb, vb) in c1._kv_bufs.items():
            nk = _exp(kb)
            nv = _exp(vb)
            old_kv = cG._kv_bufs.get(key)
            if (
                old_kv is not None
                and _same_buf(old_kv[0], nk)
                and _same_buf(old_kv[1], nv)
            ):
                old_kv[0].copy_(nk)
                old_kv[1].copy_(nv)
                k_buf, v_buf = old_kv
            else:
                _invalidate_graph_if_captured()
                k_buf, v_buf = nk, nv
                cG._kv_bufs[key] = (k_buf, v_buf)
            cG._kv_lens[key] = c1._kv_lens.get(key, c1.seq_len)
            view_len = c1.kv[key][0].shape[2] if key in c1.kv else cG._kv_lens[key]
            cG.kv[key] = (k_buf[:, :, :view_len, :], v_buf[:, :, :view_len, :])
        for key, t in c1.conv_states.items():
            cG.conv_states[key] = _copy_or_replace(
                cG.conv_states.get(key), _exp(t)
            )
        for key, t in c1.conv_eot_states.items():
            cG.conv_eot_states[key] = _copy_or_replace(
                cG.conv_eot_states.get(key), _exp(t)
            )
        stale_conv = [k for k in cG.conv_states if k not in c1.conv_states]
        stale_eot = [k for k in cG.conv_eot_states if k not in c1.conv_eot_states]
        if stale_conv or stale_eot:
            _invalidate_graph_if_captured()
            for k in stale_conv:
                cG.conv_states.pop(k, None)
            for k in stale_eot:
                cG.conv_eot_states.pop(k, None)
        if c1.engram_canon_history is not None:
            cG.engram_canon_history = _copy_or_replace(
                cG.engram_canon_history, _exp(c1.engram_canon_history)
            )
        else:
            if cG.engram_canon_history is not None:
                _invalidate_graph_if_captured()
            cG.engram_canon_history = None
        if c1._static_attn_mask is not None and cG._static_attn_mask is not None:
            cG._static_attn_mask.copy_(c1._static_attn_mask.expand(G, -1, -1, -1))
        if c1._static_valid_counts is not None and cG._static_valid_counts is not None:
            cG._static_valid_counts.copy_(c1._static_valid_counts.expand(G, -1))
        entryG.logits = _copy_or_replace(entryG.logits, _exp(step.logits))
        entryG.early_logits = (
            None
            if step.early_logits is None
            else _copy_or_replace(entryG.early_logits, _exp(step.early_logits))
        )
        entryG.final_hidden = (
            None
            if step.final_hidden is None
            else _copy_or_replace(entryG.final_hidden, _exp(step.final_hidden))
        )
        entryG.early_hidden = (
            None
            if step.early_hidden is None
            else _copy_or_replace(entryG.early_hidden, _exp(step.early_hidden))
        )
        self._sync_entry_quad_h2(entryG)
        self._evict_if_needed(keep_entry=entryG)
        self._active_entry = entryG
        self._weights_dirty = False
        return DecodeStepOutput(
            logits=entryG.logits,
            early_logits=entryG.early_logits,
            final_hidden=entryG.final_hidden,
            early_hidden=entryG.early_hidden,
        )

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        num_loops: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
        loopcd_mode: str = "none",
        loopcd_early_loop: int = 1,
        loopcd_alpha: float = 0.0,
        loopcd_beta: float = 0.0,
        loopcd_mask_plausibility: bool = True,
        return_loopcd_early: bool = False,
    ) -> DecodeStepOutput:
        """Prefill prompt tokens into the bucketed static KV cache and return step-0 logits."""
        if not self.compatible:
            raise RuntimeError("CUDAGraphDecodeRunner requires a compatible factorized LM")
        B, P = prompt_ids.shape
        compute_dtype = self._resolve_compute_dtype(dtype)
        needed = P + max(1, int(max_new_tokens))
        if self.max_seq_len is not None and needed > self.max_seq_len:
            raise ValueError(
                f"Requested decode capacity {needed} (prompt_len={P}, max_new_tokens={max_new_tokens}) "
                f"exceeds max_seq_len={self.max_seq_len}"
            )
        bucket = bucket_decode_capacity(needed, max_seq_len=self.max_seq_len)

        raw = self._raw_model
        cfg = getattr(raw, "cfg", None)
        use_fused = bool(getattr(cfg, "use_fused_ops", True))
        nope_set = set(getattr(cfg, "nope_layer_indices", ())) if cfg is not None else set()
        rope_dtype = torch.float32 if use_fused else compute_dtype
        raw.rope.ensure_capacity(bucket, rope_dtype, with_nope=bool(nope_set))
        # Verify pointers AFTER ensure_capacity so any RoPE/NoPE table reallocation
        # invalidates previously captured graphs before entry reuse.
        self.sync_weights()

        entry = self._get_or_create_entry(
            batch_size=B,
            capacity=bucket,
            num_loops=num_loops,
            compute_dtype=compute_dtype,
            loopcd_mode=loopcd_mode,
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=loopcd_alpha,
            loopcd_beta=loopcd_beta,
            loopcd_mask_plausibility=loopcd_mask_plausibility,
            return_loopcd_early=return_loopcd_early,
        )
        entry.cache.reset()
        entry.cache.set_pos_tensor(entry.cache_pos)
        entry.cache_pos.zero_()

        kw = self._build_forward_kwargs(entry)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask

        with self._freeze_engram_ema_ctx(), self._make_autocast_ctx(compute_dtype):
            out = raw(prompt_ids, **kw)
            q_last_full = getattr(out, "final_quad_hidden", None)
            if q_last_full is not None and self._quad_proj_ok:
                self._sync_entry_quad_h2(entry, target_dtype=q_last_full.dtype)
                self._weight_ptrs = self._snapshot_weight_ptrs()
            logits, early_logits, final_h, early_h = self._project_from_output(entry, out)

        self._evict_if_needed(keep_entry=entry)
        self._active_entry = entry
        self._weights_dirty = False
        return DecodeStepOutput(
            logits=logits,
            early_logits=early_logits,
            final_hidden=final_h,
            early_hidden=early_h,
        )

    @torch.no_grad()
    def decode_step(
        self,
        input_ids: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> DecodeStepOutput:
        """Run one deterministic T=1 decode step via captured CUDA graph or eager static fallback.

        Note: returned tensors alias the runner's static output buffers; callers that retain
        tensors across steps should `.clone()` them. Sampling / RNG must always run outside.
        """
        entry = self._active_entry
        if entry is None:
            raise RuntimeError("decode_step() called before prefill()")
        if input_ids.shape != (entry.batch_size, 1):
            raise ValueError(
                f"decode_step expects input_ids of shape ({entry.batch_size}, 1), "
                f"got {tuple(input_ids.shape)}"
            )
        if entry.cache.seq_len >= entry.capacity:
            raise ValueError(
                f"Static decode capacity {entry.capacity} exhausted at seq_len={entry.cache.seq_len}"
            )

        cur_hs_folded = bool(getattr(self._raw_model, "_hadasmooth_folded_py", False))
        hs_changed = (
            self._weight_ptrs is not None
            and len(self._weight_ptrs) >= 4
            and self._weight_ptrs[3] != cur_hs_folded
        )
        if self._weights_dirty or hs_changed:
            self._sync_entry_quad_h2(entry)
            cur_ptrs = self._snapshot_weight_ptrs()
            if self._weight_ptrs is not None and cur_ptrs != self._weight_ptrs:
                # Weight, RoPE/NoPE, or Quad-RBF buffer address changed since capture;
                # invalidate stale graphs while keeping the active cache intact.
                for other_key in list(self._entries.keys()):
                    if self._entries[other_key] is not entry:
                        self._release_entry(self._entries.pop(other_key))
                entry.graph = None
                entry.captured = False
                entry.capture_failed = False
                self._graph_pool = None
                self._weight_ptrs = cur_ptrs
            elif self._weight_ptrs is None:
                self._weight_ptrs = cur_ptrs
            self._weights_dirty = False

        entry.input_ids.copy_(input_ids)
        if valid_mask is not None:
            vm = valid_mask.to(device=self.device, dtype=torch.bool)
            if vm.ndim == 1:
                vm = vm.unsqueeze(1)
            entry.valid_mask.copy_(vm)
            entry.cache._has_padding_mask = True
        else:
            entry.valid_mask.fill_(True)

        assert entry.cache._static_valid_counts is not None
        # Always advance valid counts so subsequent implicit position_ids steps
        # stay aligned even after an explicit position_ids step.
        entry.cache._static_valid_counts.add_(entry.valid_mask.to(dtype=torch.long))
        if position_ids is not None:
            pos = position_ids.to(device=self.device, dtype=torch.long)
            if pos.ndim == 1:
                pos = pos.unsqueeze(1)
            entry.pos_ids.copy_(pos)
        else:
            entry.pos_ids.copy_((entry.cache._static_valid_counts - 1).clamp(min=0))

        def _advance_active_cache() -> None:
            entry.cache_pos.add_(1)
            entry.cache.seq_len += 1
            new_len = entry.cache.seq_len
            for k in entry.cache.kv:
                entry.cache._kv_lens[k] = new_len

        if self._can_capture_cuda_graph() and not entry.capture_failed:
            if not entry.captured:
                self._capture_entry(entry)
            if entry.captured and entry.graph is not None:
                entry.graph.replay()
                _advance_active_cache()
                assert entry.logits is not None
                return DecodeStepOutput(
                    logits=entry.logits,
                    early_logits=entry.early_logits,
                    final_hidden=entry.final_hidden,
                    early_hidden=entry.early_hidden,
                )

        # Eager static fallback (CPU, disabled, CPU-offloaded Engram, or capture RuntimeError).
        entry.cache._in_graph_capture = True
        try:
            self._run_static_step_body(entry, allocate_outputs=(entry.logits is None))
        finally:
            entry.cache._in_graph_capture = False
        _advance_active_cache()
        assert entry.logits is not None
        return DecodeStepOutput(
            logits=entry.logits,
            early_logits=entry.early_logits,
            final_hidden=entry.final_hidden,
            early_hidden=entry.early_hidden,
        )
