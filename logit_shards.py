"""Compact binary zstd-compressed offline teacher top-K logit shards and streaming reader.

Binary format (inside a standard zstd frame, `.zst`):
  1. Fixed little-endian header (52 bytes):
       magic                : 8s     = b"LEKDLOG1"
       version              : uint32 = 1
       vocab_size           : uint32 (e.g. 248320)
       top_k                : uint16 (e.g. 8)
       stride               : uint16 (1 or 2)
       seq_len              : uint32 (e.g. 1024 or 2048)
       num_seqs             : uint64
       num_tokens           : uint64 (= num_seqs * seq_len)
       num_logit_positions  : uint64 (= num_seqs * ceil(seq_len / stride))
       teacher_len          : uint16 (UTF-8 byte length of teacher name)
       flags                : uint16 (bit 0 = explicit target_ids stored)
  2. Teacher name: `teacher_len` UTF-8 bytes.
  3. Token payload:
       - flags & 1 == 0 (contiguous pretrain shards, default):
           int32[num_seqs, seq_len + 1]  -> input_ids = tok[:, :-1], target_ids = tok[:, 1:]
       - flags & 1 == 1 (explicit targets, e.g. SFT with -100 masks):
           int32[num_seqs, seq_len] input_ids + int32[num_seqs, seq_len] target_ids
  4. Top-K token IDs:
       int32[num_logit_positions, top_k]
  5. Top-K teacher log-probabilities:
       float16[num_logit_positions, top_k]

Uses `zstandard` when installed, with transparent fallback to the `zstd` CLI binary so
shards are always standard `.zst` frames compatible with `zstd -d`.
"""

from __future__ import annotations

import bisect
import hashlib
import hmac
import json
import math
import os
import queue
import random
import shutil
import struct
import subprocess
import threading
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

try:
    import zstandard as _zstd
except Exception:
    _zstd = None

MAGIC = b"LEKDLOG1"
FORMAT_VERSION = 1
FORMAT_VERSION_V2 = 2
FORMAT_VERSION_V3 = 3
SUPPORTED_VERSIONS = (FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3)
HEADER_STRUCT = struct.Struct("<8sIIHHIQQQHH")
assert HEADER_STRUCT.size == 52
HEADER_LOGZ_TEMP_STRUCT = struct.Struct("<f")
assert HEADER_LOGZ_TEMP_STRUCT.size == 4

FLAG_EXPLICIT_TARGETS = 1 << 0
FLAG_HAS_LOGZ = 1 << 1
FLAG_GOLD_INCLUDED = 1 << 2
FLAG_COMPACT_STRIDE2 = 1 << 3
FLAG_LOGZ_FP32 = 1 << 4
FLAG_HAS_LOGZ_TEMP = 1 << 5

# RFC 8878 standard Zstd skippable frame carrying a block-level seek index so
# `_ShardChunkReader` can jump directly to each region/sequence block in O(1)
# with 0 prefix-skip bytes (1.0x decode amp instead of 1.72-2.70x), while every
# standard zstd decompressor (`zstd -d`, `read_logit_shard`) transparently skips it.
ZSTD_SKIPPABLE_MAGIC = 0x184D2A5E
BLOCK_INDEX_MAGIC = b"LEKDIDX1"
BLOCK_INDEX_FOOTER_MAGIC = b"LEKDFTR1"  # legacy v1 index (no digest; untrusted -> legacy scan)
BLOCK_INDEX_FOOTER_MAGIC_V2 = b"LEKDFTR2"  # authenticated v2 index (sha256 digest)
BLOCK_INDEX_VERSION = 2
BLOCK_INDEX_DIGEST_SIZE = 32
BLOCK_INDEX_HEADER_STRUCT = struct.Struct("<8sIIII")
BLOCK_INDEX_ENTRY_STRUCT = struct.Struct("<QQQ")
BLOCK_INDEX_FOOTER_STRUCT = struct.Struct("<Q8s")
DEFAULT_INDEX_BLOCK_BYTES = 2 * 1024 * 1024

DEFAULT_VOCAB_SIZE = 248320
# Recommended extraction width (swarm post #6 p5 / post #44 rank 6): k=16 keeps the
# bucketed-KL lower-bound gap small at ~26 GB/1B tok with stride=2. Explicit --top-k
# overrides (and existing shards with their own header top_k) are unaffected.
DEFAULT_TOP_K = 16


def has_zstandard() -> bool:
    return _zstd is not None


def _zstd_compress_bytes(raw: bytes | memoryview, level: int = 1, threads: int = 0) -> bytes:
    if _zstd is not None:
        eff_threads = -1 if int(threads) == 0 else int(threads)
        # write_checksum=True embeds a xxHash-64 content checksum in every frame so
        # silent bit-flips / truncated writes are caught at decompression time
        # (zstandard verifies frame checksums and raises on mismatch).
        cctx = _zstd.ZstdCompressor(level=int(level), threads=eff_threads, write_checksum=True)
        return cctx.compress(raw)
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError(
            "Neither Python 'zstandard' nor 'zstd' CLI is available. "
            "Install `pip install zstandard` or `apt install zstd`."
        )
    cmd = [zstd_bin, f"-{int(level)}", "-q", "-c", f"-T{max(0, int(threads))}"]
    proc = subprocess.run(cmd, input=bytes(raw), capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"zstd compression failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _zstd_decompress_bytes(compressed: bytes) -> bytes:
    if _zstd is not None:
        dctx = _zstd.ZstdDecompressor()
        # Always read across concatenated frames: dctx.decompress() and a plain
        # stream_reader both stop at the end of frame 0, silently truncating
        # multi-frame .zst payloads. read_across_frames=True decodes every frame.
        with dctx.stream_reader(compressed, read_across_frames=True) as reader:
            return reader.read()
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError(
            "Neither Python 'zstandard' nor 'zstd' CLI is available. "
            "Install `pip install zstandard` or `apt install zstd`."
        )
    proc = subprocess.run([zstd_bin, "-d", "-q", "-c"], input=compressed, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"zstd decompression failed (rc={proc.returncode}): {err}")
    return proc.stdout


def logit_positions_per_seq(seq_len: int, stride: int) -> int:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if stride not in (1, 2):
        raise ValueError(f"stride must be 1 or 2, got {stride}")
    return (seq_len + stride - 1) // stride


@dataclass(frozen=True)
class LogitShardHeader:
    magic: bytes
    version: int
    teacher: str
    vocab_size: int
    top_k: int
    stride: int
    seq_len: int
    num_seqs: int
    num_tokens: int
    num_logit_positions: int
    flags: int = 0
    logz_temperature: Optional[float] = None

    @property
    def teacher_id(self) -> str:
        return self.teacher

    @property
    def explicit_targets(self) -> bool:
        return bool(self.flags & FLAG_EXPLICIT_TARGETS)

    @property
    def has_logz(self) -> bool:
        return bool(self.flags & FLAG_HAS_LOGZ)

    @property
    def gold_included(self) -> bool:
        return bool(self.flags & FLAG_GOLD_INCLUDED)

    @property
    def compact_stride2(self) -> bool:
        return bool(self.flags & FLAG_COMPACT_STRIDE2)

    @property
    def logz_fp32(self) -> bool:
        return bool(self.flags & FLAG_LOGZ_FP32)

    @property
    def has_logz_temperature(self) -> bool:
        return (
            bool(self.flags & FLAG_HAS_LOGZ_TEMP)
            or self.version >= FORMAT_VERSION_V3
            or (self.logz_temperature is not None)
        )

    @property
    def logz_dtype(self) -> str:
        return "<f4" if self.logz_fp32 else "<f2"

    @property
    def logz_itemsize(self) -> int:
        return 4 if self.logz_fp32 else 2

    def header_byte_size(self) -> int:
        ext = HEADER_LOGZ_TEMP_STRUCT.size if self.has_logz_temperature else 0
        return HEADER_STRUCT.size + len(self.teacher.encode("utf-8")) + ext

    @property
    def logit_steps(self) -> int:
        return logit_positions_per_seq(self.seq_len, self.stride)

    def validate(self) -> None:
        if self.magic != MAGIC:
            raise ValueError(f"Invalid logit shard magic: {self.magic!r} (expected {MAGIC!r})")
        if self.version not in SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported logit shard version: {self.version} (expected one of {SUPPORTED_VERSIONS})"
            )
        if self.vocab_size <= 0:
            raise ValueError(f"Invalid vocab_size: {self.vocab_size}")
        if self.top_k <= 0:
            raise ValueError(f"Invalid top_k: {self.top_k}")
        if self.stride not in (1, 2):
            raise ValueError(f"Invalid stride: {self.stride} (must be 1 or 2)")
        if self.seq_len <= 0:
            raise ValueError(f"Invalid seq_len: {self.seq_len}")
        if self.num_seqs < 0:
            raise ValueError(f"Invalid num_seqs: {self.num_seqs}")
        if self.logz_fp32 and not self.has_logz:
            raise ValueError("Invalid logit shard flags: FLAG_LOGZ_FP32 requires FLAG_HAS_LOGZ")
        if self.logz_temperature is not None:
            t_val = float(self.logz_temperature)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(
                    f"Invalid header logz_temperature: {self.logz_temperature!r} (must be finite and > 0)"
                )
        expected_tokens = self.num_seqs * self.seq_len
        if self.num_tokens != expected_tokens:
            raise ValueError(
                f"Header num_tokens mismatch: {self.num_tokens} != num_seqs({self.num_seqs}) * seq_len({self.seq_len})"
            )
        expected_pos = self.num_seqs * logit_positions_per_seq(self.seq_len, self.stride)
        if self.num_logit_positions != expected_pos:
            raise ValueError(
                f"Header num_logit_positions mismatch: {self.num_logit_positions} != {expected_pos}"
            )

    def pack(self) -> bytes:
        self.validate()
        teacher_bytes = self.teacher.encode("utf-8")
        if len(teacher_bytes) > 65535:
            raise ValueError(f"Teacher name too long ({len(teacher_bytes)} bytes)")
        has_ext = self.has_logz_temperature
        pack_flags = self.flags | (
            FLAG_HAS_LOGZ_TEMP if (has_ext and self.version < FORMAT_VERSION_V3) else 0
        )
        fixed = HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.vocab_size,
            self.top_k,
            self.stride,
            self.seq_len,
            self.num_seqs,
            self.num_tokens,
            self.num_logit_positions,
            len(teacher_bytes),
            pack_flags,
        )
        if has_ext:
            temp_f = float(self.logz_temperature) if self.logz_temperature is not None else 0.0
            return fixed + teacher_bytes + HEADER_LOGZ_TEMP_STRUCT.pack(temp_f)
        return fixed + teacher_bytes

    @classmethod
    def unpack(cls, buf: bytes | memoryview) -> tuple["LogitShardHeader", int]:
        if len(buf) < HEADER_STRUCT.size:
            raise ValueError(
                f"Truncated logit shard header: {len(buf)} bytes < {HEADER_STRUCT.size}"
            )
        (
            magic,
            version,
            vocab_size,
            top_k,
            stride,
            seq_len,
            num_seqs,
            num_tokens,
            num_logit_positions,
            teacher_len,
            flags,
        ) = HEADER_STRUCT.unpack_from(buf, 0)
        end = HEADER_STRUCT.size + teacher_len
        if len(buf) < end:
            raise ValueError(
                f"Truncated teacher string in logit shard header: need {end} bytes, got {len(buf)}"
            )
        teacher = bytes(buf[HEADER_STRUCT.size : end]).decode("utf-8")
        logz_temperature: Optional[float] = None
        if version >= FORMAT_VERSION_V3 or bool(flags & FLAG_HAS_LOGZ_TEMP):
            ext_end = end + HEADER_LOGZ_TEMP_STRUCT.size
            if len(buf) < ext_end:
                raise ValueError(
                    f"Truncated logz_temperature extension in logit shard header: "
                    f"need {ext_end} bytes, got {len(buf)}"
                )
            (raw_temp,) = HEADER_LOGZ_TEMP_STRUCT.unpack_from(buf, end)
            end = ext_end
            if math.isfinite(raw_temp) and raw_temp > 0.0:
                logz_temperature = float(raw_temp)
        hdr = cls(
            magic=magic,
            version=version,
            teacher=teacher,
            vocab_size=vocab_size,
            top_k=top_k,
            stride=stride,
            seq_len=seq_len,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            num_logit_positions=num_logit_positions,
            flags=flags,
            logz_temperature=logz_temperature,
        )
        hdr.validate()
        return hdr, end


@dataclass
class LogitShardData:
    header: LogitShardHeader
    input_ids: np.ndarray        # int32 [num_seqs, seq_len]
    target_ids: np.ndarray       # int32 [num_seqs, seq_len]
    topk_ids: np.ndarray         # int32 [num_seqs, logit_steps, top_k]
    topk_logprobs: np.ndarray    # float16 [num_seqs, logit_steps, top_k]
    topk_logz: Optional[np.ndarray] = None  # optional v2 float16 [num_seqs, logit_steps]
    _raw_buf: Optional[bytes] = field(default=None, repr=False, compare=False)


def _normalize_write_arrays(
    input_ids: np.ndarray | torch.Tensor,
    topk_ids: np.ndarray | torch.Tensor,
    topk_logprobs: np.ndarray | torch.Tensor,
    *,
    target_ids: Optional[np.ndarray | torch.Tensor] = None,
    tokens: Optional[np.ndarray | torch.Tensor] = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    stride: int = 1,
    force_explicit_targets: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, int, int, int, int]:
    """Validate and normalize arrays into contiguous int32 / float16 numpy buffers."""
    def _to_np(arr: np.ndarray | torch.Tensor, dtype: Any) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        return np.ascontiguousarray(arr, dtype=dtype)

    if tokens is not None:
        tok_np = _to_np(tokens, np.int32)
        if tok_np.ndim != 2 or tok_np.shape[1] < 2:
            raise ValueError(f"tokens must have shape (num_seqs, seq_len + 1), got {tok_np.shape}")
        num_seqs, seq_len_plus_1 = tok_np.shape
        seq_len = seq_len_plus_1 - 1
        if force_explicit_targets:
            # P1-12 / P2-24: always store explicit (input_ids, target_ids) pairs so
            # mixed SFT shards keep FLAG_EXPLICIT_TARGETS when concatenated (the
            # auto-compaction below would otherwise flip uniform rows to the
            # non-explicit token layout and break reader compatibility).
            tok_primary = np.ascontiguousarray(tok_np[:, :-1])
            tok_secondary = np.ascontiguousarray(tok_np[:, 1:])
            flags = FLAG_EXPLICIT_TARGETS
        else:
            flags = 0
            tok_primary = tok_np
            tok_secondary = None
    else:
        in_np = _to_np(input_ids, np.int32)
        if in_np.ndim != 2 or in_np.shape[1] < 1:
            raise ValueError(f"input_ids must have shape (num_seqs, seq_len), got {in_np.shape}")
        num_seqs, seq_len = in_np.shape
        if target_ids is None:
            raise ValueError("Either `tokens` (N, T+1) or both `input_ids` and `target_ids` must be provided")
        tgt_np = _to_np(target_ids, np.int32)
        if tgt_np.shape != in_np.shape:
            raise ValueError(f"target_ids shape {tgt_np.shape} != input_ids shape {in_np.shape}")
        if force_explicit_targets:
            tok_primary = np.ascontiguousarray(in_np)
            tok_secondary = np.ascontiguousarray(tgt_np)
            flags = FLAG_EXPLICIT_TARGETS
        # Pack compactly as (N, T+1) when target_ids == shifted input_ids without ignore masks.
        elif num_seqs == 0:
            # [P3] Empty shard guard: avoid zero-size min() and write a valid empty shard.
            tok_primary = np.empty((0, seq_len + 1), dtype=np.int32)
            tok_secondary = None
            flags = 0
        elif seq_len >= 2 and np.array_equal(tgt_np[:, :-1], in_np[:, 1:]) and int(tgt_np[:, -1].min()) >= 0:
            tok_primary = np.empty((num_seqs, seq_len + 1), dtype=np.int32)
            tok_primary[:, :-1] = in_np
            tok_primary[:, -1] = tgt_np[:, -1]
            tok_secondary = None
            flags = 0
        else:
            tok_primary = in_np
            tok_secondary = tgt_np
            flags = FLAG_EXPLICIT_TARGETS

    lsteps = logit_positions_per_seq(seq_len, stride)
    expected_pos = num_seqs * lsteps

    ids_np = _to_np(topk_ids, np.int32)
    lp_np = _to_np(topk_logprobs, np.float16)
    # [P1-17] Never publish non-finite log-probs (including finite inputs that
    # underflowed to fp16 -inf): fail loudly before any tmp file is written.
    if lp_np.size > 0 and not bool(np.isfinite(lp_np).all()):
        raise ValueError(
            "topk_logprobs contains non-finite values after float16 cast; refusing to publish corrupt shard"
        )

    if ids_np.ndim == 3:
        if ids_np.shape[0] != num_seqs or ids_np.shape[1] != lsteps:
            raise ValueError(
                f"topk_ids shape {ids_np.shape} does not match (num_seqs={num_seqs}, logit_steps={lsteps}, K)"
            )
        top_k = ids_np.shape[2]
        ids_np = ids_np.reshape(expected_pos, top_k)
    elif ids_np.ndim == 2:
        if ids_np.shape[0] != expected_pos:
            raise ValueError(
                f"topk_ids shape {ids_np.shape} does not match (num_logit_positions={expected_pos}, K)"
            )
        top_k = ids_np.shape[1]
    else:
        raise ValueError(f"topk_ids must be 2D or 3D, got shape {ids_np.shape}")

    if lp_np.ndim == 3:
        if lp_np.shape[0] != num_seqs or lp_np.shape[1] != lsteps:
            raise ValueError(
                f"topk_logprobs shape {lp_np.shape} does not match (num_seqs={num_seqs}, logit_steps={lsteps}, K)"
            )
        lp_np = lp_np.reshape(expected_pos, lp_np.shape[2])
    if lp_np.shape != ids_np.shape:
        raise ValueError(f"topk_logprobs shape {lp_np.shape} != topk_ids shape {ids_np.shape}")

    if expected_pos > 0 and top_k > 0:
        min_id = int(ids_np.min())
        max_id = int(ids_np.max())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"topk_ids out of range [0, {vocab_size}): min={min_id}, max={max_id}"
            )

    return tok_primary, tok_secondary, ids_np, lp_np, num_seqs, seq_len, top_k, flags


def _prepare_logit_shard_parts(
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    stride: int = 1,
    topk_ids: np.ndarray | torch.Tensor,
    topk_logprobs: np.ndarray | torch.Tensor,
    tokens: Optional[np.ndarray | torch.Tensor] = None,
    input_ids: Optional[np.ndarray | torch.Tensor] = None,
    target_ids: Optional[np.ndarray | torch.Tensor] = None,
    topk_logz: Optional[np.ndarray | torch.Tensor] = None,
    gold_included: bool = False,
    compact_stride2: bool = False,
    version: Optional[int] = None,
    force_explicit_targets: bool = False,
    logz_fp32: bool = False,
    logz_temperature: Optional[float] = None,
) -> tuple[LogitShardHeader, list[bytes | memoryview], int]:
    """Validate arrays and build zero-copy byte/memoryview parts for streaming write."""
    tok_primary, tok_secondary, ids_np, lp_np, num_seqs, seq_len, top_k, flags = (
        _normalize_write_arrays(
            input_ids=input_ids if input_ids is not None else np.empty((0, 0), dtype=np.int32),
            target_ids=target_ids,
            tokens=tokens,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
            vocab_size=vocab_size,
            stride=stride,
            force_explicit_targets=bool(force_explicit_targets),
        )
    )
    lsteps = logit_positions_per_seq(seq_len, stride)
    expected_pos = num_seqs * lsteps

    eff_logz_temp: Optional[float] = None
    if logz_temperature is not None:
        eff_logz_temp = float(logz_temperature)
        if not math.isfinite(eff_logz_temp) or eff_logz_temp <= 0.0:
            raise ValueError(
                f"logz_temperature must be finite and > 0, got {logz_temperature!r}"
            )

    logz_np: Optional[np.ndarray] = None
    if topk_logz is not None:
        arr = topk_logz.detach().cpu().numpy() if isinstance(topk_logz, torch.Tensor) else topk_logz
        lz_dtype = np.float32 if bool(logz_fp32) else np.float16
        logz_np = np.ascontiguousarray(arr, dtype=lz_dtype)
        if logz_np.size > 0 and not bool(np.isfinite(logz_np).all()):
            dtype_name = "float32" if bool(logz_fp32) else "float16"
            raise ValueError(
                f"topk_logz contains non-finite values after {dtype_name} cast; refusing to publish corrupt shard"
            )
        if logz_np.ndim == 2:
            if logz_np.shape != (num_seqs, lsteps):
                raise ValueError(
                    f"topk_logz shape {logz_np.shape} != (num_seqs={num_seqs}, logit_steps={lsteps})"
                )
            logz_np = logz_np.reshape(expected_pos)
        elif logz_np.ndim == 1:
            if logz_np.shape != (expected_pos,):
                raise ValueError(
                    f"topk_logz shape {logz_np.shape} != (num_logit_positions={expected_pos},)"
                )
        else:
            raise ValueError(f"topk_logz must be 1D or 2D, got shape {logz_np.shape}")
        flags |= FLAG_HAS_LOGZ
        if bool(logz_fp32):
            flags |= FLAG_LOGZ_FP32
    elif bool(logz_fp32):
        raise ValueError("logz_fp32=True requires topk_logz to be provided")

    if eff_logz_temp is not None:
        flags |= FLAG_HAS_LOGZ_TEMP

    if gold_included:
        flags |= FLAG_GOLD_INCLUDED
    if compact_stride2 and stride == 2:
        flags |= FLAG_COMPACT_STRIDE2

    has_v3_features = bool(flags & FLAG_LOGZ_FP32)
    has_v2_features = bool(
        flags & (FLAG_HAS_LOGZ | FLAG_GOLD_INCLUDED | FLAG_COMPACT_STRIDE2 | FLAG_HAS_LOGZ_TEMP)
    )
    if version is not None:
        eff_version = int(version)
    elif has_v3_features:
        eff_version = FORMAT_VERSION_V3
    elif has_v2_features:
        eff_version = FORMAT_VERSION_V2
    else:
        eff_version = FORMAT_VERSION
    if eff_version == FORMAT_VERSION and (has_v2_features or has_v3_features):
        raise ValueError(
            "v2/v3 flags (topk_logz, logz_fp32, logz_temperature, gold_included, compact_stride2) require version >= 2"
        )

    hdr = LogitShardHeader(
        magic=MAGIC,
        version=eff_version,
        teacher=str(teacher),
        vocab_size=int(vocab_size),
        top_k=int(top_k),
        stride=int(stride),
        seq_len=int(seq_len),
        num_seqs=int(num_seqs),
        num_tokens=int(num_seqs * seq_len),
        num_logit_positions=int(expected_pos),
        flags=flags,
        logz_temperature=eff_logz_temp,
    )
    def _part_bytes(arr: np.ndarray) -> bytes | memoryview:
        # [P3] zero-sequence shards have empty arrays whose memoryview cannot be
        # cast with a zero dimension; use an empty bytes part instead.
        if arr.size == 0:
            return b""
        return memoryview(arr).cast("B")

    parts: list[bytes | memoryview] = [hdr.pack(), _part_bytes(tok_primary)]
    if tok_secondary is not None:
        parts.append(_part_bytes(tok_secondary))
    parts.append(_part_bytes(ids_np))
    parts.append(_part_bytes(lp_np))
    if logz_np is not None:
        parts.append(_part_bytes(logz_np))
    total_raw = sum(len(p) for p in parts)
    return hdr, parts, total_raw


def serialize_logit_shard(
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    stride: int = 1,
    topk_ids: np.ndarray | torch.Tensor,
    topk_logprobs: np.ndarray | torch.Tensor,
    tokens: Optional[np.ndarray | torch.Tensor] = None,
    input_ids: Optional[np.ndarray | torch.Tensor] = None,
    target_ids: Optional[np.ndarray | torch.Tensor] = None,
    topk_logz: Optional[np.ndarray | torch.Tensor] = None,
    gold_included: bool = False,
    compact_stride2: bool = False,
    version: Optional[int] = None,
    force_explicit_targets: bool = False,
    logz_fp32: bool = False,
    logz_temperature: Optional[float] = None,
) -> tuple[LogitShardHeader, bytes]:
    """Pack header and arrays into a single uncompressed binary buffer (v1, v2, or v3)."""
    hdr, parts, _ = _prepare_logit_shard_parts(
        teacher=teacher,
        vocab_size=vocab_size,
        stride=stride,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        tokens=tokens,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_logz=topk_logz,
        gold_included=gold_included,
        compact_stride2=compact_stride2,
        version=version,
        force_explicit_targets=bool(force_explicit_targets),
        logz_fp32=bool(logz_fp32),
        logz_temperature=logz_temperature,
    )
    return hdr, b"".join(parts)


class _HashingFileWriter:
    """Thin file wrapper that computes incremental SHA-256 and byte count during streaming write."""

    def __init__(self, f: Any) -> None:
        self._f = f
        self._hasher = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        n = self._f.write(data)
        self._hasher.update(data)
        self.bytes_written += len(data)
        return n

    def flush(self) -> None:
        self._f.flush()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


def _pack_block_index_skippable_frame(
    entries: list[tuple[int, int, int]],
    num_regions: int,
) -> bytes:
    """Serialize an authenticated block seek index inside an RFC 8878 Zstd skippable frame.

    [P0-8] The index payload is bound to a SHA-256 digest over its header+entries so
    any corrupted `comp_off` / `raw_off` / `raw_sz` (e.g. pointing a region at another
    region's zstd frame) is rejected on read and the reader safely falls back to the
    legacy linear scan instead of silently returning wrong shard data.
    """
    header = BLOCK_INDEX_HEADER_STRUCT.pack(
        BLOCK_INDEX_MAGIC, BLOCK_INDEX_VERSION, int(num_regions), len(entries), 0
    )
    body = b"".join(
        BLOCK_INDEX_ENTRY_STRUCT.pack(int(raw_off), int(comp_off), int(raw_sz))
        for raw_off, comp_off, raw_sz in entries
    )
    digest = hashlib.sha256(header + body).digest()
    payload_len = (
        len(header) + len(body) + len(digest) + BLOCK_INDEX_FOOTER_STRUCT.size
    )
    footer = BLOCK_INDEX_FOOTER_STRUCT.pack(payload_len, BLOCK_INDEX_FOOTER_MAGIC_V2)
    skippable_hdr = struct.pack("<II", ZSTD_SKIPPABLE_MAGIC, payload_len)
    return skippable_hdr + header + body + digest + footer


def _read_block_index(path: Path) -> Optional[list[tuple[int, int, int]]]:
    """Read trailing RFC 8878 skippable-frame block index from a `.zst` shard, if present.

    Returns a sorted list of `(raw_offset, comp_offset, raw_size)` entries, or `None`
    for legacy single-frame shards or any index that fails structural / digest
    validation (caller then falls back to the legacy linear scan, which is always
    safe because it decodes from byte 0). Legacy v1 indexes without a digest are
    treated as untrusted and also fall back to the linear scan.
    """
    try:
        file_size = path.stat().st_size
        min_size = 8 + BLOCK_INDEX_HEADER_STRUCT.size + BLOCK_INDEX_FOOTER_STRUCT.size
        if file_size < min_size:
            return None
        with path.open("rb") as f:
            f.seek(file_size - BLOCK_INDEX_FOOTER_STRUCT.size)
            ftr_bytes = f.read(BLOCK_INDEX_FOOTER_STRUCT.size)
            if len(ftr_bytes) != BLOCK_INDEX_FOOTER_STRUCT.size:
                return None
            payload_len, ftr_magic = BLOCK_INDEX_FOOTER_STRUCT.unpack(ftr_bytes)
            if ftr_magic != BLOCK_INDEX_FOOTER_MAGIC_V2:
                # Legacy v1 / unknown footer: unauthenticated, fall back to linear scan.
                return None
            frame_total = 8 + int(payload_len)
            if payload_len < BLOCK_INDEX_HEADER_STRUCT.size + BLOCK_INDEX_DIGEST_SIZE + BLOCK_INDEX_FOOTER_STRUCT.size:
                return None
            if frame_total > file_size:
                return None
            f.seek(file_size - frame_total)
            skip_hdr = f.read(8)
            if len(skip_hdr) != 8:
                return None
            skip_magic, skip_sz = struct.unpack("<II", skip_hdr)
            if skip_magic != ZSTD_SKIPPABLE_MAGIC or int(skip_sz) != int(payload_len):
                return None
            payload = f.read(int(payload_len))
            if len(payload) != int(payload_len):
                return None
        idx_magic, idx_ver, _num_regions, num_entries, _reserved = (
            BLOCK_INDEX_HEADER_STRUCT.unpack_from(payload, 0)
        )
        if idx_magic != BLOCK_INDEX_MAGIC or idx_ver != BLOCK_INDEX_VERSION:
            return None
        body_len = int(num_entries) * BLOCK_INDEX_ENTRY_STRUCT.size
        expected_len = (
            BLOCK_INDEX_HEADER_STRUCT.size
            + body_len
            + BLOCK_INDEX_DIGEST_SIZE
            + BLOCK_INDEX_FOOTER_STRUCT.size
        )
        if expected_len != int(payload_len):
            return None
        body_end = BLOCK_INDEX_HEADER_STRUCT.size + body_len
        stored_digest = payload[body_end : body_end + BLOCK_INDEX_DIGEST_SIZE]
        calc_digest = hashlib.sha256(payload[:body_end]).digest()
        if not hmac.compare_digest(stored_digest, calc_digest):
            return None
        entries: list[tuple[int, int, int]] = []
        off = BLOCK_INDEX_HEADER_STRUCT.size
        prev_raw = -1
        prev_sz = 0
        prev_comp = -1
        for i in range(int(num_entries)):
            raw_off, comp_off, raw_sz = BLOCK_INDEX_ENTRY_STRUCT.unpack_from(payload, off)
            off += BLOCK_INDEX_ENTRY_STRUCT.size
            raw_off = int(raw_off)
            comp_off = int(comp_off)
            raw_sz = int(raw_sz)
            if raw_sz <= 0 or comp_off < 0 or comp_off >= file_size:
                return None
            if i == 0:
                if raw_off != 0 or comp_off != 0:
                    return None
            else:
                if raw_off != prev_raw + prev_sz:
                    return None
                if comp_off <= prev_comp:
                    return None
            prev_raw = raw_off
            prev_sz = raw_sz
            prev_comp = comp_off
            entries.append((raw_off, comp_off, raw_sz))
        return entries
    except OSError:
        return None


def _lookup_block_index(
    entries: list[tuple[int, int, int]],
    raw_offset: int,
) -> Optional[tuple[int, int, int]]:
    """Binary-search block index for the latest block with `block.raw_offset <= raw_offset`."""
    if not entries:
        return None
    target = int(raw_offset)
    # Find rightmost entry whose raw_offset <= target.
    lo = 0
    hi = len(entries)
    while lo < hi:
        mid = (lo + hi) // 2
        if entries[mid][0] <= target:
            lo = mid + 1
        else:
            hi = mid
    idx = lo - 1
    if idx < 0:
        return None
    return entries[idx]


def write_logit_shard_with_sha256(
    path: str | Path,
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    stride: int = 1,
    topk_ids: np.ndarray | torch.Tensor,
    topk_logprobs: np.ndarray | torch.Tensor,
    tokens: Optional[np.ndarray | torch.Tensor] = None,
    input_ids: Optional[np.ndarray | torch.Tensor] = None,
    target_ids: Optional[np.ndarray | torch.Tensor] = None,
    topk_logz: Optional[np.ndarray | torch.Tensor] = None,
    gold_included: bool = False,
    compact_stride2: bool = False,
    version: Optional[int] = None,
    zstd_level: int = 1,
    zstd_threads: int = 0,
    index_block_bytes: int = DEFAULT_INDEX_BLOCK_BYTES,
    force_explicit_targets: bool = False,
    logz_fp32: bool = False,
    logz_temperature: Optional[float] = None,
) -> tuple[LogitShardHeader, int, int, str]:
    """Stream-compress and atomically write a `.zst` logit shard (`*.tmp -> *.zst`).

    Writes independent zstd frames per header/region-block plus a trailing RFC 8878
    skippable-frame block index (when `zstandard` is available and `index_block_bytes > 0`)
    so `_ShardChunkReader` jumps directly to every region/sequence block with 0 prefix-skip
    bytes while remaining 100% transparent to `zstd -d` and legacy readers.
    Avoids multi-GB `.tobytes()` / `b"".join()` copies and computes SHA-256 incrementally
    without re-reading the compressed shard from disk.
    Returns `(header, uncompressed_bytes, compressed_bytes, sha256_hex)`.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr, parts, total_raw = _prepare_logit_shard_parts(
        teacher=teacher,
        vocab_size=vocab_size,
        stride=stride,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        tokens=tokens,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_logz=topk_logz,
        gold_included=gold_included,
        compact_stride2=compact_stride2,
        version=version,
        force_explicit_targets=bool(force_explicit_targets),
        logz_fp32=bool(logz_fp32),
        logz_temperature=logz_temperature,
    )
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        if _zstd is not None:
            eff_threads = -1 if int(zstd_threads) == 0 else int(zstd_threads)
            # write_checksum=True: per-frame xxHash-64 content checksum, verified by
            # every reader at decompression time (catches silent bit-flips).
            cctx = _zstd.ZstdCompressor(level=int(zstd_level), threads=eff_threads, write_checksum=True)
            blk_bytes = int(index_block_bytes)
            with tmp.open("wb") as raw_f:
                hw = _HashingFileWriter(raw_f)
                if blk_bytes > 0:
                    entries: list[tuple[int, int, int]] = []
                    cur_raw = 0
                    num_seqs = int(hdr.num_seqs)
                    for part_idx, part in enumerate(parts):
                        plen = len(part)
                        if plen == 0:
                            continue
                        if part_idx == 0:
                            # Header frame.
                            comp_off = hw.bytes_written
                            with cctx.stream_writer(hw, size=plen, closefd=False) as zw:
                                zw.write(part)
                            entries.append((cur_raw, comp_off, plen))
                            cur_raw += plen
                        else:
                            # Sequence-aligned independent zstd frames per region block.
                            per_seq = (plen // num_seqs) if (num_seqs > 0 and (plen % num_seqs) == 0) else 0
                            if per_seq > 0:
                                step = max(per_seq, (blk_bytes // per_seq) * per_seq)
                            else:
                                step = blk_bytes
                            mv_part = memoryview(part) if not isinstance(part, memoryview) else part
                            off = 0
                            while off < plen:
                                end = min(off + step, plen)
                                blk = mv_part[off:end]
                                comp_off = hw.bytes_written
                                with cctx.stream_writer(hw, size=len(blk), closefd=False) as zw:
                                    zw.write(blk)
                                entries.append((cur_raw, comp_off, len(blk)))
                                cur_raw += len(blk)
                                off = end
                    skippable = _pack_block_index_skippable_frame(entries, num_regions=max(0, len(parts) - 1))
                    hw.write(skippable)
                else:
                    with cctx.stream_writer(hw, size=total_raw, closefd=False) as zw:
                        for part in parts:
                            if len(part) > 0:
                                zw.write(part)
                raw_f.flush()
                os.fsync(raw_f.fileno())
                comp_sz = hw.bytes_written
                sha256_hex = hw.hexdigest()
        else:
            compressed = _zstd_compress_bytes(b"".join(parts), level=zstd_level, threads=zstd_threads)
            sha256_hex = hashlib.sha256(compressed).hexdigest()
            comp_sz = len(compressed)
            with tmp.open("wb") as f:
                f.write(compressed)
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return hdr, total_raw, comp_sz, sha256_hex


def write_logit_shard(
    path: str | Path,
    *,
    teacher: str,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    stride: int = 1,
    topk_ids: np.ndarray | torch.Tensor,
    topk_logprobs: np.ndarray | torch.Tensor,
    tokens: Optional[np.ndarray | torch.Tensor] = None,
    input_ids: Optional[np.ndarray | torch.Tensor] = None,
    target_ids: Optional[np.ndarray | torch.Tensor] = None,
    topk_logz: Optional[np.ndarray | torch.Tensor] = None,
    gold_included: bool = False,
    compact_stride2: bool = False,
    version: Optional[int] = None,
    zstd_level: int = 1,
    zstd_threads: int = 0,
    index_block_bytes: int = DEFAULT_INDEX_BLOCK_BYTES,
    force_explicit_targets: bool = False,
    logz_fp32: bool = False,
    logz_temperature: Optional[float] = None,
) -> tuple[LogitShardHeader, int, int]:
    """Compress and atomically write a `.zst` logit shard (`*.tmp -> *.zst`).

    Returns `(header, uncompressed_bytes, compressed_bytes)`.
    """
    hdr, raw_sz, comp_sz, _ = write_logit_shard_with_sha256(
        path,
        teacher=teacher,
        vocab_size=vocab_size,
        stride=stride,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        tokens=tokens,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_logz=topk_logz,
        gold_included=gold_included,
        compact_stride2=compact_stride2,
        version=version,
        zstd_level=zstd_level,
        zstd_threads=zstd_threads,
        index_block_bytes=index_block_bytes,
        force_explicit_targets=bool(force_explicit_targets),
        logz_fp32=bool(logz_fp32),
        logz_temperature=logz_temperature,
    )
    return hdr, raw_sz, comp_sz


def read_logit_shard(
    path: str | Path,
    *,
    validate_values: bool = False,
) -> LogitShardData:
    """Decompress and validate a `.zst` logit shard into numpy arrays."""
    p = Path(path)
    compressed = p.read_bytes()
    if not compressed:
        raise ValueError(f"Empty logit shard file: {p}")
    raw = _zstd_decompress_bytes(compressed)
    mv = memoryview(raw)
    hdr, offset = LogitShardHeader.unpack(mv)

    num_seqs = hdr.num_seqs
    seq_len = hdr.seq_len
    lsteps = hdr.logit_steps
    n_pos = hdr.num_logit_positions
    top_k = hdr.top_k

    if hdr.explicit_targets:
        tok_bytes = num_seqs * seq_len * 4 * 2
    else:
        tok_bytes = num_seqs * (seq_len + 1) * 4
    ids_bytes = n_pos * top_k * 4
    lp_bytes = n_pos * top_k * 2
    logz_bytes = (n_pos * hdr.logz_itemsize) if hdr.has_logz else 0
    expected_total = offset + tok_bytes + ids_bytes + lp_bytes + logz_bytes
    if len(raw) != expected_total:
        raise ValueError(
            f"Corrupt logit shard {p}: decompressed size {len(raw)} bytes != expected {expected_total} bytes"
        )

    pos = offset
    if hdr.explicit_targets:
        half = num_seqs * seq_len * 4
        input_ids = np.frombuffer(mv[pos : pos + half], dtype="<i4").reshape(num_seqs, seq_len)
        pos += half
        target_ids = np.frombuffer(mv[pos : pos + half], dtype="<i4").reshape(num_seqs, seq_len)
        pos += half
    else:
        tokens = np.frombuffer(mv[pos : pos + tok_bytes], dtype="<i4").reshape(num_seqs, seq_len + 1)
        input_ids = tokens[:, :-1]
        target_ids = tokens[:, 1:]
        pos += tok_bytes

    topk_ids = np.frombuffer(mv[pos : pos + ids_bytes], dtype="<i4").reshape(num_seqs, lsteps, top_k)
    pos += ids_bytes
    topk_logprobs = np.frombuffer(mv[pos : pos + lp_bytes], dtype="<f2").reshape(num_seqs, lsteps, top_k)
    pos += lp_bytes
    topk_logz: Optional[np.ndarray] = None
    if hdr.has_logz:
        topk_logz = np.frombuffer(mv[pos : pos + logz_bytes], dtype=hdr.logz_dtype).reshape(num_seqs, lsteps)
        pos += logz_bytes

    if validate_values and n_pos > 0 and top_k > 0:
        if int(topk_ids.min()) < 0 or int(topk_ids.max()) >= hdr.vocab_size:
            raise ValueError(f"Corrupt logit shard {p}: topk_ids outside [0, {hdr.vocab_size})")
        if not bool(np.isfinite(topk_logprobs).all()):
            raise ValueError(f"Corrupt logit shard {p}: non-finite values in topk_logprobs")
        if topk_logz is not None and not bool(np.isfinite(topk_logz).all()):
            raise ValueError(f"Corrupt logit shard {p}: non-finite values in topk_logz")

    return LogitShardData(
        header=hdr,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        topk_logz=topk_logz,
        _raw_buf=raw,
    )


def read_logit_shard_header(path: str | Path) -> LogitShardHeader:
    """Read and validate only the header of a `.zst` logit shard."""
    p = Path(path)
    if _zstd is not None:
        dctx = _zstd.ZstdDecompressor()
        with p.open("rb") as f:
            with dctx.stream_reader(f, read_across_frames=True) as reader:
                fixed = reader.read(HEADER_STRUCT.size)
                if len(fixed) < HEADER_STRUCT.size:
                    raise ValueError(f"Truncated logit shard header in {p}")
                unpacked = HEADER_STRUCT.unpack_from(fixed, 0)
                version = unpacked[1]
                teacher_len = unpacked[9]
                flags = unpacked[10]
                ext_len = (
                    HEADER_LOGZ_TEMP_STRUCT.size
                    if (version >= FORMAT_VERSION_V3 or bool(flags & FLAG_HAS_LOGZ_TEMP))
                    else 0
                )
                tail = reader.read(teacher_len + ext_len)
                hdr, _ = LogitShardHeader.unpack(fixed + tail)
                return hdr
    # Fallback when zstandard package is absent: decompress via CLI.
    return read_logit_shard(p).header


class AsyncLogitShardWriter:
    """Background zstd writer thread with atomic `.tmp -> .zst` rename and optional upload hook."""

    def __init__(
        self,
        zstd_level: int = 1,
        zstd_threads: int = 0,
        max_pending: int = 8,
        on_shard_complete: Optional[Callable[[Path, LogitShardHeader, int, int], None]] = None,
    ) -> None:
        self.zstd_level = int(zstd_level)
        self.zstd_threads = int(zstd_threads)
        self.on_shard_complete = on_shard_complete
        self._q: queue.Queue[Optional[dict[str, Any]]] = queue.Queue(maxsize=max(1, int(max_pending)))
        self._error: Optional[BaseException] = None
        self._written: list[tuple[Path, LogitShardHeader, int, int]] = []
        self._sha256_by_path: dict[Path, str] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(
            target=self._worker, name="logit-shard-zstd-writer", daemon=True
        )
        self._thread.start()

    def get_sha256(self, path: Path) -> Optional[str]:
        with self._lock:
            return self._sha256_by_path.get(Path(path))

    def _set_error(self, err: BaseException) -> None:
        with self._lock:
            # [P2-18] Preserve the FIRST error; later failures are ignored.
            if self._error is None:
                self._error = err

    def _raise_if_failed(self) -> None:
        with self._lock:
            err = self._error
        if err is not None:
            raise RuntimeError(f"AsyncLogitShardWriter failed: {err}") from err

    def _drain_queue(self) -> None:
        """Discard queued work, marking each item done so `flush()`/`join()` cannot hang."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return
            self._q.task_done()

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            try:
                path = Path(item["path"])
                hdr, raw_sz, comp_sz, sha256_hex = write_logit_shard_with_sha256(
                    path,
                    teacher=item["teacher"],
                    vocab_size=item["vocab_size"],
                    stride=item["stride"],
                    topk_ids=item["topk_ids"],
                    topk_logprobs=item["topk_logprobs"],
                    tokens=item.get("tokens"),
                    input_ids=item.get("input_ids"),
                    target_ids=item.get("target_ids"),
                    topk_logz=item.get("topk_logz"),
                    gold_included=bool(item.get("gold_included", False)),
                    compact_stride2=bool(item.get("compact_stride2", False)),
                    version=item.get("version"),
                    zstd_level=self.zstd_level,
                    zstd_threads=self.zstd_threads,
                    force_explicit_targets=bool(item.get("force_explicit_targets", False)),
                    logz_fp32=bool(item.get("logz_fp32", False)),
                    logz_temperature=item.get("logz_temperature"),
                )
                with self._lock:
                    self._written.append((path, hdr, raw_sz, comp_sz))
                    self._sha256_by_path[path] = sha256_hex
                if self.on_shard_complete is not None:
                    self.on_shard_complete(path, hdr, raw_sz, comp_sz)
            except BaseException as err:
                # [P2-18] Keep first error, drop the remaining backlog without
                # processing it, and stop the worker so failures surface promptly.
                self._set_error(err)
                self._q.task_done()
                self._drain_queue()
                return
            self._q.task_done()

    def submit(
        self,
        path: str | Path,
        *,
        teacher: str,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        stride: int = 1,
        topk_ids: np.ndarray | torch.Tensor,
        topk_logprobs: np.ndarray | torch.Tensor,
        tokens: Optional[np.ndarray | torch.Tensor] = None,
        input_ids: Optional[np.ndarray | torch.Tensor] = None,
        target_ids: Optional[np.ndarray | torch.Tensor] = None,
        topk_logz: Optional[np.ndarray | torch.Tensor] = None,
        gold_included: bool = False,
        compact_stride2: bool = False,
        version: Optional[int] = None,
        force_explicit_targets: bool = False,
        logz_fp32: bool = False,
        logz_temperature: Optional[float] = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Cannot submit to closed AsyncLogitShardWriter")
        self._raise_if_failed()
        item = {
            "path": Path(path),
            "teacher": teacher,
            "vocab_size": vocab_size,
            "stride": stride,
            "topk_ids": topk_ids,
            "topk_logprobs": topk_logprobs,
            "tokens": tokens,
            "input_ids": input_ids,
            "target_ids": target_ids,
            "topk_logz": topk_logz,
            "gold_included": gold_included,
            "compact_stride2": compact_stride2,
            "version": version,
            "force_explicit_targets": bool(force_explicit_targets),
            "logz_fp32": bool(logz_fp32),
            "logz_temperature": logz_temperature,
        }
        while True:
            try:
                self._q.put(item, timeout=0.05)
                break
            except queue.Full:
                self._raise_if_failed()
        self._raise_if_failed()

    def flush(self) -> None:
        self._raise_if_failed()
        self._q.join()
        self._raise_if_failed()

    @property
    def written_shards(self) -> list[tuple[Path, LogitShardHeader, int, int]]:
        with self._lock:
            return list(self._written)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Stop accepting new work and wake the worker; if the worker already
        # failed it drains/exits on its own, so never block forever on a full queue.
        while self._error is None:
            try:
                self._q.put(None, timeout=0.05)
                break
            except queue.Full:
                continue
        self._thread.join()
        if self._error is not None:
            self._drain_queue()
        self._raise_if_failed()

    def __enter__(self) -> "AsyncLogitShardWriter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def discover_logit_shards(logits_dir: str | Path) -> list[Path]:
    """Discover completed `.zst` logit shards (ignoring `.tmp` partial files)."""
    p = Path(logits_dir)
    if p.is_file() and p.name.endswith(".zst") and ".tmp." not in p.name:
        return [p.resolve()]
    if not p.is_dir():
        raise FileNotFoundError(f"Offline logit shards directory not found: {logits_dir!r}")
    shards = sorted(
        f.resolve()
        for f in p.rglob("*.zst")
        if f.is_file() and ".tmp." not in f.name and not f.name.endswith(".tmp")
    )
    if not shards:
        raise FileNotFoundError(f"No completed .zst logit shards found in {logits_dir!r}")
    return shards


def _shard_identity_keys(shard_paths: list[Path], root: str | Path) -> list[str]:
    """Stable shard identity keys used in checkpoint `data_state` dicts.

    Keys are always the POSIX path relative to the shards root. For flat layouts
    that equals the basename, so existing flat-dir Wave-1 checkpoints stay 100%
    compatible, while subdirectory keys like `domain_a/shard_0000.zst` remain
    permanently stable when another domain is added or deleted across waves.
    """
    root_path = Path(root)
    root_path = root_path if root_path.is_dir() else root_path.parent
    try:
        root_path = root_path.resolve()
    except OSError:
        pass
    keys: list[str] = []
    for p in shard_paths:
        try:
            keys.append(p.relative_to(root_path).as_posix())
        except ValueError:
            keys.append(p.name)
    if len(set(keys)) != len(keys):
        # paranoia: keep keys unique deterministically
        seen: dict[str, int] = {}
        unique: list[str] = []
        for k in keys:
            n = seen.get(k, 0)
            seen[k] = n + 1
            unique.append(k if n == 0 else f"{k}#{n}")
        keys = unique
    return keys


class OfflineLogitShardDataset:
    """Fast streaming/prefetch reader over compressed offline teacher logit shards.

    Yields `(input_ids, target_ids, topk_ids, topk_logprobs, kl_mask)` by default, or
    `(input_ids, target_ids, topk_ids, topk_logprobs, kl_mask, teacher_logz)` when
    `return_logz=True`:
      - `input_ids`     : (B, T) int64
      - `target_ids`    : (B, T) int64
      - `topk_ids`      : (B, T_logits, K) int32 (native shard dtype; cast to long on GPU)
      - `topk_logprobs` : (B, T_logits, K) float16 (native shard dtype; cast to float on GPU)
      - `kl_mask`       : (B, T) bool  (True on positions with teacher logits and target != ignore_index)
      - `teacher_logz`  : Optional (B, T_logits) float32 (only when `return_logz=True`; `None` if shard lacks logZ)

    Handles both `stride=1` (every token) and `stride=2` (even positions `0, 2, 4, ...`)
    seamlessly, with background shard decompression + batch prefetching and exact
    `state_dict()` / `load_state_dict()` resume.
    """

    def __init__(
        self,
        logits_dir: str | Path,
        batch_size: int,
        seq_len: Optional[int] = None,
        *,
        seed: int = 42,
        shuffle_shards: bool = True,
        prefetch_batches: int = 8,
        pin_memory: bool = False,
        ignore_index: int = -100,
        expected_vocab_size: Optional[int] = None,
        validate_values: bool = False,
        compact_stride2: bool = False,
        return_logz: bool = False,
        min_pin_ring_slots: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.logits_dir = Path(logits_dir)
        self.shard_paths = discover_logit_shards(logits_dir)
        self._shard_keys = _shard_identity_keys(self.shard_paths, self.logits_dir)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle_shards = bool(shuffle_shards)
        self.prefetch_batches = max(0, int(prefetch_batches))
        self.min_pin_ring_slots = max(0, int(min_pin_ring_slots))
        self.pin_memory = bool(pin_memory)
        self.ignore_index = int(ignore_index)
        self.validate_values = bool(validate_values)
        self.compact_stride2 = bool(compact_stride2)
        self.return_logz = bool(return_logz)

        # Probe first shard header for metadata & compatibility checks.
        first_hdr = read_logit_shard_header(self.shard_paths[0])
        self.teacher = first_hdr.teacher
        self.teacher_id = first_hdr.teacher
        self.vocab_size = first_hdr.vocab_size
        self.top_k = first_hdr.top_k
        self.stride = first_hdr.stride
        self.shard_seq_len = first_hdr.seq_len
        self.seq_len = int(seq_len) if (seq_len is not None and seq_len > 0) else first_hdr.seq_len
        self._has_logz = bool(first_hdr.has_logz)
        self._first_flags = int(first_hdr.flags)
        self._compact_stride2_flag = bool(first_hdr.compact_stride2)
        self.explicit_targets = bool(first_hdr.explicit_targets)
        self._header_logz_temperature: Optional[float] = first_hdr.logz_temperature
        manifest_temp = self._probe_manifest_logz_temperature()
        if (
            self._header_logz_temperature is not None
            and manifest_temp is not None
            and abs(float(self._header_logz_temperature) - float(manifest_temp)) > 1e-4
        ):
            raise ValueError(
                f"Shard header logz_temperature={self._header_logz_temperature} disagrees with "
                f"manifest.json logz_temperature={manifest_temp} in {self.logits_dir}."
            )
        self.logz_temperature: Optional[float] = (
            self._header_logz_temperature
            if self._header_logz_temperature is not None
            else manifest_temp
        )

        if expected_vocab_size is not None and int(expected_vocab_size) != self.vocab_size:
            raise ValueError(
                f"Offline logit shard vocab_size ({self.vocab_size}) != student vocab_size ({expected_vocab_size})"
            )
        if self.seq_len > self.shard_seq_len:
            raise ValueError(
                f"Requested seq_len={self.seq_len} exceeds logit shard seq_len={self.shard_seq_len}"
            )

        self._lock = threading.Lock()
        self._epoch = 0
        self._order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(self._order)
        self._order_idx = 0
        self._seq_offset = 0
        self._current_shard: Optional[LogitShardData] = None
        self._current_shard_path: Optional[Path] = None
        self._lookahead_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="logit-shard-lookahead")
            if len(self.shard_paths) > 1
            else None
        )
        self._lookahead_path: Optional[Path] = None
        self._lookahead_future: Optional[Future[LogitShardData]] = None
        self._pin_ring: Optional[
            list[
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    Optional[torch.Tensor],
                ]
            ]
        ] = None
        self._pin_ring_idx = 0
        self._last_consumed_state = self._snapshot_state_unlocked()

        self._stop_event: Optional[threading.Event] = None
        self._queue: Optional[queue.Queue[Any]] = None
        self._thread: Optional[threading.Thread] = None
        self._prefetch_error: Optional[BaseException] = None
        if self.prefetch_batches > 0:
            self._start_prefetch()

    def _probe_manifest_logz_temperature(self) -> Optional[float]:
        return _probe_manifest_logz_temperature(
            self.logits_dir, shard_names={p.name for p in self.shard_paths}
        )

    @property
    def has_logz(self) -> bool:
        return self._has_logz

    def _snapshot_state_unlocked(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "order": list(self._order),
            "order_idx": self._order_idx,
            "seq_offset": self._seq_offset,
        }

    def _peek_next_shard_path_unlocked(self) -> Optional[Path]:
        if len(self.shard_paths) <= 1:
            return None
        next_idx = self._order_idx + 1
        if next_idx < len(self._order):
            return self.shard_paths[self._order[next_idx]]
        next_order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch + 1)
            rng.shuffle(next_order)
        return self.shard_paths[next_order[0]]

    def _schedule_lookahead_unlocked(self) -> None:
        if self._lookahead_pool is None:
            return
        next_path = self._peek_next_shard_path_unlocked()
        if next_path is None or next_path == self._current_shard_path:
            return
        if self._lookahead_path == next_path and self._lookahead_future is not None:
            return
        self._lookahead_path = next_path
        self._lookahead_future = self._lookahead_pool.submit(
            read_logit_shard, next_path, validate_values=self.validate_values
        )

    def _clear_lookahead_unlocked(self) -> None:
        if self._lookahead_future is not None:
            self._lookahead_future.cancel()
        self._lookahead_future = None
        self._lookahead_path = None

    def _ensure_shard_loaded_unlocked(self) -> LogitShardData:
        if self._order_idx >= len(self._order):
            self._epoch += 1
            self._order = list(range(len(self.shard_paths)))
            if self.shuffle_shards:
                rng = random.Random(self.seed + self._epoch)
                rng.shuffle(self._order)
            self._order_idx = 0
            self._seq_offset = 0
            self._current_shard = None
            self._current_shard_path = None

        path = self.shard_paths[self._order[self._order_idx]]
        if self._current_shard is None or self._current_shard_path != path:
            if self._lookahead_future is not None and self._lookahead_path == path:
                fut = self._lookahead_future
                self._lookahead_future = None
                self._lookahead_path = None
                shard = fut.result()
            else:
                shard = read_logit_shard(path, validate_values=self.validate_values)
            hdr = shard.header
            if hdr.vocab_size != self.vocab_size:
                raise ValueError(
                    f"Shard {path} vocab_size={hdr.vocab_size} != expected {self.vocab_size}"
                )
            if hdr.top_k != self.top_k:
                raise ValueError(
                    f"Shard {path} top_k={hdr.top_k} != expected {self.top_k}"
                )
            if hdr.seq_len < self.seq_len:
                raise ValueError(
                    f"Shard {path} seq_len={hdr.seq_len} < requested {self.seq_len}"
                )
            if hdr.stride != self.stride:
                raise ValueError(
                    f"Shard {path} stride={hdr.stride} != expected {self.stride}"
                )
            if hdr.has_logz != self._has_logz:
                raise ValueError(
                    f"Shard {path} has_logz={hdr.has_logz} != expected {self._has_logz}"
                )
            if (
                self.logz_temperature is not None
                and hdr.logz_temperature is not None
                and abs(float(hdr.logz_temperature) - float(self.logz_temperature)) > 1e-4
            ):
                raise ValueError(
                    f"Shard {path} logz_temperature={hdr.logz_temperature} != expected {self.logz_temperature}"
                )
            if hdr.compact_stride2 != self._compact_stride2_flag:
                raise ValueError(
                    f"Shard {path} compact_stride2={hdr.compact_stride2} != expected {self._compact_stride2_flag}"
                )
            if bool(hdr.explicit_targets) != self.explicit_targets:
                raise ValueError(
                    f"Shard {path} explicit_targets={bool(hdr.explicit_targets)} != expected {self.explicit_targets}"
                )
            if hdr.teacher != self.teacher:
                raise ValueError(
                    f"Shard {path} teacher={hdr.teacher!r} != expected {self.teacher!r}"
                )
            self._current_shard = shard
            self._current_shard_path = path
            self._schedule_lookahead_unlocked()
        return self._current_shard

    def _acquire_batch_buffers_unlocked(
        self, B: int, T: int, T_logits: int, K: int, full_overwrite: bool
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
    ]:
        alloc_logz = self.return_logz and self._has_logz
        if self.pin_memory and torch.cuda.is_available():
            if self._pin_ring is None:
                # Ring sized >= prefetch queue depth + min_pin_ring_slots (e.g. grad_accum) + 3
                # so tensors are never overwritten while still queued or in H2D DMA.
                ring_size = max(self.prefetch_batches, 1) + self.min_pin_ring_slots + 3
                self._pin_ring = [
                    (
                        torch.empty((B, T), dtype=torch.int64, pin_memory=True),
                        torch.empty((B, T), dtype=torch.int64, pin_memory=True),
                        # topk_ids stay int32 and topk_logprobs fp16 (the native shard
                        # dtypes) to cut H2D PCIe traffic ~2.7x; consumers cast on GPU.
                        torch.empty((B, T_logits, K), dtype=torch.int32, pin_memory=True),
                        torch.empty((B, T_logits, K), dtype=torch.float16, pin_memory=True),
                        torch.empty((B, T), dtype=torch.bool, pin_memory=True),
                        (
                            torch.empty((B, T_logits), dtype=torch.float32, pin_memory=True)
                            if alloc_logz
                            else None
                        ),
                    )
                    for _ in range(ring_size)
                ]
            t_x, t_y, t_ids, t_lp, t_mask, t_logz = self._pin_ring[self._pin_ring_idx]
            self._pin_ring_idx = (self._pin_ring_idx + 1) % len(self._pin_ring)
            x_out = t_x.numpy()
            y_out = t_y.numpy()
            ids_out = t_ids.numpy()
            lp_out = t_lp.numpy()
            mask_out = t_mask.numpy()
            logz_out = t_logz.numpy() if t_logz is not None else None
            if not full_overwrite:
                ids_out.fill(0)
                lp_out.fill(0.0)
                if logz_out is not None:
                    logz_out.fill(0.0)
            if self.stride != 1:
                # stride>1 builders only write even mask positions; odd kl_mask
                # positions must never carry uninitialized garbage (compact_stride2
                # sets full_overwrite=True, which used to skip this fill on the
                # pinned ring).
                mask_out.fill(False)
            return (
                t_x,
                t_y,
                t_ids,
                t_lp,
                t_mask,
                t_logz,
                x_out,
                y_out,
                ids_out,
                lp_out,
                mask_out,
                logz_out,
            )

        x_out = np.empty((B, T), dtype=np.int64)
        y_out = np.empty((B, T), dtype=np.int64)
        if full_overwrite:
            ids_out = np.empty((B, T_logits, K), dtype=np.int32)
            lp_out = np.empty((B, T_logits, K), dtype=np.float16)
            logz_out = np.empty((B, T_logits), dtype=np.float32) if alloc_logz else None
        else:
            ids_out = np.zeros((B, T_logits, K), dtype=np.int32)
            lp_out = np.zeros((B, T_logits, K), dtype=np.float16)
            logz_out = np.zeros((B, T_logits), dtype=np.float32) if alloc_logz else None
        mask_out = np.empty((B, T), dtype=np.bool_) if self.stride == 1 else np.zeros((B, T), dtype=np.bool_)
        return (
            torch.from_numpy(x_out),
            torch.from_numpy(y_out),
            torch.from_numpy(ids_out),
            torch.from_numpy(lp_out),
            torch.from_numpy(mask_out),
            torch.from_numpy(logz_out) if logz_out is not None else None,
            x_out,
            y_out,
            ids_out,
            lp_out,
            mask_out,
            logz_out,
        )

    def _build_batch_unlocked(
        self,
    ) -> tuple[Any, ...]:
        B = self.batch_size
        T = self.seq_len
        K = self.top_k
        use_compact = self.compact_stride2 and self.stride == 2
        T_logits = logit_positions_per_seq(T, 2) if use_compact else T
        full_overwrite = (self.stride == 1) or use_compact

        (
            t_x,
            t_y,
            t_ids,
            t_lp,
            t_mask,
            t_logz,
            x_out,
            y_out,
            ids_out,
            lp_out,
            mask_out,
            logz_out,
        ) = self._acquire_batch_buffers_unlocked(B, T, T_logits, K, full_overwrite)
        batch_has_logz = logz_out is not None

        filled = 0
        empty_shards_seen = 0
        while filled < B:
            shard = self._ensure_shard_loaded_unlocked()
            avail = shard.header.num_seqs - self._seq_offset
            if avail <= 0:
                empty_shards_seen += 1
                if empty_shards_seen >= len(self.shard_paths) and filled == 0:
                    raise RuntimeError(
                        f"All {len(self.shard_paths)} offline logit shard(s) in {self.logits_dir} "
                        "contain 0 sequences"
                    )
                self._order_idx += 1
                self._seq_offset = 0
                self._current_shard = None
                self._current_shard_path = None
                continue
            empty_shards_seen = 0

            take = min(B - filled, avail)
            s0 = self._seq_offset
            s1 = s0 + take
            self._seq_offset = s1

            x_slice = shard.input_ids[s0:s1, :T]
            y_slice = shard.target_ids[s0:s1, :T]
            x_out[filled : filled + take] = x_slice
            y_out[filled : filled + take] = y_slice

            stride = shard.header.stride
            n_lsteps = logit_positions_per_seq(T, stride)
            if batch_has_logz and shard.topk_logz is None:
                batch_has_logz = False
            if stride == 1:
                ids_out[filled : filled + take, :T] = shard.topk_ids[s0:s1, :T]
                lp_out[filled : filled + take, :T] = shard.topk_logprobs[s0:s1, :T]
                mask_out[filled : filled + take, :T] = y_slice != self.ignore_index
                if batch_has_logz and logz_out is not None and shard.topk_logz is not None:
                    logz_out[filled : filled + take, :T] = shard.topk_logz[s0:s1, :T]
            elif use_compact:
                # Compact stride-2: keep (B, ceil(T/2), K) without zero-padded odd slots.
                ids_out[filled : filled + take, :n_lsteps] = shard.topk_ids[s0:s1, :n_lsteps]
                lp_out[filled : filled + take, :n_lsteps] = shard.topk_logprobs[s0:s1, :n_lsteps]
                mask_out[filled : filled + take, 0:T:2] = y_slice[:, 0:T:2] != self.ignore_index
                mask_out[filled : filled + take, 1:T:2] = False
                if batch_has_logz and logz_out is not None and shard.topk_logz is not None:
                    logz_out[filled : filled + take, :n_lsteps] = shard.topk_logz[s0:s1, :n_lsteps]
            else:
                # stride == 2: logits stored at even positions 0, 2, 4, ...
                ids_out[filled : filled + take, 0:T:2] = shard.topk_ids[s0:s1, :n_lsteps]
                lp_out[filled : filled + take, 0:T:2] = shard.topk_logprobs[s0:s1, :n_lsteps]
                mask_out[filled : filled + take, 0:T:2] = y_slice[:, 0:T:2] != self.ignore_index
                mask_out[filled : filled + take, 1:T:2] = False
                if batch_has_logz and logz_out is not None and shard.topk_logz is not None:
                    logz_out[filled : filled + take, 0:T:2] = shard.topk_logz[s0:s1, :n_lsteps]

            filled += take
            if self._seq_offset >= shard.header.num_seqs:
                self._order_idx += 1
                self._seq_offset = 0
                self._current_shard = None
                self._current_shard_path = None

        if self.return_logz:
            return t_x, t_y, t_ids, t_lp, t_mask, (t_logz if batch_has_logz else None)
        return t_x, t_y, t_ids, t_lp, t_mask

    def _start_prefetch(self) -> None:
        stop_ev = threading.Event()
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        self._stop_event = stop_ev
        self._queue = q
        self._thread = threading.Thread(
            target=self._prefetch_loop,
            args=(stop_ev, q),
            name="offline-logit-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _stop_prefetch(self) -> None:
        stop_ev = self._stop_event
        q = self._queue
        t = self._thread
        if stop_ev is not None:
            stop_ev.set()
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        self._stop_event = None
        self._thread = None
        self._queue = None

    def _prefetch_loop(
        self,
        stop_ev: threading.Event,
        q: queue.Queue[Any],
    ) -> None:
        while not stop_ev.is_set():
            try:
                with self._lock:
                    batch = self._build_batch_unlocked()
                    state = self._snapshot_state_unlocked()
            except BaseException as err:
                while not stop_ev.is_set():
                    try:
                        q.put(("err", err), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                return
            while not stop_ev.is_set():
                try:
                    q.put(("ok", (batch, state)), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch_with_state(
        self,
    ) -> tuple[
        tuple[Any, ...],
        dict[str, Any],
    ]:
        if self._prefetch_error is not None:
            raise self._prefetch_error
        if self._queue is not None:
            while True:
                try:
                    kind, payload = self._queue.get(timeout=0.5)
                    break
                except queue.Empty:
                    if self._prefetch_error is not None:
                        raise self._prefetch_error
                    t = self._thread
                    if t is None or not t.is_alive():
                        raise RuntimeError(
                            "OfflineLogitShardDataset prefetch worker exited unexpectedly"
                        )
            if kind == "err":
                self._prefetch_error = payload
                raise payload
            batch, state = payload
            self._last_consumed_state = state
            return batch, state
        with self._lock:
            batch = self._build_batch_unlocked()
            state = self._snapshot_state_unlocked()
            self._last_consumed_state = state
            return batch, state

    def next_batch(
        self,
    ) -> tuple[Any, ...]:
        batch, _ = self.next_batch_with_state()
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self._last_consumed_state["epoch"],
            "order": list(self._last_consumed_state["order"]),
            "order_idx": self._last_consumed_state["order_idx"],
            "seq_offset": self._last_consumed_state["seq_offset"],
            "shard_names": [
                self._shard_keys[i] for i in self._last_consumed_state["order"]
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        was_prefetching = self._thread is not None
        if was_prefetching:
            self._stop_prefetch()
        with self._lock:
            if isinstance(state, dict) and state.get("shard_stream") == "interleaved":
                raise ValueError(
                    "Checkpoint data_state uses K-way interleaved shard streaming "
                    "(InterleavedLogitShardStream); resume with --interleave-shards K (K>1) "
                    "so the interleaved stream class loads it. Refusing to misparse it as a "
                    "legacy single-shard cursor."
                )
            self._epoch = int(state.get("epoch", 0))
            saved_order = state.get("order")
            saved_names = state.get("shard_names")
            saved_order_idx = int(state.get("order_idx", 0))
            saved_seq_offset = int(state.get("seq_offset", 0))

            name_to_idx = {k: i for i, k in enumerate(self._shard_keys)}

            if isinstance(saved_names, list) and len(saved_names) > 0:
                # 2-wave resume path: remap saved shard names to current indices.
                # Shards that no longer exist (deleted wave-1 shards) are skipped.
                #
                # Build the new order: saved shards that still exist (in saved
                # order), followed by any new shards not in the saved set.
                new_order: list[int] = []
                # Map from saved-order position -> new-order position (only for
                # saved shards that still exist).
                saved_pos_to_new_pos: dict[int, int] = {}
                for saved_pos, name in enumerate(saved_names):
                    if name in name_to_idx:
                        saved_pos_to_new_pos[saved_pos] = len(new_order)
                        new_order.append(name_to_idx[name])
                saved_set = set(saved_names)
                # Collect unseen shards (new wave-2 shards not in saved order)
                unseen_indices = [
                    i for i, k in enumerate(self._shard_keys)
                    if k not in saved_set
                ]
                # P0 fix: when shuffle_shards=True, deterministically shuffle
                # unseen shards so the WSD cooldown doesn't get pure sorted-order
                # (e.g. all fineweb_edu) data. Uses seed + epoch + 1000 to be
                # deterministic across resumes but different from the initial
                # shuffle (seed + epoch).
                if self.shuffle_shards and len(unseen_indices) > 1:
                    rng = random.Random(self.seed + self._epoch + 1000)
                    rng.shuffle(unseen_indices)
                new_order.extend(unseen_indices)

                if not new_order:
                    # No saved shards match current shards at all: fresh start (warn:
                    # data will replay from the beginning of the epoch).
                    warnings.warn(
                        "No saved shard names match the current shard set; restarting data "
                        "order from scratch -- earlier shards will be REPLAYED.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._order = list(range(len(self.shard_paths)))
                    if self.shuffle_shards:
                        rng = random.Random(self.seed + self._epoch)
                        rng.shuffle(self._order)
                    self._order_idx = 0
                    self._seq_offset = 0
                else:
                    self._order = new_order
                    if saved_order_idx in saved_pos_to_new_pos:
                        # The exact shard we were on still exists: resume mid-shard.
                        self._order_idx = saved_pos_to_new_pos[saved_order_idx]
                        self._seq_offset = saved_seq_offset
                    elif saved_order_idx >= len(saved_names):
                        if unseen_indices:
                            # Wave-2 resume at exact prior-wave epoch boundary: consume
                            # appended unseen shards before starting the next epoch.
                            self._order_idx = len(saved_pos_to_new_pos)
                            self._seq_offset = 0
                        else:
                            # Exact epoch boundary with no new shards: mark epoch exhausted
                            # so next read increments `_epoch` instead of replaying.
                            self._order_idx = len(self._order)
                            self._seq_offset = 0
                    else:
                        # The shard we were on was deleted (wave-1 cleanup).
                        # Advance to the next saved shard (in original order) that
                        # still exists; if none, start from unseen shards (or end of epoch).
                        self._seq_offset = 0
                        self._order_idx = len(saved_pos_to_new_pos)
                        for saved_pos in range(saved_order_idx + 1, len(saved_names)):
                            if saved_pos in saved_pos_to_new_pos:
                                self._order_idx = saved_pos_to_new_pos[saved_pos]
                                break
            elif isinstance(saved_order, list) and len(saved_order) == len(self.shard_paths):
                # Legacy path: index-based order with matching shard count. No shard
                # NAMES were saved, so a changed shard set (same count, different
                # files) would silently resume onto different data: warn loudly.
                warnings.warn(
                    "Legacy index-based shard resume (no shard names in saved data_state): "
                    "if the shard files changed since the checkpoint was saved, the cursor "
                    "may point at different data (silent replay risk). Re-save checkpoints "
                    "with name-based cursors to make resumes verifiable.",
                    UserWarning,
                    stacklevel=2,
                )
                self._order = [int(i) for i in saved_order]
                self._order_idx = saved_order_idx
                self._seq_offset = saved_seq_offset
            else:
                # Fresh start: no compatible saved state
                if saved_names or saved_order:
                    # A saved cursor existed but matched nothing: data will replay from
                    # the start of the epoch. Surface it instead of failing silently.
                    warnings.warn(
                        "Saved shard cursor matched no current shards (shard set changed?); "
                        "restarting data order from scratch -- earlier shards will be REPLAYED. "
                        "Pass the original shard directory or start a fresh run.",
                        UserWarning,
                        stacklevel=2,
                    )
                self._order = list(range(len(self.shard_paths)))
                if self.shuffle_shards:
                    rng = random.Random(self.seed + self._epoch)
                    rng.shuffle(self._order)
                self._order_idx = 0
                self._seq_offset = 0

            self._current_shard = None
            self._current_shard_path = None
            self._prefetch_error = None
            self._clear_lookahead_unlocked()
            self._last_consumed_state = self._snapshot_state_unlocked()
        if was_prefetching:
            self._start_prefetch()

    def close(self) -> None:
        self._stop_prefetch()
        with self._lock:
            self._clear_lookahead_unlocked()
            pool = self._lookahead_pool
            self._lookahead_pool = None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "OfflineLogitShardDataset":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# K-way multi-shard interleaved streaming (Stage 2 KD domain mixing)
# ---------------------------------------------------------------------------

INTERLEAVED_STATE_STREAM = "interleaved"
INTERLEAVED_STATE_VERSION = 1
DEFAULT_INTERLEAVE_SHARDS = 4
MAX_INTERLEAVE_SHARDS = 64
DEFAULT_CHUNK_TARGET_BYTES = 2 << 20


def _probe_manifest_logz_temperature(
    logits_dir: str | Path,
    *,
    shard_names: Optional[set[str]] = None,
) -> Optional[float]:
    manifest_dir = Path(logits_dir)
    manifest_dir = manifest_dir if manifest_dir.is_dir() else manifest_dir.parent
    manifest_path = manifest_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    # Validate uniform per-shard logz_temperature across shards in manifest.json.
    shard_temps: list[float] = []
    raw_shards = data.get("shards")
    shard_entries = (
        raw_shards
        if isinstance(raw_shards, list)
        else (list(raw_shards.values()) if isinstance(raw_shards, dict) else [])
    )
    for entry in shard_entries:
        if not isinstance(entry, dict):
            continue
        fname = entry.get("filename")
        if shard_names is not None and isinstance(fname, str) and fname not in shard_names:
            continue
        if not bool(entry.get("has_logz", True)):
            continue
        st = entry.get("logz_temperature")
        if st is None:
            continue
        try:
            shard_temps.append(float(st))
        except (TypeError, ValueError):
            continue
    if shard_temps:
        t0 = shard_temps[0]
        for ti in shard_temps[1:]:
            if abs(ti - t0) > 1e-4:
                raise ValueError(
                    f"Mixed logz_temperature values across shards in {manifest_path}: "
                    f"{sorted(set(shard_temps))}. Re-extract with a uniform --logz-temperature."
                )

    val = data.get("logz_temperature")
    if val is None:
        return shard_temps[0] if shard_temps else None
    try:
        top_t = float(val)
    except (TypeError, ValueError):
        return shard_temps[0] if shard_temps else None
    if shard_temps and abs(top_t - shard_temps[0]) > 1e-4:
        raise ValueError(
            f"Manifest {manifest_path} top-level logz_temperature={top_t} disagrees with "
            f"per-shard logz_temperature={shard_temps[0]}."
        )
    return top_t


def _probe_manifest_val_reserve_tokens(logits_dir: str | Path) -> Optional[int]:
    manifest_dir = Path(logits_dir)
    manifest_dir = manifest_dir if manifest_dir.is_dir() else manifest_dir.parent
    manifest_path = manifest_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    val = data.get("val_reserve_tokens")
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _validate_shard_compat(
    hdr: LogitShardHeader,
    path: Path,
    *,
    vocab_size: int,
    top_k: int,
    seq_len: int,
    stride: int,
    has_logz: bool,
    compact_stride2: bool,
    teacher: str,
    explicit_targets: Optional[bool] = None,
    logz_temperature: Optional[float] = None,
) -> None:
    if hdr.vocab_size != vocab_size:
        raise ValueError(f"Shard {path} vocab_size={hdr.vocab_size} != expected {vocab_size}")
    if hdr.top_k != top_k:
        raise ValueError(f"Shard {path} top_k={hdr.top_k} != expected {top_k}")
    if hdr.seq_len < seq_len:
        raise ValueError(f"Shard {path} seq_len={hdr.seq_len} < requested {seq_len}")
    if hdr.stride != stride:
        raise ValueError(f"Shard {path} stride={hdr.stride} != expected {stride}")
    if hdr.has_logz != has_logz:
        raise ValueError(f"Shard {path} has_logz={hdr.has_logz} != expected {has_logz}")
    if (
        logz_temperature is not None
        and hdr.logz_temperature is not None
        and abs(float(hdr.logz_temperature) - float(logz_temperature)) > 1e-4
    ):
        raise ValueError(
            f"Shard {path} logz_temperature={hdr.logz_temperature} != expected {logz_temperature}"
        )
    if hdr.compact_stride2 != compact_stride2:
        raise ValueError(
            f"Shard {path} compact_stride2={hdr.compact_stride2} != expected {compact_stride2}"
        )
    if explicit_targets is not None and bool(hdr.explicit_targets) != bool(explicit_targets):
        raise ValueError(
            f"Shard {path} explicit_targets={bool(hdr.explicit_targets)} != expected {bool(explicit_targets)}"
        )
    if hdr.teacher != teacher:
        raise ValueError(f"Shard {path} teacher={hdr.teacher!r} != expected {teacher!r}")


def _rng_state_to_list(state: Any) -> Any:
    if isinstance(state, (tuple, list)):
        return [_rng_state_to_list(v) for v in state]
    return state


def _rng_state_from_list(state: Any) -> Any:
    if isinstance(state, list):
        return tuple(_rng_state_from_list(v) for v in state)
    return state


class _ZstdRegionStream:
    """Forward-only decompressed byte stream positioned at an absolute offset of a `.zst` shard.

    When a block-index entry is supplied (`compressed_offset` + `block_raw_offset`),
    the underlying file seeks directly in O(1) to that compressed zstd frame and only
    skips `offset - block_raw_offset` bytes (0 bytes at region/block boundaries,
    eliminating the 1.72-2.70x prefix-skip decode amplification). Legacy single-frame
    shards without a block index fall back to skipping from byte 0. `close()` releases
    the zstd reader and the file descriptor promptly.
    """

    def __init__(
        self,
        path: Path,
        offset: int,
        *,
        compressed_offset: int = 0,
        block_raw_offset: int = 0,
    ) -> None:
        if _zstd is None:
            raise RuntimeError("chunked shard streaming requires the `zstandard` package")
        self.skipped_bytes: int = 0
        self._f = open(path, "rb")
        try:
            comp_off = int(compressed_offset)
            if comp_off > 0:
                self._f.seek(comp_off)
            self._reader = _zstd.ZstdDecompressor().stream_reader(
                self._f, read_across_frames=True
            )
        except BaseException:
            self._f.close()
            raise
        self._closed = False
        try:
            skip_n = int(offset) - int(block_raw_offset)
            if skip_n < 0:
                raise ValueError(
                    f"Invalid block_raw_offset {block_raw_offset} > target offset {offset}"
                )
            self._skip_exact(skip_n)
        except BaseException:
            self.close()
            raise

    def _skip_exact(self, n: int) -> None:
        remaining = int(n)
        while remaining > 0:
            chunk = self._reader.read(min(1 << 20, remaining))
            if not chunk:
                raise ValueError("Truncated logit shard: unexpected EOF while seeking")
            got = len(chunk)
            remaining -= got
            self.skipped_bytes += got

    def read_exact(self, n: int) -> bytes:
        n = int(n)
        if n <= 0:
            return b""
        parts: list[bytes] = []
        got = 0
        while got < n:
            chunk = self._reader.read(n - got)
            if not chunk:
                raise ValueError("Truncated logit shard: unexpected EOF while reading")
            parts.append(chunk)
            got += len(chunk)
        return b"".join(parts)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._reader.close()
        except Exception:
            pass
        try:
            self._f.close()
        except Exception:
            pass


class _ShardChunkReader:
    """Bounded-memory sequential chunk reader for one `.zst` logit shard.

    Serves strictly increasing sequence ranges `[s0, s1)` while holding only
    O(`chunk_target_bytes`) decompressed bytes per file region in RAM: one forward-only
    zstd stream per region (tokens / topk ids / topk logprobs / logz), each positioned
    at its region offset once at open and then read sequentially in chunk-sized
    buffers. Entire GB-scale shards are never decompressed into RAM. When the
    `zstandard` package is unavailable it falls back to whole-shard decompression via
    `read_logit_shard` (same interface, higher memory, `streaming=False`).

    [P1-15] PID/fork-safe: after `os.fork()` the child detects the PID change and
    closes its inherited file descriptors / zstd stream state, reopening them at the
    current sequence position so parent and child read independently without sharing
    a corrupted decompressor offset.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        validate_values: bool = False,
        chunk_target_bytes: int = DEFAULT_CHUNK_TARGET_BYTES,
        want_logz: bool = False,
        start_seq: int = 0,
        header: Optional[LogitShardHeader] = None,
    ) -> None:
        self.path = Path(path)
        self.validate_values = bool(validate_values)
        self._chunk_target_bytes = int(chunk_target_bytes)
        self._want_logz = bool(want_logz)
        self._closed = False
        self._whole: Optional[LogitShardData] = None
        self._regions: list[dict[str, Any]] = []
        self._block_index: Optional[list[tuple[int, int, int]]] = None
        self.indexed = False
        self.streaming = _zstd is not None
        self._pos = 0
        self._pid = os.getpid()
        self.header: Optional[LogitShardHeader] = None
        start_seq = int(start_seq)
        if _zstd is None:
            self._whole = read_logit_shard(self.path, validate_values=validate_values)
            self.header = self._whole.header
            self.streaming = False
            self.indexed = False
            if start_seq < 0 or start_seq > self.header.num_seqs:
                raise ValueError(
                    f"start_seq {start_seq} outside [0, {self.header.num_seqs}] for {self.path}"
                )
            self._pos = start_seq
            return
        if header is not None:
            # caller already read the header (avoids a second decompress pass)
            hdr = header
        else:
            probe = _ZstdRegionStream(self.path, 0)
            try:
                fixed = probe.read_exact(HEADER_STRUCT.size)
                unpacked = HEADER_STRUCT.unpack_from(fixed, 0)
                version = unpacked[1]
                teacher_len = unpacked[9]
                flags = unpacked[10]
                ext_len = (
                    HEADER_LOGZ_TEMP_STRUCT.size
                    if (version >= FORMAT_VERSION_V3 or bool(flags & FLAG_HAS_LOGZ_TEMP))
                    else 0
                )
                hdr, _hdr_end = LogitShardHeader.unpack(
                    fixed + probe.read_exact(teacher_len + ext_len)
                )
            finally:
                probe.close()
        self.header = hdr
        if start_seq < 0 or start_seq > hdr.num_seqs:
            raise ValueError(f"start_seq {start_seq} outside [0, {hdr.num_seqs}] for {self.path}")
        self._open_streaming_regions(start_seq)

    def _open_streaming_regions(self, start_seq: int) -> None:
        hdr = self.header
        assert hdr is not None
        hdr_end = hdr.header_byte_size()
        num_seqs, seq_len, top_k = hdr.num_seqs, hdr.seq_len, hdr.top_k
        lsteps = hdr.logit_steps
        n_pos = hdr.num_logit_positions
        regions: list[tuple[str, int, int, str]] = []
        if hdr.explicit_targets:
            regions.append(("input_ids", hdr_end, seq_len * 4, "<i4"))
            regions.append(("target_ids", hdr_end + num_seqs * seq_len * 4, seq_len * 4, "<i4"))
            after_tokens = hdr_end + 2 * num_seqs * seq_len * 4
        else:
            regions.append(("tokens", hdr_end, (seq_len + 1) * 4, "<i4"))
            after_tokens = hdr_end + num_seqs * (seq_len + 1) * 4
        ids_off = after_tokens
        regions.append(("topk_ids", ids_off, lsteps * top_k * 4, "<i4"))
        lp_off = ids_off + n_pos * top_k * 4
        regions.append(("topk_logprobs", lp_off, lsteps * top_k * 2, "<f2"))
        if hdr.has_logz and self._want_logz:
            logz_off = lp_off + n_pos * top_k * 2
            regions.append(("topk_logz", logz_off, lsteps * hdr.logz_itemsize, hdr.logz_dtype))
        self._pos = start_seq
        self._block_index = _read_block_index(self.path)
        self.indexed = self._block_index is not None
        try:
            for name, region_off, per_seq, dtype in regions:
                target_off = region_off + start_seq * per_seq
                blk = (
                    _lookup_block_index(self._block_index, target_off)
                    if self._block_index is not None
                    else None
                )
                if blk is not None:
                    blk_raw, blk_comp, blk_sz = blk
                    # Region-binding guard: target must lie inside the indexed raw block.
                    if not (blk_raw <= target_off < blk_raw + blk_sz):
                        blk = None
                if blk is not None:
                    blk_raw, blk_comp, _blk_sz = blk
                    stream = _ZstdRegionStream(
                        self.path,
                        target_off,
                        compressed_offset=blk_comp,
                        block_raw_offset=blk_raw,
                    )
                else:
                    stream = _ZstdRegionStream(self.path, target_off)
                chunk_seqs = max(1, min(4096, int(self._chunk_target_bytes) // max(1, per_seq)))
                self._regions.append(
                    {
                        "name": name,
                        "stream": stream,
                        "per_seq": per_seq,
                        "dtype": dtype,
                        "chunk_seqs": chunk_seqs,
                        "buf": bytearray(),
                        "buf_cursor": 0,
                        "buf_s0": start_seq,
                    }
                )
        except BaseException:
            self._close_streams_unlocked()
            raise

    def _close_streams_unlocked(self) -> None:
        for region in self._regions:
            try:
                region["stream"].close()
            except Exception:
                pass
        self._regions = []
        self._whole = None

    def _ensure_pid_unlocked(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        # [P1-15] Child after fork: drop inherited fds/zstd state, reopen at current pos.
        self._close_streams_unlocked()
        self._pid = pid
        if self._closed:
            return
        if _zstd is None or self._whole is not None or self.streaming is False:
            self._whole = read_logit_shard(self.path, validate_values=self.validate_values)
            self.header = self._whole.header
            self.indexed = False
            self.streaming = False
            self._regions = []
            return
        self._open_streaming_regions(self._pos)

    @property
    def num_seqs(self) -> int:
        return int(self.header.num_seqs)

    @property
    def skipped_bytes(self) -> int:
        """Total bytes decompressed-and-discarded on open across all active region streams."""
        return sum(int(getattr(r["stream"], "skipped_bytes", 0)) for r in self._regions)

    @property
    def buffered_bytes(self) -> int:
        if self._whole is not None:
            raw = self._whole._raw_buf
            return len(raw) if raw is not None else 0
        return sum(len(r["buf"]) - int(r.get("buf_cursor", 0)) for r in self._regions)

    def _validate_chunk_unlocked(self, name: str, data: bytes, dtype: str) -> None:
        arr = np.frombuffer(data, dtype=dtype)
        if arr.size == 0:
            return
        if name == "topk_ids":
            if int(arr.min()) < 0 or int(arr.max()) >= self.header.vocab_size:
                raise ValueError(
                    f"Corrupt logit shard {self.path}: topk_ids outside [0, {self.header.vocab_size})"
                )
        elif name in ("topk_logprobs", "topk_logz"):
            if not bool(np.isfinite(arr).all()):
                raise ValueError(f"Corrupt logit shard {self.path}: non-finite values in {name}")

    def _fill_region_unlocked(self, region: dict[str, Any], upto_seq: int) -> None:
        per_seq = region["per_seq"]
        total_seqs = int(self.header.num_seqs)
        buf: bytearray = region["buf"]
        while True:
            cursor = int(region["buf_cursor"])
            unread_bytes = len(buf) - cursor
            buf_end_seq = region["buf_s0"] + unread_bytes // per_seq
            if buf_end_seq >= upto_seq or buf_end_seq >= total_seqs:
                return
            # Advance cursor in O(1) instead of O(N) `del buf[:consumed]`.
            consumed = (self._pos - region["buf_s0"]) * per_seq
            if consumed > 0:
                cursor += consumed
                region["buf_cursor"] = cursor
                region["buf_s0"] = self._pos
            if cursor >= len(buf):
                buf.clear()
                region["buf_cursor"] = 0
                cursor = 0
            elif cursor >= (len(buf) >> 1):
                # Amortized O(1) compaction only when at least half the buffer is consumed.
                new_buf = bytearray(memoryview(buf)[cursor:])
                region["buf"] = new_buf
                buf = new_buf
                region["buf_cursor"] = 0
                cursor = 0
            buf_end_seq = region["buf_s0"] + (len(buf) - cursor) // per_seq
            want_seqs = min(region["chunk_seqs"], total_seqs - buf_end_seq)
            if want_seqs <= 0:
                return
            data = region["stream"].read_exact(want_seqs * per_seq)
            if self.validate_values:
                self._validate_chunk_unlocked(region["name"], data, region["dtype"])
            buf += data

    def read_seqs(self, s0: int, s1: int, *, copy: bool = True) -> dict[str, Optional[np.ndarray]]:
        """Return arrays for sequences `[s0, s1)`; reads must be strictly sequential.

        When `copy=False`, views directly into the internal bytearray via zero-copy
        `memoryview` slices; callers must finish consuming and dropping the returned
        arrays before the next `read_seqs` call on this reader so buffer resizing
        never sees live exports.
        """
        if self._closed:
            raise RuntimeError(f"read on closed shard reader: {self.path}")
        self._ensure_pid_unlocked()
        s0 = int(s0)
        s1 = int(s1)
        if s0 != self._pos:
            raise RuntimeError(
                f"non-sequential read on {self.path}: s0={s0} != current pos {self._pos}"
            )
        if s1 <= s0 or s1 > int(self.header.num_seqs):
            raise ValueError(
                f"invalid range [{s0}, {s1}) for shard {self.path} with {self.header.num_seqs} seqs"
            )
        n = s1 - s0
        if self._whole is not None:
            w = self._whole
            out: dict[str, Optional[np.ndarray]] = {
                "input_ids": w.input_ids[s0:s1],
                "target_ids": w.target_ids[s0:s1],
                "topk_ids": w.topk_ids[s0:s1],
                "topk_logprobs": w.topk_logprobs[s0:s1],
                # [P2-22] no-zstd fallback must honor want_logz like streaming mode.
                "topk_logz": (
                    w.topk_logz[s0:s1]
                    if (self._want_logz and w.topk_logz is not None)
                    else None
                ),
            }
            self._pos = s1
            return out
        arrays: dict[str, np.ndarray] = {}
        for region in self._regions:
            self._fill_region_unlocked(region, s1)
            per_seq = region["per_seq"]
            cursor = int(region["buf_cursor"])
            off = cursor + (s0 - region["buf_s0"]) * per_seq
            need = n * per_seq
            buf: bytearray = region["buf"]
            if off < 0 or off + need > len(buf):
                raise ValueError(
                    f"Truncated logit shard {self.path}: region {region['name']} short read"
                )
            mv = memoryview(buf)[off : off + need]
            try:
                view = np.frombuffer(mv, dtype=region["dtype"])
                arrays[region["name"]] = view.copy() if copy else view
                if copy:
                    del view
            finally:
                if copy:
                    mv.release()
            # O(1) cursor advance (no bytearray shift).
            new_cursor = off + need
            region["buf_cursor"] = new_cursor
            region["buf_s0"] = s1
            if copy and new_cursor >= len(buf):
                buf.clear()
                region["buf_cursor"] = 0
        self._pos = s1
        hdr = self.header
        lsteps = hdr.logit_steps
        if hdr.explicit_targets:
            input_ids = arrays["input_ids"].reshape(n, hdr.seq_len)
            target_ids = arrays["target_ids"].reshape(n, hdr.seq_len)
        else:
            tokens = arrays["tokens"].reshape(n, hdr.seq_len + 1)
            input_ids = tokens[:, :-1]
            target_ids = tokens[:, 1:]
        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "topk_ids": arrays["topk_ids"].reshape(n, lsteps, hdr.top_k),
            "topk_logprobs": arrays["topk_logprobs"].reshape(n, lsteps, hdr.top_k),
            "topk_logz": (
                arrays["topk_logz"].reshape(n, lsteps) if "topk_logz" in arrays else None
            ),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pid = os.getpid()
        self._close_streams_unlocked()


class _InterleaveSlot:
    __slots__ = ("shard_idx", "reader", "seq_offset")

    def __init__(self, shard_idx: int, reader: _ShardChunkReader, seq_offset: int = 0) -> None:
        self.shard_idx = int(shard_idx)
        self.reader = reader
        self.seq_offset = int(seq_offset)


class InterleavedLogitShardStream:
    """K-way multi-shard interleaved streamer over compressed offline teacher logit shards.

    Unlike `OfflineLogitShardDataset` (which drains one shard to EOF before opening the
    next), this keeps a pool of up to `interleave_shards` active shard readers and draws
    every sequence from a uniformly random active slot via a deterministic seeded RNG,
    so each batch mixes shards/domains while remaining 100% reproducible. When a shard
    hits EOF its reader is closed immediately and the slot is refilled from the next
    unopened shard in the shuffled order; when all shards are exhausted the next epoch
    starts with a fresh `seed + epoch` shuffle and a cleanly refilled pool.

    Memory stays O(K * chunk): each active shard is read through the bounded chunk
    buffers of `_ShardChunkReader` (never whole-shard decompression when `zstandard` is
    installed), and all zstd readers/FDs are closed promptly on EOF, reset and close.

    `state_dict()` / `load_state_dict()` capture the full pool state (epoch, shuffled
    order, next unopened index, per-slot shard + sequence offset, draw-RNG state) so
    resuming reproduces the exact remaining sequence stream bit-for-bit. Legacy
    single-shard `data_state` dicts (from `OfflineLogitShardDataset`) load cleanly and
    are converted to an equivalent pool state that preserves exact epoch coverage.

    Yields the same batch tuples as `OfflineLogitShardDataset`.
    """

    def __init__(
        self,
        logits_dir: str | Path,
        batch_size: int,
        seq_len: Optional[int] = None,
        *,
        seed: int = 42,
        shuffle_shards: bool = True,
        interleave_shards: int = DEFAULT_INTERLEAVE_SHARDS,
        prefetch_batches: int = 8,
        pin_memory: bool = False,
        ignore_index: int = -100,
        expected_vocab_size: Optional[int] = None,
        validate_values: bool = False,
        compact_stride2: bool = False,
        return_logz: bool = False,
        chunk_target_bytes: int = DEFAULT_CHUNK_TARGET_BYTES,
        defer_open: bool = False,
        adopt_saved_interleave: bool = True,
        min_pin_ring_slots: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.logits_dir = Path(logits_dir)
        self.shard_paths = discover_logit_shards(logits_dir)
        self._shard_keys = _shard_identity_keys(self.shard_paths, self.logits_dir)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle_shards = bool(shuffle_shards)
        k = int(interleave_shards)
        if k < 1:
            raise ValueError(f"interleave_shards must be >= 1, got {k}")
        if k > MAX_INTERLEAVE_SHARDS:
            warnings.warn(
                f"interleave_shards={k} exceeds the sane cap; clamping to {MAX_INTERLEAVE_SHARDS}",
                UserWarning,
                stacklevel=2,
            )
            k = MAX_INTERLEAVE_SHARDS
        self.interleave_shards = k
        self.defer_open = bool(defer_open)
        self.adopt_saved_interleave = bool(adopt_saved_interleave)
        self.prefetch_batches = max(0, int(prefetch_batches))
        self.min_pin_ring_slots = max(0, int(min_pin_ring_slots))
        self.pin_memory = bool(pin_memory)
        self.ignore_index = int(ignore_index)
        self.validate_values = bool(validate_values)
        self.compact_stride2 = bool(compact_stride2)
        self.return_logz = bool(return_logz)
        self.chunk_target_bytes = max(1, int(chunk_target_bytes))

        first_hdr = read_logit_shard_header(self.shard_paths[0])
        self.teacher = first_hdr.teacher
        self.teacher_id = first_hdr.teacher
        self.vocab_size = first_hdr.vocab_size
        self.top_k = first_hdr.top_k
        self.stride = first_hdr.stride
        self.shard_seq_len = first_hdr.seq_len
        self.seq_len = int(seq_len) if (seq_len is not None and seq_len > 0) else first_hdr.seq_len
        self._has_logz = bool(first_hdr.has_logz)
        self._compact_stride2_flag = bool(first_hdr.compact_stride2)
        self.explicit_targets = bool(first_hdr.explicit_targets)
        self._header_logz_temperature: Optional[float] = first_hdr.logz_temperature
        manifest_temp = _probe_manifest_logz_temperature(
            self.logits_dir, shard_names={p.name for p in self.shard_paths}
        )
        if (
            self._header_logz_temperature is not None
            and manifest_temp is not None
            and abs(float(self._header_logz_temperature) - float(manifest_temp)) > 1e-4
        ):
            raise ValueError(
                f"Shard header logz_temperature={self._header_logz_temperature} disagrees with "
                f"manifest.json logz_temperature={manifest_temp} in {self.logits_dir}."
            )
        self.logz_temperature: Optional[float] = (
            self._header_logz_temperature
            if self._header_logz_temperature is not None
            else manifest_temp
        )

        if expected_vocab_size is not None and int(expected_vocab_size) != self.vocab_size:
            raise ValueError(
                f"Offline logit shard vocab_size ({self.vocab_size}) != student vocab_size ({expected_vocab_size})"
            )
        if self.seq_len > self.shard_seq_len:
            raise ValueError(
                f"Requested seq_len={self.seq_len} exceeds logit shard seq_len={self.shard_seq_len}"
            )

        self._pool_size = max(1, min(self.interleave_shards, len(self.shard_paths)))
        self._lock = threading.Lock()
        self._closed = False
        self._pid = os.getpid()
        self._epoch = 0
        self._order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(self._order)
        self._next_open = 0
        self._rng = self._make_draw_rng()
        self._slots: list[Optional[_InterleaveSlot]] = [None] * self._pool_size
        self._reopen_offsets: dict[int, int] = {}
        self._empty_epoch_streak = 0
        self._pin_ring: Optional[list[tuple[Any, ...]]] = None
        self._pin_ring_idx = 0
        self._stop_event: Optional[threading.Event] = None
        self._queue: Optional[queue.Queue[Any]] = None
        self._thread: Optional[threading.Thread] = None
        self._prefetch_error: Optional[BaseException] = None
        try:
            if not self.defer_open:
                self._fill_pool_unlocked()
        except BaseException:
            # partial open: release any readers/FDs already opened
            self.close()
            raise
        self._last_consumed_state = self._snapshot_state_unlocked()
        if self.prefetch_batches > 0 and not self.defer_open:
            self._start_prefetch()

    # -- pool management ----------------------------------------------------

    def _make_draw_rng(self) -> random.Random:
        # String seeding is deterministic across processes/platforms (unlike hash()).
        return random.Random(f"{self.seed}:{self._epoch}:kd-interleave")

    def _handle_fork(self, *, reopen: bool) -> None:
        """[P1-15] Detect fork and rebuild child-local locks/threads/readers cleanly."""
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        # Inherited prefetch thread/queue/event belong to the parent process; never
        # signal or join them from the child.
        self._stop_event = None
        self._queue = None
        self._thread = None
        self._prefetch_error = None
        self._lock = threading.Lock()
        infos = [
            (s.shard_idx, s.seq_offset) if s is not None else None
            for s in self._slots
        ]
        for slot in self._slots:
            if slot is not None:
                try:
                    slot.reader.close()
                except Exception:
                    pass
        self._slots = [None] * self._pool_size
        if not reopen:
            return
        snap = self._last_consumed_state
        if isinstance(snap, dict) and snap.get("shard_stream") == INTERLEAVED_STATE_STREAM:
            try:
                self._load_interleaved_state_unlocked(snap)
                self._empty_epoch_streak = 0
                self._last_consumed_state = self._snapshot_state_unlocked()
                return
            except Exception:
                self._close_all_slots_unlocked()
                self._slots = [None] * self._pool_size
        # Fallback: reopen active shards at their current offsets.
        try:
            for i, info in enumerate(infos):
                if info is not None:
                    self._slots[i] = self._open_shard_unlocked(info[0], info[1])
        except BaseException:
            self._close_all_slots_unlocked()
            raise

    def _open_shard_unlocked(self, shard_idx: int, seq_offset: int = 0) -> _InterleaveSlot:
        path = self.shard_paths[shard_idx]
        hdr = read_logit_shard_header(path)
        _validate_shard_compat(
            hdr,
            path,
            vocab_size=self.vocab_size,
            top_k=self.top_k,
            seq_len=self.seq_len,
            stride=self.stride,
            has_logz=self._has_logz,
            compact_stride2=self._compact_stride2_flag,
            teacher=self.teacher,
            explicit_targets=self.explicit_targets,
            logz_temperature=self.logz_temperature,
        )
        off = min(max(int(seq_offset), 0), int(hdr.num_seqs))
        reader = _ShardChunkReader(
            path,
            validate_values=self.validate_values,
            chunk_target_bytes=self.chunk_target_bytes,
            want_logz=self.return_logz,
            start_seq=off,
            header=hdr,
        )
        return _InterleaveSlot(shard_idx, reader, off)

    def _open_next_unlocked(self) -> Optional[_InterleaveSlot]:
        """Open the next unopened shard, honoring any parked resume offset."""
        if self._next_open >= len(self._order):
            return None
        shard_idx = self._order[self._next_open]
        self._next_open += 1
        off = self._reopen_offsets.pop(shard_idx, 0)
        return self._open_shard_unlocked(shard_idx, off)

    def _fill_pool_unlocked(self) -> None:
        for i in range(len(self._slots)):
            if self._slots[i] is None:
                slot = self._open_next_unlocked()
                if slot is None:
                    break
                self._slots[i] = slot

    def _retire_slot_unlocked(self, slot_pos: int) -> None:
        slot = self._slots[slot_pos]
        if slot is not None:
            slot.reader.close()
            self._slots[slot_pos] = None
        new_slot = self._open_next_unlocked()
        if new_slot is not None:
            self._slots[slot_pos] = new_slot

    def _close_all_slots_unlocked(self) -> None:
        for i, slot in enumerate(self._slots):
            if slot is not None:
                slot.reader.close()
                self._slots[i] = None

    def _advance_epoch_unlocked(self) -> None:
        self._empty_epoch_streak += 1
        if self._empty_epoch_streak > 1:
            raise RuntimeError(
                "All logit shards appear to contain zero sequences; cannot build a batch"
            )
        self._epoch += 1
        self._order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(self._order)
        self._next_open = 0
        self._reopen_offsets.clear()
        self._rng = self._make_draw_rng()
        self._fill_pool_unlocked()

    def _draw_slot_unlocked(self) -> int:
        while True:
            active = [i for i, s in enumerate(self._slots) if s is not None]
            if not active:
                if self._next_open < len(self._order):
                    # unopened shards remain (e.g. defer_open start or a resume that
                    # restored empty slots): fill the pool before considering an
                    # epoch advance, so no epoch is skipped and none jumps early
                    self._fill_pool_unlocked()
                    continue
                self._advance_epoch_unlocked()
                continue
            pick = active[self._rng.randrange(len(active))]
            slot = self._slots[pick]
            assert slot is not None
            if slot.seq_offset >= slot.reader.num_seqs:
                self._retire_slot_unlocked(pick)
                continue
            return pick

    # -- batch building ------------------------------------------------------

    def _acquire_batch_buffers_unlocked(
        self, B: int, T: int, T_logits: int, K: int, full_overwrite: bool
    ) -> tuple[Any, ...]:
        alloc_logz = self.return_logz and self._has_logz
        if self.pin_memory and torch.cuda.is_available():
            if self._pin_ring is None:
                ring_size = max(self.prefetch_batches, 1) + self.min_pin_ring_slots + 3
                self._pin_ring = [
                    (
                        torch.empty((B, T), dtype=torch.int64, pin_memory=True),
                        torch.empty((B, T), dtype=torch.int64, pin_memory=True),
                        torch.empty((B, T_logits, K), dtype=torch.int32, pin_memory=True),
                        torch.empty((B, T_logits, K), dtype=torch.float16, pin_memory=True),
                        torch.empty((B, T), dtype=torch.bool, pin_memory=True),
                        (
                            torch.empty((B, T_logits), dtype=torch.float32, pin_memory=True)
                            if alloc_logz
                            else None
                        ),
                    )
                    for _ in range(ring_size)
                ]
            t_x, t_y, t_ids, t_lp, t_mask, t_logz = self._pin_ring[self._pin_ring_idx]
            self._pin_ring_idx = (self._pin_ring_idx + 1) % len(self._pin_ring)
            x_out = t_x.numpy()
            y_out = t_y.numpy()
            ids_out = t_ids.numpy()
            lp_out = t_lp.numpy()
            mask_out = t_mask.numpy()
            logz_out = t_logz.numpy() if t_logz is not None else None
            if not full_overwrite:
                ids_out.fill(0)
                lp_out.fill(0.0)
                if logz_out is not None:
                    logz_out.fill(0.0)
            if self.stride != 1:
                # stride>1 builders only write even mask positions; odd kl_mask
                # positions must never carry uninitialized garbage (compact_stride2
                # sets full_overwrite=True, which used to skip this fill on the
                # pinned ring).
                mask_out.fill(False)
            return (
                t_x, t_y, t_ids, t_lp, t_mask, t_logz,
                x_out, y_out, ids_out, lp_out, mask_out, logz_out,
            )

        x_out = np.empty((B, T), dtype=np.int64)
        y_out = np.empty((B, T), dtype=np.int64)
        if full_overwrite:
            ids_out = np.empty((B, T_logits, K), dtype=np.int32)
            lp_out = np.empty((B, T_logits, K), dtype=np.float16)
            logz_out = np.empty((B, T_logits), dtype=np.float32) if alloc_logz else None
        else:
            ids_out = np.zeros((B, T_logits, K), dtype=np.int32)
            lp_out = np.zeros((B, T_logits, K), dtype=np.float16)
            logz_out = np.zeros((B, T_logits), dtype=np.float32) if alloc_logz else None
        mask_out = np.empty((B, T), dtype=np.bool_) if self.stride == 1 else np.zeros((B, T), dtype=np.bool_)
        return (
            torch.from_numpy(x_out),
            torch.from_numpy(y_out),
            torch.from_numpy(ids_out),
            torch.from_numpy(lp_out),
            torch.from_numpy(mask_out),
            torch.from_numpy(logz_out) if logz_out is not None else None,
            x_out,
            y_out,
            ids_out,
            lp_out,
            mask_out,
            logz_out,
        )

    def _build_batch_unlocked(self) -> tuple[Any, ...]:
        B = self.batch_size
        T = self.seq_len
        K = self.top_k
        use_compact = self.compact_stride2 and self.stride == 2
        T_logits = logit_positions_per_seq(T, 2) if use_compact else T
        full_overwrite = (self.stride == 1) or use_compact

        (
            t_x, t_y, t_ids, t_lp, t_mask, t_logz,
            x_out, y_out, ids_out, lp_out, mask_out, logz_out,
        ) = self._acquire_batch_buffers_unlocked(B, T, T_logits, K, full_overwrite)
        batch_has_logz = logz_out is not None
        n_lsteps = logit_positions_per_seq(T, self.stride)

        filled = 0
        while filled < B:
            slot_pos = self._draw_slot_unlocked()
            slot = self._slots[slot_pos]
            assert slot is not None
            s0 = slot.seq_offset
            piece = slot.reader.read_seqs(s0, s0 + 1, copy=False)
            slot.seq_offset = s0 + 1
            self._empty_epoch_streak = 0

            x_row = piece["input_ids"][0, :T]
            y_row = piece["target_ids"][0, :T]
            ids_row = piece["topk_ids"][0]
            lp_row = piece["topk_logprobs"][0]
            logz_row = piece["topk_logz"]
            x_out[filled] = x_row
            y_out[filled] = y_row
            if batch_has_logz and logz_row is None:
                batch_has_logz = False
            if self.stride == 1:
                ids_out[filled, :T] = ids_row[:T]
                lp_out[filled, :T] = lp_row[:T]
                mask_out[filled, :T] = y_row != self.ignore_index
                if batch_has_logz and logz_out is not None and logz_row is not None:
                    logz_out[filled, :T] = logz_row[0, :T]
            elif use_compact:
                ids_out[filled, :n_lsteps] = ids_row[:n_lsteps]
                lp_out[filled, :n_lsteps] = lp_row[:n_lsteps]
                mask_out[filled, 0:T:2] = y_row[0:T:2] != self.ignore_index
                mask_out[filled, 1:T:2] = False
                if batch_has_logz and logz_out is not None and logz_row is not None:
                    logz_out[filled, :n_lsteps] = logz_row[0, :n_lsteps]
            else:
                ids_out[filled, 0:T:2] = ids_row[:n_lsteps]
                lp_out[filled, 0:T:2] = lp_row[:n_lsteps]
                mask_out[filled, 0:T:2] = y_row[0:T:2] != self.ignore_index
                mask_out[filled, 1:T:2] = False
                if batch_has_logz and logz_out is not None and logz_row is not None:
                    logz_out[filled, 0:T:2] = logz_row[0, :n_lsteps]
            # Drop zero-copy memoryviews before any subsequent read_seqs can resize bytearray buffers.
            del x_row, y_row, ids_row, lp_row, logz_row, piece
            filled += 1
            if slot.seq_offset >= slot.reader.num_seqs:
                self._retire_slot_unlocked(slot_pos)

        if self.return_logz:
            return t_x, t_y, t_ids, t_lp, t_mask, (t_logz if batch_has_logz else None)
        return t_x, t_y, t_ids, t_lp, t_mask

    # -- prefetch ------------------------------------------------------------

    def _start_prefetch(self) -> None:
        stop_ev = threading.Event()
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        self._stop_event = stop_ev
        self._queue = q
        self._thread = threading.Thread(
            target=self._prefetch_loop,
            args=(stop_ev, q),
            name="interleaved-logit-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _stop_prefetch(self) -> None:
        stop_ev = self._stop_event
        q = self._queue
        t = self._thread
        if stop_ev is not None:
            stop_ev.set()
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        self._stop_event = None
        self._thread = None
        self._queue = None

    def _prefetch_loop(self, stop_ev: threading.Event, q: queue.Queue[Any]) -> None:
        while not stop_ev.is_set():
            try:
                with self._lock:
                    batch = self._build_batch_unlocked()
                    state = self._snapshot_state_unlocked()
            except BaseException as err:
                while not stop_ev.is_set():
                    try:
                        q.put(("err", err), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                return
            while not stop_ev.is_set():
                try:
                    q.put(("ok", (batch, state)), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch_with_state(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if self._closed:
            raise RuntimeError(
                "InterleavedLogitShardStream is closed; construct a fresh stream "
                "(optionally via load_state_dict) instead of drawing batches"
            )
        self._handle_fork(reopen=True)
        if self._prefetch_error is not None:
            raise self._prefetch_error
        if self._queue is None and self._thread is None and self.prefetch_batches > 0:
            # lazy start for defer_open streams (prefetch begins on first draw)
            self._start_prefetch()
        if self._queue is not None:
            while True:
                try:
                    kind, payload = self._queue.get(timeout=0.5)
                    break
                except queue.Empty:
                    if self._prefetch_error is not None:
                        raise self._prefetch_error
                    t = self._thread
                    if t is None or not t.is_alive():
                        raise RuntimeError(
                            "InterleavedLogitShardStream prefetch worker exited unexpectedly"
                        )
            if kind == "err":
                self._prefetch_error = payload
                raise payload
            batch, state = payload
            self._last_consumed_state = state
            return batch, state
        with self._lock:
            batch = self._build_batch_unlocked()
            state = self._snapshot_state_unlocked()
            self._last_consumed_state = state
            return batch, state

    def next_batch(self) -> tuple[Any, ...]:
        batch, _ = self.next_batch_with_state()
        return batch

    # -- checkpointing --------------------------------------------------------

    def _snapshot_state_unlocked(self) -> dict[str, Any]:
        return {
            "shard_stream": INTERLEAVED_STATE_STREAM,
            "version": INTERLEAVED_STATE_VERSION,
            "epoch": self._epoch,
            "order": list(self._order),
            "shard_names": [self._shard_keys[i] for i in self._order],
            "next_open": self._next_open,
            "interleave_shards": self.interleave_shards,
            "pool": [
                (
                    None
                    if s is None
                    else {
                        "shard": s.shard_idx,
                        "name": self._shard_keys[s.shard_idx],
                        "seq_offset": s.seq_offset,
                    }
                )
                for s in self._slots
            ],
            "reopen_offsets": [
                [self._shard_keys[i], off] for i, off in sorted(self._reopen_offsets.items())
            ],
            "rng_state": _rng_state_to_list(self._rng.getstate()),
        }

    def state_dict(self) -> dict[str, Any]:
        snap = self._last_consumed_state
        return {
            "shard_stream": INTERLEAVED_STATE_STREAM,
            "version": INTERLEAVED_STATE_VERSION,
            "epoch": snap["epoch"],
            "order": list(snap["order"]),
            "shard_names": list(snap["shard_names"]),
            "next_open": snap["next_open"],
            "interleave_shards": snap["interleave_shards"],
            "pool": [None if e is None else dict(e) for e in snap["pool"]],
            "reopen_offsets": [list(e) for e in snap.get("reopen_offsets", [])],
            "rng_state": _rng_state_to_list(snap["rng_state"]),
        }

    def _fresh_start_unlocked(self) -> None:
        self._order = list(range(len(self.shard_paths)))
        if self.shuffle_shards:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(self._order)
        self._next_open = 0
        self._reopen_offsets.clear()
        self._rng = self._make_draw_rng()
        self._slots = [None] * self._pool_size
        try:
            self._fill_pool_unlocked()
        except BaseException:
            self._close_all_slots_unlocked()
            raise

    def _remap_order_by_names_unlocked(
        self, saved_names: list[Any]
    ) -> tuple[list[int], dict[int, int]]:
        """Map a saved shard-name order onto current shards (2-wave resume).

        Returns `(new_order, saved_pos_to_new_pos)`. Surviving saved shards keep their
        relative order at the front; unseen shards are appended (deterministically
        shuffled when `shuffle_shards=True`, mirroring the legacy P0 fix).
        """
        name_to_idx = {k: i for i, k in enumerate(self._shard_keys)}
        new_order: list[int] = []
        saved_pos_to_new_pos: dict[int, int] = {}
        for saved_pos, name in enumerate(saved_names):
            if name in name_to_idx:
                saved_pos_to_new_pos[saved_pos] = len(new_order)
                new_order.append(name_to_idx[name])
        saved_set = set(saved_names)
        unseen = [i for i, k in enumerate(self._shard_keys) if k not in saved_set]
        if self.shuffle_shards and len(unseen) > 1:
            rng = random.Random(self.seed + self._epoch + 1000)
            rng.shuffle(unseen)
        new_order.extend(unseen)
        return new_order, saved_pos_to_new_pos

    def _load_interleaved_state_unlocked(self, state: dict[str, Any]) -> None:
        self._epoch = int(state.get("epoch", 0))
        try:
            saved_k = int(state.get("interleave_shards", self.interleave_shards))
        except (TypeError, ValueError):
            saved_k = self.interleave_shards
        saved_k = min(max(saved_k, 1), MAX_INTERLEAVE_SHARDS)
        if self.adopt_saved_interleave:
            if saved_k != self.interleave_shards:
                warnings.warn(
                    f"checkpoint interleave_shards={saved_k} != constructor "
                    f"interleave_shards={self.interleave_shards}; adopting the checkpoint value "
                    "for exact resume",
                    UserWarning,
                    stacklevel=2,
                )
                self.interleave_shards = saved_k
        elif saved_k != self.interleave_shards:
            warnings.warn(
                f"explicit interleave_shards={self.interleave_shards} overrides checkpoint "
                f"K={saved_k}; surviving active slots are compacted and any surplus is "
                "parked at the head of the unopened queue (no sequences dropped)",
                UserWarning,
                stacklevel=2,
            )
        self._pool_size = max(1, min(self.interleave_shards, len(self.shard_paths)))
        saved_names = state.get("shard_names")
        saved_order = state.get("order")
        saved_next_open = int(state.get("next_open", 0))
        saved_pool = state.get("pool")
        name_to_idx = {k: i for i, k in enumerate(self._shard_keys)}

        if isinstance(saved_names, list) and len(saved_names) > 0:
            new_order, saved_pos_to_new_pos = self._remap_order_by_names_unlocked(saved_names)
            if not new_order:
                warnings.warn(
                    "No saved shard names match the current shard set; restarting data "
                    "order from scratch -- earlier shards will be REPLAYED.",
                    UserWarning,
                    stacklevel=2,
                )
                self._fresh_start_unlocked()
                return
            self._order = new_order
            self._next_open = sum(
                1
                for p in range(min(max(saved_next_open, 0), len(saved_names)))
                if p in saved_pos_to_new_pos
            )
        elif isinstance(saved_order, list) and len(saved_order) == len(self.shard_paths):
            # Legacy index-based resume (no shard names saved): warn that a changed
            # shard set with the same count would silently resume onto different data.
            warnings.warn(
                "Legacy index-based shard resume (no shard names in saved data_state): "
                "if the shard files changed since the checkpoint was saved, the cursor "
                "may point at different data (silent replay risk). Re-save checkpoints "
                "with name-based cursors to make resumes verifiable.",
                UserWarning,
                stacklevel=2,
            )
            self._order = [int(i) for i in saved_order]
            self._next_open = min(max(saved_next_open, 0), len(self._order))
        else:
            if saved_names or saved_order:
                warnings.warn(
                    "Saved shard cursor matched no current shards (shard set changed?); "
                    "restarting data order from scratch -- earlier shards will be REPLAYED. "
                    "Pass the original shard directory or start a fresh run.",
                    UserWarning,
                    stacklevel=2,
                )
            self._fresh_start_unlocked()
            return

        # restore parked reopen offsets (surplus active slots from a previous load)
        self._reopen_offsets = {}
        saved_reopen = state.get("reopen_offsets")
        if isinstance(saved_reopen, list):
            for entry in saved_reopen:
                if (
                    isinstance(entry, (list, tuple))
                    and len(entry) == 2
                    and isinstance(entry[0], str)
                ):
                    idx = name_to_idx.get(entry[0])
                    if idx is not None:
                        self._reopen_offsets[idx] = int(entry[1])

        # collect surviving active slots in saved slot order (deleted shards skipped)
        has_names = isinstance(saved_names, list) and len(saved_names) > 0
        survivors: list[tuple[int, int]] = []
        if isinstance(saved_pool, list):
            for entry in saved_pool:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                idx = name_to_idx.get(name) if isinstance(name, str) else None
                if idx is None and not has_names:
                    # index-only legacy states (no shard_names): the saved index is
                    # the only identity available. name-based states never fall back
                    # to indices, so a wave-2 shard inserted at index 0 can never
                    # match a different shard's old index and open the same shard twice.
                    sidx = entry.get("shard")
                    if isinstance(sidx, int) and 0 <= sidx < len(self.shard_paths):
                        idx = sidx
                if idx is None:
                    continue  # shard deleted since the checkpoint
                survivors.append((idx, int(entry.get("seq_offset", 0))))

        # compact survivors into slots 0.._pool_size-1; never drop them. any surplus
        # (explicit smaller K) is parked at the head of the unopened queue with its
        # offset so already-consumed sequences are not repeated. the refill sits inside
        # the same guard so a failed open closes already-opened slots immediately.
        self._slots = [None] * self._pool_size
        try:
            for pos, (idx, off) in enumerate(survivors[: self._pool_size]):
                self._slots[pos] = self._open_shard_unlocked(idx, off)
            surplus = survivors[self._pool_size :]
            if surplus:
                surplus_ids = {idx for idx, _ in surplus}
                kept_prefix = [
                    idx for idx in self._order[: self._next_open] if idx not in surplus_ids
                ]
                self._order = (
                    kept_prefix + [idx for idx, _ in surplus] + self._order[self._next_open :]
                )
                self._next_open = len(kept_prefix)
                for idx, off in surplus:
                    self._reopen_offsets[idx] = off
            # refill empty slots from the unopened queue so remaining epoch shards
            # (including newly appended wave-2 shards) are consumed in THIS epoch
            # instead of jumping straight to the next one
            self._fill_pool_unlocked()
        except BaseException:
            self._close_all_slots_unlocked()
            raise

        rng_state = state.get("rng_state")
        if rng_state is not None:
            try:
                self._rng.setstate(_rng_state_from_list(rng_state))
            except Exception:
                self._rng = self._make_draw_rng()
        else:
            self._rng = self._make_draw_rng()

    def _load_legacy_state_unlocked(self, state: dict[str, Any]) -> None:
        """Convert a legacy single-shard `data_state` dict into an equivalent pool state.

        Everything the legacy cursor had already consumed stays consumed (no drops, no
        duplicates going forward); the pool is filled from the legacy cursor position
        onward and mixing starts from there.
        """
        self._epoch = int(state.get("epoch", 0))
        saved_order = state.get("order")
        saved_names = state.get("shard_names")
        saved_order_idx = int(state.get("order_idx", 0))
        saved_seq_offset = int(state.get("seq_offset", 0))

        start_pos = 0
        start_offset = 0
        if isinstance(saved_names, list) and len(saved_names) > 0:
            new_order, saved_pos_to_new_pos = self._remap_order_by_names_unlocked(saved_names)
            if not new_order:
                warnings.warn(
                    "No saved shard names match the current shard set; restarting data "
                    "order from scratch -- earlier shards will be REPLAYED.",
                    UserWarning,
                    stacklevel=2,
                )
                self._fresh_start_unlocked()
                return
            self._order = new_order
            if saved_order_idx in saved_pos_to_new_pos:
                start_pos = saved_pos_to_new_pos[saved_order_idx]
                start_offset = saved_seq_offset
            else:
                # Current shard was deleted: continue at the next surviving saved shard
                # (coverage-preserving), else at the first unseen shard, else epoch done.
                start_pos = len(saved_pos_to_new_pos)
                for saved_pos in range(saved_order_idx + 1, len(saved_names)):
                    if saved_pos in saved_pos_to_new_pos:
                        start_pos = saved_pos_to_new_pos[saved_pos]
                        break
                start_offset = 0
        elif isinstance(saved_order, list) and len(saved_order) == len(self.shard_paths):
            self._order = [int(i) for i in saved_order]
            start_pos = min(max(saved_order_idx, 0), len(self._order))
            start_offset = saved_seq_offset
        else:
            self._fresh_start_unlocked()
            return

        self._rng = self._make_draw_rng()
        self._reopen_offsets = {}
        self._slots = [None] * self._pool_size
        self._next_open = min(start_pos, len(self._order))
        pos = start_pos
        try:
            for i in range(self._pool_size):
                if pos >= len(self._order):
                    break
                off = start_offset if pos == start_pos else 0
                self._slots[i] = self._open_shard_unlocked(self._order[pos], off)
                pos += 1
        except BaseException:
            self._close_all_slots_unlocked()
            raise
        self._next_open = pos

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._handle_fork(reopen=False)
        was_prefetching = self._thread is not None
        if was_prefetching:
            self._stop_prefetch()
        with self._lock:
            self._close_all_slots_unlocked()
            if isinstance(state, dict) and state.get("shard_stream") == INTERLEAVED_STATE_STREAM:
                self._load_interleaved_state_unlocked(state)
            else:
                self._load_legacy_state_unlocked(state)
            self._empty_epoch_streak = 0
            self._prefetch_error = None
            self._last_consumed_state = self._snapshot_state_unlocked()
            self._closed = False  # load revives a previously closed stream
        if was_prefetching:
            self._start_prefetch()

    # -- lifecycle ------------------------------------------------------------

    @property
    def has_logz(self) -> bool:
        return self._has_logz

    def close(self) -> None:
        self._handle_fork(reopen=False)
        self._stop_prefetch()
        with self._lock:
            self._close_all_slots_unlocked()
        self._closed = True

    def __del__(self) -> None:
        # best-effort FD hygiene when a stream is dropped without close()
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "InterleavedLogitShardStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
