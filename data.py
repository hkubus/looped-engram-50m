"""Pre-tokenized uint32 .bin memmap shard loader with multi-source mixing and async prefetching.

Supports:
  - manifest.json (multi-source weighted mixing + optional explicit val shards)
  - directory or glob pattern of uint32 .bin files
  - deterministic state_dict / load_state_dict for exact resume
  - background thread prefetch queue
"""

from __future__ import annotations

import glob
import json
import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


@dataclass
class ShardSource:
    name: str
    weight: float
    paths: list[Path]


def _resolve_shard_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    if p.name.endswith(".bin.zst"):
        p = p.with_name(p.name[:-4])
    return p


def _raw_manifest_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _memmap_bin(path: Path) -> np.memmap:
    if path.suffix.lower() == ".zst" or path.name.lower().endswith(".zst"):
        raise ValueError(
            f"Cannot memmap compressed .zst shard directly: {path}. "
            f"Decompress to .bin first (e.g. `zstd -d {path}`)."
        )
    return np.memmap(path, dtype=np.uint32, mode="r")


def _extract_shard_field(item: dict[str, Any]) -> Optional[str]:
    fp = item.get("path") or item.get("file") or item.get("filename") or item.get("name")
    return str(fp) if fp else None


def _extract_source_name(item: dict[str, Any]) -> str:
    return str(item.get("source") or item.get("dataset") or item.get("domain") or "default")


def parse_source_weights(spec: str) -> dict[str, float]:
    """Parse 'fineweb=0.6,math=0.2,code=0.2' into a dict."""
    out: dict[str, float] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid source weight entry {part!r}; expected name=weight")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def discover_shards(
    data_path: str | Path,
    source_weights_override: Optional[dict[str, float]] = None,
) -> tuple[list[ShardSource], list[Path]]:
    """Discover training ShardSources and optional validation shard paths.

    Accepted inputs for `data_path`:
      1. Path to a `manifest.json` file.
      2. Path to a directory containing `manifest.json` (used if present) or `*.bin` files.
      3. Glob pattern matching `.bin` files (e.g. `/data/shards/*.bin`).
    """
    s_path = str(data_path)
    p = Path(s_path)
    manifest_file: Optional[Path] = None

    if p.is_file() and p.suffix == ".json":
        manifest_file = p
    elif p.is_dir() and (p / "manifest.json").is_file():
        manifest_file = p / "manifest.json"

    val_paths: list[Path] = []
    sources: list[ShardSource] = []
    uncompressed_missing_zst: list[Path] = []

    if manifest_file is not None:
        base_dir = manifest_file.parent
        data = json.loads(manifest_file.read_text(encoding="utf-8"))

        # Schema A: {"sources": [{"name": ..., "weight": ..., "shards": [...]}], "val_shards": [...]}
        if "sources" in data and isinstance(data["sources"], list):
            for entry in data["sources"]:
                name = str(entry.get("name", entry.get("dataset", "default")))
                weight = float(entry.get("weight", 1.0))
                raw_shards = entry.get("shards", entry.get("files", []))
                paths: list[Path] = []
                for item in raw_shards:
                    fp = _extract_shard_field(item) if isinstance(item, dict) else str(item)
                    if not fp:
                        continue
                    resolved = _resolve_shard_path(base_dir, fp)
                    if resolved.exists():
                        paths.append(resolved)
                    elif fp.endswith(".zst") and _raw_manifest_path(base_dir, fp).exists():
                        uncompressed_missing_zst.append(_raw_manifest_path(base_dir, fp))
                if paths:
                    sources.append(ShardSource(name=name, weight=weight, paths=paths))
            for item in data.get("val_shards", data.get("val", [])):
                fp = _extract_shard_field(item) if isinstance(item, dict) else str(item)
                if not fp:
                    continue
                resolved = _resolve_shard_path(base_dir, fp)
                if resolved.exists():
                    val_paths.append(resolved)

        # Schema B: {"shards": [{"path"|"name": ..., "source"|"dataset": ..., "split": "train"|"val", "weight": ...}]}
        elif "shards" in data and isinstance(data["shards"], list):
            by_source: dict[str, list[Path]] = {}
            explicit_weights: dict[str, float] = {}
            tokens_by_source: dict[str, int] = {}
            for item in data["shards"]:
                if isinstance(item, str):
                    resolved = _resolve_shard_path(base_dir, item)
                    if resolved.exists():
                        if "val" in resolved.stem.lower():
                            val_paths.append(resolved)
                        else:
                            by_source.setdefault("default", []).append(resolved)
                    elif item.endswith(".zst") and _raw_manifest_path(base_dir, item).exists():
                        uncompressed_missing_zst.append(_raw_manifest_path(base_dir, item))
                    continue
                fp = _extract_shard_field(item)
                if not fp:
                    continue
                resolved = _resolve_shard_path(base_dir, fp)
                if not resolved.exists():
                    if fp.endswith(".zst") and _raw_manifest_path(base_dir, fp).exists():
                        uncompressed_missing_zst.append(_raw_manifest_path(base_dir, fp))
                    continue
                split = str(item.get("split", "train")).lower()
                if split == "val" or split == "validation":
                    val_paths.append(resolved)
                else:
                    src = _extract_source_name(item)
                    by_source.setdefault(src, []).append(resolved)
                    if "weight" in item and item["weight"] is not None:
                        explicit_weights[src] = float(item["weight"])
                    if "tokens" in item and item["tokens"] is not None:
                        tokens_by_source[src] = tokens_by_source.get(src, 0) + int(item["tokens"])
            for src, paths in by_source.items():
                if src in explicit_weights:
                    w = explicit_weights[src]
                elif tokens_by_source.get(src, 0) > 0:
                    w = float(tokens_by_source[src])
                else:
                    w = float(len(paths))
                sources.append(ShardSource(name=src, weight=w, paths=paths))

        # Schema C: {"train": [...], "val": [...]}
        elif "train" in data:
            train_paths: list[Path] = []
            for x in data["train"]:
                fp = _extract_shard_field(x) if isinstance(x, dict) else str(x)
                if not fp:
                    continue
                resolved = _resolve_shard_path(base_dir, fp)
                if resolved.exists():
                    train_paths.append(resolved)
                elif fp.endswith(".zst") and _raw_manifest_path(base_dir, fp).exists():
                    uncompressed_missing_zst.append(_raw_manifest_path(base_dir, fp))
            if train_paths:
                sources.append(ShardSource(name="default", weight=1.0, paths=train_paths))
            for x in data.get("val", []):
                fp = _extract_shard_field(x) if isinstance(x, dict) else str(x)
                if not fp:
                    continue
                resolved = _resolve_shard_path(base_dir, fp)
                if resolved.exists():
                    val_paths.append(resolved)
    else:
        if p.is_file() and (p.suffix.lower() == ".zst" or p.name.lower().endswith(".zst")):
            raise ValueError(
                f"Cannot memmap compressed .zst shard directly: {p}. Decompress to .bin first."
            )
        if p.is_dir():
            matched = sorted(p.rglob("*.bin"))
        else:
            matched = sorted(Path(m) for m in glob.glob(s_path, recursive=True))
        train_files: list[Path] = []
        for f in matched:
            if not f.is_file():
                continue
            if f.suffix.lower() == ".zst" or f.name.lower().endswith(".zst"):
                raise ValueError(
                    f"Cannot memmap compressed .zst shard directly: {f}. Decompress to .bin first."
                )
            if "val" in f.stem.lower():
                val_paths.append(f)
            else:
                train_files.append(f)
        if train_files:
            sources.append(ShardSource(name="default", weight=1.0, paths=train_files))

    if not sources:
        if uncompressed_missing_zst:
            raise ValueError(
                f"Found compressed .zst shard(s) (e.g. {uncompressed_missing_zst[0]}) "
                f"without decompressed .bin files. Decompress with `zstd -d` first."
            )
        raise FileNotFoundError(f"No training .bin shards found at {data_path!r}")

    if source_weights_override:
        for src in sources:
            if src.name in source_weights_override:
                src.weight = float(source_weights_override[src.name])

    # Normalize weights
    total_w = sum(max(0.0, s.weight) for s in sources)
    if total_w <= 0.0:
        raise ValueError("Total shard source weight must be positive")
    for s in sources:
        s.weight = max(0.0, s.weight) / total_w

    return sources, val_paths


class _SourceCursor:
    """Sequential memmap cursor over a list of uint32 .bin shards for one data source."""

    def __init__(self, source: ShardSource, min_offset_first_shard: int = 0) -> None:
        self.source = source
        self.min_offset_first_shard = int(min_offset_first_shard)
        self.shard_idx = 0
        self.offset = self.min_offset_first_shard
        self.epoch = 0
        self._mm: Optional[np.memmap] = None
        self._open_shard(0)

    def _open_shard(self, idx: int) -> None:
        self.shard_idx = idx % len(self.source.paths)
        path = self.source.paths[self.shard_idx]
        self._mm = _memmap_bin(path)

    def read_tokens(self, n: int) -> np.ndarray:
        """Read exactly n uint32 tokens, wrapping cleanly across shards/epochs."""
        assert self._mm is not None
        out = np.empty(n, dtype=np.int64)
        filled = 0
        while filled < n:
            avail = len(self._mm) - self.offset
            if avail <= 0:
                next_idx = self.shard_idx + 1
                if next_idx >= len(self.source.paths):
                    next_idx = 0
                    self.epoch += 1
                self._open_shard(next_idx)
                self.offset = self.min_offset_first_shard if self.shard_idx == 0 else 0
                avail = len(self._mm) - self.offset
                if avail <= 0:
                    raise ValueError(f"Shard {self.source.paths[self.shard_idx]} has no readable tokens")
            take = min(n - filled, avail)
            out[filled : filled + take] = self._mm[self.offset : self.offset + take]
            self.offset += take
            filled += take
        return out

    def state_dict(self) -> dict[str, int]:
        return {
            "shard_idx": self.shard_idx,
            "offset": self.offset,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        self._open_shard(int(state["shard_idx"]))
        self.offset = int(state["offset"])
        self.epoch = int(state.get("epoch", 0))


class BinShardStream:
    """Weighted multi-source uint32 .bin memmap loader with optional background prefetch."""

    def __init__(
        self,
        data_path: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        val_batches: int = 16,
        source_weights: Optional[dict[str, float]] = None,
        prefetch_batches: int = 4,
        pin_memory: bool = False,
    ) -> None:
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.prefetch_batches = int(prefetch_batches)
        self.pin_memory = bool(pin_memory)

        self.sources, val_paths = discover_shards(data_path, source_weights)
        self._rng = random.Random(self.seed)

        chunk_len = self.seq_len + 1
        needed_val_tokens = val_batches * self.batch_size * chunk_len

        # Build leak-free validation batches
        self.val_data: list[tuple[torch.Tensor, torch.Tensor]] = []
        val_reserve_from_first = 0
        if val_batches > 0:
            if val_paths:
                val_cursor = _SourceCursor(ShardSource("val", 1.0, val_paths))
                for _ in range(val_batches):
                    arr = val_cursor.read_tokens(self.batch_size * chunk_len)
                    t = torch.from_numpy(arr).view(self.batch_size, chunk_len)
                    self.val_data.append((t[:, :-1].contiguous(), t[:, 1:].contiguous()))
            else:
                # Reserve validation slice from the front of source 0's first shard
                first_mm = _memmap_bin(self.sources[0].paths[0])
                if len(first_mm) > needed_val_tokens + chunk_len:
                    val_reserve_from_first = needed_val_tokens
                val_cursor = _SourceCursor(self.sources[0])
                for _ in range(val_batches):
                    arr = val_cursor.read_tokens(self.batch_size * chunk_len)
                    t = torch.from_numpy(arr).view(self.batch_size, chunk_len)
                    self.val_data.append((t[:, :-1].contiguous(), t[:, 1:].contiguous()))

        self._cursors: list[_SourceCursor] = []
        for idx, src in enumerate(self.sources):
            min_off = val_reserve_from_first if idx == 0 else 0
            self._cursors.append(_SourceCursor(src, min_offset_first_shard=min_off))

        self._weights = [s.weight for s in self.sources]
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: Optional[
            queue.Queue[tuple[Optional[tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]], Optional[BaseException]]]
        ] = None
        self._thread: Optional[threading.Thread] = None
        self._last_consumed_state: dict[str, Any] = self._snapshot_state_unlocked()

        if self.prefetch_batches > 0:
            self._start_prefetch()

    def _snapshot_state_unlocked(self) -> dict[str, Any]:
        return {
            "cursors": [c.state_dict() for c in self._cursors],
            "rng_state": self._rng.getstate(),
        }

    def _produce_batch_with_state(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        chunk_len = self.seq_len + 1
        rows: list[np.ndarray] = []
        with self._lock:
            for _ in range(self.batch_size):
                if len(self._cursors) == 1:
                    cur = self._cursors[0]
                else:
                    cur = self._rng.choices(self._cursors, weights=self._weights, k=1)[0]
                rows.append(cur.read_tokens(chunk_len))
            state_snapshot = self._snapshot_state_unlocked()
        arr = np.stack(rows, axis=0)
        t = torch.from_numpy(arr)
        x = t[:, :-1].contiguous()
        y = t[:, 1:].contiguous()
        if self.pin_memory and torch.cuda.is_available():
            x = x.pin_memory()
            y = y.pin_memory()
        batch = (x, y)
        return batch, state_snapshot

    def _produce_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _ = self._produce_batch_with_state()
        return batch

    def _prefetch_loop(self) -> None:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                payload = self._produce_batch_with_state()
                item = (payload, None)
            except BaseException as exc:
                err_item = (None, exc)
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(err_item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                break
            while not self._stop_event.is_set():
                try:
                    self._queue.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _start_prefetch(self) -> None:
        self._stop_event.clear()
        self._queue = queue.Queue(maxsize=self.prefetch_batches)
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _stop_prefetch(self) -> None:
        self._stop_event.set()
        if self._queue is not None:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._queue = None

    def next_batch_with_state(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
        if self._queue is not None:
            payload, exc = self._queue.get()
            if exc is not None:
                raise exc
            assert payload is not None
            batch, state_snapshot = payload
            with self._lock:
                self._last_consumed_state = state_snapshot
            return batch, {
                "cursors": [dict(c) for c in state_snapshot["cursors"]],
                "rng_state": state_snapshot["rng_state"],
            }
        batch, state_snapshot = self._produce_batch_with_state()
        with self._lock:
            self._last_consumed_state = state_snapshot
        return batch, {
            "cursors": [dict(c) for c in state_snapshot["cursors"]],
            "rng_state": state_snapshot["rng_state"],
        }

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _ = self.next_batch_with_state()
        return batch

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cursors": [dict(c) for c in self._last_consumed_state["cursors"]],
                "rng_state": self._last_consumed_state["rng_state"],
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        was_prefetching = self._thread is not None
        if was_prefetching:
            self._stop_prefetch()
        with self._lock:
            for cur, c_state in zip(self._cursors, state["cursors"]):
                cur.load_state_dict(c_state)
            if "rng_state" in state:
                self._rng.setstate(state["rng_state"])
            self._last_consumed_state = self._snapshot_state_unlocked()
        if was_prefetching:
            self._start_prefetch()

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        """Update (batch_size, seq_len) cleanly, rewinding any unconsumed prefetched batches."""
        new_bs = int(batch_size)
        new_sl = int(seq_len)
        if new_bs == self.batch_size and new_sl == self.seq_len:
            return
        was_prefetching = self._thread is not None
        if was_prefetching:
            self._stop_prefetch()
        with self._lock:
            # Rewind cursors & RNG to the last actually consumed batch so zero tokens are skipped.
            for cur, c_state in zip(self._cursors, self._last_consumed_state["cursors"]):
                cur.load_state_dict(c_state)
            if "rng_state" in self._last_consumed_state:
                self._rng.setstate(self._last_consumed_state["rng_state"])
            self.batch_size = new_bs
            self.seq_len = new_sl
            self._last_consumed_state = self._snapshot_state_unlocked()
        if was_prefetching:
            self._start_prefetch()

    def close(self) -> None:
        self._stop_prefetch()


class CUDAStreamPrefetcher:
    """Async double-buffered H2D prefetcher using a dedicated CUDA copy stream.

    Overlaps pinned host-to-device copies of the next microbatch with GPU compute on
    the current microbatch without any CPU-GPU synchronization stalls, while preserving
    exact `state_dict()` cursor snapshots and `set_shape()` rewinding.
    On CPU (or when `enabled=False`), acts as a zero-overhead passthrough.
    """

    def __init__(
        self,
        stream: Any,
        device: torch.device,
        enabled: bool = True,
    ) -> None:
        self.stream = stream
        self.device = device
        self.use_cuda_stream = bool(enabled and device.type == "cuda")
        self._copy_stream = (
            torch.cuda.Stream(device=device) if self.use_cuda_stream else None
        )
        self._next_gpu_batch: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._next_state: Optional[dict[str, Any]] = None
        self._last_consumed_state: Optional[dict[str, Any]] = (
            stream.state_dict() if hasattr(stream, "state_dict") else None
        )

    def _fetch_cpu(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], Optional[dict[str, Any]]]:
        if hasattr(self.stream, "next_batch_with_state"):
            return self.stream.next_batch_with_state()
        batch = self.stream.next_batch()
        st = self.stream.state_dict() if hasattr(self.stream, "state_dict") else None
        return batch, st

    def _enqueue_next(self) -> None:
        assert self._copy_stream is not None
        (cpu_x, cpu_y), st = self._fetch_cpu()
        with torch.cuda.stream(self._copy_stream):
            gx = cpu_x.to(self.device, non_blocking=True)
            gy = cpu_y.to(self.device, non_blocking=True)
        self._next_gpu_batch = (gx, gy)
        self._next_state = st

    def _discard_staged(self) -> None:
        if self._next_gpu_batch is not None:
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            self._next_gpu_batch = None
            self._next_state = None

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_cuda_stream:
            (x, y), st = self._fetch_cpu()
            self._last_consumed_state = st
            if x.device != self.device:
                x = x.to(self.device, non_blocking=True)
            if y.device != self.device:
                y = y.to(self.device, non_blocking=True)
            return x, y

        if self._next_gpu_batch is None:
            self._enqueue_next()
        assert self._copy_stream is not None and self._next_gpu_batch is not None

        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_stream(self._copy_stream)
        gx, gy = self._next_gpu_batch
        gx.record_stream(cur_stream)
        gy.record_stream(cur_stream)
        self._last_consumed_state = self._next_state
        self._next_gpu_batch = None
        self._next_state = None
        # Immediately overlap next H2D copy with GPU compute on (gx, gy).
        self._enqueue_next()
        return gx, gy

    def state_dict(self) -> Optional[dict[str, Any]]:
        if self._last_consumed_state is not None:
            return self._last_consumed_state
        if hasattr(self.stream, "state_dict"):
            return self.stream.state_dict()
        return None

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._discard_staged()
        if hasattr(self.stream, "load_state_dict"):
            self.stream.load_state_dict(state)
        self._last_consumed_state = (
            self.stream.state_dict() if hasattr(self.stream, "state_dict") else None
        )

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        had_staged = self._next_gpu_batch is not None
        self._discard_staged()
        if (
            had_staged
            and self._last_consumed_state is not None
            and hasattr(self.stream, "load_state_dict")
        ):
            self.stream.load_state_dict(self._last_consumed_state)
        if hasattr(self.stream, "set_shape"):
            self.stream.set_shape(batch_size, seq_len)
        self._last_consumed_state = (
            self.stream.state_dict() if hasattr(self.stream, "state_dict") else None
        )

    def close(self) -> None:
        self._discard_staged()
        if hasattr(self.stream, "close"):
            self.stream.close()
