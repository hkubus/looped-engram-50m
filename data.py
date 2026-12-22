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
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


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

    if manifest_file is not None:
        base_dir = manifest_file.parent
        data = json.loads(manifest_file.read_text(encoding="utf-8"))

        # Schema A: {"sources": [{"name": ..., "weight": ..., "shards": [...]}], "val_shards": [...]}
        if "sources" in data and isinstance(data["sources"], list):
            for entry in data["sources"]:
                name = str(entry.get("name", "default"))
                weight = float(entry.get("weight", 1.0))
                raw_shards = entry.get("shards", entry.get("files", []))
                paths: list[Path] = []
                for item in raw_shards:
                    fp = item["path"] if isinstance(item, dict) else str(item)
                    resolved = _resolve_shard_path(base_dir, fp)
                    if resolved.exists():
                        paths.append(resolved)
                if paths:
                    sources.append(ShardSource(name=name, weight=weight, paths=paths))
            for item in data.get("val_shards", data.get("val", [])):
                fp = item["path"] if isinstance(item, dict) else str(item)
                resolved = _resolve_shard_path(base_dir, fp)
                if resolved.exists():
                    val_paths.append(resolved)

        # Schema B: {"shards": [{"path": ..., "source": ..., "split": "train"|"val", "weight": ...}]}
        elif "shards" in data and isinstance(data["shards"], list):
            by_source: dict[str, list[Path]] = {}
            weights_by_source: dict[str, float] = {}
            for item in data["shards"]:
                if isinstance(item, str):
                    resolved = _resolve_shard_path(base_dir, item)
                    if resolved.exists():
                        if "val" in resolved.stem.lower():
                            val_paths.append(resolved)
                        else:
                            by_source.setdefault("default", []).append(resolved)
                            weights_by_source.setdefault("default", 1.0)
                    continue
                fp = item.get("path") or item.get("file") or item.get("filename")
                if not fp:
                    continue
                resolved = _resolve_shard_path(base_dir, str(fp))
                if not resolved.exists():
                    continue
                split = str(item.get("split", "train")).lower()
                if split == "val" or split == "validation":
                    val_paths.append(resolved)
                else:
                    src = str(item.get("source", item.get("domain", "default")))
                    by_source.setdefault(src, []).append(resolved)
                    if "weight" in item:
                        weights_by_source[src] = float(item["weight"])
                    else:
                        weights_by_source.setdefault(src, 1.0)
            for src, paths in by_source.items():
                sources.append(ShardSource(name=src, weight=weights_by_source[src], paths=paths))

        # Schema C: {"train": [...], "val": [...]}
        elif "train" in data:
            train_paths = [
                _resolve_shard_path(base_dir, x["path"] if isinstance(x, dict) else str(x))
                for x in data["train"]
            ]
            train_paths = [x for x in train_paths if x.exists()]
            if train_paths:
                sources.append(ShardSource(name="default", weight=1.0, paths=train_paths))
            for x in data.get("val", []):
                resolved = _resolve_shard_path(base_dir, x["path"] if isinstance(x, dict) else str(x))
                if resolved.exists():
                    val_paths.append(resolved)
    else:
        if p.is_dir():
            matched = sorted(p.rglob("*.bin"))
        else:
            matched = sorted(Path(m) for m in glob.glob(s_path, recursive=True))
        train_files: list[Path] = []
        for f in matched:
            if not f.is_file():
                continue
            if "val" in f.stem.lower():
                val_paths.append(f)
            else:
                train_files.append(f)
        if train_files:
            sources.append(ShardSource(name="default", weight=1.0, paths=train_files))

    if not sources:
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
        self._mm = np.memmap(path, dtype=np.uint32, mode="r")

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
    ) -> None:
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.prefetch_batches = int(prefetch_batches)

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
                first_mm = np.memmap(self.sources[0].paths[0], dtype=np.uint32, mode="r")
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
        self._queue: Optional[queue.Queue[tuple[torch.Tensor, torch.Tensor]]] = None
        self._thread: Optional[threading.Thread] = None

        if self.prefetch_batches > 0:
            self._start_prefetch()

    def _produce_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_len = self.seq_len + 1
        rows: list[np.ndarray] = []
        with self._lock:
            for _ in range(self.batch_size):
                if len(self._cursors) == 1:
                    cur = self._cursors[0]
                else:
                    cur = self._rng.choices(self._cursors, weights=self._weights, k=1)[0]
                rows.append(cur.read_tokens(chunk_len))
        arr = np.stack(rows, axis=0)
        t = torch.from_numpy(arr)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def _prefetch_loop(self) -> None:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                batch = self._produce_batch()
            except Exception:
                break
            while not self._stop_event.is_set():
                try:
                    self._queue.put(batch, timeout=0.1)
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

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._queue is not None:
            return self._queue.get()
        return self._produce_batch()

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cursors": [c.state_dict() for c in self._cursors],
                "rng_state": self._rng.getstate(),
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
        if was_prefetching:
            self._start_prefetch()

    def close(self) -> None:
        self._stop_prefetch()
