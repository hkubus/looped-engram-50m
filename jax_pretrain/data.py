"""Streaming .bin / .bin.zst multi-domain data loader for pure JAX pretraining (Kaggle TPU).

Part of the pure JAX + Optax Stage 1 pretrain port (see docs/JAX_TPU_PORT_HANDOFF.md).
Kaggle sessions have a 20 GB disk limit, so shards are streamed and decompressed
on-the-fly into a small /tmp LRU cache (never more than ``max_tmp_shards`` files).

Features:
  - Local directory / ``manifest.json`` (schemas A/B/C/D, same as root ``data.py``) / glob
    of uint32 little-endian ``.bin`` OR ``.bin.zst`` shards.
  - Remote HTTP/HTTPS shard URLs (cp.hkub.us, HuggingFace) listed in a local or remote
    manifest JSON or a plain URL-list file; ``.bin.zst`` shards are streaming-decompressed
    with ``zstandard.ZstdDecompressor().stream_reader(...)`` into the /tmp cache.
  - Weighted multi-domain interleaving with ``parse_source_weights`` and deterministic
    shard-index + token-offset cursors; ``state_dict()`` / ``load_state_dict()`` give exact
    resume across 9h Kaggle sessions.
  - ``SyntheticTokenStream`` (pure NumPy, deterministic) for smoke tests & benchmarks.
  - ``PrefetchingDataLoader``: background CPU thread(s) produce int32 batches, run
    ``EngramCPUHasher.hash_batch`` on CPU (when ``use_engram``), and optionally
    double-buffer batches onto TPU/JAX devices via ``jax.device_put`` in a 2-slot queue.

This module deliberately does NOT import torch or jax at module level (jax is imported
lazily only when ``device_sharding`` is used), so it stays usable in minimal environments.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import threading
import time
import urllib.parse
import uuid
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np

_VAL_STEM_RE = re.compile(r"(^|[_\-.])(val|valid|validation)([_\-.0-9]|$)")

_CRED_ENV_VARS = ("CP_HKUB_TOKEN", "CP_HKUB_AUTH", "CP_HKUB_USER", "CP_HKUB_PASS")


# ---------------------------------------------------------------------------
# Credentials (never logged)
# ---------------------------------------------------------------------------


def _env_auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    token = os.environ.get("CP_HKUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    elif os.environ.get("CP_HKUB_AUTH"):
        headers["Authorization"] = os.environ["CP_HKUB_AUTH"]
    return headers


def _env_auth_tuple() -> Optional[tuple[str, str]]:
    user = os.environ.get("CP_HKUB_USER")
    if user:
        return (user, os.environ.get("CP_HKUB_PASS", ""))
    return None


def _sanitize_message(msg: str) -> str:
    for var in _CRED_ENV_VARS:
        val = os.environ.get(var)
        if val:
            msg = msg.replace(val, "***")
    return msg


def _is_url(spec: str) -> bool:
    return spec.startswith("http://") or spec.startswith("https://")


def _url_path(spec: str) -> str:
    """Return the path component of a URL (stripping query/fragment), or spec unchanged."""
    if _is_url(spec):
        return urllib.parse.urlsplit(spec).path
    return spec


def _is_retriable_exc(exc: BaseException) -> bool:
    """Return True for transient HTTP/network/stream/zstd errors worth retrying.

    Note: ``requests.RequestException`` subclasses ``OSError`` in Python 3, so we
    check ``requests.HTTPError`` first to avoid retrying non-transient 4xx errors
    (e.g. 401/403/404) while still retrying 429 and 5xx.
    """
    try:
        import requests

        if isinstance(exc, requests.HTTPError):
            resp = getattr(exc, "response", None)
            if resp is not None:
                code = int(getattr(resp, "status_code", 0))
                return code == 429 or 500 <= code < 600
            return True
        if isinstance(exc, requests.RequestException):
            return True
    except ImportError:
        pass
    if isinstance(exc, OSError):
        return True
    try:
        import zstandard

        if isinstance(exc, zstandard.ZstdError):
            return True
    except ImportError:
        pass
    mod = getattr(type(exc), "__module__", "") or ""
    if mod.startswith("urllib3"):
        return True
    return False


def _retry_call(
    fn: Any,
    *,
    attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    desc: str = "remote fetch",
) -> Any:
    """Execute ``fn()`` with exponential backoff on transient network/stream errors."""
    n = max(1, int(attempts))
    for attempt in range(1, n + 1):
        try:
            return fn()
        except BaseException as exc:
            if attempt >= n or not _is_retriable_exc(exc):
                raise
            delay = min(max_delay, base_delay * (2.0 ** (attempt - 1)))
            print(
                f"[data] warning: {desc} failed (attempt {attempt}/{n}): "
                f"{_sanitize_message(str(exc))}; retrying in {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


# P2-14: manifest startup retry policy. Kaggle leases queue for hours; a brief
# cp.hkub.us / network blip at startup must not abort the whole run. Tunable via
# env vars so unit tests can keep sleeps instant.
_MANIFEST_FETCH_RETRIES = int(os.environ.get("JAX_MANIFEST_FETCH_RETRIES", "8"))
_MANIFEST_FETCH_BACKOFF = float(os.environ.get("JAX_MANIFEST_FETCH_BACKOFF", "2.0"))
_MANIFEST_FETCH_MAX_DELAY = float(os.environ.get("JAX_MANIFEST_FETCH_MAX_DELAY", "30.0"))
_MANIFEST_FETCH_TIMEOUT = float(os.environ.get("JAX_MANIFEST_FETCH_TIMEOUT", "60.0"))


# ---------------------------------------------------------------------------
# Manifest discovery (schemas A/B/C/D mirrored from root data.py, + .zst & URLs)
# ---------------------------------------------------------------------------


@dataclass
class ShardSource:
    name: str
    weight: float
    paths: list[str]  # local absolute paths or http(s) URLs


def _is_val_stem(stem: str) -> bool:
    return bool(_VAL_STEM_RE.search(stem.lower()))


def _stem_of(spec: str) -> str:
    """Filename stem with .zst / .bin stripped (for val-stem detection)."""
    name = _url_path(spec).rsplit("/", 1)[-1]
    lower = name.lower()
    if lower.endswith(".zst"):
        name = name[:-4]
        lower = lower[:-4]
    if lower.endswith(".bin"):
        name = name[:-4]
    return name


def parse_source_weights(spec: str) -> dict[str, float]:
    """Parse 'fineweb=0.6,math=0.2,code=0.2' into a dict (same semantics as root data.py)."""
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
        key = k.strip()
        if not key:
            raise ValueError(f"Empty source name in weight entry {part!r}")
        if key in out:
            raise ValueError(f"Duplicate source weight entry for {key!r}")
        w = float(v.strip())
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Source weight for {key!r} must be finite and non-negative, got {w}")
        out[key] = w
    return out


def _extract_shard_field(item: Any) -> Optional[str]:
    if isinstance(item, dict):
        fp = item.get("path") or item.get("file") or item.get("filename") or item.get("name")
    else:
        fp = item
    if fp is None or fp == "":
        return None
    if not isinstance(fp, str):
        raise ValueError(f"Shard path field must be a string, got {type(fp).__name__}: {fp!r}")
    return fp


def _extract_source_name(item: dict[str, Any]) -> str:
    return str(item.get("source") or item.get("dataset") or item.get("domain") or "default")


def _resolve_spec(base: str, raw_path: str) -> str:
    """Resolve a manifest shard entry against the manifest base (local dir or URL prefix)."""
    if _is_url(raw_path):
        return raw_path
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    if _is_url(base):
        raw_parts = urllib.parse.urlsplit(raw_path)
        quoted_path = urllib.parse.quote(raw_parts.path.lstrip("/"), safe="/")
        joined = base.rstrip("/") + "/" + quoted_path
        if raw_parts.query:
            joined += "?" + raw_parts.query
        if raw_parts.fragment:
            joined += "#" + raw_parts.fragment
        return joined
    return str((Path(base) / p).resolve())


def _check_local_spec(spec: str) -> bool:
    """Validate a local shard spec. Returns True if usable, False if missing.

    Raises ValueError for malformed local .bin files (mirroring root data.py).
    """
    if _is_url(spec):
        return True  # remote shards are validated lazily at read time
    p = Path(spec)
    if not p.is_file():
        return False
    if p.name.lower().endswith(".zst"):
        return p.stat().st_size > 0
    size = p.stat().st_size
    if size <= 0 or (size % 4) != 0:
        raise ValueError(
            f"Invalid uint32 .bin shard {p}: size={size} bytes (must be > 0 and divisible by 4)."
        )
    return True


def _fetch_json_url(
    url: str,
    timeout: Optional[float] = None,
    retries: Optional[int] = None,
    backoff: Optional[float] = None,
    max_delay: Optional[float] = None,
) -> Any:
    import requests

    eff_timeout = _MANIFEST_FETCH_TIMEOUT if timeout is None else float(timeout)
    eff_retries = _MANIFEST_FETCH_RETRIES if retries is None else int(retries)
    eff_backoff = _MANIFEST_FETCH_BACKOFF if backoff is None else float(backoff)
    eff_max_delay = _MANIFEST_FETCH_MAX_DELAY if max_delay is None else float(max_delay)

    def _do() -> Any:
        resp = requests.get(
            url, headers=_env_auth_headers(), auth=_env_auth_tuple(), timeout=eff_timeout
        )
        try:
            resp.raise_for_status()
            return resp.json()
        finally:
            resp.close()

    return _retry_call(
        _do,
        attempts=eff_retries,
        base_delay=eff_backoff,
        max_delay=eff_max_delay,
        desc=f"GET {url}",
    )


def _parse_manifest(
    data: Any,
    base: str,
    sources: list[ShardSource],
    val_paths: list[str],
) -> None:
    """Parse manifest schemas A/B/C/D into sources/val_paths (paths kept as strings)."""
    if isinstance(data, list):
        # Schema D: plain list of shard specs (strings or objects).
        _parse_manifest({"shards": data}, base, sources, val_paths)
        return
    if not isinstance(data, dict):
        raise ValueError(f"Manifest root must be a JSON object or list, got {type(data).__name__}")

    seen: set[str] = set()
    train_specs: set[str] = set()
    overlap_specs: set[str] = set()
    by_source: dict[str, list[str]] = {}
    explicit_weights: dict[str, float] = {}
    tokens_by_source: dict[str, int] = {}
    source_order: list[str] = []

    def add_train(spec: str, source_name: str) -> bool:
        if spec in val_paths:
            warnings.warn(
                f"manifest lists validation shard {spec!r} inside train sources; "
                "excluding it from training so val_paths stays disjoint from train",
                RuntimeWarning,
                stacklevel=3,
            )
            return False
        if spec in seen:
            return False
        if not _check_local_spec(spec):
            return False
        seen.add(spec)
        train_specs.add(spec)
        if source_name not in by_source:
            by_source[source_name] = []
            source_order.append(source_name)
        by_source[source_name].append(spec)
        return True

    def add_val(spec: str) -> bool:
        if spec in train_specs:
            warnings.warn(
                f"manifest lists validation shard {spec!r} inside train sources; "
                "removing it from training sources to prevent train/val leakage",
                RuntimeWarning,
                stacklevel=3,
            )
            overlap_specs.add(spec)
            if spec not in val_paths:
                val_paths.append(spec)
            return True
        if spec in seen:
            return False
        if not _check_local_spec(spec):
            return False
        seen.add(spec)
        val_paths.append(spec)
        return True

    # Schema A: {"sources": [{"name", "weight", "shards": [...]}], "val_shards": [...]}
    if "sources" in data and isinstance(data["sources"], list):
        for entry in data["sources"]:
            if not isinstance(entry, dict):
                raise ValueError(f"Schema A source entry must be an object, got {type(entry).__name__}")
            name = str(entry.get("name", entry.get("dataset", "default")))
            raw_w = entry.get("weight")
            weight = float(raw_w) if raw_w is not None else 1.0
            explicit_weights[name] = weight
            for item in entry.get("shards", entry.get("files", [])):
                fp = _extract_shard_field(item)
                if fp:
                    add_train(_resolve_spec(base, fp), name)
        for item in data.get("val_shards", data.get("val", [])):
            fp = _extract_shard_field(item)
            if fp:
                add_val(_resolve_spec(base, fp))

    # Schema B: {"shards": [{path|name, source|dataset, split, weight, tokens}, ...]}
    elif "shards" in data and isinstance(data["shards"], list):
        for item in data["shards"]:
            fp = _extract_shard_field(item)
            if not fp:
                continue
            spec = _resolve_spec(base, fp)
            if isinstance(item, dict):
                split = str(item.get("split", "train")).lower()
                if split in ("val", "validation"):
                    add_val(spec)
                    continue
                src = _extract_source_name(item)
                added = add_train(spec, src)
                if item.get("weight") is not None:
                    explicit_weights[src] = float(item["weight"])
                if added and item.get("tokens") is not None:
                    tokens_by_source[src] = tokens_by_source.get(src, 0) + int(item["tokens"])
            else:
                if _is_val_stem(_stem_of(spec)):
                    add_val(spec)
                else:
                    add_train(spec, "default")

    # Schema C: {"train": [...], "val": [...]}
    elif "train" in data:
        if not isinstance(data["train"], list):
            raise ValueError(f"Schema C 'train' must be a list, got {type(data['train']).__name__}")
        for item in data["train"]:
            fp = _extract_shard_field(item)
            if fp:
                add_train(_resolve_spec(base, fp), "default")
        for item in data.get("val", []):
            fp = _extract_shard_field(item)
            if fp:
                add_val(_resolve_spec(base, fp))
    else:
        raise ValueError(
            "Unrecognized manifest schema: expected one of 'sources', 'shards', 'train', "
            "or a top-level list"
        )

    if overlap_specs:
        for name in list(source_order):
            kept = [p for p in by_source.get(name, []) if p not in overlap_specs]
            if kept:
                by_source[name] = kept
            else:
                by_source.pop(name, None)
                source_order.remove(name)

    for name in source_order:
        paths = by_source.get(name)
        if not paths:
            continue
        if name in explicit_weights:
            w = explicit_weights[name]
        elif tokens_by_source.get(name, 0) > 0:
            w = float(tokens_by_source[name])
        else:
            w = float(len(paths))
        sources.append(ShardSource(name=name, weight=w, paths=paths))


def _validate_val_paths_disjoint(
    sources: list[ShardSource],
    val_paths: list[str],
    *,
    context: str = "manifest",
) -> list[str]:
    """Filter ``val_paths`` so it is disjoint from all training source paths.

    Emits a ``RuntimeWarning`` when an overlap is found (e.g. a manifest lists
    the same shard under both train and val); prevents silent val-token training.
    """
    train_set = {p for src in sources for p in src.paths}
    overlap = [p for p in val_paths if p in train_set]
    if overlap:
        warnings.warn(
            f"{context} validation shards overlap training sources "
            f"({len(overlap)} shard(s), e.g. {overlap[0]!r}); removing them from "
            "training sources to keep val_paths disjoint from train",
            RuntimeWarning,
            stacklevel=3,
        )
        overlap_set = set(overlap)
        kept_sources: list[ShardSource] = []
        for src in sources:
            src.paths = [p for p in src.paths if p not in overlap_set]
            if src.paths:
                kept_sources.append(src)
        sources[:] = kept_sources
        if not sources:
            raise FileNotFoundError(
                f"No training shards remain after removing validation-overlapping "
                f"shards from {context}"
            )
    return val_paths


def discover_shards(
    data_path: str | Path,
    source_weights_override: Optional[dict[str, float] | str] = None,
) -> tuple[list[ShardSource], list[str]]:
    """Discover training ShardSources and optional validation shard specs.

    Accepted inputs for ``data_path``:
      1. Local ``manifest.json`` file (schemas A/B/C/D; shard entries may be local
         paths — resolved against the manifest dir — or http(s) URLs).
      2. Directory containing ``manifest.json`` (used if present) or ``*.bin`` /
         ``*.bin.zst`` shards.
      3. Glob pattern matching ``.bin`` / ``.bin.zst`` files.
      4. Local ``.txt``/``.list`` file with one shard path/URL per line.
      5. http(s) URL of a manifest JSON, or of a single ``.bin`` / ``.bin.zst`` shard.

    ``source_weights_override`` may be a dict or a ``"name=weight,..."`` spec string.
    Returns ``(sources, val_paths)`` with weights normalized to sum to 1.
    """
    s = str(data_path)
    sources: list[ShardSource] = []
    val_paths: list[str] = []

    if _is_url(s):
        url_parts = urllib.parse.urlsplit(s)
        if url_parts.path.lower().endswith(".json"):
            manifest = _fetch_json_url(s)
            base_path = url_parts.path.rsplit("/", 1)[0]
            base = urllib.parse.urlunsplit(
                (url_parts.scheme, url_parts.netloc, base_path, "", "")
            )
            _parse_manifest(manifest, base, sources, val_paths)
        else:
            sources.append(ShardSource(name="default", weight=1.0, paths=[s]))
    else:
        p = Path(s)
        if p.is_file() and p.suffix.lower() == ".json":
            manifest = json.loads(p.read_text(encoding="utf-8"))
            _parse_manifest(manifest, str(p.parent.resolve()), sources, val_paths)
        elif p.is_file() and p.suffix.lower() in (".txt", ".list"):
            base = str(p.parent.resolve())
            specs = [
                line.strip()
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
            paths = []
            for raw in specs:
                spec = _resolve_spec(base, raw)
                if _check_local_spec(spec):
                    paths.append(spec)
            if paths:
                sources.append(ShardSource(name="default", weight=1.0, paths=paths))
        elif p.is_dir():
            manifest_file = p / "manifest.json"
            if manifest_file.is_file():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                _parse_manifest(manifest, str(p.resolve()), sources, val_paths)
            else:
                matched = sorted(str(x) for x in p.rglob("*.bin")) + sorted(
                    str(x) for x in p.rglob("*.bin.zst")
                )
                _collect_matched(matched, sources, val_paths)
        else:
            matched = sorted(m for m in glob.glob(s, recursive=True))
            _collect_matched(matched, sources, val_paths)

    if not sources:
        raise FileNotFoundError(f"No training .bin/.bin.zst shards found at {data_path!r}")

    if isinstance(source_weights_override, str):
        source_weights_override = parse_source_weights(source_weights_override)
    if source_weights_override:
        for src in sources:
            if src.name in source_weights_override:
                src.weight = float(source_weights_override[src.name])

    for src in sources:
        if not math.isfinite(src.weight) or src.weight < 0.0:
            raise ValueError(f"Source {src.name!r} has invalid weight {src.weight}")
    total_w = sum(src.weight for src in sources)
    if total_w <= 0.0:
        raise ValueError("Total shard source weight must be positive")
    for src in sources:
        src.weight = src.weight / total_w

    _validate_val_paths_disjoint(sources, val_paths)
    return sources, val_paths


def _collect_matched(
    matched: list[str],
    sources: list[ShardSource],
    val_paths: list[str],
) -> None:
    train_files: list[str] = []
    seen: set[str] = set()
    for f in matched:
        fp = Path(f)
        if not fp.is_file():
            continue
        spec = str(fp.resolve())
        if spec in seen:
            continue
        if not _check_local_spec(spec):
            continue
        seen.add(spec)
        if _is_val_stem(_stem_of(spec)):
            val_paths.append(spec)
        else:
            train_files.append(spec)
    if train_files:
        sources.append(ShardSource(name="default", weight=1.0, paths=train_files))


# ---------------------------------------------------------------------------
# /tmp LRU cache for decompressed / downloaded shards
# ---------------------------------------------------------------------------


def _zstd_decompress_stream(raw_stream: Any, dst_file: Any) -> None:
    """Streaming-decompress a zstd stream into an open binary file.

    Handles both single-frame and concatenated multi-frame zstd streams
    (including frames ending on exact chunk boundaries), and raises
    ``zstandard.ZstdError`` if the stream is truncated mid-frame.
    """
    import zstandard

    dctx = zstandard.ZstdDecompressor()
    dobj = dctx.decompressobj()
    seen_any = False
    frame_complete = False
    while True:
        chunk = raw_stream.read(1 << 20)
        if not chunk:
            break
        seen_any = True
        buf = chunk
        while buf:
            if frame_complete:
                dobj = dctx.decompressobj()
                frame_complete = False
            out = dobj.decompress(buf)
            if out:
                dst_file.write(out)
            if dobj.eof:
                frame_complete = True
                buf = dobj.unused_data
            else:
                buf = b""
    if not seen_any or not frame_complete:
        raise zstandard.ZstdError("Truncated or incomplete zstd stream")


def _open_url_raw(
    url: str,
    timeout: float = 120,
    retries: int = 4,
    backoff: float = 1.0,
) -> Any:
    """Open a remote URL as a binary raw stream (caller must close).

    Sends ``Accept-Encoding: identity`` so servers/CDNs do not wrap binary
    ``.bin``/``.bin.zst`` payloads in transparent HTTP gzip encoding.
    """
    import requests

    headers = _env_auth_headers()
    headers["Accept-Encoding"] = "identity"
    auth = _env_auth_tuple()

    def _do() -> Any:
        resp = requests.get(
            url,
            stream=True,
            headers=headers,
            auth=auth,
            timeout=timeout,
        )
        try:
            resp.raise_for_status()
        except Exception:
            resp.close()
            raise
        return resp

    return _retry_call(_do, attempts=retries, base_delay=backoff, desc=f"GET {url}")


_CACHE_FILE_PREFIX = "jxcache_"
_ACTIVE_CACHE_LOCK = threading.Lock()
_ACTIVE_CACHE_FILES: set[Path] = set()


def _cache_file_owner_pid(name: str) -> Optional[int]:
    """Owner PID embedded in a jxcache_ filename (``jxcache_<pid>_<tag>_...``)."""
    if not name.startswith(_CACHE_FILE_PREFIX):
        return None
    head = name[len(_CACHE_FILE_PREFIX):].split("_", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def _pid_alive(pid: int) -> bool:
    """Conservative liveness check for the PID-scoped cache sweep (P2-48).

    Unknown errors count as alive: the sweep must never delete a live
    sibling process's cache file.
    """
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


class _StaleGenerationError(Exception):
    """Internal signal that a stream cursor was restored to a newer generation."""


class _CacheClosedError(Exception):
    """P2-31: a cache get() completed after the cache was closed; the produced
    file was discarded instead of being re-added to the active set."""


class _ShardInflight:
    """One in-flight shard production; same-key waiters block on ``done``, not the cache lock."""

    __slots__ = ("done", "path", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.path: Optional[Path] = None
        self.error: Optional[BaseException] = None


class _TmpShardCache:
    """Strict-size LRU cache of uint32 .bin shards in a tmp dir (Kaggle disk safe).

    Only compressed (``.bin.zst``) and remote shards pass through the cache; local plain
    ``.bin`` files are memmapped in place. Cache files use a dedicated ``jxcache_``
    prefix so startup cleanup never deletes raw training shards or sibling cache entries.
    """

    def __init__(self, cache_dir: str | Path, max_shards: int = 2) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._instance_tag = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
        # Clean stale leftover jxcache_ .bin/.tmp files from crashed sessions only;
        # never unlink non-prefixed .bin shards or files owned by active sibling
        # caches. P2-48: the sweep is PID-scoped -- a file whose embedded owner
        # PID is still alive belongs to a live sibling process and is left alone
        # (the old process-local active set let a second process delete a live
        # first process's cache files).
        with _ACTIVE_CACHE_LOCK:
            active_snapshot = set(_ACTIVE_CACHE_FILES)
        for stale in self.cache_dir.iterdir():
            if (
                stale.is_file()
                and stale.name.startswith(_CACHE_FILE_PREFIX)
                and (stale.name.endswith(".bin") or stale.name.endswith(".tmp"))
                and stale.resolve() not in active_snapshot
            ):
                owner = _cache_file_owner_pid(stale.name)
                if owner is not None and _pid_alive(owner):
                    continue
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
        self.max_shards = max(1, int(max_shards))
        self._entries: OrderedDict[str, Path] = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[str, _ShardInflight] = {}
        # P2-31: set by close() only (clear() keeps the cache reusable); a slow
        # in-flight prefetch that finishes after close must not re-add files to
        # _ACTIVE_CACHE_FILES.
        self._closed = False

    def _cache_file_for(self, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        raw_ref = _url_path(key[4:]) if key.startswith("url:") else key
        tail = raw_ref.rsplit("/", 1)[-1][:48].replace(".bin.zst", "").replace(".bin", "")
        tail = re.sub(r"[^A-Za-z0-9_.-]", "_", tail) or "shard"
        return self.cache_dir / f"{_CACHE_FILE_PREFIX}{self._instance_tag}_{digest}_{tail}.bin"

    def get(self, key: str, producer: Any) -> Path:
        """Return the cached .bin path for ``key``, calling ``producer(tmp_path)`` on miss.

        ``producer`` must write the raw uint32 little-endian content to ``tmp_path``.
        The cache lock is NOT held while ``producer`` runs (a remote download + zstd
        decompress can take seconds): gets for OTHER keys proceed concurrently, and
        gets for the SAME key wait on a per-key event so the shard is produced
        exactly once and every waiter sees the same result or the same error.
        """
        with self._lock:
            if self._closed:
                raise _CacheClosedError(key)
            existing = self._entries.get(key)
            if existing is not None and existing.is_file():
                self._entries.move_to_end(key)
                return existing
            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = _ShardInflight()
                self._inflight[key] = inflight
                am_producer = True
            else:
                am_producer = False

        if not am_producer:
            # Another thread is already producing this key; wait without holding the lock.
            inflight.done.wait()
            if inflight.error is not None:
                raise inflight.error
            with self._lock:
                existing = self._entries.get(key)
                if existing is not None and existing.is_file():
                    self._entries.move_to_end(key)
                    return existing
            # Entry was evicted between produce and waiter wakeup: retry as producer.
            return self.get(key, producer)

        final = self._cache_file_for(key)
        tmp = final.with_name(f"{final.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            producer(tmp)  # LOCK-FREE: slow download/decompress must not block other keys
            size = tmp.stat().st_size
            if size <= 0 or (size % 4) != 0:
                raise ValueError(
                    f"Decompressed shard for {key!r} has invalid size {size} "
                    f"(must be > 0 and divisible by 4)"
                )
            os.replace(tmp, final)
        except BaseException as exc:  # P2-48: BaseException must still wake waiters
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            with self._lock:
                self._inflight.pop(key, None)
                inflight.error = exc
                inflight.done.set()
            raise
        with self._lock:
            # P2-31: if the cache was closed while the producer was running (e.g.
            # a slow lookahead prefetch outliving the 5s join timeout in
            # _ShardStreamCursor.close), do NOT re-add the file to the active
            # set or the LRU -- discard it instead.
            if self._closed:
                self._inflight.pop(key, None)
                inflight.error = _CacheClosedError(key)
                inflight.done.set()
                try:
                    final.unlink(missing_ok=True)
                except OSError:
                    pass
                raise inflight.error
            with _ACTIVE_CACHE_LOCK:
                _ACTIVE_CACHE_FILES.add(final.resolve())
            self._entries[key] = final
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_shards:
                _, old_path = self._entries.popitem(last=False)
                with _ACTIVE_CACHE_LOCK:
                    _ACTIVE_CACHE_FILES.discard(old_path.resolve())
                try:
                    old_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._inflight.pop(key, None)
            inflight.path = final
            inflight.done.set()
        return final

    def open_memmap(self, key: str, producer: Any) -> np.memmap:
        """Open the cached shard as a uint32 memmap, atomically vs LRU eviction.

        P2-47: `get()` returns the path after releasing the lock, so a concurrent
        eviction could unlink the file before the caller's `np.memmap` open
        (FileNotFoundError). The open now happens under the cache lock; on POSIX
        an unlink after a successful open cannot invalidate the mapping.
        """
        for _ in range(4):
            self.get(key, producer)
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and entry.is_file():
                    return np.memmap(entry, dtype=np.uint32, mode="r")
        # Last resort: open whatever get() returns (raises if truly gone).
        return np.memmap(self.get(key, producer), dtype=np.uint32, mode="r")

    def cached_files(self) -> list[Path]:
        with self._lock:
            return [p for p in self._entries.values() if p.is_file()]

    def clear(self) -> None:
        """Drop all entries: unlink files and leave the active set (P2-48).

        The cache stays OPEN and reusable: subsequent ``get()`` calls produce
        and cache new shards normally. Only ``close()`` marks the cache closed
        (P2-31) so a slow in-flight prefetch that finishes after close cannot
        re-add files to ``_ACTIVE_CACHE_FILES``.
        """
        with self._lock:
            with _ACTIVE_CACHE_LOCK:
                for p in self._entries.values():
                    _ACTIVE_CACHE_FILES.discard(p.resolve())
            for p in self._entries.values():
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            self._entries.clear()

    def close(self) -> None:
        """Release all cached files and mark the cache closed (P2-31/P2-48).

        After close, subsequent ``get()`` calls and late in-flight producers
        abort with ``_CacheClosedError`` and cannot re-add to
        ``_ACTIVE_CACHE_FILES``.
        """
        with self._lock:
            self._closed = True
        self.clear()


def _make_shard_producer(spec: str, retries: int = 4, backoff: float = 1.0) -> Any:
    """Build a producer(tmp_path) that materializes shard ``spec`` as raw uint32 bytes."""
    if _is_url(spec):
        is_zst = _url_path(spec).lower().endswith(".zst")

        def producer(tmp_path: Path) -> None:
            def _download_once() -> None:
                resp = _open_url_raw(spec, retries=1)
                try:
                    expected_len_hdr = resp.headers.get("Content-Length")
                    with open(tmp_path, "wb") as f:
                        if is_zst:
                            _zstd_decompress_stream(resp.raw, f)
                        else:
                            shutil.copyfileobj(resp.raw, f, length=1 << 20)
                    written = tmp_path.stat().st_size
                    if not is_zst and expected_len_hdr is not None:
                        try:
                            expected_len = int(expected_len_hdr)
                        except ValueError:
                            expected_len = -1
                        if expected_len >= 0 and written != expected_len:
                            raise OSError(
                                f"Truncated download for {spec}: got {written} of {expected_len} bytes"
                            )
                    if written <= 0 or (written % 4) != 0:
                        raise OSError(
                            f"Downloaded shard for {spec} has invalid size {written} "
                            "(must be > 0 and divisible by 4)"
                        )
                finally:
                    resp.close()

            _retry_call(
                _download_once,
                attempts=retries,
                base_delay=backoff,
                desc=f"download {spec}",
            )

        return producer

    p = Path(spec)
    if p.name.lower().endswith(".zst"):
        def producer(tmp_path: Path) -> None:
            with open(p, "rb") as raw, open(tmp_path, "wb") as f:
                _zstd_decompress_stream(raw, f)
        return producer
    raise ValueError(f"Local plain .bin shards are memmapped directly, not cached: {spec}")


def _shard_cache_key(spec: str) -> str:
    if _is_url(spec):
        return f"url:{spec}"
    p = Path(spec)
    st = p.stat()
    return f"file:{p.resolve()}:mtime={st.st_mtime_ns}:size={st.st_size}"


def _open_shard_memmap(spec: str, cache: _TmpShardCache) -> np.memmap:
    """Open a shard spec (local .bin/.bin.zst or URL) as a uint32 memmap."""
    if not _is_url(spec) and not spec.lower().endswith(".zst"):
        p = Path(spec)
        size = p.stat().st_size
        if size <= 0 or (size % 4) != 0:
            raise ValueError(
                f"Invalid uint32 .bin shard {p}: size={size} bytes (must be > 0 and divisible by 4)."
            )
        return np.memmap(p, dtype=np.uint32, mode="r")
    # P2-47: open under the cache lock so a concurrent LRU eviction cannot
    # unlink the file between get() and the memmap open.
    return cache.open_memmap(_shard_cache_key(spec), _make_shard_producer(spec))


# ---------------------------------------------------------------------------
# Per-source token cursor
# ---------------------------------------------------------------------------


class _SourceCursor:
    """Sequential cursor over a list of shard specs (local paths or URLs) for one source."""

    def __init__(
        self,
        source: ShardSource,
        cache: _TmpShardCache,
        min_offset_first_shard: int = 0,
        defer_open: bool = False,
        prefetch_lookahead: bool = True,
    ) -> None:
        self.source = source
        self.cache = cache
        self.min_offset_first_shard = int(min_offset_first_shard)
        self.shard_idx = 0
        self.offset = self.min_offset_first_shard
        self.epoch = 0
        self._mm: Optional[np.memmap] = None
        self._prefetch_lookahead = bool(prefetch_lookahead)
        self._prefetch_thread: Optional[threading.Thread] = None
        # P2-31: set by close(); prevents new lookahead prefetches from starting
        # and lets the in-flight _warm discard its result instead of re-adding
        # files to the cache active set after close.
        self._closed = False
        if not defer_open:
            self._open_shard(0)

    def _open_shard(self, idx: int) -> None:
        self._close_mm()
        self.shard_idx = idx % len(self.source.paths)
        spec = self.source.paths[self.shard_idx]
        self._mm = _open_shard_memmap(spec, self.cache)
        self._start_lookahead_prefetch()

    def _start_lookahead_prefetch(self) -> None:
        """Background-warm the NEXT shard in the cache so rollovers never stall the TPU.

        Only cache-eligible specs (remote URLs / local .bin.zst) need this; plain
        local .bin shards are memmapped in place. Best-effort: a failed warm is
        ignored here and the foreground open retries (and raises) on its own.
        """
        if self._closed or not self._prefetch_lookahead or len(self.source.paths) < 2:
            return
        prev = self._prefetch_thread
        if prev is not None:
            if prev.is_alive():
                return  # one lookahead already in flight
            self._prefetch_thread = None
        next_idx = (self.shard_idx + 1) % len(self.source.paths)
        spec = self.source.paths[next_idx]
        if not _is_url(spec) and not str(spec).lower().endswith(".zst"):
            return
        try:
            key = _shard_cache_key(spec)
            producer = _make_shard_producer(spec)
        except Exception:
            return

        def _warm() -> None:
            try:
                self.cache.get(key, producer)
            except Exception:
                pass  # best-effort; the foreground open retries and raises if needed
            # P2-31: if the cursor was closed while the warm was in flight, the
            # cache-level _closed guard already discarded the produced file.

        t = threading.Thread(
            target=_warm,
            daemon=True,
            name=f"shard-lookahead-{self.source.name}-{next_idx}",
        )
        self._prefetch_thread = t
        t.start()

    def _close_mm(self) -> None:
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm._mmap.close()
            except Exception:
                pass

    def read_tokens(self, n: int) -> np.ndarray:
        """Read exactly n uint32 tokens, wrapping cleanly across shards/epochs."""
        if self._mm is None:
            self._open_shard(self.shard_idx)
        assert self._mm is not None
        out_u32 = np.empty(n, dtype=np.uint32)
        filled = 0
        while filled < n:
            avail = len(self._mm) - self.offset
            if avail <= 0:
                checked = 0
                num_shards = len(self.source.paths)
                while avail <= 0 and checked < num_shards:
                    next_idx = self.shard_idx + 1
                    if next_idx >= num_shards:
                        next_idx = 0
                        self.epoch += 1
                    self._open_shard(next_idx)
                    self.offset = self.min_offset_first_shard if self.shard_idx == 0 else 0
                    avail = len(self._mm) - self.offset
                    checked += 1
                if avail <= 0:
                    raise ValueError(
                        f"Source {self.source.name!r} has no readable tokens across "
                        f"{num_shards} shard(s)"
                    )
            take = min(n - filled, avail)
            out_u32[filled: filled + take] = self._mm[self.offset: self.offset + take]
            self.offset += take
            filled += take
        return out_u32

    def state_dict(self) -> dict[str, int]:
        return {
            "shard_idx": int(self.shard_idx),
            "offset": int(self.offset),
            "epoch": int(self.epoch),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        idx = int(state["shard_idx"])
        if not (0 <= idx < len(self.source.paths)):
            raise ValueError(
                f"Restored shard_idx={idx} out of range for source {self.source.name!r} "
                f"({len(self.source.paths)} shards)"
            )
        self._open_shard(idx)
        assert self._mm is not None
        off = int(state["offset"])
        min_off = self.min_offset_first_shard if self.shard_idx == 0 else 0
        if off < 0 or off > len(self._mm):
            raise ValueError(
                f"Restored offset={off} out of bounds [0, {len(self._mm)}] for shard "
                f"{self.source.paths[self.shard_idx]}"
            )
        self.offset = max(off, min_off)
        self.epoch = int(state.get("epoch", 0))

    def close(self) -> None:
        # P2-31: mark closed FIRST so no new lookahead prefetch starts and the
        # cache-level guard discards any in-flight warm that outlives the join.
        self._closed = True
        self._close_mm()
        t = self._prefetch_thread
        if t is not None:
            t.join(timeout=5.0)
            self._prefetch_thread = None


# ---------------------------------------------------------------------------
# RNG state JSON helpers
# ---------------------------------------------------------------------------


def _rng_state_to_jsonable(state: Any) -> Any:
    if isinstance(state, tuple):
        return [_rng_state_to_jsonable(v) for v in state]
    if isinstance(state, list):
        return [_rng_state_to_jsonable(v) for v in state]
    if isinstance(state, dict):
        return {k: _rng_state_to_jsonable(v) for k, v in state.items()}
    if isinstance(state, np.generic):
        return state.item()
    return state


def _rng_state_from_jsonable(state: Any) -> Any:
    if isinstance(state, list):
        return tuple(_rng_state_from_jsonable(v) for v in state)
    if isinstance(state, dict):
        return {k: _rng_state_from_jsonable(v) for k, v in state.items()}
    return state


# ---------------------------------------------------------------------------
# StreamingShardStream
# ---------------------------------------------------------------------------


class StreamingShardStream:
    """Weighted multi-source uint32 .bin/.bin.zst streaming loader (NumPy, no torch).

    Mirrors root ``data.BinShardStream`` semantics (weighted per-row source sampling,
    deterministic cursors, exact ``state_dict`` resume) but additionally supports
    ``.bin.zst`` shards and remote URLs via a strict-size /tmp LRU cache.

    Batches are returned as ``(input_ids, target_ids)`` int32 NumPy arrays of shape
    ``(batch_size, seq_len)``.
    """

    def __init__(
        self,
        data_path: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        val_batches: int = 0,
        source_weights: Optional[dict[str, float] | str] = None,
        cache_dir: Optional[str | Path] = None,
        max_tmp_shards: Optional[int] = None,
        vocab_size: Optional[int] = None,
        prefetch_lookahead: bool = True,
    ) -> None:
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.vocab_size: Optional[int] = int(vocab_size) if vocab_size is not None else None

        self.sources, self.val_paths = discover_shards(data_path, source_weights)
        self.val_paths = _validate_val_paths_disjoint(
            self.sources, list(self.val_paths), context="startup"
        )
        self._rng = random.Random(self.seed)

        if cache_dir is None:
            cache_dir = os.environ.get("JAX_PRETRAIN_CACHE_DIR") or (
                Path(os.environ.get("TMPDIR", "/tmp")) / "jax_pretrain_shards"
            )
        # Default cache depth: with lookahead prefetch each source can hold its
        # current AND next shard, so budget 2 per source plus one spare (the old
        # fixed default of 2 evicted in-flight shards across 3+ sources).
        if max_tmp_shards is None:
            per_source = 2 if prefetch_lookahead else 1
            max_tmp_shards = per_source * len(self.sources) + 1
        self._cache = _TmpShardCache(cache_dir, max_shards=max_tmp_shards)

        chunk_len = self.seq_len + 1
        needed_val_tokens = val_batches * self.batch_size * chunk_len

        # Build leak-free validation batches (mirrors root BinShardStream).
        self.val_data: list[tuple[np.ndarray, np.ndarray]] = []
        val_reserve_from_first = 0
        if val_batches > 0:
            if self.val_paths:
                val_cursor = _SourceCursor(ShardSource("val", 1.0, list(self.val_paths)), self._cache)
                for _ in range(val_batches):
                    arr = val_cursor.read_tokens(self.batch_size * chunk_len)
                    self._validate_u32_tokens(arr)
                    t = arr.reshape(self.batch_size, chunk_len)
                    self.val_data.append(
                        (t[:, :-1].astype(np.int32), t[:, 1:].astype(np.int32))
                    )
                val_cursor.close()
            else:
                first_spec = self.sources[0].paths[0]
                first_mm = _open_shard_memmap(first_spec, self._cache)
                first_len = len(first_mm)
                try:
                    first_mm._mmap.close()
                except Exception:
                    pass
                if first_len > needed_val_tokens + chunk_len:
                    val_reserve_from_first = needed_val_tokens
                else:
                    warnings.warn(
                        f"First shard {first_spec} ({first_len} tokens) is too small "
                        f"to reserve {needed_val_tokens} disjoint validation tokens; "
                        "train and val will overlap.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                val_cursor = _SourceCursor(self.sources[0], self._cache)
                for _ in range(val_batches):
                    arr = val_cursor.read_tokens(self.batch_size * chunk_len)
                    self._validate_u32_tokens(arr)
                    t = arr.reshape(self.batch_size, chunk_len)
                    self.val_data.append(
                        (t[:, :-1].astype(np.int32), t[:, 1:].astype(np.int32))
                    )
                val_cursor.close()

        self._cursors: list[_SourceCursor] = []
        for idx, src in enumerate(self.sources):
            min_off = val_reserve_from_first if idx == 0 else 0
            # Defer opening shard 0 until first read (or load_state_dict) so
            # resuming from a later remote shard does not download shard 0.
            self._cursors.append(
                _SourceCursor(
                    src,
                    self._cache,
                    min_offset_first_shard=min_off,
                    defer_open=True,
                    prefetch_lookahead=prefetch_lookahead,
                )
            )

        self._weights = [s.weight for s in self.sources]
        self._lock = threading.Lock()
        self._generation = 0
        self._last_consumed_state: dict[str, Any] = self._snapshot_state_unlocked()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _validate_u32_tokens(self, arr: np.ndarray) -> None:
        if self.vocab_size is not None and arr.size > 0:
            max_tok = int(arr.max())
            if max_tok >= self.vocab_size:
                raise ValueError(
                    f"Corrupt shard token ID {max_tok} out of range [0, {self.vocab_size})"
                )

    # -- batch production ----------------------------------------------------

    def _snapshot_state_unlocked(self) -> dict[str, Any]:
        return {
            "cursors": [c.state_dict() for c in self._cursors],
            "rng_state": self._rng.getstate(),
        }

    def _produce_batch_with_state(
        self,
        *,
        expected_gen: Optional[int] = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
        with self._lock:
            if expected_gen is not None and self._generation != expected_gen:
                raise _StaleGenerationError()
            chunk_len = self.seq_len + 1
            bs = self.batch_size
            if len(self._cursors) == 1:
                chosen = [self._cursors[0]] * bs
            else:
                chosen = self._rng.choices(self._cursors, weights=self._weights, k=bs)
            rows = [cur.read_tokens(chunk_len) for cur in chosen]
            state_snapshot = self._snapshot_state_unlocked()
            self._last_consumed_state = state_snapshot
        arr = np.stack(rows, axis=0)  # (B, T+1) uint32
        self._validate_u32_tokens(arr)
        x = np.ascontiguousarray(arr[:, :-1], dtype=np.int32)
        y = np.ascontiguousarray(arr[:, 1:], dtype=np.int32)
        return (x, y), state_snapshot

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        batch, _ = self.next_batch_with_state()
        return batch

    def next_batch_with_state(
        self,
        *,
        expected_gen: Optional[int] = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
        batch, state_snapshot = self._produce_batch_with_state(expected_gen=expected_gen)
        return batch, {
            "cursors": [dict(c) for c in state_snapshot["cursors"]],
            "rng_state": state_snapshot["rng_state"],
        }

    # -- resume state ---------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cursors": [dict(c) for c in self._last_consumed_state["cursors"]],
                "rng_state": self._last_consumed_state["rng_state"],
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "cursors" not in state or len(state["cursors"]) != len(self._cursors):
            raise ValueError(
                f"Data state cursor count mismatch: expected {len(self._cursors)}, "
                f"got {len(state.get('cursors', []))}"
            )
        with self._lock:
            self._generation += 1
            for cur, c_state in zip(self._cursors, state["cursors"]):
                cur.load_state_dict(c_state)
            if "rng_state" in state:
                self._rng.setstate(_rng_state_from_jsonable(state["rng_state"]))
            self._last_consumed_state = self._snapshot_state_unlocked()

    def close(self) -> None:
        with self._lock:
            for cur in self._cursors:
                cur.close()
        # P2-48: release the shard cache too so its files leave the process-wide
        # active set and disk once the stream is done.
        try:
            self._cache.close()
        except Exception:
            pass

    def __enter__(self) -> "StreamingShardStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# SyntheticTokenStream (smoke tests & benchmarks)
# ---------------------------------------------------------------------------


class SyntheticTokenStream:
    """Deterministic pure-NumPy synthetic token stream with the same interface as
    ``StreamingShardStream`` (for fast CPU/TPU smoke tests & throughput benchmarks)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        seed: int = 0,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._rng = np.random.Generator(np.random.PCG64(self.seed))
        self._batches_drawn = 0
        self._lock = threading.Lock()
        self._generation = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _produce_batch_with_state(
        self,
        *,
        expected_gen: Optional[int] = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
        with self._lock:
            if expected_gen is not None and self._generation != expected_gen:
                raise _StaleGenerationError()
            chunk_len = self.seq_len + 1
            tokens = self._rng.integers(
                0, self.vocab_size, size=(self.batch_size, chunk_len), dtype=np.int64
            )
            self._batches_drawn += 1
            state = self.state_dict()
        x = np.ascontiguousarray(tokens[:, :-1], dtype=np.int32)
        y = np.ascontiguousarray(tokens[:, 1:], dtype=np.int32)
        return (x, y), state

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        batch, _ = self.next_batch_with_state()
        return batch

    def next_batch_with_state(
        self,
        *,
        expected_gen: Optional[int] = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
        return self._produce_batch_with_state(expected_gen=expected_gen)

    def state_dict(self) -> dict[str, Any]:
        return {
            "bit_generator_state": _rng_state_to_jsonable(self._rng.bit_generator.state),
            "batches_drawn": int(self._batches_drawn),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._generation += 1
            self._rng.bit_generator.state = _rng_state_from_jsonable(
                state["bit_generator_state"]
            )
            self._batches_drawn = int(state.get("batches_drawn", 0))

    def close(self) -> None:
        pass

    def __enter__(self) -> "SyntheticTokenStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# PrefetchingDataLoader: CPU prefetch + Engram precompute + TPU double-buffer
# ---------------------------------------------------------------------------


class TrainBatch(NamedTuple):
    """One training batch produced by ``PrefetchingDataLoader``.

    Attributes:
        input_ids: int32 ``(B, T)`` (or ``(G, B, T)`` when ``grad_accum > 1``) token IDs.
        target_ids: int32 ``(B, T)`` next-token targets.
        engram_indices: int32 ``(B, T, H)`` Engram table row indices, or None.
        engram_signs: int8 ``(B, T, H)`` Count-Sketch signs in {-1, +1}, or None.
        engram_c0: int32 ``(B, T)`` 1-gram canonical token IDs, or None.
        kd_topk_idx: Optional int32 ``(..., T, K)`` offline teacher top-K token IDs.
        kd_topk_logits: Optional float16/float32 ``(..., T, K)`` teacher top-K log-probs.
        kd_kl_mask: Optional bool ``(..., T)`` mask selecting positions with teacher logits.
        kd_teacher_logZ: Optional float16/float32 ``(..., T)`` teacher full-vocab logZ.
    """

    input_ids: Any
    target_ids: Any
    engram_indices: Any = None
    engram_signs: Any = None
    engram_c0: Any = None
    kd_topk_idx: Any = None
    kd_topk_logits: Any = None
    kd_kl_mask: Any = None
    kd_teacher_logZ: Any = None


# ---------------------------------------------------------------------------
# Offline Top-K KD logit shard reader & stream (pure NumPy + zstd, NO torch)
# ---------------------------------------------------------------------------

_KD_SHARD_MAGIC = b"LEKDLOG1"
_KD_HEADER_STRUCT = struct.Struct("<8sIIHHIQQQHH")
_KD_FLAG_EXPLICIT_TARGETS = 1 << 0
_KD_FLAG_HAS_LOGZ = 1 << 1


@dataclass(frozen=True)
class KDLogitShardHeader:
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

    @property
    def explicit_targets(self) -> bool:
        return bool(self.flags & _KD_FLAG_EXPLICIT_TARGETS)

    @property
    def has_logz(self) -> bool:
        return bool(self.flags & _KD_FLAG_HAS_LOGZ)

    @property
    def logit_steps(self) -> int:
        return (self.seq_len + self.stride - 1) // self.stride


@dataclass
class KDLogitShardData:
    header: KDLogitShardHeader
    input_ids: np.ndarray        # int32 [num_seqs, seq_len]
    target_ids: np.ndarray       # int32 [num_seqs, seq_len]
    topk_ids: np.ndarray         # int32 [num_seqs, logit_steps, top_k]
    topk_logprobs: np.ndarray    # float16 [num_seqs, logit_steps, top_k]
    topk_logz: Optional[np.ndarray] = None  # optional float16 [num_seqs, logit_steps]


def _decompress_kd_zst(raw_compressed: bytes) -> bytes:
    try:
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(raw_compressed, read_across_frames=True) as reader:
            return reader.read()
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("Neither Python 'zstandard' nor 'zstd' CLI is available to read KD shards.")
        proc = subprocess.run([zstd_bin, "-d", "-q", "-c"], input=raw_compressed, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"zstd decompression failed (rc={proc.returncode})")
        return proc.stdout


def read_kd_logit_shard(path: str | Path) -> KDLogitShardData:
    """Read a ``LEKDLOG1`` ``.zst`` offline teacher top-K logit shard using pure NumPy (no torch)."""
    p = Path(path)
    compressed = p.read_bytes()
    if not compressed:
        raise ValueError(f"Empty KD logit shard: {p}")
    raw = _decompress_kd_zst(compressed)
    mv = memoryview(raw)
    if len(mv) < _KD_HEADER_STRUCT.size:
        raise ValueError(f"Truncated KD logit shard header in {p}")
    (
        magic, version, vocab_size, top_k, stride, seq_len,
        num_seqs, num_tokens, num_logit_positions, teacher_len, flags,
    ) = _KD_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != _KD_SHARD_MAGIC:
        raise ValueError(f"Invalid KD shard magic {magic!r} in {p} (expected {_KD_SHARD_MAGIC!r})")
    if version not in (1, 2):
        raise ValueError(f"Unsupported KD shard version {version} in {p}")
    if stride not in (1, 2):
        raise ValueError(f"Unsupported KD shard stride {stride} in {p}")
    off = _KD_HEADER_STRUCT.size
    teacher = bytes(mv[off : off + teacher_len]).decode("utf-8")
    off += teacher_len
    hdr = KDLogitShardHeader(
        magic=magic,
        version=int(version),
        teacher=teacher,
        vocab_size=int(vocab_size),
        top_k=int(top_k),
        stride=int(stride),
        seq_len=int(seq_len),
        num_seqs=int(num_seqs),
        num_tokens=int(num_tokens),
        num_logit_positions=int(num_logit_positions),
        flags=int(flags),
    )
    lsteps = hdr.logit_steps
    n_pos = hdr.num_logit_positions
    tok_bytes = (num_seqs * seq_len * 4 * 2) if hdr.explicit_targets else (num_seqs * (seq_len + 1) * 4)
    ids_bytes = n_pos * top_k * 4
    lp_bytes = n_pos * top_k * 2
    lz_bytes = (n_pos * 2) if hdr.has_logz else 0
    expected = off + tok_bytes + ids_bytes + lp_bytes + lz_bytes
    if len(raw) != expected:
        raise ValueError(f"Corrupt KD shard {p}: size {len(raw)} != expected {expected}")

    pos = off
    if hdr.explicit_targets:
        half = num_seqs * seq_len * 4
        input_ids = np.frombuffer(mv[pos : pos + half], dtype="<i4").reshape(num_seqs, seq_len).copy()
        pos += half
        target_ids = np.frombuffer(mv[pos : pos + half], dtype="<i4").reshape(num_seqs, seq_len).copy()
        pos += half
    else:
        tokens = np.frombuffer(mv[pos : pos + tok_bytes], dtype="<i4").reshape(num_seqs, seq_len + 1)
        input_ids = tokens[:, :-1].copy()
        target_ids = tokens[:, 1:].copy()
        pos += tok_bytes

    topk_ids = np.frombuffer(mv[pos : pos + ids_bytes], dtype="<i4").reshape(num_seqs, lsteps, top_k).copy()
    pos += ids_bytes
    topk_logprobs = np.frombuffer(mv[pos : pos + lp_bytes], dtype="<f2").reshape(num_seqs, lsteps, top_k).copy()
    pos += lp_bytes
    topk_logz: Optional[np.ndarray] = None
    if hdr.has_logz:
        topk_logz = np.frombuffer(mv[pos : pos + lz_bytes], dtype="<f2").reshape(num_seqs, lsteps).copy()
    return KDLogitShardData(
        header=hdr,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_ids=topk_ids,
        topk_logprobs=topk_logprobs,
        topk_logz=topk_logz,
    )


def _discover_kd_shards(spec: str | Path | list[str | Path]) -> list[Path]:
    if isinstance(spec, (list, tuple)):
        out: list[Path] = []
        for s in spec:
            out.extend(_discover_kd_shards(s))
        return out
    s = str(spec)
    p = Path(s)
    if p.is_file():
        return [p]
    if p.is_dir():
        found = sorted(p.glob("*.zst"))
        if not found:
            found = sorted(p.rglob("*.zst"))
        return found
    return sorted(Path(m) for m in glob.glob(s))


class OfflineTopKKDShardStream:
    """Streaming pure-NumPy offline Top-K KD shard loader for JAX TPU training.

    Reads ``LEKDLOG1`` ``.zst`` shards (stride 1 or 2, optional ``logZ``), yields
    batches of ``(input_ids, target_ids, kd_topk_idx, kd_topk_logits, kd_kl_mask,
    kd_teacher_logZ)`` with deterministic shard/sequence cursors and ``state_dict`` /
    ``load_state_dict`` resume support. Never imports ``torch``.
    """

    def __init__(
        self,
        shard_spec: str | Path | list[str | Path],
        batch_size: int,
        seq_len: Optional[int] = None,
        *,
        seed: int = 42,
    ) -> None:
        self.shard_paths = _discover_kd_shards(shard_spec)
        if not self.shard_paths:
            raise FileNotFoundError(f"No offline KD .zst shards found for {shard_spec!r}")
        self.batch_size = max(1, int(batch_size))
        self.seq_len = int(seq_len) if seq_len is not None and int(seq_len) > 0 else None
        self.seed = int(seed)
        self._lock = threading.Lock()
        self._generation = 0
        self._shard_idx = 0
        self._seq_offset = 0
        self._epoch = 0
        self._batches_drawn = 0
        self._cur_shard: Optional[KDLogitShardData] = None
        self._cur_shard_idx = -1

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _load_shard(self, idx: int) -> KDLogitShardData:
        if self._cur_shard is not None and self._cur_shard_idx == idx:
            return self._cur_shard
        data = read_kd_logit_shard(self.shard_paths[idx])
        self._cur_shard = data
        self._cur_shard_idx = idx
        return data

    def _pull_one_seq(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        while True:
            sd = self._load_shard(self._shard_idx)
            n = sd.header.num_seqs
            if self._seq_offset < n:
                i = self._seq_offset
                self._seq_offset += 1
                T_full = sd.header.seq_len
                T = min(T_full, self.seq_len) if self.seq_len is not None else T_full
                x = sd.input_ids[i, :T]
                y = sd.target_ids[i, :T]
                K = sd.header.top_k
                stride = sd.header.stride
                if stride == 1:
                    tk_idx = sd.topk_ids[i, :T]
                    tk_lp = sd.topk_logprobs[i, :T]
                    kl_mask = np.ones((T,), dtype=np.bool_)
                    tk_lz = sd.topk_logz[i, :T] if sd.topk_logz is not None else None
                else:
                    # Expand stride-2 logit positions onto full [T] grid with kl_mask.
                    tk_idx = np.zeros((T, K), dtype=np.int32)
                    tk_lp = np.zeros((T, K), dtype=np.float16)
                    kl_mask = np.zeros((T,), dtype=np.bool_)
                    pos_idx = np.arange(0, T, stride)
                    n_pos = len(pos_idx)
                    tk_idx[pos_idx] = sd.topk_ids[i, :n_pos]
                    tk_lp[pos_idx] = sd.topk_logprobs[i, :n_pos]
                    kl_mask[pos_idx] = True
                    if sd.topk_logz is not None:
                        tk_lz = np.zeros((T,), dtype=np.float16)
                        tk_lz[pos_idx] = sd.topk_logz[i, :n_pos]
                    else:
                        tk_lz = None
                return x, y, tk_idx, tk_lp, kl_mask, tk_lz
            self._shard_idx += 1
            self._seq_offset = 0
            if self._shard_idx >= len(self.shard_paths):
                self._shard_idx = 0
                self._epoch += 1

    def next_batch_with_state(
        self, expected_gen: Optional[int] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            if expected_gen is not None and expected_gen != self._generation:
                raise _StaleGenerationError()
            xs, ys, idxs, lps, kms, lzs = [], [], [], [], [], []
            for _ in range(self.batch_size):
                x, y, tk_idx, tk_lp, km, lz = self._pull_one_seq()
                xs.append(x)
                ys.append(y)
                idxs.append(tk_idx)
                lps.append(tk_lp)
                kms.append(km)
                lzs.append(lz)
            self._batches_drawn += 1
            batch = {
                "input_ids": np.ascontiguousarray(np.stack(xs, axis=0), dtype=np.int32),
                "target_ids": np.ascontiguousarray(np.stack(ys, axis=0), dtype=np.int32),
                "kd_topk_idx": np.ascontiguousarray(np.stack(idxs, axis=0), dtype=np.int32),
                "kd_topk_logits": np.ascontiguousarray(np.stack(lps, axis=0), dtype=np.float16),
                "kd_kl_mask": np.ascontiguousarray(np.stack(kms, axis=0), dtype=np.bool_),
                "kd_teacher_logZ": (
                    np.ascontiguousarray(np.stack(lzs, axis=0), dtype=np.float16)
                    if all(z is not None for z in lzs)
                    else None
                ),
            }
            state = {
                "shard_idx": self._shard_idx,
                "seq_offset": self._seq_offset,
                "epoch": self._epoch,
                "batches_drawn": self._batches_drawn,
            }
            return batch, state

    def next_batch(self) -> dict[str, Any]:
        batch, _ = self.next_batch_with_state()
        return batch

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "shard_idx": self._shard_idx,
                "seq_offset": self._seq_offset,
                "epoch": self._epoch,
                "batches_drawn": self._batches_drawn,
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._generation += 1
            self._shard_idx = int(state.get("shard_idx", 0)) % len(self.shard_paths)
            self._seq_offset = max(0, int(state.get("seq_offset", 0)))
            self._epoch = max(0, int(state.get("epoch", 0)))
            self._batches_drawn = max(0, int(state.get("batches_drawn", 0)))
            self._cur_shard = None
            self._cur_shard_idx = -1

    def close(self) -> None:
        with self._lock:
            self._cur_shard = None
            self._cur_shard_idx = -1

    def __enter__(self) -> "OfflineTopKKDShardStream":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _import_engram_cpu() -> Any:
    """Import the sibling engram_cpu module (package-relative or top-level)."""
    try:
        from . import engram_cpu  # type: ignore

        return engram_cpu
    except ImportError:
        import engram_cpu  # type: ignore

        return engram_cpu


class PrefetchingDataLoader:
    """Background CPU prefetcher + Engram precompute + optional TPU double-buffer.

    Background thread(s) pull ``(input_ids, target_ids)`` int32 NumPy batches from
    ``stream`` and, when ``use_engram`` is True, run ``EngramCPUHasher.hash_batch`` on
    CPU so the TPU never pays for uint64 hash arithmetic. If ``device_sharding`` is
    given, a second thread asynchronously ``jax.device_put``s each batch onto the
    JAX devices in a 2-slot queue so host-to-device transfer overlaps TPU compute.

    The loader tracks the exact stream state of the last consumed batch, so
    ``state_dict()`` / ``load_state_dict()`` give bit-exact resume (guaranteed for
    ``num_workers=1``).
    """

    def __init__(
        self,
        stream: Any,
        *,
        cfg: Any = None,
        use_engram: bool = False,
        canon_table: Optional[np.ndarray] = None,
        engram_hasher: Any = None,
        prefetch_batches: int = 4,
        num_workers: int = 1,
        device_sharding: Any = None,
        grad_accum: int = 1,
        engram_chunk_rows: Optional[int] = None,
    ) -> None:
        self.stream = stream
        self.cfg = cfg
        self._vocab_size: Optional[int] = (
            int(cfg.vocab_size)
            if (cfg is not None and getattr(cfg, "vocab_size", None) is not None)
            else None
        )
        self.use_engram = bool(use_engram or (cfg is not None and bool(getattr(cfg, "use_engram", False))))
        self._hasher = None
        if self.use_engram:
            if engram_hasher is None:
                if cfg is None:
                    raise ValueError("use_engram=True requires cfg or an explicit engram_hasher")
                engram_cpu = _import_engram_cpu()
                engram_hasher = engram_cpu.EngramCPUHasher(cfg, canon_table=canon_table)
            self._hasher = engram_hasher

        self._device_sharding = device_sharding
        self._grad_accum = max(1, int(grad_accum))
        self._prefetch_batches = max(1, int(prefetch_batches))
        self._num_workers = max(1, int(num_workers))
        self._engram_chunk_rows = int(engram_chunk_rows) if engram_chunk_rows else None

        self._lock = threading.Lock()
        self._generation = 0
        self._stop_event = threading.Event()
        self._error: Optional[BaseException] = None
        self._last_consumed_state: Any = None
        if hasattr(stream, "state_dict"):
            try:
                self._last_consumed_state = stream.state_dict()
            except Exception:
                self._last_consumed_state = None

        self._queue: queue.Queue = queue.Queue(maxsize=self._prefetch_batches)
        self._out_queue: queue.Queue = self._queue
        self._producers: list[threading.Thread] = []
        self._device_thread: Optional[threading.Thread] = None

        self._restart_locked_threads()

    # -- worker loops ---------------------------------------------------------

    def _build_train_batch(self, batch_np: Any) -> TrainBatch:
        if isinstance(batch_np, dict):
            x_raw = batch_np["input_ids"]
            y_raw = batch_np["target_ids"]
            kd_idx = batch_np.get("kd_topk_idx")
            kd_lp = batch_np.get("kd_topk_logits")
            kd_km = batch_np.get("kd_kl_mask")
            kd_lz = batch_np.get("kd_teacher_logZ")
        else:
            x_raw, y_raw = batch_np
            kd_idx = kd_lp = kd_km = kd_lz = None
        x = np.ascontiguousarray(x_raw, dtype=np.int32)
        y = np.ascontiguousarray(y_raw, dtype=np.int32)
        if self._vocab_size is not None:
            for field_name, arr in (("input_ids", x), ("target_ids", y)):
                if arr.size > 0:
                    # Allow ignore_index=-100 on explicit KD targets.
                    check = arr[arr != -100] if (field_name == "target_ids" and kd_idx is not None) else arr
                    if check.size > 0:
                        lo = int(check.min())
                        hi = int(check.max())
                        if lo < 0 or hi >= self._vocab_size:
                            raise ValueError(
                                f"Token IDs in {field_name} out of range "
                                f"[0, {self._vocab_size}): min={lo}, max={hi}"
                            )
        if self._hasher is None:
            return TrainBatch(
                input_ids=x,
                target_ids=y,
                kd_topk_idx=kd_idx,
                kd_topk_logits=kd_lp,
                kd_kl_mask=kd_km,
                kd_teacher_logZ=kd_lz,
            )
        if self._engram_chunk_rows:
            # Row-chunked hashing: bit-exact vs a single pass, ~1.7-4x faster on CPU.
            eb = self._hasher.hash_batch(x, chunk_rows=self._engram_chunk_rows)
        else:
            eb = self._hasher.hash_batch(x)
        indices = np.ascontiguousarray(eb.indices, dtype=np.int32) if eb.indices is not None else None
        signs = np.ascontiguousarray(eb.signs, dtype=np.int8) if eb.signs is not None else None
        c0 = np.ascontiguousarray(eb.c0, dtype=np.int32) if eb.c0 is not None else None
        return TrainBatch(
            input_ids=x,
            target_ids=y,
            engram_indices=indices,
            engram_signs=signs,
            engram_c0=c0,
            kd_topk_idx=kd_idx,
            kd_topk_logits=kd_lp,
            kd_kl_mask=kd_km,
            kd_teacher_logZ=kd_lz,
        )

    def _fetch_from_stream(self, stream_gen: Optional[int] = None) -> tuple[TrainBatch, Any]:
        if hasattr(self.stream, "next_batch_with_state"):
            if stream_gen is not None and hasattr(self.stream, "generation"):
                batch_np, state = self.stream.next_batch_with_state(expected_gen=stream_gen)
            else:
                batch_np, state = self.stream.next_batch_with_state()
        else:
            batch_np = self.stream.next_batch()
            state = self.stream.state_dict() if hasattr(self.stream, "state_dict") else None
        return self._build_train_batch(batch_np), state

    def _put_item(
        self, stop_ev: threading.Event, q: queue.Queue, item: Any
    ) -> bool:
        """Put with per-generation stop-awareness. Returns False if stopped before putting."""
        while not stop_ev.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce_loop(
        self,
        stop_ev: threading.Event,
        q: queue.Queue,
        gen: int,
        stream_gen: Optional[int],
    ) -> None:
        while not stop_ev.is_set():
            with self._lock:
                if gen != self._generation:
                    return
            try:
                train_batch, state = self._fetch_from_stream(stream_gen=stream_gen)
                item = ("batch", (train_batch, state))
            except _StaleGenerationError:
                return
            except BaseException as exc:
                if not stop_ev.is_set():
                    with self._lock:
                        if gen != self._generation:
                            return
                        self._error = exc
                    self._put_item(stop_ev, q, ("error", exc))
                return
            with self._lock:
                if gen != self._generation:
                    return
            if not self._put_item(stop_ev, q, item):
                return

    def _device_loop(
        self,
        stop_ev: threading.Event,
        in_q: queue.Queue,
        out_q: queue.Queue,
    ) -> None:
        import jax

        ga = self._grad_accum
        while not stop_ev.is_set():
            group: list[TrainBatch] = []
            last_state: Any = None
            while len(group) < ga and not stop_ev.is_set():
                try:
                    kind, payload = in_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind == "error":
                    try:
                        out_q.put((kind, payload), timeout=0.1)
                    except queue.Full:
                        pass
                    stop_ev.set()
                    return
                tb, st = payload
                group.append(tb)
                last_state = st
            if stop_ev.is_set() or len(group) < ga:
                return
            try:
                if ga == 1:
                    tb0 = group[0]
                    fields = {
                        f: getattr(tb0, f)
                        for f in tb0._fields
                        if getattr(tb0, f) is not None
                    }
                else:
                    fields = {}
                    for f in TrainBatch._fields:
                        vals = [getattr(tb, f) for tb in group]
                        if vals[0] is None:
                            continue
                        fields[f] = np.stack([np.asarray(v) for v in vals], axis=0)
                dev_fields = jax.device_put(fields, self._device_sharding)
                dev_batch = TrainBatch(
                    **{f: dev_fields.get(f) for f in TrainBatch._fields}
                )
            except BaseException as exc:
                if not stop_ev.is_set():
                    with self._lock:
                        self._error = exc
                    try:
                        out_q.put(("error", exc), timeout=0.1)
                    except queue.Full:
                        pass
                    stop_ev.set()
                return
            if not self._put_item(stop_ev, out_q, ("batch", (dev_batch, last_state))):
                return

    # -- consumer API ----------------------------------------------------------

    def next_batch(self) -> TrainBatch:
        """Return the next TrainBatch (NumPy arrays, or JAX device arrays when
        ``device_sharding`` was set)."""
        q = self._out_queue
        while True:
            try:
                kind, payload = q.get(timeout=0.5)
                break
            except queue.Empty:
                with self._lock:
                    if self._error is not None:
                        raise self._error
                alive = any(t.is_alive() for t in self._producers) or (
                    self._device_thread is not None and self._device_thread.is_alive()
                )
                if not alive:
                    raise RuntimeError("PrefetchingDataLoader workers exited unexpectedly")
        if kind == "error":
            with self._lock:
                self._error = payload
            raise payload
        train_batch, state = payload
        with self._lock:
            self._last_consumed_state = state
        return train_batch

    def __iter__(self) -> "PrefetchingDataLoader":
        return self

    def __next__(self) -> TrainBatch:
        return self.next_batch()

    # -- resume state -----------------------------------------------------------

    def state_dict(self) -> Any:
        with self._lock:
            return self._last_consumed_state

    def load_state_dict(self, state: Any) -> None:
        """Restore the underlying stream state; in-flight prefetched batches are dropped."""
        with self._lock:
            self._generation += 1
        was_running = not self._stop_event.is_set()
        if was_running:
            self._stop_locked_threads()
        if hasattr(self.stream, "load_state_dict"):
            self.stream.load_state_dict(state)
        with self._lock:
            self._last_consumed_state = state
            self._error = None
        if was_running:
            self._restart_locked_threads()

    # -- lifecycle ---------------------------------------------------------------

    def _stop_locked_threads(self) -> None:
        self._stop_event.set()
        for q in {id(self._queue): self._queue, id(self._out_queue): self._out_queue}.values():
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        for t in self._producers:
            t.join(timeout=5.0)
        if self._device_thread is not None:
            self._device_thread.join(timeout=5.0)
        self._producers = []
        self._device_thread = None

    def _restart_locked_threads(self) -> None:
        with self._lock:
            gen = self._generation
        stream_gen = getattr(self.stream, "generation", None)
        stop_ev = threading.Event()
        in_q: queue.Queue = queue.Queue(maxsize=self._prefetch_batches)
        self._stop_event = stop_ev
        self._queue = in_q
        self._out_queue = in_q
        self._producers = []
        self._device_thread = None
        for i in range(self._num_workers):
            t = threading.Thread(
                target=self._produce_loop,
                args=(stop_ev, in_q, gen, stream_gen),
                daemon=True,
                name=f"jax-data-producer-{i}",
            )
            t.start()
            self._producers.append(t)
        if self._device_sharding is not None:
            out_q: queue.Queue = queue.Queue(maxsize=2)
            self._out_queue = out_q
            self._device_thread = threading.Thread(
                target=self._device_loop,
                args=(stop_ev, in_q, out_q),
                daemon=True,
                name="jax-data-device-put",
            )
            self._device_thread.start()

    def close(self) -> None:
        """Stop background threads and close the underlying stream (idempotent)."""
        if self._stop_event.is_set() and not self._producers:
            return
        self._stop_locked_threads()
        if hasattr(self.stream, "close"):
            self.stream.close()

    def __enter__(self) -> "PrefetchingDataLoader":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
