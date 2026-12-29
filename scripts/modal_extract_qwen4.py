#!/usr/bin/env python3
"""Cost-optimized Modal pipeline to extract the next 1B tokens of Qwen4-35B-A3B-NVFP4
stride=1 top-8 logits on RTX PRO 6000 Blackwell (96 GB, $3.39/hr).

Zero overlap with existing 10 shards (0..9) on cp.hkub.us/le50m/logits_qwen4_nvfp4_s1/.
Preserves the exact 1:2:3:4 domain mix:
  - codeparrot_clean_001.bin.zst
  - cosmopedia_v2_002.bin.zst, cosmopedia_v2_003.bin.zst
  - finemath_4plus_003.bin.zst, finemath_4plus_004.bin.zst, finemath_4plus_005.bin.zst
  - fineweb_edu_004.bin.zst, fineweb_edu_005.bin.zst, fineweb_edu_006.bin.zst, fineweb_edu_007.bin.zst

Workflow:
  1. modal run scripts/modal_extract_qwen4.py --step cache
     (cheap CPU-only job: downloads model weights, tokenizer, and 10 .bin.zst shards to Volume)
  2. modal run scripts/modal_extract_qwen4.py --step smoke
     (quick GPU throughput check on RTX-PRO-6000; does NOT upload or touch manifest.json)
  3. modal run scripts/modal_extract_qwen4.py --step extract
     (loads vLLM once, extracts remaining shards, uploads each immediately, merges manifest.json)
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "le50m-qwen4-extract"
VOLUME_NAME = "kairo-qwen4-cache"
CACHE_ROOT = Path("/cache")
MODEL_REPO = "nvidia/Qwen4-35B-A3B-NVFP4"
TOKENIZER_REPO = "Qwen/Qwen3.6-35B-A3B-FP8"
MODEL_DIR = CACHE_ROOT / "models" / "nvidia--Qwen4-35B-A3B-NVFP4"
TOKENIZER_DIR = CACHE_ROOT / "models" / "Qwen--Qwen3.6-35B-A3B-FP8-tok"
INPUT_DIR = CACHE_ROOT / "input_shards"

CP_BASE = "https://cp.hkub.us/le50m"
CP_LOGITS_BASE = f"{CP_BASE}/logits_qwen4_nvfp4_s1"
CP_PW_FILE = Path("/root/.local/share/seimei/secrets/copyparty_kubus_password")

# Next 10 strictly fresh shards (same 1:2:3:4 mix as existing 10 shards in manifest.json).
TARGET_SHARDS: list[str] = [
    "codeparrot_clean_001.bin.zst",
    "cosmopedia_v2_002.bin.zst",
    "cosmopedia_v2_003.bin.zst",
    "finemath_4plus_003.bin.zst",
    "finemath_4plus_004.bin.zst",
    "finemath_4plus_005.bin.zst",
    "fineweb_edu_004.bin.zst",
    "fineweb_edu_005.bin.zst",
    "fineweb_edu_006.bin.zst",
    "fineweb_edu_007.bin.zst",
]

HARD_BUDGET_SECONDS = int(7.5 * 3600)  # 7.5 hours (~$25.50 at $3.39/hr)
GPU_RATE_PER_HOUR = 3.39

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.27", "hf_transfer", "requests", "zstandard")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ca-certificates", "curl", "git", "build-essential")
    .run_commands(
        "pip install --no-cache-dir uv",
        "uv pip install --system --prerelease=allow "
        "-U vllm --extra-index-url https://wheels.vllm.ai/nightly "
        "zstandard numpy requests huggingface_hub",
    )
    .env(
        {
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_file(
        str(REPO_ROOT / "extract_teacher_logits.py"),
        remote_path="/app/extract_teacher_logits.py",
    )
    .add_local_file(
        str(REPO_ROOT / "logit_shards.py"),
        remote_path="/app/logit_shards.py",
    )
    .add_local_file(
        str(REPO_ROOT / "data.py"),
        remote_path="/app/data.py",
    )
)


def _load_copyparty_secret() -> modal.Secret:
    """Read copyparty password from local file into a Modal Secret without printing it."""
    if CP_PW_FILE.exists():
        pw = CP_PW_FILE.read_text(encoding="utf-8").strip()
        return modal.Secret.from_dict({"COPYPARTY_PW": pw})
    # Fallback when imported inside remote Modal container.
    return modal.Secret.from_dict({})


def _cp_auth_header(pw: str) -> dict[str, str]:
    tok = base64.b64encode(f":{pw}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _cp_list_files(base_url: str, pw: str | None = None) -> dict[str, int]:
    import requests

    headers = _cp_auth_header(pw) if pw else {}
    r = requests.get(f"{base_url}/?ls", headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()
    return {f["href"]: int(f["sz"]) for f in data.get("files", [])}


def _cp_free_gib(pw: str | None = None) -> float | None:
    import re
    import requests

    headers = _cp_auth_header(pw) if pw else {}
    r = requests.get(f"{CP_BASE}/?ls", headers=headers, timeout=30)
    r.raise_for_status()
    srvinf = str(r.json().get("srvinf", ""))
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(KiB|MiB|GiB|TiB|KB|MB|GB|TB)\s+free", srvinf)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    scale = {
        "KiB": 1 / (1024 * 1024),
        "MiB": 1 / 1024,
        "GiB": 1.0,
        "TiB": 1024.0,
        "KB": 1000 / (1024**3),
        "MB": 1000**2 / (1024**3),
        "GB": 1000**3 / (1024**3),
        "TB": 1000**4 / (1024**3),
    }[unit]
    return val * scale


MIN_FREE_GIB = 12.0


def _shard_output_name(input_name: str) -> str:
    """Derive `.logits.zst` output filename cleanly for `.bin.zst`, `.zst`, `.bin`, or arbitrary names."""
    if input_name.endswith(".bin.zst"):
        return input_name[: -len(".bin.zst")] + ".logits.zst"
    if input_name.endswith(".zst"):
        return input_name[: -len(".zst")] + ".logits.zst"
    if input_name.endswith(".bin"):
        return input_name[: -len(".bin")] + ".logits.zst"
    return f"{input_name}.logits.zst"


def _is_valid_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdefABCDEF" for c in val)
    )


def _cp_get_manifest(pw: str | None = None) -> dict[str, Any] | None:
    import requests

    url = f"{CP_LOGITS_BASE}/manifest.json"
    headers = _cp_auth_header(pw) if pw else {}
    r = requests.get(url, headers=headers, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, dict) else None


def _filter_pending_remote_shards(
    targets: list[str],
    remote_logits: dict[str, int],
    remote_manifest: dict[str, Any] | None,
    *,
    expected_teacher: str = MODEL_REPO,
    expected_top_k: int = 8,
    expected_stride: int = 1,
) -> tuple[list[str], list[str]]:
    """Return `(pending, skipped)` gating remote resume on remote manifest.json verification.

    A target shard is skipped only if its derived `.logits.zst` file exists remotely AND
    matches a non-truncated remote `manifest.json` entry on `compressed_bytes`, `teacher`,
    `top_k`, `stride`, and a valid 64-hex `sha256`.
    """
    manifest_by_name: dict[str, dict[str, Any]] = {}
    if isinstance(remote_manifest, dict):
        for entry in remote_manifest.get("shards", []):
            if isinstance(entry, dict) and isinstance(entry.get("filename"), str):
                manifest_by_name[entry["filename"]] = entry

    pending: list[str] = []
    skipped: list[str] = []
    for s in targets:
        out_name = _shard_output_name(s)
        remote_sz = remote_logits.get(out_name)
        entry = manifest_by_name.get(out_name)
        if remote_sz is None or entry is None:
            if remote_sz is not None and entry is None:
                print(
                    f"[gpu] remote shard {out_name} ({remote_sz:,} B) missing from manifest.json; will re-extract",
                    flush=True,
                )
            pending.append(s)
            continue

        try:
            comp_bytes = int(entry.get("compressed_bytes", -1))
            entry_top_k = int(entry.get("top_k", -1))
            entry_stride = int(entry.get("stride", -1))
        except (TypeError, ValueError):
            comp_bytes, entry_top_k, entry_stride = -1, -1, -1

        entry_teacher = entry.get("teacher")
        entry_sha = entry.get("sha256")
        is_truncated = bool(entry.get("truncated", False))

        valid = (
            not is_truncated
            and comp_bytes > 0
            and int(remote_sz) == comp_bytes
            and entry_teacher == expected_teacher
            and entry_top_k == int(expected_top_k)
            and entry_stride == int(expected_stride)
            and _is_valid_sha256_hex(entry_sha)
        )
        if valid:
            print(
                f"[gpu] skipping verified remote shard {out_name} "
                f"({remote_sz:,} B, sha256={entry_sha[:12]}...)",
                flush=True,
            )
            skipped.append(s)
        else:
            print(
                f"[gpu] remote shard {out_name} failed manifest verification "
                f"(remote_sz={remote_sz}, manifest_sz={comp_bytes}, teacher={entry_teacher!r}, "
                f"top_k={entry_top_k}, stride={entry_stride}, truncated={is_truncated}, "
                f"sha_ok={_is_valid_sha256_hex(entry_sha)}); will re-extract",
                flush=True,
            )
            pending.append(s)
    return pending, skipped


def _cp_put_file(local_path: Path, remote_name: str, pw: str, *, max_retries: int = 4) -> None:
    import requests

    if not local_path.is_file():
        raise FileNotFoundError(f"Local shard missing before upload: {local_path}")

    url = f"{CP_LOGITS_BASE}/{remote_name}"
    headers = _cp_auth_header(pw)
    local_sz = local_path.stat().st_size
    last_err: Exception | None = None
    put_ok = False
    for attempt in range(max_retries):
        try:
            if not put_ok:
                # Remove any existing partial file first so copyparty doesn't rename retries.
                del_r = requests.delete(url, headers=headers, timeout=30)
                if del_r.status_code not in (200, 204, 404):
                    del_r.raise_for_status()
                with local_path.open("rb") as f:
                    r = requests.put(url, data=f, headers=headers, timeout=(60, 7200))
                r.raise_for_status()
                put_ok = True
            remote_files = _cp_list_files(CP_LOGITS_BASE, pw)
            remote_sz = remote_files.get(remote_name, -1)
            if remote_sz != local_sz:
                put_ok = False
                raise RuntimeError(
                    f"size mismatch after upload for {remote_name}: local={local_sz} remote={remote_sz}"
                )
            return
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                delay = min(30.0, 3.0 * (2**attempt))
                print(f"[upload] retry {attempt + 1}/{max_retries - 1} for {remote_name} in {delay:.1f}s: {e}", flush=True)
                time.sleep(delay)
    assert last_err is not None
    raise last_err


def _cp_merge_and_put_manifest(
    new_entry: dict[str, Any],
    pw: str,
    *,
    max_retries: int = 4,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    import requests
    import tempfile

    url = f"{CP_LOGITS_BASE}/manifest.json"
    headers = _cp_auth_header(pw)

    # Phase 1: Fetch and merge ONCE before any DELETE so a transient PUT failure never
    # re-GETs a 404 or wipes the remote manifest.
    orig_manifest: dict[str, Any] | None = None
    fetch_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
            orig_manifest = r.json()
            break
        except Exception as e:
            fetch_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
    if orig_manifest is None:
        assert fetch_err is not None
        raise fetch_err

    # Persist a local pre-delete backup of the original manifest before modifying remote state.
    bdir = backup_dir
    if bdir is None:
        bdir = (CACHE_ROOT / "manifest_backups") if CACHE_ROOT.exists() else (Path(tempfile.gettempdir()) / "modal_extract_manifest_backups")
    backup_path: Path | None = None
    try:
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = bdir / f"manifest.pre_delete.{ts}.json"
        backup_path.write_text(json.dumps(orig_manifest, indent=2) + "\n", encoding="utf-8")
    except Exception as backup_err:
        print(f"[manifest] warning: failed to write local pre-delete backup: {backup_err}", flush=True)
        backup_path = None

    manifest = dict(orig_manifest)
    shards_by_name: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("shards", []):
        if isinstance(entry, dict) and isinstance(entry.get("filename"), str):
            shards_by_name[entry["filename"]] = entry
    shards_by_name[new_entry["filename"]] = new_entry
    ordered = [shards_by_name[k] for k in sorted(shards_by_name.keys())]
    versions = sorted({int(e.get("format_version", 1)) for e in ordered})
    manifest.update(
        {
            "manifest_version": 1,
            "shard_format_version": versions[-1] if versions else 2,
            "num_shards": len(ordered),
            "total_seqs": sum(int(e.get("num_seqs", 0)) for e in ordered),
            "total_tokens": sum(int(e.get("num_tokens", 0)) for e in ordered),
            "total_compressed_bytes": sum(int(e.get("compressed_bytes", 0)) for e in ordered),
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "shards": ordered,
        }
    )
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    # Phase 2: Delete + PUT + verify using the in-memory merged payload (never re-GET orig_manifest).
    last_err: Exception | None = None
    put_ok = False
    for attempt in range(max_retries):
        try:
            if not put_ok:
                # copyparty renames duplicates on PUT unless the existing file is deleted first.
                del_r = requests.delete(url, headers=headers, timeout=30)
                if del_r.status_code not in (200, 204, 404):
                    del_r.raise_for_status()
                put_r = requests.put(url, data=payload, headers=headers, timeout=60)
                put_r.raise_for_status()
                put_ok = True
            # Re-fetch to verify persisted JSON matches num_shards.
            chk = requests.get(url, headers=headers, timeout=30)
            chk.raise_for_status()
            chk_data = chk.json()
            if chk_data.get("num_shards") != len(ordered):
                put_ok = False
                raise RuntimeError(
                    f"manifest verify mismatch: expected num_shards={len(ordered)} got {chk_data.get('num_shards')}"
                )
            return chk_data
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
    assert last_err is not None
    if backup_path is not None:
        raise RuntimeError(
            f"Failed to upload merged manifest.json after {max_retries} attempts "
            f"(pre-delete backup saved at {backup_path}): {last_err}"
        ) from last_err
    raise last_err


@app.function(
    image=cpu_image,
    volumes={str(CACHE_ROOT): vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def cache_assets(shard_names: list[str] | None = None) -> dict[str, Any]:
    """Cheap CPU-only job: cache model weights, tokenizer, and target .bin.zst shards."""
    import requests
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    targets = shard_names or TARGET_SHARDS
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[cache] downloading model {MODEL_REPO} -> {MODEL_DIR}", flush=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=str(MODEL_DIR),
        ignore_patterns=["*.md", ".gitattributes"],
    )
    print(f"[cache] model ready in {time.monotonic() - t0:.1f}s", flush=True)

    t1 = time.monotonic()
    print(f"[cache] downloading tokenizer {TOKENIZER_REPO} -> {TOKENIZER_DIR}", flush=True)
    snapshot_download(
        repo_id=TOKENIZER_REPO,
        local_dir=str(TOKENIZER_DIR),
        allow_patterns=[
            "tokenizer*",
            "vocab*",
            "merges*",
            "special_tokens*",
            "added_tokens*",
            "config.json",
            "generation_config.json",
            "*.py",
        ],
    )
    print(f"[cache] tokenizer ready in {time.monotonic() - t1:.1f}s", flush=True)

    remote_sizes = _cp_list_files(CP_BASE)
    downloaded = 0
    skipped = 0
    total_bytes = 0
    for name in targets:
        expected = remote_sizes.get(name)
        if expected is None:
            raise FileNotFoundError(f"Shard {name} not found at {CP_BASE}/")
        dst = INPUT_DIR / name
        if dst.exists() and dst.stat().st_size == expected:
            print(f"[cache] skip existing {name} ({expected:,} B)", flush=True)
            skipped += 1
            total_bytes += expected
            continue
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        url = f"{CP_BASE}/{name}"
        print(f"[cache] downloading {name} ({expected / 1e6:.1f} MB)...", flush=True)
        with requests.get(url, stream=True, timeout=(30, 600)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
        actual = tmp.stat().st_size
        if actual != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Size mismatch for {name}: got {actual} expected {expected}")
        os.replace(tmp, dst)
        downloaded += 1
        total_bytes += actual

    vol.commit()
    elapsed = time.monotonic() - t0
    print(f"[cache] done in {elapsed:.1f}s (downloaded={downloaded} skipped={skipped} shards={total_bytes/1e9:.2f} GB)", flush=True)
    return {
        "model_dir": str(MODEL_DIR),
        "tokenizer_dir": str(TOKENIZER_DIR),
        "downloaded_shards": downloaded,
        "skipped_shards": skipped,
        "total_shard_bytes": total_bytes,
        "elapsed_s": elapsed,
    }


@app.function(
    image=cpu_image,
    volumes={str(CACHE_ROOT): vol},
    cpu=2,
    memory=4096,
    timeout=7200,
    max_containers=1,  # serialize manifest.json merges safely across shards
    secrets=[_load_copyparty_secret()],
)
def upload_shard_from_volume(out_name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Cheap CPU-only background uploader so the $3.39/hr GPU never idles on slow HTTP PUT."""
    vol.reload()
    pw = os.environ.get("COPYPARTY_PW", "").strip()
    if not pw:
        raise RuntimeError("COPYPARTY_PW missing from Modal Secret")
    src = CACHE_ROOT / "logits_out" / out_name
    if not src.exists():
        raise FileNotFoundError(f"Staged shard not found on volume: {src}")
    t0 = time.monotonic()
    free_gib = _cp_free_gib(pw)
    if free_gib is not None and free_gib < MIN_FREE_GIB:
        raise RuntimeError(
            f"cp.hkub.us free space guard triggered before uploading {out_name}: "
            f"{free_gib:.2f} GiB free < {MIN_FREE_GIB:.1f} GiB minimum (shard kept on volume)"
        )
    print(f"[cpu-upload] uploading {out_name} ({src.stat().st_size / 1e9:.3f} GB, cp_free={free_gib if free_gib is not None else 'unknown'} GiB)...", flush=True)
    _cp_put_file(src, out_name, pw)
    updated_manifest = _cp_merge_and_put_manifest(entry, pw)
    src.unlink(missing_ok=True)
    vol.commit()
    dt = time.monotonic() - t0
    print(
        f"[cpu-upload] done {out_name} in {dt:.1f}s | "
        f"manifest num_shards={updated_manifest['num_shards']} total_tokens={updated_manifest['total_tokens']:,}",
        flush=True,
    )
    return {
        "filename": out_name,
        "upload_s": dt,
        "num_shards": updated_manifest["num_shards"],
        "total_tokens": updated_manifest["total_tokens"],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=gpu_image,
    volumes={str(CACHE_ROOT): vol},
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=28800,  # 8h hard Modal timeout; inner budget guard stops <= 7.5h
    secrets=[_load_copyparty_secret()],
)
def run_gpu_extract(
    shard_names: list[str] | None = None,
    *,
    smoke_batches: int = 0,
    batch_size: int = 32,
    max_num_batched_tokens: int = 65536,
    lm_head_chunk_size: int = 4096,
    gpu_memory_utilization: float = 0.90,
    budget_seconds: int = HARD_BUDGET_SECONDS,
    skip_existing_remote: bool = True,
) -> dict[str, Any]:
    """Load vLLM once on RTX-PRO-6000 and extract smoke batches or full shards."""
    import numpy as np
    import torch

    sys.path.insert(0, "/app")
    import extract_teacher_logits as etl
    from logit_shards import AsyncLogitShardWriter, logit_positions_per_seq

    t_container = time.monotonic()
    print(f"[gpu] torch={torch.__version__} cuda={torch.version.cuda} dev={torch.cuda.get_device_name(0)}", flush=True)
    cap = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[gpu] compute_cap=sm_{cap[0]}{cap[1]} vram={vram_gb:.1f} GiB", flush=True)

    pw = os.environ.get("COPYPARTY_PW", "").strip()
    if smoke_batches == 0 and not pw:
        raise RuntimeError("COPYPARTY_PW missing from Modal Secret")

    model_path = str(MODEL_DIR) if (MODEL_DIR / "config.json").exists() else MODEL_REPO
    tok_path = str(TOKENIZER_DIR) if TOKENIZER_DIR.exists() else TOKENIZER_REPO
    print(f"[gpu] model_path={model_path} tok_path={tok_path}", flush=True)

    targets = shard_names or TARGET_SHARDS
    if smoke_batches == 0 and skip_existing_remote:
        remote_logits = _cp_list_files(CP_LOGITS_BASE, pw)
        remote_manifest = _cp_get_manifest(pw)
        pending, _skipped = _filter_pending_remote_shards(
            targets,
            remote_logits,
            remote_manifest,
            expected_teacher=MODEL_REPO,
            expected_top_k=8,
            expected_stride=1,
        )
        targets = pending
        if not targets:
            print("[gpu] all target shards already uploaded!", flush=True)
            return {"status": "all_done", "written_shards": []}

    t_load = time.monotonic()
    extractor = etl.VLLMInProcessHookExtractor(
        model=model_path,
        tokenizer=tok_path,
        seq_len=2048,
        max_model_len=0,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=0,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=False,
        quantization="",
        dtype="auto",
        kv_cache_dtype="auto",
        language_model_only=True,
        nvfp4_moe_backend="auto",
        trust_remote_code=True,
        lm_head_chunk_size=lm_head_chunk_size,
        vocab_size=248320,
        compile_lse_kernel=False,
    )
    load_s = time.monotonic() - t_load
    print(f"[gpu] vLLM engine loaded in {load_s:.1f}s (total elapsed {time.monotonic() - t_container:.1f}s)", flush=True)

    try:
        if smoke_batches > 0:
            in_path = INPUT_DIR / targets[0]
            tokens_1d = etl.load_input_token_shard(in_path)
            seqs = etl.pack_token_sequences(tokens_1d, 2048)
            n_run = min(len(seqs), (smoke_batches + 1) * batch_size)
            seqs = seqs[:n_run]
            print(f"[smoke] running {n_run} seqs ({n_run * 2048:,} tok) from {in_path.name}...", flush=True)
            times = []
            toks = []
            for b_idx, s0 in enumerate(range(0, n_run, batch_size)):
                s1 = min(s0 + batch_size, n_run)
                tb = time.monotonic()
                b_ids, b_lp = extractor.extract_batch(
                    seqs[s0:s1, :-1],
                    top_k=8,
                    stride=1,
                    target_ids=seqs[s0:s1, 1:],
                    force_include_gold=True,
                )
                dt = time.monotonic() - tb
                nt = (s1 - s0) * 2048
                print(
                    f"[smoke] batch {b_idx}: {s1 - s0} seqs ({nt:,} tok) in {dt:.2f}s ({nt/dt:,.0f} tok/s) "
                    f"ids={b_ids.shape} lp={b_lp.shape} finite={bool(np.isfinite(b_lp).all())}",
                    flush=True,
                )
                if b_idx > 0:
                    times.append(dt)
                    toks.append(nt)
            steady_tok_s = sum(toks) / max(1e-6, sum(times))
            total_s = time.monotonic() - t_container
            est_cost = total_s / 3600.0 * GPU_RATE_PER_HOUR
            print(
                f"[smoke-done] steady_tok_s={steady_tok_s:,.0f} load_s={load_s:.1f}s "
                f"total_s={total_s:.1f}s est_cost=${est_cost:.3f}",
                flush=True,
            )
            return {
                "status": "smoke_ok",
                "steady_tok_s": steady_tok_s,
                "load_s": load_s,
                "total_s": total_s,
                "est_cost_usd": est_cost,
                "gpu": torch.cuda.get_device_name(0),
                "compute_cap": f"sm_{cap[0]}{cap[1]}",
            }

        # Full extraction loop (reuses loaded vLLM engine, enforces hard budget guard).
        # Stage compressed shards on the Modal Volume and offload slow HTTP upload to a cheap CPU worker.
        out_dir = CACHE_ROOT / "logits_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[dict[str, Any]] = []
        upload_calls: list[Any] = []
        stopped_for_budget = False
        est_shard_s = 3400.0  # updated dynamically from measured throughput

        seq_len = 2048
        stride = 1
        top_k = 8
        lsteps = logit_positions_per_seq(seq_len, stride)

        for idx, name in enumerate(targets):
            free_gib = _cp_free_gib(pw)
            if free_gib is not None and free_gib < MIN_FREE_GIB:
                print(
                    f"[space-guard] stopping cleanly before {name}: "
                    f"{free_gib:.2f} GiB free < {MIN_FREE_GIB:.1f} GiB minimum",
                    flush=True,
                )
                stopped_for_budget = True
                break
            elapsed = time.monotonic() - t_container
            remaining = budget_seconds - elapsed
            if elapsed >= budget_seconds or (idx > 0 and remaining < est_shard_s * 0.90):
                print(
                    f"[budget] stopping cleanly before {name}: elapsed={elapsed/3600:.2f}h "
                    f"remaining={remaining/60:.1f}m est_shard={est_shard_s/60:.1f}m",
                    flush=True,
                )
                stopped_for_budget = True
                break

            in_path = INPUT_DIR / name
            out_name = _shard_output_name(name)
            out_path = out_dir / out_name
            print(f"[extract] === shard {idx + 1}/{len(targets)}: {name} -> {out_name} ===", flush=True)

            t_load_in = time.monotonic()
            tokens_1d = etl.load_input_token_shard(in_path)
            seqs = etl.pack_token_sequences(tokens_1d, seq_len)
            n_seqs = int(seqs.shape[0])
            print(
                f"[extract] loaded {name}: {n_seqs} seqs ({n_seqs * seq_len:,} tok) in {time.monotonic() - t_load_in:.1f}s",
                flush=True,
            )

            shard_ids = np.empty((n_seqs, lsteps, top_k), dtype=np.int32)
            shard_lp = np.empty((n_seqs, lsteps, top_k), dtype=np.float16)

            t_shard = time.monotonic()
            t_last_log = t_shard
            n_batches = (n_seqs + batch_size - 1) // batch_size
            pending_job = None

            for b_idx, s0 in enumerate(range(0, n_seqs, batch_size)):
                s1 = min(s0 + batch_size, n_seqs)
                wait_fn = extractor.extract_batch_async(
                    seqs[s0:s1, :-1],
                    top_k=top_k,
                    stride=stride,
                    target_ids=seqs[s0:s1, 1:],
                    force_include_gold=True,
                )
                if pending_job is not None:
                    p0, p1, prev_wait = pending_job
                    b_ids, b_lp = prev_wait()
                    shard_ids[p0:p1] = b_ids
                    shard_lp[p0:p1] = b_lp
                pending_job = (s0, s1, wait_fn)

                now = time.monotonic()
                if (now - t_last_log) >= 60.0 or (b_idx + 1) == n_batches:
                    done_tok = s1 * seq_len
                    dt = max(1e-6, now - t_shard)
                    print(
                        f"[extract-prog] {name} batch {b_idx + 1}/{n_batches} "
                        f"({100.0 * s1 / n_seqs:.1f}%) {done_tok / dt:,.0f} tok/s "
                        f"container={((now - t_container)/3600):.2f}h",
                        flush=True,
                    )
                    t_last_log = now

            if pending_job is not None:
                p0, p1, prev_wait = pending_job
                b_ids, b_lp = prev_wait()
                shard_ids[p0:p1] = b_ids
                shard_lp[p0:p1] = b_lp

            dt_shard = max(1e-6, time.monotonic() - t_shard)
            shard_toks = n_seqs * seq_len
            tok_s = shard_toks / dt_shard
            est_shard_s = dt_shard + 30.0  # include zstd + volume commit (upload is async CPU!)
            print(f"[extract] compute done {out_name}: {shard_toks:,} tok in {dt_shard:.1f}s ({tok_s:,.0f} tok/s)", flush=True)

            t_write = time.monotonic()
            with AsyncLogitShardWriter(zstd_level=1, zstd_threads=4, max_pending=1) as writer:
                writer.submit(
                    out_path,
                    teacher=MODEL_REPO,
                    vocab_size=248320,
                    stride=stride,
                    tokens=seqs,
                    topk_ids=shard_ids,
                    topk_logprobs=shard_lp,
                    topk_logz=None,
                    gold_included=True,
                )
                writer.flush()
                _, hdr, raw_sz, comp_sz = writer.written_shards[0]
                sha = writer.get_sha256(out_path) or _sha256_file(out_path)

            del shard_ids, shard_lp, seqs, tokens_1d
            print(
                f"[extract] compressed {out_name}: {comp_sz/1e9:.3f} GB ({raw_sz/max(1,comp_sz):.2f}x) in {time.monotonic()-t_write:.1f}s",
                flush=True,
            )

            t_commit = time.monotonic()
            vol.commit()
            print(f"[extract] committed {out_name} to volume in {time.monotonic()-t_commit:.1f}s; spawning CPU upload...", flush=True)
            entry = {
                "filename": out_name,
                "format_version": int(hdr.version),
                "teacher": MODEL_REPO,
                "quantization": "NVFP4",
                "vocab_size": 248320,
                "seq_len": seq_len,
                "stride": stride,
                "top_k": top_k,
                "gold_included": True,
                "has_logz": False,
                "num_seqs": int(hdr.num_seqs),
                "num_tokens": int(hdr.num_tokens),
                "num_logit_positions": int(hdr.num_logit_positions),
                "compressed_bytes": int(comp_sz),
                "sha256": sha,
                "truncated": False,
                "expected_full_seqs": int(hdr.num_seqs),
                "uploaded": True,
                "raw_bytes": int(raw_sz),
            }
            call = upload_shard_from_volume.spawn(out_name, entry)
            upload_calls.append(getattr(call, "object_id", str(call)))
            written.append(
                {
                    "filename": out_name,
                    "num_tokens": shard_toks,
                    "compressed_bytes": int(comp_sz),
                    "sha256": sha,
                    "compute_s": dt_shard,
                    "tok_s": tok_s,
                    "upload_call_id": upload_calls[-1],
                }
            )

        total_s = time.monotonic() - t_container
        total_toks = sum(w["num_tokens"] for w in written)
        avg_tok_s = total_toks / max(1e-6, sum(w["compute_s"] for w in written)) if written else 0.0
        est_cost = total_s / 3600.0 * GPU_RATE_PER_HOUR
        summary = {
            "status": "stopped_budget" if stopped_for_budget else "complete",
            "written_shards": written,
            "num_written": len(written),
            "total_new_tokens": total_toks,
            "avg_tok_s": avg_tok_s,
            "load_s": load_s,
            "total_s": total_s,
            "gpu_hours": total_s / 3600.0,
            "est_cost_usd": est_cost,
            "upload_call_ids": upload_calls,
        }
        print(f"[extract-summary] {json.dumps(summary)}", flush=True)
        return summary
    finally:
        extractor.close()


@app.local_entrypoint()
def main(
    step: str = "cache",
    shards: str = "",
    smoke_batches: int = 3,
    batch_size: int = 32,
    max_num_batched_tokens: int = 65536,
    budget_hours: float = 7.5,
) -> None:
    shard_list = [s.strip() for s in shards.split(",") if s.strip()] if shards else None
    if step == "cache":
        res = cache_assets.remote(shard_list)
        print(json.dumps(res, indent=2))
    elif step == "smoke":
        res = run_gpu_extract.remote(
            shard_list,
            smoke_batches=smoke_batches,
            batch_size=batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
            budget_seconds=1800,
        )
        print(json.dumps(res, indent=2))
    elif step == "extract":
        budget_s = int(min(HARD_BUDGET_SECONDS, budget_hours * 3600))
        res = run_gpu_extract.remote(
            shard_list,
            smoke_batches=0,
            batch_size=batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
            budget_seconds=budget_s,
        )
        print(json.dumps(res, indent=2))
        call_ids = res.get("upload_call_ids") or []
        if call_ids:
            print(f"[local] GPU container exited; waiting for {len(call_ids)} CPU upload(s) to finish...", flush=True)
            for cid in call_ids:
                up_res = modal.FunctionCall.from_id(cid).get()
                print(f"[local] upload finished: {json.dumps(up_res)}", flush=True)
    else:
        raise ValueError(f"Unknown --step {step!r} (expected: cache, smoke, extract)")
