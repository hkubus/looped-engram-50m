"""Qwen tokenizer loading and DeepSeek-Engram canonicalization table builder."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import unicodedata
import uuid
import warnings
from pathlib import Path
from typing import Any, Optional

from config import (
    QWEN_FALLBACK_TOKENIZER_NAME,
    QWEN_TOKENIZER_NAME,
    QWEN_VOCAB_SIZE,
)


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
CANON_CACHE_VERSION = "v3"
CANON_WHITESPACE_ID = 1
CANON_NEWLINE_ID = 2


def load_qwen_tokenizer(
    model_name: str = QWEN_TOKENIZER_NAME,
    local_files_only: bool = False,
    fallback_name: Optional[str] = QWEN_FALLBACK_TOKENIZER_NAME,
) -> Any:
    """Load the Qwen 3.6 BPE tokenizer (248,320 padded vocab alignment).

    Tries local cache first, then HF Hub, falling back to `fallback_name`
    (Qwen/Qwen3.5-0.8B, which shares the exact same 248,320 tokenizer) if needed.

    ``transformers`` (which pulls in ``torch``) is imported lazily inside this
    function so that importing this module never imports torch — critical on
    Kaggle TPU VMs where torch/torch_xla conflicts with JAX over TPU resources.
    """
    from transformers import AutoTokenizer

    candidates = [model_name]
    if fallback_name and fallback_name != model_name:
        candidates.append(fallback_name)

    last_err: Optional[Exception] = None
    # Pass 1: try local cache for all candidates before hitting the network.
    for name in candidates:
        try:
            return AutoTokenizer.from_pretrained(name, local_files_only=True)
        except Exception as err:
            last_err = err
    if not local_files_only:
        # Pass 2: online download fallback.
        for name in candidates:
            try:
                return AutoTokenizer.from_pretrained(name, local_files_only=False)
            except Exception as err:
                last_err = err
    assert last_err is not None
    raise last_err


def canonicalize_text(text: str) -> str:
    """Apply NFKC normalization, lowercase, and strip leading/trailing whitespace."""
    return unicodedata.normalize("NFKC", text).lower().strip()


def _canonicalize_fn_hash() -> str:
    """Return a short hash of `canonicalize_text` + version so edits auto-invalidate caches."""
    try:
        body = inspect.getsource(canonicalize_text).encode("utf-8")
    except (OSError, TypeError):
        body = canonicalize_text.__code__.co_code
    return hashlib.sha256(f"{CANON_CACHE_VERSION}:".encode("utf-8") + body).hexdigest()[:8]


def build_canonicalization_table(
    tokenizer: Optional[Any] = None,
    vocab_size: int = QWEN_VOCAB_SIZE,
    tokenizer_name: str = QWEN_TOKENIZER_NAME,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[Any, int]:
    """Build or load the token_id -> canonical_id lookup table (int64 array of shape [vocab_size]).

    Mapping conventions (cache version bumped from :v2 to :v3):
      - 0: reserved for sequence-start zero-padding and unused/padding vocab slots (>= len(tokenizer))
      - 1: non-newline whitespace-only / format-control tokens (empty after strip)
      - 2: newline-containing whitespace-only tokens (e.g. '\\n', '\\n\\n', '\\r\\n')
      - 3..num_canonical-1: unique NFKC+lower+strip strings (and distinct special tokens)

    Returns:
      (canon_table, num_canonical_ids) where canon_table is an int64 numpy array.

    This function deliberately avoids importing torch at module level. The table
    is built and cached as a plain ``.npy`` file; legacy ``.pt`` caches are read
    via a lazy torch import only when no ``.npy`` cache exists yet.
    """
    import numpy as np

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(tokenizer_name)

    cache_path: Optional[Path] = None
    npy_cache_path: Optional[Path] = None
    if use_cache and cache_dir is not None:
        special_sig = sorted(set(getattr(tokenizer, "all_special_ids", []) or []))
        fn_sig = _canonicalize_fn_hash()
        fp_parts = [
            f"{tokenizer_name}:{vocab_size}:{CANON_CACHE_VERSION}",
            f"fn={fn_sig}",
            f"len={len(tokenizer)}:sp={special_sig[:32]}",
        ]
        key = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:12]
        npy_cache_path = Path(cache_dir) / f"canon_table_{key}.npy"
        meta_path = Path(cache_dir) / f"canon_table_{key}.json"
        cache_path = Path(cache_dir) / f"canon_table_{key}.pt"  # legacy torch cache
        if npy_cache_path.exists() and meta_path.exists():
            try:
                table = np.load(str(npy_cache_path), allow_pickle=False)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                num_canon = int(meta["num_canonical"])
                if (
                    meta.get("version") == CANON_CACHE_VERSION
                    and meta.get("fn_hash") == fn_sig
                    and table.shape == (vocab_size,)
                    and table.dtype == np.int64
                    and num_canon >= 3
                    and (vocab_size == 0 or (int(table.min()) >= 0 and int(table.max()) < num_canon))
                ):
                    return table, num_canon
            except Exception as err:
                warnings.warn(
                    f"Ignoring corrupt canonicalization cache {npy_cache_path}: {err}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        elif cache_path.exists():
            # Legacy .pt cache: read once via lazy torch import, then migrate to .npy.
            try:
                import torch

                payload = torch.load(cache_path, map_location="cpu", weights_only=True)
                table_t = payload["table"]
                num_canon = int(payload["num_canonical"])
                cached_ver = payload.get("version")
                cached_fn = payload.get("fn_hash")
                if (
                    cached_ver == CANON_CACHE_VERSION
                    and cached_fn == fn_sig
                    and isinstance(table_t, torch.Tensor)
                    and table_t.shape == (vocab_size,)
                    and table_t.dtype == torch.int64
                    and num_canon >= 3
                    and (vocab_size == 0 or (int(table_t.min().item()) >= 0 and int(table_t.max().item()) < num_canon))
                ):
                    table = table_t.cpu().numpy().astype(np.int64)
                    _write_npy_cache(npy_cache_path, meta_path, table, num_canon, fn_sig)
                    return table, num_canon
            except Exception as err:
                warnings.warn(
                    f"Ignoring corrupt canonicalization cache {cache_path}: {err}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    if len(tokenizer) > vocab_size:
        warnings.warn(
            f"Tokenizer length ({len(tokenizer)}) exceeds vocab_size ({vocab_size}); "
            f"ids >= {vocab_size} will not be canonicalized.",
            RuntimeWarning,
            stacklevel=2,
        )
    tok_len = min(len(tokenizer), vocab_size)

    table = np.zeros(vocab_size, dtype=np.int64)
    str_to_cid: dict[str, int] = {}
    next_cid = 3  # 0 = pad/unused, 1 = non-newline whitespace, 2 = newline whitespace

    # Decode in chunks using batch_decode (fast Rust backend without huge single-call lists).
    decode_chunk = 4096
    for chunk_start in range(0, tok_len, decode_chunk):
        chunk_end = min(chunk_start + decode_chunk, tok_len)
        decoded_chunk = tokenizer.batch_decode(
            [[tid] for tid in range(chunk_start, chunk_end)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for offset, decoded in enumerate(decoded_chunk):
            tid = chunk_start + offset
            if tid in special_ids:
                key_str = f"<SPECIAL:{tid}>"
                cid = str_to_cid.get(key_str)
                if cid is None:
                    cid = next_cid
                    str_to_cid[key_str] = cid
                    next_cid += 1
                table[tid] = cid
                continue

            norm = canonicalize_text(decoded)
            if not norm or all(unicodedata.category(ch) in ("Cf", "Zs", "Zl", "Zp") for ch in norm):
                if "\n" in decoded or "\r" in decoded:
                    table[tid] = CANON_NEWLINE_ID
                else:
                    table[tid] = CANON_WHITESPACE_ID
            else:
                cid = str_to_cid.get(norm)
                if cid is None:
                    cid = next_cid
                    str_to_cid[norm] = cid
                    next_cid += 1
                table[tid] = cid

    num_canonical = next_cid

    if npy_cache_path is not None:
        _write_npy_cache(npy_cache_path, meta_path, table, num_canonical, _canonicalize_fn_hash())

    return table, num_canonical


def _write_npy_cache(
    npy_path: Path,
    meta_path: Path,
    table: Any,
    num_canonical: int,
    fn_sig: str,
) -> None:
    """Atomically write the canon table as .npy + .json meta (no torch involved)."""
    import numpy as np

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_meta = meta_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        # np.save appends .npy if the filename lacks it; open a file handle to
        # control the exact path.
        with open(tmp_npy, "wb") as f:
            np.save(f, table, allow_pickle=False)
        tmp_meta.write_text(
            json.dumps(
                {
                    "num_canonical": int(num_canonical),
                    "version": CANON_CACHE_VERSION,
                    "fn_hash": fn_sig,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp_npy, npy_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for p in (tmp_npy, tmp_meta):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
