"""Qwen tokenizer loading and DeepSeek-Engram canonicalization table builder."""

from __future__ import annotations

import hashlib
import inspect
import os
import unicodedata
import uuid
import warnings
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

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
) -> PreTrainedTokenizerBase:
    """Load the Qwen 3.6 BPE tokenizer (248,320 padded vocab alignment).

    Tries local cache first, then HF Hub, falling back to `fallback_name`
    (Qwen/Qwen3.5-0.8B, which shares the exact same 248,320 tokenizer) if needed.
    """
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
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    vocab_size: int = QWEN_VOCAB_SIZE,
    tokenizer_name: str = QWEN_TOKENIZER_NAME,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[torch.Tensor, int]:
    """Build or load the token_id -> canonical_id lookup table (int64 tensor of shape [vocab_size]).

    Mapping conventions (cache version bumped from :v2 to :v3):
      - 0: reserved for sequence-start zero-padding and unused/padding vocab slots (>= len(tokenizer))
      - 1: non-newline whitespace-only / format-control tokens (empty after strip)
      - 2: newline-containing whitespace-only tokens (e.g. '\\n', '\\n\\n', '\\r\\n')
      - 3..num_canonical-1: unique NFKC+lower+strip strings (and distinct special tokens)

    Returns:
      (canon_table, num_canonical_ids)
    """
    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(tokenizer_name)

    cache_path: Optional[Path] = None
    if use_cache and cache_dir is not None:
        special_sig = sorted(set(getattr(tokenizer, "all_special_ids", []) or []))
        fn_sig = _canonicalize_fn_hash()
        fp_parts = [
            f"{tokenizer_name}:{vocab_size}:{CANON_CACHE_VERSION}",
            f"fn={fn_sig}",
            f"len={len(tokenizer)}:sp={special_sig[:32]}",
        ]
        key = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:12]
        cache_path = Path(cache_dir) / f"canon_table_{key}.pt"
        if cache_path.exists():
            try:
                payload = torch.load(cache_path, map_location="cpu", weights_only=True)
                table = payload["table"]
                num_canon = int(payload["num_canonical"])
                cached_ver = payload.get("version")
                cached_fn = payload.get("fn_hash")
                if (
                    cached_ver == CANON_CACHE_VERSION
                    and cached_fn == fn_sig
                    and isinstance(table, torch.Tensor)
                    and table.shape == (vocab_size,)
                    and table.dtype == torch.int64
                    and num_canon >= 3
                    and (vocab_size == 0 or int(table.max().item()) < num_canon)
                ):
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

    table = torch.zeros(vocab_size, dtype=torch.int64)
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

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            torch.save(
                {
                    "table": table,
                    "num_canonical": num_canonical,
                    "version": CANON_CACHE_VERSION,
                    "fn_hash": _canonicalize_fn_hash(),
                },
                tmp_path,
            )
            os.replace(tmp_path, cache_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    return table, num_canonical
