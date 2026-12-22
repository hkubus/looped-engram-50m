"""Qwen tokenizer loading and DeepSeek-Engram canonicalization table builder."""

from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from config import QWEN_TOKENIZER_NAME, QWEN_VOCAB_SIZE


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_qwen_tokenizer(
    model_name: str = QWEN_TOKENIZER_NAME,
    local_files_only: bool = False,
) -> PreTrainedTokenizerBase:
    """Load the Qwen BPE tokenizer (151,936 padded vocab alignment)."""
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        if local_files_only:
            raise
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
    return tok


def canonicalize_text(text: str) -> str:
    """Apply NFKC normalization, lowercase, and strip leading/trailing whitespace."""
    return unicodedata.normalize("NFKC", text).lower().strip()


def build_canonicalization_table(
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    vocab_size: int = QWEN_VOCAB_SIZE,
    tokenizer_name: str = QWEN_TOKENIZER_NAME,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[torch.Tensor, int]:
    """Build or load the token_id -> canonical_id lookup table (int64 tensor of shape [vocab_size]).

    Mapping conventions:
      - 0: reserved for sequence-start zero-padding and unused/padding vocab slots (>= len(tokenizer))
      - 1: whitespace-only tokens (empty after strip)
      - 2..num_canonical-1: unique NFKC+lower+strip strings (and distinct special tokens)

    Returns:
      (canon_table, num_canonical_ids)
    """
    cache_path: Optional[Path] = None
    if use_cache and cache_dir is not None:
        key = hashlib.sha256(f"{tokenizer_name}:{vocab_size}:v1".encode("utf-8")).hexdigest()[:12]
        cache_path = Path(cache_dir) / f"canon_table_{key}.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            table = payload["table"]
            num_canon = int(payload["num_canonical"])
            if table.shape == (vocab_size,):
                return table, num_canon

    if tokenizer is None:
        tokenizer = load_qwen_tokenizer(tokenizer_name)

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    tok_len = min(len(tokenizer), vocab_size)

    table = torch.zeros(vocab_size, dtype=torch.int64)
    str_to_cid: dict[str, int] = {}
    next_cid = 2  # 0 = pad/unused, 1 = empty/whitespace

    # Decode each token id deterministically using the underlying vocabulary.
    # For byte-level BPE (Qwen), decode([i]) handles byte fallbacks cleanly.
    for tid in range(tok_len):
        if tid in special_ids:
            key_str = f"<SPECIAL:{tid}>"
            cid = str_to_cid.get(key_str)
            if cid is None:
                cid = next_cid
                str_to_cid[key_str] = cid
                next_cid += 1
            table[tid] = cid
            continue

        decoded = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        norm = canonicalize_text(decoded)
        if not norm:
            table[tid] = 1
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
        torch.save({"table": table, "num_canonical": num_canonical}, cache_path)

    return table, num_canonical
