"""Pure NumPy CPU precomputation of Engram hash indices, Count-Sketch signs, and 1-gram canonical IDs.

Bit-for-bit match with PyTorch ``EngramTable`` (``engram.py``) and ``EngramTableV2``
(``model.py`` ``_engram_table_forward_with_cache``) across ALL sequences including
those containing ``eot_token_id`` and ``T=1, 2``.

Critical implementation note — 64-bit overflow semantics:
PyTorch uses signed ``int64`` two's-complement wraparound multiplication. NumPy
``np.int64`` multiplication also wraps but emits RuntimeWarning and is technically
UB. We compute everything in ``np.uint64`` instead: unsigned multiplication mod 2^64
produces the *identical bit pattern* as signed two's-complement wraparound, without
warnings or UB. After every operation we mask with ``& 0x7FFFFFFFFFFFFFFF`` exactly
like PyTorch, keeping ``h`` non-negative in ``[0, 2^63 - 1]`` so that ``% primes``
matches ``torch.remainder(h, primes)`` bit-for-bit and ``h >> N`` (logical shift on
uint64) matches PyTorch's arithmetic shift on non-negative int64.

No PyTorch dependency is required at runtime (e.g. on Kaggle TPU). PyTorch is only
used optionally to load ``.pt`` canon-table caches when available.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Optional, Sequence
import warnings

import numpy as np

logger = logging.getLogger(__name__)

# Must match tokenizer_utils.CANON_CACHE_VERSION so stale .cache/canon_table_*.pt
# files (e.g. v1/v2 caches without version=="v3") are rejected.
CANON_CACHE_VERSION = "v3"

# ---------------------------------------------------------------------------
# Constants — must match engram.py and model.py exactly.
# ---------------------------------------------------------------------------

# Distinct large odd int64 multipliers for multiplicative-XOR hashing across heads.
_HASH_M1 = (
    0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF,
    0xBF58476D1CE4E5B9 & 0x7FFFFFFFFFFFFFFF,
    0x94D049BB133111EB & 0x7FFFFFFFFFFFFFFF,
    0xD6E8FEB86659FD93 & 0x7FFFFFFFFFFFFFFF,
    0xA5A3564E27F8862D & 0x7FFFFFFFFFFFFFFF,
    0x5851F42D4C957F2D & 0x7FFFFFFFFFFFFFFF,
    0x2545F4914F6CDD1D & 0x7FFFFFFFFFFFFFFF,
    0x4CF5AD432745937F & 0x7FFFFFFFFFFFFFFF,
)
_HASH_M2 = (
    0xC6A4A7935BD1E995 & 0x7FFFFFFFFFFFFFFF,
    0x9E3779B185EBCA87 & 0x7FFFFFFFFFFFFFFF,
    0xC2B2AE3D27D4EB4F & 0x7FFFFFFFFFFFFFFF,
    0x165667B19E3779F9 & 0x7FFFFFFFFFFFFFFF,
    0x85EBCA77C2B2AE63 & 0x7FFFFFFFFFFFFFFF,
    0x27D4EB2F165667C5 & 0x7FFFFFFFFFFFFFFF,
    0x94D049BB133111ED & 0x7FFFFFFFFFFFFFFF,
    0xD6E8FEB86659FD95 & 0x7FFFFFFFFFFFFFFF,
)
_HASH_M3 = (
    0x369DEA0F31A53F85 & 0x7FFFFFFFFFFFFFFF,
    0xDB4F0B9175AE2165 & 0x7FFFFFFFFFFFFFFF,
    0xB7E151628AED2A6B & 0x7FFFFFFFFFFFFFFF,
    0xF1BBCDC8F1BBCDC9 & 0x7FFFFFFFFFFFFFFF,
    0x6A09E667F3BCC909 & 0x7FFFFFFFFFFFFFFF,
    0xBB67AE8584CAA73B & 0x7FFFFFFFFFFFFFFF,
    0x3C6EF372FE94F82B & 0x7FFFFFFFFFFFFFFF,
    0xA54FF53A5F1D36F1 & 0x7FFFFFFFFFFFFFFF,
)

_INT64_POS_MASK = 0x7FFFFFFFFFFFFFFF

# SplitMix64 finalizer constants (model.py).
_SPLITMIX_C1 = 0xBF58476D1CE4E5B9 & 0x7FFFFFFFFFFFFFFF
_SPLITMIX_C2 = 0x94D049BB133111EB & 0x7FFFFFFFFFFFFFFF

# NumPy uint64 scalars for warning-free wraparound arithmetic.
_U64_POS_MASK = np.uint64(_INT64_POS_MASK)
_U64_SPLITMIX_C1 = np.uint64(_SPLITMIX_C1)
_U64_SPLITMIX_C2 = np.uint64(_SPLITMIX_C2)

# EngramTableV4 (engram.py) constants. v4 uses SIGNED int64 arithmetic shifts in
# `_splitmix64_mix_int64` (a quirk vs standard SplitMix64, which uses logical
# shifts on uint64): for negative intermediate values the two differ, so the v4
# path must replicate signed int64 semantics exactly (np.int64 arithmetic shifts
# + two's-complement wraparound multiplication, warnings suppressed).
_V4_SPLITMIX_C1 = np.int64(-4658895280553007687)   # 0xBF58476D1CE4E5B9 as signed int64
_V4_SPLITMIX_C2 = np.int64(-7723592293110705685)   # 0x94D049BB133111EB as signed int64
_V4_SIGN_XOR = np.int64(0x517CC1B727220A95)         # post-SplitMix64 sign-domain separator
_V4_POS_MASK = np.int64(0x7FFFFFFFFFFFFFFF)


def _splitmix64_mix_int64_v4(x: np.ndarray) -> np.ndarray:
    """Exact port of ``engram.py::_splitmix64_mix_int64`` (EngramTableV4).

    Signed int64 wraparound multiplication with ARITHMETIC right shifts (matching
    PyTorch int64 semantics; differs from standard SplitMix64's logical shifts
    whenever an intermediate value is negative). NumPy int64 multiply wraps
    identically but warns, so warnings are suppressed locally.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = (x ^ (x >> 30)) * _V4_SPLITMIX_C1
        z = (z ^ (z >> 27)) * _V4_SPLITMIX_C2
        z = z ^ (z >> 31)
    return z


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class EngramBatch:
    """Precomputed Engram inputs for a batch of token sequences.

    Attributes:
        indices: int32 array of shape ``(B, T, n_heads)`` — concatenated table row
            indices for all 2-gram and 3-gram heads (with per-head offsets applied).
        signs: Optional int8 array of shape ``(B, T, n_heads)`` with values in
            ``{-1, +1}`` — Count-Sketch sign flips. ``None`` when disabled.
        c0: Optional int32 array of shape ``(B, T)`` — 1-gram canonical token IDs.
            ``None`` when ``engram_1gram=False``.
    """

    indices: np.ndarray
    signs: Optional[np.ndarray]
    c0: Optional[np.ndarray]


def make_identity_canon_table(vocab_size: int) -> np.ndarray:
    """Identity canonicalization table shifted by +1 (0 reserved for pad).

    Matches ``EngramTable``'s default when ``canon_table=None``:
    ``torch.arange(1, vocab_size + 1, dtype=torch.int64)``.
    """
    return np.arange(1, vocab_size + 1, dtype=np.int64)


def _try_load_canon_table_path(
    path: Path,
    vocab_size: int,
    *,
    expected_tokenizer_name: Optional[str] = None,
    require_cache_version: bool = False,
    allow_pt: bool = False,
) -> Optional[np.ndarray]:
    """Load a canon table from ``.npy`` (or ``.pt`` only when ``allow_pt=True``).

    When loading ``.npy``, checks a companion ``.json`` metadata file when present
    (and requires it when ``require_cache_version=True`` for ``.cache/`` scans)
    to validate ``version == CANON_CACHE_VERSION`` and ``tokenizer_name``.
    Never imports ``torch`` unless ``allow_pt=True`` and ``path`` ends with ``.pt``.
    """
    if not path.exists():
        return None
    suffix = path.suffix.lower()
    if suffix == ".npy":
        try:
            meta_path = path.with_suffix(".json")
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    return None
                cached_ver = meta.get("version")
                if require_cache_version:
                    if cached_ver != CANON_CACHE_VERSION:
                        return None
                elif cached_ver is not None and cached_ver != CANON_CACHE_VERSION:
                    return None
                cached_tok = meta.get("tokenizer_name")
                if expected_tokenizer_name and cached_tok and cached_tok != expected_tokenizer_name:
                    return None
            elif require_cache_version:
                return None

            arr = np.load(str(path), allow_pickle=False)
            if arr.shape == (vocab_size,):
                if meta_path.is_file():
                    num_canon = meta.get("num_canonical")
                    if num_canon is not None:
                        num_canon_i = int(num_canon)
                        if num_canon_i < 3 or (vocab_size > 0 and int(arr.max()) >= num_canon_i):
                            return None
                return arr.astype(np.int64)
        except Exception:
            pass
        return None
    if suffix == ".pt":
        if not allow_pt:
            return None
        try:
            import torch  # noqa: F401 — optional, only for explicit .pt path

            payload = torch.load(str(path), map_location="cpu", weights_only=True)
            if isinstance(payload, dict):
                cached_ver = payload.get("version")
                if require_cache_version:
                    if cached_ver != CANON_CACHE_VERSION:
                        return None
                elif cached_ver is not None and cached_ver != CANON_CACHE_VERSION:
                    return None
                cached_tok = payload.get("tokenizer_name")
                if expected_tokenizer_name and cached_tok and cached_tok != expected_tokenizer_name:
                    return None
                if "table" not in payload:
                    return None
                table = payload["table"]
            else:
                if require_cache_version:
                    return None
                table = payload
            arr = table.cpu().numpy() if hasattr(table, "cpu") else np.asarray(table)
            if arr.shape == (vocab_size,):
                return arr.astype(np.int64)
        except Exception:
            pass
        return None
    return None


def load_or_build_canon_table(
    cfg: "ModelConfig",
    canon_table_path: Optional[str] = None,
    allow_tokenizer_build: bool = False,
    *,
    strict: bool = False,
) -> np.ndarray:
    """Load or build the token_id -> canonical_id lookup table.

    Priority:
      1. Explicit ``canon_table_path`` (``.npy`` or ``.pt``). If explicitly provided
         (truthy) and missing, raises ``FileNotFoundError``; if invalid/mismatched,
         raises ``ValueError`` (never silently falls back to identity).
      2. Default cache dir (``.cache/canon_table_*.npy`` only; ``.pt`` caches are
         never globbed so a fresh JAX process never imports ``torch``), rejecting
         stale/mismatched caches via companion ``.json`` metadata.
      3. Build via ``tokenizer_utils.build_canonicalization_table`` if
         ``allow_tokenizer_build=True``.
      4. Identity fallback: ``make_identity_canon_table(cfg.vocab_size)`` — raises
         ``RuntimeError`` if ``strict=True``, otherwise emits a loud ``RuntimeWarning``
         and logs a warning so identity fallback is never silent.

    Returns an int64 array of shape ``(vocab_size,)``.
    """
    vocab_size = cfg.vocab_size
    expected_tok = getattr(cfg, "tokenizer_name", None)

    # 1. Explicit path (must exist and be valid; never silently fall back).
    if canon_table_path:
        explicit_path = Path(canon_table_path)
        if not explicit_path.exists():
            raise FileNotFoundError(
                f"Explicit canon_table_path does not exist: {explicit_path}"
            )
        result = _try_load_canon_table_path(
            explicit_path,
            vocab_size,
            expected_tokenizer_name=expected_tok,
            require_cache_version=False,
            allow_pt=True,
        )
        if result is None:
            raise ValueError(
                f"Failed to load valid canon table from {explicit_path} "
                f"(expected shape ({vocab_size},), version={CANON_CACHE_VERSION!r}, "
                f"tokenizer_name={expected_tok!r})"
            )
        return result

    # 2. Default cache directory next to repo root (.npy + companion .json only;
    # never glob .pt files so torch is never imported in a JAX process).
    cache_dir = Path(__file__).resolve().parent.parent / ".cache"
    if cache_dir.is_dir():
        for candidate in sorted(cache_dir.glob("canon_table_*.npy")):
            result = _try_load_canon_table_path(
                candidate,
                vocab_size,
                expected_tokenizer_name=expected_tok,
                require_cache_version=True,
                allow_pt=False,
            )
            if result is not None:
                return result

    # 3. Build via tokenizer (transformers imported lazily; table built torch-free as .npy).
    if allow_tokenizer_build:
        try:
            import sys

            repo_root = str(Path(__file__).resolve().parent.parent)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from tokenizer_utils import build_canonicalization_table

            table, _num_canon = build_canonicalization_table(
                vocab_size=vocab_size,
                tokenizer_name=cfg.tokenizer_name,
            )
            # builder returns an int64 numpy array (torch-free); tolerate legacy tensors.
            if hasattr(table, "cpu"):
                table = table.cpu().numpy()
            return np.asarray(table, dtype=np.int64)
        except Exception as exc:
            logger.warning(
                "build_canonicalization_table failed (%s: %s); falling back.",
                type(exc).__name__,
                exc,
            )

    # 4. Identity fallback (never silent).
    msg = (
        f"[engram_cpu] WARNING: No valid {CANON_CACHE_VERSION} canonicalization table found "
        f"for vocab_size={vocab_size} (tokenizer={expected_tok!r}); falling back to "
        "identity canonicalization table (NFKC/case/whitespace folding disabled!). "
        "Pass --canon-table-path or --allow-tokenizer-build for production runs."
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    logger.warning("%s", msg)
    return make_identity_canon_table(vocab_size)


def _validate_and_normalize_sb_arrays(
    byte_ids: np.ndarray,
    byte_mask: Optional[np.ndarray],
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate/normalize Spelling Bee ``(byte_ids, byte_mask)`` matching ``model.py:4153-4173``."""
    raw = np.asarray(byte_ids)
    if raw.ndim != 2 or int(raw.shape[0]) != int(vocab_size) or int(raw.shape[1]) < 1:
        raise ValueError(
            f"Spelling Bee byte_ids shape {raw.shape} must be ({vocab_size}, n_bytes) with n_bytes >= 1"
        )
    if byte_mask is not None:
        m = np.asarray(byte_mask)
        if m.shape != raw.shape:
            raise ValueError(
                f"Spelling Bee byte_mask shape {m.shape} != byte_ids shape {raw.shape}"
            )
        mask_out = np.ascontiguousarray(m, dtype=np.bool_).copy()
    elif np.any(raw < 0):
        mask_out = np.ascontiguousarray((raw >= 0) & (raw < 256), dtype=np.bool_).copy()
    else:
        mask_out = np.ascontiguousarray(raw != 0, dtype=np.bool_).copy()
    ids_out = np.ascontiguousarray(np.clip(raw, 0, 255), dtype=np.uint8).copy()
    return ids_out, mask_out


def build_spelling_bee_utf8_table_from_tokenizer(
    tokenizer: Any,
    vocab_size: int,
    max_bytes: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy UTF-8 byte table builder matching ``model.py:_build_spelling_bee_utf8_table_from_tokenizer``."""
    n_tok = min(int(vocab_size), len(tokenizer))
    byte_ids = np.zeros((int(vocab_size), int(max_bytes)), dtype=np.uint8)
    byte_mask = np.zeros((int(vocab_size), int(max_bytes)), dtype=np.bool_)
    for tid in range(n_tok):
        try:
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            raw = piece.encode("utf-8", errors="ignore")[:max_bytes]
        except Exception:
            raw = b""
        if raw:
            n_b = len(raw)
            byte_ids[tid, :n_b] = np.frombuffer(raw, dtype=np.uint8)
            byte_mask[tid, :n_b] = True
    return byte_ids, byte_mask


def load_or_build_spelling_bee_table(
    cfg: "ModelConfig",
    table_path: Optional[str] = None,
    allow_tokenizer_build: bool = False,
    *,
    max_bytes: int = 16,
    tokenizer: Optional[Any] = None,
    cache_dir: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load or build the Spelling Bee UTF-8 ``(byte_ids [V, L] uint8, byte_mask [V, L] bool)`` table.

    Priority (mirrors ``load_or_build_canon_table`` and fails closed so ``use_spelling_bee=True``
    never runs silently dead on fresh TPU runs):
      1. Explicit ``table_path`` (``.npz`` with ``sb_byte_ids``/``byte_ids`` + optional mask,
         or ``.npy`` byte_ids). Missing file -> ``FileNotFoundError``; bad shape -> ``ValueError``.
      2. Explicit ``tokenizer`` object (pure-Python, zero torch import).
      3. Default cache dir (``.cache/sb_table_*.npz`` + companion ``.json`` matching
         ``vocab_size`` and ``tokenizer_name``).
      4. Build via ``tokenizer_utils.load_qwen_tokenizer(cfg.tokenizer_name)`` when
         ``allow_tokenizer_build=True`` (persisted to ``.cache/`` for future torch-free loads).
      5. Fail closed with ``ValueError`` if none of the above can populate a real table.
    """
    vocab_size = int(cfg.vocab_size)
    expected_tok = getattr(cfg, "tokenizer_name", None)

    # 1. Explicit path
    if table_path:
        p = Path(table_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit spelling_bee_table_path does not exist: {p}")
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as data:
                ids = data["sb_byte_ids"] if "sb_byte_ids" in data.files else data.get("byte_ids")
                if ids is None:
                    raise ValueError(
                        f"Spelling Bee .npz {p} missing 'sb_byte_ids'/'byte_ids' (keys={data.files})"
                    )
                mask = (
                    data["sb_byte_mask"]
                    if "sb_byte_mask" in data.files
                    else (data["byte_mask"] if "byte_mask" in data.files else None)
                )
                return _validate_and_normalize_sb_arrays(ids, mask, vocab_size)
        if p.suffix == ".npy":
            ids = np.load(p, allow_pickle=False)
            return _validate_and_normalize_sb_arrays(ids, None, vocab_size)
        raise ValueError(
            f"Unsupported Spelling Bee table format {p.suffix!r} for {p} (expected .npz or .npy)"
        )

    # 2. Caller-provided tokenizer object
    if tokenizer is not None:
        return build_spelling_bee_utf8_table_from_tokenizer(
            tokenizer, vocab_size, max_bytes=max_bytes
        )

    # 3. Default cache directory (torch-free .npz + .json)
    eff_cache_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else (Path(__file__).resolve().parent.parent / ".cache")
    )
    if eff_cache_dir.is_dir():
        for cand in sorted(eff_cache_dir.glob("sb_table_*.npz")):
            meta_p = cand.with_suffix(".json")
            if not meta_p.is_file():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if int(meta.get("vocab_size", -1)) != vocab_size:
                    continue
                if expected_tok and meta.get("tokenizer_name") != expected_tok:
                    continue
                with np.load(cand, allow_pickle=False) as data:
                    ids = data["sb_byte_ids"] if "sb_byte_ids" in data.files else data["byte_ids"]
                    mask = (
                        data["sb_byte_mask"]
                        if "sb_byte_mask" in data.files
                        else data["byte_mask"]
                    )
                    return _validate_and_normalize_sb_arrays(ids, mask, vocab_size)
            except Exception:
                continue

    # 4. Build via tokenizer if permitted
    if allow_tokenizer_build:
        try:
            import hashlib
            import sys

            repo_root = str(Path(__file__).resolve().parent.parent)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from tokenizer_utils import load_qwen_tokenizer

            tok = load_qwen_tokenizer(cfg.tokenizer_name)
            ids, mask = build_spelling_bee_utf8_table_from_tokenizer(
                tok, vocab_size, max_bytes=max_bytes
            )
            try:
                eff_cache_dir.mkdir(parents=True, exist_ok=True)
                key = hashlib.sha256(
                    f"sb_v1:{expected_tok}:{vocab_size}:{max_bytes}".encode("utf-8")
                ).hexdigest()[:12]
                npz_p = eff_cache_dir / f"sb_table_{key}.npz"
                meta_p = eff_cache_dir / f"sb_table_{key}.json"
                np.savez(npz_p, sb_byte_ids=ids, sb_byte_mask=mask)
                meta_p.write_text(
                    json.dumps(
                        {
                            "version": "sb_v1",
                            "tokenizer_name": expected_tok,
                            "vocab_size": vocab_size,
                            "max_bytes": int(max_bytes),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
            return ids, mask
        except Exception as exc:
            raise ValueError(
                f"use_spelling_bee=True failed to build UTF-8 byte table from tokenizer "
                f"{expected_tok!r}: {type(exc).__name__}: {exc}. Pass "
                "--spelling-bee-table-path <table.npz> to supply a prebuilt table."
            ) from exc

    # 5. Fail closed (never silently emit a dead zero residual)
    raise ValueError(
        f"use_spelling_bee=True requires a populated UTF-8 byte table for "
        f"vocab_size={vocab_size} (tokenizer={expected_tok!r}), but no table was "
        "restored from checkpoint or found in .cache/sb_table_*.npz. Pass "
        "--spelling-bee-table-path <table.npz> or --allow-tokenizer-build."
    )


class EngramCPUHasher:
    """Precomputes Engram hash indices, Count-Sketch signs, and 1-gram canonical IDs.

    Bit-for-bit match with PyTorch ``EngramTable`` / ``EngramTableV2`` forward pass
    (the index/sign computation portion, before the embedding lookup).

    All hash arithmetic uses ``np.uint64`` to replicate PyTorch's signed int64
    two's-complement wraparound multiplication without RuntimeWarning or UB.
    """

    def __init__(
        self,
        cfg: "ModelConfig",
        canon_table: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.eot_token_id = cfg.eot_token_id
        # Match config.ModelConfig.resolved_eot_token_ids(): explicit eot_token_ids=()
        # disables EOT masking and must NOT fall back to eot_token_id.
        if hasattr(cfg, "resolved_eot_token_ids"):
            _eot_ids = tuple(int(t) for t in cfg.resolved_eot_token_ids())
        else:
            _eot_ids_attr = getattr(cfg, "eot_token_ids", None)
            if _eot_ids_attr is not None:
                _eot_ids = tuple(int(t) for t in _eot_ids_attr)
            elif self.eot_token_id is not None:
                _eot_ids = (int(self.eot_token_id),)
            else:
                _eot_ids = ()
        self.eot_token_ids: tuple[int, ...] = _eot_ids
        self.engram_version = int(getattr(cfg, "engram_version", 2))
        self.use_splitmix64 = bool(cfg.engram_splitmix64)
        self.use_count_sketch = bool(cfg.engram_count_sketch)
        self.engram_1gram = bool(cfg.engram_1gram)

        self.primes_2gram = tuple(int(p) for p in cfg.engram_2gram_primes)
        self.primes_3gram = tuple(int(p) for p in cfg.engram_3gram_primes)
        self.all_primes = self.primes_2gram + self.primes_3gram
        self.n_heads_2gram = len(self.primes_2gram)
        self.n_heads_3gram = len(self.primes_3gram)
        self.n_heads = self.n_heads_2gram + self.n_heads_3gram
        self.total_rows = sum(self.all_primes)
        if self.total_rows >= (1 << 31):
            raise ValueError(
                f"Engram total_rows ({self.total_rows}) >= 2^31; "
                "indices would silently overflow int32."
            )

        # Canon table.
        if canon_table is None:
            canon_table = make_identity_canon_table(self.vocab_size)
        canon_table = np.asarray(canon_table, dtype=np.int64)
        if canon_table.shape != (self.vocab_size,):
            raise ValueError(
                f"canon_table shape {canon_table.shape} != ({self.vocab_size},)"
            )
        self.canon_table = canon_table

        # Precompute multiplier arrays matching the table __init__ exactly.
        # v1/v2 store them as uint64 (masked to 63 bits); v4 stores them as signed
        # int64 (same positive values, but products wrap in signed int64).
        m_c2 = [0] * self.n_heads_2gram + [
            _HASH_M1[(idx + 4) % len(_HASH_M1)] for idx in range(self.n_heads_3gram)
        ]
        m_c1 = [
            _HASH_M1[idx % len(_HASH_M1)] for idx in range(self.n_heads_2gram)
        ] + [
            _HASH_M2[(idx + 4) % len(_HASH_M2)] for idx in range(self.n_heads_3gram)
        ]
        m_c0 = [
            _HASH_M2[idx % len(_HASH_M2)] for idx in range(self.n_heads_2gram)
        ] + [
            _HASH_M3[idx % len(_HASH_M3)] for idx in range(self.n_heads_3gram)
        ]
        if self.engram_version == 4:
            self._m_c2 = np.array(m_c2, dtype=np.int64)
            self._m_c1 = np.array(m_c1, dtype=np.int64)
            self._m_c0 = np.array(m_c0, dtype=np.int64)
        else:
            self._m_c2 = np.array(m_c2, dtype=np.uint64)
            self._m_c1 = np.array(m_c1, dtype=np.uint64)
            self._m_c0 = np.array(m_c0, dtype=np.uint64)

        # Prime moduli and concatenated row offsets.
        offsets: list[int] = []
        running = 0
        for p in self.all_primes:
            offsets.append(running)
            running += p
        if self.engram_version == 4:
            self._primes = np.array(self.all_primes, dtype=np.int64)
            self._offsets = np.array(offsets, dtype=np.int64)
        else:
            self._primes = np.array(self.all_primes, dtype=np.uint64)
            self._offsets = np.array(offsets, dtype=np.uint64)

    def _canonicalize(self, input_ids: np.ndarray) -> np.ndarray:
        """Map token IDs to canonical IDs via the canon table. Returns int64 (B, T)."""
        return self.canon_table[input_ids]

    def hash_batch(
        self, input_ids: np.ndarray, chunk_rows: Optional[int] = None
    ) -> EngramBatch:
        """Compute Engram indices, signs, and 1-gram IDs for a batch.

        Args:
            input_ids: int array of shape ``(B, T)`` with values in
                ``[0, vocab_size)``.
            chunk_rows: optional row-chunk size. When set (e.g. 2), the (B, T)
                context arrays are built once and only the expensive
                ``(B, T, n_heads)`` uint64 hash core runs in row-chunks of that
                many rows, with per-chunk results concatenated. Every hash op is
                row-independent (causal shifts run along T within each row), so
                the output is BIT-EXACT vs ``chunk_rows=None`` while the hash
                intermediates stay in L2 cache (measured 1.5x-1.9x warm at B=8,
                T=2048, 8 heads on ct124; research anchor 1.87x-4.4x).

        Returns:
            ``EngramBatch`` with ``indices`` (B, T, n_heads) int32, ``signs``
            (B, T, n_heads) int8 or None, and ``c0`` (B, T) int32 or None.
        """
        input_ids = np.asarray(input_ids)
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got shape {input_ids.shape}")
        if chunk_rows is None or int(chunk_rows) <= 0:
            return self._hash_batch_impl(input_ids)
        chunk_rows = int(chunk_rows)
        B = input_ids.shape[0]
        if B <= chunk_rows:
            return self._hash_batch_impl(input_ids)
        # Build the cache-friendly (B, T) contexts ONCE, then chunk only the
        # (B, T, H) uint64 hash core so its intermediates stay in L2.
        c0, c1, c2 = self._build_contexts(input_ids)
        parts = [
            self._hash_core(c0[i : i + chunk_rows], c1[i : i + chunk_rows], c2[i : i + chunk_rows])
            for i in range(0, B, chunk_rows)
        ]
        indices = np.concatenate([p.indices for p in parts], axis=0)
        signs = (
            np.concatenate([p.signs for p in parts], axis=0)
            if parts[0].signs is not None
            else None
        )
        c0_out = (
            c0.astype(np.int32)
            if (self.engram_version != 4 and self.engram_1gram)
            else None
        )
        return EngramBatch(indices=indices, signs=signs, c0=c0_out)

    def _hash_batch_impl(self, input_ids: np.ndarray) -> EngramBatch:
        """Single-pass hash over the full (B, T) batch (see ``hash_batch``)."""
        input_ids = np.asarray(input_ids)
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got shape {input_ids.shape}")
        c0, c1, c2 = self._build_contexts(input_ids)
        return self._hash_core(c0, c1, c2)

    def _build_contexts(
        self, input_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build the (B, T) canonical 0/1/2-gram context arrays with EOT resets."""
        B, T = input_ids.shape

        # --- Canonicalize and build causal 2-gram/3-gram contexts ---
        c0 = self._canonicalize(input_ids)  # (B, T) int64

        # Strictly causal left-shifts with zero-padding (safe for T=1, T=2).
        c1 = np.zeros_like(c0)
        if T >= 2:
            c1[:, 1:] = c0[:, :-1]
        c2 = np.zeros_like(c0)
        if T >= 3:
            c2[:, 2:] = c0[:, :-2]

        # EOT document-boundary mask reset (matches engram.py / model.py exactly).
        if self.eot_token_ids:
            if len(self.eot_token_ids) == 1:
                is_eot = input_ids == self.eot_token_ids[0]  # (B, T) bool
            else:
                is_eot = np.isin(
                    input_ids, np.asarray(self.eot_token_ids, dtype=input_ids.dtype)
                )
            eot_m1 = np.zeros_like(is_eot)
            if T >= 2:
                eot_m1[:, 1:] = is_eot[:, :-1]
            eot_m2 = np.zeros_like(is_eot)
            if T >= 3:
                eot_m2[:, 2:] = is_eot[:, :-2]
            c1[eot_m1] = 0
            if self.engram_version == 4:
                c2[eot_m1 | eot_m2 | (c1 == 0)] = 0
            else:
                c2[eot_m1 | eot_m2] = 0

        return c0, c1, c2

    def _hash_core(
        self, c0: np.ndarray, c1: np.ndarray, c2: np.ndarray
    ) -> EngramBatch:
        """Run the (B, T, n_heads) hash core over precomputed context arrays.

        Works on any row count (full batch or a row-chunk); all ops are
        row-independent, so chunking over rows is bit-exact.
        """
        B, T = c0.shape

        # --- Multi-head hash ---
        if self.engram_version == 4:
            # EngramTableV4: signed int64 wraparound products + XOR (NO pos-mask),
            # then the signed-shift SplitMix64 finalizer (always applied in v4),
            # h_pos = h_mixed & 0x7FFF..., indices = h_pos % primes + offsets,
            # and independent post-SplitMix64 bit-62 Count-Sketch signs.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                h_raw = (
                    (c2[:, :, None] * self._m_c2[None, None, :])
                    ^ (c1[:, :, None] * self._m_c1[None, None, :])
                    ^ (c0[:, :, None] * self._m_c0[None, None, :])
                )
            h_mixed = _splitmix64_mix_int64_v4(h_raw)
            h_pos = h_mixed & _V4_POS_MASK
            indices = (
                np.mod(h_pos, self._primes[None, None, :]) + self._offsets[None, None, :]
            ).astype(np.int32)

            signs: Optional[np.ndarray] = None
            if self.use_count_sketch:
                h_sign = _splitmix64_mix_int64_v4(h_mixed ^ _V4_SIGN_XOR)
                top_bit = ((h_sign >> 62) & 1).astype(np.int8)
                signs = (np.int8(1) - np.int8(2) * top_bit).astype(np.int8)

            # v4 gathers the RAW unigram table from input_ids directly (handled in
            # the model), so no canonical 1-gram ids are emitted.
            return EngramBatch(indices=indices, signs=signs, c0=None)

        # --- Multi-head hash: uint64 wraparound arithmetic (bit-identical to int64) ---
        c0_u64 = c0.astype(np.uint64)
        c1_u64 = c1.astype(np.uint64)
        c2_u64 = c2.astype(np.uint64)

        h = (
            (c2_u64[:, :, None] * self._m_c2[None, None, :])
            ^ (c1_u64[:, :, None] * self._m_c1[None, None, :])
            ^ (c0_u64[:, :, None] * self._m_c0[None, None, :])
        ) & _U64_POS_MASK  # (B, T, n_heads) uint64, values in [0, 2^63-1]

        # --- SplitMix64 finalizer (model.py _engram_table_forward_with_cache) ---
        if self.use_splitmix64:
            h = (h ^ (h >> np.uint64(30))) & _U64_POS_MASK
            h = (h * _U64_SPLITMIX_C1) & _U64_POS_MASK
            h = (h ^ (h >> np.uint64(27))) & _U64_POS_MASK
            h = (h * _U64_SPLITMIX_C2) & _U64_POS_MASK
            h = (h ^ (h >> np.uint64(31))) & _U64_POS_MASK

        # --- Table indices: h % primes + offsets ---
        # h is uint64 in [0, 2^63-1]; primes are small positive uint64.
        # uint64 modulo matches torch.remainder(h, primes) for non-negative h.
        indices = ((h % self._primes[None, None, :]) + self._offsets[None, None, :]).astype(np.int32)

        # --- Count-Sketch signs: 1 - 2 * ((h >> 61) & 1) ---
        signs: Optional[np.ndarray] = None
        if self.use_count_sketch:
            top_bit = ((h >> np.uint64(61)) & np.uint64(1)).astype(np.int8)
            signs = (np.int8(1) - np.int8(2) * top_bit).astype(np.int8)

        # --- 1-gram canonical IDs (NOT EOT-masked, matches c0_cur in model.py) ---
        c0_out: Optional[np.ndarray] = None
        if self.engram_1gram:
            c0_out = c0.astype(np.int32)

        return EngramBatch(indices=indices, signs=signs, c0=c0_out)

    def __call__(self, input_ids: np.ndarray) -> EngramBatch:
        return self.hash_batch(input_ids)


def compute_engram_inputs(
    input_ids: np.ndarray,
    cfg: "ModelConfig",
    canon_table: Optional[np.ndarray] = None,
) -> EngramBatch:
    """Convenience function: one-shot Engram input precomputation for a batch."""
    hasher = EngramCPUHasher(cfg, canon_table=canon_table)
    return hasher.hash_batch(input_ids)


# ---------------------------------------------------------------------------
# ModelConfig import (repo root on sys.path)
# ---------------------------------------------------------------------------


def _import_model_config():
    """Import ModelConfig from the repo root, adding it to sys.path if needed."""
    import sys

    try:
        from config import ModelConfig

        return ModelConfig
    except ImportError:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from config import ModelConfig

        return ModelConfig


ModelConfig = _import_model_config()
