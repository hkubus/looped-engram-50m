"""DeepSeek-style Engram conditional memory module.

Key properties:
  - Tokenizer canonicalization (NFKC + lowercase + strip) via precomputed buffer.
  - Strictly causal 2-gram (t-1, t) and 3-gram (t-2, t-1, t) multi-head hashed lookups
    with zero-padding at sequence start and distinct prime table sizes.
  - O(1) per-token lookup performed once per sequence; resulting embedding tensor can
    be fused at multiple sites (post-Prelude and optionally inside Core) via lightweight
    context-gated fusion modules.
  - Context-gated fusion: linear K/V projections to dim, RMSNorm on h and k, scalar gate
    sigmoid(dot(norm(h), norm(k)) / sqrt(dim)), gated value passed through strictly
    causal depthwise Conv1D (kernel_size=4, left-padded only) + SiLU + residual add.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DEFAULT_ENGRAM_2GRAM_PRIMES, DEFAULT_ENGRAM_3GRAM_PRIMES, QWEN_VOCAB_SIZE
from fused_ops import (
    fused_add_rms_norm,
    fused_engram_v4_canon_hash_gather,
    fused_engram_v4_hash_gather,
    fused_olt_add_rms_norm,
    fused_ple_residual,
    fused_post_norm_add_rms_norm,
    fused_post_norm_olt_add_rms_norm,
    fused_rms_norm,
    ple_residual_ref,
)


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


def _normalize_eot_ids(
    eot_token_id: Optional[int | Sequence[int]] = None,
    eot_token_ids: Optional[Sequence[int]] = None,
) -> tuple[int, ...]:
    """Normalize single or multi-token EOT specification into a deduplicated int tuple."""
    out: list[int] = []
    if eot_token_ids is not None:
        for tid in eot_token_ids:
            tid_i = int(tid)
            if tid_i not in out:
                out.append(tid_i)
        return tuple(out)
    if eot_token_id is not None:
        if isinstance(eot_token_id, (tuple, list, set)):
            for tid in eot_token_id:
                tid_i = int(tid)
                if tid_i not in out:
                    out.append(tid_i)
        else:
            out.append(int(eot_token_id))
    return tuple(out)


def _compute_eot_mask(
    input_ids: torch.Tensor, eot_ids: tuple[int, ...]
) -> Optional[torch.Tensor]:
    """Return boolean `[B, T]` mask matching any token ID in `eot_ids`, or None if empty."""
    if not eot_ids:
        return None
    mask = input_ids.eq(eot_ids[0])
    for tid in eot_ids[1:]:
        mask = mask | input_ids.eq(tid)
    return mask


class _EngramRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, use_fused_ops: bool = False) -> None:
        super().__init__()
        self.eps = float(eps)
        self.use_fused_ops = bool(use_fused_ops)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_ops:
            return fused_rms_norm(x, self.weight, self.eps)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return F.rms_norm(x, (w.shape[0],), w, self.eps)


class EngramTable(nn.Module):
    """Multi-head hashed 2-gram and 3-gram conditional memory lookup tables.

    All lookups are strictly causal: position t only depends on canonical tokens
    at (t-1, t) for 2-grams and (t-2, t-1, t) for 3-grams, with zero-padding at t < 0.

    All 2-gram and 3-gram heads are stored in a single contiguous concatenated table
    (`self.table`) with precomputed row offsets so all heads are gathered in ONE
    vectorized `F.embedding` call (and updated as one tensor in AdamW), while keeping
    seamless `_load_from_state_dict` compatibility with legacy 8-table checkpoints.
    """

    def __init__(
        self,
        vocab_size: int = QWEN_VOCAB_SIZE,
        d_head: int = 16,
        primes_2gram: Sequence[int] = DEFAULT_ENGRAM_2GRAM_PRIMES,
        primes_3gram: Sequence[int] = DEFAULT_ENGRAM_3GRAM_PRIMES,
        dropout: float = 0.1,
        canon_table: Optional[torch.Tensor] = None,
        init_std: float = 0.02,
        eot_token_id: Optional[int] = None,
        eot_token_ids: Optional[Sequence[int]] = None,
        use_count_sketch: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_head = d_head
        self.eot_token_ids = _normalize_eot_ids(eot_token_id, eot_token_ids)
        self.eot_token_id = self.eot_token_ids[0] if self.eot_token_ids else None
        self.use_count_sketch = bool(use_count_sketch)
        self.primes_2gram = tuple(int(p) for p in primes_2gram)
        self.primes_3gram = tuple(int(p) for p in primes_3gram)
        self.all_primes = self.primes_2gram + self.primes_3gram
        self.n_heads_2gram = len(self.primes_2gram)
        self.n_heads_3gram = len(self.primes_3gram)
        self.n_heads = self.n_heads_2gram + self.n_heads_3gram
        self.engram_dim = self.n_heads * d_head
        self.total_rows = sum(self.all_primes)

        if canon_table is None:
            # Identity fallback shifted by +1 so 0 remains reserved for start-of-sequence pad.
            canon_table = torch.arange(1, vocab_size + 1, dtype=torch.int64)
        else:
            if canon_table.shape != (vocab_size,):
                raise ValueError(
                    f"canon_table shape {tuple(canon_table.shape)} != ({vocab_size},)"
                )
            # Accept numpy arrays too (tokenizer_utils now builds tables torch-free).
            canon_table = torch.as_tensor(canon_table).to(dtype=torch.int64).clone()
        self.register_buffer("canon_table", canon_table, persistent=True)

        # Precomputed vectorized hashing multipliers, prime moduli, and concatenated row offsets.
        # For 2-gram heads: (c1 * M1[i]) ^ (c0 * M2[i])  (m_c2 = 0 -> 0 ^ ... is exact identity).
        # For 3-gram heads: (c2 * M1[j+4]) ^ (c1 * M2[j+4]) ^ (c0 * M3[j]).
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
        offsets: list[int] = []
        running = 0
        for p in self.all_primes:
            offsets.append(running)
            running += p

        self.register_buffer(
            "_hash_m_c2", torch.tensor(m_c2, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_hash_m_c1", torch.tensor(m_c1, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_hash_m_c0", torch.tensor(m_c0, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_table_primes", torch.tensor(self.all_primes, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_table_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False
        )

        self.table = nn.Embedding(self.total_rows, d_head)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.table.weight, mean=0.0, std=init_std)
        # Explicit Forking (arXiv:2610.00394) replay guard decoupled from `self.training`.
        self._freq_mask_active: bool = False
        self._freq_mask_tau: int = 8

    def set_freq_mask_active(self, active: bool, tau: int = 8) -> None:
        """Toggle Forking replay masking (decoupled from `self.training` for PPO/SFT parity)."""
        self._freq_mask_active = bool(active)
        self._freq_mask_tau = max(1, int(tau))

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
        # Seamlessly load legacy 8-table (tables_2gram.*, tables_3gram.*) checkpoints.
        # PyTorch's load_state_dict() shallow-copies state_dict before descending so
        # _load_from_state_dict can rewrite keys in-place for child modules.
        fused_k = prefix + "table.weight"
        if fused_k not in state_dict:
            legacy_keys = [
                f"{prefix}tables_2gram.{i}.weight" for i in range(self.n_heads_2gram)
            ] + [
                f"{prefix}tables_3gram.{j}.weight" for j in range(self.n_heads_3gram)
            ]
            if legacy_keys and all(k in state_dict for k in legacy_keys):
                parts = [state_dict[k] for k in legacy_keys]
                if (
                    all(t.ndim == 2 and t.shape[1] == self.d_head for t in parts)
                    and sum(t.shape[0] for t in parts) == self.total_rows
                ):
                    state_dict[fused_k] = torch.cat([state_dict.pop(k) for k in legacy_keys], dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _canonicalize(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.canon_table[input_ids]

    def forward(
        self,
        input_ids: torch.Tensor,
        eot_token_id: Optional[int | Sequence[int]] = None,
        eot_token_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Compute O(1)-per-token Engram embeddings for a batch of token IDs.

        Args:
            input_ids: LongTensor of shape (B, T)
            eot_token_id: Optional document-boundary token ID (or sequence of IDs).
            eot_token_ids: Optional sequence of document-boundary token IDs (e.g.
                `(248044, 248046)`). Resets `c1` and `c2` across any boundary token.

        Returns:
            Tensor of shape (B, T, engram_dim)
        """
        c0 = self._canonicalize(input_ids)  # (B, T), int64
        B, T = c0.shape
        # Strictly causal left-shifts with zero-padding at sequence start (safe for T=1, 2).
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]  # c[t-1]
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]  # c[t-2]

        # EOT document-boundary hash mask reset (single or dual-set, backward-compatible when empty).
        if eot_token_ids is not None or eot_token_id is not None:
            eot_ids = _normalize_eot_ids(eot_token_id, eot_token_ids)
        else:
            eot_ids = self.eot_token_ids
        is_eot = _compute_eot_mask(input_ids, eot_ids)
        if is_eot is not None:
            eot_m1 = F.pad(is_eot[:, :-1], (1, 0), value=False)[:, :T]
            eot_m2 = F.pad(is_eot[:, :-2], (2, 0), value=False)[:, :T]
            c1 = c1.masked_fill(eot_m1, 0)
            c2 = c2.masked_fill(eot_m1 | eot_m2, 0)

        # Single vectorized multi-head hash + concatenated table offset gather (0 graph breaks).
        h = (
            (c2.unsqueeze(-1) * self._hash_m_c2)
            ^ (c1.unsqueeze(-1) * self._hash_m_c1)
            ^ (c0.unsqueeze(-1) * self._hash_m_c0)
        ) & _INT64_POS_MASK
        indices = torch.remainder(h, self._table_primes) + self._table_offsets
        if self.total_rows < (1 << 31):
            indices = indices.to(dtype=torch.int32)
        gathered = F.embedding(indices, self.table.weight)
        if self.use_count_sketch:
            # Count-Sketch +/-1 sign flip from top hash bit for zero-mean collision noise.
            signs = (1 - 2 * ((h >> 61) & 1)).to(dtype=gathered.dtype).unsqueeze(-1)
            gathered = gathered * signs
        engram = gathered.reshape(B, T, self.engram_dim)
        return self.dropout(engram)


class EngramGate(nn.Module):
    """Context-gated Engram fusion with strictly causal depthwise Conv1D.

    Given hidden state h (B, T, dim) and pre-looked-up engram e (B, T, engram_dim):
      k = W_k(e), v = W_v(e)
      alpha = sigmoid(dot(RMSNorm(h), RMSNorm(k)) / sqrt(dim))
      gv = alpha * v
      out = SiLU(CausalDepthwiseConv1D(gv, kernel_size=4))
      return h + out
    """

    def __init__(
        self,
        engram_dim: int,
        dim: int,
        conv_kernel: int = 4,
        norm_eps: float = 1e-6,
        init_std: float = 0.02,
        use_fused_ops: bool = True,
    ) -> None:
        super().__init__()
        self.engram_dim = engram_dim
        self.dim = dim
        self.conv_kernel = conv_kernel
        self.scale = 1.0 / math.sqrt(dim)
        self.use_fused_ops = bool(use_fused_ops)

        self.k_proj = nn.Linear(engram_dim, dim, bias=False)
        self.v_proj = nn.Linear(engram_dim, dim, bias=False)
        self.h_norm = _EngramRMSNorm(dim, eps=norm_eps, use_fused_ops=self.use_fused_ops)
        self.k_norm = _EngramRMSNorm(dim, eps=norm_eps, use_fused_ops=self.use_fused_ops)
        self.dw_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=conv_kernel,
            groups=dim,
            padding=0,  # manual left-padding ONLY for strict causality
            bias=True,
        )

        nn.init.normal_(self.k_proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.v_proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.dw_conv.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.dw_conv.bias)

    def precompute_kv(
        self, engram: torch.Tensor, dtype: Optional[torch.dtype] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project and normalize Engram K and project V once (reusable across loop iterations)."""
        e = engram if (dtype is None or engram.dtype == dtype) else engram.to(dtype=dtype)
        k = self.k_proj(e)
        v = self.v_proj(e)
        k_n = self.k_norm(k)
        return k_n, v

    def forward_with_kv_residual(
        self,
        delta: torch.Tensor,
        residual: Optional[torch.Tensor],
        k_n: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Engram gate fusing optional pending `(delta, residual)` into `h_norm`.

        Returns `(conv_out, h)` so the caller can pass `(conv_out, h)` directly into the
        next block's fused residual-add + RMSNorm without an intermediate HBM add.
        """
        if residual is not None:
            if self.use_fused_ops:
                q_n, h = fused_add_rms_norm(delta, residual, self.h_norm.weight, self.h_norm.eps)
            else:
                h = delta + residual
                q_n = self.h_norm(h)
        else:
            h = delta
            q_n = self.h_norm(h)

        k_n_h = k_n if k_n.dtype == q_n.dtype else k_n.to(dtype=q_n.dtype)
        v_h = v if v.dtype == q_n.dtype else v.to(dtype=q_n.dtype)
        gate_logits = (q_n * k_n_h).sum(dim=-1, keepdim=True) * self.scale
        alpha = torch.sigmoid(gate_logits)  # (B, T, 1)

        gv = alpha * v_h  # (B, T, dim)
        T = gv.shape[1]
        # Strictly causal depthwise Conv1D using implicit padding + [:T] slice
        # (identically left-padded by conv_kernel-1 with zero extra F.pad HBM copy).
        gv_t = gv.transpose(1, 2)  # (B, dim, T)
        if self.conv_kernel > 1:
            conv_out = F.conv1d(
                gv_t,
                self.dw_conv.weight,
                self.dw_conv.bias,
                padding=self.conv_kernel - 1,
                groups=self.dim,
            )[..., :T]
        else:
            conv_out = self.dw_conv(gv_t)
        conv_out = F.silu(conv_out).transpose(1, 2)  # (B, T, dim)
        return conv_out, h

    def forward_with_kv(
        self, h: torch.Tensor, k_n: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        conv_out, h_out = self.forward_with_kv_residual(h, None, k_n, v)
        return h_out + conv_out

    def forward(self, h: torch.Tensor, engram: torch.Tensor) -> torch.Tensor:
        k_n, v = self.precompute_kv(engram, dtype=h.dtype)
        return self.forward_with_kv(h, k_n, v)


def _splitmix64_mix_int64(x: torch.Tensor) -> torch.Tensor:
    """Vectorized SplitMix64-style 64-bit avalanche finalizer on signed int64 tensors."""
    # Exact bitwise unsigned-equivalent wrapping arithmetic in int64.
    z = (x ^ (x >> 30)) * (-4658895280553007687)  # 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * (-7723592293110705685)  # 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return z


class EngramTableV4(nn.Module):
    """Engram v4 dual-split lookup table (arXiv:2612.13575, 2610.00394).

    Separates:
      1. `engram_uni`: exact RAW uncanonicalized token IDs [vocab_size, d_uni]
         (immune to Forking masking; preserves exact punctuation/case/code tokens).
      2. `engram_hash`: canonicalized causal 2-gram + 3-gram hashed heads with
         post-SplitMix64 independent bit-62 Count-Sketch +/-1 signs, EOT reset,
         and explicit `_freq_mask_active` Forking replay guard.
    """

    def __init__(
        self,
        vocab_size: int = QWEN_VOCAB_SIZE,
        d_uni: int = 16,
        d_head: int = 16,
        primes_2gram: Sequence[int] = DEFAULT_ENGRAM_2GRAM_PRIMES,
        primes_3gram: Sequence[int] = DEFAULT_ENGRAM_3GRAM_PRIMES,
        dropout: float = 0.0,
        canon_table: Optional[torch.Tensor] = None,
        init_std: float = 0.02,
        eot_token_id: Optional[int] = None,
        eot_token_ids: Optional[Sequence[int]] = None,
        use_count_sketch: bool = True,
        freq_mask_tau: int = 8,
        use_fused_ops: bool = True,
        ema_zero_mean: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_uni = int(d_uni)
        self.d_head = int(d_head)
        self.eot_token_ids = _normalize_eot_ids(eot_token_id, eot_token_ids)
        self.eot_token_id = self.eot_token_ids[0] if self.eot_token_ids else None
        self.use_count_sketch = bool(use_count_sketch)
        self.use_fused_ops = bool(use_fused_ops)
        self.ema_zero_mean = bool(ema_zero_mean)
        self.primes_2gram = tuple(int(p) for p in primes_2gram)
        self.primes_3gram = tuple(int(p) for p in primes_3gram)
        self.all_primes = self.primes_2gram + self.primes_3gram
        self.n_heads_2gram = len(self.primes_2gram)
        self.n_heads_3gram = len(self.primes_3gram)
        self.n_heads = self.n_heads_2gram + self.n_heads_3gram
        self.hash_dim = self.n_heads * self.d_head
        self.engram_dim = self.d_uni + self.hash_dim
        self.total_hash_rows = sum(self.all_primes)
        self.total_rows = self.vocab_size + self.total_hash_rows

        if canon_table is None:
            canon_table = torch.arange(1, self.vocab_size + 1, dtype=torch.int64)
        else:
            if canon_table.shape != (self.vocab_size,):
                raise ValueError(
                    f"canon_table shape {tuple(canon_table.shape)} != ({self.vocab_size},)"
                )
            canon_table = torch.as_tensor(canon_table).to(dtype=torch.int64).clone()
        self.register_buffer("canon_table", canon_table, persistent=True)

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
        offsets: list[int] = []
        running = 0
        for p in self.all_primes:
            offsets.append(running)
            running += p

        self.register_buffer("_hash_m_c2", torch.tensor(m_c2, dtype=torch.int64), persistent=False)
        self.register_buffer("_hash_m_c1", torch.tensor(m_c1, dtype=torch.int64), persistent=False)
        self.register_buffer("_hash_m_c0", torch.tensor(m_c0, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "_table_primes", torch.tensor(self.all_primes, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_table_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False
        )

        self.engram_uni = nn.Embedding(self.vocab_size, self.d_uni)
        self.engram_hash = nn.Embedding(self.total_hash_rows, self.d_head)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.engram_uni.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.engram_hash.weight, mean=0.0, std=init_std)

        # Explicit Forking (arXiv:2610.00394) replay mask decoupled from `self.training`.
        self._freq_mask_active: bool = False
        self._freq_mask_tau: int = max(1, int(freq_mask_tau))
        self.register_buffer("_corpus_bucket_freq", None, persistent=False)

        # Explicit gate for in-place EMA zero-mean updates (can be frozen in GRPO/SFT/KD).
        self._ema_update_active: bool = True

        # Optional detached running-EMA zero-mean normalization (arXiv:2612.42002).
        # Registered ONLY when ema_zero_mean=True to preserve exact v4 state_dict keys.
        if self.ema_zero_mean:
            self.register_buffer("ema_mean_uni", torch.zeros(self.d_uni, dtype=torch.float32))
            self.register_buffer("ema_mean_hash", torch.zeros(self.hash_dim, dtype=torch.float32))
            self.register_buffer("ema_steps", torch.zeros((), dtype=torch.float32))

    def set_ema_update_active(self, active: bool) -> None:
        """Toggle in-place running-EMA zero-mean updates (disable in GRPO/SFT/KD or frozen passes)."""
        self._ema_update_active = bool(active)

    def set_freq_mask_active(self, active: bool, tau: Optional[int] = None) -> None:
        self._freq_mask_active = bool(active)
        if tau is not None:
            self._freq_mask_tau = max(1, int(tau))

    def set_corpus_freq_table(self, bucket_freq: Optional[torch.Tensor]) -> None:
        """Register corpus-frequency count table (`shape=(total_hash_rows,)`) for exact Forking polarity.

        When loaded, `set_freq_mask_active(True, tau)` masks rare/singleton corpus buckets
        (`F_corpus <= tau`) per arXiv:2610.00394 §3.2 instead of within-sequence repeats.
        """
        if bucket_freq is None:
            self.register_buffer("_corpus_bucket_freq", None, persistent=False)
            return
        if bucket_freq.ndim != 1 or bucket_freq.shape[0] != self.total_hash_rows:
            raise ValueError(
                f"bucket_freq shape {tuple(bucket_freq.shape)} != ({self.total_hash_rows},)"
            )
        target_device = self.engram_hash.weight.device
        buf = bucket_freq.detach()
        if buf.device != target_device:
            buf = buf.to(device=target_device)
        self.register_buffer("_corpus_bucket_freq", buf, persistent=False)

    def _apply_ema_zero_mean(
        self,
        raw_uni: torch.Tensor,
        hash_vec: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Subtract detached running EMA means and conditionally update EMA buffers."""
        mu_u = self.ema_mean_uni.detach().to(dtype=raw_uni.dtype)
        mu_h = self.ema_mean_hash.detach().to(dtype=hash_vec.dtype)
        raw_uni_in = raw_uni
        hash_vec_in = hash_vec
        raw_uni = raw_uni - mu_u
        hash_vec = hash_vec - mu_h
        if (
            self.training
            and self._ema_update_active
            and self.engram_hash.weight.requires_grad
        ):
            with torch.no_grad():
                if valid_mask is not None:
                    vm_f = valid_mask.to(
                        device=raw_uni_in.device, dtype=torch.float32
                    ).unsqueeze(-1)
                    denom = vm_f.sum()
                    has_valid = denom.gt(0.0)
                    denom_safe = denom.clamp(min=1.0)
                    b_mean_u = (raw_uni_in.detach().float() * vm_f).sum(dim=(0, 1)) / denom_safe
                    b_mean_h = (hash_vec_in.detach().float() * vm_f).sum(dim=(0, 1)) / denom_safe
                    step_inc = has_valid.to(dtype=self.ema_steps.dtype)
                    new_steps = self.ema_steps + step_inc
                    self.ema_steps.copy_(new_steps)
                    rho = torch.where(
                        has_valid,
                        torch.clamp(1.0 / new_steps.clamp(min=1.0), min=0.01),
                        torch.zeros_like(new_steps),
                    )
                    self.ema_mean_uni.lerp_(b_mean_u, rho)
                    self.ema_mean_hash.lerp_(b_mean_h, rho)
                else:
                    self.ema_steps.add_(1.0)
                    rho = torch.clamp(1.0 / self.ema_steps, min=0.01)
                    b_mean_u = raw_uni_in.detach().float().mean(dim=(0, 1))
                    b_mean_h = hash_vec_in.detach().float().mean(dim=(0, 1))
                    self.ema_mean_uni.lerp_(b_mean_u, rho)
                    self.ema_mean_hash.lerp_(b_mean_h, rho)
        return raw_uni, hash_vec

    def forward(
        self,
        input_ids: torch.Tensor,
        eot_token_id: Optional[int | Sequence[int]] = None,
        prev_canon: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eot_token_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        raw_uni = F.embedding(input_ids, self.engram_uni.weight)  # (B, T, d_uni)
        B, T = input_ids.shape
        if eot_token_ids is not None or eot_token_id is not None:
            eot_ids = _normalize_eot_ids(eot_token_id, eot_token_ids)
        else:
            eot_ids = self.eot_token_ids

        # Fast path: fuse canon gather + causal shifts + valid_mask + EOT reset +
        # SplitMix64 hash + Count-Sketch sign into ONE Triton custom_op, keeping
        # F.embedding separate so gradients and sparse AdamW remain exact.
        freq_mask_run = self._freq_mask_active and (
            self._corpus_bucket_freq is not None or T > 1 or self._freq_mask_tau <= 1
        )
        if (not freq_mask_run) and self.use_fused_ops:
            hash_vec = fused_engram_v4_canon_hash_gather(
                input_ids,
                self.canon_table,
                self._hash_m_c0,
                self._hash_m_c1,
                self._hash_m_c2,
                self._table_primes,
                self._table_offsets,
                self.engram_hash.weight,
                self.use_count_sketch,
                self.n_heads,
                self.d_head,
                prev_canon=prev_canon,
                valid_mask=valid_mask,
                eot_token_ids=eot_ids if eot_ids else None,
            )
            if self.ema_zero_mean:
                raw_uni, hash_vec = self._apply_ema_zero_mean(raw_uni, hash_vec, valid_mask)
            return torch.cat([raw_uni, self.dropout(hash_vec)], dim=-1)

        c0 = self.canon_table[input_ids]
        vm: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=c0.device, dtype=torch.bool)
            c0 = c0.masked_fill(~vm, 0)

        if prev_canon is not None and prev_canon.shape[1] > 0:
            if prev_canon.shape[1] < 2:
                prev_2 = F.pad(prev_canon, (2 - prev_canon.shape[1], 0), value=0)
            else:
                prev_2 = prev_canon[:, -2:]
            c_ext = torch.cat([prev_2, c0], dim=1)
            c1 = c_ext[:, 1 : 1 + T]
            c2 = c_ext[:, 0:T]
        else:
            c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
            c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]

        is_eot = _compute_eot_mask(input_ids, eot_ids)
        if is_eot is not None:
            if vm is not None:
                is_eot = is_eot & vm
            eot_m1 = F.pad(is_eot[:, :-1], (1, 0), value=False)[:, :T]
            eot_m2 = F.pad(is_eot[:, :-2], (2, 0), value=False)[:, :T]
            c1 = c1.masked_fill(eot_m1, 0)
            c2 = c2.masked_fill(eot_m1 | eot_m2 | c1.eq(0), 0)
        else:
            c2 = c2.masked_fill(c1.eq(0), 0)

        if freq_mask_run:
            h_raw = (
                (c2.unsqueeze(-1) * self._hash_m_c2)
                ^ (c1.unsqueeze(-1) * self._hash_m_c1)
                ^ (c0.unsqueeze(-1) * self._hash_m_c0)
            )
            # SplitMix64 mixing for uniform modulo buckets AND independent bit-62 sign bit.
            h_mixed = _splitmix64_mix_int64(h_raw)
            h_pos = h_mixed & _INT64_POS_MASK
            indices = torch.remainder(h_pos, self._table_primes) + self._table_offsets
            if self.total_hash_rows < (1 << 31):
                indices_i32 = indices.to(dtype=torch.int32)
            else:
                indices_i32 = indices
            gathered = F.embedding(indices_i32, self.engram_hash.weight)
            if self.use_count_sketch:
                # Independent post-SplitMix64 sign bit (bit 62, uncorrelated with prime modulo).
                h_sign = _splitmix64_mix_int64(h_mixed ^ 0x517CC1B727220A95)
                signs = (1 - 2 * ((h_sign >> 62) & 1)).to(dtype=gathered.dtype).unsqueeze(-1)
                gathered = gathered * signs

            # Strictly causal, compile-safe Forking mask on `engram_hash` ONLY
            # (keeps raw unigrams intact, zero future leakage, deterministic without RNG noise).
            tau = self._freq_mask_tau
            if self._corpus_bucket_freq is not None:
                # Exact arXiv:2610.00394 §3.2 polarity: mask rare/singleton corpus buckets (F_corpus <= tau).
                freq_tbl = self._corpus_bucket_freq
                if freq_tbl.device != indices_i32.device:
                    freq_tbl = freq_tbl.to(device=indices_i32.device)
                keep = (freq_tbl[indices_i32.to(dtype=torch.long)] > tau).to(dtype=gathered.dtype)
                gathered = gathered * keep.unsqueeze(-1)
            elif tau <= 1:
                gathered = torch.zeros_like(gathered)
            else:
                idx_for_count = indices.to(dtype=torch.int64)
                if vm is not None:
                    # Distinct negative sentinels for padded positions prevent collisions with
                    # real bucket indices or with other padded positions.
                    t_neg = -torch.arange(
                        1, T + 1, device=indices.device, dtype=torch.int64
                    ).view(1, T, 1)
                    idx_for_count = torch.where(vm.unsqueeze(-1), idx_for_count, t_neg)
                order = torch.argsort(idx_for_count, dim=1, stable=True)
                sorted_idx = torch.gather(idx_for_count, dim=1, index=order)
                is_new = torch.ones((B, T, self.n_heads), dtype=torch.bool, device=indices.device)
                is_new[:, 1:, :] = sorted_idx[:, 1:, :] != sorted_idx[:, :-1, :]
                pos = (
                    torch.arange(T, device=indices.device, dtype=torch.int64)
                    .view(1, T, 1)
                    .expand(B, T, self.n_heads)
                )
                run_start = torch.cummax(
                    torch.where(is_new, pos, torch.zeros_like(pos)), dim=1
                ).values
                sorted_counts = pos - run_start + 1
                prefix_counts = torch.empty_like(sorted_counts).scatter_(1, order, sorted_counts)
                keep = (prefix_counts < tau).to(dtype=gathered.dtype)
                gathered = gathered * keep.unsqueeze(-1)
            hash_vec = gathered.reshape(B, T, self.hash_dim)
        elif self.use_fused_ops:
            # P0-3: fused_engram_v4_hash_gather is now gradient-correct (hash via
            # custom_op + differentiable F.embedding gather), safe for training.
            hash_vec = fused_engram_v4_hash_gather(
                c0,
                c1,
                c2,
                self._hash_m_c0,
                self._hash_m_c1,
                self._hash_m_c2,
                self._table_primes,
                self._table_offsets,
                self.engram_hash.weight,
                self.use_count_sketch,
                self.n_heads,
                self.d_head,
            )
        else:
            # Eager fallback when --no-fused-ops: bit-exact same math via the
            # reference hash + F.embedding (fully differentiable).
            from fused_ops import engram_v4_hash_indices_ref

            indices, signs = engram_v4_hash_indices_ref(
                c0, c1, c2,
                self._hash_m_c0, self._hash_m_c1, self._hash_m_c2,
                self._table_primes, self._table_offsets,
                self.use_count_sketch,
            )
            gathered = F.embedding(indices.reshape(-1), self.engram_hash.weight)
            if signs is not None:
                gathered = gathered * signs.reshape(-1, 1).to(dtype=gathered.dtype)
            hash_vec = gathered.view(B, T, self.hash_dim)

        # Detached running-EMA zero-mean (arXiv:2612.42002): subtract sg(mu) BEFORE
        # post-forward EMA update so eval/RL old_logp == new_logp is batch-invariant.
        if self.ema_zero_mean:
            raw_uni, hash_vec = self._apply_ema_zero_mean(raw_uni, hash_vec, valid_mask)

        # B5 fix: apply dropout to hash_vec ONLY so dense raw_uni unigrams stay 100% immune.
        return torch.cat([raw_uni, self.dropout(hash_vec)], dim=-1)


class EngramPLESite(nn.Module):
    """Engram v4/v5 multi-site vector-gated injection (arXiv:2612.13575, ZERO dw_conv).

    Two modes:
      - `pre_proj=False` (v4): g = sigmoid(W_g(RMSNorm(h))), v = W_o(e), out = gamma(r) * (g * v)
      - `pre_proj=True` (v5 NVIDIA Eq. 6 pre-projection):
          g = GELU(W_g(RMSNorm(h)))  in R^{engram_dim}
          out = gamma(r) * RMSNorm(W_o(g * (e / sqrt(engram_dim))))
        Cuts dense site params -64% to -72% and eliminates [B, T, dim] `v_pre` activation buffer.
    """

    def __init__(
        self,
        engram_dim: int,
        dim: int,
        norm_eps: float = 1e-6,
        init_std: float = 0.02,
        loop_depth_decay: float = 0.35,
        use_fused_ops: bool = True,
        save_gate: bool = False,
        save_gate_fp16: bool = False,
        pre_proj: bool = False,
    ) -> None:
        super().__init__()
        self.engram_dim = int(engram_dim)
        self.dim = int(dim)
        self.loop_depth_decay = float(loop_depth_decay)
        self.use_fused_ops = bool(use_fused_ops)
        self.save_gate = bool(save_gate)
        self.save_gate_fp16 = bool(save_gate_fp16)
        self.pre_proj = bool(pre_proj)
        self.inv_sqrt_e = 1.0 / math.sqrt(max(1, self.engram_dim))

        self.h_norm = _EngramRMSNorm(dim, eps=norm_eps, use_fused_ops=self.use_fused_ops)
        if self.pre_proj:
            self.gate_proj = nn.Linear(dim, engram_dim, bias=True)
            self.out_proj = nn.Linear(engram_dim, dim, bias=False)
            self.out_norm: Optional[_EngramRMSNorm] = _EngramRMSNorm(
                dim, eps=norm_eps, use_fused_ops=self.use_fused_ops
            )
        else:
            self.gate_proj = nn.Linear(dim, dim, bias=True)
            self.out_proj = nn.Linear(engram_dim, dim, bias=False)
            self.out_norm = None

        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=init_std)
        if self.pre_proj:
            # GELU(-1.0) sits in the negative trough with negative slope; init bias=0.0
            # and scale out_norm.weight conservatively to 0.1 to prevent step-0 noise amplification.
            nn.init.zeros_(self.gate_proj.bias)
            if self.out_norm is not None:
                nn.init.constant_(self.out_norm.weight, 0.1)
        else:
            nn.init.constant_(self.gate_proj.bias, -1.0)  # conservative start
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=init_std)

    def precompute_v(
        self, engram: torch.Tensor, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        e = engram if (dtype is None or engram.dtype == dtype) else engram.to(dtype=dtype)
        if self.pre_proj:
            return e * self.inv_sqrt_e
        return self.out_proj(e)

    def forward_residual(
        self,
        delta: torch.Tensor,
        residual: Optional[torch.Tensor],
        v_pre: torch.Tensor,
        loop_idx: Optional[int | torch.Tensor] = None,
        *,
        incoming_olt: bool = False,
        incoming_post_norm_weight: Optional[torch.Tensor] = None,
        incoming_post_norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            if self.use_fused_ops:
                if incoming_post_norm_weight is not None:
                    if incoming_olt:
                        h_n, h = fused_post_norm_olt_add_rms_norm(
                            delta,
                            residual,
                            incoming_post_norm_weight,
                            self.h_norm.weight,
                            post_eps=incoming_post_norm_eps,
                            olt_eps=1e-6,
                            norm_eps=self.h_norm.eps,
                        )
                    else:
                        h_n, h = fused_post_norm_add_rms_norm(
                            delta,
                            residual,
                            incoming_post_norm_weight,
                            self.h_norm.weight,
                            post_eps=incoming_post_norm_eps,
                            norm_eps=self.h_norm.eps,
                        )
                elif incoming_olt:
                    h_n, h = fused_olt_add_rms_norm(
                        delta, residual, self.h_norm.weight, olt_eps=1e-6, norm_eps=self.h_norm.eps
                    )
                else:
                    h_n, h = fused_add_rms_norm(delta, residual, self.h_norm.weight, self.h_norm.eps)
            else:
                d_cur = delta
                if incoming_post_norm_weight is not None:
                    df = d_cur.float()
                    rstd_d = torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                    d_cur = (df * rstd_d * incoming_post_norm_weight.float()).to(dtype=d_cur.dtype)
                if incoming_olt:
                    df = d_cur.float()
                    zf = residual.float()
                    dot = (df * zf).sum(dim=-1, keepdim=True)
                    z_sq = (zf * zf).sum(dim=-1, keepdim=True) + 1e-6
                    d_cur = (df - (dot / z_sq) * zf).to(dtype=d_cur.dtype)
                h = d_cur + residual
                h_n = self.h_norm(h)
        else:
            h = delta
            if incoming_post_norm_weight is not None:
                df = h.float()
                rstd_d = torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(incoming_post_norm_eps))
                h = (df * rstd_d * incoming_post_norm_weight.float()).to(dtype=h.dtype)
            h_n = self.h_norm(h)

        v_h = v_pre if v_pre.dtype == h_n.dtype else v_pre.to(dtype=h_n.dtype)
        gamma: float | torch.Tensor = 1.0
        if loop_idx is not None and self.loop_depth_decay > 0.0:
            if isinstance(loop_idx, torch.Tensor):
                gamma = torch.exp(-self.loop_depth_decay * loop_idx.to(dtype=torch.float32))
            else:
                gamma = math.exp(-self.loop_depth_decay * float(loop_idx))

        if self.pre_proj:
            g = F.gelu(self.gate_proj(h_n))
            out = self.out_proj(g * v_h)
            if self.out_norm is not None:
                w_out = self.out_norm.weight
                if isinstance(gamma, torch.Tensor) and gamma.ndim > 0:
                    out = self.out_norm(out) * gamma.to(dtype=out.dtype)
                else:
                    if isinstance(gamma, torch.Tensor):
                        w_c_dtype = (
                            torch.float64
                            if (
                                w_out.dtype == torch.float64
                                or out.dtype == torch.float64
                                or gamma.dtype == torch.float64
                            )
                            else torch.float32
                        )
                        w_eff = w_out.to(dtype=w_c_dtype) * gamma.to(
                            device=w_out.device, dtype=w_c_dtype
                        )
                    elif gamma != 1.0:
                        w_eff = w_out * float(gamma)
                    else:
                        w_eff = w_out
                    if self.use_fused_ops:
                        out = fused_rms_norm(out, w_eff, self.out_norm.eps)
                    else:
                        w_cast = w_eff if w_eff.dtype == out.dtype else w_eff.to(dtype=out.dtype)
                        with torch.amp.autocast(device_type=out.device.type, enabled=False):
                            out = F.rms_norm(out, (w_cast.shape[0],), w_cast, self.out_norm.eps)
            else:
                if isinstance(gamma, torch.Tensor):
                    out = out * gamma.to(dtype=out.dtype)
                elif gamma != 1.0:
                    out = out * gamma
            return out, h

        # Pass 2B: fused sigmoid(gate_proj(h_n)) * v * gamma (Triton on CUDA, eager
        # fallback). P0-4 fix: gate behind self.use_fused_ops so --no-fused-ops
        # actually disables the fused path (previously the call was unconditional).
        if isinstance(gamma, torch.Tensor):
            if self.use_fused_ops:
                out = fused_ple_residual(
                    h_n,
                    v_h,
                    self.gate_proj.weight,
                    self.gate_proj.bias,
                    1.0,
                    save_gate=self.save_gate,
                    save_gate_fp16=self.save_gate_fp16,
                ) * gamma.to(dtype=h_n.dtype)
            else:
                out = ple_residual_ref(
                    h_n,
                    v_h,
                    self.gate_proj.weight,
                    self.gate_proj.bias,
                    1.0,
                ) * gamma.to(dtype=h_n.dtype)
        elif self.use_fused_ops:
            out = fused_ple_residual(
                h_n,
                v_h,
                self.gate_proj.weight,
                self.gate_proj.bias,
                gamma,
                save_gate=self.save_gate,
                save_gate_fp16=self.save_gate_fp16,
            )
        else:
            out = ple_residual_ref(
                h_n,
                v_h,
                self.gate_proj.weight,
                self.gate_proj.bias,
                gamma,
            )
        return out, h

    def forward(
        self, h: torch.Tensor, engram: torch.Tensor, loop_idx: Optional[int | torch.Tensor] = None
    ) -> torch.Tensor:
        v_pre = self.precompute_v(engram, dtype=h.dtype)
        out, h_base = self.forward_residual(h, None, v_pre, loop_idx=loop_idx)
        return h_base + out
