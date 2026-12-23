"""Iso-50M backbone Transformer variants: plain_50m, looped_50m, and looped_engram_50m.

All three variants share:
  - Exact Qwen 3.6 248,320 vocab alignment with factorized tied embeddings (d_emb=64).
  - RMSNorm, RoPE, GQA, QK-Norm, and SwiGLU FFN.
  - ~50.0M backbone parameters (within 0.5% across all three variants).
  - Chunked linear cross-entropy so [B*T, 248320] logits are never materialized in training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig, get_preset_config
from engram import EngramGate, EngramTable
from fused_ops import fused_add_rms_norm, fused_qkv_qk_norm_rope, fused_swiglu
from losses import chunked_linear_cross_entropy, dual_linear_cross_entropy
from tokenizer_utils import build_canonicalization_table


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    final_loss: Optional[torch.Tensor] = None
    exit_losses: Optional[list[torch.Tensor]] = None
    exit_hiddens: Optional[list[torch.Tensor]] = None
    final_hidden: Optional[torch.Tensor] = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def effective_weight(self, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.weight if scale is None else (self.weight * scale)

    def forward(
        self, x: torch.Tensor, scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        w = self.effective_weight(scale)
        if w.dtype != x.dtype:
            w = w.to(dtype=x.dtype)
        # Disable autocast around F.rms_norm so AutocastCUDA does not upcast bf16
        # activations to fp32; F.rms_norm already accumulates variance/rsqrt in fp32
        # internally and dispatches to the fused CUDA kernel when input/weight dtypes match.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return F.rms_norm(x, (w.shape[0],), w, self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 100_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._cached_len = 0
        self._typed_cache_key: Optional[tuple[torch.dtype, torch.device, int]] = None
        self._cos_typed: Optional[torch.Tensor] = None
        self._sin_typed: Optional[torch.Tensor] = None
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        alloc_len = max(int(seq_len), int(self._cached_len * 1.5)) if self._cached_len > 0 else int(seq_len)
        t = torch.arange(alloc_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        # BTHD broadcast layout (1, T, 1, head_dim // 2) so RoPE runs before transpose(1, 2)
        # and Q/K/V enter SDPA with identical BTHD-transposed strides.
        cos = freqs.cos()[None, :, None, :]
        sin = freqs.sin()[None, :, None, :]
        self._buffers["cos_cached"] = cos
        self._buffers["sin_cached"] = sin
        self._cached_len = alloc_len
        self._typed_cache_key = None
        self._cos_typed = None
        self._sin_typed = None

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_len:
            self._build_cache(seq_len)
        if dtype == self.cos_cached.dtype:
            return (
                self.cos_cached[:, :seq_len, :, :],
                self.sin_cached[:, :seq_len, :, :],
            )
        key = (dtype, self.cos_cached.device, self._cached_len)
        if self._typed_cache_key != key or self._cos_typed is None or self._sin_typed is None:
            self._cos_typed = self.cos_cached.to(dtype=dtype)
            self._sin_typed = self.sin_cached.to(dtype=dtype)
            self._typed_cache_key = key
        return (
            self._cos_typed[:, :seq_len, :, :],
            self._sin_typed[:, :seq_len, :, :],
        )


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (..., D) with broadcastable cos/sin."""
    x_pair = x.unflatten(-1, (-1, 2))
    x1, x2 = x_pair.unbind(-1)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _run_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    enable_gqa: bool,
    sdpa_backend: str = "auto",
) -> torch.Tensor:
    if sdpa_backend == "auto" or not q.is_cuda:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=enable_gqa
        )
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend_map = {
        "cudnn": [SDPBackend.CUDNN_ATTENTION],
        "flash": [SDPBackend.FLASH_ATTENTION],
        "efficient": [SDPBackend.EFFICIENT_ATTENTION],
        "math": [SDPBackend.MATH],
    }
    if sdpa_backend not in backend_map:
        raise ValueError(f"Unknown sdpa_backend {sdpa_backend!r}")
    try:
        with sdpa_kernel(backend_map[sdpa_backend]):
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=enable_gqa
            )
    except RuntimeError as err:
        warnings.warn(
            f"SDPA backend {sdpa_backend!r} failed ({err}); falling back to auto.",
            RuntimeWarning,
            stacklevel=2,
        )
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=enable_gqa
        )


class GQAAttention(nn.Module):
    """Grouped-Query Attention with fused QKV, QK-Norm, RoPE, and native SDPA GQA."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.sdpa_backend = getattr(cfg, "sdpa_backend", "auto")
        self.use_fused_ops = bool(getattr(cfg, "use_fused_ops", True))

        # Fused QKV linear: 1 wider GEMM (dim -> q_dim + 2*kv_dim) instead of 3 small GEMMs.
        self.qkv_proj = nn.Linear(self.dim, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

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
        # Seamlessly load legacy unfused (q_proj, k_proj, v_proj) checkpoints.
        # PyTorch's load_state_dict() shallow-copies state_dict before descending so
        # _load_from_state_dict can rewrite keys in-place for child modules.
        qkv_k = prefix + "qkv_proj.weight"
        qk, kk, vk = prefix + "q_proj.weight", prefix + "k_proj.weight", prefix + "v_proj.weight"
        if qkv_k not in state_dict and qk in state_dict and kk in state_dict and vk in state_dict:
            wq, wk, wv = state_dict[qk], state_dict[kk], state_dict[vk]
            if wq.ndim == 2 and wk.ndim == 2 and wv.ndim == 2 and wq.shape[1] == wk.shape[1] == wv.shape[1]:
                state_dict[qkv_k] = torch.cat(
                    (state_dict.pop(qk), state_dict.pop(kk), state_dict.pop(vk)), dim=0
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.qkv_proj(x)

        if self.use_fused_ops:
            # Single-pass QKV split + QK RMSNorm + interleaved RoPE in BTHD layout.
            q, k, v = fused_qkv_qk_norm_rope(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                cos,
                sin,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.q_norm.eps,
            )
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = apply_rope(
                self.q_norm(q_raw.view(B, T, self.n_heads, self.head_dim)), cos, sin
            ).transpose(1, 2)
            k = apply_rope(
                self.k_norm(k_raw.view(B, T, self.n_kv_heads, self.head_dim)), cos, sin
            ).transpose(1, 2)
            v = v_raw.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        out = _run_sdpa(
            q, k, v, enable_gqa=(self.n_rep > 1), sdpa_backend=self.sdpa_backend
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU FFN with fused gate+up linear projection and optional fused Triton SwiGLU."""

    def __init__(self, dim: int, d_ff: int, use_fused_ops: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.d_ff = d_ff
        self.use_fused_ops = bool(use_fused_ops)
        self.gate_up_proj = nn.Linear(dim, 2 * d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, dim, bias=False)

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
        # Seamlessly load legacy unfused (gate_proj, up_proj) checkpoints.
        gu_k = prefix + "gate_up_proj.weight"
        gk, uk = prefix + "gate_proj.weight", prefix + "up_proj.weight"
        if gu_k not in state_dict and gk in state_dict and uk in state_dict:
            wg, wu = state_dict[gk], state_dict[uk]
            if wg.ndim == 2 and wu.ndim == 2 and wg.shape[1] == wu.shape[1]:
                state_dict[gu_k] = torch.cat((state_dict.pop(gk), state_dict.pop(uk)), dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        if self.use_fused_ops:
            return self.down_proj(fused_swiglu(gate_up))
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.use_fused_ops = bool(getattr(cfg, "use_fused_ops", True))
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.d_ff, use_fused_ops=self.use_fused_ops)

    def _ffn_residual(
        self, x: torch.Tensor, ffn_scale: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return self.ffn(self.ffn_norm(x, scale=ffn_scale))

    def forward_residual(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        checkpoint_mlp: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run block fusing pending `(hidden, residual)` into `attn_norm` and `attn_out` into `ffn_norm`.

        Returns `(ffn_out, residual)` so the next block (or final_norm / EngramGate) fuses the
        trailing residual-add directly into its RMSNorm without an intermediate HBM round-trip.
        """
        if residual is None:
            attn_in = self.attn_norm(hidden, scale=attn_scale)
            res = hidden
        elif self.use_fused_ops:
            attn_in, res = fused_add_rms_norm(
                hidden,
                residual,
                self.attn_norm.effective_weight(attn_scale),
                self.attn_norm.eps,
            )
        else:
            res = hidden + residual
            attn_in = self.attn_norm(res, scale=attn_scale)

        attn_out = self.attn(attn_in, cos, sin)
        if self.use_fused_ops:
            ffn_in, res = fused_add_rms_norm(
                attn_out,
                res,
                self.ffn_norm.effective_weight(ffn_scale),
                self.ffn_norm.eps,
            )
            if checkpoint_mlp and self.training:
                ffn_out = checkpoint(
                    self.ffn, ffn_in, use_reentrant=False, preserve_rng_state=False
                )
            else:
                ffn_out = self.ffn(ffn_in)
            return ffn_out, res

        res = res + attn_out
        if checkpoint_mlp and self.training:
            ffn_out = checkpoint(
                self._ffn_residual, res, ffn_scale, use_reentrant=False, preserve_rng_state=False
            )
        else:
            ffn_out = self.ffn(self.ffn_norm(res, scale=ffn_scale))
        return ffn_out, res

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        checkpoint_mlp: bool = False,
    ) -> torch.Tensor:
        ffn_out, res = self.forward_residual(
            x,
            None,
            cos,
            sin,
            attn_scale=attn_scale,
            ffn_scale=ffn_scale,
            checkpoint_mlp=checkpoint_mlp,
        )
        return res + ffn_out


class PreludeGate(nn.Module):
    """Huginn-style gated prelude input injection at each loop iteration."""

    def __init__(self, dim: int, norm_eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        self.dim = dim
        self.h_norm = RMSNorm(dim, eps=norm_eps)
        self.p_norm = RMSNorm(dim, eps=norm_eps)
        self.gate_proj = nn.Linear(2 * dim, dim, bias=True)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=init_std)
        # Slight negative bias so initial loop iterations mostly preserve refined state
        # while still allowing strong prelude injection.
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def precompute_prelude(
        self, h_prelude: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Precompute p_norm(h_prelude) and optional split linear projection once per sequence."""
        p_n = self.p_norm(h_prelude)
        if type(self.gate_proj) is nn.Linear:
            p_logit = F.linear(
                p_n, self.gate_proj.weight[:, self.dim :], self.gate_proj.bias
            )
            return p_n, p_logit
        return p_n, None

    def forward_with_prelude(
        self,
        h: torch.Tensor,
        h_prelude: torch.Tensor,
        p_normed: torch.Tensor,
        p_logit: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        use_fused_ops: bool = True,
    ) -> torch.Tensor:
        if residual is not None:
            if use_fused_ops:
                h_n, h_in = fused_add_rms_norm(h, residual, self.h_norm.weight, self.h_norm.eps)
            else:
                h_in = h + residual
                h_n = self.h_norm(h_in)
        else:
            h_in = h
            h_n = self.h_norm(h_in)
        if p_logit is not None and type(self.gate_proj) is nn.Linear:
            g = torch.sigmoid(
                F.linear(h_n, self.gate_proj.weight[:, : self.dim]) + p_logit
            )
        else:
            g = torch.sigmoid(self.gate_proj(torch.cat([h_n, p_normed], dim=-1)))
        return torch.lerp(h_in, h_prelude, g)

    def forward(self, h: torch.Tensor, h_prelude: torch.Tensor) -> torch.Tensor:
        p_n, p_logit = self.precompute_prelude(h_prelude)
        return self.forward_with_prelude(h, h_prelude, p_n, p_logit)


class BaseFactorizedLM(nn.Module):
    """Shared factorized tied input/output embeddings and RoPE utilities."""

    VALID_CKPT_MODES = ("none", "mlp", "every2", "full")

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False
        self.grad_checkpoint_mode = "none"

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_emb)
        self.emb_proj_in = nn.Linear(cfg.d_emb, cfg.dim, bias=False)
        self.emb_proj_out = nn.Linear(cfg.dim, cfg.d_emb, bias=False)
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    def _init_backbone_weights(self) -> None:
        std = self.cfg.init_std
        for name, mod in self.named_modules():
            if name.startswith("engram_"):
                continue
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None and not name.endswith("prelude_gate.gate_proj"):
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
        # Preserve token embedding variance through the factorized projection (std = 1/sqrt(d_emb)).
        nn.init.normal_(self.emb_proj_in.weight, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_emb))

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.emb_proj_in(self.tok_emb(input_ids))

    def project_emb(self, h: torch.Tensor) -> torch.Tensor:
        return self.emb_proj_out(self.final_norm(h))

    def project_emb_residual(
        self, hidden: torch.Tensor, residual: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if residual is not None and getattr(self.cfg, "use_fused_ops", True):
            normed, _ = fused_add_rms_norm(
                hidden, residual, self.final_norm.weight, self.final_norm.eps
            )
            return self.emb_proj_out(normed)
        h = hidden if residual is None else (hidden + residual)
        return self.project_emb(h)

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.project_emb(h), self.tok_emb.weight)

    def compute_ce_loss(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        h_emb = self.project_emb(h)
        cs = self.cfg.ce_chunk_size if chunk_size is None else int(chunk_size)
        return chunked_linear_cross_entropy(
            h_emb,
            self.tok_emb.weight,
            targets,
            chunk_size=cs,
            backend=getattr(self.cfg, "ce_backend", "auto"),
        )

    @staticmethod
    def _ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        flat_targets = targets.reshape(-1)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            flat_targets,
            ignore_index=-100,
            reduction="sum",
        )
        valid_count = (flat_targets != -100).sum()
        return loss_sum / valid_count.clamp(min=1).to(dtype=loss_sum.dtype)

    def set_grad_checkpointing(self, enabled: bool | str) -> None:
        if isinstance(enabled, str):
            mode = enabled.lower()
            if mode not in self.VALID_CKPT_MODES:
                raise ValueError(
                    f"Unknown grad_checkpoint_mode {enabled!r}. Expected one of {self.VALID_CKPT_MODES}."
                )
            self.grad_checkpoint_mode = mode
            self.grad_checkpoint = mode != "none"
        else:
            self.grad_checkpoint = bool(enabled)
            self.grad_checkpoint_mode = "full" if self.grad_checkpoint else "none"

    def set_sdpa_backend(self, backend: str) -> None:
        self.cfg.sdpa_backend = backend
        for mod in self.modules():
            if isinstance(mod, GQAAttention):
                mod.sdpa_backend = backend

    def set_fused_ops(self, enabled: bool) -> None:
        self.cfg.use_fused_ops = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, (GQAAttention, SwiGLU, TransformerBlock, EngramGate)):
                mod.use_fused_ops = bool(enabled)

    def _run_block_residual(
        self,
        block: TransformerBlock,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
        block_idx: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        mode = self.grad_checkpoint_mode
        if self.training and (mode == "full" or (mode == "every2" and (block_idx % 2 == 1))):
            x = hidden if residual is None else (hidden + residual)
            return (
                checkpoint(
                    block,
                    x,
                    cos,
                    sin,
                    attn_scale,
                    ffn_scale,
                    use_reentrant=False,
                    preserve_rng_state=False,
                ),
                None,
            )
        return block.forward_residual(
            hidden,
            residual,
            cos,
            sin,
            attn_scale=attn_scale,
            ffn_scale=ffn_scale,
            checkpoint_mlp=(self.training and mode == "mlp"),
        )


class PlainTransformer(BaseFactorizedLM):
    """Standard deep-and-thin dense transformer baseline (~50.0M params)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self._init_backbone_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,  # ignored for plain_50m; kept for uniform API
        return_logits: Optional[bool] = None,
        return_exit_hiddens: bool = False,
        return_final_hidden: bool = False,
        deep_supervision: str = "full",  # ignored for plain_50m; kept for uniform API
        aux_exit: int | torch.Tensor = -1,  # ignored for plain_50m; kept for uniform API
    ) -> ModelOutput:
        _, T = input_ids.shape
        h = self.embed_tokens(input_ids)
        cos, sin = self.rope(T, h.dtype)

        residual: Optional[torch.Tensor] = None
        for l_idx, layer in enumerate(self.layers):
            h, residual = self._run_block_residual(layer, h, residual, cos, sin, block_idx=l_idx)

        if return_logits is None:
            return_logits = (
                (targets is None)
                and (not return_exit_hiddens)
                and (not return_final_hidden)
            )

        h_emb = self.project_emb_residual(h, residual)
        logits = F.linear(h_emb, self.tok_emb.weight) if return_logits else None
        if targets is not None:
            if logits is not None:
                loss = self._ce_loss(logits, targets)
            else:
                loss = chunked_linear_cross_entropy(
                    h_emb,
                    self.tok_emb.weight,
                    targets,
                    chunk_size=self.cfg.ce_chunk_size,
                    backend=getattr(self.cfg, "ce_backend", "auto"),
                )
        else:
            loss = None
        return ModelOutput(
            logits=logits,
            loss=loss,
            final_loss=loss,
            exit_losses=[loss.detach()] if loss is not None else None,
            exit_hiddens=[h_emb] if return_exit_hiddens else None,
            final_hidden=h_emb if return_final_hidden else None,
        )


class LoopedTransformer(BaseFactorizedLM):
    """Prelude-Core-Coda Looped Transformer (~50.0M backbone) with optional ~100M Engram memory."""

    def __init__(
        self,
        cfg: ModelConfig,
        canon_table: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(cfg)
        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_prelude_layers)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_core_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_coda_layers)]
        )

        # Per-loop learned step embeddings and per-loop RMSNorm scales (<0.2M params)
        self.loop_step_emb = nn.Embedding(cfg.max_loops, cfg.dim)
        self.loop_attn_scales = nn.Parameter(
            torch.ones(cfg.max_loops, cfg.n_core_layers, cfg.dim)
        )
        self.loop_ffn_scales = nn.Parameter(
            torch.ones(cfg.max_loops, cfg.n_core_layers, cfg.dim)
        )

        # Huginn-style gated prelude input injection at each loop iteration
        self.prelude_gate = PreludeGate(cfg.dim, norm_eps=cfg.norm_eps, init_std=cfg.init_std)

        # Optional DeepSeek-style Engram conditional memory
        self.use_engram = cfg.use_engram
        if self.use_engram:
            self.engram_table = EngramTable(
                vocab_size=cfg.vocab_size,
                d_head=cfg.engram_d_head,
                primes_2gram=cfg.engram_2gram_primes,
                primes_3gram=cfg.engram_3gram_primes,
                dropout=cfg.engram_dropout,
                canon_table=canon_table,
                init_std=cfg.init_std,
            )
            self.engram_post_prelude = EngramGate(
                engram_dim=self.engram_table.engram_dim,
                dim=cfg.dim,
                conv_kernel=cfg.engram_conv_kernel,
                norm_eps=cfg.norm_eps,
                init_std=cfg.init_std,
                use_fused_ops=getattr(cfg, "use_fused_ops", True),
            )
            if cfg.engram_in_core:
                self.engram_core_gate = EngramGate(
                    engram_dim=self.engram_table.engram_dim,
                    dim=cfg.dim,
                    conv_kernel=cfg.engram_conv_kernel,
                    norm_eps=cfg.norm_eps,
                    init_std=cfg.init_std,
                    use_fused_ops=getattr(cfg, "use_fused_ops", True),
                )
            else:
                self.engram_core_gate = None
        else:
            self.engram_table = None
            self.engram_post_prelude = None
            self.engram_core_gate = None

        self._init_backbone_weights()
        # Re-apply explicit PreludeGate bias (-1.0) after generic init.
        nn.init.constant_(self.prelude_gate.gate_proj.bias, -1.0)

    def _get_exit_weights(self, num_loops: int) -> list[float]:
        if num_loops == 1:
            return [1.0]
        if len(self.cfg.exit_weights) == num_loops:
            raw = list(self.cfg.exit_weights)
        else:
            # Smooth geometric ramp emphasizing the final loop.
            raw = [2.0 ** i for i in range(num_loops)]
        total = sum(raw)
        return [w / total for w in raw]

    def _run_coda_residual(
        self,
        hidden: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        h_c, res_c = hidden, residual
        for l_idx, layer in enumerate(self.coda):
            h_c, res_c = self._run_block_residual(layer, h_c, res_c, cos, sin, block_idx=l_idx)
        return h_c, res_c

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        return_logits: Optional[bool] = None,
        return_exit_hiddens: bool = False,
        return_final_hidden: bool = False,
        deep_supervision: str = "full",
        aux_exit: int | torch.Tensor = -1,
    ) -> ModelOutput:
        _, T = input_ids.shape
        R = self.cfg.default_num_loops if num_loops is None else int(num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")

        if return_logits is None:
            return_logits = (
                (targets is None)
                and (not return_exit_hiddens)
                and (not return_final_hidden)
            )

        use_fused = bool(getattr(self.cfg, "use_fused_ops", True))
        h = self.embed_tokens(input_ids)
        cos, sin = self.rope(T, h.dtype)

        # Engram O(1) vectorized single-table lookup performed once per sequence, cast once.
        engram = self.engram_table(input_ids).to(dtype=h.dtype) if self.use_engram else None

        # Prelude (chained fused residual-add + RMSNorm)
        residual: Optional[torch.Tensor] = None
        for l_idx, layer in enumerate(self.prelude):
            h, residual = self._run_block_residual(layer, h, residual, cos, sin, block_idx=l_idx)

        if self.use_engram and self.engram_post_prelude is not None:
            pp_k_n, pp_v = self.engram_post_prelude.precompute_kv(engram, dtype=h.dtype)
            conv_out, h_base = self.engram_post_prelude.forward_with_kv_residual(
                h, residual, pp_k_n, pp_v
            )
            h = h_base + conv_out
            residual = None
        elif residual is not None:
            h = h + residual
            residual = None

        h_prelude = h
        p_normed, p_logit = self.prelude_gate.precompute_prelude(h_prelude)
        if self.use_engram and self.engram_core_gate is not None:
            core_k_n, core_v = self.engram_core_gate.precompute_kv(engram, dtype=h.dtype)
        else:
            core_k_n, core_v = None, None

        exit_weights = self._get_exit_weights(R) if targets is not None else None
        total_loss: Optional[torch.Tensor] = None
        final_loss: Optional[torch.Tensor] = None
        exit_losses: list[torch.Tensor] = []
        exit_hiddens: list[torch.Tensor] = []
        final_logits: Optional[torch.Tensor] = None
        final_hidden: Optional[torch.Tensor] = None
        pending_ce: list[tuple[float, torch.Tensor, bool]] = []
        final_logits_ce: Optional[tuple[float, torch.Tensor]] = None

        # Compile-friendly tensor aux_exit selection: when `aux_exit` is passed as a 0-D
        # integer tensor (with value in 0..R-2), select the aux exit hidden state via
        # `torch.where` inside the loop and run coda once after the loop. All aux_exit
        # indices share a single compiled graph per R instead of compiling R-1 graphs.
        use_tensor_aux = (
            deep_supervision == "stochastic"
            and targets is not None
            and R > 1
            and isinstance(aux_exit, torch.Tensor)
        )
        aux_hidden_selected: Optional[torch.Tensor] = None

        core_inject_idx = self.cfg.engram_core_layer_idx
        max_trained = (
            self.cfg.max_trained_loops
            if getattr(self.cfg, "max_trained_loops", 0) > 0
            else self.cfg.default_num_loops
        )

        block_counter = 0
        for r in range(R):
            r_idx = min(r, max_trained - 1, self.cfg.max_loops - 1)
            step_vec = self.loop_step_emb.weight[r_idx].to(dtype=h.dtype)
            # Inject loop-step embedding, then Huginn-style gated prelude input injection
            # (fuses any pending core residual into prelude_gate.h_norm).
            h = self.prelude_gate.forward_with_prelude(
                h + step_vec,
                h_prelude,
                p_normed,
                p_logit,
                residual=residual,
                use_fused_ops=use_fused,
            )
            residual = None

            for l_idx, layer in enumerate(self.core):
                attn_s = self.loop_attn_scales[r_idx, l_idx]
                ffn_s = self.loop_ffn_scales[r_idx, l_idx]
                h, residual = self._run_block_residual(
                    layer,
                    h,
                    residual,
                    cos,
                    sin,
                    attn_scale=attn_s,
                    ffn_scale=ffn_s,
                    block_idx=block_counter,
                )
                block_counter += 1
                if (
                    core_k_n is not None
                    and self.engram_core_gate is not None
                    and l_idx == core_inject_idx
                ):
                    h, residual = self.engram_core_gate.forward_with_kv_residual(
                        h, residual, core_k_n, core_v
                    )

            # Deep supervision control:
            #   - full: CE at every loop exit with geometric ramp exit_weights
            #   - stochastic: CE at final exit (weight 1.0) + optional aux_exit (weight 0.3)
            #   - final_only: CE only at final exit (weight 1.0)
            is_last = r == R - 1
            if deep_supervision == "full":
                want_loss = targets is not None
                w_r = exit_weights[r] if want_loss else None
            elif deep_supervision == "stochastic":
                if is_last and targets is not None:
                    want_loss = True
                    w_r = 1.0
                elif use_tensor_aux:
                    # Capture this loop's hidden state into `aux_hidden_selected` when r == aux_exit.
                    h_state_r = h if residual is None else (h + residual)
                    if r == 0:
                        aux_hidden_selected = h_state_r
                    else:
                        assert aux_hidden_selected is not None
                        aux_hidden_selected = torch.where(aux_exit == r, h_state_r, aux_hidden_selected)
                    want_loss = False
                    w_r = None
                elif targets is not None and not isinstance(aux_exit, torch.Tensor) and aux_exit >= 0 and r == aux_exit:
                    want_loss = True
                    w_r = 0.3
                else:
                    want_loss = False
                    w_r = None
            elif deep_supervision == "final_only":
                want_loss = is_last and (targets is not None)
                w_r = 1.0 if want_loss else None
            else:
                raise ValueError(f"Unknown deep_supervision mode: {deep_supervision}")

            need_coda = (
                want_loss
                or return_exit_hiddens
                or (is_last and (return_logits or return_final_hidden))
            )
            if need_coda:
                h_exit, res_exit = self._run_coda_residual(h, residual, cos, sin)
                if want_loss or return_exit_hiddens or (is_last and return_final_hidden):
                    h_emb_r = self.project_emb_residual(h_exit, res_exit)
                    if is_last and return_final_hidden:
                        final_hidden = h_emb_r
                    if return_exit_hiddens:
                        exit_hiddens.append(h_emb_r)
                    if want_loss:
                        assert w_r is not None
                        if is_last and return_logits:
                            final_logits = F.linear(h_emb_r, self.tok_emb.weight)
                            final_logits_ce = (w_r, self._ce_loss(final_logits, targets))
                        else:
                            pending_ce.append((w_r, h_emb_r, is_last))
                    elif is_last and return_logits:
                        final_logits = F.linear(h_emb_r, self.tok_emb.weight)
                elif is_last and return_logits:
                    final_logits = F.linear(
                        self.project_emb_residual(h_exit, res_exit), self.tok_emb.weight
                    )

        if use_tensor_aux and aux_hidden_selected is not None:
            h_exit_aux, res_exit_aux = self._run_coda_residual(
                aux_hidden_selected, None, cos, sin
            )
            h_emb_aux = self.project_emb_residual(h_exit_aux, res_exit_aux)
            # Zero out loss/grad cleanly when tensor aux_exit is out of [0, R - 2] (e.g. -1)
            # without any CPU-GPU sync or graph break.
            aux_valid_w = ((aux_exit >= 0) & (aux_exit < R - 1)).to(dtype=torch.float32) * 0.3
            pending_ce.insert(0, (aux_valid_w, h_emb_aux, False))

        # Pair pending exits to stream the 30.3 MiB vocab weight matrix ONCE per pair.
        ce_backend = getattr(self.cfg, "ce_backend", "auto")
        ce_idx = 0
        while ce_idx + 1 < len(pending_ce):
            w_a, h_a, is_last_a = pending_ce[ce_idx]
            w_b, h_b, is_last_b = pending_ce[ce_idx + 1]
            loss_a, loss_b = dual_linear_cross_entropy(
                h_a,
                h_b,
                self.tok_emb.weight,
                targets,
                chunk_size=self.cfg.ce_chunk_size,
                backend=ce_backend,
            )
            pair_loss = w_a * loss_a + w_b * loss_b
            total_loss = pair_loss if total_loss is None else (total_loss + pair_loss)
            exit_losses.append(loss_a.detach())
            exit_losses.append(loss_b.detach())
            if is_last_a:
                final_loss = loss_a
            if is_last_b:
                final_loss = loss_b
            ce_idx += 2

        if ce_idx < len(pending_ce):
            w_r, h_r, is_last_r = pending_ce[ce_idx]
            loss_r = chunked_linear_cross_entropy(
                h_r,
                self.tok_emb.weight,
                targets,
                chunk_size=self.cfg.ce_chunk_size,
                backend=ce_backend,
            )
            total_loss = (w_r * loss_r) if total_loss is None else (total_loss + w_r * loss_r)
            exit_losses.append(loss_r.detach())
            if is_last_r:
                final_loss = loss_r

        if final_logits_ce is not None:
            w_f, loss_f = final_logits_ce
            total_loss = (w_f * loss_f) if total_loss is None else (total_loss + w_f * loss_f)
            exit_losses.append(loss_f.detach())
            final_loss = loss_f

        return ModelOutput(
            logits=final_logits,
            loss=total_loss,
            final_loss=final_loss,
            exit_losses=exit_losses if targets is not None else None,
            exit_hiddens=exit_hiddens if return_exit_hiddens else None,
            final_hidden=final_hidden,
        )


def convert_state_dict_to_fused(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert legacy unfused (q/k/v_proj, gate/up_proj, 8-table engram) state_dict to fused format.

    Returns a new dict without mutating the input. Already-fused dicts are returned unchanged.
    """
    out = dict(state_dict)
    for k in list(out.keys()):
        if k.endswith(".attn.q_proj.weight"):
            prefix = k[: -len("q_proj.weight")]
            kk = prefix + "k_proj.weight"
            vk = prefix + "v_proj.weight"
            qkv_k = prefix + "qkv_proj.weight"
            if qkv_k not in out and kk in out and vk in out:
                out[qkv_k] = torch.cat((out.pop(k), out.pop(kk), out.pop(vk)), dim=0)
        elif k.endswith(".ffn.gate_proj.weight"):
            prefix = k[: -len("gate_proj.weight")]
            uk = prefix + "up_proj.weight"
            gu_k = prefix + "gate_up_proj.weight"
            if gu_k not in out and uk in out:
                out[gu_k] = torch.cat((out.pop(k), out.pop(uk)), dim=0)

    # Fuse legacy 8-table Engram embeddings (tables_2gram.*, tables_3gram.*) -> table.weight
    # Prefix-agnostic so DDP `module.` and torch.compile `_orig_mod.` wrappers work symmetrically.
    eng_prefixes: set[str] = set()
    for k in out:
        for marker in ("engram_table.tables_2gram.", "engram_table.tables_3gram."):
            idx = k.find(marker)
            if idx != -1 and k.endswith(".weight"):
                eng_prefixes.add(k[:idx])
    for ep in sorted(eng_prefixes):
        fused_k = f"{ep}engram_table.table.weight"
        p2 = f"{ep}engram_table.tables_2gram."
        p3 = f"{ep}engram_table.tables_3gram."
        t2_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p2)
                and k.endswith(".weight")
                and k[len(p2) : -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p2) : -len(".weight")]),
        )
        t3_keys = sorted(
            (
                k
                for k in out
                if k.startswith(p3)
                and k.endswith(".weight")
                and k[len(p3) : -len(".weight")].isdigit()
            ),
            key=lambda s: int(s[len(p3) : -len(".weight")]),
        )
        legacy_eng = t2_keys + t3_keys
        if not legacy_eng:
            continue
        if fused_k in out:
            for k in legacy_eng:
                out.pop(k, None)
        else:
            out[fused_k] = torch.cat([out.pop(k) for k in legacy_eng], dim=0)
    return out


def convert_state_dict_to_unfused(
    state_dict: dict[str, torch.Tensor],
    cfg: ModelConfig,
) -> dict[str, torch.Tensor]:
    """Export a fused (qkv_proj, gate_up_proj, single-table engram) state_dict back to legacy unfused format."""
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    d_ff = cfg.d_ff
    out = dict(state_dict)
    for k in list(out.keys()):
        if k.endswith(".attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            w_qkv = out.pop(k)
            w_q, w_k, w_v = w_qkv.split((q_dim, kv_dim, kv_dim), dim=0)
            out[prefix + "q_proj.weight"] = w_q.contiguous()
            out[prefix + "k_proj.weight"] = w_k.contiguous()
            out[prefix + "v_proj.weight"] = w_v.contiguous()
        elif k.endswith(".ffn.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            w_gu = out.pop(k)
            w_g, w_u = w_gu.split((d_ff, d_ff), dim=0)
            out[prefix + "gate_proj.weight"] = w_g.contiguous()
            out[prefix + "up_proj.weight"] = w_u.contiguous()

    for k in list(out.keys()):
        if k == "engram_table.table.weight" or k.endswith(".engram_table.table.weight"):
            ep = k[: -len("engram_table.table.weight")]
            w_tbl = out.pop(k)
            sizes = list(cfg.engram_2gram_primes) + list(cfg.engram_3gram_primes)
            if sum(sizes) != w_tbl.shape[0]:
                raise ValueError(
                    f"Cannot unfuse {k}: sum(engram primes)={sum(sizes)} != rows={w_tbl.shape[0]}"
                )
            chunks = w_tbl.split(sizes, dim=0)
            n2 = len(cfg.engram_2gram_primes)
            for i in range(n2):
                out[f"{ep}engram_table.tables_2gram.{i}.weight"] = chunks[i].contiguous()
            for j in range(len(cfg.engram_3gram_primes)):
                out[f"{ep}engram_table.tables_3gram.{j}.weight"] = chunks[n2 + j].contiguous()
    return out


def resolve_loop_range(
    cfg: ModelConfig,
    min_loops: int = 0,
    max_loops: int = 0,
) -> tuple[int, int]:
    """Resolve (min_loops, max_loops) training bounds against a ModelConfig.

    When both are unset (<= 0), returns the fixed default `(cfg.default_num_loops, cfg.default_num_loops)`.
    For non-looped models, returns `(1, 1)`.
    """
    if not cfg.is_looped:
        return (1, 1)

    lo = int(min_loops)
    hi = int(max_loops)
    if lo <= 0 and hi <= 0:
        return (cfg.default_num_loops, cfg.default_num_loops)
    if lo <= 0:
        lo = min(cfg.default_num_loops, hi)
    if hi <= 0:
        hi = max(lo, cfg.default_num_loops)

    if lo < 1:
        raise ValueError(f"min_loops must be >= 1, got {lo}")
    if hi < lo:
        raise ValueError(f"max_loops ({hi}) must be >= min_loops ({lo})")
    if hi > cfg.max_loops:
        raise ValueError(
            f"max_loops ({hi}) exceeds model capacity cfg.max_loops ({cfg.max_loops})"
        )
    return (lo, hi)


def build_model(
    variant_or_cfg: str | ModelConfig,
    canon_table: Optional[torch.Tensor] = None,
    load_canon_from_tokenizer: bool = True,
    **overrides: Any,
) -> BaseFactorizedLM:
    """Instantiate one of the 3 model variants from a name or ModelConfig."""
    if isinstance(variant_or_cfg, str):
        cfg = get_preset_config(variant_or_cfg, **overrides)
    else:
        cfg = variant_or_cfg
        if overrides:
            data = cfg.to_dict()
            data.update(overrides)
            cfg = ModelConfig.from_dict(data)

    if not cfg.is_looped:
        return PlainTransformer(cfg)

    if cfg.use_engram and canon_table is None and load_canon_from_tokenizer:
        canon_table, _ = build_canonicalization_table(
            vocab_size=cfg.vocab_size,
            tokenizer_name=cfg.tokenizer_name,
        )
    return LoopedTransformer(cfg, canon_table=canon_table)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return exact parameter counts split into backbone vs Engram components."""
    backbone_params = 0
    embedding_params = 0
    loop_params = 0
    engram_table_params = 0
    engram_fusion_params = 0

    for name, p in model.named_parameters():
        n = p.numel()
        if name.startswith("engram_table."):
            engram_table_params += n
        elif name.startswith("engram_"):
            engram_fusion_params += n
        else:
            backbone_params += n
            if name.startswith(("tok_emb.", "emb_proj_in.", "emb_proj_out.")):
                embedding_params += n
            elif name.startswith(("loop_step_emb.", "loop_attn_scales", "loop_ffn_scales", "prelude_gate.")):
                loop_params += n

    engram_params = engram_table_params + engram_fusion_params
    total_params = backbone_params + engram_params
    return {
        "backbone_params": backbone_params,
        "embedding_params": embedding_params,
        "non_embedding_backbone_params": backbone_params - embedding_params,
        "loop_params": loop_params,
        "engram_table_params": engram_table_params,
        "engram_fusion_params": engram_fusion_params,
        "engram_params": engram_params,
        "total_params": total_params,
    }


def get_optimizer_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    engram_lr_mult: float = 5.0,
    engram_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build optimizer parameter groups separating Engram tables from backbone weights."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    engram_table_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("engram_table."):
            engram_table_params.append(p)
        elif p.ndim < 2 or name.endswith(".bias") or "norm" in name or "scales" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups: list[dict[str, Any]] = [
        {"name": "backbone_decay", "params": decay_params, "lr": lr, "weight_decay": weight_decay},
        {"name": "backbone_no_decay", "params": no_decay_params, "lr": lr, "weight_decay": 0.0},
    ]
    if engram_table_params:
        groups.append(
            {
                "name": "engram_tables",
                "params": engram_table_params,
                "lr": lr * engram_lr_mult,
                "weight_decay": engram_weight_decay,
            }
        )
    return groups
