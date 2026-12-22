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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig, get_preset_config
from engram import EngramGate, EngramTable
from losses import chunked_linear_cross_entropy
from tokenizer_utils import build_canonicalization_table


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    final_loss: Optional[torch.Tensor] = None
    exit_losses: Optional[list[torch.Tensor]] = None
    exit_hiddens: Optional[list[torch.Tensor]] = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(
        self, x: torch.Tensor, scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = (x_f * inv_rms).to(x.dtype) * self.weight
        if scale is not None:
            y = y * scale.to(dtype=y.dtype)
        return y


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 100_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        cos = freqs.cos()[None, None, :, :]  # (1, 1, T, head_dim // 2)
        sin = freqs.sin()[None, None, :, :]
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
        self._cached_len = seq_len

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_len:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (B, H, T, D)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm and RoPE."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # (B, H, T, D)
        k = self.k_norm(k).transpose(1, 2)  # (B, H_kv, T, D)
        v = v.transpose(1, 2)  # (B, H_kv, T, D)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k[:, :, None, :, :].expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim)
            k = k.reshape(B, self.n_heads, T, self.head_dim)
            v = v[:, :, None, :, :].expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim)
            v = v.reshape(B, self.n_heads, T, self.head_dim)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, d_ff, bias=False)
        self.up_proj = nn.Linear(dim, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x, scale=attn_scale), cos, sin)
        x = x + self.ffn(self.ffn_norm(x, scale=ffn_scale))
        return x


class PreludeGate(nn.Module):
    """Huginn-style gated prelude input injection at each loop iteration."""

    def __init__(self, dim: int, norm_eps: float = 1e-6, init_std: float = 0.02) -> None:
        super().__init__()
        self.h_norm = RMSNorm(dim, eps=norm_eps)
        self.p_norm = RMSNorm(dim, eps=norm_eps)
        self.gate_proj = nn.Linear(2 * dim, dim, bias=True)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=init_std)
        # Slight negative bias so initial loop iterations mostly preserve refined state
        # while still allowing strong prelude injection.
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def forward(self, h: torch.Tensor, h_prelude: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(
            self.gate_proj(torch.cat([self.h_norm(h), self.p_norm(h_prelude)], dim=-1))
        )
        return (1.0 - g) * h + g * h_prelude


class BaseFactorizedLM(nn.Module):
    """Shared factorized tied input/output embeddings and RoPE utilities."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False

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
            h_emb, self.tok_emb.weight, targets, chunk_size=cs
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

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.grad_checkpoint = bool(enabled)

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        ffn_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.grad_checkpoint and self.training:
            return checkpoint(
                block, x, cos, sin, attn_scale, ffn_scale, use_reentrant=False
            )
        return block(x, cos, sin, attn_scale=attn_scale, ffn_scale=ffn_scale)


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
    ) -> ModelOutput:
        _, T = input_ids.shape
        h = self.embed_tokens(input_ids)
        cos, sin = self.rope(T, h.dtype)

        for layer in self.layers:
            h = self._run_block(layer, h, cos, sin)

        if return_logits is None:
            return_logits = (targets is None) and (not return_exit_hiddens)

        h_emb = self.project_emb(h)
        logits = F.linear(h_emb, self.tok_emb.weight) if return_logits else None
        if targets is not None:
            if logits is not None:
                loss = self._ce_loss(logits, targets)
            else:
                loss = chunked_linear_cross_entropy(
                    h_emb, self.tok_emb.weight, targets, chunk_size=self.cfg.ce_chunk_size
                )
        else:
            loss = None
        return ModelOutput(
            logits=logits,
            loss=loss,
            final_loss=loss,
            exit_losses=[loss.detach()] if loss is not None else None,
            exit_hiddens=[h_emb] if return_exit_hiddens else None,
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
            )
            if cfg.engram_in_core:
                self.engram_core_gate = EngramGate(
                    engram_dim=self.engram_table.engram_dim,
                    dim=cfg.dim,
                    conv_kernel=cfg.engram_conv_kernel,
                    norm_eps=cfg.norm_eps,
                    init_std=cfg.init_std,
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

    def _run_coda(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        for layer in self.coda:
            h = self._run_block(layer, h, cos, sin)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        num_loops: Optional[int] = None,
        return_logits: Optional[bool] = None,
        return_exit_hiddens: bool = False,
        deep_supervision: str = "full",
        aux_exit: int = -1,
    ) -> ModelOutput:
        _, T = input_ids.shape
        R = self.cfg.default_num_loops if num_loops is None else int(num_loops)
        if R < 1:
            raise ValueError(f"num_loops must be >= 1, got {R}")

        if return_logits is None:
            return_logits = (targets is None) and (not return_exit_hiddens)

        h = self.embed_tokens(input_ids)
        cos, sin = self.rope(T, h.dtype)

        # Engram O(1) lookup performed once per sequence.
        engram = self.engram_table(input_ids) if self.use_engram else None

        # Prelude
        for layer in self.prelude:
            h = self._run_block(layer, h, cos, sin)

        if self.use_engram and self.engram_post_prelude is not None:
            h = self.engram_post_prelude(h, engram)

        h_prelude = h
        exit_weights = self._get_exit_weights(R) if targets is not None else None
        total_loss: Optional[torch.Tensor] = None
        final_loss: Optional[torch.Tensor] = None
        exit_losses: list[torch.Tensor] = []
        exit_hiddens: list[torch.Tensor] = []
        final_logits: Optional[torch.Tensor] = None

        core_inject_idx = self.cfg.engram_core_layer_idx
        max_trained = (
            self.cfg.max_trained_loops
            if getattr(self.cfg, "max_trained_loops", 0) > 0
            else self.cfg.default_num_loops
        )

        for r in range(R):
            r_idx = min(r, max_trained - 1, self.cfg.max_loops - 1)
            step_vec = self.loop_step_emb.weight[r_idx].to(dtype=h.dtype)
            # Inject loop-step embedding, then Huginn-style gated prelude input injection.
            h = self.prelude_gate(h + step_vec, h_prelude)

            for l_idx, layer in enumerate(self.core):
                attn_s = self.loop_attn_scales[r_idx, l_idx]
                ffn_s = self.loop_ffn_scales[r_idx, l_idx]
                h = self._run_block(layer, h, cos, sin, attn_scale=attn_s, ffn_scale=ffn_s)
                if (
                    self.use_engram
                    and self.engram_core_gate is not None
                    and l_idx == core_inject_idx
                ):
                    h = self.engram_core_gate(h, engram)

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
                elif targets is not None and aux_exit >= 0 and r == aux_exit:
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

            need_coda = want_loss or return_exit_hiddens or (is_last and return_logits)
            if need_coda:
                h_exit = self._run_coda(h, cos, sin)
                if want_loss or return_exit_hiddens:
                    h_emb_r = self.project_emb(h_exit)
                    if return_exit_hiddens:
                        exit_hiddens.append(h_emb_r)
                    if want_loss:
                        if is_last and return_logits:
                            final_logits = F.linear(h_emb_r, self.tok_emb.weight)
                            loss_r = self._ce_loss(final_logits, targets)
                        else:
                            loss_r = chunked_linear_cross_entropy(
                                h_emb_r,
                                self.tok_emb.weight,
                                targets,
                                chunk_size=self.cfg.ce_chunk_size,
                            )
                        total_loss = (w_r * loss_r) if total_loss is None else (total_loss + w_r * loss_r)
                        exit_losses.append(loss_r.detach())
                        if is_last:
                            final_loss = loss_r
                    elif is_last and return_logits:
                        final_logits = F.linear(h_emb_r, self.tok_emb.weight)
                elif is_last and return_logits:
                    final_logits = self.project_logits(h_exit)

        return ModelOutput(
            logits=final_logits,
            loss=total_loss,
            final_loss=final_loss,
            exit_losses=exit_losses if targets is not None else None,
            exit_hiddens=exit_hiddens if return_exit_hiddens else None,
        )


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
