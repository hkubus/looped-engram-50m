"""Model configurations and iso-50M backbone presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Optional


QWEN_VOCAB_SIZE = 248_320
QWEN_TOKENIZER_NAME = "Qwen/Qwen3.6-35B-A3B"
QWEN_FALLBACK_TOKENIZER_NAME = "Qwen/Qwen3.5-0.8B"
QWEN_EOT_TOKEN_ID = 248_044       # <|endoftext|> (pad & pretrain doc separator; default for v4 compat)
QWEN_IM_START_TOKEN_ID = 248_045  # <|im_start|>
QWEN_IM_END_TOKEN_ID = 248_046    # <|im_end|> (ChatML EOS & real shard doc separator)
QWEN_DUAL_EOT_TOKEN_IDS = (QWEN_EOT_TOKEN_ID, QWEN_IM_END_TOKEN_ID)

# Verified prime table sizes for Engram 2-gram (K=4) and 3-gram (K=4) heads.
# Total rows = 6,250,272; with d_head=16 -> 100,004,352 (~100.00M) sparse lookup params.
DEFAULT_ENGRAM_2GRAM_PRIMES = (500_009, 500_029, 500_041, 500_057)
DEFAULT_ENGRAM_3GRAM_PRIMES = (1_062_511, 1_062_521, 1_062_547, 1_062_557)

# Primality-verified v5 Engram tables (engram_dim=128 = d_uni 32 + K=3+3 x d_head 16).
V5_ENGRAM_150M_248K_2GRAM_PRIMES = (986_497, 986_507, 986_509)
V5_ENGRAM_150M_248K_3GRAM_PRIMES = (1_972_981, 1_972_987, 1_973_011)
V5_ENGRAM_210M_248K_2GRAM_PRIMES = (1_403_159, 1_403_167, 1_403_189)
V5_ENGRAM_210M_248K_3GRAM_PRIMES = (2_806_333, 2_806_351, 2_806_361)
V5_ENGRAM_150M_32K_2GRAM_PRIMES = (1_034_387, 1_034_419, 1_034_443)
V5_ENGRAM_150M_32K_3GRAM_PRIMES = (2_068_769, 2_068_811, 2_068_813)
V5_ENGRAM_150M_49K_2GRAM_PRIMES = (1_030_787, 1_030_793, 1_030_801)
V5_ENGRAM_150M_49K_3GRAM_PRIMES = (2_061_551, 2_061_583, 2_061_589)
V5_ENGRAM_420M_248K_2GRAM_PRIMES = (2_861_497, 2_861_531, 2_861_539)
V5_ENGRAM_420M_248K_3GRAM_PRIMES = (5_722_979, 5_722_991, 5_723_017)


@dataclass
class ModelConfig:
    """Configuration for Plain, Looped, and Looped+Engram 50M models."""

    variant: str = "looped_50m"
    vocab_size: int = QWEN_VOCAB_SIZE
    d_emb: int = 64
    dim: int = 576
    n_heads: int = 9
    n_kv_heads: int = 3
    d_ff: int = 1424
    max_seq_len: int = 2048
    rope_theta: float = 100_000.0
    norm_eps: float = 1e-6
    ce_chunk_size: int = 1024
    ce_backend: str = "auto"
    sdpa_backend: str = "auto"
    use_fused_ops: bool = True

    # Architecture topology
    is_looped: bool = True
    n_layers: int = 22  # used when is_looped=False
    n_prelude_layers: int = 2
    n_core_layers: int = 6
    n_coda_layers: int = 2
    default_num_loops: int = 4
    max_loops: int = 8  # capacity for loop-step embeddings & per-loop norm scales
    max_trained_loops: int = 0  # 0 => clamp loop conditioning to default_num_loops

    # Multi-exit deep supervision weights (normalized automatically; length <= default_num_loops)
    # Emphasizes final loop while training every loop to refine.
    exit_weights: tuple[float, ...] = (0.10, 0.15, 0.25, 0.50)

    # Engram conditional memory
    use_engram: bool = False
    engram_d_head: int = 16
    engram_2gram_primes: tuple[int, ...] = DEFAULT_ENGRAM_2GRAM_PRIMES
    engram_3gram_primes: tuple[int, ...] = DEFAULT_ENGRAM_3GRAM_PRIMES
    engram_dropout: float = 0.1
    engram_conv_kernel: int = 4
    engram_in_core: bool = True  # optional lightweight gate inside core (reuses single lookup)
    engram_core_layer_idx: int = 2  # inject after this core layer index (0-based)
    engram_1gram: bool = False  # 1-gram canonical head (opt-in v1.5/v2)
    engram_splitmix64: bool = False  # SplitMix64 hash finalizer (opt-in v1.5/v2)
    engram_loop_gate_bias: bool = False  # per-loop gate_bias[r] + gate_temp[r] (opt-in v1.5/v2)
    engram_zero_init_conv: bool = False  # zero-init ONLY dw_conv.weight + gate bias -1.0 (opt-in v1.5/v2)
    engram_count_sketch: bool = False  # +/-1 Count-Sketch hash signs for zero-mean collision noise
    eot_token_id: Optional[int] = None  # document-boundary token ID for Engram/Conv EOT reset
    eot_token_ids: Optional[tuple[int, ...]] = None  # optional multi-token EOT set e.g. (248044, 248046)
    use_eot_doc_mask: bool = False  # opt-in FlexAttention/SDPA EOT block-diagonal doc-mask
    tokenizer_name: str = QWEN_TOKENIZER_NAME

    # Opt-in v1.5/v2 architecture upgrades (all default OFF to match v1 431fae9 bit-identically)
    skip_prelude_gate_r0: bool = False
    step_cond_type: str = "discrete"  # "discrete" (v1), "fourier_film" (v1.5/v2), or "conformal_g2" (v4)
    vocab_bias: bool = False
    use_canon_ac: bool = False
    use_gated_attn: bool = False
    use_value_residual: bool = False
    use_peri_ln: bool = False
    per_head_qk_norm: bool = False
    nope_layer_indices: tuple[int, ...] = ()
    depth_scaled_init: bool = False
    coda_free_intermediate_exits: bool = False
    z_loss_weight: float = 0.0

    # Opt-in v4 research upgrades (all default OFF for 100% legacy checkpoint compatibility)
    r_min_sup: int = 0  # >=1 excludes r=0 (R=1) from deep supervision (arXiv:2611.29704)
    use_powlu: bool = False  # PowLU (m=3) bounded SwiGLU activation (arXiv:2605.25704)
    use_olt: bool = False  # Orthogonal Looped Transformer tangential core residual (arXiv:2612.24410)
    use_deltaloop: bool = False  # DeltaLoop pre-W_O erasure + rank-16 gate, skips core post_attn_norm (arXiv:2612.22671)
    use_quad_rbf_head: bool = False  # Signed Hermite-2 Quad-RBF output head reusing single W_out (W_quad: dim->d_emb)
    loop_mup_r_ref: int = 0  # Fixed R_ref Loop-muP residual scaling 1/(R_ref*sqrt(2K)) (arXiv:2606.18524)
    engram_version: int = 2  # 2=EngramV1/V2, 4=EngramTableV4 + multi-site EngramPLESite (arXiv:2612.13575)
    engram_loop_depth_decay: float = 0.35  # exp(-decay * r) loop-depth decay for EngramPLESite
    engram_pre_coda_loop_decay: Optional[float] = None  # None => inherit engram_loop_depth_decay; 0.0 => full memory at deep exits
    conformal_decay_floor: float = 0.0  # >=0 lower bound on ConformalG2 exp(-rate*r) decay (0.0 => exact legacy decay)
    loopcd_stop_grad_early: bool = True  # detach the LoopCD early exit during scoring/training
    engram_freq_mask_tau: int = 8  # Forking (arXiv:2610.00394) replay masking threshold on engram_hash
    fp8_ce: bool = False  # Opt-in FP8 tensor-core Triton CE path (row-scaled e4m3 tiles)
    ple_save_gate: bool = False  # Opt-in PLE gate s-save in activation dtype
    ple_save_gate_fp16: bool = False  # Opt-in PLE gate s-save in FP16 (10-bit mantissa)
    use_triton_powlu_gemm: bool = False  # Opt-in dual-acc gate_up+PowLU fwd + down_dX+PowLU bwd
    use_fused_conformal_g2: bool = False  # Opt-in ConformalG2 pointwise blend/rot fusion
    use_triton_attn: bool = False  # Opt-in triton_attn.py GQA-native fused-gate attention

    # Opt-in v5 architecture upgrades & bugfix toggles (all default OFF/neutral for 100% v1/v2/v4 compat)
    split_qkv_gate_proj: bool = False  # B2: split 32/128-aligned FP8 qkv_proj from tiny BF16 gate_proj
    deltaloop_v5: bool = False  # B1: pre-W_O unit-RMS + wired delta_erasure_logit pre-gate + softplus scale
    use_proj_spheretnorm: bool = False  # Isotropic Proj-SpheretNorm retraction replacing plain OLT (arXiv:2608.02668)
    conformal_g2_stationary: bool = False  # B3: stationary energy-balanced Conformal-G2 (arXiv:2610.14030)
    use_x0r: bool = False  # Read-only norm-matched prelude re-injection (arXiv:2612.45945)
    use_depth_attention: bool = False  # 3-slot Pre-RoPE GQA Depth-Attention replacing static v_res_lambdas (arXiv:2606.05014)
    use_sink_logit: bool = False  # Zero-KV learnable sink logit per head (arXiv:2508.10925, 2603.11487)
    use_ssmax: bool = False  # No-bias Scalable-Softmax query scaling softplus(s_h)*log(t+2) (arXiv:2501.19399)
    prope_fraction: float = 1.0  # Fractional RoPE: 0.5 = pRoPE(0.5) (arXiv:2603.11611); 1.0 = full RoPE
    use_hadasmooth: bool = False  # Fixed block-Hadamard pre-LM-head rotation (arXiv:2612.31016)
    use_oec: bool = False  # Output Embedding Centering on tok_emb.weight (arXiv:2601.02031)
    dispersion_loss_weight: float = 0.0  # Stage-1 sampled RBF dispersion loss weight (arXiv:2602.00217)
    use_spelling_bee: bool = False  # Tied 256xdim UTF-8 byte-RoPE Spelling Bee embeddings (arXiv:2601.18030)
    engram_d_uni: int = 0  # 0 => fallback to engram_d_head (v4); 32 in v5 => engram_dim=128
    engram_pre_proj_ple: bool = False  # B5: pre-projection RMSNorm(W_o(GELU(W_g h) * e)) (arXiv:2612.13575)
    engram_pre_coda_site: bool = True  # True (3-site v4) vs False (2-site v5 default preventing suffix override)
    engram_ema_zero_mean: bool = False  # Strictly causal subtract-before-update EMA zero-mean centering (arXiv:2612.42002)
    engram_split_uni_optim: bool = False  # B5: engram_uni at 1x LR+WD vs engram_hash at engram_lr_mult / wd=0
    loop_mtp_weight: float = 0.0  # LoopMTP-Latent d_emb-space future cosine alignment loss (arXiv:2608.03624)
    # P1 Tournament opt-in ablations
    use_lc_moa: bool = False  # Loop-Conditioned Bounded MoA over {PowLU, GLU, Bounded-ReGLU} (arXiv:2605.26647)
    use_unit_rms_norm: bool = False  # UnitRMSNorm E[gamma^2]=1 for kurtosis control (arXiv:2612.38845)
    use_tiered_quad_head: bool = False  # Track A P1: W_head[K, dim] shortlist + W_tail[V, d_emb]
    tiered_quad_k: int = 8192  # Shortlist size (must be %256==0) when use_tiered_quad_head=True

    # Initialization
    init_std: float = 0.02

    def __post_init__(self) -> None:
        # Normalize scalar config fields to plain Python float/int. Checkpoint
        # configs can carry 0-d tensors or other numeric wrappers; if those reach
        # the model, scalar conversions inside torch.compile'd checkpointed blocks
        # become tensor-to-Python ops and can trip Dynamo HOP freevar lifting.
        for fname in (
            "vocab_size",
            "d_emb",
            "dim",
            "n_heads",
            "n_kv_heads",
            "d_ff",
            "max_seq_len",
            "ce_chunk_size",
            "max_loops",
            "default_num_loops",
            "max_trained_loops",
            "n_layers",
            "n_prelude_layers",
            "n_core_layers",
            "n_coda_layers",
            "engram_d_head",
            "engram_conv_kernel",
            "engram_core_layer_idx",
            "loop_mup_r_ref",
            "engram_version",
            "engram_freq_mask_tau",
            "r_min_sup",
            "engram_d_uni",
            "tiered_quad_k",
        ):
            setattr(self, fname, int(getattr(self, fname)))
        for fname in (
            "rope_theta",
            "norm_eps",
            "engram_dropout",
            "engram_loop_depth_decay",
            "conformal_decay_floor",
            "z_loss_weight",
            "prope_fraction",
            "dispersion_loss_weight",
            "loop_mtp_weight",
            "init_std",
        ):
            setattr(self, fname, float(getattr(self, fname)))
        for fname in (
            "vocab_size",
            "d_emb",
            "dim",
            "n_heads",
            "n_kv_heads",
            "d_ff",
            "max_seq_len",
            "ce_chunk_size",
            "max_loops",
            "default_num_loops",
            "engram_d_head",
            "engram_conv_kernel",
        ):
            val = getattr(self, fname)
            if val <= 0:
                raise ValueError(f"{fname} must be positive, got {val}")
        if self.norm_eps <= 0.0 or not math.isfinite(self.norm_eps):
            raise ValueError(f"norm_eps must be finite and positive, got {self.norm_eps}")
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.use_engram and not self.is_looped:
            raise ValueError("use_engram=True requires is_looped=True")
        if self.is_looped:
            if self.n_core_layers <= 0:
                raise ValueError(f"n_core_layers must be positive, got {self.n_core_layers}")
            if self.default_num_loops > self.max_loops:
                raise ValueError(
                    f"default_num_loops ({self.default_num_loops}) exceeds max_loops ({self.max_loops})"
                )
            if self.max_trained_loops < 0 or self.max_trained_loops > self.max_loops:
                raise ValueError(
                    f"max_trained_loops ({self.max_trained_loops}) must be in [0, {self.max_loops}]"
                )
        else:
            if self.n_layers <= 0:
                raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.use_engram and self.engram_in_core:
            if not (0 <= self.engram_core_layer_idx < self.n_core_layers):
                raise ValueError(
                    f"engram_core_layer_idx ({self.engram_core_layer_idx}) must be in "
                    f"[0, {self.n_core_layers})"
                )
        self.exit_weights = tuple(float(w) for w in self.exit_weights)
        if any((not math.isfinite(w)) or w < 0.0 for w in self.exit_weights):
            raise ValueError(f"exit_weights must be finite and non-negative, got {self.exit_weights}")
        self.engram_2gram_primes = tuple(int(p) for p in self.engram_2gram_primes)
        self.engram_3gram_primes = tuple(int(p) for p in self.engram_3gram_primes)
        self.nope_layer_indices = tuple(int(i) for i in self.nope_layer_indices)
        max_nope_layers = self.n_core_layers if self.is_looped else self.n_layers
        for idx in self.nope_layer_indices:
            if not (0 <= idx < max_nope_layers):
                raise ValueError(
                    f"nope_layer_indices entry {idx} out of bounds [0, {max_nope_layers})"
                )
        if self.eot_token_id is not None:
            self.eot_token_id = int(self.eot_token_id)
            if self.eot_token_id < 0 or self.eot_token_id >= self.vocab_size:
                raise ValueError(
                    f"eot_token_id ({self.eot_token_id}) must be in [0, {self.vocab_size})"
                )
        if self.eot_token_ids is not None:
            normalized_eot: list[int] = []
            for tid in self.eot_token_ids:
                tid_int = int(tid)
                if tid_int < 0 or tid_int >= self.vocab_size:
                    raise ValueError(
                        f"eot_token_ids entry ({tid_int}) must be in [0, {self.vocab_size})"
                    )
                if tid_int not in normalized_eot:
                    normalized_eot.append(tid_int)
            self.eot_token_ids = tuple(normalized_eot)
        # P2-20 (r2): use_eot_doc_mask=True with no resolvable EOT IDs silently
        # disabled the doc-mask path (build_eot_mask returned None). Fail loudly
        # at config construction instead of training/generating without it.
        if self.use_eot_doc_mask and not self.resolved_eot_token_ids():
            raise ValueError(
                "use_eot_doc_mask=True requires at least one EOT token id: set "
                "eot_token_id or a non-empty eot_token_ids, otherwise the document "
                "mask would be silently disabled."
            )
        if not math.isfinite(self.z_loss_weight) or self.z_loss_weight < 0.0:
            raise ValueError(
                f"z_loss_weight must be finite and non-negative, got {self.z_loss_weight}"
            )
        if self.step_cond_type not in ("discrete", "fourier_film", "conformal_g2"):
            raise ValueError(
                f"step_cond_type must be 'discrete', 'fourier_film', or 'conformal_g2', got {self.step_cond_type!r}"
            )
        if self.r_min_sup < 0:
            raise ValueError(f"r_min_sup must be non-negative, got {self.r_min_sup}")
        if self.engram_version not in (1, 2, 4):
            raise ValueError(f"engram_version must be 1, 2, or 4, got {self.engram_version}")
        if self.engram_pre_coda_loop_decay is not None:
            self.engram_pre_coda_loop_decay = float(self.engram_pre_coda_loop_decay)
            if not math.isfinite(self.engram_pre_coda_loop_decay) or self.engram_pre_coda_loop_decay < 0.0:
                raise ValueError(
                    f"engram_pre_coda_loop_decay must be finite and >= 0, got {self.engram_pre_coda_loop_decay}"
                )
        self.conformal_decay_floor = float(self.conformal_decay_floor)
        if not math.isfinite(self.conformal_decay_floor) or not (0.0 <= self.conformal_decay_floor <= 1.0):
            raise ValueError(
                f"conformal_decay_floor must be finite and in [0, 1], got {self.conformal_decay_floor}"
            )
        if not math.isfinite(self.prope_fraction) or not (0.0 < self.prope_fraction <= 1.0):
            raise ValueError(f"prope_fraction must be finite and in (0, 1], got {self.prope_fraction}")
        if self.engram_d_uni < 0:
            raise ValueError(f"engram_d_uni must be non-negative, got {self.engram_d_uni}")
        if self.dispersion_loss_weight < 0.0 or not math.isfinite(self.dispersion_loss_weight):
            raise ValueError(f"dispersion_loss_weight must be finite and >= 0, got {self.dispersion_loss_weight}")
        if self.loop_mtp_weight < 0.0 or not math.isfinite(self.loop_mtp_weight):
            raise ValueError(f"loop_mtp_weight must be finite and >= 0, got {self.loop_mtp_weight}")
        if self.use_tiered_quad_head:
            if self.tiered_quad_k <= 0 or self.tiered_quad_k >= self.vocab_size:
                raise ValueError(f"tiered_quad_k ({self.tiered_quad_k}) must be in (0, vocab_size)")
            if self.vocab_size > 256 and self.tiered_quad_k % 256 != 0:
                raise ValueError(
                    f"tiered_quad_k ({self.tiered_quad_k}) must be divisible by 256 when vocab_size > 256"
                )

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def engram_dim(self) -> int:
        hash_heads = len(self.engram_2gram_primes) + len(self.engram_3gram_primes)
        if self.engram_version == 4:
            d_uni = self.engram_d_uni if self.engram_d_uni > 0 else self.engram_d_head
            return d_uni + hash_heads * self.engram_d_head
        n_heads = hash_heads + (1 if self.engram_1gram else 0)
        return n_heads * self.engram_d_head

    @property
    def effective_layers(self) -> int:
        if not self.is_looped:
            return self.n_layers
        return self.n_prelude_layers + self.n_core_layers * self.default_num_loops + self.n_coda_layers

    def resolved_eot_token_ids(self) -> tuple[int, ...]:
        """Return effective EOT token ID tuple (`eot_token_ids` if set, else `(eot_token_id,)`)."""
        if self.eot_token_ids is not None:
            return self.eot_token_ids
        if self.eot_token_id is not None:
            return (int(self.eot_token_id),)
        return ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exit_weights"] = list(self.exit_weights)
        d["engram_2gram_primes"] = list(self.engram_2gram_primes)
        d["engram_3gram_primes"] = list(self.engram_3gram_primes)
        d["nope_layer_indices"] = list(self.nope_layer_indices)
        if self.eot_token_ids is not None:
            d["eot_token_ids"] = list(self.eot_token_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown ModelConfig key(s): {unknown}")
        return cls(**data)


def get_preset_config(variant: str, **overrides: Any) -> ModelConfig:
    """Return an iso-50M backbone preset config by variant name."""
    if variant == "plain_50m":
        # 22 unique layers, dim=384, n_heads=6, n_kv_heads=2, d_ff=1008, d_emb=64
        # Backbone params: 50.159M (15.89M factorized emb + 34.27M transformer, +0.32% of 50M)
        cfg = ModelConfig(
            variant="plain_50m",
            is_looped=False,
            n_layers=22,
            d_emb=64,
            dim=384,
            n_heads=6,
            n_kv_heads=2,
            d_ff=1008,
            use_engram=False,
        )
    elif variant == "looped_50m":
        # 2 prelude + 6 core (R=4) + 2 coda = 28 effective layers (10 unique layers)
        # dim=576, n_heads=9, n_kv_heads=3, d_ff=1424, d_emb=64
        # Backbone params: 50.159M (15.89M factorized emb + 34.27M transformer + loop/gate, +0.32% of 50M)
        cfg = ModelConfig(
            variant="looped_50m",
            is_looped=True,
            n_prelude_layers=2,
            n_core_layers=6,
            n_coda_layers=2,
            default_num_loops=4,
            max_loops=8,
            d_emb=64,
            dim=576,
            n_heads=9,
            n_kv_heads=3,
            d_ff=1424,
            use_engram=False,
        )
    elif variant == "looped_engram_50m":
        # Exact same 50.159M backbone as looped_50m + ~100.0M sparse Engram conditional memory
        cfg = ModelConfig(
            variant="looped_engram_50m",
            is_looped=True,
            n_prelude_layers=2,
            n_core_layers=6,
            n_coda_layers=2,
            default_num_loops=4,
            max_loops=8,
            d_emb=64,
            dim=576,
            n_heads=9,
            n_kv_heads=3,
            d_ff=1424,
            use_engram=True,
            engram_d_head=16,
            engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
            engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
            engram_dropout=0.1,
            engram_conv_kernel=4,
            engram_in_core=True,
            engram_core_layer_idx=2,
        )
    elif variant == "looped_engram_50m_v15":
        return looped_engram_50m_v15(**overrides)
    elif variant == "looped_engram_100m_v2b":
        return looped_engram_100m_v2b(**overrides)
    elif variant == "looped_engram_100m_v2c":
        return looped_engram_100m_v2c(**overrides)
    elif variant == "looped_engram_50m_v4":
        return looped_engram_50m_v4(**overrides)
    elif variant == "looped_engram_100m_v4":
        return looped_engram_100m_v4(**overrides)
    elif variant == "looped_engram_50m_v5":
        return looped_engram_50m_v5(**overrides)
    elif variant == "looped_engram_50m_v5_iso576":
        return looped_engram_50m_v5_iso576(**overrides)
    elif variant == "looped_engram_50m_v5_maxcap_49k":
        return looped_engram_50m_v5_maxcap_49k(**overrides)
    elif variant == "looped_engram_50m_v5_maxcap_32k":
        return looped_engram_50m_v5_maxcap_32k(**overrides)
    elif variant == "looped_engram_100m_v5":
        return looped_engram_100m_v5(**overrides)
    else:
        raise ValueError(
            f"Unknown variant {variant!r}. Expected one of: 'plain_50m', 'looped_50m', "
            "'looped_engram_50m', 'looped_engram_50m_v15', 'looped_engram_100m_v2b', "
            "'looped_engram_100m_v2c', 'looped_engram_50m_v4', 'looped_engram_100m_v4', "
            "'looped_engram_50m_v5', 'looped_engram_50m_v5_iso576', "
            "'looped_engram_50m_v5_maxcap_49k', 'looped_engram_50m_v5_maxcap_32k', "
            "'looped_engram_100m_v5'."
        )

    if overrides:
        data = cfg.to_dict()
        data.update(overrides)
        cfg = ModelConfig.from_dict(data)
    return cfg


def _v2_arch_defaults() -> dict[str, Any]:
    return dict(
        rope_theta=10_000.0,
        max_loops=16,
        skip_prelude_gate_r0=True,
        step_cond_type="fourier_film",
        vocab_bias=True,
        use_canon_ac=True,
        use_gated_attn=True,
        use_value_residual=True,
        use_peri_ln=True,
        per_head_qk_norm=True,
        nope_layer_indices=(5,),
        depth_scaled_init=True,
        coda_free_intermediate_exits=False,
        eot_token_id=QWEN_EOT_TOKEN_ID,
        engram_1gram=True,
        engram_splitmix64=True,
        engram_count_sketch=True,
        engram_loop_gate_bias=True,
        engram_zero_init_conv=True,
        z_loss_weight=1e-4,
    )


def looped_engram_50m_v15(**overrides: Any) -> ModelConfig:
    """50M v1.5 Looped+Engram blueprint with all opt-in v1.5/v2 architecture upgrades enabled."""
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v15",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=6,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=576,
        n_heads=9,
        n_kv_heads=3,
        d_ff=1424,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
        engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **_v2_arch_defaults(),
    )
    kwargs.update(overrides)
    if "eot_token_id" not in overrides and kwargs.get("vocab_size", QWEN_VOCAB_SIZE) <= QWEN_EOT_TOKEN_ID:
        kwargs["eot_token_id"] = None
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


def _v4_arch_defaults() -> dict[str, Any]:
    """Crowned Run-3 v4-Flagship defaults (all <=200M-verified core + Engram v4 + Quad-RBF)."""
    d = _v2_arch_defaults()
    d.update(
        dict(
            step_cond_type="conformal_g2",
            exit_weights=(0.0, 0.15, 0.30, 0.55),
            r_min_sup=1,
            use_powlu=True,
            use_olt=True,
            use_deltaloop=True,
            use_quad_rbf_head=True,
            loop_mup_r_ref=4,
            engram_version=4,
            engram_loop_depth_decay=0.35,
            engram_freq_mask_tau=8,
        )
    )
    return d


def looped_engram_50m_v4(**overrides: Any) -> ModelConfig:
    """50M v4-Flagship (2+6xR+2, dim=576, 9Q/3KV, 32-aligned d_ff=1472, Quad-RBF W_64, Engram v4)."""
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v4",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=6,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=576,
        n_heads=9,
        n_kv_heads=3,
        d_ff=1472,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
        engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **_v4_arch_defaults(),
    )
    kwargs.update(overrides)
    if "eot_token_id" not in overrides and kwargs.get("vocab_size", QWEN_VOCAB_SIZE) <= QWEN_EOT_TOKEN_ID:
        kwargs["eot_token_id"] = None
    if "engram_core_layer_idx" not in overrides:
        n_core = max(1, int(kwargs.get("n_core_layers", 1)))
        kwargs["engram_core_layer_idx"] = min(int(kwargs.get("engram_core_layer_idx", 0)), n_core - 1)
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


def looped_engram_100m_v4(**overrides: Any) -> ModelConfig:
    """100M v4-Flagship (1+10xR+1, dim=768, 12Q/4KV, d_ff=2304, Quad-RBF W_64, Engram v4)."""
    v4 = _v4_arch_defaults()
    v4["nope_layer_indices"] = (4, 9)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_100m_v4",
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=10,
        n_coda_layers=1,
        default_num_loops=4,
        d_emb=64,
        dim=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2304,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
        engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=4,
        **v4,
    )
    kwargs.update(overrides)
    if "eot_token_id" not in overrides and kwargs.get("vocab_size", QWEN_VOCAB_SIZE) <= QWEN_EOT_TOKEN_ID:
        kwargs["eot_token_id"] = None
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


def looped_engram_100m_v2b(**overrides: Any) -> ModelConfig:
    """100M v2-B Deep-Core blueprint (dim=768, 12Q/4KV, d_ff=1792, d_emb=128, 2+8+2, 103M Engram)."""
    v2 = _v2_arch_defaults()
    v2["nope_layer_indices"] = (3, 7)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_100m_v2b",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=8,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=128,
        dim=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=1792,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
        engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=3,
        **v2,
    )
    kwargs.update(overrides)
    if "eot_token_id" not in overrides and kwargs.get("vocab_size", QWEN_VOCAB_SIZE) <= QWEN_EOT_TOKEN_ID:
        kwargs["eot_token_id"] = None
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


def looped_engram_100m_v2c(**overrides: Any) -> ModelConfig:
    """100M v2-C Max-Core blueprint (dim=768, 12Q/4KV, d_ff=2304, d_emb=64+b_v, 2+8+2, 103M Engram)."""
    v2 = _v2_arch_defaults()
    v2["nope_layer_indices"] = (3, 7)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_100m_v2c",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=8,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2304,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=DEFAULT_ENGRAM_2GRAM_PRIMES,
        engram_3gram_primes=DEFAULT_ENGRAM_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=3,
        **v2,
    )
    kwargs.update(overrides)
    if "eot_token_id" not in overrides and kwargs.get("vocab_size", QWEN_VOCAB_SIZE) <= QWEN_EOT_TOKEN_ID:
        kwargs["eot_token_id"] = None
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


# ---------------------------------------------------------------------------
# Progressive loop curriculum (shared by train.py and jax_pretrain/train_tpu.py)
# ---------------------------------------------------------------------------

LOOP_CURRICULUM_DEFAULT_START_LOOPS = 2
LOOP_CURRICULUM_DEFAULT_SWITCH_FRAC = 0.65


def resolve_loop_curriculum(
    cfg: ModelConfig,
    total_steps: int,
    *,
    enabled: Optional[bool] = None,
    start_loops: int = 0,
    end_loops: int = 0,
    switch_frac: float = 0.0,
    switch_step: int = 0,
    saved_spec: Optional[dict[str, Any]] = None,
    decay_start: int = 0,
) -> Optional[dict[str, Any]]:
    """Resolve the progressive loop curriculum spec (r=start_loops -> r=end_loops).

    Returns None when the curriculum is inactive. ``enabled=None`` means "unset":
    inherit from ``saved_spec`` when resuming a checkpoint, otherwise off. CLI
    values left at their unset sentinel (0 / 0.0) fall back to the saved spec,
    then to the defaults (start=2, end=cfg.default_num_loops, frac=0.65).

    The absolute 1-based ``switch_step`` is persisted inside checkpoints, so
    resuming across Colab/Kaggle leases -- even with a different --max-tokens --
    never resets or shifts the loop schedule.

    Validation: an explicit ``switch_frac`` must lie in (0, 1) (0.0 is the unset
    sentinel) and an explicit ``switch_step`` must be >= 0; the resolved frac is
    re-checked against (0, 1) so a corrupt saved spec cannot slip through. When
    ``decay_start`` is given and the switch lands inside the LR decay phase, a
    warning is logged (switching r mid-decay confounds the decay curve).
    """
    if not (0.0 <= float(switch_frac) < 1.0):
        raise ValueError(
            f"loop curriculum switch_frac must be in [0, 1) (0.0 = unset), got {switch_frac}"
        )
    if int(switch_step) < 0:
        raise ValueError(f"loop curriculum switch_step must be >= 0, got {switch_step}")
    saved = dict(saved_spec or {})
    if enabled is None:
        enabled = bool(saved.get("enabled", False))
    if not enabled or not bool(getattr(cfg, "is_looped", False)):
        return None
    start = int(start_loops) or int(saved.get("start_loops", 0)) or LOOP_CURRICULUM_DEFAULT_START_LOOPS
    end = int(end_loops) or int(saved.get("end_loops", 0)) or int(cfg.default_num_loops)
    frac = float(switch_frac) or float(saved.get("switch_frac", 0.0)) or LOOP_CURRICULUM_DEFAULT_SWITCH_FRAC
    if not (0.0 < frac < 1.0):
        raise ValueError(f"loop curriculum switch_frac must be in (0, 1), got {frac}")
    abs_switch = int(switch_step) or int(saved.get("switch_step", 0))
    if abs_switch < 0:
        raise ValueError(f"loop curriculum switch_step must be >= 0, got {abs_switch}")
    if abs_switch == 0:
        abs_switch = max(1, int(round(int(total_steps) * frac)))
    if int(decay_start) > 0 and abs_switch >= int(decay_start):
        print(
            f"[loop-curriculum] warning: switch_step {abs_switch} >= decay_start "
            f"{int(decay_start)}; the r switch lands inside the LR decay phase "
            f"and confounds the decay curve",
            flush=True,
        )
    if start < 1:
        raise ValueError(f"loop curriculum start_loops must be >= 1, got {start}")
    if end < start:
        raise ValueError(
            f"loop curriculum end_loops ({end}) must be >= start_loops ({start})"
        )
    max_loops = int(getattr(cfg, "max_loops", 0) or 0)
    step_cond_type = getattr(cfg, "step_cond_type", "discrete")
    unbounded_step_cond = step_cond_type == "fourier_film" or (
        step_cond_type == "conformal_g2"
        and bool(getattr(cfg, "conformal_g2_stationary", False))
    )
    if max_loops > 0 and end > max_loops and not unbounded_step_cond:
        raise ValueError(
            f"loop curriculum end_loops ({end}) exceeds model capacity cfg.max_loops ({max_loops})"
        )
    return {
        "enabled": True,
        "start_loops": start,
        "end_loops": end,
        "switch_frac": frac,
        "switch_step": abs_switch,
    }


def loop_curriculum_num_loops(spec: Optional[dict[str, Any]], step: int) -> Optional[int]:
    """Return the loop count for a 1-based training ``step``, or None when inactive.

    Steps ``1..switch_step`` train with ``start_loops``; later steps with
    ``end_loops``. Pure function of the persisted spec, so train.py and
    jax_pretrain/train_tpu.py produce identical schedules for the same spec.
    """
    if not spec or not spec.get("enabled"):
        return None
    if int(step) <= int(spec["switch_step"]):
        return int(spec["start_loops"])
    return int(spec["end_loops"])


def _v5_arch_defaults() -> dict[str, Any]:
    """Crowned 3-Pass 180-Agent Swarm v5-P0 Flagship defaults."""
    d = _v4_arch_defaults()
    d.update(
        dict(
            exit_weights=(0.05, 0.15, 0.30, 0.50),  # Nonzero r=0 weight so R=1/var-R deep supervision trains exit 0
            r_min_sup=0,  # Override v4 r_min_sup=1 so r=0 is supervised under var-R & full supervision
            rope_theta=100_000.0,
            prope_fraction=0.5,
            z_loss_weight=0.0,  # Replaced by exact Output Embedding Centering (OEC, arXiv:2601.02031)
            coda_free_intermediate_exits=True,  # Kills coda-MLP arithmetic trap (arXiv:2612.46180)
            split_qkv_gate_proj=True,  # B2: 100% 32/128-aligned FP8/MXFP8 qkv_proj
            deltaloop_v5=True,  # B1: pre-W_O unit-RMS + wired delta_erasure_logit pre-gate + softplus scale
            use_proj_spheretnorm=True,  # Isotropic Proj-SpheretNorm (arXiv:2608.02668)
            conformal_g2_stationary=True,  # B3: stationary energy-balanced Conformal-G2 (arXiv:2610.14030)
            use_x0r=True,  # Read-only norm-matched prelude anchor (arXiv:2612.45945)
            use_depth_attention=True,  # 3-slot Pre-RoPE GQA Depth-Attention (arXiv:2606.05014)
            use_value_residual=False,  # Superseded by 3-slot Pre-RoPE Depth-Attention
            use_sink_logit=True,  # Zero-KV learnable sink logit (arXiv:2508.10925, 2603.11487)
            use_ssmax=True,  # No-bias Scalable-Softmax (arXiv:2501.19399)
            use_hadasmooth=True,  # Fixed block-Hadamard pre-LM-head rotation (arXiv:2612.31016)
            use_oec=True,  # Global W_tail Output Embedding Centering (arXiv:2601.02031)
            dispersion_loss_weight=2e-3,  # Stage-1 sampled RBF dispersion loss (arXiv:2602.00217)
            use_spelling_bee=False,  # Opt-in via --spelling-bee once a real tokenizer UTF-8 byte table is wired
            engram_d_uni=32,  # engram_dim = 32 + 6*16 = 128 (100% 32/128-aligned)
            engram_pre_proj_ple=True,  # B5: pre-projection RMSNorm(W_o(GELU(W_g h) * e))
            engram_pre_coda_site=False,  # 2-site default (prevents Hy4-Flash suffix override, arXiv:2612.42002)
            engram_ema_zero_mean=True,  # Causal subtract-before-update EMA zero-mean centering
            engram_split_uni_optim=True,  # B5: engram_uni 1x LR+WD vs engram_hash Lazy-Lion
            loop_mtp_weight=0.05,  # LoopMTP-Latent d_emb-space cosine loss (arXiv:2608.03624)
        )
    )
    return d


def _finalize_v5_cfg(kwargs: dict[str, Any], overrides: dict[str, Any]) -> ModelConfig:
    kwargs.update(overrides)
    vocab_sz = int(kwargs.get("vocab_size", QWEN_VOCAB_SIZE))
    if "eot_token_id" not in overrides and kwargs.get("eot_token_id") is not None and int(kwargs["eot_token_id"]) >= vocab_sz:
        kwargs["eot_token_id"] = None
    if "engram_core_layer_idx" not in overrides:
        n_core = max(1, int(kwargs.get("n_core_layers", 1)))
        kwargs["engram_core_layer_idx"] = min(int(kwargs.get("engram_core_layer_idx", 0)), n_core - 1)
    if "nope_layer_indices" not in overrides:
        n_core = int(kwargs.get("n_core_layers", 0))
        kwargs["nope_layer_indices"] = tuple(i for i in kwargs.get("nope_layer_indices", ()) if 0 <= i < n_core)
    return ModelConfig(**kwargs)


def looped_engram_50m_v5(**overrides: Any) -> ModelConfig:
    """50M v5-Flagship Track A (2+5x4+2, dim=640, 10Q/2KV hd=64, d_ff=1536, 100% 128-aligned, 150M Engram d_e=128)."""
    v5 = _v5_arch_defaults()
    v5["nope_layer_indices"] = (4,)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v5",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=5,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=640,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1536,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=V5_ENGRAM_150M_248K_2GRAM_PRIMES,
        engram_3gram_primes=V5_ENGRAM_150M_248K_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **v5,
    )
    return _finalize_v5_cfg(kwargs, overrides)


def looped_engram_50m_v5_iso576(**overrides: Any) -> ModelConfig:
    """50M v5 Iso-Width Control (2+6x4+2, dim=576, 9Q/3KV, d_ff=1472, 150M Engram d_e=128)."""
    v5 = _v5_arch_defaults()
    v5["nope_layer_indices"] = (5,)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v5_iso576",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=6,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=576,
        n_heads=9,
        n_kv_heads=3,
        d_ff=1472,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=V5_ENGRAM_150M_248K_2GRAM_PRIMES,
        engram_3gram_primes=V5_ENGRAM_150M_248K_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **v5,
    )
    return _finalize_v5_cfg(kwargs, overrides)


def looped_engram_50m_v5_maxcap_49k(**overrides: Any) -> ModelConfig:
    """50M v5-MaxCap Track B (V=49,152 Exposure-Closure, d_emb=128, 2+5x4+2, dim=768, 6Q/2KV hd=128, d_ff=1408)."""
    v5 = _v5_arch_defaults()
    v5["nope_layer_indices"] = (4,)
    v5["eot_token_id"] = 256
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v5_maxcap_49k",
        vocab_size=49_152,
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=5,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=128,
        dim=768,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1408,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=V5_ENGRAM_150M_49K_2GRAM_PRIMES,
        engram_3gram_primes=V5_ENGRAM_150M_49K_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **v5,
    )
    return _finalize_v5_cfg(kwargs, overrides)


def looped_engram_50m_v5_maxcap_32k(**overrides: Any) -> ModelConfig:
    """50M v5-MaxCap Track B (V=32,768 Exposure-Closure, d_emb=128, 2+5x4+2, dim=768, 6Q/2KV hd=128, d_ff=1536, 100% 256-aligned)."""
    v5 = _v5_arch_defaults()
    v5["nope_layer_indices"] = (4,)
    v5["eot_token_id"] = 256
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_50m_v5_maxcap_32k",
        vocab_size=32_768,
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=5,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=128,
        dim=768,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1536,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=V5_ENGRAM_150M_32K_2GRAM_PRIMES,
        engram_3gram_primes=V5_ENGRAM_150M_32K_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=2,
        **v5,
    )
    return _finalize_v5_cfg(kwargs, overrides)


def looped_engram_100m_v5(**overrides: Any) -> ModelConfig:
    """100M v5-Flagship (2+8x4+2, dim=768, 6Q/2KV hd=128, d_ff=2304, 105.6 MiB BF16 core < 128 MiB L2/VMEM, 420M Engram d_e=128)."""
    v5 = _v5_arch_defaults()
    v5["nope_layer_indices"] = (3, 7)
    kwargs: dict[str, Any] = dict(
        variant="looped_engram_100m_v5",
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=8,
        n_coda_layers=2,
        default_num_loops=4,
        d_emb=64,
        dim=768,
        n_heads=6,
        n_kv_heads=2,
        d_ff=2304,
        use_engram=True,
        engram_d_head=16,
        engram_2gram_primes=V5_ENGRAM_420M_248K_2GRAM_PRIMES,
        engram_3gram_primes=V5_ENGRAM_420M_248K_3GRAM_PRIMES,
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=3,
        **v5,
    )
    return _finalize_v5_cfg(kwargs, overrides)
