"""Model configurations and iso-50M backbone presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Optional


QWEN_VOCAB_SIZE = 248_320
QWEN_TOKENIZER_NAME = "Qwen/Qwen3.6-35B-A3B"
QWEN_FALLBACK_TOKENIZER_NAME = "Qwen/Qwen3.5-0.8B"
QWEN_EOT_TOKEN_ID = 248_044       # <|endoftext|> (pad & pretrain doc separator)
QWEN_IM_START_TOKEN_ID = 248_045  # <|im_start|>
QWEN_IM_END_TOKEN_ID = 248_046    # <|im_end|> (ChatML EOS)

# Verified prime table sizes for Engram 2-gram (K=4) and 3-gram (K=4) heads.
# Total rows = 6,250,272; with d_head=16 -> 100,004,352 (~100.00M) sparse lookup params.
DEFAULT_ENGRAM_2GRAM_PRIMES = (500_009, 500_029, 500_041, 500_057)
DEFAULT_ENGRAM_3GRAM_PRIMES = (1_062_511, 1_062_521, 1_062_547, 1_062_557)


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
    engram_freq_mask_tau: int = 8  # Forking (arXiv:2610.00394) replay masking threshold on engram_hash

    # Initialization
    init_std: float = 0.02

    def __post_init__(self) -> None:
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

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def engram_dim(self) -> int:
        n_heads = (
            len(self.engram_2gram_primes)
            + len(self.engram_3gram_primes)
            + (1 if self.engram_1gram else 0)
        )
        return n_heads * self.engram_d_head

    @property
    def effective_layers(self) -> int:
        if not self.is_looped:
            return self.n_layers
        return self.n_prelude_layers + self.n_core_layers * self.default_num_loops + self.n_coda_layers

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exit_weights"] = list(self.exit_weights)
        d["engram_2gram_primes"] = list(self.engram_2gram_primes)
        d["engram_3gram_primes"] = list(self.engram_3gram_primes)
        d["nope_layer_indices"] = list(self.nope_layer_indices)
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
    else:
        raise ValueError(
            f"Unknown variant {variant!r}. Expected one of: 'plain_50m', 'looped_50m', "
            "'looped_engram_50m', 'looped_engram_50m_v15', 'looped_engram_100m_v2b', "
            "'looped_engram_100m_v2c', 'looped_engram_50m_v4', 'looped_engram_100m_v4'."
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
