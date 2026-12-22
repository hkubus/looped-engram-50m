"""Model configurations and iso-50M backbone presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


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
    tokenizer_name: str = QWEN_TOKENIZER_NAME

    # Initialization
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.is_looped and self.default_num_loops > self.max_loops:
            raise ValueError(
                f"default_num_loops ({self.default_num_loops}) exceeds max_loops ({self.max_loops})"
            )
        self.exit_weights = tuple(float(w) for w in self.exit_weights)
        self.engram_2gram_primes = tuple(int(p) for p in self.engram_2gram_primes)
        self.engram_3gram_primes = tuple(int(p) for p in self.engram_3gram_primes)

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def engram_dim(self) -> int:
        return (len(self.engram_2gram_primes) + len(self.engram_3gram_primes)) * self.engram_d_head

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
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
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
    else:
        raise ValueError(
            f"Unknown variant {variant!r}. Expected one of: 'plain_50m', 'looped_50m', 'looped_engram_50m'."
        )

    if overrides:
        data = cfg.to_dict()
        data.update(overrides)
        cfg = ModelConfig.from_dict(data)
    return cfg
