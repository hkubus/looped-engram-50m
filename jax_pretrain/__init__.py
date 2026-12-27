"""Pure JAX + Optax Stage 1 pretraining package for Kaggle TPU v5e-8.

Part of the Stage 1 pretraining port described in ``docs/JAX_TPU_PORT_HANDOFF.md``.
The existing PyTorch files in the repo root are never modified by this package.

Submodules are exported lazily (PEP 562 ``__getattr__``) so that
``import jax_pretrain`` never eagerly imports JAX, Optax, or PyTorch:

- ``model``         -- functional LoopedTransformer port (flat FP32 param pytree
                       whose keys match the PyTorch ``state_dict`` exactly)
- ``losses``        -- rematted chunked CE + z-loss + multi-exit deep supervision
- ``optim``         -- Optax MuonAdamW (Newton-Schulz 5) + WSD/cosine LR schedules
- ``engram_cpu``    -- CPU Engram hash/sign precomputation (bit-exact vs engram.py)
- ``checkpoint``    -- JAX <-> PyTorch ``.pt`` conversion, atomic save/load,
                       cp.hkub.us upload/resume (torch imported lazily inside functions)
- ``data``          -- streaming .bin/.bin.zst multi-domain loader + CPU prefetcher
- ``train_tpu``     -- Stage 1 training driver CLI (jit + NamedSharding, no pmap)
- ``kaggle_runner`` -- thin Kaggle notebook entrypoint (secrets, deps, smoke test)
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_SUBMODULES = (
    "model",
    "losses",
    "optim",
    "engram_cpu",
    "checkpoint",
    "data",
    "train_tpu",
    "kaggle_runner",
    "plan",
)

__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULES))
