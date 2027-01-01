"""Regression tests for torch.compile + non-reentrant loop checkpoint tracing.

Root cause (PyTorch <= 2.14, e.g. Colab torch 2.14.0): under
``torch.compile(model, dynamic=True)``, Python float sources such as
``RMSNorm.eps`` / ``EngramPLESite.loop_depth_decay`` are unspecialized via
``VariableBuilder.wrap_symfloat`` into tensor/symfloat proxies cached
frame-wide. When the first read happens inside a ``torch.utils.checkpoint``
HOP body (``grad_checkpoint_mode="loop"`` wraps ``_run_core_loop`` once per R)
the cached ``.item()`` proxy belongs to that subgraph; the next sibling per-R
checkpoint reuses it and fails lifting through the parent chain to root:

    AssertionError: lift_tracked_freevar_to_input should not be called on root
    SubgraphTracer

(pytorch#193194, upstream fix pytorch#193254). The fix keeps config scalars as
plain Python floats/ints and specializes floats for SFT/pretrain/KD compile
(``torch._dynamo.config.specialize_float = True``) while retaining dynamic
tensor shapes, so the loop checkpoint traces with zero graph breaks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model as model_mod  # noqa: E402
import train_sft  # noqa: E402
from config import get_preset_config  # noqa: E402
from model import build_model  # noqa: E402
from engram import EngramPLESite  # noqa: E402


def _tiny_v4_cfg(**extra):
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=4,
        engram_d_head=4,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.1,
        engram_conv_kernel=1,
        engram_in_core=True,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        eot_token_id=3,
        use_fused_ops=True,
    )
    base.update(extra)
    return get_preset_config("looped_engram_50m_v4", **base)


def _tiny_v4_model(**extra):
    cfg = _tiny_v4_cfg(**extra)
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.train()
    return model, cfg


def _fwd_kw():
    return dict(
        targets=None,
        num_loops=4,
        deep_supervision="stochastic",
        aux_exit=torch.tensor(1),
        aux_exit_weight=0.1,
        aux_self_distill_weight=0.0,
        loopcd_mode="none",
        loopcd_alpha=0.0,
    )


def test_config_and_norm_eps_are_plain_python_float():
    """Checkpoint configs / module state must expose eps as a plain float."""
    model, cfg = _tiny_v4_model(norm_eps=torch.tensor(1e-6))
    assert type(cfg.norm_eps) is float
    assert type(cfg.engram_loop_depth_decay) is float
    eps_modules = [m for m in model.modules() if hasattr(m, "eps")]
    assert eps_modules, "expected RMSNorm modules with eps attribute"
    for mod in eps_modules:
        assert type(mod.eps) is float, f"{type(mod).__name__}.eps is {type(mod.eps)}"
        assert not isinstance(mod.eps, torch.Tensor)
    for mod in model.modules():
        if isinstance(mod, EngramPLESite):
            assert type(mod.loop_depth_decay) is float
    assert not any("eps" in name for name, _ in model.named_buffers())

    # Also prove the fused norm-canon kernel receives real Python scalars at
    # runtime in the core residual path (not 0-d tensors).
    seen: dict[str, list[type]] = {}
    orig = model_mod.fused_norm_canon_k4

    def spy(*args, **kwargs):
        for key in ("post_eps", "olt_eps", "norm_eps"):
            if key in kwargs:
                seen.setdefault(key, []).append(type(kwargs[key]))
        return orig(*args, **kwargs)

    model_mod.fused_norm_canon_k4 = spy
    try:
        model.set_grad_checkpointing("none")
        x = torch.tensor([[0, 3, 1, 2, 3, 4, 3, 5]])
        out = model(x, targets=x)
        out.loss.backward()
    finally:
        model_mod.fused_norm_canon_k4 = orig
    assert seen.get("norm_eps"), "fused_norm_canon_k4 path was not exercised"
    for key, types in seen.items():
        assert all(t is float for t in types), f"{key} got non-float types {types}"


def test_compile_specialize_float_version_policy():
    """2.14 needs float specialization; 2.16 must keep the runtime default (False)."""
    assert train_sft._should_specialize_compile_float("2.14.0") is True
    assert train_sft._should_specialize_compile_float("2.14.0+cu124") is True
    assert train_sft._should_specialize_compile_float("2.13.1") is True
    assert train_sft._should_specialize_compile_float("2.15.0") is False
    assert train_sft._should_specialize_compile_float("2.16.0+cu132") is False
    assert train_sft._should_specialize_compile_float("2.17.0") is False
    assert train_sft._should_specialize_compile_float("unknown") is False


def test_compile_dynamic_loop_checkpoint_forward_backward_no_dynamo_error():
    """Exact dynamic=True + grad_checkpoint_mode='loop' fwd+bwd on tiny 50m_v4."""
    model, cfg = _tiny_v4_model()
    assert cfg.use_canon_ac is True
    assert model.core[0].use_fused_ops is True
    assert model.core[0].canon_a is not None
    model.set_grad_checkpointing("loop")
    assert model.grad_checkpoint_mode == "loop"

    old_specialize = torch._dynamo.config.specialize_float
    old_specialize_expected = train_sft._should_specialize_compile_float()
    try:
        # _compile_sft_model (the real Stage 3a path) applies the version-aware
        # float-specialization policy before compiling.
        torch._dynamo.config.specialize_float = not old_specialize_expected
        compiled = train_sft._compile_sft_model(
            model, SimpleNamespace(pack=False, compile_mode="default")
        )
        assert torch._dynamo.config.specialize_float is old_specialize_expected

        for seq_len in (8, 12):
            x = torch.randint(0, 256, (1, seq_len))
            # Guarantee an EOT token so eot_bitmask -> fused_norm_canon_k4 fires.
            x[0, 1] = 3
            kw = _fwd_kw()
            kw["targets"] = x
            # Kernel arithmetic is fp32 on CPU; cast the model inputs/params path
            # through the regular bf16-independent CPU path (default fp32).
            out = compiled(x, **kw)
            assert out.loss is not None
            assert torch.isfinite(out.loss)
            model.zero_grad(set_to_none=True)
            out.loss.backward()
            grads = [p.grad for p in model.parameters() if p.requires_grad]
            assert grads and any(g is not None for g in grads)
            assert all(g is None or torch.isfinite(g).all() for g in grads)

        # Fresh model: fullgraph=True must trace the same checkpointed forward
        # with zero graph breaks (and backward through the checkpoint HOP).
        model2, _ = _tiny_v4_model()
        model2.set_grad_checkpointing("loop")
        full = torch.compile(model2, dynamic=True, fullgraph=True)
        x = torch.randint(0, 256, (1, 8))
        x[0, 1] = 3
        kw = _fwd_kw()
        kw["targets"] = x
        out = full(x, **kw)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert any(p.grad is not None for p in model2.parameters() if p.requires_grad)
    finally:
        torch._dynamo.config.specialize_float = old_specialize
        torch._dynamo.reset()
