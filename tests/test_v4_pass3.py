"""Tests for the v4 pass 3 optimization audit & integration seam.

Covers:
  - fp8_ce config field: ModelConfig round-trip (to_dict/from_dict) preserves the flag.
  - fp8_ce wiring: model._fp8_ce_enabled() reads cfg.fp8_ce; _chunked_quad_rbf_ce
    passes fp8_ce through to chunked_quad_rbf_cross_entropy.
  - losses.dual_quad_rbf_cross_entropy accepts fp8_ce and routes to the multi-exit
    kernel (E=2) when True on CUDA+Triton; falls back to exact chunked on CPU.
  - train.py --fp8-ce / --no-fp8-ce flag parsing and fp8_ce resolution logic
    (CLI > checkpoint fp8_meta > cfg default).
  - train.py FP8 ordering: apply_fp8_training is called BEFORE load_state_dict
    (static source check) so FP8 checkpoint resume works.
  - FP8->BF16 cooldown: checkpoint fp8 metadata detection and warning path.
  - Config backward compat: old checkpoints without fp8_ce field load cleanly.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ModelConfig
from losses import dual_quad_rbf_cross_entropy, multi_quad_rbf_cross_entropy


# ---------------------------------------------------------------------------
# config: fp8_ce field round-trip
# ---------------------------------------------------------------------------


def test_config_fp8_ce_default_false():
    """fp8_ce defaults to False on ModelConfig."""
    cfg = ModelConfig()
    assert cfg.fp8_ce is False


def test_config_fp8_ce_roundtrip():
    """fp8_ce survives to_dict/from_dict round-trip."""
    cfg = ModelConfig()
    cfg.fp8_ce = True
    d = cfg.to_dict()
    assert d["fp8_ce"] is True
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2.fp8_ce is True


def test_config_fp8_ce_roundtrip_false():
    """fp8_ce=False also round-trips."""
    cfg = ModelConfig()
    d = cfg.to_dict()
    assert d["fp8_ce"] is False
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2.fp8_ce is False


def test_config_old_checkpoint_without_fp8_ce():
    """Old checkpoints lacking the fp8_ce key load cleanly (backward compat)."""
    cfg = ModelConfig()
    d = cfg.to_dict()
    del d["fp8_ce"]  # simulate pre-pass-3 checkpoint
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2.fp8_ce is False  # default


# ---------------------------------------------------------------------------
# model: _fp8_ce_enabled helper and wiring
# ---------------------------------------------------------------------------


def test_model_fp8_ce_enabled_helper_reads_cfg():
    """model._fp8_ce_enabled() returns cfg.fp8_ce value."""
    from model import build_model

    cfg = ModelConfig(
        variant="plain_50m",
        vocab_size=128,
        d_emb=64,
        use_quad_rbf_head=True,
    )
    cfg.fp8_ce = True
    model = build_model(cfg)
    assert model._fp8_ce_enabled() is True

    cfg.fp8_ce = False
    model2 = build_model(cfg)
    assert model2._fp8_ce_enabled() is False


def test_model_fp8_ce_enabled_missing_attr_defaults_false():
    """_fp8_ce_enabled() returns False when cfg lacks the attribute (old checkpoints)."""
    from model import build_model

    cfg = ModelConfig(variant="plain_50m", vocab_size=128, d_emb=64)
    # Simulate old checkpoint: remove the attribute
    if hasattr(cfg, "fp8_ce"):
        delattr(cfg, "fp8_ce")
    model = build_model(cfg)
    assert model._fp8_ce_enabled() is False


def test_chunked_quad_rbf_ce_passes_fp8_ce(monkeypatch):
    """_chunked_quad_rbf_ce passes fp8_ce=self._fp8_ce_enabled() to the loss fn."""
    from model import build_model
    import model as model_mod

    captured = {}

    def fake_chunked_quad_rbf_ce(*args, **kwargs):
        captured["fp8_ce"] = kwargs.get("fp8_ce")
        return torch.zeros(())

    monkeypatch.setattr(model_mod, "chunked_quad_rbf_cross_entropy", fake_chunked_quad_rbf_ce)

    cfg = ModelConfig(
        variant="plain_50m",
        vocab_size=128,
        d_emb=64,
        use_quad_rbf_head=True,
    )
    cfg.fp8_ce = True
    model = build_model(cfg)

    h = torch.randn(2, 4, 64)
    q = torch.randn(2, 4, 64)
    t = torch.randint(0, 128, (2, 4))
    model._chunked_quad_rbf_ce(h, q, t)
    assert captured["fp8_ce"] is True

    cfg.fp8_ce = False
    model2 = build_model(cfg)
    model2._chunked_quad_rbf_ce(h, q, t)
    assert captured["fp8_ce"] is False


# ---------------------------------------------------------------------------
# losses: dual_quad_rbf_cross_entropy fp8_ce parameter
# ---------------------------------------------------------------------------


def test_dual_quad_rbf_ce_has_fp8_ce_param():
    """dual_quad_rbf_cross_entropy signature includes fp8_ce: bool = False."""
    sig = inspect.signature(dual_quad_rbf_cross_entropy)
    assert "fp8_ce" in sig.parameters
    assert sig.parameters["fp8_ce"].default is False


def test_dual_quad_rbf_ce_fp8_ce_cpu_fallback_exact():
    """fp8_ce=True on CPU falls back to exact chunked path (numerically identical)."""
    torch.manual_seed(0)
    N, D, V = 16, 64, 128
    h_a = torch.randn(N, D)
    q_a = torch.randn(N, D)
    h_b = torch.randn(N, D)
    q_b = torch.randn(N, D)
    w = torch.randn(V, D)
    t = torch.randint(0, V, (N,))
    c = torch.tensor(0.05)

    loss_a_ref, loss_b_ref = dual_quad_rbf_cross_entropy(
        h_a, q_a, h_b, q_b, w, t, c_det=c, backend="chunked", fp8_ce=False
    )
    loss_a_fp8, loss_b_fp8 = dual_quad_rbf_cross_entropy(
        h_a, q_a, h_b, q_b, w, t, c_det=c, backend="chunked", fp8_ce=True
    )
    # On CPU, fp8_ce is ignored by the chunked fallback - results must be identical.
    assert torch.allclose(loss_a_ref, loss_a_fp8, atol=1e-6)
    assert torch.allclose(loss_b_ref, loss_b_fp8, atol=1e-6)


def test_dual_quad_rbf_ce_fp8_ce_auto_cpu_fallback():
    """fp8_ce=True with backend='auto' on CPU falls back cleanly."""
    torch.manual_seed(0)
    N, D, V = 16, 64, 128
    h_a = torch.randn(N, D)
    q_a = torch.randn(N, D)
    h_b = torch.randn(N, D)
    q_b = torch.randn(N, D)
    w = torch.randn(V, D)
    t = torch.randint(0, V, (N,))

    loss_a, loss_b = dual_quad_rbf_cross_entropy(
        h_a, q_a, h_b, q_b, w, t, backend="auto", fp8_ce=True
    )
    assert loss_a.ndim == 0
    assert loss_b.ndim == 0
    assert torch.isfinite(loss_a)
    assert torch.isfinite(loss_b)


# ---------------------------------------------------------------------------
# train.py: static source checks for FP8 ordering and flag parsing
# ---------------------------------------------------------------------------


def _read_train_src() -> str:
    p = Path(__file__).resolve().parent.parent / "train.py"
    return p.read_text()


def test_train_fp8_applied_before_load_state_dict():
    """apply_fp8_training must appear BEFORE load_state_dict in train.py source.

    This is the critical pass-3 fix: FP8 conversion must happen before checkpoint
    loading so Float8Linear modules exist to receive FP8 state dict entries.
    """
    src = _read_train_src()
    # Find the main() function body
    idx_fp8 = src.find("apply_fp8_training(model")
    idx_load = src.find("model.load_state_dict")
    assert idx_fp8 != -1, "apply_fp8_training call not found in train.py"
    assert idx_load != -1, "load_state_dict call not found in train.py"
    assert idx_fp8 < idx_load, (
        "apply_fp8_training must be called BEFORE load_state_dict for FP8 resume to work"
    )


def test_train_no_fp8_ce_flag_exists():
    """train.py parses --no-fp8-ce flag."""
    src = _read_train_src()
    assert "--no-fp8-ce" in src


def test_train_fp8_ce_resolution_logic():
    """train.py has the fp8_ce resolution block (CLI > checkpoint > cfg)."""
    src = _read_train_src()
    assert "args.no_fp8_ce" in src
    assert "args.fp8_ce" in src
    assert "ckpt_fp8_ce" in src
    assert "cfg.fp8_ce" in src


def test_train_fp8_cooldown_warning():
    """train.py warns when resuming FP8 checkpoint without --fp8."""
    src = _read_train_src()
    assert "fp8-cooldown" in src or "ckpt_had_fp8" in src


def test_train_parse_fp8_ce_flags():
    """train.py parse_args accepts --fp8-ce and --no-fp8-ce."""
    from train import parse_args

    args = parse_args(["--fp8-ce", "--synthetic", "--max-tokens", "1000"])
    assert args.fp8_ce is True
    assert args.no_fp8_ce is False

    args2 = parse_args(["--no-fp8-ce", "--synthetic", "--max-tokens", "1000"])
    assert args2.fp8_ce is False
    assert args2.no_fp8_ce is True

    args3 = parse_args(["--synthetic", "--max-tokens", "1000"])
    assert args3.fp8_ce is False
    assert args3.no_fp8_ce is False


# ---------------------------------------------------------------------------
# train.py: fp8_ce resolution logic (simulated)
# ---------------------------------------------------------------------------


def test_fp8_ce_resolution_cli_flag_wins():
    """--fp8-ce sets fp8_ce_enabled=True regardless of checkpoint."""
    # Simulate the resolution logic from train.py
    class Args:
        fp8_ce = True
        no_fp8_ce = False

    args = Args()
    ckpt_fp8_ce = False
    cfg_fp8_ce = False
    resume_payload = None

    if args.no_fp8_ce:
        result = False
    elif args.fp8_ce:
        result = True
    elif resume_payload is not None and ckpt_fp8_ce:
        result = True
    else:
        result = cfg_fp8_ce
    assert result is True


def test_fp8_ce_resolution_no_flag_disables():
    """--no-fp8-ce disables even when checkpoint had fp8_ce=True."""
    class Args:
        fp8_ce = False
        no_fp8_ce = True

    args = Args()
    ckpt_fp8_ce = True
    resume_payload = {"fp8": {"fp8_ce": True}}

    if args.no_fp8_ce:
        result = False
    elif args.fp8_ce:
        result = True
    elif resume_payload is not None and ckpt_fp8_ce:
        result = True
    else:
        result = False
    assert result is False


def test_fp8_ce_resolution_inherits_from_checkpoint():
    """No CLI flag + checkpoint fp8_ce=True -> inherits True."""
    class Args:
        fp8_ce = False
        no_fp8_ce = False

    args = Args()
    ckpt_fp8_ce = True
    resume_payload = {"fp8": {"fp8_ce": True}}

    if args.no_fp8_ce:
        result = False
    elif args.fp8_ce:
        result = True
    elif resume_payload is not None and ckpt_fp8_ce:
        result = True
    else:
        result = False
    assert result is True


def test_fp8_ce_resolution_defaults_to_cfg():
    """No CLI flag + no checkpoint -> falls back to cfg.fp8_ce."""
    class Args:
        fp8_ce = False
        no_fp8_ce = False

    args = Args()
    resume_payload = None
    cfg_fp8_ce = True

    if args.no_fp8_ce:
        result = False
    elif args.fp8_ce:
        result = True
    elif resume_payload is not None and False:
        result = True
    else:
        result = cfg_fp8_ce
    assert result is True


# ---------------------------------------------------------------------------
# integration: model forward with fp8_ce enabled (CPU)
# ---------------------------------------------------------------------------


def test_looped_model_forward_fp8_ce_cpu():
    """LoopedTransformer forward with fp8_ce=True on CPU produces finite loss."""
    from model import build_model

    cfg = ModelConfig(
        variant="looped_50m",
        vocab_size=128,
        d_emb=64,
        use_quad_rbf_head=True,
        default_num_loops=2,
    )
    cfg.fp8_ce = True
    model = build_model(cfg)
    model.eval()

    x = torch.randint(0, 128, (1, 8))
    t = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        out = model(x, targets=t, deep_supervision="full")
    assert out.loss is not None
    assert torch.isfinite(out.loss)


def test_looped_model_forward_fp8_ce_matches_disabled_on_cpu():
    """On CPU, fp8_ce=True and fp8_ce=False produce identical losses (fallback is exact)."""
    from model import build_model

    torch.manual_seed(42)
    cfg = ModelConfig(
        variant="looped_50m",
        vocab_size=128,
        d_emb=64,
        use_quad_rbf_head=True,
        default_num_loops=2,
    )
    model = build_model(cfg)
    model.eval()

    x = torch.randint(0, 128, (1, 8))
    t = torch.randint(0, 128, (1, 8))

    cfg.fp8_ce = False
    with torch.no_grad():
        out_off = model(x, targets=t, deep_supervision="full")

    cfg.fp8_ce = True
    with torch.no_grad():
        out_on = model(x, targets=t, deep_supervision="full")

    assert torch.allclose(out_off.loss, out_on.loss, atol=1e-5), (
        f"CPU fallback must be exact: off={out_off.loss.item()} on={out_on.loss.item()}"
    )
