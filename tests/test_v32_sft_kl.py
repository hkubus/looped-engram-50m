"""CPU regression tests for v3.2 train_sft KL-anchor / preference / replay fixes.

Covers:
  - P0 kl_anchor_ref & pref_ref_model loaded from their own checkpoint config
    plus loop-slot warm-start (v_res_lambdas extension)
  - P1 student engram_dropout is not mutated to 0.0 and is preserved in saved
    checkpoint config (only the frozen ref model disables dropout)
  - P1 kl_anchor_every gates on the optimizer step and runs across ALL
    microbatches of an active step; kl_anchor_loss / weight_effective metrics
  - P1 --kl-anchor-exclude-special-tokens (default True) masking of
    <|im_end|>, <|im_start|>, <|endoftext|> targets
  - P1 deferred --fp8 load_state_dict no longer clobbers loop-slot warm-start
  - P1 _effective_lr_step ignores preset max_tokens when --max-steps > 0
  - P1 --append-replay-eos does not double-EOS raw_text or append <|im_end|>
    after <|endoftext|> on mc_replay
  - P1 over-long raw_text truncation no longer splices ids[0] onto the tail
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import train_sft
from config import ModelConfig, get_preset_config
from model import build_model


class _WordTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "\n": 6,
            "####": 7,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(16 + (h % (self.vocab_size - 16)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(i)) for i in ids)


def _tiny_v4_overrides(**extra):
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
        default_num_loops=2,
        max_loops=4,
        engram_d_head=4,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=100,
    )
    base.update(extra)
    return base


def _tiny_v4_cfg(**extra) -> ModelConfig:
    return get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides(**extra))


def _tiny_v4_model(**extra) -> nn.Module:
    cfg = _tiny_v4_cfg(**extra)
    return build_model(cfg, load_canon_from_tokenizer=False)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _sft_messages(i: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i} #### {i}"},
        ]
    }


def _save_ckpt(path: Path, model: nn.Module, cfg: ModelConfig, **extra) -> None:
    payload = {
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": 0,
        "tokens_seen": 0,
    }
    payload.update(extra)
    torch.save(payload, path)


def _make_loop_ckpt(path: Path, *, decay: float = 0.12) -> dict:
    """Save a tiny looped checkpoint with distinct v_res_lambdas slots."""
    cfg = _tiny_v4_cfg(
        max_trained_loops=2,
        max_loops=4,
        engram_dropout=0.1,
        conformal_decay_floor=decay,
    )
    model = build_model(cfg, load_canon_from_tokenizer=False)
    with torch.no_grad():
        model.v_res_lambdas.copy_(
            torch.tensor(
                [[0.11, 0.12], [0.21, 0.22], [0.31, 0.32], [0.41, 0.42]],
                dtype=model.v_res_lambdas.dtype,
            )
        )
    _save_ckpt(path, model, cfg)
    return {
        "slot1": torch.tensor([0.21, 0.22], dtype=model.v_res_lambdas.dtype),
        "slot2_orig": torch.tensor([0.31, 0.32], dtype=model.v_res_lambdas.dtype),
        "slot3_orig": torch.tensor([0.41, 0.42], dtype=model.v_res_lambdas.dtype),
        "decay": decay,
    }


def _common_sft_args(data: Path, out: Path, **overrides) -> list[str]:
    args = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only",
    ]
    for k, v in overrides.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                args.append(flag)
        else:
            args.extend([flag, str(v)])
    return args


# ---------------------------------------------------------------------------
# P0: reference config + loop-slot warm-start
# ---------------------------------------------------------------------------

def test_build_frozen_ref_model_uses_own_config_and_extends_loop_slots(tmp_path: Path):
    ckpt = tmp_path / "ref.pt"
    meta = _make_loop_ckpt(ckpt, decay=0.12)
    args = SimpleNamespace(sdpa_backend="auto", no_fused_ops=True)
    ref = train_sft._build_frozen_ref_model_from_ckpt(
        ckpt,
        device=torch.device("cpu"),
        engram_dropout=0.0,
        loop_max=4,
        args=args,
    )
    # Own checkpoint config is preserved (no student CLI decay override applied).
    assert ref.cfg.conformal_decay_floor == pytest.approx(meta["decay"])
    assert ref.cfg.engram_dropout == pytest.approx(0.0)
    assert ref.engram_table.dropout.p == pytest.approx(0.0)
    assert ref.training is False
    # Loop warm-start copied slots 2 and 3 from the last trained slot (slot 1).
    assert ref.cfg.max_trained_loops == 4
    torch.testing.assert_close(ref.v_res_lambdas[2], meta["slot1"])
    torch.testing.assert_close(ref.v_res_lambdas[3], meta["slot1"])
    torch.testing.assert_close(ref.v_res_lambdas[1], meta["slot1"])
    # Original checkpoint slots were distinct.
    assert not torch.equal(meta["slot1"], meta["slot2_orig"])
    assert not torch.equal(meta["slot1"], meta["slot3_orig"])


def test_train_sft_kl_anchor_ref_uses_own_config_and_loop_warm_start(
    tmp_path: Path, monkeypatch
):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    ckpt = tmp_path / "ref.pt"
    meta = _make_loop_ckpt(ckpt, decay=0.12)
    captured: list[dict] = []
    orig_builder = train_sft._build_frozen_ref_model_from_ckpt

    def _capture_builder(*a, **kw):
        model = orig_builder(*a, **kw)
        captured.append({"args": a, "kwargs": dict(kw), "model": model})
        return model

    monkeypatch.setattr(
        train_sft, "_build_frozen_ref_model_from_ckpt", _capture_builder
    )
    out = tmp_path / "run"
    args = train_sft.parse_args(
        _common_sft_args(data, out)
        + [
            "--ckpt", str(ckpt),
            "--kl-anchor-ckpt", str(ckpt),
            "--kl-anchor-weight", "0.1",
            "--kl-anchor-every", "1",
            "--min-loops", "2", "--max-loops", "4",
            "--conformal-decay-floor", "0.33",
            "--engram-dropout", "0.15",
        ]
    )
    train_sft.train_sft(
        args, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.15)
    )
    assert len(captured) == 1
    call = captured[0]
    assert call["kwargs"].get("cfg_override") is None
    ref = call["model"]
    assert ref.cfg.conformal_decay_floor == pytest.approx(meta["decay"])
    assert ref.cfg.max_trained_loops == 4
    torch.testing.assert_close(ref.v_res_lambdas[2], meta["slot1"])
    torch.testing.assert_close(ref.v_res_lambdas[3], meta["slot1"])
    # Student kept its configured dropout and the saved config preserves it.
    final = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert final["config"]["engram_dropout"] == pytest.approx(0.15)
    assert final["config"]["max_trained_loops"] == 4


def test_train_sft_pref_dpo_ref_uses_own_config_and_loop_warm_start(
    tmp_path: Path, monkeypatch
):
    tok = _WordTokenizer()
    pref_data = _write_jsonl(
        tmp_path / "pref.jsonl",
        [{"prompt": "q one", "chosen": "good answer", "rejected": "bad answer"}],
    )
    ckpt = tmp_path / "ref.pt"
    meta = _make_loop_ckpt(ckpt, decay=0.12)
    captured: list[dict] = []
    orig_builder = train_sft._build_frozen_ref_model_from_ckpt

    def _capture_builder(*a, **kw):
        model = orig_builder(*a, **kw)
        captured.append({"args": a, "kwargs": dict(kw), "model": model})
        return model

    monkeypatch.setattr(
        train_sft, "_build_frozen_ref_model_from_ckpt", _capture_builder
    )
    # Record whether the policy (not ref) is in train mode with dropout active.
    policy_states: list[dict] = []
    orig_logprob = train_sft._completion_logprobs_from_model

    def _capture_logprob(model, *a, **kw):
        raw = train_sft.unwrap_model(model)
        table = getattr(raw, "engram_table", None)
        dropout = getattr(table, "dropout", None) if table is not None else None
        policy_states.append(
            {
                "training": bool(raw.training),
                "p": float(dropout.p) if dropout is not None else None,
                "dropout_training": (
                    bool(dropout.training) if dropout is not None else None
                ),
            }
        )
        return orig_logprob(model, *a, **kw)

    monkeypatch.setattr(
        train_sft, "_completion_logprobs_from_model", _capture_logprob
    )
    out = tmp_path / "dpo"
    args = train_sft.parse_args(
        _common_sft_args(pref_data, out)
        + [
            "--pref-mode", "dpo",
            "--pref-ref-ckpt", str(ckpt),
            "--min-loops", "2", "--max-loops", "4",
            "--conformal-decay-floor", "0.33",
            "--engram-dropout", "0.2",
        ]
    )
    train_sft.train_sft(
        args, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.2)
    )
    assert len(captured) == 1
    call = captured[0]
    assert call["kwargs"].get("cfg_override") is None
    ref = call["model"]
    assert ref.cfg.conformal_decay_floor == pytest.approx(meta["decay"])
    assert ref.cfg.max_trained_loops == 4
    assert ref.cfg.engram_dropout == pytest.approx(0.0)
    assert ref.engram_table.dropout.p == pytest.approx(0.0)
    assert ref.training is False
    torch.testing.assert_close(ref.v_res_lambdas[2], meta["slot1"])
    torch.testing.assert_close(ref.v_res_lambdas[3], meta["slot1"])

    # Student dropout stayed active (training mode, configured p) and is saved.
    assert any(
        s["training"] and s["dropout_training"] and s["p"] == pytest.approx(0.2)
        for s in policy_states
    ), policy_states
    final = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert final["config"]["engram_dropout"] == pytest.approx(0.2)
    assert final["pref_meta"]["student_dropout"] == pytest.approx(0.2)
    assert final["pref_meta"]["ref_dropout"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# P1: student engram_dropout mutation / checkpoint persistence
# ---------------------------------------------------------------------------

def test_kl_anchor_keeps_student_dropout_active_and_ref_disabled(
    tmp_path: Path, monkeypatch
):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    ckpt = tmp_path / "ref.pt"
    _make_loop_ckpt(ckpt, decay=0.0)
    seen: list[dict] = []
    orig_kl = train_sft.compute_kl_anchor_loss

    def _capture_kl(model, ref_model, *a, **kw):
        raw = train_sft.unwrap_model(model)
        raw_ref = train_sft.unwrap_model(ref_model)
        seen.append(
            {
                "student_training": bool(raw.training),
                "student_p": float(raw.engram_table.dropout.p),
                "student_dropout_training": bool(raw.engram_table.dropout.training),
                "student_cfg_dropout": float(raw.cfg.engram_dropout),
                "ref_training": bool(raw_ref.training),
                "ref_p": float(raw_ref.engram_table.dropout.p),
                "ref_cfg_dropout": float(raw_ref.cfg.engram_dropout),
            }
        )
        return orig_kl(model, ref_model, *a, **kw)

    monkeypatch.setattr(train_sft, "compute_kl_anchor_loss", _capture_kl)
    out = tmp_path / "run"
    args = train_sft.parse_args(
        _common_sft_args(data, out)
        + [
            "--ckpt", str(ckpt),
            "--kl-anchor-ckpt", str(ckpt),
            "--kl-anchor-weight", "0.1",
            "--kl-anchor-every", "1",
            "--min-loops", "2", "--max-loops", "2",
            "--engram-dropout", "0.15",
        ]
    )
    train_sft.train_sft(
        args, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.15)
    )
    assert seen, "KL anchor was not invoked"
    for s in seen:
        assert s["student_training"] is True
        assert s["student_dropout_training"] is True
        assert s["student_p"] == pytest.approx(0.15)
        assert s["student_cfg_dropout"] == pytest.approx(0.15)
        assert s["ref_training"] is False
        assert s["ref_p"] == pytest.approx(0.0)
        assert s["ref_cfg_dropout"] == pytest.approx(0.0)
    final = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert final["config"]["engram_dropout"] == pytest.approx(0.15)
    assert final["kl_anchor_meta"]["student_dropout"] == pytest.approx(0.15)
    assert final["kl_anchor_meta"]["ref_dropout"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# P1: kl_anchor_every optimizer-step gating and metrics
# ---------------------------------------------------------------------------

def test_kl_anchor_every_gates_on_optimizer_step_and_normalizes_metrics(
    tmp_path: Path, monkeypatch
):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(12)])
    ckpt = tmp_path / "ref.pt"
    _make_loop_ckpt(ckpt, decay=0.12)
    calls: list[dict] = []

    def _fake_kl(model, ref_model, x, y, hidden, quad, **kw):
        calls.append({"x_shape": tuple(x.shape), "kw": kw})
        return torch.tensor(2.0, dtype=torch.float32, device=hidden.device)

    monkeypatch.setattr(train_sft, "compute_kl_anchor_loss", _fake_kl)
    out = tmp_path / "run"
    args = train_sft.parse_args(
        _common_sft_args(data, out)
        + [
            "--ckpt", str(ckpt),
            "--kl-anchor-ckpt", str(ckpt),
            "--kl-anchor-weight", "0.1",
            "--kl-anchor-every", "2",
            "--min-loops", "2", "--max-loops", "2",
            "--grad-accum", "3",
            "--max-steps", "4",
        ]
    )
    train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    rows = [
        json.loads(line)
        for line in (out / "metrics_sft.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    # Active optimizer steps 2 and 4 only; every microbatch (3) of those steps
    # contributes KL (2 active steps * 3 microbatches = 6 calls).
    assert len(calls) == 6
    for r in rows:
        if r["step"] % 2 == 0:
            # Constant 2.0 anchor across all active microbatches normalizes to
            # 2.0 regardless of bucket weights (old code logged ~mb_weight * 2).
            assert r["kl_anchor_loss"] == pytest.approx(2.0, abs=1e-4)
            assert r["kl_anchor_weight_effective"] == pytest.approx(0.2, abs=1e-4)
        else:
            assert r["kl_anchor_loss"] == pytest.approx(0.0, abs=1e-4)
            assert r["kl_anchor_weight_effective"] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# P1: KL-anchor special token masking CLI flag
# ---------------------------------------------------------------------------

def test_kl_anchor_exclude_special_tokens_flag_and_masking(tmp_path: Path, monkeypatch):
    assert train_sft.parse_args([]).kl_anchor_exclude_special_tokens is True
    assert (
        train_sft.parse_args(
            ["--no-kl-anchor-exclude-special-tokens"]
        ).kl_anchor_exclude_special_tokens
        is False
    )

    # Direct masking: special-token-only targets produce exactly zero KL when
    # excluded, and mixed targets drop the special-token contribution.
    torch.manual_seed(0)
    student = _tiny_v4_model()
    ref = _tiny_v4_model()
    ref.load_state_dict(student.state_dict())
    with torch.no_grad():
        ref.tok_emb.weight.add_(0.2)
    student.train()
    ref.eval()
    x = torch.randint(5, 100, (1, 8))
    y_special = torch.tensor([[3, 0, 2, 3, 3, 0, 2, 3]], dtype=torch.long)
    out_s = student(
        x, targets=y_special, num_loops=2, deep_supervision="final_only",
        return_final_hidden=True,
    )
    loss_special_without = train_sft.compute_kl_anchor_loss(
        student, ref, x, y_special, out_s.final_hidden,
        getattr(out_s, "final_quad_hidden", None),
        num_loops=2, top_k=64, mode="forward", chunk_size=64,
    )
    loss_special_with = train_sft.compute_kl_anchor_loss(
        student, ref, x, y_special, out_s.final_hidden,
        getattr(out_s, "final_quad_hidden", None),
        num_loops=2, top_k=64, mode="forward", chunk_size=64,
        exclude_special_token_ids=(0, 2, 3),
    )
    assert float(loss_special_without.detach()) > 0.0
    assert float(loss_special_with.detach()) == pytest.approx(0.0, abs=1e-7)

    y_mix = torch.tensor([[10, 3, 11, 0, 12, 2, 13, 3]], dtype=torch.long)
    out_m = student(
        x, targets=y_mix, num_loops=2, deep_supervision="final_only",
        return_final_hidden=True,
    )
    loss_mix_without = train_sft.compute_kl_anchor_loss(
        student, ref, x, y_mix, out_m.final_hidden,
        getattr(out_m, "final_quad_hidden", None),
        num_loops=2, top_k=64, mode="forward", chunk_size=64,
    )
    loss_mix_with = train_sft.compute_kl_anchor_loss(
        student, ref, x, y_mix, out_m.final_hidden,
        getattr(out_m, "final_quad_hidden", None),
        num_loops=2, top_k=64, mode="forward", chunk_size=64,
        exclude_special_token_ids=(0, 2, 3),
    )
    y_masked = y_mix.clone()
    y_masked[0, [1, 3, 5, 7]] = -100
    loss_masked = train_sft.compute_kl_anchor_loss(
        student, ref, x, y_masked, out_m.final_hidden,
        getattr(out_m, "final_quad_hidden", None),
        num_loops=2, top_k=64, mode="forward", chunk_size=64,
    )
    assert float(loss_mix_with.detach()) == pytest.approx(
        float(loss_masked.detach()), abs=1e-6
    )
    assert float(loss_mix_without.detach()) != pytest.approx(
        float(loss_masked.detach()), abs=1e-6
    )

    # End-to-end flag wiring: train_sft resolves tokenizer special ids and
    # forwards them (or opts out) to compute_kl_anchor_loss.
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    ckpt = tmp_path / "ref.pt"
    _make_loop_ckpt(ckpt, decay=0.0)
    captured: list[dict] = []

    def _fake_kl(model, ref_model, x, y, hidden, quad, **kw):
        captured.append(dict(kw))
        return torch.tensor(0.0, dtype=torch.float32, device=hidden.device)

    monkeypatch.setattr(train_sft, "compute_kl_anchor_loss", _fake_kl)
    base = [
        "--ckpt", str(ckpt),
        "--kl-anchor-ckpt", str(ckpt),
        "--kl-anchor-weight", "0.1",
        "--kl-anchor-every", "1",
        "--min-loops", "2", "--max-loops", "2",
    ]
    out_on = tmp_path / "on"
    args_on = train_sft.parse_args(
        _common_sft_args(data, out_on) + base
    )
    train_sft.train_sft(args_on, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert captured
    kw_on = captured[-1]
    assert kw_on["exclude_special_tokens"] is True
    assert set(kw_on["exclude_special_token_ids"]) == {0, 2, 3}

    captured.clear()
    out_off = tmp_path / "off"
    args_off = train_sft.parse_args(
        _common_sft_args(data, out_off)
        + base
        + ["--no-kl-anchor-exclude-special-tokens"]
    )
    train_sft.train_sft(args_off, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert captured
    kw_off = captured[-1]
    assert kw_off["exclude_special_tokens"] is False
    assert kw_off["exclude_special_token_ids"] is None
    final_off = torch.load(
        out_off / "ckpt_final.pt", map_location="cpu", weights_only=False
    )
    assert final_off["kl_anchor_meta"]["exclude_special_tokens"] is False


# ---------------------------------------------------------------------------
# P1: deferred --fp8 load_state_dict must not clobber loop warm-start
# ---------------------------------------------------------------------------

def test_fp8_deferred_load_preserves_loop_slot_warm_start(tmp_path: Path, monkeypatch):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    ckpt = tmp_path / "init.pt"
    meta = _make_loop_ckpt(ckpt, decay=0.0)
    monkeypatch.setattr(
        train_sft,
        "apply_fp8_training",
        lambda *a, **k: {"converted": 0, "skipped": 0},
    )
    monkeypatch.setattr(train_sft, "refresh_fp8_weights", lambda *a, **k: 0)
    out = tmp_path / "fp8"
    args = train_sft.parse_args(
        _common_sft_args(data, out)
        + [
            "--ckpt", str(ckpt),
            "--fp8",
            "--min-loops", "2", "--max-loops", "4",
            "--lr", "0.0",
        ]
    )
    train_sft.train_sft(
        args, tokenizer=tok, model_overrides=_tiny_v4_overrides()
    )
    final = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert final["config"]["max_trained_loops"] == 4
    sd = final["model_state_dict"]
    key = next(k for k in sd if k.endswith("v_res_lambdas"))
    lam = sd[key].float()
    torch.testing.assert_close(lam[2], meta["slot1"])
    torch.testing.assert_close(lam[3], meta["slot1"])
    # The deferred load must not have restored the checkpoint's old slots.
    assert not torch.allclose(lam[2], meta["slot2_orig"])
    assert not torch.allclose(lam[3], meta["slot3_orig"])


# ---------------------------------------------------------------------------
# P1: _effective_lr_step with --max-steps > 0
# ---------------------------------------------------------------------------

def test_effective_lr_step_respects_max_steps_over_preset_max_tokens(tmp_path: Path):
    # With max_steps > 0 the token budget must not force the final LR step.
    assert (
        train_sft._effective_lr_step(
            1, 10, tokens_after_step=10_000_000, max_tokens=10_000_000, max_steps=10
        )
        == 1
    )
    # Without max_steps (max_tokens budget active) token progress still wins.
    assert (
        train_sft._effective_lr_step(
            1, 10, tokens_after_step=10_000_000, max_tokens=10_000_000, max_steps=0
        )
        == 9
    )

    # End-to-end: explicit --max-steps budget with a tiny preset --max-tokens
    # must not decay WSD from step 1.
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(8)])
    out = tmp_path / "wsd"
    args = train_sft.parse_args(
        _common_sft_args(data, out)
        + [
            "--max-steps", "5",
            "--max-tokens", "10",
            "--lr-schedule", "wsd",
            "--lr", "1e-5",
            "--min-lr-ratio", "0.05",
            "--warmup-frac", "0.2",
            "--decay-frac", "0.2",
        ]
    )
    train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    rows = [
        json.loads(line)
        for line in (out / "metrics_sft.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 5
    assert rows[0]["lr"] == pytest.approx(1e-5, rel=1e-5)
    assert rows[-1]["lr"] == pytest.approx(1e-5 * 0.05, rel=1e-4)


# ---------------------------------------------------------------------------
# P1: --append-replay-eos and over-long raw_text truncation
# ---------------------------------------------------------------------------

def test_append_replay_eos_single_stop_and_no_im_end_after_endoftext():
    tok = _WordTokenizer()
    # raw_text already ending <|endoftext|> is not double-EOSed.
    ids_eos, mask_eos = train_sft.encode_sft_record(
        {"raw_text": "alpha beta <|endoftext|>"}, tok, append_replay_eos=True
    )
    assert ids_eos.count(0) == 1
    assert ids_eos[-1] == 0 and mask_eos[-1] is True
    assert mask_eos[0] is False
    # raw_text without EOS gets exactly one supervised <|endoftext|>.
    ids_plain, mask_plain = train_sft.encode_sft_record(
        {"raw_text": "alpha beta"}, tok, append_replay_eos=True
    )
    assert ids_plain[-1] == 0 and ids_plain.count(0) == 1
    assert mask_plain[-1] is True
    # mc_replay completion already ending <|endoftext|> must not get <|im_end|>.
    ids_mc, mask_mc = train_sft.encode_sft_record(
        {"raw_prompt": "Question: what?", "raw_completion": " 4 <|endoftext|>"},
        tok,
        append_replay_eos=True,
    )
    base_ids, _ = train_sft.encode_sft_record(
        {"raw_prompt": "Question: what?", "raw_completion": " 4 <|endoftext|>"},
        tok,
        append_replay_eos=False,
    )
    assert ids_mc == base_ids
    assert ids_mc[-1] == 0
    assert 3 not in ids_mc  # no <|im_end|> appended after <|endoftext|>
    assert mask_mc[-1] is True
    # mc_replay completion already ending <|im_end|> is not double-stopped.
    ids_mc2, _ = train_sft.encode_sft_record(
        {"raw_prompt": "Q:", "raw_completion": "answer <|im_end|>"},
        tok,
        append_replay_eos=True,
    )
    assert ids_mc2[-1] == 3 and ids_mc2.count(3) == 1
    # Generic mc_replay still gets one supervised <|im_end|>.
    ids_mc3, mask_mc3 = train_sft.encode_sft_record(
        {"raw_prompt": "Q:", "raw_completion": "answer"},
        tok,
        append_replay_eos=True,
    )
    assert ids_mc3[-1] == 3 and ids_mc3.count(3) == 1
    assert mask_mc3[-1] is True


def test_overlong_raw_text_truncation_does_not_splice_ids0_onto_tail():
    ids = list(range(1, 101))
    mask = [False] + [True] * 99
    chunk_len = 8
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids,
        mask,
        chunk_len,
        im_start_id=248045,
        im_end_id=248046,
        newline_ids=[248047],
    )
    assert len(out_ids) == chunk_len
    assert out_ids == ids[-chunk_len:]
    assert out_ids != [ids[0]] + ids[-(chunk_len - 1):]
    assert out_mask[0] is False
    assert all(out_mask[1:])

    # End-to-end through pack_sft_sequences: block tokens are the pure tail.
    blocks = list(
        train_sft.pack_sft_sequences(
            [(ids, mask)],
            seq_len=8,
            separator_id=0,
            pad_id=0,
            im_start_id=248045,
        )
    )
    assert len(blocks) == 1
    x, y = blocks[0]
    chunk_len_pack = 9
    tail = ids[-chunk_len_pack:]
    assert x.tolist() == tail[:-1]
    assert y.tolist() == tail[1:]
    assert int((y != -100).sum().item()) == chunk_len_pack - 1
