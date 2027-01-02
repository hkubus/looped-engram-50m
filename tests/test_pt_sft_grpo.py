"""Unit/regression tests for posttrain-opt-30 SFT/GRPO/optim/model upgrades.

CPU-only, single-process, tiny models. Covers:
  - optim.py embedding split / vocab_bias / loop_ctrl / legacy Engram PLE routing
  - model.py smooth exit weights, LoopCD 'mid', doc_boundary_token_ids, aux weight,
    self-distill KL, CUDAGraphDecodeRunner dirty flag, prefix-shared KV prefill
  - train_sft.py L2-SP / KL anchors, DPO/SimPO/ORPO losses, EMA shadow, data_state
    validation/epoch wrap, replay EOS, strict torch load, unified non-finite skip,
    metrics fields, aux cadence/self-distill, LoopCD, doc-mask pack, resume provenance,
    prefetch join, _turn_header_len, warmup/decay validation
  - train_grpo.py resume ref preservation, loop-cost inversion guard, exact tier
    sampling, family weights/histogram, chat-anchor normalization/T=1, overlong
    per-row caps, strict JSONL targets, NaN reward guard, finish cadence, sampler
    device fallback, prefix-share parity, per-R eval, CLI/checkpoint hygiene
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import pickle
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import optim  # noqa: E402
import train_grpo  # noqa: E402
import train_sft  # noqa: E402
from config import ModelConfig  # noqa: E402
from model import (  # noqa: E402
    CUDAGraphDecodeRunner,
    LoopedKVCache,
    ModelOutput,
    build_model,
)


# ---------------------------------------------------------------------------
# Shared tiny helpers
# ---------------------------------------------------------------------------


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


def _tiny_v4_model(**extra):
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides(**extra))
    return build_model(cfg, load_canon_from_tokenizer=False)


def _tiny_looped_v2_model():
    cfg = ModelConfig(
        variant="looped_engram_50m",
        vocab_size=256,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        is_looped=True,
        use_engram=True,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        engram_core_layer_idx=0,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=4,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=100,
    )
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
            {"role": "assistant", "content": " ".join(f"w{j}" for j in range(4 + i % 5)) + f" #### {i}"},
        ]
    }


def _save_tiny_ckpt(path: Path, model: nn.Module, cfg: ModelConfig, **extra) -> None:
    payload = {
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": 0,
        "tokens_seen": 0,
    }
    payload.update(extra)
    torch.save(payload, path)


# ---------------------------------------------------------------------------
# 1. optim.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_optim_embed_split_vocab_bias_wd_and_loop_ctrl_groups(opt_name):
    m = _tiny_v4_model()
    lr = 1e-5
    opt = optim.build_optimizer(
        m,
        optimizer_name=opt_name,
        lr=lr,
        muon_lr=2e-4,
        weight_decay=0.02,
        muon_weight_decay=0.01,
        engram_lr_mult=0.0,
        embed_lr_mult=0.15,
        engram_ple_lr_mult=0.1,
        loop_ctrl_lr_mult=0.25,
    )
    id2name = {id(p): n for n, p in m.named_parameters()}
    labels = {}
    groups = {}
    for g in opt.param_groups:
        groups[g["name"]] = g
        for p in g["params"]:
            n = id2name[id(p)]
            assert n not in labels, f"{n} present in two groups"
            labels[n] = g["name"]

    assert {n for n, g in labels.items() if g == "embed_no_decay"} == {
        "tok_emb.weight",
        "vocab_bias",
    }
    assert groups["embed_no_decay"]["weight_decay"] == 0.0
    assert groups["embed_no_decay"]["lr"] == pytest.approx(lr * 0.15)
    assert {n for n, g in labels.items() if g == "embed_decay"} == {
        "emb_proj_in.weight",
        "emb_proj_out_quad.weight",
    }
    assert groups["embed_decay"]["weight_decay"] == pytest.approx(0.02)
    assert groups["embed_decay"]["lr"] == pytest.approx(lr * 0.15)

    assert "loop_ctrl" in groups
    loop_members = {n for n, g in labels.items() if g == "loop_ctrl"}
    assert loop_members
    assert all(
        n.startswith("step_cond.")
        or "delta_gate_" in n
        or "delta_erasure_logit" in n
        or "delta_loop_scale" in n
        or "v_res_lambdas" in n
        or n.startswith(("loop_step_emb.", "loop_attn_scales", "loop_ffn_scales"))
        or "loop_gate_bias" in n
        or "loop_gate_temp" in n
        for n in loop_members
    )
    assert "step_cond.decay_raw" in loop_members or any(
        n.startswith("step_cond.") for n in loop_members
    )
    assert "core.0.delta_loop_scale" in loop_members
    assert "core.0.delta_gate_down.weight" in loop_members
    assert groups["loop_ctrl"]["lr"] == pytest.approx(lr * 0.25)
    assert groups["loop_ctrl"]["weight_decay"] == 0.0

    ple_members = {n for n, g in labels.items() if g == "engram_ple"}
    assert len(ple_members) == 12
    assert len(labels) == sum(1 for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_optim_legacy_engram_core_gate_not_matched_as_ple(opt_name):
    m = _tiny_looped_v2_model()
    assert type(m.engram_core_gate).__name__ == "EngramGate"
    opt = optim.build_optimizer(
        m,
        optimizer_name=opt_name,
        lr=1e-5,
        muon_lr=2e-4,
        engram_lr_mult=0.0,
        engram_ple_lr_mult=0.1,
    )
    labels = {id(p): g["name"] for g in opt.param_groups for p in g["params"]}
    legacy_gate_params = [n for n, _ in m.engram_core_gate.named_parameters()]
    assert legacy_gate_params
    assert all(
        labels[id(p)] != "engram_ple"
        for n, p in m.engram_core_gate.named_parameters()
        if n in legacy_gate_params
    )


# ---------------------------------------------------------------------------
# 2. model.py
# ---------------------------------------------------------------------------


def test_model_exit_weights_smooth_scaling():
    m = _tiny_v4_model()
    assert m.cfg.exit_weights == (0.0, 0.15, 0.30, 0.55)
    w4 = m._get_exit_weights(4)
    assert w4 == pytest.approx([0.0, 0.15, 0.30, 0.55])
    w8 = m._get_exit_weights(8)
    assert len(w8) == 8 and sum(w8) == pytest.approx(1.0)
    assert w8[0] == 0.0
    assert all(w8[i] <= w8[i + 1] + 1e-12 for i in range(len(w8) - 1))
    # Old geometric fallback gave w[1]/w[7] = 2/128 ~= 0.0156 vs this smooth profile.
    assert w8[1] > 0.02 and w8[1] / w8[7] > 0.05
    w3 = m._get_exit_weights(3)
    assert len(w3) == 3 and sum(w3) == pytest.approx(1.0) and w3[0] == 0.0
    # r_min_sup zeros leading exits before normalization.
    m.cfg.r_min_sup = 1
    wr = m._get_exit_weights(4)
    assert wr[0] == 0.0 and sum(wr) == pytest.approx(1.0)
    assert m._get_exit_weights(1) == [1.0]


def test_model_loopcd_mid_anchor_and_explicit_doc_boundary():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.eval()
    x = torch.randint(5, 100, (1, 6))
    with torch.no_grad():
        out_mid = m(
            x, num_loops=4, return_logits=True,
            loopcd_mode="logits", loopcd_early_loop="mid", loopcd_alpha=0.5,
        ).logits
        out_exp = m(
            x, num_loops=4, return_logits=True,
            loopcd_mode="logits", loopcd_early_loop=3, loopcd_alpha=0.5,
        ).logits
    torch.testing.assert_close(out_mid, out_exp, atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        out_mid6 = m(
            x, num_loops=6, return_logits=True,
            loopcd_mode="logits", loopcd_early_loop="mid", loopcd_alpha=0.5,
        ).logits
        out_exp6 = m(
            x, num_loops=6, return_logits=True,
            loopcd_mode="logits", loopcd_early_loop=4, loopcd_alpha=0.5,
        ).logits
    torch.testing.assert_close(out_mid6, out_exp6, atol=1e-6, rtol=1e-6)

    # Explicit doc_boundary_token_ids override the cfg EOT set for doc masking.
    m_doc = _tiny_v4_model(
        use_eot_doc_mask=True, use_engram=False, eot_token_id=100, eot_token_ids=(100,)
    )
    m_doc.eval()
    xa = torch.tensor([[10, 11, 0, 12, 13]])
    xb = torch.tensor([[20, 21, 0, 12, 13]])
    with torch.no_grad():
        la = m_doc(
            xa, num_loops=2, return_logits=True, doc_boundary_token_ids=(0,)
        ).logits
        lb = m_doc(
            xb, num_loops=2, return_logits=True, doc_boundary_token_ids=(0,)
        ).logits
    # Post-boundary positions (3,4) must not attend across the explicit boundary.
    torch.testing.assert_close(la[:, 3:], lb[:, 3:], atol=1e-6, rtol=1e-6)


def test_model_aux_exit_weight_and_self_distill_kl():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    x = torch.randint(5, 100, (1, 8))
    y = torch.randint(5, 100, (1, 8))
    o_hi = m(
        x, targets=y, num_loops=4, deep_supervision="stochastic",
        aux_exit=1, aux_exit_weight=0.3,
    )
    o_lo = m(
        x, targets=y, num_loops=4, deep_supervision="stochastic",
        aux_exit=1, aux_exit_weight=0.1,
    )
    o_off = m(
        x, targets=y, num_loops=4, deep_supervision="stochastic",
        aux_exit=-1, aux_exit_weight=0.1,
    )
    assert float(o_hi.loss.detach()) != pytest.approx(float(o_lo.loss.detach()))
    assert float(o_lo.loss.detach()) != pytest.approx(float(o_off.loss.detach()))

    o_sd = m(
        x, targets=y, num_loops=4, deep_supervision="stochastic",
        aux_exit=1, aux_exit_weight=0.1, aux_self_distill_weight=0.2,
    )
    assert o_sd.self_distill_loss is not None
    assert bool(o_sd.self_distill_loss.requires_grad)
    assert float(o_sd.self_distill_loss.detach()) > 0.0
    assert float(o_sd.loss.detach()) > float(o_lo.loss.detach())


def test_model_runner_dirty_flag_skips_redundant_per_token_sync():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.eval()
    runner = CUDAGraphDecodeRunner(m, enabled=False, max_seq_len=64)
    runner.prefill(torch.randint(5, 50, (2, 5)), max_new_tokens=4, num_loops=2)
    assert runner._weights_dirty is False
    calls = {"ptrs": 0, "quad": 0}
    orig_ptrs = runner._snapshot_weight_ptrs
    orig_quad = runner._sync_entry_quad_h2

    def _ptrs():
        calls["ptrs"] += 1
        return orig_ptrs()

    def _quad(*a, **k):
        calls["quad"] += 1
        return orig_quad(*a, **k)

    runner._snapshot_weight_ptrs = _ptrs
    runner._sync_entry_quad_h2 = _quad
    tok = torch.randint(5, 50, (2, 1))
    runner.decode_step(tok)
    runner.decode_step(tok)
    assert calls == {"ptrs": 0, "quad": 0}
    runner.sync_weights()
    assert calls["ptrs"] == 1
    calls["ptrs"] = 0
    runner.decode_step(tok)
    assert calls["ptrs"] == 0
    # Dirtying forces a refresh on next decode.
    runner._weights_dirty = True
    runner.decode_step(tok)
    assert calls["ptrs"] == 1


# ---------------------------------------------------------------------------
# 3. train_sft.py anti-forgetting / preference / loop-aux / hygiene
# ---------------------------------------------------------------------------


def test_sft_l2_sp_anchor_gradient_exact():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.cfg.engram_version = 4
    # Freeze engram table like SFT default.
    for p in m.engram_table.parameters():
        p.requires_grad_(False)
    anchor_sd = {k: v.clone() for k, v in m.state_dict().items()}
    anchor_sd["tok_emb.weight"] = anchor_sd["tok_emb.weight"] + 0.5
    snap = train_sft.build_l2_sp_anchor_snapshot(m, anchor_sd)
    assert "engram_table.engram_hash.weight" not in snap
    assert "tok_emb.weight" in snap
    for p in m.parameters():
        if p.requires_grad and p.grad is None:
            p.grad = torch.ones_like(p)
    lam = 0.25
    p0_tok = snap["tok_emb.weight"].clone()
    before = m.tok_emb.weight.detach().clone()
    n = train_sft.apply_l2_sp_anchor_grad(m, snap, lam)
    assert n > 0
    expected = torch.ones_like(before) + 2.0 * lam * (before - p0_tok)
    torch.testing.assert_close(m.tok_emb.weight.grad, expected, atol=1e-6, rtol=1e-6)
    assert m.engram_table.engram_hash.weight.grad is None


def test_sft_kl_anchor_loss_identical_zero_and_perturbed_positive():
    torch.manual_seed(0)
    student = _tiny_v4_model()
    ref = _tiny_v4_model()
    ref.load_state_dict(student.state_dict())
    student.train()
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    x = torch.randint(5, 100, (1, 8))
    y = torch.randint(5, 100, (1, 8))
    out = student(
        x, targets=y, num_loops=2, deep_supervision="final_only",
        return_final_hidden=True,
    )
    loss_same = train_sft.compute_kl_anchor_loss(
        student, ref, x, y, out.final_hidden, getattr(out, "final_quad_hidden", None),
        num_loops=2, top_k=256, mode="forward", chunk_size=64,
    )
    assert float(loss_same) == pytest.approx(0.0, abs=1e-5)
    with torch.no_grad():
        ref.tok_emb.weight.add_(0.2)
    for mode in ("forward", "reverse", "jsd"):
        for p in student.parameters():
            p.grad = None
        loss = train_sft.compute_kl_anchor_loss(
            student, ref, x, y, out.final_hidden, getattr(out, "final_quad_hidden", None),
            num_loops=2, top_k=256, mode=mode, chunk_size=64,
        )
        assert bool(loss.requires_grad)
        assert float(loss.detach()) > 0.0
        assert math.isfinite(float(loss.detach()))


def test_sft_preference_losses_math_parity():
    beta, gamma = 0.1, 0.5
    lp_w = torch.tensor(-1.0)
    lp_l = torch.tensor(-2.0)
    ref_w = torch.tensor(-1.2)
    ref_l = torch.tensor(-1.5)
    margin = (lp_w - ref_w) - (lp_l - ref_l)
    expected_dpo = -torch.nn.functional.logsigmoid(beta * margin)
    torch.testing.assert_close(
        train_sft.dpo_loss(lp_w, lp_l, ref_w, ref_l, beta=beta), expected_dpo
    )

    mean_w = lp_w / 4.0
    mean_l = lp_l / 5.0
    expected_simpo = -torch.nn.functional.logsigmoid(beta * (mean_w - mean_l) - gamma)
    torch.testing.assert_close(
        train_sft.simpo_loss(lp_w, lp_l, beta=beta, gamma=gamma, chosen_len=4, rejected_len=5),
        expected_simpo,
    )
    # Optional SFT regularizer.
    expected_simpo_sft = expected_simpo + 0.2 * (-mean_w)
    torch.testing.assert_close(
        train_sft.simpo_loss(
            lp_w, lp_l, beta=beta, gamma=gamma, chosen_len=4, rejected_len=5, sft_weight=0.2
        ),
        expected_simpo_sft,
    )

    eps = 1e-6
    odds_w = mean_w - torch.log(1.0 - torch.exp(mean_w))
    odds_l = mean_l - torch.log(1.0 - torch.exp(mean_l))
    expected_orpo = -mean_w + 0.1 * (
        -torch.nn.functional.logsigmoid(0.1 * (odds_w - odds_l))
    )
    torch.testing.assert_close(
        train_sft.orpo_loss(
            lp_w, lp_l, beta=0.1, sft_weight=1.0, pref_weight=0.1,
            chosen_len=4, rejected_len=5,
        ),
        expected_orpo,
    )


def test_sft_pref_record_encoding_and_pref_smoke(tmp_path: Path):
    tok = _WordTokenizer()
    rec = {"prompt": "what is two plus two", "chosen": "it is four", "rejected": "it is five"}
    enc = train_sft.encode_preference_record(rec, tok, max_seq_len=8)
    assert enc is not None
    assert enc["chosen_ids"][-1] == 3  # <|im_end|>
    assert enc["rejected_ids"][-1] == 3
    assert enc["prompt_ids"][-1] == tok.encode("assistant\n")[-1]

    pref = _write_jsonl(tmp_path / "pref.jsonl", [rec])
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(pref),
        "--out-dir", str(tmp_path / "pref_run"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "48", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--pref-mode", "simpo", "--pref-beta", "0.1", "--pref-sft-weight", "0.0",
    ])
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["steps"] == 1
    rec_metrics = json.loads(
        (tmp_path / "pref_run" / "metrics_sft.jsonl").read_text().splitlines()[0]
    )
    assert rec_metrics["pref_mode"] == "simpo"
    assert rec_metrics["sft_loss"] == pytest.approx(0.974, abs=0.05)


def test_sft_data_state_validation_epoch_wrap_and_prefetch_join(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    st = train_sft.PackedSFTStream(
        tokenizer=tok, seq_len=48, batch_size=1, jsonl_path=str(data),
        seed=1, prefetch_batches=0, grad_accum=2,
    )
    try:
        for _ in range(5):
            st.next_batch()
        snap = st.state_dict()
        assert snap["batch_size"] == 1
        assert snap["seq_len"] == 48
        assert snap["grad_accum"] == 2
        assert snap["epoch"] >= 1  # JSONL wrap increments epoch

        # Mismatched resume shape fails loudly.
        st_bad = train_sft.PackedSFTStream(
            tokenizer=tok, seq_len=48, batch_size=2, jsonl_path=str(data),
            seed=1, prefetch_batches=0,
        )
        with pytest.raises(ValueError, match="batch_size"):
            st_bad.load_state_dict(snap)
        st_bad.close()
        # Legacy snapshot missing keys warns loudly.
        legacy = {"batches_yielded": 0, "seed": 1, "pack": False}
        st_leg = train_sft.PackedSFTStream(
            tokenizer=tok, seq_len=48, batch_size=1, jsonl_path=str(data),
            seed=1, prefetch_batches=0, grad_accum=2,
        )
        with pytest.warns(RuntimeWarning, match="missing"):
            st_leg.load_state_dict(legacy)
        st_leg.close()
    finally:
        st.close()

    # Prefetch close waits for the worker (no abandoned duplicate worker race).
    orig_prod = train_sft.PackedSFTStream._produce_batch_unlocked

    def _slow_prod(self):
        time.sleep(0.05)
        return orig_prod(self)

    train_sft.PackedSFTStream._produce_batch_unlocked = _slow_prod  # type: ignore[method-assign]
    try:
        st_pf = train_sft.PackedSFTStream(
            tokenizer=tok, seq_len=48, batch_size=1, jsonl_path=str(data),
            seed=1, prefetch_batches=1, grad_accum=1,
        )
        t0 = time.time()
        st_pf.close()
        assert st_pf._prefetch_thread is None
        assert time.time() - t0 >= 0.04
        st_pf.load_state_dict({"batches_yielded": 0, "seed": 1, "pack": False})
        st_pf.close()
    finally:
        train_sft.PackedSFTStream._produce_batch_unlocked = orig_prod  # type: ignore[method-assign]


def test_sft_append_replay_eos_engram_dropout_default_and_strict_load(tmp_path: Path, monkeypatch):
    tok = _WordTokenizer()
    ids, mask = train_sft.encode_sft_record(
        {"raw_text": "hello world"}, tok, append_replay_eos=True
    )
    assert ids[-1] == 0 and mask[-1] is True
    ids_mc, mask_mc = train_sft.encode_sft_record(
        {"raw_prompt": "q", "raw_completion": "answer"}, tok, append_replay_eos=True
    )
    assert ids_mc[-1] == 3 and mask_mc[-1] is True
    # Disabled keeps legacy behavior (no appended token).
    ids_off, _ = train_sft.encode_sft_record({"raw_text": "hello world"}, tok)
    assert ids_off[-1] != 0 or len(ids_off) == len(ids) - 1

    assert train_sft.parse_args([]).engram_dropout is None
    assert train_sft.parse_args(["--engram-dropout", "0.0"]).engram_dropout == 0.0

    # strict torch load re-raises instead of falling back to pickle execution.
    p = tmp_path / "bad.pt"
    p.write_bytes(b"not a torch file")
    orig_load = torch.load

    def _boom(path, map_location=None, weights_only=True):
        if weights_only:
            raise pickle.UnpicklingError("simulated")
        return "fallback"

    monkeypatch.setattr(torch, "load", _boom)
    with pytest.raises(pickle.UnpicklingError):
        train_sft._safe_torch_load(p, strict=True)
    with pytest.warns(RuntimeWarning, match="weights_only=True"):
        assert train_sft._safe_torch_load(p, strict=False) == "fallback"
    monkeypatch.setattr(torch, "load", orig_load)


def test_sft_metrics_ema_aux_and_loopcd_and_doc_mask_pack(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(8)])
    out = tmp_path / "run"
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "2", "--log-every", "1",
        "--save-every", "2", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "4", "--lr", "1e-5",
        "--deep-supervision", "stochastic", "--aux-exit-every", "1",
        "--aux-exit-weight", "0.1", "--aux-self-distill-weight", "0.05",
        "--ema-decay", "0.9",
        "--loopcd-mode", "logits", "--loopcd-alpha", "0.5", "--loopcd-early-loop", "mid",
        "--conformal-decay-floor", "0.07", "--engram-pre-coda-loop-decay", "0.0",
    ])
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["steps"] == 2
    rows = [json.loads(x) for x in (out / "metrics_sft.jsonl").read_text().splitlines()]
    for key in (
        "grad_norm", "clip_coef", "epoch", "aux_exit", "group_lrs",
        "exit_losses", "sft_step_skipped",
    ):
        assert key in rows[0]
    assert rows[0]["aux_exit"] >= 0
    assert isinstance(rows[0]["group_lrs"], dict) and rows[0]["group_lrs"]
    ckpt = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt["ema_decay"] == pytest.approx(0.9)
    assert ckpt["config"]["conformal_decay_floor"] == pytest.approx(0.07)
    assert ckpt["config"]["engram_pre_coda_loop_decay"] == pytest.approx(0.0)
    assert isinstance(ckpt["ema_state_dict"], dict) and ckpt["ema_state_dict"]
    assert "engram_table.engram_hash.weight" not in ckpt["ema_state_dict"]
    # EMA shadow differs from live weights after 2 steps.
    assert not torch.equal(
        ckpt["ema_state_dict"]["tok_emb.weight"].float(),
        ckpt["model_state_dict"]["tok_emb.weight"].float(),
    )

    # --pack + --use-eot-doc-mask runs and explicit boundaries must include separator.
    args_dm = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(tmp_path / "dm"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "2",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only", "--pack", "--use-eot-doc-mask",
    ])
    res_dm = train_sft.train_sft(
        args_dm, tokenizer=tok, model_overrides=_tiny_v4_overrides()
    )
    assert res_dm["steps"] == 1
    args_bad = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(tmp_path / "dm_bad"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "2",
        "--grad-accum", "1", "--max-steps", "1", "--prefetch-batches", "0",
        "--deep-supervision", "final_only", "--pack", "--use-eot-doc-mask",
        "--doc-boundary-token-ids", "99",
    ])
    with pytest.raises(ValueError, match="pack separator"):
        train_sft.train_sft(args_bad, tokenizer=tok, model_overrides=_tiny_v4_overrides())


def test_sft_nonfinite_step_skips_optimizer_and_tokens(tmp_path: Path, monkeypatch):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides())
    init_model = build_model(cfg, load_canon_from_tokenizer=False)
    init_state = {k: v.clone() for k, v in init_model.state_dict().items()}
    ckpt_path = tmp_path / "init.pt"
    _save_tiny_ckpt(ckpt_path, init_model, cfg)
    out = tmp_path / "skip_run"
    args = train_sft.parse_args([
        "--ckpt", str(ckpt_path), "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only",
    ])
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _nan_clip(*a, **k):
        return torch.tensor(float("nan"))

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _nan_clip)
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", orig_clip)
    assert res["tokens_seen"] == 0
    rows = [json.loads(x) for x in (out / "metrics_sft.jsonl").read_text().splitlines()]
    assert rows[0]["sft_step_skipped"] is True
    final = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    for k, v in init_state.items():
        assert torch.equal(final["model_state_dict"][k].cpu(), v.cpu()), f"{k} changed on skipped step"


def test_sft_compile_guard_aux_default_and_anchor_wiring(tmp_path: Path):
    a = train_sft.parse_args([])
    assert a.aux_exit_every == 1 and a.aux_exit_weight == pytest.approx(0.1)
    assert a.loopcd_mode == "none" and a.use_eot_doc_mask is False
    assert a.strict_torch_load is False and a.append_replay_eos is False
    args = train_sft.parse_args(["--no-pack", "--compile-mode", "reduce-overhead"])
    with pytest.warns(UserWarning, match="disabling inductor CUDA graphs"):
        mode, dynamic = train_sft._resolve_sft_compile_config(args)
    assert mode == "default" and dynamic is True
    args2 = train_sft.parse_args(["--no-pack", "--compile-mode", "max-autotune"])
    with pytest.warns(UserWarning):
        mode2, dyn2 = train_sft._resolve_sft_compile_config(args2)
    assert mode2 == "max-autotune-no-cudagraphs" and dyn2 is True
    assert train_sft._resolve_sft_compile_config(
        train_sft.parse_args(["--pack", "--compile-mode", "reduce-overhead"])
    ) == ("reduce-overhead", None)

    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides())
    init_model = build_model(cfg, load_canon_from_tokenizer=False)
    ckpt = tmp_path / "anchor.pt"
    _save_tiny_ckpt(ckpt, init_model, cfg)
    args3 = train_sft.parse_args([
        "--ckpt", str(ckpt), "--sft-data", str(data), "--out-dir", str(tmp_path / "l2"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only",
        "--l2-sp-lambda", "0.05", "--anchor-ckpt", str(ckpt),
        "--kl-anchor-ckpt", str(ckpt), "--kl-anchor-weight", "0.1",
        "--kl-anchor-every", "1", "--kl-anchor-mode", "forward", "--kl-anchor-top-k", "32",
    ])
    res = train_sft.train_sft(args3, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["steps"] == 1
    rows = [json.loads(x) for x in (tmp_path / "l2" / "metrics_sft.jsonl").read_text().splitlines()]
    assert rows[0]["sft_loss"] > 0.0 and math.isfinite(rows[0]["grad_norm"])


def test_sft_turn_header_search_bound_and_warmup_validation():
    IM, IE, NL = 2, 999_999, 999_998
    header = [IM] + list(range(30, 42)) + [NL]  # newline past old s+8 bound
    pred = header + [50, 51, IE, NL]
    asst = [IM, 60, NL] + [70, 71, 72, IE, NL]
    ids = pred + asst
    mask = [False] * len(pred) + [False, False, False, True, True, True, True, False]
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids, mask, chunk_len=len(asst) + 17,
        im_start_id=IM, im_end_id=IE, newline_ids=[NL], first_turn_role="user",
    )
    assert out_ids and out_ids[: len(header)] == header
    assert any(out_mask)

    with pytest.raises(SystemExit):
        train_sft.parse_args(["--warmup-frac", "1.2"])
    with pytest.raises(SystemExit):
        train_sft.parse_args(["--decay-frac", "-0.1"])
    with pytest.raises(SystemExit):
        train_sft.parse_args(["--warmup-frac", "0.6", "--decay-frac", "0.6"])
    with pytest.raises(SystemExit):
        train_sft.parse_args(["--aux-exit-every", "0"])
    ws, ds = train_sft._resolve_lr_steps(2, 0.05, 0.20)
    assert ws >= 1 and ds >= 1


def test_sft_init_from_provenance_preserved_on_resume(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides())
    init_model = build_model(cfg, load_canon_from_tokenizer=False)
    src_ckpt = tmp_path / "src.pt"
    _save_tiny_ckpt(src_ckpt, init_model, cfg, step=7, tokens_seen=123)
    out = tmp_path / "run"
    common = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--log-every", "1", "--save-every", "0",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only",
    ]
    args = train_sft.parse_args(
        ["--ckpt", str(src_ckpt), "--max-steps", "1"] + common
    )
    train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ckpt1 = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt1["init_from"]["ckpt"] == str(src_ckpt)
    args2 = train_sft.parse_args(
        ["--resume", "auto", "--max-steps", "2"] + common
    )
    train_sft.train_sft(args2, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ckpt2 = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt2["init_from"] == ckpt1["init_from"]


# ---------------------------------------------------------------------------
# 4. train_grpo.py
# ---------------------------------------------------------------------------


def test_grpo_cli_defaults_and_validations():
    a = train_grpo.parse_args([])
    assert a.finish_check_every == 4
    assert a.prefix_share_prefill is False
    assert a.decode_max_entries == 32
    assert a.decode_max_kv_bytes is None
    assert a.embed_lr_mult == pytest.approx(0.15)
    assert a.engram_ple_lr_mult == pytest.approx(0.1)
    assert a.loop_ctrl_lr_mult == pytest.approx(1.0)
    assert a.ema_decay == pytest.approx(0.0)
    assert a.grad_checkpoint_mode == "none"
    assert a.eval_loops == "0"
    assert train_grpo.parse_args(["--grad-checkpoint-mode", "powlu"]).grad_checkpoint_mode == "powlu"
    assert train_grpo.parse_args(["--ckpt-mode", "powlu"]).grad_checkpoint_mode == "powlu"
    assert train_grpo.parse_args(["--finish-check-every", "8"]).finish_check_every == 8
    assert train_grpo.parse_args(["--prefix-share-prefill"]).prefix_share_prefill is True
    assert train_grpo.parse_args(["--decode-max-entries", "8"]).decode_max_entries == 8
    assert train_grpo.parse_args(["--decode-max-kv-bytes", "1234"]).decode_max_kv_bytes == 1234
    assert train_grpo._parse_eval_loops("4,6,8", default_loop=4) == [4, 6, 8]
    assert train_grpo._parse_eval_loops("0", default_loop=6) == [6]

    with pytest.warns(RuntimeWarning, match="clamping"):
        assert train_grpo.parse_args(["--max-new-tokens", "4", "--max-think-tokens", "10"]).max_think_tokens == 4
    with pytest.raises(ValueError):
        train_grpo.parse_args([
            "--max-new-tokens", "4", "--max-think-tokens", "10", "--think-mode", "required",
        ])
    with pytest.warns(RuntimeWarning, match="logprob-chunk-size"):
        assert train_grpo.parse_args(["--logprob-chunk-size", "2048"]).logprob_chunk_size == 512
    with pytest.warns(RuntimeWarning, match="fp8-ce"):
        train_grpo.parse_args(["--fp8-ce"])
    with pytest.raises(SystemExit):
        train_grpo.parse_args(["--warmup-frac", "1.5"])
    with pytest.raises(SystemExit):
        train_grpo.parse_args(["--decay-frac", "0.7", "--warmup-frac", "0.5"])
    with pytest.raises(ValueError, match="inverts correctness"):
        train_grpo.parse_args([
            "--mixed-r-groups", "--mixed-r-values", "4,6,8",
            "--loop-cost-coef", "0.2",
        ])


def test_grpo_loop_cost_guard_and_exact_tier_sampling(tmp_path: Path):
    train_grpo.validate_loop_cost_coef(0.05, 8, format_bonus=0.15, max_length_penalty=0.05)
    with pytest.raises(ValueError, match="inverts correctness"):
        train_grpo.validate_loop_cost_coef(0.15, 8, format_bonus=0.15, max_length_penalty=0.05)
    train_grpo.validate_loop_cost_coef(0.0, 100)

    rows = []
    for i in range(30):
        tier = (i % 3) + 1
        rows.append({
            "question": f"What is {i} plus 1?",
            "target": str(i + 1),
            "eval_task": "gsm8k",
            "tier": tier,
            "source": f"fam{tier}",
        })
    p = _write_jsonl(tmp_path / "pool.jsonl", rows)
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(p), jsonl_prob=1.0,
        use_curriculum=True, seed=7,
    )
    assert len(pool.jsonl_prompts) == 30
    # Force tier weights heavily toward tier 3; exact sampling must not let tiers
    # 1/2 leak in (old p.tier <= picked_tier dilution).
    sampled = [
        pool.sample(1, step_frac=0.9, tier_weight_mod=lambda w: (0.0, 0.0, 1.0))[0]
        for _ in range(40)
    ]
    assert all(pr.tier == 3 for pr in sampled)

    # Nearest populated fallback when exact tier is empty.
    p1 = _write_jsonl(tmp_path / "pool1.jsonl", [rows[0]])
    pool1 = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(p1), jsonl_prob=1.0, seed=1,
    )
    out = pool1.sample(5, step_frac=0.9, tier_weight_mod=lambda w: (0.0, 0.0, 1.0))
    assert len(out) == 5 and all(pr.tier == 1 for pr in out)

    # Flat JSONL explicit targets are strictly normalized (no last-number rewrite).
    flat_rows = [
        {"question": "q1", "target": "1/2", "eval_task": "gsm8k"},
        {"question": "q2", "target": "10^2", "eval_task": "gsm8k"},
        {"question": "q3", "target": "3 + 4", "eval_task": "gsm8k"},
        {"question": "q4", "target": "42", "eval_task": "gsm8k"},
    ]
    pf = _write_jsonl(tmp_path / "flat.jsonl", flat_rows)
    poolf = train_grpo.VerifiablePromptPool(prompt_jsonl=str(pf), seed=1)
    assert [pr.target for pr in poolf.jsonl_prompts] == ["42"]

    assert train_grpo._parse_family_weights("arithmetic:2,word_math:0.5") == {
        "arithmetic": 2.0, "word_math": 0.5,
    }
    assert train_grpo._parse_family_weights('{"a": 1.5}') == {"a": 1.5}
    with pytest.raises(ValueError):
        train_grpo._parse_family_weights("arithmetic")


def test_grpo_anchor_normalization_and_temperature(monkeypatch):
    recorded = {}

    def _fake_batch(model, prompts, comps, **kw):
        recorded.setdefault("temps", []).append(kw.get("temperature"))
        out = []
        for c in comps:
            out.append(torch.full((len(c),), -2.0, dtype=torch.float32, requires_grad=True))
        return out

    monkeypatch.setattr(train_grpo, "compute_completion_logprobs_batch", _fake_batch)
    dummy = nn.Parameter(torch.zeros(1))
    policy = nn.Module()
    policy.p = dummy
    items = [([1, 2], [3, 4]), ([1, 2], [5, 6, 7])]
    loss, kl = train_grpo.accumulate_chat_anchor_grads(
        policy, None, items, mode="sft", weight=0.25, temperature=1.0,
        max_new_tokens=8,
    )
    assert recorded["temps"] == [1.0]
    # Each item: sum(2.0 over tokens)/8 = 4/8 and 6/8; mean = 5/8 = 0.625.
    assert loss == pytest.approx(0.625, abs=1e-6)
    assert kl == 0.0

    # Temperature recorded at 1.0 by the trainer wiring; test direct helper above,
    # and check old mean-normalization when max_new_tokens is unset.
    recorded.clear()
    loss_old, _ = train_grpo.accumulate_chat_anchor_grads(
        policy, None, items, mode="sft", weight=0.25, temperature=0.8,
    )
    assert recorded["temps"] == [0.8]
    assert loss_old == pytest.approx(2.0, abs=1e-6)


def test_grpo_chat_anchor_im_end_cap_and_per_r_eval(tmp_path: Path):
    tok = _WordTokenizer()
    rows = [{
        "messages": [{"role": "user", "content": "hello"}],
        "completion": " ".join(f"w{i}" for i in range(12)),
    }]
    items = train_grpo.tokenize_chat_anchor_rows(
        rows, tok, max_prompt_len=32, max_completion_len=4
    )
    assert len(items) == 1
    assert len(items[0][1]) == 4 and items[0][1][-1] == 3

    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.eval()
    prompts = [
        train_grpo.GRPOPrompt("arithmetic", "gsm8k", "What is 1 plus 1?", "2", tier=1)
    ]
    res = train_grpo.evaluate_grpo_policy(
        m, tok, prompts, max_new_tokens=2, max_seq_len=64,
        num_loops=[2, 3], device=torch.device("cpu"), cudagraph_decode=False,
    )
    assert set(res["per_loop"].keys()) == {"2", "3"}
    assert "acc" in res and "per_family_acc" in res


def test_grpo_resume_preserves_saved_ref_without_cli(tmp_path: Path, monkeypatch):
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides(use_engram=False))
    torch.manual_seed(0)
    ma = build_model(cfg, load_canon_from_tokenizer=False)
    torch.manual_seed(1)
    mb = build_model(cfg, load_canon_from_tokenizer=False)
    ckpt_a = tmp_path / "A.pt"
    ckpt_b = tmp_path / "B.pt"
    _save_tiny_ckpt(ckpt_a, ma, cfg)
    _save_tiny_ckpt(ckpt_b, mb, cfg)
    out = tmp_path / "grpo"

    base = [
        "--out-dir", str(out), "--device", "cpu", "--dtype", "fp32",
        "--no-fused-ops", "--max-new-tokens", "4", "--max-seq-len", "64",
        "--prompts-per-step", "1", "--group-size", "2", "--rollout-batch-size", "2",
        "--min-loops", "2", "--max-loops", "2", "--kl-coef", "0.05",
        "--engram-lr-mult", "0.0", "--log-every", "1", "--eval-every", "0",
        "--save-every", "1", "--lr", "1e-4", "--grad-checkpoint-mode", "none",
    ]
    args = train_grpo.parse_args(
        ["--ckpt", str(ckpt_a), "--ref-ckpt", str(ckpt_b), "--max-steps", "1"] + base
    )
    train_grpo.train_grpo(args, tokenizer=_WordTokenizer())
    ck = torch.load(out / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ck["ref_ckpt_path"] == str(ckpt_b)
    assert ck["source_ckpt_path"] == str(ckpt_a)

    args2 = train_grpo.parse_args(
        ["--ckpt", str(ckpt_a), "--resume", "auto", "--max-steps", "2"] + base
    )
    with pytest.warns(RuntimeWarning, match="keeping the saved reference"):
        train_grpo.train_grpo(args2, tokenizer=_WordTokenizer())
    ck2 = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ck2["ref_ckpt_path"] == str(ckpt_b)
    assert ck2["source_ckpt_path"] == str(ckpt_a)


def test_grpo_startup_anchor_rng_pool_seed_ema_and_family_hist(tmp_path: Path, monkeypatch):
    import reasoning_tasks as rt

    _counter = {"n": 0}

    def _fake_score(*a, **k):
        _counter["n"] += 1
        correct = (_counter["n"] % 2) == 0
        return rt.RewardBreakdown(
            total=1.0 if correct else 0.0,
            correct=correct,
            correct_reward=1.0 if correct else 0.0,
            format_ok=correct,
            format_reward=0.15 if correct else 0.0,
            length_penalty=0.0,
            loop_detected=False,
            unclosed_think=False,
            loop_penalty=0.0,
            pred="x",
            think_tokens=0,
            total_tokens=8,
        )

    monkeypatch.setattr(train_grpo, "score_grpo_response", _fake_score)
    tok = _WordTokenizer()
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides(use_engram=False))
    m = build_model(cfg, load_canon_from_tokenizer=False)
    ckpt = tmp_path / "init.pt"
    _save_tiny_ckpt(ckpt, m, cfg)
    anchor_jsonl = _write_jsonl(
        tmp_path / "anchor.jsonl",
        [{"prompt": "say hi", "completion": "hello there"}],
    )
    out = tmp_path / "grpo"
    args = train_grpo.parse_args([
        "--ckpt", str(ckpt), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-fused-ops",
        "--max-steps", "1", "--prompts-per-step", "2", "--group-size", "2",
        "--rollout-batch-size", "4", "--max-new-tokens", "12", "--max-seq-len", "64",
        "--min-loops", "2", "--max-loops", "2", "--engram-lr-mult", "0.0",
        "--no-mask-overlong",
        "--log-every", "1", "--eval-every", "0", "--save-every", "1",
        "--lr", "1e-4", "--ema-decay", "0.9",
        "--chat-anchor-jsonl", str(anchor_jsonl), "--chat-anchor-mode", "sft",
        "--chat-anchor-weight", "0.25", "--chat-anchor-batch-size", "1",
        "--family-weights", "arithmetic:1.0",
    ])
    train_grpo.train_grpo(args, tokenizer=tok)
    ck = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert "anchor_rng_state" in ck and ck["anchor_rng_state"] is not None
    assert "pool_seed" in ck and ck["pool_seed"] == 42
    assert "pool_rng_state" in ck and ck["pool_rng_state"] is not None
    assert ck["ema_decay"] == pytest.approx(0.9)
    assert isinstance(ck["ema_state_dict"], dict) and ck["ema_state_dict"]
    metrics = [json.loads(x) for x in (out / "metrics_grpo.jsonl").read_text().splitlines() if "step" in x]
    assert "accepted_family_hist" in metrics[0]
    assert "chat_anchor_effective_ratio" in metrics[0]


def test_grpo_sampler_no_host_branch_and_finish_cadence(monkeypatch):
    src = inspect.getsource(train_grpo._sample_next_token)
    assert ".any()" not in src
    # High-entropy fallback still reaches tail tokens with exact logprob.
    vocab = 32
    logits = torch.zeros((128, vocab), dtype=torch.float32)
    g = torch.Generator().manual_seed(11)
    sampled, lps = train_grpo._sample_next_token(
        logits, temperature=1.0, top_p=0.95, generator=g,
        top_k_prefilter=4, return_logprob=True, avoid_host_sync=True,
    )
    assert int((sampled >= 4).sum().item()) > 70
    torch.testing.assert_close(
        lps, torch.full_like(lps, -math.log(vocab)), atol=1e-5, rtol=0.0
    )
    # top_p=1 fast path exact logprob.
    logits2 = torch.randn(4, 16)
    sampled2, lps2 = train_grpo._sample_next_token(
        logits2, temperature=0.8, top_p=1.0,
        generator=torch.Generator().manual_seed(3),
        return_logprob=True, avoid_host_sync=True,
    )
    ref = torch.log_softmax(logits2 / 0.8, dim=-1).gather(
        -1, sampled2.unsqueeze(-1)
    ).squeeze(-1)
    torch.testing.assert_close(lps2, ref, atol=1e-5, rtol=1e-5)

    # Finish-check cadence: stop on first token; break at cadence boundary.
    class _DummyLM(nn.Module):
        def __init__(self, stop_id: int, vocab_n: int = 16):
            super().__init__()
            self.stop_id = stop_id
            self.vocab_n = vocab_n
            self.calls = 0

        def forward(self, input_ids, num_loops=None, return_logits=None, **kw):
            self.calls += 1
            logits = torch.full((input_ids.shape[0], input_ids.shape[1], self.vocab_n), -5.0)
            logits[:, -1, self.stop_id] = 10.0
            return ModelOutput(logits=logits)

    tok = _WordTokenizer()
    m4 = _DummyLM(stop_id=1)
    out4 = train_grpo.generate_rollouts_batch(
        m4, tok, [[5, 6, 7]], max_new_tokens=12, max_seq_len=32,
        temperature=0.0, top_p=1.0, device=torch.device("cpu"),
        cudagraph_decode=False, finish_check_every=4,
    )
    m32 = _DummyLM(stop_id=1)
    train_grpo.generate_rollouts_batch(
        m32, tok, [[5, 6, 7]], max_new_tokens=12, max_seq_len=32,
        temperature=0.0, top_p=1.0, device=torch.device("cpu"),
        cudagraph_decode=False, finish_check_every=32,
    )
    assert out4 == [[1]]
    assert m4.calls == 4 and m32.calls == 12


def test_grpo_prefix_share_prefill_parity_eager_and_runner(monkeypatch):
    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.eval()
    tok = _WordTokenizer()
    prompt = [2, 20, 21, 22, 3]
    prompts = [prompt] * 4

    first_batch_sizes = []
    orig_forward = m.forward

    @functools.wraps(orig_forward)
    def _spy(*a, **kw):
        if a and isinstance(a[0], torch.Tensor):
            first_batch_sizes.append(int(a[0].shape[0]))
        return orig_forward(*a, **kw)

    m.forward = _spy  # type: ignore[method-assign]
    try:
        g0 = torch.Generator().manual_seed(5)
        toks0, lps0 = train_grpo.generate_rollouts_batch(
            m, tok, prompts, max_new_tokens=5, max_seq_len=64, num_loops=2,
            temperature=0.0, top_p=1.0, device=torch.device("cpu"),
            generator=g0, return_logprobs=True, allow_left_pad=True,
            cudagraph_decode=False, prefix_share_prefill=False,
        )
        first_batch_sizes.clear()
        g1 = torch.Generator().manual_seed(5)
        toks1, lps1 = train_grpo.generate_rollouts_batch(
            m, tok, prompts, max_new_tokens=5, max_seq_len=64, num_loops=2,
            temperature=0.0, top_p=1.0, device=torch.device("cpu"),
            generator=g1, return_logprobs=True, allow_left_pad=True,
            cudagraph_decode=False, prefix_share_prefill=True,
        )
    finally:
        m.forward = orig_forward  # type: ignore[method-assign]
    assert toks1 == toks0
    for a, b in zip(lps0, lps1):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    # Prefix sharing prefill ran at B=1 while unshared batch ran at B=4 first.
    b_shared = []

    @functools.wraps(orig_forward)
    def _spy_shared(*a, **kw):
        if a and isinstance(a[0], torch.Tensor):
            b_shared.append(int(a[0].shape[0]))
        return orig_forward(*a, **kw)

    m.forward = _spy_shared  # type: ignore[method-assign]
    try:
        train_grpo.generate_rollouts_batch(
            m, tok, prompts, max_new_tokens=4, max_seq_len=64, num_loops=2,
            temperature=0.0, top_p=1.0, device=torch.device("cpu"),
            allow_left_pad=True, cudagraph_decode=False, prefix_share_prefill=True,
        )
    finally:
        m.forward = orig_forward  # type: ignore[method-assign]
    assert b_shared and b_shared[0] == 1

    # Runner-backed static cache parity with prefix sharing.
    runner = CUDAGraphDecodeRunner(m, enabled=False, max_seq_len=64)
    g2 = torch.Generator().manual_seed(5)
    toks_r, lps_r = train_grpo.generate_rollouts_batch(
        m, tok, prompts, max_new_tokens=5, max_seq_len=64, num_loops=2,
        temperature=0.0, top_p=1.0, device=torch.device("cpu"),
        generator=g2, return_logprobs=True, allow_left_pad=True,
        cudagraph_decode=True, decode_runner=runner, prefix_share_prefill=True,
    )
    assert toks_r == toks0
    for a, b in zip(lps0, lps_r):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_grpo_overlong_per_row_cap_and_nan_reward_guard():
    import reasoning_tasks as rt

    pr = train_grpo.GRPOPrompt("arithmetic", "gsm8k", "q", "4")

    class _Pool:
        def sample(self, n, step_frac=None):
            return [pr for _ in range(n)]

    def _gen(prompts):
        p_ids = [[1] * 10 for _ in prompts]
        comps = [[
            [10, 11, 12, 13, 14, 15, 16, 17],
            [10, 11, 12, 2],
            [10, 11, 12, 13],
        ] for _ in prompts]
        # Generation caps from the chunk: first prompt capped at 8 (truncated by
        # batch-max prompt), second also capped at 8 -> first rollout overlong.
        caps = [[8, 8, 8] for _ in prompts]
        return p_ids, comps, None, None, caps

    def _score(prompt, comp_ids):
        return rt.RewardBreakdown(
            total=1.0 if comp_ids[-1] == 2 else 0.0,
            correct=(comp_ids[-1] == 2),
            correct_reward=1.0 if comp_ids[-1] == 2 else 0.0,
            format_ok=True, format_reward=0.0, length_penalty=0.0,
            loop_detected=False, unclosed_think=False, loop_penalty=0.0,
            pred="4", think_tokens=0, total_tokens=len(comp_ids),
        )

    out = train_grpo.collect_dynamic_rollout_groups(
        _Pool(), n_slots=1, max_resample_attempts=0, generate_fn=_gen,
        score_fn=_score, mask_overlong=True, mask_unclosed_think=False,
        max_new_tokens=32, max_seq_len=64, stop_ids={2},
    )
    assert out["overlong_excluded_rollouts"] == 1
    assert out["accepted_family_hist"] == {"arithmetic": 1}

    # NaN/Inf reward never propagates into advantages; group is skipped.
    assert train_grpo.is_zero_variance_group([float("nan"), 1.0]) is True
    assert train_grpo.compute_group_advantages([float("nan"), 1.0]) == [0.0, 0.0]
    assert train_grpo.compute_group_advantages([float("inf"), 0.0]) == [0.0, 0.0]


def test_grpo_parse_family_weights_and_family_hist_effect():
    spec = "arithmetic:0.0,word_math:3.0"
    fw = train_grpo._parse_family_weights(spec)
    assert fw == {"arithmetic": 0.0, "word_math": 3.0}
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic", "word_math"), family_weights=fw, seed=3,
    )
    sampled = pool.sample(30)
    assert all(pr.family == "word_math" for pr in sampled)


# ---------------------------------------------------------------------------
# --use-fused-logprob wiring: CPU parity of fused vs legacy chunked logprobs
# ---------------------------------------------------------------------------


def _fused_logprob_param_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    """The head parameters whose gradients the fused/legacy paths must match."""
    raw = train_grpo.unwrap_model(model)
    tensors = {"tok_emb.weight": raw.tok_emb.weight}
    if getattr(raw, "vocab_bias", None) is not None:
        tensors["vocab_bias"] = raw.vocab_bias
    if getattr(raw, "quad_c_det", None) is not None:
        tensors["quad_c_det"] = raw.quad_c_det
    if getattr(raw, "emb_proj_out_quad", None) is not None:
        tensors["emb_proj_out_quad.weight"] = raw.emb_proj_out_quad.weight
    elif getattr(raw, "emb_proj_out", None) is not None:
        tensors["emb_proj_out.weight"] = raw.emb_proj_out.weight
    return tensors


def _clone_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_grpo_fused_logprob_flag_and_mode_resolution():
    """CLI plumbing plus auto/on/off resolution semantics (CPU here)."""
    assert train_grpo.parse_args([]).use_fused_logprob == "auto"
    assert train_grpo.parse_args(["--use-fused-logprob", "on"]).use_fused_logprob == "on"
    assert train_grpo.parse_args(["--use-fused-logprob", "off"]).use_fused_logprob == "off"
    with pytest.raises(SystemExit):
        train_grpo.parse_args(["--use-fused-logprob", "bogus"])

    cpu_t = torch.zeros(2, 3)
    # auto never picks the fused op off CUDA, on always does (CPU chunked fallback),
    # off never does; an unknown mode is a loud error, not a silent fallback.
    assert train_grpo._resolve_use_fused_logprob("auto", cpu_t) is False
    assert train_grpo._resolve_use_fused_logprob("auto", None) is False
    assert train_grpo._resolve_use_fused_logprob("on", cpu_t) is True
    assert train_grpo._resolve_use_fused_logprob("off", cpu_t) is False
    with pytest.raises(ValueError, match="auto|on|off"):
        train_grpo._resolve_use_fused_logprob("bogus", cpu_t)


@pytest.mark.parametrize("temperature", [1.0, 1.7])
def test_grpo_fused_logprob_cpu_forward_parity_single_and_batch(temperature):
    """use_fused_logprob='on' vs 'off' must agree on forward logprobs (CPU).

    Covers both compute_completion_logprobs (single) and
    compute_completion_logprobs_batch (right-padded micro-batch) on a tiny
    Quad-RBF + vocab-bias model, so the fused path is checked with the q_hidden
    (c_det) term, the vocab bias, and temperature scaling all active.
    """
    torch.manual_seed(17)
    model = _tiny_v4_model()
    model.eval()
    prompt = [2, 20, 21, 22]
    comp = [4, 30, 31, 5, 7, 33]
    prompts = [prompt, [2, 3], [2, 20, 21, 22, 3, 7, 9]]
    comps = [comp, [4, 30], [4, 5, 7, 33, 3]]

    with torch.no_grad():
        lp_off = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=2, logprob_chunk_size=2,
            temperature=temperature, use_fused_logprob="off",
        )
        lp_on = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=2, logprob_chunk_size=2,
            temperature=temperature, use_fused_logprob="on",
        )
        # auto on CPU must resolve to the legacy path, i.e. match "off" exactly.
        lp_auto = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=2, logprob_chunk_size=2,
            temperature=temperature, use_fused_logprob="auto",
        )
        batch_off = train_grpo.compute_completion_logprobs_batch(
            model, prompts, comps, num_loops=2, logprob_chunk_size=3,
            temperature=temperature, use_fused_logprob="off",
        )
        batch_on = train_grpo.compute_completion_logprobs_batch(
            model, prompts, comps, num_loops=2, logprob_chunk_size=3,
            temperature=temperature, use_fused_logprob="on",
        )

    assert lp_off.shape == lp_on.shape == (len(comp),)
    assert torch.allclose(lp_on, lp_off, atol=2e-5, rtol=2e-5)
    assert torch.equal(lp_auto, lp_off)
    assert len(batch_on) == len(batch_off) == len(comps)
    for lp_a, lp_b in zip(batch_on, batch_off):
        assert lp_a.shape == lp_b.shape
        assert torch.allclose(lp_a, lp_b, atol=2e-5, rtol=2e-5)
    # The batched fused path must also agree with the single-row fused path.
    assert torch.allclose(batch_on[0], lp_on, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("temperature", [1.0, 1.7])
def test_grpo_fused_logprob_cpu_backward_parity_head_grads(temperature):
    """use_fused_logprob='on' vs 'off' must match backward gradients on CPU.

    Compares grads of tok_emb.weight (the tied vocab projection weight), vocab_bias,
    quad_c_det (the `c_det` quad coefficient) and the fused out/quad projection,
    through the full model forward, with a non-uniform upstream gradient on the
    per-token logprobs. Both single and batched entry points are checked.
    """
    torch.manual_seed(23)
    base = _tiny_v4_model()
    model_off = _tiny_v4_model()
    model_on = _tiny_v4_model()
    state = _clone_model_state(base)
    model_off.load_state_dict(state)
    model_on.load_state_dict(state)
    model_off.train()
    model_on.train()

    prompt = [2, 20, 21, 22]
    comp = [4, 30, 31, 5, 7, 33]
    prompts = [prompt, [2, 3]]
    comps = [comp, [4, 30, 31]]
    up_single = torch.tensor([1.0, -2.0, 0.5, 3.0, -0.25, 1.5])
    up_batch = [torch.tensor([1.0, -2.0, 0.5, 3.0, -0.25, 1.5]), torch.tensor([0.75, -1.5, 2.0])]

    def _grads(model, mode, batched):
        model.zero_grad(set_to_none=True)
        if batched:
            lps = train_grpo.compute_completion_logprobs_batch(
                model, prompts, comps, num_loops=2, logprob_chunk_size=2,
                temperature=temperature, use_fused_logprob=mode,
            )
            loss = sum((lp * up).sum() for lp, up in zip(lps, up_batch))
        else:
            lp = train_grpo.compute_completion_logprobs(
                model, prompt, comp, num_loops=2, logprob_chunk_size=2,
                temperature=temperature, use_fused_logprob=mode,
            )
            loss = (lp * up_single).sum()
        loss.backward()
        return {
            name: (p.grad.detach().clone() if p.grad is not None else None)
            for name, p in _fused_logprob_param_tensors(model).items()
        }

    for batched in (False, True):
        g_off = _grads(model_off, "off", batched)
        g_on = _grads(model_on, "on", batched)
        assert set(g_off) == set(g_on)
        assert "tok_emb.weight" in g_off and "vocab_bias" in g_off and "quad_c_det" in g_off
        for name in g_off:
            go, gn = g_off[name], g_on[name]
            assert go is not None and gn is not None, f"{name} grad missing (batched={batched})"
            assert go.abs().max() > 0, f"{name} grad is zero; parity check would be vacuous"
            assert torch.allclose(gn, go, atol=2e-5, rtol=2e-4), (
                f"{name} grad mismatch (batched={batched}): "
                f"max abs diff {(gn - go).abs().max().item()}"
            )


def test_grpo_fused_logprob_cpu_matches_full_logits_reference():
    """The fused CPU path must reproduce a plain full-logits forward, not just 'off'."""
    torch.manual_seed(29)
    model = _tiny_v4_model()
    model.eval()
    prompt = [2, 20, 21]
    comp = [4, 30, 31, 5]
    temperature = 1.3
    with torch.no_grad():
        lp_on = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=2, logprob_chunk_size=2,
            temperature=temperature, use_fused_logprob="on",
        )
        x = torch.tensor((prompt + comp)[:-1], dtype=torch.long).unsqueeze(0)
        out = model(x, num_loops=2)
        logits = out.logits[0, len(prompt) - 1 : len(prompt) - 1 + len(comp), :].float()
        logits = logits / temperature
        y = torch.tensor(comp, dtype=torch.long)
        lp_ref = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    assert torch.allclose(lp_on, lp_ref, atol=2e-5, rtol=2e-5)
