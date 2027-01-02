"""CPU tests for the wt-sft-loops v3.1 fixes and safe MFU accounting changes.

Covers:
  - model.py p0-2: detached LoopCD early exit (logits/hidden/hidden_ortho), eval parity
  - model.py p0-4: prefix-shared prefill captured-buffer reuse/invalidation parity
  - train_sft.py p1-4/p1-5: margin-rank SFT, per-micro R cycling, engram decay override,
    KL anchor parity/compensation/logging, full checkpoint recipe, EMA export, pref guards,
    per-mode beta defaults, full multi-turn history, prompt bounds, memory-safe logprob
  - optim.py loop_ctrl param group membership
  - train.py PowLU checkpoint recompute FLOP accounting
  - fused_ops.py strided/pad-976 qkv parity + conformal_g2 fused path parity/exposure
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import fused_ops  # noqa: E402
import optim  # noqa: E402
import train  # noqa: E402
import train_sft  # noqa: E402
from config import ModelConfig, get_preset_config  # noqa: E402
from model import (  # noqa: E402
    CUDAGraphDecodeRunner,
    apply_loopcd_hidden_orthogonal,
    apply_loopcd_logits,
    build_model,
)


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


def _tiny_v4_cfg(**extra):
    return get_preset_config("looped_engram_50m_v4", **_tiny_v4_overrides(**extra))


def _tiny_v4_model(**extra):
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


# ---------------------------------------------------------------------------
# 1. p0-2: LoopCD early-exit detach
# ---------------------------------------------------------------------------


def test_loopcd_early_exit_gradient_is_detached_in_training_and_eval_alpha0_parity():
    torch.manual_seed(0)
    final = torch.randn(2, 5, 17, requires_grad=True)
    early = torch.randn(2, 5, 17, requires_grad=True)
    guided = apply_loopcd_logits(final, early, alpha=0.7)
    guided.sum().backward()
    assert early.grad is None
    assert final.grad is not None and final.grad.abs().sum() > 0

    # Without detach (diagnostic opt-out) the early exit does receive gradient.
    final2 = torch.randn(2, 5, 17, requires_grad=True)
    early2 = torch.randn(2, 5, 17, requires_grad=True)
    guided2 = apply_loopcd_logits(
        final2, early2, alpha=0.7, stop_grad_early=False
    )
    guided2.sum().backward()
    assert early2.grad is not None and early2.grad.abs().sum() > 0

    hf = torch.randn(2, 5, 16, requires_grad=True)
    he = torch.randn(2, 5, 16, requires_grad=True)
    ortho = apply_loopcd_hidden_orthogonal(hf, he, alpha=0.5)
    ortho.sum().backward()
    assert he.grad is None
    assert hf.grad is not None

    # Model forward with targets: the early hidden exit must not get a gradient.
    m = _tiny_v4_model()
    m.train()
    x = torch.randint(5, 100, (1, 8))
    y = torch.randint(5, 100, (1, 8))
    out = m(
        x,
        targets=y,
        num_loops=3,
        deep_supervision="final_only",
        loopcd_mode="logits",
        loopcd_alpha=0.5,
        loopcd_early_loop=1,
        return_final_hidden=True,
    )
    assert out.loopcd_early_hidden is not None
    out.loss.backward()
    assert out.loopcd_early_hidden.grad is None

    # Eval alpha=0 matches the un-guided base logits exactly.
    m.eval()
    with torch.no_grad():
        base = m(x, num_loops=3, return_logits=True).logits
        zero = m(
            x,
            num_loops=3,
            return_logits=True,
            loopcd_mode="logits",
            loopcd_alpha=0.0,
        ).logits
    torch.testing.assert_close(zero, base, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. p0-4: prefix-shared prefill captured buffer reuse/invalidation
# ---------------------------------------------------------------------------


def test_prefill_prefix_shared_buffer_reuse_and_invalidation_parity():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    m.eval()
    runner = CUDAGraphDecodeRunner(m, enabled=False, max_seq_len=64)
    prompt_a = torch.tensor([[2, 20, 21, 22, 3]])
    prompt_b = torch.tensor([[2, 30, 31, 32, 3]])

    out_a = runner.prefill_prefix_shared(
        prompt_a, group_size=3, max_new_tokens=2, num_loops=2
    )
    entry = runner._active_entry
    assert entry is not None and entry.cache._kv_bufs
    # Simulate a captured graph whose pointers are baked into entry/output buffers.
    entry.captured = True
    sentinel_graph = object()
    entry.graph = sentinel_graph
    ptrs_before = {
        "logits": entry.logits.data_ptr(),
        "kv": tuple(
            (k[0].data_ptr(), k[1].data_ptr())
            for k in entry.cache._kv_bufs.values()
        ),
        "conv": tuple(t.data_ptr() for t in entry.cache.conv_states.values()),
    }

    out_b = runner.prefill_prefix_shared(
        prompt_b, group_size=3, max_new_tokens=2, num_loops=2
    )
    # Same-shape reuse must copy in place, keep the captured graph, and keep pointers.
    assert entry.captured is True and entry.graph is sentinel_graph
    assert entry.logits.data_ptr() == ptrs_before["logits"]
    assert (
        tuple(
            (k[0].data_ptr(), k[1].data_ptr())
            for k in entry.cache._kv_bufs.values()
        )
        == ptrs_before["kv"]
    )
    assert (
        tuple(t.data_ptr() for t in entry.cache.conv_states.values())
        == ptrs_before["conv"]
    )

    fresh = CUDAGraphDecodeRunner(m, enabled=False, max_seq_len=64)
    out_ref = fresh.prefill_prefix_shared(
        prompt_b, group_size=3, max_new_tokens=2, num_loops=2
    )
    torch.testing.assert_close(out_b.logits, out_ref.logits, atol=1e-5, rtol=1e-5)

    # If a captured buffer has to be reallocated, the old graph must be invalidated.
    entry.logits = torch.zeros((1,), dtype=entry.logits.dtype)
    entry.captured = True
    entry.graph = object()
    out_c = runner.prefill_prefix_shared(
        prompt_a, group_size=3, max_new_tokens=2, num_loops=2
    )
    assert entry.captured is False and entry.graph is None
    fresh2 = CUDAGraphDecodeRunner(m, enabled=False, max_seq_len=64)
    out_ref2 = fresh2.prefill_prefix_shared(
        prompt_a, group_size=3, max_new_tokens=2, num_loops=2
    )
    torch.testing.assert_close(out_c.logits, out_ref2.logits, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. p1-5: margin-rank SFT, per-micro R cycling, loop decay override,
#          KL anchor parity/compensation/logging, full checkpoint recipe, EMA
# ---------------------------------------------------------------------------


def test_sft_margin_rank_loss_formula_and_detach():
    torch.manual_seed(0)
    m = _tiny_v4_model()
    x = torch.randint(5, 100, (1, 8))
    y = torch.randint(5, 100, (1, 8))
    margin = 0.05
    out_plain = m(
        x,
        targets=y,
        num_loops=4,
        deep_supervision="stochastic",
        aux_exit=1,
        aux_exit_weight=0.1,
    )
    out_mr = m(
        x,
        targets=y,
        num_loops=4,
        deep_supervision="stochastic",
        aux_exit=1,
        aux_exit_weight=0.1,
        margin_rank_weight=0.2,
        margin_rank_margin=margin,
    )
    assert out_plain.margin_rank_loss is None
    assert out_mr.margin_rank_loss is not None
    assert out_mr.margin_rank_loss.requires_grad
    early_ce, final_ce = out_mr.exit_losses
    expected = 0.2 * torch.relu(margin + final_ce - early_ce)
    torch.testing.assert_close(
        out_mr.margin_rank_loss.detach(), expected.detach(), atol=1e-5, rtol=1e-5
    )
    # Total loss increases by exactly the margin-rank contribution.
    torch.testing.assert_close(
        out_mr.loss.detach() - out_plain.loss.detach(),
        out_mr.margin_rank_loss.detach(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_sft_margin_rank_and_micro_r_cycle_end_to_end(tmp_path: Path, monkeypatch):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(8)])
    out = tmp_path / "run"
    seen_loops: list[int] = []
    orig_build = train_sft.build_model

    def _spy_build(cfg, **kw):
        model = orig_build(cfg, **kw)
        orig_fwd = model.forward

        def _spy_fwd(*a, **k):
            if k.get("num_loops") is not None:
                seen_loops.append(int(k["num_loops"]))
            return orig_fwd(*a, **k)

        model.forward = _spy_fwd  # type: ignore[method-assign]
        return model

    monkeypatch.setattr(train_sft, "build_model", _spy_build)
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "3", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "4", "--lr", "1e-5",
        "--deep-supervision", "stochastic", "--aux-exit-every", "1",
        "--loop-margin-rank-weight", "0.1", "--loop-margin-rank-margin", "0.05",
        "--loop-micro-r-cycling",
        "--engram-loop-depth-decay", "0.1",
        "--engram-pre-coda-loop-decay", "0.0",
    ])
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["steps"] == 1
    # Three microbatches in one optimizer step see three distinct depths (2,3,4).
    assert sorted(set(seen_loops)) == [2, 3, 4]
    row = json.loads((out / "metrics_sft.jsonl").read_text().splitlines()[0])
    assert row["loop_margin_rank_loss"] is not None and math.isfinite(row["loop_margin_rank_loss"])
    assert row["loop_margin_rank_loss"] >= 0.0
    assert sorted(set(row["num_loops_per_micro"])) == [2, 3, 4]
    ckpt = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt["config"]["engram_loop_depth_decay"] == pytest.approx(0.1)
    assert ckpt["config"]["engram_pre_coda_loop_decay"] == pytest.approx(0.0)
    recipe = ckpt["loop_recipe"]
    assert recipe["engram_loop_depth_decay"] == pytest.approx(0.1)
    assert recipe["loop_micro_r_cycling"] is True
    assert recipe["loop_margin_rank_weight"] == pytest.approx(0.1)
    assert recipe["deep_supervision"] == "stochastic"
    assert train_sft._cycle_micro_loops(4, 8, 0) == 4
    assert train_sft._cycle_micro_loops(4, 8, 4) == 8
    assert train_sft._cycle_micro_loops(4, 8, 5) == 4


def test_sft_kl_anchor_step0_zero_compensation_logging_and_recipe(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    cfg = _tiny_v4_cfg(engram_dropout=0.1)
    model = _tiny_v4_model(engram_dropout=0.1)
    ckpt_path = tmp_path / "ref.pt"
    _save_ckpt(ckpt_path, model, cfg)
    out = tmp_path / "anchor_run"
    args = train_sft.parse_args([
        "--ckpt", str(ckpt_path), "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only", "--engram-dropout", "0.1",
        "--kl-anchor-ckpt", str(ckpt_path), "--kl-anchor-weight", "0.1",
        "--kl-anchor-every", "2", "--kl-anchor-top-k", "32",
    ])
    train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.1))
    row = json.loads((out / "metrics_sft.jsonl").read_text().splitlines()[0])
    # Matched config + dropout 0.0 parity: anchor KL is zero at init.
    assert row["kl_anchor_loss"] == pytest.approx(0.0, abs=1e-4)
    assert row["kl_anchor_weight_effective"] == pytest.approx(0.0, abs=1e-4)
    assert row["kl_anchor_grad_norm"] == pytest.approx(0.0, abs=1e-4)
    ckpt = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    # P1: student keeps its configured engram_dropout; only the anchor ref is 0.0.
    assert ckpt["config"]["engram_dropout"] == pytest.approx(0.1)
    assert ckpt["kl_anchor_meta"]["effective_weight"] == pytest.approx(0.2)
    assert ckpt["kl_anchor_meta"]["dropout"] == pytest.approx(0.0)
    assert ckpt["kl_anchor_every"] == 2


def test_sft_ema_warn_and_ema_eval_export(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [_sft_messages(i) for i in range(4)])
    common = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "64", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "2", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--deep-supervision", "final_only", "--ema-decay", "0.9",
    ]
    out_warn = tmp_path / "ema_warn"
    args_warn = train_sft.parse_args(common + ["--out-dir", str(out_warn)])
    with pytest.warns(RuntimeWarning, match="ema-eval"):
        train_sft.train_sft(
            args_warn, tokenizer=tok, model_overrides=_tiny_v4_overrides()
        )
    ck_warn = torch.load(out_warn / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ck_warn["ema_meta"]["eval_applied"] is False
    assert not torch.equal(
        ck_warn["ema_state_dict"]["tok_emb.weight"].float(),
        ck_warn["model_state_dict"]["tok_emb.weight"].float(),
    )

    out_eval = tmp_path / "ema_eval"
    args_eval = train_sft.parse_args(
        common + ["--out-dir", str(out_eval), "--ema-eval"]
    )
    train_sft.train_sft(args_eval, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ck_eval = torch.load(out_eval / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ck_eval["ema_meta"]["eval_applied"] is True
    torch.testing.assert_close(
        ck_eval["model_state_dict"]["tok_emb.weight"].float(),
        ck_eval["ema_state_dict"]["tok_emb.weight"].float(),
        atol=1e-5,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
# 4. p1-4 preference tuning fixes
# ---------------------------------------------------------------------------


def test_pref_mode_beta_defaults_and_guards():
    assert train_sft.parse_args(["--pref-mode", "dpo", "--sft-data", "x"]).pref_beta == pytest.approx(0.1)
    assert train_sft.parse_args(["--pref-mode", "simpo", "--sft-data", "x"]).pref_beta == pytest.approx(2.0)
    assert train_sft.parse_args(["--pref-mode", "orpo", "--sft-data", "x"]).pref_beta == pytest.approx(1.0)
    assert train_sft.parse_args(
        ["--pref-mode", "simpo", "--sft-data", "x", "--pref-beta", "0.7"]
    ).pref_beta == pytest.approx(0.7)
    with pytest.raises(SystemExit):
        train_sft.parse_args(
            ["--pref-mode", "dpo", "--sft-data", "x", "--pack"]
        )
    with pytest.raises(SystemExit):
        train_sft.parse_args(
            [
                "--pref-mode", "simpo", "--sft-data", "x",
                "--kl-anchor-ckpt", "a.pt", "--kl-anchor-weight", "0.1",
            ]
        )
    with pytest.raises(SystemExit):
        train_sft.parse_args(
            [
                "--pref-mode", "simpo", "--sft-data", "x",
                "--loopcd-mode", "logits", "--loopcd-alpha", "0.5",
            ]
        )
    with pytest.raises(SystemExit):
        train_sft.parse_args(
            ["--pref-mode", "dpo", "--sft-data", "x", "--resume", "auto"]
        )
    with pytest.raises(SystemExit):
        train_sft.parse_args(
            [
                "--kl-anchor-ckpt", "a.pt", "--kl-anchor-weight", "0.1",
                "--loopcd-mode", "logits", "--loopcd-alpha", "0.5",
            ]
        )


def test_pref_multiturn_history_prompt_bound_and_safe_logprob(tmp_path: Path):
    tok = _WordTokenizer()
    record = {
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "historyanswer"},
            {"role": "user", "content": "second question"},
        ],
        "chosen": "chosenanswer",
        "rejected": "rejectedanswer",
    }
    enc = train_sft.encode_preference_record(record, tok, max_seq_len=64)
    assert enc is not None
    hist_ids = tok.encode("historyanswer")
    joined = enc["prompt_ids"]
    assert any(
        joined[i : i + len(hist_ids)] == hist_ids
        for i in range(len(joined) - len(hist_ids) + 1)
    ), "assistant history tokens must be preserved in the prompt"

    # Prompt-list branch also preserves assistant history.
    enc_list = train_sft.encode_preference_record(
        {"prompt": record["messages"], "chosen": "a", "rejected": "b"},
        tok,
        max_seq_len=64,
    )
    assert enc_list is not None and any(
        enc_list["prompt_ids"][i : i + len(hist_ids)] == hist_ids
        for i in range(len(enc_list["prompt_ids"]) - len(hist_ids) + 1)
    )

    # Long prompt is bounded BEFORE completion truncation; total <= max_seq_len+1.
    long_msgs = [
        {"role": "user", "content": " ".join(f"q{i}" for i in range(60))},
        {"role": "assistant", "content": " ".join(f"a{i}" for i in range(40))},
        {"role": "user", "content": " ".join(f"z{i}" for i in range(40))},
    ]
    bounded = train_sft.encode_preference_record(
        {"messages": long_msgs, "chosen": " ".join(f"c{i}" for i in range(20)), "rejected": " ".join(f"r{i}" for i in range(20))},
        tok,
        max_seq_len=8,
    )
    assert bounded is not None
    max_total = 9
    assert len(bounded["prompt_ids"]) <= max_total - 2
    assert len(bounded["prompt_ids"]) + len(bounded["chosen_ids"]) <= max_total
    assert len(bounded["prompt_ids"]) + len(bounded["rejected_ids"]) <= max_total
    assert bounded["chosen_ids"][-1] == 3 and bounded["rejected_ids"][-1] == 3

    # Memory-safe logprob helper matches the exact chunked projection and backprops.
    m = _tiny_v4_model()
    m.train()
    p_ids = tok.encode("what is two plus two")
    c_ids = tok.encode("it is four")
    got = train_sft._completion_logprobs_from_model(
        m, p_ids, c_ids, num_loops=2, logprob_chunk_size=3
    )
    raw = m
    x = torch.tensor((p_ids + c_ids)[:-1], dtype=torch.long).unsqueeze(0)
    out = raw(x, num_loops=2, return_logits=False, return_final_hidden=True)
    p_len, c_len = len(p_ids), len(c_ids)
    h_c = out.final_hidden[0, p_len - 1 : p_len - 1 + c_len, :]
    q_c = out.final_quad_hidden[0, p_len - 1 : p_len - 1 + c_len, :]
    logits = raw._project_logits_from_emb(h_c.detach(), q_c.detach()).float()
    ref = torch.log_softmax(logits, dim=-1).gather(
        -1, torch.tensor(c_ids).unsqueeze(-1)
    ).squeeze(-1)
    torch.testing.assert_close(got.detach(), ref, atol=1e-4, rtol=1e-4)
    got.sum().backward()
    assert m.tok_emb.weight.grad is not None
    assert torch.isfinite(m.tok_emb.weight.grad).all()


def test_pref_dpo_run_persists_ref_and_resume_guard(tmp_path: Path):
    tok = _WordTokenizer()
    data = _write_jsonl(
        tmp_path / "pref.jsonl",
        [{"prompt": "q one", "chosen": "good answer", "rejected": "bad answer"}],
    )
    cfg = _tiny_v4_cfg(engram_dropout=0.1)
    ref_model = _tiny_v4_model(engram_dropout=0.1)
    ref_ckpt = tmp_path / "ref_a.pt"
    _save_ckpt(ref_ckpt, ref_model, cfg)
    other_ckpt = tmp_path / "ref_b.pt"
    _save_ckpt(other_ckpt, _tiny_v4_model(engram_dropout=0.1), cfg)
    out = tmp_path / "dpo_run"
    common = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data), "--out-dir", str(out),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", "48", "--batch-size", "1",
        "--grad-accum", "1", "--max-steps", "1", "--log-every", "1",
        "--save-every", "0", "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "2", "--lr", "1e-5",
        "--pref-mode", "dpo", "--pref-ref-ckpt", str(ref_ckpt),
    ]
    args = train_sft.parse_args(common)
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.1))
    assert res["steps"] == 1
    ckpt = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt["pref_ref_ckpt"] == str(ref_ckpt)
    assert ckpt["pref_meta"]["ref_ckpt"] == str(ref_ckpt)
    assert ckpt["pref_meta"]["dropout"] == pytest.approx(0.0)
    assert ckpt["pref_meta"]["eval"] is True
    # Student keeps dropout; only the preference reference uses dropout=0 eval.
    assert ckpt["config"]["engram_dropout"] == pytest.approx(0.1)
    row = json.loads((out / "metrics_sft.jsonl").read_text().splitlines()[0])
    assert row["pref_beta"] == pytest.approx(0.1)

    # Resume with a different explicit reference is refused; same ref resumes.
    args_bad = train_sft.parse_args(
        [a for a in common if a not in ("--pref-ref-ckpt", str(ref_ckpt))]
        + ["--resume", "auto", "--pref-ref-ckpt", str(other_ckpt), "--max-steps", "2"]
    )
    with pytest.raises(ValueError, match="does not match"):
        train_sft.train_sft(
            args_bad, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.1)
        )
    args_ok = train_sft.parse_args(
        common + ["--resume", "auto", "--max-steps", "2"]
    )
    res2 = train_sft.train_sft(
        args_ok, tokenizer=tok, model_overrides=_tiny_v4_overrides(engram_dropout=0.1)
    )
    assert res2["steps"] == 2
    ckpt2 = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt2["pref_ref_ckpt"] == str(ref_ckpt)


# ---------------------------------------------------------------------------
# 5. optim.py loop_ctrl group membership
# ---------------------------------------------------------------------------


class _LoopCtrlModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.step_cond = nn.Module()
        self.step_cond.decay_raw = nn.Parameter(torch.zeros(()))
        self.core = nn.ModuleList([nn.Module()])
        self.core[0].delta_gate_down = nn.Linear(4, 4, bias=False)
        self.core[0].delta_loop_scale = nn.Parameter(torch.zeros(()))
        self.v_res_lambdas = nn.Parameter(torch.zeros((2, 2)))
        self.loop_step_emb = nn.Embedding(4, 4)
        self.loop_attn_scales = nn.Parameter(torch.ones((4, 2, 4)))
        self.loop_ffn_scales = nn.Parameter(torch.ones((4, 2, 4)))
        self.engram_core_gate = nn.Module()
        self.engram_core_gate.loop_gate_bias = nn.Parameter(torch.zeros(4))
        self.engram_core_gate.loop_gate_temp = nn.Parameter(torch.ones(4))
        self.backbone = nn.Linear(4, 4, bias=True)


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_optim_loop_ctrl_group_includes_all_v4_loop_params(opt_name):
    m = _LoopCtrlModel()
    lr = 1e-4
    opt = optim.build_optimizer(
        m,
        optimizer_name=opt_name,
        lr=lr,
        muon_lr=2e-4,
        weight_decay=0.01,
        loop_ctrl_lr_mult=0.25,
    )
    id2name = {id(p): n for n, p in m.named_parameters()}
    labels = {
        id2name[id(p)]: g["name"]
        for g in opt.param_groups
        for p in g["params"]
    }
    expected = {
        "step_cond.decay_raw",
        "core.0.delta_gate_down.weight",
        "core.0.delta_loop_scale",
        "v_res_lambdas",
        "loop_step_emb.weight",
        "loop_attn_scales",
        "loop_ffn_scales",
        "engram_core_gate.loop_gate_bias",
        "engram_core_gate.loop_gate_temp",
    }
    loop_members = {n for n, g in labels.items() if g == "loop_ctrl"}
    assert expected <= loop_members
    group = next(g for g in opt.param_groups if g["name"] == "loop_ctrl")
    assert group["lr"] == pytest.approx(lr * 0.25)
    assert group["weight_decay"] == 0.0
    assert labels["backbone.weight"] != "loop_ctrl"
    assert labels["backbone.bias"] != "loop_ctrl"


# ---------------------------------------------------------------------------
# 6. train.py PowLU checkpoint recompute FLOP accounting
# ---------------------------------------------------------------------------


def _expected_powlu_extra_flops(cfg, R: float, deep_supervision: str = "full") -> float:
    if deep_supervision == "full":
        n_sup = max(1, int(R) - int(getattr(cfg, "r_min_sup", 0)))
    elif deep_supervision == "stochastic":
        n_sup = 1.25 if (int(R) - 1 - int(getattr(cfg, "r_min_sup", 0))) > 0 else 1.0
    else:
        n_sup = 1.0
    eff_layers = (
        cfg.n_prelude_layers
        + cfg.n_core_layers * R
        + cfg.n_coda_layers * n_sup
    )
    return eff_layers * (2.0 * cfg.dim * cfg.d_ff + 20.0 * cfg.d_ff)


@pytest.mark.parametrize("variant", ["looped_engram_50m_v4", "looped_engram_100m_v4"])
def test_train_powlu_recompute_flops_include_down_proj_gemm(variant):
    cfg = get_preset_config(variant)
    R = float(cfg.default_num_loops)
    none_f = train._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="none", num_loops=R)
    powlu_f = train._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="powlu", num_loops=R)
    expected = _expected_powlu_extra_flops(cfg, R, "full")
    assert powlu_f - none_f == pytest.approx(expected, rel=1e-12, abs=1e-6)
    # The old estimator counted only 20*d_ff per layer.
    old_extra = _expected_powlu_extra_flops(cfg, R, "full") - (
        cfg.n_prelude_layers + cfg.n_core_layers * R + cfg.n_coda_layers * 4
    ) * (2.0 * cfg.dim * cfg.d_ff)
    assert powlu_f - none_f > old_extra
    # Synthetic 50m full ratio matches the report's 3.74% undercount correction.
    if variant == "looped_engram_50m_v4":
        assert expected == pytest.approx(55_205_888.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 7. fused_ops strided/pad-976 qkv + conformal_g2 fused exposure/parity
# ---------------------------------------------------------------------------


def test_fused_qkv_strided_pad976_slice_parity_and_grads():
    torch.manual_seed(0)
    B, T, H_Q, H_KV, D = 2, 7, 4, 2, 16
    qkv_dim = (H_Q + 2 * H_KV) * D
    padded = torch.randn(B, T, 976, dtype=torch.float32)
    sl = padded[..., :qkv_dim]
    assert sl.stride(-1) == 1 and not sl.is_contiguous()
    assert sl.stride(1) == 976
    x_contig = sl.contiguous().clone().requires_grad_(True)
    x_pad = sl.detach().requires_grad_(True)
    assert x_pad.stride(-1) == 1 and not x_pad.is_contiguous()
    qw = torch.randn(H_Q, D)
    kw = torch.randn(H_KV, D)
    cos = torch.randn(T, D // 2)
    sin = torch.randn(T, D // 2)
    qc, kc, vc = fused_ops.fused_qkv_qk_norm_rope(
        x_contig, qw, kw, cos, sin, H_Q, H_KV, D, 1e-6
    )
    qp, kp, vp = fused_ops.fused_qkv_qk_norm_rope(
        x_pad, qw, kw, cos, sin, H_Q, H_KV, D, 1e-6
    )
    torch.testing.assert_close(qp, qc, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(kp, kc, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(vp, vc, atol=1e-6, rtol=1e-6)
    wq, wl, wv = torch.randn_like(qp), torch.randn_like(kp), torch.randn_like(vp)
    ((qp * wq).sum() + (kp * wl).sum() + (vp * wv).sum()).backward()
    ((qc * wq).sum() + (kc * wl).sum() + (vc * wv).sum()).backward()
    torch.testing.assert_close(x_pad.grad, x_contig.grad, atol=1e-5, rtol=1e-5)


def test_conformal_g2_fused_flag_exposed_and_cpu_parity():
    args = train_sft.parse_args(["--use-fused-conformal-g2"])
    assert args.use_fused_conformal_g2 is True
    torch.manual_seed(0)
    overlay = _tiny_v4_overrides(use_fused_conformal_g2=False)
    m_base = build_model(
        get_preset_config("looped_engram_50m_v4", **overlay),
        load_canon_from_tokenizer=False,
    )
    m_fused = build_model(
        get_preset_config(
            "looped_engram_50m_v4", **_tiny_v4_overrides(use_fused_conformal_g2=True)
        ),
        load_canon_from_tokenizer=False,
    )
    m_fused.load_state_dict(m_base.state_dict(), strict=True)
    assert m_base.step_cond.use_fused_ops is False
    assert m_fused.step_cond.use_fused_ops is True
    m_fused.set_fused_ops(False)
    assert m_fused.step_cond.use_fused_ops is False
    m_fused.set_fused_ops(True)
    # With use_fused_ops restored from cfg default False, conformal stays opt-in?
    # set_fused_ops uses cfg.use_fused_conformal_g2 for the gated conformal path.
    assert m_fused.step_cond.use_fused_ops is True
    x = torch.randint(5, 100, (1, 8))
    m_base.eval()
    m_fused.eval()
    with torch.no_grad():
        lb = m_base(x, num_loops=3, return_logits=True).logits
        lf = m_fused(x, num_loops=3, return_logits=True).logits
    torch.testing.assert_close(lf, lb, atol=1e-5, rtol=1e-4)
    y = torch.randint(5, 100, (1, 8))
    m_base.zero_grad()
    m_fused.zero_grad()
    ob = m_base(x, targets=y, num_loops=3, deep_supervision="final_only")
    of = m_fused(x, targets=y, num_loops=3, deep_supervision="final_only")
    ob.loss.backward()
    of.loss.backward()
    for (n, pb), (_, pf) in zip(
        m_base.named_parameters(), m_fused.named_parameters()
    ):
        if pb.grad is not None or pf.grad is not None:
            torch.testing.assert_close(pf.grad, pb.grad, atol=1e-4, rtol=1e-3)
