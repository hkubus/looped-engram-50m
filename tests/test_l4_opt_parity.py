"""Strict numerical/mathematical parity tests for L4 speed optimizations."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from config import get_preset_config
from eval_mc import MCItem, evaluate_task, score_completion
from model import build_model
import train as train_mod


class _DummyByteTokenizer:
    """Deterministic byte-level tokenizer with a BPE-like merge edge case."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Simulate a BPE boundary merge when "ab" appears together
        ids: list[int] = []
        i = 0
        raw = text.encode("utf-8")
        while i < len(raw):
            if i + 1 < len(raw) and raw[i] == ord("a") and raw[i + 1] == ord("b"):
                ids.append(250 % self.vocab_size)
                i += 2
            else:
                ids.append(1 + (raw[i] % (self.vocab_size - 10)))
                i += 1
        return ids


def _tiny_model(variant: str):
    overrides = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
    )
    if variant == "plain_50m":
        overrides["n_layers"] = 3
    else:
        overrides.update(
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            default_num_loops=4,
            max_loops=6,
        )
    if variant == "looped_engram_50m":
        overrides.update(
            engram_d_head=4,
            engram_2gram_primes=(31, 37),
            engram_3gram_primes=(41, 43),
            engram_core_layer_idx=1,
            engram_dropout=0.0,
        )
    cfg = get_preset_config(variant, **overrides)
    torch.manual_seed(123)
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()
    return model, cfg


@pytest.mark.parametrize("variant", ["plain_50m", "looped_50m", "looped_engram_50m"])
def test_return_final_hidden_parity_and_single_coda(variant: str):
    model, _ = _tiny_model(variant)
    x = torch.randint(1, 250, (3, 17))

    with torch.inference_mode():
        out_full = model(x, return_logits=True)
        coda_calls = 0
        if hasattr(model, "_run_coda_residual"):
            orig_coda = model._run_coda_residual

            def counted_coda(*args, **kwargs):
                nonlocal coda_calls
                coda_calls += 1
                return orig_coda(*args, **kwargs)

            model._run_coda_residual = counted_coda  # type: ignore[method-assign]

        out_hid = model(x, return_logits=False, return_final_hidden=True)
        proj_logits = F.linear(out_hid.final_hidden, model.tok_emb.weight)

    assert out_hid.logits is None
    assert out_hid.final_hidden is not None
    assert out_hid.final_hidden.shape == (3, 17, model.cfg.d_emb)
    if hasattr(model, "_run_coda_residual"):
        assert coda_calls == 1, f"expected 1 coda call, got {coda_calls}"

    torch.testing.assert_close(proj_logits, out_full.logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("variant", ["plain_50m", "looped_50m", "looped_engram_50m"])
def test_eval_mc_batched_vs_unbatched_exact_parity(variant: str):
    model, cfg = _tiny_model(variant)
    tok = _DummyByteTokenizer(vocab_size=cfg.vocab_size)
    dev = torch.device("cpu")

    # Mix of lengths, BPE boundary merge ("a" + "b"), truncation (> max_seq_len), and empty completion.
    items = [
        MCItem(context="short ctx", choices=[" yes", " no longer ending", " maybe"], label=1),
        MCItem(context="merge test a", choices=["b boundary", "c normal"], label=0),
        MCItem(context="x " * 40, choices=[" tail1", " tail2 longer"], label=0),
        MCItem(context="empty comp", choices=["", " valid"], label=1),
        MCItem(context="medium context sentence here", choices=[" a", " bb", " ccc", " dddd"], label=2),
    ]

    # Reference: naive full-logits score per completion
    for item in items:
        for ch in item.choices:
            s_raw, s_norm = score_completion(
                model, tok, item.context, ch, dev, cfg.max_seq_len, None, nullcontext
            )
            # Compute naive full-logits reference directly
            ctx_ids = tok.encode(item.context)
            full_ids = tok.encode(item.context + ch)
            if full_ids[: len(ctx_ids)] != ctx_ids:
                full_ids = ctx_ids + tok.encode(ch)
            start_idx = len(ctx_ids)
            if len(full_ids) > cfg.max_seq_len:
                ov = len(full_ids) - cfg.max_seq_len
                full_ids = full_ids[ov:]
                start_idx = max(1, start_idx - ov)
            if len(full_ids) < 2 or start_idx >= len(full_ids):
                assert s_raw == -1e9 and s_norm == -1e9
            else:
                inp = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)
                tgt = torch.tensor(full_ids[1:], dtype=torch.long)
                with torch.no_grad():
                    logits = model(inp).logits[0]
                lo = max(0, start_idx - 1)
                lp = F.log_softmax(logits[lo:].float(), dim=-1).gather(
                    -1, tgt[lo:].unsqueeze(-1)
                ).squeeze(-1)
                ref_raw = float(lp.sum().item())
                ref_char_len = max(1, len(ch[1:] if ch.startswith(" ") else ch))
                ref_norm = ref_raw / ref_char_len
                assert abs(s_raw - ref_raw) < 1e-4
                assert abs(s_norm - ref_norm) < 1e-4

    # Batched vs batch_size=1 exact accuracy parity (including small max_tokens_per_batch and lm_head_chunk_size)
    res_bs1 = evaluate_task(
        model, tok, "hellaswag", items, dev, cfg.max_seq_len, None, nullcontext, batch_size=1
    )
    res_bs8 = evaluate_task(
        model,
        tok,
        "hellaswag",
        items,
        dev,
        cfg.max_seq_len,
        None,
        nullcontext,
        batch_size=8,
        max_tokens_per_batch=100,
        lm_head_chunk_size=7,
    )
    assert res_bs8["n"] == res_bs1["n"] == len(items)
    assert res_bs8["acc"] == res_bs1["acc"]
    assert res_bs8["acc_norm"] == res_bs1["acc_norm"]

    # WinoGrande sentinel path parity
    wg_items = [
        MCItem(context="The trophy didn't fit because <<<OPT>>> was too big.", choices=["the suitcase", "the trophy"], label=1),
        MCItem(context="a<<<OPT>>>b suffix", choices=["a", "z"], label=0),
    ]
    wg_bs1 = evaluate_task(
        model, tok, "winogrande", wg_items, dev, cfg.max_seq_len, None, nullcontext, batch_size=1
    )
    wg_bs4 = evaluate_task(
        model, tok, "winogrande", wg_items, dev, cfg.max_seq_len, None, nullcontext, batch_size=4
    )
    assert wg_bs4["acc"] == wg_bs1["acc"]
    assert wg_bs4["acc_norm"] == wg_bs1["acc_norm"]


@pytest.mark.parametrize("variant", ["looped_50m", "looped_engram_50m"])
def test_evaluate_val_final_only_parity_and_single_coda(variant: str):
    model, _ = _tiny_model(variant)
    dev = torch.device("cpu")
    val_batches = [
        (torch.randint(1, 250, (2, 16)), torch.randint(1, 250, (2, 16)))
        for _ in range(3)
    ]

    # Reference with deep_supervision="full"
    with torch.no_grad():
        ref_losses = [
            float(model(x, targets=y, deep_supervision="full").final_loss.item())
            for x, y in val_batches
        ]
    ref_mean = sum(ref_losses) / len(ref_losses)

    coda_calls = 0
    orig_coda = model._run_coda_residual

    def counted_coda(*args, **kwargs):
        nonlocal coda_calls
        coda_calls += 1
        return orig_coda(*args, **kwargs)

    model._run_coda_residual = counted_coda  # type: ignore[method-assign]
    val_loss, _ = train_mod.evaluate_val(model, val_batches, dev, nullcontext)

    assert coda_calls == len(val_batches), f"expected {len(val_batches)} coda calls, got {coda_calls}"
    assert abs(val_loss - ref_mean) < 1e-5


def test_train_fused_log_sync_smoke(tmp_path: Path):
    out_dir = tmp_path / "run_looped"
    args = train_mod.parse_args(
        [
            "--variant",
            "looped_50m",
            "--out-dir",
            str(out_dir),
            "--synthetic",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--optimizer",
            "muon",
            "--deep-supervision",
            "stochastic",
            "--seq-len",
            "32",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--max-steps",
            "4",
            "--log-every",
            "2",
            "--eval-every",
            "4",
            "--save-every",
            "0",
            "--val-batches",
            "2",
        ]
    )
    summary = train_mod.train(args)
    assert summary["steps"] == 4
    lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_logs = [r for r in lines if "loss" in r]
    assert [r["step"] for r in train_logs] == [1, 2, 4]
    assert all(r["loss"] > 0.0 for r in train_logs)
