"""Unit tests for LoopCD (Loop-wise Contrastive Decoding) in model.py, chat.py, and eval_reasoning.py."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

import chat
import eval_reasoning as er
from config import ModelConfig
from model import LoopedKVCache, apply_loopcd_logits, build_model


def _make_tiny_looped_model(*, use_engram: bool = True) -> tuple[torch.nn.Module, ModelConfig]:
    torch.manual_seed(1234)
    cfg = ModelConfig(
        variant="looped_engram_50m" if use_engram else "looped_50m",
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_emb=32,
        vocab_size=256,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=6,
        use_engram=use_engram,
        engram_core_layer_idx=1,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        use_fused_ops=False,
    )
    model = build_model(cfg)
    model.eval()
    return model, cfg


class _TinyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(250, 10 + (ord(c) % 200)) for c in text] or [10]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok == "<|im_end|>":
            return 2
        if tok == "<|endoftext|>":
            return 3
        if tok == "<|im_start|>":
            return 4
        return -1


@torch.no_grad()
def test_loopcd_disabled_and_alpha_zero_match_baseline_exactly():
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 10))

    base = model(x, num_loops=4).logits
    none_out = model(x, num_loops=4, loopcd_mode="none", loopcd_early_loop=2, loopcd_alpha=0.5).logits
    logits_a0 = model(x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=2, loopcd_alpha=0.0).logits
    hidden_a0 = model(x, num_loops=4, loopcd_mode="hidden", loopcd_early_loop=2, loopcd_alpha=0.0).logits

    assert torch.equal(base, none_out)
    assert torch.equal(base, logits_a0)
    assert torch.equal(base, hidden_a0)


@torch.no_grad()
def test_loopcd_logits_matches_manual_formula_and_beta_mask():
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 8))

    exits = model(x, num_loops=4, return_exit_hiddens=True).exit_hiddens
    assert exits is not None and len(exits) == 4
    z_early = model._project_logits_from_emb(exits[1])  # early_loop=2 -> idx 1
    z_final = model._project_logits_from_emb(exits[3])  # final loop=4 -> idx 3

    alpha = 0.5
    out = model(x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=2, loopcd_alpha=alpha)
    expected = z_final + alpha * (z_final - z_early)
    assert torch.allclose(out.logits, expected, atol=1e-5, rtol=1e-5)

    # With adaptive plausibility cutoff beta=0.2
    beta = 0.2
    out_beta = model(
        x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=2, loopcd_alpha=alpha, loopcd_beta=beta
    )
    probs_f = torch.softmax(z_final.float(), dim=-1)
    max_p = probs_f.max(dim=-1, keepdim=True).values
    plausible = probs_f >= beta * max_p
    expected_beta = expected.masked_fill(~plausible, float("-inf"))
    assert torch.equal(torch.isinf(out_beta.logits), ~plausible)
    assert torch.allclose(
        out_beta.logits[plausible], expected_beta[plausible], atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("mode,beta", [("hidden", 0.0), ("logits", 0.0), ("logits", 0.1)])
@torch.no_grad()
def test_loopcd_kv_cache_matches_full_sequence_forward(mode: str, beta: float):
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 12))
    alpha = 0.4
    early_loop = 2
    num_loops = 4

    full_out = model(
        x,
        num_loops=num_loops,
        loopcd_mode=mode,
        loopcd_early_loop=early_loop,
        loopcd_alpha=alpha,
        loopcd_beta=beta,
    ).logits

    # Prefill first 7 tokens, then decode 5 tokens one-by-one with LoopedKVCache
    cache = LoopedKVCache(max_seq_len=64)
    prefill = model(
        x[:, :7],
        num_loops=num_loops,
        past_key_values=cache,
        use_cache=True,
        loopcd_mode=mode,
        loopcd_early_loop=early_loop,
        loopcd_alpha=alpha,
        loopcd_beta=beta,
    )
    cache = prefill.past_key_values
    assert torch.allclose(prefill.logits, full_out[:, :7, :], atol=1e-4, rtol=1e-4)

    step_logits = [prefill.logits]
    for t in range(7, x.shape[1]):
        step = model(
            x[:, t : t + 1],
            num_loops=num_loops,
            past_key_values=cache,
            use_cache=True,
            loopcd_mode=mode,
            loopcd_early_loop=early_loop,
            loopcd_alpha=alpha,
            loopcd_beta=beta,
        )
        cache = step.past_key_values
        step_logits.append(step.logits)

    cat_logits = torch.cat(step_logits, dim=1)
    finite_mask = torch.isfinite(full_out)
    assert torch.equal(torch.isfinite(cat_logits), finite_mask)
    assert torch.allclose(cat_logits[finite_mask], full_out[finite_mask], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode,beta", [("hidden", 0.0), ("logits", 0.0), ("logits", 0.15)])
@torch.no_grad()
def test_loopcd_fast_final_hidden_path_matches_return_logits(mode: str, beta: float):
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 9))
    alpha = 0.5

    ref = model(
        x,
        num_loops=4,
        return_logits=True,
        loopcd_mode=mode,
        loopcd_early_loop=2,
        loopcd_alpha=alpha,
        loopcd_beta=beta,
    ).logits[:, -1, :]

    fast = model(
        x,
        num_loops=4,
        return_logits=False,
        return_final_hidden=True,
        loopcd_mode=mode,
        loopcd_early_loop=2,
        loopcd_alpha=alpha,
        loopcd_beta=beta,
    )
    got = model._project_logits_from_emb(fast.final_hidden[:, -1:, :]).squeeze(1)
    if fast.loopcd_early_hidden is not None:
        early = model._project_logits_from_emb(fast.loopcd_early_hidden[:, -1:, :]).squeeze(1)
        got = apply_loopcd_logits(got, early, alpha=alpha, beta=beta)

    finite = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(got), finite)
    assert torch.allclose(got[finite], ref[finite], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_loopcd_validation_errors():
    model, _ = _make_tiny_looped_model(use_engram=False)
    x = torch.randint(5, 250, (1, 4))

    with pytest.raises(ValueError, match="loopcd_mode"):
        model(x, num_loops=4, loopcd_mode="bad", loopcd_alpha=0.5)
    with pytest.raises(ValueError, match="loopcd_alpha"):
        model(x, num_loops=4, loopcd_mode="logits", loopcd_alpha=-0.1)
    with pytest.raises(ValueError, match="loopcd_beta"):
        model(x, num_loops=4, loopcd_mode="logits", loopcd_alpha=0.5, loopcd_beta=1.5)
    with pytest.raises(ValueError, match="loopcd_early_loop"):
        model(x, num_loops=4, loopcd_mode="hidden", loopcd_early_loop=4, loopcd_alpha=0.5)
    with pytest.raises(ValueError, match="loopcd_early_loop"):
        model(x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=0, loopcd_alpha=0.5)


@pytest.mark.parametrize("mode", ["none", "hidden", "logits"])
@torch.no_grad()
def test_loopcd_chat_and_eval_reasoning_integration(mode: str):
    model, cfg = _make_tiny_looped_model(use_engram=True)
    tok = _TinyTokenizer()
    device = torch.device("cpu")

    gen_cfg = chat.GenerationConfig(
        temperature=0.0,
        max_new_tokens=6,
        num_loops=4,
        raw=True,
        stop_ids={2},
        loopcd_mode=mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.5 if mode != "none" else 0.0,
        loopcd_beta=0.1 if mode == "logits" else 0.0,
    )
    chunks = list(
        chat.stream_generate(model, tok, [10, 11, 12, 13], gen_cfg, cfg, device, torch.float32)
    )
    assert isinstance("".join(chunks), str)

    outs = er.generate_custom(
        model=model,
        tokenizer=tok,
        prompts=["2+2=?", "3+3=?"],
        max_new_tokens=6,
        max_think_tokens=4,
        max_seq_len=cfg.max_seq_len,
        num_loops=4,
        batch_size=2,
        device=device,
        autocast_ctx=nullcontext,
        loopcd_mode=mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.5 if mode != "none" else 0.0,
        loopcd_beta=0.1 if mode == "logits" else 0.0,
    )
    assert len(outs) == 2
