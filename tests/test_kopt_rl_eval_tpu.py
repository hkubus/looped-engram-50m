"""Tests for the decode / GRPO / eval / TPU throughput optimizations.

Covers, on CPU with tiny models:
  chat.py           stream_generate runs under no_grad; load_checkpoint freezes
                    params so the quad-RBF w_h2 cache hits; the batched [B, V]
                    sampler matches the per-row reference.
  train_grpo.py     single-pass (sampled, tok_lp) exactness; frozen chat-anchor
                    ref-logprob cache keys and hit behavior; hoisted quad weight
                    built once per logprob call; per-model forward-signature
                    cache; batched logprob permutation invariance.
  eval_mc.py        batched pre-tokenization parity; adaptive prefix-KV sharing
                    partition gates (short-ctx/long-tail skip) and end-to-end
                    score parity with prefix sharing on vs off.
  eval_reasoning.py early LoopCD quad threading; length-binned batching with
                    left-pad attention_mask parity; single autocast entry.
  scripts/          stage 3 SFT pad/prefetch flags on both train_sft.py commands.
  jax_pretrain/     --use-splash-attn plumbing + CPU interpret-mode hook,
                    --shard-engram plan default, prefetch floor, lax.cond NaN
                    guard, zero-weight exit skip, streaming tar round-trip.
"""

from __future__ import annotations

import json
import re
import string
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import chat
import eval_mc
import eval_reasoning as er
import train_grpo
import model as torch_model
from config import looped_engram_50m_v4
from model import LoopedTransformer, build_model

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


class _CharTokenizer:
    """Deterministic char-level tokenizer; ids 0..2 reserved for specials."""

    bos_token_id = None
    add_bos_token = False
    eos_token_id = 2

    def __init__(self) -> None:
        self.char2id = {ch: i + 3 for i, ch in enumerate(string.printable)}
        self.vocab_size = len(self.char2id) + 3

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {
            "<|endoftext|>": 0,
            "<|im_end|>": 1,
            "<|im_start|>": 2,
            "<think>": 3,
            "</think>\n": 4,
        }.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "</think>\n":
            return [4]
        return [self.char2id[ch] for ch in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self.char2id.items()}
        inv.update({0: "", 1: "", 2: "", 3: "<think>", 4: "</think>\n"})
        return "".join(inv.get(int(i), "") for i in ids)


def _tiny_v4_cfg(vocab_size: int = 256, **overrides):
    base = dict(
        vocab_size=vocab_size,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_seq_len=128,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        ce_chunk_size=16,
        use_quad_rbf_head=False,
    )
    base.update(overrides)
    return looped_engram_50m_v4(**base)


def _tiny_quad_model(seed: int = 0, c_det: float = 0.5, vocab_size: int = 256) -> LoopedTransformer:
    torch.manual_seed(seed)
    model = LoopedTransformer(_tiny_v4_cfg(vocab_size=vocab_size, use_quad_rbf_head=True))
    model.eval()
    with torch.no_grad():
        model.quad_c_det.fill_(c_det)
    return model


# ---------------------------------------------------------------------------
# chat.py
# ---------------------------------------------------------------------------


def test_stream_generate_iterates_under_no_grad(monkeypatch):
    """The no_grad context must cover next() calls, not just generator creation."""
    seen: list[bool] = []

    def spy_impl(*args, **kwargs):
        seen.append(torch.is_grad_enabled())
        yield "x"
        seen.append(torch.is_grad_enabled())

    monkeypatch.setattr(chat, "_stream_generate_impl", spy_impl)
    with torch.enable_grad():
        it = chat.stream_generate(None, None, [], None, None, None, None)
        assert seen == []  # lazy generator: nothing runs at creation
        assert next(it) == "x"
        assert list(it) == []
        assert torch.is_grad_enabled()  # grad mode restored after exhaustion
    assert seen == [False, False]


def test_load_checkpoint_freezes_params_and_enables_quad_weight_cache(tmp_path, monkeypatch):
    """Frozen params keep the quad w_h2 cache active even with grad enabled."""
    torch.manual_seed(0)
    cfg = _tiny_v4_cfg(use_quad_rbf_head=True)
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": m.state_dict(), "step": 5}, ckpt)

    loaded, _, _ = chat.load_checkpoint(ckpt, device_arg="cpu", dtype_arg="fp32")
    assert all(not p.requires_grad for p in loaded.parameters())

    builds: list[int] = []
    real_h2 = torch_model.quad_rbf_weight_h2

    def counting_h2(w, out_dtype):
        builds.append(1)
        return real_h2(w, out_dtype)

    monkeypatch.setattr(torch_model, "quad_rbf_weight_h2", counting_h2)
    with torch.enable_grad():
        first = loaded._quad_weight_h2(torch.float32)
        second = loaded._quad_weight_h2(torch.float32)
    assert first is second  # cache hit returns the identical tensor
    assert len(builds) == 1  # built once, not per call

    # contrast: an unfrozen model with grad enabled bypasses the cache
    builds.clear()
    fresh = build_model(cfg, load_canon_from_tokenizer=False)
    fresh.eval()
    with torch.enable_grad():
        a = fresh._quad_weight_h2(torch.float32)
        b = fresh._quad_weight_h2(torch.float32)
    assert a is not b
    assert len(builds) == 2


def test_sample_next_token_batch_matches_per_row_reference(monkeypatch):
    """Batched [B, V] filters must match the per-row sampler exactly."""
    torch.manual_seed(0)
    logits = torch.randn(3, 17)
    captured: list[torch.Tensor] = []

    def fake_multinomial(probs, *args, **kwargs):
        captured.append(probs.detach().clone())
        return probs.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    kw = dict(temperature=0.8, top_p=0.8, top_k=5, min_p=0.05)
    got = chat.sample_next_token_batch(logits, **kw)
    batched_probs = captured[0]
    assert batched_probs.shape == (3, 17)  # one batched [B, V] call
    expected = [chat.sample_next_token(row, **kw) for row in logits]
    row_probs = captured[1:]
    assert got == expected
    assert len(row_probs) == 3
    for i in range(3):
        torch.testing.assert_close(
            batched_probs[i], row_probs[i].reshape(-1), rtol=1e-5, atol=1e-6
        )


# ---------------------------------------------------------------------------
# train_grpo.py
# ---------------------------------------------------------------------------


def test_sample_next_token_single_pass_logprob_exact():
    """tok_lp from the sampler must equal gather - logsumexp with max_diff == 0."""
    torch.manual_seed(0)
    logits = torch.randn(2, 33)
    for top_p, top_k in ((0.95, 8), (1.0, 0)):
        sampled, tok_lp = train_grpo._sample_next_token(
            logits,
            temperature=0.8,
            top_p=top_p,
            top_k_prefilter=top_k,
            generator=torch.Generator().manual_seed(7),
            return_logprob=True,
        )
        assert tok_lp is not None
        scaled = logits.float() / 0.8
        picked = scaled.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        ref = picked - torch.logsumexp(scaled, dim=-1, keepdim=True).squeeze(-1)
        max_diff = (tok_lp - ref).abs().max().item()
        assert max_diff == 0.0
        # independent reference: full-vocab log_softmax gather
        ref_ls = F.log_softmax(scaled, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(tok_lp, ref_ls, rtol=1e-5, atol=1e-6)


def test_chat_anchor_ref_logprob_cache_hits(monkeypatch):
    """Duplicate anchor rows must not re-forward the frozen ref model."""
    policy, ref_model = object(), object()
    item = ([1, 2], [3, 4])
    cache: dict = {}
    ref_calls: list = []
    policy_calls: list = []

    def fake_compute(model, prompts, comps, **kw):
        if model is ref_model:
            ref_calls.append((list(prompts), list(comps)))
            return [torch.tensor([-0.3]) for _ in prompts]
        policy_calls.append((list(prompts), list(comps)))
        return [torch.tensor([-0.2], requires_grad=True) for _ in prompts]

    monkeypatch.setattr(train_grpo, "compute_completion_logprobs_batch", fake_compute)
    kw = dict(mode="kl", weight=1.0, num_loops=4, temperature=0.8, ref_logprob_cache=cache)
    train_grpo.accumulate_chat_anchor_grads(policy, ref_model, [item, item], **kw)
    train_grpo.accumulate_chat_anchor_grads(policy, ref_model, [item, item], **kw)
    # one ref forward total for the duplicated row across both calls
    assert len(ref_calls) == 1
    assert list(cache.keys()) == [((1, 2), (3, 4), 4, 0.8)]
    # the policy path still runs once per call
    assert len(policy_calls) == 2
    # a different temperature is a different key and forces one more ref forward
    kw2 = dict(kw)
    kw2["temperature"] = 0.9
    train_grpo.accumulate_chat_anchor_grads(policy, ref_model, [item], **kw2)
    assert len(ref_calls) == 2
    assert len(cache) == 2


def test_hoisted_quad_weight_built_once_per_logprob_call(monkeypatch):
    """The quad w_h2 must be built once per call, not once per chunk."""
    model = _tiny_quad_model()
    calls: list = []
    real = model._quad_weight_h2

    def spy(out_dtype):
        calls.append(out_dtype)
        return real(out_dtype)

    monkeypatch.setattr(model, "_quad_weight_h2", spy)
    prompt = [2, 20, 21, 22, 3]
    comp = [4, 30, 31, 5, 7, 33, 3]
    with torch.no_grad():
        lp = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=4, logprob_chunk_size=1
        )
    assert lp.shape == (len(comp),)
    assert len(calls) == 1  # 7 chunks, one hoisted build

    calls.clear()
    with torch.no_grad():
        lps = train_grpo.compute_completion_logprobs_batch(
            model, [prompt, prompt], [comp, comp[:4]], num_loops=4, logprob_chunk_size=1
        )
    assert [tuple(x.shape) for x in lps] == [(7,), (4,)]
    assert len(calls) == 1


def test_forward_param_names_cached_per_model(monkeypatch):
    """Forward signatures are inspected once per model and invalidated on swap."""

    class Tiny(torch.nn.Module):
        def forward(self, x, num_loops=None):
            return x

    model = Tiny()
    real_signature = train_grpo.inspect.signature
    sig_calls: list = []

    def signature_spy(obj):
        sig_calls.append(obj)
        return real_signature(obj)

    monkeypatch.setattr(train_grpo.inspect, "signature", signature_spy)
    first = train_grpo._forward_param_names(model)
    second = train_grpo._forward_param_names(model)
    assert first is second
    assert len(sig_calls) == 1
    assert train_grpo._FWD_PARAM_CACHE[model][1] is first

    def new_forward(self, x, num_loops=None, extra=None):
        return x

    monkeypatch.setattr(model, "forward", new_forward.__get__(model))
    third = train_grpo._forward_param_names(model)
    assert len(sig_calls) == 2  # re-inspected after the forward changed
    assert "extra" in third


def test_batched_completion_logprobs_permutation_invariant():
    """Right-padding invariance: input order must not change per-row logprobs."""
    model = _tiny_quad_model()
    prompts = [[2, 20, 21], [2, 20, 21, 22, 3, 7], [2, 3]]
    comps = [[4, 30, 31], [4, 5], [4, 30, 31, 5, 7]]
    with torch.no_grad():
        base = train_grpo.compute_completion_logprobs_batch(model, prompts, comps, num_loops=4)
        order = [2, 0, 1]
        perm = train_grpo.compute_completion_logprobs_batch(
            model,
            [prompts[i] for i in order],
            [comps[i] for i in order],
            num_loops=4,
        )
    restored: list = [None] * len(prompts)
    for j, i in enumerate(order):
        restored[i] = perm[j]
    for expected, got in zip(base, restored):
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# eval_mc.py
# ---------------------------------------------------------------------------


def test_encode_batch_matches_per_text_encode():
    """Batched pre-tokenization must be identical to per-text encode, with fallback."""
    tok = _CharTokenizer()
    texts = ["hello world", "abc", ""]
    reference = [tok.encode(t, add_special_tokens=False) for t in texts]

    # non-callable tokenizer falls back to per-text encode
    assert eval_mc._encode_batch(tok, texts) == reference

    class CallTok(_CharTokenizer):
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [self.encode(t, add_special_tokens=False) for t in texts]}

    assert eval_mc._encode_batch(CallTok(), texts) == reference

    class BadTok(_CharTokenizer):
        def __call__(self, texts, add_special_tokens=False):
            raise RuntimeError("boom")

    assert eval_mc._encode_batch(BadTok(), texts) == reference
    assert eval_mc._encode_batch(tok, []) == []


def test_tokenize_completion_precomputed_full_ids_parity():
    """Passing precomputed full ids must not change tokenization results."""
    tok = _CharTokenizer()
    ctx, comp = "the cat sat", " mat"
    full = tok.encode(ctx + comp, add_special_tokens=False)
    legacy = eval_mc._tokenize_completion(tok, ctx, comp, 128, full_ids=None)
    precomputed = eval_mc._tokenize_completion(tok, ctx, comp, 128, full_ids=full)
    assert legacy is not None and precomputed is not None
    assert legacy == precomputed


def _mc_entry(item_idx, choice_idx, inp_ids, lo):
    tgt = list(range(lo, len(inp_ids)))
    return (item_idx, choice_idx, inp_ids, tgt, lo, 4, 4)


def test_partition_prefix_kv_groups_adaptive_gates():
    """Short-ctx/long-tail items must skip prefix sharing; sort by (max_tail, ctx)."""
    # shareable: common prefix lo=8, longest tail 8 <= lo
    entries = [_mc_entry(0, 0, list(range(12)), 8), _mc_entry(0, 1, list(range(16)), 8)]
    groups, remaining = eval_mc._partition_prefix_kv_groups(entries)
    assert len(groups) == 1 and remaining == []
    assert groups[0]["max_tail"] == 8

    # PIQA-like short-ctx/long-tail: tail 9 > lo 8 -> skip
    entries = [_mc_entry(0, 0, list(range(17)), 8), _mc_entry(0, 1, list(range(12)), 8)]
    groups, remaining = eval_mc._partition_prefix_kv_groups(entries)
    assert groups == [] and len(remaining) == 2

    # common prefix below min_prefix=8 -> skip
    entries = [_mc_entry(0, 0, list(range(11)), 7), _mc_entry(0, 1, list(range(14)), 7)]
    groups, remaining = eval_mc._partition_prefix_kv_groups(entries)
    assert groups == [] and len(remaining) == 2

    # zero-length tail -> skip
    entries = [_mc_entry(0, 0, list(range(8)), 8), _mc_entry(0, 1, list(range(8)), 8)]
    groups, remaining = eval_mc._partition_prefix_kv_groups(entries)
    assert groups == [] and len(remaining) == 2

    # divergent prefixes -> skip
    entries = [_mc_entry(0, 0, list(range(12)), 8), _mc_entry(0, 1, list(range(100, 116)), 8)]
    groups, remaining = eval_mc._partition_prefix_kv_groups(entries)
    assert groups == [] and len(remaining) == 2

    # single choice -> skip
    groups, remaining = eval_mc._partition_prefix_kv_groups([_mc_entry(0, 0, list(range(12)), 8)])
    assert groups == [] and len(remaining) == 1

    # sort key is (max_tail, prefix_len), never context length alone
    entries = [
        _mc_entry(0, 0, list(range(16)), 8),
        _mc_entry(0, 1, list(range(16)), 8),   # item 0: max_tail 8, ctx 8
        _mc_entry(1, 0, list(range(16)), 12),
        _mc_entry(1, 1, list(range(16)), 12),  # item 1: max_tail 4, ctx 12
    ]
    groups, _ = eval_mc._partition_prefix_kv_groups(entries)
    assert [(g["max_tail"], len(g["prefix_ids"])) for g in groups] == [(4, 12), (8, 8)]


def test_evaluate_task_prefix_kv_cache_parity_and_skip(monkeypatch):
    """Prefix sharing must change nothing numerically and skip unsafe items."""
    torch.manual_seed(0)
    tok = _CharTokenizer()
    model = LoopedTransformer(_tiny_v4_cfg(vocab_size=tok.vocab_size)).eval()
    items = [
        # long context, short tails: shareable
        eval_mc.MCItem(context="the cat sat on the mat ", choices=["purr", "sleep"], label=0),
        # PIQA-like short context with a long tail: must skip prefix sharing
        eval_mc.MCItem(context="q?", choices=[" a long answer choice here", " b"], label=0),
        # context 8 tokens but tail longer than the context: must skip
        eval_mc.MCItem(context="abcdefgh", choices=[" 0123456789abcdefghij", " xy"], label=1),
    ]
    kw = dict(batch_size=8, max_tokens_per_batch=4096, collect_preds=True)
    res_off = eval_mc.evaluate_task(
        model, tok, "sciq", items, torch.device("cpu"), 128, 2, nullcontext,
        prefix_kv_cache=False, **kw,
    )

    scored_groups: list = []
    real_score = eval_mc._score_prefix_kv_groups

    def spy_score(m, groups, **kwargs):
        scored_groups.append([g["item_idx"] for g in groups])
        return real_score(m, groups, **kwargs)

    monkeypatch.setattr(eval_mc, "_score_prefix_kv_groups", spy_score)
    res_on = eval_mc.evaluate_task(
        model, tok, "sciq", items, torch.device("cpu"), 128, 2, nullcontext,
        prefix_kv_cache=True, **kw,
    )

    # only the shareable item went through the prefix-KV path
    assert scored_groups == [[0]]
    for p_off, p_on in zip(res_off["preds"], res_on["preds"]):
        assert p_off["pred"] == p_on["pred"]
        assert p_off["pred_norm"] == p_on["pred_norm"]
        torch.testing.assert_close(
            torch.tensor(p_on["loglikelihoods"]),
            torch.tensor(p_off["loglikelihoods"]),
            rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            torch.tensor(p_on["loglikelihoods_norm"]),
            torch.tensor(p_off["loglikelihoods_norm"]),
            rtol=1e-5, atol=1e-6,
        )
    # skipped items ride the standard path in both runs: bit-identical scores
    for idx in (1, 2):
        assert res_off["preds"][idx]["loglikelihoods"] == res_on["preds"][idx]["loglikelihoods"]


# ---------------------------------------------------------------------------
# eval_reasoning.py
# ---------------------------------------------------------------------------


def test_resolve_early_loopcd_pair_selection():
    """Early LoopCD pair resolution: direct pair first, clamped exit fallback when direct quad is absent."""
    out_direct = SimpleNamespace(
        loopcd_early_hidden="H_direct",
        loopcd_early_quad="Q_direct",
        exit_hiddens=["h0", "h1", "h2", "h3"],
        exit_quad_hiddens=["q0", "q1", "q2", "q3"],
    )
    # Direct loopcd_early_quad takes priority over exit_hiddens when quad is wanted.
    assert er._resolve_early_loopcd_pair(out_direct, 2, True) == ("H_direct", "Q_direct")
    # Quad not wanted -> direct hidden, no quad.
    assert er._resolve_early_loopcd_pair(out_direct, 2, False) == ("H_direct", None)

    # Without direct loopcd_early_quad, fall back to clamped (exit_hiddens, exit_quad_hiddens).
    out_fallback = SimpleNamespace(
        loopcd_early_hidden="H_direct",
        loopcd_early_quad=None,
        exit_hiddens=["h0", "h1", "h2", "h3"],
        exit_quad_hiddens=["q0", "q1", "q2", "q3"],
    )
    # early_loop_eff=2 -> r_eff = 1
    assert er._resolve_early_loopcd_pair(out_fallback, 2, True) == ("h1", "q1")
    # clamped to len-2
    assert er._resolve_early_loopcd_pair(out_fallback, 99, True) == ("h2", "q2")
    assert er._resolve_early_loopcd_pair(out_fallback, 0, True) == ("h0", "q0")

    # No direct quad and no exit lists -> fall back to direct hidden without quad.
    out_no_exits = SimpleNamespace(
        loopcd_early_hidden="H_direct",
        loopcd_early_quad=None,
        exit_hiddens=None,
        exit_quad_hiddens=None,
    )
    assert er._resolve_early_loopcd_pair(out_no_exits, 2, True) == ("H_direct", None)


def _gen_kwargs(**overrides):
    kw = dict(
        max_new_tokens=4,
        max_think_tokens=64,
        max_seq_len=128,
        num_loops=2,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
        temperature=0.0,
    )
    kw.update(overrides)
    return kw


def test_left_padded_batch_matches_solo_greedy(monkeypatch):
    """Left-pad + attention_mask batching must be identical to solo generation."""
    torch.manual_seed(0)
    tok = _CharTokenizer()
    model = LoopedTransformer(_tiny_v4_cfg(vocab_size=tok.vocab_size)).eval()
    prompts = [[10, 11, 12], [20, 21, 22, 23, 24, 25, 26], [30, 31]]

    masks: list = []
    real_forward = model.forward

    def spy_forward(input_ids, attention_mask=None, past_key_values=None, use_cache=None,
                    num_loops=None, return_logits=True, return_final_hidden=False, **kw):
        masks.append(None if attention_mask is None else attention_mask.detach().clone())
        return real_forward(
            input_ids, attention_mask=attention_mask, past_key_values=past_key_values,
            use_cache=use_cache, num_loops=num_loops, return_logits=return_logits,
            return_final_hidden=return_final_hidden, **kw,
        )

    monkeypatch.setattr(model, "forward", spy_forward)
    batched = er._generate_custom_exact_batch(
        model=model, tokenizer=tok, prompt_id_list=prompts, allow_left_pad=True,
        **_gen_kwargs(),
    )
    solo = [
        er._generate_custom_exact_batch(
            model=model, tokenizer=tok, prompt_id_list=[p], allow_left_pad=True,
            **_gen_kwargs(),
        )[0]
        for p in prompts
    ]
    assert batched == solo

    # the prefill mask left-pads with 0 and marks real tokens with 1
    prefill_mask = masks[0]
    assert prefill_mask is not None
    max_len = max(len(p) for p in prompts)
    assert prefill_mask.shape == (len(prompts), max_len)
    for row, p in zip(prefill_mask.tolist(), prompts):
        assert row == [0] * (max_len - len(p)) + [1] * len(p)


def test_left_pad_requires_allow_and_mask_support():
    tok = _CharTokenizer()
    model = LoopedTransformer(_tiny_v4_cfg(vocab_size=tok.vocab_size)).eval()
    with pytest.raises(ValueError, match="allow_left_pad"):
        er._generate_custom_exact_batch(
            model=model, tokenizer=tok,
            prompt_id_list=[[10, 11, 12], [20, 21, 22, 23, 24, 25, 26]],
            allow_left_pad=False, **_gen_kwargs(),
        )


def test_autocast_entered_once_around_decode_loop():
    """One autocast entry for the whole decode loop, not one per token."""
    tok = _CharTokenizer()
    model = LoopedTransformer(_tiny_v4_cfg(vocab_size=tok.vocab_size)).eval()
    enters: list[int] = []

    class CountCtx:
        def __enter__(self):
            enters.append(1)
            return self

        def __exit__(self, *args):
            return False

    def counting_ctx():
        return CountCtx()

    er._generate_custom_exact_batch(
        model=model, tokenizer=tok, prompt_id_list=[[10, 11, 12]], allow_left_pad=True,
        **_gen_kwargs(autocast_ctx=counting_ctx),
    )
    assert len(enters) == 1


def test_generate_custom_length_binned_batching(monkeypatch):
    """Bins sort by length, split on spread > length_bin_tokens, restore order."""
    lens = {"p10": 10, "p12": 12, "p40": 40, "p42": 42, "p10b": 10}
    monkeypatch.setattr(
        er, "_format_and_truncate_chatml_prompt",
        lambda tokenizer, p, max_len, warn_prefix="": list(range(lens[p])),
    )
    calls: list = []

    def spy_generate(model, tokenizer, prompt_id_list, **kw):
        calls.append(([len(p) for p in prompt_id_list], kw.get("allow_left_pad")))
        return [f"len{len(p)}" for p in prompt_id_list]

    monkeypatch.setattr(er, "_generate_custom_exact_batch", spy_generate)
    tok = _CharTokenizer()

    class MaskModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, num_loops=None):
            return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], input_ids.shape[1], 8))

    class NoMaskModel(torch.nn.Module):
        def forward(self, input_ids, num_loops=None):
            return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], input_ids.shape[1], 8))

    common = dict(
        max_new_tokens=2, max_think_tokens=2, max_seq_len=128, num_loops=2,
        batch_size=4, device=torch.device("cpu"), autocast_ctx=nullcontext,
    )
    prompts_in = ["p42", "p10", "p40", "p12"]  # deliberately unsorted

    # spread 32 <= 256: one bin, left-pad allowed, original order restored
    out = er.generate_custom(MaskModel(), tok, prompts_in, length_bin_tokens=256, **common)
    assert calls == [([10, 12, 40, 42], True)]
    assert out == ["len42", "len10", "len40", "len12"]

    # spread 30 > 5: two bins
    calls.clear()
    out = er.generate_custom(MaskModel(), tok, prompts_in, length_bin_tokens=5, **common)
    assert calls == [([10, 12], True), ([40, 42], True)]
    assert out == ["len42", "len10", "len40", "len12"]

    # model without attention_mask: legacy exact-length bucketing, no left pad
    calls.clear()
    out = er.generate_custom(NoMaskModel(), tok, ["p12", "p10", "p10b"], **common)
    assert calls == [([10, 10], False), ([12], False)]
    assert out == ["len12", "len10", "len10"]


def test_early_loopcd_quad_threaded_into_early_logits(monkeypatch):
    """The early LoopCD projection must receive the quad hidden, not None."""
    tok = _CharTokenizer()
    model = _tiny_quad_model(seed=1, vocab_size=tok.vocab_size)
    proj_calls: list = []
    real_proj = model._project_logits_from_emb

    def spy_proj(h_emb, q_emb=None):
        # keep the q_emb parameter name: _supports_quad_projection inspects it
        proj_calls.append(q_emb is not None)
        return real_proj(h_emb, q_emb)

    monkeypatch.setattr(model, "_project_logits_from_emb", spy_proj)
    gen = dict(
        model=model, tokenizer=tok, prompt_id_list=[[10, 11, 12, 13]], allow_left_pad=True,
        loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5, loopcd_beta=0.1,
    )
    er._generate_custom_exact_batch(**gen, **_gen_kwargs(max_new_tokens=3))
    assert proj_calls, "no logits projections happened"
    assert all(proj_calls), "every projection must carry the quad hidden"

    # mutant: resolver keeps the early hidden but drops the quad -> early
    # projections lose the quad term while final projections keep it
    proj_calls.clear()

    def mutant_resolver(out, early_loop_eff, want_quad):
        exit_h = getattr(out, "exit_hiddens", None)
        if exit_h:
            r_eff = min(max(int(early_loop_eff) - 1, 0), len(exit_h) - 2)
            return exit_h[r_eff], None
        return getattr(out, "loopcd_early_hidden", None), None

    monkeypatch.setattr(er, "_resolve_early_loopcd_pair", mutant_resolver)
    er._generate_custom_exact_batch(**gen, **_gen_kwargs(max_new_tokens=3))
    assert any(not has_q for has_q in proj_calls), "mutant must drop quad on early projections"
    assert any(proj_calls), "mutant must keep quad on final projections"


# ---------------------------------------------------------------------------
# scripts/run_stage34_v3.sh
# ---------------------------------------------------------------------------


def test_stage34_v3_sft_pad_args_on_both_stage3_commands():
    """Both stage 3 train_sft.py commands must carry the pad/prefetch flags."""
    script = (REPO_ROOT / "scripts" / "run_stage34_v3.sh").read_text(encoding="utf-8")
    m = re.search(r"SFT_PAD_ARGS=\(([^)]*)\)", script)
    assert m, "SFT_PAD_ARGS array not found"
    flags = m.group(1).split()
    assert flags == [
        "--bucket-window-mult", "32",
        "--pad-multiple", "16",
        "--prefetch-batches", "32",
    ]

    lines = script.splitlines()

    def command_block(stage_tag: str) -> str:
        for i, line in enumerate(lines):
            if f"--stage-tag {stage_tag}" in line:
                # walk back to the train_sft.py invocation start
                start = i
                while start > 0 and "train_sft.py" not in lines[start]:
                    start -= 1
                assert "train_sft.py" in lines[start], f"no train_sft.py above {stage_tag}"
                block = []
                j = start
                while j < len(lines):
                    block.append(lines[j])
                    if not lines[j].rstrip().endswith("\\"):
                        break
                    j += 1
                return "\n".join(block)
        raise AssertionError(f"stage tag {stage_tag} not found")

    for tag in ("stage3a", "stage3b"):
        block = command_block(tag)
        assert '"${SFT_PAD_ARGS[@]}"' in block, f"{tag} command misses SFT_PAD_ARGS"


# ---------------------------------------------------------------------------
# jax_pretrain
# ---------------------------------------------------------------------------

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
np = pytest.importorskip("numpy")

from config import ModelConfig, get_preset_config  # noqa: E402
from jax_pretrain import model as jm  # noqa: E402
from jax_pretrain import optim as jo  # noqa: E402
from jax_pretrain import plan as jplan  # noqa: E402
from jax_pretrain.checkpoint import load_jax_checkpoint, save_jax_checkpoint  # noqa: E402
from jax_pretrain.losses import compute_multi_exit_loss  # noqa: E402


def _tiny_jax_cfg(**overrides) -> ModelConfig:
    cfg = get_preset_config("looped_engram_50m_v4")
    data = cfg.to_dict()
    data.update(
        dict(
            vocab_size=256,
            d_emb=16,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=64,
            n_prelude_layers=1,
            n_core_layers=1,
            n_coda_layers=1,
            default_num_loops=4,
            max_loops=8,
            use_engram=True,
            engram_d_head=4,
            engram_2gram_primes=(17, 19),
            engram_3gram_primes=(23, 29),
            engram_dropout=0.0,
            engram_core_layer_idx=0,
            eot_token_id=255,
            ce_chunk_size=16,
            engram_conv_kernel=4,
            use_quad_rbf_head=False,
        )
    )
    data.update(overrides)
    data["nope_layer_indices"] = tuple(
        i for i in data["nope_layer_indices"] if i < data["n_core_layers"]
    )
    data["engram_core_layer_idx"] = min(
        int(data["engram_core_layer_idx"]), int(data["n_core_layers"]) - 1
    )
    return ModelConfig.from_dict(data)


def _tiny_jax_batch(cfg, seed=0, B=2, T=32):
    rng = np.random.default_rng(seed)
    H = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
    rows = sum(cfg.engram_2gram_primes) + sum(cfg.engram_3gram_primes)
    return dict(
        input_ids=jnp.array(rng.integers(0, cfg.vocab_size, (B, T)), dtype=jnp.int32),
        target_ids=jnp.array(rng.integers(0, cfg.vocab_size, (B, T)), dtype=jnp.int32),
        engram_indices=jnp.array(rng.integers(0, rows, (B, T, H)), dtype=jnp.int32),
        engram_signs=jnp.array(rng.choice([-1, 1], (B, T, H)), dtype=jnp.int8),
    )


def test_use_splash_attn_flag_plumbing():
    """The CLI flag tri-state and the plan bool-to-flag conversion."""
    from jax_pretrain.train_tpu import build_parser

    parser = build_parser()
    assert parser.parse_args([]).use_splash_attn is None
    assert parser.parse_args(["--use-splash-attn"]).use_splash_attn is True
    assert parser.parse_args(["--no-use-splash-attn"]).use_splash_attn is False

    assert jplan.extra_args_to_cli({"extra_args": {"use-splash-attn": True}}) == [
        "--use-splash-attn"
    ]
    assert jplan.extra_args_to_cli({"extra_args": {"use-splash-attn": False}}) == [
        "--no-use-splash-attn"
    ]


def test_splash_attn_cpu_interpret_mode_parity(monkeypatch):
    """Forced CPU interpret mode must dispatch to splash and match the reference."""
    cfg = _tiny_jax_cfg()
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    # splash requires the sequence length to divide the 128-lane block size
    mb = _tiny_jax_batch(cfg, seed=1, T=128)
    fwd = dict(
        engram_indices=mb["engram_indices"],
        engram_signs=mb["engram_signs"],
        training=False,
        num_loops=4,
        compute_dtype=jnp.float32,
        remat_core=False,
        deep_supervision="final_only",
    )
    ref = jm.forward_exits(params, cfg, mb["input_ids"], use_splash_attn=False, **fwd)

    dispatch_calls: list[int] = []
    real_splash = jm._splash_causal_gqa_attention

    def spy_splash(q, k, v, *, interpret=False):
        dispatch_calls.append(1)
        assert interpret, "CPU force must run the kernel in interpret mode"
        return real_splash(q, k, v, interpret=interpret)

    monkeypatch.setattr(jm, "_splash_causal_gqa_attention", spy_splash)
    monkeypatch.setattr(jm, "_SPLASH_INTERPRET_FORCE", True)
    spl = jm.forward_exits(params, cfg, mb["input_ids"], use_splash_attn=True, **fwd)
    assert dispatch_calls, "splash path was not taken under the CPU interpret hook"
    torch.testing.assert_close(
        torch.tensor(np.asarray(spl["final_h_emb"])),
        torch.tensor(np.asarray(ref["final_h_emb"])),
        rtol=1e-4, atol=1e-5,
    )

    # without the flag the reference path is used and splash is never called
    dispatch_calls.clear()
    monkeypatch.setattr(jm, "_SPLASH_INTERPRET_FORCE", False)
    jm.forward_exits(params, cfg, mb["input_ids"], use_splash_attn=True, **fwd)
    assert not dispatch_calls


def test_kaggle_plan_shard_engram_default_off():
    """The committed plan must default --shard-engram off."""
    plan = json.loads((REPO_ROOT / "jax_pretrain" / "kaggle_plan.json").read_text())
    assert plan["extra_args"]["shard-engram"] is False
    cli = jplan.extra_args_to_cli(plan)
    assert "--no-shard-engram" in cli
    assert "--shard-engram" not in cli


def test_prefetch_batches_floor_in_train_tpu_main():
    """Source-level guard: main() floors prefetch at max(16, grad_accum * 2).

    main() itself needs TPU data pipelines and is not executed on CPU, so this
    pins the wiring expression plus the parser defaults it reads.
    """
    from jax_pretrain.train_tpu import build_parser

    src = (REPO_ROOT / "jax_pretrain" / "train_tpu.py").read_text(encoding="utf-8")
    assert re.search(
        r"prefetch_batches=max\(int\(args\.prefetch_batches\),\s*16,\s*int\(args\.grad_accum\)\s*\*\s*2\)",
        src,
    ), "prefetch floor expression missing from train_tpu.main"
    args = build_parser().parse_args([])
    assert args.prefetch_batches == 4
    assert args.grad_accum == 1
    # the floor semantics: default 4 with grad_accum 8 must still prefetch 16
    assert max(int(args.prefetch_batches), 16, 8 * 2) == 16
    assert max(4, 16, 16 * 2) == 32
    assert max(32, 16, 8 * 2) == 32  # explicit larger values are preserved


def test_train_step_nan_guard_rolls_back():
    """A non-finite step must leave params and optimizer state untouched."""
    from jax_pretrain.train_tpu import _Sharding, _make_train_step

    cfg = _tiny_jax_cfg(default_num_loops=2, n_core_layers=1)
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jo.build_optimizer(
        cfg, params, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0,
        engram_lazy_lion=True,
    )
    sharding = _Sharding(params, shard_engram=False)

    def fresh_opt_state():
        return tx.init(jax.tree_util.tree_map(lambda x: jnp.array(x), params))

    opt_sharding_tree = sharding.opt_state_sharding(fresh_opt_state())
    step = _make_train_step(
        cfg, tx, grad_accum=1, compute_dtype=jnp.float32, remat_core=False,
        deep_supervision="full", ce_chunk_size=cfg.ce_chunk_size, num_loops=None,
        sharding=sharding, opt_sharding_tree=opt_sharding_tree,
    )
    mb = _tiny_jax_batch(cfg, seed=5)

    def run_step(params_src, seed):
        # the step donates its inputs, so every run gets fresh buffers
        p = jax.tree_util.tree_map(lambda x: jnp.array(x), params_src)
        o = fresh_opt_state()
        p_d = sharding.put_params(p)
        o_d = sharding.put_opt_state(o, opt_sharding_tree)
        k_d = jax.device_put(jax.random.PRNGKey(seed), sharding.replicated)
        m_d = jax.tree_util.tree_map(lambda x: jax.device_put(x, sharding.data), mb)
        before_p = jax.tree_util.tree_map(lambda x: jnp.array(x), p)
        before_o = jax.tree_util.tree_map(lambda x: jnp.array(x), o)
        new_p, new_o, _k, metrics = step(p_d, o_d, k_d, m_d)
        return new_p, new_o, metrics, before_p, before_o

    def tree_equal(a, b):
        fa = jax.tree_util.tree_leaves(a)
        fb = jax.tree_util.tree_leaves(b)
        return len(fa) == len(fb) and all(
            bool(jnp.array_equal(jnp.asarray(x), jnp.asarray(y), equal_nan=True))
            for x, y in zip(fa, fb)
        )

    # NaN injection into a float leaf that is not the quad gate parameter
    target = next(
        n for n in sorted(params.keys())
        if jnp.asarray(params[n]).dtype in (jnp.float32, jnp.bfloat16)
        and "quad_c_det" not in n
    )
    params_nan = {k: jnp.array(v) for k, v in params.items()}
    params_nan[target] = jnp.full_like(jnp.asarray(params[target]), jnp.nan)
    new_p, new_o, metrics, before_p, before_o = run_step(params_nan, 4)
    assert not bool(metrics["finite"])
    assert not bool(jnp.isfinite(metrics["loss"]))
    assert tree_equal(new_p, before_p), "params changed on a non-finite step"
    assert tree_equal(new_o, before_o), "optimizer state changed on a non-finite step"

    # healthy control: finite step commits and changes params
    new_p, _new_o, metrics, before_p, _before_o = run_step(params, 3)
    assert bool(metrics["finite"])
    changed = any(
        bool(jnp.any(jnp.asarray(new_p[k]) != jnp.asarray(before_p[k])))
        for k in before_p
        if jnp.asarray(before_p[k]).dtype in (jnp.float32, jnp.bfloat16)
    )
    assert changed, "healthy step did not update any parameter"


def test_zero_weight_exits_skipped():
    """Zero-weight exits skip both the model projection and the loss term."""
    cfg = _tiny_jax_cfg(r_min_sup=2)
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    mb = _tiny_jax_batch(cfg, seed=1)
    fwd = dict(
        engram_indices=mb["engram_indices"],
        engram_signs=mb["engram_signs"],
        training=False,
        num_loops=4,
        compute_dtype=jnp.float32,
        remat_core=False,
    )
    exits = jm.forward_exits(params, cfg, mb["input_ids"], deep_supervision="full", **fwd)
    weights = [float(w) for w in exits["exit_weights"]]
    assert weights[0] == 0.0 and weights[1] == 0.0
    assert weights[2] > 0.0 and weights[3] > 0.0
    # skipped exits return zero placeholders; supervised exits are real
    for i in (0, 1):
        assert float(jnp.max(jnp.abs(exits["exit_h_embs"][i]))) == 0.0
    for i in (2, 3):
        assert float(jnp.max(jnp.abs(exits["exit_h_embs"][i]))) > 0.0

    loss, aux = compute_multi_exit_loss(
        params, cfg, mb["input_ids"], mb["target_ids"], deep_supervision="full", **fwd
    )
    exit_losses = [float(x) for x in aux["exit_losses"]]
    kept_weights = [w for w in weights if w > 0.0]
    assert len(exit_losses) == len(kept_weights) == 2  # zero-weight exits dropped
    manual = sum(w * l for w, l in zip(kept_weights, exit_losses))
    assert abs(manual - float(loss)) < 1e-5
    assert abs(float(aux["final_loss"]) - exit_losses[-1]) < 1e-6


def test_streaming_tar_checkpoint_roundtrip(tmp_path):
    """Single-pass streaming tar save must round-trip params and metadata."""
    params = {
        "w": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.array([1.5], dtype=np.float32),
    }
    path = tmp_path / "ckpt.tar"
    save_jax_checkpoint(path, params, None, None, step=7, tokens_seen=42, export_pt=False)
    assert path.exists() and path.stat().st_size > 0
    res = load_jax_checkpoint(path, load_opt_state=False)
    assert res["step"] == 7
    assert res["tokens_seen"] == 42
    assert set(res["params"].keys()) == set(params.keys())
    for k, v in params.items():
        np.testing.assert_array_equal(np.asarray(res["params"][k]), v)
