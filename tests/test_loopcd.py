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

    # With adaptive plausibility cutoff beta=0.2: the -inf mask is a *sampling-only*
    # feature. Scoring/eval forwards (the default) must NOT get -inf on any token.
    beta = 0.2
    out_beta = model(
        x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=2, loopcd_alpha=alpha, loopcd_beta=beta
    )
    assert torch.isfinite(out_beta.logits).all()
    assert torch.allclose(out_beta.logits, expected, atol=1e-5, rtol=1e-5)

    # Sampling path (loopcd_mask_plausibility=True) still applies the -inf truncation.
    out_beta_sample = model(
        x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=2, loopcd_alpha=alpha,
        loopcd_beta=beta, loopcd_mask_plausibility=True,
    )
    probs_f = torch.softmax(z_final.float(), dim=-1)
    max_p = probs_f.max(dim=-1, keepdim=True).values
    plausible = probs_f >= beta * max_p
    expected_beta = expected.masked_fill(~plausible, float("-inf"))
    assert torch.equal(torch.isinf(out_beta_sample.logits), ~plausible)
    assert torch.allclose(
        out_beta_sample.logits[plausible], expected_beta[plausible], atol=1e-5, rtol=1e-5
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
    # loopcd_early_loop is clamped into range instead of raising (R=2 must not crash).
    model(x, num_loops=4, loopcd_mode="hidden", loopcd_early_loop=4, loopcd_alpha=0.5)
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


# ---------------------------------------------------------------------------
# Regression tests for the 5090-run fixes:
#  (1) torch.lerp fp32 promotion (PyTorch >= 2.14 strict dtype crash under autocast)
#  (2) LoopCD logits beta=-inf masking must not poison scoring/eval paths
#  (3) loopcd_early_loop must handle R=2 without crashing
# ---------------------------------------------------------------------------


def _make_prelude_gate_model():
    torch.manual_seed(7)
    cfg = ModelConfig(
        variant="looped_50m",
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
        use_engram=False,
        use_fused_ops=False,
    )
    model = build_model(cfg)
    model.eval()
    return model, cfg


@torch.no_grad()
def test_lerp_fp32_promotion_matches_pre214_semantics():
    """blend_prelude / PreludeGate.forward_with_prelude must not crash when h_prelude
    stays fp32 while h_in/g are bf16 (the PyTorch 2.14 strict torch.lerp crash), and
    the result must match the pre-2.14 fp32-promoted semantics exactly."""
    from model import PreludeGate, _lerp_fp32

    torch.manual_seed(0)
    gate = PreludeGate(dim=64).eval()
    h_in = torch.randn(2, 5, 64).to(torch.bfloat16)
    h_prelude_fp32 = torch.randn(2, 5, 64, dtype=torch.float32)  # stays fp32 under autocast
    p_n = gate.p_norm(h_prelude_fp32)
    p_n = p_n.to(torch.bfloat16)

    # old code: torch.lerp(h_in, h_prelude_fp32, g) with mixed dtypes -> crash on 2.14+
    # (under autocast, linear layers are fine but torch.lerp got strict about dtypes)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = gate.forward_with_prelude(h_in, h_prelude_fp32, p_n, None, use_fused_ops=False)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()

    # reference: pre-2.14 semantics = promote all args to fp32, lerp, cast back
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h_n = gate.h_norm(h_in)
        g = torch.sigmoid(gate.gate_proj(torch.cat([h_n, p_n], dim=-1)))
    ref = torch.lerp(h_in.float(), h_prelude_fp32.float(), g.float()).to(torch.bfloat16)
    assert torch.equal(out, ref)

    # _lerp_fp32 helper itself: mixed dtypes in, a.dtype out, fp32 math
    a = torch.randn(3, 7).to(torch.bfloat16)
    b = torch.randn(3, 7, dtype=torch.float32)
    w = torch.rand(3, 7).to(torch.bfloat16)
    got = _lerp_fp32(a, b, w)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, torch.lerp(a.float(), b.float(), w.float()).to(torch.bfloat16))


@torch.no_grad()
def test_blend_prelude_mixed_dtype_under_autocast():
    """ConformalG2StepConditioner.blend_prelude with fp32 h_prelude and bf16 h must
    not raise and must equal the fp32-promoted reference."""
    model, cfg = _make_prelude_gate_model()
    conditioner = None
    for mod in model.modules():
        if hasattr(mod, "blend_prelude"):
            conditioner = mod
            break
    if conditioner is None:
        pytest.skip("no blend_prelude module in this config")
    h = torch.randn(2, 5, cfg.dim).to(torch.bfloat16)
    h_prelude = torch.randn(2, 5, cfg.dim, dtype=torch.float32)
    out = conditioner.blend_prelude(h, h_prelude, loop_idx=1)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()


@torch.no_grad()
def test_loopcd_beta_no_inf_on_gold_tokens_in_scoring_path():
    """The 5090 bug: apply_loopcd_logits with beta=0.1 masked gold tokens to -inf,
    blowing up NLL/BPB (inf), Brier (nan) and collapsing MC accuracy. Scoring paths
    (default for_sampling=False) must produce finite log-probs for every token."""
    import torch.nn.functional as F

    torch.manual_seed(3)
    z_f = torch.randn(2, 4, 50)
    z_e = torch.randn(2, 4, 50)
    # make some tokens clearly implausible so the mask would bite
    z_f[..., 5] -= 30.0
    gold = torch.randint(0, 50, (2, 4))
    gold[0, 0] = 5  # gold token is one of the implausible ones

    guided = apply_loopcd_logits(z_f, z_e, alpha=0.5, beta=0.1)  # scoring default
    assert torch.isfinite(guided).all()
    log_probs = F.log_softmax(guided.float(), dim=-1)
    lp_gold = log_probs.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    assert torch.isfinite(lp_gold).all()
    nll = -lp_gold.mean()
    assert torch.isfinite(nll)
    # brier-style probability must be finite too
    probs = torch.softmax(guided.float(), dim=-1)
    assert torch.isfinite(probs).all()

    # sampling path still masks
    guided_sample = apply_loopcd_logits(z_f, z_e, alpha=0.5, beta=0.1, for_sampling=True)
    assert not torch.isfinite(guided_sample).all()
    assert torch.isinf(guided_sample[0, 0, 5]) and guided_sample[0, 0, 5] < 0


@torch.no_grad()
def test_loopcd_model_forward_with_targets_beta_stays_finite():
    """model.forward with targets + loopcd logits beta>0 (training/eval scoring path)
    must yield a finite CE loss, never inf/nan from -inf gold logits."""
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 12))
    targets = torch.randint(5, 250, (2, 12))
    out = model(
        x,
        targets=targets,
        num_loops=4,
        loopcd_mode="logits",
        loopcd_early_loop=2,
        loopcd_alpha=0.5,
        loopcd_beta=0.1,
    )
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    # with targets and return_logits unset, logits default to None; request them
    out2 = model(
        x,
        targets=targets,
        num_loops=4,
        return_logits=True,
        loopcd_mode="logits",
        loopcd_early_loop=2,
        loopcd_alpha=0.5,
        loopcd_beta=0.1,
    )
    assert out2.logits is not None
    assert torch.isfinite(out2.logits).all()
    assert torch.isfinite(out2.loss)


@torch.no_grad()
def test_loopcd_early_loop_r2_does_not_crash():
    """R=2 has no valid early loop in [1, R-1]; the old code raised
    'loopcd_early_loop must be in [1, num_loops-1]'. Now it must clamp and run."""
    model, _ = _make_tiny_looped_model(use_engram=True)
    x = torch.randint(5, 250, (2, 8))
    for mode in ("logits", "hidden", "hidden_ortho"):
        out = model(
            x,
            num_loops=2,
            loopcd_mode=mode,
            loopcd_early_loop=1,
            loopcd_alpha=0.5,
            loopcd_beta=0.1 if mode == "logits" else 0.0,
        )
        assert torch.isfinite(out.logits).all()
    # R=1: loopcd becomes inert, no crash
    out = model(x, num_loops=1, loopcd_mode="logits", loopcd_early_loop=1, loopcd_alpha=0.5)
    assert torch.isfinite(out.logits).all()
    # out-of-range early_loop clamps instead of raising
    out = model(x, num_loops=4, loopcd_mode="logits", loopcd_early_loop=99, loopcd_alpha=0.5)
    assert torch.isfinite(out.logits).all()


@torch.no_grad()
def test_eval_mc_score_hidden_chunks_loopcd_beta_finite():
    """eval_mc._score_hidden_chunks with loopcd beta>0 must return finite log-probs
    (this is the exact path that produced inf NLL / nan Brier / 4.75% MC accuracy)."""
    import eval_mc

    torch.manual_seed(11)
    M, V, D = 16, 50, 32
    comp_h = torch.randn(M, D)
    early_h = torch.randn(M, D)
    lm_weight = torch.randn(V, D) * 0.02
    comp_tgts = torch.randint(0, V, (M,))
    lp = eval_mc._score_hidden_chunks(
        comp_h,
        comp_tgts,
        lm_weight,
        nullcontext,
        early_comp_h=early_h,
        loopcd_alpha=0.5,
        loopcd_beta=0.1,
    )
    assert lp.shape == (M,)
    assert torch.isfinite(lp).all()
