"""Unit and regression tests for DAPO / Dr. GRPO, math curriculum, anti-hack partial credit,
and the Stage 3 `math-100m` SFT preset.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

import eval_reasoning as er
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo
import train_sft
from config import ModelConfig
from model import LoopedTransformer


class _TinyTokenizer:
    """Deterministic round-trip tokenizer for offline CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._tok2id: dict[str, int] = {
            "<|endoftext|>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "\n": 6,
            "####": 7,
            "True": 8,
            "False": 9,
            "Yes": 10,
            "No": 11,
            "(A)": 12,
            "(B)": 13,
            "(C)": 14,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._tok2id:
                ids.append(self._tok2id[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                tid = 16 + (h % (self.vocab_size - 16))
                self._id2tok.setdefault(tid, piece)
                ids.append(tid)
        if not ids and "\n" in text:
            ids.append(6)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special = {0, 1, 2, 3}
        out = []
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            out.append(self._id2tok.get(int(tid), f"t{tid}"))
        return " ".join(out)


def _tiny_looped_cfg(**overrides) -> ModelConfig:
    base = dict(
        variant="looped_engram_50m",
        vocab_size=256,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=256,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        use_engram=True,
        engram_d_head=4,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(61, 67),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=0,
        use_fused_ops=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _make_rb(total: float, correct: bool = False, fmt_ok: bool = True) -> rt.RewardBreakdown:
    return rt.RewardBreakdown(
        total=total,
        correct=correct,
        correct_reward=1.0 if correct else 0.0,
        format_ok=fmt_ok,
        format_reward=0.15 if fmt_ok else 0.0,
        length_penalty=0.0,
        loop_detected=False,
        unclosed_think=False,
        loop_penalty=0.0,
        pred="42" if correct else "0",
        think_tokens=10,
        total_tokens=20,
        partial_credit=0.0,
    )


# ---------------------------------------------------------------------------
# 1. CLI Defaults & DAPO Dynamic Sampling (Zero-Variance Group Filtering)
# ---------------------------------------------------------------------------


def test_dapo_cli_defaults():
    args = train_grpo.parse_args([])
    assert args.group_size == 8
    assert args.rollout_micro_batch == 4
    assert args.max_resample_attempts == 4
    assert args.grpo_epochs == 2
    assert args.adv_norm == "dr_grpo"
    assert args.loss_norm == "const_max_len"
    assert args.clip_low == pytest.approx(0.2)
    assert args.clip_high == pytest.approx(0.28)
    assert args.max_length_penalty == pytest.approx(0.05)
    assert args.loop_penalty == pytest.approx(-0.6)
    assert args.engram_lr_mult == pytest.approx(0.0)
    assert args.max_partial_credit == pytest.approx(0.0)
    assert args.curriculum == "tiered"


def test_dynamic_sampling_skips_zero_var_and_resamples():
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=7)
    # Round 0 (2 slots): slot 0 is all-zero, slot 1 has variance -> 1 skipped, 1 pending
    # Round 1 (1 slot): all-identical -> 1 skipped, 1 pending
    # Round 2 (1 slot): mixed rewards -> accepted!
    round_rewards = [
        [[0.0, 0.0, 0.0, 0.0], [1.15, 0.15, 0.15, 0.15]],
        [[0.15, 0.15, 0.15, 0.15]],
        [[1.15, 0.0, 0.15, -0.6]],
    ]
    call_idx = {"round": 0}
    reward_cursor: dict[int, list[float]] = {}

    def gen_fn(prompts):
        r_idx = call_idx["round"]
        call_idx["round"] += 1
        p_ids = [[2, 20, 21, 3] for _ in prompts]
        comps = []
        for s_i, pr in enumerate(prompts):
            reward_cursor[id(pr)] = list(round_rewards[r_idx][s_i])
            comps.append([[4, 30, 5, 7, 31, 3] for _ in range(4)])
        return p_ids, comps

    def score_fn(pr, comp_ids):
        r = reward_cursor[id(pr)].pop(0)
        return _make_rb(r, correct=(r >= 1.0))

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=2,
        max_resample_attempts=4,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
    )
    assert len(res["effective_groups"]) == 2
    assert res["zero_var_skipped"] == 2
    assert call_idx["round"] == 3


def test_dynamic_sampling_bounded_retries_and_all_skipped_no_nan(tmp_path: Path):
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=13)
    calls = {"rounds": 0}

    def gen_fn(prompts):
        calls["rounds"] += 1
        return [[2, 20, 3] for _ in prompts], [[[4, 30, 5, 3]] * 4 for _ in prompts]

    def score_fn(pr, comp_ids):
        return _make_rb(0.0, correct=False)

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=2,
        max_resample_attempts=3,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
    )
    # 1 initial round + 3 resample rounds = 4 rounds total; 2 slots * 4 rounds = 8 skipped
    assert calls["rounds"] == 4
    assert len(res["effective_groups"]) == 0
    assert res["zero_var_skipped"] == 8

    # End-to-end train_grpo when all groups are zero-var: skips optimizer step cleanly, no NaN
    tok = _TinyTokenizer(vocab_size=256)
    init_cfg = _tiny_looped_cfg()
    init_model = LoopedTransformer(init_cfg)
    init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
    init_ckpt = tmp_path / "init.pt"
    torch.save({"config": init_cfg.to_dict(), "model_state_dict": init_sd, "step": 0}, init_ckpt)

    # Temperature 0.0 -> all G rollouts for a prompt are identical -> guaranteed zero-variance!
    out_dir = tmp_path / "grpo_all_zero_var"
    args = train_grpo.parse_args(
        [
            "--ckpt", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "1",
            "--prompts-per-step", "2",
            "--group-size", "4",
            "--max-resample-attempts", "1",
            "--temperature", "0.0",
            "--max-new-tokens", "6",
            "--max-seq-len", "128",
            "--kl-coef", "0.02",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
        ]
    )
    out = train_grpo.train_grpo(args, tokenizer=tok)
    assert out["effective_groups_history"] == [0]
    assert out["zero_var_skipped_history"] == [4]  # 2 slots * (1 initial + 1 resample)
    assert out["loss_history"] == [0.0]
    assert out["opt_steps"] == 0
    assert math.isfinite(out["reward_history"][0])

    # Confirm weights did NOT change (optimizer step was cleanly skipped)
    saved = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    for k, v in init_sd.items():
        assert torch.equal(saved["model_state_dict"][k], v), f"Weight {k} changed on all-zero-var step!"

    # Confirm metrics JSONL logged effective_groups, zero_var_skipped, and opt_step == 0
    rec = json.loads((out_dir / "metrics_grpo.jsonl").read_text(encoding="utf-8").strip().splitlines()[0])
    assert rec["effective_groups"] == 0
    assert rec["zero_var_skipped"] == 4
    assert rec["opt_step"] == 0


# ---------------------------------------------------------------------------
# 2. Dr. GRPO Advantage & `const_max_len` Loss Norm
# ---------------------------------------------------------------------------


def test_dr_grpo_advantage_and_const_max_len_loss_norm():
    # Small reward difference: std norm blows up to ~1.0, Dr. GRPO preserves exact r - mean(r)
    rewards = [0.075, 0.0, 0.0, 0.0]
    adv_dr = train_grpo.compute_group_advantages(rewards, adv_norm="dr_grpo")
    adv_std = train_grpo.compute_group_advantages(rewards, adv_norm="std")

    mean_r = sum(rewards) / len(rewards)
    assert adv_dr == pytest.approx([r - mean_r for r in rewards], abs=1e-7)
    assert abs(adv_dr[0]) < 0.06
    assert abs(adv_std[0]) > 1.5  # std division amplifies tiny differences

    # Zero-variance returns exact zeros
    assert train_grpo.compute_group_advantages([0.15, 0.15, 0.15, 0.15], adv_norm="dr_grpo") == [0.0] * 4

    # Length-bias check: compare short (10 tok) vs long (100 tok) wrong answers with same advantage
    old_short = torch.full((10,), -2.0, dtype=torch.float32)
    old_long = torch.full((100,), -2.0, dtype=torch.float32)

    new_short_const = old_short.clone().requires_grad_(True)
    new_long_const = old_long.clone().requires_grad_(True)
    loss_s_c, _, _ = train_grpo.compute_grpo_token_loss(
        new_short_const, old_short, advantage=-0.5, kl_coef=0.0, loss_norm="const_max_len", max_new_tokens=512
    )
    loss_l_c, _, _ = train_grpo.compute_grpo_token_loss(
        new_long_const, old_long, advantage=-0.5, kl_coef=0.0, loss_norm="const_max_len", max_new_tokens=512
    )
    loss_s_c.backward()
    loss_l_c.backward()
    # Under Dr. GRPO const_max_len, per-token gradient is identical regardless of length!
    assert float(new_short_const.grad[0].item()) == pytest.approx(
        float(new_long_const.grad[0].item()), rel=1e-6
    )
    assert float(new_short_const.grad[0].item()) == pytest.approx(0.5 / 512.0, rel=1e-6)

    # Under token_mean, short answer gets 10x larger per-token gradient (length bias)
    new_short_mean = old_short.clone().requires_grad_(True)
    new_long_mean = old_long.clone().requires_grad_(True)
    loss_s_m, _, _ = train_grpo.compute_grpo_token_loss(
        new_short_mean, old_short, advantage=-0.5, kl_coef=0.0, loss_norm="token_mean"
    )
    loss_l_m, _, _ = train_grpo.compute_grpo_token_loss(
        new_long_mean, old_long, advantage=-0.5, kl_coef=0.0, loss_norm="token_mean"
    )
    loss_s_m.backward()
    loss_l_m.backward()
    assert float(new_short_mean.grad[0].item()) == pytest.approx(
        10.0 * float(new_long_mean.grad[0].item()), rel=1e-6
    )


# ---------------------------------------------------------------------------
# 3. DAPO Clip-Higher Asymmetric Clipping
# ---------------------------------------------------------------------------


def test_dapo_clip_higher_asymmetric_bounds():
    old_lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)

    # Case A: adv > 0, ratio = 1.25 (inside [0.80, 1.28], outside symmetric [0.80, 1.20])
    delta_125 = math.log(1.25)
    new_lp_asym = (old_lp + delta_125).clone().detach().requires_grad_(True)
    loss_a, _, cf_a = train_grpo.compute_grpo_token_loss(
        new_lp_asym, old_lp, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_a.backward()
    assert float(cf_a.item()) == pytest.approx(0.0)
    assert float(new_lp_asym.grad.abs().sum().item()) > 0.0

    new_lp_sym = (old_lp + delta_125).clone().detach().requires_grad_(True)
    loss_s, _, cf_s = train_grpo.compute_grpo_token_loss(
        new_lp_sym, old_lp, advantage=1.0, clip_eps=0.2, kl_coef=0.0
    )
    loss_s.backward()
    assert float(cf_s.item()) == pytest.approx(1.0)
    assert torch.allclose(new_lp_sym.grad, torch.zeros_like(new_lp_sym.grad))

    # Case B: adv > 0, ratio = 1.35 (> 1.28) -> clipped even with Clip-Higher
    new_lp_hi = (old_lp + math.log(1.35)).clone().detach().requires_grad_(True)
    loss_hi, _, cf_hi = train_grpo.compute_grpo_token_loss(
        new_lp_hi, old_lp, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_hi.backward()
    assert float(cf_hi.item()) == pytest.approx(1.0)
    assert torch.allclose(new_lp_hi.grad, torch.zeros_like(new_lp_hi.grad))

    # Case C: adv < 0, ratio = 0.75 (< 0.80) -> clipped on lower bound
    new_lp_lo = (old_lp + math.log(0.75)).clone().detach().requires_grad_(True)
    loss_lo, _, cf_lo = train_grpo.compute_grpo_token_loss(
        new_lp_lo, old_lp, advantage=-1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_lo.backward()
    assert float(cf_lo.item()) == pytest.approx(1.0)
    assert torch.allclose(new_lp_lo.grad, torch.zeros_like(new_lp_lo.grad))

    # Case D: adv < 0, ratio = 0.85 (> 0.80) -> unclipped on lower bound
    new_lp_lo_ok = (old_lp + math.log(0.85)).clone().detach().requires_grad_(True)
    loss_lo_ok, _, cf_lo_ok = train_grpo.compute_grpo_token_loss(
        new_lp_lo_ok, old_lp, advantage=-1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_lo_ok.backward()
    assert float(cf_lo_ok.item()) == pytest.approx(0.0)
    assert float(new_lp_lo_ok.grad.abs().sum().item()) > 0.0

    # Case E (P1-5 sign-aware clip_frac): adv > 0 with ratio < 0.80 is NOT clipped by min(surr1, surr2)
    new_lp_pos_lo = (old_lp + math.log(0.60)).clone().detach().requires_grad_(True)
    loss_pl, _, cf_pl = train_grpo.compute_grpo_token_loss(
        new_lp_pos_lo, old_lp, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_pl.backward()
    assert float(cf_pl.item()) == pytest.approx(0.0)
    assert float(new_lp_pos_lo.grad.abs().sum().item()) > 0.0

    # Case F (P1-5 sign-aware clip_frac): adv < 0 with ratio > 1.28 is NOT clipped by min(surr1, surr2)
    new_lp_neg_hi = (old_lp + math.log(1.50)).clone().detach().requires_grad_(True)
    loss_nh, _, cf_nh = train_grpo.compute_grpo_token_loss(
        new_lp_neg_hi, old_lp, advantage=-1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0
    )
    loss_nh.backward()
    assert float(cf_nh.item()) == pytest.approx(0.0)
    assert float(new_lp_neg_hi.grad.abs().sum().item()) > 0.0


def test_grpo_epochs_2_ratio_divergence_and_prefill_hidden_only():
    torch.manual_seed(7)
    cfg = _tiny_looped_cfg()
    model = LoopedTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    prompt_ids = [2, 20, 21, 22, 3]
    comp_a = [4, 30, 31, 5, 7, 32, 3]
    comp_b = [4, 40, 41, 5, 7, 42, 3]
    model.eval()
    with torch.no_grad():
        old_a = train_grpo.compute_completion_logprobs(model, prompt_ids, comp_a, num_loops=2).detach()
        old_b = train_grpo.compute_completion_logprobs(model, prompt_ids, comp_b, num_loops=2).detach()
    cached = [
        (prompt_ids, comp_a, 0.5, old_a, None),
        (prompt_ids, comp_b, -0.5, old_b, None),
    ]

    # Epoch 0: ratio == 1.0 before step; after step, epoch 1 has ratio != 1.0!
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_grpo.accumulate_grpo_microbatch_grads(
        model, cached, denom=2.0, num_loops=2, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="const_max_len", max_new_tokens=16,
    )
    optimizer.step()

    with torch.no_grad():
        new_a_ep1 = train_grpo.compute_completion_logprobs(model, prompt_ids, comp_a, num_loops=2)
        ratio_ep1 = torch.exp(new_a_ep1 - old_a)
    assert not torch.allclose(ratio_ep1, torch.ones_like(ratio_ep1), atol=1e-4)

    # Prefill optimization check (P1-3): step_idx=0 uses return_logits=False & return_final_hidden=True
    import functools

    tok = _TinyTokenizer(vocab_size=256)
    seen_kwargs: list[dict] = []
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def spy_forward(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]
    try:
        gen = torch.Generator(device="cpu").manual_seed(19)
        comps = train_grpo.generate_rollouts_batch(
            model, tok, [prompt_ids, prompt_ids], max_new_tokens=4, max_seq_len=64,
            num_loops=2, temperature=0.8, top_p=0.95, generator=gen,
        )
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]
    assert len(comps) == 2
    assert seen_kwargs[0]["return_logits"] is False
    assert seen_kwargs[0]["return_final_hidden"] is True


# ---------------------------------------------------------------------------
# 4. G=8 Microbatched Logprob Gradient Equivalence
# ---------------------------------------------------------------------------


def test_g8_microbatched_logprob_gradient_equivalence():
    torch.manual_seed(42)
    cfg = _tiny_looped_cfg()
    base_model = LoopedTransformer(cfg)
    base_model.set_grad_checkpointing("loop")
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids = [2, 20, 21, 22, 23, 3]
    # G=8 rollouts of varying completion lengths
    comp_lengths = [4, 7, 5, 10, 6, 8, 5, 9]
    rng = random.Random(99)
    comp_list = [[rng.randint(16, 120) for _ in range(ln)] for ln in comp_lengths]
    rewards = [1.15, 0.15, 0.225, -0.6, 1.15, 0.15, 0.30, -0.6]
    advs = train_grpo.compute_group_advantages(rewards, adv_norm="dr_grpo")

    # Precompute old_lp & slightly perturbed ref_lp
    base_model.eval()
    cached = []
    with torch.no_grad():
        for comp_ids, adv in zip(comp_list, advs):
            old_lp = train_grpo.compute_completion_logprobs(
                base_model, prompt_ids, comp_ids, num_loops=2, logprob_chunk_size=4
            ).detach()
            ref_lp = (old_lp - 0.05).detach()
            cached.append((prompt_ids, comp_ids, adv, old_lp, ref_lp))

    grads_by_mb: dict[int, dict[str, torch.Tensor]] = {}
    losses_by_mb: dict[int, float] = {}

    for mb_size in (1, 2, 4, 8):
        m = LoopedTransformer(cfg)
        m.load_state_dict(base_sd, strict=True)
        m.set_grad_checkpointing("loop")
        m.train()
        m.zero_grad(set_to_none=True)
        ep_loss, _, _ = train_grpo.accumulate_grpo_microbatch_grads(
            m,
            cached,
            denom=8.0,
            rollout_micro_batch=mb_size,
            num_loops=2,
            logprob_chunk_size=4,
            clip_low=0.2,
            clip_high=0.28,
            kl_coef=0.02,
            loss_norm="const_max_len",
            max_new_tokens=32,
        )
        losses_by_mb[mb_size] = ep_loss
        grads_by_mb[mb_size] = {
            name: p.grad.detach().clone()
            for name, p in m.named_parameters()
            if p.grad is not None
        }

    ref_grads = grads_by_mb[8]
    assert len(ref_grads) > 0
    for mb_size in (1, 2, 4):
        assert losses_by_mb[mb_size] == pytest.approx(losses_by_mb[8], rel=1e-5, abs=1e-6)
        assert set(grads_by_mb[mb_size].keys()) == set(ref_grads.keys())
        for name in ref_grads:
            torch.testing.assert_close(
                grads_by_mb[mb_size][name], ref_grads[name], atol=1e-5, rtol=1e-4
            )


# ---------------------------------------------------------------------------
# 5. Easy-to-Hard Math Curriculum Tiers & Sampling Progression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tier", [1, 2, 3])
def test_tiered_generators_eval_alignment_and_tier_tags(tier: int):
    rng = random.Random(2025 + tier)
    for _ in range(15):
        ex = rt.generate_tiered_example(rng, tier=tier)
        assert ex.tier == tier
        assert ex.family in rt.TIER_FAMILIES[tier]
        asst = ex.to_sft_record()["messages"][1]["content"]
        pred = er.extract_answer(ex.eval_task, asst, ex.options)
        assert er.is_correct(ex.eval_task, pred, ex.target)
        rb = rt.score_grpo_response(ex.eval_task, asst, ex.target, options=ex.options, prompt=ex.prompt)
        assert rb.correct is True
        assert rb.format_ok is True
        assert rb.loop_detected is False


def test_curriculum_tier_sampling_progression_and_contamination_guard():
    w_start = rt.curriculum_tier_weights(0.0)
    w_mid = rt.curriculum_tier_weights(0.30)
    w_end = rt.curriculum_tier_weights(0.85)
    assert math.isclose(sum(w_start), 1.0, abs_tol=1e-5)
    assert math.isclose(sum(w_mid), 1.0, abs_tol=1e-5)
    assert math.isclose(sum(w_end), 1.0, abs_tol=1e-5)
    # First 30%: mostly tier 1+2; later: ramps to tier 3
    assert (w_start[0] + w_start[1]) >= 0.85
    assert w_start[2] < w_mid[2] < w_end[2]
    assert w_start[0] > w_end[0]

    # Empirical sampling progression in VerifiablePromptPool
    pool_early = train_grpo.VerifiablePromptPool(use_curriculum=True, seed=101)
    early_prompts = pool_early.sample(300, step_frac=0.05)
    early_t12 = sum(1 for p in early_prompts if p.tier in (1, 2)) / len(early_prompts)
    early_t3 = sum(1 for p in early_prompts if p.tier == 3) / len(early_prompts)

    pool_late = train_grpo.VerifiablePromptPool(use_curriculum=True, seed=102)
    late_prompts = pool_late.sample(300, step_frac=0.85)
    late_t3 = sum(1 for p in late_prompts if p.tier == 3) / len(late_prompts)

    assert early_t12 > 0.70
    assert late_t3 > early_t3 + 0.20

    # Contamination filter stays 100% intact for tiered generation
    rng_check = random.Random(55)
    sample_ex = rt.generate_tiered_example(rng_check, tier=1, family="arithmetic")
    cf = rt.ContaminationFilter()
    cf.add_eval_text(sample_ex.question)
    rng_retry = random.Random(55)
    clean_ex = rt.generate_tiered_example(rng_retry, tier=1, family="arithmetic", contamination_filter=cf)
    assert not cf.is_contaminated(clean_ex.question)
    assert clean_ex.question != sample_ex.question


# ---------------------------------------------------------------------------
# 6. Anti-Hack Intermediate-Step Partial Credit
# ---------------------------------------------------------------------------


def test_partial_credit_genuine_steps_and_anti_hacking():
    prompt = er.format_task_prompt(
        "gsm8k",
        "Maya had 15 apples. She bought 8 more apples and then gave 5 apples to a friend. "
        "How many apples does Maya have now?",
    )

    # 1. Genuine 1-step relevant progress (wrong final answer 19 != 18) -> +0.075 partial credit
    resp_1step = "<think>\nFirst add: 15 + 8 = 23.\nThen subtract: 23 - 5 = 19.\n</think>\n#### 19"
    rb_1 = rt.score_grpo_response("gsm8k", resp_1step, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_1.correct is False
    assert rb_1.format_ok is True
    assert 0.0 < rb_1.partial_credit <= 0.15
    assert rb_1.partial_credit == pytest.approx(0.075, abs=1e-6)
    assert rb_1.total == pytest.approx(0.15 + 0.075, abs=1e-6)

    # 2. Genuine 2-step relevant progress (wrong final copy 19 != 18) -> capped at +0.15
    resp_2step = "<think>\nStep 1: 15 + 8 = 23.\nStep 2: 23 - 5 = 18.\nOops I wrote 19.\n</think>\n#### 19"
    rb_2 = rt.score_grpo_response("gsm8k", resp_2step, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_2.partial_credit == pytest.approx(0.15, abs=1e-6)
    assert rb_2.partial_credit <= 0.15
    assert rb_2.total < 1.0  # strictly much smaller than exact match

    # 3. Exact match gets 0.0 partial credit (never double-counted on top of +1.0)
    resp_exact = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\n#### 18"
    rb_exact = rt.score_grpo_response("gsm8k", resp_exact, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_exact.correct is True
    assert rb_exact.partial_credit == 0.0
    assert rb_exact.total == pytest.approx(1.15, abs=1e-6)

    # 4. Anti-hack: spam unrelated equations -> 0.0 partial credit
    spam = "<think>\n1 + 1 = 2. 2 + 2 = 4. 3 + 3 = 6.\n</think>\n#### 99"
    rb_spam = rt.score_grpo_response("gsm8k", spam, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_spam.partial_credit == 0.0

    # 5. Anti-hack: spam equations mixed with 1 valid prompt equation -> 0.0 partial credit
    mixed_spam = "<think>\n1 + 1 = 2. 2 + 2 = 4. 3 + 3 = 6. 15 + 8 = 23.\n</think>\n#### 99"
    rb_mixed = rt.score_grpo_response("gsm8k", mixed_spam, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_mixed.partial_credit == 0.0

    # 6. Anti-hack: copied prompt numbers without binary ops -> 0.0 partial credit
    copied = "<think>\nThe numbers are 15, 8, and 5. 15 = 15. 8 = 8.\n</think>\n#### 15"
    rb_copied = rt.score_grpo_response("gsm8k", copied, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_copied.partial_credit == 0.0

    # 7. Anti-hack: trivial identity equations (+0, *1) -> 0.0 partial credit
    trivial = "<think>\n15 + 0 = 15. 8 * 1 = 8. 5 - 0 = 5.\n</think>\n#### 15"
    rb_trivial = rt.score_grpo_response("gsm8k", trivial, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_trivial.partial_credit == 0.0

    # 8. Anti-hack: repeating the same valid equation does not stack credit
    repeated_eq = "<think>\n15 + 8 = 23. Also 8 + 15 = 23.\n</think>\n#### 23"
    rb_rep = rt.score_grpo_response("gsm8k", repeated_eq, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_rep.partial_credit == pytest.approx(0.075, abs=1e-6)

    # 9. Anti-hack: looping with valid equations -> negative loop penalty, 0.0 partial credit
    loop_resp = "<think>\n15 + 8 = 23. " + " ".join(["let us recheck the same step now"] * 8) + "\n</think>\n#### 19"
    rb_loop = rt.score_grpo_response("gsm8k", loop_resp, "18", prompt=prompt, loop_penalty_value=-0.6, max_partial_credit=0.15)
    assert rb_loop.loop_detected is True
    assert rb_loop.partial_credit == 0.0
    assert rb_loop.total == pytest.approx(-0.6, abs=1e-6)

    # 10. Anti-hack: truncated/unclosed <think> with valid equations -> negative penalty, 0.0 partial credit
    trunc_resp = "<think>\n15 + 8 = 23. 23 - 5 = 18. still thinking..."
    rb_trunc = rt.score_grpo_response("gsm8k", trunc_resp, "18", prompt=prompt, loop_penalty_value=-0.6, max_partial_credit=0.15)
    assert rb_trunc.unclosed_think is True
    assert rb_trunc.partial_credit == 0.0
    assert rb_trunc.total == pytest.approx(-0.6, abs=1e-6)

    # 11. Anti-hack: bad format (no #### <num>) -> 0.0 partial credit
    bad_fmt = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\nThe answer is nineteen"
    rb_bad_fmt = rt.score_grpo_response("gsm8k", bad_fmt, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_bad_fmt.format_ok is False
    assert rb_bad_fmt.partial_credit == 0.0
    assert rb_bad_fmt.total == 0.0

    # 12. Non-math task -> 0.0 partial credit
    bool_prompt = er.format_task_prompt("bbh_bool", "True and False is")
    rb_bool = rt.score_grpo_response("bbh_bool", "<think>\n15 + 8 = 23.\n</think>\nTrue", "False", prompt=bool_prompt, max_partial_credit=0.15)
    assert rb_bool.partial_credit == 0.0

    # 13. Adversarial P0-1: self-canceling `a - a = 0` and `a / a = 1` -> 0.0
    self_cancel = "<think>\n15 - 15 = 0. 8 / 8 = 1.\n</think>\n#### 1"
    rb_cancel = rt.score_grpo_response("gsm8k", self_cancel, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_cancel.partial_credit == 0.0

    # 14. Adversarial P0-1: self-doubling chain from 1 prompt number (`15 + 15 = 30; 30 + 15 = 45`) -> 0.0
    self_double = "<think>\n15 + 15 = 30. 30 + 15 = 45.\n</think>\n#### 45"
    rb_double = rt.score_grpo_response("gsm8k", self_double, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_double.partial_credit == 0.0

    # 15. Adversarial P0-1: wrong-op operand pair reuse (`17 + 9 = 26; 17 - 9 = 8`) -> 0.0
    pair_prompt = er.format_task_prompt("gsm8k", "A box has 17 red balls and 9 blue balls. What is 17 * 9?")
    pair_reuse = "<think>\n17 + 9 = 26. 17 - 9 = 8.\n</think>\n#### 26"
    rb_pair = rt.score_grpo_response("gsm8k", pair_reuse, "153", prompt=pair_prompt, max_partial_credit=0.15)
    assert rb_pair.partial_credit == 0.0

    # 16. Adversarial P0-1: even a SINGLE unrelated spam equation (`1 + 1 = 2`) zeroes partial credit
    single_spam = "<think>\n1 + 1 = 2. 15 + 8 = 23.\n</think>\n#### 19"
    rb_single_spam = rt.score_grpo_response("gsm8k", single_spam, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_single_spam.partial_credit == 0.0

    # 17. P1-6: multi-op valid equation (`15 + 8 - 5 = 18`) evaluated cleanly (not misparsed as 8 - 5 = 18 wrong)
    multi_op = "<think>\nCompute directly: 15 + 8 - 5 = 18.\nOops I wrote 19.\n</think>\n#### 19"
    rb_multi = rt.score_grpo_response("gsm8k", multi_op, "18", prompt=prompt, max_partial_credit=0.15)
    assert rb_multi.partial_credit == pytest.approx(0.075, abs=1e-6)

    # 18. P0-1: tier == 1 disables partial credit completely
    rb_tier1 = rt.score_grpo_response("gsm8k", resp_1step, "18", prompt=prompt, tier=1, max_partial_credit=0.15)
    assert rb_tier1.partial_credit == 0.0

    # 19. P1-6: tier-2 word_math always generates genuine 2-step problems (never 1-step)
    rng_t2 = random.Random(314)
    for _ in range(30):
        ex_t2 = rt.generate_tiered_example(rng_t2, tier=2, family="word_math")
        assert "Step 1:" in ex_t2.think and "Step 2:" in ex_t2.think


# ---------------------------------------------------------------------------
# 7. Stage 3 SFT `--preset math-100m` Config & Zero-Contamination Checks
# ---------------------------------------------------------------------------


def test_math_100m_preset_config_and_contamination_guard(tmp_path: Path):
    # Prepare SFT CLI preset config
    args = psr.parse_args(["--preset", "math-100m"])
    assert args.preset == "math-100m"
    assert args.total_examples == 400_000
    assert args.reasoning_ratio == pytest.approx(0.55)
    assert args.smoltalk_ratio == pytest.approx(0.20)
    assert args.mc_replay_ratio == pytest.approx(0.15)
    assert args.pretrain_replay_ratio == pytest.approx(0.10)
    assert math.isclose(
        args.reasoning_ratio + args.smoltalk_ratio + args.mc_replay_ratio + args.pretrain_replay_ratio,
        1.0,
        abs_tol=1e-6,
    )
    assert args.use_tiered_synth is True
    assert args.math_synth_weight > 1.0
    p_cfg = psr.SFT_PRESETS["math-100m"]
    # P2-16: dead token-target constants were removed from the presets.
    assert "target_tokens_min" not in p_cfg
    assert "target_tokens_max" not in p_cfg

    # train_sft CLI preset config (P1-6: includes min_loops=4, max_loops=8 for curriculum)
    sft_args = train_sft.parse_args(["--preset", "math-100m"])
    assert sft_args.max_tokens == 100_000_000
    assert sft_args.lr_schedule == "wsd"
    assert sft_args.grad_checkpoint_mode == "loop"
    assert sft_args.loop_schedule == "curriculum"
    assert sft_args.min_loops == 4
    assert sft_args.max_loops == 8
    assert sft_args.engram_lr_mult == 0.0

    # Offline build with preset="math-100m" and eval cache contamination guard
    cache_dir = tmp_path / "eval_cache"
    cache_dir.mkdir()
    (cache_dir / "gsm8k.json").write_text(
        json.dumps([{"task": "gsm8k", "prompt": "Natalia sold clips to 48 of her friends in April.", "target": "72"}]),
        encoding="utf-8",
    )
    (cache_dir / "svamp.json").write_text(
        json.dumps([{"task": "svamp", "prompt": "Each pack of dvds costs 76 dollars.", "target": "76"}]),
        encoding="utf-8",
    )
    (cache_dir / "bbh_bool.json").write_text(
        json.dumps([{"task": "bbh_bool", "prompt": "not ( True ) and ( False ) is", "target": "False"}]),
        encoding="utf-8",
    )

    tok = _TinyTokenizer(vocab_size=256)
    out_jsonl = tmp_path / "math_100m_smoke.jsonl"
    stats = psr.build_sft_reasoning_dataset(
        out_path=out_jsonl,
        total_examples=90,
        preset="math-100m",
        eval_cache_dir=str(cache_dir),
        shuffle_buffer_size=8,
        seed=17,
        offline_synth_only=True,
        tokenizer=tok,
    )
    assert stats["preset"] == "math-100m"
    assert stats["total_examples"] == 90
    assert stats["contamination_hits"] == 0
    # All 3 curriculum tiers should appear in tiered synthetic output
    assert set(stats["tier_counts"].keys()) == {"1", "2", "3"}
    # Math families (arithmetic + word_math) should dominate the synthetic mix
    math_cnt = stats["source_counts"].get("synth_arithmetic", 0) + stats["source_counts"].get("synth_word_math", 0)
    assert math_cnt > 50

    # Double-check every written record passes contamination filter with 0 hits
    cf = rt.ContaminationFilter()
    cf.load_eval_cache_dir(cache_dir)
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        assert not cf.is_contaminated(rec["messages"][0]["content"])


def test_mc_and_pretrain_replay_contamination_and_math100m_quota(monkeypatch):
    tok = _TinyTokenizer(vocab_size=256)
    cf = rt.ContaminationFilter(ngram_size=5, overlap_threshold=0.70)
    eval_text = "Natalia sold clips to 48 of her friends in April and half as many in May."
    cf.add_eval_text(eval_text)

    # P0-2: format_mc_replay_row rejects contaminated rows (and supports OpenBookQA/ARC schema)
    contam_mc = {"question": eval_text, "correct_answer": "72"}
    assert psr.format_mc_replay_row(contam_mc, tok, contamination_filter=cf) is None

    clean_obqa = {
        "question_stem": "Which force pulls objects toward the center of Earth?",
        "choices": {"label": ["A", "B", "C", "D"], "text": ["magnetism", "gravity", "friction", "inertia"]},
        "answerKey": "B",
    }
    obqa_res = psr.format_mc_replay_row(clean_obqa, tok, source_tag="mc_replay_openbookqa", contamination_filter=cf)
    assert obqa_res is not None
    assert obqa_res[0]["raw_completion"].strip() == "gravity"

    # P0-2: format_pretrain_replay_row rejects contaminated text
    long_contam = eval_text + " " + " ".join(f"extra{i}" for i in range(80))
    assert psr.format_pretrain_replay_row({"text": long_contam}, tok, min_tokens=10, contamination_filter=cf) is None

    # P0-2: outer guard catches raw_prompt, raw_completion, text, and messages
    assert psr._is_record_contaminated({"raw_prompt": eval_text, "raw_completion": " 72"}, cf) is True
    assert psr._is_record_contaminated({"raw_prompt": "Q:", "raw_completion": f" {eval_text}"}, cf) is True
    assert psr._is_record_contaminated({"text": eval_text}, cf) is True
    assert psr._is_record_contaminated({"messages": [{"role": "user", "content": eval_text}]}, cf) is True
    assert psr._is_record_contaminated({"raw_prompt": "What color is the sky?", "raw_completion": " blue"}, cf) is False

    # P0-3: PIQA uses parquet-backed mirror tuple matching eval_mc.py (avoids datasets>=5 script crash)
    piqa_entry = next(src for src in psr.MC_REPLAY_SOURCES if src[3] == "mc_replay_piqa")
    assert piqa_entry[0] == ("baber/piqa", "lighteval/piqa", "ybisk/piqa")

    # Verify _iter_single_mc_source mirror fallback when first mirror raises
    import datasets as hf_datasets

    tried_repos: list[str] = []

    class _FakeStreamDS:
        def shuffle(self, seed=42, buffer_size=2000):
            return [
                {"goal": "How to boil water?", "sol1": "Heat it on a stove", "sol2": "Freeze it", "label": 0}
            ]

    def _fake_load_dataset(repo, name=None, split="train", streaming=True):
        tried_repos.append(repo)
        if repo == "baber/piqa":
            raise RuntimeError("transient mirror error")
        return _FakeStreamDS()

    monkeypatch.setattr(hf_datasets, "load_dataset", _fake_load_dataset)
    fb_items = list(
        psr._iter_single_mc_source(
            piqa_entry[0], None, "train", "mc_replay_piqa", tok, seed=42, contamination_filter=cf
        )
    )
    assert tried_repos == ["baber/piqa", "lighteval/piqa"]
    assert len(fb_items) == 1
    assert fb_items[0][0]["raw_completion"].strip() == "Heat it on a stove"

    # P0-3: MC_REPLAY_SOURCES total capacity exceeds math-100m 60,000 target and backfills cleanly
    total_mc_cap = sum(src[4] for src in psr.MC_REPLAY_SOURCES)
    math100m_mc_target = int(round(psr.SFT_PRESETS["math-100m"]["total_examples"] * psr.SFT_PRESETS["math-100m"]["mc_replay_ratio"]))
    assert math100m_mc_target == 60_000
    assert total_mc_cap > math100m_mc_target

    # Simulate uneven source sizes (small sources exhaust early, large source backfills to full limit)
    fake_sizes = {
        "mc_replay_hellaswag": 40,
        "mc_replay_piqa": 10,
        "mc_replay_sciq": 5,
        "mc_replay_openbookqa": 2,
        "mc_replay_arc_easy": 2,
        "mc_replay_arc_challenge": 1,
    }

    def fake_single_src(repo, cfg_name, split, tag, tokenizer, seed, max_total_tokens=512, contamination_filter=None):
        for i in range(fake_sizes[tag]):
            yield ({"raw_prompt": f"{tag} q{i}", "raw_completion": " ans", "source": tag, "has_think": False}, 0, 10)

    monkeypatch.setattr(psr, "_iter_single_mc_source", fake_single_src)
    emitted = list(psr._iter_mc_replay(tok, limit=55, seed=42, contamination_filter=cf))
    assert len(emitted) == 55
    assert sum(1 for rec, _, _ in emitted if rec["source"] == "mc_replay_hellaswag") == 35
