"""Tests for the top-ROI RL/GRPO upgrades (le50m-sft-rl-review section (2) items 4-7),
all opt-in behind flags with safe defaults so existing runs stay intact:

  RL-4  mixed-r GRPO groups: `--mixed-r-groups` + `--mixed-r-values` sample a per-rollout
        loop depth r_i, stored on every rollout item, with old/ref/new logp forwards at
        each rollout's exact r_i (full v4 Quad-RBF q_emb parity at every r_i).
        `--loop-cost-coef` no longer cancels in group-centered advantages under mixed-r.
  RL-5  `--ratio-mode {token,seq,cispo}` (GSPO 2507.18071 / CISPO 2506.13585) with a
        hard top_p==1.0 gate for `seq`, plus `--adv-norm rloo` (leave-one-out baseline).
  RL-6  `--ema-curriculum` EMA band-pass difficulty curriculum tracked per (family, tier)
        from ALL scored rollouts (accepted + discarded), persisted in checkpoints.
  RL-7  `--holdout-frac` deterministic JSONL holdout slice with a
        train_minus_holdout_reward_gap monitor next to the periodic eval.

The headline parity check: on a real tiny v4 Quad-RBF model with c_det=0.7, the
epoch-0 importance ratio is 1.000000 under mixed-r groups for all three ratio modes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

import train_grpo
from config import ModelConfig, get_preset_config, looped_engram_50m_v4
from model import LoopedTransformer
from reasoning_tasks import RewardBreakdown


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _TinyTokenizer:
    """Deterministic round-trip tokenizer for offline GRPO CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._tok2id: dict[str, int] = {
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
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in text.split():
            if piece in self._tok2id:
                ids.append(self._tok2id[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(16 + (h % (self.vocab_size - 16)))
        return ids or ([6] if "\n" in text else [])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)


def _tiny_v4_cfg(**overrides) -> ModelConfig:
    """Real v4 preset (Quad-RBF head + Engram v4), shrunk for CPU."""
    base = dict(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        max_seq_len=128,
        engram_2gram_primes=(101,),
        engram_3gram_primes=(103,),
        engram_dropout=0.0,
        ce_chunk_size=16,
    )
    base.update(overrides)
    return looped_engram_50m_v4(**base)


def _tiny_v4_model(c_det: float = 0.7, seed: int = 0) -> LoopedTransformer:
    torch.manual_seed(seed)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    assert model.use_quad_rbf_head and model.quad_c_det is not None
    with torch.no_grad():
        model.quad_c_det.fill_(c_det)
    model.engram_table.dropout.p = 0.0
    return model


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


def _make_rb(total: float, *, correct: bool = False, unclosed: bool = False) -> RewardBreakdown:
    return RewardBreakdown(
        total=total,
        correct=correct,
        correct_reward=1.0 if correct else 0.0,
        format_ok=True,
        format_reward=0.15,
        length_penalty=0.0,
        loop_detected=False,
        unclosed_think=unclosed,
        loop_penalty=0.0,
        pred=None,
        think_tokens=10,
        total_tokens=10,
    )


def _save_tiny_init_ckpt(path: Path, seed: int = 0) -> ModelConfig:
    torch.manual_seed(seed)
    cfg = _tiny_looped_cfg()
    model = LoopedTransformer(cfg)
    torch.save(
        {"config": cfg.to_dict(), "model_state_dict": model.state_dict(), "step": 0},
        path,
    )
    return cfg


def _write_prompt_jsonl(path: Path, n_rows: int) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i in range(n_rows):
            rec = {
                "question": f"What is {i + 3} plus {i + 5}?",
                "target": str(2 * i + 8),
                "eval_task": "gsm8k",
            }
            f.write(json.dumps(rec) + "\n")


def _grpo_e2e_args(out_dir: Path, init_ckpt: Path, max_steps: int, extra: list[str]) -> list[str]:
    return [
        "--ckpt", str(init_ckpt),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--max-steps", str(max_steps),
        "--prompts-per-step", "2",
        "--group-size", "2",
        "--rollout-batch-size", "4",
        "--max-new-tokens", "8",
        "--max-seq-len", "160",
        "--min-loops", "2",
        "--max-loops", "3",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "0",
        "--temperature", "1.0",
        "--lr", "1e-4",
    ] + extra


def _read_metrics(out_dir: Path) -> list[dict]:
    path = out_dir / "metrics_grpo.jsonl"
    assert path.is_file()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _collect_scripted(
    round_rewards: list[list[float]],
    *,
    grouped_rs: list[list[int]] | None = None,
    loop_cost_coef: float = 0.0,
    **kwargs,
) -> dict:
    """Drive collect_dynamic_rollout_groups with scripted per-slot group rewards."""
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=7)
    cursor: dict[int, list[float]] = {}

    def gen_fn(prompts):
        p_ids = [[2, 20, 21, 3] for _ in prompts]
        comps = []
        for s_i, pr in enumerate(prompts):
            rewards = round_rewards[s_i]
            cursor[id(pr)] = list(rewards)
            comps.append([[4, 30 + j, 5, 3] for j in range(len(rewards))])
        if grouped_rs is not None:
            rs = [list(grouped_rs[s_i]) for s_i in range(len(prompts))]
            return p_ids, comps, None, rs
        return p_ids, comps

    def score_fn(pr, comp_ids):
        r = cursor[id(pr)].pop(0)
        return _make_rb(r, correct=(r >= 1.0))

    return train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=len(round_rewards),
        max_resample_attempts=0,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        loop_cost_coef=loop_cost_coef,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# CLI defaults & gates (backward compatibility)
# ---------------------------------------------------------------------------


def test_cli_defaults_backward_compatible():
    args = train_grpo.parse_args([])
    assert args.ratio_mode == "token"
    assert args.mixed_r_groups is False
    assert args.mixed_r_values == "4,6,8"
    assert args.loop_cost_coef == pytest.approx(0.0)
    assert args.ema_curriculum is False
    # gate P2-5: None means "not explicitly passed" so checkpoint values apply on
    # resume unless the CLI overrides them explicitly.
    assert args.ema_curriculum_alpha is None
    assert args.ema_target_pass is None
    assert args.cispo_clip_low == pytest.approx(1.0)  # gate P1-3: upper-only default
    assert args.holdout_frac == pytest.approx(0.0)
    assert args.adv_norm == "dr_grpo"
    # existing defaults untouched
    assert args.top_p == pytest.approx(0.95)
    assert args.kl_coef == pytest.approx(0.0)
    assert args.loss_norm == "const_max_len"
    # rloo is accepted
    args_rloo = train_grpo.parse_args(["--adv-norm", "rloo"])
    assert args_rloo.adv_norm == "rloo"
    # gate P1-3/P2-6 validation
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--cispo-clip-low", "1.5"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--cispo-clip-low", "-0.1"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--ema-curriculum-alpha", "0.0"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--ema-target-pass", "2.0"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--holdout-frac", "1.0"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--holdout-frac", "-0.5"])


def test_ratio_mode_seq_hard_gated_on_top_p():
    with pytest.raises(ValueError, match="top-p 1.0"):
        train_grpo.parse_args(["--ratio-mode", "seq", "--top-p", "0.95"])
    with pytest.raises(ValueError, match="top-p 1.0"):
        train_grpo.parse_args(["--ratio-mode", "seq"])  # default top_p 0.95
    ok = train_grpo.parse_args(["--ratio-mode", "seq", "--top-p", "1.0"])
    assert ok.ratio_mode == "seq" and ok.top_p == pytest.approx(1.0)
    # cispo and token are NOT gated
    assert train_grpo.parse_args(["--ratio-mode", "cispo"]).ratio_mode == "cispo"
    # train_grpo re-checks the gate for directly-constructed namespaces, before
    # any model build (fails fast).
    args = train_grpo.parse_args([])
    args.ratio_mode = "seq"
    args.top_p = 0.5
    with pytest.raises(ValueError, match="top-p 1.0"):
        train_grpo.train_grpo(args)
    args.ratio_mode = "bogus"
    with pytest.raises(ValueError, match="Unsupported ratio_mode"):
        train_grpo.train_grpo(args)


def test_mixed_r_validation(tmp_path: Path):
    tok = _TinyTokenizer()
    init_ckpt = tmp_path / "init.pt"
    _save_tiny_init_ckpt(init_ckpt)
    # gate P2-7: ALL mixed-r values out of range -> ValueError
    args = train_grpo.parse_args(
        _grpo_e2e_args(
            tmp_path / "out",
            init_ckpt,
            1,
            ["--mixed-r-groups", "--mixed-r-values", "4,6,8"],
        )
    )
    with pytest.raises(ValueError, match="outside the resolved loop range"):
        train_grpo.train_grpo(args, tokenizer=tok)
    # gate P2-7: even PARTIALLY out-of-range values raise (no silent dropping):
    # 2,3 are inside [2,3] but 8 is not -> must raise, not silently drop 8.
    args_partial = train_grpo.parse_args(
        _grpo_e2e_args(
            tmp_path / "out_partial",
            init_ckpt,
            1,
            ["--mixed-r-groups", "--mixed-r-values", "2,3,8"],
        )
    )
    with pytest.raises(ValueError, match="outside the resolved loop range"):
        train_grpo.train_grpo(args_partial, tokenizer=tok)
    # non-looped model -> ValueError
    args_plain = train_grpo.parse_args(
        [
            "--out-dir", str(tmp_path / "out_plain"),
            "--device", "cpu",
            "--dtype", "fp32",
            "--variant", "plain_50m",
            "--mixed-r-groups",
            "--max-steps", "1",
        ]
    )
    with pytest.raises(ValueError, match="requires a looped model"):
        train_grpo.train_grpo(
            args_plain,
            tokenizer=tok,
            model_overrides={
                "vocab_size": 256,
                "d_emb": 16,
                "dim": 32,
                "n_heads": 4,
                "n_kv_heads": 2,
                "d_ff": 64,
                "n_layers": 2,
                "max_seq_len": 128,
            },
        )
    # bad values string -> ValueError
    args_bad = train_grpo.parse_args(
        _grpo_e2e_args(tmp_path / "out2", init_ckpt, 1, ["--mixed-r-groups", "--mixed-r-values", "a,b"])
    )
    with pytest.raises(ValueError, match="comma-separated ints"):
        train_grpo.train_grpo(args_bad, tokenizer=tok)


def test_generate_grouped_rollouts_num_loops_per_rollout_validation():
    model = _tiny_v4_model(c_det=0.7).eval()
    tok = _TinyTokenizer()
    pr = train_grpo.GRPOPrompt(family="arithmetic", eval_task="gsm8k", prompt="Compute 2+2", target="4")
    with pytest.raises(ValueError, match="num_loops_per_rollout"):
        train_grpo.generate_grouped_rollouts(
            model,
            tok,
            [pr],
            group_size=2,
            num_loops_per_rollout=[4],  # wrong length: need 2
            max_new_tokens=4,
            max_seq_len=64,
        )


# ---------------------------------------------------------------------------
# RL-4: mixed-r groups, v4 Quad-RBF c_det=0.7 epoch-0 ratio == 1.000000
# ---------------------------------------------------------------------------


def _generate_mixed_r_v4(model, tok, rs: list[int], seed: int = 123):
    pr = train_grpo.GRPOPrompt(
        family="arithmetic", eval_task="gsm8k", prompt="Compute 2+2 now", target="4"
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pil, grouped, glps = train_grpo.generate_grouped_rollouts(
        model,
        tok,
        [pr],
        group_size=len(rs),
        rollout_batch_size=len(rs),
        max_new_tokens=10,
        max_seq_len=64,
        num_loops=None,
        num_loops_per_rollout=list(rs),
        temperature=0.8,
        top_p=1.0,
        device=torch.device("cpu"),
        generator=gen,
        return_logprobs=True,
    )
    return pil[0], grouped[0], glps[0]


def test_v4_cdet07_mixed_r_epoch0_ratio_one_and_wrong_r_mutant():
    """Headline RL-4 check: on a real v4 Quad-RBF model with c_det=0.7, rollouts
    generated at their own r_i in {4,6,8} re-forward at the matching r_i with
    epoch-0 ratio 1.000000 per token; re-forwarding at the WRONG r breaks parity
    by orders of magnitude (proving r-matched forwards are load-bearing)."""
    model = _tiny_v4_model(c_det=0.7, seed=0).eval()
    tok = _TinyTokenizer()
    rs = [4, 6, 8]
    p_ids, comps, old_lps = _generate_mixed_r_v4(model, tok, rs)
    all_ratios: list[torch.Tensor] = []
    n_tokens = 0
    for comp, old_lp, r_i in zip(comps, old_lps, rs):
        if not comp:
            continue
        with torch.no_grad():
            new_lp = train_grpo.compute_completion_logprobs(
                model, p_ids, comp, num_loops=r_i, logprob_chunk_size=4, temperature=0.8
            )
            ratio = torch.exp(new_lp - old_lp.to(new_lp.device))
            # wrong-r mutant must break parity loudly
            wrong_r = 4 if r_i != 4 else 8
            new_wrong = train_grpo.compute_completion_logprobs(
                model, p_ids, comp, num_loops=wrong_r, logprob_chunk_size=4, temperature=0.8
            )
        max_dev = float((ratio - 1.0).abs().max())
        assert max_dev < 1e-5, f"r={r_i} epoch-0 ratio deviates from 1: {max_dev}"
        all_ratios.append(ratio)
        n_tokens += len(comp)
        mutant_dev = float((new_wrong - old_lp.to(new_wrong.device)).abs().max())
        match_dev = float((new_lp - old_lp.to(new_lp.device)).abs().max())
        assert mutant_dev > 1e-3, f"r={r_i} wrong-r mutant too small: {mutant_dev}"
        assert mutant_dev > 100 * max(match_dev, 1e-12)
    assert n_tokens >= 5, "too few generated tokens to verify parity"
    pooled = torch.cat(all_ratios)
    mean_ratio = float(pooled.mean())
    assert abs(mean_ratio - 1.0) < 1e-6
    # the headline number: epoch-0 ratio prints as exactly 1.000000
    assert f"{mean_ratio:.6f}" == "1.000000"


@pytest.mark.parametrize("ratio_mode", ["token", "seq", "cispo"])
def test_v4_cdet07_mixed_r_epoch0_ratio_one_all_ratio_modes(ratio_mode: str):
    """Under mixed-r groups, one accumulate pass at epoch 0 (new == old policy) must
    see ratio 1.000000 for every rollout at its own r_i, for each ratio mode, with
    gradient flowing to the Quad-RBF c_det parameter."""
    model = _tiny_v4_model(c_det=0.7, seed=0)
    tok = _TinyTokenizer()
    rs = [4, 6, 8]
    model.eval()
    p_ids, comps, old_lps = _generate_mixed_r_v4(model, tok, rs)
    advs = [1.0, -1.0, 0.5]
    cached = []
    for comp, old_lp, r_i, adv in zip(comps, old_lps, rs, advs):
        if not comp:
            continue
        # epoch-0 ratio check at the rollout's own r_i
        with torch.no_grad():
            new_lp = train_grpo.compute_completion_logprobs(
                model, p_ids, comp, num_loops=r_i, logprob_chunk_size=4, temperature=0.8
            )
        ratio = torch.exp(new_lp - old_lp.to(new_lp.device))
        assert float((ratio - 1.0).abs().max()) < 1e-5
        assert f"{float(ratio.mean()):.6f}" == "1.000000"
        cached.append((p_ids, comp, adv, old_lp.detach(), None, r_i))
    assert len(cached) >= 2

    model.train()
    model.zero_grad(set_to_none=True)
    ep_loss, ep_kl, ep_clip = train_grpo.accumulate_grpo_microbatch_grads(
        model,
        cached,
        denom=float(len(cached)),
        rollout_micro_batch=2,
        num_loops=None,  # every item carries its own r_i
        device=torch.device("cpu"),
        logprob_chunk_size=4,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        loss_norm="const_max_len",
        max_new_tokens=10,
        temperature=0.8,
        ratio_mode=ratio_mode,
    )
    assert math.isfinite(ep_loss) and math.isfinite(ep_kl) and math.isfinite(ep_clip)
    assert model.quad_c_det.grad is not None
    assert model.quad_c_det.grad.abs().item() > 0, f"{ratio_mode}: quad_c_det got zero grad"


def test_v4_cdet07_mixed_r_token_and_seq_epoch0_losses_match():
    """At epoch 0 (ratio exactly 1) token and seq modes must produce identical
    losses (the broadcast sequence ratio equals the per-token ratio)."""
    model = _tiny_v4_model(c_det=0.7, seed=0)
    tok = _TinyTokenizer()
    rs = [4, 6, 8]
    model.eval()
    p_ids, comps, old_lps = _generate_mixed_r_v4(model, tok, rs)
    cached = [
        (p_ids, comp, adv, old_lp.detach(), None, r_i)
        for comp, old_lp, r_i, adv in zip(comps, old_lps, rs, [1.0, -1.0, 0.5])
        if comp
    ]
    losses = {}
    for mode in ("token", "seq"):
        model.train()
        model.zero_grad(set_to_none=True)
        ep_loss, _, _ = train_grpo.accumulate_grpo_microbatch_grads(
            model,
            cached,
            denom=float(len(cached)),
            rollout_micro_batch=2,
            num_loops=None,
            device=torch.device("cpu"),
            logprob_chunk_size=4,
            clip_low=0.2,
            clip_high=0.28,
            kl_coef=0.0,
            loss_norm="const_max_len",
            max_new_tokens=10,
            temperature=0.8,
            ratio_mode=mode,
        )
        losses[mode] = ep_loss
    assert losses["token"] == pytest.approx(losses["seq"], abs=1e-5)


# ---------------------------------------------------------------------------
# RL-4: loop-cost coefficient cancellation vs mixed-r credit assignment
# ---------------------------------------------------------------------------


def test_loop_cost_cancels_at_fixed_r_and_bites_under_mixed_r():
    # fixed r (both rollouts r=4, both correct): loop cost is a constant shift ->
    # still zero variance -> group filtered exactly like without the coefficient.
    res_fixed = _collect_scripted(
        [[1.0, 1.0]], grouped_rs=[[4, 4]], loop_cost_coef=0.5
    )
    assert res_fixed["effective_groups"] == []
    assert res_fixed["zero_var_skipped"] == 1

    # mixed r (4 vs 8) with identical raw rewards, both CORRECT: the loop cost
    # creates spread, the group is accepted, and advantages assign loop-depth
    # credit among correct completions.
    res_mixed = _collect_scripted(
        [[1.0, 1.0]], grouped_rs=[[4, 8]], loop_cost_coef=0.5
    )
    assert len(res_mixed["effective_groups"]) == 1
    kept_rewards = res_mixed["effective_groups"][0][4]
    assert kept_rewards == pytest.approx([-1.0, -3.0])  # 1.0 - 0.5*r_i
    assert res_mixed["effective_group_num_loops"] == [[4, 8]]
    advs = train_grpo.compute_group_advantages(kept_rewards, adv_norm="dr_grpo")
    assert advs == pytest.approx([1.0, -1.0])

    # gate P1-2 regression: an ALL-WRONG mixed-r group with loop_cost_coef > 0
    # must NOT get fake variance from the loop cost (wrong rollouts are never
    # shaped) -> zero variance -> DAPO-filtered, zero advantages, no reinforcement
    # of wrong shallow-r completions.
    res_all_wrong = _collect_scripted(
        [[0.15, 0.15, 0.15, 0.15]], grouped_rs=[[4, 4, 8, 8]], loop_cost_coef=0.5
    )
    assert res_all_wrong["effective_groups"] == []
    assert res_all_wrong["zero_var_skipped"] == 1

    # gate P1-2: in a mixed group the WRONG rollout keeps its raw reward even at
    # deep r (only correct rollouts are loop-cost shaped).
    res_mixed_correct = _collect_scripted(
        [[1.0, 0.15]], grouped_rs=[[4, 8]], loop_cost_coef=0.5
    )
    assert len(res_mixed_correct["effective_groups"]) == 1
    kept = res_mixed_correct["effective_groups"][0][4]
    assert kept[0] == pytest.approx(1.0 - 0.5 * 4)  # correct @ r=4 shaped
    assert kept[1] == pytest.approx(0.15)  # wrong @ r=8 NOT shaped

    # control: mixed r but coef 0 -> raw zero variance -> filtered
    res_control = _collect_scripted(
        [[1.0, 1.0]], grouped_rs=[[4, 8]], loop_cost_coef=0.0
    )
    assert res_control["effective_groups"] == []
    assert res_control["zero_var_skipped"] == 1

    # control: raw spread without loop cost still accepted, rewards unadjusted
    res_spread = _collect_scripted(
        [[1.0, 0.5]], grouped_rs=[[4, 8]], loop_cost_coef=0.0
    )
    assert len(res_spread["effective_groups"]) == 1
    assert res_spread["effective_groups"][0][4] == pytest.approx([1.0, 0.5])


# ---------------------------------------------------------------------------
# RL-5: rloo advantages and ratio modes
# ---------------------------------------------------------------------------


def test_rloo_leave_one_out_advantages():
    rewards = [1.0, 0.0, 0.0, 0.0]
    advs = train_grpo.compute_group_advantages(rewards, adv_norm="rloo")
    # A_0 = 1 - mean(0,0,0) = 1 ; A_j = 0 - mean(1,0,0) = -1/3
    assert advs[0] == pytest.approx(1.0)
    for a in advs[1:]:
        assert a == pytest.approx(-1.0 / 3.0)
    # zero-variance group -> zeros (rloo of a constant group is 0 anyway)
    assert train_grpo.compute_group_advantages([0.5, 0.5], adv_norm="rloo") == [0.0, 0.0]
    # adv_clip still applies
    clipped = train_grpo.compute_group_advantages([10.0, 0.0], adv_norm="rloo", adv_clip=5.0)
    assert clipped[0] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="Unsupported adv_norm"):
        train_grpo.compute_group_advantages([1.0, 0.0], adv_norm="nope")


def test_ratio_mode_seq_clips_at_sequence_level():
    old = torch.zeros(4)
    # per-token log-ratios +0.5 / -0.5: token ratios exp(±0.5) leave [0.8, 1.28],
    # but the sequence mean is 0 -> seq ratio exactly 1 -> no clipping at all.
    new = (old + torch.tensor([0.5, -0.5, 0.5, -0.5])).requires_grad_(True)
    loss_tok, _, cf_tok = train_grpo.compute_grpo_token_loss(
        new, old, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="token",
    )
    assert float(cf_tok.detach()) > 0.0  # token mode clips the +0.5 tokens
    loss_seq, _, cf_seq = train_grpo.compute_grpo_token_loss(
        new, old, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="seq",
    )
    assert float(cf_seq.detach()) == 0.0
    # seq ratio == 1 -> pg = -adv per token -> token_mean loss == -1
    assert float(loss_seq.detach()) == pytest.approx(-1.0)

    # constant offset ln(2) per token: seq ratio 2.0 > 1.28 -> clipped once at
    # sequence level -> pg = -1.28 per token.
    new2 = (old + math.log(2.0)).requires_grad_(True)
    loss_seq2, _, cf_seq2 = train_grpo.compute_grpo_token_loss(
        new2, old, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="seq",
    )
    assert float(cf_seq2.detach()) == 1.0
    assert float(loss_seq2.detach()) == pytest.approx(-1.28)
    with pytest.raises(ValueError, match="Unsupported ratio_mode"):
        train_grpo.compute_grpo_token_loss(new2, old, 1.0, ratio_mode="bogus")


def test_ratio_mode_cispo_gradient_survives_outside_trust_region():
    old = torch.zeros(3)
    # ratio exp(ln 2) = 2.0 > high bound 1.28 with adv > 0: token mode's min()
    # selects the clipped branch -> zero gradient w.r.t. new_logp.
    new_tok = (old + math.log(2.0)).requires_grad_(True)
    loss_tok, _, cf_tok = train_grpo.compute_grpo_token_loss(
        new_tok, old, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="token",
    )
    loss_tok.backward()
    assert float(new_tok.grad.abs().sum()) == 0.0
    assert float(cf_tok.detach()) == 1.0

    # cispo: detached clamped weight (1.28) scales the logp gradient -> nonzero.
    new_cis = (old + math.log(2.0)).requires_grad_(True)
    loss_cis, _, cf_cis = train_grpo.compute_grpo_token_loss(
        new_cis, old, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="cispo",
    )
    loss_cis.backward()
    assert float(cf_cis.detach()) == 1.0
    grad = new_cis.grad
    assert grad is not None and float(grad.abs().sum()) > 0.0
    # d/dnew_t mean_t(-(1.28 * new_t * 1)) = -1.28 / 3 per token
    assert torch.allclose(grad, torch.full_like(grad, -1.28 / 3.0), atol=1e-6)


def test_cispo_upper_only_clipping_small_ratio_no_amplification():
    """Gate P1-3 regression: with the default upper-only IS clipping
    (cispo_clip_low=1.0 -> lower bound 0.0), a token at r=0.05 with A=-1 must get
    weight 0.05 (gradient scales DOWN with the ratio), not the old 0.8 floor that
    amplified the gradient ~16x. The old symmetric floor remains available via
    cispo_clip_low=0.2."""
    old = torch.zeros(3)
    new = (old + math.log(0.05)).requires_grad_(True)  # ratio r = 0.05

    # default (upper-only): weight = clamp(0.05, 0.0, 1.28) = 0.05
    loss, _, cf = train_grpo.compute_grpo_token_loss(
        new, old, advantage=-1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="cispo",
    )
    loss.backward()
    grad = new.grad
    # d/dnew_t mean_t(-(w * new_t * A)) = -w*A/L = +0.05/3 per token (A=-1)
    assert torch.allclose(grad, torch.full_like(grad, 0.05 / 3.0), atol=1e-6)
    # decisively NOT the old 0.8 floor (0.8/3 ~= 0.267, a ~16x amplification)
    assert float(grad.abs().max()) < 0.1
    assert float(cf.detach()) == 0.0  # 0.05 is inside [0.0, 1.28]: not clipped

    # explicit legacy floor: cispo_clip_low=0.2 -> lower bound 0.8 -> weight 0.8
    new_legacy = (old + math.log(0.05)).requires_grad_(True)
    loss_legacy, _, cf_legacy = train_grpo.compute_grpo_token_loss(
        new_legacy, old, advantage=-1.0, clip_low=0.2, clip_high=0.28, kl_coef=0.0,
        loss_norm="token_mean", ratio_mode="cispo", cispo_clip_low=0.2,
    )
    loss_legacy.backward()
    assert torch.allclose(
        new_legacy.grad, torch.full_like(new_legacy.grad, 0.8 / 3.0), atol=1e-6
    )
    assert float(cf_legacy.detach()) == 1.0  # 0.05 < 0.8: clipped at the floor


# ---------------------------------------------------------------------------
# RL-6: EMA band-pass curriculum
# ---------------------------------------------------------------------------


def test_ema_curriculum_update_modulate_and_state_roundtrip():
    ema = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    ema.update("arithmetic", 1, 1.0)
    assert ema.stats[("arithmetic", 1)] == pytest.approx(1.0)
    ema.update("arithmetic", 1, 0.0)
    assert ema.stats[("arithmetic", 1)] == pytest.approx(0.5)  # 0.5*1 + 0.5*0
    assert ema.counts[("arithmetic", 1)] == 2

    base = (0.15, 0.35, 0.50)
    # no stats -> base weights unchanged
    fresh = train_grpo.EMACurriculum(alpha=0.1, target_pass=0.5)
    assert fresh.modulate_tier_weights(base) == base

    # tier 3 stuck at p=0 (all wrong) -> downweighted; tier 1 unexplored -> kept
    for _ in range(20):
        ema.update("nav", 3, 0.0)
    mod = ema.modulate_tier_weights(base)
    assert mod[2] < base[2]
    assert mod[0] == pytest.approx(base[0])
    # a tier sitting exactly at the target keeps full weight
    ema2 = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    ema2.update("arithmetic", 2, 1.0)
    ema2.update("arithmetic", 2, 0.0)
    assert ema2.stats[("arithmetic", 2)] == pytest.approx(0.5)
    mod2 = ema2.modulate_tier_weights(base)
    assert mod2[1] == pytest.approx(base[1])

    # state dict roundtrip (checkpoint persistence). gate P2-5: load_state_dict
    # does NOT overwrite hparams by default (explicit CLI values win on resume).
    sd = ema.state_dict()
    restored = train_grpo.EMACurriculum(alpha=0.9, target_pass=0.1)
    restored.load_state_dict(sd)
    assert restored.alpha == pytest.approx(0.9)  # constructor value kept
    assert restored.target_pass == pytest.approx(0.1)
    assert restored.stats == ema.stats
    assert restored.counts == ema.counts
    # explicit opt-in to adopt checkpoint hparams
    restored_hp = train_grpo.EMACurriculum(alpha=0.9, target_pass=0.1)
    restored_hp.load_state_dict(sd, restore_hparams=True)
    assert restored_hp.alpha == pytest.approx(ema.alpha)
    assert restored_hp.target_pass == pytest.approx(ema.target_pass)
    # json-safe keys survive a json roundtrip too
    sd_json = json.loads(json.dumps(sd))
    restored2 = train_grpo.EMACurriculum()
    restored2.load_state_dict(sd_json)
    assert restored2.stats == ema.stats

    # gate P2-5: stale removed-family state is pruned
    ema3 = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    ema3.update("arithmetic", 1, 1.0)
    ema3.update("removed_family", 2, 0.0)
    n_pruned = ema3.prune_inactive_families({"arithmetic"})
    assert n_pruned == 1
    assert ("removed_family", 2) not in ema3.stats
    assert ("arithmetic", 1) in ema3.stats

    with pytest.raises(ValueError):
        train_grpo.EMACurriculum(alpha=0.0)
    with pytest.raises(ValueError):
        train_grpo.EMACurriculum(alpha=1.5)
    with pytest.raises(ValueError):
        train_grpo.EMACurriculum(target_pass=1.5)


def test_ema_group_level_update_is_rollout_order_invariant():
    """Gate P2-5: EMA updates happen at the prompt-GROUP level (one aggregate pass
    rate per group), so a 1/8-correct group gives the same observation no matter
    where the correct rollout sits inside the group."""
    # same group content, correct rollout first vs last -> identical group record
    res_first = _collect_scripted([[1.15, 0.15, 0.15, 0.15]])
    res_last = _collect_scripted([[0.15, 0.15, 0.15, 1.15]])
    rec_first = res_first["group_pass_records"]
    rec_last = res_last["group_pass_records"]
    assert len(rec_first) == len(rec_last) == 1
    assert rec_first[0][2] == pytest.approx(0.25)  # 1/4 correct
    assert rec_last[0][2] == pytest.approx(0.25)
    assert rec_first[0][:2] == rec_last[0][:2]  # same (family, tier)

    # feeding the two orders into fresh EMA states yields identical stats
    ema_a = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    ema_b = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    ema_a.update_many_groups(rec_first)
    ema_b.update_many_groups(rec_last)
    assert ema_a.stats == ema_b.stats
    assert ema_a.counts == ema_b.counts


def test_ema_group_pass_records_cover_all_groups_including_discarded():
    # slot 0: zero-variance -> discarded; slot 1: spread -> accepted
    res = _collect_scripted([[0.0, 0.0, 0.0, 0.0], [1.15, 0.15, 0.15, 0.15]])
    assert len(res["effective_groups"]) == 1
    assert res["n_generated"] == 8
    records = res["group_pass_records"]
    # ONE record per generated group (accepted + discarded): no survivorship bias
    assert len(records) == 2
    rates = sorted(r for _, _, r in records)
    assert rates == pytest.approx([0.0, 0.25])  # 0/4 and 1/4 correct
    assert all(fam == "arithmetic" and tier in (1, 2, 3) for fam, tier, _ in records)
    # unfiltered raw reward sum over all generated rollouts
    assert res["generated_reward_sum"] == pytest.approx(1.15 + 0.15 * 3)


def test_ema_tier_weight_mod_forwarded_to_pool_sample():
    """collect_dynamic_rollout_groups must forward tier_weight_mod to pool.sample
    only when set (duck-typed pools without the kwarg keep working)."""

    class _DummyPool:
        def __init__(self):
            self.calls = []

        def sample(self, n, step_frac=None):
            self.calls.append((n, step_frac))
            return [
                train_grpo.GRPOPrompt(
                    family="arithmetic", eval_task="gsm8k", prompt="Compute 2+2", target="4"
                )
                for _ in range(n)
            ]

    pool = _DummyPool()

    def gen_fn(prompts):
        return [[2, 20, 3] for _ in prompts], [[[4, 30, 5, 3], [4, 31, 5, 3]] for _ in prompts]

    rewards = iter([1.0, 0.0])

    def score_fn(pr, comp_ids):
        return _make_rb(next(rewards), correct=False)

    res = train_grpo.collect_dynamic_rollout_groups(
        pool, n_slots=1, max_resample_attempts=0, generate_fn=gen_fn, score_fn=score_fn
    )
    assert len(res["effective_groups"]) == 1
    assert pool.calls == [(1, None)]


def test_ema_curriculum_active_when_curriculum_off():
    """Gate P1-1 regression: with use_curriculum=False (--curriculum off), a
    tier_weight_mod must still take effect -- starting from UNIFORM base tier
    weights (1/3, 1/3, 1/3) -- instead of being silently skipped."""
    seen_bases: list[tuple[float, float, float]] = []

    def recording_mod(base):
        seen_bases.append(tuple(base))
        return (1.0, 0.0, 0.0)  # force tier 1 only

    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic", "word_math", "bool_logic"), use_curriculum=False, seed=3
    )
    sampled = pool.sample(60, tier_weight_mod=recording_mod)
    # the modulator ran with the UNIFORM base (curriculum off -> no schedule)
    assert seen_bases, "tier_weight_mod was skipped under use_curriculum=False"
    assert all(b == pytest.approx((1 / 3, 1 / 3, 1 / 3)) for b in seen_bases)
    # and its output actually drove sampling: every prompt came from tier 1
    assert sampled
    assert all(p.tier == 1 for p in sampled)

    # without the modulator, the non-tiered path produces mixed tiers
    pool_plain = train_grpo.VerifiablePromptPool(
        families=("arithmetic", "word_math", "bool_logic"), use_curriculum=False, seed=3
    )
    tiers_plain = {p.tier for p in pool_plain.sample(60)}
    assert len(tiers_plain) > 1

    # with a curriculum schedule the modulator still receives the scheduled base
    seen_bases2: list[tuple[float, float, float]] = []

    def recording_mod2(base):
        seen_bases2.append(tuple(base))
        return base

    pool_sched = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), use_curriculum=True, seed=3
    )
    pool_sched.sample(4, step_frac=0.0, tier_weight_mod=recording_mod2)
    assert seen_bases2 and seen_bases2[0] != pytest.approx((1 / 3, 1 / 3, 1 / 3))


# ---------------------------------------------------------------------------
# RL-7: deterministic holdout split
# ---------------------------------------------------------------------------


def test_holdout_split_deterministic_disjoint_and_never_sampled(tmp_path: Path):
    jsonl = tmp_path / "prompts.jsonl"
    _write_prompt_jsonl(jsonl, 40)

    pool = train_grpo.VerifiablePromptPool(
        prompt_jsonl=str(jsonl), jsonl_prob=1.0, use_curriculum=False, seed=1, holdout_frac=0.25
    )
    n_total = len(pool.jsonl_prompts) + len(pool.holdout_prompts)
    assert n_total == 40
    assert 0 < len(pool.holdout_prompts) < 40
    train_texts = {p.prompt for p in pool.jsonl_prompts}
    holdout_texts = {p.prompt for p in pool.holdout_prompts}
    assert train_texts.isdisjoint(holdout_texts)

    # determinism: same file, different seed -> identical split
    pool_b = train_grpo.VerifiablePromptPool(
        prompt_jsonl=str(jsonl), jsonl_prob=1.0, use_curriculum=False, seed=999, holdout_frac=0.25
    )
    assert {p.prompt for p in pool_b.holdout_prompts} == holdout_texts

    # determinism under row reordering (hash-of-prompt split, not row index)
    lines = jsonl.read_text().splitlines()
    shuffled = tmp_path / "prompts_shuffled.jsonl"
    shuffled.write_text("\n".join(reversed(lines)) + "\n")
    pool_c = train_grpo.VerifiablePromptPool(
        prompt_jsonl=str(shuffled), jsonl_prob=1.0, use_curriculum=False, seed=1, holdout_frac=0.25
    )
    assert {p.prompt for p in pool_c.holdout_prompts} == holdout_texts

    # the holdout slice is never sampled during training
    sampled = pool.sample(200)
    assert sampled
    assert all(p.prompt in train_texts for p in sampled)
    assert not any(p.prompt in holdout_texts for p in sampled)

    # holdout_frac 0 -> no holdout
    pool_off = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jsonl), holdout_frac=0.0)
    assert pool_off.holdout_prompts == []
    assert len(pool_off.jsonl_prompts) == 40

    # split matches the documented sha256 bucket rule
    for p in pool.holdout_prompts:
        bucket = int(hashlib.sha256(p.prompt.encode("utf-8")).hexdigest()[:8], 16) % 10_000
        assert bucket < 2500


def test_holdout_split_guards_and_validation(tmp_path: Path):
    """Gate P1-4a/P2-6: the train split never empties, invalid fractions raise,
    and eval slices are deterministic seeded subsamples."""
    # 1-row JSONL with holdout_frac > 0: everything stays in train, holdout empty
    one = tmp_path / "one.jsonl"
    _write_prompt_jsonl(one, 1)
    pool_one = train_grpo.VerifiablePromptPool(
        prompt_jsonl=str(one), holdout_frac=0.5, seed=1
    )
    assert len(pool_one.jsonl_prompts) == 1
    assert pool_one.holdout_prompts == []

    # tiny sets never lose their last train row, even at extreme fractions
    for n_rows in (2, 3, 5):
        f = tmp_path / f"tiny_{n_rows}.jsonl"
        _write_prompt_jsonl(f, n_rows)
        pool_t = train_grpo.VerifiablePromptPool(
            prompt_jsonl=str(f), holdout_frac=0.99, seed=1
        )
        assert len(pool_t.jsonl_prompts) >= 1
        assert len(pool_t.jsonl_prompts) + len(pool_t.holdout_prompts) == n_rows

    # gate P2-6: invalid fractions raise instead of silent clamping
    with pytest.raises(ValueError):
        train_grpo.VerifiablePromptPool(prompt_jsonl=str(one), holdout_frac=1.0)
    with pytest.raises(ValueError):
        train_grpo.VerifiablePromptPool(prompt_jsonl=str(one), holdout_frac=-0.1)
    with pytest.raises(ValueError):
        train_grpo.VerifiablePromptPool(prompt_jsonl=str(one), holdout_frac=1.5)

    # deterministic seeded subsample: stable across calls, capped, order-stable
    jsonl = tmp_path / "prompts.jsonl"
    _write_prompt_jsonl(jsonl, 40)
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jsonl), seed=1)
    prompts = pool.jsonl_prompts
    s1 = train_grpo.VerifiablePromptPool.deterministic_subsample(prompts, 5, seed=42)
    s2 = train_grpo.VerifiablePromptPool.deterministic_subsample(prompts, 5, seed=42)
    assert [p.prompt for p in s1] == [p.prompt for p in s2]
    assert len(s1) == 5
    # k >= len -> whole list; k <= 0 or empty -> []
    assert train_grpo.VerifiablePromptPool.deterministic_subsample(prompts, 100, seed=42) == prompts
    assert train_grpo.VerifiablePromptPool.deterministic_subsample(prompts, 0, seed=42) == []
    assert train_grpo.VerifiablePromptPool.deterministic_subsample([], 5, seed=42) == []


# ---------------------------------------------------------------------------
# end-to-end CPU smoke runs through train_grpo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio_mode", ["token", "seq", "cispo"])
def test_train_grpo_e2e_ratio_modes(tmp_path: Path, ratio_mode: str):
    tok = _TinyTokenizer()
    init_ckpt = tmp_path / "init.pt"
    _save_tiny_init_ckpt(init_ckpt)
    out_dir = tmp_path / f"out_{ratio_mode}"
    extra = ["--ratio-mode", ratio_mode, "--kl-coef", "0.0"]
    if ratio_mode == "seq":
        extra += ["--top-p", "1.0"]
    args = train_grpo.parse_args(_grpo_e2e_args(out_dir, init_ckpt, 1, extra))
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["steps"] == 1
    records = _read_metrics(out_dir)
    log_records = [r for r in records if "step" in r and "grpo_loss" in r]
    assert log_records, "no log record written"
    assert all(r["ratio_mode"] == ratio_mode for r in log_records)


def test_train_grpo_e2e_all_upgrades_combined_and_resume(tmp_path: Path):
    """One run with every upgrade on: mixed-r groups + loop cost + rloo + cispo +
    EMA curriculum + JSONL holdout gap monitor, then a resume proving EMA state
    persistence."""
    tok = _TinyTokenizer()
    init_ckpt = tmp_path / "init.pt"
    _save_tiny_init_ckpt(init_ckpt)
    jsonl = tmp_path / "prompts.jsonl"
    _write_prompt_jsonl(jsonl, 40)
    out_dir = tmp_path / "out_all"

    extra = [
        "--mixed-r-groups",
        "--mixed-r-values", "2,3",
        "--loop-cost-coef", "0.05",
        "--ratio-mode", "cispo",
        "--adv-norm", "rloo",
        "--ema-curriculum",
        "--ema-curriculum-alpha", "0.5",
        "--prompt-jsonl", str(jsonl),
        "--jsonl-prob", "0.5",
        "--holdout-frac", "0.3",
        "--eval-every", "1",
        "--eval-samples", "2",
        "--save-every", "1",
        "--kl-coef", "0.02",
        "--no-mask-overlong",
    ]
    args = train_grpo.parse_args(_grpo_e2e_args(out_dir, init_ckpt, 2, extra))
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["steps"] == 2

    records = _read_metrics(out_dir)
    log_records = [r for r in records if "grpo_loss" in r]
    assert log_records
    # mixed-r config is active in every log record; gate P2-7: num_loops logs null
    # under mixed-r (rollout_loops carries the per-rollout truth when groups train;
    # a random-init tiny model scores all rollouts 0.0, so groups may all be
    # zero-variance -- the scripted-reward e2e below covers the training path).
    for r in log_records:
        assert r["ratio_mode"] == "cispo"
        assert r["mixed_r_values"] == [2, 3]
        assert r["num_loops"] is None
        assert set(r["rollout_loops"]) <= {2, 3}
        assert "ema_tier_pass" in r

    # gate P1-4b: apples-to-apples holdout gap -- both slices evaluated greedily
    # under the same protocol, gap = train_slice_eval_reward - holdout_eval_reward
    eval_records = [r["eval"] for r in records if "eval" in r]
    assert eval_records
    gap_records = [e for e in eval_records if "train_minus_holdout_reward_gap" in e]
    assert gap_records, "no holdout gap record"
    for e in gap_records:
        assert e["holdout_n"] >= 1
        assert e["train_slice_n"] >= 1
        assert e["holdout_eval_reward"] is not None
        assert e["train_slice_eval_reward"] is not None
        assert e["train_minus_holdout_reward_gap"] == pytest.approx(
            e["train_slice_eval_reward"] - e["holdout_eval_reward"], abs=2e-4
        )

    # EMA state persisted in the checkpoint (explicit CLI alpha respected)
    payload = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    ema_state = payload.get("ema_curriculum_state")
    assert ema_state is not None and ema_state["stats"], "EMA state missing in checkpoint"
    assert ema_state["alpha"] == pytest.approx(0.5)
    counts_before = sum(ema_state["counts"].values())
    assert counts_before > 0

    # resume: EMA state restored exactly and keeps growing; gate P2-5: an explicit
    # CLI --ema-curriculum-alpha override wins over the checkpoint value.
    extra_resume = [
        "--mixed-r-groups",
        "--mixed-r-values", "2,3",
        "--loop-cost-coef", "0.05",
        "--ratio-mode", "cispo",
        "--adv-norm", "rloo",
        "--ema-curriculum",
        "--ema-curriculum-alpha", "0.9",
        "--prompt-jsonl", str(jsonl),
        "--jsonl-prob", "0.5",
        "--holdout-frac", "0.3",
        "--eval-every", "1",
        "--eval-samples", "2",
        "--save-every", "1",
        "--kl-coef", "0.02",
        "--no-mask-overlong",
    ]
    args_resume = train_grpo.parse_args(
        _grpo_e2e_args(out_dir, init_ckpt, 3, ["--resume", "auto"] + extra_resume)
    )
    res2 = train_grpo.train_grpo(args_resume, tokenizer=tok)
    assert res2["steps"] == 3
    payload2 = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert payload2["step"] == 3
    ema_state2 = payload2.get("ema_curriculum_state")
    assert ema_state2 is not None
    assert ema_state2["alpha"] == pytest.approx(0.9), "explicit CLI alpha must win on resume"
    counts_after = sum(ema_state2["counts"].values())
    assert counts_after > counts_before, "EMA state did not grow after resume"
    # restored keys are a subset of the grown state (exact resume, no reset)
    assert set(ema_state["stats"]).issubset(set(ema_state2["stats"]))


def test_train_grpo_e2e_tiny_jsonl_holdout_guard_and_eval_samples_zero(tmp_path: Path):
    """Gate P1-4a/P2-6 end-to-end: a 1-row JSONL with --holdout-frac must not empty
    the train pool or crash (monitor cleanly disabled), and --eval-samples 0 with
    --holdout-frac disables the gap monitor with a warning instead of evaluating
    the full holdout slice."""
    tok = _TinyTokenizer()
    init_ckpt = tmp_path / "init.pt"
    _save_tiny_init_ckpt(init_ckpt)

    # 1-row JSONL + holdout_frac 0.5: train keeps the row, holdout is empty
    one = tmp_path / "one.jsonl"
    _write_prompt_jsonl(one, 1)
    out_one = tmp_path / "out_one"
    args = train_grpo.parse_args(
        _grpo_e2e_args(
            out_one,
            init_ckpt,
            1,
            [
                "--prompt-jsonl", str(one),
                "--jsonl-prob", "1.0",
                "--holdout-frac", "0.5",
                "--eval-every", "1",
                "--eval-samples", "2",
                "--kl-coef", "0.0",
            ],
        )
    )
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["steps"] == 1
    records = _read_metrics(out_one)
    # no holdout gap records (holdout slice empty -> monitor disabled)
    assert not any("train_minus_holdout_reward_gap" in r.get("eval", {}) for r in records)

    # eval-samples 0 + holdout_frac > 0 on a normal JSONL: monitor disabled cleanly
    jsonl = tmp_path / "prompts.jsonl"
    _write_prompt_jsonl(jsonl, 40)
    out_zero = tmp_path / "out_zero"
    args_zero = train_grpo.parse_args(
        _grpo_e2e_args(
            out_zero,
            init_ckpt,
            1,
            [
                "--prompt-jsonl", str(jsonl),
                "--jsonl-prob", "0.5",
                "--holdout-frac", "0.3",
                "--eval-every", "1",
                "--eval-samples", "0",
                "--kl-coef", "0.0",
            ],
        )
    )
    res_zero = train_grpo.train_grpo(args_zero, tokenizer=tok)
    assert res_zero["steps"] == 1
    records_zero = _read_metrics(out_zero)
    assert not any("train_minus_holdout_reward_gap" in r.get("eval", {}) for r in records_zero)


def test_train_grpo_e2e_mixed_r_training_path_with_scripted_rewards(tmp_path: Path, monkeypatch):
    """End-to-end mixed-r TRAINING path: a random-init tiny model scores every
    rollout 0.0 (no format/correctness signal), so raw groups are all zero-variance.
    Scripting varied rewards through the module-level score function lets real
    groups train and proves the full path: per-rollout r_i sampling -> rollout
    items carrying r_i -> r-grouped old/ref/new forwards -> accumulate with
    6-tuples -> optimizer step, with loop-cost shaping correct rollouts only."""
    tok = _TinyTokenizer()
    init_ckpt = tmp_path / "init.pt"
    _save_tiny_init_ckpt(init_ckpt)
    out_dir = tmp_path / "out_scripted"

    def fake_score(eval_task, text, target, **kwargs):
        h = sum(ord(c) for c in text) % 5
        correct = (h % 2 == 0)
        total = (1.15 if correct else 0.15) + 0.01 * h
        return RewardBreakdown(
            total=total,
            correct=correct,
            correct_reward=1.0 if correct else 0.0,
            format_ok=True,
            format_reward=0.15,
            length_penalty=0.0,
            loop_detected=False,
            unclosed_think=False,
            loop_penalty=0.0,
            pred=None,
            think_tokens=10,
            total_tokens=len(text),
        )

    monkeypatch.setattr(train_grpo, "score_grpo_response", fake_score)

    extra = [
        "--mixed-r-groups",
        "--mixed-r-values", "2,3",
        "--loop-cost-coef", "0.1",
        "--ratio-mode", "cispo",
        "--adv-norm", "rloo",
        "--kl-coef", "0.02",
        "--no-mask-overlong",
        "--save-every", "1",
    ]
    args = train_grpo.parse_args(_grpo_e2e_args(out_dir, init_ckpt, 2, extra))
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["steps"] == 2
    # real groups trained and the optimizer actually stepped
    assert sum(res["effective_groups_history"]) >= 1
    assert res["opt_steps"] >= 1
    records = _read_metrics(out_dir)
    log_records = [r for r in records if "grpo_loss" in r]
    assert log_records
    assert any(r["rollout_loops"] for r in log_records), "no mixed-r rollout loops logged"
    for r in log_records:
        assert r["num_loops"] is None
        assert set(r["rollout_loops"]) <= {2, 3}
        assert r["ratio_mode"] == "cispo"
