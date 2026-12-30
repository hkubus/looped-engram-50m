"""Regression tests for the v4 GRPO/SFT P0/P1 fixes (le50m-sft-rl-review swarm 2026-12-28).

Covers:
  P0-1   Quad-RBF logprob parity: cached rollout old_logp vs teacher-forced new_logp
         at r=4 and r=8 on a real tiny use_quad_rbf_head=True v4 model with
         quad_c_det=0.5, non-zero quad_c_det / q-projection gradients in a Stage-4
         GRPO step, and a dropping-q mutant that must show a large discrepancy.
  P1-2   stale-resume guard: --resume with an existing checkpoint plus a conflicting
         --ckpt raises ValueError; re-passing the same --ckpt or omitting it works.
  P1-10  DAPO zero-reward-variance-only filter (shaped-reward groups keep training),
         overlong/unclosed rollout masking with recomputed denominators, messages-format
         prompt rows, --rollout-micro-batch default 4.
  P1-3a  v4 tensor-aux exit applies the engram_pre_coda gate with per-r loop_idx
         (parity with the int aux / main exit path) and enforces the r_min_sup floor;
         non-v4 models stay backward compatible.
  P1-1/4/12  scripts/run_v4_post_stage1_5090.sh: stage3 final artifact precedence
         (3c rft > wise-ft ckpt_best > 3b final), --kl-coef 0.01, eval loops 4 6 8,
         crash-resume without --ckpt.
  P1-6   decontam fail-closed (empty index raises instead of passing everything).
  P1-11  unified 512 max think-token budget in prepare_sft_reasoning.py.
"""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo
from config import get_preset_config, looped_engram_50m_v4
from model import LoopedTransformer
from reasoning_tasks import ContaminationFilter, RewardBreakdown

REPO_ROOT = Path(__file__).resolve().parent.parent
SHELL_SCRIPT = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"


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


def _tiny_v4_cfg(**overrides):
    """Real v4 preset (Quad-RBF head + Engram v4 + r_min_sup=1), shrunk for CPU."""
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


def _tiny_v4_model(c_det: float = 0.5, seed: int = 0) -> LoopedTransformer:
    torch.manual_seed(seed)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    assert model.use_quad_rbf_head and model.quad_c_det is not None
    with torch.no_grad():
        model.quad_c_det.fill_(c_det)
    model.engram_table.dropout.p = 0.0
    return model


def _tiny_nonv4_cfg(**overrides):
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=160,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=4,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(61, 67),
        engram_core_layer_idx=0,
        use_fused_ops=False,
        engram_dropout=0.0,
        ce_chunk_size=16,
    )
    base.update(overrides)
    return get_preset_config("looped_engram_50m", **base)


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


# ---------------------------------------------------------------------------
# P0-1: Quad-RBF logprob parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_loops", [4, 8])
def test_p0_1_cached_rollout_logp_matches_teacher_forced(num_loops: int):
    """Cached KV-cache rollout old_logp must match full teacher-forced new_logp
    per-token on a real quad v4 model (epoch-0 ratio == 1.0000 for all t >= 0)."""
    model = _tiny_v4_model(c_det=0.5).eval()
    tok = _TinyTokenizer()
    prompt = [2, 20, 21, 22, 3]
    gen = torch.Generator(device="cpu").manual_seed(123)
    comps, old_lps = train_grpo.generate_rollouts_batch(
        model,
        tok,
        [prompt, prompt],
        max_new_tokens=12,
        max_seq_len=64,
        num_loops=num_loops,
        temperature=0.8,
        top_p=0.95,
        device=torch.device("cpu"),
        generator=gen,
        return_logprobs=True,
    )
    assert any(len(c) > 0 for c in comps)
    for comp, old_lp in zip(comps, old_lps):
        if not comp:
            continue
        new_lp = train_grpo.compute_completion_logprobs(
            model,
            prompt,
            comp,
            num_loops=num_loops,
            logprob_chunk_size=5,
            temperature=0.8,
        )
        assert new_lp.shape == old_lp.shape
        max_diff = (new_lp - old_lp.to(new_lp.device)).abs().max().item()
        assert max_diff < 1e-4, f"r={num_loops} cached-vs-full logp parity broken: {max_diff}"
        # epoch-0 importance ratio is 1.0000 for every token
        ratio = torch.exp(new_lp - old_lp.to(new_lp.device))
        assert (ratio - 1.0).abs().max().item() < 1e-3


def test_p0_1_chunked_logp_matches_full_logits_path_quad():
    """The chunked hidden-projection logp paths must equal the model's own
    quad-inclusive full-logits path (single and batched variants)."""
    model = _tiny_v4_model(c_det=0.5).eval()
    prompt = [2, 20, 21, 22, 3]
    comps = [[4, 30, 31, 5, 7, 33, 3], [4, 31, 5, 3]]
    num_loops = 4
    full_ids = prompt + comps[0]
    x = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        full_logits = model(x, num_loops=num_loops, return_logits=True).logits[0].float() / 0.8
        p_len = len(prompt)
        expected = torch.stack(
            [
                F.log_softmax(full_logits[p_len - 1 + i], dim=-1)[t]
                for i, t in enumerate(comps[0])
            ]
        )
        got_single = train_grpo.compute_completion_logprobs(
            model, prompt, comps[0], num_loops=num_loops, logprob_chunk_size=3, temperature=0.8
        )
        got_batch = train_grpo.compute_completion_logprobs_batch(
            model,
            [prompt, prompt],
            comps,
            num_loops=num_loops,
            logprob_chunk_size=3,
            temperature=0.8,
        )
    torch.testing.assert_close(got_single, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_batch[0], expected, atol=1e-5, rtol=1e-5)
    assert got_batch[1].shape == (len(comps[1]),)


def test_p0_1_dropping_q_mutant_breaks_parity():
    """Proves the parity test exercises the quad term: omitting q_emb must cause a
    large per-token logp discrepancy at quad_c_det=0.5."""
    model = _tiny_v4_model(c_det=0.5).eval()
    prompt = [2, 20, 21, 22, 3]
    comp = [4, 30, 31, 5, 7, 33, 3]
    full_ids = prompt + comp
    x = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)
    p_len = len(prompt)
    with torch.no_grad():
        out = model(x, num_loops=4, return_logits=False, return_final_hidden=True)
        assert out.final_quad_hidden is not None
        h = out.final_hidden[0, p_len - 1 : p_len - 1 + len(comp)]
        q = out.final_quad_hidden[0, p_len - 1 : p_len - 1 + len(comp)]
        logits_with = model._project_logits_from_emb(h, q).float() / 0.8
        logits_without = model._project_logits_from_emb(h, None).float() / 0.8
        y = torch.tensor(comp)
        lp_with = logits_with.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
            logits_with, dim=-1
        )
        lp_without = logits_without.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
            logits_without, dim=-1
        )
        fixed = train_grpo.compute_completion_logprobs(
            model, prompt, comp, num_loops=4, logprob_chunk_size=3, temperature=0.8
        )
    mutant_diff = (lp_with - lp_without).abs().max().item()
    fixed_diff = (fixed - lp_with).abs().max().item()
    # the fixed path reproduces the quad-inclusive logps exactly...
    assert fixed_diff < 1e-5
    # ...while dropping q is off by orders of magnitude more than the 1e-4 parity bound
    assert mutant_diff > 1e-3, f"mutant discrepancy too small to guard the quad term: {mutant_diff}"
    assert mutant_diff > 100 * max(fixed_diff, 1e-12)


def test_p0_1_quad_c_det_and_q_projection_receive_grads_in_grpo_step():
    """A Stage-4 GRPO microbatch step must send non-zero gradient to quad_c_det and
    to the q slice of the fused emb_proj_out_quad weight."""
    model = _tiny_v4_model(c_det=0.5, seed=0)
    model.train()
    tok = _TinyTokenizer()
    prompt = [2, 20, 21, 22, 3]
    gen = torch.Generator(device="cpu").manual_seed(7)
    comps, old_lps = train_grpo.generate_rollouts_batch(
        model,
        tok,
        [prompt, prompt],
        max_new_tokens=10,
        max_seq_len=64,
        num_loops=4,
        temperature=0.8,
        top_p=0.95,
        device=torch.device("cpu"),
        generator=gen,
        return_logprobs=True,
    )
    cached = []
    for i, (comp, lp) in enumerate(zip(comps, old_lps)):
        assert len(comp) > 0
        adv = 1.0 if i == 0 else -1.0
        # small logp offset simulates a stale (epoch > 0) policy
        cached.append((prompt, comp, adv, (lp + 0.05).detach(), None))
    model.zero_grad(set_to_none=True)
    train_grpo.accumulate_grpo_microbatch_grads(
        model,
        cached,
        denom=float(len(cached)),
        rollout_micro_batch=2,
        num_loops=4,
        device=torch.device("cpu"),
        logprob_chunk_size=4,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        loss_norm="const_max_len",
        max_new_tokens=10,
        temperature=0.8,
    )
    assert model.quad_c_det.grad is not None
    assert model.quad_c_det.grad.abs().item() > 0, "quad_c_det received zero GRPO gradient"
    fused_w = model.emb_proj_out_quad.weight
    assert fused_w.grad is not None
    q_grad = fused_w.grad[model.cfg.d_emb :]
    assert q_grad.abs().max().item() > 0, "q projection slice received zero GRPO gradient"


# ---------------------------------------------------------------------------
# P1-2: stale-resume guard
# ---------------------------------------------------------------------------


def _save_tiny_ckpt(path: Path, seed: int, perturb: float = 0.0) -> None:
    torch.manual_seed(seed)
    cfg = _tiny_nonv4_cfg()
    model = LoopedTransformer(cfg)
    if perturb:
        with torch.no_grad():
            for p in model.parameters():
                p.add_(perturb)
    torch.save(
        {"config": cfg.to_dict(), "model_state_dict": model.state_dict(), "step": 0}, path
    )


def _grpo_base_args(out_dir: Path, max_steps: int) -> list[str]:
    return [
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--max-steps", str(max_steps),
        "--prompts-per-step", "1",
        "--group-size", "2",
        "--max-new-tokens", "6",
        "--max-seq-len", "128",
        "--kl-coef", "0.02",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "1",
        "--temperature", "1.0",
    ]


def test_p1_2_resume_conflicting_ckpt_raises_but_same_ckpt_resumes(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt_a = tmp_path / "A.pt"
    ckpt_b = tmp_path / "B.pt"
    _save_tiny_ckpt(ckpt_a, seed=1)
    _save_tiny_ckpt(ckpt_b, seed=2, perturb=0.01)
    out_dir = tmp_path / "grpo"

    # initial run from A (kl_coef > 0 records ref_ckpt_path=A in every checkpoint)
    args = train_grpo.parse_args(["--ckpt", str(ckpt_a)] + _grpo_base_args(out_dir, 1))
    train_grpo.train_grpo(args, tokenizer=tok)
    assert (out_dir / "ckpt_latest.pt").is_file()

    # resume with a CONFLICTING --ckpt must raise a clear ValueError
    with pytest.raises(ValueError, match="conflicts with --resume"):
        bad = train_grpo.parse_args(
            ["--ckpt", str(ckpt_b), "--resume", "auto"] + _grpo_base_args(out_dir, 2)
        )
        train_grpo.train_grpo(bad, tokenizer=tok)

    # re-passing the SAME --ckpt is idempotent and must keep working
    same = train_grpo.parse_args(
        ["--ckpt", str(ckpt_a), "--resume", "auto"] + _grpo_base_args(out_dir, 2)
    )
    res = train_grpo.train_grpo(same, tokenizer=tok)
    assert res["steps"] == 2

    # omitting --ckpt on resume restores the KL ref anchor from checkpoint metadata
    none_ckpt = train_grpo.parse_args(["--resume", "auto"] + _grpo_base_args(out_dir, 3))
    res = train_grpo.train_grpo(none_ckpt, tokenizer=tok)
    assert res["steps"] == 3


# ---------------------------------------------------------------------------
# P1-10: DAPO filter, overlong masking, messages rows, CLI defaults
# ---------------------------------------------------------------------------


def _collect_with_rewards(round_rewards: list[list[list[float]]], **kwargs):
    """Drive collect_dynamic_rollout_groups with scripted per-round group rewards."""
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=7)
    call_idx = {"round": 0}
    cursor: dict[int, list[float]] = {}

    def gen_fn(prompts):
        r_idx = call_idx["round"]
        call_idx["round"] += 1
        p_ids = [[2, 20, 21, 3] for _ in prompts]
        comps = []
        for s_i, pr in enumerate(prompts):
            cursor[id(pr)] = list(round_rewards[r_idx][s_i])
            comps.append([[4, 30, 5, 3] for _ in range(len(round_rewards[r_idx][s_i]))])
        return p_ids, comps

    def score_fn(pr, comp_ids):
        r = cursor[id(pr)].pop(0)
        return _make_rb(r, correct=(r >= 1.0))

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=len(round_rewards[0]),
        max_resample_attempts=kwargs.pop("max_resample_attempts", 0),
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        **kwargs,
    )
    return res


def test_p1_10_dapo_filter_keeps_shaped_reward_groups():
    """All-wrong groups with shaped-reward spread must train (old code discarded them);
    only true zero-reward-variance groups are filtered."""
    # slot 0: all wrong but shaped spread -> ACCEPTED now (was discarded pre-fix)
    # slot 1: identical rewards -> zero variance -> discarded
    res = _collect_with_rewards(
        [[[0.15, 0.0, 0.15, -0.6], [0.15, 0.15, 0.15, 0.15]]]
    )
    assert len(res["effective_groups"]) == 1
    assert res["zero_var_skipped"] == 1
    assert res["n_correct"] == 0  # accepted group is all-wrong
    # unfiltered accuracy covers ALL generated rollouts (accepted + discarded)
    assert res["n_generated"] == 8
    assert res["n_generated_correct"] == 0


def test_p1_10_zero_variance_still_filtered_and_resampled():
    res = _collect_with_rewards(
        [
            [[0.0, 0.0, 0.0, 0.0], [1.15, 0.15, 0.15, 0.15]],
            [[0.15, 0.0, 0.15, -0.6]],
        ],
        max_resample_attempts=4,
    )
    assert len(res["effective_groups"]) == 2
    assert res["zero_var_skipped"] == 1
    assert res["n_generated"] == 12  # 8 + 4 rollouts over two rounds


def test_is_overlong_rollout_unit():
    rb_ok = _make_rb(0.15)
    rb_unclosed = _make_rb(-0.6, unclosed=True)
    stop = {3}
    # unclosed think block is always overlong
    assert train_grpo.is_overlong_rollout([4, 5], rb_unclosed, max_new_tokens=6, stop_ids=stop)
    # hit the cap without a stop token -> truncated
    assert train_grpo.is_overlong_rollout([4, 30, 5, 7, 31, 32], rb_ok, max_new_tokens=6, stop_ids=stop)
    # hit the cap but finished with a stop token -> clean
    assert not train_grpo.is_overlong_rollout([4, 30, 5, 7, 31, 3], rb_ok, max_new_tokens=6, stop_ids=stop)
    # below the cap -> clean
    assert not train_grpo.is_overlong_rollout([4, 30, 3], rb_ok, max_new_tokens=6, stop_ids=stop)
    # no cap configured -> only unclosed counts
    assert not train_grpo.is_overlong_rollout([4] * 99, rb_ok, max_new_tokens=None, stop_ids=stop)


def test_p1_10_overlong_masking_excludes_from_group_stats():
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=11)

    def gen_fn(prompts):
        p_ids = [[2, 20, 3] for _ in prompts]
        # rollout 0: clean short; rollout 1: hit cap w/o stop; rollout 2: unclosed; rollout 3: clean
        comps = [[[4, 30, 3], [4, 30, 5, 7, 31, 32], [4, 30, 5, 7, 31, 32], [4, 31, 3]] for _ in prompts]
        return p_ids, comps

    def score_fn(pr, comp_ids):
        if comp_ids == [4, 30, 3]:
            return _make_rb(1.15, correct=True)
        if comp_ids == [4, 31, 3]:
            return _make_rb(0.15, correct=False)
        return _make_rb(-0.6, unclosed=True)

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=1,
        max_resample_attempts=0,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        mask_overlong=True,
        max_new_tokens=6,
        stop_ids={3},
    )
    # both cap-hitting rollouts are unclosed here; the two clean ones are kept
    assert res["overlong_excluded_rollouts"] == 2
    assert len(res["effective_groups"]) == 1
    _, _, kept_comps, kept_rbs, kept_rewards = res["effective_groups"][0]
    assert kept_comps == [[4, 30, 3], [4, 31, 3]]
    assert kept_rewards == [1.15, 0.15]
    assert res["n_correct"] == 1  # stats recomputed over included rollouts only
    assert res["n_generated"] == 4  # unfiltered count still covers all four


def test_p1_10_overlong_all_excluded_edge_case():
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=13)

    def gen_fn(prompts):
        return [[2, 20, 3] for _ in prompts], [[[4, 30, 5, 7, 31, 32]] * 4 for _ in prompts]

    def score_fn(pr, comp_ids):
        return _make_rb(-0.6, unclosed=True)

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=1,
        max_resample_attempts=2,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        mask_overlong=True,
        max_new_tokens=6,
        stop_ids={3},
    )
    # every rollout excluded -> group discarded cleanly, no crash, no NaN stats
    assert len(res["effective_groups"]) == 0
    assert res["overlong_excluded_groups"] == 3  # 1 initial + 2 resamples
    assert res["overlong_excluded_rollouts"] == 12
    assert res["all_rewards"] == []
    assert res["n_generated"] == 12


def test_p1_10_messages_format_prompt_rows(tmp_path: Path):
    jsonl = tmp_path / "prompts.jsonl"
    rows = [
        {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "<think>\\n2+2=4\\n</think>\\n#### 4"},
            ],
            "source": "stage3a_replay",
            # Strict eval_task contract: messages rows must declare an explicit
            # supported eval_task; they are no longer defaulted to "gsm8k".
            "eval_task": "gsm8k",
        },
        {
            # unsupported eval_task "mc" must be DROPPED at load (P1-5)
            "messages": [{"role": "user", "content": "Capital of France?"}],
            "target": "Paris",
            "eval_task": "mc",
            "options": {"A": "Paris", "B": "London", "C": "Berlin"},
        },
        {
            # supported MC-style task keeps options (P1-5)
            "messages": [{"role": "user", "content": "Pick the odd one out."}],
            "target": "(B)",
            "eval_task": "bbh_track3",
            "options": {"A": "cat", "B": "run", "C": "dog"},
        },
        {"messages": [{"role": "user", "content": "no target anywhere"}]},  # skipped
        {"question": "flat row still works?", "target": "42", "eval_task": "gsm8k"},
        # numeric target 0 must be preserved (truthiness bug, P1-5)
        {"question": "zero target?", "target": 0, "eval_task": "gsm8k"},
        # prose assistant turn containing "case20" must NOT be falsely flagged (P0)
        {
            "messages": [
                {"role": "user", "content": "Compute the value."},
                {"role": "assistant", "content": "see case20 and line100 for details\n#### 7"},
            ],
            "source": "prose_replay",
            "eval_task": "gsm8k",
        },
        {
            # Strict eval_task drop: a messages row with a valid target but NO
            # explicit eval_task/task is dropped, never defaulted to "gsm8k".
            "messages": [
                {"role": "user", "content": "undeclared task row?"},
                {"role": "assistant", "content": "#### 9"},
            ],
            "source": "no_task_replay",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(jsonl), seed=3
    )
    # kept: stage3a_replay, bbh_track3, flat, zero, prose_replay (5).
    # dropped: mc (unsupported), no-target, no_task_replay (no explicit eval_task).
    assert len(pool.jsonl_prompts) == 5
    by_family = {p.family: p for p in pool.jsonl_prompts}
    replay = by_family["stage3a_replay"]
    assert replay.prompt.startswith("What is 2+2?")
    assert replay.target == "4"  # normalized from the assistant turn's #### 4
    track = next(p for p in pool.jsonl_prompts if p.eval_task == "bbh_track3")
    assert track.target == "(B)"
    assert track.options == {"A": "cat", "B": "run", "C": "dog"}
    assert all(p.eval_task != "mc" for p in pool.jsonl_prompts)
    # Strict contract: every kept row carries an explicit supported eval_task, and
    # the no-eval_task messages row was dropped rather than defaulted to gsm8k.
    assert all(p.eval_task for p in pool.jsonl_prompts)
    assert all(p.family != "no_task_replay" for p in pool.jsonl_prompts)
    assert all("undeclared task row" not in p.prompt for p in pool.jsonl_prompts)
    flat = next(p for p in pool.jsonl_prompts if p.prompt.startswith("flat row still works?"))
    assert flat.target == "42"
    zero = next(p for p in pool.jsonl_prompts if p.prompt.startswith("zero target?"))
    assert zero.target == "0"  # numeric 0 preserved, not dropped by truthiness
    prose = by_family["prose_replay"]
    assert prose.target == "7"  # extracted from prose; 'case20'/'line100' not flagged


def test_p1_10_cli_defaults_microbatch_and_mask_overlong():
    args = train_grpo.parse_args([])
    assert args.rollout_micro_batch == 4  # bumped from 1 for throughput
    assert args.mask_overlong is True
    args = train_grpo.parse_args(["--rollout-micro-batch", "2", "--no-mask-overlong"])
    assert args.rollout_micro_batch == 2  # explicit override preserved
    assert args.mask_overlong is False


# ---------------------------------------------------------------------------
# P1-3a: v4 aux-exit pre-coda gate + r_min_sup floor
# ---------------------------------------------------------------------------


def _amplify_pre_coda_gate(model: LoopedTransformer) -> None:
    """Open the engram_pre_coda gate wide so skipping it is loudly visible."""
    with torch.no_grad():
        model.engram_pre_coda.gate_proj.bias.fill_(4.0)
        model.engram_pre_coda.out_proj.weight.mul_(20.0)


def test_p1_3a_v4_tensor_aux_matches_int_aux_pre_coda_gate():
    """The tensor-aux exit must supervise the same gated function as the main exit
    path (int aux_exit): identical aux CE at every valid exit r."""
    torch.manual_seed(0)
    model = LoopedTransformer(_tiny_v4_cfg())
    assert model.engram_pre_coda is not None  # v4 only
    assert model.cfg.r_min_sup == 1
    model.train()
    model.engram_table.dropout.p = 0.0
    _amplify_pre_coda_gate(model)
    x = torch.randint(0, 256, (2, 10))
    y = torch.randint(0, 256, (2, 10))
    R = 4
    for k in (1, 2):
        o_int = model(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=k)
        o_ten = model(
            x,
            targets=y,
            num_loops=R,
            deep_supervision="stochastic",
            aux_exit=torch.tensor(k, dtype=torch.long),
        )
        # exit_losses[0] is the unweighted aux CE in both paths
        assert len(o_int.exit_losses) == 2 and len(o_ten.exit_losses) == 2
        aux_diff = abs(o_int.exit_losses[0].item() - o_ten.exit_losses[0].item())
        assert aux_diff < 1e-6, f"aux exit r={k} pre-coda gate parity broken: {aux_diff}"
        assert abs(o_int.loss.item() - o_ten.loss.item()) < 1e-5
    # the gate actually matters: aux CE differs across r (per-r loop_idx gamma decay)
    o1 = model(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=1)
    o2 = model(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=2)
    assert abs(o1.exit_losses[0].item() - o2.exit_losses[0].item()) > 1e-4


def test_p1_3a_r_min_sup_floor_on_aux_exits():
    """v4 (r_min_sup=1): aux_exit=0 must contribute zero loss in both int and tensor
    paths. Non-v4 (r_min_sup=0): exit 0 stays supervised and paths stay consistent."""
    torch.manual_seed(0)
    v4 = LoopedTransformer(_tiny_v4_cfg())
    v4.train()
    v4.engram_table.dropout.p = 0.0
    x = torch.randint(0, 256, (2, 10))
    y = torch.randint(0, 256, (2, 10))
    R = 4
    o_none = v4(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=-1)
    o_int0 = v4(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=0)
    o_ten0 = v4(
        x, targets=y, num_loops=R, deep_supervision="stochastic",
        aux_exit=torch.tensor(0, dtype=torch.long),
    )
    assert abs(o_int0.loss.item() - o_none.loss.item()) < 1e-6, "int aux exit 0 supervised below r_min_sup"
    assert abs(o_ten0.loss.item() - o_none.loss.item()) < 1e-6, "tensor aux exit 0 supervised below r_min_sup"
    # a valid aux exit (r=2 >= r_min_sup) still contributes
    o_int2 = v4(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=2)
    assert abs(o_int2.loss.item() - o_none.loss.item()) > 1e-3

    # non-v4 backward compatibility: r_min_sup=0 keeps exit 0 supervised, paths agree
    torch.manual_seed(0)
    nonv4 = LoopedTransformer(_tiny_nonv4_cfg(default_num_loops=4, max_loops=8))
    assert nonv4.cfg.r_min_sup == 0
    assert getattr(nonv4, "engram_pre_coda", None) is None
    nonv4.train()
    nonv4.engram_table.dropout.p = 0.0
    n_none = nonv4(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=-1)
    n_int0 = nonv4(x, targets=y, num_loops=R, deep_supervision="stochastic", aux_exit=0)
    n_ten0 = nonv4(
        x, targets=y, num_loops=R, deep_supervision="stochastic",
        aux_exit=torch.tensor(0, dtype=torch.long),
    )
    assert abs(n_int0.loss.item() - n_ten0.loss.item()) < 1e-5
    assert abs(n_int0.loss.item() - n_none.loss.item()) > 1e-3, "non-v4 exit 0 must stay supervised"


# ---------------------------------------------------------------------------
# P1-1 / P1-4 / P1-12: shell script handoff, KL coef, eval loops
# ---------------------------------------------------------------------------


def _run_shell_dry_run(work_root: Path, extra_env: dict[str, str] | None = None) -> str:
    env = {"WORK_ROOT": str(work_root), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    import os

    full_env = dict(os.environ)
    full_env.update(env)
    if extra_env:
        full_env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(SHELL_SCRIPT), "--dry-run", "--skip-stage2", "--skip-stage3"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=full_env,
        timeout=120,
    )
    return proc.stdout + proc.stderr


def _grpo_cmd_line(output: str) -> str:
    for line in output.splitlines():
        if line.startswith("+") and "train_grpo.py" in line:
            return line
    raise AssertionError(f"no train_grpo.py command in output:\n{output[-2000:]}")


def test_p1_1_shell_script_syntax_and_handoff_precedence(tmp_path: Path):
    syntax = subprocess.run(
        ["bash", "-n", str(SHELL_SCRIPT)], capture_output=True, text=True, timeout=60
    )
    assert syntax.returncode == 0, syntax.stderr

    work = tmp_path / "v4post"
    stage3 = work / "stage3"
    (stage3 / "stage3b").mkdir(parents=True)
    (stage3 / "stage3b" / "ckpt_final.pt").touch()

    # only stage3b exists -> stage3b final
    out = _run_shell_dry_run(work)
    cmd = _grpo_cmd_line(out)
    assert f"--ckpt {stage3}/stage3b/ckpt_final.pt" in cmd
    assert "--kl-coef 0.01" in cmd  # P1-12: real KL anchor by default

    # WiSE-FT promoted ckpt_best.pt outranks stage3b
    (stage3 / "ckpt_best.pt").touch()
    out = _run_shell_dry_run(work)
    assert f"--ckpt {stage3}/ckpt_best.pt" in _grpo_cmd_line(out)

    # stage3c RFT final outranks everything
    (stage3 / "stage3c_rft").mkdir()
    (stage3 / "stage3c_rft" / "ckpt_final.pt").touch()
    out = _run_shell_dry_run(work)
    assert f"--ckpt {stage3}/stage3c_rft/ckpt_final.pt" in _grpo_cmd_line(out)

    # explicit env override wins over the precedence list
    custom = work / "custom.pt"
    custom.touch()
    out = _run_shell_dry_run(work, {"STAGE3_FINAL_CKPT": str(custom), "GRPO_KL_COEF": "0.02"})
    cmd = _grpo_cmd_line(out)
    assert f"--ckpt {custom}" in cmd
    assert "--kl-coef 0.02" in cmd


def test_p1_3_shell_crash_resume_always_passes_ckpt(tmp_path: Path):
    work = tmp_path / "v4post"
    (work / "stage3" / "stage3b").mkdir(parents=True)
    (work / "stage3" / "stage3b" / "ckpt_final.pt").touch()
    grpo_dir = work / "stage4_grpo"
    grpo_dir.mkdir()
    (grpo_dir / "ckpt_latest.pt").touch()
    out = _run_shell_dry_run(work)
    cmd = _grpo_cmd_line(out)
    # P1-3: --ckpt is ALWAYS passed, even on crash-resume; the train_grpo stale-resume
    # guard validates it against the checkpoint's recorded source_ckpt_path.
    assert f"--ckpt {work}/stage3/stage3b/ckpt_final.pt" in cmd
    assert "--resume auto" in cmd
    assert "crash-resume" in out


def test_p1_3_shell_resume_glob_ignores_backup_ckpts(tmp_path: Path):
    work = tmp_path / "v4post"
    (work / "stage3" / "stage3b").mkdir(parents=True)
    (work / "stage3" / "stage3b" / "ckpt_final.pt").touch()
    grpo_dir = work / "stage4_grpo"
    grpo_dir.mkdir()
    # backup-style checkpoint must NOT count as a resume (numeric glob only)
    (grpo_dir / "ckpt_step_bak.pt").touch()
    out = _run_shell_dry_run(work)
    assert "crash-resume" not in out
    cmd = _grpo_cmd_line(out)
    assert f"--ckpt {work}/stage3/stage3b/ckpt_final.pt" in cmd
    # P2 (round 2): a numeric-prefix backup like ckpt_step_100bak.pt matched the old
    # bash glob ckpt_step_[0-9]*.pt; the regex ^ckpt_step_[0-9]+\.pt$ must reject it.
    (grpo_dir / "ckpt_step_bak.pt").unlink()
    (grpo_dir / "ckpt_step_100bak.pt").touch()
    out = _run_shell_dry_run(work)
    assert "crash-resume" not in out
    # numeric step checkpoint DOES count as a resume
    (grpo_dir / "ckpt_step_100bak.pt").unlink()
    (grpo_dir / "ckpt_step_5.pt").touch()
    out = _run_shell_dry_run(work)
    assert "crash-resume" in out


def test_p1_4_eval_loops_cover_r4_r6_r8():
    text = SHELL_SCRIPT.read_text(encoding="utf-8")
    assert 'EVAL_LOOPS="${EVAL_LOOPS:-4 6 8}"' in text
    assert "for r in $EVAL_LOOPS" in text
    # P2-11: both eval scripts receive --num-loops "$r" inside the loop (no spot missed)
    assert text.count('--num-loops "$r"') == 2
    assert "eval_mc.py" in text and "eval_reasoning.py" in text


# ---------------------------------------------------------------------------
# P1-6: decontam fail-closed
# ---------------------------------------------------------------------------


def test_p1_6_fail_closed_filter_raises_on_empty_index():
    # backward compatible default: empty index passes everything (opt-in guard)
    open_filter = ContaminationFilter()
    assert open_filter.is_contaminated("anything at all") is False
    # fail-closed: empty index raises instead of silently disabling the guard
    closed = ContaminationFilter(fail_closed=True)
    with pytest.raises(ValueError, match="num_eval_items == 0"):
        closed.is_contaminated("anything at all")
    # once items are loaded the fail-closed filter works normally
    closed.add_eval_text("what is 2+2?")
    assert closed.is_contaminated("what is 2+2?") is True
    assert closed.is_contaminated("a completely different question about weather") is False


def test_p1_6_train_grpo_refuses_empty_eval_cache_dir(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt = tmp_path / "init.pt"
    _save_tiny_ckpt(ckpt, seed=5)
    empty_cache = tmp_path / "empty_eval_cache"
    empty_cache.mkdir()
    args = train_grpo.parse_args(
        ["--ckpt", str(ckpt), "--eval-cache-dir", str(empty_cache)]
        + _grpo_base_args(tmp_path / "grpo", 1)
    )
    with pytest.raises(ValueError, match="loaded 0 eval prompts"):
        train_grpo.train_grpo(args, tokenizer=tok)


def test_p1_6_fail_closed_filter_with_real_cache_dir(tmp_path: Path):
    cache = tmp_path / "eval_cache"
    cache.mkdir()
    (cache / "gsm8k.json").write_text(
        json.dumps([{"question": "natalia sold clips for 2 dollars each"}]), encoding="utf-8"
    )
    f = ContaminationFilter(fail_closed=True)
    loaded = f.load_eval_cache_dir(cache)
    assert loaded == 1
    assert f.is_contaminated("natalia sold clips for 2 dollars each") is True
    assert f.is_contaminated("unrelated arithmetic word problem") is False


# ---------------------------------------------------------------------------
# P1-11: unified 512 think-token budget
# ---------------------------------------------------------------------------


def test_p1_11_think_budget_defaults_to_512():
    assert psr.SFT_PRESETS["default"]["max_think_tokens"] == 512
    assert psr.SFT_PRESETS["math-100m"]["max_think_tokens"] == 512
    # chat-40m was already below the budget and stays unchanged
    assert psr.SFT_PRESETS["chat-40m"]["max_think_tokens"] == 384
    args = psr.parse_args(["--out", str(Path("/tmp/x.jsonl"))])
    assert args.max_think_tokens == 512
    # CLI override preserved
    args = psr.parse_args(["--out", "/tmp/x.jsonl", "--max-think-tokens", "768"])
    assert args.max_think_tokens == 768
    # row formatter defaults aligned
    for fn in (
        psr.format_gsm8k_row,
        psr.format_metamath_row,
        psr.format_orca_math_row,
        psr.format_svamp_row,
        psr.format_sciq_row,
    ):
        sig = inspect.signature(fn)
        assert sig.parameters["max_think_tokens"].default == 512, fn.__name__


# ---------------------------------------------------------------------------
# P1 reward-DoS guard (sft-rl-20 addendum #44): degenerate numerics never crash
# ---------------------------------------------------------------------------


def test_p1_reward_dos_huge_exponent_never_crashes():
    from eval_reasoning import normalize_number as _raw_normalize_number

    # hazard documentation: the unguarded path really does raise on '#### 1e999999'
    with pytest.raises(ValueError):
        _raw_normalize_number("1e999999")

    # the guard rejects dangerous inputs cleanly and keeps normal ones working
    assert rt.safe_normalize_number("1e999999") is None
    assert rt.safe_normalize_number("1e999999999999") is None
    assert rt.safe_normalize_number("1e-999999") is None
    assert rt.safe_normalize_number("9" * 100) is None
    assert rt.safe_normalize_number("") is None
    assert rt.safe_normalize_number(None) is None
    assert rt.safe_normalize_number("42") == "42"
    assert rt.safe_normalize_number("1,000") == "1000"
    assert rt.safe_normalize_number("3.14") == "3.14"
    assert rt.safe_normalize_number("1e3") == "1000"  # small exponents stay allowed
    assert rt.is_safe_numeric_input("1e999999") is False
    assert rt.is_safe_numeric_input("42") is True

    # analyze_think_format must not raise on a '#### 1e999999' rollout tail
    fmt_ok, unclosed, _ = rt.analyze_think_format(
        "gsm8k", "<think>\n2+2=4\n</think>\n#### 1e999999"
    )
    assert fmt_ok is False and unclosed is False

    # score_grpo_response must not raise either (unknown tasks included)
    rb = rt.score_grpo_response(
        "gsm8k",
        "<think>\n2+2=4\n</think>\n#### 1e999999",
        "4",
        response_token_count=10,
        think_token_count=5,
    )
    assert rb.correct is False and rb.total == 0.0
    rb_unknown = rt.score_grpo_response("mc", "<think>\nx\n</think>\nParis", "Paris")
    assert rb_unknown.correct is False


def test_p1_reward_dos_score_fn_exception_becomes_penalty():
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=17)

    def gen_fn(prompts):
        return [[2, 20, 3] for _ in prompts], [[[4, 30, 3], [4, 31, 3]] for _ in prompts]

    def score_fn(pr, comp_ids):
        if comp_ids == [4, 30, 3]:
            raise ValueError("Exceeds the limit (4300 digits) for integer string conversion")
        return _make_rb(0.15)

    with pytest.warns(RuntimeWarning, match="score_fn raised"):
        res = train_grpo.collect_dynamic_rollout_groups(
            pool,
            n_slots=1,
            max_resample_attempts=0,
            step_frac=0.0,
            generate_fn=gen_fn,
            score_fn=score_fn,
            score_error_penalty=-0.6,
        )
    # the crashed rollout got the safe penalty score and the group still trained
    assert len(res["effective_groups"]) == 1
    _, _, _, _, rewards = res["effective_groups"][0]
    assert rewards == [-0.6, 0.15]
    assert res["n_generated"] == 2
    assert res["n_generated_correct"] == 0


def test_p1_reward_dos_jsonl_target_rejected_cleanly(tmp_path: Path):
    jsonl = tmp_path / "prompts.jsonl"
    rows = [
        {"question": "degenerate target", "target": "1e999999", "eval_task": "gsm8k"},
        {"question": "huge digit target", "target": "9" * 100, "eval_task": "gsm8k"},
        {"question": "normal target", "target": "42", "eval_task": "gsm8k"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(jsonl), seed=3
    )
    assert len(pool.jsonl_prompts) == 1
    assert pool.jsonl_prompts[0].target == "42"


# ---------------------------------------------------------------------------
# P1 length-penalty bypass (sft-rl-20 addendum #44): post-</think> CoT
# ---------------------------------------------------------------------------


def test_p1_length_penalty_post_think_cot_bypass():
    clean = "<think>\n2+2=4\n</think>\n#### 4"
    filler = " ".join(f"w{i}" for i in range(300))  # unique words: no loop detector hit
    bypass = "<think>\n2+2=4\n</think>\n" + filler + "\n#### 4"
    small_tail = "<think>\n2+2=4\n</think>\nso the answer is\n#### 4"
    kw = dict(
        response_token_count=400,
        think_token_count=5,
        soft_think_tokens=5,
        max_think_tokens=100,
        max_length_penalty=0.15,
        format_bonus=0.15,
    )
    rb_clean = rt.score_grpo_response("gsm8k", clean, "4", **kw)
    rb_bypass = rt.score_grpo_response("gsm8k", bypass, "4", **kw)
    rb_small = rt.score_grpo_response("gsm8k", small_tail, "4", **kw)

    # clean and small-tail responses are unaffected
    assert rb_clean.correct and rb_clean.format_reward == 0.15 and rb_clean.length_penalty == 0.0
    assert rb_small.correct and rb_small.format_reward == 0.15 and rb_small.length_penalty == 0.0

    # the bypass loses the format bonus AND eats the length penalty
    assert rb_bypass.correct is True
    assert rb_bypass.format_reward == 0.0
    assert rb_bypass.length_penalty > 0.0
    assert rb_bypass.total < rb_clean.total

    # default cap is 32 words; a 40-word tail already triggers the guard
    tail40 = "<think>\n2+2=4\n</think>\n" + " ".join(f"t{i}" for i in range(40)) + "\n#### 4"
    rb_40 = rt.score_grpo_response("gsm8k", tail40, "4", **kw)
    assert rb_40.format_reward == 0.0
    tail10 = "<think>\n2+2=4\n</think>\n" + " ".join(f"t{i}" for i in range(10)) + "\n#### 4"
    rb_10 = rt.score_grpo_response("gsm8k", tail10, "4", **kw)
    assert rb_10.format_reward == 0.15


# ---------------------------------------------------------------------------
# gate-eval-s3 NO-GO regressions (P0 + P1 + P2 items)
# ---------------------------------------------------------------------------


def test_p0_sci_guard_finditer_power_and_prose():
    # finditer catches every occurrence: the SECOND token is the dangerous one
    assert rt.is_safe_numeric_input("1e1 + 1e999999") is False
    assert rt.has_dangerous_numerics("1e1 + 1e999999") is True
    assert rt.is_safe_numeric_input("1e-500000") is False
    assert rt.has_dangerous_numerics("compute 1e-500000 now") is True
    # preceding-digit requirement: prose words are never falsely flagged
    assert rt.is_safe_numeric_input("case20") is True
    assert rt.is_safe_numeric_input("line100") is True
    assert rt.has_dangerous_numerics("see case20 and line100 for details") is False
    assert rt.safe_normalize_number("case20") is None  # Decimal rejects it, no crash
    # power towers and long digit runs are rejected before sympy/Decimal see them
    assert rt.has_dangerous_numerics("10**50000") is True
    assert rt.has_dangerous_numerics("2^{99999}") is True
    assert rt.has_dangerous_numerics("2^99999") is True
    assert rt.has_dangerous_numerics("9" * 100) is True
    assert rt.has_dangerous_numerics("10**999") is False  # 3-digit exponent is fine
    assert rt.has_dangerous_numerics("#### 42") is False
    # response-level guard inside score_grpo_response (incl. the math500 sympy path)
    rb = rt.score_grpo_response("math500", "<think>\\nx\\n</think>\\n\\boxed{10**50000}", "1")
    assert rb.correct is False and rb.format_ok is False and rb.total == 0.0
    rb2 = rt.score_grpo_response("gsm8k", "<think>\\nx\\n</think>\\n#### 1e1 + 1e999999", "2")
    assert rb2.correct is False and rb2.total == 0.0
    # dangerous TARGET is rejected before is_correct/sympy too
    rb3 = rt.score_grpo_response("math500", "<think>\\nx\\n</think>\\n\\boxed{1}", "10**50000")
    assert rb3.correct is False


def test_p1_2_non_think_bypass_variants():
    kw = dict(
        response_token_count=400,
        think_token_count=5,
        soft_think_tokens=5,
        max_think_tokens=100,
        max_length_penalty=0.15,
        format_bonus=0.15,
        max_partial_credit=0.15,
        prompt="Maya had 15 apples. She bought 8 more. How many now?",
        tier=2,
    )
    filler = " ".join(f"w{i}" for i in range(100))
    # double </think>: CoT hidden between the tags
    double_close = "<think>\n2+2=4\n</think>\n" + filler + "\n</think>\n#### 4"
    rb = rt.score_grpo_response("gsm8k", double_close, "4", **kw)
    assert rb.format_ok is False and rb.format_reward == 0.0
    # pre-<think> CoT
    pre = filler + "\n<think>\n2+2=4\n</think>\n#### 4"
    rb = rt.score_grpo_response("gsm8k", pre, "4", **kw)
    assert rb.format_ok is False and rb.format_reward == 0.0
    # no <think> at all: full text counts, length penalty applies to correct answers
    no_think = filler + "\n#### 4"
    rb = rt.score_grpo_response("gsm8k", no_think, "4", **kw)
    assert rb.correct is True
    assert rb.format_ok is False
    assert rb.length_penalty > 0.0
    # partial credit is gated on the effective format flag
    wrong_double = "<think>\n15+8=23\n</think>\n" + filler + "\n</think>\n#### 19"
    rb = rt.score_grpo_response("gsm8k", wrong_double, "18", **kw)
    assert rb.correct is False and rb.partial_credit == 0.0 and rb.format_ok is False
    # valid single-block response with a short answer line is unaffected
    clean = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\n#### 18"
    rb = rt.score_grpo_response("gsm8k", clean, "18", **kw)
    assert rb.correct is True and rb.format_ok is True and rb.format_reward == 0.15


def test_p1_4_resume_empty_source_raises_and_source_ckpt_saved(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt_a = tmp_path / "A.pt"
    _save_tiny_ckpt(ckpt_a, seed=1)
    out_dir = tmp_path / "grpo"
    out_dir.mkdir()
    # hand-crafted resume payload with NO recorded source (pre-guard checkpoint style)
    torch.save({"step": 3, "config": {}}, out_dir / "ckpt_latest.pt")
    args = train_grpo.parse_args(
        ["--ckpt", str(ckpt_a), "--resume", "auto"] + _grpo_base_args(out_dir, 4)
    )
    with pytest.raises(ValueError, match="records no source"):
        train_grpo.train_grpo(args, tokenizer=tok)
    # omitting --ckpt does not trigger the guard (metadata restores the anchor)
    # (fails later on the empty config, which proves the guard itself passed)
    args2 = train_grpo.parse_args(["--resume", "auto"] + _grpo_base_args(out_dir, 4))
    with pytest.raises(Exception) as excinfo:
        train_grpo.train_grpo(args2, tokenizer=tok)
    assert "records no source" not in str(excinfo.value)


def test_p1_4_source_ckpt_path_saved_in_checkpoints(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt_a = tmp_path / "A.pt"
    _save_tiny_ckpt(ckpt_a, seed=1)
    out_dir = tmp_path / "grpo"
    args = train_grpo.parse_args(["--ckpt", str(ckpt_a)] + _grpo_base_args(out_dir, 1))
    train_grpo.train_grpo(args, tokenizer=tok)
    saved = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved.get("source_ckpt_path") == str(ckpt_a)
    assert saved.get("ref_ckpt_path") == str(ckpt_a)


def test_p1_6_prepare_sft_fail_closed_decontam(tmp_path: Path):
    tok = _TinyTokenizer()
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    out_jsonl = tmp_path / "out.jsonl"
    # active decontam with an empty index must abort (fail closed)
    with pytest.raises(ValueError, match="loaded 0 eval prompts"):
        psr.build_sft_reasoning_dataset(
            out_path=out_jsonl,
            total_examples=4,
            eval_cache_dir=str(empty_cache),
            offline_synth_only=True,
            tokenizer=tok,
        )
    # explicit opt-out keeps working
    stats = psr.build_sft_reasoning_dataset(
        out_path=out_jsonl,
        total_examples=4,
        eval_cache_dir=str(empty_cache),
        disable_contamination_filter=True,
        offline_synth_only=True,
        tokenizer=tok,
    )
    assert stats["total_examples"] == 4
    # corrupted JSON in the cache dir raises loudly when fail_closed
    bad_cache = tmp_path / "bad_cache"
    bad_cache.mkdir()
    (bad_cache / "gsm8k.json").write_text("{not valid json", encoding="utf-8")
    cf_closed = rt.ContaminationFilter(fail_closed=True)
    with pytest.raises(ValueError, match="Corrupted eval cache file"):
        cf_closed.load_eval_cache_dir(bad_cache)
    cf_open = rt.ContaminationFilter()
    assert cf_open.load_eval_cache_dir(bad_cache) == 0  # legacy: silently skipped


def test_p1_7_plain_transformer_exports_final_quad_hidden():
    from config import ModelConfig
    from model import PlainTransformer

    torch.manual_seed(0)
    cfg = ModelConfig(
        variant="plain_50m",
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_layers=2,
        max_seq_len=64,
        is_looped=False,
        use_quad_rbf_head=True,
        use_fused_ops=False,
    )
    model = PlainTransformer(cfg)
    assert model.use_quad_rbf_head and model.quad_c_det is not None
    with torch.no_grad():
        model.quad_c_det.fill_(0.5)
    model.eval()
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        out = model(x, return_logits=False, return_final_hidden=True)
        assert out.final_hidden is not None
        assert out.final_quad_hidden is not None
        assert out.final_quad_hidden.shape == out.final_hidden.shape
        # non-quad plain models still export None
        # and the exported pair reproduces the full-logits path exactly
        full = model(x, return_logits=True).logits.float()
        proj = model._project_logits_from_emb(
            out.final_hidden[:, -1, :], out.final_quad_hidden[:, -1, :]
        ).float()
        torch.testing.assert_close(proj, full[:, -1, :], atol=1e-5, rtol=1e-5)
        # train_grpo's chunked logp path works on PlainTransformer quad models too
        prompt = [2, 20, 21, 3]
        comp = [4, 30, 5, 3]
        lp = train_grpo.compute_completion_logprobs(model, prompt, comp, logprob_chunk_size=2)
        full_ids = prompt + comp
        xf = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)
        fl = model(xf, return_logits=True).logits[0].float()
        p_len = len(prompt)
        expected = torch.stack(
            [F.log_softmax(fl[p_len - 1 + i], dim=-1)[t] for i, t in enumerate(comp)]
        )
        torch.testing.assert_close(lp, expected, atol=1e-5, rtol=1e-5)


def test_p2_aux_gate_skipped_below_r_min_sup():
    x = torch.randint(0, 256, (2, 10))
    y = torch.randint(0, 256, (2, 10))

    def count_gate_calls(cfg) -> int:
        torch.manual_seed(0)
        model = LoopedTransformer(cfg)
        model.train()
        model.engram_table.dropout.p = 0.0
        calls = {"n": 0}
        orig = model.engram_pre_coda.forward_residual

        def counting(*a, **k):
            calls["n"] += 1
            return orig(*a, **k)

        model.engram_pre_coda.forward_residual = counting
        # v4, R=4, aux_exit=2: aux-eligible r are {1,2} with r_min_sup=1 (r=0 is the
        # weight-0 placeholder region) plus the main final-exit gate call at r=3.
        model(x, targets=y, num_loops=4, deep_supervision="stochastic", aux_exit=torch.tensor(2))
        return calls["n"]

    # r_min_sup=1: gate runs at r=1,2 (aux) + r=3 (main final exit) = 3 calls;
    # r=0 is skipped entirely (weight-0 region below the floor).
    assert count_gate_calls(_tiny_v4_cfg()) == 3
    # r_min_sup=0: r=0 becomes aux-eligible too -> one extra gate call = 4.
    assert count_gate_calls(_tiny_v4_cfg(r_min_sup=0)) == 4


def test_p2_unclosed_rate_unfiltered_and_discarded_accounting():
    pool = train_grpo.VerifiablePromptPool(families=("arithmetic",), seed=19)

    def gen_fn(prompts):
        # rollout 0: unclosed (excluded by masking); rollouts 1-3: clean, zero variance
        comps = [[[4, 30, 5, 7, 31, 32], [4, 30, 3], [4, 31, 3], [4, 32, 3]] for _ in prompts]
        return [[2, 20, 3] for _ in prompts], comps

    def score_fn(pr, comp_ids):
        if comp_ids == [4, 30, 5, 7, 31, 32]:
            return _make_rb(-0.6, unclosed=True)
        return _make_rb(0.15)

    res = train_grpo.collect_dynamic_rollout_groups(
        pool,
        n_slots=1,
        max_resample_attempts=0,
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        mask_overlong=True,
        max_new_tokens=6,
        stop_ids={3},
    )
    # unclosed counted over ALL generated rollouts even though masking excluded it
    assert res["n_generated"] == 4
    assert res["n_generated_unclosed"] == 1
    assert res["overlong_excluded_rollouts"] == 1
    # zero-variance discard counts every generated rollout of the group (consistent
    # with the all-excluded branch), not only the kept ones
    assert len(res["effective_groups"]) == 0
    assert res["discarded_rollouts"] == 4
    assert res["discarded_groups"] == 1


# ---------------------------------------------------------------------------
# gate-eval-s3 round 2: DoS bypass forms, CoT false positives, messages-row
# target extraction, PlainTransformer exit_quad_hiddens, ref-ckpt fallback
# ---------------------------------------------------------------------------


def test_r2_p0_dos_bypass_forms_all_caught():
    # whitespace / comma / currency disguises: normalize_number strips these before
    # Decimal(s), so the guard must scan the preprocessed form too
    for sneaky in (
        "1 e -100000",
        "1$e-100000",
        "1e-1,000,000",
        "1e1,000,000",
        "1 € e -100000",
        "1£e999999",
    ):
        assert rt.has_dangerous_numerics(sneaky) is True, sneaky
        assert rt.is_safe_numeric_input(sneaky) is False, sneaky
    # parenthesized and nested powers
    for power in ("10**(50000)", "2^(50000)", "9**(9**9)", "9^{9^9}"):
        assert rt.has_dangerous_numerics(power) is True, power
    # factorials with large N (N > 200 or 3+ digits)
    assert rt.has_dangerous_numerics("factorial(1000)") is True
    assert rt.has_dangerous_numerics("factorial(201)") is True
    assert rt.has_dangerous_numerics("500!") is True
    assert rt.has_dangerous_numerics("100!") is True
    # small factorials / year-style powers / plain numbers stay allowed
    assert rt.has_dangerous_numerics("5!") is False
    assert rt.has_dangerous_numerics("factorial(5)") is False
    assert rt.has_dangerous_numerics("2^{2024}") is False
    assert rt.has_dangerous_numerics("2^{2023}") is False
    assert rt.has_dangerous_numerics("10**999") is False
    assert rt.has_dangerous_numerics("#### 42") is False


def test_r2_p0_dos_bypass_never_crashes_scoring():
    bypasses = (
        "1 e -100000",
        "1$e-100000",
        "1e-1,000,000",
        "1e1,000,000",
        "10**(50000)",
        "2^(50000)",
        "9**(9**9)",
        "9^{9^9}",
        "factorial(1000)",
        "500!",
    )
    for b in bypasses:
        rb = rt.score_grpo_response("gsm8k", f"<think>\n2+2=4\n</think>\n#### {b}", "4")
        assert rb.correct is False and rb.total == 0.0, ("gsm8k", b)
        rb = rt.score_grpo_response(
            "math500", f"<think>\n2+2=4\n</think>\n\\boxed{{{b}}}", "4"
        )
        assert rb.correct is False and rb.total == 0.0, ("math500", b)


def test_r2_p1_cot_citations_not_false_flagged():
    # a valid CoT may cite huge-looking constants; only the final answer candidate
    # is guarded, never the <think> prose
    cot = (
        "<think>\n"
        "avogadro 6.022e23, electron charge 1.6e-19, and 2^{2024} all appear here.\n"
        "the result simplifies to one.\n"
        "</think>\n"
        "\\boxed{1}"
    )
    rb = rt.score_grpo_response("math500", cot, "1")
    assert rb.correct is True and rb.format_ok is True
    # wrong but clean final answer: incorrect, yet format is NOT nuked by the CoT
    rb_wrong = rt.score_grpo_response("math500", cot, "2")
    assert rb_wrong.correct is False and rb_wrong.format_ok is True
    # mmlu_pro never reaches numeric/sympy evaluation at all
    rb_mc = rt.score_grpo_response(
        "mmlu_pro",
        "<think>\nsee 6.022e23 and 2^{2024} and case20\n</think>\n(C)",
        "C",
        options={"A": "a", "B": "b", "C": "c"},
    )
    assert rb_mc.correct is True and rb_mc.format_ok is True
    # math500 exact raw match with a power-style gold needs no sympy at all
    rb_exact = rt.score_grpo_response(
        "math500", "<think>\nderive it step by step\n</think>\n\\boxed{2^{2023}}", "2^{2023}"
    )
    assert rb_exact.correct is True
    # ...while a DIFFERENT dangerous candidate is still rejected
    rb_bad = rt.score_grpo_response(
        "math500", "<think>\nderive it step by step\n</think>\n\\boxed{2^{99999}}", "2^{2023}"
    )
    assert rb_bad.correct is False


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_r2_p1_messages_rows_store_clean_targets(tmp_path: Path):
    rows = [
        {
            "eval_task": "math500",
            "messages": [
                {"role": "user", "content": "Compute 2^10."},
                {
                    "role": "assistant",
                    "content": "<think>\n2^10 = 1024, cites 6.022e23\n</think>\n\\boxed{1024}",
                },
            ],
        },
        {
            "eval_task": "bbh_bool",
            "messages": [
                {"role": "user", "content": "Is 3 > 2?"},
                {"role": "assistant", "content": "<think>\n3 is greater than 2\n</think>\nTrue"},
            ],
        },
    ]
    path = tmp_path / "prompts.jsonl"
    _write_jsonl(path, rows)
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(path), jsonl_prob=1.0)
    assert len(pool.jsonl_prompts) == 2
    by_task = {p.eval_task: p for p in pool.jsonl_prompts}
    # clean task-specific targets, never raw <think> prose
    assert by_task["math500"].target == "1024"
    assert "<think>" not in by_task["math500"].target
    assert by_task["bbh_bool"].target == "True"
    # end-to-end: matching model responses score correct through score_grpo_response
    rb = rt.score_grpo_response(
        "math500",
        "<think>\n2^10 = 1024\n</think>\n\\boxed{1024}",
        by_task["math500"].target,
    )
    assert rb.correct is True
    rb = rt.score_grpo_response(
        "bbh_bool", "<think>\n3 > 2\n</think>\nTrue", by_task["bbh_bool"].target
    )
    assert rb.correct is True


def test_r2_p1_messages_degenerate_prose_rows_dropped(tmp_path: Path):
    rows = [
        # `#### 1e999999` must be dropped BEFORE extract_numeric_answer splits it
        # into the harmless-looking target '999999'
        {
            "eval_task": "gsm8k",
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "<think>\nadding\n</think>\n#### 1e999999"},
            ],
        },
        {
            "eval_task": "math500",
            "messages": [
                {"role": "user", "content": "Compute something."},
                {"role": "assistant", "content": "<think>\nx\n</think>\n\\boxed{10**(50000)}"},
            ],
        },
        # clean control row survives
        {
            "eval_task": "gsm8k",
            "messages": [
                {"role": "user", "content": "What is 6*7?"},
                {"role": "assistant", "content": "<think>\nmultiply\n</think>\n#### 42"},
            ],
        },
    ]
    path = tmp_path / "prompts.jsonl"
    _write_jsonl(path, rows)
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(path), jsonl_prob=1.0)
    assert len(pool.jsonl_prompts) == 1
    assert pool.jsonl_prompts[0].target == "42"
    assert all(p.target != "999999" for p in pool.jsonl_prompts)


def test_r2_p2_plain_transformer_exit_quad_hiddens():
    from config import ModelConfig
    from model import PlainTransformer

    def make_cfg(use_quad: bool) -> ModelConfig:
        return ModelConfig(
            variant="plain_50m",
            vocab_size=256,
            d_emb=32,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_layers=2,
            max_seq_len=64,
            is_looped=False,
            use_quad_rbf_head=use_quad,
            use_fused_ops=False,
        )

    torch.manual_seed(0)
    model = PlainTransformer(make_cfg(True))
    with torch.no_grad():
        model.quad_c_det.fill_(0.5)
    model.eval()
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        out = model(x, return_logits=False, return_exit_hiddens=True, return_final_hidden=True)
        assert out.exit_hiddens is not None and len(out.exit_hiddens) == 1
        assert out.exit_quad_hiddens is not None and len(out.exit_quad_hiddens) == 1
        torch.testing.assert_close(out.exit_quad_hiddens[0], out.final_quad_hidden)
        # the exported exit pair reproduces the full quad-inclusive logits path
        full = model(x, return_logits=True).logits.float()
        proj = model._project_logits_from_emb(
            out.exit_hiddens[0][:, -1, :], out.exit_quad_hiddens[0][:, -1, :]
        ).float()
        torch.testing.assert_close(proj, full[:, -1, :], atol=1e-5, rtol=1e-5)
        # not requested -> None
        out2 = model(x, return_logits=False)
        assert out2.exit_quad_hiddens is None
        # non-quad plain model exports None even when requested
        model2 = PlainTransformer(make_cfg(False))
        model2.eval()
        out3 = model2(x, return_logits=False, return_exit_hiddens=True)
        assert out3.exit_hiddens is not None
        assert out3.exit_quad_hiddens is None


def test_r2_p2_ref_ckpt_falls_back_to_source_ckpt(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt_a = tmp_path / "A.pt"
    _save_tiny_ckpt(ckpt_a, seed=1)
    out_dir = tmp_path / "grpo"
    args = train_grpo.parse_args(["--ckpt", str(ckpt_a)] + _grpo_base_args(out_dir, 1))
    train_grpo.train_grpo(args, tokenizer=tok)

    # simulate a checkpoint that records source_ckpt_path but an EMPTY ref_ckpt_path
    payload = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert payload.get("source_ckpt_path") == str(ckpt_a)
    payload["ref_ckpt_path"] = ""
    torch.save(payload, out_dir / "ckpt_latest.pt")

    # resume with kl_coef > 0 and no --ckpt: the ref anchor must fall back to
    # source_ckpt_path instead of raising "Cannot resume GRPO with kl_coef > 0"
    args2 = train_grpo.parse_args(["--resume", "auto"] + _grpo_base_args(out_dir, 2))
    res = train_grpo.train_grpo(args2, tokenizer=tok)
    assert res["steps"] == 2
    saved = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved.get("ref_ckpt_path") == str(ckpt_a)


def test_r2_p2_legacy_checkpoint_guidance_consistent(tmp_path: Path):
    tok = _TinyTokenizer()
    ckpt_a = tmp_path / "A.pt"
    _save_tiny_ckpt(ckpt_a, seed=1)
    out_dir = tmp_path / "grpo"
    args = train_grpo.parse_args(["--ckpt", str(ckpt_a)] + _grpo_base_args(out_dir, 1))
    train_grpo.train_grpo(args, tokenizer=tok)

    # strip BOTH source and ref keys -> legacy checkpoint
    payload = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    payload.pop("source_ckpt_path", None)
    payload.pop("ref_ckpt_path", None)
    torch.save(payload, out_dir / "ckpt_latest.pt")

    # (a) --resume + --ckpt on a legacy checkpoint: clear ValueError whose guidance
    # matches the kl_coef>0 error below (FRESH --out-dir, or resume w/o --ckpt at kl 0)
    with pytest.raises(ValueError, match="records no source") as exc:
        bad = train_grpo.parse_args(
            ["--ckpt", str(ckpt_a), "--resume", "auto"] + _grpo_base_args(out_dir, 2)
        )
        train_grpo.train_grpo(bad, tokenizer=tok)
    msg = str(exc.value)
    assert "FRESH --out-dir" in msg and "--kl-coef 0" in msg

    # (b) --resume without --ckpt but kl_coef > 0 on the same legacy checkpoint:
    # the error guidance must not tell the user to pass --ckpt with --resume (the
    # stale-resume guard rejects that combination)
    with pytest.raises(ValueError, match="neither 'ref_ckpt_path' nor 'source_ckpt_path'") as exc2:
        bad2 = train_grpo.parse_args(["--resume", "auto"] + _grpo_base_args(out_dir, 2))
        train_grpo.train_grpo(bad2, tokenizer=tok)
    msg2 = str(exc2.value)
    assert "FRESH --out-dir" in msg2
    assert "pass --ckpt <initial_sft_ckpt> or resume" not in msg2


# ---------------------------------------------------------------------------
# gate-eval-s3 round 3 (final P0): balanced boxed extraction, chained powers,
# non-whitelisted sympy function calls
# ---------------------------------------------------------------------------


def test_r3_p0_balanced_boxed_candidate_extraction():
    # nested-brace boxed payloads must be extracted whole; the old flat regex fell
    # back to the trailing prose line 'Done.', hiding the payload from the guard
    cand = rt.raw_answer_candidate("math500", "<think>ok</think>\n\\boxed{9^{9^9}}\nDone.")
    assert cand == "9^{9^9}"
    cand = rt.raw_answer_candidate(
        "math500", "<think>ok</think>\n\\boxed{\\frac{1}{10^{50000}}}\nDone."
    )
    assert cand == "\\frac{1}{10^{50000}}"
    # gsm8k/svamp prefer #### but fall back to the balanced boxed extractor too
    cand = rt.raw_answer_candidate("gsm8k", "<think>ok</think>\n\\boxed{9^{9^9}}\nDone.")
    assert cand == "9^{9^9}"
    # simple boxed content is unchanged
    cand = rt.raw_answer_candidate("math500", "<think>ok</think>\n\\boxed{1}\nDone.")
    assert cand == "1"


def test_r3_p0_chained_powers_and_sympy_funcs_rejected():
    # chained/repeated powers: every exponent is small, but >= 2 operators hang sympy
    assert rt.has_dangerous_numerics("9**9**9") is True
    assert rt.has_dangerous_numerics("(10**999)**999") is True
    assert rt.has_dangerous_numerics("9^{9^9}") is True
    # single powers within magnitude stay allowed
    assert rt.has_dangerous_numerics("10**999") is False
    assert rt.has_dangerous_numerics("2^{2024}") is False
    # non-whitelisted sympy function calls
    for fn in (
        "binomial(200000,100000)",
        "gamma(500000)",
        "fibonacci(5000000)",
        "lucas(10**9)",
        "rf(10**9, 2)",
        "ff(10**9, 2)",
        "subfactorial(10**9)",
        "bell(10**9)",
        "bernoulli(10**9)",
        "catalan(10**9)",
        "harmonic(10**9)",
        "prime(10**9)",
        "factorint(2**104729)",
        "summation(1, (n, 1, 10**9))",
        "product(1, (n, 1, 10**9))",
    ):
        assert rt.has_dangerous_numerics(fn) is True, fn
    # whitelisted math basics stay allowed
    assert rt.has_dangerous_numerics("sqrt(4)") is False
    assert rt.has_dangerous_numerics("sin(x) + cos(x)") is False
    assert rt.has_dangerous_numerics("\\frac{1}{2}") is False
    assert rt.has_dangerous_numerics("\\left( x \\right)") is False
    # factorial keeps its magnitude rule (small N safe, large N rejected)
    assert rt.has_dangerous_numerics("factorial(5)") is False
    assert rt.has_dangerous_numerics("factorial(1000)") is True


def test_r3_p0_boxed_dos_payloads_rejected_fast():
    import time

    cases = [
        "<think>ok</think>\n\\boxed{9^{9^9}}\nDone.",
        "<think>ok</think>\n\\boxed{\\frac{1}{10^{50000}}}\nDone.",
        "<think>ok</think>\n\\boxed{9**9**9}",
        "<think>ok</think>\n\\boxed{(10**999)**999}",
        "<think>ok</think>\n\\boxed{binomial(200000,100000)}",
        "<think>ok</think>\n\\boxed{gamma(500000)}",
        "<think>ok</think>\n\\boxed{fibonacci(5000000)}",
    ]
    # warmup outside the timed region
    rt.score_grpo_response("math500", cases[0], "1")
    for resp in cases:
        start = time.perf_counter()
        rb = rt.score_grpo_response("math500", resp, "1")
        elapsed = time.perf_counter() - start
        assert rb.correct is False, resp
        assert rb.total == 0.0, resp
        assert elapsed < 0.005, (resp, elapsed)
