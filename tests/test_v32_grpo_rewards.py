"""CPU regression tests for v3.2 GRPO / reasoning reward fixes.

Covers:
  1. chat-anchor forward KL (no off-policy k3 / anti-SFT / 21800x spike),
     replay row loading, prompt+completion cap, effective ratio metric
  2. think_mode="none" tag rejection + total-token length basis
  3. strict final-line #### answer format (trailing junk / duplicate markers)
  4. mask_overlong keeps loop/unclosed negative rewards in the gradient
  5. DAPO reward-spread filter + zero-advantage denominator exclusion
  6. VerifiablePromptPool family-weight keys + circular-GT source exclusion
  7. EMACurriculum per-attempt bandit attribution
  8. navigation Options parity, messages suffix handling, math500/mmlu_pro wrappers
  9. return_entropy gating, keep_decay_ckpts opt_step, holdout single-loop eval,
     if_bullets leak regex, consecutive-line loop detector
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import eval_reasoning as er
import reasoning_tasks as rt
import train_grpo
from config import ModelConfig
from model import build_model


class _WordTokenizer:
    def __init__(self, vocab_size: int = 64) -> None:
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
                ids.append(10 + (h % (self.vocab_size - 10)))
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(i)) for i in ids)


def _tiny_cfg(**overrides) -> ModelConfig:
    base = dict(
        variant="looped_engram_50m",
        vocab_size=64,
        d_emb=8,
        dim=16,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=64,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        exit_weights=(0.3, 0.7),
        use_engram=True,
        engram_d_head=4,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_dropout=0.0,
        engram_conv_kernel=2,
        engram_in_core=True,
        engram_core_layer_idx=0,
        use_fused_ops=False,
        ce_chunk_size=32,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _save_tiny_ckpt(path: Path, cfg: ModelConfig, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = build_model(cfg, load_canon_from_tokenizer=False)
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": 0,
            "tokens_seen": 0,
        },
        path,
    )


def _rb(
    total: float,
    *,
    correct: bool = False,
    format_ok: bool = True,
    loop_detected: bool = False,
    unclosed_think: bool = False,
) -> rt.RewardBreakdown:
    return rt.RewardBreakdown(
        total=total,
        correct=correct,
        correct_reward=1.0 if correct else 0.0,
        format_ok=format_ok,
        format_reward=0.15 if format_ok else 0.0,
        length_penalty=0.0,
        loop_detected=loop_detected,
        unclosed_think=unclosed_think,
        loop_penalty=total if (loop_detected or unclosed_think) else 0.0,
        pred="4" if correct else None,
        think_tokens=0,
        total_tokens=1,
    )


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. chat anchor: forward KL, replay rows, prompt cap, effective ratio
# ---------------------------------------------------------------------------


def test_chat_anchor_forward_kl_matches_reference_and_bounded_gradient():
    pol_logits = torch.tensor(
        [[1.0, 0.5, -0.2], [0.01, 0.0, 0.0]], dtype=torch.float32, requires_grad=True
    )
    ref_logits = torch.tensor(
        [[0.2, 1.1, -0.5], [10.0, 0.0, 0.0]], dtype=torch.float32
    )
    loss = train_grpo.chat_anchor_token_loss(pol_logits, ref_logits, "kl")
    # Exact KL(p_ref || p_pol) per token.
    ref_logp = F.log_softmax(ref_logits, dim=-1)
    pol_logp = F.log_softmax(pol_logits, dim=-1)
    expected = (ref_logp.exp() * (ref_logp - pol_logp)).sum(dim=-1)
    torch.testing.assert_close(loss, expected)
    assert bool((loss >= -1e-6).all())
    # Bounded logit gradient (q - p): no anti-SFT +1 push and no exp(9.99) blow-up.
    grads = torch.autograd.grad(loss.sum(), pol_logits)[0]
    assert bool(torch.isfinite(grads).all())
    assert float(grads.abs().max()) <= 1.0 + 1e-5
    assert float(loss.detach().max()) < 10.0

    # Identical distributions -> exactly zero loss/gradient.
    identical = torch.tensor([[0.3, -1.0, 2.0]], requires_grad=True)
    l0 = train_grpo.chat_anchor_token_loss(identical, identical.detach(), "kl")
    assert float(l0.detach()) == pytest.approx(0.0, abs=1e-7)
    g0 = torch.autograd.grad(l0.sum(), identical)[0]
    assert bool((g0.abs() < 1e-6).all())

    # Legacy 1-D observed-token logprobs: bounded one-sided penalty, no old k3.
    p1 = torch.tensor([-0.1], requires_grad=True)
    r1 = torch.tensor([-10.0])
    l1 = train_grpo.chat_anchor_token_loss(p1, r1, "kl")
    assert float(l1.detach()) == pytest.approx(0.0)
    g1 = torch.autograd.grad(l1.sum(), p1)[0]
    assert float(g1) == pytest.approx(0.0)  # was +0.99995 anti-SFT push
    p2 = torch.tensor([-10.0], requires_grad=True)
    r2 = torch.tensor([-0.01])  # ref - pol = 9.99
    l2 = train_grpo.chat_anchor_token_loss(p2, r2, "kl")
    assert float(l2.detach()) < 11.0  # old k3 was 21796.30
    g2 = torch.autograd.grad(l2.sum(), p2)[0]
    assert float(g2) == pytest.approx(-1.0)

    # sft mode is unchanged teacher-forced NLL.
    sft = train_grpo.chat_anchor_token_loss(pol_logits.detach(), None, "sft")
    assert torch.allclose(sft, -pol_logits.detach().float())


def test_chat_anchor_forward_kl_end_to_end_null_sanity_and_finite_grads():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    ref_model = build_model(cfg, load_canon_from_tokenizer=False)
    ref_model.load_state_dict(model.state_dict())
    model.eval()
    ref_model.eval()
    items = [([2, 10, 11], [12, 13, 14, 3])]
    loss0, kl0 = train_grpo.accumulate_chat_anchor_grads(
        model,
        ref_model,
        items,
        mode="kl",
        weight=0.5,
        num_loops=2,
        device=torch.device("cpu"),
        logprob_chunk_size=4,
        max_new_tokens=8,
    )
    assert loss0 == pytest.approx(0.0, abs=1e-6)
    assert kl0 == pytest.approx(0.0, abs=1e-6)
    grads0 = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads0 and all(bool((g.abs() < 1e-5).all()) for g in grads0)

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p in ref_model.parameters():
            p.add_(0.05)
    loss1, kl1 = train_grpo.accumulate_chat_anchor_grads(
        model,
        ref_model,
        items,
        mode="kl",
        weight=0.5,
        num_loops=2,
        device=torch.device("cpu"),
        logprob_chunk_size=4,
        max_new_tokens=8,
    )
    assert loss1 > 0.0 and kl1 > 0.0
    assert torch.isfinite(torch.tensor(loss1)) and torch.isfinite(torch.tensor(kl1))
    grads1 = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads1 and all(bool(torch.isfinite(g).all()) for g in grads1)


def test_load_chat_anchor_rows_keeps_replay_rows_and_tokenizer_caps(tmp_path: Path):
    path = _jsonl(
        tmp_path / "stage3a.jsonl",
        [
            {"messages": [{"role": "user", "content": "hi"},
                          {"role": "assistant", "content": "hello"}]},
            {"raw_prompt": "Question: pick", "raw_completion": " answer one two",
             "source": "mc_replay", "eval_task": "chat"},
            {"raw_text": "alpha beta gamma delta epsilon", "source": "raw_text_replay"},
        ],
    )
    loaded = train_grpo.load_chat_anchor_rows(path)
    assert len(loaded) == 3
    assert any("raw_text" in r for r in loaded)
    assert any(r.get("prompt") == "Question: pick" for r in loaded)
    tok = _WordTokenizer()
    items = train_grpo.tokenize_chat_anchor_rows(
        loaded, tok, max_prompt_len=8, max_completion_len=4
    )
    assert len(items) == 3
    for p_ids, c_ids in items:
        assert 1 <= len(p_ids) <= 8
        assert 1 <= len(c_ids) <= 4
        assert len(p_ids) + len(c_ids) <= 12


def _fake_gen_factory(n_rollouts_comp_ids: list[list[int]]):
    def fake_gen(model, tokenizer, prompts, **kw):
        g = int(kw.get("group_size", len(n_rollouts_comp_ids)))
        p_ids = [[2, 10] for _ in prompts]
        comps = [[list(n_rollouts_comp_ids[i]) for i in range(g)] for _ in prompts]
        old_lps = [
            [torch.zeros(len(c), dtype=torch.float32) for c in grp] for grp in comps
        ]
        caps = [[len(c) for c in grp] for grp in comps]
        return p_ids, comps, old_lps, caps

    return fake_gen


def _run_tiny_grpo(
    tmp_path: Path,
    monkeypatch,
    *,
    score_map: dict[str, rt.RewardBreakdown],
    comp_ids: list[list[int]],
    extra_args: list[str] | None = None,
    cfg_max_seq_len: int = 64,
    accumulate_recorder: list[dict] | None = None,
):
    cfg = _tiny_cfg(max_seq_len=cfg_max_seq_len)
    ckpt = tmp_path / "init.pt"
    _save_tiny_ckpt(ckpt, cfg)
    tok = _WordTokenizer()
    monkeypatch.setattr(
        train_grpo,
        "generate_grouped_rollouts",
        _fake_gen_factory(comp_ids),
    )

    def fake_score(eval_task, text, target, **kw):
        return score_map[text]

    monkeypatch.setattr(train_grpo, "score_grpo_response", fake_score)

    def fake_accumulate(model, cached, **kw):
        if accumulate_recorder is not None:
            accumulate_recorder.append(dict(kw))
        if bool(kw.get("return_entropy", False)):
            return (0.0, 0.0, 0.0, 0.0)
        return (0.0, 0.0, 0.0)

    monkeypatch.setattr(train_grpo, "accumulate_grpo_microbatch_grads", fake_accumulate)
    out_dir = tmp_path / "grpo"
    argv = [
        "--ckpt", str(ckpt),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--max-steps", "1",
        "--prompts-per-step", "1",
        "--group-size", str(len(comp_ids)),
        "--rollout-batch-size", str(len(comp_ids)),
        "--max-new-tokens", "4",
        "--max-seq-len", str(min(cfg_max_seq_len, 2048)),
        "--min-loops", "2",
        "--max-loops", "2",
        "--engram-lr-mult", "0.0",
        "--max-resample-attempts", "0",
        "--eval-every", "0",
        "--save-every", "0",
        "--log-every", "1",
        "--lr", "1e-4",
        "--no-mask-overlong",
    ]
    if extra_args:
        argv.extend(extra_args)
    args = train_grpo.parse_args(argv)
    train_grpo.train_grpo(args, tokenizer=tok)
    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics_grpo.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "step" in json.loads(line)
    ]
    return metrics, out_dir


def test_chat_anchor_prompt_cap_and_effective_ratio_metric(tmp_path: Path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        train_grpo,
        "load_chat_anchor_rows",
        lambda _p: [{"raw_text": "hello there", "completion": "hello there"}],
    )

    def fake_tokenize(rows, tokenizer, **kw):
        captured.update(kw)
        return [([1, 2], [3, 4])]

    monkeypatch.setattr(train_grpo, "tokenize_chat_anchor_rows", fake_tokenize)
    monkeypatch.setattr(
        train_grpo, "accumulate_chat_anchor_grads", lambda *a, **k: (0.5, 0.25)
    )
    anchor_jsonl = _jsonl(
        tmp_path / "anchor.jsonl",
        [{"raw_text": "hello there", "source": "raw_text_replay"}],
    )
    score_map = {
        "10": _rb(1.1, correct=True),
        "11": _rb(0.25, correct=False),
        "12": _rb(-0.6, correct=False),
    }
    metrics, _ = _run_tiny_grpo(
        tmp_path,
        monkeypatch,
        score_map=score_map,
        comp_ids=[[10], [11], [12]],
        cfg_max_seq_len=2048,
        extra_args=[
            "--chat-anchor-jsonl", str(anchor_jsonl),
            "--chat-anchor-mode", "kl",
            "--chat-anchor-weight", "0.25",
            "--chat-anchor-batch-size", "1",
        ],
    )
    # prompt + completion never exceeds eff_max_seq_len (2048).
    assert captured["max_prompt_len"] + captured["max_completion_len"] <= 2048
    assert captured["max_prompt_len"] == 2048 - captured["max_completion_len"]
    # Effective ratio is weight * mean_completion_len / max_new_tokens (not inverted).
    assert metrics[0]["chat_anchor_effective_ratio"] == pytest.approx(
        0.25 * 2 / 4, abs=1e-4
    )


# ---------------------------------------------------------------------------
# 2. think_mode="none" rejects think tags and uses total token basis
# ---------------------------------------------------------------------------


def test_think_mode_none_rejects_any_think_tag_and_penalizes_total_length():
    for text in (
        "<think>\nreasoning here\n</think>\n#### 42",
        "</think></think>\n#### 42",
        "<think>\nunclosed\n#### 42",
    ):
        fmt_ok, _, _ = rt.analyze_think_format("gsm8k", text, think_mode="none")
        assert fmt_ok is False, text

    plain = " ".join(f"step{i}" for i in range(298)) + "\n#### 42"
    hack = "<think>\n" + " ".join(f"r{i}" for i in range(290)) + "\n</think>\n#### 42"
    kw = dict(
        think_mode="none",
        response_token_count=300,
        soft_think_tokens=192,
        max_think_tokens=1024,
        max_length_penalty=0.15,
    )
    rb_plain = rt.score_grpo_response("gsm8k", plain, "42", think_token_count=0, **kw)
    rb_hack = rt.score_grpo_response("gsm8k", hack, "42", think_token_count=290, **kw)
    # Both use total_basis=300 for length shaping, but the hack loses format bonus.
    assert rb_plain.length_penalty == pytest.approx(rb_hack.length_penalty)
    assert rb_plain.format_ok is True
    assert rb_hack.format_ok is False
    assert rb_hack.total < rb_plain.total

    rb_stray = rt.score_grpo_response(
        "gsm8k",
        "</think></think>\n#### 42",
        "42",
        think_mode="none",
        response_token_count=300,
        soft_think_tokens=192,
        max_think_tokens=1024,
        max_length_penalty=0.15,
    )
    assert rb_stray.format_ok is False
    assert rb_stray.total < rb_plain.total


# ---------------------------------------------------------------------------
# 3. trailing junk / duplicate #### reward hole
# ---------------------------------------------------------------------------


def test_trailing_junk_and_duplicate_hash_fail_format_and_reward():
    assert rt._answer_format_ok("gsm8k", "work\n#### 42") is True
    assert rt._answer_format_ok("gsm8k", "work\n#### 42\nActually 999") is False
    assert rt._answer_format_ok("gsm8k", "work\n#### 42\n#### 42") is False
    assert rt._answer_format_ok("gsm8k", "#### 42 ####") is False

    rb_clean = rt.score_grpo_response("gsm8k", "work\n#### 42", "42", think_mode="none")
    assert rb_clean.correct is True and rb_clean.format_ok is True
    assert rb_clean.total == pytest.approx(1.15)

    for bad in ("work\n#### 42\nActually 999", "work\n#### 42\n#### 42"):
        rb = rt.score_grpo_response("gsm8k", bad, "42", think_mode="none")
        assert rb.format_ok is False
        assert rb.correct is False  # no last-number fallback credit
        assert rb.total == 0.0


# ---------------------------------------------------------------------------
# 4 + 5. mask_overlong keeps loop/unclosed penalties; DAPO reward spread / denom
# ---------------------------------------------------------------------------


def test_is_overlong_rollout_keeps_loop_and_unclosed_when_configured():
    comp_cap = [1] * 6
    rb_loop = _rb(-0.6, loop_detected=True)
    rb_unclosed = _rb(-0.6, unclosed_think=True)
    stop = {3}
    assert train_grpo.is_overlong_rollout(
        comp_cap, rb_loop, max_new_tokens=6, stop_ids=stop, mask_unclosed_think=True
    ) is False
    assert train_grpo.is_overlong_rollout(
        comp_cap, rb_loop, max_new_tokens=6, stop_ids=stop, mask_unclosed_think=False
    ) is False
    # Training path (mask_unclosed_think=False) keeps unclosed penalty too.
    assert train_grpo.is_overlong_rollout(
        comp_cap, rb_unclosed, max_new_tokens=6, stop_ids=stop, mask_unclosed_think=False
    ) is False
    # Legitimate truncated non-loop rollout is still masked.
    assert train_grpo.is_overlong_rollout(
        comp_cap, _rb(0.0), max_new_tokens=6, stop_ids=stop, mask_unclosed_think=False
    ) is True


def test_collect_keeps_truncated_loop_penalty_and_rejects_zero_variance_loop_group():
    class _Pool:
        def sample(self, n, step_frac=None):
            return [
                train_grpo.GRPOPrompt(
                    family="arithmetic", eval_task="gsm8k", prompt="q", target="4", tier=1
                )
                for _ in range(n)
            ]

    # 1 clean correct + 2 truncated looping rollouts (both reward -0.6).
    def gen_mixed(prompts):
        p_ids = [[2, 10, 11] for _ in prompts]
        comps = [[
            [12, 13, 3],       # clean correct
            [20, 21, 22, 23],  # cap-hit loop
            [24, 25, 26, 27],  # cap-hit loop
        ] for _ in prompts]
        return p_ids, comps

    def score_mixed(pr, comp_ids):
        if comp_ids[-1] == 3:
            return _rb(1.1, correct=True)
        return _rb(-0.6, loop_detected=True)

    res = train_grpo.collect_dynamic_rollout_groups(
        _Pool(),
        n_slots=1,
        max_resample_attempts=0,
        generate_fn=gen_mixed,
        score_fn=score_mixed,
        mask_overlong=True,
        mask_unclosed_think=False,
        max_new_tokens=4,
        stop_ids={3},
    )
    assert len(res["effective_groups"]) == 1
    assert res["overlong_excluded_rollouts"] == 0
    kept_rewards = res["effective_groups"][0][4]
    # clean_correct vs loop_correct ([-0.6, -0.6]) has real reward spread.
    assert kept_rewards == pytest.approx([1.1, -0.6, -0.6])

    # Zero-variance looping group: loop_correct and loop_wrong both -0.6 -> rejected.
    def score_loops(pr, comp_ids):
        is_correct = comp_ids[0] == 30
        return rt.RewardBreakdown(
            total=-0.6,
            correct=is_correct,
            correct_reward=0.0,
            format_ok=False,
            format_reward=0.0,
            length_penalty=0.0,
            loop_detected=True,
            unclosed_think=False,
            loop_penalty=-0.6,
            pred="4" if is_correct else None,
            think_tokens=0,
            total_tokens=len(comp_ids),
        )

    def gen_loops(prompts):
        p_ids = [[2, 10, 11] for _ in prompts]
        comps = [[[30, 31, 32, 33], [40, 41, 42, 43]] for _ in prompts]
        return p_ids, comps

    res_loops = train_grpo.collect_dynamic_rollout_groups(
        _Pool(),
        n_slots=1,
        max_resample_attempts=0,
        generate_fn=gen_loops,
        score_fn=score_loops,
        mask_overlong=True,
        mask_unclosed_think=False,
        max_new_tokens=4,
        stop_ids={3},
    )
    assert res_loops["effective_groups"] == []
    assert res_loops["zero_var_skipped"] == 1


def test_zero_advantage_rollout_does_not_dilute_denom(tmp_path: Path, monkeypatch):
    recorder: list[dict] = []
    # rewards [1.1, 0.25, -0.6] -> dr_grpo mean = 0.25, middle advantage is exactly 0.
    score_map = {
        "10": _rb(1.1, correct=True),
        "11": _rb(0.25, correct=False),
        "12": _rb(-0.6, correct=False),
    }
    metrics, _ = _run_tiny_grpo(
        tmp_path,
        monkeypatch,
        score_map=score_map,
        comp_ids=[[10], [11], [12]],
        accumulate_recorder=recorder,
    )
    assert recorder
    assert recorder[0]["denom"] == pytest.approx(2.0)
    assert metrics[0]["active_rollouts"] == 2


# ---------------------------------------------------------------------------
# 6. family weights + circular-GT source exclusion
# ---------------------------------------------------------------------------


def test_pool_preserves_jsonl_family_weights_and_excludes_circular_gt(tmp_path: Path):
    jl = _jsonl(
        tmp_path / "prompts.jsonl",
        [
            {"question": "q1", "target": "1", "eval_task": "gsm8k", "source": "gsm8k"},
            {"question": "q2", "target": "2", "eval_task": "gsm8k",
             "source": "arithmetic_tier1"},
            {"question": "q3", "target": "3", "eval_task": "gsm8k", "source": "metamath"},
            {"question": "q4", "target": "4", "eval_task": "gsm8k", "source": "orca_math"},
            {"question": "q5", "target": "5", "eval_task": "gsm8k",
             "source": "metamath", "gold_verified": True},
        ],
    )
    fw = {
        "arithmetic": 2.0,
        "gsm8k": 1.5,
        "arithmetic_tier1": 3.0,
        "metamath": 0.5,
        "orca_math": 0.0,
    }
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), family_weights=fw, prompt_jsonl=str(jl), seed=1
    )
    assert pool.family_weight_map["gsm8k"] == pytest.approx(1.5)
    assert pool.family_weight_map["arithmetic_tier1"] == pytest.approx(3.0)
    assert pool.family_weight_map["metamath"] == pytest.approx(0.5)
    assert pool.family_weight_map["orca_math"] == pytest.approx(0.0)
    assert pool.family_weight_map["arithmetic"] == pytest.approx(2.0)
    sources = sorted(p.source for p in pool.jsonl_prompts)
    # Unverified metamath/orca_math dropped; explicit gold_verified row kept.
    assert sources == ["arithmetic_tier1", "gsm8k", "metamath"]
    assert [p.target for p in pool.jsonl_prompts if p.source == "metamath"] == ["5"]

    # Explicit exclusion flag and explicit opt-in override.
    pool_ex = train_grpo.VerifiablePromptPool(
        families=("arithmetic",),
        prompt_jsonl=str(jl),
        seed=1,
        exclude_jsonl_sources=("gsm8k",),
    )
    assert all(p.source != "gsm8k" for p in pool_ex.jsonl_prompts)
    pool_all = train_grpo.VerifiablePromptPool(
        families=("arithmetic",),
        prompt_jsonl=str(jl),
        seed=1,
        include_circular_gt_sources=True,
    )
    assert len(pool_all.jsonl_prompts) == 5

    args = train_grpo.parse_args(
        ["--exclude-jsonl-sources", "gsm8k,svamp", "--include-circular-gt-sources"]
    )
    assert args.exclude_jsonl_sources == "gsm8k,svamp"
    assert args.include_circular_gt_sources is True


# ---------------------------------------------------------------------------
# 7. EMACurriculum per-attempt bandit attribution
# ---------------------------------------------------------------------------


def test_ema_bandit_records_attribute_resampled_prompt_to_its_own_family_tier():
    class _ChangingPool:
        def __init__(self) -> None:
            self.call = 0

        def sample(self, n, step_frac=None):
            self.call += 1
            if self.call == 1:
                return [
                    train_grpo.GRPOPrompt(
                        family="family_a", eval_task="gsm8k", prompt="q", target="1", tier=1
                    )
                    for _ in range(n)
                ]
            return [
                train_grpo.GRPOPrompt(
                    family="family_b", eval_task="gsm8k", prompt="q", target="2", tier=3
                )
                for _ in range(n)
            ]

    def gen_fn(prompts):
        p_ids = [[2, 10, 11] for _ in prompts]
        comps = [[[30], [40], [50], [60]] for _ in prompts]
        return p_ids, comps

    def score_fn(pr, comp_ids):
        if pr.family == "family_a":
            return _rb(0.0, correct=False)  # all-wrong -> rejected, resampled
        return _rb(1.15 if comp_ids[0] == 30 else 0.15, correct=comp_ids[0] == 30)

    res = train_grpo.collect_dynamic_rollout_groups(
        _ChangingPool(),
        n_slots=1,
        max_resample_attempts=1,
        generate_fn=gen_fn,
        score_fn=score_fn,
    )
    assert len(res["effective_groups"]) == 1
    recs = {(r["family"], r["tier"]): r for r in res["bandit_records"]}
    assert set(recs) == {("family_a", 1), ("family_b", 3)}
    assert recs[("family_a", 1)]["n_correct"] == 0.0
    assert recs[("family_a", 1)]["n_total"] == 4.0
    assert recs[("family_b", 3)]["n_correct"] == 1.0
    assert recs[("family_b", 3)]["n_total"] == 4.0
    pass_recs = {(f, t): r for f, t, r in res["group_pass_records"]}
    assert pass_recs[("family_a", 1)] == pytest.approx(0.0)
    assert pass_recs[("family_b", 3)] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 8. prompt parity: navigation Options, messages suffix, strip wrappers
# ---------------------------------------------------------------------------


def test_prompt_parity_navigation_options_messages_suffix_and_strip_wrappers():
    rng = random.Random(0)
    for diff in ("easy", "medium", "hard"):
        ex = rt.generate_navigation_example(rng, difficulty=diff)
        assert "\nOptions:\n- Yes\n- No" in ex.prompt
        assert ex.prompt.endswith("Respond with Yes or No on the last line.")
        assert "\nOptions:\n- Yes\n- No" in ex.question

    for task in ("math500", "mmlu_pro", "gsm8k", "bbh_nav"):
        raw = "What is 2 + 2?"
        wrapped = er.format_task_prompt(task, raw)
        assert rt.strip_task_prompt_wrapper(wrapped) == raw

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        jl = _jsonl(
            tmp / "messages.jsonl",
            [
                {
                    "eval_task": "gsm8k",
                    "messages": [
                        {"role": "user", "content": "What is 2 + 2?"},
                        {"role": "assistant", "content": "<think>\n2+2=4\n</think>\n#### 4"},
                    ],
                },
                {
                    "eval_task": "mmlu_pro",
                    "messages": [
                        {"role": "user", "content": "Pick one."},
                        {"role": "assistant", "content": "(A)"},
                    ],
                },
            ],
        )
        pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jl), seed=1)
        assert len(pool.jsonl_prompts) == 2
        gsms = [p for p in pool.jsonl_prompts if p.eval_task == "gsm8k"][0]
        mmlu = [p for p in pool.jsonl_prompts if p.eval_task == "mmlu_pro"][0]
        # Last user message in structured messages carries the task suffix.
        assert "#### <number>" in gsms.messages[-1]["content"]
        assert "Respond with only the correct option letter" in mmlu.messages[-1]["content"]
        # Generation helper preserves/applies the same suffix.
        msgs = train_grpo._apply_task_wrapper_to_messages(
            gsms.messages, gsms.eval_task
        )
        assert "#### <number>" in msgs[-1]["content"]


# ---------------------------------------------------------------------------
# 9. P2 fixes
# ---------------------------------------------------------------------------


def test_return_entropy_passed_only_when_entropy_coef_positive(tmp_path: Path, monkeypatch):
    score_map = {
        "10": _rb(1.1, correct=True),
        "11": _rb(0.25, correct=False),
        "12": _rb(-0.6, correct=False),
    }
    rec0: list[dict] = []
    _run_tiny_grpo(
        tmp_path / "zero",
        monkeypatch,
        score_map=score_map,
        comp_ids=[[10], [11], [12]],
        accumulate_recorder=rec0,
    )
    assert rec0[0]["return_entropy"] is False

    rec1: list[dict] = []
    _run_tiny_grpo(
        tmp_path / "pos",
        monkeypatch,
        score_map=score_map,
        comp_ids=[[10], [11], [12]],
        extra_args=["--entropy-coef", "0.05"],
        accumulate_recorder=rec1,
    )
    assert rec1[0]["return_entropy"] is True


def test_keep_decay_ckpts_uses_opt_step_and_holdout_single_loop():
    # step=1 < decay_start=2, but opt_step=2 (grpo_epochs=2) reached decay start.
    assert train_grpo._should_rotate_step_checkpoints(True, opt_step=2, decay_start_step=2) is False
    assert train_grpo._should_rotate_step_checkpoints(True, opt_step=1, decay_start_step=2) is True
    assert train_grpo._should_rotate_step_checkpoints(False, opt_step=9, decay_start_step=2) is True
    # Holdout/train-slice eval only needs the first R instead of all [4, 6, 8].
    base = {"num_loops": [4, 6, 8], "max_new_tokens": 8}
    reduced = train_grpo._reduce_eval_kwargs_to_single_loop(base)
    assert reduced["num_loops"] == 4
    assert base["num_loops"] == [4, 6, 8]
    assert train_grpo._reduce_eval_kwargs_to_single_loop({"num_loops": 4})["num_loops"] == 4


def test_if_bullets_leak_regex_catches_boxed_and_line_loop_detector():
    spec = {"if_spec": {"n_bullets": 3, "min_words": 1, "max_words": 6}}
    bad = "- red apples\n- green pears\n- blue plums\n\\boxed{1}"
    res = rt.verify_instruction_following("if_bullets", bad, options=spec, target="x")
    assert res["format_ok"] is False
    assert any(name == "no_leak" and not ok for name, ok in res["checks"])

    # 4 scattered "Turn right." lines in a navigation trace are NOT a loop.
    nav_trace = (
        "Turn right.\n"
        "Step 1: Turn right. Now at (0, 0) facing East.\n"
        "Turn right.\n"
        "Step 2: Take 2 steps forward. Position becomes (2, 0).\n"
        "Turn right.\n"
        "Step 3: Take 1 step backward. Position becomes (2, 1).\n"
        "Turn right.\n"
        "Step 4: Take 3 steps left. Position becomes (-1, 1).\n"
    )
    assert rt.detect_repetition_loop(nav_trace) is False
    assert rt.detect_repetition_loop("Turn right.\n" * 4) is True
