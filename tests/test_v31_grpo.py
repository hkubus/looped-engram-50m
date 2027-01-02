"""v3.1 GRPO reward/verifier/curriculum/decode fixes test suite.

Covers:
  - partial credit inside <think> under think_mode=none, neutral duplicates/trivial
    identities/Check: back-substitutions, n_valid/(n_valid+n_wrong+spam) scoring +
    spam cap, provenance DAG off-path rejection
  - numeric-literal loop exemptions (30+ digit answer), rb.correct preservation
  - if_* instruction-following verifiers (bullets/json/concise/antirepeat),
    fail-closed unknown eval_task, multi-turn context preservation, single-suffix
    stage3b prompt loader
  - correctness-spread DAPO filter, one aggregated bandit observation per slot
  - hierarchical Beta bandit keying + chance floor for BBH + JSONL routing + CLI validation
  - conservative loop-cost guard and zero-mean loop shaping among correct rollouts
  - GSPO sequence clip bounds/mean clamp, dual-clip, bounded k3 clamp, entropy
    plumbing + bonus, token_level loss normalization, fused default off
  - epochs=1 LR/step accounting, mean_entropy logging, content-hash + config
    snapshot provenance fail-closed resume
  - eval_chat_smoke sampled gating + instr_bullets exact count verifier,
    ThinkLoopBreaker period-13/non-think, multi-turn think stripping,
    eval_reasoning nested think counts + dry-run eval cache warm-up
"""

from __future__ import annotations

import json
import math
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chat  # noqa: E402
import eval_chat_smoke  # noqa: E402
import eval_reasoning as er  # noqa: E402
import reasoning_tasks as rt  # noqa: E402
import train_grpo  # noqa: E402
from config import ModelConfig  # noqa: E402
from model import build_model  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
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


def _tiny_overrides(**extra):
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


def _tiny_model(**extra):
    cfg = train_grpo.get_preset_config("looped_engram_50m_v4", **_tiny_overrides(**extra))
    return build_model(cfg, load_canon_from_tokenizer=False)


def _save_tiny_ckpt(path: Path, model: torch.nn.Module, cfg: ModelConfig, **extra) -> None:
    payload = {
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": 0,
        "tokens_seen": 0,
    }
    payload.update(extra)
    torch.save(payload, path)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _rb(
    total: float,
    *,
    correct: bool = False,
    correct_reward: float | None = None,
    format_ok: bool = True,
    loop_detected: bool = False,
    loop_penalty: float = 0.0,
) -> rt.RewardBreakdown:
    return rt.RewardBreakdown(
        total=total,
        correct=correct,
        correct_reward=(1.0 if correct else 0.0) if correct_reward is None else correct_reward,
        format_ok=format_ok,
        format_reward=0.15 if format_ok else 0.0,
        length_penalty=0.0,
        loop_detected=loop_detected,
        unclosed_think=False,
        loop_penalty=loop_penalty,
        pred="x",
        think_tokens=4,
        total_tokens=8,
    )


# ---------------------------------------------------------------------------
# 1. Reward / partial-credit probes
# ---------------------------------------------------------------------------


def test_partial_credit_scans_think_inner_under_think_mode_none():
    prompt = er.format_task_prompt(
        "gsm8k", "Maya had 15 apples. She bought 8 more and gave 5 away. How many now?"
    )
    resp = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\n#### 19"
    rb = rt.score_grpo_response(
        "gsm8k", resp, "18", prompt=prompt, max_partial_credit=0.15, think_mode="none"
    )
    assert rb.correct is False
    assert rb.partial_credit == pytest.approx(0.15)
    # Dead-path regression: under think_mode=none the tail contains only #### 19;
    # partial credit must still come from the equations inside <think>.
    assert "15 + 8" not in er.strip_thinking(resp)


def test_partial_credit_neutral_identities_and_ratio_scoring():
    prompt = er.format_task_prompt(
        "gsm8k", "A jar has 15 red and 8 blue marbles plus 5 spare. How many in total?"
    )
    # 2-step chain + trivial identity + commutative duplicate + Check: back-substitution
    resp = (
        "<think>\n15 + 8 = 23. 23 - 5 = 18. 15 + 0 = 15. 8 + 15 = 23. "
        "23 - 5 = 18. Check: 23 - 5 = 18.\n</think>\n#### 19"
    )
    rb = rt.score_grpo_response(
        "gsm8k", resp, "18", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert rb.partial_credit == pytest.approx(0.15)

    # One valid reachable step + one wrong arithmetic slip: proportional score
    # n_valid/(n_valid+n_wrong+spam) instead of old n_wrong>=n_valid => 0.
    resp_slip = "<think>\n15 + 8 = 23. 23 - 5 = 19.\n</think>\n#### 23"
    rb_slip = rt.score_grpo_response(
        "gsm8k", resp_slip, "99", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert 0.0 < rb_slip.partial_credit < 0.075
    assert rb_slip.partial_credit == pytest.approx(0.075 * 0.5, abs=1e-6)

    # >3 junk equations hits the spam cap -> 0.
    resp_spam = (
        "<think>\n15 + 8 = 23. 2 + 30 = 32. 3 + 30 = 33. 4 + 30 = 34. 5 + 30 = 35."
        "\n</think>\n#### 23"
    )
    rb_spam = rt.score_grpo_response(
        "gsm8k", resp_spam, "99", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert rb_spam.partial_credit == 0.0

    # n_wrong > 2*n_valid hits the spam cap -> 0.
    resp_wrong = (
        "<think>\n15 + 8 = 23. 15 + 8 = 24. 15 + 8 = 25. 15 + 8 = 26."
        "\n</think>\n#### 23"
    )
    rb_wrong = rt.score_grpo_response(
        "gsm8k", resp_wrong, "99", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert rb_wrong.partial_credit == 0.0


def test_partial_credit_offpath_equation_dag_rejected():
    prompt = er.format_task_prompt(
        "gsm8k",
        "There are 15 apples, 8 oranges, 5 pears, and 3 plums. How many apples and oranges?",
    )
    # On-path: 15+8=23 (matches final #### 23). Off-path: 5+3=8 is grounded
    # and arithmetically valid but NOT backward-reachable from 23/99. Old
    # existential + count-all verifier gave 0.15; DAG must give only 0.075.
    resp = "<think>\n15 + 8 = 23. 5 + 3 = 8.\n</think>\n#### 23"
    rb = rt.score_grpo_response(
        "gsm8k", resp, "99", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert rb.partial_credit == pytest.approx(0.075)

    # Both on-path steps still earn full cap.
    resp_chain = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\n#### 19"
    rb_chain = rt.score_grpo_response(
        "gsm8k", resp_chain, "18", prompt=prompt, max_partial_credit=0.15, tier=2
    )
    assert rb_chain.partial_credit == pytest.approx(0.15)


def test_numeric_literal_loop_exemption_and_correct_not_flipped(monkeypatch):
    for literal in ("9" * 30, "1212" * 15, "123456" * 5, "9" * 60):
        assert rt.detect_repetition_loop(literal) is False
        assert rt.detect_repetition_loop("#### " + literal) is False
    assert rt.detect_repetition_loop("9" * 100) is True

    num = "9" * 30
    rb = rt.score_grpo_response(
        "gsm8k",
        f"<think>\ncompute the total carefully\n</think>\n#### {num}",
        num,
    )
    assert rb.loop_detected is False
    assert rb.correct is True
    assert rb.total > 1.0

    # Even if the loop detector fires, rb.correct must not be flipped to False.
    monkeypatch.setattr(rt, "detect_repetition_loop", lambda _text: True)
    rb_loop = rt.score_grpo_response("gsm8k", f"#### {num}", num)
    assert rb_loop.loop_detected is True
    assert rb_loop.correct is True
    assert rb_loop.correct_reward == 0.0
    assert rb_loop.total == pytest.approx(-0.5)


def test_length_penalty_gated_on_correct_reward_and_unit_consistent():
    # think_mode=required gates a no-think correct answer's correct_reward to 0:
    # length penalty must also be 0 (symmetry with long wrong answers).
    long_no_think = " ".join(f"w{i}" for i in range(150)) + "\n#### 4"
    rb = rt.score_grpo_response(
        "gsm8k",
        long_no_think,
        "4",
        think_mode="required",
        response_token_count=400,
        think_token_count=0,
        soft_think_tokens=5,
        max_think_tokens=100,
        max_length_penalty=0.15,
    )
    assert rb.correct is True and rb.correct_reward == 0.0
    assert rb.length_penalty == 0.0

    # think_mode=none v3.2 contract (625c30b): fencing CoT in <think> tags is a
    # format violation (format_reward=0) and length shaping uses total_basis so
    # think wrappers cannot bypass the length penalty.
    fenced_think = "<think>\n" + " ".join(f"r{i}" for i in range(40)) + "\n</think>\n#### 4"
    plain_short = "#### 4"
    plain_long = " ".join(f"r{i}" for i in range(40)) + "\n#### 4"
    rb_think = rt.score_grpo_response(
        "gsm8k",
        fenced_think,
        "4",
        think_mode="none",
        response_token_count=45,
        think_token_count=40,
        soft_think_tokens=2,
        max_think_tokens=50,
        max_length_penalty=0.15,
    )
    rb_plain_short = rt.score_grpo_response(
        "gsm8k",
        plain_short,
        "4",
        think_mode="none",
        response_token_count=5,
        think_token_count=0,
        soft_think_tokens=2,
        max_think_tokens=50,
        max_length_penalty=0.15,
    )
    rb_plain_long = rt.score_grpo_response(
        "gsm8k",
        plain_long,
        "4",
        think_mode="none",
        response_token_count=45,
        think_token_count=0,
        soft_think_tokens=2,
        max_think_tokens=50,
        max_length_penalty=0.15,
    )
    assert rb_think.length_penalty == pytest.approx(rb_plain_long.length_penalty)
    assert rb_think.length_penalty > rb_plain_short.length_penalty
    assert rb_think.format_reward == 0.0
    assert rb_plain_short.format_reward > 0.0


# ---------------------------------------------------------------------------
# 2. Verifiable if_* family + loader
# ---------------------------------------------------------------------------


def test_if_verifiers_positive_negative_and_fail_closed():
    # if_bullets
    spec_b = {"if_spec": {"n_bullets": 3, "min_words": 1, "max_words": 6}}
    pos = "- oatmeal with berries\n- greek yogurt with granola\n- fresh fruit"
    rb = rt.score_grpo_response(
        "if_bullets", pos, "x", options=spec_b, think_mode="none"
    )
    assert rb.correct is True and rb.format_ok is True and rb.total > 1.0
    for bad in (
        "- a\n- b",
        "- a\n- b\n- c\n- d",
        "1. a\n2. b\n3. c",
        "- a\n- a\n- b",
    ):
        rb_bad = rt.score_grpo_response(
            "if_bullets", bad, "x", options=spec_b, think_mode="none"
        )
        assert rb_bad.correct is False
        assert rb_bad.total < rb.total

    # if_json
    spec_j = {
        "if_spec": {
            "keys": ["name", "count"],
            "types": {"name": "str", "count": "int"},
            "ranges": {"count": [1, 10]},
            "exact_keys": True,
        }
    }
    rb_j = rt.score_grpo_response(
        "if_json",
        '```json\n{"name": "apples", "count": 3}\n```',
        "x",
        options=spec_j,
        think_mode="none",
    )
    assert rb_j.correct is True and rb_j.format_ok is True
    for bad in (
        '{"name": "apples", "count": 30}',
        '{"name": "apples", "count": 3, "extra": 1}',
        '{"name": "apples", "count": "three"}',
        '{"name": "apples", "count": NaN}',
        'not json',
    ):
        rb_b = rt.score_grpo_response(
            "if_json", bad, "x", options=spec_j, think_mode="none"
        )
        assert rb_b.correct is False

    # if_concise
    spec_c = {"if_spec": {"max_words": 1, "min_words": 1}}
    rb_c = rt.score_grpo_response(
        "if_concise", "18", "18", options=spec_c, think_mode="none"
    )
    assert rb_c.correct is True and rb_c.format_ok is True
    rb_cw = rt.score_grpo_response(
        "if_concise", "The answer is 18", "18", options=spec_c, think_mode="none"
    )
    assert rb_cw.correct is False
    rb_cn = rt.score_grpo_response(
        "if_concise", "17", "18", options=spec_c, think_mode="none"
    )
    assert rb_cn.correct is False

    # if_antirepeat
    spec_a = {
        "if_spec": {
            "n_items": 3,
            "allow_items": ["red", "blue", "green", "yellow"],
        }
    }
    rb_a = rt.score_grpo_response(
        "if_antirepeat", "red, blue, green", "x", options=spec_a, think_mode="none"
    )
    assert rb_a.correct is True
    for bad in ("red, red, blue", "red, blue, purple", "red, blue", "red, blue, green, yellow"):
        rb_b = rt.score_grpo_response(
            "if_antirepeat", bad, "x", options=spec_a, think_mode="none"
        )
        assert rb_b.correct is False

    # unknown eval_task fails closed: no free bool(tail) format bonus.
    rb_unknown = rt.score_grpo_response(
        "not_a_registered_task", "arbitrary non-empty text", "x", think_mode="none"
    )
    assert rb_unknown.correct is False
    assert rb_unknown.format_ok is False
    assert rb_unknown.format_reward == 0.0
    assert rb_unknown.total == 0.0


def test_if_loader_preserves_multiturn_context_and_single_suffix(tmp_path: Path):
    raw_q = "John has 3 apples and buys 2 more. How many?"
    formatted = er.format_task_prompt("gsm8k", raw_q)
    rows = [
        # already-suffixed user message from stage3b -> exactly one suffix
        {
            "messages": [
                {"role": "user", "content": formatted},
                {"role": "assistant", "content": "3 + 2 = 5.\n#### 5"},
            ],
            "eval_task": "gsm8k",
            "tier": 3,
            "source": "stage3b",
        },
        # explicit formatted_prompt is honored verbatim
        {
            "question": "ignored q",
            "target": "7",
            "eval_task": "gsm8k",
            "formatted_prompt": er.format_task_prompt("gsm8k", "What is 3 + 4?"),
            "source": "fmt",
        },
        # multi-turn ChatML ending in a new user turn for if_bullets
        {
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "My name is Sam."},
                {"role": "assistant", "content": "Nice to meet you, Sam."},
                {
                    "role": "user",
                    "content": "List exactly 3 healthy breakfast ideas as bullet points.",
                },
            ],
            "eval_task": "if_bullets",
            "source": "ifrow",
            "options": {"if_spec": {"n_bullets": 3, "min_words": 1, "max_words": 6}},
        },
    ]
    jsonl = _write_jsonl(tmp_path / "prompts.jsonl", rows)
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jsonl), seed=1)
    assert len(pool.jsonl_prompts) == 3
    by_source = {p.source: p for p in pool.jsonl_prompts}

    b = by_source["stage3b"]
    assert b.prompt == formatted
    assert b.prompt.count("Provide the final numeric answer on the last line") == 1
    fmt = by_source["fmt"]
    assert fmt.prompt == er.format_task_prompt("gsm8k", "What is 3 + 4?")
    assert fmt.prompt.count("Provide the final numeric answer") == 1

    ifp = by_source["ifrow"]
    assert ifp.target == ""
    assert ifp.options["if_spec"]["n_bullets"] == 3
    assert len(ifp.messages) == 4
    roles = [m["role"] for m in ifp.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert "You are concise." in ifp.prompt
    assert "My name is Sam." in ifp.prompt
    assert "List exactly 3" in ifp.prompt
    assert ifp.prompt.count("List exactly 3 healthy breakfast ideas") == 1


# ---------------------------------------------------------------------------
# 3. DAPO correctness filter + bandit curriculum
# ---------------------------------------------------------------------------


def _scripted_collect(round_rewards, *, grouped_rs=None, loop_cost_coef=0.0, n_slots=1, **kw):
    class _Pool:
        def sample(self, n, step_frac=None):
            return [
                train_grpo.GRPOPrompt(
                    family="arithmetic", eval_task="gsm8k", prompt="q", target="1", tier=2
                )
                for _ in range(n)
            ]

    cursor: dict[int, list[float]] = {}
    round_idx = {"i": 0}

    def gen_fn(prompts):
        r_i = round_idx["i"]
        round_idx["i"] += 1
        p_ids = [[2, 20, 21, 3] for _ in prompts]
        comps = []
        for local, pr in enumerate(prompts):
            rewards = round_rewards[r_i][local]
            cursor[id(pr)] = list(rewards)
            comps.append([[4, 30 + j, 5, 3] for j in range(len(rewards))])
        if grouped_rs is not None:
            rs = [list(grouped_rs[r_i][local]) for local in range(len(prompts))]
            return p_ids, comps, None, rs
        return p_ids, comps

    def score_fn(pr, comp_ids):
        r = cursor[id(pr)].pop(0)
        return _rb(r, correct=(r >= 1.0))

    return train_grpo.collect_dynamic_rollout_groups(
        _Pool(),
        n_slots=n_slots,
        max_resample_attempts=kw.pop("max_resample_attempts", 0),
        step_frac=0.0,
        generate_fn=gen_fn,
        score_fn=score_fn,
        loop_cost_coef=loop_cost_coef,
        **kw,
    )


def test_correctness_spread_dapo_filter_and_slot_aggregation():
    # v3.2 reward-spread DAPO filter (625c30b): groups with real shaped-reward
    # spread (e.g. clean wrong vs looping wrong) are accepted, while zero-variance
    # groups (all-wrong identical or all-correct identical) are rejected.
    res_fmt = _scripted_collect([[[0.15, 0.15, -0.6, -0.6]]])
    assert len(res_fmt["effective_groups"]) == 1
    assert res_fmt["zero_var_skipped"] == 0

    res_all_wrong_same = _scripted_collect([[[-0.6, -0.6, -0.6, -0.6]]])
    assert res_all_wrong_same["effective_groups"] == []
    assert res_all_wrong_same["zero_var_skipped"] == 1

    # All correct -> REJECTED.
    res_all_ok = _scripted_collect([[[1.15, 1.15, 1.15, 1.15]]])
    assert res_all_ok["effective_groups"] == []

    # Mixed correctness -> accepted; rewards kept raw.
    res_mixed = _scripted_collect([[[1.15, 0.15, 0.15, 0.15]]])
    assert len(res_mixed["effective_groups"]) == 1
    assert res_mixed["effective_groups"][0][4] == pytest.approx([1.15, 0.15, 0.15, 0.15])

    # One slot resampled: attempt 1 all-wrong (0/4), attempt 2 mixed (1/4).
    # Bandit emits ONE aggregated observation for the slot: 1/8 correct.
    res_resample = _scripted_collect(
        [[[0.0, 0.0, 0.0, 0.0]], [[1.15, 0.15, 0.15, 0.15]]],
        max_resample_attempts=1,
    )
    assert len(res_resample["effective_groups"]) == 1
    assert len(res_resample["group_pass_records"]) == 1
    assert res_resample["group_pass_records"][0][2] == pytest.approx(0.125)
    assert len(res_resample["bandit_records"]) == 1
    rec = res_resample["bandit_records"][0]
    assert rec["n_correct"] == 1.0 and rec["n_total"] == 8.0
    assert rec["pass_rate"] == pytest.approx(0.125)


def test_bandit_hierarchical_keys_chance_floor_and_jsonl_routing(tmp_path: Path):
    ema = train_grpo.EMACurriculum(alpha=0.5, target_pass=0.5)
    # unseen key keeps base weight 1.0
    assert ema.key_weight("synth", "arithmetic", 2, "") == pytest.approx(1.0)

    ema.update_key("synth", "arithmetic", 2, "", 5, 10)  # p=0.5
    ema.update_key("synth", "bool_logic", 2, "", 5, 10)  # p=0.5 AT chance for BBH
    w_arith = ema.key_weight("synth", "arithmetic", 2, "")
    w_bool_chance = ema.key_weight("synth", "bool_logic", 2, "")
    assert w_arith > 0.5
    assert w_bool_chance <= 0.06  # chance-floor penalty
    assert w_bool_chance < w_arith

    # Significant accuracy above chance lifts the BBH chance-floor penalty.
    ema.update_key("synth", "bool_logic", 2, "", 30, 40)
    w_bool_above = ema.key_weight("synth", "bool_logic", 2, "")
    assert w_bool_above > w_bool_chance

    # Per-key separation by tier and source.
    ema.update_key("synth", "arithmetic", 3, "", 9, 10)
    ema.update_key("synth", "arithmetic", 1, "", 1, 10)
    w2 = ema.key_weight("synth", "arithmetic", 2, "")
    w3 = ema.key_weight("synth", "arithmetic", 3, "")
    w1 = ema.key_weight("synth", "arithmetic", 1, "")
    assert w2 != w3 and w1 != w2
    ema.update_key("jsonl", "src_a", 2, "src_a", 6, 10)
    ema.update_key("jsonl", "src_b", 2, "src_b", 2, 10)
    assert ema.key_weight("jsonl", "src_a", 2, "src_a") > ema.key_weight(
        "jsonl", "src_b", 2, "src_b"
    )

    # State roundtrip includes hierarchical bandit posterior.
    sd = json.loads(json.dumps(ema.state_dict()))
    ema2 = train_grpo.EMACurriculum(alpha=0.1)
    ema2.load_state_dict(sd)
    assert ema2.key_weight("jsonl", "src_a", 2, "src_a") == pytest.approx(
        ema.key_weight("jsonl", "src_a", 2, "src_a")
    )

    # JSONL prompts route through the same per-key weights.
    rows = []
    for i in range(20):
        rows.append(
            {
                "question": f"What is {i} plus 1?",
                "target": str(i + 1),
                "eval_task": "gsm8k",
                "tier": 2,
                "source": "src_a" if i < 10 else "src_b",
            }
        )
    jsonl = _write_jsonl(tmp_path / "pool.jsonl", rows)
    pool = train_grpo.VerifiablePromptPool(
        families=("arithmetic",), prompt_jsonl=str(jsonl), jsonl_prob=1.0, seed=7
    )
    sampled = pool.sample(300, key_weight_fn=ema.prompt_weight)
    n_a = sum(1 for p in sampled if p.source == "src_a")
    n_b = sum(1 for p in sampled if p.source == "src_b")
    assert n_a > n_b * 2

    # CLI / direct construction validation.
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--jsonl-prob", "1.5"])
    with pytest.raises(ValueError):
        train_grpo.parse_args(["--task-families", "arithmetic,not_a_family"])
    with pytest.raises(ValueError):
        train_grpo.VerifiablePromptPool(jsonl_prob=-0.1)


# ---------------------------------------------------------------------------
# 4. Loop-cost guard + zero-mean shaping
# ---------------------------------------------------------------------------


def test_loop_cost_conservative_guard_and_zero_mean_shaping():
    train_grpo.validate_loop_cost_coef(
        0.08, 8, format_bonus=0.15, max_length_penalty=0.05, max_partial_credit=0.15
    )
    with pytest.raises(ValueError, match="inverts correctness"):
        train_grpo.validate_loop_cost_coef(
            0.09, 8, format_bonus=0.15, max_length_penalty=0.05, max_partial_credit=0.15
        )
    with pytest.raises(ValueError, match="inverts correctness"):
        train_grpo.validate_loop_cost_coef(
            0.1, 8, format_bonus=0.15, max_length_penalty=0.05, max_partial_credit=0.0
        )

    # Only correct_reward > 0 rollouts are shaped, with zero sum among them.
    adj = train_grpo.compute_loop_cost_adjustments(
        [True, True, True],
        [4, 8, 4],
        0.5,
        correct_rewards=[1.0, 1.0, 0.0],
    )
    assert adj[2] == 0.0
    assert adj[0] + adj[1] == pytest.approx(0.0)
    assert adj[0] == pytest.approx(1.0) and adj[1] == pytest.approx(-1.0)
    # correct=True but gated correct_reward=0 -> not shaped.
    gated = train_grpo.compute_loop_cost_adjustments(
        [True, True], [4, 8], 0.5, correct_rewards=[0.0, 1.0]
    )
    assert gated == [0.0, 0.0]

    # All-wrong mixed-r group is rejected by the correctness-spread filter even
    # when loop_cost_coef would have created fake reward variance.
    res_wrong = _scripted_collect(
        [[[0.15, 0.15, 0.15, 0.15]]],
        grouped_rs=[[[4, 4, 8, 8]]],
        loop_cost_coef=0.5,
    )
    assert res_wrong["effective_groups"] == []

    # Mixed correctness group: stored rewards remain RAW; adjustments are
    # zero-mean over the correct rollouts and zero on wrong ones.
    res = _scripted_collect(
        [[[1.15, 1.15, 0.15]]],
        grouped_rs=[[[4, 8, 4]]],
        loop_cost_coef=0.5,
    )
    assert len(res["effective_groups"]) == 1
    assert res["effective_groups"][0][4] == pytest.approx([1.15, 1.15, 0.15])
    adjs = res["effective_group_loop_adjustments"][0]
    assert adjs[2] == 0.0
    assert adjs[0] + adjs[1] == pytest.approx(0.0)
    assert adjs[0] != 0.0


# ---------------------------------------------------------------------------
# 5. GRPO algorithm: GSPO, dual clip, clamp, k3, entropy, token_level
# ---------------------------------------------------------------------------


def test_gspo_sequence_scaled_clip_and_mean_clamp():
    old = torch.zeros(16)
    new = (old + math.log(1.10)).requires_grad_(True)
    loss_seq, _, cf_seq = train_grpo.compute_grpo_token_loss(
        new,
        old,
        1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="seq",
        loss_norm="token_mean",
    )
    # L=16 => seq high bound = 1 + 0.28/sqrt(16) = 1.07; ratio 1.10 is clipped.
    assert float(cf_seq.detach()) == pytest.approx(1.0)
    assert float(loss_seq.detach()) == pytest.approx(-1.07, abs=1e-5)

    new_tok = (old + math.log(1.10)).requires_grad_(True)
    _, _, cf_tok = train_grpo.compute_grpo_token_loss(
        new_tok,
        old,
        1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="token",
        loss_norm="token_mean",
    )
    assert float(cf_tok.detach()) == 0.0

    # Sequence mean clamp after averaging: one huge outlier token cannot push
    # the sequence ratio beyond exp(log_ratio_clamp).
    old4 = torch.zeros(4)
    new4 = (old4 + torch.tensor([40.0, 0.0, 0.0, 0.0])).requires_grad_(True)
    loss_clamped, _, _ = train_grpo.compute_grpo_token_loss(
        new4,
        old4,
        1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="seq",
        loss_norm="token_mean",
        log_ratio_clamp=5.0,
    )
    # seq ratio clamped to exp(5); seq high bound = 1+0.28/2 = 1.14 => loss -1.14
    assert float(loss_clamped.detach()) == pytest.approx(-1.14, abs=1e-5)


def test_dual_clip_log_ratio_clamp_and_bounded_k3():
    old = torch.zeros(3)
    new = (old + math.log(10.0)).requires_grad_(True)
    loss_dual, _, _ = train_grpo.compute_grpo_token_loss(
        new,
        old,
        -1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="token",
        loss_norm="token_mean",
        dual_clip=3.0,
    )
    loss_dual.backward()
    assert float(loss_dual.detach()) == pytest.approx(3.0, abs=1e-5)
    assert float(new.grad.abs().sum()) == 0.0

    # Without dual clip, ratio 10 with A=-1 is unbounded (10.0).
    new2 = (old + math.log(10.0)).requires_grad_(True)
    loss_nodual, _, _ = train_grpo.compute_grpo_token_loss(
        new2,
        old,
        -1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="token",
        loss_norm="token_mean",
        dual_clip=0.0,
    )
    assert float(loss_nodual.detach()) == pytest.approx(10.0, abs=1e-4)

    # Configurable log-ratio clamp tightens exp(10) to exp(2).
    new3 = (old + 10.0).requires_grad_(True)
    loss_clamped, _, _ = train_grpo.compute_grpo_token_loss(
        new3,
        old,
        -1.0,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.0,
        ratio_mode="token",
        loss_norm="token_mean",
        dual_clip=0.0,
        log_ratio_clamp=2.0,
    )
    assert float(loss_clamped.detach()) == pytest.approx(math.exp(2.0), abs=1e-4)

    # Bounded k3 clamp: huge positive/negative ref diffs stay bounded.
    new_k = torch.zeros(3, requires_grad=True)
    old_k = torch.zeros(3)
    _, kl_pos, _ = train_grpo.compute_grpo_token_loss(
        new_k,
        old_k,
        0.0,
        ref_logp=torch.full((3,), 100.0),
        kl_coef=1.0,
        loss_norm="token_mean",
    )
    _, kl_neg, _ = train_grpo.compute_grpo_token_loss(
        new_k,
        old_k,
        0.0,
        ref_logp=torch.full((3,), -100.0),
        kl_coef=1.0,
        loss_norm="token_mean",
    )
    assert float(kl_pos.detach()) <= math.exp(2.0) - 2.0 - 1.0 + 1e-5
    assert float(kl_neg.detach()) <= math.exp(-4.0) + 4.0 - 1.0 + 1e-5
    assert math.isfinite(float(kl_pos)) and math.isfinite(float(kl_neg))


def test_entropy_plumbing_bonus_and_token_level_loss(tmp_path: Path):
    torch.manual_seed(0)
    model = _tiny_model()
    tok = _WordTokenizer()
    prompt = [2, 20, 21, 3]
    comp = [4, 30, 31, 32, 5, 7, 41, 3]
    model.eval()
    lp, ent = train_grpo.compute_completion_logprobs(
        model, prompt, comp, num_loops=2, return_entropy=True
    )
    assert isinstance(lp, torch.Tensor) and isinstance(ent, torch.Tensor)
    assert lp.shape == ent.shape == (len(comp),)
    assert bool(torch.isfinite(ent).all()) and float(ent.min()) >= -1e-6

    # Batched return_entropy matches per-item single path.
    lp_b, ent_b = train_grpo.compute_completion_logprobs_batch(
        model, [prompt, prompt], [comp, comp[:5]], num_loops=2, return_entropy=True
    )
    assert isinstance(lp_b, list) and isinstance(ent_b, list)
    assert len(lp_b) == 2 and len(ent_b) == 2
    torch.testing.assert_close(ent_b[0], ent, atol=1e-4, rtol=1e-4)

    # Entropy bonus subtracts coef * entropy from the loss.
    new = torch.zeros(4, requires_grad=True)
    old = torch.zeros(4)
    zero = torch.zeros(4)
    ent4 = torch.full((4,), 2.0)
    l0, _, _ = train_grpo.compute_grpo_token_loss(
        new, old, 0.0, kl_coef=0.0, loss_norm="token_mean"
    )
    l1, _, _ = train_grpo.compute_grpo_token_loss(
        new,
        old,
        0.0,
        kl_coef=0.0,
        loss_norm="token_mean",
        entropy=ent4,
        entropy_coef=0.01,
    )
    assert float(l0.detach()) == pytest.approx(0.0)
    assert float(l1.detach()) == pytest.approx(-0.02, abs=1e-6)

    # DAPO token-level loss: per-token gradient denominator is total active tokens
    # across rollouts (long rollout does NOT get diluted relative to short one).
    old_s = torch.zeros(2)
    old_l = torch.zeros(8)
    ns = (old_s + math.log(1.1)).requires_grad_(True)
    nl = (old_l + math.log(1.1)).requires_grad_(True)
    total = 10.0
    ls, _, _ = train_grpo.compute_grpo_token_loss(
        ns, old_s, 1.0, kl_coef=0.0, loss_norm="token_level", token_denom=total
    )
    ll, _, _ = train_grpo.compute_grpo_token_loss(
        nl, old_l, 1.0, kl_coef=0.0, loss_norm="token_level", token_denom=total
    )
    (ls + ll).backward()
    # Same per-token gradient magnitude regardless of rollout length.
    assert torch.allclose(ns.grad, nl.grad[:2])
    assert float(ls.detach() + ll.detach()) == pytest.approx(-1.1, abs=1e-4)

    assert train_grpo.parse_args(["--loss-norm", "token_level"]).loss_norm == "token_level"
    assert train_grpo.parse_args([]).use_fused_logprob == "auto"


# ---------------------------------------------------------------------------
# 6. E2E: epochs=1 accounting, entropy logging, provenance resume
# ---------------------------------------------------------------------------


def test_grpo_e2e_epochs_entropy_and_provenance_resume(tmp_path: Path, monkeypatch):
    a = train_grpo.parse_args([])
    assert a.top_p == pytest.approx(1.0)
    assert a.grpo_epochs == 1
    assert a.use_fused_logprob == "auto"
    assert a.dual_clip == pytest.approx(3.0)
    assert a.log_ratio_clamp == pytest.approx(5.0)
    assert a.entropy_coef == pytest.approx(0.0)

    cfg = train_grpo.get_preset_config(
        "looped_engram_50m_v4", **_tiny_overrides(use_engram=False)
    )
    torch.manual_seed(0)
    model = build_model(cfg, load_canon_from_tokenizer=False)
    ckpt = tmp_path / "init.pt"
    _save_tiny_ckpt(ckpt, model, cfg)
    original_bytes = ckpt.read_bytes()

    counter = {"n": 0}

    def _fake_score(eval_task, text, target, **kwargs):
        counter["n"] += 1
        correct = (counter["n"] % 2) == 0
        return _rb(1.15 if correct else 0.15, correct=correct)

    monkeypatch.setattr(train_grpo, "score_grpo_response", _fake_score)
    tok = _WordTokenizer()
    out = tmp_path / "grpo"
    base = [
        "--ckpt", str(ckpt),
        "--out-dir", str(out),
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-fused-ops",
        "--max-new-tokens", "4",
        "--max-seq-len", "128",
        "--prompts-per-step", "1",
        "--group-size", "2",
        "--rollout-batch-size", "2",
        "--min-loops", "2",
        "--max-loops", "2",
        "--kl-coef", "0.0",
        "--engram-lr-mult", "0.0",
        "--no-mask-overlong",
        "--log-every", "1",
        "--eval-every", "0",
        "--save-every", "1",
        "--lr", "1e-4",
    ]
    args = train_grpo.parse_args(base + ["--max-steps", "1"])
    res = train_grpo.train_grpo(args, tokenizer=tok)
    assert res["steps"] == 1
    assert res["opt_steps"] == 1  # grpo_epochs=1 -> exactly one update
    metrics = [
        json.loads(line)
        for line in (out / "metrics_grpo.jsonl").read_text(encoding="utf-8").splitlines()
        if "grpo_loss" in line
    ]
    assert metrics and "mean_entropy" in metrics[0]
    assert math.isfinite(metrics[0]["mean_entropy"])
    assert metrics[0]["opt_step"] == 1
    assert metrics[0]["grpo_epochs"] == 1

    payload = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert payload["source_ckpt_sha256"] == train_grpo._file_sha256(str(ckpt))
    assert "grpo_config_snapshot" in payload and payload["grpo_config_snapshot"]
    assert payload["grpo_config_snapshot"]["grpo_epochs"] == 1
    assert (out / "grpo_provenance.json").is_file()

    # Fail closed on config snapshot mismatch (top_p changed mid-run).
    args_changed = train_grpo.parse_args(
        base + ["--max-steps", "2", "--resume", "auto", "--top-p", "0.95"]
    )
    with pytest.raises(ValueError, match="config snapshot mismatch"):
        train_grpo.train_grpo(args_changed, tokenizer=tok)

    # Fail closed on source checkpoint content-hash mismatch.
    ckpt.write_bytes(original_bytes + b"\n# changed\n")
    args_resume = train_grpo.parse_args(base + ["--max-steps", "2", "--resume", "auto"])
    with pytest.raises(ValueError, match="content hash mismatch"):
        train_grpo.train_grpo(args_resume, tokenizer=tok)
    ckpt.write_bytes(original_bytes)


# ---------------------------------------------------------------------------
# 7. Chat smoke / decode
# ---------------------------------------------------------------------------


def test_eval_chat_smoke_sampled_bullet_gating_and_chat_decode():
    # Greedy turn healthy; sampled pass truncated -> gate fails.
    s = {
        "results": [
            {
                "id": "casual_hi",
                "category": "casual",
                "turns": [
                    {
                        "user": "hi",
                        "assistant": "hello there",
                        "stop_reason": "stop",
                        "is_empty": False,
                        "is_slop": False,
                    }
                ],
            }
        ],
        "sampled_check": True,
        "sampled": {
            "results": [
                {
                    "id": "casual_hi",
                    "category": "casual",
                    "turns": [
                        {
                            "user": "hi",
                            "assistant": "hello there",
                            "stop_reason": "length",
                            "is_empty": False,
                            "is_slop": False,
                        }
                    ],
                }
            ],
            "n_truncated": 1,
        },
    }
    gate = eval_chat_smoke.evaluate_chat_gate(s)
    assert gate["passed"] is False
    assert gate["n_turns"] == 2 and gate["n_sampled_turns"] == 1
    assert any("sampled" in f for f in gate["failures"])

    # instr_bullets: exact 3 bullets required (greedy and sampled).
    ok_bullets = "- oatmeal with berries\n- greek yogurt with granola\n- fresh fruit"
    bad_bullets = "- one\n- two\n- three\n- four"
    base_item = {
        "id": "instr_bullets",
        "category": "instruction",
        "turns": [
            {
                "user": "List exactly 3 healthy breakfast ideas as bullet points.",
                "assistant": ok_bullets,
                "stop_reason": "stop",
                "is_empty": False,
                "is_slop": False,
            }
        ],
    }
    good = {"results": [base_item]}
    assert eval_chat_smoke.evaluate_chat_gate(good)["passed"] is True

    numbered = {
        "results": [
            {
                **base_item,
                "turns": [{**base_item["turns"][0], "assistant": "1. a\n2. b\n3. c"}],
            }
        ]
    }
    assert eval_chat_smoke.evaluate_chat_gate(numbered)["passed"] is False

    bad_sampled = {
        "results": [base_item],
        "sampled_check": True,
        "sampled": {
            "results": [
                {
                    **base_item,
                    "turns": [{**base_item["turns"][0], "assistant": bad_bullets}],
                }
            ]
        },
    }
    g_bad = eval_chat_smoke.evaluate_chat_gate(bad_sampled)
    assert g_bad["passed"] is False
    assert g_bad["n_instruction_fail"] >= 1
    assert eval_chat_smoke.check_instruction_satisfaction(
        "instr_bullets",
        "List exactly 3 healthy breakfast ideas as bullet points.",
        bad_bullets,
    )
    assert not eval_chat_smoke.check_instruction_satisfaction(
        "instr_bullets",
        "List exactly 3 healthy breakfast ideas as bullet points.",
        ok_bullets,
    )

    # ThinkLoopBreaker period-13 loop fires; non-think never fires.
    breaker = chat.ThinkLoopBreaker(window=24, repeat_threshold=0.55, streak_limit=3)
    fired = any(
        breaker.update(i % 13, in_think=True) for i in range(80)
    )
    assert fired is True
    breaker_nont = chat.ThinkLoopBreaker(window=24, repeat_threshold=0.55, streak_limit=3)
    assert not any(
        breaker_nont.update(i % 13, in_think=False) for i in range(80)
    )

    # Multi-turn think stripping in chat.py.
    assert chat.strip_think_for_history("<think>secret</think>\nfinal") == "final"
    assert chat.strip_think_for_history("pre<think>unclosed") == "pre"
    tok = _WordTokenizer()
    ids = chat.format_chat_prompt_ids(
        tok,
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "<think>internal scratchpad</think>world"},
            {"role": "user", "content": "again"},
        ],
        raw=False,
    )
    decoded = tok.decode(ids)
    # assistant history body encoded after stripping think: role header id 2 etc;
    # ensure raw think marker tokens (4 and 5) are absent.
    assert 4 not in ids and 5 not in ids


# ---------------------------------------------------------------------------
# 8. eval_reasoning nested think + eval cache warm-up
# ---------------------------------------------------------------------------


def test_eval_reasoning_nested_think_and_dry_run_cache_warmup(tmp_path: Path, monkeypatch):
    assert er.think_block_counts("<think>a<think>b</think>") == (2, 1)
    assert er.think_block_counts("<think>a</think>") == (1, 0)
    assert er.think_block_counts("<think>a<think>b</think>c") == (2, 1)

    calls = []

    class _FakeDS:
        def __init__(self, rows):
            self.rows = rows

        def __iter__(self):
            return iter(self.rows)

    def fake_load_dataset(repo, config=None, split=None, streaming=True):
        calls.append((repo, config, split, streaming))
        if repo == "baber/piqa":
            return _FakeDS(
                [
                    {"goal": "To separate egg yolk", "sol1": "use a bottle", "sol2": "use hands"},
                    {"goal": "To keep food cold", "sol1": "use a fridge", "sol2": "use a bag"},
                ]
            )
        if repo == "Rowan/hellaswag":
            return _FakeDS(
                [
                    {
                        "activity_label": "Cooking",
                        "ctx_a": "A person cracks an egg",
                        "ctx_b": "into a bowl",
                        "endings": ["and whisks it", "and throws it"],
                    }
                ]
            )
        raise AssertionError(f"unexpected dataset {repo}")

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)

    cache_dir = tmp_path / "eval_cache"
    cache_dir.mkdir()
    summary = er.main(
        [
            "--dry-run",
            "--cache-dir",
            str(cache_dir),
            "--tasks",
            "piqa,hellaswag",
            "--limit",
            "0",
        ]
    )
    assert summary["dry_run"] is True
    assert summary["tasks"]["piqa"]["cached"] is True
    assert summary["tasks"]["hellaswag"]["cached"] is True
    assert (cache_dir / "piqa.json").is_file()
    assert (cache_dir / "hellaswag.json").is_file()
    piqa_rows = json.loads((cache_dir / "piqa.json").read_text(encoding="utf-8"))
    assert any("To separate egg yolk" in str(r.get("prompt", "")) for r in piqa_rows)

    cf = rt.ContaminationFilter(fail_closed=True)
    loaded = cf.load_eval_cache_dir(cache_dir)
    assert loaded > 0
    assert cf.is_contaminated("Question: To separate egg yolk\nAnswer:")
