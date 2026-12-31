"""Regression tests for posttrain-opt-30 verifier hardening, eval rigor and chat fixes.

Covers P1-17a..h, D1/D2, P1-23/P1-32 eval+chat bits, P2-7/8/13/17/18 and Track A5.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import chat
import eval_chat_smoke
import eval_mc
import eval_probes
import eval_reasoning as er
import reasoning_tasks as rt


# ---------------------------------------------------------------------------
# P1-17a: linear boxed scan, 20k unclosed markers fast
# ---------------------------------------------------------------------------


def test_boxed_scan_linear_on_20k_unclosed_markers():
    text = "\\boxed{" * 20000
    t0 = time.perf_counter()
    assert er._extract_last_boxed(text) is None
    elapsed_er = time.perf_counter() - t0
    t0 = time.perf_counter()
    assert rt._raw_last_boxed(text) == ""
    elapsed_rt = time.perf_counter() - t0
    assert elapsed_er < 0.2, elapsed_er
    assert elapsed_rt < 0.2, elapsed_rt
    # earlier balanced boxed still returned when rightmost is unclosed
    mixed = "\\boxed{42} then " + "\\boxed{" * 5000
    assert er._extract_last_boxed(mixed) == "42"
    assert rt._raw_last_boxed(mixed) == "42"


# ---------------------------------------------------------------------------
# P1-17b: gold/candidate danger guard before raw-match shortcut
# ---------------------------------------------------------------------------


def test_dangerous_numerics_checked_before_exact_raw_match_and_gold():
    rb = rt.score_grpo_response(
        "math500",
        "<think>trace with 2^10 = 1024</think>\n\\boxed{2^{99999}}",
        "2^{99999}",
    )
    assert rb.correct is False and rb.total == 0.0 and rb.format_ok is False
    # dangerous gold rejected even for a clean candidate
    rb2 = rt.score_grpo_response("math500", "<think>derive</think>\n\\boxed{1}", "10**50000")
    assert rb2.correct is False
    # safe exact raw match still works
    rb3 = rt.score_grpo_response(
        "math500", "<think>derive</think>\n\\boxed{2^{2023}}", "2^{2023}"
    )
    assert rb3.correct is True


# ---------------------------------------------------------------------------
# P1-17c: latex fraction extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (r"\boxed{\frac{1}{2}}", "0.5"),
        (r"\boxed{\dfrac{1}{2}}", "0.5"),
        (r"\boxed{\tfrac{3}{4}}", "0.75"),
        (r"\boxed{\frac{\frac{1}{2}}{2}}", "0.25"),
        (r"\boxed{-\frac{1}{2}}", "-0.5"),
    ],
)
def test_boxed_latex_fraction_extraction(raw, expected):
    assert er.extract_numeric_answer(raw) == expected
    assert er.extract_answer("math500", raw) is not None
    assert er.math_answers_equal(er.extract_answer("math500", raw), expected)


def test_fraction_boxed_scores_correct():
    rb = rt.score_grpo_response(
        "gsm8k", "<think>15/30 simplifies</think>\n\\boxed{\\frac{1}{2}}", "0.5"
    )
    assert rb.correct is True and rb.pred == "0.5"


# ---------------------------------------------------------------------------
# P1-17d: strip_thinking trailing stray close tag
# ---------------------------------------------------------------------------


def test_strip_thinking_trailing_stray_close_keeps_answer():
    assert er.strip_thinking("<think>reasoning</think>\n#### 42\n</think>") == "#### 42"
    assert er.strip_thinking("#### 42</think>") == "#### 42"
    assert er.strip_thinking("<think>a</think> ans </think>") == "ans"
    # unclosed second block still strict-empty / salvage keeps body
    assert er.strip_thinking("<think>ok</think>\n<think>rambling 42") == ""
    assert (
        er.strip_thinking("<think>ok</think>\n<think>rambling 42", salvage_unclosed=True)
        == "rambling 42"
    )
    rb = rt.score_grpo_response(
        "gsm8k", "<think>12 + 30 = 42</think>\n#### 42\n</think>", "42"
    )
    assert rb.correct is True


# ---------------------------------------------------------------------------
# P1-17e: last-line-first extraction, negation, article "a"
# ---------------------------------------------------------------------------


def test_yes_no_negation_aware_and_last_line_first():
    assert er.extract_yes_no_answer("No, that is not yes") == "No"
    assert er.extract_yes_no_answer("No, that is not yes.") == "No"
    assert er.extract_yes_no_answer("Yes, not no") == "Yes"
    assert er.extract_yes_no_answer("The answer is yes.\nThis is not no.") == "Yes"
    assert er.extract_yes_no_answer("\\boxed{not yes}") == "No"


def test_bool_last_line_first_strict_grammar():
    assert (
        er.extract_bool_answer("The answer is True.\nStatement 4 is false.") == "True"
    )
    assert er.extract_bool_answer("The answer is not true.") == "False"
    # existing negation cases remain
    assert er.extract_bool_answer("No, false.") == "False"
    assert er.extract_bool_answer("not False = True") == "True"
    assert er.extract_bool_answer("neither true nor false") is None


def test_choice_last_line_first_and_article_a_fix():
    opts = {"A": "Ulysses", "B": "Frankenstein", "C": "Lolita"}
    assert (
        er.extract_bbh_choice_answer(
            "The answer is (A).\nOptions (B),(C) are wrong.", opts
        )
        == "(A)"
    )
    mopts = {"A": "a", "B": "b", "C": "c"}
    assert er.extract_mmlu_pro_choice_answer("The answer is a dog.", mopts) is None
    assert er.extract_mmlu_pro_choice_answer("The answer is (A).", mopts) == "(A)"
    assert er.extract_mmlu_pro_choice_answer("This is a test. The answer is B.", mopts) == "(B)"
    assert er.extract_mmlu_pro_choice_answer("\\boxed{D}", {**mopts, "D": "d"}) == "(D)"


def test_score_grpo_response_uses_shared_extractors():
    rb = rt.score_grpo_response(
        "bbh_nav", "<think>checking</think>\nNo, that is not yes", "No", think_mode="none"
    )
    assert rb.correct is True
    rb2 = rt.score_grpo_response(
        "mmlu_pro",
        "<think>checking</think>\nThe answer is a dog.",
        "A",
        options={"A": "a", "B": "b"},
        think_mode="none",
    )
    assert rb2.correct is False


# ---------------------------------------------------------------------------
# P1-17g: char repeat exemptions
# ---------------------------------------------------------------------------


def test_repeat_loop_exemptions_and_detection():
    assert rt.detect_repetition_loop("a" * 30) is True
    assert rt.detect_repetition_loop("-" * 30) is False
    assert rt.detect_repetition_loop(" " * 30) is False
    assert rt.detect_repetition_loop("=" * 40) is False
    # 25-digit normalizable literal is not a loop
    assert rt.detect_repetition_loop("#### " + "9" * 25) is False
    assert rt.detect_repetition_loop("1234567890123456789012345") is False
    assert rt.detect_repetition_loop("1+1=2;" * 8) is True
    assert rt.detect_repetition_loop("abc" * 15) is True
    # 100-digit number exceeds normalizable cap -> still flagged/dangerous
    assert rt.detect_repetition_loop("9" * 100) is True


def test_25_digit_answer_scores_without_loop_penalty():
    num = "1234567890123456789012345"
    rb = rt.score_grpo_response(
        "gsm8k", f"<think>computed the total from steps</think>\n#### {num}", num
    )
    assert rb.loop_detected is False
    assert rb.correct is True
    assert rb.total > 1.0


# ---------------------------------------------------------------------------
# P1-17h: degenerate format reward, huge-guard scope, partial credit
# ---------------------------------------------------------------------------


def test_degenerate_think_minimality():
    rb = rt.score_grpo_response(
        "gsm8k", "<think>abcd</think>\n#### 42", "42", think_mode="optional"
    )
    assert rb.correct is True
    assert rb.format_ok is False
    assert rb.total == pytest.approx(1.0)
    fmt_ok, unclosed, _ = rt.analyze_think_format(
        "gsm8k", "<think>abcd</think>\n#### 42"
    )
    assert fmt_ok is False and unclosed is False
    assert rt.has_valid_closed_think("<think>abcd</think>\n#### 4") is False
    assert rt.has_valid_closed_think("<think>2+2=4</think>\n#### 4") is True


def test_huge_number_guard_scoped_to_candidate_and_prose_fig2():
    huge = (
        "31415926535897932384626433832795028841971693993751"
        "05820974944592307816406286208998628034825342117067"
    )
    assert len(huge) == 100
    # huge digit run in CoT / prose must not nuke a clean #### candidate
    rb = rt.score_grpo_response(
        "gsm8k",
        f"<think>cite {huge} as an example</think>\nSome prose {huge}.\n#### 42",
        "42",
    )
    assert rb.correct is True
    # trailing prose function call must not trip dangerous-numerics on fallback
    cand = rt.raw_answer_candidate("gsm8k", "<think>ok</think>\n42, see fig(2)")
    assert "fig(" not in cand
    rb2 = rt.score_grpo_response(
        "gsm8k", "<think>ok</think>\nThe answer is 42, see fig(2)", "2"
    )
    assert rb2.pred == "2"
    assert rb2.correct is True and rb2.total == pytest.approx(1.0)
    # genuine dangerous candidate still rejected
    rb3 = rt.score_grpo_response(
        "gsm8k", "<think>ok</think>\n#### " + huge, "42"
    )
    assert rb3.correct is False and rb3.total == 0.0


def test_partial_credit_tightened_and_chain_to_answer():
    prompt = er.format_task_prompt(
        "gsm8k",
        "Maya had 15 apples. She bought 8 more and gave 5 away. How many now?",
    )
    # equal wrong/valid no longer pays partial credit
    equal_wrong = "<think>15 + 8 = 23. 23 - 5 = 19.</think>\n#### 19"
    rb = rt.score_grpo_response(
        "gsm8k", equal_wrong, "18", prompt=prompt, max_partial_credit=0.15
    )
    assert rb.partial_credit == 0.0
    # unrelated valid equation not chaining to answer/target gets 0
    unrelated = "<think>15 + 8 = 23.</think>\n#### 99"
    rb2 = rt.score_grpo_response(
        "gsm8k", unrelated, "99", prompt=prompt, max_partial_credit=0.15
    )
    assert rb2.partial_credit == 0.0
    # genuine chain to target or stated answer earns credit
    chained = "<think>15 + 8 = 23.\n23 - 5 = 18.</think>\n#### 19"
    rb3 = rt.score_grpo_response(
        "gsm8k", chained, "18", prompt=prompt, max_partial_credit=0.15
    )
    assert rb3.partial_credit == pytest.approx(0.15)
    single = "<think>15 + 8 = 23.</think>\n#### 23"
    rb4 = rt.score_grpo_response(
        "gsm8k", single, "18", prompt=prompt, max_partial_credit=0.15
    )
    assert rb4.partial_credit == pytest.approx(0.075)


# ---------------------------------------------------------------------------
# P2-8 / P1-32 eval_reasoning: unk guard, forced-close metrics, pass@k, preds
# ---------------------------------------------------------------------------


class _UnkTok:
    unk_token_id = 7

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 7 if tok == "missing" else 99


def test_resolve_special_id_unk_guard():
    tok = _UnkTok()
    assert er._resolve_special_id(tok, "missing", 123) == 123
    assert er._resolve_special_id(tok, "<|im_start|>", 123) == 99


def test_forced_close_excluded_from_closed_think_rate_and_row_fields():
    items = [
        er.ReasoningItem(task="svamp", item_id="0", prompt="q0", target="42"),
        er.ReasoningItem(task="svamp", item_id="1", prompt="q1", target="7"),
    ]
    raws = [
        "<think>guess</think>\n#### 42",  # closed only because harness forced it
        "<think>calc</think>\n#### 7",    # model-closed
    ]
    metas = [
        {"forced_close": True, "hit_stop": True, "gen_len": 9},
        {"forced_close": False, "hit_stop": False, "gen_len": 6},
    ]
    res = er.score_task_outputs("svamp", items, raws, 0.1, save_preds=True, row_meta=metas)
    assert res["closed_think_rate"] == pytest.approx(0.5)
    assert res["forced_close_rate"] == pytest.approx(0.5)
    assert res["n_forced_close"] == 1
    assert res["n_think_unclosed"] == 1
    assert res["n_hit_stop"] == 1
    assert res["mean_gen_len"] == pytest.approx(7.5)
    preds = res["predictions"]
    assert preds[0]["task"] == "svamp" and preds[0]["idx"] == 0
    assert preds[0]["gold"] == "42"
    assert preds[0]["forced_close"] is True
    assert preds[0]["hit_stop"] is True and preds[0]["gen_len"] == 9


def test_custom_generation_metadata_forced_close_and_hit_stop():
    class _FakeTok:
        eos_token_id = 0
        vocab = {"<eos>": 0, "<|im_end|>": 1, "<|endoftext|>": 2, "<think>": 3,
                 "x": 4, "</think>\n": 5, "42": 6}
        inv = {v: k for k, v in vocab.items()}

        def convert_tokens_to_ids(self, tok):
            return self.vocab.get(tok, -1)

        def encode(self, text, add_special_tokens=False):
            if text == "</think>\n":
                return [5]
            return [self.vocab.get(text, 4)]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.inv.get(i, "?") for i in ids)

    class _LoopModel(torch.nn.Module):
        def forward(self, input_ids, num_loops=None):
            bsz, seqlen = input_ids.shape
            logits = torch.full((bsz, seqlen, 8), -10.0)
            for i in range(bsz):
                row = input_ids[i].tolist()
                if 5 in row:
                    nxt = 0 if row[-1] == 6 else 6
                elif 3 not in row:
                    nxt = 3
                else:
                    nxt = 4
                logits[i, -1, nxt] = 10.0
            return SimpleNamespace(logits=logits)

    texts, metas = er._generate_custom_exact_batch(
        model=_LoopModel(),
        tokenizer=_FakeTok(),
        prompt_id_list=[[4, 4]],
        max_new_tokens=20,
        max_think_tokens=3,
        max_seq_len=64,
        num_loops=None,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
        collect_meta=True,
    )
    assert texts[0].startswith("<think>xxx</think>\n42")
    assert metas[0]["forced_close"] is True
    assert metas[0]["hit_stop"] is True
    assert metas[0]["gen_len"] > 0


def test_voting_hygiene_aligns_with_single_sample_salvage():
    items = [er.ReasoningItem(task="gsm8k", item_id="0", prompt="q", target="42")]
    rounds = [
        ["<think>unclosed reasoning #### 42"],  # salvaged like single-sample extraction
        ["<think>unclosed without answer"],
        ["<think>clean #### 42</think>\n#### 42"],
    ]
    votes = er.vote_sampled_answers("gsm8k", items, rounds)
    assert votes[0]["pred"] == "42"
    assert votes[0]["n_valid"] == 2
    assert votes[0]["n_filtered"] == 1


def test_self_consistency_pass_at_k_and_mcnemar_preds(tmp_path: Path):
    items = [
        er.ReasoningItem(task="gsm8k", item_id="i0", prompt="q0", target="42"),
        er.ReasoningItem(task="gsm8k", item_id="i1", prompt="q1", target="7"),
    ]
    rounds = [
        ["#### 42", "#### 7"],
        ["#### 1", "#### 7"],
        ["#### 2", "#### 7"],
    ]
    res = er.score_task_outputs_self_consistency(
        "gsm8k", items, rounds, 1.0, save_preds=True
    )
    assert res["pass_at_1"] == pytest.approx((1 / 3 + 1.0) / 2)
    assert res["pass_at_k"] == pytest.approx(1.0)
    assert res["pass_at_k_by_k"]["2"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert res["per_round_acc"] == [pytest.approx(1.0), pytest.approx(0.5), pytest.approx(0.5)]
    assert res["maj@k"] == res["maj_at_k"] == res["acc"]
    preds = res["predictions"]
    assert preds[0]["task"] == "gsm8k" and preds[0]["idx"] == 0 and preds[0]["gold"] == "42"

    # eval_probes McNemar handles reasoning preds and the summary JSON format
    res_b = er.score_task_outputs_self_consistency(
        "gsm8k", items, [["#### 42", "#### 7"], ["#### 42", "#### 7"], ["#### 42", "#### 7"]],
        1.0, save_preds=True,
    )
    res_c = er.score_task_outputs_self_consistency(
        "gsm8k", items, [["#### 1", "#### 7"], ["#### 1", "#### 7"], ["#### 1", "#### 7"]],
        1.0, save_preds=True,
    )
    m = eval_probes.mcnemar_compare_preds(res_b["predictions"], res_c["predictions"])
    assert m["n"] == 2 and m["b"] == 1 and m["c"] == 0
    summary_path = tmp_path / "reasoning_summary.json"
    summary_path.write_text(
        json.dumps({"runs": [{"tasks": [{"task": "gsm8k", "predictions": res_b["predictions"]}]}]}),
        encoding="utf-8",
    )
    loaded = eval_probes.load_preds_jsonl(str(summary_path))
    assert len(loaded) == 2 and loaded[0]["task"] == "gsm8k" and loaded[0]["gold"] == "42"
    m2 = eval_probes.mcnemar_compare_preds(loaded, res_c["predictions"])
    assert m2["n"] == 2 and m2["b"] == 1 and m2["c"] == 0


# ---------------------------------------------------------------------------
# P1-23 / P1-32 / P2-7: loopcd mid, supervised anchor, eval_mc summary
# ---------------------------------------------------------------------------


def test_resolve_early_loop_mid_and_supervised():
    assert eval_probes.resolve_early_loop("mid", 4) == 3
    assert eval_probes.resolve_early_loop("mid", 6) == 4
    assert eval_probes.resolve_early_loop(1, 4, "mid") == 3
    assert eval_probes.resolve_early_loop(1, 4, "supervised") == 2
    assert eval_probes.resolve_early_loop(1, 2, "supervised") == 1
    assert eval_probes.parse_early_loop_spec("mid") == "mid"
    assert eval_probes.parse_early_loop_spec("2") == 2


def test_cli_accepts_mid_and_adaptive_flags():
    a = eval_mc.parse_args(["--loopcd-early-loop", "mid", "--loopcd-anchor", "supervised"])
    assert a.loopcd_early_loop == "mid" and a.loopcd_anchor == "supervised"
    r = er.parse_args(["--loopcd-early-loop", "mid"])
    assert r.loopcd_early_loop == "mid"
    s = eval_chat_smoke.parse_args(["--checkpoint", "x.pt", "--loopcd-early-loop", "mid"])
    assert s.loopcd_early_loop == "mid"
    c = chat.parse_args(["--checkpoint", "x.pt", "--loopcd-early-loop", "mid",
                         "--loopcd-adaptive", "--loopcd-mode", "logits"])
    assert c.loopcd_early_loop == "mid" and c.loopcd_adaptive is True


def test_eval_reasoning_save_preds_has_mcnemar_fields():
    items = [er.ReasoningItem(task="svamp", item_id="a", prompt="q", target="42")]
    res = er.score_task_outputs("svamp", items, ["<think>calc</think>\n#### 42"], 0.1,
                                save_preds=True)
    p = res["predictions"][0]
    assert p["task"] == "svamp" and p["idx"] == 0 and p["gold"] == "42"
    assert p["correct"] is True


def test_eval_mc_summary_counters_and_bos_provenance(monkeypatch):
    cfg = SimpleNamespace(
        variant="test", is_looped=False, default_num_loops=1, max_seq_len=64,
        tokenizer_name="fake",
    )
    tok = SimpleNamespace(bos_token_id=None, convert_tokens_to_ids=lambda t: -1,
                          unk_token_id=None)
    monkeypatch.setattr(eval_mc, "load_model_from_checkpoint", lambda p, d: (object(), cfg))
    monkeypatch.setattr(eval_mc, "load_qwen_tokenizer", lambda name: tok)
    monkeypatch.setattr(eval_mc, "count_parameters", lambda m: {
        "backbone_params": 1, "engram_params": 0, "total_params": 1})
    monkeypatch.setattr(eval_mc, "load_mc_task", lambda task, limit=None, bundle_dir=None: [object()])
    monkeypatch.setattr(eval_mc, "_repo_sha", lambda: "deadbeef")
    def fake_eval_task(*args, **kwargs):
        return {
            "task": "piqa", "n": 2, "acc": 0.5, "acc_norm": 0.5, "seconds": 0.1,
            "truncated_count": 1, "unscored_count": 1, "items_fully_unscored": 1,
            "bos_mode": kwargs.get("bos_mode", "off"),
            "bos_effective": False,
            "loopcd_adaptive_requested": False, "loopcd_adaptive_effective": False,
        }
    monkeypatch.setattr(eval_mc, "evaluate_task", fake_eval_task)
    summary = eval_mc.main(["--checkpoint", "fake.pt", "--tasks", "piqa", "--bos", "off"])
    assert summary["bos_mode"] == "off" and summary["bos_effective"] is False
    assert summary["bos_explicit_off"] is True
    assert summary["items_fully_unscored"] == 1
    assert summary["truncated_count"] == 1
    assert summary["unscored_count"] == 1
    assert summary["fully_unscored_fraction"] == pytest.approx(0.5)


def test_eval_mc_ensemble_res_carries_bos_fields():
    run = {
        "num_loops": 4, "acc": 0.5, "acc_norm": 0.5, "seconds": 0.1,
        "truncated_count": 0, "unscored_count": 0, "bos_mode": "off", "bos_effective": False,
        "preds": [{
            "idx": 0, "gold": 0, "pred": 0, "pred_norm": 0,
            "correct": True, "correct_norm": True,
            "loglikelihoods": [-1.0, -2.0], "loglikelihoods_norm": [-1.0, -2.0],
            "scored_choices": [True, True], "truncated_choices": [False, False],
        }],
    }
    res, _ = eval_mc.ensemble_combine_task_preds("piqa", [run], mode="prob")
    assert res["bos_mode"] == "off" and res["bos_effective"] is False
    assert "items_fully_unscored" in res


# ---------------------------------------------------------------------------
# eval_chat_smoke: truncation gate, default 384, sampled check
# ---------------------------------------------------------------------------


def test_chat_smoke_gate_truncation_and_defaults():
    assert eval_chat_smoke.parse_args(["--checkpoint", "x.pt"]).max_new_tokens == 384
    assert eval_chat_smoke.parse_args(["--checkpoint", "x.pt"]).fail_on_truncation is True
    args_off = eval_chat_smoke.parse_args(
        ["--checkpoint", "x.pt", "--no-fail-on-truncation", "--sampled-check", "--sampled-seed", "7"]
    )
    assert args_off.fail_on_truncation is False and args_off.sampled_check is True
    assert args_off.sampled_seed == 7

    s = {"n_truncated": 1, "results": [{
        "id": "x", "category": "casual",
        "turns": [{"assistant": "hello", "is_empty": False, "is_slop": False,
                   "stop_reason": "length"}],
    }]}
    assert eval_chat_smoke.evaluate_chat_gate(s)["passed"] is False
    assert eval_chat_smoke.evaluate_chat_gate(s)["n_truncated"] == 1
    assert eval_chat_smoke.evaluate_chat_gate(s, fail_on_truncation=False)["passed"] is True
    # summary n_truncated without per-turn stop_reason also fails
    s2 = {"n_truncated": 2, "results": [{
        "id": "x", "category": "casual",
        "turns": [{"assistant": "hello", "is_empty": False, "is_slop": False}],
    }]}
    assert eval_chat_smoke.evaluate_chat_gate(s2)["passed"] is False


# ---------------------------------------------------------------------------
# P2-13 / A5 chat sampler + DRY + history trim + max_think + adaptive loopcd
# ---------------------------------------------------------------------------


def _reference_probs(logits, *, temperature, top_p, top_k, min_p):
    scores = logits.float().clone()
    if temperature <= 0:
        return torch.nn.functional.one_hot(scores.argmax(), scores.shape[-1]).float()
    scores = scores / float(temperature)
    if min_p and 0.0 < min_p < 1.0:
        probs_mp = F.softmax(scores, dim=-1)
        max_p = probs_mp.max()
        scores = scores.masked_fill(probs_mp < min_p * max_p, float("-inf"))
    if top_k and 0 < top_k < scores.shape[-1]:
        kth_vals, _ = torch.topk(scores, int(top_k))
        min_val = kth_vals[-1]
        scores = scores.masked_fill(scores < min_val, float("-inf"))
    if top_p and 0.0 < top_p < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True)
        probs = F.softmax(sorted_scores, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > float(top_p)
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_scores = sorted_scores.masked_fill(remove_mask, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_idx, sorted_scores)
    return F.softmax(scores, dim=-1)


def test_chat_sampler_localized_parity_and_no_full_sort(monkeypatch):
    torch.manual_seed(0)
    logits = torch.randn(64) * 2.0
    kw = dict(temperature=0.8, top_p=0.75, top_k=8, min_p=0.05)
    captured = []
    real_multinomial = torch.multinomial
    def fake_multinomial(probs, *args, **kwargs):
        captured.append(probs.detach().clone())
        return torch.argmax(probs).reshape(1)
    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    sort_shapes = []
    real_sort = torch.sort
    def spy_sort(t, *args, **kwargs):
        sort_shapes.append(tuple(t.shape))
        return real_sort(t, *args, **kwargs)
    monkeypatch.setattr(torch, "sort", spy_sort)
    _ = chat.sample_next_token(logits, **kw)
    monkeypatch.setattr(torch, "multinomial", real_multinomial)
    monkeypatch.setattr(torch, "sort", real_sort)
    got = captured[0]
    expected = _reference_probs(logits, temperature=0.8, top_p=0.75, top_k=8, min_p=0.05)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    # when top_k > 0, no full-vocab sort (the only sort is on the top-k slice)
    assert sort_shapes and all(s[-1] <= 8 for s in sort_shapes), sort_shapes


def test_chat_batch_sampler_matches_per_row_reference(monkeypatch):
    torch.manual_seed(1)
    logits = torch.randn(3, 32)
    kw = dict(temperature=0.8, top_p=0.8, top_k=5, min_p=0.05)
    captured = []
    def fake_multinomial(probs, *args, **kwargs):
        captured.append(probs.detach().clone())
        return probs.argmax(dim=-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    got = chat.sample_next_token_batch(logits, **kw)
    batch_probs = captured[0]
    expected = [chat.sample_next_token(row, **kw) for row in logits]
    row_probs = captured[1:]
    assert got == expected
    for i in range(3):
        ref = _reference_probs(logits[i], temperature=0.8, top_p=0.8, top_k=5, min_p=0.05)
        torch.testing.assert_close(batch_probs[i], ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(row_probs[i].reshape(-1), ref, rtol=1e-5, atol=1e-6)


def test_apply_dry_penalty_matches_quadratic_reference():
    def ref(scores, ids, multiplier, base, allowed_length, range_limit):
        seq = list(ids[-max(1, int(range_limit)):])
        n_seq = len(seq)
        if n_seq < 2:
            return scores
        last_tok = seq[-1]
        min_len = max(1, int(allowed_length))
        max_match = {}
        for i in range(n_seq - 2, -1, -1):
            if seq[i] != last_tok:
                continue
            next_tok = seq[i + 1]
            match_len = 1
            while i - match_len >= 0 and seq[i - match_len] == seq[n_seq - 1 - match_len]:
                match_len += 1
            if match_len >= min_len:
                max_match[next_tok] = max(max_match.get(next_tok, 0), match_len)
        out = scores.clone()
        for tok, mlen in max_match.items():
            if 0 <= tok < out.shape[-1]:
                out[tok] = out[tok] - multiplier * (base ** min(mlen - min_len, 20))
        return out

    ids = [1, 2, 5, 9, 1, 2, 5, 1, 2, 5]
    scores = torch.randn(20)
    got = chat.apply_dry_penalty(scores.clone(), ids, multiplier=0.8, base=1.75, allowed_length=2)
    exp = ref(scores, ids, 0.8, 1.75, 2, 256)
    torch.testing.assert_close(got, exp)


class _CharTok:
    IM_START = 500
    IM_END = 501
    def __init__(self):
        self.bos_token_id = None
        self.eos_token_id = 0
    def encode(self, text, add_special_tokens=False):
        if text in ("user\n", "assistant\n", "system\n"):
            return [ord(c) for c in text]
        return [ord(c) for c in text]
    def convert_tokens_to_ids(self, tok):
        return self.unk_token_id if hasattr(self, "unk_token_id") else -1
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) if 0 <= i < 0x110000 else "" for i in ids)


def test_chat_history_trim_drops_whole_pairs_no_orphan_assistant():
    tok = _CharTok()
    msgs = [
        {"role": "user", "content": "u0 " * 20},
        {"role": "assistant", "content": "a0 " * 20},
        {"role": "user", "content": "u1 " * 20},
        {"role": "assistant", "content": "a1 " * 20},
        {"role": "user", "content": "latest question"},
    ]
    ids = chat.format_chat_prompt_ids(tok, msgs, max_prompt_len=120)
    assert len(ids) <= 120
    # after the leading im_start token, role text must be "user\n", never "assistant\n"
    assert ids[1:5] == [ord(c) for c in "user"]
    # only the latest user turn remains when pairs were dropped
    # explicit structural check: no assistant header precedes the last user turn
    assistant_ids = [ord(c) for c in "assistant\n"]
    user_ids = [ord(c) for c in "user\n"]
    first_user_pos = next(
        i for i in range(len(ids)) if ids[i:i + len(user_ids)] == user_ids
    )
    first_assistant_pos = next(
        (i for i in range(len(ids)) if ids[i:i + len(assistant_ids)] == assistant_ids),
        len(ids),
    )
    assert first_user_pos < first_assistant_pos
    # huge system prompt still fits budget and preserves a valid first role
    msgs2 = [{"role": "user", "content": "hello world"}]
    ids2 = chat.format_chat_prompt_ids(
        tok, msgs2, system_prompt="sys " * 100, max_prompt_len=60
    )
    assert len(ids2) <= 60
    assert ids2[1:7] == [ord(c) for c in "system"]


def test_chat_generation_max_think_tokens_and_config_fields():
    cfg_field = chat.GenerationConfig(max_think_tokens=3)
    assert cfg_field.max_think_tokens == 3
    assert hasattr(chat.GenerationConfig(), "loopcd_adaptive")

    class _Tok:
        eos_token_id = 0
        vocab = {"<eos>": 0, "<|im_end|>": 1, "<|endoftext|>": 2, "<think>": 3,
                 "x": 4, "</think>\n": 5, "42": 6}
        inv = {v: k for k, v in vocab.items()}
        def convert_tokens_to_ids(self, tok):
            return self.vocab.get(tok, -1)
        def encode(self, text, add_special_tokens=False):
            if text == "</think>\n":
                return [5]
            return [self.vocab.get(text, 4)]
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.inv.get(i, "?") for i in ids)

    class _LoopModel(torch.nn.Module):
        def forward(self, input_ids, num_loops=None):
            bsz, seqlen = input_ids.shape
            logits = torch.full((bsz, seqlen, 8), -10.0)
            for i in range(bsz):
                row = input_ids[i].tolist()
                if 5 in row:
                    nxt = 0 if row[-1] == 6 else 6
                elif 3 not in row:
                    nxt = 3
                else:
                    nxt = 4
                logits[i, -1, nxt] = 10.0
            return SimpleNamespace(logits=logits)

    cfg = SimpleNamespace(max_seq_len=64, is_looped=False, default_num_loops=1)
    gen_cfg = chat.GenerationConfig(
        temperature=0.0, repetition_penalty=1.0, max_new_tokens=20,
        max_think_tokens=3, raw=True, stop_ids={0}, cudagraph_decode=False,
    )
    stats = []
    out = "".join(chat.stream_generate(
        _LoopModel(), _Tok(), [4, 4], gen_cfg, cfg, torch.device("cpu"),
        torch.float32, on_stats=stats.append,
    ))
    assert out.startswith("<think>xxx</think>\n42")
    assert stats and stats[0].stop_reason in ("stop", "length")


def test_chat_adaptive_loopcd_wiring_runs_gated_logits():
    class _Tok:
        eos_token_id = 0
        def convert_tokens_to_ids(self, tok):
            return -1
        def encode(self, text, add_special_tokens=False):
            return [1]
        def decode(self, ids, skip_special_tokens=False):
            return "t" * len(ids)

    class _AdaptiveModel(torch.nn.Module):
        use_quad_rbf_head = False
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4, 8))
            self.seen_early_loop = None
        def forward(self, input_ids, num_loops=None, return_logits=False,
                    return_final_hidden=False, loopcd_mode=None,
                    loopcd_early_loop=1, loopcd_alpha=0.0, loopcd_beta=0.0,
                    loopcd_mask_plausibility=False, **kw):
            self.seen_early_loop = loopcd_early_loop
            B, T = input_ids.shape
            h = torch.zeros(B, T, 4)
            eh = torch.ones(B, T, 4)
            return SimpleNamespace(
                final_hidden=h, final_quad_hidden=None,
                loopcd_early_hidden=eh, loopcd_early_quad=None,
                logits=None,
            )
        def _project_logits_from_emb(self, h, q=None):
            return h @ self.w

    model = _AdaptiveModel()
    cfg = SimpleNamespace(max_seq_len=32, is_looped=True, default_num_loops=4, max_loops=8)
    gen_cfg = chat.GenerationConfig(
        temperature=0.0, max_new_tokens=2, repetition_penalty=1.0, num_loops=4,
        raw=True, stop_ids={99}, loopcd_mode="logits", loopcd_alpha=0.5,
        loopcd_adaptive=True, loopcd_tau=0.3, loopcd_early_loop="mid",
        loopcd_anchor="auto", cudagraph_decode=False,
    )
    out = "".join(chat.stream_generate(
        model, _Tok(), [1, 1, 1], gen_cfg, cfg, torch.device("cpu"), torch.float32
    ))
    assert out == "tt"
    assert model.seen_early_loop == 3  # mid anchor at R=4 -> 1-based 3
    # adaptive requires logits mode
    bad_cfg = chat.GenerationConfig(
        temperature=0.0, max_new_tokens=1, num_loops=4, raw=True, stop_ids={99},
        loopcd_mode="hidden_ortho", loopcd_adaptive=True, cudagraph_decode=False,
    )
    with pytest.raises(ValueError, match="loopcd_adaptive"):
        list(chat.stream_generate(
            model, _Tok(), [1, 1], bad_cfg, cfg, torch.device("cpu"), torch.float32
        ))
