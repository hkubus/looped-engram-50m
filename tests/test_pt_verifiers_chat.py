"""Verifier + chat/decode regression tests for the v3.1 GRPO worktree.

Focused smoke coverage for verifier fail-closed/if_* dispatch, numeric-loop
exemption, chat ThinkLoopBreaker period-13/non-think handling, multi-turn think
stripping, and eval_chat_smoke sampled/instruction gating.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chat  # noqa: E402
import eval_chat_smoke  # noqa: E402
import eval_reasoning as er  # noqa: E402
import reasoning_tasks as rt  # noqa: E402


def test_verifier_if_bullets_and_unknown_fail_closed():
    spec = {"if_spec": {"n_bullets": 3, "min_words": 1, "max_words": 6}}
    ok = "- oatmeal\n- yogurt\n- fruit"
    assert rt.score_grpo_response("if_bullets", ok, "x", options=spec, think_mode="none").correct
    bad = rt.score_grpo_response(
        "if_bullets", "- a\n- b\n- c\n- d", "x", options=spec, think_mode="none"
    )
    assert bad.correct is False
    unknown = rt.score_grpo_response("unknown_task", "some nonempty tail", "x", think_mode="none")
    assert unknown.correct is False and unknown.format_ok is False and unknown.total == 0.0


def test_reward_partial_credit_and_numeric_loop_exemption():
    prompt = er.format_task_prompt(
        "gsm8k", "Maya had 15 apples. She bought 8 more and gave 5 away. How many now?"
    )
    resp = "<think>\n15 + 8 = 23. 23 - 5 = 18.\n</think>\n#### 19"
    rb = rt.score_grpo_response(
        "gsm8k", resp, "18", prompt=prompt, max_partial_credit=0.15, think_mode="none"
    )
    assert rb.partial_credit > 0.0
    num = "9" * 30
    rb_num = rt.score_grpo_response("gsm8k", f"#### {num}", num)
    assert rb_num.loop_detected is False and rb_num.correct is True


def test_chat_think_loop_breaker_period13_and_history_strip():
    breaker = chat.ThinkLoopBreaker(window=24, repeat_threshold=0.55, streak_limit=3)
    assert any(breaker.update(i % 13, in_think=True) for i in range(80))
    non_think = chat.ThinkLoopBreaker(window=24, repeat_threshold=0.55, streak_limit=3)
    assert not any(non_think.update(i % 13, in_think=False) for i in range(80))
    assert chat.strip_think_for_history("<think>scratch</think>\nanswer") == "answer"


def test_eval_chat_smoke_gates_sampled_and_instruction_counts():
    bullets = "- one\n- two\n- three"
    summary = {
        "results": [
            {
                "id": "instr_bullets",
                "category": "instruction",
                "turns": [
                    {
                        "user": "List exactly 3 healthy breakfast ideas as bullet points.",
                        "assistant": bullets,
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
                    "id": "instr_bullets",
                    "category": "instruction",
                    "turns": [
                        {
                            "user": "List exactly 3 healthy breakfast ideas as bullet points.",
                            "assistant": "- one\n- two\n- three\n- four",
                            "stop_reason": "stop",
                            "is_empty": False,
                            "is_slop": False,
                        }
                    ],
                }
            ]
        },
    }
    gate = eval_chat_smoke.evaluate_chat_gate(summary)
    assert gate["passed"] is False
    assert gate["n_instruction_fail"] >= 1


def test_chat_gate_max_rep_loops_default_strict():
    loop_text = "the the the the the the the the the the the the the the the the the"
    s = {"results": [{"id": "loop", "category": "math_logic",
                      "turns": [{"assistant": loop_text, "stop_reason": "stop"}]}]}
    gate = eval_chat_smoke.evaluate_chat_gate(s)
    assert gate["n_rep_loop"] == 1
    assert gate["max_rep_loops"] == 0
    assert gate["passed"] is False
    assert eval_chat_smoke.evaluate_chat_gate(s, max_rep_loops=0)["passed"] is False


def test_chat_gate_max_rep_loops_one_allows_one_rejects_two_and_hard_failures():
    loop_text = "the the the the the the the the the the the the the the the the the"
    one = {"results": [{"id": "loop", "category": "math_logic",
                        "turns": [{"assistant": loop_text, "stop_reason": "stop"}]}]}
    gate_one = eval_chat_smoke.evaluate_chat_gate(one, max_rep_loops=1)
    assert gate_one["n_rep_loop"] == 1 and gate_one["max_rep_loops"] == 1
    assert gate_one["passed"] is True

    two = {"results": [
        {"id": "loop1", "category": "math_logic",
         "turns": [{"assistant": loop_text, "stop_reason": "stop"}]},
        {"id": "loop2", "category": "math_logic",
         "turns": [{"assistant": loop_text, "stop_reason": "stop"}]},
    ]}
    gate_two = eval_chat_smoke.evaluate_chat_gate(two, max_rep_loops=1)
    assert gate_two["n_rep_loop"] == 2 and gate_two["passed"] is False

    empty = {"results": [{"id": "e", "category": "casual",
                          "turns": [{"assistant": "", "stop_reason": "stop", "is_empty": True}]}]}
    assert eval_chat_smoke.evaluate_chat_gate(empty, max_rep_loops=1)["passed"] is False

    slop = {"results": [{"id": "s", "category": "explanation",
                         "turns": [{"assistant": "As an AI language model, I cannot help.",
                                    "stop_reason": "stop", "is_slop": True}]}]}
    gs = eval_chat_smoke.evaluate_chat_gate(slop, max_rep_loops=1)
    assert gs["passed"] is False and gs["n_slop"] == 1

    leak = {"results": [{"id": "l", "category": "casual",
                         "turns": [{"assistant": "<think>hi</think> #### hello",
                                    "stop_reason": "stop"}]}]}
    gl = eval_chat_smoke.evaluate_chat_gate(leak, max_rep_loops=1)
    assert gl["passed"] is False and gl["n_format_leak"] == 1


def test_chat_gate_max_rep_loops_cli_flag():
    args = eval_chat_smoke.parse_args(["--checkpoint", "x.pt", "--gate"])
    assert args.max_rep_loops == 0
    args2 = eval_chat_smoke.parse_args(
        ["--checkpoint", "x.pt", "--gate", "--max-rep-loops", "1"]
    )
    assert args2.max_rep_loops == 1
