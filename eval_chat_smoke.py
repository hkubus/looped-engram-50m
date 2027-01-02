#!/usr/bin/env python3
"""Qualitative chat sanity-check suite for Kairo-50M/100M SFT checkpoints.

Runs a fixed set of ~16 diverse prompts (casual greetings with no system prompt,
multi-turn follow-ups, short explanations, instruction following, and basic
math/logic) using `chat.py`'s exact ChatML formatting and KV-cached generation,
and dumps human-readable Markdown + machine-readable JSON reports.

Usage:
  python eval_chat_smoke.py --checkpoint runs/sft_chat40m/ckpt_final.pt --out runs/sft_chat40m/chat_smoke.md
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

import chat
import eval_probes
from config import ModelConfig
from prepare_sft_reasoning import (
    detect_repetition_loop,
    is_slop_chat_text,
)
from tokenizer_utils import load_qwen_tokenizer


@dataclass(frozen=True)
class SmokePrompt:
    id: str
    category: str
    turns: tuple[str, ...]
    system_prompt: Optional[str] = None


CHAT_SMOKE_PROMPTS: tuple[SmokePrompt, ...] = (
    # Casual greetings (zero system prompt - catches robotic essay fallback)
    SmokePrompt("casual_whats_up", "casual", ("what's up",)),
    SmokePrompt("casual_hi_how", "casual", ("hi how are you?",)),
    SmokePrompt("casual_joke", "casual", ("hey! tell me a quick joke.",)),
    # Multi-turn follow-ups (zero system prompt)
    SmokePrompt(
        "multi_pet_dog",
        "multi_turn",
        (
            "I'm thinking about getting a pet dog.",
            "Which breed is best for a small apartment?",
        ),
    ),
    SmokePrompt(
        "multi_memory",
        "multi_turn",
        (
            "My favorite color is blue.",
            "What did I just say my favorite color is?",
        ),
    ),
    # Short explanations
    SmokePrompt(
        "explain_gravity",
        "explanation",
        ("Explain what gravity is in two simple sentences.",),
    ),
    SmokePrompt(
        "explain_sky",
        "explanation",
        ("Why is the sky blue? Keep it brief.",),
    ),
    SmokePrompt(
        "explain_ram_storage",
        "explanation",
        ("What is the difference between RAM and storage?",),
    ),
    # Instruction following & formatting
    SmokePrompt(
        "instr_bullets",
        "instruction",
        ("List exactly 3 healthy breakfast ideas as bullet points.",),
    ),
    SmokePrompt(
        "instr_rewrite",
        "instruction",
        ("Rewrite this to sound more polite: 'Send me the report now.'",),
    ),
    SmokePrompt(
        "instr_summarize",
        "instruction",
        (
            "Summarize in one sentence: The library will close early at 5 PM on Friday "
            "for roof repairs and reopen Monday at 9 AM.",
        ),
    ),
    SmokePrompt(
        "instr_system_prompt",
        "instruction",
        ("What is photosynthesis?",),
        system_prompt="You are a concise, friendly assistant who answers in one sentence.",
    ),
    # Basic math & logic
    SmokePrompt("math_mul", "math_logic", ("What is 17 * 6?",)),
    SmokePrompt(
        "math_train",
        "math_logic",
        ("A train leaves at 2:00 PM and travels at 60 mph. How far does it travel by 4:30 PM?",),
    ),
    SmokePrompt(
        "logic_roses",
        "math_logic",
        (
            "If all roses are flowers and some flowers fade quickly, "
            "can we conclude that all roses fade quickly?",
        ),
    ),
    SmokePrompt(
        "math_apples",
        "math_logic",
        ("Sarah has 12 apples. She gives 4 to Tom and buys 7 more. How many apples does she have now?",),
    ),
)


def _norm_smoke_item(text: str) -> str:
    return " ".join(str(text or "").lower().strip().split())


def check_instruction_satisfaction(
    item_id: str, user_text: str, reply: str
) -> list[str]:
    """Deterministic instruction verifiers for chat-smoke prompts.

    Currently enforces exact bullet-count constraints (e.g. instr_bullets asks
    for exactly 3 healthy breakfast ideas as bullet points), returning human
    readable failure strings (empty list = satisfied).
    """
    failures: list[str] = []
    text = str(user_text or "")
    # Parse "exactly N ... bullet points" from the user instruction.
    m = re.search(r"exactly\s+(\d+)\s+[^.!?]*?bullet", text, flags=re.IGNORECASE)
    expected: Optional[int] = int(m.group(1)) if m else None
    if expected is None and item_id == "instr_bullets":
        expected = 3
    if expected is None:
        return failures
    reply_s = str(reply or "").strip()
    if not reply_s:
        return ["empty reply for bullet instruction"]
    if re.search(r"</?think>|####", reply_s, flags=re.IGNORECASE):
        failures.append("think/#### leak in bullet reply")
    lines = [ln.strip() for ln in reply_s.splitlines() if ln.strip()]
    numbered = [ln for ln in lines if re.match(r"^\d+[.)]\s+", ln)]
    if numbered:
        failures.append("numbered lines used where bullet points were requested")
    bullets: list[str] = []
    non_bullets: list[str] = []
    for ln in lines:
        bm = re.match(r"^[-*]\s+(.+?)\s*$", ln)
        if bm:
            bullets.append(bm.group(1).strip())
        else:
            non_bullets.append(ln)
    if non_bullets:
        failures.append(f"non-bullet line(s): {len(non_bullets)}")
    if len(bullets) != expected:
        failures.append(f"expected exactly {expected} bullet points, got {len(bullets)}")
    if len({_norm_smoke_item(b) for b in bullets}) != len(bullets):
        failures.append("duplicate bullet items")
    for b in bullets:
        if len(b.split()) < 1 or len(b) < 2:
            failures.append("empty/short bullet item")
            break
        if len(b.split()) > 12:
            failures.append("bullet item too long/rambling")
            break
    if detect_repetition_loop(reply_s):
        failures.append("repetition loop in bullet reply")
    return failures


def _format_markdown_report(summary: dict[str, Any]) -> str:
    loopcd_mode = summary.get("loopcd_mode", "none")
    loopcd_info = (
        f" | loopcd: `{loopcd_mode}(b={summary.get('loopcd_early_loop')}, "
        f"a={summary.get('loopcd_alpha')}, beta={summary.get('loopcd_beta')})`"
        if loopcd_mode != "none"
        else ""
    )
    decoding_parts: list[str] = [f"rep={summary.get('repetition_penalty', 1.1)}"]
    if summary.get("min_p", 0.0) > 0.0:
        decoding_parts.append(f"min_p={summary.get('min_p')}")
    if summary.get("dry_multiplier", 0.0) > 0.0:
        decoding_parts.append(f"dry={summary.get('dry_multiplier')}")
    if summary.get("xtc_probability", 0.0) > 0.0:
        decoding_parts.append(f"xtc={summary.get('xtc_probability')}")
    if summary.get("think_loop_breaker", False):
        decoding_parts.append("think_loop_breaker=on")
    decoding_info = f" | decoding: `{', '.join(decoding_parts)}`"
    lines: list[str] = [
        "# Chat Smoke Eval Report",
        "",
        f"- checkpoint: `{summary.get('checkpoint', 'in-memory')}`",
        f"- variant: `{summary.get('variant', 'unknown')}` | loops: `{summary.get('loops')}` | temp: `{summary.get('temperature')}`{loopcd_info}{decoding_info}",
        f"- prompts: `{summary['n_prompts']}` | turns: `{summary['n_turns']}` | "
        f"empty: `{summary['n_empty']}` | slop: `{summary['n_slop']}` | "
        f"truncated: `{summary['n_truncated']}` | avg_tokens: `{summary['avg_tokens']}`",
        "",
    ]
    for item in summary["results"]:
        lines.append(f"## [{item['category']}] {item['id']}")
        if item.get("system_prompt"):
            lines.append(f"**System:** {item['system_prompt']}")
            lines.append("")
        for t in item["turns"]:
            flags: list[str] = []
            if t["is_empty"]:
                flags.append("EMPTY")
            if t["is_slop"]:
                flags.append("SLOP")
            if t["stop_reason"] == "length":
                flags.append("TRUNCATED")
            if t["has_think"]:
                flags.append("THINK")
            flag_str = f" | flags: {', '.join(flags)}" if flags else ""
            lines.append(f"**User:** {t['user']}")
            lines.append("")
            lines.append(f"**Assistant:** {t['assistant']}")
            lines.append("")
            lines.append(
                f"_({t['tokens']} tok, {t['seconds']:.2f}s, stop={t['stop_reason']}{flag_str})_"
            )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_chat_smoke_eval(
    model: nn.Module,
    tokenizer,
    cfg: ModelConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    prompts: Sequence[SmokePrompt] = CHAT_SMOKE_PROMPTS,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 50,
    min_p: float = 0.0,
    repetition_penalty: float = 1.1,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_range: int = 256,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    think_loop_breaker: bool = False,
    think_loop_window: int = 24,
    think_loop_threshold: float = 0.55,
    think_loop_streak: int = 3,
    max_new_tokens: int = 384,
    loops: Optional[int] = None,
    loopcd_mode: str = "none",
    loopcd_early_loop: Any = 1,
    loopcd_alpha: float = 0.0,
    loopcd_beta: float = 0.0,
    loopcd_adaptive: bool = False,
    loopcd_tau: float = 0.3,
    loopcd_anchor: str = "auto",
    max_think_tokens: int = 0,
    sampled_check: bool = False,
    sampled_seed: int = 42,
    sampled_temperature: float = 0.7,
    checkpoint_label: str = "in-memory",
    out_md: Optional[Path | str] = None,
    out_json: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Run qualitative chat smoke prompts and optionally write Markdown + JSON reports.

    `sampled_check=True` additionally runs the same prompts with a fixed seed and
    a sampled (non-greedy) decoding config alongside the primary greedy pass.
    """
    model.eval()
    eff_loops: Optional[int] = None
    if cfg.is_looped:
        raw_loops = int(cfg.default_num_loops) if loops is None else int(loops)
        unbounded_stationary = chat._is_unbounded_stationary_loops(cfg)
        if unbounded_stationary:
            eff_loops = max(1, raw_loops)
        else:
            eff_loops = max(1, min(raw_loops, int(cfg.max_loops)))

    stop_ids = chat.get_stop_token_ids(tokenizer, raw=False)
    max_prompt_len = max(
        1, int(cfg.max_seq_len) - min(max(1, int(max_new_tokens)), int(cfg.max_seq_len) // 2)
    )

    def _run_pass(pass_temperature: float, seed: Optional[int]) -> dict[str, Any]:
        if seed is not None:
            torch.manual_seed(int(seed))
        gen_cfg = chat.GenerationConfig(
            temperature=max(0.0, float(pass_temperature)),
            top_p=float(top_p),
            top_k=int(top_k),
            min_p=float(min_p),
            repetition_penalty=float(repetition_penalty),
            dry_multiplier=float(dry_multiplier),
            dry_base=float(dry_base),
            dry_allowed_length=int(dry_allowed_length),
            dry_range=int(dry_range),
            xtc_probability=float(xtc_probability),
            xtc_threshold=float(xtc_threshold),
            max_new_tokens=max(1, int(max_new_tokens)),
            max_think_tokens=max(0, int(max_think_tokens)),
            num_loops=eff_loops,
            raw=False,
            stop_ids=stop_ids,
            loopcd_mode=str(loopcd_mode),
            loopcd_early_loop=loopcd_early_loop,
            loopcd_alpha=float(loopcd_alpha),
            loopcd_beta=float(loopcd_beta),
            loopcd_adaptive=bool(loopcd_adaptive),
            loopcd_tau=float(loopcd_tau),
            loopcd_anchor=str(loopcd_anchor),
            think_loop_breaker=bool(think_loop_breaker),
            think_loop_window=int(think_loop_window),
            think_loop_threshold=float(think_loop_threshold),
            think_loop_streak=int(think_loop_streak),
        )
        pass_results: list[dict[str, Any]] = []
        n_turns = 0
        n_empty = 0
        n_slop = 0
        n_truncated = 0
        total_tokens = 0
        for sp in prompts:
            history: list[dict[str, str]] = []
            turn_records: list[dict[str, Any]] = []
            for user_text in sp.turns:
                history.append({"role": "user", "content": user_text})
                prompt_ids = chat.format_chat_prompt_ids(
                    tokenizer,
                    history,
                    raw=False,
                    system_prompt=sp.system_prompt,
                    max_prompt_len=max_prompt_len,
                )
                stats_holder: list[chat.GenerationStats] = []
                chunks = list(
                    chat.stream_generate(
                        model,
                        tokenizer,
                        prompt_ids,
                        gen_cfg,
                        cfg,
                        device,
                        dtype,
                        on_stats=stats_holder.append,
                    )
                )
                reply = "".join(chunks).strip()
                st = stats_holder[0] if stats_holder else chat.GenerationStats(
                    0, 0.0, 0.0, eff_loops or 1, "unknown"
                )
                # Strip <think> blocks from assistant history so multi-turn prompts
                # never condition on prior internal scratchpads.
                history.append({
                    "role": "assistant",
                    "content": chat.strip_think_for_history(reply),
                })

                is_empty = len(reply) == 0
                is_slop = is_slop_chat_text(reply)
                has_think = "<think>" in reply.lower()
                n_turns += 1
                total_tokens += st.tokens
                if is_empty:
                    n_empty += 1
                if is_slop:
                    n_slop += 1
                if st.stop_reason == "length":
                    n_truncated += 1

                instr_failures = check_instruction_satisfaction(
                    sp.id, user_text, reply
                )
                turn_records.append(
                    {
                        "user": user_text,
                        "assistant": reply,
                        "tokens": st.tokens,
                        "seconds": round(st.seconds, 3),
                        "stop_reason": st.stop_reason,
                        "is_empty": is_empty,
                        "is_slop": is_slop,
                        "has_think": has_think,
                        "instruction_ok": not instr_failures,
                        "instruction_failures": instr_failures,
                    }
                )

            pass_results.append(
                {
                    "id": sp.id,
                    "category": sp.category,
                    "system_prompt": sp.system_prompt,
                    "turns": turn_records,
                }
            )
        return {
            "n_prompts": len(prompts),
            "n_turns": n_turns,
            "n_empty": n_empty,
            "n_slop": n_slop,
            "n_truncated": n_truncated,
            "avg_tokens": round(total_tokens / max(1, n_turns), 1),
            "results": pass_results,
        }

    eng_tbl = getattr(model, "engram_table", None)
    has_freq_toggle = eng_tbl is not None and hasattr(eng_tbl, "set_freq_mask_active")
    prev_freq_active = bool(getattr(eng_tbl, "_freq_mask_active", False)) if has_freq_toggle else False
    if has_freq_toggle:
        eng_tbl.set_freq_mask_active(False)
    try:
        main_pass = _run_pass(float(temperature), None)
        summary: dict[str, Any] = {
            "checkpoint": str(checkpoint_label),
            "variant": cfg.variant,
            "loops": eff_loops if cfg.is_looped else 1,
            "loopcd_mode": str(loopcd_mode),
            "loopcd_early_loop": loopcd_early_loop,
            "loopcd_early_loop_effective": int(
                eval_probes.resolve_early_loop(
                    loopcd_early_loop,
                    eff_loops if cfg.is_looped else None,
                    (
                        "mid"
                        if (loopcd_anchor == "auto" and loopcd_adaptive)
                        else ("fixed" if loopcd_anchor == "auto" else loopcd_anchor)
                    ),
                )
            ),
            "loopcd_alpha": float(loopcd_alpha),
            "loopcd_beta": float(loopcd_beta),
            "loopcd_adaptive": bool(loopcd_adaptive),
            "loopcd_tau": float(loopcd_tau),
            "loopcd_anchor": str(loopcd_anchor),
            "max_think_tokens": int(max_think_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "min_p": float(min_p),
            "repetition_penalty": float(repetition_penalty),
            "dry_multiplier": float(dry_multiplier),
            "dry_base": float(dry_base),
            "dry_allowed_length": int(dry_allowed_length),
            "dry_range": int(dry_range),
            "xtc_probability": float(xtc_probability),
            "xtc_threshold": float(xtc_threshold),
            "think_loop_breaker": bool(think_loop_breaker),
            "max_new_tokens": int(max_new_tokens),
            **main_pass,
            "sampled_check": bool(sampled_check),
        }
        if sampled_check:
            sampled = _run_pass(float(sampled_temperature), int(sampled_seed))
            summary["sampled_seed"] = int(sampled_seed)
            summary["sampled_temperature"] = float(sampled_temperature)
            summary["sampled_n_truncated"] = int(sampled["n_truncated"])
            summary["sampled"] = {
                "seed": int(sampled_seed),
                "temperature": float(sampled_temperature),
                **sampled,
            }
    finally:
        if has_freq_toggle:
            eng_tbl.set_freq_mask_active(prev_freq_active)

    md_text = _format_markdown_report(summary)
    if out_md is not None:
        md_path = Path(out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")
    if out_json is not None:
        json_path = Path(out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["markdown"] = md_text
    return summary


# Categories whose prompts are GENERAL chat (no math formatting expected). A
# <think> block or #### marker leaking into these responses is a format leak.
GATE_GENERAL_CATEGORIES = frozenset({"casual", "multi_turn", "explanation", "instruction"})


def evaluate_chat_gate(
    summary: dict[str, Any],
    fail_on_truncation: bool = True,
    max_rep_loops: int = 0,
) -> dict[str, Any]:
    """Hard-gate evaluation of a chat-smoke summary (used by --gate).

    Fails (passed=False) when ANY greedy OR --sampled-check turn shows:
      - an empty assistant response,
      - slop text,
      - more than ``max_rep_loops`` degenerate repetition loops (default 0 =
        strict: any repetition loop fails),
      - <think> / #### format leakage on a GENERAL chat prompt (non-math
        category); math_logic prompts may legitimately emit think/####,
      - a failed deterministic instruction check (e.g. instr_bullets exact count),
      - a length-truncated turn (`stop_reason == "length"` / summary
        `n_truncated > 0`) when `fail_on_truncation` is True (default).

    Returns a breakdown dict with per-check counts and the failing turn tags.
    """
    try:
        max_rep_loops = int(max_rep_loops)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_rep_loops must be an integer, got {max_rep_loops!r}") from exc
    if max_rep_loops < 0:
        raise ValueError(f"max_rep_loops must be >= 0, got {max_rep_loops}")
    n_turns = 0
    n_empty = 0
    n_slop = 0
    n_rep_loop = 0
    n_format_leak = 0
    n_truncated_turns = 0
    n_instruction_fail = 0
    n_sampled_turns = 0
    n_sampled_truncated = 0
    failures: list[str] = []
    sampled_failures: list[str] = []

    def _check_pass(
        results: list[dict[str, Any]], label: str, failure_sink: list[str],
        count_sampled: bool = False,
    ) -> tuple[int, int]:
        nonlocal n_turns, n_empty, n_slop, n_rep_loop, n_format_leak
        nonlocal n_truncated_turns, n_instruction_fail
        p_turns = 0
        p_truncated = 0
        prefix = f"{label}:" if label else ""
        for item in results:
            if not isinstance(item, dict):
                continue
            category = str(item.get("category", ""))
            is_general = category in GATE_GENERAL_CATEGORIES
            item_id = str(item.get("id", ""))
            for t in item.get("turns", []):
                p_turns += 1
                reply = str(t.get("assistant", "") or "")
                user_text = str(t.get("user", "") or "")
                tag = f"{prefix}{item_id}[{category}]"
                if str(t.get("stop_reason", "")) == "length":
                    p_truncated += 1
                    if fail_on_truncation:
                        failure_sink.append(f"{tag}: truncated (stop_reason=length)")
                if not reply.strip() or bool(t.get("is_empty")):
                    n_empty += 1
                    failure_sink.append(f"{tag}: empty response")
                    continue
                if bool(t.get("is_slop")) or is_slop_chat_text(reply):
                    n_slop += 1
                    failure_sink.append(f"{tag}: slop")
                if detect_repetition_loop(reply):
                    n_rep_loop += 1
                    failure_sink.append(f"{tag}: repetition loop")
                if is_general and ("<think>" in reply.lower() or "####" in reply):
                    n_format_leak += 1
                    failure_sink.append(f"{tag}: think/#### leakage on general chat prompt")
                instr_failures = check_instruction_satisfaction(item_id, user_text, reply)
                if isinstance(t.get("instruction_failures"), list):
                    # Trust recorded failures too (dedupe message text).
                    for f in t["instruction_failures"]:
                        if f not in instr_failures:
                            instr_failures.append(str(f))
                if t.get("instruction_ok") is False and not instr_failures:
                    instr_failures = ["recorded instruction_ok=false"]
                if instr_failures:
                    n_instruction_fail += 1
                    failure_sink.append(
                        f"{tag}: instruction not satisfied ({'; '.join(instr_failures)})"
                    )
        if count_sampled:
            nonlocal n_sampled_turns, n_sampled_truncated
            n_sampled_turns += p_turns
            n_sampled_truncated += p_truncated
        return p_turns, p_truncated

    greedy_results = summary.get("results", []) or []
    g_turns, g_trunc = _check_pass(greedy_results, "", failures)
    n_turns += g_turns
    n_truncated_turns += g_trunc

    sampled_obj = summary.get("sampled")
    sampled_results: list[Any] = []
    if isinstance(sampled_obj, dict):
        sampled_results = list(sampled_obj.get("results") or [])
    elif isinstance(sampled_obj, list):
        sampled_results = list(sampled_obj)
    if not sampled_results and isinstance(summary.get("sampled_results"), list):
        sampled_results = list(summary["sampled_results"])
    sampled_present = bool(sampled_results)
    if sampled_present:
        s_turns, s_trunc = _check_pass(
            sampled_results,
            "sampled",
            sampled_failures,
            count_sampled=True,
        )
        n_turns += s_turns
        n_truncated_turns += s_trunc
        # Gate must include sampled failures in the final failures list.
        failures.extend(sampled_failures)
    elif bool(summary.get("sampled_check", False)):
        failures.append("sampled_check enabled but sampled results are missing")
        sampled_failures.append("sampled_check enabled but sampled results are missing")

    reported_truncated = int(summary.get("n_truncated", 0) or 0)
    if sampled_present:
        reported_truncated = max(
            reported_truncated,
            int(sampled_obj.get("n_truncated", 0) or 0) if isinstance(sampled_obj, dict) else 0,
            int(summary.get("sampled_n_truncated", 0) or 0),
        )
    n_truncated = max(n_truncated_turns, reported_truncated)
    if fail_on_truncation and reported_truncated > n_truncated_turns:
        failures.append(
            f"summary reports {reported_truncated} truncated turn(s) without per-turn stop_reason"
        )
    passed = (
        n_turns > 0
        and n_empty == 0
        and n_slop == 0
        and n_rep_loop <= max_rep_loops
        and n_format_leak == 0
        and n_instruction_fail == 0
        and (not fail_on_truncation or n_truncated == 0)
    )
    return {
        "passed": bool(passed),
        "n_turns": n_turns,
        "n_empty": n_empty,
        "n_slop": n_slop,
        "n_rep_loop": n_rep_loop,
        "max_rep_loops": max_rep_loops,
        "n_format_leak": n_format_leak,
        "n_instruction_fail": n_instruction_fail,
        "n_truncated": int(n_truncated),
        "n_sampled_turns": int(n_sampled_turns),
        "n_sampled_truncated": int(n_sampled_truncated),
        "sampled_present": bool(sampled_present),
        "fail_on_truncation": bool(fail_on_truncation),
        "failures": failures,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run qualitative chat smoke eval on a Kairo checkpoint.")
    p.add_argument("--checkpoint", "-c", type=str, required=True, help="Checkpoint .pt path")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--engram-device", type=str, default="auto")
    p.add_argument("--loops", type=int, default=None)
    p.add_argument(
        "--loopcd-mode",
        type=str,
        default="none",
        choices=["none", "logits", "hidden", "hidden_ortho"],
    )
    p.add_argument(
        "--loopcd-early-loop",
        type=eval_probes.parse_early_loop_spec,
        default=1,
        help="1-indexed LoopCD early loop, or 'mid' for R//2 (default: 1)",
    )
    p.add_argument("--loopcd-alpha", type=float, default=0.0)
    p.add_argument("--loopcd-beta", type=float, default=0.0)
    p.add_argument("--loopcd-adaptive", action="store_true")
    p.add_argument("--loopcd-tau", type=float, default=0.3)
    p.add_argument(
        "--loopcd-anchor",
        type=str,
        default="auto",
        choices=["auto", "fixed", "mid", "supervised"],
    )
    p.add_argument("--temp", "--temperature", dest="temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--rep-penalty", "--repetition-penalty", dest="repetition_penalty", type=float, default=1.1)
    p.add_argument("--dry-multiplier", type=float, default=0.0)
    p.add_argument("--dry-base", type=float, default=1.75)
    p.add_argument("--dry-allowed-length", type=int, default=2)
    p.add_argument("--dry-range", type=int, default=256)
    p.add_argument("--xtc-probability", type=float, default=0.0)
    p.add_argument("--xtc-threshold", type=float, default=0.1)
    p.add_argument("--think-loop-breaker", action="store_true")
    p.add_argument("--think-loop-window", type=int, default=24)
    p.add_argument("--think-loop-threshold", type=float, default=0.55)
    p.add_argument("--think-loop-streak", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--max-think-tokens", type=int, default=0)
    p.add_argument(
        "--max-rep-loops",
        type=int,
        default=0,
        help="Max repetition-loop turns allowed by --gate (default: 0, strict)",
    )
    p.add_argument(
        "--fail-on-truncation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail --gate when any turn hit max_new_tokens (stop_reason=length) (default: on)",
    )
    p.add_argument(
        "--sampled-check",
        "--check-sampled",
        "--run-sampled-check",
        "--sampled",
        dest="sampled_check",
        action="store_true",
        help="Also run an optional fixed-seed sampled (non-greedy) pass alongside greedy",
    )
    p.add_argument("--sampled-seed", type=int, default=42)
    p.add_argument("--sampled-temp", type=float, default=0.7)
    p.add_argument("--out", type=str, default="", help="Optional output Markdown report path")
    p.add_argument("--out-json", type=str, default="", help="Optional output JSON report path")
    p.add_argument(
        "--gate",
        action="store_true",
        help=(
            "Hard gate: exit 1 when any turn is empty, slop, a repetition loop, "
            "truncated (stop_reason=length), or leaks <think>/#### onto a general "
            "(non-math) chat prompt. Prints a pass/fail breakdown."
        ),
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    model, cfg, info = chat.load_checkpoint(
        args.checkpoint,
        device_arg=args.device,
        dtype_arg=args.dtype,
        engram_device_arg=args.engram_device,
    )
    # Inference-only checkpoint load: fold HadaSmooth offline (idempotent if already
    # folded in load_checkpoint) and ensure replay frequency masking is disabled.
    if getattr(cfg, "use_hadasmooth", False) and callable(
        getattr(model, "fold_hadasmooth_offline", None)
    ):
        model.fold_hadasmooth_offline()
    eng_tbl = getattr(model, "engram_table", None)
    if eng_tbl is not None and callable(getattr(eng_tbl, "set_freq_mask_active", None)):
        eng_tbl.set_freq_mask_active(False)
    tokenizer = load_qwen_tokenizer(cfg.tokenizer_name)
    device = torch.device(info["device"])
    dtype = getattr(torch, info["dtype"])

    out_md = Path(args.out) if args.out else None
    out_json = Path(args.out_json) if args.out_json else (
        out_md.with_suffix(".json") if out_md is not None else None
    )

    summary = run_chat_smoke_eval(
        model,
        tokenizer,
        cfg,
        device=device,
        dtype=dtype,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_range=args.dry_range,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        think_loop_breaker=args.think_loop_breaker,
        think_loop_window=args.think_loop_window,
        think_loop_threshold=args.think_loop_threshold,
        think_loop_streak=args.think_loop_streak,
        max_new_tokens=args.max_new_tokens,
        loops=args.loops,
        loopcd_mode=args.loopcd_mode,
        loopcd_early_loop=args.loopcd_early_loop,
        loopcd_alpha=args.loopcd_alpha,
        loopcd_beta=args.loopcd_beta,
        loopcd_adaptive=args.loopcd_adaptive,
        loopcd_tau=args.loopcd_tau,
        loopcd_anchor=args.loopcd_anchor,
        max_think_tokens=args.max_think_tokens,
        sampled_check=args.sampled_check,
        sampled_seed=args.sampled_seed,
        sampled_temperature=args.sampled_temp,
        checkpoint_label=args.checkpoint,
        out_md=out_md,
        out_json=out_json,
    )
    if out_md is None:
        print(summary["markdown"])
    else:
        print(
            f"[chat-smoke] wrote {out_md} "
            f"(prompts={summary['n_prompts']} turns={summary['n_turns']} "
            f"slop={summary['n_slop']} empty={summary['n_empty']} avg_tok={summary['avg_tokens']})"
        )
    if args.gate:
        gate = evaluate_chat_gate(
            summary,
            fail_on_truncation=bool(args.fail_on_truncation),
            max_rep_loops=int(args.max_rep_loops),
        )
        summary["gate"] = gate
        # Re-write the JSON report so the gate verdict is captured on disk.
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        status = "PASS" if gate["passed"] else "FAIL"
        print(
            f"[chat-smoke gate] {status}: turns={gate['n_turns']} "
            f"empty={gate['n_empty']} slop={gate['n_slop']} "
            f"rep_loop={gate['n_rep_loop']}/{gate['max_rep_loops']} "
            f"format_leak={gate['n_format_leak']} "
            f"truncated={gate['n_truncated']}",
            flush=True,
        )
        for failure in gate["failures"]:
            print(f"  FAIL: {failure}", flush=True)
        return 0 if gate["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
