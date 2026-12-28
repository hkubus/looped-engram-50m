"""Tests for the Stage 3 quality + safe-merge work (ranks #4, #5, #9).

Covers:
  - scripts/merge_wise_ft.py: engram exclusive-fact retention gate (pass / reject /
    vacuous / disabled), separate engram alpha (--engram-alpha) and engram exemption
    (--keep-engram-from), CLI exit codes, and the --eval-gate promotion helper.
  - scripts/run_stage3_sft.sh: bash syntax (bash -n), --enable-wise-ft flag wiring,
    and a dry-run smoke of the gated merge block with automatic fallback.
  - scripts/prepare_stage3_sft.py: --verify-outcomes filtering with the exact
    eval_reasoning verifiers (wrong / no-pred / no-gold drops + no-GT skips),
    replay full-hygiene revalidation, and replay top-up hitting the exact target
    ratio (plus loud pool-exhausted shortfall).
  - scripts/generate_rft_rollouts.py: multi-turn RFT slice (history kept, final
    turn verified) end-to-end with a stub generator, and replay top-up in run_rft.
  - train_sft.py: weight_decay=0.0 default, --min-lr-ratio validation, cosine
    decay to 0.0, and iterative --ckpt rounds (fresh optimizer/schedule, exact
    weight load, init_from audit trail, merged-checkpoint chaining).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_sft  # noqa: E402
from train import get_lr_multiplier  # noqa: E402

import prepare_stage3_sft as p3  # noqa: E402
import generate_rft_rollouts as rft  # noqa: E402
import merge_wise_ft  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


class _WordTokenizer:
    """Lightweight deterministic word tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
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
        if not ids and "\n" in text:
            ids.append(6)
        return ids


def _tiny_v4_overrides(**extra):
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=250,
    )
    base.update(extra)
    return base


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _chat_row(i: int, source: str = "tulu3") -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"chat question {i}"},
            {"role": "assistant", "content": f"chat answer {i}"},
        ],
        "source": source,
        "has_think": False,
    }


def _math_row(i: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"math question {i}"},
            {"role": "assistant", "content": f"<think> step {i} </think> #### {i}"},
        ],
        "source": "metamath",
        "has_think": True,
    }


def _ckpt_with_engram(path: Path, engram_row: torch.Tensor, backbone_val: float) -> Path:
    torch.save(
        {
            "config": {"variant": "looped_engram_50m_v4"},
            "step": 100,
            "tokens_seen": 1000,
            "model_state_dict": {
                "engram_table.engram_uni.weight": engram_row.clone(),
                "engram_table.canon_table": torch.arange(4, dtype=torch.int64),
                "backbone.w": torch.full((2, 2), backbone_val),
            },
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# Rank #4: engram exclusive-fact retention gate
# ---------------------------------------------------------------------------


def _orthogonal_engram_rows() -> tuple[torch.Tensor, torch.Tensor]:
    base = torch.zeros(4, 4)
    base[0, 0] = 1.0  # base-exclusive fact direction e1
    ft = torch.zeros(4, 4)
    ft[0, 1] = 1.0  # ft-exclusive fact direction e2 (orthogonal)
    return base, ft


def test_retention_gate_rejects_blind_merge_and_writes_no_file(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    out = tmp_path / "merged.pt"
    with pytest.raises(merge_wise_ft.RetentionGateError, match="retention"):
        merge_wise_ft.merge_checkpoints([p1, p2], out, alpha=0.5)
    assert not out.exists(), "a rejected merge must not write an output file"


def test_retention_gate_passes_when_engram_identical(tmp_path: Path):
    base, _ = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", base.clone(), 3.0)
    res = merge_wise_ft.merge_checkpoints([p1, p2], tmp_path / "m.pt", alpha=0.5)
    probe = res["merge_meta"]["engram_retention"]
    assert probe["retention"] == 1.0
    assert probe["contested_rows"] == 0  # vacuous pass: no exclusive rows


def test_retention_gate_disabled_with_zero(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    res = merge_wise_ft.merge_checkpoints(
        [p1, p2], tmp_path / "m.pt", alpha=0.5, min_engram_retention=0.0
    )
    assert res["merge_meta"]["engram_retention"]["retention"] == 0.0
    assert (tmp_path / "m.pt").exists()


def test_keep_engram_from_ft_passes_gate_and_exempts_engram(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    res = merge_wise_ft.merge_checkpoints(
        [p1, p2], tmp_path / "m.pt", alpha=0.5, keep_engram_from="ft"
    )
    sd = res["model_state_dict"]
    # Engram float params AND int64 buffers come verbatim from the ft checkpoint.
    assert torch.equal(sd["engram_table.engram_uni.weight"], ft)
    assert torch.equal(sd["engram_table.canon_table"], torch.arange(4, dtype=torch.int64))
    # Backbone still uses the WiSE-FT alpha: (1-0.5)*1 + 0.5*3 = 2.
    assert float(sd["backbone.w"][0, 0]) == pytest.approx(2.0)
    assert res["merge_meta"]["engram_retention"]["retention"] == 1.0
    assert res["merge_meta"]["keep_engram_from"] == 1


def test_keep_engram_from_base_rejects_when_ft_has_exclusive_facts(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    with pytest.raises(merge_wise_ft.RetentionGateError):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", alpha=0.5, keep_engram_from="base"
        )


def test_engram_alpha_separate_from_backbone_alpha(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    # engram_alpha=1.0 keeps the ft engram verbatim while the backbone uses 0.5.
    res = merge_wise_ft.merge_checkpoints(
        [p1, p2], tmp_path / "m.pt", alpha=0.5, engram_alpha=1.0
    )
    sd = res["model_state_dict"]
    assert torch.equal(sd["engram_table.engram_uni.weight"], ft)
    assert float(sd["backbone.w"][0, 0]) == pytest.approx(2.0)
    assert res["merge_meta"]["engram_retention"]["retention"] == 1.0
    assert res["merge_meta"]["engram_alpha"] == 1.0
    # engram_alpha=0.0 keeps the base engram -> destroys ft-exclusive rows -> reject.
    with pytest.raises(merge_wise_ft.RetentionGateError):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m2.pt", alpha=0.5, engram_alpha=0.0
        )


def test_engram_controls_validation(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", alpha=0.5, engram_alpha=0.5, keep_engram_from="ft"
        )
    with pytest.raises(ValueError, match="out of range"):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", alpha=0.5, keep_engram_from="7"
        )
    with pytest.raises(ValueError, match="WiSE-FT"):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", engram_alpha=0.5  # soup mode: no alpha
        )
    with pytest.raises(ValueError, match="min_engram_retention"):
        merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", alpha=0.5, min_engram_retention=1.5
        )


def test_merge_cli_exit_codes(tmp_path: Path):
    base, ft = _orthogonal_engram_rows()
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    # Retention-gate rejection -> exit 3, no file.
    rc = merge_wise_ft.main(
        ["--base-ckpt", str(p1), "--ft-ckpt", str(p2), "--alpha", "0.5",
         "--out", str(tmp_path / "rej.pt")]
    )
    assert rc == 3
    assert not (tmp_path / "rej.pt").exists()
    # keep-engram-from remedy -> exit 0.
    rc = merge_wise_ft.main(
        ["--base-ckpt", str(p1), "--ft-ckpt", str(p2), "--alpha", "0.5",
         "--keep-engram-from", "ft", "--out", str(tmp_path / "ok.pt")]
    )
    assert rc == 0
    assert (tmp_path / "ok.pt").exists()
    # Default min-engram-retention is 0.80.
    args = merge_wise_ft.parse_args(["--ckpts", "x.pt", "--out", "y.pt"])
    assert args.min_engram_retention == 0.80


def test_engram_probe_counts_exclusive_rows():
    base, ft = _orthogonal_engram_rows()
    merged = 0.5 * base + 0.5 * ft
    probe = merge_wise_ft.engram_exclusive_retention(
        [
            {"engram_table.engram_uni.weight": base},
            {"engram_table.engram_uni.weight": ft},
        ],
        {"engram_table.engram_uni.weight": merged},
        [0.5, 0.5],
    )
    assert probe["contested_rows"] == 1
    assert probe["retained_rows"] == 0
    assert probe["retention"] == 0.0
    assert "engram_table.engram_uni.weight" in probe["per_key"]
    # Non-engram keys are out of scope.
    probe2 = merge_wise_ft.engram_exclusive_retention(
        [{"backbone.w": base}, {"backbone.w": ft}],
        {"backbone.w": merged},
        [0.5, 0.5],
    )
    assert probe2["contested_rows"] == 0
    assert probe2["retention"] == 1.0


# ---------------------------------------------------------------------------
# Rank #4: eval gate (promotion helper)
# ---------------------------------------------------------------------------


def test_eval_gate_decision_metric_extraction():
    # eval_mc.py --out-json shape.
    assert merge_wise_ft.extract_eval_metric({"mean_acc_norm": 0.5, "mean_acc": 0.4}) == (
        "mean_acc_norm",
        0.5,
    )
    assert merge_wise_ft.extract_eval_metric({"mean_acc": 0.4}) == ("mean_acc", 0.4)
    # eval_reasoning.py --output shape: mean over runs[*].mean_acc.
    name, val = merge_wise_ft.extract_eval_metric(
        {"runs": [{"mean_acc": 0.3}, {"mean_acc": 0.5}]}
    )
    assert name == "reasoning_mean_acc"
    assert val == pytest.approx(0.4)
    assert merge_wise_ft.extract_eval_metric({"tasks": {}}) == (None, None)
    assert merge_wise_ft.extract_eval_metric({"mean_acc_norm": None}) == (None, None)


def test_eval_gate_promote_reject_tol_and_missing():
    base = {"mean_acc_norm": 0.45}
    assert merge_wise_ft.eval_gate_decision({"mean_acc_norm": 0.50}, base)["promote"] is True
    assert merge_wise_ft.eval_gate_decision({"mean_acc_norm": 0.45}, base)["promote"] is True
    rej = merge_wise_ft.eval_gate_decision({"mean_acc_norm": 0.40}, base)
    assert rej["promote"] is False and rej["reason"] == "below_baseline"
    # Within tolerance -> promote.
    assert merge_wise_ft.eval_gate_decision(
        {"mean_acc_norm": 0.44}, base, tol=0.02
    )["promote"] is True
    # Missing metric -> safe reject.
    miss = merge_wise_ft.eval_gate_decision({}, base)
    assert miss["promote"] is False and miss["reason"] == "metric_missing"
    # Metric-name mismatch -> safe reject.
    mm = merge_wise_ft.eval_gate_decision(
        {"mean_acc_norm": 0.5}, {"runs": [{"mean_acc": 0.4}]}
    )
    assert mm["promote"] is False and "metric_mismatch" in mm["reason"]


def test_eval_gate_cli_exit_codes(tmp_path: Path):
    cand = tmp_path / "cand.json"
    base = tmp_path / "base.json"
    cand.write_text(json.dumps({"mean_acc_norm": 0.5}), encoding="utf-8")
    base.write_text(json.dumps({"mean_acc_norm": 0.4}), encoding="utf-8")
    rc = merge_wise_ft.main([
        "--eval-gate", "--candidate-eval-json", str(cand), "--baseline-eval-json", str(base),
    ])
    assert rc == 0
    rc = merge_wise_ft.main([
        "--eval-gate", "--candidate-eval-json", str(base), "--baseline-eval-json", str(cand),
    ])
    assert rc == 4
    rc = merge_wise_ft.main(["--eval-gate"])
    assert rc == 2


# ---------------------------------------------------------------------------
# Rank #4: run_stage3_sft.sh wiring
# ---------------------------------------------------------------------------


def test_run_stage3_sft_sh_bash_syntax():
    script = REPO_ROOT / "scripts" / "run_stage3_sft.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_run_stage3_sft_sh_wise_ft_flag_and_fallback_wiring():
    text = (REPO_ROOT / "scripts" / "run_stage3_sft.sh").read_text(encoding="utf-8")
    assert "--enable-wise-ft) ENABLE_WISE_FT=1" in text
    assert "ENABLE_WISE_FT=" in text
    assert "--min-engram-retention" in text
    assert "--eval-gate" in text
    # Automatic fallback to the unmerged checkpoint on every failure path.
    assert "FALLBACK" in text
    assert 'cp "$FINAL_STAGE_CKPT" "$WORK_ROOT/ckpt_best.pt"' in text
    # Off by default so existing flows are untouched.
    assert 'ENABLE_WISE_FT="${ENABLE_WISE_FT:-0}"' in text


def test_run_stage3_sft_sh_dry_run_with_wise_ft(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    work_root = tmp_path / "run"
    res = subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--stage2-ckpt", str(tmp_path / "s2.pt"),
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--dry-run", "--enable-wise-ft",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res.returncode == 0, res.stderr
    # Dry-run: no checkpoints exist, so the merge block must skip safely.
    assert "[wise-ft] SKIP" in res.stdout
    assert "stage 3 pipeline done" in res.stdout


def test_run_stage3_sft_sh_dry_run_default_unchanged(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    res = subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--stage2-ckpt", str(tmp_path / "s2.pt"),
            "--data-dir", str(data_dir),
            "--work-root", str(tmp_path / "run"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res.returncode == 0, res.stderr
    assert "wise-ft" not in res.stdout  # block stays dormant without the flag
    assert "stage 3 pipeline done" in res.stdout


# ---------------------------------------------------------------------------
# Rank #5: --verify-outcomes in the Stage 3b builder
# ---------------------------------------------------------------------------


def test_ground_truth_extractors():
    # metamath: gold from the response's own answer tail.
    assert p3._gt_metamath({"response": "steps. the answer is 42"}) == ("gsm8k", "42")
    assert p3._gt_metamath({"response": "no answer here"}) is None
    # orca: numeric result at the end of the answer field.
    assert p3._gt_orca_math({"answer": "explanation ending in 12"}) == ("gsm8k", "12")
    assert p3._gt_orca_math({"answer": "no number"}) is None
    # openmath: boxed solution contradicting expected_answer is the key case.
    task, gold = p3._gt_openmath(
        {"generated_solution": "reasoning \\boxed{5}", "expected_answer": "7"}
    )
    assert task == "math500" and gold == "7"
    assert p3._gt_openmath(
        {"generated_solution": "plain reasoning", "expected_answer": "7"}
    ) == ("gsm8k", "7")
    # openr1: boxed solution vs answer field.
    assert p3._gt_openr1({"solution": "sol \\boxed{3}", "answer": "4"}) == ("math500", "4")
    assert p3._gt_openr1({"solution": "sol", "answer": "4"}) == ("gsm8k", "4")
    assert p3._gt_openr1({"solution": "sol"}) is None


def _verify(rec: dict, tag: str, row: dict) -> tuple[bool, Counter, dict]:
    from collections import Counter

    reject_reasons: Counter = Counter()
    verify_stats = {
        "passed": 0, "dropped_wrong": 0, "dropped_no_pred": 0,
        "dropped_no_gold": 0, "skipped_no_gt_source": 0,
    }
    ok = p3.verify_formatted_outcome(tag, row, rec, reject_reasons, verify_stats)
    return ok, reject_reasons, verify_stats


def test_verify_outcomes_drops_wrong_boxed_answer():
    # openmath row whose boxed answer contradicts expected_answer.
    row = {"problem": "p?", "generated_solution": "reasoning \\boxed{5}", "expected_answer": "7"}
    tok = _WordTokenizer()
    out = p3.format_openmath_row(row, tok)
    assert out is not None
    rec, _, _ = out
    ok, reject_reasons, verify_stats = _verify(rec, "openmath_cot", row)
    assert ok is False
    assert reject_reasons["verify_wrong"] == 1
    assert verify_stats["dropped_wrong"] == 1


def test_verify_outcomes_passes_matching_answers():
    tok = _WordTokenizer()
    # openmath: boxed matches expected.
    row = {"problem": "p?", "generated_solution": "reasoning \\boxed{5}", "expected_answer": "5"}
    rec, _, _ = p3.format_openmath_row(row, tok)
    ok, reject_reasons, verify_stats = _verify(rec, "openmath_cot", row)
    assert ok is True and verify_stats["passed"] == 1
    # openmath: no boxed -> #### fallback from expected_answer matches gold.
    row2 = {"problem": "p?", "generated_solution": "plain reasoning", "expected_answer": "7"}
    rec2, _, _ = p3.format_openmath_row(row2, tok)
    ok2, _, _ = _verify(rec2, "openmath_cot", row2)
    assert ok2 is True
    # openr1: boxed contradicts the answer field -> drop.
    row3 = {"problem": "p?", "solution": "sol \\boxed{3}", "answer": "4"}
    rec3, _, _ = p3.format_openr1_row(row3, tok)
    ok3, rj3, _ = _verify(rec3, "openr1_math", row3)
    assert ok3 is False and rj3["verify_wrong"] == 1
    # openr1: appended boxed from the answer field matches -> pass.
    row4 = {"problem": "p?", "solution": "sol", "answer": "4"}
    rec4, _, _ = p3.format_openr1_row(row4, tok)
    ok4, _, _ = _verify(rec4, "openr1_math", row4)
    assert ok4 is True
    # orca: appended #### matches the answer-field number -> pass.
    row5 = {"question": "q?", "answer": "explanation ending in 12"}
    rec5, _, _ = p3.format_orca_math_row(row5, tok)
    ok5, _, _ = _verify(rec5, "orca_math", row5)
    assert ok5 is True


def test_verify_outcomes_no_gold_and_no_gt_source():
    tok = _WordTokenizer()
    # orca row without any numeric gold -> dropped with verify_no_gold.
    row = {"question": "q?", "answer": "explanation with no number at all"}
    rec, _, _ = p3.format_orca_math_row(row, tok)
    ok, reject_reasons, verify_stats = _verify(rec, "orca_math", row)
    assert ok is False
    assert reject_reasons["verify_no_gold"] == 1
    assert verify_stats["dropped_no_gold"] == 1
    # opencode has no ground-truth extractor -> kept, counted as skipped.
    code_row = {
        "input": "write f",
        "output": "<think>plan the function</think>\n```python\nprint(1)\n```",
        "solution": "print(1)",
    }
    rec2, _, _ = p3.format_opencode_row(code_row, tok)
    ok2, rj2, vs2 = _verify(rec2, "opencode", code_row)
    assert ok2 is True
    assert vs2["skipped_no_gt_source"] == 1
    assert not any(k.startswith("verify_") for k in rj2)


def test_build_stage_dataset_verify_outcomes_integration(tmp_path: Path, monkeypatch):
    tok = _WordTokenizer()
    orca_rows = [
        {"question": "q1?", "answer": "workings ending in 12"},   # pass
        {"question": "q2?", "answer": "no numeric result here"},  # no gold -> drop
    ]
    openmath_rows = [
        {"problem": "p1?", "generated_solution": "r \\boxed{5}", "expected_answer": "5"},  # pass
        {"problem": "p2?", "generated_solution": "r \\boxed{5}", "expected_answer": "9"},  # wrong -> drop
    ]
    monkeypatch.setattr(
        p3,
        "_STAGE3B_SOURCES",
        [
            ("orca_math", lambda: iter(orca_rows), p3.format_orca_math_row, 100),
            ("openmath_cot", lambda: iter(openmath_rows), p3.format_openmath_row, 100),
        ],
    )
    stats = p3.build_stage_dataset(
        "3b", tmp_path, tok, verify_outcomes=True, shuffle_buffer=2, verbose=False
    )
    assert stats["verify"]["passed"] == 2
    assert stats["verify"]["dropped_wrong"] == 1
    assert stats["verify"]["dropped_no_gold"] == 1
    rows = _read_jsonl(tmp_path / "stage3b.jsonl")
    assert len(rows) == 2
    sources = sorted(r["source"] for r in rows)
    assert sources == ["openmath_cot", "orca_math"]
    # Per-source reject counters carry the verify_* reasons.
    assert stats["sources"]["openmath_cot"]["reject_reasons"]["verify_wrong"] == 1
    assert stats["sources"]["orca_math"]["reject_reasons"]["verify_no_gold"] == 1
    # Without the flag, everything the formatters emit is kept (legacy behavior).
    stats2 = p3.build_stage_dataset(
        "3b", tmp_path / "off", tok, verify_outcomes=False, shuffle_buffer=2, verbose=False
    )
    assert "verify" not in stats2
    assert len(_read_jsonl(tmp_path / "off" / "stage3b.jsonl")) == 4


def test_verify_outcomes_cli_flag():
    args = p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x"])
    assert args.verify_outcomes is False
    args = p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x", "--verify-outcomes"])
    assert args.verify_outcomes is True
    assert args.replay_full_hygiene is True
    args = p3.parse_args(
        ["--stage", "3b", "--out-dir", "/tmp/x", "--no-replay-full-hygiene"]
    )
    assert args.replay_full_hygiene is False


# ---------------------------------------------------------------------------
# Rank #5: replay hygiene revalidation + top-up
# ---------------------------------------------------------------------------


def test_validate_replay_record_full_hygiene():
    slop_row = _chat_row(0)
    slop_row["messages"][1]["content"] = "As an AI I'm happy to help you with that."
    # Legacy validation lets it through; full hygiene re-checks slop.
    assert p3.validate_replay_record(slop_row) is True
    assert p3.validate_replay_record(slop_row, full_hygiene=True) is False

    cjk_row = _chat_row(1)
    cjk_row["messages"][1]["content"] = "你好世界" * 10  # >24 chars, non-ascii heavy
    assert p3.validate_replay_record(cjk_row) is True
    assert p3.validate_replay_record(cjk_row, full_hygiene=True) is False

    rep_row = _chat_row(2)
    rep_row["messages"][1]["content"] = "wait wait wait wait wait wait wait wait"
    assert p3.validate_replay_record(rep_row) is True
    assert p3.validate_replay_record(rep_row, full_hygiene=True) is False

    # Clean rows pass both modes; length caps apply with a tokenizer.
    good = _chat_row(3)
    tok = _WordTokenizer()
    assert p3.validate_replay_record(good, full_hygiene=True, tokenizer=tok) is True
    assert p3.validate_replay_record(
        good, full_hygiene=True, tokenizer=tok, max_assistant_tokens=1
    ) is False


def test_sample_valid_replay_rows_topup_hits_target():
    import random
    import tempfile

    # 6 valid + 6 invalid rows; k=6 -> kept must be exactly min(k, n_valid) = 6.
    rows = [_chat_row(i) for i in range(6)]
    bad = _chat_row(99)
    bad["messages"].append({"role": "user", "content": "trailing user turn"})
    rows += [dict(bad) for _ in range(6)]
    with tempfile.TemporaryDirectory() as td:
        path = _write_jsonl(Path(td) / "stage3a.jsonl", rows)
        draw = p3.sample_valid_replay_rows(
            path, 6, random.Random(42), lambda r: p3.validate_replay_record(r), top_up=True
        )
        assert len(draw["kept"]) == 6
        assert draw["target_met"] is True
        # Counter consistency: kept == (initial draw - initial rejects) + top-up kept.
        assert len(draw["kept"]) == (draw["sampled"] - draw["rejected"]) + draw["topup_kept"]
        # Pool exhausted case: only 4 valid rows exist for k=6.
        path2 = _write_jsonl(Path(td) / "small.jsonl", rows[:4] + [dict(bad) for _ in range(6)])
        draw2 = p3.sample_valid_replay_rows(
            path2, 6, random.Random(42), lambda r: p3.validate_replay_record(r), top_up=True
        )
        assert len(draw2["kept"]) == 4
        assert draw2["target_met"] is False


def test_mix_replay_topup_hits_exact_target_ratio(tmp_path: Path, capsys):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_jsonl(b, [_math_row(i) for i in range(10)])
    bad = _chat_row(99)
    bad["messages"].append({"role": "user", "content": "trailing user turn"})
    # 10 valid + 6 invalid rows in the pool; frac 0.5 -> n_replay = 10.
    _write_jsonl(a, [_chat_row(i) for i in range(10)] + [dict(bad) for _ in range(6)])
    stats = p3.mix_stage3a_replay_into_stage3b(b, a, 0.5, seed=42, shuffle_buffer=4)
    assert stats is not None
    assert stats["replay_rows_kept"] == 10
    assert stats["replay_target_met"] is True
    assert stats["final_rows"] == 20
    assert stats["exact_replay_fraction"] == pytest.approx(0.5)
    # The initial draw hit invalid rows (deterministic for seed 42) and the top-up
    # replaced them from the remaining pool: without top-up the ratio would drift.
    assert stats["replay_rows_rejected"] > 0
    assert stats["replay_rows_topup_kept"] > 0
    rows = _read_jsonl(b)
    assert sum(1 for r in rows if r["source"] == "tulu3") == 10
    assert sum(1 for r in rows if r["source"] == "metamath") == 10


def test_mix_replay_pool_exhausted_warns_loudly(tmp_path: Path, capsys):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_jsonl(b, [_math_row(i) for i in range(10)])
    bad = _chat_row(99)
    bad["messages"].append({"role": "user", "content": "trailing user turn"})
    # Only 3 valid rows for a target of 10.
    _write_jsonl(a, [_chat_row(i) for i in range(3)] + [dict(bad) for _ in range(7)])
    stats = p3.mix_stage3a_replay_into_stage3b(b, a, 0.5, seed=42, shuffle_buffer=4)
    assert stats is not None
    assert stats["replay_rows_kept"] == 3
    assert stats["replay_target_met"] is False
    assert stats["exact_replay_fraction"] < 0.5
    out = capsys.readouterr().out
    assert "replay target NOT met" in out


def test_mix_replay_full_hygiene_filters_slop_rows(tmp_path: Path):
    b = tmp_path / "stage3b.jsonl"
    a = tmp_path / "stage3a.jsonl"
    _write_jsonl(b, [_math_row(i) for i in range(10)])
    slop = _chat_row(0)
    slop["messages"][1]["content"] = "As an AI I'm happy to help you with that."
    _write_jsonl(a, [slop] + [_chat_row(i) for i in range(1, 12)])
    # Legacy validation keeps the slop row; full hygiene rejects it and top-up
    # replaces it from the remaining clean pool.
    stats = p3.mix_stage3a_replay_into_stage3b(
        b, a, 0.5, seed=42, shuffle_buffer=4, full_hygiene=True
    )
    assert stats is not None
    assert stats["replay_rows_kept"] == 10
    assert stats["replay_target_met"] is True
    rows = _read_jsonl(b)
    for r in rows:
        if r["source"] == "tulu3":
            assert "As an AI" not in r["messages"][1]["content"]


# ---------------------------------------------------------------------------
# Rank #5: multi-turn RFT slice
# ---------------------------------------------------------------------------


def _multi_turn_row() -> dict:
    return {
        "messages": [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "2+2 is 4. #### 4"},
            {"role": "user", "content": "and what is 3+3?"},
            {"role": "assistant", "content": "<think> 3+3=6 </think> #### 6"},
        ],
        "source": "metamath",
        "has_think": True,
    }


def test_normalize_prompt_record_multi_turn():
    rec = _multi_turn_row()
    # Legacy mode: first user turn is the prompt (history collapsed).
    rplegacy = rft.normalize_prompt_record(rec)
    assert rplegacy is not None
    assert rplegacy.question == "what is 2+2?"
    assert rplegacy.history == []
    # Multi-turn mode: LAST user turn is the prompt, prior turns preserved.
    rp = rft.normalize_prompt_record(rec, multi_turn=True)
    assert rp is not None
    assert rp.question == "and what is 3+3?"
    assert rp.answer == "6"
    assert [m["content"] for m in rp.history] == [
        "what is 2+2?",
        "2+2 is 4. #### 4",
    ]
    assert [m["role"] for m in rp.history] == ["user", "assistant"]


def test_build_generation_messages_multi_turn():
    rp = rft.normalize_prompt_record(_multi_turn_row(), multi_turn=True)
    assert rp is not None
    msgs = rft.build_generation_messages(rp, wrap=True)
    assert len(msgs) == 3  # 2 history turns + final user turn
    assert msgs[-1]["role"] == "user"
    assert "3+3" in msgs[-1]["content"]
    assert "#### " in msgs[-1]["content"]  # eval wrapper applied to the final turn
    # Single-turn prompts reproduce the legacy conversation exactly.
    rp1 = rft.RFTPrompt(question="q?", answer="4", task="gsm8k")
    msgs1 = rft.build_generation_messages(rp1, wrap=True)
    assert msgs1 == [{"role": "user", "content": rft.build_generation_prompt(rp1, wrap=True)}]


class _StubChatGenerator:
    """Duck-typed generator with generate_chat (multi-turn aware)."""

    def __init__(self, script) -> None:
        self.script = script
        self.chat_calls: list[list[list[dict]]] = []

    def generate_chat(self, conversations: list[list[dict]]) -> list[list[str]]:
        self.chat_calls.append([list(c) for c in conversations])
        return [list(self.script(c[-1]["content"])) for c in conversations]

    def generate(self, prompts: list[str]) -> list[list[str]]:
        raise AssertionError("multi-turn run must use generate_chat")


def test_run_rft_multi_turn_end_to_end(tmp_path: Path):
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [_multi_turn_row()])

    def script(prompt: str) -> list[str]:
        return ["<think>\n3+3=6\n</think>\n#### 6", "#### 6", "#### 7"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--batch-size", "2",
        "--num-samples", "3",
        "--max-per-prompt", "2",
        "--replay-3a-frac", "0.0",
        "--multi-turn",
        "--seed", "42",
    ])
    gen = _StubChatGenerator(script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 2
    # The generator received the full conversation (history + final user turn).
    assert len(gen.chat_calls) == 1
    conv = gen.chat_calls[0][0]
    assert len(conv) == 3
    assert conv[0]["content"] == "what is 2+2?"
    assert "3+3" in conv[-1]["content"]
    # Written records preserve history + final user + assistant rollout.
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert len(rows) == 2
    for r in rows:
        assert [m["role"] for m in r["messages"]] == ["user", "assistant", "user", "assistant"]
        assert r["messages"][0]["content"] == "what is 2+2?"
        assert "3+3" in r["messages"][2]["content"]
        assert r["messages"][-1]["content"] in ("<think>\n3+3=6\n</think>\n#### 6", "#### 6")
        assert r["rft"]["multi_turn"] is True
        assert r["rft"]["history_turns"] == 2
        assert r["rft"]["target"] == "6"


def test_run_rft_multi_turn_fallback_without_generate_chat(tmp_path: Path):
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [_multi_turn_row()])

    class LegacyStub:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def generate(self, prompts: list[str]) -> list[list[str]]:
            self.calls.append(list(prompts))
            return [["#### 6"] for _ in prompts]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--multi-turn",
    ])
    gen = LegacyStub()
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    # Fell back to final-question-only prompts (with a logged warning).
    assert len(gen.calls) == 1
    assert "3+3" in gen.calls[0][0]


def test_run_rft_replay_topup_in_manifest(tmp_path: Path):
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "What is 2+2?", "answer": "4", "task": "gsm8k"},
    ])
    bad = _chat_row(99)
    bad["messages"].append({"role": "user", "content": "trailing user turn"})
    stage3a = _write_jsonl(
        tmp_path / "stage3a.jsonl",
        [_chat_row(i) for i in range(10)] + [dict(bad) for _ in range(6)],
    )

    def script(prompt: str) -> list[str]:
        return ["#### 4", "#### 4"]

    class Stub:
        def generate(self, prompts: list[str]) -> list[list[str]]:
            return [list(script(p)) for p in prompts]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "2",
        "--max-per-prompt", "2",
        "--replay-3a-frac", "0.5",
        "--stage3a-jsonl", str(stage3a),
        "--seed", "42",
    ])
    manifest = rft.run_rft(args, generator=Stub(), contamination_filter=None)
    replay = manifest["replay"]
    assert replay["status"] == "mixed"
    # kept_records = 2 -> n_replay = round(2 * 0.5/0.5) = 2; pool has 10 valid.
    assert replay["replay_rows_kept"] == 2
    assert replay["replay_target_met"] is True
    assert replay["final_rows"] == 4
    assert replay["exact_replay_fraction"] == pytest.approx(0.5)
    assert "replay_rows_topup_kept" in replay


# ---------------------------------------------------------------------------
# Rank #9 + iterative --ckpt: train_sft.py
# ---------------------------------------------------------------------------


def test_sft_weight_decay_default_zero():
    args = train_sft.parse_args([])
    assert args.weight_decay == 0.0
    # Old default still reachable explicitly.
    args = train_sft.parse_args(["--weight-decay", "0.01"])
    assert args.weight_decay == pytest.approx(0.01)
    # Presets do not override it.
    for preset in ("stage3a", "stage3b", "math-100m", "chat-40m"):
        assert train_sft.parse_args(["--preset", preset]).weight_decay == 0.0


def test_min_lr_ratio_validation_and_cosine_to_zero():
    args = train_sft.parse_args(["--min-lr-ratio", "0.0"])
    assert args.min_lr_ratio == 0.0
    for bad in ("-0.1", "1.5"):
        with pytest.raises(SystemExit):
            train_sft.parse_args(["--min-lr-ratio", bad])
    # Cosine decay with min_lr_ratio=0.0 reaches exactly 0.0 at the final step.
    total, warmup = 100, 10
    final = get_lr_multiplier("cosine", total - 1, total, warmup, 0, min_lr_ratio=0.0)
    assert final == pytest.approx(0.0, abs=1e-12)
    mid = get_lr_multiplier("cosine", 50, total, warmup, 0, min_lr_ratio=0.0)
    assert 0.0 < mid < 1.0
    first = get_lr_multiplier("cosine", warmup, total, warmup, 0, min_lr_ratio=0.0)
    assert first == pytest.approx(1.0)
    # WSD linear also decays to 0.0 cleanly.
    wsd_final = get_lr_multiplier("wsd", total - 1, total, warmup, 20, min_lr_ratio=0.0)
    assert wsd_final == pytest.approx(0.0, abs=1e-12)


def _sft_args(data: Path, out_dir: Path, extra: list[str]) -> list[str]:
    base = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data),
        "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "fp32",
        "--no-compile", "--no-fused-ops", "--ce-backend", "chunked",
        "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
        "--max-steps", "2", "--log-every", "1", "--save-every", "0",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "4",
    ]
    return base + extra


def _sft_data(path: Path) -> Path:
    return _write_jsonl(path, [
        {"messages": [
            {"role": "user", "content": "What is 2 plus 2?"},
            {"role": "assistant", "content": "2 plus 2 equals 4. #### 4"},
        ]},
        {"messages": [
            {"role": "user", "content": "Say hi briefly."},
            {"role": "assistant", "content": "Hi there!"},
        ]},
    ])


def test_iterative_ckpt_rounds_fresh_optimizer_and_exact_load(tmp_path: Path):
    tok = _WordTokenizer()
    data = _sft_data(tmp_path / "sft.jsonl")

    # Round 1: fresh tiny v4 run.
    out1 = tmp_path / "round1"
    args1 = train_sft.parse_args(_sft_args(data, out1, ["--preset", "stage3a"]))
    res1 = train_sft.train_sft(args1, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ckpt1 = torch.load(res1["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt1["step"] == 2
    assert "init_from" not in ckpt1  # round 1 had no --ckpt

    # Round 2: iterative RFT-style round via --ckpt with lr=0 -> weights must be
    # byte-identical (clean load), step counter restarts (fresh schedule).
    out2 = tmp_path / "round2"
    args2 = train_sft.parse_args(_sft_args(data, out2, [
        "--ckpt", res1["final_checkpoint"], "--lr", "0.0", "--max-steps", "1",
    ]))
    res2 = train_sft.train_sft(args2, tokenizer=tok)
    ckpt2 = torch.load(res2["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt2["step"] == 1  # fresh schedule, not cumulative (would be 3)
    sd1, sd2 = ckpt1["model_state_dict"], ckpt2["model_state_dict"]
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"param {k} differs after lr=0 --ckpt round"
    # Audit trail records the source of the iterative round.
    assert ckpt2["init_from"]["ckpt"] == res1["final_checkpoint"]
    assert ckpt2["init_from"]["step"] == 2

    # Round 3: chain off a MERGED checkpoint (wise-ft of round1 with itself).
    merged_path = tmp_path / "merged.pt"
    merge_wise_ft.merge_checkpoints(
        [res1["final_checkpoint"], res1["final_checkpoint"]], merged_path, alpha=0.5
    )
    out3 = tmp_path / "round3"
    args3 = train_sft.parse_args(_sft_args(data, out3, [
        "--ckpt", str(merged_path), "--lr", "0.0", "--max-steps", "1",
    ]))
    res3 = train_sft.train_sft(args3, tokenizer=tok)
    ckpt3 = torch.load(res3["final_checkpoint"], map_location="cpu", weights_only=False)
    sd3 = ckpt3["model_state_dict"]
    for k in sd1:
        assert torch.equal(sd1[k], sd3[k]), f"param {k} differs after merged-ckpt round"
    assert ckpt3["init_from"]["merge_mode"] == "wise_ft"


def test_ckpt_resume_conflict_guard_still_active(tmp_path: Path):
    tok = _WordTokenizer()
    data = _sft_data(tmp_path / "sft.jsonl")
    out1 = tmp_path / "round1"
    args1 = train_sft.parse_args(_sft_args(data, out1, ["--preset", "stage3a"]))
    res1 = train_sft.train_sft(args1, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    # Reusing the same out-dir with --ckpt AND --resume auto must refuse
    # (stage-handoff hazard: a resume payload would silently override the fresh
    # optimizer/schedule the --ckpt handoff promises).
    args_bad = train_sft.parse_args(_sft_args(data, out1, [
        "--ckpt", res1["final_checkpoint"], "--max-steps", "1", "--resume", "auto",
    ]))
    with pytest.raises(ValueError, match="conflicts with --resume"):
        train_sft.train_sft(args_bad, tokenizer=tok)
