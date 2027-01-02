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
import os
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
    # Atomic publish: cp to .tmp then mv (never a half-written ckpt_best.pt).
    assert 'ckpt_best.pt.tmp' in text
    assert 'run mv "$WORK_ROOT/ckpt_best.pt.tmp" "$WORK_ROOT/ckpt_best.pt"' in text
    # Eval dirs are wiped before use and eval exit codes are checked explicitly.
    assert 'rm -rf "$CAND_EVAL_DIR" "$BASE_EVAL_DIR"' in text
    assert "if ! run" in text
    # Baseline evals are reused when the pipeline already produced them.
    assert "BASELINE_REUSE_DIR" in text
    # Off by default so existing flows are untouched.
    assert 'ENABLE_WISE_FT="${ENABLE_WISE_FT:-0}"' in text


def test_run_stage3_sft_sh_dry_run_with_wise_ft(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    cache = data_dir / "eval_cache"
    cache.mkdir()
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "s2.pt"
    s2.write_bytes(b"S2")
    work_root = tmp_path / "run"
    res = subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--stage2-ckpt", str(s2),
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--dry-run", "--enable-wise-ft",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res.returncode == 0, res.stderr
    # Dry-run on fresh dirs prints the full planned merge/eval/gate commands
    # instead of skipping.
    assert "wise-ft plan (dry-run)" in res.stdout
    assert "scripts/merge_wise_ft.py --base-ckpt" in res.stdout
    assert "--eval-gate" in res.stdout
    assert "would promote" in res.stdout
    assert "stage 3 pipeline done" in res.stdout


def test_run_stage3_sft_sh_dry_run_default_unchanged(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    cache = data_dir / "eval_cache"
    cache.mkdir()
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "s2.pt"
    s2.write_bytes(b"S2")
    res = subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--stage2-ckpt", str(s2),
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
    # orca: strict explicit final-answer marker only (no no-marker tail fallback).
    assert p3._gt_orca_math({"answer": "explanation. The answer is: 12."}) == ("gsm8k", "12")
    assert p3._gt_orca_math({"answer": "explanation ending in 12"}) is None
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
    # orca: appended #### matches the explicit-marker answer-field number -> pass.
    row5 = {"question": "q?", "answer": "explanation. The answer is: 12."}
    rec5, _, _ = p3.format_orca_math_row(row5, tok)
    ok5, _, _ = _verify(rec5, "orca_math", row5)
    assert ok5 is True


def test_verify_outcomes_no_gold_and_no_gt_source():
    tok = _WordTokenizer()
    # P1-5/P1-28: orca rows without a clean numeric gold are dropped by the
    # formatter itself (never passed through with no #### contract).
    row = {"question": "q?", "answer": "explanation with no number at all"}
    assert p3.format_orca_math_row(row, tok) is None
    assert p3._gt_orca_math(row) is None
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
        {"question": "q1?", "answer": "workings. The answer is: 12."},  # pass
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
    # P1-5: the orca_math pass is circular (gold self-extracted from the same row)
    # -> counted as extractable_only; only the openmath_cot pass (independent
    # expected_answer gold) counts as passed.
    assert stats["verify"]["passed"] == 1
    assert stats["verify"]["extractable_only"] == 1
    assert stats["verify"]["dropped_wrong"] == 1
    assert stats["verify"]["dropped_no_gold"] == 0
    rows = _read_jsonl(tmp_path / "stage3b.jsonl")
    assert len(rows) == 2
    sources = sorted(r["source"] for r in rows)
    assert sources == ["openmath_cot", "orca_math"]
    # Per-source reject counters carry the verify_* reasons (no-gold orca rows are
    # dropped at format time as filtered, before verify runs).
    assert stats["sources"]["openmath_cot"]["reject_reasons"]["verify_wrong"] == 1
    assert stats["sources"]["orca_math"]["reject_reasons"]["filtered"] == 1
    # Without the flag, everything the formatters emit is kept (legacy behavior).
    stats2 = p3.build_stage_dataset(
        "3b", tmp_path / "off", tok, verify_outcomes=False, shuffle_buffer=2, verbose=False
    )
    assert "verify" not in stats2
    assert len(_read_jsonl(tmp_path / "off" / "stage3b.jsonl")) == 3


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
    # P2-15: single-turn mode pairs the LAST user turn with the assistant answer
    # that follows it (never first-user with last-assistant).
    rplegacy = rft.normalize_prompt_record(rec)
    assert rplegacy is not None
    assert rplegacy.question == "and what is 3+3?"
    assert rplegacy.answer == "6"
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
        "--min-cot-tokens", "0",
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


def test_run_rft_multi_turn_requires_generate_chat(tmp_path: Path):
    """P1-11: legacy generators without generate_chat must fail loudly instead of
    silently writing records whose history was never conditioned on."""
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [_multi_turn_row()])

    class LegacyStub:
        def generate(self, prompts: list[str]) -> list[list[str]]:
            return [["#### 6"] for _ in prompts]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--multi-turn",
    ])
    with pytest.raises(ValueError, match="generate_chat"):
        rft.run_rft(args, generator=LegacyStub(), contamination_filter=None)
    # No output file may be left behind by the refused run.
    assert not (tmp_path / "out" / "stage3c_rft.jsonl").exists()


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
        # P1-14 dedup: two DISTINCT correct traces (duplicate texts collapse).
        return ["<think>2+2=4</think>\n#### 4", "#### 4"]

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
        "--min-cot-tokens", "0",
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


# ---------------------------------------------------------------------------
# Gate-eval regression tests (P0/P1/P2 items from the NO-GO review)
# ---------------------------------------------------------------------------

# P0-1: retained must require BOTH cosine and relative drift ('&', not '|').


def test_p0_1_sparse_alpha_001_rejected():
    """WiSE-FT alpha=0.001 on orthogonal engram rows destroys the ft-exclusive
    fact; the gate must reject (previously cosine scale-invariance let it pass)."""
    base = torch.zeros(4, 4)
    base[0, 0] = 1.0
    ft = torch.zeros(4, 4)
    ft[0, 1] = 1.0
    merged = 0.999 * base + 0.001 * ft
    probe = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": base}, {"engram_table.w": ft}],
        {"engram_table.w": merged},
        [0.999, 0.001],
    )
    assert probe["contested_rows"] == 1
    assert probe["retained_rows"] == 0
    assert probe["retention"] == 0.0


def test_p0_1_magnitude_destroyed_row_rejected_but_exact_copy_passes():
    """A row shrunk to 0.1% magnitude keeps cosine 1.0; only the drift criterion
    catches it. Exact copies must still pass (cos 1 AND drift 0)."""
    other = torch.zeros(2, 4)
    other[0, 1] = 1.0
    owner = torch.zeros(2, 4)
    owner[0, 0] = 2.0
    destroyed = torch.zeros(2, 4)
    destroyed[0, 0] = 0.002  # 99.9% of magnitude gone, same direction
    probe = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": other}, {"engram_table.w": owner}],
        {"engram_table.w": destroyed},
        [0.5, 0.5],
    )
    assert probe["retention"] == 0.0
    ok = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": other}, {"engram_table.w": owner}],
        {"engram_table.w": owner.clone()},
        [0.5, 0.5],
    )
    assert ok["retention"] == 1.0


def test_p0_1_gate_rejects_sparse_wise_ft_merge(tmp_path: Path):
    base = torch.zeros(4, 4)
    base[0, 0] = 1.0
    ft = torch.zeros(4, 4)
    ft[0, 1] = 1.0
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", ft, 3.0)
    with pytest.raises(merge_wise_ft.RetentionGateError):
        merge_wise_ft.merge_checkpoints([p1, p2], tmp_path / "m.pt", alpha=0.001)
    assert not (tmp_path / "m.pt").exists()


# P0-2: NaN/Inf must fail immediately, never silently drop rows from contested.


def test_p0_2_nan_and_inf_rejected_in_probe():
    clean = torch.zeros(2, 4)
    clean[0, 0] = 1.0
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = torch.zeros(2, 4)
        bad[0, 0] = bad_val
        with pytest.raises(merge_wise_ft.RetentionGateError, match="non-finite"):
            merge_wise_ft.engram_exclusive_retention(
                [{"engram_table.w": bad}, {"engram_table.w": clean}],
                {"engram_table.w": clean},
                [0.5, 0.5],
            )
        with pytest.raises(merge_wise_ft.RetentionGateError, match="non-finite"):
            merge_wise_ft.engram_exclusive_retention(
                [{"engram_table.w": clean}, {"engram_table.w": clean}],
                {"engram_table.w": bad},
                [0.5, 0.5],
            )


def test_p0_2_nan_source_rejected_by_merge_checkpoints(tmp_path: Path):
    base = torch.zeros(4, 4)
    base[0, 0] = 1.0
    bad = torch.zeros(4, 4)
    bad[0, 0] = float("nan")
    p1 = _ckpt_with_engram(tmp_path / "a.pt", base, 1.0)
    p2 = _ckpt_with_engram(tmp_path / "b.pt", bad, 3.0)
    with pytest.raises(merge_wise_ft.RetentionGateError, match="non-finite"):
        merge_wise_ft.merge_checkpoints([p1, p2], tmp_path / "m.pt", alpha=0.5,
                                        keep_engram_from="ft")
    assert not (tmp_path / "m.pt").exists()
    # NaN in a NON-engram tensor is also rejected (global finite guard).
    torch.save({"config": {"variant": "looped_engram_50m_v4"}, "model_state_dict": {
        "engram_table.engram_uni.weight": base.clone(),
        "engram_table.canon_table": torch.arange(4, dtype=torch.int64),
        "backbone.w": torch.full((2, 2), float("nan")),
    }}, p2)
    with pytest.raises(merge_wise_ft.RetentionGateError, match="non-finite"):
        merge_wise_ft.merge_checkpoints([p1, p2], tmp_path / "m2.pt", alpha=0.5)


# P0-3/P0-4/P1-9: brace-depth boxed parsing + fraction-safe gold answers.


def test_p0_4_brace_depth_boxed_parser():
    assert p3._extract_boxed_answer(r"so \\boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert p3._extract_boxed_answer(r"\\boxed{\sqrt{2}}") == r"\sqrt{2}"
    assert p3._extract_boxed_answer(r"\\boxed{42}") == "42"
    assert p3._extract_boxed_answer("no box here") is None
    assert p3._extract_all_boxed(r"a \\boxed{1} b \\boxed{\frac{1}{2}}") == ["1", r"\frac{1}{2}"]
    # unbalanced braces do not crash and do not emit partial garbage
    assert p3._extract_boxed_answer(r"\\boxed{unclosed") is None


def test_p0_4_openmath_nested_boxed_not_corrupted():
    """\boxed{\frac{1}{2}} must survive formatting (old flat regex dropped the box
    and a later _last_number scan turned it into '#### 2')."""
    tok = _WordTokenizer()
    row = {
        "problem": "p?",
        "generated_solution": r"reasoning \\boxed{\frac{1}{2}}",
        "expected_answer": "1/2",
    }
    out = p3.format_openmath_row(row, tok)
    assert out is not None
    rec, _, _ = out
    assistant = rec["messages"][1]["content"]
    assert r"\boxed{\frac{1}{2}}" in assistant
    assert "#### 2" not in assistant


def test_p0_3_openmath_fraction_gold_verification():
    tok = _WordTokenizer()
    # valid: solution box matches the fraction gold (latex vs plain fraction).
    row_ok = {
        "problem": "p?",
        "generated_solution": r"reasoning \\boxed{\frac{1}{2}}",
        "expected_answer": "1/2",
    }
    rec, _, _ = p3.format_openmath_row(row_ok, tok)
    ok, rj, vs = _verify(rec, "openmath_cot", row_ok)
    assert ok is True and vs["passed"] == 1
    # wrong: solution box contradicts the fraction gold -> dropped (old code
    # corrupted gold "1/2" -> "2" and would have ACCEPTED \boxed{2}).
    row_bad = {
        "problem": "p?",
        "generated_solution": r"reasoning \\boxed{2}",
        "expected_answer": "1/2",
    }
    rec2, _, _ = p3.format_openmath_row(row_bad, tok)
    ok2, rj2, _ = _verify(rec2, "openmath_cot", row_bad)
    assert ok2 is False and rj2["verify_wrong"] == 1
    # missing expected_answer with a solution box -> verify_no_gold, never a
    # self-comparison of the model's own boxed answer.
    row_nogold = {"problem": "p?", "generated_solution": r"reasoning \\boxed{5}", "expected_answer": ""}
    assert p3._gt_openmath(row_nogold) is None
    rec3, _, _ = p3.format_openmath_row(row_nogold, tok)
    ok3, rj3, vs3 = _verify(rec3, "openmath_cot", row_nogold)
    assert ok3 is False and rj3["verify_no_gold"] == 1
    # missing expected_answer without a box is also no-ground-truth -> None.
    assert p3._gt_openmath({"generated_solution": "tail ends in 42", "expected_answer": ""}) is None
    # gold extractor never strips fractions via _last_number.
    assert p3._gt_openmath({"generated_solution": "plain", "expected_answer": "1/2"}) == (
        "math500",
        "1/2",
    )


def test_p1_9_openr1_fraction_preserved():
    tok = _WordTokenizer()
    # no boxed in solution + fraction answer field -> appended verbatim.
    row = {"problem": "p?", "solution": "plain solution", "answer": "1/2"}
    out = p3.format_openr1_row(row, tok)
    assert out is not None
    rec, _, _ = out
    assistant = rec["messages"][1]["content"]
    assert r"\boxed{1/2}" in assistant
    assert r"\boxed{2}" not in assistant
    assert p3._gt_openr1(row) == ("math500", "1/2")
    ok, rj, vs = _verify(rec, "openr1_math", row)
    assert ok is True and vs["passed"] == 1
    # boxed solution contradicting the fraction gold -> dropped.
    row_bad = {"problem": "p?", "solution": r"sol \\boxed{2}", "answer": "1/2"}
    rec2, _, _ = p3.format_openr1_row(row_bad, tok)
    ok2, rj2, _ = _verify(rec2, "openr1_math", row_bad)
    assert ok2 is False and rj2["verify_wrong"] == 1
    # plain numeric answers keep the legacy gsm8k path.
    row_num = {"problem": "p?", "solution": "sol", "answer": "42"}
    assert p3._gt_openr1(row_num) == ("gsm8k", "42")
    rec3, _, _ = p3.format_openr1_row(row_num, tok)
    ok3, _, _ = _verify(rec3, "openr1_math", row_num)
    assert ok3 is True


# P1-5: owner selection must use the largest norm, never an additive epsilon.


def test_p1_5_tiny_norm_owner_selection():
    a = torch.zeros(1, 4)
    a[0, 0] = 1e-12  # larger norm, earlier index
    b = torch.zeros(1, 4)
    b[0, 0] = 5e-13  # smaller norm, later index
    # merged == b (the SMALLER-norm source): owner must be a (larger norm), so
    # drift |b - a| / |a| = 0.5 > 0.35 -> not retained.
    probe = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": a}, {"engram_table.w": b}],
        {"engram_table.w": b.clone()},
        [0.5, 0.5],
    )
    assert probe["contested_rows"] == 1
    assert probe["retained_rows"] == 0
    # merged == a (the true owner) passes.
    ok = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": a}, {"engram_table.w": b}],
        {"engram_table.w": a.clone()},
        [0.5, 0.5],
    )
    assert ok["retention"] == 1.0
    # exact norm tie still breaks toward the later source (ft in WiSE-FT).
    c = torch.zeros(1, 4)
    c[0, 0] = 1e-12
    d = torch.zeros(1, 4)
    d[0, 0] = 1e-12
    tie = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": c}, {"engram_table.w": d}],
        {"engram_table.w": d.clone()},
        [0.5, 0.5],
    )
    assert tie["retention"] == 1.0  # owner = d (later), merged == d


# P1-6: chunked probe equivalence + heavy payload keys dropped after load.


def test_p1_6_chunking_equivalence_and_payload_hygiene(tmp_path: Path):
    torch.manual_seed(0)
    big_a = torch.randn(5000, 8)
    big_b = torch.randn(5000, 8)
    big_m = 0.5 * big_a + 0.5 * big_b
    full = merge_wise_ft.engram_exclusive_retention(
        [{"engram_table.w": big_a}, {"engram_table.w": big_b}],
        {"engram_table.w": big_m}, [0.5, 0.5],
    )
    for chunk in (1, 7, 4096):
        part = merge_wise_ft.engram_exclusive_retention(
            [{"engram_table.w": big_a}, {"engram_table.w": big_b}],
            {"engram_table.w": big_m}, [0.5, 0.5], chunk_rows=chunk,
        )
        assert part["retention"] == full["retention"]
        assert part["contested_rows"] == full["contested_rows"]
        assert part["retained_rows"] == full["retained_rows"]
    # heavy payload keys are dropped: merged output carries no optimizer state.
    base = torch.zeros(4, 4)
    base[0, 0] = 1.0
    p1 = tmp_path / "a.pt"
    p2 = tmp_path / "b.pt"
    torch.save({"config": {"variant": "v"}, "step": 1,
                "optimizer_state_dict": {"big": torch.zeros(500, 500)},
                "scaler_state_dict": {"s": 1}, "data_state": {"d": 1}, "rng_state": {"r": 1},
                "model_state_dict": {"engram_table.w": base.clone(),
                                     "backbone.w": torch.ones(2, 2)}}, p1)
    torch.save({"config": {"variant": "v"}, "step": 2,
                "optimizer_state_dict": {"big": torch.zeros(500, 500)},
                "model_state_dict": {"engram_table.w": base.clone(),
                                     "backbone.w": torch.ones(2, 2) * 3}}, p2)
    res = merge_wise_ft.merge_checkpoints([p1, p2], tmp_path / "m.pt", alpha=0.5)
    for heavy in ("optimizer_state_dict", "scaler_state_dict", "data_state", "rng_state"):
        assert heavy not in res
    on_disk = torch.load(tmp_path / "m.pt", map_location="cpu", weights_only=False)
    for heavy in ("optimizer_state_dict", "scaler_state_dict", "data_state", "rng_state"):
        assert heavy not in on_disk
    assert on_disk["step"] == 1  # base metadata preserved


# P1-7: buffer mismatch check must cover every source, including index 0.


def test_p1_7_buffer_check_covers_index_zero(tmp_path: Path):
    import warnings

    base = torch.zeros(4, 4)
    base[0, 0] = 1.0
    ft = torch.zeros(4, 4)
    ft[0, 1] = 1.0
    c1 = torch.arange(4, dtype=torch.int64)
    c2 = torch.arange(4, dtype=torch.int64) + 100
    p1 = tmp_path / "a.pt"
    p2 = tmp_path / "b.pt"
    torch.save({"config": {"variant": "v"}, "model_state_dict": {
        "engram_table.w": base.clone(), "engram_table.canon": c1}}, p1)
    torch.save({"config": {"variant": "v"}, "model_state_dict": {
        "engram_table.w": ft.clone(), "engram_table.canon": c2}}, p2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = merge_wise_ft.merge_checkpoints(
            [p1, p2], tmp_path / "m.pt", alpha=0.5, keep_engram_from="ft",
            min_engram_retention=0.0,
        )
    msgs = [str(x.message) for x in w]
    # index 0 differs from the selected src_idx=1 buffer -> must warn about it.
    assert any("checkpoint 0" in m for m in msgs)
    assert torch.equal(res["model_state_dict"]["engram_table.canon"], c2)


# P1-8/P2-14: runner hygiene (stale eval JSON, exit codes, atomic publish, reuse).


def test_p1_8_runner_wipes_eval_dirs_and_checks_exit_codes():
    text = (REPO_ROOT / "scripts" / "run_stage3_sft.sh").read_text(encoding="utf-8")
    assert 'rm -rf "$CAND_EVAL_DIR" "$BASE_EVAL_DIR"' in text
    # no swallowed eval failures left in the wise-ft block
    wise_block = text[text.index("Eval-gated WiSE-FT merge"):]
    assert '|| \\\n        echo "[wise-ft][warn]' not in wise_block
    assert "if ! run" in wise_block
    # atomic publish
    assert 'publish_best()' in wise_block
    assert 'ckpt_best.pt.tmp' in wise_block


def test_p2_14_dry_run_reuses_baseline_evals(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    cache = data_dir / "eval_cache"
    cache.mkdir()
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "s2.pt"
    s2.write_bytes(b"S2")
    work_root = tmp_path / "run"
    # pretend the pipeline already evaled the 3b ckpt (EVAL_BETWEEN=1 artifacts)
    eval_dir = work_root / "eval_after_3b"
    eval_dir.mkdir(parents=True)
    (eval_dir / "reasoning.json").write_text('{"runs": [{"mean_acc": 0.5}]}', encoding="utf-8")
    (eval_dir / "mc.json").write_text('{"mean_acc_norm": 0.5}', encoding="utf-8")
    res = subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--stage2-ckpt", str(s2),
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--dry-run", "--enable-wise-ft",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res.returncode == 0, res.stderr
    assert "reuse baseline evals from" in res.stdout
    # baseline eval commands must NOT be re-planned when reusing: the fresh
    # eval_baseline dir is never referenced, and the eval-gate calls point at the
    # reused eval_after_3b jsons.
    wise_block = res.stdout[res.stdout.index("wise-ft plan"):]
    assert "eval_baseline" not in wise_block
    assert "eval_after_3b/reasoning.json" in wise_block
    assert "eval_after_3b/mc.json" in wise_block


# P1-10: top-level explicit answer is authoritative (prompt-only rows allowed).


def test_p1_10_prompt_only_multi_turn_row_with_explicit_answer():
    rec = {
        "messages": [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "and 3+3?"},
        ],
        "source": "tulu3",
        "answer": "7",
    }
    # multi-turn: last user turn mined, history kept, explicit answer authoritative
    # even though no assistant turn follows it.
    rp = rft.normalize_prompt_record(rec, multi_turn=True)
    assert rp is not None
    assert rp.question == "and 3+3?"
    assert rp.answer == "7"
    assert [m["content"] for m in rp.history] == ["what is 2+2?", "4"]
    # single-turn mode also accepts the explicit answer now.
    rp1 = rft.normalize_prompt_record(rec)
    assert rp1 is not None and rp1.answer == "7"
    # no answer anywhere -> still None (P0 no-fallback guarantee intact).
    rec_noans = {"messages": rec["messages"], "source": "tulu3"}
    assert rft.normalize_prompt_record(rec_noans, multi_turn=True) is None
    assert rft.normalize_prompt_record(rec_noans) is None


def test_p1_10_prompt_only_row_end_to_end(tmp_path: Path):
    rec = {
        "messages": [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "and 3+3?"},
        ],
        "source": "tulu3",
        "answer": "6",
        "task": "gsm8k",
    }
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [rec])

    def script(prompt: str) -> list[str]:
        return ["#### 6", "#### 5"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "2",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--multi-turn",
    ])
    gen = _StubChatGenerator(script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert len(rows) == 1
    # written history matches the conditioned conversation exactly (P1-11).
    conv = gen.chat_calls[0][0]
    assert [m["content"] for m in rows[0]["messages"][:-1]] == [m["content"] for m in conv]
    assert rows[0]["messages"][-1]["content"] == "#### 6"


# P1-12: _orig_mod. / module. prefix stripping on --ckpt / --resume loads.


def test_p1_12_strip_wrapper_prefixes_unit():
    sd = {"_orig_mod.layer.weight": 1, "module.layer.bias": 2, "plain": 3,
          "module._orig_mod.deep": 4}
    out = train_sft._strip_wrapper_prefixes(sd)
    assert out == {"layer.weight": 1, "layer.bias": 2, "plain": 3, "deep": 4}
    with pytest.raises(ValueError, match="collision"):
        train_sft._strip_wrapper_prefixes({"module.a": 1, "a": 2})


def test_p1_12_orig_mod_checkpoint_loads_via_ckpt(tmp_path: Path):
    tok = _WordTokenizer()
    data = _sft_data(tmp_path / "sft.jsonl")
    out1 = tmp_path / "round1"
    args1 = train_sft.parse_args(_sft_args(data, out1, ["--preset", "stage3a"]))
    res1 = train_sft.train_sft(args1, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ckpt1 = torch.load(res1["final_checkpoint"], map_location="cpu", weights_only=False)

    for prefix in ("_orig_mod.", "module."):
        prefixed = dict(ckpt1)
        prefixed["model_state_dict"] = {
            prefix + k: v for k, v in ckpt1["model_state_dict"].items()
        }
        prefixed_path = tmp_path / f"prefixed_{prefix.replace('.', '_')}.pt"
        torch.save(prefixed, prefixed_path)
        out2 = tmp_path / f"round2_{prefix.replace('.', '_')}"
        args2 = train_sft.parse_args(_sft_args(data, out2, [
            "--ckpt", str(prefixed_path), "--lr", "0.0", "--max-steps", "1",
        ]))
        res2 = train_sft.train_sft(args2, tokenizer=tok)
        ckpt2 = torch.load(res2["final_checkpoint"], map_location="cpu", weights_only=False)
        sd1, sd2 = ckpt1["model_state_dict"], ckpt2["model_state_dict"]
        assert set(sd1.keys()) == set(sd2.keys())
        for k in sd1:
            assert torch.equal(sd1[k], sd2[k]), f"param {k} differs with {prefix} prefix"


# P2-13: v4 structural config keys participate in compatibility validation.


def test_p2_13_v4_config_keys_validated():
    from pathlib import Path as _P

    base_cfg = {"variant": "v", "use_quad_rbf_head": True, "engram_version": 4,
                "use_powlu": True, "loop_mup_r_ref": 4, "engram_loop_depth_decay": 0.35}
    same_cfg = dict(base_cfg)
    merge_wise_ft.validate_configs_compatible(
        [{"config": base_cfg}, {"config": same_cfg}], [_P("a"), _P("b")]
    )
    for key, other_val in (
        ("use_quad_rbf_head", False),
        ("engram_version", 2),
        ("use_powlu", False),
        ("use_olt", True),
        ("use_deltaloop", True),
        ("loop_mup_r_ref", 0),
        ("engram_loop_depth_decay", 0.1),
    ):
        bad_cfg = dict(base_cfg)
        bad_cfg[key] = other_val
        with pytest.raises(ValueError, match=key):
            merge_wise_ft.validate_configs_compatible(
                [{"config": base_cfg}, {"config": bad_cfg}], [_P("a"), _P("b")]
            )
    # a key missing from one config falls back to the ModelConfig default.
    merge_wise_ft.validate_configs_compatible(
        [{"config": {"variant": "v"}}, {"config": {"variant": "v", "use_olt": False}}],
        [_P("a"), _P("b")],
    )


# ---------------------------------------------------------------------------
# P1-8/P2-14: hermetic end-to-end run of the real (non-dry-run) wise-ft block.
# A PYTHON wrapper stubs ONLY the eval scripts (emitting controlled metrics or
# failures); merge_wise_ft.py, the eval gate, and the publish logic all run for
# real on tiny CPU checkpoints.
# ---------------------------------------------------------------------------

_EVAL_STUB = r'''#!/usr/bin/env bash
# stub python: intercept eval scripts, delegate everything else to real python
script="$1"
case "$script" in
  *eval_reasoning.py|*eval_mc.py)
    out=""; ckpt=""; prev=""
    for a in "$@"; do
      case "$prev" in
        --output|--out-json) out="$a";;
        --checkpoint) ckpt="$a";;
      esac
      prev="$a"
    done
    if [[ "${STUB_EVAL_FAIL:-0}" == "1" ]]; then exit 1; fi
    if [[ "$ckpt" == *wise_ft* ]]; then acc="${STUB_CAND_ACC:-0.6}"; else acc="${STUB_BASE_ACC:-0.5}"; fi
    mkdir -p "$(dirname "$out")"
    case "$script" in
      *eval_reasoning.py) printf '{"runs": [{"mean_acc": %s}]}\n' "$acc" > "$out";;
      *) printf '{"mean_acc_norm": %s}\n' "$acc" > "$out";;
    esac
    exit 0
    ;;
  *)
    exec __REAL_PYTHON__ "$@"
    ;;
esac
'''


def _build_runner_ckpts(work_root: Path, data_dir: Path) -> None:
    """Two tiny real v4 ckpts at the paths the runner expects (3a, then 3b from 3a)."""
    tok = _WordTokenizer()
    (data_dir / "stage3a.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi there"},
                                 {"role": "assistant", "content": "hello friend"}]}) + "\n",
        encoding="utf-8",
    )
    (data_dir / "stage3b.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "what is 2 plus 2"},
                                 {"role": "assistant", "content": "2 plus 2 equals 4. #### 4"}]}) + "\n",
        encoding="utf-8",
    )
    r1 = train_sft.train_sft(
        train_sft.parse_args(_sft_args(data_dir / "stage3a.jsonl", work_root / "stage3a",
                                       ["--preset", "stage3a"])),
        tokenizer=tok, model_overrides=_tiny_v4_overrides(),
    )
    train_sft.train_sft(
        train_sft.parse_args(_sft_args(data_dir / "stage3b.jsonl", work_root / "stage3b",
                                       ["--preset", "stage3b", "--ckpt", r1["final_checkpoint"]])),
        tokenizer=tok,
    )


def _run_runner_wise_ft(tmp_path: Path, env_extra: dict[str, str], perturb_engram: bool = False,
                      stale_candidate_json: bool = False) -> subprocess.CompletedProcess:
    work_root = tmp_path / "run"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _build_runner_ckpts(work_root, data_dir)
    if perturb_engram:
        # make the 3b engram diverge from 3a so the retention gate rejects the merge
        ckpt_path = work_root / "stage3b" / "ckpt_final.pt"
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k, v in pl["model_state_dict"].items():
            if "engram" in k and isinstance(v, torch.Tensor) and v.is_floating_point():
                pl["model_state_dict"][k] = v + torch.randn_like(v) * 0.5
        torch.save(pl, ckpt_path)
    wrapper = tmp_path / "pywrap.sh"
    wrapper.write_text(_EVAL_STUB.replace("__REAL_PYTHON__", sys.executable), encoding="utf-8")
    wrapper.chmod(0o755)
    if stale_candidate_json:
        cand = work_root / "wise_ft" / "eval_candidate"
        cand.mkdir(parents=True, exist_ok=True)
        (cand / "reasoning.json").write_text('{"runs": [{"mean_acc": 0.99}]}', encoding="utf-8")
        (cand / "mc.json").write_text('{"mean_acc_norm": 0.99}', encoding="utf-8")
    env = dict(os.environ)
    env["PYTHON"] = str(wrapper)
    env.update(env_extra)
    return subprocess.run(
        [
            "bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
            "--variant", "looped_engram_50m_v4",
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--skip-3a", "--skip-3b", "--no-eval-between", "--enable-wise-ft",
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, env=env, timeout=600,
    )


def test_p1_8_e2e_promote_when_candidate_wins(tmp_path: Path):
    res = _run_runner_wise_ft(tmp_path, {"STUB_CAND_ACC": "0.6", "STUB_BASE_ACC": "0.5"})
    assert res.returncode == 0, res.stderr
    assert "PROMOTE" in res.stdout
    best = tmp_path / "run" / "ckpt_best.pt"
    merged = tmp_path / "run" / "wise_ft" / "ckpt_wise.pt"
    assert best.exists() and merged.exists()
    assert best.read_bytes() == merged.read_bytes()
    assert not (tmp_path / "run" / "ckpt_best.pt.tmp").exists()  # atomic publish cleaned up


def test_p1_8_e2e_fallback_when_candidate_regresses(tmp_path: Path):
    res = _run_runner_wise_ft(tmp_path, {"STUB_CAND_ACC": "0.4", "STUB_BASE_ACC": "0.5"})
    assert res.returncode == 0, res.stderr
    assert "FALLBACK" in res.stdout
    best = tmp_path / "run" / "ckpt_best.pt"
    baseline = tmp_path / "run" / "stage3b" / "ckpt_final.pt"
    assert best.read_bytes() == baseline.read_bytes()


def test_p1_8_e2e_eval_failure_ignores_stale_json(tmp_path: Path):
    """Stale candidate JSON from a prior run must never promote a failed candidate:
    eval dirs are wiped and eval exit codes are checked explicitly."""
    res = _run_runner_wise_ft(tmp_path, {"STUB_EVAL_FAIL": "1"}, stale_candidate_json=True)
    assert res.returncode == 0, res.stderr
    assert "REJECT" in res.stdout and "FALLBACK" in res.stdout
    assert "PROMOTE" not in res.stdout
    best = tmp_path / "run" / "ckpt_best.pt"
    baseline = tmp_path / "run" / "stage3b" / "ckpt_final.pt"
    assert best.read_bytes() == baseline.read_bytes()


def test_p1_8_e2e_retention_gate_rejection_falls_back(tmp_path: Path):
    # P1-4: the runner now defaults to --keep-engram-from ft when no engram alpha
    # is configured (verbatim engram copy passes the retention gate even when
    # perturbed); force engram averaging via WISE_FT_ENGRAM_ALPHA so the perturbed
    # engram actually trips the retention gate.
    res = _run_runner_wise_ft(tmp_path, {"WISE_FT_ENGRAM_ALPHA": "0.3"}, perturb_engram=True)
    assert res.returncode == 0, res.stderr
    assert "retention gate" in res.stdout and "FALLBACK" in res.stdout
    best = tmp_path / "run" / "ckpt_best.pt"
    baseline = tmp_path / "run" / "stage3b" / "ckpt_final.pt"
    assert best.read_bytes() == baseline.read_bytes()
    assert not (tmp_path / "run" / "wise_ft" / "ckpt_wise.pt").exists()  # rejected merge wrote nothing
