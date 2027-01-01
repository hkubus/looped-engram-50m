"""Regression tests for Stage 3+4 pipeline, SFT/GRPO training, eval, and chat fixes."""

from __future__ import annotations

import json
import math
import os
import random
import re
import stat
import subprocess
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import chat
import eval_mc
import eval_probes
import eval_reasoning as er
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo
import train_sft
from config import ModelConfig
from model import ModelOutput, build_model
from scripts import merge_wise_ft, prepare_stage3_sft as p3

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE34_SCRIPT = REPO_ROOT / "scripts" / "run_stage34_v3.sh"


class _SimpleTokenizer:
    """Minimal word/piece tokenizer for CPU unit tests."""

    eos_token_id = 2
    pad_token_id = 0
    bos_token_id = None
    vocab_size = 128

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<think>": 3,
            "</think>": 4,
            "\n": 5,
            "####": 6,
        }
        self._i2s: dict[int, str] = {v: k for k, v in self._s2i.items()}
        self._next = 10

    def convert_tokens_to_ids(self, tok: str):
        return self._s2i.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        tokens = re.findall(r"<\|[^|]+\|>|</?think>|####|\n|\S+", text)
        ids: list[int] = []
        for t in tokens:
            if t not in self._s2i:
                idx = self._next % self.vocab_size
                while idx in self._i2s:
                    idx = (idx + 1) % self.vocab_size
                self._s2i[t] = idx
                self._i2s[idx] = t
                self._next += 1
            ids.append(self._s2i[t])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = [self._i2s.get(int(i), f"t{i}") for i in ids]
        return " ".join(parts).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")


def _tiny_v4_cfg(**overrides) -> ModelConfig:
    kw = dict(
        variant="looped_engram_50m_v4",
        is_looped=True,
        vocab_size=128,
        d_emb=16,
        dim=32,
        n_heads=2,
        n_kv_heads=2,
        d_ff=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        use_engram=True,
        engram_version=4,
        engram_1gram=True,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_d_head=4,
        engram_core_layer_idx=0,
        use_quad_rbf_head=True,
        use_fused_ops=False,
        engram_dropout=0.0,
        eot_token_id=None,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


# ---------------------------------------------------------------------------
# scripts/run_stage34_v3.sh: non-dry-run hard_gate & WiSE-FT integration tests
# ---------------------------------------------------------------------------


def _make_stub_python(stub_path: Path, behavior_py: str) -> None:
    stub_path.write_text(
        f"#!{sys.executable}\n{behavior_py}\n",
        encoding="utf-8",
    )
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IXUSR)


def test_run_stage34_v3_dry_run_new_flags_and_gkd_guards(tmp_path: Path):
    """Verify presets, GRPO loop/seq flags, WiSE-FT PLE alpha, and GKD validation."""
    env = os.environ.copy()
    env["WISE_FT_ENGRAM_PLE_ALPHA"] = "0.5"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            "/tmp/s2.pt",
            "--data-dir",
            "/tmp/data",
            "--work-root",
            str(tmp_path / "work"),
            "--resume",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "--preset stage3a" in out
    assert "--preset stage3b" in out
    assert "--min-loops 4" in out and "--max-loops 8" in out
    assert "--max-seq-len 2048" in out
    assert "--resume auto" in out
    # WiSE-FT candidate eval must include --loop-ensemble matching baseline.
    assert out.count("--loop-ensemble 4,6,8") >= 5
    # With WISE_FT_ENGRAM_PLE_ALPHA set and WISE_FT_ENGRAM_ALPHA unset, must emit --engram-alpha 1.0.
    assert "--engram-alpha 1.0" in out
    assert "--engram-ple-alpha 0.5" in out
    assert "--keep-engram-from ft" not in out
    # Dry-run must not create work-root directories.
    assert not (tmp_path / "work").exists()

    # On-policy GKD rejects offline logits dir cleanly.
    env_bad_gkd = os.environ.copy()
    env_bad_gkd["GKD_TEACHER_LOGITS_DIR"] = "/tmp/offline_logits"
    proc_bad = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            "/tmp/s2.pt",
            "--data-dir",
            "/tmp/data",
            "--work-root",
            str(tmp_path / "work_gkd"),
            "--enable-gkd",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env_bad_gkd,
    )
    assert proc_bad.returncode == 2
    assert "GKD_TEACHER_VLLM_URL" in proc_bad.stderr

    # On-policy GKD with vLLM URL defaults --gkd-prompts to stage3b.jsonl.
    env_ok_gkd = os.environ.copy()
    env_ok_gkd["GKD_TEACHER_VLLM_URL"] = "http://127.0.0.1:8000"
    proc_ok = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            "/tmp/s2.pt",
            "--data-dir",
            "/tmp/data",
            "--work-root",
            str(tmp_path / "work_gkd_ok"),
            "--enable-gkd",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env_ok_gkd,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "--gkd-prompts /tmp/data/stage3b.jsonl" in proc_ok.stdout
    assert "--teacher-logits-dir" not in proc_ok.stdout


def test_run_stage34_v3_skip_prechecks_fail_fast(tmp_path: Path):
    """--skip-3a and --skip-3b must fail fast when required checkpoints do not exist."""
    work = tmp_path / "work"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(tmp_path / "data"),
            "--work-root",
            str(work),
            "--skip-prep",
            "--skip-3a",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 2
    assert "skip-3a" in proc.stderr


def test_run_stage34_v3_non_dry_run_hard_gate_and_wise_ft_promotion(tmp_path: Path):
    """End-to-end non-dry-run integration test covering:
    1) hard_gate parsing live eval_reasoning runs[*].tasks[*] and MC tasks[*]
    2) hard_gate failing closed on missing extract_rate even when min_acc=0
    3) stale GKD ckpt ignored when ENABLE_GKD=0
    4) WiSE-FT sweep guarding retention/eval rejections, using --loop-ensemble,
       selecting the best passing candidate, and atomically publishing ckpt_best.pt.
    """
    work = tmp_path / "work"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "stage3a.jsonl").write_text("{}\n", encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text("{}\n", encoding="utf-8")

    # Pre-create Stage 3a, Stage 3b, stale GKD, and stale eval/wise artifacts.
    for sub in ("sft_3a", "sft_3b", "gkd", "eval", "wise_ft"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    (work / "sft_3a" / "ckpt_final.pt").write_bytes(b"STAGE3A_CKPT")
    (work / "sft_3b" / "ckpt_final.pt").write_bytes(b"STAGE3B_CKPT")
    (work / "gkd" / "ckpt_final.pt").write_bytes(b"STALE_GKD_CKPT")
    (work / "eval" / "stale.json").write_text("{}", encoding="utf-8")
    (work / "wise_ft" / "stale.pt").write_bytes(b"STALE")

    grpo_log = tmp_path / "grpo_calls.json"
    stub_py = tmp_path / "stub_py"
    _make_stub_python(
        stub_py,
        f"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})

args = sys.argv[1:]
if args and args[0] == "-":
    # Inline script passed on stdin (hard_gate / score comparison).
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)

script = Path(args[0]).name if args else ""

def _flag(name, default=""):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default

if script == "eval_chat_smoke.py":
    Path(_flag("--out")).write_text("ok\\n")
    Path(_flag("--out-json")).write_text(json.dumps({{
        "ok": True, "n_turns": 10, "n_truncated": 0, "n_empty": 0,
        "gate": {{"passed": True}},
    }}))
    sys.exit(0)

if script == "eval_mc.py":
    out_p = Path(_flag("--out-json"))
    loops_s = _flag("--loop-ensemble", "")
    loops = [int(x) for x in loops_s.split(",") if x.strip()]
    assert loops == [4, 6, 8], f"expected --loop-ensemble 4,6,8, got {{loops_s!r}}"
    ckpt_name = Path(_flag("--checkpoint")).name
    task_names = [t for t in _flag("--tasks", "hellaswag").split(",") if t]
    if out_p.name.startswith("gate"):
        tasks = [
            {{
                "task": name,
                "kind": "mc",
                "acc": 0.56,
                "acc_norm": 0.56,
                "n": 200,
                "truncated_count": 0,
                "unscored_count": 0,
                "items_fully_unscored": 0,
                "ensemble": {{
                    "per_loop": [
                        {{"num_loops": 4, "acc_norm": 0.54}},
                        {{"num_loops": 6, "acc_norm": 0.55}},
                        {{"num_loops": 8, "acc_norm": 0.56}},
                    ]
                }},
            }}
            for name in task_names
        ]
        payload = {{"mean_acc_norm": 0.56, "mean_acc": 0.56, "tasks": tasks}}
    elif out_p.name == "final_mc.json":
        payload = {{
            "mean_acc_norm": 0.50,
            "mean_acc": 0.50,
            "tasks": [
                {{
                    "task": "hellaswag",
                    "ensemble": {{
                        "per_loop": [
                            {{"num_loops": 4, "acc_norm": 0.48}},
                            {{"num_loops": 6, "acc_norm": 0.49}},
                            {{"num_loops": 8, "acc_norm": 0.50}},
                        ]
                    }},
                }}
            ],
        }}
    elif "a0.3" in ckpt_name:
        # Candidate a0.3 regresses below baseline -> rejected by --eval-gate (exit 4).
        payload = {{
            "mean_acc_norm": 0.40,
            "mean_acc": 0.40,
            "tasks": [
                {{
                    "task": "hellaswag",
                    "ensemble": {{
                        "per_loop": [
                            {{"num_loops": 4, "acc_norm": 0.39}},
                            {{"num_loops": 6, "acc_norm": 0.395}},
                            {{"num_loops": 8, "acc_norm": 0.40}},
                        ]
                    }},
                }}
            ],
        }}
    elif "a0.5" in ckpt_name:
        # Candidate a0.5 improves over baseline -> promoted!
        payload = {{
            "mean_acc_norm": 0.54,
            "mean_acc": 0.54,
            "tasks": [
                {{
                    "task": "hellaswag",
                    "ensemble": {{
                        "per_loop": [
                            {{"num_loops": 4, "acc_norm": 0.51}},
                            {{"num_loops": 6, "acc_norm": 0.53}},
                            {{"num_loops": 8, "acc_norm": 0.54}},
                        ]
                    }},
                }}
            ],
        }}
    else:
        payload = {{"mean_acc_norm": 0.50, "mean_acc": 0.50}}
    out_p.write_text(json.dumps(payload))
    sys.exit(0)

if script == "eval_reasoning.py":
    out_p = Path(_flag("--output"))
    mode = os.environ.get("TEST_REAS_MODE", "pass")
    if mode == "fail_empty_extract":
        payload = {{"mode": "checkpoint", "runs": []}}
    else:
        task_names = [t for t in _flag("--tasks", "gsm8k").split(",") if t]
        acc_by_task = {{
            "svamp": 0.10, "gsm8k": 0.10, "bbh_bool": 0.60,
            "bbh_nav": 0.60, "bbh_track3": 0.40,
        }}
        payload = {{
            "mode": "checkpoint",
            "runs": [
                {{
                    "num_loops": 4,
                    "mean_acc": 0.36,
                    "tasks": [
                        {{"task": name, "acc": acc_by_task.get(name, 0.40),
                          "extract_rate": 0.85,
                          "closed_think_rate": 1.0}}
                        for name in task_names
                    ],
                }},
                {{
                    "num_loops": 6,
                    "mean_acc": 0.37,
                    "tasks": [
                        {{"task": name, "acc": acc_by_task.get(name, 0.40) + 0.01,
                          "extract_rate": 0.88,
                          "closed_think_rate": 1.0}}
                        for name in task_names
                    ],
                }},
                {{
                    "num_loops": 8,
                    "mean_acc": 0.38,
                    "tasks": [
                        {{"task": name, "acc": acc_by_task.get(name, 0.40) + 0.02,
                          "extract_rate": 0.90,
                          "closed_think_rate": 1.0}}
                        for name in task_names
                    ],
                }},
            ],
        }}
    out_p.write_text(json.dumps(payload))
    sys.exit(0)

if script == "train_grpo.py":
    Path({str(grpo_log)!r}).write_text(json.dumps({{"args": args}}))
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"GRPO_FINAL_CKPT")
    sys.exit(0)

if script == "merge_wise_ft.py":
    if "--eval-gate" in args:
        from scripts import merge_wise_ft
        # Delegate directly to the real merge_wise_ft.py --eval-gate implementation.
        rc = merge_wise_ft.main(args[1:])
        sys.exit(rc)
    alpha = _flag("--alpha")
    if alpha == "0.2":
        # Simulate retention-gate rejection (exit 3); sweep must continue!
        sys.exit(3)
    out_ckpt = Path(_flag("--out"))
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_ckpt.write_bytes(f"WISE_CKPT_a{{alpha}}".encode())
    sys.exit(0)

raise SystemExit(f"unexpected stub invocation: {{args}}")
""",
    )

    env = os.environ.copy()
    env["PY"] = str(stub_py)
    env["ENABLE_GKD"] = "0"
    env["WISE_FT_ALPHAS"] = "0.2,0.3,0.5"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work),
            "--skip-prep",
            "--skip-3a",
            "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "hard-gate PASS:" in proc.stdout
    # Stale eval/wise files must have been wiped.
    assert not (work / "eval" / "stale.json").exists()
    assert not (work / "wise_ft" / "stale.pt").exists()
    # Stale GKD checkpoint must NOT be adopted when ENABLE_GKD=0.
    grpo_args = json.loads(grpo_log.read_text())["args"]
    ckpt_arg = grpo_args[grpo_args.index("--ckpt") + 1]
    assert ckpt_arg.endswith("sft_3b/ckpt_final.pt")
    # Best passing WiSE-FT candidate (alpha=0.5) must be published atomically as ckpt_best.pt.
    assert (work / "ckpt_best.pt").read_bytes() == b"WISE_CKPT_a0.5"
    assert not (work / "ckpt_best.pt.tmp").exists()

    # Fail-closed check: empty reasoning runs with min_acc=0.0 must STILL fail on extract_rate!
    env_fail = env.copy()
    env_fail["TEST_REAS_MODE"] = "fail_empty_extract"
    env_fail["GATE_REASONING_MIN_ACC"] = "0.0"
    env_fail["GATE_REASONING_MIN_EXTRACT"] = "0.60"
    proc_fail = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work),
            "--skip-prep",
            "--skip-3a",
            "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env_fail,
    )
    assert proc_fail.returncode != 0
    assert "reasoning extract 0.0000 < 0.6" in proc_fail.stderr


# ---------------------------------------------------------------------------
# train_sft.py: dynamic-pad real-token budget & zero per-step D2H sync
# ---------------------------------------------------------------------------


def test_train_sft_dynamic_pad_real_token_budget(tmp_path: Path):
    """Under --no-pack + dynamic padding, total_steps must be sized from actual
    real tokens per step (not tokens_per_step * real_probe / padded_probe)."""
    tok = _SimpleTokenizer()
    jsonl = tmp_path / "short_sft.jsonl"
    # Short examples (~12 tokens each) while seq_len=64 with pad_multiple=8.
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Compute {i} plus 1"},
                {"role": "assistant", "content": f"The answer is {i + 1}."},
            ]
        }
        for i in range(40)
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "sft_out"
    args = train_sft.parse_args(
        [
            "--variant",
            "looped_engram_50m_v4",
            "--sft-data",
            str(jsonl),
            "--out-dir",
            str(out_dir),
            "--seq-len",
            "64",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-tokens",
            "120",
            "--max-steps",
            "0",
            "--pad-multiple",
            "8",
            "--bucket-window-mult",
            "2",
            "--lr",
            "1e-4",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--no-compile",
            "--no-fused-ops",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--log-every",
            "10",
            "--save-every",
            "0",
        ]
    )
    overrides = dict(
        vocab_size=128,
        d_emb=16,
        dim=32,
        n_heads=2,
        n_kv_heads=2,
        d_ff=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_d_head=4,
    )
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=overrides)
    # tokens_per_step = 2 * 1 * 64 = 128, so the old formula (~128 * 0.9 = 115) would have
    # set total_steps=1 and stopped at <= 2 steps (~40 tokens). The fixed formula uses actual
    # real_probe (~20-35 real tok/step), scheduling >= 3 steps and delivering >= 120 real tokens.
    assert res["total_steps"] >= 3
    assert res["tokens_seen"] >= 120


def test_train_sft_unified_nonfinite_skip_single_host_read():
    # Posttrain-opt-30 P1-32: all optimizers use one unified non-finite skip path
    # (never advance optimizer/tokens_seen on a skipped step) with one host read.
    src = (REPO_ROOT / "train_sft.py").read_text(encoding="utf-8")
    assert src.count("step_nonfinite.item()") <= 1
    assert "sft_step_skipped = True" in src
    assert "sft_step_skipped" in src


# ---------------------------------------------------------------------------
# train_grpo.py: ref-ckpt Engram guard, arithmetic alias, top-k fallback,
# DAPO truncation, GSPO loss-norm, max_trained_loops clamp, prompt sorting
# ---------------------------------------------------------------------------


def test_grpo_accepts_stage3b_arithmetic_tier1_and_legacy_alias(tmp_path: Path):
    """Stage 3b arithmetic_tier1 stamps eval_task='gsm8k', and legacy 'arithmetic'
    rows are also accepted via alias in VerifiablePromptPool."""
    assert p3._STAGE3B_ROW_META["arithmetic_tier1"] == ("gsm8k", 1)

    jsonl = tmp_path / "prompts.jsonl"
    rows = [
        {"question": "What is 7 + 8?", "answer": "15", "eval_task": "gsm8k", "tier": 1},
        {"question": "What is 9 + 6?", "answer": "15", "eval_task": "arithmetic", "tier": 1},
        {"question": "Unsupported task", "answer": "A", "eval_task": "mc", "tier": 1},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    pool = train_grpo.VerifiablePromptPool(prompt_jsonl=str(jsonl), seed=0)
    assert len(pool.jsonl_prompts) == 2
    assert all(p.eval_task == "gsm8k" for p in pool.jsonl_prompts)


def test_grpo_ref_ckpt_engram_sharing_guard_and_resume_conflict(tmp_path: Path):
    """Distinct --ref-ckpt Engram weights must not be overwritten by policy Engram,
    and resuming with a different --ref-ckpt must raise ValueError."""
    cfg = _tiny_v4_cfg()
    torch.manual_seed(0)
    m_pol = build_model(cfg, load_canon_from_tokenizer=False)
    torch.manual_seed(1)
    m_ref = build_model(cfg, load_canon_from_tokenizer=False)
    # Ensure Engram tables differ sharply between policy and reference.
    with torch.no_grad():
        for p in m_ref.engram_table.parameters():
            p.fill_(3.5)

    pol_ckpt = tmp_path / "pol.pt"
    ref_ckpt = tmp_path / "ref.pt"
    other_ref_ckpt = tmp_path / "ref2.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": m_pol.state_dict()}, pol_ckpt)
    torch.save({"config": cfg.to_dict(), "model_state_dict": m_ref.state_dict()}, ref_ckpt)
    torch.save({"config": cfg.to_dict(), "model_state_dict": m_ref.state_dict()}, other_ref_ckpt)

    built_models: list[nn.Module] = []
    orig_build = train_grpo.build_model

    def _spy_build(*a, **kw):
        m = orig_build(*a, **kw)
        built_models.append(m)
        return m

    out_dir = tmp_path / "grpo_out"
    tok = _SimpleTokenizer()
    args = train_grpo.parse_args(
        [
            "--ckpt",
            str(pol_ckpt),
            "--ref-ckpt",
            str(ref_ckpt),
            "--out-dir",
            str(out_dir),
            "--kl-coef",
            "0.1",
            "--engram-lr-mult",
            "0.0",
            "--max-steps",
            "1",
            "--prompts-per-step",
            "1",
            "--group-size",
            "2",
            "--max-new-tokens",
            "6",
            "--max-seq-len",
            "64",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--think-mode",
            "none",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-fused-ops",
            "--eval-every",
            "0",
            "--save-every",
            "1",
            "--max-resample-attempts",
            "0",
        ]
    )
    train_grpo.build_model = _spy_build
    try:
        train_grpo.train_grpo(args, tokenizer=tok)
    finally:
        train_grpo.build_model = orig_build

    assert len(built_models) >= 2
    pol_m, ref_m = built_models[0], built_models[1]
    assert ref_m.engram_table is not pol_m.engram_table
    ref_mean = float(next(ref_m.engram_table.parameters()).mean().item())
    assert abs(ref_mean - 3.5) < 1e-4, f"ref_model Engram table overwritten: mean={ref_mean}"

    # Resuming with a conflicting --ref-ckpt must raise ValueError.
    resume_args = train_grpo.parse_args(
        [
            "--resume",
            "auto",
            "--ref-ckpt",
            str(other_ref_ckpt),
            "--out-dir",
            str(out_dir),
            "--kl-coef",
            "0.1",
            "--max-steps",
            "2",
            "--think-mode",
            "none",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-fused-ops",
        ]
    )
    with pytest.raises(ValueError, match="--ref-ckpt.*conflicts"):
        train_grpo.train_grpo(resume_args, tokenizer=tok)


def test_grpo_sample_top_k_prefilter_fallback_on_high_entropy():
    """When top-k mass < top_p, _sample_next_token must fall back to full-vocab sort
    so tokens outside top-k remain reachable."""
    vocab = 32
    # Uniform logits: top_k=4 holds only 4/32 = 0.125 < top_p=0.95.
    logits = torch.zeros((256, vocab), dtype=torch.float32)
    gen = torch.Generator().manual_seed(123)
    sampled, lps = train_grpo._sample_next_token(
        logits,
        temperature=1.0,
        top_p=0.95,
        generator=gen,
        top_k_prefilter=4,
        return_logprob=True,
    )
    assert lps is not None
    # With fallback active, tokens >= 4 must be sampled frequently (expected ~87.5%).
    assert int((sampled >= 4).sum().item()) > 150
    expected_lp = -math.log(vocab)
    assert torch.allclose(lps, torch.full_like(lps, expected_lp), atol=1e-5)


def test_grpo_dapo_overlong_truncation_uses_eff_max_new():
    """Rollout truncated by max_seq_len - len(prompt) < max_new_tokens must be flagged overlong."""
    pr = train_grpo.GRPOPrompt("arithmetic", "gsm8k", "q", "4")

    class _Pool:
        def sample(self, n, step_frac=None):
            return [pr for _ in range(n)]

    # Prompt length 56 with max_seq_len=64 -> eff_max_new = 8 (much less than max_new_tokens=32).
    def _gen(prompts):
        p_ids = [[1] * 56 for _ in prompts]
        # Rollout 0 hits eff_max_new=8 without stop token (truncated!).
        # Rollout 1 finishes cleanly with stop token 2 at len 4.
        comps = [[[10, 11, 12, 13, 14, 15, 16, 17], [10, 11, 12, 2]] for _ in prompts]
        return p_ids, comps

    def _score(prompt, comp_ids):
        return rt.RewardBreakdown(
            total=1.0 if comp_ids[-1] == 2 else 0.0,
            correct=(comp_ids[-1] == 2),
            correct_reward=1.0 if comp_ids[-1] == 2 else 0.0,
            format_ok=True,
            format_reward=0.0,
            length_penalty=0.0,
            loop_detected=False,
            unclosed_think=False,
            loop_penalty=0.0,
            pred="4",
            think_tokens=0,
            total_tokens=len(comp_ids),
        )

    out = train_grpo.collect_dynamic_rollout_groups(
        _Pool(),
        n_slots=1,
        max_resample_attempts=0,
        generate_fn=_gen,
        score_fn=_score,
        mask_overlong=True,
        mask_unclosed_think=False,
        max_new_tokens=32,
        max_seq_len=64,
        stop_ids={2},
    )
    assert out["overlong_excluded_rollouts"] == 1


def test_grpo_gspo_loss_norm_default_and_warning():
    args_seq = train_grpo.parse_args(["--ratio-mode", "seq", "--top-p", "1.0"])
    assert args_seq.loss_norm == "token_mean"
    args_tok = train_grpo.parse_args(["--ratio-mode", "token"])
    assert args_tok.loss_norm == "const_max_len"
    with pytest.warns(RuntimeWarning, match="const_max_len"):
        args_warn = train_grpo.parse_args(
            ["--ratio-mode", "seq", "--top-p", "1.0", "--loss-norm", "const_max_len"]
        )
    assert args_warn.loss_norm == "const_max_len"


def test_grpo_generate_grouped_rollouts_sorted_preserves_order():
    torch.manual_seed(0)
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()
    tok = _SimpleTokenizer()
    prompts = [
        train_grpo.GRPOPrompt("arithmetic", "gsm8k", "one two three four five six seven", "1"),
        train_grpo.GRPOPrompt("arithmetic", "gsm8k", "short", "2"),
        train_grpo.GRPOPrompt("arithmetic", "gsm8k", "medium prompt here now", "3"),
    ]
    p_ids, grouped = train_grpo.generate_grouped_rollouts(
        model,
        tok,
        prompts,
        group_size=1,
        rollout_batch_size=2,
        max_new_tokens=4,
        max_seq_len=64,
        num_loops=2,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
    )
    # Solo greedy decode for each prompt must match its returned slot exactly.
    for idx, ids in enumerate(p_ids):
        solo = train_grpo.generate_rollouts_batch(
            model,
            tok,
            [ids],
            max_new_tokens=4,
            max_seq_len=64,
            num_loops=2,
            temperature=0.0,
            top_p=1.0,
            device=torch.device("cpu"),
            allow_left_pad=False,
        )[0]
        assert grouped[idx][0] == solo


# ---------------------------------------------------------------------------
# prepare_sft_reasoning.py: Orca decimals, SciQ support, <think> guard, pre-quota
# ---------------------------------------------------------------------------


def test_prepare_sft_orca_decimal_and_leading_dot_extraction():
    assert psr._extract_strict_orca_answer("Compute steps.\nSo the answer is 3.14.") == "3.14"
    assert psr._extract_strict_orca_answer("Compute steps.\nThe answer is .5.") == "0.5"
    assert psr._extract_strict_orca_answer("Compute steps.\nThe answer is -.5.") == "-0.5"
    assert psr._extract_strict_orca_answer("Compute steps.\nThe answer is 42.") == "42"
    assert psr._extract_strict_orca_answer("Value = .25") == "0.25"


def test_prepare_sft_sciq_support_and_think_tag_rejection_and_pre_quota():
    tok = _SimpleTokenizer()

    # SciQ MC replay must prepend support matching eval_mc.py.
    sciq_row = {
        "support": "Photosynthesis converts sunlight into chemical energy.",
        "question": "What process converts sunlight into chemical energy?",
        "correct_answer": "photosynthesis",
    }
    mc = psr.format_mc_replay_row(sciq_row, tok, source_tag="mc_replay_sciq")
    assert mc is not None
    assert mc[0]["raw_prompt"].startswith("Photosynthesis converts sunlight")
    assert "\nQuestion: What process converts sunlight" in mc[0]["raw_prompt"]

    # Central <think> / </think> rejection across formatters.
    assert psr.format_gsm8k_row(
        {"question": "What is 2+2?", "answer": "<think>hi</think> 2+2=4\n#### 4"},
        tok,
        min_think_tokens=1,
    ) is None
    assert psr.format_metamath_row(
        {"query": "What is 2+2?", "response": "<think>2+2=4</think> The answer is: 4"},
        tok,
        min_think_tokens=1,
    ) is None
    assert psr.format_svamp_row(
        {"question_concat": "<think>x</think> What is 2+2?", "Equation": "2+2", "Answer": "4"},
        tok,
        min_think_tokens=1,
    ) is None
    assert psr.format_mc_replay_row(
        {"question": "Q <think>bad</think>", "correct_answer": "yes"}, tok
    ) is None
    assert psr.format_pretrain_replay_row(
        {"text": "hello " * 20 + "</think> " + "world " * 20}, tok, min_tokens=5
    ) is None

    # Pre-quota filtering in format_smoltalk_row drops contaminated rows before counting.
    cf = rt.ContaminationFilter(ngram_size=5, overlap_threshold=0.70)
    eval_q = "Natalia sold clips to 48 of her friends in April and half as many in May."
    cf.add_eval_text(eval_q)
    row_contam = {
        "messages": [
            {"role": "user", "content": eval_q},
            {"role": "assistant", "content": "She sold 72 clips in total."},
        ]
    }
    assert psr.format_smoltalk_row(row_contam, tok, "smoltalk", contamination_filter=cf) is None


# ---------------------------------------------------------------------------
# reasoning_tasks.py & eval_reasoning.py: think_mode="none", sci-notation,
# BBH dual-answer, extraction priority, linear repetition scan, think decode
# ---------------------------------------------------------------------------


def test_think_mode_none_length_penalty_and_partial_credit():
    """In think_mode='none', unbounded plain CoT receives the same length penalty as
    a <think> response of equal word count, and partial credit still works."""
    plain_400 = " ".join(f"step{i}" for i in range(398)) + "\n#### 42"
    think_400 = "<think>\n" + " ".join(f"step{i}" for i in range(396)) + "\n</think>\n#### 42"
    rb_plain = rt.score_grpo_response(
        "gsm8k",
        plain_400,
        "42",
        think_mode="none",
        soft_think_tokens=100,
        max_think_tokens=300,
        max_length_penalty=0.25,
    )
    rb_think = rt.score_grpo_response(
        "gsm8k",
        think_400,
        "42",
        think_mode="none",
        soft_think_tokens=100,
        max_think_tokens=300,
        max_length_penalty=0.25,
    )
    assert rb_plain.length_penalty == pytest.approx(0.25)
    assert rb_plain.length_penalty == pytest.approx(rb_think.length_penalty)

    # Partial credit works on plain CoT in think_mode='none'.
    prompt = "Alice has 12 apples and buys 5 more, then gives away 3. How many remain?"
    wrong_plain = "First 12 + 5 = 17 apples.\nThen 17 - 3 = 14.\n#### 15"
    rb_partial = rt.score_grpo_response(
        "gsm8k",
        wrong_plain,
        "14",
        prompt=prompt,
        tier=2,
        think_mode="none",
        max_partial_credit=0.15,
    )
    assert rb_partial.correct is False
    assert rb_partial.partial_credit > 0.0


def test_sci_notation_and_extraction_priority_and_bbh_dual_answer():
    assert rt._MAX_SAFE_SCI_EXPONENT == 12
    assert er.extract_numeric_answer("#### 1e2") == "100"
    assert er.extract_numeric_answer("\\boxed{2.5e3}") == "2500"
    assert er.extract_numeric_answer("#### 1e999999") is None

    # Explicit "answer is" must beat a trailing bare number on a later line.
    assert er.extract_numeric_answer("The answer is 42.\nNote: 3 apples") == "42"
    assert er.extract_numeric_answer("The answer is 42.") == "42"

    # BBH dual-answer reward hole: contradictory \boxed{False}\nTrue fails format_ok.
    rb_dual = rt.score_grpo_response(
        "bbh_bool",
        "<think>\ncheck the expression\n</think>\n\\boxed{False}\nTrue",
        "False",
        think_mode="optional",
    )
    assert rb_dual.format_ok is False
    assert rb_dual.format_reward == 0.0

    # Consistent clean BBH last line still passes format_ok.
    rb_clean = rt.score_grpo_response(
        "bbh_bool",
        "<think>\ncheck the expression\n</think>\nFalse",
        "False",
        think_mode="optional",
    )
    assert rb_clean.format_ok is True


def test_detect_repetition_loop_linear_scan_parity():
    """Linear substring repeat detector must match the original regex across edge cases."""
    ref_re = re.compile(r"(.{2,80}?)\1{4,}")

    def ref_has_repeat(s: str) -> bool:
        for m in ref_re.finditer(s):
            if len(m.group(0)) >= 30 and m.group(1).strip():
                return True
        return False

    cases = [
        "",
        "short normal text",
        "ab" * 14,  # 28 chars < 30 -> False
        "ab" * 15,  # 30 chars -> True
        "abcd" * 7 + "ab",  # 30 chars but only 7 full copies (28 < 30) -> False
        "abcd" * 8,  # 32 chars -> True
        "abcde" * 5,  # 25 < 30 -> False
        "abcde" * 6,  # 30 -> True
        "123456" * 5,  # 30 -> True
        "1234567" * 4 + "123456",  # 34 < 35 -> False
        "1234567" * 5,  # 35 -> True
        ("x" + "y" * 79) * 5,  # L=80, k=5 -> True
        "   " * 20,  # whitespace only -> False
        "prefix text " + "alpha-beta " * 5 + " suffix",
        "line1\n" + "cycle123" * 5 + "\nline3",
    ]
    rng = random.Random(7)
    alphabet = "abcd ef"
    for _ in range(100):
        s = "".join(rng.choice(alphabet) for _ in range(120))
        cases.append(s)

    for s in cases:
        assert rt._has_repeated_substring_loop(s) == ref_has_repeat(s), f"mismatch on {s!r}"


def test_eval_reasoning_candidate_id_think_decode_and_no_exit_hiddens():
    """Think tag tracking skips decode on non-tag tokens, enforces max_think_tokens,
    and does not request return_exit_hiddens=True for quad logits mode."""

    class _CountingTok(_SimpleTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.decode_calls = 0

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            self.decode_calls += 1
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    tok = _CountingTok()
    open_id = tok.encode("<think>")[0]
    word_id = tok.encode("step")[0]
    ans_id = tok.encode("42")[0]
    eos_id = tok.eos_token_id

    # Scripted sequence: <think>, step, step, step, step, 42, eos
    scripted = [open_id, word_id, word_id, word_id, word_id, ans_id, eos_id]

    class _ScriptedQuadModel(nn.Module):
        use_quad_rbf_head = True

        def __init__(self) -> None:
            super().__init__()
            self.step = 0
            self.saw_return_exit_hiddens = False

        def _project_logits_from_emb(self, h, q_emb=None):
            return h

        def forward(
            self,
            x,
            num_loops=None,
            return_logits=True,
            return_final_hidden=False,
            return_exit_hiddens=False,
            loopcd_mode="none",
            loopcd_early_loop=1,
            loopcd_alpha=0.0,
            loopcd_beta=0.0,
            loopcd_mask_plausibility=False,
        ):
            if return_exit_hiddens:
                self.saw_return_exit_hiddens = True
            B, T = x.shape
            logits = torch.full((B, T, tok.vocab_size), -10.0)
            nxt = scripted[min(self.step, len(scripted) - 1)]
            logits[:, -1, nxt] = 10.0
            self.step += 1
            return ModelOutput(
                logits=logits if return_logits else None,
                final_hidden=logits if return_final_hidden else None,
                final_quad_hidden=torch.zeros_like(logits) if return_final_hidden else None,
                loopcd_early_hidden=torch.zeros_like(logits) if loopcd_mode == "logits" else None,
                loopcd_early_quad=torch.zeros_like(logits) if loopcd_mode == "logits" else None,
            )

    model = _ScriptedQuadModel()
    prompt_ids = tok.encode("Q:")
    out = er._generate_custom_exact_batch(
        model,
        tok,
        [prompt_ids],
        max_new_tokens=10,
        max_think_tokens=2,
        max_seq_len=64,
        num_loops=4,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
        loopcd_mode="logits",
        loopcd_alpha=0.5,
    )
    assert model.saw_return_exit_hiddens is False
    assert "</think>" in out[0]
    # Only the first encounter of `word_id` + tag tokens + final output decode needed decode()
    # (far fewer than decoding every step).
    assert tok.decode_calls <= 5


# ---------------------------------------------------------------------------
# eval_mc.py & eval_probes.py: Quad-RBF early logits, NaN guard, left-truncation,
# adaptive hidden_ortho clamp, loop-scaling hidden path & final_only, OOM backoff
# ---------------------------------------------------------------------------


def test_eval_mc_quad_early_logits_parity():
    """_score_hidden_chunks must project early_comp_h with early_comp_q via quad_proj."""
    torch.manual_seed(0)
    M, D, V = 5, 8, 16
    w = torch.randn(V, D)
    w2 = (w * w) - (w * w).mean(dim=0, keepdim=True)
    c_det = 0.7

    def quad_proj(h, q):
        return F.linear(h, w) + c_det * F.linear(q, w2)

    comp_h = torch.randn(M, D)
    comp_q = torch.randn(M, D)
    early_h = torch.randn(M, D)
    early_q = torch.randn(M, D) * 5.0
    tgts = torch.randint(0, V, (M,))

    lp = eval_mc._score_hidden_chunks(
        comp_h,
        tgts,
        w,
        nullcontext,
        early_comp_h=early_h,
        early_comp_q=early_q,
        loopcd_alpha=0.5,
        loopcd_beta=0.0,
        comp_q=comp_q,
        quad_proj=quad_proj,
    )
    ref_final = quad_proj(comp_h, comp_q)
    ref_early = quad_proj(early_h, early_q)
    ref_logits = eval_mc.apply_loopcd_logits(ref_final, ref_early, alpha=0.5, beta=0.0)
    ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp, ref_lp, atol=1e-5)


def test_eval_mc_nan_argmax_and_left_truncation_and_oom_and_adaptive_clamp():
    tok = _SimpleTokenizer()

    # Left-truncation cutting into completion tokens must return None (unscored).
    ctx = "a b"
    comp = " c d e f g"
    assert eval_mc._tokenize_completion(tok, ctx, comp, max_seq_len=4) is None
    # Context-only truncation still succeeds and preserves full completion tokens.
    res_ok = eval_mc._tokenize_completion(tok, "a b c d e", " f g", max_seq_len=4)
    assert res_ok is not None and len(res_ok[1]) == 2

    # NaN in choice 0 logits must NOT win argmax in evaluate_task or evaluate_gen_task.
    class _NanChoiceModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=tok.vocab_size)
            self.calls = 0

        def forward(self, x, num_loops=None, return_logits=True):
            self.calls += 1
            B, T = x.shape
            logits = torch.zeros((B, T, tok.vocab_size))
            # Make first row NaN, second row finite high-prob for target token.
            logits[0] = float("nan")
            return ModelOutput(logits=logits)

    item = eval_mc.MCItem(context="hello", choices=[" alpha", " beta"], label=1)
    res_mc = eval_mc.evaluate_task(
        _NanChoiceModel(),
        tok,
        "test_mc",
        [item],
        torch.device("cpu"),
        max_seq_len=32,
        num_loops=None,
        autocast_ctx=nullcontext,
        batch_size=8,
    )
    # Choice 0 was NaN -> excluded; choice 1 wins -> acc == 1.0.
    assert res_mc["acc"] == 1.0
    assert res_mc["unscored_count"] == 1

    # evaluate_gen_task: NaN logit row must NOT match target 0.
    class _NanGenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=tok.vocab_size)

        def forward(self, x, num_loops=None, return_logits=True):
            B, T = x.shape
            return ModelOutput(logits=torch.full((B, T, tok.vocab_size), float("nan")))

    res_gen = eval_mc.evaluate_gen_task(
        _NanGenModel(),
        tok,
        "lambada",
        [eval_mc.GenItem(context="hello", target=" <|endoftext|>")],
        torch.device("cpu"),
        max_seq_len=32,
        num_loops=None,
        autocast_ctx=nullcontext,
    )
    assert res_gen["acc"] == 0.0
    assert res_gen["n_scored"] == 0

    # OOM backoff halves batch size and retries cleanly.
    class _OomOnBatchGT1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=tok.vocab_size)
            self.oom_triggered = False

        def forward(self, x, num_loops=None, return_logits=True):
            if x.shape[0] > 1:
                self.oom_triggered = True
                raise torch.OutOfMemoryError("simulated OOM")
            return ModelOutput(logits=torch.zeros((x.shape[0], x.shape[1], tok.vocab_size)))

    oom_model = _OomOnBatchGT1()
    res_oom = eval_mc.evaluate_task(
        oom_model,
        tok,
        "test_oom",
        [item],
        torch.device("cpu"),
        max_seq_len=32,
        num_loops=None,
        autocast_ctx=nullcontext,
        batch_size=8,
    )
    assert oom_model.oom_triggered is True
    assert res_oom["unscored_count"] == 0

    # Adaptive hidden_ortho with missing exit_hiddens reports loopcd_adaptive_effective=False.
    class _NoExitModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(tok.vocab_size, 8)

        def forward(
            self,
            x,
            num_loops=None,
            return_logits=False,
            return_final_hidden=True,
            return_exit_hiddens=False,
        ):
            h = self.tok_emb(x)
            return ModelOutput(final_hidden=h, exit_hiddens=None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res_no_exit = eval_mc.evaluate_task(
            _NoExitModel(),
            tok,
            "test_adapt",
            [item],
            torch.device("cpu"),
            max_seq_len=32,
            num_loops=4,
            autocast_ctx=nullcontext,
            loopcd_mode="hidden_ortho",
            loopcd_adaptive=True,
            loopcd_alpha=0.5,
        )
    assert res_no_exit["loopcd_adaptive_effective"] is False


def test_eval_probes_and_loop_scaling_pass_final_only(tmp_path: Path):
    """eval_probes.probe_loop_diagnostics and eval_mc.evaluate_loop_scaling must pass
    deep_supervision='final_only' (and hidden path with return_logits=False for logits-mode loop scaling)."""
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    model.eval()
    import functools

    seen_calls: list[tuple[str, object]] = []
    orig_fwd = model.forward

    @functools.wraps(orig_fwd)
    def _wrapped_fwd(*a, **kw):
        seen_calls.append((str(kw.get("deep_supervision")), kw.get("return_logits")))
        return orig_fwd(*a, **kw)

    model.forward = _wrapped_fwd  # type: ignore[method-assign]
    x = torch.randint(1, 32, (2, 8))
    y = torch.randint(1, 32, (2, 8))
    out = eval_probes.probe_loop_diagnostics(
        model, [(x, y)], torch.device("cpu"), nullcontext, loops_list=[2, 4]
    )
    assert "2" in out["val_loss_by_loop"] and "4" in out["val_loss_by_loop"]
    assert seen_calls and all(ds == "final_only" for ds, _ in seen_calls)

    # Also verify evaluate_loop_scaling with val_data + loopcd_mode='logits' uses hidden path.
    import numpy as np

    val_dir = tmp_path / "val_bin"
    val_dir.mkdir()
    arr = (np.arange(1, 513, dtype=np.uint32) % 60) + 1
    arr.tofile(val_dir / "train_000.bin")
    arr.tofile(val_dir / "val_000.bin")
    seen_calls.clear()
    tok = _SimpleTokenizer()
    ls_res = eval_mc.evaluate_loop_scaling(
        model,
        tok,
        loops_list=[2, 4],
        device=torch.device("cpu"),
        max_seq_len=16,
        autocast_ctx=nullcontext,
        val_data=str(val_dir),
        val_batches=2,
        val_seq_len=16,
        val_batch_size=2,
        loopcd_mode="logits",
        loopcd_alpha=0.5,
    )
    assert ls_res["source"] == "val_data"
    assert "2" in ls_res["val_loss_by_loop"] and "4" in ls_res["val_loss_by_loop"]
    assert seen_calls and all(ds == "final_only" and rl is False for ds, rl in seen_calls)


# ---------------------------------------------------------------------------
# chat.py: bounded IncrementalDecoder
# ---------------------------------------------------------------------------


def test_chat_incremental_decoder_bounded_window_and_utf8_parity():
    """IncrementalDecoder stays O(1) per token (bounded window) and preserves split UTF-8."""

    class _BytePieceTok:
        def __init__(self) -> None:
            # Split 4-byte UTF-8 emoji '😀' (\xf0\x9f\x98\x80) across two tokens.
            self._bytes = {
                0: b" hello",
                1: b" world",
                2: b"\xf0\x9f",
                3: b"\x98\x80",
                4: b"!",
            }
            self.max_decode_len = 0

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            self.max_decode_len = max(self.max_decode_len, len(ids))
            raw = b"".join(self._bytes[int(i)] for i in ids)
            return raw.decode("utf-8", errors="replace")

    tok = _BytePieceTok()
    dec = chat.IncrementalDecoder(tok)
    stream_ids = [0, 1, 2, 3, 4] * 40  # 200 tokens
    emitted_chunks = [dec.push(tid) for tid in stream_ids]
    emitted_chunks.append(dec.flush())
    full_out = "".join(emitted_chunks)
    assert full_out == (" hello world\U0001f600!" * 40)
    assert dec.emitted == full_out
    assert tok.max_decode_len <= chat.IncrementalDecoder._MAX_WINDOW_TOKENS


def test_run_stage34_v3_resume_omits_ckpt_and_skips_completed_stages(tmp_path: Path):
    """--resume must omit --ckpt when resuming an in-progress SFT stage and skip completed stages."""
    work = tmp_path / "work"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "stage3a.jsonl").write_text("{}\n", encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text("{}\n", encoding="utf-8")
    stage2_ckpt = tmp_path / "stage2.pt"
    stage2_ckpt.write_bytes(b"STAGE2")

    # Case 1: Stage 3a crashed mid-run (ckpt_latest.pt present, no ckpt_final.pt);
    # Stage 3b crashed mid-run (ckpt_step_10.pt present, no ckpt_final.pt);
    # GRPO already completed (ckpt_final.pt present).
    for sub in ("sft_3a", "sft_3b", "grpo"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    (work / "sft_3a" / "ckpt_latest.pt").write_bytes(b"S3A_LATEST")
    (work / "sft_3b" / "ckpt_step_10.pt").write_bytes(b"S3B_STEP10")
    (work / "grpo" / "ckpt_final.pt").write_bytes(b"GRPO_DONE")

    calls_log = tmp_path / "calls.jsonl"
    stub_py = tmp_path / "stub_py"
    _make_stub_python(
        stub_py,
        f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})

args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)

script = Path(args[0]).name if args else ""
with open({str(calls_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"script": script, "args": args}}) + "\\n")

def _flag(name, default=""):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default

if script == "train_sft.py":
    # Enforce the real train_sft.py conflict guard: --ckpt + --resume with existing ckpt must fail!
    out_dir = Path(_flag("--out-dir"))
    has_resume = (out_dir / "ckpt_latest.pt").exists() or any(out_dir.glob("ckpt_step_*.pt"))
    if has_resume and "--resume" in args and "--ckpt" in args:
        raise ValueError("--ckpt conflicts with --resume auto")
    (out_dir / "ckpt_final.pt").write_bytes(b"SFT_FINAL")
    sys.exit(0)

if script == "eval_chat_smoke.py":
    Path(_flag("--out")).write_text("ok\\n")
    Path(_flag("--out-json")).write_text(json.dumps({{
        "ok": True, "n_turns": 10, "n_truncated": 0, "n_empty": 0,
        "gate": {{"passed": True}},
    }}))
    sys.exit(0)

if script == "eval_mc.py":
    task_names = [t for t in _flag("--tasks", "hellaswag").split(",") if t]
    tasks = [
        {{
            "task": name, "kind": "mc", "acc": 0.56, "acc_norm": 0.56, "n": 200,
            "truncated_count": 0, "unscored_count": 0, "items_fully_unscored": 0,
            "ensemble": {{"per_loop": [
                {{"num_loops": 4, "acc_norm": 0.54}},
                {{"num_loops": 6, "acc_norm": 0.55}},
                {{"num_loops": 8, "acc_norm": 0.56}},
            ]}},
        }}
        for name in task_names
    ]
    Path(_flag("--out-json")).write_text(json.dumps({{
        "mean_acc": 0.56, "mean_acc_norm": 0.56, "tasks": tasks,
    }}))
    sys.exit(0)

if script == "eval_reasoning.py":
    task_names = [t for t in _flag("--tasks", "gsm8k").split(",") if t]
    acc_by_task = {{
        "svamp": 0.10, "gsm8k": 0.10, "bbh_bool": 0.60,
        "bbh_nav": 0.60, "bbh_track3": 0.40,
    }}
    Path(_flag("--output")).write_text(json.dumps({{
        "runs": [
            {{
                "num_loops": nl,
                "mean_acc": 0.36 + idx * 0.01,
                "tasks": [
                    {{"task": name, "acc": acc_by_task.get(name, 0.40) + idx * 0.01,
                      "extract_rate": 0.9, "closed_think_rate": 1.0}}
                    for name in task_names
                ],
            }}
            for idx, nl in enumerate([4, 6, 8])
        ],
    }}))
    sys.exit(0)

if script == "merge_wise_ft.py":
    sys.exit(3)

if script == "train_grpo.py":
    raise AssertionError("completed GRPO stage should have been skipped under --resume")

raise SystemExit(f"unexpected stub invocation: {{args}}")
""",
    )

    env = os.environ.copy()
    env["PY"] = str(stub_py)
    env["WISE_FT_ALPHAS"] = "0.5"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            str(stage2_ckpt),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work),
            "--skip-prep",
            "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    calls = [json.loads(line) for line in calls_log.read_text().splitlines() if line.strip()]
    sft_calls = [c["args"] for c in calls if c["script"] == "train_sft.py"]
    assert len(sft_calls) == 2
    for sc in sft_calls:
        assert "--resume" in sc and "auto" in sc
        assert "--ckpt" not in sc

    # Case 2: Re-running --resume after 3a and 3b both wrote ckpt_final.pt skips both SFT stages.
    calls_log.unlink()
    proc2 = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work),
            "--skip-prep",
            "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    calls2 = [json.loads(line) for line in calls_log.read_text().splitlines() if line.strip()]
    assert not any(c["script"] == "train_sft.py" for c in calls2)
    assert not any(c["script"] == "train_grpo.py" for c in calls2)


def test_train_sft_default_adamw_supports_found_inf_and_skips_quad_projection():
    """Default SFT AdamW uses MuonAdamW with found_inf support, and project_quad_c_det_ receives skip."""
    import inspect
    from optim import build_optimizer

    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    opt = build_optimizer(model, optimizer_name="adamw", lr=1e-4)
    assert "found_inf" in inspect.signature(opt.step).parameters

    src = (REPO_ROOT / "train_sft.py").read_text(encoding="utf-8")
    assert "raw_model.project_quad_c_det_(" in src
    # Unified skip path preserves quad_c_det via the non-finite mask on skipped steps.
    assert "project_quad_c_det_(skip=step_nonfinite)" in src
