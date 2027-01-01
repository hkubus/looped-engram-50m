"""Regression tests for P0/P1/B3 gate, WiSE-FT merge and stage-orchestration fixes.

Covers:
  - scripts/run_stage34_v3.sh: GKD flag hygiene + post-GKD gate + adoption guard,
    hard_gate on mean_acc_norm with per-task/per-loop/closed_think/chat-truncation
    checks and per-task/per-loop table, Stage 3a gate, --bos off pinning,
    WISE_FT_BASE_CKPT / GRPO_REF_CKPT defaults, dual MC+reasoning WiSE gate,
    stdlib-only JSON score extractor, merge exit-code distinction, eval/wise
    preservation on --resume, save cadence, conditional GRPO damping, optional 3c RFT.
  - scripts/merge_wise_ft.py: r4 non-regression, dual-eval gating, distinct exit
    codes, extended structural config keys, effective engram weights metadata +
    identical-tensor fast path, streaming K>=4 soup parity, component-wise alpha
    map, adaptive component alpha, SLERP/TIES/DARE backbone-only merge methods,
    torch-free metric extractor.
  - scripts/run_stage3_sft.sh and scripts/run_v4_post_stage1_5090.sh:
    --resume/--skip flags, merge-exception vs rejection distinction, fatal eval
    failures, v3-aligned 5090 flags/layout/resume.
"""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import merge_wise_ft as mw  # noqa: E402

STAGE34_SCRIPT = REPO_ROOT / "scripts" / "run_stage34_v3.sh"
STAGE3_SCRIPT = REPO_ROOT / "scripts" / "run_stage3_sft.sh"
POST5090_SCRIPT = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _save_ckpt(path: Path, sd: dict, cfg: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg if cfg is not None else {"variant": "looped_engram_50m_v4"},
            "step": 10,
            "tokens_seen": 100,
            "model_state_dict": sd,
        },
        path,
    )
    return path


def _make_stub_python(path: Path, behavior_py: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{behavior_py}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _v3_gate_payloads() -> tuple[dict, dict, dict]:
    mc_tasks = []
    for name, acc in [
        ("hellaswag", 0.56),
        ("piqa", 0.60),
        ("arc_easy", 0.56),
        ("arc_challenge", 0.56),
        ("winogrande", 0.60),
        ("sciq", 0.56),
    ]:
        mc_tasks.append(
            {
                "task": name,
                "kind": "mc",
                "acc": acc,
                "acc_norm": acc,
                "n": 200,
                "truncated_count": 0,
                "unscored_count": 0,
                "items_fully_unscored": 0,
                "ensemble": {
                    "per_loop": [
                        {"num_loops": 4, "acc_norm": acc - 0.01},
                        {"num_loops": 6, "acc_norm": acc},
                        {"num_loops": 8, "acc_norm": acc + 0.01},
                    ]
                },
            }
        )
    mc = {
        "mean_acc_norm": 0.5733,
        "mean_acc": 0.5733,
        "tasks": mc_tasks,
    }
    acc_by_task = {
        "svamp": 0.10,
        "gsm8k": 0.10,
        "bbh_bool": 0.60,
        "bbh_nav": 0.60,
        "bbh_track3": 0.40,
    }
    runs = []
    for idx, nl in enumerate([4, 6, 8]):
        runs.append(
            {
                "num_loops": nl,
                "mean_acc": 0.36 + idx * 0.01,
                "tasks": [
                    {
                        "task": name,
                        "n": 200,
                        "acc": acc + idx * 0.01,
                        "extract_rate": 0.9,
                        "closed_think_rate": 1.0,
                        "n_think_open": 0,
                        "n_think_unclosed": 0,
                        "n_forced_close": 0,
                        "forced_close_rate": 0.0,
                    }
                    for name, acc in acc_by_task.items()
                ],
            }
        )
    reas = {"mode": "checkpoint", "think_mode": "none", "runs": runs}
    turns = [
        {"id": f"t{i}", "category": "general", "turns": [{"assistant": "ok", "stop_reason": "eos"}]}
        for i in range(10)
    ]
    chat = {
        "n_turns": 10,
        "n_empty": 0,
        "n_slop": 0,
        "n_truncated": 0,
        "results": turns,
        "gate": {
            "passed": True,
            "n_turns": 10,
            "n_empty": 0,
            "n_slop": 0,
            "n_rep_loop": 0,
            "n_format_leak": 0,
            "n_truncated": 0,
            "fail_on_truncation": True,
            "failures": [],
        },
    }
    return mc, reas, chat


def _write_v3_gate_work(tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "stage3a.jsonl").write_text("{}\n", encoding="utf-8")
    (data / "stage3b.jsonl").write_text("{}\n", encoding="utf-8")
    cache = data / "eval_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    (work / "sft_3a").mkdir(parents=True, exist_ok=True)
    (work / "sft_3b").mkdir(parents=True, exist_ok=True)
    (work / "sft_3a" / "ckpt_final.pt").write_bytes(b"S3A")
    (work / "sft_3b" / "ckpt_final.pt").write_bytes(b"S3B")
    return work, data


def _write_stage34_dry_inputs(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "stage3a.jsonl").write_text("{}\n", encoding="utf-8")
    (data / "stage3b.jsonl").write_text("{}\n", encoding="utf-8")
    cache = data / "eval_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "s2.pt"
    s2.write_bytes(b"S2")
    return data, s2


def _gate_stub(
    tmp_path: Path,
    mc_payload: dict,
    reas_payload: dict,
    chat_payload: dict,
    *,
    merge_rc: int = 3,
) -> tuple[Path, Path]:
    mc_file = tmp_path / "mc_payload.json"
    reas_file = tmp_path / "reas_payload.json"
    chat_file = tmp_path / "chat_payload.json"
    mc_file.write_text(json.dumps(mc_payload), encoding="utf-8")
    reas_file.write_text(json.dumps(reas_payload), encoding="utf-8")
    chat_file.write_text(json.dumps(chat_payload), encoding="utf-8")
    calls_log = tmp_path / "calls.jsonl"
    grpo_log = tmp_path / "grpo.json"
    stub = tmp_path / "stub_py"
    behavior = f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
def _flag(name, default=""):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default
script = Path(args[0]).name if args else ""
with open({str(calls_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"script": script, "args": args}}) + "\\n")
if script == "eval_chat_smoke.py":
    Path(_flag("--out")).write_text("ok\\n")
    Path(_flag("--out-json")).write_text(Path({str(chat_file)!r}).read_text())
    sys.exit(0)
if script == "eval_mc.py":
    payload = json.loads(Path({str(mc_file)!r}).read_text())
    req_tasks = [t for t in _flag("--tasks", "").split(",") if t]
    loops = [
        int(x) for x in _flag("--loop-ensemble", "4,6,8").split(",") if x.strip()
    ]
    tasks_list = payload.setdefault("tasks", [])
    have = {{str(t.get("task") or t.get("name")) for t in tasks_list if isinstance(t, dict)}}
    for name in req_tasks:
        if name in have:
            continue
        if name == "lambada":
            tasks_list.append({{"task": "lambada", "kind": "generative", "n": 200, "acc": 0.60}})
        else:
            acc = 0.58
            tasks_list.append({{
                "task": name, "kind": "mc", "acc": acc, "acc_norm": acc,
                "n": 200, "unscored_count": 0, "truncated_count": 0,
                "items_fully_unscored": 0,
                "ensemble": {{"per_loop": [
                    {{"num_loops": r, "acc_norm": acc}}
                    for r in loops
                ]}},
            }})
    Path(_flag("--out-json")).write_text(json.dumps(payload))
    sys.exit(0)
if script == "eval_reasoning.py":
    Path(_flag("--output")).write_text(Path({str(reas_file)!r}).read_text())
    sys.exit(0)
if script == "train_grpo.py":
    Path({str(grpo_log)!r}).write_text(json.dumps({{"args": args}}))
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"GRPO_FINAL")
    sys.exit(0)
if script == "merge_wise_ft.py":
    sys.exit({merge_rc})
if script == "train_sft.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"SFT")
    sys.exit(0)
raise SystemExit(f"unexpected stub invocation: {{args}}")
"""
    _make_stub_python(stub, behavior)
    return stub, calls_log


def _run_v3_gate_case(
    tmp_path: Path,
    mc_payload: dict,
    reas_payload: dict,
    chat_payload: dict,
    *,
    env_extra: dict | None = None,
) -> subprocess.CompletedProcess:
    work, data = _write_v3_gate_work(tmp_path)
    stub, _calls_log = _gate_stub(tmp_path, mc_payload, reas_payload, chat_payload)
    env = os.environ.copy()
    env["PY"] = str(stub)
    env.update(env_extra or {})
    return subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data),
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


# ---------------------------------------------------------------------------
# scripts bash syntax
# ---------------------------------------------------------------------------


def test_target_scripts_bash_syntax():
    res = subprocess.run(
        ["bash", "-n", str(STAGE34_SCRIPT), str(STAGE3_SCRIPT), str(POST5090_SCRIPT)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# run_stage34_v3.sh: GKD (P0-1)
# ---------------------------------------------------------------------------


def test_v3_gkd_flag_hygiene_and_post_gkd_gate(tmp_path: Path):
    data, s2 = _write_stage34_dry_inputs(tmp_path)
    env = os.environ.copy()
    env["GKD_TEACHER_VLLM_URL"] = "http://127.0.0.1:8000"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            str(s2),
            "--data-dir",
            str(data),
            "--work-root",
            str(tmp_path / "w"),
            "--enable-gkd",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    kd_line = [ln for ln in out.splitlines() if "train_kd.py" in ln]
    assert kd_line, out
    kd = kd_line[0]
    for frag in (
        "--optimizer adamw",
        "--weight-decay 0.0",
        "--engram-lr-mult 0.0",
        "--min-loops 4",
        "--max-loops 8",
        "--seq-len 2048",
        "--batch-size 4",
        "--grad-accum 32",
        "--lr-schedule wsd",
    ):
        assert frag in kd, f"missing {frag} in {kd}"
    train_kd_text = (REPO_ROOT / "train_kd.py").read_text(encoding="utf-8")
    if "--embed-lr-mult" in train_kd_text:
        assert "--embed-lr-mult 0.15" in kd
    else:
        assert "--embed-lr-mult" not in kd
    if "--engram-ple-lr-mult" in train_kd_text:
        assert "--engram-ple-lr-mult 0.1" in kd
    else:
        assert "--engram-ple-lr-mult" not in kd
    assert "--teacher-logits-dir" not in out
    # Post-GKD gate evals + GRPO adopts GKD only when it ran.
    assert "gate_gkd_mc.json" in out
    gkd_gate_mc = [ln for ln in out.splitlines() if "eval_mc.py" in ln and "gate_gkd_mc.json" in ln]
    assert gkd_gate_mc and "--bos off" in gkd_gate_mc[0]
    grpo_line = [ln for ln in out.splitlines() if "train_grpo.py" in ln][0]
    assert "gkd/ckpt_final.pt" in grpo_line


def test_v3_gkd_fresh_run_adopts_and_gates_only_when_ran(tmp_path: Path):
    work, data = _write_v3_gate_work(tmp_path)
    # stale GKD checkpoint from an older run, no source marker
    (work / "gkd").mkdir(parents=True, exist_ok=True)
    (work / "gkd" / "ckpt_final.pt").write_bytes(b"STALE_GKD")
    mc, reas, chat = _v3_gate_payloads()
    stub, calls_log = _gate_stub(tmp_path, mc, reas, chat)
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["ENABLE_GKD"] = "1"
    env["GKD_TEACHER_VLLM_URL"] = "http://127.0.0.1:8000"
    env["RESUME"] = "1"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data),
            "--work-root",
            str(work),
            "--skip-prep",
            "--skip-3a",
            "--skip-3b",
            "--enable-gkd",
            "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    # v3.1 fails closed on an unmarked pre-existing GKD resume dir instead of
    # silently falling back to the stale checkpoint.
    assert proc.returncode != 0
    assert "unmarked pre-existing GKD resume dir" in proc.stderr
    assert not (tmp_path / "grpo.json").exists(), "stale unverified GKD ckpt must not be adopted"
    assert "stale GKD checkpoint" not in proc.stdout
    # No post-GKD gate when GKD did not run/adopt.
    calls = [json.loads(ln) for ln in calls_log.read_text().splitlines() if ln.strip()]
    assert not any("gate_gkd_mc.json" in c["args"] for c in calls)


# ---------------------------------------------------------------------------
# run_stage34_v3.sh: dry-run gate/wise/anchor/save/eval flags
# ---------------------------------------------------------------------------


def test_v3_dry_run_gate_bos_wise_dual_eval_anchors_and_cadence(tmp_path: Path):
    data, s2 = _write_stage34_dry_inputs(tmp_path)
    env = os.environ.copy()
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            str(s2),
            "--data-dir",
            str(data),
            "--work-root",
            str(tmp_path / "w"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    mc_lines = [ln for ln in out.splitlines() if "eval_mc.py" in ln]
    assert mc_lines
    for ln in mc_lines:
        assert "--bos off" in ln, f"every eval_mc call must pin --bos off: {ln}"
    assert "gate_stage3a_mc.json" in out, "Stage 3a gate must run"
    merge_lines = [ln for ln in out.splitlines() if "merge_wise_ft.py --base-ckpt" in ln]
    assert merge_lines and all(f"--base-ckpt {s2}" in ln for ln in merge_lines)
    gate_lines = [ln for ln in out.splitlines() if "--eval-gate" in ln]
    assert gate_lines
    for ln in gate_lines:
        assert "--reasoning-candidate-eval-json" in ln
        assert "--reasoning-baseline-eval-json" in ln
        assert "--eval-tol 0.015" in ln
        assert "--save-preds" in out
    cand_reas = [
        ln
        for ln in out.splitlines()
        if "eval_reasoning.py" in ln and "wise_ft/ckpt_" in ln
    ]
    assert cand_reas and all("--save-preds" in ln for ln in cand_reas)
    cand_mc = [
        ln
        for ln in out.splitlines()
        if "eval_mc.py" in ln and "wise_ft/ckpt_" in ln
    ]
    assert cand_mc and all("--save-preds" in ln and "--bos off" in ln for ln in cand_mc)
    grpo_line = [ln for ln in out.splitlines() if "train_grpo.py" in ln][0]
    assert f"--ref-ckpt {s2}" in grpo_line
    assert "--save-every 25" in grpo_line and "--keep-last-ckpts 8" in grpo_line
    assert "--eval-cache-dir" in grpo_line
    sft_lines = [ln for ln in out.splitlines() if "train_sft.py" in ln]
    assert sft_lines
    for ln in sft_lines:
        assert "--save-every 25" in ln and "--keep-last-ckpts 8" in ln
    # Conditional GRPO damping flags follow train_grpo.py support.
    grpo_text = (REPO_ROOT / "train_grpo.py").read_text(encoding="utf-8")
    if "--embed-lr-mult" in grpo_text:
        assert "--embed-lr-mult 0.15" in grpo_line
    else:
        assert "--embed-lr-mult" not in grpo_line
    if "--engram-ple-lr-mult" in grpo_text:
        assert "--engram-ple-lr-mult 0.1" in grpo_line
    else:
        assert "--engram-ple-lr-mult" not in grpo_line


def test_v3_dry_run_without_stage2_falls_back_to_stage3a_anchors(tmp_path: Path):
    data, _s2 = _write_stage34_dry_inputs(tmp_path)
    (tmp_path / "w" / "sft_3a").mkdir(parents=True, exist_ok=True)
    (tmp_path / "w" / "sft_3a" / "ckpt_final.pt").write_bytes(b"S3A")
    env = os.environ.copy()
    env.pop("STAGE2_CKPT", None)
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data),
            "--work-root",
            str(tmp_path / "w"),
            "--skip-3a",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    grpo_line = [ln for ln in out.splitlines() if "train_grpo.py" in ln][0]
    assert f"--ref-ckpt {tmp_path}/w/sft_3a/ckpt_final.pt" in grpo_line
    merge_line = [ln for ln in out.splitlines() if "merge_wise_ft.py --base-ckpt" in ln][0]
    assert f"--base-ckpt {tmp_path}/w/sft_3a/ckpt_final.pt" in merge_line


def test_v3_rft_stage3c_off_by_default_and_wired_when_enabled(tmp_path: Path):
    data, s2 = _write_stage34_dry_inputs(tmp_path)
    base_cmd = [
        "bash",
        str(STAGE34_SCRIPT),
        "--stage2-ckpt",
        str(s2),
        "--data-dir",
        str(data),
        "--work-root",
        str(tmp_path / "w"),
        "--dry-run",
    ]
    proc = subprocess.run(base_cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr
    assert "generate_rft_rollouts.py" not in proc.stdout

    env = os.environ.copy()
    env["ENABLE_RFT"] = "1"
    proc2 = subprocess.run(base_cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
    assert proc2.returncode == 0, proc2.stderr
    out = proc2.stdout
    gen = [ln for ln in out.splitlines() if "generate_rft_rollouts.py" in ln]
    assert gen
    for frag in (
        "--max-prompts 2000",
        "--max-kept-rows 4000",
        "--think-mode none",
        "--from-stage3b",
    ):
        assert frag in gen[0], f"missing {frag} in {gen[0]}"
    assert "gate_stage3c_mc.json" in out
    grpo_line = [ln for ln in out.splitlines() if "train_grpo.py" in ln][0]
    assert "sft_3c/ckpt_final.pt" in grpo_line
    s3c_sft = [ln for ln in out.splitlines() if "train_sft.py" in ln and "stage3c" in ln]
    assert s3c_sft and "--save-every 25" in s3c_sft[0]


# ---------------------------------------------------------------------------
# run_stage34_v3.sh: hard_gate P0-2
# ---------------------------------------------------------------------------


def test_v3_hard_gate_passes_and_prints_task_loop_table(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "hard-gate PASS:" in proc.stdout
    assert "MC per-task/per-loop summary" in proc.stdout
    assert "reasoning per-task/per-loop summary" in proc.stdout
    for task in ("hellaswag", "piqa", "sciq", "svamp", "bbh_track3"):
        assert task in proc.stdout
    assert "r4=" in proc.stdout and "r6=" in proc.stdout and "r8=" in proc.stdout
    calls = [
        json.loads(ln)
        for ln in (tmp_path / "calls.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    mc_calls = [c for c in calls if c["script"] == "eval_mc.py"]
    assert mc_calls and all(
        "--bos" in c["args"] and c["args"][c["args"].index("--bos") + 1] == "off"
        for c in mc_calls
    )


def test_v3_hard_gate_rejects_constant_chance_policy(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    for t in mc["tasks"]:
        chance = 0.5 if t["task"] in ("piqa", "winogrande") else 0.25
        t["acc"] = chance
        t["acc_norm"] = chance
        for pl in t["ensemble"]["per_loop"]:
            pl["acc_norm"] = chance
    mc["mean_acc_norm"] = 1.0 / 3.0
    mc["mean_acc"] = 1.0 / 3.0
    for run in reas["runs"]:
        for t in run["tasks"]:
            t["acc"] = 0.5 if t["task"] in ("bbh_bool", "bbh_nav") else (
                1.0 / 3.0 if t["task"] == "bbh_track3" else 0.0
            )
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "hard-gate FAIL" in proc.stderr


def test_v3_hard_gate_rejects_raw_mean_acc_without_norm_metric(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    for t in mc["tasks"]:
        t.pop("acc_norm", None)
        t.pop("ensemble", None)
    mc["mean_acc"] = 0.95
    mc["mean_acc_norm"] = None
    # No acc_norm: gate must fail closed instead of trusting raw mean_acc.
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "acc_norm" in proc.stderr or "MC task results" in proc.stderr


def test_v3_hard_gate_per_task_floor_rejects_single_task_collapse(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    mc["mean_acc_norm"] = 0.60
    mc["tasks"][0]["acc_norm"] = 0.21
    mc["tasks"][0]["acc"] = 0.21
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "chance-adjusted floor" in proc.stderr


def test_v3_hard_gate_per_loop_floor_r4(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    for t in mc["tasks"]:
        for pl in t["ensemble"]["per_loop"]:
            if pl["num_loops"] == 4:
                pl["acc_norm"] = 0.20
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "r4" in proc.stderr


def test_v3_hard_gate_closed_think_floor(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    # v3.1 checks explicit think-open/flush metrics instead of trusting the
    # vacuous closed_think_rate alone.
    reas["runs"][0]["tasks"][0].update({
        "n_think_open": 100,
        "n_think_unclosed": 75,
        "closed_think_rate": 0.25,
    })
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "closed_given_open" in proc.stderr or "closed_think_rate" in proc.stderr


def test_v3_hard_gate_rejects_chat_truncation(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    chat["n_truncated"] = 2
    chat["gate"]["n_truncated"] = 2
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "truncated" in proc.stderr


def test_v3_hard_gate_rejects_missing_expected_loop(tmp_path: Path):
    mc, reas, chat = _v3_gate_payloads()
    reas["runs"] = [r for r in reas["runs"] if r["num_loops"] != 6]
    proc = _run_v3_gate_case(tmp_path, mc, reas, chat)
    assert proc.returncode != 0
    assert "r6" in proc.stderr


# ---------------------------------------------------------------------------
# run_stage34_v3.sh: resume preservation & WiSE dual-eval / exit codes
# ---------------------------------------------------------------------------


def test_v3_resume_preserves_eval_and_wise_dirs(tmp_path: Path):
    work, data = _write_v3_gate_work(tmp_path)
    # v3.1 requires a matching provenance marker for a pre-existing GRPO dir;
    # let the stubbed GRPO stage run fresh while --resume preserves eval/wise.
    (work / "grpo").mkdir(parents=True, exist_ok=True)
    (work / "eval").mkdir(parents=True, exist_ok=True)
    (work / "eval" / "keep.json").write_text("{}", encoding="utf-8")
    (work / "wise_ft").mkdir(parents=True, exist_ok=True)
    (work / "wise_ft" / "keep.pt").write_bytes(b"KEEP")
    mc, reas, chat = _v3_gate_payloads()
    stub, _calls = _gate_stub(tmp_path, mc, reas, chat)
    env = os.environ.copy()
    env["PY"] = str(stub)
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data),
            "--work-root",
            str(work),
            "--skip-prep",
            "--skip-3a",
            "--skip-3b",
            "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert (work / "eval" / "keep.json").exists(), "--resume must not wipe EVAL_DIR"
    assert (work / "wise_ft" / "keep.pt").exists(), "--resume must not wipe WISE_DIR"


def test_v3_wise_dual_eval_rejects_reasoning_regression(tmp_path: Path):
    work, data = _write_v3_gate_work(tmp_path)
    stage2 = tmp_path / "stage2.pt"
    stage2.write_bytes(b"STAGE2")
    mc_base, reas_base, chat = _v3_gate_payloads()
    mc_base["mean_acc_norm"] = 0.50
    mc_base["tasks"][0]["ensemble"]["per_loop"] = [
        {"num_loops": 4, "acc_norm": 0.48},
        {"num_loops": 6, "acc_norm": 0.49},
        {"num_loops": 8, "acc_norm": 0.50},
    ]
    mc_base["tasks"].append(
        {"task": "lambada", "kind": "generative", "n": 200, "acc": 0.60}
    )
    # v3.1 hard-gates every WiSE candidate with the full task set; the
    # candidate passes MC/chat but regresses reasoning below tolerance.
    mc_cand = json.loads(json.dumps(mc_base))
    mc_cand["mean_acc_norm"] = 0.60
    mc_cand["mean_acc"] = 0.60
    for t in mc_cand["tasks"]:
        if t.get("kind") == "generative":
            t["acc"] = 0.60
            continue
        t["acc"] = 0.60
        t["acc_norm"] = 0.60
        for pl in t["ensemble"]["per_loop"]:
            pl["acc_norm"] = 0.60
    reas_cand = json.loads(json.dumps(reas_base))
    drop_by_task = {
        "svamp": 0.01,
        "gsm8k": 0.01,
        "bbh_bool": 0.04,
        "bbh_nav": 0.04,
        "bbh_track3": 0.005,
    }
    for run in reas_cand["runs"]:
        for t in run["tasks"]:
            t["acc"] = max(0.0, t["acc"] - drop_by_task.get(t["task"], 0.0))
        run["mean_acc"] = sum(t["acc"] for t in run["tasks"]) / len(run["tasks"])
    env = os.environ.copy()
    env["WISE_FT_ALPHAS"] = "0.5"
    env["ENABLE_GKD"] = "0"
    stub = tmp_path / "stub_py"
    behavior = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
def _flag(name, default=""):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default
script = Path(args[0]).name if args else ""
if script == "eval_chat_smoke.py":
    Path(_flag("--out")).write_text("ok\\n")
    Path(_flag("--out-json")).write_text({json.dumps(json.dumps(chat))})
    sys.exit(0)
if script == "eval_mc.py":
    ckpt = _flag("--checkpoint")
    out = Path(_flag("--out-json"))
    if "wise_ft" in ckpt:
        payload = json.loads({json.dumps(json.dumps(mc_cand))})
    else:
        payload = json.loads({json.dumps(json.dumps(mc_base))})
    req = [t for t in _flag("--tasks", "").split(",") if t]
    if req:
        payload["tasks"] = [
            t for t in payload.get("tasks", [])
            if str(t.get("task") or t.get("name")) in set(req)
        ]
    out.write_text(json.dumps(payload))
    sys.exit(0)
if script == "eval_reasoning.py":
    ckpt = _flag("--checkpoint")
    out = Path(_flag("--output"))
    if "wise_ft" in ckpt:
        out.write_text({json.dumps(json.dumps(reas_cand))})
    else:
        out.write_text({json.dumps(json.dumps(reas_base))})
    sys.exit(0)
if script == "merge_wise_ft.py":
    if "--eval-gate" in args:
        from scripts import merge_wise_ft
        sys.exit(merge_wise_ft.main(args[1:]))
    out_ckpt = Path(_flag("--out"))
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_ckpt.write_bytes(b"WISE_CAND")
    sys.exit(0)
if script == "train_grpo.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"GRPO_FINAL")
    sys.exit(0)
if script == "train_sft.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"SFT")
    sys.exit(0)
raise SystemExit(f"unexpected stub invocation: {{args}}")
"""
    _make_stub_python(stub, behavior)
    env["PY"] = str(stub)
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--stage2-ckpt",
            str(stage2),
            "--data-dir",
            str(data),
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
    assert "REJECT" in proc.stdout and "reasoning" in proc.stdout
    assert (work / "ckpt_best.pt").read_bytes() == b"GRPO_FINAL"


def test_v3_merge_config_error_aborts_instead_of_fallback(tmp_path: Path):
    work, data = _write_v3_gate_work(tmp_path)
    mc, reas, chat = _v3_gate_payloads()
    stub, _calls = _gate_stub(tmp_path, mc, reas, chat, merge_rc=2)
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["WISE_FT_ALPHAS"] = "0.5"
    env["ENABLE_GKD"] = "0"
    proc = subprocess.run(
        [
            "bash",
            str(STAGE34_SCRIPT),
            "--data-dir",
            str(data),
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
    assert proc.returncode == 2, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "config/shape/validation error" in proc.stderr


# ---------------------------------------------------------------------------
# merge_wise_ft.py: eval gate P1-2 / P1-27 / B3
# ---------------------------------------------------------------------------


def _loop_summary(r4: float, r8: float, headline: float) -> dict:
    return {
        "runs": [
            {"num_loops": 4, "mean_acc": r4},
            {"num_loops": 8, "mean_acc": r8},
        ],
        "mean_acc": headline,
    }


def test_eval_gate_r_lo_non_regression():
    base = _loop_summary(0.50, 0.60, 0.55)
    # r4 regresses while r8 improves above baseline -> reject.
    bad_lo = mw.eval_gate_decision(_loop_summary(0.40, 0.62, 0.56), base)
    assert bad_lo["promote"] is False
    assert bad_lo["reason"] == "loop_r4_below_baseline"
    assert bad_lo["loop_check"]["r_lo_non_regression_ok"] is False
    assert bad_lo["loop_check"]["hi_non_regression_ok"] is True
    # Both loops at/above baseline -> promote.
    good = mw.eval_gate_decision(_loop_summary(0.51, 0.62, 0.57), base)
    assert good["promote"] is True and good["loop_check"]["ok"] is True
    # Existing r8 regression reason preserved.
    bad_hi = mw.eval_gate_decision(_loop_summary(0.51, 0.55, 0.56), base)
    assert bad_hi["promote"] is False and bad_hi["reason"] == "loop_r8_below_baseline"


def test_eval_gate_dual_mc_reasoning_and_exit_codes(tmp_path: Path):
    mc_c = tmp_path / "mc_c.json"
    mc_b = tmp_path / "mc_b.json"
    r_c = tmp_path / "r_c.json"
    r_b = tmp_path / "r_b.json"
    mc_c.write_text(json.dumps({"mean_acc_norm": 0.55}), encoding="utf-8")
    mc_b.write_text(json.dumps({"mean_acc_norm": 0.50}), encoding="utf-8")
    r_c.write_text(json.dumps({"runs": [{"mean_acc": 0.40}]}), encoding="utf-8")
    r_b.write_text(json.dumps({"runs": [{"mean_acc": 0.30}]}), encoding="utf-8")
    rc = mw.main(
        [
            "--eval-gate",
            "--candidate-eval-json",
            str(mc_c),
            "--baseline-eval-json",
            str(mc_b),
            "--reasoning-candidate-eval-json",
            str(r_c),
            "--reasoning-baseline-eval-json",
            str(r_b),
        ]
    )
    assert rc == 0
    # MC improves but reasoning regresses -> dual gate rejects (4).
    r_c.write_text(json.dumps({"runs": [{"mean_acc": 0.20}]}), encoding="utf-8")
    rc = mw.main(
        [
            "--eval-gate",
            "--candidate-eval-json",
            str(mc_c),
            "--baseline-eval-json",
            str(mc_b),
            "--reasoning-candidate-eval-json",
            str(r_c),
            "--reasoning-baseline-eval-json",
            str(r_b),
        ]
    )
    assert rc == 4
    # Unpaired reasoning args -> config error 2.
    rc = mw.main(
        [
            "--eval-gate",
            "--candidate-eval-json",
            str(mc_c),
            "--baseline-eval-json",
            str(mc_b),
            "--reasoning-candidate-eval-json",
            str(r_c),
        ]
    )
    assert rc == 2
    # Missing JSON file -> IO/runtime error 1.
    rc = mw.main(
        [
            "--eval-gate",
            "--candidate-eval-json",
            str(tmp_path / "missing.json"),
            "--baseline-eval-json",
            str(mc_b),
        ]
    )
    assert rc == 1


def test_merge_exit_codes_distinct(tmp_path: Path):
    base_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "backbone.w": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    ft_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        "backbone.w": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    args = ["--base-ckpt", str(p1), "--ft-ckpt", str(p2), "--alpha", "0.5", "--out", str(tmp_path / "o.pt")]
    assert mw.main(args) == 3  # retention gate rejection
    assert mw.main(args + ["--keep-engram-from", "ft"]) == 0
    # Config / shape / validation error -> 2 (not treated as gate rejection).
    assert mw.main(["--base-ckpt", str(p1), "--ft-ckpt", str(p2), "--alpha", "1.5", "--out", str(tmp_path / "o2.pt")]) == 2
    assert mw.main(args + ["--component-alpha-map", "badregex=[="]) == 2
    bad_shape = _save_ckpt(
        tmp_path / "bad.pt",
        {
            "engram_table.engram_uni.weight": torch.zeros(3, 2),
            "backbone.w": torch.zeros(2, 2),
        },
    )
    assert mw.main(["--base-ckpt", str(p1), "--ft-ckpt", str(bad_shape), "--alpha", "0.5", "--out", str(tmp_path / "o3.pt")]) == 2
    # Unexpected IO/runtime error -> 1.
    assert mw.main(["--base-ckpt", str(tmp_path / "nope.pt"), "--ft-ckpt", str(p2), "--alpha", "0.5", "--out", str(tmp_path / "o4.pt")]) == 1


def test_structural_config_keys_extended():
    # Real architecture / inference-math keys stay strictly checked.
    expected = [
        "default_num_loops",
        "max_seq_len",
        "eot_token_ids",
        "conformal_decay_floor",
        "engram_pre_coda_loop_decay",
    ]
    for key in expected:
        assert key in mw._STRUCTURAL_CONFIG_KEYS, key
        base = {"variant": "v4"}
        other = {"variant": "v4"}
        if key in ("eot_token_ids",):
            base[key] = [1, 2]
            other[key] = [1, 3]
        elif key in ("engram_pre_coda_loop_decay",):
            base[key] = 0.1
            other[key] = 0.2
        else:
            base[key] = 1.5 if isinstance(mw._DEFAULT_STRUCTURAL_VALUES.get(key), float) else 2
            other[key] = 3
        with pytest.raises(ValueError, match=key):
            mw.validate_configs_compatible(
                [{"config": base}, {"config": other}], [Path("a.pt"), Path("b.pt")]
            )


def test_training_only_config_keys_warn_not_reject():
    # Training-only regularization/loss knobs must never abort a merge: they
    # warn (RuntimeWarning) and validation passes.
    expected = [
        "exit_weights",
        "r_min_sup",
        "use_eot_doc_mask",
        "engram_dropout",
        "z_loss_weight",
        "engram_freq_mask_tau",
    ]
    for key in expected:
        assert key in mw._TRAINING_ONLY_CONFIG_KEYS, key
        assert key not in mw._STRUCTURAL_CONFIG_KEYS, key
        base = {"variant": "v4"}
        other = {"variant": "v4"}
        if key == "exit_weights":
            base[key] = [0.1, 0.2, 0.3, 0.4]
            other[key] = [0.2, 0.2, 0.3, 0.3]
        elif key == "use_eot_doc_mask":
            base[key] = False
            other[key] = True
        else:
            base[key] = 1.5 if isinstance(mw._DEFAULT_STRUCTURAL_VALUES.get(key), float) else 2
            other[key] = 3
        with pytest.warns(RuntimeWarning, match=key):
            mw.validate_configs_compatible(
                [{"config": base}, {"config": other}], [Path("a.pt"), Path("b.pt")]
            )


def test_engram_probe_effective_weights_metadata_and_identical_fast_path(tmp_path: Path):
    base_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "engram_post_prelude.gate_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "backbone.w": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    ft_sd = {
        "engram_table.engram_uni.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
        "engram_post_prelude.gate_proj.weight": torch.tensor([[0.0, 3.0], [3.0, 0.0]]),
        "backbone.w": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    res = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "m.pt",
        alpha=0.5,
        engram_alpha=1.0,
        engram_ple_alpha=0.5,
        min_engram_retention=0.0,
    )
    probe = res["merge_meta"]["engram_retention"]
    assert probe["source_weights"] == [0.0, 1.0]
    assert probe["source_weights_by_key"]["engram_table.engram_uni.weight"] == [0.0, 1.0]
    # v3.1: the retention probe is table-only; PLE site adapters are not facts.
    assert "engram_post_prelude.gate_proj.weight" not in probe["source_weights_by_key"]
    assert "engram_post_prelude.gate_proj.weight" not in probe["per_key"]
    # v3.1 one-hot ft copy exemption takes precedence over the identical fast path.
    assert probe["per_key"]["engram_table.engram_uni.weight"]["fast_path"] == "exempt_one_hot"
    assert probe["contested_rows"] == 0
    # Non-one-hot blended merge still takes the identical-sources fast path.
    res_blend = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "mb.pt",
        alpha=0.5,
        engram_alpha=0.5,
        min_engram_retention=0.0,
    )
    blend_probe = res_blend["merge_meta"]["engram_retention"]
    assert blend_probe["source_weights_by_key"]["engram_table.engram_uni.weight"] == [0.5, 0.5]
    assert blend_probe["per_key"]["engram_table.engram_uni.weight"]["fast_path"] == "identical_sources"
    assert blend_probe["contested_rows"] == 0
    # engram_ple_alpha still decouples the PLE adapter from the table alpha.
    assert torch.allclose(
        res["model_state_dict"]["engram_post_prelude.gate_proj.weight"],
        torch.tensor([[0.5, 1.5], [1.5, 0.5]]),
        atol=1e-6,
    )
    # keep_engram_from ft -> effective one-hot weights and exemption.
    res_keep = mw.merge_checkpoints(
        [p1, p2], tmp_path / "mk.pt", alpha=0.5, keep_engram_from="ft"
    )
    assert res_keep["merge_meta"]["engram_retention"]["source_weights"] == [0.0, 1.0]
    # Direct probe non-finite merged tensor still fails closed on identical sources.
    clean = {"engram_table.w": torch.ones(2, 2)}
    bad = {"engram_table.w": torch.full((2, 2), float("nan"))}
    with pytest.raises(mw.RetentionGateError, match="non-finite"):
        mw.engram_exclusive_retention([clean, clean], bad)


def test_streaming_n_soup_parity_with_in_memory(tmp_path: Path):
    base_sd = {
        "core.0.attn.qkv_proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "core.0.attn_norm.weight": torch.tensor([1.0, 2.0]),
        "tok_emb.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "core.0.delta_gate_down.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_table.canon_table": torch.arange(4, dtype=torch.int64),
        "engram_table.engram_uni.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    paths = []
    for i in range(5):
        sd = {k: (v * (i + 1)) if v.is_floating_point() else v.clone() for k, v in base_sd.items()}
        paths.append(_save_ckpt(tmp_path / f"c{i}.pt", sd))
    weights = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = mw.merge_checkpoints(paths, tmp_path / "soup.pt", weights=weights, keep_engram_from="ft")
    assert res["merge_meta"]["streamed_soup"] is True
    in_mem = mw.merge_state_dicts(
        [torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"] for p in paths],
        weights,
        key_weight_fn=lambda k: [0, 0, 0, 0, 1] if mw.is_engram_key(k) else None,
    )
    for k, v in in_mem.items():
        assert torch.allclose(res["model_state_dict"][k].float(), v.float(), atol=1e-6), k
    # Streaming TIES/DARE parity with in-memory path.
    sds = [torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"] for p in paths[:4]]
    for method, kwargs in (
        ("ties", {"ties_density": 0.5}),
        ("dare", {"dare_p": 0.5, "dare_seed": 7}),
    ):
        r_stream = mw.merge_checkpoints(
            paths[:4],
            tmp_path / f"s_{method}.pt",
            keep_engram_from="ft",
            merge_method=method,
            **kwargs,
        )
        ref = mw.merge_state_dicts(
            sds,
            [0.25, 0.25, 0.25, 0.25],
            key_weight_fn=lambda k: [0, 0, 0, 1] if mw.is_engram_key(k) else None,
            merge_method=method,
            **kwargs,
        )
        for k, v in ref.items():
            assert torch.allclose(
                r_stream["model_state_dict"][k].float(), v.float(), atol=1e-6
            ), f"{method}:{k}"


def test_component_alpha_map_json_and_keyval(tmp_path: Path):
    base_sd = {
        "core.0.attn.qkv_proj.weight": torch.full((2, 2), 1.0),
        "tok_emb.weight": torch.full((2, 2), 1.0),
        "core.0.attn_norm.weight": torch.full((2,), 1.0),
        "engram_table.engram_uni.weight": torch.full((2, 2), 1.0),
    }
    ft_sd = {
        "core.0.attn.qkv_proj.weight": torch.full((2, 2), 3.0),
        "tok_emb.weight": torch.full((2, 2), 3.0),
        "core.0.attn_norm.weight": torch.full((2,), 3.0),
        "engram_table.engram_uni.weight": torch.full((2, 2), 3.0),
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    res_json = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "m1.pt",
        alpha=0.5,
        keep_engram_from="ft",
        component_alpha_map=json.dumps({"tok_emb": 0.25, "attn_norm": 0.75}),
    )
    sd = res_json["model_state_dict"]
    assert torch.allclose(sd["tok_emb.weight"], torch.full((2, 2), 1.5))
    assert torch.allclose(sd["core.0.attn_norm.weight"], torch.full((2,), 2.5))
    assert torch.allclose(sd["core.0.attn.qkv_proj.weight"], torch.full((2, 2), 2.0))
    res_kv = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "m2.pt",
        alpha=0.5,
        keep_engram_from="ft",
        component_alpha_map="tok_emb=0.25,attn_norm=0.75",
    )
    assert torch.allclose(res_kv["model_state_dict"]["tok_emb.weight"], torch.full((2, 2), 1.5))
    # Invalid pattern/alpha -> ValueError; soup mode rejected.
    with pytest.raises(ValueError):
        mw.parse_component_alpha_map("bad=[=")
    with pytest.raises(ValueError):
        mw.parse_component_alpha_map('{"tok_emb": 1.5}')
    with pytest.raises(ValueError, match="WiSE-FT"):
        mw.merge_checkpoints(
            [p1, p2],
            tmp_path / "m3.pt",
            component_alpha_map="tok_emb=0.2",
            keep_engram_from="ft",
        )


def test_adaptive_component_alpha_formula(tmp_path: Path):
    base_sd = {
        "a.big": torch.full((2, 2), 10.0),
        "b.small": torch.full((2, 2), 1.0),
        "c.zero": torch.zeros(2, 2),
    }
    # Relative drifts: a.big 1/10=0.1, b.small 1/1=1.0, c.zero (base 0) delta 1 -> s=1.0
    ft_sd = {
        "a.big": torch.full((2, 2), 11.0),
        "b.small": torch.full((2, 2), 2.0),
        "c.zero": torch.full((2, 2), 1.0),
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    res = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "m.pt",
        alpha=0.5,
        adaptive_component_alpha=True,
    )
    meta = res["merge_meta"]
    assert meta["adaptive_component_alpha"] is True
    # median drift = 1.0 (sorted [0.1, 1.0, 1.0])
    assert meta["adaptive_median_drift"] == pytest.approx(1.0)
    # a.big: alpha = clip(0.5 * 1.0 / 0.1, 0, 1) = 1.0 -> ft (11.0)
    assert torch.allclose(res["model_state_dict"]["a.big"], torch.full((2, 2), 11.0))
    # b.small: alpha = clip(0.5 * 1.0 / 1.0, 0, 1) = 0.5 -> 1.5
    assert torch.allclose(res["model_state_dict"]["b.small"], torch.full((2, 2), 1.5))
    # c.zero: base norm 0 -> s = delta norm = 2.0 -> alpha = clip(0.5*1/2) = 0.25
    assert torch.allclose(res["model_state_dict"]["c.zero"], torch.full((2, 2), 0.25))


def test_merge_methods_slerp_ties_dare_backbone_only(tmp_path: Path):
    base_sd = {
        "core.0.attn.qkv_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "core.0.attn.o_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "core.0.attn_norm.weight": torch.tensor([1.0, 1.0]),
        "tok_emb.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "core.0.delta_gate_down.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "engram_table.engram_uni.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    ft_sd = {
        "core.0.attn.qkv_proj.weight": torch.tensor([[0.0, 1.0], [-1.0, 0.0]]),
        "core.0.attn.o_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]) * 3.0,
        "core.0.attn_norm.weight": torch.tensor([3.0, 3.0]),
        "tok_emb.weight": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        "core.0.delta_gate_down.weight": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        "engram_table.engram_uni.weight": torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
    }
    p1 = _save_ckpt(tmp_path / "a.pt", base_sd)
    p2 = _save_ckpt(tmp_path / "b.pt", ft_sd)
    # SLERP on non-collinear 2D backbone matrix; everything else linear.
    res = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "slerp.pt",
        alpha=0.5,
        keep_engram_from="ft",
        merge_method="slerp",
    )
    sd = res["model_state_dict"]
    c = 1.0 / math.sqrt(2.0)
    assert torch.allclose(
        sd["core.0.attn.qkv_proj.weight"],
        torch.tensor([[c, c], [-c, c]]),
        atol=1e-6,
    )
    assert torch.allclose(sd["core.0.attn.o_proj.weight"], torch.eye(2) * 2.0)
    assert torch.allclose(sd["core.0.attn_norm.weight"], torch.full((2,), 2.0))
    assert torch.allclose(sd["tok_emb.weight"], torch.eye(2) * 2.0)
    assert torch.allclose(sd["core.0.delta_gate_down.weight"], torch.eye(2) * 2.0)
    assert torch.allclose(sd["engram_table.engram_uni.weight"], torch.eye(2) * 3.0)
    # SLERP endpoints.
    r0 = mw.merge_checkpoints([p1, p2], tmp_path / "s0.pt", alpha=0.0, keep_engram_from="ft", merge_method="slerp")
    r1 = mw.merge_checkpoints([p1, p2], tmp_path / "s1.pt", alpha=1.0, keep_engram_from="ft", merge_method="slerp")
    assert torch.allclose(r0["model_state_dict"]["core.0.attn.qkv_proj.weight"], base_sd["core.0.attn.qkv_proj.weight"])
    assert torch.allclose(r1["model_state_dict"]["core.0.attn.qkv_proj.weight"], ft_sd["core.0.attn.qkv_proj.weight"])
    # DARE p clamp to 0.5 and deterministic; non-backbone remains linear.
    res_dare = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "dare.pt",
        alpha=0.5,
        keep_engram_from="ft",
        merge_method="dare",
        dare_p=0.9,
        dare_seed=3,
    )
    assert res_dare["merge_meta"]["dare_p"] == 0.5
    assert torch.allclose(res_dare["model_state_dict"]["tok_emb.weight"], torch.eye(2) * 2.0)
    res_dare2 = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "dare2.pt",
        alpha=0.5,
        keep_engram_from="ft",
        merge_method="dare",
        dare_p=0.5,
        dare_seed=3,
    )
    assert torch.allclose(
        res_dare["model_state_dict"]["core.0.attn.qkv_proj.weight"],
        res_dare2["model_state_dict"]["core.0.attn.qkv_proj.weight"],
    )
    # DARE p=0 exactly linear.
    res_p0 = mw.merge_checkpoints(
        [p1, p2],
        tmp_path / "dare0.pt",
        alpha=0.5,
        keep_engram_from="ft",
        merge_method="dare",
        dare_p=0.0,
    )
    assert torch.allclose(
        res_p0["model_state_dict"]["core.0.attn.qkv_proj.weight"],
        (base_sd["core.0.attn.qkv_proj.weight"] + ft_sd["core.0.attn.qkv_proj.weight"]) / 2,
    )
    # TIES: conflict cancellation vs agreement + trimming.
    base3 = {
        "core.0.attn.qkv_proj.weight": torch.zeros(2, 2),
        "core.0.attn.o_proj.weight": torch.zeros(2, 2),
        "tok_emb.weight": torch.zeros(2, 2),
    }
    c0 = _save_ckpt(tmp_path / "t0.pt", base3)
    c1 = _save_ckpt(
        tmp_path / "t1.pt",
        {
            "core.0.attn.qkv_proj.weight": torch.tensor([[2.0, -2.0], [0.0, 0.0]]),
            "core.0.attn.o_proj.weight": torch.tensor([[3.0, 2.0], [1.0, 0.0]]),
            "tok_emb.weight": torch.tensor([[2.0, 2.0], [2.0, 2.0]]),
        },
    )
    c2 = _save_ckpt(
        tmp_path / "t2.pt",
        {
            "core.0.attn.qkv_proj.weight": torch.tensor([[-2.0, 2.0], [0.0, 0.0]]),
            "core.0.attn.o_proj.weight": torch.tensor([[3.0, 2.0], [1.0, 0.0]]),
            "tok_emb.weight": torch.tensor([[2.0, 2.0], [2.0, 2.0]]),
        },
    )
    # Opposite signs cancel -> elected sign 0 -> zero merged task vector.
    res_ties = mw.merge_checkpoints(
        [c0, c1, c2],
        tmp_path / "ties_cancel.pt",
        keep_engram_from=None,
        min_engram_retention=0.0,
        merge_method="ties",
        ties_density=1.0,
    )
    assert torch.allclose(
        res_ties["model_state_dict"]["core.0.attn.qkv_proj.weight"], torch.zeros(2, 2), atol=1e-6
    )
    # Agreement: base + (1/3)*t1 + (1/3)*t1 = base + (2/3)*t1.
    res_agree = mw.merge_checkpoints(
        [c0, c1, c1],
        tmp_path / "ties_agree.pt",
        min_engram_retention=0.0,
        merge_method="ties",
        ties_density=1.0,
    )
    assert torch.allclose(
        res_agree["model_state_dict"]["core.0.attn.o_proj.weight"],
        torch.tensor([[2.0, 4.0 / 3.0], [2.0 / 3.0, 0.0]]),
        atol=1e-6,
    )
    # Trimming at density 0.5 only moves 2 of 4 elements of a backbone matrix.
    res_trim = mw.merge_checkpoints(
        [c0, c1],
        tmp_path / "ties_trim.pt",
        min_engram_retention=0.0,
        merge_method="ties",
        ties_density=0.5,
    )
    moved = int((res_trim["model_state_dict"]["core.0.attn.o_proj.weight"] != 0).sum().item())
    assert moved == 2
    assert torch.allclose(
        res_trim["model_state_dict"]["tok_emb.weight"],
        torch.full((2, 2), 1.0),
        atol=1e-6,
    )


def test_merge_method_validation_and_slerp_requires_two(tmp_path: Path):
    sd = {"core.0.attn.qkv_proj.weight": torch.ones(2, 2)}
    ps = [_save_ckpt(tmp_path / f"c{i}.pt", sd) for i in range(3)]
    with pytest.raises(ValueError, match="slerp"):
        mw.merge_checkpoints(ps, tmp_path / "x.pt", merge_method="slerp")
    with pytest.raises(ValueError):
        mw.merge_checkpoints(ps, tmp_path / "x.pt", merge_method="bogus")
    with pytest.raises(ValueError):
        mw.merge_checkpoints([ps[0], ps[1]], tmp_path / "x.pt", alpha=0.5, dare_p=-0.1)


def test_extract_eval_metric_from_json_torch_free(tmp_path: Path):
    p = tmp_path / "eval.json"
    p.write_text(json.dumps({"mean_acc_norm": 0.42, "mean_acc": 0.40}), encoding="utf-8")
    code = f"""
import sys
sys.modules['torch'] = None
sys.path.insert(0, {str(REPO_ROOT)!r})
from scripts.merge_wise_ft import extract_eval_metric_from_json
print(extract_eval_metric_from_json({str(p)!r}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "mean_acc_norm" in proc.stdout and "0.42" in proc.stdout


# ---------------------------------------------------------------------------
# run_stage3_sft.sh and run_v4_post_stage1_5090.sh
# ---------------------------------------------------------------------------


def test_stage3_sft_resume_flags_and_eval_failure_fatal(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data_dir / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    cache = data_dir / "eval_cache"
    cache.mkdir()
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "s2.pt"
    s2.write_bytes(b"S2")
    works = tmp_path / "w"
    # Dry-run with --resume prints --resume auto and save cadence.
    proc_dry = subprocess.run(
        [
            "bash",
            str(STAGE3_SCRIPT),
            "--variant",
            "looped_engram_50m_v4",
            "--stage2-ckpt",
            str(s2),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(works / "dry"),
            "--resume",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_dry.returncode == 0, proc_dry.stderr
    sft_lines = [ln for ln in proc_dry.stdout.splitlines() if "train_sft.py" in ln]
    assert sft_lines
    assert all("--resume auto" in ln for ln in sft_lines)
    assert all("--save-every 25" in ln and "--keep-last-ckpts 8" in ln for ln in sft_lines)

    # Non-dry resume: completed 3a/3b are skipped (no train_sft invocation).
    work = works / "resume"
    (work / "stage3a").mkdir(parents=True)
    (work / "stage3b").mkdir(parents=True)
    (work / "stage3a" / "ckpt_final.pt").write_bytes(b"A")
    (work / "stage3b" / "ckpt_final.pt").write_bytes(b"B")
    stub = tmp_path / "stub_py"
    behavior = """
import sys
args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {"__name__": "__main__"})
    sys.exit(0)
print("CALLED", sys.argv[1:])
sys.exit(0)
"""
    _make_stub_python(stub, behavior)
    env = os.environ.copy()
    env["PYTHON"] = str(stub)
    proc_skip = subprocess.run(
        [
            "bash",
            str(STAGE3_SCRIPT),
            "--variant",
            "looped_engram_50m_v4",
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work),
            "--skip-3a",
            "--skip-3b",
            "--resume",
            "--no-eval-between",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc_skip.returncode == 0, proc_skip.stderr
    assert "CALLED" not in proc_skip.stdout

    # Eval failure after 3b is fatal (not swallowed).
    work_fail = works / "fail"
    (work_fail / "stage3a").mkdir(parents=True)
    (work_fail / "stage3a" / "ckpt_final.pt").write_bytes(b"A")
    fail_stub = tmp_path / "fail_stub"
    fail_behavior = f"""
import sys
from pathlib import Path
def _flag(name):
    return sys.argv[sys.argv.index(name)+1] if name in sys.argv else ""
args = sys.argv[1:]
script = Path(args[0]).name if args else ""
if script == "train_sft.py":
    out = Path(_flag("--out-dir")); out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt_final.pt").write_bytes(b"B")
    sys.exit(0)
if script == "eval_mc.py":
    sys.exit(1)
if script == "eval_reasoning.py":
    Path(_flag("--output")).write_text("{{}}")
    sys.exit(0)
sys.exit(0)
"""
    _make_fail = _make_stub_python(fail_stub, fail_behavior)
    env2 = os.environ.copy()
    env2["PYTHON"] = str(fail_stub)
    proc_fail = subprocess.run(
        [
            "bash",
            str(STAGE3_SCRIPT),
            "--variant",
            "looped_engram_50m_v4",
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(work_fail),
            "--skip-3a",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env2,
    )
    assert proc_fail.returncode != 0, "eval failure must not be swallowed"


def test_stage3_sft_merge_exception_vs_rejection(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    work = tmp_path / "w"
    (work / "stage3a").mkdir(parents=True)
    (work / "stage3b").mkdir(parents=True)
    (work / "stage3a" / "ckpt_final.pt").write_bytes(b"BASE")
    (work / "stage3b" / "ckpt_final.pt").write_bytes(b"FINAL")
    for rc, expected_rc in ((3, 0), (2, 2), (1, 1)):
        stub = tmp_path / f"stub_{rc}"
        behavior = f"""
import sys
from pathlib import Path
args = sys.argv[1:]
script = Path(args[0]).name if args else ""
if script == "merge_wise_ft.py":
    sys.exit({rc})
sys.exit(0)
"""
        _make_stub_python(stub, behavior)
        env = os.environ.copy()
        env["PYTHON"] = str(stub)
        work_i = tmp_path / f"w{rc}"
        (work_i / "stage3a").mkdir(parents=True)
        (work_i / "stage3b").mkdir(parents=True)
        (work_i / "stage3a" / "ckpt_final.pt").write_bytes(b"BASE")
        (work_i / "stage3b" / "ckpt_final.pt").write_bytes(b"FINAL")
        proc = subprocess.run(
            [
                "bash",
                str(STAGE3_SCRIPT),
                "--variant",
                "looped_engram_50m_v4",
                "--data-dir",
                str(data_dir),
                "--work-root",
                str(work_i),
                "--skip-3a",
                "--skip-3b",
                "--no-eval-between",
                "--enable-wise-ft",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
        )
        assert proc.returncode == expected_rc, f"rc={rc}: {proc.stdout}\n{proc.stderr}"
        if rc == 3:
            assert "FALLBACK" in proc.stdout and "retention gate" in proc.stdout
            assert (work_i / "ckpt_best.pt").read_bytes() == b"FINAL"
        else:
            assert not (work_i / "ckpt_best.pt").exists()


def test_5090_aligns_v3_flags_resume_and_flags_passthrough(tmp_path: Path):
    script_text = POST5090_SCRIPT.read_text(encoding="utf-8")
    # v3 recipe defaults aligned.
    assert 'S3A_MAX_TOKENS="${S3A_MAX_TOKENS:-22000000}"' in script_text
    assert 'S3B_MAX_TOKENS="${S3B_MAX_TOKENS:-20000000}"' in script_text
    assert 'S3_BATCH_SIZE="${S3_BATCH_SIZE:-4}"' in script_text
    assert 'S3_GRAD_ACCUM="${S3_GRAD_ACCUM:-32}"' in script_text
    assert "EVAL_LOOPS=\"${EVAL_LOOPS:-4 6 8}\"" in script_text
    assert '--loop-ensemble "$loops_csv"' in script_text
    assert '--num-loops "$loops_csv"' in script_text
    assert "--enable-rft" in script_text

    work = tmp_path / "v4post"
    (work / "stage3" / "stage3b").mkdir(parents=True)
    (work / "stage3" / "stage3b" / "ckpt_final.pt").write_text("x")
    (work / "stage2_kd").mkdir(parents=True)
    (work / "stage2_kd" / "ckpt_final.pt").write_text("x")
    s3data = tmp_path / "s3data"
    s3data.mkdir(parents=True)
    (s3data / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (s3data / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "WORK_ROOT": str(work),
            "S3_DATA_DIR": str(s3data),
            "DISK_SAFETY_GB": "0",
        }
    )
    proc = subprocess.run(
        [
            "bash",
            str(POST5090_SCRIPT),
            "--dry-run",
            "--skip-stage2",
            "--skip-stage3",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    grpo_line = [ln for ln in out.splitlines() if "+" in ln and "train_grpo.py" in ln][0]
    for frag in (
        "--prompt-jsonl",
        "--chat-anchor-jsonl",
        "--ratio-mode cispo",
        "--ref-ckpt",
        "--save-every 25",
        "--keep-last-ckpts 8",
        "--max-seq-len 2048",
        "--max-new-tokens 256",
        "--think-mode none",
        "--resume auto",
        f"--ckpt {work}/stage3/stage3b/ckpt_final.pt",
    ):
        assert frag in grpo_line, f"missing {frag} in {grpo_line}"

    # Dry-run stages sft,grpo with resume/skip flags and RFT enabled.
    env2 = os.environ.copy()
    env2.update(
        {
            "WORK_ROOT": str(work),
            "S3_DATA_DIR": str(s3data),
            "DISK_SAFETY_GB": "0",
            "ENABLE_RFT": "1",
        }
    )
    proc2 = subprocess.run(
        [
            "bash",
            str(POST5090_SCRIPT),
            "--dry-run",
            "--stages",
            "sft,grpo",
            "--resume",
            "--skip-3a",
            "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env2,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    s3_line = [ln for ln in (proc2.stdout + proc2.stderr).splitlines() if "+" in ln and "run_stage3_sft.sh" in ln]
    assert s3_line
    for frag in ("--resume", "--skip-3a", "--skip-3b", "--enable-rft", "--enable-wise-ft"):
        assert frag in s3_line[0], f"missing {frag} in {s3_line[0]}"
