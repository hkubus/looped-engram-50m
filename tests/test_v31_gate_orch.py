"""v3.1 gate/orchestration fixes tests (wt-gate-orch).

Covers the embedded hard-gate mutants, pair denominators, chat gate strictness,
think metrics, RFT budget derivation, resume provenance/mismatch, dry-run
missing-input preflight, 5090 current-run artifact resolution, and the
persistent TORCHINDUCTOR_CACHE_DIR launcher setting.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE34_SCRIPT = REPO_ROOT / "scripts" / "run_stage34_v3.sh"
STAGE3_SCRIPT = REPO_ROOT / "scripts" / "run_stage3_sft.sh"
POST5090_SCRIPT = REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh"
G4_SCRIPT = REPO_ROOT / "run_g4.sh"

DEFAULT_MC = "hellaswag,piqa"
DEFAULT_REAS = "svamp,gsm8k,bbh_bool,bbh_nav,bbh_track3"
DEFAULT_LOOPS = "4,6,8"


def _extract_gate_py() -> str:
    src = STAGE34_SCRIPT.read_text(encoding="utf-8")
    marker = "<<'GATE_PYEOF'\n"
    start = src.index(marker) + len(marker)
    end = src.index("\nGATE_PYEOF", start)
    return src[start:end]


GATE_PY = _extract_gate_py()


def _make_stub_python(path: Path, behavior_py: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{behavior_py}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _mc_task(
    name: str,
    acc: float,
    loops=(4, 6, 8),
    *,
    n: int = 200,
    unscored: int = 0,
    truncated: int = 0,
    fully_unscored: int = 0,
    loop_acc=None,
    extra: dict | None = None,
) -> dict:
    loop_acc = loop_acc or {}
    task = {
        "task": name,
        "kind": "mc",
        "acc": acc,
        "acc_norm": acc,
        "n": n,
        "unscored_count": unscored,
        "truncated_count": truncated,
        "items_fully_unscored": fully_unscored,
        "ensemble": {
            "per_loop": [
                {
                    "num_loops": r,
                    "acc_norm": loop_acc.get(r, acc - 0.01),
                    "unscored_count": 0,
                    "truncated_count": 0,
                }
                for r in loops
            ]
        },
    }
    if extra:
        task.update(extra)
    return task


def _mc_payload(
    task_names: str = DEFAULT_MC,
    loops=(4, 6, 8),
    acc_by_task: dict | None = None,
) -> dict:
    acc_by_task = acc_by_task or {}
    tasks = []
    for name in [t for t in task_names.split(",") if t]:
        base = acc_by_task.get(
            name,
            {"piqa": 0.62, "winogrande": 0.62, "bbh_bool": 0.62}.get(name, 0.58),
        )
        tasks.append(_mc_task(name, base, loops))
    return {
        "mean_acc_norm": sum(t["acc_norm"] for t in tasks) / max(1, len(tasks)),
        "mean_acc": sum(t["acc"] for t in tasks) / max(1, len(tasks)),
        "tasks": tasks,
    }


def _reas_payload(
    task_names: str = DEFAULT_REAS,
    loops=(4, 6, 8),
    think_mode: str = "none",
    acc_by_task: dict | None = None,
    extract_by_task: dict | None = None,
    think_by_task: dict | None = None,
) -> dict:
    acc_by_task = acc_by_task or {}
    extract_by_task = extract_by_task or {}
    think_by_task = think_by_task or {}
    defaults = {
        "svamp": 0.30,
        "gsm8k": 0.30,
        "bbh_bool": 0.68,
        "bbh_nav": 0.68,
        "bbh_track3": 0.56,
    }
    runs = []
    for idx, r in enumerate(loops):
        tasks = []
        for name in [t for t in task_names.split(",") if t]:
            acc = acc_by_task.get(name, defaults.get(name, 0.5)) + 0.005 * idx
            ext = extract_by_task.get(name, 0.90)
            think = think_by_task.get(name, {})
            task = {
                "task": name,
                "n": 200,
                "acc": acc,
                "extract_rate": ext,
                "n_think_open": think.get("n_think_open", 0),
                "n_think_unclosed": think.get("n_think_unclosed", 0),
                "n_forced_close": think.get("n_forced_close", 0),
                "forced_close_rate": 0.0,
                "closed_think_rate": 1.0,
            }
            task.update({k: v for k, v in think.items() if k in ("think_open_rate", "closed_given_open")})
            tasks.append(task)
        runs.append(
            {
                "num_loops": r,
                "mean_acc": sum(t["acc"] for t in tasks) / max(1, len(tasks)),
                "tasks": tasks,
            }
        )
    out = {"mode": "checkpoint", "runs": runs}
    if think_mode is not None:
        out["think_mode"] = think_mode
    return out


def _chat_payload(
    n_turns: int = 4,
    *,
    n_truncated: int = 0,
    passed: bool = True,
    include_gate: bool = True,
    gate_passed_override=...,
) -> dict:
    turns = [
        {"id": f"t{i}", "category": "general", "turns": [{"assistant": "ok", "stop_reason": "eos"}]}
        for i in range(n_turns)
    ]
    gate = {
        "passed": passed,
        "n_turns": n_turns,
        "n_empty": 0,
        "n_slop": 0,
        "n_rep_loop": 0,
        "n_format_leak": 0,
        "n_truncated": n_truncated,
        "fail_on_truncation": n_truncated == 0,
        "failures": [],
    }
    if gate_passed_override is not ...:
        gate["passed"] = gate_passed_override
    chat = {
        "n_turns": n_turns,
        "n_empty": 0,
        "n_slop": 0,
        "n_truncated": n_truncated,
        "results": turns,
    }
    if include_gate:
        chat["gate"] = gate
    return chat


def _gate_argv(
    tmp_path: Path,
    mc: dict,
    reas: dict,
    chat: dict,
    *,
    expected_mc: str = DEFAULT_MC,
    expected_reas: str = DEFAULT_REAS,
    expected_loops: str = DEFAULT_LOOPS,
    mc_min: str = "0.35",
    reas_min_acc: str = "0.30",
    reas_min_extract: str = "0.60",
    closed_think_min: str = "0.0",
    mc_task_floors: str = "",
    mc_loop_floors: str = "",
    reas_task_floors: str = "",
    reas_loop_floors: str = "",
    mc_max_unscored: str = "0.05",
    mc_max_truncated: str = "0.05",
    chat_max_trunc: str = "0.0",
    chat_smoke: str = "1",
    think_required: str = "auto",
    think_open_min: str = "0.20",
    closed_given_open_min: str = "0.90",
    forced_close_max: str = "0.05",
    chat_max_rep_loops: str = "0",
) -> tuple[Path, list[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    tag = f"case_{len(list(tmp_path.iterdir()))}"
    mc_p = tmp_path / f"{tag}_mc.json"
    reas_p = tmp_path / f"{tag}_reas.json"
    chat_p = tmp_path / f"{tag}_chat.json"
    mc_p.write_text(json.dumps(mc), encoding="utf-8")
    reas_p.write_text(json.dumps(reas), encoding="utf-8")
    chat_p.write_text(json.dumps(chat), encoding="utf-8")
    args = [
        str(mc_p), str(reas_p), str(chat_p), "test",
        mc_min, reas_min_acc, reas_min_extract, closed_think_min,
        "0.05", "0.05",
        mc_task_floors, mc_loop_floors, reas_task_floors, reas_loop_floors,
        expected_loops, expected_mc, expected_reas,
        mc_max_unscored, mc_max_truncated, chat_max_trunc, chat_smoke,
        think_required, think_open_min, closed_given_open_min, forced_close_max,
        chat_max_rep_loops,
    ]
    return tmp_path / f"{tag}_gate.py", args


def _run_gate(
    tmp_path: Path,
    mc: dict | None = None,
    reas: dict | None = None,
    chat: dict | None = None,
    **kwargs,
) -> subprocess.CompletedProcess:
    mc = mc if mc is not None else _mc_payload()
    reas = reas if reas is not None else _reas_payload()
    chat = chat if chat is not None else _chat_payload()
    script, args = _gate_argv(tmp_path, mc, reas, chat, **kwargs)
    script.write_text(GATE_PY, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


# ---------------------------------------------------------------------------
# embedded gate mutants
# ---------------------------------------------------------------------------


def test_gate_accepts_valid_plain_fixture(tmp_path: Path):
    proc = _run_gate(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "hard-gate PASS" in proc.stdout
    assert "closed_given_open=n/a(plain)" in proc.stdout
    assert "think_required=False" in proc.stdout


def test_gate_accepts_generative_lambada_in_final_eval_task_set(tmp_path: Path):
    mc = _mc_payload("hellaswag,piqa,lambada")
    for t in mc["tasks"]:
        if t["task"] == "lambada":
            t.clear()
            t.update({"task": "lambada", "kind": "generative", "n": 200, "acc": 0.60})
    proc = _run_gate(tmp_path / "lambada", mc=mc, expected_mc="hellaswag,piqa,lambada")
    assert proc.returncode == 0, proc.stderr


def test_gate_rejects_missing_task_mc_and_reasoning(tmp_path: Path):
    mc = _mc_payload()
    mc["tasks"] = [t for t in mc["tasks"] if t["task"] != "piqa"]
    proc = _run_gate(tmp_path / "mc", mc=mc)
    assert proc.returncode != 0
    assert "missing requested task" in proc.stderr

    reas = _reas_payload()
    for run in reas["runs"]:
        run["tasks"] = [t for t in run["tasks"] if t["task"] != "gsm8k"]
    proc2 = _run_gate(tmp_path / "reas", reas=reas)
    assert proc2.returncode != 0
    assert "missing requested task" in proc2.stderr


def test_gate_rejects_duplicate_and_extra_tasks(tmp_path: Path):
    mc = _mc_payload()
    mc["tasks"].append(json.loads(json.dumps(mc["tasks"][0])))
    proc = _run_gate(tmp_path / "dup", mc=mc)
    assert proc.returncode != 0
    assert "duplicate" in proc.stderr

    mc2 = _mc_payload()
    mc2["tasks"].append(_mc_task("arc_easy", 0.58))
    proc2 = _run_gate(tmp_path / "extra", mc=mc2)
    assert proc2.returncode != 0
    assert "unexpected task" in proc2.stderr


def test_gate_rejects_missing_counters(tmp_path: Path):
    # MC health counter missing.
    mc = _mc_payload()
    mc["tasks"][0].pop("unscored_count")
    p1 = _run_gate(tmp_path / "mc", mc=mc)
    assert p1.returncode != 0 and "missing health counter" in p1.stderr

    # Reasoning think counter missing.
    reas = _reas_payload()
    reas["runs"][0]["tasks"][0].pop("n_think_open")
    p2 = _run_gate(tmp_path / "reas", reas=reas)
    assert p2.returncode != 0 and "think_open" in p2.stderr

    # Chat gate counter missing.
    chat = _chat_payload()
    chat["gate"].pop("n_rep_loop")
    p3 = _run_gate(tmp_path / "chat", chat=chat)
    assert p3.returncode != 0 and "missing counter n_rep_loop" in p3.stderr

    # Chat summary counter missing/inconsistent.
    chat2 = _chat_payload()
    chat2.pop("n_slop")
    p4 = _run_gate(tmp_path / "chat2", chat=chat2)
    assert p4.returncode != 0 and "missing counter n_slop" in p4.stderr


def test_gate_rejects_null_acc_norm_and_no_raw_acc_fallback(tmp_path: Path):
    mc = _mc_payload()
    mc["tasks"][0]["acc_norm"] = None
    p1 = _run_gate(tmp_path / "top", mc=mc)
    assert p1.returncode != 0
    assert "missing finite acc_norm" in p1.stderr

    mc2 = _mc_payload()
    for pl in mc2["tasks"][0]["ensemble"]["per_loop"]:
        if pl["num_loops"] == 4:
            pl["acc_norm"] = None
            pl["acc"] = 0.55  # raw acc must NOT rescue a null/missing acc_norm
    p2 = _run_gate(tmp_path / "loop", mc=mc2)
    assert p2.returncode != 0
    assert "raw acc fallback removed" in p2.stderr


def test_gate_rejects_missing_or_none_chat_gate(tmp_path: Path):
    chat = _chat_payload(include_gate=False)
    p1 = _run_gate(tmp_path / "missing", chat=chat)
    assert p1.returncode != 0
    assert "missing/malformed gate" in p1.stderr

    chat2 = _chat_payload(gate_passed_override=None)
    p2 = _run_gate(tmp_path / "none", chat=chat2)
    assert p2.returncode != 0
    assert "did not pass" in p2.stderr

    chat3 = _chat_payload(passed=False, gate_passed_override=False)
    p3 = _run_gate(tmp_path / "false", chat=chat3)
    assert p3.returncode != 0
    assert "did not pass" in p3.stderr


def test_gate_chat_max_rep_loops_validator(tmp_path: Path):
    chat = _chat_payload()
    chat["gate"]["n_rep_loop"] = 1
    chat["gate"]["max_rep_loops"] = 1
    p_ok = _run_gate(tmp_path / "one_ok", chat=chat, chat_max_rep_loops="1")
    assert p_ok.returncode == 0, p_ok.stderr

    chat_strict = _chat_payload()
    chat_strict["gate"]["n_rep_loop"] = 1
    chat_strict["gate"]["max_rep_loops"] = 0
    p_strict = _run_gate(tmp_path / "one_strict", chat=chat_strict, chat_max_rep_loops="0")
    assert p_strict.returncode != 0
    assert "n_rep_loop=1 > max_rep_loops=0" in p_strict.stderr

    chat_two = _chat_payload()
    chat_two["gate"]["n_rep_loop"] = 2
    chat_two["gate"]["max_rep_loops"] = 1
    p_two = _run_gate(tmp_path / "two", chat=chat_two, chat_max_rep_loops="1")
    assert p_two.returncode != 0
    assert "n_rep_loop=2 > max_rep_loops=1" in p_two.stderr

    chat_over = _chat_payload()
    chat_over["gate"]["n_rep_loop"] = 1
    chat_over["gate"]["max_rep_loops"] = 2
    p_over = _run_gate(tmp_path / "over", chat=chat_over, chat_max_rep_loops="1")
    assert p_over.returncode != 0
    assert "exceeds configured" in p_over.stderr


def test_gate_rejects_truncated_chat_above_threshold_and_allows_within(tmp_path: Path):
    chat = _chat_payload(n_turns=4, n_truncated=1, passed=True)
    p1 = _run_gate(tmp_path / "strict", chat=chat, chat_max_trunc="0.0")
    assert p1.returncode != 0
    assert "truncated" in p1.stderr

    p2 = _run_gate(tmp_path / "tol", chat=chat, chat_max_trunc="0.25")
    assert p2.returncode == 0, p2.stderr

    p3 = _run_gate(tmp_path / "tol_fail", chat=chat, chat_max_trunc="0.20")
    assert p3.returncode != 0 and "truncated" in p3.stderr


def test_gate_mc_pair_denominator_uses_actual_pairs_or_status_fraction(tmp_path: Path):
    # 4-choice hellaswag, 200 items -> 800 pairs. 30/800 = 0.0375 <= 0.05.
    # Old buggy denominator n_items*2 = 400 -> 0.075 would over-reject.
    mc = _mc_payload()
    for t in mc["tasks"]:
        if t["task"] != "hellaswag":
            continue
        t["unscored_count"] = 30
        t["truncated_count"] = 30
    proc = _run_gate(tmp_path / "pass", mc=mc)
    assert proc.returncode == 0, proc.stderr

    # Same task with emitted status_fraction passes too (fraction convention).
    mc2 = _mc_payload()
    for t in mc2["tasks"]:
        if t["task"] == "hellaswag":
            t["unscored_count"] = 30
            t["status_fraction"] = 0.04
    p2 = _run_gate(tmp_path / "status", mc=mc2)
    assert p2.returncode == 0, p2.stderr

    # 50/800 = 0.0625 > 0.05 must fail.
    mc3 = _mc_payload()
    for t in mc3["tasks"]:
        if t["task"] == "hellaswag":
            t["unscored_count"] = 50
    p3 = _run_gate(tmp_path / "fail", mc=mc3)
    assert p3.returncode != 0
    assert "unscored" in p3.stderr


def test_gate_floor_mutants_per_task_loop_extract_and_think(tmp_path: Path):
    # Per-task MC floor at r4.
    mc = _mc_payload()
    for t in mc["tasks"]:
        if t["task"] == "piqa":
            for pl in t["ensemble"]["per_loop"]:
                if pl["num_loops"] == 4:
                    pl["acc_norm"] = 0.40
    p1 = _run_gate(tmp_path / "r4", mc=mc)
    assert p1.returncode != 0 and "r4" in p1.stderr and "floor" in p1.stderr

    # Per-task reasoning extract floor.
    reas = _reas_payload()
    reas["runs"][0]["tasks"][0]["extract_rate"] = 0.30
    p2 = _run_gate(tmp_path / "extract", reas=reas)
    assert p2.returncode != 0 and "extract_rate" in p2.stderr

    # Per-r extract mean floor.
    reas2 = _reas_payload()
    for t in reas2["runs"][0]["tasks"]:
        t["extract_rate"] = 0.58
    p3 = _run_gate(tmp_path / "extract_loop", reas=reas2)
    assert p3.returncode != 0 and "extract" in p3.stderr

    # Think-required run rejects vacuous closed_think_rate=1.0 with no opens.
    reas3 = _reas_payload(think_mode="required")
    p4 = _run_gate(tmp_path / "think_open", reas=reas3, think_required="1")
    assert p4.returncode != 0 and "think_open_rate" in p4.stderr

    # Opened but unclosed think fails closed_given_open.
    reas4 = _reas_payload(think_mode="required")
    for run in reas4["runs"]:
        for t in run["tasks"]:
            t["n_think_open"] = 100
            t["n_think_unclosed"] = 40
    p5 = _run_gate(tmp_path / "closed", reas=reas4, think_required="1")
    assert p5.returncode != 0 and "closed_given_open" in p5.stderr

    # Forced-close above the 0.05 cap fails.
    reas5 = _reas_payload(think_mode="required")
    for run in reas5["runs"]:
        for t in run["tasks"]:
            t["n_think_open"] = 100
            t["n_think_unclosed"] = 0
            t["n_forced_close"] = 20
            t["forced_close_rate"] = 0.2
    p6 = _run_gate(tmp_path / "forced", reas=reas5, think_required="1")
    assert p6.returncode != 0 and "forced_close_rate" in p6.stderr

    # Think run with good metrics passes.
    reas6 = _reas_payload(think_mode="required")
    for run in reas6["runs"]:
        for t in run["tasks"]:
            t["n_think_open"] = 100
            t["n_think_unclosed"] = 2
    p7 = _run_gate(tmp_path / "think_ok", reas=reas6, think_required="1")
    assert p7.returncode == 0, p7.stderr

    # Explicit new think fields on a plain run (closed_given_open=null) pass
    # without requiring legacy n_think_* counters.
    reas7 = _reas_payload(think_mode=None)
    for run in reas7["runs"]:
        for t in run["tasks"]:
            for k in ("n_think_open", "n_think_unclosed", "n_forced_close", "closed_think_rate"):
                t.pop(k, None)
            t["think_open_rate"] = 0.0
            t["closed_given_open"] = None
            t["forced_close_rate"] = 0.0
    p8 = _run_gate(tmp_path / "explicit_plain", reas=reas7)
    assert p8.returncode == 0, p8.stderr


# ---------------------------------------------------------------------------
# full-pipeline stub helpers
# ---------------------------------------------------------------------------


def _pipeline_stub_behavior(
    tmp_path: Path,
    *,
    candidate_mc_acc: float = 0.57,
    fail_stage3c_gate: bool = False,
    log_path: Path | None = None,
) -> str:
    calls_log = log_path or (tmp_path / "calls.jsonl")
    return f"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)

script = Path(args[0]).name if args else ""
Path({str(calls_log)!r}).parent.mkdir(parents=True, exist_ok=True)
with open({str(calls_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"script": script, "args": args}}) + "\\n")

def _flag(name, default=""):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default

def _mc_payload(task_names, acc, loops):
    tasks = []
    for name in [t for t in task_names.split(",") if t]:
        tasks.append({{
            "task": name, "kind": "mc", "acc": acc, "acc_norm": acc,
            "n": 200, "unscored_count": 0, "truncated_count": 0,
            "items_fully_unscored": 0,
            "ensemble": {{"per_loop": [
                {{"num_loops": r, "acc_norm": acc, "unscored_count": 0, "truncated_count": 0}}
                for r in loops
            ]}},
        }})
    return {{"mean_acc_norm": acc, "mean_acc": acc, "tasks": tasks}}

def _reas_payload(task_names, loops, offset=0.0):
    defaults = {{"svamp": 0.30, "gsm8k": 0.30, "bbh_bool": 0.68, "bbh_nav": 0.68, "bbh_track3": 0.56}}
    runs = []
    for idx, r in enumerate(loops):
        tasks = []
        for name in [t for t in task_names.split(",") if t]:
            tasks.append({{
                "task": name, "n": 200,
                "acc": max(0.0, defaults.get(name, 0.5) + offset + 0.005 * idx),
                "extract_rate": 0.90,
                "n_think_open": 0, "n_think_unclosed": 0, "n_forced_close": 0,
                "forced_close_rate": 0.0, "closed_think_rate": 1.0,
            }})
        runs.append({{"num_loops": r,
                     "mean_acc": sum(t["acc"] for t in tasks) / max(1, len(tasks)),
                     "tasks": tasks}})
    return {{"mode": "checkpoint", "think_mode": "none", "runs": runs}}

if script == "eval_chat_smoke.py":
    out_json = Path(_flag("--out-json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    chat = {{
        "n_turns": 4, "n_empty": 0, "n_slop": 0, "n_truncated": 0,
        "results": [
            {{"id": f"p{{i}}", "category": "general",
              "turns": [{{"assistant": "ok", "stop_reason": "eos"}}]}}
            for i in range(4)
        ],
        "gate": {{
            "passed": True, "n_turns": 4, "n_empty": 0, "n_slop": 0,
            "n_rep_loop": 0, "n_format_leak": 0, "n_truncated": 0,
            "fail_on_truncation": True, "failures": [],
        }},
    }}
    out_json.write_text(json.dumps(chat))
    out_md = _flag("--out")
    if out_md:
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text("ok\\n")
    sys.exit(0)

if script == "eval_mc.py":
    out_json = Path(_flag("--out-json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    task_names = _flag("--tasks", "hellaswag")
    loops = [int(x) for x in _flag("--loop-ensemble", "4,6,8").split(",") if x.strip()]
    if {str(fail_stage3c_gate)!r} == "True" and out_json.name.startswith("gate_stage3c"):
        payload = _mc_payload(task_names, 0.20, loops)
    elif out_json.name == "final_mc.json" or out_json.name.startswith("publish_mc"):
        payload = _mc_payload(task_names, 0.60, loops)
    elif out_json.name.startswith("wise_"):
        payload = _mc_payload(task_names, {candidate_mc_acc}, loops)
    else:
        payload = _mc_payload(task_names, 0.60, loops)
    out_json.write_text(json.dumps(payload))
    preds = _flag("--save-preds")
    if preds:
        Path(preds).parent.mkdir(parents=True, exist_ok=True)
        Path(preds).write_text("")
    sys.exit(0)

if script == "eval_reasoning.py":
    out_p = Path(_flag("--output"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    task_names = _flag("--tasks", "gsm8k")
    loops = [int(x) for x in _flag("--num-loops", "4,6,8").split(",") if x.strip()]
    out_p.write_text(json.dumps(_reas_payload(task_names, loops)))
    sys.exit(0)

if script == "train_sft.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"SFT_FINAL")
    sys.exit(0)

if script == "train_grpo.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"GRPO_FINAL")
    sys.exit(0)

if script == "merge_wise_ft.py":
    if "--eval-gate" in args:
        sys.exit(0)
    out_ckpt = Path(_flag("--out"))
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_ckpt.write_bytes(b"WISE_CAND")
    sys.exit(0)

if script == "train_kd.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt_final.pt").write_bytes(b"GKD_FINAL")
    sys.exit(0)

if script == "generate_rft_rollouts.py":
    out_dir = Path(_flag("--out-dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3c_rft.jsonl").write_text(
        json.dumps({{"messages": [{{"role": "user", "content": "q"}},
                                   {{"role": "assistant", "content": "a"}}]}}) + "\\n"
    )
    manifest = {{
        "stage": "stage3c_rft",
        "ckpt": _flag("--ckpt"),
        "variant": _flag("--variant", "looped_engram_50m_v4"),
        "num_samples": int(_flag("--num-samples", "8")),
        "temperature": float(_flag("--temperature", "0.7")),
        "top_p": float(_flag("--top-p", "0.95")),
        "max_new_tokens": int(_flag("--max-new-tokens", "512")),
        "max_per_prompt": int(_flag("--max-per-prompt", "2")),
        "think_mode": _flag("--think-mode", "none"),
        "seed": int(_flag("--seed", "42")),
        "kept_rows": 100,
        "kept_assistant_token_percentiles": {{"mean": 100.0, "p50": 90.0, "p90": 160.0}},
        "replay": {{"replay_3a_frac_requested": float(_flag("--replay-3a-frac", "0.15"))}},
    }}
    (out_dir / "stage3c_rft_manifest.json").write_text(json.dumps(manifest))
    sys.exit(0)

raise SystemExit(f"unexpected stub invocation: {{args}}")
"""


def _write_pipeline_inputs(work: Path, data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    (data / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "q"}]}\n', encoding="utf-8")
    (data / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "q"}]}\n', encoding="utf-8")
    cache = data / "eval_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "dummy.json").write_text("{}", encoding="utf-8")
    (work / "sft_3a").mkdir(parents=True, exist_ok=True)
    (work / "sft_3b").mkdir(parents=True, exist_ok=True)
    (work / "sft_3a" / "ckpt_final.pt").write_bytes(b"S3A_CKPT")
    (work / "sft_3b" / "ckpt_final.pt").write_bytes(b"S3B_CKPT")


def test_candidate_below_unmerged_grpo_baseline_is_not_promoted(tmp_path: Path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    _write_pipeline_inputs(work, data)
    stub = _make_stub_python(tmp_path / "stub_py", _pipeline_stub_behavior(tmp_path, candidate_mc_acc=0.55))
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["ENABLE_GKD"] = "0"
    env["WISE_FT_ALPHAS"] = "0.5"
    proc = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(data),
            "--work-root", str(work),
            "--skip-prep", "--skip-3a", "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "hard-gate PASS" in proc.stdout
    assert "below unmerged GRPO baseline" in proc.stdout
    # Unmerged GRPO final stays the published artifact (0.57 < 0.60 - 0.015 tol).
    assert (work / "ckpt_best.pt").read_bytes() == b"GRPO_FINAL"
    assert not (work / "ckpt_best.pt.tmp").exists()
    # Final / candidate / publish gates all ran chat smoke and absolute MC checks.
    assert (work / "eval" / "final_chat_smoke.json").exists()
    assert (work / "eval" / "wise_a0.5_chat_smoke.json").exists()
    assert (work / "eval" / "publish_chat_smoke.json").exists()


def test_dry_run_missing_inputs_fail_preflight(tmp_path: Path):
    # run_stage34_v3.sh: missing stage2/data/cache.
    p1 = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(tmp_path / "no_data"),
            "--work-root", str(tmp_path / "w1"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert p1.returncode != 0
    assert "preflight" in p1.stderr

    # Missing data files with prep skipped and cache present.
    data = tmp_path / "data_ok"
    data.mkdir()
    cache = data / "eval_cache"
    cache.mkdir()
    (cache / "x.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "stage2.pt"
    s2.write_bytes(b"S2")
    p2 = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--stage2-ckpt", str(s2),
            "--data-dir", str(data),
            "--work-root", str(tmp_path / "w2"),
            "--skip-prep", "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert p2.returncode != 0
    assert "stage3a.jsonl" in p2.stderr

    # run_stage3_sft.sh missing data jsonl.
    p3 = subprocess.run(
        [
            "bash", str(STAGE3_SCRIPT),
            "--stage2-ckpt", str(s2),
            "--data-dir", str(tmp_path / "no_s3data"),
            "--work-root", str(tmp_path / "w3"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert p3.returncode != 0
    assert "preflight" in p3.stderr


def test_rft_budget_derivation_preset_and_eval_cache_wiring(tmp_path: Path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    cache = data / "eval_cache"
    cache.mkdir()
    (cache / "x.json").write_text("{}", encoding="utf-8")
    s2 = tmp_path / "stage2.pt"
    s2.write_bytes(b"S2")
    rft_dir = work / "rft"
    rft_dir.mkdir(parents=True)
    manifest = {
        "ckpt": str(s2),
        "variant": "looped_engram_50m_v4",
        "kept_rows": 100,
        "kept_assistant_token_percentiles": {"mean": 100.0, "p50": 90.0, "p90": 160.0},
        "replay": {"replay_3a_frac_requested": 0.15},
    }
    (rft_dir / "stage3c_rft_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    env = os.environ.copy()
    env["ENABLE_RFT"] = "1"
    proc = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--stage2-ckpt", str(s2),
            "--data-dir", str(data),
            "--work-root", str(work),
            "--dry-run", "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    out = proc.stdout
    prep_lines = [ln for ln in out.splitlines() if "prepare_stage3_sft.py" in ln]
    assert prep_lines and all(f"--eval-cache-dir {cache}" in ln for ln in prep_lines)
    gen_lines = [ln for ln in out.splitlines() if "generate_rft_rollouts.py" in ln]
    assert gen_lines
    assert f"--eval-cache-dir {cache}" in gen_lines[0]
    assert "--resume" in gen_lines[0]
    s3c_lines = [ln for ln in out.splitlines() if "train_sft.py" in ln and "--stage-tag stage3c" in ln]
    assert len(s3c_lines) == 1
    s3c = s3c_lines[0]
    epochs = 2.0
    final_rows = 100 / (1.0 - 0.15)
    exp_tokens = math.ceil(epochs * final_rows * 100.0)
    exp_steps = math.ceil(epochs * final_rows / (4 * 32))
    assert "--preset stage3b" in s3c
    assert "--lr 2e-6" in s3c
    assert "--lr-schedule wsd" in s3c
    assert "--grad-checkpoint-mode loop" in s3c
    assert "--deep-supervision stochastic" in s3c
    assert f"--max-tokens {exp_tokens}" in s3c
    assert f"--max-steps {exp_steps}" in s3c
    assert "--max-tokens 20000000" not in s3c


def test_stage3_sft_rft_budget_preset_and_resume_flag_dry_run(tmp_path: Path):
    data = tmp_path / "data_s3rft"
    data.mkdir()
    cache = data / "eval_cache"
    cache.mkdir()
    (cache / "x.json").write_text("{}", encoding="utf-8")
    (data / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    work = tmp_path / "work_s3rft"
    (work / "stage3a").mkdir(parents=True)
    (work / "stage3b").mkdir(parents=True)
    base_ckpt = work / "stage3b" / "ckpt_final.pt"
    base_ckpt.write_bytes(b"S3B_RFT_BASE")
    (work / "stage3a" / "ckpt_final.pt").write_bytes(b"S3A")
    rft_dir = tmp_path / "rft_out"
    rft_dir.mkdir()
    manifest = {
        "ckpt": str(base_ckpt),
        "variant": "looped_engram_50m_v4",
        "kept_rows": 50,
        "kept_assistant_token_percentiles": {"mean": 120.0, "p50": 100.0, "p90": 180.0},
        "replay": {"replay_3a_frac_requested": 0.15},
    }
    (rft_dir / "stage3c_rft_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    env = os.environ.copy()
    env["RFT_OUT_DIR"] = str(rft_dir)
    proc = subprocess.run(
        [
            "bash", str(STAGE3_SCRIPT),
            "--variant", "looped_engram_50m_v4",
            "--data-dir", str(data),
            "--work-root", str(work),
            "--skip-3a", "--skip-3b", "--no-eval-between",
            "--enable-rft", "--dry-run", "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    out = proc.stdout
    gen_lines = [ln for ln in out.splitlines() if "generate_rft_rollouts.py" in ln]
    assert gen_lines
    assert f"--eval-cache-dir {cache}" in gen_lines[0]
    assert "--resume" in gen_lines[0]
    s3c_lines = [ln for ln in out.splitlines() if "train_sft.py" in ln and "--stage-tag stage3c" in ln]
    assert len(s3c_lines) == 1
    s3c = s3c_lines[0]
    exp_tokens = math.ceil(2.0 * (50 / 0.85) * 120.0)
    exp_steps = math.ceil(2.0 * (50 / 0.85) / (4 * 8))
    assert "--preset stage3b" in s3c
    assert "--lr 2e-6" in s3c
    assert "--lr-schedule wsd" in s3c
    assert "--grad-checkpoint-mode loop" in s3c
    assert "--deep-supervision stochastic" in s3c
    assert f"--max-tokens {exp_tokens}" in s3c
    assert f"--max-steps {exp_steps}" in s3c


def test_resume_provenance_mismatch_rejected(tmp_path: Path):
    # run_stage3_sft.sh stage3a resume with same path but changed data content.
    data = tmp_path / "data"
    data.mkdir()
    s3a_jsonl = data / "stage3a.jsonl"
    s3a_jsonl.write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    (data / "stage3b.jsonl").write_text('{"messages": [{"role": "user", "content": "b"}]}\n', encoding="utf-8")
    s2 = tmp_path / "stage2.pt"
    s2.write_bytes(b"S2")
    work = tmp_path / "work_s3"
    (work / "stage3b").mkdir(parents=True)
    (work / "stage3b" / "ckpt_final.pt").write_bytes(b"B_EXISTING")
    stub = _make_stub_python(
        tmp_path / "stub_s3",
        _pipeline_stub_behavior(tmp_path / "stub_tmp", candidate_mc_acc=0.55),
    )
    env = os.environ.copy()
    env["PYTHON"] = str(stub)
    env["ENABLE_WISE_FT"] = "0"
    cmd = [
        "bash", str(STAGE3_SCRIPT),
        "--variant", "looped_engram_50m_v4",
        "--stage2-ckpt", str(s2),
        "--data-dir", str(data),
        "--work-root", str(work),
        "--skip-3b", "--no-eval-between",
    ]
    p1 = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
    assert p1.returncode == 0, f"stdout:\n{p1.stdout}\nstderr:\n{p1.stderr}"
    assert (work / "stage3a" / ".stage_provenance.json").exists()
    # Change input content, then resume in the same path -> fail closed.
    s3a_jsonl.write_text('{"messages": [{"role": "user", "content": "changed"}]}\n', encoding="utf-8")
    p2 = subprocess.run(cmd + ["--resume"], capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
    assert p2.returncode != 0
    assert "provenance mismatch" in p2.stderr

    # run_stage34_v3.sh stage3a resume mismatch too.
    work34 = tmp_path / "work34"
    data34 = tmp_path / "data34"
    _write_pipeline_inputs(work34, data34)
    # Remove the pre-created sft_3a final so stage3a trains and writes a marker.
    (work34 / "sft_3a" / "ckpt_final.pt").unlink()
    stub2 = _make_stub_python(
        tmp_path / "stub_34",
        _pipeline_stub_behavior(tmp_path / "stub34_tmp", candidate_mc_acc=0.55),
    )
    env2 = os.environ.copy()
    env2["PY"] = str(stub2)
    env2["ENABLE_GKD"] = "0"
    env2["WISE_FT_ALPHAS"] = "0.5"
    cmd34 = [
        "bash", str(STAGE34_SCRIPT),
        "--stage2-ckpt", str(s2),
        "--data-dir", str(data34),
        "--work-root", str(work34),
        "--skip-prep", "--skip-3b",
    ]
    p3 = subprocess.run(cmd34, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env2)
    assert p3.returncode == 0, f"stdout:\n{p3.stdout}\nstderr:\n{p3.stderr}"
    (data34 / "stage3a.jsonl").write_text('{"messages": [{"role": "user", "content": "changed"}]}\n', encoding="utf-8")
    p4 = subprocess.run(cmd34 + ["--resume"], capture_output=True, text=True, cwd=str(REPO_ROOT), env=env2)
    assert p4.returncode != 0
    assert "provenance mismatch" in p4.stderr


def test_gkd_unmarked_resume_dir_rejected(tmp_path: Path):
    work = tmp_path / "work_gkd"
    data = tmp_path / "data_gkd"
    _write_pipeline_inputs(work, data)
    (work / "gkd").mkdir(parents=True)
    (work / "gkd" / "ckpt_final.pt").write_bytes(b"STALE_GKD")
    stub = _make_stub_python(tmp_path / "stub_gkd", _pipeline_stub_behavior(tmp_path / "stub_gkd_tmp"))
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["GKD_TEACHER_VLLM_URL"] = "http://127.0.0.1:8000"
    proc = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(data),
            "--work-root", str(work),
            "--skip-prep", "--skip-3a", "--skip-3b",
            "--enable-gkd", "--resume",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode != 0
    assert "unmarked pre-existing GKD resume dir" in proc.stderr


def test_stage3c_relative_gate_failure_falls_back_to_stage3b(tmp_path: Path):
    work = tmp_path / "work_rft"
    data = tmp_path / "data_rft"
    _write_pipeline_inputs(work, data)
    log = tmp_path / "calls_rft.jsonl"
    stub = _make_stub_python(
        tmp_path / "stub_rft",
        _pipeline_stub_behavior(
            tmp_path / "stub_rft_tmp",
            candidate_mc_acc=0.55,
            fail_stage3c_gate=True,
            log_path=log,
        ),
    )
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["ENABLE_RFT"] = "1"
    env["ENABLE_GKD"] = "0"
    env["WISE_FT_ALPHAS"] = "0.5"
    proc = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(data),
            "--work-root", str(work),
            "--skip-prep", "--skip-3a", "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "FALLBACK" in proc.stdout and "stage3c" in proc.stdout
    calls = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    gen_calls = [c for c in calls if c["script"] == "generate_rft_rollouts.py"]
    assert gen_calls
    s3c_sft_calls = [
        c for c in calls
        if c["script"] == "train_sft.py" and "--stage-tag" in c["args"]
        and c["args"][c["args"].index("--stage-tag") + 1] == "stage3c"
    ]
    assert s3c_sft_calls
    grpo_calls = [c for c in calls if c["script"] == "train_grpo.py"]
    assert grpo_calls
    grpo_args = grpo_calls[-1]["args"]
    assert grpo_args[grpo_args.index("--ckpt") + 1].endswith("sft_3b/ckpt_final.pt")
    state = json.loads((work / "state.json").read_text())
    assert state["stage3c_status"] == "fallback"


def test_chat_no_fail_on_truncation_passed_when_threshold_positive(tmp_path: Path):
    work = tmp_path / "work_tol"
    data = tmp_path / "data_tol"
    _write_pipeline_inputs(work, data)
    log = tmp_path / "calls_tol.jsonl"
    stub = _make_stub_python(
        tmp_path / "stub_tol",
        _pipeline_stub_behavior(tmp_path / "stub_tol_tmp", log_path=log),
    )
    env = os.environ.copy()
    env["PY"] = str(stub)
    env["ENABLE_GKD"] = "0"
    env["WISE_FT_ALPHAS"] = "0.5"
    env["GATE_CHAT_MAX_TRUNCATED_FRAC"] = "0.10"
    env["GATE_CHAT_MAX_REP_LOOPS"] = "1"
    proc = subprocess.run(
        [
            "bash", str(STAGE34_SCRIPT),
            "--data-dir", str(data),
            "--work-root", str(work),
            "--skip-prep", "--skip-3a", "--skip-3b",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    calls = [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]
    chat_calls = [c for c in calls if c["script"] == "eval_chat_smoke.py"]
    assert chat_calls
    assert all("--no-fail-on-truncation" in c["args"] for c in chat_calls)
    assert all("--max-rep-loops" in c["args"] for c in chat_calls)
    for c in chat_calls:
        idx = c["args"].index("--max-rep-loops")
        assert c["args"][idx + 1] == "1"


def test_torchinductor_cache_dir_persisted_in_run_g4():
    src = G4_SCRIPT.read_text(encoding="utf-8")
    assert "export TORCHINDUCTOR_CACHE_DIR=" in src
    assert "$RUN_ROOT/cache/torchinductor" in src
    proc = subprocess.run(["bash", "-n", str(G4_SCRIPT)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_5090_resolves_current_run_manifest_only(tmp_path: Path):
    work = tmp_path / "v4post"
    stage3 = work / "stage3"
    (stage3 / "stage3b").mkdir(parents=True)
    (stage3 / "stage3b" / "ckpt_final.pt").write_bytes(b"S3B")
    (stage3 / "ckpt_best.pt").write_bytes(b"STALE_WISE")
    (stage3 / "stage3c_rft").mkdir()
    (stage3 / "stage3c_rft" / "ckpt_final.pt").write_bytes(b"STALE_RFT")
    # Legacy stale root artifact must never be adopted.
    (work / "ckpt_best.pt").write_bytes(b"LEGACY_ROOT")
    manifest = {
        "work_root": str(work),
        "work_root_realpath": str(work.resolve()),
        "enable_rft": False,
        "enable_wise_ft": True,
        "wise_ft_promoted": False,
        "final_ckpt": str(stage3 / "stage3b" / "ckpt_final.pt"),
    }
    (stage3 / "stage3_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "WORK_ROOT": str(work),
            "S3_DATA_DIR": str(tmp_path / "s3data"),
            "DISK_SAFETY_GB": "0",
            "ENABLE_RFT": "0",
            "ENABLE_WISE_FT": "1",
        }
    )
    proc = subprocess.run(
        [
            "bash", str(POST5090_SCRIPT),
            "--dry-run", "--skip-stage2", "--skip-stage3",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    grpo_line = [ln for ln in out.splitlines() if "+" in ln and "train_grpo.py" in ln][0]
    assert f"--ckpt {stage3}/stage3b/ckpt_final.pt" in grpo_line
    assert "ckpt_best.pt" not in grpo_line
    assert "stage3c_rft" not in grpo_line

    # Stale manifest from another work_root must not be trusted.
    manifest_bad = dict(manifest)
    manifest_bad["work_root"] = str(tmp_path / "other_run")
    manifest_bad["work_root_realpath"] = str((tmp_path / "other_run").resolve())
    manifest_bad["final_ckpt"] = str(stage3 / "ckpt_best.pt")
    (stage3 / "stage3_manifest.json").write_text(json.dumps(manifest_bad), encoding="utf-8")
    proc2 = subprocess.run(
        [
            "bash", str(POST5090_SCRIPT),
            "--dry-run", "--skip-stage2", "--skip-stage3",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    out2 = proc2.stdout + proc2.stderr
    grpo_line2 = [ln for ln in out2.splitlines() if "+" in ln and "train_grpo.py" in ln][0]
    assert "--ckpt" in grpo_line2
    assert str(stage3 / "ckpt_best.pt") not in grpo_line2
