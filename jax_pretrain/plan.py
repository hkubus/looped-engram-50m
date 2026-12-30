"""Git-driven Kaggle run plan: ``jax_pretrain/kaggle_plan.json``.

A Kaggle TPU kernel sitting in the 35h queue clones whatever is on
``origin/main`` when it dequeues. This module lets that kernel read a
version-controlled plan file at startup (and between phases) so the run
executes whatever the latest merged plan says — no kernel re-upload needed.

Plan schema (all fields optional)::

    {
      "version": 1,
      "mode": "ablate-and-pretrain" | "pretrain" | "smoke-test",
      "candidate_variants": ["looped_engram_100m_v4", ...],
      "stage1_variant": "looped_engram_100m_v4",
      "tie_break_preferred": "looped_engram_100m_v4",
      "data_path": "https://cp.hkub.us/le50m/manifest.json",
      "ablation_backup_url": "https://cp.hkub.us/le50m/...",
      "stage1_backup_url": "https://cp.hkub.us/le50m/...",
      "ablation_tokens": 200000000,
      "stage1_max_tokens": 20000000000,
      "max_wall_minutes": 515.0,
      "extra_args": {"grad-accum": 8, "engram-lazy-lion": true, ...},
      "phase_overrides": {
        "ablation": {"extra_args": {...}},
        "stage1": {"extra_args": {...}}
      }
    }

``extra_args`` keys map to CLI flags: ``"grad-accum": 8`` -> ``--grad-accum 8``,
``"engram-lazy-lion": true`` -> ``--engram-lazy-lion``, ``"export-pt": false``
-> ``--no-export-pt``. CLI flags passed explicitly to the runner always win
over plan values (argparse last-occurrence-wins).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

PLAN_FILENAME = "kaggle_plan.json"
PLAN_PATH = Path(__file__).resolve().parent / PLAN_FILENAME

# Fields that map directly onto ablate_and_pretrain CLI args.
PLAN_ORCHESTRATOR_FIELDS = {
    "data_path": "--data-path",
    "ablation_backup_url": "--ablation-backup-url",
    "stage1_backup_url": "--stage1-backup-url",
    "ablation_tokens": "--ablation-tokens",
    "stage1_max_tokens": "--stage1-max-tokens",
    "max_wall_minutes": "--max-wall-minutes",
    "out_dir": "--out-dir",
}

# Fields that map onto kaggle_runner / train_tpu CLI args (used when the runner
# launches train_tpu directly, not via the orchestrator).
# Order matters: more specific runner keys (backup_url, max_wall_mins) follow
# orchestrator aliases (stage1_backup_url, max_wall_minutes) so they win via
# argparse last-occurrence-wins if both are present in the same plan.
PLAN_RUNNER_FIELDS = {
    "data_path": "--data-path",
    "stage1_backup_url": "--backup-url",
    "backup_url": "--backup-url",
    "max_wall_minutes": "--max-wall-mins",
    "max_wall_mins": "--max-wall-mins",
    "out_dir": "--out-dir",
    "stage1_max_tokens": "--max-tokens",
}

# Union for plan_to_cli_args (backward compat: orchestrator flag names win on
# shared keys such as max_wall_minutes, stage1_backup_url, stage1_max_tokens).
_PLAN_CLI_FIELDS = {**PLAN_RUNNER_FIELDS, **PLAN_ORCHESTRATOR_FIELDS}

_VALID_MODES = ("ablate-and-pretrain", "pretrain", "smoke-test")


def load_plan(path: Optional[Path] = None) -> dict[str, Any]:
    """Load and validate ``kaggle_plan.json``. Returns {} if missing or invalid.

    Never raises — a bad plan must not kill a 35h-queued kernel; it falls back
    to built-in defaults and logs a warning.
    """
    plan_path = Path(path) if path is not None else PLAN_PATH
    if not plan_path.is_file():
        return {}
    try:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"[plan] warning: failed to parse {plan_path}: {exc}; using defaults", flush=True)
        return {}
    if not isinstance(data, dict):
        print(f"[plan] warning: {plan_path} is not a JSON object; using defaults", flush=True)
        return {}
    mode = data.get("mode")
    if mode is not None and mode not in _VALID_MODES:
        print(f"[plan] warning: unknown mode {mode!r}; using defaults", flush=True)
        return {}
    if "extra_args" in data and data["extra_args"] is not None and not isinstance(data["extra_args"], dict):
        print(
            f"[plan] warning: {plan_path} extra_args is not an object; ignoring extra_args",
            flush=True,
        )
        data = dict(data)
        data["extra_args"] = {}
    if (
        "phase_overrides" in data
        and data["phase_overrides"] is not None
        and not isinstance(data["phase_overrides"], dict)
    ):
        print(
            f"[plan] warning: {plan_path} phase_overrides is not an object; ignoring phase_overrides",
            flush=True,
        )
        data = dict(data)
        data["phase_overrides"] = {}
    return data


def scalar_args_to_cli(
    plan: dict[str, Any],
    *,
    fields: Optional[dict[str, str]] = None,
) -> list[str]:
    """Convert top-level scalar plan fields to CLI flags.

    ``fields`` selects which field->flag mapping to use (defaults to the union
    of orchestrator + runner fields). Pass ``_PLAN_ORCHESTRATOR_FIELDS`` when
    prepending to the orchestrator argv, ``_PLAN_RUNNER_FIELDS`` for the runner.
    Does NOT include ``extra_args`` — those are phase-specific.
    """
    mapping = fields if fields is not None else _PLAN_CLI_FIELDS
    args: list[str] = []
    for field, flag in mapping.items():
        if field in plan and plan[field] is not None:
            args += [flag, str(plan[field])]
    return args


def plan_to_cli_args(
    plan: dict[str, Any],
    *,
    phase: Optional[str] = None,
    fields: Optional[dict[str, str]] = None,
) -> list[str]:
    """Convert a plan dict to CLI args for the runner/orchestrator.

    ``phase`` optionally selects ``plan["phase_overrides"][phase]`` whose
    ``extra_args`` are merged on top of the top-level ``extra_args``.
    ``fields`` selects the scalar field->flag mapping (defaults to
    ``_PLAN_CLI_FIELDS``; pass ``PLAN_RUNNER_FIELDS`` for direct ``train_tpu``
    or ``PLAN_ORCHESTRATOR_FIELDS`` for ``ablate_and_pretrain``).
    """
    args = scalar_args_to_cli(plan, fields=fields)
    args += extra_args_to_cli(plan, phase=phase)
    return args


def extract_explicit_dests(
    parser: argparse.ArgumentParser, argv: Optional[list[str]]
) -> set[str]:
    """Return the set of parser action dests explicitly provided in ``argv``."""
    raw = list(sys.argv[1:]) if argv is None else list(argv)
    sentinel = object()
    saved = [(action, action.default) for action in parser._actions]
    try:
        for action, _ in saved:
            if action.dest != "help":
                action.default = sentinel
        ns, _ = parser.parse_known_args(raw)
        return {k for k, v in vars(ns).items() if v is not sentinel}
    finally:
        for action, orig in saved:
            action.default = orig


def extra_args_to_cli(plan: dict[str, Any], *, phase: Optional[str] = None) -> list[str]:
    """Convert only the ``extra_args`` (top-level + optional phase override) to CLI flags.

    Unlike :func:`plan_to_cli_args`, this does NOT include the top-level scalar
    fields (data_path, backup urls, etc.) — use it when the caller already sets
    those explicitly and only wants the free-form extra flags merged in.
    """
    args: list[str] = []
    raw_extra = plan.get("extra_args")
    extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
    if phase:
        raw_po = plan.get("phase_overrides")
        phase_cfg = raw_po.get(phase) if isinstance(raw_po, dict) else None
        if isinstance(phase_cfg, dict):
            phase_extra = phase_cfg.get("extra_args")
            if isinstance(phase_extra, dict):
                extra.update(phase_extra)
    for key, value in extra.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
            else:
                args.append("--no-" + key.replace("_", "-"))
        elif value is not None:
            args += [flag, str(value)]
    return args


def get_plan_value(plan: dict[str, Any], key: str, default: Any = None) -> Any:
    """Read a scalar value from the plan with a fallback default."""
    value = plan.get(key)
    return default if value is None else value


def resolve_candidates(plan: dict[str, Any], default: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve ablation candidate variants from the plan, else the default."""
    cands = plan.get("candidate_variants")
    if isinstance(cands, list) and cands and all(isinstance(c, str) for c in cands):
        return tuple(cands)
    return default


def resolve_stage1_variant(plan: dict[str, Any], default: str) -> str:
    """Resolve the Stage 1 variant from the plan, else the default."""
    v = plan.get("stage1_variant")
    return str(v) if isinstance(v, str) and v else default


def resolve_mode(plan: dict[str, Any], default: str) -> str:
    """Resolve the run mode from the plan, else the default."""
    m = plan.get("mode")
    return str(m) if isinstance(m, str) and m in _VALID_MODES else default


def write_plan(plan: dict[str, Any], path: Optional[Path] = None) -> Path:
    """Write a plan dict to ``kaggle_plan.json`` (used by tests and tooling)."""
    plan_path = Path(path) if path is not None else PLAN_PATH
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan_path
