"""Single-session Kaggle TPU v5e-8 orchestrator: v2b vs v2c ablation -> Stage 1 pretrain.

Phases run sequentially inside one 9-hour Kaggle TPU v5e-8 session:

  Phase A (Ablation):
    Run ``ablation_tokens`` (default 200M) of ``looped_engram_100m_v2b`` and
    ``looped_engram_100m_v2c`` back-to-back on the exact same pretraining shards
    and seed, using a constant/stable WSD LR (``--decay-frac 0.0`` so no tokens
    are wasted decaying before Stage 1 continuation). Both candidates are
    evaluated on the exact same held-out validation split and backed up to
    ``--ablation-backup-url`` (default ``https://cp.hkub.us/le50m/kairo100m_v2_ablation``).

  Phase B (Auto-pick winner):
    Deterministically compare ``v2b`` vs ``v2c``. Any candidate with non-finite
    (NaN/inf) validation loss or non-zero exit code is rejected. Among valid
    candidates, pick strictly lower held-out ``val_loss``; tie-break by higher
    steady-state ``tok_per_s``, then ``looped_engram_100m_v2b``. Write
    ``winner.json`` and upload it to both ``<ablation_backup_url>/winner.json``
    and ``<stage1_backup_url>/winner.json``.

  Phase C (Seamless Stage 1 continuation):
    Immediately resume/continue Stage 1 pretraining from the winning 200M-token
    checkpoint for the remaining wall-clock budget of the session (with safety
    margin controlled by ``--max-wall-minutes 515``), backing up checkpoints
    periodically to ``--stage1-backup-url``.

Idempotent follow-up sessions:
  If a subsequent 9h session runs the same entrypoint and finds ``winner.json``
  plus an existing Stage 1 checkpoint (locally in ``<out_dir>/stage1`` or
  remotely at ``<stage1_backup_url>``), Phases A & B are skipped and Phase C
  resumes directly from the latest Stage 1 checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jax_pretrain import checkpoint as ckpt
from jax_pretrain import plan as plan_mod

DEFAULT_DATA_MANIFEST = "https://cp.hkub.us/le50m/manifest.json"
DEFAULT_ABLATION_BACKUP_URL = "https://cp.hkub.us/le50m/kairo100m_v4_ablation"
DEFAULT_STAGE1_BACKUP_URL = "https://cp.hkub.us/le50m/kairo100m_v4_stage1"

# Default candidates: v4-Flagship. Overridden by kaggle_plan.json when present.
CANDIDATE_VARIANTS = ("looped_engram_100m_v4",)
TIE_BREAK_PREFERRED = "looped_engram_100m_v4"
STAGE1_CKPT_NAMES = ("ckpt_latest_jax.tar", "ckpt_latest_jax.tar.gz", "ckpt_latest_jax.tgz")
_SESSION_START_MONOTONIC: Optional[float] = None


# ---------------------------------------------------------------------------
# Pure helper functions (heavily unit-tested)
# ---------------------------------------------------------------------------


def is_finite_loss(value: Any) -> bool:
    """Return True iff value is a finite real number (not bool, None, NaN, or inf)."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def remaining_wall_minutes(
    t_start: float,
    max_wall_minutes: float,
    now: Optional[float] = None,
) -> float:
    """Minutes remaining before ``max_wall_minutes`` elapses from ``t_start``."""
    if max_wall_minutes <= 0:
        return 0.0
    cur = time.monotonic() if now is None else now
    elapsed_mins = max(0.0, (cur - t_start) / 60.0)
    return max(0.0, float(max_wall_minutes) - elapsed_mins)


def compute_phase_wall_budget(
    remaining_mins: float,
    reserve_mins: float = 0.0,
    min_budget_mins: float = 1.0,
) -> float:
    """Return usable wall-clock minutes for a phase after holding back ``reserve_mins``."""
    avail = max(0.0, float(remaining_mins) - max(0.0, float(reserve_mins)))
    if avail < float(min_budget_mins):
        return 0.0
    return avail


def select_winner(
    candidates: list[dict[str, Any]],
    preferred_tie_break: str = TIE_BREAK_PREFERRED,
    *,
    require_checkpoint_exists: bool = False,
) -> dict[str, Any]:
    """Deterministically choose the winning ablation candidate.

    Each candidate dict should contain:
      - ``variant``: str (e.g. ``looped_engram_100m_v2b``)
      - ``exit_code``: int (0 means success)
      - ``val_loss``: float | None
      - ``tok_per_s``: float | None
      - ``steps``: int
      - ``tokens_seen``: int
      - ``checkpoint_path``: str | None

    Rules:
      1. Reject any candidate with ``exit_code != 0``, missing ``checkpoint_path``
         (or nonexistent checkpoint file when ``require_checkpoint_exists=True``),
         or non-finite ``val_loss`` (None, NaN, +inf, -inf).
      2. Pick strictly lower ``val_loss``.
      3. Tie-break exact equal ``val_loss`` by higher finite ``tok_per_s``.
      4. Final tie-break: ``preferred_tie_break``, then lexicographic variant name
         for full determinism.

    Raises ``RuntimeError`` if no candidate is valid.
    """
    valid: list[dict[str, Any]] = []
    timeout_fallbacks: list[dict[str, Any]] = []
    rejected: list[str] = []
    rejected_no_eval: list[str] = []

    for c in candidates:
        variant = str(c.get("variant", "unknown"))
        rc = int(c.get("exit_code", 1))
        val_loss = c.get("val_loss")
        ckpt_raw = c.get("checkpoint_path")
        has_ckpt = bool(ckpt_raw) and (
            (not require_checkpoint_exists) or Path(str(ckpt_raw)).exists()
        )
        if rc != 0:
            rejected.append(f"{variant} (exit_code={rc})")
            continue
        if not has_ckpt:
            rejected.append(f"{variant} (missing checkpoint_path={ckpt_raw!r})")
            continue
        if is_finite_loss(val_loss):
            valid.append(c)
            continue
        if val_loss is None:
            has_train = is_finite_loss(c.get("train_loss"))
            has_progress = int(c.get("steps", 0)) > 0 or int(c.get("tokens_seen", 0)) > 0
            if has_train or has_progress:
                timeout_fallbacks.append(c)
                rejected_no_eval.append(f"{variant} (non-finite val_loss=None; timed out before eval)")
            else:
                rejected.append(f"{variant} (non-finite val_loss=None)")
            continue
        rejected.append(f"{variant} (non-finite val_loss={val_loss!r})")

    if valid:
        def _sort_key(c: dict[str, Any]) -> tuple[float, float, int, str]:
            vl = float(c["val_loss"])
            tps_raw = c.get("tok_per_s")
            tps = float(tps_raw) if is_finite_loss(tps_raw) else -1.0
            variant = str(c.get("variant", ""))
            pref = 0 if variant == preferred_tie_break else 1
            return (vl, -tps, pref, variant)

        winner = min(valid, key=_sort_key)
        reason = "lowest_val_loss"
        if len(valid) == 1:
            reason = "only_valid_candidate"
        else:
            ordered = sorted(valid, key=_sort_key)
            if float(ordered[0]["val_loss"]) == float(ordered[1]["val_loss"]):
                tps0 = float(ordered[0]["tok_per_s"]) if is_finite_loss(ordered[0].get("tok_per_s")) else -1.0
                tps1 = float(ordered[1]["tok_per_s"]) if is_finite_loss(ordered[1].get("tok_per_s")) else -1.0
                if tps0 != tps1:
                    reason = "tie_break_higher_tok_per_s"
                else:
                    reason = f"tie_break_preferred_{preferred_tie_break}"

        return {
            "chosen_arch": str(winner["variant"]),
            "winner_val_loss": float(winner["val_loss"]),
            "winner_train_loss": (
                float(winner["train_loss"]) if is_finite_loss(winner.get("train_loss")) else None
            ),
            "winner_tok_per_s": (
                float(winner["tok_per_s"]) if is_finite_loss(winner.get("tok_per_s")) else None
            ),
            "winner_steps": int(winner.get("steps", 0)),
            "winner_tokens": int(winner.get("tokens_seen", 0)),
            "winner_checkpoint_path": winner.get("checkpoint_path"),
            "selection_reason": reason,
            "rejected": rejected + rejected_no_eval,
            "candidates": candidates,
        }

    if timeout_fallbacks:
        # No candidate reached validation eval before hitting wall timeout,
        # but at least one exited cleanly (rc=0) with progress/checkpoint.
        def _timeout_sort_key(c: dict[str, Any]) -> tuple[int, float, int, float, int, str]:
            tl = c.get("train_loss")
            has_tl = 0 if is_finite_loss(tl) else 1
            tl_val = float(tl) if is_finite_loss(tl) else float("inf")
            steps = int(c.get("steps", 0))
            tps_raw = c.get("tok_per_s")
            tps = float(tps_raw) if is_finite_loss(tps_raw) else -1.0
            variant = str(c.get("variant", ""))
            pref = 0 if variant == preferred_tie_break else 1
            return (has_tl, tl_val, -steps, -tps, pref, variant)

        winner = min(timeout_fallbacks, key=_timeout_sort_key)
        w_tl = winner.get("train_loss")
        reason = (
            "timeout_fallback_train_loss"
            if is_finite_loss(w_tl)
            else "timeout_fallback_checkpoint"
        )
        return {
            "chosen_arch": str(winner["variant"]),
            "winner_val_loss": None,
            "winner_train_loss": float(w_tl) if is_finite_loss(w_tl) else None,
            "winner_tok_per_s": (
                float(winner["tok_per_s"]) if is_finite_loss(winner.get("tok_per_s")) else None
            ),
            "winner_steps": int(winner.get("steps", 0)),
            "winner_tokens": int(winner.get("tokens_seen", 0)),
            "winner_checkpoint_path": winner.get("checkpoint_path"),
            "selection_reason": reason,
            "rejected": rejected,
            "candidates": candidates,
        }

    all_rejected = rejected + rejected_no_eval
    detail = ", ".join(all_rejected) if all_rejected else "no candidates provided"
    raise RuntimeError(f"No valid ablation candidates remained: {detail}")


def extract_metrics_summary(out_dir: Path, variant: str, exit_code: int) -> dict[str, Any]:
    """Read ``metrics.jsonl`` from a completed candidate run and summarize key stats."""
    metrics_path = Path(out_dir) / "metrics.jsonl"
    eval_recs: list[dict[str, Any]] = []
    train_recs: list[dict[str, Any]] = []
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "val_loss" in rec:
                eval_recs.append(rec)
            if "loss" in rec:
                train_recs.append(rec)

    last_eval = eval_recs[-1] if eval_recs else None
    val_loss = last_eval.get("val_loss") if last_eval else None
    val_ppl = last_eval.get("val_ppl") if last_eval else None

    finite_train_losses = [
        float(r["loss"]) for r in train_recs if is_finite_loss(r.get("loss"))
    ]
    train_loss = finite_train_losses[-1] if finite_train_losses else None

    half = max(0, len(train_recs) // 2)
    steady = [r.get("tok_per_s") for r in train_recs[half:] if is_finite_loss(r.get("tok_per_s"))]
    tok_per_s = (sum(float(x) for x in steady) / len(steady)) if steady else None

    last_step = 0
    last_tokens = 0
    if last_eval:
        last_step = max(last_step, int(last_eval.get("step", 0)))
        last_tokens = max(last_tokens, int(last_eval.get("tokens_seen", 0)))
    if train_recs:
        last_step = max(last_step, int(train_recs[-1].get("step", 0)))
        last_tokens = max(last_tokens, int(train_recs[-1].get("tokens_seen", 0)))

    ckpt_path = ckpt.find_latest_checkpoint(out_dir)
    return {
        "variant": variant,
        "exit_code": int(exit_code),
        "val_loss": float(val_loss) if is_finite_loss(val_loss) else val_loss,
        "val_ppl": float(val_ppl) if is_finite_loss(val_ppl) else val_ppl,
        "train_loss": train_loss,
        "tok_per_s": tok_per_s,
        "steps": last_step,
        "tokens_seen": last_tokens,
        "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
        "metrics_path": str(metrics_path),
    }


def _partition_by_explicit(
    items: list[tuple[Optional[str | tuple[str, ...]], list[str]]],
    explicit_dests: Optional[set[str]],
) -> tuple[list[str], list[str]]:
    """Split tagged CLI flag items into (non_explicit_argv, explicit_argv)."""
    explicit = set(explicit_dests or ())
    base: list[str] = []
    explicit_out: list[str] = []
    for dest, tokens in items:
        if dest is None:
            is_exp = False
        elif isinstance(dest, tuple):
            is_exp = any(d in explicit for d in dest)
        else:
            is_exp = dest in explicit
        if is_exp:
            explicit_out.extend(tokens)
        else:
            base.extend(tokens)
    return base, explicit_out


def _has_resume_flag(argv: list[str]) -> bool:
    for i, tok in enumerate(argv):
        if tok == "--resume" and i + 1 < len(argv) and argv[i + 1].strip():
            return True
        if tok.startswith("--resume=") and tok.split("=", 1)[1].strip():
            return True
    return False


def _clean_candidate_dir(cand_dir: Path) -> None:
    """Remove stale metrics.jsonl and ckpt_* artifacts before a fresh candidate run."""
    metrics_path = cand_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink(missing_ok=True)
    for p in cand_dir.glob("ckpt_*"):
        try:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_session_start_monotonic(override: Optional[float] = None) -> float:
    if override is not None:
        return float(override)
    if _SESSION_START_MONOTONIC is not None:
        return float(_SESSION_START_MONOTONIC)
    return float(time.monotonic())


def build_ablation_train_args(
    args: argparse.Namespace,
    *,
    variant: str,
    out_dir: Path,
    ablation_steps: int,
    backup_url: str,
    max_wall_mins: float,
    plan_extra_args: Optional[list[str]] = None,
    explicit_dests: Optional[set[str]] = None,
    session_start_monotonic: Optional[float] = None,
) -> list[str]:
    """Construct ``train_tpu.main`` argv for a Phase A ablation candidate.

    Uses constant/stable WSD LR (``--decay-frac 0.0``) so the winning checkpoint
    can continue straight into Stage 1 pretraining with zero wasted decay tokens.
    Precedence is strictly: ``[defaults] + [plan_extra_args] + [explicit CLI flags]``.
    """
    items: list[tuple[Optional[str | tuple[str, ...]], list[str]]] = [
        (None, ["--config-variant", variant]),
        ("out_dir", ["--out-dir", str(out_dir)]),
        ("seed", ["--seed", str(args.seed)]),
        ("batch_size", ["--batch-size", str(args.batch_size)]),
        ("seq_len", ["--seq-len", str(args.seq_len)]),
        ("grad_accum", ["--grad-accum", str(args.grad_accum)]),
        (("ablation_steps", "ablation_tokens"), ["--max-steps", str(ablation_steps)]),
        ("optimizer", ["--optimizer", args.optimizer]),
        ("dtype", ["--dtype", args.dtype]),
        (None, ["--lr-schedule", "wsd"]),
        ("ablation_warmup_frac", ["--warmup-frac", str(args.ablation_warmup_frac)]),
        (None, ["--decay-frac", "0.0"]),
        ("log_every", ["--log-every", str(args.log_every)]),
        (
            ("ablation_steps", "ablation_tokens"),
            ["--eval-every", str(max(1, min(250, int(ablation_steps))))],
        ),
        ("eval_batches", ["--eval-batches", str(args.eval_batches)]),
        ("ablation_ckpt_every", ["--ckpt-every", str(getattr(args, "ablation_ckpt_every", 250))]),
        (None, ["--keep-last", "1"]),
        ("max_wall_minutes", ["--max-wall-mins", f"{max_wall_mins:.2f}"]),
        (
            None,
            [
                "--session-start-monotonic",
                f"{_resolve_session_start_monotonic(session_start_monotonic):.6f}",
            ],
        ),
        (None, ["--allow-tokenizer-build"]),
        ("export_pt", ["--export-pt" if args.export_pt else "--no-export-pt"]),
    ]
    if getattr(args, "ablation_resume", False):
        items.append(("ablation_resume", ["--resume", "auto"]))
    if args.synthetic:
        items.append(("synthetic", ["--synthetic"]))
    else:
        items.append(("data_path", ["--data-path", args.data_path]))
    if args.source_weights:
        items.append(("source_weights", ["--source-weights", args.source_weights]))
    if args.override_config:
        items.append(("override_config", ["--override-config", args.override_config]))
    if args.shard_engram:
        items.append(("shard_engram", ["--shard-engram"]))
    if args.canon_table_path:
        items.append(("canon_table_path", ["--canon-table-path", args.canon_table_path]))
    if backup_url:
        items.append(("ablation_backup_url", ["--backup-url", backup_url.rstrip("/") + "/" + variant]))

    base_argv, explicit_argv = _partition_by_explicit(items, explicit_dests)
    return base_argv + list(plan_extra_args or []) + explicit_argv


def build_stage1_train_args(
    args: argparse.Namespace,
    *,
    variant: str,
    out_dir: Path,
    resume_target: str,
    backup_url: str,
    max_wall_mins: float,
    plan_extra_args: Optional[list[str]] = None,
    explicit_dests: Optional[set[str]] = None,
    session_start_monotonic: Optional[float] = None,
) -> list[str]:
    """Construct ``train_tpu.main`` argv for Phase C Stage 1 continuation.

    Precedence is strictly: ``[defaults] + [plan_extra_args] + [explicit CLI flags]``.
    """
    items: list[tuple[Optional[str | tuple[str, ...]], list[str]]] = [
        (None, ["--config-variant", variant]),
        ("out_dir", ["--out-dir", str(out_dir)]),
        ("seed", ["--seed", str(args.seed)]),
        ("batch_size", ["--batch-size", str(args.batch_size)]),
        ("seq_len", ["--seq-len", str(args.seq_len)]),
        ("grad_accum", ["--grad-accum", str(args.grad_accum)]),
        ("stage1_max_tokens", ["--max-tokens", str(args.stage1_max_tokens)]),
        ("optimizer", ["--optimizer", args.optimizer]),
        ("dtype", ["--dtype", args.dtype]),
        (None, ["--lr-schedule", "wsd"]),
        ("stage1_warmup_frac", ["--warmup-frac", str(args.stage1_warmup_frac)]),
        ("stage1_decay_frac", ["--decay-frac", str(args.stage1_decay_frac)]),
        ("log_every", ["--log-every", str(args.log_every)]),
        ("stage1_eval_every", ["--eval-every", str(args.stage1_eval_every)]),
        ("eval_batches", ["--eval-batches", str(args.eval_batches)]),
        ("stage1_ckpt_every", ["--ckpt-every", str(args.stage1_ckpt_every)]),
        (None, ["--keep-last", "1"]),
        (None, ["--resume", resume_target]),
        ("max_wall_minutes", ["--max-wall-mins", f"{max_wall_mins:.2f}"]),
        (
            None,
            [
                "--session-start-monotonic",
                f"{_resolve_session_start_monotonic(session_start_monotonic):.6f}",
            ],
        ),
        (None, ["--allow-tokenizer-build"]),
        ("export_pt", ["--export-pt" if args.export_pt else "--no-export-pt"]),
    ]
    if args.synthetic:
        items.append(("synthetic", ["--synthetic"]))
    else:
        items.append(("data_path", ["--data-path", args.data_path]))
    if args.source_weights:
        items.append(("source_weights", ["--source-weights", args.source_weights]))
    if args.override_config:
        items.append(("override_config", ["--override-config", args.override_config]))
    if args.shard_engram:
        items.append(("shard_engram", ["--shard-engram"]))
    if args.canon_table_path:
        items.append(("canon_table_path", ["--canon-table-path", args.canon_table_path]))
    if backup_url:
        items.append(("stage1_backup_url", ["--backup-url", backup_url.rstrip("/")]))

    base_argv, explicit_argv = _partition_by_explicit(items, explicit_dests)
    return base_argv + list(plan_extra_args or []) + explicit_argv


# ---------------------------------------------------------------------------
# Remote / local state helpers
# ---------------------------------------------------------------------------


def _fetch_json_url(
    url: str,
    timeout: float = 30.0,
    max_retries: int = 3,
    backoff_s: float = 1.0,
) -> Optional[dict[str, Any]]:
    """Fetch a remote JSON object. Returns None ONLY on HTTP 404.

    Retries transient 5xx/429/network failures and raises ``RemoteCheckpointError``
    on 401/403 auth errors or persistent transport failures so a resumed run never
    silently discards existing Stage 1 state.
    """
    try:
        import requests
    except ImportError:
        return None
    attempts = max(1, int(max_retries))
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            resp = requests.get(
                url,
                headers=ckpt._env_auth_headers(),
                auth=ckpt._env_auth_tuple(),
                timeout=timeout,
            )
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 404:
                return None
            if status in (401, 403):
                raise ckpt.RemoteCheckpointError(
                    ckpt._sanitize_message(f"HTTP {status} auth error fetching {url}"),
                    status_code=status,
                )
            if ckpt._is_transient_http_status(status):
                last_exc = ckpt.RemoteCheckpointError(
                    ckpt._sanitize_message(f"HTTP {status} transient error fetching {url}"),
                    status_code=status,
                )
                if attempt + 1 < attempts:
                    time.sleep(backoff_s * (2**attempt))
                    continue
                raise last_exc
            if status != 200:
                raise ckpt.RemoteCheckpointError(
                    ckpt._sanitize_message(f"Unexpected HTTP {status} fetching {url}"),
                    status_code=status or None,
                )
            data = resp.json()
            return data if isinstance(data, dict) else None
        except ckpt.RemoteCheckpointError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
    assert last_exc is not None
    raise ckpt.RemoteCheckpointError(
        ckpt._sanitize_message(f"Failed fetching {url} after {attempts} attempts: {last_exc}")
    ) from last_exc


def _remote_file_exists(
    url: str,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_s: float = 1.0,
) -> bool:
    """Return True on HTTP 200, False ONLY on HTTP 404; raise on 401/403/5xx."""
    try:
        import requests
    except ImportError:
        return False
    attempts = max(1, int(max_retries))
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            resp = requests.head(
                url,
                headers=ckpt._env_auth_headers(),
                auth=ckpt._env_auth_tuple(),
                timeout=timeout,
                allow_redirects=True,
            )
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 200:
                return True
            if status == 404:
                return False
            if status in (401, 403):
                raise ckpt.RemoteCheckpointError(
                    ckpt._sanitize_message(f"HTTP {status} auth error probing {url}"),
                    status_code=status,
                )
            if ckpt._is_transient_http_status(status):
                last_exc = ckpt.RemoteCheckpointError(
                    ckpt._sanitize_message(f"HTTP {status} transient error probing {url}"),
                    status_code=status,
                )
                if attempt + 1 < attempts:
                    time.sleep(backoff_s * (2**attempt))
                    continue
                raise last_exc
            raise ckpt.RemoteCheckpointError(
                ckpt._sanitize_message(f"Unexpected HTTP {status} probing {url}"),
                status_code=status or None,
            )
        except ckpt.RemoteCheckpointError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_s * (2**attempt))
    assert last_exc is not None
    raise ckpt.RemoteCheckpointError(
        ckpt._sanitize_message(f"Failed probing {url} after {attempts} attempts: {last_exc}")
    ) from last_exc


def _upload_file_safe(local_path: Path, remote_url: str, timeout: float = 1800.0) -> bool:
    try:
        ckpt._http_put_file(local_path, remote_url, timeout=timeout)
        print(f"[ablate] uploaded {local_path.name} -> {remote_url}", flush=True)
        return True
    except Exception as exc:
        msg = ckpt._sanitize_message(str(exc))
        print(f"[ablate] warning: upload failed for {local_path.name} -> {remote_url}: {msg}", flush=True)
        return False


def check_existing_stage1_state(
    stage1_dir: Path,
    stage1_backup_url: str,
    *,
    fetch_json_fn: Callable[[str], Optional[dict[str, Any]]] = _fetch_json_url,
    remote_exists_fn: Callable[[str], bool] = _remote_file_exists,
) -> Optional[dict[str, Any]]:
    """Return ``winner.json`` dict if Stage 1 already has a winner + checkpoint.

    Checks local ``stage1_dir`` first, then ``stage1_backup_url``. Returns None if
    either ``winner.json`` (with a valid ``chosen_arch``) or a Stage 1 checkpoint
    is missing, so Phase A/B will run cleanly.
    """
    local_winner_path = stage1_dir / "winner.json"
    local_ckpt = ckpt.find_latest_checkpoint(stage1_dir)
    if local_winner_path.is_file() and local_ckpt is not None:
        try:
            data = json.loads(local_winner_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("chosen_arch"):
                return {
                    "winner": data,
                    "source": "local",
                    "resume_target": str(local_ckpt),
                }
        except (OSError, json.JSONDecodeError):
            pass

    if stage1_backup_url:
        base = stage1_backup_url.rstrip("/")
        try:
            remote_winner = fetch_json_fn(f"{base}/winner.json")
            if isinstance(remote_winner, dict) and remote_winner.get("chosen_arch"):
                for name in STAGE1_CKPT_NAMES:
                    cand_url = f"{base}/{name}"
                    if remote_exists_fn(cand_url):
                        return {
                            "winner": remote_winner,
                            "source": "remote",
                            "resume_target": cand_url,
                        }
                # Also handle local winner? No, if remote winner exists and local ckpt exists, use local.
                if local_ckpt is not None:
                    return {
                        "winner": remote_winner,
                        "source": "remote_winner_local_ckpt",
                        "resume_target": str(local_ckpt),
                    }
        except ckpt.RemoteCheckpointError as exc:
            # P2-1: transient probe failure (5xx/transport/auth blip) must not
            # kill the lease; fall back to local-only state.
            print(
                f"[ablate] warning: remote Stage 1 probe failed "
                f"({ckpt._sanitize_message(str(exc))}); falling back to local-only state",
                flush=True,
            )
            return None
    return None


def _stage_winning_checkpoint(winner_ckpt_path: Path, stage1_dir: Path) -> Path:
    """Copy or hard-link the winning ablation checkpoint into ``stage1_dir/ckpt_latest_jax.tar``."""
    stage1_dir.mkdir(parents=True, exist_ok=True)
    target = stage1_dir / "ckpt_latest_jax.tar"
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        try:
            os.link(winner_ckpt_path, tmp)
        except OSError:
            shutil.copy2(winner_ckpt_path, tmp)
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _stage_xla_cache(
    candidate_dirs: list[Path], stage1_dir: Path
) -> Optional[Path]:
    """Copy/hard-link the Phase-A ``xla_cache.tar`` into ``stage1_dir`` (D3).

    The first existing ``xla_cache.tar`` (winner candidate first) wins so the
    first Stage 1 lease restores the compiled executables instead of recompiling.
    """
    for cand_dir in candidate_dirs:
        src = Path(cand_dir) / "xla_cache.tar"
        if not src.is_file():
            continue
        stage1_dir.mkdir(parents=True, exist_ok=True)
        target = stage1_dir / "xla_cache.tar"
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copy2(src, tmp)
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return target
    return None


# ---------------------------------------------------------------------------
# CLI & main orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Single-session Kaggle TPU v5e-8 orchestrator: "
            "200M v2b vs v2c ablation -> auto-pick winner -> Stage 1 pretrain."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--out-dir",
        default=(
            "/kaggle/working/kairo100m_v2"
            if Path("/kaggle/working").is_dir()
            else "runs/kairo100m_v2"
        ),
    )
    p.add_argument("--data-path", default=os.environ.get("JAX_PRETRAIN_DATA_PATH", DEFAULT_DATA_MANIFEST))
    p.add_argument("--source-weights", default="")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--override-config", default="")
    p.add_argument("--canon-table-path", default="")
    p.add_argument("--seed", type=int, default=42)
    # Batching / compute
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--shard-engram", action="store_true")
    p.add_argument("--export-pt", action=argparse.BooleanOptionalAction, default=True)
    # Phase A: Ablation
    p.add_argument("--ablation-tokens", type=int, default=200_000_000)
    p.add_argument("--ablation-steps", type=int, default=0, help="Override ablation step count if > 0")
    p.add_argument("--ablation-warmup-frac", type=float, default=0.05)
    p.add_argument("--ablation-ckpt-every", type=int, default=250)
    p.add_argument("--ablation-resume", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ablation-backup-url", default=DEFAULT_ABLATION_BACKUP_URL)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=25)
    # Phase C: Stage 1 continuation
    p.add_argument("--stage1-max-tokens", type=int, default=20_000_000_000)
    p.add_argument("--stage1-warmup-frac", type=float, default=0.01)
    p.add_argument("--stage1-decay-frac", type=float, default=0.15)
    p.add_argument("--stage1-eval-every", type=int, default=250)
    p.add_argument("--stage1-ckpt-every", type=int, default=250)
    p.add_argument("--stage1-backup-url", default=DEFAULT_STAGE1_BACKUP_URL)
    # Wall-clock safety (Kaggle TPU v5e-8 hard limit is 540 min / 9h)
    p.add_argument(
        "--max-wall-minutes",
        type=float,
        default=515.0,
        help="Total session wall-clock budget in minutes (~25 min safety margin before 9h kill)",
    )
    p.add_argument(
        "--min-stage1-minutes",
        type=float,
        default=30.0,
        help="Skip launching Phase C if fewer than this many minutes remain",
    )
    p.add_argument(
        "--ablation-safety-minutes",
        type=float,
        default=10.0,
        help="Extra headroom reserved inside Phase A so final uploads finish safely",
    )
    p.add_argument(
        "--skip-existing-cleanup",
        action="store_true",
        help="Keep losing ablation checkpoint directory on disk after Phase B",
    )
    return p


def run_ablate_and_pretrain(
    argv: Optional[list[str]] = None,
    *,
    train_fn: Optional[Callable[[list[str]], int]] = None,
    upload_fn: Callable[[Path, str], bool] = _upload_file_safe,
    check_existing_fn: Callable[..., Optional[dict[str, Any]]] = check_existing_stage1_state,
    t_start: Optional[float] = None,
    plan: Optional[dict[str, Any]] = None,
) -> int:
    """Run Phases A -> B -> C (or resume Phase C directly if already completed).

    ``plan`` overrides the on-disk kaggle_plan.json (used by tests to inject an
    explicit plan without touching the repo file). When None, the plan is loaded
    from ``jax_pretrain/kaggle_plan.json``.
    """
    if t_start is not None:
        session_start = float(t_start)
    elif _SESSION_START_MONOTONIC is not None:
        session_start = float(_SESSION_START_MONOTONIC)
    else:
        session_start = time.monotonic()

    # Resolve the plan first so its scalar fields (backup URLs, token targets,
    # wall budget) can be applied as overridable defaults: plan args are
    # prepended to argv, and explicit CLI args (parsed later) win via argparse
    # last-occurrence-wins.
    if plan is None:
        plan = plan_mod.load_plan()
    plan_scalar_args = plan_mod.scalar_args_to_cli(
        plan, fields=plan_mod.PLAN_ORCHESTRATOR_FIELDS
    )
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    effective_argv = list(plan_scalar_args) + raw_argv
    parser = build_parser()
    args = parser.parse_args(effective_argv)
    explicit_dests = plan_mod.extract_explicit_dests(parser, raw_argv)

    if train_fn is None:
        from jax_pretrain import train_tpu

        train_fn = train_tpu.main

    out_dir = Path(args.out_dir)
    ablation_dir = out_dir / "ablation"
    stage1_dir = out_dir / "stage1"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir.mkdir(parents=True, exist_ok=True)

    # Candidate variants, tie-break, and per-phase extra args come from the
    # already-loaded plan (see top of function).
    candidate_variants = plan_mod.resolve_candidates(plan, CANDIDATE_VARIANTS)
    tie_break = str(plan.get("tie_break_preferred") or TIE_BREAK_PREFERRED)
    plan_ablation_extra = plan_mod.extra_args_to_cli(plan, phase="ablation")
    plan_stage1_extra = plan_mod.extra_args_to_cli(plan, phase="stage1")
    if plan:
        print(
            f"[ablate] plan loaded: candidates={candidate_variants} tie_break={tie_break}",
            flush=True,
        )

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    if args.ablation_steps > 0:
        ablation_steps = int(args.ablation_steps)
    else:
        ablation_steps = max(1, math.ceil(args.ablation_tokens / tokens_per_step))

    print(
        f"[ablate] session start: max_wall_minutes={args.max_wall_minutes} "
        f"ablation_steps={ablation_steps} (~{ablation_steps * tokens_per_step:,} tok/candidate) "
        f"data={'synthetic' if args.synthetic else args.data_path}",
        flush=True,
    )

    # --- Idempotent check: skip Phases A & B if Stage 1 already started ---
    try:
        existing = check_existing_fn(stage1_dir, args.stage1_backup_url)
    except ckpt.RemoteCheckpointError as exc:
        print(
            f"[ablate] warning: existing-stage check failed "
            f"({ckpt._sanitize_message(str(exc))}); falling back to local-only state",
            flush=True,
        )
        existing = None
    if existing is not None:
        winner = existing["winner"]
        chosen_arch = str(winner["chosen_arch"])
        resume_target = str(existing["resume_target"])
        print(
            f"[ablate] found existing winner.json ({chosen_arch}) + Stage 1 checkpoint "
            f"({existing['source']}: {resume_target}); skipping Phases A & B.",
            flush=True,
        )
        local_winner_path = stage1_dir / "winner.json"
        if not local_winner_path.is_file():
            local_winner_path.write_text(json.dumps(winner, indent=2) + "\n", encoding="utf-8")

        rem_mins = remaining_wall_minutes(session_start, args.max_wall_minutes)
        if rem_mins < args.min_stage1_minutes:
            print(
                f"[ablate] only {rem_mins:.1f}m remaining (< {args.min_stage1_minutes}m); "
                "exiting cleanly without starting Phase C.",
                flush=True,
            )
            return 0
        s1_argv = build_stage1_train_args(
            args,
            variant=chosen_arch,
            out_dir=stage1_dir,
            resume_target="auto" if args.stage1_backup_url else resume_target,
            backup_url=args.stage1_backup_url,
            max_wall_mins=rem_mins,
            plan_extra_args=plan_stage1_extra,
            explicit_dests=explicit_dests,
            session_start_monotonic=session_start,
        )
        print(
            f"[ablate] Phase C resume: arch={chosen_arch} remaining={rem_mins:.1f}m",
            flush=True,
        )
        return int(train_fn(s1_argv))

    # --- Single-candidate direct pretrain mode (D1): no wasted ablation ---
    plan_mode = plan_mod.resolve_mode(plan, "ablate-and-pretrain")
    if plan_mode == "pretrain":
        variant = plan_mod.resolve_stage1_variant(
            plan,
            candidate_variants[0] if candidate_variants else CANDIDATE_VARIANTS[0],
        )
        rem_mins = remaining_wall_minutes(session_start, args.max_wall_minutes)
        if args.max_wall_minutes > 0 and rem_mins <= 0:
            print(
                "[ablate] mode=pretrain: no wall-clock budget remaining; exiting cleanly.",
                flush=True,
            )
            return 0
        s1_argv = build_stage1_train_args(
            args,
            variant=variant,
            out_dir=stage1_dir,
            resume_target="auto",
            backup_url=args.stage1_backup_url,
            max_wall_mins=rem_mins if args.max_wall_minutes > 0 else 0.0,
            plan_extra_args=plan_stage1_extra,
            explicit_dests=explicit_dests,
            session_start_monotonic=session_start,
        )
        print(
            f"[ablate] mode=pretrain: skipping Phase A ablation; direct Stage 1 "
            f"pretrain arch={variant} remaining={rem_mins:.1f}m",
            flush=True,
        )
        return int(train_fn(s1_argv))

    # --- Phase A: Ablation (candidates back-to-back) ---
    candidates: list[dict[str, Any]] = []
    for variant in candidate_variants:
        rem_mins = remaining_wall_minutes(session_start, args.max_wall_minutes)
        phase_budget = compute_phase_wall_budget(
            rem_mins, reserve_mins=args.ablation_safety_minutes, min_budget_mins=1.0
        )
        if phase_budget <= 0:
            print(
                f"[ablate] Phase A: insufficient wall budget ({rem_mins:.1f}m) for {variant}; stopping.",
                flush=True,
            )
            candidates.append(
                {
                    "variant": variant,
                    "exit_code": 124,
                    "val_loss": None,
                    "val_ppl": None,
                    "tok_per_s": None,
                    "steps": 0,
                    "tokens_seen": 0,
                    "checkpoint_path": None,
                }
            )
            continue

        cand_dir = ablation_dir / variant
        cand_dir.mkdir(parents=True, exist_ok=True)
        done_marker = cand_dir / "ablation_done.json"
        reused_summary: Optional[dict[str, Any]] = None
        if done_marker.is_file():
            try:
                marker_data = json.loads(done_marker.read_text(encoding="utf-8"))
                saved_summary = marker_data.get("summary") if isinstance(marker_data, dict) else None
                saved_ckpt = (
                    saved_summary.get("checkpoint_path")
                    if isinstance(saved_summary, dict)
                    else None
                )
                if (
                    isinstance(marker_data, dict)
                    and marker_data.get("variant") == variant
                    and int(marker_data.get("target_steps", -1)) == ablation_steps
                    and isinstance(saved_summary, dict)
                    and int(saved_summary.get("exit_code", 1)) == 0
                    and is_finite_loss(saved_summary.get("val_loss"))
                    and saved_ckpt
                    and Path(str(saved_ckpt)).exists()
                ):
                    reused_summary = saved_summary
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                reused_summary = None

        if reused_summary is not None:
            print(
                f"[ablate] Phase A skip: {variant} already completed "
                f"(val_loss={reused_summary['val_loss']}, ckpt={reused_summary['checkpoint_path']})",
                flush=True,
            )
            candidates.append(reused_summary)
            continue

        cand_argv = build_ablation_train_args(
            args,
            variant=variant,
            out_dir=cand_dir,
            ablation_steps=ablation_steps,
            backup_url=args.ablation_backup_url,
            max_wall_mins=phase_budget,
            plan_extra_args=plan_ablation_extra,
            explicit_dests=explicit_dests,
            session_start_monotonic=session_start,
        )
        if not _has_resume_flag(cand_argv):
            _clean_candidate_dir(cand_dir)
            done_marker.unlink(missing_ok=True)
        print(
            f"[ablate] Phase A start: {variant} steps={ablation_steps} "
            f"wall_budget={phase_budget:.1f}m",
            flush=True,
        )
        try:
            rc = int(train_fn(cand_argv))
        except Exception as exc:
            print(
                f"[ablate] Phase A ERROR: candidate {variant} raised {type(exc).__name__}: {exc}; "
                "marking candidate failed and continuing.",
                flush=True,
            )
            rc = 1
        summary = extract_metrics_summary(cand_dir, variant, rc)
        print(
            f"[ablate] Phase A done: {variant} rc={rc} val_loss={summary['val_loss']} "
            f"train_loss={summary['train_loss']} tok/s={summary['tok_per_s']} "
            f"tokens={summary['tokens_seen']:,}",
            flush=True,
        )
        candidates.append(summary)

        if (
            rc == 0
            and is_finite_loss(summary.get("val_loss"))
            and summary.get("checkpoint_path")
            and Path(str(summary["checkpoint_path"])).exists()
        ):
            ckpt._atomic_write_bytes(
                done_marker,
                (
                    json.dumps(
                        {
                            "variant": variant,
                            "target_steps": ablation_steps,
                            "summary": summary,
                        },
                        indent=2,
                    )
                    + "\n"
                ).encode("utf-8"),
            )

        # Back up candidate metrics.jsonl promptly
        metrics_path = cand_dir / "metrics.jsonl"
        if args.ablation_backup_url and metrics_path.is_file():
            upload_fn(
                metrics_path,
                f"{args.ablation_backup_url.rstrip('/')}/{variant}/metrics.jsonl",
            )

    # --- Phase B: Auto-pick winner ---
    winner = select_winner(
        candidates,
        preferred_tie_break=tie_break,
        require_checkpoint_exists=True,
    )
    chosen_arch = winner["chosen_arch"]
    vl_str = (
        f"{winner['winner_val_loss']:.6f}"
        if is_finite_loss(winner.get("winner_val_loss"))
        else "None"
    )
    print(
        f"[ablate] Phase B winner: {chosen_arch} "
        f"(val_loss={vl_str}, "
        f"train_loss={winner.get('winner_train_loss')}, "
        f"tok/s={winner['winner_tok_per_s']}, "
        f"reason={winner['selection_reason']}, rejected={winner['rejected']})",
        flush=True,
    )

    # Stage winning checkpoint into stage1_dir AND upload it to stage1_backup_url
    # BEFORE writing or uploading winner.json so a follow-up session never sees
    # a remote winner.json without its matching ckpt_latest_jax.tar.
    winner_ckpt_str = winner.get("winner_checkpoint_path")
    if not winner_ckpt_str or not Path(winner_ckpt_str).exists():
        raise RuntimeError(
            f"Winning candidate {chosen_arch} has no checkpoint at {winner_ckpt_str!r}"
        )
    staged_ckpt = _stage_winning_checkpoint(Path(winner_ckpt_str), stage1_dir)
    print(f"[ablate] staged winning checkpoint -> {staged_ckpt}", flush=True)
    cache_search_dirs = [ablation_dir / chosen_arch] + [
        ablation_dir / v for v in candidate_variants if v != chosen_arch
    ]
    staged_cache = _stage_xla_cache(cache_search_dirs, stage1_dir)
    if staged_cache is not None:
        print(
            f"[ablate] staged Phase-A xla_cache.tar -> {staged_cache}",
            flush=True,
        )

    stage1_ckpt_uploaded = True
    if args.stage1_backup_url:
        stage1_ckpt_uploaded = bool(
            upload_fn(
                staged_ckpt,
                f"{args.stage1_backup_url.rstrip('/')}/ckpt_latest_jax.tar",
            )
        )
        if not stage1_ckpt_uploaded:
            print(
                "[ablate] warning: failed to upload staged ckpt_latest_jax.tar to "
                "stage1_backup_url; skipping remote stage1 winner.json upload so "
                "future sessions do not see an orphaned winner.json",
                flush=True,
            )

    # P2-4: free the original winner ablation checkpoint tar once the staged
    # copy exists (and was uploaded when a backup URL is configured).
    winner_ckpt_path = Path(winner_ckpt_str)
    if (not args.stage1_backup_url or stage1_ckpt_uploaded) and winner_ckpt_path.is_file():
        try:
            if winner_ckpt_path.resolve() != staged_ckpt.resolve():
                # Keep ablation_done.json resumable after freeing the original
                # tar: point its summary at the staged (hard-linked) checkpoint.
                marker_path = ablation_dir / chosen_arch / "ablation_done.json"
                if marker_path.is_file():
                    try:
                        marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
                        if (
                            isinstance(marker_data, dict)
                            and isinstance(marker_data.get("summary"), dict)
                        ):
                            marker_data["summary"]["checkpoint_path"] = str(staged_ckpt)
                            ckpt._atomic_write_bytes(
                                marker_path,
                                (json.dumps(marker_data, indent=2) + "\n").encode("utf-8"),
                            )
                    except (OSError, json.JSONDecodeError, TypeError):
                        pass
                winner_ckpt_path.unlink(missing_ok=True)
                print(
                    f"[ablate] removed winner ablation checkpoint tar {winner_ckpt_path}",
                    flush=True,
                )
        except OSError as exc:
            print(
                f"[ablate] warning: failed to remove winner checkpoint tar "
                f"{winner_ckpt_path}: {exc}",
                flush=True,
            )

    ablation_winner_path = ablation_dir / "winner.json"
    stage1_winner_path = stage1_dir / "winner.json"
    winner_bytes = (json.dumps(winner, indent=2) + "\n").encode("utf-8")
    ckpt._atomic_write_bytes(ablation_winner_path, winner_bytes)
    ckpt._atomic_write_bytes(stage1_winner_path, winner_bytes)

    if args.ablation_backup_url:
        upload_fn(
            ablation_winner_path,
            f"{args.ablation_backup_url.rstrip('/')}/winner.json",
        )
    if args.stage1_backup_url and stage1_ckpt_uploaded:
        upload_fn(
            stage1_winner_path,
            f"{args.stage1_backup_url.rstrip('/')}/winner.json",
        )

    # Free disk from losing ablation checkpoint (keeps metrics.jsonl).
    if not args.skip_existing_cleanup:
        for variant in candidate_variants:
            if variant == chosen_arch:
                continue
            loser_dir = ablation_dir / variant
            for p in loser_dir.glob("ckpt_*"):
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

    # --- Phase C: Seamless Stage 1 continuation ---
    rem_mins = remaining_wall_minutes(session_start, args.max_wall_minutes)
    if rem_mins < args.min_stage1_minutes:
        print(
            f"[ablate] Phase C skipped: only {rem_mins:.1f}m remaining "
            f"(< {args.min_stage1_minutes}m). Winner checkpoint is staged and uploaded.",
            flush=True,
        )
        return 0

    s1_argv = build_stage1_train_args(
        args,
        variant=chosen_arch,
        out_dir=stage1_dir,
        resume_target=str(staged_ckpt),
        backup_url=args.stage1_backup_url,
        max_wall_mins=rem_mins,
        plan_extra_args=plan_stage1_extra,
        explicit_dests=explicit_dests,
        session_start_monotonic=session_start,
    )
    print(
        f"[ablate] Phase C start: arch={chosen_arch} resuming={staged_ckpt} "
        f"remaining={rem_mins:.1f}m -> backup={args.stage1_backup_url}",
        flush=True,
    )
    return int(train_fn(s1_argv))


def main(argv: Optional[list[str]] = None) -> int:
    return run_ablate_and_pretrain(argv)


if __name__ == "__main__":
    sys.exit(main())
