"""Thin Kaggle notebook entrypoint for Stage 1 pretraining on TPU v5e-8.

Usage from the repo root on Kaggle::

    !python -m jax_pretrain.kaggle_runner --data-path <manifest-or-shard-url>

or from a notebook cell::

    from jax_pretrain.kaggle_runner import run_kaggle_session
    run_kaggle_session(["--smoke-test"])            # 100-step TPU benchmark
    run_kaggle_session(["--data-path", "...", "--grad-accum", "4"])  # real run

Responsibilities:
  - load cp.hkub.us / HF credentials from ``kaggle_secrets.UserSecretsClient()``
    into env vars (``CP_HKUB_TOKEN``, ``CP_HKUB_AUTH``, ``CP_HKUB_USER``,
    ``CP_HKUB_PASS``, ``HF_TOKEN``) — secret VALUES are never printed;
  - install lightweight missing dependencies (``optax``, ``zstandard``,
    ``safetensors``, ``requests``; plus a CPU ``torch`` wheel only when ``.pt``
    export is requested and torch is missing) WITHOUT touching Kaggle's
    preinstalled TPU ``jax``/``jaxlib``;
  - print TPU diagnostics (device count, backend, device kinds, free disk);
  - ``--smoke-test``: fast synthetic benchmark verifying device count, zero NaNs,
    peak HBM, steady-state tok/s & MFU, and an optional ``--backup-url`` upload ->
    ``--resume`` round-trip;
  - otherwise invoke ``train_tpu.main(...)`` with Stage 1 ``looped_engram_100m_v2b``
    Kaggle defaults, forwarding any extra CLI flags.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SECRET_ENV_VARS = ("CP_HKUB_TOKEN", "CP_HKUB_AUTH", "CP_HKUB_USER", "CP_HKUB_PASS", "HF_TOKEN")

CP_DEFAULT_USER = "kubus"
CP_PASS_CANDIDATES = (
    Path("/kaggle/input/le50m-cp-cred/cp_pass"),
    Path("/kaggle/input/datasets/xiboon/le50m-cp-cred/cp_pass"),
)

# From docs/JAX_TPU_PORT_HANDOFF.md (checkpoint upload target for Stage 1).
DEFAULT_BACKUP_URL = "https://cp.hkub.us/le50m/kairo100m_v4_stage1"

# Default Stage 1 variant: v4-Flagship (Quad-RBF head + Engram v4 + Conformal-G2
# + PowLU/OLT/DeltaLoop). Overridden by kaggle_plan.json when present.
DEFAULT_STAGE1_VARIANT = "looped_engram_100m_v4"

# Small looped_engram_100m_v2b-derived config for the smoke benchmark. Engram prime
# sums (390 + 890 = 1280 rows) are divisible by 8 so --shard-engram engages on
# TPU v5e-8, while vocab+1 = 513 rows keeps table_1gram replicated.
SMOKE_OVERRIDE_CONFIG = (
    "dim=192,n_heads=4,n_kv_heads=2,d_ff=432,d_emb=32,"
    "n_prelude_layers=1,n_core_layers=2,n_coda_layers=1,"
    "default_num_loops=2,max_loops=4,vocab_size=512,max_seq_len=256,"
    "eot_token_id=511,nope_layer_indices=(),engram_core_layer_idx=1,"
    "engram_2gram_primes=(89,97,101,103),engram_3gram_primes=(211,223,227,229),"
    "engram_dropout=0.1"
)

# Stage 1 Kaggle defaults forwarded to train_tpu (extra CLI flags override these
# because argparse takes the last occurrence of a flag). The active variant and
# extra flags come from kaggle_plan.json when present (git-driven plan).
STAGE1_DEFAULT_ARGS = [
    "--config-variant", DEFAULT_STAGE1_VARIANT,
    "--batch-size", "8",
    "--seq-len", "2048",
    "--grad-accum", "8",
    "--optimizer", "muon",
    "--dtype", "bf16",
    "--lr-schedule", "wsd",
    "--warmup-frac", "0.05",
    "--decay-frac", "0.15",
    "--eval-every", "250",
    "--ckpt-every", "250",
    "--log-every", "10",
    "--resume", "auto",
    "--keep-last", "1",
    "--engram-lazy-lion",
    "--allow-tokenizer-build",
]


# ---------------------------------------------------------------------------
# Secrets / dependencies / diagnostics
# ---------------------------------------------------------------------------


def load_copyparty_dataset_creds() -> list[str]:
    """Load copyparty basic-auth password from mounted Kaggle dataset ``le50m-cp-cred``.

    Sets ``CP_HKUB_USER`` and ``CP_HKUB_PASS`` in env without ever printing values.
    Ensures ``CP_HKUB_USER`` defaults to ``CP_DEFAULT_USER`` whenever ``CP_HKUB_PASS``
    is already populated (e.g. via Kaggle Secrets).
    Returns the env var names populated.
    """
    loaded: list[str] = []
    existing_pass = (os.environ.get("CP_HKUB_PASS") or "").strip()
    if existing_pass:
        if os.environ.get("CP_HKUB_PASS") != existing_pass:
            os.environ["CP_HKUB_PASS"] = existing_pass
        if not (os.environ.get("CP_HKUB_USER") or "").strip():
            os.environ["CP_HKUB_USER"] = CP_DEFAULT_USER
            loaded.append("CP_HKUB_USER")
        return loaded
    pass_path: Optional[Path] = None
    for cand in CP_PASS_CANDIDATES:
        if cand.is_file():
            pass_path = cand
            break
    if pass_path is None:
        ki = Path("/kaggle/input")
        if ki.is_dir():
            for p in ki.rglob("cp_pass"):
                if p.is_file():
                    pass_path = p
                    break
    if pass_path is None:
        return []
    try:
        pw = pass_path.read_text(encoding="utf-8").strip()
    except OSError:
        return []
    if not pw:
        return []
    if not (os.environ.get("CP_HKUB_USER") or "").strip():
        os.environ["CP_HKUB_USER"] = CP_DEFAULT_USER
        loaded.append("CP_HKUB_USER")
    os.environ["CP_HKUB_PASS"] = pw
    loaded.append("CP_HKUB_PASS")
    return loaded


def load_kaggle_secrets() -> list[str]:
    """Load Kaggle Secrets (and mounted cp_pass dataset) into env vars.

    Returns the NAMES loaded (never values).
    """
    loaded: list[str] = []
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        loaded.extend(load_copyparty_dataset_creds())
        return loaded
    try:
        client = UserSecretsClient()
    except Exception:
        loaded.extend(load_copyparty_dataset_creds())
        return loaded
    for name in SECRET_ENV_VARS:
        if (os.environ.get(name) or "").strip():
            continue
        try:
            value = client.get_secret(name)
        except Exception:
            continue
        cleaned = str(value).strip() if value is not None else ""
        if cleaned:
            os.environ[name] = cleaned
            loaded.append(name)
    loaded.extend(load_copyparty_dataset_creds())
    return loaded


def _pip_install(packages: list[str], extra_args: Optional[list[str]] = None) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", *packages]
    if extra_args:
        cmd += extra_args
    try:
        subprocess.run(cmd, check=True, timeout=600)
        return True
    except Exception as exc:
        print(f"[kaggle] warning: pip install failed for {packages}: {exc}", flush=True)
        return False


def ensure_dependencies(export_pt: bool) -> list[str]:
    """Install lightweight missing deps; never touches jax/jaxlib. Returns installed names.

    Deliberately does NOT import or install ``transformers``/``torch`` here:
    on Kaggle TPU VMs, importing torch/torch_xla inside the JAX process conflicts
    with JAX over TPU host resources and caused a silent SIGKILL. The canon table
    is built torch-free (``.npy`` cache) and any ``.pt`` export runs in an isolated
    subprocess (``python -m jax_pretrain.checkpoint --export-pt-from ...``) that
    installs its own torch if needed.
    """
    installed: list[str] = []
    for module, package in (
        ("optax", "optax"),
        ("zstandard", "zstandard"),
        ("safetensors", "safetensors"),
        ("requests", "requests"),
    ):
        try:
            __import__(module)
        except ImportError:
            if _pip_install([package]):
                installed.append(package)
    return installed


def print_tpu_diagnostics() -> None:
    import jax

    kinds = sorted({str(getattr(d, "device_kind", type(d).__name__)) for d in jax.devices()})
    print(
        f"[kaggle] jax={jax.__version__} backend={jax.default_backend()} "
        f"device_count={jax.device_count()} kinds={kinds}",
        flush=True,
    )
    for path in ("/kaggle/working", "/tmp"):
        try:
            usage = shutil.disk_usage(path)
            print(
                f"[kaggle] disk {path}: free={usage.free / 2**30:.1f} GiB "
                f"of {usage.total / 2**30:.1f} GiB",
                flush=True,
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


def _read_metrics(out_dir: Path) -> list[dict]:
    path = out_dir / "metrics.jsonl"
    records = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def run_smoke_test(
    args: argparse.Namespace,
    *,
    backup_url_explicit: Optional[bool] = None,
) -> int:
    """Fast synthetic benchmark + optional backup-url upload -> resume round-trip.

    Never uploads to the default production ``DEFAULT_BACKUP_URL`` unless the caller
    explicitly passed ``--backup-url`` on the CLI.
    """
    import jax

    from jax_pretrain import train_tpu

    n_dev = jax.device_count()
    backend = jax.default_backend()
    print(f"[smoke] backend={backend} device_count={n_dev} (expect 8 on TPU v5e-8)", flush=True)

    raw_backup_url = str(getattr(args, "backup_url", "") or "").strip()
    if backup_url_explicit is False:
        smoke_backup_url = ""
    elif backup_url_explicit is True:
        smoke_backup_url = raw_backup_url
    else:
        # Direct callers without explicit flag: refuse the production default URL.
        smoke_backup_url = "" if raw_backup_url == DEFAULT_BACKUP_URL else raw_backup_url

    if not smoke_backup_url and raw_backup_url:
        print(
            "[smoke] ignoring default backup-url in --smoke-test mode "
            "(pass --backup-url explicitly to test remote upload round-trip)",
            flush=True,
        )

    if Path("/kaggle/working").is_dir():
        base_dir = Path("/kaggle/working/jax_smoke")
    else:
        base_dir = Path("runs/jax_smoke")
    out_dir = base_dir / "train"
    rt_dir = base_dir / "resume_roundtrip"
    for d in (out_dir, rt_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    smoke_grad_accum = 2
    smoke_argv = [
        "--synthetic",
        "--config-variant", "looped_engram_100m_v2b",
        "--override-config", SMOKE_OVERRIDE_CONFIG,
        "--seq-len", str(args.smoke_seq_len),
        "--batch-size", str(args.smoke_batch_size),
        "--grad-accum", str(smoke_grad_accum),
        "--max-steps", str(args.smoke_steps),
        "--out-dir", str(out_dir),
        "--log-every", "10",
        "--eval-every", "0",
        "--ckpt-every", "0",
        "--max-wall-mins", "0",
        "--warmup-frac", "0.1",
        "--decay-frac", "0.2",
    ]
    if args.shard_engram:
        smoke_argv.append("--shard-engram")
    if smoke_backup_url:
        smoke_argv += ["--backup-url", smoke_backup_url]
    smoke_argv += ["--export-pt" if args.export_pt else "--no-export-pt"]

    print(f"[smoke] running {args.smoke_steps} synthetic steps -> {out_dir}", flush=True)
    rc = train_tpu.main(smoke_argv)

    records = [r for r in _read_metrics(out_dir) if "loss" in r]
    zero_nan = bool(records) and all(
        math.isfinite(r.get("loss", float("nan")))
        and math.isfinite(r.get("final_loss", float("nan")))
        and math.isfinite(r.get("grad_norm", float("nan")))
        for r in records
    )
    half = max(1, len(records) // 2)
    steady = records[half:]
    tok_s = sum(r.get("tok_per_s", 0.0) for r in steady) / max(1, len(steady))
    mfu_vals = [r["mfu"] for r in steady if r.get("mfu") is not None]
    mfu = sum(mfu_vals) / len(mfu_vals) if mfu_vals else None
    hbm_vals = [r["hbm_used_mb"] for r in records if r.get("hbm_used_mb") is not None]
    peak_hbm_mb = max(hbm_vals) if hbm_vals else None

    print(
        f"[smoke] steps_logged={len(records)} zero_nan={zero_nan} "
        f"steady_tok/s={tok_s:,.0f} mfu={mfu if mfu is None else round(mfu, 4)} "
        f"peak_hbm_mb={peak_hbm_mb}",
        flush=True,
    )

    ok = rc == 0 and zero_nan and len(records) > 0
    if backend == "tpu":
        if n_dev != 8:
            print(f"[smoke] FAIL: expected 8 TPU devices, got {n_dev}", flush=True)
            ok = False
        if peak_hbm_mb is not None and peak_hbm_mb > 14.5 * 1024:
            print(
                f"[smoke] FAIL: peak HBM {peak_hbm_mb:.0f} MB exceeds 14.5 GiB/chip",
                flush=True,
            )
            ok = False

    # Optional upload -> resume round-trip into a FRESH dir (forces download).
    if ok and smoke_backup_url:
        print("[smoke] testing backup-url upload -> --resume auto round-trip", flush=True)
        rt_argv = list(smoke_argv)
        rt_argv[rt_argv.index("--max-steps") + 1] = str(args.smoke_steps + 2)
        rt_argv[rt_argv.index("--out-dir") + 1] = str(rt_dir)
        rt_argv += ["--resume", "auto"]
        rc2 = train_tpu.main(rt_argv)
        rt_records = [r for r in _read_metrics(rt_dir) if "loss" in r]
        first_step = rt_records[0]["step"] if rt_records else None
        rt_zero_nan = bool(rt_records) and all(
            math.isfinite(r.get("loss", float("nan")))
            and math.isfinite(r.get("final_loss", float("nan")))
            and math.isfinite(r.get("grad_norm", float("nan")))
            for r in rt_records
        )
        last_train_rec = records[-1] if records else {}
        first_rt_rec = rt_records[0] if rt_records else {}
        last_train_loss = last_train_rec.get("loss")
        first_rt_loss = first_rt_rec.get("loss")
        expected_rt_tokens = (
            int(last_train_rec["tokens_seen"])
            + args.smoke_batch_size * args.smoke_seq_len * smoke_grad_accum
            if "tokens_seen" in last_train_rec
            else None
        )
        tokens_continuous = (
            expected_rt_tokens is not None
            and first_rt_rec.get("tokens_seen") == expected_rt_tokens
        )
        loss_continuous = (
            last_train_loss is not None
            and first_rt_loss is not None
            and math.isfinite(first_rt_loss)
            and abs(first_rt_loss - last_train_loss) <= max(2.0, 0.5 * abs(last_train_loss))
        )
        if (
            rc2 != 0
            or first_step != args.smoke_steps + 1
            or not rt_zero_nan
            or not tokens_continuous
            or not loss_continuous
        ):
            print(
                f"[smoke] FAIL: resume round-trip rc={rc2} first_step={first_step} "
                f"(expected {args.smoke_steps + 1}) zero_nan={rt_zero_nan} "
                f"tokens_continuous={tokens_continuous} "
                f"(got {first_rt_rec.get('tokens_seen')}, expected {expected_rt_tokens}) "
                f"loss_continuous={loss_continuous} "
                f"(last_loss={last_train_loss}, resumed_loss={first_rt_loss})",
                flush=True,
            )
            ok = False
        else:
            print(
                f"[smoke] resume round-trip OK: downloaded checkpoint and continued "
                f"at step {first_step} (last_loss={last_train_loss:.4f} -> "
                f"resumed_loss={first_rt_loss:.4f}, tokens_seen={first_rt_rec['tokens_seen']:,}, "
                f"zero_nan={rt_zero_nan})",
                flush=True,
            )

    print(f"[smoke] {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kaggle TPU v5e-8 entrypoint for pure-JAX Stage 1 pretraining.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--smoke-test", action="store_true", help="Run the synthetic benchmark instead of training")
    p.add_argument(
        "--ablate-and-pretrain",
        action="store_true",
        help="Run combined v2b vs v2c 200M ablation -> auto-pick winner -> Stage 1 pretrain",
    )
    p.add_argument("--smoke-steps", type=int, default=100)
    p.add_argument("--smoke-batch-size", type=int, default=8)
    p.add_argument("--smoke-seq-len", type=int, default=128)
    p.add_argument("--data-path", default=os.environ.get("JAX_PRETRAIN_DATA_PATH", ""))
    p.add_argument(
        "--out-dir",
        default=(
            "/kaggle/working/jax_stage1"
            if Path("/kaggle/working").is_dir()
            else "runs/jax_stage1"
        ),
    )
    p.add_argument(
        "--backup-url",
        default=os.environ.get("JAX_PRETRAIN_BACKUP_URL", DEFAULT_BACKUP_URL),
    )
    p.add_argument("--export-pt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard-engram", action="store_true")
    p.add_argument("--max-wall-mins", type=float, default=510)
    return p


def _plan_explicitly_sets_key(plan: dict, key: str) -> bool:
    """True when the git-driven plan explicitly sets ``key`` in extra_args.

    P1-1: the notebook bootstrap passes ``--shard-engram`` to kaggle_runner even
    when kaggle_plan.json says ``"shard-engram": false``. Forwarding that CLI
    flag into ablate_and_pretrain placed it after the plan extra args, silently
    inverting the planned effective value to True. Treat an explicit plan key
    as authoritative over that bootstrap flag.
    """
    extra = plan.get("extra_args")
    if isinstance(extra, dict) and key in extra:
        return True
    po = plan.get("phase_overrides")
    if isinstance(po, dict):
        for phase_cfg in po.values():
            if not isinstance(phase_cfg, dict):
                continue
            phase_extra = phase_cfg.get("extra_args")
            if isinstance(phase_extra, dict) and key in phase_extra:
                return True
    return False


def run_kaggle_session(argv: Optional[list[str]] = None) -> int:
    """Callable entrypoint for Kaggle notebooks; returns the process exit code."""
    # Start the monotonic wall-clock timer at session entry (before pip installs
    # and secret/plan setup) so wall budgets stay within the Kaggle hard limit.
    session_start = time.monotonic()
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    parser = build_parser()
    args, unknown = parser.parse_known_args(raw_argv)

    # Git-driven plan: a queued kernel clones origin/main at dequeue time, so
    # reading kaggle_plan.json here means the run executes whatever plan was
    # last merged — no kernel re-upload needed. Precedence is strictly:
    # [defaults] < [plan scalars & extra_args] < [explicitly-passed CLI flags].
    from jax_pretrain import plan as plan_mod

    explicit = plan_mod.extract_explicit_dests(parser, raw_argv)
    plan = plan_mod.load_plan()
    if plan:
        print(
            f"[kaggle] loaded kaggle_plan.json: mode={plan.get('mode')} "
            f"stage1_variant={plan.get('stage1_variant')} "
            f"candidates={plan.get('candidate_variants')}",
            flush=True,
        )

    loaded = load_kaggle_secrets()
    if loaded:
        print(f"[kaggle] loaded secrets into env: {sorted(loaded)} (values hidden)", flush=True)
    else:
        print("[kaggle] no Kaggle secrets loaded (running outside Kaggle or none set)", flush=True)

    installed = ensure_dependencies(export_pt=args.export_pt)
    if installed:
        print(f"[kaggle] installed missing dependencies: {installed}", flush=True)

    print_tpu_diagnostics()

    # Plan can select the mode when no explicit mode flag was passed.
    plan_mode = plan_mod.resolve_mode(plan, "")
    want_smoke = args.smoke_test or (plan_mode == "smoke-test" and not args.ablate_and_pretrain)
    want_ablate = args.ablate_and_pretrain or (
        plan_mode == "ablate-and-pretrain" and not args.smoke_test
    )

    if want_smoke:
        return run_smoke_test(args, backup_url_explicit=("backup_url" in explicit))

    if want_ablate:
        from jax_pretrain import ablate_and_pretrain
        from jax_pretrain import train_tpu

        # The orchestrator (ablate_and_pretrain) reads kaggle_plan.json itself and
        # applies plan extra_args to the train_tpu argv it builds per phase -- so
        # train_tpu-level flags (e.g. --engram-lazy-lion, --decay-frac) must NOT be
        # forwarded here: build_parser() would reject them with exit code 2.
        # Only forward flags the orchestrator parser actually accepts.
        orch_parser = ablate_and_pretrain.build_parser()
        orch_flags = {
            opt
            for action in orch_parser._actions
            for opt in action.option_strings
        }
        # Look up dropped flags in the train_tpu parser to learn their arity
        # (whether they consume a separate value token) so we drop the right
        # number of tokens. Flags with nargs == 0 (store_true/store_false/
        # BooleanOptionalAction/etc.) take no separate value.
        try:
            tpu_parser = train_tpu.build_parser()
            tpu_flag_takes_value: dict[str, bool] = {
                opt: action.nargs != 0
                for action in tpu_parser._actions
                for opt in action.option_strings
            }
        except Exception:
            tpu_flag_takes_value = {}

        def _orch_only(tokens: list[str]) -> list[str]:
            kept: list[str] = []
            dropped: list[str] = []
            skip_next = False
            for tok in tokens:
                if skip_next:
                    skip_next = False
                    continue
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    if flag not in orch_flags:
                        dropped.append(flag)
                        if "=" in tok:
                            skip_next = False  # value is inline (--flag=value)
                        else:
                            # Unknown flag: consult train_tpu parser for arity.
                            # Default to consuming a value only if train_tpu says so.
                            skip_next = tpu_flag_takes_value.get(flag, False)
                        continue
                kept.append(tok)
            if dropped:
                print(
                    f"[kaggle] warning: dropping flags not accepted by "
                    f"ablate_and_pretrain (they belong to train_tpu; set them in "
                    f"kaggle_plan.json extra_args instead): {dropped}",
                    flush=True,
                )
            return kept

        # Only forward flags explicitly passed on the CLI to ablate_and_pretrain
        # so runner parser defaults (e.g. --max-wall-mins 510, --export-pt,
        # --out-dir, --backup-url) do not clobber kaggle_plan.json scalars or
        # extra_args. Precedence inside ablate_and_pretrain is:
        # [defaults] + [plan scalars & extra_args] + [explicit CLI flags].
        ab_fwd: list[str] = []
        if "data_path" in explicit:
            ab_fwd += ["--data-path", args.data_path]
        if "out_dir" in explicit:
            ab_fwd += ["--out-dir", args.out_dir]
        if "max_wall_mins" in explicit:
            ab_fwd += ["--max-wall-minutes", str(args.max_wall_mins)]
        if "export_pt" in explicit:
            ab_fwd.append("--export-pt" if args.export_pt else "--no-export-pt")
        _plan_sets_shard = _plan_explicitly_sets_key(plan, "shard-engram")
        if _plan_sets_shard and "shard_engram" in explicit:
            print(
                "[kaggle] plan extra_args explicitly sets 'shard-engram'; ignoring "
                "bootstrap CLI --shard-engram so the versioned plan wins "
                "(P1-1: avoids silent false->true inversion).",
                flush=True,
            )
        if "shard_engram" in explicit and args.shard_engram and not _plan_sets_shard:
            ab_fwd.append("--shard-engram")
        if "backup_url" in explicit:
            ab_fwd += ["--stage1-backup-url", args.backup_url]
        ab_fwd += _orch_only(unknown)
        eff_out_dir = args.out_dir if "out_dir" in explicit else plan.get("out_dir", args.out_dir)
        eff_wall = (
            args.max_wall_mins
            if "max_wall_mins" in explicit
            else plan.get("max_wall_minutes", args.max_wall_mins)
        )
        print(
            f"[kaggle] launching ablate_and_pretrain (out_dir={eff_out_dir}, "
            f"max_wall_minutes={eff_wall})",
            flush=True,
        )
        prev_start = getattr(ablate_and_pretrain, "_SESSION_START_MONOTONIC", None)
        ablate_and_pretrain._SESSION_START_MONOTONIC = session_start
        try:
            return ablate_and_pretrain.main(ab_fwd)
        finally:
            ablate_and_pretrain._SESSION_START_MONOTONIC = prev_start

    from jax_pretrain import train_tpu

    stage1_variant = plan_mod.resolve_stage1_variant(plan, DEFAULT_STAGE1_VARIANT)
    # Strictly enforce: [defaults] + [plan scalars & extra_args] + [explicit CLI flags].
    fwd: list[str] = list(STAGE1_DEFAULT_ARGS)
    default_data_path = parser.get_default("data_path")
    if default_data_path:
        fwd += ["--data-path", str(default_data_path)]
    fwd += [
        "--out-dir", str(parser.get_default("out_dir")),
        "--backup-url", str(parser.get_default("backup_url")),
        "--max-wall-mins", str(parser.get_default("max_wall_mins")),
        "--session-start-monotonic", f"{session_start:.6f}",
        "--export-pt" if parser.get_default("export_pt") else "--no-export-pt",
    ]
    if plan.get("stage1_variant"):
        fwd += ["--config-variant", stage1_variant]
    fwd += plan_mod.plan_to_cli_args(
        plan, phase="stage1", fields=plan_mod.PLAN_RUNNER_FIELDS
    )
    if "data_path" in explicit:
        fwd += ["--data-path", args.data_path]
    if "out_dir" in explicit:
        fwd += ["--out-dir", args.out_dir]
    if "backup_url" in explicit:
        fwd += ["--backup-url", args.backup_url]
    if "max_wall_mins" in explicit:
        fwd += ["--max-wall-mins", str(args.max_wall_mins)]
    if "export_pt" in explicit:
        fwd.append("--export-pt" if args.export_pt else "--no-export-pt")
    _plan_sets_shard = _plan_explicitly_sets_key(plan, "shard-engram")
    if _plan_sets_shard and "shard_engram" in explicit:
        print(
            "[kaggle] plan extra_args explicitly sets 'shard-engram'; ignoring "
            "bootstrap CLI --shard-engram so the versioned plan wins (P1-1).",
            flush=True,
        )
    if "shard_engram" in explicit and args.shard_engram and not _plan_sets_shard:
        fwd.append("--shard-engram")
    fwd += unknown  # extra explicit CLI flags always win (last occurrence wins)

    eff_out_dir = args.out_dir if "out_dir" in explicit else plan.get("out_dir", args.out_dir)
    eff_wall = (
        args.max_wall_mins
        if "max_wall_mins" in explicit
        else plan.get("max_wall_mins", plan.get("max_wall_minutes", args.max_wall_mins))
    )
    eff_backup = (
        args.backup_url
        if "backup_url" in explicit
        else plan.get("backup_url", plan.get("stage1_backup_url", args.backup_url))
    )
    print(
        f"[kaggle] launching Stage 1 training ({stage1_variant}, "
        f"out_dir={eff_out_dir}, max_wall_mins={eff_wall}, "
        f"resume=auto, backup_url={'set' if eff_backup else 'off'})",
        flush=True,
    )
    return train_tpu.main(fwd)


def main(argv: Optional[list[str]] = None) -> int:
    return run_kaggle_session(argv)


if __name__ == "__main__":
    sys.exit(main())
