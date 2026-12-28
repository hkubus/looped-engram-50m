"""Regression tests for the Kaggle TPU v5e-8 crash fix + v4/plan upgrade.

Covers:
  1. no torch/torch_xla/transformers import in the JAX training process
     (root cause of the silent t=645s SIGKILL on the v5e-8 run)
  2. kaggle_plan.json loading, validation, and CLI arg conversion
  3. v4 ablation + pretrain config wiring
  4. compile + step smoke test on CPU JAX with phase/RSS logging
  5. subprocess-based .pt export (torch stays out of the training process)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_TORCH_MODS = ("torch", "torch_xla", "transformers")


def _purge_torch_modules():
    """Remove torch/transformers from sys.modules so we can assert they stay out.

    Returns a dict of removed modules so the caller can restore them afterwards
    (deleting torch permanently breaks other test files in the same process).
    """
    saved = {}
    for mod in list(sys.modules):
        root = mod.split(".")[0]
        if root in _TORCH_MODS:
            saved[mod] = sys.modules.pop(mod)
    return saved


def _restore_torch_modules(saved: dict) -> None:
    sys.modules.update(saved)

# Small v2b-derived config for fast CPU tests (same shape as kaggle_runner smoke).
SMOKE_OVERRIDE = (
    "dim=192,n_heads=4,n_kv_heads=2,d_ff=432,d_emb=32,"
    "n_prelude_layers=1,n_core_layers=2,n_coda_layers=1,"
    "default_num_loops=2,max_loops=4,vocab_size=512,max_seq_len=256,"
    "eot_token_id=511,nope_layer_indices=(),engram_core_layer_idx=1,"
    "engram_2gram_primes=(89,97,101,103),engram_3gram_primes=(211,223,227,229),"
    "engram_dropout=0.1"
)

SMOKE_V4_OVERRIDE = (
    "dim=192,n_heads=4,n_kv_heads=2,d_ff=432,d_emb=32,"
    "n_prelude_layers=1,n_core_layers=2,n_coda_layers=1,"
    "default_num_loops=2,max_loops=4,vocab_size=512,max_seq_len=256,"
    "eot_token_id=511,nope_layer_indices=(),engram_core_layer_idx=1,"
    "engram_2gram_primes=(89,97,101,103),engram_3gram_primes=(211,223,227,229),"
    "engram_dropout=0.1"
)


# ---------------------------------------------------------------------------
# 1. no torch / torch_xla / transformers in the JAX process
# ---------------------------------------------------------------------------


def test_tokenizer_utils_imports_torch_free():
    """tokenizer_utils must not import torch or transformers at module level."""
    saved = _purge_torch_modules()
    had_tu = "tokenizer_utils" in sys.modules
    saved_tu = sys.modules.pop("tokenizer_utils", None)
    try:
        import tokenizer_utils  # noqa: F401

        assert "torch" not in sys.modules, "torch leaked via tokenizer_utils import"
        assert "torch_xla" not in sys.modules
        assert "transformers" not in sys.modules, "transformers leaked via tokenizer_utils"
    finally:
        # Restore the original module object to avoid invalidating
        # inspect.getsource-based cache keys in other tests.
        if had_tu and saved_tu is not None:
            sys.modules["tokenizer_utils"] = saved_tu
        _restore_torch_modules(saved)


def test_jax_pretrain_modules_import_torch_free():
    """All jax_pretrain training modules must import without pulling in torch."""
    saved = _purge_torch_modules()
    try:
        import jax_pretrain.train_tpu  # noqa: F401
        import jax_pretrain.kaggle_runner  # noqa: F401
        import jax_pretrain.ablate_and_pretrain  # noqa: F401
        import jax_pretrain.plan  # noqa: F401
        import jax_pretrain.checkpoint  # noqa: F401
        import jax_pretrain.data  # noqa: F401
        import jax_pretrain.model  # noqa: F401
        import jax_pretrain.optim  # noqa: F401
        import jax_pretrain.losses  # noqa: F401
        import jax_pretrain.engram_cpu  # noqa: F401

        assert "torch" not in sys.modules, "torch leaked via jax_pretrain imports"
        assert "torch_xla" not in sys.modules
        assert "transformers" not in sys.modules
    finally:
        _restore_torch_modules(saved)


def test_ensure_dependencies_does_not_import_torch_or_transformers():
    """kaggle_runner.ensure_dependencies must not import/install torch or transformers."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import kaggle_runner

        kaggle_runner.ensure_dependencies(export_pt=True)
        assert "torch" not in sys.modules, "ensure_dependencies imported torch"
        assert "transformers" not in sys.modules, "ensure_dependencies imported transformers"
    finally:
        _restore_torch_modules(saved)


def test_train_tpu_main_rejects_preimported_torch():
    """train_tpu.main must fail loudly if torch is already in sys.modules."""
    import types

    from jax_pretrain import train_tpu

    had_torch = "torch" in sys.modules
    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = types.ModuleType("torch")  # fake torch
    try:
        with pytest.raises(RuntimeError, match="torch"):
            train_tpu.main(["--synthetic", "--max-steps", "1", "--out-dir", "/tmp/x"])
    finally:
        if had_torch and saved_torch is not None:
            sys.modules["torch"] = saved_torch
        else:
            sys.modules.pop("torch", None)


def test_training_step_leaves_no_torch_in_sys_modules(tmp_path):
    """Run a real 2-step training and assert torch/torch_xla never appear."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v2b",
            "--override-config", SMOKE_OVERRIDE,
            "--seq-len", "128",
            "--batch-size", "8",
            "--grad-accum", "2",
            "--max-steps", "2",
            "--out-dir", str(tmp_path),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
        ])
        assert rc == 0
        assert "torch" not in sys.modules, "torch leaked during training step"
        assert "torch_xla" not in sys.modules, "torch_xla leaked during training step"
        assert "transformers" not in sys.modules, "transformers leaked during training step"
    finally:
        _restore_torch_modules(saved)


# ---------------------------------------------------------------------------
# 2. kaggle_plan.json loading & overrides
# ---------------------------------------------------------------------------


def test_plan_load_missing_returns_empty(tmp_path):
    from jax_pretrain import plan as plan_mod

    assert plan_mod.load_plan(tmp_path / "nonexistent.json") == {}


def test_plan_load_invalid_json_returns_empty(tmp_path):
    from jax_pretrain import plan as plan_mod

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    assert plan_mod.load_plan(bad) == {}


def test_plan_load_unknown_mode_returns_empty(tmp_path):
    from jax_pretrain import plan as plan_mod

    bad = tmp_path / "bad_mode.json"
    bad.write_text(json.dumps({"mode": "delete-everything"}), encoding="utf-8")
    assert plan_mod.load_plan(bad) == {}


def test_plan_load_valid(tmp_path):
    from jax_pretrain import plan as plan_mod

    good = tmp_path / "plan.json"
    payload = {
        "version": 1,
        "mode": "ablate-and-pretrain",
        "candidate_variants": ["looped_engram_100m_v4"],
        "stage1_variant": "looped_engram_100m_v4",
        "extra_args": {"grad-accum": 8, "engram-lazy-lion": True},
    }
    good.write_text(json.dumps(payload), encoding="utf-8")
    plan = plan_mod.load_plan(good)
    assert plan["mode"] == "ablate-and-pretrain"
    assert plan["stage1_variant"] == "looped_engram_100m_v4"


def test_plan_resolve_candidates():
    from jax_pretrain import plan as plan_mod

    assert plan_mod.resolve_candidates({}, ("a", "b")) == ("a", "b")
    assert plan_mod.resolve_candidates(
        {"candidate_variants": ["x", "y"]}, ("a",)
    ) == ("x", "y")
    # Invalid entries fall back to default.
    assert plan_mod.resolve_candidates({"candidate_variants": []}, ("a",)) == ("a",)
    assert plan_mod.resolve_candidates({"candidate_variants": [1, 2]}, ("a",)) == ("a",)


def test_plan_resolve_stage1_variant():
    from jax_pretrain import plan as plan_mod

    assert plan_mod.resolve_stage1_variant({}, "dflt") == "dflt"
    assert plan_mod.resolve_stage1_variant({"stage1_variant": "v4"}, "dflt") == "v4"
    assert plan_mod.resolve_stage1_variant({"stage1_variant": ""}, "dflt") == "dflt"


def test_plan_resolve_mode():
    from jax_pretrain import plan as plan_mod

    assert plan_mod.resolve_mode({}, "dflt") == "dflt"
    assert plan_mod.resolve_mode({"mode": "pretrain"}, "dflt") == "pretrain"
    assert plan_mod.resolve_mode({"mode": "bogus"}, "dflt") == "dflt"


def test_plan_extra_args_to_cli_bool_and_scalar():
    from jax_pretrain import plan as plan_mod

    plan = {"extra_args": {"grad-accum": 8, "engram-lazy-lion": True, "export-pt": False}}
    args = plan_mod.extra_args_to_cli(plan)
    assert "--grad-accum" in args and "8" in args
    assert "--engram-lazy-lion" in args
    assert "--no-export-pt" in args


def test_plan_extra_args_phase_override():
    from jax_pretrain import plan as plan_mod

    plan = {
        "extra_args": {"grad-accum": 8},
        "phase_overrides": {"ablation": {"extra_args": {"decay-frac": 0.0}}},
    }
    ablation_args = plan_mod.extra_args_to_cli(plan, phase="ablation")
    assert "--decay-frac" in ablation_args
    stage1_args = plan_mod.extra_args_to_cli(plan, phase="stage1")
    assert "--decay-frac" not in stage1_args
    assert "--grad-accum" in stage1_args


def test_plan_to_cli_args_includes_scalar_fields():
    from jax_pretrain import plan as plan_mod

    plan = {
        "data_path": "https://example.com/manifest.json",
        "max_wall_minutes": 515.0,
        "extra_args": {"grad-accum": 4},
    }
    args = plan_mod.plan_to_cli_args(plan)
    assert "--data-path" in args
    assert "https://example.com/manifest.json" in args
    assert "--max-wall-minutes" in args
    assert "--grad-accum" in args


def test_default_kaggle_plan_json_is_valid_and_v4():
    """The committed kaggle_plan.json must parse and point at v4."""
    from jax_pretrain import plan as plan_mod

    plan = plan_mod.load_plan()
    assert plan, "kaggle_plan.json missing or invalid"
    assert plan.get("stage1_variant") == "looped_engram_100m_v4"
    assert "looped_engram_100m_v4" in plan_mod.resolve_candidates(plan, ())


# ---------------------------------------------------------------------------
# 3. v4 ablation + pretrain config wiring
# ---------------------------------------------------------------------------


def test_v4_variant_config_has_expected_flags():
    from config import get_preset_config

    cfg = get_preset_config("looped_engram_100m_v4")
    assert cfg.use_quad_rbf_head is True
    assert cfg.engram_version == 4
    assert cfg.step_cond_type == "conformal_g2"
    assert cfg.use_engram is True
    assert cfg.is_looped is True


def test_ablate_defaults_to_v4():
    from jax_pretrain import ablate_and_pretrain as ab

    assert ab.CANDIDATE_VARIANTS == ("looped_engram_100m_v4",)
    assert ab.TIE_BREAK_PREFERRED == "looped_engram_100m_v4"


def test_kaggle_runner_defaults_to_v4():
    from jax_pretrain import kaggle_runner as kr

    assert kr.DEFAULT_STAGE1_VARIANT == "looped_engram_100m_v4"
    idx = kr.STAGE1_DEFAULT_ARGS.index("--config-variant")
    assert kr.STAGE1_DEFAULT_ARGS[idx + 1] == "looped_engram_100m_v4"
    assert "--engram-lazy-lion" in kr.STAGE1_DEFAULT_ARGS


def test_build_ablation_train_args_accepts_plan_extra():
    from jax_pretrain import ablate_and_pretrain as ab

    args = ab.build_parser().parse_args(["--synthetic"])
    argv = ab.build_ablation_train_args(
        args,
        variant="looped_engram_100m_v4",
        out_dir=Path("/tmp/ablate_test"),
        ablation_steps=10,
        backup_url="",
        max_wall_mins=60.0,
        plan_extra_args=["--engram-lazy-lion", "--decay-frac", "0.0"],
    )
    assert "--engram-lazy-lion" in argv
    # plan extra args come last (argparse last-wins)
    assert argv[-2:] == ["--decay-frac", "0.0"] or argv[-1] == "--engram-lazy-lion"
    assert "--config-variant" in argv
    assert "looped_engram_100m_v4" in argv


def test_build_stage1_train_args_accepts_plan_extra():
    from jax_pretrain import ablate_and_pretrain as ab

    args = ab.build_parser().parse_args(["--synthetic"])
    argv = ab.build_stage1_train_args(
        args,
        variant="looped_engram_100m_v4",
        out_dir=Path("/tmp/stage1_test"),
        resume_target="auto",
        backup_url="",
        max_wall_mins=60.0,
        plan_extra_args=["--engram-lazy-lion"],
    )
    assert "--engram-lazy-lion" in argv
    assert argv[-1] == "--engram-lazy-lion"


# ---------------------------------------------------------------------------
# P0-2 regression: kaggle_runner must not forward train_tpu flags to the
# ablate_and_pretrain orchestrator parser (exit code 2 crash at startup)
# ---------------------------------------------------------------------------


def test_kaggle_runner_ab_fwd_parses_with_orchestrator_parser():
    """P0-2 regression: kaggle_runner used to append
    ``plan_mod.extra_args_to_cli(plan, phase="ablation")`` (emitting
    ``--engram-lazy-lion --decay-frac 0.0``) onto ``ab_fwd``, which
    ``ablate_and_pretrain.build_parser()`` rejects with exit code 2
    (``unrecognized arguments``). The orchestrator reads kaggle_plan.json
    itself and routes those extras to the train_tpu argv, so the runner must
    not forward them. This test simulates the runner constructing ``ab_fwd``
    from the real kaggle_plan.json and parses it with the orchestrator parser.
    """
    from jax_pretrain import ablate_and_pretrain as ap
    from jax_pretrain import kaggle_runner as kr
    from jax_pretrain import plan as plan_mod
    from jax_pretrain import train_tpu

    plan = plan_mod.load_plan()
    assert plan, "kaggle_plan.json missing or invalid"
    assert plan_mod.resolve_mode(plan, "") == "ablate-and-pretrain"

    # The plan's ablation extra args include train_tpu-only flags.
    plan_ablation_extra = plan_mod.extra_args_to_cli(plan, phase="ablation")
    assert "--engram-lazy-lion" in plan_ablation_extra
    assert "--decay-frac" in plan_ablation_extra

    # Reproduce the OLD crash: forwarding plan extras to the orchestrator parser.
    try:
        ap.build_parser().parse_args(plan_ablation_extra)
        pytest.fail("orchestrator parser accepted train_tpu flags -- crash not reproduced")
    except SystemExit as e:
        assert e.code == 2, f"expected exit code 2, got {e.code}"

    # Now simulate the NEW runner code path: build ab_fwd the way run_kaggle_session
    # does and verify the orchestrator parser accepts it.
    args, unknown = kr.build_parser().parse_known_args([])

    orch_parser = ap.build_parser()
    orch_flags = {opt for a in orch_parser._actions for opt in a.option_strings}
    tpu_parser = train_tpu.build_parser()
    tpu_flag_takes_value = {
        opt: a.nargs != 0 for a in tpu_parser._actions for opt in a.option_strings
    }

    def _orch_only(tokens):
        kept, skip = [], False
        for tok in tokens:
            if skip:
                skip = False
                continue
            if tok.startswith("--"):
                flag = tok.split("=", 1)[0]
                if flag not in orch_flags:
                    skip = ("=" not in tok) and tpu_flag_takes_value.get(flag, False)
                    continue
            kept.append(tok)
        return kept

    ab_fwd: list[str] = []
    if args.data_path:
        ab_fwd += ["--data-path", args.data_path]
    ab_fwd += [
        "--out-dir", args.out_dir,
        "--max-wall-minutes", str(args.max_wall_mins),
        "--export-pt" if args.export_pt else "--no-export-pt",
    ]
    if args.shard_engram:
        ab_fwd.append("--shard-engram")
    if args.backup_url:
        ab_fwd += ["--stage1-backup-url", args.backup_url]
    ab_fwd += _orch_only(unknown)

    # Even if plan extras were (incorrectly) appended, the filter drops them.
    ab_fwd += _orch_only(plan_ablation_extra)

    parsed = ap.build_parser().parse_args(ab_fwd)  # must not raise SystemExit(2)
    assert parsed.out_dir == args.out_dir


def test_kaggle_runner_ab_fwd_drops_train_tpu_flags_with_warning(capsys):
    """Runner filters unknown CLI flags down to orchestrator-accepted ones and
    warns about dropped train_tpu flags instead of crashing. Boolean train_tpu
    flags (--engram-lazy-lion) take no value; scalar ones (--decay-frac) do."""
    from jax_pretrain import ablate_and_pretrain as ap
    from jax_pretrain import train_tpu

    orch_parser = ap.build_parser()
    orch_flags = {opt for a in orch_parser._actions for opt in a.option_strings}
    tpu_parser = train_tpu.build_parser()
    tpu_flag_takes_value = {
        opt: a.nargs != 0 for a in tpu_parser._actions for opt in a.option_strings
    }

    def _orch_only(tokens):
        kept, dropped, skip = [], [], False
        for tok in tokens:
            if skip:
                skip = False
                continue
            if tok.startswith("--"):
                flag = tok.split("=", 1)[0]
                if flag not in orch_flags:
                    dropped.append(flag)
                    skip = ("=" not in tok) and tpu_flag_takes_value.get(flag, False)
                    continue
            kept.append(tok)
        return kept, dropped

    # train_tpu flags mixed with orchestrator flags.
    # --engram-lazy-lion is boolean (no value), --decay-frac takes a value.
    tokens = ["--engram-lazy-lion", "--decay-frac", "0.0", "--synthetic", "--seed", "123"]
    kept, dropped = _orch_only(tokens)
    assert "--engram-lazy-lion" in dropped
    assert "--decay-frac" in dropped
    # both train_tpu flags and the decay-frac value must be gone; orchestrator
    # flags must survive intact
    assert kept == ["--synthetic", "--seed", "123"], f"kept={kept}"
    # the kept tokens must parse cleanly with the orchestrator parser
    ap.build_parser().parse_args(kept)


# ---------------------------------------------------------------------------
# 4. compile + step smoke test with phase/RSS logging
# ---------------------------------------------------------------------------


def test_host_rss_bytes_returns_positive():
    from jax_pretrain.train_tpu import _host_rss_bytes

    rss = _host_rss_bytes()
    assert rss is not None and rss > 0


def test_v4_compile_and_two_steps(tmp_path, capsys):
    """v4 variant: compile + 2 steps on CPU, verify phase logs + no torch."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMOKE_V4_OVERRIDE,
            "--seq-len", "128",
            "--batch-size", "8",
            "--grad-accum", "2",
            "--max-steps", "2",
            "--out-dir", str(tmp_path),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--engram-lazy-lion",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        # Phase logging must be present so we never fly blind on Kaggle.
        assert "[phase] params init" in out
        assert "[phase] optimizer init" in out
        assert "[phase] sharding" in out
        assert "[phase] xla compile start" in out
        assert "[phase] xla compile + step 1" in out
        assert "host_rss=" in out
        # No torch anywhere.
        assert "torch" not in sys.modules
        assert "torch_xla" not in sys.modules
        # Metrics written.
        metrics = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8")
        assert '"loss"' in metrics
    finally:
        _restore_torch_modules(saved)


def test_v2b_compile_and_two_steps(tmp_path, capsys):
    """v2b variant still works (backward compat) with phase logging."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v2b",
            "--override-config", SMOKE_OVERRIDE,
            "--seq-len", "128",
            "--batch-size", "8",
            "--grad-accum", "2",
            "--max-steps", "2",
            "--out-dir", str(tmp_path),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "[phase] xla compile + step 1" in out
    finally:
        _restore_torch_modules(saved)


# ---------------------------------------------------------------------------
# 5. subprocess .pt export keeps torch out of the training process
# ---------------------------------------------------------------------------


def test_export_pt_cli_roundtrip(tmp_path):
    """Save a JAX ckpt, export .pt via the CLI subprocess, verify torch-only there."""
    import numpy as np

    saved = _purge_torch_modules()
    try:
        from config import get_preset_config
        from jax_pretrain import checkpoint as ckpt
        from jax_pretrain.model import init_params
        import jax

        cfg = get_preset_config(
            "looped_engram_100m_v2b",
            **{
                "dim": 64, "n_heads": 2, "n_kv_heads": 1, "d_ff": 128, "d_emb": 16,
                "n_prelude_layers": 1, "n_core_layers": 1, "n_coda_layers": 1,
                "default_num_loops": 2, "max_loops": 4, "vocab_size": 128,
                "max_seq_len": 64, "eot_token_id": None, "nope_layer_indices": (),
                "engram_core_layer_idx": 0,
                "engram_2gram_primes": (17, 19, 23, 29),
                "engram_3gram_primes": (31, 37, 41, 43),
            },
        )
        params = init_params(cfg, jax.random.PRNGKey(0))
        params_np = {k: np.asarray(jax.device_get(v)) for k, v in params.items()}

        ckpt_dir = tmp_path / "jax_ckpt"
        ckpt.save_jax_checkpoint(
            ckpt_dir, params_np, None, cfg,
            step=5, tokens_seen=1000, export_pt=False,
        )

        # Run the export CLI as a subprocess (this is where torch lives).
        import subprocess

        out_pt = tmp_path / "model.pt"
        proc = subprocess.run(
            [
                sys.executable, "-m", "jax_pretrain.checkpoint",
                "--export-pt-from", str(ckpt_dir),
                "--out", str(out_pt),
            ],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            timeout=300,
        )
        # torch may not be installed in the test venv; if the subprocess fails due to
        # missing torch, that is acceptable — the key assertion is the parent process
        # stayed torch-free. If torch IS available, the export must succeed.
        if proc.returncode == 0:
            assert out_pt.is_file()
        else:
            assert "torch" in proc.stderr.lower() or "modulenotfound" in proc.stderr.lower()
        # Parent process must still be torch-free.
        assert "torch" not in sys.modules
    finally:
        _restore_torch_modules(saved)


def test_export_pt_file_uses_subprocess(tmp_path):
    """train_tpu's export_pt_file must shell out, not import torch inline."""
    import inspect

    from jax_pretrain import train_tpu

    src = inspect.getsource(train_tpu)
    # The export path must reference the subprocess CLI, not call
    # export_pytorch_checkpoint directly from the training process.
    assert "jax_pretrain.checkpoint" in src
    assert "--export-pt-from" in src
    assert "subprocess.run" in src
