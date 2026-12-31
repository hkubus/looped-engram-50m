"""Regression tests for JAX/TPU pretraining, checkpointing, data, runner, and 5090 script fixes."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SMALL_V4_OVERRIDES: dict[str, Any] = {
    "dim": 64,
    "n_heads": 2,
    "n_kv_heads": 1,
    "d_ff": 128,
    "d_emb": 16,
    "n_prelude_layers": 1,
    "n_core_layers": 1,
    "n_coda_layers": 1,
    "default_num_loops": 3,
    "max_loops": 4,
    "vocab_size": 128,
    "max_seq_len": 64,
    "eot_token_id": 127,
    "nope_layer_indices": (),
    "engram_core_layer_idx": 0,
    "engram_2gram_primes": (17, 19),
    "engram_3gram_primes": (23, 29),
    "engram_dropout": 0.0,
}

SMALL_V4_OVERRIDE_STR = (
    "dim=64,n_heads=2,n_kv_heads=1,d_ff=128,d_emb=16,"
    "n_prelude_layers=1,n_core_layers=1,n_coda_layers=1,"
    "default_num_loops=3,max_loops=4,vocab_size=128,max_seq_len=64,"
    "eot_token_id=127,nope_layer_indices=(),engram_core_layer_idx=0,"
    "engram_2gram_primes=(17,19),engram_3gram_primes=(23,29),engram_dropout=0.0"
)


def _purge_torch_modules() -> dict[str, Any]:
    saved = {}
    for mod in list(sys.modules):
        root = mod.split(".")[0]
        if root in ("torch", "torch_xla", "transformers"):
            saved[mod] = sys.modules.pop(mod)
    return saved


def _restore_torch_modules(saved: dict[str, Any]) -> None:
    sys.modules.update(saved)


# ---------------------------------------------------------------------------
# 1. 0-d scalar preservation + real v4 save -> load -> train_step resume
# ---------------------------------------------------------------------------


def test_v4_save_load_resume_preserves_0d_scalars_and_passes_lax_cond(tmp_path: Path) -> None:
    """Real v4 save -> load -> resume train_step must preserve 0-d scalar params through lax.cond."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import checkpoint as ckpt
        from jax_pretrain import train_tpu

        run_dir = tmp_path / "v4_run"
        base_args = [
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--out-dir", str(run_dir),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--engram-lazy-lion",
        ]

        rc1 = train_tpu.main(base_args + ["--max-steps", "2"])
        assert rc1 == 0
        tar_path = run_dir / "ckpt_latest_jax.tar"
        assert tar_path.is_file()

        loaded = ckpt.load_jax_checkpoint(tar_path)
        for key in ("quad_c_det", "core.0.delta_loop_scale", "step_cond.decay_raw"):
            assert key in loaded["params"]
            assert loaded["params"][key].shape == (), (
                f"Expected 0-d scalar shape () for {key}, got {loaded['params'][key].shape}"
            )

        # Resume for 2 more steps: exercises jax.lax.cond(finite, _commit, _rollback)
        rc2 = train_tpu.main(base_args + ["--max-steps", "4", "--resume", str(tar_path)])
        assert rc2 == 0
        lines = [
            json.loads(ln)
            for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        steps = [r["step"] for r in lines]
        assert steps == [1, 2, 3, 4]
        assert all(np.isfinite(r["loss"]) for r in lines)
    finally:
        _restore_torch_modules(saved)


def test_v4_legacy_1d_scalar_checkpoint_squeezes_back_to_0d_on_resume(tmp_path: Path) -> None:
    """Legacy checkpoints with (1,)-promoted scalar leaves must squeeze back to () on resume."""
    saved = _purge_torch_modules()
    try:
        import jax
        import jax.numpy as jnp
        from config import get_preset_config
        from jax_pretrain import checkpoint as ckpt
        from jax_pretrain import train_tpu
        from jax_pretrain.model import init_params
        from jax_pretrain.optim import build_optimizer, make_lr_schedule

        cfg = get_preset_config("looped_engram_100m_v4", **SMALL_V4_OVERRIDES)
        params = init_params(cfg, jax.random.PRNGKey(0))
        tx, _ = build_optimizer(
            cfg,
            params,
            optimizer_name="muon",
            engram_lazy_lion=True,
            grad_clip_norm=1.0,
            lr_schedule_fn=make_lr_schedule("wsd", 4, 0, 1, 0.0, "linear"),
        )
        opt_state = tx.init(params)

        # Simulate legacy checkpoint where 0-d scalars were promoted to (1,)
        promoted_params = {
            k: (jnp.reshape(v, (1,)) if v.shape == () else v) for k, v in params.items()
        }
        assert promoted_params["quad_c_det"].shape == (1,)

        legacy_tar = tmp_path / "legacy_v4.tar"
        ckpt.save_jax_checkpoint(
            legacy_tar,
            promoted_params,
            opt_state,
            cfg,
            step=2,
            tokens_seen=128,
            rng_key=jax.random.PRNGKey(7),
            export_pt=False,
        )

        # Direct load with reference_params squeezes (1,) -> ()
        reloaded = ckpt.load_jax_checkpoint(legacy_tar, reference_params=params)
        for key in ("quad_c_det", "core.0.delta_loop_scale", "step_cond.decay_raw"):
            assert reloaded["params"][key].shape == ()

        # Full train_tpu resume from legacy_tar also succeeds through lax.cond
        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--out-dir", str(tmp_path / "resumed"),
            "--resume", str(legacy_tar),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--engram-lazy-lion",
        ])
        assert rc == 0
    finally:
        _restore_torch_modules(saved)


def test_v4_unfused_torch_export_matches_model_convert_to_unfused() -> None:
    """jax_params_to_torch_state_dict(..., unfused=True) matches model.convert_state_dict_to_unfused."""
    import jax
    from config import get_preset_config
    from jax_pretrain.checkpoint import jax_params_to_torch_state_dict, torch_state_dict_to_jax_params
    from jax_pretrain.model import init_params
    from model import build_model, convert_state_dict_to_unfused

    cfg = get_preset_config("looped_engram_100m_v4", **SMALL_V4_OVERRIDES)
    pt_model = build_model("looped_engram_100m_v4", load_canon_from_tokenizer=False, **SMALL_V4_OVERRIDES)
    pt_unfused = convert_state_dict_to_unfused(pt_model.state_dict(), cfg)

    jp = init_params(cfg, jax.random.PRNGKey(1))
    jax_unfused = jax_params_to_torch_state_dict(jp, cfg, unfused=True)
    assert set(jax_unfused.keys()) == set(pt_unfused.keys())
    for k in ("quad_c_det", "core.0.delta_loop_scale", "step_cond.decay_raw"):
        assert tuple(jax_unfused[k].shape) == ()

    # Round-trip PT -> JAX preserves 0-d scalars as ()
    rt_params, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)
    for k in ("quad_c_det", "core.0.delta_loop_scale", "step_cond.decay_raw"):
        assert rt_params[k].shape == ()


# ---------------------------------------------------------------------------
# 2. Fresh-subprocess torch-free engram_cpu + .json metadata validation
# ---------------------------------------------------------------------------


def test_fresh_subprocess_engram_cpu_never_imports_torch() -> None:
    """Fresh Python process calling load_or_build_canon_table(vocab_size=128) must not import torch."""
    code = (
        "import sys, warnings\n"
        "from types import SimpleNamespace\n"
        "from jax_pretrain.engram_cpu import load_or_build_canon_table\n"
        "cfg = SimpleNamespace(vocab_size=128, tokenizer_name='Qwen/Qwen3-0.6B')\n"
        "with warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore')\n"
        "    tbl = load_or_build_canon_table(cfg)\n"
        "assert tbl.shape == (128,)\n"
        "assert 'torch' not in sys.modules, f'torch leaked: {[m for m in sys.modules if m.startswith(\"torch\")]}'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK" in proc.stdout


def test_engram_cpu_npy_companion_json_validation(tmp_path: Path) -> None:
    """Companion .json version and tokenizer_name checks filter stale/mismatched .npy caches."""
    from jax_pretrain.engram_cpu import CANON_CACHE_VERSION, _try_load_canon_table_path

    arr = np.arange(1, 65, dtype=np.int64)
    npy_path = tmp_path / "canon_table_abc.npy"
    meta_path = tmp_path / "canon_table_abc.json"
    np.save(str(npy_path), arr)

    # Without .json: rejected when require_cache_version=True, allowed when False (explicit user path)
    assert _try_load_canon_table_path(npy_path, 64, require_cache_version=True) is None
    assert _try_load_canon_table_path(npy_path, 64, require_cache_version=False) is not None

    # Wrong version in .json -> rejected
    meta_path.write_text(json.dumps({"version": "v2", "num_canonical": 100}), encoding="utf-8")
    assert _try_load_canon_table_path(npy_path, 64, require_cache_version=True) is None

    # Wrong tokenizer_name in .json -> rejected
    meta_path.write_text(
        json.dumps({"version": CANON_CACHE_VERSION, "tokenizer_name": "other-tok", "num_canonical": 100}),
        encoding="utf-8",
    )
    assert (
        _try_load_canon_table_path(
            npy_path, 64, expected_tokenizer_name="my-tok", require_cache_version=True
        )
        is None
    )

    # Matching version and tokenizer_name -> accepted
    meta_path.write_text(
        json.dumps({"version": CANON_CACHE_VERSION, "tokenizer_name": "my-tok", "num_canonical": 100}),
        encoding="utf-8",
    )
    loaded = _try_load_canon_table_path(
        npy_path, 64, expected_tokenizer_name="my-tok", require_cache_version=True
    )
    assert loaded is not None and np.array_equal(loaded, arr)


# ---------------------------------------------------------------------------
# 3. Smoke test backup-url guard + Kaggle credentials default user
# ---------------------------------------------------------------------------


def test_smoke_test_does_not_upload_to_default_production_backup_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--smoke-test must not inherit DEFAULT_BACKUP_URL unless --backup-url is explicitly passed."""
    from jax_pretrain import kaggle_runner as kr
    from jax_pretrain import train_tpu

    seen_argvs: list[list[str]] = []

    def fake_train_main(argv: list[str]) -> int:
        seen_argvs.append(list(argv))
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 1, "tokens_seen": 1024, "loss": 3.0, "final_loss": 3.0, "grad_norm": 1.0, "tok_per_s": 5000.0})
            + "\n",
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(train_tpu, "main", fake_train_main)
    monkeypatch.setattr(kr, "ensure_dependencies", lambda export_pt: [])
    monkeypatch.setattr(kr, "load_kaggle_secrets", lambda: [])
    monkeypatch.setattr(kr, "print_tpu_diagnostics", lambda: None)

    # Without explicit --backup-url: must NOT forward DEFAULT_BACKUP_URL
    rc = kr.run_kaggle_session(["--smoke-test", "--smoke-steps", "1", "--no-export-pt"])
    assert rc == 0
    assert len(seen_argvs) == 1
    assert "--backup-url" not in seen_argvs[0]

    # With explicit --backup-url: forwards the explicit URL
    seen_argvs.clear()
    rc2 = kr.run_kaggle_session([
        "--smoke-test", "--smoke-steps", "1", "--no-export-pt",
        "--backup-url", "https://example.com/smoke_only",
    ])
    assert "--backup-url" in seen_argvs[0]
    assert seen_argvs[0][seen_argvs[0].index("--backup-url") + 1] == "https://example.com/smoke_only"
    assert rc2 in (0, 1)


def test_load_copyparty_creds_sets_default_user_when_pass_set_via_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jax_pretrain import kaggle_runner as kr

    monkeypatch.setenv("CP_HKUB_PASS", "  secret-pw \n")
    monkeypatch.delenv("CP_HKUB_USER", raising=False)
    loaded = kr.load_copyparty_dataset_creds()
    assert loaded == ["CP_HKUB_USER"]
    assert os.environ["CP_HKUB_USER"] == kr.CP_DEFAULT_USER
    assert os.environ["CP_HKUB_PASS"] == "secret-pw"


# ---------------------------------------------------------------------------
# 4. Ablation Phase B checkpoint-before-winner.json + Phase A crash resilience
# ---------------------------------------------------------------------------


def test_ablate_phase_b_uploads_staged_ckpt_before_winner_json(tmp_path: Path) -> None:
    """Phase B must upload staged ckpt_latest_jax.tar BEFORE writing/uploading winner.json."""
    from jax_pretrain import ablate_and_pretrain as ap

    events: list[tuple[str, str]] = []
    run_dir = tmp_path / "run"

    def fake_train(argv: list[str]) -> int:
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        if "--resume" not in argv:
            (out_dir / "metrics.jsonl").write_text(
                json.dumps({"step": 2, "tokens_seen": 256, "loss": 4.0, "tok_per_s": 50000.0})
                + "\n"
                + json.dumps({"step": 2, "tokens_seen": 256, "val_loss": 3.2, "val_ppl": 24.5})
                + "\n",
                encoding="utf-8",
            )
            (out_dir / "ckpt_latest_jax.tar").write_bytes(b"real-ckpt")
        return 0

    def fake_upload(local_path: Path, remote_url: str) -> bool:
        if remote_url.endswith("/ckpt_latest_jax.tar"):
            # winner.json must NOT yet exist in stage1_dir when staged ckpt is uploaded
            assert not (run_dir / "stage1" / "winner.json").exists()
        events.append((local_path.name, remote_url))
        return True

    rc = ap.run_ablate_and_pretrain(
        [
            "--synthetic",
            "--out-dir", str(run_dir),
            "--ablation-steps", "2",
            "--max-wall-minutes", "20",
            "--ablation-safety-minutes", "0",
            "--min-stage1-minutes", "999",
        ],
        train_fn=fake_train,
        upload_fn=fake_upload,
        check_existing_fn=lambda *_a, **_k: None,
        plan={
            "candidate_variants": ["looped_engram_100m_v4"],
            "tie_break_preferred": "looped_engram_100m_v4",
            "ablation_backup_url": "https://example.com/ablation",
            "stage1_backup_url": "https://example.com/stage1",
        },
    )
    assert rc == 0
    stage1_urls = [u for _, u in events if u.startswith("https://example.com/stage1/")]
    assert stage1_urls == [
        "https://example.com/stage1/ckpt_latest_jax.tar",
        "https://example.com/stage1/winner.json",
    ]


def test_ablate_phase_b_skips_remote_winner_when_ckpt_upload_fails_and_rejects_missing_ckpt(
    tmp_path: Path,
) -> None:
    from jax_pretrain import ablate_and_pretrain as ap

    # Case 1: ckpt upload fails -> stage1 winner.json must NOT be uploaded
    run1 = tmp_path / "run1"
    uploaded_urls: list[str] = []

    def fake_train_ok(argv: list[str]) -> int:
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 2, "tokens_seen": 256, "val_loss": 3.2}) + "\n",
            encoding="utf-8",
        )
        (out_dir / "ckpt_latest_jax.tar").write_bytes(b"ckpt")
        return 0

    def fail_ckpt_upload(local_path: Path, remote_url: str) -> bool:
        uploaded_urls.append(remote_url)
        return not remote_url.endswith("/ckpt_latest_jax.tar")

    rc = ap.run_ablate_and_pretrain(
        [
            "--synthetic", "--out-dir", str(run1),
            "--ablation-steps", "2", "--max-wall-minutes", "20",
            "--ablation-safety-minutes", "0", "--min-stage1-minutes", "999",
        ],
        train_fn=fake_train_ok,
        upload_fn=fail_ckpt_upload,
        check_existing_fn=lambda *_a, **_k: None,
        plan={
            "candidate_variants": ["looped_engram_100m_v4"],
            "stage1_backup_url": "https://example.com/stage1",
            "ablation_backup_url": "",
        },
    )
    assert rc == 0
    assert "https://example.com/stage1/ckpt_latest_jax.tar" in uploaded_urls
    assert "https://example.com/stage1/winner.json" not in uploaded_urls

    # Case 2: candidate produces metrics but NO checkpoint file -> raises before winner.json written
    run2 = tmp_path / "run2"

    def fake_train_no_ckpt(argv: list[str]) -> int:
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 2, "tokens_seen": 256, "val_loss": 3.2}) + "\n",
            encoding="utf-8",
        )
        return 0

    with pytest.raises(RuntimeError, match="No valid ablation candidates"):
        ap.run_ablate_and_pretrain(
            [
                "--synthetic", "--out-dir", str(run2),
                "--ablation-steps", "2", "--max-wall-minutes", "20",
                "--ablation-safety-minutes", "0", "--min-stage1-minutes", "999",
            ],
            train_fn=fake_train_no_ckpt,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: None,
            plan={"candidate_variants": ["looped_engram_100m_v4"], "stage1_backup_url": "", "ablation_backup_url": ""},
        )
    assert not (run2 / "stage1" / "winner.json").exists()


def test_ablate_phase_a_survives_candidate_exception_and_skips_completed(tmp_path: Path) -> None:
    from jax_pretrain import ablate_and_pretrain as ap

    run_dir = tmp_path / "run"
    called: list[str] = []

    def fake_train(argv: list[str]) -> int:
        variant = argv[argv.index("--config-variant") + 1]
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        called.append(variant)
        if variant == "looped_engram_100m_v2b":
            raise RuntimeError("simulated candidate crash")
        (out_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 2, "tokens_seen": 256, "loss": 3.9, "tok_per_s": 50000.0})
            + "\n"
            + json.dumps({"step": 2, "tokens_seen": 256, "val_loss": 3.4})
            + "\n",
            encoding="utf-8",
        )
        (out_dir / "ckpt_latest_jax.tar").write_bytes(b"v2c-ckpt")
        return 0

    plan = {
        "candidate_variants": ["looped_engram_100m_v2b", "looped_engram_100m_v2c"],
        "tie_break_preferred": "looped_engram_100m_v2b",
        "ablation_backup_url": "",
        "stage1_backup_url": "",
    }
    rc = ap.run_ablate_and_pretrain(
        [
            "--synthetic", "--out-dir", str(run_dir),
            "--ablation-steps", "2", "--max-wall-minutes", "20",
            "--ablation-safety-minutes", "0", "--min-stage1-minutes", "999",
        ],
        train_fn=fake_train,
        upload_fn=lambda *_a: True,
        check_existing_fn=lambda *_a, **_k: None,
        plan=plan,
    )
    assert rc == 0
    assert called == ["looped_engram_100m_v2b", "looped_engram_100m_v2c"]
    winner = json.loads((run_dir / "stage1" / "winner.json").read_text(encoding="utf-8"))
    assert winner["chosen_arch"] == "looped_engram_100m_v2c"
    assert (run_dir / "ablation" / "looped_engram_100m_v2c" / "ablation_done.json").is_file()

    # Second run skips already-completed v2c candidate
    called.clear()
    (run_dir / "stage1" / "winner.json").unlink()
    rc2 = ap.run_ablate_and_pretrain(
        [
            "--synthetic", "--out-dir", str(run_dir),
            "--ablation-steps", "2", "--max-wall-minutes", "20",
            "--ablation-safety-minutes", "0", "--min-stage1-minutes", "999",
        ],
        train_fn=fake_train,
        upload_fn=lambda *_a: True,
        check_existing_fn=lambda *_a, **_k: None,
        plan=plan,
    )
    assert rc2 == 0
    assert called == ["looped_engram_100m_v2b"]  # v2c was skipped via ablation_done.json


# ---------------------------------------------------------------------------
# 5. JAX model parity (pre-coda decay, conformal floor, fp32 lerp/PLE) & hoist
# ---------------------------------------------------------------------------


def test_jax_model_pre_coda_decay_and_conformal_floor_match_pytorch() -> None:
    import jax
    import jax.numpy as jnp
    import torch
    from config import get_preset_config
    from jax_pretrain.checkpoint import torch_state_dict_to_jax_params
    from jax_pretrain.engram_cpu import EngramCPUHasher
    from jax_pretrain.model import _conformal_g2_decay, forward_exits
    from model import build_model

    overrides = dict(
        SMALL_V4_OVERRIDES,
        engram_loop_depth_decay=0.5,
        engram_pre_coda_loop_decay=0.0,
        conformal_decay_floor=0.35,
    )
    cfg = get_preset_config("looped_engram_100m_v4", **overrides)
    pt_model = build_model("looped_engram_100m_v4", load_canon_from_tokenizer=False, **overrides)
    pt_model.eval()
    jp, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    # Conformal decay floor must clamp deep loops to >= 0.35
    dec_deep = float(_conformal_g2_decay(jp, 20, decay_floor=cfg.conformal_decay_floor))
    assert dec_deep == pytest.approx(0.35, abs=1e-6)
    pt_dec_deep = float(pt_model.step_cond._decay(20).item())
    assert dec_deep == pytest.approx(pt_dec_deep, abs=1e-6)

    # Full forward parity with engram_pre_coda_loop_decay=0.0 != engram_loop_depth_decay=0.5
    rng = np.random.default_rng(123)
    x_np = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    hasher = EngramCPUHasher(cfg, canon_table=canon)
    eb = hasher.hash_batch(x_np)

    jax_out = forward_exits(
        jp,
        cfg,
        jnp.asarray(x_np),
        engram_indices=jnp.asarray(eb.indices),
        engram_signs=jnp.asarray(eb.signs) if eb.signs is not None else None,
        training=False,
        compute_dtype=jnp.float32,
        remat_core=False,
    )
    with torch.no_grad():
        pt_out = pt_model(
            torch.from_numpy(x_np.astype(np.int64)),
            return_logits=False,
            return_final_hidden=True,
        )
    jax_final = np.asarray(jax_out["final_h_emb"])
    pt_final = pt_out.final_hidden.detach().cpu().numpy()
    max_diff = float(np.max(np.abs(jax_final - pt_final)))
    assert max_diff < 2e-4, f"JAX vs PyTorch final_h_emb max_diff={max_diff:.3e}"


def test_compute_multi_exit_loss_hoists_quad_rbf_w_h2() -> None:
    """compute_multi_exit_loss must compute _quad_rbf_w_h2 only once across all exits."""
    import jax
    import jax.numpy as jnp
    from config import get_preset_config
    from jax_pretrain import losses as jlosses
    from jax_pretrain.engram_cpu import EngramCPUHasher
    from jax_pretrain.model import _quad_rbf_w_h2, init_params

    cfg = get_preset_config("looped_engram_100m_v4", **SMALL_V4_OVERRIDES)
    params = init_params(cfg, jax.random.PRNGKey(0))
    x = np.arange(32, dtype=np.int32).reshape(2, 16)
    y = np.roll(x, -1, axis=-1)
    eb = EngramCPUHasher(cfg).hash_batch(x)

    call_count = {"n": 0}

    def counting_w_h2(w, dtype=jnp.float32):
        call_count["n"] += 1
        return _quad_rbf_w_h2(w, dtype)

    with mock.patch.object(jlosses, "_quad_rbf_w_h2", side_effect=counting_w_h2):
        loss, aux = jlosses.compute_multi_exit_loss(
            params,
            cfg,
            jnp.asarray(x),
            jnp.asarray(y),
            engram_indices=jnp.asarray(eb.indices),
            engram_signs=jnp.asarray(eb.signs) if eb.signs is not None else None,
            training=False,
            compute_dtype=jnp.float32,
            remat_core=False,
        )
    assert np.isfinite(float(loss))
    assert aux["exit_losses"].shape[0] >= 2
    assert call_count["n"] == 1


# ---------------------------------------------------------------------------
# 6. train_tpu 1-step resume skip, NaN retry batch preservation, config fail
# ---------------------------------------------------------------------------


def test_train_tpu_resume_does_not_skip_one_step_of_data(tmp_path: Path) -> None:
    """Checkpoint data_state must record the last committed step (not 1 lookahead step ahead)."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import checkpoint as ckpt
        from jax_pretrain import train_tpu

        common = [
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--seed", "77",
            "--warmup-frac", "0.0",
            "--decay-frac", "0.0",
            "--log-every", "1",
            "--eval-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--dtype", "fp32",
        ]

        # Uninterrupted 4-step run
        dir_full = tmp_path / "full"
        assert train_tpu.main(common + ["--out-dir", str(dir_full), "--max-steps", "4", "--ckpt-every", "0"]) == 0
        ckpt_full = ckpt.load_jax_checkpoint(dir_full / "ckpt_latest_jax.tar")
        assert ckpt_full["data_state"]["batches_drawn"] == 8  # 4 steps * grad_accum=2

        # Split run: periodic checkpoint at step 2 (keep_last=3 preserves ckpt_step_2.tar),
        # then resume from step 2 to step 4
        dir_split = tmp_path / "split"
        assert train_tpu.main(
            common + ["--out-dir", str(dir_split), "--max-steps", "3", "--ckpt-every", "2", "--keep-last", "3"]
        ) == 0
        ckpt_step2 = ckpt.load_jax_checkpoint(dir_split / "ckpt_step_2.tar")
        # Must be exactly 4 batches (2 steps * grad_accum=2), NOT 6!
        assert ckpt_step2["data_state"]["batches_drawn"] == 4

        dir_res = tmp_path / "resumed"
        assert train_tpu.main(
            common + [
                "--out-dir", str(dir_res),
                "--max-steps", "4",
                "--ckpt-every", "0",
                "--resume", str(dir_split / "ckpt_step_2.tar"),
            ]
        ) == 0
        ckpt_res = ckpt.load_jax_checkpoint(dir_res / "ckpt_latest_jax.tar")
        assert ckpt_res["data_state"]["batches_drawn"] == 8

        # Final step loss should match the uninterrupted 4-step run closely
        full_recs = [json.loads(l) for l in (dir_full / "metrics.jsonl").read_text().splitlines() if l.strip()]
        res_recs = [json.loads(l) for l in (dir_res / "metrics.jsonl").read_text().splitlines() if l.strip()]
        assert res_recs[-1]["loss"] == pytest.approx(full_recs[-1]["loss"], rel=1e-4, abs=1e-4)
    finally:
        _restore_torch_modules(saved)


def test_train_tpu_nan_retry_does_not_drop_failed_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-7: HEAD intentionally drops and advances past a non-finite step.

    The in-step guard rolls back params/opt_state/rng and the training loop
    skips that batch (no retry-same-batch). Verify the failed batch is dropped
    and the next step advances to a fresh batch.
    """
    saved = _purge_torch_modules()
    try:
        import jax.numpy as jnp
        from jax_pretrain import train_tpu

        orig_make_train_step = train_tpu._make_train_step
        seen_inputs: list[np.ndarray] = []

        def wrapped_make_train_step(*args, **kwargs):
            real_fn = orig_make_train_step(*args, **kwargs)
            call_idx = {"n": 0}

            def spy_step(params, opt_state, rng_key, mb):
                seen_inputs.append(np.asarray(mb["input_ids"]).copy())
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    return (
                        params,
                        opt_state,
                        rng_key,
                        {
                            "loss": jnp.asarray(float("nan"), dtype=jnp.float32),
                            "final_loss": jnp.asarray(float("nan"), dtype=jnp.float32),
                            "grad_norm": jnp.asarray(float("nan"), dtype=jnp.float32),
                            "finite": jnp.asarray(False),
                        },
                    )
                return real_fn(params, opt_state, rng_key, mb)

            return spy_step

        monkeypatch.setattr(train_tpu, "_make_train_step", wrapped_make_train_step)
        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "2",
            "--out-dir", str(tmp_path / "nan_retry"),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--max-nan-steps", "3",
        ])
        assert rc == 0
        # Call 1 failed (dropped) -> Call 2 runs on the NEXT batch (not a retry)
        assert len(seen_inputs) == 2
        assert not np.array_equal(seen_inputs[0], seen_inputs[1])
    finally:
        _restore_torch_modules(saved)


def test_train_tpu_structural_config_mismatch_hard_fails_unless_overridden(tmp_path: Path) -> None:
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        run_dir = tmp_path / "orig"
        assert train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
            "--max-steps", "1", "--out-dir", str(run_dir),
            "--eval-every", "0", "--ckpt-every", "0", "--max-wall-mins", "0", "--no-export-pt",
        ]) == 0

        mismatched_override = SMALL_V4_OVERRIDE_STR.replace("dim=64", "dim=96")
        with pytest.raises(ValueError, match="structurally mismatches"):
            train_tpu.main([
                "--synthetic",
                "--config-variant", "looped_engram_100m_v4",
                "--override-config", mismatched_override,
                "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
                "--max-steps", "2", "--out-dir", str(tmp_path / "bad_resume"),
                "--resume", str(run_dir / "ckpt_latest_jax.tar"),
                "--eval-every", "0", "--ckpt-every", "0", "--max-wall-mins", "0", "--no-export-pt",
            ])
    finally:
        _restore_torch_modules(saved)


def test_train_tpu_boolean_optional_action_flags_and_plan_resilience(tmp_path: Path) -> None:
    from jax_pretrain import plan as plan_mod
    from jax_pretrain import train_tpu

    parsed = train_tpu.build_parser().parse_args([
        "--no-engram-lazy-lion",
        "--no-allow-tokenizer-build",
        "--no-synthetic",
    ])
    assert parsed.engram_lazy_lion is False
    assert parsed.allow_tokenizer_build is False
    assert parsed.synthetic is False

    # Invalid UTF-8 plan file must return {} instead of raising UnicodeDecodeError
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    assert plan_mod.load_plan(bad_utf8) == {}

    # Non-dict extra_args must not crash load_plan or extra_args_to_cli
    bad_extra = tmp_path / "bad_extra.json"
    bad_extra.write_text(json.dumps({"mode": "pretrain", "extra_args": ["not-a-dict"]}), encoding="utf-8")
    loaded = plan_mod.load_plan(bad_extra)
    assert loaded["extra_args"] == {}
    assert plan_mod.extra_args_to_cli({"extra_args": ["bad"], "phase_overrides": "bad"}, phase="stage1") == []


# ---------------------------------------------------------------------------
# 7. data.py: 1 MiB zstd frame boundary, _TmpShardCache prefix, loader gen token
# ---------------------------------------------------------------------------


def test_zstd_decompress_stream_exact_1mib_frame_boundary(tmp_path: Path) -> None:
    import zstandard
    from jax_pretrain.data import _zstd_decompress_stream

    cctx = zstandard.ZstdCompressor(level=1)
    # Construct frame 1 whose compressed bytes end on an exact 1 MiB (1 << 20) boundary
    # by adjusting uncompressed length (incompressible random bytes make compressed size predictable).
    rng = np.random.default_rng(9)
    raw1 = rng.bytes((1 << 20) - 64)
    # Use a skippable frame to pad frame 1 to exact 1 MiB boundary cleanly!
    f1 = cctx.compress(raw1)
    pad_needed = (1 << 20) - len(f1)
    assert pad_needed >= 8
    # Zstd skippable frame: magic 0x184D2A50 (LE) + uint32 payload len + payload
    skip_payload_len = pad_needed - 8
    skippable = (0x184D2A50).to_bytes(4, "little") + skip_payload_len.to_bytes(4, "little") + (b"\x00" * skip_payload_len)
    assert len(f1) + len(skippable) == (1 << 20)

    raw2 = b"second-frame-payload-after-exact-1mib-boundary" * 100
    f2 = cctx.compress(raw2)
    combined = f1 + skippable + f2

    out_buf = io.BytesIO()
    _zstd_decompress_stream(io.BytesIO(combined), out_buf)
    assert out_buf.getvalue() == raw1 + raw2


def test_tmp_shard_cache_preserves_non_prefixed_shards_and_sibling_caches(tmp_path: Path) -> None:
    from jax_pretrain.data import _TmpShardCache

    raw_shard = tmp_path / "train_000.bin"
    raw_tmp = tmp_path / "user_data.tmp"
    raw_shard.write_bytes(b"\x01\x00\x00\x00" * 16)
    raw_tmp.write_bytes(b"keep-me")

    cache1 = _TmpShardCache(tmp_path, max_shards=2)
    assert raw_shard.is_file()
    assert raw_tmp.is_file()

    def write_u32(dst: Path) -> None:
        dst.write_bytes(np.arange(16, dtype=np.uint32).tobytes())

    f1 = cache1.get("shard_a", write_u32)
    assert f1.name.startswith("jxcache_")
    assert f1.is_file()

    # Sibling cache in the same dir must NOT delete cache1's active file or raw_shard
    _cache2 = _TmpShardCache(tmp_path, max_shards=2)
    assert f1.is_file()
    assert raw_shard.is_file()
    assert raw_tmp.is_file()


def test_prefetching_loader_generation_token_blocks_stale_worker(tmp_path: Path) -> None:
    from jax_pretrain.data import PrefetchingDataLoader, SyntheticTokenStream

    stream = SyntheticTokenStream(vocab_size=64, seq_len=8, batch_size=2, seed=5)
    loader = PrefetchingDataLoader(stream, prefetch_batches=2, num_workers=1)
    try:
        b1 = loader.next_batch()
        st1 = loader.state_dict()
        b2 = loader.next_batch()
        # Restore back to st1 and confirm next batch matches b2 exactly
        loader.load_state_dict(st1)
        b2_replay = loader.next_batch()
        assert np.array_equal(b2.input_ids, b2_replay.input_ids)
        assert not np.array_equal(b1.input_ids, b2_replay.input_ids)
    finally:
        loader.close()


# ---------------------------------------------------------------------------
# 8. checkpoint.py: HTTP 404 vs 401/5xx, tar integrity, uploader coalescing
# ---------------------------------------------------------------------------


def test_download_checkpoint_distinguishes_404_vs_auth_and_verifies_tar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import requests
    from jax_pretrain import checkpoint as ckpt

    class _FakeResp:
        def __init__(self, status_code: int, payload: bytes = b"") -> None:
            self.status_code = status_code
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                err = requests.HTTPError(f"HTTP {self.status_code}")
                err.response = self
                raise err

        def iter_content(self, chunk_size: int = 1 << 20):
            if self._payload:
                yield self._payload

    # 1. HTTP 404 -> returns None for --resume auto
    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp(404))
    assert ckpt.download_checkpoint("auto", tmp_path / "d404", backup_url="https://example.com/b") is None

    # 2. HTTP 401/403 -> raises RemoteCheckpointError (never swallowed as None!)
    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp(401))
    with pytest.raises(ckpt.RemoteCheckpointError):
        ckpt.download_checkpoint("auto", tmp_path / "d401", backup_url="https://example.com/b")

    # 3. Corrupt non-tar payload -> raises ValueError and does not leave corrupt file behind
    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp(200, b"<html>not a tar</html>"))
    dst_corrupt = tmp_path / "dcorrupt"
    with pytest.raises(ValueError, match="not a valid tar"):
        ckpt.download_checkpoint("https://example.com/ckpt_latest_jax.tar", dst_corrupt)
    assert not (dst_corrupt / "ckpt_latest_jax.tar").exists()

    # 4. Valid tar with meta.json after one transient 503 retry -> succeeds
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        meta_bytes = json.dumps({"format": "jax_pretrain_checkpoint", "step": 1}).encode("utf-8")
        info = tarfile.TarInfo("meta.json")
        info.size = len(meta_bytes)
        tf.addfile(info, io.BytesIO(meta_bytes))
    valid_tar_bytes = buf.getvalue()

    calls = {"n": 0}

    def flaky_get(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResp(503)
        return _FakeResp(200, valid_tar_bytes)

    monkeypatch.setattr(requests, "get", flaky_get)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    got = ckpt.download_checkpoint("https://example.com/ckpt_latest_jax.tar", tmp_path / "dok")
    assert got is not None and got.is_file()
    assert calls["n"] == 2


def test_async_checkpoint_uploader_coalesces_same_url_and_releases_superseded_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jax_pretrain import checkpoint as ckpt

    gate = threading.Event()
    started_first = threading.Event()
    uploaded: list[tuple[str, str]] = []

    def fake_put(local_path, remote_url, timeout=600):
        name = Path(local_path).name
        uploaded.append((name, remote_url))
        if name == "step1.tar":
            started_first.set()
            gate.wait(timeout=5.0)

    monkeypatch.setattr(ckpt, "_http_put_file", fake_put)

    f1 = tmp_path / "step1.tar"
    f2 = tmp_path / "step2.tar"
    f3 = tmp_path / "step3.tar"
    for f in (f1, f2, f3):
        f.write_bytes(b"x")

    url = "https://example.com/run/ckpt_latest_jax.tar"
    with ckpt.AsyncCheckpointUploader(max_workers=1) as up:
        up.submit(f1, url)
        assert started_first.wait(timeout=5.0)
        # While step1.tar is in-flight, submit step2.tar then step3.tar for the SAME URL:
        # step2.tar must be coalesced away and immediately removed from pending_paths().
        up.submit(f2, url)
        up.submit(f3, url)
        pending = up.pending_paths()
        assert f1.resolve() in pending
        assert f3.resolve() in pending
        assert f2.resolve() not in pending
        gate.set()
        assert up.wait_all(timeout=5.0) is True

    assert [name for name, _ in uploaded] == ["step1.tar", "step3.tar"]


# ---------------------------------------------------------------------------
# 9. bench_g4_turbo FLOPs/MFU & _aux r_min_sup
# ---------------------------------------------------------------------------


def test_bench_g4_turbo_flops_plain_and_v4_quad() -> None:
    from bench_g4_turbo import _estimate_looped_flops_per_token
    from config import get_preset_config

    plain_cfg = get_preset_config("plain_50m")
    v4_cfg = get_preset_config("looped_engram_50m_v4")

    # Plain model must use n_layers (no prelude/core/coda/engram inflation)
    flops_plain_full = _estimate_looped_flops_per_token(plain_cfg, 2048, "full")
    flops_plain_final = _estimate_looped_flops_per_token(plain_cfg, 2048, "final_only")
    assert flops_plain_full == pytest.approx(flops_plain_final)
    # 6 * active_params + attn_flops for ~50M plain transformer should be well under 7e8 FLOPs/tok
    assert 2.0e8 < flops_plain_full < 7.0e8

    # v4 full supervision with r_min_sup=1 supervises 3 exits (not 4), and quad head doubles vocab head FLOPs
    v4_no_quad = get_preset_config("looped_engram_50m_v4", use_quad_rbf_head=False)
    flops_v4_quad = _estimate_looped_flops_per_token(v4_cfg, 2048, "full")
    flops_v4_no_quad = _estimate_looped_flops_per_token(v4_no_quad, 2048, "full")
    assert flops_v4_quad > flops_v4_no_quad


# ---------------------------------------------------------------------------
# 10. scripts/run_v4_post_stage1_5090.sh regression checks
# ---------------------------------------------------------------------------


def test_run_v4_post_stage1_5090_script_fixes() -> None:
    script = (REPO_ROOT / "scripts" / "run_v4_post_stage1_5090.sh").read_text(encoding="utf-8")
    # S3A/S3B_MAX_TOKENS exported for child run_stage3_sft.sh
    assert "export S3A_MAX_TOKENS S3B_MAX_TOKENS" in script
    # Atomic .tmp download with timeouts and retries
    assert "--connect-timeout 30 --max-time 600 --retry 3" in script
    assert 'mv -f "$tmp" "$dest"' in script
    # Recursive HTTP PUT backup with fail-on-zero
    assert "find \"$src_dir\" -type f -name 'ckpt_*.pt' -print0" in script
    assert "curl -fsS -T \"$f\"" in script
    assert "uploaded 0 checkpoint files" in script
    # Wave-0 completion skip and 0-step guard
    assert 'WAVE_${w}_DONE' in script
    assert 'wave_steps" -le 0' in script
    # Single-process multi-loop evals
    assert "--loop-ensemble" in script
    assert "reasoning_loops.json" in script


def test_train_tpu_structural_config_catches_v4_keys_and_param_shape_mismatch(tmp_path: Path) -> None:
    """Structural config guard must catch v4 shape/semantic keys and validate loaded param shapes."""
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import checkpoint as ckpt
        from jax_pretrain import train_tpu

        run_dir = tmp_path / "orig_v4"
        assert train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_100m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
            "--max-steps", "1", "--out-dir", str(run_dir),
            "--eval-every", "0", "--ckpt-every", "0", "--max-wall-mins", "0", "--no-export-pt",
        ]) == 0
        ckpt_tar = run_dir / "ckpt_latest_jax.tar"

        # Shape-changing & semantic v4 keys must all hard-fail on resume.
        for extra_override in (
            "use_powlu=False",
            "use_peri_ln=False",
            "use_canon_ac=False",
            "engram_d_head=8",
            "max_loops=6",
            "default_num_loops=2",
        ):
            with pytest.raises(ValueError, match="structurally mismatches"):
                train_tpu.main([
                    "--synthetic",
                    "--config-variant", "looped_engram_100m_v4",
                    "--override-config", f"{SMALL_V4_OVERRIDE_STR},{extra_override}",
                    "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
                    "--max-steps", "2", "--out-dir", str(tmp_path / f"bad_{extra_override.split('=')[0]}"),
                    "--resume", str(ckpt_tar),
                    "--eval-every", "0", "--ckpt-every", "0", "--max-wall-mins", "0", "--no-export-pt",
                ])

        # Legacy checkpoint omitting a newer v4 key must still detect mismatch against default.
        legacy_cfg = {"use_engram": True}
        cur_cfg = {"use_engram": True, "use_powlu": True}
        mismatches = train_tpu._structural_config_mismatches(legacy_cfg, cur_cfg)
        assert any("use_powlu" in m for m in mismatches)

        # Even with --allow-config-mismatch, parameter key/shape mismatches must fail closed.
        with pytest.raises(ValueError, match="Checkpoint parameters do not match expected model structure"):
            train_tpu.main([
                "--synthetic",
                "--config-variant", "looped_engram_100m_v4",
                "--override-config", f"{SMALL_V4_OVERRIDE_STR},use_peri_ln=False",
                "--allow-config-mismatch",
                "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1",
                "--max-steps", "2", "--out-dir", str(tmp_path / "bad_shape_override"),
                "--resume", str(ckpt_tar),
                "--eval-every", "0", "--ckpt-every", "0", "--max-wall-mins", "0", "--no-export-pt",
            ])

        # Direct strict_reference check on load_jax_checkpoint.
        loaded = ckpt.load_jax_checkpoint(ckpt_tar, load_opt_state=False)
        bad_ref = {k: v for k, v in loaded["params"].items() if "post_attn_norm" not in k}
        with pytest.raises(ValueError, match="unexpected keys"):
            ckpt.load_jax_checkpoint(ckpt_tar, load_opt_state=False, reference_params=bad_ref, strict_reference=True)
    finally:
        _restore_torch_modules(saved)
