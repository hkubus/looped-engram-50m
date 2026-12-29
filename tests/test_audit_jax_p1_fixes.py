"""Regression tests for 2026-12-29 JAX/TPU audit fixes.

Covers:
  - P1-06: JAX `_powlu_m3_gated` custom_vjp subnormal/underflow guard (parity with
    PyTorch `_PowLUM3Fn` at 2^-133, 2^-126, 2^-60, 0.0, 1.0, 4.0 in bf16/fp32,
    0 NaNs/Infs across all 65,280 finite bf16 values, and jit/remat/vmap/scan).
  - P2-108: `kaggle_runner` `mode="pretrain"` wires `PLAN_RUNNER_FIELDS` /
    `plan_to_cli_args` so `data_path`, `backup_url`, `max_wall_mins`, `out_dir`,
    and `stage1_max_tokens` are not dropped.
  - P2-109: `chunked_linear_cross_entropy_jax` and `chunked_quad_rbf_cross_entropy_jax`
    mask OOB targets with `(t_c != ignore_index) & (t_c >= 0) & (t_c < V)`.
  - P2-112: Strict `[defaults] + [plan scalars & extra_args] + [explicit CLI flags]`
    precedence across `kaggle_runner` and `ablate_and_pretrain`.
  - P2-113: Clean stale `metrics.jsonl` / `ckpt_*.tar` before fresh non-resumed
    Phase A candidate runs (and truncate `metrics.jsonl` in `train_tpu`), plus
    graceful handling of wall-timeout candidates (`val_loss=None`) in `select_winner`.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

_TORCH_MODS = ("torch", "torch_xla", "transformers")


def _purge_torch_modules() -> dict[str, Any]:
    saved: dict[str, Any] = {}
    for mod in list(sys.modules):
        if mod.split(".")[0] in _TORCH_MODS:
            saved[mod] = sys.modules.pop(mod)
    return saved


def _restore_torch_modules(saved: dict[str, Any]) -> None:
    sys.modules.update(saved)


# ---------------------------------------------------------------------------
# P1-06: JAX _powlu_m3_gated custom_vjp parity & transform compatibility
# ---------------------------------------------------------------------------


class TestP106PowLUCustomVJP:
    @pytest.mark.parametrize("dtype_name", ["bf16", "fp32"])
    def test_exact_parity_with_pytorch_at_edge_values(self, dtype_name: str) -> None:
        torch = pytest.importorskip("torch")
        from jax_pretrain.model import _powlu_m3_gated
        from model import powlu_m3_gated

        jdt = jnp.bfloat16 if dtype_name == "bf16" else jnp.float32
        tdt = torch.bfloat16 if dtype_name == "bf16" else torch.float32

        vals = [
            2.0**-133,
            2.0**-126,
            2.0**-60,
            0.0,
            1.0,
            4.0,
            -2.0**-133,
            -2.0**-126,
            -1.0,
            -4.0,
        ]
        u_vals = [1.0, 1.5, -0.75, 2.0, 0.5, -1.25, 1.0, 1.0, 0.25, -2.0]

        g_j = jnp.array(vals, dtype=jdt)
        u_j = jnp.array(u_vals, dtype=jdt)

        def loss_fn(g, u):
            return _powlu_m3_gated(g, u).astype(jnp.float32).sum()

        y_j = jax.jit(_powlu_m3_gated)(g_j, u_j)
        dg_j, du_j = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(g_j, u_j)

        g_t = torch.tensor(vals, dtype=tdt, requires_grad=True)
        u_t = torch.tensor(u_vals, dtype=tdt, requires_grad=True)
        y_t = powlu_m3_gated(g_t, u_t)
        y_t.float().sum().backward()

        assert dg_j.dtype == jdt
        assert du_j.dtype == jdt
        assert y_j.dtype == jdt

        y_j_np = np.asarray(y_j.astype(jnp.float32))
        dg_j_np = np.asarray(dg_j.astype(jnp.float32))
        du_j_np = np.asarray(du_j.astype(jnp.float32))
        y_t_np = y_t.detach().float().numpy()
        dg_t_np = g_t.grad.float().numpy()
        du_t_np = u_t.grad.float().numpy()

        assert np.isfinite(y_j_np).all()
        assert np.isfinite(dg_j_np).all()
        assert np.isfinite(du_j_np).all()

        # Specific edge assertions: 2^-133 and 2^-126 must give exact 0.0 grad_g (no NaN, no 0.5)
        assert dg_j_np[0] == 0.0 and dg_t_np[0] == 0.0
        assert dg_j_np[1] == 0.0 and dg_t_np[1] == 0.0
        # 2^-60 must retain its exact non-zero derivative (signed by u_vals[2] = -0.75)
        assert dg_j_np[2] < 0.0 and dg_t_np[2] < 0.0

        atol = 1e-6 if dtype_name == "fp32" else 1e-5
        rtol = 1e-5 if dtype_name == "fp32" else 1e-2
        np.testing.assert_allclose(y_j_np, y_t_np, rtol=rtol, atol=atol)
        np.testing.assert_allclose(dg_j_np, dg_t_np, rtol=rtol, atol=atol)
        np.testing.assert_allclose(du_j_np, du_t_np, rtol=rtol, atol=atol)

    def test_all_65280_finite_bf16_values_zero_nans_and_pytorch_parity(self) -> None:
        torch = pytest.importorskip("torch")
        from jax_pretrain.model import _powlu_m3_gated
        from model import powlu_m3_gated

        bits = np.arange(65536, dtype=np.uint16)
        fin_bits = bits[(bits & 0x7F80) != 0x7F80]
        assert fin_bits.size == 65280

        g_j = jax.lax.bitcast_convert_type(jnp.array(fin_bits, dtype=jnp.uint16), jnp.bfloat16)
        u_j = jnp.ones_like(g_j)
        dg_j, du_j = jax.jit(
            jax.grad(
                lambda g, u: _powlu_m3_gated(g, u).astype(jnp.float32).sum(),
                argnums=(0, 1),
            )
        )(g_j, u_j)

        g_t = torch.from_numpy(fin_bits.view(np.int16)).view(torch.bfloat16).clone().requires_grad_(True)
        u_t = torch.ones_like(g_t, requires_grad=True)
        powlu_m3_gated(g_t, u_t).float().sum().backward()

        dg_j_np = np.asarray(dg_j.astype(jnp.float32))
        du_j_np = np.asarray(du_j.astype(jnp.float32))
        dg_t_np = g_t.grad.float().numpy()
        du_t_np = u_t.grad.float().numpy()

        assert np.isfinite(dg_j_np).all(), "found non-finite grad_g in finite bf16 sweep"
        assert np.isfinite(du_j_np).all(), "found non-finite grad_u in finite bf16 sweep"
        assert np.max(np.abs(dg_j_np - dg_t_np)) < 1e-6
        assert np.max(np.abs(du_j_np - du_t_np)) < 1e-6

    def test_xla_remat_vmap_scan_compatibility(self) -> None:
        from jax_pretrain.model import _powlu_m3_gated

        vals = jnp.array([2.0**-133, 2.0**-126, 2.0**-60, 0.0, 1.0, 4.0], dtype=jnp.bfloat16)
        g_seq = jnp.broadcast_to(vals, (3, 2, 6))  # (steps, batch, dim)
        u_seq = jnp.ones_like(g_seq)

        remat_powlu = jax.checkpoint(_powlu_m3_gated)
        vmap_powlu = jax.vmap(remat_powlu)

        def scan_loss(gs, us):
            def body(carry, xs):
                g_t, u_t = xs
                y = vmap_powlu(g_t, u_t)
                return carry + y.astype(jnp.float32).sum(), None

            total, _ = jax.lax.scan(body, jnp.zeros((), jnp.float32), (gs, us))
            return total

        val, (dg, du) = jax.jit(jax.value_and_grad(scan_loss, argnums=(0, 1)))(g_seq, u_seq)
        assert np.isfinite(float(val))
        assert np.isfinite(np.asarray(dg.astype(jnp.float32))).all()
        assert np.isfinite(np.asarray(du.astype(jnp.float32))).all()
        # Verify exact 0.0 at 2^-133 and 2^-126 through scan + vmap + remat
        np.testing.assert_array_equal(np.asarray(dg[:, :, 0].astype(jnp.float32)), 0.0)
        np.testing.assert_array_equal(np.asarray(dg[:, :, 1].astype(jnp.float32)), 0.0)


# ---------------------------------------------------------------------------
# P2-109: OOB target masking in linear & Quad-RBF JAX cross-entropy
# ---------------------------------------------------------------------------


class TestP2109OOBTargetMasking:
    def test_linear_ce_masks_negative_and_ge_vocab_targets(self) -> None:
        torch = pytest.importorskip("torch")
        from jax_pretrain.losses import chunked_linear_cross_entropy_jax
        from losses import chunked_linear_cross_entropy

        rng = np.random.default_rng(7)
        B, T, D, V = 2, 4, 8, 16
        h_np = rng.normal(size=(B, T, D)).astype(np.float32)
        w_np = rng.normal(size=(V, D)).astype(np.float32)
        b_np = rng.normal(size=(V,)).astype(np.float32)

        t_ref = np.array([[1, -100, 5, -100], [3, -100, 0, -100]], dtype=np.int32)
        t_oob = np.array([[1, -1, 5, V], [3, -999, 0, V + 42]], dtype=np.int32)

        h_j = jnp.array(h_np)
        w_j = jnp.array(w_np)
        b_j = jnp.array(b_np)

        def fn(h, w, b, t):
            return chunked_linear_cross_entropy_jax(
                h, w, t, vocab_bias=b, chunk_size=4, z_loss_weight=1e-4, compute_dtype=jnp.float32
            )

        loss_ref, grads_ref = jax.value_and_grad(fn, argnums=(0, 1, 2))(h_j, w_j, b_j, jnp.array(t_ref))
        loss_oob, grads_oob = jax.value_and_grad(fn, argnums=(0, 1, 2))(h_j, w_j, b_j, jnp.array(t_oob))

        assert float(loss_oob) == pytest.approx(float(loss_ref), rel=1e-6, abs=1e-6)
        for gr, go in zip(grads_ref, grads_oob):
            np.testing.assert_allclose(np.asarray(go), np.asarray(gr), rtol=1e-5, atol=1e-6)

        # Cross-check against PyTorch chunked_linear_cross_entropy
        pt_loss_ref = chunked_linear_cross_entropy(
            torch.tensor(h_np),
            torch.tensor(w_np),
            torch.tensor(t_ref, dtype=torch.long),
            bias=torch.tensor(b_np),
            chunk_size=4,
            z_loss_weight=1e-4,
        )
        assert float(loss_oob) == pytest.approx(float(pt_loss_ref), rel=1e-5, abs=1e-5)

    def test_quad_rbf_ce_masks_negative_and_ge_vocab_targets(self) -> None:
        from jax_pretrain.losses import chunked_quad_rbf_cross_entropy_jax

        rng = np.random.default_rng(11)
        B, T, D, V = 2, 4, 8, 16
        h_j = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
        q_j = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
        w_j = jnp.array(rng.normal(size=(V, D)).astype(np.float32))
        b_j = jnp.array(rng.normal(size=(V,)).astype(np.float32))
        c_det = jnp.array(0.25, dtype=jnp.float32)

        t_ref = jnp.array([[2, -100, 7, -100], [4, -100, 0, -100]], dtype=jnp.int32)
        t_oob = jnp.array([[2, -1, 7, V], [4, -5, 0, V + 99]], dtype=jnp.int32)

        def fn(h, q, w, c, b, t):
            return chunked_quad_rbf_cross_entropy_jax(
                h, q, w, c, t, vocab_bias=b, chunk_size=4, z_loss_weight=1e-4, compute_dtype=jnp.float32
            )

        loss_ref, grads_ref = jax.value_and_grad(fn, argnums=(0, 1, 2, 3, 4))(
            h_j, q_j, w_j, c_det, b_j, t_ref
        )
        loss_oob, grads_oob = jax.value_and_grad(fn, argnums=(0, 1, 2, 3, 4))(
            h_j, q_j, w_j, c_det, b_j, t_oob
        )

        assert float(loss_oob) == pytest.approx(float(loss_ref), rel=1e-6, abs=1e-6)
        for gr, go in zip(grads_ref, grads_oob):
            np.testing.assert_allclose(np.asarray(go), np.asarray(gr), rtol=1e-5, atol=1e-6)

    def test_all_oob_targets_return_zero_with_finite_grads(self) -> None:
        from jax_pretrain.losses import (
            chunked_linear_cross_entropy_jax,
            chunked_quad_rbf_cross_entropy_jax,
        )

        B, T, D, V = 1, 3, 4, 8
        h = jnp.ones((B, T, D), dtype=jnp.float32)
        q = jnp.ones((B, T, D), dtype=jnp.float32)
        w = jnp.ones((V, D), dtype=jnp.float32)
        c = jnp.array(0.5, dtype=jnp.float32)
        t_oob = jnp.array([[-1, V, V + 3]], dtype=jnp.int32)

        lin_loss, lin_g = jax.value_and_grad(
            lambda x: chunked_linear_cross_entropy_jax(x, w, t_oob, compute_dtype=jnp.float32)
        )(h)
        quad_loss, quad_g = jax.value_and_grad(
            lambda x: chunked_quad_rbf_cross_entropy_jax(x, q, w, c, t_oob, compute_dtype=jnp.float32)
        )(h)
        assert float(lin_loss) == 0.0
        assert float(quad_loss) == 0.0
        assert np.isfinite(np.asarray(lin_g)).all()
        assert np.isfinite(np.asarray(quad_g)).all()


# ---------------------------------------------------------------------------
# P2-108 & P2-112: Plan wiring in mode="pretrain" & CLI > plan > defaults
# ---------------------------------------------------------------------------


def _patch_kaggle_runner_side_effects(monkeypatch: pytest.MonkeyPatch, plan: dict[str, Any]) -> None:
    from jax_pretrain import kaggle_runner as kr
    from jax_pretrain import plan as plan_mod

    monkeypatch.setattr(plan_mod, "load_plan", lambda _p=None: dict(plan))
    monkeypatch.setattr(kr, "load_kaggle_secrets", lambda: [])
    monkeypatch.setattr(kr, "ensure_dependencies", lambda export_pt=True: [])
    monkeypatch.setattr(kr, "print_tpu_diagnostics", lambda: None)
    monkeypatch.delenv("JAX_PRETRAIN_DATA_PATH", raising=False)
    monkeypatch.delenv("JAX_PRETRAIN_BACKUP_URL", raising=False)


class TestP2108AndP2112PlanAndPrecedence:
    def test_plan_runner_fields_maps_all_pretrain_scalars(self) -> None:
        from jax_pretrain import plan as plan_mod

        plan = {
            "data_path": "https://cp.hkub.us/le50m/manifest.json",
            "backup_url": "https://cp.hkub.us/le50m/custom_s1",
            "max_wall_mins": 420.0,
            "out_dir": "/tmp/custom_out",
            "stage1_max_tokens": 12_345_678,
        }
        cli = plan_mod.scalar_args_to_cli(plan, fields=plan_mod.PLAN_RUNNER_FIELDS)
        assert cli[cli.index("--data-path") + 1] == "https://cp.hkub.us/le50m/manifest.json"
        assert cli[cli.index("--backup-url") + 1] == "https://cp.hkub.us/le50m/custom_s1"
        assert cli[cli.index("--max-wall-mins") + 1] == "420.0"
        assert cli[cli.index("--out-dir") + 1] == "/tmp/custom_out"
        assert cli[cli.index("--max-tokens") + 1] == "12345678"

    def test_kaggle_runner_pretrain_mode_wires_plan_fields_without_cli_data_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from jax_pretrain import kaggle_runner as kr
        from jax_pretrain import train_tpu

        plan = {
            "version": 1,
            "mode": "pretrain",
            "stage1_variant": "looped_engram_100m_v4",
            "data_path": "https://cp.hkub.us/le50m/manifest.json",
            "backup_url": "https://cp.hkub.us/le50m/plan_s1",
            "max_wall_mins": 480.0,
            "out_dir": "/tmp/plan_stage1",
            "stage1_max_tokens": 9_876_543,
            "extra_args": {"grad-accum": 4, "export-pt": False},
        }
        _patch_kaggle_runner_side_effects(monkeypatch, plan)

        captured: list[list[str]] = []
        monkeypatch.setattr(train_tpu, "main", lambda argv: (captured.append(list(argv)), 0)[1])

        rc = kr.run_kaggle_session([])
        assert rc == 0
        assert len(captured) == 1
        parsed = train_tpu.build_parser().parse_args(captured[0])
        assert parsed.data_path == "https://cp.hkub.us/le50m/manifest.json"
        assert parsed.backup_url == "https://cp.hkub.us/le50m/plan_s1"
        assert parsed.max_wall_mins == pytest.approx(480.0)
        assert parsed.out_dir == "/tmp/plan_stage1"
        assert parsed.max_tokens == 9_876_543
        assert parsed.grad_accum == 4
        assert parsed.export_pt is False

    def test_kaggle_runner_pretrain_mode_supports_orchestrator_alias_fields(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from jax_pretrain import kaggle_runner as kr
        from jax_pretrain import train_tpu

        plan = {
            "version": 1,
            "mode": "pretrain",
            "data_path": "https://cp.hkub.us/le50m/manifest.json",
            "stage1_backup_url": "https://cp.hkub.us/le50m/s1_alias",
            "max_wall_minutes": 515.0,
            "stage1_max_tokens": 20_000_000_000,
        }
        _patch_kaggle_runner_side_effects(monkeypatch, plan)

        captured: list[list[str]] = []
        monkeypatch.setattr(train_tpu, "main", lambda argv: (captured.append(list(argv)), 0)[1])

        assert kr.run_kaggle_session([]) == 0
        parsed = train_tpu.build_parser().parse_args(captured[0])
        assert parsed.data_path == "https://cp.hkub.us/le50m/manifest.json"
        assert parsed.backup_url == "https://cp.hkub.us/le50m/s1_alias"
        assert parsed.max_wall_mins == pytest.approx(515.0)
        assert parsed.max_tokens == 20_000_000_000

    def test_kaggle_runner_pretrain_explicit_cli_beats_plan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from jax_pretrain import kaggle_runner as kr
        from jax_pretrain import train_tpu

        plan = {
            "version": 1,
            "mode": "pretrain",
            "data_path": "https://plan/manifest.json",
            "backup_url": "https://plan/backup",
            "max_wall_mins": 480.0,
            "out_dir": "/tmp/plan_out",
            "stage1_max_tokens": 9_000_000,
            "extra_args": {"grad-accum": 8, "export-pt": True},
        }
        _patch_kaggle_runner_side_effects(monkeypatch, plan)

        captured: list[list[str]] = []
        monkeypatch.setattr(train_tpu, "main", lambda argv: (captured.append(list(argv)), 0)[1])

        rc = kr.run_kaggle_session([
            "--data-path", "/cli/data.bin",
            "--max-wall-mins", "120",
            "--no-export-pt",
            "--grad-accum", "2",
            "--max-tokens", "5000",
        ])
        assert rc == 0
        parsed = train_tpu.build_parser().parse_args(captured[0])
        assert parsed.data_path == "/cli/data.bin"
        assert parsed.max_wall_mins == pytest.approx(120.0)
        assert parsed.export_pt is False
        assert parsed.grad_accum == 2
        assert parsed.max_tokens == 5000
        # Unspecified CLI fields still come from plan (not runner defaults)
        assert parsed.backup_url == "https://plan/backup"
        assert parsed.out_dir == "/tmp/plan_out"

    def test_kaggle_runner_ablate_mode_does_not_clobber_plan_with_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from jax_pretrain import ablate_and_pretrain as ap
        from jax_pretrain import kaggle_runner as kr

        plan = {
            "version": 1,
            "mode": "ablate-and-pretrain",
            "data_path": "https://plan/manifest.json",
            "stage1_backup_url": "https://plan/s1",
            "max_wall_minutes": 515.0,
            "out_dir": "/tmp/plan_ablate",
            "extra_args": {"export-pt": False, "grad-accum": 4},
        }
        _patch_kaggle_runner_side_effects(monkeypatch, plan)

        captured_ab_fwd: list[list[str]] = []
        monkeypatch.setattr(ap, "main", lambda argv: (captured_ab_fwd.append(list(argv)), 0)[1])

        assert kr.run_kaggle_session([]) == 0
        # No runner defaults leaked into ab_fwd!
        assert captured_ab_fwd == [[]]

        # Explicit CLI flags ARE forwarded and win over plan
        assert kr.run_kaggle_session(["--no-export-pt", "--max-wall-mins", "200", "--grad-accum", "2"]) == 0
        assert "--no-export-pt" in captured_ab_fwd[1]
        assert "--max-wall-minutes" in captured_ab_fwd[1]
        assert "200.0" in captured_ab_fwd[1]
        assert "--grad-accum" in captured_ab_fwd[1]
        assert "2" in captured_ab_fwd[1]

    def test_ablate_and_pretrain_explicit_cli_beats_plan_extra_args(
        self, tmp_path: Path
    ) -> None:
        from jax_pretrain import ablate_and_pretrain as ap
        from jax_pretrain import train_tpu

        plan = {
            "version": 1,
            "mode": "ablate-and-pretrain",
            "candidate_variants": ["looped_engram_100m_v4"],
            "stage1_variant": "looped_engram_100m_v4",
            "tie_break_preferred": "looped_engram_100m_v4",
            "max_wall_minutes": 515.0,
            "extra_args": {
                "grad-accum": 8,
                "export-pt": True,
                "engram-lazy-lion": True,
            },
            "phase_overrides": {
                "ablation": {"extra_args": {"decay-frac": 0.0}},
                "stage1": {"extra_args": {}},
            },
        }

        calls: list[list[str]] = []

        def fake_train(argv: list[str]) -> int:
            calls.append(list(argv))
            out_dir = Path(argv[argv.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            if "--resume" not in argv:
                (out_dir / "metrics.jsonl").write_text(
                    json.dumps({"step": 2, "tokens_seen": 256, "loss": 4.0, "tok_per_s": 50_000.0})
                    + "\n"
                    + json.dumps({"step": 2, "tokens_seen": 256, "val_loss": 3.5, "val_ppl": math.exp(3.5)})
                    + "\n",
                    encoding="utf-8",
                )
                (out_dir / "ckpt_latest_jax.tar").write_bytes(b"ckpt")
            return 0

        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(tmp_path / "run"),
                "--ablation-steps", "2",
                "--no-export-pt",
                "--grad-accum", "4",
            ],
            train_fn=fake_train,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: None,
            plan=plan,
        )
        assert rc == 0
        assert len(calls) == 2  # Phase A + Phase C

        for call_argv in calls:
            parsed = train_tpu.build_parser().parse_args(call_argv)
            # Explicit CLI flags beat plan extra_args!
            assert parsed.export_pt is False
            assert parsed.grad_accum == 4
            # Non-overridden plan extra_args still take effect!
            assert parsed.engram_lazy_lion is True


# ---------------------------------------------------------------------------
# P2-113: Stale candidate cleanup & timeout candidate handling
# ---------------------------------------------------------------------------


class TestP2113StaleCleanupAndTimeoutCandidates:
    def test_phase_a_cleans_stale_metrics_and_ckpts_on_fresh_run(self, tmp_path: Path) -> None:
        from jax_pretrain import ablate_and_pretrain as ap

        run_dir = tmp_path / "run"
        stale_cand = run_dir / "ablation" / "looped_engram_100m_v4"
        stale_cand.mkdir(parents=True, exist_ok=True)
        (stale_cand / "metrics.jsonl").write_text(
            json.dumps({"step": 999, "tokens_seen": 999999, "val_loss": 0.01}) + "\n",
            encoding="utf-8",
        )
        (stale_cand / "ckpt_latest_jax.tar").write_bytes(b"stale-ckpt")
        (stale_cand / "ckpt_step_500.tar").write_bytes(b"stale-ckpt-2")

        saw_clean_dir = {"ok": False}

        def fake_train(argv: list[str]) -> int:
            out_dir = Path(argv[argv.index("--out-dir") + 1])
            if "--resume" not in argv:
                assert not (out_dir / "metrics.jsonl").exists()
                assert list(out_dir.glob("ckpt_*")) == []
                saw_clean_dir["ok"] = True
                (out_dir / "metrics.jsonl").write_text(
                    json.dumps({"step": 5, "tokens_seen": 500, "loss": 4.2, "tok_per_s": 80_000.0})
                    + "\n"
                    + json.dumps({"step": 5, "tokens_seen": 500, "val_loss": 3.7, "val_ppl": math.exp(3.7)})
                    + "\n",
                    encoding="utf-8",
                )
                (out_dir / "ckpt_latest_jax.tar").write_bytes(b"fresh-ckpt")
            return 0

        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(run_dir),
                "--ablation-steps", "5",
                "--max-wall-minutes", "515",
            ],
            train_fn=fake_train,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: None,
            plan={"candidate_variants": ["looped_engram_100m_v4"], "tie_break_preferred": "looped_engram_100m_v4"},
        )
        assert rc == 0
        assert saw_clean_dir["ok"] is True
        winner = json.loads((run_dir / "stage1" / "winner.json").read_text(encoding="utf-8"))
        # Must reflect fresh run (3.7), NOT stale 0.01
        assert winner["winner_val_loss"] == pytest.approx(3.7)
        assert (run_dir / "stage1" / "ckpt_latest_jax.tar").read_bytes() == b"fresh-ckpt"

    def test_select_winner_handles_timeout_candidates_gracefully(self) -> None:
        from jax_pretrain import ablate_and_pretrain as ap

        # Single timeout candidate with train_loss & checkpoint
        res_single = ap.select_winner([
            {
                "variant": "looped_engram_100m_v4",
                "exit_code": 0,
                "val_loss": None,
                "train_loss": 3.85,
                "tok_per_s": 90_000.0,
                "steps": 400,
                "tokens_seen": 40_000_000,
                "checkpoint_path": "/tmp/ckpt_latest_jax.tar",
            }
        ])
        assert res_single["chosen_arch"] == "looped_engram_100m_v4"
        assert res_single["winner_val_loss"] is None
        assert res_single["winner_train_loss"] == pytest.approx(3.85)
        assert res_single["selection_reason"] == "timeout_fallback_train_loss"

        # Two timeout candidates: lower finite train_loss wins
        res_pair = ap.select_winner([
            {
                "variant": "looped_engram_100m_v2b",
                "exit_code": 0,
                "val_loss": None,
                "train_loss": 4.10,
                "tok_per_s": 100_000.0,
                "steps": 300,
                "tokens_seen": 30_000_000,
                "checkpoint_path": "/tmp/v2b.tar",
            },
            {
                "variant": "looped_engram_100m_v2c",
                "exit_code": 0,
                "val_loss": None,
                "train_loss": 3.75,
                "tok_per_s": 95_000.0,
                "steps": 290,
                "tokens_seen": 29_000_000,
                "checkpoint_path": "/tmp/v2c.tar",
            },
        ])
        assert res_pair["chosen_arch"] == "looped_engram_100m_v2c"
        assert res_pair["winner_val_loss"] is None
        assert res_pair["winner_train_loss"] == pytest.approx(3.75)

        # Timeout candidate without train_loss but with progress + checkpoint still works
        res_ckpt_only = ap.select_winner([
            {
                "variant": "looped_engram_100m_v4",
                "exit_code": 0,
                "val_loss": None,
                "tok_per_s": None,
                "steps": 50,
                "tokens_seen": 5000,
                "checkpoint_path": "/tmp/ckpt_latest_jax.tar",
            }
        ])
        assert res_ckpt_only["chosen_arch"] == "looped_engram_100m_v4"
        assert res_ckpt_only["selection_reason"] == "timeout_fallback_checkpoint"

        # If another candidate DID finish eval, normal val_loss selection still wins
        res_mixed = ap.select_winner([
            {
                "variant": "looped_engram_100m_v2b",
                "exit_code": 0,
                "val_loss": None,
                "train_loss": 2.0,
                "steps": 100,
                "tokens_seen": 10000,
                "checkpoint_path": "/tmp/v2b.tar",
            },
            {
                "variant": "looped_engram_100m_v2c",
                "exit_code": 0,
                "val_loss": 3.5,
                "train_loss": 3.4,
                "steps": 200,
                "tokens_seen": 20000,
                "checkpoint_path": "/tmp/v2c.tar",
            },
        ])
        assert res_mixed["chosen_arch"] == "looped_engram_100m_v2c"
        assert res_mixed["winner_val_loss"] == pytest.approx(3.5)

        # Non-zero exit / budget-exhausted (rc=124, 0 steps, no ckpt) still raises
        with pytest.raises(RuntimeError, match="No valid ablation candidates"):
            ap.select_winner([
                {
                    "variant": "looped_engram_100m_v4",
                    "exit_code": 124,
                    "val_loss": None,
                    "steps": 0,
                    "tokens_seen": 0,
                    "checkpoint_path": None,
                }
            ])

    def test_end_to_end_timeout_candidate_does_not_abort_session(self, tmp_path: Path) -> None:
        from jax_pretrain import ablate_and_pretrain as ap

        calls: list[list[str]] = []

        def fake_train(argv: list[str]) -> int:
            calls.append(list(argv))
            out_dir = Path(argv[argv.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            if "--resume" not in argv:
                # Simulated wall-clock timeout: rc=0, train metrics + checkpoint, NO val_loss
                (out_dir / "metrics.jsonl").write_text(
                    json.dumps({"step": 1, "tokens_seen": 128, "loss": 5.0, "tok_per_s": 40_000.0})
                    + "\n"
                    + json.dumps({"step": 4, "tokens_seen": 512, "loss": 3.9, "tok_per_s": 60_000.0})
                    + "\n",
                    encoding="utf-8",
                )
                (out_dir / "ckpt_latest_jax.tar").write_bytes(b"timeout-ckpt")
            return 0

        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(tmp_path / "run"),
                "--ablation-steps", "10",
                "--max-wall-minutes", "515",
            ],
            train_fn=fake_train,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: None,
            plan={"candidate_variants": ["looped_engram_100m_v4"], "tie_break_preferred": "looped_engram_100m_v4"},
        )
        assert rc == 0
        assert len(calls) == 2  # Phase A timeout + Phase C continuation
        winner = json.loads((tmp_path / "run" / "stage1" / "winner.json").read_text(encoding="utf-8"))
        assert winner["chosen_arch"] == "looped_engram_100m_v4"
        assert winner["winner_val_loss"] is None
        assert winner["winner_train_loss"] == pytest.approx(3.9)

    def test_train_tpu_truncates_stale_metrics_on_fresh_run(self, tmp_path: Path) -> None:
        saved = _purge_torch_modules()
        try:
            from jax_pretrain import train_tpu

            stale_metrics = tmp_path / "metrics.jsonl"
            stale_metrics.write_text(
                json.dumps({"step": 999, "tokens_seen": 999999, "loss": 0.123, "val_loss": 0.123}) + "\n",
                encoding="utf-8",
            )
            override = (
                "dim=64,n_heads=2,n_kv_heads=1,d_ff=128,d_emb=16,"
                "n_prelude_layers=1,n_core_layers=1,n_coda_layers=1,"
                "default_num_loops=2,max_loops=4,vocab_size=128,max_seq_len=64,"
                "eot_token_id=127,nope_layer_indices=(),engram_core_layer_idx=0,"
                "engram_2gram_primes=(17,19),engram_3gram_primes=(23,29)"
            )
            rc = train_tpu.main([
                "--synthetic",
                "--config-variant", "looped_engram_100m_v4",
                "--override-config", override,
                "--seq-len", "32",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--max-steps", "1",
                "--out-dir", str(tmp_path),
                "--log-every", "1",
                "--eval-every", "0",
                "--ckpt-every", "0",
                "--max-wall-mins", "0",
                "--no-export-pt",
            ])
            assert rc == 0
            lines = [json.loads(ln) for ln in stale_metrics.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1
            assert lines[0]["step"] == 1
        finally:
            _restore_torch_modules(saved)
