"""Unit tests for jax_pretrain.ablate_and_pretrain and kaggle_runner wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from jax_pretrain import ablate_and_pretrain as ap
from jax_pretrain import kaggle_runner as kr

# Explicit v2b/v2c plan for tests that exercise the two-candidate orchestration
# flow (the repo default plan now targets v4 with a single candidate).
V2_PLAN: dict[str, Any] = {
    "version": 1,
    "mode": "ablate-and-pretrain",
    "candidate_variants": ["looped_engram_100m_v2b", "looped_engram_100m_v2c"],
    "stage1_variant": "looped_engram_100m_v2b",
    "tie_break_preferred": "looped_engram_100m_v2b",
    "ablation_backup_url": "https://cp.hkub.us/le50m/kairo100m_v2_ablation",
    "stage1_backup_url": "https://cp.hkub.us/le50m/kairo100m_v2_stage1",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cand(
    variant: str,
    val_loss: Any = 3.5,
    exit_code: int = 0,
    tok_per_s: Any = 100_000.0,
    steps: int = 100,
    tokens_seen: int = 200_000_000,
    ckpt_path: str | None = "/tmp/ckpt_latest_jax.tar",
) -> dict[str, Any]:
    return {
        "variant": variant,
        "exit_code": exit_code,
        "val_loss": val_loss,
        "tok_per_s": tok_per_s,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "checkpoint_path": ckpt_path,
    }


def _write_fake_run(out_dir: Path, *, val_loss: float, tok_per_s: float, step: int = 10, tokens: int = 1024) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"step": 1, "tokens_seen": tokens // 2, "loss": 5.0, "tok_per_s": tok_per_s * 0.5}),
        json.dumps({"step": step, "tokens_seen": tokens, "loss": 4.0, "tok_per_s": tok_per_s}),
        json.dumps({"step": step, "tokens_seen": tokens, "val_loss": val_loss, "val_ppl": math.exp(min(val_loss, 50.0))}),
    ]
    (out_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "ckpt_latest_jax.tar").write_bytes(b"fake-ckpt-bytes")


# ---------------------------------------------------------------------------
# Winner selection
# ---------------------------------------------------------------------------


class TestSelectWinner:
    def test_v2c_wins_on_lower_val_loss(self) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2b", val_loss=3.42, tok_per_s=120_000),
            _cand("looped_engram_100m_v2c", val_loss=3.35, tok_per_s=110_000),
        ])
        assert res["chosen_arch"] == "looped_engram_100m_v2c"
        assert res["winner_val_loss"] == pytest.approx(3.35)
        assert res["selection_reason"] == "lowest_val_loss"
        assert res["rejected"] == []

    def test_v2b_wins_on_lower_val_loss(self) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2b", val_loss=3.10, tok_per_s=100_000),
            _cand("looped_engram_100m_v2c", val_loss=3.20, tok_per_s=150_000),
        ])
        assert res["chosen_arch"] == "looped_engram_100m_v2b"
        assert res["winner_val_loss"] == pytest.approx(3.10)

    @pytest.mark.parametrize("bad_loss", [float("nan"), float("inf"), float("-inf"), None, "nan", True])
    def test_rejects_non_finite_val_loss(self, bad_loss: Any) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2b", val_loss=bad_loss),
            _cand("looped_engram_100m_v2c", val_loss=3.80),
        ])
        assert res["chosen_arch"] == "looped_engram_100m_v2c"
        assert res["selection_reason"] == "only_valid_candidate"
        assert len(res["rejected"]) == 1
        assert "looped_engram_100m_v2b" in res["rejected"][0]

    def test_rejects_failed_exit_code_even_with_lower_loss(self) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2b", val_loss=2.99, exit_code=1),
            _cand("looped_engram_100m_v2c", val_loss=3.50, exit_code=0),
        ])
        assert res["chosen_arch"] == "looped_engram_100m_v2c"
        assert res["selection_reason"] == "only_valid_candidate"
        assert any("exit_code=1" in r for r in res["rejected"])

    def test_tie_break_by_higher_tok_per_s(self) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2b", val_loss=3.50, tok_per_s=100_000.0),
            _cand("looped_engram_100m_v2c", val_loss=3.50, tok_per_s=125_000.0),
        ])
        assert res["chosen_arch"] == "looped_engram_100m_v2c"
        assert res["selection_reason"] == "tie_break_higher_tok_per_s"

    def test_tie_break_prefers_v2b_when_loss_and_tps_equal(self) -> None:
        res = ap.select_winner([
            _cand("looped_engram_100m_v2c", val_loss=3.50, tok_per_s=100_000.0),
            _cand("looped_engram_100m_v2b", val_loss=3.50, tok_per_s=100_000.0),
        ], preferred_tie_break="looped_engram_100m_v2b")
        assert res["chosen_arch"] == "looped_engram_100m_v2b"
        assert res["selection_reason"] == "tie_break_preferred_looped_engram_100m_v2b"

    def test_raises_when_all_candidates_invalid(self) -> None:
        with pytest.raises(RuntimeError, match="No valid ablation candidates"):
            ap.select_winner([
                _cand("looped_engram_100m_v2b", val_loss=float("nan")),
                _cand("looped_engram_100m_v2c", val_loss=3.2, exit_code=2),
            ])


# ---------------------------------------------------------------------------
# Wall-clock budget math
# ---------------------------------------------------------------------------


class TestWallClockBudget:
    def test_remaining_wall_minutes_normal(self) -> None:
        assert ap.remaining_wall_minutes(100.0, 515.0, now=100.0 + 60.0 * 115.0) == pytest.approx(400.0)

    def test_remaining_wall_minutes_clamps_to_zero(self) -> None:
        assert ap.remaining_wall_minutes(0.0, 515.0, now=60.0 * 600.0) == 0.0

    def test_remaining_wall_minutes_disabled_when_nonpositive(self) -> None:
        assert ap.remaining_wall_minutes(0.0, 0.0, now=10.0) == 0.0

    def test_compute_phase_wall_budget_reserves_margin(self) -> None:
        assert ap.compute_phase_wall_budget(100.0, reserve_mins=10.0, min_budget_mins=5.0) == pytest.approx(90.0)
        assert ap.compute_phase_wall_budget(12.0, reserve_mins=10.0, min_budget_mins=5.0) == 0.0
        assert ap.compute_phase_wall_budget(5.0, reserve_mins=10.0, min_budget_mins=1.0) == 0.0


# ---------------------------------------------------------------------------
# Arg builders
# ---------------------------------------------------------------------------


class TestArgBuilders:
    def test_ablation_args_disable_decay_and_match_eval_step(self, tmp_path: Path) -> None:
        args = ap.build_parser().parse_args([
            "--data-path", "https://cp.hkub.us/le50m/manifest.json",
            "--seed", "123",
            "--batch-size", "8",
            "--seq-len", "2048",
            "--grad-accum", "8",
            "--shard-engram",
        ])
        v2b = ap.build_ablation_train_args(
            args,
            variant="looped_engram_100m_v2b",
            out_dir=tmp_path / "v2b",
            ablation_steps=1526,
            backup_url="https://cp.hkub.us/le50m/kairo100m_v2_ablation",
            max_wall_mins=490.0,
        )
        v2c = ap.build_ablation_train_args(
            args,
            variant="looped_engram_100m_v2c",
            out_dir=tmp_path / "v2c",
            ablation_steps=1526,
            backup_url="https://cp.hkub.us/le50m/kairo100m_v2_ablation",
            max_wall_mins=470.0,
        )
        assert v2b[v2b.index("--decay-frac") + 1] == "0.0"
        assert v2b[v2b.index("--lr-schedule") + 1] == "wsd"
        # D1: eval-every capped at min(250, ablation_steps)
        assert v2b[v2b.index("--eval-every") + 1] == "250"
        assert v2b[v2b.index("--seed") + 1] == v2c[v2c.index("--seed") + 1] == "123"
        assert v2b[v2b.index("--data-path") + 1] == v2c[v2c.index("--data-path") + 1]
        assert v2b[v2b.index("--backup-url") + 1].endswith("/looped_engram_100m_v2b")
        assert v2c[v2c.index("--backup-url") + 1].endswith("/looped_engram_100m_v2c")
        assert "--shard-engram" in v2b

    def test_stage1_args_carry_resume_and_backup_url(self, tmp_path: Path) -> None:
        args = ap.build_parser().parse_args([
            "--data-path", "https://cp.hkub.us/le50m/manifest.json",
            "--stage1-max-tokens", "20000000000",
        ])
        s1 = ap.build_stage1_train_args(
            args,
            variant="looped_engram_100m_v2c",
            out_dir=tmp_path / "stage1",
            resume_target="/kaggle/working/stage1/ckpt_latest_jax.tar",
            backup_url="https://cp.hkub.us/le50m/kairo100m_v2_stage1/",
            max_wall_mins=400.25,
        )
        assert s1[s1.index("--config-variant") + 1] == "looped_engram_100m_v2c"
        assert s1[s1.index("--resume") + 1] == "/kaggle/working/stage1/ckpt_latest_jax.tar"
        assert s1[s1.index("--backup-url") + 1] == "https://cp.hkub.us/le50m/kairo100m_v2_stage1"
        assert s1[s1.index("--max-wall-mins") + 1] == "400.25"
        assert s1[s1.index("--max-tokens") + 1] == "20000000000"


# ---------------------------------------------------------------------------
# Idempotent resume detection
# ---------------------------------------------------------------------------


class TestExistingStage1State:
    def test_detects_local_winner_and_checkpoint(self, tmp_path: Path) -> None:
        s1 = tmp_path / "stage1"
        s1.mkdir()
        (s1 / "winner.json").write_text(json.dumps({"chosen_arch": "looped_engram_100m_v2b"}), encoding="utf-8")
        (s1 / "ckpt_latest_jax.tar").write_bytes(b"ckpt")

        state = ap.check_existing_stage1_state(
            s1,
            "https://cp.hkub.us/le50m/kairo100m_v2_stage1",
            fetch_json_fn=lambda _u: None,
            remote_exists_fn=lambda _u: False,
        )
        assert state is not None
        assert state["source"] == "local"
        assert state["winner"]["chosen_arch"] == "looped_engram_100m_v2b"
        assert state["resume_target"].endswith("ckpt_latest_jax.tar")

    def test_detects_remote_winner_and_checkpoint(self, tmp_path: Path) -> None:
        s1 = tmp_path / "stage1"
        s1.mkdir()
        remote_url = "https://cp.hkub.us/le50m/kairo100m_v2_stage1"

        state = ap.check_existing_stage1_state(
            s1,
            remote_url,
            fetch_json_fn=lambda u: {"chosen_arch": "looped_engram_100m_v2c"} if u.endswith("/winner.json") else None,
            remote_exists_fn=lambda u: u.endswith("/ckpt_latest_jax.tar"),
        )
        assert state is not None
        assert state["source"] == "remote"
        assert state["winner"]["chosen_arch"] == "looped_engram_100m_v2c"
        assert state["resume_target"] == f"{remote_url}/ckpt_latest_jax.tar"

    def test_returns_none_when_winner_exists_without_checkpoint(self, tmp_path: Path) -> None:
        s1 = tmp_path / "stage1"
        s1.mkdir()
        state = ap.check_existing_stage1_state(
            s1,
            "https://cp.hkub.us/le50m/kairo100m_v2_stage1",
            fetch_json_fn=lambda _u: {"chosen_arch": "looped_engram_100m_v2b"},
            remote_exists_fn=lambda _u: False,
        )
        assert state is None


# ---------------------------------------------------------------------------
# End-to-end orchestration (mocked train_fn & upload_fn)
# ---------------------------------------------------------------------------


class TestEndToEndOrchestration:
    def test_fresh_session_runs_ablation_picks_winner_uploads_and_continues(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        uploads: list[tuple[str, str]] = []

        def fake_train(argv: list[str]) -> int:
            calls.append(list(argv))
            variant = argv[argv.index("--config-variant") + 1]
            out_dir = Path(argv[argv.index("--out-dir") + 1])
            if "--resume" not in argv:
                # Phase A ablation
                vl = 3.60 if variant == "looped_engram_100m_v2b" else 3.40
                tps = 110_000.0 if variant == "looped_engram_100m_v2b" else 115_000.0
                _write_fake_run(out_dir, val_loss=vl, tok_per_s=tps, step=10, tokens=2048)
            return 0

        def fake_upload(local_path: Path, remote_url: str) -> bool:
            uploads.append((local_path.name, remote_url))
            return True

        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(tmp_path / "run"),
                "--ablation-steps", "10",
                "--max-wall-minutes", "515",
            ],
            train_fn=fake_train,
            upload_fn=fake_upload,
            check_existing_fn=lambda *_a, **_k: None,
            plan=V2_PLAN,
        )
        assert rc == 0
        assert len(calls) == 3  # v2b, v2c, stage1 continuation
        assert calls[0][calls[0].index("--config-variant") + 1] == "looped_engram_100m_v2b"
        assert calls[1][calls[1].index("--config-variant") + 1] == "looped_engram_100m_v2c"
        assert calls[2][calls[2].index("--config-variant") + 1] == "looped_engram_100m_v2c"
        assert "--resume" in calls[2]
        assert calls[2][calls[2].index("--resume") + 1].endswith("stage1/ckpt_latest_jax.tar")

        # winner.json uploaded to BOTH ablation and stage1 URLs
        winner_urls = [u for name, u in uploads if name == "winner.json"]
        assert "https://cp.hkub.us/le50m/kairo100m_v2_ablation/winner.json" in winner_urls
        assert "https://cp.hkub.us/le50m/kairo100m_v2_stage1/winner.json" in winner_urls

        # losing ablation ckpt was cleaned up, metrics.jsonl preserved
        assert not (tmp_path / "run/ablation/looped_engram_100m_v2b/ckpt_latest_jax.tar").exists()
        assert (tmp_path / "run/ablation/looped_engram_100m_v2b/metrics.jsonl").is_file()

        # winner.json contents are complete
        winner_data = json.loads((tmp_path / "run/stage1/winner.json").read_text(encoding="utf-8"))
        assert winner_data["chosen_arch"] == "looped_engram_100m_v2c"
        assert winner_data["winner_val_loss"] == pytest.approx(3.40)

    def test_followup_session_skips_ablation_and_resumes_stage1(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []

        def fake_train(argv: list[str]) -> int:
            calls.append(list(argv))
            return 0

        existing = {
            "winner": {"chosen_arch": "looped_engram_100m_v2b", "winner_val_loss": 3.31},
            "source": "remote",
            "resume_target": "https://cp.hkub.us/le50m/kairo100m_v2_stage1/ckpt_latest_jax.tar",
        }
        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(tmp_path / "run"),
                "--max-wall-minutes", "515",
            ],
            train_fn=fake_train,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: existing,
        )
        assert rc == 0
        assert len(calls) == 1
        assert calls[0][calls[0].index("--config-variant") + 1] == "looped_engram_100m_v2b"
        # P1-3: remote follow-up resume uses --resume auto so corrupt remote
        # checkpoints are quarantined/retried by train_tpu instead of re-raised.
        assert calls[0][calls[0].index("--resume") + 1] == "auto"

    def test_skips_phase_c_when_insufficient_time_remains(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []

        def fake_train(argv: list[str]) -> int:
            calls.append(list(argv))
            out_dir = Path(argv[argv.index("--out-dir") + 1])
            _write_fake_run(out_dir, val_loss=3.5, tok_per_s=100_000.0)
            return 0

        rc = ap.run_ablate_and_pretrain(
            [
                "--synthetic",
                "--out-dir", str(tmp_path / "run"),
                "--ablation-steps", "5",
                "--max-wall-minutes", "20",
                "--ablation-safety-minutes", "0",
                "--min-stage1-minutes", "999",
            ],
            train_fn=fake_train,
            upload_fn=lambda *_a: True,
            check_existing_fn=lambda *_a, **_k: None,
            plan=V2_PLAN,
        )
        assert rc == 0
        assert len(calls) == 2  # only v2b and v2c, Phase C skipped cleanly


# ---------------------------------------------------------------------------
# kaggle_runner copyparty credential loader
# ---------------------------------------------------------------------------


class TestKaggleRunnerCreds:
    def test_loads_cp_pass_from_dataset_path_without_overwriting_existing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_pass = tmp_path / "cp_pass"
        fake_pass.write_text("dummy-secret-for-test\n", encoding="utf-8")
        monkeypatch.setattr(kr, "CP_PASS_CANDIDATES", (fake_pass,))
        monkeypatch.delenv("CP_HKUB_PASS", raising=False)
        monkeypatch.delenv("CP_HKUB_USER", raising=False)

        loaded = kr.load_copyparty_dataset_creds()
        assert loaded == ["CP_HKUB_USER", "CP_HKUB_PASS"]
        assert kr.os.environ["CP_HKUB_USER"] == "kubus"
        assert kr.os.environ["CP_HKUB_PASS"] == "dummy-secret-for-test"

        # second call is a no-op because CP_HKUB_PASS is already set
        assert kr.load_copyparty_dataset_creds() == []
