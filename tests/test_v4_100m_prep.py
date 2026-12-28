"""v4 100M prep: quad_c_det / emb_proj_in stability guardrails, progressive loop
curriculum (train.py), fp8-ce safety guards, and bench_g4_turbo v4 CLI support.

Covers the diagnosed v4 Stage 1 instability bugs:
  - quad_c_det raw parameter drifted 68x (0.05 -> 3.90) with no weight decay;
    the forward read is soft-bounded to [0, 1] (model._bounded_c_det) and the
    raw parameter is projected into the open interval (0.02, 0.98) after every
    optimizer step (model.project_quad_c_det_) because torch.clamp's boundary
    gradient is exactly 0 (verified below) and the parameter sits in the wd=0
    group -- without the interior projection an out-of-range raw value from a
    legacy checkpoint would pin at the bound forever.
  - emb_proj_in.weight std grew 4.4x when 2D emb_proj_* matrices were
    accidentally matched into the wd=0 group by the "emb" substring; the
    grouping fix (wd=0.1) plus the legacy resume path are verified here,
    including recovery of optimizer state saved under the old buggy grouping.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from config import (
    ModelConfig,
    get_preset_config,
    loop_curriculum_num_loops,
    resolve_loop_curriculum,
)
from model import (
    QUAD_C_DET_PROJ_MAX,
    QUAD_C_DET_PROJ_MIN,
    build_model,
    count_parameters,
)
from optim import build_optimizer, load_optimizer_state_compat

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_v4_cfg(**overrides) -> ModelConfig:
    """v4 preset architecture flags with small dims so CPU tests stay fast."""
    cfg = get_preset_config("looped_engram_50m_v4")
    data = cfg.to_dict()
    data.update(
        dict(
            vocab_size=256,
            d_emb=32,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=128,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            default_num_loops=4,
            max_loops=6,
            use_engram=False,
            use_fused_ops=False,
            engram_dropout=0.0,
            engram_core_layer_idx=0,
            eot_token_id=None,
            ce_chunk_size=16,
        )
    )
    data.update(overrides)
    data["nope_layer_indices"] = tuple(
        i for i in data["nope_layer_indices"] if i < data["n_core_layers"]
    )
    return ModelConfig.from_dict(data)


def _tiny_batch(cfg: ModelConfig, seed: int = 0, batch: int = 2, seq: int = 16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g)
    y = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g)
    return x, y


# ---------------------------------------------------------------------------
# quad_c_det bounds + projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [(0.05, 0.05), (0.5, 0.5), (3.90, 1.0), (-0.5, 0.0), (1.0, 1.0), (0.0, 0.0)],
)
def test_quad_c_det_forward_read_is_bounded(raw: float, expected: float):
    """The forward read clamps raw quad_c_det to [0, 1] (legacy 3.90 -> 1.0)."""
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    assert model.quad_c_det is not None
    with torch.no_grad():
        model.quad_c_det.fill_(raw)
    bounded = model._bounded_c_det(torch.float32)
    assert abs(float(bounded.detach()) - expected) < 1e-6


@pytest.mark.parametrize(
    "raw,expected_grad",
    [(0.5, 1.0), (QUAD_C_DET_PROJ_MIN, 1.0), (QUAD_C_DET_PROJ_MAX, 1.0), (0.0, 0.0), (1.0, 0.0), (3.9, 0.0)],
)
def test_torch_clamp_boundary_gradient_documents_projection_need(raw: float, expected_grad: float):
    """torch.clamp backward gradient is 0 AT the bounds and outside -- this is
    why the raw parameter must be projected into the OPEN interval: a raw value
    pinned exactly at 0.0/1.0 (or above) would receive zero gradient forever
    (quad_c_det also sits in the wd=0 group, so nothing would pull it back)."""
    x = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
    torch.clamp(x, 0.0, 1.0).backward()
    assert float(x.grad) == expected_grad


def test_quad_c_det_projection_recovers_legacy_raw_value():
    """Post-step projection pulls an out-of-range raw value into the open
    interval where gradients flow again."""
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    with torch.no_grad():
        model.quad_c_det.fill_(3.90)
    model.project_quad_c_det_()
    v = float(model.quad_c_det.detach())
    assert QUAD_C_DET_PROJ_MIN - 1e-6 <= v <= QUAD_C_DET_PROJ_MAX + 1e-6
    # in-range values are untouched
    with torch.no_grad():
        model.quad_c_det.fill_(0.05)
    model.project_quad_c_det_()
    assert abs(float(model.quad_c_det.detach()) - 0.05) < 1e-7
    # gradient flows at the projected value (interior of the forward clamp)
    x = torch.tensor(float(model.quad_c_det.detach()), requires_grad=True)
    torch.clamp(x, 0.0, 1.0).backward()
    assert float(x.grad) == 1.0


def test_quad_c_det_legacy_checkpoint_strict_load_and_bounded_forward():
    """A legacy Stage 1 state dict with raw quad_c_det=3.90 must load strictly
    into a fresh model and produce finite logits with the bounded coefficient."""
    cfg = _tiny_v4_cfg()
    model_a = build_model(cfg, load_canon_from_tokenizer=False)
    with torch.no_grad():
        model_a.quad_c_det.fill_(3.90)
    sd = model_a.state_dict()

    model_b = build_model(cfg, load_canon_from_tokenizer=False)
    model_b.load_state_dict(sd, strict=True)  # must not raise
    assert abs(float(model_b.quad_c_det.detach()) - 3.90) < 1e-6  # raw value preserved
    assert float(model_b._bounded_c_det(torch.float32)) == 1.0  # forward bounded

    x, y = _tiny_batch(cfg)
    model_b.eval()
    with torch.no_grad():
        out = model_b(x, targets=y, num_loops=2, deep_supervision="final_only")
        logits = model_b(x, num_loops=2).logits
    assert torch.isfinite(out.loss)
    assert logits is not None and torch.isfinite(logits).all()


def test_quad_c_det_full_checkpoint_roundtrip_exact_optimizer_resume(tmp_path: Path):
    """train.save_checkpoint payloads (config + model + optimizer + step) must
    round-trip with an exact optimizer-state resume, including quad_c_det."""
    from train import save_checkpoint

    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    with torch.no_grad():
        model.quad_c_det.fill_(0.3)
    opt = build_optimizer(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.1)
    x, y = _tiny_batch(cfg)
    model(x, targets=y, num_loops=2, deep_supervision="final_only").loss.backward()
    opt.step()
    opt.zero_grad()
    saved_qcd = float(model.quad_c_det.detach())

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model,
        opt,
        cfg,
        step=7,
        tokens_seen=7 * 32,
        val_ppl=None,
        param_counts=count_parameters(model),
        extra_meta={"fp8": {"enabled": False, "recipe": "rowwise", "fp8_ce": False},
                    "loop_curriculum": None},
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["step"] == 7
    assert payload["loop_curriculum"] is None

    model2 = build_model(cfg, load_canon_from_tokenizer=False)
    model2.load_state_dict(payload["model_state_dict"], strict=True)
    assert abs(float(model2.quad_c_det.detach()) - saved_qcd) < 1e-6
    opt2 = build_optimizer(model2, optimizer_name="adamw", lr=1e-3, weight_decay=0.1)
    status = load_optimizer_state_compat(
        opt2, payload["optimizer_state_dict"], model2,
        saved_model_sd=payload["model_state_dict"],
    )
    assert status == "exact", status


# ---------------------------------------------------------------------------
# emb_proj_in weight-decay grouping + legacy resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_emb_proj_in_gets_weight_decay_and_quad_c_det_stays_no_decay(opt_name: str):
    """The #347 grouping fix: 2D emb_proj_* projections get proper WD (std growth
    bug), while the quad_c_det scalar stays in the wd=0 group (bounded by the
    forward clamp + post-step projection instead of WD, which would break
    optimizer-state resume compat by moving it between groups)."""
    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    opt = build_optimizer(
        model, optimizer_name=opt_name, lr=6e-4, muon_lr=2e-3,
        weight_decay=0.1, muon_weight_decay=0.03,
    )
    wd_by_id = {}
    muon_by_id = {}
    for g in opt.param_groups:
        for p in g["params"]:
            wd_by_id[id(p)] = float(g["weight_decay"])
            muon_by_id[id(p)] = bool(g.get("use_muon", False))
    assert wd_by_id[id(model.emb_proj_in.weight)] == 0.1
    assert muon_by_id[id(model.emb_proj_in.weight)] is False
    assert wd_by_id[id(model.tok_emb.weight)] == 0.0
    assert wd_by_id[id(model.quad_c_det)] == 0.0


def test_emb_proj_in_legacy_no_decay_optimizer_state_resumes_by_name(monkeypatch):
    """Stage 1 checkpoints saved under the old buggy grouping (emb_proj_in in the
    wd=0 group) must resume cleanly: load_optimizer_state_compat recovers the
    saved state by name into the current decay group instead of resetting."""
    import optim as optim_mod
    from optim import _is_legacy_emb_proj_no_decay

    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)

    # Simulate the old buggy grouping: every 2D emb_proj_* matrix matched into
    # the no-decay group (the "emb" substring bug behind the 4.4x std growth).
    orig_predicate = optim_mod._is_no_decay_embedding_or_bias

    def buggy_predicate(name: str) -> bool:
        return orig_predicate(name) or _is_legacy_emb_proj_no_decay(name)

    monkeypatch.setattr(optim_mod, "_is_no_decay_embedding_or_bias", buggy_predicate)
    opt_old = build_optimizer(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.1)
    monkeypatch.setattr(optim_mod, "_is_no_decay_embedding_or_bias", orig_predicate)

    old_group_of_emb_proj = None
    for g in opt_old.param_groups:
        if any(p is model.emb_proj_in.weight for p in g["params"]):
            old_group_of_emb_proj = g["name"]
    assert old_group_of_emb_proj == "backbone_no_decay"

    # Populate real optimizer state under the old layout.
    x, y = _tiny_batch(cfg)
    model(x, targets=y, num_loops=2, deep_supervision="final_only").loss.backward()
    opt_old.step()
    opt_old.zero_grad()
    saved_sd = opt_old.state_dict()

    # Resume into a current-grouping optimizer.
    opt_new = build_optimizer(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.1)
    new_group_of_emb_proj = None
    for g in opt_new.param_groups:
        if any(p is model.emb_proj_in.weight for p in g["params"]):
            new_group_of_emb_proj = g["name"]
    assert new_group_of_emb_proj == "backbone_decay"

    status = load_optimizer_state_compat(
        opt_new, saved_sd, model, saved_model_sd=model.state_dict()
    )
    assert status.startswith("fused_migrated"), status
    # the emb_proj_* states saved under the old no-decay grouping are recovered
    # by name into the current decay group, with exact tensor values (params
    # that received no gradient in the probe step have no state to recover and
    # are legitimately reset -- hence no reset=0 assertion here).
    for p in (model.emb_proj_in.weight, model.emb_proj_out_quad.weight):
        old_st = opt_old.state[p]
        new_st = opt_new.state[p]
        assert "exp_avg" in new_st, f"state not recovered for {p.shape}"
        assert torch.equal(new_st["exp_avg"], old_st["exp_avg"])
        assert torch.equal(new_st["exp_avg_sq"], old_st["exp_avg_sq"])


# ---------------------------------------------------------------------------
# Progressive loop curriculum: pure schedule + resume parity
# ---------------------------------------------------------------------------


def test_loop_curriculum_schedule_basic():
    cfg = _tiny_v4_cfg()
    spec = resolve_loop_curriculum(cfg, 100, enabled=True)
    assert spec == {
        "enabled": True,
        "start_loops": 2,
        "end_loops": 4,
        "switch_frac": 0.65,
        "switch_step": 65,
    }
    assert loop_curriculum_num_loops(spec, 1) == 2
    assert loop_curriculum_num_loops(spec, 65) == 2
    assert loop_curriculum_num_loops(spec, 66) == 4
    assert loop_curriculum_num_loops(spec, 100) == 4
    assert loop_curriculum_num_loops(None, 10) is None


def test_loop_curriculum_resume_parity_across_lease_extension():
    """Resuming with a different total_steps must not shift the switch point:
    the absolute switch_step is persisted in the checkpoint spec."""
    cfg = _tiny_v4_cfg()
    spec = resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=0.5)
    assert spec["switch_step"] == 50
    # lease extension: resume with total_steps=200, no CLI flags -> inherit saved
    spec2 = resolve_loop_curriculum(cfg, 200, enabled=None, saved_spec=spec)
    assert spec2["switch_step"] == 50
    assert spec2["start_loops"] == 2 and spec2["end_loops"] == 4
    for s in (1, 50, 51, 100, 200):
        assert loop_curriculum_num_loops(spec2, s) == loop_curriculum_num_loops(spec, s)
    # explicit opt-out on resume
    assert resolve_loop_curriculum(cfg, 200, enabled=False, saved_spec=spec) is None
    # fresh run defaults to off
    assert resolve_loop_curriculum(cfg, 100, enabled=None) is None
    # non-looped configs never activate
    plain = get_preset_config("plain_50m")
    assert resolve_loop_curriculum(plain, 100, enabled=True) is None


def test_loop_curriculum_cli_overrides_and_validation():
    cfg = _tiny_v4_cfg()
    saved = resolve_loop_curriculum(cfg, 100, enabled=True)
    # CLI values win over saved ones; unset CLI values keep the saved switch step
    spec = resolve_loop_curriculum(
        cfg, 200, enabled=True, start_loops=3, saved_spec=saved
    )
    assert spec["start_loops"] == 3
    assert spec["switch_step"] == saved["switch_step"]
    # explicit absolute switch step wins over frac
    spec = resolve_loop_curriculum(cfg, 200, enabled=True, switch_step=7)
    assert spec["switch_step"] == 7
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, start_loops=5, end_loops=2)
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, start_loops=0, end_loops=99)


# ---------------------------------------------------------------------------
# train.py end-to-end: curriculum schedule + resume continuity
# ---------------------------------------------------------------------------


def _monkeypatch_tiny_preset(monkeypatch, train_mod):
    real_get = train_mod.get_preset_config

    def tiny_get(variant, **overrides):
        cfg = real_get(variant, **overrides)
        data = cfg.to_dict()
        data.update(
            dict(
                vocab_size=256,
                d_emb=32,
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                d_ff=128,
                max_seq_len=64,
                n_prelude_layers=1,
                n_core_layers=2,
                n_coda_layers=1,
                default_num_loops=4,
                max_loops=6,
                use_engram=False,
                use_fused_ops=False,
                engram_dropout=0.0,
                engram_core_layer_idx=0,
                eot_token_id=None,
                ce_chunk_size=16,
            )
        )
        data.update(overrides)
        data["nope_layer_indices"] = tuple(
            i for i in data["nope_layer_indices"] if i < data["n_core_layers"]
        )
        return ModelConfig.from_dict(data)

    monkeypatch.setattr(train_mod, "get_preset_config", tiny_get)


def test_train_py_loop_curriculum_end_to_end_and_resume(tmp_path: Path, monkeypatch):
    """Full train.py runs on CPU: r=2 for the first half of steps then r=4, the
    spec persisted in checkpoints, and a lease-extension resume (different
    --max-steps) continuing the exact same schedule."""
    import train as train_mod

    _monkeypatch_tiny_preset(monkeypatch, train_mod)
    out_dir = tmp_path / "run"
    common = [
        "--variant", "looped_engram_50m_v4",
        "--out-dir", str(out_dir),
        "--synthetic",
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-compile",
        "--seq-len", "16",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--val-batches", "1",
        "--log-every", "1",
        "--eval-every", "0",
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--warmup-frac", "0.0",
        "--decay-frac", "0.0",
    ]

    # Phase 1: 4 steps, curriculum switch at step 2 (frac 0.5).
    args1 = train_mod.parse_args(
        common + [
            "--max-steps", "4",
            "--save-every", "2",
            "--loop-curriculum",
            "--loop-curriculum-switch-frac", "0.5",
        ]
    )
    res1 = train_mod.train(args1)
    assert res1["steps"] == 4

    payload = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    spec = payload["loop_curriculum"]
    assert spec["enabled"] is True
    assert spec["start_loops"] == 2 and spec["end_loops"] == 4
    assert spec["switch_step"] == 2

    def _metrics_steps():
        records = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl").read_text().splitlines()
            if line.strip()
        ]
        return {r["step"]: r.get("num_loops") for r in records if "num_loops" in r}

    seen = _metrics_steps()
    assert seen.get(1) == 2 and seen.get(2) == 2
    assert seen.get(3) == 4 and seen.get(4) == 4

    # Lease extension: resume with a different --max-steps and NO curriculum flags
    # -> the saved spec (absolute switch step 2) must be inherited unchanged.
    args2 = train_mod.parse_args(
        common + ["--max-steps", "6", "--save-every", "6", "--resume", "auto"]
    )
    res2 = train_mod.train(args2)
    assert res2["steps"] == 6

    payload2 = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert payload2["loop_curriculum"]["switch_step"] == 2
    seen2 = _metrics_steps()
    assert seen2.get(5) == 4 and seen2.get(6) == 4

    # Explicit opt-out on resume disables the curriculum.
    args3 = train_mod.parse_args(
        common + ["--max-steps", "7", "--save-every", "7", "--resume", "auto",
                  "--no-loop-curriculum"]
    )
    res3 = train_mod.train(args3)
    assert res3["steps"] == 7
    payload3 = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert payload3["loop_curriculum"] is None


def test_train_py_quad_c_det_projection_runs_in_loop(tmp_path: Path, monkeypatch):
    """The post-step projection keeps raw quad_c_det inside the open interval
    during real training, even when it starts out of range (legacy ckpt)."""
    import train as train_mod

    _monkeypatch_tiny_preset(monkeypatch, train_mod)
    out_dir = tmp_path / "run"
    args = train_mod.parse_args(
        [
            "--variant", "looped_engram_50m_v4",
            "--out-dir", str(out_dir),
            "--synthetic",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--max-steps", "2",
            "--save-every", "2",
            "--warmup-frac", "0.0",
            "--decay-frac", "0.0",
        ]
    )
    # Pre-seed an out-of-range raw value via a first 1-step run, then corrupt the
    # checkpoint to simulate a legacy Stage 1 ckpt and resume from it.
    train_mod.train(args)
    ckpt_path = out_dir / "ckpt_latest.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        payload["model_state_dict"]["quad_c_det"].fill_(3.90)
    torch.save(payload, ckpt_path)

    args2 = train_mod.parse_args(
        [
            "--variant", "looped_engram_50m_v4",
            "--out-dir", str(out_dir),
            "--synthetic",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "0",
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--max-steps", "3",
            "--save-every", "3",
            "--resume", "auto",
            "--warmup-frac", "0.0",
            "--decay-frac", "0.0",
        ]
    )
    train_mod.train(args2)
    payload2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = float(payload2["model_state_dict"]["quad_c_det"])
    assert QUAD_C_DET_PROJ_MIN - 1e-6 <= raw <= QUAD_C_DET_PROJ_MAX + 1e-6


# ---------------------------------------------------------------------------
# fp8-ce resolution guardrails
# ---------------------------------------------------------------------------


def _fp8_args(**kw) -> argparse.Namespace:
    base = dict(
        no_fp8_ce=False,
        fp8_ce=False,
        allow_fp8_ce_with_muon=False,
        optimizer="adamw",
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_fp8_ce_muon_guard_disabled_by_default():
    from train import resolve_fp8_ce

    cfg = _tiny_v4_cfg()
    cfg.fp8_ce = False
    # muon + --fp8-ce -> force-disabled unless explicitly allowed
    assert resolve_fp8_ce(_fp8_args(fp8_ce=True, optimizer="muon"), cfg, None) is False
    assert cfg.fp8_ce is False
    # explicit opt-in restores the old behavior
    cfg.fp8_ce = False
    assert resolve_fp8_ce(
        _fp8_args(fp8_ce=True, optimizer="muon", allow_fp8_ce_with_muon=True), cfg, None
    ) is True
    assert cfg.fp8_ce is True
    # adamw runs are unaffected
    cfg.fp8_ce = False
    assert resolve_fp8_ce(_fp8_args(fp8_ce=True, optimizer="adamw"), cfg, None) is True


def test_fp8_ce_flag_precedence_and_backend_guard():
    from train import resolve_fp8_ce

    cfg = _tiny_v4_cfg()
    # --no-fp8-ce wins over --fp8-ce
    cfg.fp8_ce = False
    assert resolve_fp8_ce(_fp8_args(no_fp8_ce=True, fp8_ce=True), cfg, None) is False
    # checkpoint inheritance
    cfg.fp8_ce = False
    payload = {"fp8": {"enabled": True, "recipe": "rowwise", "fp8_ce": True}}
    assert resolve_fp8_ce(_fp8_args(), cfg, payload) is True
    assert cfg.fp8_ce is True
    # --no-fp8-ce overrides checkpoint inheritance (cooldown)
    cfg.fp8_ce = True
    assert resolve_fp8_ce(_fp8_args(no_fp8_ce=True), cfg, payload) is False
    assert cfg.fp8_ce is False
    # unsupported ce_backend force-disables (previously only warned)
    cfg2 = _tiny_v4_cfg()
    cfg2.ce_backend = "chunked"
    cfg2.fp8_ce = False
    assert resolve_fp8_ce(_fp8_args(fp8_ce=True), cfg2, None) is False
    assert cfg2.fp8_ce is False


def test_fp8_ce_allowlist_restricted_to_auto_triton():
    """P2 review fix: fp8_ce is only honored by the Triton quad-CE kernels in
    explicit 'triton' mode and eligible 'auto' mode (losses.py:583,599,964);
    cce / cce_torch_compile never receive the flag, so they must be rejected
    here instead of recording fp8_ce as active while silently inert."""
    from train import resolve_fp8_ce

    for backend in ("cce", "cce_torch_compile", "chunked", "liger"):
        cfg = _tiny_v4_cfg()
        cfg.ce_backend = backend
        cfg.fp8_ce = False
        assert resolve_fp8_ce(_fp8_args(fp8_ce=True), cfg, None) is False, backend
        assert cfg.fp8_ce is False, backend
    for backend in ("auto", "triton"):
        cfg = _tiny_v4_cfg()
        cfg.ce_backend = backend
        cfg.fp8_ce = False
        assert resolve_fp8_ce(_fp8_args(fp8_ce=True, optimizer="adamw"), cfg, None) is True, backend
        assert cfg.fp8_ce is True, backend


def test_aot_eager_compile_with_fp8ce_disabled_cpu():
    """CPU aot_eager regression check: the bf16/exact CE path (fp8_ce=False, as
    enforced for --fp8 --no-fp8-ce runs) compiles and backprops cleanly."""
    cfg = _tiny_v4_cfg()
    cfg.fp8_ce = False
    model = build_model(cfg, load_canon_from_tokenizer=False)
    compiled = torch.compile(model, backend="aot_eager")
    x, y = _tiny_batch(cfg)
    out = compiled(x, targets=y, num_loops=2, deep_supervision="final_only")
    out.loss.backward()
    assert torch.isfinite(out.loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads)


def test_fp8_gemm_audit_skips_embedding_projections():
    """--fp8 linear GEMM conversion must skip emb_proj_in/emb_proj_out (fp8 on the
    factorized embedding projections hurts quality); CE stays bf16 with --no-fp8-ce."""
    from fp8_utils import audit_fp8_layers

    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    audit = audit_fp8_layers(model, min_dim=16)
    selected = {e["fqn"] for e in audit["selected_layers"]}
    skipped = {e["fqn"] for e in audit["skipped_layers"]}
    assert any("emb_proj_in" in f for f in skipped)
    assert not any("emb_proj_in" in f for f in selected)
    assert not any("emb_proj_out" in f for f in selected)
    assert not any("tok_emb" in f for f in selected)


def test_fp8_gemm_with_bf16_ce_under_compile_cuda_gate():
    """--fp8 (linear FP8 GEMMs) + --no-fp8-ce (bf16 CE) under torch.compile.

    Requires CUDA + torchao (the G4/Blackwell target box); skips on CPU CI. The
    CPU-side aot_eager regression for the bf16-CE path is covered by
    test_aot_eager_compile_with_fp8ce_disabled_cpu."""
    pytest.importorskip("torchao")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA + torchao (run on the G4 box)")
    from fp8_utils import apply_fp8_training

    cfg = _tiny_v4_cfg()
    cfg.fp8_ce = False  # --no-fp8-ce: bf16 CE path
    model = build_model(cfg, load_canon_from_tokenizer=False).to("cuda")
    stats = apply_fp8_training(model, recipe="rowwise", min_dim=16)
    assert stats["converted"] > 0
    compiled = torch.compile(model, backend="aot_eager")
    x, y = _tiny_batch(cfg)
    x, y = x.to("cuda"), y.to("cuda")
    out = compiled(x, targets=y, num_loops=2, deep_supervision="final_only")
    out.loss.backward()
    assert torch.isfinite(out.loss)


# ---------------------------------------------------------------------------
# bench_g4_turbo.py v4 variant support
# ---------------------------------------------------------------------------


def test_v4_presets_build_with_expected_architecture():
    cfg50 = get_preset_config("looped_engram_50m_v4")
    assert cfg50.dim == 576 and cfg50.n_core_layers == 6 and cfg50.default_num_loops == 4
    assert cfg50.use_quad_rbf_head is True
    cfg100 = get_preset_config("looped_engram_100m_v4")
    assert cfg100.dim == 768 and cfg100.n_core_layers == 10 and cfg100.default_num_loops == 4
    assert cfg100.use_quad_rbf_head is True


@pytest.mark.parametrize("variant", ["looped_engram_50m_v4", "looped_engram_100m_v4"])
def test_bench_g4_turbo_cli_accepts_v4_variants(variant: str):
    """The bench CLI must accept the v4 variants (argparse choices) and reach the
    CUDA gate -- on this CPU-only box that gate is the expected stop."""
    proc = subprocess.run(
        [sys.executable, "bench_g4_turbo.py", "--variant", variant],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=300,
    )
    out = proc.stdout + proc.stderr
    assert "invalid choice" not in out
    assert "CUDA is required" in out


# ---------------------------------------------------------------------------
# adversarial review round 2: stages 2/3/4 quad_c_det guardrails
# ---------------------------------------------------------------------------


def test_train_kd_passes_bounded_c_det_to_kd_loss():
    """P1 review fix: train_kd.py must feed the KD loss the BOUNDED c_det read
    (raw_student._bounded_c_det), not the raw unbounded parameter, so a drifted
    legacy Stage 1 checkpoint (raw 3.90) cannot run KD with c_det=3.90."""
    src = (_REPO_ROOT / "train_kd.py").read_text()
    assert "raw_student._bounded_c_det(" in src
    assert 'student_quad_c = getattr(raw_student, "quad_c_det", None)' not in src


def test_kd_loss_bounded_c_det_matches_clamp_and_differs_from_raw():
    """Functional proof that the bound matters: KD loss with the bounded read of
    a drifted raw value (3.90 -> 1.0) equals c_det=1.0 and differs from raw 3.90."""
    from losses import chunked_topk_kd_loss

    cfg = _tiny_v4_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    V, D = cfg.vocab_size, cfg.d_emb
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 8, D, generator=g)
    q = torch.randn(2, 8, D, generator=g)
    w = model.tok_emb.weight.detach()
    K = 8
    topk_logits = torch.randn(2, 8, K, generator=g)
    topk_idx = torch.randint(0, V, (2, 8, K), generator=g)
    y = torch.randint(0, V, (2, 8), generator=g)

    def kd(c_det):
        tot, _kl, _ce = chunked_topk_kd_loss(
            h, w, topk_idx, topk_logits, targets=y, temperature=1.0, alpha=0.7,
            chunk_size=16, backend="chunked", quad_emb=q, weight_h2=None, c_det=c_det,
        )
        return tot.detach()

    with torch.no_grad():
        model.quad_c_det.fill_(3.90)
        bounded = model._bounded_c_det(torch.float32)
    assert float(bounded) == 1.0
    loss_bounded = kd(bounded)
    loss_one = kd(torch.tensor(1.0))
    loss_raw = kd(torch.tensor(3.90))
    assert torch.allclose(loss_bounded, loss_one)
    assert not torch.allclose(loss_bounded, loss_raw)


def test_stage_2_3_4_trainers_project_quad_c_det_after_step():
    """P1 review fix: train_kd.py / train_sft.py / train_grpo.py must call
    project_quad_c_det_() after non-skipped optimizer steps, and train.py must
    skip the projection on skipped non-finite steps."""
    for fname in ("train_kd.py", "train_sft.py", "train_grpo.py"):
        src = (_REPO_ROOT / fname).read_text()
        assert "project_quad_c_det_()" in src, fname
    kd_src = (_REPO_ROOT / "train_kd.py").read_text()
    assert "if not step_skipped and getattr(raw_student" in kd_src
    sft_src = (_REPO_ROOT / "train_sft.py").read_text()
    assert "if step_ok:" in sft_src and "raw_model.project_quad_c_det_()" in sft_src
    grpo_src = (_REPO_ROOT / "train_grpo.py").read_text()
    assert "if step_did_opt:" in grpo_src and "raw_model.project_quad_c_det_()" in grpo_src
    train_src = (_REPO_ROOT / "train.py").read_text()
    assert "if not step_skipped and getattr(raw_train_model" in train_src


def test_loop_curriculum_switch_frac_and_step_validation():
    """P2 review fix: explicit switch_frac outside [0,1) and negative
    switch_step are rejected; a corrupt saved frac is re-checked."""
    cfg = _tiny_v4_cfg()
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=1.5)
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=1.0)
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=-0.2)
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=True, switch_step=-3)
    # 0.0 remains the unset sentinel (falls back to the default 0.65)
    spec = resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=0.0)
    assert spec["switch_frac"] == 0.65
    # corrupt saved spec (frac outside (0,1)) is rejected on resume
    bad_saved = {"enabled": True, "start_loops": 2, "end_loops": 4,
                 "switch_frac": 2.0, "switch_step": 0}
    with pytest.raises(ValueError):
        resolve_loop_curriculum(cfg, 100, enabled=None, saved_spec=bad_saved)


def test_loop_curriculum_warns_when_switch_inside_decay(capsys):
    """P2 review fix: log a warning when the r switch lands inside the LR decay
    phase (switch_step >= decay_start); silent when it lands before."""
    cfg = _tiny_v4_cfg()
    spec = resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=0.5,
                                   decay_start=80)
    assert spec["switch_step"] == 50
    assert "warning" not in capsys.readouterr().out
    spec = resolve_loop_curriculum(cfg, 100, enabled=True, switch_frac=0.9,
                                   decay_start=80)
    assert spec["switch_step"] == 90
    out = capsys.readouterr().out
    assert "[loop-curriculum] warning" in out and "decay_start" in out
