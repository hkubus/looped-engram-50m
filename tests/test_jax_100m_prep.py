"""JAX side of the v4 100M prep: quad_c_det bounds + in-step projection,
progressive loop curriculum (per-phase compiled train steps + checkpoint
persistence), and emb_proj_in weight-decay grouping parity.

Mirrors tests/test_v4_100m_prep.py for jax_pretrain/. Runs on CPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from config import ModelConfig, get_preset_config, loop_curriculum_num_loops, resolve_loop_curriculum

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


# ---------------------------------------------------------------------------
# quad_c_det bounds + projection (jax_pretrain/model.py)
# ---------------------------------------------------------------------------


def test_jax_quad_c_det_forward_read_is_bounded():
    from jax_pretrain.model import _bounded_c_det, init_params

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    assert "quad_c_det" in params
    for raw, expected in [(0.05, 0.05), (3.90, 1.0), (-0.5, 0.0), (1.0, 1.0)]:
        params["quad_c_det"] = jnp.array(raw, dtype=jnp.float32)
        bounded = _bounded_c_det(params, jnp.float32)
        assert abs(float(bounded) - expected) < 1e-6


def test_jax_quad_c_det_projection_open_interval_and_gradient():
    from jax_pretrain.model import (
        QUAD_C_DET_PROJ_MAX,
        QUAD_C_DET_PROJ_MIN,
        _bounded_c_det,
        init_params,
        project_quad_c_det,
    )

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    params["quad_c_det"] = jnp.array(3.90, dtype=jnp.float32)
    out = project_quad_c_det(params)
    v = float(out["quad_c_det"])
    assert QUAD_C_DET_PROJ_MIN - 1e-6 <= v <= QUAD_C_DET_PROJ_MAX + 1e-6
    # in-range values untouched; missing key is a no-op
    params["quad_c_det"] = jnp.array(0.05, dtype=jnp.float32)
    assert float(project_quad_c_det(params)["quad_c_det"]) == pytest.approx(0.05)
    no_quad = {k: v for k, v in params.items() if k != "quad_c_det"}
    assert project_quad_c_det(no_quad) is no_quad
    # gradient flows at the projected (interior) value
    grad = jax.grad(lambda p: _bounded_c_det(p, jnp.float32))(out)
    assert float(grad["quad_c_det"]) == pytest.approx(1.0)


def test_jax_emb_proj_in_weight_decay_grouping():
    """Parity with the PyTorch #347 fix: emb_proj_in.weight gets proper WD in
    both muon and adamw runs; the quad_c_det scalar stays wd=0."""
    from jax_pretrain.model import init_params
    from jax_pretrain.optim import build_optimizer as jax_build_optimizer

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    for opt_name, decay_label, no_decay_label in [
        ("adamw", "backbone_decay", "backbone_no_decay"),
        ("muon", "adamw_decay", "adamw_no_decay"),
    ]:
        _, labels = jax_build_optimizer(
            cfg, params, optimizer_name=opt_name, lr=6e-4, muon_lr=2e-3,
            weight_decay=0.1, muon_weight_decay=0.03,
        )
        assert labels["emb_proj_in.weight"] == decay_label
        assert labels["quad_c_det"] == no_decay_label
        assert labels["tok_emb.weight"] == no_decay_label


# ---------------------------------------------------------------------------
# Progressive loop curriculum: per-phase compiled steps + checkpoint persistence
# ---------------------------------------------------------------------------


def test_jax_curriculum_schedule_matches_pytorch():
    """The shared config.py schedule gives identical r values on both frameworks."""
    cfg = _tiny_v4_cfg()
    spec = resolve_loop_curriculum(cfg, 100, enabled=True)
    assert spec["switch_step"] == 65
    assert [loop_curriculum_num_loops(spec, s) for s in (1, 65, 66, 100)] == [2, 2, 4, 4]
    # resume parity: saved spec + different total_steps keeps the absolute switch
    spec2 = resolve_loop_curriculum(cfg, 500, enabled=None, saved_spec=spec)
    assert spec2["switch_step"] == 65
    assert loop_curriculum_num_loops(spec2, 66) == 4


def _make_tiny_train_steps(cfg, params, r_values):
    """Build per-phase-R JIT train steps exactly like train_tpu.main() does."""
    from jax_pretrain.optim import build_optimizer as jax_build_optimizer
    from jax_pretrain.train_tpu import _Sharding, _make_train_step

    tx, _labels = jax_build_optimizer(
        cfg, params, optimizer_name="adamw", lr=1e-3, weight_decay=0.1,
        grad_clip_norm=1.0,
    )
    opt_state = tx.init(params)
    sharding = _Sharding(params, False)
    opt_sharding_tree = sharding.opt_state_sharding(opt_state)
    params = sharding.put_params(params)
    opt_state = sharding.put_opt_state(opt_state, opt_sharding_tree)
    steps = {
        r: _make_train_step(
            cfg,
            tx,
            grad_accum=1,
            compute_dtype=jnp.float32,
            remat_core=False,
            deep_supervision="final_only",
            ce_chunk_size=cfg.ce_chunk_size,
            num_loops=r,
            sharding=sharding,
            opt_sharding_tree=opt_sharding_tree,
        )
        for r in r_values
    }
    return steps, params, opt_state, sharding


def _tiny_mb(cfg, sharding, seed=0, batch=2, seq=16):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, cfg.vocab_size, size=(batch, seq), dtype=np.int32)
    y = rng.integers(0, cfg.vocab_size, size=(batch, seq), dtype=np.int32)
    return {
        "input_ids": jax.device_put(x, sharding.data),
        "target_ids": jax.device_put(y, sharding.data),
    }


def test_jax_curriculum_per_phase_train_steps_switch_cleanly():
    """One compiled train step per phase loop count; switching r mid-run (the
    curriculum transition) keeps losses finite and updates params."""
    from jax_pretrain.model import init_params

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    spec = resolve_loop_curriculum(cfg, 4, enabled=True, switch_frac=0.5)
    assert spec["switch_step"] == 2
    r_values = sorted({spec["start_loops"], spec["end_loops"]})
    assert r_values == [2, 4]
    steps, params, opt_state, sharding = _make_tiny_train_steps(cfg, params, r_values)

    key = jax.random.PRNGKey(1)
    mb = _tiny_mb(cfg, sharding)
    before = float(params["emb_proj_in.weight"].sum())
    # phase 1: steps 1..2 at r=2, phase 2: steps 3..4 at r=4 (curriculum schedule)
    for step in range(1, 5):
        r = loop_curriculum_num_loops(spec, step)
        params, opt_state, key, metrics = steps[r](params, opt_state, key, mb)
        assert bool(metrics["finite"]), f"non-finite step at r={r}"
        assert jnp.isfinite(metrics["loss"])
    after = float(params["emb_proj_in.weight"].sum())
    assert before != after  # params actually updated across the r switch


def test_jax_train_step_projects_quad_c_det_into_open_interval():
    """The in-step post-update projection pulls a legacy out-of-range raw
    quad_c_det (3.90) back into the gradient-live open interval."""
    from jax_pretrain.model import (
        QUAD_C_DET_PROJ_MAX,
        QUAD_C_DET_PROJ_MIN,
        init_params,
    )

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    params["quad_c_det"] = jnp.array(3.90, dtype=jnp.float32)
    steps, params, opt_state, sharding = _make_tiny_train_steps(cfg, params, [2])
    key = jax.random.PRNGKey(2)
    mb = _tiny_mb(cfg, sharding)
    params, opt_state, key, metrics = steps[2](params, opt_state, key, mb)
    assert bool(metrics["finite"])
    v = float(params["quad_c_det"])
    assert QUAD_C_DET_PROJ_MIN - 1e-6 <= v <= QUAD_C_DET_PROJ_MAX + 1e-6


def test_jax_checkpoint_persists_loop_curriculum_spec(tmp_path):
    """save_jax_checkpoint(extra_meta=...) round-trips the curriculum spec
    through meta.json so lease resumes inherit the exact schedule."""
    from jax_pretrain import checkpoint as ckpt
    from jax_pretrain.model import init_params

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    spec = resolve_loop_curriculum(cfg, 100, enabled=True)
    ckpt_dir = tmp_path / "ckpt"
    ckpt.save_jax_checkpoint(
        ckpt_dir,
        params,
        None,
        cfg,
        step=5,
        tokens_seen=5 * 32,
        export_pt=False,
        extra_meta={"loop_curriculum": spec},
    )
    state = ckpt.load_jax_checkpoint(ckpt_dir)
    assert state["step"] == 5
    saved = (state.get("meta") or {}).get("extra", {}).get("loop_curriculum")
    assert saved == spec
    # and the resumed schedule is identical at every step
    for s in (1, 65, 66, 100):
        assert loop_curriculum_num_loops(saved, s) == loop_curriculum_num_loops(spec, s)


def test_jax_curriculum_switch_evicts_retired_executables():
    """P1 review fix: at the curriculum switch, train_tpu.main() must evict the
    retired phase's XLA executables (train_steps.pop / eval_steps.pop /
    gc.collect()) before the new phase compiles, so r=2 and r=4 executables do
    not stay simultaneously resident in HBM. mirrors the main() switch logic.
    """
    import gc

    from jax_pretrain.model import init_params
    from jax_pretrain.train_tpu import _make_eval_step

    src = (_REPO_ROOT / "jax_pretrain" / "train_tpu.py").read_text()
    assert "train_steps.pop(cur_r, None)" in src
    assert "eval_steps.pop(cur_r, None)" in src
    assert "gc.collect()" in src

    cfg = _tiny_v4_cfg()
    params = init_params(cfg, jax.random.PRNGKey(0))
    spec = resolve_loop_curriculum(cfg, 4, enabled=True, switch_frac=0.5)
    assert spec["switch_step"] == 2
    r_values = sorted({spec["start_loops"], spec["end_loops"]})
    steps, params, opt_state, sharding = _make_tiny_train_steps(cfg, params, r_values)
    eval_steps = {
        r: _make_eval_step(
            cfg,
            compute_dtype=jnp.float32,
            ce_chunk_size=cfg.ce_chunk_size,
            num_loops=r,
            sharding=sharding,
        )
        for r in r_values
    }

    key = jax.random.PRNGKey(3)
    mb = _tiny_mb(cfg, sharding)
    cur_r = loop_curriculum_num_loops(spec, 1)
    # phase 1: steps 1..2 at r=2
    for s in (1, 2):
        r = loop_curriculum_num_loops(spec, s)
        params, opt_state, key, metrics = steps[r](params, opt_state, key, mb)
        assert bool(metrics["finite"])

    # switch at step 3, mirroring train_tpu.main(): evict retired executables
    new_r = loop_curriculum_num_loops(spec, 3)
    assert new_r != cur_r
    retired_r = cur_r
    steps.pop(retired_r, None)
    eval_steps.pop(retired_r, None)
    train_step = None
    gc.collect()
    cur_r = new_r
    assert retired_r not in steps and retired_r not in eval_steps
    assert new_r in steps and new_r in eval_steps

    # the new phase compiles and runs cleanly after the eviction
    train_step = steps[cur_r]
    params, opt_state, key, metrics = train_step(params, opt_state, key, mb)
    assert bool(metrics["finite"])
    val = eval_steps[cur_r](params, mb)
    assert bool(jnp.isfinite(val))
