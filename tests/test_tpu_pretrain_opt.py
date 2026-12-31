"""Parity + regression tests for TPU pretraining optimizations (Track A + D + C4/C5).

Covers:
  A1: pure-XLA vocab-blocked online-LSE CE (vblock / concat_k_vblock) fwd+bwd
      parity vs reference concat_k across fp32/bf16, E=1..3, quad_c_det,
      vocab_bias, z-loss, ignore_index/OOB targets and non-divisible V.
  A2: pure-XLA tiled causal GQA attention fwd+bwd parity vs SDPA at T=512 and
      causal tail edges; auto backend dispatch on TPU T>=512.
  A3/A8: auto ce-t-chunk B_local*E cap; grad-norm skip on non-log steps.
  C4/C5: plan dual EOT token ids; manifest train/val overlap warning + disjoint.
  D1-D5: plan mode=pretrain, eval-every cap, export-pt-on-final-only,
      min-stage1-minutes=30, session-start-monotonic, xla_cache.tar staging.
  Plus an 8-device simulated CPU compile+step smoke.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _quad_rbf_inputs(seed: int, B: int, T: int, D: int, V: int):
    rng = np.random.default_rng(seed)
    h = jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
    q = jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
    w = jnp.asarray(rng.normal(size=(V, D)).astype(np.float32))
    b = jnp.asarray(rng.normal(size=(V,)).astype(np.float32))
    c = jnp.asarray(0.3, dtype=jnp.float32)
    t_np = rng.integers(0, V, size=(B, T), dtype=np.int32)
    t_np[0, 0] = -100
    t_np[-1, -1] = V + 2  # OOB target
    return h, q, w, b, c, jnp.asarray(t_np)


# ---------------------------------------------------------------------------
# A1: pure-XLA vocab-blocked online-LSE CE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compute_dtype", [jnp.float32, jnp.bfloat16])
def test_vblock_quad_rbf_ce_fwd_bwd_parity(compute_dtype) -> None:
    from jax_pretrain import losses

    B, T, D, V = 2, 9, 8, 37  # non-divisible T and V exercise tail blocks
    h, q, w, b, c, t = _quad_rbf_inputs(7, B, T, D, V)
    z_w = 1e-3
    atol = 1e-4 if compute_dtype == jnp.float32 else 5e-3

    def _loss(backend: str, x, qc, wc, cc, bc):
        return losses.chunked_quad_rbf_cross_entropy_jax(
            x,
            qc,
            wc,
            cc,
            t,
            vocab_bias=bc,
            t_chunk=4,
            z_loss_weight=z_w,
            compute_dtype=compute_dtype,
            ce_backend=backend,
            v_block_size=16,
        )

    lv, gv = jax.value_and_grad(
        lambda *a: _loss("vblock", *a), argnums=(0, 1, 2, 3, 4)
    )(h, q, w, c, b)
    lr, gr = jax.value_and_grad(
        lambda *a: _loss("concat_k", *a), argnums=(0, 1, 2, 3, 4)
    )(h, q, w, c, b)
    assert float(lv) == pytest.approx(float(lr), rel=1e-4, abs=atol)
    for a, bb in zip(gv, gr):
        np.testing.assert_allclose(
            np.asarray(a, dtype=np.float32),
            np.asarray(bb, dtype=np.float32),
            rtol=1e-3 if compute_dtype == jnp.bfloat16 else 1e-5,
            atol=atol,
        )

    # concat_k_vblock alias resolves to the same pure-XLA path.
    l_alias = _loss("concat_k_vblock", h, q, w, c, b)
    assert float(l_alias) == pytest.approx(float(lv), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("E", [1, 2, 3])
def test_vblock_stacked_quad_rbf_ce_parity_multi_exit(E: int) -> None:
    from jax_pretrain import losses

    B, T, D, V = 2, 9, 8, 37
    rng = np.random.default_rng(11 + E)
    hs = [
        jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
        for _ in range(E)
    ]
    qs = [
        jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
        for _ in range(E)
    ]
    w, b, c, t = _quad_rbf_inputs(3, B, T, D, V)[2:]
    w_ex = jnp.asarray(np.full((E,), 1.0 / E), dtype=jnp.float32)
    z_w = 1e-3

    def _sum(backend: str, hh, qq, ww, cc):
        if E == 1:
            ls = losses.chunked_quad_rbf_cross_entropy_jax(
                hh[0],
                qq[0],
                ww,
                cc,
                t,
                vocab_bias=b,
                t_chunk=3,
                z_loss_weight=z_w,
                compute_dtype=jnp.float32,
                ce_backend=backend,
                v_block_size=16,
            )
            return ls
        ls = losses.stacked_quad_rbf_cross_entropy_jax(
            list(hh),
            list(qq),
            ww,
            cc,
            t,
            vocab_bias=b,
            t_chunk=3,
            z_loss_weight=z_w,
            compute_dtype=jnp.float32,
            ce_backend=backend,
            v_block_size=16,
        )
        return jnp.sum(w_ex * ls)

    lv, gv = jax.value_and_grad(
        lambda hh, qq, ww, cc: _sum("vblock", hh, qq, ww, cc),
        argnums=(0, 1, 2, 3),
    )(hs, qs, w, c)
    lr, gr = jax.value_and_grad(
        lambda hh, qq, ww, cc: _sum("concat_k", hh, qq, ww, cc),
        argnums=(0, 1, 2, 3),
    )(hs, qs, w, c)
    assert float(lv) == pytest.approx(float(lr), rel=1e-5, abs=1e-5)
    for a, bb in zip(gv, gr):
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(bb), rtol=1e-4, atol=1e-4
        )


def test_vblock_linear_ce_parity_single_and_stacked() -> None:
    from jax_pretrain import losses

    B, T, D, V = 2, 7, 8, 29
    rng = np.random.default_rng(21)
    h = jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
    h2 = jnp.asarray(rng.normal(size=(B, T, D)).astype(np.float32))
    w = jnp.asarray(rng.normal(size=(V, D)).astype(np.float32))
    b = jnp.asarray(rng.normal(size=(V,)).astype(np.float32))
    t = jnp.asarray(rng.integers(0, V, size=(B, T), dtype=np.int32))
    t = t.at[0, 0].set(-100)

    for backend in ("vblock", "concat_k_vblock"):
        lv, gv = jax.value_and_grad(
            lambda x, ww, bb: losses.chunked_linear_cross_entropy_jax(
                x,
                ww,
                t,
                vocab_bias=bb,
                chunk_size=8,
                z_loss_weight=1e-3,
                compute_dtype=jnp.float32,
                ce_backend=backend,
                v_block_size=8,
            ),
            argnums=(0, 1, 2),
        )(h, w, b)
        lr, gr = jax.value_and_grad(
            lambda x, ww, bb: losses.chunked_linear_cross_entropy_jax(
                x,
                ww,
                t,
                vocab_bias=bb,
                chunk_size=8,
                z_loss_weight=1e-3,
                compute_dtype=jnp.float32,
                ce_backend="concat_k",
            ),
            argnums=(0, 1, 2),
        )(h, w, b)
        assert float(lv) == pytest.approx(float(lr), rel=1e-5, abs=1e-5)
        for a, bb in zip(gv, gr):
            np.testing.assert_allclose(np.asarray(a), np.asarray(bb), atol=1e-4)

    lvs = losses.stacked_linear_cross_entropy_jax(
        [h, h2],
        w,
        t,
        vocab_bias=b,
        chunk_size=8,
        z_loss_weight=1e-3,
        compute_dtype=jnp.float32,
        ce_backend="vblock",
        v_block_size=8,
    )
    lrs = losses.stacked_linear_cross_entropy_jax(
        [h, h2],
        w,
        t,
        vocab_bias=b,
        chunk_size=8,
        z_loss_weight=1e-3,
        compute_dtype=jnp.float32,
        ce_backend="concat_k",
    )
    np.testing.assert_allclose(np.asarray(lvs), np.asarray(lrs), atol=1e-5)


def test_vblock_auto_selection_and_ce_t_chunk_memory_cap(monkeypatch) -> None:
    from jax_pretrain import losses

    assert losses._should_use_vblock_ce("concat_k_vblock", 145) is True
    assert losses._should_use_vblock_ce("vblock", 145) is True
    assert losses._should_use_vblock_ce("concat_k", 145) is False
    assert losses._should_use_pallas_ce("vblock", 145) is False
    assert losses._should_use_pallas_ce("concat_k_vblock", 145) is False

    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    assert losses._should_use_vblock_ce("auto", 4096) is True
    assert losses._should_use_vblock_ce("concat_k", 4096) is True
    assert losses._should_use_vblock_ce("auto", 145) is False

    budget = 768 * 1024 * 1024
    V = 248320
    t_auto = losses.default_ce_t_chunk(
        2048,
        device_kind="TPU v5 lite",
        batch_local=8,
        n_exits=3,
        vocab_size=V,
    )
    assert 0 < t_auto < 256
    assert 8 * 3 * t_auto * V * 4 <= budget
    # Legacy small-local default stays 256 on v5e / 512 on v6e.
    assert losses.default_ce_t_chunk(2048, device_kind="TPU v5 lite") == 256
    assert losses.default_ce_t_chunk(2048, device_kind="TPU v6e") == 512
    # Explicit plan t_chunk=32 with B_local=4, E=3 is preserved (fits budget).
    assert (
        losses._cap_t_chunk_for_logit_budget(32, 4, 3, V) == 32
    )
    # Large B_local explicit t_chunk is still capped to never OOM 16 GiB.
    capped = losses._cap_t_chunk_for_logit_budget(256, 8, 3, V)
    assert capped < 256
    assert 8 * 3 * capped * V * 4 <= budget
    # _resolve_t_chunk applies the same cap when t_chunk is explicit.
    tc = losses._resolve_t_chunk(
        2048, 8, 1024, 256, n_exits=3, vocab_size=V
    )
    assert tc <= capped


# ---------------------------------------------------------------------------
# A2: pure-XLA tiled causal GQA attention
# ---------------------------------------------------------------------------


def test_tiled_causal_gqa_attention_fwd_bwd_parity_t512() -> None:
    from jax_pretrain import model as jm

    rng = np.random.default_rng(5)
    B, T, H, Hk, D = 1, 512, 12, 4, 16
    q = jnp.asarray(rng.normal(size=(B, T, H, D)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(B, T, Hk, D)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(B, T, Hk, D)).astype(np.float32))
    w = jnp.asarray(rng.normal(size=(B, T, H, D)).astype(np.float32))

    ref = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    out = jm.tiled_causal_gqa_attention(q, k, v, block_q=64, block_kv=64)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-5, atol=1e-5)

    def _loss(fn, q_, k_, v_):
        return jnp.sum(fn(q_, k_, v_) * w)

    f_tiled = lambda q_, k_, v_: _loss(jm.tiled_causal_gqa_attention, q_, k_, v_)
    f_ref = lambda q_, k_, v_: _loss(
        lambda a, b_, c_: jax.nn.dot_product_attention(a, b_, c_, is_causal=True),
        q_,
        k_,
        v_,
    )
    gt = jax.grad(f_tiled, argnums=(0, 1, 2))(q, k, v)
    gr = jax.grad(f_ref, argnums=(0, 1, 2))(q, k, v)
    for a, bb in zip(gt, gr):
        np.testing.assert_allclose(np.asarray(a), np.asarray(bb), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "T,bq,bkv", [(1, 8, 8), (17, 8, 16), (130, 32, 16), (512, 64, 64)]
)
def test_tiled_causal_attention_edges(T: int, bq: int, bkv: int) -> None:
    from jax_pretrain import model as jm

    rng = np.random.default_rng(T + bq)
    q = jnp.asarray(rng.normal(size=(1, T, 4, 8)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(1, T, 2, 8)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(1, T, 2, 8)).astype(np.float32))
    out = jm.tiled_causal_gqa_attention(q, k, v, block_q=bq, block_kv=bkv)
    ref = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-5, atol=1e-5)
    if T == 1:
        # Single token: each query head attends only to its own value vector.
        v_rep = jnp.repeat(v[:, 0, :, :], 2, axis=1)
        np.testing.assert_allclose(
            np.asarray(out[:, 0, :, :]), np.asarray(v_rep), atol=1e-6
        )


def test_attention_backend_dispatch_tiled_and_sdpa_parity() -> None:
    from jax_pretrain import model as jm

    cfg = SimpleNamespace(
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        per_head_qk_norm=True,
        use_gated_attn=True,
        norm_eps=1e-6,
    )
    rng = np.random.default_rng(42)
    dim = 32
    params = {
        "qkv_proj.weight": jnp.asarray(
            rng.normal(size=((4 + 2 * 2) * 8, dim)).astype(np.float32)
        ),
        "q_norm.weight": jnp.ones((4, 8), jnp.float32),
        "k_norm.weight": jnp.ones((2, 8), jnp.float32),
        "gate_proj.weight": jnp.asarray(
            rng.normal(size=(4, dim)).astype(np.float32)
        ),
        "gate_proj.bias": jnp.zeros((4,), jnp.float32),
        "o_proj.weight": jnp.asarray(
            rng.normal(size=(dim, dim)).astype(np.float32)
        ),
    }
    T = 32
    x = jnp.asarray(rng.normal(size=(1, T, dim)).astype(np.float32))
    cos = jnp.ones((1, T, 1, 4), jnp.float32)
    sin = jnp.zeros((1, T, 1, 4), jnp.float32)
    out_sdpa = jm._gqa_attention_p(
        params, cfg, x, cos, sin, jnp.float32, attn_backend="sdpa"
    )
    out_tiled = jm._gqa_attention_p(
        params,
        cfg,
        x,
        cos,
        sin,
        jnp.float32,
        attn_backend="tiled_xla",
        attn_block_q=16,
        attn_block_kv=16,
    )
    np.testing.assert_allclose(
        np.asarray(out_tiled), np.asarray(out_sdpa), rtol=1e-5, atol=1e-5
    )
    g_sdpa = jax.grad(
        lambda p, xx: jnp.sum(
            jm._gqa_attention_p(
                p, cfg, xx, cos, sin, jnp.float32, attn_backend="sdpa"
            )
        )
    )(params, x)
    g_tiled = jax.grad(
        lambda p, xx: jnp.sum(
            jm._gqa_attention_p(
                p,
                cfg,
                xx,
                cos,
                sin,
                jnp.float32,
                attn_backend="tiled_xla",
                attn_block_q=16,
                attn_block_kv=16,
            )
        )
    )(params, x)
    assert set(g_sdpa) == set(g_tiled)
    for key in g_sdpa:
        np.testing.assert_allclose(
            np.asarray(g_tiled[key]), np.asarray(g_sdpa[key]), rtol=1e-4, atol=1e-4
        )


def test_auto_attn_backend_tpu_t512_selects_tiled(monkeypatch) -> None:
    from jax_pretrain import model as jm

    calls = {"tiled": 0}
    orig = jm.tiled_causal_gqa_attention

    def _spy(*a, **kw):
        calls["tiled"] += 1
        return orig(*a, **kw)

    monkeypatch.setattr(jm, "tiled_causal_gqa_attention", _spy)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    cfg = SimpleNamespace(
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        per_head_qk_norm=False,
        use_gated_attn=False,
        norm_eps=1e-6,
    )
    rng = np.random.default_rng(0)
    dim = 16
    params = {
        "qkv_proj.weight": jnp.asarray(
            rng.normal(size=((2 + 2 * 1) * 8, dim)).astype(np.float32)
        ),
        "q_norm.weight": jnp.ones((2, 8), jnp.float32),
        "k_norm.weight": jnp.ones((1, 8), jnp.float32),
        "o_proj.weight": jnp.asarray(
            rng.normal(size=(dim, dim)).astype(np.float32)
        ),
    }
    for T, expected in ((512, 1), (128, 0)):
        calls["tiled"] = 0
        x = jnp.zeros((1, T, dim), jnp.float32)
        cos = jnp.ones((1, T, 1, 4), jnp.float32)
        sin = jnp.zeros((1, T, 1, 4), jnp.float32)
        jm._gqa_attention_p(
            params, cfg, x, cos, sin, jnp.float32, attn_backend="auto"
        )
        assert calls["tiled"] == expected


# ---------------------------------------------------------------------------
# A8: skip logging-only grad_norm on non-log steps
# ---------------------------------------------------------------------------


def test_grad_norm_skipped_when_disabled() -> None:
    from config import get_preset_config
    from jax_pretrain import optim as jo
    from jax_pretrain import model as jm
    from jax_pretrain.train_tpu import (
        _GradNormAwareStep,
        _Sharding,
        _make_train_step,
    )

    cfg = get_preset_config(
        "looped_engram_100m_v4",
        vocab_size=64,
        dim=32,
        d_emb=8,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=16,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=1,
        max_loops=2,
        use_engram=False,
        engram_d_head=4,
        engram_2gram_primes=(17, 19, 23, 29),
        engram_3gram_primes=(31, 37, 41, 43),
        engram_dropout=0.0,
        eot_token_id=63,
        nope_layer_indices=(),
        engram_core_layer_idx=0,
        ce_chunk_size=8,
    )
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jo.build_optimizer(
        cfg, params, optimizer_name="adamw", lr=1e-3, grad_clip_norm=1.0
    )
    opt_state = tx.init(params)
    sharding = _Sharding(params, shard_engram=False)
    opt_sharding = sharding.opt_state_sharding(opt_state)
    params_base = jax.tree_util.tree_map(lambda x: jnp.array(x), params)
    opt_base = jax.tree_util.tree_map(lambda x: jnp.array(x), opt_state)
    step = _make_train_step(
        cfg,
        tx,
        grad_accum=1,
        compute_dtype=jnp.float32,
        remat_core=False,
        deep_supervision="final_only",
        ce_chunk_size=cfg.ce_chunk_size,
        num_loops=1,
        sharding=sharding,
        opt_sharding_tree=opt_sharding,
    )
    assert isinstance(step, _GradNormAwareStep)
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.integers(0, 64, size=(2, 16), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 64, size=(2, 16), dtype=np.int32))
    mb = {
        "input_ids": jax.device_put(x, sharding.data),
        "target_ids": jax.device_put(y, sharding.data),
    }
    key = jax.device_put(jax.random.PRNGKey(5), sharding.replicated)
    params_d = sharding.put_params(jax.tree_util.tree_map(lambda x: jnp.array(x), params_base))
    opt_d = sharding.put_opt_state(
        jax.tree_util.tree_map(lambda x: jnp.array(x), opt_base), opt_sharding
    )
    _, _, _, m_skip = step(params_d, opt_d, key, mb, want_grad_norm=False)
    assert bool(m_skip["finite"]) is True
    assert float(m_skip["grad_norm"]) == 0.0
    params_d = sharding.put_params(jax.tree_util.tree_map(lambda x: jnp.array(x), params_base))
    opt_d = sharding.put_opt_state(
        jax.tree_util.tree_map(lambda x: jnp.array(x), opt_base), opt_sharding
    )
    _, _, _, m_on = step(params_d, opt_d, key, mb)
    assert bool(m_on["finite"]) is True
    assert float(m_on["grad_norm"]) > 0.0


# ---------------------------------------------------------------------------
# C5: manifest val shard inside train sources
# ---------------------------------------------------------------------------


def test_manifest_val_shard_inside_train_warns_and_disjoint(tmp_path: Path) -> None:
    from jax_pretrain.data import discover_shards

    (tmp_path / "train0.bin").write_bytes(
        np.arange(64, dtype=np.uint32).tobytes()
    )
    (tmp_path / "val0.bin").write_bytes(
        np.arange(64, dtype=np.uint32).tobytes()
    )
    (tmp_path / "val1.bin").write_bytes(
        np.arange(64, dtype=np.uint32).tobytes()
    )
    manifest = {
        "sources": [
            {
                "name": "main",
                "weight": 1.0,
                "shards": ["train0.bin", "val0.bin"],
            }
        ],
        "val_shards": ["val0.bin", "val1.bin"],
    }
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sources, val_paths = discover_shards(str(mp))
    assert any(issubclass(w.category, RuntimeWarning) for w in rec)
    train_set = {p for s in sources for p in s.paths}
    assert set(val_paths).isdisjoint(train_set)
    assert any(v.endswith("val1.bin") for v in val_paths)
    # Dual-listed val0 is removed from training sources and kept for val.
    assert any(v.endswith("val0.bin") for v in val_paths)
    assert not any(p.endswith("val0.bin") for p in train_set)


# ---------------------------------------------------------------------------
# D1-D5, C4, A3: plan, builders, orchestrator behavior
# ---------------------------------------------------------------------------


def test_kaggle_plan_optimization_fields() -> None:
    from jax_pretrain import plan as plan_mod

    plan = plan_mod.load_plan()
    assert plan["mode"] == "pretrain"
    assert plan_mod.resolve_mode(plan, "") == "pretrain"
    extra = plan["extra_args"]
    assert extra["batch-size"] == 32
    assert extra["grad-accum"] == 2
    assert extra["ce-t-chunk"] == 32
    assert extra["eot-token-id"] == "248044,248046"
    cli = plan_mod.extra_args_to_cli(plan)
    assert "--ce-t-chunk" in cli
    assert cli[cli.index("--eot-token-id") + 1] == "248044,248046"
    assert "--batch-size" in cli and cli[cli.index("--batch-size") + 1] == "32"


def test_d1_d4_d5_arg_builders(tmp_path: Path) -> None:
    from jax_pretrain import ablate_and_pretrain as ap

    parser = ap.build_parser()
    defaults = parser.parse_args([])
    assert defaults.min_stage1_minutes == pytest.approx(30.0)

    args = parser.parse_args([
        "--data-path", "https://example.com/manifest.json",
        "--batch-size", "8",
        "--seq-len", "2048",
        "--grad-accum", "8",
    ])
    a_args = ap.build_ablation_train_args(
        args,
        variant="looped_engram_100m_v4",
        out_dir=tmp_path / "a",
        ablation_steps=1526,
        backup_url="https://example.com/abl",
        max_wall_mins=100.0,
        session_start_monotonic=1234.5,
    )
    assert a_args[a_args.index("--eval-every") + 1] == "250"
    assert a_args[a_args.index("--session-start-monotonic") + 1] == "1234.500000"
    a_small = ap.build_ablation_train_args(
        args,
        variant="looped_engram_100m_v4",
        out_dir=tmp_path / "b",
        ablation_steps=37,
        backup_url="",
        max_wall_mins=100.0,
        session_start_monotonic=1234.5,
    )
    assert a_small[a_small.index("--eval-every") + 1] == "37"

    s1 = ap.build_stage1_train_args(
        args,
        variant="looped_engram_100m_v4",
        out_dir=tmp_path / "s1",
        resume_target="auto",
        backup_url="https://example.com/s1",
        max_wall_mins=100.0,
        session_start_monotonic=1234.5,
    )
    assert s1[s1.index("--session-start-monotonic") + 1] == "1234.500000"


def test_d1_mode_pretrain_skips_ablation_single_call(tmp_path: Path) -> None:
    from jax_pretrain import ablate_and_pretrain as ap
    from jax_pretrain import train_tpu

    calls: list[list[str]] = []

    def fake_train(argv: list[str]) -> int:
        calls.append(list(argv))
        return 0

    plan = {
        "version": 1,
        "mode": "pretrain",
        "candidate_variants": ["looped_engram_100m_v4"],
        "stage1_variant": "looped_engram_100m_v4",
        "stage1_max_tokens": 20_000_000_000,
        "max_wall_minutes": 515.0,
        "extra_args": {"batch-size": 32, "grad-accum": 2, "ce-t-chunk": 32},
    }
    now = time.monotonic()
    rc = ap.run_ablate_and_pretrain(
        ["--synthetic", "--out-dir", str(tmp_path / "run")],
        train_fn=fake_train,
        upload_fn=lambda *_a: True,
        check_existing_fn=lambda *_a, **_k: None,
        t_start=now,
        plan=plan,
    )
    assert rc == 0
    assert len(calls) == 1
    parsed = train_tpu.build_parser().parse_args(calls[0])
    assert parsed.config_variant == "looped_engram_100m_v4"
    assert parsed.max_tokens == 20_000_000_000
    assert parsed.grad_accum == 2
    assert parsed.batch_size == 32
    assert parsed.ce_t_chunk == 32
    assert parsed.session_start_monotonic == pytest.approx(now, abs=1.0)
    # No Phase-A ablation candidate was executed.
    assert not (tmp_path / "run" / "ablation" / "looped_engram_100m_v4").exists()


def test_d3_phase_a_xla_cache_staged_into_stage1_dir(tmp_path: Path) -> None:
    from jax_pretrain import ablate_and_pretrain as ap

    run_dir = tmp_path / "run"
    xla_bytes = {"looped_engram_100m_v2b": b"cache-v2b", "looped_engram_100m_v2c": b"cache-v2c"}

    def fake_train(argv: list[str]) -> int:
        variant = argv[argv.index("--config-variant") + 1]
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        if "--resume" not in argv:
            (out_dir / "metrics.jsonl").write_text(
                json.dumps(
                    {"step": 2, "tokens_seen": 256, "loss": 4.0, "tok_per_s": 50000.0}
                )
                + "\n"
                + json.dumps(
                    {
                        "step": 2,
                        "tokens_seen": 256,
                        "val_loss": 3.1 if variant.endswith("v2c") else 3.4,
                        "val_ppl": 22.2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (out_dir / "ckpt_latest_jax.tar").write_bytes(b"ckpt-" + variant.encode())
            (out_dir / "xla_cache.tar").write_bytes(xla_bytes[variant])
        return 0

    plan = {
        "version": 1,
        "mode": "ablate-and-pretrain",
        "candidate_variants": ["looped_engram_100m_v2b", "looped_engram_100m_v2c"],
        "tie_break_preferred": "looped_engram_100m_v2b",
        "ablation_backup_url": "",
        "stage1_backup_url": "",
    }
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
        upload_fn=lambda *_a: True,
        check_existing_fn=lambda *_a, **_k: None,
        plan=plan,
    )
    assert rc == 0
    staged = run_dir / "stage1" / "xla_cache.tar"
    assert staged.is_file()
    assert staged.read_bytes() == xla_bytes["looped_engram_100m_v2c"]


def test_d2_export_pt_on_final_only_parser_and_source() -> None:
    from jax_pretrain import train_tpu

    defaults = train_tpu.build_parser().parse_args([])
    assert defaults.export_pt_on_final_only is True
    off = train_tpu.build_parser().parse_args(["--no-export-pt-on-final-only"])
    assert off.export_pt_on_final_only is False
    src = (REPO_ROOT / "jax_pretrain" / "train_tpu.py").read_text(encoding="utf-8")
    assert "stop_reason == \"completed\"" in src
    assert "export_pt_on_final_only" in src


def test_ce_backend_and_attn_backend_cli_choices() -> None:
    from jax_pretrain import train_tpu

    parser = train_tpu.build_parser()
    for ce in ("auto", "concat_k", "pallas", "vblock", "concat_k_vblock"):
        assert parser.parse_args(["--ce-backend", ce]).ce_backend == ce
    for attn in ("auto", "sdpa", "tiled_xla", "splash"):
        assert parser.parse_args(["--attn-backend", attn]).attn_backend == attn


# ---------------------------------------------------------------------------
# 8-device simulated CPU compile + step smoke (new backends wired)
# ---------------------------------------------------------------------------


def test_8_device_cpu_compile_smoke_vblock_tiled(tmp_path: Path) -> None:
    override = (
        "dim=32,n_heads=4,n_kv_heads=2,d_ff=64,d_emb=8,n_prelude_layers=1,"
        "n_core_layers=1,n_coda_layers=1,default_num_loops=1,max_loops=2,"
        "vocab_size=64,max_seq_len=16,eot_token_id=63,nope_layer_indices=(),"
        "engram_core_layer_idx=0,engram_2gram_primes=(17,19,23,29),"
        "engram_3gram_primes=(31,41,43,47),engram_dropout=0.0"
    )
    code = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from jax_pretrain import train_tpu
rc = train_tpu.main([
    "--synthetic", "--config-variant", "looped_engram_100m_v4",
    "--override-config", {override!r},
    "--seq-len", "16", "--batch-size", "8", "--grad-accum", "2",
    "--max-steps", "1", "--out-dir", {str(tmp_path)!r},
    "--log-every", "1", "--eval-every", "0", "--ckpt-every", "0",
    "--max-wall-mins", "0", "--no-export-pt", "--dtype", "fp32",
    "--ce-backend", "vblock", "--ce-t-chunk", "4", "--ce-v-block", "16",
    "--attn-backend", "tiled_xla", "--attn-block-q", "8", "--attn-block-kv", "8",
    "--eot-token-id", "63",
])
sys.exit(rc)
"""
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    assert "devices=8" in proc.stdout
    assert "[phase] xla compile + step 1" in proc.stdout
    assert (tmp_path / "metrics.jsonl").is_file()
