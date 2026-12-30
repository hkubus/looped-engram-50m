"""Comprehensive CPU/JAX/XLA HLO, parity, and mutant tests for Branch 4 (feat/kopt-jax-tpu).

Covers:
  1. A7 Cast-hoisted Concat-K CE & Stacked multi-exit CE:
     - Compiled XLA grad HLO has 0 bf16[V,D] / bf16[V,2*D] converts inside while body
       (+ mutant proving an unhoisted cast inside jax.checkpoint triggers converts).
     - Exact FP32/BF16 fwd + grad parity (dh, dq, dW, dc_det, db) vs dense reference.
     - Multi-exit Stacked Concat-K CE parity and tunable t_chunk / TPU heuristics.
     - Pallas Vocab-Outer fused Quad-RBF CE (fwd + custom_vjp) in CPU interpret mode
       matching dense reference to <1e-5 + automatic fallback on CPU/missing Pallas.
  2. A7 deep_supervision="stochastic":
     - 1/4-cadence deterministic aux exit schedule matching train.py:2119-2123.
     - Exact PyTorch LoopedTransformer vs JAX fwd + grad parity for aux active & inactive.
     - Traced lax.cond parity + unused exits omitted from static final-only HLO.
  3. A8 Selective remat (dots_saveable vs full vs none):
     - Compiled XLA HLO dot count strictly decreases: full > dots_saveable > none.
     - Exact gradient parity across all 3 policies + CLI --remat-policy / --no-remat-core.
  4. A8 3-bucket vmapped Muon NS5:
     - 50m_v4 (70 -> 3 scans) and 100m_v4 (84 -> 3 scans) bucket counts.
     - <1e-5 parity vs per-matrix NS5 in both fp32 and bf16 (+ mutant check).
  5. A8 SplashAttention:
     - Tuned BlockSizes (256 on v5e, 512 on v6e, fused bwd kernel).
     - ImportError guard fallback to jax.nn.dot_product_attention matching reference.
     - --splash-pad-head-dim flag (True pads 64->128; False keeps unpadded 64).
  6. B4 & Bug #14:
     - Async device_sharding double-buffering with grad_accum in PrefetchingDataLoader.
     - Gated finite host sync to log_every + device-side consecutive-NaN counter.
     - Exact MFU FLOP/tok formula (1.4768 GFLOP/tok vs bench_g4_turbo) & TPU v5 lite / v6e.
     - Kaggle wall-clock budget subtracts shutdown_budget_mins cleanly (<= max_wall_mins).
     - find_latest_checkpoint compares meta.json step (newer ckpt_step_N beats stale latest).
     - Offline Top-K KD shard loader (zero torch import) & chunked_quad_rbf_topk_kd_jax parity
       vs PyTorch losses.chunked_topk_kd_loss across forward/skew/reverse/jsd + end-to-end step.
"""

from __future__ import annotations

import builtins
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SMALL_V4_OVERRIDES: dict[str, Any] = dict(
    vocab_size=128,
    dim=64,
    d_emb=32,
    d_ff=128,
    n_heads=4,
    n_kv_heads=2,
    n_prelude_layers=1,
    n_core_layers=2,
    n_coda_layers=1,
    default_num_loops=4,
    max_loops=4,
    r_min_sup=1,
    engram_d_head=8,
    engram_2gram_primes=(31, 37),
    engram_3gram_primes=(41, 43),
    engram_core_layer_idx=1,
    ce_chunk_size=16,
    max_seq_len=64,
    eot_token_id=127,
)

SMALL_V4_OVERRIDE_STR = (
    "vocab_size=128,dim=64,d_emb=32,d_ff=128,n_heads=4,n_kv_heads=2,"
    "n_prelude_layers=1,n_core_layers=2,n_coda_layers=1,default_num_loops=4,"
    "max_loops=4,r_min_sup=1,engram_d_head=8,engram_2gram_primes=(31,37),"
    "engram_3gram_primes=(41,43),engram_core_layer_idx=1,ce_chunk_size=16,"
    "max_seq_len=64,eot_token_id=127"
)


def _purge_torch_modules() -> dict[str, Any]:
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k == "torch" or k.startswith("torch.") or k == "torch_xla" or k.startswith("torch_xla.")
    }
    for k in saved:
        sys.modules.pop(k, None)
    return saved


def _restore_torch_modules(saved: dict[str, Any]) -> None:
    sys.modules.update(saved)


def _count_while_bf16_weight_converts(hlo_text: str, V: int, D: int) -> list[str]:
    """Return HLO lines converting [V, D] or [V, 2*D] to bf16 inside any while/remat body."""
    hits: list[str] = []
    for ln in hlo_text.splitlines():
        if ("while/body" in ln or "rematted_computation" in ln) and "convert(" in ln:
            if f"bf16[{V},{D}]" in ln or f"bf16[{V},{2 * D}]" in ln:
                hits.append(ln.strip())
    return hits


# ---------------------------------------------------------------------------
# 1. A7: XLA grad HLO 0-convert-in-while check (+ mutant)
# ---------------------------------------------------------------------------


def test_ce_grad_hlo_zero_bf16_weight_converts_in_while_body() -> None:
    """Single, stacked Quad-RBF, and linear CE grad HLOs must have 0 bf16[V,*] converts in while."""
    from jax_pretrain.losses import (
        chunked_linear_cross_entropy_jax,
        chunked_quad_rbf_cross_entropy_jax,
        stacked_quad_rbf_cross_entropy_jax,
    )

    B, T, D, V = 2, 32, 64, 256
    h = jnp.ones((B, T, D), jnp.float32)
    q = jnp.ones((B, T, D), jnp.float32)
    w = jnp.ones((V, D), jnp.float32)
    b = jnp.zeros((V,), jnp.float32)
    c = jnp.array(0.25, jnp.float32)
    t = jnp.zeros((B, T), jnp.int32)

    # Single-exit Concat-K Quad-RBF CE
    fn_quad = jax.jit(
        jax.value_and_grad(
            lambda h_, q_, w_, c_, b_: chunked_quad_rbf_cross_entropy_jax(
                h_, q_, w_, c_, t, vocab_bias=b_, t_chunk=8, z_loss_weight=1e-4,
                compute_dtype=jnp.bfloat16, ce_backend="concat_k",
            ),
            argnums=(0, 1, 2, 3, 4),
        )
    )
    hlo_quad = fn_quad.lower(h, q, w, c, b).compile().as_text()
    assert _count_while_bf16_weight_converts(hlo_quad, V, D) == []

    # Stacked multi-exit Concat-K Quad-RBF CE (E=3)
    fn_stacked = jax.jit(
        jax.value_and_grad(
            lambda hs_, qs_, w_, c_, b_: jnp.sum(
                stacked_quad_rbf_cross_entropy_jax(
                    hs_, qs_, w_, c_, t, vocab_bias=b_, t_chunk=8, z_loss_weight=1e-4,
                    compute_dtype=jnp.bfloat16, ce_backend="concat_k",
                )
            ),
            argnums=(0, 1, 2, 3, 4),
        )
    )
    hs = jnp.ones((3, B, T, D), jnp.float32)
    qs = jnp.ones((3, B, T, D), jnp.float32)
    hlo_stacked = fn_stacked.lower(hs, qs, w, c, b).compile().as_text()
    assert _count_while_bf16_weight_converts(hlo_stacked, V, D) == []

    # Standard linear CE
    fn_lin = jax.jit(
        jax.value_and_grad(
            lambda h_, w_, b_: chunked_linear_cross_entropy_jax(
                h_, w_, t, vocab_bias=b_, t_chunk=8, compute_dtype=jnp.bfloat16
            ),
            argnums=(0, 1, 2),
        )
    )
    hlo_lin = fn_lin.lower(h, w, b).compile().as_text()
    assert _count_while_bf16_weight_converts(hlo_lin, V, D) == []

    # Mutant test: putting w.astype(bf16) INSIDE @jax.checkpoint inside lax.scan
    # MUST be caught by our HLO detector (proving the assertion is non-vacuous).
    def unhoisted_mutant(h_, w_):
        x_chunks = h_.reshape(4, B, 8, D)

        @jax.checkpoint
        def body(x_c):
            return jnp.sum(jnp.einsum("btd,vd->btv", x_c.astype(jnp.bfloat16), w_.astype(jnp.bfloat16), preferred_element_type=jnp.float32))

        acc, _ = jax.lax.scan(lambda c_, xc: (c_ + body(xc), None), jnp.float32(0.0), x_chunks)
        return acc

    hlo_mut = jax.jit(jax.value_and_grad(unhoisted_mutant, argnums=(0, 1))).lower(h, w).compile().as_text()
    assert len(_count_while_bf16_weight_converts(hlo_mut, V, D)) >= 1


# ---------------------------------------------------------------------------
# 2. A7: Concat-K, Stacked Concat-K, and Pallas Vocab-Outer CE fwd+grad parity
# ---------------------------------------------------------------------------


def _dense_quad_rbf_ce_ref(h, q, w, c, b, t, ignore_index=-100, z_w=0.0):
    from jax_pretrain.model import _quad_rbf_w_h2

    V = w.shape[0]
    w_h2 = _quad_rbf_w_h2(w, jnp.float32)
    c_cl = jnp.clip(c.astype(jnp.float32), 0.0, 1.0)
    logits = jnp.einsum("btd,vd->btv", h, w) + c_cl * jnp.einsum("btd,vd->btv", q, w_h2)
    if b is not None:
        logits = logits + b
    lse = jax.scipy.special.logsumexp(logits, axis=-1)
    valid = (t != ignore_index) & (t >= 0) & (t < V)
    safe_t = jnp.where(valid, t, 0)
    tl = jnp.take_along_axis(logits, safe_t[..., None], axis=-1).squeeze(-1)
    mask = valid.astype(jnp.float32)
    ce = (lse - tl) * mask
    if z_w != 0.0:
        ce = ce + z_w * (lse**2) * mask
    return jnp.sum(ce) / jnp.maximum(jnp.sum(mask), 1.0)


@pytest.mark.parametrize("use_bias", [True, False])
def test_concat_k_and_pallas_quad_rbf_ce_fwd_grad_parity(use_bias: bool) -> None:
    """Concat-K, Stacked Concat-K, and Pallas vocab-outer CE match dense ref in fwd + grad."""
    from jax_pretrain.losses import (
        chunked_quad_rbf_cross_entropy_jax,
        default_ce_t_chunk,
        default_pallas_ce_blocks,
        pallas_vocab_outer_quad_rbf_ce_jax,
        stacked_quad_rbf_cross_entropy_jax,
    )

    rng = np.random.default_rng(123 if use_bias else 456)
    # Non-divisible T=21 and V=145 exercise tail padding and vocab masking!
    B, T, D, V = 2, 21, 16, 145
    h0 = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
    q0 = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
    h1 = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
    q1 = jnp.array(rng.normal(size=(B, T, D)).astype(np.float32))
    w = jnp.array(rng.normal(size=(V, D)).astype(np.float32))
    b = jnp.array(rng.normal(size=(V,)).astype(np.float32)) if use_bias else None
    c = jnp.array(0.35, dtype=jnp.float32)
    t_np = rng.integers(0, V, size=(B, T), dtype=np.int32)
    t_np[0, 0] = -100
    t_np[1, 5] = V + 3  # OOB target
    t = jnp.array(t_np)
    z_w = 1e-4

    argnums = (0, 1, 2, 3, 4) if use_bias else (0, 1, 2, 3)

    def ref_fn(h_, q_, w_, c_, b_=None):
        return _dense_quad_rbf_ce_ref(h_, q_, w_, c_, b_, t, z_w=z_w)

    def ck_fn(h_, q_, w_, c_, b_=None):
        return chunked_quad_rbf_cross_entropy_jax(
            h_, q_, w_, c_, t, vocab_bias=b_, t_chunk=8, z_loss_weight=z_w,
            compute_dtype=jnp.float32, ce_backend="concat_k",
        )

    def pl_fn(h_, q_, w_, c_, b_=None):
        return pallas_vocab_outer_quad_rbf_ce_jax(
            h_, q_, w_, c_, t, vocab_bias=b_, z_loss_weight=z_w,
            compute_dtype=jnp.float32, block_t=8, block_v=64, interpret=True,
        )

    args = (h0, q0, w, c, b) if use_bias else (h0, q0, w, c)
    l_ref, g_ref = jax.value_and_grad(ref_fn, argnums=argnums)(*args)
    l_ck, g_ck = jax.value_and_grad(ck_fn, argnums=argnums)(*args)
    l_pl, g_pl = jax.value_and_grad(pl_fn, argnums=argnums)(*args)

    assert float(l_ck) == pytest.approx(float(l_ref), rel=1e-5, abs=1e-5)
    assert float(l_pl) == pytest.approx(float(l_ref), rel=1e-5, abs=1e-5)
    for gr, gc, gp in zip(g_ref, g_ck, g_pl):
        np.testing.assert_allclose(np.asarray(gc), np.asarray(gr), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=1e-4, atol=1e-5)

    # Stacked multi-exit Concat-K and Pallas (E=2) with weights (0.3, 0.7)
    w_ex = jnp.array([0.3, 0.7], dtype=jnp.float32)

    def ref_multi(h0_, q0_, h1_, q1_, w_, c_):
        return 0.3 * ref_fn(h0_, q0_, w_, c_, b) + 0.7 * ref_fn(h1_, q1_, w_, c_, b)

    def st_multi(h0_, q0_, h1_, q1_, w_, c_):
        ls = stacked_quad_rbf_cross_entropy_jax(
            [h0_, h1_], [q0_, q1_], w_, c_, t, vocab_bias=b, t_chunk=8,
            z_loss_weight=z_w, compute_dtype=jnp.float32, ce_backend="concat_k",
        )
        return jnp.sum(w_ex * ls)

    def pl_multi(h0_, q0_, h1_, q1_, w_, c_):
        ls = stacked_quad_rbf_cross_entropy_jax(
            [h0_, h1_], [q0_, q1_], w_, c_, t, vocab_bias=b,
            z_loss_weight=z_w, compute_dtype=jnp.float32,
            ce_backend="pallas", pallas_interpret=True, block_t=8, block_v=64,
        )
        return jnp.sum(w_ex * ls)

    lm_ref, gm_ref = jax.value_and_grad(ref_multi, argnums=(0, 1, 2, 3, 4, 5))(h0, q0, h1, q1, w, c)
    lm_st, gm_st = jax.value_and_grad(st_multi, argnums=(0, 1, 2, 3, 4, 5))(h0, q0, h1, q1, w, c)
    lm_pl, gm_pl = jax.value_and_grad(pl_multi, argnums=(0, 1, 2, 3, 4, 5))(h0, q0, h1, q1, w, c)

    assert float(lm_st) == pytest.approx(float(lm_ref), rel=1e-5, abs=1e-5)
    assert float(lm_pl) == pytest.approx(float(lm_ref), rel=1e-5, abs=1e-5)
    for gr, gs, gp in zip(gm_ref, gm_st, gm_pl):
        np.testing.assert_allclose(np.asarray(gs), np.asarray(gr), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), rtol=1e-4, atol=1e-5)

    # Verify TPU v5e / v6e tile selection heuristics and clean CPU fallback.
    assert default_ce_t_chunk(2048, device_kind="TPU v5 lite") == 256
    assert default_ce_t_chunk(2048, device_kind="TPU v6e") == 512
    assert default_ce_t_chunk(2048, device_kind="cpu") == 0
    assert default_pallas_ce_blocks(2048, 248320, device_kind="TPU v5 lite") == (128, 2048)
    assert default_pallas_ce_blocks(2048, 248320, device_kind="TPU v6e") == (256, 4096)

    # Automatic fallback when Pallas is unavailable.
    import jax_pretrain.losses as jlosses

    with mock.patch.object(jlosses, "_pl", None):
        assert not jlosses.has_pallas_tpu_ce()
        l_fb = jlosses.pallas_vocab_outer_quad_rbf_ce_jax(
            h0, q0, w, c, t, vocab_bias=b, z_loss_weight=z_w, compute_dtype=jnp.float32
        )
        assert float(l_fb) == pytest.approx(float(l_ref), rel=1e-5, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. A7: deep_supervision="stochastic" equivalence & zero unused exits
# ---------------------------------------------------------------------------


def test_deep_supervision_stochastic_cadence_pytorch_parity_and_no_unused_exits() -> None:
    """ds='stochastic' matches PyTorch train.py cadence + LoopedTransformer loss/grads."""
    import torch

    from config import get_preset_config
    from jax_pretrain.checkpoint import torch_state_dict_to_jax_params
    from jax_pretrain.engram_cpu import EngramCPUHasher
    from jax_pretrain.losses import compute_multi_exit_loss, stochastic_aux_exit
    from model import build_model

    # 1. Cadence check matching train.py:2119-2123 for R=4, r_min_sup=1 (aux choices: 1, 2).
    seq = [stochastic_aux_exit(m, num_loops=4, r_min_sup=1) for m in range(16)]
    assert seq == [1, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1]
    assert sum(1 for x in seq if x >= 0) == 4  # exact 1/4 cadence
    # When n_aux_choices <= 0 (R=2, r_min_sup=1), always -1.
    assert [stochastic_aux_exit(m, num_loops=2, r_min_sup=1) for m in range(8)] == [-1] * 8

    # 2. Exact PyTorch vs JAX fwd + grad parity for aux=-1 (final-only), aux=1, aux=2.
    torch.manual_seed(17)
    cfg = get_preset_config("looped_engram_50m_v4", **SMALL_V4_OVERRIDES)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False).eval()
    jax_params, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    rng = np.random.default_rng(17)
    x_np = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    y_np = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    eb = EngramCPUHasher(cfg).hash_batch(x_np)
    x_pt = torch.tensor(x_np, dtype=torch.long)
    y_pt = torch.tensor(y_np, dtype=torch.long)
    x_j, y_j = jnp.array(x_np), jnp.array(y_np)
    ei_j, es_j = jnp.array(eb.indices), jnp.array(eb.signs)

    # Compile the traced lax.cond path ONCE and reuse across aux_ex = -1, 1, 2.
    jax_vg_traced = jax.jit(
        jax.value_and_grad(
            lambda p, ax: compute_multi_exit_loss(
                p, cfg, x_j, y_j, engram_indices=ei_j, engram_signs=es_j,
                training=False, num_loops=4, compute_dtype=jnp.float32,
                remat_core=False, deep_supervision="stochastic", aux_exit=ax,
            )[0]
        )
    )

    for aux_ex in (-1, 1, 2):
        pt_model.zero_grad(set_to_none=True)
        out_pt = pt_model(
            x_pt, targets=y_pt, num_loops=4, deep_supervision="stochastic", aux_exit=aux_ex
        )
        out_pt.loss.backward()

        # Static aux_exit path
        def jax_loss_static(p):
            tot, _ = compute_multi_exit_loss(
                p, cfg, x_j, y_j, engram_indices=ei_j, engram_signs=es_j,
                training=False, num_loops=4, compute_dtype=jnp.float32,
                remat_core=False, deep_supervision="stochastic", aux_exit=aux_ex,
            )
            return tot

        l_j, g_j = jax.value_and_grad(jax_loss_static)(jax_params)
        assert float(l_j) == pytest.approx(float(out_pt.loss.item()), rel=1e-4, abs=1e-4)

        # Traced lax.cond path must match static path numerically with a single compile!
        l_tr, g_tr = jax_vg_traced(jax_params, jnp.int32(aux_ex))
        assert float(l_tr) == pytest.approx(float(l_j), rel=1e-5, abs=1e-5)
        pt_named = dict(pt_model.named_parameters())
        for k in ("tok_emb.weight", "core.0.ffn.down_proj.weight", "coda.0.attn.o_proj.weight"):
            np.testing.assert_allclose(
                np.asarray(g_tr[k]), np.asarray(g_j[k]), rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                np.asarray(g_j[k]),
                pt_named[k].grad.detach().cpu().numpy(),
                rtol=2e-3,
                atol=2e-3,
            )

    # 3. Verify static aux_exit=-1 compiles fewer dot ops than aux_exit=1 (unused exits omitted!).
    def _stablehlo_dots(ds: str, aux_ex: int) -> int:
        fn = jax.jit(
            jax.value_and_grad(
                lambda p: compute_multi_exit_loss(
                    p, cfg, x_j, y_j, engram_indices=ei_j, engram_signs=es_j,
                    training=True, num_loops=4, compute_dtype=jnp.float32,
                    remat_policy="none", deep_supervision=ds, aux_exit=aux_ex,
                )[0]
            )
        )
        return len(re.findall(r"dot_general", fn.lower(jax_params).as_text()))

    dots_inactive = _stablehlo_dots("stochastic", -1)
    dots_active = _stablehlo_dots("stochastic", 1)
    assert dots_inactive < dots_active, (
        f"Inactive stochastic exit should omit aux coda/head dots: {dots_inactive} vs {dots_active}"
    )


# ---------------------------------------------------------------------------
# 4. A8: Selective remat (dots_saveable HLO dot reduction + grad parity)
# ---------------------------------------------------------------------------


def test_selective_remat_dots_saveable_reduces_hlo_dots_with_exact_grads() -> None:
    """dots_saveable must reduce compiled HLO dot count vs full while matching grads exactly."""
    from config import get_preset_config
    from jax_pretrain.engram_cpu import EngramCPUHasher
    from jax_pretrain.losses import compute_multi_exit_loss
    from jax_pretrain.model import init_params, resolve_remat_policy
    from jax_pretrain.train_tpu import build_parser

    cfg = get_preset_config("looped_engram_50m_v4", **SMALL_V4_OVERRIDES)
    params = init_params(cfg, jax.random.PRNGKey(3))
    rng = np.random.default_rng(3)
    x_np = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    y_np = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)
    eb = EngramCPUHasher(cfg).hash_batch(x_np)
    x_j, y_j = jnp.array(x_np), jnp.array(y_np)
    ei_j, es_j = jnp.array(eb.indices), jnp.array(eb.signs)

    dots_by_pol: dict[str, int] = {}
    grads_by_pol: dict[str, dict[str, jax.Array]] = {}
    losses_by_pol: dict[str, float] = {}

    for pol in ("full", "dots_saveable", "none"):
        fn = jax.jit(
            jax.value_and_grad(
                lambda p: compute_multi_exit_loss(
                    p, cfg, x_j, y_j, engram_indices=ei_j, engram_signs=es_j,
                    training=True, num_loops=3, compute_dtype=jnp.float32,
                    remat_policy=pol,
                )[0]
            )
        )
        compiled = fn.lower(params).compile()
        dots_by_pol[pol] = len(re.findall(r"\bdot\(", compiled.as_text()))
        loss_val, g_val = fn(params)
        losses_by_pol[pol] = float(loss_val)
        grads_by_pol[pol] = g_val

    # full recomputes linear + attention dots; dots_saveable saves linear dots and
    # only recomputes batched attention dots; none recomputes neither.
    assert dots_by_pol["dots_saveable"] < dots_by_pol["full"], f"dots did not drop: {dots_by_pol}"
    assert dots_by_pol["none"] < dots_by_pol["dots_saveable"], f"attention dots not recomputed: {dots_by_pol}"

    for pol in ("full", "dots_saveable"):
        assert losses_by_pol[pol] == pytest.approx(losses_by_pol["none"], rel=1e-6, abs=1e-6)
        for k in ("tok_emb.weight", "core.0.attn.qkv_proj.weight", "core.0.ffn.down_proj.weight", "coda.0.ffn.gate_up_proj.weight"):
            np.testing.assert_allclose(
                np.asarray(grads_by_pol[pol][k]),
                np.asarray(grads_by_pol["none"][k]),
                rtol=1e-5,
                atol=1e-5,
            )

    # CLI defaults and validation
    parser = build_parser()
    assert parser.parse_args([]).remat_policy == "dots_saveable"
    assert parser.parse_args(["--remat-policy", "full"]).remat_policy == "full"
    assert parser.parse_args(["--remat-policy", "none"]).remat_policy == "none"
    with pytest.raises(ValueError):
        resolve_remat_policy(True, "invalid_policy")


# ---------------------------------------------------------------------------
# 5. A8: 3-bucket vmapped Muon NS5 (70 -> 3 scans, <1e-5 parity + mutant)
# ---------------------------------------------------------------------------


def test_muon_ns5_three_vmap_buckets_and_parity() -> None:
    """50m_v4 (70->3) and 100m_v4 (84->3) collapse to 3 vmapped NS5 scans with <1e-5 parity."""
    from config import get_preset_config
    from jax_pretrain.model import init_params
    from jax_pretrain.optim import (
        _fused_projection_splits,
        build_optimizer,
        muon_ns5_shape_buckets,
    )

    for variant, expected_unbatched_scans in (
        ("looped_engram_50m_v4", 70),
        ("looped_engram_100m_v4", 84),
    ):
        cfg = get_preset_config(variant)
        p_s = jax.eval_shape(lambda k: init_params(cfg, k), jax.random.PRNGKey(0))
        tx_b, labels = build_optimizer(cfg, p_s, optimizer_name="muon", ns_steps=5, batched_ns=True)
        tx_u, _ = build_optimizer(cfg, p_s, optimizer_name="muon", ns_steps=5, batched_ns=False)
        opt_s = jax.eval_shape(tx_b.init, p_s)
        g_s = jax.eval_shape(lambda p: jax.tree_util.tree_map(jnp.zeros_like, p), p_s)

        jp_b = jax.make_jaxpr(lambda g, s, p: tx_b.update(g, s, p))(g_s, opt_s, p_s)
        jp_u = jax.make_jaxpr(lambda g, s, p: tx_u.update(g, s, p))(g_s, opt_s, p_s)
        scans_b = sum(1 for e in jp_b.jaxpr.eqns if e.primitive.name == "scan")
        scans_u = sum(1 for e in jp_u.jaxpr.eqns if e.primitive.name == "scan")

        mnames = tuple(k for k, v in labels.items() if v == "muon_2d")
        splits = _fused_projection_splits(p_s, labels, cfg)
        buckets = muon_ns5_shape_buckets(p_s, splits, mnames)

        assert len(buckets) == 3, f"{variant}: expected 3 shape buckets, got {buckets}"
        assert sum(buckets.values()) == expected_unbatched_scans
        assert scans_b == 3, f"{variant}: expected 3 vmapped scans, got {scans_b}"
        assert scans_u == expected_unbatched_scans

    # Numerical parity across 3 optimizer steps in both fp32 and bf16 (atol < 1e-5).
    cfg_s = get_preset_config("looped_engram_50m_v4", **SMALL_V4_OVERRIDES)
    p0 = init_params(cfg_s, jax.random.PRNGKey(9))
    rng = np.random.default_rng(9)

    for work_dtype in (jnp.float32, jnp.bfloat16):
        tx_b, _ = build_optimizer(
            cfg_s, p0, optimizer_name="muon", ns_steps=5,
            ns_work_dtype=work_dtype, batched_ns=True,
        )
        tx_u, _ = build_optimizer(
            cfg_s, p0, optimizer_name="muon", ns_steps=5,
            ns_work_dtype=work_dtype, batched_ns=False,
        )
        sb = tx_b.init(p0)
        su = tx_u.init(p0)
        pb = dict(p0)
        pu = dict(p0)
        max_diff = 0.0
        for _ in range(3):
            grads = {
                k: jnp.array(rng.normal(scale=0.1, size=v.shape).astype(np.float32))
                for k, v in p0.items()
            }
            ub, sb = tx_b.update(grads, sb, pb)
            uu, su = tx_u.update(grads, su, pu)
            for k in p0:
                d = float(jnp.max(jnp.abs(ub[k] - uu[k])))
                max_diff = max(max_diff, d)
            pb = {k: pb[k] + ub[k] for k in pb}
            pu = {k: pu[k] + uu[k] for k in pu}
        assert max_diff < 1e-5, f"batched vs per-matrix NS5 drift {max_diff} >= 1e-5 ({work_dtype})"


# ---------------------------------------------------------------------------
# 6. A8: SplashAttention BlockSizes, v6e ImportError fallback, pad_head_dim
# ---------------------------------------------------------------------------


def test_splash_attention_blocksizes_import_fallback_and_unpad_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tuned BlockSizes, ImportError fallback, and --splash-pad-head-dim flag."""
    from jax.experimental.pallas.ops.tpu import splash_attention
    from jax_pretrain import model as jm
    from jax_pretrain.train_tpu import build_parser

    # 1. Tuned BlockSizes on v5e (256) and v6e (512) with fused bwd kernel.
    bs_v5e = jm._select_splash_block_sizes(
        splash_attention, 2048, interpret=False, device_kind="TPU v5 lite"
    )
    bs_v6e = jm._select_splash_block_sizes(
        splash_attention, 2048, interpret=False, device_kind="TPU v6e"
    )
    assert bs_v5e.use_fused_bwd_kernel is True
    assert bs_v5e.block_q == 256 and bs_v5e.block_kv == 256 and bs_v5e.block_kv_dkv == 256
    assert bs_v6e.use_fused_bwd_kernel is True
    assert bs_v6e.block_q == 512 and bs_v6e.block_kv == 512 and bs_v6e.block_kv_dkv == 512

    # 2. ImportError guard falls back cleanly to jax.nn.dot_product_attention.
    rng = np.random.default_rng(19)
    q = jnp.array(rng.normal(size=(1, 16, 4, 64)).astype(np.float32))
    k = jnp.array(rng.normal(size=(1, 16, 2, 64)).astype(np.float32))
    v = jnp.array(rng.normal(size=(1, 16, 2, 64)).astype(np.float32))
    ref_out = jax.nn.dot_product_attention(q, k, v, is_causal=True)

    real_import = builtins.__import__

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "jax.experimental.pallas.ops.tpu" and "splash_attention" in (fromlist or ()):
            raise ImportError("simulated v6e missing splash_attention")
        if name.startswith("jax.experimental.pallas.ops.tpu.splash_attention"):
            raise ImportError("simulated v6e missing splash_attention")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(jm, "_SPLASH_IMPORT_WARNED", False)
    with mock.patch.object(builtins, "__import__", side_effect=failing_import):
        with pytest.warns(RuntimeWarning, match="SplashAttention unavailable"):
            fb_out = jm._splash_causal_gqa_attention(q, k, v, interpret=True)
    np.testing.assert_allclose(np.asarray(fb_out), np.asarray(ref_out), rtol=1e-6, atol=1e-6)

    # 3. --splash-pad-head-dim flag: default True pads 64->128; False keeps head_dim=64 unpadded.
    parser = build_parser()
    assert parser.parse_args([]).splash_pad_head_dim is True
    assert parser.parse_args(["--no-splash-pad-head-dim"]).splash_pad_head_dim is False

    seen_dims: list[int] = []

    def fake_make_splash(mask, *, block_sizes=None, interpret=False):
        def _fn(qh, kh, vh):
            seen_dims.append(int(qh.shape[-1]))
            return qh
        return _fn

    with mock.patch.object(splash_attention, "make_splash_mha_single_device", side_effect=fake_make_splash):
        jm._splash_causal_gqa_attention(q, k, v, interpret=True, pad_head_dim=True)
        jm._splash_causal_gqa_attention(q, k, v, interpret=True, pad_head_dim=False)
    assert seen_dims == [128, 64]


# ---------------------------------------------------------------------------
# 7. B4 & Bug #14: MFU formula (1.4768), TPU device table, wall-clock budget
# ---------------------------------------------------------------------------


def test_mfu_formula_matches_bench_g4_turbo_and_tpu_device_table() -> None:
    """_estimate_flops_per_token must match bench_g4_turbo (1.4768 GFLOP/tok) & detect v5 lite/v6e."""
    from bench_g4_turbo import _estimate_looped_flops_per_token
    from config import get_preset_config
    from jax_pretrain.train_tpu import (
        _compute_wall_clock_deadlines,
        _detect_peak_tflops_per_chip,
        _estimate_flops_per_token,
    )

    cfg50 = get_preset_config("looped_engram_50m_v4")
    f_full = _estimate_flops_per_token(cfg50, None, None, "full", seq_len=2048)
    ref_full = _estimate_looped_flops_per_token(cfg50, 2048, "full", "none")
    assert f_full == pytest.approx(ref_full, rel=1e-9)
    assert f_full / 1e9 == pytest.approx(1.476827, rel=1e-4)

    f_stoch = _estimate_flops_per_token(cfg50, None, None, "stochastic", seq_len=2048)
    ref_stoch = _estimate_looped_flops_per_token(cfg50, 2048, "stochastic", "none")
    assert f_stoch == pytest.approx(ref_stoch, rel=1e-9)
    assert f_stoch / 1e9 == pytest.approx(1.041950, rel=1e-4)

    cfg_plain = get_preset_config("plain_50m")
    assert _estimate_flops_per_token(cfg_plain, None, None, "full", seq_len=2048) == pytest.approx(
        _estimate_looped_flops_per_token(cfg_plain, 2048, "full", "none"), rel=1e-9
    )

    # TPU peak TFLOPS detection
    assert _detect_peak_tflops_per_chip("bf16", device_kind="TPU v5 lite") == 197e12
    assert _detect_peak_tflops_per_chip("bf16", device_kind="TPU v5e") == 197e12
    assert _detect_peak_tflops_per_chip("bf16", device_kind="TPU v6e") == 918e12
    assert _detect_peak_tflops_per_chip("bf16", device_kind="TPU v6e Trillium") == 918e12
    assert _detect_peak_tflops_per_chip("fp32", device_kind="TPU v5 lite") is None
    assert _detect_peak_tflops_per_chip("bf16", device_kind="cpu") is None

    # Kaggle wall-clock budget cleanly subtracts shutdown_budget_mins (never > max_wall_mins)
    train_dl, hard_dl = _compute_wall_clock_deadlines(1000.0, max_wall_mins=540.0, shutdown_budget_mins=20.0)
    assert train_dl == pytest.approx(1000.0 + 520.0 * 60.0)
    assert hard_dl == pytest.approx(1000.0 + 540.0 * 60.0)
    assert _compute_wall_clock_deadlines(1000.0, max_wall_mins=0.0, shutdown_budget_mins=20.0) == (None, None)


# ---------------------------------------------------------------------------
# 8. Bug #14: find_latest_checkpoint compares step metadata
# ---------------------------------------------------------------------------


def test_find_latest_checkpoint_compares_step_metadata(tmp_path: Path) -> None:
    """Newer finalized ckpt_step_N must win over stale or corrupt ckpt_latest_jax.tar."""
    from config import get_preset_config
    from jax_pretrain import checkpoint as ckpt

    cfg = get_preset_config("looped_engram_50m_v4", **SMALL_V4_OVERRIDES)
    tiny_params = {"a": np.ones((2,), dtype=np.float32)}

    p500 = tmp_path / "ckpt_step_500.tar"
    p1000 = tmp_path / "ckpt_step_1000.tar"
    p_latest = tmp_path / "ckpt_latest_jax.tar"

    # Case 1: ckpt_latest_jax.tar is stale (step 500) while ckpt_step_1000.tar finished (step 1000).
    ckpt.save_jax_checkpoint(p_latest, tiny_params, None, cfg, step=500, tokens_seen=5000, export_pt=False)
    ckpt.save_jax_checkpoint(p500, tiny_params, None, cfg, step=500, tokens_seen=5000, export_pt=False)
    ckpt.save_jax_checkpoint(p1000, tiny_params, None, cfg, step=1000, tokens_seen=10000, export_pt=False)
    (tmp_path / "ckpt_step_2000.tar.tmp").write_bytes(b"partial")
    (tmp_path / "ckpt_latest.pt").write_bytes(b"pt")
    assert ckpt.find_latest_checkpoint(tmp_path) == p1000

    # Case 2: exact step tie (1000 == 1000) prefers canonical ckpt_latest_jax.tar.
    ckpt.save_jax_checkpoint(p_latest, tiny_params, None, cfg, step=1000, tokens_seen=10000, export_pt=False)
    assert ckpt.find_latest_checkpoint(tmp_path) == p_latest

    # Case 3: ckpt_latest_jax.tar is strictly newer (step 1500) -> wins.
    ckpt.save_jax_checkpoint(p_latest, tiny_params, None, cfg, step=1500, tokens_seen=15000, export_pt=False)
    assert ckpt.find_latest_checkpoint(tmp_path) == p_latest

    # Case 4: ckpt_latest_jax.tar is corrupt/truncated -> valid ckpt_step_1000.tar wins.
    p_latest.write_bytes(b"corrupt_tar_bytes")
    assert ckpt.find_latest_checkpoint(tmp_path) == p1000


# ---------------------------------------------------------------------------
# 9. B4: Async device_sharding double-buffer & gated finite host sync
# ---------------------------------------------------------------------------


def test_async_device_sharding_double_buffer_and_gated_finite_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PrefetchingDataLoader async H2D works with grad_accum; train_tpu gates finite sync to log_every."""
    from config import get_preset_config
    from jax_pretrain.data import PrefetchingDataLoader, SyntheticTokenStream
    from jax_pretrain.model import init_params

    # 1. PrefetchingDataLoader async device_sharding with grad_accum=2
    cfg = get_preset_config("looped_engram_50m_v4", **SMALL_V4_OVERRIDES)
    params = jax.eval_shape(lambda k: init_params(cfg, k), jax.random.PRNGKey(0))
    from jax_pretrain.train_tpu import _Sharding, _update_nan_counters_device

    sharding = _Sharding(params, shard_engram=False)
    stream = SyntheticTokenStream(cfg.vocab_size, seq_len=16, batch_size=2, seed=11)
    with PrefetchingDataLoader(
        stream, cfg=cfg, use_engram=True, prefetch_batches=8,
        device_sharding=sharding.micro, grad_accum=2,
    ) as loader:
        b1 = loader.next_batch()
        st1 = loader.state_dict()
        b2 = loader.next_batch()
        st2 = loader.state_dict()
        assert isinstance(b1.input_ids, jax.Array)
        assert b1.input_ids.shape == (2, 2, 16)
        assert b1.engram_indices.shape == (2, 2, 16, 4)
        assert st1["batches_drawn"] == 2
        assert st2["batches_drawn"] == 4
        assert not np.array_equal(np.asarray(b1.input_ids), np.asarray(b2.input_ids))

    # 2. Device-side consecutive-NaN counter logic
    c_nan = jnp.int32(0)
    s_nan = jnp.int32(0)
    c_nan, s_nan = _update_nan_counters_device(c_nan, s_nan, jnp.bool_(False))
    c_nan, s_nan = _update_nan_counters_device(c_nan, s_nan, jnp.bool_(False))
    assert int(c_nan) == 2 and int(s_nan) == 2
    c_nan, s_nan = _update_nan_counters_device(c_nan, s_nan, jnp.bool_(True))
    assert int(c_nan) == 0 and int(s_nan) == 2

    # 3. End-to-end train_tpu with --log-every 4 --max-steps 8 --deep-supervision stochastic:
    # verify jax.device_get is ONLY called on log/sync boundaries (steps 1, 4, 8 -> 3 calls),
    # NOT on non-log steps 2, 3, 5, 6, 7!
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        finite_sync_calls = {"n": 0}
        real_device_get = jax.device_get

        def spy_device_get(x):
            if isinstance(x, tuple) and len(x) == 3:
                finite_sync_calls["n"] += 1
            return real_device_get(x)

        monkeypatch.setattr(jax, "device_get", spy_device_get)
        rc = train_tpu.main([
            "--synthetic",
            "--config-variant", "looped_engram_50m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--deep-supervision", "stochastic",
            "--remat-policy", "dots_saveable",
            "--max-steps", "8",
            "--warmup-frac", "0.0",
            "--decay-frac", "0.0",
            "--out-dir", str(tmp_path / "sync_gate"),
            "--log-every", "4",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--dtype", "fp32",
        ])
        assert rc == 0
        # Steps 1 (start_step+1), 4, 8 -> 3 syncs across 8 steps (5 async non-sync steps!).
        assert finite_sync_calls["n"] == 3, f"expected 3 gated finite syncs, got {finite_sync_calls['n']}"
    finally:
        _restore_torch_modules(saved)


# ---------------------------------------------------------------------------
# 10. B4: Offline Top-K KD shard loader & chunked_quad_rbf_topk_kd_jax parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kl_mode", ["forward", "skew", "reverse", "jsd"])
@pytest.mark.parametrize("tail_bucket", [True, False])
def test_offline_kd_jax_loss_and_grad_parity_vs_pytorch(
    kl_mode: str, tail_bucket: bool
) -> None:
    """chunked_quad_rbf_topk_kd_jax matches PyTorch losses.chunked_topk_kd_loss in fwd + grad."""
    import torch

    from jax_pretrain.losses import chunked_quad_rbf_topk_kd_jax
    from losses import chunked_topk_kd_loss, quad_rbf_weight_h2

    rng = np.random.default_rng(701)
    B, T, D, V, K = 2, 12, 16, 96, 6
    h_np = rng.normal(size=(B, T, D)).astype(np.float32)
    q_np = rng.normal(size=(B, T, D)).astype(np.float32)
    w_np = rng.normal(size=(V, D)).astype(np.float32)
    b_np = rng.normal(size=(V,)).astype(np.float32)
    c_val = 0.25
    t_np = rng.integers(0, V, size=(B, T), dtype=np.int32)
    t_np[0, 1] = -100
    # Valid top-K distinct indices and full-vocab negative log-probs (summing < 1).
    idx_np = np.stack(
        [np.stack([rng.choice(V, size=K, replace=False) for _ in range(T)]) for _ in range(B)]
    ).astype(np.int32)
    raw_logits = rng.normal(size=(B, T, K)).astype(np.float32)
    lse_full = np.log(np.sum(np.exp(raw_logits), axis=-1, keepdims=True) + 0.5)
    lp_np = (raw_logits - lse_full).astype(np.float32)
    km_np = np.zeros((B, T), dtype=np.bool_)
    km_np[:, ::2] = True  # stride-2 kl_mask
    z_w = 1e-4

    # PyTorch reference
    h_pt = torch.tensor(h_np, requires_grad=True)
    q_pt = torch.tensor(q_np, requires_grad=True)
    w_pt = torch.tensor(w_np, requires_grad=True)
    b_pt = torch.tensor(b_np, requires_grad=True)
    c_pt = torch.tensor(c_val, dtype=torch.float32, requires_grad=True)
    w_h2_pt = quad_rbf_weight_h2(w_pt, torch.float32)
    tot_pt, kl_pt, ce_pt = chunked_topk_kd_loss(
        h_pt,
        w_pt,
        torch.tensor(idx_np, dtype=torch.long),
        torch.tensor(lp_np),
        targets=torch.tensor(t_np, dtype=torch.long),
        temperature=1.0,
        alpha=0.7,
        chunk_size=8,
        ignore_index=-100,
        kl_mask=torch.tensor(km_np),
        tail_bucket=tail_bucket,
        kl_mode=kl_mode,
        skew_alpha=0.2,
        backend="chunked",
        bias=b_pt,
        quad_emb=q_pt,
        weight_h2=w_h2_pt,
        c_det=c_pt,
        z_loss_weight=z_w,
    )
    tot_pt.backward()

    # JAX implementation
    def jax_kd(h_, q_, w_, c_, b_):
        return chunked_quad_rbf_topk_kd_jax(
            h_,
            w_,
            jnp.array(idx_np),
            jnp.array(lp_np),
            targets=jnp.array(t_np),
            q_emb=q_,
            quad_c_det=c_,
            vocab_bias=b_,
            kl_mask=jnp.array(km_np),
            temperature=1.0,
            alpha=0.7,
            tail_bucket=tail_bucket,
            kl_mode=kl_mode,
            skew_alpha=0.2,
            t_chunk=4,
            ignore_index=-100,
            z_loss_weight=z_w,
            compute_dtype=jnp.float32,
        )

    tot_j, g_j = jax.value_and_grad(
        lambda h_, q_, w_, c_, b_: jax_kd(h_, q_, w_, c_, b_)[0],
        argnums=(0, 1, 2, 3, 4),
    )(jnp.array(h_np), jnp.array(q_np), jnp.array(w_np), jnp.array(c_val, jnp.float32), jnp.array(b_np))
    # Also fetch kl_j and ce_j
    tot_j2, kl_j, ce_j = jax_kd(
        jnp.array(h_np), jnp.array(q_np), jnp.array(w_np), jnp.array(c_val, jnp.float32), jnp.array(b_np)
    )
    assert float(tot_j) == pytest.approx(float(tot_j2), rel=1e-6, abs=1e-6)
    assert float(tot_j) == pytest.approx(float(tot_pt.item()), rel=1e-4, abs=1e-4)
    assert float(kl_j) == pytest.approx(float(kl_pt.item()), rel=1e-4, abs=1e-4)
    assert float(ce_j) == pytest.approx(float(ce_pt.item()), rel=1e-4, abs=1e-4)
    for gj, pt_t in zip(g_j, (h_pt, q_pt, w_pt, c_pt, b_pt)):
        np.testing.assert_allclose(
            np.asarray(gj), pt_t.grad.detach().cpu().numpy(), rtol=2e-4, atol=2e-4
        )


def test_offline_kd_shard_stream_roundtrip_no_torch_and_train_tpu_step(tmp_path: Path) -> None:
    """OfflineTopKKDShardStream reads real LEKDLOG1 .zst shards without torch & runs train_tpu."""
    from jax_pretrain.data import OfflineTopKKDShardStream
    from logit_shards import write_logit_shard

    rng = np.random.default_rng(88)
    num_seqs, seq_len, vocab_size, top_k = 6, 16, 128, 4
    tokens = rng.integers(0, vocab_size, size=(num_seqs, seq_len + 1), dtype=np.int32)
    lsteps = (seq_len + 1) // 2  # stride=2
    topk_ids = rng.integers(0, vocab_size, size=(num_seqs, lsteps, top_k), dtype=np.int32)
    topk_lp = (-rng.uniform(0.5, 4.0, size=(num_seqs, lsteps, top_k))).astype(np.float16)
    topk_lz = rng.uniform(2.0, 5.0, size=(num_seqs, lsteps)).astype(np.float16)

    shard_dir = tmp_path / "kd_shards"
    shard_dir.mkdir()
    shard_path = shard_dir / "shard_0000.zst"
    write_logit_shard(
        shard_path,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        topk_logz=topk_lz,
        vocab_size=vocab_size,
        stride=2,
        teacher="test-teacher",
    )

    # 1. Verify reading works in a fresh subprocess with ZERO torch import!
    code = f"""
import sys
from jax_pretrain.data import OfflineTopKKDShardStream
s = OfflineTopKKDShardStream({str(shard_dir)!r}, batch_size=2, seq_len=16)
b1 = s.next_batch()
st = s.state_dict()
b2 = s.next_batch()
s.load_state_dict(st)
b2_again = s.next_batch()
assert "torch" not in sys.modules
assert b1["input_ids"].shape == (2, 16)
assert b1["kd_topk_idx"].shape == (2, 16, 4)
assert b1["kd_kl_mask"].sum() == 2 * 8
assert (b2["input_ids"] == b2_again["input_ids"]).all()
print("NO_TORCH_KD_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
    )
    assert "NO_TORCH_KD_OK" in proc.stdout

    # 2. Verify train_tpu runs 2 steps end-to-end on offline KD shards cleanly.
    saved = _purge_torch_modules()
    try:
        from jax_pretrain import train_tpu

        rc = train_tpu.main([
            "--kd-shards", str(shard_dir),
            "--config-variant", "looped_engram_50m_v4",
            "--override-config", SMALL_V4_OVERRIDE_STR,
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "2",
            "--out-dir", str(tmp_path / "kd_run"),
            "--log-every", "1",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--max-wall-mins", "0",
            "--no-export-pt",
            "--dtype", "fp32",
        ])
        assert rc == 0
        metrics_lines = (tmp_path / "kd_run" / "metrics.jsonl").read_text().strip().splitlines()
        assert len(metrics_lines) == 2
    finally:
        _restore_torch_modules(saved)
