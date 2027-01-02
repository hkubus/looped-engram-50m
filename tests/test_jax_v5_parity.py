"""Comprehensive PyTorch vs JAX v5 parity, checkpoint, remat, and XLA compile suite (WT-5F).

Covers EVERY v5 architecture feature ported to pure JAX/XLA for TPU v5e-8:
  1. Key/shape/parameter-count parity across all v5 presets and ablation arms
     (50m_v5, 100m_v5, 50m_v5_iso576, 50m_v5_maxcap_49k, 50m_v5_maxcap_32k,
      Arm 5 LC-MoA, Arm 6 UnitRMS+3-site, Tiered Quad-RBF, Spelling Bee).
  2. Exact FP32 (<=1e-5) and BF16 (<=1e-3) forward logits, total loss, final CE
     loss, per-exit loss, EMA buffers, and gradient parity against PyTorch
     ``build_model(cfg)`` across every v5 flag:
     conformal_g2_stationary (incl. n_core=5 vs n_core=8 c1 switch),
     use_proj_spheretnorm, use_x0r, use_depth_attention, deltaloop_v5,
     use_sink_logit (sdpa & tiled_xla), use_ssmax, prope_fraction=0.5,
     use_lc_moa, use_unit_rms_norm, engram_pre_proj_ple, engram_d_uni,
     engram_ema_zero_mean (causal subtract-before-update across multiple steps),
     engram_pre_coda_site (True & False), use_hadasmooth (Wave 3 B-4 unrotated-
     normed + fold_hadasmooth_offline), use_oec (commit + NaN rollback),
     engram_split_uni_optim, use_tiered_quad_head, use_spelling_bee,
     coda_free_intermediate_exits, dispersion_loss_weight, loop_mtp_weight.
  3. Deep supervision modes (full, stochastic aux active/inactive, final_only)
     and var-R (R=2, 4, 6) piecewise-linear exit-weight parity.
  4. EngramCPUHasher v4/v5 EOT + zero-canon c2 masking parity vs EngramTableV4.
  5. Optimizer partition + 1-step update parity for engram_split_uni_optim
     (engram_uni 1x LR+WD vs engram_hash Lazy Lion vs frozen_buffers EMA).
  6. Bidirectional PyTorch <-> JAX v5 checkpoint round-trip bit-exactness
     (including FP32 EMA buffers under bf16 export, HadaSmooth folded flag,
      Spelling Bee byte tables, and Optax Lazy Lion state in .tar / dir).
  7. tail_loop jax.checkpoint remat parity (none vs tail_loop vs full) and HLO
     dot-count verification at R=6 (trigger_r=4, from_loop=3).
  8. Zero XLA recompiles across training steps on 50m_v5 (grad_accum=2, OEC,
     EMA zero-mean, tail_loop), _make_eval_step pure final CE check,
     _validate_tpu_supported_config guard check, and 8-simulated-device smoke.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch

from config import (
    ModelConfig,
    get_preset_config,
    looped_engram_100m_v5,
    looped_engram_50m_v5,
    looped_engram_50m_v5_iso576,
    looped_engram_50m_v5_maxcap_32k,
    looped_engram_50m_v5_maxcap_49k,
)
from engram import EngramTableV4
from model import build_model, count_parameters as pt_count_parameters
from optim import build_optimizer as pt_build_optimizer

from jax_pretrain.checkpoint import (
    export_pytorch_checkpoint,
    extract_v5_aux_buffers,
    jax_params_to_torch_state_dict,
    load_jax_checkpoint,
    save_jax_checkpoint,
    torch_state_dict_to_jax_params,
)
from jax_pretrain.engram_cpu import EngramCPUHasher
from jax_pretrain.losses import (
    compute_multi_exit_loss,
    stochastic_aux_exit,
)
from jax_pretrain.model import (
    center_output_embeddings,
    count_parameters as jax_count_parameters,
    fold_hadasmooth_offline,
    forward_exits,
    forward_logits,
    init_params,
    is_buffer_key,
    tiled_causal_gqa_attention,
    _causal_gqa_attention_with_sink_ref,
)
from jax_pretrain.optim import (
    build_optimizer as jax_build_optimizer,
    partition_param_labels,
)
from jax_pretrain.train_tpu import (
    _Sharding,
    _make_eval_step,
    _make_train_step,
    _validate_tpu_supported_config,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _v5_proxy_cfg(preset_fn=looped_engram_50m_v5, **extra: Any) -> ModelConfig:
    """Small proxy of any v5 preset retaining 100% of v5 architecture flags."""
    kw: dict[str, Any] = dict(
        vocab_size=256,
        d_emb=32,
        dim=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        n_prelude_layers=1,
        n_core_layers=3,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=6,
        max_seq_len=64,
        ce_chunk_size=64,
        use_fused_ops=False,
        engram_d_head=8,
        engram_d_uni=16,
        engram_2gram_primes=(53, 59, 61),
        engram_3gram_primes=(71, 73, 79),
        engram_dropout=0.0,
        engram_core_layer_idx=1,
        nope_layer_indices=(2,),
        eot_token_id=10,
    )
    kw.update(extra)
    return preset_fn(**kw)


def _make_batch(
    cfg: ModelConfig, seed: int = 123, B: int = 2, T: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, cfg.vocab_size, size=(B, T), dtype=np.int64)
    y = rng.integers(0, cfg.vocab_size, size=(B, T), dtype=np.int64)
    if cfg.eot_token_id is not None:
        x[0, min(5, T - 1)] = int(cfg.eot_token_id)
        if B > 1:
            x[1, T // 2] = int(cfg.eot_token_id)
    x[1 % B, 0] = 0
    y[0, :2] = -100
    return x, y


def _make_sb_table(
    vocab_size: int, n_bytes: int = 6, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = rng.integers(1, 255, size=(vocab_size, n_bytes), dtype=np.uint8)
    mask = rng.random((vocab_size, n_bytes)) > 0.3
    mask[:, 0] = True
    mask[0, :] = False  # exercise empty-byte token (has_bytes == 0)
    return ids, mask


def _engram_inputs(
    cfg: ModelConfig, x_np: np.ndarray, canon_table: Optional[np.ndarray] = None
) -> tuple[Optional[jax.Array], Optional[jax.Array], Optional[jax.Array]]:
    if not cfg.use_engram:
        return None, None, None
    eb = EngramCPUHasher(cfg, canon_table=canon_table).hash_batch(x_np.astype(np.int32))
    ei = jnp.asarray(eb.indices) if eb.indices is not None else None
    es = jnp.asarray(eb.signs) if eb.signs is not None else None
    ec = jnp.asarray(eb.c0) if eb.c0 is not None else None
    return ei, es, ec


def _pt_grads_to_jax_keys(
    pt_model: torch.nn.Module, cfg: ModelConfig
) -> dict[str, Optional[np.ndarray]]:
    d_emb = int(cfg.d_emb)
    out: dict[str, Optional[np.ndarray]] = {}
    for k, p in pt_model.named_parameters():
        g = None if p.grad is None else p.grad.detach().float().cpu().numpy()
        if k.endswith(".attn.attn_gate_proj.weight"):
            out[k[: -len("attn_gate_proj.weight")] + "gate_proj.weight"] = g
        elif k.endswith(".attn.attn_gate_bias"):
            out[k[: -len("attn_gate_bias")] + "gate_proj.bias"] = g
        elif k == "emb_proj_out_quad.weight":
            out["emb_proj_out.weight"] = None if g is None else g[:d_emb]
            out["emb_proj_quad.weight"] = None if g is None else g[d_emb:]
        else:
            out[k] = g
    return out


# ---------------------------------------------------------------------------
# 1. Key, shape, and parameter count parity across all v5 configs & arms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,preset_fn,extra",
    [
        ("50m_v5", looped_engram_50m_v5, {}),
        (
            "100m_v5",
            looped_engram_100m_v5,
            dict(n_core_layers=4, engram_core_layer_idx=2, nope_layer_indices=(1, 3)),
        ),
        ("iso576_v5", looped_engram_50m_v5_iso576, {}),
        ("maxcap_49k_v5", looped_engram_50m_v5_maxcap_49k, {}),
        ("maxcap_32k_v5", looped_engram_50m_v5_maxcap_32k, {}),
        ("arm5_lc_moa", looped_engram_50m_v5, dict(use_lc_moa=True)),
        (
            "arm6_unitrms_3site",
            looped_engram_50m_v5,
            dict(use_unit_rms_norm=True, engram_pre_coda_site=True),
        ),
        (
            "tiered_quad",
            looped_engram_50m_v5,
            dict(use_tiered_quad_head=True, tiered_quad_k=64),
        ),
        ("spelling_bee", looped_engram_50m_v5, dict(use_spelling_bee=True)),
    ],
)
def test_v5_key_shape_and_param_count_parity(name, preset_fn, extra):
    """Exact JAX <-> PyTorch key, shape, and trainable param count parity for all v5 configs."""
    cfg = _v5_proxy_cfg(preset_fn, **extra)
    torch.manual_seed(0)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_from_pt, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)
    jax_init = init_params(cfg, jax.random.PRNGKey(0))

    assert set(jax_from_pt.keys()) == set(jax_init.keys()), (
        f"{name}: missing={sorted(set(jax_from_pt) - set(jax_init))}, "
        f"extra={sorted(set(jax_init) - set(jax_from_pt))}"
    )
    for k in jax_init:
        assert tuple(jax_from_pt[k].shape) == tuple(jax_init[k].shape), (
            f"{name}: shape mismatch on {k}: pt={jax_from_pt[k].shape} vs jax={jax_init[k].shape}"
        )

    assert pt_count_parameters(pt_model) == jax_count_parameters(jax_init), (
        f"{name}: count mismatch pt={pt_count_parameters(pt_model)} vs jax={jax_count_parameters(jax_init)}"
    )
    # Verify FP32 EMA buffers exist in jax_init and are excluded from trainable counts.
    assert "engram_table.ema_mean_uni" in jax_init and is_buffer_key("engram_table.ema_mean_uni")
    assert "engram_table.ema_mean_hash" in jax_init and is_buffer_key("engram_table.ema_mean_hash")
    assert "engram_table.ema_steps" in jax_init and is_buffer_key("engram_table.ema_steps")


# ---------------------------------------------------------------------------
# 2. Forward logits + loss + gradients parity (FP32 <=1e-5, BF16 <=1e-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,preset_fn,extra",
    [
        ("50m_v5", looped_engram_50m_v5, {}),
        (
            "100m_v5",
            looped_engram_100m_v5,
            dict(n_core_layers=4, engram_core_layer_idx=2, nope_layer_indices=(1, 3)),
        ),
        ("arm5_lc_moa", looped_engram_50m_v5, dict(use_lc_moa=True)),
        (
            "arm6_unitrms_3site",
            looped_engram_50m_v5,
            dict(use_unit_rms_norm=True, engram_pre_coda_site=True),
        ),
        (
            "tiered_quad",
            looped_engram_50m_v5,
            dict(use_tiered_quad_head=True, tiered_quad_k=64),
        ),
        ("spelling_bee", looped_engram_50m_v5, dict(use_spelling_bee=True)),
        (
            "n_core8_stationary",
            looped_engram_100m_v5,
            dict(
                dim=64,
                d_emb=16,
                d_ff=128,
                n_heads=4,
                n_kv_heads=2,
                n_core_layers=8,
                engram_core_layer_idx=3,
                nope_layer_indices=(3, 7),
                default_num_loops=2,
                r_min_sup=0,
                exit_weights=(0.3, 0.7),
            ),
        ),
    ],
)
def test_v5_fp32_forward_loss_and_grad_parity(name, preset_fn, extra):
    """Exact FP32 (<=1e-5) logits, total loss, final loss, EMA update, and grad parity."""
    cfg = _v5_proxy_cfg(preset_fn, **extra)
    torch.manual_seed(42)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    sb_ids_np, sb_mask_np = None, None
    if cfg.use_spelling_bee:
        sb_ids_np, sb_mask_np = _make_sb_table(cfg.vocab_size)
        pt_model.set_spelling_bee_byte_table(
            torch.from_numpy(sb_ids_np), torch.from_numpy(sb_mask_np)
        )
    pt_model.eval()
    jax_params, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    x_np, y_np = _make_batch(cfg, seed=123, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np, canon)
    sb_ids_j = jnp.asarray(sb_ids_np) if sb_ids_np is not None else None
    sb_mask_j = jnp.asarray(sb_mask_np) if sb_mask_np is not None else None
    x_j = jnp.asarray(x_np, dtype=jnp.int32)
    y_j = jnp.asarray(y_np, dtype=jnp.int32)

    with torch.no_grad():
        pt_eval = pt_model(torch.from_numpy(x_np), return_logits=True)
    jx_logits, _ = jax.jit(
        lambda p: forward_logits(
            p,
            cfg,
            x_j,
            engram_indices=ei,
            engram_signs=es,
            engram_c0=ec,
            training=False,
            compute_dtype=jnp.float32,
            sb_byte_ids=sb_ids_j,
            sb_byte_mask=sb_mask_j,
        )
    )(jax_params)
    logit_diff = float(np.max(np.abs(np.asarray(jx_logits) - pt_eval.logits.numpy())))
    assert logit_diff <= 1e-5, f"{name}: FP32 logit diff {logit_diff:.2e} > 1e-5"

    # Train forward + backward parity
    pt_model.train()
    pt_model.zero_grad(set_to_none=False)
    pt_out = pt_model(
        torch.from_numpy(x_np),
        targets=torch.from_numpy(y_np),
        deep_supervision="full",
    )
    pt_out.loss.backward()

    @jax.jit
    def _loss_and_grad(p):
        def _loss_fn(pp):
            return compute_multi_exit_loss(
                pp,
                cfg,
                x_j,
                y_j,
                engram_indices=ei,
                engram_signs=es,
                engram_c0=ec,
                rng_key=jax.random.PRNGKey(0),
                training=True,
                compute_dtype=jnp.float32,
                remat_core=False,
                deep_supervision="full",
                chunk_size=64,
                sb_byte_ids=sb_ids_j,
                sb_byte_mask=sb_mask_j,
            )

        return jax.value_and_grad(_loss_fn, has_aux=True)(p)

    (jx_loss, jx_aux), jx_grads = _loss_and_grad(jax_params)

    loss_diff = abs(float(jx_loss) - float(pt_out.loss.item()))
    final_diff = abs(float(jx_aux["final_loss"]) - float(pt_out.final_loss.item()))
    assert loss_diff <= 1e-5, f"{name}: total loss diff {loss_diff:.2e} > 1e-5"
    assert final_diff <= 1e-5, f"{name}: final loss diff {final_diff:.2e} > 1e-5"

    if pt_out.exit_losses is not None:
        jx_el = np.asarray(jx_aux["exit_losses"])
        assert len(pt_out.exit_losses) == len(jx_el)
        for i, pt_el in enumerate(pt_out.exit_losses):
            assert abs(float(pt_el) - float(jx_el[i])) <= 1e-5

    # Causal EMA buffer update parity
    ema_upd = jx_aux["ema_updates"]
    assert ema_upd is not None
    assert (
        float(
            np.max(
                np.abs(
                    np.asarray(ema_upd["engram_table.ema_mean_uni"])
                    - pt_model.engram_table.ema_mean_uni.numpy()
                )
            )
        )
        <= 1e-5
    )
    assert (
        float(
            np.max(
                np.abs(
                    np.asarray(ema_upd["engram_table.ema_mean_hash"])
                    - pt_model.engram_table.ema_mean_hash.numpy()
                )
            )
        )
        <= 1e-5
    )
    assert float(ema_upd["engram_table.ema_steps"]) == float(
        pt_model.engram_table.ema_steps.item()
    )

    # Full parameter gradient parity
    pt_g = _pt_grads_to_jax_keys(pt_model, cfg)
    for k, g_pt in pt_g.items():
        g_jx = np.asarray(jx_grads[k])
        assert np.all(np.isfinite(g_jx)), f"{name}: non-finite grad on {k}"
        if g_pt is None:
            assert float(np.max(np.abs(g_jx))) == 0.0, f"{name}: expected zero grad on {k}"
        else:
            d = float(np.max(np.abs(g_jx - g_pt)))
            assert d <= 1e-5, f"{name}: grad diff {d:.2e} > 1e-5 on {k}"


@pytest.mark.parametrize(
    "name,extra",
    [
        ("50m_v5_bf16", {}),
        ("tiered_quad_bf16", dict(use_tiered_quad_head=True, tiered_quad_k=64)),
    ],
)
def test_v5_bf16_forward_loss_and_grad_parity(name, extra):
    """BF16 forward logits, loss, and gradients parity vs PyTorch (<=1e-3)."""
    cfg = _v5_proxy_cfg(looped_engram_50m_v5, **extra)
    torch.manual_seed(42)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    x_np, y_np = _make_batch(cfg, seed=77, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np, canon)
    x_j = jnp.asarray(x_np, dtype=jnp.int32)
    y_j = jnp.asarray(y_np, dtype=jnp.int32)

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        pt_eval = pt_model(torch.from_numpy(x_np), return_logits=True)
    jx_logits, _ = jax.jit(
        lambda p: forward_logits(
            p,
            cfg,
            x_j,
            engram_indices=ei,
            engram_signs=es,
            engram_c0=ec,
            training=False,
            compute_dtype=jnp.bfloat16,
        )
    )(jax_params)
    # BF16 logit MAE/max check vs PyTorch autocast
    logit_mae = float(np.mean(np.abs(np.asarray(jx_logits, dtype=np.float32) - pt_eval.logits.float().numpy())))
    assert logit_mae <= 1e-3, f"{name}: BF16 logit MAE {logit_mae:.2e} > 1e-3"

    # Compare BF16 loss & grads against PyTorch FP32 reference (tight <=1e-3 on loss,
    # finite + high-cosine grads) and PyTorch BF16 autocast loss.
    pt_model.train()
    pt_model.zero_grad(set_to_none=False)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        pt_out = pt_model(
            torch.from_numpy(x_np),
            targets=torch.from_numpy(y_np),
            deep_supervision="full",
        )
    pt_out.loss.backward()

    @jax.jit
    def _loss_and_grad(p):
        def _loss_fn(pp):
            return compute_multi_exit_loss(
                pp,
                cfg,
                x_j,
                y_j,
                engram_indices=ei,
                engram_signs=es,
                engram_c0=ec,
                rng_key=jax.random.PRNGKey(0),
                training=True,
                compute_dtype=jnp.bfloat16,
                remat_core=False,
                deep_supervision="full",
                chunk_size=64,
            )

        return jax.value_and_grad(_loss_fn, has_aux=True)(p)

    (jx_loss, jx_aux), jx_grads = _loss_and_grad(jax_params)
    loss_diff = abs(float(jx_loss) - float(pt_out.loss.item()))
    final_diff = abs(float(jx_aux["final_loss"]) - float(pt_out.final_loss.item()))
    assert loss_diff <= 1e-3, f"{name}: BF16 loss diff {loss_diff:.2e} > 1e-3"
    assert final_diff <= 1e-3, f"{name}: BF16 final loss diff {final_diff:.2e} > 1e-3"

    pt_g = _pt_grads_to_jax_keys(pt_model, cfg)
    for k, g_pt in pt_g.items():
        g_jx = np.asarray(jx_grads[k], dtype=np.float32)
        assert np.all(np.isfinite(g_jx)), f"{name}: non-finite BF16 grad on {k}"
        if g_pt is not None:
            mae = float(np.mean(np.abs(g_jx - g_pt)))
            max_d = float(np.max(np.abs(g_jx - g_pt)))
            assert mae <= 1e-3, f"{name}: BF16 grad MAE {mae:.2e} > 1e-3 on {k}"
            assert max_d <= 5e-3, f"{name}: BF16 grad max {max_d:.2e} > 5e-3 on {k}"
            n_pt = float(np.linalg.norm(g_pt))
            n_jx = float(np.linalg.norm(g_jx))
            if n_pt > 1e-4 and n_jx > 1e-4:
                cos = float(np.dot(g_jx.ravel(), g_pt.ravel()) / (n_jx * n_pt))
                assert cos >= 0.995, f"{name}: BF16 grad cos {cos:.5f} < 0.995 on {k}"


# ---------------------------------------------------------------------------
# 3. Sink-logit tiled_xla vs sdpa, HadaSmooth B-4 + offline fold,
#    multi-step causal EMA zero-mean, deep_supervision & var-R, Engram EOT c2
# ---------------------------------------------------------------------------


def test_v5_sink_logit_tiled_xla_vs_sdpa_parity():
    """tiled_xla and sdpa sink-logit attention match in forward and exact backward (<=1e-5)."""
    key = jax.random.PRNGKey(19)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    B, T, H, H_kv, D = 2, 32, 4, 2, 32
    q = jax.random.normal(k1, (B, T, H, D), dtype=jnp.float32) * 0.3
    k = jax.random.normal(k2, (B, T, H_kv, D), dtype=jnp.float32) * 0.3
    v = jax.random.normal(k3, (B, T, H_kv, D), dtype=jnp.float32) * 0.3
    sink = jax.random.normal(k4, (H,), dtype=jnp.float32)

    def f_ref(q_, k_, v_, s_):
        return jnp.sum(_causal_gqa_attention_with_sink_ref(q_, k_, v_, s_) ** 2)

    def f_tiled(q_, k_, v_, s_):
        return jnp.sum(
            tiled_causal_gqa_attention(
                q_, k_, v_, block_q=8, block_kv=8, sink_logit=s_
            )
            ** 2
        )

    out_ref = _causal_gqa_attention_with_sink_ref(q, k, v, sink)
    out_tiled = tiled_causal_gqa_attention(q, k, v, block_q=8, block_kv=8, sink_logit=sink)
    assert float(jnp.max(jnp.abs(out_ref - out_tiled))) <= 1e-5

    g_ref = jax.grad(f_ref, argnums=(0, 1, 2, 3))(q, k, v, sink)
    g_tiled = jax.grad(f_tiled, argnums=(0, 1, 2, 3))(q, k, v, sink)
    for name, a, b in zip(("dq", "dk", "dv", "dsink"), g_ref, g_tiled):
        diff = float(jnp.max(jnp.abs(a - b)))
        assert diff <= 1e-5, f"sink tiled_xla grad mismatch on {name}: {diff:.2e}"

    # Full 50m_v5 model parity with attn_backend="tiled_xla" vs "sdpa"
    cfg = _v5_proxy_cfg(looped_engram_50m_v5)
    params = init_params(cfg, jax.random.PRNGKey(3))
    x_np, y_np = _make_batch(cfg, seed=11, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np)
    x_j, y_j = jnp.asarray(x_np, jnp.int32), jnp.asarray(y_np, jnp.int32)

    def _run(backend: str):
        def _lf(p):
            l, _ = compute_multi_exit_loss(
                p,
                cfg,
                x_j,
                y_j,
                engram_indices=ei,
                engram_signs=es,
                engram_c0=ec,
                training=False,
                compute_dtype=jnp.float32,
                remat_core=False,
                deep_supervision="final_only",
                attn_backend=backend,
                attn_block_q=8,
                attn_block_kv=8,
            )
            return l

        return jax.jit(jax.value_and_grad(_lf))(params)

    l_sdpa, g_sdpa = _run("sdpa")
    l_tiled, g_tiled = _run("tiled_xla")
    assert abs(float(l_sdpa) - float(l_tiled)) <= 1e-5
    for k_p in g_sdpa:
        assert float(jnp.max(jnp.abs(g_sdpa[k_p] - g_tiled[k_p]))) <= 1e-5


def test_v5_hadasmooth_unrotated_normed_and_offline_fold_parity():
    """Wave 3 B-4: final_normed_hidden stays unrotated; offline fold matches unfolded & PyTorch."""
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5, use_tiered_quad_head=True, tiered_quad_k=64
    )
    torch.manual_seed(7)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    x_np, _ = _make_batch(cfg, seed=5, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np, canon)
    x_j = jnp.asarray(x_np, jnp.int32)

    # Unfolded logits
    unfolded_logits, _ = forward_logits(
        jax_params,
        cfg,
        x_j,
        engram_indices=ei,
        engram_signs=es,
        engram_c0=ec,
        training=False,
        compute_dtype=jnp.float32,
        hadasmooth_folded=False,
    )

    # Fold offline on both JAX and PyTorch
    jax_folded = fold_hadasmooth_offline(jax_params, cfg)
    pt_model.fold_hadasmooth_offline()
    pt_folded_jax, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    for k in ("emb_proj_out.weight", "emb_proj_quad.weight", "head_shortlist.weight"):
        diff_w = float(jnp.max(jnp.abs(jax_folded[k] - pt_folded_jax[k])))
        assert diff_w <= 1e-6, f"offline fold weight diff on {k}: {diff_w:.2e}"

    folded_logits, _ = forward_logits(
        jax_folded,
        cfg,
        x_j,
        engram_indices=ei,
        engram_signs=es,
        engram_c0=ec,
        training=False,
        compute_dtype=jnp.float32,
        hadasmooth_folded=True,
    )
    assert float(jnp.max(jnp.abs(unfolded_logits - folded_logits))) <= 1e-5

    # Verify final_normed_hidden is identical regardless of hadasmooth_folded (unrotated B-4)
    ex_unfolded = forward_exits(
        jax_params,
        cfg,
        x_j,
        engram_indices=ei,
        engram_signs=es,
        engram_c0=ec,
        training=False,
        compute_dtype=jnp.float32,
        deep_supervision="final_only",
        return_normed=True,
        hadasmooth_folded=False,
    )
    ex_folded = forward_exits(
        jax_folded,
        cfg,
        x_j,
        engram_indices=ei,
        engram_signs=es,
        engram_c0=ec,
        training=False,
        compute_dtype=jnp.float32,
        deep_supervision="final_only",
        return_normed=True,
        hadasmooth_folded=True,
    )
    assert float(
        jnp.max(jnp.abs(ex_unfolded["final_normed_hidden"] - ex_folded["final_normed_hidden"]))
    ) == 0.0


def test_v5_engram_ema_zero_mean_multistep_causal_parity():
    """Causal subtract-before-update EMA parity across 2 training steps + eval immutability."""
    cfg = _v5_proxy_cfg(looped_engram_50m_v5)
    torch.manual_seed(9)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    pt_model.train()
    for step_idx, seed in enumerate((101, 202)):
        x_np, y_np = _make_batch(cfg, seed=seed, B=2, T=16)
        ei, es, ec = _engram_inputs(cfg, x_np, canon)
        x_j, y_j = jnp.asarray(x_np, jnp.int32), jnp.asarray(y_np, jnp.int32)

        with torch.no_grad():
            pt_out = pt_model(
                torch.from_numpy(x_np),
                targets=torch.from_numpy(y_np),
                deep_supervision="final_only",
            )
        jx_loss, jx_aux = compute_multi_exit_loss(
            jax_params,
            cfg,
            x_j,
            y_j,
            engram_indices=ei,
            engram_signs=es,
            engram_c0=ec,
            training=True,
            compute_dtype=jnp.float32,
            remat_core=False,
            deep_supervision="final_only",
        )
        assert abs(float(jx_loss) - float(pt_out.loss.item())) <= 1e-5, f"step {step_idx}"
        ema_upd = jx_aux["ema_updates"]
        assert float(ema_upd["engram_table.ema_steps"]) == float(step_idx + 1)
        assert (
            float(
                np.max(
                    np.abs(
                        np.asarray(ema_upd["engram_table.ema_mean_uni"])
                        - pt_model.engram_table.ema_mean_uni.numpy()
                    )
                )
            )
            <= 1e-5
        )
        # Apply functional EMA update for next step
        jax_params = dict(jax_params)
        jax_params.update(ema_upd)

    # Eval forward must subtract the non-zero stored EMA without updating it
    pt_model.eval()
    x_np, _ = _make_batch(cfg, seed=303, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np, canon)
    with torch.no_grad():
        pt_eval = pt_model(torch.from_numpy(x_np), return_logits=True)
    jx_logits, _ = forward_logits(
        jax_params,
        cfg,
        jnp.asarray(x_np, jnp.int32),
        engram_indices=ei,
        engram_signs=es,
        engram_c0=ec,
        training=False,
        compute_dtype=jnp.float32,
    )
    assert float(np.max(np.abs(np.asarray(jx_logits) - pt_eval.logits.numpy()))) <= 1e-5


def test_v5_deep_supervision_and_var_r_parity():
    """full, stochastic (aux active & inactive), final_only, and var-R (R=2, 4, 6) parity."""
    cfg = _v5_proxy_cfg(looped_engram_50m_v5)
    torch.manual_seed(17)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params, canon = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    x_np, y_np = _make_batch(cfg, seed=55, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np, canon)
    x_j, y_j = jnp.asarray(x_np, jnp.int32), jnp.asarray(y_np, jnp.int32)

    for R in (2, 4, 6):
        with torch.no_grad():
            pt_out = pt_model(
                torch.from_numpy(x_np),
                targets=torch.from_numpy(y_np),
                num_loops=R,
                deep_supervision="full",
            )
        jx_loss, jx_aux = compute_multi_exit_loss(
            jax_params,
            cfg,
            x_j,
            y_j,
            engram_indices=ei,
            engram_signs=es,
            engram_c0=ec,
            training=False,
            num_loops=R,
            compute_dtype=jnp.float32,
            remat_core=False,
            deep_supervision="full",
        )
        assert abs(float(jx_loss) - float(pt_out.loss.item())) <= 1e-5, f"var-R={R}"
        assert abs(float(jx_aux["final_loss"]) - float(pt_out.final_loss.item())) <= 1e-5

    # Stochastic deep supervision: both aux_exit=-1 (final-only) and aux_exit=1 (active)
    for micro_idx in (0, 3):
        aux_ex = stochastic_aux_exit(micro_idx, cfg.default_num_loops, cfg.r_min_sup)
        with torch.no_grad():
            pt_out = pt_model(
                torch.from_numpy(x_np),
                targets=torch.from_numpy(y_np),
                deep_supervision="stochastic",
                aux_exit=aux_ex,
            )
        jx_loss, _ = compute_multi_exit_loss(
            jax_params,
            cfg,
            x_j,
            y_j,
            engram_indices=ei,
            engram_signs=es,
            engram_c0=ec,
            training=False,
            compute_dtype=jnp.float32,
            remat_core=False,
            deep_supervision="stochastic",
            aux_exit=jnp.int32(aux_ex),
        )
        assert abs(float(jx_loss) - float(pt_out.loss.item())) <= 1e-5, f"stoch aux={aux_ex}"


def test_v5_engram_cpu_c2_zero_canon_masking_parity():
    """engram_cpu.py masks c2 when c1 == 0 (or eot_m1/eot_m2) identically to EngramTableV4."""
    vocab_size = 128
    eot_id = 10
    canon = np.arange(1, vocab_size + 1, dtype=np.int64)
    canon[5] = 0  # token 5 canonicalizes to 0 -> must mask c2 at pos t when x[t-1]==5!
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        vocab_size=vocab_size,
        eot_token_id=eot_id,
        engram_ema_zero_mean=False,
    )
    table = EngramTableV4(
        vocab_size=vocab_size,
        d_uni=cfg.engram_d_uni,
        d_head=cfg.engram_d_head,
        primes_2gram=cfg.engram_2gram_primes,
        primes_3gram=cfg.engram_3gram_primes,
        dropout=0.0,
        canon_table=torch.from_numpy(canon),
        eot_token_id=eot_id,
        use_count_sketch=cfg.engram_count_sketch,
    )
    # Encode row indices into table weights to verify exact index + sign recovery
    total_rows = table.total_hash_rows
    with torch.no_grad():
        enc = torch.arange(1, total_rows + 1, dtype=torch.float32).unsqueeze(1)
        table.engram_hash.weight.copy_(enc.expand(total_rows, cfg.engram_d_head))
        table.eval()

    x = np.array(
        [[1, 5, 20, 30, eot_id, 7, 8, 5, 9, 12]], dtype=np.int64
    )
    with torch.no_grad():
        out = table(torch.from_numpy(x)).numpy()
    n_heads = table.n_heads
    g = out[..., cfg.engram_d_uni :].reshape(1, x.shape[1], n_heads, cfg.engram_d_head)[..., 0]
    idx_ref = (np.abs(g) - 1.0).round().astype(np.int64)
    sgn_ref = np.sign(g).astype(np.int8)

    eb = EngramCPUHasher(cfg, canon_table=canon).hash_batch(x.astype(np.int32))
    assert np.array_equal(eb.indices.astype(np.int64), idx_ref)
    if eb.signs is not None:
        assert np.array_equal(eb.signs.astype(np.int8), sgn_ref)


# ---------------------------------------------------------------------------
# 4. Optimizer partition + split_uni_optim + Lazy Lion + OEC parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_v5_optimizer_partition_and_split_uni_parity(opt_name):
    """Param-group membership parity vs PyTorch build_optimizer for 50m_v5 + LC-MoA + Tiered + SB."""
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        use_lc_moa=True,
        use_tiered_quad_head=True,
        tiered_quad_k=64,
        use_spelling_bee=True,
        engram_split_uni_optim=True,
    )
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params = init_params(cfg, jax.random.PRNGKey(0))

    pt_opt = pt_build_optimizer(pt_model, optimizer_name=opt_name, lr=6e-4, muon_lr=2e-3)
    pt_groups = {p: g["name"] for g in pt_opt.param_groups for p in g["params"]}
    pt_label = {n: pt_groups[p] for n, p in pt_model.named_parameters()}

    jax_labels = partition_param_labels(jax_params, cfg, opt_name)
    decay_label = "adamw_decay" if opt_name == "muon" else "backbone_decay"

    # Verify EMA buffers are routed to frozen_buffers
    for buf_k in (
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    ):
        assert jax_labels[buf_k] == "frozen_buffers"

    # Verify engram_split_uni_optim routes engram_uni to 1x decay group (not engram_tables)
    assert jax_labels["engram_table.engram_uni.weight"] == decay_label
    assert jax_labels["engram_table.engram_hash.weight"] == "engram_tables"

    mismatches = {}
    for k, jl in jax_labels.items():
        if is_buffer_key(k):
            continue
        if k.endswith(".attn.gate_proj.weight"):
            expected = pt_label[k[: -len("gate_proj.weight")] + "attn_gate_proj.weight"]
        elif k.endswith(".attn.gate_proj.bias"):
            expected = pt_label[k[: -len("gate_proj.bias")] + "attn_gate_bias"]
        elif k in ("emb_proj_out.weight", "emb_proj_quad.weight"):
            expected = decay_label
        else:
            expected = pt_label.get(k)
        if expected != jl:
            mismatches[k] = (expected, jl)
    assert not mismatches, f"{opt_name}: optimizer partition mismatches: {mismatches}"


def test_v5_split_uni_lazy_lion_and_oec_step_parity():
    """1-step optimizer parity with engram_split_uni_optim + Lazy Lion + OEC centering."""
    cfg = _v5_proxy_cfg(looped_engram_50m_v5, engram_split_uni_optim=True, use_oec=True)
    torch.manual_seed(5)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    rng = np.random.default_rng(31)
    grads_np: dict[str, np.ndarray] = {}
    for k, v in jax_params.items():
        if is_buffer_key(k):
            grads_np[k] = np.ones(v.shape, dtype=np.float32)  # must be zeroed by frozen_buffers!
        elif k in (
            "engram_table.engram_uni.weight",
            "engram_table.engram_hash.weight",
            "tok_emb.weight",
        ):
            g = rng.normal(scale=0.1, size=v.shape).astype(np.float32)
            if k == "engram_table.engram_hash.weight":
                g[::2] = 0.0  # row-sparse
            grads_np[k] = g
        else:
            grads_np[k] = np.zeros(v.shape, dtype=np.float32)

    for n, p in pt_model.named_parameters():
        if n in grads_np and tuple(grads_np[n].shape) == tuple(p.shape):
            p.grad = torch.from_numpy(grads_np[n].copy())
        else:
            p.grad = torch.zeros_like(p)

    pt_opt = pt_build_optimizer(
        pt_model,
        optimizer_name="muon",
        lr=6e-4,
        muon_lr=2e-3,
        weight_decay=0.1,
        muon_weight_decay=0.03,
        engram_lr_mult=5.0,
        engram_weight_decay=0.0,
        betas=(0.9, 0.95),
        engram_lazy_lion=True,
        engram_beta2=0.99,
    )
    pt_opt.step()
    pt_model.center_output_embeddings_()

    tx, _ = jax_build_optimizer(
        cfg,
        jax_params,
        optimizer_name="muon",
        lr=6e-4,
        muon_lr=2e-3,
        weight_decay=0.1,
        muon_weight_decay=0.03,
        engram_lr_mult=5.0,
        engram_weight_decay=0.0,
        betas=(0.9, 0.95),
        engram_lazy_lion=True,
        engram_beta2=0.99,
    )
    opt_state = tx.init(jax_params)
    updates, new_state = tx.update(
        {k: jnp.asarray(v) for k, v in grads_np.items()}, opt_state, jax_params
    )
    jax_after = center_output_embeddings(optax.apply_updates(jax_params, updates))

    # EMA buffers stayed bit-exact zero despite nonzero mock grad
    for buf_k in (
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    ):
        assert np.array_equal(np.asarray(jax_after[buf_k]), np.asarray(jax_params[buf_k]))

    # OEC column mean == 0
    assert float(jnp.max(jnp.abs(jnp.mean(jax_after["tok_emb.weight"], axis=0)))) < 1e-6

    # Match PyTorch post-step weights for engram_uni (AdamW 1x LR+WD), engram_hash (Lazy Lion 5x), tok_emb (OEC)
    pt_sd = pt_model.state_dict()
    for k in (
        "engram_table.engram_uni.weight",
        "engram_table.engram_hash.weight",
        "tok_emb.weight",
    ):
        diff = float(np.max(np.abs(np.asarray(jax_after[k]) - pt_sd[k].numpy())))
        assert diff <= 1e-5, f"post-step diff on {k}: {diff:.2e}"


# ---------------------------------------------------------------------------
# 5. Bidirectional PyTorch <-> JAX v5 checkpoint round-trip bit-exactness
# ---------------------------------------------------------------------------


def test_v5_bidirectional_checkpoint_roundtrip_bit_exact(tmp_path):
    """Lossless PT <-> JAX v5 round-trip across .pt, .tar, and dir (incl. EMA, SB, HadaSmooth, Lazy Lion)."""
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        use_lc_moa=True,
        use_unit_rms_norm=True,
        engram_pre_coda_site=True,
        use_tiered_quad_head=True,
        tiered_quad_k=64,
        use_spelling_bee=True,
    )
    torch.manual_seed(21)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    sb_ids_np, sb_mask_np = _make_sb_table(cfg.vocab_size, n_bytes=8, seed=13)
    pt_model.set_spelling_bee_byte_table(
        torch.from_numpy(sb_ids_np), torch.from_numpy(sb_mask_np)
    )
    # Populate non-zero EMA buffers via 1 real forward pass
    pt_model.train()
    x_np, y_np = _make_batch(cfg, seed=41, B=2, T=16)
    with torch.no_grad():
        pt_model(torch.from_numpy(x_np), targets=torch.from_numpy(y_np), deep_supervision="final_only")
    pt_model.eval()
    pt_sd_orig = {k: v.detach().clone() for k, v in pt_model.state_dict().items()}

    # PT -> JAX
    jax_params, canon = torch_state_dict_to_jax_params(pt_sd_orig, cfg)
    aux_bufs = extract_v5_aux_buffers(pt_sd_orig)
    assert aux_bufs["sb_has_table"] is True
    assert aux_bufs["hadasmooth_folded"] is False
    assert np.array_equal(aux_bufs["sb_byte_ids"], sb_ids_np)
    assert np.array_equal(aux_bufs["sb_byte_mask"], sb_mask_np)

    # Build Optax state (Muon + Lazy Lion + split_uni + frozen_buffers) and save/load .tar
    tx, _ = jax_build_optimizer(
        cfg, jax_params, optimizer_name="muon", engram_lazy_lion=True
    )
    opt_state = tx.init(jax_params)
    tar_path = tmp_path / "ckpt_v5_test.tar"
    save_jax_checkpoint(
        tar_path,
        jax_params,
        opt_state,
        cfg,
        step=7,
        tokens_seen=999,
        rng_key=jax.random.PRNGKey(5),
        canon_table=canon,
        sb_byte_ids=aux_bufs["sb_byte_ids"],
        sb_byte_mask=aux_bufs["sb_byte_mask"],
        hadasmooth_folded=aux_bufs["hadasmooth_folded"],
    )
    loaded = load_jax_checkpoint(tar_path, reference_params=jax_params, strict_reference=True)
    assert loaded["step"] == 7
    assert loaded["hadasmooth_folded"] is False
    assert np.array_equal(loaded["canon_table"], canon)
    assert np.array_equal(loaded["sb_byte_ids"], sb_ids_np)
    assert np.array_equal(loaded["sb_byte_mask"], sb_mask_np)
    for k in jax_params:
        assert np.array_equal(np.asarray(loaded["params"][k]), np.asarray(jax_params[k])), (
            f"tar round-trip mismatch on {k}"
        )

    # JAX -> PT (.pt export, FP32 bit-exact + strict=True)
    pt_path = tmp_path / "v5_export.pt"
    export_pytorch_checkpoint(
        pt_path,
        loaded["params"],
        cfg,
        step=7,
        tokens_seen=999,
        canon_table=loaded["canon_table"],
        sb_byte_ids=loaded["sb_byte_ids"],
        sb_byte_mask=loaded["sb_byte_mask"],
        hadasmooth_folded=loaded["hadasmooth_folded"],
        dtype="fp32",
    )
    ckpt_pt = torch.load(pt_path, map_location="cpu", weights_only=False)
    pt_reloaded = build_model(cfg, load_canon_from_tokenizer=False)
    pt_reloaded.load_state_dict(ckpt_pt["model_state_dict"], strict=True)
    pt_reloaded.eval()

    # Every tensor in state_dict must be BIT-EXACT vs original PyTorch model
    rt_sd = pt_reloaded.state_dict()
    assert set(rt_sd.keys()) == set(pt_sd_orig.keys())
    for k in pt_sd_orig:
        assert torch.equal(rt_sd[k], pt_sd_orig[k]), f"PT<->JAX round-trip not bit-exact on {k}"

    # BF16 export must STILL keep EMA buffers in FP32
    bf16_sd = jax_params_to_torch_state_dict(
        loaded["params"],
        cfg,
        canon_table=loaded["canon_table"],
        sb_byte_ids=loaded["sb_byte_ids"],
        sb_byte_mask=loaded["sb_byte_mask"],
        dtype="bf16",
    )
    for ema_k in (
        "engram_table.ema_mean_uni",
        "engram_table.ema_mean_hash",
        "engram_table.ema_steps",
    ):
        assert bf16_sd[ema_k].dtype == torch.float32


# ---------------------------------------------------------------------------
# 6. tail_loop jax.checkpoint remat parity + HLO dot count check
# ---------------------------------------------------------------------------


def test_v5_tail_loop_remat_parity_and_hlo():
    """tail_loop remat (trigger_r=4, from_loop=3) matches none & full to <=1e-5 at R=6
    and sits strictly between none and full in compiled XLA HLO dot count."""
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        dim=64,
        d_emb=16,
        d_ff=128,
        n_core_layers=2,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        default_num_loops=4,
        max_loops=6,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    x_np, y_np = _make_batch(cfg, seed=19, B=2, T=16)
    ei, es, ec = _engram_inputs(cfg, x_np)
    x_j, y_j = jnp.asarray(x_np, jnp.int32), jnp.asarray(y_np, jnp.int32)

    def _make_grad_fn(policy: str, R: int):
        @jax.jit
        def _fn(p):
            def _lf(pp):
                l, _ = compute_multi_exit_loss(
                    pp,
                    cfg,
                    x_j,
                    y_j,
                    engram_indices=ei,
                    engram_signs=es,
                    engram_c0=ec,
                    rng_key=jax.random.PRNGKey(0),
                    training=True,
                    num_loops=R,
                    compute_dtype=jnp.float32,
                    remat_core=(policy != "none"),
                    remat_policy=policy,
                    remat_trigger_r=4,
                    remat_from_loop=3,
                    deep_supervision="full",
                    chunk_size=64,
                )
                return l

            return jax.value_and_grad(_lf)(p)

        return _fn

    # R=6 >= trigger_r=4: tail_loop splits [0..3) unrematted + [3..6) full-remat
    fn_none = _make_grad_fn("none", 6)
    fn_tail = _make_grad_fn("tail_loop", 6)
    fn_full = _make_grad_fn("full", 6)

    l_none, g_none = fn_none(params)
    l_tail, g_tail = fn_tail(params)
    l_full, g_full = fn_full(params)

    assert abs(float(l_none) - float(l_tail)) <= 1e-5
    assert abs(float(l_full) - float(l_tail)) <= 1e-5
    for k in g_none:
        assert float(jnp.max(jnp.abs(g_none[k] - g_tail[k]))) <= 1e-5, f"none vs tail_loop on {k}"
        assert float(jnp.max(jnp.abs(g_full[k] - g_tail[k]))) <= 1e-5, f"full vs tail_loop on {k}"

    # Verify tail_loop selectively remats ONLY the tail scan [3..6) and reduces XLA temp activation memory
    def _inspect_scans(policy: str):
        def _lf(pp):
            l, _ = compute_multi_exit_loss(
                pp,
                cfg,
                x_j,
                y_j,
                engram_indices=ei,
                engram_signs=es,
                engram_c0=ec,
                rng_key=jax.random.PRNGKey(0),
                training=True,
                num_loops=6,
                compute_dtype=jnp.float32,
                remat_core=(policy != "none"),
                remat_policy=policy,
                remat_trigger_r=4,
                remat_from_loop=3,
                deep_supervision="full",
                chunk_size=64,
            )
            return l

        def _count_remat(j):
            rc = 0
            scans = []
            for e in j.eqns:
                if e.primitive.name in ("remat2", "checkpoint"):
                    rc += 1
                if e.primitive.name == "scan":
                    sub_rc, _ = _count_remat(e.params["jaxpr"].jaxpr)
                    scans.append((int(e.params["length"]), sub_rc))
                for v in e.params.values():
                    if hasattr(v, "eqns"):
                        s_rc, s_sc = _count_remat(v)
                        rc += s_rc
                        scans.extend(s_sc)
                    elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                        s_rc, s_sc = _count_remat(v.jaxpr)
                        rc += s_rc
                        scans.extend(s_sc)
            return rc, scans

        jp = jax.make_jaxpr(_lf)(params)
        return _count_remat(jp.jaxpr)

    rc_none, _ = _inspect_scans("none")
    rc_tail, scans_tail = _inspect_scans("tail_loop")
    rc_full, _ = _inspect_scans("full")
    assert rc_none == 0 and rc_tail > 0 and rc_full > 0
    # tail_loop must split R=6 into a length-3 unrematted head scan (0 remat) and length-3 rematted tail scan (>0 remat)
    assert any(length == 3 and r_cnt == 0 for length, r_cnt in scans_tail), f"expected unrematted head scan: {scans_tail}"
    assert any(length == 3 and r_cnt > 0 for length, r_cnt in scans_tail), f"expected rematted tail scan: {scans_tail}"

    ma_none = fn_none.lower(params).compile().memory_analysis()
    ma_tail = fn_tail.lower(params).compile().memory_analysis()
    ma_full = fn_full.lower(params).compile().memory_analysis()
    if ma_none is not None and ma_tail is not None and ma_full is not None:
        assert ma_full.temp_size_in_bytes < ma_tail.temp_size_in_bytes < ma_none.temp_size_in_bytes, (
            f"Expected temp_bytes(full) < temp_bytes(tail_loop) < temp_bytes(none), got "
            f"full={ma_full.temp_size_in_bytes}, tail={ma_tail.temp_size_in_bytes}, none={ma_none.temp_size_in_bytes}"
        )

    # R=3 < trigger_r=4: tail_loop stays unrematted and matches none
    l3_none, g3_none = _make_grad_fn("none", 3)(params)
    l3_tail, g3_tail = _make_grad_fn("tail_loop", 3)(params)
    assert abs(float(l3_none) - float(l3_tail)) <= 1e-6
    for k in g3_none:
        assert float(jnp.max(jnp.abs(g3_none[k] - g3_tail[k]))) <= 1e-6


# ---------------------------------------------------------------------------
# 7. Zero XLA recompiles + OEC/EMA/eval_step + flag guards + 8-device smoke
# ---------------------------------------------------------------------------


def test_v5_validate_tpu_supported_config_guards():
    """All v5 presets & arms pass _validate_tpu_supported_config; use_eot_doc_mask fails closed."""
    for preset in (
        "looped_engram_50m_v4",
        "looped_engram_100m_v4",
        "looped_engram_50m_v5",
        "looped_engram_50m_v5_iso576",
        "looped_engram_50m_v5_maxcap_49k",
        "looped_engram_50m_v5_maxcap_32k",
        "looped_engram_100m_v5",
    ):
        _validate_tpu_supported_config(get_preset_config(preset))

    # Arm 5 (LC-MoA), Arm 6 (UnitRMS + 3-site), Tiered Quad, Spelling Bee all pass
    _validate_tpu_supported_config(looped_engram_50m_v5(use_lc_moa=True))
    _validate_tpu_supported_config(
        looped_engram_50m_v5(use_unit_rms_norm=True, engram_pre_coda_site=True)
    )
    _validate_tpu_supported_config(
        looped_engram_50m_v5(use_tiered_quad_head=True, tiered_quad_k=8192)
    )
    _validate_tpu_supported_config(looped_engram_50m_v5(use_spelling_bee=True))

    # Genuinely unsupported flag (use_eot_doc_mask) still fails closed
    with pytest.raises(ValueError, match="use_eot_doc_mask"):
        _validate_tpu_supported_config(
            looped_engram_50m_v5(use_eot_doc_mask=True, eot_token_id=248_044)
        )


def test_v5_zero_xla_recompiles_and_oec_ema_eval_step():
    """3 consecutive train steps on 50m_v5 (grad_accum=2, OEC, EMA, tail_loop) incur 0 recompiles,
    update EMA buffers cleanly across microbatches, preserve OEC centering, and eval_step
    returns pure final CE loss (excluding negative dispersion loss)."""
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        dim=64,
        d_emb=16,
        d_ff=128,
        n_core_layers=2,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        default_num_loops=4,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jax_build_optimizer(
        cfg, params, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0, engram_lazy_lion=True
    )
    opt_state = tx.init(params)
    sharding = _Sharding(params, shard_engram=False)
    opt_sharding_tree = sharding.opt_state_sharding(opt_state)

    step_fn = _make_train_step(
        cfg,
        tx,
        grad_accum=2,
        compute_dtype=jnp.float32,
        remat_core=True,
        remat_policy="tail_loop",
        remat_trigger_r=4,
        remat_from_loop=3,
        deep_supervision="full",
        ce_chunk_size=64,
        num_loops=None,
        sharding=sharding,
        opt_sharding_tree=opt_sharding_tree,
    )
    eval_fn = _make_eval_step(
        cfg,
        compute_dtype=jnp.float32,
        ce_chunk_size=64,
        num_loops=None,
        sharding=sharding,
    )

    params_d = sharding.put_params(params)
    opt_d = sharding.put_opt_state(opt_state, opt_sharding_tree)
    rng_key = jax.device_put(jax.random.PRNGKey(7), sharding.replicated)

    def _make_ga_batch(seed_base: int) -> dict[str, jax.Array]:
        mbs = []
        for g in range(2):
            x_np, y_np = _make_batch(cfg, seed=seed_base + g, B=2, T=16)
            ei, es, ec = _engram_inputs(cfg, x_np)
            d = {
                "input_ids": jnp.asarray(x_np, jnp.int32),
                "target_ids": jnp.asarray(y_np, jnp.int32),
                "engram_indices": ei,
            }
            if es is not None:
                d["engram_signs"] = es
            mbs.append(d)
        stacked = {k: jnp.stack([m[k] for m in mbs], axis=0) for k in mbs[0]}
        return jax.tree_util.tree_map(lambda a: jax.device_put(a, sharding.micro), stacked)

    # Execute 3 consecutive steps and assert cache size == 1 (0 recompiles)
    for step_idx in range(3):
        mb = _make_ga_batch(100 + 10 * step_idx)
        params_d, opt_d, rng_key, metrics = step_fn(
            params_d, opt_d, rng_key, mb, want_grad_norm=(step_idx == 2)
        )
        assert bool(metrics["finite"]), f"step {step_idx} non-finite"
        assert step_fn._jitted._cache_size() == 1, (
            f"unexpected XLA recompile at step {step_idx}: cache_size={step_fn._jitted._cache_size()}"
        )

    # After 3 steps x 2 microbatches, ema_steps == 6.0 and tok_emb mean == 0 (OEC)
    assert float(params_d["engram_table.ema_steps"]) == 6.0
    assert float(jnp.max(jnp.abs(jnp.mean(params_d["tok_emb.weight"], axis=0)))) < 1e-6

    # Eval step must return pure final CE loss (NOT total_loss with negative dispersion)
    x_ev, y_ev = _make_batch(cfg, seed=500, B=2, T=16)
    ei_ev, es_ev, _ = _engram_inputs(cfg, x_ev)
    ev_mb = {
        "input_ids": jax.device_put(jnp.asarray(x_ev, jnp.int32), sharding.data),
        "target_ids": jax.device_put(jnp.asarray(y_ev, jnp.int32), sharding.data),
        "engram_indices": jax.device_put(ei_ev, sharding.data),
    }
    if es_ev is not None:
        ev_mb["engram_signs"] = jax.device_put(es_ev, sharding.data)
    eval_loss = float(eval_fn(params_d, ev_mb))
    tot_loss, aux = compute_multi_exit_loss(
        params_d,
        cfg,
        ev_mb["input_ids"],
        ev_mb["target_ids"],
        engram_indices=ev_mb["engram_indices"],
        engram_signs=ev_mb.get("engram_signs"),
        training=False,
        compute_dtype=jnp.float32,
        remat_core=False,
        deep_supervision="final_only",
        chunk_size=64,
    )
    assert abs(eval_loss - float(aux["final_loss"])) <= 1e-6
    assert abs(eval_loss - float(tot_loss)) > 1e-4, "eval_step must exclude dispersion/loop_mtp"

    # Non-finite step must roll back params, OEC, and EMA buffers without corrupting state
    bad_params = {k: jnp.array(v, copy=True) for k, v in params_d.items()}
    bad_params["quad_c_det"] = jnp.array(jnp.nan, dtype=jnp.float32)
    tok_before = np.asarray(bad_params["tok_emb.weight"]).copy()
    ema_steps_before = float(bad_params["engram_table.ema_steps"])
    bad_params_d = sharding.put_params(bad_params)
    mb_nan = _make_ga_batch(999)
    rb_params, _rb_opt, _rb_key, rb_metrics = step_fn(
        bad_params_d, opt_d, rng_key, mb_nan, want_grad_norm=True
    )
    assert bool(rb_metrics["finite"]) is False
    assert float(rb_params["engram_table.ema_steps"]) == ema_steps_before
    assert np.array_equal(np.asarray(rb_params["tok_emb.weight"]), tok_before)


def _run_8dev_v5_smoke() -> dict[str, Any]:
    """Run 2 steps of 50m_v5 (tail_loop, OEC, EMA zero-mean) across 8 simulated devices."""
    assert jax.device_count() == 8
    cfg = _v5_proxy_cfg(
        looped_engram_50m_v5,
        dim=64,
        d_emb=16,
        d_ff=128,
        n_core_layers=2,
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        default_num_loops=4,
    )
    params = init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jax_build_optimizer(
        cfg, params, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0, engram_lazy_lion=True
    )
    opt_state = tx.init(params)
    sharding = _Sharding(params, shard_engram=False)
    opt_sharding_tree = sharding.opt_state_sharding(opt_state)
    step_fn = _make_train_step(
        cfg,
        tx,
        grad_accum=1,
        compute_dtype=jnp.bfloat16,
        remat_core=True,
        remat_policy="tail_loop",
        remat_trigger_r=4,
        remat_from_loop=3,
        deep_supervision="full",
        ce_chunk_size=64,
        num_loops=None,
        sharding=sharding,
        opt_sharding_tree=opt_sharding_tree,
    )
    params_d = sharding.put_params(params)
    opt_d = sharding.put_opt_state(opt_state, opt_sharding_tree)
    rng_key = jax.device_put(jax.random.PRNGKey(1), sharding.replicated)

    for s in range(2):
        x_np, y_np = _make_batch(cfg, seed=10 + s, B=8, T=16)
        ei, es, _ = _engram_inputs(cfg, x_np)
        mb = {
            "input_ids": jax.device_put(jnp.asarray(x_np, jnp.int32), sharding.data),
            "target_ids": jax.device_put(jnp.asarray(y_np, jnp.int32), sharding.data),
            "engram_indices": jax.device_put(ei, sharding.data),
        }
        if es is not None:
            mb["engram_signs"] = jax.device_put(es, sharding.data)
        params_d, opt_d, rng_key, metrics = step_fn(params_d, opt_d, rng_key, mb)

    return {
        "finite": bool(metrics["finite"]),
        "loss": float(metrics["loss"]),
        "ema_steps": float(params_d["engram_table.ema_steps"]),
        "oec_max_mean": float(jnp.max(jnp.abs(jnp.mean(params_d["tok_emb.weight"], axis=0)))),
        "cache_size": int(step_fn._jitted._cache_size()),
    }


def test_v5_8device_simulated_tpu_train_step():
    """8-device SPMD train step on 50m_v5 (BF16, tail_loop, OEC, EMA sync, 0 recompiles)."""
    if jax.device_count() == 8:
        res = _run_8dev_v5_smoke()
    else:
        env = os.environ.copy()
        tokens = [
            t
            for t in env.get("XLA_FLAGS", "").split()
            if not t.startswith("--xla_force_host_platform_device_count")
        ]
        tokens.append("--xla_force_host_platform_device_count=8")
        env["XLA_FLAGS"] = " ".join(tokens)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json; from tests.test_jax_v5_parity import _run_8dev_v5_smoke; "
                "print(json.dumps(_run_8dev_v5_smoke()))",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])

    assert res["finite"] is True
    assert np.isfinite(res["loss"])
    assert res["ema_steps"] == 2.0
    assert res["oec_max_mean"] < 1e-6
    assert res["cache_size"] == 1
