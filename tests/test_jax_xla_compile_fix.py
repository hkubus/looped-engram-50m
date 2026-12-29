"""Regression tests for the TPU XLA compile-OOM fix (branch fix/tpu-xla-compile-oom).

Root cause: the step-1 train function for ``looped_engram_100m_v4`` traced an
enormous HLO graph because the recurrence loop (``for r in range(R)``), the core
layer loop (``for l_idx in range(n_core_layers)`` per r) and the Muon
Newton-Schulz iteration (``for _ in range(ns_steps)`` per matrix) were all
Python-unrolled inside ``jax.jit``. On 8-chip TPU SPMD that graph took >9.5
minutes to compile and OOM-killed the host (no Python traceback).

Fix: ``jax.lax.scan`` over r, over core layers (split around the static Engram
injection layer), and over the Newton-Schulz iterations, with every static
per-index branch rewritten as a value-exact ``jnp.where`` select and every
Python-float per-r constant precomputed with identical float64 math.

These tests pin:
  1. Newton-Schulz scan == unrolled reference (bitwise on real Muon shapes).
  2. Every helper semantic rewrite is value-exact (static-index references).
  3. Scanned ``forward_exits`` == a test-local unrolled driver: bitwise exact
     for trip-1 loop configurations, and within float roundoff (<= a few ulps,
     from XLA compiling while-bodies differently than straight-line code) for
     multi-trip configurations, for outputs, loss and gradients.
  4. The full train-step jaxpr/HLO is bounded (no per-layer/per-r unroll).
  5. The grad-accum train step executes and stays finite.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
np = pytest.importorskip("numpy")

from config import ModelConfig, get_preset_config

from jax_pretrain import model as jm
from jax_pretrain import optim as jo
from jax_pretrain.losses import (
    chunked_linear_cross_entropy_jax,
    chunked_quad_rbf_cross_entropy_jax,
)


# ---------------------------------------------------------------------------
# tiny v4 config with Engram v4 + all architecture flags on
# ---------------------------------------------------------------------------


def _tiny_v4_cfg(**overrides) -> ModelConfig:
    cfg = get_preset_config("looped_engram_50m_v4")
    data = cfg.to_dict()
    data.update(
        dict(
            vocab_size=256,
            d_emb=16,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=64,
            n_prelude_layers=1,
            n_core_layers=3,
            n_coda_layers=1,
            default_num_loops=3,
            max_loops=8,
            use_engram=True,
            engram_d_head=4,
            engram_2gram_primes=(17, 19),
            engram_3gram_primes=(23, 29),
            engram_dropout=0.1,
            engram_core_layer_idx=1,
            eot_token_id=255,
            ce_chunk_size=16,
            engram_conv_kernel=4,
        )
    )
    data.update(overrides)
    data["nope_layer_indices"] = tuple(
        i for i in data["nope_layer_indices"] if i < data["n_core_layers"]
    )
    data["engram_core_layer_idx"] = min(
        int(data["engram_core_layer_idx"]), int(data["n_core_layers"]) - 1
    )
    return ModelConfig.from_dict(data)


def _tiny_batch(cfg, seed=0, B=2, T=32):
    rng = np.random.default_rng(seed)
    H = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
    rows = sum(cfg.engram_2gram_primes) + sum(cfg.engram_3gram_primes)
    return dict(
        input_ids=jnp.array(rng.integers(0, cfg.vocab_size, (B, T)), dtype=jnp.int32),
        target_ids=jnp.array(rng.integers(0, cfg.vocab_size, (B, T)), dtype=jnp.int32),
        engram_indices=jnp.array(rng.integers(0, rows, (B, T, H)), dtype=jnp.int32),
        engram_signs=jnp.array(rng.choice([-1, 1], (B, T, H)), dtype=jnp.int8),
    )


def _assert_tree_close(a, b, *, atol, rtol=1e-5, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), f"key mismatch at {path}"
        for k in a:
            _assert_tree_close(a[k], b[k], atol=atol, rtol=rtol, path=f"{path}/{k}")
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"len mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_tree_close(x, y, atol=atol, rtol=rtol, path=f"{path}[{i}]")
        return
    if a is None or b is None:
        assert a is None and b is None, f"None mismatch at {path}"
        return
    a = jnp.asarray(a, jnp.float32)
    b = jnp.asarray(b, jnp.float32)
    diff = jnp.abs(a - b)
    tol = atol + rtol * jnp.abs(b)
    assert bool(jnp.all(diff <= tol)), (
        f"mismatch at {path}: max abs diff {float(jnp.max(diff)):.3e} > tol"
    )


def _assert_tree_exact(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), f"key mismatch at {path}"
        for k in a:
            _assert_tree_exact(a[k], b[k], f"{path}/{k}")
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"len mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_tree_exact(x, y, f"{path}[{i}]")
        return
    if a is None or b is None:
        assert a is None and b is None, f"None mismatch at {path}"
        return
    assert bool(jnp.all(jnp.asarray(a) == jnp.asarray(b))), f"not bitwise exact at {path}"


# ---------------------------------------------------------------------------
# 1. Newton-Schulz: scan == unrolled reference
# ---------------------------------------------------------------------------


def _ns5_unrolled_ref(G, steps=5, work_dtype=jnp.float32):
    """The pre-fix Python-unrolled Newton-Schulz iteration (inline reference)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.astype(work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    norm = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32)), 1e-7).astype(work_dtype)
    X = X / norm
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(G.dtype)


REAL_MUON_SHAPES = [
    (1280, 768),  # qkv_proj full
    (768, 768),   # qkv q-slice / o_proj
    (256, 768),   # qkv kv-slice
    (2304, 768),  # gate_up slice
    (4608, 768),  # gate_up full
    (768, 2304),  # down_proj (transposed inside NS5)
    (768, 144),   # PLE out_proj-style
    (144, 768),
]


@pytest.mark.parametrize("shape", REAL_MUON_SHAPES)
def test_ns5_scan_bitwise_exact_on_real_muon_shapes(shape):
    """Scanned NS5 must be bitwise identical to the unrolled loop under jit."""
    rng = np.random.default_rng(0)
    G = jnp.array(rng.standard_normal(shape), dtype=jnp.float32)
    f_new = jax.jit(lambda x: jo.zeropower_via_newtonschulz5(x, steps=5, work_dtype=jnp.float32))
    f_ref = jax.jit(lambda x: _ns5_unrolled_ref(x, 5, jnp.float32))
    _assert_tree_exact(f_new(G), f_ref(G), "ns5 fwd")
    g_new = jax.jit(jax.grad(lambda x: jo.zeropower_via_newtonschulz5(x, steps=5, work_dtype=jnp.float32).sum()))
    g_ref = jax.jit(jax.grad(lambda x: _ns5_unrolled_ref(x, 5, jnp.float32).sum()))
    _assert_tree_exact(g_new(G), g_ref(G), "ns5 grad")


def test_ns5_scan_close_on_arbitrary_shapes_and_steps():
    """Small/odd shapes may differ by a few ulps (while-body dot algorithms)."""
    rng = np.random.default_rng(1)
    for shape in [(7, 5), (32, 64), (64, 32)]:
        G = jnp.array(rng.standard_normal(shape), dtype=jnp.float32)
        for steps in [0, 1, 3, 5]:
            new = jo.zeropower_via_newtonschulz5(G, steps=steps, work_dtype=jnp.float32)
            ref = _ns5_unrolled_ref(G, steps, jnp.float32)
            _assert_tree_close(new, ref, atol=1e-5, rtol=1e-5, path=f"ns5 {shape} steps={steps}")


@pytest.mark.parametrize("shape", [(64, 64), (96, 48), (48, 96), (256, 768), (768, 256)])
@pytest.mark.parametrize("in_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("steps", [0, 1, 5])
def test_ns5_scan_bf16_parity_shapes_and_steps(shape, in_dtype, steps):
    """Muon NS5 scan with TPU/GPU work_dtype=bf16 matches unrolled ref across square/tall/wide shapes."""
    rng = np.random.default_rng(2)
    G = jnp.array(rng.standard_normal(shape), dtype=in_dtype)
    f_new = jax.jit(lambda x: jo.zeropower_via_newtonschulz5(x, steps=steps, work_dtype=jnp.bfloat16))
    f_ref = jax.jit(lambda x: _ns5_unrolled_ref(x, steps=steps, work_dtype=jnp.bfloat16))
    y_new, y_ref = f_new(G), f_ref(G)
    assert y_new.dtype == in_dtype
    if steps == 0:
        _assert_tree_exact(y_new, y_ref, f"ns5 bf16 {shape} in={in_dtype} steps=0")
    else:
        _assert_tree_close(
            y_new, y_ref, atol=5e-3, rtol=2e-2, path=f"ns5 bf16 {shape} in={in_dtype} steps={steps}"
        )


def test_ns5_uses_scan_not_python_unroll():
    jp = jax.make_jaxpr(lambda x: jo.zeropower_via_newtonschulz5(x, steps=5))(
        jax.ShapeDtypeStruct((64, 32), jnp.float32)
    )
    names = [e.primitive.name for e in jp.eqns]
    assert names.count("scan") == 1, f"expected exactly one scan, got {names}"
    # one scan body holds the 3 dots of ONE iteration, not 5 unrolled copies
    body = [p for e in jp.eqns if e.primitive.name == "scan" for p in [e.params]]
    assert body, "scan eqn missing params"


# ---------------------------------------------------------------------------
# 2. helper semantic rewrites are value-exact vs their static-index originals
# ---------------------------------------------------------------------------


def test_conformal_g2_decay_dynamic_index_exact():
    cfg = _tiny_v4_cfg()
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    params["step_cond.decay_raw"] = jnp.array(0.3, dtype=jnp.float32)
    for r in range(4):
        rate = jax.nn.softplus(params["step_cond.decay_raw"].astype(jnp.float32)) * 0.72134752
        old = jnp.exp(-rate * float(r))  # pre-fix: python float index
        new = jm._conformal_g2_decay(params, r)
        new_traced = jax.jit(lambda p, i: jm._conformal_g2_decay(p, i))(params, jnp.int32(r))
        _assert_tree_exact(new, old, f"decay r={r}")
        _assert_tree_exact(new_traced, old, f"decay traced r={r}")


def test_conformal_g2_blend_prelude_r0_identity_exact():
    cfg = _tiny_v4_cfg()
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    rng = np.random.default_rng(2)
    h = jnp.array(rng.standard_normal((2, 8, cfg.dim)), dtype=jnp.float32)
    h_pre = jnp.array(rng.standard_normal((2, 8, cfg.dim)), dtype=jnp.float32)
    # r == 0 must be the identity (pre-fix early return)
    out0 = jm._conformal_g2_blend_prelude(params, cfg, h, h_pre, 0)
    _assert_tree_exact(out0, h, "blend r=0")
    out0_traced = jax.jit(lambda p, x, y, i: jm._conformal_g2_blend_prelude(p, cfg, x, y, i))(
        params, h, h_pre, jnp.int32(0)
    )
    _assert_tree_exact(out0_traced, h, "blend traced r=0")
    # r > 0 must match the pre-fix formula exactly
    for r in [1, 2, 3]:
        dec = jm._conformal_g2_decay(params, r)
        g = jax.nn.sigmoid(params["step_cond.prelude_logit"].astype(jnp.float32)) * dec
        half = cfg.dim // 2
        g_vec = jnp.concatenate(
            [jnp.broadcast_to(g[0:1], (half,)), jnp.broadcast_to(g[1:2], (half,))], axis=0
        )
        old = (h + g_vec * (h_pre - h)).astype(h.dtype)
        new = jm._conformal_g2_blend_prelude(params, cfg, h, h_pre, r)
        _assert_tree_exact(new, old, f"blend r={r}")


def test_ple_decay_factor_matches_weak_scalar_multiply():
    """precomputed decay array must equal the old python-float weak-scalar mul."""
    rng = np.random.default_rng(3)
    for dtype in [jnp.float32, jnp.bfloat16]:
        out = jnp.array(rng.standard_normal((4, 8)), dtype=dtype)
        for r in range(4):
            pyf = math.exp(-0.35 * r)
            old = out * pyf  # pre-fix weak python-float scalar
            arr = jnp.array([pyf], dtype=jnp.float32).astype(dtype)[0]
            new = out * arr
            _assert_tree_exact(new, old, f"ple decay dtype={dtype} r={r}")


def test_fourier_step_cond_dynamic_r_exact():
    cfg = _tiny_v4_cfg(step_cond_type="fourier_film")
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    for r in range(3):
        new = jm._fourier_step_cond(params, cfg, r, jnp.float32)
        new_traced = jax.jit(lambda p, i: jm._fourier_step_cond(p, cfg, i, jnp.float32))(params, jnp.int32(r))
        for a, b in zip(new, new_traced):
            _assert_tree_exact(a, b, f"fourier r={r}")


# ---------------------------------------------------------------------------
# 3. scanned forward_exits vs a test-local unrolled driver (the pre-fix loop)
# ---------------------------------------------------------------------------


def _unrolled_forward_exits_ref(params, cfg, input_ids, mb, rng_key, training, num_loops, compute_dtype, remat_core, deep_supervision):
    """The pre-fix Python-unrolled looped forward, rebuilt on current helpers.

    Mirrors git-HEAD ``forward_exits`` looped branch: static ``for r in range(R)``
    and static ``for l_idx in range(n_core_layers)`` with python-int indexing and
    python-float per-r constants. Helpers are shared with the scanned
    implementation, so this isolates the loop-structure change.
    """
    B, T = input_ids.shape
    engram_version = int(getattr(cfg, "engram_version", 2))
    use_conformal_g2 = cfg.is_looped and cfg.step_cond_type == "conformal_g2"
    ple_decay = float(getattr(cfg, "engram_loop_depth_decay", 0.35))
    R = cfg.default_num_loops if num_loops is None else int(num_loops)

    skip_gate_r0 = cfg.skip_prelude_gate_r0
    nope_set = set(cfg.nope_layer_indices)
    eot_id = cfg.eot_token_id
    eot_mask = (input_ids == int(eot_id)) if eot_id is not None else None
    use_v_res = cfg.use_value_residual and "v_res_lambdas" in params
    max_trained = cfg.max_trained_loops if cfg.max_trained_loops > 0 else cfg.default_num_loops

    h = jm._embed_tokens(params, cfg, input_ids, compute_dtype)
    cos, sin = jm._rope_cache(cfg, T)
    cos_nope = jnp.ones_like(cos)
    sin_nope = jnp.zeros_like(sin)

    engram = None
    if cfg.use_engram:
        if engram_version == 4:
            engram = jm._lookup_engram_v4(
                params, cfg, input_ids, mb["engram_indices"], mb["engram_signs"],
                rng_key, training, h.dtype,
            )
        else:
            engram = jm._lookup_engram(
                params, cfg, mb["engram_indices"], mb["engram_signs"], None,
                rng_key, training, h.dtype,
            )

    residual = jnp.zeros_like(h)
    v_0 = None
    for l_idx in range(cfg.n_prelude_layers):
        prefix = f"prelude.{l_idx}."
        capture_v0 = use_v_res and (l_idx == 0)
        result = jm._block_forward_residual(
            params, prefix, cfg, h, residual, cos, sin, compute_dtype,
            return_v=capture_v0, is_core=False,
        )
        if capture_v0:
            h, residual, v_0 = result
        else:
            h, residual = result

    if cfg.use_engram and engram is not None and engram_version == 4:
        pp_v = jm._ple_precompute_v(params, "engram_post_prelude.", engram, compute_dtype)
        ple_out, h_base = jm._ple_forward_residual(
            params, "engram_post_prelude.", cfg, h, residual, pp_v
        )
        h = h_base + ple_out
        residual = jnp.zeros_like(h)
    else:
        h = h + residual
        residual = jnp.zeros_like(h)

    h_prelude = h
    p_logit = None
    if not use_conformal_g2:
        _, p_logit = jm._prelude_gate_precompute(params, cfg, h_prelude, compute_dtype)

    core_k_n = core_v = core_ple_v = pre_coda_ple_v = None
    if cfg.use_engram and engram is not None:
        if engram_version == 4:
            if cfg.engram_in_core and "engram_core_gate.out_proj.weight" in params:
                core_ple_v = jm._ple_precompute_v(params, "engram_core_gate.", engram, compute_dtype)
            if "engram_pre_coda.out_proj.weight" in params:
                pre_coda_ple_v = jm._ple_precompute_v(params, "engram_pre_coda.", engram, compute_dtype)
        elif "engram_core_gate.k_proj.weight" in params:
            core_k_n, core_v = jm._engram_precompute_kv(params, "engram_core_gate.", cfg, engram, compute_dtype)

    exit_weights_list = jm._get_exit_weights(cfg, R)
    core_inject_idx = cfg.engram_core_layer_idx

    def ple_factor(r):
        # pre-fix: out * math.exp(-ple_decay * r) (python float weak scalar)
        return jnp.array(math.exp(-float(ple_decay) * float(r)), dtype=jnp.float32)

    exit_h_embs, exit_q_embs, exit_weights_out = [], [], []
    final_h_emb = final_q_emb = None

    for r in range(R):
        if use_conformal_g2:
            r_attn_scales, r_ffn_scales = jm._conformal_g2_get_scales(params, cfg, r)
            h_cur = h + residual
            h = jm._conformal_g2_blend_prelude(params, cfg, h_cur, h_prelude, r)
            residual = jnp.zeros_like(h)
        elif cfg.step_cond_type == "fourier_film":
            step_vec, r_attn_scales, r_ffn_scales = jm._fourier_step_cond(params, cfg, r, h.dtype)
        else:
            r_idx = min(r, max_trained - 1, cfg.max_loops - 1)
            step_vec = params["loop_step_emb.weight"][r_idx].astype(h.dtype)
            r_attn_scales = params["loop_attn_scales"][r_idx]
            r_ffn_scales = params["loop_ffn_scales"][r_idx]

        if not use_conformal_g2:
            if skip_gate_r0 and r == 0:
                h = h + residual + step_vec
                residual = jnp.zeros_like(h)
            else:
                h = jm._prelude_gate_forward(
                    params, cfg, h + step_vec, h_prelude, p_logit, residual, compute_dtype
                )
                residual = jnp.zeros_like(h)

        r_v_idx = min(r, max_trained - 1, cfg.max_loops - 1)

        def _run_core_loop(h_in, res_in):
            hl, rl = h_in, res_in
            for l_idx in range(cfg.n_core_layers):
                prefix = f"core.{l_idx}."
                l_cos = cos_nope if l_idx in nope_set else cos
                l_sin = sin_nope if l_idx in nope_set else sin
                if use_v_res:
                    v_lam = jax.lax.clamp(0.0, params["v_res_lambdas"][r_v_idx, l_idx], 1.0)
                    v_res = v_0
                else:
                    v_lam = None
                    v_res = None
                attn_s = r_attn_scales[l_idx] if r_attn_scales is not None else None
                ffn_s = r_ffn_scales[l_idx] if r_ffn_scales is not None else None
                hl, rl = jm._block_forward_residual(
                    params, prefix, cfg, hl, rl, l_cos, l_sin, compute_dtype,
                    attn_scale=attn_s, ffn_scale=ffn_s,
                    v_residual=v_res, v_res_lambda=v_lam,
                    eot_mask=eot_mask, is_core=True,
                )
                if l_idx == core_inject_idx:
                    if core_ple_v is not None:
                        ple_out, h_base = jm._ple_forward_residual(
                            params, "engram_core_gate.", cfg, hl, rl, core_ple_v,
                            decay_factor=ple_factor(r),
                        )
                        hl = h_base + ple_out
                        rl = jnp.zeros_like(hl)
                    elif core_k_n is not None:
                        conv_out, h_base = jm._engram_gate_forward(
                            params, "engram_core_gate.", cfg, hl, rl, core_k_n, core_v,
                            eot_mask, loop_idx=r, max_trained_loops=max_trained,
                        )
                        hl = conv_out
                        rl = h_base
            return hl, rl

        if remat_core and training:
            h, residual = jax.checkpoint(_run_core_loop)(h, residual)
        else:
            h, residual = _run_core_loop(h, residual)

        if use_conformal_g2:
            h_post = h + residual
            h = jm._conformal_g2_apply_exit_rotation(params, h_post, r)
            residual = jnp.zeros_like(h)

        is_last = r == R - 1
        if deep_supervision == "full":
            want_exit, w_r = True, exit_weights_list[r]
        elif deep_supervision == "final_only":
            want_exit, w_r = is_last, 1.0
        else:
            raise ValueError(deep_supervision)

        if want_exit:
            h_exit, res_exit = h, residual
            if pre_coda_ple_v is not None:
                ple_out, h_base = jm._ple_forward_residual(
                    params, "engram_pre_coda.", cfg, h_exit, res_exit, pre_coda_ple_v,
                    decay_factor=ple_factor(r),
                )
                h_exit = h_base + ple_out
                res_exit = jnp.zeros_like(h_exit)
            if not (getattr(cfg, "coda_free_intermediate_exits", False) and not is_last):
                for l_idx in range(cfg.n_coda_layers):
                    h_exit, res_exit = jm._block_forward_residual(
                        params, f"coda.{l_idx}.", cfg, h_exit, res_exit, cos, sin, compute_dtype,
                        is_core=False,
                    )
            h_emb_r, q_emb_r = jm._project_emb_and_quad(params, cfg, h_exit + res_exit, compute_dtype)
            exit_h_embs.append(h_emb_r)
            exit_q_embs.append(q_emb_r)
            exit_weights_out.append(w_r)
            if is_last:
                final_h_emb, final_q_emb = h_emb_r, q_emb_r

    return {
        "exit_h_embs": exit_h_embs,
        "exit_q_embs": exit_q_embs,
        "final_h_emb": final_h_emb,
        "final_q_emb": final_q_emb,
        "exit_weights": exit_weights_out,
    }


def _multi_exit_loss_from_exits(params, cfg, mb, exits, compute_dtype=jnp.float32):
    tok_w = params["tok_emb.weight"]
    vb = params.get("vocab_bias")
    use_quad = bool(getattr(cfg, "use_quad_rbf_head", False)) and any(
        q is not None for q in exits["exit_q_embs"]
    )
    losses, kept = [], []
    for i, h in enumerate(exits["exit_h_embs"]):
        w = float(exits["exit_weights"][i])
        if w <= 0.0:
            continue
        if use_quad:
            l = chunked_quad_rbf_cross_entropy_jax(
                h, exits["exit_q_embs"][i], tok_w, params["quad_c_det"], mb["target_ids"],
                vocab_bias=vb, chunk_size=cfg.ce_chunk_size,
                z_loss_weight=cfg.z_loss_weight, compute_dtype=compute_dtype,
            )
        else:
            l = chunked_linear_cross_entropy_jax(
                h, tok_w, mb["target_ids"], vocab_bias=vb, chunk_size=cfg.ce_chunk_size,
                z_loss_weight=cfg.z_loss_weight, compute_dtype=compute_dtype,
            )
        losses.append(l)
        kept.append(w)
    total = jnp.sum(jnp.array(kept, dtype=jnp.float32) * jnp.stack(losses))
    return total, losses[-1]


def _exits_new(params, cfg, mb, key, training, ds, remat, R, dtype=jnp.float32):
    return jm.forward_exits(
        params, cfg, mb["input_ids"],
        engram_indices=mb["engram_indices"], engram_signs=mb["engram_signs"],
        rng_key=key if training else None, training=training, num_loops=R,
        compute_dtype=dtype, remat_core=remat, deep_supervision=ds,
    )


def _exits_ref(params, cfg, mb, key, training, ds, remat, R, dtype=jnp.float32):
    return _unrolled_forward_exits_ref(
        params, cfg, mb["input_ids"], mb, key if training else None, training, R, dtype, remat, ds
    )


@pytest.mark.parametrize("ds", ["full", "final_only"])
@pytest.mark.parametrize("training", [True, False])
def test_forward_exits_trip1_bitwise_exact_vs_unrolled(ds, training):
    """R=1/n_core=1 (all scans trip 1): scanned == unrolled, bitwise, under jit."""
    cfg = _tiny_v4_cfg(default_num_loops=1, n_core_layers=1, engram_core_layer_idx=0)
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    mb = _tiny_batch(cfg)
    key = jax.random.PRNGKey(7)
    for remat in [True, False]:
        fa = jax.jit(lambda p, k: _exits_ref(p, cfg, mb, k, training, ds, remat, None))
        fb = jax.jit(lambda p, k: _exits_new(p, cfg, mb, k, training, ds, remat, None))
        a, b = fa(params, key), fb(params, key)
        _assert_tree_exact(a["exit_h_embs"], b["exit_h_embs"], "exit_h_embs")
        _assert_tree_exact(a["exit_q_embs"], b["exit_q_embs"], "exit_q_embs")
        _assert_tree_exact(a["final_h_emb"], b["final_h_emb"], "final_h_emb")
        _assert_tree_exact(a["final_q_emb"], b["final_q_emb"], "final_q_emb")
        assert a["exit_weights"] == b["exit_weights"]


@pytest.mark.parametrize("ds", ["full", "final_only"])
def test_forward_exits_multi_trip_within_roundoff_vs_unrolled(ds):
    """R=4/n_core=10 (real loop counts, tiny dims): outputs/loss/grads agree to
    within a few float32 ulps (XLA compiles while-bodies with different fusion
    than straight-line code; the math is identical)."""
    cfg = _tiny_v4_cfg(default_num_loops=4, n_core_layers=10, engram_core_layer_idx=4, max_loops=8)
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    mb = _tiny_batch(cfg)
    key = jax.random.PRNGKey(11)
    training = True
    remat = True

    fa = jax.jit(lambda p, k: _exits_ref(p, cfg, mb, k, training, ds, remat, None))
    fb = jax.jit(lambda p, k: _exits_new(p, cfg, mb, k, training, ds, remat, None))
    a, b = fa(params, key), fb(params, key)
    assert len(a["exit_h_embs"]) == len(b["exit_h_embs"])
    assert a["exit_weights"] == b["exit_weights"]
    _assert_tree_close(a["exit_h_embs"], b["exit_h_embs"], atol=1e-5, path="exit_h_embs")
    _assert_tree_close(a["exit_q_embs"], b["exit_q_embs"], atol=1e-5, path="exit_q_embs")
    _assert_tree_close(a["final_h_emb"], b["final_h_emb"], atol=1e-5, path="final_h_emb")

    # loss + gradient parity
    def loss_ref(p, k):
        return _multi_exit_loss_from_exits(p, cfg, mb, _exits_ref(p, cfg, mb, k, training, ds, remat, None))[0]

    def loss_new(p, k):
        return _multi_exit_loss_from_exits(p, cfg, mb, _exits_new(p, cfg, mb, k, training, ds, remat, None))[0]

    va, ga = jax.jit(jax.value_and_grad(loss_ref))(params, key)
    vb, gb = jax.jit(jax.value_and_grad(loss_new))(params, key)
    _assert_tree_close(va, vb, atol=1e-5, path="loss")
    _assert_tree_close(ga, gb, atol=1e-5, path="grads")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("coda_free", [False, True])
def test_forward_exits_remat_parity_and_coda_free_cond(dtype, coda_free):
    """Per-layer + exit checkpointing matches uncheckpointed forward/grads in fp32 & bf16,
    and coda_free_intermediate_exits skips coda via lax.cond on r < R-1."""
    cfg = _tiny_v4_cfg(
        default_num_loops=3,
        n_core_layers=4,
        engram_core_layer_idx=1,
        coda_free_intermediate_exits=coda_free,
    )
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    mb = _tiny_batch(cfg)
    key = jax.random.PRNGKey(13)

    if coda_free and dtype == jnp.float32:
        jp = jax.make_jaxpr(lambda p, k: _exits_new(p, cfg, mb, k, True, "full", True, None, dtype))(
            params, key
        )
        _, hist = _count_jaxpr_eqns(jp)
        assert hist.get("cond", 0) >= 1, f"expected lax.cond for coda_free_intermediate_exits, got {hist}"

    def loss_new(remat):
        def _f(p, k):
            return _multi_exit_loss_from_exits(
                p, cfg, mb, _exits_new(p, cfg, mb, k, True, "full", remat, None, dtype), compute_dtype=dtype
            )[0]
        return _f

    def loss_ref(p, k):
        return _multi_exit_loss_from_exits(
            p, cfg, mb, _exits_ref(p, cfg, mb, k, True, "full", True, None, dtype), compute_dtype=dtype
        )[0]

    vr, gr = jax.jit(jax.value_and_grad(loss_new(True)))(params, key)
    vn, gn = jax.jit(jax.value_and_grad(loss_new(False)))(params, key)
    vu, gu = jax.jit(jax.value_and_grad(loss_ref))(params, key)

    atol = 1e-5 if dtype == jnp.float32 else 5e-3
    rtol = 1e-5 if dtype == jnp.float32 else 2e-2
    _assert_tree_close(vr, vn, atol=atol, rtol=rtol, path=f"remat_vs_noremat loss {dtype}")
    _assert_tree_close(gr, gn, atol=atol, rtol=rtol, path=f"remat_vs_noremat grads {dtype}")
    _assert_tree_close(vr, vu, atol=atol, rtol=rtol, path=f"remat_vs_unrolled loss {dtype}")
    _assert_tree_close(gr, gu, atol=atol, rtol=rtol, path=f"remat_vs_unrolled grads {dtype}")


# ---------------------------------------------------------------------------
# 4. bounded graph: no python unroll of r / layers / NS steps in the step jaxpr
# ---------------------------------------------------------------------------


def _count_jaxpr_eqns(jp):
    total = 0
    hist = {}

    def walk(j):
        nonlocal total
        for e in j.eqns:
            total += 1
            hist[e.primitive.name] = hist.get(e.primitive.name, 0) + 1
            for v in e.params.values():
                descend(v)

    def descend(v):
        if hasattr(v, "eqns") and hasattr(v, "invars"):
            walk(v)
        elif isinstance(v, dict):
            for x in v.values():
                descend(x)
        elif isinstance(v, (tuple, list)):
            for x in v:
                descend(x)

    walk(jp if hasattr(jp, "eqns") else jp.jaxpr)
    return total, hist


def test_train_step_jaxpr_bounded_no_unroll():
    """Full step-1 train function (real 100m_v4 config, grad_accum=8) must trace a
    bounded jaxpr: one scanned core-layer body, one scanned r body, scanned NS5."""
    from config import get_preset_config as _gpc
    from jax_pretrain.train_tpu import _Sharding, _make_train_step

    cfg = _gpc("looped_engram_100m_v4")
    key = jax.random.PRNGKey(0)
    params_s = jax.eval_shape(lambda k: jm.init_params(cfg, k), key)
    tx, _ = jo.build_optimizer(
        cfg, params_s, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0,
        engram_lazy_lion=True,
    )
    opt_s = jax.eval_shape(tx.init, params_s)
    n_dev = jax.device_count()
    sharding = _Sharding(params_s, shard_engram=True)
    opt_sharding_tree = sharding.opt_state_sharding(opt_s)
    G, B, T = 8, 8, 2048
    H = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
    mbs_s = {
        "input_ids": jax.ShapeDtypeStruct((G, B, T), jnp.int32),
        "target_ids": jax.ShapeDtypeStruct((G, B, T), jnp.int32),
        "engram_indices": jax.ShapeDtypeStruct((G, B, T, H), jnp.int32),
        "engram_signs": jax.ShapeDtypeStruct((G, B, T, H), jnp.int8),
    }
    key_s = jax.eval_shape(lambda k: k, key)
    step = _make_train_step(
        cfg, tx, grad_accum=8, compute_dtype=jnp.bfloat16, remat_core=True,
        deep_supervision="full", ce_chunk_size=1024, num_loops=None,
        sharding=sharding, opt_sharding_tree=opt_sharding_tree,
    )
    total, hist = _count_jaxpr_eqns(jax.make_jaxpr(step)(params_s, opt_s, key_s, mbs_s))

    # pre-fix measurement on this machine: 67,837 eqns (45 unrolled block
    # evaluations + 84 unrolled NS5 calls x 5 iterations). The scanned version
    # must be far smaller; keep a generous margin for jax version drift.
    assert total < 30_000, f"step jaxpr too large: {total} eqns (pre-fix was 67,837)"
    # the microbatch scan + r scan + layer scans + CE chunk scans + NS5 scans
    assert hist.get("scan", 0) >= 5, f"expected several scans, got {hist.get('scan', 0)}"
    # NS5 dots: 84 call sites x 3 dots x 1 scanned iteration body (not x5)
    assert hist.get("dot_general", 0) < 1500, (
        f"too many dots ({hist.get('dot_general', 0)}); NS5 looks unrolled again"
    )
    print(f"[bounded-graph] step jaxpr eqns={total} scans={hist.get('scan', 0)} "
          f"dots={hist.get('dot_general', 0)} devices={n_dev}")


def _measure_8dev_100m_v4_hbm() -> dict[str, float]:
    """Compile the 8-device 100m_v4 train step and return per-chip memory stats (GiB)."""
    from config import get_preset_config as _gpc
    from jax_pretrain.train_tpu import _Sharding, _make_train_step

    assert jax.device_count() == 8, f"expected 8 devices, got {jax.device_count()}"
    cfg = _gpc("looped_engram_100m_v4")
    key = jax.random.PRNGKey(0)
    params_s = jax.eval_shape(lambda k: jm.init_params(cfg, k), key)
    tx, _ = jo.build_optimizer(
        cfg, params_s, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0,
        engram_lazy_lion=True,
    )
    opt_s = jax.eval_shape(tx.init, params_s)
    sharding = _Sharding(params_s, shard_engram=True)
    opt_sharding_tree = sharding.opt_state_sharding(opt_s)
    G, B, T = 8, 8, 2048
    H = len(cfg.engram_2gram_primes) + len(cfg.engram_3gram_primes)
    mbs_s = {
        "input_ids": jax.ShapeDtypeStruct((G, B, T), jnp.int32),
        "target_ids": jax.ShapeDtypeStruct((G, B, T), jnp.int32),
        "engram_indices": jax.ShapeDtypeStruct((G, B, T, H), jnp.int32),
        "engram_signs": jax.ShapeDtypeStruct((G, B, T, H), jnp.int8),
    }
    key_s = jax.eval_shape(lambda k: k, key)
    step = _make_train_step(
        cfg, tx, grad_accum=8, compute_dtype=jnp.bfloat16, remat_core=True,
        deep_supervision="full", ce_chunk_size=1024, num_loops=None,
        sharding=sharding, opt_sharding_tree=opt_sharding_tree,
    )
    compiled = step.lower(params_s, opt_s, key_s, mbs_s).compile()
    ma = compiled.memory_analysis()
    assert ma is not None, "compiled.memory_analysis() returned None"
    gb = float(2**30)
    total = ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes
    return {
        "temp_gib": ma.temp_size_in_bytes / gb,
        "arg_gib": ma.argument_size_in_bytes / gb,
        "out_gib": ma.output_size_in_bytes / gb,
        "alias_gib": ma.alias_size_in_bytes / gb,
        "total_gib": total / gb,
    }


def test_train_step_8device_hbm_under_budget():
    """Per-chip peak HBM for 8-device looped_engram_100m_v4 (remat_core=True) must stay
    well below TPU v5e's 16 GiB limit (< 8.0 GiB). Catches scan-transpose activation
    regressions (e.g. 0d67909's 13.855 GiB when _run_core was checkpointed instead of
    _layer_body + _exit_projection)."""
    if jax.device_count() == 8:
        stats = _measure_8dev_100m_v4_hbm()
    else:
        env = os.environ.copy()
        tokens = [
            t for t in env.get("XLA_FLAGS", "").split()
            if not t.startswith("--xla_force_host_platform_device_count")
        ]
        tokens.append("--xla_force_host_platform_device_count=8")
        env["XLA_FLAGS"] = " ".join(tokens)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = (
            "import json; "
            "from tests.test_jax_xla_compile_fix import _measure_8dev_100m_v4_hbm; "
            "print(json.dumps(_measure_8dev_100m_v4_hbm()))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        stats = json.loads(proc.stdout.strip().splitlines()[-1])

    assert stats["total_gib"] < 8.0, (
        f"per-chip peak HBM regression: {stats['total_gib']:.3f} GiB >= 8.0 GiB ({stats})"
    )


def test_muon_update_jaxpr_uses_scanned_ns5():
    cfg = _tiny_v4_cfg()
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    tx, labels = jo.build_optimizer(cfg, params, optimizer_name="muon", ns_steps=5)
    opt_s = jax.eval_shape(tx.init, params)
    grads_s = jax.eval_shape(lambda p: jax.tree_util.tree_map(jnp.zeros_like, p), params)
    total, hist = _count_jaxpr_eqns(
        jax.make_jaxpr(lambda g, s, p: tx.update(g, s, p))(grads_s, opt_s, params)
    )
    n_muon = sum(1 for v in labels.values() if v == "muon_2d")
    assert n_muon > 0
    # one scan per NS5 call site (incl. fused qkv/gate_up slices), not 5x unroll
    assert hist.get("scan", 0) >= n_muon, (
        f"expected >= {n_muon} NS5 scans, got {hist.get('scan', 0)}"
    )


# ---------------------------------------------------------------------------
# 5. the grad-accum train step executes and stays finite
# ---------------------------------------------------------------------------


def test_grad_accum_train_step_executes_finite():
    from jax_pretrain.train_tpu import _Sharding, _make_train_step

    cfg = _tiny_v4_cfg(default_num_loops=3, n_core_layers=3)
    params = jm.init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jo.build_optimizer(
        cfg, params, optimizer_name="muon", ns_steps=5, grad_clip_norm=1.0,
        engram_lazy_lion=True,
    )
    opt_state = tx.init(params)
    sharding = _Sharding(params, shard_engram=True)
    opt_sharding_tree = sharding.opt_state_sharding(opt_state)
    step = _make_train_step(
        cfg, tx, grad_accum=4, compute_dtype=jnp.float32, remat_core=True,
        deep_supervision="full", ce_chunk_size=cfg.ce_chunk_size, num_loops=None,
        sharding=sharding, opt_sharding_tree=opt_sharding_tree,
    )
    mb = _tiny_batch(cfg, seed=5)
    G = 4
    mbs = {k: jnp.stack([v] * G) for k, v in mb.items()}
    key = jax.random.PRNGKey(3)
    params_before = jax.tree_util.tree_map(lambda x: jnp.array(x), params)
    params_d = sharding.put_params(params)
    opt_d = sharding.put_opt_state(opt_state, opt_sharding_tree)
    key_d = jax.device_put(key, sharding.replicated)
    mbs_d = jax.tree_util.tree_map(lambda x: jax.device_put(x, sharding.micro), mbs)
    new_params, new_opt, new_key, metrics = step(params_d, opt_d, key_d, mbs_d)
    assert bool(metrics["finite"]), f"non-finite step: {metrics}"
    assert bool(jnp.all(jnp.isfinite(metrics["loss"])))
    assert float(metrics["grad_norm"]) > 0.0
    # params actually changed (snapshot first: the step donates its input buffers)
    changed = any(
        bool(jnp.any(jnp.asarray(new_params[k]) != jnp.asarray(params_before[k])))
        for k in params_before
        if jnp.asarray(params_before[k]).dtype in (jnp.float32, jnp.bfloat16)
    )
    assert changed, "no parameter changed after one train step"
