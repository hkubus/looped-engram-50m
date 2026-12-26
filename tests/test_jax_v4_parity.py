"""Gate parity tests for the v4-Flagship JAX port (jax_pretrain/).

Covers the M1 v4 core port: Quad-RBF head, PowLU (m=3), OLT, DeltaLoop,
Conformal-G2 step conditioning, r_min_sup exit supervision, Engram v4
(EngramTableV4 dual split + multi-site EngramPLESite + post-SplitMix64 bit-62
Count-Sketch signs), and BF16 row-sparse Lazy Lion.

Pattern follows tests/test_jax_parity.py (gates 1-3): key/shape parity, CPU
hasher parity vs the real PyTorch EngramTableV4, forward/logits/loss/backward
parity vs build_model(cfg), optimizer partition parity, and Lazy Lion step
parity vs optim.py's MuonAdamW lazy_lion dispatch.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import jax
import jax.numpy as jnp
import torch

from config import ModelConfig, get_preset_config
from engram import EngramTableV4
from model import build_model, count_parameters as pt_count_parameters
from optim import build_optimizer as pt_build_optimizer

from jax_pretrain.engram_cpu import EngramCPUHasher
from jax_pretrain.losses import compute_multi_exit_loss
from jax_pretrain.model import (
    count_parameters,
    forward_logits,
    init_params,
)
from jax_pretrain.optim import (
    build_optimizer as jax_build_optimizer,
    partition_param_labels,
)

V4_VARIANTS = ["looped_engram_50m_v4", "looped_engram_100m_v4"]

_SMALL_PRIMES_2GRAM = (101, 103, 107, 109)
_SMALL_PRIMES_3GRAM = (211, 223, 227, 229)


# ---------------------------------------------------------------------------
# Config / batch helpers
# ---------------------------------------------------------------------------


def _small_v4_cfg(variant: str, vocab_size: int = 256, num_loops: int = 4) -> ModelConfig:
    """v4 preset architecture flags with small dims/primes so CI stays fast.

    Keeps every v4 flag (conformal_g2, powlu, olt, deltaloop, quad_rbf, engram
    v4, r_min_sup, loop_mup) but shrinks dim/layers/vocab/engram primes.
    ``eot_token_id`` is set INSIDE the vocab so EOT boundary masking is exercised.
    """
    cfg = get_preset_config(variant)
    data = cfg.to_dict()
    data.update(
        dict(
            vocab_size=vocab_size,
            d_emb=32,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=128,
            ce_chunk_size=16,
            use_fused_ops=False,
            engram_dropout=0.0,
            z_loss_weight=1e-4,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            default_num_loops=num_loops,
            max_loops=6,
            engram_2gram_primes=_SMALL_PRIMES_2GRAM,
            engram_3gram_primes=_SMALL_PRIMES_3GRAM,
            engram_core_layer_idx=1,
            eot_token_id=vocab_size - 1,
            engram_d_head=8,
            exit_weights=(0.0, 0.15, 0.30, 0.55)
            if num_loops == 4
            else tuple(1.0 for _ in range(num_loops)),
        )
    )
    nope = tuple(i for i in data["nope_layer_indices"] if i < data["n_core_layers"])
    data["nope_layer_indices"] = nope if nope else ((1,) if data["n_core_layers"] > 1 else ())
    return ModelConfig.from_dict(data)


def _copy_weights(pt_model, jax_params):
    sd = pt_model.state_dict()
    for k in jax_params:
        jax_params[k] = jnp.array(sd[k].detach().cpu().numpy(), dtype=jnp.float32)
    return jax_params


def _jax_engram_inputs(cfg, input_ids_np):
    if not cfg.use_engram:
        return None, None, None
    eb = EngramCPUHasher(cfg).hash_batch(input_ids_np)
    ei = jnp.array(eb.indices)
    es = jnp.array(eb.signs) if eb.signs is not None else None
    ec = jnp.array(eb.c0) if eb.c0 is not None else None
    return ei, es, ec


def _make_batch(cfg, seed, batch_size=2, seq_len=32):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    if cfg.eot_token_id is not None:
        x[0, 5 % seq_len] = cfg.eot_token_id
        if batch_size > 1:
            x[1, seq_len // 2] = cfg.eot_token_id
            x[1, seq_len - 1] = cfg.eot_token_id
    y = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    y[0, :3] = -100
    return x, y


# ---------------------------------------------------------------------------
# Gate 1a: key/shape/count parity for v4 variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", V4_VARIANTS)
def test_v4_key_shape_parity(variant):
    """Exact key + shape + param-count match vs PyTorch for v4 variants."""
    cfg = _small_v4_cfg(variant, vocab_size=1000)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_param_names = {n for n, _ in pt_model.named_parameters()}
    pt_sd = pt_model.state_dict()
    pt_keys = {k: list(pt_sd[k].shape) for k in pt_sd if k in pt_param_names}

    jax_params = init_params(cfg, jax.random.PRNGKey(42))
    jax_keys = {k: list(v.shape) for k, v in jax_params.items()}

    assert set(pt_keys) == set(jax_keys), (
        f"{variant}: key mismatch. "
        f"missing={set(pt_keys) - set(jax_keys)}, extra={set(jax_keys) - set(pt_keys)}"
    )
    for k in pt_keys:
        assert pt_keys[k] == jax_keys[k], (
            f"{variant}: shape mismatch {k}: {pt_keys[k]} vs {jax_keys[k]}"
        )
    assert pt_count_parameters(pt_model) == count_parameters(jax_params), (
        f"{variant}: param count mismatch"
    )
    # v4 structural invariants
    assert "prelude_gate.gate_proj.weight" not in jax_params  # deleted under conformal_g2
    assert "step_cond.attn_delta" in jax_params
    assert "emb_proj_quad.weight" in jax_params and "quad_c_det" in jax_params
    assert "engram_table.engram_uni.weight" in jax_params
    assert "engram_table.engram_hash.weight" in jax_params
    assert "engram_table.table.weight" not in jax_params  # v2 table absent
    assert "engram_pre_coda.out_proj.weight" in jax_params
    assert "core.0.post_attn_norm.weight" not in jax_params  # deleted under deltaloop
    assert "core.0.delta_gate_down.weight" in jax_params
    print(f"  [OK] {variant}: {len(pt_keys)} keys, shapes + counts match")


# ---------------------------------------------------------------------------
# Gate 1b: EngramCPUHasher v4 vs real PyTorch EngramTableV4
# ---------------------------------------------------------------------------


def _extract_v4_indices_signs_from_table(table, input_ids_np):
    """Probe the REAL EngramTableV4 forward with index-encoding weights.

    ``engram_hash.weight[i] = i + 1`` and ``engram_uni.weight[i] = i`` (fp32-exact
    for small tables), run the actual forward (dropout=0), and recover
    (indices, signs, raw_uni) from the output: hash slice values are
    ``sign * (idx + 1)`` and the raw unigram slice outputs the raw token id.
    """
    B, T = input_ids_np.shape
    d_uni = table.d_uni
    d_head = table.d_head
    n_heads = table.n_heads
    total_rows = table.total_hash_rows
    assert total_rows < (1 << 24), "fp32 index encoding needs total_hash_rows < 2^24"
    with torch.no_grad():
        enc = torch.arange(1, total_rows + 1, dtype=torch.float32).unsqueeze(1)
        table.engram_hash.weight.copy_(enc.expand(total_rows, d_head).contiguous())
        v = table.engram_uni.weight.shape[0]
        enc_u = torch.arange(0, v, dtype=torch.float32).unsqueeze(1)
        table.engram_uni.weight.copy_(enc_u.expand(v, d_uni).contiguous())
        table.eval()
        out = table(torch.from_numpy(input_ids_np)).numpy()  # (B, T, d_uni + H*d_head)
    raw_ref = np.rint(out[..., :d_uni][..., 0]).astype(np.int64)
    g = out[..., d_uni:].reshape(B, T, n_heads, d_head)[..., 0]  # sign * (idx + 1)
    idx_ref = (np.abs(g) - 1.0).round().astype(np.int64)
    sign_ref = np.sign(g).astype(np.int8)
    return idx_ref, sign_ref, raw_ref


def test_v4_engram_hasher_parity():
    """EngramCPUHasher (engram_version=4) vs PyTorch EngramTableV4: 0 mismatches
    on hash indices, post-SplitMix64 bit-62 signs, and raw unigram ids, across
    sequences containing eot_token_id (pos 0/mid/end, consecutive) and T=1..64."""
    vocab_size = 256
    eot_id = vocab_size - 1
    cfg = ModelConfig(
        variant="hasher_v4",
        vocab_size=vocab_size,
        eot_token_id=eot_id,
        use_engram=True,
        engram_version=4,
        engram_2gram_primes=_SMALL_PRIMES_2GRAM,
        engram_3gram_primes=_SMALL_PRIMES_3GRAM,
        engram_count_sketch=True,
        engram_d_head=8,
    )
    table = EngramTableV4(
        vocab_size=vocab_size,
        d_uni=8,
        d_head=8,
        primes_2gram=cfg.engram_2gram_primes,
        primes_3gram=cfg.engram_3gram_primes,
        dropout=0.0,
        canon_table=None,
        init_std=cfg.init_std,
        eot_token_id=eot_id,
        use_count_sketch=True,
        freq_mask_tau=8,
    )
    hasher = EngramCPUHasher(cfg)

    rng = np.random.default_rng(42)
    seqs = []
    for T in (1, 2, 3, 17, 64):
        x = rng.integers(0, vocab_size, size=(3, T), dtype=np.int64)
        x[0, 0] = eot_id
        if T >= 3:
            x[1, T // 2] = eot_id
            x[2, T - 1] = eot_id
        if T >= 5:
            x[1, 1] = eot_id  # consecutive EOTs
        seqs.append(x)

    for x in seqs:
        eb = hasher.hash_batch(x)
        idx_ref, sign_ref, raw_ref = _extract_v4_indices_signs_from_table(table, x)
        m_idx = int((idx_ref != eb.indices.astype(np.int64)).sum())
        assert m_idx == 0, f"v4: {m_idx} index mismatches (T={x.shape[1]})"
        m_sign = int((sign_ref != eb.signs.astype(np.int8)).sum())
        assert m_sign == 0, f"v4: {m_sign} sign mismatches (T={x.shape[1]})"
        # v4 gathers raw unigrams from input_ids directly; hasher emits no c0
        assert eb.c0 is None
        m_raw = int((raw_ref != x).sum())
        assert m_raw == 0, f"v4: raw unigram != input_ids ({m_raw} mismatches)"
    print(
        f"  [OK] EngramCPUHasher v4 vs PyTorch EngramTableV4: 0 mismatches on "
        f"indices/signs/raw over {len(seqs)} batches (EOT pos 0/mid/end + consecutive, T=1..64)"
    )


# ---------------------------------------------------------------------------
# Gate 1c: forward/logits/loss/backward parity for v4 variants
# ---------------------------------------------------------------------------


def _run_v4_forward_parity(variant, *, seq_len=32, batch_size=2, num_loops=None,
                           deep_supervision="full", check_grads=True):
    cfg = _small_v4_cfg(variant)
    R = num_loops if num_loops is not None else cfg.default_num_loops

    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)))

    input_ids_np, targets_np = _make_batch(cfg, seed=123, batch_size=batch_size, seq_len=seq_len)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)

    input_ids_pt = torch.from_numpy(input_ids_np)
    targets_pt = torch.from_numpy(targets_np)
    input_ids_jax = jnp.array(input_ids_np)
    targets_jax = jnp.array(targets_np)

    with torch.no_grad():
        pt_out = pt_model(
            input_ids_pt, targets=None, num_loops=R,
            return_logits=True, return_final_hidden=True,
            deep_supervision=deep_supervision,
        )
        pt_out_loss = pt_model(
            input_ids_pt, targets=targets_pt, num_loops=R,
            return_logits=False, deep_supervision=deep_supervision,
        )

    jax_logits, jax_final_h = forward_logits(
        jax_params, cfg, input_ids_jax,
        engram_indices=ei, engram_signs=es, engram_c0=ec,
        training=False, num_loops=R, compute_dtype=jnp.float32,
    )
    jax_loss, jax_aux = compute_multi_exit_loss(
        jax_params, cfg, input_ids_jax, targets_jax,
        engram_indices=ei, engram_signs=es, engram_c0=ec,
        training=False, num_loops=R, compute_dtype=jnp.float32,
        remat_core=False, deep_supervision=deep_supervision,
    )

    h_diff = float(np.max(np.abs(pt_out.final_hidden.numpy() - np.array(jax_final_h))))
    logits_diff = float(np.max(np.abs(pt_out.logits.numpy() - np.array(jax_logits))))
    loss_diff = abs(float(pt_out_loss.loss) - float(jax_loss))
    assert h_diff < 1e-4, f"{variant}: final_h diff {h_diff}"
    assert logits_diff < 1e-4, f"{variant}: logits diff {logits_diff}"
    assert loss_diff < 1e-5, f"{variant}: loss diff {loss_diff}"

    exit_diffs = []
    if pt_out_loss.exit_losses is not None:
        jax_el = np.array(jax_aux["exit_losses"])
        assert len(pt_out_loss.exit_losses) == len(jax_el), (
            f"{variant}: exit count {len(pt_out_loss.exit_losses)} vs {len(jax_el)}"
        )
        for i, pt_el in enumerate(pt_out_loss.exit_losses):
            d = abs(float(pt_el) - float(jax_el[i]))
            exit_diffs.append(d)
            assert d < 1e-5, f"{variant}: exit_loss[{i}] diff {d}"

    grad_report = ""
    if check_grads:
        def loss_fn(params):
            loss, _ = compute_multi_exit_loss(
                params, cfg, input_ids_jax, targets_jax,
                engram_indices=ei, engram_signs=es, engram_c0=ec,
                training=False, num_loops=R, compute_dtype=jnp.float32,
                remat_core=False, deep_supervision=deep_supervision,
            )
            return loss

        jax_grads = jax.grad(loss_fn)(jax_params)
        pt_param_names = {n for n, _ in pt_model.named_parameters()}
        assert set(jax_grads.keys()) == pt_param_names

        pt_model.zero_grad(set_to_none=False)
        pt_out_grad = pt_model(
            input_ids_pt, targets=targets_pt, num_loops=R,
            return_logits=False, deep_supervision=deep_supervision,
        )
        pt_out_grad.loss.backward()

        min_cos = 1.0
        n_zero = 0
        for n, p in pt_model.named_parameters():
            g_pt = p.grad
            g_jx = np.array(jax_grads[n])
            assert not bool(np.any(np.isnan(g_jx))), f"{variant}: NaN grad in {n}"
            pt_zero = g_pt is None or float(torch.max(torch.abs(g_pt))) == 0.0
            jx_zero = float(np.max(np.abs(g_jx))) == 0.0
            assert pt_zero == jx_zero, (
                f"{variant}: zero-grad mismatch on {n} (pt={pt_zero}, jax={jx_zero})"
            )
            if pt_zero:
                n_zero += 1
                continue
            a = g_pt.detach().numpy().astype(np.float64).ravel()
            b = g_jx.astype(np.float64).ravel()
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            min_cos = min(min_cos, cos)
            assert cos > 0.9999, f"{variant}: grad cosine {cos:.6f} <= 0.9999 on {n}"
        grad_report = f" min_grad_cos={min_cos:.6f} zero_grad_tensors={n_zero}"

    print(
        f"  [OK] {variant} (R={R}, ds={deep_supervision}): h={h_diff:.2e} "
        f"logits={logits_diff:.2e} loss={loss_diff:.2e} "
        f"max_exit={max(exit_diffs) if exit_diffs else 0.0:.2e}{grad_report}"
    )


@pytest.mark.parametrize("variant", V4_VARIANTS)
def test_v4_forward_loss_grad_parity(variant):
    """Full forward/logits/loss/backward parity for v4 variants (incl. Quad-RBF
    chunked CE, conformal_g2, deltaloop, OLT, powlu, engram v4 PL sites, r_min_sup)."""
    _run_v4_forward_parity(variant, check_grads=True)


def test_v4_deep_supervision_modes():
    """final_only mode and custom num_loops parity for v4."""
    _run_v4_forward_parity("looped_engram_50m_v4", deep_supervision="final_only", check_grads=False)
    _run_v4_forward_parity("looped_engram_50m_v4", num_loops=3, check_grads=False)
    _run_v4_forward_parity("looped_engram_50m_v4", num_loops=2, check_grads=False)


def test_v4_remat_jit_bf16():
    """remat_core + jit reproduces eager; bf16 grads finite (v4)."""
    cfg = _small_v4_cfg("looped_engram_50m_v4")
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)))
    input_ids_np, targets_np = _make_batch(cfg, seed=5)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)
    x_jx = jnp.array(input_ids_np)
    y_jx = jnp.array(targets_np)

    def loss_fn(params, remat):
        loss, _ = compute_multi_exit_loss(
            params, cfg, x_jx, y_jx,
            engram_indices=ei, engram_signs=es, engram_c0=ec,
            training=True, num_loops=4, compute_dtype=jnp.bfloat16,
            remat_core=remat, deep_supervision="full",
        )
        return loss

    eager = loss_fn(jax_params, False)
    remat = loss_fn(jax_params, True)
    jitted = jax.jit(lambda p: loss_fn(p, True))(jax_params)
    assert bool(jnp.isfinite(eager)) and bool(jnp.isfinite(remat)) and bool(jnp.isfinite(jitted))
    assert abs(float(eager) - float(remat)) < 1e-2  # bf16 compute noise
    assert abs(float(eager) - float(jitted)) < 1e-2

    grads = jax.grad(lambda p: loss_fn(p, True))(jax_params)
    for k, g in grads.items():
        assert bool(jnp.all(jnp.isfinite(g))), f"non-finite bf16 grad in {k}"
    print("  [OK] v4 remat+jit+bf16: finite loss and grads")


# ---------------------------------------------------------------------------
# Gate 2: optimizer partition + Lazy Lion step parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", V4_VARIANTS)
@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_v4_param_group_partition(variant, opt_name):
    """100% param-group membership match vs pytorch build_optimizer for v4."""
    cfg = _small_v4_cfg(variant)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params = init_params(cfg, jax.random.PRNGKey(42))

    pt_opt = pt_build_optimizer(pt_model, optimizer_name=opt_name, lr=6e-4, muon_lr=2e-3)
    pt_groups = {}
    for g in pt_opt.param_groups:
        for p in g["params"]:
            pt_groups[p] = g["name"]
    pt_label = {n: pt_groups[p] for n, p in pt_model.named_parameters()}

    jax_labels = partition_param_labels(jax_params, cfg, opt_name)
    mismatches = {
        k: (pt_label.get(k), jax_labels.get(k))
        for k in jax_labels
        if pt_label.get(k) != jax_labels.get(k)
    }
    assert not mismatches, f"{variant}/{opt_name}: group mismatches: {mismatches}"
    print(f"  [OK] {variant}/{opt_name}: partition parity on {len(jax_labels)} params")


def test_v4_lazy_lion_step_parity():
    """BF16 row-sparse Lazy Lion: 1-step param update matches pytorch MuonAdamW
    lazy_lion dispatch; untouched (zero-grad) rows stay bit-identical; optimizer
    state is a single BF16 momentum buffer."""
    cfg = _small_v4_cfg("looped_engram_50m_v4")
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(42)))

    rng = np.random.default_rng(7)
    grads_np = {}
    for k in jax_params:
        if k.startswith("engram_table."):
            g = rng.normal(size=jax_params[k].shape).astype(np.float32)
            g[::3] = 0.0  # row-sparse: every 3rd row untouched
            grads_np[k] = g
        else:
            grads_np[k] = np.zeros(jax_params[k].shape, dtype=np.float32)

    # --- pytorch step ---
    pt_before = {n: p.detach().clone() for n, p in pt_model.named_parameters()}
    for n, p in pt_model.named_parameters():
        p.grad = torch.from_numpy(grads_np[n].copy())
    pt_opt = pt_build_optimizer(
        pt_model, optimizer_name="muon", lr=6e-4, muon_lr=2e-3,
        engram_lr_mult=5.0, engram_weight_decay=0.0,
        betas=(0.9, 0.99), engram_lazy_lion=True,
    )
    pt_opt.step()

    # --- jax step ---
    tx, _labels = jax_build_optimizer(
        cfg, jax_params, optimizer_name="muon", lr=6e-4, muon_lr=2e-3,
        engram_lr_mult=5.0, engram_weight_decay=0.0,
        betas=(0.9, 0.99), engram_lazy_lion=True,
    )
    opt_state = tx.init(jax_params)
    grads = {k: jnp.array(v) for k, v in grads_np.items()}
    updates, new_state = tx.update(grads, opt_state, jax_params)
    jax_after = {k: np.array(jax_params[k] + updates[k]) for k in jax_params}

    max_diff = 0.0
    worst = None
    for n, p in pt_model.named_parameters():
        d = float(np.max(np.abs(p.detach().numpy() - jax_after[n])))
        if d > max_diff:
            max_diff = d
            worst = n
    assert max_diff < 1e-5, f"lazy lion step diff {max_diff} on {worst}"

    # BF16 single-momentum state
    engram_state = new_state.groups["engram_tables"]
    assert engram_state.exp_avg["engram_table.engram_uni.weight"].dtype == jnp.bfloat16

    # untouched rows bit-identical on both sides
    key = "engram_table.engram_uni.weight"
    w_before = pt_before[key].numpy()
    w_pt = pt_model.state_dict()[key].numpy()
    assert np.array_equal(w_pt[::3], w_before[::3]), "pt touched zero-grad rows"
    assert np.array_equal(jax_after[key][::3], w_before[::3]), "jax touched zero-grad rows"
    print(f"  [OK] lazy lion 1-step max diff {max_diff:.2e} (worst={worst}), bf16 state, rows bit-identical")


# ---------------------------------------------------------------------------
# Gate 3: pytorch .pt round-trip for v4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", V4_VARIANTS)
def test_v4_pytorch_pt_roundtrip(tmp_path, variant):
    """Export jax v4 params -> .pt -> load_state_dict(strict=True) -> identical logits."""
    from jax_pretrain.checkpoint import export_pytorch_checkpoint

    cfg = _small_v4_cfg(variant)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)))

    input_ids_np, _ = _make_batch(cfg, seed=99)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)
    x_jx = jnp.array(input_ids_np)

    jax_logits, _ = forward_logits(
        jax_params, cfg, x_jx,
        engram_indices=ei, engram_signs=es, engram_c0=ec,
        training=False, num_loops=4, compute_dtype=jnp.float32,
    )

    out = tmp_path / f"{variant}.pt"
    export_pytorch_checkpoint(
        out, jax_params, cfg, step=0, tokens_seen=0,
    )

    ckpt = torch.load(out, map_location="cpu", weights_only=False)
    fresh = build_model(cfg, load_canon_from_tokenizer=False)
    fresh.load_state_dict(ckpt["model_state_dict"], strict=True)
    fresh.eval()

    with torch.no_grad():
        pt_logits = fresh(
            torch.from_numpy(input_ids_np), targets=None, num_loops=4,
            return_logits=True,
        ).logits
    diff = float(np.max(np.abs(pt_logits.numpy() - np.array(jax_logits))))
    assert diff < 1e-4, f"{variant}: round-trip logits diff {diff}"
    print(f"  [OK] {variant}: .pt round-trip strict=True, logits diff {diff:.2e}")
