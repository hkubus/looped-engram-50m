"""CPU parity tests: JAX ``jax_pretrain`` vs PyTorch ``model.py`` / ``engram.py`` /
``optim.py`` / ``train.py`` / ``eval_mc.py``.

Covers ALL mandatory verification gates from ``docs/JAX_TPU_PORT_HANDOFF.md`` §7
(Gates 1–3) plus the data & checkpoint infrastructure round-trips:

- Gate 1 — CPU numerical parity: EngramCPUHasher vs PyTorch EngramTable/EngramTableV2
  (0 mismatches on indices / Count-Sketch signs / 1-gram c0, incl. EOT sequences),
  forward hidden states & logits (max_abs_diff < 1e-4), multi-exit CE + z-loss
  (abs_diff < 1e-5), backward grads (cosine > 0.9999 on every non-zero param tensor,
  exact zero-grad match), one full-shape ``looped_engram_100m_v2b`` forward pass.
- Gate 2 — optimizer parity: exact param-group partitioning vs ``optim.build_optimizer``,
  5 real forward+backward+step iterations of JAX MuonAdamW vs PyTorch MuonAdamW
  (max param diff < 1e-3), constant LR and WSD schedule.
- Gate 3 — PyTorch .pt round-trip: ``checkpoint.export_pytorch_checkpoint`` (fused AND
  unfused) -> ``build_model(cfg).load_state_dict(..., strict=True)`` -> identical logits
  (< 1e-4), plus an ``eval_mc.py`` dry-run through its own checkpoint loader and
  scoring functions with an offline mock tokenizer.
- Data & checkpoint infra: .bin.zst streaming decompression, weighted multi-domain
  interleaving, exact ``state_dict``/``load_state_dict`` batch reproducibility,
  ``PrefetchingDataLoader`` + ``EngramCPUHasher``, and full JAX checkpoint
  (dir + tar) round-trips restoring params, Optax state, RNG key, and data state.

Run with: ``.venv/bin/pytest -v tests/test_jax_parity.py`` (target: < 60 s total).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import optax
import torch
import torch.nn.functional as F

from config import ModelConfig, get_preset_config
from engram import EngramTable
from model import EngramTableV2, build_model, count_parameters as pt_count_parameters
from optim import build_optimizer as pt_build_optimizer
from train import wsd_lr_multiplier as pt_wsd_lr_multiplier

from jax_pretrain.checkpoint import (
    export_pytorch_checkpoint,
    load_jax_checkpoint,
    save_jax_checkpoint,
    torch_state_dict_to_jax_params,
)
from jax_pretrain.data import PrefetchingDataLoader, StreamingShardStream
from jax_pretrain.engram_cpu import EngramCPUHasher, make_identity_canon_table
from jax_pretrain.losses import compute_multi_exit_loss
from jax_pretrain.model import (
    count_parameters,
    forward_logits,
    init_params,
)
from jax_pretrain.optim import (
    build_optimizer as jax_build_optimizer,
    make_lr_schedule,
    partition_param_labels,
)

VARIANTS = [
    "plain_50m",
    "looped_50m",
    "looped_engram_50m",
    "looped_engram_50m_v15",
    "looped_engram_100m_v2b",
    "looped_engram_100m_v2c",
]

# Required by the handoff for full parity checks (small dims for fast CI).
GATE1_VARIANTS = ["looped_engram_50m", "looped_engram_100m_v2b"]

_SMALL_PRIMES_2GRAM = (101, 103, 107, 109)
_SMALL_PRIMES_3GRAM = (211, 223, 227, 229)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _small_cfg(variant: str, vocab_size: int = 256, num_loops: int = 2) -> ModelConfig:
    """Preset architecture flags with small dims/primes so CI stays fast.

    Keeps every architecture flag of the preset (looped topology, v1.5/v2 upgrades,
    Engram heads) but shrinks dim/layers/vocab/engram primes. ``eot_token_id`` is set
    INSIDE the vocab so EOT boundary masking is genuinely exercised.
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
            ce_chunk_size=16,  # multi-chunk scan/CE path
            use_fused_ops=False,
            engram_dropout=0.0,
            z_loss_weight=1e-4,  # exercise z-loss on every variant
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            n_layers=3,
            default_num_loops=num_loops,
            max_loops=4,
            exit_weights=tuple(0.4 if i == 0 else 0.6 for i in range(num_loops))
            if num_loops == 2
            else tuple(1.0 for _ in range(num_loops)),
        )
    )
    if data["use_engram"]:
        data.update(
            dict(
                engram_2gram_primes=_SMALL_PRIMES_2GRAM,
                engram_3gram_primes=_SMALL_PRIMES_3GRAM,
                engram_core_layer_idx=1,
                eot_token_id=vocab_size - 1,
            )
        )
        nope = tuple(i for i in data["nope_layer_indices"] if i < data["n_core_layers"])
        data["nope_layer_indices"] = nope if nope else ((1,) if data["n_core_layers"] > 1 else ())
    return ModelConfig.from_dict(data)


def _full_shape_v2b_cfg(vocab_size: int = 512) -> ModelConfig:
    """Realistic ``looped_engram_100m_v2b`` backbone dims (dim=768, 12Q/4KV, d_ff=1792,
    d_emb=128, 2+8+2, R=4) with small vocab/engram primes so one forward pass is cheap."""
    cfg = get_preset_config("looped_engram_100m_v2b")
    data = cfg.to_dict()
    data.update(
        dict(
            vocab_size=vocab_size,
            max_seq_len=64,
            ce_chunk_size=64,
            use_fused_ops=False,
            engram_dropout=0.0,
            engram_2gram_primes=(1009, 1013, 1019, 1021),
            engram_3gram_primes=(2003, 2011, 2017, 2027),
            eot_token_id=vocab_size - 1,
        )
    )
    return ModelConfig.from_dict(data)


def _copy_weights(pt_model, jax_params, cfg=None):
    """Copy PyTorch weights into JAX params, handling fused/unfused v4 keys.

    When ``cfg`` is given, uses ``torch_state_dict_to_jax_params`` which splits
    PyTorch fused ``qkv_gate_proj.weight`` -> ``qkv_proj.weight`` + ``gate_proj.weight``,
    ``attn_gate_bias`` -> ``gate_proj.bias``, and ``emb_proj_out_quad.weight`` ->
    ``emb_proj_out.weight`` + ``emb_proj_quad.weight`` (JAX keeps these unfused).
    """
    if cfg is not None:
        converted, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)
        for k in jax_params:
            if k not in converted:
                raise KeyError(f"{k} not found in converted PyTorch state_dict")
            jax_params[k] = jnp.array(np.array(converted[k]), dtype=jnp.float32)
        return jax_params
    sd = pt_model.state_dict()
    for k in jax_params:
        jax_params[k] = jnp.array(sd[k].detach().cpu().numpy(), dtype=jnp.float32)
    return jax_params


def _jax_engram_inputs(cfg, input_ids_np):
    """Precompute Engram inputs for the JAX model via the production CPU hasher."""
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
# Gate 1a: key/shape/count parity for all variants (small dims)
# ---------------------------------------------------------------------------


def test_gate1_key_shape_parity():
    """Gate 1a: key + shape + param-count parity for all 6 variants.

    PyTorch fuses `qkv_proj`+`gate_proj` -> `qkv_gate_proj.weight` (with
    `attn_gate_bias` separate) when `use_gated_attn=True`, and `emb_proj_out`+
    `emb_proj_quad` -> `emb_proj_out_quad.weight` when `use_quad_rbf_head=True`.
    JAX keeps them unfused. This test maps JAX keys to their PyTorch fused
    equivalents and verifies shapes + total param count.
    """
    for variant in VARIANTS:
        cfg = _small_cfg(variant, vocab_size=1000)
        pt_model = build_model(cfg, load_canon_from_tokenizer=False)
        pt_param_names = {n for n, _ in pt_model.named_parameters()}
        pt_sd = pt_model.state_dict()
        pt_keys = {k: list(pt_sd[k].shape) for k in pt_sd if k in pt_param_names}

        jax_params = init_params(cfg, jax.random.PRNGKey(42))
        jax_keys = {k: list(v.shape) for k, v in jax_params.items()}

        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        d_emb = cfg.d_emb
        covered_pt = set()
        for jk, jshape in jax_keys.items():
            if jk.endswith(".attn.qkv_proj.weight"):
                prefix = jk[: -len("qkv_proj.weight")]
                fused = prefix + "qkv_gate_proj.weight"
                if fused in pt_keys:
                    assert jshape == [q_dim + 2 * kv_dim, pt_keys[fused][1]], (
                        f"{variant}: {jk} shape {jshape} vs fused {pt_keys[fused]}"
                    )
                    covered_pt.add(fused)
                    continue
                # Non-gated: qkv_proj exists directly on PT side.
                assert jk in pt_keys and pt_keys[jk] == jshape, f"{variant}: {jk} mismatch"
                covered_pt.add(jk)
            elif jk.endswith(".attn.gate_proj.weight"):
                prefix = jk[: -len("gate_proj.weight")]
                fused = prefix + "qkv_gate_proj.weight"
                if fused in pt_keys:
                    assert jshape == [cfg.n_heads, pt_keys[fused][1]], (
                        f"{variant}: {jk} shape {jshape} vs fused {pt_keys[fused]}"
                    )
                    covered_pt.add(fused)
                    continue
                assert jk in pt_keys and pt_keys[jk] == jshape, f"{variant}: {jk} mismatch"
                covered_pt.add(jk)
            elif jk.endswith(".attn.gate_proj.bias"):
                prefix = jk[: -len("gate_proj.bias")]
                pt_name = prefix + "attn_gate_bias"
                if pt_name in pt_keys:
                    assert jshape == pt_keys[pt_name], f"{variant}: {jk} shape mismatch"
                    covered_pt.add(pt_name)
                    continue
                assert jk in pt_keys and pt_keys[jk] == jshape, f"{variant}: {jk} mismatch"
                covered_pt.add(jk)
            elif jk == "emb_proj_out.weight":
                if "emb_proj_out_quad.weight" in pt_keys:
                    assert jshape == [d_emb, pt_keys["emb_proj_out_quad.weight"][1]]
                    covered_pt.add("emb_proj_out_quad.weight")
                    continue
                assert jk in pt_keys and pt_keys[jk] == jshape, f"{variant}: {jk} mismatch"
                covered_pt.add(jk)
            elif jk == "emb_proj_quad.weight":
                if "emb_proj_out_quad.weight" in pt_keys:
                    assert jshape == [d_emb, pt_keys["emb_proj_out_quad.weight"][1]]
                    covered_pt.add("emb_proj_out_quad.weight")
                    continue
                assert jk in pt_keys and pt_keys[jk] == jshape, f"{variant}: {jk} mismatch"
                covered_pt.add(jk)
            else:
                assert jk in pt_keys, f"{variant}: {jk} missing on PT side"
                assert pt_keys[jk] == jshape, (
                    f"{variant}: shape mismatch {jk}: {pt_keys[jk]} vs {jshape}"
                )
                covered_pt.add(jk)

        assert covered_pt == set(pt_keys), (
            f"{variant}: PT keys not covered by JAX: {set(pt_keys) - covered_pt}, "
            f"JAX keys not mapped: {set(jax_keys) - covered_pt}"
        )
        assert pt_count_parameters(pt_model) == count_parameters(jax_params), (
            f"{variant}: param count mismatch"
        )
        print(f"  [OK] {variant}: {len(jax_keys)} JAX keys map to {len(pt_keys)} PT keys, shapes + counts match")


# ---------------------------------------------------------------------------
# Gate 1b: EngramCPUHasher vs real PyTorch EngramTable / EngramTableV2
# ---------------------------------------------------------------------------


def _build_pt_table(cfg: ModelConfig, force_v1: bool = False):
    """Construct the PyTorch Engram table exactly like ``LoopedTransformer.__init__``."""
    use_v2 = (not force_v1) and bool(cfg.engram_1gram or cfg.engram_splitmix64)
    common = dict(
        vocab_size=cfg.vocab_size,
        d_head=cfg.engram_d_head,
        primes_2gram=cfg.engram_2gram_primes,
        primes_3gram=cfg.engram_3gram_primes,
        dropout=0.0,
        canon_table=None,  # identity canon table, same as the hasher default
        init_std=cfg.init_std,
        eot_token_id=cfg.eot_token_id,
        use_count_sketch=bool(cfg.engram_count_sketch),
    )
    if use_v2:
        return EngramTableV2(
            **common,
            engram_1gram=bool(cfg.engram_1gram),
            engram_splitmix64=bool(cfg.engram_splitmix64),
        )
    return EngramTable(**common)


def _extract_indices_signs_c0_from_table(table, input_ids_np):
    """Probe the REAL PyTorch table forward with index-encoding weights.

    Sets ``table.weight[i] = i + 1`` (fp32-exact for small tables) and
    ``table_1gram.weight[i] = i``, runs the actual ``EngramTable.forward`` /
    ``EngramTableV2.forward`` (dropout=0), and recovers (indices, signs, c0) from
    the output: gathered values are ``sign * (idx + 1)`` and the 1-gram head
    outputs ``c0`` directly. This tests the hasher against the true PyTorch
    code path end-to-end, not a re-implementation.
    """
    B, T = input_ids_np.shape
    d = table.d_head
    n_heads = table.n_heads
    total_rows = table.total_rows
    assert total_rows < (1 << 24), "fp32 index encoding needs total_rows < 2^24"
    one_gram = getattr(table, "table_1gram", None) is not None
    with torch.no_grad():
        enc = torch.arange(1, total_rows + 1, dtype=torch.float32).unsqueeze(1)
        table.table.weight.copy_(enc.expand(total_rows, d).contiguous())
        if one_gram:
            v1 = table.table_1gram.weight.shape[0]
            enc1 = torch.arange(0, v1, dtype=torch.float32).unsqueeze(1)
            table.table_1gram.weight.copy_(enc1.expand(v1, d).contiguous())
        table.eval()
        out = table(torch.from_numpy(input_ids_np)).numpy()  # (B, T, engram_dim)
    if one_gram:
        c0_ref = np.rint(out[..., :d][..., 0]).astype(np.int64)
        g = out[..., d:]
    else:
        c0_ref = None
        g = out
    g = g.reshape(B, T, n_heads, d)[..., 0]  # (B, T, H) = sign * (idx + 1)
    idx_ref = (np.abs(g) - 1.0).round().astype(np.int64)
    sign_ref = np.sign(g).astype(np.int8)
    return idx_ref, sign_ref, c0_ref


@pytest.mark.parametrize("table_kind", ["v1", "v2"])
def test_gate1_engram_hasher_parity(table_kind):
    """Gate 1b: EngramCPUHasher vs PyTorch EngramTable (v1) / EngramTableV2 (v2).

    Sequences contain ``eot_token_id`` at position 0 / middle / end (incl. consecutive
    EOTs) and edge lengths T=1,2,3. Requirement: 0 mismatches on hash indices,
    Count-Sketch signs, and 1-gram canonical IDs ``c0``.
    """
    vocab_size = 256
    eot_id = vocab_size - 1
    primes2 = _SMALL_PRIMES_2GRAM
    primes3 = _SMALL_PRIMES_3GRAM
    if table_kind == "v1":
        cfg = ModelConfig(
            variant="hasher_v1",
            vocab_size=vocab_size,
            eot_token_id=eot_id,
            use_engram=True,
            engram_2gram_primes=primes2,
            engram_3gram_primes=primes3,
            engram_count_sketch=True,
            engram_splitmix64=False,
            engram_1gram=False,
        )
        table = _build_pt_table(cfg, force_v1=True)
    else:
        cfg = ModelConfig(
            variant="hasher_v2",
            vocab_size=vocab_size,
            eot_token_id=eot_id,
            use_engram=True,
            engram_2gram_primes=primes2,
            engram_3gram_primes=primes3,
            engram_count_sketch=True,
            engram_splitmix64=True,
            engram_1gram=True,
        )
        table = _build_pt_table(cfg)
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
        idx_ref, sign_ref, c0_ref = _extract_indices_signs_c0_from_table(table, x)
        m_idx = int((idx_ref != eb.indices.astype(np.int64)).sum())
        assert m_idx == 0, f"{table_kind}: {m_idx} index mismatches (T={x.shape[1]})"
        if eb.signs is not None:
            m_sign = int((sign_ref != eb.signs.astype(np.int8)).sum())
        else:
            m_sign = int((sign_ref != 1).sum())
        assert m_sign == 0, f"{table_kind}: {m_sign} sign mismatches (T={x.shape[1]})"
        if eb.c0 is not None:
            assert c0_ref is not None
            m_c0 = int((c0_ref != eb.c0.astype(np.int64)).sum())
            assert m_c0 == 0, f"{table_kind}: {m_c0} c0 mismatches (T={x.shape[1]})"
    cls = "EngramTableV2" if table_kind == "v2" else "EngramTable"
    print(
        f"  [OK] EngramCPUHasher vs PyTorch {cls}: 0 mismatches on indices/signs/c0 "
        f"over {len(seqs)} batches (EOT at pos 0/mid/end + consecutive, T=1..64)"
    )


# ---------------------------------------------------------------------------
# Gate 1c: forward hidden/logits + multi-exit CE/z-loss + backward grad parity
# ---------------------------------------------------------------------------


def _run_forward_parity(
    variant,
    *,
    seq_len=32,
    batch_size=2,
    num_loops=None,
    deep_supervision="full",
    check_grads=True,
):
    cfg = _small_cfg(variant)
    R = num_loops if num_loops is not None else cfg.default_num_loops

    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)), cfg)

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

        pt_model.zero_grad(set_to_none=False)
        pt_out_grad = pt_model(
            input_ids_pt, targets=targets_pt, num_loops=R,
            return_logits=False, deep_supervision=deep_supervision,
        )
        pt_out_grad.loss.backward()

        # Build PT-grad lookup keyed by JAX name, splitting fused PT grads
        # (qkv_gate_proj -> qkv_proj + gate_proj, emb_proj_out_quad ->
        # emb_proj_out + emb_proj_quad) and renaming attn_gate_bias -> gate_proj.bias.
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        d_emb = cfg.d_emb
        pt_grad_by_jax_name: dict[str, np.ndarray | None] = {}
        for n, p in pt_model.named_parameters():
            g = p.grad
            g_np = None if g is None else g.detach().numpy().astype(np.float64)
            if n.endswith(".attn.qkv_gate_proj.weight"):
                prefix = n[: -len("qkv_gate_proj.weight")]
                qkv_rows = q_dim + 2 * kv_dim
                if g_np is not None:
                    pt_grad_by_jax_name[prefix + "qkv_proj.weight"] = g_np[:qkv_rows]
                    pt_grad_by_jax_name[prefix + "gate_proj.weight"] = g_np[qkv_rows:]
                else:
                    pt_grad_by_jax_name[prefix + "qkv_proj.weight"] = None
                    pt_grad_by_jax_name[prefix + "gate_proj.weight"] = None
            elif n.endswith(".attn.attn_gate_bias"):
                prefix = n[: -len("attn_gate_bias")]
                pt_grad_by_jax_name[prefix + "gate_proj.bias"] = g_np
            elif n == "emb_proj_out_quad.weight":
                if g_np is not None:
                    pt_grad_by_jax_name["emb_proj_out.weight"] = g_np[:d_emb]
                    pt_grad_by_jax_name["emb_proj_quad.weight"] = g_np[d_emb:]
                else:
                    pt_grad_by_jax_name["emb_proj_out.weight"] = None
                    pt_grad_by_jax_name["emb_proj_quad.weight"] = None
            else:
                pt_grad_by_jax_name[n] = g_np

        assert set(jax_grads.keys()) == set(pt_grad_by_jax_name), (
            f"{variant}: grad key mismatch: "
            f"only_jax={set(jax_grads.keys()) - set(pt_grad_by_jax_name)}, "
            f"only_pt={set(pt_grad_by_jax_name) - set(jax_grads.keys())}"
        )

        min_cos = 1.0
        n_zero = 0
        for n in jax_grads:
            g_pt = pt_grad_by_jax_name[n]
            g_jx = np.array(jax_grads[n]).astype(np.float64)
            assert not bool(np.any(np.isnan(g_jx))), f"{variant}: NaN grad in {n}"
            pt_zero = g_pt is None or float(np.max(np.abs(g_pt))) == 0.0
            jx_zero = float(np.max(np.abs(g_jx))) == 0.0
            assert pt_zero == jx_zero, (
                f"{variant}: zero-grad mismatch on {n} (pt={pt_zero}, jax={jx_zero})"
            )
            if pt_zero:
                n_zero += 1
                continue
            a = g_pt.ravel()
            b = g_jx.ravel()
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            min_cos = min(min_cos, cos)
            assert cos > 0.9999, f"{variant}: grad cosine {cos:.6f} <= 0.9999 on {n}"
        grad_report = f" min_grad_cos={min_cos:.6f} zero_grad_tensors={n_zero}"

    print(
        f"  [OK] {variant} (R={R}, ds={deep_supervision}): h={h_diff:.2e} "
        f"logits={logits_diff:.2e} loss={loss_diff:.2e} "
        f"max_exit={max(exit_diffs) if exit_diffs else 0.0:.2e}{grad_report}"
    )


@pytest.mark.parametrize("variant", GATE1_VARIANTS)
def test_gate1_forward_loss_grad_parity(variant):
    """Gate 1c: full forward/loss/backward parity for the two required variants."""
    _run_forward_parity(variant, check_grads=True)


def test_gate1_forward_parity_other_variants():
    """Gate 1c (breadth): forward + loss parity for the remaining 4 variants."""
    for variant in VARIANTS:
        if variant in GATE1_VARIANTS:
            continue
        _run_forward_parity(variant, check_grads=False)


def test_gate1_deep_supervision_modes():
    """Gate 1c (modes): final_only and custom num_loops parity."""
    _run_forward_parity("looped_engram_100m_v2b", deep_supervision="final_only", check_grads=False)
    _run_forward_parity("looped_engram_100m_v2b", num_loops=3, check_grads=False)
    _run_forward_parity("looped_engram_50m", num_loops=1, check_grads=False)


def test_gate1_full_shape_v2b_forward():
    """Gate 1c (full shape): ONE full-shape looped_engram_100m_v2b forward pass.

    Realistic backbone dims (dim=768, 12Q/4KV, d_ff=1792, d_emb=128, 2 prelude +
    8 core + 2 coda, R=4) with B=1, T=4 and small vocab/engram primes.
    """
    cfg = _full_shape_v2b_cfg()
    assert (cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.d_emb) == (768, 12, 4, 1792, 128)
    assert (cfg.n_prelude_layers, cfg.n_core_layers, cfg.n_coda_layers) == (2, 8, 2)

    t0 = time.perf_counter()
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)), cfg)

    input_ids_np, _ = _make_batch(cfg, seed=2024, batch_size=1, seq_len=4)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)

    with torch.no_grad():
        pt_out = pt_model(
            torch.from_numpy(input_ids_np), targets=None,
            num_loops=cfg.default_num_loops,
            return_logits=True, return_final_hidden=True,
        )
    jax_logits, jax_final_h = forward_logits(
        jax_params, cfg, jnp.array(input_ids_np),
        engram_indices=ei, engram_signs=es, engram_c0=ec,
        training=False, num_loops=cfg.default_num_loops, compute_dtype=jnp.float32,
    )
    h_diff = float(np.max(np.abs(pt_out.final_hidden.numpy() - np.array(jax_final_h))))
    logits_diff = float(np.max(np.abs(pt_out.logits.numpy() - np.array(jax_logits))))
    assert h_diff < 1e-4, f"full-shape v2b: final_h diff {h_diff}"
    assert logits_diff < 1e-4, f"full-shape v2b: logits diff {logits_diff}"
    dt = time.perf_counter() - t0
    print(
        f"  [OK] full-shape v2b (dim=768 12Q/4KV d_ff=1792 d_emb=128 2+8+2 "
        f"R={cfg.default_num_loops} B=1 T=4): h={h_diff:.2e} logits={logits_diff:.2e} ({dt:.1f}s)"
    )


def test_gate1_remat_jit_bf16():
    """Gate 1d: remat_core=True + jax.jit reproduces eager results; bf16 grads finite."""
    cfg = _small_cfg("looped_engram_100m_v2b")
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.eval()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)), cfg)

    input_ids_np, targets_np = _make_batch(cfg, seed=42, batch_size=2, seq_len=64)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)
    input_ids = jnp.array(input_ids_np)
    targets = jnp.array(targets_np)

    def loss_kwargs(remat, dtype, training):
        return dict(
            engram_indices=ei, engram_signs=es, engram_c0=ec,
            training=training, compute_dtype=dtype,
            remat_core=remat, deep_supervision="full",
        )

    @jax.jit
    def jit_loss(params, ids, tgts):
        loss, _ = compute_multi_exit_loss(
            params, cfg, ids, tgts, **loss_kwargs(True, jnp.float32, True)
        )
        return loss

    loss_remat = float(jit_loss(jax_params, input_ids, targets))
    loss_plain, _ = compute_multi_exit_loss(
        jax_params, cfg, input_ids, targets, **loss_kwargs(False, jnp.float32, False)
    )
    assert abs(loss_remat - float(loss_plain)) < 1e-5, "remat/jit changes the loss"

    @jax.jit
    def jit_grad(params, ids, tgts):
        def lf(p):
            loss, _ = compute_multi_exit_loss(
                p, cfg, ids, tgts, **loss_kwargs(True, jnp.float32, True)
            )
            return loss
        return jax.grad(lf)(params)

    grads = jit_grad(jax_params, input_ids, targets)
    grads_plain = jax.grad(
        lambda p: compute_multi_exit_loss(
            p, cfg, input_ids, targets, **loss_kwargs(False, jnp.float32, False)
        )[0]
    )(jax_params)
    for k, g in grads.items():
        assert not bool(jnp.any(jnp.isnan(g))), f"NaN grad in {k} (jit+remat)"
        diff = float(jnp.max(jnp.abs(g - grads_plain[k])))
        assert diff < 1e-4, f"remat grad mismatch on {k}: {diff}"

    g_bf16 = jax.grad(
        lambda p: compute_multi_exit_loss(
            p, cfg, input_ids, targets, **loss_kwargs(True, jnp.bfloat16, True)
        )[0]
    )(jax_params)
    for k, g in g_bf16.items():
        assert not bool(jnp.any(jnp.isnan(g))), f"bf16 NaN grad in {k}"
        assert not bool(jnp.any(jnp.isinf(g))), f"bf16 Inf grad in {k}"
    print(f"  [OK] remat+jit: loss={loss_remat:.6f} (eager {float(loss_plain):.6f}), grads clean (fp32 + bf16)")


# ---------------------------------------------------------------------------
# Gate 2a: param group partitioning vs PyTorch optim.build_optimizer
# ---------------------------------------------------------------------------


def _pt_group_labels(model, opt):
    id2name = {id(p): n for n, p in model.named_parameters()}
    labels = {}
    for g in opt.param_groups:
        for p in g["params"]:
            labels[id2name[id(p)]] = g["name"]
    return labels


@pytest.mark.parametrize("variant", GATE1_VARIANTS)
@pytest.mark.parametrize("opt_name", ["muon", "adamw"])
def test_gate2_param_group_partition(variant, opt_name):
    """Gate 2a: param-group membership parity with PyTorch build_optimizer.

    Accounts for the intentional structural difference (P1-4): when
    `use_gated_attn=True`, PyTorch fuses `qkv_gate_proj.weight` (Muon) +
    `attn_gate_bias` (AdamW no-decay) while JAX keeps `qkv_proj.weight` (Muon) +
    `gate_proj.weight`/`gate_proj.bias` (AdamW no-decay) unfused. Routing is
    equivalent modulo this fusion.
    """
    cfg = _small_cfg(variant)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_opt = pt_build_optimizer(pt_model, optimizer_name=opt_name)
    pt_labels = _pt_group_labels(pt_model, pt_opt)

    jax_params = init_params(cfg, jax.random.PRNGKey(0))
    jax_labels = partition_param_labels(jax_params, cfg, opt_name)

    muon_mode = opt_name == "muon"
    decay_label = "adamw_decay" if muon_mode else "backbone_decay"
    no_decay_label = "adamw_no_decay" if muon_mode else "backbone_no_decay"
    muon_label = "muon_2d"

    mismatches = {}
    for k, jl in jax_labels.items():
        if k.endswith(".attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            fused = prefix + "qkv_gate_proj.weight"
            if fused in pt_labels:
                pt_expected = pt_labels[fused]
                expected = muon_label if (muon_mode and pt_expected == "muon_2d") else decay_label
            else:
                expected = pt_labels.get(k)
        elif k.endswith(".attn.gate_proj.weight") or k.endswith(".attn.gate_proj.bias"):
            prefix = k.rsplit("gate_proj.", 1)[0]
            fused = prefix + "qkv_gate_proj.weight"
            if fused in pt_labels:
                # Gated attn: gate rows/bias are AdamW no-decay on both sides.
                expected = no_decay_label
            else:
                expected = pt_labels.get(k)
        elif k in ("emb_proj_out.weight", "emb_proj_quad.weight"):
            if "emb_proj_out_quad.weight" in pt_labels:
                expected = decay_label
            else:
                expected = pt_labels.get(k)
        else:
            expected = pt_labels.get(k)
        if expected is None or jl != expected:
            mismatches[k] = (expected, jl)
    assert not mismatches, f"{variant}/{opt_name}: group mismatches: {mismatches}"
    counts = {}
    for v in jax_labels.values():
        counts[v] = counts.get(v, 0) + 1
    print(f"  [OK] {variant}/{opt_name}: 100% group match {counts}")


# ---------------------------------------------------------------------------
# Gate 2b/c: 5-step MuonAdamW parity (constant LR and WSD schedule)
# ---------------------------------------------------------------------------

_OPT_HP = dict(
    lr=3e-4,
    muon_lr=1e-3,
    weight_decay=0.05,
    muon_weight_decay=0.02,
    engram_lr_mult=5.0,
    engram_weight_decay=0.0,
    betas=(0.9, 0.95),
    eps=1e-8,
    muon_momentum=0.95,
)


def _run_optimizer_parity(variant, *, use_wsd, steps=5):
    cfg = _small_cfg(variant)
    R = cfg.default_num_loops
    # P1-4: when use_gated_attn=True, PyTorch routes the gate rows through Muon
    # (as a slice of fused qkv_gate_proj) while JAX routes gate_proj.weight/bias
    # through AdamW no-decay. This is an intentional structural difference, so
    # gate-related params are excluded from the strict multi-step comparison.
    gated_attn = bool(getattr(cfg, "use_gated_attn", False))

    torch.manual_seed(0)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    pt_model.train()
    jax_params = _copy_weights(pt_model, init_params(cfg, jax.random.PRNGKey(0)), cfg)

    pt_opt = pt_build_optimizer(
        pt_model, optimizer_name="muon", use_fused_adamw=False, **_OPT_HP
    )
    if use_wsd:
        total_steps, warmup_steps, decay_steps, min_lr_ratio = 10, 2, 3, 0.1
        lr_schedule_fn = make_lr_schedule(
            "wsd", total_steps, warmup_steps, decay_steps, min_lr_ratio, "linear"
        )
        # Schedule-function parity with train.py's Python reference.
        for i in range(total_steps):
            ref = pt_wsd_lr_multiplier(i, total_steps, warmup_steps, decay_steps, min_lr_ratio, "linear")
            got = float(lr_schedule_fn(i))
            assert abs(got - ref) < 1e-6, f"wsd multiplier[{i}]: jax={got} pt={ref}"
    else:
        total_steps = warmup_steps = decay_steps = 0
        min_lr_ratio = 0.1
        lr_schedule_fn = None

    tx, _labels = jax_build_optimizer(
        cfg, jax_params, optimizer_name="muon", lr_schedule_fn=lr_schedule_fn, **_OPT_HP
    )
    opt_state = tx.init(jax_params)

    batches = [_make_batch(cfg, seed=100 + i, batch_size=2, seq_len=16) for i in range(steps)]

    def jax_loss_fn(params, x, y, ei, es, ec):
        loss, _ = compute_multi_exit_loss(
            params, cfg, x, y,
            engram_indices=ei, engram_signs=es, engram_c0=ec,
            training=False, num_loops=R, compute_dtype=jnp.float32,
            remat_core=False, deep_supervision="full",
        )
        return loss

    max_loss_diff = 0.0
    for i, (x_np, y_np) in enumerate(batches):
        # --- PyTorch step (full forward + backward + optimizer.step) ---
        if use_wsd:
            mult = pt_wsd_lr_multiplier(
                i, total_steps, warmup_steps, decay_steps, min_lr_ratio, "linear"
            )
            for g in pt_opt.param_groups:
                g["lr"] = float(g["base_lr"]) * mult
        pt_opt.zero_grad(set_to_none=False)
        out = pt_model(
            torch.from_numpy(x_np), targets=torch.from_numpy(y_np),
            num_loops=R, return_logits=False, deep_supervision="full",
        )
        out.loss.backward()
        pt_opt.step()

        # --- JAX step (same batch, full forward + backward + optax update) ---
        ei, es, ec = _jax_engram_inputs(cfg, x_np)
        loss_j, grads = jax.value_and_grad(jax_loss_fn)(
            jax_params, jnp.array(x_np), jnp.array(y_np), ei, es, ec
        )
        # Step 0 loss is computed with identical weights on both sides and must
        # match exactly. Later steps diverge slightly on gated-attn variants
        # because gate rows route through Muon (PT) vs AdamW (JAX) — see P1-4.
        if i == 0 or not gated_attn:
            max_loss_diff = max(max_loss_diff, abs(float(out.loss.detach()) - float(loss_j)))
        updates, opt_state = tx.update(grads, opt_state, jax_params)
        jax_params = optax.apply_updates(jax_params, updates)

    loss_tol = 1e-5 if not gated_attn else 1e-5  # step-0 only for gated
    assert max_loss_diff < loss_tol, f"{variant}: per-step loss diff {max_loss_diff}"

    # Compare post-step params, mapping JAX unfused names to PT fused names.
    # Gate-related params are excluded on gated-attn variants (intentional P1-4
    # routing difference: Muon on PT fused qkv_gate_proj vs AdamW on JAX gate_proj).
    pt_sd = {n: p.detach().numpy() for n, p in pt_model.named_parameters()}
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    d_emb = cfg.d_emb
    worst, worst_name = 0.0, ""
    for n, p in jax_params.items():
        if gated_attn and (
            n.endswith(".attn.gate_proj.weight")
            or n.endswith(".attn.gate_proj.bias")
        ):
            continue  # intentional routing difference (P1-4)
        if n.endswith(".attn.qkv_proj.weight"):
            prefix = n[: -len("qkv_proj.weight")]
            fused = prefix + "qkv_gate_proj.weight"
            ref = pt_sd[fused][: q_dim + 2 * kv_dim] if fused in pt_sd else pt_sd[n]
        elif n.endswith(".attn.gate_proj.weight"):
            prefix = n[: -len("gate_proj.weight")]
            fused = prefix + "qkv_gate_proj.weight"
            ref = pt_sd[fused][q_dim + 2 * kv_dim :] if fused in pt_sd else pt_sd[n]
        elif n.endswith(".attn.gate_proj.bias"):
            prefix = n[: -len("gate_proj.bias")]
            pt_name = prefix + "attn_gate_bias"
            ref = pt_sd[pt_name] if pt_name in pt_sd else pt_sd[n]
        elif n == "emb_proj_out.weight":
            ref = pt_sd["emb_proj_out_quad.weight"][:d_emb] if "emb_proj_out_quad.weight" in pt_sd else pt_sd[n]
        elif n == "emb_proj_quad.weight":
            ref = pt_sd["emb_proj_out_quad.weight"][d_emb:] if "emb_proj_out_quad.weight" in pt_sd else pt_sd[n]
        else:
            ref = pt_sd[n]
        d = float(np.max(np.abs(ref - np.array(p))))
        if d > worst:
            worst, worst_name = d, n
    mode = "wsd" if use_wsd else "const-lr"
    assert worst < 1e-3, f"{variant}/{mode}: max param diff {worst} on {worst_name}"
    print(
        f"  [OK] {variant} MuonAdamW 5 steps ({mode}): max_param_diff={worst:.2e} "
        f"(on {worst_name}), max_step_loss_diff={max_loss_diff:.2e}"
        + (" [gated-attn: gate rows excluded, P1-4]" if gated_attn else "")
    )


@pytest.mark.parametrize("variant", GATE1_VARIANTS)
def test_gate2_optimizer_steps_const_lr(variant):
    """Gate 2b: 5 real training steps, JAX MuonAdamW vs PyTorch MuonAdamW, constant LR."""
    _run_optimizer_parity(variant, use_wsd=False)


@pytest.mark.parametrize("variant", GATE1_VARIANTS)
def test_gate2_optimizer_steps_wsd_schedule(variant):
    """Gate 2c: 5 real training steps with WSD LR schedule matching train.py."""
    _run_optimizer_parity(variant, use_wsd=True)


# ---------------------------------------------------------------------------
# Gate 3a: JAX -> .pt export (fused + unfused) -> strict PyTorch load -> logits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", GATE1_VARIANTS)
@pytest.mark.parametrize("unfused", [False, True])
def test_gate3_pytorch_pt_roundtrip(tmp_path, variant, unfused):
    """Gate 3a: export_pytorch_checkpoint -> load_state_dict(strict=True) -> logits < 1e-4."""
    cfg = _small_cfg(variant)
    params = init_params(cfg, jax.random.PRNGKey(11))  # pure JAX-init weights
    ckpt_path = tmp_path / f"{variant}_{'unfused' if unfused else 'fused'}.pt"
    export_pytorch_checkpoint(
        ckpt_path, params, cfg, step=7, tokens_seen=12345,
        param_counts=count_parameters(params), canon_table=None, unfused=unfused,
    )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg2 = ModelConfig.from_dict(payload["config"])
    assert cfg2.to_dict() == cfg.to_dict(), "config round-trip mismatch"
    assert payload["step"] == 7 and payload["tokens_seen"] == 12345

    model = build_model(cfg2, load_canon_from_tokenizer=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    input_ids_np, _ = _make_batch(cfg, seed=5, batch_size=2, seq_len=16)
    ei, es, ec = _jax_engram_inputs(cfg, input_ids_np)
    with torch.no_grad():
        pt_out = model(
            torch.from_numpy(input_ids_np), targets=None,
            num_loops=cfg.default_num_loops, return_logits=True, return_final_hidden=True,
        )
    jax_logits, jax_final_h = forward_logits(
        params, cfg, jnp.array(input_ids_np),
        engram_indices=ei, engram_signs=es, engram_c0=ec,
        training=False, num_loops=cfg.default_num_loops, compute_dtype=jnp.float32,
    )
    logits_diff = float(np.max(np.abs(pt_out.logits.numpy() - np.array(jax_logits))))
    h_diff = float(np.max(np.abs(pt_out.final_hidden.numpy() - np.array(jax_final_h))))
    kind = "unfused" if unfused else "fused"
    assert logits_diff < 1e-4, f"{variant}/{kind}: logits diff {logits_diff}"
    assert h_diff < 1e-4, f"{variant}/{kind}: hidden diff {h_diff}"
    print(f"  [OK] {variant} .pt round-trip ({kind}, strict=True): logits={logits_diff:.2e} h={h_diff:.2e}")


# ---------------------------------------------------------------------------
# Gate 3b: eval_mc.py dry-run on the exported .pt (offline mock tokenizer)
# ---------------------------------------------------------------------------


class _MockTokenizer:
    """Deterministic offline tokenizer: char -> id in [1, vocab_size)."""

    bos_token_id = None  # no BOS prepending (exercises the no-BOS eval path)

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = [1 + (ord(ch) * 2654435761 + 12345) % (self.vocab_size - 2) for ch in text]
        return ids if ids else [1]


def test_gate3_eval_mc_dry_run(tmp_path):
    """Gate 3b: eval_mc's own loader + scoring functions on the exported .pt checkpoint."""
    import eval_mc  # lazy: pulls in transformers via tokenizer_utils

    cfg = _small_cfg("looped_engram_100m_v2b")
    params = init_params(cfg, jax.random.PRNGKey(3))
    ckpt_path = tmp_path / "eval_model.pt"
    export_pytorch_checkpoint(
        ckpt_path, params, cfg, step=0, tokens_seen=0,
        param_counts=count_parameters(params), canon_table=None,
    )

    device = torch.device("cpu")
    model, cfg_loaded = eval_mc.load_model_from_checkpoint(ckpt_path, device)
    assert cfg_loaded.to_dict() == cfg.to_dict()

    tok = _MockTokenizer(cfg.vocab_size)
    items = [
        eval_mc.MCItem(
            context=f"Question: synthetic arc-easy question {i}?\nAnswer:",
            choices=[" yes", " no", " maybe", " later"],
            label=i % 4,
        )
        for i in range(6)
    ]

    res1 = eval_mc.evaluate_task(
        model, tok, "arc_easy", items, device, cfg.max_seq_len, None, nullcontext,
        batch_size=4, max_tokens_per_batch=512,
    )
    res2 = eval_mc.evaluate_task(
        model, tok, "arc_easy", items, device, cfg.max_seq_len, None, nullcontext,
        batch_size=4, max_tokens_per_batch=512,
    )
    assert res1["n"] == len(items)
    assert 0.0 <= res1["acc"] <= 1.0 and 0.0 <= res1["acc_norm"] <= 1.0
    assert res1["acc"] == res2["acc"] and res1["acc_norm"] == res2["acc_norm"], "eval not deterministic"

    # Cross-check eval_mc.score_completion against a manual log-softmax reference.
    context, completion = items[0].context, items[0].choices[0]
    sum_lp, norm_lp = eval_mc.score_completion(
        model, tok, context, completion, device, cfg.max_seq_len, None, nullcontext
    )
    tok_res = eval_mc._tokenize_completion(tok, context, completion, cfg.max_seq_len)
    assert tok_res is not None
    inp_ids, tgt_slice, lo = tok_res
    with torch.no_grad():
        out = model(
            torch.tensor([inp_ids], dtype=torch.long), num_loops=None,
            return_logits=False, return_final_hidden=True,
        )
        comp_h = out.final_hidden[0, lo:]
        logits = F.linear(comp_h, model.tok_emb.weight, model.vocab_bias)
        lp = F.log_softmax(logits.float(), dim=-1).gather(
            -1, torch.tensor(tgt_slice, dtype=torch.long).unsqueeze(-1)
        ).squeeze(-1)
        ref_sum = float(lp.sum())
    assert math.isfinite(sum_lp) and abs(ref_sum - sum_lp) < 1e-4, (
        f"score_completion {sum_lp} vs manual {ref_sum}"
    )
    char_len = max(1, len(completion[1:] if completion.startswith(" ") else completion))
    assert abs(norm_lp - sum_lp / char_len) < 1e-6
    print(
        f"  [OK] eval_mc dry-run: n={res1['n']} acc={res1['acc']:.3f} acc_norm={res1['acc_norm']:.3f} "
        f"(deterministic), score_completion sum_lp={sum_lp:.4f} vs manual {ref_sum:.4f}"
    )


# ---------------------------------------------------------------------------
# Data infrastructure: .bin.zst streaming, weighted interleave, exact resume
# ---------------------------------------------------------------------------


def _write_u32_bin(path: Path, tokens) -> None:
    np.asarray(tokens, dtype="<u4").tofile(str(path))


def _write_u32_zst(path: Path, tokens) -> None:
    import zstandard

    raw = np.asarray(tokens, dtype="<u4").tobytes()
    path.write_bytes(zstandard.ZstdCompressor(level=3).compress(raw))


def _make_shard_dir(tmp_path: Path):
    d = tmp_path / "shards"
    d.mkdir()
    rng = np.random.default_rng(0)
    a0 = rng.integers(0, 128, size=400, dtype=np.int64)   # domain A: ids < 128
    a1 = rng.integers(0, 128, size=400, dtype=np.int64)
    b0 = rng.integers(128, 256, size=300, dtype=np.int64)  # domain B: ids >= 128
    _write_u32_bin(d / "a0.bin", a0)
    _write_u32_bin(d / "a1.bin", a1)
    _write_u32_zst(d / "b0.bin.zst", b0)
    manifest = {
        "sources": [
            {"name": "fineweb", "weight": 0.7, "shards": ["a0.bin", "a1.bin"]},
            {"name": "math", "weight": 0.3, "shards": ["b0.bin.zst"]},
        ]
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d, a0, a1, b0


def test_data_zst_streaming_decompression(tmp_path):
    """Data infra: .bin.zst streaming decompression is token-exact vs plain .bin."""
    d, _a0, _a1, b0 = _make_shard_dir(tmp_path)
    seq_len, bs = 8, 2

    stream = StreamingShardStream(str(d / "b0.bin.zst"), seq_len=seq_len, batch_size=bs, seed=0)
    x, y = stream.next_batch()
    stream.close()
    # Single source => sequential cursor: row r covers tokens[r*(T+1):(r+1)*(T+1)].
    assert np.array_equal(x[0], b0[0:8].astype(np.int32))
    assert np.array_equal(y[0], b0[1:9].astype(np.int32))
    assert np.array_equal(x[1], b0[9:17].astype(np.int32))
    assert np.array_equal(y[1], b0[10:18].astype(np.int32))

    _write_u32_bin(d / "b0_plain.bin", b0)
    stream2 = StreamingShardStream(str(d / "b0_plain.bin"), seq_len=seq_len, batch_size=bs, seed=0)
    x2, y2 = stream2.next_batch()
    stream2.close()
    assert np.array_equal(x, x2) and np.array_equal(y, y2), ".zst != plain .bin"
    print(f"  [OK] .bin.zst streaming decompression token-exact ({x.size} tokens checked vs plain .bin)")


def test_data_weighted_interleave_and_resume(tmp_path):
    """Data infra: multi-domain weighted interleaving + exact state_dict resume."""
    d, _a0, _a1, _b0 = _make_shard_dir(tmp_path)
    manifest = str(d / "manifest.json")
    seq_len, bs = 8, 4

    stream = StreamingShardStream(manifest, seq_len=seq_len, batch_size=bs, seed=123)
    n_rows = n_a = 0
    for _ in range(100):
        x, _y = stream.next_batch()
        n_rows += x.shape[0]
        n_a += int((x[:, 0] < 128).sum())
    stream.close()
    frac_a = n_a / max(1, n_rows)
    assert 0.0 < frac_a < 1.0, "both domains must be sampled"
    assert 0.4 < frac_a < 0.95, f"domain fraction {frac_a} too far from 0.7/0.3 weights"

    s1 = StreamingShardStream(manifest, seq_len=seq_len, batch_size=bs, seed=123)
    for _ in range(3):
        s1.next_batch()
    state = s1.state_dict()
    b4 = s1.next_batch()
    b5 = s1.next_batch()
    s1.close()

    s2 = StreamingShardStream(manifest, seq_len=seq_len, batch_size=bs, seed=123)
    s2.load_state_dict(state)
    b4b = s2.next_batch()
    b5b = s2.next_batch()
    s2.close()
    for (x1, y1), (x2, y2) in ((b4, b4b), (b5, b5b)):
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2), "resume batch mismatch"
    print(f"  [OK] weighted interleave (domain-A fraction {frac_a:.3f} over {n_rows} rows) + exact resume")


def test_data_prefetching_loader_with_engram_hasher(tmp_path):
    """Data infra: PrefetchingDataLoader + EngramCPUHasher batches + loader resume."""
    d, _a0, _a1, _b0 = _make_shard_dir(tmp_path)
    manifest = str(d / "manifest.json")
    cfg = _small_cfg("looped_engram_100m_v2b")
    seq_len, bs = 8, 3

    stream = StreamingShardStream(manifest, seq_len=seq_len, batch_size=bs, seed=99)
    loader = PrefetchingDataLoader(stream, cfg=cfg, use_engram=True, prefetch_batches=2, num_workers=1)
    tb = loader.next_batch()
    assert tb.input_ids.dtype == np.int32 and tb.input_ids.shape == (bs, seq_len)
    assert tb.target_ids.dtype == np.int32
    assert tb.engram_indices is not None and tb.engram_signs is not None and tb.engram_c0 is not None

    eb = EngramCPUHasher(cfg).hash_batch(tb.input_ids)
    assert np.array_equal(tb.engram_indices, eb.indices)
    assert np.array_equal(tb.engram_signs, eb.signs)
    assert np.array_equal(tb.engram_c0, eb.c0)

    state = loader.state_dict()
    tb2 = loader.next_batch()
    loader.close()

    stream2 = StreamingShardStream(manifest, seq_len=seq_len, batch_size=bs, seed=99)
    loader2 = PrefetchingDataLoader(stream2, cfg=cfg, use_engram=True, prefetch_batches=2, num_workers=1)
    loader2.load_state_dict(state)
    tb2b = loader2.next_batch()
    loader2.close()
    for f in ("input_ids", "target_ids", "engram_indices", "engram_signs", "engram_c0"):
        assert np.array_equal(getattr(tb2, f), getattr(tb2b, f)), f"loader resume mismatch on {f}"
    print("  [OK] PrefetchingDataLoader: engram fields match EngramCPUHasher; loader resume exact")


# ---------------------------------------------------------------------------
# Checkpoint infrastructure: full JAX checkpoint dir + tar round-trips
# ---------------------------------------------------------------------------


def test_jax_checkpoint_dir_and_tar_roundtrip(tmp_path):
    """Checkpoint infra: save/load JAX checkpoint (dir + .tar) restores params,
    Optax state, RNG key, data_state, canon table, and meta exactly."""
    cfg = _small_cfg("looped_engram_100m_v2b")
    params = init_params(cfg, jax.random.PRNGKey(0))
    tx, _ = jax_build_optimizer(cfg, params, optimizer_name="muon", lr=3e-4, muon_lr=1e-3)
    opt_state = tx.init(params)

    # Two real optimizer steps so the saved Optax state is non-trivial.
    x_np, y_np = _make_batch(cfg, seed=1, batch_size=2, seq_len=8)
    ei, es, ec = _jax_engram_inputs(cfg, x_np)
    x_j, y_j = jnp.array(x_np), jnp.array(y_np)

    def loss_fn(p):
        loss, _ = compute_multi_exit_loss(
            p, cfg, x_j, y_j,
            engram_indices=ei, engram_signs=es, engram_c0=ec,
            training=False, num_loops=cfg.default_num_loops,
            compute_dtype=jnp.float32, remat_core=False, deep_supervision="full",
        )
        return loss

    for _ in range(2):
        _loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    rng_key = jax.random.PRNGKey(1234)
    data_state = {
        "cursors": [{"shard_idx": 1, "offset": 57, "epoch": 3}],
        "rng_state": {"bit_generator": "PCG64", "state": {"state": 123, "inc": 456}, "has_uint32": 0, "uinteger": 0},
    }
    canon = make_identity_canon_table(cfg.vocab_size)
    pc = count_parameters(params)

    def check_loaded(res, origin):
        assert res["step"] == 5 and res["tokens_seen"] == 999
        assert res["val_ppl"] == 3.5 and res["best_val_ppl"] == 3.4
        assert set(res["params"].keys()) == set(params.keys())
        for k in params:
            assert np.array_equal(np.asarray(res["params"][k]), np.asarray(params[k])), (
                f"{origin}: param {k} differs"
            )
        assert res["opt_state"] is not None, f"{origin}: opt_state missing"
        l1, t1 = jax.tree_util.tree_flatten(opt_state)
        l2, t2 = jax.tree_util.tree_flatten(res["opt_state"])
        assert str(t1) == str(t2), f"{origin}: opt treedef mismatch"
        assert len(l1) == len(l2)
        for a, b in zip(l1, l2):
            assert np.array_equal(np.asarray(a), np.asarray(b)), f"{origin}: opt leaf differs"
        assert res["rng_key"] is not None
        assert np.array_equal(
            np.asarray(jax.random.key_data(res["rng_key"])),
            np.asarray(jax.random.key_data(rng_key)),
        ), f"{origin}: rng key differs"
        assert res["data_state"] == data_state, f"{origin}: data_state differs"
        assert res["canon_table"] is not None and np.array_equal(res["canon_table"], canon)

    save_kwargs = dict(
        step=5, tokens_seen=999, val_ppl=3.5, best_val_ppl=3.4,
        rng_key=rng_key, data_state=data_state, param_counts=pc, canon_table=canon,
        export_pt=True, pt_filename="model.pt",
    )

    dir_path = tmp_path / "ckpt_dir"
    save_jax_checkpoint(dir_path, params, opt_state, cfg, **save_kwargs)
    assert (dir_path / "model.pt").is_file(), "pt export missing in dir checkpoint"
    check_loaded(load_jax_checkpoint(dir_path), "dir")

    tar_path = tmp_path / "ckpt.tar"
    save_jax_checkpoint(tar_path, params, opt_state, cfg, **save_kwargs)
    check_loaded(load_jax_checkpoint(tar_path), "tar")
    print("  [OK] JAX checkpoint dir + tar round-trips: params/opt_state/rng/data_state exact")


# ---------------------------------------------------------------------------
# Adversarial Audit Regression Tests (TPU / JAX P0, P1, P2)
# ---------------------------------------------------------------------------


def test_tpu_audit_v_res_lambdas_alive_and_engram_required():
    """GEM-TPU-02 + TPU1-02: v_res_lambdas gets live gradients at init; missing engram_indices raises."""
    import jax
    import jax.numpy as jnp
    from jax_pretrain.engram_cpu import EngramCPUHasher, make_identity_canon_table
    from jax_pretrain.losses import compute_multi_exit_loss
    from jax_pretrain.model import init_params

    cfg = _small_cfg("looped_engram_100m_v2b", num_loops=2)
    params = init_params(cfg, jax.random.PRNGKey(0))
    assert float(jnp.min(params["v_res_lambdas"])) == pytest.approx(0.05)

    x = np.arange(1, 17, dtype=np.int32).reshape(2, 8)
    y = np.arange(2, 18, dtype=np.int32).reshape(2, 8)
    hasher = EngramCPUHasher(cfg, make_identity_canon_table(cfg.vocab_size))
    eb = hasher.hash_batch(x)

    # Missing engram_indices must raise ValueError, not silently skip Engram
    with pytest.raises(ValueError, match="engram_indices"):
        compute_multi_exit_loss(
            params, cfg, jnp.asarray(x), jnp.asarray(y),
            engram_indices=None, engram_signs=None, engram_c0=None,
            training=True, num_loops=2, compute_dtype=jnp.float32,
        )

    grads = jax.grad(
        lambda p: compute_multi_exit_loss(
            p, cfg, jnp.asarray(x), jnp.asarray(y),
            engram_indices=jnp.asarray(eb.indices),
            engram_signs=jnp.asarray(eb.signs),
            engram_c0=jnp.asarray(eb.c0),
            training=True, num_loops=2, compute_dtype=jnp.float32,
        )[0]
    )(params)
    assert float(jnp.max(jnp.abs(grads["v_res_lambdas"]))) > 0.0


def test_tpu_audit_engram_dropout_r4_exits_and_dual_grad_clip():
    """TPU5-01, TPU5-10, TPU3-01: engram_dropout=0.1, R=4 exit weights, and dual grad-clip parity."""
    import jax
    import jax.numpy as jnp
    import optax
    from jax_pretrain.checkpoint import torch_state_dict_to_jax_params
    from jax_pretrain.engram_cpu import EngramCPUHasher, make_identity_canon_table
    from jax_pretrain.losses import compute_multi_exit_loss
    from jax_pretrain.optim import build_optimizer as jax_build_optimizer
    from optim import build_optimizer as pt_build_optimizer

    # R=4 with production exit_weights=(0.10, 0.15, 0.25, 0.50) + engram_dropout=0.1
    cfg = _small_cfg("looped_engram_100m_v2b", num_loops=4)
    cfg.exit_weights = (0.10, 0.15, 0.25, 0.50)
    cfg.engram_dropout = 0.1
    torch.manual_seed(77)
    pt_model = build_model(cfg, load_canon_from_tokenizer=False)
    jax_params, _ = torch_state_dict_to_jax_params(pt_model.state_dict(), cfg)

    x_np = np.random.RandomState(7).randint(1, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    y_np = np.random.RandomState(8).randint(1, cfg.vocab_size, size=(2, 12), dtype=np.int32)
    hasher = EngramCPUHasher(cfg, make_identity_canon_table(cfg.vocab_size))
    eb = hasher.hash_batch(x_np)

    l1, _ = compute_multi_exit_loss(
        jax_params, cfg, jnp.asarray(x_np), jnp.asarray(y_np),
        engram_indices=jnp.asarray(eb.indices), engram_signs=jnp.asarray(eb.signs), engram_c0=jnp.asarray(eb.c0),
        training=True, num_loops=4, compute_dtype=jnp.float32,
        rng_key=jax.random.PRNGKey(1),
    )
    l2, _ = compute_multi_exit_loss(
        jax_params, cfg, jnp.asarray(x_np), jnp.asarray(y_np),
        engram_indices=jnp.asarray(eb.indices), engram_signs=jnp.asarray(eb.signs), engram_c0=jnp.asarray(eb.c0),
        training=True, num_loops=4, compute_dtype=jnp.float32,
        rng_key=jax.random.PRNGKey(2),
    )
    assert np.isfinite(float(l1)) and np.isfinite(float(l2))

    # Dual grad clip parity vs PyTorch train.py (backbone vs engram_table.* clipped separately)
    # Uses looped_engram_50m (non-gated) so multi-step parity is exact: on gated-attn
    # variants the gate rows route through Muon (PT) vs AdamW (JAX) — an intentional
    # P1-4 structural difference that cascades into all params after step 1.
    cfg_clip = _small_cfg("looped_engram_50m", num_loops=2)
    cfg_clip.engram_zero_init_conv = False
    torch.manual_seed(99)
    pt_m = build_model(cfg_clip, load_canon_from_tokenizer=False)
    jp, _ = torch_state_dict_to_jax_params(pt_m.state_dict(), cfg_clip)
    pt_opt = pt_build_optimizer(pt_m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lr_mult=5.0)
    jx_tx, _ = jax_build_optimizer(
        cfg_clip, jp, optimizer_name="muon", lr=1e-3, muon_lr=2e-3,
        engram_lr_mult=5.0, grad_clip_norm=0.5, per_group_grad_clip=True,
    )
    jx_st = jx_tx.init(jp)
    bb_params = [p for n, p in pt_m.named_parameters() if not n.startswith("engram_table.")]
    eg_params = [p for n, p in pt_m.named_parameters() if n.startswith("engram_table.")]
    hasher_c = EngramCPUHasher(cfg_clip, make_identity_canon_table(cfg_clip.vocab_size))
    eb_c = hasher_c.hash_batch(x_np)
    ei_c = jnp.asarray(eb_c.indices)
    es_c = jnp.asarray(eb_c.signs) if eb_c.signs is not None else None
    ec_c = jnp.asarray(eb_c.c0) if eb_c.c0 is not None else None

    for _ in range(3):
        pt_opt.zero_grad()
        out = pt_m(torch.from_numpy(x_np).long(), targets=torch.from_numpy(y_np).long(), num_loops=2, deep_supervision="full")
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_params, 0.5)
        torch.nn.utils.clip_grad_norm_(eg_params, 0.5)
        pt_opt.step()

        g = jax.grad(
            lambda p: compute_multi_exit_loss(
                p, cfg_clip, jnp.asarray(x_np), jnp.asarray(y_np),
                engram_indices=ei_c, engram_signs=es_c, engram_c0=ec_c,
                training=False, num_loops=2, compute_dtype=jnp.float32,
            )[0]
        )(jp)
        u, jx_st = jx_tx.update(g, jx_st, jp)
        jp = optax.apply_updates(jp, u)

    pt_after, _ = torch_state_dict_to_jax_params(pt_m.state_dict(), cfg_clip)
    max_diff = max(float(np.max(np.abs(np.asarray(jp[k]) - np.asarray(pt_after[k])))) for k in jp)
    assert max_diff < 5e-4, f"Dual-clip MuonAdamW parity drifted: {max_diff}"


def test_tpu_audit_checkpoint_resume_cleanup_bf16_and_canon(tmp_path: Path):
    """TPU2-01/02, TPU4-03, GEM-TPU-06/07, PT5-08, TPU3-03: resume, cleanup, bf16 load, canon checks."""
    import inspect
    import warnings
    import jax
    from jax_pretrain.checkpoint import (
        AsyncCheckpointUploader,
        cleanup_old_checkpoints,
        download_checkpoint,
        find_latest_checkpoint,
        jax_params_to_torch_state_dict,
        torch_state_dict_to_jax_params,
    )
    from jax_pretrain.engram_cpu import EngramCPUHasher, load_or_build_canon_table
    from jax_pretrain.model import init_params

    # TPU2-01: --resume auto returns None on empty dir (no FileNotFoundError)
    assert download_checkpoint("auto", tmp_path) is None
    with pytest.raises(FileNotFoundError):
        download_checkpoint(str(tmp_path / "does_not_exist.tar"), tmp_path)

    # TPU2-02 & TPU4-03: .pt and .tmp ignored by find_latest_checkpoint and cleanup_old_checkpoints
    (tmp_path / "ckpt_latest.pt").write_bytes(b"pt")
    real_500 = tmp_path / "ckpt_step_500.tar"
    real_500.write_bytes(b"real")
    stale_tmp = tmp_path / "ckpt_step_1000.tar.123.deadbeef.tmp"
    stale_tmp.write_bytes(b"tmp")
    assert find_latest_checkpoint(tmp_path) == real_500
    cleanup_old_checkpoints(tmp_path, keep_last=1)
    assert real_500.exists(), "Real checkpoint was deleted because stale .tmp matched step number!"

    # GEM-TPU-06: AsyncCheckpointUploader defaults to max_workers=1 & exposes pending_paths
    assert inspect.signature(AsyncCheckpointUploader.__init__).parameters["max_workers"].default == 1
    uploader = AsyncCheckpointUploader()
    try:
        assert uploader.pending_paths() == set()
    finally:
        uploader.close()

    # GEM-TPU-07: torch_state_dict_to_jax_params handles bfloat16 tensors cleanly
    cfg = _small_cfg("looped_engram_100m_v2b", num_loops=2)
    params = init_params(cfg, jax.random.PRNGKey(3))
    sd_bf16 = jax_params_to_torch_state_dict(params, cfg, dtype="bf16")
    roundtrip, _ = torch_state_dict_to_jax_params(sd_bf16, cfg)
    assert set(roundtrip.keys()) == set(params.keys())

    # PT5-08 & TPU3-03: missing explicit canon path raises; identity fallback warns; total_rows >= 2^31 raises
    with pytest.raises(FileNotFoundError):
        load_or_build_canon_table(cfg, canon_table_path=str(tmp_path / "missing.npy"), allow_tokenizer_build=False)
    cfg_empty = _small_cfg("looped_engram_100m_v2b", num_loops=2)
    cfg_empty.vocab_size = 257  # no cached canon_table for 257
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        load_or_build_canon_table(cfg_empty, canon_table_path=None, allow_tokenizer_build=False)
        assert any(issubclass(w.category, RuntimeWarning) for w in rec)

    cfg_huge = _small_cfg("looped_engram_100m_v2b", num_loops=2)
    cfg_huge.engram_2gram_primes = (1 << 30, 1 << 30)
    with pytest.raises(ValueError, match="2\\^31|int32"):
        EngramCPUHasher(cfg_huge, np.arange(1, cfg_huge.vocab_size + 1, dtype=np.int64))


def test_tpu_audit_data_manifest_dedup_and_url_query_strings(tmp_path: Path):
    """TPU4-02 & GEM-TPU-08: missing leading shards do not duplicate sources; URL query strings parsed cleanly."""
    import json
    from jax_pretrain.data import _url_path, discover_shards

    assert _url_path("https://huggingface.co/foo/shard_000.bin.zst?download=true").endswith(".zst")
    assert not _url_path("https://huggingface.co/foo/shard_000.bin?download=true").endswith(".zst")

    real_m = tmp_path / "m_real.bin"
    real_c = tmp_path / "c_real.bin"
    np.arange(64, dtype=np.uint32).tofile(real_m)
    np.arange(64, dtype=np.uint32).tofile(real_c)
    manifest = {
        "shards": [
            {"source": "math", "path": str(tmp_path / "missing1.bin"), "weight": 0.5},
            {"source": "math", "path": str(tmp_path / "missing2.bin"), "weight": 0.5},
            {"source": "math", "path": str(real_m), "weight": 0.5},
            {"source": "code", "path": str(real_c), "weight": 0.5},
        ]
    }
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    sources, _ = discover_shards(str(mp))
    assert [s.name for s in sources] == ["math", "code"]
    assert abs(sources[0].weight - 0.5) < 1e-6


def test_tpu_audit_8device_zero_ce_allgather_and_single_compile(tmp_path: Path):
    """GEM-TPU-01 & GEM-TPU-04: 8 simulated devices must have 0 CE all-gathers and exactly 1 train_step compile."""
    import os
    import subprocess
    import sys

    code = """
import io, contextlib, jax, jax.numpy as jnp, numpy as np
from config import get_preset_config
from jax_pretrain.model import init_params
from jax_pretrain.optim import build_optimizer
from jax_pretrain.train_tpu import _Sharding, _make_train_step
from jax_pretrain.engram_cpu import EngramCPUHasher, make_identity_canon_table

assert jax.device_count() == 8
cfg = get_preset_config(
    "looped_engram_100m_v2b",
    vocab_size=256, dim=64, d_emb=32, d_ff=128, n_heads=4, n_kv_heads=2,
    n_prelude_layers=1, n_core_layers=2, n_coda_layers=1, default_num_loops=2, max_loops=4,
    engram_d_head=8, engram_2gram_primes=(32, 32), engram_3gram_primes=(32, 32),
    engram_core_layer_idx=1, engram_dropout=0.1, eot_token_id=255,
)
key, init_key = jax.random.split(jax.random.PRNGKey(0))
params = init_params(cfg, init_key)
tx, _ = build_optimizer(cfg, params, optimizer_name="muon", lr=1e-3, grad_clip_norm=1.0)
opt_state = tx.init(params)
sharding = _Sharding(params, shard_engram=True)
opt_sharding_tree = sharding.opt_state_sharding(opt_state)
params = sharding.put_params(params)
opt_state = sharding.put_opt_state(opt_state, opt_sharding_tree)
key = jax.device_put(key, sharding.replicated)
train_step = _make_train_step(
    cfg, tx, grad_accum=2, compute_dtype=jnp.bfloat16, remat_core=True,
    deep_supervision="full", ce_chunk_size=16, num_loops=2,
    sharding=sharding, opt_sharding_tree=opt_sharding_tree,
)

hasher = EngramCPUHasher(cfg, make_identity_canon_table(cfg.vocab_size))
x = np.random.RandomState(0).randint(0, cfg.vocab_size, size=(2, 8, 16), dtype=np.int32)
y = np.random.RandomState(1).randint(0, cfg.vocab_size, size=(2, 8, 16), dtype=np.int32)
ebs = [hasher.hash_batch(x[g]) for g in range(2)]
mb = {
    "input_ids": jax.device_put(x, sharding.micro),
    "target_ids": jax.device_put(y, sharding.micro),
    "engram_indices": jax.device_put(np.stack([e.indices for e in ebs]), sharding.micro),
    "engram_signs": jax.device_put(np.stack([e.signs for e in ebs]), sharding.micro),
    "engram_c0": jax.device_put(np.stack([e.c0 for e in ebs]), sharding.micro),
}
hlo = train_step.lower(params, opt_state, key, mb).compile().as_text()
ags = [ln.strip() for ln in hlo.splitlines() if "all-gather(" in ln]
# With shard_engram=True, the ONLY all-gather must be the single FSDP gather of
# engram_table.table.weight (shape [128, 8]); zero all-gathers in CE!
assert len(ags) == 1 and "f32[128,8]" in ags[0], f"Unexpected all-gathers in 8-dev HLO: {ags}"

# With shard_engram=False, there must be ZERO all-gathers anywhere in train_step HLO!
sh_rep = _Sharding(init_params(cfg, init_key), shard_engram=False)
p_rep = sh_rep.put_params(init_params(cfg, init_key))
os_rep = tx.init(p_rep)
ost_rep = sh_rep.opt_state_sharding(os_rep)
os_rep = sh_rep.put_opt_state(os_rep, ost_rep)
ts_rep = _make_train_step(
    cfg, tx, grad_accum=2, compute_dtype=jnp.bfloat16, remat_core=True,
    deep_supervision="full", ce_chunk_size=16, num_loops=2,
    sharding=sh_rep, opt_sharding_tree=ost_rep,
)
hlo_rep = ts_rep.lower(p_rep, os_rep, key, mb).compile().as_text()
ags_rep = [ln.strip() for ln in hlo_rep.splitlines() if "all-gather(" in ln]
assert len(ags_rep) == 0, f"Unexpected all-gathers with shard_engram=False: {ags_rep}"

buf = io.StringIO()
with jax.log_compiles(), contextlib.redirect_stderr(buf):
    for _ in range(3):
        params, opt_state, key, metrics = train_step(params, opt_state, key, mb)
        assert bool(metrics["finite"])
compiles = [ln for ln in buf.getvalue().splitlines() if "Compiling step_impl" in ln]
assert len(compiles) <= 1, f"Expected <=1 compile of step_impl across 3 steps, got {len(compiles)}: {compiles}"
print("8DEV_OK")
"""
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=180)
    assert res.returncode == 0, f"8-device test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "8DEV_OK" in res.stdout
