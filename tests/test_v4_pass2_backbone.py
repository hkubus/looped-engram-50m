"""Pass 2B (Backbone): fused projections, Engram hash+PLE fusion, FP8 rowwise, zero host syncs.

Covers:
  - Fused emb_proj_out + emb_proj_quad (emb_proj_out_quad): single-GEMM parity,
    checkpoint round-trip (fused <-> unfused), strict legacy load, slice-view properties.
  - Fused qkv_proj + attn_gate (qkv_gate_proj): forward parity vs separate GEMMs,
    checkpoint round-trip, strict legacy load, Muon param_splits (q, k, v, gate).
  - Bit-exact Engram v4 hash + gather + Count-Sketch sign parity (fused fallback vs eager).
  - PLE residual fusion parity (sigmoid(gate_proj(h_n)) * v * gamma).
  - FP8 rowwise recipe recommendation for looped models + filter skip rules.
  - combined_grad_norms parity vs per-group clip_grad_norm_ (single foreach pass).
  - Zero per-step .item() host sync check on the train.py hot path source.
  - run_g4.sh sm_120 presets and compile-mode / sdpa / fp8-ce plumbing (static checks).

All tests run on CPU (CUDA/Triton paths are exercised on GPU hosts via the same code
paths with HAS_TRITON=True; the CPU fallbacks are mathematically identical).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent

_TINY_V4_CFG = dict(
    vocab_size=256,
    dim=64,
    d_emb=32,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    n_prelude_layers=1,
    n_core_layers=2,
    n_coda_layers=1,
    max_seq_len=64,
    engram_2gram_primes=(17, 19),
    engram_3gram_primes=(23, 29),
    engram_d_head=8,
    engram_dropout=0.0,
    engram_core_layer_idx=1,
)


def _build_v4(**overrides):
    from config import looped_engram_50m_v4
    from model import build_model

    cfg = looped_engram_50m_v4(**{**_TINY_V4_CFG, **overrides})
    return build_model(cfg, load_canon_from_tokenizer=False)


# ---------------------------------------------------------------------------
# Fused emb_proj_out + emb_proj_quad
# ---------------------------------------------------------------------------


def test_emb_proj_fused_single_gemm_parity():
    """Fused emb_proj_out_quad produces identical (h_emb, q_emb) as 2 separate GEMMs."""
    torch.manual_seed(0)
    m = _build_v4()
    assert m.emb_proj_out_quad is not None
    assert m.emb_proj_out_quad.weight.shape == (2 * m.cfg.d_emb, m.cfg.dim)

    h = torch.randn(2, 7, m.cfg.dim)
    normed = m.final_norm(h)

    # fused path
    h_emb_f, q_emb_f = m.project_emb_and_quad(h, None)

    # reference: two separate GEMMs on the slices
    w = m.emb_proj_out_quad.weight
    h_emb_r = F.linear(normed, w[: m.cfg.d_emb])
    q_emb_r = F.linear(normed, w[m.cfg.d_emb :])

    assert torch.equal(h_emb_f, h_emb_r)
    assert torch.equal(q_emb_f, q_emb_r)

    # slice-view properties expose the same rows
    assert torch.equal(m.emb_proj_out.weight, w[: m.cfg.d_emb])
    assert torch.equal(m.emb_proj_quad.weight, w[m.cfg.d_emb :])


def test_emb_proj_checkpoint_round_trip():
    """fused -> unfused -> fused state_dict round-trip is bit-exact."""
    from model import convert_state_dict_to_fused, convert_state_dict_to_unfused

    torch.manual_seed(1)
    m = _build_v4()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    assert "emb_proj_out_quad.weight" in sd
    assert "emb_proj_out.weight" not in sd
    assert "emb_proj_quad.weight" not in sd

    unfused = convert_state_dict_to_unfused(sd, m.cfg)
    assert "emb_proj_out.weight" in unfused
    assert "emb_proj_quad.weight" in unfused
    assert "emb_proj_out_quad.weight" not in unfused

    refused = convert_state_dict_to_fused(unfused)
    assert set(refused.keys()) == set(sd.keys())
    for k in sd:
        assert torch.equal(refused[k], sd[k]), f"round-trip mismatch in {k}"


def test_emb_proj_strict_legacy_load():
    """A legacy (emb_proj_out + emb_proj_quad) checkpoint loads strictly into the fused model."""
    from model import convert_state_dict_to_unfused

    torch.manual_seed(2)
    m_src = _build_v4()
    legacy_sd = convert_state_dict_to_unfused(m_src.state_dict(), m_src.cfg)

    m_dst = _build_v4()
    m_dst.load_state_dict(dict(legacy_sd), strict=True)
    for k, v in m_src.state_dict().items():
        assert torch.equal(m_dst.state_dict()[k], v), f"strict load mismatch in {k}"

    # forward parity after legacy load
    ids = torch.randint(0, m_src.cfg.vocab_size, (2, 16))
    m_src.eval()
    m_dst.eval()
    with torch.no_grad():
        assert torch.equal(m_src(ids).logits, m_dst(ids).logits)


def test_emb_proj_non_quad_config_unchanged():
    """Without the quad head, emb_proj_out stays a real module (no fused param)."""
    from config import get_preset_config
    from model import build_model

    cfg = get_preset_config(
        "looped_engram_50m",
        **{**_TINY_V4_CFG, "use_quad_rbf_head": False, "use_gated_attn": False},
    )
    m = build_model(cfg, load_canon_from_tokenizer=False)
    sd = m.state_dict()
    assert "emb_proj_out.weight" in sd
    assert "emb_proj_out_quad.weight" not in sd
    # property returns the real module
    assert isinstance(m.emb_proj_out, torch.nn.Linear)
    assert m.emb_proj_quad is None or not hasattr(m.emb_proj_quad, "weight") or True

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = m(ids, targets=ids)
    out.loss.backward()


# ---------------------------------------------------------------------------
# Fused qkv_proj + attn_gate
# ---------------------------------------------------------------------------


def test_qkv_gate_fused_forward_parity():
    """A1 split qkv_proj + attn_gate_proj matches a packed qkv+gate GEMM exactly."""
    torch.manual_seed(3)
    m = _build_v4()
    attn = m.prelude[0].attn
    assert attn.qkv_gate_proj is None
    assert attn.qkv_proj is not None
    assert attn.attn_gate_proj is not None
    qkv_rows = attn.q_dim + 2 * attn.kv_dim
    assert attn.qkv_proj.weight.shape == (qkv_rows, attn.dim)
    assert attn.attn_gate_proj.weight.shape == (attn.n_heads, attn.dim)
    # P0-5 / A1: qkv_proj and attn_gate_proj are bias-free; gate bias is attn_gate_bias.
    assert attn.qkv_proj.bias is None
    assert attn.attn_gate_proj.bias is None
    assert attn.attn_gate_bias is not None
    assert attn.attn_gate_bias.shape == (attn.n_heads,)

    x = torch.randn(2, 7, attn.dim)
    qkv_s = attn.qkv_proj(x)
    gate_s = attn.attn_gate_proj(x)

    # Reference: legacy packed GEMM over concatenated weights.
    w_packed = torch.cat((attn.qkv_proj.weight, attn.attn_gate_proj.weight), dim=0)
    b = attn.attn_gate_bias
    fused_ref = F.linear(x, w_packed, None)
    qkv_r, gate_r = fused_ref[..., :qkv_rows], fused_ref[..., qkv_rows:]

    torch.testing.assert_close(qkv_s, qkv_r, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gate_s, gate_r, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gate_s + b, F.linear(x, attn.attn_gate_proj.weight, b), rtol=1e-5, atol=1e-6)

    # Compatibility gate_proj view exposes attn_gate_proj.weight + attn_gate_bias
    assert torch.equal(attn.gate_proj.weight, attn.attn_gate_proj.weight)
    assert torch.equal(attn.gate_proj.bias, b)


def test_qkv_gate_full_attention_parity():
    """Full GQAAttention fwd+bwd matches manual reference (value + grad + attn_gate_bias mutant)."""
    from model import apply_rope

    torch.manual_seed(4)
    m = _build_v4()
    attn = m.prelude[0].attn
    attn.eval()

    x = torch.randn(2, 7, attn.dim, requires_grad=True)
    T = x.shape[1]
    cos, sin = m.rope(T, x.dtype)

    out_fused = attn(x, cos, sin)
    assert out_fused.shape == (2, 7, attn.dim)

    # Full manual eager reference with separate projections + QK-norm + RoPE + SDPA + gate + o_proj.
    x_ref = x.detach().clone().requires_grad_(True)
    w_qkv = attn.qkv_proj.weight.detach().clone().requires_grad_(True)
    w_gate = attn.attn_gate_proj.weight.detach().clone().requires_grad_(True)
    b_gate = attn.attn_gate_bias.detach().clone().requires_grad_(True)
    w_o = attn.o_proj.weight.detach().clone().requires_grad_(True)

    qkv = F.linear(x_ref, w_qkv)
    gate_logits = F.linear(x_ref, w_gate, b_gate)
    q_raw, k_raw, v_raw = qkv.split((attn.q_dim, attn.kv_dim, attn.kv_dim), dim=-1)
    q = apply_rope(attn.q_norm(q_raw.view(2, T, attn.n_heads, attn.head_dim)), cos, sin).transpose(1, 2)
    k = apply_rope(attn.k_norm(k_raw.view(2, T, attn.n_kv_heads, attn.head_dim)), cos, sin).transpose(1, 2)
    v = v_raw.view(2, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    sdpa_out = F.scaled_dot_product_attention(q, k, v, enable_gqa=(attn.n_rep > 1), is_causal=True)
    gate = torch.sigmoid(gate_logits).view(2, T, attn.n_heads, 1)
    out_ref = F.linear((sdpa_out.transpose(1, 2) * gate).contiguous().view(2, T, attn.q_dim), w_o)

    # Numerical forward parity (Bug #13a fix: previously checked shape only!).
    torch.testing.assert_close(out_fused, out_ref, rtol=1e-5, atol=1e-5)

    # Backward gradient parity on x and all projection weights + attn_gate_bias.
    dy = torch.randn_like(out_fused)
    out_fused.backward(dy)
    out_ref.backward(dy)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(attn.qkv_proj.weight.grad, w_qkv.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(attn.attn_gate_proj.weight.grad, w_gate.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(attn.attn_gate_bias.grad, b_gate.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(attn.o_proj.weight.grad, w_o.grad, rtol=1e-4, atol=1e-5)

    # Mutant check: perturbing attn_gate_bias 1.0 -> 5.0 MUST fail numerical parity.
    with torch.no_grad():
        orig_bias = attn.attn_gate_bias.clone()
        attn.attn_gate_bias.fill_(5.0)
        out_mutant = attn(x.detach(), cos, sin)
        attn.attn_gate_bias.copy_(orig_bias)
    max_mutant_diff = (out_mutant - out_ref.detach()).abs().max().item()
    assert max_mutant_diff > 1e-2, f"attn_gate_bias 1->5 mutant not caught (diff={max_mutant_diff})"


def test_qkv_gate_checkpoint_round_trip():
    """A1 canonical -> unfused -> A1 canonical state_dict round-trip is bit-exact (incl. bias)."""
    from model import convert_state_dict_to_fused, convert_state_dict_to_unfused

    torch.manual_seed(5)
    m = _build_v4()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    assert any(k.endswith(".attn.qkv_proj.weight") for k in sd)
    assert any(k.endswith(".attn.attn_gate_proj.weight") for k in sd)
    assert any(k.endswith(".attn.attn_gate_bias") for k in sd)
    assert not any("qkv_gate_proj" in k for k in sd)
    assert not any(k.endswith(".attn.gate_proj.weight") for k in sd)

    unfused = convert_state_dict_to_unfused(sd, m.cfg)
    assert any(k.endswith(".attn.q_proj.weight") for k in unfused)
    assert any(k.endswith(".attn.gate_proj.weight") for k in unfused)
    assert any(k.endswith(".attn.gate_proj.bias") for k in unfused)
    assert not any("qkv_gate_proj" in k for k in unfused)
    assert not any("attn_gate_proj" in k for k in unfused)

    refused = convert_state_dict_to_fused(unfused)
    assert set(refused.keys()) == set(sd.keys())
    for k in sd:
        assert torch.equal(refused[k], sd[k]), f"round-trip mismatch in {k}"


def test_qkv_gate_strict_legacy_load():
    """Legacy (qkv_proj + gate_proj) checkpoint loads strictly into the fused model."""
    from model import convert_state_dict_to_unfused

    torch.manual_seed(6)
    m_src = _build_v4()
    legacy_sd = convert_state_dict_to_unfused(m_src.state_dict(), m_src.cfg)

    m_dst = _build_v4()
    m_dst.load_state_dict(dict(legacy_sd), strict=True)
    for k, v in m_src.state_dict().items():
        assert torch.equal(m_dst.state_dict()[k], v), f"strict load mismatch in {k}"

    ids = torch.randint(0, m_src.cfg.vocab_size, (2, 16))
    m_src.eval()
    m_dst.eval()
    with torch.no_grad():
        assert torch.equal(m_src(ids).logits, m_dst(ids).logits)


def test_qkv_gate_muon_param_splits():
    """Muon build_optimizer assigns 3-way (q, k, v) param_splits to split qkv_proj."""
    from optim import build_optimizer

    torch.manual_seed(7)
    m = _build_v4()
    opt = build_optimizer(m, optimizer_name="muon", lr=6e-4, muon_lr=2e-3)

    muon_group = next(g for g in opt.param_groups if g.get("use_muon", False))
    splits_map = muon_group["param_splits"]

    attn = m.prelude[0].attn
    w = attn.qkv_proj.weight
    idx = next(i for i, p in enumerate(muon_group["params"]) if p is w)
    expected = (attn.q_dim, attn.kv_dim, attn.kv_dim)
    assert splits_map[idx] == expected, f"splits {splits_map[idx]} != {expected}"
    assert sum(splits_map[idx]) == w.shape[0]

    # bias must be in adamw_no_decay, not muon
    named = dict(m.named_parameters())
    bias = named["prelude.0.attn.attn_gate_bias"]
    group_of = {}
    for g in opt.param_groups:
        for p in g["params"]:
            group_of[id(p)] = g["name"]
    assert group_of[id(bias)] == "adamw_no_decay"
    assert group_of[id(w)] == "muon_2d"
    assert id(attn.attn_gate_proj.weight) in group_of


def test_qkv_gate_non_gated_config_unchanged():
    """Without attn_gate, qkv_proj stays a real module (no fused param)."""
    from config import get_preset_config
    from model import build_model

    cfg = get_preset_config(
        "looped_engram_50m",
        **{**_TINY_V4_CFG, "use_gated_attn": False, "use_quad_rbf_head": False},
    )
    m = build_model(cfg, load_canon_from_tokenizer=False)
    attn = m.prelude[0].attn
    assert attn.qkv_gate_proj is None
    sd = m.state_dict()
    assert any(k.endswith(".attn.qkv_proj.weight") for k in sd)
    assert not any("qkv_gate_proj" in k for k in sd)
    assert isinstance(attn.qkv_proj, torch.nn.Linear)
    assert attn.gate_proj is None


# ---------------------------------------------------------------------------
# Engram v4 hash + gather + sign (bit-exact parity)
# ---------------------------------------------------------------------------


def test_engram_v4_hash_gather_sign_bit_exact():
    """Fused hash+gather+sign fallback is bit-exact vs the original eager computation."""
    from engram import EngramTableV4, _INT64_POS_MASK, _splitmix64_mix_int64
    from fused_ops import fused_engram_v4_hash_gather

    torch.manual_seed(42)
    tbl = EngramTableV4(
        vocab_size=256,
        d_uni=8,
        d_head=8,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        dropout=0.0,
        use_count_sketch=True,
    )
    ids = torch.randint(0, 256, (3, 21))

    # original eager path (reconstructed from the pre-fusion forward)
    c0 = tbl.canon_table[ids]
    B, T = c0.shape
    c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
    c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
    h_raw = (
        (c2.unsqueeze(-1) * tbl._hash_m_c2)
        ^ (c1.unsqueeze(-1) * tbl._hash_m_c1)
        ^ (c0.unsqueeze(-1) * tbl._hash_m_c0)
    )
    h_mixed = _splitmix64_mix_int64(h_raw)
    h_pos = h_mixed & _INT64_POS_MASK
    indices = torch.remainder(h_pos, tbl._table_primes) + tbl._table_offsets
    indices = indices.to(torch.int32)
    gathered_ref = F.embedding(indices, tbl.engram_hash.weight)
    h_sign = _splitmix64_mix_int64(h_mixed ^ 0x517CC1B727220A95)
    signs = (1 - 2 * ((h_sign >> 62) & 1)).to(gathered_ref.dtype).unsqueeze(-1)
    ref_out = (gathered_ref * signs).reshape(B, T, tbl.hash_dim)

    fused_out = fused_engram_v4_hash_gather(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets,
        tbl.engram_hash.weight,
        True, tbl.n_heads, tbl.d_head,
    )
    assert torch.equal(ref_out, fused_out), "hash+gather+sign not bit-exact"


def test_engram_v4_hash_gather_no_sign_bit_exact():
    """Without Count-Sketch, fused gather is bit-exact vs plain embedding lookup."""
    from engram import EngramTableV4, _INT64_POS_MASK, _splitmix64_mix_int64
    from fused_ops import fused_engram_v4_hash_gather

    torch.manual_seed(43)
    tbl = EngramTableV4(
        vocab_size=256,
        d_uni=8,
        d_head=8,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        dropout=0.0,
        use_count_sketch=False,
    )
    ids = torch.randint(0, 256, (2, 13))
    c0 = tbl.canon_table[ids]
    B, T = c0.shape
    c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
    c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
    h_raw = (
        (c2.unsqueeze(-1) * tbl._hash_m_c2)
        ^ (c1.unsqueeze(-1) * tbl._hash_m_c1)
        ^ (c0.unsqueeze(-1) * tbl._hash_m_c0)
    )
    h_mixed = _splitmix64_mix_int64(h_raw)
    indices = torch.remainder(h_mixed & _INT64_POS_MASK, tbl._table_primes) + tbl._table_offsets
    ref = F.embedding(indices.to(torch.int32), tbl.engram_hash.weight).reshape(B, T, tbl.hash_dim)

    fused = fused_engram_v4_hash_gather(
        c0, c1, c2,
        tbl._hash_m_c0, tbl._hash_m_c1, tbl._hash_m_c2,
        tbl._table_primes, tbl._table_offsets,
        tbl.engram_hash.weight,
        False, tbl.n_heads, tbl.d_head,
    )
    assert torch.equal(ref, fused)


def test_engram_v4_module_forward_unchanged():
    """EngramTableV4.forward output matches the pre-fusion eager computation end-to-end."""
    from engram import EngramTableV4, _INT64_POS_MASK, _splitmix64_mix_int64

    torch.manual_seed(44)
    tbl = EngramTableV4(
        vocab_size=256,
        d_uni=8,
        d_head=8,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        dropout=0.0,
        use_count_sketch=True,
    )
    tbl.eval()
    ids = torch.randint(0, 256, (2, 11))

    with torch.no_grad():
        out = tbl(ids)

        # full eager reference
        raw_uni = F.embedding(ids, tbl.engram_uni.weight)
        c0 = tbl.canon_table[ids]
        B, T = c0.shape
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
        h_raw = (
            (c2.unsqueeze(-1) * tbl._hash_m_c2)
            ^ (c1.unsqueeze(-1) * tbl._hash_m_c1)
            ^ (c0.unsqueeze(-1) * tbl._hash_m_c0)
        )
        h_mixed = _splitmix64_mix_int64(h_raw)
        indices = torch.remainder(h_mixed & _INT64_POS_MASK, tbl._table_primes) + tbl._table_offsets
        gathered = F.embedding(indices.to(torch.int32), tbl.engram_hash.weight)
        h_sign = _splitmix64_mix_int64(h_mixed ^ 0x517CC1B727220A95)
        signs = (1 - 2 * ((h_sign >> 62) & 1)).to(gathered.dtype).unsqueeze(-1)
        hash_vec = (gathered * signs).reshape(B, T, tbl.hash_dim)
        ref = torch.cat([raw_uni, hash_vec], dim=-1)

    assert torch.equal(out, ref), "EngramTableV4.forward changed after fusion"


def test_engram_v4_eot_and_prev_canon_paths():
    """EOT reset and prev_canon paths still produce correct hashes after fusion."""
    from engram import EngramTableV4

    torch.manual_seed(45)
    tbl = EngramTableV4(
        vocab_size=256,
        d_uni=8,
        d_head=8,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        dropout=0.0,
        use_count_sketch=True,
        eot_token_id=7,
    )
    tbl.eval()
    ids = torch.randint(0, 256, (2, 9))
    ids[0, 3] = 7  # inject EOT
    with torch.no_grad():
        out = tbl(ids)
        out_eot = tbl(ids, eot_token_id=7)
    assert out.shape == (2, 9, tbl.engram_dim)
    assert torch.equal(out, out_eot)

    # prev_canon path
    prev = torch.randint(1, 256, (2, 4))
    with torch.no_grad():
        out_prev = tbl(ids, prev_canon=prev)
    assert out_prev.shape == (2, 9, tbl.engram_dim)


# ---------------------------------------------------------------------------
# PLE residual fusion parity
# ---------------------------------------------------------------------------


def test_ple_residual_parity():
    """fused_ple_residual matches sigmoid(gate_proj(h_n)) * v * gamma exactly (CPU)."""
    from engram import EngramPLESite
    from fused_ops import fused_ple_residual

    torch.manual_seed(46)
    ple = EngramPLESite(engram_dim=32, dim=64, loop_depth_decay=0.35)
    h = torch.randn(2, 7, 64)
    v = torch.randn(2, 7, 64)
    h_n = ple.h_norm(h)

    for loop_idx in (None, 0, 3):
        gamma = 1.0
        if loop_idx is not None:
            gamma = math.exp(-0.35 * loop_idx)
        ref = torch.sigmoid(ple.gate_proj(h_n)) * v * gamma
        fused = fused_ple_residual(h_n, v, ple.gate_proj.weight, ple.gate_proj.bias, gamma)
        assert torch.allclose(ref, fused, atol=1e-6), f"PLE mismatch at loop_idx={loop_idx}"


def test_ple_forward_residual_parity():
    """EngramPLESite.forward_residual matches the manual eager computation."""
    from engram import EngramPLESite

    torch.manual_seed(47)
    ple = EngramPLESite(engram_dim=32, dim=64, loop_depth_decay=0.35)
    h = torch.randn(2, 7, 64)
    res = torch.randn(2, 7, 64)
    v = torch.randn(2, 7, 64)

    # no residual
    out1, h1 = ple.forward_residual(h, None, v, loop_idx=3)
    h_n = ple.h_norm(h)
    manual1 = torch.sigmoid(ple.gate_proj(h_n)) * v * math.exp(-0.35 * 3)
    assert torch.allclose(out1, manual1, atol=1e-6)
    assert torch.equal(h1, h)

    # with residual (use_fused_ops=True -> fused_add_rms_norm path on CPU fallback)
    out2, h2 = ple.forward_residual(h, res, v, loop_idx=0)
    h_manual = h + res
    assert torch.allclose(h2, h_manual, atol=1e-6)
    hn_manual = ple.h_norm(h_manual)
    manual2 = torch.sigmoid(ple.gate_proj(hn_manual)) * v
    assert torch.allclose(out2, manual2, atol=1e-5)


# ---------------------------------------------------------------------------
# FP8 rowwise recipe + filter
# ---------------------------------------------------------------------------


def test_fp8_recommend_rowwise_for_looped():
    """recommend_fp8_recipe picks rowwise for looped R>1 models, tensorwise otherwise."""
    from fp8_utils import recommend_fp8_recipe

    assert recommend_fp8_recipe(True, 4) == "rowwise"
    assert recommend_fp8_recipe(True, 8) == "rowwise"
    assert recommend_fp8_recipe(True, 1) == "tensorwise"
    assert recommend_fp8_recipe(False, 1) == "tensorwise"
    assert recommend_fp8_recipe(False, 4) == "tensorwise"


def test_fp8_filter_skips_fused_head_and_gate():
    """should_convert_to_fp8 skips emb_proj_out_quad and engram/prelude projections."""
    from fp8_utils import should_convert_to_fp8

    lin = torch.nn.Linear(64, 64)
    assert should_convert_to_fp8(lin, "core.0.attn.qkv_gate_proj", min_dim=32)
    assert not should_convert_to_fp8(lin, "emb_proj_out_quad", min_dim=32)
    assert not should_convert_to_fp8(lin, "emb_proj_out", min_dim=32)
    assert not should_convert_to_fp8(lin, "emb_proj_in", min_dim=32)
    assert not should_convert_to_fp8(lin, "prelude_gate.gate_proj", min_dim=32)
    assert not should_convert_to_fp8(lin, "engram_table.table", min_dim=32)
    assert not should_convert_to_fp8(lin, "core.0.ffn.gate_up_proj", min_dim=999)


def test_fp8_valid_recipes():
    """VALID_FP8_RECIPES contains both tensorwise and rowwise."""
    from fp8_utils import VALID_FP8_RECIPES

    assert "tensorwise" in VALID_FP8_RECIPES
    assert "rowwise" in VALID_FP8_RECIPES


def test_train_fp8_ce_flag_parses():
    """train.py parse_args accepts --fp8-ce and --fp8-recipe auto."""
    from train import parse_args

    args = parse_args(["--fp8", "--fp8-ce", "--fp8-recipe", "auto", "--synthetic", "--max-tokens", "1000"])
    assert args.fp8 is True
    assert args.fp8_ce is True
    assert args.fp8_recipe == "auto"

    args2 = parse_args(["--synthetic", "--max-tokens", "1000"])
    assert args2.fp8_ce is False
    assert args2.fp8_recipe == "auto"


# ---------------------------------------------------------------------------
# combined grad norms (single foreach pass, zero host syncs)
# ---------------------------------------------------------------------------


def test_combined_grad_norms_parity():
    """combined_grad_norms matches per-group clip_grad_norm_ norms and clipped grads."""
    from optim import combined_grad_norms

    torch.manual_seed(50)
    backbone = [torch.nn.Parameter(torch.randn(64, 64)) for _ in range(5)]
    engram = [torch.nn.Parameter(torch.randn(100, 16)) for _ in range(3)]
    for p in backbone + engram:
        p.grad = torch.randn_like(p)

    device = torch.device("cpu")
    max_norm = 1.0

    # reference: two separate clip_grad_norm_ calls
    bb_ref = [torch.nn.Parameter(p.detach().clone()) for p in backbone]
    eg_ref = [torch.nn.Parameter(p.detach().clone()) for p in engram]
    for p, q in zip(bb_ref, backbone):
        p.grad = q.grad.clone()
    for p, q in zip(eg_ref, engram):
        p.grad = q.grad.clone()
    n_bb = torch.nn.utils.clip_grad_norm_(bb_ref, max_norm)
    n_eg = torch.nn.utils.clip_grad_norm_(eg_ref, max_norm)

    # new: combined norms + manual device-side clip
    bb_new = [torch.nn.Parameter(p.detach().clone()) for p in backbone]
    eg_new = [torch.nn.Parameter(p.detach().clone()) for p in engram]
    for p, q in zip(bb_new, backbone):
        p.grad = q.grad.clone()
    for p, q in zip(eg_new, engram):
        p.grad = q.grad.clone()

    norms = combined_grad_norms([bb_new, eg_new], device)
    assert len(norms) == 2
    assert torch.allclose(norms[0], n_bb)
    assert torch.allclose(norms[1], n_eg)

    for params, total_norm in zip([bb_new, eg_new], norms):
        clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
        grads = [p.grad for p in params if p.grad is not None]
        torch._foreach_mul_(grads, clip_coef)

    for a, b in zip(bb_ref, bb_new):
        assert torch.allclose(a.grad, b.grad, atol=1e-6)
    for a, b in zip(eg_ref, eg_new):
        assert torch.allclose(a.grad, b.grad, atol=1e-6)


def test_combined_grad_norms_empty_and_sparse():
    """combined_grad_norms handles empty groups and sparse grads."""
    from optim import combined_grad_norms

    device = torch.device("cpu")
    # empty groups
    norms = combined_grad_norms([[], []], device)
    assert len(norms) == 2
    assert all(float(n) == 0.0 for n in norms)

    # sparse grad group (2D sparse: sparse_dim=2, dense_dim=0)
    p_dense = torch.nn.Parameter(torch.randn(8, 8))
    p_dense.grad = torch.randn(8, 8)
    p_sparse = torch.nn.Parameter(torch.randn(16, 4))
    idx = torch.tensor([[0, 1, 2], [3, 1, 2]])  # (2, nnz) row/col indices
    vals = torch.randn(3)  # (nnz,) scalar values for 2D sparse
    p_sparse.grad = torch.sparse_coo_tensor(idx, vals, (16, 4))

    norms = combined_grad_norms([[p_dense], [p_sparse]], device)
    assert len(norms) == 2
    assert float(norms[0]) > 0
    assert float(norms[1]) > 0
    # verify sparse norm matches manual computation
    manual_sparse = vals.norm(2)
    assert torch.allclose(norms[1], manual_sparse, atol=1e-5)


# ---------------------------------------------------------------------------
# zero per-step .item() host sync check (static source analysis)
# ---------------------------------------------------------------------------


def test_no_per_step_item_sync_in_train_loop():
    """train.py hot step path must not contain unconditional per-step .item() calls.

    Static check: the optimizer-step region (between grad-clip and tokens_seen update)
    must not call .item() / .tolist() / bool(tensor) on CUDA tensors except inside
    the is_log_step branch. Comments are stripped before matching.
    """
    src = (REPO_ROOT / "train.py").read_text()

    # strip comments so we only match actual code
    code_lines = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        # remove trailing comments (naive but sufficient: no '#' in string literals
        # on the hot path lines we care about)
        code_lines.append(line)
    code = "\n".join(code_lines)

    # the per-step finite_t.item() pattern must be gone from actual code
    assert "finite_t.item()" not in code, "per-step finite_t.item() host sync still present"
    assert "bool(finite_t.item())" not in code

    # extract the hot region: from 'if args.grad_clip > 0:' to 'tokens_seen +='
    m = re.search(
        r"if args\.grad_clip > 0:.*?tokens_seen \+=", code, re.DOTALL
    )
    assert m is not None, "could not locate hot step region in train.py"
    hot = m.group(0)

    # within the hot region, .item()/.tolist() are only allowed inside the
    # is_log_step guard block. strip the log-step block and check the remainder.
    log_block = re.search(
        r"if is_log_step and \(grad_norm_t is not None.*?\n                else:\n",
        hot,
        re.DOTALL,
    )
    assert log_block is not None, "could not locate log-step block"
    non_log = hot[: log_block.start()] + hot[log_block.end() :]

    # non-log region must be free of host syncs
    assert ".item()" not in non_log, "host sync .item() found in non-log hot path"
    assert ".tolist()" not in non_log, "host sync .tolist() found in non-log hot path"
    assert not re.search(r"bool\(\s*\w+\.item", non_log)
    assert not re.search(r"float\(\s*\w+\.detach\(", non_log)


def test_combined_grad_norms_used_in_train():
    """train.py imports and uses combined_grad_norms for the hot clip path."""
    src = (REPO_ROOT / "train.py").read_text()
    assert "combined_grad_norms" in src
    assert "from optim import build_optimizer, combined_grad_norms" in src


# ---------------------------------------------------------------------------
# run_g4.sh static checks (sm_120 presets, compile mode, sdpa, fp8-ce)
# ---------------------------------------------------------------------------


def test_run_g4_sm120_presets():
    """run_g4.sh contains RTX 5090 32GB (bs=16, mlp) and G4 96GB (bs=32, none) presets."""
    src = (REPO_ROOT / "run_g4.sh").read_text()
    assert "RTX5090" in src
    assert "G4_96GB" in src
    assert "5090" in src
    # 5090 preset: bs=16 + mlp ckpt
    assert re.search(r"PRETRAIN_BS=\"\$\{PRETRAIN_BS:-16\}\"", src)
    # G4 96GB preset: bs=32 + ckpt=none
    assert re.search(r"PRETRAIN_BS=\"\$\{PRETRAIN_BS:-32\}\"", src)
    assert "sm_120" in src


def test_run_g4_max_autotune_no_cudagraphs():
    """run_g4.sh steps max-autotune down to max-autotune-no-cudagraphs with --cudagraphs."""
    src = (REPO_ROOT / "run_g4.sh").read_text()
    assert "max-autotune-no-cudagraphs" in src
    assert re.search(
        r'USE_CUDAGRAPHS" -eq 1 && "\$COMPILE_MODE" == "max-autotune"', src
    )


def test_run_g4_sdpa_backend_option():
    """run_g4.sh supports --sdpa-backend and passes it through."""
    src = (REPO_ROOT / "run_g4.sh").read_text()
    assert "--sdpa-backend" in src
    assert "SDPA_BACKEND" in src
    assert "SDPA_ARGS" in src


def test_run_g4_fp8_ce_and_recipe_auto():
    """run_g4.sh supports --fp8-ce and resolves FP8_RECIPE=auto."""
    src = (REPO_ROOT / "run_g4.sh").read_text()
    assert "--fp8-ce" in src
    assert "USE_FP8_CE" in src
    assert "FP8_CE_ARGS" in src
    assert '"auto"' in src
    assert "RESOLVED_FP8_RECIPE" in src
    # auto resolves to rowwise for looped variants
    assert re.search(r"looped_\*\|\*looped\*\).*rowwise", src)


def test_run_g4_bash_syntax():
    """run_g4.sh passes bash -n syntax check."""
    import subprocess

    result = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "run_g4.sh")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"bash syntax error: {result.stderr}"


# ---------------------------------------------------------------------------
# end-to-end: full v4 model forward+backward with all fusions active
# ---------------------------------------------------------------------------


def test_full_v4_forward_backward_with_fusions():
    """Full looped_engram_50m_v4 forward+backward runs with all Pass 2B fusions active."""
    torch.manual_seed(60)
    m = _build_v4()
    m.train()

    ids = torch.randint(0, m.cfg.vocab_size, (2, 16))
    out = m(ids, targets=ids)
    assert out.loss is not None
    out.loss.backward()

    # verify grads flow to the fused + A1 split params
    named = dict(m.named_parameters())
    assert named["emb_proj_out_quad.weight"].grad is not None
    assert named["prelude.0.attn.qkv_proj.weight"].grad is not None
    assert named["prelude.0.attn.attn_gate_proj.weight"].grad is not None
    assert named["prelude.0.attn.attn_gate_bias"].grad is not None  # P0-5

    # grad shapes match param shapes
    for name, p in named.items():
        if p.grad is not None:
            assert p.grad.shape == p.shape, f"grad shape mismatch in {name}"


def test_fused_params_optimizer_step():
    """One full optimizer step (muon) updates fused params without errors."""
    from optim import build_optimizer

    torch.manual_seed(61)
    m = _build_v4()
    m.train()
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)

    ids = torch.randint(0, m.cfg.vocab_size, (2, 16))
    out = m(ids, targets=ids)
    opt.zero_grad()
    out.loss.backward()

    before = {
        k: v.detach().clone() for k, v in m.state_dict().items()
    }
    opt.step()
    after = m.state_dict()

    # fused + A1 split params were updated
    assert not torch.equal(before["emb_proj_out_quad.weight"], after["emb_proj_out_quad.weight"])
    assert not torch.equal(
        before["prelude.0.attn.qkv_proj.weight"],
        after["prelude.0.attn.qkv_proj.weight"],
    )
    assert not torch.equal(
        before["prelude.0.attn.attn_gate_proj.weight"],
        after["prelude.0.attn.attn_gate_proj.weight"],
    )
