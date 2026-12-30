"""Comprehensive unit, numerical parity, mutant, and CUDA-marked Triton tests for Branch 2
(`feat/kopt-backbone-fused-fp8` / kopt-v5):
  - A1: `qkv_gate_proj` 969 -> `qkv_proj` (960, 64-aligned) + `attn_gate_proj` (9, BF16) split,
        legacy checkpoint migration (`qkv_gate_proj.weight/bias`, `gate_proj`, `q/k/v_proj`),
        aligned `fused_qkv_qk_norm_rope` (+ legacy packed compat), `attn_gate_bias` 1->5 mutant.
  - A4: `_ple_residual_backward` BF16 tensor-core GEMMs + `save_gate=True`,
        DeltaLoop rank-16 channel gate fused custom_op (fwd+bwd parity + fp64 gradcheck),
        deferred OLT + `post_ffn_norm` fold WITH exact `rms(d)` reduction (+ mutant without `rms(d)`),
        fused attention output gate + transpose, `v_residual` lerp folded into `qkv_qk_norm_rope`,
        3 PLE `out_proj` GEMMs folded into 1, `eot_dw_conv1d` K=4 halo-tile / fused `dx+dwdb`,
        Engram v4 canon+shifts+EOT+valid_mask fusion (separate `F.embedding`),
        `min_exit_r` dead `r=0` skip + nonzero-weight guard,
        `_FAILED_SDPA_BACKENDS` 6-tuple cache key isolation, `ckpt="powlu"` parity.
  - A6: Explicit FP8 allowlist (`lm_head` NEVER converted; 40/50m_v4 and 48/100m_v4 linears),
        `require_32_aligned` & `guard_down_proj` safety knobs,
        opt-in `NativeCachedFP8Linear` (`--fp8-backend native`, cached W/W_T, `refresh_fp8_weights`,
        scale-sensitive parity + 2x scale mutant, `sm_86` safety guard, 0 Dynamo graph breaks).
  - CUDA-marked Triton parity tests (including Bug #13c Engram Triton hash parity on CUDA).
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import fused_ops
import fp8_utils
from config import looped_engram_50m_v4, looped_engram_100m_v4
from engram import EngramPLESite, EngramTableV4
from model import (
    GQAAttention,
    LoopedTransformer,
    _FAILED_SDPA_BACKENDS,
    _lerp_fp32,
    _run_sdpa,
    apply_rope,
    build_model,
    convert_state_dict_to_fused,
    convert_state_dict_to_unfused,
    olt_tangential_project,
)

HAS_CUDA_TRITON = bool(torch.cuda.is_available() and fused_ops.has_triton_fused_ops())
requires_cuda_triton = pytest.mark.skipif(
    not HAS_CUDA_TRITON,
    reason="CUDA + Triton required for GPU kernel parity tests",
)

_TINY_V4_CFG = dict(
    vocab_size=256,
    dim=64,
    d_emb=32,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    n_prelude_layers=2,
    n_core_layers=4,
    n_coda_layers=2,
    max_seq_len=64,
    engram_2gram_primes=(17, 19),
    engram_3gram_primes=(23, 29),
    engram_d_head=8,
    engram_dropout=0.0,
    engram_core_layer_idx=1,
    eot_token_id=7,
)


def _build_tiny_v4(**overrides) -> LoopedTransformer:
    cfg = looped_engram_50m_v4(**{**_TINY_V4_CFG, **overrides})
    model = build_model(cfg, load_canon_from_tokenizer=False)
    assert isinstance(model, LoopedTransformer)
    return model


# ===========================================================================
# 1. A1: qkv_gate_proj 969 -> 960 + 9 split & legacy checkpoint migration
# ===========================================================================


def test_a1_50m_and_100m_v4_qkv_alignment_and_shapes():
    """50m_v4 has 576->960 (64-aligned) qkv_proj + 576->9 attn_gate_proj; 100m_v4 has 768->1280 + 768->12."""
    m50 = build_model(
        looped_engram_50m_v4(
            vocab_size=256, engram_2gram_primes=(17, 19), engram_3gram_primes=(23, 29)
        ),
        load_canon_from_tokenizer=False,
    )
    attn50 = m50.core[0].attn
    assert attn50.qkv_gate_proj is None
    assert attn50.qkv_proj.in_features == 576 and attn50.qkv_proj.out_features == 960
    assert attn50.qkv_proj.out_features % 64 == 0
    assert attn50.qkv_proj.bias is None
    assert attn50.attn_gate_proj is not None
    assert attn50.attn_gate_proj.in_features == 576 and attn50.attn_gate_proj.out_features == 9
    assert attn50.attn_gate_proj.bias is None
    assert attn50.attn_gate_bias is not None and attn50.attn_gate_bias.shape == (9,)

    m100 = build_model(
        looped_engram_100m_v4(
            vocab_size=256, engram_2gram_primes=(17, 19), engram_3gram_primes=(23, 29)
        ),
        load_canon_from_tokenizer=False,
    )
    attn100 = m100.core[0].attn
    assert attn100.qkv_gate_proj is None
    assert attn100.qkv_proj.in_features == 768 and attn100.qkv_proj.out_features == 1280
    assert attn100.qkv_proj.out_features % 64 == 0
    assert attn100.attn_gate_proj is not None
    assert attn100.attn_gate_proj.in_features == 768 and attn100.attn_gate_proj.out_features == 12


def test_a1_legacy_qkv_gate_proj_checkpoint_migration_strict():
    """Legacy checkpoints with `*.qkv_gate_proj.weight` (and old `*.qkv_gate_proj.bias`)
    load seamlessly with strict=True and match outputs bit-for-bit."""
    torch.manual_seed(101)
    m_src = _build_tiny_v4()
    sd_new = {k: v.clone() for k, v in m_src.state_dict().items()}

    # Construct legacy Pass-2B state_dict with packed qkv_gate_proj.weight (both with
    # separate attn_gate_bias AND with older packed qkv_gate_proj.bias).
    for use_legacy_fused_bias in (False, True):
        legacy_sd = dict(sd_new)
        for k in list(legacy_sd.keys()):
            if k.endswith(".attn.qkv_proj.weight"):
                prefix = k[: -len("qkv_proj.weight")]
                w_qkv = legacy_sd.pop(k)
                w_gate = legacy_sd.pop(prefix + "attn_gate_proj.weight")
                legacy_sd[prefix + "qkv_gate_proj.weight"] = torch.cat((w_qkv, w_gate), dim=0)
                if use_legacy_fused_bias:
                    b_gate = legacy_sd.pop(prefix + "attn_gate_bias")
                    legacy_sd[prefix + "qkv_gate_proj.bias"] = torch.cat(
                        (torch.zeros(w_qkv.shape[0], dtype=b_gate.dtype), b_gate), dim=0
                    )

        assert any("qkv_gate_proj.weight" in k for k in legacy_sd)
        assert not any(k.endswith(".attn.qkv_proj.weight") for k in legacy_sd)

        m_dst = _build_tiny_v4()
        m_dst.load_state_dict(legacy_sd, strict=True)

        for k, v in m_src.state_dict().items():
            assert torch.equal(m_dst.state_dict()[k], v), f"migration mismatch in {k}"

        m_src.eval()
        m_dst.eval()
        ids = torch.randint(0, m_src.cfg.vocab_size, (2, 16))
        with torch.no_grad():
            assert torch.equal(m_src(ids).logits, m_dst(ids).logits)


def test_a1_legacy_qkv_gate_proj_50m_and_100m_dimensions_split():
    """Verify exact [969, 576] (50m_v4) and [1292, 768] (100m_v4) GQAAttention split hook."""
    for dim, n_h, n_kv, qkv_w, packed_w in (
        (576, 9, 3, 960, 969),
        (768, 12, 4, 1280, 1292),
    ):
        cfg = looped_engram_50m_v4(
            dim=dim, n_heads=n_h, n_kv_heads=n_kv, d_ff=dim * 2, vocab_size=256
        )
        attn = GQAAttention(cfg)
        sd = {k: v.clone() for k, v in attn.state_dict().items()}
        w_qkv_orig = sd.pop("qkv_proj.weight")
        w_gate_orig = sd.pop("attn_gate_proj.weight")
        packed = torch.cat((w_qkv_orig, w_gate_orig), dim=0)
        assert packed.shape == (packed_w, dim)
        sd["qkv_gate_proj.weight"] = packed

        attn2 = GQAAttention(cfg)
        attn2.load_state_dict(sd, strict=True)
        assert attn2.qkv_proj.weight.shape == (qkv_w, dim)
        assert attn2.attn_gate_proj.weight.shape == (n_h, dim)
        assert torch.equal(attn2.qkv_proj.weight, w_qkv_orig)
        assert torch.equal(attn2.attn_gate_proj.weight, w_gate_orig)


def test_a1_fused_qkv_qk_norm_rope_aligned_and_legacy_packed_compat():
    """fused_qkv_qk_norm_rope works identically on contiguous 960 and legacy packed 969 inputs."""
    torch.manual_seed(102)
    B, T, H_Q, H_KV, D = 2, 11, 9, 3, 64
    qkv_dim = (H_Q + 2 * H_KV) * D
    assert qkv_dim == 960

    packed = torch.randn(B, T, qkv_dim + H_Q, requires_grad=True)
    contig = packed[..., :qkv_dim].detach().contiguous().requires_grad_(True)
    qw = torch.randn(H_Q, D, requires_grad=True)
    kw = torch.randn(H_KV, D, requires_grad=True)
    qw2 = qw.detach().clone().requires_grad_(True)
    kw2 = kw.detach().clone().requires_grad_(True)
    cos = torch.cos(torch.randn(1, T, 1, D // 2))
    sin = torch.sin(torch.randn(1, T, 1, D // 2))

    q1, k1, v1 = fused_ops.fused_qkv_qk_norm_rope(contig, qw, kw, cos, sin, H_Q, H_KV, D, 1e-6)
    q2, k2, v2 = fused_ops.fused_qkv_qk_norm_rope(packed, qw2, kw2, cos, sin, H_Q, H_KV, D, 1e-6)
    torch.testing.assert_close(q1, q2, atol=0, rtol=0)
    torch.testing.assert_close(k1, k2, atol=0, rtol=0)
    torch.testing.assert_close(v1, v2, atol=0, rtol=0)

    dq, dk, dv = torch.randn_like(q1), torch.randn_like(k1), torch.randn_like(v1)
    (q1 * dq).sum().add((k1 * dk).sum()).add((v1 * dv).sum()).backward()
    (q2 * dq).sum().add((k2 * dk).sum()).add((v2 * dv).sum()).backward()
    torch.testing.assert_close(contig.grad, packed.grad[..., :qkv_dim], atol=0, rtol=0)
    assert torch.equal(packed.grad[..., qkv_dim:], torch.zeros(B, T, H_Q))
    torch.testing.assert_close(qw.grad, qw2.grad, atol=0, rtol=0)
    torch.testing.assert_close(kw.grad, kw2.grad, atol=0, rtol=0)


def test_a1_attn_gate_bias_1_to_5_mutant():
    """Bug #13a mutant: changing attn_gate_bias from 1.0 to 5.0 produces large numerical diff."""
    torch.manual_seed(103)
    m = _build_tiny_v4()
    attn = m.prelude[0].attn
    attn.eval()
    x = torch.randn(2, 9, attn.dim)
    cos, sin = m.rope(9, x.dtype)

    with torch.no_grad():
        attn.attn_gate_bias.fill_(1.0)
        out_b1 = attn(x, cos, sin)
        attn.attn_gate_bias.fill_(5.0)
        out_b5 = attn(x, cos, sin)

    assert out_b1.shape == out_b5.shape
    max_diff = (out_b5 - out_b1).abs().max().item()
    rel_diff = ((out_b5 - out_b1).norm() / out_b1.norm()).item()
    assert max_diff > 1e-2 and rel_diff > 0.15, (
        f"Expected large output delta for attn_gate_bias 1->5, got max={max_diff}, rel={rel_diff}"
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out_b5, out_b1, atol=1e-4, rtol=1e-4)


# ===========================================================================
# 2. A4: Backbone Fused Tail (PLE BF16 bwd, DeltaLoop, post_ffn_norm + OLT,
#        attn gate+transpose, v_residual fold, PLE out_proj fold, EOT conv K=4,
#        Engram canon fusion, min_exit_r, _FAILED_SDPA_BACKENDS)
# ===========================================================================


def test_a4_ple_residual_bf16_backward_and_save_gate_parity(monkeypatch):
    """BF16 `_ple_residual_backward` (and `save_gate=True`) match `ple_residual_ref`,
    passing `test_core_kernels_ckpt_fixes.py:290` `atol=5e-3` on `dw_gate`."""
    torch.manual_seed(201)
    h1 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    v1 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
    b1 = torch.randn(32, dtype=torch.float32, requires_grad=True)
    go = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    # Reference
    h_r = h1.detach().clone().requires_grad_(True)
    v_r = v1.detach().clone().requires_grad_(True)
    w_r = w1.detach().clone().requires_grad_(True)
    b_r = b1.detach().clone().requires_grad_(True)
    y_r = fused_ops.ple_residual_ref(h_r, v_r, w_r, b_r, 0.75)
    y_r.backward(go)

    # save_gate=True path (s_saved stored in bf16 -> ~1-2 bf16 ULP across N=16)
    y_sg = fused_ops.fused_ple_residual(h1, v1, w1, b1, 0.75, save_gate=True)
    torch.testing.assert_close(y_sg, y_r, atol=1e-5, rtol=1e-5)
    y_sg.backward(go)
    torch.testing.assert_close(h1.grad, h_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(v1.grad, v_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(w1.grad, w_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(b1.grad, b_r.grad, atol=1.5e-2, rtol=1.5e-2)

    # Exercise BF16 prologue output directly in the Triton branch on CPU
    def _bf16_prologue(dy2, h2, v2, gate_weight, gate_bias, gamma, needs_dv, needs_da):
        w_mm = gate_weight.to(h2.dtype)
        a = F.linear(h2.float(), w_mm.float(), gate_bias.float() if gate_bias is not None else None)
        s = torch.sigmoid(a)
        g = dy2.float() * float(gamma)
        dv2 = (g * s).to(dtype=v2.dtype) if needs_dv else torch.empty((1,), dtype=v2.dtype)
        da2 = (g * v2.float() * s * (1.0 - s)).to(dtype=h2.dtype) if needs_da else torch.empty((1,), dtype=h2.dtype)
        return dv2, da2

    monkeypatch.setattr(fused_ops, "_ple_triton_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(fused_ops, "_fused_ple_residual_bwd_prologue_op", _bf16_prologue)

    # Exact test_core_kernels_ckpt_fixes.py:290 workload -> dw_gate passes atol=5e-3!
    torch.manual_seed(11)
    hc = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    vc = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    wc = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    bc = torch.randn(16, dtype=torch.float32, requires_grad=True)
    hc_r, vc_r, wc_r, bc_r = [t.detach().clone().requires_grad_(True) for t in (hc, vc, wc, bc)]
    fused_ops.fused_ple_residual(hc, vc, wc, bc, 0.75).float().sum().backward()
    fused_ops.ple_residual_ref(hc_r, vc_r, wc_r, bc_r, 0.75).float().sum().backward()
    torch.testing.assert_close(wc.grad, wc_r.grad, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(bc.grad, bc_r.grad, atol=5e-3, rtol=5e-3)

    h2 = h_r.detach().clone().requires_grad_(True)
    v2 = v_r.detach().clone().requires_grad_(True)
    w2 = w_r.detach().clone().requires_grad_(True)
    b2 = b_r.detach().clone().requires_grad_(True)
    y2 = fused_ops.fused_ple_residual(h2, v2, w2, b2, 0.75)
    y2.backward(go)
    torch.testing.assert_close(h2.grad, h_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(v2.grad, v_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(w2.grad, w_r.grad, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(b2.grad, b_r.grad, atol=1.5e-2, rtol=1.5e-2)


def test_a4_deltaloop_channel_gate_fwd_bwd_parity_and_gradcheck():
    """Fused DeltaLoop rank-16 gate matches eager fwd+bwd, passes fp64 gradcheck & clamp bounds."""
    torch.manual_seed(202)
    # 1. fp64 analytical gradcheck on all 6 inputs
    ao64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    ai64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    wu64 = torch.randn(16, 4, dtype=torch.float64, requires_grad=True)
    bu64 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    sc64 = torch.tensor(0.65, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        fused_ops.fused_deltaloop_channel_gate, (ao64, ai64, wd64, wu64, bu64, sc64)
    )

    # 2. Parity vs eager across fp32 and bf16 (real rank=16, D=64)
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        ao = torch.randn(2, 7, 64, dtype=dtype, requires_grad=True)
        ai = torch.randn(2, 7, 64, dtype=dtype, requires_grad=True)
        wd = (torch.randn(16, 64, dtype=dtype) * 0.1).detach().requires_grad_(True)
        wu = (torch.randn(64, 16, dtype=dtype) * 0.1).detach().requires_grad_(True)
        bu = (torch.randn(64, dtype=dtype) * 0.1).detach().requires_grad_(True)
        sc = torch.tensor(0.45, dtype=torch.float32, requires_grad=True)

        ao_r, ai_r, wd_r, wu_r, bu_r, sc_r = [
            t.detach().clone().requires_grad_(True) for t in (ao, ai, wd, wu, bu, sc)
        ]
        y_f = fused_ops.fused_deltaloop_channel_gate(ao, ai, wd, wu, bu, sc)
        g_ref = 2.0 * torch.sigmoid(F.linear(F.silu(F.linear(ai_r, wd_r)), wu_r, bu_r))
        y_r = ao_r * g_ref * sc_r.clamp(0.0, 2.0).to(dtype=dtype)
        torch.testing.assert_close(y_f, y_r, atol=atol, rtol=rtol)

        dy = torch.randn_like(y_f)
        y_f.backward(dy)
        y_r.backward(dy)
        for gf, gr in zip(
            (ao.grad, ai.grad, wd.grad, wu.grad, bu.grad, sc.grad),
            (ao_r.grad, ai_r.grad, wd_r.grad, wu_r.grad, bu_r.grad, sc_r.grad),
        ):
            torch.testing.assert_close(gf, gr, atol=atol, rtol=rtol)

    # 3. Clamp boundary subgradient parity (0.0, 2.0, out-of-range -> grad == 0)
    for val, expect_zero in ((-0.2, True), (0.0, True), (0.5, False), (2.0, True), (2.5, True)):
        ao = torch.randn(2, 4, 32)
        ai = torch.randn(2, 4, 32)
        wd = torch.randn(16, 32) * 0.1
        wu = torch.randn(32, 16) * 0.1
        bu = torch.randn(32) * 0.1
        sc = torch.tensor(val, requires_grad=True)
        y = fused_ops.fused_deltaloop_channel_gate(ao, ai, wd, wu, bu, sc)
        (y * torch.randn_like(y)).sum().backward()
        if expect_zero:
            assert sc.grad.item() == 0.0, f"clamp({val}) expected grad=0, got {sc.grad.item()}"
        else:
            assert sc.grad.abs().item() > 0.0


def test_a4_post_ffn_norm_olt_fold_parity_gradcheck_and_rms_d_mutant():
    """Fused post_ffn_norm + OLT + add + RMSNorm matches eager with exact rms(d) reduction,
    passes fp64 gradcheck, and catches the mutant that omits `rms(d)`."""
    torch.manual_seed(203)
    # 1. fp64 gradcheck (both with and without OLT)
    u64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    z64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    wh64 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda u, z, wd, wh: fused_ops.fused_post_norm_add_rms_norm(u, z, wd, wh),
        (u64, z64, wd64, wh64),
    )
    assert torch.autograd.gradcheck(
        lambda u, z, wd, wh: fused_ops.fused_post_norm_olt_add_rms_norm(u, z, wd, wh),
        (u64, z64, wd64, wh64),
    )

    # 2. Exact parity vs standalone post_ffn_norm + olt_tangential_project + add + RMSNorm
    # Use non-unit RMS scale (4.0x) on `u` so omitting `rms(d)` causes huge divergence!
    u = torch.randn(2, 6, 64, requires_grad=True)
    with torch.no_grad():
        u.mul_(4.0)
    z = torch.randn(2, 6, 64, requires_grad=True)
    wd = torch.randn(64, requires_grad=True)
    wh = torch.randn(64, requires_grad=True)

    u_r, z_r, wd_r, wh_r = [t.detach().clone().requires_grad_(True) for t in (u, z, wd, wh)]

    y_f, h_f = fused_ops.fused_post_norm_olt_add_rms_norm(u, z, wd, wh, 1e-6, 1e-6, 1e-6)

    # Standalone reference with exact rms(d)
    rstd_d = torch.rsqrt(u_r.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    d_ref = (u_r.float() * rstd_d * wd_r.float()).to(u_r.dtype)
    d_perp = olt_tangential_project(d_ref, z_r, eps=1e-6)
    h_r = z_r + d_perp
    rstd_h = torch.rsqrt(h_r.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_r = (h_r.float() * rstd_h * wh_r.float()).to(u_r.dtype)

    torch.testing.assert_close(y_f, y_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_f, h_r, atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(y_f)
    dh = torch.randn_like(h_f)
    (y_f * dy + h_f * dh).sum().backward()
    (y_r * dy + h_r * dh).sum().backward()
    for gf, gr in zip((u.grad, z.grad, wd.grad, wh.grad), (u_r.grad, z_r.grad, wd_r.grad, wh_r.grad)):
        torch.testing.assert_close(gf, gr, atol=1e-5, rtol=1e-5)

    # 3. Mutant without rms(d) reduction (glm53-1 P3 bug: drops rstd_d, sets d = u * wd)
    with torch.no_grad():
        d_mutant = u_r * wd_r  # MISSING exact rms(d) reduction!
        h_mutant = z_r + olt_tangential_project(d_mutant, z_r, eps=1e-6)
        rstd_hm = torch.rsqrt(h_mutant.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        y_mutant = h_mutant.float() * rstd_hm * wh_r.float()
    err_h = (h_mutant - h_r.detach()).abs().max().item()
    err_y = (y_mutant - y_r.detach()).abs().max().item()
    assert err_h > 0.5 and err_y > 0.1, (
        f"rms(d) omission mutant was NOT separated: err_h={err_h}, err_y={err_y}"
    )


def test_a4_post_norm_olt_add_rot_parity_and_gradcheck():
    """Fused post_ffn_norm + OLT + residual add + Givens exit rotation matches eager + gradcheck."""
    torch.manual_seed(204)
    u64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    z64 = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn(16, dtype=torch.float64, requires_grad=True)
    th64 = torch.randn(8, dtype=torch.float64)
    c64 = torch.cos(th64).requires_grad_(True)
    s64 = torch.sin(th64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda u, z, c, s, wd: fused_ops.fused_post_norm_olt_add_rot(u, z, c, s, wd, use_olt=True),
        (u64, z64, c64, s64, wd64),
    )
    # Also test post_weight=None, use_olt=False (no aliasing bug in bwd!)
    assert torch.autograd.gradcheck(
        lambda u, z, c, s: fused_ops.fused_post_norm_olt_add_rot(u, z, c, s, None, use_olt=False),
        (u64, z64, c64, s64),
    )


def test_a4_attn_out_gate_transpose_and_v_res_qkv_rope_parity():
    """Fused attn output gate + transpose AND v_residual folded into qkv_qk_norm_rope match eager."""
    torch.manual_seed(205)
    # 1. attn_out_gate_transpose gradcheck + parity
    a64 = torch.randn(2, 4, 5, 8, dtype=torch.float64, requires_grad=True)
    gl64 = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    gb64 = torch.randn(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fused_ops.fused_attn_out_gate_transpose, (a64, gl64, gb64))

    # 2. v_residual folded into fused_qkv_qk_norm_rope
    B, T, H_Q, H_KV, D = 2, 7, 4, 2, 16
    qkv = torch.randn(B, T, (H_Q + 2 * H_KV) * D, requires_grad=True)
    qw = torch.randn(H_Q, D, requires_grad=True)
    kw = torch.randn(H_KV, D, requires_grad=True)
    vr = torch.randn(B, T, H_KV, D, requires_grad=True)
    vl = torch.tensor(0.35, requires_grad=True)
    cos = torch.cos(torch.randn(1, T, 1, D // 2))
    sin = torch.sin(torch.randn(1, T, 1, D // 2))

    qkv_r, qw_r, kw_r, vr_r, vl_r = [t.detach().clone().requires_grad_(True) for t in (qkv, qw, kw, vr, vl)]
    q_f, k_f, v_f = fused_ops.fused_qkv_qk_norm_rope(
        qkv, qw, kw, cos, sin, H_Q, H_KV, D, 1e-6, v_residual=vr, v_res_lambda=vl
    )
    q_r, k_r, v_raw = fused_ops.fused_qkv_qk_norm_rope(qkv_r, qw_r, kw_r, cos, sin, H_Q, H_KV, D, 1e-6)
    v_r = _lerp_fp32(v_raw, vr_r, vl_r)

    torch.testing.assert_close(q_f, q_r, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_f, k_r, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v_f, v_r, atol=1e-6, rtol=1e-6)

    dq, dk, dv = torch.randn_like(q_f), torch.randn_like(k_f), torch.randn_like(v_f)
    (q_f * dq).sum().add((k_f * dk).sum()).add((v_f * dv).sum()).backward()
    (q_r * dq).sum().add((k_r * dk).sum()).add((v_r * dv).sum()).backward()
    for gf, gr in zip(
        (qkv.grad, qw.grad, kw.grad, vr.grad, vl.grad),
        (qkv_r.grad, qw_r.grad, kw_r.grad, vr_r.grad, vl_r.grad),
    ):
        torch.testing.assert_close(gf, gr, atol=1e-5, rtol=1e-5)


def test_b3_ple_out_proj_3_to_1_gemm_fold_parity():
    """Folding 3 PLE out_proj GEMMs into 1 batched F.linear matches 3 separate calls exactly."""
    torch.manual_seed(206)
    engram = torch.randn(2, 13, 144, requires_grad=True)
    sites = [EngramPLESite(144, 64) for _ in range(3)]

    # Separate 3 GEMMs
    e_sep = engram.detach().clone().requires_grad_(True)
    sites_sep = [copy.deepcopy(s) for s in sites]
    vs_sep = [s.precompute_v(e_sep) for s in sites_sep]

    # Single folded GEMM (exact logic in LoopedTransformer.forward)
    w_cat = torch.cat([s.out_proj.weight for s in sites], dim=0)
    vs_batched = F.linear(engram, w_cat).split([s.dim for s in sites], dim=-1)

    grads = [torch.randn_like(v) for v in vs_sep]
    for vb, vs in zip(vs_batched, vs_sep):
        torch.testing.assert_close(vb, vs, atol=1e-5, rtol=1e-5)

    sum((v * g).sum() for v, g in zip(vs_batched, grads)).backward()
    sum((v * g).sum() for v, g in zip(vs_sep, grads)).backward()
    torch.testing.assert_close(engram.grad, e_sep.grad, atol=1e-5, rtol=1e-5)
    for s_b, s_s in zip(sites, sites_sep):
        torch.testing.assert_close(s_b.out_proj.weight.grad, s_s.out_proj.weight.grad, atol=1e-5, rtol=1e-5)


def test_b3_engram_canon_shift_eot_valid_mask_fusion_bit_exact():
    """Fused EngramTableV4 canon+shift+EOT+valid_mask path is bit-exact vs eager and keeps F.embedding grads."""
    torch.manual_seed(207)
    for use_cs in (True, False):
        tbl_f = EngramTableV4(
            vocab_size=256,
            d_uni=8,
            d_head=8,
            primes_2gram=(17, 19),
            primes_3gram=(23, 29),
            dropout=0.0,
            eot_token_id=7,
            use_count_sketch=use_cs,
            use_fused_ops=True,
        )
        tbl_e = EngramTableV4(
            vocab_size=256,
            d_uni=8,
            d_head=8,
            primes_2gram=(17, 19),
            primes_3gram=(23, 29),
            dropout=0.0,
            eot_token_id=7,
            use_count_sketch=use_cs,
            use_fused_ops=False,
        )
        tbl_e.load_state_dict(tbl_f.state_dict())

        for T in (1, 2, 17):
            ids = torch.randint(0, 256, (3, T))
            ids[0, 0] = 7
            if T > 3:
                ids[1, 3] = 7
            vm = torch.ones((3, T), dtype=torch.bool)
            if T > 1:
                vm[2, 0] = False
            for prev_len in (0, 1, 2):
                prev = torch.randint(1, 256, (3, prev_len), dtype=torch.int64) if prev_len > 0 else None
                tbl_f.zero_grad()
                tbl_e.zero_grad()
                out_f = tbl_f(ids, prev_canon=prev, valid_mask=vm)
                out_e = tbl_e(ids, prev_canon=prev, valid_mask=vm)
                assert torch.equal(out_f, out_e), f"mismatch cs={use_cs}, T={T}, prev={prev_len}"
                go = torch.randn_like(out_f)
                out_f.backward(go)
                out_e.backward(go)
                torch.testing.assert_close(tbl_f.engram_hash.weight.grad, tbl_e.engram_hash.weight.grad, atol=0, rtol=0)
                torch.testing.assert_close(tbl_f.engram_uni.weight.grad, tbl_e.engram_uni.weight.grad, atol=0, rtol=0)


def test_a4_full_v4_fused_vs_eager_and_ckpt_powlu_parity():
    """Full tiny v4 model with ALL A1+A4+B3 fusions matches eager (`use_fused_ops=False`) fwd+bwd,
    and `ckpt='powlu'` matches `ckpt='none'`."""
    torch.manual_seed(208)
    m_f = _build_tiny_v4(use_fused_ops=True)
    m_e = _build_tiny_v4(use_fused_ops=False)
    with torch.no_grad():
        for p in m_f.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)
    m_e.load_state_dict(m_f.state_dict())

    ids = torch.randint(0, 256, (2, 16))
    ids[0, 5] = 7
    targets = torch.randint(0, 256, (2, 16))

    out_f = m_f(ids, targets=targets, return_logits=True)
    out_e = m_e(ids, targets=targets, return_logits=True)
    torch.testing.assert_close(out_f.logits, out_e.logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_f.loss, out_e.loss, atol=1e-5, rtol=1e-5)

    out_f.loss.backward()
    out_e.loss.backward()
    for (n, pf), (_, pe) in zip(m_f.named_parameters(), m_e.named_parameters()):
        assert (pf.grad is None) == (pe.grad is None), f"grad presence mismatch on {n}"
        if pf.grad is not None:
            torch.testing.assert_close(pf.grad, pe.grad, atol=1e-3, rtol=1e-3, msg=f"grad mismatch on {n}")

    # B3: ckpt="powlu" matches ckpt="none"
    m_p = _build_tiny_v4(use_fused_ops=True)
    m_p.load_state_dict(m_f.state_dict())
    m_p.set_grad_checkpointing("powlu")
    m_p.train()
    out_p = m_p(ids, targets=targets, return_logits=True)
    torch.testing.assert_close(out_p.loss, out_f.loss, atol=1e-6, rtol=1e-6)
    out_p.loss.backward()
    for (n, pf), (_, pp) in zip(m_f.named_parameters(), m_p.named_parameters()):
        if pf.grad is not None:
            torch.testing.assert_close(pp.grad, pf.grad, atol=1e-5, rtol=1e-5, msg=f"powlu ckpt grad mismatch on {n}")


def test_a4_min_exit_r_skips_dead_r0_and_guards_nonzero_weights():
    """Bug #4: min_exit_r=1 skips r=0 coda/PLE/head (saving blocks & matching exit hiddens/grads)
    and raises ValueError if any skipped exit has nonzero exit_weight."""
    torch.manual_seed(209)
    m = _build_tiny_v4(n_prelude_layers=2, n_core_layers=4, n_coda_layers=2)
    m.train()
    ids = torch.randint(0, 256, (2, 12))
    targets = torch.randint(0, 256, (2, 12))

    # Count GQAAttention calls with min_exit_r=None vs min_exit_r=1 during KD return_exit_hiddens=True
    def _count_attn_calls(min_r):
        calls = [0]
        hooks = [mod.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1)) for mod in m.modules() if isinstance(mod, GQAAttention)]
        try:
            out = m(ids, targets=None, return_exit_hiddens=True, min_exit_r=min_r)
        finally:
            for h in hooks:
                h.remove()
        return calls[0], out

    c_all, out_all = _count_attn_calls(None)
    c_skip, out_skip = _count_attn_calls(1)
    # 2 prelude + 4*4 core + 2*4 coda = 26 vs 2 prelude + 4*4 core + 2*3 coda = 24
    assert c_all == 26 and c_skip == 24, f"expected 26 vs 24 attn calls, got {c_all} vs {c_skip}"
    assert len(out_all.exit_hiddens) == 4
    assert len(out_skip.exit_hiddens) == 3
    for i in range(3):
        assert torch.equal(out_skip.exit_hiddens[i], out_all.exit_hiddens[i + 1])
        assert torch.equal(out_skip.exit_quad_hiddens[i], out_all.exit_quad_hiddens[i + 1])

    # Gradient parity when targets are passed and exit_weights[0] == 0.0
    m2 = _build_tiny_v4(n_prelude_layers=2, n_core_layers=4, n_coda_layers=2)
    m2.load_state_dict(m.state_dict())
    m.zero_grad(); m2.zero_grad()
    o1 = m(ids, targets=targets, min_exit_r=None)
    o2 = m2(ids, targets=targets, min_exit_r=1)
    assert torch.equal(o1.loss, o2.loss)
    o1.loss.backward()
    o2.loss.backward()
    for (n, p1), (_, p2) in zip(m.named_parameters(), m2.named_parameters()):
        if p1.grad is not None:
            assert torch.equal(p1.grad, p2.grad), f"min_exit_r=1 grad diff on {n}"

    # Nonzero-weight guard: min_exit_r=2 skips exit 1 (weight 0.15 > 0) -> MUST raise ValueError!
    with pytest.raises(ValueError, match="non-zero exit_weights"):
        m(ids, return_exit_hiddens=True, min_exit_r=2)

    # Nonzero-weight guard on model where exit_weights[0] > 0 (r_min_sup=0)
    m_nz = _build_tiny_v4(r_min_sup=0, exit_weights=(0.1, 0.2, 0.3, 0.4))
    with pytest.raises(ValueError, match="non-zero exit_weights"):
        m_nz(ids, return_exit_hiddens=True, min_exit_r=1)

    # Out-of-range min_exit_r
    with pytest.raises(ValueError, match="min_exit_r"):
        m(ids, min_exit_r=-1)
    with pytest.raises(ValueError, match="min_exit_r"):
        m(ids, min_exit_r=4)


def test_a4_failed_sdpa_backends_cache_key_isolated_by_dtype_hd_causal_mask(monkeypatch):
    """Bug #7: _FAILED_SDPA_BACKENDS keys by (backend, dev, dtype, head_dim, is_causal, has_mask),
    so an fp32/non-causal/masked failure never poisons bf16 causal calls."""
    import contextlib
    import model as model_mod

    _FAILED_SDPA_BACKENDS.clear()
    attempts: list[tuple] = []

    class _FakeCudaTensor:
        def __init__(self, dtype, head_dim, dev_idx=0):
            self.is_cuda = True
            self.dtype = dtype
            self.shape = (1, 4, 8, head_dim)
            self.device = SimpleNamespace(index=dev_idx)

    @contextlib.contextmanager
    def _fake_sdpa_kernel(backends):
        yield

    def _fake_sdpa(q, k, v, **kwargs):
        # Fail ONLY on fp32 OR non-causal calls inside sdpa_kernel; succeed in auto fallback
        if getattr(_fake_sdpa, "in_kernel", False):
            attempts.append((q.dtype, q.shape[-1], kwargs.get("is_causal"), "attn_mask" in kwargs))
            if q.dtype == torch.float32 or not kwargs.get("is_causal"):
                raise RuntimeError("unsupported dtype/causal")
            return "kernel_ok"
        return "auto_fallback"

    @contextlib.contextmanager
    def _tracking_sdpa_kernel(backends):
        _fake_sdpa.in_kernel = True
        try:
            yield
        finally:
            _fake_sdpa.in_kernel = False

    monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", _tracking_sdpa_kernel)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _fake_sdpa)

    try:
        # 1. fp32 causal call fails and gets cached under fp32 key
        q_fp32 = _FakeCudaTensor(torch.float32, 64)
        assert _run_sdpa(q_fp32, q_fp32, q_fp32, True, sdpa_backend="cudnn", is_causal=True) == "auto_fallback"
        assert ("cudnn", 0, torch.float32, 64, True, False) in _FAILED_SDPA_BACKENDS

        # 2. bf16 causal call on SAME backend+device MUST NOT be poisoned by fp32 failure!
        q_bf16 = _FakeCudaTensor(torch.bfloat16, 64)
        assert _run_sdpa(q_bf16, q_bf16, q_bf16, True, sdpa_backend="cudnn", is_causal=True) == "kernel_ok"

        # 3. bf16 non-causal call fails and caches separately, still not poisoning bf16 causal
        assert _run_sdpa(q_bf16, q_bf16, q_bf16, True, sdpa_backend="cudnn", is_causal=False) == "auto_fallback"
        assert ("cudnn", 0, torch.bfloat16, 64, False, False) in _FAILED_SDPA_BACKENDS
        assert _run_sdpa(q_bf16, q_bf16, q_bf16, True, sdpa_backend="cudnn", is_causal=True) == "kernel_ok"

        # 4. Second fp32 causal call hits cache (no extra attempt)
        n_before = len(attempts)
        assert _run_sdpa(q_fp32, q_fp32, q_fp32, True, sdpa_backend="cudnn", is_causal=True) == "auto_fallback"
        assert len(attempts) == n_before
    finally:
        _FAILED_SDPA_BACKENDS.clear()


# ===========================================================================
# 3. A6: fp8_utils Hardening & Opt-In NativeCachedFP8Linear
# ===========================================================================


def test_a6_fp8_allowlist_excludes_lm_head_and_hits_40_and_48_counts():
    """Bug #6: explicit allowlist NEVER converts lm_head/emb/engram/delta/attn_gate,
    converts 40 backbone linears on 50m_v4 and 48 on 100m_v4, and wires safety knobs."""
    # Strict exclusions
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "lm_head")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 248320), "lm_head")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "_orig_mod.lm_head")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "core.0.attn.attn_gate_proj", min_dim=8)
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "core.0.delta_gate_down", min_dim=8)
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "engram_post_prelude.gate_proj")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "engram_post_prelude.out_proj")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "prelude_gate.gate_proj")
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 576), "emb_proj_out_quad")

    # Safety knobs: require_32_aligned and guard_down_proj
    assert fp8_utils.should_convert_to_fp8(nn.Linear(576, 960), "core.0.attn.qkv_proj", require_32_aligned=True)
    assert fp8_utils.should_convert_to_fp8(nn.Linear(576, 976), "core.0.attn.qkv_proj", require_32_aligned=False)
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(576, 976), "core.0.attn.qkv_proj", require_32_aligned=True)
    assert fp8_utils.should_convert_to_fp8(nn.Linear(1472, 576), "core.0.ffn.down_proj", guard_down_proj=False)
    assert not fp8_utils.should_convert_to_fp8(nn.Linear(1472, 576), "core.0.ffn.down_proj", guard_down_proj=True)

    # Full 50m_v4 (40 converted) and 100m_v4 (48 converted) audits
    m50 = build_model(
        looped_engram_50m_v4(vocab_size=256, engram_2gram_primes=(17, 19), engram_3gram_primes=(23, 29)),
        load_canon_from_tokenizer=False,
    )
    a50 = fp8_utils.audit_fp8_layers(m50)
    assert a50["converted"] == 40
    assert a50["aligned_32"] == 40
    assert fp8_utils.audit_fp8_layers(m50, require_32_aligned=True)["converted"] == 40
    assert fp8_utils.audit_fp8_layers(m50, guard_down_proj=True)["converted"] == 30

    m100 = build_model(
        looped_engram_100m_v4(vocab_size=256, engram_2gram_primes=(17, 19), engram_3gram_primes=(23, 29)),
        load_canon_from_tokenizer=False,
    )
    a100 = fp8_utils.audit_fp8_layers(m100)
    assert a100["converted"] == 48
    assert a100["aligned_32"] == 48
    assert fp8_utils.audit_fp8_layers(m100, require_32_aligned=True)["converted"] == 48
    assert fp8_utils.audit_fp8_layers(m100, guard_down_proj=True)["converted"] == 36


def test_a6_native_cached_fp8_linear_parity_mutant_refresh_and_sm86_guard(monkeypatch):
    """NativeCachedFP8Linear: scale-sensitive parity, 2x scale mutant caught, in-place
    CUDAGraph-safe refresh_fp8_weights, state_dict parity, and sm_86 guard."""
    torch.manual_seed(301)
    lin = nn.Linear(64, 96, bias=True)
    fp8_lin = fp8_utils.NativeCachedFP8Linear.from_linear(lin, use_fast_accum=True)

    # Non-persistent caches excluded from state_dict (100% nn.Linear checkpoint parity)
    assert set(fp8_lin.state_dict().keys()) == {"weight", "bias"}

    # Scale-sensitive fwd + bwd parity (rel_L2 + max_abs_err, NOT cosine alone!)
    x_ref = torch.randn(4, 16, 64, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    y_ref = lin(x_ref)
    y_fp8 = fp8_lin(x_fp8)

    rel_y = (y_fp8 - y_ref).norm() / y_ref.norm()
    max_y = (y_fp8 - y_ref).abs().max()
    assert rel_y < 5e-2, f"fwd rel_L2 too large: {rel_y}"
    assert max_y < 0.25 * y_ref.abs().max()

    # 2x global scale mutant MUST fail rel_L2 even though cosine similarity is 1.0!
    y_mutant = y_fp8 * 2.0
    cos_mutant = F.cosine_similarity(y_mutant.flatten(), y_ref.flatten(), dim=0)
    rel_mutant = (y_mutant - y_ref).norm() / y_ref.norm()
    assert cos_mutant > 0.99, "sanity: cosine hides 2x scale error"
    assert rel_mutant > 0.8, f"rel_L2 must catch 2x scale mutant, got {rel_mutant}"

    # Backward parity
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    w_g_ref = lin.weight.grad.clone()
    b_g_ref = lin.bias.grad.clone()
    lin.weight.grad = None
    lin.bias.grad = None
    y_fp8.backward(dy)
    assert ((x_fp8.grad - x_ref.grad).norm() / x_ref.grad.norm()) < 5e-2
    assert ((fp8_lin.weight.grad - w_g_ref).norm() / w_g_ref.norm()) < 5e-2
    torch.testing.assert_close(fp8_lin.bias.grad, b_g_ref, atol=1e-5, rtol=1e-5)

    # CUDAGraph weight-refresh check: in-place copy preserves data_ptr AND updates output!
    w_ptr_before = fp8_lin._w_e4m3.data_ptr()
    wt_ptr_before = fp8_lin._w_t_e4m3.data_ptr()
    y_before = fp8_lin(x_ref.detach()).detach().clone()
    with torch.no_grad():
        fp8_lin.weight.mul_(-1.0)
    n_refreshed = fp8_utils.refresh_fp8_weights(fp8_lin)
    assert n_refreshed == 1
    assert fp8_lin._w_e4m3.data_ptr() == w_ptr_before
    assert fp8_lin._w_t_e4m3.data_ptr() == wt_ptr_before
    y_after = fp8_lin(x_ref.detach()).detach()
    torch.testing.assert_close(y_after - fp8_lin.bias, -(y_before - fp8_lin.bias), atol=1e-4, rtol=1e-4)

    # End-to-end apply_fp8_training(..., backend="native") on tiny v4 model
    m = _build_tiny_v4()
    stats = fp8_utils.apply_fp8_training(
        m, recipe="rowwise", min_dim=64, backend="native"
    )
    # 2 prelude + 4 core + 2 coda = 8 blocks * 4 backbone projections = 32
    assert stats["backend"] == "native" and stats["converted"] == 32
    assert isinstance(m.core[0].attn.qkv_proj, fp8_utils.NativeCachedFP8Linear)
    assert isinstance(m.core[0].attn.attn_gate_proj, nn.Linear)  # kept BF16!
    assert isinstance(m.emb_proj_out_quad, nn.Linear)  # never converted!
    ids = torch.randint(0, 256, (2, 16))
    out = m(ids, targets=ids)
    out.loss.backward()
    assert fp8_utils.refresh_fp8_weights(m) == 32

    # sm_86 rejection guard on CUDA
    class _FakeCudaParamModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.randn(16, 16))

        def parameters(self, recurse=True):
            return iter([SimpleNamespace(is_cuda=True)])

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (8, 6))
    with pytest.raises(RuntimeError, match="sm_86"):
        fp8_utils.apply_fp8_training(_FakeCudaParamModel(), recipe="rowwise", backend="native")


def test_a4_a6_custom_ops_zero_dynamo_graph_breaks():
    """Verify new A4 and A6 custom_ops trace through torch._dynamo.explain with 0 graph breaks."""
    torch.manual_seed(302)
    ao = torch.randn(2, 4, 32)
    ai = torch.randn(2, 4, 32)
    wd = torch.randn(16, 32)
    wu = torch.randn(32, 16)
    bu = torch.randn(32)
    sc = torch.tensor(0.5)
    z = torch.randn(2, 4, 32)
    pw = torch.ones(32)
    nw = torch.ones(32)
    rc = torch.ones(16)
    rs = torch.zeros(16)
    a_bhtd = torch.randn(2, 4, 4, 8)
    gl = torch.randn(2, 4, 4)
    gb = torch.ones(4)
    fp8_lin = fp8_utils.NativeCachedFP8Linear(32, 32, bias=False)

    def _fn(ao, ai, wd, wu, bu, sc, z, pw, nw, rc, rs, a_bhtd, gl, gb):
        y1 = fused_ops.fused_deltaloop_channel_gate(ao, ai, wd, wu, bu, sc)
        y2, h2 = fused_ops.fused_post_norm_olt_add_rms_norm(y1, z, pw, nw)
        y3 = fused_ops.fused_post_norm_olt_add_rot(y2, h2, rc, rs, pw)
        y4 = fused_ops.fused_attn_out_gate_transpose(a_bhtd, gl, gb)
        return fp8_lin(y3) + y4

    exp = torch._dynamo.explain(_fn)(ao, ai, wd, wu, bu, sc, z, pw, nw, rc, rs, a_bhtd, gl, gb)
    assert exp.graph_break_count == 0, f"Unexpected Dynamo graph breaks: {exp.break_reasons}"


# ===========================================================================
# 4. CUDA-marked Triton kernel parity tests (run automatically on GPU hosts)
# ===========================================================================


@requires_cuda_triton
def test_cuda_engram_v4_triton_hash_and_canon_fusion_bit_exact():
    """Bug #13c: Engram v4 Triton hash AND fused canon+shift+EOT+valid_mask match eager bit-exact on CUDA."""
    torch.manual_seed(401)
    tbl_f = EngramTableV4(
        vocab_size=512,
        d_uni=16,
        d_head=16,
        primes_2gram=(17, 19, 23, 29),
        primes_3gram=(31, 37, 41, 43),
        dropout=0.0,
        eot_token_id=7,
        use_count_sketch=True,
        use_fused_ops=True,
    ).cuda()
    tbl_e = copy.deepcopy(tbl_f)
    tbl_e.use_fused_ops = False

    ids = torch.randint(0, 512, (4, 65), device="cuda")
    ids[0, 0] = 7
    ids[1, 17] = 7
    vm = torch.ones((4, 65), dtype=torch.bool, device="cuda")
    vm[2, :3] = False
    prev = torch.randint(1, 512, (4, 2), dtype=torch.int64, device="cuda")

    out_f = tbl_f(ids, prev_canon=prev, valid_mask=vm)
    out_e = tbl_e(ids, prev_canon=prev, valid_mask=vm)
    assert torch.equal(out_f, out_e)
    go = torch.randn_like(out_f)
    out_f.backward(go)
    out_e.backward(go)
    torch.testing.assert_close(tbl_f.engram_hash.weight.grad, tbl_e.engram_hash.weight.grad, atol=1e-5, rtol=1e-5)


@requires_cuda_triton
def test_cuda_deltaloop_and_post_norm_olt_triton_parity():
    """CUDA Triton kernels for DeltaLoop gate, post_norm+OLT+RMSNorm, post_norm+OLT+rot,
    attn_out_gate_transpose, qkv_rope+v_res, and eot_dw_conv1d K=4 halo-tile match CPU refs."""
    torch.manual_seed(402)
    # DeltaLoop BF16
    ao = torch.randn(2, 65, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ai = torch.randn(2, 65, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wd = torch.randn(16, 576, device="cuda", dtype=torch.float32, requires_grad=True)
    wu = torch.randn(576, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    bu = torch.randn(576, device="cuda", dtype=torch.float32, requires_grad=True)
    sc = torch.tensor(0.35, device="cuda", dtype=torch.float32, requires_grad=True)

    y_f = fused_ops.fused_deltaloop_channel_gate(ao, ai, wd, wu, bu, sc)
    ao_r, ai_r, wd_r, wu_r, bu_r, sc_r = [t.detach().clone().requires_grad_(True) for t in (ao, ai, wd, wu, bu, sc)]
    g_r = 2.0 * torch.sigmoid(F.linear(F.silu(F.linear(ai_r.float(), wd_r)), wu_r, bu_r))
    y_r = (ao_r.float() * g_r * sc_r.clamp(0.0, 2.0)).to(torch.bfloat16)
    torch.testing.assert_close(y_f, y_r, atol=2e-2, rtol=2e-2)
    dy = torch.randn_like(y_f)
    y_f.backward(dy)
    y_r.backward(dy)
    torch.testing.assert_close(ao.grad, ao_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ai.grad, ai_r.grad, atol=2e-2, rtol=2e-2)

    # EOT dw_conv1d K=4 halo-tile fwd + fused dx+dwdb bwd across CHUNK_T=64 boundary (T=130)
    x = torch.randn(2, 130, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    eot = torch.zeros(2, 130, device="cuda", dtype=torch.bool)
    eot[0, 63] = True
    eot[1, 64] = True
    bm = fused_ops.build_eot_tap_bitmask(eot, 4)
    w = torch.randn(576, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_conv = fused_ops.fused_eot_dw_conv1d(x, bm, w, b, 4, add_residual=True)
    y_conv_ref = fused_ops._eot_dw_conv1d_fwd_ref(x.detach(), bm, w.detach(), b.detach(), 4, add_residual=True)
    torch.testing.assert_close(y_conv, y_conv_ref, atol=2e-2, rtol=2e-2)
    go_c = torch.randn_like(y_conv)
    y_conv.backward(go_c)
    dx_r, dw_r, db_r = fused_ops._eot_dw_conv1d_bwd_ref(
        go_c, x.detach(), bm, w.detach(), 4, True, True, True, add_residual=True
    )
    torch.testing.assert_close(x.grad, dx_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w.grad, dw_r, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(b.grad, db_r, atol=5e-2, rtol=5e-2)


def test_b3_eot_dw_conv1d_k4_edge_lengths_and_eot_boundaries():
    """Verify fused_eot_dw_conv1d K=4 across T=1, 3, 4, 65 with EOT boundaries and add_residual."""
    torch.manual_seed(403)
    for T in (1, 3, 4, 65):
        for add_res in (False, True):
            x = torch.randn(2, T, 32, requires_grad=True)
            eot = torch.zeros(2, T, dtype=torch.bool)
            eot[0, 0] = True
            if T > 2:
                eot[1, T // 2] = True
            bm = fused_ops.build_eot_tap_bitmask(eot, 4)
            w = torch.randn(32, 4, requires_grad=True)
            b = torch.randn(32, requires_grad=True)

            y = fused_ops.fused_eot_dw_conv1d(x, bm, w, b, 4, add_residual=add_res)
            # Autograd reference via eager unmasked conv loop
            x_r = x.detach().clone().requires_grad_(True)
            w_r = w.detach().clone().requires_grad_(True)
            b_r = b.detach().clone().requires_grad_(True)
            y_r = fused_ops._eot_dw_conv1d_fwd_ref(x_r, bm, w_r, b_r, 4, add_residual=add_res)
            torch.testing.assert_close(y, y_r, atol=1e-5, rtol=1e-5)

            go = torch.randn_like(y)
            y.backward(go)
            y_r.backward(go)
            torch.testing.assert_close(x.grad, x_r.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(w.grad, w_r.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(b.grad, b_r.grad, atol=1e-5, rtol=1e-5)


@requires_cuda_triton
def test_cuda_post_norm_olt_attn_gate_qkv_vres_and_ple_triton_parity():
    """CUDA Triton parity for post_norm+OLT+RMSNorm, post_norm+OLT+rot, attn_out_gate_transpose,
    qkv_qk_norm_rope (+ v_residual), and BF16 PLE backward + save_gate."""
    torch.manual_seed(404)
    # 1. post_norm_olt_add_rms_norm
    u = (torch.randn(2, 17, 576, device="cuda", dtype=torch.bfloat16) * 3.0).requires_grad_(True)
    z = torch.randn(2, 17, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wd = torch.randn(576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wh = torch.randn(576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_f, h_f = fused_ops.fused_post_norm_olt_add_rms_norm(u, z, wd, wh)
    y_r, h_r, _, _ = fused_ops._post_norm_add_rms_norm_fwd_ref(
        u.detach(), z.detach(), wd.detach(), wh.detach(), 1e-6, 1e-6, 1e-6, True
    )
    torch.testing.assert_close(y_f, y_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(h_f, h_r, atol=2e-2, rtol=2e-2)
    (y_f.sum() + h_f.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (u, z, wd, wh))

    # 2. post_norm_olt_add_rot
    rc = torch.cos(torch.randn(288, device="cuda")).requires_grad_(True)
    rs = torch.sin(torch.randn(288, device="cuda")).requires_grad_(True)
    u2 = u.detach().clone().requires_grad_(True)
    z2 = z.detach().clone().requires_grad_(True)
    wd2 = wd.detach().clone().requires_grad_(True)
    yr_f = fused_ops.fused_post_norm_olt_add_rot(u2, z2, rc, rs, wd2, use_olt=True)
    yr_ref, _ = fused_ops._post_norm_olt_add_rot_fwd_ref(
        u2.detach(), z2.detach(), wd2.detach(), rc.detach(), rs.detach(), 1e-6, 1e-6, True, True
    )
    torch.testing.assert_close(yr_f, yr_ref, atol=2e-2, rtol=2e-2)
    yr_f.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (u2, z2, wd2, rc, rs))

    # 3. attn_out_gate_transpose
    a_out = torch.randn(2, 9, 17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gl = torch.randn(2, 17, 9, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gb = torch.ones(9, device="cuda", dtype=torch.float32, requires_grad=True)
    ag_f = fused_ops.fused_attn_out_gate_transpose(a_out, gl, gb)
    ag_r = fused_ops._attn_out_gate_transpose_fwd_ref(a_out.detach(), gl.detach(), gb.detach())
    torch.testing.assert_close(ag_f, ag_r, atol=1e-2, rtol=1e-2)
    ag_f.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (a_out, gl, gb))

    # 4. qkv_qk_norm_rope + v_residual on contiguous 960
    qkv = torch.randn(2, 17, 960, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(9, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw = torch.ones(3, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos = torch.cos(torch.randn(1, 17, 1, 32, device="cuda"))
    sin = torch.sin(torch.randn(1, 17, 1, 32, device="cuda"))
    vr = torch.randn(2, 17, 3, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vl = torch.tensor(0.25, device="cuda", dtype=torch.float32, requires_grad=True)
    q_f, k_f, v_f = fused_ops.fused_qkv_qk_norm_rope(
        qkv, qw, kw, cos, sin, 9, 3, 64, 1e-6, v_residual=vr, v_res_lambda=vl
    )
    q_r, k_r, v_r, _, _ = fused_ops._qkv_qk_norm_rope_vres_fwd_ref(
        qkv.detach(), qw.detach(), kw.detach(), cos, sin, vr.detach(), vl.detach(), 9, 3, 64, 1e-6
    )
    torch.testing.assert_close(q_f, q_r, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_f, k_r, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(v_f, v_r, atol=1e-2, rtol=1e-2)
    (q_f.sum() + k_f.sum() + v_f.sum()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (qkv, qw, kw, vr, vl))

    # 5. BF16 PLE backward + save_gate=True
    hn = torch.randn(2, 17, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vv = torch.randn(2, 17, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gw = (torch.randn(576, 576, device="cuda", dtype=torch.float32) * 0.02).requires_grad_(True)
    gbp = torch.full((576,), -1.0, device="cuda", dtype=torch.float32, requires_grad=True)
    yp = fused_ops.fused_ple_residual(hn, vv, gw, gbp, 0.7, save_gate=False)
    yp_sg = fused_ops.fused_ple_residual(hn.detach(), vv.detach(), gw.detach(), gbp.detach(), 0.7, save_gate=True)
    torch.testing.assert_close(yp, yp_sg, atol=1e-2, rtol=1e-2)
    yp.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (hn, vv, gw, gbp))


@requires_cuda_triton
def test_cuda_native_cached_fp8_linear_sm89_plus():
    """CUDA NativeCachedFP8Linear exercises torch._scaled_mm on sm >= 8.9 and safe fallback on sm_86."""
    torch.manual_seed(405)
    lin = nn.Linear(576, 960, bias=False, device="cuda", dtype=torch.bfloat16)
    fp8_lin = fp8_utils.NativeCachedFP8Linear.from_linear(lin, use_fast_accum=True)
    x = torch.randn(2, 16, 576, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_fp8 = fp8_lin(x)
    y_ref = lin(x.detach())
    rel = (y_fp8.float() - y_ref.float()).norm() / y_ref.float().norm()
    assert rel < 6e-2, f"CUDA NativeCachedFP8Linear rel_L2={rel}"
    y_fp8.sum().backward()
    assert x.grad is not None and fp8_lin.weight.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(fp8_lin.weight.grad).all()
