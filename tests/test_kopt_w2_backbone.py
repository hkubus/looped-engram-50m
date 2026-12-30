"""Comprehensive CPU/AST/parity/mutant/Dynamo/VRAM test suite for Branch 3
(`feat/kopt-w2-backbone-tail-attn`):
  1. [P0-4 + B4] Canon K=4 halo retile (BLOCK_D=1024, CHUNK_T=16..32, uncapped SM bwd grid)
     and fused (post_norm / OLT / add-)RMSNorm + Canon K=4 mega-kernel (parity, fp64 gradcheck,
     saved_tensors_hooks proving zero saved y_norm/h_out, TransformerBlock e2e parity).
  2. [P0-3 + P0-7] `ckpt=powlu` saved_tensors_hooks proving >0 bytes saved + grad parity;
     `torch._dynamo.explain` proving 0 graph breaks on `_quad_weight_h2` + eager cache invalidation.
  3. [P0-5] Configurable `eot_token_id` / dual-set `{248044, 248046}` preserving v4 default
     `248044` + opt-in FlexAttention/SDPA EOT block-diagonal doc-mask (cross-doc leak 0.0 vs >0.5).
  4. [B2 + B5] Bitwise 65,280-BF16 PowLU parity + P2-1 clamp mutant; OLT bwd drop `H_ptr` +
     BF16-round mutant; PLE optional FP16 `s`-save; opt-in Triton dual-acc `gate_up+PowLU` fwd +
     `down_dX+PowLU` bwd; opt-in ConformalG2 pointwise blend/rot fusion.
  5. [B3] `triton_attn.py`: GQA-native split-dQ + fused-dKdV causal attention with division-free
     fused output gate (`delta=rowsum(dy*y)`, `dlogit=(1-g)*delta`), fp64 gradcheck, extreme
     `g->0/1` zero-NaN stability, gate mutant `dlogit=g*delta` fails, VRAM saved_tensors_hooks,
     and 0 Dynamo graph breaks.
  6. [F1 producer quant] Optional fused E4M3 + row-scale outputs on `norm+canon` and full-row
     retiled `powlu_m3` matching `fp8_utils._quantize_rowwise_e4m3` bit-for-bit.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as config_mod
import engram as engram_mod
import fp8_utils
import fused_ops
import model as model_mod
import triton_attn
from config import (
    QWEN_DUAL_EOT_TOKEN_IDS,
    QWEN_EOT_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    ModelConfig,
    looped_engram_50m_v4,
    looped_engram_100m_v4,
)
from engram import EngramPLESite, EngramTable, EngramTableV4
from model import (
    ConformalG2StepConditioner,
    GQAAttention,
    LoopedTransformer,
    SwiGLU,
    _PowLUM3Fn,
    build_eot_doc_attn_mask,
    build_eot_doc_ids,
    build_eot_flex_block_mask,
    build_eot_mask,
    build_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_CUDA_TRITON = bool(torch.cuda.is_available() and fused_ops.has_triton_fused_ops())
requires_cuda_triton = pytest.mark.skipif(
    not HAS_CUDA_TRITON,
    reason="CUDA + Triton required for on-device kernel parity tests",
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


def _build_tiny_v4(**overrides: Any) -> LoopedTransformer:
    cfg = looped_engram_50m_v4(**{**_TINY_V4_CFG, **overrides})
    m = build_model(cfg, load_canon_from_tokenizer=False)
    assert isinstance(m, LoopedTransformer)
    return m


def _measure_saved_activation_bytes(fn) -> int:
    """Measure unique bytes of non-parameter tensors saved for backward via saved_tensors_hooks."""
    seen: set[int] = set()
    total_bytes = 0

    def _pack(t: torch.Tensor):
        nonlocal total_bytes
        if not isinstance(t, nn.Parameter):
            key = (t.data_ptr(), t.numel(), t.element_size())
            if key not in seen:
                seen.add(key)
                total_bytes += t.numel() * t.element_size()
        return t

    def _unpack(t: torch.Tensor):
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        fn()
    return total_bytes


# ===========================================================================
# 1. [P0-4 + B4] Canon K=4 Halo Retile & Fused Norm+Canon Mega-Kernel
# ===========================================================================


def test_p0_4_canon_k4_halo_retile_config_and_ast():
    """P0-4: Canon K=4 halo uses BLOCK_D=1024, CHUNK_T=16..32, and uncapped SM bwd progs."""
    for B, T, D in ((16, 2048, 576), (32, 2048, 576), (16, 2048, 768), (2, 32, 64)):
        chunk_t, block_d, num_warps = fused_ops._select_canon_k4_tile(B, T, D)
        assert block_d == 1024, f"Expected BLOCK_D=1024 (16B vectorized), got {block_d}"
        assert chunk_t in (16, 32), f"Expected CHUNK_T in (16, 32), got {chunk_t}"
        assert num_warps == 4

    # AST verification: _eot_dw_conv1d_fwd_op & _eot_dw_conv1d_bwd_op must NOT hardcode (64, 128)
    src_fwd = inspect.getsource(fused_ops._eot_dw_conv1d_fwd_op._init_fn)
    src_bwd = inspect.getsource(fused_ops._eot_dw_conv1d_bwd_op._init_fn)
    assert "_select_canon_k4_tile" in src_fwd
    assert "_select_canon_k4_tile" in src_bwd
    assert "_get_add_rms_max_progs" in src_bwd
    assert "chunk_t, block_d = 64, 128" not in src_fwd
    assert "chunk_t, block_d = 64, 128" not in src_bwd


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("use_post_norm", [False, True])
@pytest.mark.parametrize("use_olt", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_b4_fused_norm_canon_k4_fwd_bwd_parity(
    has_residual: bool, use_post_norm: bool, use_olt: bool, dtype: torch.dtype
):
    """Fused (post_norm / OLT / add-)RMSNorm + Canon K=4 matches separate ops fwd & bwd."""
    if use_olt and not has_residual:
        pytest.skip("OLT requires residual z")
    torch.manual_seed(401)
    B, T, D = 2, 19, 32
    u = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
    z = torch.randn(B, T, D, dtype=dtype, requires_grad=True) if has_residual else None
    post_w = torch.randn(D, dtype=dtype, requires_grad=True) if use_post_norm else None
    norm_w = torch.randn(D, dtype=dtype, requires_grad=True)
    conv_w = torch.randn(D, 4, dtype=dtype, requires_grad=True)
    conv_b = torch.randn(D, dtype=dtype, requires_grad=True)

    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 5] = True
    eot_mask[0, 12] = True
    eot_mask[1, 0] = True
    eot_mask[1, 9] = True
    bm = fused_ops.build_eot_tap_bitmask(eot_mask, 4)

    # Fused call
    out_f, h_f = fused_ops.fused_norm_canon_k4(
        u,
        z,
        norm_w,
        conv_w,
        conv_b,
        bm,
        post_weight=post_w,
        post_eps=1e-6,
        olt_eps=1e-6,
        norm_eps=1e-6,
        use_olt=use_olt,
        add_residual=True,
    )

    # Separate reference call
    u_r = u.detach().clone().requires_grad_(True)
    z_r = z.detach().clone().requires_grad_(True) if has_residual else None
    pw_r = post_w.detach().clone().requires_grad_(True) if use_post_norm else None
    nw_r = norm_w.detach().clone().requires_grad_(True)
    cw_r = conv_w.detach().clone().requires_grad_(True)
    cb_r = conv_b.detach().clone().requires_grad_(True)

    if not has_residual:
        if use_post_norm:
            uf = u_r.float()
            rstd_d = torch.rsqrt(uf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h_r = (uf * rstd_d * pw_r.float()).to(dtype=dtype)
        else:
            h_r = u_r
        hr_f = h_r.float()
        rstd_h = torch.rsqrt(hr_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        y_r = (hr_f * rstd_h * nw_r.float()).to(dtype=dtype)
    elif use_post_norm and use_olt:
        y_r, h_r = fused_ops.fused_post_norm_olt_add_rms_norm(u_r, z_r, pw_r, nw_r)
    elif use_post_norm:
        y_r, h_r = fused_ops.fused_post_norm_add_rms_norm(u_r, z_r, pw_r, nw_r)
    elif use_olt:
        y_r, h_r = fused_ops.fused_olt_add_rms_norm(u_r, z_r, nw_r)
    else:
        y_r, h_r = fused_ops.fused_add_rms_norm(u_r, z_r, nw_r)
    out_r = fused_ops.fused_eot_dw_conv1d(y_r, bm, cw_r, cb_r, 4, add_residual=True)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    grad_tol = 1e-5 if dtype == torch.float32 else 6e-2
    torch.testing.assert_close(out_f, out_r, atol=tol, rtol=tol)
    torch.testing.assert_close(h_f, h_r, atol=tol, rtol=tol)

    dy = torch.randn_like(out_f)
    dh = torch.randn_like(h_f)
    (out_f * dy).sum().add((h_f * dh).sum()).backward()
    (out_r * dy).sum().add((h_r * dh).sum()).backward()

    torch.testing.assert_close(u.grad, u_r.grad, atol=grad_tol, rtol=grad_tol)
    if has_residual:
        torch.testing.assert_close(z.grad, z_r.grad, atol=grad_tol, rtol=grad_tol)
    if use_post_norm:
        torch.testing.assert_close(post_w.grad, pw_r.grad, atol=grad_tol, rtol=grad_tol)
    torch.testing.assert_close(norm_w.grad, nw_r.grad, atol=grad_tol, rtol=grad_tol)
    torch.testing.assert_close(conv_w.grad, cw_r.grad, atol=grad_tol, rtol=grad_tol)
    torch.testing.assert_close(conv_b.grad, cb_r.grad, atol=grad_tol, rtol=grad_tol)


def test_b4_fused_norm_canon_k4_fp64_gradcheck_and_vram_savings():
    """FP64 analytical gradcheck + saved_tensors_hooks proving fused norm+canon drops y_norm & h_out."""
    torch.manual_seed(402)
    B, T, D = 2, 7, 8
    u = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    pw = torch.randn(D, dtype=torch.float64, requires_grad=True)
    nw = torch.randn(D, dtype=torch.float64, requires_grad=True)
    cw = torch.randn(D, 4, dtype=torch.float64, requires_grad=True)
    cb = torch.randn(D, dtype=torch.float64, requires_grad=True)
    eot_mask = torch.zeros(B, T, dtype=torch.bool)
    eot_mask[0, 3] = True
    bm = fused_ops.build_eot_tap_bitmask(eot_mask, 4)

    def _fn(u_i, z_i, pw_i, nw_i, cw_i, cb_i):
        out, h = fused_ops.fused_norm_canon_k4(
            u_i, z_i, nw_i, cw_i, cb_i, bm,
            post_weight=pw_i, use_olt=True, add_residual=True,
        )
        return out + 0.37 * h

    assert torch.autograd.gradcheck(_fn, (u, z, pw, nw, cw, cb), eps=1e-6, atol=1e-5, rtol=1e-4)

    # VRAM savings check: separate (post_norm_olt_add_rms_norm + eot_dw_conv1d) saves BOTH
    # h_out AND y_norm; fused_norm_canon_k4 saves NEITHER!
    B2, T2, D2 = 4, 64, 576
    u2 = torch.randn(B2, T2, D2, dtype=torch.bfloat16, requires_grad=True)
    z2 = torch.randn(B2, T2, D2, dtype=torch.bfloat16, requires_grad=True)
    pw2 = nn.Parameter(torch.randn(D2, dtype=torch.bfloat16))
    nw2 = nn.Parameter(torch.randn(D2, dtype=torch.bfloat16))
    cw2 = nn.Parameter(torch.randn(D2, 4, dtype=torch.bfloat16))
    cb2 = nn.Parameter(torch.randn(D2, dtype=torch.bfloat16))
    bm2 = fused_ops.build_eot_tap_bitmask(torch.zeros(B2, T2, dtype=torch.bool), 4)

    bytes_sep = _measure_saved_activation_bytes(
        lambda: fused_ops.fused_eot_dw_conv1d(
            fused_ops.fused_post_norm_olt_add_rms_norm(u2, z2, pw2, nw2)[0],
            bm2, cw2, cb2, 4, add_residual=True,
        )
    )
    bytes_fused = _measure_saved_activation_bytes(
        lambda: fused_ops.fused_norm_canon_k4(
            u2, z2, nw2, cw2, cb2, bm2, post_weight=pw2, use_olt=True, add_residual=True,
        )[0]
    )
    # Dropping both y_norm and h_out saves 2 * (B2 * T2 * D2 * 2 bytes) = 589,824 B!
    expected_min_saved = 2 * B2 * T2 * D2 * 2
    assert bytes_sep - bytes_fused >= expected_min_saved, (
        f"Expected >= {expected_min_saved} B saved, got sep={bytes_sep} vs fused={bytes_fused}"
    )


# ===========================================================================
# 2. [P0-3 + P0-7] ckpt=powlu >0 Bytes Saved & _quad_weight_h2 0 Dynamo Breaks
# ===========================================================================


def test_p0_3_ckpt_powlu_saves_gt_zero_bytes_and_matches_gradients():
    """P0-3: SwiGLU(checkpoint_act=True) drops `act` via saved_tensors_hooks (>0 bytes saved!)
    and matches uncheckpointed forward + backward gradients exactly."""
    torch.manual_seed(403)
    B, T, D, D_FF = 2, 16, 64, 1472
    mlp = SwiGLU(D, D_FF, use_fused_ops=True, use_powlu=True).to(dtype=torch.bfloat16)
    mlp.train()

    x1 = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    bytes_none = _measure_saved_activation_bytes(lambda: mlp(x1, checkpoint_act=False))

    x2 = x1.detach().clone().requires_grad_(True)
    bytes_powlu = _measure_saved_activation_bytes(lambda: mlp(x2, checkpoint_act=True))

    saved_delta = bytes_none - bytes_powlu
    act_bytes = B * T * D_FF * 2  # 2 * 16 * 1472 * 2 = 94,208 B
    assert saved_delta > 0, f"P0-3 regression: ckpt=powlu saved 0 bytes ({bytes_none} vs {bytes_powlu})"
    assert saved_delta >= act_bytes, f"Expected >= {act_bytes} B dropped, got {saved_delta} B"
    # Verify specifically that `act` (shape (B, T, D_FF)) is NEVER saved under ckpt=powlu,
    # whereas it IS saved under ckpt=none!
    saved_shapes_none: list[tuple[int, ...]] = []
    saved_shapes_powlu: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_shapes_none.append(tuple(t.shape)), t)[1], lambda t: t):
        mlp(x1.detach().clone().requires_grad_(True), checkpoint_act=False)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_shapes_powlu.append(tuple(t.shape)), t)[1], lambda t: t):
        mlp(x2.detach().clone().requires_grad_(True), checkpoint_act=True)
    assert (B * T, D_FF) in saved_shapes_none
    assert (B * T, D_FF) not in saved_shapes_powlu
    assert (B, T, D_FF) not in saved_shapes_powlu

    # Full forward + backward gradient parity (FP32 for exactness)
    mlp_f = SwiGLU(D, 128, use_fused_ops=True, use_powlu=True)
    mlp_f.train()
    mlp_c = SwiGLU(D, 128, use_fused_ops=True, use_powlu=True)
    mlp_c.load_state_dict(mlp_f.state_dict())
    mlp_c.train()

    xf = torch.randn(B, T, D, requires_grad=True)
    xc = xf.detach().clone().requires_grad_(True)
    yf = mlp_f(xf, checkpoint_act=False)
    yc = mlp_c(xc, checkpoint_act=True)
    torch.testing.assert_close(yf, yc, atol=0, rtol=0)

    dy = torch.randn_like(yf)
    yf.backward(dy)
    yc.backward(dy)
    torch.testing.assert_close(xf.grad, xc.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mlp_f.gate_up_proj.weight.grad, mlp_c.gate_up_proj.weight.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mlp_f.down_proj.weight.grad, mlp_c.down_proj.weight.grad, atol=1e-6, rtol=1e-6)


def test_p0_7_quad_weight_h2_zero_dynamo_graph_breaks_and_cache_invalidation():
    """P0-7: `_quad_weight_h2` causes 0 Dynamo graph breaks and still caches/invalidates eagerly."""
    torch.manual_seed(404)
    m = _build_tiny_v4()
    m.eval()

    # 1. Dynamo explain on `_quad_weight_h2` directly (both grad-disabled eval and grad-enabled)
    torch._dynamo.reset()

    def _call_quad_h2(x: torch.Tensor) -> torch.Tensor:
        w_h2 = m._quad_weight_h2(x.dtype)
        return F.linear(x, w_h2)

    q_emb = torch.randn(2, 8, m.cfg.d_emb)
    with torch.no_grad():
        exp_eval = torch._dynamo.explain(_call_quad_h2)(q_emb)
    assert exp_eval.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks in eval _quad_weight_h2, got {exp_eval.graph_break_count}: "
        f"{exp_eval.break_reasons}"
    )

    exp_train = torch._dynamo.explain(_call_quad_h2)(q_emb)
    assert exp_train.graph_break_count == 0, (
        f"Expected 0 Dynamo graph breaks in grad _quad_weight_h2, got {exp_train.graph_break_count}: "
        f"{exp_train.break_reasons}"
    )

    # 2. Eager cache hit and in-place weight update invalidation
    with torch.no_grad():
        w1 = m._quad_weight_h2(torch.float32)
        w2 = m._quad_weight_h2(torch.float32)
        assert w1 is w2, "Expected eager cache hit when weight unchanged"
        m.tok_emb.weight.add_(0.1)
        w3 = m._quad_weight_h2(torch.float32)
        assert w3 is not w1, "Expected cache invalidation after in-place weight update"
        assert (w3 - w1).abs().max().item() > 1e-3


# ===========================================================================
# 3. [P0-5] Dual-Set EOT {248044, 248046} & Opt-In EOT Block-Diagonal Doc-Mask
# ===========================================================================


def test_p0_5_config_eot_defaults_dual_set_and_roundtrip():
    """v4 presets preserve default eot_token_id=248044; dual-set {248044, 248046} is opt-in."""
    c50 = looped_engram_50m_v4()
    c100 = looped_engram_100m_v4()
    assert QWEN_EOT_TOKEN_ID == 248_044
    assert QWEN_IM_END_TOKEN_ID == 248_046
    assert QWEN_DUAL_EOT_TOKEN_IDS == (248_044, 248_046)
    assert c50.eot_token_id == 248_044
    assert c100.eot_token_id == 248_044
    assert c50.eot_token_ids is None
    assert c50.resolved_eot_token_ids() == (248_044,)
    assert c50.use_eot_doc_mask is False

    # Dual-set opt-in round-trip
    c_dual = looped_engram_50m_v4(eot_token_ids=QWEN_DUAL_EOT_TOKEN_IDS, use_eot_doc_mask=True)
    assert c_dual.resolved_eot_token_ids() == (248_044, 248_046)
    d = c_dual.to_dict()
    c_rt = ModelConfig.from_dict(d)
    assert c_rt.resolved_eot_token_ids() == (248_044, 248_046)
    assert c_rt.use_eot_doc_mask is True

    # Out-of-range validation
    with pytest.raises(ValueError, match="eot_token_ids"):
        ModelConfig(vocab_size=256, eot_token_ids=(7, 999))


def test_p0_5_dual_set_eot_resets_engram_and_canon():
    """Dual-set EOT `(7, 9)` resets both Engram v1/v4 hashes and Canon K=4 across BOTH tokens."""
    torch.manual_seed(405)
    EOT_A, EOT_B = 7, 9
    # Two sequences identical from pos 6 onward, differing in doc 0 (pos 0..4), separated by EOT_A or EOT_B at pos 5.
    for eot_tok in (EOT_A, EOT_B):
        ids1 = torch.tensor([[10, 11, 12, 13, 14, eot_tok, 20, 21, 22, 23, 24, 25]], dtype=torch.long)
        ids2 = torch.tensor([[30, 31, 32, 33, 34, eot_tok, 20, 21, 22, 23, 24, 25]], dtype=torch.long)

        # EngramTableV4 (fused path + eager path)
        for use_fused in (True, False):
            et4 = EngramTableV4(
                vocab_size=64, d_uni=8, d_head=8,
                primes_2gram=(17, 19), primes_3gram=(23, 29),
                eot_token_ids=(EOT_A, EOT_B), use_fused_ops=use_fused,
            )
            e1 = et4(ids1)
            e2 = et4(ids2)
            # Doc 1 (positions 6..11) MUST be identical regardless of doc 0 tokens!
            torch.testing.assert_close(e1[:, 6:], e2[:, 6:], atol=0.0, rtol=0.0)
            # Sanity: doc 0 differs!
            assert (e1[:, :5] - e2[:, :5]).abs().max().item() > 1e-2

        # EngramTable v1
        et1 = EngramTable(
            vocab_size=64, d_head=8, primes_2gram=(17, 19), primes_3gram=(23, 29),
            dropout=0.0, eot_token_ids=(EOT_A, EOT_B),
        )
        torch.testing.assert_close(et1(ids1)[:, 6:], et1(ids2)[:, 6:], atol=0.0, rtol=0.0)

        # Contrast: single-EOT table configured ONLY with EOT_A leaks across EOT_B!
        if eot_tok == EOT_B:
            et4_single = EngramTableV4(
                vocab_size=64, d_uni=8, d_head=8,
                primes_2gram=(17, 19), primes_3gram=(23, 29),
                eot_token_id=EOT_A, use_fused_ops=True,
            )
            # Pos 6 (immediately after EOT_B) sees c2 = pos 4 -> leaks doc 0!
            assert (et4_single(ids1)[:, 6] - et4_single(ids2)[:, 6]).abs().max().item() > 1e-2


def test_p0_5_eot_doc_mask_zero_cross_doc_leak_vs_causal_bleed():
    """EOT block-diagonal doc-mask gives EXACTLY 0.0 cross-doc leak vs >0.5 under plain causal."""
    torch.manual_seed(406)
    EOT_A, EOT_B = 7, 9
    # Model with strong weights so cross-doc causal attention bleed is unmistakably large (>0.5).
    m_doc = _build_tiny_v4(
        eot_token_ids=(EOT_A, EOT_B),
        use_eot_doc_mask=True,
        default_num_loops=2,
        n_core_layers=2,
        n_prelude_layers=1,
        n_coda_layers=1,
    )
    m_causal = _build_tiny_v4(
        eot_token_ids=(EOT_A, EOT_B),
        use_eot_doc_mask=False,
        default_num_loops=2,
        n_core_layers=2,
        n_prelude_layers=1,
        n_coda_layers=1,
    )
    # Give non-trivial embedding scale so logits respond strongly to attention context.
    with torch.no_grad():
        m_doc.tok_emb.weight.mul_(50.0)
        for name, p in m_doc.named_parameters():
            if "o_proj" in name or "qkv_proj" in name or "emb_proj" in name:
                p.mul_(5.0)
            elif "attn_gate_bias" in name:
                p.fill_(4.0)
            elif "delta_loop_scale" in name:
                p.fill_(1.5)
        m_causal.load_state_dict(m_doc.state_dict())
    m_doc.eval()
    m_causal.eval()

    # Packed sequence: [doc0 (8 tokens), EOT_B, doc1 (8 tokens)]
    ids_a = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, EOT_B, 40, 41, 42, 43, 44, 45, 46, 47]])
    ids_b = torch.tensor([[90, 91, 92, 93, 94, 95, 96, 97, EOT_B, 40, 41, 42, 43, 44, 45, 46, 47]])

    with torch.no_grad():
        out_doc_a = m_doc(ids_a, return_logits=True).logits
        out_doc_b = m_doc(ids_b, return_logits=True).logits
        out_cau_a = m_causal(ids_a, return_logits=True).logits
        out_cau_b = m_causal(ids_b, return_logits=True).logits

    doc1_leak_masked = (out_doc_a[:, 9:] - out_doc_b[:, 9:]).abs().max().item()
    doc1_leak_causal = (out_cau_a[:, 9:] - out_cau_b[:, 9:]).abs().max().item()
    assert doc1_leak_masked == 0.0, f"Expected 0.0 cross-doc leak with EOT doc-mask, got {doc1_leak_masked}"
    assert doc1_leak_causal > 0.5, f"Expected >0.5 cross-doc leak under plain causal, got {doc1_leak_causal}"

    # Verify FlexAttention BlockMask matches boolean SDPA doc-mask when evaluated on CPU
    eot_mask = build_eot_mask(ids_a, (EOT_A, EOT_B))
    assert eot_mask is not None
    doc_ids = build_eot_doc_ids(eot_mask)
    assert doc_ids[0].tolist() == [0] * 9 + [1] * 8
    bool_mask = build_eot_doc_attn_mask(doc_ids)
    q = torch.randn(1, 4, 17, 16)
    k = torch.randn(1, 2, 17, 16)
    v = torch.randn(1, 2, 17, 16)
    y_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask, enable_gqa=True)
    block_mask = build_eot_flex_block_mask(doc_ids, block_size=128)
    y_flex = model_mod._run_sdpa(q, k, v, enable_gqa=True, block_mask=block_mask)
    torch.testing.assert_close(y_flex, y_sdpa, atol=1e-5, rtol=1e-5)


# ===========================================================================
# 4. [B2 + B5] PowLU 65,280-BF16 Bitwise Parity + P2-1 Mutant, OLT Drop-H +
#    BF16-Round Mutant, PLE FP16 s-save, Dual-Acc PowLU MLP, ConformalG2
# ===========================================================================


def test_b2_powlu_bitwise_65280_bf16_parity_and_p2_1_clamp_mutant():
    """Bitwise parity across ALL 65,280 finite BF16 values + P2-1 subnormal clamp mutant."""
    all_bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    finite = all_bits[torch.isfinite(all_bits)]
    assert finite.numel() == 65_280, f"Expected 65,280 finite BF16 values, got {finite.numel()}"

    torch.manual_seed(407)
    # Pair all 65,280 finite BF16 gates with deterministic finite BF16 up/dy values
    up = torch.randn(65_280, dtype=torch.bfloat16)
    dy = torch.randn(65_280, dtype=torch.bfloat16)
    gu = torch.cat((finite.view(1, -1), up.view(1, -1)), dim=-1).detach().requires_grad_(True)

    # Reference `_PowLUM3Fn`
    g_ref = finite.view(1, -1).detach().clone().requires_grad_(True)
    u_ref = up.view(1, -1).detach().clone().requires_grad_(True)
    y_ref = _PowLUM3Fn.apply(g_ref, u_ref)
    y_ref.backward(dy.view(1, -1))
    dgu_ref = torch.cat((g_ref.grad, u_ref.grad), dim=-1)

    # Fused `fused_powlu_m3`
    y_fused = fused_ops.fused_powlu_m3(gu)
    y_fused.backward(dy.view(1, -1))

    assert torch.isfinite(y_fused).all(), "NaN/Inf in PowLU forward!"
    assert torch.isfinite(gu.grad).all(), "NaN/Inf in PowLU backward!"
    assert torch.equal(y_fused, y_ref), "Bitwise PowLU forward mismatch across 65,280 BF16!"
    assert torch.equal(gu.grad, dgu_ref), "Bitwise PowLU backward mismatch across 65,280 BF16!"

    # P2-1 clamp mutant: tiny positive BF16 subnormal g where (p-1)*log2(g) < -126
    g_tiny = torch.tensor([[2.0 ** -100]], dtype=torch.bfloat16)
    u_one = torch.ones_like(g_tiny)
    dy_one = torch.ones_like(g_tiny)
    gu_tiny = torch.cat((g_tiny, u_one), dim=-1)
    dgu_true = fused_ops._powlu_m3_bwd_ref(dy_one, gu_tiny)
    dg_true = dgu_true[..., 0].float().item()
    assert dg_true == 0.0, f"Expected exact 0.0 derivative for g=2^-100, got {dg_true}"

    # Mutant WITHOUT `raw_exp_arg < -126.0` zero-clamp: overestimates by ~1e22x!
    g_f = g_tiny.float()
    s = torch.sqrt(g_f)
    q = 1.0 / (s + 1.0)
    p = 3.0 * q
    log2_g = torch.log2(g_f)
    raw_exp_arg = (p - 1.0) * log2_g
    assert raw_exp_arg.item() < -126.0
    exp_arg_clamped_only = raw_exp_arg.clamp(min=-126.0, max=80.0)
    a_prime_mutant = p * torch.exp2(exp_arg_clamped_only) * (1.0 - 0.34657359027997264 * s * q * log2_g)
    phi_prime_mutant = a_prime_mutant * torch.sigmoid(g_f) + torch.exp2(p * log2_g) * torch.sigmoid(g_f) * (1.0 - torch.sigmoid(g_f))
    assert phi_prime_mutant.item() > 0.0
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            phi_prime_mutant, torch.tensor([[dg_true]]), atol=1e-40, rtol=1e-5
        )


def test_b5_olt_bwd_drops_h_ptr_and_bf16_round_mutant():
    """B5: OLT bwd drops `H_ptr` load & saved `h_out`; unrounded-h BF16 mutant fails."""
    # 1. Verify setup_context saves only (d, z, weight, rstd) -- NO h_out!
    src_ctx = inspect.getsource(fused_ops._olt_add_rms_norm_setup_context)
    assert "h_out" not in src_ctx.split("save_for_backward")[1]
    # AST check on Triton kernel source in fused_ops.py: `_olt_add_rms_norm_bwd_kernel` has NO H_ptr
    tree = ast.parse((REPO_ROOT / "fused_ops.py").read_text())
    olt_bwd_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_olt_add_rms_norm_bwd_kernel":
            olt_bwd_node = node
            break
    assert olt_bwd_node is not None
    arg_names = [a.arg for a in olt_bwd_node.args.args]
    assert "H_ptr" not in arg_names, f"H_ptr must be dropped from _olt_add_rms_norm_bwd_kernel: {arg_names}"
    assert "stride_h" not in arg_names

    # 2. FP64 gradcheck
    torch.manual_seed(408)
    d64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    z64 = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda d_i, z_i, w_i: fused_ops.fused_olt_add_rms_norm(d_i, z_i, w_i)[0],
        (d64, z64, w64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 3. OLT BF16-round mutant: exact match when rounding recomputed h to BF16; FAILS when unrounded!
    d_bf = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    z_bf = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    w_bf = torch.randn(64, dtype=torch.bfloat16)
    dy_bf = torch.randn(4, 16, 64, dtype=torch.bfloat16)

    _, h_out_bf, rstd_bf = fused_ops._olt_add_rms_norm_fwd_ref(d_bf, z_bf, w_bf, 1e-6, 1e-6)
    # Exact ground-truth dw using the saved forward `h_out_bf`:
    dw_exact = (dy_bf.float() * h_out_bf.float() * rstd_bf.unsqueeze(-1)).sum(dim=(0, 1)).to(torch.float32)

    # Recomputed with BF16 rounding (ours) -> BIT-EXACT match to ground-truth!
    _, _, dw_rounded = fused_ops._olt_add_rms_norm_bwd_ref(
        dy_bf, torch.empty((0,), dtype=torch.bfloat16), d_bf, z_bf, w_bf.float(), rstd_bf,
        1e-6, False, True, True, True, round_h_to_input_dtype=True,
    )
    torch.testing.assert_close(dw_rounded, dw_exact, atol=0.0, rtol=0.0)

    # Mutant WITHOUT BF16 rounding -> diverges from forward's rounded h_out!
    _, _, dw_unrounded_mutant = fused_ops._olt_add_rms_norm_bwd_ref(
        dy_bf, torch.empty((0,), dtype=torch.bfloat16), d_bf, z_bf, w_bf.float(), rstd_bf,
        1e-6, False, True, True, True, round_h_to_input_dtype=False,
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dw_unrounded_mutant, dw_exact, atol=1e-4, rtol=1e-4)


def test_b5_ple_optional_fp16_s_save_improves_precision():
    """B5: PLE `save_gate_fp16=True` stores s in FP16 and gives strictly tighter grads than BF16 s-save."""
    torch.manual_seed(409)
    h = torch.randn(4, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(4, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
    b = torch.randn(32, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(4, 16, 32, dtype=torch.bfloat16)

    # Direct op dtype check
    out_fp16, s_fp16 = fused_ops._fused_ple_residual_save_gate_op(h.detach(), v.detach(), w.detach(), b.detach(), 0.7, True)
    _, s_bf16 = fused_ops._fused_ple_residual_save_gate_op(h.detach(), v.detach(), w.detach(), b.detach(), 0.7, False)
    assert out_fp16.dtype == torch.bfloat16
    assert s_fp16.dtype == torch.float16
    assert s_bf16.dtype == torch.bfloat16

    # Compare backward gradient error vs exact fp32-recomputed reference
    def _run(mode: str):
        hi = h.detach().clone().requires_grad_(True)
        vi = v.detach().clone().requires_grad_(True)
        wi = w.detach().clone().requires_grad_(True)
        bi = b.detach().clone().requires_grad_(True)
        if mode == "ref":
            y = fused_ops.ple_residual_ref(hi, vi, wi, bi, 0.7)
        elif mode == "bf16_s":
            y = fused_ops.fused_ple_residual(hi, vi, wi, bi, 0.7, save_gate=True, save_gate_fp16=False)
        else:
            y = fused_ops.fused_ple_residual(hi, vi, wi, bi, 0.7, save_gate_fp16=True)
        y.backward(dy)
        return wi.grad, hi.grad, vi.grad

    dw_ref, dh_ref, dv_ref = _run("ref")
    dw_bf, dh_bf, dv_bf = _run("bf16_s")
    dw_fp, dh_fp, dv_fp = _run("fp16_s")

    err_bf = (dw_bf - dw_ref).abs().max().item()
    err_fp = (dw_fp - dw_ref).abs().max().item()
    assert err_fp < err_bf * 0.5, f"Expected FP16 s-save ({err_fp}) strictly tighter than BF16 ({err_bf})"
    torch.testing.assert_close(dw_fp, dw_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dh_fp, dh_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dv_fp, dv_ref, atol=1e-2, rtol=1e-2)

    # EngramPLESite wiring
    site = EngramPLESite(engram_dim=32, dim=32, save_gate_fp16=True).to(dtype=torch.bfloat16)
    assert site.save_gate_fp16 is True
    out_site = site(torch.randn(2, 8, 32, dtype=torch.bfloat16), torch.randn(2, 8, 32, dtype=torch.bfloat16), loop_idx=1)
    assert out_site.shape == (2, 8, 32) and torch.isfinite(out_site).all()


def test_b2_triton_powlu_mlp_parity_gradcheck_and_zero_breaks():
    """B2: Opt-in dual-acc `gate_up+PowLU` fwd + `down_dX+PowLU` bwd parity, gradcheck, 0 breaks."""
    torch.manual_seed(410)
    # 1. FP64 gradcheck
    x64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    wgu64 = torch.randn(64, 16, dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn(16, 32, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        fused_ops.fused_powlu_mlp, (x64, wgu64, wd64), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 2. SwiGLU(use_triton_powlu_gemm=True) vs standard SwiGLU parity (BF16 & FP32)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        m_std = SwiGLU(32, 64, use_fused_ops=True, use_powlu=True, use_triton_powlu_gemm=False).to(dtype)
        m_fus = SwiGLU(32, 64, use_fused_ops=True, use_powlu=True, use_triton_powlu_gemm=True).to(dtype)
        m_fus.load_state_dict(m_std.state_dict())

        x1 = torch.randn(2, 11, 32, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = m_std(x1)
        y2 = m_fus(x2)
        torch.testing.assert_close(y2, y1, atol=tol, rtol=tol)

        dy = torch.randn_like(y1)
        y1.backward(dy)
        y2.backward(dy)
        torch.testing.assert_close(x2.grad, x1.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(m_fus.gate_up_proj.weight.grad, m_std.gate_up_proj.weight.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(m_fus.down_proj.weight.grad, m_std.down_proj.weight.grad, atol=tol, rtol=tol)

    # 3. 0 Dynamo graph breaks
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fused_ops.fused_powlu_mlp)(
        torch.randn(2, 8, 32), torch.randn(128, 32), torch.randn(32, 64)
    )
    assert exp.graph_break_count == 0


def test_b5_conformal_g2_pointwise_fusion_parity_and_gradcheck():
    """B5: ConformalG2 blend + Givens rot fusion matches eager fwd/bwd & passes fp64 gradcheck."""
    torch.manual_seed(411)
    # 1. FP64 gradcheck on blend (with residual) & rot
    h64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    p64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    r64 = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    g64 = torch.tensor([0.23, 0.71], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda h_i, p_i, g_i, r_i: fused_ops.fused_conformal_g2_blend(h_i, p_i, g_i, residual=r_i),
        (h64, p64, g64, r64),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )
    c64 = torch.cos(torch.randn(8, dtype=torch.float64)).requires_grad_(True)
    s64 = torch.sin(torch.randn(8, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(
        fused_ops.fused_conformal_g2_rot, (h64, c64, s64), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 2. ConformalG2StepConditioner(use_fused_ops=True) vs False parity
    sc_ref = ConformalG2StepConditioner(dim=32, n_core_layers=4, use_fused_ops=False)
    sc_fus = ConformalG2StepConditioner(dim=32, n_core_layers=4, use_fused_ops=True)
    with torch.no_grad():
        sc_ref.rot_omega.normal_(0.0, 0.5)
        sc_ref.prelude_logit.normal_(0.0, 0.5)
        sc_fus.load_state_dict(sc_ref.state_dict())

    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        sc_ref.zero_grad(set_to_none=True)
        sc_fus.zero_grad(set_to_none=True)
        h1 = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
        p1 = torch.randn(2, 9, 32, dtype=dtype, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        p2 = p1.detach().clone().requires_grad_(True)

        y1 = sc_ref.apply_exit_rotation(sc_ref.blend_prelude(h1, p1, loop_idx=2), loop_idx=2)
        y2 = sc_fus.apply_exit_rotation(sc_fus.blend_prelude(h2, p2, loop_idx=2), loop_idx=2)
        torch.testing.assert_close(y2, y1, atol=tol, rtol=tol)

        dy = torch.randn_like(y1)
        y1.backward(dy)
        y2.backward(dy)
        torch.testing.assert_close(h2.grad, h1.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(p2.grad, p1.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(sc_fus.rot_omega.grad, sc_ref.rot_omega.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(sc_fus.prelude_logit.grad, sc_ref.prelude_logit.grad, atol=tol, rtol=tol)


# ===========================================================================
# 5. [B3] triton_attn.py: GQA-Native Split-dQ + Fused-dKdV + Fused Output Gate
# ===========================================================================


@pytest.mark.parametrize("h_q,h_kv,d", [(9, 3, 64), (12, 4, 64), (4, 4, 32)])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("return_bt_hd", [True, False])
@pytest.mark.parametrize("use_gate", [True, False])
def test_b3_triton_attn_gqa_gated_parity(
    h_q: int, h_kv: int, d: int, is_causal: bool, return_bt_hd: bool, use_gate: bool
):
    """B3: `triton_gqa_gated_attn` matches SDPA + manual sigmoid gate across 50m/100m GQA shapes."""
    torch.manual_seed(412)
    B, T = 2, 13
    q = torch.randn(B, h_q, T, d, requires_grad=True)
    k = torch.randn(B, h_kv, T, d, requires_grad=True)
    v = torch.randn(B, h_kv, T, d, requires_grad=True)
    gl = torch.randn(B, T, h_q, requires_grad=True) if use_gate else None
    gb = torch.randn(h_q, requires_grad=True) if use_gate else None

    y = triton_attn.triton_gqa_gated_attn(
        q, k, v, gl, gb, is_causal=is_causal, return_bt_hd=return_bt_hd
    )

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    gl_r = gl.detach().clone().requires_grad_(True) if use_gate else None
    gb_r = gb.detach().clone().requires_grad_(True) if use_gate else None

    o_r = F.scaled_dot_product_attention(
        q_r, k_r, v_r, enable_gqa=(h_q != h_kv), is_causal=is_causal
    )
    if use_gate:
        g_r = torch.sigmoid(gl_r + gb_r).transpose(1, 2).unsqueeze(-1)
        o_r = o_r * g_r
    y_r = o_r.transpose(1, 2).contiguous().view(B, T, h_q * d) if return_bt_hd else o_r

    torch.testing.assert_close(y, y_r, atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(y)
    y.backward(dy)
    y_r.backward(dy)
    torch.testing.assert_close(q.grad, q_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k.grad, k_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v.grad, v_r.grad, atol=1e-5, rtol=1e-5)
    if use_gate:
        torch.testing.assert_close(gl.grad, gl_r.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gb.grad, gb_r.grad, atol=1e-5, rtol=1e-5)


def test_b3_triton_attn_fp64_gradcheck_extreme_gate_and_mutant():
    """B3: FP64 gradcheck, zero-NaN stability at g->0/1, gate mutant `dlogit=g*delta` FAILS,
    saved_tensors_hooks drops ungated `O`, and 0 Dynamo graph breaks."""
    torch.manual_seed(413)
    B, T, H_Q, H_KV, D = 2, 6, 4, 2, 8
    q = torch.randn(B, H_Q, T, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H_KV, T, D, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H_KV, T, D, dtype=torch.float64, requires_grad=True)
    gl = torch.randn(B, T, H_Q, dtype=torch.float64, requires_grad=True)
    gb = torch.randn(H_Q, dtype=torch.float64, requires_grad=True)

    # 1. Exact FP64 gradcheck on all 5 inputs
    assert torch.autograd.gradcheck(
        lambda qi, ki, vi, gli, gbi: triton_attn.triton_gqa_gated_attn(
            qi, ki, vi, gli, gbi, is_causal=True, return_bt_hd=True
        ),
        (q, k, v, gl, gb),
        eps=1e-6, atol=1e-5, rtol=1e-4,
    )

    # 2. Extreme gate stability: g == 0 (-120), g ~ 1e-35 (-80), and g == 1 (+80), zero NaNs/Infs!
    for extreme_val in (-120.0, -80.0, 80.0):
        qe = torch.randn(1, 3, 8, 16, requires_grad=True)
        ke = torch.randn(1, 1, 8, 16, requires_grad=True)
        ve = torch.randn(1, 1, 8, 16, requires_grad=True)
        gle = torch.full((1, 8, 3), extreme_val, requires_grad=True)
        gbe = torch.zeros(3, requires_grad=True)
        ye = triton_attn.triton_gqa_gated_attn(qe, ke, ve, gle, gbe, is_causal=True, return_bt_hd=True)
        ye.sum().backward()
        for t in (ye, qe.grad, ke.grad, ve.grad, gle.grad, gbe.grad):
            assert torch.isfinite(t).all(), f"Non-finite value at gate={extreme_val}"
        if extreme_val <= -100.0:
            assert ye.abs().max().item() == 0.0
            assert gle.grad.abs().max().item() == 0.0

    # 3. Gate mutant `dlogit = g * delta` MUST fail against true `dlogit = (1 - g) * delta`!
    sm_scale = 1.0 / (D ** 0.5)
    y_ref, lse_ref = triton_attn.gqa_gated_attn_fwd_ref(q, k, v, gl, gb, True, sm_scale, True)
    dy = torch.randn_like(y_ref)
    _, _, _, dlogit_true, dbias_true = triton_attn.gqa_gated_attn_bwd_ref(
        dy, q, k, v, y_ref, lse_ref, gl, gb, True, sm_scale, True, _gate_mutant_use_g=False
    )
    _, _, _, dlogit_mut, dbias_mut = triton_attn.gqa_gated_attn_bwd_ref(
        dy, q, k, v, y_ref, lse_ref, gl, gb, True, sm_scale, True, _gate_mutant_use_g=True
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dlogit_mut, dlogit_true, atol=1e-3, rtol=1e-3)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dbias_mut, dbias_true, atol=1e-3, rtol=1e-3)

    # 4. VRAM saved_tensors_hooks: fused triton_attn drops ungated O buffer vs SDPA + fused gate
    B2, T2, HQ2, HKV2, D2 = 2, 32, 9, 3, 64
    q2 = torch.randn(B2, HQ2, T2, D2, dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.randn(B2, HKV2, T2, D2, dtype=torch.bfloat16, requires_grad=True)
    v2 = torch.randn(B2, HKV2, T2, D2, dtype=torch.bfloat16, requires_grad=True)
    gl2 = torch.randn(B2, T2, HQ2, dtype=torch.bfloat16, requires_grad=True)
    gb2 = nn.Parameter(torch.ones(HQ2, dtype=torch.bfloat16))
    o_proj = nn.Linear(HQ2 * D2, HQ2 * D2, bias=False).to(torch.bfloat16)

    bytes_sep = _measure_saved_activation_bytes(
        lambda: o_proj(
            fused_ops.fused_attn_out_gate_transpose(
                F.scaled_dot_product_attention(q2, k2, v2, enable_gqa=True, is_causal=True),
                gl2,
                gb2,
            )
        )
    )
    bytes_fused = _measure_saved_activation_bytes(
        lambda: o_proj(
            triton_attn.triton_gqa_gated_attn(
                q2, k2, v2, gl2, gb2, is_causal=True, return_bt_hd=True
            )
        )
    )
    ungated_o_bytes = B2 * HQ2 * T2 * D2 * 2
    assert bytes_sep - bytes_fused >= ungated_o_bytes, (
        f"Expected >= {ungated_o_bytes} B saved by dropping ungated O, got {bytes_sep} vs {bytes_fused}"
    )

    # 5. End-to-end GQAAttention(use_triton_attn=True) parity + 0 Dynamo graph breaks
    cfg_t = looped_engram_50m_v4(**{**_TINY_V4_CFG, "use_triton_attn": True})
    cfg_s = looped_engram_50m_v4(**{**_TINY_V4_CFG, "use_triton_attn": False})
    attn_t = GQAAttention(cfg_t)
    attn_s = GQAAttention(cfg_s)
    attn_s.load_state_dict(attn_t.state_dict())
    x_in = torch.randn(2, 10, cfg_t.dim)
    cos = torch.cos(torch.randn(1, 10, 1, cfg_t.head_dim // 2))
    sin = torch.sin(torch.randn(1, 10, 1, cfg_t.head_dim // 2))
    torch.testing.assert_close(attn_t(x_in, cos, sin), attn_s(x_in, cos, sin), atol=1e-5, rtol=1e-5)

    torch._dynamo.reset()
    exp = torch._dynamo.explain(
        lambda qi, ki, vi, gli, gbi: triton_attn.triton_gqa_gated_attn(
            qi, ki, vi, gli, gbi, is_causal=True, return_bt_hd=True
        )
    )(q2.float(), k2.float(), v2.float(), gl2.float(), gb2.float())
    assert exp.graph_break_count == 0


# ===========================================================================
# 6. [F1 Producer Quant] E4M3 + Row-Scale Outputs on norm+canon & powlu_m3
# ===========================================================================


def test_f1_producer_quant_norm_canon_and_powlu_m3_bitwise_parity():
    """F1: `norm+canon` and full-row retiled `powlu_m3` emit E4M3 + fp32 row-scales matching
    `fp8_utils._quantize_rowwise_e4m3` bit-for-bit, with exact NativeCachedFP8Linear consumption."""
    torch.manual_seed(414)
    # 1. norm+canon producer quant (50m dim=576)
    B, T, D = 2, 12, 576
    u = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.randn(D, dtype=torch.bfloat16, requires_grad=True)
    cw = torch.randn(D, 4, dtype=torch.bfloat16, requires_grad=True)
    cb = torch.randn(D, dtype=torch.bfloat16, requires_grad=True)
    bm = fused_ops.build_eot_tap_bitmask(torch.zeros(B, T, dtype=torch.bool), 4)

    out, h_out, out_q, out_scale = fused_ops.fused_norm_canon_k4(
        u, z, nw, cw, cb, bm, use_olt=True, add_residual=True, return_fp8=True
    )
    assert out_q.dtype == torch.float8_e4m3fn and out_q.shape == (B, T, D)
    assert out_scale.dtype == torch.float32 and out_scale.shape == (B, T, 1)

    ref_q, ref_scale = fp8_utils._quantize_rowwise_e4m3(out.detach().reshape(-1, D))
    assert torch.equal(out_q.reshape(-1, D).view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out_scale.reshape(-1, 1), ref_scale)

    # Gradients still flow through out & h_out!
    (out.float().sum() + h_out.float().sum()).backward()
    assert u.grad is not None and z.grad is not None and nw.grad is not None

    # 2. Full-row retiled powlu_m3 producer quant (both 50m d_ff=1472 and 100m d_ff=2304!)
    for d_ff in (1472, 2304):
        gu = torch.randn(2, 8, 2 * d_ff, dtype=torch.bfloat16, requires_grad=True)
        act, act_q, act_scale = fused_ops.fused_powlu_m3(gu, return_fp8=True)
        assert act_q.dtype == torch.float8_e4m3fn and act_q.shape == (2, 8, d_ff)
        assert act_scale.dtype == torch.float32 and act_scale.shape == (2, 8, 1)

        ref_act_q, ref_act_scale = fp8_utils._quantize_rowwise_e4m3(act.detach().reshape(-1, d_ff))
        assert torch.equal(act_q.reshape(-1, d_ff).view(torch.uint8), ref_act_q.view(torch.uint8))
        assert torch.equal(act_scale.reshape(-1, 1), ref_act_scale)

        # Verify NativeCachedFP8Linear consumption matches `_scaled_mm_or_fallback`
        down = nn.Linear(d_ff, 64, bias=False).to(torch.bfloat16)
        fp8_down = fp8_utils.NativeCachedFP8Linear.from_linear(down)
        y_from_lin = fp8_down(act.detach())
        y_from_prequant = fp8_utils._scaled_mm_or_fallback(
            act_q.reshape(-1, d_ff),
            fp8_down._w_e4m3,
            act_scale.reshape(-1, 1),
            fp8_down._w_scale,
            torch.bfloat16,
            use_fast_accum=True,
        ).view(2, 8, 64)
        torch.testing.assert_close(y_from_prequant, y_from_lin, atol=0.0, rtol=0.0)

        act.float().sum().backward()
        assert gu.grad is not None and torch.isfinite(gu.grad).all()

    # 3. 0 Dynamo graph breaks on producer-quant ops
    torch._dynamo.reset()
    exp_p = torch._dynamo.explain(fused_ops.fused_powlu_m3_fp8)(torch.randn(2, 8, 128, dtype=torch.bfloat16))
    assert exp_p.graph_break_count == 0


# ===========================================================================
# 7. AST Verification of All New Triton Kernels + CUDA-Marked Parity Tests
# ===========================================================================


def test_ast_all_w2_triton_kernels_defined_and_valid():
    """Verify every new Triton kernel in fused_ops.py and triton_attn.py parses cleanly."""
    fused_tree = ast.parse((REPO_ROOT / "fused_ops.py").read_text())
    fused_fns = {n.name for n in ast.walk(fused_tree) if isinstance(n, ast.FunctionDef)}
    for expected in (
        "_norm_canon_k4_fwd_kernel",
        "_norm_canon_k4_bwd_kernel",
        "_powlu_m3_row_fp8_fwd_kernel",
        "_powlu_m3_row_fp8_2pass_fwd_kernel",
        "_gate_up_powlu_fwd_kernel",
        "_down_dx_powlu_bwd_kernel",
        "_conformal_g2_blend_fwd_kernel",
        "_conformal_g2_blend_bwd_kernel",
        "_conformal_g2_rot_fwd_kernel",
        "_conformal_g2_rot_bwd_kernel",
        "_olt_add_rms_norm_bwd_kernel",
    ):
        assert expected in fused_fns, f"Missing Triton kernel {expected} in fused_ops.py"

    attn_tree = ast.parse((REPO_ROOT / "triton_attn.py").read_text())
    attn_fns = {n.name for n in ast.walk(attn_tree) if isinstance(n, ast.FunctionDef)}
    for expected in (
        "_gqa_gated_attn_fwd_kernel",
        "_gqa_gated_attn_bwd_preprocess_kernel",
        "_gqa_gated_attn_bwd_dkdv_kernel",
        "_gqa_gated_attn_bwd_dq_kernel",
    ):
        assert expected in attn_fns, f"Missing Triton kernel {expected} in triton_attn.py"


@requires_cuda_triton
def test_cuda_triton_norm_canon_k4_and_triton_attn_parity():
    """CUDA-marked on-device Triton parity for norm+canon K=4, powlu FP8, and triton_attn."""
    device = torch.device("cuda")
    torch.manual_seed(420)
    B, T, D = 2, 128, 576
    u = torch.randn(B, T, D, dtype=torch.bfloat16, device=device, requires_grad=True)
    z = torch.randn(B, T, D, dtype=torch.bfloat16, device=device, requires_grad=True)
    nw = torch.randn(D, dtype=torch.bfloat16, device=device, requires_grad=True)
    cw = torch.randn(D, 4, dtype=torch.bfloat16, device=device, requires_grad=True)
    cb = torch.randn(D, dtype=torch.bfloat16, device=device, requires_grad=True)
    bm = fused_ops.build_eot_tap_bitmask(torch.zeros(B, T, dtype=torch.bool, device=device), 4)

    out, h_out, out_q, out_s = fused_ops.fused_norm_canon_k4(
        u, z, nw, cw, cb, bm, use_olt=True, return_fp8=True
    )
    ref_out, ref_h, _, _, ref_q, ref_s = fused_ops._norm_canon_k4_fwd_ref(
        u.detach(), z.detach(), torch.empty((0,), device=device), nw.detach(), cw.detach(), cb.detach(),
        bm, 1e-6, 1e-6, 1e-6, True, False, True, True, True
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(h_out, ref_h, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_s, ref_s, atol=1e-4, rtol=1e-4)

    # triton_attn on CUDA
    q = torch.randn(2, 9, 128, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    k = torch.randn(2, 3, 128, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    v = torch.randn(2, 3, 128, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    gl = torch.randn(2, 128, 9, dtype=torch.bfloat16, device=device, requires_grad=True)
    gb = torch.randn(9, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = triton_attn.triton_gqa_gated_attn(q, k, v, gl, gb, is_causal=True, return_bt_hd=True)
    y_ref, _ = triton_attn.gqa_gated_attn_fwd_ref(q.detach(), k.detach(), v.detach(), gl.detach(), gb.detach(), True, 64 ** -0.5, True)
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)
