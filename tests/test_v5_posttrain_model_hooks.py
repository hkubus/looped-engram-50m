"""CPU unit & adversarial parity tests for Wave P2 Worktree WT-P2A (v5 core hooks).

Covers every item in WT-P2A:
  1. Live sm_120 Triton 3.8.0 MXFP8 strict tl.float32 bitcast fix (fp8_utils.py)
  2. P0-01: _load_from_state_dict pops loop_mtp_proj.weight when disabled
  3. P0-04: _run_sdpa_with_sink zero-copy T_q=1 GQA fast path + no repeat_interleave spy
  4. P0-06: flex_attention & masked/eager BF16 sink + deltaloop_v5 central-FD d_sink sign check
  5. P0-07: 2-doc packed SSMax doc-local pos_ids matches isolated single-doc <= 1e-5
  6. P0-09: HadaSmooth local-x decode equivalence + CUDAGraph post-capture fold invalidation
  7. P0-03 / P1-04 / P1-16: CUDAGraphDecodeRunner normed_h guard, EMA train freeze, auto max_kv_bytes
  8. P0-14: optim.py engram_uni_lr_mult routing & optimizer state resume
  9. P1-03: dispersion_loss_weight need_normed_h gated on targets is not None
 10. P1-17: LoopSpec start_loop/end_loop/coda_free_final & LoopedKVCache(num_loops=R_t) prefix reuse
 11. P1-10: losses.chunked_topk_kd_loss_multi forwards backend=mode
 12. P1-14: triton_ce.fused_linear_logprob m_new == -inf guard
 13. P2: _run_block_residual explicit checkpoint(x0_unit, *da_bank) args + engram.py c2 mask
"""

from __future__ import annotations

import ast
import copy
import inspect
import math
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

from config import ModelConfig, get_preset_config
from engram import EngramTableV4
import fp8_utils
import losses as losses_mod
from model import (
    CUDAGraphDecodeRunner,
    GQAAttention,
    LoopedKVCache,
    LoopedTransformer,
    ModelOutput,
    PlainTransformer,
    _build_doc_local_pos_ids,
    _exact_lse_sink_attn_chunk,
    _run_sdpa_with_sink,
    build_eot_doc_attn_mask,
    build_eot_doc_ids,
    build_model,
)
from optim import build_optimizer, load_optimizer_state_compat, resolve_engram_uni_lr_mult
import triton_ce


def _tiny_v5_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        max_seq_len=64,
        use_engram=True,
        engram_version=4,
        engram_d_uni=16,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=1,
        engram_in_core=True,
        engram_pre_coda_site=True,
        engram_pre_proj_ple=True,
        engram_ema_zero_mean=True,
        engram_split_uni_optim=True,
        step_cond_type="conformal_g2",
        conformal_g2_stationary=True,
        use_peri_ln=True,
        use_gated_attn=True,
        use_sink_logit=True,
        use_ssmax=True,
        use_deltaloop=True,
        deltaloop_v5=True,
        use_x0r=True,
        use_depth_attention=True,
        use_value_residual=True,
        prope_fraction=0.5,
        nope_layer_indices=(1,),
        coda_free_intermediate_exits=True,
        use_quad_rbf_head=True,
        use_hadasmooth=True,
        use_oec=True,
        dispersion_loss_weight=2e-3,
        loop_mtp_weight=0.05,
        eot_token_id=7,
        eot_token_ids=(7, 9),
        ce_chunk_size=64,
        ce_backend="chunked",
        use_fused_ops=False,
    )
    base.update(overrides)
    return get_preset_config("looped_engram_50m_v5", **base)


# ---------------------------------------------------------------------------
# 1. Live sm_120 Triton 3.8.0 MXFP8 strict tl.float32 bitcast fix
# ---------------------------------------------------------------------------


def test_fp8_mxfp8_triton_strict_fp32_bitcast_ast_and_cpu_parity():
    """Every bitcast=True in fp8_utils.py must operate on strictly 32-bit tl.float32/tl.int32."""
    src_path = Path(fp8_utils.__file__)
    src = src_path.read_text()
    tree = ast.parse(src)

    # Locate MXFP8 Triton kernels and verify no bare float literal in _tl_nan_max(..., 1.17549435e-38)
    mxfp8_kernels = {
        "_triton_quantize_mxfp8_1x32_kernel",
        "_triton_transpose_quantize_mxfp8_1x32_kernel",
    }
    found_kernels = {}
    bitcast_calls = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in mxfp8_kernels:
            found_kernels[node.name] = node
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "bitcast" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    bitcast_calls.append(node)

    assert set(found_kernels.keys()) == mxfp8_kernels
    assert len(bitcast_calls) >= 8

    for kname, fn_node in found_kernels.items():
        fn_src = ast.get_source_segment(src, fn_node)
        assert fn_src is not None
        # Bare Python float literal must NOT be passed directly into _tl_nan_max
        assert "_tl_nan_max(amax / 448.0, 1.17549435e-38)" not in fn_src, (
            f"{kname} still passes bare Python float literal into _tl_nan_max"
        )
        assert "tl.full((), 1.17549435e-38, tl.float32)" in fn_src
        assert ".to(tl.float32)" in fn_src
        assert "tl.full((), float(\"nan\"), tl.float32)" in fn_src

    # Check _tl_nan_amax also avoids bare float("nan") promotion
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_tl_nan_amax":
            amax_src = ast.get_source_segment(src, node)
            assert amax_src is not None
            assert 'tl.full((), float("nan"), tl.float32)' in amax_src
            break
    else:
        pytest.fail("_tl_nan_amax not found in fp8_utils.py")

    # CPU reference MXFP8 quantization sanity including zero, subnormal, and NaN rows
    torch.manual_seed(11)
    x = torch.randn(4, 64, dtype=torch.float32)
    x[1].zero_()
    x[2].fill_(1e-40)
    x[3, 5] = float("nan")
    q, s = fp8_utils._quantize_mxfp8_1x32_cpu(x)
    assert q.shape == (4, 64) and s.shape == (4, 2) and s.dtype == torch.uint8
    assert int(s[1, 0].item()) == 1  # min e8m0 scale for zero block
    assert int(s[2, 0].item()) == 1  # min e8m0 scale for subnormal block
    assert int(s[3, 0].item()) == 255  # NaN-poisoned block -> e8m0 = 255
    assert int(s[3, 1].item()) != 255  # healthy second block unaffected


# ---------------------------------------------------------------------------
# 2. P0-01: _load_from_state_dict pops loop_mtp_proj.weight when disabled
# ---------------------------------------------------------------------------


def test_p0_01_loop_mtp_proj_strict_load_and_mutant():
    """Stage 1/2 ckpt (loop_mtp_weight=0.05) loads strictly into SFT model (loop_mtp_weight=0.0)."""
    torch.manual_seed(21)
    cfg_pre = _tiny_v5_cfg(loop_mtp_weight=0.05)
    cfg_sft = _tiny_v5_cfg(loop_mtp_weight=0.0)
    m_pre = build_model(cfg_pre, load_canon_from_tokenizer=False).eval()
    m_sft = build_model(cfg_sft, load_canon_from_tokenizer=False).eval()

    sd_pre = m_pre.state_dict()
    assert "loop_mtp_proj.weight" in sd_pre
    assert m_sft.loop_mtp_proj is None

    # Strict load succeeds without mutating caller's dict
    m_sft.load_state_dict(sd_pre, strict=True)
    assert "loop_mtp_proj.weight" in sd_pre

    x = torch.randint(0, cfg_pre.vocab_size, (2, 10))
    with torch.no_grad():
        l_pre = m_pre(x, num_loops=4, return_logits=True).logits
        l_sft = m_sft(x, num_loops=4, return_logits=True).logits
    torch.testing.assert_close(l_sft, l_pre, atol=1e-5, rtol=1e-5)

    # Also works with a non-empty module prefix
    wrapper = nn.ModuleDict({"lm": build_model(cfg_sft, load_canon_from_tokenizer=False)})
    prefixed_sd = {f"lm.{k}": v for k, v in sd_pre.items()}
    wrapper.load_state_dict(prefixed_sd, strict=True)

    # Adversarial mutant 1: unrelated unexpected key must still fail strict load
    bad_sd = dict(sd_pre)
    bad_sd["bogus_extra.weight"] = torch.zeros(4, 4)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        m_sft.load_state_dict(bad_sd, strict=True)

    # Adversarial mutant 2: if cfg.loop_mtp_weight > 0 but loop_mtp_proj is None, must fail strict load
    m_broken = build_model(cfg_sft, load_canon_from_tokenizer=False)
    m_broken.cfg.loop_mtp_weight = 0.05
    with pytest.raises(RuntimeError, match="Unexpected key"):
        m_broken.load_state_dict(sd_pre, strict=True)


# ---------------------------------------------------------------------------
# 3. P0-04: Zero-copy T_q=1 GQA sink fast path + parity + spy mutant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [
        (torch.float32, 1e-6, 1e-6),
        (torch.float16, 1e-3, 1e-2),
        (torch.bfloat16, 1e-3, 1e-2),
    ],
)
def test_p0_04_sdpa_sink_tq1_zero_copy_gqa_parity_and_spy(dtype, atol, rtol):
    """T_q=1 zero-copy GQA sink path matches _exact_lse_sink_attn_chunk without repeat_interleave."""
    torch.manual_seed(42)
    B, H, H_kv, total_k, D = 3, 10, 2, 64, 64
    n_rep = H // H_kv
    sm_scale = 1.0 / math.sqrt(D)

    q = torch.randn(B, H, 1, D, dtype=dtype)
    k = torch.randn(B, H_kv, total_k, D, dtype=dtype)
    v = (torch.randn(B, H_kv, total_k, D) * 0.25).to(dtype)
    q = (q.float() / q.float().pow(2).mean(-1, keepdim=True).sqrt()).to(dtype)
    k = (k.float() / k.float().pow(2).mean(-1, keepdim=True).sqrt()).to(dtype)
    sink = torch.randn(H, dtype=torch.float32) * 0.5

    # Test 4D static decode boolean mask (with an all-False row to test sink NaN safety)
    mask_bool = torch.arange(total_k).view(1, 1, 1, total_k).expand(B, 1, 1, total_k) < 40
    mask_bool = mask_bool.clone()
    mask_bool[2, :, :, :] = False

    ref = _exact_lse_sink_attn_chunk(
        q,
        k.repeat_interleave(n_rep, dim=1),
        v.repeat_interleave(n_rep, dim=1),
        sink,
        sm_scale,
        mask_bool,
        None,
    )

    # Zero-copy spy: repeat_interleave MUST NOT be called on T_q=1 decode!
    def _forbid_repeat_interleave(*args, **kwargs):
        raise AssertionError("repeat_interleave must not be called on T_q=1 zero-copy GQA path")

    with mock.patch.object(torch.Tensor, "repeat_interleave", _forbid_repeat_interleave):
        out = _run_sdpa_with_sink(
            q, k, v, sink, enable_gqa=True, is_causal=False, attn_mask=mask_bool
        )
        # Also test unmasked dynamic decode (is_causal=False, total_k > 1)
        out_unmasked = _run_sdpa_with_sink(
            q, k, v, sink, enable_gqa=True, is_causal=False, attn_mask=None
        )
        # Also test causal T_q=1 with total_k > 1 (causal_offset=0 -> key 0 only)
        out_causal = _run_sdpa_with_sink(
            q, k, v, sink, enable_gqa=True, is_causal=True, attn_mask=None
        )
        # Also test 4D per-head float additive mask
        mask_float = torch.zeros(B, H, 1, total_k, dtype=torch.float32)
        mask_float[:, :, :, 30:] = float("-inf")
        out_fmask = _run_sdpa_with_sink(
            q, k, v, sink, enable_gqa=True, is_causal=False, attn_mask=mask_float
        )

    assert out.dtype == dtype and out.shape == (B, H, 1, D)
    assert torch.isfinite(out).all()
    assert (out[2] == 0.0).all()  # all-masked row routes 100% mass to zero-V sink
    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)
    assert (out.float() - ref.float()).abs().mean().item() <= (1e-6 if dtype == torch.float32 else 2e-4)

    ref_unmasked = _exact_lse_sink_attn_chunk(
        q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), sink, sm_scale, None, None
    )
    torch.testing.assert_close(out_unmasked.float(), ref_unmasked.float(), atol=atol, rtol=rtol)

    ref_causal = _exact_lse_sink_attn_chunk(
        q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), sink, sm_scale, None, 0
    )
    torch.testing.assert_close(out_causal.float(), ref_causal.float(), atol=atol, rtol=rtol)

    ref_fmask = _exact_lse_sink_attn_chunk(
        q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), sink, sm_scale, mask_float, None
    )
    torch.testing.assert_close(out_fmask.float(), ref_fmask.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("use_fused", [False, True])
def test_p0_04_end_to_end_bf16_v5_decode_zero_repeat_interleave(use_fused):
    """End-to-end BF16 50m_v5 T_q=1 decode (dynamic KV cache + CUDAGraphDecodeRunner) makes 0 repeat_interleave calls."""
    torch.manual_seed(43 + int(use_fused))
    cfg = _tiny_v5_cfg(
        dim=160,
        n_heads=10,
        n_kv_heads=2,
        d_ff=256,
        n_prelude_layers=1,
        n_core_layers=4,
        n_coda_layers=1,
        default_num_loops=4,
        use_sink_logit=True,
        use_deltaloop=True,
        deltaloop_v5=True,
        use_eot_doc_mask=False,
        use_fused_ops=use_fused,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False).to(torch.bfloat16).eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 8))
    next_tok = torch.randint(0, cfg.vocab_size, (2, 1))
    next_tok_2 = torch.randint(0, cfg.vocab_size, (2, 1))

    ri_calls: list[tuple] = []
    orig_ri = torch.Tensor.repeat_interleave

    def _spy_ri(self, *args, **kwargs):
        ri_calls.append((tuple(self.shape), args))
        return orig_ri(self, *args, **kwargs)

    # Path A: Dynamic LoopedKVCache under torch.no_grad()
    with torch.no_grad():
        dyn_cache = LoopedKVCache()
        _ = m(prompt, num_loops=4, past_key_values=dyn_cache, use_cache=True, return_logits=False)
        ri_calls.clear()
        with mock.patch.object(torch.Tensor, "repeat_interleave", _spy_ri):
            dyn_logits_1 = m(
                next_tok, num_loops=4, past_key_values=dyn_cache, use_cache=True, return_logits=True
            ).logits[:, -1, :]
            dyn_logits_2 = m(
                next_tok_2, num_loops=4, past_key_values=dyn_cache, use_cache=True, return_logits=True
            ).logits[:, -1, :]
    assert len(ri_calls) == 0, (
        f"Expected 0 Tensor.repeat_interleave calls on BF16 dynamic decode (use_fused={use_fused}), "
        f"got {len(ri_calls)}: {ri_calls[:4]}"
    )
    assert torch.isfinite(dyn_logits_1).all() and torch.isfinite(dyn_logits_2).all()

    # Path B: CUDAGraphDecodeRunner (runs under @torch.no_grad() with static KV cache)
    runner = CUDAGraphDecodeRunner(m, enabled=True)
    _ = runner.prefill(prompt, max_new_tokens=4, num_loops=4, dtype=torch.bfloat16)
    ri_calls.clear()
    with mock.patch.object(torch.Tensor, "repeat_interleave", _spy_ri):
        run_logits_1 = runner.decode_step(next_tok).logits.clone()
        run_logits_2 = runner.decode_step(next_tok_2).logits.clone()
    assert len(ri_calls) == 0, (
        f"Expected 0 Tensor.repeat_interleave calls on BF16 CUDAGraphDecodeRunner decode "
        f"(use_fused={use_fused}), got {len(ri_calls)}: {ri_calls[:4]}"
    )
    assert torch.isfinite(run_logits_1).all() and torch.isfinite(run_logits_2).all()
    torch.testing.assert_close(run_logits_1.float(), dyn_logits_1.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(run_logits_2.float(), dyn_logits_2.float(), atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 4. P0-06: flex_attention & masked/eager BF16 sink d_sink central-FD sign check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fused", [True, False])
@pytest.mark.parametrize("mode", ["flex", "sdpa_mask"])
@pytest.mark.parametrize("with_prev_p", [False, True])
def test_p0_06_bf16_sink_deltaloop_v5_dsink_central_fd_sign(use_fused, mode, with_prev_p):
    """BF16 sink_logit.grad matches FP64 central-FD sign & magnitude across flex & masked paths."""
    import torch.nn.attention.flex_attention as fa_mod

    torch.manual_seed(60 + int(use_fused) * 10 + (1 if mode == "flex" else 0) + int(with_prev_p) * 3)
    B, T, D, H, H_kv = 2, 16, 64, 4, 2
    eot = torch.zeros(B, T, dtype=torch.bool)
    eot[:, 7] = True
    doc_ids = build_eot_doc_ids(eot)
    am = build_eot_doc_attn_mask(doc_ids)

    class _MockAux:
        def __init__(self, lse):
            self.lse = lse

    def _mock_flex(q, k, v, block_mask=None, enable_gqa=False, return_aux=None, return_lse=False):
        n_rep = q.shape[1] // k.shape[1]
        ke = k.repeat_interleave(n_rep, dim=1) if (enable_gqa and n_rep > 1) else k
        ve = v.repeat_interleave(n_rep, dim=1) if (enable_gqa and n_rep > 1) else v
        c_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
        sc = torch.matmul(q.to(c_dt), ke.to(c_dt).transpose(-2, -1)) / math.sqrt(q.shape[-1])
        sc = sc.masked_fill(~block_mask, float("-inf"))
        lse = torch.logsumexp(sc, dim=-1)
        p = torch.exp(sc - lse.unsqueeze(-1))
        out = torch.matmul(p, ve.to(c_dt)).to(q.dtype)
        if return_aux is not None:
            return out, _MockAux(lse)
        if return_lse:
            return out, lse
        return out

    cfg = ModelConfig(
        dim=H * D,
        n_heads=H,
        n_kv_heads=H_kv,
        vocab_size=128,
        d_emb=32,
        use_gated_attn=True,
        use_sink_logit=True,
        use_deltaloop=True,
        deltaloop_v5=True,
        use_fused_ops=use_fused,
    )
    attn = GQAAttention(cfg).to(torch.bfloat16)
    attn.sink_logit.data = torch.tensor([0.5, -0.3, 0.2, -0.8], dtype=torch.float32)
    x = torch.randn(B, T, H * D, dtype=torch.bfloat16)
    cos = torch.ones(1, T, 1, D // 2, dtype=torch.float32)
    sin = torch.zeros(1, T, 1, D // 2, dtype=torch.float32)
    eras = torch.tensor([0.2, -0.4, 0.7, -0.1], dtype=torch.float32)
    prev_p = None
    if with_prev_p:
        raw_p = torch.randn(B, H, T, D, dtype=torch.float32)
        prev_p = (raw_p * torch.rsqrt(raw_p.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

    bm = am if mode == "flex" else None
    am_arg = None if mode == "flex" else am
    w_loss = torch.randn(B, T, H * D, dtype=torch.float32)
    s0 = attn.sink_logit.detach().clone()

    with mock.patch.object(fa_mod, "flex_attention", _mock_flex):
        out, *_ = attn(
            x,
            cos,
            sin,
            attn_mask=am_arg,
            block_mask=bm,
            delta_erasure_logit=eras,
            delta_prev_p=prev_p,
            return_delta_p=True,
        )
        loss0 = (out.float() * w_loss).sum()
        loss0.backward()
        g_auto = attn.sink_logit.grad.detach().clone()

        # Central finite difference in FP64 (exact ground truth)
        eps_fd = 1e-2
        g_fd = torch.zeros_like(s0)
        with torch.no_grad():
            attn_f = GQAAttention(cfg).double()
            attn_f.load_state_dict({k: v.double() for k, v in attn.state_dict().items()})
            xf = x.double()
            cosd, sind, erasd = cos.double(), sin.double(), eras.double()
            prev_pd = None if prev_p is None else prev_p.double()
            for hi in range(H):
                sp = s0.double()
                sp[hi] += eps_fd
                sm = s0.double()
                sm[hi] -= eps_fd
                attn_f.sink_logit.data.copy_(sp)
                op, *_ = attn_f(
                    xf, cosd, sind, attn_mask=am_arg, block_mask=bm,
                    delta_erasure_logit=erasd, delta_prev_p=prev_pd, return_delta_p=True,
                )
                lp = (op.double() * w_loss.double()).sum().item()
                attn_f.sink_logit.data.copy_(sm)
                om, *_ = attn_f(
                    xf, cosd, sind, attn_mask=am_arg, block_mask=bm,
                    delta_erasure_logit=erasd, delta_prev_p=prev_pd, return_delta_p=True,
                )
                lm = (om.double() * w_loss.double()).sum().item()
                g_fd[hi] = (lp - lm) / (2.0 * eps_fd)

    assert torch.isfinite(g_auto).all()
    # Every head with non-trivial true gradient must have identical sign & close magnitude (no -1068x flip!)
    for hi in range(H):
        if abs(g_fd[hi].item()) > 1e-6:
            assert g_auto[hi].item() * g_fd[hi].item() > 0.0, (
                f"Wrong d_sink sign on head {hi} ({mode}, fused={use_fused}): "
                f"auto={g_auto[hi].item():.3e} vs fd={g_fd[hi].item():.3e}"
            )
            rel = abs(g_auto[hi].item() - g_fd[hi].item()) / abs(g_fd[hi].item())
            assert rel < 0.15, (
                f"d_sink magnitude drift on head {hi} ({mode}, fused={use_fused}): "
                f"auto={g_auto[hi].item():.3e} vs fd={g_fd[hi].item():.3e} (rel={rel:.2f})"
            )


# ---------------------------------------------------------------------------
# 5. P0-07: 2-doc packed SSMax matches isolated single-doc <= 1e-5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fused", [False, True])
def test_p0_07_packed_2doc_ssmax_matches_isolated_single_doc(use_fused):
    """Packed [doc0, EOT, doc1] with use_ssmax+use_eot_doc_mask matches isolated [doc1] <= 1e-5."""
    torch.manual_seed(70 + int(use_fused))
    EOT_A, EOT_B = 7, 9
    cfg = _tiny_v5_cfg(
        use_ssmax=True,
        use_eot_doc_mask=True,
        eot_token_id=EOT_A,
        eot_token_ids=(EOT_A, EOT_B),
        use_fused_ops=use_fused,
        default_num_loops=2,
        max_seq_len=128,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    # Amplify SSMax slope so any global-pos distortion is unmistakably huge
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, GQAAttention) and mod.ssmax_s is not None:
                mod.ssmax_s.fill_(1.5)

    # Heterogeneous batch: row 0 has doc0 len=20, row 1 has doc0 len=12
    doc0_a = torch.randint(10, 200, (1, 20))
    doc1_a = torch.randint(10, 200, (1, 10))
    doc0_b = torch.randint(10, 200, (1, 12))
    doc1_b = torch.randint(10, 200, (1, 18))

    row0 = torch.cat([doc0_a, torch.tensor([[EOT_A]]), doc1_a], dim=1)  # len 31
    row1 = torch.cat([doc0_b, torch.tensor([[EOT_B]]), doc1_b], dim=1)  # len 31
    packed = torch.cat([row0, row1], dim=0)

    with torch.no_grad():
        packed_logits = m(packed, num_loops=2, return_logits=True).logits
        iso_a = m(doc1_a, num_loops=2, return_logits=True).logits
        iso_b = m(doc1_b, num_loops=2, return_logits=True).logits

        diff_a = (packed_logits[0:1, 21:] - iso_a).abs().max().item()
        diff_b = (packed_logits[1:2, 13:] - iso_b).abs().max().item()
        assert diff_a <= 1e-5, f"Row 0 packed doc1 vs isolated diff={diff_a:.2e}"
        assert diff_b <= 1e-5, f"Row 1 packed doc1 vs isolated diff={diff_b:.2e}"

        # Control mutant: explicit global position_ids must diverge strongly (> 1e-2)
        global_pos = torch.arange(packed.shape[1]).unsqueeze(0).expand_as(packed)
        global_logits = m(packed, num_loops=2, position_ids=global_pos, return_logits=True).logits
        ctrl_diff = (global_logits[0:1, 21:] - iso_a).abs().max().item()
        assert ctrl_diff > 1e-2, f"Control expected global SSMax distortion > 1e-2, got {ctrl_diff:.2e}"

        # Cached chunked prefill+decode with use_eot_doc_mask + use_ssmax matches uncached packed
        cache = LoopedKVCache()
        _ = m(row0[:, :21], num_loops=2, past_key_values=cache, use_cache=True, return_logits=False)
        cached_doc1 = []
        for t in range(21, row0.shape[1]):
            cached_doc1.append(
                m(row0[:, t : t + 1], num_loops=2, past_key_values=cache, use_cache=True, return_logits=True).logits
            )
        cached_doc1_t = torch.cat(cached_doc1, dim=1)
        assert (cached_doc1_t - iso_a).abs().max().item() <= 1e-5

    # Also verify PlainTransformer doc-local SSMax
    cfg_plain = ModelConfig(
        variant="plain_50m",
        is_looped=False,
        vocab_size=128,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_layers=2,
        max_seq_len=64,
        use_ssmax=True,
        use_eot_doc_mask=True,
        eot_token_id=EOT_A,
        eot_token_ids=(EOT_A, EOT_B),
        use_fused_ops=use_fused,
    )
    mp = PlainTransformer(cfg_plain).eval()
    p_doc0 = torch.randint(10, 120, (1, 15))
    p_doc1 = torch.randint(10, 120, (1, 8))
    p_pack = torch.cat([p_doc0, torch.tensor([[EOT_A]]), p_doc1], dim=1)
    with torch.no_grad():
        lp_pack = mp(p_pack, return_logits=True).logits[:, 16:]
        lp_iso = mp(p_doc1, return_logits=True).logits
    assert (lp_pack - lp_iso).abs().max().item() <= 1e-5


@pytest.mark.parametrize("use_fused", [False, True])
def test_p0_07_padded_packed_2doc_ssmax_parity_and_inductor(use_fused):
    """Right-padded and left-padded packed 2-doc (attention_mask!=None, position_ids=None) match isolated <= 1e-5."""
    torch.manual_seed(77 + int(use_fused))
    EOT_A, EOT_B, PAD = 7, 9, 0
    cfg = _tiny_v5_cfg(
        use_ssmax=True,
        use_eot_doc_mask=True,
        eot_token_id=EOT_A,
        eot_token_ids=(EOT_A, EOT_B),
        use_fused_ops=use_fused,
        default_num_loops=2,
        max_seq_len=128,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, GQAAttention) and mod.ssmax_s is not None:
                mod.ssmax_s.fill_(1.5)

    doc0_a = torch.randint(10, 200, (1, 18))
    doc1_a = torch.randint(10, 200, (1, 10))
    doc0_b = torch.randint(10, 200, (1, 11))
    doc1_b = torch.randint(10, 200, (1, 14))
    pad6 = torch.full((1, 6), PAD, dtype=torch.long)
    pad9 = torch.full((1, 9), PAD, dtype=torch.long)

    # Right-padded packed 2-doc batch (len 35 per row: row0 has 29 real + 6 pad, row1 has 26 real + 9 pad)
    r_row0 = torch.cat([doc0_a, torch.tensor([[EOT_A]]), doc1_a, pad6], dim=1)
    r_row1 = torch.cat([doc0_b, torch.tensor([[EOT_B]]), doc1_b, pad9], dim=1)
    r_packed = torch.cat([r_row0, r_row1], dim=0)
    r_mask = torch.zeros_like(r_packed, dtype=torch.long)
    r_mask[0, :29] = 1
    r_mask[1, :26] = 1

    # Left-padded packed 2-doc batch (row0 has 6 pad + 29 real, row1 has 9 pad + 26 real)
    l_row0 = torch.cat([pad6, doc0_a, torch.tensor([[EOT_A]]), doc1_a], dim=1)
    l_row1 = torch.cat([pad9, doc0_b, torch.tensor([[EOT_B]]), doc1_b], dim=1)
    l_packed = torch.cat([l_row0, l_row1], dim=0)
    l_mask = torch.zeros_like(l_packed, dtype=torch.long)
    l_mask[0, 6:] = 1
    l_mask[1, 9:] = 1

    with torch.no_grad():
        iso0_a = m(doc0_a, num_loops=2, return_logits=True).logits
        iso1_a = m(doc1_a, num_loops=2, return_logits=True).logits
        iso0_b = m(doc0_b, num_loops=2, return_logits=True).logits
        iso1_b = m(doc1_b, num_loops=2, return_logits=True).logits

        # 0 .item() calls inside _build_doc_local_pos_ids (spy on Tensor.item during forward)
        r_logits = m(r_packed, attention_mask=r_mask, num_loops=2, return_logits=True).logits
        assert torch.isfinite(r_logits).all()
        assert (r_logits[0:1, :18] - iso0_a).abs().max().item() <= 1e-5
        assert (r_logits[0:1, 19:29] - iso1_a).abs().max().item() <= 1e-5
        assert (r_logits[1:2, :11] - iso0_b).abs().max().item() <= 1e-5
        assert (r_logits[1:2, 12:26] - iso1_b).abs().max().item() <= 1e-5

        l_logits = m(l_packed, attention_mask=l_mask, num_loops=2, return_logits=True).logits
        assert torch.isfinite(l_logits).all()
        assert (l_logits[0:1, 6:24] - iso0_a).abs().max().item() <= 1e-5
        assert (l_logits[0:1, 25:35] - iso1_a).abs().max().item() <= 1e-5
        assert (l_logits[1:2, 9:20] - iso0_b).abs().max().item() <= 1e-5
        assert (l_logits[1:2, 21:35] - iso1_b).abs().max().item() <= 1e-5

        # Cached prefill + decode on left-padded 2-doc batch matches isolated doc1 <= 1e-5
        cache = LoopedKVCache()
        _ = m(
            l_packed[:, :25],
            attention_mask=l_mask[:, :25],
            num_loops=2,
            past_key_values=cache,
            use_cache=True,
            return_logits=False,
        )
        step_logits = []
        for t in range(25, l_packed.shape[1]):
            step_logits.append(
                m(
                    l_packed[:, t : t + 1],
                    attention_mask=l_mask[:, t : t + 1],
                    num_loops=2,
                    past_key_values=cache,
                    use_cache=True,
                    return_logits=True,
                ).logits
            )
        cat_logits = torch.cat(step_logits, dim=1)
        assert (cat_logits[0:1] - iso1_a).abs().max().item() <= 1e-5
        assert (cat_logits[1:2] - iso1_b[:, 4:]).abs().max().item() <= 1e-5

    # PlainTransformer right-padded 2-doc parity
    cfg_plain = ModelConfig(
        variant="plain_50m",
        is_looped=False,
        vocab_size=256,
        d_emb=32,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_layers=2,
        max_seq_len=64,
        use_ssmax=True,
        use_eot_doc_mask=True,
        eot_token_id=EOT_A,
        eot_token_ids=(EOT_A, EOT_B),
        use_fused_ops=use_fused,
    )
    mp = PlainTransformer(cfg_plain).eval()
    with torch.no_grad():
        for mod in mp.modules():
            if isinstance(mod, GQAAttention) and mod.ssmax_s is not None:
                mod.ssmax_s.fill_(1.5)
        lp_r = mp(r_packed, attention_mask=r_mask, return_logits=True).logits
        lp_iso1_a = mp(doc1_a, return_logits=True).logits
        lp_iso1_b = mp(doc1_b, return_logits=True).logits
        assert (lp_r[0:1, 19:29] - lp_iso1_a).abs().max().item() <= 1e-5
        assert (lp_r[1:2, 12:26] - lp_iso1_b).abs().max().item() <= 1e-5

    # 0 .item() calls + clean torch.compile(backend="inductor") on _build_doc_local_pos_ids
    if not use_fused:
        eot_r = (r_packed.eq(EOT_A) | r_packed.eq(EOT_B)) & r_mask.bool()
        eot_l = (l_packed.eq(EOT_A) | l_packed.eq(EOT_B)) & l_mask.bool()
        item_calls = []
        orig_item = torch.Tensor.item

        def _forbid_item(self, *args, **kwargs):
            item_calls.append(tuple(self.shape))
            return orig_item(self, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "item", _forbid_item):
            pos_r = _build_doc_local_pos_ids(eot_r, valid_mask=r_mask.bool())
            pos_l = _build_doc_local_pos_ids(eot_l, valid_mask=l_mask.bool())
        assert len(item_calls) == 0, f"Expected 0 .item() calls, got {len(item_calls)}"
        assert torch.equal(pos_r[0, 19:29], torch.arange(10))
        assert torch.equal(pos_l[0, 6:24], torch.arange(18))
        assert torch.equal(pos_l[0, 25:35], torch.arange(10))

        compiled_pos_fn = torch.compile(_build_doc_local_pos_ids, backend="inductor", fullgraph=True)
        torch.testing.assert_close(compiled_pos_fn(eot_r, r_mask.bool()), pos_r)
        torch.testing.assert_close(compiled_pos_fn(eot_l, l_mask.bool()), pos_l)

        # Full-model torch.compile(backend="inductor") right-padded forward parity
        @torch.compile(backend="inductor")
        def _compiled_fwd(ids, am):
            return m(ids, attention_mask=am, num_loops=2, return_logits=True).logits

        with torch.no_grad():
            c_logits = _compiled_fwd(r_packed, r_mask)
        assert (c_logits[0:1, 19:29] - iso1_a).abs().max().item() <= 1e-5
        assert (c_logits[1:2, 12:26] - iso1_b).abs().max().item() <= 1e-5


# ---------------------------------------------------------------------------
# 6. P0-09: HadaSmooth local-x decode + CUDAGraph post-capture fold invalidation
# ---------------------------------------------------------------------------


def test_p0_09_hadasmooth_local_x_decode_and_post_capture_invalidation():
    """Unfolded T=1 decode rotates local x (not W), keeps normed_h unrotated, invalidates on fold."""
    torch.manual_seed(90)
    cfg = _tiny_v5_cfg(
        use_hadasmooth=True,
        use_tiered_quad_head=True,
        tiered_quad_k=256,
        vocab_size=512,
        use_eot_doc_mask=False,
        default_num_loops=2,
    )
    m_unfolded = build_model(cfg, load_canon_from_tokenizer=False).eval()
    with torch.no_grad():
        # Give non-zero head_shortlist weight so shortlist residual is exercised!
        assert m_unfolded.head_shortlist is not None
        m_unfolded.head_shortlist.weight.normal_(0.0, 0.2)

    m_folded = copy.deepcopy(m_unfolded).eval()
    m_folded.fold_hadasmooth_offline()
    assert m_unfolded._hadasmooth_folded_py is False
    assert m_folded._hadasmooth_folded_py is True

    # T=1 decode (N_tok=2 < 64 emb_proj_out_quad & < 128 head_shortlist): must NOT call _hadasmooth_weight
    x_tok = torch.randint(0, cfg.vocab_size, (2, 1))
    orig_hw = m_unfolded._hadasmooth_weight
    hw_calls = []

    def _spy_hw(w, dt):
        hw_calls.append(tuple(w.shape))
        return orig_hw(w, dt)

    with torch.no_grad(), mock.patch.object(m_unfolded, "_hadasmooth_weight", side_effect=_spy_hw):
        out_u = m_unfolded(x_tok, num_loops=2, return_logits=True, return_final_hidden=True)
    with torch.no_grad():
        out_f = m_folded(x_tok, num_loops=2, return_logits=True, return_final_hidden=True)

    assert len(hw_calls) == 0, f"Expected 0 _hadasmooth_weight calls during T=1 decode, got {hw_calls}"
    torch.testing.assert_close(out_u.logits, out_f.logits, atol=1e-5, rtol=1e-5)
    # Returned final_normed_hidden must stay UNROTATED and identical to folded model!
    assert out_u.final_normed_hidden is not None and out_f.final_normed_hidden is not None
    torch.testing.assert_close(out_u.final_normed_hidden, out_f.final_normed_hidden, atol=1e-6, rtol=1e-6)

    # Large batch where N_tok >= emb_proj_out_quad rows (64) but < head_shortlist (256):
    # emb_proj_out_quad rotates W, head_shortlist rotates local x; exact match with folded!
    x_mid = torch.randint(0, cfg.vocab_size, (4, 20))  # 80 tokens: >=64, <256
    hw_calls.clear()
    with torch.no_grad(), mock.patch.object(m_unfolded, "_hadasmooth_weight", side_effect=_spy_hw):
        out_u_mid = m_unfolded(x_mid, num_loops=2, return_logits=True)
    with torch.no_grad():
        out_f_mid = m_folded(x_mid, num_loops=2, return_logits=True)
    assert (64, 64) in hw_calls and (256, 64) not in hw_calls
    torch.testing.assert_close(out_u_mid.logits, out_f_mid.logits, atol=1e-5, rtol=1e-5)

    # Post-capture fold invalidation mutant in CUDAGraphDecodeRunner
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    next_tok = torch.randint(0, cfg.vocab_size, (1, 1))
    m_live = copy.deepcopy(m_unfolded).eval()
    runner = CUDAGraphDecodeRunner(m_live, enabled=True)
    _ = runner.prefill(prompt, max_new_tokens=4, num_loops=2)
    entry = runner._active_entry
    assert entry is not None
    assert runner._weight_ptrs is not None and runner._weight_ptrs[-1] is False

    # Simulate captured graph on entry
    entry.captured = True
    entry.graph = object()

    # In-place fold keeps weight data_ptr() identical while flipping _hadasmooth_folded_py
    w_ptr_before = m_live.emb_proj_out_quad.weight.data_ptr()
    m_live.fold_hadasmooth_offline()
    assert m_live.emb_proj_out_quad.weight.data_ptr() == w_ptr_before
    assert m_live._hadasmooth_folded_py is True

    # Mutant path A: decode_step directly WITHOUT sync_weights() must still detect flip & invalidate!
    step_out = runner.decode_step(next_tok)
    assert entry.captured is False and entry.graph is None
    assert runner._weight_ptrs[-1] is True

    # Verify decoded logits match fresh dynamic decode on folded model (zero H^2=I cancellation!)
    with torch.no_grad():
        ref_logits = m_folded(torch.cat([prompt, next_tok], dim=1), num_loops=2, return_logits=True).logits[:, -1, :]
    torch.testing.assert_close(step_out.logits, ref_logits, atol=1e-5, rtol=1e-5)

    # Mutant path B: sync_weights() explicitly returns True when fold bit flips
    m_live2 = copy.deepcopy(m_unfolded).eval()
    runner2 = CUDAGraphDecodeRunner(m_live2, enabled=True)
    _ = runner2.prefill(prompt, max_new_tokens=4, num_loops=2)
    assert runner2.sync_weights() is False
    m_live2.fold_hadasmooth_offline()
    assert runner2.sync_weights() is True


# ---------------------------------------------------------------------------
# 7. P0-03 / P1-04 / P1-16: CUDAGraphDecodeRunner normed_h, EMA guard, auto KV cap
# ---------------------------------------------------------------------------


def test_p0_03_p1_04_p1_16_cudagraph_runner_hooks():
    """Verify normed_h kwarg guard, EMA training-mode freeze, and CUDA auto max_kv_bytes."""
    torch.manual_seed(103)

    # P0-03: Legacy stub model whose _project_logits_from_emb does NOT accept normed_h
    class _LegacyStubLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.proj = nn.Linear(16, 32, bias=False)
            self.cfg = ModelConfig(variant="plain_50m", is_looped=False, vocab_size=32, d_emb=16, dim=16, n_heads=2, n_kv_heads=2, d_ff=32, n_layers=1, max_seq_len=32)

            class _FakeRope:
                def ensure_capacity(self, *a, **kw):
                    pass

                def forward_positions(self, *a, **kw):
                    return None, None

            self.rope = _FakeRope()

        def _project_logits_from_emb(self, h_emb, q_emb=None, *, weight_h2=None):
            return self.proj(h_emb)

        def forward(
            self,
            input_ids,
            *,
            use_cache=False,
            past_key_values=None,
            return_logits=False,
            return_final_hidden=False,
            attention_mask=None,
            position_ids=None,
        ):
            h = self.emb(input_ids)
            if past_key_values is not None:
                if not past_key_values._in_graph_capture:
                    past_key_values.advance(input_ids.shape[1])
            return ModelOutput(final_hidden=h, final_normed_hidden=h, past_key_values=past_key_values)

    stub = _LegacyStubLM().eval()
    r_stub = CUDAGraphDecodeRunner(stub, enabled=True)
    assert r_stub.compatible is True
    assert r_stub._normed_proj_ok is False
    out0 = r_stub.prefill(torch.randint(0, 32, (1, 4)), max_new_tokens=3)
    out1 = r_stub.decode_step(torch.randint(0, 32, (1, 1)))
    assert out0.logits.shape == (1, 32) and out1.logits.shape == (1, 32)

    # P1-04: Training-mode model with engram_ema_zero_mean=True must NOT mutate EMA during decode
    cfg_v5 = _tiny_v5_cfg(
        use_eot_doc_mask=False,
        engram_ema_zero_mean=True,
        use_tiered_quad_head=True,
        tiered_quad_k=256,
        vocab_size=512,
        default_num_loops=2,
    )
    m_train = build_model(cfg_v5, load_canon_from_tokenizer=False)
    m_train.train()
    assert m_train.training is True
    assert isinstance(m_train.engram_table, EngramTableV4)
    assert m_train.engram_table._ema_update_active is True

    steps_before = m_train.engram_table.ema_steps.clone()
    uni_before = m_train.engram_table.ema_mean_uni.clone()
    hash_before = m_train.engram_table.ema_mean_hash.clone()

    runner_v5 = CUDAGraphDecodeRunner(m_train, enabled=True)
    assert runner_v5._normed_proj_ok is True
    _ = runner_v5.prefill(torch.randint(0, cfg_v5.vocab_size, (1, 4)), max_new_tokens=4, num_loops=2)
    for _ in range(3):
        _ = runner_v5.decode_step(torch.randint(0, cfg_v5.vocab_size, (1, 1)))

    assert torch.equal(m_train.engram_table.ema_steps, steps_before)
    assert torch.equal(m_train.engram_table.ema_mean_uni, uni_before)
    assert torch.equal(m_train.engram_table.ema_mean_hash, hash_before)
    assert m_train.engram_table._ema_update_active is True  # restored cleanly

    # P1-16: Auto-size max_kv_bytes = min(16 GiB, 20% free VRAM) on CUDA + explicit override
    gib = 1024 ** 3
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(90 * gib, 96 * gib)):
            assert CUDAGraphDecodeRunner._auto_max_kv_bytes(torch.device("cuda:0")) == 16 * gib
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(8 * gib, 10 * gib)):
            assert CUDAGraphDecodeRunner._auto_max_kv_bytes(torch.device("cuda:0")) == (8 * gib) // 5
        with mock.patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError("mock err")):
            assert CUDAGraphDecodeRunner._auto_max_kv_bytes(torch.device("cuda:0")) == 2 * gib

    r_override = CUDAGraphDecodeRunner(m_train, enabled=True, max_kv_bytes=123456)
    assert r_override.max_kv_bytes == 123456


# ---------------------------------------------------------------------------
# 8. P0-14: optim.py engram_uni_lr_mult routing & resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_p0_14_optim_engram_uni_lr_mult_routing_and_resume(opt_name):
    """Verify engram_uni_lr_mult resolution, group routing, step isolation, and resume."""
    torch.manual_seed(140)
    assert resolve_engram_uni_lr_mult(5.0, None) == 1.0
    assert resolve_engram_uni_lr_mult(1.0, None) == 1.0
    assert resolve_engram_uni_lr_mult(0.05, None) == pytest.approx(0.05)
    assert resolve_engram_uni_lr_mult(0.0, None) == 0.0
    assert resolve_engram_uni_lr_mult(0.0, 0.25) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        resolve_engram_uni_lr_mult(1.0, -0.1)

    cfg = _tiny_v5_cfg(engram_split_uni_optim=True, default_num_loops=2)
    m = build_model(cfg, load_canon_from_tokenizer=False)
    lr = 1e-3

    def _find_param_group(opt, param):
        for g in opt.param_groups:
            if any(p is param for p in g["params"]):
                return g
        return None

    uni_p = m.engram_table.engram_uni.weight
    hash_p = m.engram_table.engram_hash.weight

    # Case 1: Pretrain default (engram_lr_mult=5.0, engram_uni_lr_mult=None) -> 1.0x decay group
    opt1 = build_optimizer(m, optimizer_name=opt_name, lr=lr, engram_lr_mult=5.0, weight_decay=0.1)
    g_uni1 = _find_param_group(opt1, uni_p)
    g_hash1 = _find_param_group(opt1, hash_p)
    assert g_uni1 is not None and g_uni1["name"] == ("adamw_decay" if opt_name == "muon" else "backbone_decay")
    assert g_uni1["lr"] == pytest.approx(lr) and g_uni1["weight_decay"] == pytest.approx(0.1)
    assert g_hash1 is not None and g_hash1["name"] == "engram_tables" and g_hash1["lr"] == pytest.approx(5.0 * lr)

    # Case 2: Damped SFT (engram_lr_mult=0.05, engram_uni_lr_mult=None) -> engram_uni at 0.05x (NO 1.0x leak!)
    opt2 = build_optimizer(m, optimizer_name=opt_name, lr=lr, engram_lr_mult=0.05, weight_decay=0.1)
    g_uni2 = _find_param_group(opt2, uni_p)
    g_hash2 = _find_param_group(opt2, hash_p)
    assert g_uni2 is not None and g_uni2["name"] == "engram_uni"
    assert g_uni2["lr"] == pytest.approx(0.05 * lr) and g_uni2["weight_decay"] == pytest.approx(0.1)
    assert g_uni2["lazy_lion"] is False and g_uni2["row_sparse"] is False
    assert g_hash2 is not None and g_hash2["lr"] == pytest.approx(0.05 * lr)

    # Case 3: Frozen Engram (engram_lr_mult=0.0, engram_uni_lr_mult=None) -> engram_uni at 0.0x, wd=0.0
    opt3 = build_optimizer(m, optimizer_name=opt_name, lr=lr, engram_lr_mult=0.0, weight_decay=0.1)
    g_uni3 = _find_param_group(opt3, uni_p)
    assert g_uni3 is not None and g_uni3["name"] == "engram_uni"
    assert g_uni3["lr"] == 0.0 and g_uni3["weight_decay"] == 0.0

    # Case 4: Independent KD (engram_lr_mult=0.0, engram_uni_lr_mult=0.25) -> uni updates, hash frozen!
    opt4 = build_optimizer(
        m, optimizer_name=opt_name, lr=lr, engram_lr_mult=0.0, engram_uni_lr_mult=0.25, weight_decay=0.1
    )
    g_uni4 = _find_param_group(opt4, uni_p)
    g_hash4 = _find_param_group(opt4, hash_p)
    assert g_uni4 is not None and g_uni4["name"] == "engram_uni" and g_uni4["lr"] == pytest.approx(0.25 * lr)
    assert g_hash4 is not None and g_hash4["lr"] == 0.0

    uni_before = uni_p.detach().clone()
    hash_before = hash_p.detach().clone()
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))
    m(x, targets=y, num_loops=2).loss.backward()
    opt4.step()
    assert (uni_p.detach() - uni_before).abs().max().item() > 0.0
    assert torch.equal(hash_p.detach(), hash_before)

    # Case 5: Optimizer state resume (both exact AND non-exact name-based alignment) preserves engram_uni state
    saved_opt_sd = opt4.state_dict()
    saved_model_sd = m.state_dict()
    m2 = build_model(cfg, load_canon_from_tokenizer=False)
    m2.load_state_dict(saved_model_sd)
    opt4_resume = build_optimizer(
        m2, optimizer_name=opt_name, lr=lr, engram_lr_mult=0.0, engram_uni_lr_mult=0.25, weight_decay=0.1
    )
    mode = load_optimizer_state_compat(opt4_resume, saved_opt_sd, m2, saved_model_sd=saved_model_sd)
    assert mode == "exact"
    uni_p2 = m2.engram_table.engram_uni.weight
    assert "exp_avg" in opt4_resume.state[uni_p2]
    torch.testing.assert_close(opt4_resume.state[uni_p2]["exp_avg"], opt4.state[uni_p]["exp_avg"])

    # Non-exact layout (adds engram_ple group on resume) exercises _partition_saved_param_names with engram_uni
    opt4_nonexact = build_optimizer(
        m2,
        optimizer_name=opt_name,
        lr=lr,
        engram_lr_mult=0.0,
        engram_uni_lr_mult=0.25,
        engram_ple_lr_mult=0.1,
        weight_decay=0.1,
    )
    mode_ne = load_optimizer_state_compat(opt4_nonexact, saved_opt_sd, m2, saved_model_sd=saved_model_sd)
    assert "matched=" in mode_ne or mode_ne == "exact"
    assert "exp_avg" in opt4_nonexact.state[uni_p2]
    torch.testing.assert_close(opt4_nonexact.state[uni_p2]["exp_avg"], opt4.state[uni_p]["exp_avg"])


# ---------------------------------------------------------------------------
# 9. P1-03: dispersion_loss_weight need_normed_h gated on targets is not None
# ---------------------------------------------------------------------------


def test_p1_03_dispersion_need_normed_h_gated_on_targets():
    """When head_shortlist is None and targets is None, final_normed_hidden is not allocated."""
    torch.manual_seed(1030)
    cfg = _tiny_v5_cfg(
        dispersion_loss_weight=2e-3,
        use_tiered_quad_head=False,
        default_num_loops=2,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    assert m.head_shortlist is None
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))

    with torch.no_grad():
        out_infer = m(x, targets=None, num_loops=2, return_logits=False, return_final_hidden=True)
        assert out_infer.final_hidden is not None
        assert out_infer.final_normed_hidden is None

        out_train = m(x, targets=y, num_loops=2, return_logits=False, return_final_hidden=True)
        assert out_train.final_normed_hidden is not None

    # With head_shortlist present, final_normed_hidden must still be returned even when targets=None
    cfg_sl = _tiny_v5_cfg(
        dispersion_loss_weight=2e-3,
        use_tiered_quad_head=True,
        tiered_quad_k=256,
        vocab_size=512,
        default_num_loops=2,
    )
    m_sl = build_model(cfg_sl, load_canon_from_tokenizer=False).eval()
    with torch.no_grad():
        out_sl = m_sl(x, targets=None, num_loops=2, return_logits=False, return_final_hidden=True)
        assert out_sl.final_normed_hidden is not None


# ---------------------------------------------------------------------------
# 10. P1-17: LoopSpec start_loop / end_loop / coda_free_final & prefix reuse
# ---------------------------------------------------------------------------


def test_p1_17_loopspec_start_end_coda_free_final_and_prefix_reuse():
    """Verify LoopedKVCache(num_loops=R_t) accepts R_d<=R_t, coda_free_final, and exact prefix reuse."""
    torch.manual_seed(117)
    cfg = _tiny_v5_cfg(
        default_num_loops=4,
        coda_free_intermediate_exits=True,
        use_depth_attention=True,
        deltaloop_v5=True,
        use_x0r=True,
        use_engram=True,
        use_ssmax=True,
        use_sink_logit=True,
        use_value_residual=True,
        use_eot_doc_mask=False,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    seq = torch.randint(0, cfg.vocab_size, (2, 12))
    prompt = seq[:, :6]
    chunk = seq[:, 6:10]
    tail = seq[:, 10:12]

    with torch.no_grad():
        # (a) LoopedKVCache(num_loops=4) accepts R_draft=2 with coda_free_final=True without touching coda KV
        c_draft = LoopedKVCache(num_loops=4)
        out_draft0 = m(
            prompt, num_loops=2, coda_free_final=True, past_key_values=c_draft, use_cache=True, return_logits=True
        )
        assert c_draft.num_loops == 4
        assert not any(k[0] == "coda" for k in c_draft.kv), "coda_free_final=True must not write coda KV"
        assert ("core", 1, 0) in c_draft.kv and ("core", 2, 0) not in c_draft.kv

        # Exceeding cache.num_loops still raises ValueError
        with pytest.raises(ValueError, match="num_loops"):
            m(tail, num_loops=5, past_key_values=c_draft, use_cache=True)

        # Coda-free draft logits match exit 2 (index 1) from full 4-loop coda-free intermediate exits
        full_exits = m(prompt, num_loops=4, return_logits=False, return_exit_hiddens=True)
        assert full_exits.exit_hiddens is not None
        draft_h_ref = full_exits.exit_hiddens[1]
        draft_q_ref = full_exits.exit_quad_hiddens[1]
        draft_n_ref = None if full_exits.exit_normed_hiddens is None else full_exits.exit_normed_hiddens[1]
        draft_logits_ref = m._project_logits_from_emb(draft_h_ref, draft_q_ref, normed_h=draft_n_ref)
        torch.testing.assert_close(out_draft0.logits, draft_logits_ref, atol=1e-5, rtol=1e-5)

        # (b) Exact 2-stage prefix-reusing verify on a warm cache:
        # Reference: prefill prompt at R=4, then chunk at R=4, then tail at R=4
        c_ref = LoopedKVCache(num_loops=4)
        _ = m(prompt, num_loops=4, past_key_values=c_ref, use_cache=True, return_logits=False)
        ref_chunk = m(chunk, num_loops=4, past_key_values=c_ref, use_cache=True, return_logits=True).logits
        ref_tail = m(tail, num_loops=4, past_key_values=c_ref, use_cache=True, return_logits=True).logits

        # LoopSpec 2-stage: prefill prompt at R=4, then [0, 2) coda_free_final=True, then [2, 4) verify
        c_ls = LoopedKVCache(num_loops=4)
        _ = m(prompt, num_loops=4, past_key_values=c_ls, use_cache=True, return_logits=False)
        coda_len_before = c_ls._kv_lens[("coda", 0, 0)]
        assert coda_len_before == 6

        _ = m(
            chunk,
            num_loops=4,
            start_loop=0,
            end_loop=2,
            coda_free_final=True,
            past_key_values=c_ls,
            use_cache=True,
            return_logits=True,
        )
        # Coda KV was untouched by the draft pass!
        assert c_ls._kv_lens[("coda", 0, 0)] == coda_len_before
        assert c_ls._kv_lens[("core", 1, 0)] == 10
        assert c_ls._kv_lens[("core", 2, 0)] == 6

        verify_chunk = m(
            chunk,
            num_loops=4,
            start_loop=2,
            end_loop=4,
            coda_free_final=False,
            past_key_values=c_ls,
            use_cache=True,
            return_logits=True,
        ).logits
        assert c_ls._kv_lens[("coda", 0, 0)] == 10
        assert c_ls._kv_lens[("core", 3, 0)] == 10
        assert c_ls.seq_len == 10
        assert c_ls._loop_resume_state is None

        torch.testing.assert_close(verify_chunk, ref_chunk, atol=1e-5, rtol=1e-5)

        # Follow-up normal decode on the resumed cache is also exact!
        ls_tail = m(tail, num_loops=4, past_key_values=c_ls, use_cache=True, return_logits=True).logits
        torch.testing.assert_close(ls_tail, ref_tail, atol=1e-5, rtol=1e-5)

        # (c) Guard checks on invalid loop ranges / missing resume state
        with pytest.raises(ValueError):
            m(prompt, num_loops=4, start_loop=2, end_loop=2)
        with pytest.raises(ValueError):
            m(prompt, num_loops=4, start_loop=2, end_loop=4)  # no cache/resume state
        with pytest.raises(ValueError):
            m(prompt, num_loops=4, start_loop=0, end_loop=5)


# ---------------------------------------------------------------------------
# 11. P1-10: losses.chunked_topk_kd_loss_multi forwards backend=mode
# ---------------------------------------------------------------------------


def test_p1_10_chunked_topk_kd_loss_multi_forwards_backend():
    """chunked_topk_kd_loss_multi must forward backend=mode (never hardcode 'chunked')."""
    torch.manual_seed(110)
    E, N, D, V, K = 2, 8, 16, 64, 4
    h = torch.randn(E, N, D, requires_grad=True)
    q = torch.randn(E, N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    c_det = torch.tensor(0.05)
    t_idx = torch.randint(0, V, (N, K))
    t_logits = torch.randn(N, K)
    targets = torch.randint(0, V, (N,))
    per_exit_logz = torch.randn(E, N)

    seen_backends: list[str] = []
    orig_fn = losses_mod.chunked_topk_kd_loss

    def _spy(*args, **kwargs):
        seen_backends.append(kwargs.get("backend", "<missing>"))
        return orig_fn(*args, **kwargs)

    with mock.patch.object(losses_mod, "chunked_topk_kd_loss", side_effect=_spy):
        tot_u, kl_u, ce_u = losses_mod.chunked_topk_kd_loss_multi(
            h, w, t_idx, t_logits, targets=targets,
            quad_embs=q, c_det=c_det, backend="auto", uniform_tail_bwd=True,
        )
        assert seen_backends == ["auto", "auto"]
        seen_backends.clear()
        tot_p, kl_p, ce_p = losses_mod.chunked_topk_kd_loss_multi(
            h, w, t_idx, t_logits, targets=targets,
            quad_embs=q, c_det=c_det, teacher_logZ=per_exit_logz, backend="auto",
        )
        assert seen_backends == ["auto", "auto"]

    assert torch.isfinite(tot_u).all() and torch.isfinite(tot_p).all()

    # On CPU, backend='triton' with uniform_tail_bwd=True or per_exit_logz=True must fail closed
    with pytest.raises(RuntimeError, match="triton"):
        losses_mod.chunked_topk_kd_loss_multi(
            h, w, t_idx, t_logits, targets=targets,
            quad_embs=q, c_det=c_det, backend="triton", uniform_tail_bwd=True,
        )
    with pytest.raises(RuntimeError, match="triton"):
        losses_mod.chunked_topk_kd_loss_multi(
            h, w, t_idx, t_logits, targets=targets,
            quad_embs=q, c_det=c_det, teacher_logZ=per_exit_logz, backend="triton",
        )


# ---------------------------------------------------------------------------
# 12. P1-14: triton_ce.fused_linear_logprob m_new == -inf guard
# ---------------------------------------------------------------------------


def test_p1_14_fused_linear_logprob_neg_inf_guard():
    """Verify Triton kernel has m_new == -inf guard on p and chunked fallback stays NaN-free."""
    src = Path(triton_ce.__file__).read_text()
    tree = ast.parse(src)
    fwd_src = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_fused_linear_logprob_fwd_kernel":
            fwd_src = ast.get_source_segment(src, node)
            break
    assert fwd_src is not None
    assert 'm_new[:, None] == float("-inf")' in fwd_src
    assert "tl.where(p > 0.0" in fwd_src or "(p > 0.0)" in fwd_src

    # Runtime CPU check with -inf bias entries (partial and all-neg-inf) + ignored targets
    torch.manual_seed(114)
    N, D, V = 6, 16, 32
    h = torch.randn(N, D)
    w = torch.randn(V, D)
    b = torch.zeros(V)
    b[16:] = float("-inf")
    t = torch.tensor([0, 3, -100, 5, -100, 1], dtype=torch.long)
    lp, ent = triton_ce.fused_linear_logprob(h, w, t, bias=b, return_entropy=True)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()
    assert lp[2].item() == 0.0 and ent[2].item() == 0.0

    # All -inf logits on ignored row must not produce NaN
    b_all_neginf = torch.full((V,), float("-inf"))
    t_ign = torch.full((N,), -100, dtype=torch.long)
    lp_ign, ent_ign = triton_ce.fused_linear_logprob(h, w, t_ign, bias=b_all_neginf, return_entropy=True)
    assert torch.isfinite(lp_ign).all() and torch.isfinite(ent_ign).all()
    assert (lp_ign == 0.0).all() and (ent_ign == 0.0).all()


# ---------------------------------------------------------------------------
# 13. P2: _run_block_residual explicit checkpoint args & engram.py c2 mask
# ---------------------------------------------------------------------------


def test_p2_run_block_residual_explicit_checkpoint_args_and_parity():
    """x0_unit and da_bank tensors are passed as explicit checkpoint() args with exact grad parity."""
    torch.manual_seed(201)
    cfg = _tiny_v5_cfg(
        use_x0r=True,
        use_depth_attention=True,
        deltaloop_v5=True,
        use_engram=False,
        default_num_loops=2,
    )
    m_none = build_model(cfg, load_canon_from_tokenizer=False)
    m_full = copy.deepcopy(m_none)
    m_none.set_grad_checkpointing("none")
    m_full.set_grad_checkpointing("full")
    m_none.train()
    m_full.train()

    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))

    out_none = m_none(x, targets=y, num_loops=2)
    out_none.loss.backward()

    # Spy on model.checkpoint to verify x0_unit and da_bank tensors appear in explicit *args
    import model as model_mod

    orig_ckpt = model_mod.checkpoint
    captured_arg_counts: list[int] = []
    saw_x0_and_da = False

    def _spy_ckpt(fn, *args, **kwargs):
        nonlocal saw_x0_and_da
        captured_arg_counts.append(len(args))
        # _run_block_residual passes 11 fixed args (indices 0..10, where 10 is x0_unit) + da_tensors
        if len(args) > 11 and isinstance(args[10], torch.Tensor):
            saw_x0_and_da = True
        return orig_ckpt(fn, *args, **kwargs)

    with mock.patch.object(model_mod, "checkpoint", side_effect=_spy_ckpt):
        out_full = m_full(x, targets=y, num_loops=2)
    out_full.loss.backward()

    assert saw_x0_and_da, f"Expected explicit x0_unit + da_bank tensor args in checkpoint(), counts={captured_arg_counts}"
    torch.testing.assert_close(out_full.loss, out_none.loss, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_none.named_parameters(), m_full.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"Grad presence mismatch on {n1}"
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4)


def test_p2_engram_c2_masked_when_eot_empty_and_valid_mask_has_internal_zeros():
    """Non-fused and freq_mask paths mirror c2 = c2.masked_fill(c1.eq(0), 0) when eot_ids is empty."""
    torch.manual_seed(202)
    canon = torch.arange(1, 65, dtype=torch.int64)  # all non-zero canonical IDs
    et_fused = EngramTableV4(
        vocab_size=64,
        d_uni=8,
        d_head=4,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        canon_table=canon,
        eot_token_id=None,
        eot_token_ids=None,
        use_fused_ops=True,
        ema_zero_mean=False,
    ).eval()
    et_eager = copy.deepcopy(et_fused).eval()
    et_eager.use_fused_ops = False

    et_freq = copy.deepcopy(et_fused).eval()
    et_freq.use_fused_ops = True
    # Keep all buckets (freq > tau=1) so freq_mask_run executes the non-fused hash branch without zeroing buckets
    et_freq.set_corpus_freq_table(torch.full((et_freq.total_hash_rows,), 10, dtype=torch.int32))
    et_freq.set_freq_mask_active(True, tau=1)

    ids = torch.tensor([[5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16]], dtype=torch.long)
    # Internal zeros at t=2 (row 0) and t=1,3 (row 1): at t+1, c1==0 MUST zero c2 too!
    vm = torch.tensor(
        [[True, True, False, True, True, True], [True, False, True, False, True, True]],
        dtype=torch.bool,
    )

    with torch.no_grad():
        y_fused = et_fused(ids, valid_mask=vm)
        y_eager = et_eager(ids, valid_mask=vm)
        y_freq = et_freq(ids, valid_mask=vm)

    torch.testing.assert_close(y_eager, y_fused, atol=0.0, rtol=0.0)
    torch.testing.assert_close(y_freq, y_fused, atol=0.0, rtol=0.0)
