"""Comprehensive CPU numerical parity and graph-break tests for throughput optimizations."""

from __future__ import annotations

import ast
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch._dynamo as dynamo
import torch.nn as nn
import torch.nn.functional as F

from data import BinShardStream, CUDAStreamPrefetcher
from engram import (
    EngramGate,
    EngramTable,
    _EngramRMSNorm,
    _HASH_M1,
    _HASH_M2,
    _HASH_M3,
    _INT64_POS_MASK,
)
from fp8_utils import apply_fp8_training, audit_fp8_layers, should_convert_to_fp8
from fused_ops import fused_add_rms_norm, fused_qkv_qk_norm_rope, fused_swiglu
from losses import chunked_linear_cross_entropy, dual_linear_cross_entropy
from model import (
    GQAAttention,
    PreludeGate,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    build_model,
    convert_state_dict_to_fused,
    convert_state_dict_to_unfused,
)
from optim import (
    MuonAdamW,
    build_optimizer,
    load_optimizer_state_compat,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from train import (
    StaticStepCUDAGraphRunner,
    get_curriculum_seq_batch,
    parse_args as train_parse_args,
    train,
)
from train_kd import parse_args as kd_parse_args
from train_sft import parse_args as sft_parse_args, train_sft
from triton_ce import triton_dual_linear_cross_entropy, triton_linear_cross_entropy


_TINY_CFG = {
    "vocab_size": 256,
    "d_emb": 64,
    "dim": 96,
    "n_heads": 6,
    "n_kv_heads": 2,
    "d_ff": 192,
    "max_seq_len": 64,
    "n_prelude_layers": 1,
    "n_core_layers": 2,
    "n_coda_layers": 1,
    "default_num_loops": 4,
    "max_loops": 8,
    "ce_chunk_size": 16,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


def _legacy_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, scale=None) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (x_f * inv_rms).to(x.dtype) * weight
    if scale is not None:
        y = y * scale.to(dtype=y.dtype)
    return y


def test_fused_rmsnorm_forward_backward_parity():
    """Fused F.rms_norm matches legacy RMSNorm in fp32 and preserves bf16 activation dtype."""
    torch.manual_seed(0)
    dim = 64
    norm = RMSNorm(dim, eps=1e-6)
    enorm = _EngramRMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        enorm.weight.copy_(norm.weight)

    # 1. Exact fp32 parity with and without per-loop scale
    for use_scale in (False, True):
        x_ref = torch.randn(2, 16, dim, requires_grad=True)
        w_ref = norm.weight.detach().clone().requires_grad_(True)
        s_ref = torch.randn(dim, requires_grad=True) if use_scale else None

        y_ref = _legacy_rmsnorm(x_ref, w_ref, 1e-6, scale=s_ref)
        grad_out = torch.randn_like(y_ref)
        y_ref.backward(grad_out)

        x_new = x_ref.detach().clone().requires_grad_(True)
        s_new = s_ref.detach().clone().requires_grad_(True) if use_scale else None
        norm.zero_grad(set_to_none=True)
        y_new = norm(x_new, scale=s_new)
        y_new.backward(grad_out)

        assert torch.allclose(y_new, y_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_new.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(norm.weight.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
        if use_scale:
            assert torch.allclose(s_new.grad, s_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. _EngramRMSNorm fp32 parity
    x_e = torch.randn(2, 12, dim, requires_grad=True)
    y_e = enorm(x_e)
    y_e_ref = _legacy_rmsnorm(x_e.detach(), enorm.weight.detach(), 1e-6)
    assert torch.allclose(y_e, y_e_ref, atol=1e-5, rtol=1e-5)

    # 3. Under bf16 autocast with fp32 weights, output MUST remain bf16 (no fp32 promotion bloat)
    x_bf = torch.randn(2, 16, dim, dtype=torch.bfloat16, requires_grad=True)
    s_fp = torch.ones(dim, dtype=torch.float32, requires_grad=True)
    norm.zero_grad(set_to_none=True)
    enorm.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_bf = norm(x_bf, scale=s_fp)
        ye_bf = enorm(x_bf)
    assert y_bf.dtype == torch.bfloat16
    assert ye_bf.dtype == torch.bfloat16
    (y_bf.float().sum() + ye_bf.float().sum()).backward()
    assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
    assert norm.weight.grad is not None and norm.weight.grad.dtype == torch.float32
    assert s_fp.grad is not None and s_fp.grad.dtype == torch.float32


def test_gqa_attention_enable_gqa_and_bthd_rope_parity():
    """Fused QKV + fused QK-Norm/RoPE + enable_gqa SDPA matches legacy unfused BHSD reference."""
    torch.manual_seed(1)
    from config import ModelConfig

    cfg = ModelConfig(
        vocab_size=256,
        d_emb=16,
        dim=96,
        n_heads=6,
        n_kv_heads=2,
        d_ff=192,
        max_seq_len=32,
        use_fused_ops=True,
    )
    attn = GQAAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    B, T = 2, 19
    x_new = torch.randn(B, T, cfg.dim, requires_grad=True)
    cos, sin = rope(T, x_new.dtype)
    assert cos.shape == (1, T, 1, cfg.head_dim // 2)
    out_new = attn(x_new, cos, sin)
    grad_out = torch.randn_like(out_new)
    out_new.backward(grad_out)
    grads_new = {n: p.grad.detach().clone() for n, p in attn.named_parameters()}
    x_grad_new = x_new.grad.detach().clone()

    # Also verify use_fused_ops=False (PyTorch/Inductor path) matches identically
    attn.use_fused_ops = False
    attn.zero_grad(set_to_none=True)
    x_ind = x_new.detach().clone().requires_grad_(True)
    out_ind = attn(x_ind, cos, sin)
    out_ind.backward(grad_out)
    assert torch.allclose(out_ind, out_new, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_ind.grad, x_grad_new, atol=1e-5, rtol=1e-5)
    for n, p in attn.named_parameters():
        assert torch.allclose(grads_new[n], p.grad, atol=1e-5, rtol=1e-5), f"Inductor mismatch in {n}"

    # Legacy unfused q/k/v_proj + BHSD RoPE + manual K/V expand/reshape reference
    w_q, w_k, w_v = attn.qkv_proj.weight.detach().split(
        (attn.q_dim, attn.kv_dim, attn.kv_dim), dim=0
    )
    w_q = w_q.clone().requires_grad_(True)
    w_k = w_k.clone().requires_grad_(True)
    w_v = w_v.clone().requires_grad_(True)
    w_o = attn.o_proj.weight.detach().clone().requires_grad_(True)
    qn_w = attn.q_norm.weight.detach().clone().requires_grad_(True)
    kn_w = attn.k_norm.weight.detach().clone().requires_grad_(True)
    x_ref = x_new.detach().clone().requires_grad_(True)

    q = _legacy_rmsnorm(F.linear(x_ref, w_q).view(B, T, cfg.n_heads, cfg.head_dim), qn_w, cfg.norm_eps).transpose(1, 2)
    k = _legacy_rmsnorm(F.linear(x_ref, w_k).view(B, T, cfg.n_kv_heads, cfg.head_dim), kn_w, cfg.norm_eps).transpose(1, 2)
    v = F.linear(x_ref, w_v).view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    cos_bhsd = cos.transpose(1, 2)
    sin_bhsd = sin.transpose(1, 2)

    def _legacy_rope(t):
        t1 = t[..., 0::2]
        t2 = t[..., 1::2]
        return torch.stack((t1 * cos_bhsd - t2 * sin_bhsd, t1 * sin_bhsd + t2 * cos_bhsd), dim=-1).flatten(-2)

    q = _legacy_rope(q)
    k = _legacy_rope(k)
    n_rep = cfg.n_heads // cfg.n_kv_heads
    k = k[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, T, cfg.head_dim).reshape(B, cfg.n_heads, T, cfg.head_dim)
    v = v[:, :, None, :, :].expand(B, cfg.n_kv_heads, n_rep, T, cfg.head_dim).reshape(B, cfg.n_heads, T, cfg.head_dim)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out_ref = F.linear(out_ref.transpose(1, 2).contiguous().view(B, T, cfg.dim), w_o)
    out_ref.backward(grad_out)

    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_grad_new, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grads_new["qkv_proj.weight"], torch.cat((w_q.grad, w_k.grad, w_v.grad), dim=0), atol=1e-5, rtol=1e-5)
    assert torch.allclose(grads_new["o_proj.weight"], w_o.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grads_new["q_norm.weight"], qn_w.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grads_new["k_norm.weight"], kn_w.grad, atol=1e-5, rtol=1e-5)


def test_fused_swiglu_and_legacy_checkpoint_compatibility():
    """Verify fused SwiGLU forward/backward parity and seamless legacy 2c5d213 checkpoint loading."""
    torch.manual_seed(11)
    # 1. SwiGLU exact parity vs unfused gate_proj/up_proj (fp32 + bf16)
    dim, d_ff = 64, 144
    ffn = SwiGLU(dim, d_ff, use_fused_ops=True)
    x = torch.randn(2, 13, dim, requires_grad=True)
    y_fused = ffn(x)
    g_out = torch.randn_like(y_fused)
    y_fused.backward(g_out)
    gx_fused = x.grad.detach().clone()
    gwu_fused = ffn.gate_up_proj.weight.grad.detach().clone()
    gwd_fused = ffn.down_proj.weight.grad.detach().clone()

    wg, wu = ffn.gate_up_proj.weight.detach().chunk(2, dim=0)
    wg = wg.clone().requires_grad_(True)
    wu = wu.clone().requires_grad_(True)
    wd = ffn.down_proj.weight.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = F.linear(F.silu(F.linear(x_ref, wg)) * F.linear(x_ref, wu), wd)
    y_ref.backward(g_out)

    assert torch.allclose(y_fused, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx_fused, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gwu_fused, torch.cat((wg.grad, wu.grad), dim=0), atol=1e-5, rtol=1e-5)
    assert torch.allclose(gwd_fused, wd.grad, atol=1e-5, rtol=1e-5)

    # 2. Legacy checkpoint round-trip: fused -> unfused (2c5d213 format) -> load_state_dict(strict=True)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG)
    fused_sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy_sd = convert_state_dict_to_unfused(fused_sd, model.cfg)

    assert any(k.endswith(".attn.q_proj.weight") for k in legacy_sd)
    assert any(k.endswith(".ffn.gate_proj.weight") for k in legacy_sd)
    assert not any(k.endswith(".attn.qkv_proj.weight") for k in legacy_sd)
    assert not any(k.endswith(".ffn.gate_up_proj.weight") for k in legacy_sd)
    # PreludeGate's own gate_proj must remain untouched
    assert "prelude_gate.gate_proj.weight" in legacy_sd

    # Explicit converter round-trip matches bit-for-bit
    re_fused = convert_state_dict_to_fused(legacy_sd)
    assert set(re_fused.keys()) == set(fused_sd.keys())
    for k in fused_sd:
        assert torch.equal(re_fused[k], fused_sd[k])

    # Direct load_state_dict(strict=True) of legacy_sd into a fresh model works seamlessly
    model_reloaded = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG)
    legacy_copy = {k: v.clone() for k, v in legacy_sd.items()}
    model_reloaded.load_state_dict(legacy_copy, strict=True)
    # Caller's dict was not mutated by load_state_dict
    assert set(legacy_copy.keys()) == set(legacy_sd.keys())

    # Exact forward + backward parity between original and legacy-reloaded model
    bx = torch.randint(0, 256, (2, 16))
    by = torch.randint(0, 256, (2, 16))
    model.eval()
    model_reloaded.eval()
    with torch.no_grad():
        assert torch.equal(model(bx).logits, model_reloaded(bx).logits)

    # Verify fused_ops.py parses cleanly
    src = Path(__file__).resolve().parent.parent / "fused_ops.py"
    ast.parse(src.read_text(encoding="utf-8"))


def test_engram_gate_and_prelude_gate_precompute_parity():
    """Loop-invariant KV and prelude precomputation matches per-iteration recomputation exactly."""
    torch.manual_seed(2)
    B, T, dim, engram_dim = 2, 16, 48, 32

    # 1. EngramGate precompute_kv across R=4 iterations
    gate_opt = EngramGate(engram_dim=engram_dim, dim=dim, conv_kernel=4)
    gate_ref = copy.deepcopy(gate_opt)

    h0 = torch.randn(B, T, dim)
    e0 = torch.randn(B, T, engram_dim)
    h_opt = h0.clone().requires_grad_(True)
    e_opt = e0.clone().requires_grad_(True)
    k_n, v = gate_opt.precompute_kv(e_opt, dtype=h_opt.dtype)
    cur = h_opt
    for _ in range(4):
        cur = gate_opt.forward_with_kv(cur, k_n, v)
    grad_out = torch.randn_like(cur)
    cur.backward(grad_out)

    h_ref = h0.clone().requires_grad_(True)
    e_ref = e0.clone().requires_grad_(True)
    cur_ref = h_ref
    for _ in range(4):
        cur_ref = gate_ref(cur_ref, e_ref)
    cur_ref.backward(grad_out)

    assert torch.allclose(cur, cur_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_opt.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(e_opt.grad, e_ref.grad, atol=1e-5, rtol=1e-5)
    for (n, p1), (_, p2) in zip(gate_opt.named_parameters(), gate_ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"EngramGate grad mismatch: {n}"

    # 2. PreludeGate precompute_prelude across R=4 iterations
    pg_opt = PreludeGate(dim=dim)
    pg_ref = copy.deepcopy(pg_opt)

    hp0 = torch.randn(B, T, dim)
    h_opt2 = h0.clone().requires_grad_(True)
    hp_opt = hp0.clone().requires_grad_(True)
    p_n, p_logit = pg_opt.precompute_prelude(hp_opt)
    cur2 = h_opt2
    for _ in range(4):
        cur2 = pg_opt.forward_with_prelude(cur2, hp_opt, p_n, p_logit)
    cur2.backward(grad_out)

    h_ref2 = h0.clone().requires_grad_(True)
    hp_ref = hp0.clone().requires_grad_(True)
    cur_ref2 = h_ref2
    for _ in range(4):
        g = torch.sigmoid(
            pg_ref.gate_proj(torch.cat([pg_ref.h_norm(cur_ref2), pg_ref.p_norm(hp_ref)], dim=-1))
        )
        cur_ref2 = (1.0 - g) * cur_ref2 + g * hp_ref
    cur_ref2.backward(grad_out)

    assert torch.allclose(cur2, cur_ref2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_opt2.grad, h_ref2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hp_opt.grad, hp_ref.grad, atol=1e-5, rtol=1e-5)
    for (n, p1), (_, p2) in zip(pg_opt.named_parameters(), pg_ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"PreludeGate grad mismatch: {n}"


def test_selective_grad_checkpoint_modes_parity_and_memory():
    """mlp, every2, and full checkpointing match none gradients exactly and reduce saved activations."""
    torch.manual_seed(3)
    base = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        engram_dropout=0.0,
        **_TINY_CFG,
    )
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    results = {}
    saved_bytes = {}
    for mode in ("none", "mlp", "every2", "full"):
        m = copy.deepcopy(base)
        m.train()
        m.set_grad_checkpointing(mode)
        param_ptrs = {p.untyped_storage().data_ptr() for p in m.parameters()} | {
            b.untyped_storage().data_ptr() for b in m.buffers()
        }
        seen = set()
        act_bytes = [0]

        def _pack(t):
            sp = t.untyped_storage().data_ptr()
            if sp not in param_ptrs and sp not in seen:
                seen.add(sp)
                act_bytes[0] += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            out = m(x, targets=y, deep_supervision="final_only")
        out.loss.backward()
        saved_bytes[mode] = act_bytes[0]
        results[mode] = (
            out.loss.detach().clone(),
            {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None},
        )

    ref_loss, ref_grads = results["none"]
    for mode in ("mlp", "every2", "full"):
        loss_m, grads_m = results[mode]
        assert torch.allclose(loss_m, ref_loss, atol=1e-5, rtol=1e-5)
        for n, g_ref in ref_grads.items():
            assert torch.allclose(grads_m[n], g_ref, atol=1e-5, rtol=1e-5), f"{mode} grad mismatch in {n}"

    assert saved_bytes["mlp"] < saved_bytes["none"]
    assert saved_bytes["every2"] < saved_bytes["none"]
    assert saved_bytes["full"] < saved_bytes["mlp"]


def test_torch_compile_zero_graph_breaks():
    """Full looped_engram_50m and plain_50m compile with 0 Dynamo graph breaks across modes."""
    torch.manual_seed(4)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    m_looped = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        ce_backend="triton",
        **_TINY_CFG,
    )
    m_looped.train()

    for ckpt_mode in ("none", "mlp", "every2", "full"):
        m_looped.set_grad_checkpointing(ckpt_mode)
        for ds_mode, aux in (("final_only", -1), ("stochastic", -1), ("stochastic", 0), ("full", -1)):
            dynamo.reset()
            exp = dynamo.explain(m_looped)(x, targets=y, deep_supervision=ds_mode, aux_exit=aux)
            assert exp.graph_break_count == 0, (
                f"Graph break in looped_engram_50m ckpt={ckpt_mode} ds={ds_mode} aux={aux}: "
                f"{exp.break_reasons}"
            )

    # Also verify Inductor-fusion path (use_fused_ops=False) has 0 graph breaks
    m_looped.set_fused_ops(False)
    m_looped.set_grad_checkpointing("mlp")
    for ds_mode, aux in (("stochastic", -1), ("stochastic", 0)):
        dynamo.reset()
        exp = dynamo.explain(m_looped)(x, targets=y, deep_supervision=ds_mode, aux_exit=aux)
        assert exp.graph_break_count == 0, (
            f"Graph break in looped_engram_50m fused_ops=False ds={ds_mode} aux={aux}: "
            f"{exp.break_reasons}"
        )

    plain_ov = {
        k: v
        for k, v in _TINY_CFG.items()
        if k not in (
            "n_prelude_layers", "n_core_layers", "n_coda_layers",
            "default_num_loops", "max_loops", "engram_d_head",
            "engram_2gram_primes", "engram_3gram_primes", "engram_core_layer_idx",
        )
    }
    m_plain = build_model("plain_50m", load_canon_from_tokenizer=False, n_layers=3, ce_backend="triton", **plain_ov)
    m_plain.train()
    m_plain.set_grad_checkpointing("mlp")
    dynamo.reset()
    exp_plain = dynamo.explain(m_plain)(x, targets=y)
    assert exp_plain.graph_break_count == 0


def test_triton_ce_algorithm_exact_parity_and_edge_cases():
    """Verify triton_ce.py syntax, tiled online-LSE + decomposed backward parity, and edge cases."""
    # Verify triton_ce.py parses cleanly
    src = Path(__file__).resolve().parent.parent / "triton_ce.py"
    ast.parse(src.read_text(encoding="utf-8"))

    torch.manual_seed(5)
    # 1. Exact fp32 parity across non-divisible N, V, D including D=64 and non-unit grad_output
    for N, D, V in [(1, 64, 127), (73, 64, 300), (135, 48, 257)]:
        x_ref = torch.randn(N, D, requires_grad=True)
        w_ref = torch.randn(V, D, requires_grad=True)
        t = torch.randint(0, V, (N,))
        if N > 4:
            t[0] = -100
            t[N // 2] = -100
            t[-1] = -100

        l_ref = F.cross_entropy(F.linear(x_ref, w_ref), t, ignore_index=-100)
        (l_ref * 0.3).backward()

        x_t = x_ref.detach().clone().requires_grad_(True)
        w_t = w_ref.detach().clone().requires_grad_(True)
        l_t = chunked_linear_cross_entropy(x_t, w_t, t, ignore_index=-100, backend="triton")
        (l_t * 0.3).backward()

        assert torch.allclose(l_t, l_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_t.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_t.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Mixed bf16 input + fp32 weight parity
    x_bf = torch.randn(32, 64, dtype=torch.bfloat16, requires_grad=True)
    w_fp = torch.randn(200, 64, dtype=torch.float32, requires_grad=True)
    t_bf = torch.randint(0, 200, (32,))
    t_bf[:4] = -100

    l_bf = triton_linear_cross_entropy(x_bf, w_fp, t_bf, ignore_index=-100)
    l_bf.backward()

    x_bf_ref = x_bf.detach().float().requires_grad_(True)
    w_fp_ref = w_fp.detach().clone().requires_grad_(True)
    l_bf_ref = F.cross_entropy(F.linear(x_bf_ref, w_fp_ref), t_bf, ignore_index=-100)
    l_bf_ref.backward()

    assert torch.allclose(l_bf.float(), l_bf_ref, atol=5e-2, rtol=5e-2)
    assert torch.allclose(x_bf.grad.float(), x_bf_ref.grad, atol=1e-1, rtol=1e-1)
    assert torch.allclose(w_fp.grad, w_fp_ref.grad, atol=1e-1, rtol=1e-1)

    # 3. All-ignored edge case
    x_ign = torch.randn(16, 64, requires_grad=True)
    w_ign = torch.randn(128, 64, requires_grad=True)
    t_ign = torch.full((16,), -100, dtype=torch.long)
    l_ign = triton_linear_cross_entropy(x_ign, w_ign, t_ign)
    l_ign.backward()
    assert float(l_ign.item()) == 0.0
    assert x_ign.grad.abs().sum().item() == 0.0
    assert w_ign.grad.abs().sum().item() == 0.0

    # 4. Partial requires_grad (only x, then only w)
    x_only = torch.randn(16, 64, requires_grad=True)
    w_const = torch.randn(128, 64, requires_grad=False)
    t_p = torch.randint(0, 128, (16,))
    triton_linear_cross_entropy(x_only, w_const, t_p).backward()
    assert x_only.grad is not None and torch.isfinite(x_only.grad).all() and w_const.grad is None

    x_const = torch.randn(16, 64, requires_grad=False)
    w_only = torch.randn(128, 64, requires_grad=True)
    triton_linear_cross_entropy(x_const, w_only, t_p).backward()
    assert w_only.grad is not None and torch.isfinite(w_only.grad).all() and x_const.grad is None

    # 5. Empty N=0 batch safety
    x_emp = torch.empty((0, 64), requires_grad=True)
    w_emp = torch.randn(32, 64, requires_grad=True)
    t_emp = torch.empty((0,), dtype=torch.long)
    l_emp = triton_linear_cross_entropy(x_emp, w_emp, t_emp)
    l_emp.backward()
    assert float(l_emp.item()) == 0.0
    assert w_emp.grad.abs().sum().item() == 0.0

    # 6. torch.compile end-to-end forward + backward
    x_c = torch.randn(24, 64, requires_grad=True)
    w_c = torch.randn(128, 64, requires_grad=True)
    t_c = torch.randint(0, 128, (24,))
    compiled_ce = torch.compile(triton_linear_cross_entropy)
    l_c = compiled_ce(x_c, w_c, t_c)
    l_c.backward()
    assert torch.isfinite(l_c) and torch.isfinite(x_c.grad).all() and torch.isfinite(w_c.grad).all()

    # 7. Invalid backend raises ValueError
    with pytest.raises(ValueError, match="Unknown ce_backend"):
        chunked_linear_cross_entropy(x_c.detach(), w_c.detach(), t_c, backend="nonexistent")


def test_triton_dual_linear_ce_parity_and_edge_cases():
    """Single-pass dual-exit Triton CE matches two independent F.cross_entropy calls exactly."""
    torch.manual_seed(15)
    for N, D, V, w1, w2 in [
        (73, 64, 300, 0.3, 1.0),
        (135, 48, 257, 0.15, 0.50),
        (32, 64, 128, 0.0, 1.0),
    ]:
        x1_ref = torch.randn(N, D, requires_grad=True)
        x2_ref = torch.randn(N, D, requires_grad=True)
        w_ref = torch.randn(V, D, requires_grad=True)
        t = torch.randint(0, V, (N,))
        t[0] = -100
        t[-1] = -100

        l1_ref = F.cross_entropy(F.linear(x1_ref, w_ref), t, ignore_index=-100)
        l2_ref = F.cross_entropy(F.linear(x2_ref, w_ref), t, ignore_index=-100)
        (w1 * l1_ref + w2 * l2_ref).backward()

        x1_d = x1_ref.detach().clone().requires_grad_(True)
        x2_d = x2_ref.detach().clone().requires_grad_(True)
        w_d = w_ref.detach().clone().requires_grad_(True)
        l1_d, l2_d = dual_linear_cross_entropy(x1_d, x2_d, w_d, t, ignore_index=-100, backend="triton")
        (w1 * l1_d + w2 * l2_d).backward()

        assert torch.allclose(l1_d, l1_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(l2_d, l2_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x1_d.grad, x1_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x2_d.grad, x2_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_d.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # Mixed bf16 + fp32 parity
    x1_bf = torch.randn(32, 64, dtype=torch.bfloat16, requires_grad=True)
    x2_bf = torch.randn(32, 64, dtype=torch.bfloat16, requires_grad=True)
    w_fp = torch.randn(200, 64, dtype=torch.float32, requires_grad=True)
    t_bf = torch.randint(0, 200, (32,))
    t_bf[:4] = -100
    l1_b, l2_b = triton_dual_linear_cross_entropy(x1_bf, x2_bf, w_fp, t_bf, ignore_index=-100)
    (0.3 * l1_b + 1.0 * l2_b).backward()

    x1_r = x1_bf.detach().float().requires_grad_(True)
    x2_r = x2_bf.detach().float().requires_grad_(True)
    w_r = w_fp.detach().clone().requires_grad_(True)
    (
        0.3 * F.cross_entropy(F.linear(x1_r, w_r), t_bf, ignore_index=-100)
        + 1.0 * F.cross_entropy(F.linear(x2_r, w_r), t_bf, ignore_index=-100)
    ).backward()
    assert torch.allclose(x1_bf.grad.float(), x1_r.grad, atol=1e-1, rtol=1e-1)
    assert torch.allclose(x2_bf.grad.float(), x2_r.grad, atol=1e-1, rtol=1e-1)
    assert torch.allclose(w_fp.grad, w_r.grad, atol=1e-1, rtol=1e-1)

    # All-ignored & empty edge cases
    x_ign = torch.randn(16, 64, requires_grad=True)
    x2_ign = torch.randn(16, 64, requires_grad=True)
    w_ign = torch.randn(128, 64, requires_grad=True)
    t_ign = torch.full((16,), -100, dtype=torch.long)
    li1, li2 = triton_dual_linear_cross_entropy(x_ign, x2_ign, w_ign, t_ign)
    (0.3 * li1 + li2).backward()
    assert float(li1.item()) == 0.0 and float(li2.item()) == 0.0
    assert x_ign.grad.abs().sum().item() == 0.0
    assert x2_ign.grad.abs().sum().item() == 0.0
    assert w_ign.grad.abs().sum().item() == 0.0

    # End-to-end stochastic & full deep supervision parity: triton dual vs chunked
    m_tri = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        engram_dropout=0.0,
        ce_backend="triton",
        **_TINY_CFG,
    )
    m_chk = copy.deepcopy(m_tri)
    m_chk.cfg.ce_backend = "chunked"
    bx = torch.randint(0, 256, (2, 16))
    by = torch.randint(0, 256, (2, 16))
    for ds_mode, aux in (("stochastic", 1), ("full", -1)):
        m_tri.zero_grad(set_to_none=True)
        m_chk.zero_grad(set_to_none=True)
        o_tri = m_tri(bx, targets=by, deep_supervision=ds_mode, aux_exit=aux)
        o_chk = m_chk(bx, targets=by, deep_supervision=ds_mode, aux_exit=aux)
        assert torch.allclose(o_tri.loss, o_chk.loss, atol=1e-5, rtol=1e-5)
        assert torch.allclose(o_tri.final_loss, o_chk.final_loss, atol=1e-5, rtol=1e-5)
        assert len(o_tri.exit_losses) == len(o_chk.exit_losses)
        o_tri.loss.backward()
        o_chk.loss.backward()
        for (n, p1), (_, p2) in zip(m_tri.named_parameters(), m_chk.named_parameters()):
            if p1.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"{ds_mode} grad mismatch in {n}"


def test_muon_batched_ns_and_foreach_adamw_parity():
    """Batched Newton-Schulz + foreach AdamW matches unbatched Muon + manual AdamW over 3 steps."""
    torch.manual_seed(6)
    # 1. Direct batched NS5 vs scalar NS5 parity across mixed tall/wide shapes
    mats = [torch.randn(32, 64) for _ in range(4)]
    ref_ns = [zeropower_via_newtonschulz5(m, steps=5) for m in mats]
    got_ns = list(zeropower_via_newtonschulz5_batched(torch.stack(mats, dim=0), steps=5).unbind(0))
    for r, g in zip(ref_ns, got_ns):
        assert torch.allclose(g, r, atol=1e-5, rtol=1e-5)

    # 2. Full model 3-step parity between batched_ns=True and batched_ns=False
    m_fast = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG)
    m_ref = copy.deepcopy(m_fast)

    opt_fast = build_optimizer(m_fast, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, weight_decay=0.1, muon_weight_decay=0.03)
    opt_ref = build_optimizer(m_ref, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, weight_decay=0.1, muon_weight_decay=0.03)
    assert isinstance(opt_fast, MuonAdamW) and isinstance(opt_ref, MuonAdamW)
    opt_ref.batched_ns = False

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for _ in range(3):
        opt_fast.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        m_fast(x, targets=y).loss.backward()
        m_ref(x, targets=y).loss.backward()
        opt_fast.step()
        opt_ref.step()

    for (n, p_f), (_, p_r) in zip(m_fast.named_parameters(), m_ref.named_parameters()):
        assert torch.allclose(p_f, p_r, atol=1e-5, rtol=1e-5), f"MuonAdamW param mismatch: {n}"

    # 3. Legacy checkpoint compatibility where AdamW state["step"] was a Python int
    for group in opt_fast.param_groups:
        if not group.get("use_muon", False):
            for p in group["params"]:
                if p in opt_fast.state and "step" in opt_fast.state[p]:
                    opt_fast.state[p]["step"] = int(opt_fast.state[p]["step"].item())
    opt_fast.zero_grad(set_to_none=True)
    m_fast(x, targets=y).loss.backward()
    opt_fast.step()
    for p in m_fast.parameters():
        assert torch.isfinite(p).all()


def test_fp8_layer_filter_on_full_50m_variants():
    """FP8 filter selects all 40 fused 16-aligned linears (30 also 32-aligned) on looped_engram_50m."""
    model = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        engram_2gram_primes=(101, 103, 107, 109),
        engram_3gram_primes=(211, 223, 227, 229),
    )
    audit = audit_fp8_layers(model)
    selected = audit["selected_layers"]
    skipped = audit["skipped_layers"]

    # 10 transformer layers (2 prelude + 6 core + 2 coda) x 4 fused projections = 40 linears
    assert audit["converted"] == 40, f"Expected 40 FP8 fused linears, got {audit['converted']}"
    assert audit["aligned_16"] == 40
    # qkv_proj (576->960), o_proj (576->576), gate_up_proj (576->2848) are 32-aligned (30/40);
    # down_proj (1424->576) is 16-aligned (1424 % 32 == 16).
    assert audit["aligned_32"] == 30
    for entry in selected:
        fqn = entry["fqn"]
        assert entry["aligned_16"]
        assert min(entry["in_features"], entry["out_features"]) >= 576
        assert "emb_proj" not in fqn and "prelude_gate" not in fqn and "engram_" not in fqn

    skipped_names = {entry["fqn"] for entry in skipped}
    assert "emb_proj_in" in skipped_names
    assert "emb_proj_out" in skipped_names
    assert "prelude_gate.gate_proj" in skipped_names
    assert "engram_post_prelude.k_proj" in skipped_names
    assert "engram_core_gate.v_proj" in skipped_names

    # plain_50m: 22 layers x 4 fused projections = 88 linears (previously k/v=128 were ineligible!)
    plain = build_model("plain_50m", load_canon_from_tokenizer=False)
    plain_audit = audit_fp8_layers(plain)
    assert plain_audit["converted"] == 88
    assert plain_audit["aligned_16"] == 88
    assert plain_audit["aligned_32"] == 66

    # Invalid recipe validation
    with pytest.raises(ValueError, match="Unknown FP8 recipe"):
        apply_fp8_training(plain, recipe="invalid_recipe")


def test_static_cudagraph_runner_and_seq_warmup(tmp_path: Path):
    """Verify StaticStepCUDAGraphRunner parity, seq-len warmup schedule, and BinShardStream.set_shape."""
    torch.manual_seed(21)
    # 1. Curriculum schedule invariants (constant tokens/micro-batch)
    stages_2048 = [
        get_curriculum_seq_batch(s, total_steps=100, target_seq_len=2048, target_batch_size=32, seq_warmup_frac=0.2)
        for s in (1, 10, 11, 20, 21, 100)
    ]
    assert stages_2048 == [
        (512, 128),
        (512, 128),
        (1024, 64),
        (1024, 64),
        (2048, 32),
        (2048, 32),
    ]
    for sl, bs in stages_2048:
        assert sl * bs == 2048 * 32
    # Off by default when seq_warmup_frac == 0
    assert get_curriculum_seq_batch(1, 100, 2048, 32, seq_warmup_frac=0.0) == (2048, 32)

    # 2. StaticStepCUDAGraphRunner matches standard micro-step grad accumulation exactly
    m_cg = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG)
    m_ref = copy.deepcopy(m_cg)
    from contextlib import nullcontext

    runner = StaticStepCUDAGraphRunner(
        model=m_cg,
        is_looped=True,
        deep_supervision="stochastic",
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
    )
    runner.ensure_static_grads()
    for p in m_cg.parameters():
        p.grad.zero_()
    m_ref.zero_grad(set_to_none=True)

    batches = [
        (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16)), 0),
        (torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16)), -1),
    ]
    for bx, by, aux in batches:
        l_cg, f_cg = runner.run_micro_step(bx, by, aux_exit=aux, loss_scale_val=0.5)
        o_ref = m_ref(bx, targets=by, deep_supervision="stochastic", aux_exit=aux)
        (o_ref.loss * 0.5).backward()
        assert torch.allclose(l_cg, o_ref.loss.detach().float(), atol=1e-5)
        assert torch.allclose(f_cg, o_ref.final_loss.detach().float(), atol=1e-5)

    for (n, p1), (_, p2) in zip(m_cg.named_parameters(), m_ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"CUDAGraphRunner grad mismatch in {n}"
    runner.clear()

    # 3. BinShardStream.set_shape rewinds unconsumed prefetched batches with zero skipped tokens
    shard_dir = tmp_path / "curriculum_shards"
    shard_dir.mkdir()
    raw_tokens = np.arange(0, 5000, dtype=np.uint32)
    (shard_dir / "train_000.bin").write_bytes(raw_tokens.tobytes())
    stream = BinShardStream(shard_dir, seq_len=8, batch_size=2, val_batches=0, prefetch_batches=3)
    try:
        x1, _ = stream.next_batch()
        assert x1.shape == (2, 8)
        # First batch consumed 2 * (8 + 1) = 18 tokens (indices 0..17).
        # Even with prefetch_batches=3 ahead, set_shape must resume cleanly at index 18.
        stream.set_shape(batch_size=1, seq_len=16)
        x2, _ = stream.next_batch()
        assert x2.shape == (1, 16)
        assert int(x2[0, 0].item()) == 18
    finally:
        stream.close()

    # 4. End-to-end 4-step CPU train smoke with --cudagraphs and --seq-warmup-frac 0.5
    smoke_args = train_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(tmp_path / "cg_seq_smoke"),
            "--synthetic",
            "--small-engram-for-test",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--cudagraphs",
            "--seq-warmup-frac", "0.5",
            "--seq-warmup-min-len", "8",
            "--ce-backend", "triton",
            "--optimizer", "muon",
            "--deep-supervision", "stochastic",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--max-steps", "4",
            "--val-batches", "1",
            "--eval-every", "4",
            "--save-every", "4",
        ]
    )
    summary = train(smoke_args)
    assert summary["steps"] == 4
    assert summary["tokens_seen"] == 4 * 2 * 2 * 32
    assert (tmp_path / "cg_seq_smoke" / "ckpt_final.pt").exists()


def test_turbo_cli_args_pin_memory_and_smoke(tmp_path: Path):
    """New CLI flags parse cleanly and 2-step CPU training works with mlp ckpt + triton CE + muon."""
    t_args = train_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(tmp_path / "turbo_smoke"),
            "--synthetic",
            "--small-engram-for-test",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--compile-mode", "max-autotune-no-cudagraphs",
            "--grad-checkpoint-mode", "mlp",
            "--ce-backend", "triton",
            "--sdpa-backend", "auto",
            "--optimizer", "muon",
            "--deep-supervision", "stochastic",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--max-steps", "2",
            "--val-batches", "1",
            "--eval-every", "2",
            "--save-every", "2",
        ]
    )
    assert t_args.compile_mode == "max-autotune-no-cudagraphs"
    assert t_args.grad_checkpoint_mode == "mlp"
    assert t_args.ce_backend == "triton"

    summary = train(t_args)
    assert summary["steps"] == 2
    assert (tmp_path / "turbo_smoke" / "ckpt_final.pt").exists()

    # KD parser also accepts the new flags
    k_args = kd_parse_args(["--compile-mode", "max-autotune-no-cudagraphs", "--grad-checkpoint-mode", "mlp", "--fp8"])
    assert k_args.compile_mode == "max-autotune-no-cudagraphs"
    assert k_args.grad_checkpoint_mode == "mlp"
    assert k_args.fp8 is True

    # BinShardStream pin_memory flag is safe on CPU
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(np.arange(0, 2000, dtype=np.uint32).tobytes())
    stream = BinShardStream(shard_dir, seq_len=16, batch_size=2, val_batches=1, prefetch_batches=2, pin_memory=True)
    try:
        bx, by = stream.next_batch()
        assert bx.shape == (2, 16) and by.shape == (2, 16)
    finally:
        stream.close()


def test_fused_add_rms_norm_parity_and_dynamo_zero_breaks():
    """Verify fused_add_rms_norm exact fwd/bwd parity (pow2 + non-pow2, fp32 + bf16) & 0 graph breaks."""
    torch.manual_seed(31)
    eps = 1e-6

    for dim in (64, 384, 576):
        for dt, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
            for include_dh in (True, False):
                x_a = torch.randn(2, 16, dim, dtype=dt, requires_grad=True)
                r_a = torch.randn(2, 16, dim, dtype=dt, requires_grad=True)
                w_a = torch.randn(dim, dtype=torch.float32, requires_grad=True)

                y_a, h_a = fused_add_rms_norm(x_a, r_a, w_a, eps)
                gy = torch.randn_like(y_a)
                gh = torch.randn_like(h_a)
                loss_a = (y_a * gy).sum() + ((h_a * gh).sum() if include_dh else 0.0)
                loss_a.backward()

                x_b = x_a.detach().float().requires_grad_(True)
                r_b = r_a.detach().float().requires_grad_(True)
                w_b = w_a.detach().clone().requires_grad_(True)
                h_b = (x_b + r_b).to(dtype=dt).float()
                y_b = F.rms_norm(h_b, (dim,), w_b, eps)
                loss_b = (y_b * gy.float()).sum() + ((h_b * gh.float()).sum() if include_dh else 0.0)
                loss_b.backward()

                assert torch.allclose(y_a.float(), y_b, atol=atol, rtol=rtol)
                assert torch.allclose(h_a.float(), h_b, atol=atol, rtol=rtol)
                assert torch.allclose(x_a.grad.float(), x_b.grad, atol=atol * 2, rtol=rtol * 2)
                assert torch.allclose(r_a.grad.float(), r_b.grad, atol=atol * 2, rtol=rtol * 2)
                assert torch.allclose(w_a.grad, w_b.grad, atol=atol * 10, rtol=rtol * 10)

    # Edge case: dy is None (only h_out receives gradient)
    x_e = torch.randn(2, 8, 96, requires_grad=True)
    r_e = torch.randn(2, 8, 96, requires_grad=True)
    w_e = torch.randn(96, requires_grad=True)
    _, h_e = fused_add_rms_norm(x_e, r_e, w_e, eps)
    g_e = torch.randn_like(h_e)
    (h_e * g_e).sum().backward()
    assert torch.allclose(x_e.grad, g_e)
    assert torch.allclose(r_e.grad, g_e)
    assert w_e.grad is None or torch.equal(w_e.grad, torch.zeros_like(w_e))

    # Zero Dynamo graph breaks on fused_add_rms_norm standalone and full models
    dynamo.reset()

    def _fn_add_norm(x, r, w):
        y, h = fused_add_rms_norm(x, r, w, eps)
        return y.sum() + h.sum()

    exp = dynamo.explain(_fn_add_norm)(
        torch.randn(2, 8, 96, requires_grad=True),
        torch.randn(2, 8, 96, requires_grad=True),
        torch.ones(96, requires_grad=True),
    )
    assert exp.graph_break_count == 0, f"Unexpected graph breaks in fused_add_rms_norm: {exp.break_reasons}"

    # End-to-end model parity across use_fused_ops=True vs False and all checkpoint modes
    for variant in ("plain_50m", "looped_engram_50m"):
        extra = {"n_layers": 2} if variant == "plain_50m" else {}
        m_fused = build_model(
            variant,
            load_canon_from_tokenizer=False,
            engram_dropout=0.0,
            use_fused_ops=True,
            **{**_TINY_CFG, **extra},
        )
        m_unfused = copy.deepcopy(m_fused)
        m_unfused.set_fused_ops(False)
        bx = torch.randint(0, 256, (2, 16))
        by = torch.randint(0, 256, (2, 16))

        for ckpt_mode in ("none", "mlp", "every2", "full"):
            m_fused.set_grad_checkpointing(ckpt_mode)
            m_unfused.set_grad_checkpointing(ckpt_mode)
            m_fused.zero_grad(set_to_none=True)
            m_unfused.zero_grad(set_to_none=True)
            of = m_fused(bx, targets=by)
            ou = m_unfused(bx, targets=by)
            assert torch.allclose(of.loss, ou.loss, atol=1e-5, rtol=1e-5), f"{variant}/{ckpt_mode} loss diff"
            of.loss.backward()
            ou.loss.backward()
            for (n, p1), (_, p2) in zip(m_fused.named_parameters(), m_unfused.named_parameters()):
                if p1.grad is not None:
                    assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), (
                        f"{variant}/{ckpt_mode} grad mismatch in {n}"
                    )

        # Full model zero graph breaks with fused_add_rms_norm + single-table Engram
        m_fused.set_grad_checkpointing("none")
        dynamo.reset()
        exp_m = dynamo.explain(lambda ids, tgt: m_fused(ids, targets=tgt).loss)(bx, by)
        assert exp_m.graph_break_count == 0, f"{variant} graph breaks: {exp_m.break_reasons}"


def test_engram_single_table_vectorized_parity_and_legacy_load():
    """Single-table vectorized EngramTable matches 8-table reference bit-for-bit & loads legacy ckpts."""
    torch.manual_seed(32)
    p2 = (101, 103, 107, 109)
    p3 = (211, 223, 227, 229)
    d_head = 8
    vocab_size = 256

    tbl = EngramTable(
        vocab_size=vocab_size,
        d_head=d_head,
        primes_2gram=p2,
        primes_3gram=p3,
        dropout=0.0,
    )
    # Build legacy 8-table weights from the exact same concatenated tensor
    sizes = list(p2) + list(p3)
    chunks = tbl.table.weight.detach().split(sizes, dim=0)
    legacy_sd = {"canon_table": tbl.canon_table.clone()}
    for i in range(len(p2)):
        legacy_sd[f"tables_2gram.{i}.weight"] = chunks[i].clone()
    for j in range(len(p3)):
        legacy_sd[f"tables_3gram.{j}.weight"] = chunks[len(p2) + j].clone()

    # Verify _load_from_state_dict loads legacy 8-table dict with strict=True
    tbl_loaded = EngramTable(
        vocab_size=vocab_size,
        d_head=d_head,
        primes_2gram=p2,
        primes_3gram=p3,
        dropout=0.0,
    )
    tbl_loaded.load_state_dict(dict(legacy_sd), strict=True)
    assert torch.equal(tbl_loaded.table.weight, tbl.table.weight)

    # Bit-for-bit parity against explicit 8-table reference loop for T=1, 2, 17
    for T in (1, 2, 17):
        ids = torch.randint(0, vocab_size, (2, T))
        out_vec = tbl(ids)
        c0 = tbl.canon_table[ids]
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)[:, :T]
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)[:, :T]
        parts = []
        for idx, prime in enumerate(p2):
            h = (((c1 * _HASH_M1[idx % len(_HASH_M1)]) ^ (c0 * _HASH_M2[idx % len(_HASH_M2)])) & _INT64_POS_MASK) % prime
            parts.append(F.embedding(h, legacy_sd[f"tables_2gram.{idx}.weight"]))
        for idx, prime in enumerate(p3):
            h = (
                ((c2 * _HASH_M1[(idx + 4) % len(_HASH_M1)])
                 ^ (c1 * _HASH_M2[(idx + 4) % len(_HASH_M2)])
                 ^ (c0 * _HASH_M3[idx % len(_HASH_M3)]))
                & _INT64_POS_MASK
            ) % prime
            parts.append(F.embedding(h, legacy_sd[f"tables_3gram.{idx}.weight"]))
        out_ref = torch.cat(parts, dim=-1)
        assert torch.equal(out_vec, out_ref), f"EngramTable vectorized mismatch at T={T}"

    # EngramGate implicit-padding causal Conv1D matches explicit left-pad Conv1D exactly
    gate = EngramGate(engram_dim=tbl.engram_dim, dim=96, conv_kernel=4)
    h_in = torch.randn(2, 17, 96)
    e_in = tbl(torch.randint(0, vocab_size, (2, 17)))
    out_fast = gate(h_in, e_in)
    # Reference using explicit F.pad
    k_n, v = gate.precompute_kv(e_in, dtype=h_in.dtype)
    q_n = gate.h_norm(h_in)
    alpha = torch.sigmoid((q_n * k_n).sum(dim=-1, keepdim=True) * gate.scale)
    gv_t = F.pad((alpha * v).transpose(1, 2), (gate.conv_kernel - 1, 0))
    out_ref_g = h_in + F.silu(gate.dw_conv(gv_t)).transpose(1, 2)
    assert torch.allclose(out_fast, out_ref_g, atol=1e-6, rtol=1e-6)

    # Full model convert_state_dict_to_unfused <-> convert_state_dict_to_fused round-trip
    m = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_CFG)
    orig_sd = {k: v.clone() for k, v in m.state_dict().items()}
    unfused_sd = convert_state_dict_to_unfused(orig_sd, m.cfg)
    assert "engram_table.table.weight" not in unfused_sd
    assert "engram_table.tables_2gram.0.weight" in unfused_sd
    assert "engram_table.tables_3gram.3.weight" in unfused_sd
    refused_sd = convert_state_dict_to_fused(unfused_sd)
    assert set(refused_sd.keys()) == set(orig_sd.keys())
    for k in orig_sd:
        assert torch.equal(refused_sd[k], orig_sd[k]), f"Round-trip mismatch in {k}"


def test_muon_sliced_projections_parity_and_unfused_resume(tmp_path: Path):
    """Sliced Muon matches unfused Muon bit-for-bit, and unfused checkpoints resume with fused opt state."""
    torch.manual_seed(33)
    m_fused = build_model(
        "looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG
    )
    opt_fused = build_optimizer(
        m_fused,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        muon_weight_decay=0.03,
    )
    assert isinstance(opt_fused, MuonAdamW)

    # 1. Verify sliced batched Muon matches unbatched sliced Muon AND separate unfused Muon params
    # Build separate parameter mirrors for every logical matrix in muon_2d
    muon_group = next(g for g in opt_fused.param_groups if g.get("use_muon", False))
    splits_map = muon_group["param_splits"]
    split_dims_map = muon_group.get("param_split_dims", {})
    assert len(splits_map) > 0

    unfused_params: list[nn.Parameter] = []
    for idx, p in enumerate(muon_group["params"]):
        if idx in splits_map:
            s_dim = split_dims_map.get(idx, 0)
            for chunk in p.detach().split(splits_map[idx], dim=s_dim):
                unfused_params.append(nn.Parameter(chunk.clone()))
        else:
            unfused_params.append(nn.Parameter(p.detach().clone()))

    opt_unfused_muon = MuonAdamW(
        [
            {
                "name": "muon_2d",
                "params": unfused_params,
                "lr": 2e-3,
                "base_lr": 2e-3,
                "weight_decay": 0.03,
                "use_muon": True,
                "momentum": 0.95,
            }
        ],
        lr=1e-3,
        muon_lr=2e-3,
        batched_ns=True,
    )

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for _ in range(3):
        opt_fused.zero_grad(set_to_none=True)
        opt_unfused_muon.zero_grad(set_to_none=True)
        m_fused(x, targets=y).loss.backward()
        # Copy identical grads into unfused mirror parameters
        u_cursor = 0
        for idx, p in enumerate(muon_group["params"]):
            assert p.grad is not None
            if idx in splits_map:
                s_dim = split_dims_map.get(idx, 0)
                for g_chunk in p.grad.split(splits_map[idx], dim=s_dim):
                    unfused_params[u_cursor].grad = g_chunk.clone()
                    u_cursor += 1
            else:
                unfused_params[u_cursor].grad = p.grad.clone()
                u_cursor += 1
        opt_fused.step()
        opt_unfused_muon.step()

    # Reassemble unfused weights and verify exact mathematical parity with sliced fused Muon
    u_cursor = 0
    for idx, p in enumerate(muon_group["params"]):
        if idx in splits_map:
            s_dim = split_dims_map.get(idx, 0)
            n_parts = len(splits_map[idx])
            reassembled = torch.cat(
                [unfused_params[u_cursor + j].detach() for j in range(n_parts)], dim=s_dim
            )
            u_cursor += n_parts
            assert torch.allclose(p.detach(), reassembled, atol=1e-5, rtol=1e-5)
        else:
            assert torch.allclose(p.detach(), unfused_params[u_cursor].detach(), atol=1e-5, rtol=1e-5)
            u_cursor += 1

    # 2. Simulate resuming a legacy unfused checkpoint (like live G4 3a90953) into fused model + Muon
    m_src = build_model(
        "looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG
    )
    unfused_model_sd = convert_state_dict_to_unfused(m_src.state_dict(), m_src.cfg)
    # Build a legacy unfused optimizer state matching unfused_model_sd exactly
    from optim import _partition_saved_param_names

    legacy_buckets = _partition_saved_param_names(unfused_model_sd, is_muon=True)
    legacy_param_groups = []
    legacy_state: dict[int, dict[str, object]] = {}
    legacy_name_to_buf: dict[str, torch.Tensor] = {}
    pid_counter = 0
    for gname in ("muon_2d", "adamw_decay", "adamw_no_decay", "engram_tables"):
        entries = legacy_buckets.get(gname, [])
        if not entries:
            continue
        pids = []
        is_m = gname == "muon_2d"
        for pname, ptensor in entries:
            pids.append(pid_counter)
            if is_m:
                mb = torch.randn_like(ptensor)
                legacy_state[pid_counter] = {"momentum_buffer": mb}
                legacy_name_to_buf[pname] = mb
            else:
                ea = torch.randn_like(ptensor)
                eas = torch.rand_like(ptensor) + 1e-3
                legacy_state[pid_counter] = {
                    "step": torch.tensor(500.0),
                    "exp_avg": ea,
                    "exp_avg_sq": eas,
                }
                legacy_name_to_buf[pname] = ea
            pid_counter += 1
        legacy_param_groups.append(
            {
                "name": gname,
                "params": pids,
                "lr": 2e-3 if is_m else 6e-4,
                "base_lr": 2e-3 if is_m else 6e-4,
                "weight_decay": 0.03 if is_m else 0.1,
                "use_muon": is_m,
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
            }
        )
    legacy_opt_sd = {"state": legacy_state, "param_groups": legacy_param_groups}

    # Save legacy checkpoint and verify direct load_optimizer_state_compat + end-to-end train --resume auto
    m_dst = build_model(
        "looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **_TINY_CFG
    )
    m_dst.load_state_dict(dict(unfused_model_sd), strict=True)
    opt_dst = build_optimizer(m_dst, optimizer_name="muon", lr=6e-4, muon_lr=2e-3)
    status = load_optimizer_state_compat(
        opt_dst, legacy_opt_sd, m_dst, saved_model_sd=unfused_model_sd
    )
    assert status.startswith("fused_migrated") and "reset=0" in status, f"Unexpected status: {status}"

    # Verify concatenated momentum buffers match legacy slices bit-for-bit
    expected_qkv_mb = torch.cat(
        (
            legacy_name_to_buf["prelude.0.attn.q_proj.weight"],
            legacy_name_to_buf["prelude.0.attn.k_proj.weight"],
            legacy_name_to_buf["prelude.0.attn.v_proj.weight"],
        ),
        dim=0,
    )
    assert torch.equal(opt_dst.state[m_dst.prelude[0].attn.qkv_proj.weight]["momentum_buffer"], expected_qkv_mb)
    expected_gu_mb = torch.cat(
        (
            legacy_name_to_buf["core.0.ffn.gate_proj.weight"],
            legacy_name_to_buf["core.0.ffn.up_proj.weight"],
        ),
        dim=0,
    )
    assert torch.equal(opt_dst.state[m_dst.core[0].ffn.gate_up_proj.weight]["momentum_buffer"], expected_gu_mb)
    expected_eng_ea = torch.cat(
        [legacy_name_to_buf[f"engram_table.tables_2gram.{i}.weight"] for i in range(4)]
        + [legacy_name_to_buf[f"engram_table.tables_3gram.{j}.weight"] for j in range(4)],
        dim=0,
    )
    assert torch.equal(opt_dst.state[m_dst.engram_table.table.weight]["exp_avg"], expected_eng_ea)

    # Verify fallback when resuming a mismatched optimizer type (e.g. AdamW checkpoint -> Muon)
    opt_adam = build_optimizer(m_dst, optimizer_name="adamw", lr=6e-4)
    fallback_status = load_optimizer_state_compat(
        opt_adam, legacy_opt_sd, m_dst, saved_model_sd=unfused_model_sd
    )
    assert fallback_status.startswith("reset_mismatched")

    # End-to-end train.py --resume auto from a legacy unfused checkpoint on disk
    resume_dir = tmp_path / "legacy_resume_run"
    resume_dir.mkdir()
    legacy_cfg_dict = m_src.cfg.to_dict()
    legacy_cfg_dict.pop("use_fused_ops", None)  # simulate 3a90953 config without use_fused_ops
    torch.save(
        {
            "config": legacy_cfg_dict,
            "model_state_dict": unfused_model_sd,
            "optimizer_state_dict": legacy_opt_sd,
            "step": 2,
            "tokens_seen": 128,
            "val_ppl": 50.0,
            "best_val_ppl": 50.0,
            "param_counts": {},
        },
        resume_dir / "ckpt_latest.pt",
    )
    res_args = train_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(resume_dir),
            "--synthetic",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--optimizer", "muon",
            "--ce-backend", "triton",
            "--deep-supervision", "stochastic",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--max-steps", "4",
            "--val-batches", "1",
            "--eval-every", "4",
            "--save-every", "4",
            "--resume", "auto",
        ]
    )
    summary = train(res_args)
    assert summary["steps"] == 4
    assert summary["tokens_seen"] == 128 + 2 * 2 * 2 * 16
    assert (resume_dir / "ckpt_final.pt").exists()


def test_cuda_stream_prefetcher_cursor_and_kd_sft_turbo_cli(tmp_path: Path):
    """CUDAStreamPrefetcher preserves exact shard cursors, and KD/SFT accept turbo Blackwell flags."""
    shard_dir = tmp_path / "prefetch_shards"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(np.arange(0, 4000, dtype=np.uint32).tobytes())

    base_stream = BinShardStream(shard_dir, seq_len=8, batch_size=2, val_batches=0, prefetch_batches=2)
    pf = CUDAStreamPrefetcher(base_stream, device=torch.device("cpu"), enabled=True)
    try:
        x1, _ = pf.next_batch()
        st1 = pf.state_dict()
        assert st1 is not None
        x2, _ = pf.next_batch()
        assert int(x2[0, 0].item()) == int(x1[0, 0].item()) + 18
        # Rewind to st1 and confirm exact replay
        pf.load_state_dict(st1)
        x2_replay, _ = pf.next_batch()
        assert torch.equal(x2, x2_replay)
        # Shape switch keeps zero skipped tokens
        pf.set_shape(batch_size=1, seq_len=16)
        x3, _ = pf.next_batch()
        assert x3.shape == (1, 16)
        assert int(x3[0, 0].item()) == 36
    finally:
        pf.close()

    # KD & SFT CLI flag parsing for all new Blackwell options
    k_args = kd_parse_args(
        [
            "--ce-backend", "triton",
            "--compile-mode", "default",
            "--grad-checkpoint-mode", "mlp",
            "--no-fused-ops",
            "--fp8",
        ]
    )
    assert k_args.ce_backend == "triton" and k_args.no_fused_ops is True

    s_args = sft_parse_args(
        [
            "--ce-backend", "triton",
            "--compile-mode", "default",
            "--grad-checkpoint-mode", "none",
            "--deep-supervision", "stochastic",
            "--no-fused-ops",
            "--fp8",
            "--fp8-recipe", "tensorwise",
        ]
    )
    assert s_args.ce_backend == "triton"
    assert s_args.compile_mode == "default"
    assert s_args.grad_checkpoint_mode == "none"
    assert s_args.deep_supervision == "stochastic"
    assert s_args.no_fused_ops is True
    assert s_args.fp8 is True

    # Fast 2-step CPU SFT smoke with new flags (--ce-backend triton, --deep-supervision stochastic)
    class _DummyTok:
        pad_token_id = 0
        def convert_tokens_to_ids(self, tok):
            return 1 if tok == "<|im_start|>" else 2
        def encode(self, text, add_special_tokens=False):
            return [((ord(c) % 200) + 10) for c in text] or [10]

    sft_jsonl = tmp_path / "mini_sft.jsonl"
    sft_jsonl.write_text(
        '{"messages":[{"role":"user","content":"hello world"},{"role":"assistant","content":"hi there friend"}]}\n' * 8,
        encoding="utf-8",
    )
    sft_run_args = sft_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(tmp_path / "sft_smoke"),
            "--sft-data", str(sft_jsonl),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-backend", "triton",
            "--grad-checkpoint-mode", "none",
            "--deep-supervision", "stochastic",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "2",
            "--save-every", "2",
        ]
    )
    sft_res = train_sft(sft_run_args, tokenizer=_DummyTok(), model_overrides=_TINY_CFG)
    assert sft_res["steps"] == 2
    assert (tmp_path / "sft_smoke" / "ckpt_final.pt").exists()


def test_custom_ops_opcheck_non_contiguous_and_engram_compile():
    """Verify torch.library.opcheck on non-contiguous inputs + torch.compile EngramGate -> fused_add_rms_norm."""
    from fused_ops import (
        _fused_add_rms_norm_fwd_op,
        _fused_swiglu_fwd_op,
        _qkv_qk_norm_rope_fwd_op,
    )
    from triton_ce import _triton_dual_linear_ce_fwd_op, _triton_linear_ce_fwd_op

    torch.manual_seed(41)
    # 1. Non-contiguous inputs via transpose (exact pattern produced by EngramGate.dw_conv -> transpose(1, 2))
    x_nc = torch.randn(2, 64, 12, requires_grad=True).transpose(1, 2)  # (2, 12, 64), non-contiguous!
    res_nc = torch.randn(2, 64, 12, requires_grad=True).transpose(1, 2)
    w_norm = torch.ones(64, requires_grad=True)
    assert not x_nc.is_contiguous() and not res_nc.is_contiguous()

    torch.library.opcheck(
        _fused_add_rms_norm_fwd_op,
        (x_nc, res_nc, w_norm, 1e-6),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # Shape-mismatch validation guard (P1.2)
    with pytest.raises(ValueError, match="shape mismatch"):
        fused_add_rms_norm(torch.randn(2, 4, 64), torch.randn(2, 5, 64), w_norm, 1e-6)

    # 2. Non-contiguous fused_swiglu opcheck
    gu_nc = torch.randn(2, 128, 8, requires_grad=True).transpose(1, 2)
    assert not gu_nc.is_contiguous()
    torch.library.opcheck(
        _fused_swiglu_fwd_op,
        (gu_nc,),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 3. Non-contiguous qkv_qk_norm_rope opcheck + None-grad guard (P2.2)
    n_h, n_kv, hd = 4, 2, 16
    qkv_nc = torch.randn(2, (n_h + 2 * n_kv) * hd, 8, requires_grad=True).transpose(1, 2)
    qw = torch.ones(hd, requires_grad=True)
    kw = torch.ones(hd, requires_grad=True)
    rope = RotaryEmbedding(hd, 16)
    cos, sin = rope(8, torch.float32)
    assert not qkv_nc.is_contiguous()
    torch.library.opcheck(
        _qkv_qk_norm_rope_fwd_op,
        (qkv_nc, qw, kw, cos, sin, n_h, n_kv, hd, 1e-6),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    # Only V receives gradient (dq=None, dk=None)
    qkv_v = torch.randn(2, 8, (n_h + 2 * n_kv) * hd, requires_grad=True)
    _, _, v_only = fused_qkv_qk_norm_rope(qkv_v, qw, kw, cos, sin, n_h, n_kv, hd, 1e-6)
    v_only.sum().backward()
    assert qkv_v.grad is not None and torch.isfinite(qkv_v.grad).all()

    # 4. Non-contiguous triton_ce single & dual opcheck
    x1_nc = torch.randn(16, 12, requires_grad=True).t()  # (12, 16), non-contiguous!
    x2_nc = torch.randn(16, 12, requires_grad=True).t()
    w_ce_nc = torch.randn(16, 32, requires_grad=True).t()  # (32, 16), non-contiguous!
    tgt = torch.randint(0, 32, (12,))
    assert not x1_nc.is_contiguous() and not w_ce_nc.is_contiguous()
    torch.library.opcheck(
        _triton_linear_ce_fwd_op,
        (x1_nc, w_ce_nc, tgt, -100),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    torch.library.opcheck(
        _triton_dual_linear_ce_fwd_op,
        (x1_nc, x2_nc, w_ce_nc, tgt, -100),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 5. End-to-end torch.compile(fullgraph=True) of EngramGate -> fused_add_rms_norm (non-contiguous conv_out)
    gate = EngramGate(engram_dim=32, dim=64, conv_kernel=4, use_fused_ops=True)
    norm_w = nn.Parameter(torch.ones(64))

    def _engram_to_add_norm(delta, residual, k_n, v):
        conv_out, h_mid = gate.forward_with_kv_residual(delta, residual, k_n, v)
        y_next, h_next = fused_add_rms_norm(conv_out, h_mid, norm_w, 1e-6)
        return y_next.sum() + h_next.sum()

    dynamo.reset()
    compiled_fn = torch.compile(_engram_to_add_norm, fullgraph=True)
    d_in = torch.randn(2, 12, 64, requires_grad=True)
    r_in = torch.randn(2, 12, 64, requires_grad=True)
    e_in = torch.randn(2, 12, 32)
    kn, vv = gate.precompute_kv(e_in)
    loss_c = compiled_fn(d_in, r_in, kn, vv)
    loss_c.backward()
    loss_ref = _engram_to_add_norm(d_in.detach(), r_in.detach(), kn.detach(), vv.detach())
    assert torch.allclose(loss_c.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
    assert d_in.grad is not None and r_in.grad is not None and norm_w.grad is not None
