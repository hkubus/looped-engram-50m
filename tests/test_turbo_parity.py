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

from data import BinShardStream
from engram import EngramGate, _EngramRMSNorm
from fp8_utils import should_convert_to_fp8
from losses import chunked_linear_cross_entropy
from model import GQAAttention, PreludeGate, RMSNorm, RotaryEmbedding, build_model
from optim import MuonAdamW, build_optimizer, zeropower_via_newtonschulz5, zeropower_via_newtonschulz5_batched
from train import parse_args as train_parse_args, train
from train_kd import parse_args as kd_parse_args
from triton_ce import triton_linear_cross_entropy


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
    """Native enable_gqa SDPA + BTHD-layout RoPE matches legacy expand/reshape + BHSD RoPE."""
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

    # Legacy BHSD RoPE + manual K/V expand/reshape reference
    attn.zero_grad(set_to_none=True)
    x_ref = x_new.detach().clone().requires_grad_(True)
    q = attn.q_norm(attn.q_proj(x_ref).view(B, T, cfg.n_heads, cfg.head_dim)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x_ref).view(B, T, cfg.n_kv_heads, cfg.head_dim)).transpose(1, 2)
    v = attn.v_proj(x_ref).view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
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
    out_ref = attn.o_proj(out_ref.transpose(1, 2).contiguous().view(B, T, cfg.dim))
    out_ref.backward(grad_out)

    assert torch.allclose(out_new, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_grad_new, x_ref.grad, atol=1e-5, rtol=1e-5)
    for n, p in attn.named_parameters():
        assert torch.allclose(grads_new[n], p.grad, atol=1e-5, rtol=1e-5), f"Mismatch in {n}"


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
    """FP8 filter selects all 70 heavy 16-aligned transformer linears and skips sensitive/tiny ones."""
    model = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        engram_2gram_primes=(101, 103, 107, 109),
        engram_3gram_primes=(211, 223, 227, 229),
    )
    selected = []
    skipped = []
    for fqn, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if should_convert_to_fp8(mod, fqn):
                selected.append((fqn, mod.in_features, mod.out_features))
            else:
                skipped.append((fqn, mod.in_features, mod.out_features))

    # 10 transformer layers (2 prelude + 6 core + 2 coda) x 7 projections = 70 linears
    assert len(selected) == 70, f"Expected 70 FP8 linears, got {len(selected)}"
    for fqn, inf, outf in selected:
        assert inf % 16 == 0 and outf % 16 == 0
        assert min(inf, outf) >= 192
        assert "emb_proj" not in fqn and "prelude_gate" not in fqn and "engram_" not in fqn

    skipped_names = {fqn for fqn, _, _ in skipped}
    assert "emb_proj_in" in skipped_names
    assert "emb_proj_out" in skipped_names
    assert "prelude_gate.gate_proj" in skipped_names
    assert "engram_post_prelude.k_proj" in skipped_names
    assert "engram_core_gate.v_proj" in skipped_names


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
