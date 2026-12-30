#!/usr/bin/env python3
"""G4 Blackwell (RTX PRO 6000, sm_120, 96 GiB) ablation benchmark for looped_engram_50m.

Profiles every optimization tier individually on top of commit 2c5d213:
  1. CUDA numerical parity gate:
       - Tuned single-exit & dual-exit Triton Linear-CE (fp32 + bf16)
       - Fused Triton QKV+QK-Norm+RoPE & Fused SwiGLU kernels
       - Batched Muon + fused CUDA AdamW
  2. Standalone Linear-CE microbenchmark (N=65536, D=64, V=248320, bf16):
       single Triton CE, dual-exit Triton CE (vs 2x single!), CCE, chunked
  3. Standalone Fused QK-Norm+RoPE + SwiGLU microbenchmark (28-layer bandwidth check)
  4. Standalone MuonAdamW optimizer step microbenchmark
  5. End-to-end looped_engram_50m training ablation (tok/s, MFU, peak VRAM, fwd/bwd/opt ms):
       eager -> compile -> Triton CE -> batched Muon -> fused QKV/GateUp (Inductor vs Triton ops)
       -> static CUDA graphs -> reduce-overhead -> FP8 tensorwise & rowwise -> seq-len warmup

Usage on Colab G4:
    python3 bench_g4_turbo.py
    python3 bench_g4_turbo.py --deep-supervision stochastic --steps 12 --warmup 4 --json-out bench_g4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from config import get_preset_config
from fp8_utils import apply_fp8_training, audit_fp8_layers, refresh_fp8_weights
from fused_ops import (
    _eot_dw_conv1d_bwd_ref,
    _eot_dw_conv1d_fwd_ref,
    _powlu_m3_bwd_ref,
    _powlu_m3_fwd_ref,
    fused_add_rms_norm,
    fused_eot_dw_conv1d,
    fused_powlu_m3,
    fused_qkv_qk_norm_rope,
    fused_swiglu,
    has_triton_fused_ops,
)
from losses import (
    chunked_linear_cross_entropy,
    chunked_topk_kd_loss,
    has_cut_cross_entropy,
)
from model import GQAAttention, RotaryEmbedding, SwiGLU, apply_rope, build_model
from optim import MuonAdamW, build_optimizer
from train import StaticStepCUDAGraphRunner, _estimate_looped_flops_per_token
from triton_ce import (
    has_triton_ce,
    triton_dual_linear_cross_entropy,
    triton_linear_cross_entropy,
)


@dataclass
class AblationRow:
    name: str
    status: str
    batch_size: int
    seq_len: int
    ce_backend: str
    ckpt_mode: str
    compile_mode: str
    fused_ops: bool = True
    cudagraphs: bool = False
    fp8: bool = False
    fp8_recipe: str = ""
    fp8_backend: str = ""
    sdpa_backend: str = ""
    grad_accum: int = 1
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    opt_ms: float = 0.0
    total_ms: float = 0.0
    tok_s: float = 0.0
    mfu_fp32acc_pct: float = 0.0
    mfu_bf16acc_pct: float = 0.0
    mfu_fp8_pct: float = 0.0
    mfu_mxfp8_pct: float = 0.0
    peak_vram_gib: float = 0.0
    peak_vram_reserved_gib: float = 0.0
    note: str = ""


def _flush_l2(device: torch.device, mib: int = 160) -> None:
    """Evict Blackwell's 128 MiB L2 cache between independent microbenchmark runs."""
    buf = torch.empty((mib * 1024 * 1024 // 4,), dtype=torch.float32, device=device)
    buf.zero_()
    del buf
    torch.cuda.synchronize(device)


def verify_cuda_parity(device: torch.device, variant: str = "looped_engram_50m") -> dict[str, Any]:
    """Verify exact forward + backward gradient parity on CUDA before running benchmarks."""
    print(f"\n=== 1. CUDA Numerical Parity Gate ({variant}) ===", flush=True)
    # Disable TF32 inside the parity gate so the fp32 reference is true fp32,
    # not TF32-polluted. The outer benchmark re-enables TF32 after this returns.
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    report: dict[str, Any] = {}
    cfg_t = get_preset_config(variant)
    use_vocab_bias = bool(getattr(cfg_t, "vocab_bias", False))

    # A. Single-exit Triton Linear-CE vs F.cross_entropy (fp32 and bf16)
    N, D, V = 2048, cfg_t.d_emb, 16384
    t = torch.randint(0, V, (N,), device=device)
    t[:64] = -100

    for label, x_dtype, w_dtype, loss_tol, grad_tol in [
        ("fp32", torch.float32, torch.float32, 1e-4, 1e-4),
        ("bf16_mixed", torch.bfloat16, torch.float32, 5e-2, 1e-1),
    ]:
        x_ref = torch.randn(N, D, device=device, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
        b_ref = (
            torch.randn(V, device=device, dtype=torch.float32, requires_grad=True)
            if use_vocab_bias
            else None
        )
        l_ref = F.cross_entropy(F.linear(x_ref, w_ref, b_ref), t, ignore_index=-100)
        (l_ref * 0.3).backward()

        x_tri = x_ref.detach().to(x_dtype).clone().requires_grad_(True)
        w_tri = w_ref.detach().to(w_dtype).clone().requires_grad_(True)
        b_tri = (
            b_ref.detach().to(w_dtype).clone().requires_grad_(True)
            if b_ref is not None
            else None
        )
        l_tri = triton_linear_cross_entropy(x_tri, w_tri, t, ignore_index=-100, bias=b_tri)
        (l_tri * 0.3).backward()

        loss_diff = float((l_tri.float() - l_ref.float()).abs().item())
        dx_diff = float((x_tri.grad.float() - x_ref.grad.float()).abs().max().item())
        dw_diff = float((w_tri.grad.float() - w_ref.grad.float()).abs().max().item())
        db_diff = (
            float((b_tri.grad.float() - b_ref.grad.float()).abs().max().item())
            if (b_tri is not None and b_ref is not None)
            else 0.0
        )
        ok = (
            (loss_diff <= loss_tol)
            and (dx_diff <= grad_tol)
            and (dw_diff <= grad_tol)
            and (db_diff <= grad_tol)
        )
        report[f"triton_ce_{label}"] = {
            "loss_diff": loss_diff,
            "dx_max_diff": dx_diff,
            "dw_max_diff": dw_diff,
            "db_max_diff": db_diff,
            "pass": ok,
        }
        print(
            f"  triton_ce      [{label:10s}] loss_diff={loss_diff:.2e} "
            f"dx_max={dx_diff:.2e} dw_max={dw_diff:.2e} db_max={db_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            raise AssertionError(f"CUDA Triton CE parity failed for {label}: {report[f'triton_ce_{label}']}")

    # B. Dual-exit single-pass Triton Linear-CE vs 2x F.cross_entropy (fp32 and bf16)
    for label, x_dtype, w_dtype, loss_tol, grad_tol in [
        ("fp32", torch.float32, torch.float32, 1e-4, 1e-4),
        ("bf16_mixed", torch.bfloat16, torch.float32, 5e-2, 1e-1),
    ]:
        x1_r = torch.randn(N, D, device=device, dtype=torch.float32, requires_grad=True)
        x2_r = torch.randn(N, D, device=device, dtype=torch.float32, requires_grad=True)
        w_r = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
        b_r = (
            torch.randn(V, device=device, dtype=torch.float32, requires_grad=True)
            if use_vocab_bias
            else None
        )
        l1_r = F.cross_entropy(F.linear(x1_r, w_r, b_r), t, ignore_index=-100)
        l2_r = F.cross_entropy(F.linear(x2_r, w_r, b_r), t, ignore_index=-100)
        (0.3 * l1_r + 1.0 * l2_r).backward()

        x1_d = x1_r.detach().to(x_dtype).clone().requires_grad_(True)
        x2_d = x2_r.detach().to(x_dtype).clone().requires_grad_(True)
        w_d = w_r.detach().to(w_dtype).clone().requires_grad_(True)
        b_d = (
            b_r.detach().to(w_dtype).clone().requires_grad_(True)
            if b_r is not None
            else None
        )
        l1_d, l2_d = triton_dual_linear_cross_entropy(
            x1_d, x2_d, w_d, t, ignore_index=-100, bias=b_d
        )
        (0.3 * l1_d + 1.0 * l2_d).backward()

        l_diff = max(
            float((l1_d.float() - l1_r.float()).abs().item()),
            float((l2_d.float() - l2_r.float()).abs().item()),
        )
        dx_diff = max(
            float((x1_d.grad.float() - x1_r.grad.float()).abs().max().item()),
            float((x2_d.grad.float() - x2_r.grad.float()).abs().max().item()),
        )
        dw_diff = float((w_d.grad.float() - w_r.grad.float()).abs().max().item())
        db_diff = (
            float((b_d.grad.float() - b_r.grad.float()).abs().max().item())
            if (b_d is not None and b_r is not None)
            else 0.0
        )
        ok = (
            (l_diff <= loss_tol)
            and (dx_diff <= grad_tol)
            and (dw_diff <= grad_tol)
            and (db_diff <= grad_tol)
        )
        report[f"triton_dual_ce_{label}"] = {
            "loss_diff": l_diff,
            "dx_max_diff": dx_diff,
            "dw_max_diff": dw_diff,
            "db_max_diff": db_diff,
            "pass": ok,
        }
        print(
            f"  triton_dual_ce [{label:10s}] loss_diff={l_diff:.2e} "
            f"dx_max={dx_diff:.2e} dw_max={dw_diff:.2e} db_max={db_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            raise AssertionError(
                f"CUDA Dual Triton CE parity failed for {label}: {report[f'triton_dual_ce_{label}']}"
            )

    # B2. Top-K KD parity (with vocab_bias when variant enables vocab_bias=True)
    N_kd, V_kd, K_kd = 256, 4096, 32
    t_kd = torch.randint(0, V_kd, (N_kd,), device=device)
    t_kd[:16] = -100
    topk_idx = torch.stack([torch.randperm(V_kd, device=device)[:K_kd] for _ in range(N_kd)], dim=0)
    topk_logits = torch.randn(N_kd, K_kd, device=device, dtype=torch.float32)

    xk_ref = torch.randn(N_kd, D, device=device, dtype=torch.float32, requires_grad=True)
    wk_ref = torch.randn(V_kd, D, device=device, dtype=torch.float32, requires_grad=True)
    bk_ref = (
        torch.randn(V_kd, device=device, dtype=torch.float32, requires_grad=True)
        if use_vocab_bias
        else None
    )
    tot_ref, _, _ = chunked_topk_kd_loss(
        xk_ref,
        wk_ref,
        topk_idx,
        topk_logits,
        targets=t_kd,
        temperature=2.0,
        alpha=0.7,
        chunk_size=128,
        backend="chunked",
        bias=bk_ref,
    )
    tot_ref.backward()

    xk_tri = xk_ref.detach().clone().requires_grad_(True)
    wk_tri = wk_ref.detach().clone().requires_grad_(True)
    bk_tri = bk_ref.detach().clone().requires_grad_(True) if bk_ref is not None else None
    tot_tri, _, _ = chunked_topk_kd_loss(
        xk_tri,
        wk_tri,
        topk_idx,
        topk_logits,
        targets=t_kd,
        temperature=2.0,
        alpha=0.7,
        chunk_size=128,
        backend="auto",
        bias=bk_tri,
    )
    tot_tri.backward()
    kd_loss_diff = float((tot_tri.float() - tot_ref.float()).abs().item())
    kd_dx_diff = float((xk_tri.grad.float() - xk_ref.grad.float()).abs().max().item())
    kd_dw_diff = float((wk_tri.grad.float() - wk_ref.grad.float()).abs().max().item())
    kd_db_diff = (
        float((bk_tri.grad.float() - bk_ref.grad.float()).abs().max().item())
        if (bk_tri is not None and bk_ref is not None)
        else 0.0
    )
    ok_kd = (kd_loss_diff <= 1e-4) and (kd_dx_diff <= 1e-4) and (kd_dw_diff <= 1e-4) and (kd_db_diff <= 1e-4)
    report["topk_kd_fp32"] = {
        "loss_diff": kd_loss_diff,
        "dx_max_diff": kd_dx_diff,
        "dw_max_diff": kd_dw_diff,
        "db_max_diff": kd_db_diff,
        "bias": use_vocab_bias,
        "pass": ok_kd,
    }
    print(
        f"  topk_kd        [{'fp32':10s}] loss_diff={kd_loss_diff:.2e} "
        f"dx_max={kd_dx_diff:.2e} dw_max={kd_dw_diff:.2e} db_max={kd_db_diff:.2e} -> {'PASS' if ok_kd else 'FAIL'}",
        flush=True,
    )
    if not ok_kd:
        raise AssertionError(f"CUDA Top-K KD parity failed: {report['topk_kd_fp32']}")

    # C. Fused Triton QKV+QK-Norm+RoPE and Fused SwiGLU parity (fp32 + bf16)
    rope = RotaryEmbedding(cfg_t.head_dim, 256, cfg_t.rope_theta).to(device)
    B_t, T_t = 4, 128
    qw_shape = (cfg_t.n_heads, cfg_t.head_dim) if cfg_t.per_head_qk_norm else (cfg_t.head_dim,)
    kw_shape = (cfg_t.n_kv_heads, cfg_t.head_dim) if cfg_t.per_head_qk_norm else (cfg_t.head_dim,)
    for label, dt, atol, rtol in [
        ("fp32", torch.float32, 1e-4, 1e-4),
        ("bf16", torch.bfloat16, 2e-2, 2e-2),
    ]:
        qkv_dim = (cfg_t.n_heads + 2 * cfg_t.n_kv_heads) * cfg_t.head_dim
        qkv_a = torch.randn(B_t, T_t, qkv_dim, device=device, dtype=dt, requires_grad=True)
        qw_a = torch.randn(qw_shape, device=device, dtype=torch.float32, requires_grad=True)
        kw_a = torch.randn(kw_shape, device=device, dtype=torch.float32, requires_grad=True)
        cos, sin = rope(T_t, dt)

        q_a, k_a, v_a = fused_qkv_qk_norm_rope(
            qkv_a, qw_a, kw_a, cos, sin, cfg_t.n_heads, cfg_t.n_kv_heads, cfg_t.head_dim, cfg_t.norm_eps
        )
        gq = torch.randn_like(q_a)
        gk = torch.randn_like(k_a)
        gv = torch.randn_like(v_a)
        (q_a * gq).sum().add((k_a * gk).sum()).add((v_a * gv).sum()).backward()

        qkv_b = qkv_a.detach().float().requires_grad_(True)
        qw_b = qw_a.detach().clone().requires_grad_(True)
        kw_b = kw_a.detach().clone().requires_grad_(True)
        q_dim = cfg_t.n_heads * cfg_t.head_dim
        kv_dim = cfg_t.n_kv_heads * cfg_t.head_dim
        qr, kr, vr = qkv_b.split((q_dim, kv_dim, kv_dim), dim=-1)
        qr_v = qr.view(B_t, T_t, cfg_t.n_heads, cfg_t.head_dim)
        kr_v = kr.view(B_t, T_t, cfg_t.n_kv_heads, cfg_t.head_dim)
        q_normed = qr_v * torch.rsqrt(qr_v.pow(2).mean(dim=-1, keepdim=True) + cfg_t.norm_eps) * qw_b
        k_normed = kr_v * torch.rsqrt(kr_v.pow(2).mean(dim=-1, keepdim=True) + cfg_t.norm_eps) * kw_b
        q_b = apply_rope(q_normed, cos.float(), sin.float())
        k_b = apply_rope(k_normed, cos.float(), sin.float())
        v_b = vr.view(B_t, T_t, cfg_t.n_kv_heads, cfg_t.head_dim)
        (q_b * gq.float()).sum().add((k_b * gk.float()).sum()).add((v_b * gv.float()).sum()).backward()

        q_b_cmp = q_b.to(dt).float()
        k_b_cmp = k_b.to(dt).float()
        v_b_cmp = v_b.to(dt).float()
        qkv_b_grad_cmp = qkv_b.grad.to(dt).float()
        fwd_diff = max(
            float((q_a.float() - q_b_cmp).abs().max().item()),
            float((k_a.float() - k_b_cmp).abs().max().item()),
            float((v_a.float() - v_b_cmp).abs().max().item()),
        )
        dqkv_diff = float((qkv_a.grad.float() - qkv_b_grad_cmp).abs().max().item())
        dw_diff = max(
            float((qw_a.grad - qw_b.grad).abs().max().item()),
            float((kw_a.grad - kw_b.grad).abs().max().item()),
        )
        ok_qk = (
            torch.allclose(q_a.float(), q_b_cmp, rtol=rtol, atol=atol)
            and torch.allclose(k_a.float(), k_b_cmp, rtol=rtol, atol=atol)
            and torch.allclose(v_a.float(), v_b_cmp, rtol=rtol, atol=atol)
            and torch.allclose(qkv_a.grad.float(), qkv_b_grad_cmp, rtol=rtol * 2, atol=atol * 2)
            and (dw_diff <= atol * 10)
        )
        report[f"fused_qk_norm_rope_{label}"] = {
            "fwd_diff": fwd_diff,
            "dqkv_diff": dqkv_diff,
            "dw_diff": dw_diff,
            "pass": ok_qk,
        }
        print(
            f"  fused_qk_rope  [{label:10s}] fwd={fwd_diff:.2e} dqkv={dqkv_diff:.2e} "
            f"dw={dw_diff:.2e} -> {'PASS' if ok_qk else 'FAIL'}",
            flush=True,
        )
        if not ok_qk:
            raise AssertionError(f"CUDA fused_qkv_qk_norm_rope parity failed for {label}")

        gu_a = torch.randn(B_t, T_t, 2 * cfg_t.d_ff, device=device, dtype=dt, requires_grad=True)
        y_a = fused_swiglu(gu_a)
        gy = torch.randn_like(y_a)
        y_a.backward(gy)

        gu_b = gu_a.detach().float().requires_grad_(True)
        g_b, u_b = gu_b.chunk(2, dim=-1)
        y_b = F.silu(g_b) * u_b
        y_b.backward(gy.float())
        y_b_cmp = y_b.to(dt).float()
        gu_b_grad_cmp = gu_b.grad.to(dt).float()
        sw_fwd = float((y_a.float() - y_b_cmp).abs().max().item())
        sw_bwd = float((gu_a.grad.float() - gu_b_grad_cmp).abs().max().item())
        ok_sw = (
            torch.allclose(y_a.float(), y_b_cmp, rtol=rtol, atol=atol)
            and torch.allclose(gu_a.grad.float(), gu_b_grad_cmp, rtol=rtol * 2, atol=atol * 2)
        )
        report[f"fused_swiglu_{label}"] = {"fwd_diff": sw_fwd, "bwd_diff": sw_bwd, "pass": ok_sw}
        print(
            f"  fused_swiglu   [{label:10s}] fwd={sw_fwd:.2e} bwd={sw_bwd:.2e} -> {'PASS' if ok_sw else 'FAIL'}",
            flush=True,
        )
        if not ok_sw:
            raise AssertionError(f"CUDA fused_swiglu parity failed for {label}")

        # Fused Residual-Add + RMSNorm (non-pow2 dim=576, both with and without downstream dh_out)
        x_ar = torch.randn(B_t, T_t, cfg_t.dim, device=device, dtype=dt, requires_grad=True)
        r_ar = torch.randn(B_t, T_t, cfg_t.dim, device=device, dtype=dt, requires_grad=True)
        w_ar = torch.randn(cfg_t.dim, device=device, dtype=torch.float32, requires_grad=True)
        y_ar, h_ar = fused_add_rms_norm(x_ar, r_ar, w_ar, cfg_t.norm_eps)
        gy_ar = torch.randn_like(y_ar)
        gh_ar = torch.randn_like(h_ar)
        ((y_ar * gy_ar).sum() + (h_ar * gh_ar).sum()).backward()

        x_ref_ar = x_ar.detach().float().requires_grad_(True)
        r_ref_ar = r_ar.detach().float().requires_grad_(True)
        w_ref_ar = w_ar.detach().clone().requires_grad_(True)
        h_ref_ar = (x_ref_ar + r_ref_ar).to(dtype=dt).float()
        y_ref_ar = F.rms_norm(h_ref_ar, (cfg_t.dim,), w_ref_ar, cfg_t.norm_eps)
        ((y_ref_ar * gy_ar.float()).sum() + (h_ref_ar * gh_ar.float()).sum()).backward()

        y_ref_ar_cmp = y_ref_ar.to(dt).float()
        h_ref_ar_cmp = h_ref_ar.to(dt).float()
        x_ref_ar_gcmp = x_ref_ar.grad.to(dt).float()
        r_ref_ar_gcmp = r_ref_ar.grad.to(dt).float()
        ar_fwd = max(
            float((y_ar.float() - y_ref_ar_cmp).abs().max().item()),
            float((h_ar.float() - h_ref_ar_cmp).abs().max().item()),
        )
        ar_dx = max(
            float((x_ar.grad.float() - x_ref_ar_gcmp).abs().max().item()),
            float((r_ar.grad.float() - r_ref_ar_gcmp).abs().max().item()),
        )
        ar_dw = float((w_ar.grad - w_ref_ar.grad).abs().max().item())
        ok_ar = (
            torch.allclose(y_ar.float(), y_ref_ar_cmp, rtol=rtol, atol=atol)
            and torch.allclose(h_ar.float(), h_ref_ar_cmp, rtol=rtol, atol=atol)
            and torch.allclose(x_ar.grad.float(), x_ref_ar_gcmp, rtol=rtol * 2, atol=atol * 2)
            and torch.allclose(r_ar.grad.float(), r_ref_ar_gcmp, rtol=rtol * 2, atol=atol * 2)
            and (ar_dw <= atol * 20)
        )
        report[f"fused_add_rms_norm_{label}"] = {
            "fwd_diff": ar_fwd,
            "dx_diff": ar_dx,
            "dw_diff": ar_dw,
            "pass": ok_ar,
        }
        print(
            f"  fused_add_rms  [{label:10s}] fwd={ar_fwd:.2e} dx={ar_dx:.2e} "
            f"dw={ar_dw:.2e} -> {'PASS' if ok_ar else 'FAIL'}",
            flush=True,
        )
        if not ok_ar:
            raise AssertionError(f"CUDA fused_add_rms_norm parity failed for {label}")

    # D. Batched Muon + fused CUDA AdamW vs unbatched Muon + foreach AdamW
    ov = dict(
        vocab_size=2048,
        engram_2gram_primes=(1009, 1013, 1019, 1021),
        engram_3gram_primes=(2003, 2011, 2017, 2027),
        ce_chunk_size=128,
    )
    m_fast = build_model(variant, load_canon_from_tokenizer=False, engram_dropout=0.0, **ov).to(device)
    m_ref = build_model(variant, load_canon_from_tokenizer=False, engram_dropout=0.0, **ov).to(device)
    m_ref.load_state_dict(m_fast.state_dict())

    opt_fast = build_optimizer(m_fast, optimizer_name="muon", lr=6e-4, muon_lr=2e-3, use_fused_adamw=True)
    opt_ref = build_optimizer(m_ref, optimizer_name="muon", lr=6e-4, muon_lr=2e-3, use_fused_adamw=False)
    assert isinstance(opt_ref, MuonAdamW)
    opt_ref.batched_ns = False

    bx = torch.randint(0, 2048, (2, 64), device=device)
    by = torch.randint(0, 2048, (2, 64), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m_fast(bx, targets=by, deep_supervision="final_only").loss.backward()
        m_ref(bx, targets=by, deep_supervision="final_only").loss.backward()
    opt_fast.step()
    opt_ref.step()

    max_p_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_fast.parameters(), m_ref.parameters())
    )
    opt_ok = max_p_diff < 5e-4
    report["muon_batched_fused_max_diff"] = max_p_diff
    print(f"  muon_batched+fused_adamw max_param_diff={max_p_diff:.2e} -> {'PASS' if opt_ok else 'FAIL'}", flush=True)
    if not opt_ok:
        raise AssertionError(f"Batched Muon parity failed: max_param_diff={max_p_diff}")

    del m_fast, m_ref, opt_fast, opt_ref
    gc.collect()
    torch.cuda.empty_cache()

    # H. PowLU m=3 parity (P0-6: was missing from the gate). Fused fwd+bwd vs
    # the exact PyTorch references, fp32 and bf16.
    for label, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        gate_up = torch.randn(4096, 128, device=device, dtype=dt)
        gate_up.requires_grad_(True)
        dy = torch.randn(4096, 64, device=device, dtype=dt)
        out_f = fused_powlu_m3(gate_up)
        out_r = _powlu_m3_fwd_ref(gate_up)
        fwd_diff = float((out_f.float() - out_r.float()).abs().max().item())
        out_f.backward(dy)
        dx_f = gate_up.grad.clone()
        gate_up.grad = None
        out_r.backward(dy)
        dx_r = gate_up.grad.clone()
        bwd_diff = float((dx_f.float() - dx_r.float()).abs().max().item())
        tol = 2e-2 if dt == torch.bfloat16 else 1e-5
        ok = fwd_diff <= tol and bwd_diff <= tol
        report[f"powlu_m3_{label}"] = {"fwd_max_diff": fwd_diff, "bwd_max_diff": bwd_diff, "ok": ok}
        print(f"  powlu_m3[{label}] fwd={fwd_diff:.2e} bwd={bwd_diff:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise AssertionError(f"PowLU parity failed [{label}]: fwd={fwd_diff} bwd={bwd_diff}")

    # I. Canon K=4 EOT-masked depthwise conv1d parity (P0-6: was missing).
    # Fused fwd+bwd vs the exact references on random tap bitmasks.
    for label, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        B, T, D, K = 2, 256, 64, 4
        x_c = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
        bitmask = torch.randint(0, 2**K, (B, T), device=device, dtype=torch.uint8)
        w_c = torch.randn(D, K, device=device, dtype=dt, requires_grad=True)
        b_c = torch.randn(D, device=device, dtype=dt, requires_grad=True)
        dy_c = torch.randn(B, T, D, device=device, dtype=dt)
        out_f = fused_eot_dw_conv1d(x_c, bitmask, w_c, b_c, K)
        out_r = _eot_dw_conv1d_fwd_ref(x_c, bitmask, w_c, b_c, K)
        fwd_diff = float((out_f.float() - out_r.float()).abs().max().item())
        out_f.backward(dy_c)
        grads_f = (x_c.grad.clone(), w_c.grad.clone(), b_c.grad.clone())
        x_c.grad = None; w_c.grad = None; b_c.grad = None
        out_r.backward(dy_c)
        grads_r = (x_c.grad.clone(), w_c.grad.clone(), b_c.grad.clone())
        bwd_diff = max(
            float((a.float() - b.float()).abs().max().item()) for a, b in zip(grads_f, grads_r)
        )
        tol = 2e-2 if dt == torch.bfloat16 else 1e-5
        ok = fwd_diff <= tol and bwd_diff <= tol
        report[f"canon_k4_conv1d_{label}"] = {"fwd_max_diff": fwd_diff, "bwd_max_diff": bwd_diff, "ok": ok}
        print(f"  canon_k4_conv1d[{label}] fwd={fwd_diff:.2e} bwd={bwd_diff:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise AssertionError(f"Canon K=4 parity failed [{label}]: fwd={fwd_diff} bwd={bwd_diff}")

    # Restore the caller's TF32 settings after the parity gate.
    torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
    torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    return report


def bench_ce_micro(
    device: torch.device,
    N: int = 65536,
    D: int = 64,
    V: int = 248320,
    iters: int = 10,
    use_bias: bool = False,
) -> list[dict[str, Any]]:
    """Standalone Linear-CE & Top-K KD microbenchmark including dual-exit single-pass Triton CE."""
    print(
        f"\n=== 2. Standalone Linear-CE/KD Microbenchmark (N={N:,}, D={D}, V={V:,}, bias={use_bias}, bf16) ===",
        flush=True,
    )
    x1 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.randn(V, device=device, dtype=torch.float32, requires_grad=True) if use_bias else None
    t = torch.randint(0, V, (N,), device=device)

    rows = []
    # Single-exit backends
    backends: list[tuple[str, int]] = [("triton", 16384)]
    if not use_bias and has_cut_cross_entropy():
        backends.append(("cce", 16384))
        backends.append(("cce_torch_compile", 16384))
    backends.append(("chunked", 4096))

    for name, cs in backends:
        gc.collect()
        torch.cuda.empty_cache()
        _flush_l2(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            for _ in range(3):
                x1.grad = None
                w.grad = None
                if b is not None:
                    b.grad = None
                loss = chunked_linear_cross_entropy(x1, w, t, chunk_size=cs, backend=name, bias=b)
                loss.backward()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(iters):
                x1.grad = None
                w.grad = None
                if b is not None:
                    b.grad = None
                loss = chunked_linear_cross_entropy(x1, w, t, chunk_size=cs, backend=name, bias=b)
                loss.backward()
            ev_e.record()
            torch.cuda.synchronize(device)

            ms = ev_s.elapsed_time(ev_e) / iters
            tok_s = N / (ms * 1e-3)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
            row = {"backend": name, "chunk_size": cs, "bias": use_bias, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)}
            rows.append(row)
            print(f"  {name:22s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)
        except Exception as err:
            rows.append({"backend": name, "bias": use_bias, "error": str(err)})
            print(f"  {name:22s} | ERROR: {err}", flush=True)

    # Dual-exit comparison: 2x single triton vs 1x single-pass dual triton
    for dual_label, use_dual in [("2x_triton_single", False), ("1x_triton_dual_pass", True)]:
        gc.collect()
        torch.cuda.empty_cache()
        _flush_l2(device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3):
            x1.grad = x2.grad = w.grad = None
            if b is not None:
                b.grad = None
            if use_dual:
                l1, l2 = triton_dual_linear_cross_entropy(x1, x2, w, t, bias=b)
            else:
                l1 = triton_linear_cross_entropy(x1, w, t, bias=b)
                l2 = triton_linear_cross_entropy(x2, w, t, bias=b)
            (0.3 * l1 + l2).backward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            x1.grad = x2.grad = w.grad = None
            if b is not None:
                b.grad = None
            if use_dual:
                l1, l2 = triton_dual_linear_cross_entropy(x1, x2, w, t, bias=b)
            else:
                l1 = triton_linear_cross_entropy(x1, w, t, bias=b)
                l2 = triton_linear_cross_entropy(x2, w, t, bias=b)
            (0.3 * l1 + l2).backward()
        ev_e.record()
        torch.cuda.synchronize(device)

        ms = ev_s.elapsed_time(ev_e) / iters
        tok_s = N / (ms * 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        rows.append({"backend": dual_label, "bias": use_bias, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)})
        print(f"  {dual_label:22s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)

    # Top-K KD microbenchmark (respects vocab_bias when enabled on variant)
    K_kd = 64
    topk_idx = torch.randint(0, V, (N, K_kd), device=device, dtype=torch.long)
    topk_logits = torch.randn(N, K_kd, device=device, dtype=torch.float32)
    gc.collect()
    torch.cuda.empty_cache()
    _flush_l2(device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for _ in range(2):
            x1.grad = w.grad = None
            if b is not None:
                b.grad = None
            kd_tot, _, _ = chunked_topk_kd_loss(
                x1, w, topk_idx, topk_logits, targets=t, temperature=1.0, alpha=0.7, backend="auto", bias=b
            )
            kd_tot.backward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            x1.grad = w.grad = None
            if b is not None:
                b.grad = None
            kd_tot, _, _ = chunked_topk_kd_loss(
                x1, w, topk_idx, topk_logits, targets=t, temperature=1.0, alpha=0.7, backend="auto", bias=b
            )
            kd_tot.backward()
        ev_e.record()
        torch.cuda.synchronize(device)
        ms = ev_s.elapsed_time(ev_e) / iters
        tok_s = N / (ms * 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        rows.append({"backend": "kd_topk_auto", "bias": use_bias, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)})
        print(f"  {'kd_topk_auto':22s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)
    except Exception as err:
        rows.append({"backend": "kd_topk_auto", "bias": use_bias, "error": str(err)})
        print(f"  {'kd_topk_auto':22s} | ERROR: {err}", flush=True)

    del x1, x2, w, b, t, topk_idx, topk_logits
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_fused_ops_micro(
    device: torch.device,
    B: int = 32,
    T: int = 2048,
    iters: int = 20,
    variant: str = "looped_engram_50m",
) -> dict[str, float]:
    """Microbenchmark fused Triton Add+RMSNorm, QK-Norm+RoPE & SwiGLU vs unfused PyTorch ops."""
    cfg = get_preset_config(variant)
    eff_layers = float(cfg.effective_layers)
    print(
        f"\n=== 3. Fused Add+RMSNorm, QK-Norm+RoPE & SwiGLU Microbenchmark ({variant}, B={B}, T={T}, x{int(eff_layers)} layers) ===",
        flush=True,
    )
    rope = RotaryEmbedding(cfg.head_dim, T, cfg.rope_theta).to(device)
    cos, sin = rope(T, torch.bfloat16)

    qkv = torch.randn(B, T, (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    qw_shape = (cfg.n_heads, cfg.head_dim) if cfg.per_head_qk_norm else (cfg.head_dim,)
    kw_shape = (cfg.n_kv_heads, cfg.head_dim) if cfg.per_head_qk_norm else (cfg.head_dim,)
    qw = torch.ones(qw_shape, device=device, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(kw_shape, device=device, dtype=torch.float32, requires_grad=True)
    gu = torch.randn(B, T, 2 * cfg.d_ff, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_res = torch.randn(B, T, cfg.dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    r_res = torch.randn(B, T, cfg.dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.ones(cfg.dim, device=device, dtype=torch.float32, requires_grad=True)

    results: dict[str, float] = {}
    for label, use_fused in [("pytorch_eager", False), ("triton_fused_ops", True)]:
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim

        def _step():
            qkv.grad = qw.grad = kw.grad = gu.grad = x_res.grad = r_res.grad = rw.grad = None
            if use_fused:
                y1, h1 = fused_add_rms_norm(x_res, r_res, rw, cfg.norm_eps)
                y2, h2 = fused_add_rms_norm(y1, h1, rw, cfg.norm_eps)
                q, k, v = fused_qkv_qk_norm_rope(
                    qkv, qw, kw, cos, sin, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps
                )
                s = fused_swiglu(gu)
            else:
                h1 = x_res + r_res
                with torch.amp.autocast("cuda", enabled=False):
                    y1 = F.rms_norm(h1, (cfg.dim,), rw.to(torch.bfloat16), cfg.norm_eps)
                h2 = y1 + h1
                with torch.amp.autocast("cuda", enabled=False):
                    y2 = F.rms_norm(h2, (cfg.dim,), rw.to(torch.bfloat16), cfg.norm_eps)
                qr, kr, vr = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                qr_v = qr.view(B, T, cfg.n_heads, cfg.head_dim)
                kr_v = kr.view(B, T, cfg.n_kv_heads, cfg.head_dim)
                with torch.amp.autocast("cuda", enabled=False):
                    if cfg.per_head_qk_norm:
                        qn = (qr_v.float() * torch.rsqrt(qr_v.float().pow(2).mean(dim=-1, keepdim=True) + cfg.norm_eps) * qw).to(torch.bfloat16)
                        kn = (kr_v.float() * torch.rsqrt(kr_v.float().pow(2).mean(dim=-1, keepdim=True) + cfg.norm_eps) * kw).to(torch.bfloat16)
                    else:
                        qn = F.rms_norm(qr_v, (cfg.head_dim,), qw.to(torch.bfloat16), cfg.norm_eps)
                        kn = F.rms_norm(kr_v, (cfg.head_dim,), kw.to(torch.bfloat16), cfg.norm_eps)
                q = apply_rope(qn, cos, sin)
                k = apply_rope(kn, cos, sin)
                v = vr.view(B, T, cfg.n_kv_heads, cfg.head_dim)
                g, u = gu.chunk(2, dim=-1)
                s = F.silu(g) * u
            loss = y2.float().mean() + h2.float().mean() + q.float().mean() + k.float().mean() + v.float().mean() + s.float().mean()
            loss.backward()

        for _ in range(5):
            _step()
        torch.cuda.synchronize(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            _step()
        ev_e.record()
        torch.cuda.synchronize(device)
        ms_layer = ev_s.elapsed_time(ev_e) / iters
        results[label] = round(ms_layer * eff_layers, 2)
        print(f"  {label:22s} | {ms_layer:6.3f} ms/layer | {ms_layer*eff_layers:6.2f} ms / {int(eff_layers)} layers", flush=True)

    del qkv, qw, kw, gu, x_res, r_res, rw, rope
    gc.collect()
    torch.cuda.empty_cache()
    return results


def bench_optimizer_micro(
    device: torch.device,
    iters: int = 10,
    variant: str = "looped_engram_50m",
) -> dict[str, float]:
    """Compare unbatched Muon + non-fused AdamW vs batched Muon + fused CUDA AdamW."""
    print(f"\n=== 4. Standalone MuonAdamW Optimizer Step Microbenchmark ({variant}) ===", flush=True)
    results: dict[str, float] = {}
    for label, batched_ns, fused_adamw in [
        ("legacy_unbatched", False, False),
        ("turbo_batched_fused", True, True),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        m = build_model(variant, load_canon_from_tokenizer=False).to(device)
        opt = build_optimizer(m, optimizer_name="muon", lr=6e-4, muon_lr=2e-3, use_fused_adamw=fused_adamw)
        assert isinstance(opt, MuonAdamW)
        opt.batched_ns = batched_ns
        for p in m.parameters():
            p.grad = torch.randn_like(p)

        for _ in range(3):
            opt.step()
        torch.cuda.synchronize(device)

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            opt.step()
        ev_e.record()
        torch.cuda.synchronize(device)

        ms = ev_s.elapsed_time(ev_e) / iters
        results[label] = round(ms, 2)
        print(f"  {label:22s} | {ms:6.2f} ms / opt.step", flush=True)
        del m, opt
        gc.collect()
        torch.cuda.empty_cache()
    if results.get("turbo_batched_fused", 0) > 0:
        print(f"  speedup: {results['legacy_unbatched'] / results['turbo_batched_fused']:.2f}x", flush=True)
    return results


def _run_e2e_config(
    name: str,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    ce_backend: str,
    ce_chunk_size: int,
    ckpt_mode: str,
    compile_mode: str,
    use_fused_ops: bool,
    use_cudagraphs: bool,
    fp8_recipe: str,
    batched_opt: bool,
    deep_supervision: str,
    warmup: int,
    steps: int,
    gpu_tflops_fp32acc: float,
    gpu_tflops_bf16acc: float,
    gpu_tflops_fp8: float = 1006.0,
    gpu_tflops_mxfp8: float = 2012.0,
    variant: str = "looped_engram_50m",
    sdpa_backend: str = "",
    grad_accum: int = 1,
    fp8_backend: str = "torchao",
) -> AblationRow:
    """Run one end-to-end ablation row (P0-6: row-scoped CDT save/restore,
    static-CG fwd/bwd split events, FP8/MXFP8 MFU denominators, post-step
    refresh_fp8_weights; P2-45/46: CG-row dropout zeroing, cache_limit restore).
    """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    grad_accum = max(1, int(grad_accum))
    use_fp8 = bool(fp8_recipe)
    row = AblationRow(
        name=name,
        status="ok",
        batch_size=batch_size,
        seq_len=seq_len,
        ce_backend=ce_backend,
        ckpt_mode=ckpt_mode,
        compile_mode=compile_mode,
        fused_ops=use_fused_ops,
        cudagraphs=use_cudagraphs,
        fp8=use_fp8,
        fp8_recipe=fp8_recipe,
        fp8_backend=(fp8_backend if use_fp8 else ""),
        sdpa_backend=sdpa_backend,
        grad_accum=grad_accum,
    )

    # P0-6: save the process-global Inductor CDT flag; restored in `finally`.
    prev_cdt: Optional[bool] = None
    try:
        prev_cdt = bool(torch._inductor.config.coordinate_descent_tuning)
    except Exception:
        prev_cdt = None
    prev_cache_limit: Optional[int] = None  # P2-46: saved at the raise site below

    try:
        cfg = get_preset_config(
            variant,
            ce_chunk_size=ce_chunk_size,
            ce_backend=ce_backend,
            use_fused_ops=use_fused_ops,
        )
        model = build_model(cfg, load_canon_from_tokenizer=False)
        if use_cudagraphs and getattr(model, "engram_table", None) is not None:
            model.engram_table.dropout.p = 0.0  # P2-45
        model.set_grad_checkpointing(ckpt_mode)
        model.set_fused_ops(use_fused_ops)
        if sdpa_backend:
            model.set_sdpa_backend(sdpa_backend)
        model.to(device)
        if use_fp8:
            apply_fp8_training(model, recipe=fp8_recipe, fp8_backend=fp8_backend)
            refresh_fp8_weights(model)

        opt = build_optimizer(
            model,
            optimizer_name="muon",
            lr=6e-4,
            muon_lr=2e-3,
            use_fused_adamw=batched_opt,
        )
        assert isinstance(opt, MuonAdamW)
        opt.batched_ns = batched_opt

        eff_compile = compile_mode
        if use_cudagraphs and eff_compile in ("reduce-overhead", "max-autotune"):
            eff_compile = "max-autotune-no-cudagraphs" if eff_compile == "max-autotune" else "default"

        use_inductor_cg = (not use_cudagraphs) and eff_compile in ("reduce-overhead", "max-autotune")
        if eff_compile == "max-autotune-no-cudagraphs":
            # P0-6: row-scoped CDT unlock (restored in `finally` below so later
            # default-compile rows cannot inherit it).
            try:
                torch._inductor.config.coordinate_descent_tuning = True
            except Exception:
                pass
        elif prev_cdt is not None:
            try:
                torch._inductor.config.coordinate_descent_tuning = prev_cdt
            except Exception:
                pass
        if eff_compile != "eager":
            # P2-46: save before raising; restored in `finally`.
            prev_cache_limit = int(torch._dynamo.config.cache_size_limit)
            torch._dynamo.config.cache_size_limit = max(prev_cache_limit, 64)
            model = torch.compile(model, mode=eff_compile)

        model.train()
        autocast_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
        cg_runner = (
            StaticStepCUDAGraphRunner(
                model=model,
                is_looped=cfg.is_looped,
                deep_supervision=deep_supervision,
                device=device,
                autocast_ctx=autocast_ctx,
                warmup_iters=2,
                enable_split_events=True,  # P0-6: in-graph fwd/bwd split events
            )
            if use_cudagraphs
            else None
        )

        x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        inv_ga = 1.0 / float(grad_accum)

        def _aux(global_micro: int) -> int:
            # P1-24: global micro counter (step*ga+micro), matching train.py.
            if cfg.is_looped and deep_supervision == "stochastic":
                r_min_sup = max(0, int(getattr(cfg, "r_min_sup", 0)))
                n_aux_choices = cfg.default_num_loops - 1 - r_min_sup
                if n_aux_choices > 0 and global_micro % 4 == 0:
                    return r_min_sup + ((global_micro // 4) % n_aux_choices)
            return -1

        # Warmup: ensure all stochastic exits (aux=-1, 0, 1, 2) warm up, compile, & capture before timing
        need_stochastic_warmup = deep_supervision == "stochastic" and (use_cudagraphs or eff_compile != "eager")
        eff_warmup = max(warmup, 36 if need_stochastic_warmup else warmup)
        for i in range(eff_warmup):
            if cg_runner is not None:
                cg_runner.ensure_static_grads()
                opt.zero_grad(set_to_none=False)
                for _m in range(grad_accum):
                    cg_runner.run_micro_step(x, y, aux_exit=_aux(i * grad_accum + _m), loss_scale_val=inv_ga)
            else:
                opt.zero_grad(set_to_none=True)
                for _m in range(grad_accum):
                    if use_inductor_cg:
                        torch.compiler.cudagraph_mark_step_begin()
                    with autocast_ctx():
                        out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i * grad_accum + _m))
                    (out.loss * inv_ga).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if use_fp8:
                refresh_fp8_weights(model)  # P0-2
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        # Timed steps. Event layout per step:
        #   CG rows:    ("cg", e0, e_fwd, e_bwd, e3) with e_fwd/e_bwd recorded
        #               INSIDE the captured graph (true fwd/bwd split; falls back
        #               to e1/e1 when split events are unavailable for the key).
        #   eager rows: ("eager", e0, [(a, e_f, e_b) per micro], e3) so fwd/bwd
        #               stay separable under grad_accum > 1.
        step_events: list[tuple] = []
        for i in range(steps):
            e0 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)
            if cg_runner is not None:
                e1 = torch.cuda.Event(enable_timing=True)
                opt.zero_grad(set_to_none=False)
                e0.record()
                for _m in range(grad_accum):
                    aux_last = _aux(i * grad_accum + _m)
                    cg_runner.run_micro_step(x, y, aux_exit=aux_last, loss_scale_val=inv_ga)
                e1.record()
                split = cg_runner.get_split_events(x, aux_last)
                e_fwd = split[0] if split is not None else e1
                e_bwd = split[1] if split is not None else e1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if use_fp8:
                    refresh_fp8_weights(model)  # P0-2
                e3.record()
                step_events.append(("cg", e0, e_fwd, e_bwd, e3))
            else:
                opt.zero_grad(set_to_none=True)
                e0.record()
                micro_events: list[tuple] = []
                prev = e0
                for _m in range(grad_accum):
                    if use_inductor_cg:
                        torch.compiler.cudagraph_mark_step_begin()
                    e_f = torch.cuda.Event(enable_timing=True)
                    e_b = torch.cuda.Event(enable_timing=True)
                    with autocast_ctx():
                        out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i * grad_accum + _m))
                    e_f.record()
                    (out.loss * inv_ga).backward()
                    e_b.record()
                    micro_events.append((prev, e_f, e_b))
                    prev = e_b
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if use_fp8:
                    refresh_fp8_weights(model)  # P0-2
                e3.record()
                step_events.append(("eager", e0, micro_events, e3))
        torch.cuda.synchronize(device)

        fwd_ms_sum = 0.0
        bwd_ms_sum = 0.0
        opt_ms_sum = 0.0
        total_ms_sum = 0.0
        for ev in step_events:
            if ev[0] == "cg":
                _, e0, e_fwd, e_bwd, e3 = ev
                fwd_ms_sum += e0.elapsed_time(e_fwd)
                bwd_ms_sum += e_fwd.elapsed_time(e_bwd)
                opt_ms_sum += e_bwd.elapsed_time(e3)
                total_ms_sum += e0.elapsed_time(e3)
            else:
                _, e0, micro_events, e3 = ev
                for a, e_f, e_b in micro_events:
                    fwd_ms_sum += a.elapsed_time(e_f)
                    bwd_ms_sum += e_f.elapsed_time(e_b)
                opt_ms_sum += micro_events[-1][2].elapsed_time(e3)
                total_ms_sum += e0.elapsed_time(e3)

        fwd_ms = fwd_ms_sum / steps
        bwd_ms = bwd_ms_sum / steps
        opt_ms = opt_ms_sum / steps
        total_ms = total_ms_sum / steps
        tok_s = (batch_size * seq_len * grad_accum) / (total_ms * 1e-3)
        flops_per_tok = _estimate_looped_flops_per_token(cfg, seq_len, deep_supervision, ckpt_mode=ckpt_mode)
        achieved_tflops = (tok_s * flops_per_tok) / 1e12

        row.fwd_ms = round(fwd_ms, 2)
        row.bwd_ms = round(bwd_ms, 2)
        row.opt_ms = round(opt_ms, 2)
        row.total_ms = round(total_ms, 2)
        row.tok_s = round(tok_s, 1)
        row.mfu_fp32acc_pct = round(100.0 * achieved_tflops / gpu_tflops_fp32acc, 1)
        row.mfu_bf16acc_pct = round(100.0 * achieved_tflops / gpu_tflops_bf16acc, 1)
        if use_fp8:
            # P0-6: plain FP8 MFU uses the 2x-BF16 plain-FP8 peak (1006 TF),
            # NOT the 4x MXFP8 peak (2012 TF) -- the old default misreported
            # plain-FP8 MFU by 2x. MXFP8 rows get their own column.
            row.mfu_fp8_pct = round(100.0 * achieved_tflops / gpu_tflops_fp8, 1)
            if fp8_backend == "mxfp8":
                row.mfu_mxfp8_pct = round(100.0 * achieved_tflops / gpu_tflops_mxfp8, 1)
        row.peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        row.peak_vram_reserved_gib = round(torch.cuda.max_memory_reserved(device) / (1024**3), 2)
        if cg_runner is not None:
            row.note = "fwd/bwd split via in-graph events"
            cg_runner.clear()
    except torch.cuda.OutOfMemoryError as err:
        row.status = "OOM"
        row.peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        row.note = str(err).splitlines()[0][:80]
    except Exception as err:
        row.status = "ERR"
        row.note = str(err).splitlines()[0][:80]
    finally:
        # P0-6/P2-46: restore the process-global flags so this row cannot leak them.
        if prev_cdt is not None:
            try:
                torch._inductor.config.coordinate_descent_tuning = prev_cdt
            except Exception:
                pass
        # P2-46: restore cache_size_limit.
        if prev_cache_limit is not None:
            try:
                torch._dynamo.config.cache_size_limit = prev_cache_limit
            except Exception:
                pass
        gc.collect()
        torch.cuda.empty_cache()

    return row


def _git_commit_hash() -> str:
    """Current commit hash for baseline provenance (Row A). Guarded."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def run_next_lease_row_b(device: torch.device, D: int = 64, V: int = 248320, N: int = 32768) -> dict:
    """Row B: multi-exit (dual) Triton CE fwd+bwd vs 2x single-exit, direct A/B.

    The #751 cutlass_ multi-exit dx/dw rename was never directly measured
    (cutlass_ab.log has 0 multi dx/dw rows), so this measures the real quantity:
    one dual-exit fused call vs two single-exit calls, fwd+bwd. Also records
    ptxas availability for spill checks (cubin artifacts are not present on the
    host, so per-kernel spill counts are reported as not-run when unavailable).
    """
    from triton_ce import triton_dual_linear_cross_entropy, triton_linear_cross_entropy

    res: dict[str, Any] = {"row": "B_cutlass_multi_exit_ce_ab"}
    try:
        x1 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        x2 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
        targets = torch.randint(0, V, (N,), device=device)

        def timeit(fn, iters=20):
            for _ in range(3):
                fn()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize(device)
            return (time.perf_counter() - t0) / iters * 1e3

        def dual_fwd_bwd():
            # P0-5: signature is (hidden_emb_1, hidden_emb_2, weight, targets)
            # -> (loss1, loss2). The old call passed (x, w, t1, t2), so w landed
            # in the hidden_emb_2 slot, an integer target landed in the weight
            # slot, and the returned tuple has no .backward().
            loss1, loss2 = triton_dual_linear_cross_entropy(x1, x2, w, targets)
            (loss1 + loss2).backward()

        def single2_fwd_bwd():
            loss = triton_linear_cross_entropy(x1, w, targets) + triton_linear_cross_entropy(x2, w, targets)
            loss.backward()

        ms_dual = timeit(dual_fwd_bwd)
        ms_single2 = timeit(single2_fwd_bwd)
        res["dual_exit_fwd_bwd_ms"] = round(ms_dual, 3)
        res["single_exit_x2_fwd_bwd_ms"] = round(ms_single2, 3)
        res["dual_vs_2x_single_ratio"] = round(ms_dual / max(ms_single2, 1e-9), 3)
    except Exception as err:
        res["error"] = f"{type(err).__name__}: {err}"[:200]
    try:
        out = subprocess.run(["ptxas", "--version"], capture_output=True, text=True, timeout=10)
        res["ptxas_available"] = out.returncode == 0
        res["ptxas_spill_check"] = (
            "not run: no per-kernel cubin artifacts on this host" if out.returncode == 0 else "ptxas not found"
        )
    except Exception:
        res["ptxas_available"] = False
        res["ptxas_spill_check"] = "ptxas not found"
    return res


def run_next_lease_row_c_probe(device: torch.device, variant: str) -> dict:
    """Row C probe: assert cuDNN kernel names actually appear under sdpa=cudnn."""
    res: dict[str, Any] = {"row": "C_sdpa_cudnn_kernel_names"}
    try:
        cfg = get_preset_config(variant)
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.set_sdpa_backend("cudnn")
        model.to(device)
        model.eval()
        x = torch.randint(0, cfg.vocab_size, (2, 256), device=device)
        with torch.no_grad():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                model(x)
            torch.cuda.synchronize(device)
        names = sorted({e.name for e in prof.key_averages() if "cudnn" in e.name.lower()})
        res["cudnn_kernel_names"] = names[:8]
        res["cudnn_kernel_count"] = len(names)
        res["ok"] = len(names) > 0
    except Exception as err:
        res["error"] = f"{type(err).__name__}: {err}"[:200]
        res["ok"] = False
    return res


def run_next_lease_row_d_flags(device: torch.device, variant: str) -> dict:
    """Row D: Inductor flag A/B (ATEN vs ATEN,TRITON; enable_pdl; persistent TMA).

    Each flag is toggled, a small compiled run is timed, and the previous value
    is restored afterwards (same no-leak discipline as the CDT fix).
    """
    res: dict[str, Any] = {"row": "D_inductor_flags_ab", "flags": {}}
    try:
        cfg = get_preset_config(variant)
        x = torch.randint(0, cfg.vocab_size, (4, 256), device=device)
        y = torch.randint(0, cfg.vocab_size, (4, 256), device=device)

        def time_compiled(tag: str) -> float:
            model = build_model(cfg, load_canon_from_tokenizer=False).to(device)
            model = torch.compile(model, mode="default")
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(3):
                opt.zero_grad()
                out = model(x, targets=y)
                out.loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(5):
                opt.zero_grad()
                out = model(x, targets=y)
                out.loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) / 5 * 1e3
            del model, opt
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
            return ms

        icfg = torch._inductor.config
        saved = {
            "cpu_cpp": getattr(icfg, "cpu_cpp", None),
        }
        base_ms = time_compiled("base")
        res["flags"]["baseline_ms"] = round(base_ms, 3)
        for flag, path in (
            ("triton.enable_pdl", ("triton", "enable_pdl")),
            ("enable_persistent_tma_matmul", ("enable_persistent_tma_matmul",)),
        ):
            obj = icfg
            for part in path[:-1]:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None or not hasattr(obj, path[-1]):
                res["flags"][flag] = "unsupported on this torch"
                continue
            prev = getattr(obj, path[-1])
            try:
                setattr(obj, path[-1], not bool(prev))
                ms = time_compiled(flag)
                res["flags"][flag] = {"prev": bool(prev), "ms": round(ms, 3), "delta_pct": round(100.0 * (ms - base_ms) / max(base_ms, 1e-9), 2)}
            except Exception as err:
                res["flags"][flag] = f"error: {type(err).__name__}: {err}"[:160]
            finally:
                try:
                    setattr(obj, path[-1], prev)
                except Exception:
                    pass
    except Exception as err:
        res["error"] = f"{type(err).__name__}: {err}"[:200]
    return res


def run_sm120_peak_probe(device: torch.device, M: int = 32768, K: int = 576, N: int = 960, iters: int = 50) -> dict:
    """Row E: sm_120 peak probe -- cuBLAS BF16 vs plain FP8 vs MXFP8 (tl.dot_scaled).

    ~10-line microbench per path; every measurement is guarded and records an
    honest error string when unavailable on the host torch/triton.
    """
    res: dict[str, Any] = {"row": "E_sm120_peak_probe", "shape": [M, K, N]}
    a = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=device, dtype=torch.bfloat16)

    def timeit(fn, n=iters):
        for _ in range(5):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) / n * 1e3

    flops = 2.0 * M * K * N
    try:
        ms = timeit(lambda: a @ b)
        res["bf16_cublas"] = {"ms": round(ms, 4), "tflops": round(flops / ms / 1e9, 1)}
    except Exception as err:
        res["bf16_cublas"] = f"error: {err}"[:160]
    try:
        def quant_rowwise(x):
            amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
            scale = amax / 448.0
            q = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return q, scale.float().contiguous()

        aq, ascale = quant_rowwise(a)
        bq, bscale = quant_rowwise(b.t().contiguous())
        # P0-6: bq is [N, K] row-major; torch._scaled_mm requires mat2 as
        # [K, N] column-major, i.e. bq.t() (cf. fp8_utils._scaled_mm_or_fallback).
        # scale_b=bscale.t() ([1, N]) was already correct.
        ms = timeit(lambda: torch._scaled_mm(aq, bq.t(), scale_a=ascale, scale_b=bscale.t(), out_dtype=torch.bfloat16))
        res["plain_fp8_scaled_mm"] = {"ms": round(ms, 4), "tflops": round(flops / ms / 1e9, 1)}
        if "bf16_cublas" in res and isinstance(res["bf16_cublas"], dict):
            res["plain_fp8_vs_bf16"] = round(res["bf16_cublas"]["ms"] / ms, 3)
    except Exception as err:
        res["plain_fp8_scaled_mm"] = f"error: {type(err).__name__}: {err}"[:160]
    try:
        from fp8_utils import has_triton_dot_scaled

        if not has_triton_dot_scaled():
            res["mxfp8_dot_scaled"] = "tl.dot_scaled unavailable on this triton"
        else:
            import triton
            import triton.language as tl
            from fp8_utils import _quantize_mxfp8_1x32, _transpose_quantize_mxfp8_1x32

            @triton.jit
            def _mxfp8_gemm_kernel(
                A_ptr, A_scale_ptr, B_ptr, B_scale_ptr, C_ptr,
                M, N, K,
                stride_am, stride_ak, stride_asm, stride_ask,
                stride_bn, stride_bk, stride_bsn, stride_bsk,
                stride_cm, stride_cn,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
            ):
                # P0-7: mirrors fp8_utils._triton_mxfp8_dot_scaled_kernel.
                # B is the [N, K] row-major transpose-quantized tile, loaded as a
                # [BLOCK_K, BLOCK_N] tile via transposed indexing (stride_bn is the
                # N stride, stride_bk the K stride -- the old code passed them
                # swapped). Scales are [M, K//32] / [N, K//32] E8M0 and must load
                # as [BLOCK_M, BLOCK_K//32] / [BLOCK_N, BLOCK_K//32] tiles per the
                # tl.dot_scaled contract (the old code loaded [BM, BK] / [BK, BN]).
                pid_m = tl.program_id(0)
                pid_n = tl.program_id(1)
                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                m_mask = offs_m < M
                n_mask = offs_n < N
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                num_scale_cols = K // 32
                for k in range(0, K, BLOCK_K):
                    offs_k = k + tl.arange(0, BLOCK_K)
                    offs_ks = (k // 32) + tl.arange(0, BLOCK_K // 32)
                    k_mask = offs_k < K
                    ks_mask = offs_ks < num_scale_cols
                    a = tl.load(
                        A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    a_scale = tl.load(
                        A_scale_ptr + offs_m[:, None] * stride_asm + offs_ks[None, :] * stride_ask,
                        mask=m_mask[:, None] & ks_mask[None, :],
                        other=127,
                    )
                    b = tl.load(
                        B_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                    b_scale = tl.load(
                        B_scale_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk,
                        mask=n_mask[:, None] & ks_mask[None, :],
                        other=127,
                    )
                    acc = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc)
                c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
                tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

            aq, ascale = _quantize_mxfp8_1x32(a)
            bq, bscale = _transpose_quantize_mxfp8_1x32(b)
            c = torch.empty(M, N, device=device, dtype=torch.bfloat16)
            # P0-7: cdiv grid -- floor division dropped tail tiles and could run
            # out of bounds; the masks above handle ragged edges.
            grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
            def run():
                _mxfp8_gemm_kernel[grid](
                    aq, ascale, bq, bscale, c, M, N, K,
                    aq.stride(0), aq.stride(1), ascale.stride(0), ascale.stride(1),
                    bq.stride(0), bq.stride(1), bscale.stride(0), bscale.stride(1),
                    c.stride(0), c.stride(1),
                    BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4,
                )
            ms = timeit(run)
            res["mxfp8_dot_scaled"] = {"ms": round(ms, 4), "tflops": round(flops / ms / 1e9, 1)}
            if isinstance(res.get("bf16_cublas"), dict):
                res["mxfp8_vs_bf16"] = round(res["bf16_cublas"]["ms"] / ms, 3)
    except Exception as err:
        res["mxfp8_dot_scaled"] = f"error: {type(err).__name__}: {err}"[:160]
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="G4 Blackwell throughput ablation benchmark")
    p.add_argument(
        "--variant",
        type=str,
        default="looped_engram_50m",
        choices=[
            "plain_50m",
            "looped_50m",
            "looped_engram_50m",
            "looped_engram_50m_v15",
            "looped_engram_100m_v2b",
            "looped_engram_100m_v2c",
            "looped_engram_50m_v4",
            "looped_engram_100m_v4",
        ],
        help="Model variant to benchmark (default: looped_engram_50m)",
    )
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--deep-supervision", type=str, default="stochastic", choices=["final_only", "stochastic", "full"])
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--gpu-tflops-fp32acc", type=float, default=503.0, help="Blackwell BF16 w/ FP32-acc peak TFLOPS")
    p.add_argument("--gpu-tflops-bf16acc", type=float, default=1006.0, help="Blackwell BF16 w/ BF16-acc peak TFLOPS")
    p.add_argument("--gpu-tflops-fp8", type=float, default=1006.0, help="Plain FP8 w/ FP32-acc peak TFLOPS (2x BF16; P0-6 fix, was 2012)")
    p.add_argument("--gpu-tflops-mxfp8", type=float, default=2012.0, help="MXFP8 (1x32 e8m0) peak TFLOPS (4x BF16; separate MFU column)")
    p.add_argument("--fp8-backend", type=str, default="torchao", choices=["torchao", "native", "mxfp8"], help="Default FP8 backend for rows without an explicit one")
    p.add_argument("--suite", type=str, default="default", choices=["default", "next-lease", "all"], help="Row suite: default matrix, Next-Lease G4 A/B rows A-E, or both")
    p.add_argument("--skip-micro", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()
    variant = args.variant
    cfg_v = get_preset_config(variant)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run bench_g4_turbo.py (run on Colab G4).")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    props = torch.cuda.get_device_properties(device)
    commit = _git_commit_hash()
    print(
        f"[g4-bench] variant={variant} GPU={props.name} sm={props.major}{props.minor} "
        f"vram={props.total_memory / 1024**3:.1f} GiB | commit={commit} suite={args.suite} | "
        f"torch={torch.__version__} triton={has_triton_ce()} fused_ops={has_triton_fused_ops()} "
        f"cce={has_cut_cross_entropy()}",
        flush=True,
    )

    # Print FP8 layer alignment audit for selected variant
    fp8_audit = audit_fp8_layers(build_model(variant, load_canon_from_tokenizer=False))
    print(
        f"[fp8-audit] variant={variant} eligible={fp8_audit['converted']} skipped={fp8_audit['skipped']} "
        f"aligned16={fp8_audit['aligned_16']} aligned32={fp8_audit['aligned_32']}",
        flush=True,
    )

    parity = verify_cuda_parity(device, variant=variant)
    ce_micro = (
        []
        if args.skip_micro
        else bench_ce_micro(
            device,
            D=cfg_v.d_emb,
            V=cfg_v.vocab_size,
            use_bias=bool(getattr(cfg_v, "vocab_bias", False)),
        )
    )
    fused_micro = {} if args.skip_micro else bench_fused_ops_micro(device, variant=variant)
    opt_micro = {} if args.skip_micro else bench_optimizer_micro(device, variant=variant)

    print(f"\n=== 5. End-to-End {variant} Ablation (T={args.seq_len}, ds={args.deep_supervision}) ===", flush=True)
    cce_fallback = (
        "cce_torch_compile"
        if (has_cut_cross_entropy() and not getattr(cfg_v, "vocab_bias", False))
        else "chunked"
    )

    # (name, bs, seq_len, ce_backend, cs, ckpt, compile_mode, fused_ops, cudagraphs,
    #  fp8_recipe, batched_opt, sdpa_backend, grad_accum, fp8_backend, ds_override)
    # P2-6: an EMPTY fp8_backend column means "no explicit backend" -- the row
    # follows the --fp8-backend CLI flag (resolved in the loop below).
    # P0-6: the 10 old B=64 ckpt=none rows (~105-112 GiB, guaranteed OOM on the
    # 96 GiB G4) are retiled to B=32/48 with explicit GA. Old labels kept here
    # for archaeology (rename map): "2_bs64_nockpt_inductor"->2_bs32,
    # "3_bs64_nockpt_ultra_ops"->3_bs48, "4_bs64_nockpt_cg_bf16"->4_bs32,
    # "4b_bs64_default_cg_bf16"->4b_bs48, "4c_bs64_inductor_cg_bf16"->4c_bs32,
    # "5_bs64_nockpt_maxauto"->5_bs32, "8_bs64_nockpt_fp8_tw"->8_bs32,
    # "8b_bs64_inductor_fp8_tw"->8b_bs48, "9_bs64_nockpt_fp8_tw_cg"->9_bs32,
    # "9b_bs64_default_fp8_cg"->9b_bs48, "10_bs64_mlp_fp8_rw_cg"->10_bs32.
    configs = [
        ("0_eager_bs16_cce",         16, args.seq_len, cce_fallback, 16384, "none", "eager",                      False, False, "",           False, "",       1, "", ""),
        ("1_triton_ce_bs16",         16, args.seq_len, "triton",     16384, "none", "default",                    False, False, "",           True,  "",       1, "", ""),
        ("2_bs32_nockpt_inductor",   32, args.seq_len, "triton",     16384, "none", "default",                    False, False, "",           True,  "",       1, "", ""),
        ("3_bs48_nockpt_ultra_ops",  48, args.seq_len, "triton",     16384, "none", "default",                    True,  False, "",           True,  "",       1, "", ""),
        ("4_bs32_nockpt_cg_bf16",    32, args.seq_len, "triton",     16384, "none", "default",                    True,  True,  "",           True,  "",       1, "", ""),
        ("4b_bs48_default_cg_bf16",  48, args.seq_len, "triton",     16384, "none", "default",                    False, True,  "",           True,  "",       1, "", ""),
        ("4c_bs32_inductor_cg_bf16", 32, args.seq_len, "triton",     16384, "none", "reduce-overhead",            True,  False, "",           True,  "",       1, "", ""),
        ("5_bs32_nockpt_maxauto",    32, args.seq_len, "triton",     16384, "none", "max-autotune-no-cudagraphs", True,  False, "",           True,  "",       1, "", ""),
        ("5b_bs48_ga2_nockpt_maxauto", 48, args.seq_len, "triton",   16384, "none", "max-autotune-no-cudagraphs", True,  False, "",           True,  "",       2, "", ""),
        ("6_bs32_mlp_ultra_ops",     32, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  False, "",           True,  "",       1, "", ""),
        ("7_bs32_mlp_cg_bf16",       32, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  True,  "",           True,  "",       1, "", ""),
        ("8_bs32_nockpt_fp8_tw",     32, args.seq_len, "triton",     16384, "none", "default",                    True,  False, "tensorwise", True,  "",       1, "", ""),
        ("8b_bs48_inductor_fp8_tw",  48, args.seq_len, "triton",     16384, "none", "default",                    False, False, "tensorwise", True,  "",       1, "", ""),
        ("9_bs32_nockpt_fp8_tw_cg",  32, args.seq_len, "triton",     16384, "none", "default",                    True,  True,  "tensorwise", True,  "",       1, "", ""),
        ("9b_bs48_default_fp8_cg",   48, args.seq_len, "triton",     16384, "none", "default",                    False, True,  "tensorwise", True,  "",       1, "", ""),
        ("10_bs32_mlp_fp8_rw_cg",    32, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  True,  "rowwise",    True,  "",       1, "", ""),
        ("11_seq512_warmup_fp8",    128, 512,          "triton",     16384, "none", "default",                    True,  True,  "tensorwise", True,  "",       1, "", ""),
        ("12_bs32_nockpt_maxauto",   32, args.seq_len, "triton",     16384, "none", "max-autotune-no-cudagraphs", True,  False, "",           True,  "",       1, "", ""),
        ("13_bs32_nockpt_maxauto_cg", 32, args.seq_len, "triton",    16384, "none", "max-autotune-no-cudagraphs", True,  True,  "",           True,  "",       1, "", ""),
        ("14_bs32_nockpt_cudnn",     32, args.seq_len, "triton",     16384, "none", "max-autotune-no-cudagraphs", True,  False, "",           True,  "cudnn", 1, "", ""),
    ]

    # Next-Lease G4 A/B suite (section 7 Branch 5 rows A-E). Row A: clean
    # baseline at this commit (hash recorded in the JSON) across B and ds.
    # Row C: sdpa backend A/B. Row D: static CG + inductor flags A/B. Row E:
    # native/mxfp8 FP8 backend rows (plus the sm_120 peak probe below).
    next_lease_configs = [
        ("A_baseline_bs16_ds_full",  16, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "full"),
        ("A_baseline_bs16_ds_stoch", 16, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "stochastic"),
        ("A_baseline_bs32_ds_full",  32, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "full"),
        ("A_baseline_bs32_ds_stoch", 32, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "stochastic"),
        ("A_baseline_bs48_ds_full",  48, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "full"),
        ("A_baseline_bs48_ds_stoch", 48, args.seq_len, "triton", 16384, "none", "default", False, False, "", True, "", 1, "", "stochastic"),
        ("C_sdpa_cudnn_bs32",        32, args.seq_len, "triton", 16384, "none", "max-autotune-no-cudagraphs", True, False, "", True, "cudnn",     1, "", ""),
        ("C_sdpa_flash_bs32",        32, args.seq_len, "triton", 16384, "none", "max-autotune-no-cudagraphs", True, False, "", True, "flash",     1, "", ""),
        ("C_sdpa_efficient_bs32",    32, args.seq_len, "triton", 16384, "none", "max-autotune-no-cudagraphs", True, False, "", True, "efficient", 1, "", ""),
        ("D_static_cg_on_bs32",      32, args.seq_len, "triton", 16384, "none", "default",                    True, True,  "", True, "",       1, "", ""),
        ("D_static_cg_off_bs32",     32, args.seq_len, "triton", 16384, "none", "default",                    True, False, "", True, "",       1, "", ""),
        ("D_maxauto_ga2_bs32",       32, args.seq_len, "triton", 16384, "none", "max-autotune-no-cudagraphs", True, False, "", True, "",       2, "", ""),
        ("E_fp8_native_bs32",        32, args.seq_len, "triton", 16384, "none", "default",                    True, False, "rowwise", True, "",   1, "native", ""),
        ("E_fp8_mxfp8_bs32",         32, args.seq_len, "triton", 16384, "none", "default",                    True, False, "rowwise", True, "",   1, "mxfp8",  ""),
    ]
    if args.suite == "next-lease":
        configs = next_lease_configs
    elif args.suite == "all":
        configs = configs + next_lease_configs

    ablation_rows: list[AblationRow] = []
    header = (
        f"{'config':28s} | {'st':3s} | {'bs':3s} | {'ga':2s} | {'seq':4s} | {'fwd':6s} | {'bwd':6s} | {'opt':5s} | "
        f"{'tot':6s} | {'tok/s':8s} | {'MFU32':5s} | {'VRAM':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname, bs, sl, ce_b, cs, ckpt, cmode, f_ops, use_cg, fp8_rec, batched_opt, sdpa_b, ga, fp8_be, ds_ov in configs:
        # P2-6: wire --fp8-backend for rows without an explicit backend.
        fp8_be = fp8_be or args.fp8_backend
        r = _run_e2e_config(
            name=cname,
            device=device,
            batch_size=bs,
            seq_len=sl,
            ce_backend=ce_b,
            ce_chunk_size=cs,
            ckpt_mode=ckpt,
            compile_mode=cmode,
            use_fused_ops=f_ops,
            use_cudagraphs=use_cg,
            fp8_recipe=fp8_rec,
            batched_opt=batched_opt,
            deep_supervision=(ds_ov or args.deep_supervision),
            warmup=args.warmup,
            steps=args.steps,
            gpu_tflops_fp32acc=args.gpu_tflops_fp32acc,
            gpu_tflops_bf16acc=args.gpu_tflops_bf16acc,
            gpu_tflops_fp8=args.gpu_tflops_fp8,
            gpu_tflops_mxfp8=args.gpu_tflops_mxfp8,
            variant=variant,
            sdpa_backend=sdpa_b,
            grad_accum=ga,
            fp8_backend=fp8_be,
        )
        ablation_rows.append(r)
        if r.status == "ok":
            print(
                f"{r.name:28s} | {r.status:3s} | {r.batch_size:3d} | {r.grad_accum:2d} | {r.seq_len:4d} | {r.fwd_ms:6.1f} | {r.bwd_ms:6.1f} | "
                f"{r.opt_ms:5.1f} | {r.total_ms:6.1f} | {r.tok_s/1e3:6.1f}k | {r.mfu_fp32acc_pct:4.1f}% | {r.peak_vram_gib:5.2f}G",
                flush=True,
            )
        else:
            print(f"{r.name:28s} | {r.status:3s} | {r.batch_size:3d} | {r.grad_accum:2d} | {r.seq_len:4d} | {r.note}", flush=True)

    # Next-Lease special probes (rows B, C-kernel-names, D-flags, E-peak).
    next_lease_probes: dict[str, Any] = {}
    if args.suite in ("next-lease", "all"):
        print("\n=== 6. Next-Lease G4 A/B suite probes (rows B, C, D, E) ===", flush=True)
        for key, fn in (
            ("B_cutlass_multi_exit_ce_ab", lambda: run_next_lease_row_b(device, D=cfg_v.d_emb, V=cfg_v.vocab_size)),
            ("C_sdpa_cudnn_kernel_names", lambda: run_next_lease_row_c_probe(device, variant)),
            ("D_inductor_flags_ab", lambda: run_next_lease_row_d_flags(device, variant)),
            ("E_sm120_peak_probe", lambda: run_sm120_peak_probe(device, K=cfg_v.dim, N=cfg_v.dim + 384)),
        ):
            try:
                next_lease_probes[key] = fn()
            except Exception as err:
                next_lease_probes[key] = {"error": f"{type(err).__name__}: {err}"[:200]}
            print(f"  {key}: {json.dumps(next_lease_probes[key])[:400]}", flush=True)

    if args.json_out:
        payload = {
            "variant": variant,
            "gpu": props.name,
            "commit": commit,
            "suite": args.suite,
            "fp8_audit": {k: v for k, v in fp8_audit.items() if k not in ("selected_layers", "skipped_layers")},
            "parity": parity,
            "ce_micro": ce_micro,
            "fused_ops_micro": fused_micro,
            "opt_micro": opt_micro,
            "ablation": [asdict(r) for r in ablation_rows],
            "next_lease_probes": next_lease_probes,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[g4-bench] saved JSON report to {args.json_out} (commit={commit})", flush=True)


if __name__ == "__main__":
    main()
