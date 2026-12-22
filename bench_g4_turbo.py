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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from config import get_preset_config
from fp8_utils import apply_fp8_training, audit_fp8_layers
from fused_ops import (
    fused_add_rms_norm,
    fused_qkv_qk_norm_rope,
    fused_swiglu,
    has_triton_fused_ops,
)
from losses import chunked_linear_cross_entropy, has_cut_cross_entropy
from model import GQAAttention, RotaryEmbedding, SwiGLU, apply_rope, build_model
from optim import MuonAdamW, build_optimizer
from train import StaticStepCUDAGraphRunner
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
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    opt_ms: float = 0.0
    total_ms: float = 0.0
    tok_s: float = 0.0
    mfu_fp32acc_pct: float = 0.0
    mfu_bf16acc_pct: float = 0.0
    peak_vram_gib: float = 0.0
    peak_vram_reserved_gib: float = 0.0
    note: str = ""


def _estimate_looped_flops_per_token(
    cfg, seq_len: int, deep_supervision: str, ckpt_mode: str = "none"
) -> float:
    """Estimate fwd+bwd (+ activation recompute) FLOPs/token for accurate MFU reporting."""
    n_coda_runs = (
        1.0
        if deep_supervision == "final_only"
        else (1.25 if deep_supervision == "stochastic" else float(cfg.default_num_loops))
    )
    eff_layers = (
        cfg.n_prelude_layers
        + cfg.n_core_layers * cfg.default_num_loops
        + cfg.n_coda_layers * n_coda_runs
    )

    d = cfg.dim
    d_kv = cfg.n_kv_heads * cfg.head_dim
    attn_linear_params = 2 * d * d + 2 * d * d_kv
    ffn_linear_params = 3 * d * cfg.d_ff
    layer_linear_params = attn_linear_params + ffn_linear_params
    gate_params_eff = cfg.default_num_loops * (2 * d * d) + (1 + cfg.default_num_loops) * (
        2 * cfg.engram_dim * d
    )
    head_params_eff = cfg.d_emb * d + n_coda_runs * (d * cfg.d_emb + cfg.vocab_size * cfg.d_emb)

    active_params = eff_layers * layer_linear_params + gate_params_eff + head_params_eff
    attn_flops = 6.0 * eff_layers * d * seq_len
    base_flops = 6.0 * active_params + attn_flops

    # Add forward recomputation FLOPs (2 * params + 2 * attn) for checkpointed layers.
    if ckpt_mode == "full":
        recompute = 2.0 * eff_layers * layer_linear_params + 2.0 * eff_layers * d * seq_len
    elif ckpt_mode == "every2":
        recompute = 1.0 * eff_layers * layer_linear_params + 1.0 * eff_layers * d * seq_len
    elif ckpt_mode == "mlp":
        recompute = 2.0 * eff_layers * ffn_linear_params
    else:
        recompute = 0.0
    return base_flops + recompute


def _flush_l2(device: torch.device, mib: int = 160) -> None:
    """Evict Blackwell's 128 MiB L2 cache between independent microbenchmark runs."""
    buf = torch.empty((mib * 1024 * 1024 // 4,), dtype=torch.float32, device=device)
    buf.zero_()
    del buf
    torch.cuda.synchronize(device)


def verify_cuda_parity(device: torch.device) -> dict[str, Any]:
    """Verify exact forward + backward gradient parity on CUDA before running benchmarks."""
    print("\n=== 1. CUDA Numerical Parity Gate ===", flush=True)
    torch.manual_seed(42)
    report: dict[str, Any] = {}

    # A. Single-exit Triton Linear-CE vs F.cross_entropy (fp32 and bf16)
    N, D, V = 2048, 64, 16384
    t = torch.randint(0, V, (N,), device=device)
    t[:64] = -100

    for label, x_dtype, w_dtype, loss_tol, grad_tol in [
        ("fp32", torch.float32, torch.float32, 1e-4, 1e-4),
        ("bf16_mixed", torch.bfloat16, torch.float32, 5e-2, 1e-1),
    ]:
        x_ref = torch.randn(N, D, device=device, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
        l_ref = F.cross_entropy(F.linear(x_ref, w_ref), t, ignore_index=-100)
        (l_ref * 0.3).backward()

        x_tri = x_ref.detach().to(x_dtype).clone().requires_grad_(True)
        w_tri = w_ref.detach().to(w_dtype).clone().requires_grad_(True)
        l_tri = triton_linear_cross_entropy(x_tri, w_tri, t, ignore_index=-100)
        (l_tri * 0.3).backward()

        loss_diff = float((l_tri.float() - l_ref.float()).abs().item())
        dx_diff = float((x_tri.grad.float() - x_ref.grad.float()).abs().max().item())
        dw_diff = float((w_tri.grad.float() - w_ref.grad.float()).abs().max().item())
        ok = (loss_diff <= loss_tol) and (dx_diff <= grad_tol) and (dw_diff <= grad_tol)
        report[f"triton_ce_{label}"] = {
            "loss_diff": loss_diff,
            "dx_max_diff": dx_diff,
            "dw_max_diff": dw_diff,
            "pass": ok,
        }
        print(
            f"  triton_ce      [{label:10s}] loss_diff={loss_diff:.2e} "
            f"dx_max={dx_diff:.2e} dw_max={dw_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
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
        l1_r = F.cross_entropy(F.linear(x1_r, w_r), t, ignore_index=-100)
        l2_r = F.cross_entropy(F.linear(x2_r, w_r), t, ignore_index=-100)
        (0.3 * l1_r + 1.0 * l2_r).backward()

        x1_d = x1_r.detach().to(x_dtype).clone().requires_grad_(True)
        x2_d = x2_r.detach().to(x_dtype).clone().requires_grad_(True)
        w_d = w_r.detach().to(w_dtype).clone().requires_grad_(True)
        l1_d, l2_d = triton_dual_linear_cross_entropy(x1_d, x2_d, w_d, t, ignore_index=-100)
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
        ok = (l_diff <= loss_tol) and (dx_diff <= grad_tol) and (dw_diff <= grad_tol)
        report[f"triton_dual_ce_{label}"] = {
            "loss_diff": l_diff,
            "dx_max_diff": dx_diff,
            "dw_max_diff": dw_diff,
            "pass": ok,
        }
        print(
            f"  triton_dual_ce [{label:10s}] loss_diff={l_diff:.2e} "
            f"dx_max={dx_diff:.2e} dw_max={dw_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            raise AssertionError(
                f"CUDA Dual Triton CE parity failed for {label}: {report[f'triton_dual_ce_{label}']}"
            )

    # C. Fused Triton QKV+QK-Norm+RoPE and Fused SwiGLU parity (fp32 + bf16)
    cfg_t = get_preset_config("looped_engram_50m")
    rope = RotaryEmbedding(cfg_t.head_dim, 256, cfg_t.rope_theta).to(device)
    B_t, T_t = 4, 128
    for label, dt, tol in [("fp32", torch.float32, 1e-4), ("bf16", torch.bfloat16, 2e-2)]:
        qkv_dim = (cfg_t.n_heads + 2 * cfg_t.n_kv_heads) * cfg_t.head_dim
        qkv_a = torch.randn(B_t, T_t, qkv_dim, device=device, dtype=dt, requires_grad=True)
        qw_a = torch.randn(cfg_t.head_dim, device=device, dtype=torch.float32, requires_grad=True)
        kw_a = torch.randn(cfg_t.head_dim, device=device, dtype=torch.float32, requires_grad=True)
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
        q_b = apply_rope(
            F.rms_norm(qr.view(B_t, T_t, cfg_t.n_heads, cfg_t.head_dim), (cfg_t.head_dim,), qw_b, cfg_t.norm_eps),
            cos.float(),
            sin.float(),
        )
        k_b = apply_rope(
            F.rms_norm(kr.view(B_t, T_t, cfg_t.n_kv_heads, cfg_t.head_dim), (cfg_t.head_dim,), kw_b, cfg_t.norm_eps),
            cos.float(),
            sin.float(),
        )
        v_b = vr.view(B_t, T_t, cfg_t.n_kv_heads, cfg_t.head_dim)
        (q_b * gq.float()).sum().add((k_b * gk.float()).sum()).add((v_b * gv.float()).sum()).backward()

        fwd_diff = max(
            float((q_a.float() - q_b).abs().max().item()),
            float((k_a.float() - k_b).abs().max().item()),
            float((v_a.float() - v_b).abs().max().item()),
        )
        dqkv_diff = float((qkv_a.grad.float() - qkv_b.grad).abs().max().item())
        dw_diff = max(
            float((qw_a.grad - qw_b.grad).abs().max().item()),
            float((kw_a.grad - kw_b.grad).abs().max().item()),
        )
        ok_qk = (fwd_diff <= tol) and (dqkv_diff <= tol * 2) and (dw_diff <= tol * 10)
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
        sw_fwd = float((y_a.float() - y_b).abs().max().item())
        sw_bwd = float((gu_a.grad.float() - gu_b.grad).abs().max().item())
        ok_sw = (sw_fwd <= tol) and (sw_bwd <= tol * 2)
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

        ar_fwd = max(
            float((y_ar.float() - y_ref_ar).abs().max().item()),
            float((h_ar.float() - h_ref_ar).abs().max().item()),
        )
        ar_dx = max(
            float((x_ar.grad.float() - x_ref_ar.grad).abs().max().item()),
            float((r_ar.grad.float() - r_ref_ar.grad).abs().max().item()),
        )
        ar_dw = float((w_ar.grad - w_ref_ar.grad).abs().max().item())
        ok_ar = (ar_fwd <= tol) and (ar_dx <= tol * 2) and (ar_dw <= tol * 20)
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
    m_fast = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **ov).to(device)
    m_ref = build_model("looped_engram_50m", load_canon_from_tokenizer=False, engram_dropout=0.0, **ov).to(device)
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
    return report


def bench_ce_micro(device: torch.device, N: int = 65536, D: int = 64, V: int = 248320, iters: int = 10) -> list[dict[str, Any]]:
    """Standalone Linear-CE microbenchmark including single-exit vs dual-exit single-pass Triton CE."""
    print(f"\n=== 2. Standalone Linear-CE Microbenchmark (N={N:,}, D={D}, V={V:,}, bf16) ===", flush=True)
    x1 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), device=device)

    rows = []
    # Single-exit backends
    backends: list[tuple[str, int]] = [("triton", 16384)]
    if has_cut_cross_entropy():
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
                loss = chunked_linear_cross_entropy(x1, w, t, chunk_size=cs, backend=name)
                loss.backward()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(iters):
                x1.grad = None
                w.grad = None
                loss = chunked_linear_cross_entropy(x1, w, t, chunk_size=cs, backend=name)
                loss.backward()
            ev_e.record()
            torch.cuda.synchronize(device)

            ms = ev_s.elapsed_time(ev_e) / iters
            tok_s = N / (ms * 1e-3)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
            row = {"backend": name, "chunk_size": cs, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)}
            rows.append(row)
            print(f"  {name:22s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)
        except Exception as err:
            rows.append({"backend": name, "error": str(err)})
            print(f"  {name:22s} | ERROR: {err}", flush=True)

    # Dual-exit comparison: 2x single triton vs 1x single-pass dual triton
    for dual_label, use_dual in [("2x_triton_single", False), ("1x_triton_dual_pass", True)]:
        gc.collect()
        torch.cuda.empty_cache()
        _flush_l2(device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3):
            x1.grad = x2.grad = w.grad = None
            if use_dual:
                l1, l2 = triton_dual_linear_cross_entropy(x1, x2, w, t)
            else:
                l1 = triton_linear_cross_entropy(x1, w, t)
                l2 = triton_linear_cross_entropy(x2, w, t)
            (0.3 * l1 + l2).backward()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            x1.grad = x2.grad = w.grad = None
            if use_dual:
                l1, l2 = triton_dual_linear_cross_entropy(x1, x2, w, t)
            else:
                l1 = triton_linear_cross_entropy(x1, w, t)
                l2 = triton_linear_cross_entropy(x2, w, t)
            (0.3 * l1 + l2).backward()
        ev_e.record()
        torch.cuda.synchronize(device)

        ms = ev_s.elapsed_time(ev_e) / iters
        tok_s = N / (ms * 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        rows.append({"backend": dual_label, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)})
        print(f"  {dual_label:22s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)

    del x1, x2, w, t
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_fused_ops_micro(device: torch.device, B: int = 32, T: int = 2048, iters: int = 20) -> dict[str, float]:
    """Microbenchmark fused Triton Add+RMSNorm, QK-Norm+RoPE & SwiGLU vs unfused PyTorch ops (28 layers)."""
    print(f"\n=== 3. Fused Add+RMSNorm, QK-Norm+RoPE & SwiGLU Microbenchmark (B={B}, T={T}, x28 layers) ===", flush=True)
    cfg = get_preset_config("looped_engram_50m")
    rope = RotaryEmbedding(cfg.head_dim, T, cfg.rope_theta).to(device)
    cos, sin = rope(T, torch.bfloat16)

    qkv = torch.randn(B, T, (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(cfg.head_dim, device=device, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(cfg.head_dim, device=device, dtype=torch.float32, requires_grad=True)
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
                with torch.amp.autocast("cuda", enabled=False):
                    qn = F.rms_norm(qr.view(B, T, cfg.n_heads, cfg.head_dim), (cfg.head_dim,), qw.to(torch.bfloat16), cfg.norm_eps)
                    kn = F.rms_norm(kr.view(B, T, cfg.n_kv_heads, cfg.head_dim), (cfg.head_dim,), kw.to(torch.bfloat16), cfg.norm_eps)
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
        results[label] = round(ms_layer * 28.0, 2)
        print(f"  {label:22s} | {ms_layer:6.3f} ms/layer | {ms_layer*28:6.2f} ms / 28 layers", flush=True)

    del qkv, qw, kw, gu, x_res, r_res, rw, rope
    gc.collect()
    torch.cuda.empty_cache()
    return results


def bench_optimizer_micro(device: torch.device, iters: int = 10) -> dict[str, float]:
    """Compare unbatched Muon + non-fused AdamW vs batched Muon + fused CUDA AdamW."""
    print("\n=== 4. Standalone MuonAdamW Optimizer Step Microbenchmark ===", flush=True)
    results: dict[str, float] = {}
    for label, batched_ns, fused_adamw in [
        ("legacy_unbatched", False, False),
        ("turbo_batched_fused", True, True),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        m = build_model("looped_engram_50m", load_canon_from_tokenizer=False).to(device)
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
) -> AblationRow:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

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
    )

    try:
        cfg = get_preset_config(
            "looped_engram_50m",
            ce_chunk_size=ce_chunk_size,
            ce_backend=ce_backend,
            use_fused_ops=use_fused_ops,
        )
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.set_grad_checkpointing(ckpt_mode)
        model.set_fused_ops(use_fused_ops)
        model.to(device)
        if use_fp8:
            apply_fp8_training(model, recipe=fp8_recipe)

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
        if eff_compile != "eager":
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
            model = torch.compile(model, mode=eff_compile)

        model.train()
        autocast_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
        cg_runner = (
            StaticStepCUDAGraphRunner(
                model=model,
                is_looped=True,
                deep_supervision=deep_supervision,
                device=device,
                autocast_ctx=autocast_ctx,
                warmup_iters=2,
            )
            if use_cudagraphs
            else None
        )

        x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

        def _aux(step_idx: int) -> int:
            if deep_supervision == "stochastic" and cfg.default_num_loops > 1:
                return ((step_idx // 4) % (cfg.default_num_loops - 1)) if (step_idx % 4 == 0) else -1
            return -1

        # Warmup: ensure all stochastic exits (aux=-1, 0, 1, 2) warm up, compile, & capture before timing
        need_stochastic_warmup = deep_supervision == "stochastic" and (use_cudagraphs or eff_compile != "eager")
        eff_warmup = max(warmup, 36 if need_stochastic_warmup else warmup)
        for i in range(eff_warmup):
            if cg_runner is not None:
                cg_runner.ensure_static_grads()
                opt.zero_grad(set_to_none=False)
                cg_runner.run_micro_step(x, y, aux_exit=_aux(i), loss_scale_val=1.0)
            else:
                opt.zero_grad(set_to_none=True)
                if use_inductor_cg:
                    torch.compiler.cudagraph_mark_step_begin()
                with autocast_ctx():
                    out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i))
                out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        step_events: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
        for i in range(steps):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)

            if cg_runner is not None:
                opt.zero_grad(set_to_none=False)
                e0.record()
                cg_runner.run_micro_step(x, y, aux_exit=_aux(i), loss_scale_val=1.0)
                e1.record()
                e2.record()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                e3.record()
            else:
                opt.zero_grad(set_to_none=True)
                if use_inductor_cg:
                    torch.compiler.cudagraph_mark_step_begin()
                e0.record()
                with autocast_ctx():
                    out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i))
                e1.record()
                out.loss.backward()
                e2.record()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                e3.record()
            step_events.append((e0, e1, e2, e3))
        torch.cuda.synchronize(device)

        fwd_ms_sum = sum(e0.elapsed_time(e1) for e0, e1, _, _ in step_events)
        bwd_ms_sum = sum(e1.elapsed_time(e2) for _, e1, e2, _ in step_events)
        opt_ms_sum = sum(e2.elapsed_time(e3) for _, _, e2, e3 in step_events)

        fwd_ms = fwd_ms_sum / steps
        bwd_ms = bwd_ms_sum / steps
        opt_ms = opt_ms_sum / steps
        total_ms = fwd_ms + bwd_ms + opt_ms
        tok_s = (batch_size * seq_len) / (total_ms * 1e-3)
        flops_per_tok = _estimate_looped_flops_per_token(cfg, seq_len, deep_supervision, ckpt_mode=ckpt_mode)
        achieved_tflops = (tok_s * flops_per_tok) / 1e12

        row.fwd_ms = round(fwd_ms, 2)
        row.bwd_ms = round(bwd_ms, 2)
        row.opt_ms = round(opt_ms, 2)
        row.total_ms = round(total_ms, 2)
        row.tok_s = round(tok_s, 1)
        row.mfu_fp32acc_pct = round(100.0 * achieved_tflops / gpu_tflops_fp32acc, 1)
        row.mfu_bf16acc_pct = round(100.0 * achieved_tflops / gpu_tflops_bf16acc, 1)
        row.peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        row.peak_vram_reserved_gib = round(torch.cuda.max_memory_reserved(device) / (1024**3), 2)
        if cg_runner is not None:
            row.note = "fwd=fwd+bwd(graph)"
            cg_runner.clear()
    except torch.cuda.OutOfMemoryError as err:
        row.status = "OOM"
        row.peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        row.note = str(err).splitlines()[0][:80]
    except Exception as err:
        row.status = "ERR"
        row.note = str(err).splitlines()[0][:80]
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    return row


def main() -> None:
    p = argparse.ArgumentParser(description="G4 Blackwell throughput ablation for looped_engram_50m")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--deep-supervision", type=str, default="stochastic", choices=["final_only", "stochastic", "full"])
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--gpu-tflops-fp32acc", type=float, default=503.0, help="Blackwell BF16 w/ FP32-acc peak TFLOPS")
    p.add_argument("--gpu-tflops-bf16acc", type=float, default=1006.0, help="Blackwell BF16 w/ BF16-acc peak TFLOPS")
    p.add_argument("--skip-micro", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run bench_g4_turbo.py (run on Colab G4).")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    props = torch.cuda.get_device_properties(device)
    print(
        f"[g4-bench] GPU={props.name} sm={props.major}{props.minor} "
        f"vram={props.total_memory / 1024**3:.1f} GiB | "
        f"torch={torch.__version__} triton={has_triton_ce()} fused_ops={has_triton_fused_ops()} "
        f"cce={has_cut_cross_entropy()}",
        flush=True,
    )

    # Print FP8 layer alignment audit for looped_engram_50m
    fp8_audit = audit_fp8_layers(build_model("looped_engram_50m", load_canon_from_tokenizer=False))
    print(
        f"[fp8-audit] eligible={fp8_audit['converted']} skipped={fp8_audit['skipped']} "
        f"aligned16={fp8_audit['aligned_16']} aligned32={fp8_audit['aligned_32']}",
        flush=True,
    )

    parity = verify_cuda_parity(device)
    ce_micro = [] if args.skip_micro else bench_ce_micro(device)
    fused_micro = {} if args.skip_micro else bench_fused_ops_micro(device)
    opt_micro = {} if args.skip_micro else bench_optimizer_micro(device)

    print(f"\n=== 5. End-to-End looped_engram_50m Ablation (T={args.seq_len}, ds={args.deep_supervision}) ===", flush=True)
    cce_fallback = "cce_torch_compile" if has_cut_cross_entropy() else "chunked"

    # (name, bs, seq_len, ce_backend, cs, ckpt, compile_mode, fused_ops, cudagraphs, fp8_recipe, batched_opt)
    configs = [
        ("0_eager_bs16_cce",         16, args.seq_len, cce_fallback, 16384, "none", "eager",                      False, False, "",           False),
        ("1_triton_ce_bs16",         16, args.seq_len, "triton",     16384, "none", "default",                    False, False, "",           True),
        ("2_bs64_nockpt_inductor",   64, args.seq_len, "triton",     16384, "none", "default",                    False, False, "",           True),
        ("3_bs64_nockpt_ultra_ops",  64, args.seq_len, "triton",     16384, "none", "default",                    True,  False, "",           True),
        ("4_bs64_nockpt_cg_bf16",    64, args.seq_len, "triton",     16384, "none", "default",                    True,  True,  "",           True),
        ("4b_bs64_inductor_cg_bf16", 64, args.seq_len, "triton",     16384, "none", "default",                    False, True,  "",           True),
        ("5_bs64_nockpt_maxauto",    64, args.seq_len, "triton",     16384, "none", "max-autotune-no-cudagraphs", True,  False, "",           True),
        ("6_bs32_mlp_ultra_ops",     32, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  False, "",           True),
        ("7_bs32_mlp_cg_bf16",       32, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  True,  "",           True),
        ("8_bs64_nockpt_fp8_tw",     64, args.seq_len, "triton",     16384, "none", "default",                    True,  False, "tensorwise", True),
        ("8b_bs64_inductor_fp8_tw",  64, args.seq_len, "triton",     16384, "none", "default",                    False, False, "tensorwise", True),
        ("9_bs64_nockpt_fp8_tw_cg",  64, args.seq_len, "triton",     16384, "none", "default",                    True,  True,  "tensorwise", True),
        ("9b_bs64_inductor_fp8_cg",  64, args.seq_len, "triton",     16384, "none", "default",                    False, True,  "tensorwise", True),
        ("10_bs64_mlp_fp8_rw_cg",    64, args.seq_len, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  True,  "rowwise",    True),
        ("11_seq512_warmup_fp8",    128, 512,          "triton",     16384, "none", "default",                    True,  True,  "tensorwise", True),
    ]

    ablation_rows: list[AblationRow] = []
    header = (
        f"{'config':25s} | {'st':3s} | {'bs':3s} | {'seq':4s} | {'fwd':6s} | {'bwd':6s} | {'opt':5s} | "
        f"{'tot':6s} | {'tok/s':8s} | {'MFU32':5s} | {'VRAM':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname, bs, sl, ce_b, cs, ckpt, cmode, f_ops, use_cg, fp8_rec, batched_opt in configs:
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
            deep_supervision=args.deep_supervision,
            warmup=args.warmup,
            steps=args.steps,
            gpu_tflops_fp32acc=args.gpu_tflops_fp32acc,
            gpu_tflops_bf16acc=args.gpu_tflops_bf16acc,
        )
        ablation_rows.append(r)
        if r.status == "ok":
            print(
                f"{r.name:25s} | {r.status:3s} | {r.batch_size:3d} | {r.seq_len:4d} | {r.fwd_ms:6.1f} | {r.bwd_ms:6.1f} | "
                f"{r.opt_ms:5.1f} | {r.total_ms:6.1f} | {r.tok_s/1e3:6.1f}k | {r.mfu_fp32acc_pct:4.1f}% | {r.peak_vram_gib:5.2f}G",
                flush=True,
            )
        else:
            print(f"{r.name:25s} | {r.status:3s} | {r.batch_size:3d} | {r.seq_len:4d} | {r.note}", flush=True)

    if args.json_out:
        payload = {
            "gpu": props.name,
            "fp8_audit": {k: v for k, v in fp8_audit.items() if k not in ("selected_layers", "skipped_layers")},
            "parity": parity,
            "ce_micro": ce_micro,
            "fused_ops_micro": fused_micro,
            "opt_micro": opt_micro,
            "ablation": [asdict(r) for r in ablation_rows],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[g4-bench] saved JSON report to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
