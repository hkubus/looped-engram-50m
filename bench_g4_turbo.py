#!/usr/bin/env python3
"""G4 Blackwell (RTX PRO 6000, sm_120, 96 GiB) ablation benchmark for looped_engram_50m.

Profiles every optimization individually and prints a full ablation table:
  1. CUDA numerical parity gate (custom D=64 Triton Linear-CE + batched MuonAdamW)
  2. Standalone Linear-CE microbenchmark (N=65536, D=64, V=248320, bf16)
  3. Standalone MuonAdamW optimizer step microbenchmark
  4. End-to-end looped_engram_50m training ablation (tok/s, MFU, peak VRAM, fwd/bwd/opt ms)

Usage on Colab G4:
    python3 bench_g4_turbo.py
    python3 bench_g4_turbo.py --deep-supervision stochastic --steps 12 --warmup 4 --json-out bench_g4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import get_preset_config
from fp8_utils import apply_fp8_training
from losses import chunked_linear_cross_entropy, has_cut_cross_entropy
from model import build_model, count_parameters
from optim import MuonAdamW, build_optimizer
from triton_ce import has_triton_ce, triton_linear_cross_entropy


@dataclass
class AblationRow:
    name: str
    status: str
    batch_size: int
    seq_len: int
    ce_backend: str
    ckpt_mode: str
    compile_mode: str
    fp8: bool
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    opt_ms: float = 0.0
    total_ms: float = 0.0
    tok_s: float = 0.0
    mfu_fp32acc_pct: float = 0.0
    mfu_bf16acc_pct: float = 0.0
    peak_vram_gib: float = 0.0
    note: str = ""


def _estimate_looped_flops_per_token(cfg, deep_supervision: str) -> float:
    """Estimate fwd+bwd FLOPs/token (6*N_active + attention + CE) for MFU reporting."""
    # Transformer layers traversed per forward:
    # 2 prelude + 6*R core + 2 coda (plus 0.25*2 extra coda in stochastic, 3*2 in full)
    n_coda_runs = 1.0 if deep_supervision == "final_only" else (1.25 if deep_supervision == "stochastic" else float(cfg.default_num_loops))
    eff_layers = cfg.n_prelude_layers + cfg.n_core_layers * cfg.default_num_loops + cfg.n_coda_layers * n_coda_runs

    # Per-layer linear params: q (d*d) + k (d*d_kv) + v (d*d_kv) + o (d*d) + 3*d*d_ff
    d = cfg.dim
    d_kv = cfg.n_kv_heads * cfg.head_dim
    layer_linear_params = 2 * d * d + 2 * d * d_kv + 3 * d * cfg.d_ff
    # PreludeGate (R times): 2*d*d; EngramGate (1 + R times): 2*engram_dim*d
    gate_params_eff = cfg.default_num_loops * (2 * d * d) + (1 + cfg.default_num_loops) * (2 * cfg.engram_dim * d)
    # Emb projections + vocab head (V * d_emb per CE exit)
    head_params_eff = cfg.d_emb * d + n_coda_runs * (d * cfg.d_emb + cfg.vocab_size * cfg.d_emb)

    active_params = eff_layers * layer_linear_params + gate_params_eff + head_params_eff
    # 6 FLOPs/param/token (2 fwd + 4 bwd) + causal attention 6 * eff_layers * 2 * d * T / 2
    attn_flops = 6.0 * eff_layers * d * cfg.max_seq_len
    return 6.0 * active_params + attn_flops


def verify_cuda_parity(device: torch.device) -> dict[str, Any]:
    """Verify exact forward + backward gradient parity on CUDA before running benchmarks."""
    print("\n=== 1. CUDA Numerical Parity Gate ===", flush=True)
    torch.manual_seed(42)
    report: dict[str, Any] = {}

    # A. Custom Triton Linear-CE vs F.cross_entropy (fp32 and bf16)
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
            f"  triton_ce [{label:10s}] loss_diff={loss_diff:.2e} "
            f"dx_max={dx_diff:.2e} dw_max={dw_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            raise AssertionError(f"CUDA Triton CE parity failed for {label}: {report[f'triton_ce_{label}']}")

    # All-ignored edge case on CUDA
    x_ign = torch.randn(256, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ign = torch.randn(4096, 64, device=device, dtype=torch.float32, requires_grad=True)
    t_ign = torch.full((256,), -100, device=device, dtype=torch.long)
    l_ign = triton_linear_cross_entropy(x_ign, w_ign, t_ign)
    l_ign.backward()
    assert float(l_ign.item()) == 0.0
    assert float(x_ign.grad.abs().max().item()) == 0.0
    assert float(w_ign.grad.abs().max().item()) == 0.0
    print("  triton_ce [all_ignored] loss=0.0 dx=0.0 dw=0.0 -> PASS", flush=True)

    # B. Batched Muon + fused CUDA AdamW vs unbatched Muon + foreach AdamW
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
    """Standalone Linear-CE microbenchmark at full Qwen vocab (248,320) and d_emb=64."""
    print(f"\n=== 2. Standalone Linear-CE Microbenchmark (N={N:,}, D={D}, V={V:,}, bf16) ===", flush=True)
    x = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, V, (N,), device=device)

    backends: list[tuple[str, int]] = [("triton", 16384)]
    if has_cut_cross_entropy():
        backends.append(("cce", 16384))
        backends.append(("cce_torch_compile", 16384))
    backends.append(("chunked", 4096))

    rows = []
    for name, cs in backends:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            # Warmup (includes Triton autotune / compile)
            for _ in range(3):
                x.grad = None
                w.grad = None
                loss = chunked_linear_cross_entropy(x, w, t, chunk_size=cs, backend=name)
                loss.backward()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(iters):
                x.grad = None
                w.grad = None
                loss = chunked_linear_cross_entropy(x, w, t, chunk_size=cs, backend=name)
                loss.backward()
            ev_e.record()
            torch.cuda.synchronize(device)

            ms = ev_s.elapsed_time(ev_e) / iters
            tok_s = N / (ms * 1e-3)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
            row = {"backend": name, "chunk_size": cs, "ms": round(ms, 2), "tok_s": round(tok_s, 1), "peak_mib": round(peak_mib, 1)}
            rows.append(row)
            print(f"  {name:18s} | {ms:7.2f} ms | {tok_s/1e3:7.1f}k tok/s | {peak_mib:8.1f} MiB peak", flush=True)
        except Exception as err:
            rows.append({"backend": name, "error": str(err)})
            print(f"  {name:18s} | ERROR: {err}", flush=True)

    del x, w, t
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_optimizer_micro(device: torch.device, iters: int = 10) -> dict[str, float]:
    """Compare unbatched Muon + non-fused AdamW vs batched Muon + fused CUDA AdamW."""
    print("\n=== 3. Standalone MuonAdamW Optimizer Step Microbenchmark ===", flush=True)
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
    use_fp8: bool,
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

    row = AblationRow(
        name=name,
        status="ok",
        batch_size=batch_size,
        seq_len=seq_len,
        ce_backend=ce_backend,
        ckpt_mode=ckpt_mode,
        compile_mode=compile_mode,
        fp8=use_fp8,
    )

    try:
        cfg = get_preset_config(
            "looped_engram_50m",
            ce_chunk_size=ce_chunk_size,
            ce_backend=ce_backend,
        )
        model = build_model(cfg, load_canon_from_tokenizer=False)
        model.set_grad_checkpointing(ckpt_mode)
        model.to(device)
        if use_fp8:
            apply_fp8_training(model, recipe="tensorwise")

        opt = build_optimizer(
            model,
            optimizer_name="muon",
            lr=6e-4,
            muon_lr=2e-3,
            use_fused_adamw=batched_opt,
        )
        assert isinstance(opt, MuonAdamW)
        opt.batched_ns = batched_opt

        if compile_mode != "eager":
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
            model = torch.compile(model, mode=compile_mode)

        model.train()
        x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

        def _aux(step_idx: int) -> int:
            if deep_supervision == "stochastic" and cfg.default_num_loops > 1:
                return ((step_idx // 4) % (cfg.default_num_loops - 1)) if (step_idx % 4 == 0) else -1
            return -1

        # Warmup (multiple of 4 so stochastic compiles all exits if needed)
        for i in range(warmup):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        fwd_ms_sum = 0.0
        bwd_ms_sum = 0.0
        opt_ms_sum = 0.0
        for i in range(steps):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)

            opt.zero_grad(set_to_none=True)
            e0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, targets=y, deep_supervision=deep_supervision, aux_exit=_aux(i))
            e1.record()
            out.loss.backward()
            e2.record()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            e3.record()
            torch.cuda.synchronize(device)

            fwd_ms_sum += e0.elapsed_time(e1)
            bwd_ms_sum += e1.elapsed_time(e2)
            opt_ms_sum += e2.elapsed_time(e3)

        fwd_ms = fwd_ms_sum / steps
        bwd_ms = bwd_ms_sum / steps
        opt_ms = opt_ms_sum / steps
        total_ms = fwd_ms + bwd_ms + opt_ms
        tok_s = (batch_size * seq_len) / (total_ms * 1e-3)
        flops_per_tok = _estimate_looped_flops_per_token(cfg, deep_supervision)
        achieved_tflops = (tok_s * flops_per_tok) / 1e12

        row.fwd_ms = round(fwd_ms, 2)
        row.bwd_ms = round(bwd_ms, 2)
        row.opt_ms = round(opt_ms, 2)
        row.total_ms = round(total_ms, 2)
        row.tok_s = round(tok_s, 1)
        row.mfu_fp32acc_pct = round(100.0 * achieved_tflops / gpu_tflops_fp32acc, 1)
        row.mfu_bf16acc_pct = round(100.0 * achieved_tflops / gpu_tflops_bf16acc, 1)
        row.peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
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
        f"torch={torch.__version__} triton={has_triton_ce()} cce={has_cut_cross_entropy()}",
        flush=True,
    )

    parity = verify_cuda_parity(device)
    ce_micro = [] if args.skip_micro else bench_ce_micro(device)
    opt_micro = {} if args.skip_micro else bench_optimizer_micro(device)

    print(f"\n=== 4. End-to-End looped_engram_50m Ablation (T={args.seq_len}, ds={args.deep_supervision}) ===", flush=True)
    cce_fallback = "cce_torch_compile" if has_cut_cross_entropy() else "chunked"

    configs = [
        ("0_eager_bs16_cce",       16, cce_fallback, 16384, "none", "eager",                    False, False),
        ("1_compile_bs16_cce",     16, cce_fallback, 16384, "none", "default",                  False, False),
        ("2_triton_ce_bs16",       16, "triton",     16384, "none", "default",                  False, False),
        ("3_batched_muon_bs16",    16, "triton",     16384, "none", "default",                  False, True),
        ("4_bs32_no_ckpt",         32, "triton",     16384, "none", "default",                  False, True),
        ("5_mlp_ckpt_bs32",        32, "triton",     16384, "mlp",  "default",                  False, True),
        ("6_mlp_ckpt_bs64",        64, "triton",     16384, "mlp",  "default",                  False, True),
        ("7_max_autotune_bs32",    32, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", False, True),
        ("8_fp8_tensorwise_bs32",  32, "triton",     16384, "mlp",  "max-autotune-no-cudagraphs", True,  True),
    ]

    ablation_rows: list[AblationRow] = []
    header = (
        f"{'config':24s} | {'st':3s} | {'bs':2s} | {'fwd':6s} | {'bwd':6s} | {'opt':5s} | "
        f"{'tot':6s} | {'tok/s':8s} | {'MFU32':5s} | {'VRAM':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname, bs, ce_b, cs, ckpt, cmode, use_fp8, batched_opt in configs:
        r = _run_e2e_config(
            name=cname,
            device=device,
            batch_size=bs,
            seq_len=args.seq_len,
            ce_backend=ce_b,
            ce_chunk_size=cs,
            ckpt_mode=ckpt,
            compile_mode=cmode,
            use_fp8=use_fp8,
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
                f"{r.name:24s} | {r.status:3s} | {r.batch_size:2d} | {r.fwd_ms:6.1f} | {r.bwd_ms:6.1f} | "
                f"{r.opt_ms:5.1f} | {r.total_ms:6.1f} | {r.tok_s/1e3:6.1f}k | {r.mfu_fp32acc_pct:4.1f}% | {r.peak_vram_gib:5.2f}G",
                flush=True,
            )
        else:
            print(f"{r.name:24s} | {r.status:3s} | {r.batch_size:2d} | {r.note}", flush=True)

    if args.json_out:
        payload = {
            "gpu": props.name,
            "parity": parity,
            "ce_micro": ce_micro,
            "opt_micro": opt_micro,
            "ablation": [asdict(r) for r in ablation_rows],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[g4-bench] saved JSON report to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
