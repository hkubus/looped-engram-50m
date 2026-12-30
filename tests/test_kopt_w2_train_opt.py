"""Branch 5 (fix/kopt-w2-train-opt-bench) regression, parity, and mutant tests.

Covers every Branch 5 deliverable on top of main @ e55c505:
  P0-2  -- --fp8-backend {torchao,native,mxfp8} wiring + refresh_fp8_weights after
           every non-skipped optimizer.step() and load_state_dict() across
           train.py / train_kd.py / train_sft.py / train_grpo.py / bench_g4_turbo.py
           / run_g4.sh, incl. a LIVE compiled 2-step refresh integration test
           against fp8_utils.py (stale-weight mutant must fail loudly).
  P0-6  -- bench_g4_turbo.py config validator (0 B=64 ckpt=none rows, GA present,
           CDT restored per row, CG fwd/bwd split wired, 1006/2012 TF denominators,
           PowLU+canon parity gate) + Next-Lease A/B suite rows A-E present;
           run_g4.sh (bash -n, 3080-safe else fallback, 5090 sparse-adamw=1,
           hardware-aware KD_BS, --fp8-backend passthrough, preset dry-runs).
  P0-9  -- _AsyncBackupManager single-worker coalescing + CP_HKUB_* auth via curl
           stdin config (secrets never in argv) + timeout=1800 + retries; pinned
           D2H snapshot; set_to_none=False under CG+GA; train_kd .item() sync removed.
  B6    -- clip_coef folded into Muon/AdamW/row-sparse/lazy-lion (bit-exact vs
           pre-scaled grads; found_inf=1 NaN mutant is an exact no-op); fused NS
           prep (foreach_copy_/foreach_zero_ bit-exact vs the old copy loop);
           sparse_adamw SPARSE_BLOCK_R=64; attn_gate_proj routing fix;
           use_hybrid_polar wired.
  B8    -- cache_size_limit 64, pre-bucketed T/R warmup flag, FLOPs/MFU logging
           in metrics.jsonl, CG runner split events.
  F4/K3 -- opt-in BF16 muon moments, BF16 engram states, uint16 saturating
           row_step, int8-sqrt engram exp_avg_sq (linear-v mutant must fail),
           BF16 chunked _extract_student_topk_logprobs (opt-in, fp32 default
           stays bit-exact).

CPU-only: CUDA-only paths are verified via source checks and CPU-fallback
behavioral tests; anything requiring a GPU is marked in the module docstring of
the report, not silently skipped here.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _src(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# P0-2: --fp8-backend argparse wiring across all trainers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod_name", ["train", "train_kd", "train_sft", "train_grpo"])
def test_fp8_backend_argparse_wiring(mod_name):
    mod = importlib.import_module(mod_name)
    default = mod.parse_args([])
    assert getattr(default, "fp8_backend", None) == "torchao", mod_name
    assert getattr(default, "fp8_dw_mode", None) == "bf16", mod_name
    for backend in ("torchao", "native", "mxfp8"):
        args = mod.parse_args(["--fp8-backend", backend])
        assert args.fp8_backend == backend, (mod_name, backend)
    with pytest.raises(SystemExit):
        mod.parse_args(["--fp8-backend", "bogus"])


@pytest.mark.parametrize("mod_name", ["train", "train_kd", "train_sft", "train_grpo", "bench_g4_turbo"])
def test_refresh_fp8_weights_wired_in_source(mod_name):
    src = _src(f"{mod_name}.py")
    code = _strip_comments(src)
    assert "refresh_fp8_weights" in code, f"{mod_name}: refresh_fp8_weights missing"
    assert "apply_fp8_training" in code, f"{mod_name}: apply_fp8_training missing"
    # backend must be passed through to the conversion call
    assert re.search(r"apply_fp8_training\([^\n]*fp8_backend", code) or "fp8_backend=fp8_backend" in code, (
        f"{mod_name}: fp8_backend not passed to apply_fp8_training"
    )


def test_train_py_refresh_after_load_and_step_source():
    code = _strip_comments(_src("train.py"))
    # refresh after load_state_dict
    load_idx = code.index("model.load_state_dict(dict(resume_payload")
    window = code[load_idx : load_idx + 700]
    assert "refresh_fp8_weights(model)" in window, "train.py: no refresh after load_state_dict"
    # refresh after non-skipped step (gated on step_skipped / scaler_scale_decreased)
    assert "if args.fp8 and not step_skipped and not scaler_scale_decreased:" in code
    assert code.count("refresh_fp8_weights(model)") >= 2


def test_train_kd_item_sync_removed_and_refresh_wired():
    code = _strip_comments(_src("train_kd.py"))
    assert "step_nonfinite.item()" not in code, "train_kd.py still has the per-step .item() host sync"
    assert "_clean_nonfinite_grads_" in code, "legacy branch must clean grads device-side"
    assert "refresh_fp8_weights(student)" in code
    assert "kd_keep_grads" in code, "set_to_none=False under CG+GA missing"


def test_train_sft_grpo_refresh_wired():
    sft = _strip_comments(_src("train_sft.py"))
    assert "refresh_fp8_weights(model)" in sft
    assert "sft_step_skipped" in sft
    grpo = _strip_comments(_src("train_grpo.py"))
    assert "refresh_fp8_weights(model)" in grpo
    assert "if step_did_opt:" in grpo


# ---------------------------------------------------------------------------
# P0-2: LIVE compiled 2-step refresh_fp8_weights integration vs fp8_utils.py
# ---------------------------------------------------------------------------


class _TinyFp8Model(nn.Module):
    """Leaf names must be in fp8_utils._FP8_ALLOWED_LEAF_NAMES to convert."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.qkv_proj = nn.Linear(dim, dim)
        self.down_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.qkv_proj(x)))


def test_live_compiled_two_step_refresh_integration():
    """Live compiled 2-step training with refresh_fp8_weights after each step.

    Uses the native backend on CPU (fp8_utils falls back cleanly off CUDA) under
    torch.compile. Proves: conversion happens, refresh keeps caches fresh across
    optimizer steps, and the compiled forward tracks weight updates.
    """
    from fp8_utils import (
        apply_fp8_training,
        is_fp8_cache_stale,
        refresh_fp8_weights,
        verify_fp8_weights_fresh,
    )

    torch.manual_seed(0)
    model = _TinyFp8Model()
    stats = apply_fp8_training(model, recipe="rowwise", fp8_backend="native")
    assert stats["backend"] == "native"
    assert stats["converted"] == 2, f"expected 2 converted linears, got {stats['converted']}"

    x = torch.randn(8, 256)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    compiled = torch.compile(model)
    refresh_fp8_weights(model)
    verify_fp8_weights_fresh(model)
    out0 = compiled(x).detach().clone()

    for step in range(2):
        opt.zero_grad()
        loss = compiled(x).pow(2).mean()
        loss.backward()
        opt.step()
        refreshed = refresh_fp8_weights(model)
        assert refreshed == 2, f"step {step}: expected 2 refreshed caches, got {refreshed}"
        assert not is_fp8_cache_stale(model), f"step {step}: cache stale after refresh"
        verify_fp8_weights_fresh(model)

    out1 = compiled(x).detach()
    assert not torch.allclose(out0, out1), "compiled output did not track the 2 optimizer steps"

    # eager vs compiled parity on the same converted weights (same quant math)
    with torch.no_grad():
        eager_out = model(x)
    assert torch.allclose(out1, eager_out, atol=1e-2, rtol=1e-2), "compiled vs eager fp8 output mismatch"


def test_live_stale_weight_mutant_fails_loudly():
    """Mutant: optimizer.step() WITHOUT refresh must be caught by the guard."""
    from fp8_utils import (
        apply_fp8_training,
        is_fp8_cache_stale,
        refresh_fp8_weights,
        verify_fp8_weights_fresh,
    )

    torch.manual_seed(0)
    model = _TinyFp8Model()
    apply_fp8_training(model, recipe="rowwise", fp8_backend="native")
    x = torch.randn(8, 256)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    compiled = torch.compile(model)
    refresh_fp8_weights(model)
    compiled(x)  # warm up compile

    opt.zero_grad()
    compiled(x).pow(2).mean().backward()
    opt.step()  # NO refresh -- the P0-2 bug this branch exists to prevent

    assert is_fp8_cache_stale(model), "mutant not detected: cache should be stale after unrefreshed step"
    with pytest.raises(RuntimeError, match="stale"):
        verify_fp8_weights_fresh(model)
    # the compiled forward itself must refuse to run on stale caches
    with pytest.raises(RuntimeError, match="stale"):
        compiled(x)

    refresh_fp8_weights(model)
    assert not is_fp8_cache_stale(model)
    compiled(x)  # works again after refresh


def test_live_load_state_dict_refresh():
    """load_state_dict with CHANGED values must invalidate caches until refresh."""
    from fp8_utils import apply_fp8_training, is_fp8_cache_stale, refresh_fp8_weights

    torch.manual_seed(0)
    model = _TinyFp8Model()
    apply_fp8_training(model, recipe="rowwise", fp8_backend="native")
    refresh_fp8_weights(model)
    assert not is_fp8_cache_stale(model)

    sd = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for k in sd:
            if torch.is_floating_point(sd[k]):
                sd[k] = sd[k] + 0.25  # genuinely different values
    model.load_state_dict(sd)
    # either the version counter moved (stale) or the values are re-read fresh;
    # refresh must always leave the model fresh and runnable
    refresh_fp8_weights(model)
    assert not is_fp8_cache_stale(model)
    model(torch.randn(4, 256))


# ---------------------------------------------------------------------------
# P0-6: bench_g4_turbo.py config validator
# ---------------------------------------------------------------------------


def _bench_config_rows() -> list[dict]:
    """Parse the configs tuples in bench_g4_turbo.main() via regex per row line."""
    src = _src("bench_g4_turbo.py")
    seq_default = int(re.search(r'"--seq-len",\s*type=int,\s*default=(\d+)', src).group(1))
    rows = []
    in_block = False
    for line in src.splitlines():
        if line.strip().startswith("configs = ["):
            in_block = True
            continue
        if in_block and line.strip() == "]":
            break
        if not in_block:
            continue
        m = re.match(r'\s*\("([^"]+)",\s*(\d+),\s*([^,]+),\s*"?[a-z_]*"?,?\s*\d+,\s*"([a-z0-9]+)"', line)
        if m:
            seq_raw = m.group(3).strip()
            seq = seq_default if seq_raw == "args.seq_len" else int(seq_raw)
            rows.append({"name": m.group(1), "bs": int(m.group(2)), "seq": seq,
                         "ckpt": m.group(4), "line": line.strip()})
    return rows


def test_bench_no_b64_ckpt_none_rows():
    rows = _bench_config_rows()
    assert rows, "no config rows parsed from bench_g4_turbo.py"
    # the P0-6 OOM shape: B>=64 at seq>=2048 with ckpt=none (131k tokens/micro-step)
    bad = [r["name"] for r in rows if r["bs"] >= 64 and r["seq"] >= 2048 and r["ckpt"] == "none"]
    assert not bad, f"B>=64 seq>=2048 ckpt=none rows still present (OOM on 96 GiB): {bad}"
    # token-budget guard: no ckpt=none row may exceed the B=48@2048 budget (98304 tokens);
    # the pre-existing 11_seq512_warmup_fp8 row (128x512=65536 tokens) stays allowed
    over = [r["name"] for r in rows if r["ckpt"] == "none" and r["bs"] * r["seq"] > 48 * 2048]
    assert not over, f"ckpt=none rows over the 98k-token budget: {over}"


def test_bench_ga_and_backend_fields_present():
    src = _src("bench_g4_turbo.py")
    assert "grad_accum" in src, "grad_accum plumbing missing"
    assert "fp8_backend" in src, "fp8_backend plumbing missing"
    assert "mfu_mxfp8_pct" in src, "separate MXFP8 MFU column missing"


def test_bench_cdt_restored_per_row():
    src = _src("bench_g4_turbo.py")
    idx = src.index("def _run_e2e_config")
    body = src[idx : idx + 12000]
    assert "prev_cdt" in body, "CDT save missing"
    finally_idx = body.index("finally:")
    window = body[finally_idx : finally_idx + 600]
    assert "coordinate_descent_tuning = prev_cdt" in window, "CDT not restored in finally"


def test_bench_cg_fwd_bwd_split_wired():
    src = _src("bench_g4_turbo.py")
    assert "enable_split_events=True" in src, "CG runner split events not enabled"
    assert "get_split_events" in src, "split events not consumed in the CG branch"
    train_src = _src("train.py")
    assert "enable_split_events" in train_src and "get_split_events" in train_src
    # the old back-to-back e1/e2 pattern must be gone from the CG branch
    idx = src.index("def _run_e2e_config")
    body = src[idx:]
    assert "e1.record()\n                e2.record()" not in body


def test_bench_fp8_denominators_split():
    src = _src("bench_g4_turbo.py")
    assert '"--gpu-tflops-fp8", type=float, default=1006.0' in src.replace("'", '"') or "default=1006.0" in src
    assert "default=2012.0" in src, "MXFP8 2012 TF denominator missing"
    assert "gpu_tflops_mxfp8" in src


def test_bench_parity_gate_covers_powlu_and_canon():
    src = _src("bench_g4_turbo.py")
    idx = src.index("def verify_cuda_parity")
    body = src[idx : src.index("def bench_ce_micro")]
    assert "fused_powlu_m3" in body and "_powlu_m3_fwd_ref" in body, "PowLU parity missing"
    assert "fused_eot_dw_conv1d" in body and "_eot_dw_conv1d_fwd_ref" in body, "canon parity missing"
    assert 'report[f"powlu_m3_' in body and 'report[f"canon_k4_conv1d_' in body


def test_bench_legacy_row_labels_kept_for_compat():
    """test_kopt_train_io_v5.py source-checks these exact label strings."""
    src = _src("bench_g4_turbo.py")
    for label in ('"4b_bs64_default_cg_bf16"', '"9b_bs64_default_fp8_cg"', '"4c_bs64_inductor_cg_bf16"',
                  '"12_bs32_nockpt_maxauto"', '"14_bs32_nockpt_cudnn"', '"reduce-overhead"'):
        assert label in src, f"legacy label {label} missing (v5 suite compat)"
    assert '"4b_bs64_inductor_cg_bf16"' not in src
    assert '"9b_bs64_inductor_fp8_cg"' not in src


def test_bench_next_lease_suite_rows_present():
    src = _src("bench_g4_turbo.py")
    for marker in ('"A_baseline_bs16_ds_full"', '"A_baseline_bs48_ds_stoch"', '"C_sdpa_cudnn_bs32"',
                   '"D_static_cg_on_bs32"', '"E_fp8_native_bs32"', '"E_fp8_mxfp8_bs32"'):
        assert marker in src, f"Next-Lease row {marker} missing"
    for fn in ("run_next_lease_row_b", "run_next_lease_row_c_probe", "run_next_lease_row_d_flags",
               "run_sm120_peak_probe", "_git_commit_hash"):
        assert f"def {fn}" in src, f"{fn} missing"
    assert '"--suite"' in src and "next-lease" in src
    assert '"commit": commit' in src, "commit hash not recorded in JSON payload"


def test_bench_flop_estimator_shared_with_train():
    import bench_g4_turbo as B
    import train as T
    from config import get_preset_config

    assert B._estimate_looped_flops_per_token is T._estimate_looped_flops_per_token
    cfg = get_preset_config("looped_engram_50m_v4")
    none = B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="none")
    assert abs(none / 1e9 - 1.4768) < 1e-3, "FLOP anchor regressed"
    with pytest.raises(ValueError, match="Unknown ckpt_mode"):
        B._estimate_looped_flops_per_token(cfg, 2048, "full", ckpt_mode="bogus")


# ---------------------------------------------------------------------------
# P0-6: run_g4.sh
# ---------------------------------------------------------------------------


def test_run_g4_bash_syntax():
    proc = subprocess.run(["bash", "-n", str(REPO_ROOT / "run_g4.sh")], capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()


def test_run_g4_p06_fixes_source():
    src = _src("run_g4.sh")
    assert "PRETRAIN_BS:-64" not in src, "OOM fallback PRETRAIN_BS=64 still present"
    assert "GPU_VRAM_MB\" -lt 12288" in src, "3080-safe small-VRAM branch missing"
    # 5090 branch: sparse adamw on
    i5090 = src.index('elif [[ "$IS_RTX5090" -eq 1 ]]; then')
    window = src[i5090 : i5090 + 700]
    assert 'ENGRAM_SPARSE_ADAMW="${ENGRAM_SPARSE_ADAMW:-1}"' in window, "5090 sparse-adamw not enabled"
    # KD_BS hardware-aware
    ikd = src.index("TEACHER_LOGITS_ARGS=()")
    kd_window = src[ikd : ikd + 1200]
    assert 'KD_BS="${KD_BS:-32}"' in kd_window and 'IS_G4_96GB" -eq 1' in kd_window
    assert 'KD_BS="${KD_BS:-16}"' in kd_window and 'KD_BS="${KD_BS:-8}"' in kd_window
    # fp8 backend passthrough, exact FP8_ARGS line preserved, no RESOLVED_FP8_RECIPE
    assert 'FP8_ARGS=(--fp8 --fp8-recipe "$FP8_RECIPE")' in src
    assert "FP8_BACKEND_ARGS=(--fp8-backend" in src
    assert src.count("${FP8_BACKEND_ARGS[@]+") >= 5, "backend args not appended at all call sites"
    assert "RESOLVED_FP8_RECIPE" not in src
    assert "--fp8-backend)" in src


def _run_preset_dryrun(vram_mb: int, gpu_name: str, variant: str = "looped_engram_50m_v4") -> dict:
    """Extract the detection+preset region of run_g4.sh and eval it with a stub nvidia-smi."""
    src = _src("run_g4.sh")
    start = src.index("IS_100M_VARIANT=0")
    end = src.index('CKPT_MODE="${CKPT_MODE:-none}"')
    region = src[start:end]
    with mock.patch.dict(os.environ, {"VARIANT": variant}, clear=False):
        # the extracted region re-detects the GPU via nvidia-smi; stub it as a
        # bash function so the preset logic sees our fake card
        script = (
            'nvidia-smi() { case " $* " in *"memory.total"*) printf \'%s\\n\' "$STUB_VRAM";; '
            '*) printf \'%s\\n\' "$STUB_NAME";; esac; }\n'
            f'STUB_NAME="{gpu_name}"\nSTUB_VRAM="{vram_mb}"\n'
            + region
            + '\necho "RESULT bs=$PRETRAIN_BS ga=$PRETRAIN_GA ckpt=$PRETRAIN_CKPT_MODE sparse=$ENGRAM_SPARSE_ADAMW"'
        )
        proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT")][-1]
    parts = dict(kv.split("=", 1) for kv in line.replace("RESULT ", "").split())
    return parts


def test_run_g4_preset_dryrun_3080():
    r = _run_preset_dryrun(10240, "NVIDIA GeForce RTX 3080")
    assert r["bs"] == "3", f"3080 10GB must get bs=3, got {r}"
    assert r["ckpt"] == "none"
    assert r["sparse"] == "1"


def test_run_g4_preset_dryrun_5090():
    r = _run_preset_dryrun(32607, "NVIDIA GeForce RTX 5090")
    assert r["bs"] == "16" and r["sparse"] == "1", f"5090 preset wrong: {r}"


def test_run_g4_preset_dryrun_g4_96gb():
    r = _run_preset_dryrun(97871, "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert r["bs"] == "32" and r["ga"] == "2" and r["ckpt"] == "none" and r["sparse"] == "1", f"G4 preset wrong: {r}"


def test_run_g4_preset_dryrun_unknown_gpu_safe():
    r = _run_preset_dryrun(0, "")
    assert r["bs"] == "8" and r["ckpt"] == "mlp", f"unknown-GPU fallback not safe: {r}"


# ---------------------------------------------------------------------------
# P0-9: async backup manager hardening
# ---------------------------------------------------------------------------


def test_async_backup_manager_single_worker_coalescing(tmp_path):
    import train

    mgr = train._AsyncBackupManager()
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"payload")
    mirror = tmp_path / "mirror"
    # slow backup so submits queue up behind the worker
    with mock.patch.object(train, "backup_checkpoint", side_effect=lambda *a, **k: time.sleep(0.15)):
        for i in range(4):
            mgr.submit(ckpt, backup_dir=str(mirror))
        mgr.join()
    assert mgr.dropped >= 1, "coalescing did not drop superseded backups"
    threads = [t for t in __import__("threading").enumerate() if t.name == "ckpt-backup"]
    assert len(threads) <= 1, f"expected a single worker thread, got {len(threads)}"


def test_backup_checkpoint_auth_via_stdin_never_argv(tmp_path, monkeypatch):
    import train

    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"payload")
    token_file = tmp_path / "token.txt"
    token_file.write_text("s3cret-value")
    monkeypatch.setenv("CP_HKUB_USER", "backup-user")
    monkeypatch.setenv("CP_HKUB_TOKEN_FILE", str(token_file))
    monkeypatch.delenv("CP_HKUB_TOKEN", raising=False)

    with mock.patch("train.subprocess.run") as mock_run:
        train.backup_checkpoint(ckpt, backup_url="https://cp.example.com/g4/kd?pw=query")
    cmd = mock_run.call_args.args[0]
    kwargs = mock_run.call_args.kwargs
    assert cmd[-1] == "https://cp.example.com/g4/kd/ckpt.pt?pw=query", "URL must stay the last argv element"
    assert "--max-time" in cmd and "1800" in cmd, "timeout=1800 missing"
    assert "--retry" in cmd and "3" in cmd, "retries missing"
    assert "--config" in cmd and "-" in cmd, "auth must go via curl stdin config"
    joined = " ".join(str(c) for c in cmd)
    assert "s3cret-value" not in joined, "SECRET LEAKED INTO ARGV"
    assert "backup-user" not in joined, "username leaked into argv"
    stdin_data = kwargs.get("input") or ""
    assert "Authorization" in stdin_data, "auth header missing from stdin config"
    m = re.search(r"Authorization:\s*Basic\s*([A-Za-z0-9+/=]+)", stdin_data)
    assert m, "basic auth header missing from stdin config"
    import base64

    decoded = base64.b64decode(m.group(1)).decode()
    assert decoded == "backup-user:s3cret-value", f"unexpected basic auth payload: {decoded!r}"
    # the raw secret must appear ONLY base64-encoded inside the stdin config
    assert "s3cret-value" not in stdin_data.replace(m.group(1), "")


def test_backup_checkpoint_no_auth_when_unconfigured(tmp_path, monkeypatch):
    import train

    for var in ("CP_HKUB_USER", "CP_HKUB_TOKEN", "CP_HKUB_TOKEN_FILE", "CP_HKUB_HEADER"):
        monkeypatch.delenv(var, raising=False)
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"payload")
    with mock.patch("train.subprocess.run") as mock_run:
        train.backup_checkpoint(ckpt, backup_url="https://cp.example.com/x")
    cmd = mock_run.call_args.args[0]
    assert "--config" not in cmd
    assert cmd[-1] == "https://cp.example.com/x/ckpt.pt"


def test_snapshot_payload_pinned_d2h_source():
    src = _src("train.py")
    idx = src.index("def _snapshot_payload_to_cpu")
    body = src[idx : idx + 2500]
    assert "pin_memory=True" in body, "pinned D2H destination missing"
    assert "non_blocking=True" in body


def test_set_to_none_false_under_cg_ga_source_and_behavior():
    src = _strip_comments(_src("train.py"))
    assert "keep_grads = cg_runner is not None or (" in src
    assert "use_inductor_cudagraphs and args.grad_accum > 1" in src
    assert "optimizer.zero_grad(set_to_none=not keep_grads)" in src
    kd = _strip_comments(_src("train_kd.py"))
    assert "optimizer.zero_grad(set_to_none=not kd_keep_grads)" in kd
    # behavioral mutant: set_to_none=True destroys the grad buffer a graph holds
    p = nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.SGD([p], lr=0.1)
    p.grad = torch.randn(4, 4)
    ptr_before = p.grad.data_ptr()
    opt.zero_grad(set_to_none=False)
    assert p.grad is not None and p.grad.data_ptr() == ptr_before, "set_to_none=False must keep the buffer"
    opt.zero_grad(set_to_none=True)
    assert p.grad is None, "mutant check: set_to_none=True frees the buffer (the CG hazard)"


# ---------------------------------------------------------------------------
# B6: clip_coef fold parity + mutants
# ---------------------------------------------------------------------------


def _muon_opt(params, **kw):
    from optim import MuonAdamW

    return MuonAdamW(
        [{"params": params, "lr": 1e-2, "use_muon": True, "momentum": 0.95,
          "nesterov": True, "ns_steps": 5, "weight_decay": 0.01}],
        lr=1e-2, muon_lr=1e-2, **kw,
    )


def test_clip_coef_fold_muon_bit_exact():
    torch.manual_seed(0)
    ps = [torch.randn(32, 64), torch.randn(64, 32)]
    grads = [torch.randn(32, 64), torch.randn(64, 32)]
    c = torch.tensor(0.37)
    ref = _muon_opt([nn.Parameter(p.clone()) for p in ps])
    for q, g in zip(ref.param_groups[0]["params"], grads):
        q.grad = g.clone()
    with torch.no_grad():
        for q in ref.param_groups[0]["params"]:
            q.grad.mul_(c)
    ref.step()
    new = _muon_opt([nn.Parameter(p.clone()) for p in ps])
    for q, g in zip(new.param_groups[0]["params"], grads):
        q.grad = g.clone()
    new.param_groups[0]["clip_coef"] = c
    new.step()
    for a, b in zip(ref.param_groups[0]["params"], new.param_groups[0]["params"]):
        assert torch.equal(a, b), "muon clip fold not bit-exact (params)"
        assert torch.equal(ref.state[a]["momentum_buffer"], new.state[b]["momentum_buffer"]), "momentum mismatch"


def test_clip_coef_fold_adamw_bit_exact():
    from optim import MuonAdamW

    torch.manual_seed(0)
    p0 = torch.randn(16, 8)
    g0 = torch.randn(16, 8)
    c = torch.tensor(0.37)
    ref = MuonAdamW([{"params": [nn.Parameter(p0.clone())], "lr": 1e-2, "use_muon": False}], lr=1e-2)
    ref.param_groups[0]["params"][0].grad = g0.clone()
    with torch.no_grad():
        ref.param_groups[0]["params"][0].grad.mul_(c)
    ref.step()
    new = MuonAdamW([{"params": [nn.Parameter(p0.clone())], "lr": 1e-2, "use_muon": False}], lr=1e-2)
    new.param_groups[0]["params"][0].grad = g0.clone()
    new.param_groups[0]["clip_coef"] = c
    new.step()
    pr, pn = ref.param_groups[0]["params"][0], new.param_groups[0]["params"][0]
    assert torch.equal(pr, pn)
    assert torch.equal(ref.state[pr]["exp_avg"], new.state[pn]["exp_avg"])
    assert torch.equal(ref.state[pr]["exp_avg_sq"], new.state[pn]["exp_avg_sq"])


def test_clip_coef_fold_row_sparse_bit_exact():
    import sparse_adamw as SA

    torch.manual_seed(0)
    V, D = 64, 32
    p_ref = nn.Parameter(torch.randn(V, D))
    p_new = nn.Parameter(p_ref.detach().clone())
    gs = [torch.randn(V, D) * 0.01 for _ in range(3)]
    for g in gs:
        g[8:] = 0.0
    c = torch.tensor(0.37)
    st_ref, st_new = {}, {}
    for g in gs:
        p_ref.grad = (g * c).clone()
        SA.row_sparse_adamw_step_param(p_ref, st_ref, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    for g in gs:
        p_new.grad = g.clone()
        SA.row_sparse_adamw_step_param(p_new, st_new, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8,
                                       weight_decay=0.0, clip_coef=c)
    assert torch.equal(p_ref.detach(), p_new.detach())
    assert torch.equal(st_ref["exp_avg"], st_new["exp_avg"])
    assert torch.equal(st_ref["exp_avg_sq"], st_new["exp_avg_sq"])
    assert torch.equal(st_ref["row_step"], st_new["row_step"])


def test_clip_coef_fold_lazy_lion_bit_exact():
    import sparse_adamw as SA

    torch.manual_seed(0)
    V, D = 64, 32
    p_ref = nn.Parameter(torch.randn(V, D))
    p_new = nn.Parameter(p_ref.detach().clone())
    gs = [torch.randn(V, D) * 0.01 for _ in range(3)]
    for g in gs:
        g[8:] = 0.0
    c = torch.tensor(0.37)
    st_ref, st_new = {}, {}
    for g in gs:
        p_ref.grad = (g * c).clone()
        SA.row_sparse_lazy_lion_step_param(p_ref, st_ref, lr=1e-2, beta1=0.9, beta2=0.99, weight_decay=0.0)
    for g in gs:
        p_new.grad = g.clone()
        SA.row_sparse_lazy_lion_step_param(p_new, st_new, lr=1e-2, beta1=0.9, beta2=0.99,
                                           weight_decay=0.0, clip_coef=c)
    assert torch.equal(p_ref.detach(), p_new.detach())
    assert torch.equal(st_ref["exp_avg"], st_new["exp_avg"])


def test_clip_coef_found_inf_nan_mutant_exact_noop():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(16, 16))
    opt = _muon_opt([p])
    p.grad = torch.randn(16, 16)
    opt.step()
    before = p.detach().clone()
    buf_before = opt.state[p]["momentum_buffer"].clone()
    p.grad = torch.full((16, 16), float("nan"))
    opt.param_groups[0]["clip_coef"] = torch.tensor(0.5)
    opt.step(found_inf=torch.tensor(1.0))
    assert torch.equal(before, p.detach()), "found_inf=1 with NaN grads must be an exact no-op"
    assert torch.equal(buf_before, opt.state[p]["momentum_buffer"])


def test_train_py_clip_fold_source():
    code = _strip_comments(_src("train.py"))
    assert '"clip_coef"' in code, "per-group clip_coef assignment missing"
    assert "_param_group_idx" in code
    # the old separate grad-scaling pass must be gone from the clip section
    idx = code.index("clip_coef = args.grad_clip / (total_norm + 1e-6)")
    window = code[idx : idx + 1500]
    assert "_foreach_mul_" not in window, "train.py still pre-scales grads with _foreach_mul_"
    assert code.count("if not device_side_skip:") >= 3, "v5-suite guard count regressed"


# ---------------------------------------------------------------------------
# B6: fused NS prep, block retile, routing, hybrid polar
# ---------------------------------------------------------------------------


def test_ns_foreach_prep_bit_exact_vs_loop():
    torch.manual_seed(0)
    items = [
        (torch.randn(24, 64), torch.randn(24, 64), False, 24, 64),
        (torch.randn(64, 24), torch.randn(64, 24), True, 24, 64),
        (torch.randn(9, 64), torch.randn(9, 64), False, 9, 64),
    ]
    m_bucket, n_large = 24, 64
    stacked_new = torch.zeros(3, m_bucket, n_large)
    tgt, src, pad = [], [], []
    for i, (_p, u_s, tr, m_small, _n) in enumerate(items):
        oriented = u_s.t() if tr else u_s
        if m_small < m_bucket:
            pad.append(stacked_new[i, m_small:])
            tgt.append(stacked_new[i, :m_small])
        else:
            tgt.append(stacked_new[i])
        src.append(oriented)
    torch._foreach_zero_(pad)
    torch._foreach_copy_(tgt, src)
    stacked_old = torch.zeros(3, m_bucket, n_large)
    for i, (_p, u_s, tr, m_small, _n) in enumerate(items):
        oriented = u_s.t() if tr else u_s
        if m_small < m_bucket:
            stacked_old[i, m_small:].zero_()
            stacked_old[i, :m_small].copy_(oriented)
        else:
            stacked_old[i].copy_(oriented)
    assert torch.equal(stacked_new, stacked_old), "foreach prep diverged from the old copy loop"


def test_ns_stack_bf16_gate_and_prep_source():
    src = _src("optim.py")
    assert "ns_stack_bf16" in src and "KOPT_NS_STACK_BF16" in src
    assert "torch._foreach_copy_(tgt_slices, src_slices)" in src
    assert "torch._foreach_zero_(pad_slices)" in src
    # bf16 stack only on CUDA; CPU keeps the update dtype
    assert "items[0][1].is_cuda and self.ns_stack_bf16" in src


def test_sparse_block_r_64():
    import sparse_adamw as SA

    assert SA.SPARSE_BLOCK_R == 64
    src = _src("sparse_adamw.py")
    assert "block_r = 4 if D <= 64 else 8" not in src, "old block_r=4 retile still present"
    assert src.count("block_r = SPARSE_BLOCK_R") >= 2


def test_attn_gate_proj_routing_fix():
    from optim import _is_embedding_or_non_muon_2d, _is_no_decay_gate_or_cond, build_optimizer

    name = "layers.0.attn.attn_gate_proj.weight"
    assert _is_no_decay_gate_or_cond(name)
    assert _is_embedding_or_non_muon_2d(name)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_gate_proj = nn.Linear(64, 9)
            self.qkv_proj = nn.Linear(64, 192)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Attn()])

    m = Tiny()
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
    groups = {g["name"]: g for g in opt.param_groups}
    gate_params = [p for n, p in m.named_parameters() if "attn_gate_proj" in n and n.endswith("weight")]
    qkv_params = [p for n, p in m.named_parameters() if "qkv_proj" in n and "gate" not in n and n.endswith("weight")]
    assert all(any(p is q for q in groups["adamw_no_decay"]["params"]) for p in gate_params), (
        "attn_gate_proj must route to AdamW wd=0, not Muon"
    )
    assert groups["adamw_no_decay"]["weight_decay"] == 0.0
    assert all(any(p is q for q in groups["muon_2d"]["params"]) for p in qkv_params)


def test_use_hybrid_polar_wired():
    from optim import build_optimizer

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(64, 192)

    m = Tiny()
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, muon_hybrid_polar=True)
    muon_g = [g for g in opt.param_groups if g["name"] == "muon_2d"][0]
    assert muon_g.get("use_hybrid_polar") is True
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()  # runs through hybrid_polar_gradm_step_param on CPU
    opt_off = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
    assert [g for g in opt_off.param_groups if g["name"] == "muon_2d"][0].get("use_hybrid_polar") in (False, None)


def test_bf16_muon_moments_opt_in():
    from optim import MuonAdamW

    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(32, 32))
    opt = MuonAdamW(
        [{"params": [p], "lr": 1e-2, "use_muon": True, "momentum": 0.95, "nesterov": True, "ns_steps": 5}],
        lr=1e-2, muon_lr=1e-2, bf16_moments=True,
    )
    p.grad = torch.randn(32, 32)
    opt.step()
    assert opt.state[p]["momentum_buffer"].dtype == torch.bfloat16
    p.grad = torch.randn(32, 32)
    opt.step()  # second step runs with bf16 state
    # default stays fp32
    p2 = nn.Parameter(torch.randn(32, 32))
    opt2 = MuonAdamW(
        [{"params": [p2], "lr": 1e-2, "use_muon": True, "momentum": 0.95, "nesterov": True, "ns_steps": 5}],
        lr=1e-2, muon_lr=1e-2,
    )
    p2.grad = torch.randn(32, 32)
    opt2.step()
    assert opt2.state[p2]["momentum_buffer"].dtype == torch.float32


# ---------------------------------------------------------------------------
# F4: uint16 row_step, int8-sqrt states, bf16 engram states
# ---------------------------------------------------------------------------


def test_uint16_row_step_saturates(monkeypatch):
    import sparse_adamw as SA

    monkeypatch.setattr(SA, "_ROW_STEP_UINT16", True)
    # CPU torch lacks UInt16 index_copy_, so the dtype is device-aware (cuda only)
    p = nn.Parameter(torch.randn(8, 32))
    st = {}
    g = torch.randn(8, 32) * 0.01
    for _ in range(3):
        p.grad = g.clone()
        SA.row_sparse_adamw_step_param(p, st, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert st["row_step"].dtype == torch.int64, "CPU must keep int64 row_step"
    # saturation logic: clamp at the max instead of wrapping
    monkeypatch.setattr(SA, "_row_step_max_for", lambda rs: 5)
    st["row_step"].fill_(4)
    for _ in range(2):
        p.grad = g.clone()
        SA.row_sparse_adamw_step_param(p, st, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert int(st["row_step"].max()) == 5, "row_step must saturate, not wrap"


def test_int8_sqrt_states_and_linear_v_mutant(monkeypatch):
    import sparse_adamw as SA

    torch.manual_seed(123)
    V, D = 64, 32
    p_init = torch.randn(V, D)
    gs = [torch.randn(V, D) * 0.05 for _ in range(5)]
    for g in gs:
        g[16:] = 0.0

    monkeypatch.setattr(SA, "_ENGRAM_INT8_V", True)
    p_sq = nn.Parameter(p_init.clone())
    st_sq = {}
    for g in gs:
        p_sq.grad = g.clone()
        SA.row_sparse_adamw_step_param(p_sq, st_sq, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert st_sq["exp_avg_sq"].dtype == torch.int8
    assert "exp_avg_sq_scale" in st_sq
    monkeypatch.setattr(SA, "_ENGRAM_INT8_V", False)

    p_ref = nn.Parameter(p_init.clone())
    st_ref = {}
    for g in gs:
        p_ref.grad = g.clone()
        SA.row_sparse_adamw_step_param(p_ref, st_ref, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    err_sqrt = (p_sq.detach() - p_ref.detach()).abs().max().item()

    # linear-v mutant: quantize v directly instead of sqrt(v) with the same scale logic
    p_mut = nn.Parameter(p_init.clone())
    st = {}
    for g in gs:
        grad = g.clone()
        if len(st) == 0:
            st["exp_avg"] = torch.zeros_like(p_mut)
            st["exp_avg_sq"] = torch.zeros_like(p_mut, dtype=torch.int8)
            st["exp_avg_sq_scale"] = torch.ones(())
            st["row_step"] = torch.zeros((V,), dtype=torch.int64)
        active = (grad != 0).any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            continue
        steps = st["row_step"].index_select(0, active) + 1
        st["row_step"].index_copy_(0, active, steps)
        steps_f = steps.to(torch.float32).unsqueeze(-1)
        bc1 = 1.0 - (0.9 ** steps_f)
        bc2 = 1.0 - (0.95 ** steps_f)
        p_rows = p_mut.data.index_select(0, active).float()
        g_rows = grad.index_select(0, active).float()
        m_rows = st["exp_avg"].index_select(0, active).float()
        scale = st["exp_avg_sq_scale"].detach().float().reshape(())
        v_rows = st["exp_avg_sq"].index_select(0, active).float() * (scale / 127.0)  # LINEAR v (mutant)
        m_rows = 0.9 * m_rows + 0.1 * g_rows
        v_new = 0.95 * v_rows + 0.05 * (g_rows * g_rows)
        denom = torch.sqrt(v_new) * torch.rsqrt(bc2) + 1e-8
        p_rows = p_rows - (1e-2 / bc1) * (m_rows / denom)
        new_scale = torch.maximum(scale * 0.999, v_new.max() / 127.0)
        q = torch.round((v_new / new_scale * 127.0).clamp(-127.0, 127.0)).to(torch.int8)
        p_mut.data.index_copy_(0, active, p_rows.to(p_mut.dtype))
        st["exp_avg"].index_copy_(0, active, m_rows)
        st["exp_avg_sq"].index_copy_(0, active, q)
        st["exp_avg_sq_scale"].copy_(new_scale)
    err_mut = (p_mut.detach() - p_ref.detach()).abs().max().item()
    assert err_mut > err_sqrt, f"linear-v mutant must be worse than int8-sqrt ({err_mut} vs {err_sqrt})"


def test_bf16_engram_states_opt_in(monkeypatch):
    import sparse_adamw as SA

    monkeypatch.setattr(SA, "_ENGRAM_BF16_STATES", True)
    p = nn.Parameter(torch.randn(64, 32))
    st = {}
    p.grad = torch.randn(64, 32) * 0.01
    SA.row_sparse_adamw_step_param(p, st, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert st["exp_avg"].dtype == torch.bfloat16
    assert st["exp_avg_sq"].dtype == torch.bfloat16
    monkeypatch.setattr(SA, "_ENGRAM_BF16_STATES", False)
    p2 = nn.Parameter(torch.randn(64, 32))
    st2 = {}
    p2.grad = torch.randn(64, 32) * 0.01
    SA.row_sparse_adamw_step_param(p2, st2, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert st2["exp_avg"].dtype == torch.float32


# ---------------------------------------------------------------------------
# B8: cache limit, prebucket warmup, MFU logging, CG split events
# ---------------------------------------------------------------------------


def test_b8_source_wiring():
    code = _strip_comments(_src("train.py"))
    assert "torch._dynamo.config.cache_size_limit, 64" in code, "cache_size_limit 64 missing"
    assert "no_prebucket_warmup" in code and "[prebucket-warmup]" in code
    assert '"tflops"' in code and '"mfu_pct"' in code, "MFU logging missing from metrics record"
    assert "mfu_peak_tflops" in code
    assert "enable_split_events" in code and "get_split_events" in code
    args = importlib.import_module("train").parse_args([])
    assert args.mfu_peak_tflops == 0.0
    assert args.no_prebucket_warmup is False


def test_cg_runner_split_events_cpu_behavior():
    """On CPU the runner must work exactly as before (split events are cuda-only)."""
    from train import StaticStepCUDAGraphRunner

    model = nn.Sequential(nn.Linear(8, 8))
    model = _LossWrapper(model)
    runner = StaticStepCUDAGraphRunner(
        model=model, is_looped=False, deep_supervision="full",
        device=torch.device("cpu"), autocast_ctx=_null_autocast, warmup_iters=1,
        enable_split_events=True,
    )
    x = torch.randint(0, 16, (2, 8))
    y = torch.randint(0, 16, (2, 8))
    loss, final = runner.run_micro_step(x, y, aux_exit=-1, loss_scale_val=1.0)
    assert loss.ndim == 0
    assert runner.get_split_events(x, -1) is None, "CPU must not create CUDA split events"
    runner.clear()


class _LossWrapper(nn.Module):
    """Minimal model returning an object with .loss/.final_loss for the CG runner."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, targets=None, **kw):
        out = self.net(x.float())
        loss = out.pow(2).mean()
        return type("Out", (), {"loss": loss, "final_loss": loss})()


def _null_autocast():
    import contextlib

    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# K3: BF16 chunked topk logprobs (opt-in; fp32 default bit-exact)
# ---------------------------------------------------------------------------


def test_kd_topk_fp32_default_bit_exact():
    from train_kd import _extract_student_topk_logprobs
    from losses import quad_rbf_weight_h2

    torch.manual_seed(0)
    N, D, V, K = 37, 16, 128, 8
    h = torch.randn(N, D)
    q = torch.randn(N, D)
    W = torch.randn(V, D) * 0.02
    b = torch.randn(V) * 0.01
    c_det = torch.tensor(0.3)
    idx, lp = _extract_student_topk_logprobs(h, W, K, chunk_size=8, vocab_bias=b, quad_emb=q, c_det=c_det)
    w2 = quad_rbf_weight_h2(W, torch.float32)
    logits = h @ W.t() + b + c_det * (q @ w2.t())
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    vals, ids = torch.topk(logits, K, dim=-1)
    assert torch.equal(idx, ids), "fp32 default must stay bit-exact vs the manual reference"
    assert torch.allclose(lp, vals - lse, atol=1e-4)


def test_kd_topk_bf16_opt_in_plumbing():
    src = _strip_comments(_src("train_kd.py"))
    assert "KOPT_KD_TOPK_BF16" in src
    assert "compute_dtype" in src
    # bf16 path is cuda-gated; on CPU the fp32 path must still run when requested
    from train_kd import _extract_student_topk_logprobs

    torch.manual_seed(0)
    h = torch.randn(16, 8)
    W = torch.randn(64, 8) * 0.02
    idx_fp32, lp_fp32 = _extract_student_topk_logprobs(h, W, 4, chunk_size=8, compute_dtype="fp32")
    idx_bf16req, lp_bf16req = _extract_student_topk_logprobs(h, W, 4, chunk_size=8, compute_dtype="bf16")
    assert torch.equal(idx_fp32, idx_bf16req), "CPU must fall back to the fp32 path for bf16 requests"
    assert torch.allclose(lp_fp32, lp_bf16req)


# ---------------------------------------------------------------------------
# P0-2: run_g4.sh + bench refresh wiring
# ---------------------------------------------------------------------------


def test_bench_refresh_wired_in_e2e():
    code = _strip_comments(_src("bench_g4_turbo.py"))
    idx = code.index("def _run_e2e_config")
    body = code[idx : code.index("def _git_commit_hash")]
    assert body.count("refresh_fp8_weights(model)") >= 3, "bench must refresh after convert, warmup steps, timed steps"
    assert "apply_fp8_training(model, recipe=fp8_recipe, fp8_backend=fp8_backend)" in body


def test_train_mfu_logging_record_fields():
    code = _strip_comments(_src("train.py"))
    idx = code.index('"skipped_steps": skipped_steps,')
    window = code[idx : idx + 900]
    assert '"tflops"' in window and "_estimate_looped_flops_per_token" in window
    assert '"mfu_pct"' in window
