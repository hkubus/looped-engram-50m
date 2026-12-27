"""Targeted regression tests for all P0 and P1 fixes from le50m-swarm-audit."""

from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
from pathlib import Path
from unittest import mock

import pytest
import numpy as np
import torch

import fused_ops
import losses
import tokenizer_utils
import train
import train_kd
import train_sft
import triton_ce


REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyTokenizer:
    def __init__(self, tokens: list[str], special_ids: list[int] | None = None):
        self._tokens = list(tokens)
        self.all_special_ids = list(special_ids or [])

    def __len__(self) -> int:
        return len(self._tokens)

    def batch_decode(
        self,
        sequences: list[list[int]],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> list[str]:
        return [self._tokens[seq[0]] for seq in sequences]


# ---------------------------------------------------------------------------
# P0-1, P1-6, P1-9: run_g4.sh defaults, per-stage backups, qwen4_moe warning
# ---------------------------------------------------------------------------


def test_run_g4_syntax_defaults_and_qwen4_warning():
    script = REPO_ROOT / "run_g4.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    text = script.read_text(encoding="utf-8")
    # P0-1: safe Stage 2 KD defaults on 96 GiB RTX PRO 6000
    assert 'KD_BS="${KD_BS:-8}"' in text
    assert 'KD_GA="${KD_GA:-8}"' in text
    assert 'KD_CKPT_MODE="${KD_CKPT_MODE:-mlp}"' in text

    # P1-6: per-stage backup subdirectories
    assert 'stage_backup_args "ablation/$v"' in text
    assert 'stage_backup_args "pretrain"' in text
    assert 'stage_backup_args "kd"' in text
    assert 'stage_backup_args "sft"' in text

    # P1-9: qwen4_moe check warns instead of hard-exiting
    m = re.search(r"if \[\[ \"\$\{TEACHER,,\}\" == \*qwen4\* \]\]; then(.*?)^\s*fi", text, re.S | re.M)
    assert m is not None
    block = m.group(1)
    assert "WARNING:" in block
    assert "exit 1" not in block


def test_run_g4_stage_backup_args_preserves_query_string():
    bash_code = r"""
    BACKUP_DIR="/mnt/drive/g4_backup/"
    BACKUP_URL="https://cp.example.com/g4/?pw=secret123"
    stage_backup_args() {
      local stage="$1"
      STAGE_BACKUP_ARGS=()
      if [[ -n "$BACKUP_DIR" ]]; then
        STAGE_BACKUP_ARGS+=(--backup-dir "${BACKUP_DIR%/}/${stage}")
      fi
      if [[ -n "$BACKUP_URL" ]]; then
        local url_base="${BACKUP_URL%%\?*}"
        local url_query=""
        if [[ "$BACKUP_URL" == *\?* ]]; then
          url_query="?${BACKUP_URL#*\?}"
        fi
        STAGE_BACKUP_ARGS+=(--backup-url "${url_base%/}/${stage}${url_query}")
      fi
    }
    stage_backup_args "kd"
    printf '%s\n' "${STAGE_BACKUP_ARGS[@]}"
    """
    res = subprocess.run(["bash", "-c", bash_code], capture_output=True, text=True, check=True)
    lines = res.stdout.strip().splitlines()
    assert lines == [
        "--backup-dir",
        "/mnt/drive/g4_backup/kd",
        "--backup-url",
        "https://cp.example.com/g4/kd?pw=secret123",
    ]


def test_backup_checkpoint_url_with_query_string(tmp_path: Path):
    ckpt = tmp_path / "ckpt_latest.pt"
    ckpt.write_bytes(b"payload")
    backup_dir = tmp_path / "mirror" / "kd"

    with mock.patch("train.subprocess.run") as mock_run:
        train.backup_checkpoint(
            ckpt,
            backup_dir=str(backup_dir),
            backup_url="https://cp.example.com/g4/kd?pw=secret123",
        )

    assert (backup_dir / "ckpt_latest.pt").read_bytes() == b"payload"
    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert cmd[-1] == "https://cp.example.com/g4/kd/ckpt_latest.pt?pw=secret123"


# ---------------------------------------------------------------------------
# P0-2: Engram canonicalization cache version & tokenizer=None key consistency
# ---------------------------------------------------------------------------


def test_canonicalization_cache_v2_and_consistent_key(tmp_path: Path):
    tok = _DummyTokenizer(["<|endoftext|>", "Hello", " hello ", "\u200b", "world"], special_ids=[0])

    with mock.patch("tokenizer_utils.load_qwen_tokenizer", return_value=tok):
        t1, n1 = tokenizer_utils.build_canonicalization_table(
            tokenizer=None,
            vocab_size=8,
            tokenizer_name="mock/qwen",
            cache_dir=tmp_path,
            use_cache=True,
        )

    # Cache is written torch-free as .npy + .json meta.
    cache_files = list(tmp_path.glob("canon_table_*.npy"))
    assert len(cache_files) == 1

    # Passing tokenizer explicitly must hit the exact same cache file (no second file created).
    t2, n2 = tokenizer_utils.build_canonicalization_table(
        tokenizer=tok,
        vocab_size=8,
        tokenizer_name="mock/qwen",
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert len(list(tmp_path.glob("canon_table_*.npy"))) == 1
    assert n1 == n2
    np.testing.assert_array_equal(t1, t2)
    # Zero-width format char (\u200b, category Cf) maps to 1 in v2.
    assert int(t1[3]) == 1
    assert ":v2" in inspect.getsource(tokenizer_utils.build_canonicalization_table)


# ---------------------------------------------------------------------------
# P0-3 & P1-7: Triton CE sm_120 SMEM cap & dual dX autotune key
# ---------------------------------------------------------------------------


def test_triton_ce_sm120_smem_cap_and_dual_dx_key():
    for d_pad in (64, 128, 256):
        for elem_bytes in (2, 4):
            budget = triton_ce._smem_budget_bytes(d_pad, elem_bytes)
            assert budget <= triton_ce._SM120_MAX_SMEM_BYTES == 101376
            # Verify there is always an sm_120-safe small tile (16x16, num_stages=2)
            for is_dw in (False, True):
                for is_dual in (False, True):
                    min_est = triton_ce._estimate_ce_smem_bytes(
                        16, 16, d_pad, 2, elem_bytes, is_dw=is_dw, is_dual=is_dual
                    )
                    assert min_est <= budget <= 101376

    # Always verify _dual_linear_ce_dx_kernel autotune key and SMEM pruners in source
    src = (REPO_ROOT / "triton_ce.py").read_text(encoding="utf-8")
    dx_match = re.search(
        r"@triton\.autotune\((.*?)\)\s*@triton\.jit\s*def _dual_linear_ce_dx_kernel",
        src,
        re.S,
    )
    assert dx_match is not None
    assert '"COMPUTE_DX1"' in dx_match.group(1)
    assert '"COMPUTE_DX2"' in dx_match.group(1)
    assert src.count("early_config_prune") >= 6

    if triton_ce.HAS_TRITON:
        w_bf16 = torch.empty((16, 64), dtype=torch.bfloat16)
        w_fp32 = torch.empty((16, 64), dtype=torch.float32)

        cases = [
            (triton_ce._FWD_DX_CONFIGS, triton_ce._prune_fwd_dx_configs, False, False),
            (triton_ce._DW_CONFIGS, triton_ce._prune_dw_configs, True, False),
            (triton_ce._DUAL_FWD_DX_CONFIGS, triton_ce._prune_dual_fwd_dx_configs, False, True),
            (triton_ce._DUAL_DW_CONFIGS, triton_ce._prune_dual_dw_configs, True, True),
        ]
        for configs, pruner, is_dw, is_dual in cases:
            for d_pad in (64, 128, 256):
                for w_tensor, elem_bytes in ((w_bf16, 2), (w_fp32, 4)):
                    kept = pruner(
                        configs, {"W_ptr": w_tensor, "D_PAD": d_pad}, USE_IEEE=(elem_bytes == 4)
                    )
                    assert len(kept) >= 1
                    for cfg in kept:
                        est = triton_ce._estimate_ce_smem_bytes(
                            int(cfg.kwargs["BLOCK_N"]),
                            int(cfg.kwargs["BLOCK_V"]),
                            d_pad,
                            int(cfg.num_stages),
                            elem_bytes,
                            is_dw=is_dw,
                            is_dual=is_dual,
                        )
                        assert est <= 101376, (
                            f"SMEM overflow ({est} > 101376) for D_PAD={d_pad}, "
                            f"elem_bytes={elem_bytes}, is_dw={is_dw}, is_dual={is_dual}, cfg={cfg}"
                        )

        keys = list(triton_ce._dual_linear_ce_dx_kernel.keys)
        assert "COMPUTE_DX1" in keys
        assert "COMPUTE_DX2" in keys


# ---------------------------------------------------------------------------
# P0-4: Teacher autocast decoupled from student autocast
# ---------------------------------------------------------------------------


def test_teacher_autocast_ctx_decoupled_from_student():
    fp32_mod = torch.nn.Linear(4, 4, dtype=torch.float32)
    bf16_mod = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
    fp16_mod = torch.nn.Linear(4, 4, dtype=torch.float16)

    # CPU always uses nullcontext
    assert train_kd._build_teacher_autocast_ctx(bf16_mod, "bf16", use_cuda=False) is train_kd.nullcontext

    # CUDA + fp32 teacher -> nullcontext (never forced to student's bf16/fp16)
    assert train_kd._build_teacher_autocast_ctx(fp32_mod, "fp32", use_cuda=True) is train_kd.nullcontext

    # CUDA + bf16/fp8 teacher -> bfloat16 autocast
    with mock.patch("torch.amp.autocast") as mock_ac:
        ctx_fn = train_kd._build_teacher_autocast_ctx(bf16_mod, "bf16", use_cuda=True)
        ctx_fn()
        mock_ac.assert_called_once_with(device_type="cuda", dtype=torch.bfloat16)

    with mock.patch("torch.amp.autocast") as mock_ac:
        ctx_fn = train_kd._build_teacher_autocast_ctx(fp16_mod, "auto", use_cuda=True)
        ctx_fn()
        mock_ac.assert_called_once_with(device_type="cuda", dtype=torch.float16)

    # Verify train_kd passes teacher_autocast_ctx (not student autocast_ctx) to extract_teacher_topk
    src = inspect.getsource(train_kd.train_kd)
    assert "autocast_ctx=teacher_autocast_ctx" in src


# ---------------------------------------------------------------------------
# P1-5: No per-step CPU-GPU sync on normal steps in train / train_kd / train_sft
# ---------------------------------------------------------------------------


def test_no_per_step_grad_norm_sync_on_normal_steps(tmp_path: Path):
    assert train.parse_args([]).check_finite_grads is False
    assert train_kd.parse_args([]).check_finite_grads is False
    assert train_sft.parse_args([]).check_finite_grads is False

    args = train.parse_args(
        [
            "--variant",
            "plain_50m",
            "--out-dir",
            str(tmp_path / "run"),
            "--synthetic",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--max-steps",
            "5",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "16",
            "--log-every",
            "10",
            "--eval-every",
            "0",
            "--save-every",
            "0",
            "--no-compile",
            "--ce-backend",
            "chunked",
        ]
    )
    overrides = {
        "vocab_size": 128,
        "dim": 32,
        "d_emb": 16,
        "n_layers": 2,
        "n_heads": 2,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 32,
    }
    orig_get_preset = train.get_preset_config

    def _tiny_preset(variant: str, **kw):
        merged = dict(kw)
        merged.update(overrides)
        return orig_get_preset(variant, **merged)

    orig_torch_isfinite = torch.isfinite
    orig_torch_stack = torch.stack
    torch_isfinite_calls = 0
    fused_grad_norm_sync_calls = 0

    def _counting_torch_isfinite(t):
        nonlocal torch_isfinite_calls
        torch_isfinite_calls += 1
        return orig_torch_isfinite(t)

    def _counting_torch_stack(tensors, *a, **kw):
        nonlocal fused_grad_norm_sync_calls
        if len(tensors) == 3 and all(isinstance(t, torch.Tensor) and t.ndim == 0 for t in tensors):
            fused_grad_norm_sync_calls += 1
        return orig_torch_stack(tensors, *a, **kw)

    with (
        mock.patch("train.get_preset_config", side_effect=_tiny_preset),
        mock.patch("torch.isfinite", new=_counting_torch_isfinite),
        mock.patch("torch.stack", new=_counting_torch_stack),
    ):
        train.train(args)

    # P0-6 (stage 2 gate fix): device-side torch.isfinite(total_norm) now runs on
    # EVERY step (including non-log steps) as part of the NaN/Inf grad guard. This
    # is intentional and correct: torch.isfinite returns a device tensor and does
    # NOT cause a host sync. The old assertion (torch_isfinite_calls == 0) encoded
    # the P0-6 bug itself -- skipping the finiteness check on non-log steps is what
    # allowed NaN grads to corrupt weights.
    # 5 steps x 1 grad-norm group (backbone only; plain_50m has no engram) = 5
    # device-side isfinite calls. None of these sync to host.
    assert torch_isfinite_calls == 5, (
        f"expected 5 device-side isfinite guard calls (1 per step), got {torch_isfinite_calls}"
    )
    # The real no-host-sync invariant: only step 1 (start_step+1) and step 5
    # (total_steps) sync grad_norm to the HOST, not steps 2, 3, 4. On log steps,
    # train.py fuses grad_norm finiteness into the 3-scalar loss .tolist() sync.
    assert fused_grad_norm_sync_calls == 2


# ---------------------------------------------------------------------------
# P1-8: train_sft periodic ckpt loop_range & RNG restore order
# ---------------------------------------------------------------------------


def test_train_sft_periodic_ckpt_loop_range_and_rng_order(tmp_path: Path):
    src = inspect.getsource(train_sft.train_sft)
    prefetch_pos = src.index("prefetcher = CUDAStreamPrefetcher(")
    rng_pos = src.index('rng_state = resume_payload.get("rng_state")')
    assert rng_pos > prefetch_pos, "RNG state must be restored AFTER prefetcher initialization"

    # Both periodic and final checkpoints should pass extra_meta with loop_range.
    # Shape-agnostic count: the extra_meta literal may carry additional keys
    # (e.g. the stage tag added for the Stage 3a -> 3b handoff).
    assert src.count('"loop_range": {"min": loop_min, "max": loop_max}') >= 2


# ---------------------------------------------------------------------------
# P1-10: Fused SwiGLU block_n <= 32 (reverted to 16)
# ---------------------------------------------------------------------------


def test_fused_swiglu_block_n_safe_for_registers():
    fwd_src = inspect.getsource(fused_ops._fused_swiglu_fwd_op._init_fn)
    bwd_src = inspect.getsource(fused_ops._fused_swiglu_bwd_op._init_fn)
    assert "block_n, block_d = 16, 256" in fwd_src
    assert "block_n, block_d = 16, 256" in bwd_src


# ---------------------------------------------------------------------------
# P1-11: FP16 chunked CE/KD underflow & Liger/CCE all-ignored NaN backward
# ---------------------------------------------------------------------------


def test_fp16_chunked_ce_and_kd_no_underflow():
    torch.manual_seed(0)
    N, D, V = 64, 16, 128
    # Use a tiny grad_output (simulating huge denom like N=131072) to trigger fp16 underflow
    # if scale were applied before casting probs to fp16.
    tiny_go = torch.tensor(1e-4, dtype=torch.float32)

    x_f32 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    w_f32 = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, V, (N,), dtype=torch.long)

    loss_ref = losses.chunked_linear_cross_entropy(x_f32, w_f32, targets, chunk_size=32, backend="chunked")
    loss_ref.backward(tiny_go)

    x_f16 = x_f32.detach().to(torch.float16).requires_grad_(True)
    w_f16 = w_f32.detach().to(torch.float16).requires_grad_(True)
    loss_f16 = losses.chunked_linear_cross_entropy(x_f16, w_f16, targets, chunk_size=32, backend="chunked")
    loss_f16.backward(tiny_go)

    assert x_f16.grad is not None and w_f16.grad is not None
    assert torch.isfinite(x_f16.grad).all() and torch.isfinite(w_f16.grad).all()
    assert x_f16.grad.abs().max().item() > 0.0
    assert torch.allclose(x_f16.grad.float(), x_f32.grad, rtol=5e-2, atol=1e-5)

    # Chunked top-K KD in fp16 with tiny grad_output
    topk_idx = torch.randint(0, V, (N, 8), dtype=torch.long)
    topk_logits = torch.randn(N, 8, dtype=torch.float32)

    x_kd32 = x_f32.detach().clone().requires_grad_(True)
    w_kd32 = w_f32.detach().clone().requires_grad_(True)
    tot32, _, _ = losses.chunked_topk_kd_loss(
        x_kd32, w_kd32, topk_idx, topk_logits, targets=targets, temperature=2.0, alpha=0.7, chunk_size=32
    )
    tot32.backward(tiny_go)

    x_kd16 = x_f32.detach().to(torch.float16).requires_grad_(True)
    w_kd16 = w_f32.detach().to(torch.float16).requires_grad_(True)
    tot16, _, _ = losses.chunked_topk_kd_loss(
        x_kd16, w_kd16, topk_idx, topk_logits, targets=targets, temperature=2.0, alpha=0.7, chunk_size=32
    )
    tot16.backward(tiny_go)

    assert x_kd16.grad is not None and w_kd16.grad is not None
    assert torch.isfinite(x_kd16.grad).all() and torch.isfinite(w_kd16.grad).all()
    assert x_kd16.grad.abs().max().item() > 0.0
    assert torch.allclose(x_kd16.grad.float(), x_kd32.grad, rtol=5e-2, atol=1e-5)


def test_liger_and_cce_all_ignored_never_leak_nan_backward():
    N, D, V = 16, 8, 32
    x = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.bfloat16, requires_grad=True)
    all_ignored = torch.full((N,), -100, dtype=torch.long)

    def _nan_kernel(*args, **kwargs):
        raise AssertionError("underlying kernel must not be invoked on all-ignored batch")

    # Guarded CCE path
    with mock.patch.object(losses, "_cce_linear_ce", side_effect=_nan_kernel):
        loss_cce = losses._chunked_cut_cross_entropy(x, w, all_ignored, chunk_size=8, ignore_index=-100)
        assert loss_cce.item() == 0.0
        loss_cce.backward()
        assert x.grad is not None and torch.equal(x.grad, torch.zeros_like(x))
        assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))

    # Guarded CCE chunked path (chunk 0 all-ignored, chunk 1 valid)
    x.grad = None
    w.grad = None
    mixed_targets = torch.cat([torch.full((8,), -100, dtype=torch.long), torch.randint(0, V, (8,))])
    called_chunks = []

    def _fake_cce(x_c, w_c, t_c, ignore_index=-100, reduction="sum", impl="torch_compile"):
        assert (t_c != ignore_index).any(), "all-ignored chunk must be skipped before CCE"
        called_chunks.append(t_c.shape[0])
        return torch.nn.functional.cross_entropy(
            (x_c @ w_c.t()).float(), t_c, ignore_index=ignore_index, reduction=reduction
        )

    with mock.patch.object(losses, "_cce_linear_ce", side_effect=_fake_cce):
        loss_mixed = losses._chunked_cut_cross_entropy(x, w, mixed_targets, chunk_size=8, ignore_index=-100)
        loss_mixed.backward()
        assert called_chunks == [8]
        assert torch.isfinite(loss_mixed)
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    # Guarded Liger path (via explicit mode="liger" with mocked is_cuda)
    x2 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    with (
        mock.patch.object(losses, "_liger_flce", side_effect=_nan_kernel),
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
    ):
        loss_liger = losses.chunked_linear_cross_entropy(
            x2, w2, all_ignored, ignore_index=-100, backend="liger"
        )
        assert loss_liger.item() == 0.0
        loss_liger.backward()
        assert x2.grad is not None and torch.equal(x2.grad, torch.zeros_like(x2))
        assert w2.grad is not None and torch.equal(w2.grad, torch.zeros_like(w2))
