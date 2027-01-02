"""Comprehensive CPU-runnable parity, unit, AST, and mutant tests for WT-P2B (stage2-kd-v5).

Covers every item in the WT-P2B specification:
  1. P0-05: `--grad-checkpoint-mode` (`tail_loop`, `powlu`), `--ckpt-trigger-r`,
     `--ckpt-from-loop`, `--no-fp8`, safe signature/mode forwarding, B-6 LC-MoA guard.
  2. P0-13: Fail-closed `--resume` rejection of weights-only / missing optimizer ckpts.
  3. P0-14: `--engram-uni-lr-mult` resolution, selective `engram_uni.weight` freezing,
     and signature-guarded forwarding into `build_optimizer`.
  4. P1-04: Default frozen `engram_ema_zero_mean` in KD + opt-in `--kd-update-engram-ema`
     with pre-step EMA snapshot/restore on skipped steps (host + device-side).
  5. P1-05: `triton_kd` sm_120 register-pressure pruner (`dx_acc+dq_acc`, `dw_acc+dw2_acc`,
     `<= 255` regs/thr) + spill-free `num_warps=8` `(128, 128)` dw/fwd_dx configs.
  6. P1-06: `_triton_fused_topk_lse_kernel` early-exit + `FAST_LARGE_K` parity across
     ties, NaN, +/-inf, gold force-include, T!=1, plus peel-count speedup vs mutant.
  7. P1-07: `FLAG_LOGZ_FP32` + header `logz_temperature` (v1/v2/v3 compat), FP32 logZ
     precision vs FP16 mutant, manifest-less header temperature loading & mismatch guard,
     and host RAM cap (`SAFE_MAX_SEQS_PER_SHARD_K32`, `max_pending=1`, sub-shard split).
  8. P1-08: `--fp8` loop-extension warm-start AFTER deferred `load_state_dict` +
     `refresh_fp8_weights` call ordering mutant.
  9. P1-09: `compact_stride2=True` auto-wired into `train_kd` offline kwargs for stride=2.
 10. P1-11: Wave 4 #18 `skipped_steps_t` GPU counter (no 90% non-log skip blindspot),
     split Engram vs backbone grad clipping with folded `clip_coef` + post-step pop,
     and v5 Muon/Engram optimizer kwargs forwarding.
 11. P2 + Tier-A `triton_kd`: `w2v` `.to(wv_raw.dtype)` cast parity + AST check,
     exact FP64 reference parity for `online_fwd_dx` + Split-V + late-max/target mutants,
     multi-exit `online_fwd_dx` custom_op + opcheck + `torch.compile(aot_eager)`,
     and mocked CUDA dispatch verifying 0 dx launches + persistent dynamic dW (`CTR_ptr`).
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as config_mod
import extract_teacher_logits as etl
import logit_shards as ls
import model as model_mod
import optim as optim_mod
import train_kd
import triton_kd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_src(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _tiny_student_overrides(**extra):
    base = {
        "vocab_size": 128,
        "dim": 32,
        "d_emb": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "engram_core_layer_idx": 0,
        "default_num_loops": 2,
        "max_loops": 4,
        "max_trained_loops": 2,
        "max_seq_len": 32,
        "use_engram": True,
        "engram_version": 4,
        "engram_d_uni": 8,
        "engram_d_head": 4,
        "engram_2gram_primes": (17, 19),
        "engram_3gram_primes": (23,),
        "use_quad_rbf_head": False,
        "loop_mtp_weight": 0.0,
        "dispersion_loss_weight": 0.0,
    }
    base.update(extra)
    return base


class _TinyTeacher(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size, bias=False)
        self.config = SimpleNamespace(vocab_size=vocab_size)

    def forward(self, input_ids: torch.Tensor):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


def _make_kd_args(tmp_path: Path, **overrides) -> train_kd.argparse.Namespace:
    cli = [
        "--out-dir",
        str(tmp_path / "kd_out"),
        "--variant",
        "looped_engram_50m",
        "--synthetic",
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--no-compile",
        "--batch-size",
        "2",
        "--seq-len",
        "8",
        "--grad-accum",
        "1",
        "--max-steps",
        "2",
        "--log-every",
        "1",
        "--eval-every",
        "0",
        "--save-every",
        "0",
        "--val-batches",
        "0",
        "--top-k",
        "8",
        "--temperature",
        "1.0",
        "--alpha",
        "0.5",
        "--ce-chunk-size",
        "8",
        "--kd-backend",
        "chunked",
        "--ce-backend",
        "chunked",
        "--seed",
        "7",
    ]
    args = train_kd.parse_args(cli)
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


# ===========================================================================
# 1. P0-05: --grad-checkpoint-mode tail_loop/powlu, trigger_r/from_loop,
#    --no-fp8, and B-6 LC-MoA guard
# ===========================================================================


def test_p0_05_cli_flags_and_no_fp8():
    a = train_kd.parse_args(
        [
            "--grad-checkpoint-mode",
            "tail_loop",
            "--ckpt-trigger-r",
            "6",
            "--ckpt-from-loop",
            "2",
            "--fp8",
            "--no-fp8",
        ]
    )
    assert a.grad_checkpoint_mode == "tail_loop"
    assert a.ckpt_trigger_r == 6
    assert a.ckpt_from_loop == 2
    assert a.fp8 is False

    b = train_kd.parse_args(["--grad-checkpoint-mode", "powlu", "--no-fp8", "--fp8"])
    assert b.grad_checkpoint_mode == "powlu"
    assert b.ckpt_trigger_r == 4
    assert b.ckpt_from_loop == 3
    assert b.fp8 is True


def test_p0_05_configure_grad_ckpt_post_wt4a_and_base_compat():
    # Post-WT-4A model supporting native tail_loop(trigger_r, from_loop) and powlu.
    calls: list[tuple[str, dict]] = []

    class _PostWT4AModel(nn.Module):
        VALID_CKPT_MODES = ("none", "full", "loop", "attn", "mlp", "powlu", "tail_loop")

        def set_grad_checkpointing(
            self, mode: str, *, trigger_r: int = 4, from_loop: int = 3
        ) -> None:
            calls.append((mode, {"trigger_r": trigger_r, "from_loop": from_loop}))

    m_new = _PostWT4AModel()
    cfg_plain = SimpleNamespace(is_looped=True, use_lc_moa=False)
    info = train_kd._configure_grad_checkpointing(
        m_new, cfg_plain, "tail_loop", ckpt_trigger_r=5, ckpt_from_loop=3
    )
    assert info["effective_mode"] == "tail_loop"
    assert info["forwarded_kwargs"] == {"trigger_r": 5, "from_loop": 3}
    assert info["lc_moa_guarded"] is False
    assert calls[-1] == ("tail_loop", {"trigger_r": 5, "from_loop": 3})

    info_pow = train_kd._configure_grad_checkpointing(m_new, cfg_plain, "powlu")
    assert info_pow["effective_mode"] == "powlu"

    # Base 69565ad LoopedEngramLM (lacks tail_loop/powlu in VALID_CKPT_MODES & signature).
    cfg = config_mod.get_preset_config("looped_engram_50m", **_tiny_student_overrides())
    m_base = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        info_base = train_kd._configure_grad_checkpointing(
            m_base, cfg, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
        )
    if "tail_loop" not in getattr(m_base, "VALID_CKPT_MODES", ()):
        assert info_base["effective_mode"] == "loop"
        assert info_base["forwarded_kwargs"] == {}
        assert any("tail_loop" in str(w.message) for w in rec)
    info_base_pow = train_kd._configure_grad_checkpointing(m_base, cfg, "powlu")
    if "powlu" not in getattr(m_base, "VALID_CKPT_MODES", ()):
        assert info_base_pow["effective_mode"] in ("mlp", "none")


def test_p0_05_b6_lc_moa_guard_and_mutant():
    calls: list[tuple[str, dict]] = []

    class _PostWT4AModel(nn.Module):
        VALID_CKPT_MODES = ("none", "full", "loop", "tail_loop")

        def set_grad_checkpointing(
            self, mode: str, *, trigger_r: int = 4, from_loop: int = 3
        ) -> None:
            calls.append((mode, {"trigger_r": trigger_r, "from_loop": from_loop}))

    m = _PostWT4AModel()
    # B-6 guard MUST fire when use_lc_moa=True and from_loop > 3 -> fallback 2.
    cfg_moa = SimpleNamespace(is_looped=True, use_lc_moa=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        info_clamped = train_kd._configure_grad_checkpointing(
            m, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=4
        )
    assert info_clamped["lc_moa_guarded"] is True
    assert info_clamped["from_loop"] == 2
    assert calls[-1] == ("tail_loop", {"trigger_r": 4, "from_loop": 2})
    assert any("LC-MoA" in str(w.message) for w in rec)

    # from_loop == 3 is safe (<= 3): must NOT clamp.
    info_ok = train_kd._configure_grad_checkpointing(
        m, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert info_ok["lc_moa_guarded"] is False
    assert info_ok["from_loop"] == 3
    assert calls[-1] == ("tail_loop", {"trigger_r": 4, "from_loop": 3})

    # Control: use_lc_moa=False permits from_loop == 4.
    cfg_nomoa = SimpleNamespace(is_looped=True, use_lc_moa=False)
    info_nomoa = train_kd._configure_grad_checkpointing(
        m, cfg_nomoa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=4
    )
    assert info_nomoa["lc_moa_guarded"] is False
    assert info_nomoa["from_loop"] == 4
    assert calls[-1] == ("tail_loop", {"trigger_r": 4, "from_loop": 4})


# ===========================================================================
# 2. P0-13: Fail-closed --resume on weights-only / missing optimizer ckpt
# ===========================================================================


def test_p0_13_resume_rejects_weights_only_and_missing_opt_state(tmp_path: Path):
    ov = _tiny_student_overrides()
    cfg = config_mod.get_preset_config("looped_engram_50m", **ov)
    stu = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])

    # Case 1: weights_only_checkpoint=True (even if optimizer_state_dict is a dict).
    ckpt_wo = tmp_path / "weights_only.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": stu.state_dict(),
            "weights_only_checkpoint": True,
            "optimizer_state_dict": {},
            "step": 1,
            "tokens_seen": 16,
        },
        ckpt_wo,
    )
    args_wo = _make_kd_args(tmp_path, resume=str(ckpt_wo), max_steps=2)
    with pytest.raises(ValueError, match="weights-only"):
        train_kd.train_kd(args_wo, teacher_model=teacher, student_overrides=ov)

    # Case 2: missing / non-dict optimizer_state_dict (no flag).
    ckpt_no_opt = tmp_path / "no_opt.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": stu.state_dict(),
            "optimizer_state_dict": None,
            "step": 1,
            "tokens_seen": 16,
        },
        ckpt_no_opt,
    )
    args_no_opt = _make_kd_args(tmp_path, resume=str(ckpt_no_opt), max_steps=2)
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        train_kd.train_kd(args_no_opt, teacher_model=teacher, student_overrides=ov)

    # Control: --student-ckpt on the SAME weights-only checkpoint succeeds!
    args_warm = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "warm_ok"),
        student_ckpt=str(ckpt_wo),
        max_steps=1,
    )
    res = train_kd.train_kd(args_warm, teacher_model=teacher, student_overrides=ov)
    assert res["steps"] == 1


# ===========================================================================
# 3. P0-14: --engram-uni-lr-mult resolution, selective freeze & forwarding
# ===========================================================================


def test_p0_14_resolve_engram_uni_lr_mult_cases():
    f = train_kd._resolve_engram_uni_lr_mult
    assert f(0.0, None) == 0.0
    assert f(0.05, None) == pytest.approx(0.05)
    assert f(0.5, None) == pytest.approx(0.5)
    assert f(1.0, None) == 1.0
    assert f(3.0, None) == 1.0
    assert f(5.0, None) == 1.0
    # Explicit overrides win over engram_lr_mult.
    assert f(0.0, 1.0) == 1.0
    assert f(3.0, 0.0) == 0.0
    assert f(3.0, 0.25) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        f(1.0, -0.1)
    with pytest.raises(ValueError):
        f(1.0, float("nan"))


def test_p0_14_selective_freeze_and_build_optimizer_forwarding(tmp_path: Path):
    ov = _tiny_student_overrides(engram_split_uni_optim=True)
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])

    captured: list[dict] = []
    real_build_opt = optim_mod.build_optimizer

    def _spy_build_opt(model, *args, engram_uni_lr_mult=None, **kwargs):
        uni_rg = model.engram_table.engram_uni.weight.requires_grad
        other_rg = [
            p.requires_grad
            for n, p in model.engram_table.named_parameters()
            if n != "engram_uni.weight"
        ]
        captured.append(
            {
                "engram_uni_lr_mult": engram_uni_lr_mult,
                "uni_requires_grad": uni_rg,
                "other_requires_grad": other_rg,
            }
        )
        return real_build_opt(model, *args, **kwargs)

    # Case A: engram_lr_mult=0.0, engram_uni_lr_mult=1.0 -> keep uni unfrozen, freeze hash!
    with patch.object(train_kd, "build_optimizer", _spy_build_opt):
        args_a = _make_kd_args(
            tmp_path,
            out_dir=str(tmp_path / "p014_a"),
            engram_lr_mult=0.0,
            engram_uni_lr_mult=1.0,
            max_steps=1,
        )
        train_kd.train_kd(args_a, teacher_model=teacher, student_overrides=ov)
    assert captured[-1]["engram_uni_lr_mult"] == 1.0
    assert captured[-1]["uni_requires_grad"] is True
    assert captured[-1]["other_requires_grad"] and not any(captured[-1]["other_requires_grad"])

    # Case B: engram_lr_mult=3.0, engram_uni_lr_mult=0.0 -> freeze uni ONLY, keep hash!
    with patch.object(train_kd, "build_optimizer", _spy_build_opt):
        args_b = _make_kd_args(
            tmp_path,
            out_dir=str(tmp_path / "p014_b"),
            engram_lr_mult=3.0,
            engram_uni_lr_mult=0.0,
            max_steps=1,
        )
        train_kd.train_kd(args_b, teacher_model=teacher, student_overrides=ov)
    assert captured[-1]["engram_uni_lr_mult"] == 0.0
    assert captured[-1]["uni_requires_grad"] is False
    assert captured[-1]["other_requires_grad"] and all(captured[-1]["other_requires_grad"])

    # Case C: engram_lr_mult=0.0, engram_uni_lr_mult=None -> freeze BOTH.
    with patch.object(train_kd, "build_optimizer", _spy_build_opt):
        args_c = _make_kd_args(
            tmp_path,
            out_dir=str(tmp_path / "p014_c"),
            engram_lr_mult=0.0,
            engram_uni_lr_mult=None,
            max_steps=1,
        )
        train_kd.train_kd(args_c, teacher_model=teacher, student_overrides=ov)
    assert captured[-1]["engram_uni_lr_mult"] == 0.0
    assert captured[-1]["uni_requires_grad"] is False
    assert captured[-1]["other_requires_grad"] and not any(captured[-1]["other_requires_grad"])

    # Case D: base optim.build_optimizer (without engram_uni_lr_mult kwarg) runs cleanly.
    args_d = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "p014_d"),
        engram_lr_mult=0.0,
        engram_uni_lr_mult=1.0,
        max_steps=1,
    )
    res_d = train_kd.train_kd(args_d, teacher_model=teacher, student_overrides=ov)
    assert res_d["steps"] == 1


# ===========================================================================
# 4. P1-04: Freeze engram_ema_zero_mean by default + opt-in snapshot/restore
# ===========================================================================


def test_p1_04_engram_ema_frozen_by_default_and_opt_in_updates(tmp_path: Path):
    ov = _tiny_student_overrides(engram_ema_zero_mean=True)
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])

    # Default: frozen EMA -> ema_steps remains 0.0 after training.
    args_def = _make_kd_args(tmp_path, out_dir=str(tmp_path / "ema_frozen"), max_steps=2)
    res_def = train_kd.train_kd(args_def, teacher_model=teacher, student_overrides=ov)
    sd_def = torch.load(res_def["final_checkpoint"], map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert float(sd_def["engram_table.ema_steps"]) == 0.0
    assert torch.all(sd_def["engram_table.ema_mean_uni"] == 0.0)
    assert torch.all(sd_def["engram_table.ema_mean_hash"] == 0.0)

    # Opt-in: --kd-update-engram-ema -> ema_steps advances!
    args_opt = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "ema_active"),
        kd_update_engram_ema=True,
        max_steps=2,
    )
    res_opt = train_kd.train_kd(args_opt, teacher_model=teacher, student_overrides=ov)
    sd_opt = torch.load(res_opt["final_checkpoint"], map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert float(sd_opt["engram_table.ema_steps"]) >= 2.0


def test_p1_04_engram_ema_snapshot_restore_on_skipped_step(tmp_path: Path):
    ov = _tiny_student_overrides(engram_ema_zero_mean=True)
    cfg = config_mod.get_preset_config("looped_engram_50m", **ov)
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    m.train()
    m.engram_table.set_ema_update_active(True)

    # Advance 1 clean step so EMA buffers are non-zero.
    x = torch.randint(0, ov["vocab_size"], (2, 8))
    _ = m(x, targets=None, return_logits=False, return_final_hidden=True)
    snap = train_kd._snapshot_engram_ema_buffers(m)
    assert snap is not None
    steps_before = float(m.engram_table.ema_steps)
    assert steps_before > 0.0

    # Mutate EMA buffers with another forward pass, then test skip_mask=False vs True.
    _ = m(x, targets=None, return_logits=False, return_final_hidden=True)
    assert float(m.engram_table.ema_steps) > steps_before
    # Device-side skip_mask=False keeps updated values.
    train_kd._restore_engram_ema_buffers(m, snap, skip_mask=torch.tensor(False))
    assert float(m.engram_table.ema_steps) > steps_before
    # Device-side skip_mask=True restores exact pre-step snapshot.
    train_kd._restore_engram_ema_buffers(m, snap, skip_mask=torch.tensor(True))
    assert torch.equal(m.engram_table.ema_steps, snap[2])
    assert torch.equal(m.engram_table.ema_mean_uni, snap[0])
    assert torch.equal(m.engram_table.ema_mean_hash, snap[1])

    # E2E: NaN injected on non-log step 2 with --kd-update-engram-ema must restore EMA!
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])
    step_counter = {"n": 0}
    real_build_model = train_kd.build_model

    def _hooked_build_model(*args, **kwargs):
        stu = real_build_model(*args, **kwargs)
        p0 = stu.tok_emb.weight

        def _nan_on_step2(grad):
            step_counter["n"] += 1
            if step_counter["n"] == 2:
                return torch.full_like(grad, float("nan"))
            return grad

        p0.register_hook(_nan_on_step2)
        return stu

    with patch.object(train_kd, "build_model", _hooked_build_model):
        args_skip = _make_kd_args(
            tmp_path,
            out_dir=str(tmp_path / "ema_skip_e2e"),
            kd_update_engram_ema=True,
            max_steps=3,
            log_every=10,  # step 2 is a non-log step!
        )
        res = train_kd.train_kd(args_skip, teacher_model=teacher, student_overrides=ov)
    sd = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert res["skipped_steps"] == 1
    # 3 total steps, 1 skipped -> only 2 steps of EMA updates should persist!
    assert float(sd["engram_table.ema_steps"]) == pytest.approx(2.0)


# ===========================================================================
# 5. P1-05: triton_kd register-pressure pruner + w=8 (128,128) dw configs
# ===========================================================================


def test_p1_05_register_pressure_pruner_exact_sm120_math():
    # Exact sm_120 register figures from pti-1 audit:
    # (128,128,w=4,d_pad=64,has_quad=True): acc=(16384+16384)/128=256, op=(2*256*64*0.5)/128=128 -> total=384
    assert triton_kd._estimate_kd_acc_regs(
        128, 128, 4, d_pad=64, is_dw=False, has_quad=True
    ) == pytest.approx(256.0)
    assert triton_kd._estimate_kd_total_regs(
        128, 128, 4, d_pad=64, is_dw=False, has_quad=True
    ) == pytest.approx(384.0)
    # (128,256,w=8,d_pad=64,has_quad=True) dx: acc=(32768+16384)/256=192, op=(2*384*64*0.5)/256=96 -> total=288
    assert triton_kd._estimate_kd_total_regs(
        128, 256, 8, d_pad=64, is_dw=False, has_quad=True
    ) == pytest.approx(288.0)
    # (256,128,w=8,d_pad=64,has_quad=True) dw: acc=(32768+16384)/256=192... wait:
    # for dw (BV=256, BN=128, w=8, d_pad=64, has_quad=True): acc=(32768+32768)/256=256, op=96 -> total=352
    assert triton_kd._estimate_kd_total_regs(
        128, 256, 8, d_pad=64, is_dw=True, has_quad=True, fuse_dw2=True
    ) == pytest.approx(352.0)
    # (64,64,w=4,d_pad=128,has_quad=True): acc=(4096+16384)/128=160, op=(2*128*128*0.5)/128=128 -> total=288
    assert triton_kd._estimate_kd_total_regs(
        64, 64, 4, d_pad=128, is_dw=True, has_quad=True, fuse_dw2=True
    ) == pytest.approx(288.0)
    # Spill-free w=8 (128,128,d_pad=64,has_quad=True): acc=(16384+16384)/256=128, op=64 -> total=192 <= 255!
    assert triton_kd._estimate_kd_acc_regs(
        128, 128, 8, d_pad=64, is_dw=True, has_quad=True, fuse_dw2=True
    ) == pytest.approx(128.0)
    assert triton_kd._estimate_kd_total_regs(
        128, 128, 8, d_pad=64, is_dw=True, has_quad=True, fuse_dw2=True
    ) == pytest.approx(192.0)

    # Mock Triton Configs and verify _prune_kd_configs drops all spilling configs
    # and retains spill-free (128,128,w=8) & (64,64,w=8).
    def _mk_cfg(bn, bv, w, st=2):
        return SimpleNamespace(
            kwargs={"BLOCK_N": bn, "BLOCK_V": bv}, num_warps=w, num_stages=st
        )

    cfgs = [
        _mk_cfg(128, 128, 4, 2),  # 384 regs -> PRUNE
        _mk_cfg(128, 256, 8, 2),  # 288 dx / 352 dw -> PRUNE
        _mk_cfg(64, 64, 4, 2),    # 192 regs at D=64 -> KEEP at D=64, PRUNE at D=128 (288 regs)
        _mk_cfg(128, 128, 8, 2),  # 192 regs at D=64 -> KEEP at D=64!
        _mk_cfg(64, 64, 8, 2),    # 96 regs at D=64, 144 regs at D=128 -> KEEP
    ]
    kept_64 = triton_kd._prune_kd_configs(
        cfgs,
        d_pad=64,
        elem_bytes=2,
        is_dw=True,
        has_quad=True,
        fuse_dw2=True,
        device_smem_limit=99 * 1024,
    )
    kept_keys_64 = {(c.kwargs["BLOCK_N"], c.kwargs["BLOCK_V"], c.num_warps) for c in kept_64}
    assert (128, 128, 4) not in kept_keys_64
    assert (128, 256, 8) not in kept_keys_64
    assert (128, 128, 8) in kept_keys_64
    assert (64, 64, 8) in kept_keys_64

    kept_128 = triton_kd._prune_kd_configs(
        cfgs,
        d_pad=128,
        elem_bytes=2,
        is_dw=True,
        has_quad=True,
        fuse_dw2=True,
        device_smem_limit=99 * 1024,
    )
    kept_keys_128 = {(c.kwargs["BLOCK_N"], c.kwargs["BLOCK_V"], c.num_warps) for c in kept_128}
    assert (64, 64, 4) not in kept_keys_128
    assert (64, 64, 8) in kept_keys_128

    # Source check: w=8 (128, 128) configs exist in both _KD_FWD_DX_CONFIGS and _KD_DW_CONFIGS,
    # and _prune_kd_fwd / _prune_kd_fwd_dx / _prune_kd_dw are wired in triton_kd.py.
    src = _read_src("triton_kd.py")
    assert "_prune_kd_fwd_dx" in src and "_prune_kd_dw" in src and "_prune_kd_fwd" in src
    dw_idx = src.index("_KD_DW_CONFIGS = [")
    dw_end = src.index("\n    ]", dw_idx)
    dw_block = src[dw_idx:dw_end]
    assert '{"BLOCK_V": 128, "BLOCK_N": 128}, num_warps=8' in dw_block


# ===========================================================================
# 6. P1-06: _triton_fused_topk_lse_kernel early-exit + FAST_LARGE_K parity
# ===========================================================================


@pytest.mark.parametrize("k", [1, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("temp", [1.0, 2.0, 0.5])
def test_p1_06_early_exit_exact_parity_ties_nan_inf_gold(k: int, temp: float):
    torch.manual_seed(100 + k)
    V = 300
    rows = [
        torch.randn(V),  # random normal
        torch.full((V,), 3.5),  # all-equal ties across tiles
        torch.tensor([0.0, -0.0] * (V // 2), dtype=torch.float32),  # +/-0 ties
        torch.full((V,), float("-inf")),  # all -inf
    ]
    # Boundary tie across tile boundary (block_v=64).
    r_tie = torch.linspace(-5.0, 1.0, V)
    r_tie[[5, 63, 64, 128, 250]] = 10.0
    rows.append(r_tie)
    # Single NaN late tile + >K NaNs spanning tiles + +inf + mix.
    r_nan1 = torch.randn(V)
    r_nan1[270] = float("nan")
    rows.append(r_nan1)
    r_nank = torch.randn(V)
    for idx in range(0, min(V, (k + 5) * 3), 3):
        r_nank[idx] = float("nan")
    rows.append(r_nank)
    r_inf = torch.randn(V)
    r_inf[[10, 150]] = float("inf")
    r_inf[200] = float("-inf")
    rows.append(r_inf)

    logits = torch.stack(rows, dim=0)
    targets = torch.tensor([0, 299, 127, 5, 250, 13, 2, -100], dtype=torch.long)
    inv_t = 1.0 / temp

    idx_ee, lp_ee, lse1_ee, lset_ee, _ = etl.fused_topk_lse_early_exit_ref(
        logits,
        k,
        block_v=64,
        inv_temperature=inv_t,
        targets=targets,
        force_include_gold=True,
    )
    idx_ref, lp_ref, lse1_ref, lset_ref = etl.fused_topk_lse_1pass_ref(
        logits,
        k,
        inv_temperature=inv_t,
        targets=targets,
        force_include_gold=True,
    )
    assert torch.equal(idx_ee, idx_ref), f"idx mismatch for k={k}, T={temp}"
    # Compare logprobs with equal_nan=True and <=1 ULP fp16 tolerance for online LSE rounding.
    nan_match = torch.isnan(lp_ee) == torch.isnan(lp_ref)
    assert nan_match.all()
    fin = torch.isfinite(lp_ee) & torch.isfinite(lp_ref)
    if fin.any():
        assert (lp_ee[fin].float() - lp_ref[fin].float()).abs().max().item() <= 1e-2
    inf_match = torch.isinf(lp_ee) == torch.isinf(lp_ref)
    assert inf_match.all()
    # Compare lse1 & lset.
    assert (torch.isnan(lse1_ee) == torch.isnan(lse1_ref)).all()
    fin1 = torch.isfinite(lse1_ee) & torch.isfinite(lse1_ref)
    if fin1.any():
        assert torch.allclose(lse1_ee[fin1], lse1_ref[fin1], atol=1e-4, rtol=1e-4)
    if abs(inv_t - 1.0) > 1e-6:
        assert lset_ee is not None and lset_ref is not None
        assert (torch.isnan(lset_ee) == torch.isnan(lset_ref)).all()
        fint = torch.isfinite(lset_ee) & torch.isfinite(lset_ref)
        if fint.any():
            assert torch.allclose(lset_ee[fint], lset_ref[fint], atol=1e-4, rtol=1e-4)


def test_p1_06_early_exit_peel_reduction_vs_mutant_and_ast():
    torch.manual_seed(42)
    logits = torch.randn(8, 4096)
    idx_fast, lp_fast, lse1_fast, lset_fast, stats_fast = etl.fused_topk_lse_early_exit_ref(
        logits, 32, block_v=256, inv_temperature=0.5, fast_large_k=True
    )
    idx_mut, lp_mut, lse1_mut, lset_mut, stats_mut = etl.fused_topk_lse_early_exit_ref(
        logits, 32, block_v=256, inv_temperature=0.5, disable_early_exit_mutant=True
    )
    assert torch.equal(idx_fast, idx_mut)
    assert torch.equal(lp_fast, lp_mut)
    assert torch.equal(lse1_fast, lse1_mut)
    assert lset_fast is not None and lset_mut is not None and torch.equal(lset_fast, lset_mut)
    # Early-exit + FAST_LARGE_K must slash peel iterations by >4x vs fixed K*qualifying_tiles.
    assert stats_fast["total_peels"] < 0.25 * stats_mut["total_peels"], (
        f"expected >4x peel reduction, got fast={stats_fast} vs mut={stats_mut}"
    )

    # AST hygiene check on _triton_fused_topk_lse_kernel: FAST_LARGE_K, while loop, zero break/continue/return in loops.
    src = _read_src("extract_teacher_logits.py")
    tree = ast.parse(src)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_triton_fused_topk_lse_kernel"
    )
    arg_names = [a.arg for a in fn.args.args]
    assert "FAST_LARGE_K" in arg_names
    fn_src = ast.unparse(fn)
    assert "keep_peeling" in fn_src and "while " in fn_src and "nan_tile > 0.0" in fn_src
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.While)):
            for child in ast.walk(node):
                assert not isinstance(child, (ast.Break, ast.Continue, ast.Return))


# ===========================================================================
# 7. P1-07: FLAG_LOGZ_FP32 + header logz_temperature + host RAM cap
# ===========================================================================


def test_p1_07_v1_v2_v3_shard_roundtrip_and_fp32_logz_precision(tmp_path: Path):
    torch.manual_seed(9)
    N, T, K = 4, 8, 8
    V = 128
    tokens = torch.randint(0, V, (N, T), dtype=torch.int32)
    targets = torch.randint(0, V, (N, T), dtype=torch.int32)
    topk_idx = torch.randint(0, V, (N, T, K), dtype=torch.int32)
    topk_lp = -torch.rand(N, T, K, dtype=torch.float32) * 3.0
    # Construct high-precision logZ values around 12.34567 where FP16 loses ~4e-3 ULP!
    logz_exact = 12.3456789 + torch.linspace(0.0, 0.004, N * T, dtype=torch.float32).view(N, T)

    # v1 (no logz)
    p_v1 = tmp_path / "v1.logits.zst"
    ls.write_logit_shard(
        p_v1,
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        vocab_size=V,
        teacher="t",
    )
    h1 = ls.read_logit_shard_header(p_v1)
    assert h1.version == 1 and not h1.has_logz and not h1.logz_fp32 and h1.logz_temperature is None
    d1 = ls.read_logit_shard(p_v1)
    assert d1.topk_logz is None

    # v2 (fp16 logz + header logz_temperature)
    p_v2 = tmp_path / "v2.logits.zst"
    ls.write_logit_shard(
        p_v2,
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        topk_logz=logz_exact,
        logz_fp32=False,
        logz_temperature=2.0,
        vocab_size=V,
        teacher="t",
    )
    h2 = ls.read_logit_shard_header(p_v2)
    assert h2.version == 2 and h2.has_logz and not h2.logz_fp32
    assert h2.logz_temperature == pytest.approx(2.0)
    d2 = ls.read_logit_shard(p_v2)
    assert d2.topk_logz is not None and d2.topk_logz.dtype == np.float16
    fp16_err = float((torch.from_numpy(np.array(d2.topk_logz, copy=True)).float() - logz_exact).abs().max())
    assert fp16_err > 1e-3, "expected measurable FP16 ULP error around 12.345"

    # v3 (FLAG_LOGZ_FP32 + header logz_temperature)
    v3_dir = tmp_path / "v3_shards"
    v3_dir.mkdir()
    p_v3 = v3_dir / "shard_000.logits.zst"
    ls.write_logit_shard(
        p_v3,
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        topk_logz=logz_exact,
        logz_fp32=True,
        logz_temperature=2.0,
        vocab_size=V,
        teacher="t",
    )
    h3 = ls.read_logit_shard_header(p_v3)
    assert h3.version == 3 and h3.has_logz and h3.logz_fp32
    assert bool(h3.flags & ls.FLAG_LOGZ_FP32)
    assert h3.logz_temperature == pytest.approx(2.0)
    d3 = ls.read_logit_shard(p_v3)
    assert d3.topk_logz is not None and d3.topk_logz.dtype == np.float32
    fp32_err = float((torch.from_numpy(np.array(d3.topk_logz, copy=True)) - logz_exact).abs().max())
    assert fp32_err == 0.0, f"expected exact FP32 round-trip, got {fp32_err}"

    # Verify _ShardChunkReader, OfflineLogitShardDataset, and InterleavedLogitShardStream
    # all preserve FP32 logZ and header logz_temperature WITHOUT manifest.json!
    ds = ls.OfflineLogitShardDataset(v3_dir, seq_len=T, batch_size=2, return_logz=True)
    assert ds.logz_temperature == pytest.approx(2.0)
    batch = ds.next_batch()
    assert len(batch) == 6 and batch[5].dtype == torch.float32
    assert torch.allclose(batch[5], logz_exact[:2], atol=0.0)
    ds.close()

    # Duplicate a second shard to exercise InterleavedLogitShardStream.
    p_v3_b = v3_dir / "shard_001.logits.zst"
    ls.write_logit_shard(
        p_v3_b,
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        topk_logz=logz_exact,
        logz_fp32=True,
        logz_temperature=2.0,
        vocab_size=V,
        teacher="t",
    )
    il = ls.InterleavedLogitShardStream(
        v3_dir, seq_len=T, batch_size=2, interleave_shards=2, return_logz=True
    )
    assert il.logz_temperature == pytest.approx(2.0)
    il_batch = il.next_batch()
    assert len(il_batch) == 6 and il_batch[5].dtype == torch.float32
    il.close()

    # Manifest-less train_kd at T=2.0 uses header logz_temperature=2.0 without clamping!
    ov = _tiny_student_overrides(vocab_size=V)
    args_t2 = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "kd_v3_nomanifest"),
        synthetic=False,
        teacher_logits_dir=str(v3_dir),
        temperature=2.0,
        top_k=K,
        max_steps=1,
    )
    res_t2 = train_kd.train_kd(args_t2, teacher_model=None, student_overrides=ov)
    assert res_t2["steps"] == 1
    assert args_t2.temperature == pytest.approx(2.0)

    # Mismatch guard: conflicting manifest.json logz_temperature must fail closed!
    (v3_dir / "manifest.json").write_text(
        json.dumps({"logz_temperature": 3.0, "shards": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="logz_temperature"):
        ls.OfflineLogitShardDataset(v3_dir, seq_len=T, batch_size=2, return_logz=True)
    (v3_dir / "manifest.json").unlink()

    # Cross-shard header logz_temperature mismatch must fail closed!
    ls.write_logit_shard(
        p_v3_b,
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        topk_logz=logz_exact,
        logz_fp32=True,
        logz_temperature=1.5,
        vocab_size=V,
        teacher="t",
    )
    # InterleavedLogitShardStream opens both shards upfront and fails immediately.
    with pytest.raises(ValueError, match="logz_temperature"):
        ls.InterleavedLogitShardStream(
            v3_dir, seq_len=T, batch_size=2, interleave_shards=2, return_logz=True
        )
    # OfflineLogitShardDataset fails closed as soon as the mismatched shard is loaded.
    ds_bad = ls.OfflineLogitShardDataset(
        v3_dir, seq_len=T, batch_size=2, prefetch_batches=0, shuffle_shards=False, return_logz=True
    )
    try:
        with pytest.raises(ValueError, match="logz_temperature"):
            for _ in range(4):
                ds_bad.next_batch()
    finally:
        ds_bad.close()


def test_p1_07_ram_cap_guard_and_max_seqs_per_shard_split(tmp_path: Path):
    # Guard triggers when top_k >= 32 and stride == 1 and max_seqs_per_shard unset or > 12288.
    cap, pend, msg1 = etl._resolve_extraction_ram_limits(
        top_k=32, stride=1, seq_len=1024, max_seqs_per_shard=0, max_pending=2
    )
    assert cap == 0 and pend == 1 and msg1 is not None

    cap2, pend2, msg2 = etl._resolve_extraction_ram_limits(
        top_k=32, stride=1, seq_len=1024, max_seqs_per_shard=20000, max_pending=3
    )
    assert cap2 == 20000 and pend2 == 1 and msg2 is not None

    # Safe cap (<= 12288) keeps max_pending untouched without warning.
    cap3, pend3, msg3 = etl._resolve_extraction_ram_limits(
        top_k=32, stride=1, seq_len=1024, max_seqs_per_shard=12288, max_pending=2
    )
    assert cap3 == 12288 and pend3 == 2 and msg3 is None

    # Stride=2 or K<32 keeps max_pending untouched.
    _, pend_s2, msg_s2 = etl._resolve_extraction_ram_limits(
        top_k=32, stride=2, seq_len=1024, max_seqs_per_shard=0, max_pending=2
    )
    _, pend_k8, msg_k8 = etl._resolve_extraction_ram_limits(
        top_k=8, stride=1, seq_len=1024, max_seqs_per_shard=0, max_pending=2
    )
    assert pend_s2 == 2 and msg_s2 is None and pend_k8 == 2 and msg_k8 is None

    # End-to-end extract_shards with K=32, T=2.0, max_seqs_per_shard=3:
    # must auto-enable logz_fp32 (v3) and split 7 seqs into 3 sub-shards (3, 3, 1).
    V = 64
    seq_len = 8
    in_dir = tmp_path / "bins"
    out_dir = tmp_path / "ext_out"
    in_dir.mkdir()
    import numpy as np

    toks = np.random.RandomState(0).randint(0, V, size=7 * (seq_len + 1), dtype=np.uint32)
    in_shard = in_dir / "train_000.bin"
    in_shard.write_bytes(toks.tobytes())
    teacher = _TinyTeacher(vocab_size=V, hidden=16)
    extractor = etl.HFChunkedExtractor(
        teacher,
        device=torch.device("cpu"),
        teacher_dtype="fp32",
        lm_head_chunk_size=16,
    )

    summary = etl.extract_shards(
        extractor=extractor,
        input_shards=[in_shard],
        out_dir=out_dir,
        teacher="tiny-teacher",
        vocab_size=V,
        seq_len=seq_len,
        top_k=32,
        stride=1,
        batch_size=2,
        store_logz=True,
        logz_temperature=2.0,
        max_seqs_per_shard=3,
    )
    assert summary["written_shards"] == 3
    out_shards = sorted(out_dir.glob("*.logits.zst"))
    assert [p.name for p in out_shards] == [
        "train_000_p000.logits.zst",
        "train_000_p001.logits.zst",
        "train_000_p002.logits.zst",
    ]
    counts = []
    for p in out_shards:
        hdr = ls.read_logit_shard_header(p)
        assert hdr.version == 3 and hdr.logz_fp32 is True
        assert hdr.logz_temperature == pytest.approx(2.0)
        counts.append(hdr.num_seqs)
    assert counts == [3, 3, 1]


# ===========================================================================
# 8. P1-08: --fp8 loop-extension warm-start AFTER deferred load_state_dict
# ===========================================================================


def test_p1_08_fp8_loop_extension_warm_start_after_deferred_load(tmp_path: Path):
    ov = _tiny_student_overrides(default_num_loops=2, max_trained_loops=2, max_loops=4)
    cfg = config_mod.get_preset_config("looped_engram_50m", **ov)
    stu_init = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    with torch.no_grad():
        stu_init.loop_step_emb.weight[1].fill_(7.5)
        stu_init.loop_attn_scales[1].fill_(1.75)
        stu_init.loop_ffn_scales[1].fill_(1.25)
        # Untrained slots carry obvious sentinel values that MUST be overwritten by warm-start!
        stu_init.loop_step_emb.weight[2:].fill_(-99.0)
        stu_init.loop_attn_scales[2:].fill_(-99.0)
        stu_init.loop_ffn_scales[2:].fill_(-99.0)

    ckpt_path = tmp_path / "stage1_r2.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": stu_init.state_dict(),
            "step": 10,
            "tokens_seen": 100,
        },
        ckpt_path,
    )

    events: list[str] = []
    orig_warm = train_kd._warm_start_extended_loop_slots

    def _spy_apply_fp8(model, **kwargs):
        events.append("apply_fp8")
        return {"converted": 1, "skipped": 0}

    def _spy_refresh_fp8(model):
        events.append("refresh_fp8")
        return 1

    def _spy_warm(student, c, lmax):
        # At warm-start time, slot 1 must ALREADY equal 7.5 (i.e. deferred load happened first!).
        assert torch.allclose(
            student.loop_step_emb.weight[1],
            torch.full_like(student.loop_step_emb.weight[1], 7.5),
        )
        events.append("warm_start")
        return orig_warm(student, c, lmax)

    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])
    args = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "fp8_ext"),
        student_ckpt=str(ckpt_path),
        fp8=True,
        min_loops=4,
        max_loops=4,
        lr=0.0,  # zero LR so saved final weights directly reflect warm-start values!
        muon_lr=0.0,
        max_steps=1,
    )
    with (
        patch.object(train_kd, "apply_fp8_training", _spy_apply_fp8),
        patch.object(train_kd, "refresh_fp8_weights", _spy_refresh_fp8),
        patch.object(train_kd, "_warm_start_extended_loop_slots", _spy_warm),
    ):
        res = train_kd.train_kd(args, teacher_model=teacher, student_overrides=ov)

    # Order MUST be: apply_fp8 -> refresh_fp8 (after load) -> warm_start -> refresh_fp8 (after warm-start)!
    assert events[:4] == ["apply_fp8", "refresh_fp8", "warm_start", "refresh_fp8"], (
        f"unexpected FP8 warm-start event order: {events}"
    )
    sd_final = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert torch.allclose(sd_final["loop_step_emb.weight"][2], torch.full_like(sd_final["loop_step_emb.weight"][2], 7.5))
    assert torch.allclose(sd_final["loop_step_emb.weight"][3], torch.full_like(sd_final["loop_step_emb.weight"][3], 7.5))
    assert torch.allclose(sd_final["loop_attn_scales"][2], torch.full_like(sd_final["loop_attn_scales"][2], 1.75))
    assert torch.allclose(sd_final["loop_ffn_scales"][3], torch.full_like(sd_final["loop_ffn_scales"][3], 1.25))


# ===========================================================================
# 9. P1-09: compact_stride2=True auto-wired for stride=2 offline shards
# ===========================================================================


def test_p1_09_train_kd_passes_compact_stride2_for_stride2_shards(tmp_path: Path):
    torch.manual_seed(13)
    V, N, T, K = 128, 4, 8, 8
    tokens = torch.randint(0, V, (N, T), dtype=torch.int32)
    targets = torch.randint(0, V, (N, T), dtype=torch.int32)
    topk_idx = torch.randint(0, V, (N, T // 2, K), dtype=torch.int32)
    topk_lp = -torch.rand(N, T // 2, K, dtype=torch.float32) * 2.0

    s2_dir = tmp_path / "stride2_shards"
    s2_dir.mkdir()
    ls.write_logit_shard(
        s2_dir / "shard_000.logits.zst",
        input_ids=tokens,
        topk_ids=topk_idx,
        topk_logprobs=topk_lp,
        target_ids=targets,
        stride=2,
        vocab_size=V,
        teacher="t",
    )

    seen_kwargs: list[dict] = []
    real_ds_cls = ls.OfflineLogitShardDataset

    class _SpyDS(real_ds_cls):
        @functools.wraps(real_ds_cls.__init__)
        def __init__(self, *a, **kw):
            seen_kwargs.append(dict(kw))
            super().__init__(*a, **kw)

    ov = _tiny_student_overrides(vocab_size=V)
    args_s2 = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "kd_s2"),
        synthetic=False,
        teacher_logits_dir=str(s2_dir),
        temperature=1.0,
        top_k=K,
        max_steps=2,
    )
    with patch.object(train_kd, "OfflineLogitShardDataset", _SpyDS):
        res_s2 = train_kd.train_kd(args_s2, teacher_model=None, student_overrides=ov)
    assert seen_kwargs and seen_kwargs[-1].get("compact_stride2") is True
    assert res_s2["steps"] == 2 and all(math.isfinite(x) for x in res_s2["loss_history"])

    # Compare loss parity vs forced compact_stride2=False: must match bit-for-bit!
    class _NonCompactDS(real_ds_cls):
        def __init__(self, *a, **kw):
            kw["compact_stride2"] = False
            super().__init__(*a, **kw)

    args_s2_nc = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "kd_s2_nc"),
        synthetic=False,
        teacher_logits_dir=str(s2_dir),
        temperature=1.0,
        top_k=K,
        max_steps=2,
    )
    with patch.object(train_kd, "OfflineLogitShardDataset", _NonCompactDS):
        res_nc = train_kd.train_kd(args_s2_nc, teacher_model=None, student_overrides=ov)
    assert res_s2["loss_history"] == pytest.approx(res_nc["loss_history"], rel=1e-6, abs=1e-6)


# ===========================================================================
# 10. P1-11: skipped_steps_t GPU counter, split Engram/backbone clipping +
#     folded clip_coef pop, and v5 Muon/Engram optimizer kwargs
# ===========================================================================


def test_p1_11_skipped_steps_t_counts_non_log_step_skips(tmp_path: Path):
    ov = _tiny_student_overrides()
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])
    call_idx = {"n": 0}
    real_build_model = train_kd.build_model

    def _hooked_build_model(*args, **kwargs):
        stu = real_build_model(*args, **kwargs)

        def _inject_nan_nonlog(grad):
            call_idx["n"] += 1
            # Steps 2 and 4 are non-log steps when log_every=10 and max_steps=5!
            if call_idx["n"] in (2, 4):
                return torch.full_like(grad, float("nan"))
            return grad

        stu.tok_emb.weight.register_hook(_inject_nan_nonlog)
        return stu

    out_dir = tmp_path / "kd_skip_counter"
    args = _make_kd_args(
        tmp_path,
        out_dir=str(out_dir),
        max_steps=5,
        log_every=10,  # log steps are ONLY step 1 and step 5!
        grad_clip=1.0,
    )
    with patch.object(train_kd, "build_model", _hooked_build_model):
        res = train_kd.train_kd(args, teacher_model=teacher, student_overrides=ov)

    assert res["skipped_steps"] == 2, f"expected 2 non-log skips counted, got {res['skipped_steps']}"
    lines = [
        json.loads(line)
        for line in (out_dir / "metrics_kd.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines[-1]["step"] == 5
    assert lines[-1]["skipped_steps"] == 2
    # Weights must remain completely finite after skipped steps.
    sd = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert all(torch.isfinite(v).all() for v in sd.values() if torch.is_floating_point(v))


def test_p1_11_split_engram_backbone_clipping_and_clip_coef_pop(tmp_path: Path):
    ov = _tiny_student_overrides()
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])

    observed_clips: list[dict[str, float]] = []
    real_build_opt = optim_mod.build_optimizer

    def _spy_build_opt(model, *a, **kw):
        opt = real_build_opt(model, *a, **kw)
        orig_step = opt.step

        def _wrapped_step(*sa, **skw):
            snap = {}
            for g in opt.param_groups:
                if "clip_coef" in g:
                    snap[str(g.get("name", "?"))] = float(g["clip_coef"].detach().cpu())
            observed_clips.append(snap)
            return orig_step(*sa, **skw)

        opt.step = _wrapped_step
        return opt

    real_build_model = train_kd.build_model

    def _scale_engram_grad(*a, **kw):
        stu = real_build_model(*a, **kw)
        # Inject a giant Engram hash table grad (norm >> 100) while leaving backbone small.
        for n, p in stu.engram_table.named_parameters():
            if "uni" not in n:
                p.register_hook(lambda g: g + 50.0)
        return stu

    args = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "split_clip"),
        max_steps=2,
        grad_clip=1.0,
    )
    with (
        patch.object(train_kd, "build_model", _scale_engram_grad),
        patch.object(train_kd, "build_optimizer", _spy_build_opt),
    ):
        res = train_kd.train_kd(args, teacher_model=teacher, student_overrides=ov)

    assert res["steps"] == 2 and len(observed_clips) == 2
    # Engram clip_coef MUST be strongly clipped (< 0.05) while backbone clip_coef stays high (> 0.1)!
    snap0 = observed_clips[0]
    assert "engram_tables" in snap0
    bb_keys = [k for k in snap0 if k != "engram_tables"]
    assert bb_keys
    assert snap0["engram_tables"] < 0.05
    assert all(snap0[k] > snap0["engram_tables"] * 5.0 for k in bb_keys)

    # Verify saved checkpoint optimizer_state_dict contains ZERO leaked "clip_coef" keys!
    ckpt = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    for pg in ckpt["optimizer_state_dict"]["param_groups"]:
        assert "clip_coef" not in pg, "transient clip_coef leaked into checkpoint!"


def test_p1_11_v5_optimizer_kwargs_parsed_and_forwarded(tmp_path: Path):
    args = train_kd.parse_args(
        [
            "--engram-beta2",
            "0.95",
            "--samuon-gamma",
            "1.1",
            "--muon-gs",
            "--muon-pe6",
            "--muon-hybrid-polar",
            "--loop-ctrl-lr-mult",
            "0.5",
            "--engram-uni-lr-mult",
            "0.75",
            "--optimizer",
            "muon",
        ]
    )
    assert args.engram_beta2 == pytest.approx(0.95)
    assert args.samuon_gamma == pytest.approx(1.1)
    assert args.muon_gs is True
    assert args.muon_pe6 is True
    assert args.muon_hybrid_polar is True
    assert args.loop_ctrl_lr_mult == pytest.approx(0.5)
    assert args.engram_uni_lr_mult == pytest.approx(0.75)

    captured_kw: dict = {}
    real_build_opt = optim_mod.build_optimizer

    def _spy_opt(
        model,
        *a,
        engram_beta2=0.99,
        samuon_gamma=1.0,
        use_muon_gs=False,
        use_pe6=False,
        muon_hybrid_polar=False,
        loop_ctrl_lr_mult=1.0,
        engram_uni_lr_mult=None,
        **kw,
    ):
        captured_kw.update(
            engram_beta2=engram_beta2,
            samuon_gamma=samuon_gamma,
            use_muon_gs=use_muon_gs,
            use_pe6=use_pe6,
            muon_hybrid_polar=muon_hybrid_polar,
            loop_ctrl_lr_mult=loop_ctrl_lr_mult,
            engram_uni_lr_mult=engram_uni_lr_mult,
        )
        return real_build_opt(
            model,
            *a,
            engram_beta2=engram_beta2,
            samuon_gamma=samuon_gamma,
            use_muon_gs=use_muon_gs,
            use_pe6=use_pe6,
            muon_hybrid_polar=muon_hybrid_polar,
            loop_ctrl_lr_mult=loop_ctrl_lr_mult,
            **kw,
        )

    ov = _tiny_student_overrides()
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])
    run_args = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "v5_opt_fwd"),
        optimizer="muon",
        engram_beta2=0.95,
        samuon_gamma=1.1,
        muon_gs=True,
        muon_pe6=True,
        muon_hybrid_polar=True,
        loop_ctrl_lr_mult=0.5,
        engram_uni_lr_mult=0.75,
        max_steps=1,
    )
    with patch.object(train_kd, "build_optimizer", _spy_opt):
        train_kd.train_kd(run_args, teacher_model=teacher, student_overrides=ov)
    assert captured_kw == {
        "engram_beta2": 0.95,
        "samuon_gamma": 1.1,
        "use_muon_gs": True,
        "use_pe6": True,
        "muon_hybrid_polar": True,
        "loop_ctrl_lr_mult": 0.5,
        "engram_uni_lr_mult": 0.75,
    }


# ===========================================================================
# 11. P2 + Tier-A triton_kd: w2v cast, online_fwd_dx + Split-V + persistent dW
# ===========================================================================


def test_p2_w2v_cast_parity_and_kernel_ast():
    torch.manual_seed(21)
    N, V, D, K = 6, 32, 16, 4
    H = torch.randn(N, D, dtype=torch.bfloat16)
    Q = torch.randn(N, D, dtype=torch.bfloat16)
    W = torch.randn(V, D, dtype=torch.bfloat16)
    w2_mean = (W.float() ** 2).mean(dim=0)
    idx = torch.randint(0, V, (N, K), dtype=torch.long)

    got_bf16 = triton_kd.gather_topk_logits_ref(
        H, W, idx, quad_q=Q, w2_mean=w2_mean, c_det=torch.tensor(0.25, dtype=torch.float32)
    )
    # Match exact BF16 dot-product tile rounding: (w^2 - w2_mean).to(bf16).float()
    W_k = W[idx]
    w2_bf16 = (W_k.float() ** 2 - w2_mean).to(torch.bfloat16).float()
    exp_bf16 = (H.float().unsqueeze(1) * W_k.float()).sum(-1) + 0.25 * (
        Q.float().unsqueeze(1) * w2_bf16
    ).sum(-1)
    assert torch.allclose(got_bf16, exp_bf16, atol=1e-5, rtol=1e-5)

    # AST/source verification on all 3 Triton top-K gather kernels.
    src = _read_src("triton_kd.py")
    tree = ast.parse(src)
    for kname in (
        "_gather_topk_logits_kernel",
        "_gather_topk_logits_kernel_vec",
        "_multi_gather_topk_logits_kernel",
    ):
        fn = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == kname
        )
        fn_src = ast.unparse(fn)
        assert ".to(wv_raw.dtype)" in fn_src, f"{kname} missing w2v .to(wv_raw.dtype) cast"


def _fp64_kd_autograd(
    H: torch.Tensor,
    W: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_lp: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float,
    alpha: float,
    kl_mode: str,
    skew_alpha: float = 0.1,
    tail_bucket: bool = True,
    teacher_logZ: torch.Tensor | None = None,
    quad_emb: torch.Tensor | None = None,
    c_det: float = 0.0,
    bias: torch.Tensor | None = None,
    z_loss_weight: float = 0.0,
):
    H64 = H.detach().double().requires_grad_(True)
    W64 = W.detach().double().requires_grad_(True)
    Q64 = quad_emb.detach().double().requires_grad_(True) if quad_emb is not None else None
    B64 = bias.detach().double().requires_grad_(True) if bias is not None else None
    logits = H64 @ W64.t()
    if Q64 is not None and c_det != 0.0:
        w2 = W64 * W64
        w2 = w2 - w2.mean(dim=0, keepdim=True)
        logits = logits + float(c_det) * (Q64 @ w2.t())
    if B64 is not None:
        logits = logits + B64.unsqueeze(0)

    N, V = logits.shape
    lse_1 = torch.logsumexp(logits, dim=-1)
    T = float(temperature)
    lse_t = torch.logsumexp(logits / T, dim=-1)

    valid = targets >= 0
    ce_cnt = valid.sum().double().clamp(min=1.0)
    safe_t = targets.clamp(min=0)
    ce_tok = torch.where(valid, lse_1 - logits.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1), 0.0)
    ce_loss = ce_tok.sum() / ce_cnt
    z_loss = (torch.where(valid, lse_1 * lse_1, 0.0).sum() / ce_cnt) * float(z_loss_weight)

    # Exact teacher probabilities over top-K + optional residual tail bucket.
    idx_l = topk_idx.long()
    s_k = logits.gather(-1, idx_l) / T - lse_t.unsqueeze(-1)
    q_k = torch.exp(s_k)
    if T == 1.0:
        t_log_p = topk_lp.double()
        t_p = torch.exp(t_log_p)
    elif teacher_logZ is not None:
        t_log_p = topk_lp.double() / T - teacher_logZ.double().unsqueeze(-1)
        t_p = torch.exp(t_log_p)
    else:
        t_log_p = F.log_softmax(topk_lp.double() / T, dim=-1)
        t_p = torch.exp(t_log_p)

    use_tail = tail_bucket and (T == 1.0 or teacher_logZ is not None)
    if use_tail:
        t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=0.0)
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-30)
        log_q_tail = torch.log(q_tail)
        log_t_tail = torch.log(t_tail.clamp(min=1e-30))
    else:
        t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        t_log_p = torch.log(t_p.clamp(min=1e-30))
        t_tail = torch.zeros(N, dtype=torch.float64)
        q_tail = torch.zeros(N, dtype=torch.float64)
        log_q_tail = torch.zeros(N, dtype=torch.float64)
        log_t_tail = torch.zeros(N, dtype=torch.float64)

    if kl_mode == "forward":
        kl_tok = (t_p * (t_log_p - s_k)).sum(dim=-1)
        if use_tail:
            kl_tok = kl_tok + torch.where(t_tail > 0, t_tail * (log_t_tail - log_q_tail), 0.0)
    elif kl_mode == "reverse":
        q_sum = q_k.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        q_ren = q_k if use_tail else (q_k / q_sum)
        log_q_ren = s_k if use_tail else torch.log(q_ren.clamp(min=1e-30))
        kl_tok = (q_ren * (log_q_ren - t_log_p)).sum(dim=-1)
        if use_tail:
            kl_tok = kl_tok + torch.where(t_tail > 0, q_tail * (log_q_tail - log_t_tail), 0.0)
    elif kl_mode == "skew":
        lam = float(skew_alpha)
        m_k = (lam * t_p + (1.0 - lam) * q_k).clamp(min=1e-30)
        kl_tok = (t_p * (t_log_p - torch.log(m_k))).sum(dim=-1)
        if use_tail:
            m_tail = (lam * t_tail + (1.0 - lam) * q_tail).clamp(min=1e-30)
            kl_tok = kl_tok + torch.where(t_tail > 0, t_tail * (log_t_tail - torch.log(m_tail)), 0.0)
    elif kl_mode == "jsd":
        m_k = (0.5 * (t_p + q_k)).clamp(min=1e-30)
        kl_tok = 0.5 * (t_p * (t_log_p - torch.log(m_k)) + q_k * (s_k - torch.log(m_k))).sum(dim=-1)
        if use_tail:
            m_tail = (0.5 * (t_tail + q_tail)).clamp(min=1e-30)
            kl_tok = kl_tok + 0.5 * torch.where(
                t_tail > 0,
                t_tail * (log_t_tail - torch.log(m_tail))
                + q_tail * (log_q_tail - torch.log(m_tail)),
                0.0,
            )
    else:
        raise ValueError(kl_mode)

    kl_loss = (torch.where(valid, kl_tok, 0.0).sum() / ce_cnt) * (T * T)
    total = float(alpha) * kl_loss + (1.0 - float(alpha)) * ce_loss + z_loss
    total.backward()
    return (
        total.detach(),
        kl_loss.detach(),
        ce_loss.detach(),
        H64.grad.detach(),
        Q64.grad.detach() if Q64 is not None else None,
    )


@pytest.mark.parametrize(
    "temperature,alpha,kl_mode,tail_bucket,has_quad,has_bias,split_v,z_w",
    [
        (1.0, 0.5, "forward", True, False, False, 1, 0.0),
        (1.0, 0.5, "forward", True, True, True, 2, 1e-3),
        (1.0, 0.5, "forward", True, True, True, 4, 1e-3),
        (1.0, 1.0, "skew", True, True, False, 2, 0.0),
        (1.0, 0.7, "reverse", True, False, True, 2, 0.0),
        (1.0, 0.6, "jsd", True, True, True, 2, 0.0),
        (1.0, 0.5, "forward", False, True, False, 2, 0.0),
        (2.0, 1.0, "forward", True, True, True, 2, 0.0),
        (2.0, 1.0, "jsd", True, False, False, 4, 0.0),
    ],
)
def test_tier_a_online_fwd_dx_fp64_reference_parity_and_mutants(
    temperature: float,
    alpha: float,
    kl_mode: str,
    tail_bucket: bool,
    has_quad: bool,
    has_bias: bool,
    split_v: int,
    z_w: float,
):
    torch.manual_seed(303)
    N, V, D, K = 8, 96, 16, 6
    H = torch.randn(N, D, dtype=torch.float64) * 0.4
    W = torch.randn(V, D, dtype=torch.float64) * 0.4
    Q = torch.randn(N, D, dtype=torch.float64) * 0.4 if has_quad else None
    B = torch.randn(V, dtype=torch.float64) * 0.2 if has_bias else None
    c_det = 0.25 if has_quad else 0.0

    # Construct exact teacher distribution from a random teacher logit matrix.
    t_logits = torch.randn(N, V, dtype=torch.float64)
    t_lse1 = torch.logsumexp(t_logits, dim=-1, keepdim=True)
    t_lp_full = t_logits - t_lse1
    topk_lp, topk_idx = torch.topk(t_lp_full, k=K, dim=-1)
    teacher_logZ = (
        torch.logsumexp(t_lp_full / temperature, dim=-1) if temperature != 1.0 else None
    )
    targets = torch.randint(0, V, (N,), dtype=torch.long)
    targets[-1] = -100  # test masked token!

    ref_tot, ref_kl, ref_ce, ref_dH, ref_dQ = _fp64_kd_autograd(
        H,
        W,
        topk_idx,
        topk_lp,
        targets,
        temperature=temperature,
        alpha=alpha,
        kl_mode=kl_mode,
        tail_bucket=tail_bucket,
        teacher_logZ=teacher_logZ,
        quad_emb=Q,
        c_det=c_det,
        bias=B,
        z_loss_weight=z_w,
    )
    out = triton_kd.online_fwd_dx_kd_ref(
        H,
        W,
        topk_idx,
        topk_lp,
        targets=targets,
        temperature=temperature,
        alpha=alpha,
        kl_mode=kl_mode,
        skew_alpha=0.1,
        tail_bucket=tail_bucket,
        teacher_logZ=teacher_logZ,
        quad_q=Q,
        c_det=torch.tensor(c_det, dtype=torch.float64) if has_quad else None,
        bias=B,
        z_loss_weight=z_w,
        block_v=16,
        split_v=split_v,
    )
    assert torch.allclose(out["total"], ref_tot, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out["kl"], ref_kl, atol=1e-5, rtol=1e-5)
    if alpha < 1.0:
        assert torch.allclose(out["ce"], ref_ce, atol=1e-5, rtol=1e-5)
    else:
        assert float(out["ce"]) == 0.0
    assert torch.allclose(out["dx"], ref_dH, atol=1e-5, rtol=1e-5)
    if has_quad:
        assert out["dq"] is not None and ref_dQ is not None
        assert torch.allclose(out["dq"], ref_dQ, atol=1e-5, rtol=1e-5)
    # Also prove Split-V merge is bit-tight (<= 1e-12 in FP64) vs split_v=1!
    if split_v > 1:
        out1 = triton_kd.online_fwd_dx_kd_ref(
            H,
            W,
            topk_idx,
            topk_lp,
            targets=targets,
            temperature=temperature,
            alpha=alpha,
            kl_mode=kl_mode,
            skew_alpha=0.1,
            tail_bucket=tail_bucket,
            teacher_logZ=teacher_logZ,
            quad_q=Q,
            c_det=torch.tensor(c_det, dtype=torch.float64) if has_quad else None,
            bias=B,
            z_loss_weight=z_w,
            block_v=16,
            split_v=1,
        )
        assert torch.allclose(out["ew_unit"], out1["ew_unit"], atol=1e-12, rtol=1e-12)
        assert torch.allclose(out["dx"], out1["dx"], atol=1e-12, rtol=1e-12)
        if has_quad:
            assert torch.allclose(out["ew2_unit"], out1["ew2_unit"], atol=1e-12, rtol=1e-12)
            assert torch.allclose(out["dq"], out1["dq"], atol=1e-12, rtol=1e-12)


def test_tier_a_online_fwd_dx_mutants_fail_loudly():
    torch.manual_seed(55)
    N, V, D, K = 6, 64, 16, 4
    H = torch.randn(N, D, dtype=torch.float64)
    W = torch.randn(V, D, dtype=torch.float64)
    # Plant a large late-tile logit so tile 3 has a strictly larger max than tiles 0..2!
    W[-4:] *= 6.0
    t_logits = torch.randn(N, V, dtype=torch.float64)
    t_lp_full = t_logits - torch.logsumexp(t_logits, dim=-1, keepdim=True)
    topk_lp, topk_idx = torch.topk(t_lp_full, k=K, dim=-1)
    targets = torch.randint(0, V, (N,), dtype=torch.long)

    exact = triton_kd.online_fwd_dx_kd_ref(
        H, W, topk_idx, topk_lp, targets=targets, temperature=1.0, alpha=0.5, block_v=16
    )
    # Mutant 1: drop exp(m_old - m_new) rescaling on ew_acc (alpha_override=1.0).
    mut_alpha = triton_kd.online_fwd_dx_kd_ref(
        H,
        W,
        topk_idx,
        topk_lp,
        targets=targets,
        temperature=1.0,
        alpha=0.5,
        block_v=16,
        alpha_override=1.0,
    )
    assert (exact["dx"] - mut_alpha["dx"]).abs().max().item() > 0.1

    # Mutant 2: drop target term -(1-alpha) * w_y.
    mut_tgt = triton_kd.online_fwd_dx_kd_ref(
        H,
        W,
        topk_idx,
        topk_lp,
        targets=targets,
        temperature=1.0,
        alpha=0.5,
        block_v=16,
        drop_target=True,
    )
    assert (exact["dx"] - mut_tgt["dx"]).abs().max().item() > 0.1


def test_tier_a_multi_online_fwd_dx_cpu_parity_opcheck_and_compile():
    torch.manual_seed(77)
    E, N, V, D, K = 3, 8, 64, 16, 6
    H = torch.randn(E, N, D, dtype=torch.float32, requires_grad=True)
    Q = torch.randn(E, N, D, dtype=torch.float32, requires_grad=True)
    W = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    B = torch.randn(V, dtype=torch.float32, requires_grad=True)
    c_det = torch.tensor(0.2, dtype=torch.float32, requires_grad=True)

    t_logits = torch.randn(N, V, dtype=torch.float32)
    t_lp_full = t_logits - torch.logsumexp(t_logits, dim=-1, keepdim=True)
    topk_lp, topk_idx = torch.topk(t_lp_full, k=K, dim=-1)
    targets = torch.randint(0, V, (N,), dtype=torch.long)

    # Compare online_fwd_dx=True vs online_fwd_dx=False (standard fused multi-exit).
    H2 = H.detach().clone().requires_grad_(True)
    Q2 = Q.detach().clone().requires_grad_(True)
    W2 = W.detach().clone().requires_grad_(True)
    B2 = B.detach().clone().requires_grad_(True)
    c2 = c_det.detach().clone().requires_grad_(True)

    tot_on, kl_on, ce_on = triton_kd.triton_multi_quad_rbf_kd(
        H, W, topk_idx, topk_lp, targets=targets, temperature=1.0, alpha=0.5,
        bias=B, quad_embs=Q, c_det=c_det, z_loss_weight=1e-3, online_fwd_dx=True,
    )
    tot_on.sum().backward()

    tot_std, kl_std, ce_std = triton_kd.triton_multi_quad_rbf_kd(
        H2, W2, topk_idx, topk_lp, targets=targets, temperature=1.0, alpha=0.5,
        bias=B2, quad_embs=Q2, c_det=c2, z_loss_weight=1e-3, online_fwd_dx=False,
    )
    tot_std.sum().backward()

    assert torch.allclose(tot_on, tot_std, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_on, kl_std, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ce_on, ce_std, atol=1e-5, rtol=1e-5)
    assert torch.allclose(H.grad, H2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(Q.grad, Q2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(W.grad, W2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(B.grad, B2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c_det.grad, c2.grad, atol=1e-5, rtol=1e-5)

    # opcheck on _triton_multi_quad_rbf_kd_online_fwd_op (schema + fake + autograd).
    op_inputs = (
        H.detach().clone().requires_grad_(True),
        W.detach().clone().requires_grad_(True),
        topk_idx.to(torch.int32),
        topk_lp.float(),
        targets.to(torch.int64),
        None,
        None,
        1.0,
        0.5,
        -100,
        True,
        "forward",
        0.5,
        B.detach().clone().requires_grad_(True),
        Q.detach().clone().requires_grad_(True),
        c_det.detach().clone().requires_grad_(True),
        1e-3,
    )
    torch.library.opcheck(
        triton_kd._triton_multi_quad_rbf_kd_online_fwd_op,
        op_inputs,
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )

    # torch.compile(backend="aot_eager", fullgraph=True): 0 graph breaks!
    def _fn(h_in, q_in, w_in, b_in, c_in):
        t_out, _, _ = triton_kd.triton_multi_quad_rbf_kd(
            h_in, w_in, topk_idx, topk_lp, targets=targets, temperature=1.0,
            alpha=0.5, bias=b_in, quad_embs=q_in, c_det=c_in, z_loss_weight=1e-3,
            online_fwd_dx=True,
        )
        return t_out.sum()

    compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
    H3 = H.detach().clone().requires_grad_(True)
    Q3 = Q.detach().clone().requires_grad_(True)
    W3 = W.detach().clone().requires_grad_(True)
    B3 = B.detach().clone().requires_grad_(True)
    c3 = c_det.detach().clone().requires_grad_(True)
    loss_c = compiled(H3, Q3, W3, B3, c3)
    loss_c.backward()
    assert torch.allclose(loss_c, tot_std.sum(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(H3.grad, H2.grad, atol=1e-5, rtol=1e-5)


def test_tier_a_online_fwd_dx_and_persistent_dw_cuda_dispatch_mock(monkeypatch):
    """Mock CUDA+Triton dispatch to verify online_fwd_dx skips dx kernel & uses persistent dW."""
    # Verify eligibility, Split-V, and wave-balanced persistent heuristics directly.
    assert triton_kd._online_fwd_dx_kd_eligible(
        temperature=1.0, need_ce=True, has_zloss=True, skip_dense=False, grad_enabled=True
    ) is True
    assert triton_kd._online_fwd_dx_kd_eligible(
        temperature=2.0, need_ce=False, has_zloss=False, skip_dense=False, grad_enabled=True
    ) is True
    assert triton_kd._online_fwd_dx_kd_eligible(
        temperature=2.0, need_ce=True, has_zloss=False, skip_dense=False, grad_enabled=True
    ) is False
    assert triton_kd._online_fwd_dx_kd_eligible(
        temperature=1.0, need_ce=True, has_zloss=False, skip_dense=True, grad_enabled=True
    ) is False
    assert triton_kd._choose_kd_split_v(n=256, v=151936, num_sms=188) in (2, 4, 8)
    # Full single wave (188 * 128 = 24064 tokens -> 188 CTAs == 188 SMs): S=1 optimal!
    assert triton_kd._choose_kd_split_v(n=188 * 128, v=151936, num_sms=188) == 1
    # Small vocab (V < 2048): S=1!
    assert triton_kd._choose_kd_split_v(n=256, v=1024, num_sms=188) == 1
    n_ctas_p, is_pers = triton_kd.wave_balanced_kd_dw_grid(
        v=151936, block_v=128, num_sms=188, persistent=True
    )
    assert is_pers is True and n_ctas_p == 188 * 2
    n_ctas_np, is_not_pers = triton_kd.wave_balanced_kd_dw_grid(
        v=151936, block_v=128, num_sms=188, persistent=False
    )
    assert is_not_pers is False and n_ctas_np == math.ceil(151936 / 128)

    # Full mocked CUDA+Triton dispatch of _triton_multi_quad_rbf_kd_online_fwd_op + _bwd_op:
    # proves (1) Split-V + merge kernels launch, (2) cutlass_multi_quad_rbf_kd_dx_kernel
    # is launched 0 times, and (3) persistent dW passes PERSISTENT=True + CTR_ptr!
    E, N, V, D, K = 2, 16, 128, 16, 4
    x = torch.randn(E, N, D, dtype=torch.bfloat16)
    q = torch.randn(E, N, D, dtype=torch.bfloat16)
    w = torch.randn(V, D, dtype=torch.bfloat16)
    b = torch.randn(V, dtype=torch.float32)
    c = torch.tensor(0.1, dtype=torch.float32)
    idx = torch.randint(0, V, (N, K), dtype=torch.int32)
    tl = -torch.rand(N, K, dtype=torch.float32)
    t = torch.randint(0, V, (N,), dtype=torch.int64)

    counts: dict[str, int] = {
        "splitv": 0,
        "merge": 0,
        "gather": 0,
        "stats": 0,
        "dx": 0,
        "sp_dx": 0,
        "dw": 0,
        "sp_dw": 0,
    }
    meta_seen: dict = {}

    def _stub(key: str):
        class _K:
            def __getitem__(self, grid):
                g_val = grid({"BLOCK_N": 64, "BLOCK_V": 64}) if callable(grid) else grid
                def _launch(*args, **kwargs):
                    counts[key] += 1
                    if key == "splitv":
                        args[4].zero_()
                        args[5].zero_()
                        args[6].zero_()
                        args[7].zero_()
                    elif key == "merge":
                        args[5].zero_()
                        args[6].zero_()
                        args[7].zero_()
                        args[8].zero_()
                    elif key == "gather":
                        args[4].zero_()
                    elif key == "stats":
                        args[4].zero_()
                        args[5].zero_()
                        args[6].zero_()
                    elif key == "dw":
                        meta_seen["dw_grid"] = g_val
                        meta_seen["dw_persistent"] = kwargs.get("PERSISTENT")
                        meta_seen["dw_ctr_shape"] = tuple(args[-1].shape) if isinstance(args[-1], torch.Tensor) else None
                        args[8].zero_()
                        args[9].zero_()
                return _launch
        return _K()

    monkeypatch.setattr(triton_kd, "has_triton_kd", lambda: True)
    monkeypatch.setattr(triton_kd, "_choose_kd_split_v", lambda *a, **kw: 2)
    monkeypatch.setattr(triton_kd, "_use_persistent_kd_dw", lambda *a, **kw: True)
    monkeypatch.setattr(triton_kd, "_KD_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_KD_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(
        triton_kd, "_multi_quad_rbf_kd_online_fwd_dx_splitv_kernel", _stub("splitv"), raising=False
    )
    monkeypatch.setattr(
        triton_kd, "_multi_kd_online_fwd_dx_splitv_merge_kernel", _stub("merge"), raising=False
    )
    monkeypatch.setattr(triton_kd, "_multi_gather_topk_logits_kernel", _stub("gather"), raising=False)
    monkeypatch.setattr(triton_kd, "_fused_topk_kd_stats_kernel", _stub("stats"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dx_kernel", _stub("dx"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dx_gather_kernel", _stub("sp_dx"), raising=False)
    monkeypatch.setattr(triton_kd, "cutlass_multi_quad_rbf_kd_dw_kernel", _stub("dw"), raising=False)
    monkeypatch.setattr(triton_kd, "_multi_sparse_kd_dw_scatter_kernel", _stub("sp_dw"), raising=False)
    monkeypatch.setattr(triton_kd, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    out_fwd = triton_kd._triton_multi_quad_rbf_kd_online_fwd_op(
        x, w, idx, tl, t, None, None, 1.0, 0.7, -100, True, "forward", 0.5, b, q, c, 0.0
    )
    _, _, _, lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, ew_unit, ew2_unit = out_fwd
    g_ones = torch.ones(E, dtype=torch.float32)
    triton_kd._triton_multi_quad_rbf_kd_online_bwd_op(
        g_ones, g_ones, torch.zeros(E), x, w, idx, t, None,
        lse2_t, lse2_1, a_kl, b_kl, kl_denom, ce_denom, ew_unit, ew2_unit,
        1.0, 0.7, -100, 0.0, True, True, False, True, True, True, True, True, b, q, c,
    )

    assert counts["splitv"] == 1 and counts["merge"] == 1
    assert counts["dx"] == 0, f"online_fwd_dx must skip cutlass_multi_quad_rbf_kd_dx_kernel, got {counts}"
    assert counts["sp_dx"] == 1 and counts["dw"] == 1 and counts["sp_dw"] == 1
    assert meta_seen["dw_persistent"] is True
    assert meta_seen["dw_ctr_shape"] == (1,)


def test_tier_a_triton_kd_ast_reset_to_zero_and_hygiene():
    src = _read_src("triton_kd.py")
    assert '"N_BUCKET"' not in src, "triton_kd.py must not contain N_BUCKET (test_kopt_kernels invariant)"
    tree = ast.parse(src)

    expected_kernels = {
        "_linear_kd_online_fwd_dx_kernel",
        "_linear_kd_online_fwd_dx_splitv_kernel",
        "_kd_online_fwd_dx_splitv_merge_kernel",
        "_multi_quad_rbf_kd_online_fwd_dx_kernel",
        "_multi_quad_rbf_kd_online_fwd_dx_splitv_kernel",
        "_multi_kd_online_fwd_dx_splitv_merge_kernel",
        "cutlass_linear_kd_dw_kernel",
        "cutlass_multi_quad_rbf_kd_dw_kernel",
    }
    found: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_kernels:
            found[node.name] = node
    assert set(found.keys()) == expected_kernels

    # Both dW kernels must declare reset_to_zero=['CTR_ptr'] and PERSISTENT constexpr.
    for dw_name in ("cutlass_linear_kd_dw_kernel", "cutlass_multi_quad_rbf_kd_dw_kernel"):
        fn = found[dw_name]
        dec_src = "\n".join(ast.unparse(d) for d in fn.decorator_list)
        assert "reset_to_zero=['CTR_ptr']" in dec_src or 'reset_to_zero=["CTR_ptr"]' in dec_src, (
            f"{dw_name} missing reset_to_zero=['CTR_ptr']: {dec_src}"
        )
        arg_names = [a.arg for a in fn.args.args]
        assert "CTR_ptr" in arg_names and "PERSISTENT" in arg_names

    # Full Triton AST hygiene on all 8 kernels: zero break/continue/return inside loops.
    for kname, fn in found.items():
        for node in ast.walk(fn):
            if isinstance(node, (ast.For, ast.While)):
                for child in ast.walk(node):
                    assert not isinstance(child, (ast.Break, ast.Continue, ast.Return)), (
                        f"{kname} has forbidden {type(child).__name__} inside loop"
                    )


# ===========================================================================
# 12. Gate-P2B Blocker Regression Tests (Blockers #1..#5)
# ===========================================================================


def test_gate_blocker1_uniform_tail_bwd_19_tuple_arity(monkeypatch):
    """[Blocker #1] _TritonTopKKDFunction.backward with uniform_tail_bwd=True returns a 19-tuple."""
    N, V, D, K = 8, 64, 16, 4
    x = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(V, dtype=torch.float32, requires_grad=True)
    q = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
    c = torch.tensor(0.15, dtype=torch.float32, requires_grad=True)
    idx = torch.randint(0, V, (N, K), dtype=torch.int32)
    tl = -torch.rand(N, K, dtype=torch.float32)
    t = torch.randint(0, V, (N,), dtype=torch.int64)

    uniform_called = {"n": 0}

    def _stub_fwd():
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    # _linear_kd_fwd_kernel writes lse2_t (args[4]), lse2_1 (args[5]), ce_loss_tok (args[6])
                    args[4].zero_()
                    args[5].zero_()
                    args[6].zero_()
                return _launch
        return _K()

    def _stub_gather():
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    args[4].zero_()
                return _launch
        return _K()

    def _stub_uniform_bwd(*args, **kwargs):
        uniform_called["n"] += 1
        return (
            torch.ones((N, D), dtype=torch.float32),
            torch.ones((N, D), dtype=torch.float32),
            torch.ones((V, D), dtype=torch.float32),
            torch.ones((V,), dtype=torch.float32),
        )

    def _stub_stats():
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    args[4].zero_()
                    args[5].zero_()
                    args[6].zero_()
                return _launch
        return _K()

    monkeypatch.setattr(triton_kd, "has_triton_kd", lambda: True)
    monkeypatch.setattr(triton_kd, "_KD_FWD_DX_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_KD_DW_CONFIGS", [], raising=False)
    monkeypatch.setattr(triton_kd, "_linear_kd_fwd_kernel", _stub_fwd(), raising=False)
    monkeypatch.setattr(triton_kd, "_gather_topk_logits_kernel", _stub_gather(), raising=False)
    monkeypatch.setattr(triton_kd, "_gather_topk_logits_kernel_vec", _stub_gather(), raising=False)
    monkeypatch.setattr(triton_kd, "_fused_topk_kd_stats_kernel", _stub_stats(), raising=False)
    monkeypatch.setattr(triton_kd, "uniform_tail_kd_backward", _stub_uniform_bwd)
    monkeypatch.setattr(triton_kd, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Exercises full autograd apply() -> backward() with all 19 forward arguments
    # and uniform_tail_bwd=True; previously crashed with RuntimeError (expected 19, got 18).
    kl, ce, z = triton_kd._TritonTopKKDFunction.apply(
        x, w, idx, tl, t, None, None, 1.0, 0.7, -100, True, "forward", 0.5,
        b, q, c, 0.0, True, False,
    )
    (kl + ce + z).backward()

    assert uniform_called["n"] == 1
    assert x.grad is not None and x.grad.shape == x.shape
    assert w.grad is not None and w.grad.shape == w.shape
    assert b.grad is not None and b.grad.shape == b.shape
    assert q.grad is not None and q.grad.shape == q.shape
    assert c.grad is not None and c.grad.shape == c.shape


def test_gate_blocker2_resume_rejects_empty_opt_state_and_empty_param_groups(tmp_path: Path):
    """[Blocker #2] --resume fails closed on empty {} or empty param_groups optimizer_state_dict."""
    ov = _tiny_student_overrides()
    cfg = config_mod.get_preset_config("looped_engram_50m", **ov)
    stu = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    teacher = _TinyTeacher(vocab_size=ov["vocab_size"])

    bad_opt_states = [
        {},
        {"state": {}, "param_groups": []},
        {"state": {}, "param_groups": [{}]},
        {"param_groups": [{"params": [0]}]},  # missing "state" dict
    ]
    for idx_case, bad_opt in enumerate(bad_opt_states):
        ckpt = tmp_path / f"bad_opt_{idx_case}.pt"
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": stu.state_dict(),
                "optimizer_state_dict": bad_opt,
                "step": 2,
                "tokens_seen": 32,
            },
            ckpt,
        )
        args = _make_kd_args(
            tmp_path,
            out_dir=str(tmp_path / f"bad_resume_{idx_case}"),
            resume=str(ckpt),
            max_steps=3,
        )
        with pytest.raises(ValueError, match="optimizer_state_dict"):
            train_kd.train_kd(args, teacher_model=teacher, student_overrides=ov)

    # Control: a real checkpoint produced by train_kd (with valid param_groups & state) resumes cleanly.
    args_r1 = _make_kd_args(tmp_path, out_dir=str(tmp_path / "good_r1"), max_steps=1)
    res_r1 = train_kd.train_kd(args_r1, teacher_model=teacher, student_overrides=ov)
    args_r2 = _make_kd_args(
        tmp_path,
        out_dir=str(tmp_path / "good_r2"),
        resume=res_r1["final_checkpoint"],
        max_steps=2,
    )
    res_r2 = train_kd.train_kd(args_r2, teacher_model=teacher, student_overrides=ov)
    assert res_r2["steps"] == 2


def test_gate_blocker3_zero_mixed_constexpr_runtime_ifs_in_triton_kernels():
    """[Blocker #3] Zero mixed tl.constexpr + runtime `if` conditions across all Triton kernels."""
    violations: list[str] = []
    for rel in ("triton_kd.py", "extract_teacher_logits.py"):
        tree = ast.parse(_read_src(rel))
        for fn in ast.walk(tree):
            if not (
                isinstance(fn, ast.FunctionDef)
                and any("triton.jit" in ast.unparse(d) for d in fn.decorator_list)
            ):
                continue
            cexprs = {
                a.arg
                for a in fn.args.args
                if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)
            }
            for sub in ast.walk(fn):
                if isinstance(sub, ast.If):
                    names = {n.id for n in ast.walk(sub.test) if isinstance(n, ast.Name)}
                    used_c = names & cexprs
                    runtime_names = {
                        x
                        for x in (names - cexprs)
                        if x not in ("tl", "_tl", "True", "False", "None")
                    }
                    if used_c and runtime_names:
                        violations.append(
                            f"{rel}:{sub.lineno} {fn.name}: {ast.unparse(sub.test)}"
                        )
    assert violations == [], f"mixed constexpr+runtime if guards found: {violations}"


def test_gate_blocker4_triton_fused_topk_scf_if_ssa_predeclared():
    """[Blocker #4] has_avail_nan and cand_idx_nan are pre-declared before `if nan_tile > 0.0:`."""
    tree = ast.parse(_read_src("extract_teacher_logits.py"))
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_triton_fused_topk_lse_kernel"
    )
    while_node = next(n for n in ast.walk(fn) if isinstance(n, ast.While))
    pre_assigned: set[str] = set()
    saw_nan_if = False
    for stmt in while_node.body:
        if isinstance(stmt, ast.If) and "nan_tile > 0.0" in ast.unparse(stmt.test):
            saw_nan_if = True
            assert "has_avail_nan" in pre_assigned, "has_avail_nan not pre-declared before scf.if"
            assert "cand_idx_nan" in pre_assigned, "cand_idx_nan not pre-declared before scf.if"
            break
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    pre_assigned.add(tgt.id)
    assert saw_nan_if, "expected `if nan_tile > 0.0:` inside peel while loop"


def test_gate_blocker5_split_shard_resume_skips_existing_parts(tmp_path: Path):
    """[Blocker #5] extract_shards --resume skips already-written split parts (full & partial)."""
    V = 64
    seq_len = 8
    in_dir = tmp_path / "bins_split_resume"
    out_dir = tmp_path / "ext_split_resume"
    in_dir.mkdir()
    toks = np.random.RandomState(123).randint(0, V, size=7 * (seq_len + 1), dtype=np.uint32)
    in_shard = in_dir / "train_000.bin"
    in_shard.write_bytes(toks.tobytes())
    teacher = _TinyTeacher(vocab_size=V, hidden=16)

    class _CountingExtractor(etl.HFChunkedExtractor):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.extract_calls = 0

        @functools.wraps(etl.HFChunkedExtractor.extract_batch)
        def extract_batch(self, *a, **kw):
            self.extract_calls += 1
            return super().extract_batch(*a, **kw)

        @functools.wraps(etl.HFChunkedExtractor.extract_batch_async)
        def extract_batch_async(self, *a, **kw):
            self.extract_calls += 1
            return super().extract_batch_async(*a, **kw)

    # Run 1: extract all 3 split parts (3, 3, 1 seqs).
    ext1 = _CountingExtractor(
        teacher, device=torch.device("cpu"), teacher_dtype="fp32", lm_head_chunk_size=16
    )
    res1 = etl.extract_shards(
        extractor=ext1,
        input_shards=[in_shard],
        out_dir=out_dir,
        teacher="tiny-teacher",
        vocab_size=V,
        seq_len=seq_len,
        top_k=32,
        stride=1,
        batch_size=2,
        store_logz=True,
        logz_temperature=2.0,
        max_seqs_per_shard=3,
        resume=True,
    )
    assert res1["written_shards"] == 3 and res1["skipped_shards"] == 0
    assert ext1.extract_calls > 0

    # Run 2: full resume -> skips all 3 split parts with ZERO extractor forward passes!
    ext2 = _CountingExtractor(
        teacher, device=torch.device("cpu"), teacher_dtype="fp32", lm_head_chunk_size=16
    )
    res2 = etl.extract_shards(
        extractor=ext2,
        input_shards=[in_shard],
        out_dir=out_dir,
        teacher="tiny-teacher",
        vocab_size=V,
        seq_len=seq_len,
        top_k=32,
        stride=1,
        batch_size=2,
        store_logz=True,
        logz_temperature=2.0,
        max_seqs_per_shard=3,
        resume=True,
    )
    assert res2["written_shards"] == 0
    assert res2["skipped_shards"] == 3
    assert res2["total_tokens"] == res1["total_tokens"]
    assert ext2.extract_calls == 0

    # Run 3: partial resume (delete _p001) -> skips _p000 and _p002, regenerates ONLY _p001!
    p1 = out_dir / "train_000_p001.logits.zst"
    p1.unlink()
    ext3 = _CountingExtractor(
        teacher, device=torch.device("cpu"), teacher_dtype="fp32", lm_head_chunk_size=16
    )
    res3 = etl.extract_shards(
        extractor=ext3,
        input_shards=[in_shard],
        out_dir=out_dir,
        teacher="tiny-teacher",
        vocab_size=V,
        seq_len=seq_len,
        top_k=32,
        stride=1,
        batch_size=2,
        store_logz=True,
        logz_temperature=2.0,
        max_seqs_per_shard=3,
        resume=True,
    )
    assert res3["written_shards"] == 1
    assert res3["skipped_shards"] == 2
    assert res3["total_tokens"] == res1["total_tokens"]
    assert p1.exists() and ls.read_logit_shard_header(p1).num_seqs == 3
