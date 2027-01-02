"""Branch 4 (fix/w2-bugs-train-jax) CPU regression tests for the w2 bughunt-24 fixes.

Covers, per fix id from /root/memory/bots/researcher/kairo-w2-bughunt-24-2026-12-30.md:
  P0-5/6/7  bench_g4_turbo Row B dual-CE call + Row E plain-FP8/MXFP8 probes
  P1-1      --fp8-dw-mode choices + fp8->fp8_sr alias in all 4 trainers
  P1-2      EMA applied() refreshes FP8 caches after copy_to AND restore
  P1-7      train_sft keep_grads / set_to_none guard at both zero_grad sites
  P1-8      train_grpo found_inf gating of projection/refresh/sync/opt_step
  P1-9      train_kd min_exit_r clamp to current R + nonzero-weight guard mirror
  P1-18/19  zstd magic sniffing (tmp downloads) + single-pass streaming extract
  P1-20/21  eot restore before structural check; auto-resume ValueError quarantine
  P1-22/23  async backup/writer stop sentinel + payload release; curl config escaping
  P1-24     bench _aux indexed by global micro
  P1-25     run_g4.sh FP8_CE_ARGS in KD/SFT + dedupe + curl max-time
  P1-27/28  train_tpu nested cleanup finally; rng rollback + sync-path skip
  P2-6/43/44/45/46/47/48/49/50/51/52  owned P2s (bench wiring, MFU window,
            warmup shapes, cache restore, tmp-shard cache races, url join,
            HLO dtype check, xla cache atomicity, rollback projection)

CPU-only: no CUDA, no Triton kernels, no TPU. Source-level assertions are used
where the fixed code path needs a GPU/TPU to execute; behavioral tests run
everywhere else.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _src(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


class _Payload(dict):
    """dict subclass that is weakref-able and picklable (module level)."""


# ---------------------------------------------------------------------------
# P1-1: --fp8-dw-mode choices + alias in all 4 trainers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modname", ["train", "train_sft", "train_kd", "train_grpo"])
def test_p1_1_fp8_dw_mode_choices_all_trainers(modname: str) -> None:
    import importlib

    mod = importlib.import_module(modname)
    for mode in ("bf16", "fp8_sr", "fp8_rne", "fp8"):
        args = mod.parse_args(["--fp8-dw-mode", mode])
        assert args.fp8_dw_mode == mode, (modname, mode)
    with pytest.raises(SystemExit) as exc:
        mod.parse_args(["--fp8-dw-mode", "bogus"])
    assert exc.value.code == 2


def test_p1_1_alias_resolves_to_valid_modes() -> None:
    import train
    from fp8_utils import VALID_FP8_DW_MODES

    assert train.resolve_fp8_dw_mode("fp8") == "fp8_sr"
    for mode in ("bf16", "fp8_sr", "fp8_rne", "fp8"):
        assert train.resolve_fp8_dw_mode(mode) in VALID_FP8_DW_MODES
    for modname in ("train", "train_sft", "train_kd", "train_grpo"):
        src = _src(f"{modname}.py")
        assert 'choices=["bf16", "fp8_sr", "fp8_rne", "fp8"]' in src, modname
        assert "dw_mode=resolve_fp8_dw_mode(" in src, modname


# ---------------------------------------------------------------------------
# P1-2: EMA applied() refreshes FP8 caches after copy_to AND restore
# ---------------------------------------------------------------------------


def test_p1_2_ema_applied_refreshes_fp8_after_copy_and_restore(monkeypatch) -> None:
    import torch
    import train

    calls: list[str] = []
    monkeypatch.setattr(train, "refresh_fp8_weights", lambda m: calls.append("refresh") or 0)

    lin = torch.nn.Linear(4, 4)
    ema = train.EmaShadow(lin, 0.9)
    with torch.no_grad():
        for p in lin.parameters():
            p.add_(1.0)
    ema.update(lin)
    before = [p.detach().clone() for p in lin.parameters()]

    with ema.applied(lin):
        # inside the window the shadow (pre-add weights) is live
        for p, b in zip(lin.parameters(), before):
            assert not torch.equal(p.detach(), b)
    # after the window the original weights are restored
    for p, b in zip(lin.parameters(), before):
        assert torch.equal(p.detach(), b)
    assert calls == ["refresh", "refresh"], calls


def test_p1_2_ema_applied_source_order() -> None:
    src = _src("train.py")
    idx = src.index("def applied(self, model")
    body = src[idx : idx + 900]
    # P2-24 (r2): the post-copy refresh moved INSIDE the try so an OOM during
    # refresh still restores the original weights (the old order asserted here
    # left the model EMA-swapped on refresh failure).
    assert body.index("try:") < body.index("refresh_fp8_weights(model)")
    assert body.rindex("refresh_fp8_weights(model)") > body.index("self.restore(model, backup)")


# ---------------------------------------------------------------------------
# P1-7: train_sft keep_grads guard at both zero_grad sites
# ---------------------------------------------------------------------------


def test_p1_7_sft_keep_grads_guard() -> None:
    src = _src("train_sft.py")
    assert "sft_keep_grads = bool(use_inductor_cudagraphs and args.grad_accum > 1)" in src
    assert src.count("optimizer.zero_grad(set_to_none=not sft_keep_grads)") == 4
    assert "optimizer.zero_grad(set_to_none=True)" not in src


# ---------------------------------------------------------------------------
# P1-8: train_grpo found_inf gating
# ---------------------------------------------------------------------------


def test_p1_8_grpo_found_inf_gating_source() -> None:
    src = _src("train_grpo.py")
    assert "real_steps_t = torch.zeros((), dtype=torch.float32, device=device)" in src
    assert "any_real_step = n_real_steps > 0" in src
    # device-side accumulation of real steps in the found_inf branch
    assert "1.0 - step_nonfinite.detach().reshape(()).to(torch.float32)" in src
    # skip-flag projection for the fully-skipped case
    assert "raw_model.project_quad_c_det_(skip=step_nonfinite)" in src
    # opt_step only advances inside the any_real_step branch
    block_idx = src.index("if step_did_opt:")
    block = src[block_idx : block_idx + 2200]
    assert block.index("if any_real_step:") < block.index("opt_step += max(1, n_real_steps)")
    assert block.index("if any_real_step:") < block.index("refresh_fp8_weights(model)")
    assert block.index("if any_real_step:") < block.index("rollout_decode_runner.sync_weights()")


# ---------------------------------------------------------------------------
# P1-9: train_kd min_exit_r clamp
# ---------------------------------------------------------------------------


def test_p1_9_kd_min_exit_r_clamp_source() -> None:
    src = _src("train_kd.py")
    assert "eff_min_exit_r = min(_kd_r_min_sup, max(0, cur_r - 1))" in src
    # host-side mirror of the model's nonzero-weight guard
    assert "while m < eff_min_exit_r and float(ew_cur[m]) == 0.0:" in src
    assert 'min_exit_kw["min_exit_r"] = eff_min_exit_r' in src
    # the old unconditional pass is gone
    assert 'min_exit_kw["min_exit_r"] = _kd_r_min_sup' not in src


def test_p1_9_clamp_arithmetic_r1_never_crashes() -> None:
    """Mirror of the fixed clamp: R=1 -> eff 0 (no kwarg); cur_r<=r_min_sup with
    positive weights -> guard mirror drives eff to 0."""

    def eff_min_exit_r(kd_r_min_sup: int, cur_r: int, weights: list[float]) -> int:
        eff = min(kd_r_min_sup, max(0, cur_r - 1))
        if eff > 0:
            m = 0
            while m < eff and float(weights[m]) == 0.0:
                m += 1
            eff = m
        return eff

    assert eff_min_exit_r(1, 1, [1.0]) == 0  # R=1: never passes min_exit_r>=R
    assert eff_min_exit_r(3, 2, [1 / 3, 2 / 3]) == 0  # positive weights -> no skip
    assert eff_min_exit_r(2, 4, [0.0, 0.0, 0.3, 0.7]) == 2  # dead exits still skipped
    assert eff_min_exit_r(2, 4, [0.0, 0.5, 0.2, 0.3]) == 1  # stops at first live exit


# ---------------------------------------------------------------------------
# P0-5: bench Row B dual-CE call (behavioral on CPU + source)
# ---------------------------------------------------------------------------


def test_p0_5_row_b_dual_ce_matches_two_singles_on_cpu() -> None:
    """The fixed Row B call pattern: dual(x1, x2, w, targets) -> (l1, l2),
    (l1 + l2).backward() must equal two single-exit calls, grads included."""
    import torch
    from triton_ce import triton_dual_linear_cross_entropy, triton_linear_cross_entropy

    torch.manual_seed(0)
    x1 = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(32, 16, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    targets = torch.randint(0, 32, (8,))

    loss1, loss2 = triton_dual_linear_cross_entropy(x1, x2, w, targets)
    assert isinstance(loss1, torch.Tensor) and isinstance(loss2, torch.Tensor)
    (loss1 + loss2).backward()
    dual_grads = (x1.grad.clone(), x2.grad.clone(), w.grad.clone())
    assert all(g is not None for g in dual_grads)

    x1b = x1.detach().clone().requires_grad_(True)
    x2b = x2.detach().clone().requires_grad_(True)
    wb = w.detach().clone().requires_grad_(True)
    single = triton_linear_cross_entropy(x1b, wb, targets) + triton_linear_cross_entropy(x2b, wb, targets)
    single.backward()
    assert torch.allclose(loss1.detach() + loss2.detach(), single.detach(), atol=1e-2)
    assert torch.allclose(dual_grads[0], x1b.grad, atol=1e-2)
    assert torch.allclose(dual_grads[2], wb.grad, atol=1e-2)


def test_p0_5_row_b_source() -> None:
    src = _src("bench_g4_turbo.py")
    assert "loss1, loss2 = triton_dual_linear_cross_entropy(x1, x2, w, targets)" in src
    assert "(loss1 + loss2).backward()" in src
    assert "triton_dual_linear_cross_entropy(x, w, t1, t2)" not in src
    assert (
        "triton_linear_cross_entropy(x1, w, targets) + triton_linear_cross_entropy(x2, w, targets)"
        in src
    )


# ---------------------------------------------------------------------------
# P0-6: Row E plain FP8 passes bq.t()
# ---------------------------------------------------------------------------


def test_p0_6_row_e_plain_fp8_orientation_source() -> None:
    src = _src("bench_g4_turbo.py")
    assert "torch._scaled_mm(aq, bq.t(), scale_a=ascale, scale_b=bscale.t()" in src
    assert "torch._scaled_mm(aq, bq, scale_a" not in src


def test_p0_6_scaled_mm_orientation_contract_matches_fp8_utils() -> None:
    """fp8_utils._scaled_mm_or_fallback passes b_row_q.t() ([K,N] col-major) as
    mat2; the bench must do the same for its [N,K] row-major bq."""
    fu = _src("fp8_utils.py")
    assert "b_col_q = b_row_q.t()" in fu
    bench = _src("bench_g4_turbo.py")
    assert "bq, bscale = quant_rowwise(b.t().contiguous())" in bench
    assert "torch._scaled_mm(aq, bq.t()" in bench


# ---------------------------------------------------------------------------
# P0-7: Row E MXFP8 kernel strides / scale tiles / cdiv grid / masks
# ---------------------------------------------------------------------------


def test_p0_7_mxfp8_kernel_source() -> None:
    src = _src("bench_g4_turbo.py")
    # B loaded [N,K] row-major via transposed indexing (n stride, k stride)
    assert "B_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk" in src
    # scale tiles are [BLOCK_M, BLOCK_K//32] / [BLOCK_N, BLOCK_K//32]
    assert "offs_ks = (k // 32) + tl.arange(0, BLOCK_K // 32)" in src
    assert "A_scale_ptr + offs_m[:, None] * stride_asm + offs_ks[None, :] * stride_ask" in src
    assert "B_scale_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk" in src
    # cdiv grid + masks (no floor division, no unmasked loads/stores)
    assert "grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))" in src
    assert "grid = (M // 64, N // 64)" not in src
    assert "mask=m_mask[:, None] & k_mask[None, :]" in src
    assert "tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])" in src
    # dot_scaled consumes the scale tiles with acc chaining like the reference
    assert 'acc = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc)' in src
    # launch passes the scale strides
    assert "aq.stride(0), aq.stride(1), ascale.stride(0), ascale.stride(1)," in src
    assert "bq.stride(0), bq.stride(1), bscale.stride(0), bscale.stride(1)," in src


def test_p0_7_bench_kernel_matches_reference_indexing() -> None:
    """The bench B/scale load expressions must match fp8_utils' reference kernel."""
    fu = _src("fp8_utils.py")
    bench = _src("bench_g4_turbo.py")
    for expr in (
        "B_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk",
        "BS_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk",
        "AS_ptr + offs_m[:, None] * stride_asm + offs_ks[None, :] * stride_ask",
    ):
        assert expr in fu, f"reference missing: {expr}"
        assert expr.replace("BS_ptr", "B_scale_ptr").replace("AS_ptr", "A_scale_ptr") in bench


# ---------------------------------------------------------------------------
# P1-24 + P2-6/45/46: bench aux schedule, backend wiring, dropout, cache limit
# ---------------------------------------------------------------------------


def test_p1_24_aux_uses_global_micro() -> None:
    src = _src("bench_g4_turbo.py")
    assert "def _aux(global_micro: int) -> int:" in src
    assert src.count("_aux(i * grad_accum + _m)") >= 3
    assert "aux_exit=_aux(i)" not in src
    assert "get_split_events(x, aux_last)" in src
    # schedule math unchanged: every 4th global micro picks an aux exit
    assert "global_micro % 4 == 0" in src
    assert "r_min_sup + ((global_micro // 4) % n_aux_choices)" in src


def test_p1_24_aux_schedule_shape_ga4() -> None:
    """With ga=4 the fixed schedule gives step0=[0,-1,-1,-1], step1=[1,-1,-1,-1]
    (r_min_sup=0, n_aux_choices>1) -- the train.py reference pattern."""

    def aux(gm: int, r_min_sup: int = 0, n_aux: int = 3) -> int:
        if n_aux > 0 and gm % 4 == 0:
            return r_min_sup + ((gm // 4) % n_aux)
        return -1

    ga = 4
    step0 = [aux(0 * ga + m) for m in range(ga)]
    step1 = [aux(1 * ga + m) for m in range(ga)]
    assert step0 == [0, -1, -1, -1]
    assert step1 == [1, -1, -1, -1]


def test_p2_6_fp8_backend_wired() -> None:
    src = _src("bench_g4_turbo.py")
    assert "fp8_be = fp8_be or args.fp8_backend" in src
    assert 'p.add_argument("--fp8-backend"' in src
    # E rows keep their explicit backends
    assert '"E_fp8_native_bs32"' in src and '"native"' in src
    assert '"E_fp8_mxfp8_bs32"' in src and '"mxfp8"' in src


def test_p2_45_cg_rows_zero_engram_dropout() -> None:
    src = _src("bench_g4_turbo.py")
    assert "if use_cudagraphs and getattr(model, \"engram_table\", None) is not None:" in src
    assert "model.engram_table.dropout.p = 0.0" in src


def test_p2_46_cache_size_limit_restored_in_finally() -> None:
    src = _src("bench_g4_turbo.py")
    idx = src.index("def _run_e2e_config")
    body = src[idx:]
    fin = body.index("finally:")
    tail = body[fin : fin + 900]
    assert "prev_cache_limit" in body[:fin]
    assert "torch._dynamo.config.cache_size_limit = prev_cache_limit" in tail
    assert "coordinate_descent_tuning = prev_cdt" in tail


# ---------------------------------------------------------------------------
# P1-18/19: zstd magic sniffing + streaming single-pass extract
# ---------------------------------------------------------------------------


def _make_zstd_tar(tmp: Path, step: int = 42) -> bytes:
    import zstandard

    src = tmp / "src"
    src.mkdir(exist_ok=True)
    (src / "meta.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    (src / "params.bin").write_bytes(b"\x00" * 16)
    plain = tmp / "plain.tar"
    with tarfile.open(plain, "w") as tf:
        for f in sorted(src.iterdir()):
            tf.add(f, arcname=f.name)
    return zstandard.ZstdCompressor().compress(plain.read_bytes())


def test_p1_18_zstd_tmp_download_verifies(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    zdata = _make_zstd_tar(tmp_path)
    zst = tmp_path / "ckpt_latest_jax.tar.zst"
    zst.write_bytes(zdata)
    ckpt._verify_tar_checkpoint(zst)

    # P1-18: identical bytes at an in-flight .tmp name must verify cleanly
    tmpname = tmp_path / "ckpt_latest_jax.tar.zst.123.deadbeef.tmp"
    tmpname.write_bytes(zdata)
    ckpt._verify_tar_checkpoint(tmpname)
    assert ckpt._read_checkpoint_step(zst) == 42
    assert ckpt._read_checkpoint_step(tmpname) == 42

    bad = tmp_path / "ckpt_bad.tar.zst.9.x.tmp"
    bad.write_bytes(b"notazstdstream")
    with pytest.raises(ValueError):
        ckpt._verify_tar_checkpoint(bad)


def test_p1_18_magic_sniff_helpers(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    zdata = _make_zstd_tar(tmp_path)
    zst = tmp_path / "x.tar.zst"
    zst.write_bytes(zdata)
    assert ckpt._sniff_zstd_magic(zst) is True
    assert ckpt._is_zstd_tar(zst) is True
    plain = tmp_path / "x.tar"
    plain.write_bytes(b"\x00" * 32)
    assert ckpt._sniff_zstd_magic(plain) is False
    assert ckpt._is_zstd_tar(plain) is False
    assert ckpt._sniff_zstd_magic(tmp_path / "missing") is False


def test_p1_19_single_pass_streaming_extract(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    zdata = _make_zstd_tar(tmp_path, step=7)
    zst = tmp_path / "ckpt.tar.zst"
    zst.write_bytes(zdata)
    dst = tmp_path / "out"
    dst.mkdir()
    with ckpt._open_tar_reader(zst) as tf:
        ckpt._extract_tar_single_pass(tf, dst)
    assert json.loads((dst / "meta.json").read_text())["step"] == 7
    assert (dst / "params.bin").read_bytes() == b"\x00" * 16


def test_p1_19_single_pass_rejects_unsafe_paths(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    evil = tmp_path / "evil.tar"
    with tarfile.open(evil, "w") as tf:
        data = b"x"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        import io

        tf.addfile(info, io.BytesIO(data))
    dst = tmp_path / "out2"
    dst.mkdir()
    with ckpt._open_tar_reader(evil) as tf:
        with pytest.raises(ValueError):
            ckpt._extract_tar_single_pass(tf, dst)
    assert not (tmp_path / "escape.txt").exists()


def test_p1_19_extract_tar_fallback_uses_single_pass() -> None:
    src = _src("jax_pretrain/checkpoint.py")
    idx = src.index("def _extract_tar(")
    body = src[idx : idx + 700]
    assert "_extract_tar_single_pass(tf, dst_dir)" in body
    assert "getmembers()" not in body


# ---------------------------------------------------------------------------
# P1-20/21: eot restore order + auto-resume ValueError quarantine
# ---------------------------------------------------------------------------


def test_p1_20_eot_restore_before_structural_check() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    assert src.index("P1-20") < src.index("mismatches = _structural_config_mismatches")
    # exactly one restore site now (moved up, not duplicated)
    assert src.count("restored eot_token_ids=") == 1


def test_p1_20_eot_override_applies() -> None:
    from config import get_preset_config
    from jax_pretrain.train_tpu import _apply_eot_token_override, _parse_eot_token_spec

    assert _parse_eot_token_spec("248046") == (248046,)
    assert _parse_eot_token_spec("248044, 248046") == (248044, 248046)
    cfg = get_preset_config("looped_engram_50m_v4")
    ids = _apply_eot_token_override(cfg, "248046")
    assert ids == (248046,)
    assert cfg.eot_token_id == 248046
    assert tuple(cfg.eot_token_ids) == (248046,)


def test_p1_21_quarantine_unreadable_checkpoints(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt

    src = tmp_path / "src"
    src.mkdir()
    (src / "meta.json").write_text(json.dumps({"step": 7}), encoding="utf-8")
    good = tmp_path / "ckpt_latest_jax.tar"
    with tarfile.open(good, "w") as tf:
        tf.add(src / "meta.json", arcname="meta.json")
    bad = tmp_path / "ckpt_step_999.tar"
    bad.write_bytes(b"truncated-garbage")
    (tmp_path / "xla_cache.tar").write_bytes(b"not-a-checkpoint")
    (tmp_path / "ckpt_step_1000.tar.tmp").write_bytes(b"partial")

    q = ckpt.quarantine_unreadable_checkpoints(tmp_path)
    assert [p.name for p in q] == ["ckpt_step_999.tar.quarantine"]
    assert good.exists()
    assert (tmp_path / "xla_cache.tar").exists()
    assert (tmp_path / "ckpt_step_1000.tar.tmp").exists()
    # second run is a no-op (already quarantined)
    assert ckpt.quarantine_unreadable_checkpoints(tmp_path) == []


def test_p1_21_auto_resume_catches_value_error_source() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    # P1-5 (Branch C): both the download AND the load are now guarded by the
    # broader exception tuple (ValueError, tarfile.TarError, RemoteCheckpointError)
    # so a truncated/corrupt tar can never kill `--resume auto` before step 1.
    upgraded = "except (ValueError, tarfile.TarError, ckpt.RemoteCheckpointError) as err:"
    assert src.count(upgraded) == 2, "download and load must both catch the broader tuple"

    # download boundary
    idx = src.index("ckpt_path = ckpt.download_checkpoint(")
    body = src[idx : idx + 1800]
    assert "except FileNotFoundError:" in body
    assert upgraded in body
    assert "quarantine_unreadable_checkpoints(out_dir)" in body
    i_upg = body.index(upgraded)
    assert body.index("except FileNotFoundError:") < i_upg
    assert "ckpt_path = None" in body[i_upg:]

    # load boundary (P1-5: same tuple covers tarfile.ReadError from load)
    lidx = src.index("state = ckpt.load_jax_checkpoint(")
    lbody = src[lidx : lidx + 1800]
    assert upgraded in lbody
    assert "quarantine_unreadable_checkpoints(out_dir)" in lbody
    li = lbody.index(upgraded)
    assert "state = None" in lbody[li:]


# ---------------------------------------------------------------------------
# P1-22: async backup manager / checkpoint writer stop + payload release
# ---------------------------------------------------------------------------


def test_p1_22_backup_manager_join_stops_thread_and_releases(tmp_path: Path) -> None:
    import train

    mgr = train._AsyncBackupManager()
    ckpt_file = tmp_path / "ckpt.pt"
    ckpt_file.write_bytes(b"weights")
    backup_dir = tmp_path / "backup"
    mgr.submit(ckpt_file, backup_dir=str(backup_dir))
    mgr.join()
    assert (backup_dir / "ckpt.pt").read_bytes() == b"weights"
    assert mgr._thread is None or not mgr._thread.is_alive()
    # submit after close() restarts cleanly (sentinel cleared)
    ckpt2 = tmp_path / "ckpt2.pt"
    ckpt2.write_bytes(b"w2")
    mgr.submit(ckpt2, backup_dir=str(backup_dir))
    mgr.join()
    assert (backup_dir / "ckpt2.pt").read_bytes() == b"w2"
    assert mgr._thread is None or not mgr._thread.is_alive()


def test_p1_22_writer_join_stops_thread_and_releases_payload(tmp_path: Path) -> None:
    import torch
    import train

    writer = train._AsyncCheckpointWriter()
    payload = _Payload({"step": 1, "tensor": torch.zeros(1024)})
    ref = weakref.ref(payload)
    tensor_ref = weakref.ref(payload["tensor"])
    path = tmp_path / "ckpt.pt"
    writer.submit(payload, path)
    writer.join()
    assert path.exists()
    assert writer._thread is None or not writer._thread.is_alive()
    del payload
    gc.collect()
    assert ref() is None, "writer thread frame still retains the payload"
    assert tensor_ref() is None, "writer thread frame still retains the payload tensor"


def test_p1_22_close_idempotent_and_restartable(tmp_path: Path) -> None:
    import train

    writer = train._AsyncCheckpointWriter()
    writer.close()  # no thread yet: must not raise
    writer.close()
    path = tmp_path / "a.pt"
    writer.submit({"x": 1}, path)
    writer.join()
    assert path.exists()
    writer.close()
    assert writer._thread is None


def test_p1_22_source_sentinel_and_dels() -> None:
    src = _src("train.py")
    assert src.count("if self._pending is None and self._stop:") == 2
    assert "del item, path, backup_dir, backup_url" in src
    assert "del item, payload, path, hardlinks, rotate_keep, rotate_dir, backup_dir, backup_url" in src
    assert src.count("self._stop = False  # P1-22: restarting after close() clears the sentinel") == 2


# ---------------------------------------------------------------------------
# P1-23: curl --config - header escaping / validation
# ---------------------------------------------------------------------------


def test_p1_23_curl_config_quote_escapes() -> None:
    import train

    assert train._curl_config_quote('a"b') == 'a\\"b'
    assert train._curl_config_quote("a\\b") == "a\\\\b"
    assert train._curl_config_quote('a"b\\c') == 'a\\"b\\\\c'
    with pytest.raises(ValueError):
        train._curl_config_quote("a\nb")
    with pytest.raises(ValueError):
        train._curl_config_quote("a\rb")


def test_p1_23_backup_checkpoint_escapes_header_in_stdin(monkeypatch, tmp_path: Path) -> None:
    import train

    monkeypatch.setenv("CP_HKUB_HEADER", 'X-Test: a"b\\c')
    monkeypatch.delenv("CP_HKUB_USER", raising=False)
    monkeypatch.delenv("CP_HKUB_TOKEN", raising=False)
    monkeypatch.delenv("CP_HKUB_TOKEN_FILE", raising=False)

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(train.subprocess, "run", fake_run)
    f = tmp_path / "ckpt.pt"
    f.write_bytes(b"w")
    train.backup_checkpoint(f, backup_url="http://127.0.0.1:9/upload")
    assert captured["input"] is not None
    assert 'header = "X-Test: a\\"b\\\\c"' in captured["input"]
    assert "--config" in captured["cmd"]
    assert captured["cmd"][-1].startswith("http://127.0.0.1:9/upload")


def test_p1_23_newline_header_injection_rejected(monkeypatch, tmp_path: Path) -> None:
    import train

    monkeypatch.setenv("CP_HKUB_HEADER", "X-Test: a\nX-Evil: b")
    monkeypatch.delenv("CP_HKUB_USER", raising=False)
    monkeypatch.delenv("CP_HKUB_TOKEN", raising=False)
    monkeypatch.delenv("CP_HKUB_TOKEN_FILE", raising=False)
    headers = train._cp_hkub_auth_headers()
    assert headers == {}, headers

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(train.subprocess, "run", fake_run)
    f = tmp_path / "ckpt.pt"
    f.write_bytes(b"w")
    train.backup_checkpoint(f, backup_url="http://127.0.0.1:9/upload")
    assert "--config" not in captured["cmd"]
    assert captured["input"] is None


def test_p1_23_curl_end_to_end_local_server(tmp_path: Path) -> None:
    """Escaped header survives a real curl --config - round trip (P1-23 repro)."""
    import http.server
    import threading

    import train

    received: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_PUT(self):
            received.append(self.headers.get("X-Test", ""))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        os.environ["CP_HKUB_HEADER"] = 'X-Test: a"b'
        os.environ.pop("CP_HKUB_USER", None)
        os.environ.pop("CP_HKUB_TOKEN", None)
        os.environ.pop("CP_HKUB_TOKEN_FILE", None)
        f = tmp_path / "ckpt.pt"
        f.write_bytes(b"payload")
        train.backup_checkpoint(f, backup_url=f"http://127.0.0.1:{port}/u")
    finally:
        server.shutdown()
        os.environ.pop("CP_HKUB_HEADER", None)
    assert received == ['a"b'], received


# ---------------------------------------------------------------------------
# P1-25: run_g4.sh flags
# ---------------------------------------------------------------------------


def test_p1_25_run_g4_fp8_ce_args_in_kd_and_sft() -> None:
    src = _src("run_g4.sh")
    lines = src.splitlines()
    backend_idx = [i for i, l in enumerate(lines) if "FP8_BACKEND_ARGS[@]" in l]
    ce_idx = [i for i, l in enumerate(lines) if "FP8_CE_ARGS[@]" in l]
    # 5 train invocations (ablation, pretrain, KD, SFT-as-KD, SFT): each has
    # exactly one backend line and one CE line, CE immediately after backend.
    assert len(backend_idx) == 5, backend_idx
    assert len(ce_idx) == 5, ce_idx
    for b, c in zip(backend_idx, ce_idx):
        assert c == b + 1, (b, c)
    # no adjacent duplicate backend lines anywhere
    for a, b in zip(backend_idx, backend_idx[1:]):
        assert b > a + 1


def test_p1_25_curl_max_time_raised() -> None:
    src = _src("run_g4.sh")
    assert "--max-time 1800" in src
    assert "--max-time 600" not in src


def test_p1_25_bash_n_clean() -> None:
    out = subprocess.run(["bash", "-n", "run_g4.sh"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# ---------------------------------------------------------------------------
# P1-27/28: train_tpu cleanup nesting + rng rollback / skip policy
# ---------------------------------------------------------------------------


def test_p1_27_nested_cleanup_finally_source() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    assert "P1-27" in src
    cleanup = src.rindex("_join_saves()")
    fin = src.index("finally:", cleanup)
    uploader = src.index("if uploader is not None:", cleanup)
    metrics = src.index("if metrics_file is not None:", cleanup)
    loader = src.index("if loader is not None:", cleanup)
    # the inner finally (guard) sits between the join and the uploader drain,
    # so uploader/metrics/loader cleanup runs even when _join_saves raises
    assert cleanup < fin < uploader < metrics < loader
    assert "try:\n            if save_writer is not None:" in src


def test_p1_28_rng_rollback_in_both_step_impls_source() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    assert src.count('metrics["finite"], lambda _: next_key, lambda _: rng_key') == 2
    assert src.count("out_key = jax.lax.cond(") == 2
    assert "next_key, subkey = jax.random.split(rng_key)" in src
    assert "(grads, next_key, final_ema), (losses, final_losses) = jax.lax.scan" in src


def test_p1_28_sync_path_skips_like_async_source() -> None:
    """P2-32 (Branch C) refactored the sync non-finite path: instead of
    `continue`-ing past the boundary blocks, a non-finite step now falls
    through to the SHARED state advancement (so eval/ckpt/stable-end boundary
    actions are not silently dropped) while only the per-step loss log is
    gated. Verify the actual upgraded behavior:
    1. the in-step guard still rolls back rng_key on non-finite (skip, not retry);
    2. the sync path advances step/data/tokens past the bad batch exactly like
       the async path (shared advancement block, no `continue` before it);
    3. only the loss log is skipped on non-finite boundary steps."""
    src = _src("jax_pretrain/train_tpu.py")

    # (1) in-step rng_key rollback: non-finite -> old key returned (skip, not retry)
    assert src.count('metrics["finite"], lambda _: next_key, lambda _: rng_key') == 2

    # (2) shared state advancement: finite and non-finite paths alike
    adv = "Shared state advancement (finite and non-finite paths alike, P1-28:"
    assert src.count(adv) == 1
    sidx = src.index(adv)
    block = src[sidx : sidx + 600]
    assert "trained_data_state = mb_data_state" in block
    assert "step = next_step" in block
    assert "tokens_seen += tokens_per_step" in block

    # the non-finite sync path falls through to the shared advancement
    # (P2-32: boundary actions must not be dropped) -- no `continue` between
    # the non-finite warning and the shared advancement block.
    nfidx = src.index("step_was_nonfinite = not finite")
    assert nfidx < sidx, "non-finite handling must precede shared advancement"
    assert "continue" not in src[nfidx:sidx], (
        "P2-32: non-finite sync path must fall through to boundary actions, "
        "not `continue` past them"
    )

    # (3) only the per-step loss log is gated on non-finite boundary steps
    assert "if is_log_step and not step_was_nonfinite:" in src


def test_p1_28_rng_rollback_semantics_on_cpu() -> None:
    """Behavioral mirror of the in-step cond: non-finite -> old key returned."""
    import jax
    import jax.numpy as jnp

    def step(rng_key, finite):
        next_key, subkey = jax.random.split(rng_key)
        out_key = jax.lax.cond(finite, lambda _: next_key, lambda _: rng_key, operand=None)
        return out_key, subkey

    k = jax.random.PRNGKey(0)
    k_finite, _ = step(k, True)
    k_skip, _ = step(k, False)
    assert not jnp.array_equal(k_finite, k)
    assert jnp.array_equal(k_skip, k), "non-finite step must roll the key back"


# ---------------------------------------------------------------------------
# P2-43/44: MFU window division + num_loops estimator + warmup shapes
# ---------------------------------------------------------------------------


def test_p2_43_estimator_num_loops_override() -> None:
    from config import get_preset_config
    from train import _estimate_looped_flops_per_token

    cfg = get_preset_config("looped_engram_50m")
    f_default = _estimate_looped_flops_per_token(cfg, 128, "full")
    f_r4 = _estimate_looped_flops_per_token(cfg, 128, "full", num_loops=4)
    f_r2 = _estimate_looped_flops_per_token(cfg, 128, "full", num_loops=2)
    assert f_default == f_r4
    assert f_r2 < f_r4, "fewer loops must score fewer FLOPs"
    # non-looped variants ignore the override
    plain = get_preset_config("plain_50m")
    assert _estimate_looped_flops_per_token(plain, 128, "full") == _estimate_looped_flops_per_token(
        plain, 128, "full", num_loops=2
    )


def test_p2_43_mfu_window_division_source() -> None:
    src = _src("train.py")
    assert "flops_since_log += (" in src
    assert "achieved_tflops = flops_since_log / dt / 1e12" in src
    assert "num_loops=eff_loops" in src
    assert "flops_step = (" not in src


def test_p2_44_warmup_actual_shapes_and_aux_exits_source() -> None:
    src = _src("train.py")
    assert "w_bs = min(b_bs, 2)" not in src
    assert "x_w = torch.randint(0, cfg.vocab_size, (b_bs, b_seq), device=device)" in src
    assert "aux_exits_w = [-1]" in src
    assert "aux_exits_w.append(_aux_exit_tensors[r_min_sup_w])" in src
    assert "aux_exit=aux_w" in src


# ---------------------------------------------------------------------------
# P2-47/48: _TmpShardCache races and lifecycle (behavioral)
# ---------------------------------------------------------------------------


def _write_u32(dst: Path) -> None:
    dst.write_bytes(np.arange(64, dtype=np.uint32).tobytes())


def test_p2_47_open_memmap_survives_eviction_pressure(tmp_path: Path) -> None:
    from jax_pretrain.data import _TmpShardCache

    cache = _TmpShardCache(tmp_path, max_shards=1)
    stop = False

    def evictor() -> None:
        i = 0
        while not stop:
            cache.get(f"evict_{i}", _write_u32)
            i += 1

    t = threading.Thread(target=evictor, daemon=True)
    t.start()
    try:
        for _ in range(200):
            mm = cache.open_memmap("target", _write_u32)
            assert len(mm) == 64
            assert int(mm[63]) == 63
            mm._mmap.close()
    finally:
        stop = True
        t.join(timeout=10)
    assert not t.is_alive()


def test_p2_47_open_memmap_basic(tmp_path: Path) -> None:
    from jax_pretrain.data import _TmpShardCache

    cache = _TmpShardCache(tmp_path, max_shards=2)
    mm = cache.open_memmap("a", _write_u32)
    assert len(mm) == 64 and int(mm[0]) == 0 and int(mm[63]) == 63
    mm._mmap.close()


def test_p2_48_clear_and_close_leave_active_set(tmp_path: Path) -> None:
    from jax_pretrain.data import _ACTIVE_CACHE_FILES, _TmpShardCache

    cache = _TmpShardCache(tmp_path, max_shards=2)
    f = cache.get("x", _write_u32)
    assert f.resolve() in _ACTIVE_CACHE_FILES
    cache.clear()
    assert f.resolve() not in _ACTIVE_CACHE_FILES
    assert not f.exists()
    f2 = cache.get("y", _write_u32)
    assert f2.resolve() in _ACTIVE_CACHE_FILES
    cache.close()
    assert f2.resolve() not in _ACTIVE_CACHE_FILES
    assert not f2.exists()


def test_p2_48_pid_scoped_sweep(tmp_path: Path) -> None:
    import os

    from jax_pretrain.data import _TmpShardCache, _cache_file_owner_pid, _pid_alive

    assert _cache_file_owner_pid("jxcache_12345_abc123_deadbeef_shard.bin") == 12345
    assert _cache_file_owner_pid("jxcache_12345_abc.bin.999.x.tmp") == 12345
    assert _cache_file_owner_pid("other.bin") is None
    assert _pid_alive(os.getpid()) is True
    assert _pid_alive(99999999) is False

    live = tmp_path / f"jxcache_{os.getpid()}_zzzzzz_0123456789abcdef_shard.bin"
    live.write_bytes(b"\x00" * 16)
    dead = tmp_path / "jxcache_99999999_zzzzzz_0123456789abcdef_shard.bin"
    dead.write_bytes(b"\x00" * 16)
    raw = tmp_path / "train_000.bin"
    raw.write_bytes(b"\x01" * 16)
    _ = _TmpShardCache(tmp_path, max_shards=2)
    assert live.exists(), "live-pid file must survive the sweep"
    assert not dead.exists(), "dead-pid file must be swept"
    assert raw.exists(), "non-prefixed shard must never be swept"


def test_p2_48_baseexception_wakes_single_flight_waiters(tmp_path: Path) -> None:
    from jax_pretrain.data import _TmpShardCache

    class Boom:
        def __call__(self, dst: Path) -> None:
            raise KeyboardInterrupt("boom")

    cache = _TmpShardCache(tmp_path, max_shards=2)
    errs: list[str] = []

    def waiter() -> None:
        try:
            cache.get("k", Boom())
        except BaseException as e:  # noqa: BLE001
            errs.append(type(e).__name__)

    wt = threading.Thread(target=waiter)
    wt.start()
    time.sleep(0.05)
    with pytest.raises(KeyboardInterrupt):
        cache.get("k", Boom())
    wt.join(timeout=10)
    assert not wt.is_alive(), "waiter hung after BaseException in producer"
    assert errs == ["KeyboardInterrupt"]


def test_p2_48_sibling_cache_same_process_preserved(tmp_path: Path) -> None:
    from jax_pretrain.data import _TmpShardCache

    c1 = _TmpShardCache(tmp_path, max_shards=2)
    f1 = c1.get("shard_a", _write_u32)
    _c2 = _TmpShardCache(tmp_path, max_shards=2)
    assert f1.is_file(), "sibling cache in same process must not delete active files"


# ---------------------------------------------------------------------------
# P2-49/50/51/52: url join, HLO dtype check, xla cache atomicity, rollback
# ---------------------------------------------------------------------------


def test_p2_49_join_url_path_preserves_query() -> None:
    from jax_pretrain import checkpoint as ckpt

    assert (
        ckpt._join_url_path("https://h/put?token=abc", "ckpt_latest_jax.tar")
        == "https://h/put/ckpt_latest_jax.tar?token=abc"
    )
    assert ckpt._join_url_path("https://h/base/", "a b.tar") == "https://h/base/a%20b.tar"
    assert ckpt._join_url_path("https://h", "x.tar") == "https://h/x.tar"
    # the old query-mangling join pattern is gone from both files
    for name in ("jax_pretrain/train_tpu.py", "jax_pretrain/checkpoint.py"):
        src = _src(name)
        assert 'backup_url.rstrip("/")' not in src, name
        assert 'args.backup_url.rstrip' not in src, name
        assert 'f"{base}/{name}"' not in src, name


def test_p2_50_hlo_dot_dtype_check() -> None:
    from jax_pretrain.train_tpu import _hlo_dot_keeps_dtype

    native = (
        "module {\n"
        "  func.func public @main(%arg0: tensor<4x4xf8e4m3fn>) -> tensor<4x4xf8e4m3fn> {\n"
        "    %0 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [1] x [0] : "
        "(tensor<4x4xf8e4m3fn>, tensor<4x4xf8e4m3fn>) -> tensor<4x4xf8e4m3fn>\n"
        "    return %0 : tensor<4x4xf8e4m3fn>\n  }\n}"
    )
    upcast = (
        "module {\n"
        "  func.func public @main(%arg0: tensor<4x4xf8e4m3fn>) -> tensor<4x4xbf16> {\n"
        "    %0 = stablehlo.convert %arg0 : (tensor<4x4xf8e4m3fn>) -> tensor<4x4xbf16>\n"
        "    %1 = stablehlo.dot_general %0, %0, contracting_dims = [1] x [0] : "
        "(tensor<4x4xbf16>, tensor<4x4xbf16>) -> tensor<4x4xbf16>\n"
        "    return %1 : tensor<4x4xbf16>\n  }\n}"
    )
    # P2-28: tokens is a tuple (backend HLO prints int8 as `s8`, StableHLO as `i8`)
    assert _hlo_dot_keeps_dtype(native, ("f8e4m3fn",)) is True
    assert _hlo_dot_keeps_dtype(upcast, ("f8e4m3fn",)) is False, "upcast must not false-positive"
    assert _hlo_dot_keeps_dtype(upcast, ("bf16",)) is True
    assert _hlo_dot_keeps_dtype("no dot here f8e4m3fn", ("f8e4m3fn",)) is False
    # old substring test would have passed the upcast case:
    assert "f8e4m3fn" in upcast.lower()

    # P2-28: backend HLO form -- result dtype prefix on the dot instruction line
    backend_native = (
        "HloModule module:\n"
        "ENTRY %main (a: f8e4m3fn[4,4], b: f8e4m3fn[4,4]) -> f8e4m3fn[4,4] {\n"
        "  %a = f8e4m3fn[4,4]{1,0} parameter(0)\n"
        "  %b = f8e4m3fn[4,4]{1,0} parameter(1)\n"
        "  ROOT %dot.1 = f8e4m3fn[4,4]{1,0} dot(%a, %b), lhs_batch_dims={}, lhs_contracting_dims={1}, rhs_batch_dims={}, rhs_contracting_dims={0}\n"
        "}"
    )
    backend_upcast = backend_native.replace(
        "ROOT %dot.1 = f8e4m3fn[4,4]{1,0} dot(", "ROOT %dot.1 = f32[4,4]{1,0} dot("
    )
    backend_int8_s8 = backend_native.replace("f8e4m3fn", "s8")
    assert _hlo_dot_keeps_dtype(backend_native, ("f8e4m3fn",)) is True
    assert _hlo_dot_keeps_dtype(backend_upcast, ("f8e4m3fn",)) is False, (
        "backend HLO upcast dot (f32 result) must not false-positive"
    )
    # int8: backend prints `s8`, StableHLO prints `i8` -- both must match
    assert _hlo_dot_keeps_dtype(backend_int8_s8, ("i8", "s8")) is True
    assert _hlo_dot_keeps_dtype(backend_int8_s8, ("i8",)) is False, (
        "`i8` alone must not match backend `s8` -- exact tuple membership, not substring"
    )


def test_p2_50_microbench_uses_dot_operand_check_source() -> None:
    """P2-28 (Branch C) upgraded the microbench gate: it now inspects the
    BACKEND HLO (what actually runs on device, via `_compiled_hlo_texts`)
    in addition to the StableHLO, and `_hlo_dot_keeps_dtype` accepts a tuple
    of tokens (backend HLO prints int8 as `s8`, StableHLO as `i8`)."""
    src = _src("jax_pretrain/train_tpu.py")
    # backend HLO texts are collected (backend first, StableHLO fallback)
    assert "hlo_texts = _compiled_hlo_texts(lowered, compiled)" in src
    # the gate calls the dot-operand check over ALL collected HLO texts
    assert '"hlo_keeps_dtype": any(' in src
    assert "_hlo_dot_keeps_dtype(t, tokens) for t in hlo_texts" in src
    assert "tokens = _LOW_PRECISION_HLO_TOKENS[name]" in src
    # int8 token tuple covers both StableHLO `i8` and backend HLO `s8`
    assert '"int8": ("i8", "s8")' in src
    # the old single-text call and the old plain substring test are gone
    assert '"hlo_keeps_dtype": _hlo_dot_keeps_dtype(hlo_text, _LOW_PRECISION_HLO_TOKENS[name])' not in src
    assert '"hlo_keeps_dtype": _LOW_PRECISION_HLO_TOKENS[name] in hlo_text' not in src


def test_p2_51_extract_tar_into_dir_atomic(tmp_path: Path) -> None:
    from jax_pretrain import checkpoint as ckpt
    from jax_pretrain.train_tpu import _extract_tar_into_dir_atomic

    src = tmp_path / "src"
    src.mkdir()
    (src / "new.txt").write_text("new")
    tar_path = tmp_path / "cache.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(src / "new.txt", arcname="new.txt")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "stale.txt").write_text("stale")
    _extract_tar_into_dir_atomic(tar_path, cache_dir)
    assert (cache_dir / "new.txt").read_text() == "new"
    assert not (cache_dir / "stale.txt").exists(), "old cache must be replaced"
    assert not list(tmp_path.glob("cache.staging.*"))
    assert not list(tmp_path.glob("cache.old.*"))

    # failed extraction leaves the previous cache intact
    bad = tmp_path / "bad.tar"
    bad.write_bytes(b"not a tar")
    with pytest.raises(Exception):
        _extract_tar_into_dir_atomic(bad, cache_dir)
    assert (cache_dir / "new.txt").read_text() == "new"


def test_p2_51_persist_mirror_atomic_source() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    idx = src.index("def _persist_xla_cache")
    body = src[idx : idx + 2200]
    assert "tmp_dst = dst.with_name(" in body
    assert "os.replace(tmp_dst, dst)" in body
    assert "shutil.copy2(tar_path, dst)" not in body


def test_p2_52_rollback_projection_only_on_commit_source() -> None:
    src = _src("jax_pretrain/train_tpu.py")
    idx = src.index("def _apply(")
    body = src[idx : src.index("if grad_accum == 1:", idx)]
    commit = body.index("def _commit(_):")
    rollback = body.index("def _rollback(_):")
    assert body.index("project_quad_c_det(new_p)", commit) < rollback
    assert "new_p = project_quad_c_det(new_p)" in body[commit:rollback]
    assert "return new_p, new_opt_state" in body[commit:rollback]
    assert "project_quad_c_det(" not in body[rollback:]
    assert "new_params = project_quad_c_det(new_params)" not in body


def test_p2_52_rollback_preserves_out_of_range_raw_on_cpu() -> None:
    """Behavioral mirror: lax.cond(commit->project, rollback->identity) keeps a
    legacy out-of-range raw value untouched on a non-finite step."""
    import jax
    import jax.numpy as jnp
    from jax_pretrain.model import QUAD_C_DET_PROJ_MAX, project_quad_c_det

    params = {"quad_c_det": jnp.array(3.9, dtype=jnp.float32), "w": jnp.array([1.0])}

    def apply(finite):
        def _commit(_):
            return project_quad_c_det(params), None

        def _rollback(_):
            return params, None

        new_params, _ = jax.lax.cond(finite, _commit, _rollback, operand=None)
        return new_params

    rolled_back = apply(False)
    assert float(rolled_back["quad_c_det"]) == pytest.approx(3.9)
    committed = apply(True)
    assert float(committed["quad_c_det"]) == pytest.approx(QUAD_C_DET_PROJ_MAX)


# ===========================================================================
# r2 branch B (fix/w2-r2-trainers-model) trainer / run_g4.sh regression tests
# Ledger: /root/memory/bots/researcher/kairo-w2-bughunt-r2-2026-12-31.md
#   P1-4  centralized fp8-ce resolve across all 4 trainers + ALLOW_FP8_CE_MUON
#   P2-21 clip_coef cleared even on GradScaler-skipped steps
#   P2-24 EMA refresh inside try/finally
#   P2-25 warmup rng restore + zero_grad in finally; start/end loops only
#   P2-26 nested async writer/backup joins
# ===========================================================================


def _args_ns(**kw):
    import argparse

    defaults = dict(
        no_fp8_ce=False,
        fp8_ce=False,
        allow_fp8_ce_with_muon=False,
        optimizer="adamw",
    )
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def _cfg_stub(**kw):
    import argparse

    defaults = dict(ce_backend="auto", d_emb=64, fp8_ce=False, use_quad_rbf_head=True)
    defaults.update(kw)
    return argparse.Namespace(**defaults)


def test_r2_p1_4_centralized_resolve_shared_by_all_four_trainers() -> None:
    import optim as optim_mod

    for fname in ("train.py", "train_kd.py", "train_sft.py", "train_grpo.py"):
        src = _src(fname)
        assert "resolve_fp8_ce_flag" in src, f"{fname} does not use the centralized resolve"
    # train.py keeps its public resolve_fp8_ce wrapper (checkpoint inheritance)
    assert "def resolve_fp8_ce(" in _src("train.py")
    assert "inherit_checkpoint=True" in _src("train.py")
    for fname, stage in (("train_kd.py", "kd"), ("train_sft.py", "sft"), ("train_grpo.py", "grpo")):
        src = _src(fname)
        assert f'stage="{stage}"' in src, f"{fname} missing stage label"
        assert "inherit_checkpoint=False" in src


def test_r2_p1_4_muon_guard_disables_fp8_ce_without_allow_flag() -> None:
    from optim import resolve_fp8_ce_flag

    cfg = _cfg_stub()
    enabled = resolve_fp8_ce_flag(
        cfg, _args_ns(fp8_ce=True, optimizer="muon"), stage="kd", quad_rbf_effective=True
    )
    assert enabled is False and cfg.fp8_ce is False
    # explicit allow flag re-enables it (CPU host: no CUDA eligibility gate)
    cfg = _cfg_stub()
    enabled = resolve_fp8_ce_flag(
        cfg,
        _args_ns(fp8_ce=True, optimizer="muon", allow_fp8_ce_with_muon=True),
        stage="kd",
        quad_rbf_effective=True,
    )
    assert enabled is True and cfg.fp8_ce is True


def test_r2_p1_4_backend_and_quad_guards() -> None:
    from optim import resolve_fp8_ce_flag

    # non-fp8 ce_backend force-disables
    cfg = _cfg_stub(ce_backend="chunked")
    assert resolve_fp8_ce_flag(cfg, _args_ns(fp8_ce=True), stage="sft") is False
    # non-quad run: fp8_ce is inert -> force-disabled, never persisted as active
    cfg = _cfg_stub(use_quad_rbf_head=False)
    assert (
        resolve_fp8_ce_flag(cfg, _args_ns(fp8_ce=True), stage="grpo", quad_rbf_effective=False)
        is False
    )
    assert cfg.fp8_ce is False
    # --no-fp8-ce wins over --fp8-ce
    cfg = _cfg_stub()
    assert (
        resolve_fp8_ce_flag(cfg, _args_ns(fp8_ce=True, no_fp8_ce=True), stage="kd") is False
    )


def test_r2_p1_4_kd_sft_grpo_default_off_and_do_not_inherit() -> None:
    from optim import resolve_fp8_ce_flag

    # checkpoint config had fp8_ce=True but no CLI opt-in -> forced OFF
    cfg = _cfg_stub(fp8_ce=True)
    assert resolve_fp8_ce_flag(cfg, _args_ns(), stage="kd", inherit_checkpoint=False) is False
    assert cfg.fp8_ce is False
    # pretrain inherits from checkpoint fp8_meta
    cfg = _cfg_stub()
    payload = {"fp8": {"fp8_ce": True}}
    assert (
        resolve_fp8_ce_flag(
            cfg, _args_ns(), stage="pretrain", resume_payload=payload, inherit_checkpoint=True
        )
        is True
    )
    # resume payload WITHOUT fp8_ce meta falls back to the cfg default (matches
    # the original train.py resolve_fp8_ce precedence)
    cfg = _cfg_stub(fp8_ce=True)
    assert (
        resolve_fp8_ce_flag(
            cfg, _args_ns(), stage="pretrain", resume_payload={"fp8": {}}, inherit_checkpoint=True
        )
        is True
    )
    cfg = _cfg_stub(fp8_ce=False)
    assert (
        resolve_fp8_ce_flag(
            cfg, _args_ns(), stage="pretrain", resume_payload={"fp8": {}}, inherit_checkpoint=True
        )
        is False
    )


def test_r2_p1_4_all_trainers_parse_allow_fp8_ce_with_muon() -> None:
    for fname in ("train.py", "train_kd.py", "train_sft.py", "train_grpo.py"):
        assert "--allow-fp8-ce-with-muon" in _src(fname), fname


def test_r2_p1_4_run_g4_allow_fp8_ce_muon_passthrough() -> None:
    src = _src("run_g4.sh")
    assert 'ALLOW_FP8_CE_MUON="${ALLOW_FP8_CE_MUON:-0}"' in src
    assert "--allow-fp8-ce-muon) ALLOW_FP8_CE_MUON=1; shift ;;" in src
    assert "FP8_CE_ARGS+=(--allow-fp8-ce-with-muon)" in src
    # the muon warning fires when fp8-ce is on with the default optimizer
    assert "OPTIMIZER" in src and "force-disabled" in src
    # bash syntax still valid
    r = subprocess.run(["bash", "-n", "run_g4.sh"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_r2_p1_4_run_g4_fp8_ce_args_behavior() -> None:
    """Extract the FP8_CE_ARGS block and evaluate it under bash with different
    env combos to prove the pass-through logic (not just its text)."""
    src = _src("run_g4.sh")
    start = src.index("FP8_CE_ARGS=()")
    # the block ends at the outer `fi` that follows the muon warning echoes
    anchor = src.index('echo "[g4]          unless ALLOW_FP8_CE_MUON=1')
    end = src.index("\nfi", anchor) + 3
    block = src[start:end]
    script = (
        'OPTIMIZER="${OPTIMIZER:-muon}"\n'
        'USE_FP8_CE="${USE_FP8_CE:-0}"\n'
        'ALLOW_FP8_CE_MUON="${ALLOW_FP8_CE_MUON:-0}"\n'
        + block
        + '\nprintf "%s\\n" "${FP8_CE_ARGS[@]}"\n'
    )
    def run(env):
        r = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, env={**os.environ, **env}
        )
        assert r.returncode == 0, r.stderr
        return [l for l in r.stdout.splitlines() if l.startswith("--")]

    assert run({"USE_FP8_CE": "0"}) == []
    assert run({"USE_FP8_CE": "1", "OPTIMIZER": "adamw"}) == ["--fp8-ce"]
    # muon + fp8-ce without allow: only --fp8-ce (trainer force-disables it)
    assert run({"USE_FP8_CE": "1", "OPTIMIZER": "muon"}) == ["--fp8-ce"]
    # muon + allow: both flags travel together
    assert run({"USE_FP8_CE": "1", "OPTIMIZER": "muon", "ALLOW_FP8_CE_MUON": "1"}) == [
        "--fp8-ce",
        "--allow-fp8-ce-with-muon",
    ]


def test_r2_p2_21_clip_coef_scrubbed_after_skipped_step() -> None:
    src = _src("train.py")
    # the unconditional scrub sits between the step/skip decision and the
    # quad-RBF projection, so GradScaler-skipped steps cannot leak clip_coef
    idx = src.index("P2-21 (r2): a GradScaler-skipped step")
    scrub = src.index('group.pop("clip_coef", None)', idx)
    quad = src.index("Quad-RBF guardrail", idx)
    assert idx < scrub < quad
    # loader-side strip (state + param_groups) lives in optim.py
    osrc = _src("optim.py")
    lidx = osrc.index("def _load_state_dict_preserving_row_step")
    lbody = osrc[lidx : osrc.index("def load_optimizer_state_compat", lidx)]
    assert lbody.count('pop("clip_coef", None)') >= 2


def test_r2_p2_24_ema_refresh_inside_try() -> None:
    src = _src("train.py")
    idx = src.index("def applied(self, model")
    body = src[idx : idx + 900]
    try_idx = body.index("try:")
    first_refresh = body.index("refresh_fp8_weights(model)")
    assert try_idx < first_refresh, "post-copy refresh must be inside the try (P2-24)"
    assert body.index("self.restore(model, backup)") < body.rindex("refresh_fp8_weights(model)")


def test_r2_p2_24_ema_applied_restores_on_refresh_failure() -> None:
    """Behavioral: if refresh_fp8_weights raises inside the EMA window, the
    original weights are still restored (P2-24 r2)."""
    import torch
    import torch.nn as nn
    import train as train_mod

    model = nn.Linear(4, 4)
    ema = train_mod.EmaShadow(model, 0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    original = {n: p.detach().clone() for n, p in model.named_parameters()}

    def boom(_m):
        raise RuntimeError("cuda oom during refresh")

    old_refresh = train_mod.refresh_fp8_weights
    train_mod.refresh_fp8_weights = boom
    try:
        with pytest.raises(RuntimeError, match="oom"):
            with ema.applied(model):
                pass
    finally:
        train_mod.refresh_fp8_weights = old_refresh
    for n, p in model.named_parameters():
        assert torch.equal(p, original[n]), f"{n} left EMA-swapped after refresh failure"


def test_r2_p2_25_warmup_rng_restore_in_finally_and_start_end_loops_only() -> None:
    src = _src("train.py")
    idx = src.index("B8 / P0-6: pre-bucketed T/R warmup")
    body = src[idx : src.index("t_log = time.perf_counter()", idx)]
    assert "finally:" in body
    fin = body.index("finally:")
    # rng restore + zero_grad both live in the finally
    assert "optimizer.zero_grad(set_to_none=True)" in body[fin:]
    assert "random.setstate(py_rng)" in body[fin:]
    assert "torch.set_rng_state(torch_rng)" in body[fin:]
    # only start/end loop counts are warmed (no intermediate stride loop)
    assert 'bucket_loop_specs.add((int(lc_spec["start_loops"]), False))' in body
    assert 'bucket_loop_specs.add((int(lc_spec["end_loops"]), False))' in body
    assert "stride_r" not in body
    # rng is saved BEFORE the try so the finally can always restore it
    assert body.index("py_rng = random.getstate()") < body.index("try:")


def test_r2_p2_26_nested_async_joins() -> None:
    for fname in ("train.py", "train_kd.py"):
        src = _src(fname)
        idx = src.index("_ASYNC_CKPT_WRITER.join()")
        window = src[max(0, idx - 200) : idx + 200]
        assert "try:" in window and "finally:" in window, fname
        assert "_ASYNC_BACKUP.join()" in window.split("finally:")[1], fname
