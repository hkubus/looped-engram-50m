"""Wave P2 Worktree WT-P2C (stage3-sft-merge) v5 verification suite.

Covers:
  - P0-01: Stage-1 50m_v5 (loop_mtp_proj.weight) -> train_sft -> merge_wise_ft
           round-trip (both 2-ckpt WiSE-FT and 4-ckpt streaming soup), strict reload.
  - P0-05: tail_loop / --ckpt-trigger-r / --ckpt-from-loop / --no-fp8, safe
           signature forwarding on HEAD 69565ad and post-Wave-4, B-6 LC-MoA guard.
  - P0-08: Fail-closed _hadasmooth_folded & _sb_* basis guards in merge_wise_ft
           and train_sft.build_l2_sp_anchor_snapshot + all 20 v5 structural keys
           & 3 training-only keys in validate_configs_compatible.
  - P0-13: Fail-closed --resume on weights_only_checkpoint / missing optimizer state.
  - P0-14: --engram-uni-lr-mult freezing, damped SFT 0.05 non-leak, explicit
           override, and forward-compatible build_optimizer kwarg forwarding.
  - P1-04: Engram EMA freeze by default in SFT + opt-in --sft-update-engram-ema
           with skipped-step buffer snapshot/restore.
  - P1-12: v5 component group & SLERP/TIES/DARE routing, EMA exclusion from
           retention probe, max on ema_steps, engram_uni regex override, and
           post-merge FP32 OEC re-centering (|mean| < 1e-6).
  - P1-13: Zero-sync found_inf optimizer.step, non-log-step skipped token/weight
           parity, GPU KL metrics, micro_idx==0 autograd.grad gate, fixed
           return_final_hidden, pre-bucket warmup B-3 EMA invariance + OOM re-raise,
           fast BF16 KL-anchor w/ cached ref_w2 + _fused_topk_and_lse parity,
           and scripts/run_stage34_v3.sh v5 defaults + env overrides.
  - P2:    --ema-eval post-swap OEC re-centering (|mean| < 1e-6).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import config as cfg_mod
import model as model_mod
import train_sft
from scripts import merge_wise_ft as mw


class _TinyTokenizer:
    vocab_size = 256
    pad_token_id = 0
    eos_token_id = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
        }.get(token, 3)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + (b % 240) for b in text.encode("utf-8")]


def _tiny_v5_overrides(**extra: Any) -> dict[str, Any]:
    ov: dict[str, Any] = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        exit_weights=(0.2, 0.8),
        nope_layer_indices=(1,),
        engram_d_head=4,
        engram_d_uni=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=1,
        eot_token_id=0,
        ce_backend="chunked",
        ce_chunk_size=16,
        use_fused_ops=False,
    )
    ov.update(extra)
    return ov


def _write_sft_jsonl(path: Path, n: int = 8) -> Path:
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: what is {i} + {i}?"},
                {"role": "assistant", "content": f"The answer is {2 * i}."},
            ]
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _save_stage1_v5_ckpt(
    path: Path,
    *,
    overrides: dict[str, Any] | None = None,
    seed: int = 0,
    step: int = 100,
    extra: dict[str, Any] | None = None,
) -> tuple[torch.nn.Module, cfg_mod.ModelConfig]:
    torch.manual_seed(seed)
    cfg = cfg_mod.get_preset_config(
        "looped_engram_50m_v5", **_tiny_v5_overrides(**(overrides or {}))
    )
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    if cfg.use_oec:
        m.center_output_embeddings_()
    payload: dict[str, Any] = {
        "model_state_dict": m.state_dict(),
        "config": cfg.to_dict(),
        "step": step,
        "tokens_seen": step * 128,
        "stage": "stage1",
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return m, cfg


# ===========================================================================
# 1. P0-01 + P1-12: Stage-1 50m_v5 -> train_sft -> merge_wise_ft round-trip
# ===========================================================================


def test_stage1_50m_v5_to_sft_to_wise_ft_roundtrip(tmp_path: Path):
    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=8)
    s1_path = tmp_path / "stage1_v5.pt"
    s1_model, s1_cfg = _save_stage1_v5_ckpt(s1_path, seed=11, step=50)

    # Confirm Stage-1 v5 ckpt carries loop_mtp_proj.weight and loop_mtp_weight=0.05.
    assert s1_cfg.loop_mtp_weight == pytest.approx(0.05)
    assert "loop_mtp_proj.weight" in s1_model.state_dict()

    sft_dir = tmp_path / "sft_out"
    args = train_sft.parse_args(
        [
            "--ckpt",
            str(s1_path),
            "--sft-data",
            str(data),
            "--out-dir",
            str(sft_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--ce-chunk-size",
            "16",
            "--seq-len",
            "48",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--log-every",
            "1",
            "--save-every",
            "0",
            "--prefetch-batches",
            "0",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--lr",
            "1e-3",
            "--deep-supervision",
            "final_only",
        ]
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = train_sft.train_sft(args, tokenizer=tok)
    assert res["steps"] == 2
    assert any("loop_mtp_proj.weight" in str(w.message) for w in rec)

    sft_ckpt_path = Path(res["final_checkpoint"])
    sft_pl = torch.load(sft_ckpt_path, map_location="cpu", weights_only=False)
    assert "loop_mtp_proj.weight" not in sft_pl["model_state_dict"]
    assert sft_pl["config"]["loop_mtp_weight"] == 0.0
    assert sft_pl["config"]["dispersion_loss_weight"] == 0.0
    assert (
        sft_pl["model_state_dict"]["tok_emb.weight"].float().mean(dim=0).abs().max().item()
        < 1e-6
    )

    # Now WiSE-FT merge Stage-1 (has loop_mtp_proj.weight) with Stage-3 SFT (lacks it).
    merged_path = tmp_path / "wise_merged.pt"
    with warnings.catch_warnings(record=True) as m_warn:
        warnings.simplefilter("always")
        merged = mw.merge_checkpoints(
            [s1_path, sft_ckpt_path],
            merged_path,
            alpha=0.4,
            keep_engram_from="ft",
            config_merge_policy="v31",
            merge_method="slerp",
        )
    assert merged_path.is_file()
    assert any("loop_mtp_proj.weight" in str(w.message) for w in m_warn)
    assert merged["merge_meta"]["dropped_optional_aux_keys"] == ["loop_mtp_proj.weight"]
    assert merged["merge_meta"]["oec_recentered"] is True
    assert "loop_mtp_proj.weight" not in merged["model_state_dict"]
    assert merged["config"]["loop_mtp_weight"] == 0.0

    # Strict reload into a freshly built ModelConfig must succeed cleanly.
    reloaded_cfg = cfg_mod.ModelConfig.from_dict(merged["config"])
    reloaded_model = model_mod.build_model(reloaded_cfg, load_canon_from_tokenizer=False)
    reloaded_model.load_state_dict(merged["model_state_dict"], strict=True)
    assert (
        reloaded_model.tok_emb.weight.float().mean(dim=0).abs().max().item() < 1e-6
    )


def test_stream_soup_4ckpt_optional_aux_ema_steps_max_and_oec(tmp_path: Path):
    """4-checkpoint streaming soup drops optional loop_mtp_proj.weight, takes max on
    ema_steps, excludes ema_mean_* from retention, and re-centers OEC."""
    ckpts: list[Path] = []
    for i in range(4):
        p = tmp_path / f"soup_{i}.pt"
        m, cfg = _save_stage1_v5_ckpt(p, seed=20 + i, step=10 * (i + 1))
        sd = m.state_dict()
        # Give each checkpoint a distinct ema_steps and drifted tok_emb mean.
        sd["engram_table.ema_steps"] = torch.tensor(float(5 + 10 * i), dtype=torch.float32)
        sd["engram_table.ema_mean_uni"] = torch.full_like(
            sd["engram_table.ema_mean_uni"], float(i + 1)
        )
        sd["tok_emb.weight"] = sd["tok_emb.weight"] + 0.25 * (i + 1)
        if i == 2:
            # Simulate an SFT checkpoint missing loop_mtp_proj.weight.
            sd.pop("loop_mtp_proj.weight")
            cfg_d = cfg.to_dict()
            cfg_d["loop_mtp_weight"] = 0.0
        else:
            cfg_d = cfg.to_dict()
        torch.save({"model_state_dict": sd, "config": cfg_d, "step": 10 * (i + 1)}, p)
        ckpts.append(p)

    out_path = tmp_path / "soup_merged.pt"
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        res = mw.merge_checkpoints(
            ckpts,
            out_path,
            keep_engram_from="ft",
            min_engram_retention=0.80,
        )
    assert res["merge_meta"]["streamed_soup"] is True
    assert res["merge_meta"]["dropped_optional_aux_keys"] == ["loop_mtp_proj.weight"]
    assert "loop_mtp_proj.weight" not in res["model_state_dict"]
    assert res["config"]["loop_mtp_weight"] == 0.0
    assert float(res["model_state_dict"]["engram_table.ema_steps"].item()) == pytest.approx(35.0)
    assert res["merge_meta"]["oec_recentered"] is True
    assert (
        res["model_state_dict"]["tok_emb.weight"].float().mean(dim=0).abs().max().item()
        < 1e-6
    )
    # Retention probe must not include ema_mean_* or ema_steps.
    per_key = res["merge_meta"]["engram_retention"]["per_key"]
    assert not any("ema_mean" in k or "ema_steps" in k for k in per_key)


# ===========================================================================
# 2. P0-08: Fail-closed _hadasmooth_folded, _sb_*, and all 20 v5 structural keys
# ===========================================================================


def test_merge_wise_ft_fail_closed_hadasmooth_and_spelling_bee_basis(tmp_path: Path):
    base_p = tmp_path / "base.pt"
    ft_p = tmp_path / "ft.pt"
    m_base, cfg = _save_stage1_v5_ckpt(base_p, seed=1)
    m_ft, _ = _save_stage1_v5_ckpt(ft_p, seed=2)

    # Fold ONLY m_ft -> merging folded vs unfolded must fail closed with ValueError.
    m_ft.fold_hadasmooth_offline()
    torch.save({"model_state_dict": m_ft.state_dict(), "config": cfg.to_dict()}, ft_p)

    out_p = tmp_path / "bad_merged.pt"
    with pytest.raises(ValueError, match="_hadasmooth_folded"):
        mw.merge_checkpoints([base_p, ft_p], out_p, alpha=0.5, keep_engram_from="ft")
    assert not out_p.exists()

    # CLI must return rc=2 and write no artifact.
    rc = mw.main(
        [
            "--base-ckpt",
            str(base_p),
            "--ft-ckpt",
            str(ft_p),
            "--alpha",
            "0.5",
            "--keep-engram-from",
            "ft",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 2
    assert not out_p.exists()

    # 4-checkpoint streaming soup must also fail closed on _hadasmooth_folded mismatch.
    with pytest.raises(ValueError, match="_hadasmooth_folded"):
        mw.merge_checkpoints([base_p, base_p, base_p, ft_p], out_p, keep_engram_from="ft")

    # Spelling Bee _sb_has_table / _sb_byte_ids / _sb_byte_mask mismatch must fail closed.
    sb_a = tmp_path / "sb_a.pt"
    sb_b = tmp_path / "sb_b.pt"
    ma, cfg_sb = _save_stage1_v5_ckpt(sb_a, overrides={"use_spelling_bee": True}, seed=3)
    mb, _ = _save_stage1_v5_ckpt(sb_b, overrides={"use_spelling_bee": True}, seed=4)
    byte_ids = torch.randint(1, 128, (cfg_sb.vocab_size, 4), dtype=torch.uint8)
    byte_mask = torch.ones((cfg_sb.vocab_size, 4), dtype=torch.bool)
    ma.set_spelling_bee_byte_table(byte_ids, byte_mask)
    torch.save({"model_state_dict": ma.state_dict(), "config": cfg_sb.to_dict()}, sb_a)
    torch.save({"model_state_dict": mb.state_dict(), "config": cfg_sb.to_dict()}, sb_b)
    with pytest.raises(ValueError, match="_sb_"):
        mw.merge_checkpoints([sb_a, sb_b], out_p, alpha=0.5, keep_engram_from="ft")

    # Both have tables, but byte_ids differ -> fail closed.
    byte_ids_2 = byte_ids.clone()
    byte_ids_2[0, 0] = (int(byte_ids_2[0, 0].item()) + 1) % 255 + 1
    mb.set_spelling_bee_byte_table(byte_ids_2, byte_mask)
    torch.save({"model_state_dict": mb.state_dict(), "config": cfg_sb.to_dict()}, sb_b)
    with pytest.raises(ValueError, match="_sb_byte_ids"):
        mw.merge_checkpoints([sb_a, sb_b], out_p, alpha=0.5, keep_engram_from="ft")

    # Both have identical byte_ids, but byte_mask differs -> fail closed.
    byte_mask_2 = byte_mask.clone()
    byte_mask_2[0, 3] = False
    mb.set_spelling_bee_byte_table(byte_ids, byte_mask_2)
    torch.save({"model_state_dict": mb.state_dict(), "config": cfg_sb.to_dict()}, sb_b)
    with pytest.raises(ValueError, match="_sb_byte_mask"):
        mw.merge_checkpoints([sb_a, sb_b], out_p, alpha=0.5, keep_engram_from="ft")


def test_merge_wise_ft_all_20_v5_structural_keys_and_3_training_only_keys():
    v5_structural_mutants: list[tuple[str, Any, Any]] = [
        ("split_qkv_gate_proj", False, True),
        ("deltaloop_v5", False, True),
        ("use_proj_spheretnorm", False, True),
        ("conformal_g2_stationary", False, True),
        ("use_x0r", False, True),
        ("use_depth_attention", False, True),
        ("use_sink_logit", False, True),
        ("use_ssmax", False, True),
        ("prope_fraction", 1.0, 0.5),
        ("use_hadasmooth", False, True),
        ("use_oec", False, True),
        ("use_spelling_bee", False, True),
        ("engram_d_uni", 0, 32),
        ("engram_pre_proj_ple", False, True),
        ("engram_pre_coda_site", True, False),
        ("engram_ema_zero_mean", False, True),
        ("use_lc_moa", False, True),
        ("use_unit_rms_norm", False, True),
        ("use_tiered_quad_head", False, True),
        ("tiered_quad_k", 8192, 4096),
    ]
    assert len(v5_structural_mutants) == 20
    default_cfg = cfg_mod.ModelConfig()
    for key, default_val, alt_val in v5_structural_mutants:
        assert key in mw._STRUCTURAL_CONFIG_KEYS, f"{key} missing from _STRUCTURAL_CONFIG_KEYS"
        assert mw._DEFAULT_STRUCTURAL_VALUES[key] == default_val
        assert getattr(default_cfg, key) == default_val
        # Explicit mismatch raises ValueError.
        p0 = {"config": {"variant": "looped_engram_50m_v5", key: default_val}}
        p1 = {"config": {"variant": "looped_engram_50m_v5", key: alt_val}}
        with pytest.raises(ValueError, match=key):
            mw.validate_configs_compatible([p0, p1], [Path("a.pt"), Path("b.pt")])
        # Omitted-in-base (uses default) vs non-default-in-other also raises ValueError.
        p0_omit = {"config": {"variant": "looped_engram_50m_v5"}}
        with pytest.raises(ValueError, match=key):
            mw.validate_configs_compatible([p0_omit, p1], [Path("a.pt"), Path("b.pt")])

    # The 3 v5 training-only keys must warn-only, never abort.
    v5_train_only: list[tuple[str, Any, Any]] = [
        ("dispersion_loss_weight", 0.0, 2e-3),
        ("loop_mtp_weight", 0.0, 0.05),
        ("engram_split_uni_optim", False, True),
    ]
    for key, v0, v1 in v5_train_only:
        assert key in mw._TRAINING_ONLY_CONFIG_KEYS
        assert getattr(default_cfg, key) == v0
        p0 = {"config": {"variant": "looped_engram_50m_v5", key: v0}}
        p1 = {"config": {"variant": "looped_engram_50m_v5", key: v1}}
        with pytest.warns(RuntimeWarning, match=key):
            mw.validate_configs_compatible([p0, p1], [Path("a.pt"), Path("b.pt")])


def test_l2_sp_anchor_snapshot_fail_closed_hadasmooth_and_spelling_bee():
    cfg = cfg_mod.get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides())
    student = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    anchor = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    # Matching unfolded basis succeeds.
    snap = train_sft.build_l2_sp_anchor_snapshot(student, anchor.state_dict())
    assert len(snap) > 0

    # Fold anchor -> basis mismatch must fail closed.
    anchor.fold_hadasmooth_offline()
    with pytest.raises(ValueError, match="_hadasmooth_folded"):
        train_sft.build_l2_sp_anchor_snapshot(student, anchor.state_dict())

    # Spelling Bee mismatch must fail closed.
    cfg_sb = cfg_mod.get_preset_config(
        "looped_engram_50m_v5", **_tiny_v5_overrides(use_spelling_bee=True)
    )
    st_sb = model_mod.build_model(cfg_sb, load_canon_from_tokenizer=False)
    an_sb = model_mod.build_model(cfg_sb, load_canon_from_tokenizer=False)
    b_ids = torch.randint(1, 128, (cfg_sb.vocab_size, 4), dtype=torch.uint8)
    b_mask = torch.ones((cfg_sb.vocab_size, 4), dtype=torch.bool)
    st_sb.set_spelling_bee_byte_table(b_ids, b_mask)
    with pytest.raises(ValueError, match="_sb_has_table"):
        train_sft.build_l2_sp_anchor_snapshot(st_sb, an_sb.state_dict())

    b_ids_2 = b_ids.clone()
    b_ids_2[1, 0] = (int(b_ids_2[1, 0].item()) + 1) % 255 + 1
    an_sb.set_spelling_bee_byte_table(b_ids_2, b_mask)
    with pytest.raises(ValueError, match="_sb_byte_ids"):
        train_sft.build_l2_sp_anchor_snapshot(st_sb, an_sb.state_dict())

    an_sb.set_spelling_bee_byte_table(b_ids, b_mask)
    snap_sb = train_sft.build_l2_sp_anchor_snapshot(st_sb, an_sb.state_dict())
    assert len(snap_sb) > 0


# ===========================================================================
# 3. P1-12: v5 component group/SLERP routing, EMA exclusion, engram_uni regex, OEC
# ===========================================================================


def test_merge_wise_ft_v5_component_routing_slerp_and_engram_uni_override(tmp_path: Path):
    # Verify classification with both actual tensors and tensor=None.
    cases = [
        ("core.0.da_bias", torch.zeros(3), "loop_ctrl"),
        ("core.0.x0r_beta", torch.zeros(1), "loop_ctrl"),
        ("core.0.ffn.moa_router.weight", torch.zeros(3, 64), "loop_ctrl"),
        ("core.0.ffn.moa_router.bias", torch.zeros(3), "loop_ctrl"),
        ("core.0.delta_erasure_logit", torch.zeros(1), "loop_ctrl"),
        ("core.0.delta_loop_scale", torch.zeros(1), "loop_ctrl"),
        ("core.0.attn.ssmax_s", torch.zeros(4), "other"),
        ("core.0.attn.sink_logit", torch.zeros(4), "other"),
        ("spelling_bee_gamma", torch.tensor(0.1), "other"),
        ("_hadasmooth_folded", torch.tensor(False), "other"),
        ("loop_mtp_proj.weight", torch.zeros(16, 64), "other"),
        ("head_shortlist.weight", torch.zeros(64, 64), "head"),
        ("spelling_bee_emb.weight", torch.zeros(256, 64), "head"),
        ("engram_post_prelude.out_norm.weight", torch.ones(64), "engram_ple"),
        ("engram_table.engram_uni.weight", torch.zeros(256, 8), "engram_table"),
        ("core.0.attn.qkv_proj.weight", torch.zeros(128, 64), "backbone"),
    ]
    for key, t, expected_group in cases:
        assert mw.classify_component_group(key, t) == expected_group, f"with tensor: {key}"
        assert mw.classify_component_group(key, None) == expected_group, f"without tensor: {key}"

    # Verify SLERP/TIES/DARE backbone eligibility excludes sensitive 2D v5 matrices.
    assert mw.is_backbone_matrix_key("core.0.attn.qkv_proj.weight", torch.zeros(128, 64)) is True
    for non_bb in (
        "core.0.ffn.moa_router.weight",
        "head_shortlist.weight",
        "spelling_bee_emb.weight",
        "loop_mtp_proj.weight",
        "core.0.attn.attn_gate_proj.weight",
    ):
        assert mw.is_backbone_matrix_key(non_bb, torch.zeros(16, 64)) is False

    # Construct two synthetic v5 checkpoints to verify SLERP skips moa_router & head_shortlist,
    # regex component_rules overrides engram_uni despite --keep-engram-from ft,
    # ema_steps takes max, ema_mean_* is excluded from retention, and OEC re-centers.
    base_sd = {
        "tok_emb.weight": torch.ones(32, 8) * 2.0 + torch.randn(32, 8) * 0.1,
        "core.0.attn.qkv_proj.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "core.0.ffn.moa_router.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "head_shortlist.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "core.0.da_bias": torch.tensor([0.0, 0.0, 0.0]),
        "core.0.x0r_beta": torch.tensor([0.0]),
        "core.0.attn.ssmax_s": torch.tensor([1.0, 1.0]),
        "engram_table.engram_uni.weight": torch.zeros(16, 4),
        "engram_table.engram_hash.weight": torch.ones(32, 4),
        "engram_table.ema_mean_uni": torch.zeros(4),
        "engram_table.ema_mean_hash": torch.zeros(8),
        "engram_table.ema_steps": torch.tensor(10.0),
    }
    ft_sd = {
        "tok_emb.weight": torch.ones(32, 8) * 4.0 + torch.randn(32, 8) * 0.1,
        "core.0.attn.qkv_proj.weight": torch.tensor([[0.0, 1.0], [-1.0, 0.0]]),
        "core.0.ffn.moa_router.weight": torch.tensor([[0.0, 1.0], [-1.0, 0.0], [-1.0, 1.0]]),
        "head_shortlist.weight": torch.tensor([[0.0, 1.0], [-1.0, 0.0]]),
        "core.0.da_bias": torch.tensor([2.0, 2.0, 2.0]),
        "core.0.x0r_beta": torch.tensor([2.0]),
        "core.0.attn.ssmax_s": torch.tensor([3.0, 3.0]),
        "engram_table.engram_uni.weight": torch.ones(16, 4) * 4.0,
        "engram_table.engram_hash.weight": torch.ones(32, 4) * 3.0,
        "engram_table.ema_mean_uni": torch.ones(4) * 99.0,  # opposite direction, must not fail probe
        "engram_table.ema_mean_hash": torch.ones(8) * -99.0,
        "engram_table.ema_steps": torch.tensor(25.0),
    }
    cfg_d = {"variant": "looped_engram_50m_v5", "use_oec": True, "engram_ema_zero_mean": True}
    p_base = tmp_path / "m_base.pt"
    p_ft = tmp_path / "m_ft.pt"
    p_out = tmp_path / "m_out.pt"
    torch.save({"model_state_dict": base_sd, "config": cfg_d}, p_base)
    torch.save({"model_state_dict": ft_sd, "config": cfg_d}, p_ft)

    res = mw.merge_checkpoints(
        [p_base, p_ft],
        p_out,
        alpha=0.5,
        keep_engram_from="ft",
        merge_method="slerp",
        component_alpha_map="engram_uni=0.25",
        component_group_alphas="loop_ctrl=0.2",
        min_engram_retention=0.80,
    )
    msd = res["model_state_dict"]
    # 1) moa_router & head_shortlist merged linearly (NOT SLERP, whose norm is sqrt(2) larger).
    expected_moa = 0.8 * base_sd["core.0.ffn.moa_router.weight"] + 0.2 * ft_sd["core.0.ffn.moa_router.weight"]
    torch.testing.assert_close(msd["core.0.ffn.moa_router.weight"], expected_moa)
    expected_head = 0.5 * base_sd["head_shortlist.weight"] + 0.5 * ft_sd["head_shortlist.weight"]
    torch.testing.assert_close(msd["head_shortlist.weight"], expected_head)
    # 2) da_bias and x0r_beta received loop_ctrl=0.2 (not backbone=0.5).
    torch.testing.assert_close(msd["core.0.da_bias"], torch.full((3,), 0.4))
    torch.testing.assert_close(msd["core.0.x0r_beta"], torch.tensor([0.4]))
    # 3) qkv_proj used SLERP (orthogonal inputs -> norm preserved at sqrt(2), not linear 1.0).
    assert msd["core.0.attn.qkv_proj.weight"].norm().item() == pytest.approx(
        math.sqrt(2.0), rel=1e-4
    )
    # 4) engram_uni regex override worked despite --keep-engram-from ft (0.25 * 4 = 1.0),
    # while engram_hash stayed verbatim from ft (= 3.0).
    torch.testing.assert_close(msd["engram_table.engram_uni.weight"], torch.ones(16, 4))
    torch.testing.assert_close(msd["engram_table.engram_hash.weight"], torch.ones(32, 4) * 3.0)
    # 5) ema_steps took max (25.0, not averaged 17.5); ema_mean_* excluded from probe.
    assert float(msd["engram_table.ema_steps"].item()) == pytest.approx(25.0)
    per_key = res["merge_meta"]["engram_retention"]["per_key"]
    assert "engram_table.ema_mean_uni" not in per_key
    assert "engram_table.ema_mean_hash" not in per_key
    assert "engram_table.ema_steps" not in per_key
    # 6) Post-merge OEC re-centering enforces |mean| < 1e-6.
    assert res["merge_meta"]["oec_recentered"] is True
    assert msd["tok_emb.weight"].float().mean(dim=0).abs().max().item() < 1e-6


# ===========================================================================
# 4. P0-13: Fail-closed --resume on weights_only_checkpoint / missing opt state
# ===========================================================================


def test_sft_resume_rejects_weights_only_and_missing_optimizer_state(tmp_path: Path):
    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=4)
    wo_path = tmp_path / "weights_only.pt"
    _save_stage1_v5_ckpt(
        wo_path, extra={"weights_only_checkpoint": True, "optimizer_state_dict": None}
    )

    out_resume = tmp_path / "out_resume"
    args_res = train_sft.parse_args(
        [
            "--resume",
            str(wo_path),
            "--sft-data",
            str(data),
            "--out-dir",
            str(out_resume),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--seq-len",
            "48",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--prefetch-batches",
            "0",
        ]
    )
    with pytest.raises(ValueError, match="weights-only"):
        train_sft.train_sft(args_res, tokenizer=tok)

    # Also reject a checkpoint without weights_only_checkpoint flag when optimizer_state_dict is not a dict.
    no_opt_path = tmp_path / "no_opt.pt"
    _save_stage1_v5_ckpt(no_opt_path, extra={"optimizer_state_dict": None})
    args_no_opt = train_sft.parse_args(
        [
            "--resume",
            str(no_opt_path),
            "--sft-data",
            str(data),
            "--out-dir",
            str(tmp_path / "out_no_opt"),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--seq-len",
            "48",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--prefetch-batches",
            "0",
        ]
    )
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        train_sft.train_sft(args_no_opt, tokenizer=tok)

    # Starting a NEW stage from the weights-only checkpoint via --ckpt still works.
    args_ckpt = train_sft.parse_args(
        [
            "--ckpt",
            str(wo_path),
            "--sft-data",
            str(data),
            "--out-dir",
            str(tmp_path / "out_fresh"),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--ce-chunk-size",
            "16",
            "--seq-len",
            "48",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--prefetch-batches",
            "0",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--deep-supervision",
            "final_only",
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = train_sft.train_sft(args_ckpt, tokenizer=tok)
    assert res["steps"] == 1


# ===========================================================================
# 5. P0-14: --engram-uni-lr-mult freezing & non-leak routing
# ===========================================================================


def test_engram_uni_lr_mult_resolution_freezing_and_routing(tmp_path: Path, monkeypatch):
    # Resolution helper covers all 3 regimes + explicit override.
    assert train_sft._resolve_effective_engram_uni_lr_mult(0.0, None) == 0.0
    assert train_sft._resolve_effective_engram_uni_lr_mult(0.05, None) == pytest.approx(0.05)
    assert train_sft._resolve_effective_engram_uni_lr_mult(5.0, None) == pytest.approx(1.0)
    assert train_sft._resolve_effective_engram_uni_lr_mult(0.0, 0.2) == pytest.approx(0.2)

    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=4)
    ckpt_p = tmp_path / "s1.pt"
    _save_stage1_v5_ckpt(ckpt_p)

    seen_runs: list[dict[str, Any]] = []
    orig_build_opt = train_sft.build_optimizer

    def _spy_build_opt(model, **kwargs):
        opt = orig_build_opt(model, **kwargs)
        seen_runs.append(
            {
                "uni_req_grad": bool(model.engram_table.engram_uni.weight.requires_grad),
                "hash_req_grad": bool(model.engram_table.engram_hash.weight.requires_grad),
                "opt": opt,
                "uni_param": model.engram_table.engram_uni.weight,
            }
        )
        return opt

    monkeypatch.setattr(train_sft, "build_optimizer", _spy_build_opt)

    def _run_case(tag: str, extra_cli: list[str]) -> dict[str, Any]:
        seen_runs.clear()
        args = train_sft.parse_args(
            [
                "--ckpt",
                str(ckpt_p),
                "--sft-data",
                str(data),
                "--out-dir",
                str(tmp_path / tag),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile",
                "--no-fused-ops",
                "--ce-backend",
                "chunked",
                "--ce-chunk-size",
                "16",
                "--seq-len",
                "48",
                "--batch-size",
                "1",
                "--grad-accum",
                "1",
                "--max-steps",
                "1",
                "--prefetch-batches",
                "0",
                "--min-loops",
                "2",
                "--max-loops",
                "2",
                "--lr",
                "1e-3",
                "--deep-supervision",
                "final_only",
            ]
            + extra_cli
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            train_sft.train_sft(args, tokenizer=tok)
        return seen_runs[-1]

    # Case 1: default --engram-lr-mult 0.0 -> freezes BOTH tables.
    r0 = _run_case("c_freeze_both", ["--engram-lr-mult", "0.0"])
    assert r0["uni_req_grad"] is False and r0["hash_req_grad"] is False

    # Case 2: damped --engram-lr-mult 0.05 -> engram_uni gets 0.05x LR (NOT 1.0x leak!).
    r1 = _run_case("c_damped", ["--engram-lr-mult", "0.05"])
    assert r1["uni_req_grad"] is True and r1["hash_req_grad"] is True
    uni_g = next(
        g for g in r1["opt"].param_groups if any(p is r1["uni_param"] for p in g["params"])
    )
    assert uni_g["base_lr"] == pytest.approx(1e-3 * 0.05)

    # Case 3: --engram-lr-mult 0.0 --engram-uni-lr-mult 0.2 -> hash frozen, uni @ 0.2x LR.
    r2 = _run_case("c_uni_only", ["--engram-lr-mult", "0.0", "--engram-uni-lr-mult", "0.2"])
    assert r2["hash_req_grad"] is False and r2["uni_req_grad"] is True
    uni_g2 = next(
        g for g in r2["opt"].param_groups if any(p is r2["uni_param"] for p in g["params"])
    )
    assert uni_g2["base_lr"] == pytest.approx(1e-3 * 0.2)

    # Case 4: when build_optimizer supports engram_uni_lr_mult kwarg, train_sft forwards it.
    forwarded: list[float] = []

    def _future_build_opt(model, *, engram_uni_lr_mult=None, **kwargs):
        forwarded.append(engram_uni_lr_mult)
        return orig_build_opt(model, **kwargs)

    monkeypatch.setattr(train_sft, "build_optimizer", _future_build_opt)
    args_fwd = train_sft.parse_args(
        [
            "--ckpt",
            str(ckpt_p),
            "--sft-data",
            str(data),
            "--out-dir",
            str(tmp_path / "c_fwd"),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--ce-chunk-size",
            "16",
            "--seq-len",
            "48",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--prefetch-batches",
            "0",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--deep-supervision",
            "final_only",
            "--engram-lr-mult",
            "0.05",
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train_sft.train_sft(args_fwd, tokenizer=tok)
    assert forwarded == [pytest.approx(0.05)]


# ===========================================================================
# 6. P0-05: tail_loop, --ckpt-trigger-r, --ckpt-from-loop, --no-fp8, B-6 LC-MoA
# ===========================================================================


def test_p0_05_tail_loop_cli_no_fp8_signature_compat_and_lc_moa_guard():
    args = train_sft.parse_args(
        [
            "--grad-checkpoint-mode",
            "tail_loop",
            "--ckpt-trigger-r",
            "4",
            "--ckpt-from-loop",
            "3",
            "--fp8",
            "--no-fp8",
        ]
    )
    assert args.grad_checkpoint_mode == "tail_loop"
    assert args.ckpt_trigger_r == 4
    assert args.ckpt_from_loop == 3
    assert args.fp8 is False

    # Integrated Wave-4 real model natively supports 'tail_loop' (no fallback).
    cfg = cfg_mod.get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides())
    real_m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    eff_mode, trig, frm = train_sft._configure_grad_checkpointing(
        real_m, cfg, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert eff_mode == "tail_loop"
    assert real_m.grad_checkpoint_mode == "tail_loop"
    assert (trig, frm) == (4, 3)

    # Legacy pre-Wave-4 model without 'tail_loop' in VALID_CKPT_MODES still falls back to 'loop'.
    class _LegacyModel:
        VALID_CKPT_MODES = ("none", "powlu", "mlp", "every2", "full", "loop")

        def set_grad_checkpointing(self, enabled, *, trigger_r: int = 4, from_loop: int = 3):
            self.grad_checkpoint_mode = str(enabled)

    legacy_m = _LegacyModel()
    with pytest.warns(RuntimeWarning, match="falling back to 'loop'"):
        eff_mode, trig, frm = train_sft._configure_grad_checkpointing(
            legacy_m, cfg, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
        )
    assert eff_mode == "loop"
    assert legacy_m.grad_checkpoint_mode == "loop"
    assert (trig, frm) == (4, 3)

    # On post-Wave-4 mock model accepting trigger_r & from_loop: forwards directly.
    calls: list[tuple[str, int, int]] = []

    class _Wave4Model:
        VALID_CKPT_MODES = ("none", "powlu", "mlp", "every2", "full", "loop", "tail_loop")

        def set_grad_checkpointing(self, enabled, *, trigger_r: int = 4, from_loop: int = 3):
            calls.append((enabled, trigger_r, from_loop))

    w4_m = _Wave4Model()
    eff_mode, trig, frm = train_sft._configure_grad_checkpointing(
        w4_m, cfg, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert (eff_mode, trig, frm) == ("tail_loop", 4, 3)
    assert calls[-1] == ("tail_loop", 4, 3)

    # B-6 LC-MoA guard: from_loop <= 3 allowed, from_loop > 3 falls back to 2.
    cfg_moa = cfg_mod.get_preset_config(
        "looped_engram_50m_v5", **_tiny_v5_overrides(use_lc_moa=True)
    )
    eff_ok, _, frm_ok = train_sft._configure_grad_checkpointing(
        w4_m, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=3
    )
    assert (eff_ok, frm_ok) == ("tail_loop", 3)
    assert calls[-1] == ("tail_loop", 4, 3)

    with pytest.warns(RuntimeWarning, match="B-6 LC-MoA guard"):
        eff_clamped, _, frm_clamped = train_sft._configure_grad_checkpointing(
            w4_m, cfg_moa, "tail_loop", ckpt_trigger_r=4, ckpt_from_loop=4
        )
    assert (eff_clamped, frm_clamped) == ("tail_loop", 2)
    assert calls[-1] == ("tail_loop", 4, 2)


# ===========================================================================
# 7. P1-04: Engram EMA freeze by default + opt-in with skip snapshot/restore
# ===========================================================================


def test_sft_engram_ema_frozen_by_default_and_opt_in_skip_restore(tmp_path: Path, monkeypatch):
    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=6)
    ckpt_p = tmp_path / "s1.pt"
    m_init, cfg = _save_stage1_v5_ckpt(ckpt_p, seed=7)
    sd = m_init.state_dict()
    sd["engram_table.ema_steps"] = torch.tensor(12.0)
    sd["engram_table.ema_mean_uni"] = torch.full_like(sd["engram_table.ema_mean_uni"], 0.5)
    sd["engram_table.ema_mean_hash"] = torch.full_like(sd["engram_table.ema_mean_hash"], -0.25)
    torch.save({"model_state_dict": sd, "config": cfg.to_dict()}, ckpt_p)

    common = [
        "--ckpt",
        str(ckpt_p),
        "--sft-data",
        str(data),
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--no-compile",
        "--no-fused-ops",
        "--ce-backend",
        "chunked",
        "--ce-chunk-size",
        "16",
        "--seq-len",
        "48",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--max-steps",
        "2",
        "--log-every",
        "1",
        "--save-every",
        "0",
        "--prefetch-batches",
        "0",
        "--min-loops",
        "2",
        "--max-loops",
        "2",
        "--lr",
        "1e-3",
        "--engram-lr-mult",
        "0.05",
        "--deep-supervision",
        "final_only",
    ]

    # Default (no --sft-update-engram-ema): EMA buffers stay bit-identical even when Engram trains.
    out_frozen = tmp_path / "ema_frozen"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_f = train_sft.train_sft(
            train_sft.parse_args(common + ["--out-dir", str(out_frozen)]), tokenizer=tok
        )
    pl_f = torch.load(res_f["final_checkpoint"], map_location="cpu", weights_only=False)
    assert torch.equal(pl_f["model_state_dict"]["engram_table.ema_steps"], sd["engram_table.ema_steps"])
    assert torch.equal(pl_f["model_state_dict"]["engram_table.ema_mean_uni"], sd["engram_table.ema_mean_uni"])
    assert torch.equal(pl_f["model_state_dict"]["engram_table.ema_mean_hash"], sd["engram_table.ema_mean_hash"])

    # Opt-in --sft-update-engram-ema: EMA updates on normal steps.
    out_optin = tmp_path / "ema_optin"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_o = train_sft.train_sft(
            train_sft.parse_args(common + ["--out-dir", str(out_optin), "--sft-update-engram-ema"]),
            tokenizer=tok,
        )
    pl_o = torch.load(res_o["final_checkpoint"], map_location="cpu", weights_only=False)
    assert float(pl_o["model_state_dict"]["engram_table.ema_steps"].item()) > 12.0

    # Opt-in --sft-update-engram-ema with NaN grad skipped step: EMA buffers restored bit-identically.
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan"))
    )
    out_skip = tmp_path / "ema_skip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_s = train_sft.train_sft(
            train_sft.parse_args(common + ["--out-dir", str(out_skip), "--sft-update-engram-ema"]),
            tokenizer=tok,
        )
    pl_s = torch.load(res_s["final_checkpoint"], map_location="cpu", weights_only=False)
    assert torch.equal(pl_s["model_state_dict"]["engram_table.ema_steps"], sd["engram_table.ema_steps"])
    assert torch.equal(pl_s["model_state_dict"]["engram_table.ema_mean_uni"], sd["engram_table.ema_mean_uni"])
    assert torch.equal(pl_s["model_state_dict"]["engram_table.ema_mean_hash"], sd["engram_table.ema_mean_hash"])


# ===========================================================================
# 8. P1-13 + P2: Fast KL-anchor parity, zero-sync found_inf, micro_idx==0 gate,
#    pre-bucket warmup B-3/OOM, --ema-eval OEC, and run_stage34_v3.sh v5 defaults
# ===========================================================================


def test_fast_kl_anchor_bf16_and_cached_ref_w2_parity(monkeypatch):
    torch.manual_seed(123)
    cfg = cfg_mod.get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides())
    student = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    ref = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    # Scale tok_emb to realistic trained-logit magnitude and perturb student so KL > 0.
    with torch.no_grad():
        ref.tok_emb.weight.mul_(10.0)
        for p_s, p_r in zip(student.parameters(), ref.parameters()):
            p_s.copy_(p_r + 0.1 * torch.randn_like(p_r))
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    x = torch.randint(4, cfg.vocab_size, (4, 32))
    y = torch.randint(4, cfg.vocab_size, (4, 32))
    y[:, :3] = -100

    # Verify FP32 fused w_cat + _fused_topk_and_lse matches manual FP32 reference <= 1e-5.
    with torch.no_grad():
        ref_out = ref(x, num_loops=2, return_logits=False, return_final_hidden=True)
        valid = y != -100
        idx_fp32, lp_fp32 = train_sft._chunked_teacher_topk_logprobs(
            ref,
            ref_out.final_hidden,
            ref_out.final_quad_hidden,
            valid,
            32,
            chunk_size=32,
            compute_dtype=torch.float32,
        )
        from losses import quad_rbf_weight_h2

        w_f = ref.tok_emb.weight.float()
        b_f = ref.vocab_bias.float() if ref.vocab_bias is not None else None
        w2_f = quad_rbf_weight_h2(ref.tok_emb.weight, torch.float32)
        c_det_f = float(ref._bounded_c_det(torch.float32).item())
        man_logits = torch.nn.functional.linear(ref_out.final_hidden.float(), w_f, b_f) + (
            c_det_f * torch.nn.functional.linear(ref_out.final_quad_hidden.float(), w2_f)
        )
        man_lse = torch.logsumexp(man_logits, dim=-1, keepdim=True)
        man_vals, _ = torch.topk(man_logits, k=32, dim=-1)
        man_lp = man_vals - man_lse
        torch.testing.assert_close(lp_fp32[valid], man_lp[valid], rtol=1e-5, atol=1e-5)

    # Exact FP32 reference KL loss + hidden gradient.
    out_fp32 = student(x, targets=y, num_loops=2, return_final_hidden=True)
    h_fp32 = out_fp32.final_hidden.detach().clone().requires_grad_(True)
    q_fp32 = out_fp32.final_quad_hidden.detach().clone().requires_grad_(True)
    loss_fp32 = train_sft.compute_kl_anchor_loss(
        student,
        ref,
        x,
        y,
        h_fp32,
        q_fp32,
        num_loops=2,
        top_k=32,
        mode="forward",
        chunk_size=32,
        compute_dtype=torch.float32,
    )
    loss_fp32.backward()
    g_fp32 = h_fp32.grad.detach().clone()

    # Fast BF16 KL anchor with cached ref_w2/w_cat + _fused_topk_and_lse.
    import losses as losses_mod

    w2_calls = 0
    orig_w2 = losses_mod.quad_rbf_weight_h2

    def _counting_w2(w, dt):
        nonlocal w2_calls
        w2_calls += 1
        return orig_w2(w, dt)

    monkeypatch.setattr(losses_mod, "quad_rbf_weight_h2", _counting_w2)
    ref._kl_cached_w2 = None

    h_bf16 = out_fp32.final_hidden.detach().clone().requires_grad_(True)
    q_bf16 = out_fp32.final_quad_hidden.detach().clone().requires_grad_(True)
    loss_bf16 = train_sft.compute_kl_anchor_loss(
        student,
        ref,
        x,
        y,
        h_bf16,
        q_bf16,
        num_loops=2,
        top_k=32,
        mode="forward",
        chunk_size=32,
        compute_dtype=torch.bfloat16,
    )
    loss_bf16.backward()
    g_bf16 = h_bf16.grad.detach().clone()

    # Second call must reuse cached ref_w2 without recomputing quad_rbf_weight_h2 on ref.
    w2_after_first = w2_calls
    _idx2, _lp2 = train_sft._chunked_teacher_topk_logprobs(
        ref,
        out_fp32.final_hidden.detach(),
        out_fp32.final_quad_hidden.detach(),
        y != -100,
        32,
        chunk_size=32,
        compute_dtype=torch.bfloat16,
    )
    assert w2_calls == w2_after_first, "ref_w2 must be cached across microbatches"

    # Parity check: rel error <= 1e-3 and grad cosine >= 0.9999.
    rel_err = abs(float(loss_bf16.item()) - float(loss_fp32.item())) / max(
        1e-6, abs(float(loss_fp32.item()))
    )
    assert rel_err <= 1e-3, f"BF16 KL-anchor rel_err={rel_err:.6f} > 1e-3"
    grad_cos = float(
        torch.nn.functional.cosine_similarity(
            g_fp32.reshape(1, -1), g_bf16.reshape(1, -1)
        ).item()
    )
    assert grad_cos >= 0.9999, f"BF16 KL-anchor grad_cos={grad_cos:.6f} < 0.9999"


def test_sft_zero_sync_found_inf_nonlog_skip_and_kl_autograd_gate(tmp_path: Path, monkeypatch):
    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=12)
    ckpt_p = tmp_path / "s1.pt"
    _save_stage1_v5_ckpt(ckpt_p, seed=31)

    # 1) Verify optimizer.step(found_inf=...) is wired, non-log step skips work cleanly
    #    on weights & tokens, and return_final_hidden stays constant across kl_anchor_every=2.
    step_found_inf_seen: list[bool] = []
    autograd_grad_calls = 0
    return_final_hidden_flags: list[bool] = []

    orig_build_opt = train_sft.build_optimizer
    orig_autograd_grad = torch.autograd.grad

    def _wrap_build_opt(model, **kwargs):
        opt = orig_build_opt(model, **kwargs)
        orig_step = opt.step

        def _spy_step(closure=None, found_inf=None):
            step_found_inf_seen.append(found_inf is not None)
            return orig_step(closure=closure, found_inf=found_inf)

        opt.step = _spy_step
        return opt

    def _spy_autograd_grad(*a, **k):
        nonlocal autograd_grad_calls
        autograd_grad_calls += 1
        return orig_autograd_grad(*a, **k)

    orig_build_model = train_sft.build_model

    def _wrap_build_model(cfg, **kwargs):
        m = orig_build_model(cfg, **kwargs)
        orig_fwd = m.forward

        def _spy_fwd(*a, **k):
            if m.training:
                return_final_hidden_flags.append(bool(k.get("return_final_hidden", False)))
            return orig_fwd(*a, **k)

        m.forward = _spy_fwd
        return m

    monkeypatch.setattr(train_sft, "build_optimizer", _wrap_build_opt)
    monkeypatch.setattr(torch.autograd, "grad", _spy_autograd_grad)
    monkeypatch.setattr(train_sft, "build_model", _wrap_build_model)

    # Inject NaN grad ONLY on step 2 (non-log step since log_every=3, max_steps=3).
    clip_calls = 0
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _nan_on_step2(*a, **k):
        nonlocal clip_calls
        clip_calls += 1
        if clip_calls == 2:
            return torch.tensor(float("nan"))
        return orig_clip(*a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _nan_on_step2)

    out_dir = tmp_path / "sync_run"
    args = train_sft.parse_args(
        [
            "--ckpt",
            str(ckpt_p),
            "--kl-anchor-ckpt",
            str(ckpt_p),
            "--kl-anchor-weight",
            "0.1",
            "--kl-anchor-every",
            "2",
            "--kl-anchor-top-k",
            "16",
            "--sft-data",
            str(data),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--ce-chunk-size",
            "16",
            "--seq-len",
            "32",
            "--batch-size",
            "1",
            "--grad-accum",
            "3",
            "--pack",
            "--max-steps",
            "3",
            "--log-every",
            "1",
            "--save-every",
            "0",
            "--prefetch-batches",
            "0",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--lr",
            "1e-3",
            "--deep-supervision",
            "final_only",
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = train_sft.train_sft(args, tokenizer=tok)

    # Every step passed found_inf tensor to optimizer.step.
    assert step_found_inf_seen == [True, True, True]
    # Step 2 (of 3) was skipped -> exactly 2 * (1 * 3 * 32) = 192 packed tokens counted.
    assert res["tokens_seen"] == 2 * (1 * 3 * 32)
    # Only step 2 applied KL anchor (step % 2 == 0) with grad_accum=3, and autograd.grad
    # was gated to micro_idx == 0 -> called AT MOST ONCE (not 3x!).
    assert autograd_grad_calls == 1
    # return_final_hidden=True was constant on ALL 9 training micro-forwards (steps 1,2,3).
    assert len(return_final_hidden_flags) == 9
    assert all(return_final_hidden_flags)


def test_prebucket_warmup_ema_b3_invariance_and_oom_reraise():
    cfg = cfg_mod.get_preset_config("looped_engram_50m_v5", **_tiny_v5_overrides())
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    m.train()
    m.engram_table.set_ema_update_active(True)
    m.engram_table.ema_steps.fill_(7.0)
    m.engram_table.ema_mean_uni.fill_(0.3)
    m.engram_table.ema_mean_hash.fill_(-0.2)

    opt = train_sft.build_optimizer(m, lr=1e-3)
    uni_before = m.engram_table.ema_mean_uni.clone()
    hash_before = m.engram_table.ema_mean_hash.clone()
    steps_before = m.engram_table.ema_steps.clone()
    rng_before = torch.get_rng_state().clone()

    toggled = []
    orig_set_ema = m.engram_table.set_ema_update_active

    def _spy_set_ema(active: bool):
        toggled.append(active)
        return orig_set_ema(active)

    m.engram_table.set_ema_update_active = _spy_set_ema

    n_warm = train_sft._run_sft_prebucket_warmup(
        m,
        opt,
        cfg,
        device=torch.device("cpu"),
        autocast_ctx=train_sft.nullcontext,
        seq_len=16,
        batch_size=1,
        loop_min=2,
        loop_max=2,
        deep_supervision="stochastic",
        aux_exit_tensors=[torch.tensor(0, dtype=torch.long)],
        aux_exit_weight=0.1,
        aux_self_distill_weight=0.0,
        loopcd_mode="none",
        loopcd_alpha=0.0,
        loopcd_early_arg=1,
        loopcd_stop_grad_early=True,
        loop_margin_rank_weight=0.0,
        loop_margin_rank_margin=0.05,
        return_final_hidden=False,
        doc_boundary_kw=None,
        sft_keep_grads=False,
        use_inductor_cudagraphs=False,
    )
    assert n_warm == 2
    assert toggled == [], "B-3: warmup must never toggle set_ema_update_active"
    assert torch.equal(m.engram_table.ema_mean_uni, uni_before)
    assert torch.equal(m.engram_table.ema_mean_hash, hash_before)
    assert torch.equal(m.engram_table.ema_steps, steps_before)
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Wave 4 #18.5: OutOfMemoryError inside warmup must be re-raised, never swallowed.
    def _oom_fwd(*a, **k):
        raise torch.OutOfMemoryError("simulated OOM")

    m.forward = _oom_fwd
    with pytest.raises(torch.OutOfMemoryError):
        train_sft._run_sft_prebucket_warmup(
            m,
            opt,
            cfg,
            device=torch.device("cpu"),
            autocast_ctx=train_sft.nullcontext,
            seq_len=16,
            batch_size=1,
            loop_min=2,
            loop_max=2,
            deep_supervision="final_only",
            aux_exit_tensors=[torch.tensor(0, dtype=torch.long)],
            aux_exit_weight=0.1,
            aux_self_distill_weight=0.0,
            loopcd_mode="none",
            loopcd_alpha=0.0,
            loopcd_early_arg=1,
            loopcd_stop_grad_early=True,
            loop_margin_rank_weight=0.0,
            loop_margin_rank_margin=0.05,
            return_final_hidden=False,
            doc_boundary_kw=None,
            sft_keep_grads=False,
            use_inductor_cudagraphs=False,
        )


def test_p2_ema_eval_recenters_oec_on_v5(tmp_path: Path, monkeypatch):
    tok = _TinyTokenizer()
    data = _write_sft_jsonl(tmp_path / "sft.jsonl", n=4)
    ckpt_p = tmp_path / "s1.pt"
    _save_stage1_v5_ckpt(ckpt_p, seed=41)

    # Inject a deliberate nonzero column mean into the EMA shadow's tok_emb.weight
    # so only the P2 post-swap center_output_embeddings_() call can restore |mean| < 1e-6.
    orig_update = train_sft.update_ema_shadow

    def _drifting_ema_update(shadow, model, decay, **kwargs):
        orig_update(shadow, model, decay, **kwargs)
        if "tok_emb.weight" in shadow:
            shadow["tok_emb.weight"].add_(1.5)

    monkeypatch.setattr(train_sft, "update_ema_shadow", _drifting_ema_update)

    out_dir = tmp_path / "ema_oec"
    args = train_sft.parse_args(
        [
            "--ckpt",
            str(ckpt_p),
            "--sft-data",
            str(data),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-backend",
            "chunked",
            "--ce-chunk-size",
            "16",
            "--seq-len",
            "48",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--log-every",
            "1",
            "--save-every",
            "0",
            "--prefetch-batches",
            "0",
            "--min-loops",
            "2",
            "--max-loops",
            "2",
            "--lr",
            "1e-3",
            "--ema-decay",
            "0.9",
            "--ema-eval",
            "--deep-supervision",
            "final_only",
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = train_sft.train_sft(args, tokenizer=tok)

    final = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert final["ema_meta"]["eval_applied"] is True
    assert (
        final["model_state_dict"]["tok_emb.weight"].float().mean(dim=0).abs().max().item()
        < 1e-6
    )


def test_run_stage34_v3_sh_v5_packed_tail_loop_defaults_and_env_overrides(tmp_path: Path):
    script = REPO_ROOT / "scripts" / "run_stage34_v3.sh"
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    data_dir = tmp_path / "data"
    cache_dir = data_dir / "eval_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "stub.json").write_text("[]\n", encoding="utf-8")
    s2_ckpt = tmp_path / "s2.pt"
    s2_ckpt.write_bytes(b"S2")

    # 1) 50m_v5 defaults: packed doc-masked, tail_loop(4,3), B=16 GA=2.
    proc_v5 = subprocess.run(
        [
            "bash",
            str(script),
            "--variant",
            "looped_engram_50m_v5",
            "--stage2-ckpt",
            str(s2_ckpt),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(tmp_path / "w_v5"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_v5.returncode == 0, proc_v5.stderr
    sft_lines_v5 = [
        ln for ln in proc_v5.stdout.splitlines() if "train_sft.py" in ln
    ]
    assert len(sft_lines_v5) >= 2
    for ln in sft_lines_v5:
        assert "--pack" in ln
        assert "--use-eot-doc-mask" in ln
        assert "--grad-checkpoint-mode tail_loop" in ln
        assert "--ckpt-trigger-r 4" in ln
        assert "--ckpt-from-loop 3" in ln
        assert "--batch-size 16" in ln
        assert "--grad-accum 2" in ln

    # 2) 100m_v5 defaults: B=8 GA=4.
    proc_100m = subprocess.run(
        [
            "bash",
            str(script),
            "--variant",
            "looped_engram_100m_v5",
            "--stage2-ckpt",
            str(s2_ckpt),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(tmp_path / "w_100m"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_100m.returncode == 0, proc_100m.stderr
    sft_lines_100m = [
        ln for ln in proc_100m.stdout.splitlines() if "train_sft.py" in ln
    ]
    assert sft_lines_100m and all(
        "--batch-size 8" in ln and "--grad-accum 4" in ln for ln in sft_lines_100m
    )

    # 3) Explicit env overrides (e.g. H200 B=32 GA=1 ckpt=none or SFT_PACK=0) win.
    env_ov = os.environ.copy()
    env_ov.update(
        {
            "BATCH_SIZE": "32",
            "GRAD_ACCUM": "1",
            "SFT_PACK": "0",
            "SFT_GRAD_CKPT_MODE": "none",
        }
    )
    proc_ov = subprocess.run(
        [
            "bash",
            str(script),
            "--variant",
            "looped_engram_50m_v5",
            "--stage2-ckpt",
            str(s2_ckpt),
            "--data-dir",
            str(data_dir),
            "--work-root",
            str(tmp_path / "w_ov"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env_ov,
    )
    assert proc_ov.returncode == 0, proc_ov.stderr
    sft_lines_ov = [
        ln for ln in proc_ov.stdout.splitlines() if "train_sft.py" in ln
    ]
    assert sft_lines_ov
    for ln in sft_lines_ov:
        assert "--batch-size 32" in ln
        assert "--grad-accum 1" in ln
        assert "--grad-checkpoint-mode none" in ln
        assert " --pack " not in f" {ln} "
