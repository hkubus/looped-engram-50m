"""Regression tests for Blackwell G4 optimizations and le50m-adv-review P0/P1 gate fixes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from config import get_preset_config
import eval_mc
from extract_teacher_logits import extract_shards
from fused_ops import fused_qkv_qk_norm_rope
from logit_shards import (
    OfflineLogitShardDataset,
    read_logit_shard,
    write_logit_shard,
    write_logit_shard_with_sha256,
)
from losses import (
    chunked_linear_cross_entropy,
    chunked_topk_kd_loss,
    dual_linear_cross_entropy,
)
from model import (
    EngramTableV2,
    LoopedKVCache,
    PerHeadRMSNorm,
    apply_rope,
    build_model,
)
from optim import _partition_saved_param_names, build_optimizer
import train
import train_kd
from triton_ce import triton_dual_linear_cross_entropy, triton_linear_cross_entropy


def _tiny_v2_cfg(**overrides):
    kw = dict(
        vocab_size=128,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(67, 71),
        engram_core_layer_idx=0,
        nope_layer_indices=(1,),
        ce_chunk_size=16,
    )
    kw.update(overrides)
    return get_preset_config("looped_engram_100m_v2b", **kw)


def test_p0_1_cli_choices_v2_variants_and_loop_ckpt():
    for v in ("looped_engram_50m_v15", "looped_engram_100m_v2b", "looped_engram_100m_v2c"):
        a_tr = train.parse_args(["--variant", v, "--grad-checkpoint-mode", "loop", "--stop-before-decay"])
        assert a_tr.variant == v
        assert a_tr.grad_checkpoint_mode == "loop"
        assert a_tr.stop_before_decay is True

        a_kd = train_kd.parse_args(["--variant", v, "--grad-checkpoint-mode", "loop"])
        assert a_kd.variant == v
        assert a_kd.grad_checkpoint_mode == "loop"

        a_ev = eval_mc.parse_args(["--variant", v])
        assert a_ev.variant == v


def test_p0_2_ce_and_kd_native_bias_parity():
    torch.manual_seed(42)
    N, D, V, K = 17, 16, 97, 6
    x1 = torch.randn(N, D, requires_grad=True)
    x2 = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    b = torch.randn(V, requires_grad=True)
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    targets[4] = -100

    # Reference single CE with bias
    x1_ref = x1.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    ref_loss = F.cross_entropy(F.linear(x1_ref, w_ref, b_ref), targets, ignore_index=-100)
    ref_loss.backward()

    # triton_linear_cross_entropy (CPU tiled path) with bias
    x1_t = x1.detach().clone().requires_grad_(True)
    w_t = w.detach().clone().requires_grad_(True)
    b_t = b.detach().clone().requires_grad_(True)
    t_loss = triton_linear_cross_entropy(x1_t, w_t, targets, ignore_index=-100, bias=b_t)
    t_loss.backward()
    assert torch.allclose(t_loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1_t.grad, x1_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_t.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_t.grad, b_ref.grad, atol=1e-5, rtol=1e-5)

    # chunked_linear_cross_entropy with bias
    x1_c = x1.detach().clone().requires_grad_(True)
    w_c = w.detach().clone().requires_grad_(True)
    b_c = b.detach().clone().requires_grad_(True)
    c_loss = chunked_linear_cross_entropy(x1_c, w_c, targets, chunk_size=5, backend="chunked", bias=b_c)
    c_loss.backward()
    assert torch.allclose(c_loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1_c.grad, x1_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_c.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_c.grad, b_ref.grad, atol=1e-5, rtol=1e-5)

    # Dual CE with bias parity
    x1_dr = x1.detach().clone().requires_grad_(True)
    x2_dr = x2.detach().clone().requires_grad_(True)
    w_dr = w.detach().clone().requires_grad_(True)
    b_dr = b.detach().clone().requires_grad_(True)
    l1_r = F.cross_entropy(F.linear(x1_dr, w_dr, b_dr), targets, ignore_index=-100)
    l2_r = F.cross_entropy(F.linear(x2_dr, w_dr, b_dr), targets, ignore_index=-100)
    (0.3 * l1_r + 0.7 * l2_r).backward()

    x1_d = x1.detach().clone().requires_grad_(True)
    x2_d = x2.detach().clone().requires_grad_(True)
    w_d = w.detach().clone().requires_grad_(True)
    b_d = b.detach().clone().requires_grad_(True)
    l1_d, l2_d = triton_dual_linear_cross_entropy(x1_d, x2_d, w_d, targets, ignore_index=-100, bias=b_d)
    (0.3 * l1_d + 0.7 * l2_d).backward()
    assert torch.allclose(l1_d, l1_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(l2_d, l2_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1_d.grad, x1_dr.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x2_d.grad, x2_dr.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_d.grad, w_dr.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_d.grad, b_dr.grad, atol=1e-5, rtol=1e-5)

    # KD loss with bias parity
    t_logits_full = torch.randn(N, V)
    t_lp_full = F.log_softmax(t_logits_full, dim=-1)
    topk_lp, topk_idx = torch.topk(t_lp_full, k=K, dim=-1)

    x1_k = x1.detach().clone().requires_grad_(True)
    w_k = w.detach().clone().requires_grad_(True)
    b_k = b.detach().clone().requires_grad_(True)
    tot_k, kl_k, ce_k = chunked_topk_kd_loss(
        x1_k, w_k, topk_idx, topk_lp, targets=targets, temperature=1.0, alpha=0.7, chunk_size=5, bias=b_k
    )
    tot_k.backward()
    assert b_k.grad is not None and torch.isfinite(b_k.grad).all() and b_k.grad.abs().sum() > 0


def test_p0_3_engram_table_v2_1gram_shape_resume_compat():
    cfg = _tiny_v2_cfg(vocab_size=128)
    # Collapsing canon_table (max = 40 < 128) vs identity canon_table (max = 128)
    collapsed_canon = (torch.arange(128, dtype=torch.int64) % 40) + 1
    m_train = build_model(cfg, canon_table=collapsed_canon, load_canon_from_tokenizer=False)
    m_resume = build_model(cfg, canon_table=None, load_canon_from_tokenizer=False)

    assert m_train.engram_table.table_1gram.weight.shape == (129, cfg.engram_d_head)
    assert m_resume.engram_table.table_1gram.weight.shape == (129, cfg.engram_d_head)

    # Strict load succeeds even without passing canon_table on resume/KD/eval
    m_resume.load_state_dict(m_train.state_dict(), strict=True)
    assert torch.equal(m_resume.engram_table.canon_table, collapsed_canon)

    # Legacy smaller table_1gram checkpoint also loads cleanly via zero-padding
    legacy_sd = dict(m_train.state_dict())
    legacy_sd["engram_table.table_1gram.weight"] = legacy_sd["engram_table.table_1gram.weight"][:41].clone()
    m_legacy = build_model(cfg, load_canon_from_tokenizer=False)
    m_legacy.load_state_dict(legacy_sd, strict=True)
    assert torch.equal(
        m_legacy.engram_table.table_1gram.weight[:41],
        m_train.engram_table.table_1gram.weight[:41],
    )


def test_p0_4_optim_muon_excludes_per_head_qk_norm_and_v_res_lambdas():
    cfg = _tiny_v2_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    opt = build_optimizer(model, optimizer_name="muon", lr=3e-4, muon_lr=1e-3)

    param_to_name = {id(p): n for n, p in model.named_parameters()}
    group_by_name = {g["name"]: {param_to_name[id(p)] for p in g["params"]} for g in opt.param_groups}

    muon_names = group_by_name.get("muon_2d", set())
    no_decay_names = group_by_name.get("adamw_no_decay", set())

    for n in muon_names:
        assert "norm" not in n, f"norm param leaked into muon_2d: {n}"
        assert "v_res_lambdas" not in n, f"v_res_lambdas leaked into muon_2d: {n}"
    assert "v_res_lambdas" in no_decay_names
    assert any(n.endswith("q_norm.weight") for n in no_decay_names)
    assert any(n.endswith("k_norm.weight") for n in no_decay_names)

    # Partition helper must match build_optimizer exactly
    buckets = _partition_saved_param_names(model.state_dict(), is_muon=True)
    part_muon = {n for n, _ in buckets.get("muon_2d", [])}
    part_nd = {n for n, _ in buckets.get("adamw_no_decay", [])}
    assert "v_res_lambdas" in part_nd and "v_res_lambdas" not in part_muon
    assert not any("norm" in n for n in part_muon)


def test_p0_5_and_p1_1_train_kd_v2_fourier_film_and_final_exit_only(tmp_path: Path):
    cfg = _tiny_v2_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    ckpt_path = tmp_path / "v2_student.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": m.state_dict(),
            "step": 1,
            "tokens_seen": 64,
        },
        ckpt_path,
    )

    # Offline shard with stride=1
    shard_dir = tmp_path / "logits"
    shard_dir.mkdir()
    N_seq, T, K = 8, 16, 4
    tokens = np.random.randint(0, cfg.vocab_size, size=(N_seq, T + 1), dtype=np.int32)
    topk_ids = np.random.randint(0, cfg.vocab_size, size=(N_seq, T, K), dtype=np.int32)
    topk_lp = np.full((N_seq, T, K), -2.0, dtype=np.float16)
    write_logit_shard(
        shard_dir / "shard_00000.logits.zst",
        teacher="dummy-teacher",
        vocab_size=cfg.vocab_size,
        stride=1,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )

    out_dir = tmp_path / "kd_out"
    args = train_kd.parse_args(
        [
            "--student-ckpt",
            str(ckpt_path),
            "--teacher-logits-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir),
            "--min-loops",
            "2",
            "--max-loops",
            "4",
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--dtype",
            "fp32",
            "--device",
            "cpu",
            "--no-compile",
            "--eval-every",
            "0",
            "--save-every",
            "0",
            "--log-every",
            "1",
        ]
    )
    res = train_kd.train_kd(args)
    assert Path(res["final_checkpoint"]).exists()


def test_p0_7_8_9_extraction_streaming_sha256_upload_retry_and_truncated_resume(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("extract_teacher_logits.time.sleep", lambda _s: None)
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    seq_len = 8
    # Create 2 input shards with 6 sequences each (48 tokens/shard -> 96 tokens total)
    for i in range(2):
        toks = np.arange(i * 100, i * 100 + 6 * (seq_len + 1), dtype=np.uint32) % 64
        toks.tofile(in_dir / f"shard_{i:05d}.bin")

    # Verify streaming write_logit_shard_with_sha256 matches exact file sha256
    test_p = tmp_path / "sha_test.logits.zst"
    _, _, _, got_sha = write_logit_shard_with_sha256(
        test_p,
        teacher="t",
        vocab_size=64,
        stride=1,
        tokens=np.zeros((2, seq_len + 1), dtype=np.int32),
        topk_ids=np.zeros((2, seq_len, 4), dtype=np.int32),
        topk_logprobs=np.full((2, seq_len, 4), -1.0, dtype=np.float16),
    )
    assert got_sha == hashlib.sha256(test_p.read_bytes()).hexdigest()

    class _DummyExtractor:
        quantization = "nvfp4"

        def extract_batch(self, input_ids, *, top_k=4, stride=1, **_kw):
            B, T = input_ids.shape
            ids = np.zeros((B, T, top_k), dtype=np.int32)
            lp = np.full((B, T, top_k), -1.0, dtype=np.float16)
            return ids, lp

    in_shards = sorted(in_dir.glob("*.bin"))
    # Run 1: cap at 64 tokens (shard 0 full 48 tok, shard 1 truncated to 16 tok) with failing upload_cmd
    extract_shards(
        _DummyExtractor(),
        in_shards,
        out_dir,
        teacher="dummy-nvfp4",
        vocab_size=64,
        seq_len=seq_len,
        batch_size=2,
        top_k=4,
        stride=1,
        max_tokens=64,
        resume=True,
        upload_cmd="false {path}",
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    by_name = {s["filename"]: s for s in manifest["shards"]}
    assert by_name["shard_00000.logits.zst"]["truncated"] is False
    assert by_name["shard_00001.logits.zst"]["truncated"] is True
    assert by_name["shard_00000.logits.zst"]["uploaded"] is False

    # Run 2: extend cap to 0 (all 96 tokens) with succeeding upload_cmd and --resume
    uploaded_log = tmp_path / "uploaded.txt"
    extract_shards(
        _DummyExtractor(),
        in_shards,
        out_dir,
        teacher="dummy-nvfp4",
        vocab_size=64,
        seq_len=seq_len,
        batch_size=2,
        top_k=4,
        stride=1,
        max_tokens=0,
        resume=True,
        upload_cmd=f"echo {{path}} >> {uploaded_log}",
    )
    manifest2 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    by_name2 = {s["filename"]: s for s in manifest2["shards"]}
    # Truncated shard 1 was regenerated to full 6 seqs (48 tok), and shard 0 upload was retried!
    assert by_name2["shard_00001.logits.zst"]["truncated"] is False
    assert by_name2["shard_00001.logits.zst"]["num_seqs"] == 6
    assert by_name2["shard_00000.logits.zst"]["uploaded"] is True
    assert by_name2["shard_00001.logits.zst"]["uploaded"] is True
    assert "shard_00000.logits.zst" in uploaded_log.read_text(encoding="utf-8")


def test_p1_3_engram_table_v2_eot_reset():
    torch.manual_seed(7)
    eot = 127
    tbl = EngramTableV2(
        vocab_size=128,
        d_head=8,
        primes_2gram=(53, 59),
        primes_3gram=(67, 71),
        dropout=0.0,
        engram_1gram=True,
        engram_splitmix64=True,
        eot_token_id=eot,
    )
    tbl.eval()
    doc_b = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    packed1 = torch.cat([torch.tensor([[1, 2, 3, eot]]), doc_b], dim=1)
    packed2 = torch.cat([torch.tensor([[9, 8, 7, eot]]), doc_b], dim=1)
    out1 = tbl(packed1)[:, 4:, :]
    out2 = tbl(packed2)[:, 4:, :]
    assert torch.allclose(out1, out2, atol=0.0)


def test_wsd_stop_before_decay_flag(tmp_path: Path, monkeypatch):
    tiny_cfg = get_preset_config(
        "plain_50m",
        vocab_size=128,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_layers=2,
        max_seq_len=32,
        ce_chunk_size=16,
    )
    monkeypatch.setattr(train, "get_preset_config", lambda *_a, **_kw: tiny_cfg)
    args = train.parse_args(
        [
            "--variant",
            "plain_50m",
            "--out-dir",
            str(tmp_path / "wsd_run"),
            "--synthetic",
            "--lr-schedule",
            "wsd",
            "--warmup-frac",
            "0.2",
            "--decay-frac",
            "0.4",
            "--max-steps",
            "5",
            "--stop-before-decay",
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--dtype",
            "fp32",
            "--device",
            "cpu",
            "--no-compile",
            "--eval-every",
            "0",
            "--save-every",
            "0",
            "--log-every",
            "1",
        ]
    )
    res = train.train(args)
    assert res["steps"] == 3  # decay_start = 5 - 2 = 3
    assert Path(res["final_checkpoint"]).name == "ckpt_stable_end.pt"
    assert Path(res["final_checkpoint"]).exists()
    assert not (tmp_path / "wsd_run" / "ckpt_final.pt").exists()


def test_fused_qkv_qk_norm_rope_per_head_parity():
    torch.manual_seed(11)
    B, T, H_Q, H_KV, D = 2, 7, 4, 2, 16
    qkv = torch.randn(B, T, (H_Q + 2 * H_KV) * D, requires_grad=True)
    qn = PerHeadRMSNorm(H_Q, D, eps=1e-6)
    kn = PerHeadRMSNorm(H_KV, D, eps=1e-6)
    with torch.no_grad():
        qn.weight.normal_(1.0, 0.1)
        kn.weight.normal_(1.0, 0.1)
    cos = torch.randn(1, T, 1, D // 2)
    sin = torch.randn(1, T, 1, D // 2)

    # Reference
    qkv_r = qkv.detach().clone().requires_grad_(True)
    qw_r = qn.weight.detach().clone().requires_grad_(True)
    kw_r = kn.weight.detach().clone().requires_grad_(True)
    qr, kr, vr = qkv_r.split((H_Q * D, H_KV * D, H_KV * D), dim=-1)
    qn_tmp = PerHeadRMSNorm(H_Q, D, eps=1e-6)
    kn_tmp = PerHeadRMSNorm(H_KV, D, eps=1e-6)
    qn_tmp.weight = torch.nn.Parameter(qw_r)
    kn_tmp.weight = torch.nn.Parameter(kw_r)
    q_ref = apply_rope(qn_tmp(qr.view(B, T, H_Q, D)), cos, sin)
    k_ref = apply_rope(kn_tmp(kr.view(B, T, H_KV, D)), cos, sin)
    v_ref = vr.view(B, T, H_KV, D)

    # Fused op (CPU ref path)
    q_f, k_f, v_f = fused_qkv_qk_norm_rope(qkv, qn.weight, kn.weight, cos, sin, H_Q, H_KV, D, 1e-6)
    assert torch.allclose(q_f, q_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_f, k_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_f, v_ref, atol=1e-5, rtol=1e-5)

    gq = torch.randn_like(q_ref)
    gk = torch.randn_like(k_ref)
    gv = torch.randn_like(v_ref)
    (q_ref * gq).sum().add((k_ref * gk).sum()).add((v_ref * gv).sum()).backward()
    (q_f * gq).sum().add((k_f * gk).sum()).add((v_f * gv).sum()).backward()
    assert torch.allclose(qkv.grad, qkv_r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(qn.weight.grad, qn_tmp.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kn.weight.grad, kn_tmp.weight.grad, atol=1e-5, rtol=1e-5)


def test_offline_logit_shard_dataset_lookahead_and_zero_copy(tmp_path: Path):
    for i in range(3):
        toks = np.full((4, 9), i + 1, dtype=np.int32)
        ids = np.full((4, 8, 4), i + 2, dtype=np.int32)
        lp = np.full((4, 8, 4), -1.0 - i, dtype=np.float16)
        write_logit_shard(
            tmp_path / f"shard_{i:05d}.logits.zst",
            teacher="t",
            vocab_size=64,
            stride=1,
            tokens=toks,
            topk_ids=ids,
            topk_logprobs=lp,
        )

    s0 = read_logit_shard(tmp_path / "shard_00000.logits.zst")
    assert s0._raw_buf is not None
    assert int(s0.input_ids[0, 0]) == 1

    with OfflineLogitShardDataset(
        tmp_path,
        batch_size=2,
        seq_len=8,
        expected_vocab_size=64,
        shuffle_shards=False,
        prefetch_batches=2,
        pin_memory=False,
    ) as ds:
        batches = [ds.next_batch() for _ in range(7)]  # crosses all 3 shards + wraps epoch
        assert len(batches) == 7
        assert int(batches[0][0][0, 0].item()) == 1
        assert int(batches[2][0][0, 0].item()) == 2
        assert int(batches[4][0][0, 0].item()) == 3
        assert int(batches[6][0][0, 0].item()) == 1


def test_shell_scripts_syntax_and_flags():
    for script in ("run_extract_g4.sh", "run_g4.sh"):
        res = subprocess.run(["bash", "-n", script], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed on {script}: {res.stderr}"
    help_out = subprocess.run(
        ["bash", "run_extract_g4.sh", "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "--1b" in help_out
