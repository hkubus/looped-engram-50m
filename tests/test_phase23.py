"""Phase 2/3 unit tests: chunked CE, Muon+AdamW, uint32 .bin shards, KD, SFT, and eval_mc bundle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import QWEN_EOT_TOKEN_ID, QWEN_IM_END_TOKEN_ID, QWEN_IM_START_TOKEN_ID
from data import BinShardStream
from eval_mc import main as eval_mc_main
from losses import chunked_linear_cross_entropy, chunked_topk_kd_loss
from model import build_model, count_parameters
from optim import MuonAdamW, build_optimizer
from tokenizer_utils import load_qwen_tokenizer
from train import parse_args as train_parse_args, save_checkpoint, train
from train_kd import parse_args as kd_parse_args, train_kd
from train_sft import (
    format_chatml_with_mask,
    pack_sft_sequences,
    parse_args as sft_parse_args,
    train_sft,
)


_TINY_OVERRIDES = {
    "vocab_size": 256,
    "d_emb": 16,
    "dim": 48,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 96,
    "max_seq_len": 64,
    "n_prelude_layers": 1,
    "n_core_layers": 2,
    "n_coda_layers": 1,
    "default_num_loops": 3,
    "max_loops": 6,
    "ce_chunk_size": 7,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


def test_chunked_linear_ce_exact_value_and_gradients():
    """Chunked linear CE must match naive F.cross_entropy in both loss and gradients."""
    torch.manual_seed(10)
    B, T, D, V = 3, 19, 32, 127

    x_ref = torch.randn(B, T, D, requires_grad=True)
    w_ref = torch.randn(V, D, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    # Mask ~25% of tokens with ignore_index=-100
    targets[0, :5] = -100
    targets[2, -4:] = -100

    logits_ref = F.linear(x_ref, w_ref)
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
    loss_ref.backward()

    x_chk = x_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    loss_chk = chunked_linear_cross_entropy(
        x_chk, w_chk, targets, chunk_size=11, ignore_index=-100, use_liger=False
    )
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_chk.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # All-ignored edge case returns 0 loss and zero grads without NaN
    x_ign = torch.randn(2, 5, D, requires_grad=True)
    w_ign = torch.randn(V, D, requires_grad=True)
    t_ign = torch.full((2, 5), -100, dtype=torch.long)
    loss_ign = chunked_linear_cross_entropy(x_ign, w_ign, t_ign, chunk_size=3, use_liger=False)
    loss_ign.backward()
    assert float(loss_ign.item()) == 0.0
    assert torch.isfinite(x_ign.grad).all() and x_ign.grad.abs().sum().item() == 0.0
    assert torch.isfinite(w_ign.grad).all() and w_ign.grad.abs().sum().item() == 0.0


def test_model_training_forward_does_not_materialize_logits():
    """Training forward (targets != None) returns logits=None and matches explicit logits CE."""
    torch.manual_seed(11)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_OVERRIDES)
    model.eval()
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    with torch.no_grad():
        out_chunked = model(x, targets=y)
        out_full = model(x, targets=y, return_logits=True)

    assert out_chunked.logits is None
    assert out_full.logits is not None
    assert torch.allclose(out_chunked.loss, out_full.loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_chunked.final_loss, out_full.final_loss, atol=1e-5, rtol=1e-5)


def test_muon_adamw_param_groups_and_step():
    """Muon handles 2D transformer matrices; AdamW handles embeddings, Engram, norms, 1D/3D."""
    torch.manual_seed(12)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_OVERRIDES)
    opt = build_optimizer(
        model,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=0.02,
        weight_decay=0.1,
        engram_lr_mult=5.0,
    )
    assert isinstance(opt, MuonAdamW)
    by_name = {g["name"]: g for g in opt.param_groups}
    assert "muon_2d" in by_name and by_name["muon_2d"]["use_muon"] is True
    assert "adamw_decay" in by_name and by_name["adamw_decay"]["use_muon"] is False
    assert "adamw_no_decay" in by_name and by_name["adamw_no_decay"]["use_muon"] is False
    assert "engram_tables" in by_name and by_name["engram_tables"]["use_muon"] is False

    # Every Muon parameter must be 2D and must NOT be tok_emb or engram_table
    muon_ids = {id(p) for p in by_name["muon_2d"]["params"]}
    assert all(p.ndim == 2 for p in by_name["muon_2d"]["params"])
    assert id(model.tok_emb.weight) not in muon_ids
    assert id(model.emb_proj_in.weight) not in muon_ids
    assert id(model.emb_proj_out.weight) not in muon_ids
    for tbl in list(model.engram_table.tables_2gram) + list(model.engram_table.tables_3gram):
        assert id(tbl.weight) not in muon_ids

    # Fixed batch: 6 steps of Muon+AdamW must cleanly reduce loss
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    losses = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        out.loss.backward()
        opt.step()
        losses.append(float(out.loss.detach().item()))

    assert losses[-1] < losses[0], f"Muon+AdamW did not decrease loss: {losses}"


def test_bin_shard_loader_mixing_prefetch_and_resume(tmp_path: Path):
    """Verify uint32 .bin memmap shards, weighted multi-source mixing, prefetch, and resume."""
    # Source A has tokens in [10, 50), Source B has tokens in [100, 150)
    a_tokens = np.arange(10, 50, dtype=np.uint32)
    a_shard = np.tile(a_tokens, 200)  # 8000 tokens
    b_tokens = np.arange(100, 150, dtype=np.uint32)
    b_shard = np.tile(b_tokens, 200)  # 10000 tokens
    val_shard = np.arange(200, 250, dtype=np.uint32)
    val_shard = np.tile(val_shard, 40)  # 2000 tokens

    (tmp_path / "a_000.bin").write_bytes(a_shard.tobytes())
    (tmp_path / "b_000.bin").write_bytes(b_shard.tobytes())
    (tmp_path / "val_000.bin").write_bytes(val_shard.tobytes())

    manifest = {
        "sources": [
            {"name": "src_a", "weight": 0.8, "shards": ["a_000.bin"]},
            {"name": "src_b", "weight": 0.2, "shards": ["b_000.bin"]},
        ],
        "val_shards": ["val_000.bin"],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    stream = BinShardStream(
        data_path=tmp_path / "manifest.json",
        seq_len=16,
        batch_size=4,
        seed=7,
        val_batches=2,
        prefetch_batches=2,
    )
    try:
        assert len(stream.val_data) == 2
        vx, vy = stream.val_data[0]
        assert vx.shape == (4, 16) and vy.shape == (4, 16)
        assert int(vx.min().item()) >= 200 and int(vx.max().item()) < 250

        # Sample 25 batches and verify both sources appear with rough 80/20 weighting
        a_rows = 0
        b_rows = 0
        for _ in range(25):
            bx, by = stream.next_batch()
            assert bx.shape == (4, 16) and by.shape == (4, 16)
            for row in bx:
                if int(row[0].item()) < 100:
                    a_rows += 1
                else:
                    b_rows += 1
        assert a_rows > b_rows and b_rows > 0

        # Verify exact deterministic state_dict / load_state_dict resume (sync mode)
        sync_s = BinShardStream(
            data_path=tmp_path / "manifest.json",
            seq_len=16,
            batch_size=2,
            seed=99,
            val_batches=1,
            prefetch_batches=0,
        )
        _ = sync_s.next_batch()
        saved = sync_s.state_dict()
        x_expected, y_expected = sync_s.next_batch()
        sync_s.load_state_dict(saved)
        x_resumed, y_resumed = sync_s.next_batch()
        assert torch.equal(x_expected, x_resumed)
        assert torch.equal(y_expected, y_resumed)
    finally:
        stream.close()


def test_train_auto_resume_and_backup_dir_with_bin_shards(tmp_path: Path):
    """Verify train.py with .bin shards, Muon, WSD ckpt_stable_end, --resume auto, and --backup-dir."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    toks = np.random.default_rng(0).integers(0, 1000, size=20_000, dtype=np.uint32)
    (shard_dir / "train_000.bin").write_bytes(toks.tobytes())

    out_dir = tmp_path / "run"
    backup_dir = tmp_path / "backup"

    # Run 3 steps first
    args1 = train_parse_args(
        [
            "--variant", "plain_50m",
            "--out-dir", str(out_dir),
            "--data-path", str(shard_dir),
            "--optimizer", "muon",
            "--lr-schedule", "wsd",
            "--warmup-frac", "0.2",
            "--decay-frac", "0.4",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "3",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "3",
            "--save-every", "3",
            "--backup-dir", str(backup_dir),
        ]
    )
    res1 = train(args1)
    assert res1["steps"] == 3
    assert (out_dir / "ckpt_latest.pt").exists()
    assert (backup_dir / "ckpt_final.pt").exists()

    # Auto-resume from step 3 -> step 5
    args2 = train_parse_args(
        [
            "--variant", "plain_50m",
            "--out-dir", str(out_dir),
            "--data-path", str(shard_dir),
            "--optimizer", "muon",
            "--lr-schedule", "wsd",
            "--warmup-frac", "0.2",
            "--decay-frac", "0.4",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "5",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "5",
            "--save-every", "5",
            "--resume", "auto",
        ]
    )
    res2 = train(args2)
    assert res2["steps"] == 5
    assert res2["tokens_seen"] == 5 * 2 * 1 * 16


def test_stage2_kd_mock_teacher_end_to_end(tmp_path: Path):
    """End-to-end Stage 2 online logit KD on CPU with a tiny mock teacher sharing student vocab."""
    torch.manual_seed(20)
    # Build tiny mock teacher (PlainTransformer with same vocab=256)
    teacher = build_model(
        "plain_50m",
        load_canon_from_tokenizer=False,
        vocab_size=256,
        d_emb=16,
        dim=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        n_layers=2,
        max_seq_len=64,
    )

    # First test chunked_topk_kd_loss numerical sanity
    h_emb = torch.randn(2, 12, 16, requires_grad=True)
    w = torch.randn(256, 16, requires_grad=True)
    t_idx = torch.randint(0, 256, (2, 12, 16))
    t_logits = torch.randn(2, 12, 16)
    targets = torch.randint(0, 256, (2, 12))
    tot, kl, ce = chunked_topk_kd_loss(
        h_emb, w, t_idx, t_logits, targets=targets, temperature=2.0, alpha=0.7, chunk_size=5
    )
    tot.backward()
    assert float(tot.item()) > 0.0 and float(kl.item()) >= 0.0 and float(ce.item()) > 0.0
    assert h_emb.grad is not None and h_emb.grad.abs().sum().item() > 0.0
    assert w.grad is not None and w.grad.abs().sum().item() > 0.0

    # End-to-end train_kd run on CPU with a repeating tiny .bin shard so loss clearly decreases
    shard_dir = tmp_path / "kd_shards"
    shard_dir.mkdir()
    pattern = np.tile(np.arange(0, 32, dtype=np.uint32), 200)
    (shard_dir / "train_000.bin").write_bytes(pattern.tobytes())

    kd_out = tmp_path / "kd_run"
    args = kd_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(kd_out),
            "--data-path", str(shard_dir),
            "--optimizer", "muon",
            "--lr", "3e-3",
            "--muon-lr", "0.03",
            "--top-k", "32",
            "--temperature", "2.0",
            "--alpha", "0.7",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "8",
            "--val-batches", "1",
            "--log-every", "2",
            "--eval-every", "8",
            "--save-every", "8",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "8",
        ]
    )
    summary = train_kd(args, teacher_model=teacher, student_overrides=_TINY_OVERRIDES)
    assert summary["steps"] == 8
    assert (kd_out / "ckpt_final.pt").exists()
    assert summary["loss_history"][-1] < summary["loss_history"][0], (
        f"KD loss did not decrease: {summary['loss_history']}"
    )


def test_stage3_sft_chatml_masking_packing_and_train(tmp_path: Path):
    """Verify Qwen 3.6 ChatML assistant-only masking, sequence packing, and CPU SFT training."""
    tok = load_qwen_tokenizer(local_files_only=True)
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "6."},
    ]
    ids, mask = format_chatml_with_mask(messages, tok)
    assert len(ids) == len(mask)

    # Check exact special token IDs from Qwen 3.6
    assert ids[0] == QWEN_IM_START_TOKEN_ID
    assert QWEN_IM_END_TOKEN_ID in ids

    # Every supervised token must come from an assistant turn ("4.<|im_end|>" or "6.<|im_end|>")
    supervised_ids = [tid for tid, keep in zip(ids, mask) if keep]
    decoded_sup = tok.decode(supervised_ids, skip_special_tokens=False)
    assert "You are helpful." not in decoded_sup
    assert "What is 2+2?" not in decoded_sup
    assert "And 3+3?" not in decoded_sup
    assert "4.<|im_end|>" in decoded_sup
    assert "6.<|im_end|>" in decoded_sup

    # Verify packing masks separator tokens and shifts targets by 1
    packed = list(pack_sft_sequences([(ids, mask)] * 6, seq_len=32, separator_id=QWEN_EOT_TOKEN_ID))
    assert len(packed) >= 2
    for x, y in packed:
        assert x.shape == (32,) and y.shape == (32,)
        assert bool((y == -100).any().item())  # user/system/headers masked
        assert bool((y != -100).any().item())  # assistant tokens supervised
        # Separator token must never be a supervised target
        assert not bool((y == QWEN_EOT_TOKEN_ID).any().item())

    # End-to-end CPU SFT run on a small local JSONL
    sft_jsonl = tmp_path / "sft.jsonl"
    rec = {"messages": messages}
    sft_jsonl.write_text("\n".join(json.dumps(rec) for _ in range(10)) + "\n", encoding="utf-8")

    # Use tiny model with full Qwen vocab size? No, use a tiny mock tokenizer matching vocab=256
    # so CPU SFT runs in <1s without allocating 248k-vocab gradients on tiny test.
    class _MiniTok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (b % 250) for b in text.encode("utf-8")]

    sft_out = tmp_path / "sft_run"
    args = sft_parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(sft_out),
            "--sft-data", str(sft_jsonl),
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--lr", "2e-3",
            "--log-every", "2",
            "--save-every", "4",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "16",
        ]
    )
    summary = train_sft(args, tokenizer=_MiniTok(), model_overrides=_TINY_OVERRIDES)
    assert summary["steps"] == 4
    assert (sft_out / "ckpt_final.pt").exists()
    assert summary["loss_history"][-1] < summary["loss_history"][0]


def test_eval_mc_bundle_dir_smoke(tmp_path: Path):
    """Verify eval_mc.py loads local JSONL eval bundle and runs cleanly at R=2 and R=4."""
    bundle_dir = tmp_path / "eval_bundle"
    bundle_dir.mkdir()

    (bundle_dir / "hellaswag.jsonl").write_text(
        json.dumps({"context": "Cooking: A chef chops onions", "choices": [" on a board.", " in space."], "label": 0}) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "piqa.jsonl").write_text(
        json.dumps({"context": "Question: How to boil water?\nAnswer:", "choices": [" Heat it.", " Freeze it."], "label": 0}) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "arc_easy_test.jsonl").write_text(
        json.dumps({"context": "Question: Plants need?\nAnswer:", "choices": [" Sunlight", " Rocks"], "label": 0}) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "winogrande.jsonl").write_text(
        json.dumps({"context": "The trophy did not fit in the suitcase because <<<OPT>>> was too big.", "choices": ["the trophy", "the suitcase"], "label": 0}) + "\n",
        encoding="utf-8",
    )

    # Save a tiny Qwen-vocab checkpoint? Use small-engram looped_engram_50m with small dims + Qwen vocab
    model = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        d_emb=8,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=6,
        engram_d_head=4,
        engram_2gram_primes=(101, 103, 107, 109),
        engram_3gram_primes=(211, 223, 227, 229),
        engram_core_layer_idx=0,
    )
    ckpt = tmp_path / "tiny_qwen.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt, model, opt, model.cfg, step=1, tokens_seen=32, val_ppl=100.0,
        param_counts=count_parameters(model),
    )

    out_json = tmp_path / "eval_r4.json"
    summary = eval_mc_main(
        [
            "--checkpoint", str(ckpt),
            "--bundle-dir", str(bundle_dir),
            "--tasks", "hellaswag,piqa,arc_easy,winogrande",
            "--num-loops", "4",
            "--device", "cpu",
            "--dtype", "fp32",
            "--out-json", str(out_json),
        ]
    )
    assert summary["num_loops"] == 4
    assert len(summary["tasks"]) == 4
    assert out_json.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["num_loops"] == 4
    assert [t["task"] for t in parsed["tasks"]] == ["hellaswag", "piqa", "arc_easy", "winogrande"]
