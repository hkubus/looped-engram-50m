"""CPU test suite for ultra-fast offline Qwen4 top-K logit extraction and offline KD."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bench_extract
import extract_teacher_logits as etl
import logit_shards as ls
import train_kd
from losses import chunked_topk_kd_loss


class _TinyTeacher(nn.Module):
    """Minimal backbone + lm_head causal LM teacher for fast CPU parity tests."""

    def __init__(self, vocab_size: int = 256, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.model = _TinyBackbone(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


def _make_zipf_shard_arrays(
    num_seqs: int,
    seq_len: int,
    vocab_size: int,
    top_k: int,
    stride: int,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    tokens = np.clip(rng.zipf(1.35, size=(num_seqs, seq_len + 1)) - 1, 0, vocab_size - 1).astype(
        np.int32
    )
    lsteps = ls.logit_positions_per_seq(seq_len, stride)
    topk_ids = np.clip(
        rng.zipf(1.4, size=(num_seqs, lsteps, top_k)) - 1, 0, vocab_size - 1
    ).astype(np.int32)
    # Realistic descending log-probabilities in [-12, -0.05]
    raw_lp = -np.sort(rng.exponential(scale=1.5, size=(num_seqs, lsteps, top_k)), axis=-1)
    topk_lp = raw_lp.astype(np.float16)
    return tokens, topk_ids, topk_lp


@pytest.mark.parametrize("stride", [1, 2])
def test_logit_shard_roundtrip_and_compression_ratio(tmp_path: Path, stride: int) -> None:
    vocab_size = 248320
    top_k = 8
    seq_len = 256
    num_seqs = 32
    tokens, topk_ids, topk_lp = _make_zipf_shard_arrays(
        num_seqs=num_seqs,
        seq_len=seq_len,
        vocab_size=vocab_size,
        top_k=top_k,
        stride=stride,
        seed=123 + stride,
    )

    out_file = tmp_path / f"shard_s{stride}.logits.zst"
    hdr, raw_sz, comp_sz = ls.write_logit_shard(
        out_file,
        teacher="Qwen/Qwen4-35B-A3B-NVFP4",
        vocab_size=vocab_size,
        stride=stride,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        zstd_level=3,
    )
    assert out_file.exists()
    assert not list(tmp_path.glob("*.tmp*"))
    assert hdr.magic == ls.MAGIC
    assert hdr.version == ls.FORMAT_VERSION
    assert hdr.teacher == "Qwen/Qwen4-35B-A3B-NVFP4"
    assert hdr.vocab_size == vocab_size
    assert hdr.top_k == top_k
    assert hdr.stride == stride
    assert hdr.seq_len == seq_len
    assert hdr.num_seqs == num_seqs
    assert hdr.num_tokens == num_seqs * seq_len
    assert hdr.num_logit_positions == num_seqs * ls.logit_positions_per_seq(seq_len, stride)

    # Zipfian int32 IDs + fp16 logprobs should compress meaningfully (> 1.4x).
    ratio = raw_sz / comp_sz
    assert ratio > 1.4, f"Unexpectedly low zstd compression ratio: {ratio:.2f}x"

    hdr_only = ls.read_logit_shard_header(out_file)
    assert hdr_only == hdr

    loaded = ls.read_logit_shard(out_file, validate_values=True)
    assert loaded.header == hdr
    assert np.array_equal(loaded.input_ids, tokens[:, :-1])
    assert np.array_equal(loaded.target_ids, tokens[:, 1:])
    assert np.array_equal(loaded.topk_ids, topk_ids)
    assert np.array_equal(loaded.topk_logprobs, topk_lp)


def test_logit_shard_explicit_targets_and_corruption_validation(tmp_path: Path) -> None:
    vocab_size = 512
    input_ids = np.arange(32, dtype=np.int32).reshape(2, 16)
    target_ids = np.full((2, 16), -100, dtype=np.int32)
    target_ids[:, 8:] = input_ids[:, 8:]
    topk_ids = np.zeros((2, 16, 4), dtype=np.int32)
    topk_lp = np.full((2, 16, 4), -1.0, dtype=np.float16)

    p = tmp_path / "sft.logits.zst"
    ls.write_logit_shard(
        p,
        teacher="Qwen/Qwen4-35B-A3B-FP8",
        vocab_size=vocab_size,
        stride=1,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )
    loaded = ls.read_logit_shard(p, validate_values=True)
    assert loaded.header.explicit_targets is True
    assert np.array_equal(loaded.input_ids, input_ids)
    assert np.array_equal(loaded.target_ids, target_ids)

    # Bad magic fails validation.
    bad_magic = tmp_path / "bad_magic.zst"
    bad_raw = b"BADMAGIC" + b"\x00" * 64
    bad_magic.write_bytes(ls._zstd_compress_bytes(bad_raw))
    with pytest.raises(ValueError, match="magic"):
        ls.read_logit_shard(bad_magic)

    # Truncated payload fails validation.
    _, raw = ls.serialize_logit_shard(
        teacher="t",
        vocab_size=vocab_size,
        stride=1,
        input_ids=input_ids,
        target_ids=target_ids,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )
    trunc_p = tmp_path / "trunc.zst"
    trunc_p.write_bytes(ls._zstd_compress_bytes(raw[:-16]))
    with pytest.raises(ValueError, match="Corrupt logit shard"):
        ls.read_logit_shard(trunc_p)

    # Out-of-range token ID fails on write.
    bad_ids = topk_ids.copy()
    bad_ids[0, 0, 0] = vocab_size + 5
    with pytest.raises(ValueError, match="out of range"):
        ls.write_logit_shard(
            tmp_path / "oob.zst",
            teacher="t",
            vocab_size=vocab_size,
            stride=1,
            input_ids=input_ids,
            target_ids=target_ids,
            topk_ids=bad_ids,
            topk_logprobs=topk_lp,
        )


def test_async_writer_atomic_and_offline_dataset_resume(tmp_path: Path) -> None:
    vocab_size = 512
    completed: list[Path] = []
    with ls.AsyncLogitShardWriter(
        zstd_level=1,
        max_pending=2,
        on_shard_complete=lambda p, hdr, r, c: completed.append(p),
    ) as writer:
        for idx in range(3):
            toks, ids, lps = _make_zipf_shard_arrays(
                num_seqs=6, seq_len=16, vocab_size=vocab_size, top_k=4, stride=2, seed=10 + idx
            )
            writer.submit(
                tmp_path / f"shard_{idx:03d}.logits.zst",
                teacher="test-teacher",
                vocab_size=vocab_size,
                stride=2,
                tokens=toks,
                topk_ids=ids,
                topk_logprobs=lps,
            )

    assert len(completed) == 3
    # Stray .tmp files must be ignored by discover_logit_shards.
    (tmp_path / "shard_999.logits.zst.tmp").write_bytes(b"partial")
    found = ls.discover_logit_shards(tmp_path)
    assert len(found) == 3

    ds1 = ls.OfflineLogitShardDataset(
        tmp_path, batch_size=4, seq_len=16, seed=7, prefetch_batches=2, expected_vocab_size=vocab_size
    )
    try:
        b1 = ds1.next_batch()
        x1, y1, ids1, lp1, mask1 = b1
        assert x1.shape == (4, 16)
        assert y1.shape == (4, 16)
        assert ids1.shape == (4, 16, 4)
        assert lp1.shape == (4, 16, 4)
        assert mask1.shape == (4, 16)
        # stride=2: even positions True, odd positions False
        assert bool(mask1[:, 0::2].all())
        assert not bool(mask1[:, 1::2].any())

        state = ds1.state_dict()
        b2 = ds1.next_batch()
        b3 = ds1.next_batch()
    finally:
        ds1.close()

    ds2 = ls.OfflineLogitShardDataset(
        tmp_path, batch_size=4, seq_len=16, seed=7, prefetch_batches=2, expected_vocab_size=vocab_size
    )
    try:
        ds2.load_state_dict(state)
        b2_r = ds2.next_batch()
        b3_r = ds2.next_batch()
    finally:
        ds2.close()

    for t_ref, t_res in zip(b2, b2_r):
        assert torch.equal(t_ref, t_res)
    for t_ref, t_res in zip(b3, b3_r):
        assert torch.equal(t_ref, t_res)


@pytest.mark.parametrize("stride", [1, 2])
def test_chunked_lm_head_topk_exactness_and_stride_flop_halving(stride: int) -> None:
    torch.manual_seed(0)
    B, T, D, V, K = 3, 20, 32, 128, 8
    hidden = torch.randn(B, T, D)
    lm_head = nn.Linear(D, V, bias=False)

    tokens_projected = 0

    def counting_head(h_c: torch.Tensor) -> torch.Tensor:
        nonlocal tokens_projected
        tokens_projected += int(h_c.shape[0])
        return lm_head(h_c)

    ids_c, lp_c = etl.chunked_lm_head_topk(
        hidden, counting_head, top_k=K, stride=stride, chunk_size=7
    )

    expected_projected = B * (T if stride == 1 else (T + 1) // 2)
    assert tokens_projected == expected_projected

    # Dense reference
    dense_logits = lm_head(hidden).float()
    if stride == 2:
        dense_logits = dense_logits[:, 0::2, :]
    dense_logp = F.log_softmax(dense_logits, dim=-1)
    ref_vals, ref_idx = torch.topk(dense_logp, k=K, dim=-1)

    assert ids_c.dtype == torch.int32
    assert lp_c.dtype == torch.float16
    assert torch.equal(ids_c.long(), ref_idx)
    torch.testing.assert_close(lp_c.float(), ref_vals.to(torch.float16).float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("stride", [1, 2])
def test_vllm_forward_hook_collector_alignment_and_mrope(stride: int) -> None:
    torch.manual_seed(42)
    V, D, B, T, K = 128, 16, 4, 12, 8

    class _MockVLLMModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.lm_head = nn.Linear(D, V, bias=False)

        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
            pos_1d = positions[0] if positions.ndim == 2 else positions
            return self.emb(input_ids) + 0.01 * pos_1d.float().unsqueeze(-1)

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.lm_head(hidden_states)

    model = _MockVLLMModel().eval()
    collector = etl._VLLMHookCollector()
    collector.attach(model)

    batch_in = np.random.default_rng(7).integers(0, V, size=(B, T), dtype=np.int32)
    collector.begin_batch(batch_in, top_k=K, stride=stride, chunk_size=5)

    # Simulate vLLM executing the batch in 2 out-of-order prefill steps + tail padding.
    perm1 = [2, 0]
    in1 = torch.tensor(np.concatenate([batch_in[i] for i in perm1] + [np.zeros(4, dtype=np.int32)]), dtype=torch.long)
    pos1 = torch.tensor(list(range(T)) * 2 + [0, 0, 0, 0], dtype=torch.long)
    with torch.no_grad():
        model(input_ids=in1, positions=pos1)

    perm2 = [3, 1]
    in2 = torch.tensor(np.concatenate([batch_in[i] for i in perm2]), dtype=torch.long)
    # Test 2D MRoPE positions [3, N] as used by Qwen4MoeForConditionalGeneration.
    pos2_1d = torch.tensor(list(range(T)) * 2, dtype=torch.long)
    pos2 = pos2_1d.unsqueeze(0).expand(3, -1).contiguous()
    with torch.no_grad():
        model(input_ids=in2, positions=pos2)

    cap = collector.end_batch()
    collector.detach()
    assert cap.remaining == 0

    got_ids = np.stack(cap.captured_ids, axis=0)
    got_lp = np.stack(cap.captured_lp, axis=0)

    # Compare against direct per-sequence forward
    with torch.no_grad():
        pos_ref = torch.arange(T, dtype=torch.long)
        for b in range(B):
            h = model(torch.tensor(batch_in[b], dtype=torch.long), pos_ref)
            ref_ids, ref_lp = etl.chunked_lm_head_topk(
                h.unsqueeze(0), model.compute_logits, top_k=K, stride=stride, chunk_size=T
            )
            assert np.array_equal(got_ids[b], ref_ids[0].numpy())
            assert np.array_equal(got_lp[b], ref_lp[0].numpy())


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_chunked_topk_kd_loss_kl_mask_exact_forward_and_backward(temperature: float) -> None:
    torch.manual_seed(11)
    B, T, D, V, K = 2, 12, 16, 64, 8
    x1 = torch.randn(B, T, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    teacher_logits = torch.randn(B, T, V)
    t_vals, t_idx = torch.topk(F.log_softmax(teacher_logits, dim=-1), k=K, dim=-1)
    targets = torch.randint(0, V, (B, T))
    targets[0, 3] = -100
    kl_mask = torch.zeros(B, T, dtype=torch.bool)
    kl_mask[:, 0::2] = True  # stride=2

    tot, kl, ce = chunked_topk_kd_loss(
        x1, w1, t_idx, t_vals, targets=targets, temperature=temperature, alpha=0.7, chunk_size=5, kl_mask=kl_mask
    )
    tot.backward()

    # Dense autograd reference
    logits = F.linear(x2, w2).float()
    ce_ref = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
    s_logp = F.log_softmax(logits / temperature, dim=-1).gather(-1, t_idx)
    t_logp = F.log_softmax(t_vals / temperature, dim=-1)
    kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1) * (temperature ** 2)
    eff_kl = kl_mask & (targets != -100)
    kl_ref = (kl_tok * eff_kl.float()).sum() / eff_kl.float().sum().clamp(min=1.0)
    tot_ref = 0.7 * kl_ref + 0.3 * ce_ref
    tot_ref.backward()

    torch.testing.assert_close(kl, kl_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce, ce_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tot, tot_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)


def test_train_kd_offline_logits_parity_resume_and_stride2(tmp_path: Path) -> None:
    vocab_size = 256
    seq_len = 16
    top_k = 8
    batch_size = 2

    torch.manual_seed(1234)
    teacher = _TinyTeacher(vocab_size=vocab_size, d_model=32).eval()

    # Build a pretrain uint32 .bin shard with exact sequences.
    data_dir = tmp_path / "pretrain_shards"
    data_dir.mkdir()
    rng = np.random.default_rng(99)
    n_seqs = 12
    raw_tokens = rng.integers(0, vocab_size, size=(n_seqs * (seq_len + 1),), dtype=np.uint32)
    shard_bin = data_dir / "shard_0000.bin"
    raw_tokens.tofile(shard_bin)

    # Extract offline logit shards (stride=1) with HFChunkedExtractor + resume check.
    logits_dir_s1 = tmp_path / "logits_s1"
    extractor = etl.HFChunkedExtractor(teacher, teacher_dtype="fp32", device="cpu", lm_head_chunk_size=11)
    s1_stats = etl.extract_shards(
        extractor,
        [shard_bin],
        logits_dir_s1,
        teacher="tiny-teacher",
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=4,
        top_k=top_k,
        stride=1,
        resume=True,
        zstd_level=1,
        zstd_threads=1,
    )
    assert s1_stats["written_shards"] == 1
    assert s1_stats["total_tokens"] == n_seqs * seq_len

    # Second call with resume=True skips existing shard.
    s1_resume = etl.extract_shards(
        extractor,
        [shard_bin],
        logits_dir_s1,
        teacher="tiny-teacher",
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=4,
        top_k=top_k,
        stride=1,
        resume=True,
    )
    assert s1_resume["skipped_shards"] == 1
    assert s1_resume["written_shards"] == 0

    # Verify exact single-batch KL and CE parity between online teacher and offline shard.
    ds = ls.OfflineLogitShardDataset(
        logits_dir_s1, batch_size=batch_size, seq_len=seq_len, shuffle_shards=False, prefetch_batches=0
    )
    x_off, y_off, ids_off, lp_off, mask_off = ds.next_batch()
    ds.close()

    topk_idx_on, topk_logits_on = train_kd.extract_teacher_topk(
        teacher, x_off, top_k=top_k, chunk_size=11
    )

    torch.manual_seed(7)
    h_student = torch.randn(batch_size, seq_len, 16)
    w_student = torch.randn(vocab_size, 16)
    tot_on, kl_on, ce_on = chunked_topk_kd_loss(
        h_student, w_student, topk_idx_on, topk_logits_on, targets=y_off, temperature=2.0, alpha=0.7
    )
    tot_off, kl_off, ce_off = chunked_topk_kd_loss(
        h_student, w_student, ids_off, lp_off, targets=y_off, temperature=2.0, alpha=0.7, kl_mask=mask_off
    )
    assert abs(float(kl_on) - float(kl_off)) < 1e-3
    assert abs(float(ce_on) - float(ce_off)) < 1e-5
    assert abs(float(tot_on) - float(tot_off)) < 1e-3

    # End-to-end train_kd --teacher-logits-dir (0 teacher loaded, Muon, cosine LR, loops=2..4, resume).
    student_overrides = {
        "vocab_size": vocab_size,
        "dim": 32,
        "d_emb": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 64,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "engram_2gram_primes": (31, 37, 41, 43),
        "engram_3gram_primes": (53, 59, 61, 67),
        "engram_d_head": 4,
        "engram_core_layer_idx": 0,
    }
    out_dir = tmp_path / "kd_offline_run"
    args1 = train_kd.parse_args(
        [
            "--teacher-logits-dir",
            str(logits_dir_s1),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--seq-len",
            str(seq_len),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            "2",
            "--max-steps",
            "2",
            "--top-k",
            str(top_k),
            "--temperature",
            "2.0",
            "--alpha",
            "0.7",
            "--min-loops",
            "2",
            "--max-loops",
            "4",
            "--optimizer",
            "muon",
            "--lr-schedule",
            "cosine",
            "--log-every",
            "1",
            "--save-every",
            "2",
            "--eval-every",
            "0",
            "--prefetch-batches",
            "2",
            "--seed",
            "42",
        ]
    )
    res1 = train_kd.train_kd(args1, teacher_model=None, student_overrides=student_overrides)
    assert res1["steps"] == 2
    assert len(res1["loss_history"]) == 2
    assert all(np.isfinite(v) for v in res1["loss_history"])

    ckpt = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["teacher_backend"] == "offline_logits"
    assert ckpt["teacher_stride"] == 1
    assert "data_state" in ckpt

    # Resume from step 2 -> step 4 cleanly.
    args2 = train_kd.parse_args(
        [
            "--teacher-logits-dir",
            str(logits_dir_s1),
            "--out-dir",
            str(out_dir),
            "--resume",
            "auto",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--seq-len",
            str(seq_len),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            "2",
            "--max-steps",
            "4",
            "--top-k",
            str(top_k),
            "--temperature",
            "2.0",
            "--alpha",
            "0.7",
            "--min-loops",
            "2",
            "--max-loops",
            "4",
            "--optimizer",
            "muon",
            "--lr-schedule",
            "cosine",
            "--log-every",
            "1",
            "--save-every",
            "2",
            "--eval-every",
            "0",
            "--prefetch-batches",
            "2",
            "--seed",
            "42",
        ]
    )
    res2 = train_kd.train_kd(args2, teacher_model=None, student_overrides=student_overrides)
    assert res2["steps"] == 4
    assert len(res2["loss_history"]) == 2
    assert all(np.isfinite(v) for v in res2["loss_history"])

    # Stride=2 offline extraction + offline KD end-to-end.
    logits_dir_s2 = tmp_path / "logits_s2"
    etl.extract_shards(
        extractor,
        [shard_bin],
        logits_dir_s2,
        teacher="tiny-teacher",
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=4,
        top_k=top_k,
        stride=2,
        resume=False,
    )
    out_dir_s2 = tmp_path / "kd_offline_s2"
    args_s2 = train_kd.parse_args(
        [
            "--teacher-logits-dir",
            str(logits_dir_s2),
            "--out-dir",
            str(out_dir_s2),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--seq-len",
            str(seq_len),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--top-k",
            str(top_k),
            "--log-every",
            "1",
            "--eval-every",
            "0",
        ]
    )
    res_s2 = train_kd.train_kd(args_s2, teacher_model=None, student_overrides=student_overrides)
    assert res_s2["steps"] == 2
    assert all(np.isfinite(v) for v in res_s2["loss_history"])
    ckpt_s2 = torch.load(out_dir_s2 / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt_s2["teacher_stride"] == 2

    # Benchmark harness smoke test on CPU with HFChunkedExtractor.
    bres = bench_extract.benchmark_single_config(
        extractor,
        model_name="tiny-teacher",
        backend="hf",
        seq_len=seq_len,
        stride=2,
        batch_size=2,
        top_k=top_k,
        vocab_size=vocab_size,
        duration_s=0.05,
        warmup_batches=1,
    )
    assert bres.tok_s > 0
    assert bres.gb_per_1b_tok > 0
    assert bres.eta_1b_min > 0
    bench_extract.print_results_table([bres])


def test_train_kd_online_vs_offline_end_to_end_step_parity(tmp_path: Path) -> None:
    """Verify full train_kd step parity (KL & CE within 1e-3) between online teacher and --teacher-logits-dir."""
    vocab_size = 256
    seq_len = 16
    top_k = 8
    batch_size = 2

    torch.manual_seed(2026)
    teacher = _TinyTeacher(vocab_size=vocab_size, d_model=32).eval()

    # Build a single deterministic sequence repeated so BinShardStream and OfflineLogitShardDataset
    # produce identical (x, y) regardless of shard sampling order.
    rng = np.random.default_rng(77)
    base_seq = rng.integers(0, vocab_size, size=(seq_len + 1,), dtype=np.uint32)
    # Repeat identically so any contiguous slice of length seq_len+1 matches when aligned.
    # For exact 1:1 batch alignment, we use a single repeated constant-token-period pattern of period 1?
    # Better: use 1 shard with 16 identical (seq_len+1) sequences, and compare step 1 on identical x,y
    # by constructing a periodic stream of length seq_len+1 and starting at offset 0 via BinShardStream.
    # Even simpler and 100% realistic: extract offline logits directly from the exact batches
    # produced by BinShardStream(seed=42)!
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    raw_tokens = rng.integers(0, vocab_size, size=(512,), dtype=np.uint32)
    (data_dir / "shard_0000.bin").write_bytes(raw_tokens.tobytes())

    from data import BinShardStream

    probe = BinShardStream(
        data_path=data_dir, seq_len=seq_len, batch_size=batch_size, seed=42, val_batches=0, prefetch_batches=0
    )
    batches_x, batches_y = [], []
    for _ in range(4):
        bx, by = probe.next_batch()
        batches_x.append(bx.numpy().astype(np.int32))
        batches_y.append(by.numpy().astype(np.int32))
    probe.close()

    all_x = np.concatenate(batches_x, axis=0)
    all_y = np.concatenate(batches_y, axis=0)
    extractor = etl.HFChunkedExtractor(teacher, teacher_dtype="fp32", device="cpu", lm_head_chunk_size=16)
    all_ids, all_lp = extractor.extract_batch(all_x, top_k=top_k, stride=1)

    logits_dir = tmp_path / "offline_logits"
    ls.write_logit_shard(
        logits_dir / "shard_0000.logits.zst",
        teacher="tiny-teacher",
        vocab_size=vocab_size,
        stride=1,
        input_ids=all_x,
        target_ids=all_y,
        topk_ids=all_ids,
        topk_logprobs=all_lp,
    )

    student_overrides = {
        "vocab_size": vocab_size,
        "dim": 32,
        "d_emb": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 64,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "engram_2gram_primes": (31, 37, 41, 43),
        "engram_3gram_primes": (53, 59, 61, 67),
        "engram_d_head": 4,
        "engram_core_layer_idx": 0,
    }

    common_flags = [
        "--device", "cpu",
        "--dtype", "fp32",
        "--no-compile",
        "--no-fused-ops",
        "--seq-len", str(seq_len),
        "--batch-size", str(batch_size),
        "--grad-accum", "2",
        "--max-steps", "2",
        "--top-k", str(top_k),
        "--temperature", "1.0",
        "--alpha", "0.7",
        "--min-loops", "2",
        "--max-loops", "2",
        "--optimizer", "muon",
        "--lr-schedule", "cosine",
        "--log-every", "1",
        "--eval-every", "0",
        "--val-batches", "0",
        "--prefetch-batches", "0",
        "--seed", "42",
    ]

    online_dir = tmp_path / "run_online"
    offline_dir = tmp_path / "run_offline"

    train_kd.train_kd(
        train_kd.parse_args(common_flags + ["--data-path", str(data_dir), "--out-dir", str(online_dir)]),
        teacher_model=teacher,
        student_overrides=student_overrides,
        tokenizer=object(),
    )
    train_kd.train_kd(
        train_kd.parse_args(common_flags + ["--teacher-logits-dir", str(logits_dir), "--out-dir", str(offline_dir)]),
        teacher_model=None,
        student_overrides=student_overrides,
        tokenizer=object(),
    )

    on_recs = [json.loads(line) for line in (online_dir / "metrics_kd.jsonl").read_text().splitlines()]
    off_recs = [json.loads(line) for line in (offline_dir / "metrics_kd.jsonl").read_text().splitlines()]
    assert len(on_recs) == 2 and len(off_recs) == 2
    for r_on, r_off in zip(on_recs, off_recs):
        assert abs(r_on["kl_loss"] - r_off["kl_loss"]) < 1e-3, (r_on, r_off)
        assert abs(r_on["ce_loss"] - r_off["ce_loss"]) < 1e-3, (r_on, r_off)
        assert abs(r_on["kd_loss"] - r_off["kd_loss"]) < 1e-3, (r_on, r_off)


def test_nvfp4_vllm_config_builder_env_and_chunk_autotune(monkeypatch: pytest.MonkeyPatch) -> None:
    assert etl.DEFAULT_NVFP4_MODEL == "nvidia/Qwen4-35B-A3B-NVFP4"
    assert etl.is_nvfp4_model("nvidia/Qwen4-35B-A3B-NVFP4") is True
    assert etl.is_nvfp4_model("Qwen/Qwen4-35B-A3B-FP8") is False
    assert etl.is_nvfp4_model("custom/model", quantization="modelopt_fp4") is True
    assert etl.infer_quantization_label("nvidia/Qwen4-35B-A3B-NVFP4") == "NVFP4"
    assert etl.infer_quantization_label("Qwen/Qwen4-35B-A3B-FP8") == "FP8"

    # Auto-tuned lm_head chunk size for 248k vocab on 96 GiB G4 vs smaller GPUs
    assert etl.auto_lm_head_chunk_size(248320, dtype=torch.bfloat16, free_vram_bytes=70 * 1024**3) == 4096
    assert etl.auto_lm_head_chunk_size(248320, dtype=torch.bfloat16, free_vram_bytes=24 * 1024**3) == 2048
    assert etl.auto_lm_head_chunk_size(248320, dtype=torch.float32, free_vram_bytes=24 * 1024**3) == 1024

    # NVFP4 prefill-only config: minimal max_model_len, fp8 KV cache, language_model_only, no prefix cache
    kw_nvfp4 = etl.build_vllm_engine_kwargs(
        "nvidia/Qwen4-35B-A3B-NVFP4",
        tokenizer=etl.DEFAULT_TOKENIZER_WORKAROUND,
        seq_len=2048,
        max_num_batched_tokens=131072,
    )
    assert kw_nvfp4["max_model_len"] == 2064
    assert kw_nvfp4["max_num_seqs"] == 64
    assert kw_nvfp4["enable_prefix_caching"] is False
    assert kw_nvfp4["enable_chunked_prefill"] is False
    assert kw_nvfp4["kv_cache_dtype"] == "fp8"
    assert kw_nvfp4["language_model_only"] is True
    assert kw_nvfp4["disable_log_stats"] is True
    assert kw_nvfp4["tokenizer"] == etl.DEFAULT_TOKENIZER_WORKAROUND

    # Guard sm_120 against crashing nvfp4 KV cache
    kw_guard = etl.build_vllm_engine_kwargs("nvidia/Qwen4-35B-A3B-NVFP4", kv_cache_dtype="nvfp4")
    assert kw_guard["kv_cache_dtype"] == "fp8"

    # FP8 fallback preserves auto KV cache when not explicitly overridden
    kw_fp8 = etl.build_vllm_engine_kwargs("Qwen/Qwen4-35B-A3B-FP8", seq_len=1024, max_num_batched_tokens=131072)
    assert kw_fp8["max_model_len"] == 1040
    assert kw_fp8["max_num_seqs"] == 128
    assert "kv_cache_dtype" not in kw_fp8

    # filter_supported_vllm_kwargs drops unsupported optional kwargs on older vLLM builds
    def _legacy_engine_args(model, max_model_len=0, max_num_batched_tokens=0, max_num_seqs=0,
                            gpu_memory_utilization=0.9, enable_prefix_caching=False,
                            enforce_eager=False, dtype="auto", tensor_parallel_size=1,
                            trust_remote_code=True, tokenizer=None):
        pass

    filtered = etl.filter_supported_vllm_kwargs(kw_nvfp4, _legacy_engine_args)
    assert "language_model_only" not in filtered
    assert "disable_log_stats" not in filtered
    assert "kv_cache_dtype" not in filtered
    assert filtered["model"] == "nvidia/Qwen4-35B-A3B-NVFP4"

    # Blackwell env helper: marlin fallback sets safe flags without clobbering on auto
    for var in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_FLASHINFER_MOE_FP4", "VLLM_MOE_FORCE_MARLIN", "VLLM_NVFP4_GEMM_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    applied = etl.configure_blackwell_nvfp4_env(in_process=True, nvfp4_moe_backend="marlin", is_nvfp4=True)
    assert applied["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert applied["VLLM_USE_FLASHINFER_MOE_FP4"] == "0"
    assert applied["VLLM_MOE_FORCE_MARLIN"] == "1"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("logz_temp", [1.0, 2.0])
def test_chunked_lm_head_single_pass_lse_gold_and_logz_parity(
    dtype: torch.dtype, stride: int, logz_temp: float
) -> None:
    torch.manual_seed(2027)
    B, T, D, V, K = 3, 14, 24, 192, 8
    h = torch.randn(B, T, D, dtype=dtype)
    w = torch.randn(V, D, dtype=dtype)

    def lm_head(x: torch.Tensor) -> torch.Tensor:
        return x @ w.t()

    # Reference in pure fp32
    full_logits = lm_head(h.reshape(-1, D)).float().view(B, T, V)
    sel_logits = full_logits[:, 0::stride, :]
    lse_t1_ref = torch.logsumexp(sel_logits, dim=-1, keepdim=True)
    lse_t_ref = torch.logsumexp(sel_logits / logz_temp, dim=-1)

    # Mix targets: even positions outside top-K (argmin), odd positions inside top-K (argmax)
    targets = torch.where(
        (torch.arange(T).unsqueeze(0) % 2) == 0,
        full_logits.argmin(dim=-1),
        full_logits.argmax(dim=-1),
    )

    # Test single-pass row_max _fused_lse_fp32 across small vocab_chunk=37
    flat_logits = sel_logits.reshape(-1, V).to(dtype)
    rmax = flat_logits.max(dim=-1, keepdim=True).values
    lse_fast = etl._fused_lse_fp32(flat_logits, vocab_chunk=37, row_max=rmax, inv_temperature=1.0 / logz_temp)
    torch.testing.assert_close(lse_fast.squeeze(-1), lse_t_ref.reshape(-1), atol=2e-2 if dtype == torch.bfloat16 else 1e-5, rtol=1e-2)

    ids, lp, logz = etl.chunked_lm_head_topk(
        h,
        lm_head,
        top_k=K,
        stride=stride,
        chunk_size=5,
        targets=targets,
        force_include_gold=True,
        return_logz=True,
        logz_temperature=logz_temp,
    )
    lsteps = ls.logit_positions_per_seq(T, stride)
    assert ids.shape == (B, lsteps, K)
    assert lp.shape == (B, lsteps, K)
    assert logz.shape == (B, lsteps)

    sel_targets = targets[:, 0::stride]
    for b in range(B):
        for s in range(lsteps):
            g = int(sel_targets[b, s].item())
            row_ids = ids[b, s].tolist()
            assert g in row_ids
            slot = row_ids.index(g)
            expected_lp = float((sel_logits[b, s, g] - lse_t1_ref[b, s, 0]).to(torch.float16).item())
            assert abs(float(lp[b, s, slot].item()) - expected_lp) <= (5e-2 if dtype == torch.bfloat16 else 1e-2)

    expected_rel_logz = (
        torch.zeros_like(lse_t_ref)
        if abs(logz_temp - 1.0) < 1e-6
        else (lse_t_ref - lse_t1_ref.squeeze(-1) / logz_temp)
    )
    torch.testing.assert_close(
        logz.float(),
        expected_rel_logz.to(torch.float16).float(),
        atol=5e-2 if dtype == torch.bfloat16 else 2e-2,
        rtol=1e-2,
    )


def test_double_buffered_async_d2h_duplicate_seqs_prefetch_and_manifest(tmp_path: Path) -> None:
    import hashlib

    torch.manual_seed(99)
    V, D, T, K = 128, 16, 12, 8

    class _MockVLLMModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.lm_head = nn.Linear(D, V, bias=False)

        def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
            return self.emb(input_ids) + 0.01 * positions.float().unsqueeze(-1)

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.lm_head(hidden_states)

    model = _MockVLLMModel().eval()
    collector = etl._VLLMHookCollector()
    collector.attach(model)

    # Test duplicate sequences in the same batch + double-buffered async slots across 3 batches
    rng = np.random.default_rng(12)
    b0 = rng.integers(0, V, size=(4, T), dtype=np.int32)
    b0[2] = b0[0]  # intentional duplicate sequence
    b1 = rng.integers(0, V, size=(4, T), dtype=np.int32)
    b2 = rng.integers(0, V, size=(3, T), dtype=np.int32)

    prev_pending = None
    prev_expected = None
    for batch in (b0, b1, b2):
        B_cur = batch.shape[0]
        collector.begin_batch(batch, top_k=K, stride=1, chunk_size=7, store_logz=True)
        in_flat = torch.tensor(batch.reshape(-1), dtype=torch.long)
        pos_flat = torch.tensor(list(range(T)) * B_cur, dtype=torch.long)
        with torch.no_grad():
            model(input_ids=in_flat, positions=pos_flat)
        _, pending = collector.end_batch_async()
        assert pending is not None
        if prev_pending is not None:
            got_ids, got_lp, got_lz, got_mask = prev_pending.wait()
            assert bool(got_mask.all())
            assert np.array_equal(got_ids, prev_expected[0])
            assert np.array_equal(got_lp, prev_expected[1])
            assert got_lz is not None and np.array_equal(got_lz, prev_expected[2])

        # Compute direct reference for current batch
        with torch.no_grad():
            h_ref = model(in_flat, pos_flat).view(B_cur, T, D)
            r_ids, r_lp, r_lz = etl.chunked_lm_head_topk(
                h_ref, model.compute_logits, top_k=K, stride=1, chunk_size=T, return_logz=True
            )
        prev_pending = pending
        prev_expected = (r_ids.numpy(), r_lp.numpy(), r_lz.numpy())

    assert prev_pending is not None and prev_expected is not None
    got_ids, got_lp, got_lz, got_mask = prev_pending.wait()
    assert bool(got_mask.all())
    assert np.array_equal(got_ids, prev_expected[0])
    assert np.array_equal(got_lp, prev_expected[1])
    assert got_lz is not None and np.array_equal(got_lz, prev_expected[2])
    collector.detach()

    # End-to-end extract_shards with compressed .bin.zst inputs, background prefetcher,
    # async D2H extractor, v2 gold+logz, manifest.json sha256, upload hook, and resume preservation.
    in_dir = tmp_path / "in_zst"
    in_dir.mkdir()
    in_shards: list[Path] = []
    for s_idx in range(3):
        raw_toks = rng.integers(0, V, size=(6 * (T + 1),), dtype=np.uint32)
        p_zst = in_dir / f"shard_{s_idx:03d}.bin.zst"
        p_zst.write_bytes(ls._zstd_compress_bytes(raw_toks.tobytes(), level=1, threads=1))
        in_shards.append(p_zst)

    class _AsyncMockExtractor:
        quantization = "modelopt_fp4"

        def __init__(self) -> None:
            self.calls = 0

        def extract_batch(self, input_ids, *, top_k=8, stride=1, target_ids=None, force_include_gold=False, return_logz=False, logz_temperature=1.0):
            return self.extract_batch_async(
                input_ids, top_k=top_k, stride=stride, target_ids=target_ids,
                force_include_gold=force_include_gold, return_logz=return_logz, logz_temperature=logz_temperature,
            )()

        def extract_batch_async(self, input_ids, *, top_k=8, stride=1, target_ids=None, force_include_gold=False, return_logz=False, logz_temperature=1.0):
            self.calls += 1
            B_cur, seq_len = input_ids.shape
            with torch.no_grad():
                x = torch.as_tensor(input_ids, dtype=torch.long)
                pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(B_cur, -1)
                h = model(x.reshape(-1), pos.reshape(-1)).view(B_cur, seq_len, D)
                tgt = torch.as_tensor(target_ids, dtype=torch.long) if target_ids is not None else None
                res = etl.chunked_lm_head_topk(
                    h, model.compute_logits, top_k=top_k, stride=stride, chunk_size=7,
                    targets=tgt, force_include_gold=force_include_gold,
                    return_logz=return_logz, logz_temperature=logz_temperature,
                )

            def _wait():
                if return_logz:
                    a, b, c = res
                    return a.numpy(), b.numpy(), c.numpy()
                a, b = res
                return a.numpy(), b.numpy()

            return _wait

    out_dir = tmp_path / "out_logits"
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    ex = _AsyncMockExtractor()
    # P2-stale: logz_temperature must be != 1.0 for logZ to be stored -- at T=1.0
    # the relative-logZ trick makes logZ identically zero and extract_shards
    # intentionally skips storage (extract_teacher_logits.py:3077-3086).
    summary = etl.extract_shards(
        ex,
        in_shards,
        out_dir,
        teacher="nvidia/Qwen4-35B-A3B-NVFP4",
        vocab_size=V,
        seq_len=T,
        batch_size=2,
        top_k=K,
        stride=1,
        resume=True,
        zstd_level=1,
        zstd_threads=4,
        max_pending=4,
        prefetch_shards=2,
        force_include_gold=True,
        store_logz=True,
        logz_temperature=2.0,
        upload_cmd=f"cp {{path}} {backup_dir}/",
    )
    assert summary["written_shards"] == 3
    assert summary["total_tokens"] == 3 * 6 * T
    assert ex.calls == 9  # 3 shards x (6 seqs / bs=2)

    # All local shards preserved permanently (never deleted) AND copied to backup_dir
    for s_idx in range(3):
        fname = f"shard_{s_idx:03d}.logits.zst"
        assert (out_dir / fname).exists()
        assert (backup_dir / fname).exists()
        loaded = ls.read_logit_shard(out_dir / fname, validate_values=True)
        assert loaded.header.version == 2
        assert loaded.header.gold_included is True
        assert loaded.header.has_logz is True
        assert loaded.topk_logz is not None

    # manifest.json exists locally + in backup_dir with exact sha256 per shard
    manifest_p = out_dir / "manifest.json"
    assert manifest_p.exists()
    assert (backup_dir / "manifest.json").exists()
    assert not list(out_dir.glob("*.tmp*"))
    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert mdata["teacher"] == "nvidia/Qwen4-35B-A3B-NVFP4"
    assert mdata["quantization"] == "NVFP4"
    assert mdata["stride"] == 1
    assert mdata["top_k"] == K
    assert mdata["shard_format_version"] == 2
    assert mdata["num_shards"] == 3
    assert mdata["total_tokens"] == 3 * 6 * T
    for entry in mdata["shards"]:
        sp = out_dir / entry["filename"]
        expected_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
        assert entry["sha256"] == expected_sha
        assert entry["num_tokens"] == 6 * T

    # Resume skips all 3 shards with 0 extractor calls and preserves manifest.json
    ex2 = _AsyncMockExtractor()
    summary2 = etl.extract_shards(
        ex2,
        in_shards,
        out_dir,
        teacher="nvidia/Qwen4-35B-A3B-NVFP4",
        vocab_size=V,
        seq_len=T,
        batch_size=2,
        top_k=K,
        stride=1,
        resume=True,
        prefetch_shards=2,
        force_include_gold=True,
        store_logz=True,
        logz_temperature=2.0,
    )
    assert summary2["skipped_shards"] == 3
    assert summary2["written_shards"] == 0
    assert ex2.calls == 0

    # Roundtrip into OfflineLogitShardDataset
    ds = ls.OfflineLogitShardDataset(out_dir, batch_size=3, seq_len=T, shuffle_shards=False, prefetch_batches=2)
    try:
        x, y, ids, lp, mask = ds.next_batch()
        assert x.shape == (3, T) and ids.shape == (3, T, K) and bool(mask.all())
    finally:
        ds.close()


def test_bench_extract_and_runner_nvfp4_defaults() -> None:
    import subprocess

    b_args = bench_extract.parse_args([])
    assert b_args.models == "nvidia/Qwen4-35B-A3B-NVFP4,Qwen/Qwen4-35B-A3B-FP8"
    assert b_args.strides == "1"
    assert b_args.seq_lens == "2048"
    assert b_args.zstd_level == 1
    assert b_args.zstd_threads == 4
    assert b_args.language_model_only is True

    script = Path(__file__).resolve().parent.parent / "run_extract_g4.sh"
    res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    for flag in ("--bench", "--nvfp4", "--fp8", "--200m", "--max-tokens", "--upload-cmd"):
        assert flag in res.stdout
    # Ensure run_extract_g4.sh never passes --delete-after-upload
    script_text = script.read_text(encoding="utf-8")
    assert "EXTRA_ARGS+=(--delete-after-upload)" not in script_text


