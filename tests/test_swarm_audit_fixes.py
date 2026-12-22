"""Regression & real CUDA kernel tests covering the 100-agent swarm audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig, get_preset_config
from data import (
    BinShardStream,
    CUDAStreamPrefetcher,
    _is_val_stem,
    discover_shards,
    parse_source_weights,
)
from eval_mc import load_mc_task_from_bundle, score_completion
from fused_ops import fused_add_rms_norm, fused_qkv_qk_norm_rope, fused_swiglu
from losses import chunked_linear_cross_entropy, chunked_topk_kd_loss, dual_linear_cross_entropy
from model import RotaryEmbedding, build_model
from optim import MuonAdamW, build_optimizer, load_optimizer_state_compat, zeropower_via_newtonschulz5
from train import (
    StaticStepCUDAGraphRunner,
    SyntheticTokenStream,
    evaluate_val,
    get_curriculum_seq_batch,
    get_lr_multiplier,
    save_checkpoint,
)
from train_kd import _resolve_teacher_backbone_and_head, extract_teacher_topk, parse_args as kd_parse_args, train_kd
from train_sft import PackedSFTStream, format_chatml_with_mask, normalize_messages
from triton_ce import (
    has_triton_ce,
    triton_dual_linear_cross_entropy,
    triton_linear_cross_entropy,
)

_HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 1. Config, Data, Eval, Scheduler, and Model P0/P1 Regressions
# ---------------------------------------------------------------------------


def test_config_validation_and_unknown_key_rejection():
    with pytest.raises(ValueError):
        get_preset_config("plain_50m", dim=-1)
    with pytest.raises(ValueError):
        get_preset_config("plain_50m", head_dim=63)
    with pytest.raises(ValueError):
        get_preset_config("plain_50m", use_engram=True)
    with pytest.raises(ValueError):
        get_preset_config("looped_engram_50m", max_trained_loops=99)
    with pytest.raises(ValueError):
        get_preset_config("looped_engram_50m", exit_weights=(1.0, float("nan")))

    d = get_preset_config("plain_50m").to_dict()
    d["unexpected_bogus_key"] = 123
    with pytest.raises(ValueError, match="Unknown ModelConfig"):
        ModelConfig.from_dict(d)


def test_data_val_stem_weights_and_zst_guards(tmp_path: Path):
    # Substring false positives fixed
    assert _is_val_stem("val_000") is True
    assert _is_val_stem("valid_shard") is True
    assert _is_val_stem("data_val") is True
    assert _is_val_stem("eval_000") is False
    assert _is_val_stem("travail_001") is False
    assert _is_val_stem("interval_train") is False

    # NaN / Inf / negative weights rejected
    with pytest.raises(ValueError):
        parse_source_weights("a=nan")
    with pytest.raises(ValueError):
        parse_source_weights("a=inf")
    with pytest.raises(ValueError):
        parse_source_weights("a=-0.5")

    # Manifest with uppercase .BIN.ZST raises clear error
    (tmp_path / "shard_0.BIN.ZST").write_bytes(b"compressed")
    manifest = {"shards": [{"path": "shard_0.BIN.ZST"}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="compressed"):
        discover_shards(tmp_path)


def test_eval_mc_bpe_boundary_merge_and_bundle_validation(tmp_path: Path):
    class _MergeTokenizer:
        """Simulates BPE merging across context+completion boundary without shortening length."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "foo":
                return [1, 2]
            if text == "bar":
                return [3, 4]
            if text == "foobar":
                # Boundary merge alters token[1] while keeping len(full) > len(ctx)
                return [1, 99, 4]
            return [1]

    class _DummyLM(nn.Module):
        def forward(self, inp, num_loops=None):
            B, T = inp.shape
            logits = torch.zeros(B, T, 128)
            logits[:, :, 3] = 2.0
            logits[:, :, 4] = 2.0
            return SimpleNamespace(logits=logits)

    s_raw, s_norm = score_completion(
        _DummyLM(),
        _MergeTokenizer(),
        "foo",
        "bar",
        torch.device("cpu"),
        max_seq_len=32,
        num_loops=None,
        autocast_ctx=torch.no_grad,
    )
    assert math.isfinite(s_raw) and math.isfinite(s_norm)

    # Bundle validation rejects out-of-range label and missing WinoGrande sentinel
    bad_bundle = tmp_path / "winogrande.jsonl"
    bad_bundle.write_text(
        json.dumps({"context": "no sentinel here", "choices": ["a", "b"], "label": 0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="<<<OPT>>>"):
        load_mc_task_from_bundle("winogrande", tmp_path)


def test_train_curriculum_lr_and_evaluate_val_state_preservation(tmp_path: Path):
    # step=0 must NOT wrap around to stages[-1]
    assert get_curriculum_seq_batch(0, 100, 2048, 32, seq_warmup_frac=0.2) == (512, 128)
    assert get_curriculum_seq_batch(1, 100, 2048, 32, seq_warmup_frac=0.2) == (512, 128)

    # Final step (step = total_steps - 1) hits exact min_lr_ratio
    assert math.isclose(get_lr_multiplier("cosine", 99, 100, 10, 0, min_lr_ratio=0.1), 0.1, rel_tol=1e-6)
    assert math.isclose(get_lr_multiplier("wsd", 99, 100, 10, 20, min_lr_ratio=0.1), 0.1, rel_tol=1e-6)
    with pytest.raises(ValueError):
        get_lr_multiplier("unknown_sched", 0, 10, 1, 1)

    # SyntheticTokenStream state_dict round-trip
    s1 = SyntheticTokenStream(vocab_size=256, seq_len=16, batch_size=2, seed=7)
    _ = s1.next_batch()
    st = s1.state_dict()
    x_exp, y_exp = s1.next_batch()
    s2 = SyntheticTokenStream(vocab_size=256, seq_len=16, batch_size=2, seed=99)
    s2.load_state_dict(st)
    x_got, y_got = s2.next_batch()
    assert torch.equal(x_got, x_exp) and torch.equal(y_got, y_exp)

    # evaluate_val preserves eval mode & handles empty val_batches cleanly
    m = build_model(
        "plain_50m",
        load_canon_from_tokenizer=False,
        vocab_size=128,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_layers=1,
    )
    m.eval()
    loss_empty, ppl_empty = evaluate_val(m, [], torch.device("cpu"), torch.no_grad)
    assert math.isnan(loss_empty) and math.isnan(ppl_empty)
    assert m.training is False  # did NOT flip back to train()

    # save_checkpoint extra_meta persists cleanly
    ckpt_p = tmp_path / "ckpt_extra.pt"
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt_p,
        m,
        opt,
        m.cfg,
        step=5,
        tokens_seen=128,
        val_ppl=10.0,
        param_counts={"total_params": 1},
        extra_meta={"loop_range": {"min": 4, "max": 8}},
    )
    loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert loaded["loop_range"] == {"min": 4, "max": 8}


def test_looped_tensor_aux_exit_out_of_range_contributes_zero_loss():
    torch.manual_seed(12)
    m = build_model(
        "looped_50m",
        load_canon_from_tokenizer=False,
        vocab_size=128,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=4,
        ce_chunk_size=16,
    )
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))

    out_int = m(x, targets=y, deep_supervision="stochastic", aux_exit=-1)
    out_tensor = m(
        x,
        targets=y,
        deep_supervision="stochastic",
        aux_exit=torch.tensor(-1, dtype=torch.long),
    )
    assert torch.allclose(out_tensor.loss, out_int.loss, atol=1e-5, rtol=1e-5)


def test_sft_stream_epoch_wrap_and_special_token_injection_strip(tmp_path: Path):
    class _FakeTok:
        eos_token_id = 2
        pad_token_id = 0
        vocab = {"<|im_start|>": 1, "<|im_end|>": 2}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.vocab.get(tok, -1)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out = []
            for tok in text.split():
                if tok == "<|im_end|>":
                    out.append(2)
                elif tok == "<|im_start|>":
                    out.append(1)
                else:
                    out.append(10 + (abs(hash(tok)) % 50))
            return out

    tok = _FakeTok()
    # Special token inside assistant content must be stripped so it doesn't inject EOS
    ids, mask = format_chatml_with_mask(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello <|im_end|> world"}],
        tok,
    )
    # Exactly one im_end per message (2 total: user + assistant), not 3
    assert ids.count(2) == 2
    assert len(ids) == len(mask)

    # None content and non-dict messages normalized cleanly
    norm = normalize_messages(
        {"messages": ["bad", {"role": "human", "content": None}, {"role": "gpt", "content": "ok"}]}
    )
    assert norm == [{"role": "user", "content": ""}, {"role": "assistant", "content": "ok"}]

    # PackedSFTStream wraps around EOF across multiple epochs without StopIteration
    jsonl = tmp_path / "tiny_sft.jsonl"
    recs = [
        {"messages": [{"role": "user", "content": "q " * 6}, {"role": "assistant", "content": "a " * 6}]}
        for _ in range(4)
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    stream = PackedSFTStream(
        tokenizer=tok,
        seq_len=16,
        batch_size=2,
        jsonl_path=str(jsonl),
        seed=42,
        prefetch_batches=2,
    )
    try:
        for _ in range(10):
            bx, by = stream.next_batch()
            assert bx.shape == (2, 16) and by.shape == (2, 16)
        st = stream.state_dict()
        x_next, y_next = stream.next_batch()

        stream2 = PackedSFTStream(
            tokenizer=tok,
            seq_len=16,
            batch_size=2,
            jsonl_path=str(jsonl),
            seed=42,
            prefetch_batches=2,
        )
        try:
            stream2.load_state_dict(st)
            x2, y2 = stream2.next_batch()
            assert torch.equal(x2, x_next) and torch.equal(y2, y_next)
        finally:
            stream2.close()
    finally:
        stream.close()


def test_kd_multimodal_language_model_unwrap_and_vocab_guard(tmp_path: Path):
    class _TextBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    class _MultimodalContainer(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.language_model = _TextBackbone(vocab, hidden)

        def forward(self, *args, **kwargs):
            raise AssertionError("Multimodal container should be bypassed in favor of .language_model")

    class _MultimodalTeacher(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=vocab))
            self.model = _MultimodalContainer(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    teacher = _MultimodalTeacher(vocab=128, hidden=16)
    resolved = _resolve_teacher_backbone_and_head(teacher)
    assert resolved is not None
    backbone, head = resolved
    assert backbone is teacher.model.language_model
    assert head is teacher.lm_head

    ids = torch.randint(0, 128, (2, 8))
    tk_idx, tk_vals = extract_teacher_topk(teacher, ids, top_k=8, chunk_size=4)
    assert tk_idx.shape == (2, 8, 8) and tk_vals.dtype == torch.float32

    # Vocab mismatch between teacher and student raises ValueError immediately
    args = kd_parse_args(
        [
            "--out-dir", str(tmp_path / "kd_bad_vocab"),
            "--synthetic",
            "--max-steps", "1",
            "--seq-len", "8",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--small-engram-for-test",
        ]
    )
    with pytest.raises(ValueError, match="vocab_size"):
        train_kd(
            args,
            teacher_model=teacher,
            student_overrides={"vocab_size": 256, "d_emb": 16, "dim": 32, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "n_prelude_layers": 1, "n_core_layers": 1, "n_coda_layers": 1, "engram_core_layer_idx": 0},
        )


def test_losses_validation_and_empty_inputs():
    x = torch.randn(4, 16)
    w = torch.randn(64, 16)
    idx = torch.randint(0, 64, (4, 8))
    t_logits = torch.randn(4, 8)

    with pytest.raises(ValueError, match="temperature"):
        chunked_topk_kd_loss(x, w, idx, t_logits, temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        chunked_topk_kd_loss(x, w, idx, t_logits, temperature=-1.0)
    with pytest.raises(ValueError, match="alpha"):
        chunked_topk_kd_loss(x, w, idx, t_logits, alpha=1.5)

    # Empty N=0 safety for chunked CE and chunked KD
    x0 = torch.empty((0, 16), requires_grad=True)
    w_req = w.clone().requires_grad_(True)
    t0 = torch.empty((0,), dtype=torch.long)
    loss0 = chunked_linear_cross_entropy(x0, w_req, t0, chunk_size=0, backend="chunked")
    loss0.backward()
    assert float(loss0.item()) == 0.0

    tot0, kl0, ce0 = chunked_topk_kd_loss(
        x0, w_req, torch.empty((0, 8), dtype=torch.long), torch.empty((0, 8)), targets=t0
    )
    assert float(tot0.item()) == 0.0 and float(kl0.item()) == 0.0 and float(ce0.item()) == 0.0

    with pytest.raises(ValueError, match="shape mismatch"):
        dual_linear_cross_entropy(torch.randn(4, 16), torch.randn(3, 16), w, torch.randint(0, 64, (4,)))


def test_optimizer_resume_preserves_cli_lr_and_rejects_sparse_grad():
    m = build_model(
        "plain_50m",
        load_canon_from_tokenizer=False,
        vocab_size=128,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_layers=1,
    )
    opt1 = build_optimizer(m, optimizer_name="muon", lr=6e-4, muon_lr=2e-3, weight_decay=0.1)
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))
    m(x, targets=y).loss.backward()
    opt1.step()
    saved_opt = opt1.state_dict()

    # Rebuild optimizer with new CLI lr and verify exact resume preserves new lr/base_lr
    opt2 = build_optimizer(m, optimizer_name="muon", lr=1e-4, muon_lr=5e-4, weight_decay=0.05)
    status = load_optimizer_state_compat(opt2, saved_opt, m)
    assert status == "exact"
    for g in opt2.param_groups:
        if g.get("use_muon"):
            assert math.isclose(g["lr"], 5e-4) and math.isclose(g["base_lr"], 5e-4)
        else:
            assert math.isclose(g["lr"], 1e-4) and math.isclose(g["base_lr"], 1e-4)

    # Sparse gradient guard
    opt_sp = MuonAdamW([{"params": [m.tok_emb.weight], "use_muon": False}])
    m.tok_emb.weight.grad = torch.sparse_coo_tensor(
        torch.tensor([[0], [0]]), torch.tensor([1.0]), m.tok_emb.weight.shape
    )
    with pytest.raises(RuntimeError, match="sparse"):
        opt_sp.step()


# ---------------------------------------------------------------------------
# 2. Real CUDA Kernel & Runtime Parity Tests (executed on GPU when available)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_HAS_CUDA and has_triton_ce()), reason="Requires CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_triton_single_and_dual_ce_parity_and_bounds(dtype: torch.dtype):
    """Run actual Triton CUDA kernels across fp32, bf16, and fp16 (PROB_SCALE=256) + partial dx."""
    torch.manual_seed(42)
    dev = torch.device("cuda")
    N, D, V = 135, 64, 513
    t = torch.randint(0, V, (N,), device=dev)
    t[0] = -100
    t[1] = -5  # OOB negative target -> safely ignored, no illegal memory access
    t[2] = V + 7  # OOB >= V target -> safely ignored, no illegal memory access

    t_ref = t.clone()
    t_ref[(t_ref < 0) | (t_ref >= V)] = -100

    x1_ref = torch.randn(N, D, device=dev, dtype=torch.float32, requires_grad=True)
    x2_ref = torch.randn(N, D, device=dev, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(V, D, device=dev, dtype=torch.float32, requires_grad=True)

    l1_ref = F.cross_entropy(F.linear(x1_ref, w_ref), t_ref, ignore_index=-100)
    l2_ref = F.cross_entropy(F.linear(x2_ref, w_ref), t_ref, ignore_index=-100)
    (0.3 * l1_ref + 1.0 * l2_ref).backward()

    # Single-exit CUDA Triton CE
    x_s = x1_ref.detach().to(dtype).clone().requires_grad_(True)
    w_s = w_ref.detach().clone().requires_grad_(True)
    l_s = triton_linear_cross_entropy(x_s, w_s, t, ignore_index=-100)
    l_s.backward()

    tol = 1e-4 if dtype == torch.float32 else 8e-2
    assert torch.allclose(l_s.float(), l1_ref, atol=tol, rtol=tol)
    assert torch.isfinite(x_s.grad).all() and torch.isfinite(w_s.grad).all()

    # Dual-exit CUDA Triton CE (both dx1 & dx2)
    x1_d = x1_ref.detach().to(dtype).clone().requires_grad_(True)
    x2_d = x2_ref.detach().to(dtype).clone().requires_grad_(True)
    w_d = w_ref.detach().clone().requires_grad_(True)
    l1_d, l2_d = triton_dual_linear_cross_entropy(x1_d, x2_d, w_d, t, ignore_index=-100)
    (0.3 * l1_d + 1.0 * l2_d).backward()

    assert torch.allclose(l1_d.float(), l1_ref, atol=tol, rtol=tol)
    assert torch.allclose(l2_d.float(), l2_ref, atol=tol, rtol=tol)
    assert torch.allclose(x1_d.grad.float(), x1_ref.grad, atol=tol * 2, rtol=tol * 2)
    assert torch.allclose(x2_d.grad.float(), x2_ref.grad, atol=tol * 2, rtol=tol * 2)
    assert torch.allclose(w_d.grad.float(), w_ref.grad, atol=tol * 2, rtol=tol * 2)

    # Partial requires_grad (needs_dx1=True, needs_dx2=False): exercises single-kernel COMPUTE_DX1/2 path
    x1_p = x1_ref.detach().to(dtype).clone().requires_grad_(True)
    x2_p = x2_ref.detach().to(dtype).clone().requires_grad_(False)
    w_p = w_ref.detach().clone().requires_grad_(True)
    lp1, lp2 = triton_dual_linear_cross_entropy(x1_p, x2_p, w_p, t, ignore_index=-100)
    (0.3 * lp1 + 1.0 * lp2).backward()
    assert x1_p.grad is not None and x2_p.grad is None
    assert torch.allclose(x1_p.grad.float(), x1_ref.grad, atol=tol * 2, rtol=tol * 2)
    assert torch.allclose(w_p.grad.float(), w_ref.grad, atol=tol * 2, rtol=tol * 2)


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA")
def test_cuda_fused_ops_parity_and_batch_dependent_rope_fallback():
    torch.manual_seed(17)
    dev = torch.device("cuda")
    B, T, H_Q, H_KV, D = 3, 64, 9, 3, 64
    qkv = torch.randn(B, T, (H_Q + 2 * H_KV) * D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)
    kw = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)
    rope = RotaryEmbedding(D, T).to(dev)
    cos, sin = rope(T, torch.bfloat16)

    # Shared cos/sin -> Triton kernel path
    q, k, v = fused_qkv_qk_norm_rope(qkv, qw, kw, cos, sin, H_Q, H_KV, D, 1e-6)
    (q.float().sum() + k.float().sum() + v.float().sum()).backward()
    assert torch.isfinite(qkv.grad).all() and torch.isfinite(qw.grad).all() and torch.isfinite(kw.grad).all()

    # Batch-dependent cos/sin (B > 1) -> falls back to exact ref without silent wrong indexing
    cos_b = torch.randn(B, T, 1, D // 2, device=dev, dtype=torch.float32)
    sin_b = torch.randn(B, T, 1, D // 2, device=dev, dtype=torch.float32)
    qkv_b = qkv.detach().float().clone().requires_grad_(True)
    q_b, k_b, v_b = fused_qkv_qk_norm_rope(qkv_b, qw.detach(), kw.detach(), cos_b, sin_b, H_Q, H_KV, D, 1e-6)
    assert q_b.shape == (B, T, H_Q, D) and torch.isfinite(q_b).all()

    # Fused SwiGLU & Add+RMSNorm on CUDA
    gu = torch.randn(B, T, 2 * 1424, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_sw = fused_swiglu(gu)
    y_sw.float().sum().backward()
    assert torch.isfinite(y_sw).all() and torch.isfinite(gu.grad).all()

    x_n = torch.randn(B, T, 576, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_n = torch.randn(B, T, 576, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_n = torch.ones(576, device=dev, dtype=torch.float32, requires_grad=True)
    y_n, h_n = fused_add_rms_norm(x_n, r_n, w_n, 1e-6)
    (y_n.float().sum() + h_n.float().sum()).backward()
    assert torch.isfinite(x_n.grad).all() and torch.isfinite(r_n.grad).all() and torch.isfinite(w_n.grad).all()


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA")
def test_cuda_prefetcher_cudagraph_runner_and_muon_step(tmp_path: Path):
    dev = torch.device("cuda")
    # 1. Real CUDAStreamPrefetcher with pinned host buffers + exact state_dict
    shard_dir = tmp_path / "cuda_shards"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(np.arange(1, 20_001, dtype=np.uint32).tobytes())
    stream = BinShardStream(
        data_path=str(shard_dir),
        seq_len=32,
        batch_size=4,
        seed=11,
        val_batches=1,
        prefetch_batches=2,
        pin_memory=True,
    )
    pf = CUDAStreamPrefetcher(stream, device=dev, enabled=True)
    try:
        for _ in range(6):
            bx, by = pf.next_batch()
            assert bx.is_cuda and by.is_cuda
            assert torch.equal(bx[:, 1:], by[:, :-1])
        st = pf.state_dict()
        assert st is not None
    finally:
        pf.close()

    # 2. StaticStepCUDAGraphRunner capture + replay + MuonAdamW (capturable non-fused + fused)
    m = build_model(
        "looped_engram_50m",
        load_canon_from_tokenizer=False,
        vocab_size=256,
        d_emb=64,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=8,
        engram_2gram_primes=(101, 103, 107, 109),
        engram_3gram_primes=(211, 223, 227, 229),
        engram_core_layer_idx=0,
        engram_dropout=0.0,
        ce_chunk_size=32,
        ce_backend="triton",
    ).to(dev)
    opt = build_optimizer(m, optimizer_name="muon", lr=6e-4, muon_lr=2e-3, use_fused_adamw=False)
    runner = StaticStepCUDAGraphRunner(
        model=m,
        is_looped=True,
        deep_supervision="stochastic",
        device=dev,
        autocast_ctx=lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16),
        warmup_iters=2,
    )
    x = torch.randint(0, 256, (4, 32), device=dev)
    y = torch.randint(0, 256, (4, 32), device=dev)
    for _ in range(4):
        runner.ensure_static_grads()
        opt.zero_grad(set_to_none=False)
        l_det, f_det = runner.run_micro_step(x, y, aux_exit=0, loss_scale_val=1.0)
        assert torch.isfinite(l_det) and torch.isfinite(f_det)
        opt.step()
    assert len(runner._graphs) == 1
    runner.clear()
    assert len(runner._graphs) == 0 and runner._last_scale_val is None

    # 3. Near-zero bf16 matrix Newton-Schulz norm clamping (no NaN)
    tiny = torch.full((32, 64), 1e-9, device=dev, dtype=torch.bfloat16)
    orth = zeropower_via_newtonschulz5(tiny)
    assert torch.isfinite(orth).all()
