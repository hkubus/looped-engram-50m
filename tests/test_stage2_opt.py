"""Unit tests for Stage 2 KD & Stage 3 SFT Blackwell optimizations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import _kd_chunk_loss, chunked_topk_kd_loss
from model import build_model
from train_kd import (
    DEFAULT_KD_TEACHER,
    _resolve_teacher_backbone_and_head,
    extract_teacher_topk,
    load_teacher_model,
    parse_args as kd_parse_args,
    train_kd,
)
from train_sft import PackedSFTStream, format_chatml_with_mask


_TINY_LOOPED_8 = {
    "vocab_size": 128,
    "d_emb": 16,
    "dim": 32,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 64,
    "max_seq_len": 64,
    "n_prelude_layers": 1,
    "n_core_layers": 2,
    "n_coda_layers": 1,
    "default_num_loops": 4,
    "max_loops": 8,
    "max_trained_loops": 8,
    "ce_chunk_size": 8,
    "engram_d_head": 8,
    "engram_2gram_primes": (53, 59, 61, 67),
    "engram_3gram_primes": (101, 103, 107, 109),
    "engram_core_layer_idx": 0,
    "use_fused_ops": False,
}


class _QuantizedStyleHead(nn.Module):
    """Non-nn.Linear output head mirroring quantized FP8/int8 HF linear modules."""

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, hidden_size) * 0.1)
        self.call_batch_sizes: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.call_batch_sizes.append(int(x.shape[0]))
        return F.linear(x, self.weight)


class _Backbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        assert use_cache is False
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _ChunkableTeacher(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 32, softcap: float | None = None) -> None:
        super().__init__()
        self.config = SimpleNamespace(final_logit_softcapping=softcap)
        self.model = _Backbone(vocab_size, hidden_size)
        self.head = _QuantizedStyleHead(hidden_size, vocab_size)
        self.full_forward_called = False

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        self.full_forward_called = True
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        logits = self.head(h)
        if self.config.final_logit_softcapping is not None:
            sc = float(self.config.final_logit_softcapping)
            logits = torch.tanh(logits / sc) * sc
        return SimpleNamespace(logits=logits)


def test_chunked_teacher_topk_matches_full_logits_exactly():
    """Chunked teacher lm_head + topk matches full-logit extraction bit-for-bit (and handles non-nn.Linear head)."""
    torch.manual_seed(0)
    teacher = _ChunkableTeacher(vocab_size=256, hidden_size=32).eval()
    assert _resolve_teacher_backbone_and_head(teacher) is not None

    x = torch.randint(0, 256, (3, 11))  # N = 33 tokens
    idx_chunked, vals_chunked, lse_chunked = extract_teacher_topk(
        teacher, x, top_k=16, chunk_size=7, return_logsumexp=True
    )
    assert not teacher.full_forward_called
    assert teacher.head.call_batch_sizes == [7, 7, 7, 7, 5]
    # Outputs must be normal tensors (not inference tensors) so autograd/checkpoint can save them.
    assert not idx_chunked.is_inference()
    assert not vals_chunked.is_inference()

    with torch.no_grad():
        full_logits = teacher(x, use_cache=False).logits
        vals_ref, idx_ref = torch.topk(full_logits, k=16, dim=-1)
        lse_ref = torch.logsumexp(full_logits.float(), dim=-1)

    assert torch.equal(idx_chunked, idx_ref)
    assert torch.allclose(vals_chunked, vals_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(lse_chunked, lse_ref, atol=1e-5, rtol=1e-5)

    # Softcap config must safely bypass chunked lm_head and use full teacher forward.
    softcap_teacher = _ChunkableTeacher(vocab_size=256, hidden_size=32, softcap=30.0).eval()
    assert _resolve_teacher_backbone_and_head(softcap_teacher) is None
    idx_sc, vals_sc = extract_teacher_topk(softcap_teacher, x, top_k=8, chunk_size=7)
    assert softcap_teacher.full_forward_called
    with torch.no_grad():
        vals_sc_ref, idx_sc_ref = torch.topk(softcap_teacher(x, use_cache=False).logits, k=8, dim=-1)
    assert torch.equal(idx_sc, idx_sc_ref)
    assert torch.allclose(vals_sc, vals_sc_ref, atol=1e-6, rtol=1e-6)


def test_load_teacher_model_passes_sdpa_and_falls_back_cleanly():
    """load_teacher_model passes attn_implementation='sdpa' and retries without it if rejected."""
    qwen4_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        quantization_config={"quant_method": "fp8"},
    )
    mock_teacher = _ChunkableTeacher()

    seen_kwargs: list[dict] = []

    def _reject_sdpa_once(_name, **kw):
        seen_kwargs.append(dict(kw))
        if kw.get("attn_implementation") == "sdpa":
            raise ValueError("This model does not support attn_implementation='sdpa'")
        return mock_teacher

    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=qwen4_cfg),
        patch("transformers.AutoModelForImageTextToText.from_pretrained", side_effect=_reject_sdpa_once),
    ):
        loaded = load_teacher_model(DEFAULT_KD_TEACHER, "bf16", torch.device("cpu"))

    assert loaded is mock_teacher
    assert len(seen_kwargs) == 2
    assert seen_kwargs[0].get("attn_implementation") == "sdpa"
    assert "attn_implementation" not in seen_kwargs[1]


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.7, 1.0])
@pytest.mark.parametrize("with_targets", [True, False])
def test_analytic_chunked_topk_kd_loss_matches_reference(
    temperature: float, alpha: float, with_targets: bool
):
    """Analytic _ChunkedTopKKDFunction matches _kd_chunk_loss in forward values and gradients."""
    torch.manual_seed(123)
    B, T, D, V, K = 2, 9, 16, 64, 8
    x_base = torch.randn(B, T, D)
    w_base = torch.randn(V, D)
    t_raw = torch.randn(B, T, V)
    t_vals, t_idx = torch.topk(t_raw, k=K, dim=-1)
    targets = torch.randint(0, V, (B, T)) if with_targets else None
    if targets is not None:
        targets[0, :3] = -100  # test ignore_index masking

    # Analytic path (via chunked_topk_kd_loss with chunk_size=5)
    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    tot1, kl1, ce1 = chunked_topk_kd_loss(
        x1, w1, t_idx, t_vals, targets=targets, temperature=temperature, alpha=alpha, chunk_size=5
    )
    tot1.backward()

    # Reference path via _kd_chunk_loss over full N
    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    kl_sum, ce_sum, _ = _kd_chunk_loss(
        x2.reshape(-1, D),
        w2,
        t_idx.reshape(-1, K),
        t_vals.reshape(-1, K),
        targets.reshape(-1) if targets is not None else None,
        temperature=temperature,
        alpha=alpha,
        ignore_index=-100,
    )
    denom = (
        (targets != -100).sum().float().clamp(min=1.0)
        if targets is not None
        else torch.tensor(float(B * T))
    )
    kl2 = kl_sum / denom
    ce2 = ce_sum / denom
    tot2 = alpha * kl2 + (1.0 - alpha) * ce2
    tot2.backward()

    assert torch.allclose(tot1, tot2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl1, kl2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ce1, ce2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ckpt_mode", ["none", "mlp"])
def test_tensor_aux_exit_matches_int_aux_exit_gradients(ckpt_mode: str):
    """Compile-friendly tensor aux_exit produces identical loss and gradients vs integer aux_exit."""
    torch.manual_seed(42)
    m_int = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
    m_ten = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
    m_ten.load_state_dict(m_int.state_dict())
    m_int.set_grad_checkpointing(ckpt_mode)
    m_ten.set_grad_checkpointing(ckpt_mode)
    # Disable engram dropout for deterministic comparison
    m_int.engram_table.dropout.p = 0.0
    m_ten.engram_table.dropout.p = 0.0
    m_int.train()
    m_ten.train()

    x = torch.randint(0, 128, (2, 10))
    y = torch.randint(0, 128, (2, 10))

    for r_loops in (4, 6, 8):
        for aux_idx in (0, r_loops // 2, r_loops - 2):
            m_int.zero_grad(set_to_none=True)
            m_ten.zero_grad(set_to_none=True)
            o_int = m_int(x, targets=y, num_loops=r_loops, deep_supervision="stochastic", aux_exit=aux_idx)
            o_ten = m_ten(
                x,
                targets=y,
                num_loops=r_loops,
                deep_supervision="stochastic",
                aux_exit=torch.tensor(aux_idx, dtype=torch.long),
            )
            assert torch.allclose(o_int.loss, o_ten.loss, atol=1e-5, rtol=1e-5)
            o_int.loss.backward()
            o_ten.loss.backward()
            for (n1, p1), (_, p2) in zip(m_int.named_parameters(), m_ten.named_parameters()):
                if p1.grad is None and p2.grad is None:
                    continue
                assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
                assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), (
                    f"grad diff on {n1} at R={r_loops}, aux={aux_idx}: "
                    f"{(p1.grad - p2.grad).abs().max().item()}"
                )


def test_variable_loops_4_to_8_stochastic_compile_no_recompilation_storm():
    """All 30 (R in 4..8, aux_exit in -1..R-2) combos compile at most 10 graphs with tensor aux_exit."""
    torch.manual_seed(99)
    torch._dynamo.reset()
    prev_limit = torch._dynamo.config.cache_size_limit
    torch._dynamo.config.cache_size_limit = 32
    try:
        model = build_model("looped_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
        model.train()

        compile_count = 0

        def _counting_backend(gm, example_inputs):
            nonlocal compile_count
            compile_count += 1
            return gm.forward

        compiled = torch.compile(model, backend=_counting_backend)
        x = torch.randint(0, 128, (2, 8))
        y = torch.randint(0, 128, (2, 8))
        aux_tensors = [torch.tensor(i, dtype=torch.long) for i in range(8)]

        # Exercise every single (R, aux_exit) pair across R=4..8 (30 distinct pairs total).
        for r_loops in range(4, 9):
            out = compiled(x, targets=y, num_loops=r_loops, deep_supervision="stochastic", aux_exit=-1)
            out.loss.backward()
            model.zero_grad(set_to_none=True)
            for aux_idx in range(r_loops - 1):
                out = compiled(
                    x,
                    targets=y,
                    num_loops=r_loops,
                    deep_supervision="stochastic",
                    aux_exit=aux_tensors[aux_idx],
                )
                out.loss.backward()
                model.zero_grad(set_to_none=True)

        # At most 2 compiled graphs per R (1 without aux, 1 with tensor aux) = 10 graphs total,
        # instead of 30 graphs with Python-int aux_exit.
        assert compile_count <= 10, f"Expected <=10 compiled graphs, got {compile_count}"
    finally:
        torch._dynamo.config.cache_size_limit = prev_limit
        torch._dynamo.reset()


def test_packed_sft_stream_prefetch_parity_and_exact_resume(tmp_path: Path):
    """PackedSFTStream with prefetch_batches>0 matches sync batches and resumes deterministically."""
    class _MiniTok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (b % 100) for b in text.encode("utf-8")]

    tok = _MiniTok()
    msgs = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hi there"},
        {"role": "assistant", "content": "hello world!"},
    ]
    ids_uncached, mask_uncached = format_chatml_with_mask(msgs, tok)
    cache: dict[str, list[int]] = {}
    ids_cached, mask_cached = format_chatml_with_mask(
        msgs, tok, im_start_id=1, im_end_id=2, newline_ids=tok.encode("\n"), role_header_cache=cache
    )
    assert ids_uncached == ids_cached and mask_uncached == mask_cached
    assert set(cache.keys()) == {"system", "user", "assistant"}

    jsonl = tmp_path / "sft.jsonl"
    recs = [
        {"messages": [{"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": f"ans {i}!" * 3}]}
        for i in range(12)
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    s_sync = PackedSFTStream(tok, seq_len=32, batch_size=2, jsonl_path=str(jsonl), seed=17, prefetch_batches=0)
    s_async = PackedSFTStream(tok, seq_len=32, batch_size=2, jsonl_path=str(jsonl), seed=17, prefetch_batches=3)
    try:
        for _ in range(4):
            xs, ys = s_sync.next_batch()
            xa, ya = s_async.next_batch()
            assert torch.equal(xs, xa)
            assert torch.equal(ys, ya)
        state = s_async.state_dict()
        assert state["batches_yielded"] == 4

        # Next 2 batches from original async stream
        expected = [s_async.next_batch() for _ in range(2)]

        # Resume a fresh async stream from `state` and verify exact parity
        s_resumed = PackedSFTStream(tok, seq_len=32, batch_size=2, jsonl_path=str(jsonl), seed=99, prefetch_batches=2)
        try:
            s_resumed.load_state_dict(state)
            for exp_x, exp_y in expected:
                rx, ry = s_resumed.next_batch()
                assert torch.equal(rx, exp_x)
                assert torch.equal(ry, exp_y)
        finally:
            s_resumed.close()
    finally:
        s_sync.close()
        s_async.close()


def test_train_kd_z_loss_resets_per_step_with_grad_accum(tmp_path: Path):
    """P1-1 regression: logged z_loss stays per-step across >=3 steps with grad_accum=2.

    Without accum_z.zero_() at step start, z_loss in metrics_kd.jsonl accumulates
    as 1x, 2x, 3x, 4x across steps instead of matching each step's own z_loss.
    """
    torch.manual_seed(7)
    vocab_size = 64
    out_dir = tmp_path / "kd_zloss_steps"
    tiny_overrides = {
        **_TINY_LOOPED_8,
        "vocab_size": vocab_size,
        "default_num_loops": 2,
        "max_loops": 2,
        "max_trained_loops": 2,
        "max_seq_len": 32,
    }
    args = kd_parse_args(
        [
            "--out-dir", str(out_dir),
            "--synthetic",
            "--variant", "looped_engram_50m",
            "--optimizer", "adamw",
            "--lr", "1e-4",
            "--top-k", "8",
            "--temperature", "1.0",
            "--alpha", "0.7",
            "--z-loss-weight", "1e-2",
            "--min-loops", "2",
            "--max-loops", "2",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--max-steps", "4",
            "--val-batches", "0",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--seed", "7",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--no-fused-ops",
            "--ce-chunk-size", "8",
        ]
    )
    teacher = _ChunkableTeacher(vocab_size=vocab_size, hidden_size=16).eval()
    result = train_kd(args, teacher_model=teacher, student_overrides=tiny_overrides)
    assert result["steps"] == 4

    records = [
        json.loads(line)
        for line in (out_dir / "metrics_kd.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    step_recs = [r for r in records if "z_loss" in r]
    assert [r["step"] for r in step_recs] == [1, 2, 3, 4]

    z_vals = [float(r["z_loss"]) for r in step_recs]
    assert all(z > 1e-3 for z in z_vals), f"expected non-trivial z_loss, got {z_vals}"
    # If accum_z were not zeroed each step, step 4 would be ~4x step 1.
    for rec in step_recs:
        assert rec["z_loss_weight"] == pytest.approx(1e-2)
        expected_z = rec["kd_loss"] - (0.7 * rec["kl_loss"] + 0.3 * rec["ce_loss"])
        assert abs(rec["z_loss"] - expected_z) < 5e-4, (
            f"step {rec['step']}: logged z_loss={rec['z_loss']} != per-step "
            f"kd_loss - (0.7*kl + 0.3*ce)={expected_z:.6f}; all z_vals={z_vals}"
        )
    assert max(z_vals) < 1.5 * min(z_vals), f"z_loss grew cumulatively across steps: {z_vals}"


@pytest.mark.parametrize("bad_val", ["-1e-4", "-1.0", "nan", "inf", "-inf"])
def test_train_kd_rejects_invalid_z_loss_weight_cli(tmp_path: Path, bad_val: str):
    """P2-1 regression: negative, NaN, or Inf --z-loss-weight raises ValueError."""
    args = kd_parse_args(
        [
            "--out-dir", str(tmp_path / "kd_bad_zw"),
            "--synthetic",
            f"--z-loss-weight={bad_val}",
            "--max-steps", "1",
            "--device", "cpu",
        ]
    )
    with pytest.raises(ValueError, match="z_loss_weight"):
        train_kd(args)


@pytest.mark.parametrize("bad_val", [-1e-4, float("nan"), float("inf")])
def test_train_kd_rejects_invalid_z_loss_weight_from_config(tmp_path: Path, bad_val: float):
    """P2-1 regression: invalid inherited cfg.z_loss_weight raises ValueError."""
    args = kd_parse_args(
        [
            "--out-dir", str(tmp_path / "kd_bad_cfg_zw"),
            "--synthetic",
            "--variant", "looped_engram_50m",
            "--max-steps", "1",
            "--val-batches", "0",
            "--device", "cpu",
            "--no-compile",
            "--no-fused-ops",
        ]
    )
    with pytest.raises(ValueError, match="z_loss_weight"):
        train_kd(args, student_overrides={**_TINY_LOOPED_8, "z_loss_weight": bad_val})
