"""Unit tests for Stage 2 Qwen4-35B-A3B-FP8 teacher loading and variable-loop (4..8) KD/SFT."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from eval_mc import load_model_from_checkpoint
from model import build_model, count_parameters, resolve_loop_range
from train import save_checkpoint
from train_kd import (
    DEFAULT_KD_TEACHER,
    extract_teacher_topk,
    load_teacher_model,
    parse_args as kd_parse_args,
    train_kd,
)
from train_sft import parse_args as sft_parse_args, train_sft


_TINY_LOOPED_8 = {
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
    "default_num_loops": 4,
    "max_loops": 8,
    "max_trained_loops": 0,
    "ce_chunk_size": 8,
    "engram_d_head": 8,
    "engram_2gram_primes": (101, 103, 107, 109),
    "engram_3gram_primes": (211, 223, 227, 229),
    "engram_core_layer_idx": 0,
}


class _MockQwen4CondGenTeacher(nn.Module):
    """Minimal text-only mock mirroring Qwen4MoeForConditionalGeneration (.model + .lm_head)."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.model = _MockBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values=None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        assert pixel_values is None
        assert use_cache is False
        hidden = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(hidden))


class _MockBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values=None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        assert pixel_values is None
        assert use_cache is False
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _MockDirectLogitsCondGenTeacher(nn.Module):
    """Mock ForConditionalGeneration without .model/.lm_head (exercises direct .logits path)."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values=None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        assert pixel_values is None
        assert use_cache is False
        return SimpleNamespace(logits=self.proj(self.emb(input_ids)))


def test_load_teacher_model_routes_qwen4_condgen_to_image_text_to_text():
    """Qwen4MoeForConditionalGeneration FP8 config routes to AutoModelForImageTextToText."""
    assert DEFAULT_KD_TEACHER == "Qwen/Qwen4-35B-A3B-FP8"

    qwen4_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        quantization_config={"quant_method": "fp8"},
    )
    mock_teacher = _MockQwen4CondGenTeacher()

    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=qwen4_cfg) as mock_cfg,
        patch("transformers.AutoModelForImageTextToText.from_pretrained", return_value=mock_teacher) as mock_vlm,
        patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=AssertionError("should not call CausalLM")),
    ):
        loaded = load_teacher_model(DEFAULT_KD_TEACHER, "bf16", torch.device("cpu"))

    assert loaded is mock_teacher
    mock_cfg.assert_called_once()
    mock_vlm.assert_called_once()
    _, call_kwargs = mock_vlm.call_args
    assert call_kwargs["torch_dtype"] == "auto"
    assert all(not p.requires_grad for p in loaded.parameters())
    assert not loaded.training

    # Verify text-only extract_teacher_topk works on both chunked (.model + .lm_head) and direct (.logits) paths
    x = torch.randint(0, 256, (2, 10))
    idx1, vals1 = extract_teacher_topk(loaded, x, top_k=16, chunk_size=7)
    assert idx1.shape == (2, 10, 16) and vals1.shape == (2, 10, 16)

    direct_teacher = _MockDirectLogitsCondGenTeacher().eval()
    idx2, vals2 = extract_teacher_topk(direct_teacher, x, top_k=16, chunk_size=7)
    assert idx2.shape == (2, 10, 16) and vals2.shape == (2, 10, 16)


def test_load_teacher_model_routes_causal_lm_and_trust_remote_code_retry():
    """Standard CausalLM routes to AutoModelForCausalLM; trust_remote_code retries cleanly."""
    causal_cfg = SimpleNamespace(
        model_type="qwen3_moe",
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config=None,
    )
    mock_causal = _MockDirectLogitsCondGenTeacher()

    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=causal_cfg),
        patch("transformers.AutoModelForImageTextToText.from_pretrained", side_effect=AssertionError("should not call VLM")),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_causal) as mock_lm,
    ):
        loaded = load_teacher_model("Qwen/Qwen3-30B-A3B", "bf16", torch.device("cpu"))

    assert loaded is mock_causal
    mock_lm.assert_called_once()
    assert mock_lm.call_args.kwargs["torch_dtype"] == torch.bfloat16

    # Verify trust_remote_code retry when AutoConfig initially requires it
    qwen4_cfg = SimpleNamespace(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        quantization_config={"quant_method": "fp8"},
    )
    cfg_calls: list[bool] = []

    def _cfg_side_effect(_name, trust_remote_code=False):
        cfg_calls.append(trust_remote_code)
        if not trust_remote_code:
            raise ValueError("Loading this model requires trust_remote_code=True")
        return qwen4_cfg

    mock_vlm_model = _MockQwen4CondGenTeacher()
    with (
        patch("transformers.AutoConfig.from_pretrained", side_effect=_cfg_side_effect),
        patch("transformers.AutoModelForImageTextToText.from_pretrained", return_value=mock_vlm_model) as mock_vlm,
    ):
        loaded2 = load_teacher_model("custom/qwen4-teacher", "fp8", torch.device("cpu"))

    assert loaded2 is mock_vlm_model
    assert cfg_calls == [False, True]
    assert mock_vlm.call_args.kwargs.get("trust_remote_code") is True
    assert mock_vlm.call_args.kwargs["torch_dtype"] == "auto"


def test_resolve_loop_range_validation():
    """resolve_loop_range preserves fixed defaults when unset and validates bounds."""
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
    assert resolve_loop_range(model.cfg, 0, 0) == (4, 4)
    assert resolve_loop_range(model.cfg, 4, 8) == (4, 8)
    assert resolve_loop_range(model.cfg, 0, 8) == (4, 8)
    assert resolve_loop_range(model.cfg, 6, 0) == (6, 6)

    with pytest.raises(ValueError, match="exceeds model capacity"):
        resolve_loop_range(model.cfg, 4, 9)
    with pytest.raises(ValueError, match="must be >="):
        resolve_loop_range(model.cfg, 7, 5)


@pytest.mark.parametrize("ckpt_mode", ["none", "full"])
def test_variable_loops_4_to_8_gradients_reach_slots_5_to_8(ckpt_mode: str):
    """Unclamping max_trained_loops=8 sends non-zero gradients into loop slots 4..7."""
    torch.manual_seed(42)
    model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
    assert model.cfg.max_trained_loops == 0
    model.cfg.max_trained_loops = 8
    model.set_grad_checkpointing(ckpt_mode)
    model.train()

    x = torch.randint(0, 256, (2, 12))
    y = torch.randint(0, 256, (2, 12))
    out = model(x, targets=y, num_loops=8)
    assert out.loss is not None
    assert out.exit_losses is not None and len(out.exit_losses) == 8
    out.loss.backward()

    # All 8 loop slots (0..7), specifically slots 4..7 (loops 5..8), must receive gradients
    for slot in range(4, 8):
        assert model.loop_step_emb.weight.grad[slot].abs().sum().item() > 0.0
        assert model.loop_attn_scales.grad[slot].abs().sum().item() > 0.0
        assert model.loop_ffn_scales.grad[slot].abs().sum().item() > 0.0


def test_stage1_ckpt_into_stage2_kd_and_stage3_sft_variable_loops_4_to_8(tmp_path: Path):
    """Load Stage 1 (max_trained_loops=0) ckpt into Stage 2 KD & Stage 3 SFT with --min-loops 4 --max-loops 8.

    Verifies:
      - Stage 1 ckpt initially has max_trained_loops=0 (clamps loops 5..8 to slot 3).
      - Stage 2 KD updates loop slots 4..7 and saves max_trained_loops=8 in ckpt_final.pt.
      - Reloading via eval_mc.load_model_from_checkpoint preserves max_trained_loops=8 and uses slots 4..7.
      - Stage 3 SFT with --min-loops 4 --max-loops 8 and --deep-supervision stochastic also preserves max_trained_loops=8.
    """
    torch.manual_seed(77)
    # 1. Create a Stage 1 checkpoint with max_trained_loops=0, default_num_loops=4, max_loops=8
    s1_model = build_model("looped_engram_50m", load_canon_from_tokenizer=False, **_TINY_LOOPED_8)
    assert s1_model.cfg.max_trained_loops == 0
    s1_ckpt = tmp_path / "stage1_ckpt.pt"
    s1_opt = torch.optim.AdamW(s1_model.parameters(), lr=1e-3)
    save_checkpoint(
        s1_ckpt,
        s1_model,
        s1_opt,
        s1_model.cfg,
        step=10,
        tokens_seen=1024,
        val_ppl=50.0,
        param_counts=count_parameters(s1_model),
    )

    s1_step_emb_4_8 = s1_model.loop_step_emb.weight[4:8].detach().clone()
    s1_attn_4_8 = s1_model.loop_attn_scales[4:8].detach().clone()
    s1_ffn_4_8 = s1_model.loop_ffn_scales[4:8].detach().clone()

    # 2. Run Stage 2 KD with --min-loops 4 --max-loops 8 (force R=8 via --min-loops 8? No, test 4..8
    #    with enough steps so R=8 is sampled, and verify slots 4..7 actually moved).
    shard_dir = tmp_path / "kd_shards"
    shard_dir.mkdir()
    (shard_dir / "train_000.bin").write_bytes(
        np.tile(np.arange(0, 32, dtype=np.uint32), 200).tobytes()
    )
    teacher = _MockQwen4CondGenTeacher(vocab_size=256, hidden_size=32)

    kd_out = tmp_path / "kd_loops"
    kd_args = kd_parse_args(
        [
            "--student-ckpt", str(s1_ckpt),
            "--out-dir", str(kd_out),
            "--data-path", str(shard_dir),
            "--min-loops", "4",
            "--max-loops", "8",
            "--optimizer", "adamw",
            "--lr", "5e-3",
            "--top-k", "16",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "12",
            "--val-batches", "1",
            "--log-every", "1",
            "--eval-every", "12",
            "--save-every", "12",
            "--seed", "7",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "8",
        ]
    )
    kd_res = train_kd(kd_args, teacher_model=teacher)
    assert kd_res["steps"] == 12

    # Verify metrics recorded variable num_loops in [4, 8] and eval metrics
    kd_metrics = [
        json.loads(line)
        for line in (kd_out / "metrics_kd.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_loops = {m["num_loops"] for m in kd_metrics if "num_loops" in m}
    assert any("val_loss" in m and "val_ppl" in m for m in kd_metrics)
    assert seen_loops.issubset({4, 5, 6, 7, 8})
    assert 8 in seen_loops, f"Expected R=8 to be sampled in 12 steps (seed=7), saw {seen_loops}"

    # Verify saved checkpoint preserves max_trained_loops=8 and updated loop slots 4..7
    kd_ckpt_path = kd_out / "ckpt_final.pt"
    reloaded, rel_cfg = load_model_from_checkpoint(kd_ckpt_path, torch.device("cpu"))
    assert rel_cfg.max_trained_loops == 8
    assert not torch.equal(reloaded.loop_step_emb.weight[4:8], s1_step_emb_4_8)
    assert not torch.equal(reloaded.loop_attn_scales[4:8], s1_attn_4_8)
    assert not torch.equal(reloaded.loop_ffn_scales[4:8], s1_ffn_4_8)

    # Verify reloaded model at num_loops=8 actually uses slots 4..7 (not clamped to slot 3)
    x_eval = torch.randint(0, 256, (2, 10))
    with torch.no_grad():
        logits_before = reloaded(x_eval, num_loops=8).logits
        reloaded.loop_step_emb.weight[7].add_(1.0)
        logits_after = reloaded(x_eval, num_loops=8).logits
    assert (logits_before - logits_after).abs().max().item() > 1e-4

    # 3. Run Stage 3 SFT directly from Stage 1 ckpt (max_trained_loops=0) with --min-loops 4 --max-loops 8
    class _MiniTok:
        pad_token_id = 0

        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_start|>": 1, "<|im_end|>": 2}.get(s, 3)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (b % 240) for b in text.encode("utf-8")]

    sft_jsonl = tmp_path / "sft.jsonl"
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}]}
    sft_jsonl.write_text("\n".join(json.dumps(rec) for _ in range(10)) + "\n", encoding="utf-8")

    sft_out = tmp_path / "sft_loops"
    sft_args = sft_parse_args(
        [
            "--ckpt", str(s1_ckpt),
            "--out-dir", str(sft_out),
            "--sft-data", str(sft_jsonl),
            "--min-loops", "4",
            "--max-loops", "8",
            "--deep-supervision", "stochastic",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "10",
            "--lr", "2e-3",
            "--log-every", "1",
            "--save-every", "10",
            "--seed", "7",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--ce-chunk-size", "16",
        ]
    )
    sft_res = train_sft(sft_args, tokenizer=_MiniTok())
    assert sft_res["steps"] == 10

    sft_reloaded, sft_cfg = load_model_from_checkpoint(sft_out / "ckpt_final.pt", torch.device("cpu"))
    assert sft_cfg.max_trained_loops == 8
    assert not torch.equal(sft_reloaded.loop_step_emb.weight[4:8], s1_step_emb_4_8)
