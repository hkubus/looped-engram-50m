"""Unit tests for Stage 3 Reasoning SFT preparation and SFT online logit KD."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import eval_reasoning as er
import losses
import prepare_sft_reasoning as psr
import train_kd
import train_sft


REPO_ROOT = Path(__file__).resolve().parent.parent


class _WordTokenizer:
    """Lightweight deterministic word/byte tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._special = {
            "<|endoftext|>": 0,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                # Deterministic id in [10, vocab_size - 1]
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % (self.vocab_size - 10)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _TinyTeacher(nn.Module):
    """Minimal HF-like CausalLM teacher with backbone + lm_head for CPU KD tests."""

    def __init__(self, vocab_size: int = 256, d_model: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.model = _TinyBackbone(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# (a) prepare_sft_reasoning.py formatting, think-token bounds, eval alignment
# ---------------------------------------------------------------------------


def test_gsm8k_formatting_bounds_and_eval_alignment():
    tok = _WordTokenizer()
    steps = " ".join(f"step{i}" for i in range(25))
    row = {
        "question": "Natalia sold 48 clips in April and half as many in May. How many total?",
        "answer": f"Natalia sold 48/2 = <<48/2=24>>24 clips. {steps}\n#### 72",
    }
    res = psr.format_gsm8k_row(row, tok, min_think_tokens=15, max_think_tokens=150)
    assert res is not None
    rec, think_toks, total_toks = res
    assert 15 <= think_toks <= 150
    assert total_toks > think_toks
    assert rec["source"] == "gsm8k"
    assert rec["has_think"] is True

    user_msg = rec["messages"][0]["content"]
    asst_msg = rec["messages"][1]["content"]
    assert user_msg == er.format_task_prompt("gsm8k", row["question"])
    assert "<<" not in asst_msg and ">>" not in asst_msg
    assert asst_msg.startswith("<think>\n")
    assert "\n</think>\n#### 72" in asst_msg

    # Verify exact alignment with eval_reasoning.py extractor
    pred = er.extract_numeric_answer(asst_msg)
    assert pred == "72"
    assert er.is_correct("gsm8k", pred, "72")

    # Too short (<15 tokens) rejected
    short_row = {"question": "What is 1+1?", "answer": "1+1=2.\n#### 2"}
    assert psr.format_gsm8k_row(short_row, tok, min_think_tokens=15, max_think_tokens=150) is None

    # Too long (>150 tokens) rejected
    long_steps = " ".join(f"w{i}" for i in range(180))
    long_row = {"question": "Compute x.", "answer": f"{long_steps}\n#### 9"}
    assert psr.format_gsm8k_row(long_row, tok, min_think_tokens=15, max_think_tokens=150) is None


def test_metamath_and_orca_math_formatting_and_eval_alignment():
    tok = _WordTokenizer()
    body = " ".join(f"tok{i}" for i in range(30))

    mm_row = {
        "query": "A box holds 12 apples. How many apples in 4 boxes?",
        "response": f"{body} Multiply 12 by 4 to get 48.\nThe answer is: 48.",
    }
    mm_res = psr.format_metamath_row(mm_row, tok, min_think_tokens=15, max_think_tokens=150)
    assert mm_res is not None
    mm_rec, mm_think, _ = mm_res
    assert 15 <= mm_think <= 150
    asst = mm_rec["messages"][1]["content"]
    assert er.extract_numeric_answer(asst) == "48"
    assert er.strip_thinking(asst) == "#### 48"

    orca_row = {
        "question": "A train travels 60 km/h for 3 hours. How far does it go?",
        "answer": f"{body} Distance is 60 * 3 = 180 km.",
    }
    orca_res = psr.format_orca_math_row(orca_row, tok, min_think_tokens=15, max_think_tokens=150)
    assert orca_res is not None
    orca_rec, orca_think, _ = orca_res
    assert 15 <= orca_think <= 150
    assert er.extract_numeric_answer(orca_rec["messages"][1]["content"]) == "180"

    # Reject pre-existing <think> tags in orca
    bad_orca = {"question": "Q", "answer": f"<think>{body}</think> 5"}
    assert psr.format_orca_math_row(bad_orca, tok, min_think_tokens=15, max_think_tokens=150) is None


def test_sciq_and_smoltalk_formatting_and_filtering():
    tok = _WordTokenizer()
    support = " ".join(f"fact{i}" for i in range(25))
    sciq_row = {
        "question": "Which organelle produces ATP?",
        "support": support,
        "correct_answer": "mitochondria",
        "distractor1": "ribosome",
        "distractor2": "nucleus",
        "distractor3": "lysosome",
    }
    res = psr.format_sciq_row(sciq_row, tok, rng=random.Random(7), min_think_tokens=15, max_think_tokens=150)
    assert res is not None
    rec, think_toks, _ = res
    assert 15 <= think_toks <= 150
    asst = rec["messages"][1]["content"]
    stripped = er.strip_thinking(asst)
    assert stripped in {"(A)", "(B)", "(C)", "(D)"}
    assert psr.extract_think_block(asst) == support

    # SmolTalk general chat: clean passes, <think> leakage rejected, non-assistant tail rejected
    good_chat = {
        "messages": [
            {"role": "user", "content": "Give me a quick tip for studying."},
            {"role": "assistant", "content": "Use spaced repetition and test yourself often."},
        ]
    }
    chat_res = psr.format_smoltalk_row(good_chat, tok, source_tag="smoltalk_magpie")
    assert chat_res is not None
    assert chat_res[0]["has_think"] is False

    leak_chat = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>hmm</think> Hello!"},
        ]
    }
    assert psr.format_smoltalk_row(leak_chat, tok, source_tag="smoltalk_magpie") is None

    bad_tail = {"messages": [{"role": "user", "content": "Hello?"}]}
    assert psr.format_smoltalk_row(bad_tail, tok, source_tag="smoltalk_magpie") is None


# ---------------------------------------------------------------------------
# (b) chunked_topk_kd_loss & train_kd.py --sft-data masking / zero-NaN tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.7, 1.0, 0.0])
def test_chunked_topk_kd_loss_assistant_masking_and_all_ignored_chunks(
    temperature: float, alpha: float
):
    torch.manual_seed(0)
    B, T, D, V, K = 2, 12, 16, 64, 8
    h = torch.randn(B, T, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    topk_idx = torch.randint(0, V, (B, T, K))
    topk_logits = torch.randn(B, T, K)

    # First 8 tokens (chunk 0 with chunk_size=8) are ALL -100; remaining tokens have valid targets.
    y = torch.full((B, T), -100, dtype=torch.long)
    y[0, 8:] = torch.randint(0, V, (4,))
    y[1, 6:] = torch.randint(0, V, (6,))

    tot, kl, ce = losses.chunked_topk_kd_loss(
        h, w, topk_idx, topk_logits, targets=y, temperature=temperature, alpha=alpha, chunk_size=8
    )
    assert torch.isfinite(tot) and torch.isfinite(kl) and torch.isfinite(ce)
    tot.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    # Gradients on all masked (-100) positions must be strictly zero.
    ignored_mask = y == -100
    assert (h.grad[ignored_mask] == 0).all()

    # Perturbing teacher logits at ignored positions must not change loss or gradients.
    h2 = h.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    topk_logits2 = topk_logits.clone()
    topk_logits2[ignored_mask] = 123.0
    tot2, kl2, ce2 = losses.chunked_topk_kd_loss(
        h2, w2, topk_idx, topk_logits2, targets=y, temperature=temperature, alpha=alpha, chunk_size=8
    )
    tot2.backward()
    assert torch.allclose(tot, tot2, atol=1e-6)
    assert torch.allclose(kl, kl2, atol=1e-6)
    assert torch.allclose(ce, ce2, atol=1e-6)
    assert torch.allclose(h.grad, h2.grad, atol=1e-6)
    assert torch.allclose(w.grad, w2.grad, atol=1e-6)


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.7, 1.0, 0.0])
@pytest.mark.parametrize("t_requires_grad", [False, True])
def test_chunked_topk_kd_loss_all_ignored_microbatch_zero_nan(
    temperature: float, alpha: float, t_requires_grad: bool
):
    torch.manual_seed(1)
    B, T, D, V, K = 2, 16, 16, 64, 8
    h = torch.randn(B, T, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    topk_idx = torch.randint(0, V, (B, T, K))
    topk_logits = torch.randn(B, T, K, requires_grad=t_requires_grad)
    y_all_ignored = torch.full((B, T), -100, dtype=torch.long)

    tot, kl, ce = losses.chunked_topk_kd_loss(
        h,
        w,
        topk_idx,
        topk_logits,
        targets=y_all_ignored,
        temperature=temperature,
        alpha=alpha,
        chunk_size=8,
    )
    assert torch.isfinite(tot) and float(tot.item()) == 0.0
    assert torch.isfinite(kl) and float(kl.item()) == 0.0
    assert torch.isfinite(ce) and float(ce.item()) == 0.0
    tot.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all() and (h.grad == 0).all()
    assert w.grad is not None and torch.isfinite(w.grad).all() and (w.grad == 0).all()


def test_train_kd_sft_data_end_to_end_and_assistant_only_masking(tmp_path: Path):
    tok = _WordTokenizer(vocab_size=256)
    sft_jsonl = tmp_path / "sft_reasoning.jsonl"
    examples = [
        {
            "messages": [
                {"role": "user", "content": "What is 6 times 7? Provide #### answer."},
                {"role": "assistant", "content": "<think> 6 times 7 equals 42 </think> #### 42"},
            ],
            "source": "gsm8k",
            "has_think": True,
        },
        {
            "messages": [
                {"role": "user", "content": "Say hello briefly."},
                {"role": "assistant", "content": "Hello! How can I help you today?"},
            ],
            "source": "smoltalk_everyday",
            "has_think": False,
        },
    ]
    with sft_jsonl.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    # Verify PackedSFTStream assistant_only=True masks prompt tokens, False supervises them.
    s_masked = train_sft.PackedSFTStream(
        tok, seq_len=32, batch_size=2, jsonl_path=str(sft_jsonl), assistant_only=True
    )
    _, y_masked = s_masked.next_batch()
    s_full = train_sft.PackedSFTStream(
        tok, seq_len=32, batch_size=2, jsonl_path=str(sft_jsonl), assistant_only=False
    )
    _, y_full = s_full.next_batch()
    assert (y_masked == -100).any()
    assert (y_masked != -100).any()
    assert int((y_full != -100).sum().item()) > int((y_masked != -100).sum().item())

    # Verify CLI flag defaults
    parsed_default = train_kd.parse_args(["--sft-data", str(sft_jsonl)])
    assert parsed_default.sft_data == str(sft_jsonl)
    assert parsed_default.sft_assistant_only is True
    parsed_no_mask = train_kd.parse_args(["--sft-data", str(sft_jsonl), "--no-sft-assistant-only"])
    assert parsed_no_mask.sft_assistant_only is False

    # End-to-end 2-step CPU SFT logit-KD run
    out_dir = tmp_path / "kd_sft_run"
    args = train_kd.parse_args(
        [
            "--variant",
            "looped_50m",
            "--sft-data",
            str(sft_jsonl),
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
            "--seq-len",
            "32",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "2",
            "--top-k",
            "8",
            "--temperature",
            "2.0",
            "--alpha",
            "0.7",
            "--ce-chunk-size",
            "16",
            "--teacher-chunk-size",
            "16",
            "--optimizer",
            "adamw",
            "--lr",
            "1e-3",
            "--log-every",
            "1",
            "--eval-every",
            "0",
            "--save-every",
            "0",
            "--prefetch-batches",
            "0",
            "--check-finite-grads",
        ]
    )
    teacher = _TinyTeacher(vocab_size=256, d_model=32)
    student_overrides = {
        "vocab_size": 256,
        "dim": 32,
        "d_emb": 32,
        "d_ff": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "max_seq_len": 64,
    }
    res = train_kd.train_kd(
        args, teacher_model=teacher, student_overrides=student_overrides, tokenizer=tok
    )
    assert res["steps"] == 2
    assert len(res["loss_history"]) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in res["loss_history"])
    ckpt_path = Path(res["final_checkpoint"])
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["sft_data"] is True
    assert ckpt["sft_assistant_only"] is True


def test_run_g4_sft_kd_flags_and_syntax():
    script = REPO_ROOT / "run_g4.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    text = script.read_text(encoding="utf-8")
    assert 'USE_SFT_KD="${USE_SFT_KD:-0}"' in text
    assert "--sft-kd)" in text
    assert "--sft-data)" in text
    assert "--sft-assistant-only" in text

    help_res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--sft-kd" in help_res.stdout
    assert "--sft-data" in help_res.stdout
