"""Unit tests for the chat-40m SFT preset, slop/length filters, ChatML MC anchor, and eval_chat_smoke."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import eval_chat_smoke as ecs
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_sft
from config import ModelConfig
from model import build_model


class _SimpleTokenizer:
    IM_START = 60
    IM_END = 61
    EOT = 62
    pad_token_id = 0
    eos_token_id = 62
    unk_token_id = None

    _SPECIAL = {
        "<|endoftext|>": 62,
        "<|im_start|>": 60,
        "<|im_end|>": 61,
        "<think>": 58,
        "</think>": 59,
    }
    _REV = {v: k for k, v in _SPECIAL.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._SPECIAL.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for piece in text.split():
            if piece in self._SPECIAL:
                out.append(self._SPECIAL[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                out.append(2 + (h % 55))
        if not out and "\n" in text:
            out.append(1)
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        specials = {60, 61, 62}
        out = []
        for tid in ids:
            if skip_special_tokens and tid in specials:
                continue
            out.append(self._REV.get(int(tid), f"w{tid}"))
        return " ".join(out)


def test_chat_40m_preset_configs_and_backwards_compat():
    assert "chat-40m" in psr.SFT_PRESETS
    assert "math-100m" in psr.SFT_PRESETS
    assert "default" in psr.SFT_PRESETS

    c40 = psr.SFT_PRESETS["chat-40m"]
    assert c40["pretrain_replay_ratio"] == 0.0
    assert c40["mc_chatml"] is True
    assert c40["filter_chat_slop"] is True
    # P2-16: dead target-token constants were removed from SFT presets.
    assert "target_tokens_min" not in c40
    assert "target_tokens_max" not in c40

    # CLI defaults for chat-40m vs math-100m
    p_chat = psr.parse_args(["--preset", "chat-40m", "--no-contamination-filter"])
    assert p_chat.total_examples == 210_000
    assert p_chat.pretrain_replay_ratio == 0.0
    assert p_chat.max_chat_assistant_tokens == 256
    assert p_chat.max_think_tokens == 384
    assert p_chat.max_total_tokens == 1024

    p_math = psr.parse_args(["--preset", "math-100m", "--no-contamination-filter"])
    assert p_math.total_examples == 400_000
    assert p_math.pretrain_replay_ratio == 0.10
    assert p_math.max_chat_assistant_tokens == 512
    assert p_math.max_think_tokens == 512

    # train_sft preset defaults
    t_chat = train_sft.parse_args(["--preset", "chat-40m"])
    assert t_chat.max_tokens == 40_000_000
    assert t_chat.lr == pytest.approx(1.5e-5)
    assert t_chat.lr_schedule == "wsd"
    assert t_chat.grad_checkpoint_mode == "loop"
    assert t_chat.deep_supervision == "stochastic"
    assert t_chat.loop_schedule == "uniform"
    assert (t_chat.min_loops, t_chat.max_loops) == (4, 8)

    t_math = train_sft.parse_args(["--preset", "math-100m"])
    assert t_math.max_tokens == 100_000_000
    assert t_math.lr == pytest.approx(2e-5)
    assert t_math.loop_schedule == "curriculum"


def test_slop_and_verbose_system_filtering():
    tok = _SimpleTokenizer()

    assert psr.is_slop_chat_text("The concept of the world is a fundamental aspect of human existence.")
    assert psr.is_slop_chat_text("Certainly! Here is a comprehensive overview of greetings.")
    assert psr.is_slop_chat_text("Sure, I'd be happy to help you with that request!")
    assert psr.is_slop_chat_text("As an AI language model, I cannot feel emotions.")
    assert not psr.is_slop_chat_text("Not much, just here to help! What are you working on?")
    assert not psr.is_slop_chat_text("Gravity is the force that pulls objects with mass toward each other.")

    slop_row = {
        "messages": [
            {"role": "user", "content": "what's up"},
            {"role": "assistant", "content": "The concept of 'up' is a fundamental aspect of physics."},
        ]
    }
    # Default (filter_slop=False) allows it for backwards compat; filter_slop=True rejects it.
    assert psr.format_smoltalk_row(slop_row, tok, "test", filter_slop=False) is not None
    assert psr.format_smoltalk_row(slop_row, tok, "test", filter_slop=True) is None

    verbose_sys_row = {
        "messages": [
            {"role": "system", "content": "You are an AI assistant. You must generate a detailed and long answer."},
            {"role": "user", "content": "What is water?"},
            {"role": "assistant", "content": "Water is H2O, essential for life."},
        ]
    }
    assert psr.format_smoltalk_row(verbose_sys_row, tok, "test", filter_slop=True) is None

    clean_row = {
        "messages": [
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hey! How can I help you today?"},
        ]
    }
    res = psr.format_smoltalk_row(clean_row, tok, "smoltalk_everyday", filter_slop=True, english_only=True)
    assert res is not None
    assert res[0]["messages"][1]["content"] == "Hey! How can I help you today?"


def test_format_mc_chatml_row_and_assistant_only_masking():
    tok = _SimpleTokenizer()
    cf = rt.ContaminationFilter(ngram_size=4, overlap_threshold=0.7)
    cf.add_eval_texts(["Which planet is closest to the Sun in our solar system?"])

    # SciQ schema
    sciq_res = psr.format_mc_chatml_row(
        {"question": "What gas do plants absorb during photosynthesis?", "correct_answer": "Carbon dioxide"},
        tok,
        source_tag="mc_replay_sciq",
        contamination_filter=cf,
    )
    assert sciq_res is not None
    rec, think_toks, _ = sciq_res
    assert think_toks == 0
    assert rec["source"] == "mc_replay_sciq_chatml"
    assert rec["has_think"] is False
    assert rec["messages"][0]["role"] == "user"
    assert rec["messages"][1]["content"] == "Carbon dioxide"

    # Contaminated SciQ rejected
    assert (
        psr.format_mc_chatml_row(
            {"question": "Which planet is closest to the Sun in our solar system?", "correct_answer": "Mercury"},
            tok,
            source_tag="mc_replay_sciq",
            contamination_filter=cf,
        )
        is None
    )

    # PIQA schema
    piqa_res = psr.format_mc_chatml_row(
        {"goal": "How to boil water?", "sol1": "Put it in a pot on a hot stove.", "sol2": "Put it in the freezer.", "label": 0},
        tok,
        source_tag="mc_replay_piqa",
    )
    assert piqa_res is not None
    assert "Option A:" in piqa_res[0]["messages"][1]["content"]

    # ARC / OpenBookQA schema
    arc_res = psr.format_mc_chatml_row(
        {
            "question": "Which organ pumps blood?",
            "choices": {"label": ["A", "B"], "text": ["Heart", "Liver"]},
            "answerKey": "A",
        },
        tok,
        source_tag="mc_replay_arc_easy",
    )
    assert arc_res is not None
    assert arc_res[0]["messages"][1]["content"] == "(A) Heart"

    # Verify ChatML record encodes with assistant-only masking in train_sft
    ids, mask = train_sft.encode_sft_record(rec, tok, assistant_only=True)
    assert len(ids) == len(mask) and any(mask) and not mask[0]


def test_eval_chat_smoke_runs_on_tiny_model(tmp_path: Path):
    torch.manual_seed(0)
    cfg = ModelConfig(
        variant="looped_engram_50m",
        vocab_size=64,
        d_emb=8,
        dim=16,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=96,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        exit_weights=(0.3, 0.7),
        use_engram=True,
        engram_d_head=4,
        engram_2gram_primes=(17, 19),
        engram_3gram_primes=(23, 29),
        engram_dropout=0.0,
        engram_conv_kernel=2,
        engram_in_core=True,
        engram_core_layer_idx=0,
        use_fused_ops=False,
        ce_chunk_size=32,
    )
    model = build_model(cfg, load_canon_from_tokenizer=False)
    tok = _SimpleTokenizer()

    out_md = tmp_path / "chat_smoke.md"
    out_json = tmp_path / "chat_smoke.json"
    subset = (ecs.CHAT_SMOKE_PROMPTS[0], ecs.CHAT_SMOKE_PROMPTS[3])  # 1 single-turn + 1 multi-turn
    summary = ecs.run_chat_smoke_eval(
        model,
        tok,
        cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
        prompts=subset,
        max_new_tokens=8,
        loops=2,
        out_md=out_md,
        out_json=out_json,
    )
    assert summary["n_prompts"] == 2
    assert summary["n_turns"] == 3
    assert out_md.is_file()
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["n_turns"] == 3
    assert "what's up" in out_md.read_text(encoding="utf-8")
    assert len(ecs.CHAT_SMOKE_PROMPTS) >= 15
