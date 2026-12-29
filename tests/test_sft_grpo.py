"""Comprehensive unit and smoke tests for Stage 3 SFT v2 and Stage 4 GRPO RL."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import eval_reasoning as er
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo
import train_sft
from config import ModelConfig
from model import LoopedTransformer


class _TinyTokenizer:
    """Deterministic round-trip tokenizer for offline SFT v2 & GRPO CPU tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = None
        self._tok2id: dict[str, int] = {
            "<|endoftext|>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "\n": 6,
            "####": 7,
            "True": 8,
            "False": 9,
            "Yes": 10,
            "No": 11,
            "(A)": 12,
            "(B)": 13,
            "(C)": 14,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split():
            if piece in self._tok2id:
                ids.append(self._tok2id[piece])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                tid = 16 + (h % (self.vocab_size - 16))
                self._id2tok.setdefault(tid, piece)
                ids.append(tid)
        if not ids and "\n" in text:
            ids.append(6)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special = {0, 1, 2, 3}
        out = []
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            out.append(self._id2tok.get(int(tid), f"t{tid}"))
        return " ".join(out)


def _tiny_looped_cfg(use_engram: bool = True, **overrides) -> ModelConfig:
    base = dict(
        variant="looped_engram_50m" if use_engram else "looped_50m",
        vocab_size=256,
        d_emb=16,
        dim=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=256,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        use_engram=use_engram,
        engram_d_head=4,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(61, 67),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=0,
        use_fused_ops=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# 1. Stage 3 SFT v2: Synthetic Generators, Formatting, Masking & Loop Schedule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", rt.SYNTHETIC_TASK_FAMILIES)
@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_synthetic_reasoning_generators_exact_eval_alignment(family: str, difficulty: str):
    rng = random.Random(101)
    for _ in range(5):
        ex = rt.generate_verifiable_example(rng, family=family, difficulty=difficulty)
        rec = ex.to_sft_record()
        asst = rec["messages"][1]["content"]
        assert asst.startswith("<think>\n")
        assert "\n</think>\n" in asst

        pred = er.extract_answer(ex.eval_task, asst, ex.options)
        assert er.is_correct(ex.eval_task, pred, ex.target), (
            f"Mismatch for {family}/{difficulty}: pred={pred!r} target={ex.target!r}"
        )
        rb = rt.score_grpo_response(ex.eval_task, asst, ex.target, options=ex.options)
        assert rb.correct is True
        assert rb.format_ok is True
        assert rb.loop_detected is False
        assert rb.unclosed_think is False
        assert rb.total > 0.9


def test_sft_v2_offline_build_long_think_and_assistant_masking(tmp_path: Path):
    tok = _TinyTokenizer(vocab_size=256)
    out_jsonl = tmp_path / "sft_v2_synth.jsonl"
    stats = psr.build_sft_reasoning_dataset(
        out_path=out_jsonl,
        total_examples=30,
        min_think_tokens=10,
        max_think_tokens=1024,
        shuffle_buffer_size=8,
        seed=7,
        offline_synth_only=True,
        disable_contamination_filter=True,
        tokenizer=tok,
    )
    assert stats["total_examples"] == 30
    assert stats["reasoning_examples"] == 30
    assert stats["think_token_stats"]["max"] <= 1024
    # All 5 synthetic skill families should be represented
    for fam in rt.SYNTHETIC_TASK_FAMILIES:
        assert stats["source_counts"].get(f"synth_{fam}", 0) > 0

    # Verify PackedSFTStream masks user prompts/headers (-100) and supervises assistant turns
    stream = train_sft.PackedSFTStream(
        tok, seq_len=128, batch_size=2, jsonl_path=str(out_jsonl), assistant_only=True
    )
    x, y = stream.next_batch()
    assert x.shape == (2, 128) and y.shape == (2, 128)
    assert bool((y == -100).any())
    assert bool((y != -100).any())
    # First token of a fresh conversation is never supervised
    assert int(y[0, 0].item()) == -100


def test_sft_v2_svamp_row_and_loop_schedules():
    tok = _TinyTokenizer(vocab_size=256)
    row = {
        "Body": "A farmer has 24 sheep and buys 13 more.",
        "Question": "How many sheep does the farmer have now?",
        "Equation": "(24 + 13)",
        "Answer": "37.0",
    }
    res = psr.format_svamp_row(row, tok, min_think_tokens=5, max_think_tokens=1024)
    assert res is not None
    rec, think_toks, _ = res
    assert rec["source"] == "svamp_train"
    assert er.extract_numeric_answer(rec["messages"][1]["content"]) == "37"
    assert think_toks >= 5

    # Loop schedules
    random.seed(0)
    for sched in ("uniform", "high_weighted", "curriculum"):
        vals = [train_sft._sample_step_loops(4, 8, s, 100, schedule=sched) for s in range(1, 101)]
        assert all(4 <= v <= 8 for v in vals)
    # High-weighted should bias toward higher R on average
    random.seed(0)
    hw_mean = sum(train_sft._sample_step_loops(4, 8, s, 200, "high_weighted") for s in range(1, 201)) / 200.0
    assert hw_mean > 6.0

    # SFT v2 CLI flags preserve B5 defaults + expose new options
    args = train_sft.parse_args(["--grad-checkpoint-mode", "loop", "--loop-schedule", "curriculum", "--keep-decay-ckpts"])
    assert args.engram_lr_mult == 0.0
    assert args.grad_checkpoint_mode == "loop"
    assert args.loop_schedule == "curriculum"
    assert args.keep_decay_ckpts is True
    assert args.wsd_decay_shape == "linear"


# ---------------------------------------------------------------------------
# 2. Strict Zero-Contamination Filter
# ---------------------------------------------------------------------------


def test_contamination_filter_exact_ngram_and_cache_dir(tmp_path: Path):
    eval_q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?"
    cache_rows = [
        {"task": "gsm8k", "item_id": "gsm8k-0", "prompt": eval_q, "target": "72", "options": {}}
    ]
    (tmp_path / "gsm8k.json").write_text(json.dumps(cache_rows), encoding="utf-8")

    cf = rt.ContaminationFilter(ngram_size=6, overlap_threshold=0.70)
    assert cf.load_eval_cache_dir(tmp_path) == 1

    # Exact match (different case/punctuation) -> contaminated
    assert cf.is_contaminated(eval_q.upper().replace(",", "")) is True
    # Near-duplicate paraphrase -> contaminated
    paraphrase = "Natalia sold clips to 48 of her friends in April and then she sold half as many clips in May. How many clips did Natalia sell in total?"
    assert cf.is_contaminated(paraphrase) is True
    # Unrelated problem -> clean
    assert cf.is_contaminated("A baker made 15 pies and sold 9. How many remain?") is False

    # Confirm prepare_sft_reasoning formatters reject contaminated rows
    tok = _TinyTokenizer(vocab_size=256)
    gsm_row = {
        "question": eval_q,
        "answer": "48 / 2 = 24. 48 + 24 = 72. " + " ".join(f"w{i}" for i in range(20)) + "\n#### 72",
    }
    assert psr.format_gsm8k_row(gsm_row, tok, contamination_filter=cf) is None

    # Confirm GRPO prompt pool rejects contaminated JSONL rows
    p_jsonl = tmp_path / "prompts.jsonl"
    p_jsonl.write_text(
        json.dumps({"question": eval_q, "target": "72", "eval_task": "gsm8k"}) + "\n"
        + json.dumps({"question": "What is 14 + 29?", "target": "43", "eval_task": "gsm8k"}) + "\n",
        encoding="utf-8",
    )
    pool = train_grpo.VerifiablePromptPool(
        prompt_jsonl=str(p_jsonl), contamination_filter=cf, seed=1
    )
    assert len(pool.jsonl_prompts) == 1
    assert "14 + 29" in pool.jsonl_prompts[0].prompt


# ---------------------------------------------------------------------------
# 3. Verifiable GRPO Reward, Anti-Loop, Anti-Truncation & Adaptive Length
# ---------------------------------------------------------------------------


def test_grpo_reward_correctness_format_adaptive_length_and_anti_loop():
    # Concise correct math response (<= 200 think tokens): full 1.0 + 0.15 = 1.15
    concise = "<think>\nAdd 12 and 30 to get 42.\n</think>\n#### 42"
    rb_concise = rt.score_grpo_response(
        "gsm8k", concise, "42", think_token_count=120, soft_think_tokens=200, max_think_tokens=1024
    )
    assert rb_concise.correct is True
    assert rb_concise.format_ok is True
    assert math.isclose(rb_concise.length_penalty, 0.0, abs_tol=1e-9)
    assert math.isclose(rb_concise.total, 1.15, rel_tol=1e-6)

    # Longer correct response (612 think tokens): smoothly penalized, still strongly positive
    rb_mid = rt.score_grpo_response(
        "gsm8k", concise, "42", think_token_count=612, soft_think_tokens=200, max_think_tokens=1024
    )
    rb_max = rt.score_grpo_response(
        "gsm8k", concise, "42", think_token_count=1024, soft_think_tokens=200, max_think_tokens=1024
    )
    assert rb_concise.total > rb_mid.total > rb_max.total
    assert rb_max.total == pytest.approx(1.0, abs=1e-9)

    # Wrong answer with valid format gets format bonus only (0.15)
    wrong_fmt = "<think>\nMaybe 41.\n</think>\n#### 41"
    rb_wrong = rt.score_grpo_response("gsm8k", wrong_fmt, "42")
    assert rb_wrong.correct is False
    assert rb_wrong.format_ok is True
    assert math.isclose(rb_wrong.total, 0.15, rel_tol=1e-6)

    # Anti-truncation guard: unclosed <think> gets negative penalty (-0.5)
    unclosed = "<think>\nStep 1: 12 + 30 = 42, let me keep thinking forever..."
    rb_unclosed = rt.score_grpo_response("gsm8k", unclosed, "42", loop_penalty_value=-0.5)
    assert rb_unclosed.unclosed_think is True
    assert rb_unclosed.correct is False
    assert math.isclose(rb_unclosed.total, -0.5, rel_tol=1e-6)

    # Anti-loop guard: repeated n-gram loop gets negative penalty even if answer is at the end
    looping_body = " ".join(["let us check the next step again"] * 8)
    looping_resp = f"<think>\n{looping_body}\n</think>\n#### 42"
    assert rt.detect_repetition_loop(looping_resp) is True
    rb_loop = rt.score_grpo_response("gsm8k", looping_resp, "42", loop_penalty_value=-0.5)
    assert rb_loop.loop_detected is True
    assert rb_loop.correct is False
    assert math.isclose(rb_loop.total, -0.5, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. GRPO Advantages, Clipped Surrogate Gradients, Chunked Logprobs & KV Rollouts
# ---------------------------------------------------------------------------


def test_group_advantages_and_clipped_grpo_loss_gradients():
    # Zero-variance group -> all zeros (no NaN / division by zero)
    assert train_grpo.compute_group_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]

    # Mixed group -> zero mean, unit std
    advs = train_grpo.compute_group_advantages([1.15, 0.15, -0.5, 1.15])
    assert abs(sum(advs)) < 1e-5
    assert advs[0] > 0.0 and advs[2] < 0.0

    # Clipped surrogate gradient check:
    # When adv > 0 and ratio > 1 + clip_eps, min(surr1, surr2) picks the clamped branch -> zero pg grad!
    old_lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    new_lp_clipped = torch.tensor([-0.5, -0.5, -0.5], dtype=torch.float32, requires_grad=True)  # exp(0.5) = 1.65 > 1.2
    loss_c, kl_c, clip_f = train_grpo.compute_grpo_token_loss(
        new_lp_clipped, old_lp, advantage=1.0, ref_logp=None, clip_eps=0.2, kl_coef=0.0
    )
    assert float(clip_f.item()) == pytest.approx(1.0)
    assert float(kl_c.item()) == 0.0
    loss_c.backward()
    assert torch.allclose(new_lp_clipped.grad, torch.zeros_like(new_lp_clipped))

    # Unclipped + KL active: non-zero finite gradient, KL >= 0, KL == 0 when new_lp == ref_lp
    new_lp = torch.tensor([-1.05, -0.95, -1.0], dtype=torch.float32, requires_grad=True)
    ref_lp = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)
    loss_u, kl_u, _ = train_grpo.compute_grpo_token_loss(
        new_lp, old_lp, advantage=1.0, ref_logp=ref_lp, clip_eps=0.2, kl_coef=0.05
    )
    assert float(kl_u.item()) > 0.0
    loss_u.backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()
    assert float(new_lp.grad.abs().sum().item()) > 0.0

    _, kl_zero, _ = train_grpo.compute_grpo_token_loss(
        ref_lp.clone(), old_lp, advantage=0.0, ref_logp=ref_lp, clip_eps=0.2, kl_coef=0.05
    )
    assert abs(float(kl_zero.item())) < 1e-7


@pytest.mark.parametrize("vocab_bias", [False, True])
def test_chunked_completion_logprobs_matches_full_logits(vocab_bias: bool):
    torch.manual_seed(11)
    cfg = _tiny_looped_cfg(use_engram=True, vocab_bias=vocab_bias)
    model = LoopedTransformer(cfg).eval()
    if vocab_bias:
        with torch.no_grad():
            model.vocab_bias.normal_(0.0, 0.1)

    prompt_ids = [2, 20, 21, 22, 3]
    comp_ids = [4, 30, 31, 32, 5, 7, 33, 3]
    full_ids = prompt_ids + comp_ids
    x = torch.tensor(full_ids[:-1], dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        full_logits = model(x, num_loops=3, return_logits=True).logits[0].float()
        full_lp = F.log_softmax(full_logits, dim=-1)
        p_len = len(prompt_ids)
        expected = torch.stack(
            [full_lp[p_len - 1 + i, tok] for i, tok in enumerate(comp_ids)]
        )
        got = train_grpo.compute_completion_logprobs(
            model, prompt_ids, comp_ids, num_loops=3, logprob_chunk_size=3
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_generate_rollouts_batch_kv_cache_and_stop_token():
    torch.manual_seed(5)
    tok = _TinyTokenizer(vocab_size=256)
    cfg = _tiny_looped_cfg(use_engram=True)
    model = LoopedTransformer(cfg).eval()

    prompt = [2, 20, 21, 3, 2, 25]
    gen = torch.Generator(device="cpu").manual_seed(123)
    comps = train_grpo.generate_rollouts_batch(
        model,
        tok,
        [prompt, prompt, prompt],
        max_new_tokens=10,
        max_seq_len=64,
        num_loops=2,
        temperature=0.8,
        top_p=0.95,
        device=torch.device("cpu"),
        generator=gen,
    )
    assert len(comps) == 3
    for c in comps:
        assert 1 <= len(c) <= 10


# ---------------------------------------------------------------------------
# 5. End-to-End Tiny-Model CPU Smoke Test of train_grpo.py + Resume
# ---------------------------------------------------------------------------


def test_train_grpo_cpu_smoke_engram_frozen_and_resume(tmp_path: Path):
    tok = _TinyTokenizer(vocab_size=256)
    out_dir = tmp_path / "grpo_smoke"
    model_overrides = {
        "vocab_size": 256,
        "d_emb": 16,
        "dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 64,
        "max_seq_len": 160,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "engram_d_head": 4,
        "engram_2gram_primes": (53, 59),
        "engram_3gram_primes": (61, 67),
        "engram_core_layer_idx": 0,
    }

    # Save a tiny starting SFT checkpoint first so we verify ckpt loading & frozen Engram
    init_cfg = _tiny_looped_cfg(use_engram=True, **{k: v for k, v in model_overrides.items() if k != "vocab_size"})
    init_model = LoopedTransformer(init_cfg)
    init_engram_w = init_model.engram_table.table.weight.detach().clone()
    init_ckpt = tmp_path / "sft_init.pt"
    torch.save(
        {
            "config": init_cfg.to_dict(),
            "model_state_dict": init_model.state_dict(),
            "step": 0,
            "tokens_seen": 0,
        },
        init_ckpt,
    )

    args = train_grpo.parse_args(
        [
            "--ckpt", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "2",
            "--prompts-per-step", "2",
            "--group-size", "2",
            "--rollout-batch-size", "4",
            "--max-new-tokens", "12",
            "--max-seq-len", "160",
            "--min-loops", "2",
            "--max-loops", "3",
            "--kl-coef", "0.02",
            "--engram-lr-mult", "0.0",
            "--grad-checkpoint-mode", "loop",
            "--logprob-chunk-size", "8",
            "--log-every", "1",
            "--eval-every", "2",
            "--eval-samples", "2",
            "--save-every", "2",
            "--lr", "1e-4",
        ]
    )
    res1 = train_grpo.train_grpo(args, tokenizer=tok)
    assert res1["steps"] == 2
    assert len(res1["reward_history"]) == 2
    assert len(res1["eval_history"]) == 1
    assert (out_dir / "metrics_grpo.jsonl").is_file()
    assert (out_dir / "ckpt_final.pt").is_file()

    # Verify Engram weights stayed strictly frozen (engram_lr_mult == 0.0)
    saved = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert torch.equal(saved["model_state_dict"]["engram_table.table.weight"], init_engram_w)

    # Resume with --resume auto to step 3
    args_resume = train_grpo.parse_args(
        [
            "--ckpt", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--resume", "auto",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--max-steps", "3",
            "--prompts-per-step", "1",
            "--group-size", "2",
            "--rollout-batch-size", "2",
            "--max-new-tokens", "8",
            "--max-seq-len", "160",
            "--kl-coef", "0.02",
            "--engram-lr-mult", "0.0",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
        ]
    )
    res2 = train_grpo.train_grpo(args_resume, tokenizer=tok)
    assert res2["steps"] == 3
    saved2 = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert saved2["step"] == 3
    assert torch.equal(saved2["model_state_dict"]["engram_table.table.weight"], init_engram_w)
