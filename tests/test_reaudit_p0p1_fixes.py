"""Regression tests for all 2 P0 and 6 P1 fixes identified by le50m-reaudit."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as cfg_mod
import eval_reasoning as er
import extract_teacher_logits as etl
import model as model_mod
import optim as optim_mod
import prepare_sft_reasoning as psr
import reasoning_tasks as rt
import train_grpo as grpo_mod
import train_sft as sft_mod


class _SimpleWordTok:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._tok2id: dict[str, int] = {
            "<|endoftext|>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "\n": 6,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            tid = 7 + (len(self._tok2id) % max(1, self.vocab_size - 8))
            self._tok2id[tok] = tid
            self._id2tok[tid] = tok
        return self._tok2id[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for chunk in text.replace("\n", " \n ").split(" "):
            if chunk:
                ids.append(self._intern(chunk))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._id2tok.get(int(i), f"t{i}") for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, 0)


# ---------------------------------------------------------------------------
# P0 #1: SFT/GRPO contamination leak on wrapped eval rows & <8-word prompts
# ---------------------------------------------------------------------------


def test_p0_contamination_filter_wrapped_and_short_eval_rows(tmp_path: Path):
    """100% catch rate on wrapped eval_reasoning.py rows including <8-word bbh_bool & short math."""
    short_bool_qs = [
        "not ( True ) and ( False )",
        "True or not False",
        "False and ( True or False )",
        "not ( False or True ) and True",
        "( True and False ) or not False",
    ]
    short_math_qs = [
        "What is 14 + 27?",
        "John has 5 apples and buys 3 more.",
        "Calculate 12 * 9.",
        "Mary had 20 books and gave away 6.",
    ]
    long_gsm8k_q = (
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
        "clips in May. How many clips did Natalia sell altogether in April and May?"
    )
    nav_q = (
        "If you follow these instructions, do you return to the starting point? "
        "Always face forward. Take 2 steps right. Take 2 steps left."
    )
    track_q = (
        "Alice, Bob, and Claire are playing a game. At the start, Alice has the red ball, "
        "Bob has the blue ball, and Claire has the green ball. Alice and Bob swap. "
        "Who has the red ball?\nOptions:\n(A) Alice\n(B) Bob\n(C) Claire"
    )

    bbh_bool_rows = [
        {
            "task": "bbh_bool",
            "item_id": f"bbh_bool-{i}",
            "prompt": er.format_task_prompt("bbh_bool", q),
            "target": "False",
            "options": {},
        }
        for i, q in enumerate(short_bool_qs)
    ]
    svamp_rows = [
        {
            "task": "svamp",
            "item_id": f"svamp-{i}",
            "prompt": er.format_task_prompt("svamp", q),
            "target": "41",
            "options": {},
        }
        for i, q in enumerate(short_math_qs)
    ]
    other_rows = [
        {
            "task": "gsm8k",
            "item_id": "gsm8k-0",
            "prompt": er.format_task_prompt("gsm8k", long_gsm8k_q),
            "target": "72",
            "options": {},
        },
        {
            "task": "bbh_nav",
            "item_id": "bbh_nav-0",
            "prompt": er.format_task_prompt("bbh_nav", nav_q),
            "target": "Yes",
            "options": {},
        },
        {
            "task": "bbh_track3",
            "item_id": "bbh_track3-0",
            "prompt": er.format_task_prompt("bbh_track3", track_q),
            "target": "(B)",
            "options": {"A": "Alice", "B": "Bob", "C": "Claire"},
        },
    ]

    (tmp_path / "bbh_bool.json").write_text(json.dumps(bbh_bool_rows), encoding="utf-8")
    (tmp_path / "svamp.json").write_text(json.dumps(svamp_rows), encoding="utf-8")
    (tmp_path / "other.json").write_text(json.dumps(other_rows), encoding="utf-8")

    cf = rt.ContaminationFilter()
    loaded = cf.load_eval_cache_dir(tmp_path)
    expected_total = len(short_bool_qs) + len(short_math_qs) + len(other_rows)
    assert loaded == expected_total

    # 100% catch rate on unwrapped raw questions AND wrapped prompts AND alt-prefixed short prompts
    all_raw = short_bool_qs + short_math_qs + [long_gsm8k_q, nav_q, track_q]
    for q in all_raw:
        assert cf.is_contaminated(q) is True, f"Unwrapped eval prompt leaked: {q!r}"

    for row in bbh_bool_rows + svamp_rows + other_rows:
        assert cf.is_contaminated(row["prompt"]) is True

    # Alt-prefixed short prompts must also be caught via <8-word substring fallback
    assert cf.is_contaminated("Evaluate: not ( True ) and ( False )") is True
    assert cf.is_contaminated("Question: What is 14 + 27?") is True

    # Unrelated prompts (including different short boolean expressions) must NOT false-positive
    clean_prompts = [
        "not ( False ) and ( True )",
        "True and ( False or False )",
        "What is 99 + 101?",
        "A baker made 15 pies and sold 9. How many remain?",
    ]
    for cp in clean_prompts:
        assert cf.is_contaminated(cp) is False, f"False positive on clean prompt: {cp!r}"


# ---------------------------------------------------------------------------
# P0 #2: SFT v2 fourier_film crash + missing CLI variants in train_sft & train_grpo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant",
    ["looped_engram_50m_v15", "looped_engram_100m_v2b", "looped_engram_100m_v2c"],
)
def test_p0_cli_variants_supported_in_sft_and_grpo(variant: str):
    sft_args = sft_mod.parse_args(["--variant", variant])
    grpo_args = grpo_mod.parse_args(["--variant", variant])
    assert sft_args.variant == variant
    assert grpo_args.variant == variant


def test_p0_sft_v2_fourier_film_loop_expansion_no_crash(tmp_path: Path):
    """train_sft must not crash on v2 fourier_film models (loop_step_emb is None) when loop_max > prev_max_trained."""
    cfg = cfg_mod.looped_engram_100m_v2c(
        vocab_size=256,
        dim=64,
        d_emb=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=6,
        max_trained_loops=2,
        max_seq_len=64,
        engram_d_head=16,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=0,
    )
    assert cfg.step_cond_type == "fourier_film"
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    assert m.loop_step_emb is None

    ckpt_path = tmp_path / "v2c_init.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": m.state_dict()}, ckpt_path)

    sft_jsonl = tmp_path / "sft.jsonl"
    rec = {
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "<think>\n2 + 2 = 4.\n</think>\n#### 4"},
        ],
        "source": "synth_arithmetic",
    }
    sft_jsonl.write_text("\n".join(json.dumps(rec) for _ in range(8)) + "\n", encoding="utf-8")

    out_dir = tmp_path / "sft_out"
    args = sft_mod.parse_args(
        [
            "--ckpt",
            str(ckpt_path),
            "--variant",
            "looped_engram_100m_v2c",
            "--sft-data",
            str(sft_jsonl),
            "--out-dir",
            str(out_dir),
            "--seq-len",
            "32",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--min-loops",
            "2",
            "--max-loops",
            "4",
            "--no-compile",
            "--engram-lr-mult",
            "0.0",
        ]
    )
    summary = sft_mod.train_sft(args, tokenizer=_SimpleWordTok(vocab_size=256))
    assert summary["steps"] == 1


# ---------------------------------------------------------------------------
# P1 #3: GRPO vocab-chunk checkpointing gradient parity
# ---------------------------------------------------------------------------


def test_p1_grpo_vocab_chunk_checkpoint_gradient_parity(monkeypatch):
    """Chunked logprob projection uses checkpoint(use_reentrant=False) under grad and matches unchunked grads."""
    torch.manual_seed(0)
    cfg = cfg_mod.get_preset_config(
        "looped_engram_50m",
        vocab_size=128,
        dim=48,
        d_emb=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        engram_d_head=12,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=0,
        engram_dropout=0.0,
    )
    m_chunk = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    m_ref = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    m_ref.load_state_dict(m_chunk.state_dict())

    prompt_ids = [2, 10, 11, 12, 13]
    comp_ids = [14, 15, 16, 17, 18, 19, 20, 21, 22]

    ckpt_calls = {"count": 0}
    orig_ckpt = torch.utils.checkpoint.checkpoint

    def _spy_ckpt(fn, *args, **kwargs):
        ckpt_calls["count"] += 1
        assert kwargs.get("use_reentrant") is False
        return orig_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _spy_ckpt)

    # Under no_grad: checkpoint must NOT be called
    with torch.no_grad():
        lp_nograd = grpo_mod.compute_completion_logprobs(
            m_chunk, prompt_ids, comp_ids, num_loops=2, logprob_chunk_size=3
        )
    assert ckpt_calls["count"] == 0

    # Under grad: checkpoint MUST be called once per chunk (ceil(9/3) == 3)
    lp_chunk = grpo_mod.compute_completion_logprobs(
        m_chunk, prompt_ids, comp_ids, num_loops=2, logprob_chunk_size=3
    )
    assert ckpt_calls["count"] == 3
    assert torch.allclose(lp_chunk.detach(), lp_nograd, atol=1e-5)

    lp_chunk.sum().backward()

    # Reference direct full-logits forward + backward
    x = torch.tensor((prompt_ids + comp_ids)[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(comp_ids, dtype=torch.long)
    out_ref = m_ref(x, num_loops=2)
    logits_comp = out_ref.logits[0, len(prompt_ids) - 1 :, :].float()
    lp_ref = logits_comp.gather(-1, y.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits_comp, dim=-1)
    assert torch.allclose(lp_chunk.detach(), lp_ref.detach(), atol=1e-5)
    lp_ref.sum().backward()

    for (n1, p1), (n2, p2) in zip(m_chunk.named_parameters(), m_ref.named_parameters()):
        assert n1 == n2
        if p2.grad is None:
            assert p1.grad is None
        else:
            assert p1.grad is not None, f"Missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch for {n1}"


# ---------------------------------------------------------------------------
# P1 #4: Frozen Engram VRAM waste (requires_grad=False when engram_lr_mult == 0.0)
# ---------------------------------------------------------------------------


def test_p1_sft_freezes_engram_table_when_lr_mult_zero(tmp_path: Path):
    """When engram_lr_mult == 0.0, engram_table params must have requires_grad=False and no optimizer group."""
    cfg = cfg_mod.get_preset_config(
        "looped_engram_50m",
        vocab_size=128,
        dim=48,
        d_emb=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        engram_d_head=12,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=0,
    )
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    assert m.engram_table is not None
    assert all(p.requires_grad for p in m.engram_table.parameters())

    # Simulate the exact train_sft freeze guard before build_optimizer
    for p in m.engram_table.parameters():
        p.requires_grad_(False)
    opt = optim_mod.build_optimizer(m, optimizer_name="adamw", lr=1e-4, engram_lr_mult=0.0)
    group_names = [g.get("name") for g in opt.param_groups]
    assert "engram_tables" not in group_names

    # Backward + step must allocate zero grad and zero optimizer state for engram_table
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    out = m(x, targets=y, num_loops=2)
    out.loss.backward()
    opt.step()
    for p in m.engram_table.parameters():
        assert p.grad is None
        assert len(opt.state[p]) == 0


# ---------------------------------------------------------------------------
# P1 #5: GRPO reward-hacking bypasses (char loop, BPE think count, numeric format)
# ---------------------------------------------------------------------------


def test_p1_grpo_reward_hacking_bypasses():
    # 1. Character-level / no-space / single-line repetition loops must be caught
    assert rt.detect_repetition_loop("a" * 30) is True
    assert rt.detect_repetition_loop("abc" * 15) is True
    assert rt.detect_repetition_loop("1+1=2;" * 8) is True
    assert rt.detect_repetition_loop("x1y2z3w4_a1b2c3d4_" * 6) is True
    assert rt.detect_repetition_loop("<think>wait,wait,wait,wait,wait,wait,</think>\n#### 4") is True

    # Zero false positives on 150 legitimate synthetic traces across all 5 families & 3 difficulties
    rng = random.Random(1234)
    for fam in rt.SYNTHETIC_TASK_FAMILIES:
        for diff in ("easy", "medium", "hard"):
            for _ in range(10):
                ex = rt.generate_verifiable_example(rng, family=fam, difficulty=diff)
                resp = f"<think>\n{ex.think}\n</think>\n{ex.final_answer}"
                assert rt.detect_repetition_loop(resp) is False, f"False positive on {fam}/{diff}"

    # 2. Numeric format bonus requires normalize_number(...) is not None
    bad_fmt = rt.score_grpo_response("gsm8k", "<think>\nStep 1: think.\n</think>\n#### banana", "42")
    assert bad_fmt.format_ok is False
    assert bad_fmt.format_reward == 0.0
    assert bad_fmt.total == 0.0

    good_fmt = rt.score_grpo_response("gsm8k", "<think>\nStep 1: 40 + 2 = 42.\n</think>\n#### 42", "42")
    assert good_fmt.format_ok is True
    assert good_fmt.format_reward == pytest.approx(0.15)
    assert good_fmt.total == pytest.approx(1.15)

    # 3. train_grpo passes actual BPE think_token_count (not whitespace count)
    class _CharBPETok:
        """Tokenizer where each character is 1 BPE token (so a 250-char no-space word = 250 tokens)."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) % 256 for c in text]

    # Single whitespace-less 250-char string (non-repeating so it's not a loop)
    inner = "".join(chr(ord("a") + ((i * 7 + (i // 13)) % 26)) + str(i % 10) for i in range(125))
    resp = f"<think>\n{inner}\n</think>\n#### 42"
    assert len(inner.split()) == 1  # whitespace count would be 1 (no penalty!)
    bpe_toks = grpo_mod._count_think_bpe_tokens(_CharBPETok(), resp)
    assert bpe_toks == len(inner) == 250
    rb = rt.score_grpo_response(
        "gsm8k",
        resp,
        "42",
        think_token_count=bpe_toks,
        soft_think_tokens=200,
        max_think_tokens=300,
        max_length_penalty=0.15,
    )
    assert rb.think_tokens == 250
    assert rb.length_penalty == pytest.approx(0.075, abs=1e-4)


# ---------------------------------------------------------------------------
# P1 #6: SFT dataset quota headroom, strict Orca-Math target, 0-row os.replace guard
# ---------------------------------------------------------------------------


def test_p1_orca_math_strict_target_validation():
    tok = _SimpleWordTok()
    body = " ".join(f"step{i}" for i in range(20))

    # Valid clean numeric targets
    valid_cases = [
        (f"{body} Distance is 60 * 3 = 180 km.", "180"),
        (f"{body} Therefore, the answer is 42.", "42"),
        (f"{body}\n#### 99", "99"),
        (f"{body} Thus \\boxed{{12.5}}.", "12.5"),
    ]
    for ans_text, expected in valid_cases:
        res = psr.format_orca_math_row({"question": "Q?", "answer": ans_text}, tok, min_think_tokens=10)
        assert res is not None, f"Should accept valid Orca-Math row: {ans_text!r}"
        assert er.extract_numeric_answer(res[0]["messages"][1]["content"]) == expected

    # Ambiguous fractions, ratios, self-checks, and multi-number endings must be rejected
    bad_cases = [
        f"{body} Therefore, the fraction is 3/4.",
        f"{body} So the answer is \\frac{{3}}{{4}}.",
        f"{body} The ratio of boys to girls is 3:4.",
        f"{body} So x = 15. Let's check: 15 + 5 = 20.",
        f"{body} Verify: 4 * 5 = 20.",
        f"{body} Therefore, Alice has 5 apples and Bob has 7 oranges.",
    ]
    for ans_text in bad_cases:
        res = psr.format_orca_math_row({"question": "Q?", "answer": ans_text}, tok, min_think_tokens=10)
        assert res is None, f"Should reject ambiguous Orca-Math row: {ans_text!r}"


def test_p1_round_robin_pool_enforces_primary_quotas_before_backfill():
    def _gen(tag: str, n: int):
        for i in range(n):
            yield ({"source": tag, "i": i}, 10, 20)

    # Case 1: All primary sources meet their quotas -> backfill headroom MUST NOT steal from synth/magpie
    pool_full = [
        ("synth_reasoning", _gen("synth_reasoning", 35), 35),
        ("gsm8k", _gen("gsm8k", 15), 15),
        ("metamath", _gen("metamath", 25 + 30), 25),
        ("orca_math", _gen("orca_math", 25 + 30), 25),
    ]
    items = list(psr._round_robin_pool(pool_full, cap=100))
    counts = Counter(rec["source"] for rec, _, _ in items)
    assert len(items) == 100
    assert counts["synth_reasoning"] == 35
    assert counts["gsm8k"] == 15
    assert counts["metamath"] == 25
    assert counts["orca_math"] == 25

    # Case 2: Chat 75/25 split with +5000 headroom on both
    chat_pool = [
        ("smoltalk_magpie", _gen("smoltalk_magpie", 75 + 50), 75),
        ("smoltalk_openhermes", _gen("smoltalk_openhermes", 25 + 50), 25),
    ]
    chat_items = list(psr._round_robin_pool(chat_pool, cap=100))
    chat_counts = Counter(rec["source"] for rec, _, _ in chat_items)
    assert chat_counts["smoltalk_magpie"] == 75
    assert chat_counts["smoltalk_openhermes"] == 25

    # Case 3: Shortfall in gsm8k (only 5 instead of 15) -> synth still gets 35, backfill fills remaining 10
    pool_shortfall = [
        ("synth_reasoning", _gen("synth_reasoning", 35), 35),
        ("gsm8k", _gen("gsm8k", 5), 15),
        ("metamath", _gen("metamath", 25 + 30), 25),
        ("orca_math", _gen("orca_math", 25 + 30), 25),
    ]
    items_sf = list(psr._round_robin_pool(pool_shortfall, cap=100))
    counts_sf = Counter(rec["source"] for rec, _, _ in items_sf)
    assert len(items_sf) == 100
    assert counts_sf["synth_reasoning"] == 35
    assert counts_sf["gsm8k"] == 5
    assert counts_sf["metamath"] + counts_sf["orca_math"] == 60


def test_p1_prepare_sft_zero_rows_preserves_existing_file(tmp_path: Path):
    out_path = tmp_path / "existing.jsonl"
    sentinel = '{"sentinel": true}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    stats = psr.build_sft_reasoning_dataset(
        out_path=out_path,
        total_examples=0,
        offline_synth_only=True,
        disable_contamination_filter=True,
        tokenizer=_SimpleWordTok(),
    )
    assert stats["total_examples"] == 0
    assert out_path.read_text(encoding="utf-8") == sentinel


# ---------------------------------------------------------------------------
# P1 #7: Cached EOT 3-gram bleed exact parity with uncached forward
# ---------------------------------------------------------------------------


def test_p1_engram_v2_cached_eot_no_3gram_bleed():
    """Cached EngramTableV2 forward across EOT chunk boundaries must match uncached forward exactly."""
    torch.manual_seed(7)
    eot_id = 3
    cfg = cfg_mod.looped_engram_100m_v2c(
        vocab_size=128,
        dim=48,
        d_emb=48,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        max_seq_len=64,
        engram_d_head=12,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_core_layer_idx=0,
    )
    m = model_mod.build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()

    # Sequence with EOT at multiple chunk boundaries:
    # chunk1=[10, 11, EOT], chunk2=[20, 21, 22], chunk3=[EOT], chunk4=[30, EOT, 31], chunk5=[32, 33]
    chunks_list = [
        [10, 11, eot_id],
        [20, 21, 22],
        [eot_id],
        [30, eot_id, 31],
        [32, 33],
    ]
    full_ids = torch.tensor([[t for ch in chunks_list for t in ch]], dtype=torch.long)

    with torch.no_grad():
        uncached_e = model_mod._engram_table_forward_with_cache(
            m.engram_table, full_ids, cache=None, eot_token_id=eot_id
        )
        cache = model_mod.LoopedKVCache()
        cached_parts = []
        for ch in chunks_list:
            ch_t = torch.tensor([ch], dtype=torch.long)
            cached_parts.append(
                model_mod._engram_table_forward_with_cache(
                    m.engram_table, ch_t, cache=cache, eot_token_id=eot_id
                )
            )
        cached_e = torch.cat(cached_parts, dim=1)

    assert torch.allclose(cached_e, uncached_e, atol=1e-6), (
        f"Max diff across EOT boundary: {(cached_e - uncached_e).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# P1 #8: Extraction --delete-after-upload manifest error keeps uploaded=True
# ---------------------------------------------------------------------------


def test_p1_extraction_manifest_upload_error_preserves_uploaded_true(tmp_path: Path, monkeypatch):
    """If shard upload+delete succeeds and manifest.json upload fails, shard must remain uploaded=True."""
    shard_path = tmp_path / "shard_00000.logits.zst"
    shard_path.write_bytes(b"fake-shard-payload")

    manifest = etl._LogitManifestTracker(
        out_dir=tmp_path,
        teacher="dummy-teacher",
        quantization="fp8",
        vocab_size=256,
        seq_len=32,
        stride=1,
        top_k=8,
        gold_included=True,
        has_logz=True,
        logz_temperature=1.0,
    )
    hdr = SimpleNamespace(
        version=2,
        teacher="dummy-teacher",
        vocab_size=256,
        seq_len=32,
        stride=1,
        top_k=8,
        gold_included=True,
        has_logz=True,
        num_seqs=4,
        num_tokens=128,
        num_logit_positions=128,
    )
    manifest.record_shard(shard_path, hdr, uploaded=False)
    assert manifest.is_uploaded(shard_path) is False

    def _fake_upload_hook(cmd: str, target: Path, delete_after_upload: bool = False) -> None:
        if target.name == "manifest.json":
            raise RuntimeError("transient manifest upload failure")
        if delete_after_upload and target.exists():
            target.unlink()

    monkeypatch.setattr(etl, "_run_upload_hook", _fake_upload_hook)

    with etl._AsyncUploadWorker(
        cmd="fake-upload {path}",
        delete_after=True,
        manifest_tracker=manifest,
        max_retries=1,
        base_delay=0.0,
    ) as worker:
        worker.submit(shard_path, manifest.manifest_path)

    # Shard was deleted after upload and MUST remain uploaded=True in manifest.json
    assert not shard_path.exists()
    assert manifest.is_uploaded(shard_path) is True
    on_disk = json.loads(manifest.manifest_path.read_text(encoding="utf-8"))
    assert on_disk["shards"][0]["uploaded"] is True
    # Manifest upload failure is still recorded in _failed_uploads
    assert any(p == manifest.manifest_path for p, _ in worker._failed_uploads)
