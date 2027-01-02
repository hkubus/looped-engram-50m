"""Tier-1 Stage 3 data/SFT/optimizer patch tests (CPU, offline).

Covers:
  - scripts/prepare_stage3_sft.py: HF streaming shuffle, Stage 3a tool-leak /
    math-CoT filters, unified math answer contract (plain/think), tier-1 exact
    arithmetic drills, eval_task/tier stamping, raw-text + MC replay mixing.
  - train_sft.py: dynamic length-bucketed padding, exact real-token accounting,
    token-budget termination, CLI wiring for embed/PLE LR multipliers.
  - optim.py: embed_no_decay / engram_ple parameter groups.
"""

from __future__ import annotations

import itertools
import json
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import train_sft  # noqa: E402
from model import build_model  # noqa: E402
from optim import build_optimizer  # noqa: E402

import prepare_stage3_sft as p3  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _WordTokenizer:
    """Lightweight deterministic word tokenizer for offline unit tests."""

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
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(piece))
                ids.append(10 + (h % (self.vocab_size - 10)))
        if not ids and "\n" in text:
            ids.append(6)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inv = {v: k for k, v in self._special.items()}
        return " ".join(inv.get(int(i), f"tok{int(i)}") for i in ids)


def _tiny_v4_overrides(**extra):
    base = dict(
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=250,
    )
    base.update(extra)
    return base


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _assistant_text(rec: dict) -> str:
    return next(m["content"] for m in rec["messages"] if m["role"] == "assistant")


# ---------------------------------------------------------------------------
# _stream_hf shuffle
# ---------------------------------------------------------------------------

class _FakeHFDataset:
    """Stand-in for a datasets.IterableDataset: records shuffle() calls."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.shuffle_calls: list[dict] = []

    def shuffle(self, seed=None, buffer_size=None):
        self.shuffle_calls.append({"seed": seed, "buffer_size": buffer_size})
        return self

    def __iter__(self):
        return iter(self.rows)


def _install_fake_datasets(monkeypatch, fake_ds: _FakeHFDataset) -> None:
    fake_module = types.ModuleType("datasets")

    def load_dataset(ds_id, config=None, split=None, streaming=False):
        assert streaming is True
        return fake_ds

    fake_module.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_module)


def test_stream_hf_shuffles_with_seed_and_buffer(monkeypatch):
    fake = _FakeHFDataset([{"a": 1}, {"a": 2}])
    _install_fake_datasets(monkeypatch, fake)
    rows = list(p3._stream_hf("some/ds", None, "train", seed=123, shuffle_buffer=777))
    assert len(rows) == 2
    assert fake.shuffle_calls == [{"seed": 123, "buffer_size": 777}]


def test_stream_hf_default_seed_and_buffer_from_module_globals(monkeypatch):
    fake = _FakeHFDataset([{"a": 1}])
    _install_fake_datasets(monkeypatch, fake)
    monkeypatch.setattr(p3, "_HF_STREAM_SEED", 99)
    monkeypatch.setattr(p3, "_HF_STREAM_SHUFFLE_BUFFER", 50_000)
    list(p3._stream_hf("some/ds", "cfg", "train"))
    assert fake.shuffle_calls == [{"seed": 99, "buffer_size": 50_000}]


def test_stream_hf_disables_shuffle_when_buffer_too_small(monkeypatch):
    fake = _FakeHFDataset([{"a": 1}])
    _install_fake_datasets(monkeypatch, fake)
    list(p3._stream_hf("some/ds", None, "train", seed=1, shuffle_buffer=1))
    list(p3._stream_hf("some/ds", None, "train", seed=1, shuffle_buffer=0))
    assert fake.shuffle_calls == []


def test_hf_shuffle_buffer_cli_default():
    args = p3.parse_args(["--stage", "3a", "--out-dir", "/tmp/x"])
    assert args.hf_shuffle_buffer == 50_000
    args = p3.parse_args(["--stage", "3a", "--out-dir", "/tmp/x", "--hf-shuffle-buffer", "1000"])
    assert args.hf_shuffle_buffer == 1000


# ---------------------------------------------------------------------------
# Stage 3a chat filters: tool-call JSON leaks + math CoT
# ---------------------------------------------------------------------------

def _chat(user: str, assistant: str) -> dict:
    return {"messages": [{"role": "user", "content": user},
                          {"role": "assistant", "content": assistant}]}


def test_stage3a_filter_rejects_tool_call_json_in_any_role():
    tok = _WordTokenizer()
    leak_assistant = _chat("hi there", 'Sure! <tool_call>{"name": "search", "arguments": {"q": "x"}}</tool_call>')
    assert p3.format_messages_row(leak_assistant, tok, source_tag="t", drop_math_cot=True) is None
    leak_user = _chat('please run <tool_call>{"name": "x"}</tool_call> now', "ok done")
    assert p3.format_messages_row(leak_user, tok, source_tag="t", drop_math_cot=True) is None
    leak_system = {"messages": [{"role": "system", "content": "<tool_response>result</tool_response>"},
                                 {"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "hello"}]}
    assert p3.format_messages_row(leak_system, tok, source_tag="t", drop_math_cot=True) is None
    # Clean chat is kept.
    assert p3.format_messages_row(_chat("hi there", "hello friend"), tok, source_tag="t", drop_math_cot=True) is not None


def test_stage3a_filter_rejects_math_cot():
    tok = _WordTokenizer()
    hash_tail = _chat("what is 2+2", "2 + 2 = 4\n#### 4")
    assert p3.format_messages_row(hash_tail, tok, source_tag="t", drop_math_cot=True) is None
    boxed = _chat("solve for x", "x = \\boxed{5}")
    assert p3.format_messages_row(boxed, tok, source_tag="t", drop_math_cot=True) is None
    think = _chat("why", "<think>reasoning</think> because")
    assert p3.format_messages_row(think, tok, source_tag="t", drop_math_cot=True) is None
    # markdown headers are NOT the #### <num> contract and must be kept
    header = _chat("show examples", "#### Examples\n- one\n- two")
    assert p3.format_messages_row(header, tok, source_tag="t", drop_math_cot=True) is not None
    # default (non-3a) calls keep legacy behavior
    assert p3.format_messages_row(hash_tail, tok, source_tag="t") is not None


def test_build_stage_dataset_enables_math_cot_filter_for_3a_only(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    rows = [_chat(f"q{i}", f"a{i}") for i in range(3)] + [_chat("math", "1+1=2\n#### 2")]
    monkeypatch.setattr(p3, "_STAGE3A_SOURCES", [("tulu3", lambda: iter(rows), p3.format_messages_row, 10)])
    stats = p3.build_stage_dataset("3a", tmp_path, tok, shuffle_buffer=2, verbose=False)
    assert stats["totals"]["kept"] == 3  # the math-CoT row was filtered out
    monkeypatch.setattr(p3, "_STAGE3B_SOURCES", [("nemotron_math", lambda: iter(rows), p3.format_messages_row, 10)])
    stats_b = p3.build_stage_dataset("3b", tmp_path / "b", tok, shuffle_buffer=2, verbose=False)
    assert stats_b["totals"]["kept"] == 4  # 3b chat-format sources keep legacy behavior


# ---------------------------------------------------------------------------
# Unified math answer contract + tier-1 arithmetic drills
# ---------------------------------------------------------------------------

def test_math_format_cli_default_plain():
    args = p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x"])
    assert args.math_format == "plain"
    args = p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x", "--math-format", "think"])
    assert args.math_format == "think"


def test_tier1_arithmetic_drills_exact_gold_plain_format():
    tok = _WordTokenizer()
    drills = list(itertools.islice(p3.iter_arithmetic_drills(seed=11), 500))
    assert len(drills) == 500
    kinds = {d["kind"] for d in drills}
    assert kinds == {"add", "sub", "mul", "div", "two_step"}
    for d in drills:
        # gold matches an independent exact evaluation of the problem expression
        m = p3._ARITH_PROBLEM_RE.match(d["problem"])
        assert m is not None
        assert p3._eval_arith_expression(m.group(1)) == d["answer"]
        out = p3.format_arithmetic_row(d, tok, math_format="plain")
        assert out is not None
        rec, _a_tok, _t_tok = out
        content = _assistant_text(rec)
        # unified plain contract: #### N tail, zero think tags, no quoted marker
        assert "<think>" not in content and "</think>" not in content
        assert content.rstrip().endswith(f"#### {d['answer']}")
        assert "'####" not in content and "#### '" not in content
        assert rec["has_think"] is False


def test_tier1_arithmetic_tampered_gold_dropped():
    tok = _WordTokenizer()
    d = next(p3.iter_arithmetic_drills(seed=5))
    tampered = dict(d)
    tampered["answer"] = int(d["answer"]) + 1
    assert p3.format_arithmetic_row(tampered, tok) is None


def test_math_format_think_wraps_all_math_rows_consistently():
    tok = _WordTokenizer()
    mm = {"query": "Natalia sold 48 clips in April and half as many in May. How many total?",
          "response": "Natalia sold 48/2 = 24 clips in May. 48+24=72. The answer is: 72"}
    orca = {"question": "Jungkook is 5th place. How many finished faster?",
            "answer": "If Jungkook is 5th, then 4 people finished faster. #### 4"}
    gsm = {"question": "John has 3 apples and buys 2 more. How many?",
           "answer": "He has 3, then buys 2, so 3 + 2 = 5.\n#### 5"}
    svamp = {"Body": "Tom had 45 marbles. ", "Question": "He lost 12. How many left?",
             "Answer": 33, "Equation": "45-12=33"}
    drill = next(p3.iter_arithmetic_drills(seed=3))
    formatters = [
        (p3.format_metamath_row, mm, "#### 72"),
        (p3.format_orca_math_row, orca, "#### 4"),
        (p3.format_gsm8k_row, gsm, "#### 5"),
        (p3.format_svamp_row, svamp, "#### 33"),
        (p3.format_arithmetic_row, drill, f"#### {drill['answer']}"),
    ]
    for fmt_fn, row, tail in formatters:
        out = fmt_fn(row, tok, math_format="think")
        assert out is not None, fmt_fn.__name__
        rec = out[0]
        content = _assistant_text(rec)
        assert rec["has_think"] is True
        assert content.startswith("<think>")
        assert "</think>" in content
        assert content.rstrip().endswith(tail)
        assert content.count("####") == 1  # exactly one answer marker
        # plain mode: no think tags at all, same tail
        out_p = fmt_fn(row, tok, math_format="plain")
        content_p = _assistant_text(out_p[0])
        assert "<think>" not in content_p and "</think>" not in content_p
        assert content_p.rstrip().endswith(tail)
        assert out_p[0]["has_think"] is False


def test_metamath_legacy_default_unchanged():
    """Direct formatter calls without math_format keep the legacy think wrap."""
    tok = _WordTokenizer()
    mm = {"query": "Natalia sold 48 clips in April and half as many in May. How many total?",
          "response": "Natalia sold 48/2 = 24 clips in May. 48+24=72. The answer is: 72"}
    out = p3.format_metamath_row(mm, tok)
    assert out is not None
    rec = out[0]
    assert rec["has_think"] is True
    assert "<think>" in _assistant_text(rec)
    assert "#### 72" in _assistant_text(rec)


def test_stage3b_rows_stamped_with_eval_task_and_tier(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    gsm_rows = [{"question": f"Q{i}?", "answer": f"steps {i} here\n#### {i}"} for i in range(1, 11)]
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [
            ("arithmetic_tier1", lambda: p3.iter_arithmetic_drills(seed=3), p3.format_arithmetic_row, 8),
            ("gsm8k", lambda: iter(gsm_rows), p3.format_gsm8k_row, 10),
        ],
    )
    p3.build_stage_dataset("3b", tmp_path, tok, shuffle_buffer=4, verbose=False, math_format="plain")
    rows = _read_jsonl(tmp_path / "stage3b.jsonl")
    assert len(rows) == 18
    for r in rows:
        assert "eval_task" in r and "tier" in r
        content = _assistant_text(r)
        assert "<think>" not in content
        assert content.rstrip().split("\n")[-1].startswith("#### ")
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], r)
    assert (by_source["arithmetic_tier1"]["eval_task"], by_source["arithmetic_tier1"]["tier"]) == ("gsm8k", 1)
    assert (by_source["gsm8k"]["eval_task"], by_source["gsm8k"]["tier"]) == ("gsm8k", 3)


def test_stage3b_legacy_sources_opt_in_only(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    tags = [t[0] for t in p3._STAGE3B_SOURCES]
    assert "openmath_cot" not in tags and "nemotron_math" not in tags and "opencode" not in tags
    assert "openr1_math" not in tags
    legacy_tags = {t[0] for t in p3._STAGE3B_LEGACY_SOURCES}
    assert {"openmath_cot", "nemotron_math", "opencode", "openr1_math"} <= legacy_tags
    monkeypatch.setattr(p3, "_STAGE3B_SOURCES", [])
    with pytest.raises(ValueError):
        p3.build_stage_dataset("3b", tmp_path, tok, verbose=False, include_sources=["nope"])


def test_stage3b_tier_assistant_token_caps(monkeypatch, tmp_path):
    tok = _WordTokenizer()
    # metamath rows with long steps must be capped at the tier-2 limit (256)
    long_steps = " ".join(f"step{i}" for i in range(300))
    mm_rows = [{"query": "q?", "response": f"{long_steps}. The answer is: 7"}]
    monkeypatch.setattr(
        p3, "_STAGE3B_SOURCES",
        [("metamath", lambda: iter(mm_rows), p3.format_metamath_row, 5)],
    )
    stats = p3.build_stage_dataset("3b", tmp_path, tok, shuffle_buffer=2, verbose=False)
    assert stats["totals"]["kept"] == 0  # over the 256-token tier-2 cap
    assert p3._STAGE3B_ASSISTANT_CAPS["metamath"] == 256
    assert p3._STAGE3B_ASSISTANT_CAPS["gsm8k"] == 384
    assert p3._STAGE3B_ASSISTANT_CAPS["arithmetic_tier1"] == 256


# ---------------------------------------------------------------------------
# Raw-text + MC replay mixing
# ---------------------------------------------------------------------------

def test_raw_text_and_mc_replay_roundtrip_through_train_sft(tmp_path):
    tok = _WordTokenizer()
    stage = _write_jsonl(tmp_path / "stage3a.jsonl", [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i}"}], "source": "tulu3"}
        for i in range(100)
    ])
    raw_file = _write_jsonl(tmp_path / "raw.jsonl", [
        {"text": " ".join(f"w{j}" for j in range(40)) + f" doc{i}"} for i in range(60)
    ])
    mc_file = _write_jsonl(tmp_path / "mc.jsonl", [
        {"raw_prompt": f"prompt number {i} here", "raw_completion": f" completion {i}"}
        for i in range(40)
    ])
    raw_iter = p3.iter_raw_text_replay_rows(tok, files=[str(raw_file)], min_tokens=8, max_tokens=512)
    mc_iter = p3.iter_mc_replay_rows(tok, files=[str(mc_file)], max_tokens=512)
    stats = p3.mix_raw_mc_replay_into_stage_file(
        stage, raw_rows=raw_iter, mc_rows=mc_iter, raw_frac=0.25, mc_frac=0.05, seed=42
    )
    assert stats is not None
    assert stats["raw_target_met"] and stats["mc_target_met"]
    assert stats["final_rows"] == 100 + stats["raw_rows_kept"] + stats["mc_rows_kept"]
    assert 0.20 <= stats["exact_raw_fraction"] <= 0.30
    assert 0.03 <= stats["exact_mc_fraction"] <= 0.08

    rows = _read_jsonl(stage)
    raws = [r for r in rows if r.get("source") == "raw_text_replay"]
    mcs = [r for r in rows if r.get("source") == "mc_replay"]
    assert raws and mcs
    # explicit source; eval_task is "chat" or omitted, never "gsm8k"
    for r in rows:
        assert r.get("source")
        assert r.get("eval_task") in (None, "chat")
        assert r.get("eval_task") != "gsm8k"
    for r in raws:
        assert set(r.keys()) == {"raw_text", "source"}
    for r in mcs:
        assert r["eval_task"] == "chat"
        assert r["raw_prompt"] and r["raw_completion"]

    # round-trip through the train_sft dataset/collator path
    for r in raws[:5]:
        ids, mask = train_sft.encode_sft_record(r, tok)
        assert len(ids) == len(mask) and len(ids) > 1
        assert mask[0] is False and all(mask[1:])  # all real tokens supervised
    for r in mcs[:5]:
        ids, mask = train_sft.encode_sft_record(r, tok)
        n_prompt = len(tok.encode(r["raw_prompt"], add_special_tokens=False))
        assert len(ids) == n_prompt + len(tok.encode(r["raw_completion"], add_special_tokens=False))
        assert not any(mask[:n_prompt])  # prompt masked
        assert all(mask[n_prompt:])      # completion supervised
    # the mixed file is consumable by PackedSFTStream end to end
    stream = train_sft.PackedSFTStream(
        tokenizer=tok, seq_len=128, batch_size=4, jsonl_path=str(stage),
        seed=42, prefetch_batches=0, pack=False,
    )
    try:
        bx, by = stream.next_batch()
        assert bx.shape == by.shape and bx.shape[0] == 4
        assert stream.real_tokens_yielded > 0
    finally:
        stream.close()


def test_replay_mixing_deterministic_and_frac_validation(tmp_path):
    tok = _WordTokenizer()
    body = "".join(
        json.dumps({"messages": [{"role": "user", "content": f"q{i}"},
                                 {"role": "assistant", "content": f"a{i}"}], "source": "tulu3"}) + "\n"
        for i in range(50)
    )
    raw_file = _write_jsonl(tmp_path / "raw.jsonl", [{"text": " ".join(["w"] * 40)} for _ in range(30)])

    def _build(name: str) -> str:
        stage = tmp_path / name
        stage.write_text(body)
        raw_iter = p3.iter_raw_text_replay_rows(tok, files=[str(raw_file)], min_tokens=8)
        p3.mix_raw_mc_replay_into_stage_file(
            stage, raw_rows=raw_iter, mc_rows=iter(()), raw_frac=0.2, mc_frac=0.0, seed=7
        )
        return stage.read_text()

    assert _build("a.jsonl") == _build("b.jsonl")
    with pytest.raises(ValueError):
        p3.mix_raw_mc_replay_into_stage_file(
            tmp_path / "a.jsonl", raw_rows=iter(()), mc_rows=iter(()),
            raw_frac=0.6, mc_frac=0.5, seed=1,
        )
    assert p3.mix_raw_mc_replay_into_stage_file(
        tmp_path / "a.jsonl", raw_rows=iter(()), mc_rows=iter(()),
        raw_frac=0.0, mc_frac=0.0, seed=1,
    ) is None


def test_replay_frac_cli_defaults():
    args = p3.parse_args(["--stage", "both", "--out-dir", "/tmp/x"])
    assert args.raw_text_replay_frac == 0.25
    assert args.mc_replay_frac == 0.05
    for bad in ("0.6", "-0.1", "abc"):
        with pytest.raises(SystemExit):
            p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x", "--mc-replay-frac", bad])
        with pytest.raises(SystemExit):
            p3.parse_args(["--stage", "3b", "--out-dir", "/tmp/x", "--raw-text-replay-frac", bad])


# ---------------------------------------------------------------------------
# Dynamic length-bucketed padding
# ---------------------------------------------------------------------------

def _varlen_examples(lengths):
    examples = []
    for L in lengths:
        ids = list(range(100, 100 + L))
        mask = [False] * (L // 2) + [True] * (L - L // 2)
        examples.append((ids, mask))
    return examples


def test_iter_padded_dynamic_bucketing_reduces_padding_and_preserves_labels():
    lengths = [10, 12, 15, 20, 30, 50, 80, 120, 150, 200,
               11, 13, 18, 25, 40, 60, 90, 130, 170, 210]
    examples = _varlen_examples(lengths)
    seq_len = 256
    legacy = list(train_sft.iter_padded_sft_sequences(iter(examples), seq_len, pad_multiple=0))
    real_lens: list[int] = []
    dyn = list(train_sft.iter_padded_sft_sequences(
        iter(examples), seq_len, real_lens=real_lens,
        batch_size=4, bucket_window_mult=2, pad_multiple=64, seed=1,
    ))
    assert len(dyn) == len(legacy) == len(examples)  # one block per conversation: zero cross-doc mixing
    legacy_total = sum(x.shape[0] for x, _ in legacy)
    dyn_total = sum(x.shape[0] for x, _ in dyn)
    real_total = sum(L - 1 for L in lengths)
    # drastic padding reduction vs legacy fixed-seq_len padding
    assert dyn_total < 0.6 * legacy_total
    assert dyn_total >= real_total  # never truncates real tokens
    # every yielded item matches its source example EXACTLY (ids, labels, pads)
    remaining = list(examples)
    for x, y in dyn:
        xl, yl = x.tolist(), y.tolist()
        matched = None
        for e in remaining:
            ids, mask = e
            L = len(ids)
            if xl[: L - 1] != ids[:-1]:
                continue
            exp_y = [ids[i + 1] if mask[i + 1] else -100 for i in range(L - 1)]
            if yl[: L - 1] == exp_y and all(v == -100 for v in yl[L - 1:]):
                matched = e
                break
        assert matched is not None, "yielded block does not match any source example"
        remaining.remove(matched)
    assert not remaining
    # exact real-token accounting
    assert sorted(real_lens) == sorted(L - 1 for L in lengths)
    # shapes are clean multiples of pad_multiple (capped at seq_len)
    for x, _ in dyn:
        assert x.shape[0] % 64 == 0 or x.shape[0] == seq_len


def test_iter_padded_legacy_mode_unchanged_when_pad_multiple_disabled():
    examples = _varlen_examples([10, 50, 200])
    seq_len = 256
    out = list(train_sft.iter_padded_sft_sequences(iter(examples), seq_len, pad_multiple=0))
    assert all(x.shape[0] == seq_len for x, _ in out)


def test_packed_stream_batch_max_padding_and_exact_real_tokens(tmp_path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [
        {"messages": [{"role": "user", "content": f"question {i}"},
                      {"role": "assistant", "content": " ".join(f"w{j}" for j in range(5 + (i * 7) % 60))}]}
        for i in range(40)
    ])
    stream = train_sft.PackedSFTStream(
        tokenizer=tok, seq_len=128, batch_size=4, jsonl_path=str(data),
        seed=42, prefetch_batches=0, pack=False, pad_multiple=64, bucket_window_mult=4,
    )
    try:
        shapes = []
        for _ in range(6):
            bx, by = stream.next_batch()
            assert bx.shape == by.shape and bx.shape[0] == 4
            shapes.append(bx.shape[1])
        # dynamic shapes: not every batch is padded to the full seq_len
        assert any(s < 128 for s in shapes)
        # exact real-token accounting vs a direct generator with identical params
        def encoded_iter():
            for rec in train_sft.iter_sft_records(jsonl_path=str(data), seed=42):
                ids, mask = train_sft.encode_sft_record(
                    rec, tok, im_start_id=2, im_end_id=3, newline_ids=tok.encode("\n")
                )
                if ids:
                    yield ids, mask, "user"

        rl: list[int] = []
        gen = train_sft.iter_padded_sft_sequences(
            encoded_iter(), seq_len=128, pad_id=0, im_start_id=2, real_lens=rl,
            im_end_id=3, newline_ids=tok.encode("\n"),
            batch_size=4, bucket_window_mult=4, pad_multiple=64, seed=42,
        )
        for _ in range(24):
            next(gen)
        assert sum(rl) == stream.real_tokens_yielded
        # resume determinism with bucketing active
        st = stream.state_dict()
        nxt = stream.next_batch()
        stream2 = train_sft.PackedSFTStream(
            tokenizer=tok, seq_len=128, batch_size=4, jsonl_path=str(data),
            seed=42, prefetch_batches=0, pack=False, pad_multiple=64, bucket_window_mult=4,
        )
        try:
            stream2.load_state_dict(st)
            nxt2 = stream2.next_batch()
            assert torch.equal(nxt[0], nxt2[0]) and torch.equal(nxt[1], nxt2[1])
        finally:
            stream2.close()
    finally:
        stream.close()


# ---------------------------------------------------------------------------
# Token-budget termination
# ---------------------------------------------------------------------------

def test_token_budget_termination_within_one_step(tmp_path):
    tok = _WordTokenizer()
    data = _write_jsonl(tmp_path / "d.jsonl", [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant",
                       "content": " ".join(f"w{j}" for j in range(3 + (i * 13) % 40)) + f" #### {i}"}]}
        for i in range(200)
    ])
    max_tokens = 1200
    seq_len, batch_size, grad_accum = 32, 1, 1
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4", "--sft-data", str(data),
        "--out-dir", str(tmp_path / "run"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--seq-len", str(seq_len),
        "--batch-size", str(batch_size), "--grad-accum", str(grad_accum),
        "--max-tokens", str(max_tokens), "--max-steps", "0",
        "--log-every", "1000", "--save-every", "0", "--prefetch-batches", "0",
        "--ce-chunk-size", "16", "--min-loops", "2", "--max-loops", "4", "--lr", "1e-5",
    ])
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    one_step_padded = batch_size * grad_accum * seq_len
    # stops within one step of the requested real-token budget (no ~18% overshoot)
    assert res["tokens_seen"] >= max_tokens - one_step_padded
    assert res["tokens_seen"] <= max_tokens + one_step_padded
    assert res["steps"] >= 1


def _wsd_budget_dataset(tmp_path):
    tok = _WordTokenizer()
    records = [
        {
            "messages": [
                {"role": "user", "content": f"question {i}"},
                {
                    "role": "assistant",
                    # Uniform length so the exact dataset mean equals every step's
                    # real-token count (no small-sample shuffle variance).
                    "content": " ".join(f"w{j}" for j in range(12)),
                },
            ]
        }
        for i in range(160)
    ]
    data = _write_jsonl(tmp_path / "wsd_data.jsonl", records)
    return tok, data


def _wsd_args(tmp_path, data, max_tokens):
    return train_sft.parse_args([
        "--variant", "looped_engram_50m_v4", "--sft-data", str(data),
        "--out-dir", str(tmp_path / "wsd_run"),
        "--device", "cpu", "--dtype", "fp32", "--no-compile", "--no-fused-ops",
        "--ce-backend", "chunked", "--ce-chunk-size", "16",
        "--seq-len", "64", "--batch-size", "2", "--grad-accum", "2",
        "--pad-multiple", "8", "--bucket-window-mult", "1",
        "--max-tokens", str(max_tokens), "--max-steps", "0",
        "--log-every", "1", "--save-every", "0", "--prefetch-batches", "0",
        "--min-loops", "2", "--max-loops", "4", "--seed", "42",
        "--lr", "1e-5", "--lr-schedule", "wsd",
        "--warmup-frac", "0.1", "--decay-frac", "0.4", "--min-lr-ratio", "0.05",
        "--embed-lr-mult", "1.0", "--engram-ple-lr-mult", "1.0",
        "--loop-ctrl-lr-mult", "1.0",
    ])


def _read_metrics_lrs(out_dir: Path) -> list[float]:
    rows = _read_jsonl(out_dir / "metrics_sft.jsonl")
    return [float(r["lr"]) for r in rows]


def test_total_steps_uses_full_dataset_real_tokens_estimate(tmp_path):
    tok, data = _wsd_budget_dataset(tmp_path)
    stream = train_sft.PackedSFTStream(
        tokenizer=tok,
        seq_len=64,
        batch_size=2,
        jsonl_path=str(data),
        seed=42,
        prefetch_batches=0,
        pack=False,
        pad_multiple=8,
        bucket_window_mult=1,
        grad_accum=2,
    )
    try:
        est = stream.estimate_real_tokens_per_example(max_samples=0)
    finally:
        stream.close()
    assert est["full_dataset"] is True
    assert est["n_valid"] == 160
    mean = float(est["mean_real_tokens_per_example"])
    assert mean > 0.0
    real_per_step = mean * 2.0 * 2.0
    max_tokens = int(round(real_per_step)) * 6
    expected_total_steps = max(1, max_tokens // max(1, int(round(real_per_step))))

    args = _wsd_args(tmp_path, data, max_tokens)
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert res["total_steps"] == expected_total_steps
    assert res["steps"] == expected_total_steps
    lrs = _read_metrics_lrs(tmp_path / "wsd_run")
    assert lrs
    assert lrs[-1] == pytest.approx(1e-5 * 0.05, rel=1e-6)


def test_wsd_token_progress_reaches_min_lr_when_step_budget_overshoots(
    tmp_path, monkeypatch
):
    tok, data = _wsd_budget_dataset(tmp_path)
    stream = train_sft.PackedSFTStream(
        tokenizer=tok,
        seq_len=64,
        batch_size=2,
        jsonl_path=str(data),
        seed=42,
        prefetch_batches=0,
        pack=False,
        pad_multiple=8,
        bucket_window_mult=1,
        grad_accum=2,
    )
    try:
        est = stream.estimate_real_tokens_per_example(max_samples=0)
    finally:
        stream.close()
    real_per_step = float(est["mean_real_tokens_per_example"]) * 4.0
    max_tokens = int(round(real_per_step)) * 6

    orig_estimate = train_sft.PackedSFTStream.estimate_real_tokens_per_example

    def _half_estimate(self, *a, **kw):
        out = dict(orig_estimate(self, *a, **kw))
        out["mean_real_tokens_per_example"] *= 0.5
        return out

    monkeypatch.setattr(
        train_sft.PackedSFTStream,
        "estimate_real_tokens_per_example",
        _half_estimate,
    )
    args = _wsd_args(tmp_path, data, max_tokens)
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    # The deliberately doubled total_steps is larger than the actual budget steps,
    # yet max(step_progress, token_progress) still anneals to min_lr at termination.
    assert res["total_steps"] >= res["steps"] + 2
    assert res["steps"] <= 8
    lrs = _read_metrics_lrs(tmp_path / "wsd_run")
    assert lrs
    assert lrs[-1] == pytest.approx(1e-5 * 0.05, rel=1e-6)


# ---------------------------------------------------------------------------
# optim.py parameter groups
# ---------------------------------------------------------------------------

def _group_names_by_param(model, opt):
    id2name = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for g in opt.param_groups:
        for p in g["params"]:
            assert id(p) not in out, f"param {id2name[id(p)]} in two groups"
            out[id2name[id(p)]] = g["name"]
    return out


def _build_tiny_v4():
    return build_model("looped_engram_50m_v4", load_canon_from_tokenizer=False, **_tiny_v4_overrides())


EMBED_NAMES = {"tok_emb.weight", "emb_proj_in.weight", "emb_proj_out_quad.weight"}
PLE_PREFIXES = ("engram_post_prelude.", "engram_core_gate.", "engram_pre_coda.")


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_build_optimizer_embed_and_ple_groups(opt_name):
    model = _build_tiny_v4()
    lr = 1e-5
    opt = build_optimizer(
        model, optimizer_name=opt_name, lr=lr, muon_lr=2e-4, weight_decay=0.0,
        engram_lr_mult=0.0, embed_lr_mult=0.15, engram_ple_lr_mult=0.1,
    )
    labels = _group_names_by_param(model, opt)
    groups = {g["name"]: g for g in opt.param_groups}

    # A3/P1-6 split: embed_no_decay holds tok_emb.weight + vocab_bias (wd=0);
    # emb_proj_in/out_quad are linear projections at the damped LR and inherit wd.
    assert "embed_no_decay" in groups
    embed_members = {n for n, g in labels.items() if g == "embed_no_decay"}
    assert embed_members == {"tok_emb.weight", "vocab_bias"}
    g = groups["embed_no_decay"]
    assert g["lr"] == pytest.approx(lr * 0.15)
    assert g["base_lr"] == pytest.approx(lr * 0.15)
    assert g["weight_decay"] == 0.0
    assert "embed_decay" in groups
    embed_decay_members = {n for n, grp in labels.items() if grp == "embed_decay"}
    assert embed_decay_members == {"emb_proj_in.weight", "emb_proj_out_quad.weight"}
    g_dec = groups["embed_decay"]
    assert g_dec["lr"] == pytest.approx(lr * 0.15)
    assert g_dec["base_lr"] == pytest.approx(lr * 0.15)
    assert g_dec["weight_decay"] == 0.0

    # RMSNorms, biases and step_cond stay in the backbone no-decay group
    # (PLE-site norms/biases belong to engram_ple by design and are excluded here)
    no_decay_name = "backbone_no_decay" if opt_name == "adamw" else "adamw_no_decay"
    assert no_decay_name in groups
    for n, grp in labels.items():
        if n.startswith(PLE_PREFIXES):
            continue
        if "norm" in n or n.endswith(".bias") or n.startswith("step_cond."):
            assert grp == no_decay_name, f"{n} leaked into {grp}"
    assert not (EMBED_NAMES & {n for n, g in labels.items() if g == no_decay_name})

    # engram_table frozen at lr_mult=0.0, separate from the PLE gates
    assert "engram_tables" in groups
    table_members = {n for n, g in labels.items() if g == "engram_tables"}
    assert table_members == {"engram_table.engram_uni.weight", "engram_table.engram_hash.weight"}
    assert groups["engram_tables"]["lr"] == pytest.approx(0.0)

    # EngramPLESite params in their own group at engram_ple_lr_mult=0.1
    assert "engram_ple" in groups
    ple_members = {n for n, g in labels.items() if g == "engram_ple"}
    expected_ple = {n for n, _ in model.named_parameters() if n.startswith(PLE_PREFIXES)}
    assert ple_members == expected_ple
    assert len(ple_members) == 12  # 3 sites x (h_norm.weight, gate_proj.weight/bias, out_proj.weight)
    assert groups["engram_ple"]["lr"] == pytest.approx(lr * 0.1)
    assert groups["engram_ple"]["base_lr"] == pytest.approx(lr * 0.1)
    # disjoint from the table group
    assert not (ple_members & table_members)

    # every requires_grad param is grouped exactly once
    n_params = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(labels) == n_params


@pytest.mark.parametrize("opt_name", ["adamw", "muon"])
def test_build_optimizer_default_grouping_unchanged(opt_name):
    """Default multipliers (1.0) reproduce the legacy grouping exactly."""
    model = _build_tiny_v4()
    opt = build_optimizer(model, optimizer_name=opt_name, lr=6e-4, muon_lr=2e-3,
                          weight_decay=0.1, engram_lr_mult=5.0)
    names = [g["name"] for g in opt.param_groups]
    assert "embed_no_decay" not in names
    assert "engram_ple" not in names
    labels = _group_names_by_param(model, opt)
    no_decay_name = "backbone_no_decay" if opt_name == "adamw" else "adamw_no_decay"
    decay_name = "backbone_decay" if opt_name == "adamw" else "adamw_decay"
    assert labels["tok_emb.weight"] == no_decay_name
    assert labels["emb_proj_in.weight"] == decay_name
    assert labels["emb_proj_out_quad.weight"] == decay_name
    assert labels["engram_table.engram_uni.weight"] == "engram_tables"
    assert labels["engram_post_prelude.gate_proj.weight"] == decay_name
    assert groups_lr(opt, "engram_tables") == pytest.approx(6e-4 * 5.0)


def groups_lr(opt, name):
    return next(g["lr"] for g in opt.param_groups if g["name"] == name)


# ---------------------------------------------------------------------------
# train_sft CLI wiring
# ---------------------------------------------------------------------------

def test_train_sft_cli_lr_mult_defaults():
    args = train_sft.parse_args(["--variant", "looped_engram_50m_v4"])
    assert args.embed_lr_mult == 0.15
    assert args.engram_ple_lr_mult == 0.1
    assert args.pad_multiple == 64
    assert args.bucket_window_mult == 8
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--embed-lr-mult", "1.0", "--engram-ple-lr-mult", "1.0",
        "--pad-multiple", "0", "--bucket-window-mult", "1",
    ])
    assert args.embed_lr_mult == 1.0
    assert args.engram_ple_lr_mult == 1.0
    assert args.pad_multiple == 0
    assert args.bucket_window_mult == 1


def test_loop_schedule_uniform_works_for_stage3b():
    # explicit --loop-schedule uniform overrides the stage3b preset default
    args = train_sft.parse_args(["--preset", "stage3b", "--loop-schedule", "uniform"])
    assert args.loop_schedule == "uniform"
    assert args.stage_tag == "stage3b"
    # and the sampler honors it
    import random
    random.seed(0)
    values = {train_sft._sample_step_loops(4, 8, step, 100, schedule="uniform") for step in range(1, 200)}
    assert values == set(range(4, 9))
    # preset default remains high_weighted when not overridden
    args_default = train_sft.parse_args(["--preset", "stage3b"])
    assert args_default.loop_schedule == "high_weighted"
