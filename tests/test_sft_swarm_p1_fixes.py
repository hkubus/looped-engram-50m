"""Regression tests for the le50m-sft-rl-review swarm P1/addendum fixes.

Covers (all on top of aecd324):
  - train_sft.py P1-3b: aux_exit sampling honors cfg.r_min_sup (mirrors train.py).
  - train_sft.py P1-13: saved max_trained_loops is clamped to cfg.max_loops so
    fourier_film checkpoints never fail ModelConfig.from_dict on reload.
  - train_sft.py P1-9 + Addendum e: pack truncation splices on turn boundaries
    (assistant header never dropped, no mid-turn splice), and packing is opt-in
    (--no-pack default) because model.py has no document masking.
  - train_sft.py P1-8 (loss masking): supervise_last_assistant_only records
    supervise only the final assistant turn.
  - eval_reasoning.py Addendum a/b/d: normalize_number hardening, 
    acc_given_extracted, negation-aware bbh_bool extraction.
  - merge_wise_ft.py P1-4: chunk-sliced retention probe (memory) + r=4->r=8
    monotonicity eval gate; run_stage3_sft.sh multi-loop eval wiring and the
    keep-engram-from ft default.
  - prepare_stage3_sft.py P1-5/P1-6/P2-1: clean-plain-number _last_number,
    circular-gold verify_extractable_only counting, new eval task fields +
    strict/fail-closed decontam, think-tag double-wrap guard + accurate has_think.
  - generate_rft_rollouts.py P1-8: post-truncation history writeback +
    supervise_last_assistant_only flag on multi-turn RFT records.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_sft  # noqa: E402
import eval_reasoning  # noqa: E402
import prepare_stage3_sft as p3  # noqa: E402
import generate_rft_rollouts as rft  # noqa: E402
import merge_wise_ft  # noqa: E402
from config import QWEN_IM_START_TOKEN_ID  # noqa: E402


# ---------------------------------------------------------------------------
# Shared mocks
# ---------------------------------------------------------------------------


class _MockTok:
    """Word-level mock tokenizer with ChatML specials and decode round-trip."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.unk_token_id = None
        self._special = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
        self._inv_special = {v: k for k, v in self._special.items()}
        self._vocab: dict[str, int] = {}
        self._inv_vocab: dict[int, str] = {}
        self._next = 10

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def _id(self, piece: str) -> int:
        if piece in self._special:
            return self._special[piece]
        if piece not in self._vocab:
            self._vocab[piece] = self._next
            self._inv_vocab[self._next] = piece
            self._next += 1
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids = [self._id(p) for p in text.split()]
        if not ids and "\n" in text:
            ids.append(self._id("\n"))
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            if i in self._inv_special:
                if not skip_special_tokens:
                    parts.append(self._inv_special[i])
            elif i in self._inv_vocab:
                parts.append(self._inv_vocab[i])
        return " ".join(parts)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# P1-3b: aux_exit sampling honors cfg.r_min_sup
# ---------------------------------------------------------------------------


def test_aux_exit_respects_r_min_sup():
    cfg = types.SimpleNamespace(r_min_sup=1)
    # R=4, r_min_sup=1 -> choices {1, 2}; exit 0 must NEVER be sampled.
    seen = set()
    for gm in range(0, 64):
        idx = train_sft._sample_aux_exit_index(cfg, "stochastic", 4, gm)
        seen.add(idx)
        if gm % 4 == 0:
            assert idx in (1, 2), f"global_micro={gm} sampled exit {idx}"
        else:
            assert idx == -1
    assert seen == {-1, 1, 2}
    # r_min_sup=0 keeps the legacy [0, R-2] range.
    cfg0 = types.SimpleNamespace(r_min_sup=0)
    seen0 = {train_sft._sample_aux_exit_index(cfg0, "stochastic", 4, gm) for gm in range(0, 64)}
    assert seen0 == {-1, 0, 1, 2}
    # No aux choices left (r_min_sup >= R-1) -> always final-only.
    cfg_high = types.SimpleNamespace(r_min_sup=3)
    assert all(
        train_sft._sample_aux_exit_index(cfg_high, "stochastic", 4, gm) == -1
        for gm in range(16)
    )
    # Non-stochastic deep supervision and R<=1 -> -1.
    assert train_sft._sample_aux_exit_index(cfg, "full", 4, 0) == -1
    assert train_sft._sample_aux_exit_index(cfg, "stochastic", 1, 0) == -1
    # Missing r_min_sup attribute defaults to 0.
    cfg_missing = types.SimpleNamespace()
    assert train_sft._sample_aux_exit_index(cfg_missing, "stochastic", 3, 0) == 0


# ---------------------------------------------------------------------------
# P1-13: max_trained_loops clamped to cfg.max_loops (fourier_film reload safety)
# ---------------------------------------------------------------------------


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


def test_max_trained_loops_clamped_for_fourier_film(tmp_path: Path):
    """fourier_film allows loop_max > cfg.max_loops; the saved config must still
    validate on reload (P1-13)."""
    from config import ModelConfig

    tok = _MockTok()
    data = _write_jsonl(tmp_path / "d.jsonl", [
        {"messages": [{"role": "user", "content": "hi there"},
                      {"role": "assistant", "content": "hello friend"}]},
    ])
    args = train_sft.parse_args([
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data),
        "--out-dir", str(tmp_path / "out"),
        "--device", "cpu", "--dtype", "fp32",
        "--no-compile", "--no-fused-ops", "--ce-backend", "chunked",
        "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
        "--max-steps", "1", "--log-every", "1", "--save-every", "0",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "6",  # > cfg.max_loops=4 (fourier_film)
    ])
    res = train_sft.train_sft(
        args, tokenizer=tok, model_overrides=_tiny_v4_overrides(step_cond_type="fourier_film")
    )
    ck = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ck["config"]["max_loops"] == 4
    # Clamped: never saved above max_loops (old code saved loop_max=6 here).
    assert ck["config"]["max_trained_loops"] == 4
    # Reload validation must accept the saved config.
    cfg2 = ModelConfig.from_dict(ck["config"])
    assert cfg2.max_trained_loops == 4


# ---------------------------------------------------------------------------
# P1-9: pack truncation splices on turn boundaries
# ---------------------------------------------------------------------------

_IM = QWEN_IM_START_TOKEN_ID
_IE = 999_999  # distinct im_end stand-in for these synthetic ids
_NL = 999_998


def _turn(role_toks, content_toks):
    """Synthetic ChatML turn: [IM] + role_toks + content + [IE, NL]."""
    return [_IM] + list(role_toks) + list(content_toks) + [_IE, _NL]


def test_pack_truncation_preserves_assistant_header():
    # system turn, user turn, then a LONG assistant turn (header + 20 content).
    sys_t = _turn([11], [12, 13])
    user_t = _turn([14], [15, 16])
    asst_header = [17, 18]  # e.g. "assistant\n" tokens after < |im_start| >
    asst_content = list(range(100, 120))
    asst_t = [_IM] + asst_header + asst_content + [_IE, _NL]
    ids = sys_t + user_t + asst_t
    mask = (
        [False] * len(sys_t)
        + [False] * len(user_t)
        + [False] * (1 + len(asst_header))
        + [True] * len(asst_content)
        + [True, False]  # im_end supervised, trailing newline not
    )
    chunk_len = 12  # seq_len 11: assistant turn alone (25) exceeds it
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids, mask, chunk_len, _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert len(out_ids) <= chunk_len
    # P1-5/P2-7: the immediate predecessor (user turn) is reserved FIRST, so the
    # result is never a userless [assistant] turn.
    assert out_ids[: len(user_t)] == user_t
    # The full assistant header survives directly ahead of the supervised content.
    header_len = 1 + len(asst_header)
    off = len(user_t)
    assert out_ids[off] == _IM
    assert out_ids[off + 1 : off + header_len] == asst_header
    assert out_mask[off : off + header_len] == [False] * header_len
    # Supervised tail content follows the header (never spliced onto the user turn).
    supervised = [t for t, m in zip(out_ids, out_mask) if m]
    assert supervised and all(t in asst_content or t == _IE for t in supervised)
    assert out_mask[0] is False


def test_pack_truncation_keeps_whole_turns_when_they_fit():
    sys_t = _turn([11], [12, 13])
    user_t = _turn([14], [15, 16])
    asst_t = _turn([17], [20, 21])
    ids = sys_t + user_t + asst_t
    mask = (
        [False] * len(sys_t)
        + [False] * len(user_t)
        + [False, False] + [True, True] + [True, False]
    )
    # P0-1: context is retained contiguously BACKWARDS from the turn preceding
    # the supervised turn: the immediate predecessor (user turn) is kept first.
    chunk_len = len(user_t) + len(asst_t)
    out_ids, out_mask = train_sft._truncate_sft_conversation(ids, mask, chunk_len, _IM)
    assert out_ids == user_t + asst_t  # question turn directly precedes its answer
    assert out_mask == mask[len(sys_t):]
    # Budget for user+asst plus 5 spare tokens: the system turn (6) still does
    # not fit in the leftover, so the result stays [user, asst].
    out2_ids, _ = train_sft._truncate_sft_conversation(ids, mask, chunk_len + 5, _IM)
    assert out2_ids == user_t + asst_t
    # Budget for everything except 1 token of the system turn: backward run keeps
    # user, then system still does not fit -> [user, asst]; with the full length
    # there is no truncation at all.
    same_ids, same_mask = train_sft._truncate_sft_conversation(ids, mask, len(ids), _IM)
    assert same_ids == ids and same_mask == mask
    # Only the assistant turn fits -> P1-5: never emit a userless [assistant]
    # turn when a predecessor exists; the record is SKIPPED instead.
    out3_ids, out3_mask = train_sft._truncate_sft_conversation(
        ids, mask, len(asst_t), _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out3_ids == [] and out3_mask == []


def test_pack_truncation_p0_1_five_turn_rft_never_drops_new_user():
    """P0-1 reproduced case: [sys, old_user, old_asst(unsup), new_user, new_asst(sup)]
    must never keep old_user while dropping new_user (wrong predecessor)."""
    sys_t = _turn([11], [12])
    old_user_t = _turn([13], [14, 15])
    old_asst_t = _turn([16], [17, 18])  # unsupervised (supervise_last_assistant_only)
    new_user_t = _turn([19], [20, 21])
    new_asst_t = _turn([22], [23, 24, 25])
    ids = sys_t + old_user_t + old_asst_t + new_user_t + new_asst_t
    mask = (
        [False] * len(sys_t)
        + [False] * len(old_user_t)
        + [False] * len(old_asst_t)
        + [False] * len(new_user_t)
        + [False, False] + [True, True, True] + [True, False]
    )
    total = len(ids)
    # Budget fits new_user + new_asst but NOT old_asst: result must be exactly
    # [new_user, new_asst] (old code produced [sys, old_user, new_asst]).
    budget = len(new_user_t) + len(new_asst_t)
    assert budget < total
    out_ids, out_mask = train_sft._truncate_sft_conversation(ids, mask, budget, _IM)
    assert out_ids == new_user_t + new_asst_t
    # The old question/answer turns are gone; the supervised answer directly
    # follows its own question turn (never old_user).
    assert 14 not in out_ids and 15 not in out_ids and 17 not in out_ids
    assert out_ids[: len(new_user_t)] == new_user_t
    # Budget fits sys + new_user + new_asst (skipping old turns): a SYSTEM turn 0
    # may be kept ALONGSIDE the contiguous run ending at new_user (P1-5).
    budget2 = len(sys_t) + len(new_user_t) + len(new_asst_t)
    out2_ids, _ = train_sft._truncate_sft_conversation(
        ids, mask, budget2, _IM, im_end_id=_IE, newline_ids=[_NL], first_turn_role="system"
    )
    assert out2_ids == sys_t + new_user_t + new_asst_t
    # P1-5: the same budget with a NON-system (or unknown) turn 0 must NOT pin
    # turn 0 across the gap — only the contiguous backward run is kept.
    out2b_ids, _ = train_sft._truncate_sft_conversation(
        ids, mask, budget2, _IM, im_end_id=_IE, newline_ids=[_NL], first_turn_role="user"
    )
    assert out2b_ids == new_user_t + new_asst_t
    out2c_ids, _ = train_sft._truncate_sft_conversation(
        ids, mask, budget2, _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out2c_ids == new_user_t + new_asst_t
    # Budget fits ONLY new_asst: P1-5 skips the record rather than emitting a
    # userless [new_asst] turn (never splice onto sys/old_user).
    out3_ids, out3_mask = train_sft._truncate_sft_conversation(
        ids, mask, len(new_asst_t), _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out3_ids == [] and out3_mask == []


def test_pack_truncation_p0_1_oversized_user_turn():
    """P0-1/P1-5 reproduced case: [sys, oversized_user, asst] must not splice the
    answer onto the system turn when the question turn cannot fit whole: the user
    turn is TRUNCATED (header + content tail + im_end) or the record is SKIPPED."""
    sys_t = _turn([11], [12])
    big_user_t = _turn([13], list(range(100, 140)))  # 44 tokens, oversized
    asst_t = _turn([14], [20, 21])
    ids = sys_t + big_user_t + asst_t
    mask = (
        [False] * len(sys_t)
        + [False] * len(big_user_t)
        + [False, False] + [True, True] + [True, False]
    )
    # Budget fits sys + asst but not the oversized user turn whole: the user turn
    # is truncated to header + last content token + closing, ahead of the answer.
    budget = len(sys_t) + len(asst_t)
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids, mask, budget, _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out_ids[:5] == [_IM, 13, 139, _IE, _NL]  # truncated user turn
    assert out_ids[5:] == asst_t
    assert any(out_mask)
    assert 11 not in out_ids and 12 not in out_ids  # sys turn NOT spliced in
    # Budget fits a minimal truncated user turn + a windowed assistant turn
    # (P1-1 round 5 budget split: the assistant keeps at least half the chunk):
    # the user turn is truncated and the assistant turn is windowed behind it.
    out2_ids, out2_mask = train_sft._truncate_sft_conversation(
        ids, mask, len(asst_t) + 3, _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out2_ids[:5] == [_IM, 13, 139, _IE, _NL]  # truncated user turn first
    assert len(out2_ids) <= len(asst_t) + 3
    assert any(out2_mask)
    assert 11 not in out2_ids and 12 not in out2_ids  # sys turn NOT spliced in
    # Budget one token smaller: no room for a minimal truncated user turn ahead
    # of the assistant share -> the record is SKIPPED, never a userless [asst].
    out3_ids, out3_mask = train_sft._truncate_sft_conversation(
        ids, mask, len(asst_t) + 2, _IM, im_end_id=_IE, newline_ids=[_NL]
    )
    assert out3_ids == [] and out3_mask == []
    # Budget fits everything -> no truncation.
    same_ids, _ = train_sft._truncate_sft_conversation(ids, mask, len(ids), _IM)
    assert same_ids == ids


def test_pack_truncation_no_supervised_tokens_returns_empty():
    ids = _turn([11], [12, 13]) + _turn([14], [15])
    mask = [False] * len(ids)
    out_ids, out_mask = train_sft._truncate_sft_conversation(ids, mask, 4, _IM)
    assert out_ids == [] and out_mask == []


def test_packed_blocks_never_start_mid_turn_after_truncation():
    # End-to-end through pack_sft_sequences: every yielded block that begins a
    # truncated conversation starts at a turn boundary token.
    asst_content = list(range(100, 140))
    ids = _turn([11], [12]) + _turn([14], [15]) + [_IM, 17] + asst_content + [_IE, _NL]
    mask = (
        [False] * 5 + [False] * 5 + [False, False] + [True] * len(asst_content) + [True, False]
    )
    blocks = list(
        train_sft.pack_sft_sequences([(ids, mask)], seq_len=16, separator_id=0, pad_id=0,
                                     im_start_id=_IM)
    )
    assert len(blocks) == 1
    x, y = blocks[0]
    assert x.shape == (16,) and y.shape == (16,)
    assert int((y != -100).sum().item()) > 0
    # First input token of the block is the assistant turn's < |im_start| >.
    assert int(x[0].item()) == _IM


# ---------------------------------------------------------------------------
# Addendum e: packing is opt-in; default is isolated per-sample batches
# ---------------------------------------------------------------------------


def test_pack_flag_defaults_to_no_pack():
    assert train_sft.parse_args([]).pack is False
    assert train_sft.parse_args(["--pack"]).pack is True
    assert train_sft.parse_args(["--no-pack"]).pack is False


def test_iter_padded_sft_sequences_isolates_documents():
    tok_ids_a = _turn([11], [12]) + _turn([17], [20, 21])
    mask_a = [False] * 5 + [False, False, True, True, True, False]
    tok_ids_b = _turn([14], [15]) + _turn([17], [22])
    mask_b = [False] * 5 + [False, False, True, True, False]
    blocks = list(
        train_sft.iter_padded_sft_sequences(
            [(tok_ids_a, mask_a), (tok_ids_b, mask_b)], seq_len=16, pad_id=0, im_start_id=_IM
        )
    )
    # One block per conversation (no packing of two documents into one block).
    assert len(blocks) == 2
    for x, y in blocks:
        assert x.shape == (16,) and y.shape == (16,)
    # Block 0 contains only document A tokens (plus zero padding), never B's.
    xa = [int(v) for v in blocks[0][0].tolist()]
    xb = [int(v) for v in blocks[1][0].tolist()]
    assert 15 not in xa and 22 not in xa  # B-only content tokens absent from A's block
    assert 12 in xa and 15 in xb
    # Padding positions are masked to -100.
    assert int((blocks[0][1] == -100).sum().item()) > 0


def test_packed_stream_pack_false_yields_per_sample_batches(tmp_path: Path):
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"question number {i}"},
                      {"role": "assistant", "content": f"answer number {i}"}]}
        for i in range(4)
    ]
    data = _write_jsonl(tmp_path / "sft.jsonl", recs)
    stream = train_sft.PackedSFTStream(
        tok, seq_len=64, batch_size=2, jsonl_path=str(data), seed=1, pack=False
    )
    try:
        x, y = stream.next_batch()
        assert x.shape == (2, 64) and y.shape == (2, 64)
        # Each row is one padded document: row 0 and row 1 differ (two docs).
        assert not torch.equal(x[0], x[1])
        # No cross-document separator packing: each row starts with < |im_start| >.
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        assert int(x[0, 0].item()) == im_start
        assert int(x[1, 0].item()) == im_start
    finally:
        stream.close()


# ---------------------------------------------------------------------------
# P1-8 (train_sft side): supervise_last_assistant_only loss masking
# ---------------------------------------------------------------------------


def test_supervise_last_assistant_only_masks_history_turns():
    tok = _MockTok()
    msgs = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
    ]
    ids, mask = train_sft.format_chatml_with_mask(msgs, tok, assistant_only=True)
    sup_text = tok.decode([t for t, m in zip(ids, mask) if m])
    assert "first answer" in sup_text and "second answer" in sup_text  # legacy: both

    ids2, mask2 = train_sft.format_chatml_with_mask(
        msgs, tok, assistant_only=True, supervise_last_assistant_only=True
    )
    assert ids2 == ids
    sup_text2 = tok.decode([t for t, m in zip(ids2, mask2) if m])
    assert "second answer" in sup_text2
    assert "first answer" not in sup_text2  # history assistant turn NOT supervised
    assert "first question" not in sup_text2 and "second question" not in sup_text2


def test_encode_sft_record_honors_record_level_flag():
    tok = _MockTok()
    rec = {
        "messages": [
            {"role": "user", "content": "q one"},
            {"role": "assistant", "content": "a one"},
            {"role": "user", "content": "q two"},
            {"role": "assistant", "content": "a two"},
        ],
        "supervise_last_assistant_only": True,
    }
    ids, mask = train_sft.encode_sft_record(rec, tok)
    sup_text = tok.decode([t for t, m in zip(ids, mask) if m])
    assert "a two" in sup_text and "a one" not in sup_text
    # Without the flag the legacy behavior supervises both assistant turns.
    rec_plain = {k: v for k, v in rec.items() if k != "supervise_last_assistant_only"}
    ids2, mask2 = train_sft.encode_sft_record(rec_plain, tok)
    sup_text2 = tok.decode([t for t, m in zip(ids2, mask2) if m])
    assert "a one" in sup_text2 and "a two" in sup_text2


# ---------------------------------------------------------------------------
# Addendum a: normalize_number hardening
# ---------------------------------------------------------------------------


def test_normalize_number_rejects_degenerate_inputs():
    # Huge exponents must return None quickly (old code hung/OOMed on int()).
    assert eval_reasoning.normalize_number("1e999999") is None
    assert eval_reasoning.normalize_number("1e-999999") is None
    assert eval_reasoning.normalize_number("9" * 200) is None
    assert eval_reasoning.normalize_number("1e20") is None  # exponent > 12
    assert eval_reasoning.normalize_number("NaN") is None
    assert eval_reasoning.normalize_number("Infinity") is None
    assert eval_reasoning.normalize_number("0x10") is None
    assert eval_reasoning.normalize_number("1.2.3.4") is None
    assert eval_reasoning.normalize_number("") is None
    assert eval_reasoning.normalize_number(None) is None
    # Small scientific notation still normalizes.
    assert eval_reasoning.normalize_number("1e5") == "100000"
    assert eval_reasoning.normalize_number("1.5e2") == "150"
    # Legacy plain-number behavior preserved.
    assert eval_reasoning.normalize_number("1,234.56") == "1234.56"
    assert eval_reasoning.normalize_number("$5") == "5"
    assert eval_reasoning.normalize_number("50%") == "50"
    assert eval_reasoning.normalize_number("3.50") == "3.5"
    assert eval_reasoning.normalize_number("0") == "0"
    assert eval_reasoning.normalize_number("-4") == "-4"
    assert eval_reasoning.normalize_number("(42)") == "42"


# ---------------------------------------------------------------------------
# Addendum b: acc_given_extracted
# ---------------------------------------------------------------------------


def _reasoning_item(task: str, idx: int, target: str) -> eval_reasoning.ReasoningItem:
    return eval_reasoning.ReasoningItem(
        task=task, item_id=f"{task}-{idx}", prompt=f"p{idx}?", target=target
    )


def test_acc_given_extracted_per_task_result():
    items = [_reasoning_item("gsm8k", i, t) for i, t in enumerate(["4", "5", "7"])]
    raw = [
        "reasoning\n#### 4",   # extracted + correct
        "reasoning\n#### 6",   # extracted + wrong
        "no digits here",      # not extracted
    ]
    res = eval_reasoning.score_task_outputs("gsm8k", items, raw, 0.01)
    assert res["n"] == 3
    assert res["extracted"] == 2
    assert res["acc"] == pytest.approx(1 / 3)
    assert res["extract_rate"] == pytest.approx(2 / 3)
    assert res["acc_given_extracted"] == pytest.approx(1 / 2)
    # Nothing extracted -> acc_given_extracted is 0.0 (never NaN/div-zero).
    res2 = eval_reasoning.score_task_outputs(
        "gsm8k", items, ["no digits", "still none", "empty"], 0.01
    )
    assert res2["extracted"] == 0
    assert res2["acc_given_extracted"] == 0.0


# ---------------------------------------------------------------------------
# Addendum d: negation-aware bbh_bool extraction
# ---------------------------------------------------------------------------


def test_bbh_bool_negation_aware_extraction():
    # Trailing negated keywords must not be read as the bare keyword.
    assert eval_reasoning.extract_bool_answer("The statement is not true") == "False"
    assert eval_reasoning.extract_bool_answer("The statement is not false") == "True"
    assert eval_reasoning.extract_bool_answer("It is isn't true") == "False"
    # Plain keywords still extract normally.
    assert eval_reasoning.extract_bool_answer("True") == "True"
    assert eval_reasoning.extract_bool_answer("the answer is False") == "False"
    assert eval_reasoning.extract_bool_answer("after review, it is true") == "True"
    # Boxed path is negation-aware too.
    assert eval_reasoning.extract_bool_answer("\\boxed{not true}") == "False"
    assert eval_reasoning.extract_bool_answer("no keyword at all") is None


# ---------------------------------------------------------------------------
# P1-4: merge_wise_ft loop-monotonicity gate + chunked retention probe
# ---------------------------------------------------------------------------


def test_extract_loop_accs_shapes():
    # eval_reasoning.py --num-loops 4,6,8 shape.
    reasoning = {"runs": [
        {"num_loops": 4, "mean_acc": 0.5},
        {"num_loops": 6, "mean_acc": 0.55},
        {"num_loops": 8, "mean_acc": 0.6},
    ]}
    assert merge_wise_ft.extract_loop_accs(reasoning) == {4: 0.5, 6: 0.55, 8: 0.6}
    # eval_mc.py --loop-ensemble shape (averaged over tasks).
    mc = {"tasks": [
        {"ensemble": {"per_loop": [{"num_loops": 4, "acc": 0.4}, {"num_loops": 8, "acc": 0.5}]}},
        {"ensemble": {"per_loop": [{"num_loops": 4, "acc": 0.6}, {"num_loops": 8, "acc": 0.7}]}},
    ]}
    accs = merge_wise_ft.extract_loop_accs(mc)
    assert accs[4] == pytest.approx(0.5) and accs[8] == pytest.approx(0.6)
    # Single-loop summaries yield no loop data.
    assert merge_wise_ft.extract_loop_accs({"mean_acc_norm": 0.5}) == {}
    assert merge_wise_ft.extract_loop_accs({"runs": [{"mean_acc": 0.5}]}) == {}


def _loop_summary(r4: float, r8: float, headline: float) -> dict:
    return {
        "runs": [
            {"num_loops": 4, "mean_acc": r4},
            {"num_loops": 8, "mean_acc": r8},
        ],
        "mean_acc": headline,
    }


def test_eval_gate_loop_monotonicity():
    base = _loop_summary(0.50, 0.60, 0.55)
    # Candidate wins everywhere -> promote, loop check logged.
    good = merge_wise_ft.eval_gate_decision(_loop_summary(0.52, 0.62, 0.57), base)
    assert good["promote"] is True
    assert good["loop_check"]["ok"] is True
    assert good["loop_check"]["candidate_r_hi"] == 0.62
    # Candidate r=8 drops below its own r=4 -> monotonicity reject.
    nonmono = merge_wise_ft.eval_gate_decision(_loop_summary(0.58, 0.50, 0.56), base)
    assert nonmono["promote"] is False
    assert nonmono["reason"] == "loop_monotonicity"
    # Candidate r=8 regresses vs baseline r=8 -> non-regression reject.
    regress = merge_wise_ft.eval_gate_decision(_loop_summary(0.51, 0.55, 0.56), base)
    assert regress["promote"] is False
    assert regress["reason"] == "loop_r8_below_baseline"
    # Tolerance relaxes the check.
    tol_ok = merge_wise_ft.eval_gate_decision(
        _loop_summary(0.51, 0.55, 0.56), base, loop_tol=0.10
    )
    assert tol_ok["promote"] is True
    # Single-loop summaries skip the loop check entirely (legacy behavior).
    plain = merge_wise_ft.eval_gate_decision({"mean_acc": 0.6}, {"mean_acc": 0.5})
    assert plain["promote"] is True and "loop_check" not in plain


def test_eval_gate_cli_loop_tol_arg():
    args = merge_wise_ft.parse_args(["--eval-gate", "--eval-loop-tol", "0.05"])
    assert args.eval_loop_tol == 0.05
    assert merge_wise_ft.parse_args(["--eval-gate"]).eval_loop_tol is None


def test_retention_probe_chunk_slicing_equivalence():
    """Chunk-sliced fp32 upcast must give identical results to full-tensor stacking."""
    torch.manual_seed(0)
    base_sd = {"engram_table": torch.randn(16, 8), "engram_gate": torch.randn(16, 8),
               "other_weight": torch.randn(4, 4)}
    ft_sd = {k: v.clone() for k, v in base_sd.items()}
    # Make some rows exclusive to each source.
    ft_sd["engram_table"][:8] += 5.0
    base_sd["engram_table"][8:] += 5.0
    merged = {k: (base_sd[k] + ft_sd[k]) / 2 for k in base_sd}
    merged["other_weight"] = base_sd["other_weight"]
    small = merge_wise_ft.engram_exclusive_retention(
        [base_sd, ft_sd], merged, chunk_rows=4
    )
    large = merge_wise_ft.engram_exclusive_retention(
        [base_sd, ft_sd], merged, chunk_rows=1000
    )
    assert small["retention"] == large["retention"]
    assert small["contested_rows"] == large["contested_rows"]
    assert small["retained_rows"] == large["retained_rows"]
    assert small["per_key"] == large["per_key"]
    # Non-finite values still fail loudly on the chunked path.
    bad = {k: v.clone() for k, v in ft_sd.items()}
    bad["engram_table"][0, 0] = float("nan")
    with pytest.raises(merge_wise_ft.RetentionGateError):
        merge_wise_ft.engram_exclusive_retention([base_sd, bad], merged, chunk_rows=4)


# ---------------------------------------------------------------------------
# P1-4: run_stage3_sft.sh wiring
# ---------------------------------------------------------------------------


def _run_runner(tmp_path: Path, extra_args: list[str], env_extra: dict | None = None):
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh"),
         "--variant", "looped_engram_50m_v4",
         "--stage2-ckpt", str(tmp_path / "s2.pt"),
         "--data-dir", str(data_dir),
         "--work-root", str(tmp_path / "run"),
         "--dry-run", *extra_args],
        capture_output=True, text=True, cwd=REPO_ROOT, env=env,
    )


def test_run_stage3_sft_sh_bash_syntax():
    res = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "scripts" / "run_stage3_sft.sh")],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr


def test_run_stage3_sft_sh_multi_loop_eval_wiring(tmp_path: Path):
    res = _run_runner(tmp_path, [])
    assert res.returncode == 0, res.stderr
    out = res.stdout
    reasoning_lines = [ln for ln in out.splitlines() if "eval_reasoning.py" in ln]
    mc_lines = [ln for ln in out.splitlines() if "eval_mc.py" in ln]
    assert reasoning_lines and mc_lines
    # Every stage-3 eval measures r=4->r=8 (P1-4).
    for ln in reasoning_lines:
        assert "--num-loops 4,6,8" in ln, ln
    for ln in mc_lines:
        # eval_mc.py --num-loops is a single int; its multi-loop form is
        # --loop-ensemble (per-loop accs feed the monotonicity gate).
        assert "--loop-ensemble 4,6,8" in ln, ln
    # Env override respected.
    res2 = _run_runner(tmp_path, [], env_extra={"EVAL_NUM_LOOPS": "2,4"})
    assert res2.returncode == 0, res2.stderr
    assert "--num-loops 2,4" in res2.stdout
    assert "--loop-ensemble 2,4" in res2.stdout


def test_run_stage3_sft_sh_keep_engram_default(tmp_path: Path):
    # Default (no engram alpha configured): keep engram tables from ft.
    res = _run_runner(tmp_path, ["--enable-wise-ft"])
    assert res.returncode == 0, res.stderr
    merge_lines = [ln for ln in res.stdout.splitlines() if "merge_wise_ft.py" in ln
                   and "--base-ckpt" in ln]
    assert merge_lines
    assert any("--keep-engram-from ft" in ln for ln in merge_lines)
    assert not any("--engram-alpha" in ln for ln in merge_lines)
    # Explicit engram alpha wins and suppresses the keep-engram default.
    res2 = _run_runner(tmp_path, ["--enable-wise-ft"], env_extra={"WISE_FT_ENGRAM_ALPHA": "0.5"})
    assert res2.returncode == 0, res2.stderr
    merge_lines2 = [ln for ln in res2.stdout.splitlines() if "merge_wise_ft.py" in ln
                    and "--base-ckpt" in ln]
    assert any("--engram-alpha 0.5" in ln for ln in merge_lines2)
    assert not any("--keep-engram-from" in ln for ln in merge_lines2)
    # Explicit keep-engram-from is honored.
    res3 = _run_runner(tmp_path, ["--enable-wise-ft"],
                       env_extra={"WISE_FT_KEEP_ENGRAM_FROM": "base"})
    assert res3.returncode == 0, res3.stderr
    assert "--keep-engram-from base" in res3.stdout


# ---------------------------------------------------------------------------
# P1-5: _last_number clean-plain-number guard + circular verify counting
# ---------------------------------------------------------------------------


def test_last_number_rejects_fractions_and_latex():
    assert p3._last_number("1/2") is None          # denominator must not leak
    assert p3._last_number("\\frac{1}{2}") is None
    assert p3._last_number("\\boxed{5}") is None
    assert p3._last_number("72") == "72"
    assert p3._last_number("the answer is 42") == "42"
    assert p3._last_number("answer is 3.5.") == "3.5"
    assert p3._last_number("$1,234.56") == "1234.56"
    assert p3._last_number("48+24=72") == "72"
    # Glued-to-word matches are skipped in favor of earlier clean numbers.
    assert p3._last_number("x1/2 and 7") == "7"
    assert p3._last_number("abc123") is None
    assert p3._last_number("") is None


def _verify(rec, tag, row):
    from collections import Counter

    reject_reasons: Counter = Counter()
    verify_stats = {
        "passed": 0, "extractable_only": 0, "dropped_wrong": 0,
        "dropped_no_pred": 0, "dropped_no_gold": 0, "skipped_no_gt_source": 0,
    }
    ok = p3.verify_formatted_outcome(tag, row, rec, reject_reasons, verify_stats)
    return ok, reject_reasons, verify_stats


def test_circular_gold_counted_as_extractable_only():
    tok = _MockTok()
    # metamath: gold self-extracted from the same response -> circular.
    mm_row = {
        "query": "What is 2+2?",
        "response": "Add the numbers. The answer is: 4",
    }
    out = p3.format_metamath_row(mm_row, tok, min_think_tokens=1)
    assert out is not None
    rec, _, _ = out
    ok, rj, vs = _verify(rec, "metamath", mm_row)
    assert ok is True
    assert vs["extractable_only"] == 1
    assert vs["passed"] == 0  # never counted as a verified pass (P1-5)
    # openmath_cot: independent expected_answer gold -> real pass.
    om_row = {"problem": "p?", "generated_solution": "r \\boxed{5}", "expected_answer": "5"}
    rec2, _, _ = p3.format_openmath_row(om_row, tok)
    ok2, _, vs2 = _verify(rec2, "openmath_cot", om_row)
    assert ok2 is True and vs2["passed"] == 1 and vs2["extractable_only"] == 0


# ---------------------------------------------------------------------------
# P1-6: eval task fields + strict/fail-closed decontamination
# ---------------------------------------------------------------------------


def test_eval_prompt_fields_new_tasks():
    for task, ds_id in [
        ("arc_challenge", "allenai/ai2_arc"),
        ("sciq", "allenai/sciq"),
        ("lambada", "EleutherAI/lambada_openai"),
        ("math500", "HuggingFaceH4/MATH-500"),
        ("mmlu_pro", "TIGER-Lab/MMLU-Pro"),
    ]:
        ds, config, split, fn = p3._eval_prompt_fields(task)
        assert ds == ds_id and split == "test" and callable(fn)
    for task in ("arc_challenge", "sciq", "lambada", "math500", "mmlu_pro"):
        assert task in p3.DEFAULT_EVAL_TASKS
    with pytest.raises(ValueError):
        p3._eval_prompt_fields("not_a_task")


def test_build_contamination_filter_strict_tasks_abort_loudly():
    # Unknown explicitly-requested task -> abort (P1-6).
    with pytest.raises(ValueError, match="failed to index"):
        p3.build_contamination_filter(
            eval_tasks=["not_a_task"], strict_tasks=["not_a_task"], verbose=False
        )
    # P1-7: default (non-explicit) tasks now ALSO fail closed by default.
    with pytest.raises(ValueError, match="failed to index"):
        p3.build_contamination_filter(eval_tasks=["not_a_task"], verbose=False)
    # ... unless --allow-partial-decontam is explicitly passed, which degrades
    # non-explicit default tasks to a warning.
    cf = p3.build_contamination_filter(
        eval_tasks=["not_a_task"], verbose=False, allow_partial=True
    )
    assert cf.num_eval_items == 0
    # Explicit tasks stay strict even with allow_partial=True.
    with pytest.raises(ValueError, match="failed to index"):
        p3.build_contamination_filter(
            eval_tasks=["not_a_task"], strict_tasks=["not_a_task"],
            verbose=False, allow_partial=True,
        )


def test_main_fails_closed_on_empty_decontam_index(tmp_path: Path, monkeypatch):
    import tokenizer_utils
    from reasoning_tasks import ContaminationFilter

    monkeypatch.setattr(tokenizer_utils, "load_qwen_tokenizer", lambda: _MockTok())
    monkeypatch.setattr(
        p3, "build_contamination_filter",
        lambda **kw: ContaminationFilter(ngram_size=13, overlap_threshold=0.75),
    )
    with pytest.raises(SystemExit, match="num_eval_items == 0"):
        p3.main(["--stage", "3a", "--out-dir", str(tmp_path / "out")])


# ---------------------------------------------------------------------------
# P2-1: think-tag double-wrap guard + accurate has_think
# ---------------------------------------------------------------------------


def test_think_tag_balance_helper():
    assert p3._think_tags_balanced("<think>a</think>") is True
    assert p3._think_tags_balanced("plain text") is True
    assert p3._think_tags_balanced("<think>a</think> mid <think>b</think>") is True
    assert p3._think_tags_balanced("<think><think>a</think></think>") is False
    assert p3._think_tags_balanced("<think>unclosed") is False
    assert p3._think_tags_balanced("stray </think> close") is False


def test_format_think_response_never_double_wraps():
    out = p3.format_think_response("step <think> nested", "#### 4")
    assert out.count("<think>") == 1
    assert out.count("</think>") == 1
    assert out.startswith("<think>\n")
    # Well-formed input is unchanged.
    assert p3.format_think_response("clean trace", "#### 4") == (
        "<think>\nclean trace\n</think>\n#### 4"
    )


def test_openmath_row_rejects_unbalanced_think_tags():
    tok = _MockTok()
    row = {
        "problem": "p?",
        "generated_solution": "<think>unclosed trace with no close",
        "expected_answer": "2",
    }
    assert p3.format_openmath_row(row, tok) is None
    # Nested tags inside an extracted block are also rejected.
    row2 = {
        "problem": "p?",
        "generated_solution": "<think><think>nested</think></think> tail",
        "expected_answer": "2",
    }
    assert p3.format_openmath_row(row2, tok) is None


def test_openr1_row_has_think_computed_accurately():
    tok = _MockTok()
    with_think = {
        "problem": "p?",
        "solution": "<think>reasoning</think>\n\\boxed{4}",
        "answer": "4",
    }
    out = p3.format_openr1_row(with_think, tok)
    assert out is not None
    assert out[0]["has_think"] is True
    without_think = {"problem": "p?", "solution": "plain solution", "answer": "4"}
    out2 = p3.format_openr1_row(without_think, tok)
    assert out2 is not None
    assert out2[0]["has_think"] is False
    # Unbalanced tags in the solution are rejected (P2-1).
    bad = {"problem": "p?", "solution": "<think>unclosed", "answer": "4"}
    assert p3.format_openr1_row(bad, tok) is None


# ---------------------------------------------------------------------------
# P1-8: rft post-truncation history writeback
# ---------------------------------------------------------------------------


def test_truncate_conversation_drops_oldest_turns():
    tok = _MockTok()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2 final"},
    ]
    # Turn lens: sys 5, u1 5, a1 5, u2 6; assistant_prefix 2.
    # Budget 13 keeps system + last user turn only.
    eff, info = rft.truncate_conversation_to_prompt_budget(tok, msgs, 13)
    assert [m["content"] for m in eff] == ["sys", "u2 final"]
    assert info["dropped_history_turns"] == 2
    assert info["mid_truncated_last_turn"] is False
    # Budget 18 keeps system + assistant + last user (drops only u1).
    eff2, info2 = rft.truncate_conversation_to_prompt_budget(tok, msgs, 18)
    assert [m["content"] for m in eff2] == ["sys", "a1", "u2 final"]
    assert info2["dropped_history_turns"] == 1
    # Generous budget changes nothing.
    eff3, info3 = rft.truncate_conversation_to_prompt_budget(tok, msgs, 1000)
    assert [m["content"] for m in eff3] == ["sys", "u1", "a1", "u2 final"]
    assert info3["dropped_history_turns"] == 0


def test_truncate_conversation_mid_turn_splice_stays_within_budget():
    tok = _MockTok()
    long_content = " ".join(f"w{i}" for i in range(60))
    msgs = [{"role": "user", "content": long_content}]
    eff, info = rft.truncate_conversation_to_prompt_budget(tok, msgs, 24)
    assert info["mid_truncated_last_turn"] is True
    assert len(eff) == 1 and eff[0]["role"] == "user"
    # The spliced content re-encodes within the budget (writeback is faithful).
    ids = tok.encode(eff[0]["content"], add_special_tokens=False)
    assert len(ids) < 60


class _StubChatGeneratorWithBudget:
    """Multi-turn stub exposing tokenizer + max_prompt_len like RolloutGenerator."""

    def __init__(self, tok, max_prompt_len, script):
        self.tokenizer = tok
        self.max_prompt_len = max_prompt_len
        self.script = script
        self.chat_calls: list[list[list[dict]]] = []
        self.generate_prompts: list[str] = []

    def generate_chat(self, conversations):
        self.chat_calls.append([[dict(m) for m in c] for c in conversations])
        return [list(self.script(c[-1]["content"])) for c in conversations]

    def generate(self, prompts):
        self.generate_prompts.extend(prompts)
        return [list(self.script(p)) for p in prompts]


def test_run_rft_multi_turn_writes_post_truncation_history(tmp_path: Path):
    tok = _MockTok()
    row = {
        "messages": [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "2+2 is 4. #### 4"},
            {"role": "user", "content": "and what is 3+3?"},
        ],
        "source": "tulu3",
        "answer": "6",
        "task": "gsm8k",
    }
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [row])

    def script(prompt: str) -> list[str]:
        return ["#### 6", "#### 5"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "2",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--multi-turn",
        "--seed", "42",
    ])
    # Tight prompt budget forces history truncation (P1-8).
    gen = _StubChatGeneratorWithBudget(tok, max_prompt_len=24, script=script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    assert manifest["multi_turn"] is True
    assert manifest["multi_turn_dropped_history_turns"] >= 1

    conv = gen.chat_calls[0][0]
    rows = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")
    assert len(rows) == 1
    rec = rows[0]
    # The written record matches the conversation the model actually conditioned on.
    assert [m["content"] for m in rec["messages"][:-1]] == [m["content"] for m in conv]
    assert rec["messages"][-1]["content"] == "#### 6"
    # Dropped history turns are absent from the record.
    assert all("2+2 is 4" not in m["content"] for m in rec["messages"][:-1])
    # No surviving history assistant turn -> flag off; rft metadata consistent.
    assert rec["supervise_last_assistant_only"] is False
    assert rec["rft"]["history_turns"] == len(conv) - 1


def test_run_rft_multi_turn_flags_surviving_history_assistant_turns(tmp_path: Path):
    tok = _MockTok()
    row = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1 #### 1"},
            {"role": "user", "content": "q2"},
        ],
        "source": "tulu3",
        "answer": "2",
        "task": "gsm8k",
    }
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [row])

    def script(prompt: str) -> list[str]:
        return ["#### 2"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--multi-turn",
        "--seed", "42",
    ])
    # Generous budget: full history (incl. the assistant turn) survives.
    gen = _StubChatGeneratorWithBudget(tok, max_prompt_len=4096, script=script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    assert manifest["multi_turn_dropped_history_turns"] == 0
    rec = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")[0]
    # History assistant turn survives -> record must mark supervise_last_assistant_only
    # so train_sft.py does not supervise the unverified history turn.
    assert rec["supervise_last_assistant_only"] is True
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant", "user", "assistant"]
    # And train_sft really masks the history assistant turn for such records.
    ids, mask = train_sft.encode_sft_record(rec, tok)
    sup_text = tok.decode([t for t, m in zip(ids, mask) if m])
    assert "a1" not in sup_text
    assert "#### 2" in sup_text


# ---------------------------------------------------------------------------
# P0-2: sympy DoS/OOM/hang pre-guard
# ---------------------------------------------------------------------------


def test_sympy_input_safe_guard():
    assert eval_reasoning._sympy_input_safe("1/2") is True
    assert eval_reasoning._sympy_input_safe("x^2 + 2x + 1") is True
    assert eval_reasoning._sympy_input_safe("1e5") is True
    assert eval_reasoning._sympy_input_safe("2^{10}") is True
    assert eval_reasoning._sympy_input_safe("1e999999") is False
    assert eval_reasoning._sympy_input_safe("1e-500000") is False
    assert eval_reasoning._sympy_input_safe("1e17") is False
    assert eval_reasoning._sympy_input_safe("10**50000") is False
    assert eval_reasoning._sympy_input_safe("10**99999999") is False
    assert eval_reasoning._sympy_input_safe("9^{9^9}") is False
    assert eval_reasoning._sympy_input_safe("9" * 100) is False  # >64 digit run
    assert eval_reasoning._sympy_input_safe("x" * 200) is False  # >128 chars
    assert eval_reasoning._sympy_input_safe("") is False


def test_sympy_guard_fast_no_hang():
    """P0-2: degenerate inputs must return quickly (<5ms each), never hang/OOM."""
    payloads = ["10**50000", "10**99999999", "9^{9^9}", "1e-500000", "1e999999"]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False
        assert elapsed < 0.005, f"{payload!r} took {elapsed*1000:.1f}ms"
    # _try_sympy_equal abstains (None) on guarded input without importing sympy.
    assert eval_reasoning._try_sympy_equal("10**50000", "1") is None
    assert eval_reasoning._try_sympy_equal("9^{9^9}", "9^{9^9}") is None


# ---------------------------------------------------------------------------
# P1-3: bbh_bool clause-bounded negation (all reproduced cases)
# ---------------------------------------------------------------------------


def test_bbh_bool_clause_bounded_negation_cases():
    # Clause boundaries must block negation (reproduced cases).
    assert eval_reasoning.extract_bool_answer("No, false.") == "False"
    assert eval_reasoning.extract_bool_answer("Is it false? No, true.") == "True"
    assert eval_reasoning.extract_bool_answer("Step 3: done. No\nTrue") == "True"
    # Same-clause negation flips.
    assert eval_reasoning.extract_bool_answer("the claim is not true") == "False"
    assert eval_reasoning.extract_bool_answer("it isn't true") == "False"
    assert eval_reasoning.extract_bool_answer("it is not true") == "False"
    assert eval_reasoning.extract_bool_answer("this cannot be true") == "False"
    assert eval_reasoning.extract_bool_answer("never true") == "False"
    assert eval_reasoning.extract_bool_answer("the claim is not false") == "True"
    # Double negation cancels.
    assert eval_reasoning.extract_bool_answer("not not true") == "True"
    # Hedged negations and neither/nor abstain.
    assert eval_reasoning.extract_bool_answer("neither true nor false") is None
    assert eval_reasoning.extract_bool_answer("not always true") is None
    assert eval_reasoning.extract_bool_answer("not necessarily true") is None
    # Negator too far from the keyword does not flip.
    assert eval_reasoning.extract_bool_answer("i did not say the answer is true") == "True"
    # Plain keywords unchanged.
    assert eval_reasoning.extract_bool_answer("True") == "True"
    assert eval_reasoning.extract_bool_answer("the answer is False") == "False"


# ---------------------------------------------------------------------------
# P1-4: no-pack real-token budget
# ---------------------------------------------------------------------------


def _tiny_sft_args(data: Path, out_dir: Path, extra: list[str]) -> list[str]:
    base = [
        "--variant", "looped_engram_50m_v4",
        "--sft-data", str(data),
        "--out-dir", str(out_dir),
        "--device", "cpu", "--dtype", "fp32",
        "--no-compile", "--no-fused-ops", "--ce-backend", "chunked",
        "--seq-len", "32", "--batch-size", "1", "--grad-accum", "1",
        "--log-every", "1", "--save-every", "0",
        "--prefetch-batches", "0", "--ce-chunk-size", "16",
        "--min-loops", "2", "--max-loops", "4",
    ]
    return base + extra


def test_no_pack_real_token_budget_delivered(tmp_path: Path):
    """P1-4: --max-tokens in no-pack mode must deliver the full REAL budget."""
    tok = _MockTok()
    # Short conversations: ~14 real tokens each vs 32 padded -> ratio ~0.44.
    recs = [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i} #### {i}"}]}
        for i in range(6)
    ]
    data = _write_jsonl(tmp_path / "d.jsonl", recs)
    args = train_sft.parse_args(_tiny_sft_args(data, tmp_path / "out", [
        "--max-tokens", "120",  # no --max-steps: budget-driven
    ]))
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ck = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    # Real tokens delivered must reach the requested budget (padded accounting
    # would have delivered only ~120 * ratio).
    assert ck["tokens_seen"] >= 120, f"tokens_seen={ck['tokens_seen']}"
    # And the accounting is real, not padded: 32 padded tokens per step would
    # give a multiple of 32 per step; real counts are not.
    assert ck["tokens_seen"] % 32 != 0 or ck["step"] == 0


def test_no_pack_max_steps_counts_real_tokens(tmp_path: Path):
    """P1-4: with explicit --max-steps, tokens_seen counts real (not padded)."""
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i} #### {i}"}]}
        for i in range(6)
    ]
    data = _write_jsonl(tmp_path / "d.jsonl", recs)
    args = train_sft.parse_args(_tiny_sft_args(data, tmp_path / "out", ["--max-steps", "2"]))
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ck = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    # 2 steps x 1 x 1 x 32 padded = 64; real tokens must be strictly less.
    assert 0 < ck["tokens_seen"] < 64
    # Pack mode keeps the legacy padded accounting exactly.
    args_pack = train_sft.parse_args(_tiny_sft_args(data, tmp_path / "outp", [
        "--max-steps", "2", "--pack",
    ]))
    res_pack = train_sft.train_sft(args_pack, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ck_pack = torch.load(res_pack["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ck_pack["tokens_seen"] == 2 * 1 * 1 * 32


def test_stream_real_tokens_and_state_roundtrip(tmp_path: Path):
    """P1-4/P2-12: stream tracks real tokens and persists pack mode in state."""
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"question number {i}"},
                      {"role": "assistant", "content": f"answer number {i}"}]}
        for i in range(4)
    ]
    data = _write_jsonl(tmp_path / "sft.jsonl", recs)
    # P2-12: constructor default aligns with the CLI (no-pack).
    stream = train_sft.PackedSFTStream(tok, seq_len=64, batch_size=2, jsonl_path=str(data), seed=1)
    try:
        assert stream.pack is False
        stream.next_batch()
        stream.next_batch()
        assert 0 < stream.real_tokens_yielded < 2 * 2 * 64  # real < padded
        state = stream.state_dict()
        assert state["pack"] is False
        assert state["real_tokens_yielded"] == stream.real_tokens_yielded
        # Resume restores the real-token counter exactly.
        stream2 = train_sft.PackedSFTStream(tok, seq_len=64, batch_size=2, jsonl_path=str(data), seed=1)
        try:
            stream2.load_state_dict(state)
            assert stream2.real_tokens_yielded == state["real_tokens_yielded"
            ]
            # P2-12: resuming with a different pack mode fails loudly.
            stream3 = train_sft.PackedSFTStream(
                tok, seq_len=64, batch_size=2, jsonl_path=str(data), seed=1, pack=True
            )
            try:
                with pytest.raises(ValueError, match="pack"):
                    stream3.load_state_dict(state)
            finally:
                stream3.close()
        finally:
            stream2.close()
    finally:
        stream.close()


# ---------------------------------------------------------------------------
# P1-5: _last_number gate hardening
# ---------------------------------------------------------------------------


def test_last_number_gate_cases():
    # Spaced/mixed fractions and exponents are rejected (no denominator leak).
    assert p3._last_number("1 / 2") is None
    assert p3._last_number("2+1/2") is None
    assert p3._last_number("2^3") is None
    assert p3._last_number("10**5") is None
    assert p3._last_number("2 ^ 3") is None
    # No fallback to an earlier number in the sentence.
    assert p3._last_number("We have 3 apples, so each gets 1/2") is None
    # Huge digit runs return None cleanly (no ValueError from the int limit).
    start = time.perf_counter()
    assert p3._last_number("9" * 5000) is None
    assert time.perf_counter() - start < 0.05
    assert p3._last_number("9" * 65) is None
    assert p3._last_number("9" * 64) == "9" * 64
    # Clean numbers still work.
    assert p3._last_number("72") == "72"
    assert p3._last_number("the answer is 42") == "42"
    assert p3._last_number("48+24=72") == "72"
    assert p3._last_number("x1/2 and 7") == "7"
    assert p3._last_number("$1,234.56") == "1234.56"


# ---------------------------------------------------------------------------
# P1-6/P2-9: eval-gate loop pair auto-detect, missing/NaN fails, acc_norm
# ---------------------------------------------------------------------------


def test_eval_gate_missing_or_nan_candidate_loop_fails():
    base = _loop_summary(0.50, 0.60, 0.55)
    # Candidate has no multi-loop results at all -> MUST fail (never skip).
    cand_single = {"runs": [{"mean_acc": 0.9}], "mean_acc": 0.9}
    dec = merge_wise_ft.eval_gate_decision(cand_single, base)
    assert dec["promote"] is False
    assert dec["reason"].startswith("loop_metric_missing")
    # Candidate missing r=8 specifically.
    cand_partial = {"runs": [{"num_loops": 4, "mean_acc": 0.9}], "mean_acc": 0.9}
    dec2 = merge_wise_ft.eval_gate_decision(cand_partial, base)
    assert dec2["promote"] is False and dec2["reason"].startswith("loop_metric_missing")
    # Candidate r=8 is NaN -> filtered out by extract_loop_accs -> missing -> fail.
    cand_nan = {
        "runs": [{"num_loops": 4, "mean_acc": 0.9}, {"num_loops": 8, "mean_acc": float("nan")}],
        "mean_acc": 0.9,
    }
    dec3 = merge_wise_ft.eval_gate_decision(cand_nan, base)
    assert dec3["promote"] is False and dec3["reason"].startswith("loop_metric_missing")
    # Single-loop baseline -> legacy skip (no loop_check).
    dec4 = merge_wise_ft.eval_gate_decision({"mean_acc": 0.6}, {"mean_acc": 0.5})
    assert dec4["promote"] is True and "loop_check" not in dec4


def test_eval_gate_loop_pair_auto_detect_custom_loops():
    # Custom EVAL_NUM_LOOPS=2,4: pair auto-detected as (2, 4) from the baseline.
    base = {"runs": [{"num_loops": 2, "mean_acc": 0.5}, {"num_loops": 4, "mean_acc": 0.6}],
            "mean_acc": 0.55}
    good = merge_wise_ft.eval_gate_decision(
        {"runs": [{"num_loops": 2, "mean_acc": 0.52}, {"num_loops": 4, "mean_acc": 0.62}],
         "mean_acc": 0.57},
        base,
    )
    assert good["promote"] is True
    assert good["loop_check"]["r_lo"] == 2 and good["loop_check"]["r_hi"] == 4
    bad = merge_wise_ft.eval_gate_decision(
        {"runs": [{"num_loops": 2, "mean_acc": 0.52}], "mean_acc": 0.57}, base
    )
    assert bad["promote"] is False and bad["reason"].startswith("loop_metric_missing")
    # Explicit loop_pair overrides auto-detect.
    dec = merge_wise_ft.eval_gate_decision(
        {"runs": [{"num_loops": 2, "mean_acc": 0.52}, {"num_loops": 4, "mean_acc": 0.62}],
         "mean_acc": 0.57},
        base,
        loop_pair=(2, 4),
    )
    assert dec["promote"] is True and dec["loop_check"]["r_hi"] == 4
    # CLI parsing of --eval-loop-pair.
    args = merge_wise_ft.parse_args(["--eval-gate", "--eval-loop-pair", "2,4"])
    assert args.eval_loop_pair == "2,4"
    rc = merge_wise_ft.main(["--eval-gate", "--eval-loop-pair", "bogus",
                              "--candidate-eval-json", "x", "--baseline-eval-json", "y"])
    assert rc == 2


def test_extract_loop_accs_acc_norm_fallback_and_bool_reject():
    # acc_norm preferred over acc (P2-9).
    mc = {"tasks": [{"ensemble": {"per_loop": [
        {"num_loops": 4, "acc": 0.1, "acc_norm": 0.7},
        {"num_loops": 8, "acc": 0.2},  # no acc_norm -> fallback to acc
    ]}}]}
    accs = merge_wise_ft.extract_loop_accs(mc)
    assert accs[4] == pytest.approx(0.7)
    assert accs[8] == pytest.approx(0.2)
    # acc_norm present but NaN -> falls back to acc.
    mc_nan = {"tasks": [{"ensemble": {"per_loop": [
        {"num_loops": 4, "acc": 0.3, "acc_norm": float("nan")},
    ]}}]}
    assert merge_wise_ft.extract_loop_accs(mc_nan)[4] == pytest.approx(0.3)
    # Bool num_loops/acc are rejected (bool is an int subclass).
    mc_bool = {"runs": [{"num_loops": True, "mean_acc": 0.5},
                        {"num_loops": 4, "mean_acc": True}]}
    assert merge_wise_ft.extract_loop_accs(mc_bool) == {}


# ---------------------------------------------------------------------------
# P1-7: decontam 0-row tasks fail closed
# ---------------------------------------------------------------------------


def test_decontam_zero_row_task_fails_closed(monkeypatch):
    fake = types.ModuleType("datasets")

    def fake_load_dataset(*a, **k):
        return iter([])  # empty split -> 0 rows indexed

    fake.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)
    # Default (non-explicit) task with 0 rows -> fail closed by default (P1-7).
    with pytest.raises(ValueError, match="failed to index"):
        p3.build_contamination_filter(eval_tasks=["gsm8k"], verbose=False)
    # allow_partial degrades it to a warning.
    cf = p3.build_contamination_filter(
        eval_tasks=["gsm8k"], verbose=False, allow_partial=True
    )
    assert cf.num_eval_items == 0


# ---------------------------------------------------------------------------
# P1-8: WISE_FT_KEEP_ENGRAM_FROM unset / empty / none semantics
# ---------------------------------------------------------------------------


def test_run_stage3_sft_sh_keep_engram_opt_out(tmp_path: Path):
    # Unset -> default "ft" (when no engram alpha configured).
    res = _run_runner(tmp_path, ["--enable-wise-ft"])
    assert res.returncode == 0, res.stderr
    merge_lines = [ln for ln in res.stdout.splitlines() if "merge_wise_ft.py" in ln
                   and "--base-ckpt" in ln]
    assert any("--keep-engram-from ft" in ln for ln in merge_lines)
    # Explicitly EMPTY -> opt out of --keep-engram-from entirely (P1-8).
    res2 = _run_runner(tmp_path, ["--enable-wise-ft"], env_extra={"WISE_FT_KEEP_ENGRAM_FROM": ""})
    assert res2.returncode == 0, res2.stderr
    merge_lines2 = [ln for ln in res2.stdout.splitlines() if "merge_wise_ft.py" in ln
                    and "--base-ckpt" in ln]
    assert merge_lines2 and not any("--keep-engram-from" in ln for ln in merge_lines2)
    # "none" -> also opts out.
    res3 = _run_runner(tmp_path, ["--enable-wise-ft"], env_extra={"WISE_FT_KEEP_ENGRAM_FROM": "none"})
    assert res3.returncode == 0, res3.stderr
    assert "--keep-engram-from" not in [
        ln for ln in res3.stdout.splitlines() if "merge_wise_ft.py" in ln and "--base-ckpt" in ln
    ][0]
    # Explicit value still honored.
    res4 = _run_runner(tmp_path, ["--enable-wise-ft"], env_extra={"WISE_FT_KEEP_ENGRAM_FROM": "base"})
    assert res4.returncode == 0, res4.stderr
    assert "--keep-engram-from base" in res4.stdout


# ---------------------------------------------------------------------------
# P2-10: full-text think balance + empty think rejection
# ---------------------------------------------------------------------------


def test_think_balance_full_text_and_empty_think():
    tok = _MockTok()
    # Balanced first block but unbalanced trailing tag in the full solution.
    row = {
        "problem": "p?",
        "generated_solution": "<think>ok</think> reasoning </think> trailing",
        "expected_answer": "2",
    }
    assert p3.format_openmath_row(row, tok) is None
    # Opencode: unbalanced full output rejected.
    code_row = {
        "input": "write f",
        "output": "<think>plan</think> code <think>unclosed",
        "solution": "print(1)",
    }
    assert p3.format_opencode_row(code_row, tok) is None
    # Balanced sibling blocks still pass the full-text check.
    ok_row = {
        "problem": "p?",
        "generated_solution": "<think>a</think> mid <think>b</think> \\boxed{2}",
        "expected_answer": "2",
    }
    assert p3.format_openmath_row(ok_row, tok) is not None
    # Empty think trace is rejected instead of emitting <think></think>.
    with pytest.raises(ValueError, match="empty think"):
        p3.format_think_response("", "#### 4")
    with pytest.raises(ValueError, match="empty think"):
        p3.format_think_response("<think></think>", "#### 4")
    with pytest.raises(ValueError, match="empty think"):
        p3.format_think_response("   ", "#### 4")


# ---------------------------------------------------------------------------
# P2-11: rft single-turn consistency, multi_turn flag, overflow honoring
# ---------------------------------------------------------------------------


def test_rft_single_turn_truncation_writeback(tmp_path: Path):
    """P2-11: single-turn prompts also write back the post-truncation prompt."""
    tok = _MockTok()
    long_q = " ".join(f"w{i}" for i in range(30))
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": long_q, "answer": "4", "task": "gsm8k"},
    ])

    def script(prompt: str) -> list[str]:
        return ["#### 4"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--seed", "42",
    ])
    gen = _StubChatGeneratorWithBudget(tok, max_prompt_len=16, script=script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    rec = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")[0]
    # The written prompt is the post-truncation text the model conditioned on.
    assert len(rec["messages"]) == 2
    written_prompt = rec["messages"][0]["content"]
    assert written_prompt != long_q  # truncated
    assert len(written_prompt.split()) < 30
    assert rec["rft"]["multi_turn"] is False
    assert rec["rft"]["history_turns"] == 0
    assert rec["supervise_last_assistant_only"] is False


def test_rft_multi_turn_flag_reflects_written_history(tmp_path: Path):
    """P2-11: rft.multi_turn reflects the WRITTEN (post-truncation) history."""
    tok = _MockTok()
    row = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1 #### 1"},
            {"role": "user", "content": "q2"},
        ],
        "source": "tulu3",
        "answer": "2",
        "task": "gsm8k",
    }
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [row])

    def script(prompt: str) -> list[str]:
        return ["#### 2"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--multi-turn",
        "--seed", "42",
    ])
    # Budget small enough that ALL history turns are dropped.
    gen = _StubChatGeneratorWithBudget(tok, max_prompt_len=14, script=script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 1
    assert manifest["multi_turn_dropped_history_turns"] >= 1
    rec = _read_jsonl(tmp_path / "out" / "stage3c_rft.jsonl")[0]
    assert rec["rft"]["history_turns"] == 0
    assert rec["rft"]["multi_turn"] is False  # written record has no history
    assert len(rec["messages"]) == 2


def test_rft_overflow_unrepresentable_drops_records(tmp_path: Path):
    """P2-11: pathological overflow prompts are dropped, never written back."""
    tok = _MockTok()
    prompts_file = _write_jsonl(tmp_path / "prompts.jsonl", [
        {"prompt": "hello world", "answer": "4", "task": "gsm8k"},
    ])

    def script(prompt: str) -> list[str]:
        return ["#### 4"]

    args = rft.parse_args([
        "--ckpt", str(tmp_path / "unused.pt"),
        "--out-dir", str(tmp_path / "out"),
        "--prompts", str(prompts_file),
        "--no-decontam",
        "--num-samples", "1",
        "--max-per-prompt", "1",
        "--replay-3a-frac", "0.0",
        "--min-cot-tokens", "0",
        "--allow-empty",
        "--seed", "42",
    ])
    # Tiny budget: headers alone exceed it -> overflow_unrepresentable path.
    gen = _StubChatGeneratorWithBudget(tok, max_prompt_len=6, script=script)
    manifest = rft.run_rft(args, generator=gen, contamination_filter=None)
    assert manifest["kept_rows"] == 0
    assert manifest["overflow_unrepresentable_dropped"] == 1
    # P2-12: the dropped record must NOT inflate correctness stats (the rollout
    # "#### 4" IS correct, but the record was never written).
    assert manifest["correct_rollouts"] == 0
    assert manifest["prompts_with_any_correct"] == 0


# ---------------------------------------------------------------------------
# P2-13: mean_acc_given_extracted excludes zero-extraction tasks
# ---------------------------------------------------------------------------


def test_mean_acc_given_extracted_excludes_zero_extraction():
    results = [
        {"acc_given_extracted": 0.5, "extracted": 10},
        {"acc_given_extracted": 0.0, "extracted": 0},   # excluded
        {"acc_given_extracted": 0.7, "extracted": 4},
    ]
    assert eval_reasoning._mean_acc_given_extracted(results) == pytest.approx(0.6)
    assert eval_reasoning._mean_acc_given_extracted(
        [{"acc_given_extracted": 0.0, "extracted": 0}]
    ) is None
    assert eval_reasoning._mean_acc_given_extracted([]) is None


# ---------------------------------------------------------------------------
# Gate round 4: P0-1 sympy AST whitelist (evaluate=True bypasses)
# ---------------------------------------------------------------------------


def test_sympy_ast_guard_bypass_payloads_fast():
    """P0-1: the evaluate=True bypasses must be rejected in <10ms each."""
    payloads = ["10**(50000)", "9**(9**9)", "factorial(50000)", "binomial(200000,100000)"]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.010, f"{payload!r} took {elapsed * 1000:.1f}ms"
        assert eval_reasoning._try_sympy_equal(payload, "1") is None
    # String guard also catches the paren/brace variants directly.
    assert eval_reasoning._sympy_input_safe("10**(50000)") is False
    assert eval_reasoning._sympy_input_safe("9**(9**9)") is False
    # Exact matches still work without sympy.
    assert eval_reasoning.math_answers_equal("1/2", "1/2") is True
    assert eval_reasoning.math_answers_equal("\\frac{1}{2}", "\\frac{1}{2}") is True
    assert eval_reasoning.math_answers_equal("2^{2023}", "2^{2023}") is True


def test_sympy_ast_guard_legit_equivalence_still_works():
    """P0-1: legitimate symbolic equivalence must still be verified."""
    pytest.importorskip("sympy")
    assert eval_reasoning.math_answers_equal("1/2", "0.5") is True
    assert eval_reasoning.math_answers_equal("(x+1)^2", "x^2+2x+1") is True
    assert eval_reasoning.math_answers_equal("2\\sqrt{3}", "\\sqrt{12}") is True
    # Denied functions never reach sympy even when they would be small.
    assert eval_reasoning._try_sympy_equal("factorial(3)", "6") is None
    assert eval_reasoning._try_sympy_equal("binomial(4,2)", "6") is None


# ---------------------------------------------------------------------------
# Gate round 4: P0-2 CUDA prefetch race -> consumed-cursor accounting
# ---------------------------------------------------------------------------


def test_prefetch_consumed_cursor_real_token_race(tmp_path: Path):
    """P0-2: with prefetch_batches>0 the producer runs AHEAD of the consumer;
    real-token accounting must read the consumed cursor (state_dict), never the
    live producer counter, or the --max-tokens schedule explodes."""
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"question number {i}"},
                      {"role": "assistant", "content": f"answer number {i}"}]}
        for i in range(8)
    ]
    data = _write_jsonl(tmp_path / "sft.jsonl", recs)

    def _deltas(prefetch: int) -> list[int]:
        stream = train_sft.PackedSFTStream(
            tok, seq_len=32, batch_size=1, jsonl_path=str(data), seed=7,
            pack=False, prefetch_batches=prefetch,
        )
        try:
            deltas = []
            prev = stream.state_dict()["real_tokens_yielded"]
            for _ in range(3):
                stream.next_batch()
                cur = stream.state_dict()["real_tokens_yielded"]
                deltas.append(cur - prev)
                prev = cur
            return deltas
        finally:
            stream.close()

    # Consumed-cursor deltas must be IDENTICAL with and without prefetch.
    assert _deltas(0) == _deltas(4)
    # Demonstrate the race: producer ahead, consumed cursor unchanged.
    stream = train_sft.PackedSFTStream(
        tok, seq_len=32, batch_size=1, jsonl_path=str(data), seed=7,
        pack=False, prefetch_batches=4,
    )
    try:
        stream.next_batch()
        consumed = stream.state_dict()["real_tokens_yielded"]
        time.sleep(0.5)  # let the producer fill the prefetch queue
        assert stream.state_dict()["real_tokens_yielded"] == consumed  # cursor stable
        assert stream.real_tokens_yielded > consumed  # producer ran ahead (the race)
        # A probe-style delta measured on the consumed cursor is exact and sane.
        before = stream.state_dict()["real_tokens_yielded"]
        stream.next_batch()
        probe = stream.state_dict()["real_tokens_yielded"] - before
        assert 0 < probe <= 32
        ratio = probe / 32.0
        total_steps = max(1, 1000 // max(1, int(round(32 * ratio))))
        assert total_steps < 1000  # no millions-of-steps blowup
    finally:
        stream.close()


# ---------------------------------------------------------------------------
# Gate round 4: P1-3 eval-gate CLI must exit 4, never KeyError
# ---------------------------------------------------------------------------


def test_eval_gate_cli_missing_or_nan_loop_exits_4(tmp_path: Path):
    """P1-3: --eval-gate exits 4 (REJECT) on missing/NaN loop results."""
    base = _loop_summary(0.50, 0.60, 0.55)
    bj = tmp_path / "base.json"
    cj = tmp_path / "cand.json"
    bj.write_text(json.dumps(base), encoding="utf-8")
    cand_nan = {"runs": [{"num_loops": 4, "mean_acc": 0.9},
                         {"num_loops": 8, "mean_acc": float("nan")}], "mean_acc": 0.9}
    cj.write_text(json.dumps(cand_nan), encoding="utf-8")
    rc = merge_wise_ft.main(["--eval-gate", "--candidate-eval-json", str(cj),
                             "--baseline-eval-json", str(bj)])
    assert rc == 4
    cand_missing = {"runs": [{"num_loops": 4, "mean_acc": 0.9}], "mean_acc": 0.9}
    cj.write_text(json.dumps(cand_missing), encoding="utf-8")
    rc2 = merge_wise_ft.main(["--eval-gate", "--candidate-eval-json", str(cj),
                              "--baseline-eval-json", str(bj)])
    assert rc2 == 4


# ---------------------------------------------------------------------------
# Gate round 4: P1-4 + P2-10 bbh_bool equations, colons, n't contractions
# ---------------------------------------------------------------------------


def test_bbh_bool_equation_colon_and_contraction_forms():
    """P1-4/P2-10: boolean equations, colon forms and n't contractions."""
    # Negator on the left operand must never leak into the final answer.
    assert eval_reasoning.extract_bool_answer("not False = True") == "True"
    assert eval_reasoning.extract_bool_answer("not True = False") == "False"
    assert eval_reasoning.extract_bool_answer("not True is False") == "False"
    assert eval_reasoning.extract_bool_answer("not False evaluates to True") == "True"
    assert eval_reasoning.extract_bool_answer("not true -> false") == "False"
    assert eval_reasoning.extract_bool_answer("No: False") == "False"
    assert eval_reasoning.extract_bool_answer("Is it false? No: True") == "True"
    # n't contractions negate (P2-10).
    assert eval_reasoning.extract_bool_answer("It shouldn't be true.") == "False"
    assert eval_reasoning.extract_bool_answer("It wouldn't be false.") == "True"
    assert eval_reasoning.extract_bool_answer("That can't be true") == "False"


# ---------------------------------------------------------------------------
# Gate round 4: P1-5 non-system turn 0 is never pinned across a gap
# ---------------------------------------------------------------------------


def test_truncation_non_system_turn0_never_pinned():
    """P1-5: on [u1, a1, u2, a2] a non-system turn 0 must never be spliced ahead
    of u2 while a1 is dropped; only contiguous backward context is kept."""
    u1 = _turn([11], [12])                    # 5 tokens
    a1 = _turn([13], list(range(100, 110)))   # 14 tokens (does not fit)
    u2 = _turn([14], [15, 16])                # 6 tokens
    a2 = _turn([17], [20, 21])                # 6 tokens (supervised)
    ids = u1 + a1 + u2 + a2
    mask = (
        [False] * len(u1) + [False] * len(a1) + [False] * len(u2)
        + [False, False] + [True, True] + [True, False]
    )
    # Context budget fits u2 + u1 but NOT u2 + a1: the old code pinned u1 ahead
    # of u2 (dropping a1). Now: only the contiguous run [u2] is kept.
    budget = len(u2) + len(u1) + len(a2)
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids, mask, budget, _IM, im_end_id=_IE, newline_ids=[_NL], first_turn_role="user"
    )
    assert out_ids == u2 + a2
    assert 12 not in out_ids  # u1 content never spliced in
    assert any(out_mask)
    # With a SYSTEM turn 0 the pin is allowed (system prompts are global context).
    out_sys, _ = train_sft._truncate_sft_conversation(
        ids, mask, budget, _IM, im_end_id=_IE, newline_ids=[_NL], first_turn_role="system"
    )
    assert out_sys == u1 + u2 + a2


# ---------------------------------------------------------------------------
# Gate round 4: P1-6 actual step in ckpt_final + total_steps persistence
# ---------------------------------------------------------------------------


def test_final_ckpt_actual_step_and_total_steps_persistence(tmp_path: Path, capsys):
    """P1-6: ckpt_final saves the ACTUAL last trained step and persists
    total_steps; resume reuses the persisted total_steps (LR continuity)."""
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"q{i}"},
                      {"role": "assistant", "content": f"a{i} #### {i}"}]}
        for i in range(6)
    ]
    data = _write_jsonl(tmp_path / "d.jsonl", recs)
    out = tmp_path / "out"
    # ~11 real tokens per step (12-token conversations, seq_len 32): with
    # --max-tokens 40 the schedule is 3 steps but the loop extends to step 4.
    args = train_sft.parse_args(_tiny_sft_args(data, out, ["--max-tokens", "40"]))
    res = train_sft.train_sft(args, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    ck = torch.load(res["final_checkpoint"], map_location="cpu", weights_only=False)
    assert ck["step"] == res["steps"] == 4          # ACTUAL last step (not 3)
    assert ck["total_steps"] == res["total_steps"] == 3  # persisted schedule
    assert res["steps"] > res["total_steps"]         # extension actually happened
    # Resume: the persisted total_steps is reused (no new probe sizing).
    capsys.readouterr()
    args2 = train_sft.parse_args(_tiny_sft_args(data, out, ["--max-tokens", "40", "--resume", "auto"]))
    train_sft.train_sft(args2, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    assert "reusing persisted total_steps=3" in capsys.readouterr().out
    # P2 round 5: a CHANGED --max-tokens must NOT reuse the persisted schedule.
    capsys.readouterr()
    args3 = train_sft.parse_args(_tiny_sft_args(data, out, ["--max-tokens", "80", "--resume", "auto"]))
    train_sft.train_sft(args3, tokenizer=tok, model_overrides=_tiny_v4_overrides())
    out3 = capsys.readouterr().out
    assert "reusing persisted total_steps" not in out3
    ck3 = torch.load(str(out / "ckpt_final.pt"), map_location="cpu", weights_only=False)
    assert ck3["max_tokens"] == 80
    assert ck3["total_steps"] == 80 // 11  # recomputed from the new budget


def test_iter_padded_real_len_off_by_one():
    """P1-6: real_len counts training-pair tokens (len(ids)-1, capped at seq_len)."""
    ids = list(range(10, 20))  # 10 tokens, no im_start -> single turn
    mask = [False] + [True] * 9
    real_lens: list[int] = []
    blocks = list(train_sft.iter_padded_sft_sequences(
        [(ids, mask)], seq_len=32, pad_id=0, real_lens=real_lens
    ))
    assert len(blocks) == 1
    assert real_lens == [9]  # len(ids) - 1, not len(ids)
    # A conversation exactly filling the chunk caps at seq_len (ratio <= 1.0).
    ids_full = list(range(10, 10 + 33))
    mask_full = [False] + [True] * 32
    real_lens2: list[int] = []
    blocks2 = list(train_sft.iter_padded_sft_sequences(
        [(ids_full, mask_full)], seq_len=32, pad_id=0, real_lens=real_lens2
    ))
    assert len(blocks2) == 1
    assert real_lens2 == [32]


# ---------------------------------------------------------------------------
# Gate round 4: P2-8 load_state_dict resets the real-token counter
# ---------------------------------------------------------------------------


def test_stream_load_state_dict_resets_real_counter(tmp_path: Path):
    """P2-8: load_state_dict resets real_tokens_yielded before fast-forwarding."""
    tok = _MockTok()
    recs = [
        {"messages": [{"role": "user", "content": f"question number {i}"},
                      {"role": "assistant", "content": f"answer number {i}"}]}
        for i in range(8)
    ]
    data = _write_jsonl(tmp_path / "sft.jsonl", recs)
    kwargs = dict(seq_len=32, batch_size=1, jsonl_path=str(data), seed=3, pack=False, prefetch_batches=0)
    stream = train_sft.PackedSFTStream(tok, **kwargs)
    fresh = train_sft.PackedSFTStream(tok, **kwargs)
    try:
        stream.next_batch()
        stream.next_batch()
        state = stream.state_dict()
        legacy = {k: v for k, v in state.items() if k != "real_tokens_yielded"}
        stream.next_batch()  # pollute the live counter beyond the snapshot
        stream.load_state_dict(legacy)
        fresh.load_state_dict(legacy)
        # Without the reset, the polluted stream would carry stale + re-counted
        # tokens; both must now equal the pure fast-forward count.
        assert stream.real_tokens_yielded == fresh.real_tokens_yielded
        assert stream.state_dict()["real_tokens_yielded"] == fresh.real_tokens_yielded
    finally:
        stream.close()
        fresh.close()


# ---------------------------------------------------------------------------
# Gate round 4: P2-9 bool metrics, loop-pair validation, baseline NaN loops
# ---------------------------------------------------------------------------


def test_extract_eval_metric_rejects_bool_and_loop_pair_validation():
    """P2-9: bool is never a metric; --eval-loop-pair must satisfy 0 < LO < HI."""
    assert merge_wise_ft.extract_eval_metric({"mean_acc": True}) == (None, None)
    assert merge_wise_ft.extract_eval_metric({"mean_acc_norm": False}) == (None, None)
    assert merge_wise_ft.extract_eval_metric({"runs": [{"mean_acc": True}]}) == (None, None)
    assert merge_wise_ft.extract_eval_metric({"mean_acc": 0.5}) == ("mean_acc", 0.5)
    for bad in ("8,4", "0,4", "4,4"):
        rc = merge_wise_ft.main([
            "--eval-gate", "--eval-loop-pair", bad,
            "--candidate-eval-json", "x", "--baseline-eval-json", "y",
        ])
        assert rc == 2, bad
    # Negative LO (passed with '=' so argparse does not treat it as a flag).
    rc = merge_wise_ft.main([
        "--eval-gate", "--eval-loop-pair=-1,4",
        "--candidate-eval-json", "x", "--baseline-eval-json", "y",
    ])
    assert rc == 2


def test_eval_gate_baseline_nan_loop_fails_cleanly():
    """P2-9: a NaN loop in the baseline fails the gate, never dropped silently."""
    base = {"runs": [
        {"num_loops": 4, "mean_acc": 0.50},
        {"num_loops": 6, "mean_acc": float("nan")},
        {"num_loops": 8, "mean_acc": 0.60},
    ], "mean_acc": 0.55}
    cand = _loop_summary(0.52, 0.62, 0.57)
    dec = merge_wise_ft.eval_gate_decision(cand, base)
    assert dec["promote"] is False
    assert dec["reason"].startswith("loop_metric_nonfinite")
    # NaN exactly on the auto-detected pair -> missing-style failure.
    base2 = _loop_summary(0.50, float("nan"), 0.55)
    dec2 = merge_wise_ft.eval_gate_decision(cand, base2)
    assert dec2["promote"] is False
    assert dec2["reason"].startswith("loop_metric_missing")


# ---------------------------------------------------------------------------
# Gate round 4: P2-11 markdown bold answers + empty think blocks
# ---------------------------------------------------------------------------


def test_last_number_markdown_bold_answer():
    """P2-11: markdown bold around the final answer is allowed; fraction and
    exponent rejection is preserved."""
    assert p3._last_number("The answer is **42**") == "42"
    assert p3._last_number("The answer is **42**.") == "42"
    assert p3._last_number("The answer is *42*") == "42"
    assert p3._last_number("The answer is __42__") == "42"
    # Fractions / exponents stay rejected even inside bold.
    assert p3._last_number("The answer is **1/2**") is None
    assert p3._last_number("The answer is **2^3**") is None
    assert p3._last_number("2**3") is None
    assert p3._last_number("10**5") is None
    assert p3._last_number("We have 3 apples, so each gets 1/2") is None


def test_openr1_empty_think_block_rejected():
    """P2-11: format_openr1_row rejects empty <think> blocks."""
    tok = _MockTok()
    base_row = {"problem": "what is 2+2?", "answer": "4"}
    empty_think = dict(base_row, solution="<think>\n\n</think>\nThe answer is 4.")
    assert p3.format_openr1_row(empty_think, tok) is None
    whitespace_think = dict(base_row, solution="<think>   </think>\n\\boxed{4}")
    assert p3.format_openr1_row(whitespace_think, tok) is None
    filled = dict(base_row, solution="<think>\n2+2=4\n</think>\n\\boxed{4}")
    assert p3.format_openr1_row(filled, tok) is not None


# ---------------------------------------------------------------------------
# Gate round 5: P0-1 sympy guard bypasses (left-nested Pow, exp args, compound)
# ---------------------------------------------------------------------------


def test_sympy_round5_hang_payloads_reject_fast():
    """P0-1 round 5: the previously-hanging payloads must reject in <5ms
    (all are definitive AST-guard rejects, so sympy is never even imported)."""
    payloads = [
        "(((10**100)**100)**100)**100",  # left-nested Pow tower
        "floor(exp(9999999))",           # unbounded exp inside floor
        "sin(exp(9999999))",             # unbounded exp inside sin
        "(x+y+z+w)**100",                # multivariate polynomial expansion
    ]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
        assert eval_reasoning._try_sympy_equal(payload, "1") is None
    # atomic bases keep the wider exponent limit; compound bases are capped at 8
    assert eval_reasoning._sympy_ast_check("2**100") is True
    assert eval_reasoning._sympy_ast_check("x**100") is True
    assert eval_reasoning._sympy_ast_check("(x+1)**2") is True
    assert eval_reasoning._sympy_ast_check("(x+1)**100") is False
    assert eval_reasoning._sympy_ast_check("((2**3)**2)") is False


# ---------------------------------------------------------------------------
# Gate round 5: P1-1 windowed single turn must keep a real assistant share
# ---------------------------------------------------------------------------


def test_windowed_single_turn_keeps_substantial_assistant_share():
    """P1-1 round 5: [user(200), asst(200)] at chunk_len=100 must keep a
    substantial supervised assistant share, not a 1-token empty target."""
    im_start, im_end, nl = 248045, 248046, 248047
    user_turn = [im_start, 11, nl] + list(range(1000, 1000 + 195)) + [im_end, nl]  # 200
    asst_header = [im_start, 22, nl]                                                # 3
    asst_turn = asst_header + list(range(2000, 2000 + 195)) + [im_end, nl]          # 200
    ids = user_turn + asst_turn
    mask = (
        [False] * len(user_turn)
        + [False] * len(asst_header)
        + [True] * 195
        + [True, False]  # im_end supervised, trailing newline not
    )
    chunk_len = 100
    out_ids, out_mask = train_sft._truncate_sft_conversation(
        ids, mask, chunk_len, im_start, im_end_id=im_end, newline_ids=[nl]
    )
    assert 0 < len(out_ids) <= chunk_len
    sup = sum(1 for m in out_mask if m)
    assert sup >= 20, f"only {sup} supervised assistant tokens kept (empty-target crush)"
    # the truncated user turn still precedes the intact assistant header
    assert out_ids[0] == im_start
    assert im_end in out_ids
    asst_off = out_ids.index(im_start, 1)
    assert out_ids[asst_off + 1] == 22 and out_ids[asst_off + 2] == nl


# ---------------------------------------------------------------------------
# Gate round 5: P2-3/P2-4 implicit multiplication + sci-exp digit check
# ---------------------------------------------------------------------------


def test_sympy_implicit_multiplication_round5():
    """P2 round 5: implicit multiplication resolves through sympy's parser."""
    pytest.importorskip("sympy")
    # single-letter variable before "(" is multiplication, not a call
    assert eval_reasoning.math_answers_equal("x(x+1)", "x^2 + x") is True
    # adjacent letters/digits resolve through sympy's implicit multiplication
    assert eval_reasoning.math_answers_equal("2xa", "2*a*x") is True
    assert eval_reasoning.math_answers_equal("2x", "x*2") is True
    assert eval_reasoning.math_answers_equal("base20 + 1", "1 + base20") is True
    # denied functions still never reach sympy, even when small
    assert eval_reasoning._try_sympy_equal("factorial(3)", "6") is None
    assert eval_reasoning._try_sympy_equal("binomial(4,2)", "6") is None


def test_sympy_sci_exp_requires_preceding_digit():
    """P2 round 5: 'base20 + 1' is a variable name, not scientific notation."""
    assert eval_reasoning._sympy_input_safe("base20 + 1") is True
    assert eval_reasoning._sympy_input_safe("1e999999") is False
    assert eval_reasoning._sympy_input_safe("1e-500000") is False
    assert eval_reasoning._sympy_input_safe("1e17") is False
    assert eval_reasoning._sympy_input_safe("1e5") is True


# ---------------------------------------------------------------------------
# Gate round 5: P2-5 bbh_bool pre-verb negators + neither/nor preservation
# ---------------------------------------------------------------------------


def test_bbh_bool_round5_negator_preservation():
    """P2 round 5: pre-verb negators and neither/nor survive clause breaks."""
    assert eval_reasoning.extract_bool_answer("It never evaluates to true.") == "False"
    assert eval_reasoning.extract_bool_answer("This never gives true.") == "False"
    assert eval_reasoning.extract_bool_answer("It is neither true nor is it false.") is None
    # round-4 equation cases still hold
    assert eval_reasoning.extract_bool_answer("not False evaluates to True") == "True"
    assert eval_reasoning.extract_bool_answer("not True is False") == "False"
    # clause-boundary cases still hold
    assert eval_reasoning.extract_bool_answer("he is not sure it is true") == "True"
    assert eval_reasoning.extract_bool_answer("the claim is not true") == "False"
    assert eval_reasoning.extract_bool_answer("neither true nor false") is None


# ---------------------------------------------------------------------------
# Gate round 5: P2-7 eval_mc per_loop NaN acc_norm without acc fails closed
# ---------------------------------------------------------------------------


def test_eval_gate_mc_nan_acc_norm_without_acc_fails_closed():
    """P2 round 7: NaN acc_norm with no acc fallback propagates, never drops."""
    mc = {"tasks": [{"ensemble": {"per_loop": [
        {"num_loops": 4, "acc_norm": float("nan")},
        {"num_loops": 8, "acc_norm": 0.6},
    ]}}], "mean_acc_norm": 0.5}
    accs = merge_wise_ft.extract_loop_accs(mc)
    assert 4 in accs and math.isnan(accs[4]) and accs[8] == 0.6
    cand = {"tasks": [{"ensemble": {"per_loop": [
        {"num_loops": 4, "acc_norm": 0.5},
        {"num_loops": 8, "acc_norm": 0.6},
    ]}}], "mean_acc_norm": 0.55}
    dec = merge_wise_ft.eval_gate_decision(cand, mc)
    assert dec["promote"] is False
    assert dec["reason"].startswith("loop_metric_missing")
    # a finite acc fallback still wins over a NaN acc_norm
    mc_fallback = {"tasks": [{"ensemble": {"per_loop": [
        {"num_loops": 4, "acc": 0.3, "acc_norm": float("nan")},
    ]}}]}
    assert merge_wise_ft.extract_loop_accs(mc_fallback)[4] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Gate round 6: P0-1 RCE via parse_expr fallback + P0-2 remaining hangs
# ---------------------------------------------------------------------------


def test_sympy_rce_payloads_rejected_no_side_effects(capsys):
    """P0-1 round 6: RCE reproducers reject fast with zero side effects."""
    payloads = [
        "a b + __import__('sys').version_info[0]",
        "print(12345)",
        "a b + print(12345)",
        "eye(2000)",
        "zeros(2000)",
        "catalan(50000)",
        "harmonic(50000)",
        "a b + eye(2000)",
        "pow(10, 999999)",
        "foo.bar",
        "(1).bit_length",
        "x.__class__",
    ]
    capsys.readouterr()
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
    captured = capsys.readouterr()
    assert captured.out == "", f"stdout side effect: {captured.out!r}"


def test_sympy_unknown_calls_are_definitive_rejects():
    """P0-1 round 6: unknown ast.Call returns False, never None."""
    assert eval_reasoning._sympy_ast_check("print(12345)") is False
    assert eval_reasoning._sympy_ast_check("eye(2000)") is False
    assert eval_reasoning._sympy_ast_check("pow(10, 999999)") is False
    assert eval_reasoning._sympy_ast_check("factorial(3)") is False
    # only python SyntaxError (implicit multiplication) may return None
    assert eval_reasoning._sympy_ast_check("2xa") is None
    # single-letter implicit multiplication is rewritten before the check
    assert eval_reasoning._sympy_expr_to_py("x(x+1)") == "x*(x+1)"
    # raw pre-filter: attribute access and non-allowlisted calls rejected
    assert eval_reasoning._sympy_raw_input_ok("foo.bar") is False
    assert eval_reasoning._sympy_raw_input_ok("(1).bit_length") is False
    assert eval_reasoning._sympy_raw_input_ok("print(12345)") is False
    assert eval_reasoning._sympy_raw_input_ok("2*x + 1") is True
    assert eval_reasoning._sympy_raw_input_ok("0.5 + 1.25") is True


def test_sympy_round6_hang_payloads_reject_fast():
    """P0-2 round 6: compound exp args and multinomial expansions reject fast."""
    payloads = [
        "floor(exp(10**10))",
        "sin(exp(10**10))",
        "floor(exp(99*99*99))",
        "sin(exp(99*99*99))",
        "(a+b+c+d+e+f+g+h)**8",
        "((a+b+c)**3 + d)**3",
    ]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
        assert eval_reasoning._try_sympy_equal(payload, "1") is None
    # term-bound sanity: small expansions still allowed
    assert eval_reasoning._sympy_ast_check("(x+1)**2") is True
    assert eval_reasoning._sympy_ast_check("(a+b)*(c+d)") is True
    assert eval_reasoning._sympy_ast_check("(a+b+c+d+e+f+g+h)**8") is False
    # exp arg rules
    assert eval_reasoning._sympy_ast_check("exp(50)") is True
    assert eval_reasoning._sympy_ast_check("exp(150)") is False
    assert eval_reasoning._sympy_ast_check("exp(x)") is True
    assert eval_reasoning._sympy_ast_check("exp(2**3)") is False
    assert eval_reasoning._sympy_ast_check("exp(exp(2))") is False


# ---------------------------------------------------------------------------
# Gate round 7: P0-2a exp-arg magnitude bound + P0-2b term-bound call recursion
# ---------------------------------------------------------------------------


def test_sympy_round7_exp_arg_symbol_bypass_reject_fast():
    """P0-2a round 7: symbols inside exp() must not hide large constant terms."""
    # warm up the sympy parser outside the timed region (first parse_expr
    # pays a one-time ~200ms import/transform init; rejection itself is <1ms)
    assert eval_reasoning.math_answers_equal("x(x+1)", "x^2 + x") is True
    payloads = [
        "floor(exp(x - x + 99*99*99))",
        "sin(exp(x - x + 99*99*99))",
        "ceiling(exp(x - x + 99*99*99))",
        "floor(exp(pi*99*99*99))",
        "sin(exp(pi*99*99*99))",
        "floor(exp(0*x + 99*99*99))",
        "a b + floor(exp(pi*99*99*99))",
        "exp(1/0.0001)",
        "exp(1/0)",
    ]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
        assert eval_reasoning._try_sympy_equal(payload, "1") is None
    # magnitude-bound sanity: small args still allowed
    assert eval_reasoning._sympy_ast_check("exp(50)") is True
    assert eval_reasoning._sympy_ast_check("exp(x)") is True
    assert eval_reasoning._sympy_ast_check("exp(0.5*50)") is True
    assert eval_reasoning._sympy_ast_check("exp(x/2)") is True
    assert eval_reasoning._sympy_ast_check("exp(50*50)") is False
    assert eval_reasoning._sympy_ast_check("exp(60+50)") is False
    assert eval_reasoning._sympy_ast_check("exp(oo)") is False


def test_sympy_round7_term_bound_call_recursion_reject_fast():
    """P0-2b round 7: multinomials hidden behind function calls must reject."""
    assert eval_reasoning.math_answers_equal("x(x+1)", "x^2 + x") is True  # warmup
    payloads = [
        "sin((a+b+c+d+e+f+g+h)**8)",
        "cos((a+b+c+d+e+f+g+h)**8)",
        "sqrt((a+b+c+d+e+f+g+h)**8)",
        "floor((a+b+c+d+e+f+g+h)**8)",
        "log((a+b+c+d+e+f+g+h)**8)",
        "sin((a+b+c+d)**4 * (e+f+g+h)**4)",
        "a b + sin((a+b+c+d+e+f+g+h)**8)",
    ]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
        assert eval_reasoning._try_sympy_equal(payload, "1") is None
    # small calls with small args still allowed
    assert eval_reasoning._sympy_ast_check("sin((a+b)**2)") is True
    assert eval_reasoning._sympy_ast_check("sqrt((x+1)**2)") is True


def test_sympy_round7_raw_filter_polish():
    """P2 round 7: chained dots, letter-adjacent dots, constructor tokens."""
    assert eval_reasoning.math_answers_equal("1.2.3", "1") is False
    assert eval_reasoning.math_answers_equal("1.real", "1") is False
    assert eval_reasoning._try_sympy_equal("Add 1", "1") is None
    assert eval_reasoning._sympy_raw_input_ok("1.2.3") is False
    assert eval_reasoning._sympy_raw_input_ok("1.real") is False
    assert eval_reasoning._sympy_raw_input_ok("Add 1") is False
    assert eval_reasoning._sympy_raw_input_ok("Symbol(x)") is False
    # plain decimals still fine
    assert eval_reasoning._sympy_raw_input_ok("0.5 + 1.25") is True
    assert eval_reasoning.math_answers_equal("0.5 + 1.25", "1.75") is True


def test_sympy_round7_parse_print_autoeval_hang_reject_fast():
    """P0 round 7 root cause: floor/ceiling auto-evaluated inside parse_expr
    (evaluate=False only covers sympy's hardcoded transformer whitelist) and
    sstr's default Add ordering called complex()->evalf while printing.
    fallback-path payloads (implicit-mul space shapes fail the AST pre-check)
    must reject fast with no parse-time or print-time evaluation."""
    assert eval_reasoning.math_answers_equal("x(x+1)", "x^2 + x") is True  # warmup
    payloads = [
        "a b + floor(exp(pi*99*99*99))",
        "a b + ceiling(exp(pi*99*99*99))",
        "x y + floor(sin(exp(9999999)))",
        "a b + sqrt(exp(99*99*99))",
        "p q + floor(exp(x - x + 99*99*99))",
        "a b + floor(exp(10**10))",
    ]
    for payload in payloads:
        start = time.perf_counter()
        result = eval_reasoning._try_sympy_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is None, payload
        assert elapsed < 0.005, f"{payload!r} took {elapsed * 1000:.1f}ms"
        start = time.perf_counter()
        result = eval_reasoning.math_answers_equal(payload, "1")
        elapsed = time.perf_counter() - start
        assert result is False, payload
        assert elapsed < 0.005, f"{payload!r} mae took {elapsed * 1000:.1f}ms"
