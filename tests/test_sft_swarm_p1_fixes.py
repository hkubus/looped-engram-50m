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
import subprocess
import sys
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
    out_ids, out_mask = train_sft._truncate_sft_conversation(ids, mask, chunk_len, _IM)
    assert len(out_ids) <= chunk_len
    # The kept segment starts at the assistant turn boundary (its < |im_start| >).
    assert out_ids[0] == _IM
    # The full assistant header survives directly ahead of the supervised content.
    header_len = 1 + len(asst_header)
    assert out_ids[1:header_len] == asst_header
    assert out_mask[:header_len] == [False] * header_len
    # Supervised tail content follows the header (never spliced onto the user turn).
    assert any(out_mask[header_len:])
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
    # chunk fits the opening system turn + the assistant suffix (whole turns only,
    # no mid-turn splice; the opening turn is preserved first, legacy intent).
    chunk_len = len(sys_t) + len(asst_t)
    out_ids, out_mask = train_sft._truncate_sft_conversation(ids, mask, chunk_len, _IM)
    assert out_ids == sys_t + asst_t
    assert out_mask == mask[: len(sys_t)] + mask[len(sys_t) + len(user_t):]
    # Only the assistant turn fits -> kept alone, still starting at its boundary.
    out2_ids, out2_mask = train_sft._truncate_sft_conversation(ids, mask, len(asst_t), _IM)
    assert out2_ids == asst_t
    assert any(out2_mask)
    # A larger chunk keeps everything (no truncation at all).
    same_ids, same_mask = train_sft._truncate_sft_conversation(ids, mask, len(ids), _IM)
    assert same_ids == ids and same_mask == mask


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
    # Same failure on a default (non-strict) task only warns and returns empty.
    cf = p3.build_contamination_filter(eval_tasks=["not_a_task"], verbose=False)
    assert cf.num_eval_items == 0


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

    def generate_chat(self, conversations):
        self.chat_calls.append([[dict(m) for m in c] for c in conversations])
        return [list(self.script(c[-1]["content"])) for c in conversations]

    def generate(self, prompts):
        raise AssertionError("multi-turn run must use generate_chat")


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
