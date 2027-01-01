"""Unit tests for B5, B6, B8, and B12 fixes from ARCH_SWARM_100.md."""

from __future__ import annotations

import ast
import inspect
import json
import math
import random
import subprocess
import textwrap
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

import engram
import extract_teacher_logits as etl
import logit_shards as ls
import prepare_sft_reasoning as psr
import tokenizer_utils as tu
import train as train_mod
import train_sft
from scripts import merge_wise_ft

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MiniTok:
    """Minimal deterministic tokenizer for unit tests."""

    def __init__(self, vocab: list[str], special_ids: list[int] | None = None) -> None:
        self._vocab = list(vocab)
        self._tok2id = {s: i for i, s in enumerate(self._vocab)}
        self.all_special_ids = list(special_ids or [])
        self.pad_token_id = 0
        self.unk_token_id = None

    def __len__(self) -> int:
        return len(self._vocab)

    def batch_decode(self, seqs, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return ["".join(self._vocab[i] for i in s) for s in seqs]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for word in text.split():
            if word not in self._tok2id:
                self._tok2id[word] = len(self._vocab)
                self._vocab.append(word)
            out.append(self._tok2id[word])
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._vocab[i] for i in ids if 0 <= i < len(self._vocab))


# ---------------------------------------------------------------------------
# B12: Engram EOT document-boundary hash reset
# ---------------------------------------------------------------------------


def test_engram_eot_boundary_reset_and_backward_compat():
    torch.manual_seed(0)
    V = 64
    EOT = 1
    tbl = engram.EngramTable(
        vocab_size=V,
        d_head=4,
        primes_2gram=(31, 37),
        primes_3gram=(41, 43),
        dropout=0.0,
        eot_token_id=EOT,
    ).eval()

    doc_a1 = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    doc_a2 = torch.tensor([[19, 20, 21, 22]], dtype=torch.long)
    doc_b = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    eot_t = torch.tensor([[EOT]], dtype=torch.long)

    packed1 = torch.cat([doc_a1, eot_t, doc_b], dim=1)
    packed2 = torch.cat([doc_a2, eot_t, doc_b], dim=1)

    with torch.no_grad():
        out_b_solo = tbl(doc_b)
        out_p1 = tbl(packed1)[:, 5:, :]
        out_p2 = tbl(packed2)[:, 5:, :]

    # With EOT boundary reset, doc_b in packed sequence matches standalone doc_b bit-for-bit.
    assert torch.equal(out_p1, out_b_solo)
    assert torch.equal(out_p2, out_b_solo)

    # Backward compatibility when eot_token_id=None: doc_a DOES influence doc_b[0..1].
    tbl_legacy = engram.EngramTable(
        vocab_size=V,
        d_head=4,
        primes_2gram=(31, 37),
        primes_3gram=(41, 43),
        dropout=0.0,
        eot_token_id=None,
    ).eval()
    tbl_legacy.load_state_dict(tbl.state_dict())
    with torch.no_grad():
        legacy_p1 = tbl_legacy(packed1)[:, 5:, :]
        legacy_p2 = tbl_legacy(packed2)[:, 5:, :]
        # Passing eot_token_id at forward() time also resets boundaries cleanly.
        fwd_override = tbl_legacy(packed1, eot_token_id=EOT)[:, 5:, :]
        solo_legacy = tbl_legacy(doc_b)

    assert not torch.equal(legacy_p1[:, :2, :], solo_legacy[:, :2, :])
    assert not torch.equal(legacy_p1[:, 0, :], legacy_p2[:, 0, :])
    assert torch.equal(fwd_override, solo_legacy)


# ---------------------------------------------------------------------------
# B12: Canonicalization '\n' distinct ID + v3 cache invalidation
# ---------------------------------------------------------------------------


def test_canonicalization_newline_distinct_id_and_v3_cache_invalidation(tmp_path: Path):
    vocab = ["<|endoftext|>", " ", "\t", "\u200b", "\n", "\n\n", "\r\n", "Hello", " hello "]
    tok = _MiniTok(vocab, special_ids=[0])

    t1, n1 = tu.build_canonicalization_table(
        tokenizer=tok,
        vocab_size=12,
        tokenizer_name="mock/qwen-v3",
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert n1 >= 4
    # Non-newline whitespace / Cf -> cid 1
    assert int(t1[1].item()) == tu.CANON_WHITESPACE_ID == 1
    assert int(t1[2].item()) == tu.CANON_WHITESPACE_ID == 1
    assert int(t1[3].item()) == tu.CANON_WHITESPACE_ID == 1
    # Newline tokens -> distinct cid 2 (never collapsed into space cid 1)
    assert int(t1[4].item()) == tu.CANON_NEWLINE_ID == 2
    assert int(t1[5].item()) == tu.CANON_NEWLINE_ID == 2
    assert int(t1[6].item()) == tu.CANON_NEWLINE_ID == 2
    # Equivalent words still share canonical ID >= 3
    assert int(t1[7].item()) == int(t1[8].item()) >= 3
    # Unused vocab slots map to 0
    assert int(t1[11].item()) == 0

    npy_files = list(tmp_path.glob("canon_table_*.npy"))
    meta_files = list(tmp_path.glob("canon_table_*.json"))
    assert len(npy_files) == 1
    assert len(meta_files) == 1
    cached_meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert cached_meta["version"] == "v3"
    assert cached_meta["fn_hash"] == tu._canonicalize_fn_hash()

    # Tamper cache metadata to simulate a stale v2 cache -> must rebuild rather than reuse.
    stale_table = np.full(t1.shape, 99, dtype=np.int64)
    np.save(npy_files[0], stale_table)
    meta_files[0].write_text(
        json.dumps({"num_canonical": 100, "version": "v2", "fn_hash": cached_meta["fn_hash"]}),
        encoding="utf-8",
    )
    t2, n2 = tu.build_canonicalization_table(
        tokenizer=tok,
        vocab_size=12,
        tokenizer_name="mock/qwen-v3",
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert np.array_equal(t2, t1)
    assert n2 == n1

    # Legacy .pt cache migration: remove .npy/.json, write a valid v3 .pt cache,
    # and verify build_canonicalization_table loads it and migrates to .npy+.json.
    pt_path = npy_files[0].with_suffix(".pt")
    npy_files[0].unlink()
    meta_files[0].unlink()
    torch.save(
        {
            "table": torch.from_numpy(np.asarray(t1, dtype=np.int64)).clone(),
            "num_canonical": int(n1),
            "version": tu.CANON_CACHE_VERSION,
            "fn_hash": tu._canonicalize_fn_hash(),
        },
        pt_path,
    )
    t_mig, n_mig = tu.build_canonicalization_table(
        tokenizer=tok,
        vocab_size=12,
        tokenizer_name="mock/qwen-v3",
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert np.array_equal(t_mig, t1)
    assert n_mig == n1
    assert npy_files[0].exists() and meta_files[0].exists()

    # Changing canonicalize function hash creates a distinct cache key (no stale reuse).
    with mock.patch.object(tu, "_canonicalize_fn_hash", return_value="deadbeef"):
        t3, _ = tu.build_canonicalization_table(
            tokenizer=tok,
            vocab_size=12,
            tokenizer_name="mock/qwen-v3",
            cache_dir=tmp_path,
            use_cache=True,
        )
    assert np.array_equal(t3, t1)
    assert len(list(tmp_path.glob("canon_table_*.npy"))) == 2
    assert len(list(tmp_path.glob("canon_table_*.json"))) == 2


# ---------------------------------------------------------------------------
# B6: v1 + v2 logit shards, gold-target force-inclusion, logZ_T, GPU matching, resume teacher check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stride", [1, 2])
def test_v1_and_v2_logit_shard_roundtrip_and_compact_stride2(tmp_path: Path, stride: int):
    rng = np.random.default_rng(123 + stride)
    N, T, K, V = 4, 16, 8, 256
    lsteps = ls.logit_positions_per_seq(T, stride)
    tokens = rng.integers(0, V, size=(N, T + 1), dtype=np.int32)
    topk_ids = rng.integers(0, V, size=(N, lsteps, K), dtype=np.int32)
    topk_lp = (-rng.uniform(0.05, 5.0, size=(N, lsteps, K))).astype(np.float16)
    topk_logz = rng.uniform(1.0, 12.0, size=(N, lsteps)).astype(np.float16)

    # v1 shard (full backward compatibility)
    p_v1 = tmp_path / f"v1_s{stride}.logits.zst"
    h1, _, _ = ls.write_logit_shard(
        p_v1,
        teacher="Qwen/Qwen4-v1",
        vocab_size=V,
        stride=stride,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )
    assert h1.version == 1
    assert h1.teacher_id == "Qwen/Qwen4-v1"
    assert not h1.has_logz and not h1.gold_included
    d1 = ls.read_logit_shard(p_v1, validate_values=True)
    assert d1.topk_logz is None
    assert np.array_equal(d1.topk_ids, topk_ids)
    assert np.array_equal(d1.topk_logprobs, topk_lp)

    # v2 shard with logZ_T + gold_included + compact_stride2 flag
    p_v2 = tmp_path / f"v2_s{stride}.logits.zst"
    h2, _, _ = ls.write_logit_shard(
        p_v2,
        teacher="Qwen/Qwen4-v2",
        vocab_size=V,
        stride=stride,
        tokens=tokens,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
        topk_logz=topk_logz,
        gold_included=True,
        compact_stride2=(stride == 2),
    )
    assert h2.version == 2
    assert h2.teacher_id == "Qwen/Qwen4-v2"
    assert h2.has_logz and h2.gold_included
    assert h2.compact_stride2 == (stride == 2)
    d2 = ls.read_logit_shard(p_v2, validate_values=True)
    assert d2.topk_logz is not None
    assert np.array_equal(d2.topk_logz, topk_logz)
    assert np.array_equal(d2.topk_ids, topk_ids)

    # OfflineLogitShardDataset default prefetch_batches == 8 and compact_stride2 option
    ds = ls.OfflineLogitShardDataset(
        p_v2,
        batch_size=2,
        seq_len=T,
        shuffle_shards=False,
        compact_stride2=(stride == 2),
    )
    try:
        assert ds.prefetch_batches == 8
        assert ds.teacher_id == "Qwen/Qwen4-v2"
        x, y, ids, lp, mask = ds.next_batch()
        assert x.shape == (2, T) and y.shape == (2, T)
        expected_t_logits = lsteps if stride == 2 else T
        assert ids.shape == (2, expected_t_logits, K)
        assert lp.shape == (2, expected_t_logits, K)
        assert mask.shape == (2, T)
    finally:
        ds.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_lm_head_topk_gold_force_inclusion_and_logz(dtype: torch.dtype):
    torch.manual_seed(7)
    B, T, D, V, K = 2, 10, 16, 128, 4
    h = torch.randn(B, T, D, dtype=dtype)
    w = torch.randn(V, D, dtype=dtype)

    def lm_head(x: torch.Tensor) -> torch.Tensor:
        return x @ w.t()

    # Construct targets: half guaranteed outside top-K (lowest logit token), half inside top-K (argmax).
    full_logits = lm_head(h.reshape(-1, D)).float().view(B, T, V)
    lse_ref = torch.logsumexp(full_logits, dim=-1)
    argmin_tok = full_logits.argmin(dim=-1)
    argmax_tok = full_logits.argmax(dim=-1)
    targets = torch.where(
        (torch.arange(T).unsqueeze(0) % 2) == 0,
        argmin_tok,
        argmax_tok,
    )

    ids, lp, logz = etl.chunked_lm_head_topk(
        h,
        lm_head,
        top_k=K,
        stride=1,
        chunk_size=7,
        targets=targets,
        force_include_gold=True,
        return_logz=True,
    )
    assert ids.shape == (B, T, K)
    assert lp.shape == (B, T, K)
    assert logz.shape == (B, T)

    # Every gold target must appear in ids, with exact logprob = logit[gold] - logsumexp.
    for b in range(B):
        for t in range(T):
            g = int(targets[b, t].item())
            row_ids = ids[b, t].tolist()
            assert g in row_ids
            slot = row_ids.index(g)
            expected_lp = float((full_logits[b, t, g] - lse_ref[b, t]).to(torch.float16).item())
            assert abs(float(lp[b, t, slot].item()) - expected_lp) <= 5e-2
            if t % 2 == 0:
                # Missing gold target replaced rank-K (last) slot
                assert slot == K - 1

    # Relative logZ stored for stored T=1 log-probs at logz_temperature=1.0 is 0.0.
    torch.testing.assert_close(logz.float(), torch.zeros_like(lse_ref), atol=1e-4, rtol=1e-4)


def test_extract_shards_resume_checks_teacher_id_and_zero_cpu_sync_in_hook(tmp_path: Path):
    V, T, K = 64, 8, 4
    shard_bin = tmp_path / "in_000.bin"
    rng = np.random.default_rng(5)
    toks = rng.integers(0, V, size=(3 * (T + 1),), dtype=np.uint32)
    toks.tofile(shard_bin)
    out_dir = tmp_path / "logits"

    class _DummyExtractor:
        def __init__(self, fill_id: int) -> None:
            self.fill_id = fill_id
            self.calls = 0

        def extract_batch(self, input_ids, *, top_k=4, stride=1, target_ids=None, force_include_gold=False, return_logz=False, logz_temperature=1.0):
            self.calls += 1
            B, seq_len = input_ids.shape
            lsteps = ls.logit_positions_per_seq(seq_len, stride)
            ids = np.full((B, lsteps, top_k), self.fill_id, dtype=np.int32)
            lp = np.full((B, lsteps, top_k), -1.0, dtype=np.float16)
            if return_logz:
                lz = np.full((B, lsteps), 2.0, dtype=np.float16)
                return ids, lp, lz
            return ids, lp

    ex1 = _DummyExtractor(fill_id=1)
    s1 = etl.extract_shards(
        ex1, [shard_bin], out_dir, teacher="teacher-A", vocab_size=V, seq_len=T, top_k=K, resume=True
    )
    assert s1["written_shards"] == 1 and ex1.calls == 1

    # Same teacher -> resume skips
    ex2 = _DummyExtractor(fill_id=2)
    s2 = etl.extract_shards(
        ex2, [shard_bin], out_dir, teacher="teacher-A", vocab_size=V, seq_len=T, top_k=K, resume=True
    )
    assert s2["skipped_shards"] == 1 and ex2.calls == 0

    # Different teacher -> resume MUST NOT skip; regenerates with teacher-B
    ex3 = _DummyExtractor(fill_id=3)
    s3 = etl.extract_shards(
        ex3, [shard_bin], out_dir, teacher="teacher-B", vocab_size=V, seq_len=T, top_k=K, resume=True
    )
    assert s3["written_shards"] == 1 and s3["skipped_shards"] == 0 and ex3.calls == 1
    hdr = ls.read_logit_shard_header(out_dir / "in_000.logits.zst")
    assert hdr.teacher == "teacher-B"

    # Verify _VLLMHookCollector._on_forward has zero .cpu() calls in its AST.
    on_fwd_tree = ast.parse(textwrap.dedent(inspect.getsource(etl._VLLMHookCollector._on_forward)))
    cpu_calls = [
        n for n in ast.walk(on_fwd_tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "cpu"
    ]
    assert cpu_calls == []

    # Verify parse_args defaults for B6
    args = etl.parse_args(["--data-path", str(shard_bin), "--out-dir", str(out_dir)])
    assert args.enforce_eager is False
    assert args.zstd_level == 1
    assert args.max_pending == 2
    assert args.seq_len == 2048
    assert args.max_num_batched_tokens == 131072


# ---------------------------------------------------------------------------
# B5: WiSE-FT & Model Souping script
# ---------------------------------------------------------------------------


def test_merge_wise_ft_and_model_souping(tmp_path: Path):
    canon = torch.arange(1, 17, dtype=torch.int64)
    c1 = tmp_path / "c1.pt"
    c2 = tmp_path / "c2.pt"
    c3 = tmp_path / "c3.pt"
    for p, val, step in [(c1, 1.0, 100), (c2, 3.0, 200), (c3, 5.0, 300)]:
        torch.save(
            {
                "config": {"variant": "looped_engram_50m", "engram_dropout": 0.1},
                "step": step,
                "tokens_seen": step * 1000,
                "param_counts": {"total": 100},
                "model_state_dict": {
                    "w_fp32": torch.full((4, 4), val, dtype=torch.float32),
                    "w_bf16": torch.full((4,), val, dtype=torch.bfloat16),
                    "engram_table.canon_table": canon.clone(),
                },
                "optimizer_state_dict": {"dummy": True},
            },
            p,
        )

    # WiSE-FT 2-checkpoint interpolation: (1 - 0.25) * 1.0 + 0.25 * 3.0 = 1.5
    wise_out = tmp_path / "wise.pt"
    merge_wise_ft.main(["--base-ckpt", str(c1), "--ft-ckpt", str(c2), "--alpha", "0.25", "--out", str(wise_out)])
    w_pl = torch.load(wise_out, map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in w_pl
    assert w_pl["config"]["engram_dropout"] == 0.1
    assert w_pl["merge_meta"]["mode"] == "wise_ft"
    assert math.isclose(w_pl["merge_meta"]["alpha"], 0.25)
    torch.testing.assert_close(w_pl["model_state_dict"]["w_fp32"], torch.full((4, 4), 1.5))
    assert w_pl["model_state_dict"]["w_bf16"].dtype == torch.bfloat16
    torch.testing.assert_close(w_pl["model_state_dict"]["w_bf16"].float(), torch.full((4,), 1.5))
    assert torch.equal(w_pl["model_state_dict"]["engram_table.canon_table"], canon)

    # N-checkpoint Model Souping: uniform average of (1, 3, 5) = 3.0
    soup_out = tmp_path / "soup.pt"
    merge_wise_ft.main(["--ckpts", str(c1), str(c2), str(c3), "--out", str(soup_out)])
    s_pl = torch.load(soup_out, map_location="cpu", weights_only=False)
    assert s_pl["merge_meta"]["mode"] == "soup"
    assert len(s_pl["merge_meta"]["sources"]) == 3
    torch.testing.assert_close(s_pl["model_state_dict"]["w_fp32"], torch.full((4, 4), 3.0))


# ---------------------------------------------------------------------------
# B5: SFT defaults, SCIQ 3-option fix, deterministic hints, replay encoding,
#     index-0 truncation mask fix, WSD linear decay + --keep-decay-ckpts
# ---------------------------------------------------------------------------


def test_sft_defaults_sciq_3opt_replay_and_index0_truncation_fix():
    sft_args = train_sft.parse_args([])
    assert sft_args.engram_lr_mult == 0.0
    assert math.isclose(sft_args.lr, 2e-5)
    assert sft_args.engram_dropout is None  # P1-6: preserve cfg default 0.1 unless overridden

    psr_args = psr.parse_args([])
    assert math.isclose(psr_args.reasoning_ratio, 0.50)
    assert math.isclose(psr_args.smoltalk_ratio, 0.25)
    assert math.isclose(psr_args.mc_replay_ratio, 0.15)
    assert math.isclose(psr_args.pretrain_replay_ratio, 0.10)
    assert psr_args.sciq_num_options == 3

    # Deterministic math hints: no random < 0.5 in _iter_metamath / _iter_orca_math
    assert "random" not in inspect.getsource(psr._iter_metamath)
    assert "random" not in inspect.getsource(psr._iter_orca_math)

    tok = _MiniTok(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "\n"], special_ids=[0, 1, 2])
    sciq_row = {
        "question": "Which organelle produces ATP?",
        "support": " ".join(f"fact{i}" for i in range(25)),
        "correct_answer": "mitochondria",
        "distractor1": "ribosome",
        "distractor2": "nucleus",
        "distractor3": "lysosome",
    }
    res = psr.format_sciq_row(sciq_row, tok, rng=random.Random(1), min_think_tokens=15, max_think_tokens=150)
    assert res is not None
    rec, _, _ = res
    user_msg = rec["messages"][0]["content"]
    asst_msg = rec["messages"][1]["content"]
    # 3-option BBH-aligned format: (A), (B), (C) only (no (D))
    assert "(A)" in user_msg and "(B)" in user_msg and "(C)" in user_msg
    assert "(D)" not in user_msg
    assert "e.g. (A), (B), or (C), on the last line." in user_msg
    assert asst_msg.splitlines()[-1] in {"(A)", "(B)", "(C)"}

    # Raw MC completion replay & FineWeb-Edu pretraining replay encoding
    mc_res = psr.format_mc_replay_row(sciq_row, tok)
    assert mc_res is not None
    mc_ids, mc_mask = train_sft.encode_sft_record(mc_res[0], tok)
    assert len(mc_ids) == len(mc_mask) and any(mc_mask) and not mc_mask[0]

    pt_row = {"text": " ".join(f"word{i}" for i in range(80))}
    pt_res = psr.format_pretrain_replay_row(pt_row, tok, min_tokens=10, max_tokens=50)
    assert pt_res is not None
    pt_ids, pt_mask = train_sft.encode_sft_record(pt_res[0], tok)
    assert len(pt_ids) == 50 and pt_mask[0] is False and all(pt_mask[1:])

    # Index-0 truncation mask loss fix:
    # Conversation longer than seq_len + 1 where mask[0] is True, mask[1:seq_len+1] are False,
    # and the actual supervised assistant turn starts after seq_len + 1 must NOT be dropped!
    seq_len = 16
    long_ids = list(range(10, 10 + 40))
    long_mask = [True] + [False] * 24 + [True] * 10 + [False] * 5
    blocks = list(train_sft.pack_sft_sequences([(long_ids, long_mask)], seq_len=seq_len, separator_id=0, pad_id=0))
    assert len(blocks) == 1
    x_blk, y_blk = blocks[0]
    assert x_blk.shape == (seq_len,) and y_blk.shape == (seq_len,)
    assert int((y_blk != -100).sum().item()) > 0


def test_wsd_linear_decay_and_keep_decay_ckpts(tmp_path: Path):
    # WSD linear decay (default): decay_start = 100 - 21 = 79, step 89 is exact midpoint (0.5).
    mid_lin = train_mod.get_lr_multiplier("wsd", 89, 100, 10, 21, min_lr_ratio=0.0, wsd_decay_shape="linear")
    assert math.isclose(mid_lin, 0.5, rel_tol=1e-6)
    end_lin = train_mod.get_lr_multiplier("wsd", 99, 100, 10, 20, min_lr_ratio=0.0, wsd_decay_shape="linear")
    assert math.isclose(end_lin, 0.0, abs_tol=1e-9)

    # Cosine vs linear differ at 25% decay progress
    p25_lin = train_mod.wsd_lr_multiplier(85, 101, 10, 21, min_lr_ratio=0.0, decay_shape="linear")
    p25_cos = train_mod.wsd_lr_multiplier(85, 101, 10, 21, min_lr_ratio=0.0, decay_shape="cosine")
    assert math.isclose(p25_lin, 0.75, rel_tol=1e-6)
    assert p25_cos > p25_lin

    # --keep-decay-ckpts preserves decay-phase ckpt_step_*.pt files instead of rotating them
    out_dir = tmp_path / "wsd_keep_decay"
    args = train_mod.parse_args(
        [
            "--variant", "plain_50m",
            "--out-dir", str(out_dir),
            "--synthetic",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--lr-schedule", "wsd",
            "--wsd-decay-shape", "linear",
            "--min-lr-ratio", "0.0",
            "--warmup-frac", "0.0",
            "--decay-frac", "0.5",
            "--seq-len", "16",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--save-every", "1",
            "--keep-last-ckpts", "1",
            "--keep-decay-ckpts",
            "--eval-every", "0",
            "--log-every", "10",
            "--ce-chunk-size", "16",
        ]
    )
    assert args.wsd_decay_shape == "linear"
    assert args.keep_decay_ckpts is True

    # Run tiny 4-step CPU smoke with patched preset for speed
    tiny_cfg = {
        "vocab_size": 64,
        "dim": 32,
        "d_emb": 16,
        "d_ff": 64,
        "n_heads": 2,
        "n_kv_heads": 2,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 0,
        "max_seq_len": 32,
    }
    orig_preset = train_mod.get_preset_config

    def _tiny_preset(variant: str, **ov):
        ov.update(tiny_cfg)
        return orig_preset(variant, **ov)

    with mock.patch.object(train_mod, "get_preset_config", side_effect=_tiny_preset):
        train_mod.train(args)

    # Decay starts at step 2 (4 - 2 = 2); steps 2, 3, 4 are all preserved despite keep_last_ckpts=1.
    saved_steps = sorted(p.name for p in out_dir.glob("ckpt_step_*.pt"))
    assert "ckpt_step_2.pt" in saved_steps
    assert "ckpt_step_3.pt" in saved_steps
    assert "ckpt_step_4.pt" in saved_steps


# ---------------------------------------------------------------------------
# B8: Cudagraph engram_dropout config provenance & run_g4.sh / run_extract_g4.sh defaults
# ---------------------------------------------------------------------------


def test_cudagraphs_preserves_engram_dropout_config_provenance(tmp_path: Path):
    out_dir = tmp_path / "cg_provenance"
    args = train_mod.parse_args(
        [
            "--variant", "looped_engram_50m",
            "--out-dir", str(out_dir),
            "--synthetic",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-compile",
            "--cudagraphs",
            "--engram-dropout", "0.15",
            "--small-engram-for-test",
            "--seq-len", "16",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--max-steps", "1",
            "--save-every", "1",
            "--eval-every", "0",
            "--ce-chunk-size", "16",
        ]
    )

    tiny_cfg = {
        "vocab_size": 64,
        "dim": 32,
        "d_emb": 16,
        "d_ff": 64,
        "n_heads": 2,
        "n_kv_heads": 2,
        "n_prelude_layers": 1,
        "n_core_layers": 1,
        "n_coda_layers": 1,
        "default_num_loops": 2,
        "max_loops": 4,
        "max_seq_len": 32,
        "engram_d_head": 4,
        "engram_core_layer_idx": 0,
        "engram_2gram_primes": (31, 37),
        "engram_3gram_primes": (41, 43),
    }
    orig_preset = train_mod.get_preset_config
    seen_runtime_dropout: list[float] = []
    orig_build = train_mod.build_model

    def _tiny_preset(variant: str, **ov):
        ov.update(tiny_cfg)
        return orig_preset(variant, **ov)

    def _capture_build(cfg, **kw):
        m = orig_build(cfg, **kw)
        return m

    with mock.patch.object(train_mod, "get_preset_config", side_effect=_tiny_preset):
        orig_save = train_mod.save_checkpoint

        def _spy_save(path, model, *a, **kw):
            if getattr(model, "engram_table", None) is not None:
                seen_runtime_dropout.append(float(model.engram_table.dropout.p))
            return orig_save(path, model, *a, **kw)

        with mock.patch.object(train_mod, "save_checkpoint", side_effect=_spy_save):
            train_mod.train(args)

    # Runtime dropout was forced to 0.0 for cudagraph safety,
    assert seen_runtime_dropout and all(p == 0.0 for p in seen_runtime_dropout)
    # BUT saved checkpoint config preserves the true 0.15 engram_dropout provenance!
    ckpt = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert math.isclose(ckpt["config"]["engram_dropout"], 0.15, rel_tol=1e-6)


def test_run_g4_and_run_extract_g4_scripts_flags_and_defaults():
    for name in ("run_g4.sh", "run_extract_g4.sh"):
        script = REPO_ROOT / name
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n {name} failed: {res.stderr}"

    g4_text = (REPO_ROOT / "run_g4.sh").read_text(encoding="utf-8")
    assert 'NO_FUSED_OPS="${NO_FUSED_OPS:-0}"' in g4_text
    assert 'SEQ_LEN="${SEQ_LEN:-2048}"' in g4_text
    assert 'SFT_ENGRAM_LR_MULT="${SFT_ENGRAM_LR_MULT:-0.0}"' in g4_text
    assert 'SFT_LR="${SFT_LR:-2e-5}"' in g4_text
    assert "--teacher-logits-dir)" in g4_text
    assert '--teacher-logits-dir "$TEACHER_LOGITS_DIR"' in g4_text
    # Both SFT+KD and SFT explicitly pass --engram-lr-mult "$SFT_ENGRAM_LR_MULT"
    assert g4_text.count('--engram-lr-mult "$SFT_ENGRAM_LR_MULT"') == 2

    ext_text = (REPO_ROOT / "run_extract_g4.sh").read_text(encoding="utf-8")
    assert 'SEQ_LEN="${SEQ_LEN:-2048}"' in ext_text
    assert 'MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-65536}"' in ext_text
    assert 'ZSTD_LEVEL="${ZSTD_LEVEL:-1}"' in ext_text
    assert 'MAX_PENDING="${MAX_PENDING:-2}"' in ext_text
    assert "--no-enforce-eager" in ext_text
    assert "--force-include-gold" in ext_text
