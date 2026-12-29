"""Tests for K-way multi-shard interleaved logit shard streaming (Stage 2 KD).

Covers `InterleavedLogitShardStream` (logit_shards.py) and the `--interleave-shards`
wiring in train_kd.py: domain mixing, exact epoch coverage, bit-exact checkpoint
resume, legacy single-shard data_state compatibility, K edge cases, FD/memory
hygiene, and an end-to-end train_kd multi-shard resume.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import logit_shards as ls
import train_kd

VOCAB = 256
SEQ_LEN = 16
TOP_K = 8


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _write_domain_shard(
    path: Path,
    domain: int,
    num_seqs: int,
    *,
    seq_len: int = SEQ_LEN,
    vocab_size: int = VOCAB,
    top_k: int = TOP_K,
    seed: int = 0,
    stride: int = 1,
    with_logz: bool = False,
    explicit_targets: bool = False,
) -> None:
    """Write a shard whose sequences are identifiable: token0 = domain, token1 = seq idx."""
    rng = np.random.default_rng(seed + 1000 * domain)
    lsteps = ls.logit_positions_per_seq(seq_len, stride)
    topk_ids = rng.integers(0, vocab_size, size=(num_seqs, lsteps, top_k), dtype=np.int32)
    topk_lp = -np.sort(
        rng.exponential(scale=1.5, size=(num_seqs, lsteps, top_k)), axis=-1
    ).astype(np.float16)
    kwargs = dict(
        teacher="tiny-teacher",
        vocab_size=vocab_size,
        stride=stride,
        topk_ids=topk_ids,
        topk_logprobs=topk_lp,
    )
    if with_logz:
        kwargs["topk_logz"] = -rng.exponential(
            scale=1.0, size=(num_seqs, lsteps)
        ).astype(np.float16)
    if explicit_targets:
        input_ids = rng.integers(0, vocab_size, size=(num_seqs, seq_len), dtype=np.int32)
        input_ids[:, 0] = domain
        input_ids[:, 1] = np.arange(num_seqs, dtype=np.int32)
        target_ids = rng.integers(0, vocab_size, size=(num_seqs, seq_len), dtype=np.int32)
        target_ids[:, 3] = -100  # ignore positions -> kl_mask must be False there
        kwargs["input_ids"] = input_ids
        kwargs["target_ids"] = target_ids
    else:
        tokens = rng.integers(0, vocab_size, size=(num_seqs, seq_len + 1), dtype=np.int32)
        tokens[:, 0] = domain
        tokens[:, 1] = np.arange(num_seqs, dtype=np.int32)
        kwargs["tokens"] = tokens
    ls.write_logit_shard(path, **kwargs)


def _make_shard_dir(tmp_path: Path, num_shards: int, num_seqs: int, **kw) -> Path:
    d = tmp_path / "shards"
    d.mkdir(exist_ok=True)
    for i in range(num_shards):
        _write_domain_shard(d / f"shard_{i}.zst", domain=i, num_seqs=num_seqs, seed=i, **kw)
    return d


def _keys(x: np.ndarray) -> list[tuple[int, int]]:
    return [(int(r[0]), int(r[1])) for r in x]


def _batch_keys(batch) -> list[tuple[int, int]]:
    return _keys(batch[0].numpy())


def _all_close_tuples(a: tuple, b: tuple) -> bool:
    assert len(a) == len(b)
    for ta, tb in zip(a, b):
        if ta is None or tb is None:
            assert ta is None and tb is None
            continue
        na = ta.numpy() if hasattr(ta, "numpy") else np.asarray(ta)
        nb = tb.numpy() if hasattr(tb, "numpy") else np.asarray(tb)
        if not np.array_equal(na, nb):
            return False
    return True


# ---------------------------------------------------------------------------
# domain mixing + coverage
# ---------------------------------------------------------------------------


def test_domain_mixing_k4(tmp_path: Path):
    """With 4 distinct-domain shards and K=4, batches mix domains instead of
    exhausting shard 0 first (legacy sequential behavior)."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=8, seq_len=SEQ_LEN, seed=42, interleave_shards=4, prefetch_batches=0
    )
    try:
        first = _batch_keys(st.next_batch())
        domains_in_first = {k[0] for k in first}
        assert len(domains_in_first) >= 3, f"first batch not mixed: {first}"
        # legacy sequential would put all 8 sequences of one shard in batch 0
        assert len(domains_in_first) > 1

        # determinism: a fresh stream with the same seed reproduces the same batch
        st2 = ls.InterleavedLogitShardStream(
            d, batch_size=8, seq_len=SEQ_LEN, seed=42, interleave_shards=4, prefetch_batches=0
        )
        try:
            assert _batch_keys(st2.next_batch()) == first
        finally:
            st2.close()
    finally:
        st.close()


def test_epoch_coverage_exact_zero_dups_drops(tmp_path: Path):
    """Every sequence from every shard is yielded exactly once per epoch."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    total = 32
    st = ls.InterleavedLogitShardStream(
        d, batch_size=8, seq_len=SEQ_LEN, seed=3, interleave_shards=3, prefetch_batches=0
    )
    try:
        for epoch in range(2):
            seen: list[tuple[int, int]] = []
            for _ in range(total // 8):
                seen.extend(_batch_keys(st.next_batch()))
            counts = Counter(seen)
            expected = {(dom, i) for dom in range(4) for i in range(8)}
            assert set(counts.keys()) == expected, f"epoch {epoch}: missing/extra keys"
            assert all(v == 1 for v in counts.values()), f"epoch {epoch}: duplicates"
    finally:
        st.close()


def test_epoch_wraparound_advances_and_reshuffles(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=8, seq_len=SEQ_LEN, seed=11, interleave_shards=2, prefetch_batches=0
    )
    try:
        assert st.state_dict()["epoch"] == 0
        for _ in range(4):  # exactly one epoch (32 seqs)
            st.next_batch()
        st.next_batch()  # first batch of epoch 1 forces the wrap
        sd = st.state_dict()
        assert sd["epoch"] == 1
        assert sorted(sd["order"]) == [0, 1, 2, 3]
        # deterministic across fresh constructions
        st2 = ls.InterleavedLogitShardStream(
            d, batch_size=8, seq_len=SEQ_LEN, seed=11, interleave_shards=2, prefetch_batches=0
        )
        try:
            for _ in range(5):
                st2.next_batch()
            assert st2.state_dict()["order"] == sd["order"]
        finally:
            st2.close()
    finally:
        st.close()


# ---------------------------------------------------------------------------
# bit-exact resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefetch_batches", [0, 3])
def test_bit_exact_resume_mid_epoch(tmp_path: Path, prefetch_batches: int):
    """Interrupt after N batches, save state_dict, resume in a fresh stream: the
    remaining sequence stream must match the uninterrupted run bit-for-bit."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=16)

    def run(n_pre: int, n_post: int, state=None):
        st = ls.InterleavedLogitShardStream(
            d,
            batch_size=5,
            seq_len=SEQ_LEN,
            seed=7,
            interleave_shards=3,
            prefetch_batches=prefetch_batches,
        )
        try:
            if state is not None:
                st.load_state_dict(state)
            for _ in range(n_pre):
                st.next_batch()
            sd = st.state_dict()
            batches = [st.next_batch() for _ in range(n_post)]
            return sd, batches
        finally:
            st.close()

    sd_ref, ref = run(7, 9)
    _, resumed = run(0, 9, state=sd_ref)
    assert len(ref) == len(resumed)
    for i, (ba, bb) in enumerate(zip(ref, resumed)):
        assert _all_close_tuples(ba, bb), f"batch {i} diverged after resume"


def test_state_dict_is_json_serializable(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=4, seq_len=SEQ_LEN, seed=5, interleave_shards=2, prefetch_batches=0
    )
    try:
        st.next_batch()
        sd = st.state_dict()
        json.dumps(sd)  # must not raise (rng state stored as lists)
        assert sd["shard_stream"] == "interleaved"
        assert sd["interleave_shards"] == 2
        assert len(sd["pool"]) == 2
    finally:
        st.close()


def test_legacy_class_rejects_interleaved_state(tmp_path: Path):
    """Feeding an interleaved data_state to the legacy dataset must fail loudly
    instead of silently misparsing the cursor."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=4, seq_len=SEQ_LEN, seed=5, interleave_shards=2, prefetch_batches=0
    )
    try:
        st.next_batch()
        sd = st.state_dict()
    finally:
        st.close()
    leg = ls.OfflineLogitShardDataset(d, batch_size=4, seq_len=SEQ_LEN, prefetch_batches=0)
    try:
        with pytest.raises(ValueError, match="interleaved"):
            leg.load_state_dict(sd)
    finally:
        leg.close()


# ---------------------------------------------------------------------------
# legacy data_state compatibility
# ---------------------------------------------------------------------------


def test_legacy_state_dict_with_names_loads_and_preserves_coverage(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=16)
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=5,
        seq_len=SEQ_LEN,
        seed=7,
        interleave_shards=2,
        prefetch_batches=0,
        shuffle_shards=False,
    )
    try:
        legacy = {
            "epoch": 0,
            "order": [0, 1, 2, 3],
            "order_idx": 1,
            "seq_offset": 4,
            "shard_names": [f"shard_{i}.zst" for i in range(4)],
        }
        st.load_state_dict(legacy)  # must not raise
        seen: list[tuple[int, int]] = []
        for _ in range(12):  # 60 draws; remaining in epoch 0 = 64 - 16 - 4 = 44
            seen.extend(_batch_keys(st.next_batch()))
        remaining_expected = (
            {(1, i) for i in range(4, 16)}
            | {(2, i) for i in range(16)}
            | {(3, i) for i in range(16)}
        )
        first44 = seen[:44]
        assert set(first44) == remaining_expected
        assert all(v == 1 for v in Counter(first44).values()), "duplicates after legacy load"
        # consumed sequences (shard 0, shard 1 rows 0..3) must not reappear in epoch 0
        assert not any(k[0] == 0 for k in first44)
        assert not any(k == (1, i) for k in first44 for i in range(4))
    finally:
        st.close()


def test_legacy_state_dict_without_names_loads(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=4,
        seq_len=SEQ_LEN,
        seed=5,
        interleave_shards=2,
        prefetch_batches=0,
        shuffle_shards=False,
    )
    try:
        legacy = {"epoch": 0, "order": [0, 1, 2], "order_idx": 1, "seq_offset": 2}
        st.load_state_dict(legacy)  # index-based legacy cursor: must not raise
        seen: list[tuple[int, int]] = []
        for _ in range(6):  # 24 draws; remaining = 24 - 8 - 2 = 14
            seen.extend(_batch_keys(st.next_batch()))
        remaining_expected = {(1, i) for i in range(2, 8)} | {(2, i) for i in range(8)}
        assert set(seen[:14]) == remaining_expected
        assert all(v == 1 for v in Counter(seen[:14]).values())
    finally:
        st.close()


def test_legacy_state_with_deleted_current_shard_skips_to_surviving(tmp_path: Path):
    """Wave-cleanup scenario: the shard the legacy cursor sat on was deleted."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    (d / "shard_1.zst").unlink()  # delete the shard the cursor was on
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=4,
        seq_len=SEQ_LEN,
        seed=5,
        interleave_shards=2,
        prefetch_batches=0,
        shuffle_shards=False,
    )
    try:
        legacy = {
            "epoch": 0,
            "order": [0, 1, 2, 3],
            "order_idx": 1,
            "seq_offset": 3,
            "shard_names": [f"shard_{i}.zst" for i in range(4)],
        }
        st.load_state_dict(legacy)  # must not raise
        seen: list[tuple[int, int]] = []
        for _ in range(4):  # 16 draws; remaining = shard2 (8) + shard3 (8)
            seen.extend(_batch_keys(st.next_batch()))
        expected = {(2, i) for i in range(8)} | {(3, i) for i in range(8)}
        assert set(seen[:16]) == expected
        assert all(v == 1 for v in Counter(seen[:16]).values())
    finally:
        st.close()


# ---------------------------------------------------------------------------
# K edge cases + legacy equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shard_kw,stream_kw",
    [
        ({}, {}),
        ({"stride": 2}, {}),
        ({"stride": 2}, {"compact_stride2": True}),
        ({"explicit_targets": True}, {}),
        ({"with_logz": True}, {"return_logz": True}),
    ],
    ids=["stride1", "stride2", "stride2-compact", "explicit-targets", "logz"],
)
def test_k1_matches_legacy_sequential(tmp_path: Path, shard_kw: dict, stream_kw: dict):
    """K=1 must reproduce the legacy single-shard-at-a-time stream exactly, across
    stride/compact/explicit-target/logz variants."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8, **shard_kw)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=True)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=1, **kw, **stream_kw)
    leg = ls.OfflineLogitShardDataset(d, **kw, **stream_kw)
    try:
        for i in range(8):  # 32 draws > one full epoch (24 seqs), crosses the wrap
            ba = st.next_batch()
            bb = leg.next_batch()
            assert _all_close_tuples(ba, bb), f"batch {i} differs from legacy"
    finally:
        st.close()
        leg.close()


def test_k_gt_num_shards(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=6, seq_len=SEQ_LEN, seed=9, interleave_shards=8, prefetch_batches=0
    )
    try:
        assert st._pool_size == 3  # min(K, num_shards)
        seen: list[tuple[int, int]] = []
        for _ in range(4):  # 24 draws = one epoch
            seen.extend(_batch_keys(st.next_batch()))
        expected = {(dom, i) for dom in range(3) for i in range(8)}
        assert set(seen) == expected
        assert all(v == 1 for v in Counter(seen).values())
    finally:
        st.close()


def test_single_shard_matches_legacy(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=1, num_seqs=16)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=True)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=4, **kw)
    leg = ls.OfflineLogitShardDataset(d, **kw)
    try:
        assert st._pool_size == 1
        for i in range(6):
            assert _all_close_tuples(st.next_batch(), leg.next_batch()), f"batch {i}"
    finally:
        st.close()
        leg.close()


def test_huge_k_is_capped_with_warning(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=4)
    with pytest.warns(UserWarning, match="clamping"):
        st = ls.InterleavedLogitShardStream(
            d, batch_size=2, seq_len=SEQ_LEN, interleave_shards=10_000, prefetch_batches=0
        )
    try:
        assert st.interleave_shards == ls.MAX_INTERLEAVE_SHARDS
    finally:
        st.close()


def test_invalid_k_rejected(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=4)
    with pytest.raises(ValueError):
        ls.InterleavedLogitShardStream(
            d, batch_size=2, seq_len=SEQ_LEN, interleave_shards=0, prefetch_batches=0
        )


# ---------------------------------------------------------------------------
# FD + memory hygiene
# ---------------------------------------------------------------------------


def _count_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_fd_hygiene_bounded_and_closed(tmp_path: Path):
    """FD count stays bounded while iterating across many shard EOFs and returns to
    baseline after close()."""
    d = _make_shard_dir(tmp_path, num_shards=6, num_seqs=4)
    base = _count_fds()
    st = ls.InterleavedLogitShardStream(
        d, batch_size=3, seq_len=SEQ_LEN, seed=1, interleave_shards=4, prefetch_batches=0
    )
    try:
        peak = base
        for _ in range(30):  # 90 draws over 24 seqs -> several epochs, many EOFs
            st.next_batch()
            peak = max(peak, _count_fds())
        # 4 slots x up to 4 region streams + slack; must not grow per shard opened
        assert peak <= base + 4 * 4 + 8, f"fd leak: base={base} peak={peak}"
    finally:
        st.close()
    assert _count_fds() <= base + 1, "fds not released after close()"


@pytest.mark.skipif(not ls.has_zstandard(), reason="requires zstandard package")
def test_chunked_reader_memory_bounded(tmp_path: Path):
    """The chunked reader never holds a whole shard in RAM: buffered bytes stay
    O(chunk_target) while streaming a shard much larger than the buffers."""
    d = tmp_path / "big"
    d.mkdir()
    num_seqs, seq_len, top_k = 4096, 128, 16
    _write_domain_shard(
        d / "big.zst", domain=0, num_seqs=num_seqs, seq_len=seq_len, top_k=top_k, seed=0
    )
    raw_size = (d / "big.zst").stat().st_size
    reader = ls._ShardChunkReader(d / "big.zst", chunk_target_bytes=1 << 20)
    try:
        assert reader.streaming is True
        peak = 0
        for s in range(num_seqs):
            piece = reader.read_seqs(s, s + 1)
            assert piece["input_ids"].shape == (1, seq_len)
            peak = max(peak, reader.buffered_bytes)
        # 3 regions x ~1MiB chunks (+ remainder) << whole shard
        assert peak <= 3 * (1 << 20) * 2, f"buffers grew too large: {peak}"
        assert peak < raw_size, "buffers hold more than the compressed shard itself"
    finally:
        reader.close()
    assert reader.buffered_bytes == 0


@pytest.mark.skipif(not ls.has_zstandard(), reason="requires zstandard package")
def test_stream_pool_memory_bounded(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=64, seq_len=64, top_k=16)
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=4,
        seq_len=64,
        seed=2,
        interleave_shards=4,
        prefetch_batches=0,
        chunk_target_bytes=1 << 20,
    )
    try:
        for _ in range(20):
            st.next_batch()
        total_buffered = sum(
            s.reader.buffered_bytes for s in st._slots if s is not None
        )
        assert total_buffered <= 4 * 4 * (1 << 20) * 2
    finally:
        st.close()


# ---------------------------------------------------------------------------
# train_kd wiring: CLI default + resume auto-detect
# ---------------------------------------------------------------------------


def test_metadata_parity_with_legacy_dataset(tmp_path: Path):
    """InterleavedLogitShardStream must surface the same shard metadata as
    OfflineLogitShardDataset (incl. has_logz / logz_temperature from manifest.json),
    so train_kd's logZ temperature clamping behaves identically on both streams."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8, with_logz=True)
    (d / "manifest.json").write_text(json.dumps({"logz_temperature": 2.0}))
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, return_logz=True)
    leg = ls.OfflineLogitShardDataset(d, **kw)
    inter = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        for attr in (
            "teacher",
            "teacher_id",
            "vocab_size",
            "top_k",
            "stride",
            "shard_seq_len",
            "seq_len",
            "explicit_targets",
            "has_logz",
            "logz_temperature",
            "batch_size",
            "seed",
        ):
            assert getattr(inter, attr, "<missing>") == getattr(leg, attr, "<missing>"), attr
        assert inter.logz_temperature == 2.0
        assert inter.has_logz is True
        assert inter.shard_paths == leg.shard_paths
        for method in ("next_batch", "next_batch_with_state", "state_dict", "load_state_dict", "close"):
            assert hasattr(inter, method), method
        # same batch tuple shape (6-tuple with teacher_logz when return_logz=True)
        assert len(inter.next_batch()) == len(leg.next_batch()) == 6
        # the surfaced logz_temperature feeds train_kd's clamp identically
        new_temp, use_logz, warn = train_kd._resolve_logz_temperature(
            1.5, inter.logz_temperature, inter.has_logz
        )
        new_temp_leg, use_logz_leg, warn_leg = train_kd._resolve_logz_temperature(
            1.5, leg.logz_temperature, leg.has_logz
        )
        assert (new_temp, use_logz, warn) == (new_temp_leg, use_logz_leg, warn_leg)
        assert new_temp == 2.0 and use_logz is True  # clamped to shard logz temp, logz kept
    finally:
        leg.close()
        inter.close()


def test_cli_interleave_shards_default_and_explicit():
    args = train_kd.parse_args([])
    assert args.interleave_shards == 4
    assert args.interleave_shards_explicit is False

    args1 = train_kd.parse_args(["--interleave-shards", "1"])
    assert args1.interleave_shards == 1
    assert args1.interleave_shards_explicit is True

    args8 = train_kd.parse_args(["--interleave-shards", "8"])
    assert args8.interleave_shards == 8
    assert args8.interleave_shards_explicit is True


def _ns(k, explicit):
    from types import SimpleNamespace

    return SimpleNamespace(interleave_shards=k, interleave_shards_explicit=explicit)


def test_select_offline_shard_stream_autodetect():
    sel = train_kd._select_offline_shard_stream
    legacy_state = {"data_state": {"epoch": 0, "order": [0, 1], "order_idx": 0, "seq_offset": 3}}
    interleaved_state = {
        "data_state": {"shard_stream": "interleaved", "interleave_shards": 3}
    }

    # new run, default flag -> K=4 interleaved (when >1 shards)
    k, cls, _ = sel(_ns(4, False), None, 5)
    assert k == 4 and cls is ls.InterleavedLogitShardStream
    # single shard -> legacy class regardless
    k, cls, _ = sel(_ns(4, False), None, 1)
    assert k == 1 and cls is ls.OfflineLogitShardDataset
    # legacy checkpoint + default flag -> legacy stream (bit-exact wave-1 resume)
    k, cls, note = sel(_ns(4, False), legacy_state, 5)
    assert k == 1 and cls is ls.OfflineLogitShardDataset and "legacy" in note
    # interleaved checkpoint + default flag -> restore saved K
    k, cls, note = sel(_ns(4, False), interleaved_state, 5)
    assert k == 3 and cls is ls.InterleavedLogitShardStream
    # explicit flag wins over auto-detect
    k, cls, _ = sel(_ns(2, True), legacy_state, 5)
    assert k == 2 and cls is ls.InterleavedLogitShardStream
    k, cls, _ = sel(_ns(1, True), None, 5)
    assert k == 1 and cls is ls.OfflineLogitShardDataset


# ---------------------------------------------------------------------------
# end-to-end: train_kd with 2 shards, interleaved, then resume
# ---------------------------------------------------------------------------


def _tiny_student_ckpt(path: Path) -> Path:
    from config import get_preset_config
    from model import build_model

    cfg = get_preset_config(
        "looped_engram_100m_v2b",
        vocab_size=VOCAB,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=2,
        max_loops=4,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(67, 71),
        engram_core_layer_idx=0,
        nope_layer_indices=(1,),
        ce_chunk_size=16,
    )
    model = build_model(cfg, load_canon_from_tokenizer=False)
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict(), "step": 0, "tokens_seen": 0}, path)
    return path


def test_train_kd_e2e_multishard_interleave_and_resume(tmp_path: Path):
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=16)
    ckpt_path = _tiny_student_ckpt(tmp_path / "student.pt")
    out_dir = tmp_path / "kd_out"

    common = [
        "--student-ckpt", str(ckpt_path),
        "--teacher-logits-dir", str(d),
        "--out-dir", str(out_dir),
        "--seq-len", str(SEQ_LEN),
        "--batch-size", "2",
        "--grad-accum", "1",
        "--top-k", str(TOP_K),
        "--dtype", "fp32",
        "--device", "cpu",
        "--no-compile",
        "--eval-every", "0",
        "--save-every", "2",
        "--log-every", "1",
        "--val-batches", "0",
        "--seed", "42",
    ]
    args1 = train_kd.parse_args(common + ["--max-steps", "2"])
    res1 = train_kd.train_kd(args1)
    assert res1["steps"] == 2
    assert all(np.isfinite(v) for v in res1["loss_history"])

    ckpt = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["teacher_backend"] == "offline_logits"
    data_state = ckpt.get("data_state")
    assert isinstance(data_state, dict)
    assert data_state.get("shard_stream") == "interleaved"
    assert data_state.get("interleave_shards") == 4

    # resume: auto-detect must restore the interleaved stream and keep training
    args2 = train_kd.parse_args(common + ["--max-steps", "4", "--resume", "auto"])
    res2 = train_kd.train_kd(args2)
    assert res2["steps"] == 4
    assert len(res2["loss_history"]) == 2
    assert all(np.isfinite(v) for v in res2["loss_history"])

    # explicit --interleave-shards 1 must select the legacy sequential stream
    out_dir3 = tmp_path / "kd_out_legacy"
    common3 = [x if x != str(out_dir) else str(out_dir3) for x in common]
    args3 = train_kd.parse_args(common3 + ["--max-steps", "1", "--interleave-shards", "1"])
    res3 = train_kd.train_kd(args3)
    assert res3["steps"] == 1
    ckpt3 = torch.load(out_dir3 / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    ds3 = ckpt3.get("data_state") or {}
    assert ds3.get("shard_stream") != "interleaved"


# ---------------------------------------------------------------------------
# gate-eval-s3 NO-GO regression tests (P1 items 1-4, P2 items 5-8)
# ---------------------------------------------------------------------------


def test_resume_shrink_pool_compacts_survivors(tmp_path: Path):
    """P1.1a: deleting 2 of 4 shards (pool 4->2) must compact the surviving active
    slots into 0..pool_size-1 instead of dropping them and jumping an epoch."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=4, **kw)
    consumed = []
    for _ in range(2):
        consumed.extend(_batch_keys(st.next_batch()))
    state = st.state_dict()
    st.close()
    assert state["epoch"] == 0 and state["next_open"] == 4
    (d / "shard_1.zst").unlink()
    (d / "shard_3.zst").unlink()

    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=4, **kw)
    try:
        st2.load_state_dict(state)
        assert st2.state_dict()["epoch"] == 0  # no epoch jump on load
        assert st2._pool_size == 2
        active = [s for s in st2._slots if s is not None]
        assert len(active) == 2  # survivors compacted, none dropped
        remaining = ({(0, i) for i in range(8)} | {(2, i) for i in range(8)}) - set(consumed)
        got = []
        for _ in range(8):
            if st2.state_dict()["epoch"] != 0:
                break
            got.extend(_batch_keys(st2.next_batch()))
        got_epoch0 = got[: len(remaining)]
        assert len(got_epoch0) == len(remaining)
        assert set(got_epoch0) == remaining
        assert all(v == 1 for v in Counter(got_epoch0).values())
        assert not (set(got_epoch0) & set(consumed))  # nothing re-consumed
    finally:
        st2.close()


def test_resume_all_active_deleted_fills_from_unopened(tmp_path: Path):
    """P1.1b: deleting every active pool shard while epoch-0 shards remain unopened
    must refill the pool from the unopened queue within epoch 0 (no epoch jump)."""
    d = _make_shard_dir(tmp_path, num_shards=5, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    st.next_batch()  # 4 draws: no slot can exhaust yet, pool = shards 0,1
    state = st.state_dict()
    st.close()
    assert state["epoch"] == 0 and state["next_open"] == 2
    (d / "shard_0.zst").unlink()
    (d / "shard_1.zst").unlink()

    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        st2.load_state_dict(state)
        assert st2.state_dict()["epoch"] == 0
        active = [s for s in st2._slots if s is not None]
        assert len(active) == 2  # refilled from the unopened queue, same epoch
        expected = {(dom, i) for dom in (2, 3, 4) for i in range(8)}
        got = []
        for _ in range(8):
            if st2.state_dict()["epoch"] != 0:
                break
            got.extend(_batch_keys(st2.next_batch()))
        got_epoch0 = got[:24]
        assert len(got_epoch0) == 24
        assert set(got_epoch0) == expected
        assert all(v == 1 for v in Counter(got_epoch0).values())
    finally:
        st2.close()


def test_resume_epoch_boundary_with_wave2_shards(tmp_path: Path):
    """P1.1c: resuming at the exact epoch-0 boundary after wave-2 shards were added
    must consume the new shards in epoch 0 instead of jumping straight to epoch 1."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    kw = dict(batch_size=8, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    for _ in range(3):  # 24 draws = exactly one full epoch
        st.next_batch()
    state = st.state_dict()
    st.close()
    assert state["epoch"] == 0 and state["next_open"] == 3
    assert all(e is None for e in state["pool"])  # exact boundary: pool drained
    for i in (3, 4):  # wave-2 shards arrive
        _write_domain_shard(d / f"shard_{i}.zst", domain=i, num_seqs=8, seed=i)

    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        st2.load_state_dict(state)
        assert st2.state_dict()["epoch"] == 0
        active = [s for s in st2._slots if s is not None]
        assert len(active) == 2  # wave-2 shards opened into the pool in epoch 0
        got = []
        for _ in range(2):  # 16 draws = the two wave-2 shards
            got.extend(_batch_keys(st2.next_batch()))
        expected = {(3, i) for i in range(8)} | {(4, i) for i in range(8)}
        assert set(got) == expected
        assert all(v == 1 for v in Counter(got).values())
        assert st2.state_dict()["epoch"] == 0  # still epoch 0 after consuming them
    finally:
        st2.close()


def test_resume_interleaved_checkpoint_single_shard(tmp_path: Path):
    """P1.2: resuming an interleaved checkpoint when only 1 shard remains must not
    crash: selection picks the interleaved class and pool_size degrades to 1."""
    from types import SimpleNamespace

    d = _make_shard_dir(tmp_path, num_shards=1, num_seqs=16)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    ref = ls.InterleavedLogitShardStream(d, interleave_shards=4, **kw)
    for _ in range(2):
        ref.next_batch()
    state = ref.state_dict()
    expected_rest = [ref.next_batch() for _ in range(3)]
    ref.close()

    args = SimpleNamespace(interleave_shards=4, interleave_shards_explicit=False)
    k, cls, _ = train_kd._select_offline_shard_stream(args, {"data_state": state}, num_shards=1)
    assert cls is ls.InterleavedLogitShardStream  # must NOT fall back to legacy
    st = cls(d, interleave_shards=k, **kw)
    try:
        st.load_state_dict(state)  # must not raise
        for i, batch in enumerate(expected_rest):
            assert _all_close_tuples(st.next_batch(), batch), f"batch {i}"
    finally:
        st.close()

    # explicit interleaved mode with a single shard also selects the interleaved class
    args2 = SimpleNamespace(interleave_shards=2, interleave_shards_explicit=True)
    k2, cls2, _ = train_kd._select_offline_shard_stream(args2, None, num_shards=1)
    assert cls2 is ls.InterleavedLogitShardStream and k2 == 2


@pytest.mark.parametrize("cls_kind", ["legacy", "interleaved"])
@pytest.mark.parametrize("compact", [True, False])
def test_odd_klmask_positions_never_garbage(tmp_path: Path, cls_kind: str, compact: bool):
    """P1.3: under stride=2 the builder only writes even kl_mask positions; odd
    positions must be False even when the buffer arrives pre-filled with True."""
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=8, stride=2)
    kw = dict(
        batch_size=4,
        seq_len=SEQ_LEN,
        seed=42,
        prefetch_batches=0,
        shuffle_shards=False,
        compact_stride2=compact,
    )
    if cls_kind == "legacy":
        st = ls.OfflineLogitShardDataset(d, **kw)
    else:
        st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        orig_acquire = st._acquire_batch_buffers_unlocked

        def patched(B, T, T_logits, K, full_overwrite):
            out = orig_acquire(B, T, T_logits, K, full_overwrite)
            out[10].fill(True)  # mask_out numpy buffer pre-filled with garbage
            return out

        st._acquire_batch_buffers_unlocked = patched
        batch = st._build_batch_unlocked()
        mask = batch[4].numpy()
        assert mask.shape == (4, SEQ_LEN)
        assert not mask[:, 1::2].any(), "odd kl_mask positions must be False"
        assert mask[:, 0::2].all()  # even positions still reflect the targets
    finally:
        st.close()


def test_subdirectory_shard_identity_keys(tmp_path: Path):
    """P1.4: domain_a/shard_0000.zst + domain_b/shard_0000.zst must not collide;
    keys become root-relative POSIX paths and resume stays bit-exact on both classes."""
    root = tmp_path / "shards"
    (root / "domain_a").mkdir(parents=True)
    (root / "domain_b").mkdir(parents=True)
    _write_domain_shard(root / "domain_a" / "shard_0000.zst", domain=0, num_seqs=8, seed=0)
    _write_domain_shard(root / "domain_b" / "shard_0000.zst", domain=1, num_seqs=8, seed=1)
    _write_domain_shard(root / "domain_a" / "shard_0001.zst", domain=2, num_seqs=8, seed=2)

    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    expected_keys = [
        "domain_a/shard_0000.zst",
        "domain_a/shard_0001.zst",
        "domain_b/shard_0000.zst",
    ]
    st = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    try:
        assert st._shard_keys == expected_keys
        for _ in range(2):
            st.next_batch()
        state = st.state_dict()
        assert state["shard_names"] == expected_keys
        expected_rest = [st.next_batch() for _ in range(3)]
    finally:
        st.close()

    st2 = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    try:
        st2.load_state_dict(state)
        for i, batch in enumerate(expected_rest):
            assert _all_close_tuples(st2.next_batch(), batch), f"batch {i}"
    finally:
        st2.close()

    leg = ls.OfflineLogitShardDataset(root, **kw)
    try:
        leg.next_batch()
        lstate = leg.state_dict()
        assert lstate["shard_names"] == expected_keys
        expected_leg = [leg.next_batch() for _ in range(2)]
    finally:
        leg.close()
    leg2 = ls.OfflineLogitShardDataset(root, **kw)
    try:
        leg2.load_state_dict(lstate)
        for i, batch in enumerate(expected_leg):
            assert _all_close_tuples(leg2.next_batch(), batch), f"legacy batch {i}"
    finally:
        leg2.close()

    # flat layouts keep basename keys (backward compatibility with old checkpoints)
    (tmp_path / "flat").mkdir()
    flat = _make_shard_dir(tmp_path / "flat", num_shards=2, num_seqs=4)
    assert ls._shard_identity_keys(sorted(flat.glob("*.zst")), flat) == ["shard_0.zst", "shard_1.zst"]


def test_interleave_shards_validation(tmp_path: Path):
    """P2.5: --interleave-shards < 1 must raise instead of silently becoming K=4
    or legacy mode."""
    from types import SimpleNamespace

    with pytest.raises(SystemExit):
        train_kd.parse_args(["--interleave-shards", "0"])
    with pytest.raises(SystemExit):
        train_kd.parse_args(["--interleave-shards", "-3"])
    with pytest.raises(ValueError):
        train_kd._select_offline_shard_stream(
            SimpleNamespace(interleave_shards=0, interleave_shards_explicit=True), None, 4
        )
    with pytest.raises(ValueError):
        train_kd._select_offline_shard_stream(
            SimpleNamespace(interleave_shards=-2, interleave_shards_explicit=True), None, 4
        )


def test_interleave_shards_cap_clamped():
    """P2.6: K above the cap is clamped with a warning (parse + selection level)."""
    from types import SimpleNamespace

    with pytest.warns(UserWarning, match="clamping"):
        args = train_kd.parse_args(["--interleave-shards", "100000"])
    assert args.interleave_shards == ls.MAX_INTERLEAVE_SHARDS
    with pytest.warns(UserWarning, match="clamping"):
        k, cls, _ = train_kd._select_offline_shard_stream(
            SimpleNamespace(interleave_shards=10**6, interleave_shards_explicit=True), None, 8
        )
    assert k == ls.MAX_INTERLEAVE_SHARDS and cls is ls.InterleavedLogitShardStream


def test_explicit_k_overrides_saved_k_on_resume(tmp_path: Path):
    """P2.6: an explicit smaller K on resume is honored; surplus active slots are
    parked at the head of the unopened queue with their offsets (no drops/dups)."""
    d = _make_shard_dir(tmp_path, num_shards=4, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=4, **kw)
    consumed = []
    for _ in range(2):
        consumed.extend(_batch_keys(st.next_batch()))
    state = st.state_dict()
    st.close()
    assert state["interleave_shards"] == 4

    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, adopt_saved_interleave=False, **kw)
    try:
        with pytest.warns(UserWarning, match="overrides checkpoint"):
            st2.load_state_dict(state)
        assert st2.interleave_shards == 2  # explicit K honored, not the saved 4
        assert st2._pool_size == 2
        assert len([s for s in st2._slots if s is not None]) == 2
        assert len(st2._reopen_offsets) == 2  # surplus parked with their offsets
        remaining = {(dom, i) for dom in range(4) for i in range(8)} - set(consumed)
        got = []
        for _ in range(10):
            if st2.state_dict()["epoch"] != 0:
                break
            got.extend(_batch_keys(st2.next_batch()))
        got_epoch0 = got[: len(remaining)]
        assert len(got_epoch0) == len(remaining)
        assert set(got_epoch0) == remaining
        assert all(v == 1 for v in Counter(got_epoch0).values())
    finally:
        st2.close()


def test_saved_k_clamped_on_load(tmp_path: Path):
    """P2.6: a saved K outside [1, MAX_INTERLEAVE_SHARDS] is clamped cleanly."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    st.next_batch()
    state = st.state_dict()
    st.close()

    huge = dict(state)
    huge["interleave_shards"] = 10**6
    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        with pytest.warns(UserWarning):
            st2.load_state_dict(huge)
        assert st2.interleave_shards == ls.MAX_INTERLEAVE_SHARDS
    finally:
        st2.close()

    zero = dict(state)
    zero["interleave_shards"] = 0
    st3 = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    try:
        with pytest.warns(UserWarning):
            st3.load_state_dict(zero)
        assert st3.interleave_shards == 1
        st3.next_batch()  # still functional with pool_size 1
    finally:
        st3.close()


def test_next_batch_after_close_raises(tmp_path: Path):
    """P2.7: drawing after close() must raise RuntimeError, not silently reopen."""
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=8)
    st = ls.InterleavedLogitShardStream(
        d, batch_size=4, seq_len=SEQ_LEN, seed=42, interleave_shards=2, prefetch_batches=0
    )
    st.next_batch()
    st.close()
    with pytest.raises(RuntimeError, match="closed"):
        st.next_batch()
    with pytest.raises(RuntimeError, match="closed"):
        st.next_batch_with_state()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_del_releases_fds(tmp_path: Path):
    """P2.7: dropping a stream without close() still releases FDs via __del__."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    base = _count_fds()
    st = ls.InterleavedLogitShardStream(
        d, batch_size=4, seq_len=SEQ_LEN, seed=42, interleave_shards=3, prefetch_batches=0
    )
    st.next_batch()
    assert _count_fds() > base
    del st
    gc.collect()
    assert _count_fds() <= base + 1


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_partial_open_error_releases_fds(tmp_path: Path):
    """P2.7: a corrupt shard mid-pool-open must not leak already-opened FDs."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    (d / "shard_2.zst").write_bytes(b"not-a-zstd-frame")
    base = _count_fds()
    with pytest.raises(Exception):
        ls.InterleavedLogitShardStream(
            d,
            batch_size=4,
            seq_len=SEQ_LEN,
            seed=42,
            interleave_shards=3,
            prefetch_batches=0,
            shuffle_shards=False,
        )
    gc.collect()
    assert _count_fds() <= base + 1


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_partial_open_error_on_load_releases_fds(tmp_path: Path):
    """P2.7: a corrupt pooled shard during load_state_dict must not leak FDs."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=3, **kw)
    st.next_batch()
    state = st.state_dict()
    st.close()
    (d / "shard_1.zst").write_bytes(b"garbage")
    base = _count_fds()
    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=3, defer_open=True, **kw)
    try:
        with pytest.raises(Exception):
            st2.load_state_dict(state)
    finally:
        st2.close()
    gc.collect()
    assert _count_fds() <= base + 1


def test_defer_open_lazy_start_and_exact_resume(tmp_path: Path):
    """P2.8: defer_open constructs without opening shards; the first draw fills the
    pool lazily (identical to a normal stream) and load_state_dict stays bit-exact."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    ref = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    expected_first = ref.next_batch()
    ref.next_batch()
    state = ref.state_dict()
    expected_rest = [ref.next_batch() for _ in range(3)]
    ref.close()

    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, defer_open=True, **kw)
    try:
        assert all(s is None for s in st._slots) and st._next_open == 0
        assert _all_close_tuples(st.next_batch(), expected_first)  # lazy fill, epoch 0
        assert st.state_dict()["epoch"] == 0
    finally:
        st.close()

    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, defer_open=True, **kw)
    try:
        st2.load_state_dict(state)
        for i, batch in enumerate(expected_rest):
            assert _all_close_tuples(st2.next_batch(), batch), f"batch {i}"
    finally:
        st2.close()


def test_defer_open_no_eager_fds_and_lazy_prefetch(tmp_path: Path):
    """P2.8: defer_open opens no shard FDs at construction and starts the prefetch
    thread lazily on the first draw."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    base = _count_fds() if Path("/proc/self/fd").is_dir() else None
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=4,
        seq_len=SEQ_LEN,
        seed=42,
        interleave_shards=2,
        prefetch_batches=2,
        shuffle_shards=False,
        defer_open=True,
    )
    try:
        assert st._thread is None  # no prefetch thread before the first draw
        assert all(s is None for s in st._slots)
        if base is not None:
            assert _count_fds() <= base + 1  # no shard FDs opened eagerly
        batch = st.next_batch()
        assert st._thread is not None  # prefetch started lazily
        assert batch[0].shape == (4, SEQ_LEN)
    finally:
        st.close()


def test_single_header_read_on_open(tmp_path: Path, monkeypatch):
    """P2.8: opening a shard reads its header once (no extra probe stream)."""
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=8)
    calls = {"n": 0}
    orig = ls._ZstdRegionStream

    class CountingStream(orig):
        def __init__(self, *a, **k):
            calls["n"] += 1
            super().__init__(*a, **k)

    monkeypatch.setattr(ls, "_ZstdRegionStream", CountingStream)
    st = ls.InterleavedLogitShardStream(
        d,
        batch_size=4,
        seq_len=SEQ_LEN,
        seed=42,
        interleave_shards=2,
        prefetch_batches=0,
        shuffle_shards=False,
    )
    try:
        # 2 shards x 3 regions (tokens/ids/logprobs); a header probe would add 2 more
        assert calls["n"] == 6
    finally:
        st.close()


def test_train_kd_e2e_explicit_k_reflected_in_ckpt_meta(tmp_path: Path):
    """P2.6: explicit --interleave-shards K2 on resume is honored end to end and
    reflected in the checkpoint's shard_interleave metadata and data_state."""
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=16)
    ckpt_path = _tiny_student_ckpt(tmp_path / "student.pt")
    out_dir = tmp_path / "kd_out"
    common = [
        "--student-ckpt", str(ckpt_path),
        "--teacher-logits-dir", str(d),
        "--out-dir", str(out_dir),
        "--seq-len", str(SEQ_LEN),
        "--batch-size", "2",
        "--grad-accum", "1",
        "--top-k", str(TOP_K),
        "--dtype", "fp32",
        "--device", "cpu",
        "--no-compile",
        "--eval-every", "0",
        "--save-every", "2",
        "--log-every", "1",
        "--val-batches", "0",
        "--seed", "42",
    ]
    args1 = train_kd.parse_args(common + ["--max-steps", "2"])
    res1 = train_kd.train_kd(args1)
    assert res1["steps"] == 2
    ckpt1 = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ckpt1["data_state"]["interleave_shards"] == 4

    args2 = train_kd.parse_args(
        common + ["--max-steps", "3", "--resume", "auto", "--interleave-shards", "2"]
    )
    res2 = train_kd.train_kd(args2)
    assert res2["steps"] == 3
    ckpt2 = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
    assert ckpt2["shard_interleave"] == 2  # explicit K reflected in extra meta
    assert ckpt2["data_state"]["interleave_shards"] == 2  # and in the stream state


# ---------------------------------------------------------------------------
# gate-eval-s3 round 2 (P1-1 key stability + sidx fallback, P2-1/2/3)
# ---------------------------------------------------------------------------


def test_subdir_key_stability_when_colliding_domain_deleted(tmp_path: Path):
    """P1-1a: deleting a colliding domain must not flip the key scheme or lose
    offsets: remaining domain keys stay root-relative and slot offsets survive."""
    root = tmp_path / "shards"
    (root / "domain_a").mkdir(parents=True)
    (root / "domain_b").mkdir(parents=True)
    _write_domain_shard(root / "domain_a" / "shard_0000.zst", domain=0, num_seqs=8, seed=0)
    _write_domain_shard(root / "domain_b" / "shard_0000.zst", domain=1, num_seqs=8, seed=1)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    consumed = []
    for _ in range(2):
        consumed.extend(_batch_keys(st.next_batch()))
    state = st.state_dict()
    st.close()
    saved_offsets = [e["seq_offset"] for e in state["pool"] if e]
    assert len(saved_offsets) == 2

    for p in (root / "domain_b").glob("*.zst"):
        p.unlink()
    (root / "domain_b").rmdir()

    st2 = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    try:
        # key scheme stays root-relative even though basenames are unique again
        assert st2._shard_keys == ["domain_a/shard_0000.zst"]
        st2.load_state_dict(state)
        assert st2.state_dict()["epoch"] == 0
        active = [s for s in st2._slots if s is not None]
        assert len(active) == 1
        assert active[0].seq_offset == saved_offsets[0]  # offset preserved, not reset
        remaining = {(0, i) for i in range(8)} - set(consumed)
        got = []
        for _ in range(4):
            if st2.state_dict()["epoch"] != 0:
                break
            got.extend(_batch_keys(st2.next_batch()))
        got_epoch0 = got[: len(remaining)]
        assert set(got_epoch0) == remaining
        assert all(v == 1 for v in Counter(got_epoch0).values())
        assert not (set(got_epoch0) & set(consumed))
    finally:
        st2.close()


def test_subdir_key_stability_when_colliding_domain_added_at_index0(tmp_path: Path):
    """P1-1b: adding a colliding-basename domain that sorts to index 0 must not
    shift shard identity: saved names still resolve, offsets survive, the new
    domain is appended as unseen, and no shard is ever opened twice."""
    root = tmp_path / "shards"
    (root / "domain_b").mkdir(parents=True)
    (root / "domain_c").mkdir(parents=True)
    _write_domain_shard(root / "domain_b" / "shard_0001.zst", domain=1, num_seqs=8, seed=1)
    _write_domain_shard(root / "domain_c" / "shard_0002.zst", domain=3, num_seqs=8, seed=3)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    consumed = []
    for _ in range(2):
        consumed.extend(_batch_keys(st.next_batch()))
    state = st.state_dict()
    st.close()
    saved_names = [e["name"] for e in state["pool"] if e]
    saved_offsets = [e["seq_offset"] for e in state["pool"] if e]
    assert saved_names == ["domain_b/shard_0001.zst", "domain_c/shard_0002.zst"]

    # new domain with a colliding basename that sorts to index 0
    (root / "domain_a").mkdir()
    _write_domain_shard(root / "domain_a" / "shard_0001.zst", domain=0, num_seqs=8, seed=0)

    st2 = ls.InterleavedLogitShardStream(root, interleave_shards=2, **kw)
    try:
        assert st2._shard_keys == [
            "domain_a/shard_0001.zst",
            "domain_b/shard_0001.zst",
            "domain_c/shard_0002.zst",
        ]
        st2.load_state_dict(state)
        assert st2.state_dict()["epoch"] == 0
        active = [s for s in st2._slots if s is not None]
        assert len(active) == 2
        # identity follows the saved names, not the shifted indices
        assert [st2._shard_keys[s.shard_idx] for s in active] == saved_names
        assert [s.seq_offset for s in active] == saved_offsets
        # the new index-0 domain was appended as unseen, not opened into a slot
        assert all(st2._shard_keys[s.shard_idx] != "domain_a/shard_0001.zst" for s in active)
        remaining = {(dom, i) for dom in (0, 1, 3) for i in range(8)} - set(consumed)
        got = []
        for _ in range(8):
            if st2.state_dict()["epoch"] != 0:
                break
            got.extend(_batch_keys(st2.next_batch()))
        got_epoch0 = got[: len(remaining)]
        assert len(got_epoch0) == len(remaining)
        assert set(got_epoch0) == remaining
        assert all(v == 1 for v in Counter(got_epoch0).values())  # no shard opened twice
    finally:
        st2.close()


def test_explicit_k1_on_interleaved_checkpoint_routes_to_legacy(tmp_path: Path):
    """P2-1: explicit --interleave-shards 1 on an interleaved checkpoint routes to
    OfflineLogitShardDataset, whose load_state_dict raises the contract ValueError."""
    from types import SimpleNamespace

    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    st.next_batch()
    state = st.state_dict()
    st.close()

    args = SimpleNamespace(interleave_shards=1, interleave_shards_explicit=True)
    k, cls, _ = train_kd._select_offline_shard_stream(args, {"data_state": state}, num_shards=2)
    assert k == 1 and cls is ls.OfflineLogitShardDataset
    leg = ls.OfflineLogitShardDataset(d, **kw)
    try:
        with pytest.raises(ValueError, match="interleaved"):
            leg.load_state_dict(state)
    finally:
        leg.close()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_refill_open_failure_closes_survivor_slots(tmp_path: Path):
    """P2-2: a refill open failure during load closes already-opened survivor slots."""
    d = _make_shard_dir(tmp_path, num_shards=3, num_seqs=8)
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, **kw)
    st.next_batch()
    state = st.state_dict()
    st.close()
    assert state["next_open"] == 2  # shard_2 still unopened at save time
    (d / "shard_1.zst").unlink()  # one active shard deleted
    (d / "shard_2.zst").write_bytes(b"corrupt")  # the refill target is corrupt
    base = _count_fds()
    st2 = ls.InterleavedLogitShardStream(d, interleave_shards=2, defer_open=True, **kw)
    try:
        with pytest.raises(Exception):
            st2.load_state_dict(state)
        assert all(s is None for s in st2._slots)  # survivor slot closed by the guard
    finally:
        st2.close()
    gc.collect()
    assert _count_fds() <= base + 1


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires /proc (linux)")
def test_fresh_start_refill_failure_closes_slots(tmp_path: Path):
    """P2-2: a refill open failure inside _fresh_start_unlocked closes opened slots."""
    d = _make_shard_dir(tmp_path, num_shards=1, num_seqs=8)  # shard_0.zst stays valid
    (d / "zz_corrupt.zst").write_bytes(b"corrupt")  # sorts last
    kw = dict(batch_size=4, seq_len=SEQ_LEN, seed=42, prefetch_batches=0, shuffle_shards=False)
    base = _count_fds()
    st = ls.InterleavedLogitShardStream(d, interleave_shards=2, defer_open=True, **kw)
    try:
        bad_state = {
            "shard_stream": "interleaved",
            "version": 1,
            "epoch": 0,
            "order": [0, 1, 2],  # wrong length vs 2 current shards -> fresh start
            "next_open": 0,
            "interleave_shards": 2,
            "pool": [None, None],
            "rng_state": None,
        }
        with pytest.raises(Exception):
            st.load_state_dict(bad_state)
        assert all(s is None for s in st._slots)
    finally:
        st.close()
    gc.collect()
    assert _count_fds() <= base + 1


def test_train_kd_e2e_resume_with_non_dict_data_state(tmp_path: Path):
    """P2-3: a resume payload whose data_state is not a dict is ignored cleanly at
    both the construction and load call sites (no crash, stream starts fresh)."""
    d = _make_shard_dir(tmp_path, num_shards=2, num_seqs=16)
    ckpt_path = _tiny_student_ckpt(tmp_path / "student.pt")
    out_dir = tmp_path / "kd_out"
    common = [
        "--student-ckpt", str(ckpt_path),
        "--teacher-logits-dir", str(d),
        "--out-dir", str(out_dir),
        "--seq-len", str(SEQ_LEN),
        "--batch-size", "2",
        "--grad-accum", "1",
        "--top-k", str(TOP_K),
        "--dtype", "fp32",
        "--device", "cpu",
        "--no-compile",
        "--eval-every", "0",
        "--save-every", "2",
        "--log-every", "1",
        "--val-batches", "0",
        "--seed", "42",
    ]
    args1 = train_kd.parse_args(common + ["--max-steps", "2"])
    res1 = train_kd.train_kd(args1)
    assert res1["steps"] == 2
    ckpt = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    ckpt["data_state"] = "corrupt-not-a-dict"
    bad_ckpt = tmp_path / "ckpt_bad.pt"
    torch.save(ckpt, bad_ckpt)

    args2 = train_kd.parse_args(common + ["--max-steps", "3", "--resume", str(bad_ckpt)])
    res2 = train_kd.train_kd(args2)
    assert res2["steps"] == 3
    assert len(res2["loss_history"]) == 1
    assert all(np.isfinite(v) for v in res2["loss_history"])
