"""Tests for K-way multi-shard interleaved logit shard streaming (Stage 2 KD).

Covers `InterleavedLogitShardStream` (logit_shards.py) and the `--interleave-shards`
wiring in train_kd.py: domain mixing, exact epoch coverage, bit-exact checkpoint
resume, legacy single-shard data_state compatibility, K edge cases, FD/memory
hygiene, and an end-to-end train_kd multi-shard resume.
"""

from __future__ import annotations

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
