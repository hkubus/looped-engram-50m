"""Branch 2 regression tests: KD + teacher extraction + logit shards (P0/P1/P2/P3)."""

from __future__ import annotations

import ast
import contextlib
import os
import select
import shutil
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace

import extract_teacher_logits as etl
import logit_shards as ls
import losses
import triton_kd


ROOT = Path(__file__).resolve().parents[1]


def _read_src(fname: str) -> str:
    return (ROOT / fname).read_text(encoding="utf-8")


def _fn_src(src: str, name: str) -> str:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"function {name} not found")


def _jit_functions(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Attribute)
                    and dec.attr == "jit"
                    or isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "jit"
                ):
                    yield node
                    break


# ===========================================================================
# P0-3: tl_raw NameError in fused stats kernel KL_MODE==4
# ===========================================================================


def test_p0_3_no_tl_raw_and_topk_forward_stats_parity():
    src = _read_src("triton_kd.py")
    tree = ast.parse(src)
    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "tl_raw"]
    assert bad == [], f"triton_kd.py still references undefined tl_raw at lines {bad}"
    kernel_src = _fn_src(src, "_fused_topk_kd_stats_kernel")
    assert "tl_f * inv_t" in kernel_src

    torch.manual_seed(7)
    E, N, K = 2, 6, 4
    s = torch.randn(E, N, K)
    lse2 = torch.randn(E, N) + 4.0
    tl = torch.randn(N, K)
    kl_m, a_m, b_m = triton_kd._compute_topk_kd_stats_multi(
        s, lse2, tl, temperature=1.0, tail_bucket=True, kl_mode="topk_forward"
    )
    for e in range(E):
        kl_e, a_e, b_e = triton_kd.compute_topk_kd_stats(
            s[e], lse2[e], tl, temperature=1.0, tail_bucket=True, kl_mode="topk_forward"
        )
        torch.testing.assert_close(kl_m[e], kl_e)
        torch.testing.assert_close(a_m[e], a_e)
        torch.testing.assert_close(b_m[e], b_e)


# ===========================================================================
# P0-8: block-index comp_off authentication / fallback
# ===========================================================================


def _write_sample_shard(path: Path, *, S=16, T=8, K=4, V=64, with_logz=True, index_block_bytes=32 * 1024):
    rng = np.random.default_rng(100 + int(with_logz))
    tokens = rng.integers(0, V, size=(S, T + 1), dtype=np.int32)
    ids = rng.integers(0, V, size=(S, T, K), dtype=np.int32)
    lp = rng.uniform(-5.0, -0.1, size=(S, T, K)).astype(np.float16)
    logz = rng.uniform(-1.0, 1.0, size=(S, T)).astype(np.float16) if with_logz else None
    ls.write_logit_shard(
        path,
        teacher="t",
        vocab_size=V,
        stride=1,
        tokens=tokens,
        topk_ids=ids,
        topk_logprobs=lp,
        topk_logz=logz,
        index_block_bytes=index_block_bytes,
    )
    return ls.read_logit_shard(path, validate_values=True)


def _corrupt_index_entry_field(path: Path, entry_idx: int, field_offset: int, delta: int) -> None:
    raw = bytearray(path.read_bytes())
    file_size = len(raw)
    payload_len, magic = ls.BLOCK_INDEX_FOOTER_STRUCT.unpack(
        bytes(raw[-ls.BLOCK_INDEX_FOOTER_STRUCT.size :])
    )
    assert magic == ls.BLOCK_INDEX_FOOTER_MAGIC_V2
    frame_start = file_size - (8 + int(payload_len))
    off = (
        frame_start
        + 8
        + ls.BLOCK_INDEX_HEADER_STRUCT.size
        + entry_idx * ls.BLOCK_INDEX_ENTRY_STRUCT.size
        + field_offset
    )
    old = struct.unpack_from("<Q", raw, off)[0]
    struct.pack_into("<Q", raw, off, max(0, int(old) + int(delta)))
    path.write_bytes(bytes(raw))


def test_p0_8_corrupted_block_index_rejected_and_safe_fallback(tmp_path: Path):
    p = tmp_path / "indexed.logits.zst"
    whole = _write_sample_shard(p)
    entries = ls._read_block_index(p)
    assert entries is not None and len(entries) > 1

    # Corrupt comp_off of a non-header entry so it points at another frame/region.
    _corrupt_index_entry_field(p, 1, 8, 1)
    assert ls._read_block_index(p) is None
    r = ls._ShardChunkReader(p, validate_values=True, want_logz=True)
    try:
        assert r.indexed is False
        assert r.skipped_bytes > 0, "invalid index must fall back to legacy linear scan"
        out = r.read_seqs(0, int(whole.header.num_seqs), copy=True)
        np.testing.assert_array_equal(out["input_ids"], whole.input_ids)
        np.testing.assert_array_equal(out["target_ids"], whole.target_ids)
        np.testing.assert_array_equal(out["topk_ids"], whole.topk_ids)
        np.testing.assert_array_equal(out["topk_logprobs"], whole.topk_logprobs)
        np.testing.assert_array_equal(out["topk_logz"], whole.topk_logz)
    finally:
        r.close()

    # Corrupt raw_off too: digest validation rejects and falls back.
    p2 = tmp_path / "indexed2.logits.zst"
    whole2 = _write_sample_shard(p2)
    _corrupt_index_entry_field(p2, 1, 0, 16)
    assert ls._read_block_index(p2) is None
    r2 = ls._ShardChunkReader(p2, validate_values=True, want_logz=True)
    try:
        assert r2.indexed is False
        out2 = r2.read_seqs(0, int(whole2.header.num_seqs), copy=True)
        np.testing.assert_array_equal(out2["topk_ids"], whole2.topk_ids)
    finally:
        r2.close()


def test_p0_8_legacy_v1_index_falls_back_safely(tmp_path: Path):
    p = tmp_path / "legacy_index.logits.zst"
    whole = _write_sample_shard(p, index_block_bytes=0)
    # Append an unauthenticated v1-style skippable index frame with garbage offsets.
    header = ls.BLOCK_INDEX_HEADER_STRUCT.pack(ls.BLOCK_INDEX_MAGIC, 1, 1, 1, 0)
    body = ls.BLOCK_INDEX_ENTRY_STRUCT.pack(0, 0, 1)
    payload_len = len(header) + len(body) + ls.BLOCK_INDEX_FOOTER_STRUCT.size
    footer = ls.BLOCK_INDEX_FOOTER_STRUCT.pack(payload_len, ls.BLOCK_INDEX_FOOTER_MAGIC)
    frame = struct.pack("<II", ls.ZSTD_SKIPPABLE_MAGIC, payload_len) + header + body + footer
    with p.open("ab") as f:
        f.write(frame)
    assert ls._read_block_index(p) is None
    r = ls._ShardChunkReader(p, validate_values=True, want_logz=True)
    try:
        assert r.indexed is False
        out = r.read_seqs(0, int(whole.header.num_seqs), copy=True)
        np.testing.assert_array_equal(out["topk_ids"], whole.topk_ids)
    finally:
        r.close()


# ===========================================================================
# P0-9 / P0-10: async D2H record_stream + GPU retention + exclusive host slots
# ===========================================================================


def test_p0_9_d2h_record_stream_and_gpu_source_retention(monkeypatch):
    recorded: list[tuple[int, object]] = []
    synced: list[object] = []

    class _FakeStream:
        def wait_event(self, ev):
            pass

    class _FakeEvent:
        def record(self, stream=None):
            pass

        def synchronize(self):
            synced.append(self)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        def record_stream(self, stream):
            recorded.append((id(self), stream))

    fake_stream = _FakeStream()
    buf = etl._PinnedDoubleBuffer(2)
    monkeypatch.setattr(buf, "_get_copy_stream", lambda device: fake_stream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: fake_stream)

    @contextlib.contextmanager
    def _fake_cuda_stream(s):
        yield

    monkeypatch.setattr(torch.cuda, "stream", _fake_cuda_stream)

    ids = torch.full((1, 2, 2), 10, dtype=torch.int32).as_subclass(_FakeCudaTensor)
    lp = torch.full((1, 2, 2), -1.0, dtype=torch.float16).as_subclass(_FakeCudaTensor)
    mask = torch.ones((1,), dtype=torch.bool).as_subclass(_FakeCudaTensor)
    lz = torch.full((1, 2), 0.0, dtype=torch.float16).as_subclass(_FakeCudaTensor)
    pending = buf.enqueue_d2h(
        0, out_ids_gpu=ids, out_lp_gpu=lp, captured_mask_gpu=mask, out_logz_gpu=lz
    )
    assert len(recorded) == 4
    assert all(stream is fake_stream for _, stream in recorded)
    assert len(pending.gpu_sources) == 4
    res = pending.wait()
    assert len(synced) == 1
    assert pending.gpu_sources == ()
    assert int(res[0].ravel()[0]) == 10

    src = _fn_src(_read_src("extract_teacher_logits.py"), "enqueue_d2h")
    assert "record_stream(copy_stream)" in src
    assert "gpu_sources" in src


def test_p0_10_three_outstanding_async_batches_no_host_alias():
    buf = etl._PinnedDoubleBuffer(2)
    pendings = []
    for v in (10, 20, 30, 40, 50):
        ids = torch.full((1, 2, 2), v, dtype=torch.int32)
        lp = torch.full((1, 2, 2), -float(v), dtype=torch.float16)
        mask = torch.ones((1,), dtype=torch.bool)
        pendings.append(
            buf.enqueue_d2h(
                buf.next_slot_idx(), out_ids_gpu=ids, out_lp_gpu=lp, captured_mask_gpu=mask
            )
        )
    # All 5 pending batches own distinct host slots.
    slots = [p.slot for p in pendings]
    assert len({id(s) for s in slots}) == 5
    assert len(buf._host_slots) >= 5
    # Waiting in arbitrary (reverse) order still yields each batch's own values.
    for p, expected in zip(reversed(pendings), reversed((10, 20, 30, 40, 50))):
        ids_np, lp_np, logz_np, mask_np = p.wait()
        assert int(ids_np.ravel()[0]) == expected
        assert float(lp_np.ravel()[0]) == -float(expected)
        assert logz_np is None and bool(mask_np.all())

    # Freed slots can be reused; generation token protects the new owner.
    a_ids = torch.full((1, 2, 2), 7, dtype=torch.int32)
    b_ids = torch.full((1, 2, 2), 8, dtype=torch.int32)
    mask = torch.ones((1,), dtype=torch.bool)
    pa = buf.enqueue_d2h(0, out_ids_gpu=a_ids, out_lp_gpu=a_ids.half(), captured_mask_gpu=mask)
    assert int(pa.wait()[0].ravel()[0]) == 7
    pb = buf.enqueue_d2h(0, out_ids_gpu=b_ids, out_lp_gpu=b_ids.half(), captured_mask_gpu=mask)
    # Stale wait on the old batch must not release the new owner's slot.
    pa.wait()
    assert pb.slot.busy is True
    assert int(pb.wait()[0].ravel()[0]) == 8


def test_p0_10_hf_extractor_three_outstanding_async_batches():
    torch.manual_seed(19)
    V, D, B, T, K = 48, 8, 2, 6, 4

    class _TinyHF(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.lm_head = nn.Linear(D, V, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))

    ext = etl.HFChunkedExtractor(_TinyHF(), teacher_dtype="fp32", device="cpu", lm_head_chunk_size=8)
    try:
        rng = np.random.default_rng(19)
        batches = [rng.integers(0, V, size=(B, T), dtype=np.int32) for _ in range(3)]
        sync = [ext.extract_batch(b, top_k=K, return_logz=True, logz_temperature=2.0) for b in batches]
        waits = [
            ext.extract_batch_async(b, top_k=K, return_logz=True, logz_temperature=2.0)
            for b in batches
        ]
        async_res = [w() for w in waits]
        for a, s in zip(async_res, sync):
            for x, y in zip(a, s):
                np.testing.assert_array_equal(x, y)
    finally:
        ext.close()


# ===========================================================================
# P1-14: teacher_logZ / teacher_topk_logits gradients
# ===========================================================================


def _teacher_grad_ref(x, w, idx, tl, tz, *, temperature=1.0, kl_mode="forward"):
    z = x @ w.t()
    inv_t = 1.0 / temperature
    lse_s = torch.logsumexp(z * inv_t, dim=-1) if temperature != 1.0 else torch.logsumexp(z, dim=-1)
    s_topk = z.gather(-1, idx)
    kl_tok, _a, _b = triton_kd.compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse_s,
        topk_logits=tl,
        temperature=temperature,
        tail_bucket=True,
        teacher_logZ=tz,
        kl_mode=kl_mode,
        skew_alpha=0.5,
    )
    return kl_tok.mean()


def test_p1_14_teacher_logz_and_topk_grads_single_and_multi():
    torch.manual_seed(21)
    N, V, D, K = 5, 20, 6, 4
    T = 2.0
    x0 = torch.randn(N, D)
    w0 = torch.randn(V, D)
    idx = torch.stack([torch.randperm(V)[:K] for _ in range(N)])
    tl0 = torch.randn(N, K)
    tz0 = torch.logsumexp(torch.randn(N, V) / T, dim=-1)

    # Manual differentiable reference for alpha=1.0 forward KL with teacher_logZ.
    xr = x0.clone().requires_grad_(True)
    wr = w0.clone().requires_grad_(True)
    tlr = tl0.clone().requires_grad_(True)
    tzr = tz0.clone().requires_grad_(True)
    ref_loss = _teacher_grad_ref(xr, wr, idx, tlr, tzr, temperature=T)
    ref_grads = torch.autograd.grad(ref_loss, (xr, wr, tlr, tzr))

    # Single chunked KD: detached topk logits + requires_grad teacher_logZ.
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    tz = tz0.clone().requires_grad_(True)
    tot, kl, ce = losses.chunked_topk_kd_loss(
        x, w, idx, tl0, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tz, kl_mode="forward", backend="chunked", chunk_size=2,
    )
    tot.backward()
    assert tz.grad is not None and float(tz.grad.abs().sum()) > 0.0
    torch.testing.assert_close(tot, ref_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.grad, ref_grads[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w.grad, ref_grads[1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(tz.grad, ref_grads[3], rtol=1e-4, atol=1e-5)

    # Both teacher_topk_logits and teacher_logZ require grad.
    x2 = x0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(True)
    tl2 = tl0.clone().requires_grad_(True)
    tz2 = tz0.clone().requires_grad_(True)
    tot2, _, _ = losses.chunked_topk_kd_loss(
        x2, w2, idx, tl2, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tz2, kl_mode="forward", backend="chunked", chunk_size=2,
    )
    tot2.backward()
    assert tl2.grad is not None and float(tl2.grad.abs().sum()) > 0.0
    assert tz2.grad is not None and float(tz2.grad.abs().sum()) > 0.0
    torch.testing.assert_close(tl2.grad, ref_grads[2], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(tz2.grad, ref_grads[3], rtol=1e-4, atol=1e-5)

    # triton_topk_kd_loss routes to differentiable fallback on CPU.
    x3 = x0.clone().requires_grad_(True)
    w3 = w0.clone().requires_grad_(True)
    tz3 = tz0.clone().requires_grad_(True)
    tot3, _, _ = triton_kd.triton_topk_kd_loss(
        x3, w3, idx, tl0, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tz3, kl_mode="forward",
    )
    tot3.backward()
    assert tz3.grad is not None
    torch.testing.assert_close(tz3.grad, ref_grads[3], rtol=1e-4, atol=1e-5)

    # Multi-exit chunked + triton wrappers propagate teacher grads per exit.
    # Multi KD uses a shared 1-D teacher_logZ [N] across exits.
    E = 2
    xe0 = torch.randn(E, N, D)
    xe = xe0.clone().requires_grad_(True)
    we = w0.clone().requires_grad_(True)
    tze = tz0.clone().requires_grad_(True)
    tots, kls, ces = losses.chunked_topk_kd_loss_multi(
        xe, we, idx, tl0, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tze, kl_mode="forward", backend="chunked", chunk_size=2,
    )
    tots.sum().backward()
    assert tze.grad is not None and float(tze.grad.abs().sum()) > 0.0
    expected_tz_grad = torch.zeros_like(tz0)
    for e in range(E):
        xr_e = xe0[e].clone().requires_grad_(True)
        wr_e = w0.clone().requires_grad_(True)
        tzr_e = tz0.clone().requires_grad_(True)
        ref_e = _teacher_grad_ref(xr_e, wr_e, idx, tl0, tzr_e, temperature=T)
        ref_g_e = torch.autograd.grad(ref_e, (xr_e, wr_e, tzr_e))
        torch.testing.assert_close(tots[e], ref_e, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(xe.grad[e], ref_g_e[0], rtol=1e-4, atol=1e-5)
        expected_tz_grad = expected_tz_grad + ref_g_e[2]
    torch.testing.assert_close(tze.grad, expected_tz_grad, rtol=1e-4, atol=1e-5)

    xe2 = xe0.clone().requires_grad_(True)
    we2 = w0.clone().requires_grad_(True)
    tze2 = tz0.clone().requires_grad_(True)
    tots2, _, _ = triton_kd.triton_topk_kd_loss_multi(
        xe2, we2, idx, tl0, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tze2, kl_mode="forward",
    )
    tots2.sum().backward()
    assert tze2.grad is not None and float(tze2.grad.abs().sum()) > 0.0
    torch.testing.assert_close(tze2.grad, tze.grad, rtol=1e-4, atol=1e-5)

    # Per-exit 2-D teacher_logZ [E, N] is also differentiable in multi KD.
    tz2d_vals = torch.randn(E, N)
    tze2d = tz2d_vals.clone().requires_grad_(True)
    xe3 = xe0.clone().requires_grad_(True)
    we3 = w0.clone().requires_grad_(True)
    tots3, _, _ = losses.chunked_topk_kd_loss_multi(
        xe3, we3, idx, tl0, temperature=T, alpha=1.0, tail_bucket=True,
        teacher_logZ=tze2d, kl_mode="forward", backend="chunked", chunk_size=2,
    )
    tots3.sum().backward()
    assert tze2d.grad is not None
    for e in range(E):
        tz_e = tz2d_vals[e].clone().requires_grad_(True)
        xr_e = xe0[e].clone().requires_grad_(True)
        wr_e = w0.clone().requires_grad_(True)
        ref_e = _teacher_grad_ref(xr_e, wr_e, idx, tl0, tz_e, temperature=T)
        g_tz = torch.autograd.grad(ref_e, tz_e)[0]
        torch.testing.assert_close(tots3[e], ref_e, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(tze2d.grad[e], g_tz, rtol=1e-4, atol=1e-5)

    # Direct custom Function rejects requires_grad teacher inputs loudly.
    with pytest.raises(ValueError, match="requires_grad teacher"):
        losses._ChunkedTopKKDFunction.apply(
            x0, w0, idx, tl0.clone().requires_grad_(True), None, None, tz0,
            T, 1.0, 2, -100, True, "forward", 0.5, None, 0.0,
        )


def test_p1_14_quad_teacher_logz_grad_routes_to_autograd():
    torch.manual_seed(22)
    N, V, D, K = 4, 16, 5, 3
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    c = torch.tensor(0.1)
    idx = torch.arange(K).expand(N, K).clone()
    tl = torch.randn(N, K)
    tz = torch.logsumexp(torch.randn(N, V), dim=-1).requires_grad_(True)
    tot, _, _ = losses.chunked_topk_kd_loss(
        x, w, idx, tl, temperature=1.0, alpha=1.0, tail_bucket=True,
        teacher_logZ=tz, kl_mode="forward", backend="chunked",
        quad_emb=q, c_det=c, uniform_tail_bwd=True,
    )
    tot.backward()
    assert tz.grad is not None and float(tz.grad.abs().sum()) > 0.0
    assert q.grad is not None and float(q.grad.abs().sum()) > 0.0


# ===========================================================================
# P1-15: PID/fork-safe _ShardChunkReader and InterleavedLogitShardStream
# ===========================================================================


def _wait_child(pid: int, timeout: float = 20.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        got, status = os.waitpid(pid, os.WNOHANG)
        if got == pid:
            return status
        time.sleep(0.02)
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    os.waitpid(pid, 0)
    raise AssertionError("forked child hung")


def _read_pipe_with_timeout(fd: int, timeout: float = 20.0) -> bytes:
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:
        raise AssertionError("timed out waiting for forked child")
    return os.read(fd, 4096)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_p1_15_fork_safe_shard_reader(tmp_path: Path):
    p = tmp_path / "fork.logits.zst"
    whole = _write_sample_shard(p, S=16, T=8, K=4, V=64, with_logz=True)
    reader = ls._ShardChunkReader(p, validate_values=True, want_logz=True)
    try:
        parent_first = reader.read_seqs(0, 4, copy=True)
        np.testing.assert_array_equal(parent_first["topk_ids"], whole.topk_ids[:4])
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                child_out = reader.read_seqs(4, 12, copy=True)
                ok = (
                    np.array_equal(child_out["topk_ids"], whole.topk_ids[4:12])
                    and np.array_equal(child_out["topk_logprobs"], whole.topk_logprobs[4:12])
                    and np.array_equal(child_out["topk_logz"], whole.topk_logz[4:12])
                )
                os.write(w_fd, b"1" if ok else b"0")
                reader.close()
            except BaseException as exc:  # pragma: no cover - reported to parent
                try:
                    os.write(w_fd, ("E:" + repr(exc)).encode("utf-8", "replace")[:200])
                except OSError:
                    pass
            os._exit(0)
        os.close(w_fd)
        msg = _read_pipe_with_timeout(r_fd)
        os.close(r_fd)
        status = _wait_child(pid)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        assert msg == b"1", f"child reader failed: {msg!r}"
        # Parent continues reading from its own fork-point position (pos=4) after the child exits.
        parent_rest = reader.read_seqs(4, 16, copy=True)
        np.testing.assert_array_equal(parent_rest["topk_ids"], whole.topk_ids[4:16])
    finally:
        reader.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_p1_15_fork_safe_interleaved_stream(tmp_path: Path):
    d = tmp_path / "shards"
    d.mkdir()
    for i in range(2):
        _write_sample_shard(d / f"s{i}.logits.zst", S=12, T=8, K=4, V=64, with_logz=False)
    stream = ls.InterleavedLogitShardStream(
        d, batch_size=2, seq_len=8, seed=5, shuffle_shards=False,
        interleave_shards=2, prefetch_batches=2,
    )
    try:
        first = stream.next_batch()
        assert len(first) == 5
        child_out = tmp_path / "child_batch.npz"
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                b = stream.next_batch()
                np.savez(
                    child_out,
                    x=b[0].numpy(),
                    y=b[1].numpy(),
                    ids=b[2].numpy(),
                    lp=b[3].numpy(),
                    mask=b[4].numpy(),
                )
                os.write(w_fd, b"1")
                stream.close()
            except BaseException as exc:  # pragma: no cover
                try:
                    os.write(w_fd, ("E:" + repr(exc)).encode("utf-8", "replace")[:200])
                except OSError:
                    pass
            os._exit(0)
        os.close(w_fd)
        msg = _read_pipe_with_timeout(r_fd)
        os.close(r_fd)
        status = _wait_child(pid)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        assert msg == b"1", f"child stream failed: {msg!r}"
        parent_next = stream.next_batch()
        child = np.load(child_out)
        np.testing.assert_array_equal(parent_next[0].numpy(), child["x"])
        np.testing.assert_array_equal(parent_next[1].numpy(), child["y"])
        np.testing.assert_array_equal(parent_next[2].numpy(), child["ids"])
        np.testing.assert_array_equal(parent_next[3].numpy(), child["lp"])
        np.testing.assert_array_equal(parent_next[4].numpy(), child["mask"])
    finally:
        stream.close()


# ===========================================================================
# P1-16: _match_candidates_gpu eligible ranking
# ===========================================================================


def test_p1_16_match_candidates_duplicate_masked_earlier():
    T = 8
    s0 = torch.arange(T, dtype=torch.int32)
    s1 = torch.arange(1, T + 1, dtype=torch.int32)
    batch_ids = s0.unsqueeze(0)  # 1 available slot for s0
    cand_ids = torch.stack([s0, s0], dim=0)
    valid_starts = torch.tensor([0, T], dtype=torch.long)
    captured = torch.zeros(1, dtype=torch.bool)
    b_sigs = etl._gpu_seq_signatures(batch_ids)
    c_sigs = etl._gpu_seq_signatures(cand_ids)
    avail_eq = (c_sigs.unsqueeze(1) == b_sigs.unsqueeze(0)).all(dim=-1)
    # Earlier duplicate candidate is masked invalid.
    avail_eq[0] = False
    m_starts, m_b = etl._match_candidates_gpu(
        valid_starts, cand_ids, avail_eq, batch_ids, captured
    )
    assert m_starts is not None and m_b is not None
    assert m_b.tolist() == [0]
    assert m_starts.tolist() == [T]

    # If both duplicates are valid but only one slot exists, exactly one matches.
    avail_both = (c_sigs.unsqueeze(1) == b_sigs.unsqueeze(0)).all(dim=-1)
    m_starts2, m_b2 = etl._match_candidates_gpu(
        valid_starts, cand_ids, avail_both, batch_ids, captured
    )
    assert m_starts2 is not None and m_b2 is not None
    assert m_b2.tolist() == [0]
    assert m_starts2.tolist() == [0]

    # Mixed batch: masked invalid candidate plus distinct sequence still matches.
    batch2 = torch.stack([s0, s1], dim=0)
    cand2 = torch.stack([s0, s0, s1], dim=0)
    valid2 = torch.tensor([0, T, 2 * T], dtype=torch.long)
    b_sigs2 = etl._gpu_seq_signatures(batch2)
    c_sigs2 = etl._gpu_seq_signatures(cand2)
    avail2 = (c_sigs2.unsqueeze(1) == b_sigs2.unsqueeze(0)).all(dim=-1)
    avail2[0] = False  # first s0 masked; second s0 valid
    m_starts3, m_b3 = etl._match_candidates_gpu(
        valid2, cand2, avail2, batch2, torch.zeros(2, dtype=torch.bool)
    )
    assert m_starts3 is not None and m_b3 is not None
    assert m_b3.tolist() == [0, 1]
    assert m_starts3.tolist() == [T, 2 * T]


# ===========================================================================
# P1-17: non-finite lp/logZ validation + fp16 underflow clamping
# ===========================================================================


def test_p1_17_writer_rejects_nonfinite_and_underflow(tmp_path: Path):
    S, T, K, V = 3, 4, 2, 32
    tok = np.zeros((S, T + 1), dtype=np.int32)
    ids = np.zeros((S, T, K), dtype=np.int32)

    for label, lp in [
        ("nan", np.full((S, T, K), np.nan, dtype=np.float16)),
        ("posinf", np.full((S, T, K), np.inf, dtype=np.float16)),
        ("neginf", np.full((S, T, K), -np.inf, dtype=np.float16)),
        ("fp16_underflow", np.full((S, T, K), -1e6, dtype=np.float32)),
    ]:
        p = tmp_path / f"bad_{label}.logits.zst"
        with pytest.raises(ValueError, match="non-finite"):
            ls.write_logit_shard(
                p, teacher="t", vocab_size=V, tokens=tok,
                topk_ids=ids, topk_logprobs=lp,
            )
        assert not p.exists()
        assert not list(tmp_path.glob(f"{p.name}.tmp*"))

    good_lp = np.full((S, T, K), -1.0, dtype=np.float16)
    for label, logz in [
        ("nan", np.full((S, T), np.nan, dtype=np.float16)),
        ("inf", np.full((S, T), np.inf, dtype=np.float16)),
        ("fp16_underflow", np.full((S, T), -1e6, dtype=np.float32)),
    ]:
        p = tmp_path / f"badlogz_{label}.logits.zst"
        with pytest.raises(ValueError, match="non-finite"):
            ls.write_logit_shard(
                p, teacher="t", vocab_size=V, tokens=tok,
                topk_ids=ids, topk_logprobs=good_lp, topk_logz=logz,
            )
        assert not p.exists()


def test_p1_17_extraction_clamps_fp16_underflow_and_shard_validates(tmp_path: Path):
    # Rank-2/3 logprobs = -100000 would underflow to fp16 -inf without clamping.
    logits = torch.tensor(
        [[0.0, -100000.0, -100000.0]] * 3, dtype=torch.float32
    )
    ids, lp, lz = etl.chunked_lm_head_topk(
        logits, lambda h: h, top_k=3, chunk_size=4, return_logz=True, logz_temperature=2.0
    )
    assert torch.isfinite(lp.float()).all(), f"lp must stay finite, got {lp}"
    assert torch.isfinite(lz.float()).all(), f"lz must stay finite, got {lz}"
    assert float(lp.float().min()) >= -65504.0
    p = tmp_path / "clamped.logits.zst"
    ls.write_logit_shard(
        p,
        teacher="t",
        vocab_size=3,
        tokens=np.array([[0, 1, 2, 0]], dtype=np.int32),
        topk_ids=ids.numpy().astype(np.int32),
        topk_logprobs=lp.numpy().astype(np.float16),
        topk_logz=lz.numpy().astype(np.float16),
    )
    loaded = ls.read_logit_shard(p, validate_values=True)
    assert np.isfinite(loaded.topk_logprobs).all()
    assert np.isfinite(loaded.topk_logz).all()


# ===========================================================================
# P2-15: no float(c_det.float()) host sync in _UniformTailChunkedKDFunction
# ===========================================================================


def test_p2_15_no_cdet_float_sync_and_uniform_tail_grads():
    # Find the _UniformTailChunkedKDFunction forward source specifically.
    losses_src = _read_src("losses.py")
    tree = ast.parse(losses_src)
    target_src = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_UniformTailChunkedKDFunction":
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                    target_src = ast.get_source_segment(losses_src, sub)
    assert target_src is not None
    assert "float(c_det.float())" not in target_src
    t = ast.parse(target_src)
    for node in ast.walk(t):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            for arg in node.args:
                assert not (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Attribute)
                    and arg.func.attr == "float"
                ), "float(c_det.float()) host sync must be removed"

    # Functional check: tensor c_det works through uniform-tail forward+backward.
    torch.manual_seed(31)
    N, V, D, K = 4, 16, 6, 3
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    c = torch.tensor(0.07, requires_grad=True)
    idx = torch.arange(K).expand(N, K).clone()
    tl = torch.randn(N, K)
    tot, _, _ = losses.chunked_topk_kd_loss(
        x, w, idx, tl, temperature=1.0, alpha=0.7, tail_bucket=True,
        backend="chunked", quad_emb=q, c_det=c, uniform_tail_bwd=True,
    )
    tot.backward()
    assert c.grad is not None and torch.isfinite(c.grad).all()


# ===========================================================================
# P2-16: differentiable weight_h2 guard
# ===========================================================================


def test_p2_16_differentiable_weight_h2_guard(monkeypatch):
    torch.manual_seed(32)
    N, V, D, K = 4, 16, 6, 3
    x = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    q = torch.randn(N, D, requires_grad=True)
    c = torch.tensor(0.1)
    w2 = torch.randn(V, D, requires_grad=True)
    idx = torch.arange(K).expand(N, K).clone()
    tl = torch.randn(N, K)
    monkeypatch.setattr(losses, "should_use_triton_kd", lambda *a, **k: True)
    monkeypatch.setattr(triton_kd, "should_use_triton_kd", lambda *a, **k: True)
    tot, kl, ce = losses.chunked_topk_kd_loss(
        x, w, idx, tl, temperature=1.0, alpha=0.7, tail_bucket=True,
        backend="auto", quad_emb=q, weight_h2=w2, c_det=c,
    )
    tot.backward()
    assert w2.grad is not None and float(w2.grad.abs().sum()) > 0.0
    assert torch.isfinite(w2.grad).all()


# ===========================================================================
# P2-17: uniform_tail_kd_backward masks invalid/padded top-K slots
# ===========================================================================


def test_p2_17_uniform_tail_masks_invalid_topk_slots():
    torch.manual_seed(33)
    N, V, D, K = 5, 20, 6, 3
    x = torch.randn(N, D)
    w = torch.randn(V, D)
    idx = torch.arange(K).expand(N, K).clone()
    # Keep a non-zero student tail mass (q_s > 0) so tail-denominator masking is exercised.
    s = torch.zeros(N, K)
    lse = torch.full((N,), 5.0)
    lse1 = lse.clone()
    a = torch.randn(N)
    b = torch.randn(N, K)
    ace = torch.randn(N)
    z = torch.randn(N)
    t = torch.randint(0, V, (N,))

    kw = dict(
        temperature=1.0, need_kl=True, need_ce=True, has_zloss=True,
        needs_dx=True, needs_dw=True, want_db=True, want_dq_pre=False,
    )
    dx0, _, dw0, db0 = triton_kd.uniform_tail_kd_backward(
        x, w, idx, s, lse, lse1, a, b, ace, z, t, **kw
    )
    pad_idx = torch.tensor([-1, V, 100]).unsqueeze(0).expand(N, 3)
    idx_pad = torch.cat([idx, pad_idx], dim=1)
    s_pad = torch.cat([s, torch.full((N, 3), 50.0)], dim=1)
    b_pad = torch.cat([b, torch.full((N, 3), 99.0)], dim=1)
    dx1, _, dw1, db1 = triton_kd.uniform_tail_kd_backward(
        x, w, idx_pad, s_pad, lse, lse1, a, b_pad, ace, z, t, **kw
    )
    torch.testing.assert_close(dx1, dx0, rtol=0, atol=0)
    torch.testing.assert_close(dw1, dw0, rtol=0, atol=0)
    torch.testing.assert_close(db1, db0, rtol=0, atol=0)

    # Caller-clamped safe indices + explicit idx_valid mask.
    idx_clamped = torch.cat([idx, torch.zeros((N, 3), dtype=torch.long)], dim=1)
    valid = torch.cat([torch.ones((N, K), dtype=torch.bool), torch.zeros((N, 3), dtype=torch.bool)], dim=1)
    dx2, _, dw2, db2 = triton_kd.uniform_tail_kd_backward(
        x, w, idx_clamped, s_pad, lse, lse1, a, b_pad, ace, z, t,
        idx_valid=valid, **kw
    )
    torch.testing.assert_close(dx2, dx0, rtol=0, atol=0)
    torch.testing.assert_close(dw2, dw0, rtol=0, atol=0)
    torch.testing.assert_close(db2, db0, rtol=0, atol=0)

    # Public path: valid-index teacher-padded slots (logprob sentinel -1e9) must not
    # change uniform-tail grads vs the unpadded K_valid call.
    Np, Vp, Dp, Kv = 6, 24, 8, 2
    xp = torch.randn(Np, Dp)
    wp = torch.randn(Vp, Dp)
    qp = torch.randn(Np, Dp)
    cp = torch.tensor(0.05)
    idx_base = torch.arange(Kv).expand(Np, Kv).clone()
    tl_base = torch.randn(Np, Kv)
    idx_pad2 = torch.cat([idx_base, torch.zeros((Np, 2), dtype=torch.long)], dim=1)
    tl_pad2 = torch.cat([tl_base, torch.full((Np, 2), -1e9)], dim=1)
    tp = torch.randint(0, Vp, (Np,))

    def _run_uniform(idx_, tl_):
        x_ = xp.clone().requires_grad_(True)
        w_ = wp.clone().requires_grad_(True)
        q_ = qp.clone().requires_grad_(True)
        c_ = cp.clone().requires_grad_(True)
        tot_, _, _ = losses.chunked_topk_kd_loss(
            x_, w_, idx_, tl_, targets=tp, temperature=1.0, alpha=0.7,
            tail_bucket=True, kl_mode="forward", backend="chunked",
            quad_emb=q_, c_det=c_, z_loss_weight=0.01, uniform_tail_bwd=True,
        )
        tot_.backward()
        return tot_.detach(), x_.grad, w_.grad, q_.grad, c_.grad

    base_g = _run_uniform(idx_base, tl_base)
    pad_g = _run_uniform(idx_pad2, tl_pad2)
    for a, b_ in zip(base_g, pad_g):
        torch.testing.assert_close(b_, a, rtol=0, atol=0)


# ===========================================================================
# P2-18: AsyncLogitShardWriter preserves first error and stops backlog
# ===========================================================================


def test_p2_18_async_writer_first_error_and_stops_backlog(tmp_path: Path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def _fake_write(path, **kwargs):
        calls.append(Path(path).name)
        if len(calls) == 1:
            entered.set()
            release.wait(timeout=5.0)
            raise ValueError("first failure")
        raise ValueError("later failure")

    monkeypatch.setattr(ls, "write_logit_shard_with_sha256", _fake_write)
    writer = ls.AsyncLogitShardWriter(max_pending=8)
    S, T, K, V = 2, 4, 2, 16
    common = dict(
        teacher="t", vocab_size=V,
        tokens=np.zeros((S, T + 1), dtype=np.int32),
        topk_ids=np.zeros((S, T, K), dtype=np.int32),
        topk_logprobs=np.zeros((S, T, K), dtype=np.float16),
    )
    writer.submit(tmp_path / "a.logits.zst", **common)
    assert entered.wait(timeout=5.0)
    writer.submit(tmp_path / "b.logits.zst", **common)
    writer.submit(tmp_path / "c.logits.zst", **common)
    release.set()
    with pytest.raises(RuntimeError, match="first failure") as exc_info:
        writer.flush()
    assert isinstance(exc_info.value.__cause__, ValueError)
    # Backlog items b/c must never have been processed.
    assert calls == ["a.logits.zst"]
    assert not (tmp_path / "b.logits.zst").exists()
    assert not (tmp_path / "c.logits.zst").exists()
    assert writer.written_shards == []
    # Submitting after failure raises immediately.
    with pytest.raises(RuntimeError, match="first failure"):
        writer.submit(tmp_path / "d.logits.zst", **common)
    with pytest.raises(RuntimeError, match="first failure"):
        writer.close()


def test_p2_18_async_writer_real_nonfinite_rejected(tmp_path: Path):
    S, T, K, V = 2, 4, 2, 16
    lp = np.full((S, T, K), np.nan, dtype=np.float16)
    writer = ls.AsyncLogitShardWriter(max_pending=4)
    writer.submit(
        tmp_path / "bad.logits.zst", teacher="t", vocab_size=V,
        tokens=np.zeros((S, T + 1), dtype=np.int32),
        topk_ids=np.zeros((S, T, K), dtype=np.int32),
        topk_logprobs=lp,
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        writer.flush()
    assert not (tmp_path / "bad.logits.zst").exists()
    with pytest.raises(RuntimeError, match="non-finite"):
        writer.close()


# ===========================================================================
# P2-19: fp8_kd_shared_block32_ref masks OOB topk idx
# ===========================================================================


def test_p2_19_fp8_kd_ref_masks_oob_topk_idx():
    torch.manual_seed(34)
    N, V, D, K = 5, 32, 8, 3
    x = torch.randn(N, D, dtype=torch.bfloat16)
    q = torch.randn(N, D, dtype=torch.bfloat16)
    w = torch.randn(V, D)
    b = torch.randn(V)
    c = torch.tensor(0.05)
    idx = torch.stack([torch.randperm(V)[:K] for _ in range(N)])
    tl = torch.log_softmax(torch.randn(N, K), dim=-1) - 0.2
    t = torch.randint(0, V, (N,))
    kw = dict(
        targets=t, temperature=1.0, alpha=0.7, tail_bucket=True,
        kl_mode="forward", bias=b, quad_emb=q, c_det=c, z_loss_weight=0.01,
    )
    base = triton_kd.fp8_kd_shared_block32_ref(x, w, idx, tl, **kw)
    pad_idx = torch.tensor([-1, V]).unsqueeze(0).expand(N, 2)
    idx_bad = torch.cat([idx, pad_idx], dim=1)
    tl_bad = torch.cat([tl, torch.randn(N, 2)], dim=1)
    bad = triton_kd.fp8_kd_shared_block32_ref(x, w, idx_bad, tl_bad, **kw)
    for a, b_ in zip(base, bad):
        if a is None:
            assert b_ is None
        else:
            torch.testing.assert_close(b_, a, rtol=1e-5, atol=1e-5)


# ===========================================================================
# P2-20 / P2-24: fused top-K+LSE NaN/+inf handling + deterministic tie-breaking
# ===========================================================================


def test_p2_20_fused_topk_lse_nan_posinf_and_neg_inf():
    rows = [
        [float("inf"), 0.0, float("inf"), -1.0],
        [float("nan"), 1.0, 2.0, float("nan")],
        [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        [float("nan"), float("inf"), 1.0, 3.0],
        [1.0, 2.0, 3.0, 4.0],
    ]
    logits = torch.tensor(rows, dtype=torch.float32)
    torch_lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    ids_ref, lp_ref, lse_ref, _ = etl.fused_topk_lse_1pass_ref(
        logits, 3, block_v=2, inv_temperature=2.0
    )
    vals_fb, ids_fb, lse_fb, lse_t_fb = etl._fused_topk_and_lse(
        logits, 3, return_logz=True, logz_temperature=2.0, use_fused_triton=False
    )
    torch.testing.assert_close(lse_ref, torch_lse, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(lse_fb, torch_lse, rtol=0, atol=0, equal_nan=True)
    # +inf row -> +inf; NaN row -> NaN; all -inf -> -inf
    assert lse_ref[0, 0].item() == float("inf")
    assert torch.isnan(lse_ref[1, 0]).item()
    assert lse_ref[2, 0].item() == float("-inf")
    assert torch.isnan(lse_ref[3, 0]).item()
    assert lse_ref[4, 0].item() == torch.logsumexp(logits[4], 0).item()
    # NaN tokens rank above +inf and are returned in ascending index order.
    assert ids_ref[1, :2].tolist() == [0, 3]
    assert ids_fb[1, :2].tolist() == [0, 3]
    assert ids_ref[3, :2].tolist() == [0, 1]
    assert ids_fb[3, :2].tolist() == [0, 1]

    # AST static check: kernel handles NaN/+inf explicitly.
    ksrc = _fn_src(_read_src("extract_teacher_logits.py"), "_triton_fused_topk_lse_kernel")
    assert "has_nan" in ksrc and "has_pos_inf" in ksrc
    assert 'float("nan")' in ksrc and "nan_tile" in ksrc


def test_p2_24_deterministic_tie_breaking_fallback_and_ref():
    torch.manual_seed(35)
    V = 40
    logits = torch.full((2, V), -5.0, dtype=torch.float32)
    # Row 0: 20-way tie at value 5.0 across indices 0..19 (smallest 8 must win in order).
    logits[0, :20] = 5.0
    logits[0, 20:] = 1.0
    # Row 1: tie at the top-K boundary (k=8): values > 2 at indices 30,31 then ties at 2.
    logits[1, :] = -1.0
    logits[1, 30] = 9.0
    logits[1, 31] = 8.0
    logits[1, 0:10] = 2.0
    _vals_fb, ids_fb, _lse, _ = etl._fused_topk_and_lse(
        logits, 8, use_fused_triton=False
    )
    ids_ref, lp_ref, _lse_ref, _ = etl.fused_topk_lse_1pass_ref(logits, 8, block_v=7)
    assert ids_fb[0, :8].tolist() == list(range(8))
    assert ids_ref[0, :8].tolist() == list(range(8))
    # Row 1: 30,31 first then smallest indices 0..5 from the 10-way tie.
    assert ids_fb[1, :8].tolist() == [30, 31, 0, 1, 2, 3, 4, 5]
    assert ids_ref[1, :8].tolist() == [30, 31, 0, 1, 2, 3, 4, 5]

    ids_chunk, lp_chunk = etl.chunked_lm_head_topk(
        logits, lambda h: h, top_k=8, chunk_size=2
    )
    assert ids_chunk[0, :8].tolist() == list(range(8))
    assert ids_chunk[1, :8].tolist() == [30, 31, 0, 1, 2, 3, 4, 5]


# ===========================================================================
# P2-21: _multi_sparse_kd_dx_gather_kernel masks OOB idx
# ===========================================================================


def test_p2_21_multi_sparse_kernel_masks_oob_idx_static():
    src = _read_src("triton_kd.py")
    tree = ast.parse(src)
    fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_multi_sparse_kd_dx_gather_kernel":
            fn = node
            break
    assert fn is not None
    arg_names = [a.arg for a in fn.args.args]
    idx_n = arg_names.index("N")
    assert "V" in arg_names and arg_names.index("V") > idx_n
    fsrc = ast.get_source_segment(src, fn)
    assert "idx_ok = n_mask & (idx_k >= 0) & (idx_k < V)" in fsrc
    assert "mask=idx_ok[:, None]" in fsrc
    assert "mask=idx_ok," in fsrc

    # Launch site must pass V between N and K.
    found_launch = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "_multi_sparse_kd_dx_gather_kernel"
        ):
            names = [a.id for a in node.args if isinstance(a, ast.Name)]
            assert "N" in names and "V" in names and "K" in names
            assert names.index("N") < names.index("V") < names.index("K")
            found_launch = True
    assert found_launch


# ===========================================================================
# P2-22: no-zstd fallback honors want_logz / indexed
# ===========================================================================


@pytest.mark.skipif(shutil.which("zstd") is None, reason="no-zstd fallback needs zstd CLI")
def test_p2_22_no_zstd_fallback_respects_want_logz_and_indexed(tmp_path: Path, monkeypatch):
    p = tmp_path / "a.logits.zst"
    whole = _write_sample_shard(p, S=8, T=6, K=3, V=32, with_logz=True)
    monkeypatch.setattr(ls, "_zstd", None)
    r0 = ls._ShardChunkReader(p, want_logz=False, validate_values=True)
    try:
        assert r0.indexed is False
        assert r0.streaming is False
        out0 = r0.read_seqs(0, 8, copy=True)
        assert out0["topk_logz"] is None
        np.testing.assert_array_equal(out0["topk_ids"], whole.topk_ids)
    finally:
        r0.close()
    r1 = ls._ShardChunkReader(p, want_logz=True, validate_values=True, start_seq=2)
    try:
        assert r1.indexed is False
        out1 = r1.read_seqs(2, 8, copy=True)
        assert out1["topk_logz"] is not None
        np.testing.assert_array_equal(out1["topk_ids"], whole.topk_ids[2:8])
        np.testing.assert_array_equal(out1["topk_logz"], whole.topk_logz[2:8])
    finally:
        r1.close()


# ===========================================================================
# P3: zero-sequence shard write guard
# ===========================================================================


def test_p3_zero_sequence_shard_write_roundtrip(tmp_path: Path):
    p1 = tmp_path / "empty_explicit.logits.zst"
    hdr1, _, _ = ls.write_logit_shard(
        p1,
        teacher="t",
        vocab_size=64,
        input_ids=np.zeros((0, 8), dtype=np.int32),
        target_ids=np.zeros((0, 8), dtype=np.int32),
        topk_ids=np.zeros((0, 8, 4), dtype=np.int32),
        topk_logprobs=np.zeros((0, 8, 4), dtype=np.float16),
    )
    assert hdr1.num_seqs == 0
    d1 = ls.read_logit_shard(p1, validate_values=True)
    assert d1.input_ids.shape == (0, 8)
    assert d1.topk_ids.shape == (0, 8, 4)

    p2 = tmp_path / "empty_tokens.logits.zst"
    hdr2, _, _ = ls.write_logit_shard(
        p2,
        teacher="t",
        vocab_size=64,
        tokens=np.zeros((0, 9), dtype=np.int32),
        topk_ids=np.zeros((0, 8, 4), dtype=np.int32),
        topk_logprobs=np.zeros((0, 8, 4), dtype=np.float16),
    )
    assert hdr2.num_seqs == 0
    d2 = ls.read_logit_shard(p2, validate_values=True)
    assert d2.input_ids.shape == (0, 8)
