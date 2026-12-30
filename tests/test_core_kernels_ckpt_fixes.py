"""Regression tests for core kernels, decode runner, optimizers, checkpoints, and offline KD IO."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import data
import extract_teacher_logits as etl
import fused_ops
import logit_shards as ls
import losses
import optim
import sparse_adamw
import train as train_mod
import triton_ce
import triton_kd
from config import ModelConfig
from model import (
    CUDAGraphDecodeRunner,
    LoopedKVCache,
    QUAD_C_DET_PROJ_MAX,
    QUAD_C_DET_PROJ_MIN,
    bucket_decode_capacity,
    build_model,
)


def _tiny_v4_model(*, max_seq_len: int = 64, use_engram: bool = True, engram_version: int = 4):
    torch.manual_seed(17)
    cfg = ModelConfig(
        variant="looped_engram_50m",
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=max_seq_len,
        is_looped=True,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=6,
        use_engram=use_engram,
        engram_version=engram_version,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=1,
        use_canon_ac=True,
        use_quad_rbf_head=True,
        use_gated_attn=True,
        use_value_residual=True,
        nope_layer_indices=(1,),
        eot_token_id=3,
        use_fused_ops=False,
    )
    model = build_model(cfg)
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# 1. Quad-RBF CE torch.compile(aot_eager) dW parity & FP8 eligibility
# ---------------------------------------------------------------------------


def test_quad_ce_torch_compile_aot_eager_dw_parity():
    torch.manual_seed(42)
    N, V, D = 12, 64, 16
    targets = torch.randint(0, V, (N,))
    c_det = torch.tensor(0.5, dtype=torch.float32)

    # Single-exit
    h_e = torch.randn(N, D, requires_grad=True)
    q_e = torch.randn(N, D, requires_grad=True)
    w_e = torch.randn(V, D, requires_grad=True)
    loss_e = triton_ce.triton_quad_rbf_cross_entropy(h_e, q_e, w_e, targets, c_det=c_det)
    loss_e.backward()

    h_c = h_e.detach().clone().requires_grad_(True)
    q_c = q_e.detach().clone().requires_grad_(True)
    w_c = w_e.detach().clone().requires_grad_(True)
    compiled_single = torch.compile(
        lambda h, q, w: triton_ce.triton_quad_rbf_cross_entropy(h, q, w, targets, c_det=c_det),
        backend="aot_eager",
    )
    loss_c = compiled_single(h_c, q_c, w_c)
    loss_c.backward()
    assert torch.allclose(loss_e, loss_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_e.grad, w_c.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_e.grad, h_c.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_e.grad, q_c.grad, atol=1e-5, rtol=1e-5)

    # Dual-exit
    hb_e = torch.randn(N, D, requires_grad=True)
    qb_e = torch.randn(N, D, requires_grad=True)
    ha_e = h_e.detach().clone().requires_grad_(True)
    qa_e = q_e.detach().clone().requires_grad_(True)
    wd_e = w_e.detach().clone().requires_grad_(True)
    la_e, lb_e = triton_ce.triton_quad_rbf_dual_cross_entropy(
        ha_e, qa_e, hb_e, qb_e, wd_e, targets, c_det=c_det
    )
    (la_e + 0.3 * lb_e).backward()

    ha_c = ha_e.detach().clone().requires_grad_(True)
    qa_c = qa_e.detach().clone().requires_grad_(True)
    hb_c = hb_e.detach().clone().requires_grad_(True)
    qb_c = qb_e.detach().clone().requires_grad_(True)
    wd_c = wd_e.detach().clone().requires_grad_(True)
    compiled_dual = torch.compile(
        lambda ha, qa, hb, qb, w: sum(
            [
                triton_ce.triton_quad_rbf_dual_cross_entropy(ha, qa, hb, qb, w, targets, c_det=c_det)[0],
                0.3 * triton_ce.triton_quad_rbf_dual_cross_entropy(ha, qa, hb, qb, w, targets, c_det=c_det)[1],
            ]
        ),
        backend="aot_eager",
    )
    compiled_dual(ha_c, qa_c, hb_c, qb_c, wd_c).backward()
    assert torch.allclose(wd_e.grad, wd_c.grad, atol=1e-5, rtol=1e-5)

    # Multi-exit
    hm_e = torch.randn(3, N, D, requires_grad=True)
    qm_e = torch.randn(3, N, D, requires_grad=True)
    wm_e = w_e.detach().clone().requires_grad_(True)
    triton_ce.triton_quad_rbf_multi_cross_entropy(hm_e, qm_e, wm_e, targets, c_det=c_det).sum().backward()

    hm_c = hm_e.detach().clone().requires_grad_(True)
    qm_c = qm_e.detach().clone().requires_grad_(True)
    wm_c = wm_e.detach().clone().requires_grad_(True)
    compiled_multi = torch.compile(
        lambda h, q, w: triton_ce.triton_quad_rbf_multi_cross_entropy(h, q, w, targets, c_det=c_det).sum(),
        backend="aot_eager",
    )
    compiled_multi(hm_c, qm_c, wm_c).backward()
    assert torch.allclose(wm_e.grad, wm_c.grad, atol=1e-5, rtol=1e-5)


def test_fp8_ce_eligibility_helper(monkeypatch):
    assert triton_ce._fp8_ce_eligible(torch.device("cpu"), 64) is False
    monkeypatch.setattr(triton_ce, "has_triton_ce", lambda: True)
    monkeypatch.setattr(triton_ce, "_device_supports_fp8", lambda dev: dev.type == "cuda")
    assert triton_ce._fp8_ce_eligible(torch.device("cuda", 0), 16) is False
    assert triton_ce._fp8_ce_eligible(torch.device("cuda", 0), 32) is True
    assert triton_ce._fp8_ce_eligible(torch.device("cuda", 0), 64) is True


# ---------------------------------------------------------------------------
# 2. Triton KD weight cache eviction, tail gamma autograd parity, empty-N KD
# ---------------------------------------------------------------------------


def test_kd_weight_cache_evicts_stale_versions():
    triton_kd._KD_WEIGHT_CACHE.clear()
    w = torch.randn(32, 16, dtype=torch.float32)
    for _ in range(15):
        w.add_(0.01)
        w_mm, w2_mean = triton_kd._get_cached_w_mm_and_w2_mean(
            w, torch.bfloat16, True, torch.device("cpu")
        )
        assert w2_mean is not None
        assert torch.allclose(w_mm, w.to(torch.bfloat16))
    assert len(triton_kd._KD_WEIGHT_CACHE) == 1
    triton_kd._KD_WEIGHT_CACHE.clear()


@pytest.mark.parametrize("kl_mode", ["forward", "skew"])
def test_kd_tail_gamma_clamp_matches_autograd(kl_mode: str):
    torch.manual_seed(7)
    N, V, K = 4, 32, 4
    # Construct student logits putting almost all probability mass on top-K so
    # residual student tail q_s << tau_t / 100, triggering the max_tail_gamma clamp.
    z = torch.full((N, V), -12.0, dtype=torch.float32)
    z[:, :K] = 4.0 + 0.1 * torch.randn(N, K)
    z.requires_grad_(True)

    topk_idx = torch.arange(K).unsqueeze(0).expand(N, K).clone()
    # Teacher puts ~50% mass outside top-K (tau_t ~ 0.5) so tau_t / q_s >> 100.
    topk_lp = torch.full((N, K), float(np.log(0.5 / K)), dtype=torch.float32)

    lse = torch.logsumexp(z, dim=-1)
    s_topk = z.gather(-1, topk_idx)
    kl_tok, a_kl, b_kl = triton_kd.compute_topk_kd_stats(
        s_topk_logits=s_topk,
        lse_t=lse,
        topk_logits=topk_lp,
        temperature=1.0,
        tail_bucket=True,
        kl_mode=kl_mode,
        skew_alpha=0.25,
    )
    kl_tok.sum().backward()
    probs = torch.softmax(z.detach(), dim=-1)
    analytic = a_kl.detach().unsqueeze(-1) * probs
    analytic.scatter_add_(-1, topk_idx, b_kl.detach())
    assert torch.allclose(z.grad, analytic, atol=1e-4, rtol=1e-3)


def test_empty_n_kd_loss_preserves_grad_graph():
    V, D, K = 32, 16, 4
    x = torch.empty((0, D), dtype=torch.float32, requires_grad=True)
    q = torch.empty((0, D), dtype=torch.float32, requires_grad=True)
    w = torch.randn((V, D), dtype=torch.float32, requires_grad=True)
    b = torch.randn((V,), dtype=torch.float32, requires_grad=True)
    c_det = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    idx = torch.empty((0, K), dtype=torch.long)
    tlp = torch.empty((0, K), dtype=torch.float32)

    tot, kl, ce = losses.chunked_topk_kd_loss(
        x, w, idx, tlp, bias=b, quad_emb=q, c_det=c_det, backend="chunked"
    )
    assert tot.requires_grad
    tot.backward()
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))
    assert b.grad is not None and torch.equal(b.grad, torch.zeros_like(b))
    assert c_det.grad is not None and float(c_det.grad.item()) == 0.0

    xm = torch.empty((2, 0, D), dtype=torch.float32, requires_grad=True)
    qm = torch.empty((2, 0, D), dtype=torch.float32, requires_grad=True)
    wm = torch.randn((V, D), dtype=torch.float32, requires_grad=True)
    tm, _, _ = losses.chunked_topk_kd_loss_multi(
        xm, wm, idx, tlp, quad_embs=qm, c_det=c_det.detach().clone().requires_grad_(True), backend="chunked"
    )
    assert tm.shape == (2,) and tm.requires_grad
    tm.sum().backward()
    assert wm.grad is not None and torch.equal(wm.grad, torch.zeros_like(wm))


def test_quad_chunked_kd_detached_weight_h2_recomputes_chain_rule():
    torch.manual_seed(9)
    N, V, D, K = 6, 32, 16, 4
    x = torch.randn(N, D)
    q = torch.randn(N, D)
    w_ref = torch.randn(V, D, requires_grad=True)
    idx = torch.randint(0, V, (N, K))
    tlp = torch.log_softmax(torch.randn(N, K), dim=-1)
    targets = torch.randint(0, V, (N,))
    c_det = torch.tensor(0.3, dtype=torch.float32)

    tot_ref, _, _ = losses.chunked_topk_kd_loss(
        x, w_ref, idx, tlp, targets=targets, quad_emb=q, weight_h2=None, c_det=c_det, backend="chunked"
    )
    tot_ref.backward()

    w_det = w_ref.detach().clone().requires_grad_(True)
    detached_h2 = losses.quad_rbf_weight_h2(w_det.detach(), q.dtype).detach()
    tot_det, _, _ = losses.chunked_topk_kd_loss(
        x, w_det, idx, tlp, targets=targets, quad_emb=q, weight_h2=detached_h2, c_det=c_det, backend="chunked"
    )
    tot_det.backward()
    assert torch.allclose(w_ref.grad, w_det.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Fused PLE residual bf16 alignment & RoPE reference broadcast shapes
# ---------------------------------------------------------------------------


def test_fused_ple_residual_bf16_weight_cast_parity():
    torch.manual_seed(11)
    h1 = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    v1 = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    b1 = torch.randn(16, dtype=torch.float32, requires_grad=True)

    h2 = h1.detach().clone().requires_grad_(True)
    v2 = v1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    out1 = fused_ops.fused_ple_residual(h1, v1, w1, b1, 0.75)
    out2 = fused_ops.ple_residual_ref(h2, v2, w2, b2, 0.75)
    assert torch.allclose(out1, out2, atol=1e-5, rtol=1e-5)
    out1.float().sum().backward()
    out2.float().sum().backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-4, rtol=1e-4)
    # Autograd through ple_residual_ref's .to(bf16) cast rounds w2.grad to bf16 ULP;
    # fused_ple_residual keeps full fp32 accumulation for w1.grad.
    assert torch.allclose(w1.grad, w2.grad, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("shape_kind", ["2d", "1_t_d", "b_t_d"])
def test_qkv_rope_ref_handles_non_4d_cos_sin_shapes(shape_kind: str):
    torch.manual_seed(12)
    B, T, n_heads, n_kv, head_dim = 2, 5, 4, 2, 8
    qkv = torch.randn(B, T, (n_heads + 2 * n_kv) * head_dim)
    qw = torch.ones(head_dim)
    kw = torch.ones(head_dim)
    base_cos = torch.cos(torch.randn(B, T, 1, head_dim // 2))
    base_sin = torch.sin(torch.randn(B, T, 1, head_dim // 2))
    if shape_kind == "2d":
        cos_4d = base_cos[:1]
        sin_4d = base_sin[:1]
        cos_alt = cos_4d.reshape(T, head_dim // 2)
        sin_alt = sin_4d.reshape(T, head_dim // 2)
    elif shape_kind == "1_t_d":
        cos_4d = base_cos[:1]
        sin_4d = base_sin[:1]
        cos_alt = cos_4d.reshape(1, T, head_dim // 2)
        sin_alt = sin_4d.reshape(1, T, head_dim // 2)
    else:
        cos_4d = base_cos
        sin_4d = base_sin
        cos_alt = cos_4d.reshape(B, T, head_dim // 2)
        sin_alt = sin_4d.reshape(B, T, head_dim // 2)

    q_ref, k_ref, v_ref, qr_ref, kr_ref = fused_ops._qkv_qk_norm_rope_fwd_ref(
        qkv, qw, kw, cos_4d, sin_4d, n_heads, n_kv, head_dim, 1e-6
    )
    q_alt, k_alt, v_alt, qr_alt, kr_alt = fused_ops._qkv_qk_norm_rope_fwd_ref(
        qkv, qw, kw, cos_alt, sin_alt, n_heads, n_kv, head_dim, 1e-6
    )
    assert torch.allclose(q_ref, q_alt, atol=1e-6)
    assert torch.allclose(k_ref, k_alt, atol=1e-6)

    dq, dk, dv = torch.randn_like(q_ref), torch.randn_like(k_ref), torch.randn_like(v_ref)
    g_ref = fused_ops._qkv_qk_norm_rope_bwd_ref(
        dq, dk, dv, qkv, qw, kw, cos_4d, sin_4d, qr_ref, kr_ref, n_heads, n_kv, head_dim, True, True, True
    )
    g_alt = fused_ops._qkv_qk_norm_rope_bwd_ref(
        dq, dk, dv, qkv, qw, kw, cos_alt, sin_alt, qr_alt, kr_alt, n_heads, n_kv, head_dim, True, True, True
    )
    for a, b in zip(g_ref, g_alt):
        assert torch.allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Model decode runner: RoPE ptr invalidation, LRU eviction, shared quad_w_h2,
#    _kv_lens sync, capacity bounds, inference_mode safety, LoopCD + targets
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_cudagraph_runner_rope_ptr_invalidation_lru_and_shared_quad_h2():
    model, _ = _tiny_v4_model(max_seq_len=64)
    runner = CUDAGraphDecodeRunner(model, enabled=True, max_seq_len=64, max_entries=2)
    assert model.rope._cached_len >= 64

    p1 = torch.randint(5, 200, (2, 6))
    p2 = torch.randint(5, 200, (3, 6))
    p3 = torch.randint(5, 200, (4, 6))

    runner.prefill(p1, max_new_tokens=6, num_loops=4)
    e1 = runner._active_entry
    assert e1 is not None and e1.quad_w_h2_buf is not None
    ptr_h2 = e1.quad_w_h2_buf.data_ptr()

    runner.prefill(p2, max_new_tokens=6, num_loops=4)
    e2 = runner._active_entry
    assert e2 is not None and e2.quad_w_h2_buf is not None
    # Shared runner-level buffer: both entries point to the exact same W_h2 storage.
    assert e2.quad_w_h2_buf.data_ptr() == ptr_h2

    # Touch e1 again so e1 becomes MRU and e2 becomes LRU; adding e3 must evict e2 (not e1).
    runner.prefill(p1, max_new_tokens=6, num_loops=4)
    runner.prefill(p3, max_new_tokens=6, num_loops=4)
    assert runner.num_entries == 2
    assert e1.key in runner._entries
    assert e2.key not in runner._entries

    # decode_step must sync cache._kv_lens with cache.seq_len.
    tok = torch.randint(5, 200, (4, 1))
    runner.decode_step(tok)
    assert runner.active_cache is not None
    assert runner.active_cache.seq_len == 7
    assert all(v == 7 for v in runner.active_cache._kv_lens.values())

    # Force a RoPE buffer reallocation -> sync_weights() must detect and invalidate graphs!
    model.rope._build_cache(128)
    assert runner.sync_weights() is True
    assert runner.num_entries == 0

    # Capacity guard: needed > max_seq_len raises ValueError.
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        bucket_decode_capacity(65, max_seq_len=64)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        runner.prefill(torch.randint(5, 200, (1, 64)), max_new_tokens=4, num_loops=4)


@torch.no_grad()
def test_static_cache_explicit_pos_then_implicit_and_capacity_bounds():
    model, _ = _tiny_v4_model(max_seq_len=32)
    cache = LoopedKVCache(static_capacity=8)
    prompt = torch.randint(5, 200, (1, 6))
    model(prompt, num_loops=4, past_key_values=cache, use_cache=True)

    # Explicit position_ids step must still increment _static_valid_counts so the
    # next implicit step does not repeat position 6.
    tok = torch.randint(5, 200, (1, 1))
    model(tok, num_loops=4, past_key_values=cache, use_cache=True, position_ids=torch.tensor([[6]]))
    assert int(cache._static_valid_counts.item()) == 7
    model(tok, num_loops=4, past_key_values=cache, use_cache=True)
    assert cache.seq_len == 8
    # Exhausted capacity raises ValueError cleanly instead of raw IndexError.
    with pytest.raises(ValueError, match="exhausted"):
        model(tok, num_loops=4, past_key_values=cache, use_cache=True)


def test_quad_weight_h2_inference_mode_and_param_swap_safety():
    model, _ = _tiny_v4_model(max_seq_len=32)
    with torch.inference_mode():
        w_inf = model._quad_weight_h2(torch.float32)
        assert w_inf.is_inference()
    # Outside inference_mode, cache must NOT serve an inference tensor!
    model.tok_emb.weight.requires_grad_(False)
    w_norm = model._quad_weight_h2(torch.float32)
    assert not w_norm.is_inference()

    # Replacing tok_emb.weight with a fresh tensor of the same _version=0 must
    # invalidate via data_ptr().
    old_val = w_norm.clone()
    model.tok_emb.weight = torch.nn.Parameter(
        model.tok_emb.weight.detach().clone() + 1.0, requires_grad=False
    )
    w_new = model._quad_weight_h2(torch.float32)
    assert not torch.allclose(old_val, w_new)


def test_loopcd_targets_guards_and_project_quad_c_det_skip():
    model, _ = _tiny_v4_model(max_seq_len=32)
    x = torch.randint(5, 200, (2, 8))
    y = torch.randint(5, 200, (2, 8))

    # loopcd_mask_plausibility=True with targets must raise rather than return loss=inf.
    with pytest.raises(ValueError, match="loopcd_mask_plausibility"):
        model(
            x,
            targets=y,
            num_loops=4,
            return_logits=True,
            loopcd_mode="logits",
            loopcd_early_loop=2,
            loopcd_alpha=0.5,
            loopcd_beta=0.1,
            loopcd_mask_plausibility=True,
        )

    # loopcd_mode="logits" with targets and return_logits=False must match return_logits=True loss.
    with torch.no_grad():
        o_no = model(
            x,
            targets=y,
            num_loops=4,
            return_logits=False,
            loopcd_mode="logits",
            loopcd_early_loop=2,
            loopcd_alpha=0.5,
            loopcd_beta=0.1,
            deep_supervision="final_only",
        )
        o_yes = model(
            x,
            targets=y,
            num_loops=4,
            return_logits=True,
            loopcd_mode="logits",
            loopcd_early_loop=2,
            loopcd_alpha=0.5,
            loopcd_beta=0.1,
            deep_supervision="final_only",
        )
        assert o_no.logits is None
        assert torch.allclose(o_no.loss, o_yes.loss, atol=1e-5, rtol=1e-5)

    # project_quad_c_det_(skip=...) preserves raw value on skipped steps and clamps otherwise.
    assert model.quad_c_det is not None
    with torch.no_grad():
        model.quad_c_det.fill_(1.5)
    model.project_quad_c_det_(skip=torch.tensor(True))
    assert float(model.quad_c_det.item()) == pytest.approx(1.5)
    model.project_quad_c_det_(skip=torch.tensor(False))
    assert float(model.quad_c_det.item()) == pytest.approx(QUAD_C_DET_PROJ_MAX)
    with torch.no_grad():
        model.quad_c_det.fill_(-0.5)
    model.project_quad_c_det_(skip=torch.tensor(False))
    assert float(model.quad_c_det.item()) == pytest.approx(QUAD_C_DET_PROJ_MIN)


# ---------------------------------------------------------------------------
# 5. Async checkpoint writer stress/no-deadlock + CPU .clone() isolation
# ---------------------------------------------------------------------------


def test_async_ckpt_writer_stress_no_deadlock_and_cpu_clone_isolation(tmp_path: Path):
    live = torch.ones((4, 4), dtype=torch.float32)
    snap = train_mod._snapshot_payload_to_cpu({"w": live, "nested": [live]})
    live.add_(99.0)
    assert float(snap["w"][0, 0].item()) == pytest.approx(1.0)
    assert float(snap["nested"][0][0, 0].item()) == pytest.approx(1.0)
    assert snap["w"].data_ptr() != live.data_ptr()

    writer = train_mod._AsyncCheckpointWriter()
    for step in range(25):
        p = tmp_path / f"ckpt_step_{step}.pt"
        latest = tmp_path / "ckpt_latest.pt"
        best = tmp_path / "ckpt_best.pt"
        hardlinks = [latest, best] if step % 5 == 0 else [latest]
        writer.submit({"step": step, "w": torch.full((2, 2), float(step))}, p, hardlink_to=hardlinks)
    writer.join()

    loaded_latest = torch.load(tmp_path / "ckpt_latest.pt", map_location="cpu", weights_only=True)
    assert loaded_latest["step"] == 24
    loaded_best = torch.load(tmp_path / "ckpt_best.pt", map_location="cpu", weights_only=True)
    assert loaded_best["step"] == 20


# ---------------------------------------------------------------------------
# 6. Optimizer: sparse COO found_inf, Lazy Lion zero-row filter, resume compat
# ---------------------------------------------------------------------------


def test_muon_adamw_sparse_coo_found_inf_and_lazy_lion_zero_rows():
    # Sparse COO grad with MuonAdamW(row_sparse=True) + found_inf=0.0 and 1.0
    p_rs = torch.nn.Parameter(torch.ones(8, 4))
    opt_rs = optim.MuonAdamW(
        [{"params": [p_rs], "use_muon": False, "row_sparse": True, "lr": 1e-2, "weight_decay": 0.0}]
    )
    idx = torch.tensor([[1, 3]])
    vals = torch.tensor([[0.5, -0.5, 0.25, -0.25], [1.0, 1.0, 1.0, 1.0]])
    p_rs.grad = torch.sparse_coo_tensor(idx, vals, (8, 4)).coalesce()
    before = p_rs.detach().clone()
    opt_rs.step(found_inf=torch.tensor(1.0))
    assert torch.equal(p_rs.detach(), before)
    opt_rs.step(found_inf=torch.tensor(0.0))
    assert not torch.equal(p_rs.detach()[1], before[1])
    assert torch.equal(p_rs.detach()[0], before[0])

    # Lazy Lion sparse COO must skip explicit all-zero rows bit-exact.
    p_ll = torch.nn.Parameter(torch.ones(6, 4))
    st_ll: dict = {}
    # Seed non-zero momentum on row 2 so an unguarded zero-grad row would move by -lr*sign(beta1*m).
    st_ll["exp_avg"] = torch.zeros(6, 4, dtype=torch.bfloat16)
    st_ll["exp_avg"][2] = 1.0
    p_ll.grad = torch.sparse_coo_tensor(
        torch.tensor([[2, 4]]),
        torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5]]),
        (6, 4),
    ).coalesce()
    row2_before = p_ll.detach()[2].clone()
    m2_before = st_ll["exp_avg"][2].clone()
    sparse_adamw.row_sparse_lazy_lion_step_param(
        p_ll, st_ll, lr=1e-2, beta1=0.9, beta2=0.99, weight_decay=0.1
    )
    assert torch.equal(p_ll.detach()[2], row2_before)
    assert torch.equal(st_ll["exp_avg"][2], m2_before)
    assert not torch.equal(p_ll.detach()[4], torch.ones(4))


def test_adamw_build_optimizer_engram_lazy_lion_and_hybrid_polar_strict_resume():
    model, _ = _tiny_v4_model(max_seq_len=32, use_engram=True)
    opt = optim.build_optimizer(
        model,
        optimizer_name="adamw",
        lr=1e-3,
        engram_lazy_lion=True,
        engram_beta2=0.98,
    )
    assert isinstance(opt, optim.MuonAdamW)
    eng_groups = [g for g in opt.param_groups if g.get("name") == "engram_tables"]
    assert len(eng_groups) == 1
    assert eng_groups[0]["lazy_lion"] is True
    assert eng_groups[0]["lazy_lion_betas"][1] == pytest.approx(0.98)

    # strict_manifest=True must reject empty saved param_groups rather than silently wiping state.
    with pytest.raises(RuntimeError, match="empty param_groups"):
        optim.load_optimizer_state_compat(
            opt, {"param_groups": [], "state": {}}, model, strict_manifest=True
        )

    # use_hybrid_polar compatibility + exact resume preservation.
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt_hp = optim.MuonAdamW(
        [{"name": "hp", "params": [p], "use_hybrid_polar": True, "hpgm_center": True, "lr": 1e-2, "weight_decay": 0.0}]
    )
    p.grad = torch.randn(8, 8)
    opt_hp.step()
    saved_hp = opt_hp.state_dict()
    assert optim._state_compatible_with_group(
        next(iter(saved_hp["state"].values())), opt_hp.param_groups[0]
    )
    opt_hp2 = optim.MuonAdamW(
        [{"name": "hp", "params": [p], "use_hybrid_polar": True, "hpgm_center": True, "lr": 2e-2, "weight_decay": 0.0}]
    )
    status = optim.load_optimizer_state_compat(opt_hp2, saved_hp, model, strict_manifest=True)
    assert status == "exact"
    assert opt_hp2.param_groups[0]["lr"] == pytest.approx(2e-2)
    assert "momentum_buffer" in opt_hp2.state[p]


def test_config_engram_dim_v4_includes_1gram():
    cfg = ModelConfig(
        engram_version=4,
        engram_1gram=False,
        engram_d_head=16,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
    )
    assert cfg.engram_dim == (2 + 2 + 1) * 16


# ---------------------------------------------------------------------------
# 7. Data manifest val-first, logit shard guards, and offline resume validation
# ---------------------------------------------------------------------------


def test_data_manifest_val_first_and_extract_resume_guards(tmp_path: Path):
    # Create dummy .bin shards
    toks = np.arange(200, dtype=np.uint32)
    for name in ("train_00.bin", "val_00.bin", "dev_00.bin"):
        toks.tofile(tmp_path / name)

    # Schema B: omitted split with val stem + explicit "dev" split + duplicate entry in train
    manifest = {
        "shards": [
            {"path": "train_00.bin", "split": "train"},
            {"path": "val_00.bin"},
            {"path": "val_00.bin", "split": "train"},
            {"path": "dev_00.bin", "split": "dev"},
        ]
    }
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps(manifest), encoding="utf-8")
    sources, val_paths = data.discover_shards(str(mf))
    train_names = {p.name for s in sources for p in s.paths}
    val_names = {p.name for p in val_paths}
    assert train_names == {"train_00.bin"}
    assert val_names == {"val_00.bin", "dev_00.bin"}

    # extract_teacher_logits.discover_input_token_shards must parse manifest.json (not return it as binary)
    extracted_in = etl.discover_input_token_shards(mf)
    assert [p.name for p in extracted_in] == ["train_00.bin"]

    # Logit shard 3D topk_logprobs shape check
    N, T, K, V = 2, 8, 4, 64
    tokens = np.arange(N * (T + 1), dtype=np.int32).reshape(N, T + 1) % V
    ids = np.zeros((N, T, K), dtype=np.int32)
    bad_lp = np.zeros((T, N, K), dtype=np.float16)  # transposed!
    with pytest.raises(ValueError, match="topk_logprobs shape"):
        ls.write_logit_shard(
            tmp_path / "bad_shape.zst",
            tokens=tokens,
            topk_ids=ids,
            topk_logprobs=bad_lp,
            teacher="t",
            vocab_size=V,
            stride=1,
        )

    # Mixed logz_temperature in manifest.json must raise ValueError
    ldir = tmp_path / "logits"
    ldir.mkdir()
    good_lp = np.full((N, T, K), -2.0, dtype=np.float16)
    logz = np.zeros((N, T), dtype=np.float16)
    s0 = ldir / "shard_00.zst"
    s1 = ldir / "shard_01.zst"
    ls.write_logit_shard(
        s0, tokens=tokens, topk_ids=ids, topk_logprobs=good_lp,
        teacher="t", vocab_size=V, stride=1, topk_logz=logz,
    )
    ls.write_logit_shard(
        s1, tokens=tokens, topk_ids=ids, topk_logprobs=good_lp,
        teacher="t", vocab_size=V, stride=1, topk_logz=logz,
    )
    (ldir / "manifest.json").write_text(
        json.dumps(
            {
                "logz_temperature": 2.0,
                "shards": [
                    {"filename": "shard_00.zst", "has_logz": True, "logz_temperature": 1.0},
                    {"filename": "shard_01.zst", "has_logz": True, "logz_temperature": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Mixed logz_temperature"):
        ls._probe_manifest_logz_temperature(ldir)

    # Extraction manifest resume verifier catches logz_temperature mismatch & SHA-256 corruption.
    hdr0 = ls.read_logit_shard_header(s0)
    tracker_t1 = etl._LogitManifestTracker(
        ldir,
        teacher="t",
        quantization="bf16",
        vocab_size=V,
        seq_len=T,
        stride=1,
        top_k=K,
        gold_included=False,
        has_logz=True,
        logz_temperature=1.0,
        val_reserve_tokens=512,
    )
    tracker_t1.record_shard(s0, hdr0)
    ok_same, _ = tracker_t1.verify_resumed_shard(s0, hdr0)
    assert ok_same is True

    tracker_t2 = etl._LogitManifestTracker(
        ldir,
        teacher="t",
        quantization="bf16",
        vocab_size=V,
        seq_len=T,
        stride=1,
        top_k=K,
        gold_included=False,
        has_logz=True,
        logz_temperature=2.0,
    )
    ok_diff_t, reason_t = tracker_t2.verify_resumed_shard(s0, hdr0)
    assert ok_diff_t is False and "logz_temperature" in (reason_t or "")

    # Corrupt shard bytes on disk -> SHA-256 check fails!
    raw_bytes = bytearray(s0.read_bytes())
    raw_bytes[-1] ^= 0xFF
    s0.write_bytes(bytes(raw_bytes))
    ok_corrupt, reason_sha = tracker_t1.verify_resumed_shard(s0, hdr0)
    assert ok_corrupt is False and "sha256" in (reason_sha or "")


def test_ple_residual_backward_triton_branch_computes_dh_dw_db_parity(monkeypatch):
    """Exercise the Triton-eligible backward post-prologue branch on CPU via a fake prologue op."""
    import fused_ops

    def _cpu_prologue(dy2, h2, v2, gate_weight, gate_bias, gamma, needs_dv, needs_da):
        w_mm = gate_weight if gate_weight.dtype == h2.dtype else gate_weight.to(h2.dtype)
        a = torch.nn.functional.linear(
            h2.float(),
            w_mm.float(),
            gate_bias.float() if gate_bias is not None else None,
        )
        s = torch.sigmoid(a)
        g = dy2.float() * float(gamma)
        dv2 = (g * s).to(dtype=v2.dtype) if needs_dv else torch.empty((1,), dtype=v2.dtype)
        da2 = (g * v2.float() * s * (1.0 - s)) if needs_da else torch.empty((1,), dtype=torch.float32)
        return dv2, da2

    monkeypatch.setattr(fused_ops, "_ple_triton_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(fused_ops, "_fused_ple_residual_bwd_prologue_op", _cpu_prologue)

    for h_dtype, w_dtype in ((torch.float32, torch.float32), (torch.bfloat16, torch.float32)):
        torch.manual_seed(17)
        h_n = torch.randn(2, 5, 32, dtype=h_dtype, requires_grad=True)
        v = torch.randn(2, 5, 32, dtype=h_dtype, requires_grad=True)
        w = torch.randn(32, 32, dtype=w_dtype, requires_grad=True)
        b = torch.randn(32, dtype=w_dtype, requires_grad=True)
        go = torch.randn(2, 5, 32, dtype=h_dtype)

        y = fused_ops.fused_ple_residual(h_n, v, w, b, gamma=0.75)
        y.backward(go)
        grads_triton = (h_n.grad.clone(), v.grad.clone(), w.grad.clone(), b.grad.clone())

        h_ref = h_n.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)
        y_ref = fused_ops.ple_residual_ref(h_ref, v_ref, w_ref, b_ref, gamma=0.75)
        y_ref.backward(go)

        for gt, gr in zip(grads_triton, (h_ref.grad, v_ref.grad, w_ref.grad, b_ref.grad)):
            assert gt.dtype == gr.dtype
            assert torch.allclose(gt.float(), gr.float(), atol=1e-2 if h_dtype == torch.bfloat16 else 1e-5, rtol=1e-2)


def test_row_sparse_adamw_step_param_has_no_grad_decorator():
    """Direct calls to row_sparse_adamw_step_param must not attach autograd history."""
    import sparse_adamw as sa

    p = torch.nn.Parameter(torch.randn(8, 16))
    p.grad = torch.zeros_like(p)
    p.grad[2] = 0.5
    state: dict = {}
    sa.row_sparse_adamw_step_param(p, state, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0)
    assert p.grad_fn is None
    assert state["exp_avg"].grad_fn is None
    assert state["exp_avg_sq"].grad_fn is None
    assert int(state["row_step"][2].item()) == 1
    assert int(state["row_step"][0].item()) == 0


def test_extract_manifest_verify_resumed_shard_checks_val_reserve_tokens(tmp_path: Path):
    """Changing val_reserve_tokens on resume must reject shard 0 (preventing val/train overlap)."""
    import extract_teacher_logits as etl
    import logit_shards as ls

    V, T, K, N = 64, 8, 4, 2
    tokens = np.arange(N * (T + 1), dtype=np.int32).reshape(N, T + 1) % V
    ids = np.zeros((N, T, K), dtype=np.int32)
    lp = np.full((N, T, K), -2.0, dtype=np.float16)
    lz = np.zeros((N, T), dtype=np.float16)

    ldir = tmp_path / "logits"
    ldir.mkdir()
    s0 = ldir / "shard_00.logits.zst"
    s1 = ldir / "shard_01.logits.zst"
    for p in (s0, s1):
        ls.write_logit_shard(
            p, tokens=tokens, topk_ids=ids, topk_logprobs=lp,
            teacher="t", vocab_size=V, stride=1, topk_logz=lz,
        )
    hdr0 = ls.read_logit_shard_header(s0)
    hdr1 = ls.read_logit_shard_header(s1)

    # First run extracted with val_reserve_tokens=0.
    t_zero = etl._LogitManifestTracker(
        ldir, teacher="t", quantization="bf16", vocab_size=V, seq_len=T,
        stride=1, top_k=K, gold_included=False, has_logz=True,
        logz_temperature=1.0, val_reserve_tokens=0,
    )
    t_zero.record_shard(s0, hdr0, val_reserve_tokens=0)
    t_zero.record_shard(s1, hdr1, val_reserve_tokens=0)

    # Resuming with val_reserve_tokens=512 must reject shard 0 (and direct 2-arg call),
    # while allowing shard 1+ reuse since only shard 0 skips val reserve tokens.
    t_512 = etl._LogitManifestTracker(
        ldir, teacher="t", quantization="bf16", vocab_size=V, seq_len=T,
        stride=1, top_k=K, gold_included=False, has_logz=True,
        logz_temperature=1.0, val_reserve_tokens=512,
    )
    ok0_default, reason0 = t_512.verify_resumed_shard(s0, hdr0)
    assert ok0_default is False and "val_reserve_tokens" in (reason0 or "")
    ok0_idx, reason0_idx = t_512.verify_resumed_shard(s0, hdr0, shard_idx=0)
    assert ok0_idx is False and "val_reserve_tokens" in (reason0_idx or "")
    ok1_idx, _ = t_512.verify_resumed_shard(s1, hdr1, shard_idx=1)
    assert ok1_idx is True

    # Missing manifest with val_reserve_tokens > 0 must also fail closed on shard 0.
    (ldir / "manifest.json").unlink()
    t_nomani = etl._LogitManifestTracker(
        ldir, teacher="t", quantization="bf16", vocab_size=V, seq_len=T,
        stride=1, top_k=K, gold_included=False, has_logz=True,
        logz_temperature=1.0, val_reserve_tokens=512,
    )
    ok_nomani, reason_nomani = t_nomani.verify_resumed_shard(s0, hdr0, shard_idx=0)
    assert ok_nomani is False and "val_reserve_tokens" in (reason_nomani or "")

    # End-to-end extract_shards resume: changing skip_val_reserve_tokens regenerates shard 0
    # while reusing shard 1 without re-running the extractor on shard 1.
    in_dir = tmp_path / "in_tokens"
    in_dir.mkdir()
    out_dir = tmp_path / "out_logits"
    raw_toks = (np.arange(64, dtype=np.uint32) % V)
    in0 = in_dir / "shard_00.bin"
    in1 = in_dir / "shard_01.bin"
    raw_toks.tofile(in0)
    raw_toks.tofile(in1)

    class _DummyExtractor:
        quantization = "bf16"

        def extract_batch(
            self,
            input_ids,
            *,
            top_k=4,
            stride=1,
            target_ids=None,
            force_include_gold=False,
            return_logz=False,
            logz_temperature=1.0,
        ):
            bsz, seqlen = input_ids.shape
            b_ids = np.zeros((bsz, seqlen, top_k), dtype=np.int32)
            b_lp = np.full((bsz, seqlen, top_k), -2.0, dtype=np.float16)
            if return_logz:
                return b_ids, b_lp, np.zeros((bsz, seqlen), dtype=np.float16)
            return b_ids, b_lp

    res1 = etl.extract_shards(
        _DummyExtractor(),
        [in0, in1],
        out_dir,
        teacher="t",
        vocab_size=V,
        seq_len=T,
        batch_size=4,
        top_k=K,
        stride=1,
        resume=True,
        prefetch_shards=0,
        skip_val_reserve_tokens=0,
    )
    assert res1["written_shards"] == 2 and res1["skipped_shards"] == 0
    hdr0_run1 = ls.read_logit_shard_header(out_dir / "shard_00.logits.zst")

    res2 = etl.extract_shards(
        _DummyExtractor(),
        [in0, in1],
        out_dir,
        teacher="t",
        vocab_size=V,
        seq_len=T,
        batch_size=4,
        top_k=K,
        stride=1,
        resume=True,
        prefetch_shards=0,
        skip_val_reserve_tokens=18,
    )
    # Shard 0 must be regenerated with fewer tokens; shard 1 must be reused.
    assert res2["written_shards"] == 1 and res2["skipped_shards"] == 1
    hdr0_run2 = ls.read_logit_shard_header(out_dir / "shard_00.logits.zst")
    assert hdr0_run2.num_tokens < hdr0_run1.num_tokens
    manifest_after = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_after["val_reserve_tokens"] == 18


def test_offline_logit_shard_dataset_empty_shards_raises_and_interleaved_clears_prefetch_err(tmp_path: Path):
    """OfflineLogitShardDataset must not spin forever on empty shards; interleaved load_state_dict resets _prefetch_error."""
    import logit_shards as ls

    V, T, K = 32, 4, 2
    empty_dir = tmp_path / "empty_logits"
    empty_dir.mkdir()
    empty_hdr = ls.LogitShardHeader(
        magic=ls.MAGIC,
        version=ls.FORMAT_VERSION,
        teacher="t",
        vocab_size=V,
        top_k=K,
        stride=1,
        seq_len=T,
        num_seqs=0,
        num_tokens=0,
        num_logit_positions=0,
        flags=0,
    )
    (empty_dir / "shard_00.logits.zst").write_bytes(ls._zstd_compress_bytes(empty_hdr.pack()))
    ds = ls.OfflineLogitShardDataset(empty_dir, batch_size=2, seq_len=T, prefetch_batches=0)
    try:
        with pytest.raises(RuntimeError, match="0 sequences"):
            ds.next_batch()
    finally:
        ds.close()

    nonempty_dir = tmp_path / "nonempty_logits"
    nonempty_dir.mkdir()
    ls.write_logit_shard(
        nonempty_dir / "shard_00.logits.zst",
        tokens=np.arange(4 * (T + 1), dtype=np.int32).reshape(4, T + 1) % V,
        topk_ids=np.zeros((4, T, K), dtype=np.int32),
        topk_logprobs=np.full((4, T, K), -1.0, dtype=np.float16),
        teacher="t",
        vocab_size=V,
        stride=1,
    )
    stream = ls.InterleavedLogitShardStream(
        nonempty_dir, batch_size=2, seq_len=T, prefetch_batches=0, interleave_shards=1
    )
    try:
        snap = stream.state_dict()
        stream._prefetch_error = RuntimeError("stale error")
        stream.load_state_dict(snap)
        assert stream._prefetch_error is None
        batch = stream.next_batch()
        assert batch[0].shape == (2, T)
    finally:
        stream.close()
