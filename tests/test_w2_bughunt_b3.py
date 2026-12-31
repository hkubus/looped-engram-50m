"""Branch 3 (`fix/w2-bugs-model-opt`) regression tests for the W2 bug-hunt ledger
(`/root/memory/bots/researcher/kairo-w2-bughunt-24-2026-12-30.md`).

Covers every fix owned by this branch:
  - P0-4  chat.py CPU-offload wrapper forwards `eot_token_ids` (both orig_fn calls).
  - P1-10 optim.py `load_optimizer_state_compat` migrates legacy fused
    `qkv_gate_proj.weight` (split into qkv head + gate tail) and legacy
    `gate_proj.weight` -> `attn_gate_proj.weight`, in non-strict AND strict modes,
    without mutating the caller's saved payload.
  - P1-11 fused AdamW / row-sparse steps bump an explicit weight-mutation counter
    so `_quad_weight_h2` and the CUDAGraph runner's shared quad_h2 never go stale.
  - P1-12 `use_eot_doc_mask` works with dynamic KV caches (per-slot doc IDs tracked
    in `LoopedKVCache`) and raises an explicit error for unsupported cache modes.
  - P1-13 sparse_adamw validates/migrates stored `exp_avg_sq` dtype +
    `exp_avg_sq_scale` across `KOPT_ENGRAM_INT8_V` toggles; fails closed on corrupt
    state.
  - P1-26 non-fused AdamW `found_inf=1` fallback is an exact no-op (no weight
    decay, no state update, no step increment).
  - P2-37 sparse fallback clip fold matches the trainer's in-place `.grad.mul_`
    rounding and computes active rows from the clip-scaled grad.
  - P2-38 `KOPT_ROW_STEP_UINT16` row_step dtype survives resume (CUDA); CPU
    correctly normalizes to int64.
  - P2-39 `convert_state_dict_to_fused` handles pure Pass-2B fused weight+bias
    via an explicit `n_heads`.
  - P2-41 batched NS post-ops run in the update dtype (parity with per-matrix).
  - P2-42 transient `clip_coef` is scrubbed from param_groups after every step.
"""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn

import chat as chat_mod
import model as model_mod
import optim as optim_mod
import sparse_adamw as sparse_mod
from config import get_preset_config, looped_engram_50m_v4
from model import (
    LoopedKVCache,
    build_model,
    convert_state_dict_to_fused,
    quad_rbf_weight_h2,
)
from optim import MuonAdamW, build_optimizer, load_optimizer_state_compat
from sparse_adamw import row_sparse_adamw_step_param

_TINY_V4_CFG = dict(
    vocab_size=256,
    dim=64,
    d_emb=32,
    n_heads=4,
    n_kv_heads=2,
    d_ff=128,
    n_prelude_layers=1,
    n_core_layers=2,
    n_coda_layers=1,
    max_seq_len=64,
    engram_2gram_primes=(17, 19),
    engram_3gram_primes=(23, 29),
    engram_d_head=8,
    engram_dropout=0.0,
    engram_core_layer_idx=1,
    eot_token_id=7,
)

_EOT_A, _EOT_B = 7, 9


def _build_tiny_v4(**overrides):
    cfg = looped_engram_50m_v4(**{**_TINY_V4_CFG, **overrides})
    return build_model(cfg, load_canon_from_tokenizer=False)


def _strong_weights_(m: nn.Module) -> None:
    """Scale weights so cross-doc attention bleed is unmistakable."""
    with torch.no_grad():
        m.tok_emb.weight.mul_(50.0)
        for name, p in m.named_parameters():
            if "o_proj" in name or "qkv_proj" in name or "emb_proj" in name:
                p.mul_(5.0)
            elif "attn_gate_bias" in name:
                p.fill_(4.0)
            elif "delta_loop_scale" in name:
                p.fill_(1.5)


# ===========================================================================
# P0-4: chat.py Engram CPU-offload wrapper forwards eot_token_ids
# ===========================================================================


def test_p0_4_offload_wrapper_accepts_and_forwards_eot_token_ids():
    chat_mod._install_engram_cpu_offload_hook()
    assert getattr(model_mod, "_chat_engram_offload_wrapped", False)
    sig = inspect.signature(model_mod._engram_table_forward_with_cache)
    assert "eot_token_ids" in sig.parameters

    # both orig_fn call sites must forward the kwarg (same-device + offload paths)
    src = inspect.getsource(chat_mod._install_engram_cpu_offload_hook)
    assert src.count("eot_token_ids=eot_token_ids") >= 2, src

    # functional: call through the installed wrapper on a real v4 table
    from engram import EngramTableV4

    et = EngramTableV4(
        vocab_size=64,
        d_uni=8,
        d_head=8,
        primes_2gram=(17, 19),
        primes_3gram=(23, 29),
        eot_token_ids=(_EOT_A, _EOT_B),
        use_fused_ops=False,
    )
    ids = torch.tensor([[1, 2, _EOT_A, 3, _EOT_B, 4]])
    out = model_mod._engram_table_forward_with_cache(
        et, ids, cache=None, eot_token_ids=(_EOT_A, _EOT_B), valid_mask=None
    )
    ref = et(ids, eot_token_ids=(_EOT_A, _EOT_B), prev_canon=None, valid_mask=None)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref)


# ===========================================================================
# P1-10: legacy fused / unfused gate optimizer-state migration
# ===========================================================================


def _make_legacy_fused_sd(sd: dict) -> dict:
    """Pass-2B layout: fused qkv_gate_proj.weight + qkv_gate_proj.bias."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            gate_w = sd[prefix + "attn_gate_proj.weight"]
            out[prefix + "qkv_gate_proj.weight"] = torch.cat((v, gate_w), dim=0)
        elif k.endswith(".attn.attn_gate_proj.weight"):
            continue
        elif k.endswith(".attn.attn_gate_bias"):
            prefix = k[: -len("attn_gate_bias")]
            qkv_w = sd[prefix + "qkv_proj.weight"]
            out[prefix + "qkv_gate_proj.bias"] = torch.cat(
                (torch.zeros(qkv_w.shape[0], dtype=v.dtype), v), dim=0
            )
        else:
            out[k] = v
    return out


def _make_legacy_unfused_gate_sd(sd: dict) -> dict:
    """Older layout: separate qkv_proj.weight + gate_proj.weight + gate_proj.bias."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".attn.attn_gate_proj.weight"):
            prefix = k[: -len("attn_gate_proj.weight")]
            out[prefix + "gate_proj.weight"] = v
        elif k.endswith(".attn.attn_gate_bias"):
            prefix = k[: -len("attn_gate_bias")]
            out[prefix + "gate_proj.bias"] = v
        else:
            out[k] = v
    return out


def _build_saved_opt_sd(legacy_sd: dict):
    """Derive saved param groups + realistic per-bucket state via the partition."""
    buckets = optim_mod._partition_saved_param_names(legacy_sd, is_muon=True)
    saved_groups, saved_state = [], {}
    pid = 0
    for gname, items in buckets.items():
        pids = []
        for _pname, ptensor in items:
            pids.append(pid)
            if gname == "muon_2d":
                st = {"momentum_buffer": torch.randn_like(ptensor)}
            else:
                st = {
                    "exp_avg": torch.randn_like(ptensor),
                    "exp_avg_sq": torch.rand_like(ptensor),
                    "step": torch.tensor(3.0),
                }
            saved_state[pid] = st
            pid += 1
        saved_groups.append({"name": gname, "params": pids, "use_muon": gname == "muon_2d"})
    pid_of = {}
    for g in saved_groups:
        for p, (pname, _) in zip(g["params"], buckets[g["name"]]):
            pid_of[pname] = p
    return {"state": saved_state, "param_groups": saved_groups}, pid_of


def test_p1_10_legacy_fused_qkv_gate_resume_nonstrict_and_strict():
    torch.manual_seed(0)
    m = _build_tiny_v4()
    sd = m.state_dict()
    legacy_sd = _make_legacy_fused_sd(sd)
    saved_opt_sd, pid_of = _build_saved_opt_sd(legacy_sd)
    names = dict(m.named_parameters())

    fus_key = next(k for k in legacy_sd if k.endswith(".attn.qkv_gate_proj.weight"))
    prefix = fus_key[: -len("qkv_gate_proj.weight")]
    fus_mb = saved_opt_sd["state"][pid_of[fus_key]]["momentum_buffer"]
    qkv_rows = names[prefix + "qkv_proj.weight"].shape[0]
    nh = names[prefix + "attn_gate_proj.weight"].shape[0]
    assert fus_mb.shape[0] == qkv_rows + nh

    for strict in (False, True):
        opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
        res = load_optimizer_state_compat(
            opt, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=strict
        )
        assert res.startswith("fused_migrated"), res
        assert "reset=0" in res, res

        # qkv head rows of the fused momentum buffer are preserved exactly
        st_qkv = opt.state[names[prefix + "qkv_proj.weight"]]
        assert torch.equal(st_qkv["momentum_buffer"], fus_mb[:qkv_rows])
        # gate tail was Muon-routed legacy state; current routing is AdamW wd=0,
        # so the established precedent zero-inits the gate state (never drops it)
        st_gate = opt.state[names[prefix + "attn_gate_proj.weight"]]
        assert "exp_avg" in st_gate and "exp_avg_sq" in st_gate and "step" in st_gate
        assert torch.equal(st_gate["exp_avg"], torch.zeros_like(st_gate["exp_avg"]))
        # gate bias tail rows migrate from the fused legacy bias state
        leg_bias_st = saved_opt_sd["state"][pid_of[prefix + "qkv_gate_proj.bias"]]
        st_bias = opt.state[names[prefix + "attn_gate_bias"]]
        assert torch.equal(st_bias["exp_avg"], leg_bias_st["exp_avg"][-nh:])


def test_p1_10_legacy_unfused_gate_proj_resume_preserves_state():
    torch.manual_seed(0)
    m = _build_tiny_v4()
    legacy_sd = _make_legacy_unfused_gate_sd(m.state_dict())
    saved_opt_sd, pid_of = _build_saved_opt_sd(legacy_sd)
    names = dict(m.named_parameters())

    gkey = next(k for k in legacy_sd if k.endswith(".attn.gate_proj.weight"))
    prefix = gkey[: -len("gate_proj.weight")]
    gate_st = saved_opt_sd["state"][pid_of[gkey]]

    for strict in (False, True):
        opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
        res = load_optimizer_state_compat(
            opt, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=strict
        )
        assert res.startswith("fused_migrated"), res
        assert "reset=0" in res, res
        st_gate = opt.state[names[prefix + "attn_gate_proj.weight"]]
        assert torch.equal(st_gate["exp_avg"], gate_st["exp_avg"])
        assert torch.equal(st_gate["exp_avg_sq"], gate_st["exp_avg_sq"])
        assert float(st_gate["step"]) == 3.0


def test_p1_10_resume_does_not_mutate_saved_payload():
    """Reusing the same saved payload must give identical results (strict mode)."""
    torch.manual_seed(0)
    m = _build_tiny_v4()
    legacy_sd = _make_legacy_fused_sd(m.state_dict())
    saved_opt_sd, _pid_of = _build_saved_opt_sd(legacy_sd)
    snapshot = {
        pid: {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
        for pid, st in saved_opt_sd["state"].items()
    }
    for _ in range(2):
        opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
        res = load_optimizer_state_compat(
            opt, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=True
        )
        assert res.startswith("fused_migrated") and "reset=0" in res, res
    for pid, st in saved_opt_sd["state"].items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, snapshot[pid][k]), f"saved payload mutated at {pid}/{k}"


def test_p1_10_strict_still_fails_closed_on_incompatible_checkpoint():
    torch.manual_seed(0)
    m = _build_tiny_v4()
    other = _build_tiny_v4(dim=32, d_ff=64)  # different shapes
    legacy_sd = _make_legacy_fused_sd(other.state_dict())
    saved_opt_sd, _pid_of = _build_saved_opt_sd(legacy_sd)
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
    with pytest.raises(RuntimeError, match="Fail-closed"):
        load_optimizer_state_compat(
            opt, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=True
        )


# ===========================================================================
# P1-11: weight-mutation counter invalidates quad W_h2 caches
# ===========================================================================


def test_p1_11_fused_adamw_bumps_counter_and_invalidates_quad_cache():
    torch.manual_seed(0)
    m = _build_tiny_v4()
    m.eval()
    assert bool(getattr(m.cfg, "use_quad_rbf_head", False))
    w = m.tok_emb.weight
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)

    with torch.no_grad():
        h1 = m._quad_weight_h2(torch.float32)
        w.grad = torch.randn_like(w) * 0.01
        v_before = w._version
        # found_inf=0 forces the FUSED cpu adamw path (which does not bump _version)
        opt.step(found_inf=torch.tensor(0.0))
        assert w._version == v_before, "fused cpu adamw unexpectedly bumped _version"
        assert int(getattr(w, "_w_mut_counter", 0)) >= 1
        h2 = m._quad_weight_h2(torch.float32)
        fresh = quad_rbf_weight_h2(w, torch.float32)
        assert torch.equal(h2, fresh), "cached quad h2 is stale after fused adamw step"
        assert not torch.equal(h1, h2)


def test_p1_11_runner_shared_quad_h2_refreshes_on_counter():
    torch.manual_seed(0)
    m = _build_tiny_v4()
    m.eval()
    w = m.tok_emb.weight
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)

    # lightweight runner shell: only the attributes _sync_shared_quad_h2 touches
    runner = object.__new__(model_mod.CUDAGraphDecodeRunner)
    runner._raw_model = m
    runner._quad_proj_ok = True
    runner._shared_quad_h2 = {}

    buf1 = runner._sync_shared_quad_h2(torch.float32)
    assert buf1 is not None
    ptr1 = buf1.data_ptr()
    with torch.no_grad():
        w.grad = torch.randn_like(w) * 0.01
        opt.step(found_inf=torch.tensor(0.0))  # fused path: no _version bump
        buf2 = runner._sync_shared_quad_h2(torch.float32)
        assert buf2.data_ptr() == ptr1, "expected in-place buffer refresh"
        fresh = quad_rbf_weight_h2(w, torch.float32).detach()
        assert torch.equal(buf2, fresh), "runner quad_h2 stale after fused step"


def test_p1_11_sparse_steps_bump_counter_only_on_real_updates():
    p = nn.Parameter(torch.randn(6, 4))
    st: dict = {}
    p.grad = torch.randn(6, 4)
    row_sparse_adamw_step_param(
        p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
    )
    assert int(getattr(p, "_w_mut_counter", 0)) == 1

    # all-zero grad -> no active rows -> exact no-op, counter untouched
    p2 = nn.Parameter(torch.randn(6, 4))
    st2: dict = {}
    p2.grad = torch.zeros(6, 4)
    row_sparse_adamw_step_param(
        p2, st2, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
    )
    assert int(getattr(p2, "_w_mut_counter", 0)) == 0

    # lazy lion path bumps too
    p3 = nn.Parameter(torch.randn(6, 4))
    st3: dict = {}
    p3.grad = torch.randn(6, 4)
    sparse_mod.row_sparse_lazy_lion_step_param(
        p3, st3, lr=0.01, beta1=0.9, beta2=0.99, weight_decay=0.0
    )
    assert int(getattr(p3, "_w_mut_counter", 0)) == 1


# ===========================================================================
# P1-12: use_eot_doc_mask with KV caches
# ===========================================================================

_IDS_A = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, _EOT_B, 40, 41, 42, 43, 44, 45, 46, 47]])
_IDS_B = torch.tensor([[90, 91, 92, 93, 94, 95, 96, 97, _EOT_B, 40, 41, 42, 43, 44, 45, 46, 47]])


def _cached_decode_logits(m, ids, prefill_len=9):
    cache = LoopedKVCache()
    with torch.no_grad():
        m(ids[:, :prefill_len], use_cache=True, past_key_values=cache, return_logits=True)
        outs = []
        for pos in range(prefill_len, ids.shape[1]):
            o = m(
                ids[:, pos : pos + 1],
                use_cache=True,
                past_key_values=cache,
                return_logits=True,
            ).logits
            outs.append(o)
    return torch.cat(outs, dim=1), cache


def test_p1_12_cached_decode_zero_cross_doc_leak():
    torch.manual_seed(406)
    kw = dict(
        eot_token_ids=(_EOT_A, _EOT_B),
        default_num_loops=2,
        n_core_layers=2,
        n_prelude_layers=1,
        n_coda_layers=1,
    )
    m_doc = _build_tiny_v4(use_eot_doc_mask=True, **kw)
    m_cau = _build_tiny_v4(use_eot_doc_mask=False, **kw)
    _strong_weights_(m_doc)
    _strong_weights_(m_cau)
    with torch.no_grad():
        m_cau.load_state_dict(m_doc.state_dict())
    m_doc.eval()
    m_cau.eval()

    with torch.no_grad():
        ref_a = m_doc(_IDS_A, return_logits=True).logits[:, 9:]
        ref_b = m_doc(_IDS_B, return_logits=True).logits[:, 9:]
        assert (ref_a - ref_b).abs().max().item() == 0.0  # uncached sanity

        cdoc_a, cache_a = _cached_decode_logits(m_doc, _IDS_A)
        cdoc_b, _ = _cached_decode_logits(m_doc, _IDS_B)
        leak = (cdoc_a - cdoc_b).abs().max().item()
        assert leak == 0.0, f"cached decode leaks cross-doc attention: {leak}"

        # cached doc-masked decode matches the uncached doc-masked forward
        assert (cdoc_a - ref_a).abs().max().item() < 1e-3

        # control: without the doc mask the same cached decode DOES leak
        ccau_a, _ = _cached_decode_logits(m_cau, _IDS_A)
        ccau_b, _ = _cached_decode_logits(m_cau, _IDS_B)
        assert (ccau_a - ccau_b).abs().max().item() > 0.1

    # doc IDs were tracked per slot and the base advanced past the EOT
    assert cache_a.doc_ids is not None
    assert cache_a.doc_ids[0].tolist() == [0] * 9 + [1] * 8
    assert cache_a.doc_id_base[0].item() == 1


def test_p1_12_chunked_prefill_continues_doc_ids():
    torch.manual_seed(407)
    m = _build_tiny_v4(
        eot_token_ids=(_EOT_A, _EOT_B),
        use_eot_doc_mask=True,
        default_num_loops=2,
        n_core_layers=2,
        n_prelude_layers=1,
        n_coda_layers=1,
    )
    _strong_weights_(m)
    m.eval()
    with torch.no_grad():
        ref = m(_IDS_A, return_logits=True).logits
        cache = LoopedKVCache()
        # two prefill chunks (5 + 4) then token-by-token decode
        m(_IDS_A[:, :5], use_cache=True, past_key_values=cache, return_logits=True)
        out_chunk2 = m(
            _IDS_A[:, 5:9], use_cache=True, past_key_values=cache, return_logits=True
        ).logits
        outs = [out_chunk2]
        for pos in range(9, _IDS_A.shape[1]):
            outs.append(
                m(
                    _IDS_A[:, pos : pos + 1],
                    use_cache=True,
                    past_key_values=cache,
                    return_logits=True,
                ).logits
            )
        cached = torch.cat(outs, dim=1)
        # chunk-2 prefill logits (positions 5..8) and decode logits (9..16) both match
        assert (cached - ref[:, 5:]).abs().max().item() < 1e-3
        assert cache.doc_ids[0].tolist() == [0] * 9 + [1] * 8


def test_p1_12_static_cache_raises_explicit_error():
    torch.manual_seed(408)
    m = _build_tiny_v4(eot_token_ids=(_EOT_A, _EOT_B), use_eot_doc_mask=True)
    m.eval()
    cache = LoopedKVCache(static_capacity=32)
    with pytest.raises(RuntimeError, match="use_eot_doc_mask"):
        with torch.no_grad():
            m(_IDS_A[:, :5], use_cache=True, past_key_values=cache, return_logits=True)


def test_p1_12_cache_with_positions_but_no_doc_ids_fails_closed():
    torch.manual_seed(409)
    m = _build_tiny_v4(eot_token_ids=(_EOT_A, _EOT_B), use_eot_doc_mask=True)
    m.eval()
    cache = LoopedKVCache()
    cache.seq_len = 4  # positions exist but no doc IDs were recorded
    with pytest.raises(RuntimeError, match="no recorded document IDs"):
        with torch.no_grad():
            m(_IDS_A[:, :1], use_cache=True, past_key_values=cache, return_logits=True)


def test_p1_12_doc_ids_snapshot_rollback_roundtrip():
    cache = LoopedKVCache()
    # positions 0..3 with an EOT at position 1: doc ids [0, 0, 1, 1], next base 1
    cache.append_doc_ids(
        torch.tensor([[0, 0, 1, 1]], dtype=torch.int64),
        torch.tensor([[0, 1, 0, 0]], dtype=torch.bool),
    )
    assert cache.doc_id_base[0].item() == 1
    snap = cache.snapshot()
    # appending an EOT position advances the base to the next doc id
    cache.append_doc_ids(torch.tensor([[1]], dtype=torch.int64), torch.tensor([[1]]))
    assert cache.doc_ids.shape[1] == 5
    assert cache.doc_id_base[0].item() == 2
    cache.rollback(snap)
    assert cache.doc_ids[0].tolist() == [0, 0, 1, 1]
    assert cache.doc_id_base[0].item() == 1


def test_p1_12_plain_model_cached_doc_mask():
    torch.manual_seed(410)
    cfg = get_preset_config(
        "plain_50m",
        vocab_size=256,
        dim=64,
        d_emb=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        eot_token_id=_EOT_A,
        eot_token_ids=(_EOT_A, _EOT_B),
        use_eot_doc_mask=True,
    )
    m = build_model(cfg, load_canon_from_tokenizer=False)
    m.eval()
    _strong_weights_(m)
    with torch.no_grad():
        ref_a = m(_IDS_A, return_logits=True).logits[:, 9:]
        ref_b = m(_IDS_B, return_logits=True).logits[:, 9:]
        assert (ref_a - ref_b).abs().max().item() == 0.0
        cdoc_a, _ = _cached_decode_logits(m, _IDS_A)
        cdoc_b, _ = _cached_decode_logits(m, _IDS_B)
        leak = (cdoc_a - cdoc_b).abs().max().item()
        assert leak == 0.0, f"plain cached decode leaks cross-doc attention: {leak}"
        assert (cdoc_a - ref_a).abs().max().item() < 1e-3


# ===========================================================================
# P1-13: sparse_adamw exp_avg_sq dtype validation / int8 toggle migration
# ===========================================================================


def _mk_row_sparse_state(p, int8v: bool) -> dict:
    st = {"exp_avg": torch.zeros_like(p)}
    if int8v:
        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.int8)
        st["exp_avg_sq_scale"] = torch.ones(())
    else:
        st["exp_avg_sq"] = torch.zeros_like(p)
    st["row_step"] = torch.zeros((p.shape[0],), dtype=torch.int64)
    return st


def test_p1_13_fp32_state_resumed_with_int8_flag_migrates():
    p = nn.Parameter(torch.randn(6, 4))
    st = _mk_row_sparse_state(p, int8v=False)
    st["exp_avg_sq"] = torch.rand(6, 4) * 0.5
    p.grad = torch.randn(6, 4)
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        row_sparse_adamw_step_param(
            p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
        )
        assert st["exp_avg_sq"].dtype == torch.int8
        assert isinstance(st["exp_avg_sq_scale"], torch.Tensor)
        # a second step dispatches cleanly on the migrated state
        p.grad = torch.randn(6, 4)
        row_sparse_adamw_step_param(
            p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
        )
    finally:
        sparse_mod._ENGRAM_INT8_V = old


def test_p1_13_int8_state_resumed_without_flag_dequantizes():
    p = nn.Parameter(torch.randn(6, 4))
    st = _mk_row_sparse_state(p, int8v=True)
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        p.grad = torch.randn(6, 4)
        row_sparse_adamw_step_param(
            p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
        )
    finally:
        sparse_mod._ENGRAM_INT8_V = old
    assert st["exp_avg_sq"].dtype == torch.int8

    p.grad = torch.randn(6, 4)
    row_sparse_adamw_step_param(
        p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
    )
    assert st["exp_avg_sq"].dtype == torch.float32
    assert "exp_avg_sq_scale" not in st


def test_p1_13_corrupt_state_fails_closed():
    p = nn.Parameter(torch.randn(6, 4))
    st = _mk_row_sparse_state(p, int8v=True)
    del st["exp_avg_sq_scale"]
    p.grad = torch.randn(6, 4)
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        with pytest.raises(ValueError, match="exp_avg_sq_scale"):
            row_sparse_adamw_step_param(
                p, st, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
            )
    finally:
        sparse_mod._ENGRAM_INT8_V = old

    # missing exp_avg_sq entirely also fails closed (no silent fresh state)
    p2 = nn.Parameter(torch.randn(6, 4))
    st2 = {"exp_avg": torch.zeros_like(p2), "row_step": torch.zeros(6, dtype=torch.int64)}
    p2.grad = torch.randn(6, 4)
    with pytest.raises(ValueError, match="exp_avg_sq"):
        row_sparse_adamw_step_param(
            p2, st2, lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0
        )


# ===========================================================================
# P1-26: non-fused found_inf fallback is an exact no-op
# ===========================================================================


def _adamw_group_opt(p, dtype=torch.float32):
    return MuonAdamW(
        [
            {
                "params": [p],
                "lr": 0.1,
                "weight_decay": 0.01,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "use_muon": False,
            }
        ],
        lr=0.1,
    )


def test_p1_26_float64_nonfused_found_inf_exact_noop():
    p = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt = _adamw_group_opt(p)
    p.grad = torch.tensor([float("nan")], dtype=torch.float64)
    opt.step(found_inf=torch.tensor(1.0))
    st = opt.state.get(p, {})
    assert p.item() == 1.0, "weight decay moved the param on a skipped step"
    assert float(st.get("step", torch.tensor(0.0))) == 0.0, "step counter incremented"
    assert "exp_avg" not in st or torch.equal(st["exp_avg"], torch.zeros_like(st["exp_avg"]))

    # found_inf=0 steps normally afterwards
    p.grad = torch.tensor([1.0], dtype=torch.float64)
    opt.step(found_inf=torch.tensor(0.0))
    assert float(opt.state[p]["step"]) == 1.0
    assert p.item() != 1.0


def test_p1_26_matches_fused_float32_control():
    p = nn.Parameter(torch.tensor([1.0]))
    opt = _adamw_group_opt(p)
    p.grad = torch.tensor([float("nan")])
    opt.step(found_inf=torch.tensor(1.0))
    assert p.item() == 1.0
    assert float(opt.state[p]["step"]) == 0.0


# ===========================================================================
# P2-37: sparse fallback clip fold rounding + active rows on scaled grad
# ===========================================================================


def test_p2_37_clip_fold_matches_trainer_mul_rounding():
    # bf16 grad x fp32 coef: fold must equal in-place .grad.mul_(coef) exactly
    p = nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    st = {
        "exp_avg": torch.zeros(2, 3),
        "exp_avg_sq": torch.zeros(2, 3),
        "row_step": torch.zeros((2,), dtype=torch.int64),
    }
    g = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.bfloat16)
    coef = torch.tensor(0.3333333)
    ref = g.clone()
    ref.mul_(coef)  # the trainer's old pre-scaling semantics
    p.grad = g.clone()
    row_sparse_adamw_step_param(
        p, st, lr=0.0, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, clip_coef=coef
    )
    scaled_in_m = st["exp_avg"] / (1 - 0.9)
    assert torch.equal(scaled_in_m, ref.float()), "clip fold rounding differs from mul_"


def test_p2_37_active_rows_computed_from_scaled_grad():
    p = nn.Parameter(torch.zeros(4, 3))
    st = {
        "exp_avg": torch.zeros(4, 3),
        "exp_avg_sq": torch.zeros(4, 3),
        "row_step": torch.zeros((4,), dtype=torch.int64),
    }
    p.grad = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]
    )
    row_sparse_adamw_step_param(
        p,
        st,
        lr=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.0,
        clip_coef=torch.tensor(0.0),
    )
    # clip-scaled grad is all-zero: no row may update, no row_step may increment
    assert p.abs().sum().item() == 0.0
    assert st["row_step"].abs().sum().item() == 0.0
    assert st["exp_avg"].abs().sum().item() == 0.0


# ===========================================================================
# P2-38: row_step dtype on resume
# ===========================================================================


def test_p2_38_row_step_resume_dtype_cpu_normalizes_to_int64():
    p = nn.Parameter(torch.randn(4, 3))
    opt = MuonAdamW([{"params": [p], "lr": 1e-3}], lr=1e-3)
    sd = opt.state_dict()
    sd["state"] = {
        0: {
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
            "row_step": torch.tensor([0, 1, 2, 3], dtype=torch.uint16),
        }
    }
    sd["param_groups"][0]["params"] = [0]
    optim_mod._load_state_dict_preserving_row_step(opt, sd)
    st = opt.state[p]
    # CPU row-sparse kernels do not support uint16 index ops: int64 is correct here
    assert st["row_step"].dtype == torch.int64
    assert st["row_step"].tolist() == [0, 1, 2, 3]

    # even with the flag set, CPU keeps int64 (uint16 preserve is CUDA-only)
    old = sparse_mod._ROW_STEP_UINT16
    sparse_mod._ROW_STEP_UINT16 = True
    try:
        opt2 = MuonAdamW([{"params": [p], "lr": 1e-3}], lr=1e-3)
        optim_mod._load_state_dict_preserving_row_step(opt2, sd)
        assert opt2.state[p]["row_step"].dtype == torch.int64
    finally:
        sparse_mod._ROW_STEP_UINT16 = old

    # the CUDA uint16-preserve branch exists (exercised only on GPU hosts)
    src = inspect.getsource(optim_mod._load_state_dict_preserving_row_step)
    assert "_ROW_STEP_UINT16" in src and "torch.uint16" in src


# ===========================================================================
# P2-39: convert_state_dict_to_fused pure Pass-2B weight+bias
# ===========================================================================


def test_p2_39_pure_pass2b_fused_weight_plus_bias_converts_with_n_heads():
    d, qd, kvd, nh = 16, 16, 8, 4
    qkv_rows = qd + 2 * kvd
    sd = {
        "layers.0.attn.qkv_gate_proj.weight": torch.randn(qkv_rows + nh, d),
        "layers.0.attn.qkv_gate_proj.bias": torch.randn(qkv_rows + nh),
    }
    out = convert_state_dict_to_fused(sd, n_heads=nh)
    assert "layers.0.attn.qkv_gate_proj.weight" not in out
    assert out["layers.0.attn.qkv_proj.weight"].shape == (qkv_rows, d)
    assert out["layers.0.attn.attn_gate_proj.weight"].shape == (nh, d)
    assert out["layers.0.attn.attn_gate_bias"].shape == (nh,)
    assert torch.equal(
        out["layers.0.attn.qkv_proj.weight"], sd["layers.0.attn.qkv_gate_proj.weight"][:qkv_rows]
    )
    assert torch.equal(
        out["layers.0.attn.attn_gate_proj.weight"],
        sd["layers.0.attn.qkv_gate_proj.weight"][qkv_rows:],
    )
    assert torch.equal(
        out["layers.0.attn.attn_gate_bias"], sd["layers.0.attn.qkv_gate_proj.bias"][qkv_rows:]
    )

    # without n_heads and without attn_gate_bias it must NOT mis-split
    out2 = convert_state_dict_to_fused(sd)
    assert "layers.0.attn.qkv_gate_proj.weight" in out2

    # attn_gate_bias-based inference still works (backward compat)
    sd3 = dict(sd)
    sd3["layers.0.attn.attn_gate_bias"] = torch.ones(nh)
    out3 = convert_state_dict_to_fused(sd3)
    assert "layers.0.attn.qkv_proj.weight" in out3


# ===========================================================================
# P2-41: batched NS post-op dtype parity
# ===========================================================================


def test_p2_41_batched_ns_matches_per_matrix_on_cpu():
    torch.manual_seed(0)
    # (16, 32): small dim >= _NS_PAD_MIN and M <= N so both params share one
    # multi-item bucket and exercise the batched (n_items > 1) branch.
    p1 = nn.Parameter(torch.randn(16, 32))
    p2 = nn.Parameter(torch.randn(16, 32))

    g1 = torch.randn(16, 32)
    g2 = torch.randn(16, 32)
    results = []
    for batched in (True, False):
        q1 = nn.Parameter(p1.detach().clone())
        q2 = nn.Parameter(p2.detach().clone())
        opt = MuonAdamW(
            [
                {
                    "params": [q1, q2],
                    "lr": 0.01,
                    "use_muon": True,
                    "momentum": 0.95,
                    "weight_decay": 0.0,
                }
            ],
            lr=0.01,
            batched_ns=batched,
        )
        q1.grad = g1.clone()
        q2.grad = g2.clone()
        opt.step()
        results.append((q1.detach().clone(), q2.detach().clone()))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])

    # the post-NS cast back to the update dtype exists (CUDA bf16-stack path)
    src = inspect.getsource(MuonAdamW.step)
    assert "P2-41" in src and "ob = ob.to(dtype=update_dtype)" in src


# ===========================================================================
# P2-42: transient clip_coef scrubbed after step
# ===========================================================================


def test_p2_42_muonadamw_scrubs_clip_coef():
    p = nn.Parameter(torch.randn(4, 4))
    opt = MuonAdamW(
        [
            {
                "params": [p],
                "lr": 0.01,
                "weight_decay": 0.0,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "use_muon": False,
            }
        ],
        lr=0.01,
    )
    opt.param_groups[0]["clip_coef"] = torch.tensor(0.5)
    p.grad = torch.randn(4, 4)
    opt.step()
    assert "clip_coef" not in opt.param_groups[0]
    sd = opt.state_dict()
    assert all("clip_coef" not in g for g in sd["param_groups"])


def test_p2_42_row_sparse_adamw_scrubs_clip_coef():
    p = nn.Parameter(torch.randn(6, 4))
    opt = sparse_mod.RowSparseAdamW([p], lr=0.01)
    opt.param_groups[0]["clip_coef"] = torch.tensor(0.5)
    p.grad = torch.randn(6, 4)
    opt.step()
    assert "clip_coef" not in opt.param_groups[0]
    sd = opt.state_dict()
    assert all("clip_coef" not in g for g in sd["param_groups"])


# ===========================================================================
# r2 branch B (fix/w2-r2-trainers-model) regression tests
# Ledger: /root/memory/bots/researcher/kairo-w2-bughunt-r2-2026-12-31.md
#   P1-2  older-torch int8-v resume: dtype restore + float+scale dequant
#   P1-3  use_eot_doc_mask=True -> CUDAGraphDecodeRunner.is_model_compatible False
#   P2-19 LoopedKVCache.reset() clears doc_ids/doc_id_base
#   P2-20 use_eot_doc_mask=True with empty resolved EOT IDs fails loudly
#   P2-21 deserialized clip_coef stripped on optimizer state load
#   P2-22 gate-bias migration checks _state_compatible_with_group (strict fails closed)
#   P2-23 exp_avg presence/shape + scale shape/device/finiteness validated;
#         found_inf sparse skip does not mutate state representation
# ===========================================================================


def test_r2_p1_2_int8_dtype_restored_when_preserve_ctx_missing(monkeypatch):
    """Simulate older torch: no torch.optim.preserve_state_dtype_on_load, so
    load_state_dict casts int8 exp_avg_sq to the param dtype. The loader must
    restore dt == torch.int8 explicitly (P1-2 r2)."""
    p = nn.Parameter(torch.randn(4, 3))
    opt = MuonAdamW([{"params": [p], "lr": 1e-3}], lr=1e-3)
    sd = opt.state_dict()
    codes = torch.randint(-127, 128, (4, 3), dtype=torch.int8)
    sd["state"] = {
        0: {
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": codes.clone(),
            "exp_avg_sq_scale": torch.tensor(0.05),
        }
    }
    sd["param_groups"][0]["params"] = [0]
    monkeypatch.delattr(torch.optim, "preserve_state_dtype_on_load", raising=False)
    optim_mod._load_state_dict_preserving_row_step(opt, sd)
    st = opt.state[p]
    assert st["exp_avg_sq"].dtype == torch.int8
    assert torch.equal(st["exp_avg_sq"], codes)
    assert torch.isclose(st["exp_avg_sq_scale"], torch.tensor(0.05))


def test_r2_p1_2_float_plus_scale_dequantizes_with_int8v_off():
    """Older-torch cast leaves float codes + fp32 scale; with KOPT_ENGRAM_INT8_V
    off the validator must dequantize to true v, not treat codes as raw v."""
    p = nn.Parameter(torch.randn(6, 4))
    codes = torch.randint(-127, 128, (6, 4), dtype=torch.int8)
    scale = torch.tensor(0.25)
    # simulate the older-torch load_state_dict cast: int8 -> fp32, scale kept
    st = {
        "exp_avg": torch.zeros_like(p),
        "exp_avg_sq": codes.to(torch.float32),
        "exp_avg_sq_scale": scale.clone(),
        "row_step": torch.zeros(6, dtype=torch.int64),
    }
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = False
    try:
        sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
    finally:
        sparse_mod._ENGRAM_INT8_V = old
    expected_s = codes.to(torch.float32) * (scale / 127.0)
    expected_v = expected_s * expected_s
    assert st["exp_avg_sq"].dtype == torch.float32
    assert torch.allclose(st["exp_avg_sq"], expected_v, atol=1e-6)
    assert "exp_avg_sq_scale" not in st


def test_r2_p1_2_float_plus_scale_requantizes_with_int8v_on():
    """Same cast but int8-v ON at runtime: codes round back to int8 exactly."""
    p = nn.Parameter(torch.randn(6, 4))
    codes = torch.randint(-127, 128, (6, 4), dtype=torch.int8)
    scale = torch.tensor(0.25)
    st = {
        "exp_avg": torch.zeros_like(p),
        "exp_avg_sq": codes.to(torch.float32),
        "exp_avg_sq_scale": scale.clone(),
        "row_step": torch.zeros(6, dtype=torch.int64),
    }
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
    finally:
        sparse_mod._ENGRAM_INT8_V = old
    assert st["exp_avg_sq"].dtype == torch.int8
    assert torch.equal(st["exp_avg_sq"], codes)
    assert torch.isclose(st["exp_avg_sq_scale"], scale)


def test_r2_p1_3_eot_doc_mask_model_incompatible_with_cudagraph_runner():
    """use_eot_doc_mask=True must make is_model_compatible return False so
    chat.py/eval_reasoning.py fall back to the dynamic cache (P1-3 r2)."""
    m_ok = _build_tiny_v4()
    assert model_mod.CUDAGraphDecodeRunner.is_model_compatible(m_ok)
    m_eot = _build_tiny_v4(use_eot_doc_mask=True, eot_token_id=7)
    assert not model_mod.CUDAGraphDecodeRunner.is_model_compatible(m_eot)


def test_r2_p2_19_cache_reset_clears_doc_ids():
    cache = LoopedKVCache()
    ids = torch.zeros((1, 5), dtype=torch.int64)
    eot = torch.zeros((1, 5), dtype=torch.bool)
    eot[0, 2] = True
    cache.append_doc_ids(ids, eot)
    assert cache.doc_ids is not None and cache.doc_id_base is not None
    cache.reset()
    assert cache.doc_ids is None
    assert cache.doc_id_base is None
    # static caches clear them too
    sc = LoopedKVCache(static_capacity=16)
    sc.doc_ids = ids.clone()
    sc.doc_id_base = torch.zeros(1, dtype=torch.int64)
    sc.reset()
    assert sc.doc_ids is None and sc.doc_id_base is None


def test_r2_p2_20_eot_doc_mask_empty_ids_fail_loudly():
    # config construction rejects use_eot_doc_mask=True with no EOT IDs
    with pytest.raises(ValueError, match="use_eot_doc_mask"):
        looped_engram_50m_v4(**{**_TINY_V4_CFG, "use_eot_doc_mask": True, "eot_token_id": None})
    with pytest.raises(ValueError, match="use_eot_doc_mask"):
        looped_engram_50m_v4(
            **{**_TINY_V4_CFG, "use_eot_doc_mask": True, "eot_token_id": None, "eot_token_ids": ()}
        )
    # runtime guard: cfg mutated after construction still raises in forward
    m = _build_tiny_v4()
    m.cfg.use_eot_doc_mask = True
    m.cfg.eot_token_id = None
    m.cfg.eot_token_ids = None
    try:
        with pytest.raises(ValueError, match="resolved_eot_token_ids"):
            m(torch.randint(0, 256, (1, 8)))
    finally:
        m.cfg.use_eot_doc_mask = False
        m.cfg.eot_token_id = 7


def test_r2_p2_21_deserialized_clip_coef_stripped_on_load():
    p = nn.Parameter(torch.randn(4, 3))
    opt = MuonAdamW([{"params": [p], "lr": 1e-3}], lr=1e-3)
    sd = opt.state_dict()
    sd["state"] = {
        0: {
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
            "clip_coef": torch.tensor(0.5),  # stale transient from an old ckpt
        }
    }
    sd["param_groups"][0]["params"] = [0]
    sd["param_groups"][0]["clip_coef"] = torch.tensor(0.5)  # group-level too
    optim_mod._load_state_dict_preserving_row_step(opt, sd)
    assert "clip_coef" not in opt.state[p]
    assert all("clip_coef" not in g for g in opt.param_groups)


def test_r2_p2_22_gate_bias_migration_checks_group_compat():
    """A legacy gate_proj.bias state carrying momentum_buffer (Muon state) must
    not be installed into an AdamW-routed attn_gate_bias group; strict mode fails
    closed instead of keyerroring on the next step (P2-22 r2)."""
    torch.manual_seed(0)
    m = _build_tiny_v4()
    legacy_sd = _make_legacy_unfused_gate_sd(m.state_dict())
    saved_opt_sd, pid_of = _build_saved_opt_sd(legacy_sd)
    # corrupt the legacy gate bias state: give it a Muon momentum_buffer
    gb_key = next(k for k in legacy_sd if k.endswith(".attn.gate_proj.bias"))
    saved_opt_sd["state"][pid_of[gb_key]] = {
        "momentum_buffer": torch.randn_like(legacy_sd[gb_key])
    }
    names = dict(m.named_parameters())
    bias_param = names[gb_key[: -len("gate_proj.bias")] + "attn_gate_bias"]

    # non-strict: the incompatible state is NOT installed (reset, not matched)
    opt = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
    res = load_optimizer_state_compat(
        opt, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=False
    )
    assert res.startswith("fused_migrated"), res
    st_bias = opt.state.get(bias_param)
    assert st_bias is None or "momentum_buffer" not in st_bias

    # strict: fails closed
    opt2 = build_optimizer(m, optimizer_name="muon", lr=1e-3, muon_lr=2e-3)
    with pytest.raises(RuntimeError, match="Fail-closed"):
        load_optimizer_state_compat(
            opt2, saved_opt_sd, m, saved_model_sd=legacy_sd, strict_manifest=True
        )


def test_r2_p2_23_exp_avg_presence_and_shape_validated():
    p = nn.Parameter(torch.randn(6, 4))
    # missing exp_avg -> clear ValueError, not a bare KeyError later
    st = {"exp_avg_sq": torch.zeros_like(p), "row_step": torch.zeros(6, dtype=torch.int64)}
    with pytest.raises(ValueError, match="exp_avg"):
        sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
    # wrong exp_avg shape -> ValueError
    st2 = {
        "exp_avg": torch.zeros(3, 4),
        "exp_avg_sq": torch.zeros_like(p),
        "row_step": torch.zeros(6, dtype=torch.int64),
    }
    with pytest.raises(ValueError, match="exp_avg"):
        sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st2)


def test_r2_p2_23_scale_shape_device_finiteness_validated():
    p = nn.Parameter(torch.randn(6, 4))
    base = {
        "exp_avg": torch.zeros_like(p),
        "exp_avg_sq": torch.zeros_like(p, dtype=torch.int8),
        "row_step": torch.zeros(6, dtype=torch.int64),
    }
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        # non-scalar scale
        st = {**base, "exp_avg_sq_scale": torch.ones(2, 2)}
        with pytest.raises(ValueError, match="exp_avg_sq_scale"):
            sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
        # non-finite scale
        st = {**base, "exp_avg_sq_scale": torch.tensor(float("nan"))}
        with pytest.raises(ValueError, match="exp_avg_sq_scale"):
            sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
        st = {**base, "exp_avg_sq_scale": torch.tensor(float("inf"))}
        with pytest.raises(ValueError, match="exp_avg_sq_scale"):
            sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
        # valid scalar scale passes
        st = {**base, "exp_avg_sq_scale": torch.tensor(0.5)}
        sparse_mod._validate_and_migrate_exp_avg_sq_state_(p, st)
    finally:
        sparse_mod._ENGRAM_INT8_V = old


def test_r2_p2_23_found_inf_sparse_skip_does_not_migrate_state():
    """A found_inf=1 sparse-grad step must be an exact no-op: the validator /
    migration must not rewrite the state representation on a skipped step."""
    p = nn.Parameter(torch.randn(6, 4))
    # float state while int8-v is ON: would migrate if validation ran
    st = {
        "exp_avg": torch.zeros_like(p),
        "exp_avg_sq": torch.rand(6, 4),
        "row_step": torch.zeros(6, dtype=torch.int64),
    }
    snapshot = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
    grad = torch.zeros(6, 4).to_sparse_coo().coalesce()
    p.grad = grad
    old = sparse_mod._ENGRAM_INT8_V
    sparse_mod._ENGRAM_INT8_V = True
    try:
        row_sparse_adamw_step_param(
            p,
            st,
            lr=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.0,
            found_inf=torch.tensor(1.0),
        )
    finally:
        sparse_mod._ENGRAM_INT8_V = old
    for k, v in snapshot.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(st[k], v), f"state mutated on skipped step at {k}"
        else:
            assert st[k] == v
    assert "exp_avg_sq_scale" not in st
    assert st["exp_avg_sq"].dtype == torch.float32  # NOT migrated to int8
