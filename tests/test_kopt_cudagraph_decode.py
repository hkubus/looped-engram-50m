"""Unit tests for static-capacity LoopedKVCache and CUDAGraphDecodeRunner."""

from __future__ import annotations

from contextlib import nullcontext
import warnings

import pytest
import torch

import chat
import eval_reasoning as er
import train_grpo as grpo
from config import ModelConfig
from model import (
    CUDAGraphDecodeRunner,
    LoopedKVCache,
    bucket_decode_capacity,
    build_model,
)


def _make_model(
    *,
    variant: str = "looped_engram_50m",
    engram_version: int = 4,
    use_engram: bool = True,
    use_canon_ac: bool = True,
    use_quad_rbf_head: bool = True,
    use_gated_attn: bool = True,
    use_value_residual: bool = True,
    nope_layer_indices: tuple[int, ...] = (1,),
    eot_token_id: int = 3,
    max_seq_len: int = 64,
    use_fused_ops: bool = False,
    seed: int = 7,
) -> tuple[torch.nn.Module, ModelConfig]:
    torch.manual_seed(seed)
    is_looped = variant != "plain_50m"
    cfg = ModelConfig(
        variant=variant,
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=max_seq_len,
        is_looped=is_looped,
        n_layers=3,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        use_engram=use_engram if is_looped else False,
        engram_version=engram_version,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=1,
        use_canon_ac=use_canon_ac,
        use_quad_rbf_head=use_quad_rbf_head,
        use_gated_attn=use_gated_attn,
        use_value_residual=use_value_residual if is_looped else False,
        nope_layer_indices=nope_layer_indices,
        eot_token_id=eot_token_id,
        use_fused_ops=use_fused_ops,
    )
    model = build_model(cfg)
    # Give depthwise convs non-zero weights so EOT boundary masking is exercised.
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "dw_conv"):
                mod.dw_conv.weight.normal_(0.0, 0.2)
                if mod.dw_conv.bias is not None:
                    mod.dw_conv.bias.normal_(0.0, 0.1)
    model.eval()
    return model, cfg


class _TinyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(240, 10 + (ord(c) % 180)) for c in text] or [10]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok == "<|im_end|>":
            return 2
        if tok == "<|endoftext|>":
            return 3
        if tok == "<|im_start|>":
            return 4
        return -1


# ---------------------------------------------------------------------------
# 1. Exact numerical parity: static-capacity LoopedKVCache vs dynamic cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_loops", [4, 8])
@pytest.mark.parametrize("engram_version", [2, 4])
@torch.no_grad()
def test_static_kv_cache_parity_left_padded_eot_quad_rbf(
    batch_size: int, num_loops: int, engram_version: int
):
    model, _ = _make_model(
        variant="looped_engram_50m",
        engram_version=engram_version,
        use_canon_ac=True,
        use_quad_rbf_head=True,
        eot_token_id=3,
    )
    torch.manual_seed(101 + batch_size + num_loops + engram_version)
    prompt_len = 10
    prompt = torch.randint(5, 220, (batch_size, prompt_len))
    attn_mask = torch.ones((batch_size, prompt_len), dtype=torch.long)
    if batch_size == 3:
        # Distinct left-pad lengths per row + EOT tokens inside K-1 tail window.
        prompt[0, :4] = 3
        attn_mask[0, :4] = 0
        prompt[1, :1] = 3
        attn_mask[1, :1] = 0
        prompt[2, -2] = 3  # real EOT inside conv window
        prompt[0, -1] = 3  # real EOT at prompt tail
    else:
        prompt[0, -2] = 3

    c_dyn = LoopedKVCache(max_seq_len=64)
    c_stat = LoopedKVCache(static_capacity=32)

    o_dyn = model(
        prompt,
        num_loops=num_loops,
        past_key_values=c_dyn,
        use_cache=True,
        return_logits=True,
        return_final_hidden=True,
        attention_mask=attn_mask,
    )
    o_stat = model(
        prompt,
        num_loops=num_loops,
        past_key_values=c_stat,
        use_cache=True,
        return_logits=True,
        return_final_hidden=True,
        attention_mask=attn_mask,
    )
    assert (o_dyn.logits - o_stat.logits).abs().max().item() < 1e-5
    assert (o_dyn.final_hidden - o_stat.final_hidden).abs().max().item() < 1e-5
    assert o_dyn.final_quad_hidden is not None and o_stat.final_quad_hidden is not None
    assert (o_dyn.final_quad_hidden - o_stat.final_quad_hidden).abs().max().item() < 1e-5

    dyn_mask = attn_mask.clone()
    for step in range(6):
        nxt = torch.randint(5, 220, (batch_size, 1))
        if step == 1:
            nxt[0, 0] = 3  # EOT token mid-decode inside K-1 window
        if batch_size == 3:
            vm = torch.tensor(
                [[1], [0 if step >= 3 else 1], [1]],
                dtype=torch.long,
            )
        else:
            vm = torch.ones((1, 1), dtype=torch.long)
        dyn_mask = torch.cat([dyn_mask, vm], dim=1)

        o_dyn = model(
            nxt,
            num_loops=num_loops,
            past_key_values=c_dyn,
            use_cache=True,
            return_logits=True,
            return_final_hidden=True,
            attention_mask=dyn_mask,
        )
        o_stat = model(
            nxt,
            num_loops=num_loops,
            past_key_values=c_stat,
            use_cache=True,
            return_logits=True,
            return_final_hidden=True,
            attention_mask=vm,  # [B, 1] step validity mask, no torch.cat
        )
        assert (o_dyn.logits - o_stat.logits).abs().max().item() < 1e-5
        assert (o_dyn.final_hidden - o_stat.final_hidden).abs().max().item() < 1e-5
        assert (o_dyn.final_quad_hidden - o_stat.final_quad_hidden).abs().max().item() < 1e-5


@pytest.mark.parametrize("loopcd_mode", ["logits", "hidden", "hidden_ortho"])
@torch.no_grad()
def test_static_kv_cache_parity_loopcd_and_early_quad(loopcd_mode: str):
    model, _ = _make_model(
        variant="looped_engram_50m",
        engram_version=4,
        use_canon_ac=True,
        use_quad_rbf_head=True,
    )
    torch.manual_seed(202)
    B, P = 2, 8
    prompt = torch.randint(5, 220, (B, P))
    am = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    loopcd_kw = dict(
        num_loops=4,
        loopcd_mode=loopcd_mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.4,
        loopcd_beta=0.1 if loopcd_mode == "logits" else 0.0,
        loopcd_mask_plausibility=True,
    )

    c_dyn = LoopedKVCache(max_seq_len=64)
    c_stat = LoopedKVCache(static_capacity=32)

    o_dyn = model(
        prompt,
        past_key_values=c_dyn,
        use_cache=True,
        return_logits=False,
        return_final_hidden=True,
        attention_mask=am,
        **loopcd_kw,
    )
    o_stat = model(
        prompt,
        past_key_values=c_stat,
        use_cache=True,
        return_logits=False,
        return_final_hidden=True,
        attention_mask=am,
        **loopcd_kw,
    )
    assert (o_dyn.final_hidden - o_stat.final_hidden).abs().max().item() < 1e-5
    assert (o_dyn.final_quad_hidden - o_stat.final_quad_hidden).abs().max().item() < 1e-5
    if loopcd_mode == "logits":
        assert o_dyn.loopcd_early_hidden is not None and o_stat.loopcd_early_hidden is not None
        assert o_dyn.loopcd_early_quad is not None and o_stat.loopcd_early_quad is not None
        assert (o_dyn.loopcd_early_hidden - o_stat.loopcd_early_hidden).abs().max().item() < 1e-5
        assert (o_dyn.loopcd_early_quad - o_stat.loopcd_early_quad).abs().max().item() < 1e-5

    dyn_am = am.clone()
    for _ in range(4):
        nxt = torch.randint(5, 220, (B, 1))
        vm = torch.ones((B, 1), dtype=torch.long)
        dyn_am = torch.cat([dyn_am, vm], dim=1)
        o_dyn = model(
            nxt,
            past_key_values=c_dyn,
            use_cache=True,
            return_logits=False,
            return_final_hidden=True,
            attention_mask=dyn_am,
            **loopcd_kw,
        )
        o_stat = model(
            nxt,
            past_key_values=c_stat,
            use_cache=True,
            return_logits=False,
            return_final_hidden=True,
            attention_mask=vm,
            **loopcd_kw,
        )
        assert (o_dyn.final_hidden - o_stat.final_hidden).abs().max().item() < 1e-5
        assert (o_dyn.final_quad_hidden - o_stat.final_quad_hidden).abs().max().item() < 1e-5
        if loopcd_mode == "logits":
            assert (o_dyn.loopcd_early_hidden - o_stat.loopcd_early_hidden).abs().max().item() < 1e-5
            assert (o_dyn.loopcd_early_quad - o_stat.loopcd_early_quad).abs().max().item() < 1e-5


@torch.no_grad()
def test_static_kv_cache_plain_transformer_parity():
    model, _ = _make_model(variant="plain_50m", use_engram=False, use_canon_ac=True)
    torch.manual_seed(303)
    B, P = 2, 7
    prompt = torch.randint(5, 220, (B, P))
    am = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    c_dyn = LoopedKVCache(max_seq_len=64)
    c_stat = LoopedKVCache(static_capacity=32)

    o_dyn = model(prompt, past_key_values=c_dyn, use_cache=True, attention_mask=am)
    o_stat = model(prompt, past_key_values=c_stat, use_cache=True, attention_mask=am)
    assert (o_dyn.logits - o_stat.logits).abs().max().item() < 1e-5

    dyn_am = am.clone()
    for _ in range(4):
        nxt = torch.randint(5, 220, (B, 1))
        vm = torch.ones((B, 1), dtype=torch.long)
        dyn_am = torch.cat([dyn_am, vm], dim=1)
        o_dyn = model(nxt, past_key_values=c_dyn, use_cache=True, attention_mask=dyn_am)
        o_stat = model(nxt, past_key_values=c_stat, use_cache=True, attention_mask=vm)
        assert (o_dyn.logits - o_stat.logits).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 2. Zero .item() / D2H sync calls during static T=1 decode
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_zero_item_calls_during_static_t1_decode(monkeypatch):
    model, _ = _make_model(
        variant="looped_engram_50m",
        engram_version=4,
        use_canon_ac=True,
        use_quad_rbf_head=True,
    )
    B, P = 3, 8
    prompt = torch.randint(5, 200, (B, P))
    am = torch.ones((B, P), dtype=torch.long)
    am[0, :2] = 0

    # Prefill with static cache, then forbid Tensor.item() on T=1 decode steps.
    cache = LoopedKVCache(static_capacity=32)
    model(prompt, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=am)

    runner = CUDAGraphDecodeRunner(model, enabled=True, max_seq_len=64)
    runner.prefill(prompt, max_new_tokens=8, num_loops=4, attention_mask=am)

    def _forbid_item(self, *args, **kwargs):
        raise AssertionError("Tensor.item() D2H sync called during static T=1 decode!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

    for step in range(4):
        nxt = torch.randint(5, 200, (B, 1))
        vm = torch.tensor([[1], [0 if step == 2 else 1], [1]], dtype=torch.bool)
        # 1) Direct static LoopedKVCache T=1 decode with implicit pos_ids
        out_direct = model(
            nxt,
            num_loops=4,
            past_key_values=cache,
            use_cache=True,
            return_logits=True,
            attention_mask=vm,
        )
        assert out_direct.logits is not None
        # 2) Direct static LoopedKVCache T=1 decode with explicit device pos_ids
        pos_explicit = torch.full((B, 1), P + step, dtype=torch.long)
        # (Use runner for explicit position_ids path too.)
        out_runner = runner.decode_step(nxt, valid_mask=vm, position_ids=pos_explicit)
        assert out_runner.logits.shape == (B, model.cfg.vocab_size)


# ---------------------------------------------------------------------------
# 3. Pointer stability across decode steps, reset(), and snapshot/rollback
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_static_cache_pointer_stability_across_steps_and_reset():
    model, _ = _make_model(
        variant="looped_engram_50m",
        engram_version=2,  # exercises EngramGate conv_states + Canon-A/C conv_states
        use_canon_ac=True,
        use_quad_rbf_head=True,
        eot_token_id=3,
    )
    B = 2
    cache = LoopedKVCache().allocate_static(batch_size=B, max_seq_len=32, device="cpu")
    pos_buf = torch.zeros((1,), dtype=torch.long)
    cache.set_pos_tensor(pos_buf)

    p1 = torch.randint(4, 200, (B, 6))
    p1[0, :2] = 3
    am1 = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    model(p1, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=am1)

    kv_ptrs = {k: (v[0].data_ptr(), v[1].data_ptr()) for k, v in cache._kv_bufs.items()}
    conv_ptrs = {k: v.data_ptr() for k, v in cache.conv_states.items()}
    eot_ptrs = {k: v.data_ptr() for k, v in cache.conv_eot_states.items()}
    eh_ptr = cache.engram_canon_history.data_ptr()
    mask_ptr = cache.static_attn_mask.data_ptr()
    pos_ptr = cache.pos_tensor.data_ptr()
    assert kv_ptrs and conv_ptrs and eot_ptrs
    assert pos_ptr == pos_buf.data_ptr()

    # Decode 5 steps: every buffer pointer must stay invariant.
    for _ in range(5):
        nxt = torch.randint(3, 200, (B, 1))
        vm = torch.ones((B, 1), dtype=torch.bool)
        model(nxt, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=vm)
        for k, (kb, vb) in cache._kv_bufs.items():
            assert (kb.data_ptr(), vb.data_ptr()) == kv_ptrs[k]
        for k, t in cache.conv_states.items():
            assert t.data_ptr() == conv_ptrs[k]
        for k, t in cache.conv_eot_states.items():
            assert t.data_ptr() == eot_ptrs[k]
        assert cache.engram_canon_history.data_ptr() == eh_ptr
        assert cache.static_attn_mask.data_ptr() == mask_ptr
        assert cache.pos_tensor.data_ptr() == pos_ptr

    # Snapshot + decode + rollback must restore exact logits AND preserve pointers.
    snap = cache.snapshot()
    probe = torch.randint(4, 200, (B, 1))
    vm1 = torch.ones((B, 1), dtype=torch.bool)
    out_before = model(probe, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=vm1).logits.clone()
    cache.rollback(snap)
    out_after = model(probe, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=vm1).logits.clone()
    assert torch.allclose(out_before, out_after, atol=1e-6, rtol=1e-6)
    for k, (kb, vb) in cache._kv_bufs.items():
        assert (kb.data_ptr(), vb.data_ptr()) == kv_ptrs[k]
    for k, t in cache.conv_states.items():
        assert t.data_ptr() == conv_ptrs[k]
    assert cache.engram_canon_history.data_ptr() == eh_ptr

    # Reset + second chunk prefill + decode must also keep every pointer invariant
    # and match a brand-new dynamic cache.
    cache.reset()
    p2 = torch.randint(4, 200, (B, 8))
    p2[1, :3] = 3
    am2 = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long)
    c_dyn2 = LoopedKVCache(max_seq_len=64)
    o_stat2 = model(p2, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=am2)
    o_dyn2 = model(p2, num_loops=4, past_key_values=c_dyn2, use_cache=True, attention_mask=am2)
    assert (o_stat2.logits - o_dyn2.logits).abs().max().item() < 1e-5
    nxt2 = torch.randint(4, 200, (B, 1))
    o_stat2_d = model(nxt2, num_loops=4, past_key_values=cache, use_cache=True, attention_mask=vm1)
    o_dyn2_d = model(
        nxt2, num_loops=4, past_key_values=c_dyn2, use_cache=True,
        attention_mask=torch.cat([am2, torch.ones((B, 1), dtype=torch.long)], dim=1),
    )
    assert (o_stat2_d.logits - o_dyn2_d.logits).abs().max().item() < 1e-5
    for k, (kb, vb) in cache._kv_bufs.items():
        assert (kb.data_ptr(), vb.data_ptr()) == kv_ptrs[k]
    for k, t in cache.conv_states.items():
        assert t.data_ptr() == conv_ptrs[k]
    assert cache.engram_canon_history.data_ptr() == eh_ptr


# ---------------------------------------------------------------------------
# 4. CUDAGraphDecodeRunner bucketing, CPU fallback, weight refresh & quad H2
# ---------------------------------------------------------------------------


def test_bucket_decode_capacity_and_runner_keying():
    assert bucket_decode_capacity(30, max_seq_len=2048) == 128
    assert bucket_decode_capacity(128, max_seq_len=2048) == 128
    assert bucket_decode_capacity(129, max_seq_len=2048) == 256
    assert bucket_decode_capacity(400, max_seq_len=2048) == 512
    assert bucket_decode_capacity(600, max_seq_len=2048) == 768
    assert bucket_decode_capacity(1900, max_seq_len=2048) == 2048
    assert bucket_decode_capacity(20, max_seq_len=64) == 64

    model, _ = _make_model(max_seq_len=256)
    runner = CUDAGraphDecodeRunner(model, enabled=True, max_seq_len=256)

    # Two chunks with different prompt lengths inside the same 128 bucket reuse 1 entry.
    p_a = torch.randint(5, 200, (2, 10))
    p_b = torch.randint(5, 200, (2, 25))
    runner.prefill(p_a, max_new_tokens=16, num_loops=4)
    assert runner.num_entries == 1
    entry_a = runner._active_entry
    runner.prefill(p_b, max_new_tokens=16, num_loops=4)
    assert runner.num_entries == 1
    assert runner._active_entry is entry_a

    # Changing num_loops, batch size, or loopcd_enabled allocates distinct keys.
    runner.prefill(p_b, max_new_tokens=16, num_loops=6)
    assert runner.num_entries == 2
    runner.prefill(torch.randint(5, 200, (3, 10)), max_new_tokens=16, num_loops=4)
    assert runner.num_entries == 3
    runner.prefill(
        p_b,
        max_new_tokens=16,
        num_loops=4,
        loopcd_mode="logits",
        loopcd_early_loop=2,
        loopcd_alpha=0.3,
    )
    assert runner.num_entries == 4


@torch.no_grad()
def test_runner_weight_update_and_quad_weight_h2_staleness_safety():
    model, _ = _make_model(use_quad_rbf_head=True, use_canon_ac=True)
    runner = CUDAGraphDecodeRunner(model, enabled=True, max_seq_len=64)

    B, P = 2, 7
    prompt = torch.randint(5, 200, (B, P))
    tok1 = torch.randint(5, 200, (B, 1))
    tok2 = torch.randint(5, 200, (B, 1))

    # Step 1 before optimizer update.
    runner.prefill(prompt, max_new_tokens=8, num_loops=4)
    entry = runner._active_entry
    assert entry is not None and entry.quad_w_h2_buf is not None
    w_h2_ptr = entry.quad_w_h2_buf.data_ptr()
    out_before = runner.decode_step(tok1).logits.clone()

    # Simulate an in-place optimizer step updating tok_emb.weight, quad_c_det, and backbone weights.
    model.tok_emb.weight.add_(0.25)
    assert model.quad_c_det is not None
    model.quad_c_det.add_(0.15)
    model.emb_proj_out_quad.weight.add_(0.05)

    # sync_weights() must NOT invalidate graphs (pointers unchanged) and MUST refresh quad_w_h2_buf in-place!
    invalidated = runner.sync_weights()
    assert invalidated is False
    assert entry.quad_w_h2_buf.data_ptr() == w_h2_ptr

    # Verify next chunk matches a fresh eager forward with the updated weights (zero staleness!).
    runner.prefill(prompt, max_new_tokens=8, num_loops=4)
    out_runner_1 = runner.decode_step(tok1).logits.clone()
    out_runner_2 = runner.decode_step(tok2).logits.clone()
    assert (out_runner_1 - out_before).abs().max().item() > 1e-2

    c_dyn = LoopedKVCache(max_seq_len=64)
    model(prompt, num_loops=4, past_key_values=c_dyn, use_cache=True)
    ref_1 = model(tok1, num_loops=4, past_key_values=c_dyn, use_cache=True).logits[:, -1, :]
    ref_2 = model(tok2, num_loops=4, past_key_values=c_dyn, use_cache=True).logits[:, -1, :]
    assert (out_runner_1 - ref_1).abs().max().item() < 1e-5
    assert (out_runner_2 - ref_2).abs().max().item() < 1e-5

    # Replacing a parameter tensor object (changing data_ptr) must invalidate entries cleanly.
    model.tok_emb.weight = torch.nn.Parameter(model.tok_emb.weight.detach().clone() + 0.05)
    assert runner.sync_weights() is True
    assert runner.num_entries == 0


@torch.no_grad()
def test_runner_capture_runtime_error_falls_back_cleanly(monkeypatch):
    model, _ = _make_model(use_quad_rbf_head=True, use_canon_ac=True)
    runner = CUDAGraphDecodeRunner(model, enabled=True, max_seq_len=64)

    # Simulate a CUDA capture failure to verify one-time warning + clean state restore + eager parity.
    monkeypatch.setattr(runner, "_can_capture_cuda_graph", lambda: True)

    def _boom_stream(*args, **kwargs):
        raise RuntimeError("simulated CUDA graph capture error")

    monkeypatch.setattr(torch.cuda, "Stream", _boom_stream)

    B, P = 2, 6
    prompt = torch.randint(5, 200, (B, P))
    tok1 = torch.randint(5, 200, (B, 1))
    tok2 = torch.randint(5, 200, (B, 1))

    c_dyn = LoopedKVCache(max_seq_len=64)
    ref0 = model(prompt, num_loops=4, past_key_values=c_dyn, use_cache=True).logits[:, -1, :]
    ref1 = model(tok1, num_loops=4, past_key_values=c_dyn, use_cache=True).logits[:, -1, :]
    ref2 = model(tok2, num_loops=4, past_key_values=c_dyn, use_cache=True).logits[:, -1, :]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out0 = runner.prefill(prompt, max_new_tokens=6, num_loops=4).logits.clone()
        out1 = runner.decode_step(tok1).logits.clone()
        out2 = runner.decode_step(tok2).logits.clone()

    assert len([w for w in caught if "CUDAGraphDecodeRunner" in str(w.message)]) == 1
    assert runner._active_entry is not None
    assert runner._active_entry.capture_failed is True
    assert (out0 - ref0).abs().max().item() < 1e-5
    assert (out1 - ref1).abs().max().item() < 1e-5
    assert (out2 - ref2).abs().max().item() < 1e-5


def test_runner_detects_offloaded_engram_device():
    model, _ = _make_model(use_engram=True)
    runner = CUDAGraphDecodeRunner(
        model, enabled=True, device=torch.device("meta"), max_seq_len=64
    )
    assert runner._engram_on_same_device() is False
    assert runner._can_capture_cuda_graph() is False


# ---------------------------------------------------------------------------
# 5. CLI flags and eager/static runner integration in train_grpo, eval_reasoning, chat
# ---------------------------------------------------------------------------


def test_cli_cudagraph_decode_flags():
    grpo_def = grpo.parse_args([])
    assert grpo_def.cudagraph_decode is True
    assert grpo.parse_args(["--no-cudagraph-decode"]).cudagraph_decode is False
    assert grpo.parse_args(["--cudagraph-decode"]).cudagraph_decode is True

    er_def = er.parse_args([])
    assert er_def.cudagraph_decode is True
    assert er.parse_args(["--no-cudagraph-decode"]).cudagraph_decode is False
    assert er.parse_args(["--cudagraph-decode"]).cudagraph_decode is True

    chat_def = chat.parse_args(["-c", "dummy.pt"])
    assert chat_def.cudagraph_decode is True
    assert chat.parse_args(["-c", "dummy.pt", "--no-cudagraph-decode"]).cudagraph_decode is False
    assert chat.parse_args(["-c", "dummy.pt", "--cudagraph-decode"]).cudagraph_decode is True


@torch.no_grad()
def test_train_grpo_rollout_parity_with_decode_runner():
    model, _ = _make_model(use_quad_rbf_head=True, use_canon_ac=True)
    tok = _TinyTokenizer()
    prompts = [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24, 25, 26], [30, 31, 32, 33]]

    # Greedy (temperature=0.0) parity with left-padding and return_logprobs=True.
    eager_toks, eager_lps = grpo.generate_rollouts_batch(
        model,
        tok,
        prompts,
        max_new_tokens=6,
        max_seq_len=64,
        num_loops=4,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
        return_logprobs=True,
        allow_left_pad=True,
        cudagraph_decode=False,
    )
    runner = CUDAGraphDecodeRunner(model, enabled=False, max_seq_len=64)
    runner_toks, runner_lps = grpo.generate_rollouts_batch(
        model,
        tok,
        prompts,
        max_new_tokens=6,
        max_seq_len=64,
        num_loops=4,
        temperature=0.0,
        top_p=1.0,
        device=torch.device("cpu"),
        return_logprobs=True,
        allow_left_pad=True,
        cudagraph_decode=True,
        decode_runner=runner,
    )
    assert runner_toks == eager_toks
    for lp_e, lp_r in zip(eager_lps, runner_lps):
        assert torch.allclose(lp_e, lp_r, atol=1e-5, rtol=1e-5)

    # Stochastic sampling runs OUTSIDE the runner: distinct seeds yield distinct samples.
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(22)
    s1 = grpo.generate_rollouts_batch(
        model, tok, [prompts[0], prompts[0]], max_new_tokens=6, max_seq_len=64,
        num_loops=4, temperature=1.0, top_p=0.95, generator=g1, decode_runner=runner,
    )
    s2 = grpo.generate_rollouts_batch(
        model, tok, [prompts[0], prompts[0]], max_new_tokens=6, max_seq_len=64,
        num_loops=4, temperature=1.0, top_p=0.95, generator=g2, decode_runner=runner,
    )
    assert s1 != s2


@pytest.mark.parametrize("loopcd_mode,loopcd_adaptive", [("none", False), ("logits", False), ("logits", True)])
@torch.no_grad()
def test_eval_reasoning_parity_with_decode_runner(loopcd_mode: str, loopcd_adaptive: bool):
    model, _ = _make_model(use_quad_rbf_head=True, use_canon_ac=True)
    tok = _TinyTokenizer()
    prompts = [[12, 13, 14, 15], [20, 21, 22, 23, 24, 25, 26]]

    common_kw = dict(
        model=model,
        tokenizer=tok,
        prompt_id_list=prompts,
        max_new_tokens=6,
        max_think_tokens=0,
        max_seq_len=64,
        num_loops=4,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
        loopcd_mode=loopcd_mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.4 if loopcd_mode != "none" else 0.0,
        loopcd_beta=0.1 if loopcd_mode == "logits" else 0.0,
        loopcd_adaptive=loopcd_adaptive,
        temperature=0.0,
        allow_left_pad=True,
    )
    eager_texts = er._generate_custom_exact_batch(**common_kw, cudagraph_decode=False)
    runner = CUDAGraphDecodeRunner(model, enabled=False, max_seq_len=64)
    runner_texts = er._generate_custom_exact_batch(
        **common_kw, cudagraph_decode=True, decode_runner=runner
    )
    assert runner_texts == eager_texts


@pytest.mark.parametrize("loopcd_mode", ["none", "logits"])
@torch.no_grad()
def test_chat_stream_generate_parity_with_decode_runner(loopcd_mode: str):
    model, cfg = _make_model(use_quad_rbf_head=True, use_canon_ac=True)
    tok = _TinyTokenizer()
    prompt_ids = [10, 15, 20, 25, 30]

    gen_eager = chat.GenerationConfig(
        temperature=0.0,
        repetition_penalty=1.0,
        max_new_tokens=6,
        num_loops=4,
        loopcd_mode=loopcd_mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.3 if loopcd_mode != "none" else 0.0,
        loopcd_beta=0.1 if loopcd_mode == "logits" else 0.0,
        cudagraph_decode=False,
    )
    gen_runner = chat.GenerationConfig(
        temperature=0.0,
        repetition_penalty=1.0,
        max_new_tokens=6,
        num_loops=4,
        loopcd_mode=loopcd_mode,
        loopcd_early_loop=2,
        loopcd_alpha=0.3 if loopcd_mode != "none" else 0.0,
        loopcd_beta=0.1 if loopcd_mode == "logits" else 0.0,
        cudagraph_decode=True,
    )

    eager_txt = "".join(
        chat.stream_generate(model, tok, prompt_ids, gen_eager, cfg, torch.device("cpu"), torch.float32)
    )
    runner = CUDAGraphDecodeRunner(model, enabled=False, dtype=torch.float32, max_seq_len=cfg.max_seq_len)
    runner_txt = "".join(
        chat.stream_generate(
            model,
            tok,
            prompt_ids,
            gen_runner,
            cfg,
            torch.device("cpu"),
            torch.float32,
            decode_runner=runner,
        )
    )
    assert runner_txt == eager_txt

    # Second turn reuses the same runner entry cleanly.
    prompt_ids_2 = [10, 15, 20, 25, 30, 35, 40]
    eager_txt_2 = "".join(
        chat.stream_generate(model, tok, prompt_ids_2, gen_eager, cfg, torch.device("cpu"), torch.float32)
    )
    runner_txt_2 = "".join(
        chat.stream_generate(
            model,
            tok,
            prompt_ids_2,
            gen_runner,
            cfg,
            torch.device("cpu"),
            torch.float32,
            decode_runner=runner,
        )
    )
    assert runner_txt_2 == eager_txt_2
    assert runner.num_entries == 1


# ---------------------------------------------------------------------------
# 6. CUDA-gated real torch.cuda.CUDAGraph capture + replay parity test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch_size", [1, 3])
@torch.no_grad()
def test_cuda_graph_real_capture_replay_and_weight_update_parity(batch_size: int):
    device = torch.device("cuda")
    model, _ = _make_model(
        variant="looped_engram_50m",
        engram_version=4,
        use_canon_ac=True,
        use_quad_rbf_head=True,
        eot_token_id=3,
        max_seq_len=128,
        use_fused_ops=True,
    )
    model = model.to(device=device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    runner = CUDAGraphDecodeRunner(
        model, enabled=True, dtype=amp_dtype, device=device, max_seq_len=128
    )

    def _run_and_compare(prompt: torch.Tensor, am: torch.Tensor, steps_toks: list[torch.Tensor]):
        c_dyn = LoopedKVCache(max_seq_len=128)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, cache_enabled=False):
            o_dyn = model(prompt, num_loops=4, past_key_values=c_dyn, use_cache=True, attention_mask=am)
        o_ref_0 = o_dyn.logits[:, -1, :].float()
        o_gr_0 = runner.prefill(prompt, max_new_tokens=len(steps_toks) + 1, num_loops=4, attention_mask=am).logits.float()
        assert (o_ref_0 - o_gr_0).abs().max().item() < 5e-2

        dyn_am = am.clone()
        for step_i, nxt in enumerate(steps_toks):
            vm = torch.ones((batch_size, 1), dtype=torch.long, device=device)
            if batch_size == 3 and step_i >= 2:
                vm[1, 0] = 0
            dyn_am = torch.cat([dyn_am, vm], dim=1)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, cache_enabled=False):
                o_dyn = model(nxt, num_loops=4, past_key_values=c_dyn, use_cache=True, attention_mask=dyn_am)
            o_ref = o_dyn.logits[:, -1, :].float()
            o_gr = runner.decode_step(nxt, valid_mask=vm).logits.float()
            assert (o_ref - o_gr).abs().max().item() < 5e-2

    torch.manual_seed(909 + batch_size)
    prompt1 = torch.randint(5, 200, (batch_size, 9), device=device)
    am1 = torch.ones((batch_size, 9), dtype=torch.long, device=device)
    if batch_size == 3:
        prompt1[0, :3] = 3
        am1[0, :3] = 0
        prompt1[2, -1] = 3
    toks1 = [torch.randint(3, 200, (batch_size, 1), device=device) for _ in range(5)]

    _run_and_compare(prompt1, am1, toks1)
    assert runner._active_entry is not None
    assert runner._active_entry.captured is True
    assert runner._active_entry.capture_failed is False

    # Simulate an in-place optimizer step (including tok_emb.weight -> Quad-RBF W_h2 refresh)
    # and replay the SAME captured graph on a new prompt length inside the same bucket!
    model.tok_emb.weight.add_(0.2)
    assert model.quad_c_det is not None
    model.quad_c_det.add_(0.1)
    assert runner.sync_weights() is False

    prompt2 = torch.randint(5, 200, (batch_size, 13), device=device)
    am2 = torch.ones((batch_size, 13), dtype=torch.long, device=device)
    if batch_size == 3:
        prompt2[1, :4] = 3
        am2[1, :4] = 0
    toks2 = [torch.randint(3, 200, (batch_size, 1), device=device) for _ in range(5)]
    _run_and_compare(prompt2, am2, toks2)
    assert runner.num_entries == 1
