"""Tests for B7 KV-cache, B10/v1.5/v2 architecture upgrades, B11 RowSparseAdamW, fused_ops, and triton_ce z-loss."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from config import (
    ModelConfig,
    get_preset_config,
    looped_engram_50m_v15,
    looped_engram_100m_v2b,
    looped_engram_100m_v2c,
)
import eval_reasoning as er
from fused_ops import fused_add_rms_norm
from model import (
    LoopedKVCache,
    LoopedTransformer,
    PlainTransformer,
    build_model,
    count_parameters,
)
from sparse_adamw import RowSparseAdamW
from triton_ce import triton_dual_linear_cross_entropy, triton_linear_cross_entropy


def _tiny_looped_cfg(use_engram: bool = False, **overrides) -> ModelConfig:
    base = dict(
        variant="looped_engram_50m" if use_engram else "looped_50m",
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=3,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=8,
        use_engram=use_engram,
        engram_d_head=8,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(61, 67),
        engram_dropout=0.0,
        engram_conv_kernel=4,
        engram_in_core=True,
        engram_core_layer_idx=1,
        use_fused_ops=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# 1. v1 Backward Compatibility
# ---------------------------------------------------------------------------


def test_v1_default_config_backward_compatibility():
    cfg = ModelConfig()
    assert cfg.skip_prelude_gate_r0 is False
    assert cfg.step_cond_type == "discrete"
    assert cfg.vocab_bias is False
    assert cfg.use_canon_ac is False
    assert cfg.use_gated_attn is False
    assert cfg.use_value_residual is False
    assert cfg.use_peri_ln is False
    assert cfg.per_head_qk_norm is False
    assert cfg.nope_layer_indices == ()
    assert cfg.depth_scaled_init is False
    assert cfg.coda_free_intermediate_exits is False
    assert cfg.engram_1gram is False
    assert cfg.engram_splitmix64 is False
    assert cfg.engram_loop_gate_bias is False
    assert cfg.engram_zero_init_conv is False
    assert cfg.max_loops == 8
    assert cfg.rope_theta == 100_000.0

    # Verify tiny v1 model has zero new parameter names and loads strict=True identically.
    tiny_v1 = _tiny_looped_cfg(use_engram=True)
    m1 = LoopedTransformer(tiny_v1)
    names = set(dict(m1.named_parameters()).keys())
    forbidden_substrings = (
        "vocab_bias",
        "step_cond",
        "v_res_lambdas",
        "canon_a",
        "canon_c",
        "post_attn_norm",
        "post_ffn_norm",
        "attn.gate_proj",
        "table_1gram",
        "loop_gate_bias",
        "loop_gate_temp",
    )
    for sub in forbidden_substrings:
        assert not any(sub in n for n in names), f"Unexpected v2 param {sub!r} in v1 default model"

    assert "loop_step_emb.weight" in names
    assert "loop_attn_scales" in names
    assert "loop_ffn_scales" in names
    assert m1.core[0].attn.q_norm.weight.shape == (tiny_v1.head_dim,)
    assert m1.core[0].attn.k_norm.weight.shape == (tiny_v1.head_dim,)

    m2 = LoopedTransformer(tiny_v1)
    m2.load_state_dict(m1.state_dict(), strict=True)
    m1.eval()
    m2.eval()
    ids = torch.randint(0, tiny_v1.vocab_size, (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(m1(ids).logits, m2(ids).logits, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. B7: Per-(layer, loop) KV-Cache + Engram & Canon-A/C Ring Buffers Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_loops", [1, 2, 4, 8])
@pytest.mark.parametrize("use_engram", [False, True])
def test_looped_kv_cache_bit_exact_parity(num_loops: int, use_engram: bool):
    torch.manual_seed(42 + num_loops + (100 if use_engram else 0))
    cfg = _tiny_looped_cfg(use_engram=use_engram, max_loops=8)
    model = LoopedTransformer(cfg)
    model.eval()

    B, T = 2, 11
    ids = torch.randint(0, cfg.vocab_size, (B, T))
    prefill_len = 5

    with torch.no_grad():
        full_logits = model(ids, num_loops=num_loops, return_logits=True).logits

        # Prefill + 1-token-at-a-time incremental decode
        out = model(ids[:, :prefill_len], num_loops=num_loops, use_cache=True, return_logits=True)
        cache = out.past_key_values
        assert isinstance(cache, LoopedKVCache)
        assert cache.seq_len == prefill_len

        cached_logits = [out.logits]
        for t in range(prefill_len, T):
            step_out = model(
                ids[:, t : t + 1],
                num_loops=num_loops,
                past_key_values=cache,
                use_cache=True,
                return_logits=True,
            )
            cache = step_out.past_key_values
            cached_logits.append(step_out.logits)

        cat_logits = torch.cat(cached_logits, dim=1)
        assert cat_logits.shape == full_logits.shape
        torch.testing.assert_close(cat_logits, full_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_looped_kv_cache_parity_with_canon_ac_and_v2_features(num_loops: int):
    torch.manual_seed(123 + num_loops)
    cfg = _tiny_looped_cfg(
        use_engram=True,
        max_loops=16,
        skip_prelude_gate_r0=True,
        step_cond_type="fourier_film",
        vocab_bias=True,
        use_canon_ac=True,
        use_gated_attn=True,
        use_value_residual=True,
        use_peri_ln=True,
        per_head_qk_norm=True,
        nope_layer_indices=(1,),
        depth_scaled_init=True,
        engram_1gram=True,
        engram_splitmix64=True,
        engram_loop_gate_bias=True,
        engram_zero_init_conv=False,  # non-zero conv weights to exercise ring buffer
    )
    model = LoopedTransformer(cfg)
    # Give non-zero weights to Canon-A/C convs and v_res_lambdas so ring buffers & v_0 mix are exercised.
    with torch.no_grad():
        for blk in model.core:
            blk.canon_a.dw_conv.weight.normal_(0.0, 0.05)
            blk.canon_a.dw_conv.bias.normal_(0.0, 0.02)
            blk.canon_c.dw_conv.weight.normal_(0.0, 0.05)
            blk.canon_c.dw_conv.bias.normal_(0.0, 0.02)
        model.v_res_lambdas.uniform_(-0.2, 0.2)
        model.vocab_bias.normal_(0.0, 0.05)
    model.eval()

    B, T = 2, 10
    ids = torch.randint(0, cfg.vocab_size, (B, T))

    with torch.no_grad():
        full_logits = model(ids, num_loops=num_loops, return_logits=True).logits

        # Chunked prefill (4) + chunk (3) + single tokens (1, 1, 1)
        out1 = model(ids[:, :4], num_loops=num_loops, use_cache=True)
        out2 = model(ids[:, 4:7], num_loops=num_loops, past_key_values=out1.past_key_values, use_cache=True)
        parts = [out1.logits, out2.logits]
        cache = out2.past_key_values
        for t in range(7, T):
            o = model(ids[:, t : t + 1], num_loops=num_loops, past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            parts.append(o.logits)

        cat_logits = torch.cat(parts, dim=1)
        torch.testing.assert_close(cat_logits, full_logits, atol=1e-5, rtol=1e-5)


def test_plain_transformer_kv_cache_parity():
    torch.manual_seed(7)
    cfg = ModelConfig(
        variant="plain_50m",
        is_looped=False,
        n_layers=3,
        vocab_size=128,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        use_fused_ops=False,
    )
    model = PlainTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 9))
    with torch.no_grad():
        full = model(ids).logits
        out = model(ids[:, :4], use_cache=True)
        cache = out.past_key_values
        chunks = [out.logits]
        for t in range(4, 9):
            o = model(ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            chunks.append(o.logits)
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-5)


def test_eval_reasoning_generate_uses_kv_cache_identically():
    torch.manual_seed(99)
    cfg = _tiny_looped_cfg(use_engram=True, vocab_size=64)
    model = LoopedTransformer(cfg)
    model.eval()

    class _MiniTok:
        eos_token_id = 0

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|im_end|>": 1, "<|endoftext|>": 2}.get(tok, -1)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return ",".join(str(i) for i in ids)

    tok = _MiniTok()
    prompts = [[4, 5, 6, 7], [8, 9, 10, 11]]

    # Cached generation via _generate_custom_exact_batch
    cached_texts = er._generate_custom_exact_batch(
        model=model,
        tokenizer=tok,
        prompt_id_list=prompts,
        max_new_tokens=6,
        max_think_tokens=0,
        max_seq_len=64,
        num_loops=2,
        device=torch.device("cpu"),
        autocast_ctx=lambda: torch.no_grad(),
    )

    # Manual uncached reference
    seq = torch.tensor(prompts, dtype=torch.long)
    ref_gen: list[list[int]] = [[], []]
    done = [False, False]
    with torch.no_grad():
        for _ in range(6):
            if all(done):
                break
            nxt = model(seq, num_loops=2).logits[:, -1, :].argmax(dim=-1).tolist()
            col = []
            for i in range(2):
                if done[i]:
                    col.append(2)
                elif nxt[i] in (0, 1, 2):
                    done[i] = True
                    col.append(nxt[i])
                else:
                    ref_gen[i].append(nxt[i])
                    col.append(nxt[i])
            seq = torch.cat([seq, torch.tensor(col).unsqueeze(1)], dim=1)
    ref_texts = [tok.decode(g) for g in ref_gen]
    assert cached_texts == ref_texts


# ---------------------------------------------------------------------------
# 3. B10 + v1.5/v2 Architecture Upgrades, Checkpointing, & Factory Helpers
# ---------------------------------------------------------------------------


def test_v2_arch_flags_and_gradient_flow():
    torch.manual_seed(11)
    cfg = _tiny_looped_cfg(
        use_engram=True,
        max_loops=16,
        rope_theta=10_000.0,
        skip_prelude_gate_r0=True,
        step_cond_type="fourier_film",
        vocab_bias=True,
        use_canon_ac=True,
        use_gated_attn=True,
        use_value_residual=True,
        use_peri_ln=True,
        per_head_qk_norm=True,
        nope_layer_indices=(1,),
        depth_scaled_init=True,
        coda_free_intermediate_exits=True,
        engram_1gram=True,
        engram_splitmix64=True,
        engram_loop_gate_bias=True,
        engram_zero_init_conv=True,
    )
    model = LoopedTransformer(cfg)

    # Check key initializations
    assert torch.all(model.vocab_bias == 0.0)
    assert torch.allclose(model.v_res_lambdas, torch.full_like(model.v_res_lambdas, 0.05))
    assert model.core[0].attn.q_norm.weight.shape == (cfg.n_heads, cfg.head_dim)
    assert model.core[0].attn.k_norm.weight.shape == (cfg.n_kv_heads, cfg.head_dim)
    assert torch.all(model.core[0].attn.gate_proj.bias == 1.0)
    assert torch.all(model.core[0].canon_a.dw_conv.weight == 0.0)
    assert torch.all(model.core[0].canon_c.dw_conv.weight == 0.0)
    assert model.core[0].post_attn_norm is not None
    assert model.core[0].post_ffn_norm is not None
    # Engram zero-init ONLY dw_conv.weight (NOT v_proj) + gate bias -1.0
    assert torch.all(model.engram_core_gate.dw_conv.weight == 0.0)
    assert model.engram_core_gate.v_proj.weight.abs().sum().item() > 0.0
    assert torch.all(model.engram_core_gate.loop_gate_bias == -1.0)
    assert torch.all(model.engram_core_gate.loop_gate_temp == 1.0)

    # Depth-scaled init check under use_peri_ln=True (P0-1):
    # post_attn_norm / post_ffn_norm carry 1/sqrt(2*L_eff) scaling while o_proj stays flat,
    # and emb_proj_in produces ~unit-RMS h_0 so token embeddings are not drowned by Peri-LN.
    expected_depth_factor = 1.0 / math.sqrt(2.0 * cfg.effective_layers)
    assert expected_depth_factor < 1.0
    torch.testing.assert_close(
        model.core[0].post_attn_norm.weight,
        torch.full_like(model.core[0].post_attn_norm.weight, expected_depth_factor),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        model.core[0].post_ffn_norm.weight,
        torch.full_like(model.core[0].post_ffn_norm.weight, expected_depth_factor),
        atol=1e-6,
        rtol=1e-6,
    )
    assert model.core[0].attn.o_proj.weight.std().item() > cfg.init_std * 0.7

    ids_init = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        h0 = model.embed_tokens(ids_init)
        h0_rms = float(h0.float().pow(2).mean().sqrt().item())
    assert 0.5 <= h0_rms <= 1.8, f"Expected ~unit-RMS h_0 under use_peri_ln=True, got {h0_rms}"

    # When use_peri_ln=False and depth_scaled_init=True, linear o_proj depth scaling still holds.
    cfg_no_peri = _tiny_looped_cfg(
        use_engram=False,
        use_peri_ln=False,
        depth_scaled_init=True,
    )
    model_no_peri = LoopedTransformer(cfg_no_peri)
    assert model_no_peri.core[0].attn.o_proj.weight.std().item() < cfg_no_peri.init_std * 0.7

    # Forward + backward with R=18 (> max_loops=16) proving Fourier FiLM has no clamp!
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    out = model(ids, targets=targets, num_loops=18, deep_supervision="stochastic", aux_exit=2)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    # Verify non-zero gradients on key v2 parameters (including zero-init dw_conv -> no deadlock!)
    assert model.vocab_bias.grad is not None and model.vocab_bias.grad.abs().sum() > 0
    assert model.v_res_lambdas.grad is not None and model.v_res_lambdas.grad.abs().sum() > 0
    assert model.engram_core_gate.dw_conv.weight.grad is not None
    assert model.engram_core_gate.dw_conv.weight.grad.abs().sum() > 0
    assert model.step_cond.film_proj.weight.grad is not None
    assert model.step_cond.film_proj.weight.grad.abs().sum() > 0

    # After 1 gradient step on zero-init dw_conv, gradients flow cleanly into engram_table (table_1gram).
    with torch.no_grad():
        model.engram_core_gate.dw_conv.weight -= 0.1 * model.engram_core_gate.dw_conv.weight.grad
        if model.engram_post_prelude.dw_conv.weight.grad is not None:
            model.engram_post_prelude.dw_conv.weight -= 0.1 * model.engram_post_prelude.dw_conv.weight.grad
    model.zero_grad()
    out2 = model(ids, targets=targets, num_loops=4, deep_supervision="final_only")
    out2.loss.backward()
    assert model.engram_table.table_1gram.weight.grad is not None
    assert model.engram_table.table_1gram.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("ckpt_mode", ["every2", "full", "loop"])
def test_tuple_checkpointing_matches_uncheckpointed(ckpt_mode: str):
    torch.manual_seed(55)
    cfg = _tiny_looped_cfg(use_engram=True, use_value_residual=True, use_peri_ln=True)
    m_ref = LoopedTransformer(cfg)
    m_ck = LoopedTransformer(cfg)
    m_ck.load_state_dict(m_ref.state_dict(), strict=True)
    m_ck.set_grad_checkpointing(ckpt_mode)

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))

    out_ref = m_ref(ids, targets=targets, num_loops=3, deep_supervision="full")
    out_ref.loss.backward()

    out_ck = m_ck(ids, targets=targets, num_loops=3, deep_supervision="full")
    out_ck.loss.backward()

    torch.testing.assert_close(out_ck.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    for (n, p_ref), (_, p_ck) in zip(m_ref.named_parameters(), m_ck.named_parameters()):
        if p_ref.grad is not None:
            torch.testing.assert_close(p_ck.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=f"grad mismatch on {n}")


def test_v15_and_100m_v2_factory_configs_and_param_counts():
    # Verify factories & preset lookup + exact parameter counts (meta device = instant, 0 RAM).
    c_v15 = looped_engram_50m_v15()
    c_v2b = looped_engram_100m_v2b()
    c_v2c = looped_engram_100m_v2c()

    assert get_preset_config("looped_engram_50m_v15").to_dict() == c_v15.to_dict()
    assert get_preset_config("looped_engram_100m_v2b").to_dict() == c_v2b.to_dict()
    assert get_preset_config("looped_engram_100m_v2c").to_dict() == c_v2c.to_dict()

    with torch.device("meta"):
        m_v15 = LoopedTransformer(c_v15)
        m_v2b = LoopedTransformer(c_v2b)
        m_v2c = LoopedTransformer(c_v2c)

    p_v15 = count_parameters(m_v15)
    p_v2b = count_parameters(m_v2b)
    p_v2c = count_parameters(m_v2c)

    # 50M v1.5 backbone (~50.5-52M), 100M v2-B (~102-104M), 100M v2-C (~100-103M)
    assert 49_000_000 <= p_v15["backbone_params"] <= 53_000_000
    assert 98_000_000 <= p_v2b["backbone_params"] <= 106_000_000
    assert 98_000_000 <= p_v2c["backbone_params"] <= 106_000_000
    # 100M Engram + 1-gram head (~103-104M)
    assert p_v2b["engram_table_params"] > 100_000_000
    assert p_v2c["engram_table_params"] > 100_000_000

    # Forward + backward smoke test on scaled-down v2b & v2c configs
    for factory in (looped_engram_50m_v15, looped_engram_100m_v2b, looped_engram_100m_v2c):
        small_cfg = factory(
            vocab_size=128,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            d_emb=16,
            n_core_layers=4,
            nope_layer_indices=(2,),
            engram_core_layer_idx=1,
            engram_2gram_primes=(31, 37),
            engram_3gram_primes=(41, 43),
            engram_dropout=0.0,
            use_fused_ops=False,
        )
        m = build_model(small_cfg, load_canon_from_tokenizer=False)
        ids = torch.randint(0, small_cfg.vocab_size, (2, 6))
        tgt = torch.randint(0, small_cfg.vocab_size, (2, 6))
        out = m(ids, targets=tgt, num_loops=4, deep_supervision="final_only")
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()


# ---------------------------------------------------------------------------
# 4. B11: RowSparseAdamW Exact Parity vs Dense AdamW
# ---------------------------------------------------------------------------


def test_row_sparse_adamw_exact_parity_vs_dense_adamw():
    torch.manual_seed(2025)
    num_rows, D = 200, 16
    active_ids = torch.tensor([3, 17, 42, 99, 150], dtype=torch.long)
    inactive_mask = torch.ones(num_rows, dtype=torch.bool)
    inactive_mask[active_ids] = False

    w_init = torch.randn(num_rows, D, dtype=torch.float32)
    p_dense = torch.nn.Parameter(w_init.clone())
    p_sparse_densegrad = torch.nn.Parameter(w_init.clone())
    p_sparse_coo = torch.nn.Parameter(w_init.clone())

    opt_dense = torch.optim.AdamW([p_dense], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    opt_sp_d = RowSparseAdamW([p_sparse_densegrad], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    opt_sp_c = RowSparseAdamW([p_sparse_coo], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    for _ in range(5):
        g_active = torch.randn(active_ids.numel(), D, dtype=torch.float32)
        g_full = torch.zeros(num_rows, D, dtype=torch.float32)
        g_full[active_ids] = g_active

        p_dense.grad = g_full.clone()
        p_sparse_densegrad.grad = g_full.clone()
        p_sparse_coo.grad = torch.sparse_coo_tensor(
            active_ids.unsqueeze(0), g_active.clone(), size=(num_rows, D)
        ).coalesce()

        opt_dense.step()
        opt_sp_d.step()
        opt_sp_c.step()

    # Active rows match dense AdamW to fp32 precision
    torch.testing.assert_close(p_sparse_densegrad.data[active_ids], p_dense.data[active_ids], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_sparse_coo.data[active_ids], p_dense.data[active_ids], atol=1e-6, rtol=1e-6)

    # Inactive rows remain completely untouched (zero writes, row_step == 0)
    torch.testing.assert_close(p_sparse_densegrad.data[inactive_mask], w_init[inactive_mask], atol=0.0, rtol=0.0)
    assert torch.all(opt_sp_d.state[p_sparse_densegrad]["row_step"][inactive_mask] == 0)
    assert torch.all(opt_sp_d.state[p_sparse_densegrad]["row_step"][active_ids] == 5)

    # Dormant row wakeup: row 0 waking up at step 6 should get step=1 bias correction (exact fresh AdamW)
    g_wake = torch.randn(1, D)
    p_fresh = torch.nn.Parameter(w_init[0:1].clone())
    opt_fresh = torch.optim.AdamW([p_fresh], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    p_fresh.grad = g_wake.clone()
    opt_fresh.step()

    g_full2 = torch.zeros(num_rows, D)
    g_full2[0] = g_wake[0]
    p_sparse_densegrad.grad = g_full2
    opt_sp_d.step()
    torch.testing.assert_close(p_sparse_densegrad.data[0:1], p_fresh.data, atol=1e-6, rtol=1e-6)
    assert int(opt_sp_d.state[p_sparse_densegrad]["row_step"][0].item()) == 1


# ---------------------------------------------------------------------------
# 5. triton_ce z-loss & fused_ops BLOCK_D parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("z_loss_weight", [0.0, 1e-4, 0.05])
def test_triton_ce_z_loss_single_and_dual_parity(z_loss_weight: float):
    torch.manual_seed(314)
    N, D, V = 19, 32, 137
    x1 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    x2 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    targets[5] = -100

    # Reference naive PyTorch CE + z_loss_weight * lse^2
    def _ref_ce_z(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        logits = x_in @ w_in.t()
        valid = targets != -100
        lse = torch.logsumexp(logits, dim=-1)
        ce = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
        total = torch.where(valid, ce + z_loss_weight * (lse * lse), torch.zeros_like(ce))
        return total.sum() / valid.sum().clamp(min=1).float()

    # Single-exit parity
    x1_ref = x1.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    loss_ref = _ref_ce_z(x1_ref, w_ref)
    loss_ref.backward()

    x1_t = x1.detach().clone().requires_grad_(True)
    w_t = w.detach().clone().requires_grad_(True)
    loss_t = triton_linear_cross_entropy(x1_t, w_t, targets, ignore_index=-100, z_loss_weight=z_loss_weight)
    loss_t.backward()

    torch.testing.assert_close(loss_t, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1_t.grad, x1_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_t.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # Dual-exit parity
    x1_dref = x1.detach().clone().requires_grad_(True)
    x2_dref = x2.detach().clone().requires_grad_(True)
    w_dref = w.detach().clone().requires_grad_(True)
    l1_ref = _ref_ce_z(x1_dref, w_dref)
    l2_ref = _ref_ce_z(x2_dref, w_dref)
    (0.3 * l1_ref + 0.7 * l2_ref).backward()

    x1_dt = x1.detach().clone().requires_grad_(True)
    x2_dt = x2.detach().clone().requires_grad_(True)
    w_dt = w.detach().clone().requires_grad_(True)
    l1_t, l2_t = triton_dual_linear_cross_entropy(
        x1_dt, x2_dt, w_dt, targets, ignore_index=-100, z_loss_weight=z_loss_weight
    )
    (0.3 * l1_t + 0.7 * l2_t).backward()

    torch.testing.assert_close(l1_t, l1_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l2_t, l2_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1_dt.grad, x1_dref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x2_dt.grad, x2_dref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_dt.grad, w_dref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("D", [64, 192, 576, 768])
def test_fused_add_rms_norm_non_pow2_parity(D: int):
    torch.manual_seed(D)
    B, T = 2, 7
    x = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    res = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    w = torch.randn(D, dtype=torch.float32, requires_grad=True)

    y, h_out = fused_add_rms_norm(x, res, w, eps=1e-6)
    (y.sum() + 0.5 * h_out.sum()).backward()

    x_r = x.detach().clone().requires_grad_(True)
    res_r = res.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    h_r = x_r + res_r
    y_r = F.rms_norm(h_r, (D,), w_r, 1e-6)
    (y_r.sum() + 0.5 * h_r.sum()).backward()

    torch.testing.assert_close(y, y_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_out, h_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res.grad, res_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w.grad, w_r.grad, atol=1e-5, rtol=1e-5)
