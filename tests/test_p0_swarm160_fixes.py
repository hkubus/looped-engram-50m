"""Regression tests for verified Phase-0 swarm-160 bugfixes (P0-1 through P0-13)."""

from __future__ import annotations

import inspect
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from config import (
    ModelConfig,
    QWEN_EOT_TOKEN_ID,
    looped_engram_100m_v2c,
)
from engram import EngramTable
import eval_mc
from fused_ops import _select_add_rms_norm_config, fused_add_rms_norm
from losses import (
    chunked_linear_cross_entropy,
    chunked_topk_kd_loss,
    dual_linear_cross_entropy,
)
from model import (
    CausalDepthwiseConv1d,
    EngramGateV2,
    EngramTableV2,
    FourierStepConditioner,
    LoopedKVCache,
    LoopedTransformer,
    _SOFTPLUS_TEMP_OFFSET,
    _engram_gate_forward_residual,
    _engram_table_forward_with_cache,
    resolve_loop_range,
)
from optim import build_optimizer, load_optimizer_state_compat
from reasoning_tasks import (
    RewardBreakdown,
    analyze_think_format,
    score_grpo_response,
)
import scripts.merge_wise_ft as merge_wise_ft
import train_grpo


def _tiny_v2_cfg(use_engram: bool = True, **overrides: Any) -> ModelConfig:
    base: dict[str, Any] = dict(
        variant="looped_engram_50m_v15" if use_engram else "looped_50m",
        vocab_size=256,
        d_emb=16,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        is_looped=True,
        n_prelude_layers=2,
        n_core_layers=4,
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
        engram_1gram=use_engram,
        engram_splitmix64=use_engram,
        engram_count_sketch=use_engram,
        engram_loop_gate_bias=use_engram,
        engram_zero_init_conv=use_engram,
        skip_prelude_gate_r0=True,
        step_cond_type="fourier_film",
        vocab_bias=True,
        use_canon_ac=True,
        use_gated_attn=True,
        use_value_residual=True,
        use_peri_ln=True,
        per_head_qk_norm=True,
        nope_layer_indices=(2,),
        depth_scaled_init=True,
        use_fused_ops=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _find_row_step_tensors(obj: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    found: dict[str, torch.Tensor] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = f"{prefix}.{k}" if prefix else str(k)
            if k == "row_step" and isinstance(v, torch.Tensor):
                found[key_str] = v.detach().clone()
            elif isinstance(v, (dict, list, tuple)):
                found.update(_find_row_step_tensors(v, key_str))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.update(_find_row_step_tensors(v, f"{prefix}[{i}]"))
    return found


# ---------------------------------------------------------------------------
# P0-1: Peri-LN + Depth-Scaled Init + Unit-RMS h_0
# ---------------------------------------------------------------------------


def test_p0_1_peri_ln_depth_scaled_init_and_unit_rms_h0():
    torch.manual_seed(101)
    cfg = _tiny_v2_cfg(use_engram=False, use_peri_ln=True, depth_scaled_init=True)
    model = LoopedTransformer(cfg)

    expected_scale = 1.0 / math.sqrt(2.0 * cfg.effective_layers)
    for blk in list(model.prelude) + list(model.core) + list(model.coda):
        assert blk.post_attn_norm is not None
        assert blk.post_ffn_norm is not None
        torch.testing.assert_close(
            blk.post_attn_norm.weight,
            torch.full_like(blk.post_attn_norm.weight, expected_scale),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            blk.post_ffn_norm.weight,
            torch.full_like(blk.post_ffn_norm.weight, expected_scale),
            atol=1e-6,
            rtol=1e-6,
        )

    # Under Peri-LN, o_proj / down_proj stay at flat init_std (not shrunk by 1/sqrt(2*L_eff)).
    o_stds = [blk.attn.o_proj.weight.std().item() for blk in model.core]
    assert sum(o_stds) / len(o_stds) > cfg.init_std * 0.75

    # h_0 = emb_proj_in(tok_emb(x)) has ~unit RMS (not ~0.02!).
    ids = torch.randint(0, cfg.vocab_size, (8, 32))
    with torch.no_grad():
        h0 = model.embed_tokens(ids)
        h0_rms = float(h0.float().pow(2).mean().sqrt().item())
    assert 0.5 <= h0_rms <= 1.8, f"Expected h_0 RMS near 1.0, got {h0_rms}"

    # Contrast: without Peri-LN, depth_scaled_init scales o_proj weights directly.
    cfg_no_peri = _tiny_v2_cfg(use_engram=False, use_peri_ln=False, depth_scaled_init=True)
    m_no_peri = LoopedTransformer(cfg_no_peri)
    o_stds_no_peri = [blk.attn.o_proj.weight.std().item() for blk in m_no_peri.core]
    assert sum(o_stds_no_peri) / len(o_stds_no_peri) < cfg_no_peri.init_std * 0.7


# ---------------------------------------------------------------------------
# P0-2: Muon Parameter Group Partitioning for v2 Modules
# ---------------------------------------------------------------------------


def test_p0_2_muon_optimizer_param_groups_exclude_v2_non_muon_2d():
    torch.manual_seed(102)
    cfg = _tiny_v2_cfg(use_engram=True)
    model = LoopedTransformer(cfg)
    opt = build_optimizer(model, optimizer_name="muon", lr=6e-4, muon_lr=2e-3)

    param_to_group: dict[int, dict[str, Any]] = {}
    for g in opt.param_groups:
        for p in g["params"]:
            param_to_group[id(p)] = g

    named = dict(model.named_parameters())
    assert len(param_to_group) == len(named)

    # Zero-init output projs & attn.gate_proj must be in adamw_no_decay (not muon_2d).
    for zero_or_gate_key in ("step_cond.step_proj.weight", "step_cond.film_proj.weight"):
        assert zero_or_gate_key in named
        g = param_to_group[id(named[zero_or_gate_key])]
        assert g["name"] == "adamw_no_decay", f"{zero_or_gate_key} landed in {g['name']}"
        assert not g.get("use_muon", False)
        assert g["weight_decay"] == 0.0

    for name, p in named.items():
        g = param_to_group[id(p)]
        gname = g["name"]
        if name.startswith("step_cond."):
            assert gname != "muon_2d", f"{name} must not be in muon_2d"
        if name.endswith(".attn.gate_proj.weight"):
            assert gname == "adamw_no_decay", f"{name} must be in adamw_no_decay, got {gname}"
            assert g["weight_decay"] == 0.0
        if name.startswith("engram_") and (name.endswith(".k_proj.weight") or name.endswith(".v_proj.weight")):
            assert gname != "muon_2d", f"{name} must not be in muon_2d"
        if name.endswith(".attn.qkv_proj.weight") or name.endswith(".attn.o_proj.weight"):
            assert gname == "muon_2d", f"{name} should remain in muon_2d, got {gname}"


# ---------------------------------------------------------------------------
# P0-3: FourierStepConditioner, v_res_lambdas, EngramGateV2 Clamp & resolve_loop_range
# ---------------------------------------------------------------------------


def test_p0_3_fourier_step_conditioner_bounds_and_fp32():
    sc = FourierStepConditioner(dim=64, n_core_layers=4, n_freqs=32)
    fmin = 2.0 * math.pi / 64.0
    fmax = 2.0 * math.pi / 4.0
    assert sc.freqs.shape == (32,)
    assert float(sc.freqs.min().item()) == pytest.approx(fmin, rel=1e-5)
    assert float(sc.freqs.max().item()) == pytest.approx(fmax, rel=1e-5)
    assert bool((sc.freqs[1:] > sc.freqs[:-1]).all())

    # Exact identity at zero-init even with bf16 target dtype.
    step_v, a_s, f_s = sc(3, torch.bfloat16)
    assert step_v.dtype == torch.bfloat16
    assert a_s.dtype == torch.float32
    assert f_s.dtype == torch.float32
    torch.testing.assert_close(step_v.float(), torch.zeros_like(step_v.float()), atol=0.0, rtol=0.0)
    torch.testing.assert_close(a_s, torch.ones_like(a_s), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f_s, torch.ones_like(f_s), atol=1e-6, rtol=1e-6)

    # Bounded in [0.5, 1.5] even under extreme film_proj outputs.
    with torch.no_grad():
        sc.film_proj.bias.fill_(100.0)
    _, a_hi, f_hi = sc(12, torch.bfloat16)
    assert float(a_hi.min().item()) >= 0.5 and float(a_hi.max().item()) <= 1.5
    assert float(f_hi.min().item()) >= 0.5 and float(f_hi.max().item()) <= 1.5

    with torch.no_grad():
        sc.film_proj.bias.fill_(-100.0)
    _, a_lo, f_lo = sc(12, torch.bfloat16)
    assert float(a_lo.min().item()) >= 0.5 and float(a_lo.max().item()) <= 1.5
    assert float(f_lo.min().item()) >= 0.5 and float(f_lo.max().item()) <= 1.5


def test_p0_3_loop_clamping_temp_bounds_and_resolve_loop_range():
    torch.manual_seed(103)
    cfg = _tiny_v2_cfg(use_engram=True, default_num_loops=4, max_loops=8, max_trained_loops=4)
    model = LoopedTransformer(cfg)
    model.eval()

    # Exact 1.0 temperature at init and strictly > 0.1 for arbitrary negative values.
    init_temp = float((0.1 + F.softplus(torch.tensor(1.0) - _SOFTPLUS_TEMP_OFFSET)).item())
    assert init_temp == pytest.approx(1.0, abs=1e-6)
    low_temp = float((0.1 + F.softplus(torch.tensor(-100.0) - _SOFTPLUS_TEMP_OFFSET)).item())
    assert low_temp >= 0.1

    with torch.no_grad():
        model.engram_core_gate.dw_conv.weight.normal_(0.0, 0.1)
        model.v_res_lambdas[:4].fill_(0.5)
        model.v_res_lambdas[4:].fill_(0.0)
        model.engram_core_gate.loop_gate_bias[:4].fill_(0.2)
        model.engram_core_gate.loop_gate_bias[4:].fill_(0.0)
        model.engram_core_gate.loop_gate_temp[:4].fill_(1.0)
        model.engram_core_gate.loop_gate_temp[4:].fill_(1.0)

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        ref_logits = model(ids, num_loops=6, return_logits=True).logits

        # Mutating untrained slots >= max_trained_loops must not affect R=6 forward (clamped to 3).
        model.v_res_lambdas[4:].fill_(10.0)
        model.engram_core_gate.loop_gate_bias[4:].fill_(50.0)
        model.engram_core_gate.loop_gate_temp[4:].fill_(-50.0)
        clamped_logits = model(ids, num_loops=6, return_logits=True).logits
        torch.testing.assert_close(clamped_logits, ref_logits, atol=0.0, rtol=0.0)

        # v_res_lambdas clamped into [0, 1]: 1.0 == 5.0 and 0.0 == -5.0.
        model.v_res_lambdas[:4].fill_(1.0)
        l_one = model(ids, num_loops=4, return_logits=True).logits
        model.v_res_lambdas[:4].fill_(5.0)
        l_five = model(ids, num_loops=4, return_logits=True).logits
        torch.testing.assert_close(l_five, l_one, atol=0.0, rtol=0.0)

        model.v_res_lambdas[:4].fill_(0.0)
        l_zero = model(ids, num_loops=4, return_logits=True).logits
        model.v_res_lambdas[:4].fill_(-5.0)
        l_neg = model(ids, num_loops=4, return_logits=True).logits
        torch.testing.assert_close(l_neg, l_zero, atol=0.0, rtol=0.0)

    # resolve_loop_range allows hi > max_loops for fourier_film, rejects for discrete.
    assert resolve_loop_range(cfg, min_loops=4, max_loops=16) == (4, 16)
    cfg_disc = _tiny_v2_cfg(use_engram=False, step_cond_type="discrete", max_loops=8)
    with pytest.raises(ValueError):
        resolve_loop_range(cfg_disc, min_loops=4, max_loops=16)


# ---------------------------------------------------------------------------
# P0-4: NoPE Validation, v2c Preset, & EOT Boundary Masking (Hash + Conv + Cache)
# ---------------------------------------------------------------------------


def test_p0_4_nope_bounds_and_v2c_defaults():
    cfg_v2c = looped_engram_100m_v2c()
    assert cfg_v2c.eot_token_id == QWEN_EOT_TOKEN_ID
    assert cfg_v2c.engram_count_sketch is True
    assert cfg_v2c.nope_layer_indices == (3, 7)

    with pytest.raises(ValueError):
        _tiny_v2_cfg(use_engram=False, n_core_layers=4, nope_layer_indices=(4,))
    with pytest.raises(ValueError):
        _tiny_v2_cfg(use_engram=False, n_core_layers=4, nope_layer_indices=(-1,))
    with pytest.raises(ValueError):
        ModelConfig(is_looped=False, n_layers=3, nope_layer_indices=(3,))


def test_p0_4_eot_boundary_resets_engram_hashes_and_masks_convs_with_cache_parity():
    torch.manual_seed(104)
    EOT = 0
    ids_a = torch.tensor([[10, 11, 12, 13, EOT, 20, 21, 22, 23]], dtype=torch.long)
    ids_b = torch.tensor([[30, 31, 32, 33, EOT, 20, 21, 22, 23]], dtype=torch.long)
    eot_mask = ids_a.eq(EOT)

    # 1. EngramTable & EngramTableV2 hash reset across EOT + cached chunked parity
    for tbl in (
        EngramTable(
            vocab_size=64,
            d_head=8,
            primes_2gram=(31, 37),
            primes_3gram=(41, 43),
            dropout=0.0,
            eot_token_id=EOT,
            use_count_sketch=True,
        ),
        EngramTableV2(
            vocab_size=64,
            d_head=8,
            primes_2gram=(31, 37),
            primes_3gram=(41, 43),
            dropout=0.0,
            eot_token_id=EOT,
            use_count_sketch=True,
            engram_1gram=True,
            engram_splitmix64=True,
        ),
    ):
        tbl.eval()
        with torch.no_grad():
            ea = tbl(ids_a)
            eb = tbl(ids_b)
            # Positions strictly after EOT must be identical (zero cross-doc 2-gram/3-gram bleed).
            torch.testing.assert_close(ea[:, 5:, :], eb[:, 5:, :], atol=0.0, rtol=0.0)

            # Cached chunked parity across multiple split points (including splitting right at EOT).
            for split_pt in (4, 5, 6):
                cache = LoopedKVCache()
                c1 = _engram_table_forward_with_cache(tbl, ids_a[:, :split_pt], cache=cache)
                c2 = _engram_table_forward_with_cache(tbl, ids_a[:, split_pt:], cache=cache)
                torch.testing.assert_close(torch.cat([c1, c2], dim=1), ea, atol=0.0, rtol=0.0)

    # 2. CausalDepthwiseConv1d EOT masking + cached chunked parity
    conv = CausalDepthwiseConv1d(dim=16, kernel_size=4)
    with torch.no_grad():
        conv.dw_conv.weight.normal_(0.0, 0.25)
        conv.dw_conv.bias.normal_(0.0, 0.05)
        x_a = torch.randn(1, 9, 16)
        x_b = x_a.clone()
        x_b[:, :5, :] = torch.randn(1, 5, 16) * 20.0  # perturb pre-EOT & EOT token heavily

        ya = conv(x_a, eot_mask=eot_mask)
        yb = conv(x_b, eot_mask=eot_mask)
        torch.testing.assert_close(ya[:, 5:, :], yb[:, 5:, :], atol=1e-6, rtol=1e-6)

        for split_pt in (4, 5, 6):
            cache = LoopedKVCache()
            y1 = conv(x_a[:, :split_pt, :], cache=cache, cache_key=("c",), eot_mask=eot_mask[:, :split_pt])
            y2 = conv(x_a[:, split_pt:, :], cache=cache, cache_key=("c",), eot_mask=eot_mask[:, split_pt:])
            torch.testing.assert_close(torch.cat([y1, y2], dim=1), ya, atol=1e-6, rtol=1e-6)

    # 3. EngramGateV2 dw_conv EOT masking + cached chunked parity
    gate = EngramGateV2(
        engram_dim=32,
        dim=16,
        conv_kernel=4,
        use_fused_ops=False,
        engram_loop_gate_bias=True,
        engram_zero_init_conv=False,
        max_loops=4,
    )
    with torch.no_grad():
        gate.dw_conv.weight.normal_(0.0, 0.25)
        h_a = torch.randn(1, 9, 16)
        e_a = torch.randn(1, 9, 32)
        h_b = h_a.clone()
        e_b = e_a.clone()
        h_b[:, :5, :] = torch.randn(1, 5, 16) * 20.0
        e_b[:, :5, :] = torch.randn(1, 5, 32) * 20.0

        ka, va = gate.precompute_kv(e_a)
        kb, vb = gate.precompute_kv(e_b)
        oa, _ = _engram_gate_forward_residual(gate, h_a, None, ka, va, loop_idx=1, eot_mask=eot_mask)
        ob, _ = _engram_gate_forward_residual(gate, h_b, None, kb, vb, loop_idx=1, eot_mask=eot_mask)
        torch.testing.assert_close(oa[:, 5:, :], ob[:, 5:, :], atol=1e-6, rtol=1e-6)

        for split_pt in (4, 5, 6):
            cache = LoopedKVCache()
            o1, _ = _engram_gate_forward_residual(
                gate, h_a[:, :split_pt], None, ka[:, :split_pt], va[:, :split_pt],
                cache=cache, cache_key=("eg",), loop_idx=1, eot_mask=eot_mask[:, :split_pt],
            )
            o2, _ = _engram_gate_forward_residual(
                gate, h_a[:, split_pt:], None, ka[:, split_pt:], va[:, split_pt:],
                cache=cache, cache_key=("eg",), loop_idx=1, eot_mask=eot_mask[:, split_pt:],
            )
            torch.testing.assert_close(torch.cat([o1, o2], dim=1), oa, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# P0-5: z_loss_weight in losses.py & engram_sparse_adamw Resume Parity
# ---------------------------------------------------------------------------


def _ref_ce_z_loss(
    x: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = F.linear(x.float(), w.float(), bias.float() if bias is not None else None)
    valid = targets != -100
    lse = torch.logsumexp(logits, dim=-1)
    ce = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
    tot = torch.where(valid, ce + z_loss_weight * (lse * lse), torch.zeros_like(ce))
    return tot.sum() / valid.sum().clamp(min=1).float()


@pytest.mark.parametrize("backend", ["chunked", "triton"])
@pytest.mark.parametrize("use_bias", [False, True])
def test_p0_5_z_loss_weight_losses_cpu_parity(backend: str, use_bias: bool):
    torch.manual_seed(105)
    N, D, V = 23, 32, 129
    z_w = 0.03
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    targets[7] = -100

    x1_r = torch.randn(N, D, requires_grad=True)
    x2_r = torch.randn(N, D, requires_grad=True)
    w_r = torch.randn(V, D, requires_grad=True)
    b_r = torch.randn(V, requires_grad=True) if use_bias else None

    l_ref = _ref_ce_z_loss(x1_r, w_r, targets, z_w, bias=b_r)
    l_ref.backward()

    x1_c = x1_r.detach().clone().requires_grad_(True)
    w_c = w_r.detach().clone().requires_grad_(True)
    b_c = b_r.detach().clone().requires_grad_(True) if b_r is not None else None
    l_c = chunked_linear_cross_entropy(
        x1_c, w_c, targets, chunk_size=8, backend=backend, bias=b_c, z_loss_weight=z_w
    )
    l_c.backward()

    torch.testing.assert_close(l_c, l_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1_c.grad, x1_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_c.grad, w_r.grad, atol=1e-5, rtol=1e-5)
    if use_bias:
        assert b_c is not None and b_r is not None
        torch.testing.assert_close(b_c.grad, b_r.grad, atol=1e-5, rtol=1e-5)

    # Dual-exit z_loss_weight parity
    x1_dr = x1_r.detach().clone().requires_grad_(True)
    x2_dr = x2_r.detach().clone().requires_grad_(True)
    w_dr = w_r.detach().clone().requires_grad_(True)
    b_dr = b_r.detach().clone().requires_grad_(True) if b_r is not None else None
    l1_dr = _ref_ce_z_loss(x1_dr, w_dr, targets, z_w, bias=b_dr)
    l2_dr = _ref_ce_z_loss(x2_dr, w_dr, targets, z_w, bias=b_dr)
    (0.3 * l1_dr + 0.7 * l2_dr).backward()

    x1_dc = x1_r.detach().clone().requires_grad_(True)
    x2_dc = x2_r.detach().clone().requires_grad_(True)
    w_dc = w_r.detach().clone().requires_grad_(True)
    b_dc = b_r.detach().clone().requires_grad_(True) if b_r is not None else None
    l1_dc, l2_dc = dual_linear_cross_entropy(
        x1_dc, x2_dc, w_dc, targets, chunk_size=8, backend=backend, bias=b_dc, z_loss_weight=z_w
    )
    (0.3 * l1_dc + 0.7 * l2_dc).backward()

    torch.testing.assert_close(l1_dc, l1_dr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l2_dc, l2_dr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1_dc.grad, x1_dr.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x2_dc.grad, x2_dr.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_dc.grad, w_dr.grad, atol=1e-5, rtol=1e-5)
    if use_bias:
        assert b_dc is not None and b_dr is not None
        torch.testing.assert_close(b_dc.grad, b_dr.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["chunked", "triton"])
def test_p0_5_z_loss_weight_losses_cuda_parity(backend: str):
    torch.manual_seed(106)
    dev = torch.device("cuda")
    N, D, V = 64, 64, 512
    z_w = 0.02
    targets = torch.randint(0, V, (N,), device=dev)
    targets[:4] = -100

    x1_r = torch.randn(N, D, device=dev, requires_grad=True)
    x2_r = torch.randn(N, D, device=dev, requires_grad=True)
    w_r = torch.randn(V, D, device=dev, requires_grad=True)
    b_r = torch.randn(V, device=dev, requires_grad=True)

    l1_r = _ref_ce_z_loss(x1_r, w_r, targets, z_w, bias=b_r)
    l2_r = _ref_ce_z_loss(x2_r, w_r, targets, z_w, bias=b_r)
    (0.3 * l1_r + 0.7 * l2_r).backward()

    x1_t = x1_r.detach().clone().requires_grad_(True)
    x2_t = x2_r.detach().clone().requires_grad_(True)
    w_t = w_r.detach().clone().requires_grad_(True)
    b_t = b_r.detach().clone().requires_grad_(True)
    l1_t, l2_t = dual_linear_cross_entropy(
        x1_t, x2_t, w_t, targets, chunk_size=32, backend=backend, bias=b_t, z_loss_weight=z_w
    )
    (0.3 * l1_t + 0.7 * l2_t).backward()

    torch.testing.assert_close(l1_t, l1_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(l2_t, l2_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x1_t.grad, x1_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x2_t.grad, x2_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_t.grad, w_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b_t.grad, b_r.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("optimizer_name", ["muon", "adamw"])
def test_p0_5_engram_sparse_adamw_preserves_1d_row_step_on_resume(optimizer_name: str):
    torch.manual_seed(107)
    cfg = _tiny_v2_cfg(use_engram=True, engram_zero_init_conv=False)
    m1 = LoopedTransformer(cfg)
    opt1 = build_optimizer(
        m1,
        optimizer_name=optimizer_name,
        lr=1e-3,
        muon_lr=2e-3,
        engram_sparse_adamw=True,
    )

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    tgts = torch.randint(0, cfg.vocab_size, (2, 8))
    for _ in range(2):
        opt1.zero_grad()
        m1(ids, targets=tgts, num_loops=2, deep_supervision="final_only").loss.backward()
        opt1.step()

    saved_model_sd = {k: v.clone() for k, v in m1.state_dict().items()}
    saved_opt_sd = opt1.state_dict()
    row_steps_before = _find_row_step_tensors(saved_opt_sd)
    assert row_steps_before, "Expected 1D row_step tensors in optimizer state_dict when engram_sparse_adamw=True"
    for k, rs in row_steps_before.items():
        assert rs.ndim == 1, f"Expected 1D row_step for {k}, got {rs.shape}"
        assert bool((rs > 0).any()), f"Expected active rows with row_step > 0 for {k}"

    m2 = LoopedTransformer(cfg)
    m2.load_state_dict(saved_model_sd, strict=True)
    opt2 = build_optimizer(
        m2,
        optimizer_name=optimizer_name,
        lr=1e-3,
        muon_lr=2e-3,
        engram_sparse_adamw=True,
    )
    status = load_optimizer_state_compat(opt2, saved_opt_sd, m2, saved_model_sd=saved_model_sd)
    assert "reset" not in status, f"Unexpected optimizer state reset on resume: {status}"

    row_steps_after = _find_row_step_tensors(opt2.state_dict())
    assert set(row_steps_after.keys()) == set(row_steps_before.keys())
    for k in row_steps_before:
        torch.testing.assert_close(row_steps_after[k], row_steps_before[k], atol=0, rtol=0)

    # Resumed optimizer must step cleanly without shape errors.
    opt2.zero_grad()
    m2(ids, targets=tgts, num_loops=2, deep_supervision="final_only").loss.backward()
    opt2.step()


# ---------------------------------------------------------------------------
# P0-7 & P0-9: eval_mc vocab_bias Parity & Top-K KD Bias Parity
# ---------------------------------------------------------------------------


def test_p0_7_eval_mc_score_hidden_chunks_includes_vocab_bias():
    torch.manual_seed(108)
    cfg = _tiny_v2_cfg(use_engram=False, vocab_bias=True, vocab_size=128)
    model = LoopedTransformer(cfg)
    with torch.no_grad():
        # Strong bias so omitting vocab_bias would diverge by >> 0.5 nats.
        model.vocab_bias.normal_(0.0, 2.0)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    inp = ids[:, :-1]
    tgts = ids[0, 1:]

    with torch.no_grad():
        full_logits = model(inp, num_loops=2, return_logits=True).logits[0]
        ref_lp = F.log_softmax(full_logits.float(), dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1)

        h_final = model(inp, num_loops=2, return_logits=False, return_final_hidden=True).final_hidden[0]
        sig_params = inspect.signature(eval_mc._score_hidden_chunks).parameters
        bias_kw = "lm_bias" if "lm_bias" in sig_params else "bias"
        assert bias_kw in sig_params, f"_score_hidden_chunks missing bias parameter: {list(sig_params)}"
        chunk_lp = eval_mc._score_hidden_chunks(
            h_final,
            tgts,
            model.tok_emb.weight,
            nullcontext,
            chunk_size=4,
            **{bias_kw: model.vocab_bias},
        )
        torch.testing.assert_close(chunk_lp, ref_lp, atol=1e-5, rtol=1e-5)

        # End-to-end eval_mc.score_completion parity vs full model(ids).logits.
        class _CharTok:
            bos_token_id = None

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(ch) % cfg.vocab_size for ch in text]

        tok = _CharTok()
        ctx_str, comp_str = "hello", " world"
        sum_lp, _ = eval_mc.score_completion(
            model, tok, ctx_str, comp_str, torch.device("cpu"), cfg.max_seq_len, 2, nullcontext
        )
        full_seq = tok.encode(ctx_str + comp_str)
        ctx_len = len(tok.encode(ctx_str))
        lo = ctx_len - 1
        inp_t = torch.tensor(full_seq[:-1], dtype=torch.long).unsqueeze(0)
        tgt_t = torch.tensor(full_seq[1 + lo :], dtype=torch.long)
        logits_t = model(inp_t, num_loops=2, return_logits=True).logits[0, lo:]
        ref_sum = float(
            F.log_softmax(logits_t.float(), dim=-1).gather(-1, tgt_t.unsqueeze(-1)).sum().item()
        )
        assert sum_lp == pytest.approx(ref_sum, abs=1e-4)


def _ref_topk_kd_with_bias(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    alpha: float,
    tail_bucket: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = F.linear(x.float(), w.float(), b.float())
    valid = targets != -100
    inv_t = 1.0 / temperature
    s_logp = F.log_softmax(logits * inv_t, dim=-1)
    s_topk_logp = s_logp.gather(-1, topk_idx)

    if tail_bucket and temperature == 1.0:
        t_logp = topk_logits.float()
        t_probs = t_logp.exp()
        m_t = t_probs.sum(dim=-1).clamp(max=1.0)
        tau_t = (1.0 - m_t).clamp(min=0.0)
        m_s = s_topk_logp.exp().sum(dim=-1)
        q_s = (1.0 - m_s).clamp(min=1e-7)
        kl_topk = (t_probs * (t_logp - s_topk_logp)).sum(dim=-1)
        kl_tail = torch.where(
            tau_t > 0.0,
            tau_t * (torch.log(tau_t.clamp(min=1e-7)) - torch.log(q_s)),
            torch.zeros_like(tau_t),
        )
        kl_per_tok = (kl_topk + kl_tail) * (temperature * temperature)
    else:
        t_logp = F.log_softmax(topk_logits.float() * inv_t, dim=-1)
        t_probs = t_logp.exp()
        kl_per_tok = (t_probs * (t_logp - s_topk_logp)).sum(dim=-1) * (temperature * temperature)

    denom = valid.sum().clamp(min=1).float()
    kl_mean = (kl_per_tok * valid.float()).sum() / denom
    ce_mean = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum") / denom
    return alpha * kl_mean + (1.0 - alpha) * ce_mean, kl_mean, ce_mean


@pytest.mark.parametrize("temperature,tail_bucket", [(1.0, True), (2.0, False)])
def test_p0_9_topk_kd_loss_bias_cpu_parity(temperature: float, tail_bucket: bool):
    torch.manual_seed(109)
    N, D, V, K = 16, 32, 128, 12
    targets = torch.randint(0, V, (N,))
    targets[0] = -100
    topk_idx = torch.stack([torch.randperm(V)[:K] for _ in range(N)], dim=0)
    raw_t = torch.randn(N, V)
    t_full_logp = F.log_softmax(raw_t, dim=-1)
    topk_vals = t_full_logp.gather(-1, topk_idx) if tail_bucket else raw_t.gather(-1, topk_idx)

    x_r = torch.randn(N, D, requires_grad=True)
    w_r = torch.randn(V, D, requires_grad=True)
    b_r = torch.randn(V, requires_grad=True)
    tot_r, kl_r, ce_r = _ref_topk_kd_with_bias(
        x_r, w_r, b_r, topk_idx, topk_vals, targets, temperature, 0.7, tail_bucket
    )
    tot_r.backward()

    x_c = x_r.detach().clone().requires_grad_(True)
    w_c = w_r.detach().clone().requires_grad_(True)
    b_c = b_r.detach().clone().requires_grad_(True)
    tot_c, kl_c, ce_c = chunked_topk_kd_loss(
        x_c,
        w_c,
        topk_idx,
        topk_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.7,
        chunk_size=6,
        tail_bucket=tail_bucket,
        backend="chunked",
        bias=b_c,
    )
    tot_c.backward()

    torch.testing.assert_close(tot_c, tot_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kl_c, kl_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce_c, ce_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_c.grad, x_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_c.grad, w_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b_c.grad, b_r.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("temperature,tail_bucket", [(1.0, True), (2.0, False)])
def test_p0_9_topk_kd_loss_bias_cuda_triton_parity(temperature: float, tail_bucket: bool):
    torch.manual_seed(110)
    dev = torch.device("cuda")
    N, D, V, K = 64, 64, 512, 16
    targets = torch.randint(0, V, (N,), device=dev)
    targets[:4] = -100
    topk_idx = torch.stack([torch.randperm(V, device=dev)[:K] for _ in range(N)], dim=0)
    raw_t = torch.randn(N, V, device=dev)
    t_full_logp = F.log_softmax(raw_t, dim=-1)
    topk_vals = t_full_logp.gather(-1, topk_idx) if tail_bucket else raw_t.gather(-1, topk_idx)

    x_r = torch.randn(N, D, device=dev, requires_grad=True)
    w_r = torch.randn(V, D, device=dev, requires_grad=True)
    b_r = torch.randn(V, device=dev, requires_grad=True)
    tot_r, kl_r, ce_r = _ref_topk_kd_with_bias(
        x_r, w_r, b_r, topk_idx, topk_vals, targets, temperature, 0.7, tail_bucket
    )
    tot_r.backward()

    x_t = x_r.detach().clone().requires_grad_(True)
    w_t = w_r.detach().clone().requires_grad_(True)
    b_t = b_r.detach().clone().requires_grad_(True)
    tot_t, kl_t, ce_t = chunked_topk_kd_loss(
        x_t,
        w_t,
        topk_idx,
        topk_vals,
        targets=targets,
        temperature=temperature,
        alpha=0.7,
        tail_bucket=tail_bucket,
        backend="triton",
        bias=b_t,
    )
    tot_t.backward()

    torch.testing.assert_close(tot_t, tot_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(kl_t, kl_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ce_t, ce_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_t.grad, x_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_t.grad, w_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b_t.grad, b_r.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# P0-10 & P0-11: GRPO Anti-Hack Guards & WiSE-FT Merge Safety
# ---------------------------------------------------------------------------


def test_p0_10_grpo_pre_think_cot_partial_credit_and_all_wrong_group_rejection():
    # 1. analyze_think_format rejects pre-<think> CoT text.
    fmt_bad, unclosed_bad, _ = analyze_think_format(
        "gsm8k", "First let me compute 2+2=4 outside.\n<think>\n2 + 2 = 4\n</think>\n#### 4"
    )
    assert fmt_bad is False
    assert unclosed_bad is False

    fmt_ok, unclosed_ok, _ = analyze_think_format(
        "gsm8k", "  \n<think>\n2 + 2 = 4\n</think>\n#### 4"
    )
    assert fmt_ok is True
    assert unclosed_ok is False

    # 2. score_grpo_response defaults max_partial_credit=0.0.
    sig = inspect.signature(score_grpo_response)
    assert sig.parameters["max_partial_credit"].default == 0.0
    rb_wrong = score_grpo_response(
        "gsm8k",
        "<think>\n15 + 8 = 23\n23 - 5 = 18\n</think>\n#### 99",
        "12",
        prompt="Maya had 15 apples, bought 8 more, and gave 5 away.",
        tier=2,
    )
    assert rb_wrong.correct is False
    assert rb_wrong.partial_credit == 0.0

    # 3. P1-10 contract: collect_dynamic_rollout_groups keeps all-wrong groups that
    # have genuine shaped-reward variance (e.g. format_bonus vs loop_penalty), and
    # rejects only true zero-variance groups (identical rewards across all rollouts).
    class _DummyPool:
        def sample(self, n: int, step_frac=None):
            return [
                train_grpo.GRPOPrompt(
                    family="arithmetic",
                    eval_task="gsm8k",
                    prompt="Compute 2+2",
                    target="4",
                )
                for _ in range(n)
            ]

    def _gen_8(prompts):
        p_ids = [[1, 2, 3] for _ in prompts]
        comps = [[[i + 10] for i in range(8)] for _ in prompts]
        return p_ids, comps

    # All 8 wrong, but half have format_bonus=0.15 and half have loop_penalty=-0.6 -> KEPT.
    def _score_all_wrong_with_var(_pr, comp_ids):
        cid = comp_ids[0] - 10
        if cid < 4:
            return RewardBreakdown(
                total=0.15, correct=False, correct_reward=0.0, format_ok=True, format_reward=0.15,
                length_penalty=0.0, loop_detected=False, unclosed_think=False, loop_penalty=0.0,
                pred="5", think_tokens=20, total_tokens=30,
            )
        return RewardBreakdown(
            total=-0.6, correct=False, correct_reward=0.0, format_ok=False, format_reward=0.0,
            length_penalty=0.0, loop_detected=True, unclosed_think=False, loop_penalty=-0.6,
            pred=None, think_tokens=10, total_tokens=15,
        )

    res_all_wrong_shaped = train_grpo.collect_dynamic_rollout_groups(
        _DummyPool(),
        n_slots=1,
        max_resample_attempts=1,
        generate_fn=_gen_8,
        score_fn=_score_all_wrong_with_var,
    )
    assert len(res_all_wrong_shaped["effective_groups"]) == 1
    assert res_all_wrong_shaped["zero_var_skipped"] == 0

    # True zero-variance all-wrong group (identical rewards) IS rejected.
    def _score_all_wrong_zero_var(_pr, _comp_ids):
        return RewardBreakdown(
            total=0.15, correct=False, correct_reward=0.0, format_ok=True, format_reward=0.15,
            length_penalty=0.0, loop_detected=False, unclosed_think=False, loop_penalty=0.0,
            pred="5", think_tokens=20, total_tokens=30,
        )

    res_zero_var = train_grpo.collect_dynamic_rollout_groups(
        _DummyPool(),
        n_slots=1,
        max_resample_attempts=1,
        generate_fn=_gen_8,
        score_fn=_score_all_wrong_zero_var,
    )
    assert len(res_zero_var["effective_groups"]) == 0
    assert res_zero_var["zero_var_skipped"] >= 2

    # Mixed 1/8 correct + 7/8 wrong group IS kept.
    def _score_mixed(_pr, comp_ids):
        cid = comp_ids[0] - 10
        is_ok = cid == 0
        return RewardBreakdown(
            total=1.15 if is_ok else 0.15,
            correct=is_ok,
            correct_reward=1.0 if is_ok else 0.0,
            format_ok=True,
            format_reward=0.15,
            length_penalty=0.0,
            loop_detected=False,
            unclosed_think=False,
            loop_penalty=0.0,
            pred="4" if is_ok else "5",
            think_tokens=20,
            total_tokens=30,
        )

    res_mixed = train_grpo.collect_dynamic_rollout_groups(
        _DummyPool(),
        n_slots=1,
        max_resample_attempts=1,
        generate_fn=_gen_8,
        score_fn=_score_mixed,
    )
    assert len(res_mixed["effective_groups"]) == 1


def test_p0_11_merge_wise_ft_max_trained_loops_and_dim_guard(tmp_path: Path):
    torch.manual_seed(111)
    cfg_a = _tiny_v2_cfg(use_engram=False, dim=64, max_trained_loops=4)
    cfg_b = _tiny_v2_cfg(use_engram=False, dim=64, max_trained_loops=8)
    m_a = LoopedTransformer(cfg_a)
    m_b = LoopedTransformer(cfg_b)

    p_a = tmp_path / "ckpt_a.pt"
    p_b = tmp_path / "ckpt_b.pt"
    p_out = tmp_path / "ckpt_merged.pt"
    torch.save({"config": cfg_a.to_dict(), "model_state_dict": m_a.state_dict(), "step": 100}, p_a)
    torch.save({"config": cfg_b.to_dict(), "model_state_dict": m_b.state_dict(), "step": 200}, p_b)

    merged = merge_wise_ft.merge_checkpoints([p_a, p_b], p_out, alpha=0.5)
    assert merged["config"]["max_trained_loops"] == 8

    # Mismatched dim must raise ValueError.
    cfg_bad = _tiny_v2_cfg(use_engram=False, dim=128, n_heads=8, n_kv_heads=4, max_trained_loops=4)
    m_bad = LoopedTransformer(cfg_bad)
    p_bad = tmp_path / "ckpt_bad.pt"
    torch.save({"config": cfg_bad.to_dict(), "model_state_dict": m_bad.state_dict(), "step": 100}, p_bad)
    with pytest.raises(ValueError):
        merge_wise_ft.merge_checkpoints([p_a, p_bad], tmp_path / "ckpt_fail.pt", alpha=0.5)


# ---------------------------------------------------------------------------
# P0-12: fused_add_rms_norm Tiling Config & CUDA Parity
# ---------------------------------------------------------------------------


def test_p0_12_fused_add_rms_norm_config_single_pass_up_to_1024():
    # Policy (step 2b spec 3a): D <= 1024 (incl. non-pow2 576/768) uses
    # SINGLE_PASS with BLOCK_D=1024, num_warps=4 so rows and dw_acc stay in
    # registers; halving HBM reads on this bandwidth-bound norm beats the
    # masked idle lanes. Larger D falls back to multi-pass divisor tiles.
    for D in (512, 576, 768, 1024):
        single_pass, block_d, num_warps = _select_add_rms_norm_config(D)
        assert single_pass is True, f"D={D} must be single-pass"
        assert block_d == 1024, f"D={D} block_d={block_d}, expected 1024"
        assert num_warps == 4, f"D={D} num_warps={num_warps}, expected 4"
    for D in (1088, 1152, 1280, 1536, 2048):
        single_pass, block_d, _ = _select_add_rms_norm_config(D)
        assert single_pass is False, f"D={D} must be multi-pass"
        assert D % block_d == 0, f"D={D} not cleanly divisible by block_d={block_d}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [576, 768])
def test_p0_12_fused_add_rms_norm_cuda_parity(D: int):
    torch.manual_seed(112 + D)
    dev = torch.device("cuda")
    x = torch.randn(4, 17, D, device=dev, dtype=torch.float32, requires_grad=True)
    res = torch.randn(4, 17, D, device=dev, dtype=torch.float32, requires_grad=True)
    w = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)

    y, h_out = fused_add_rms_norm(x, res, w, eps=1e-6)
    gy = torch.randn_like(y)
    gh = torch.randn_like(h_out)
    ((y * gy).sum() + (h_out * gh).sum()).backward()

    x_r = x.detach().clone().requires_grad_(True)
    res_r = res.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    h_r = x_r + res_r
    y_r = F.rms_norm(h_r, (D,), w_r, 1e-6)
    ((y_r * gy).sum() + (h_r * gh).sum()).backward()

    torch.testing.assert_close(y, y_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_out, h_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res.grad, res_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w.grad, w_r.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# P0-13: Static Pre-Allocated LoopedKVCache Parity & num_loops Guard
# ---------------------------------------------------------------------------


def test_p0_13_static_looped_kv_cache_parity_and_num_loops_guard():
    torch.manual_seed(113)
    cfg = _tiny_v2_cfg(use_engram=True, engram_zero_init_conv=False)
    model = LoopedTransformer(cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        full_logits = model(ids, num_loops=2, return_logits=True).logits

        cache = LoopedKVCache(max_seq_len=32)
        out = model(ids[:, :5], num_loops=2, past_key_values=cache, use_cache=True, return_logits=True)
        # Record pre-allocated buffer data_ptrs to ensure O(1) in-place writes with zero realloc.
        first_key = next(iter(cache._kv_bufs))
        k_ptr_init = cache._kv_bufs[first_key][0].data_ptr()
        v_ptr_init = cache._kv_bufs[first_key][1].data_ptr()
        assert cache._kv_bufs[first_key][0].shape[2] == 32

        chunks = [out.logits]
        for t in range(5, 12):
            step_out = model(
                ids[:, t : t + 1],
                num_loops=2,
                past_key_values=cache,
                use_cache=True,
                return_logits=True,
            )
            chunks.append(step_out.logits)

        assert cache._kv_bufs[first_key][0].data_ptr() == k_ptr_init
        assert cache._kv_bufs[first_key][1].data_ptr() == v_ptr_init
        torch.testing.assert_close(torch.cat(chunks, dim=1), full_logits, atol=1e-5, rtol=1e-5)

        # Switching num_loops mid-decode on the same cache must raise ValueError.
        with pytest.raises(ValueError, match="num_loops"):
            model(ids[:, 11:12], num_loops=4, past_key_values=cache, use_cache=True)
