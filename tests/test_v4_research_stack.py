"""Comprehensive CPU unit tests for the 3-Run Research Swarm v4 implementation.

Covers:
  - Phase-0 live bugfixes (triton_kd gamma clamp, fp8 32-align + down_proj guard,
    r_min_sup exit exclusion, fail-closed optimizer resume, LoopedKVCache snapshot/rollback)
  - Tier-0 zero-retrain wins (DRY, Min-P, think-gated XTC, ThinkLoopBreaker,
    Orthogonal LoopCD-Hidden, BPB/Brier/Rank_eff/phi diagnostics)
  - v4-Flagship Looped Core (PowLU m=3 across ALL 65,280 finite BF16 bit patterns,
    OLT tangential projection, DeltaLoop + Loop-muP, Conformal-G2 step conditioner,
    Signed Hermite-2 Quad-RBF output head, EngramTableV4 + EngramPLESite + Forking mask)
  - v4 Optimizers (PE-6, SAMuon-lite, MuonGS orthogonality, HybridPolarGradM,
    BF16 Row-Sparse Lazy Lion) & ABKD + SE-KD loss.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from chat import (
    ThinkLoopBreaker,
    apply_dry_penalty,
    apply_xtc_filter,
    sample_next_token,
)
from config import get_preset_config
from engram import EngramPLESite, EngramTableV4
from eval_mc import (
    compute_bpb,
    compute_effective_rank,
    compute_mc_brier_score,
    fit_loop_scaling_exponent,
)
from fp8_utils import audit_fp8_layers
from losses import abkd_topk_divergence
from model import (
    ConformalG2StepConditioner,
    LoopedKVCache,
    LoopedTransformer,
    apply_loopcd_hidden_orthogonal,
    olt_tangential_project,
    powlu_m3_gated,
)
from optim import (
    build_optimizer,
    hybrid_polar_gradm_step_param,
    load_optimizer_state_compat,
    muon_gs_project,
    row_sparse_lazy_lion_step_param,
    samuon_lite_boost,
    zeropower_via_polar_express6,
)
from triton_kd import compute_topk_kd_stats


def _tiny_v4_cfg(**overrides):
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
        default_num_loops=4,
        max_loops=8,
        engram_d_head=8,
        engram_2gram_primes=(31, 37),
        engram_3gram_primes=(41, 43),
        engram_dropout=0.0,
        use_fused_ops=False,
        eot_token_id=250,
    )
    base.update(overrides)
    return get_preset_config("looped_engram_50m_v4", **base)


def test_powlu_m3_zero_nans_all_finite_bf16_and_bounded():
    """Verify PowLU (m=3) produces 0 NaNs/Infs across all 65,280 finite BF16 bit patterns."""
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_bf16 = bits.view(torch.bfloat16)
    finite_mask = torch.isfinite(all_bf16)
    assert int(finite_mask.sum().item()) == 65280

    g = all_bf16[finite_mask].detach().clone().requires_grad_(True)
    u = torch.ones_like(g, requires_grad=True)
    y = powlu_m3_gated(g, u)
    assert torch.isfinite(y).all(), "PowLU forward produced NaN/Inf on finite BF16!"
    # Bounded activation check: phi_3(g) in [-0.30, +5.35] for all real g
    assert float(y.min().item()) > -0.35
    assert float(y.max().item()) < 5.40

    y.float().sum().backward()
    assert g.grad is not None and torch.isfinite(g.grad).all(), "PowLU d_gate NaN/Inf on BF16!"
    assert u.grad is not None and torch.isfinite(u.grad).all(), "PowLU d_up NaN/Inf on BF16!"

    # Check exact analytical points: phi_3(1) == SiLU(1) and phi_3(4) == SiLU(4)
    pts = torch.tensor([1.0, 4.0], dtype=torch.float32)
    y_pts = powlu_m3_gated(pts, torch.ones_like(pts))
    silu_pts = F.silu(pts)
    assert torch.allclose(y_pts, silu_pts, atol=1e-5)


def test_olt_tangential_projection_orthogonal_and_non_expansive():
    torch.manual_seed(0)
    z = torch.randn(2, 8, 64)
    d = torch.randn(2, 8, 64)
    d_perp = olt_tangential_project(d, z)
    dots = (d_perp * z).sum(dim=-1).abs()
    assert float(dots.max().item()) < 1e-4
    assert (d_perp.norm(dim=-1) <= d.norm(dim=-1) + 1e-5).all()


def test_conformal_g2_orthogonal_rotation_and_decay():
    sc = ConformalG2StepConditioner(dim=64, n_core_layers=2)
    with torch.no_grad():
        sc.rot_omega.fill_(0.7)
        sc.attn_delta.fill_(0.5)
    h = torch.randn(2, 6, 64)
    h_rot = sc.apply_exit_rotation(h, loop_idx=2)
    # Planar Givens rotation preserves L2 norm strictly
    assert torch.allclose(h_rot.norm(dim=-1), h.norm(dim=-1), atol=1e-5)
    # Asymptotic autonomy: scales approach 1.0 as loop_idx grows large
    s_early, _ = sc.get_scales(0, torch.float32)
    s_deep, _ = sc.get_scales(32, torch.float32)
    assert float((s_deep - 1.0).abs().max().item()) < 1e-5
    assert float((s_early - 1.0).abs().max().item()) > 0.1


def test_engram_v4_dual_split_ple_and_forking_mask():
    torch.manual_seed(1)
    tbl = EngramTableV4(
        vocab_size=256,
        d_uni=8,
        d_head=8,
        primes_2gram=(31, 37),
        primes_3gram=(41, 43),
        dropout=0.0,
        eot_token_id=250,
        use_count_sketch=True,
        freq_mask_tau=2,
    )
    # Sequence with repeated bigram (5, 6) appearing 3 times (>= tau=2)
    ids = torch.tensor([[5, 6, 7, 5, 6, 8, 5, 6]], dtype=torch.long)
    out_unmasked = tbl(ids)
    tbl.set_freq_mask_active(True, tau=2)
    out_masked = tbl(ids)
    # Raw unigram slice [:, :, :8] MUST stay 100% untouched under Forking mask!
    assert torch.equal(out_unmasked[:, :, :8], out_masked[:, :, :8])
    # Hashed n-gram slice [:, :, 8:] MUST be masked on repeated buckets!
    assert not torch.equal(out_unmasked[:, :, 8:], out_masked[:, :, 8:])
    assert float(out_masked[:, :, 8:].abs().sum().item()) < float(out_unmasked[:, :, 8:].abs().sum().item())

    # EngramPLESite loop-depth decay exp(-decay * r)
    site = EngramPLESite(engram_dim=tbl.engram_dim, dim=64, loop_depth_decay=0.5, use_fused_ops=False)
    h = torch.randn(1, 8, 64)
    v = site.precompute_v(out_unmasked)
    d0, _ = site.forward_residual(h, None, v, loop_idx=0)
    d4, _ = site.forward_residual(h, None, v, loop_idx=4)
    assert torch.allclose(d4, d0 * math.exp(-2.0), atol=1e-5)


def test_v4_model_end_to_end_quad_rbf_rmin_and_kv_rollback():
    torch.manual_seed(42)
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    assert model.prelude_gate is None  # deleted under conformal_g2
    assert model.core[0].post_attn_norm is None  # deleted under DeltaLoop
    assert model.emb_proj_quad is not None

    # Fixed-R_ref=4 Loop-muP scale check
    expected_s = 1.0 / (4.0 * math.sqrt(2.0 * cfg.n_core_layers))
    assert math.isclose(float(model.core[0].delta_loop_scale.item()), expected_s, rel_tol=1e-5)

    x = torch.randint(0, 200, (2, 12))
    y = torch.randint(0, 200, (2, 12))

    # r_min_sup=1 => exit 0 excluded -> only 3 supervised exits for R=4
    out = model(x, targets=y, return_core_states=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.exit_losses is not None and len(out.exit_losses) == 3
    assert out.core_states is not None and len(out.core_states) == 4

    out.loss.backward()
    # Pass 2B: emb_proj_quad is a slice view of the fused emb_proj_out_quad parameter.
    assert model.emb_proj_out_quad.weight.grad is not None
    assert model.quad_c_det.grad is not None
    assert model.core[0].delta_gate_up.weight.grad is not None

    # Quad-RBF chunked CE vs materialized logits CE exact parity
    model.eval()
    with torch.no_grad():
        o_logits = model(x, targets=y, return_logits=True, deep_supervision="final_only")
        o_chunk = model(x, targets=y, return_logits=False, deep_supervision="final_only")
        assert torch.allclose(o_logits.final_loss, o_chunk.final_loss, atol=1e-4)

        # Adaptive Orthogonal LoopCD-Hidden works cleanly
        o_ortho = model(x, return_logits=True, loopcd_mode="hidden_ortho", loopcd_early_loop=2, loopcd_alpha=0.5)
        assert o_ortho.logits is not None and torch.isfinite(o_ortho.logits).all()

        # LoopedKVCache snapshot/rollback bit-exact parity
        cache = LoopedKVCache(max_seq_len=32)
        _ = model(x[:1, :6], past_key_values=cache, use_cache=True)
        snap = cache.snapshot()
        o_after_1 = model(x[:1, 6:8], past_key_values=cache, use_cache=True)
        cache.rollback(snap)
        o_after_2 = model(x[:1, 6:8], past_key_values=cache, use_cache=True)
        assert torch.allclose(o_after_1.logits, o_after_2.logits, atol=1e-5)


def test_v4_optimizers_muongs_pe6_samuon_hpgm_lazy_lion():
    torch.manual_seed(7)
    # 1. PE-6 + SAMuon-lite + MuonGS orthogonality
    W = torch.randn(32, 64)
    U = torch.randn(32, 64)
    O_pe6 = zeropower_via_polar_express6(U)
    # Near-unit singular values: O O^T ~ I
    gram_err = (O_pe6 @ O_pe6.t() - torch.eye(32)).abs().max().item()
    assert gram_err < 0.25
    O_sa = samuon_lite_boost(O_pe6, U, gamma=2.5)
    assert float(O_sa.norm().item()) > float(O_pe6.norm().item()) * 1.5
    O_gs = muon_gs_project(O_sa, W)
    # Exact Gram-Schmidt orthogonality <O_gs, W>_F == 0 while preserving bulk boost!
    assert abs(float((O_gs * W).sum().item())) < 1e-4
    assert float(O_gs.norm().item()) > float(O_pe6.norm().item()) * 1.4

    # 2. HybridPolarGradM (-50% state: single momentum_buffer)
    p_head = torch.nn.Parameter(torch.randn(128, 16))
    p_head.grad = torch.randn_like(p_head)
    st_hp: dict = {}
    w_before = p_head.detach().clone()
    hybrid_polar_gradm_step_param(p_head, st_hp, lr=1e-3, center=True)
    assert list(st_hp.keys()) == ["momentum_buffer"]
    assert not torch.equal(p_head.detach(), w_before) and torch.isfinite(p_head).all()

    # 3. BF16 Row-Sparse Lazy Lion (-75% opt VRAM, leaves untouched rows bit-identical)
    p_eng = torch.nn.Parameter(torch.randn(64, 16))
    g_eng = torch.zeros_like(p_eng)
    g_eng[[3, 17]] = torch.randn(2, 16)
    p_eng.grad = g_eng
    st_ll: dict = {}
    orig = p_eng.detach().clone()
    row_sparse_lazy_lion_step_param(p_eng, st_ll, lr=1e-2)
    assert st_ll["exp_avg"].dtype == torch.bfloat16
    assert "exp_avg_sq" not in st_ll
    # Untouched row 0 must be bit-for-bit unchanged; touched row 3 must change.
    assert torch.equal(p_eng.detach()[0], orig[0])
    assert not torch.equal(p_eng.detach()[3], orig[3])

    # 4. Full build_optimizer + fail-closed strict_manifest=True
    cfg = _tiny_v4_cfg()
    model = LoopedTransformer(cfg)
    opt = build_optimizer(
        model,
        optimizer_name="muon",
        use_muon_gs=True,
        use_pe6=True,
        samuon_gamma=2.5,
        engram_lazy_lion=True,
    )
    x = torch.randint(0, 200, (1, 8))
    y = torch.randint(0, 200, (1, 8))
    model(x, targets=y).loss.backward()
    opt.step()
    # Mismatched saved state must raise under strict_manifest=True
    bad_sd = {"param_groups": [{"name": "bogus", "params": []}], "state": {}}
    with pytest.raises(RuntimeError, match="Fail-closed"):
        load_optimizer_state_compat(opt, bad_sd, model, strict_manifest=True)


def test_phase0_kd_gamma_clamp_abkd_fp8_tier0_samplers_and_metrics():
    # 1. triton_kd gamma clamp prevents 10^7 explosion when q_s -> 0
    s_lp = torch.tensor([[-1e-6, -20.0]], dtype=torch.float32)  # m_s ~ 1.0 => q_s ~ 1e-6
    t_lp = torch.tensor([[-0.7, -1.0]], dtype=torch.float32)    # tau_t > 0
    lse_t = torch.zeros(1, dtype=torch.float32)
    _, a_kl, b_kl = compute_topk_kd_stats(
        s_lp, lse_t, t_lp, temperature=1.0, tail_bucket=True, kl_mode="forward", skew_alpha=0.1
    )
    assert float(b_kl.abs().max().item()) <= 101.0
    assert torch.isfinite(a_kl).all()

    # 2. ABKD divergence + SE-KD
    logits = torch.randn(4, 32, requires_grad=True)
    logp = F.log_softmax(logits.detach(), dim=-1)
    top_lp, top_idx = torch.topk(logp, 8, dim=-1)
    d_same = abkd_topk_divergence(logits, top_idx, top_lp, alpha_ab=0.7, beta_ab=0.3, se_kd_keep_frac=0.5)
    assert float(d_same.item()) < 1e-5
    d_diff = abkd_topk_divergence(logits + 1.5, top_idx, top_lp, alpha_ab=0.7, beta_ab=0.3, se_kd_keep_frac=0.5)
    assert float(d_diff.item()) > 0.0
    d_diff.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 3. FP8 32-alignment & down_proj guard
    cfg_bad = get_preset_config("looped_engram_50m", vocab_size=256, d_ff=1424, use_engram=False)
    m_bad = LoopedTransformer(cfg_bad)
    a32 = audit_fp8_layers(m_bad, require_32_aligned=True, guard_down_proj=True)
    assert all(e["aligned_32"] for e in a32["selected_layers"])
    assert not any(e["fqn"].endswith(".ffn.down_proj") for e in a32["selected_layers"])

    # 4. Tier-0 DRY, Min-P, think-gated XTC, ThinkLoopBreaker
    scores = torch.zeros(20)
    scores[5] = 2.0
    penalized = apply_dry_penalty(scores.clone(), [1, 2, 5, 9, 1, 2], multiplier=0.8, base=1.75, allowed_length=2)
    assert float(penalized[5].item()) < 2.0

    # Think-gated XTC: disabled inside <think>, active outside <think>
    xtc_in = torch.tensor([3.0, 2.8, 0.0, 0.0])
    assert torch.equal(apply_xtc_filter(xtc_in, threshold=0.1, probability=1.0, in_think=True), xtc_in)
    xtc_out = apply_xtc_filter(xtc_in, threshold=0.1, probability=1.0, in_think=False)
    assert torch.isneginf(xtc_out[0]) and not torch.isneginf(xtc_out[1])

    # sample_next_token with DRY + Min-P + XTC runs cleanly
    tok = sample_next_token(
        torch.randn(32), generated_ids=[1, 2, 3, 1, 2], temperature=0.8, min_p=0.05, dry_multiplier=0.8, xtc_probability=0.5
    )
    assert 0 <= tok < 32

    breaker = ThinkLoopBreaker(window=12, repeat_threshold=0.5, streak_limit=2)
    triggered = False
    for t in [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]:
        if breaker.update(t, in_think=True):
            triggered = True
            break
    assert triggered

    # 5. Low-variance eval_mc diagnostics
    assert math.isclose(compute_bpb(math.log(2.0) * 10, 10), 1.0, rel_tol=1e-6)
    assert compute_mc_brier_score([[0.0, -100.0]], [0]) < 1e-6
    assert compute_effective_rank(torch.cat([torch.eye(16), -torch.eye(16)], dim=0)) > 0.99
    assert fit_loop_scaling_exponent({2: 3.0, 4: 2.7, 8: 2.4}) > 0.5

    # 6. Orthogonal LoopCD-Hidden helper
    hf = torch.tensor([[1.0, 1.0]])
    he = torch.tensor([[1.0, 0.0]])
    h_cd = apply_loopcd_hidden_orthogonal(hf, he, alpha=1.0)
    assert torch.allclose(h_cd, torch.tensor([[1.0, 2.0]]), atol=1e-5)
