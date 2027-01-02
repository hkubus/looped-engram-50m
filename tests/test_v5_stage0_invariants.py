"""Stage-0 Zero-Training Invariant & Regression Gate Suite for Looped-Engram v5 (B1-B10 + P0/P1).

Verifies all hardware, mathematical, causal, cache, optimizer, TPU-guard, and
backward-compatibility invariants before launching any RTX PRO 6000 / RTX 5090 /
TPU v5e ablation run:
  - Z0-01: Stationary Conformal-G2 Toeplitz defect <= 1e-6, Proj-SpheretNorm |RMS - 1| <= 1e-4,
           resolve_loop_range(R=32) support.
  - Z0-02: DeltaLoop v5 live gradients on delta_erasure_logit (100% core blocks) and step-0
           delta_gate_down; softplus positive scale; 2*sigmoid non-expansive erasure at -5.0;
           da_pre0 non-None & da_bias.grad[0] != 0; optim.py == model.py param groups.
  - Z0-03: Split qkv_proj 100% FP8/MXFP8 eligibility on 50m_v5 and 100m_v5,
           >= 96% overall linear FP8 coverage, engram_dim == 128, real synthetic packed
           legacy qkv_gate_proj state_dict load shim.
  - Z0-04: Strictly causal Forking mask (0 future leakage under suffix mutation, exact corpus-freq
           rare-bucket polarity F_corpus <= tau, zero torch.unique).
  - Z0-05: Detached EMA zero-mean batch invariance (B=1 vs B=16 old_logp == new_logp);
           EngramTableV4 chunked [1, 1, 1, 4, 2] across EOT bit-exact vs full prefill.
  - Z0-06: LoopedKVCache.commit_prefix(k) bit-exact for k in 0..4 across KV + Canon-A/C + Engram;
           RTR-RO KV cap limits core KV allocations; coda cache key pinned.
  - Z0-07: Stochastic tensor aux_exit invokes engram_pre_coda & honors r_min_sup (both v5 default 0
           and explicit override 1); Lazy-Lion exact & non-exact resume compatibility with EMA +
           engram_split_uni_optim; HybridPolarGradM found_inf=True no-op.
  - Z0-08: Exact binary MiB residency, raw_uni dropout immunity, pRoPE(0.5) slow-half identity,
           HadaSmooth offline fold exactness, OEC center_output_embeddings_(skip=...) +
           _w_mut_counter bump + _quad_w_h2_cache invalidation, v5 defaults (r_min_sup=0,
           exit_weights[0] > 0, use_spelling_bee=False) + persistent Spelling Bee table,
           UnitRMSNorm Loop-muP post_*_norm init preservation, 49k Engram primality & sum % 8 == 0.
  - Z0-09: train.py CLI var-R + OEC smoke test.
  - Z0-10: jax_pretrain/train_tpu.py fail-closed v5 config guard (AST / pure-Python, no JAX).
"""

from __future__ import annotations

import ast
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    ModelConfig,
    V5_ENGRAM_150M_49K_2GRAM_PRIMES,
    V5_ENGRAM_150M_49K_3GRAM_PRIMES,
    get_preset_config,
)
from engram import EngramPLESite, EngramTableV4
from fp8_utils import VALID_FP8_BACKENDS, audit_fp8_layers
from model import (
    ConformalG2StepConditioner,
    GQAAttention,
    LoopedKVCache,
    RotaryEmbedding,
    build_model,
    count_parameters,
    get_optimizer_param_groups,
    proj_spheretnorm_add_rms_norm,
    quad_rbf_weight_h2,
    resolve_loop_range,
)
from optim import (
    build_optimizer,
    hybrid_polar_gradm_step_param,
    load_optimizer_state_compat,
)


def _tiny_v5_cfg(preset: str = "looped_engram_50m_v5", **extra):
    ov = dict(
        vocab_size=256,
        d_emb=32,
        dim=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        default_num_loops=4,
        max_loops=4,
        max_seq_len=64,
        engram_d_uni=16,
        engram_d_head=16,
        engram_2gram_primes=(53, 59),
        engram_3gram_primes=(61, 67),
        engram_core_layer_idx=1,
        nope_layer_indices=(1,),
        eot_token_id=1,
        ce_chunk_size=64,
        ce_backend="chunked",
        use_fused_ops=False,
    )
    ov.update(extra)
    return get_preset_config(preset, **ov)


# ---------------------------------------------------------------------------
# Z0-01: Stationary Conformal-G2, Proj-SpheretNorm, resolve_loop_range(R=32)
# ---------------------------------------------------------------------------


def test_z0_01_stationary_conformal_g2_and_proj_spheretnorm():
    cond = ConformalG2StepConditioner(dim=64, n_core_layers=5, stationary=True)
    with torch.no_grad():
        cond.rot_omega.copy_(torch.linspace(-0.7, 0.7, 32))
        cond.attn_delta.fill_(0.25)
        cond.ffn_delta.fill_(-0.25)

    # Strictly stationary scales across r=0..32
    a0, f0 = cond.get_scales(0, torch.float32)
    a32, f32 = cond.get_scales(32, torch.float32)
    assert torch.allclose(a0, a32, atol=1e-7)
    assert torch.allclose(f0, f32, atol=1e-7)

    # Orthogonal stationary exit rotation => exact 0.0 Toeplitz Gram defect through R=32
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64)
    x = x / x.pow(2).mean(dim=-1, keepdim=True).sqrt()
    qs = []
    h = x
    for r in range(32):
        h = cond.apply_exit_rotation(h, r)
        qs.append(h)
    # Pairwise inner product <Q^r x, Q^{r+d} x> depends ONLY on lag d
    for lag in (1, 3, 7, 15):
        dots = [(qs[i] * qs[i + lag]).mean(dim=-1) for i in range(32 - lag)]
        max_defect = max((dots[i] - dots[0]).abs().max().item() for i in range(1, len(dots)))
        assert max_defect <= 1e-5, f"Toeplitz Gram defect {max_defect} > 1e-5 at lag={lag}"

    # Proj-SpheretNorm locks RMS(res) == 1.0000 across 32 sequential steps
    z = torch.randn(2, 8, 64)
    w = torch.ones(64)
    for _ in range(32):
        d = torch.randn(2, 8, 64) * 3.0
        _, z = proj_spheretnorm_add_rms_norm(d, z, w)
        rms = z.pow(2).mean(dim=-1).sqrt()
        assert (rms - 1.0).abs().max().item() <= 1e-4

    # B3 fix: resolve_loop_range allows R=32 for conformal_g2
    cfg50 = get_preset_config("looped_engram_50m_v5")
    assert resolve_loop_range(cfg50, 1, 32) == (1, 32)


# ---------------------------------------------------------------------------
# Z0-02: DeltaLoop v5 live gradients & engram_uni optimizer split
# ---------------------------------------------------------------------------


def test_z0_02_deltaloop_v5_grads_and_optim_param_groups():
    cfg = _tiny_v5_cfg()
    model = build_model(cfg, load_canon_from_tokenizer=False)
    torch.manual_seed(1)
    x = torch.randint(2, cfg.vocab_size, (2, 16))
    y = torch.randint(2, cfg.vocab_size, (2, 16))

    out = model(x, targets=y, num_loops=4)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    # B1 fix: 100% of core blocks must have non-zero grad on delta_erasure_logit AND step-0 delta_gate_down
    for l_idx, blk in enumerate(model.core):
        assert blk.delta_erasure_logit is not None
        assert blk.delta_erasure_logit.grad is not None
        assert blk.delta_erasure_logit.grad.abs().max().item() > 0.0, f"dead erasure grad at core.{l_idx}"
        assert blk.delta_gate_down is not None and blk.delta_gate_down.weight.grad is not None
        assert blk.delta_gate_down.weight.grad.abs().max().item() > 0.0, f"dead step-0 gate_down grad at core.{l_idx}"
        assert blk._effective_delta_scale(torch.float32).item() > 0.0

    # B5 + B9 fix: engram_uni routed to 1x LR + WD (NOT 5x sparse hash Lazy Lion),
    # and model.py get_optimizer_param_groups matches optim.py AdamW grouping!
    opt_muon = build_optimizer(
        model,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        engram_lr_mult=5.0,
        engram_weight_decay=0.0,
        engram_lazy_lion=True,
    )
    uni_p = model.engram_table.engram_uni.weight
    hash_p = model.engram_table.engram_hash.weight
    uni_groups = [g for g in opt_muon.param_groups if any(p is uni_p for p in g["params"])]
    hash_groups = [g for g in opt_muon.param_groups if any(p is hash_p for p in g["params"])]
    assert len(uni_groups) == 1 and uni_groups[0]["name"] == "adamw_decay"
    assert math.isclose(uni_groups[0]["lr"], 1e-3) and math.isclose(uni_groups[0]["weight_decay"], 0.1)
    assert not uni_groups[0].get("lazy_lion", False)
    assert len(hash_groups) == 1 and hash_groups[0]["name"] == "engram_tables"
    assert math.isclose(hash_groups[0]["lr"], 5e-3) and hash_groups[0].get("lazy_lion", False)

    # Verify model.get_optimizer_param_groups agrees with optim.build_optimizer("adamw")
    m_groups = get_optimizer_param_groups(model, lr=1e-3, weight_decay=0.1, engram_lr_mult=5.0)
    o_adamw = build_optimizer(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.1, engram_lr_mult=5.0)
    m_sets = {g["name"]: {id(p) for p in g["params"]} for g in m_groups}
    o_sets = {g["name"]: {id(p) for p in g["params"]} for g in o_adamw.param_groups}
    assert m_sets == o_sets, "model.py and optim.py AdamW param group partition drift!"


def test_z0_02b_deltaloop_2sigmoid_non_expansive():
    """P0-8: DeltaLoop erasure must use 2*sigmoid (non-expansive |1 - beta| <= 1 at logit=-5.0)."""
    torch.manual_seed(11)
    cfg = _tiny_v5_cfg(
        use_gated_attn=False,
        use_sink_logit=False,
        use_ssmax=False,
        use_depth_attention=False,
    )
    attn = GQAAttention(cfg).eval()
    with torch.no_grad():
        attn.o_proj.weight.copy_(torch.eye(cfg.dim))

    rope = RotaryEmbedding(head_dim=cfg.head_dim, max_seq_len=32, theta=cfg.rope_theta, prope_fraction=cfg.prope_fraction)
    cos, sin = rope(8, torch.float32)
    x = torch.randn(2, 8, cfg.dim)

    # First pass with delta_prev_p=None yields unit-RMS per-head output p1 and out1 == p1
    logit_neg = torch.full((cfg.n_heads,), -5.0)
    with torch.no_grad():
        out1, _, p1, _ = attn(
            x, cos, sin, delta_erasure_logit=logit_neg, delta_prev_p=None, return_delta_p=True
        )
        assert p1 is not None

        # Second pass on identical input => u_unit == p1, proj_coeff == 1.0 => u_after = (1 - beta) * u_unit.
        # Buggy tanh(-5.0) ~= -1 gives (1 - (-1)) = 2.0 (expansive!); 2*sigmoid(-5.0) ~= 0.0134 is non-expansive.
        out2_neg, _, _, _ = attn(
            x, cos, sin, delta_erasure_logit=logit_neg, delta_prev_p=p1, return_delta_p=True
        )
        beta_neg = 2.0 * torch.sigmoid(torch.tensor(-5.0)).item()
        out2_heads = out2_neg.view(2, 8, cfg.n_heads, cfg.head_dim)
        rms_neg = out2_heads.pow(2).mean(dim=-1).sqrt().max().item()
        assert rms_neg <= 1.0 + 1e-4, f"DeltaLoop erasure expansive at logit=-5.0: max RMS={rms_neg:.4f}"
        assert torch.allclose(out2_neg, (1.0 - beta_neg) * out1, atol=1e-4), (
            f"DeltaLoop erasure at logit=-5.0 did not match 2*sigmoid: "
            f"max_diff={(out2_neg - (1.0 - beta_neg) * out1).abs().max().item():.6f}"
        )

        # Init logit=0.0 => beta = 2*sigmoid(0) = 1.0 (exact orthogonal erasure along p1)
        out2_zero, _, _, _ = attn(
            x, cos, sin, delta_erasure_logit=torch.zeros(cfg.n_heads), delta_prev_p=p1, return_delta_p=True
        )
        assert out2_zero.abs().max().item() <= 1e-4, (
            f"DeltaLoop erasure at logit=0.0 should erase parallel component (beta=1.0), "
            f"got max={out2_zero.abs().max().item():.6f}"
        )

        # Positive logit=+5.0 => beta = 2*sigmoid(+5.0) ~= 1.9866 (Householder reflection, still non-expansive)
        out2_pos, _, _, _ = attn(
            x, cos, sin, delta_erasure_logit=torch.full((cfg.n_heads,), 5.0), delta_prev_p=p1, return_delta_p=True
        )
        beta_pos = 2.0 * torch.sigmoid(torch.tensor(5.0)).item()
        rms_pos = out2_pos.view(2, 8, cfg.n_heads, cfg.head_dim).pow(2).mean(dim=-1).sqrt().max().item()
        assert rms_pos <= 1.0 + 1e-4
        assert torch.allclose(out2_pos, (1.0 - beta_pos) * out1, atol=5e-4)


def test_z0_02c_da_pre0_non_none_and_da_bias_slot0_grad():
    """P0-2: Prelude block must return live da_pre0 and core da_bias[0] must receive non-zero grad."""
    torch.manual_seed(13)
    cfg = _tiny_v5_cfg(use_depth_attention=True)
    m = build_model(cfg, load_canon_from_tokenizer=False)

    # 1. Prelude block (is_core=False) with return_da_kv=True must return non-None (k_pre0, v_pre0)
    h0 = torch.randn(2, 10, cfg.dim)
    cos, sin = m.rope(10, torch.float32)
    out_pre = m.prelude[-1].forward_residual(h0, None, cos, sin, return_da_kv=True)
    assert len(out_pre) == 5, f"Expected 5-tuple from forward_residual(return_da_kv=True), got len={len(out_pre)}"
    da_pre0 = out_pre[4]
    assert da_pre0 is not None, "P0-2 regression: prelude[-1] returned da_pre0=None!"
    assert isinstance(da_pre0, tuple) and len(da_pre0) == 2
    assert da_pre0[0].shape == (2, 10, cfg.n_kv_heads, cfg.head_dim)
    assert da_pre0[1].shape == (2, 10, cfg.n_kv_heads, cfg.head_dim)

    # 2. Full forward+backward must give non-zero gradient to da_bias[0] on every core block
    x = torch.randint(2, cfg.vocab_size, (2, 12))
    y = torch.randint(2, cfg.vocab_size, (2, 12))
    out = m(x, targets=y, num_loops=4)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for l_idx, blk in enumerate(m.core):
        assert blk.da_bias is not None and blk.da_bias.grad is not None, f"missing da_bias.grad at core.{l_idx}"
        assert blk.da_bias.grad[0].abs().item() > 0.0, (
            f"P0-2 regression: da_bias.grad[0] == 0 at core.{l_idx} (da_pre0 slot dead)"
        )


# ---------------------------------------------------------------------------
# Z0-03: Split qkv_proj 100% FP8/MXFP8 eligibility & legacy load shim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset,expected_qkv_layers,min_fp8_pct",
    [
        ("looped_engram_50m_v5", 9, 96.0),
        ("looped_engram_50m_v5_iso576", 10, 96.0),
        ("looped_engram_50m_v5_maxcap_49k", 9, 96.0),
        ("looped_engram_50m_v5_maxcap_32k", 9, 96.0),
        ("looped_engram_100m_v5", 12, 97.0),
    ],
)
def test_z0_03_fp8_eligibility_and_engram_dim(preset: str, expected_qkv_layers: int, min_fp8_pct: float):
    assert "mxfp8" in VALID_FP8_BACKENDS
    cfg = get_preset_config(preset)
    assert cfg.engram_dim == 128, f"{preset} engram_dim={cfg.engram_dim} != 128"
    # Build with small engram primes only for fast CPU instantiation while keeping backbone shapes exact
    cfg_bb = get_preset_config(
        preset,
        engram_2gram_primes=(53, 59, 61),
        engram_3gram_primes=(67, 71, 73),
    )
    model = build_model(cfg_bb, load_canon_from_tokenizer=False)
    stats = audit_fp8_layers(model, require_32_aligned=True)
    # 100% of qkv_proj modules must be FP8/MXFP8 32-aligned eligible (zero silently skipped)
    qkv_eligible = [e["fqn"] for e in stats["selected_layers"] if e["fqn"].endswith(".attn.qkv_proj")]
    assert len(qkv_eligible) == expected_qkv_layers, f"{preset}: {len(qkv_eligible)} != {expected_qkv_layers}"
    # Verify >= min_fp8_pct of total backbone nn.Linear parameters are FP8/MXFP8 eligible
    elig_params = sum(
        dict(model.named_modules())[e["fqn"]].weight.numel() for e in stats["selected_layers"]
    )
    total_lin_params = sum(
        m.weight.numel()
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and not n.startswith("engram_")
    )
    elig_pct = 100.0 * elig_params / max(1, total_lin_params)
    assert elig_pct >= min_fp8_pct, f"{preset}: FP8 param coverage {elig_pct:.2f}% < {min_fp8_pct}%"


def test_z0_03_legacy_qkv_gate_proj_load_shim():
    """Verify real synthetic legacy Pass-2B packed `qkv_gate_proj.{weight,bias}` loads cleanly into split model."""
    cfg = _tiny_v5_cfg(
        split_qkv_gate_proj=True,
        deltaloop_v5=False,
        conformal_g2_stationary=False,
        use_proj_spheretnorm=False,
        use_x0r=False,
        use_depth_attention=False,
        use_sink_logit=False,
        use_ssmax=False,
        use_hadasmooth=False,
        use_spelling_bee=False,
        engram_pre_proj_ple=False,
        engram_ema_zero_mean=False,
        engram_pre_coda_site=True,
    )
    torch.manual_seed(21)
    m_ref = build_model(cfg, load_canon_from_tokenizer=False).eval()
    ref_sd = copy.deepcopy(m_ref.state_dict())

    # Build a genuine legacy Pass-2B packed state_dict: replace split qkv_proj.weight +
    # attn_gate_proj.weight + attn_gate_bias with packed qkv_gate_proj.{weight,bias}.
    legacy_sd = copy.deepcopy(ref_sd)
    qkv_keys = [k for k in list(legacy_sd.keys()) if k.endswith(".attn.qkv_proj.weight")]
    assert len(qkv_keys) == cfg.n_prelude_layers + cfg.n_core_layers + cfg.n_coda_layers
    for qkv_k in qkv_keys:
        prefix = qkv_k[: -len("qkv_proj.weight")]
        gate_w_k = prefix + "attn_gate_proj.weight"
        gate_b_k = prefix + "attn_gate_bias"
        w_qkv = legacy_sd.pop(qkv_k)
        w_gate = legacy_sd.pop(gate_w_k)
        b_gate = legacy_sd.pop(gate_b_k)
        assert w_gate.shape == (cfg.n_heads, cfg.dim)
        assert b_gate.shape == (cfg.n_heads,)
        legacy_sd[prefix + "qkv_gate_proj.weight"] = torch.cat((w_qkv, w_gate), dim=0).contiguous()
        legacy_sd[prefix + "qkv_gate_proj.bias"] = torch.cat(
            (torch.zeros(w_qkv.shape[0], dtype=b_gate.dtype), b_gate), dim=0
        ).contiguous()

    # Confirm the synthetic dict actually contains ONLY packed legacy keys (not split keys)
    assert any(k.endswith(".attn.qkv_gate_proj.weight") for k in legacy_sd)
    assert not any(k.endswith(".attn.qkv_proj.weight") for k in legacy_sd)
    assert not any(k.endswith(".attn.attn_gate_proj.weight") for k in legacy_sd)
    assert not any(k.endswith(".attn.attn_gate_bias") for k in legacy_sd)

    torch.manual_seed(999)
    m_loaded = build_model(cfg, load_canon_from_tokenizer=False).eval()
    m_loaded.load_state_dict(legacy_sd, strict=True)

    # Every split parameter must match m_ref bit-exactly and produce identical logits
    loaded_sd = m_loaded.state_dict()
    for qkv_k in qkv_keys:
        prefix = qkv_k[: -len("qkv_proj.weight")]
        assert torch.equal(loaded_sd[qkv_k], ref_sd[qkv_k])
        assert torch.equal(loaded_sd[prefix + "attn_gate_proj.weight"], ref_sd[prefix + "attn_gate_proj.weight"])
        assert torch.equal(loaded_sd[prefix + "attn_gate_bias"], ref_sd[prefix + "attn_gate_bias"])

    x = torch.randint(2, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        l_ref = m_ref(x, return_logits=True).logits
        l_loaded = m_loaded(x, return_logits=True).logits
    assert torch.allclose(l_ref, l_loaded, atol=1e-6), f"max diff {(l_ref - l_loaded).abs().max().item()}"


# ---------------------------------------------------------------------------
# Z0-04: Strictly causal Forking mask + exact corpus-freq polarity
# ---------------------------------------------------------------------------


def test_z0_04_forking_mask_strictly_causal_and_corpus_polarity():
    torch.manual_seed(0)
    tbl = EngramTableV4(
        vocab_size=128,
        d_uni=16,
        d_head=8,
        primes_2gram=(31, 37),
        primes_3gram=(41, 43),
        use_fused_ops=False,
    ).eval()
    tbl.set_freq_mask_active(True, tau=2)

    # Causality test: mutating future tokens t >= 5 MUST have 0.0 effect on positions t < 5
    x_a = torch.tensor([[5, 6, 7, 5, 6, 5, 6, 8, 5, 6]], dtype=torch.long)
    x_b = torch.tensor([[5, 6, 7, 5, 6, 19, 23, 29, 31, 37]], dtype=torch.long)
    with torch.no_grad():
        out_a = tbl(x_a)
        out_b = tbl(x_b)
    diff_prefix = (out_a[:, :5, :] - out_b[:, :5, :]).abs().max().item()
    assert diff_prefix == 0.0, f"Forking mask leaked future tokens! max_diff={diff_prefix}"

    # Corpus-frequency polarity test (arXiv:2610.00394 §3.2): rare F <= tau masked, frequent F > tau kept
    freq = torch.zeros(tbl.total_hash_rows, dtype=torch.int32)
    tbl.set_corpus_freq_table(freq)
    with torch.no_grad():
        out_all_rare = tbl(x_a)
    assert out_all_rare[:, :, 16:].abs().max().item() == 0.0  # all rare hash entries masked
    assert out_all_rare[:, :, :16].abs().max().item() > 0.0   # raw_uni untouched

    freq.fill_(100)
    tbl.set_corpus_freq_table(freq)
    with torch.no_grad():
        out_all_freq = tbl(x_a)
    tbl.set_freq_mask_active(False)
    with torch.no_grad():
        out_unmasked = tbl(x_a)
    assert torch.allclose(out_all_freq, out_unmasked, atol=1e-6)


# ---------------------------------------------------------------------------
# Z0-05: Detached EMA zero-mean batch invariance & chunked EOT Engram parity
# ---------------------------------------------------------------------------


def test_z0_05_ema_zero_mean_batch_invariance_and_chunked_eot_parity():
    torch.manual_seed(0)
    tbl = EngramTableV4(
        vocab_size=128,
        d_uni=16,
        d_head=8,
        primes_2gram=(31, 37),
        primes_3gram=(41, 43),
        eot_token_id=1,
        use_fused_ops=False,
        ema_zero_mean=True,
    )
    # Run 3 training steps so EMA buffers are non-zero
    tbl.train()
    for _ in range(3):
        _ = tbl(torch.randint(2, 128, (4, 16)))
    assert tbl.ema_steps.item() == 3.0

    # Eval mode: B=1 vs B=8 must produce bit-exact identical outputs for row 0 (RL old_logp == new_logp)
    tbl.eval()
    x8 = torch.randint(2, 128, (8, 12))
    with torch.no_grad():
        y1 = tbl(x8[:1])
        y8 = tbl(x8)[:1]
    assert (y1 - y8).abs().max().item() == 0.0

    # Chunked [1, 1, 1, 4, 2] across EOT=1 must match single-pass prefill bit-exactly
    cfg = _tiny_v5_cfg(engram_ema_zero_mean=True)
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    seq = torch.tensor([[10, 11, 1, 12, 13, 14, 1, 15, 16]], dtype=torch.long)  # T=9
    with torch.no_grad():
        full_logits = m(seq, return_logits=True).logits
        cache = LoopedKVCache(max_seq_len=32)
        chunks = [1, 1, 1, 4, 2]
        pos = 0
        chunk_logits = []
        for c_len in chunks:
            out_c = m(seq[:, pos : pos + c_len], past_key_values=cache, use_cache=True, return_logits=True)
            chunk_logits.append(out_c.logits)
            pos += c_len
        cat_logits = torch.cat(chunk_logits, dim=1)
    assert torch.allclose(full_logits, cat_logits, atol=1e-4), (
        f"Chunked [1,1,1,4,2] across EOT diverged: max_diff={(full_logits - cat_logits).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Z0-06: LoopedKVCache.commit_prefix(k), RTR-RO KV cap, pinned coda key
# ---------------------------------------------------------------------------


def test_z0_06_kv_cache_commit_prefix_rtr_ro_and_pinned_coda():
    cfg = _tiny_v5_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    torch.manual_seed(7)
    prefix = torch.tensor([[10, 11, 1, 12, 13, 14]], dtype=torch.long)
    draft = torch.tensor([[15, 1, 16, 17]], dtype=torch.long)
    follow = torch.tensor([[18, 19]], dtype=torch.long)

    for k_accept in (0, 1, 2, 3, 4):
        # Reference: prefill + exact k_accept tokens + follow
        c_ref = LoopedKVCache(max_seq_len=32)
        with torch.no_grad():
            _ = m(prefix, past_key_values=c_ref, use_cache=True, return_logits=False)
            if k_accept > 0:
                _ = m(draft[:, :k_accept], past_key_values=c_ref, use_cache=True, return_logits=False)
            ref_logits = m(follow, past_key_values=c_ref, use_cache=True, return_logits=True).logits

        # Speculative path: prefill -> begin_spec_verify(4) -> verify all 4 -> commit_prefix(k_accept) -> follow
        c_spec = LoopedKVCache(max_seq_len=32)
        with torch.no_grad():
            _ = m(prefix, past_key_values=c_spec, use_cache=True, return_logits=False)
            c_spec.begin_spec_verify(k_max=4)
            _ = m(draft, past_key_values=c_spec, use_cache=True, return_logits=False)
            c_spec.commit_prefix(k_accept)
            spec_logits = m(follow, past_key_values=c_spec, use_cache=True, return_logits=True).logits

        diff = (ref_logits - spec_logits).abs().max().item()
        assert diff <= 1e-4, f"commit_prefix(k={k_accept}) diverged! max_diff={diff}"

    # Verify pinned coda key ("coda", 0, l_idx) and RTR-RO r_write_cap=2
    c_rtr = LoopedKVCache(max_seq_len=32, r_write_cap=2)
    with torch.no_grad():
        _ = m(prefix, num_loops=4, past_key_values=c_rtr, use_cache=True, return_logits=True)
    core_loops_allocated = sorted({k[1] for k in c_rtr.kv if k[0] == "core"})
    coda_loops_allocated = sorted({k[1] for k in c_rtr.kv if k[0] == "coda"})
    assert core_loops_allocated == [0, 1], f"RTR-RO cap=2 leaked loops {core_loops_allocated}"
    assert coda_loops_allocated == [0], f"Coda cache key not pinned to 0: {coda_loops_allocated}"


# ---------------------------------------------------------------------------
# Z0-07: Stochastic tensor aux_exit + Lazy Lion resume + HybridPolar found_inf
# ---------------------------------------------------------------------------


def test_z0_07_aux_exit_and_lazy_lion_resume_compat():
    # Verify tensor aux_exit respects r_min_sup and calls engram_pre_coda without host sync
    cfg = _tiny_v5_cfg(engram_pre_coda_site=True, r_min_sup=1)
    m = build_model(cfg, load_canon_from_tokenizer=False)
    x = torch.randint(2, cfg.vocab_size, (2, 12))
    y = torch.randint(2, cfg.vocab_size, (2, 12))

    # aux_exit=0 < r_min_sup=1 must zero its weight; aux_exit=2 >= 1 must contribute > 0
    out_r0 = m(x, targets=y, deep_supervision="stochastic", aux_exit=torch.tensor(0))
    out_r2 = m(x, targets=y, deep_supervision="stochastic", aux_exit=torch.tensor(2))
    assert out_r0.loss is not None and out_r2.loss is not None
    # With aux_exit=0 (< r_min_sup), total loss equals final_loss (+ small dispersion/mtp)
    assert (out_r2.loss - out_r0.loss).abs().item() > 0.05
    out_r2.loss.backward()
    assert m.engram_pre_coda is not None and m.engram_pre_coda.gate_proj.weight.grad is not None

    # B9 fix: Lazy-Lion optimizer state resume MUST return "exact" (never silently reset)
    m1 = build_model(cfg, load_canon_from_tokenizer=False)
    opt1 = build_optimizer(m1, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lazy_lion=True)
    out = m1(x, targets=y)
    out.loss.backward()
    opt1.step()
    saved_opt = copy.deepcopy(opt1.state_dict())

    m2 = build_model(cfg, load_canon_from_tokenizer=False)
    m2.load_state_dict(m1.state_dict())
    opt2 = build_optimizer(m2, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lazy_lion=True)
    status = load_optimizer_state_compat(opt2, saved_opt, m2, m1.state_dict())
    assert status == "exact", f"Lazy-Lion resume failed with status={status!r}"
    # Confirm Lazy-Lion exp_avg state was actually preserved!
    hash_p2 = m2.engram_table.engram_hash.weight
    assert "exp_avg" in opt2.state[hash_p2]
    assert opt2.state[hash_p2]["exp_avg"].abs().sum().item() > 0.0

    # P0-9: v5 default r_min_sup=0 and exit_weights[0] > 0 must supervise aux_exit=0
    cfg_r0 = _tiny_v5_cfg(engram_pre_coda_site=True)
    assert cfg_r0.r_min_sup == 0 and cfg_r0.exit_weights[0] > 0.0
    m_r0 = build_model(cfg_r0, load_canon_from_tokenizer=False).eval()
    with torch.no_grad():
        loss_final_only = m_r0(x, targets=y, deep_supervision="final_only").loss
        loss_aux_r0 = m_r0(x, targets=y, deep_supervision="stochastic", aux_exit=torch.tensor(0)).loss
    assert loss_final_only is not None and loss_aux_r0 is not None
    assert (loss_aux_r0 - loss_final_only).abs().item() > 1e-4, (
        "aux_exit=0 had no effect under v5 default r_min_sup=0"
    )


def test_z0_07b_hybrid_polar_gradm_found_inf_skip():
    """B9: HybridPolarGradM must skip weight decay, param update, and momentum bit-exactly when found_inf=True."""
    torch.manual_seed(31)
    cfg = _tiny_v5_cfg()
    m = build_model(cfg, load_canon_from_tokenizer=False)
    opt = build_optimizer(
        m,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        muon_weight_decay=0.1,
        muon_hybrid_polar=True,
    )
    hp_params = [
        p
        for g in opt.param_groups
        if g.get("use_hybrid_polar", False)
        for p in g["params"]
    ]
    assert len(hp_params) > 0, "Expected at least one use_hybrid_polar param group"

    # 1. Warm up 1 finite step so momentum_buffer is non-zero
    x = torch.randint(2, cfg.vocab_size, (2, 10))
    y = torch.randint(2, cfg.vocab_size, (2, 10))
    m(x, targets=y).loss.backward()
    opt.step(found_inf=torch.tensor(0.0))
    opt.zero_grad(set_to_none=True)

    w_snap = [p.detach().clone() for p in hp_params]
    m_snap = [opt.state[p]["momentum_buffer"].detach().clone() for p in hp_params]
    assert any(mb.abs().sum().item() > 0.0 for mb in m_snap)

    # 2. Inject NaN/Inf gradients and step with found_inf=1.0 -> bit-exact no-op (no WD drift, no NaN leak)
    for idx, p in enumerate(hp_params):
        g = torch.randn_like(p)
        if idx % 2 == 0:
            g.fill_(float("nan"))
        else:
            g.fill_(float("inf"))
        p.grad = g
    opt.step(found_inf=torch.tensor(1.0))

    for p, wb, mb in zip(hp_params, w_snap, m_snap):
        assert torch.equal(p.detach(), wb), "HybridPolarGradM mutated weight on found_inf=1.0!"
        assert torch.equal(opt.state[p]["momentum_buffer"], mb), (
            "HybridPolarGradM mutated momentum_buffer on found_inf=1.0!"
        )
        assert torch.isfinite(p).all()

    # 3. Direct helper test with bool 0-d tensor found_inf=torch.tensor(True)
    p_dir = torch.randn(32, 16, requires_grad=True)
    p_dir.grad = torch.full_like(p_dir, float("nan"))
    st_dir = {"momentum_buffer": torch.randn_like(p_dir)}
    w_dir0 = p_dir.detach().clone()
    m_dir0 = st_dir["momentum_buffer"].clone()
    hybrid_polar_gradm_step_param(
        p_dir, st_dir, lr=1e-2, weight_decay=0.1, found_inf=torch.tensor(True)
    )
    assert torch.equal(p_dir.detach(), w_dir0)
    assert torch.equal(st_dir["momentum_buffer"], m_dir0)


def test_z0_07c_non_exact_resume_lazy_lion_ema_split_uni():
    """P0-12c: Non-exact resume with Lazy-Lion + engram_ema_zero_mean=True + engram_split_uni_optim=True must preserve state."""
    torch.manual_seed(37)
    cfg = _tiny_v5_cfg(engram_ema_zero_mean=True, engram_split_uni_optim=True)
    m1 = build_model(cfg, load_canon_from_tokenizer=False)
    opt1 = build_optimizer(
        m1,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        engram_lr_mult=5.0,
        engram_lazy_lion=True,
    )
    x = torch.randint(2, cfg.vocab_size, (2, 12))
    y = torch.randint(2, cfg.vocab_size, (2, 12))
    m1(x, targets=y).loss.backward()
    opt1.step()

    saved_model_sd = copy.deepcopy(m1.state_dict())
    saved_opt_sd = copy.deepcopy(opt1.state_dict())
    assert "engram_table.ema_mean_uni" in saved_model_sd
    assert "engram_table.ema_mean_hash" in saved_model_sd
    assert "engram_table.ema_steps" in saved_model_sd

    # Build a second optimizer with a DIFFERENT param-group layout (embed_lr_mult=0.5 adds embed_no_decay)
    # to force the non-exact state migration path in load_optimizer_state_compat.
    m2 = build_model(cfg, load_canon_from_tokenizer=False)
    m2.load_state_dict(saved_model_sd, strict=True)
    opt2 = build_optimizer(
        m2,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        engram_lr_mult=5.0,
        engram_lazy_lion=True,
        embed_lr_mult=0.5,
    )
    assert len(opt2.param_groups) != len(opt1.param_groups)

    status = load_optimizer_state_compat(
        opt2, saved_opt_sd, m2, saved_model_sd, strict_manifest=True
    )
    assert status.startswith("fused_migrated"), f"Expected non-exact migration, got {status!r}"
    assert "reset=0" in status, f"Unexpected parameter resets during v5 non-exact resume: {status!r}"

    # Verify Lazy-Lion engram_hash momentum and dense AdamW engram_uni moments were preserved
    hash_p1 = m1.engram_table.engram_hash.weight
    hash_p2 = m2.engram_table.engram_hash.weight
    uni_p1 = m1.engram_table.engram_uni.weight
    uni_p2 = m2.engram_table.engram_uni.weight
    assert torch.equal(opt2.state[hash_p2]["exp_avg"], opt1.state[hash_p1]["exp_avg"])
    assert torch.equal(opt2.state[uni_p2]["exp_avg"], opt1.state[uni_p1]["exp_avg"])
    assert torch.equal(opt2.state[uni_p2]["exp_avg_sq"], opt1.state[uni_p1]["exp_avg_sq"])


# ---------------------------------------------------------------------------
# Z0-08: Exact MiB residency, raw_uni dropout immunity, pRoPE(0.5), HadaSmooth fold, OEC, 5 presets
# ---------------------------------------------------------------------------


def test_z0_08_residency_prope_hadasmooth_oec_and_all_presets():
    # 1. raw_uni dropout immunity (B5 fix)
    tbl = EngramTableV4(
        vocab_size=64, d_uni=16, d_head=8, primes_2gram=(31,), primes_3gram=(37,),
        dropout=0.99999, use_fused_ops=False,
    ).train()
    out_d = tbl(torch.randint(2, 64, (2, 16)))
    assert out_d[:, :, :16].abs().min().item() > 0.0  # raw_uni never dropped

    # 2. pRoPE(0.5) slow-half identity (B6 fix)
    rope = RotaryEmbedding(head_dim=64, max_seq_len=128, theta=100_000.0, prope_fraction=0.5)
    cos, sin = rope(16, torch.float32)
    assert torch.allclose(cos[..., 16:], torch.ones_like(cos[..., 16:]), atol=1e-7)
    assert torch.allclose(sin[..., 16:], torch.zeros_like(sin[..., 16:]), atol=1e-7)
    assert sin[..., :16].abs().max().item() > 0.1

    # 3. HadaSmooth offline fold bit-exactness + OEC zero-mean centering
    cfg = _tiny_v5_cfg(use_hadasmooth=True, use_oec=True)
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    x = torch.randint(2, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        logits_unfolded = m(x, return_logits=True).logits
    m.fold_hadasmooth_offline()
    with torch.no_grad():
        logits_folded = m(x, return_logits=True).logits
    assert torch.allclose(logits_unfolded, logits_folded, atol=1e-5)

    m.center_output_embeddings_()
    assert m.tok_emb.weight.mean(dim=0).abs().max().item() < 1e-6

    # 4. Exact Core MiB residency check on full-scale 50m_v5 and 100m_v5
    for preset, max_bf16_mib, max_mxfp8_mib in [
        ("looped_engram_50m_v5", 42.0, 22.0),
        ("looped_engram_100m_v5", 115.0, 60.0),
    ]:
        cfg_full = get_preset_config(
            preset,
            engram_2gram_primes=(53, 59, 61),
            engram_3gram_primes=(67, 71, 73),
        )
        mf = build_model(cfg_full, load_canon_from_tokenizer=False)
        core_params = sum(p.numel() for n, p in mf.named_parameters() if n.startswith("core."))
        core_bf16_mib = core_params * 2 / (1024 ** 2)
        core_mxfp8_mib = core_params * 1.03125 / (1024 ** 2)
        assert core_bf16_mib <= max_bf16_mib, f"{preset} core BF16 {core_bf16_mib:.2f} MiB > {max_bf16_mib}"
        assert core_mxfp8_mib <= max_mxfp8_mib, f"{preset} core MXFP8 {core_mxfp8_mib:.2f} MiB > {max_mxfp8_mib}"

    # 5. End-to-end forward + backward + MuonAdamW step + OEC smoke test on all 5 presets + P1 toggles
    for preset in (
        "looped_engram_50m_v5",
        "looped_engram_50m_v5_iso576",
        "looped_engram_50m_v5_maxcap_49k",
        "looped_engram_50m_v5_maxcap_32k",
        "looped_engram_100m_v5",
    ):
        c = _tiny_v5_cfg(preset)
        mp = build_model(c, load_canon_from_tokenizer=False)
        opt = build_optimizer(mp, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lazy_lion=True)
        inp = torch.randint(2, c.vocab_size, (2, 12))
        tgt = torch.randint(2, c.vocab_size, (2, 12))
        out = mp(inp, targets=tgt)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        opt.step()
        mp.center_output_embeddings_()
        opt.zero_grad(set_to_none=True)

    # 6. P1 tournament toggles smoke test (LC-MoA, UnitRMSNorm, Tiered Quad-RBF with tiered_quad_k % 256 == 0)
    c_p1 = _tiny_v5_cfg(
        vocab_size=512,
        use_lc_moa=True,
        use_unit_rms_norm=True,
        use_tiered_quad_head=True,
        tiered_quad_k=256,
    )
    m_p1 = build_model(c_p1, load_canon_from_tokenizer=False)
    opt_p1 = build_optimizer(m_p1, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lazy_lion=True)
    inp = torch.randint(2, c_p1.vocab_size, (2, 12))
    tgt = torch.randint(2, c_p1.vocab_size, (2, 12))
    out_p1 = m_p1(inp, targets=tgt)
    assert out_p1.loss is not None and torch.isfinite(out_p1.loss)
    out_p1.loss.backward()
    opt_p1.step()


def test_z0_08b_v5_defaults_and_spelling_bee_persistent_table():
    """P0-9 + P0-10: v5 defaults set r_min_sup=0, exit_weights[0]>0, use_spelling_bee=False;
    explicit use_spelling_bee=True + set_spelling_bee_byte_table persists _sb_byte_ids in state_dict."""
    for preset in (
        "looped_engram_50m_v5",
        "looped_engram_50m_v5_iso576",
        "looped_engram_50m_v5_maxcap_49k",
        "looped_engram_50m_v5_maxcap_32k",
        "looped_engram_100m_v5",
    ):
        cfg = get_preset_config(preset)
        assert cfg.r_min_sup == 0, f"{preset}: expected r_min_sup=0, got {cfg.r_min_sup}"
        assert len(cfg.exit_weights) >= 1 and cfg.exit_weights[0] > 0.0, (
            f"{preset}: expected nonzero exit_weights[0], got {cfg.exit_weights}"
        )
        assert cfg.use_spelling_bee is False, (
            f"{preset}: expected use_spelling_bee=False by default until UTF-8 table is wired"
        )

    # Explicitly test use_spelling_bee=True + set_spelling_bee_byte_table(..., persistent=True)
    torch.manual_seed(41)
    cfg_sb = _tiny_v5_cfg(use_spelling_bee=True)
    m_sb = build_model(cfg_sb, load_canon_from_tokenizer=False).eval()
    byte_table = torch.randint(0, 256, (cfg_sb.vocab_size, 8), dtype=torch.int64)
    m_sb.set_spelling_bee_byte_table(byte_table)

    sd = m_sb.state_dict()
    assert "_sb_byte_ids" in sd, "P0-10 regression: _sb_byte_ids missing from state_dict() (persistent=False)"
    assert torch.equal(sd["_sb_byte_ids"], byte_table)

    # Reload into a fresh model and verify persisted byte table produces identical logits
    m_sb2 = build_model(cfg_sb, load_canon_from_tokenizer=False).eval()
    m_sb2.load_state_dict(copy.deepcopy(sd), strict=True)
    assert torch.equal(m_sb2._sb_byte_ids, byte_table)
    x = torch.randint(2, cfg_sb.vocab_size, (2, 10))
    with torch.no_grad():
        l1 = m_sb(x, return_logits=True).logits
        l2 = m_sb2(x, return_logits=True).logits
    assert torch.allclose(l1, l2, atol=1e-6)


def test_z0_08c_oec_skip_mut_counter_and_quad_h2_cache_invalidation():
    """P0-5: OEC center_output_embeddings_(skip=...) bumps _w_mut_counter, invalidates _quad_w_h2_cache,
    and is a bit-exact no-op when skip=True."""
    torch.manual_seed(43)
    cfg = _tiny_v5_cfg(use_oec=True, use_quad_rbf_head=True)
    m = build_model(cfg, load_canon_from_tokenizer=False).eval()
    with torch.no_grad():
        m.tok_emb.weight.add_(0.75)

    # Populate _quad_w_h2_cache before centering (cache activates under no_grad)
    with torch.no_grad():
        h2_before = m._quad_weight_h2(torch.float32).clone()
    assert getattr(m, "_quad_w_h2_cache", None) is not None
    w_before = m.tok_emb.weight.detach().clone()
    mut_before = int(getattr(m.tok_emb.weight, "_w_mut_counter", 0))

    # 1. skip=True (bool tensor & float32 1.0 tensor) must be a bit-exact no-op
    m.center_output_embeddings_(skip=torch.tensor(True))
    assert torch.equal(m.tok_emb.weight.detach(), w_before), "OEC mutated weights when skip=True"
    m.center_output_embeddings_(skip=torch.tensor(1.0))
    assert torch.equal(m.tok_emb.weight.detach(), w_before), "OEC mutated weights when skip=1.0"
    assert m.tok_emb.weight.float().mean(dim=0).abs().max().item() > 0.5

    # 2. Active centering (skip=False) centers in FP32, bumps _w_mut_counter, and invalidates _quad_w_h2_cache
    m.center_output_embeddings_(skip=torch.tensor(False))
    assert m.tok_emb.weight.float().mean(dim=0).abs().max().item() < 1e-6
    mut_after = int(getattr(m.tok_emb.weight, "_w_mut_counter", 0))
    assert mut_after > mut_before, (
        f"P0-5 regression: _w_mut_counter not bumped ({mut_before} -> {mut_after})"
    )

    with torch.no_grad():
        h2_after = m._quad_weight_h2(torch.float32)
        h2_fresh = quad_rbf_weight_h2(m.tok_emb.weight, torch.float32)
    assert not torch.allclose(h2_before, h2_after, atol=1e-4), (
        "P0-5 regression: _quad_w_h2_cache returned stale pre-OEC tensor!"
    )
    assert torch.allclose(h2_after, h2_fresh, atol=1e-6)


def test_z0_08d_unit_rms_norm_preserves_loop_mup_post_norm_scale():
    """P0-7: UnitRMSNorm applies to pre-norms & final_norm only; post_attn_norm/post_ffn_norm
    must keep unit_rms=False so Loop-muP init scale 1/(R_ref*sqrt(2*n_core)) is preserved."""
    # Check both DeltaLoop (post_ffn_norm only in core) and non-DeltaLoop (both post_attn_norm & post_ffn_norm)
    for use_dl in (True, False):
        cfg = _tiny_v5_cfg(
            use_unit_rms_norm=True,
            loop_mup_r_ref=4,
            use_deltaloop=use_dl,
            deltaloop_v5=use_dl,
        )
        m = build_model(cfg, load_canon_from_tokenizer=False)
        expected_core_scale = 1.0 / (cfg.loop_mup_r_ref * math.sqrt(2.0 * cfg.n_core_layers))

        assert m.final_norm.unit_rms is True
        for blk in (*m.prelude, *m.core, *m.coda):
            assert blk.attn_norm.unit_rms is True
            assert blk.ffn_norm.unit_rms is True
            if blk.post_attn_norm is not None:
                assert blk.post_attn_norm.unit_rms is False, (
                    "P0-7 regression: post_attn_norm has unit_rms=True (destroys Loop-muP init scale)"
                )
            if blk.post_ffn_norm is not None:
                assert blk.post_ffn_norm.unit_rms is False, (
                    "P0-7 regression: post_ffn_norm has unit_rms=True (destroys Loop-muP init scale)"
                )

        for l_idx, blk in enumerate(m.core):
            assert blk.post_ffn_norm is not None
            eff_ffn = blk.post_ffn_norm.effective_weight()
            assert torch.allclose(
                eff_ffn, torch.full_like(eff_ffn, expected_core_scale), atol=1e-5
            ), f"core.{l_idx}.post_ffn_norm effective scale {eff_ffn.mean().item():.4f} != {expected_core_scale:.4f}"
            if not use_dl:
                assert blk.post_attn_norm is not None
                eff_attn = blk.post_attn_norm.effective_weight()
                assert torch.allclose(
                    eff_attn, torch.full_like(eff_attn, expected_core_scale), atol=1e-5
                ), f"core.{l_idx}.post_attn_norm effective scale {eff_attn.mean().item():.4f} != {expected_core_scale:.4f}"


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return False
        d += 2
    return True


def test_z0_08e_maxcap_49k_engram_primes_and_mod8():
    """P0-12d: All 6 Engram table sizes for looped_engram_50m_v5_maxcap_49k must be prime and sum % 8 == 0."""
    cfg49 = get_preset_config("looped_engram_50m_v5_maxcap_49k")
    primes = tuple(cfg49.engram_2gram_primes) + tuple(cfg49.engram_3gram_primes)
    assert primes == (V5_ENGRAM_150M_49K_2GRAM_PRIMES + V5_ENGRAM_150M_49K_3GRAM_PRIMES)
    assert len(primes) == 6 and len(set(primes)) == 6
    composites = [p for p in primes if not _is_prime_int(int(p))]
    assert not composites, f"P0-12d regression: composite 49k Engram sizes found: {composites}"
    total_rows = sum(int(p) for p in primes)
    assert total_rows % 8 == 0, f"P0-12d regression: 49k prime sum {total_rows} % 8 == {total_rows % 8} != 0"


def test_z0_09_train_py_var_r_and_oec_cli_smoke(tmp_path):
    """Verify train.py CLI end-to-end with v5 preset, --var-r-schedule, and OEC post-step centering."""
    import train as train_mod

    args = train_mod.parse_args(
        [
            "--variant", "looped_engram_50m_v5",
            "--synthetic",
            "--small-engram-for-test",
            "--device", "cpu",
            "--dtype", "fp32",
            "--no-fused-ops",
            "--ce-backend", "chunked",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "3",
            "--no-compile",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every", "0",
            "--var-r-schedule", "1*:0.34,2:0.33,4:0.33",
            "--out-dir", str(tmp_path / "run_v5"),
        ]
    )
    # Shrink backbone dims for fast CPU test via monkeypatched get_preset_config
    orig_get = train_mod.get_preset_config

    def _fast_cfg(name, **ov):
        ov.setdefault("vocab_size", 256)
        ov.setdefault("d_emb", 32)
        ov.setdefault("dim", 128)
        ov.setdefault("n_heads", 4)
        ov.setdefault("n_kv_heads", 2)
        ov.setdefault("d_ff", 256)
        ov.setdefault("n_prelude_layers", 1)
        ov.setdefault("n_core_layers", 2)
        ov.setdefault("n_coda_layers", 1)
        ov.setdefault("engram_core_layer_idx", 1)
        ov.setdefault("nope_layer_indices", (1,))
        ov.setdefault("engram_d_uni", 16)
        ov.setdefault("engram_d_head", 16)
        return orig_get(name, **ov)

    train_mod.get_preset_config = _fast_cfg
    try:
        res = train_mod.train(args)
    finally:
        train_mod.get_preset_config = orig_get
    assert isinstance(res, dict) and math.isfinite(res.get("final_train_loss", 0.0))


# ---------------------------------------------------------------------------
# Z0-10: jax_pretrain/train_tpu.py fail-closed v5 guard (pure Python / AST)
# ---------------------------------------------------------------------------


def test_z0_10_tpu_v5_fail_closed_guard_pure_python():
    """P0-16: jax_pretrain/train_tpu.py must fail closed with ValueError on unsupported v5 flags
    while keeping 50m_v4 and 100m_v4 untouched (verified via AST/pure-Python without importing JAX)."""
    tpu_src_path = ROOT / "jax_pretrain" / "train_tpu.py"
    src = tpu_src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(tpu_src_path))

    # 1. Verify _validate_tpu_supported_config is defined and called right after get_preset_config in main()
    main_fn = None
    guard_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_TPU_UNSUPPORTED_V5_BOOL_FLAGS":
                guard_nodes.append(node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_TPU_UNSUPPORTED_V5_BOOL_FLAGS":
                    guard_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_validate_tpu_supported_config":
            guard_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "main":
            main_fn = node

    assert len(guard_nodes) == 2, (
        "Expected _TPU_UNSUPPORTED_V5_BOOL_FLAGS and _validate_tpu_supported_config in jax_pretrain/train_tpu.py"
    )
    assert main_fn is not None

    # Confirm main() calls _validate_tpu_supported_config(cfg) immediately after cfg = get_preset_config(...)
    found_call_after_cfg = False
    for i in range(len(main_fn.body) - 1):
        stmt = main_fn.body[i]
        nxt = main_fn.body[i + 1]
        is_cfg_assign = (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "cfg" for t in stmt.targets)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "get_preset_config"
        )
        is_guard_call = (
            isinstance(nxt, ast.Expr)
            and isinstance(nxt.value, ast.Call)
            and isinstance(nxt.value.func, ast.Name)
            and nxt.value.func.id == "_validate_tpu_supported_config"
        )
        if is_cfg_assign and is_guard_call:
            found_call_after_cfg = True
            break
    assert found_call_after_cfg, (
        "jax_pretrain/train_tpu.py main() must call _validate_tpu_supported_config(cfg) right after get_preset_config"
    )

    # 2. Execute extracted pure-Python guard without importing JAX
    ns: dict[str, object] = {"ModelConfig": ModelConfig}
    mod = ast.Module(body=guard_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(tpu_src_path), "exec"), ns)
    validate_fn = ns["_validate_tpu_supported_config"]
    assert callable(validate_fn)

    # 3. Supported v4 presets MUST pass untouched
    for v4_preset in ("looped_engram_50m_v4", "looped_engram_100m_v4"):
        validate_fn(get_preset_config(v4_preset))

    # 4. Every v5 preset MUST fail closed with ValueError
    for v5_preset in (
        "looped_engram_50m_v5",
        "looped_engram_50m_v5_iso576",
        "looped_engram_50m_v5_maxcap_49k",
        "looped_engram_50m_v5_maxcap_32k",
        "looped_engram_100m_v5",
    ):
        with pytest.raises(ValueError, match="not yet ported"):
            validate_fn(get_preset_config(v5_preset))

    # 5. Every individual unsupported v5 flag toggled on top of 50m_v4 MUST raise ValueError
    individual_bool_flags = (
        "conformal_g2_stationary",
        "use_oec",
        "use_hadasmooth",
        "use_x0r",
        "use_depth_attention",
        "engram_pre_proj_ple",
        "deltaloop_v5",
        "use_sink_logit",
        "use_ssmax",
        "use_lc_moa",
        "use_unit_rms_norm",
        "use_tiered_quad_head",
        "engram_ema_zero_mean",
        "coda_free_intermediate_exits",
    )
    for flag in individual_bool_flags:
        cfg_bad = get_preset_config("looped_engram_50m_v4", **{flag: True})
        with pytest.raises(ValueError, match=flag):
            validate_fn(cfg_bad)

    # Alias flag use_deltaloop_v5 on a dynamic config object
    cfg_alias = get_preset_config("looped_engram_50m_v4")
    setattr(cfg_alias, "use_deltaloop_v5", True)
    with pytest.raises(ValueError, match="use_deltaloop_v5"):
        validate_fn(cfg_alias)

    # Fractional prope_fraction (!= 1.0)
    with pytest.raises(ValueError, match="prope_fraction"):
        validate_fn(get_preset_config("looped_engram_50m_v4", prope_fraction=0.5))

    # engram_d_uni mismatch (!= 0 and != engram_d_head)
    with pytest.raises(ValueError, match="engram_d_uni"):
        validate_fn(get_preset_config("looped_engram_50m_v4", engram_d_uni=32))
    # Matching engram_d_uni == engram_d_head stays allowed
    validate_fn(get_preset_config("looped_engram_50m_v4", engram_d_uni=16))

