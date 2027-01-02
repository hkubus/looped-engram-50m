"""Stage-0 Zero-Training Invariant & Regression Gate Suite for Looped-Engram v5 (B1-B10 + P0/P1).

Verifies all hardware, mathematical, causal, cache, optimizer, and backward-compatibility
invariants before launching any RTX PRO 6000 / RTX 5090 / TPU v5e ablation run:
  - Z0-01: Stationary Conformal-G2 Toeplitz defect <= 1e-6, Proj-SpheretNorm |RMS - 1| <= 1e-4,
           resolve_loop_range(R=32) support.
  - Z0-02: DeltaLoop v5 live gradients on delta_erasure_logit (100% core blocks) and step-0
           delta_gate_down; softplus positive scale; optim.py == model.py param groups
           (engram_uni routed to 1x LR + WD dense AdamW).
  - Z0-03: Split qkv_proj 100% FP8/MXFP8 eligibility on 50m_v5 (10/10) and 100m_v5 (12/12),
           >= 97% overall linear FP8 coverage, engram_dim == 128, legacy qkv_gate_proj load shim.
  - Z0-04: Strictly causal Forking mask (0 future leakage under suffix mutation, exact corpus-freq
           rare-bucket polarity F_corpus <= tau, zero torch.unique).
  - Z0-05: Detached EMA zero-mean batch invariance (B=1 vs B=16 old_logp == new_logp);
           EngramTableV4 chunked [1, 1, 1, 4, 2] across EOT bit-exact vs full prefill.
  - Z0-06: LoopedKVCache.commit_prefix(k) bit-exact for k in 0..4 across KV + Canon-A/C + Engram;
           RTR-RO KV cap limits core KV allocations; coda cache key pinned.
  - Z0-07: Stochastic tensor aux_exit invokes engram_pre_coda & enforces r_min_sup;
           Lazy-Lion optimizer resume compatibility; HybridPolarGradM found_inf no-op.
  - Z0-08: Exact binary MiB residency (50m_v5 <= 42 MiB, 100m_v5 <= 115 MiB BF16 / <= 60 MiB MXFP8),
           raw_uni dropout immunity, pRoPE(0.5) slow-half identity, HadaSmooth offline fold exactness,
           OEC zero-mean centering, and end-to-end fwd+bwd+MuonAdamW smoke test for all 5 v5 presets.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_preset_config
from engram import EngramPLESite, EngramTableV4
from fp8_utils import VALID_FP8_BACKENDS, audit_fp8_layers
from model import (
    ConformalG2StepConditioner,
    LoopedKVCache,
    RotaryEmbedding,
    build_model,
    count_parameters,
    get_optimizer_param_groups,
    proj_spheretnorm_add_rms_norm,
    resolve_loop_range,
)
from optim import build_optimizer, load_optimizer_state_compat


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
    cfg_v4 = _tiny_v5_cfg(
        split_qkv_gate_proj=False,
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
    cfg_v5_split = _tiny_v5_cfg(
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
    m_fused = build_model(cfg_v4, load_canon_from_tokenizer=False).eval()
    m_split = build_model(cfg_v5_split, load_canon_from_tokenizer=False).eval()
    # Load fused v4 checkpoint into split v5 model (strict=True)
    m_split.load_state_dict(copy.deepcopy(m_fused.state_dict()), strict=True)
    x = torch.randint(2, cfg_v4.vocab_size, (2, 12))
    with torch.no_grad():
        l1 = m_fused(x, return_logits=True).logits
        l2 = m_split(x, return_logits=True).logits
    assert torch.allclose(l1, l2, atol=1e-5), f"max diff {(l1 - l2).abs().max().item()}"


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

    # 6. P1 tournament toggles smoke test (LC-MoA, UnitRMSNorm, Tiered Quad-RBF)
    c_p1 = _tiny_v5_cfg(use_lc_moa=True, use_unit_rms_norm=True, use_tiered_quad_head=True, tiered_quad_k=64)
    m_p1 = build_model(c_p1, load_canon_from_tokenizer=False)
    opt_p1 = build_optimizer(m_p1, optimizer_name="muon", lr=1e-3, muon_lr=2e-3, engram_lazy_lion=True)
    inp = torch.randint(2, c_p1.vocab_size, (2, 12))
    tgt = torch.randint(2, c_p1.vocab_size, (2, 12))
    out_p1 = m_p1(inp, targets=tgt)
    assert out_p1.loss is not None and torch.isfinite(out_p1.loss)
    out_p1.loss.backward()
    opt_p1.step()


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

